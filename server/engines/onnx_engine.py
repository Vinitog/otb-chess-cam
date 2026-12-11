"""ONNX Runtime (and optional LiteRT .tflite) adapter for neural square-query chess models.

Supports:
1. ONNX square-query models via `onnxruntime` (e.g. `cq-nano-384-v6-onnx-int8-r1.onnx` from
   `joelseytre/chessq-lite`: float32 NCHW 384x384 ImageNet-normalized -> (1, 64, 13) logits).
2. Optional LiteRT `.tflite` square-query models via `ai-edge-litert` (e.g. MIT-licensed
   `chesscam-mobilenetv4-320-v5-cal-fp16.tflite` from `PBatch23888/chesscam-mobilenetv4`:
   uint8 NHWC 320x320x4 RGBA -> shape-selected (1, 64, 13) calibrated probs + (1, 64, 3) positions).

When weights are not yet downloaded in `server/models/`, reports clean status via `/api/health`
and returns a safe, well-formed observation with `warning` instead of crashing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Optional

import numpy as np
from PIL import Image

from server.download_models import MODEL_CATALOG, sha256_file
from server.engines.base import (
    BaseVisionEngine,
    EngineConfig,
    EngineStatus,
    PIECE_CLASSES,
    VisionObservation,
)
from server.engines.classical_opencv import (
    WARP_SIZE,
    _largest_blob_ratio,
    _to_motion_gray,
    resolve_corners_px,
    warp_board_perspective,
)
from server.utils.image_io import render_board_debug_overlay

try:
    import onnxruntime as ort  # type: ignore
except ImportError:  # pragma: no cover
    ort = None  # type: ignore

try:
    from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter  # type: ignore
except ImportError:  # pragma: no cover
    LiteRTInterpreter = None  # type: ignore

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_ONNX_CANDIDATES = (
    "cq-nano-384-v6-onnx-int8-r1.onnx",
    "chesscam-mobilenetv4.onnx",
    "chessq-lite.onnx",
    "square_query.onnx",
)
DEFAULT_TFLITE_CANDIDATES = (
    "chesscam-mobilenetv4-320-v5-cal-fp16.tflite",
    "chesscam-mobilenetv4-320-v4-cal-fp16.tflite",
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_CATALOG_SHA256_BY_FILENAME: dict[str, str] = {
    art.filename: art.sha256 for art in MODEL_CATALOG.values() if art.sha256
}

# Process-wide caches keyed by (resolved_path_str, st_mtime_ns, st_size)
# so /api/health and repeated engine creations do not re-hash or reload models from disk.
_CACHE_LOCK = threading.Lock()
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
_ORT_SESSION_CACHE: dict[tuple[str, int, int], tuple[Any, str, list[str], list[str], list[Any], Any]] = {}


def _file_cache_key(path: Path) -> Optional[tuple[str, int, int]]:
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))


def _verify_catalog_sha256(path: Path) -> Optional[str]:
    """Return an error string if `path` is a known catalog model with a SHA-256 mismatch."""
    expected = _CATALOG_SHA256_BY_FILENAME.get(path.name)
    if not expected:
        return None
    cache_key = _file_cache_key(path)
    if cache_key is None:
        return f"Unable to stat model file {path.name}"

    with _CACHE_LOCK:
        actual = _SHA256_CACHE.get(cache_key)
    if actual is None:
        try:
            actual = sha256_file(path)
        except OSError as exc:
            return f"Failed to hash model file {path.name}: {exc}"
        with _CACHE_LOCK:
            _SHA256_CACHE[cache_key] = actual

    if actual != expected:
        return (
            f"SHA-256 verification failed for catalog model {path.name}: "
            f"expected {expected[:12]}..., got {actual[:12]}..."
        )
    return None


def _discover_model_in_dir(models_dir: Path) -> Optional[Path]:
    if not models_dir.is_dir():
        return None

    # Prefer ONNX models first when onnxruntime is installed
    if ort is not None:
        for filename in DEFAULT_ONNX_CANDIDATES:
            candidate = models_dir / filename
            if candidate.is_file():
                return candidate
        for candidate in sorted(models_dir.glob("*.onnx")):
            if candidate.is_file():
                return candidate

    # Fall back to LiteRT .tflite models if ai-edge-litert is installed
    if LiteRTInterpreter is not None:
        for filename in DEFAULT_TFLITE_CANDIDATES:
            candidate = models_dir / filename
            if candidate.is_file():
                return candidate
        for candidate in sorted(models_dir.glob("*.tflite")):
            if candidate.is_file():
                return candidate

    return None


@dataclass
class ONNXModelSpec:
    """Preprocessing & output layout specification for a square-query model."""

    input_size: int = 384
    layout: str = "NCHW"  # "NCHW" or "NHWC"
    channels: int = 3  # 3 (RGB) or 4 (RGBA)
    dtype: str = "float32"  # "float32" or "uint8"
    normalization: str = "imagenet"  # "imagenet" | "unit" | "neg_one_to_one" | "none"
    warp_before_inference: bool = True
    # Optional permutation mapping model class indices -> canonical 13-class order:
    # [empty, wP, wN, wB, wR, wQ, wK, bP, bN, bB, bR, bQ, bK]
    class_order_to_canonical: Optional[list[int]] = None


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    clean = np.nan_to_num(logits, nan=0.0, posinf=50.0, neginf=-50.0)
    shifted = clean - np.max(clean, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(np.sum(exp, axis=axis, keepdims=True), 1e-12)


def _select_ort_providers() -> list[str]:
    if ort is None:
        return []
    available = ort.get_available_providers()
    preferred = [
        "CUDAExecutionProvider",
        "CoreMLExecutionProvider",
        "DmlExecutionProvider",
        "ROCMExecutionProvider",
        "CPUExecutionProvider",
    ]
    selected = [p for p in preferred if p in available]
    return selected or available


class ONNXSquareQueryEngine(BaseVisionEngine):
    """Neural square-query engine backed by ONNX Runtime (or optional ai-edge-litert)."""

    engine_id = "onnx_square_query"
    name = "ONNX Square-Query Neural Engine"
    description = (
        "Runs a square-query neural model (chessq-lite ONNX via onnxruntime or "
        "chesscam-mobilenetv4 LiteRT .tflite via ai-edge-litert) to emit 64x13 calibrated "
        "piece probabilities and optional board corner estimates."
    )

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        *,
        model_path: Optional[str | Path] = None,
        models_dir: Optional[str | Path] = None,
        spec: Optional[ONNXModelSpec] = None,
    ) -> None:
        super().__init__(config)
        self.models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        self.spec = spec or ONNXModelSpec()
        self._explicit_model_path = Path(model_path) if model_path else None
        self._resolved_model_path: Optional[Path] = None
        self._backend: str = "none"  # "onnxruntime" | "litert" | "none"
        self._session: Optional[Any] = None
        self._litert_interpreter: Optional[Any] = None
        self._litert_lock = threading.Lock()
        self._input_name: Optional[str] = None
        self._output_names: list[str] = []
        self._providers: list[str] = []
        self._load_error: Optional[str] = None
        self._prev_motion_gray: Optional[np.ndarray] = None

        self._try_load_model()

    def _discover_model_path(self) -> Optional[Path]:
        if self._explicit_model_path is not None:
            return self._explicit_model_path if self._explicit_model_path.is_file() else None
        return _discover_model_in_dir(self.models_dir)

    def _try_load_model(self) -> None:
        self._session = None
        self._litert_interpreter = None
        self._backend = "none"
        self._load_error = None
        self._resolved_model_path = self._discover_model_path()

        if self._resolved_model_path is None:
            if ort is None and LiteRTInterpreter is None:
                self._load_error = (
                    "Neither onnxruntime nor ai-edge-litert is installed. "
                    "Install with `pip install onnxruntime`."
                )
            else:
                self._load_error = (
                    f"No .onnx (or .tflite) model weights found in {self.models_dir}. "
                    "Run `python server/download_models.py --model chessq-lite` to download weights."
                )
            return

        sha_err = _verify_catalog_sha256(self._resolved_model_path)
        if sha_err is not None:
            self._load_error = sha_err
            return

        suffix = self._resolved_model_path.suffix.lower()
        if suffix == ".onnx":
            self._load_onnx(self._resolved_model_path)
        elif suffix == ".tflite":
            self._load_litert(self._resolved_model_path)
        else:
            self._load_error = f"Unsupported model file extension: {self._resolved_model_path.name}"

    def _load_onnx(self, path: Path) -> None:
        if ort is None:
            self._load_error = "onnxruntime is not installed. Run: pip install onnxruntime"
            return
        cache_key = _file_cache_key(path)
        if cache_key is not None:
            with _CACHE_LOCK:
                cached = _ORT_SESSION_CACHE.get(cache_key)
            if cached is not None:
                sess, in_name, out_names, providers, in_shape, in_type = cached
                self._session = sess
                self._input_name = in_name
                self._output_names = list(out_names)
                self._providers = list(providers)
                self._infer_spec_from_shape(in_shape, in_type)
                self._backend = "onnxruntime"
                return

        try:
            self._providers = _select_ort_providers()
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            session = ort.InferenceSession(
                str(path),
                sess_options=sess_opts,
                providers=self._providers,
            )
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            in_name = inputs[0].name
            out_names = [o.name for o in outputs]
            in_shape = list(inputs[0].shape)
            in_type = inputs[0].type

            self._session = session
            self._input_name = in_name
            self._output_names = out_names
            self._infer_spec_from_shape(in_shape, in_type)
            self._backend = "onnxruntime"

            if cache_key is not None:
                with _CACHE_LOCK:
                    _ORT_SESSION_CACHE[cache_key] = (
                        session,
                        in_name,
                        list(out_names),
                        list(self._providers),
                        in_shape,
                        in_type,
                    )
        except Exception as exc:
            self._session = None
            self._load_error = f"Failed to load ONNX model {path.name}: {exc}"

    def _load_litert(self, path: Path) -> None:
        if LiteRTInterpreter is None:
            self._load_error = (
                "ai-edge-litert is not installed. Run: pip install ai-edge-litert"
            )
            return
        try:
            interp = LiteRTInterpreter(model_path=str(path))
            interp.allocate_tensors()
            in_detail = interp.get_input_details()[0]
            shape = list(in_detail["shape"])
            in_dtype = "uint8" if np.dtype(in_detail["dtype"]) == np.uint8 else "float32"
            self._infer_spec_from_shape(shape, in_dtype)
            # chesscam-mobilenetv4 bakes RGBANormalize inside the graph for uint8 RGBA input
            if self.spec.dtype == "uint8":
                self.spec.normalization = "none"
                self.spec.warp_before_inference = False
            self._litert_interpreter = interp
            self._providers = ["LiteRTCPU"]
            self._backend = "litert"
        except Exception as exc:
            self._litert_interpreter = None
            self._load_error = f"Failed to load LiteRT model {path.name}: {exc}"

    def _infer_spec_from_shape(self, shape: list[Any], dtype_hint: Any) -> None:
        """Auto-detect NCHW vs NHWC, channels (3 or 4), spatial size, and dtype."""
        dtype_str = str(dtype_hint).lower()
        if "uint8" in dtype_str:
            self.spec.dtype = "uint8"
        else:
            self.spec.dtype = "float32"

        if len(shape) != 4:
            return
        d1, d2, d3 = shape[1], shape[2], shape[3]
        if d1 in (3, 4) and isinstance(d2, (int, np.integer)) and isinstance(d3, (int, np.integer)) and d2 == d3:
            self.spec.layout = "NCHW"
            self.spec.channels = int(d1)
            self.spec.input_size = int(d2)
        elif d3 in (3, 4) and isinstance(d1, (int, np.integer)) and isinstance(d2, (int, np.integer)) and d1 == d2:
            self.spec.layout = "NHWC"
            self.spec.channels = int(d3)
            self.spec.input_size = int(d1)

    @property
    def is_loaded(self) -> bool:
        return self._session is not None or self._litert_interpreter is not None

    @classmethod
    def probe_status(cls, models_dir: Optional[str | Path] = None) -> EngineStatus:
        """Inspect weights & runtime availability without instantiating/disposing heavy ML sessions."""
        target_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        resolved = _discover_model_in_dir(target_dir)

        if resolved is None:
            if ort is None and LiteRTInterpreter is None:
                runtime_str = "missing-onnxruntime"
                msg = (
                    "Neither onnxruntime nor ai-edge-litert is installed. "
                    "Install with `pip install onnxruntime`."
                )
            else:
                runtime_str = (
                    f"onnxruntime-{ort.__version__}" if ort is not None else "ai-edge-litert"
                )
                msg = (
                    f"No .onnx (or .tflite) model weights found in {target_dir}. "
                    "Run `python server/download_models.py --model chessq-lite` to download weights."
                )
            return EngineStatus(
                engine_id=cls.engine_id,
                name=cls.name,
                description=cls.description,
                ready=False,
                model_loaded=False,
                requires_weights=True,
                runtime=runtime_str,
                details={
                    "backend": "none",
                    "modelsDir": str(target_dir),
                    "modelPath": None,
                    "providers": _select_ort_providers() if ort is not None else [],
                    "classOrder": list(PIECE_CLASSES),
                    "message": msg,
                },
            )

        suffix = resolved.suffix.lower()
        backend = "onnxruntime" if suffix == ".onnx" else ("litert" if suffix == ".tflite" else "none")
        runtime_str = (
            f"onnxruntime-{ort.__version__}"
            if backend == "onnxruntime" and ort is not None
            else ("ai-edge-litert" if backend == "litert" else "missing-onnxruntime")
        )
        providers = _select_ort_providers() if backend == "onnxruntime" else (["LiteRTCPU"] if backend == "litert" else [])

        sha_err = _verify_catalog_sha256(resolved)
        if sha_err is not None:
            return EngineStatus(
                engine_id=cls.engine_id,
                name=cls.name,
                description=cls.description,
                ready=False,
                model_loaded=False,
                requires_weights=True,
                runtime=runtime_str,
                details={
                    "backend": "none",
                    "modelsDir": str(target_dir),
                    "modelPath": str(resolved),
                    "providers": providers,
                    "classOrder": list(PIECE_CLASSES),
                    "message": sha_err,
                },
            )

        cache_key = _file_cache_key(resolved)
        cached_loaded = False
        if backend == "onnxruntime" and cache_key is not None:
            with _CACHE_LOCK:
                cached_loaded = cache_key in _ORT_SESSION_CACHE

        return EngineStatus(
            engine_id=cls.engine_id,
            name=cls.name,
            description=cls.description,
            ready=backend in ("onnxruntime", "litert"),
            model_loaded=cached_loaded,
            requires_weights=True,
            runtime=runtime_str,
            details={
                "backend": backend,
                "modelsDir": str(target_dir),
                "modelPath": str(resolved),
                "providers": providers,
                "classOrder": list(PIECE_CLASSES),
                "message": (
                    f"Model cached ({resolved.name}) via {backend}."
                    if cached_loaded
                    else f"Model weights ready ({resolved.name}) via {backend} (loads on session start)."
                ),
            },
        )

    def get_status(self) -> EngineStatus:
        if self._backend == "litert":
            runtime_str = "ai-edge-litert"
        elif ort is not None:
            runtime_str = f"onnxruntime-{ort.__version__}"
        else:
            runtime_str = "missing-onnxruntime"

        return EngineStatus(
            engine_id=self.engine_id,
            name=self.name,
            description=self.description,
            ready=self.is_loaded,
            model_loaded=self.is_loaded,
            requires_weights=True,
            runtime=runtime_str,
            details={
                "backend": self._backend,
                "modelsDir": str(self.models_dir),
                "modelPath": str(self._resolved_model_path) if self._resolved_model_path else None,
                "providers": self._providers,
                "inputSize": self.spec.input_size,
                "layout": self.spec.layout,
                "channels": self.spec.channels,
                "dtype": self.spec.dtype,
                "normalization": self.spec.normalization,
                "classOrder": list(PIECE_CLASSES),
                "message": (
                    f"Model loaded ({self._resolved_model_path.name}) via {self._backend}."
                    if self.is_loaded and self._resolved_model_path is not None
                    else (self._load_error or "Model weights not loaded.")
                ),
            },
        )

    def preprocess(self, image_rgb: np.ndarray) -> np.ndarray:
        """Resize, convert RGB/RGBA, normalize, and format into batched NCHW or NHWC tensor."""
        size = self.spec.input_size
        pil_img = Image.fromarray(np.ascontiguousarray(image_rgb, dtype=np.uint8)).resize(
            (size, size), Image.Resampling.BILINEAR
        )
        if self.spec.channels == 4:
            pil_img = pil_img.convert("RGBA")
        else:
            pil_img = pil_img.convert("RGB")

        arr = np.asarray(pil_img)

        if self.spec.dtype == "uint8":
            tensor = arr.astype(np.uint8)
            if self.spec.layout == "NCHW":
                tensor = np.transpose(tensor, (2, 0, 1))
            return np.ascontiguousarray(tensor[None, ...], dtype=np.uint8)

        f = arr.astype(np.float32) / 255.0
        if self.spec.normalization == "imagenet" and self.spec.channels == 3:
            f = (f - IMAGENET_MEAN) / IMAGENET_STD
        elif self.spec.normalization == "neg_one_to_one":
            f = f * 2.0 - 1.0
        elif self.spec.normalization == "none":
            f = arr.astype(np.float32)

        if self.spec.layout == "NCHW":
            tensor = np.transpose(f, (2, 0, 1))[None, ...]
        else:
            tensor = f[None, ...]
        return np.ascontiguousarray(tensor, dtype=np.float32)

    def _postprocess_outputs(
        self,
        raw_outputs: list[np.ndarray],
    ) -> tuple[Optional[list[list[float]]], Optional[list[list[float]]], float]:
        """Select outputs by shape/length (never positional index) and normalize to 64x13 probs."""
        probs_64x13: Optional[list[list[float]]] = None
        detected_corners: Optional[list[list[float]]] = None
        confidence = 0.0

        for out in raw_outputs:
            arr = np.nan_to_num(
                np.asarray(out, dtype=np.float32),
                nan=0.0,
                posinf=50.0,
                neginf=-50.0,
            )
            squeezed = np.squeeze(arr, axis=0) if arr.ndim >= 3 and arr.shape[0] == 1 else arr

            # Piece logits or calibrated probabilities: (64, 13) or (8, 8, 13) -> len 832
            if squeezed.shape == (64, 13) or squeezed.shape == (8, 8, 13):
                mat = squeezed.reshape(64, 13)
                row_sums = np.sum(mat, axis=1)
                is_prob = bool(
                    np.all(mat >= -1e-4)
                    and np.all(mat <= 1.0 + 1e-4)
                    and np.allclose(row_sums, 1.0, atol=1e-2)
                )
                prob_mat = np.clip(mat, 0.0, 1.0) if is_prob else _softmax(mat, axis=-1)

                if self.spec.class_order_to_canonical is not None:
                    perm = self.spec.class_order_to_canonical
                    if len(perm) == 13:
                        prob_mat = prob_mat[:, perm]

                prob_mat = np.nan_to_num(prob_mat, nan=0.0, posinf=1.0, neginf=0.0)
                prob_mat = prob_mat / np.maximum(np.sum(prob_mat, axis=1, keepdims=True), 1e-12)
                probs_64x13 = prob_mat.tolist()
                confidence = float(np.clip(np.mean(np.max(prob_mat, axis=1)), 0.0, 1.0))

            # Direct 4x2 outer corners output
            elif squeezed.shape == (4, 2):
                detected_corners = np.clip(squeezed, 0.0, 1.0).tolist()

            # Square positions (64, 3) -> (x, y, sigma) in FEN order: extrapolate outer corners
            elif squeezed.shape == (64, 3) and detected_corners is None:
                pts = squeezed[:, :2]
                # Extrapolate half-square outward from a8(0), h8(7), h1(63), a1(56)
                dx_top = (pts[7] - pts[0]) / 7.0
                dx_bot = (pts[63] - pts[56]) / 7.0
                dy_left = (pts[56] - pts[0]) / 7.0
                dy_right = (pts[63] - pts[7]) / 7.0
                corners = np.array(
                    [
                        pts[0] - 0.5 * dx_top - 0.5 * dy_left,
                        pts[7] + 0.5 * dx_top - 0.5 * dy_right,
                        pts[63] + 0.5 * dx_bot + 0.5 * dy_right,
                        pts[56] - 0.5 * dx_bot + 0.5 * dy_left,
                    ],
                    dtype=np.float32,
                )
                detected_corners = np.clip(corners, 0.0, 1.0).tolist()

        return probs_64x13, detected_corners, confidence

    def _compute_motion(self, img_rgb: np.ndarray) -> tuple[float, bool]:
        curr_gray = _to_motion_gray(img_rgb, use_cv2=False)
        if self._prev_motion_gray is None:
            self._prev_motion_gray = curr_gray
            return 0.0, False
        abs_diff = np.abs(curr_gray - self._prev_motion_gray)
        self._prev_motion_gray = curr_gray
        moving_mask = abs_diff > 16.0
        moving_area = float(np.mean(moving_mask))
        mean_delta = float(np.mean(np.maximum(0.0, abs_diff - 6.0))) / 255.0
        motion_score = float(
            np.clip(0.65 * min(1.0, moving_area * 3.5) + 0.35 * min(1.0, mean_delta * 8.0), 0.0, 1.0)
        )
        blob_ratio = _largest_blob_ratio(moving_mask, use_cv2=False)
        is_hand = (motion_score >= self.config.hand_threshold) or (blob_ratio >= 0.06)
        return motion_score, is_hand

    def _run_inference(self, tensor: np.ndarray) -> list[np.ndarray]:
        if self._backend == "onnxruntime" and self._session is not None and self._input_name is not None:
            return list(self._session.run(self._output_names, {self._input_name: tensor}))

        if self._backend == "litert" and self._litert_interpreter is not None:
            with self._litert_lock:
                in_details = self._litert_interpreter.get_input_details()
                out_details = self._litert_interpreter.get_output_details()
                self._litert_interpreter.set_tensor(in_details[0]["index"], tensor)
                self._litert_interpreter.invoke()
                return [self._litert_interpreter.get_tensor(od["index"]).copy() for od in out_details]

        return []

    def analyze(
        self,
        frame_rgb: np.ndarray,
        timestamp: Optional[int] = None,
    ) -> VisionObservation:
        t0 = time.perf_counter()
        ts = timestamp if timestamp is not None else self.now_ms()
        h, w = frame_rgb.shape[:2]

        corners_px, norm_corners, used_fallback = resolve_corners_px(self.config.corners, w, h)
        warped_input = self.spec.warp_before_inference and not used_fallback
        if warped_input:
            model_input_rgb = warp_board_perspective(
                frame_rgb,
                corners_px,
                output_size=WARP_SIZE,
                orientation=self.config.orientation,
            )
        else:
            model_input_rgb = frame_rgb

        motion_score, is_hand_present = self._compute_motion(model_input_rgb)

        if not self.is_loaded:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return VisionObservation(
                engine_id=self.engine_id,
                timestamp=ts,
                latency_ms=latency_ms,
                motion_score=motion_score,
                is_hand_present=is_hand_present,
                diff_scores=None,
                probs=None,
                detected_corners=None if used_fallback else norm_corners,
                confidence=0.0,
                warning=self._load_error or "Neural model weights not loaded.",
            )

        tensor = self.preprocess(model_input_rgb)
        raw_outputs = self._run_inference(tensor)
        probs, model_corners, confidence = self._postprocess_outputs(raw_outputs)

        # When inference ran on the unwarped frame from Black's perspective, rotate
        # square predictions and model-detected corners 180° into canonical a8..h1 order.
        if not warped_input and self.config.orientation == "black":
            if probs is not None:
                probs = probs[::-1]
            if model_corners is not None and len(model_corners) == 4:
                c0, c1, c2, c3 = model_corners
                model_corners = [c2, c3, c0, c1]

        # When the input was pre-warped to 512x512, model_corners live in warped crop space,
        # NOT full-frame coordinates — preserve the full-frame norm_corners instead.
        if warped_input:
            detected_corners = norm_corners
        else:
            detected_corners = model_corners or (None if used_fallback else norm_corners)

        if is_hand_present:
            confidence = min(confidence, 0.20)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        overlay_b64: Optional[str] = None
        if self.config.include_debug_overlay:
            overlay_b64 = render_board_debug_overlay(
                model_input_rgb,
                engine_id=self.engine_id,
                diff_scores=None,
                motion_score=motion_score,
                is_hand_present=is_hand_present,
                latency_ms=latency_ms,
            )

        return VisionObservation(
            engine_id=self.engine_id,
            timestamp=ts,
            latency_ms=latency_ms,
            motion_score=motion_score,
            is_hand_present=is_hand_present,
            diff_scores=None,
            probs=probs,
            detected_corners=detected_corners,
            confidence=confidence,
            debug_overlay_jpeg_b64=overlay_b64,
        )

    def dispose(self) -> None:
        self._session = None
        self._litert_interpreter = None
        self._prev_motion_gray = None
