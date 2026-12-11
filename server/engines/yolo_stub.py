"""Ultralytics YOLO / custom object-detector scaffold for OTB Chess Cam.

Provides a drop-in adapter (`yolo_stub`) that checks for `ultralytics` and local `.pt` weights
in `server/models/` (e.g. `chess-pieces-yolo.pt`).

Security note: PyTorch `.pt` checkpoints rely on Python `pickle` deserialization, which can execute
arbitrary code when loading untrusted files. Therefore, `YoloStubEngine` does NOT auto-load
discovered `.pt` files from `server/models/` unless the operator explicitly opts in via
`OTB_ALLOW_UNVERIFIED_YOLO_PT=1` or passes an explicit `weights_path` programmatically.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Optional

import numpy as np

from server.engines.base import (
    BaseVisionEngine,
    EngineConfig,
    EngineStatus,
    PIECE_CLASSES,
    VisionObservation,
)
from server.engines.classical_opencv import (
    WARP_SIZE,
    _to_motion_gray,
    resolve_corners_px,
    warp_board_perspective,
)
from server.utils.image_io import render_board_debug_overlay

try:
    from ultralytics import YOLO  # type: ignore
except ImportError:  # pragma: no cover
    YOLO = None  # type: ignore

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ALLOW_UNVERIFIED_PT_ENV = "OTB_ALLOW_UNVERIFIED_YOLO_PT"

# Mapping from common Roboflow / ChessReD YOLO label names to canonical 13-class indices
YOLO_LABEL_TO_INDEX: dict[str, int] = {
    "white-pawn": 1,
    "wp": 1,
    "P": 1,
    "white-knight": 2,
    "wn": 2,
    "N": 2,
    "white-bishop": 3,
    "wb": 3,
    "B": 3,
    "white-rook": 4,
    "wr": 4,
    "R": 4,
    "white-queen": 5,
    "wq": 5,
    "Q": 5,
    "white-king": 6,
    "wk": 6,
    "K": 6,
    "black-pawn": 7,
    "bp": 7,
    "p": 7,
    "black-knight": 8,
    "bn": 8,
    "n": 8,
    "black-bishop": 9,
    "bb": 9,
    "b": 9,
    "black-rook": 10,
    "br": 10,
    "r": 10,
    "black-queen": 11,
    "bq": 11,
    "q": 11,
    "black-king": 12,
    "bk": 12,
    "k": 12,
}


def _discover_pt_in_dir(models_dir: Path) -> Optional[Path]:
    if not models_dir.is_dir():
        return None
    for candidate in sorted(models_dir.glob("*.pt")):
        if candidate.is_file():
            return candidate
    return None


def _allow_unverified_pt() -> bool:
    return os.environ.get(ALLOW_UNVERIFIED_PT_ENV, "").strip() == "1"


class YoloStubEngine(BaseVisionEngine):
    """Ultralytics YOLO piece-detector adapter / benchmark stub."""

    engine_id = "yolo_stub"
    name = "YOLO Piece Detector (Ultralytics Scaffold)"
    description = (
        "Scaffold for custom YOLOv8/YOLOv11 chess-piece detectors via ultralytics. "
        "Maps piece bounding-box base points onto the 8x8 warped board to emit 64x13 probabilities."
    )

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        *,
        weights_path: Optional[str | Path] = None,
        models_dir: Optional[str | Path] = None,
    ) -> None:
        super().__init__(config)
        self.models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        self._explicit_weights = Path(weights_path) if weights_path else None
        self._resolved_weights: Optional[Path] = None
        self._model: Optional[object] = None
        self._message: str = ""
        self._prev_motion_gray: Optional[np.ndarray] = None
        self._try_load()

    def _discover_weights(self) -> Optional[Path]:
        if self._explicit_weights is not None:
            return self._explicit_weights if self._explicit_weights.is_file() else None
        return _discover_pt_in_dir(self.models_dir)

    def _try_load(self) -> None:
        self._resolved_weights = self._discover_weights()
        if YOLO is None:
            self._message = (
                "ultralytics is not installed (optional dependency). "
                "Install with `pip install ultralytics`, place a trusted .pt model in server/models/, "
                f"and set {ALLOW_UNVERIFIED_PT_ENV}=1 to enable loading."
            )
            return
        if self._resolved_weights is None:
            self._message = (
                f"No YOLO .pt weights found in {self.models_dir}. "
                "Drop a trained chess YOLO .pt checkpoint into server/models/ and set "
                f"{ALLOW_UNVERIFIED_PT_ENV}=1 to activate."
            )
            return
        if self._explicit_weights is None and not _allow_unverified_pt():
            self._model = None
            self._message = (
                f"Found {self._resolved_weights.name}, but automatic loading of pickled PyTorch "
                f".pt checkpoints is disabled by default for security. Set {ALLOW_UNVERIFIED_PT_ENV}=1 "
                "if you trust this checkpoint (or pass weights_path programmatically)."
            )
            return
        try:
            self._model = YOLO(str(self._resolved_weights))
            self._message = f"Loaded YOLO weights: {self._resolved_weights.name}"
        except Exception as exc:
            self._model = None
            self._message = f"Failed to load YOLO weights: {exc}"

    @classmethod
    def probe_status(cls, models_dir: Optional[str | Path] = None) -> EngineStatus:
        """Inspect ultralytics & .pt weight readiness without deserializing pickle checkpoints."""
        target_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        resolved = _discover_pt_in_dir(target_dir)
        opt_in = _allow_unverified_pt()

        if YOLO is None:
            ready = False
            msg = (
                "ultralytics is not installed (optional dependency). "
                "Install with `pip install ultralytics`, place a trusted .pt model in server/models/, "
                f"and set {ALLOW_UNVERIFIED_PT_ENV}=1 to enable loading."
            )
        elif resolved is None:
            ready = False
            msg = (
                f"No YOLO .pt weights found in {target_dir}. "
                "Drop a trained chess YOLO .pt checkpoint into server/models/ and set "
                f"{ALLOW_UNVERIFIED_PT_ENV}=1 to activate."
            )
        elif not opt_in:
            ready = False
            msg = (
                f"Found {resolved.name}, but automatic loading of pickled PyTorch .pt checkpoints "
                f"is disabled by default for security. Set {ALLOW_UNVERIFIED_PT_ENV}=1 to opt in."
            )
        else:
            ready = True
            msg = f"YOLO weights ready ({resolved.name}); loads on session start."

        return EngineStatus(
            engine_id=cls.engine_id,
            name=cls.name,
            description=cls.description,
            ready=ready,
            model_loaded=False,
            requires_weights=True,
            runtime="ultralytics" if YOLO is not None else "stub (ultralytics not installed)",
            details={
                "modelsDir": str(target_dir),
                "weightsPath": str(resolved) if resolved else None,
                "unverifiedPtOptIn": opt_in,
                "classOrder": list(PIECE_CLASSES),
                "message": msg,
            },
        )

    def get_status(self) -> EngineStatus:
        return EngineStatus(
            engine_id=self.engine_id,
            name=self.name,
            description=self.description,
            ready=self._model is not None,
            model_loaded=self._model is not None,
            requires_weights=True,
            runtime="ultralytics" if YOLO is not None else "stub (ultralytics not installed)",
            details={
                "modelsDir": str(self.models_dir),
                "weightsPath": str(self._resolved_weights) if self._resolved_weights else None,
                "unverifiedPtOptIn": _allow_unverified_pt(),
                "classOrder": list(PIECE_CLASSES),
                "message": self._message,
            },
        )

    def _compute_motion(self, rgb: np.ndarray) -> tuple[float, bool]:
        curr = _to_motion_gray(rgb, use_cv2=False)
        if self._prev_motion_gray is None:
            self._prev_motion_gray = curr
            return 0.0, False
        diff = np.abs(curr - self._prev_motion_gray)
        self._prev_motion_gray = curr
        motion_score = float(np.clip(np.mean(diff > 16.0) * 2.5, 0.0, 1.0))
        return motion_score, motion_score >= self.config.hand_threshold

    def analyze(
        self,
        frame_rgb: np.ndarray,
        timestamp: Optional[int] = None,
    ) -> VisionObservation:
        t0 = time.perf_counter()
        ts = timestamp if timestamp is not None else self.now_ms()
        h, w = frame_rgb.shape[:2]
        corners_px, norm_corners, used_fallback = resolve_corners_px(self.config.corners, w, h)
        warped = warp_board_perspective(
            frame_rgb,
            corners_px,
            output_size=WARP_SIZE,
            orientation=self.config.orientation,
        )
        motion_score, is_hand = self._compute_motion(warped)

        if self._model is None:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            overlay_b64: Optional[str] = None
            if self.config.include_debug_overlay:
                overlay_b64 = render_board_debug_overlay(
                    warped,
                    engine_id=self.engine_id,
                    diff_scores=None,
                    motion_score=motion_score,
                    is_hand_present=is_hand,
                    latency_ms=latency_ms,
                )
            return VisionObservation(
                engine_id=self.engine_id,
                timestamp=ts,
                latency_ms=latency_ms,
                motion_score=motion_score,
                is_hand_present=is_hand,
                diff_scores=None,
                probs=None,
                detected_corners=None if used_fallback else norm_corners,
                confidence=0.0,
                debug_overlay_jpeg_b64=overlay_b64,
                warning=self._message,
            )

        # Ultralytics YOLO expects OpenCV BGR channel order when given a NumPy array
        warped_bgr = np.ascontiguousarray(warped[:, :, ::-1])
        results = self._model.predict(warped_bgr, verbose=False)  # type: ignore[attr-defined]
        probs = np.zeros((64, 13), dtype=np.float32)
        probs[:, 0] = 0.85  # Empty prior

        names = getattr(self._model, "names", {})
        detected_squares: set[int] = set()
        if results and len(results) > 0 and getattr(results[0], "boxes", None) is not None:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), conf_raw, cls_idx in zip(xyxy, confs, clss):
                conf = float(conf_raw)
                if not math.isfinite(conf) or conf <= 0.0:
                    continue
                conf = float(np.clip(conf, 0.0, 1.0))
                label = str(names.get(int(cls_idx), ""))
                piece_idx = YOLO_LABEL_TO_INDEX.get(label) or YOLO_LABEL_TO_INDEX.get(label.lower())
                if piece_idx is None:
                    continue
                # Use bottom-center (piece base) for accurate perspective square assignment
                cx = 0.5 * (float(x1) + float(x2))
                cy = float(y1) + 0.80 * (float(y2) - float(y1))
                col = int(np.clip(cx / (WARP_SIZE / 8.0), 0, 7))
                row = int(np.clip(cy / (WARP_SIZE / 8.0), 0, 7))
                sq = row * 8 + col
                if conf > probs[sq, piece_idx]:
                    probs[sq, piece_idx] = conf
                    detected_squares.add(sq)

        # Set empty-class probability ONCE per square with detections based on its strongest piece
        for sq in detected_squares:
            probs[sq, 0] = max(0.02, 1.0 - float(np.max(probs[sq, 1:])))

        probs = probs / np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)
        confidence = float(np.clip(np.mean(np.max(probs, axis=1)), 0.0, 1.0))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        overlay_b64 = None
        if self.config.include_debug_overlay:
            overlay_b64 = render_board_debug_overlay(
                warped,
                engine_id=self.engine_id,
                diff_scores=None,
                motion_score=motion_score,
                is_hand_present=is_hand,
                latency_ms=latency_ms,
            )

        return VisionObservation(
            engine_id=self.engine_id,
            timestamp=ts,
            latency_ms=latency_ms,
            motion_score=motion_score,
            is_hand_present=is_hand,
            diff_scores=None,
            probs=probs.tolist(),
            detected_corners=None if used_fallback else norm_corners,
            confidence=confidence,
            debug_overlay_jpeg_b64=overlay_b64,
        )

    def dispose(self) -> None:
        self._model = None
        self._prev_motion_gray = None
