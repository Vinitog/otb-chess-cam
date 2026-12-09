"""Ultralytics YOLO / custom object-detector scaffold for OTB Chess Cam.

Provides a drop-in adapter (`yolo_stub`) that checks for `ultralytics` and local `.pt` weights
in `server/models/` (e.g. `chess-pieces-yolo.pt`). When `ultralytics` or weights are absent,
it cleanly reports status and returns a well-formed stub observation without failing requests.
"""

from __future__ import annotations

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

try:
    from ultralytics import YOLO  # type: ignore
except ImportError:  # pragma: no cover
    YOLO = None  # type: ignore

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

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
        if not self.models_dir.is_dir():
            return None
        for candidate in sorted(self.models_dir.glob("*.pt")):
            if candidate.is_file():
                return candidate
        return None

    def _try_load(self) -> None:
        self._resolved_weights = self._discover_weights()
        if YOLO is None:
            self._message = (
                "ultralytics is not installed (optional dependency). "
                "Install with `pip install ultralytics` and place a .pt model in server/models/."
            )
            return
        if self._resolved_weights is None:
            self._message = (
                f"No YOLO .pt weights found in {self.models_dir}. "
                "Drop a trained chess YOLO .pt checkpoint into server/models/ to activate."
            )
            return
        try:
            self._model = YOLO(str(self._resolved_weights))
            self._message = f"Loaded YOLO weights: {self._resolved_weights.name}"
        except Exception as exc:
            self._model = None
            self._message = f"Failed to load YOLO weights: {exc}"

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
                warning=self._message,
            )

        # Active ultralytics inference path: map piece box bottom-center into 8x8 grid
        results = self._model.predict(warped, verbose=False)  # type: ignore[attr-defined]
        probs = np.zeros((64, 13), dtype=np.float32)
        probs[:, 0] = 0.85  # Empty prior

        names = getattr(self._model, "names", {})
        if results and len(results) > 0 and getattr(results[0], "boxes", None) is not None:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), conf, cls_idx in zip(xyxy, confs, clss):
                label = str(names.get(int(cls_idx), ""))
                piece_idx = YOLO_LABEL_TO_INDEX.get(label) or YOLO_LABEL_TO_INDEX.get(label.lower())
                if piece_idx is None:
                    continue
                # Use bottom-center (piece base) for accurate perspective square assignment
                cx = 0.5 * (x1 + x2)
                cy = y1 + 0.80 * (y2 - y1)
                col = int(np.clip(cx / (WARP_SIZE / 8.0), 0, 7))
                row = int(np.clip(cy / (WARP_SIZE / 8.0), 0, 7))
                sq = row * 8 + col
                if conf > probs[sq, piece_idx]:
                    probs[sq, piece_idx] = float(conf)
                    probs[sq, 0] = max(0.02, 1.0 - float(conf))

        probs = probs / np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)
        confidence = float(np.mean(np.max(probs, axis=1)))
        latency_ms = (time.perf_counter() - t0) * 1000.0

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
        )
