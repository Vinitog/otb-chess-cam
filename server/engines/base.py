"""Base abstractions and shared types for pluggable server-side CV engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
import time
from typing import Any, Optional

import numpy as np

# Canonical 13-class piece ordering matching frontend SquareProbabilities:
# 0: empty, 1..6: White P,N,B,R,Q,K, 7..12: Black P,N,B,R,Q,K
PIECE_CLASSES: tuple[str, ...] = (
    "empty",
    "wP",
    "wN",
    "wB",
    "wR",
    "wQ",
    "wK",
    "bP",
    "bN",
    "bB",
    "bR",
    "bQ",
    "bK",
)

SQUARE_NAMES: tuple[str, ...] = tuple(
    f"{file_ch}{rank_ch}" for rank_ch in "87654321" for file_ch in "abcdefgh"
)


def _finite_float(val: float, default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else default


@dataclass
class EngineConfig:
    """Mutable per-session configuration for a CV engine."""

    corners: Optional[list[list[float]]] = None
    fen: Optional[str] = None
    include_debug_overlay: bool = False
    auto_detect_corners: bool = False
    orientation: str = "white"  # "white" (a8 at TL) or "black" (h1 at TL)
    motion_threshold: float = 0.045
    hand_threshold: float = 0.14


@dataclass
class EngineStatus:
    """Health and readiness status reported via /api/health and config_ack."""

    engine_id: str
    name: str
    description: str
    ready: bool
    model_loaded: bool
    requires_weights: bool
    runtime: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class VisionObservation:
    """Canonical observation returned by all CV engines."""

    engine_id: str
    timestamp: int
    latency_ms: float
    motion_score: float
    is_hand_present: bool
    diff_scores: Optional[list[float]] = None
    probs: Optional[list[list[float]]] = None
    detected_corners: Optional[list[list[float]]] = None
    confidence: float = 0.0
    debug_overlay_jpeg_b64: Optional[str] = None
    warning: Optional[str] = None

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize to the camelCase WebSocket / REST protocol contract."""
        motion_safe = _finite_float(self.motion_score, 0.0)
        conf_safe = _finite_float(self.confidence, 0.0)
        latency_safe = _finite_float(self.latency_ms, 0.0)
        payload: dict[str, Any] = {
            "engineId": self.engine_id,
            "timestamp": int(self.timestamp),
            "latencyMs": round(max(0.0, latency_safe), 2),
            "motionScore": round(float(np.clip(motion_safe, 0.0, 1.0)), 4),
            "isHandPresent": bool(self.is_hand_present),
            "diffScores": (
                [round(_finite_float(x, 0.0), 4) for x in self.diff_scores]
                if self.diff_scores is not None
                else None
            ),
            "probs": (
                [[round(_finite_float(p, 0.0), 5) for p in row] for row in self.probs]
                if self.probs is not None
                else None
            ),
            "detectedCorners": (
                [
                    [round(_finite_float(pt[0], 0.0), 5), round(_finite_float(pt[1], 0.0), 5)]
                    for pt in self.detected_corners
                ]
                if self.detected_corners is not None
                else None
            ),
            "confidence": round(float(np.clip(conf_safe, 0.0, 1.0)), 4),
        }
        if self.debug_overlay_jpeg_b64 is not None:
            payload["debugOverlayJpegB64"] = self.debug_overlay_jpeg_b64
        if self.warning is not None:
            payload["warning"] = self.warning
        return payload


class BaseVisionEngine(ABC):
    """Abstract base class for pluggable server-side board vision engines."""

    engine_id: str = "base"
    name: str = "Base Vision Engine"
    description: str = "Abstract vision engine."

    def __init__(self, config: Optional[EngineConfig] = None) -> None:
        self.config: EngineConfig = config or EngineConfig()

    def configure(self, config: EngineConfig) -> None:
        """Update session configuration."""
        self.config = config

    def reset_reference(self) -> None:
        """Clear any cached reference frame / temporal baseline."""
        return None

    def set_reference_frame(self, frame_rgb: np.ndarray) -> None:
        """Explicitly set the reference frame for diff-based engines."""
        return None

    @abstractmethod
    def analyze(
        self,
        frame_rgb: np.ndarray,
        timestamp: Optional[int] = None,
    ) -> VisionObservation:
        """Run CV analysis on an HxWx3 uint8 RGB camera frame."""

    def detect_corners(
        self,
        frame_rgb: np.ndarray,
    ) -> tuple[Optional[list[list[float]]], float, str]:
        """Optional automatic board corner detector returning (corners_norm, confidence, method)."""
        return None, 0.0, "unsupported"

    @abstractmethod
    def get_status(self) -> EngineStatus:
        """Return current availability, runtime, and model weight status."""

    @classmethod
    def probe_status(cls) -> EngineStatus:
        """Lightweight status probe for /api/health without instantiating heavy ML sessions."""
        engine = cls()
        try:
            return engine.get_status()
        finally:
            engine.dispose()

    def dispose(self) -> None:
        """Release any engine resources."""
        return None

    @staticmethod
    def now_ms() -> int:
        return int(time.time() * 1000)
