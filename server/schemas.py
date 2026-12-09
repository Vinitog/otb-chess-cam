"""Pydantic schemas for the OTB Chess Cam companion CV server API and WebSocket protocol."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


EngineId = Literal["classical_opencv", "onnx_square_query", "yolo_stub"]


def _validate_corners(
    corners: Optional[list[list[float]]],
) -> Optional[list[list[float]]]:
    if corners is None:
        return None
    if len(corners) != 4:
        raise ValueError("corners must contain exactly 4 [x, y] points")
    for pt in corners:
        if len(pt) != 2:
            raise ValueError("each corner must be a 2-element [x, y] list")
    return [[float(pt[0]), float(pt[1])] for pt in corners]


class WSConfigMessage(BaseModel):
    """WebSocket configuration message sent by client."""

    type: Literal["config"] = "config"
    engine: str = Field(
        default="classical_opencv",
        description="Engine id: classical_opencv | onnx_square_query | yolo_stub",
    )
    corners: Optional[list[list[float]]] = Field(
        default=None,
        description="4 board corners [[x, y], ...] clockwise from a8 (TL, TR, BR, BL), normalized 0..1 or pixels",
    )
    fen: Optional[str] = Field(default=None, description="Current expected FEN string")
    resetReference: bool = Field(
        default=False,
        description="If true, clear reference frame so the next still frame becomes the new reference",
    )
    includeDebugOverlay: bool = Field(
        default=False,
        description="If true, attach base64 JPEG diagnostic overlay to responses",
    )
    autoDetectCorners: bool = Field(
        default=False,
        description="If true and corners are not set, attempt automatic board corner detection",
    )
    orientation: Literal["white", "black"] = Field(default="white")

    @field_validator("corners")
    @classmethod
    def check_corners(cls, v: Optional[list[list[float]]]) -> Optional[list[list[float]]]:
        return _validate_corners(v)


class WSFrameMessage(BaseModel):
    """WebSocket base64-encoded image frame message."""

    type: Literal["frame"] = "frame"
    jpeg_b64: Optional[str] = None
    image_b64: Optional[str] = None
    timestamp: Optional[int] = None
    includeDebugOverlay: Optional[bool] = None


class AnalyzeJsonRequest(BaseModel):
    """JSON body for POST /api/cv/analyze."""

    engine: str = Field(default="classical_opencv")
    jpeg_b64: Optional[str] = Field(default=None, description="Base64-encoded JPEG/PNG image")
    image_b64: Optional[str] = Field(default=None, description="Alias for jpeg_b64")
    reference_jpeg_b64: Optional[str] = Field(
        default=None,
        description="Optional reference frame (base64 JPEG/PNG) for stateless diff comparison",
    )
    corners: Optional[list[list[float]]] = Field(default=None)
    fen: Optional[str] = Field(default=None)
    timestamp: Optional[int] = Field(default=None)
    session_id: Optional[str] = Field(
        default=None,
        description="Optional stateful session key to keep reference/motion state across HTTP calls",
    )
    reset_reference: bool = Field(default=False)
    include_debug_overlay: bool = Field(default=False)
    auto_detect_corners: bool = Field(default=False)
    orientation: Literal["white", "black"] = Field(default="white")

    @field_validator("corners")
    @classmethod
    def check_corners(cls, v: Optional[list[list[float]]]) -> Optional[list[list[float]]]:
        return _validate_corners(v)


class AutoCornersJsonRequest(BaseModel):
    """JSON body for POST /api/cv/auto-corners."""

    jpeg_b64: Optional[str] = None
    image_b64: Optional[str] = None
    include_debug_overlay: bool = False


class BoardObservationResponse(BaseModel):
    """Canonical CV response shared across WebSocket and REST endpoints."""

    engineId: str
    timestamp: int
    latencyMs: float
    motionScore: float = Field(ge=0.0, le=1.0)
    isHandPresent: bool
    diffScores: Optional[list[float]] = None
    probs: Optional[list[list[float]]] = None
    detectedCorners: Optional[list[list[float]]] = None
    confidence: float = Field(ge=0.0, le=1.0)
    debugOverlayJpegB64: Optional[str] = None
    warning: Optional[str] = None


class AutoCornersResponse(BaseModel):
    """Response payload for POST /api/cv/auto-corners."""

    detectedCorners: Optional[list[list[float]]] = None
    confidence: float = Field(ge=0.0, le=1.0)
    latencyMs: float
    method: str
    debugOverlayJpegB64: Optional[str] = None


class EngineHealthInfo(BaseModel):
    """Status descriptor for a registered CV engine."""

    id: str
    name: str
    description: str
    ready: bool
    modelLoaded: bool
    requiresWeights: bool
    runtime: str
    details: dict[str, Any] = Field(default_factory=dict)


class RuntimeInfo(BaseModel):
    """Availability and version info for a Python ML/CV runtime."""

    installed: bool
    version: Optional[str] = None
    providers: Optional[list[str]] = None


class GpuInfo(BaseModel):
    """Detected GPU / accelerator availability."""

    available: bool
    backends: list[str] = Field(default_factory=list)
    devices: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response payload for GET /api/health."""

    status: Literal["ok", "degraded"] = "ok"
    version: str
    engines: list[EngineHealthInfo]
    runtimes: dict[str, RuntimeInfo]
    gpu: GpuInfo
