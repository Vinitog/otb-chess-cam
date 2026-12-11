"""Pydantic schemas for the OTB Chess Cam companion CV server API and WebSocket protocol."""

from __future__ import annotations

from typing import Any, Literal, Optional, Union
import math
from pydantic import BaseModel, Field, field_validator

from server.utils.image_io import MAX_BASE64_CHARS


EngineId = Literal["classical_opencv", "onnx_square_query", "yolo_stub"]


def _validate_corners(
    corners: Optional[list[list[float]]],
) -> Optional[list[list[float]]]:
    if corners is None:
        return None
    if not isinstance(corners, list) or len(corners) != 4:
        raise ValueError("corners must contain exactly 4 [x, y] points")

    pts: list[list[float]] = []
    for pt in corners:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError("each corner must be a 2-element [x, y] list")
        x_raw, y_raw = pt[0], pt[1]
        if isinstance(x_raw, bool) or isinstance(y_raw, bool):
            raise ValueError("corner coordinates must be finite numbers, not booleans")
        try:
            x = float(x_raw)
            y = float(y_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("corner coordinates must be numeric") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("corner coordinates must be finite (no NaN or Infinity)")
        pts.append([x, y])

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    if span <= 1e-4:
        raise ValueError("corners form a degenerate near-zero-size quadrilateral")

    # Shoelace polygon area
    area2 = 0.0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        area2 += x1 * y2 - x2 * y1
    area = 0.5 * abs(area2)
    scale_area = span * span
    if area < 1e-4 * scale_area:
        raise ValueError("corners are collinear or form a near-zero-area quadrilateral")

    # Strict convexity check: all 4 consecutive edge cross products must share the same non-zero sign.
    # Rejects collinear vertices, concave quads, and self-intersecting (bowtie) quads.
    cross_eps = 1e-6 * scale_area
    signs: list[int] = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if abs(cross) <= cross_eps:
            raise ValueError("corners contain collinear or duplicate points")
        signs.append(1 if cross > 0.0 else -1)

    if len(set(signs)) != 1:
        raise ValueError("corners must form a strictly convex quadrilateral")

    return pts


class WSConfigMessage(BaseModel):
    """WebSocket configuration message sent by client (partial updates preserve omitted fields)."""

    type: Literal["config"] = "config"
    engine: Optional[str] = Field(
        default=None,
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
    includeDebugOverlay: Optional[bool] = Field(
        default=None,
        description="If set, toggle base64 JPEG diagnostic overlay on responses",
    )
    autoDetectCorners: Optional[bool] = Field(
        default=None,
        description="If set and corners are not set, toggle automatic board corner detection",
    )
    orientation: Optional[Literal["white", "black"]] = Field(default=None)

    @field_validator("corners")
    @classmethod
    def check_corners(cls, v: Optional[list[list[float]]]) -> Optional[list[list[float]]]:
        return _validate_corners(v)


class WSFrameMessage(BaseModel):
    """WebSocket base64-encoded image frame message."""

    type: Literal["frame"] = "frame"
    jpeg_b64: Optional[str] = Field(default=None, max_length=MAX_BASE64_CHARS)
    image_b64: Optional[str] = Field(default=None, max_length=MAX_BASE64_CHARS)
    timestamp: Optional[int] = None
    includeDebugOverlay: Optional[bool] = None
    requestId: Optional[Union[str, int]] = None


class AnalyzeJsonRequest(BaseModel):
    """JSON body for POST /api/cv/analyze."""

    engine: str = Field(default="classical_opencv")
    jpeg_b64: Optional[str] = Field(
        default=None,
        max_length=MAX_BASE64_CHARS,
        description="Base64-encoded JPEG/PNG image",
    )
    image_b64: Optional[str] = Field(
        default=None,
        max_length=MAX_BASE64_CHARS,
        description="Alias for jpeg_b64",
    )
    reference_jpeg_b64: Optional[str] = Field(
        default=None,
        max_length=MAX_BASE64_CHARS,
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

    jpeg_b64: Optional[str] = Field(default=None, max_length=MAX_BASE64_CHARS)
    image_b64: Optional[str] = Field(default=None, max_length=MAX_BASE64_CHARS)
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
