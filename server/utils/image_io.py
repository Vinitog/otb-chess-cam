"""Fast JPEG/PNG decoding, base64 helpers, and diagnostic debug overlay rendering."""

from __future__ import annotations

import base64
import io
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - fallback path tested separately
    cv2 = None  # type: ignore

FILES = "abcdefgh"
RANKS = "87654321"


def strip_data_url_prefix(b64_str: str) -> str:
    """Strip an optional data:image/...;base64, prefix from a base64 string."""
    if "," in b64_str and b64_str.lstrip().startswith("data:"):
        return b64_str.split(",", 1)[1]
    return b64_str


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode JPEG/PNG/WebP bytes into an HxWx3 uint8 RGB numpy array."""
    if not data:
        raise ValueError("Empty image payload")

    if cv2 is not None:
        buf = np.frombuffer(data, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is not None and bgr.size > 0:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Fallback via Pillow (also handles formats OpenCV might miss)
    try:
        with Image.open(io.BytesIO(data)) as img:
            rgb = img.convert("RGB")
            return np.asarray(rgb, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"Unable to decode image bytes: {exc}") from exc


def decode_base64_image(b64_str: str) -> np.ndarray:
    """Decode a base64-encoded image string into an HxWx3 uint8 RGB array."""
    cleaned = strip_data_url_prefix(b64_str.strip())
    try:
        raw = base64.b64decode(cleaned, validate=False)
    except Exception as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    return decode_image_bytes(raw)


def encode_rgb_to_jpeg_b64(rgb: np.ndarray, quality: int = 80) -> str:
    """Encode an HxWx3 uint8 RGB array to a base64 JPEG string."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if cv2 is not None:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(
            ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        if ok:
            return base64.b64encode(encoded.tobytes()).decode("ascii")

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_board_debug_overlay(
    warped_rgb: np.ndarray,
    *,
    engine_id: str,
    diff_scores: Optional[list[float]] = None,
    motion_score: float = 0.0,
    is_hand_present: bool = False,
    latency_ms: float = 0.0,
) -> str:
    """Render an annotated 8x8 board overlay JPEG (base64) for visual debugging."""
    h, w = warped_rgb.shape[:2]
    img = Image.fromarray(np.ascontiguousarray(warped_rgb, dtype=np.uint8)).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    cell_w = w / 8.0
    cell_h = h / 8.0

    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            x0 = int(round(c * cell_w))
            y0 = int(round(r * cell_h))
            x1 = int(round((c + 1) * cell_w))
            y1 = int(round((r + 1) * cell_h))

            if diff_scores is not None and idx < len(diff_scores):
                score = float(diff_scores[idx])
                if score > 0.15:
                    alpha = int(min(180, max(35, score * 190)))
                    fill = (239, 68, 68, alpha) if score >= 0.45 else (245, 158, 11, alpha)
                    draw.rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], fill=fill)

            draw.rectangle([x0, y0, x1, y1], outline=(56, 189, 248, 150), width=1)
            label = f"{FILES[c]}{RANKS[r]}"
            draw.text((x0 + 3, y0 + 2), label, fill=(255, 255, 255, 220))
            if diff_scores is not None and idx < len(diff_scores) and diff_scores[idx] >= 0.1:
                draw.text(
                    (x0 + 3, y1 - 14),
                    f"{diff_scores[idx]:.2f}",
                    fill=(254, 240, 138, 240),
                )

    # Top status banner
    banner_color = (220, 38, 38, 200) if is_hand_present else (15, 23, 42, 190)
    draw.rectangle([0, 0, w, 22], fill=banner_color)
    status_text = (
        f"{engine_id} | motion={motion_score:.2f} | "
        f"{'HAND' if is_hand_present else 'CLEAR'} | {latency_ms:.1f}ms"
    )
    draw.text((6, 5), status_text, fill=(255, 255, 255, 255))

    composited = Image.alpha_composite(img, overlay).convert("RGB")
    return encode_rgb_to_jpeg_b64(np.asarray(composited, dtype=np.uint8), quality=78)


def render_corners_debug_overlay(
    frame_rgb: np.ndarray,
    corners: Optional[list[list[float]]],
    confidence: float,
) -> str:
    """Render detected board corners on the raw camera frame as base64 JPEG."""
    h, w = frame_rgb.shape[:2]
    img = Image.fromarray(np.ascontiguousarray(frame_rgb, dtype=np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(img)

    if corners and len(corners) == 4:
        pts = [(int(round(pt[0] * w)), int(round(pt[1] * h))) for pt in corners]
        labels = ["a8", "h8", "h1", "a1"]
        for i in range(4):
            draw.line([pts[i], pts[(i + 1) % 4]], fill=(34, 197, 94), width=3)
        for (px, py), lbl in zip(pts, labels):
            r = 6
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(239, 68, 68), outline=(255, 255, 255))
            draw.text((px + 8, py - 6), lbl, fill=(255, 255, 0))

    draw.rectangle([0, 0, w, 22], fill=(15, 23, 42))
    draw.text((6, 5), f"auto-corners | conf={confidence:.2f}", fill=(255, 255, 255))
    return encode_rgb_to_jpeg_b64(np.asarray(img, dtype=np.uint8), quality=80)
