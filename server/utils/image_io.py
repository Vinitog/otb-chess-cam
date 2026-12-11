"""Fast JPEG/PNG decoding, base64 helpers, and diagnostic debug overlay rendering."""

from __future__ import annotations

import base64
import io
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - fallback path tested separately
    cv2 = None  # type: ignore

FILES = "abcdefgh"
RANKS = "87654321"

MAX_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MiB compressed payload limit
MAX_BASE64_CHARS = 5_600_000  # ~5.6 MB (~4 MiB decoded + optional data URL prefix)
MIN_IMAGE_DIM = 16
MAX_IMAGE_DIM = 4096
MAX_IMAGE_PIXELS = 16_777_216  # 16 megapixels (4096 x 4096)
MAX_OVERLAY_EDGE = 1024

# Restrict Pillow's global decompression-bomb pixel ceiling as defense-in-depth
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class ImagePayloadTooLargeError(ValueError):
    """Raised when a compressed or base64-encoded image exceeds server payload limits."""


def strip_data_url_prefix(b64_str: str) -> str:
    """Strip an optional data:image/...;base64, prefix from a base64 string."""
    if "," in b64_str and b64_str.lstrip().startswith("data:"):
        return b64_str.split(",", 1)[1]
    return b64_str


def _validate_image_dimensions(width: int, height: int) -> None:
    if (
        width < MIN_IMAGE_DIM
        or height < MIN_IMAGE_DIM
        or width > MAX_IMAGE_DIM
        or height > MAX_IMAGE_DIM
        or (width * height) > MAX_IMAGE_PIXELS
    ):
        raise ValueError(
            f"Image dimensions {width}x{height} are outside allowed bounds "
            f"([{MIN_IMAGE_DIM}, {MAX_IMAGE_DIM}] per side, max {MAX_IMAGE_PIXELS} pixels)"
        )


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode JPEG/PNG/WebP bytes into an HxWx3 uint8 RGB numpy array."""
    if not data:
        raise ValueError("Empty image payload")
    if len(data) > MAX_IMAGE_BYTES:
        raise ImagePayloadTooLargeError(
            f"Image payload ({len(data)} bytes) exceeds maximum allowed size of {MAX_IMAGE_BYTES} bytes"
        )

    # Lazily inspect image header via Pillow BEFORE decoding pixels to prevent
    # decompression bombs (including OpenCV's much larger 2^30 pixel default ceiling).
    try:
        with Image.open(io.BytesIO(data)) as header_img:
            width, height = header_img.size
    except Image.DecompressionBombError as exc:
        raise ValueError(
            f"Image exceeds maximum allowed pixel count ({MAX_IMAGE_PIXELS}): {exc}"
        ) from exc
    except Exception as exc:
        raise ValueError(f"Unable to inspect image header: {exc}") from exc

    _validate_image_dimensions(int(width), int(height))

    if cv2 is not None:
        try:
            buf = np.frombuffer(data, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is not None and bgr.size > 0:
                bh, bw = bgr.shape[:2]
                _validate_image_dimensions(int(bw), int(bh))
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except ValueError:
            raise
        except Exception:
            # Corrupt or unsupported payload for OpenCV: fall through to Pillow
            pass

    # Fallback via Pillow (also handles formats OpenCV might miss)
    try:
        with Image.open(io.BytesIO(data)) as img:
            transposed = ImageOps.exif_transpose(img)
            rgb = transposed.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError("Decoded image is not 3-channel RGB")
            _validate_image_dimensions(int(arr.shape[1]), int(arr.shape[0]))
            return arr
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Unable to decode image bytes: {exc}") from exc


def decode_base64_image(b64_str: str) -> np.ndarray:
    """Decode a base64-encoded image string into an HxWx3 uint8 RGB array."""
    if not b64_str:
        raise ValueError("Empty base64 image payload")
    if len(b64_str) > MAX_BASE64_CHARS:
        raise ImagePayloadTooLargeError(
            f"Base64 image payload ({len(b64_str)} chars) exceeds maximum allowed length of {MAX_BASE64_CHARS}"
        )
    cleaned = strip_data_url_prefix(b64_str.strip())
    if not cleaned:
        raise ValueError("Empty base64 image payload")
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
    """Render detected board corners on the raw camera frame as base64 JPEG (<=1024px edge)."""
    h, w = frame_rgb.shape[:2]
    img = Image.fromarray(np.ascontiguousarray(frame_rgb, dtype=np.uint8)).convert("RGB")
    max_dim = max(h, w)
    if max_dim > MAX_OVERLAY_EDGE:
        scale = MAX_OVERLAY_EDGE / float(max_dim)
        w = max(1, int(round(w * scale)))
        h = max(1, int(round(h * scale)))
        img = img.resize((w, h), Image.Resampling.BILINEAR)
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
