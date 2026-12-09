"""Shared synthetic chessboard generators and fixtures for server CV tests."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import sys
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

FILES = "abcdefgh"
RANKS = "87654321"

STARTING_POSITION: dict[str, str] = {
    "a8": "bR", "b8": "bN", "c8": "bB", "d8": "bQ", "e8": "bK", "f8": "bB", "g8": "bN", "h8": "bR",
    "a7": "bP", "b7": "bP", "c7": "bP", "d7": "bP", "e7": "bP", "f7": "bP", "g7": "bP", "h7": "bP",
    "a2": "wP", "b2": "wP", "c2": "wP", "d2": "wP", "e2": "wP", "f2": "wP", "g2": "wP", "h2": "wP",
    "a1": "wR", "b1": "wN", "c1": "wB", "d1": "wQ", "e1": "wK", "f1": "wB", "g1": "wN", "h1": "wR",
}


def square_to_index(sq: str) -> int:
    """Convert algebraic square name (e.g. 'e2') to FEN row-major index 0..63 (a8=0, h1=63)."""
    file_idx = FILES.index(sq[0])
    rank_idx = RANKS.index(sq[1])
    return rank_idx * 8 + file_idx


def render_synthetic_board(
    pieces: Optional[dict[str, str]] = None,
    *,
    size: int = 512,
    brightness_shift: float = 0.0,
    contrast_scale: float = 1.0,
    hand_box: Optional[tuple[float, float, float, float]] = None,
) -> np.ndarray:
    """Render a crisp synthetic 8x8 top-down wooden chessboard with optional pieces & hand."""
    img = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(img)
    cell = size / 8.0

    light_sq = (232, 208, 174)
    dark_sq = (156, 102, 62)

    for r in range(8):
        for c in range(8):
            x0, y0 = int(round(c * cell)), int(round(r * cell))
            x1, y1 = int(round((c + 1) * cell)), int(round((r + 1) * cell))
            color = light_sq if (r + c) % 2 == 0 else dark_sq
            draw.rectangle([x0, y0, x1, y1], fill=color)

    if pieces:
        for sq, code in pieces.items():
            idx = square_to_index(sq)
            r, c = divmod(idx, 8)
            cx = (c + 0.5) * cell
            cy = (r + 0.5) * cell
            is_white = code.startswith("w")
            kind = code[1]
            radius = cell * (0.30 if kind == "P" else 0.36)

            base_fill = (248, 244, 232) if is_white else (36, 30, 28)
            outline = (40, 35, 30) if is_white else (215, 200, 180)
            inner_fill = (225, 218, 200) if is_white else (65, 55, 50)

            draw.ellipse(
                [cx - radius, cy - radius, cx + radius, cy + radius],
                fill=base_fill,
                outline=outline,
                width=2,
            )
            inner_r = radius * 0.52
            draw.ellipse(
                [cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r],
                fill=inner_fill,
                outline=outline,
                width=1,
            )

    if hand_box is not None:
        x0, y0, x1, y1 = hand_box
        # Draw a realistic skin-toned hand/arm polygon occluding multiple squares
        draw.rounded_rectangle(
            [int(x0 * size), int(y0 * size), int(x1 * size), int(y1 * size)],
            radius=int(0.04 * size),
            fill=(206, 152, 122),
            outline=(140, 95, 72),
            width=3,
        )

    arr = np.asarray(img, dtype=np.float32)
    if contrast_scale != 1.0 or brightness_shift != 0.0:
        arr = (arr - 128.0) * contrast_scale + 128.0 + brightness_shift
    return np.clip(arr, 0, 255).astype(np.uint8)


def project_board_onto_table(
    board_rgb: np.ndarray,
    *,
    canvas_w: int = 800,
    canvas_h: int = 600,
    corners_norm: Optional[list[list[float]]] = None,
    border_px: int = 12,
) -> tuple[np.ndarray, list[list[float]]]:
    """Project a top-down board onto a dark table canvas using a perspective homography."""
    if corners_norm is None:
        corners_norm = [
            [0.20, 0.14],  # a8 (TL)
            [0.80, 0.16],  # h8 (TR)
            [0.88, 0.88],  # h1 (BR)
            [0.12, 0.86],  # a1 (BL)
        ]

    # Slightly textured tabletop background
    rng = np.random.default_rng(42)
    table = np.full((canvas_h, canvas_w, 3), (42, 48, 56), dtype=np.int16)
    noise = rng.integers(-4, 5, size=(canvas_h, canvas_w, 3), dtype=np.int16)
    canvas = np.clip(table + noise, 0, 255).astype(np.uint8)

    bh, bw = board_rgb.shape[:2]
    src = np.array(
        [[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]],
        dtype=np.float32,
    )
    dst = np.array(
        [[pt[0] * (canvas_w - 1), pt[1] * (canvas_h - 1)] for pt in corners_norm],
        dtype=np.float32,
    )

    # Optional thin dark wood frame around the board
    if border_px > 0:
        center = dst.mean(axis=0)
        expanded = center + (dst - center) * (1.0 + border_px / 240.0)
        cv2.fillConvexPoly(canvas, expanded.astype(np.int32), (62, 42, 26))

    homography = cv2.getPerspectiveTransform(src, dst)
    warped_board = cv2.warpPerspective(board_rgb, homography, (canvas_w, canvas_h))

    mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst.astype(np.int32), 255)
    canvas[mask > 0] = warped_board[mask > 0]
    return canvas, corners_norm


def encode_jpeg_bytes(rgb: np.ndarray, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def encode_jpeg_b64(rgb: np.ndarray, quality: int = 92) -> str:
    return base64.b64encode(encode_jpeg_bytes(rgb, quality=quality)).decode("ascii")


@pytest.fixture
def start_pieces() -> dict[str, str]:
    return dict(STARTING_POSITION)
