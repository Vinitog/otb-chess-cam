"""Classical OpenCV (with pure NumPy/PIL fallback) chess board vision engine.

Features:
- Perspective homography warp (cv2.getPerspectiveTransform / warpPerspective or PIL fallback)
- Lighting-normalized CIELAB + Sobel per-square change map (64 scores in a8..h1 order)
- Wake-on-Motion (WoM) stillness & hand-intrusion detection (dynamic motion + static occlusion)
- Multi-strategy automatic board corner detection (7x7 saddle corners + contour/grid scoring)
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from PIL import Image

from server.engines.base import BaseVisionEngine, EngineConfig, EngineStatus, VisionObservation
from server.utils.image_io import render_board_debug_overlay

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - fallback path exercised in unit tests
    cv2 = None  # type: ignore


WARP_SIZE = 512
SQUARE_SIZE = WARP_SIZE // 8  # 64px per square
SQUARE_MARGIN = 9  # Inner 46x46 patch (~72%) avoids piece overhang & grid jitter
MOTION_SIZE = 128


def order_quad_clockwise(pts: np.ndarray) -> np.ndarray:
    """Order 4 (x, y) points clockwise starting from top-left: [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    sums = pts.sum(axis=1)
    diffs = pts[:, 1] - pts[:, 0]  # y - x: smallest is TR, largest is BL

    tl = pts[int(np.argmin(sums))]
    br = pts[int(np.argmax(sums))]
    tr = pts[int(np.argmin(diffs))]
    bl = pts[int(np.argmax(diffs))]

    ordered = np.array([tl, tr, br, bl], dtype=np.float32)
    # Fallback to angular sort around centroid if two indices collided (heavily rotated quad)
    if len({tuple(p) for p in ordered.tolist()}) < 4:
        center = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        order = np.argsort(angles)
        ordered = pts[order]
        tl_idx = int(np.argmin(ordered.sum(axis=1)))
        ordered = np.roll(ordered, -tl_idx, axis=0)
    return ordered


def resolve_corners_px(
    corners: Optional[list[list[float]]],
    width: int,
    height: int,
) -> tuple[np.ndarray, list[list[float]], bool]:
    """Convert normalized (0..1) or pixel corners into pixel coords and normalized coords."""
    if corners is None or len(corners) != 4:
        px = np.array(
            [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]],
            dtype=np.float32,
        )
        norm = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        return px, norm, True

    arr = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    max_val = float(np.max(np.abs(arr)))
    if max_val <= 1.5:
        px = np.stack([arr[:, 0] * (width - 1.0), arr[:, 1] * (height - 1.0)], axis=1)
        norm = arr.tolist()
    else:
        px = arr.copy()
        norm = np.stack(
            [arr[:, 0] / max(1.0, width - 1.0), arr[:, 1] / max(1.0, height - 1.0)],
            axis=1,
        ).tolist()
    return px.astype(np.float32), norm, False


def _solve_pil_perspective_coeffs(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[float, ...]:
    """Solve 8-DOF inverse homography (dst -> src) for PIL Image.Transform.PERSPECTIVE."""
    matrix = []
    rhs = []
    for (xs, ys), (xd, yd) in zip(src_pts, dst_pts):
        matrix.append([xd, yd, 1.0, 0.0, 0.0, 0.0, -xs * xd, -xs * yd])
        rhs.append(xs)
        matrix.append([0.0, 0.0, 0.0, xd, yd, 1.0, -ys * xd, -ys * yd])
        rhs.append(ys)
    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    try:
        coeffs = np.linalg.solve(a, b)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Degenerate or collinear perspective corners: {exc}") from exc
    if not np.all(np.isfinite(coeffs)):
        raise ValueError("Perspective transform produced non-finite coefficients")
    return tuple(float(c) for c in coeffs)


def warp_board_perspective(
    frame_rgb: np.ndarray,
    corners_px: np.ndarray,
    output_size: int = WARP_SIZE,
    orientation: str = "white",
    use_cv2: bool = True,
) -> np.ndarray:
    """Warp the quadrilateral defined by corners_px to a square top-down RGB board image."""
    src = np.asarray(corners_px, dtype=np.float32).reshape(4, 2)
    dst = np.array(
        [
            [0.0, 0.0],
            [output_size - 1.0, 0.0],
            [output_size - 1.0, output_size - 1.0],
            [0.0, output_size - 1.0],
        ],
        dtype=np.float32,
    )

    if use_cv2 and cv2 is not None:
        homography = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(
            frame_rgb,
            homography,
            (output_size, output_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        coeffs = _solve_pil_perspective_coeffs(src, dst)
        pil_img = Image.fromarray(np.ascontiguousarray(frame_rgb, dtype=np.uint8))
        warped_pil = pil_img.transform(
            (output_size, output_size),
            Image.Transform.PERSPECTIVE,
            coeffs,
            resample=Image.Resampling.BILINEAR,
        )
        warped = np.asarray(warped_pil, dtype=np.uint8)

    if orientation == "black":
        warped = np.ascontiguousarray(np.rot90(warped, 2))
    return warped


def _rgb_to_lab_and_grad(
    rgb: np.ndarray,
    use_cv2: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute float32 (L, a, b, sobel_grad_mag) maps from an HxWx3 RGB array."""
    if use_cv2 and cv2 is not None:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_chan, a_chan, b_chan = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
        l_blur = cv2.GaussianBlur(l_chan, (3, 3), 0.6)
        gx = cv2.Sobel(l_blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(l_blur, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        return l_chan, a_chan, b_chan, grad

    # Pure NumPy perceptual fallback
    f = rgb.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    l_chan = 0.299 * r + 0.587 * g + 0.114 * b
    a_chan = 128.0 + 0.5 * (r - g)
    b_chan = 128.0 + 0.25 * (r + g) - 0.5 * b

    # 3x3 Sobel via slicing
    p = np.pad(l_chan, 1, mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    )
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    )
    grad = np.hypot(gx, gy)
    return l_chan, a_chan, b_chan, grad


def _to_motion_gray(rgb: np.ndarray, use_cv2: bool = True) -> np.ndarray:
    """Downsample and smooth an RGB image to a float32 MOTION_SIZE x MOTION_SIZE gray frame."""
    if use_cv2 and cv2 is not None:
        small = cv2.resize(rgb, (MOTION_SIZE, MOTION_SIZE), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return cv2.GaussianBlur(gray, (5, 5), 1.0)

    pil_small = Image.fromarray(rgb).convert("L").resize(
        (MOTION_SIZE, MOTION_SIZE), Image.Resampling.BILINEAR
    )
    return np.asarray(pil_small, dtype=np.float32)


def _largest_blob_ratio(mask: np.ndarray, use_cv2: bool = True) -> float:
    """Return the fraction of total pixels covered by the largest connected True component."""
    total = float(mask.size)
    if total <= 0:
        return 0.0
    if not np.any(mask):
        return 0.0

    if use_cv2 and cv2 is not None:
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        if num_labels <= 1:
            return 0.0
        max_area = float(np.max(stats[1:, cv2.CC_STAT_AREA]))
        return max_area / total

    # Pure NumPy coarse 8x8 block connectivity approximation
    h, w = mask.shape
    bh, bw = max(1, h // 8), max(1, w // 8)
    cropped = mask[: bh * 8, : bw * 8].reshape(8, bh, 8, bw)
    block_density = cropped.mean(axis=(1, 3))
    active = block_density > 0.35
    if not np.any(active):
        return float(mask.mean()) * 0.5
    # BFS on 8x8 grid
    visited = np.zeros((8, 8), dtype=bool)
    best_blocks = 0
    for r in range(8):
        for c in range(8):
            if active[r, c] and not visited[r, c]:
                stack = [(r, c)]
                visited[r, c] = True
                count = 0
                while stack:
                    cr, cc = stack.pop()
                    count += 1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < 8 and 0 <= nc < 8 and active[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            stack.append((nr, nc))
                best_blocks = max(best_blocks, count)
    return (best_blocks / 64.0) * float(np.mean(block_density[active]))


def _score_warped_checkerboard(gray_256: np.ndarray) -> float:
    """Score how strongly a 256x256 grayscale warp exhibits an 8x8 chessboard grid."""
    if gray_256.shape != (256, 256):
        return 0.0

    f = gray_256.astype(np.float32)
    std = float(np.std(f))
    if std < 5.0:
        return 0.0

    # 1. Grid-line gradient alignment at multiples of 32 (internal lines 32,64,...,224)
    gx = np.abs(np.diff(f, axis=1))
    gy = np.abs(np.diff(f, axis=0))
    col_profile = gx.mean(axis=0)  # len 255
    row_profile = gy.mean(axis=1)  # len 255

    line_positions = [32 * k for k in range(1, 8)]
    mid_positions = [32 * k + 16 for k in range(8)]

    def _peak_ratio(profile: np.ndarray) -> float:
        line_energy = float(
            np.mean([np.max(profile[max(0, p - 2) : min(len(profile), p + 3)]) for p in line_positions])
        )
        mid_energy = float(
            np.mean([np.mean(profile[max(0, p - 3) : min(len(profile), p + 4)]) for p in mid_positions])
        )
        return line_energy / max(1.0, mid_energy)

    grid_ratio = 0.5 * (_peak_ratio(col_profile) + _peak_ratio(row_profile))
    grid_score = float(np.clip((grid_ratio - 1.15) / 2.2, 0.0, 1.0))

    # 2. Alternating 8x8 light/dark square contrast (robust to pieces on ~half the squares)
    cells = f.reshape(8, 32, 8, 32)[:, 6:26, :, 6:26]
    cell_medians = np.median(cells, axis=(1, 3))  # 8x8
    parity = (np.arange(8)[:, None] + np.arange(8)[None, :]) % 2
    even_med = float(np.median(cell_medians[parity == 0]))
    odd_med = float(np.median(cell_medians[parity == 1]))
    contrast_score = float(np.clip(abs(even_med - odd_med) / max(12.0, std * 1.4), 0.0, 1.0))

    return float(0.60 * grid_score + 0.40 * contrast_score)


class ClassicalOpenCVEngine(BaseVisionEngine):
    """Classical homography + lighting-normalized LAB/Sobel diff + WoM vision engine."""

    engine_id = "classical_opencv"
    name = "Classical OpenCV (Homography + LAB/Sobel Diff)"
    description = (
        "Perspective-warps the board to 512x512, applies illumination-normalized CIELAB "
        "and Sobel edge differencing across 64 inner square patches, and performs "
        "Wake-on-Motion stillness and hand-intrusion gating."
    )

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        *,
        force_pil_fallback: bool = False,
    ) -> None:
        super().__init__(config)
        self._use_cv2 = (cv2 is not None) and (not force_pil_fallback)
        self._ref_features: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        self._prev_motion_gray: Optional[np.ndarray] = None
        self._cached_auto_corners: Optional[list[list[float]]] = None
        self._cached_auto_corner_conf: float = 0.70

    def configure(self, config: EngineConfig) -> None:
        corners_changed = config.corners != self.config.corners
        orientation_changed = config.orientation != self.config.orientation
        super().configure(config)
        if corners_changed or orientation_changed:
            self._ref_features = None
            self._prev_motion_gray = None
        if corners_changed or not config.auto_detect_corners:
            self._cached_auto_corners = None

    def reset_reference(self) -> None:
        self._ref_features = None

    def set_reference_frame(self, frame_rgb: np.ndarray) -> None:
        h, w = frame_rgb.shape[:2]
        active_corners = self.config.corners
        if active_corners is None and self.config.auto_detect_corners:
            if self._cached_auto_corners is None:
                det, det_conf, _ = self.detect_corners(frame_rgb)
                if det is not None:
                    self._cached_auto_corners = det
                    self._cached_auto_corner_conf = det_conf
            active_corners = self._cached_auto_corners

        corners_px, _, _ = resolve_corners_px(active_corners, w, h)
        warped = warp_board_perspective(
            frame_rgb,
            corners_px,
            output_size=WARP_SIZE,
            orientation=self.config.orientation,
            use_cv2=self._use_cv2,
        )
        self._ref_features = _rgb_to_lab_and_grad(warped, use_cv2=self._use_cv2)
        self._prev_motion_gray = None

    def get_status(self) -> EngineStatus:
        return EngineStatus(
            engine_id=self.engine_id,
            name=self.name,
            description=self.description,
            ready=True,
            model_loaded=True,
            requires_weights=False,
            runtime=f"opencv-{cv2.__version__}" if self._use_cv2 and cv2 is not None else "numpy+pillow-fallback",
            details={
                "warpSize": WARP_SIZE,
                "opencvActive": self._use_cv2,
                "hasReferenceFrame": self._ref_features is not None,
            },
        )

    @classmethod
    def probe_status(cls) -> EngineStatus:
        opencv_active = cv2 is not None
        return EngineStatus(
            engine_id=cls.engine_id,
            name=cls.name,
            description=cls.description,
            ready=True,
            model_loaded=True,
            requires_weights=False,
            runtime=f"opencv-{cv2.__version__}" if opencv_active and cv2 is not None else "numpy+pillow-fallback",
            details={
                "warpSize": WARP_SIZE,
                "opencvActive": opencv_active,
                "hasReferenceFrame": False,
            },
        )

    def detect_corners(
        self,
        frame_rgb: np.ndarray,
    ) -> tuple[Optional[list[list[float]]], float, str]:
        """Estimate the 4 outer board corners [a8, h8, h1, a1] normalized to [0, 1]."""
        h, w = frame_rgb.shape[:2]
        if h < 32 or w < 32:
            return None, 0.0, "image_too_small"

        if not self._use_cv2 or cv2 is None:
            return self._detect_corners_numpy_fallback(frame_rgb)

        # Downscale large images for fast, consistent edge detection
        scale = 1.0
        max_dim = max(h, w)
        if max_dim > 800:
            scale = 800.0 / max_dim
            small_rgb = cv2.resize(
                frame_rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA
            )
        else:
            small_rgb = frame_rgb
        sh, sw = small_rgb.shape[:2]
        gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)

        # Strategy 1: OpenCV saddle-point 7x7 inner chessboard detector (great for empty/sparse boards)
        sb_corners = self._try_chessboard_sb_corners(gray, sw, sh)
        if sb_corners is not None:
            return sb_corners, 0.95, "chessboard_sb_7x7"

        # Strategy 2: Contour quadrilateral candidates scored by internal 8x8 grid periodicity
        quad_corners, quad_conf = self._try_contour_grid_corners(gray, sw, sh)
        if quad_corners is not None:
            return quad_corners, quad_conf, "contour_grid_quad"

        return None, 0.0, "not_found"

    def _try_chessboard_sb_corners(
        self,
        gray: np.ndarray,
        sw: int,
        sh: int,
    ) -> Optional[list[list[float]]]:
        assert cv2 is not None
        try:
            flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
            found, pts = cv2.findChessboardCornersSB(gray, (7, 7), flags)
        except Exception:
            found, pts = False, None

        if not found or pts is None or len(pts) != 49:
            return None

        detected = pts.reshape(49, 2).astype(np.float32)
        # Canonical 7x7 inner grid positions in board square units (1..7, 1..7)
        grid = np.array(
            [[float(c + 1), float(r + 1)] for r in range(7) for c in range(7)],
            dtype=np.float32,
        )
        homography, _ = cv2.findHomography(grid, detected, method=0)
        if homography is None:
            return None

        outer_board = np.array(
            [[[0.0, 0.0]], [[8.0, 0.0]], [[8.0, 8.0]], [[0.0, 8.0]]],
            dtype=np.float32,
        )
        projected = cv2.perspectiveTransform(outer_board, homography).reshape(4, 2)
        ordered = order_quad_clockwise(projected)

        # Sanity check bounds and area
        norm = np.stack([ordered[:, 0] / max(1.0, sw - 1.0), ordered[:, 1] / max(1.0, sh - 1.0)], axis=1)
        if float(np.min(norm)) < -0.15 or float(np.max(norm)) > 1.15:
            return None
        norm = np.clip(norm, 0.0, 1.0)
        area = float(cv2.contourArea(ordered)) / float(sw * sh)
        if area < 0.05:
            return None
        return norm.tolist()

    def _try_contour_grid_corners(
        self,
        gray: np.ndarray,
        sw: int,
        sh: int,
    ) -> tuple[Optional[list[list[float]]], float]:
        assert cv2 is not None
        img_area = float(sw * sh)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

        edge_maps = [
            cv2.Canny(blurred, 45, 140),
            cv2.dilate(cv2.Canny(blurred, 25, 90), np.ones((3, 3), np.uint8), iterations=1),
        ]

        candidates: list[np.ndarray] = []
        for edges in edge_maps:
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:40]
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < 0.08 * img_area or area > 0.98 * img_area:
                    continue
                peri = float(cv2.arcLength(cnt, True))
                for eps_ratio in (0.02, 0.035, 0.05):
                    approx = cv2.approxPolyDP(cnt, eps_ratio * peri, True)
                    if len(approx) == 4 and cv2.isContourConvex(approx):
                        quad = order_quad_clockwise(approx.reshape(4, 2))
                        candidates.append(quad)
                        break

        best_quad: Optional[np.ndarray] = None
        best_score = 0.0
        dst_256 = np.array([[0, 0], [255, 0], [255, 255], [0, 255]], dtype=np.float32)

        seen: list[np.ndarray] = []
        for quad in candidates:
            if any(float(np.mean(np.abs(quad - prev))) < 8.0 for prev in seen):
                continue
            seen.append(quad)

            homography = cv2.getPerspectiveTransform(quad, dst_256)
            warped_256 = cv2.warpPerspective(gray, homography, (256, 256))
            checker_score = _score_warped_checkerboard(warped_256)
            area_ratio = float(cv2.contourArea(quad)) / img_area
            area_prior = float(np.clip(area_ratio / 0.35, 0.4, 1.0))
            total_score = checker_score * (0.85 + 0.15 * area_prior)

            if total_score > best_score:
                best_score = total_score
                best_quad = quad

        if best_quad is None or best_score < 0.22:
            return None, 0.0

        norm = np.stack(
            [best_quad[:, 0] / max(1.0, sw - 1.0), best_quad[:, 1] / max(1.0, sh - 1.0)],
            axis=1,
        )
        norm = np.clip(norm, 0.0, 1.0)
        confidence = float(np.clip(0.35 + 0.65 * best_score, 0.0, 0.94))
        return norm.tolist(), confidence

    def _detect_corners_numpy_fallback(
        self,
        frame_rgb: np.ndarray,
    ) -> tuple[Optional[list[list[float]]], float, str]:
        h, w = frame_rgb.shape[:2]
        _, _, _, grad = _rgb_to_lab_and_grad(frame_rgb, use_cv2=False)
        thresh = float(np.percentile(grad, 85))
        mask = grad > max(15.0, thresh)
        ys, xs = np.where(mask)
        if len(xs) < 100:
            return None, 0.0, "numpy_fallback_not_found"
        x0, x1 = float(np.percentile(xs, 2)) / max(1, w - 1), float(np.percentile(xs, 98)) / max(1, w - 1)
        y0, y1 = float(np.percentile(ys, 2)) / max(1, h - 1), float(np.percentile(ys, 98)) / max(1, h - 1)
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], 0.35, "numpy_edge_bbox"

    def _compute_motion_and_hand(
        self,
        warped_rgb: np.ndarray,
        diff_scores: Optional[list[float]],
        curr_l_norm: Optional[np.ndarray],
        ref_l: Optional[np.ndarray],
    ) -> tuple[float, bool]:
        curr_gray = _to_motion_gray(warped_rgb, use_cv2=self._use_cv2)
        if self._prev_motion_gray is None:
            self._prev_motion_gray = curr_gray
            motion_score = 0.0
            moving_blob_ratio = 0.0
        else:
            abs_diff = np.abs(curr_gray - self._prev_motion_gray)
            self._prev_motion_gray = curr_gray

            moving_mask = abs_diff > 16.0
            moving_area = float(np.mean(moving_mask))
            mean_delta = float(np.mean(np.maximum(0.0, abs_diff - 6.0))) / 255.0
            motion_score = float(
                np.clip(
                    0.65 * min(1.0, moving_area * 3.5) + 0.35 * min(1.0, mean_delta * 8.0),
                    0.0,
                    1.0,
                )
            )
            moving_blob_ratio = _largest_blob_ratio(moving_mask, use_cv2=self._use_cv2)

        is_hand = (motion_score >= self.config.hand_threshold) or (moving_blob_ratio >= 0.06)

        # Static/hovering hand occlusion check against reference frame:
        # Any legal chess move changes at most 4 squares (castling). If >= 8 squares change
        # AND a large contiguous patch (>= 9% of board) differs strongly from reference, flag hand.
        if (
            not is_hand
            and diff_scores is not None
            and curr_l_norm is not None
            and ref_l is not None
        ):
            changed_count = sum(1 for s in diff_scores if s >= 0.28)
            if changed_count >= 8:
                occl_mask = np.abs(curr_l_norm - ref_l) > 20.0
                # Downsample mask for fast connected component check
                occl_small = occl_mask[::4, ::4]
                occl_blob_ratio = _largest_blob_ratio(occl_small, use_cv2=self._use_cv2)
                if occl_blob_ratio >= 0.09:
                    is_hand = True

        return motion_score, is_hand

    def _compute_square_diffs(
        self,
        curr_features: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ref_features: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> tuple[list[float], np.ndarray]:
        curr_l, curr_a, curr_b, curr_g = curr_features
        ref_l, ref_a, ref_b, ref_g = ref_features

        # Illumination normalization on L channel via robust median + IQR matching
        med_curr = float(np.median(curr_l))
        med_ref = float(np.median(ref_l))
        iqr_curr = float(np.percentile(curr_l, 85) - np.percentile(curr_l, 15))
        iqr_ref = float(np.percentile(ref_l, 85) - np.percentile(ref_l, 15))
        l_gain = float(np.clip(iqr_ref / max(iqr_curr, 4.0), 0.5, 2.0))
        curr_l_norm = np.clip((curr_l - med_curr) * l_gain + med_ref, 0.0, 255.0)

        # Gradient gain normalization to resist contrast/exposure changes
        p90_curr = float(np.percentile(curr_g, 90))
        p90_ref = float(np.percentile(ref_g, 90))
        g_gain = float(np.clip(max(p90_ref, 4.0) / max(p90_curr, 4.0), 0.5, 2.0))
        curr_g_norm = curr_g * g_gain

        raw_scores = np.zeros(64, dtype=np.float32)
        for r in range(8):
            y0 = r * SQUARE_SIZE + SQUARE_MARGIN
            y1 = (r + 1) * SQUARE_SIZE - SQUARE_MARGIN
            for c in range(8):
                x0 = c * SQUARE_SIZE + SQUARE_MARGIN
                x1 = (c + 1) * SQUARE_SIZE - SQUARE_MARGIN
                idx = r * 8 + c

                l_diff = float(np.mean(np.abs(curr_l_norm[y0:y1, x0:x1] - ref_l[y0:y1, x0:x1]))) / 55.0
                ab_diff = float(
                    np.mean(
                        np.hypot(
                            curr_a[y0:y1, x0:x1] - ref_a[y0:y1, x0:x1],
                            curr_b[y0:y1, x0:x1] - ref_b[y0:y1, x0:x1],
                        )
                    )
                ) / 36.0
                g_diff = float(np.mean(np.abs(curr_g_norm[y0:y1, x0:x1] - ref_g[y0:y1, x0:x1]))) / 42.0

                raw_scores[idx] = (
                    0.42 * min(1.5, l_diff)
                    + 0.23 * min(1.5, ab_diff)
                    + 0.35 * min(1.5, g_diff)
                )

        # Robust noise-floor subtraction using median of lowest 48 squares
        # (at most 4 squares change in a single legal chess move)
        sorted_raw = np.sort(raw_scores)
        noise_floor = float(np.median(sorted_raw[:48]))
        adjusted = np.clip(raw_scores - noise_floor * 0.85, 0.0, 1.0)
        return [float(x) for x in adjusted], curr_l_norm

    def analyze(
        self,
        frame_rgb: np.ndarray,
        timestamp: Optional[int] = None,
    ) -> VisionObservation:
        t0 = time.perf_counter()
        ts = timestamp if timestamp is not None else self.now_ms()
        h, w = frame_rgb.shape[:2]

        active_corners = self.config.corners
        detected_corners: Optional[list[list[float]]] = None
        corner_conf = 0.95

        if active_corners is None and self.config.auto_detect_corners:
            if self._cached_auto_corners is None:
                det, det_conf, _ = self.detect_corners(frame_rgb)
                if det is not None:
                    self._cached_auto_corners = det
                    self._cached_auto_corner_conf = det_conf
            if self._cached_auto_corners is not None:
                active_corners = self._cached_auto_corners
                detected_corners = self._cached_auto_corners
                corner_conf = self._cached_auto_corner_conf

        corners_px, norm_corners, used_fallback = resolve_corners_px(active_corners, w, h)
        if detected_corners is None and not used_fallback:
            detected_corners = norm_corners

        warped = warp_board_perspective(
            frame_rgb,
            corners_px,
            output_size=WARP_SIZE,
            orientation=self.config.orientation,
            use_cv2=self._use_cv2,
        )

        curr_features = _rgb_to_lab_and_grad(warped, use_cv2=self._use_cv2)

        if self._ref_features is None:
            # Compute motion BEFORE establishing baseline so moving/hand-occluded frames
            # never poison the reference baseline.
            motion_score, is_hand_present = self._compute_motion_and_hand(
                warped, None, None, None
            )
            diff_scores = [0.0] * 64
            if not is_hand_present and motion_score < self.config.motion_threshold:
                self._ref_features = curr_features
        else:
            diff_scores, curr_l_norm = self._compute_square_diffs(curr_features, self._ref_features)
            motion_score, is_hand_present = self._compute_motion_and_hand(
                warped, diff_scores, curr_l_norm, self._ref_features[0]
            )

        # Compute overall observation confidence
        if used_fallback:
            confidence = 0.55 if not is_hand_present else 0.15
        elif is_hand_present:
            confidence = 0.15
        else:
            stillness_bonus = float(np.clip(1.0 - motion_score * 2.5, 0.2, 1.0))
            confidence = float(np.clip(corner_conf * stillness_bonus, 0.0, 0.98))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        overlay_b64: Optional[str] = None
        if self.config.include_debug_overlay:
            overlay_b64 = render_board_debug_overlay(
                warped,
                engine_id=self.engine_id,
                diff_scores=diff_scores,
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
            diff_scores=diff_scores,
            probs=None,
            detected_corners=detected_corners,
            confidence=confidence,
            debug_overlay_jpeg_b64=overlay_b64,
        )
