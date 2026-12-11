import type { BoardCorners, BoardOrientation, NormalizedPoint } from '../types/index.ts';
import type { ImageDataLike } from './wakeOnMotion.ts';

export type Point2D = [number, number];

/** Row-major 3x3 projective homography matrix. */
export type Matrix3x3 = [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
];

export interface WarpedBoardImage {
  data: Uint8ClampedArray;
  width: number;
  height: number;
}

export interface BoardFitOptions {
  /** Minimum number of agreeing squares out of 64 to accept the fit. Default: 40. */
  minInliers?: number;
  /** Maximum median predicted uncertainty sigma (in square units). Default: 0.6. */
  maxMedianSigma?: number;
  /** Reprojection threshold in square units for counting an inlier. Default: 0.35. */
  inlierThresholdSq?: number;
  /** Cauchy loss scale parameter in square units for IRLS weighting. Default: 0.25. */
  cauchyScaleSq?: number;
  /** Number of IRLS refinement iterations. Default: 10. */
  irlsIterations?: number;
}

export interface BoardFitResult {
  /** True when inliers >= minInliers, medianSigma <= maxMedianSigma, and corners form a valid convex quad. */
  valid: boolean;
  /** Fitted outer board corners [a8, h8, h1, a1] in normalized [0..1] coordinates (null if solve failed). */
  corners: BoardCorners | null;
  /** Count of squares (out of 64) with reprojection error <= inlierThresholdSq. */
  inliers: number;
  /** Median predicted uncertainty sigma across valid squares. */
  medianSigma: number;
  /** Mean reprojection error across inlier squares in square units. */
  meanReprojErrorSq: number;
  /** Fitted board-space ([0..8]x[0..8]) -> image-space ([0..1]x[0..1]) homography. */
  homography: Matrix3x3 | null;
}

export interface LightingDiagnostics {
  /** Percentage (0..100) of board pixels near specular clipping (luma >= 245). */
  glarePercent: number;
  /** Percentage (0..100) of board pixels in deep shadow (luma <= 25). */
  darkShadowPercent: number;
  /** Mean grayscale luminance (0..255). */
  meanLuminance: number;
  /** Normalized P90-P10 contrast score in [0, 1]. */
  contrastScore: number;
  /** Spatial illumination evenness across board quadrants in [0, 1]. */
  evennessScore: number;
  /** Overall lighting health classification. */
  status: 'good' | 'warning' | 'poor';
  /** Actionable human-readable pre-game setup tip. */
  tip: string;
}

/**
 * Solve an N x N linear system A * x = b via Gaussian elimination with partial pivoting.
 * Returns null if the matrix is singular or ill-conditioned.
 */
function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const mat = new Float64Array(A);
  const rhs = new Float64Array(b);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(mat[col * n + col]);
    for (let row = col + 1; row < n; row++) {
      const val = Math.abs(mat[row * n + col]);
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = row;
      }
    }

    if (maxAbs < 1e-12 || !Number.isFinite(maxAbs)) {
      return null;
    }

    if (pivotRow !== col) {
      for (let k = col; k < n; k++) {
        const tmp = mat[col * n + k];
        mat[col * n + k] = mat[pivotRow * n + k];
        mat[pivotRow * n + k] = tmp;
      }
      const tmpB = rhs[col];
      rhs[col] = rhs[pivotRow];
      rhs[pivotRow] = tmpB;
    }

    const pivot = mat[col * n + col];
    for (let row = col + 1; row < n; row++) {
      const factor = mat[row * n + col] / pivot;
      if (factor === 0) continue;
      mat[row * n + col] = 0;
      for (let k = col + 1; k < n; k++) {
        mat[row * n + k] -= factor * mat[col * n + k];
      }
      rhs[row] -= factor * rhs[col];
    }
  }

  const x = new Float64Array(n);
  for (let row = n - 1; row >= 0; row--) {
    let sum = rhs[row];
    for (let k = row + 1; k < n; k++) {
      sum -= mat[row * n + k] * x[k];
    }
    const diag = mat[row * n + row];
    if (Math.abs(diag) < 1e-12) return null;
    x[row] = sum / diag;
    if (!Number.isFinite(x[row])) return null;
  }
  return x;
}

function multiply3x3(A: Matrix3x3, B: Matrix3x3): Matrix3x3 {
  return [
    A[0] * B[0] + A[1] * B[3] + A[2] * B[6],
    A[0] * B[1] + A[1] * B[4] + A[2] * B[7],
    A[0] * B[2] + A[1] * B[5] + A[2] * B[8],
    A[3] * B[0] + A[4] * B[3] + A[5] * B[6],
    A[3] * B[1] + A[4] * B[4] + A[5] * B[7],
    A[3] * B[2] + A[4] * B[5] + A[5] * B[8],
    A[6] * B[0] + A[7] * B[3] + A[8] * B[6],
    A[6] * B[1] + A[7] * B[4] + A[8] * B[7],
    A[6] * B[2] + A[7] * B[5] + A[8] * B[8],
  ];
}

/**
 * Compute exact 2D projective homography H mapping 4 source points to 4 destination points
 * via 8x8 Gaussian elimination with partial pivoting (h[8] = 1).
 */
export function computeHomography(
  src4: readonly Point2D[],
  dst4: readonly Point2D[]
): Matrix3x3 {
  if (src4.length !== 4 || dst4.length !== 4) {
    throw new Error('computeHomography requires exactly 4 source and 4 destination points');
  }

  const A = new Float64Array(64);
  const b = new Float64Array(8);

  for (let i = 0; i < 4; i++) {
    const [x, y] = src4[i];
    const [u, v] = dst4[i];

    const r1 = i * 2;
    A[r1 * 8 + 0] = x;
    A[r1 * 8 + 1] = y;
    A[r1 * 8 + 2] = 1;
    A[r1 * 8 + 3] = 0;
    A[r1 * 8 + 4] = 0;
    A[r1 * 8 + 5] = 0;
    A[r1 * 8 + 6] = -u * x;
    A[r1 * 8 + 7] = -u * y;
    b[r1] = u;

    const r2 = r1 + 1;
    A[r2 * 8 + 0] = 0;
    A[r2 * 8 + 1] = 0;
    A[r2 * 8 + 2] = 0;
    A[r2 * 8 + 3] = x;
    A[r2 * 8 + 4] = y;
    A[r2 * 8 + 5] = 1;
    A[r2 * 8 + 6] = -v * x;
    A[r2 * 8 + 7] = -v * y;
    b[r2] = v;
  }

  const h = solveLinearSystem(A, b, 8);
  if (!h) {
    throw new Error('Degenerate point configuration: unable to solve 8x8 homography');
  }

  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

/**
 * Apply a 3x3 homography matrix to a 2D point.
 */
export function applyHomography(H: Matrix3x3, pt: Point2D): Point2D {
  const [x, y] = pt;
  const w = H[6] * x + H[7] * y + H[8];
  const invW = Math.abs(w) > 1e-12 ? 1 / w : 1e12;
  return [(H[0] * x + H[1] * y + H[2]) * invW, (H[3] * x + H[4] * y + H[5]) * invW];
}

/**
 * Invert a 3x3 homography matrix. Returns null if singular.
 */
export function invertHomography(H: Matrix3x3): Matrix3x3 | null {
  const [a, b, c, d, e, f, g, h, i] = H;
  const c00 = e * i - f * h;
  const c01 = -(d * i - f * g);
  const c02 = d * h - e * g;
  const c10 = -(b * i - c * h);
  const c11 = a * i - c * g;
  const c12 = -(a * h - b * g);
  const c20 = b * f - c * e;
  const c21 = -(a * f - c * d);
  const c22 = a * e - b * d;

  const det = a * c00 + b * c01 + c * c02;
  if (Math.abs(det) < 1e-12 || !Number.isFinite(det)) {
    return null;
  }
  const invDet = 1 / det;
  const raw: Matrix3x3 = [
    c00 * invDet,
    c10 * invDet,
    c20 * invDet,
    c01 * invDet,
    c11 * invDet,
    c21 * invDet,
    c02 * invDet,
    c12 * invDet,
    c22 * invDet,
  ];
  const scale = Math.abs(raw[8]) > 1e-12 ? raw[8] : 1;
  return [
    raw[0] / scale,
    raw[1] / scale,
    raw[2] / scale,
    raw[3] / scale,
    raw[4] / scale,
    raw[5] / scale,
    raw[6] / scale,
    raw[7] / scale,
    raw[8] / scale,
  ];
}

function hartleyNormalize(
  pts: readonly Point2D[],
  weights: readonly number[]
): { normPts: Point2D[]; T: Matrix3x3; Tinv: Matrix3x3 } | null {
  let wSum = 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < pts.length; i++) {
    const w = weights[i];
    if (w <= 0) continue;
    wSum += w;
    mx += w * pts[i][0];
    my += w * pts[i][1];
  }
  if (wSum <= 1e-12) return null;
  mx /= wSum;
  my /= wSum;

  let distSum = 0;
  for (let i = 0; i < pts.length; i++) {
    const w = weights[i];
    if (w <= 0) continue;
    distSum += w * Math.hypot(pts[i][0] - mx, pts[i][1] - my);
  }
  const meanDist = distSum / wSum;
  if (meanDist < 1e-9 || !Number.isFinite(meanDist)) return null;

  const s = Math.SQRT2 / meanDist;
  const T: Matrix3x3 = [s, 0, -s * mx, 0, s, -s * my, 0, 0, 1];
  const invS = 1 / s;
  const Tinv: Matrix3x3 = [invS, 0, mx, 0, invS, my, 0, 0, 1];

  const normPts: Point2D[] = new Array(pts.length);
  for (let i = 0; i < pts.length; i++) {
    normPts[i] = [s * (pts[i][0] - mx), s * (pts[i][1] - my)];
  }
  return { normPts, T, Tinv };
}

/**
 * Weighted normalized DLT homography solver for N >= 4 point correspondences.
 * Uses Hartley coordinate normalization + weighted normal equations (A^T W A h = A^T W b).
 */
export function computeHomographyWeightedDLT(
  src: readonly Point2D[],
  dst: readonly Point2D[],
  weights?: readonly number[]
): Matrix3x3 | null {
  const n = src.length;
  if (n < 4 || dst.length !== n) return null;

  const w = weights ?? new Array<number>(n).fill(1);
  const srcNorm = hartleyNormalize(src, w);
  const dstNorm = hartleyNormalize(dst, w);
  if (!srcNorm || !dstNorm) return null;

  const AtWA = new Float64Array(64);
  const AtWb = new Float64Array(8);
  const row = new Float64Array(8);

  for (let i = 0; i < n; i++) {
    const wi = w[i];
    if (wi <= 0) continue;
    const [x, y] = srcNorm.normPts[i];
    const [u, v] = dstNorm.normPts[i];

    // Equation 1: x*h0 + y*h1 + h2 - u*x*h6 - u*y*h7 = u
    row[0] = x;
    row[1] = y;
    row[2] = 1;
    row[3] = 0;
    row[4] = 0;
    row[5] = 0;
    row[6] = -u * x;
    row[7] = -u * y;
    for (let r = 0; r < 8; r++) {
      const wr = wi * row[r];
      if (wr === 0) continue;
      AtWb[r] += wr * u;
      for (let c = r; c < 8; c++) {
        AtWA[r * 8 + c] += wr * row[c];
      }
    }

    // Equation 2: x*h3 + y*h4 + h5 - v*x*h6 - v*y*h7 = v
    row[0] = 0;
    row[1] = 0;
    row[2] = 0;
    row[3] = x;
    row[4] = y;
    row[5] = 1;
    row[6] = -v * x;
    row[7] = -v * y;
    for (let r = 0; r < 8; r++) {
      const wr = wi * row[r];
      if (wr === 0) continue;
      AtWb[r] += wr * v;
      for (let c = r; c < 8; c++) {
        AtWA[r * 8 + c] += wr * row[c];
      }
    }
  }

  // Symmetrize and add tiny Tikhonov regularization for numerical stability
  for (let r = 0; r < 8; r++) {
    AtWA[r * 8 + r] += 1e-10;
    for (let c = 0; c < r; c++) {
      AtWA[r * 8 + c] = AtWA[c * 8 + r];
    }
  }

  const h = solveLinearSystem(AtWA, AtWb, 8);
  if (!h) return null;

  const Hnorm: Matrix3x3 = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
  const H = multiply3x3(dstNorm.Tinv, multiply3x3(Hnorm, srcNorm.T));
  const scale = Math.abs(H[8]) > 1e-12 ? H[8] : 1;
  return [
    H[0] / scale,
    H[1] / scale,
    H[2] / scale,
    H[3] / scale,
    H[4] / scale,
    H[5] / scale,
    H[6] / scale,
    H[7] / scale,
    H[8] / scale,
  ];
}

/**
 * Check whether 4 ordered corners form a non-degenerate convex quadrilateral.
 * When `requireClockwise` is true, also requires positive signed area (clockwise in
 * image coordinates where +Y points downward).
 */
export function isConvexQuad(
  corners: BoardCorners,
  minArea = 1e-4,
  requireClockwise = false
): boolean {
  let sign = 0;
  let area2 = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = corners[i];
    const p1 = corners[(i + 1) % 4];
    const p2 = corners[(i + 2) % 4];
    if (
      !Number.isFinite(p0[0]) ||
      !Number.isFinite(p0[1]) ||
      !Number.isFinite(p1[0]) ||
      !Number.isFinite(p1[1])
    ) {
      return false;
    }
    const dx1 = p1[0] - p0[0];
    const dy1 = p1[1] - p0[1];
    const dx2 = p2[0] - p1[0];
    const dy2 = p2[1] - p1[1];
    const cross = dx1 * dy2 - dy1 * dx2;
    if (Math.abs(cross) < 1e-7) return false;
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return false;
    area2 += p0[0] * p1[1] - p1[0] * p0[1];
  }
  if (requireClockwise && area2 <= 0) {
    return false;
  }
  return Math.abs(area2) * 0.5 >= minArea;
}

/**
 * Rotate canonical [a8, h8, h1, a1] corners by 180 degrees when viewing from Black's side.
 */
export function rotateCorners180(corners: BoardCorners): BoardCorners {
  return [
    [corners[2][0], corners[2][1]],
    [corners[3][0], corners[3][1]],
    [corners[0][0], corners[0][1]],
    [corners[1][0], corners[1][1]],
  ];
}

/**
 * Map screen-space TL/TR/BR/BL corners into canonical [a8, h8, h1, a1] order
 * given which side is at the bottom of the camera view.
 */
export function orientCorners(
  screenCorners: BoardCorners,
  orientation: BoardOrientation
): BoardCorners {
  return orientation === 'black' ? rotateCorners180(screenCorners) : screenCorners;
}

export type QuarterTurnDeg = 0 | 90 | 180 | 270;

/**
 * Rotate a normalized [0..1] point clockwise by 0, 90, 180, or 270 degrees.
 */
export function rotateNormalizedPoint(
  pt: NormalizedPoint,
  rotDeg: QuarterTurnDeg
): NormalizedPoint {
  const [x, y] = pt;
  if (rotDeg === 90) return [1 - y, x];
  if (rotDeg === 180) return [1 - x, 1 - y];
  if (rotDeg === 270) return [y, 1 - x];
  return [x, y];
}

/**
 * Inverse of `rotateNormalizedPoint`: map a point in a `rotDeg`-rotated normalized [0..1]
 * image back into the unrotated normalized [0..1] frame.
 */
export function unrotateNormalizedPoint(
  pt: NormalizedPoint,
  rotDeg: QuarterTurnDeg
): NormalizedPoint {
  const [x, y] = pt;
  if (rotDeg === 90) return [y, 1 - x];
  if (rotDeg === 180) return [1 - x, 1 - y];
  if (rotDeg === 270) return [1 - y, x];
  return [x, y];
}

/**
 * Determine the 90-degree clockwise rotation (0 | 90 | 180 | 270) needed to orient a cropped
 * chessboard image upright (nearest edge at bottom, farthest edge at top, pieces standing
 * vertically) by comparing perspective foreshortening of opposite board edges in pixel space.
 */
export function computeUprightPanelRotationDeg(
  corners: BoardCorners | null | undefined,
  frameWidth: number,
  frameHeight: number
): QuarterTurnDeg {
  if (!corners || !isConvexQuad(corners, 0.01) || frameWidth <= 0 || frameHeight <= 0) {
    return 0;
  }

  const pts: [Point2D, Point2D, Point2D, Point2D] = [
    [corners[0][0] * frameWidth, corners[0][1] * frameHeight],
    [corners[1][0] * frameWidth, corners[1][1] * frameHeight],
    [corners[2][0] * frameWidth, corners[2][1] * frameHeight],
    [corners[3][0] * frameWidth, corners[3][1] * frameHeight],
  ];

  const edgeStats = (a: Point2D, b: Point2D) => ({
    len: Math.hypot(b[0] - a[0], b[1] - a[1]),
    mid: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] as Point2D,
  });

  // Pair A: rank 8 (0->1) vs rank 1 (2->3)
  const e0 = edgeStats(pts[0], pts[1]);
  const e2 = edgeStats(pts[2], pts[3]);
  // Pair B: h-file (1->2) vs a-file (3->0)
  const e1 = edgeStats(pts[1], pts[2]);
  const e3 = edgeStats(pts[3], pts[0]);

  const ratioA = Math.max(e0.len, e2.len) / Math.max(1, Math.min(e0.len, e2.len));
  const ratioB = Math.max(e1.len, e3.len) / Math.max(1, Math.min(e1.len, e3.len));
  const bestRatio = Math.max(ratioA, ratioB);

  // Overhead / nearly orthographic camera: no meaningful foreshortening axis
  if (bestRatio < 1.12) return 0;

  const [nearMid, farMid] =
    ratioA >= ratioB
      ? e0.len >= e2.len
        ? [e0.mid, e2.mid]
        : [e2.mid, e0.mid]
      : e1.len >= e3.len
        ? [e1.mid, e3.mid]
        : [e3.mid, e1.mid];

  // Near -> Far vector points in the direction pieces lean/stand (want it pointing UP = -Y)
  const dx = farMid[0] - nearMid[0];
  const dy = farMid[1] - nearMid[1];

  if (Math.abs(dx) > Math.abs(dy)) {
    // Near->Far points right (+X) -> rotate 90° CCW (270° CW); left (-X) -> rotate 90° CW
    return dx > 0 ? 270 : 90;
  }
  // Near->Far points down (+Y) -> upside-down, rotate 180°; up (-Y) -> already upright
  return dy > 0 ? 180 : 0;
}

/**
 * Infer camera-view board orientation ('white' vs 'black') directly from canonical
 * physical corners [a8, h8, h1, a1]:
 * - 'white' when White's ranks 1-2 are closer to the bottom (or left, when horizontal)
 * - 'black' when Black's ranks 7-8 are closer to the bottom (or left, when horizontal)
 */
export function inferOrientationFromCorners(
  corners: BoardCorners | null | undefined,
  fallback: BoardOrientation = 'white'
): BoardOrientation {
  if (!corners || !isConvexQuad(corners, 0.005)) {
    return fallback;
  }
  const rank8X = 0.5 * (corners[0][0] + corners[1][0]);
  const rank8Y = 0.5 * (corners[0][1] + corners[1][1]);
  const rank1X = 0.5 * (corners[2][0] + corners[3][0]);
  const rank1Y = 0.5 * (corners[2][1] + corners[3][1]);

  const dy = rank1Y - rank8Y;
  if (dy > 0.05) return 'white';
  if (dy < -0.05) return 'black';

  const dx = rank1X - rank8X;
  if (dx < -0.05) return 'white';
  if (dx > 0.05) return 'black';

  return fallback;
}

/**
 * Infer the orientation ('white' vs 'black') of an upright-rotated board crop after
 * applying `computeUprightPanelRotationDeg`.
 */
export function inferUprightPanelOrientation(
  corners: BoardCorners | null | undefined,
  frameWidth: number,
  frameHeight: number,
  fallback: BoardOrientation = 'white'
): BoardOrientation {
  if (!corners || !isConvexQuad(corners, 0.01)) {
    return fallback;
  }
  const rotDeg = computeUprightPanelRotationDeg(corners, frameWidth, frameHeight);
  if (rotDeg === 0) {
    return inferOrientationFromCorners(corners, fallback);
  }
  const rotatedCorners = corners.map((pt) =>
    rotateNormalizedPoint(pt, rotDeg)
  ) as BoardCorners;
  return inferOrientationFromCorners(rotatedCorners, fallback);
}

/**
 * Infer the 3D piece-projection / occlusion bleed direction [dFile, dRow] in board coordinates
 * directly from perspective foreshortening of the 4 canonical corners [a8, h8, h1, a1].
 *
 * Tall 3D chess pieces lean visually toward the shorter (farther) board edge:
 * - If a-file edge is significantly shorter than h-file edge -> dFile = -1 (pieces project toward a-file).
 * - If rank-8 edge is significantly shorter than rank-1 edge -> dRow = -1 (pieces project toward rank 8).
 * Returns null when the camera is approximately top-down (<15% foreshortening).
 */
export function computePerspectiveBleedDir(
  corners: BoardCorners | null | undefined,
  minForeshortening = 0.15,
  frameWidth = 1,
  frameHeight = 1
): [number, number] | null {
  if (!corners || !isConvexQuad(corners)) return null;
  const sx = frameWidth > 0 && Number.isFinite(frameWidth) ? frameWidth : 1;
  const sy = frameHeight > 0 && Number.isFinite(frameHeight) ? frameHeight : 1;
  const a8: Point2D = [corners[0][0] * sx, corners[0][1] * sy];
  const h8: Point2D = [corners[1][0] * sx, corners[1][1] * sy];
  const h1: Point2D = [corners[2][0] * sx, corners[2][1] * sy];
  const a1: Point2D = [corners[3][0] * sx, corners[3][1] * sy];

  const lenA = Math.hypot(a1[0] - a8[0], a1[1] - a8[1]);
  const lenH = Math.hypot(h1[0] - h8[0], h1[1] - h8[1]);
  const len8 = Math.hypot(h8[0] - a8[0], h8[1] - a8[1]);
  const len1 = Math.hypot(h1[0] - a1[0], h1[1] - a1[1]);

  const maxFileLen = Math.max(lenA, lenH, 1e-6);
  const maxRankLen = Math.max(len8, len1, 1e-6);

  const fileRatio = (lenA - lenH) / maxFileLen;
  const rankRatio = (len8 - len1) / maxRankLen;

  const dFile = fileRatio <= -minForeshortening ? -1 : fileRatio >= minForeshortening ? 1 : 0;
  const dRow = rankRatio <= -minForeshortening ? -1 : rankRatio >= minForeshortening ? 1 : 0;

  if (dFile === 0 && dRow === 0) return null;
  return [dFile, dRow];
}

/**
 * Perspective-warp the chessboard defined by normalized corners [a8, h8, h1, a1]
 * into a top-down square RGBA image of size `gridSize x gridSize` using bilinear sampling.
 */
export function warpBoardGrid(
  imageData: ImageDataLike,
  corners: BoardCorners,
  gridSize = 256
): WarpedBoardImage {
  const { data: src, width, height } = imageData;
  const out = new Uint8ClampedArray(gridSize * gridSize * 4);

  if (width <= 0 || height <= 0 || gridSize <= 0 || !isConvexQuad(corners, 1e-6)) {
    return { data: out, width: gridSize, height: gridSize };
  }

  const pixelCorners: Point2D[] = corners.map(([nx, ny]) => [nx * width, ny * height]);
  const dstQuad: Point2D[] = [
    [0, 0],
    [gridSize, 0],
    [gridSize, gridSize],
    [0, gridSize],
  ];

  // Direct destination-to-source homography avoids inversion per warp
  let H: Matrix3x3;
  try {
    H = computeHomography(dstQuad, pixelCorners);
  } catch {
    return { data: out, width: gridSize, height: gridSize };
  }
  const maxX = width - 1;
  const maxY = height - 1;

  let dstIdx = 0;
  for (let y = 0; y < gridSize; y++) {
    const dy = y + 0.5;
    for (let x = 0; x < gridSize; x++) {
      const dx = x + 0.5;
      const w = H[6] * dx + H[7] * dy + H[8];
      const invW = Math.abs(w) > 1e-12 ? 1 / w : 1e12;
      const sx = (H[0] * dx + H[1] * dy + H[2]) * invW - 0.5;
      const sy = (H[3] * dx + H[4] * dy + H[5]) * invW - 0.5;

      const cx = sx < 0 ? 0 : sx > maxX ? maxX : sx;
      const cy = sy < 0 ? 0 : sy > maxY ? maxY : sy;

      const x0 = Math.floor(cx);
      const y0 = Math.floor(cy);
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const y1 = y0 < maxY ? y0 + 1 : maxY;

      const fx = cx - x0;
      const fy = cy - y0;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const p00 = (y0 * width + x0) * 4;
      const p10 = (y0 * width + x1) * 4;
      const p01 = (y1 * width + x0) * 4;
      const p11 = (y1 * width + x1) * 4;

      out[dstIdx] = Math.round(
        w00 * src[p00] + w10 * src[p10] + w01 * src[p01] + w11 * src[p11]
      );
      out[dstIdx + 1] = Math.round(
        w00 * src[p00 + 1] + w10 * src[p10 + 1] + w01 * src[p01 + 1] + w11 * src[p11 + 1]
      );
      out[dstIdx + 2] = Math.round(
        w00 * src[p00 + 2] + w10 * src[p10 + 2] + w01 * src[p01 + 2] + w11 * src[p11 + 2]
      );
      out[dstIdx + 3] = 255;
      dstIdx += 4;
    }
  }

  return { data: out, width: gridSize, height: gridSize };
}

function medianOf(values: number[]): number {
  if (values.length === 0) return Infinity;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

// Well-spread 4-square seeds (indices in 0..63 FEN order) for deterministic RANSAC initialization
const RANSAC_QUADS: readonly [number, number, number, number][] = [
  [0, 7, 63, 56], // a8, h8, h1, a1
  [9, 14, 54, 49], // b7, g7, g2, b2
  [18, 21, 45, 42], // c6, f6, f3, c3
  [1, 6, 62, 57],
  [8, 15, 55, 48],
  [10, 13, 53, 50],
  [17, 22, 46, 41],
  [2, 5, 61, 58],
  [16, 23, 47, 40],
  [9, 15, 62, 48],
  [0, 14, 63, 49],
  [1, 7, 55, 57],
  [18, 14, 54, 42],
  [9, 21, 45, 49],
  [10, 22, 46, 50],
  [11, 20, 44, 51],
  [3, 15, 60, 48],
  [4, 23, 59, 40],
  [8, 6, 54, 57],
  [17, 13, 53, 41],
];

/**
 * Fit the chessboard outer corners [a8, h8, h1, a1] from neural square-center predictions
 * of shape (64, 3) = [x, y, sigma] in FEN order (a8..h1).
 *
 * Uses deterministic RANSAC initialization followed by Cauchy-weighted IRLS normalized DLT.
 * Marks `valid = true` when `inliers >= 40`, `medianSigma <= 0.6`, and corners form a convex quad.
 */
export function fitBoardFromSquareCenters(
  positions64x3: Float32Array | readonly number[],
  options?: BoardFitOptions
): BoardFitResult {
  const minInliers = options?.minInliers ?? 40;
  const maxMedianSigma = options?.maxMedianSigma ?? 0.6;
  const inlierThresholdSq = options?.inlierThresholdSq ?? 0.35;
  const cauchyScaleSq = options?.cauchyScaleSq ?? 0.25;
  const irlsIterations = options?.irlsIterations ?? 10;

  if (positions64x3.length < 192) {
    return {
      valid: false,
      corners: null,
      inliers: 0,
      medianSigma: Infinity,
      meanReprojErrorSq: Infinity,
      homography: null,
    };
  }

  const boardPts: Point2D[] = [];
  const imgPts: Point2D[] = [];
  const sigmas: number[] = [];
  const validIndices: number[] = [];

  for (let i = 0; i < 64; i++) {
    const x = positions64x3[i * 3];
    const y = positions64x3[i * 3 + 1];
    const sigma = Math.abs(positions64x3[i * 3 + 2]);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(sigma)) {
      continue;
    }
    const row = i >> 3; // 0 = rank 8 .. 7 = rank 1
    const file = i & 7; // 0 = a .. 7 = h
    boardPts.push([file + 0.5, row + 0.5]);
    imgPts.push([x, y]);
    sigmas.push(sigma);
    validIndices.push(i);
  }

  if (boardPts.length < 4) {
    return {
      valid: false,
      corners: null,
      inliers: 0,
      medianSigma: Infinity,
      meanReprojErrorSq: Infinity,
      homography: null,
    };
  }

  const medianSigma = medianOf(sigmas);
  const indexToLocal = new Map<number, number>();
  for (let k = 0; k < validIndices.length; k++) {
    indexToLocal.set(validIndices[k], k);
  }

  const evaluateCandidate = (H: Matrix3x3): { inliers: number; score: number } | null => {
    const Hinv = invertHomography(H);
    if (!Hinv) return null;
    let inliers = 0;
    let score = 0;
    for (let i = 0; i < boardPts.length; i++) {
      const predBoard = applyHomography(Hinv, imgPts[i]);
      const err = Math.hypot(predBoard[0] - boardPts[i][0], predBoard[1] - boardPts[i][1]);
      if (!Number.isFinite(err)) continue;
      if (err <= inlierThresholdSq) {
        inliers++;
      }
      // Robust truncated Cauchy score (higher is better)
      const ratio = err / cauchyScaleSq;
      score += 1 / (1 + ratio * ratio);
    }
    return { inliers, score };
  };

  // Step 1: RANSAC seed selection across deterministic well-spread quads + low-sigma quads
  let bestH: Matrix3x3 | null = null;
  let bestScore = -1;

  for (const quad of RANSAC_QUADS) {
    const locals = quad.map((sq) => indexToLocal.get(sq));
    if (locals.some((v) => v === undefined)) continue;
    const idx = locals as [number, number, number, number];
    try {
      const H = computeHomography(
        [boardPts[idx[0]], boardPts[idx[1]], boardPts[idx[2]], boardPts[idx[3]]],
        [imgPts[idx[0]], imgPts[idx[1]], imgPts[idx[2]], imgPts[idx[3]]]
      );
      const res = evaluateCandidate(H);
      if (res && res.score > bestScore) {
        bestScore = res.score;
        bestH = H;
      }
    } catch {
      // Skip collinear/degenerate seed
    }
  }

  // Also test an initial sigma-weighted global DLT candidate
  const initWeights = sigmas.map((s) => 1 / (Math.max(s, 0.05) * Math.max(s, 0.05)));
  const dltH = computeHomographyWeightedDLT(boardPts, imgPts, initWeights);
  if (dltH) {
    const res = evaluateCandidate(dltH);
    if (res && res.score > bestScore) {
      bestScore = res.score;
      bestH = dltH;
    }
  }

  if (!bestH) {
    return {
      valid: false,
      corners: null,
      inliers: 0,
      medianSigma,
      meanReprojErrorSq: Infinity,
      homography: null,
    };
  }

  // Step 2: IRLS refinement with Cauchy weights in board-square units
  let H = bestH;
  for (let iter = 0; iter < irlsIterations; iter++) {
    const Hinv = invertHomography(H);
    if (!Hinv) break;

    const weights = new Array<number>(boardPts.length);
    for (let i = 0; i < boardPts.length; i++) {
      const predBoard = applyHomography(Hinv, imgPts[i]);
      const err = Math.hypot(predBoard[0] - boardPts[i][0], predBoard[1] - boardPts[i][1]);
      if (!Number.isFinite(err)) {
        weights[i] = 0;
        continue;
      }
      const r = err / cauchyScaleSq;
      const cauchy = 1 / (1 + r * r);
      const sigmaWeight = 1 / Math.max(sigmas[i], 0.05);
      weights[i] = cauchy * sigmaWeight;
    }

    const nextH = computeHomographyWeightedDLT(boardPts, imgPts, weights);
    if (!nextH) break;
    const nextEval = evaluateCandidate(nextH);
    if (nextEval && nextEval.score >= bestScore * 0.98) {
      H = nextH;
      if (nextEval.score > bestScore) {
        bestScore = nextEval.score;
        bestH = nextH;
      }
    } else {
      break;
    }
  }

  // Always finalize with the highest-scoring homography discovered across RANSAC + IRLS
  H = bestH;

  // Step 3: Compute final inliers, reprojection error, and outer board corners [a8, h8, h1, a1]
  const Hinv = invertHomography(H);
  let inliers = 0;
  let inlierErrSum = 0;
  if (Hinv) {
    for (let i = 0; i < boardPts.length; i++) {
      const predBoard = applyHomography(Hinv, imgPts[i]);
      const err = Math.hypot(predBoard[0] - boardPts[i][0], predBoard[1] - boardPts[i][1]);
      if (Number.isFinite(err) && err <= inlierThresholdSq) {
        inliers++;
        inlierErrSum += err;
      }
    }
  }

  // Cheirality guard: verify projective scale w has a consistent non-zero sign across board center & all 4 outer corners
  const cheiralityPts: readonly Point2D[] = [
    [4, 4],
    [0, 0],
    [8, 0],
    [8, 8],
    [0, 8],
  ];
  let wSign = 0;
  let cheiralityValid = true;
  for (const [bx, by] of cheiralityPts) {
    const w = H[6] * bx + H[7] * by + H[8];
    if (!Number.isFinite(w) || Math.abs(w) < 1e-6) {
      cheiralityValid = false;
      break;
    }
    const s = w > 0 ? 1 : -1;
    if (wSign === 0) wSign = s;
    else if (wSign !== s) {
      cheiralityValid = false;
      break;
    }
  }

  const corners: BoardCorners = [
    applyHomography(H, [0, 0]) as NormalizedPoint, // a8
    applyHomography(H, [8, 0]) as NormalizedPoint, // h8
    applyHomography(H, [8, 8]) as NormalizedPoint, // h1
    applyHomography(H, [0, 8]) as NormalizedPoint, // a1
  ];

  const cornersInRange = corners.every(
    ([x, y]) =>
      Number.isFinite(x) &&
      Number.isFinite(y) &&
      x >= -0.35 &&
      x <= 1.35 &&
      y >= -0.35 &&
      y <= 1.35
  );

  // Require positive signed area (clockwise in image coordinates) to reject mirrored/inverted fits
  const convex = isConvexQuad(corners, 0.01, true);
  const valid =
    inliers >= minInliers &&
    medianSigma <= maxMedianSigma &&
    convex &&
    cornersInRange &&
    cheiralityValid;

  return {
    valid,
    corners: convex && cheiralityValid ? corners : null,
    inliers,
    medianSigma,
    meanReprojErrorSq: inliers > 0 ? inlierErrSum / inliers : Infinity,
    homography: H,
  };
}

/**
 * Lightweight pre-game lighting, glare, contrast, and shadow-evenness analyzer.
 * Helps players adjust phone angle or lamp position before starting a rated game.
 */
export function analyzeBoardLighting(
  imageData: ImageDataLike,
  corners?: BoardCorners | null
): LightingDiagnostics {
  const sampleGrid = 96;
  const boardImg: ImageDataLike =
    corners && isConvexQuad(corners)
      ? warpBoardGrid(imageData, corners, sampleGrid)
      : imageData;

  const { data, width, height } = boardImg;
  const totalPixels = width * height;
  if (totalPixels === 0 || data.length < totalPixels * 4) {
    return {
      glarePercent: 0,
      darkShadowPercent: 0,
      meanLuminance: 0,
      contrastScore: 0,
      evennessScore: 0,
      status: 'poor',
      tip: 'No camera image available — check camera permissions.',
    };
  }

  const hist = new Uint32Array(256);
  let lumaSum = 0;
  let glareCount = 0;
  let darkCount = 0;

  // Quadrant mean luminance for uneven lighting detection
  const quadSums = [0, 0, 0, 0];
  const quadCounts = [0, 0, 0, 0];
  const halfW = width >> 1;
  const halfH = height >> 1;

  for (let y = 0; y < height; y++) {
    const qRow = y < halfH ? 0 : 2;
    for (let x = 0; x < width; x++) {
      const p = (y * width + x) * 4;
      const luma = (77 * data[p] + 150 * data[p + 1] + 29 * data[p + 2]) >> 8;
      hist[luma]++;
      lumaSum += luma;
      if (luma >= 245) glareCount++;
      if (luma <= 25) darkCount++;

      const q = qRow + (x < halfW ? 0 : 1);
      quadSums[q] += luma;
      quadCounts[q]++;
    }
  }

  const meanLuminance = lumaSum / totalPixels;
  const glarePercent = (glareCount / totalPixels) * 100;
  const darkShadowPercent = (darkCount / totalPixels) * 100;

  // Compute P10 and P90 from histogram for contrast
  let cum = 0;
  let p10 = 0;
  let p90 = 255;
  const target10 = totalPixels * 0.1;
  const target90 = totalPixels * 0.9;
  let found10 = false;
  for (let i = 0; i < 256; i++) {
    cum += hist[i];
    if (!found10 && cum >= target10) {
      p10 = i;
      found10 = true;
    }
    if (cum >= target90) {
      p90 = i;
      break;
    }
  }
  const contrastScore = Math.min(1, Math.max(0, (p90 - p10) / 180));

  const quadMeans = quadSums.map((s, idx) => (quadCounts[idx] > 0 ? s / quadCounts[idx] : meanLuminance));
  const qVariance =
    quadMeans.reduce((acc, m) => acc + (m - meanLuminance) * (m - meanLuminance), 0) / 4;
  const qStd = Math.sqrt(qVariance);
  const evennessScore = Math.min(1, Math.max(0, 1 - qStd / 75));

  let status: 'good' | 'warning' | 'poor' = 'good';
  let tip = 'Lighting looks balanced and glare-free. Ready to play!';

  if (glarePercent >= 12) {
    status = 'poor';
    tip = `Strong glare detected (${glarePercent.toFixed(1)}%) — tilt the phone slightly or diffuse overhead light.`;
  } else if (meanLuminance < 45) {
    status = 'poor';
    tip = 'Board is too dark — add indirect room light so dark pieces stay distinguishable.';
  } else if (contrastScore < 0.22) {
    status = 'poor';
    tip = 'Very low contrast — check focus, clean lens, or move out of harsh washout light.';
  } else if (glarePercent >= 5) {
    status = 'warning';
    tip = `Mild glare detected (${glarePercent.toFixed(1)}%) — a slight side-angle shift will improve accuracy.`;
  } else if (evennessScore < 0.58) {
    status = 'warning';
    tip = 'Uneven shadows across the board — avoid strong side backlighting or cast shadows.';
  } else if (meanLuminance < 75 || darkShadowPercent >= 25) {
    status = 'warning';
    tip = 'Slightly dim lighting — extra indirect light will reduce misreads on dark squares.';
  }

  return {
    glarePercent: Math.round(glarePercent * 10) / 10,
    darkShadowPercent: Math.round(darkShadowPercent * 10) / 10,
    meanLuminance: Math.round(meanLuminance * 10) / 10,
    contrastScore: Math.round(contrastScore * 1000) / 1000,
    evennessScore: Math.round(evennessScore * 1000) / 1000,
    status,
    tip,
  };
}
