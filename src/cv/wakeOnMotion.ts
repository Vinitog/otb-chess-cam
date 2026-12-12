import type { BoardCorners } from '../types/index.ts';

/**
 * Minimal ImageData-compatible interface so CV modules run in both Browser and Node/Vitest.
 */
export interface ImageDataLike {
  readonly data: Uint8ClampedArray | Uint8Array;
  readonly width: number;
  readonly height: number;
}

export interface WakeOnMotionConfig {
  /** Square resolution for downsampled grayscale motion analysis. Default: 160. */
  sampleSize: number;
  /** Per-pixel mean-compensated luminance delta (0..255) to count as active motion. Default: 14. */
  pixelDeltaThreshold: number;
  /** Normalized motionScore above which a frame is considered actively moving. Default: 0.06. */
  motionThreshold: number;
  /** Motion score or changed-area ratio above which a hand/arm is assumed in frame. Default: 0.16. */
  handMotionThreshold: number;
  /** Changed-area fraction (0..1) above which a hand is flagged even if moving slowly. Default: 0.18. */
  handAreaThreshold: number;
  /** Required stillness duration (ms) after motion before waking neural inference. Default: 400. */
  settleMs: number;
  /** Low-rate recovery heartbeat interval (ms) when completely static. Default: 2000. */
  heartbeatMs: number;
  /** Extra normalized padding added around board corners quad. Default: 0 (strictly inside board quad). */
  roiPadding: number;
}

export const DEFAULT_WAKE_ON_MOTION_CONFIG: WakeOnMotionConfig = {
  sampleSize: 160,
  pixelDeltaThreshold: 14,
  motionThreshold: 0.06,
  handMotionThreshold: 0.16,
  handAreaThreshold: 0.18,
  settleMs: 400,
  heartbeatMs: 2000,
  roiPadding: 0,
};

export type WakeOnMotionReason =
  | 'initial'
  | 'forced'
  | 'settled_after_motion'
  | 'heartbeat'
  | 'skipped_static'
  | 'skipped_motion';

export interface WakeOnMotionStats {
  totalFrames: number;
  inferredFrames: number;
  skippedFrames: number;
  /** Fraction of frames where expensive inference was skipped (0..1). */
  skipRate: number;
  /** Percentage of frames skipped (0..100). */
  skipPercent: number;
  lastInferenceAtMs: number | null;
}

export interface WakeOnMotionResult {
  /** Normalized luminance motion energy in [0, 1]. */
  motionScore: number;
  /** Fraction of ROI pixels with significant illumination-compensated delta in [0, 1]. */
  changedAreaRatio: number;
  /** True while inter-frame motion exceeds motionThreshold. */
  isMoving: boolean;
  /** True when large foreground / hand motion is detected over the board ROI. */
  isHandPresent: boolean;
  /** True while motion recently occurred and has not yet stayed still for `settleMs`. */
  isSettling: boolean;
  /** True when downstream neural inference should run on this frame. */
  shouldRunInference: boolean;
  /** Diagnostic reason explaining the gating decision. */
  reason: WakeOnMotionReason;
  /** Milliseconds elapsed since motion last subsided (0 while moving). */
  stillDurationMs: number;
  /** Cumulative skip/run telemetry for CV Lab display. */
  stats: WakeOnMotionStats;
}

const FULL_FRAME_QUAD: BoardCorners = [
  [0, 0],
  [1, 0],
  [1, 1],
  [0, 1],
];

const LONG_GAP_MS = 350;

function isFullFrameQuad(quad: BoardCorners): boolean {
  return (
    quad[0][0] === 0 &&
    quad[0][1] === 0 &&
    quad[1][0] === 1 &&
    quad[1][1] === 0 &&
    quad[2][0] === 1 &&
    quad[2][1] === 1 &&
    quad[3][0] === 0 &&
    quad[3][1] === 1
  );
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Validate that 4 ordered normalized corners form a non-degenerate, non-tiny convex quad.
 */
function isValidBoardQuad(corners: BoardCorners | null | undefined): corners is BoardCorners {
  if (!corners || corners.length !== 4) return false;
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
  // Require at least ~5% x 5% of frame area so degenerate/tiny quads fall back to full frame
  return Math.abs(area2) * 0.5 >= 0.0025;
}

function resolveQuad(corners?: BoardCorners | null): BoardCorners {
  if (isValidBoardQuad(corners)) {
    return [
      [corners[0][0], corners[0][1]],
      [corners[1][0], corners[1][1]],
      [corners[2][0], corners[2][1]],
      [corners[3][0], corners[3][1]],
    ];
  }
  return FULL_FRAME_QUAD;
}

function maxCornerShift(a: BoardCorners, b: BoardCorners): number {
  let maxShift = 0;
  for (let i = 0; i < 4; i++) {
    const dx = Math.abs(a[i][0] - b[i][0]);
    const dy = Math.abs(a[i][1] - b[i][1]);
    const d = dx > dy ? dx : dy;
    if (d > maxShift) maxShift = d;
  }
  return maxShift;
}

/**
 * Downsample an RGBA frame onto a `size x size` grayscale Uint8Array over the board ROI.
 * When `corners` is a valid convex quadrilateral, samples strictly inside the board quad
 * via bilinear interpolation across `[c0, c1, c2, c3]` (excluding oblique table/torso wedges).
 * Falls back to full-frame sampling when `corners` is absent or invalid.
 * Also returns the mean luminance of the sampled patch for illumination-shift compensation.
 */
export function downsampleGrayscaleRoi(
  imageData: ImageDataLike,
  size = 160,
  corners?: BoardCorners | null,
  padding = 0
): { gray: Uint8Array; meanLuma: number; size: number } {
  const { data, width, height } = imageData;
  const count = size * size;
  const gray = new Uint8Array(count);

  if (width <= 0 || height <= 0 || data.length < width * height * 4) {
    return { gray, meanLuma: 0, size };
  }

  const hasValidQuad = isValidBoardQuad(corners);
  const quad = hasValidQuad ? corners : FULL_FRAME_QUAD;
  const pad = hasValidQuad && !isFullFrameQuad(quad) && padding > 0 ? padding : 0;
  const span = 1 + 2 * pad;

  const [c0, c1, c2, c3] = quad;
  const x0 = c0[0] * width;
  const y0 = c0[1] * height;
  const x1 = c1[0] * width;
  const y1 = c1[1] * height;
  const x2 = c2[0] * width;
  const y2 = c2[1] * height;
  const x3 = c3[0] * width;
  const y3 = c3[1] * height;

  const maxX = width - 1;
  const maxY = height - 1;
  const uStart = -pad + (0.5 / size) * span;
  const du = span / size;

  let sum = 0;
  let dstIdx = 0;
  for (let y = 0; y < size; y++) {
    const v = -pad + ((y + 0.5) / size) * span;
    const omv = 1 - v;
    const lx = omv * x0 + v * x3;
    const ly = omv * y0 + v * y3;
    const rx = omv * x1 + v * x2;
    const ry = omv * y1 + v * y2;

    const dx = (rx - lx) * du;
    const dy = (ry - ly) * du;
    let sx = lx + (rx - lx) * uStart;
    let sy = ly + (ry - ly) * uStart;

    for (let x = 0; x < size; x++) {
      const ix = sx < 0 ? 0 : sx > maxX ? maxX : Math.floor(sx);
      const iy = sy < 0 ? 0 : sy > maxY ? maxY : Math.floor(sy);
      const p = (iy * width + ix) * 4;
      // Integer approximation of Rec.601 luminance: 0.299R + 0.587G + 0.114B
      const luma = (77 * data[p] + 150 * data[p + 1] + 29 * data[p + 2]) >> 8;
      gray[dstIdx++] = luma;
      sum += luma;
      sx += dx;
      sy += dy;
    }
  }

  return { gray, meanLuma: sum / count, size };
}

interface FrameDiffMetrics {
  motionScore: number;
  changedAreaRatio: number;
  borderRatio: number;
}

function computeFrameDiffMetrics(
  curGray: Uint8Array,
  curMeanLuma: number,
  refGray: Uint8Array,
  refMeanLuma: number,
  size: number,
  thresh: number
): FrameDiffMetrics {
  const n = curGray.length;
  let curVarSum = 0;
  let refVarSum = 0;
  let covSum = 0;
  for (let i = 0; i < n; i++) {
    const dc = curGray[i] - curMeanLuma;
    const dr = refGray[i] - refMeanLuma;
    curVarSum += dc * dc;
    refVarSum += dr * dr;
    covSum += dc * dr;
  }
  const rawCurStd = Math.sqrt(curVarSum / n);
  const rawRefStd = Math.sqrt(refVarSum / n);
  // Only apply contrast-gain normalization when the two frames remain strongly correlated
  // (global exposure / shadow shifts keep Pearson r >= 0.94, whereas a uniform hand occluding
  // a textured board drops r below 0.85 and must NOT contract expected reference contrast).
  let gain = 1;
  if (rawCurStd >= 12 && rawRefStd >= 12) {
    const corr = covSum / (n * rawCurStd * rawRefStd);
    if (corr >= 0.88) {
      const rawGain = rawCurStd / rawRefStd;
      gain = rawGain < 0.7 ? 0.7 : rawGain > 1.45 ? 1.45 : rawGain;
    }
  }

  let absDiffSum = 0;
  let changedCount = 0;
  let borderChangedCount = 0;
  let borderTotal = 0;
  const borderBand = Math.max(4, Math.floor(size * 0.08));

  for (let i = 0; i < n; i++) {
    const expected = (refGray[i] - refMeanLuma) * gain + curMeanLuma;
    const diff = Math.abs(curGray[i] - expected);
    absDiffSum += diff;
    const isChanged = diff >= thresh;
    if (isChanged) {
      changedCount++;
    }
    const row = (i / size) | 0;
    const col = i - row * size;
    if (
      row < borderBand ||
      row >= size - borderBand ||
      col < borderBand ||
      col >= size - borderBand
    ) {
      borderTotal++;
      if (isChanged) borderChangedCount++;
    }
  }

  const meanAbsDiff = absDiffSum / n;
  const changedAreaRatio = changedCount / n;
  const borderRatio = borderTotal > 0 ? borderChangedCount / borderTotal : 0;

  // Combine mean diff magnitude and active changed area into normalized [0, 1] motionScore.
  // A localized piece move changes ~2-4% of the ROI (moderate motion), whereas a hand/arm
  // sweeping across the board changes 15-45% of pixels and/or border pixels strongly.
  const intensityEnergy = clamp01(meanAbsDiff / 36);
  const areaEnergy = clamp01(changedAreaRatio / 0.35);
  const motionScore = clamp01(0.45 * intensityEnergy + 0.55 * areaEnergy);

  return { motionScore, changedAreaRatio, borderRatio };
}

/**
 * Ultra-cheap Wake-on-Motion stillness gate for event-driven neural inference.
 *
 * - Compares 160x160 illumination-compensated grayscale frames sampled strictly inside the
 *   calibrated board quadrilateral (avoiding false triggers from torso/table outside the board).
 * - Uses pure inter-frame motion/hand gating with long-gap drift tolerance so post-move shadow
 *   gradients or WASM inference stalls never lock out move detection.
 * - Suppresses expensive neural inference while static (>85-90% of a typical game),
 *   waking inference once motion settles for `settleMs` (350-500ms) plus a low-rate
 *   `heartbeatMs` (2s) recovery pulse.
 */
export class WakeOnMotionGate {
  private readonly config: WakeOnMotionConfig;
  private prevGray: Uint8Array | null = null;
  private prevMeanLuma = 0;
  private prevQuad: BoardCorners | null = null;
  private prevTimestampMs: number | null = null;

  private pendingPostMotionInference = false;
  private stillSinceMs: number | null = null;
  private lastInferenceAtMs: number | null = null;
  private forceNext = false;

  private totalFrames = 0;
  private inferredFrames = 0;
  private skippedFrames = 0;

  constructor(config?: Partial<WakeOnMotionConfig>) {
    this.config = { ...DEFAULT_WAKE_ON_MOTION_CONFIG, ...config };
  }

  getConfig(): WakeOnMotionConfig {
    return { ...this.config };
  }

  /** Force the next non-occluded frame to run inference (e.g. after corner recalibration). */
  forceNextInference(): void {
    this.forceNext = true;
  }

  reset(): void {
    this.prevGray = null;
    this.prevMeanLuma = 0;
    this.prevQuad = null;
    this.prevTimestampMs = null;
    this.pendingPostMotionInference = false;
    this.stillSinceMs = null;
    this.lastInferenceAtMs = null;
    this.forceNext = false;
    this.totalFrames = 0;
    this.inferredFrames = 0;
    this.skippedFrames = 0;
  }

  /**
   * Re-anchor the grayscale ROI baseline to new board corners on the current frame
   * without counting an extra frame or forcing a redundant neural inference.
   */
  updateBaseline(
    imageData: ImageDataLike,
    corners?: BoardCorners | null,
    timestampMs?: number
  ): void {
    const quad = resolveQuad(corners);
    const { gray, meanLuma } = downsampleGrayscaleRoi(
      imageData,
      this.config.sampleSize,
      quad,
      this.config.roiPadding
    );
    this.prevGray = gray;
    this.prevMeanLuma = meanLuma;
    this.prevQuad = quad;
    this.prevTimestampMs = timestampMs ?? null;
  }

  getStats(): WakeOnMotionStats {
    const skipRate = this.totalFrames > 0 ? this.skippedFrames / this.totalFrames : 0;
    return {
      totalFrames: this.totalFrames,
      inferredFrames: this.inferredFrames,
      skippedFrames: this.skippedFrames,
      skipRate,
      skipPercent: Math.round(skipRate * 1000) / 10,
      lastInferenceAtMs: this.lastInferenceAtMs,
    };
  }

  evaluate(
    imageData: ImageDataLike,
    timestampMs: number,
    corners?: BoardCorners | null
  ): WakeOnMotionResult {
    this.totalFrames++;

    const quad = resolveQuad(corners);
    const roiShiftedSignificantly =
      this.prevQuad !== null && maxCornerShift(quad, this.prevQuad) > 0.06;

    const activeQuad = this.prevQuad && !roiShiftedSignificantly ? this.prevQuad : quad;
    const { gray, meanLuma } = downsampleGrayscaleRoi(
      imageData,
      this.config.sampleSize,
      activeQuad,
      this.config.roiPadding
    );

    // First frame or ROI changed significantly -> run initial baseline inference
    if (!this.prevGray || roiShiftedSignificantly) {
      this.prevGray = gray;
      this.prevMeanLuma = meanLuma;
      this.prevQuad = activeQuad;
      this.prevTimestampMs = timestampMs;
      this.stillSinceMs = timestampMs;
      this.lastInferenceAtMs = timestampMs;
      this.pendingPostMotionInference = false;
      this.forceNext = false;
      this.inferredFrames++;

      return {
        motionScore: 0,
        changedAreaRatio: 0,
        isMoving: false,
        isHandPresent: false,
        isSettling: false,
        shouldRunInference: true,
        reason: 'initial',
        stillDurationMs: 0,
        stats: this.getStats(),
      };
    }

    const size = this.config.sampleSize;
    const thresh = this.config.pixelDeltaThreshold;
    const isLongGap =
      this.prevTimestampMs !== null && timestampMs - this.prevTimestampMs > LONG_GAP_MS;

    // Illumination-compensated inter-frame diff (removes global auto-exposure flicker)
    const inter = computeFrameDiffMetrics(
      gray,
      meanLuma,
      this.prevGray,
      this.prevMeanLuma,
      size,
      thresh
    );

    const interIsMoving = inter.motionScore >= this.config.motionThreshold;
    let isHandPresent: boolean;
    if (isLongGap) {
      // After a long inter-frame gap (e.g. ~500ms WASM inference pass), require stronger
      // local contrast delta to flag hand intrusion so moderate lighting/shadow drift does
      // not falsely trigger "Hand in Frame" while real sudden hand entry still pauses tracking.
      const strictMetrics = computeFrameDiffMetrics(
        gray,
        meanLuma,
        this.prevGray,
        this.prevMeanLuma,
        size,
        Math.round(thresh * 1.6)
      );
      isHandPresent =
        strictMetrics.motionScore >= Math.max(this.config.handMotionThreshold * 1.5, 0.28) ||
        strictMetrics.changedAreaRatio >= Math.max(this.config.handAreaThreshold * 1.5, 0.3) ||
        (strictMetrics.motionScore >= this.config.motionThreshold &&
          strictMetrics.borderRatio >= 0.3);
    } else {
      isHandPresent =
        inter.motionScore >= this.config.handMotionThreshold ||
        inter.changedAreaRatio >= this.config.handAreaThreshold ||
        (interIsMoving && inter.borderRatio >= 0.25);
    }

    const motionScore = inter.motionScore;
    const changedAreaRatio = inter.changedAreaRatio;

    this.prevGray = gray;
    this.prevMeanLuma = meanLuma;
    this.prevTimestampMs = timestampMs;

    const isMoving = interIsMoving || isHandPresent;

    if (isMoving || isHandPresent) {
      this.pendingPostMotionInference = true;
      this.stillSinceMs = null;
      this.skippedFrames++;
      return {
        motionScore,
        changedAreaRatio,
        isMoving: true,
        isHandPresent,
        isSettling: true,
        shouldRunInference: false,
        reason: 'skipped_motion',
        stillDurationMs: 0,
        stats: this.getStats(),
      };
    }

    // Frame is still (re-anchor timers if wall-clock Date.now() jumped backwards)
    if (this.stillSinceMs === null || timestampMs < this.stillSinceMs) {
      this.stillSinceMs = timestampMs;
    }
    if (this.lastInferenceAtMs !== null && timestampMs < this.lastInferenceAtMs) {
      this.lastInferenceAtMs = timestampMs;
    }
    const stillDurationMs = Math.max(0, timestampMs - this.stillSinceMs);

    if (this.forceNext) {
      this.forceNext = false;
      this.pendingPostMotionInference = false;
      this.lastInferenceAtMs = timestampMs;
      this.inferredFrames++;
      return {
        motionScore,
        changedAreaRatio,
        isMoving: false,
        isHandPresent: false,
        isSettling: false,
        shouldRunInference: true,
        reason: 'forced',
        stillDurationMs,
        stats: this.getStats(),
      };
    }

    // Motion recently occurred and has now settled for >= settleMs
    if (this.pendingPostMotionInference && stillDurationMs >= this.config.settleMs) {
      this.pendingPostMotionInference = false;
      this.lastInferenceAtMs = timestampMs;
      this.inferredFrames++;
      return {
        motionScore,
        changedAreaRatio,
        isMoving: false,
        isHandPresent: false,
        isSettling: false,
        shouldRunInference: true,
        reason: 'settled_after_motion',
        stillDurationMs,
        stats: this.getStats(),
      };
    }

    // Low-rate recovery heartbeat while static
    const sinceLastInference =
      this.lastInferenceAtMs === null ? Infinity : timestampMs - this.lastInferenceAtMs;
    if (
      !this.pendingPostMotionInference &&
      this.config.heartbeatMs > 0 &&
      sinceLastInference >= this.config.heartbeatMs
    ) {
      this.lastInferenceAtMs = timestampMs;
      this.inferredFrames++;
      return {
        motionScore,
        changedAreaRatio,
        isMoving: false,
        isHandPresent: false,
        isSettling: false,
        shouldRunInference: true,
        reason: 'heartbeat',
        stillDurationMs,
        stats: this.getStats(),
      };
    }

    this.skippedFrames++;
    return {
      motionScore,
      changedAreaRatio,
      isMoving: false,
      isHandPresent: false,
      isSettling: this.pendingPostMotionInference,
      shouldRunInference: false,
      reason: 'skipped_static',
      stillDurationMs,
      stats: this.getStats(),
    };
  }
}
