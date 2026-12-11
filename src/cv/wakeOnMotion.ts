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
  /** Extra normalized padding added around board corners ROI to catch entering hands. Default: 0.06. */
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
  roiPadding: 0.06,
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
  /** True when downstream neural inference should run on this frame. */
  shouldRunInference: boolean;
  /** Diagnostic reason explaining the gating decision. */
  reason: WakeOnMotionReason;
  /** Milliseconds elapsed since motion last subsided (0 while moving). */
  stillDurationMs: number;
  /** Cumulative skip/run telemetry for CV Lab display. */
  stats: WakeOnMotionStats;
}

interface NormalizedRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function computeRoiRect(corners: BoardCorners | null | undefined, padding: number): NormalizedRect {
  if (!corners || corners.length !== 4) {
    return { x0: 0, y0: 0, x1: 1, y1: 1 };
  }
  let minX = 1;
  let minY = 1;
  let maxX = 0;
  let maxY = 0;
  for (const [x, y] of corners) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  if (maxX - minX < 0.05 || maxY - minY < 0.05) {
    return { x0: 0, y0: 0, x1: 1, y1: 1 };
  }
  return {
    x0: clamp01(minX - padding),
    y0: clamp01(minY - padding),
    x1: clamp01(maxX + padding),
    y1: clamp01(maxY + padding),
  };
}

/**
 * Downsample an RGBA frame onto a `size x size` grayscale Uint8Array over the board ROI.
 * Also returns the mean luminance of the sampled patch for illumination-shift compensation.
 */
export function downsampleGrayscaleRoi(
  imageData: ImageDataLike,
  size = 160,
  corners?: BoardCorners | null,
  padding = 0.06
): { gray: Uint8Array; meanLuma: number; size: number } {
  const { data, width, height } = imageData;
  const count = size * size;
  const gray = new Uint8Array(count);

  if (width <= 0 || height <= 0 || data.length < width * height * 4) {
    return { gray, meanLuma: 0, size };
  }

  const roi = computeRoiRect(corners, padding);
  const rx0 = roi.x0 * width;
  const ry0 = roi.y0 * height;
  const rw = Math.max(1, (roi.x1 - roi.x0) * width);
  const rh = Math.max(1, (roi.y1 - roi.y0) * height);

  let sum = 0;
  let dstIdx = 0;
  for (let y = 0; y < size; y++) {
    const sy = Math.min(height - 1, Math.max(0, Math.floor(ry0 + ((y + 0.5) / size) * rh)));
    const rowOffset = sy * width;
    for (let x = 0; x < size; x++) {
      const sx = Math.min(width - 1, Math.max(0, Math.floor(rx0 + ((x + 0.5) / size) * rw)));
      const p = (rowOffset + sx) * 4;
      // Integer approximation of Rec.601 luminance: 0.299R + 0.587G + 0.114B
      const luma = (77 * data[p] + 150 * data[p + 1] + 29 * data[p + 2]) >> 8;
      gray[dstIdx++] = luma;
      sum += luma;
    }
  }

  return { gray, meanLuma: sum / count, size };
}

const HAND_HOLD_MAX_STILL_MS = 5000;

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
  const meanShift = curMeanLuma - refMeanLuma;
  const n = curGray.length;
  let absDiffSum = 0;
  let changedCount = 0;
  let borderChangedCount = 0;
  let borderTotal = 0;
  const borderBand = Math.max(4, Math.floor(size * 0.08));

  for (let i = 0; i < n; i++) {
    const diff = Math.abs(curGray[i] - refGray[i] - meanShift);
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
 * - Compares 160x160 illumination-compensated grayscale ROI frames.
 * - Flags active motion and hand-in-frame intrusion (preserving the pre-hand baseline so
 *   a motionless hovering hand never clears `isHandPresent` prematurely).
 * - Suppresses expensive neural inference while static (>85-90% of a typical game),
 *   waking inference once motion settles for `settleMs` (350-500ms) plus a low-rate
 *   `heartbeatMs` (2s) recovery pulse.
 */
export class WakeOnMotionGate {
  private readonly config: WakeOnMotionConfig;
  private prevGray: Uint8Array | null = null;
  private prevMeanLuma = 0;
  private prevRoi: NormalizedRect | null = null;

  /** Snapshot of the last clean pre-hand frame so hovering hands keep `isHandPresent = true`. */
  private preHandGray: Uint8Array | null = null;
  private preHandMeanLuma = 0;
  private handStillSinceMs: number | null = null;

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
    this.prevRoi = null;
    this.preHandGray = null;
    this.preHandMeanLuma = 0;
    this.handStillSinceMs = null;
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
  updateBaseline(imageData: ImageDataLike, corners?: BoardCorners | null): void {
    const roi = computeRoiRect(corners, this.config.roiPadding);
    const activeCorners: BoardCorners | null =
      roi.x0 === 0 && roi.y0 === 0 && roi.x1 === 1 && roi.y1 === 1
        ? null
        : [
            [roi.x0, roi.y0],
            [roi.x1, roi.y0],
            [roi.x1, roi.y1],
            [roi.x0, roi.y1],
          ];
    const { gray, meanLuma } = downsampleGrayscaleRoi(
      imageData,
      this.config.sampleSize,
      activeCorners,
      0
    );
    this.prevGray = gray;
    this.prevMeanLuma = meanLuma;
    this.prevRoi = roi;
    this.preHandGray = null;
    this.preHandMeanLuma = 0;
    this.handStillSinceMs = null;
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

    const roi = computeRoiRect(corners, this.config.roiPadding);
    const roiShiftedSignificantly =
      this.prevRoi !== null &&
      (Math.abs(roi.x0 - this.prevRoi.x0) > 0.06 ||
        Math.abs(roi.y0 - this.prevRoi.y0) > 0.06 ||
        Math.abs(roi.x1 - this.prevRoi.x1) > 0.06 ||
        Math.abs(roi.y1 - this.prevRoi.y1) > 0.06);

    const activeRoi = this.prevRoi && !roiShiftedSignificantly ? this.prevRoi : roi;
    const activeCorners: BoardCorners | null =
      activeRoi.x0 === 0 && activeRoi.y0 === 0 && activeRoi.x1 === 1 && activeRoi.y1 === 1
        ? null
        : [
            [activeRoi.x0, activeRoi.y0],
            [activeRoi.x1, activeRoi.y0],
            [activeRoi.x1, activeRoi.y1],
            [activeRoi.x0, activeRoi.y1],
          ];
    const { gray, meanLuma } = downsampleGrayscaleRoi(
      imageData,
      this.config.sampleSize,
      activeCorners,
      0
    );

    // First frame or ROI changed significantly -> run initial baseline inference
    if (!this.prevGray || roiShiftedSignificantly) {
      this.prevGray = gray;
      this.prevMeanLuma = meanLuma;
      this.prevRoi = activeRoi;
      this.preHandGray = null;
      this.preHandMeanLuma = 0;
      this.handStillSinceMs = null;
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
        shouldRunInference: true,
        reason: 'initial',
        stillDurationMs: 0,
        stats: this.getStats(),
      };
    }

    const size = this.config.sampleSize;
    const thresh = this.config.pixelDeltaThreshold;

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
    const interIsHand =
      inter.motionScore >= this.config.handMotionThreshold ||
      inter.changedAreaRatio >= this.config.handAreaThreshold ||
      (interIsMoving && inter.borderRatio >= 0.25);

    let isHandPresent = false;
    let motionScore = inter.motionScore;
    let changedAreaRatio = inter.changedAreaRatio;

    if (this.preHandGray !== null) {
      // Compare against the clean pre-hand frame so a hovering motionless hand stays flagged
      const vsPre = computeFrameDiffMetrics(
        gray,
        meanLuma,
        this.preHandGray,
        this.preHandMeanLuma,
        size,
        thresh
      );
      const stillOccluded =
        vsPre.motionScore >= this.config.handMotionThreshold ||
        vsPre.changedAreaRatio >= this.config.handAreaThreshold ||
        vsPre.borderRatio >= 0.25;

      if (stillOccluded) {
        if (!interIsMoving) {
          if (this.handStillSinceMs === null) {
            this.handStillSinceMs = timestampMs;
          }
          if (timestampMs - this.handStillSinceMs >= HAND_HOLD_MAX_STILL_MS) {
            // Permanent scene shift (e.g., bumped tripod) -> release hand lock so tracking recovers
            this.preHandGray = null;
            this.preHandMeanLuma = 0;
            this.handStillSinceMs = null;
            isHandPresent = false;
          } else {
            isHandPresent = true;
            motionScore = Math.max(motionScore, vsPre.motionScore);
            changedAreaRatio = Math.max(changedAreaRatio, vsPre.changedAreaRatio);
          }
        } else {
          this.handStillSinceMs = null;
          isHandPresent = true;
          motionScore = Math.max(motionScore, vsPre.motionScore);
          changedAreaRatio = Math.max(changedAreaRatio, vsPre.changedAreaRatio);
        }
      } else {
        // Board returned close to pre-hand baseline (or cleanly changed by a small chess move) -> hand exited
        this.preHandGray = null;
        this.preHandMeanLuma = 0;
        this.handStillSinceMs = null;
        isHandPresent = false;
      }
    } else if (interIsHand) {
      // Hand just entered -> freeze pre-hand clean baseline (do not overwrite it while hand is present)
      this.preHandGray = this.prevGray;
      this.preHandMeanLuma = this.prevMeanLuma;
      this.handStillSinceMs = null;
      isHandPresent = true;
    }

    this.prevGray = gray;
    this.prevMeanLuma = meanLuma;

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
        shouldRunInference: false,
        reason: 'skipped_motion',
        stillDurationMs: 0,
        stats: this.getStats(),
      };
    }

    // Frame is still
    if (this.stillSinceMs === null) {
      this.stillSinceMs = timestampMs;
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
      shouldRunInference: false,
      reason: 'skipped_static',
      stillDurationMs,
      stats: this.getStats(),
    };
  }
}
