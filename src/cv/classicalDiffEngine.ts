import type {
  BoardCorners,
  BoardObservation,
  BoardOrientation,
  BoardVisionEngine,
  VisionFrameContext,
} from '../types/index.ts';
import {
  computePerspectiveBleedDir,
  isConvexQuad,
  orientCorners,
  warpBoardGrid,
  type WarpedBoardImage,
} from './homography.ts';
import {
  WakeOnMotionGate,
  downsampleGrayscaleRoi,
  type ImageDataLike,
  type WakeOnMotionConfig,
  type WakeOnMotionStats,
} from './wakeOnMotion.ts';

export interface ClassicalDiffEngineOptions {
  /** Warped board size in pixels (must be divisible by 8). Default: 256 (32px/square). */
  gridSize?: number;
  /** Fraction of each square's inner width/height kept to reduce oblique piece bleed. Default: 0.6. */
  innerCropFraction?: number;
  /** Initial calibrated corners [a8, h8, h1, a1] in normalized [0..1] coordinates. */
  corners?: BoardCorners | null;
  /** Board orientation if auto-estimating corners. Default: 'white'. */
  orientation?: BoardOrientation;
  /** Optional Wake-on-Motion configuration overrides. */
  wakeOnMotion?: Partial<WakeOnMotionConfig>;
  /** Exponential saturation scale for mapping raw feature deltas into [0, 1]. Default: 0.42. */
  diffSaturationScale?: number;
}

export interface EstimatedCornersResult {
  corners: BoardCorners | null;
  confidence: number;
}

interface BoardPatchFeatures {
  /** Per-square normalized luminance patches (64 * patchLen). */
  luma: Float32Array;
  /** Per-square normalized red-green chroma patches (64 * patchLen). */
  rg: Float32Array;
  /** Per-square normalized blue-yellow chroma patches (64 * patchLen). */
  by: Float32Array;
  /** Per-square Sobel edge magnitude patches (64 * edgeLen). */
  sobel: Float32Array;
  /** Raw inner-crop RGB pixels (64 * patchLen * 3) for clipping-aware exposure matching. */
  rgb: Uint8Array;
  /** Inner-crop RGB channel means and stds for detecting global exposure/clipping shifts. */
  meanR: number;
  meanG: number;
  meanB: number;
  stdR: number;
  stdG: number;
  stdB: number;
  /** Number of inner-crop pixels near 8-bit sensor clipping (<=2 or >=253). */
  clippedCount: number;
  patchSide: number;
  edgeSide: number;
}

const DEFAULT_CORNERS: BoardCorners = [
  [0.12, 0.12],
  [0.88, 0.12],
  [0.88, 0.88],
  [0.12, 0.88],
];

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function buildNormalizedPatchFeaturesFromRgb(
  rgb: Uint8Array,
  patchSide: number,
  edgeSide: number
): BoardPatchFeatures {
  const patchLen = patchSide * patchSide;
  const edgeLen = edgeSide * edgeSide;
  const totalPixels = 64 * patchLen;

  const rawL = new Float32Array(totalPixels);
  const rawRG = new Float32Array(totalPixels);
  const rawBY = new Float32Array(totalPixels);

  let sumL = 0;
  let sumRG = 0;
  let sumBY = 0;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let clippedCount = 0;

  for (let i = 0; i < totalPixels; i++) {
    const p = i * 3;
    const r = rgb[p];
    const g = rgb[p + 1];
    const b = rgb[p + 2];
    if (r >= 253 || g >= 253 || b >= 253 || r <= 2 || g <= 2 || b <= 2) {
      clippedCount++;
    }
    const l = 0.299 * r + 0.587 * g + 0.114 * b;
    const rg = r - g;
    const by = 0.5 * (r + g) - b;
    rawL[i] = l;
    rawRG[i] = rg;
    rawBY[i] = by;
    sumL += l;
    sumRG += rg;
    sumBY += by;
    sumR += r;
    sumG += g;
    sumB += b;
  }

  const meanL = sumL / totalPixels;
  const meanRG = sumRG / totalPixels;
  const meanBY = sumBY / totalPixels;
  const meanR = sumR / totalPixels;
  const meanG = sumG / totalPixels;
  const meanB = sumB / totalPixels;

  let varL = 0;
  let varRG = 0;
  let varBY = 0;
  let varR = 0;
  let varG = 0;
  let varB = 0;
  for (let i = 0; i < totalPixels; i++) {
    const dL = rawL[i] - meanL;
    const dRG = rawRG[i] - meanRG;
    const dBY = rawBY[i] - meanBY;
    varL += dL * dL;
    varRG += dRG * dRG;
    varBY += dBY * dBY;

    const p = i * 3;
    const dR = rgb[p] - meanR;
    const dG = rgb[p + 1] - meanG;
    const dB = rgb[p + 2] - meanB;
    varR += dR * dR;
    varG += dG * dG;
    varB += dB * dB;
  }

  // Guard std floors so low-contrast or grayscale boards don't amplify sensor noise
  const stdL = Math.max(12, Math.sqrt(varL / totalPixels));
  const stdRG = Math.max(12, Math.sqrt(varRG / totalPixels));
  const stdBY = Math.max(12, Math.sqrt(varBY / totalPixels));
  const invStdL = 1 / stdL;
  const invStdRG = 1 / stdRG;
  const invStdBY = 1 / stdBY;

  const lumaOut = new Float32Array(totalPixels);
  const rgOut = new Float32Array(totalPixels);
  const byOut = new Float32Array(totalPixels);
  const sobelOut = new Float32Array(64 * edgeLen);

  for (let i = 0; i < totalPixels; i++) {
    lumaOut[i] = (rawL[i] - meanL) * invStdL;
    rgOut[i] = (rawRG[i] - meanRG) * invStdRG;
    byOut[i] = (rawBY[i] - meanBY) * invStdBY;
  }

  for (let sq = 0; sq < 64; sq++) {
    const patchOffset = sq * patchLen;
    let eIdx = sq * edgeLen;
    for (let py = 1; py < patchSide - 1; py++) {
      const r0 = patchOffset + (py - 1) * patchSide;
      const r1 = patchOffset + py * patchSide;
      const r2 = patchOffset + (py + 1) * patchSide;
      for (let px = 1; px < patchSide - 1; px++) {
        const tl = lumaOut[r0 + px - 1];
        const tc = lumaOut[r0 + px];
        const tr = lumaOut[r0 + px + 1];
        const ml = lumaOut[r1 + px - 1];
        const mr = lumaOut[r1 + px + 1];
        const bl = lumaOut[r2 + px - 1];
        const bc = lumaOut[r2 + px];
        const br = lumaOut[r2 + px + 1];

        const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
        const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
        sobelOut[eIdx++] = Math.hypot(gx, gy) * 0.25;
      }
    }
  }

  return {
    luma: lumaOut,
    rg: rgOut,
    by: byOut,
    sobel: sobelOut,
    rgb,
    meanR,
    meanG,
    meanB,
    stdR: Math.sqrt(varR / totalPixels),
    stdG: Math.sqrt(varG / totalPixels),
    stdB: Math.sqrt(varB / totalPixels),
    clippedCount,
    patchSide,
    edgeSide,
  };
}

/**
 * Extract illumination-normalized luminance, chromaticity, and Sobel edge features
 * from the inner crop of all 64 squares of a top-down warped board image.
 */
function extractBoardFeatures(
  warped: WarpedBoardImage,
  innerCropFraction: number
): BoardPatchFeatures {
  const { data, width } = warped;
  const sqSize = width >> 3;
  const cropSide = Math.max(4, Math.min(sqSize, Math.round(sqSize * innerCropFraction)));
  const margin = (sqSize - cropSide) >> 1;
  const edgeSide = Math.max(2, cropSide - 2);
  const patchLen = cropSide * cropSide;
  const rgb = new Uint8Array(64 * patchLen * 3);

  for (let sq = 0; sq < 64; sq++) {
    const row = sq >> 3;
    const col = sq & 7;
    const baseY = row * sqSize + margin;
    const baseX = col * sqSize + margin;
    let dst = sq * patchLen * 3;

    for (let py = 0; py < cropSide; py++) {
      const sy = baseY + py;
      const rowStart = sy * width + baseX;
      for (let px = 0; px < cropSide; px++) {
        const p = (rowStart + px) * 4;
        rgb[dst++] = data[p];
        rgb[dst++] = data[p + 1];
        rgb[dst++] = data[p + 2];
      }
    }
  }

  return buildNormalizedPatchFeaturesFromRgb(rgb, cropSide, edgeSide);
}

/**
 * When global camera auto-exposure shifts and saturates highlights/shadows (8-bit clipping),
 * estimate a global per-channel affine transform strictly from mutually unclipped pixels
 * and project `ref` into `cur`'s clipped sensor range so clipped unchanged pieces do not
 * generate false diffs while moved squares and camera bumps remain fully visible.
 */
function projectReferenceForClippingShift(
  cur: BoardPatchFeatures,
  ref: BoardPatchFeatures
): BoardPatchFeatures {
  const totalPixels = 64 * cur.patchSide * cur.patchSide;
  const curRgb = cur.rgb;
  const refRgb = ref.rgb;

  const gains = [1, 1, 1];
  const biases = [0, 0, 0];

  for (let ch = 0; ch < 3; ch++) {
    let count = 0;
    let sumCur = 0;
    let sumRef = 0;
    for (let i = 0; i < totalPixels; i++) {
      const idx = i * 3 + ch;
      const cv = curRgb[idx];
      const rv = refRgb[idx];
      if (cv >= 4 && cv <= 251 && rv >= 4 && rv <= 251) {
        sumCur += cv;
        sumRef += rv;
        count++;
      }
    }
    if (count < totalPixels * 0.15) {
      return ref;
    }
    const mCur = sumCur / count;
    const mRef = sumRef / count;

    let varCur = 0;
    let varRef = 0;
    for (let i = 0; i < totalPixels; i++) {
      const idx = i * 3 + ch;
      const cv = curRgb[idx];
      const rv = refRgb[idx];
      if (cv >= 4 && cv <= 251 && rv >= 4 && rv <= 251) {
        const dc = cv - mCur;
        const dr = rv - mRef;
        varCur += dc * dc;
        varRef += dr * dr;
      }
    }
    const sRef = Math.sqrt(varRef / count);
    const sCur = Math.sqrt(varCur / count);
    const a = sRef > 4 ? Math.min(2, Math.max(0.5, sCur / sRef)) : 1;
    const b = Math.min(90, Math.max(-90, mCur - a * mRef));
    gains[ch] = a;
    biases[ch] = b;
  }

  const projectedRgb = new Uint8Array(refRgb.length);
  for (let i = 0; i < totalPixels; i++) {
    const p = i * 3;
    for (let ch = 0; ch < 3; ch++) {
      const v = Math.round(gains[ch] * refRgb[p + ch] + biases[ch]);
      projectedRgb[p + ch] = v < 0 ? 0 : v > 255 ? 255 : v;
    }
  }

  return buildNormalizedPatchFeaturesFromRgb(projectedRgb, ref.patchSide, ref.edgeSide);
}

function meanCornerShift(a: BoardCorners | null, b: BoardCorners | null): number {
  if (!a || !b) return 1;
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    sum += Math.hypot(a[i][0] - b[i][0], a[i][1] - b[i][1]);
  }
  return sum / 4;
}

interface CompareBoardFeaturesResult {
  scores: Float32Array;
  rawGlobalDrift: number;
}

/**
 * Compare current and reference square patch features into a 64-element Float32Array in [0, 1]
 * ordered in canonical FEN order (0 = a8 .. 63 = h1), plus the median raw square shift
 * (`rawGlobalDrift`) prior to noise-floor subtraction for bump / lighting drift detection.
 */
function compareBoardFeatures(
  cur: BoardPatchFeatures,
  ref: BoardPatchFeatures,
  saturationScale: number
): CompareBoardFeaturesResult {
  const hasClippingShift =
    (cur.clippedCount > 0 || ref.clippedCount > 0) &&
    (Math.abs(cur.meanR - ref.meanR) > 6 ||
      Math.abs(cur.meanG - ref.meanG) > 6 ||
      Math.abs(cur.meanB - ref.meanB) > 6 ||
      Math.abs(cur.stdR - ref.stdR) > 5 ||
      Math.abs(cur.stdG - ref.stdG) > 5 ||
      Math.abs(cur.stdB - ref.stdB) > 5);

  const effRef = hasClippingShift ? projectReferenceForClippingShift(cur, ref) : ref;

  const raw = new Float32Array(64);
  const patchLen = cur.patchSide * cur.patchSide;
  const edgeLen = cur.edgeSide * cur.edgeSide;

  for (let sq = 0; sq < 64; sq++) {
    const pStart = sq * patchLen;
    let lumaSum = 0;
    let chromaSum = 0;
    let curMeanL = 0;
    let refMeanL = 0;
    for (let i = 0; i < patchLen; i++) {
      const idx = pStart + i;
      const cl = cur.luma[idx];
      const rl = effRef.luma[idx];
      curMeanL += cl;
      refMeanL += rl;
      lumaSum += Math.abs(cl - rl);
      chromaSum +=
        0.5 * (Math.abs(cur.rg[idx] - effRef.rg[idx]) + Math.abs(cur.by[idx] - effRef.by[idx]));
    }
    curMeanL /= patchLen;
    refMeanL /= patchLen;

    let curVarL = 0;
    let refVarL = 0;
    for (let i = 0; i < patchLen; i++) {
      const idx = pStart + i;
      const dc = cur.luma[idx] - curMeanL;
      const dr = effRef.luma[idx] - refMeanL;
      curVarL += dc * dc;
      refVarL += dr * dr;
    }
    const stdDiff = Math.abs(Math.sqrt(curVarL / patchLen) - Math.sqrt(refVarL / patchLen));

    const eStart = sq * edgeLen;
    let edgeSum = 0;
    for (let i = 0; i < edgeLen; i++) {
      edgeSum += Math.abs(cur.sobel[eStart + i] - effRef.sobel[eStart + i]);
    }

    const meanLumaDiff = lumaSum / patchLen;
    const meanShiftDiff = Math.abs(curMeanL - refMeanL);
    const meanChromaDiff = chromaSum / patchLen;
    const meanEdgeDiff = edgeSum / edgeLen;

    raw[sq] =
      0.34 * meanLumaDiff +
      0.16 * meanShiftDiff +
      0.22 * stdDiff +
      0.20 * meanChromaDiff +
      0.38 * meanEdgeDiff;
  }

  // Adaptive background noise floor: 38th percentile (25th lowest of 64 squares), capped at 0.20
  // so camera bumps (>16 shifted squares) and widespread shifts are never masked by the noise floor.
  const sorted = Array.from(raw).sort((a, b) => a - b);
  const bgNoise = sorted[24];
  const rawGlobalDrift = sorted[31];
  const floor = Math.min(0.2, Math.max(0.05, bgNoise * 1.15));

  const scores = new Float32Array(64);
  for (let sq = 0; sq < 64; sq++) {
    const clean = Math.max(0, raw[sq] - floor);
    scores[sq] = clean <= 1e-4 ? 0 : clamp01(1 - Math.exp(-clean / saturationScale));
  }
  return { scores, rawGlobalDrift };
}

/**
 * Lightweight client-side edge & contrast projection heuristic to estimate initial
 * chessboard corners [TL, TR, BR, BL] in normalized [0..1] coordinates.
 * Works with zero downloads and gives users a smart starting quad for manual fine-tuning.
 */
export function estimateBoardCorners(imageData: ImageDataLike): EstimatedCornersResult {
  const size = 128;
  const { gray } = downsampleGrayscaleRoi(imageData, size, null, 0);

  const rowEnergy = new Float64Array(size);
  const colEnergy = new Float64Array(size);
  let totalEnergy = 0;

  for (let y = 1; y < size - 1; y++) {
    const row = y * size;
    for (let x = 1; x < size - 1; x++) {
      const gx = Math.abs(gray[row + x + 1] - gray[row + x - 1]);
      const gy = Math.abs(gray[(y + 1) * size + x] - gray[(y - 1) * size + x]);
      const e = gx + gy;
      // Ignore very weak sensor noise
      if (e > 22) {
        rowEnergy[y] += e;
        colEnergy[x] += e;
        totalEnergy += e;
      }
    }
  }

  if (totalEnergy < size * size * 1.5) {
    return { corners: null, confidence: 0 };
  }

  const findBounds = (profile: Float64Array): [number, number] => {
    let maxVal = 0;
    for (let i = 1; i < size - 1; i++) {
      if (profile[i] > maxVal) maxVal = profile[i];
    }
    const thresh = maxVal * 0.22;
    let lo = 1;
    let hi = size - 2;
    while (lo < size - 2 && profile[lo] < thresh) lo++;
    while (hi > lo && profile[hi] < thresh) hi--;
    return [lo, hi];
  };

  const [x0, x1] = findBounds(colEnergy);
  const [y0, y1] = findBounds(rowEnergy);
  const bw = x1 - x0;
  const bh = y1 - y0;

  if (bw < size * 0.25 || bh < size * 0.25) {
    return { corners: null, confidence: 0.1 };
  }

  // Score checkerboard periodicity along the detected bounding region to gauge confidence
  let alternatingMatches = 0;
  let comparisons = 0;
  const stepX = bw / 8;
  const stepY = bh / 8;
  const cellMeans: number[] = new Array(64).fill(0);

  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const cx = Math.min(size - 1, Math.max(0, Math.round(x0 + (c + 0.5) * stepX)));
      const cy = Math.min(size - 1, Math.max(0, Math.round(y0 + (r + 0.5) * stepY)));
      cellMeans[r * 8 + c] = gray[cy * size + cx];
    }
  }

  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 7; c++) {
      const diff = Math.abs(cellMeans[r * 8 + c] - cellMeans[r * 8 + c + 1]);
      if (diff >= 18) alternatingMatches++;
      comparisons++;
    }
  }
  for (let r = 0; r < 7; r++) {
    for (let c = 0; c < 8; c++) {
      const diff = Math.abs(cellMeans[r * 8 + c] - cellMeans[(r + 1) * 8 + c]);
      if (diff >= 18) alternatingMatches++;
      comparisons++;
    }
  }

  const aspect = Math.min(bw, bh) / Math.max(bw, bh);
  const periodicity = comparisons > 0 ? alternatingMatches / comparisons : 0;
  const confidence = clamp01(0.45 * periodicity + 0.35 * aspect + 0.2 * Math.min(1, bw / (size * 0.85)));

  const nx0 = clamp01(x0 / size);
  const nx1 = clamp01(x1 / size);
  const ny0 = clamp01(y0 / size);
  const ny1 = clamp01(y1 / size);

  const corners: BoardCorners = [
    [nx0, ny0],
    [nx1, ny0],
    [nx1, ny1],
    [nx0, ny1],
  ];

  return { corners, confidence: Math.round(confidence * 1000) / 1000 };
}

/**
 * Zero-download classical computer vision engine.
 *
 * Uses 4-corner perspective warp -> illumination-normalized color + Sobel edge patch
 * comparison across the inner 60% of all 64 squares -> normalized `diffScores` (0..1)
 * paired with Wake-on-Motion `motionScore` / `isHandPresent`.
 */
export class ClassicalDiffEngine implements BoardVisionEngine {
  readonly id = 'classical-diff';
  readonly name = 'Classical Diff (Zero Download)';
  readonly description =
    '0 MB on-device 4-corner warp + illumination-normalized color & Sobel edge diff. Works offline in any browser.';
  readonly mode = 'diff' as const;

  private readonly gridSize: number;
  private readonly innerCropFraction: number;
  private readonly diffSaturationScale: number;
  private readonly wakeOnMotion: WakeOnMotionGate;

  private ready = false;
  private corners: BoardCorners | null;
  private orientation: BoardOrientation;
  private referenceFeatures: BoardPatchFeatures | null = null;
  private referenceFen: string | null = null;
  private lastDiffFloat32: Float32Array | null = null;
  private pendingReferenceCapture = false;

  constructor(options?: ClassicalDiffEngineOptions) {
    const rawGrid = options?.gridSize ?? 256;
    this.gridSize = Math.max(64, Math.floor(rawGrid / 8) * 8);
    this.innerCropFraction = Math.min(0.9, Math.max(0.35, options?.innerCropFraction ?? 0.6));
    this.diffSaturationScale = options?.diffSaturationScale ?? 0.28;
    this.corners = options?.corners ?? null;
    this.orientation = options?.orientation ?? 'white';
    this.wakeOnMotion = new WakeOnMotionGate(options?.wakeOnMotion);
  }

  async init(): Promise<void> {
    this.ready = true;
  }

  dispose(): void {
    this.ready = false;
    this.referenceFeatures = null;
    this.referenceFen = null;
    this.lastDiffFloat32 = null;
    this.pendingReferenceCapture = false;
    this.wakeOnMotion.reset();
  }

  isReady(): boolean {
    return this.ready;
  }

  setCorners(corners: BoardCorners): void {
    if (!isConvexQuad(corners)) {
      throw new Error('Invalid board corners: quadrilateral must be convex');
    }
    this.corners = corners;
    // Warped grid geometry changed; invalidate old reference features
    this.referenceFeatures = null;
    this.wakeOnMotion.forceNextInference();
  }

  getCorners(): BoardCorners | null {
    return this.corners;
  }

  setOrientation(orientation: BoardOrientation): void {
    this.orientation = orientation;
  }

  hasReferenceFrame(): boolean {
    return this.referenceFeatures !== null;
  }

  getReferenceFen(): string | null {
    return this.referenceFen;
  }

  clearReferenceFrame(): void {
    this.referenceFeatures = null;
    this.referenceFen = null;
    this.pendingReferenceCapture = false;
  }

  getLastDiffScoresFloat32(): Float32Array | null {
    return this.lastDiffFloat32 ? new Float32Array(this.lastDiffFloat32) : null;
  }

  getWakeOnMotionStats(): WakeOnMotionStats {
    return this.wakeOnMotion.getStats();
  }

  setReferenceFrame(imageData: ImageData, fen?: string): void {
    this.setReferenceFrameLike(imageData, fen);
  }

  /** Accepts either browser ImageData or plain ImageDataLike (useful in Node tests). */
  setReferenceFrameLike(imageData: ImageDataLike, fen?: string): void {
    const activeCorners = this.resolveCorners(imageData);
    const warped = warpBoardGrid(imageData, activeCorners, this.gridSize);
    this.referenceFeatures = extractBoardFeatures(warped, this.innerCropFraction);
    this.referenceFen = fen ?? this.referenceFen;
    this.lastDiffFloat32 = new Float32Array(64);
    this.pendingReferenceCapture = false;
  }

  private resolveCorners(imageData: ImageDataLike, ctxCorners?: BoardCorners | null): BoardCorners {
    if (ctxCorners && isConvexQuad(ctxCorners)) {
      this.corners = ctxCorners;
      return ctxCorners;
    }
    if (this.corners && isConvexQuad(this.corners)) {
      return this.corners;
    }
    const est = estimateBoardCorners(imageData);
    if (est.corners && est.confidence >= 0.35) {
      const oriented = orientCorners(est.corners, this.orientation);
      this.corners = oriented;
      return oriented;
    }
    return orientCorners(DEFAULT_CORNERS, this.orientation);
  }

  async processFrame(imageData: ImageData, ctx: VisionFrameContext): Promise<BoardObservation> {
    return this.processFrameLike(imageData, ctx);
  }

  /** Accepts either browser ImageData or plain ImageDataLike. */
  async processFrameLike(
    imageData: ImageDataLike,
    ctx: VisionFrameContext
  ): Promise<BoardObservation> {
    const start = performance.now();
    if (!this.ready) {
      await this.init();
    }

    let detectedCorners: BoardCorners | null = null;
    let activeCorners: BoardCorners;

    if (ctx.corners && isConvexQuad(ctx.corners)) {
      if (meanCornerShift(this.corners, ctx.corners) > 0.002) {
        // Homography geometry shifted -> invalidate stale baseline before diffing
        this.referenceFeatures = null;
      }
      this.corners = ctx.corners;
      activeCorners = ctx.corners;
    } else if (this.corners && isConvexQuad(this.corners)) {
      activeCorners = this.corners;
    } else {
      const est = estimateBoardCorners(imageData);
      if (est.corners && est.confidence >= 0.35) {
        detectedCorners = orientCorners(est.corners, this.orientation);
        if (meanCornerShift(this.corners, detectedCorners) > 0.002) {
          this.referenceFeatures = null;
        }
        this.corners = detectedCorners;
        activeCorners = detectedCorners;
      } else {
        activeCorners = orientCorners(DEFAULT_CORNERS, this.orientation);
      }
    }

    if (ctx.captureReference) {
      this.pendingReferenceCapture = true;
    }

    const motion = this.wakeOnMotion.evaluate(imageData, ctx.timestamp, activeCorners);
    const bleedDir = computePerspectiveBleedDir(
      activeCorners,
      0.15,
      imageData.width,
      imageData.height
    );

    // If hand/motion is present, skip reference capture & diffing
    if (motion.isHandPresent) {
      return {
        timestamp: ctx.timestamp,
        isHandPresent: true,
        motionScore: motion.motionScore,
        diffScores: null,
        detectedCorners,
        perspectiveBleedDir: bleedDir,
        confidence: 0,
        rawGlobalDrift: 0,
        latencyMs: performance.now() - start,
        engineId: this.id,
      };
    }

    const warped = warpBoardGrid(imageData, activeCorners, this.gridSize);
    const features = extractBoardFeatures(warped, this.innerCropFraction);

    // Never snapshot referenceFeatures while moving, hand-occluded, still settling after
    // recent motion, or on the unverified 'initial' frame (unless setReferenceFrame was called explicitly).
    const canSnapshotReference =
      !motion.isMoving &&
      !motion.isHandPresent &&
      !motion.isSettling &&
      motion.reason !== 'initial';

    if (this.pendingReferenceCapture || !this.referenceFeatures) {
      if (!canSnapshotReference) {
        return {
          timestamp: ctx.timestamp,
          isHandPresent: false,
          motionScore: motion.motionScore,
          diffScores: null,
          detectedCorners,
          perspectiveBleedDir: bleedDir,
          confidence: 0,
          rawGlobalDrift: 0,
          latencyMs: performance.now() - start,
          engineId: this.id,
        };
      }

      this.referenceFeatures = features;
      this.referenceFen = ctx.fen;
      this.pendingReferenceCapture = false;
      const zeros = new Float32Array(64);
      this.lastDiffFloat32 = zeros;
      return {
        timestamp: ctx.timestamp,
        isHandPresent: false,
        motionScore: motion.motionScore,
        diffScores: Array.from(zeros),
        detectedCorners,
        perspectiveBleedDir: bleedDir,
        confidence: 0.9,
        rawGlobalDrift: 0,
        latencyMs: performance.now() - start,
        engineId: this.id,
      };
    }

    const { scores: diffFloat, rawGlobalDrift } = compareBoardFeatures(
      features,
      this.referenceFeatures,
      this.diffSaturationScale
    );
    this.lastDiffFloat32 = diffFloat;

    // Confidence degrades smoothly when motion is high or board has too many changed squares (e.g. camera bump)
    let activeSquares = 0;
    for (let i = 0; i < 64; i++) {
      if (diffFloat[i] >= 0.35) activeSquares++;
    }
    const bumpPenalty = activeSquares > 8 ? clamp01(1 - (activeSquares - 8) / 24) : 1;
    const confidence = clamp01((1 - motion.motionScore * 1.5) * bumpPenalty * 0.92);

    return {
      timestamp: ctx.timestamp,
      isHandPresent: false,
      motionScore: motion.motionScore,
      diffScores: Array.from(diffFloat),
      detectedCorners,
      perspectiveBleedDir: bleedDir,
      confidence,
      rawGlobalDrift,
      latencyMs: performance.now() - start,
      engineId: this.id,
    };
  }
}
