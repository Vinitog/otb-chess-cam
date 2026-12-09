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

/**
 * Extract illumination-normalized luminance, chromaticity, and Sobel edge features
 * from the inner crop of all 64 squares of a top-down warped board image.
 */
function extractBoardFeatures(
  warped: WarpedBoardImage,
  innerCropFraction: number
): BoardPatchFeatures {
  const { data, width } = warped;
  const nPixels = width * width;
  const sqSize = width >> 3;
  const cropSide = Math.max(4, Math.min(sqSize, Math.round(sqSize * innerCropFraction)));
  const margin = (sqSize - cropSide) >> 1;
  const edgeSide = Math.max(2, cropSide - 2);

  // Step 1: Compute board-wide luminance & chroma statistics for affine lighting invariance
  const fullLuma = new Float32Array(nPixels);
  const fullRG = new Float32Array(nPixels);
  const fullBY = new Float32Array(nPixels);

  let sumL = 0;
  let sumRG = 0;
  let sumBY = 0;
  for (let i = 0; i < nPixels; i++) {
    const p = i * 4;
    const r = data[p];
    const g = data[p + 1];
    const b = data[p + 2];
    const l = 0.299 * r + 0.587 * g + 0.114 * b;
    const rg = r - g;
    const by = 0.5 * (r + g) - b;
    fullLuma[i] = l;
    fullRG[i] = rg;
    fullBY[i] = by;
    sumL += l;
    sumRG += rg;
    sumBY += by;
  }

  const meanL = sumL / nPixels;
  const meanRG = sumRG / nPixels;
  const meanBY = sumBY / nPixels;

  let varL = 0;
  let varRG = 0;
  let varBY = 0;
  for (let i = 0; i < nPixels; i++) {
    const dL = fullLuma[i] - meanL;
    const dRG = fullRG[i] - meanRG;
    const dBY = fullBY[i] - meanBY;
    varL += dL * dL;
    varRG += dRG * dRG;
    varBY += dBY * dBY;
  }
  // Guard std floors so low-contrast or grayscale boards don't amplify sensor noise
  const stdL = Math.max(12, Math.sqrt(varL / nPixels));
  const stdRG = Math.max(12, Math.sqrt(varRG / nPixels));
  const stdBY = Math.max(12, Math.sqrt(varBY / nPixels));
  const invStdL = 1 / stdL;
  const invStdRG = 1 / stdRG;
  const invStdBY = 1 / stdBY;

  const patchLen = cropSide * cropSide;
  const edgeLen = edgeSide * edgeSide;
  const lumaOut = new Float32Array(64 * patchLen);
  const rgOut = new Float32Array(64 * patchLen);
  const byOut = new Float32Array(64 * patchLen);
  const sobelOut = new Float32Array(64 * edgeLen);

  // Step 2: Populate inner 60% normalized patches and Sobel edge magnitudes for all 64 squares (a8..h1)
  for (let sq = 0; sq < 64; sq++) {
    const row = sq >> 3;
    const col = sq & 7;
    const baseY = row * sqSize + margin;
    const baseX = col * sqSize + margin;
    const patchOffset = sq * patchLen;

    for (let py = 0; py < cropSide; py++) {
      const sy = baseY + py;
      const rowStart = sy * width + baseX;
      const dstRow = patchOffset + py * cropSide;
      for (let px = 0; px < cropSide; px++) {
        const idx = rowStart + px;
        lumaOut[dstRow + px] = (fullLuma[idx] - meanL) * invStdL;
        rgOut[dstRow + px] = (fullRG[idx] - meanRG) * invStdRG;
        byOut[dstRow + px] = (fullBY[idx] - meanBY) * invStdBY;
      }
    }

    // 3x3 Sobel gradient magnitude on normalized luminance patch
    const edgeOffset = sq * edgeLen;
    let eIdx = edgeOffset;
    for (let py = 1; py < cropSide - 1; py++) {
      const r0 = patchOffset + (py - 1) * cropSide;
      const r1 = patchOffset + py * cropSide;
      const r2 = patchOffset + (py + 1) * cropSide;
      for (let px = 1; px < cropSide - 1; px++) {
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
    patchSide: cropSide,
    edgeSide,
  };
}

/**
 * Compare current and reference square patch features into a 64-element Float32Array in [0, 1]
 * ordered in canonical FEN order (0 = a8 .. 63 = h1).
 */
function compareBoardFeatures(
  cur: BoardPatchFeatures,
  ref: BoardPatchFeatures,
  saturationScale: number
): Float32Array {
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
      const rl = ref.luma[idx];
      curMeanL += cl;
      refMeanL += rl;
      lumaSum += Math.abs(cl - rl);
      chromaSum +=
        0.5 * (Math.abs(cur.rg[idx] - ref.rg[idx]) + Math.abs(cur.by[idx] - ref.by[idx]));
    }
    curMeanL /= patchLen;
    refMeanL /= patchLen;

    let curVarL = 0;
    let refVarL = 0;
    for (let i = 0; i < patchLen; i++) {
      const idx = pStart + i;
      const dc = cur.luma[idx] - curMeanL;
      const dr = ref.luma[idx] - refMeanL;
      curVarL += dc * dc;
      refVarL += dr * dr;
    }
    const stdDiff = Math.abs(Math.sqrt(curVarL / patchLen) - Math.sqrt(refVarL / patchLen));

    const eStart = sq * edgeLen;
    let edgeSum = 0;
    for (let i = 0; i < edgeLen; i++) {
      edgeSum += Math.abs(cur.sobel[eStart + i] - ref.sobel[eStart + i]);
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

  // Adaptive background noise floor: 75th percentile (49th lowest of 64 squares).
  // Even during 4-square castling, at least 60 squares are unchanged, so index 48
  // reliably tracks the upper noise envelope (including highlight-clipped pieces).
  const sorted = Array.from(raw).sort((a, b) => a - b);
  const bgNoise = sorted[48];
  const floor = Math.max(0.05, bgNoise * 1.15);

  const scores = new Float32Array(64);
  for (let sq = 0; sq < 64; sq++) {
    const clean = Math.max(0, raw[sq] - floor);
    scores[sq] = clean <= 1e-4 ? 0 : clamp01(1 - Math.exp(-clean / saturationScale));
  }
  return scores;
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
      if (this.corners !== ctx.corners) {
        this.corners = ctx.corners;
      }
      activeCorners = ctx.corners;
    } else if (this.corners && isConvexQuad(this.corners)) {
      activeCorners = this.corners;
    } else {
      const est = estimateBoardCorners(imageData);
      if (est.corners && est.confidence >= 0.35) {
        detectedCorners = orientCorners(est.corners, this.orientation);
        this.corners = detectedCorners;
        activeCorners = detectedCorners;
      } else {
        activeCorners = orientCorners(DEFAULT_CORNERS, this.orientation);
      }
    }

    const motion = this.wakeOnMotion.evaluate(imageData, ctx.timestamp, activeCorners);

    // If hand/motion is present, skip reference capture & diffing
    if (motion.isHandPresent) {
      return {
        timestamp: ctx.timestamp,
        isHandPresent: true,
        motionScore: motion.motionScore,
        diffScores: null,
        detectedCorners,
        confidence: 0,
        latencyMs: performance.now() - start,
        engineId: this.id,
      };
    }

    const warped = warpBoardGrid(imageData, activeCorners, this.gridSize);
    const features = extractBoardFeatures(warped, this.innerCropFraction);

    // Snapshot reference frame if explicitly requested or on first clean frame
    if (ctx.captureReference || !this.referenceFeatures) {
      this.referenceFeatures = features;
      this.referenceFen = ctx.fen;
      const zeros = new Float32Array(64);
      this.lastDiffFloat32 = zeros;
      return {
        timestamp: ctx.timestamp,
        isHandPresent: false,
        motionScore: motion.motionScore,
        diffScores: Array.from(zeros),
        detectedCorners,
        confidence: 0.9,
        latencyMs: performance.now() - start,
        engineId: this.id,
      };
    }

    const diffFloat = compareBoardFeatures(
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

    const bleedDir = computePerspectiveBleedDir(activeCorners);

    return {
      timestamp: ctx.timestamp,
      isHandPresent: false,
      motionScore: motion.motionScore,
      diffScores: Array.from(diffFloat),
      detectedCorners,
      perspectiveBleedDir: bleedDir,
      confidence,
      latencyMs: performance.now() - start,
      engineId: this.id,
    };
  }
}
