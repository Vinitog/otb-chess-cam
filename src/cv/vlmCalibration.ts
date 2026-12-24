import {
  PIECE_CLASSES,
  PieceClassIndex,
  type BoardCorners,
  type BoardObservation,
  type BoardOrientation,
  type MoveDetail,
  type NormalizedPoint,
  type PieceClassId,
} from '../types/index.ts';
import {
  fenToBoardClasses,
  indexToSquare,
  pieceToClassId,
  squareToIndex,
  enumerateLegalMoves,
  resolveUciMove,
} from '../core/legalMoveTracker.ts';
import {
  applyHomography,
  computeHomography,
  computeUprightPanelRotationDeg,
  isConvexQuad,
  rotateNormalizedPoint,
  type Point2D,
} from './homography.ts';
import type { ImageDataLike } from './wakeOnMotion.ts';
import { getAppCheckTokenHeader, isAppCheckConfigured } from '../platform/firebaseAppCheck.ts';
import { getLogGameId } from '../platform/logContext.ts';

export { computeUprightPanelRotationDeg };

export type VlmMode = 'calibrate' | 'resync' | 'calibrate_and_sync' | 'disambiguate';

export type PerspectiveLeanAxis = 'h_to_a' | 'a_to_h' | '1_to_8' | '8_to_1' | 'overhead';

export type DiagramLayoutKey =
  | 'files_a_to_h_ranks_1_to_8'
  | 'files_h_to_a_ranks_8_to_1'
  | 'ranks_8_to_1_files_a_to_h'
  | 'ranks_1_to_8_files_h_to_a';

export type VlmDisambiguationVerdict =
  | 'matched_opponent_move'
  | 'matched_opponent_and_player_move'
  | 'matched_legal_move'
  | 'unchanged'
  | 'mismatch'
  | 'hand_present';

export type VlmModelId =
  | 'google/gemini-4-neon'
  | 'google/gemini-helium'
  | 'google/gemini-4-hydrogen'
  | 'google/gemini-3.8-flash'
  | 'qwen/qwen4-35b-a3b'
  | 'qwen/qwen4-max'
  | 'openai/gpt-6-luna'
  | 'openai/gpt-6.2-sol';

export interface VlmModelOption {
  id: VlmModelId;
  label: string;
  note: string;
  inputPerMillionUsd: number;
  outputPerMillionUsd: number;
}

export const DEFAULT_VLM_MODEL: VlmModelId = 'google/gemini-4-neon';
export const DEFAULT_SHADOW_VLM_MODEL: VlmModelId = 'google/gemini-helium';

export const VLM_MODEL_OPTIONS: readonly VlmModelOption[] = [
  {
    id: 'google/gemini-4-neon',
    label: 'Gemini 4 Neon (Default)',
    note: '#1 Gemini 4 vision perception · $3.00/$15.00 per 1M',
    inputPerMillionUsd: 3.0,
    outputPerMillionUsd: 15.0,
  },
  {
    id: 'google/gemini-helium',
    label: 'Gemini Helium',
    note: 'Fast successor to Hydrogen · $1.50/$7.50 per 1M',
    inputPerMillionUsd: 1.5,
    outputPerMillionUsd: 7.5,
  },
  {
    id: 'google/gemini-4-hydrogen',
    label: 'Gemini 4 Hydrogen',
    note: 'Legacy fast Gemini 4 spatial pointing · $1.50/$7.50 per 1M',
    inputPerMillionUsd: 1.5,
    outputPerMillionUsd: 7.5,
  },
  {
    id: 'google/gemini-3.8-flash',
    label: 'Gemini 3.8 Flash',
    note: 'Lower-cost Google Flash vision · $0.83/$4.13 per 1M',
    inputPerMillionUsd: 0.825,
    outputPerMillionUsd: 4.125,
  },
  {
    id: 'qwen/qwen4-35b-a3b',
    label: 'Qwen4 35B A3B',
    note: 'Open-weight multimodal · $0.02/$0.14 per 1M',
    inputPerMillionUsd: 0.024,
    outputPerMillionUsd: 0.144,
  },
  {
    id: 'qwen/qwen4-max',
    label: 'Qwen4 Max',
    note: 'Flagship open-weight vision · $1.42/$4.27 per 1M',
    inputPerMillionUsd: 1.425,
    outputPerMillionUsd: 4.275,
  },
  {
    id: 'openai/gpt-6-luna',
    label: 'GPT-6 Luna',
    note: 'Low-cost OpenAI vision · $0.10/$0.50 per 1M',
    inputPerMillionUsd: 0.1,
    outputPerMillionUsd: 0.5,
  },
  {
    id: 'openai/gpt-6.2-sol',
    label: 'GPT-6.2 Sol',
    note: 'High-accuracy OpenAI vision · $2.00/$10.00 per 1M',
    inputPerMillionUsd: 2.0,
    outputPerMillionUsd: 10.0,
  },
] as const;

export const ALLOWED_VLM_MODEL_IDS = new Set<string>(VLM_MODEL_OPTIONS.map((o) => o.id));

export type PeriodicSyncIntervalSec = 0 | 30 | 60 | 120;

export interface AiVisionSettings {
  model: VlmModelId;
  /** Automatically ask the VLM to disambiguate when local CV is uncertain or mismatched. */
  autoEscalateOnUncertain: boolean;
  /** Run a second model in parallel (shadow mode) to collect accuracy/latency/cost data. */
  shadowCompareEnabled: boolean;
  shadowModel: VlmModelId;
  periodicIntervalSec: PeriodicSyncIntervalSec;
  /** Skip periodic cloud calls when the board frame is static and already synced. */
  onlyWhenChangedOrUncertain: boolean;
  /** Run local checkerboard-seam corner refinement after VLM corner detection. */
  autoRefineCorners: boolean;
}

export const DEFAULT_AI_VISION_SETTINGS: AiVisionSettings = {
  model: DEFAULT_VLM_MODEL,
  autoEscalateOnUncertain: true,
  shadowCompareEnabled: false,
  shadowModel: DEFAULT_SHADOW_VLM_MODEL,
  periodicIntervalSec: 0,
  onlyWhenChangedOrUncertain: true,
  autoRefineCorners: true,
};

export interface VlmUsageMetrics {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  costUsd: number | null;
}

export interface VlmShadowResult {
  ok: boolean;
  model: string;
  latencyMs: number;
  boardVisible: boolean;
  handPresent: boolean;
  orientation: BoardOrientation | null;
  corners: BoardCorners | null;
  fenPlacement: string | null;
  matchesExpected?: boolean | null;
  discrepancies?: VlmDiscrepancy[];
  suggestedHint?: string | null;
  verdict?: VlmDisambiguationVerdict | null;
  detectedUci?: string | null;
  confidence: number;
  issues?: string[];
  usage: VlmUsageMetrics | null;
  timedOut?: boolean;
  error?: string;
}

export interface VlmShadowComparison {
  shadowModel: string;
  latencyDeltaMs: number;
  orientationMatch: boolean | null;
  meanCornerDelta: number | null;
  fenExactMatch: boolean | null;
  fenDiffSquares: number | null;
  verdictMatch?: boolean | null;
  uciMatch?: boolean | null;
  matchesExpectedMatch?: boolean | null;
  handPresentMatch?: boolean | null;
  boardVisibleMatch?: boolean | null;
  exactOutcomeMatch?: boolean | null;
  primaryCostUsd: number | null;
  shadowCostUsd: number | null;
}

export interface ShadowComparisonLogEntry {
  timestamp: number;
  mode: VlmMode;
  primaryModel: string;
  shadowModel: string;
  primaryLatencyMs: number;
  shadowLatencyMs: number;
  latencyDeltaMs: number;
  primaryConfidence: number;
  shadowConfidence: number;
  shadowOk: boolean;
  orientationMatch: boolean | null;
  meanCornerDelta: number | null;
  fenExactMatch: boolean | null;
  fenDiffSquares: number | null;
  primaryVerdict?: VlmDisambiguationVerdict | null;
  shadowVerdict?: VlmDisambiguationVerdict | null;
  primaryUci?: string | null;
  shadowUci?: string | null;
  verdictMatch?: boolean | null;
  uciMatch?: boolean | null;
  exactOutcomeMatch?: boolean | null;
  primaryCostUsd: number | null;
  shadowCostUsd: number | null;
  primaryTokens: number | null;
  shadowTokens: number | null;
  shadowError?: string;
}

export interface ShadowComparisonSummary {
  totalRuns: number;
  shadowSuccessCount: number;
  avgPrimaryLatencyMs: number;
  avgShadowLatencyMs: number;
  orientationComparisons: number;
  orientationAgreementRate: number | null;
  cornerComparisons: number;
  avgMeanCornerDelta: number | null;
  fenComparisons: number;
  fenExactMatchRate: number | null;
  avgFenDiffSquares: number | null;
  verdictComparisons: number;
  verdictAgreementRate: number | null;
  exactOutcomeComparisons: number;
  exactOutcomeAgreementRate: number | null;
  totalPrimaryCostUsd: number;
  totalShadowCostUsd: number;
}

export interface VlmProxyHealth {
  checked: boolean;
  available: boolean;
  configured: boolean;
  defaultModel?: string;
  defaultShadowModel?: string;
  activeShadowModel?: string | null;
  allowedModels?: string[];
  error?: string;
}

export interface VlmDiscrepancy {
  square: string;
  expected: string;
  observed: string;
}

export interface VlmVisionResponse {
  ok: true;
  mode: VlmMode;
  model: string;
  boardVisible: boolean;
  handPresent: boolean;
  orientation: BoardOrientation;
  corners: BoardCorners | null;
  fenPlacement: string | null;
  matchesExpected: boolean | null;
  discrepancies: VlmDiscrepancy[];
  suggestedHint: string | null;
  verdict?: VlmDisambiguationVerdict | null;
  detectedUci?: string | null;
  confidence: number;
  issues: string[];
  latencyMs: number;
  usage?: VlmUsageMetrics | null;
  fallbackUsed?: boolean;
  fallbackFromModel?: string | null;
  shadow?: VlmShadowResult | null;
  shadowComparison?: VlmShadowComparison | null;
}

export interface VlmLocalSignals {
  motionScore?: number;
  maxDiff?: number;
  secondMaxDiff?: number;
  changedCount?: number;
  topDiffs?: string;
  neuralDisagreeCount?: number;
  maxNeuralDisagree?: number;
  topNeuralDisagree?: string;
  /** What the piece model saw on its most doubtful squares, e.g. `b1:Empty:0.93,c3:wN:0.89`. */
  topNeuralSaw?: string;
  /** Doubts in this frame that were already present when the position was last confirmed. */
  knownDoubtCount?: number;
  /** Which mid-game rule asked for this call, e.g. `pixel_change`, `hand_seen`, `legal_move`. */
  triggerRule?: string;
  /** The move that rule thought it saw (UCI), when it names one. */
  triggerMove?: string;
  rimMaxFrac?: number;
  rimQuarterFrac?: number;
  rimTopFrac?: number;
  rimBottomFrac?: number;
  rimLeftFrac?: number;
  rimRightFrac?: number;
  dLuma?: number;
  uncertainMs?: number;
  msSinceLastHand?: number;
  haloDeferMs?: number;
  wouldShadowVeto?: boolean;
  sawHandSinceRef?: boolean;
}

/** A camera picture: the small frame the phone's vision uses, or its full-size twin on a canvas. */
export type VlmPhoto = ImageData | HTMLCanvasElement;

export interface VlmVisionRequestPayload {
  mode: VlmMode;
  imageBase64: string;
  /** The same view as `imageBase64`, larger and with nothing drawn on it. */
  cleanImageBase64?: string;
  /** Where `imageBase64` has coordinates: around the board only, or also in every square. */
  labelStyle?: 'edge' | 'every_square';
  model?: VlmModelId;
  shadowModel?: VlmModelId;
  expectedFen?: string;
  expectedOrientation?: BoardOrientation;
  hintCorners?: BoardCorners | null;
  legalMoves?: string[];
  pendingOpponentMove?: string;
  changedSquaresHint?: string[];
  hasBeforeAfterSplit?: boolean;
  hasGridOverlay?: boolean;
  hasExpectedDiagram?: boolean;
  perspectiveLeanAxis?: PerspectiveLeanAxis;
  diagramLayout?: DiagramLayoutKey;
  triggerReason?: string;
  /** Game id for server-side log correlation. Defaults to the current log context. */
  gameId?: string | null;
  /** Compact local CV diagnostics logged on server + debug captures (never sent to LLM). */
  localSignals?: VlmLocalSignals;
}

export interface CornerRefinementOptions {
  /** Max normalized coordinate shift per corner from VLM initial guess. Default: 0.035. */
  maxShift?: number;
  /** Regularization weight gently pulling toward VLM guess. Default: 0.08. */
  priorWeight?: number;
}

export interface CornerRefinementResult {
  corners: BoardCorners;
  improved: boolean;
  initialScore: number;
  finalScore: number;
  meanShift: number;
}

export type VlmSyncMatchKind =
  | 'no_fen'
  | 'matched_current'
  | 'matched_opponent_move'
  | 'matched_opponent_and_player_move'
  | 'matched_legal_move'
  | 'mismatch';

export interface VlmSyncComparison {
  kind: VlmSyncMatchKind;
  discrepancies: VlmDiscrepancy[];
  matchedLegalMove: MoveDetail | null;
  hint: string;
  conservationViolation?: string | null;
}

export const DEFAULT_VISION_PROXY_URL = '/api/vision';

const VALID_PIECE_CHARS = new Set(['p', 'n', 'b', 'r', 'q', 'k', 'P', 'N', 'B', 'R', 'Q', 'K']);

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function isValidFenPlacement(placement: string): boolean {
  const ranks = placement.trim().split('/');
  if (ranks.length !== 8) return false;
  for (const rank of ranks) {
    let count = 0;
    for (const ch of rank) {
      if (ch >= '1' && ch <= '8') count += Number(ch);
      else if (VALID_PIECE_CHARS.has(ch)) count += 1;
      else return false;
    }
    if (count !== 8) return false;
  }
  return true;
}

function photoToCanvas(photo: VlmPhoto): HTMLCanvasElement {
  if (!('data' in photo)) return photo;
  const canvas = document.createElement('canvas');
  canvas.width = photo.width;
  canvas.height = photo.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Could not obtain 2D canvas context for VLM image encoding.');
  }
  ctx.putImageData(photo, 0, 0);
  return canvas;
}

/** Edge labels grow with the picture when they are the only coordinates on it. */
function edgeLabelFontPx(panelW: number, panelH: number, showSquareLabels: boolean): number {
  if (showSquareLabels) return 11;
  return Math.max(11, Math.min(18, Math.round(Math.max(panelW, panelH) / 45)));
}

/**
 * Resize a frame to at most `maxDim` pixels on its longest side
 * and encode as a compact JPEG data URL for fast, low-token VLM transmission.
 */
export function encodeFrameForVlm(
  imageData: VlmPhoto,
  maxDim = 768,
  quality = 0.82
): string {
  if (typeof document === 'undefined') {
    throw new Error('Canvas encoding requires a browser environment.');
  }

  const srcCanvas = photoToCanvas(imageData);

  const longest = Math.max(imageData.width, imageData.height);
  const scale = longest > maxDim ? maxDim / longest : 1;
  const dstW = Math.max(1, Math.round(imageData.width * scale));
  const dstH = Math.max(1, Math.round(imageData.height * scale));

  if (scale >= 0.999) {
    return srcCanvas.toDataURL('image/jpeg', quality);
  }

  const dstCanvas = document.createElement('canvas');
  dstCanvas.width = dstW;
  dstCanvas.height = dstH;
  const dstCtx = dstCanvas.getContext('2d');
  if (!dstCtx) {
    return srcCanvas.toDataURL('image/jpeg', quality);
  }
  dstCtx.imageSmoothingEnabled = true;
  dstCtx.imageSmoothingQuality = 'high';
  dstCtx.drawImage(srcCanvas, 0, 0, dstW, dstH);
  return dstCanvas.toDataURL('image/jpeg', quality);
}

export interface NormalizedCropRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/**
 * Compute a tight bounding crop around calibrated board corners with padding for tall piece tops,
 * removing irrelevant table/room background before sending to the VLM.
 */
export function computeBoardCropRect(
  corners: BoardCorners | null | undefined,
  padFraction = 0.16
): NormalizedCropRect {
  if (!corners || !isConvexQuad(corners, 0.01)) {
    return { x0: 0, y0: 0, x1: 1, y1: 1 };
  }
  const xs = corners.map((p) => p[0]);
  const ys = corners.map((p) => p[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const w = Math.max(0.08, maxX - minX);
  const h = Math.max(0.08, maxY - minY);
  const padX = Math.max(0.05, w * padFraction);
  const padY = Math.max(0.05, h * padFraction);

  return {
    x0: clamp01(minX - padX),
    y0: clamp01(minY - padY),
    x1: clamp01(maxX + padX),
    y1: clamp01(maxY + padY),
  };
}

/**
 * Render a tightly cropped `BEFORE | AFTER` JPEG composite around the chessboard, auto-rotated
 * upright for side-mounted portrait cameras, with subtle calibrated 8x8 grid lines and a-h / 1-8
 * coordinate labels overlaid on each panel so the VLM can read the exact square under a piece's
 * base without miscounting angled ranks.
 */
export function encodeBoardComparisonForVlm(
  beforeFrame: VlmPhoto | null,
  afterFrame: VlmPhoto,
  corners: BoardCorners | null | undefined,
  options?: {
    maxPanelDim?: number;
    quality?: number;
    padFraction?: number;
    showSquareLabels?: boolean;
    /** False leaves the photo clean: no grid, no coordinates, no BEFORE/AFTER captions. */
    overlay?: boolean;
  }
): { dataUrl: string; hasBeforeAfterSplit: boolean } {
  if (typeof document === 'undefined') {
    throw new Error('Canvas encoding requires a browser environment.');
  }

  const maxPanelDim = options?.maxPanelDim ?? 720;
  const quality = options?.quality ?? 0.87;
  const crop = computeBoardCropRect(corners, options?.padFraction ?? 0.16);

  const sx = Math.floor(crop.x0 * afterFrame.width);
  const sy = Math.floor(crop.y0 * afterFrame.height);
  const sw = Math.max(16, Math.ceil((crop.x1 - crop.x0) * afterFrame.width));
  const sh = Math.max(16, Math.ceil((crop.y1 - crop.y0) * afterFrame.height));

  const scale = Math.min(1, maxPanelDim / Math.max(sw, sh));
  const rawW = Math.max(32, Math.round(sw * scale));
  const rawH = Math.max(32, Math.round(sh * scale));

  const rotDeg = computeUprightPanelRotationDeg(corners, afterFrame.width, afterFrame.height);
  const swapAxes = rotDeg === 90 || rotDeg === 270;
  const panelW = swapAxes ? rawH : rawW;
  const panelH = swapAxes ? rawW : rawH;

  // Map a point from unrotated scaled crop space (u in 0..rawW, v in 0..rawH) into rotated panel space
  const mapPointToPanel = (u: number, v: number, offsetX: number, offsetY: number): Point2D => {
    if (rotDeg === 90) return [offsetX + (rawH - v), offsetY + u];
    if (rotDeg === 180) return [offsetX + (rawW - u), offsetY + (rawH - v)];
    if (rotDeg === 270) return [offsetX + v, offsetY + (rawW - u)];
    return [offsetX + u, offsetY + v];
  };

  const drawRotatedCrop = (
    ctx: CanvasRenderingContext2D,
    srcCanvas: HTMLCanvasElement,
    offsetX: number,
    offsetY: number
  ) => {
    ctx.save();
    if (rotDeg === 90) {
      ctx.translate(offsetX + rawH, offsetY);
      ctx.rotate(Math.PI / 2);
    } else if (rotDeg === 180) {
      ctx.translate(offsetX + rawW, offsetY + rawH);
      ctx.rotate(Math.PI);
    } else if (rotDeg === 270) {
      ctx.translate(offsetX, offsetY + rawW);
      ctx.rotate(-Math.PI / 2);
    } else {
      ctx.translate(offsetX, offsetY);
    }
    ctx.drawImage(srcCanvas, sx, sy, sw, sh, 0, 0, rawW, rawH);
    ctx.restore();
  };

  // Map full-frame normalized corners into a single (upright) panel's pixel space
  const drawSubtleGrid = (
    ctx: CanvasRenderingContext2D,
    panelOffsetX: number,
    panelOffsetY: number
  ) => {
    if (options?.overlay === false) return;
    if (!corners || !isConvexQuad(corners, 0.01)) return;
    const srcBoard: [Point2D, Point2D, Point2D, Point2D] = [
      [0, 0],
      [8, 0],
      [8, 8],
      [0, 8],
    ];
    const dstPanel: [Point2D, Point2D, Point2D, Point2D] = corners.map(([nx, ny]) => {
      const u = ((nx * afterFrame.width - sx) / sw) * rawW;
      const v = ((ny * afterFrame.height - sy) / sh) * rawH;
      return mapPointToPanel(u, v, panelOffsetX, panelOffsetY);
    }) as [Point2D, Point2D, Point2D, Point2D];

    let H;
    try {
      H = computeHomography(srcBoard, dstPanel);
    } catch {
      return;
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(panelOffsetX, panelOffsetY, panelW, panelH);
    ctx.clip();
    // Subtle translucent grid lines so pieces remain completely unobstructed
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
    ctx.lineWidth = 1.25;
    for (let i = 0; i <= 8; i++) {
      const top = applyHomography(H, [i, 0]);
      const bot = applyHomography(H, [i, 8]);
      ctx.beginPath();
      ctx.moveTo(top[0], top[1]);
      ctx.lineTo(bot[0], bot[1]);
      ctx.stroke();

      const left = applyHomography(H, [0, i]);
      const right = applyHomography(H, [8, i]);
      ctx.beginPath();
      ctx.moveTo(left[0], left[1]);
      ctx.lineTo(right[0], right[1]);
      ctx.stroke();
    }

    // Crisp rank (1-8) and file (a-h) badges right outside the grid perimeter
    const files = 'abcdefgh';
    const badgePx = edgeLabelFontPx(panelW, panelH, options?.showSquareLabels ?? false);
    const badgeHalf = badgePx / 2 + 1.5;
    ctx.font = `700 ${badgePx}px Inter, system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const badge = (txt: string, rawX: number, rawY: number) => {
      // A board that nearly fills the photo would otherwise push its edge labels out of the picture.
      const x = Math.max(panelOffsetX + badgeHalf, Math.min(panelOffsetX + panelW - badgeHalf, rawX));
      const y = Math.max(panelOffsetY + badgeHalf, Math.min(panelOffsetY + panelH - badgeHalf, rawY));
      ctx.fillStyle = 'rgba(2, 6, 23, 0.84)';
      ctx.fillRect(x - badgeHalf, y - badgeHalf, badgeHalf * 2, badgeHalf * 2);
      ctx.fillStyle = '#38bdf8';
      ctx.fillText(txt, x, y + 0.5);
    };

    for (let f = 0; f < 8; f++) {
      const pBot = applyHomography(H, [f + 0.5, 8.35]);
      badge(files[f], pBot[0], pBot[1]);
      const pTop = applyHomography(H, [f + 0.5, -0.35]);
      badge(files[f], pTop[0], pTop[1]);
    }
    for (let r = 0; r < 8; r++) {
      const rankLabel = String(8 - r);
      const pLeft = applyHomography(H, [-0.35, r + 0.5]);
      badge(rankLabel, pLeft[0], pLeft[1]);
      const pRight = applyHomography(H, [8.35, r + 0.5]);
      badge(rankLabel, pRight[0], pRight[1]);
    }

    if (options?.showSquareLabels) {
      ctx.font = '700 9px Inter, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (let r = 0; r < 8; r++) {
        const rankLabel = String(8 - r);
        for (let f = 0; f < 8; f++) {
          const sq = `${files[f]}${rankLabel}`;
          const pt = applyHomography(H, [f + 0.22, r + 0.22]);
          ctx.fillStyle = 'rgba(2, 6, 23, 0.72)';
          ctx.fillRect(pt[0] - 8, pt[1] - 5.5, 16, 11);
          ctx.fillStyle = 'rgba(125, 211, 252, 0.94)';
          ctx.fillText(sq, pt[0], pt[1] + 0.5);
        }
      }
    }
    ctx.restore();
  };

  const drawLabel = (ctx: CanvasRenderingContext2D, text: string, x: number, y: number) => {
    ctx.save();
    ctx.font = '700 13px Inter, system-ui, sans-serif';
    const textW = ctx.measureText(text).width;
    ctx.fillStyle = 'rgba(2, 6, 23, 0.85)';
    ctx.fillRect(x, y, textW + 12, 20);
    ctx.fillStyle = '#38bdf8';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, x + 6, y + 10.5);
    ctx.restore();
  };

  const afterCanvas = photoToCanvas(afterFrame);
  const canSplit =
    Boolean(beforeFrame) &&
    beforeFrame!.width === afterFrame.width &&
    beforeFrame!.height === afterFrame.height;

  if (!canSplit || !beforeFrame) {
    const out = document.createElement('canvas');
    out.width = panelW;
    out.height = panelH;
    const ctx = out.getContext('2d');
    if (!ctx) {
      return { dataUrl: encodeFrameForVlm(afterFrame, maxPanelDim, quality), hasBeforeAfterSplit: false };
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    drawRotatedCrop(ctx, afterCanvas, 0, 0);
    drawSubtleGrid(ctx, 0, 0);
    return { dataUrl: out.toDataURL('image/jpeg', quality), hasBeforeAfterSplit: false };
  }

  const beforeCanvas = photoToCanvas(beforeFrame);
  const dividerPx = 4;
  // Stack BEFORE on top / AFTER on bottom when upright panels are wide landscape so the final
  // composite stays near-square and maximizes resolution on far-side ranks/files.
  const stackVertically = panelW > panelH * 1.15;
  const out = document.createElement('canvas');
  out.width = stackVertically ? panelW : panelW * 2 + dividerPx;
  out.height = stackVertically ? panelH * 2 + dividerPx : panelH;
  const ctx = out.getContext('2d');
  if (!ctx) {
    return { dataUrl: encodeFrameForVlm(afterFrame, maxPanelDim, quality), hasBeforeAfterSplit: false };
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  const afterOffsetX = stackVertically ? 0 : panelW + dividerPx;
  const afterOffsetY = stackVertically ? panelH + dividerPx : 0;

  drawRotatedCrop(ctx, beforeCanvas, 0, 0);
  drawSubtleGrid(ctx, 0, 0);
  ctx.fillStyle = '#38bdf8';
  if (stackVertically) {
    ctx.fillRect(0, panelH, panelW, dividerPx);
  } else {
    ctx.fillRect(panelW, 0, dividerPx, panelH);
  }
  drawRotatedCrop(ctx, afterCanvas, afterOffsetX, afterOffsetY);
  drawSubtleGrid(ctx, afterOffsetX, afterOffsetY);

  if (options?.overlay !== false) {
    drawLabel(ctx, 'BEFORE', 6, 6);
    drawLabel(ctx, 'AFTER', afterOffsetX + 6, afterOffsetY + 6);
  }

  return { dataUrl: out.toDataURL('image/jpeg', quality), hasBeforeAfterSplit: true };
}

/**
 * Compute the 3D piece lean axis in the upright-rotated panel directly from
 * perspective foreshortening of the 4 canonical corners [a8, h8, h1, a1].
 */
export function computePerspectiveLeanAxis(
  corners: BoardCorners | null | undefined,
  frameWidth: number,
  frameHeight: number
): PerspectiveLeanAxis | undefined {
  if (!corners || !isConvexQuad(corners, 0.01) || frameWidth <= 0 || frameHeight <= 0) {
    return undefined;
  }
  const a8: Point2D = [corners[0][0] * frameWidth, corners[0][1] * frameHeight];
  const h8: Point2D = [corners[1][0] * frameWidth, corners[1][1] * frameHeight];
  const h1: Point2D = [corners[2][0] * frameWidth, corners[2][1] * frameHeight];
  const a1: Point2D = [corners[3][0] * frameWidth, corners[3][1] * frameHeight];

  const len8 = Math.hypot(h8[0] - a8[0], h8[1] - a8[1]);
  const len1 = Math.hypot(a1[0] - h1[0], a1[1] - h1[1]);
  const lenH = Math.hypot(h1[0] - h8[0], h1[1] - h8[1]);
  const lenA = Math.hypot(a8[0] - a1[0], a8[1] - a1[1]);

  const ratioA = Math.max(len8, len1) / Math.max(1, Math.min(len8, len1));
  const ratioB = Math.max(lenH, lenA) / Math.max(1, Math.min(lenH, lenA));
  if (Math.max(ratioA, ratioB) < 1.12) {
    return 'overhead';
  }
  if (ratioA >= ratioB) {
    return len1 >= len8 ? '1_to_8' : '8_to_1';
  }
  return lenH >= lenA ? 'h_to_a' : 'a_to_h';
}

export interface DiagramGridLayout {
  layoutKey: DiagramLayoutKey;
  rowLabels: readonly string[];
  colLabels: readonly string[];
  squareAt: (row: number, col: number) => string;
  isDarkSquare: (row: number, col: number) => boolean;
}

/**
 * Determine the exact screen-space 2D grid orientation matching the upright-rotated
 * camera crop so an EXPECTED 2D diagram lines up square-for-square with the live photo.
 */
export function computeDiagramGridLayout(
  corners: BoardCorners | null | undefined,
  frameWidth: number,
  frameHeight: number
): DiagramGridLayout {
  const makeLayout = (layoutKey: DiagramLayoutKey): DiagramGridLayout => {
    const filesAsc = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
    const filesDesc = ['h', 'g', 'f', 'e', 'd', 'c', 'b', 'a'];
    const ranksAsc = ['1', '2', '3', '4', '5', '6', '7', '8'];
    const ranksDesc = ['8', '7', '6', '5', '4', '3', '2', '1'];

    let rowLabels: readonly string[];
    let colLabels: readonly string[];
    let filesOnRows: boolean;

    switch (layoutKey) {
      case 'files_a_to_h_ranks_1_to_8':
        rowLabels = filesAsc;
        colLabels = ranksAsc;
        filesOnRows = true;
        break;
      case 'files_h_to_a_ranks_8_to_1':
        rowLabels = filesDesc;
        colLabels = ranksDesc;
        filesOnRows = true;
        break;
      case 'ranks_1_to_8_files_h_to_a':
        rowLabels = ranksAsc;
        colLabels = filesDesc;
        filesOnRows = false;
        break;
      case 'ranks_8_to_1_files_a_to_h':
      default:
        rowLabels = ranksDesc;
        colLabels = filesAsc;
        filesOnRows = false;
        break;
    }

    const squareAt = (row: number, col: number): string =>
      filesOnRows ? `${rowLabels[row]}${colLabels[col]}` : `${colLabels[col]}${rowLabels[row]}`;

    const isDarkSquare = (row: number, col: number): boolean => {
      const sq = squareAt(row, col);
      const fileIdx = sq.charCodeAt(0) - 97;
      const rankNum = Number(sq[1]);
      return ((fileIdx + (rankNum - 1)) & 1) === 0;
    };

    return { layoutKey, rowLabels, colLabels, squareAt, isDarkSquare };
  };

  if (!corners || !isConvexQuad(corners, 0.01) || frameWidth <= 0 || frameHeight <= 0) {
    return makeLayout('ranks_8_to_1_files_a_to_h');
  }

  const rotDeg = computeUprightPanelRotationDeg(corners, frameWidth, frameHeight);
  const swapAxes = rotDeg === 90 || rotDeg === 270;
  const rotW = swapAxes ? frameHeight : frameWidth;
  const rotH = swapAxes ? frameWidth : frameHeight;
  const rc =
    rotDeg === 0
      ? corners
      : (corners.map((pt) => rotateNormalizedPoint(pt, rotDeg)) as BoardCorners);

  const [ra8, rh8, rh1, ra1] = rc;
  const aMidX = 0.5 * (ra8[0] + ra1[0]) * rotW;
  const aMidY = 0.5 * (ra8[1] + ra1[1]) * rotH;
  const hMidX = 0.5 * (rh8[0] + rh1[0]) * rotW;
  const hMidY = 0.5 * (rh8[1] + rh1[1]) * rotH;
  const vFileX = hMidX - aMidX;
  const vFileY = hMidY - aMidY;

  if (Math.abs(vFileY) > Math.abs(vFileX)) {
    return makeLayout(
      vFileY >= 0 ? 'files_a_to_h_ranks_1_to_8' : 'files_h_to_a_ranks_8_to_1'
    );
  }
  return makeLayout(
    vFileX >= 0 ? 'ranks_8_to_1_files_a_to_h' : 'ranks_1_to_8_files_h_to_a'
  );
}

function parseFenBoardMap(fen: string): Map<string, string> {
  const placement = fen.trim().split(/\s+/)[0] ?? '';
  const files = 'abcdefgh';
  const map = new Map<string, string>();
  const ranks = placement.split('/');
  if (ranks.length !== 8) return map;
  for (let r = 0; r < 8; r++) {
    const rankNum = 8 - r;
    let f = 0;
    for (const ch of ranks[r]) {
      if (ch >= '1' && ch <= '8') {
        f += Number(ch);
      } else if (f < 8) {
        map.set(`${files[f]}${rankNum}`, ch);
        f += 1;
      }
    }
  }
  return map;
}

/**
 * Render an orientation-matched 2D EXPECTED POSITION diagram paired with the cropped,
 * upright, cyan-gridded LIVE CAMERA frame so resync becomes direct visual comparison.
 */
export function encodeBoardExpectedVsLiveForVlm(
  expectedFen: string,
  liveFrame: VlmPhoto,
  corners: BoardCorners | null | undefined,
  options?: {
    maxPanelDim?: number;
    quality?: number;
    padFraction?: number;
    showSquareLabels?: boolean;
  }
): {
  dataUrl: string;
  hasExpectedDiagram: boolean;
  diagramLayout: DiagramLayoutKey;
  perspectiveLeanAxis?: PerspectiveLeanAxis;
} {
  if (typeof document === 'undefined') {
    throw new Error('Canvas encoding requires a browser environment.');
  }

  const maxPanelDim = options?.maxPanelDim ?? 720;
  const quality = options?.quality ?? 0.87;
  const placement = expectedFen.trim().split(/\s+/)[0] ?? '';
  const layout = computeDiagramGridLayout(corners, liveFrame.width, liveFrame.height);
  const perspectiveLeanAxis = computePerspectiveLeanAxis(
    corners,
    liveFrame.width,
    liveFrame.height
  );

  if (!isValidFenPlacement(placement)) {
    return {
      dataUrl: encodeFrameForVlm(liveFrame, maxPanelDim, quality),
      hasExpectedDiagram: false,
      diagramLayout: layout.layoutKey,
      perspectiveLeanAxis,
    };
  }

  const crop = computeBoardCropRect(corners, options?.padFraction ?? 0.16);
  const sx = Math.max(0, Math.min(liveFrame.width - 1, Math.floor(crop.x0 * liveFrame.width)));
  const sy = Math.max(0, Math.min(liveFrame.height - 1, Math.floor(crop.y0 * liveFrame.height)));
  const sw = Math.max(1, Math.min(liveFrame.width - sx, Math.ceil((crop.x1 - crop.x0) * liveFrame.width)));
  const sh = Math.max(1, Math.min(liveFrame.height - sy, Math.ceil((crop.y1 - crop.y0) * liveFrame.height)));

  const scale = Math.min(1, maxPanelDim / Math.max(sw, sh));
  const rawW = Math.max(32, Math.round(sw * scale));
  const rawH = Math.max(32, Math.round(sh * scale));

  const rotDeg = computeUprightPanelRotationDeg(corners, liveFrame.width, liveFrame.height);
  const swapAxes = rotDeg === 90 || rotDeg === 270;
  const liveW = swapAxes ? rawH : rawW;
  const liveH = swapAxes ? rawW : rawH;
  const expW = Math.max(240, liveW);
  const expH = Math.max(256, liveH);

  const stackVertically = liveW >= liveH * 0.9;
  const dividerPx = 4;
  const totalW = stackVertically ? Math.max(expW, liveW) : expW + dividerPx + liveW;
  const totalH = stackVertically ? expH + dividerPx + liveH : Math.max(expH, liveH);

  const out = document.createElement('canvas');
  out.width = totalW;
  out.height = totalH;
  const ctx = out.getContext('2d');
  if (!ctx) {
    return {
      dataUrl: encodeFrameForVlm(liveFrame, maxPanelDim, quality),
      hasExpectedDiagram: false,
      diagramLayout: layout.layoutKey,
      perspectiveLeanAxis,
    };
  }
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, totalW, totalH);

  // 1. Draw clean 2D EXPECTED POSITION diagram in top (or left) panel
  const marginTop = 26;
  const marginBottom = 18;
  const marginLeft = 28;
  const marginRight = 22;
  const boardW = Math.max(64, expW - marginLeft - marginRight);
  const boardH = Math.max(64, expH - marginTop - marginBottom);
  const cellW = boardW / 8;
  const cellH = boardH / 8;
  const pieceFontPx = Math.max(10, Math.round(Math.min(cellW, cellH) * 0.42));
  const pieceMap = parseFenBoardMap(expectedFen);

  ctx.save();
  ctx.fillStyle = '#1c222a';
  ctx.fillRect(0, 0, expW, expH);
  ctx.fillStyle = 'rgba(16, 48, 72, 0.95)';
  ctx.fillRect(6, 4, 232, 18);
  ctx.fillStyle = '#bae6fd';
  ctx.font = '700 11px Inter, system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.fillText('EXPECTED POSITION (AUDIT THIS)', 12, 13.5);

  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const x0 = marginLeft + col * cellW;
      const y0 = marginTop + row * cellH;
      const isDark = layout.isDarkSquare(row, col);
      ctx.fillStyle = isDark ? '#444c56' : '#e4e0d6';
      ctx.fillRect(x0, y0, cellW, cellH);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
      ctx.lineWidth = 1;
      ctx.strokeRect(x0, y0, cellW, cellH);

      const sq = layout.squareAt(row, col);
      ctx.fillStyle = isDark ? '#b9c3cd' : '#6e7378';
      ctx.font = '600 9px Inter, system-ui, sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(sq, x0 + 2.5, y0 + 2);

      const piece = pieceMap.get(sq);
      if (piece) {
        const isWhite = piece === piece.toUpperCase();
        const label = `${isWhite ? 'w' : 'b'}${piece.toUpperCase()}`;
        const cx = x0 + cellW * 0.5;
        const cy = y0 + cellH * 0.5 + 2;
        const rad = Math.min(cellW, cellH) * 0.36;
        ctx.beginPath();
        ctx.arc(cx, cy, rad, 0, Math.PI * 2);
        ctx.fillStyle = isWhite ? '#f2daaf' : '#3a2218';
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = isWhite ? '#3c2814' : '#ebdcc8';
        ctx.stroke();

        ctx.fillStyle = isWhite ? '#19120a' : '#faf5eb';
        ctx.font = `700 ${pieceFontPx}px Inter, system-ui, sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(label, cx, cy + 0.5);
      }
    }
  }

  ctx.fillStyle = '#dcebfa';
  ctx.font = '700 11px Inter, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (let row = 0; row < 8; row++) {
    const cy = marginTop + (row + 0.5) * cellH;
    ctx.fillText(layout.rowLabels[row], 13, cy);
    ctx.fillText(layout.rowLabels[row], expW - marginRight + 11, cy);
  }
  for (let col = 0; col < 8; col++) {
    const cx = marginLeft + (col + 0.5) * cellW;
    ctx.fillText(layout.colLabels[col], cx, expH - marginBottom + 9);
  }
  ctx.restore();

  // 2. Cyan divider
  ctx.fillStyle = '#38bdf8';
  if (stackVertically) {
    ctx.fillRect(0, expH, totalW, dividerPx);
  } else {
    ctx.fillRect(expW, 0, dividerPx, totalH);
  }

  // 3. Draw LIVE CAMERA upright cropped + gridded panel in bottom (or right) panel
  const liveOffsetX = stackVertically ? 0 : expW + dividerPx;
  const liveOffsetY = stackVertically ? expH + dividerPx : 0;

  const srcCanvas = photoToCanvas(liveFrame);

  const mapPointToPanel = (u: number, v: number): Point2D => {
    if (rotDeg === 90) return [liveOffsetX + (rawH - v), liveOffsetY + u];
    if (rotDeg === 180) return [liveOffsetX + (rawW - u), liveOffsetY + (rawH - v)];
    if (rotDeg === 270) return [liveOffsetX + v, liveOffsetY + (rawW - u)];
    return [liveOffsetX + u, liveOffsetY + v];
  };

  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  if (rotDeg === 90) {
    ctx.translate(liveOffsetX + rawH, liveOffsetY);
    ctx.rotate(Math.PI / 2);
  } else if (rotDeg === 180) {
    ctx.translate(liveOffsetX + rawW, liveOffsetY + rawH);
    ctx.rotate(Math.PI);
  } else if (rotDeg === 270) {
    ctx.translate(liveOffsetX, liveOffsetY + rawW);
    ctx.rotate(-Math.PI / 2);
  } else {
    ctx.translate(liveOffsetX, liveOffsetY);
  }
  ctx.drawImage(srcCanvas, sx, sy, sw, sh, 0, 0, rawW, rawH);
  ctx.restore();

  if (corners && isConvexQuad(corners, 0.01)) {
    const srcBoard: [Point2D, Point2D, Point2D, Point2D] = [
      [0, 0],
      [8, 0],
      [8, 8],
      [0, 8],
    ];
    const dstPanel: [Point2D, Point2D, Point2D, Point2D] = corners.map(([nx, ny]) => {
      const u = ((nx * liveFrame.width - sx) / sw) * rawW;
      const v = ((ny * liveFrame.height - sy) / sh) * rawH;
      return mapPointToPanel(u, v);
    }) as [Point2D, Point2D, Point2D, Point2D];

    try {
      const H = computeHomography(srcBoard, dstPanel);
      ctx.save();
      ctx.beginPath();
      ctx.rect(liveOffsetX, liveOffsetY, liveW, liveH);
      ctx.clip();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
      ctx.lineWidth = 1.25;
      for (let i = 0; i <= 8; i++) {
        const top = applyHomography(H, [i, 0]);
        const bot = applyHomography(H, [i, 8]);
        ctx.beginPath();
        ctx.moveTo(top[0], top[1]);
        ctx.lineTo(bot[0], bot[1]);
        ctx.stroke();

        const left = applyHomography(H, [0, i]);
        const right = applyHomography(H, [8, i]);
        ctx.beginPath();
        ctx.moveTo(left[0], left[1]);
        ctx.lineTo(right[0], right[1]);
        ctx.stroke();
      }

      const files = 'abcdefgh';
      const badgePx = edgeLabelFontPx(liveW, liveH, options?.showSquareLabels ?? true);
      const badgeHalf = badgePx / 2 + 1.5;
      ctx.font = `700 ${badgePx}px Inter, system-ui, sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const badge = (txt: string, rawX: number, rawY: number) => {
        // A board that nearly fills the photo would otherwise push its edge labels out of the picture.
        const x = Math.max(liveOffsetX + badgeHalf, Math.min(liveOffsetX + liveW - badgeHalf, rawX));
        const y = Math.max(liveOffsetY + badgeHalf, Math.min(liveOffsetY + liveH - badgeHalf, rawY));
        ctx.fillStyle = 'rgba(2, 6, 23, 0.84)';
        ctx.fillRect(x - badgeHalf, y - badgeHalf, badgeHalf * 2, badgeHalf * 2);
        ctx.fillStyle = '#38bdf8';
        ctx.fillText(txt, x, y + 0.5);
      };
      for (let f = 0; f < 8; f++) {
        const pBot = applyHomography(H, [f + 0.5, 8.35]);
        badge(files[f], pBot[0], pBot[1]);
        const pTop = applyHomography(H, [f + 0.5, -0.35]);
        badge(files[f], pTop[0], pTop[1]);
      }
      for (let r = 0; r < 8; r++) {
        const rankLabel = String(8 - r);
        const pLeft = applyHomography(H, [-0.35, r + 0.5]);
        badge(rankLabel, pLeft[0], pLeft[1]);
        const pRight = applyHomography(H, [8.35, r + 0.5]);
        badge(rankLabel, pRight[0], pRight[1]);
      }

      if (options?.showSquareLabels ?? true) {
        ctx.font = '700 9px Inter, system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        for (let r = 0; r < 8; r++) {
          const rankLabel = String(8 - r);
          for (let f = 0; f < 8; f++) {
            const sq = `${files[f]}${rankLabel}`;
            const pt = applyHomography(H, [f + 0.22, r + 0.22]);
            ctx.fillStyle = 'rgba(2, 6, 23, 0.72)';
            ctx.fillRect(pt[0] - 8, pt[1] - 5.5, 16, 11);
            ctx.fillStyle = 'rgba(125, 211, 252, 0.94)';
            ctx.fillText(sq, pt[0], pt[1] + 0.5);
          }
        }
      }
      ctx.restore();
    } catch {
      // Ignore degenerate homography
    }
  }

  ctx.save();
  ctx.fillStyle = 'rgba(2, 6, 23, 0.85)';
  ctx.fillRect(liveOffsetX + 6, liveOffsetY + 6, 108, 20);
  ctx.fillStyle = '#38bdf8';
  ctx.font = '700 13px Inter, system-ui, sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText('LIVE CAMERA', liveOffsetX + 12, liveOffsetY + 16.5);
  ctx.restore();

  return {
    dataUrl: out.toDataURL('image/jpeg', quality),
    hasExpectedDiagram: true,
    diagramLayout: layout.layoutKey,
    perspectiveLeanAxis,
  };
}

/**
 * Extract top visually changed square names (e.g. ['c6', 'c7']) from a 64-element diff map.
 */
export function extractTopChangedSquares(
  diffScores: readonly number[] | null | undefined,
  threshold = 0.25,
  limit = 6
): string[] {
  if (!diffScores || diffScores.length !== 64) return [];
  const items: Array<{ sq: string; v: number }> = [];
  for (let i = 0; i < 64; i++) {
    const v = diffScores[i] ?? 0;
    if (v >= threshold) {
      items.push({ sq: indexToSquare(i), v });
    }
  }
  items.sort((a, b) => b.v - a.v);
  return items.slice(0, limit).map((x) => x.sq);
}

/**
 * Determine whether a 64-square diff map represents a real physical piece change rather than
 * single-square glare, shadow jitter, or camera exposure flicker.
 * A real chess move changes at least 2 squares (from + to, or oblique bleed neighbor), unless
 * an extreme single-square occlusion exceeds 0.65.
 */
export function hasMeaningfulBoardChange(
  diffScores: readonly number[] | null | undefined
): boolean {
  if (!diffScores || diffScores.length !== 64) return false;
  let maxDiff = 0;
  let secondMaxDiff = 0;
  let moderateDiffCount = 0;
  for (let i = 0; i < 64; i++) {
    const v = diffScores[i] ?? 0;
    if (v >= maxDiff) {
      secondMaxDiff = maxDiff;
      maxDiff = v;
    } else if (v > secondMaxDiff) {
      secondMaxDiff = v;
    }
    if (v >= 0.22) moderateDiffCount++;
  }
  return (
    (maxDiff >= 0.32 && secondMaxDiff >= 0.16) ||
    (maxDiff >= 0.28 && moderateDiffCount >= 2) ||
    maxDiff >= 0.65
  );
}

/**
 * Extract high-signal changed square hints for VLM move disambiguation, keeping at most 4 strong
 * squares (>= 0.30) to avoid polluting the prompt with faint corner/rim jitter, while falling back
 * to a lower threshold (>= 0.24, max 3) for genuinely low-contrast moves.
 */
export function extractDisambiguationChangedSquares(
  diffScores: readonly number[] | null | undefined
): string[] {
  const strong = extractTopChangedSquares(diffScores, 0.3, 4);
  if (strong.length >= 2) return strong;
  return extractTopChangedSquares(diffScores, 0.24, 3);
}

export interface VlmMoveDiffVerification {
  supported: boolean;
  fromDiff: number;
  toDiff: number;
  toBleedDiff: number;
  reason: string;
}

const PIECE_HEIGHT_RANK: Readonly<Record<string, number>> = {
  p: 1,
  r: 2,
  n: 3,
  b: 3,
  q: 4,
  k: 5,
};

function classIdToPieceHeight(classId: number): number {
  const label = PIECE_CLASSES[classId];
  if (!label || label === 'Empty') return 0;
  return PIECE_HEIGHT_RANK[label[1]?.toLowerCase() ?? ''] ?? 0;
}

/**
 * Returns true when `square` holds a piece in `fen` that is directly behind a strictly taller
 * foreground piece along `perspectiveBleedDir` (1 step closer to the camera, i.e. `sq - bleedDir`).
 *
 * Example: with White near the camera (`bleedDir = [0, -1]`, leaning 1->8), a tall White Knight
 * on `c3` stands directly in front of a short Black Pawn on `c4` and physically occludes it.
 */
export function isSquareOccludedByTallerPiece(
  fen: string,
  square: string,
  perspectiveBleedDir?: readonly [number, number] | null
): boolean {
  if (!perspectiveBleedDir) return false;
  const [df, dr] = perspectiveBleedDir;
  if (df === 0 && dr === 0) return false;
  let classes: number[];
  let sqIdx: number;
  try {
    classes = fenToBoardClasses(fen);
    sqIdx = squareToIndex(square);
  } catch {
    return false;
  }
  const targetHeight = classIdToPieceHeight(classes[sqIdx] ?? 0);
  if (targetHeight <= 0) return false;

  const frontF = (sqIdx & 7) - df;
  const frontR = (sqIdx >> 3) - dr;
  if (frontF < 0 || frontF >= 8 || frontR < 0 || frontR >= 8) return false;
  const frontIdx = (frontR << 3) | frontF;
  const frontHeight = classIdToPieceHeight(classes[frontIdx] ?? 0);
  return frontHeight - targetHeight >= 2;
}

/**
 * Verify that a VLM-proposed legal move is physically supported by the local 64-square diff map:
 * both the vacated origin square AND the destination square (or its oblique 1-step 3D projection
 * neighbor, excluding the origin square itself) must show real visual change. Prevents VLM
 * hallucinations from single-square lighting/glare flicker while allowing low-contrast oblique slides
 * and destination squares physically occluded behind a substantially taller foreground piece.
 */
export function verifyVlmMoveAgainstLocalDiff(
  move: MoveDetail,
  diffScores: readonly number[] | null | undefined,
  perspectiveBleedDir?: readonly [number, number] | null,
  options?: {
    allowRecaptureOnSquare?: string | null;
    probs?: BoardObservation['probs'] | null;
    /** Optional companion move(s) already explained in the same frame (e.g. combo opponent+player move). */
    knownCompanionMoves?: readonly MoveDetail[];
  }
): VlmMoveDiffVerification {
  const fromIdx = squareToIndex(move.from);
  const toIdx = squareToIndex(move.to);
  const isDirectRecapture = Boolean(
    options?.allowRecaptureOnSquare && move.to === options.allowRecaptureOnSquare
  );
  const toOccludedByForeground = isSquareOccludedByTallerPiece(
    move.fenAfter,
    move.to,
    perspectiveBleedDir
  );
  const probs = options?.probs;
  const hasDiffMap = Boolean(diffScores && diffScores.length === 64);

  // Only grant the foreground-occlusion bypass when:
  // (a) a real 64-square diff map is available,
  // (b) no unexplained square outside the explained move(s)' footprint (including 1-step oblique
  //     bleed of tall companion moves like Bb5 -> b6) shows a strong physical diff (>= 0.35),
  // (c) if neural probs are present, origin is NOT still confidently occupied (pOrigFrom < 0.45)
  //     and no unexplained square strongly reads a wrong piece (blocking dark-on-dark wrong drops).
  let toOccludedBypassAllowed = false;
  if (toOccludedByForeground && hasDiffMap && diffScores) {
    const allowed = new Set<number>(move.changedSquares);
    allowed.add(fromIdx);
    allowed.add(toIdx);
    if (options?.knownCompanionMoves) {
      for (const comp of options.knownCompanionMoves) {
        const compFrom = squareToIndex(comp.from);
        const compTo = squareToIndex(comp.to);
        allowed.add(compFrom);
        allowed.add(compTo);
        for (const idx of comp.changedSquares) allowed.add(idx);
        const compTall = comp.piece !== 'p' || comp.promotion !== undefined;
        if (compTall && perspectiveBleedDir) {
          const [df, dr] = perspectiveBleedDir;
          if (df !== 0 || dr !== 0) {
            for (const sq of [compFrom, compTo]) {
              const bf = (sq % 8) + df;
              const br = Math.floor(sq / 8) + dr;
              if (bf >= 0 && bf < 8 && br >= 0 && br < 8) {
                allowed.add(br * 8 + bf);
              }
            }
          }
        }
      }
    }

    let blocked = false;
    for (let i = 0; i < 64; i++) {
      if (allowed.has(i)) continue;
      if ((diffScores[i] ?? 0) >= 0.35) {
        blocked = true;
        break;
      }
    }

    if (!blocked && probs && probs.length === 64) {
      const origClass = pieceToClassId(move.color, move.piece);
      const pOrigFrom = probs[fromIdx]?.[origClass] ?? 0;
      if (pOrigFrom >= 0.45) {
        blocked = true;
      } else {
        const expectedAfter = fenToBoardClasses(move.fenAfter);
        for (let i = 0; i < 64; i++) {
          if (allowed.has(i)) continue;
          const row = probs[i];
          if (!row) continue;
          const expCls = expectedAfter[i] ?? 0;
          const expProb = row[expCls] ?? 0;
          let topCls = 0;
          let topProb = -1;
          for (let c = 0; c < row.length; c++) {
            if ((row[c] ?? 0) > topProb) {
              topProb = row[c] ?? 0;
              topCls = c;
            }
          }
          if (
            topCls !== expCls &&
            topCls !== PieceClassIndex.Empty &&
            topProb >= 0.85 &&
            expProb < 0.1
          ) {
            blocked = true;
            break;
          }
        }
      }
    }

    toOccludedBypassAllowed = !blocked;
  }

  // Neural probability veto: when on-device MobileNetV4 probabilities are available, block
  // obvious VLM hallucinations where the destination is confidently EMPTY or the origin still
  // confidently holds the unmoved piece (e.g., phantom c4b3 when b3 is empty & bishop is on c4).
  if (probs && probs.length === 64) {
    const fromRow = probs[fromIdx];
    const toRow = probs[toIdx];
    const origClass = pieceToClassId(move.color, move.piece);
    const movedClass = pieceToClassId(move.color, move.promotion ?? move.piece);
    const fromDiffVal = hasDiffMap && diffScores ? (diffScores[fromIdx] ?? 0) : 1;
    const toDiffVal = hasDiffMap && diffScores ? (diffScores[toIdx] ?? 0) : 1;

    if (fromRow) {
      const pOrigFrom = fromRow[origClass] ?? 0;
      const pEmptyFrom = fromRow[PieceClassIndex.Empty] ?? 0;
      if (pOrigFrom >= 0.8 && pEmptyFrom < 0.15) {
        return {
          supported: false,
          fromDiff: fromDiffVal,
          toDiff: toDiffVal,
          toBleedDiff: 0,
          reason: 'origin_occupied_neural',
        };
      }
    }

    // If the destination square is physically hidden behind a substantially taller foreground piece
    // (e.g. pawn on c4 behind knight on c3), only skip the destination-empty neural veto when
    // the origin square strongly vacated AND no misplaced piece appeared elsewhere.
    const skipDestEmptyForOcclusion = toOccludedBypassAllowed && fromDiffVal >= 0.28;

    if (toRow && !skipDestEmptyForOcclusion) {
      const pEmptyTo = toRow[PieceClassIndex.Empty] ?? 0;
      const pMovedTo = toRow[movedClass] ?? 0;
      if (isDirectRecapture) {
        if (pEmptyTo >= 0.8) {
          return {
            supported: false,
            fromDiff: fromDiffVal,
            toDiff: toDiffVal,
            toBleedDiff: 0,
            reason: 'destination_empty_neural',
          };
        }
      } else if (pEmptyTo >= 0.78 && pMovedTo < 0.15) {
        return {
          supported: false,
          fromDiff: fromDiffVal,
          toDiff: toDiffVal,
          toBleedDiff: 0,
          reason: 'destination_empty_neural',
        };
      }
    }
  }

  if (!hasDiffMap || !diffScores) {
    return {
      supported: true,
      fromDiff: 1,
      toDiff: 1,
      toBleedDiff: 0,
      reason: 'no_diff_map',
    };
  }

  const fromDiff = diffScores[fromIdx] ?? 0;
  const toDiff = diffScores[toIdx] ?? 0;

  const sampleBleedNeighbor = (sqIdx: number, ...excludeIndices: number[]): number => {
    if (!perspectiveBleedDir) return 0;
    const [df, dr] = perspectiveBleedDir;
    if (df === 0 && dr === 0) return 0;
    const f = (sqIdx % 8) + df;
    const r = Math.floor(sqIdx / 8) + dr;
    if (f < 0 || f >= 8 || r < 0 || r >= 8) return 0;
    const nIdx = r * 8 + f;
    if (excludeIndices.includes(nIdx)) return 0;
    return diffScores[nIdx] ?? 0;
  };

  const fromBleedDiff = sampleBleedNeighbor(fromIdx, toIdx);
  const toBleedDiff = sampleBleedNeighbor(toIdx, fromIdx);

  const isTallPiece = move.piece !== 'p';
  const fromSupported =
    fromDiff >= 0.18 || (isTallPiece && fromDiff >= 0.12 && fromBleedDiff >= 0.28);
  const toSupported =
    isDirectRecapture ||
    (toOccludedBypassAllowed && fromDiff >= 0.28) ||
    (isTallPiece
      ? toDiff >= 0.18 || (toDiff >= 0.08 && toBleedDiff >= 0.28)
      : toDiff >= 0.15);
  const peakOk = Math.max(fromDiff, toDiff, isTallPiece ? toBleedDiff : 0) >= 0.28;

  if (!fromSupported) {
    return { supported: false, fromDiff, toDiff, toBleedDiff, reason: 'origin_unchanged' };
  }
  if (!toSupported) {
    return { supported: false, fromDiff, toDiff, toBleedDiff, reason: 'destination_unchanged' };
  }
  if (!peakOk) {
    return { supported: false, fromDiff, toDiff, toBleedDiff, reason: 'diff_too_weak' };
  }

  // For castling, confirm at least one rook square also changed so half-castling isn't accepted
  if (move.flags.includes('k') || move.flags.includes('q')) {
    let maxRookDiff = 0;
    for (const sqIdx of move.changedSquares) {
      if (sqIdx === fromIdx || sqIdx === toIdx) continue;
      const d = diffScores[sqIdx] ?? 0;
      if (d > maxRookDiff) maxRookDiff = d;
    }
    if (maxRookDiff < 0.16) {
      return { supported: false, fromDiff, toDiff, toBleedDiff, reason: 'castling_rook_unchanged' };
    }
  }

  // For en passant, confirm the captured pawn square (changedSquares[2]) also changed or has bleed support
  if (move.flags.includes('e')) {
    const capturedIdx = move.changedSquares[2];
    if (capturedIdx !== undefined) {
      const capturedDiff = diffScores[capturedIdx] ?? 0;
      const capturedBleedDiff = sampleBleedNeighbor(capturedIdx, fromIdx, toIdx);
      const capturedSupported =
        capturedDiff >= 0.16 || (capturedDiff >= 0.08 && capturedBleedDiff >= 0.28);
      if (!capturedSupported) {
        return {
          supported: false,
          fromDiff,
          toDiff,
          toBleedDiff,
          reason: 'en_passant_captured_unchanged',
        };
      }
    }
  }

  return { supported: true, fromDiff, toDiff, toBleedDiff, reason: 'supported' };
}

export interface OpponentVlmDisambiguationInput {
  verdict: 'matched_opponent_move' | 'matched_opponent_and_player_move';
  confidence: number;
  detectedUci: string | null | undefined;
  opponentMove: MoveDetail;
  diffScores: readonly number[] | null | undefined;
  perspectiveBleedDir?: readonly [number, number] | null;
  localMismatchHint?: string | null;
  probs?: BoardObservation['probs'] | null;
}

export interface OpponentVlmDisambiguationDecision {
  action:
    | 'confirm_opponent'
    | 'confirm_opponent_and_pending_send'
    | 'needs_resync'
    | 'reject_mismatch'
    | 'reject_unchanged';
  replyMove: MoveDetail | null;
  mismatchHint: string | null;
  reason: string;
}

/**
 * Detect whether the local 64-square diff map contains a localized physical change OUTSIDE
 * the explained move(s)' own footprint (their changed squares and oblique 3D bleed neighbors,
 * up to 2 steps for tall pieces on low-angle views), excluding uniform global lighting drift.
 *
 * Used to:
 * 1. Prevent a VLM `matched_opponent_move` verdict from silently overwriting the clean
 *    BEFORE reference frame when a second piece (e.g. a fast combo reply) ALSO moved.
 * 2. Prevent a VLM `matched_opponent_and_player_move` verdict from committing a hallucinated
 *    combo move when `BEFORE` itself is poisoned and leaves strong unexplained squares elsewhere.
 */
export function hasUnexplainedExtraBoardChange(
  explainedMoves: MoveDetail | readonly MoveDetail[],
  diffScores: readonly number[] | null | undefined,
  perspectiveBleedDir?: readonly [number, number] | null,
  options?: {
    probs?: BoardObservation['probs'] | null;
    referenceFenAfter?: string | null;
    vlmConfidence?: number;
  }
): boolean {
  if (!diffScores || diffScores.length !== 64) return false;

  // Ignore uniform global lighting/exposure drift across the whole board
  let mildChanged = 0;
  let peakDiff = 0;
  for (let i = 0; i < 64; i++) {
    const v = diffScores[i] ?? 0;
    if (v > peakDiff) peakDiff = v;
    if (v >= 0.25) mildChanged++;
  }
  if (mildChanged >= 12 && peakDiff < 0.55) {
    return false;
  }

  const moves = Array.isArray(explainedMoves) ? explainedMoves : [explainedMoves];
  const explained = new Set<number>();
  const addBleed = (sqIdx: number, steps: number) => {
    if (!perspectiveBleedDir) return;
    const [df, dr] = perspectiveBleedDir;
    if (df === 0 && dr === 0) return;
    for (let s = 1; s <= steps; s++) {
      const f = (sqIdx % 8) + df * s;
      const r = Math.floor(sqIdx / 8) + dr * s;
      if (f >= 0 && f < 8 && r >= 0 && r < 8) {
        explained.add(r * 8 + f);
      }
    }
  };

  for (const move of moves) {
    const fromIdx = squareToIndex(move.from);
    const toIdx = squareToIndex(move.to);
    const moveSquares = new Set<number>(move.changedSquares);
    moveSquares.add(fromIdx);
    moveSquares.add(toIdx);
    const isCastle = move.flags.includes('k') || move.flags.includes('q');
    const isTall =
      move.piece !== 'p' ||
      move.promotion !== undefined ||
      (move.captured !== undefined && move.captured !== 'p');
    for (const sqIdx of moveSquares) {
      explained.add(sqIdx);
      const needsTwoStepBleed = isCastle || (isTall && (sqIdx === fromIdx || sqIdx === toIdx));
      addBleed(sqIdx, needsTwoStepBleed ? 2 : 1);
    }
  }

  let maxExtra = 0;
  let secondMaxExtra = 0;
  let moderateExtraCount = 0;
  for (let i = 0; i < 64; i++) {
    if (explained.has(i)) continue;
    const v = diffScores[i] ?? 0;
    if (v >= maxExtra) {
      secondMaxExtra = maxExtra;
      maxExtra = v;
    } else if (v > secondMaxExtra) {
      secondMaxExtra = v;
    }
    if (v >= 0.25) moderateExtraCount++;
  }

  const diffHasExtra =
    (maxExtra >= 0.4 && secondMaxExtra >= 0.22) ||
    (maxExtra >= 0.34 && moderateExtraCount >= 2) ||
    maxExtra >= 0.68;

  if (!diffHasExtra) return false;

  // When high-confidence VLM (>=0.90) AND on-device MobileNetV4 BOTH agree every square
  // outside the explained move footprint still matches the expected post-move FEN, do not
  // let moderate shadow/rim jitter (<0.58) veto a valid confirmation into a slow 15s resync.
  if (
    maxExtra < 0.58 &&
    (options?.vlmConfidence ?? 0) >= 0.9 &&
    options?.probs &&
    options.probs.length === 64 &&
    options.referenceFenAfter
  ) {
    const probDisagree = computeProbDisagreementScores(options.probs, options.referenceFenAfter);
    if (probDisagree) {
      let maxExtraProbDisagree = 0;
      for (let i = 0; i < 64; i++) {
        if (explained.has(i)) continue;
        const d = probDisagree[i] ?? 0;
        if (d > maxExtraProbDisagree) maxExtraProbDisagree = d;
      }
      if (maxExtraProbDisagree < 0.4) {
        return false;
      }
    }
  }

  return true;
}

function buildOpponentDiffMismatchHint(
  opponentMove: MoveDetail,
  diffReason: string,
  localMismatchHint?: string | null
): string {
  if (diffReason === 'castling_rook_unchanged') {
    return `Castling incomplete for ${opponentMove.spokenFull}. Please move the rook too.`;
  }
  if (diffReason === 'destination_unchanged' || diffReason === 'destination_empty_neural') {
    return `Board mismatch: ${opponentMove.to} looks unchanged. Please place ${opponentMove.spokenFull}.`;
  }
  if (diffReason === 'origin_unchanged' || diffReason === 'origin_occupied_neural') {
    return `Board mismatch: ${opponentMove.from} looks unchanged. Please place ${opponentMove.spokenFull}.`;
  }
  const trimmedLocal = typeof localMismatchHint === 'string' ? localMismatchHint.trim() : '';
  return trimmedLocal || `Board mismatch. Please place ${opponentMove.spokenFull}.`;
}

/**
 * Guard VLM `matched_opponent_move` and `matched_opponent_and_player_move` verdicts against
 * local physical square-change scores and on-device neural probabilities so VLM confirmation bias
 * or poisoned-BEFORE hallucinations can NEVER falsely advance the game or corrupt the reference frame.
 */
export function resolveOpponentVlmDisambiguation(
  input: OpponentVlmDisambiguationInput
): OpponentVlmDisambiguationDecision {
  const { opponentMove, diffScores, perspectiveBleedDir, localMismatchHint, probs } = input;

  if (input.verdict === 'matched_opponent_and_player_move' && input.detectedUci) {
    const resolvedReply = resolveUciMove(opponentMove.fenAfter, input.detectedUci);
    if (resolvedReply && input.confidence >= 0.85) {
      const isDirectRecapture = resolvedReply.to === opponentMove.to;
      const replyCheck = verifyVlmMoveAgainstLocalDiff(
        resolvedReply,
        diffScores,
        perspectiveBleedDir,
        {
          allowRecaptureOnSquare: opponentMove.to,
          probs,
          knownCompanionMoves: [opponentMove],
        }
      );
      const oppCheckForCombo = verifyVlmMoveAgainstLocalDiff(
        opponentMove,
        diffScores,
        perspectiveBleedDir,
        {
          allowRecaptureOnSquare: isDirectRecapture ? opponentMove.to : null,
          probs,
          knownCompanionMoves: [resolvedReply],
        }
      );
      if (oppCheckForCombo.supported && replyCheck.supported) {
        if (
          hasUnexplainedExtraBoardChange(
            [opponentMove, resolvedReply],
            diffScores,
            perspectiveBleedDir,
            {
              probs,
              referenceFenAfter: resolvedReply.fenAfter,
              vlmConfidence: input.confidence,
            }
          )
        ) {
          return {
            action: 'needs_resync',
            replyMove: null,
            mismatchHint: null,
            reason: 'combo_extra_board_change',
          };
        }
        return {
          action: 'confirm_opponent_and_pending_send',
          replyMove: resolvedReply,
          mismatchHint: null,
          reason: 'combo_supported',
        };
      }
    }
  }

  // Verify the opponent move itself (either primary matched_opponent_move or fallback when combo reply failed)
  const oppCheck = verifyVlmMoveAgainstLocalDiff(opponentMove, diffScores, perspectiveBleedDir, {
    probs,
  });
  if (oppCheck.supported) {
    if (
      hasUnexplainedExtraBoardChange(opponentMove, diffScores, perspectiveBleedDir, {
        probs,
        referenceFenAfter: opponentMove.fenAfter,
        vlmConfidence: input.confidence,
      })
    ) {
      return {
        action: 'needs_resync',
        replyMove: null,
        mismatchHint: null,
        reason: 'opponent_supported_extra_board_change',
      };
    }
    return {
      action: 'confirm_opponent',
      replyMove: null,
      mismatchHint: null,
      reason:
        input.verdict === 'matched_opponent_and_player_move'
          ? 'opponent_only_supported'
          : 'opponent_supported',
    };
  }

  // Distinguish a real misplaced piece (mismatch warning) from an untouched/glare board (quiet reject).
  // Only treat destination_empty_neural as physicalPieceMoved when the origin actually moved
  // (fromDiff >= 0.18 or neural confirms origin is no longer holding the original piece).
  const destEmptyWithOriginMoved =
    oppCheck.reason === 'destination_empty_neural' &&
    (oppCheck.fromDiff >= 0.18 ||
      (probs &&
        probs.length === 64 &&
        (probs[squareToIndex(opponentMove.from)]?.[
          pieceToClassId(opponentMove.color, opponentMove.piece)
        ] ?? 1) < 0.45));
  const physicalPieceMoved =
    oppCheck.reason === 'destination_unchanged' ||
    destEmptyWithOriginMoved ||
    oppCheck.reason === 'castling_rook_unchanged' ||
    hasMeaningfulBoardChange(diffScores);

  if (physicalPieceMoved) {
    return {
      action: 'reject_mismatch',
      replyMove: null,
      mismatchHint: buildOpponentDiffMismatchHint(
        opponentMove,
        oppCheck.reason,
        localMismatchHint
      ),
      reason: `opponent_${oppCheck.reason}`,
    };
  }

  return {
    action: 'reject_unchanged',
    replyMove: null,
    mismatchHint: null,
    reason: `opponent_${oppCheck.reason}_quiet`,
  };
}

function computeProbDisagreementScores(
  probs: BoardObservation['probs'],
  referenceFen: string | null | undefined
): number[] | null {
  if (!probs || probs.length !== 64 || !referenceFen) return null;
  try {
    const expectedClasses = fenToBoardClasses(referenceFen);
    const scores = new Array<number>(64);
    for (let i = 0; i < 64; i++) {
      const expectedClass = expectedClasses[i];
      const row = probs[i];
      const pExpected = row ? (row[expectedClass] ?? 0) : 1;
      scores[i] = clamp01(1 - pExpected);
    }
    return scores;
  } catch {
    return null;
  }
}

/**
 * Determine whether neural per-square class probabilities strongly disagree with `referenceFen`.
 * Requires paired disagreement on >=2 squares (a real chess move or out-of-sync position always
 * alters at least 2 squares: from + to) so a single occluded far-rank square on an oblique view
 * never spuriously triggers a slow 15s full-board `resync` on an untouched board.
 */
export function hasNeuralBoardDisagreement(
  probs: BoardObservation['probs'],
  referenceFen: string | null | undefined
): boolean {
  const probScores = computeProbDisagreementScores(probs, referenceFen);
  if (!probScores) return false;

  let maxDisagree = 0;
  let secondMaxDisagree = 0;
  let moderateCount = 0;
  for (let i = 0; i < 64; i++) {
    const v = probScores[i] ?? 0;
    if (v >= maxDisagree) {
      secondMaxDisagree = maxDisagree;
      maxDisagree = v;
    } else if (v > secondMaxDisagree) {
      secondMaxDisagree = v;
    }
    if (v >= 0.35) moderateCount++;
  }
  return (
    (maxDisagree >= 0.45 && moderateCount >= 2) ||
    (maxDisagree >= 0.72 && secondMaxDisagree >= 0.25)
  );
}

/**
 * Compute per-square change/disagreement scores in [0, 1] for ANY vision engine:
 * - For diff-based / hybrid engines (`ClassicalDiffEngine`, `HybridVisionEngine`), returns `obs.diffScores` directly.
 * - For probabilistic neural engines (`NeuralWasmEngine` / MobileNetV4), computes
 *   `1 - P(expectedClass)` on each square against `referenceFen`.
 */
export function computeObservationSquareChangeScores(
  obs: Pick<BoardObservation, 'diffScores' | 'probs'> | null | undefined,
  referenceFen: string | null | undefined
): readonly number[] | null {
  if (!obs) return null;
  if (obs.diffScores && obs.diffScores.length === 64) {
    return obs.diffScores;
  }
  return computeProbDisagreementScores(obs.probs, referenceFen);
}

/**
 * Decide whether an observation shows a meaningful physical board change relative to
 * `referenceFen` (works for diff-based, hybrid, and neural probabilistic engines).
 *
 * When both `diffScores` and neural `probs` are present, checks BOTH and returns `true`
 * if EITHER signals a meaningful board change (so a stale/zeroed diff baseline can never
 * blind VLM escalation when neural probabilities clearly disagree with `referenceFen`).
 */
export function hasObservationBoardChange(
  obs: Pick<BoardObservation, 'diffScores' | 'probs'> | null | undefined,
  referenceFen: string | null | undefined
): boolean {
  if (!obs) return false;
  if (obs.diffScores && obs.diffScores.length === 64 && hasMeaningfulBoardChange(obs.diffScores)) {
    return true;
  }
  return hasNeuralBoardDisagreement(obs.probs, referenceFen);
}

/**
 * Choose between differential `disambiguate` (BEFORE vs AFTER) and blind single-frame `resync`
 * when auto-escalating local CV uncertainty to the VLM.
 *
 * When a hybrid observation has a flat diff map (`BEFORE == AFTER`) yet neural probabilities
 * strongly disagree with `referenceFen`, `BEFORE` is out of sync with `referenceFen` (or neural
 * is hallucinating). Comparing `BEFORE` vs `AFTER` in `disambiguate` can only return `unchanged`;
 * a single-frame `resync` is required to read the absolute board state independently of `BEFORE`.
 */
export function chooseVlmEscalationMode(
  obs: Pick<BoardObservation, 'diffScores' | 'probs'> | null | undefined,
  referenceFen: string | null | undefined
): 'disambiguate' | 'resync' {
  if (
    obs?.diffScores &&
    obs.diffScores.length === 64 &&
    !hasMeaningfulBoardChange(obs.diffScores) &&
    hasNeuralBoardDisagreement(obs.probs, referenceFen)
  ) {
    return 'resync';
  }
  return 'disambiguate';
}

export const HALO_PIXEL_DELTA_THRESHOLD = 14;
export const HALO_RIM_HAND_THRESHOLD = 0.14;
export const HALO_QUARTER_HAND_THRESHOLD = 0.22;
export const HALO_SHADOW_DLUMA_THRESHOLD = -6.0;
export const HALO_SHADOW_RIM_THRESHOLD = 0.08;
export const HALO_INTER_MOTION_THRESHOLD = 0.04;
export const MAX_HALO_STATIC_DEFER_MS = 2500;
export const MAX_HALO_MOVING_DEFER_MS = 4000;
export const SLOW_MOTION_SETTLE_THRESHOLD = 0.05;
export const FLAT_DIFF_RESYNC_MIN_MS = 4000;

export interface BoardOuterHaloMetrics {
  valid: boolean;
  topFrac: number;
  bottomFrac: number;
  leftFrac: number;
  rightFrac: number;
  maxRimFrac: number;
  /** Peak changed fraction across any 2-square (quarter-edge) halo segment. */
  maxQuarterFrac: number;
  /** Board interior mean luminance shift: curBoardMean - refBoardMean (in 0..255 gray levels). */
  dLuma: number;
  /** Inter-frame changed fraction across valid halo samples vs prevHaloGray. */
  interMotionFrac: number;
  /** True when the outer halo strongly indicates a hand/arm hovering over a board edge. */
  haloHandLikely: boolean;
  /** Compact sampled grayscale buffer (-1 = out-of-bounds) reusable as next frame's prevHaloGray. */
  haloGray: Int16Array;
}

export interface BoardOuterHaloOptions {
  bandStart?: number;
  bandEnd?: number;
  alongSteps?: number;
  depthSteps?: number;
  minValidSamples?: number;
  pixelDeltaThreshold?: number;
  rimHandThreshold?: number;
  quarterHandThreshold?: number;
  shadowDLumaThreshold?: number;
  shadowRimThreshold?: number;
}

/**
 * Sample 4 thin directional strips just outside the calibrated board quadrilateral
 * (`[c0, c1, c2, c3]`) against the clean `BEFORE` reference frame to catch arms/wrists
 * hovering above the board edge on oblique mounts without reintroducing false local
 * `WakeOnMotionGate` hand locks (ADR-002 Pillar A).
 *
 * Uses `min(|curL - refL|, |curL - refL * boardGain|)` so neither uniform camera
 * auto-exposure shifts nor board-only shadows over static dark/bright backgrounds
 * trigger false rim changes.
 */
export function computeBoardOuterHaloMetrics(
  currentFrame: ImageDataLike | null | undefined,
  referenceFrame: ImageDataLike | null | undefined,
  corners: BoardCorners | null | undefined,
  prevHaloGray?: Int16Array | null,
  options?: BoardOuterHaloOptions
): BoardOuterHaloMetrics {
  const emptyResult: BoardOuterHaloMetrics = {
    valid: false,
    topFrac: 0,
    bottomFrac: 0,
    leftFrac: 0,
    rightFrac: 0,
    maxRimFrac: 0,
    maxQuarterFrac: 0,
    dLuma: 0,
    interMotionFrac: 0,
    haloHandLikely: false,
    haloGray: new Int16Array(0),
  };

  if (
    !currentFrame ||
    !referenceFrame ||
    !corners ||
    !isConvexQuad(corners, 0.01) ||
    currentFrame.width <= 0 ||
    currentFrame.height <= 0 ||
    currentFrame.width !== referenceFrame.width ||
    currentFrame.height !== referenceFrame.height
  ) {
    return emptyResult;
  }

  const { width, height, data: curData } = currentFrame;
  const refData = referenceFrame.data;
  const requiredBytes = width * height * 4;
  if (curData.length < requiredBytes || refData.length < requiredBytes) {
    return emptyResult;
  }

  const bandStart = options?.bandStart ?? 0.02;
  const bandEnd = options?.bandEnd ?? 0.18;
  const alongSteps = options?.alongSteps ?? 48;
  const depthSteps = options?.depthSteps ?? 8;
  const minValidSamples = options?.minValidSamples ?? 40;
  const pixelDeltaThreshold = options?.pixelDeltaThreshold ?? HALO_PIXEL_DELTA_THRESHOLD;
  const rimHandThreshold = options?.rimHandThreshold ?? HALO_RIM_HAND_THRESHOLD;
  const quarterHandThreshold = options?.quarterHandThreshold ?? HALO_QUARTER_HAND_THRESHOLD;
  const shadowDLumaThreshold = options?.shadowDLumaThreshold ?? HALO_SHADOW_DLUMA_THRESHOLD;
  const shadowRimThreshold = options?.shadowRimThreshold ?? HALO_SHADOW_RIM_THRESHOLD;

  const [c0, c1, c2, c3] = corners;
  const sampleLuma = (buf: Uint8ClampedArray | Uint8Array, px: number, py: number): number => {
    const idx = (py * width + px) * 4;
    return (77 * buf[idx] + 150 * buf[idx + 1] + 29 * buf[idx + 2]) >> 8;
  };

  // 1. Estimate board interior mean luminance on a coarse 16x16 grid for multiplicative gain compensation
  let curBoardSum = 0;
  let refBoardSum = 0;
  let boardValid = 0;
  for (let iy = 0; iy < 16; iy++) {
    const v = 0.05 + ((iy + 0.5) / 16) * 0.9;
    const omv = 1 - v;
    const lx = omv * c0[0] + v * c3[0];
    const ly = omv * c0[1] + v * c3[1];
    const rx = omv * c1[0] + v * c2[0];
    const ry = omv * c1[1] + v * c2[1];
    for (let ix = 0; ix < 16; ix++) {
      const u = 0.05 + ((ix + 0.5) / 16) * 0.9;
      const px = Math.floor((lx + (rx - lx) * u) * width);
      const py = Math.floor((ly + (ry - ly) * u) * height);
      if (px >= 0 && px < width && py >= 0 && py < height) {
        curBoardSum += sampleLuma(curData, px, py);
        refBoardSum += sampleLuma(refData, px, py);
        boardValid++;
      }
    }
  }
  if (boardValid < 32) return emptyResult;
  const curBoardMean = curBoardSum / boardValid;
  const refBoardMean = refBoardSum / boardValid;
  const dLuma = curBoardMean - refBoardMean;
  const boardGain = Math.min(1.45, Math.max(0.7, curBoardMean / Math.max(1, refBoardMean)));

  // 2. Sample the 4 directional strips just outside the board quad
  const perStrip = alongSteps * depthSteps;
  const totalSamples = perStrip * 4;
  const haloGray = new Int16Array(totalSamples).fill(-1);
  const hasPrev = Boolean(prevHaloGray && prevHaloGray.length === totalSamples);
  const span = Math.max(0.01, bandEnd - bandStart);
  const minQuarterValid = Math.max(16, Math.floor(minValidSamples * 0.6));

  let interChanged = 0;
  let interValid = 0;
  let anyStripValid = false;
  let maxQuarterFrac = 0;

  const evalStrip = (stripIdx: number): number => {
    let valid = 0;
    let changed = 0;
    const qValid = [0, 0, 0, 0];
    const qChanged = [0, 0, 0, 0];
    const baseOffset = stripIdx * perStrip;
    for (let d = 0; d < depthSteps; d++) {
      const depthOff = bandStart + ((d + 0.5) / depthSteps) * span;
      for (let a = 0; a < alongSteps; a++) {
        const along = (a + 0.5) / alongSteps;
        let u: number;
        let v: number;
        if (stripIdx === 0) {
          // top (c0 -> c1 edge)
          u = along;
          v = -depthOff;
        } else if (stripIdx === 1) {
          // bottom (c3 -> c2 edge)
          u = along;
          v = 1 + depthOff;
        } else if (stripIdx === 2) {
          // left (c0 -> c3 edge)
          u = -depthOff;
          v = along;
        } else {
          // right (c1 -> c2 edge)
          u = 1 + depthOff;
          v = along;
        }
        const omv = 1 - v;
        const omu = 1 - u;
        const nx = omv * (omu * c0[0] + u * c1[0]) + v * (omu * c3[0] + u * c2[0]);
        const ny = omv * (omu * c0[1] + u * c1[1]) + v * (omu * c3[1] + u * c2[1]);
        const px = Math.floor(nx * width);
        const py = Math.floor(ny * height);
        const sampleIdx = baseOffset + d * alongSteps + a;
        if (px < 0 || px >= width || py < 0 || py >= height) {
          continue;
        }
        const curL = sampleLuma(curData, px, py);
        const refL = sampleLuma(refData, px, py);
        haloGray[sampleIdx] = curL;
        valid++;
        const qIdx = Math.min(3, Math.floor((a * 4) / alongSteps));
        qValid[qIdx]++;
        // Minimum of raw and gain-compensated delta: rejects both uniform global exposure shifts
        // AND board-only shadow darkening over static dark/bright surrounding table/floor pixels.
        const diff = Math.min(Math.abs(curL - refL), Math.abs(curL - refL * boardGain));
        if (diff >= pixelDeltaThreshold) {
          changed++;
          qChanged[qIdx]++;
        }
        if (hasPrev && prevHaloGray![sampleIdx] >= 0) {
          interValid++;
          if (Math.abs(curL - prevHaloGray![sampleIdx]) >= pixelDeltaThreshold) {
            interChanged++;
          }
        }
      }
    }
    if (valid < minValidSamples) return 0;
    anyStripValid = true;
    for (let q = 0; q < 4; q++) {
      if (qValid[q] >= minQuarterValid) {
        const qf = qChanged[q] / qValid[q];
        if (qf > maxQuarterFrac) maxQuarterFrac = qf;
      }
    }
    return changed / valid;
  };

  const topFrac = evalStrip(0);
  const bottomFrac = evalStrip(1);
  const leftFrac = evalStrip(2);
  const rightFrac = evalStrip(3);
  const maxRimFrac = Math.max(topFrac, bottomFrac, leftFrac, rightFrac);
  const interMotionFrac = interValid >= minValidSamples ? interChanged / interValid : 0;
  const haloHandLikely =
    anyStripValid &&
    (maxRimFrac >= rimHandThreshold ||
      maxQuarterFrac >= quarterHandThreshold ||
      (dLuma <= shadowDLumaThreshold && maxRimFrac >= shadowRimThreshold));

  return {
    valid: anyStripValid,
    topFrac: Math.round(topFrac * 1000) / 1000,
    bottomFrac: Math.round(bottomFrac * 1000) / 1000,
    leftFrac: Math.round(leftFrac * 1000) / 1000,
    rightFrac: Math.round(rightFrac * 1000) / 1000,
    maxRimFrac: Math.round(maxRimFrac * 1000) / 1000,
    maxQuarterFrac: Math.round(maxQuarterFrac * 1000) / 1000,
    dLuma: Math.round(dLuma * 100) / 100,
    interMotionFrac: Math.round(interMotionFrac * 1000) / 1000,
    haloHandLikely,
    haloGray,
  };
}

/**
 * Bounded outer-halo hand deferral decision (ADR-002 Pillar A):
 * Defers cloud auto-escalation while an arm/hand is detected in the board outer halo,
 * capped at `MAX_HALO_STATIC_DEFER_MS` (2.5s) or `MAX_HALO_MOVING_DEFER_MS` (4.0s while moving)
 * so a static background change outside the board can never permanently deadlock escalation.
 */
export function shouldDeferEscalationForHalo(
  metrics: Pick<BoardOuterHaloMetrics, 'valid' | 'haloHandLikely' | 'interMotionFrac'> | null | undefined,
  haloHoldElapsedMs: number
): { defer: boolean; reason: 'halo_hand_defer' | 'halo_defer_cap_reached' | 'halo_clear' } {
  if (!metrics || !metrics.valid || !metrics.haloHandLikely) {
    return { defer: false, reason: 'halo_clear' };
  }
  const isMovingInHalo = metrics.interMotionFrac >= HALO_INTER_MOTION_THRESHOLD;
  const capMs = isMovingInHalo ? MAX_HALO_MOVING_DEFER_MS : MAX_HALO_STATIC_DEFER_MS;
  if (haloHoldElapsedMs < capMs) {
    return { defer: true, reason: 'halo_hand_defer' };
  }
  return { defer: false, reason: 'halo_defer_cap_reached' };
}

/** Squares scoring at least this much doubt (`1 - P(expected)`) are remembered on confirmation. */
const KNOWN_DOUBT_MIN_SCORE = 0.25;

interface NeuralDoubt {
  squareIdx: number;
  score: number;
  /** Most likely class other than the expected one. */
  seenClass: PieceClassId;
  seenProb: number;
  /** Stable identity: `square:expected:seen`. Holds across moves until that square's piece changes. */
  key: string;
}

/** Per-square piece-model doubts against `referenceFen`, or null when probabilities are unusable. */
function computeNeuralDoubts(
  probs: BoardObservation['probs'],
  referenceFen: string | null | undefined
): NeuralDoubt[] | null {
  const probScores = computeProbDisagreementScores(probs, referenceFen);
  if (!probScores || !probs || !referenceFen) return null;
  const expectedClasses = fenToBoardClasses(referenceFen);
  return probScores.map((score, squareIdx) => {
    const expected = expectedClasses[squareIdx];
    const row = probs[squareIdx];
    let seen = -1;
    for (let c = 0; c < PIECE_CLASSES.length; c++) {
      if (c !== expected && (seen < 0 || (row?.[c] ?? 0) > (row?.[seen] ?? 0))) seen = c;
    }
    const seenClass = seen as PieceClassId;
    return {
      squareIdx,
      score,
      seenClass,
      seenProb: row?.[seen] ?? 0,
      key: `${indexToSquare(squareIdx)}:${PIECE_CLASSES[expected]}:${PIECE_CLASSES[seenClass]}`,
    };
  });
}

/**
 * Doubts the piece model holds about a board that has just been CONFIRMED to match `confirmedFen`.
 * They are misreads by definition, so later frames showing the same ones are not evidence of a move.
 * Never call this for an unconfirmed position: it would hide a real missed move.
 */
export function collectKnownNeuralDoubts(
  probs: BoardObservation['probs'],
  confirmedFen: string | null | undefined
): string[] {
  const doubts = computeNeuralDoubts(probs, confirmedFen);
  return doubts ? doubts.filter((d) => d.score >= KNOWN_DOUBT_MIN_SCORE).map((d) => d.key) : [];
}

/** True when `targetClass` is the piece model's top read of the square, with at least `minProb`. */
function isTopClassWithConfidence(
  probs: NonNullable<BoardObservation['probs']>,
  sqIdx: number,
  targetClass: number,
  minProb: number
): boolean {
  const row = probs[sqIdx];
  if (!row) return false;
  const targetProb = row[targetClass] ?? 0;
  if (targetProb < minProb) return false;
  for (let c = 0; c < row.length; c++) {
    if (c !== targetClass && (row[c] ?? 0) > targetProb) return false;
  }
  return true;
}

/**
 * The legal move from `referenceFen` that the piece model sees as already played: its origin and
 * destination both read as they would AFTER the move. At least one of the two must be a new doubt,
 * not one of `knownDoubts`. `accept` can add conditions; the first accepted move is returned.
 *
 * Unlike `evaluateNeuralMoveOrDesync` this does not stop at "three or more doubtful squares", so an
 * unrelated misread elsewhere cannot hide the move.
 */
export function findNeuralLegalMove(
  probs: BoardObservation['probs'],
  referenceFen: string | null | undefined,
  knownDoubts?: ReadonlySet<string> | null,
  accept?: (move: MoveDetail) => boolean
): MoveDetail | null {
  if (!probs || probs.length !== 64 || !referenceFen) return null;
  try {
    const doubts = computeNeuralDoubts(probs, referenceFen);
    if (!doubts) return null;
    const isKnown = (sqIdx: number): boolean => knownDoubts?.has(doubts[sqIdx].key) ?? false;
    const beforeClasses = fenToBoardClasses(referenceFen);
    for (const move of enumerateLegalMoves(referenceFen)) {
      const fromIdx = squareToIndex(move.from);
      const toIdx = squareToIndex(move.to);
      if (doubts[fromIdx].score < 0.5 || doubts[toIdx].score < 0.5) continue;
      if (isKnown(fromIdx) && isKnown(toIdx)) continue;
      const afterClasses = fenToBoardClasses(move.fenAfter);
      if (
        beforeClasses[fromIdx] !== afterClasses[fromIdx] &&
        beforeClasses[toIdx] !== afterClasses[toIdx] &&
        isTopClassWithConfidence(probs, fromIdx, afterClasses[fromIdx], 0.65) &&
        isTopClassWithConfidence(probs, toIdx, afterClasses[toIdx], 0.65) &&
        (!accept || accept(move))
      ) {
        return move;
      }
    }
  } catch {
    return null;
  }
  return null;
}

export type NeuralDesyncRule = 'multi_square' | 'opponent_move' | 'legal_move';

export interface NeuralDesyncResult {
  fired: boolean;
  rule: NeuralDesyncRule | null;
  /** UCI of the move the rule matched (null for `multi_square`). */
  move: string | null;
}

const NO_NEURAL_DESYNC: NeuralDesyncResult = { fired: false, rule: null, move: null };

/**
 * High-bar neural escape hatch for ADR-002 Pillar B:
 * When `BEFORE == currentFen` and `diffScores` is flat with no hand seen since baseline capture,
 * only permit blind `resync` if neural probabilities show either a severe multi-square desync
 * (>= 3 squares with `1 - P(expected) >= 0.65`) or high-confidence alignment with the expected
 * opponent move / a legal move on both `from` and `to`.
 *
 * `knownDoubts` (see `collectKnownNeuralDoubts`) are misreads already present when the position was
 * last confirmed. They do not count towards a desync, and a move needs at least one doubt that is
 * not among them, so a constant misread of b1 + c3 cannot keep reporting a phantom Nb1-c3.
 */
export function evaluateNeuralMoveOrDesync(
  probs: BoardObservation['probs'],
  referenceFen: string | null | undefined,
  pendingOpponentMove?: { uci?: string; from: string; to: string; fenAfter: string } | null,
  knownDoubts?: ReadonlySet<string> | null
): NeuralDesyncResult {
  if (!probs || probs.length !== 64 || !referenceFen) return NO_NEURAL_DESYNC;
  const doubts = computeNeuralDoubts(probs, referenceFen);
  if (!doubts) return NO_NEURAL_DESYNC;

  const isKnown = (sqIdx: number): boolean => knownDoubts?.has(doubts[sqIdx].key) ?? false;

  let strongCount = 0;
  for (let i = 0; i < 64; i++) {
    if (doubts[i].score >= 0.65 && !isKnown(i)) strongCount++;
  }
  if (strongCount >= 3) return { fired: true, rule: 'multi_square', move: null };

  try {
    if (pendingOpponentMove) {
      const afterClasses = fenToBoardClasses(pendingOpponentMove.fenAfter);
      const fromIdx = squareToIndex(pendingOpponentMove.from);
      const toIdx = squareToIndex(pendingOpponentMove.to);
      if (
        !(isKnown(fromIdx) && isKnown(toIdx)) &&
        isTopClassWithConfidence(probs, fromIdx, afterClasses[fromIdx], 0.55) &&
        isTopClassWithConfidence(probs, toIdx, afterClasses[toIdx], 0.55)
      ) {
        return {
          fired: true,
          rule: 'opponent_move',
          move: pendingOpponentMove.uci ?? `${pendingOpponentMove.from}${pendingOpponentMove.to}`,
        };
      }
      return NO_NEURAL_DESYNC;
    }

    const move = findNeuralLegalMove(probs, referenceFen, knownDoubts);
    if (move) return { fired: true, rule: 'legal_move', move: move.uci };
  } catch {
    return NO_NEURAL_DESYNC;
  }

  return NO_NEURAL_DESYNC;
}

/** Boolean form of `evaluateNeuralMoveOrDesync`. */
export function hasHighConfidenceNeuralMoveOrDesync(
  probs: BoardObservation['probs'],
  referenceFen: string | null | undefined,
  pendingOpponentMove?: { uci?: string; from: string; to: string; fenAfter: string } | null,
  knownDoubts?: ReadonlySet<string> | null
): boolean {
  return evaluateNeuralMoveOrDesync(probs, referenceFen, pendingOpponentMove, knownDoubts).fired;
}

export interface LocalizedShadowVetoResult {
  wouldVeto: boolean;
  reason: string;
  flaggedSquares: string[];
  peakDiff: number;
  minExpectedProb: number | null;
}

/**
 * Evaluate ADR-002 Pillar C (localized corner-shadow neural veto):
 * Returns `wouldVeto: true` only when `diffScores` flags 1–3 moderate squares (`peakDiff < 0.55`),
 * none of them belong to `pendingOpponent`, not in `MISMATCH_RECOVERY`, and MobileNetV4 still
 * predicts the exact expected piece (`argmax` with `P >= 0.72`) on every flagged square.
 *
 * Used in log-only data-collection mode during Phases 1–2 (`localSignals.wouldShadowVeto`)
 * before activating suppression in Phase 3.
 */
export function evaluateLocalizedShadowVeto(
  obs: Pick<BoardObservation, 'diffScores' | 'probs' | 'confidence' | 'isCached'> | null | undefined,
  referenceFen: string | null | undefined,
  pendingOpponentUci?: string | null,
  phase?: string
): LocalizedShadowVetoResult {
  if (!obs || !referenceFen || phase === 'MISMATCH_RECOVERY') {
    return { wouldVeto: false, reason: 'ineligible_phase_or_input', flaggedSquares: [], peakDiff: 0, minExpectedProb: null };
  }
  if (!obs.diffScores || obs.diffScores.length !== 64 || !obs.probs || obs.probs.length !== 64) {
    return { wouldVeto: false, reason: 'missing_diff_or_probs', flaggedSquares: [], peakDiff: 0, minExpectedProb: null };
  }
  if (obs.isCached === true && obs.confidence < 0.72) {
    return { wouldVeto: false, reason: 'stale_low_conf_probs', flaggedSquares: [], peakDiff: 0, minExpectedProb: null };
  }

  const flaggedIndices: number[] = [];
  let peakDiff = 0;
  for (let i = 0; i < 64; i++) {
    const v = obs.diffScores[i] ?? 0;
    if (v > peakDiff) peakDiff = v;
    if (v >= 0.22) flaggedIndices.push(i);
  }
  const flaggedSquares = flaggedIndices.map((i) => indexToSquare(i));

  if (flaggedIndices.length === 0 || flaggedIndices.length > 3) {
    return { wouldVeto: false, reason: 'flagged_count_out_of_range', flaggedSquares, peakDiff, minExpectedProb: null };
  }
  if (peakDiff >= 0.55) {
    return { wouldVeto: false, reason: 'peak_diff_too_high', flaggedSquares, peakDiff, minExpectedProb: null };
  }

  const pendingNorm = pendingOpponentUci ? pendingOpponentUci.trim().toLowerCase() : '';
  const pendingFrom = pendingNorm.length >= 4 ? pendingNorm.slice(0, 2) : null;
  const pendingTo = pendingNorm.length >= 4 ? pendingNorm.slice(2, 4) : null;
  if (pendingFrom && pendingTo) {
    for (const sq of flaggedSquares) {
      if (sq === pendingFrom || sq === pendingTo) {
        return { wouldVeto: false, reason: 'overlaps_pending_opponent', flaggedSquares, peakDiff, minExpectedProb: null };
      }
    }
  }

  let expectedClasses: number[];
  try {
    expectedClasses = fenToBoardClasses(referenceFen);
  } catch {
    return { wouldVeto: false, reason: 'invalid_fen', flaggedSquares, peakDiff, minExpectedProb: null };
  }

  let minExpectedProb = 1;
  for (const idx of flaggedIndices) {
    const row = obs.probs[idx];
    const expClass = expectedClasses[idx];
    if (!row) {
      return { wouldVeto: false, reason: 'missing_prob_row', flaggedSquares, peakDiff, minExpectedProb: null };
    }
    const pExp = row[expClass] ?? 0;
    if (pExp < minExpectedProb) minExpectedProb = pExp;
    if (pExp < 0.72) {
      return { wouldVeto: false, reason: 'neural_low_expected_prob', flaggedSquares, peakDiff, minExpectedProb };
    }
    for (let c = 0; c < row.length; c++) {
      if (c !== expClass && (row[c] ?? 0) > pExp) {
        return { wouldVeto: false, reason: 'neural_argmax_differs', flaggedSquares, peakDiff, minExpectedProb };
      }
    }
  }

  return {
    wouldVeto: true,
    reason: 'localized_shadow_neural_agreed',
    flaggedSquares,
    peakDiff: Math.round(peakDiff * 1000) / 1000,
    minExpectedProb: Math.round(minExpectedProb * 1000) / 1000,
  };
}

export function isLocalizedShadowVetoedByNeural(
  obs: Pick<BoardObservation, 'diffScores' | 'probs' | 'confidence' | 'isCached'> | null | undefined,
  referenceFen: string | null | undefined,
  pendingOpponentUci?: string | null,
  phase?: string
): boolean {
  return evaluateLocalizedShadowVeto(obs, referenceFen, pendingOpponentUci, phase).wouldVeto;
}

/**
 * Build compact `localSignals` telemetry attached to Cloud Vision requests and client logs
 * for tuning escalation thresholds across real games (ADR-002 Pillar D).
 */
export function buildVlmLocalSignals(input: {
  obs?: Pick<BoardObservation, 'motionScore' | 'diffScores' | 'probs' | 'confidence' | 'isCached'> | null;
  referenceFen?: string | null;
  pendingOpponentUci?: string | null;
  phase?: string;
  haloMetrics?: BoardOuterHaloMetrics | null;
  uncertainMs?: number | null;
  msSinceLastHand?: number | null;
  haloDeferMs?: number | null;
  sawHandSinceRef?: boolean;
  knownDoubts?: ReadonlySet<string> | null;
  triggerRule?: string | null;
  triggerMove?: string | null;
}): VlmLocalSignals {
  const out: VlmLocalSignals = {};
  const round3 = (v: number) => Math.round(v * 1000) / 1000;
  const obs = input.obs;

  if (obs) {
    if (Number.isFinite(obs.motionScore)) {
      out.motionScore = round3(clamp01(obs.motionScore));
    }
    if (obs.diffScores && obs.diffScores.length === 64) {
      let maxDiff = 0;
      let secondMaxDiff = 0;
      let changedCount = 0;
      const top: Array<{ sq: string; v: number }> = [];
      for (let i = 0; i < 64; i++) {
        const v = obs.diffScores[i] ?? 0;
        if (v >= maxDiff) {
          secondMaxDiff = maxDiff;
          maxDiff = v;
        } else if (v > secondMaxDiff) {
          secondMaxDiff = v;
        }
        if (v >= 0.22) changedCount++;
        if (v >= 0.12) top.push({ sq: indexToSquare(i), v });
      }
      top.sort((a, b) => b.v - a.v);
      out.maxDiff = round3(clamp01(maxDiff));
      out.secondMaxDiff = round3(clamp01(secondMaxDiff));
      out.changedCount = changedCount;
      if (top.length > 0) {
        out.topDiffs = top
          .slice(0, 4)
          .map((x) => `${x.sq}:${x.v.toFixed(2)}`)
          .join(',')
          .slice(0, 64);
      }
    }

    const doubts = computeNeuralDoubts(obs.probs, input.referenceFen);
    if (doubts) {
      const topN = doubts.filter((d) => d.score >= 0.25).sort((x, y) => y.score - x.score);
      out.neuralDisagreeCount = doubts.filter((d) => d.score >= 0.35).length;
      out.maxNeuralDisagree = round3(clamp01(Math.max(...doubts.map((d) => d.score))));
      if (topN.length > 0) {
        const top4 = topN.slice(0, 4);
        out.topNeuralDisagree = top4
          .map((d) => `${indexToSquare(d.squareIdx)}:${d.score.toFixed(2)}`)
          .join(',')
          .slice(0, 64);
        out.topNeuralSaw = top4
          .map((d) => `${indexToSquare(d.squareIdx)}:${PIECE_CLASSES[d.seenClass]}:${d.seenProb.toFixed(2)}`)
          .join(',')
          .slice(0, 64);
      }
      if (input.knownDoubts) {
        out.knownDoubtCount = topN.filter((d) => input.knownDoubts!.has(d.key)).length;
      }
    }

    out.wouldShadowVeto = isLocalizedShadowVetoedByNeural(
      obs,
      input.referenceFen,
      input.pendingOpponentUci,
      input.phase
    );
  }

  if (input.haloMetrics?.valid) {
    out.rimMaxFrac = round3(clamp01(input.haloMetrics.maxRimFrac));
    out.rimQuarterFrac = round3(clamp01(input.haloMetrics.maxQuarterFrac));
    out.rimTopFrac = round3(clamp01(input.haloMetrics.topFrac));
    out.rimBottomFrac = round3(clamp01(input.haloMetrics.bottomFrac));
    out.rimLeftFrac = round3(clamp01(input.haloMetrics.leftFrac));
    out.rimRightFrac = round3(clamp01(input.haloMetrics.rightFrac));
    out.dLuma = Math.round(input.haloMetrics.dLuma * 100) / 100;
  }

  if (typeof input.uncertainMs === 'number' && Number.isFinite(input.uncertainMs) && input.uncertainMs >= 0) {
    out.uncertainMs = Math.round(input.uncertainMs);
  }
  if (typeof input.msSinceLastHand === 'number' && Number.isFinite(input.msSinceLastHand) && input.msSinceLastHand >= 0) {
    out.msSinceLastHand = Math.round(input.msSinceLastHand);
  }
  if (typeof input.haloDeferMs === 'number' && Number.isFinite(input.haloDeferMs) && input.haloDeferMs >= 0) {
    out.haloDeferMs = Math.round(input.haloDeferMs);
  }
  if (typeof input.sawHandSinceRef === 'boolean') {
    out.sawHandSinceRef = input.sawHandSinceRef;
  }
  if (input.triggerRule) out.triggerRule = input.triggerRule;
  if (input.triggerMove) out.triggerMove = input.triggerMove;

  return out;
}

export interface AutoEscalationGateInput {
  enabled: boolean;
  cameraActive: boolean;
  tabVisible: boolean;
  isBusy: boolean;
  isHandPresent: boolean;
  phase: string;
  uncertainDurationMs: number;
  nowMs: number;
  lastEscalatedAtMs: number;
  frameDiffSinceLastEscalation: number;
  cooldownMs?: number;
  minFrameDiff?: number;
  minUncertainMsOverride?: number;
}

/**
 * Decide whether local CV uncertainty should automatically escalate a single tight-cropped
 * Before/After disambiguation call to the VLM (Hydrogen).
 * Strict cooldown + frame-fingerprint deduplication guarantees at most 1 call per board change.
 */
export function shouldAutoEscalateToVlm(input: AutoEscalationGateInput): {
  shouldRun: boolean;
  reason: string;
} {
  if (!input.enabled) return { shouldRun: false, reason: 'disabled' };
  if (!input.cameraActive) return { shouldRun: false, reason: 'camera_off' };
  if (!input.tabVisible) return { shouldRun: false, reason: 'tab_hidden' };
  if (input.isBusy) return { shouldRun: false, reason: 'busy' };
  if (input.isHandPresent) return { shouldRun: false, reason: 'hand_present' };

  const eligiblePhase =
    input.phase === 'MISMATCH_RECOVERY' ||
    input.phase === 'YOUR_TURN' ||
    input.phase === 'AWAITING_OPPONENT_EXECUTION';
  if (!eligiblePhase) return { shouldRun: false, reason: 'phase_not_eligible' };

  const defaultMinUncertainMs =
    input.phase === 'MISMATCH_RECOVERY'
      ? 600
      : input.phase === 'AWAITING_OPPONENT_EXECUTION'
        ? 1100
        : 1600;
  const minUncertainMs =
    typeof input.minUncertainMsOverride === 'number' && Number.isFinite(input.minUncertainMsOverride)
      ? Math.max(defaultMinUncertainMs, input.minUncertainMsOverride)
      : defaultMinUncertainMs;
  if (input.uncertainDurationMs < minUncertainMs) {
    return { shouldRun: false, reason: 'settling' };
  }

  const cooldownMs = input.cooldownMs ?? 8_000;
  if (input.lastEscalatedAtMs > 0 && input.nowMs - input.lastEscalatedAtMs < cooldownMs) {
    return { shouldRun: false, reason: 'cooldown' };
  }

  // Never re-escalate on the exact same unchanged physical board image
  const minFrameDiff = input.minFrameDiff ?? 0.015;
  if (input.lastEscalatedAtMs > 0 && input.frameDiffSinceLastEscalation < minFrameDiff) {
    return { shouldRun: false, reason: 'same_frame' };
  }

  return {
    shouldRun: true,
    reason: input.phase === 'MISMATCH_RECOVERY' ? 'mismatch_recovery' : 'local_cv_uncertain',
  };
}

/**
 * Decide whether a VLM `mismatch` disambiguation verdict should trigger a spoken
 * `MISMATCH_WARNING` cue (including illegal player moves during `YOUR_TURN`).
 * Deduplicates against the last spoken board fingerprint so the warning speaks once
 * per distinct wrong/illegal board state without nagging.
 */
export function shouldSpeakDisambiguateMismatch(input: {
  phase: string;
  hint: string | null | undefined;
  frameDiffSinceLastSpoken: number;
}): { shouldSpeak: boolean; text: string | null } {
  const eligiblePhase =
    input.phase === 'YOUR_TURN' ||
    input.phase === 'MISMATCH_RECOVERY' ||
    input.phase === 'AWAITING_OPPONENT_EXECUTION';
  if (!eligiblePhase) {
    return { shouldSpeak: false, text: null };
  }
  const trimmedHint = typeof input.hint === 'string' ? input.hint.trim() : '';
  const text =
    trimmedHint || (input.phase === 'YOUR_TURN' ? 'Illegal move. Please take it back.' : '');
  if (!text) {
    return { shouldSpeak: false, text: null };
  }
  if (input.frameDiffSinceLastSpoken < 0.015) {
    return { shouldSpeak: false, text: null };
  }
  return { shouldSpeak: true, text };
}

/* ============================================================================
 * Cheap 16x16 Frame Fingerprint for Periodic Auto-Sync Change Gating
 * ========================================================================== */

export function computeFrameFingerprint(
  imageData: ImageDataLike,
  gridSize = 16,
  corners?: BoardCorners | null
): Float32Array {
  const out = new Float32Array(gridSize * gridSize);
  const { data, width, height } = imageData;
  if (width <= 0 || height <= 0 || gridSize <= 0 || data.length < width * height * 4) {
    return out;
  }

  const samplePixelLuma = (px: number, py: number): number => {
    const cx = px < 0 ? 0 : px >= width ? width - 1 : px;
    const cy = py < 0 ? 0 : py >= height ? height - 1 : py;
    const idx = (cy * width + cx) * 4;
    return ((77 * data[idx] + 150 * data[idx + 1] + 29 * data[idx + 2]) >> 8) / 255;
  };

  // When calibrated board corners are provided, sample area-averaged cells strictly
  // inside the warped 8x8 board quad so table clutter never dilutes piece moves.
  if (corners && isConvexQuad(corners, 0.005)) {
    const pixelCorners: Point2D[] = corners.map(([nx, ny]) => [nx * width, ny * height]);
    const gridQuad: Point2D[] = [
      [0, 0],
      [gridSize, 0],
      [gridSize, gridSize],
      [0, gridSize],
    ];
    let H = null;
    try {
      H = computeHomography(gridQuad, pixelCorners);
    } catch {
      H = null;
    }

    if (H) {
      const subOffsets = [0.2, 0.5, 0.8];
      for (let gy = 0; gy < gridSize; gy++) {
        for (let gx = 0; gx < gridSize; gx++) {
          let sum = 0;
          for (const oy of subOffsets) {
            for (const ox of subOffsets) {
              const [sx, sy] = applyHomography(H, [gx + ox, gy + oy]);
              sum += samplePixelLuma(Math.floor(sx), Math.floor(sy));
            }
          }
          out[gy * gridSize + gx] = sum / 9;
        }
      }
      return out;
    }
  }

  // Area-averaged box sampling (bounding box of corners if provided, else full frame)
  let x0 = 0;
  let y0 = 0;
  let x1 = width;
  let y1 = height;
  if (corners && corners.length === 4) {
    const xs = corners.map((p) => clamp01(p[0]) * width);
    const ys = corners.map((p) => clamp01(p[1]) * height);
    const bx0 = Math.min(...xs);
    const bx1 = Math.max(...xs);
    const by0 = Math.min(...ys);
    const by1 = Math.max(...ys);
    if (bx1 - bx0 >= 4 && by1 - by0 >= 4) {
      x0 = bx0;
      x1 = bx1;
      y0 = by0;
      y1 = by1;
    }
  }

  const spanW = x1 - x0;
  const spanH = y1 - y0;

  for (let gy = 0; gy < gridSize; gy++) {
    const cy0 = Math.floor(y0 + (gy / gridSize) * spanH);
    const cy1 = Math.max(cy0 + 1, Math.floor(y0 + ((gy + 1) / gridSize) * spanH));
    const stepY = Math.max(1, Math.floor((cy1 - cy0) / 4));
    for (let gx = 0; gx < gridSize; gx++) {
      const cx0 = Math.floor(x0 + (gx / gridSize) * spanW);
      const cx1 = Math.max(cx0 + 1, Math.floor(x0 + ((gx + 1) / gridSize) * spanW));
      const stepX = Math.max(1, Math.floor((cx1 - cx0) / 4));

      let sum = 0;
      let count = 0;
      for (let py = cy0; py < cy1; py += stepY) {
        for (let px = cx0; px < cx1; px += stepX) {
          sum += samplePixelLuma(px, py);
          count++;
        }
      }
      out[gy * gridSize + gx] = count > 0 ? sum / count : 0;
    }
  }
  return out;
}

/**
 * Exposure-invariant, board-scoped 16x16 fingerprint: warps directly inside the calibrated
 * 8x8 board quad via homography (when calibrated) with 3x3 area-averaged box sampling per
 * cell (ignoring table clutter & 1px edge noise) and subtracts mean luminance so phone
 * auto-exposure drift does not spuriously re-trigger VLM escalation or repeat speech.
 */
export function computeBoardFingerprint(
  imageData: ImageDataLike,
  corners?: BoardCorners | null,
  gridSize = 16
): Float32Array {
  const out = computeFrameFingerprint(imageData, gridSize, corners);
  const n = out.length;
  if (n === 0) return out;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += out[i];
  }
  const mean = sum / n;
  for (let i = 0; i < n; i++) {
    out[i] -= mean;
  }
  return out;
}

export function computeFingerprintDiff(a: Float32Array | null, b: Float32Array | null): number {
  if (!a || !b || a.length === 0 || a.length !== b.length) return 1;
  const n = a.length;
  const diffs = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(a[i] - b[i]);
    diffs[i] = d;
    sum += d;
  }
  const meanAbsDiff = sum / n;

  // Boost sensitivity to localized 2-square piece moves (~2-4% of board/frame area) while keeping
  // identical or mildly noisy frames well below the 0.015 same_frame threshold.
  const topK = Math.max(1, Math.min(4, Math.round(n * 0.02)));
  const topVals = new Float32Array(topK);
  for (let i = 0; i < n; i++) {
    const d = diffs[i];
    if (d <= topVals[topK - 1]) continue;
    let j = topK - 1;
    while (j > 0 && d > topVals[j - 1]) {
      topVals[j] = topVals[j - 1];
      j--;
    }
    topVals[j] = d;
  }
  let topSum = 0;
  for (let i = 0; i < topK; i++) {
    topSum += topVals[i];
  }
  const topKMeanAbsDiff = topSum / topK;

  return clamp01(Math.max(meanAbsDiff, topKMeanAbsDiff * 0.25));
}

export function computeMeanCornerShift(a: BoardCorners | null, b: BoardCorners | null): number {
  if (!a || !b) return 1;
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    sum += Math.hypot(a[i][0] - b[i][0], a[i][1] - b[i][1]);
  }
  return sum / 4;
}

/**
 * Detect whether the camera or physical board has shifted significantly relative to the
 * calibrated homography grid (e.g. bumped phone stand or slid roll-up mat).
 *
 * Distinguishes a real geometric shift from:
 * - Normal chess moves (2-4 changed squares; median rawGlobalDrift < 0.08)
 * - Hand occlusion (isHandPresent === true)
 * - Global exposure/lighting drift (diff rises mildly, but MobileNetV4 still recognizes
 *   the expected pieces inside their calibrated squares)
 */
export function detectCameraShiftFromObservation(
  obs: Pick<BoardObservation, 'isHandPresent' | 'diffScores' | 'probs' | 'rawGlobalDrift'>,
  currentFen: string
): boolean {
  if (obs.isHandPresent) return false;
  if (!obs.diffScores || obs.diffScores.length !== 64) return false;

  const rawDrift = obs.rawGlobalDrift ?? 0;
  let mildCount = 0;
  let highCount = 0;
  for (let i = 0; i < 64; i++) {
    const v = obs.diffScores[i] ?? 0;
    if (v >= 0.25) mildCount++;
    if (v >= 0.35) highCount++;
  }

  // When MobileNetV4 probabilities are present, verify that neural piece reads ALSO
  // disagree across many squares (ruling out global lighting/shadow drift where pieces
  // still sit cleanly inside their calibrated cells).
  if (obs.probs && obs.probs.length === 64) {
    if (rawDrift < 0.22) return false;
    if (highCount < 12 && mildCount < 20) return false;

    const probScores = computeObservationSquareChangeScores(
      { probs: obs.probs, diffScores: null },
      currentFen
    );
    if (!probScores) return false;
    let probDisagree = 0;
    for (let i = 0; i < 64; i++) {
      if (probScores[i] >= 0.55) probDisagree++;
    }
    return probDisagree >= 8;
  }

  // Classical-diff-only fallback: require stronger widespread structural shift
  return rawDrift >= 0.28 && highCount >= 16;
}

const VLM_CAMERA_SHIFT_PATTERNS: readonly RegExp[] = [
  /\bcamera_shifted\b/i,
  /\b(camera|view|frame|grid|overlay|board)\b.{0,40}\b(shift(?:ed|ing)?|moved|misalign(?:ed|ment)?|drifted|off[- ]?center|out of frame)\b/i,
  /\b(shift(?:ed|ing)?|misalign(?:ed|ment)?)\b.{0,40}\b(camera|grid|overlay|calibrat\w*|board)\b/i,
];

/**
 * Return true when a Cloud Vision response's `issues` or `suggestedHint` explicitly
 * reports that the camera or physical board shifted relative to the calibrated grid.
 */
export function isVlmCameraShiftReported(
  issues: readonly string[] | undefined,
  hint?: string | null
): boolean {
  const texts: string[] = [];
  if (Array.isArray(issues)) {
    for (const s of issues) {
      if (typeof s === 'string' && s.trim()) texts.push(s);
    }
  }
  if (typeof hint === 'string' && hint.trim()) {
    texts.push(hint);
  }
  for (const text of texts) {
    for (const rx of VLM_CAMERA_SHIFT_PATTERNS) {
      if (rx.test(text)) return true;
    }
  }
  return false;
}

/* ============================================================================
 * Local Checkerboard-Seam Corner Snap Refinement (Eliminates 1-3% VLM Jitter)
 * ========================================================================== */

function buildGrayscaleBuffer(imageData: ImageDataLike): Float32Array {
  const { data, width, height } = imageData;
  const gray = new Float32Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    gray[i] = (0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]) / 255;
  }
  return gray;
}

function sampleGrayBilinear(
  gray: Float32Array,
  width: number,
  height: number,
  x: number,
  y: number
): number {
  const cx = x < 0 ? 0 : x > width - 1 ? width - 1 : x;
  const cy = y < 0 ? 0 : y > height - 1 ? height - 1 : y;
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = x0 < width - 1 ? x0 + 1 : x0;
  const y1 = y0 < height - 1 ? y0 + 1 : y0;
  const fx = cx - x0;
  const fy = cy - y0;

  const v00 = gray[y0 * width + x0];
  const v10 = gray[y0 * width + x1];
  const v01 = gray[y1 * width + x0];
  const v11 = gray[y1 * width + x1];

  return (
    (1 - fx) * (1 - fy) * v00 +
    fx * (1 - fy) * v10 +
    (1 - fx) * fy * v01 +
    fx * fy * v11
  );
}

/**
 * Score how well candidate corners [a8, h8, h1, a1] align with the alternating
 * light/dark checkerboard seams of the 8x8 grid.
 *
 * Samples near square corners (offsets 0.17 and 0.83 along each square edge) so
 * chess pieces sitting in the center of squares barely affect seam polarity.
 */
function scoreCheckerboardAlignment(
  gray: Float32Array,
  width: number,
  height: number,
  corners: BoardCorners,
  priorCorners: BoardCorners,
  priorWeight: number
): number {
  if (!isConvexQuad(corners, 0.015)) return -Infinity;

  const srcBoard: [Point2D, Point2D, Point2D, Point2D] = [
    [0, 0],
    [8, 0],
    [8, 8],
    [0, 8],
  ];
  const dstImg: [Point2D, Point2D, Point2D, Point2D] = [
    [corners[0][0] * width, corners[0][1] * height],
    [corners[1][0] * width, corners[1][1] * height],
    [corners[2][0] * width, corners[2][1] * height],
    [corners[3][0] * width, corners[3][1] * height],
  ];

  let H;
  try {
    H = computeHomography(srcBoard, dstImg);
  } catch {
    return -Infinity;
  }

  const delta = 0.14;
  const offsets = [0.18, 0.82];
  let signedPolaritySum = 0;
  let totalSamples = 0;

  // 7 internal vertical grid lines (u = 1..7)
  for (let u = 1; u <= 7; u++) {
    for (let row = 0; row < 8; row++) {
      // Expected sign of (leftSquare - rightSquare): (row + (u-1)) even => left is light (+1)
      const expectedSign = (row + u - 1) % 2 === 0 ? 1 : -1;
      for (const off of offsets) {
        const v = row + off;
        const pLeft = applyHomography(H, [u - delta, v]);
        const pRight = applyHomography(H, [u + delta, v]);
        const diff =
          sampleGrayBilinear(gray, width, height, pLeft[0], pLeft[1]) -
          sampleGrayBilinear(gray, width, height, pRight[0], pRight[1]);
        // Soft-saturate each edge sample so a single high-contrast piece doesn't dominate
        signedPolaritySum += expectedSign * Math.tanh(diff * 6.5);
        totalSamples++;
      }
    }
  }

  // 7 internal horizontal grid lines (v = 1..7)
  for (let v = 1; v <= 7; v++) {
    for (let col = 0; col < 8; col++) {
      // Expected sign of (topSquare - bottomSquare): ((v-1) + col) even => top is light (+1)
      const expectedSign = (v - 1 + col) % 2 === 0 ? 1 : -1;
      for (const off of offsets) {
        const u = col + off;
        const pTop = applyHomography(H, [u, v - delta]);
        const pBot = applyHomography(H, [u, v + delta]);
        const diff =
          sampleGrayBilinear(gray, width, height, pTop[0], pTop[1]) -
          sampleGrayBilinear(gray, width, height, pBot[0], pBot[1]);
        signedPolaritySum += expectedSign * Math.tanh(diff * 6.5);
        totalSamples++;
      }
    }
  }

  // Absolute polarity alignment handles both standard (a8 light) and inverted contrast boards
  const checkerboardScore = Math.abs(signedPolaritySum) / Math.max(1, totalSamples);

  // Outer border edge bonus (playing squares meet rim at u = 0, 8 and v = 0, 8)
  let borderEdgeSum = 0;
  let borderCount = 0;
  const borderDelta = 0.16;
  for (let i = 0; i < 8; i++) {
    const mid = i + 0.5;
    const pairs: [Point2D, Point2D][] = [
      [
        [borderDelta, mid],
        [-borderDelta, mid],
      ],
      [
        [8 - borderDelta, mid],
        [8 + borderDelta, mid],
      ],
      [
        [mid, borderDelta],
        [mid, -borderDelta],
      ],
      [
        [mid, 8 - borderDelta],
        [mid, 8 + borderDelta],
      ],
    ];
    for (const [inside, outside] of pairs) {
      const pi = applyHomography(H, inside);
      const po = applyHomography(H, outside);
      const d = Math.abs(
        sampleGrayBilinear(gray, width, height, pi[0], pi[1]) -
          sampleGrayBilinear(gray, width, height, po[0], po[1])
      );
      borderEdgeSum += Math.tanh(d * 4.5);
      borderCount++;
    }
  }
  const borderScore = borderEdgeSum / Math.max(1, borderCount);

  // Gentle quadratic penalty keeping refined corners close to the semantic VLM prediction
  let shiftSqSum = 0;
  for (let i = 0; i < 4; i++) {
    const dx = corners[i][0] - priorCorners[i][0];
    const dy = corners[i][1] - priorCorners[i][1];
    shiftSqSum += dx * dx + dy * dy;
  }
  const priorPenalty = priorWeight * Math.sqrt(shiftSqSum / 4) * 10;

  return checkerboardScore + 0.18 * borderScore - priorPenalty;
}

const REFINEMENT_DIRS: ReadonlyArray<[number, number]> = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
  [0.707, 0.707],
  [-0.707, 0.707],
  [0.707, -0.707],
  [-0.707, -0.707],
];

function runLocalCoordinateDescent(
  gray: Float32Array,
  width: number,
  height: number,
  seedCorners: BoardCorners,
  anchorCorners: BoardCorners,
  maxShift: number,
  priorWeight: number
): { corners: BoardCorners; score: number } {
  let best: BoardCorners = [
    [seedCorners[0][0], seedCorners[0][1]],
    [seedCorners[1][0], seedCorners[1][1]],
    [seedCorners[2][0], seedCorners[2][1]],
    [seedCorners[3][0], seedCorners[3][1]],
  ];

  let bestScore = scoreCheckerboardAlignment(gray, width, height, best, anchorCorners, priorWeight);
  const stepSizes = [maxShift * 0.48, maxShift * 0.22, maxShift * 0.09];

  for (const step of stepSizes) {
    if (step < 1e-4) continue;
    // 2 sweeps per scale so coupled corner adjustments settle cleanly
    for (let sweep = 0; sweep < 2; sweep++) {
      let sweepImproved = false;

      // Global translation sweep first (handles uniform VLM offset)
      for (const [dx, dy] of REFINEMENT_DIRS.slice(0, 4)) {
        const candidate: BoardCorners = best.map(([x, y], i) => {
          const nx = clamp01(x + dx * step);
          const ny = clamp01(y + dy * step);
          const distFromAnchor = Math.hypot(nx - anchorCorners[i][0], ny - anchorCorners[i][1]);
          if (distFromAnchor > maxShift) return [x, y] as NormalizedPoint;
          return [nx, ny] as NormalizedPoint;
        }) as BoardCorners;
        const sc = scoreCheckerboardAlignment(
          gray,
          width,
          height,
          candidate,
          anchorCorners,
          priorWeight
        );
        if (sc > bestScore + 1e-4) {
          bestScore = sc;
          best = candidate;
          sweepImproved = true;
        }
      }

      // Per-corner refinement
      for (let cornerIdx = 0; cornerIdx < 4; cornerIdx++) {
        let localBestPt = best[cornerIdx];
        for (const [dx, dy] of REFINEMENT_DIRS) {
          const nx = clamp01(best[cornerIdx][0] + dx * step);
          const ny = clamp01(best[cornerIdx][1] + dy * step);
          if (
            Math.hypot(nx - anchorCorners[cornerIdx][0], ny - anchorCorners[cornerIdx][1]) >
            maxShift
          ) {
            continue;
          }
          const candidate: BoardCorners = [best[0], best[1], best[2], best[3]];
          candidate[cornerIdx] = [nx, ny];
          const sc = scoreCheckerboardAlignment(
            gray,
            width,
            height,
            candidate,
            anchorCorners,
            priorWeight
          );
          if (sc > bestScore + 1e-4) {
            bestScore = sc;
            localBestPt = [nx, ny];
            sweepImproved = true;
          }
        }
        best[cornerIdx] = localBestPt;
      }

      if (!sweepImproved) break;
    }
  }

  return { corners: best, score: bestScore };
}

/**
 * Coarse-to-fine projective corner refinement that snaps slightly noisy VLM corners
 * (~1-3% jitter) cleanly onto the exact 8x8 checkerboard playing-grid seams, and
 * automatically runs a projective edge-vector rescue sweep if one occluded far corner
 * was missed by 1-2 squares (causing poor checkerboard seam alignment < 0.50).
 */
export function refineBoardCornersLocally(
  imageData: ImageDataLike,
  rawCorners: BoardCorners,
  options?: CornerRefinementOptions
): CornerRefinementResult {
  const priorWeight = options?.priorWeight ?? 0.12;

  if (
    imageData.width < 32 ||
    imageData.height < 32 ||
    !isConvexQuad(rawCorners, 0.015)
  ) {
    return {
      corners: rawCorners,
      improved: false,
      initialScore: 0,
      finalScore: 0,
      meanShift: 0,
    };
  }

  // Scale search radius & step sizes proportionally to the board's actual span
  // so narrow oblique/side-view boards never jump across a full rank/file.
  const xs = rawCorners.map((p) => p[0]);
  const ys = rawCorners.map((p) => p[1]);
  const minSpan = Math.max(
    0.05,
    Math.min(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys))
  );
  const maxShift = Math.min(options?.maxShift ?? 0.028, Math.max(0.008, minSpan * 0.12));

  const gray = buildGrayscaleBuffer(imageData);
  const { width, height } = imageData;

  const initialScore = scoreCheckerboardAlignment(
    gray,
    width,
    height,
    rawCorners,
    rawCorners,
    priorWeight
  );

  let { corners: best, score: bestScore } = runLocalCoordinateDescent(
    gray,
    width,
    height,
    rawCorners,
    rawCorners,
    maxShift,
    priorWeight
  );

  // Projective edge-vector rescue sweep: if the raw VLM corners start badly misaligned (< 0.45)
  // or local refinement still leaves sub-par alignment (< 0.65), one far corner (e.g. occluded
  // a8/a1 behind tall pieces) was likely placed 1-2 squares inside the board. Probe shifts along
  // each corner's two adjacent quad edge vectors in half-square increments to escape wrong
  // periodic local minima (such as a 7x8 alias).
  const initialRawScore = scoreCheckerboardAlignment(gray, width, height, rawCorners, rawCorners, 0);
  const baselineRawScore = scoreCheckerboardAlignment(gray, width, height, best, best, 0);
  if (initialRawScore < 0.45 || baselineRawScore < 0.65) {
    const kSteps = [-1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5];
    let bestRescueSeed: BoardCorners | null = null;
    let bestRescueSeedScore = baselineRawScore;

    for (let i = 0; i < 4; i++) {
      const prev = rawCorners[(i + 3) % 4];
      const next = rawCorners[(i + 1) % 4];
      const curr = rawCorners[i];
      const e1x = curr[0] - prev[0];
      const e1y = curr[1] - prev[1];
      const e2x = curr[0] - next[0];
      const e2y = curr[1] - next[1];

      for (const k1 of kSteps) {
        for (const k2 of kSteps) {
          if (k1 === 0 && k2 === 0) continue;
          if (Math.abs(k1) + Math.abs(k2) > 3) continue;
          const nx = clamp01(curr[0] + (k1 / 8) * e1x + (k2 / 8) * e2x);
          const ny = clamp01(curr[1] + (k1 / 8) * e1y + (k2 / 8) * e2y);
          const candidate: BoardCorners = [
            rawCorners[0],
            rawCorners[1],
            rawCorners[2],
            rawCorners[3],
          ];
          candidate[i] = [nx, ny];
          const sc = scoreCheckerboardAlignment(gray, width, height, candidate, rawCorners, 0.02);
          if (sc > bestRescueSeedScore) {
            bestRescueSeedScore = sc;
            bestRescueSeed = candidate;
          }
        }
      }
    }

    if (bestRescueSeed) {
      const seedRawScore = scoreCheckerboardAlignment(
        gray,
        width,
        height,
        bestRescueSeed,
        bestRescueSeed,
        0
      );
      if (seedRawScore >= baselineRawScore + 0.15 && seedRawScore >= 0.45) {
        const rescueMaxShift = Math.min(0.04, Math.max(0.012, minSpan * 0.16));
        const rescued = runLocalCoordinateDescent(
          gray,
          width,
          height,
          bestRescueSeed,
          bestRescueSeed,
          rescueMaxShift,
          0.04
        );
        const rescuedRawScore = scoreCheckerboardAlignment(
          gray,
          width,
          height,
          rescued.corners,
          rescued.corners,
          0
        );
        if (rescuedRawScore >= baselineRawScore + 0.2 && rescuedRawScore >= 0.55) {
          best = rescued.corners;
          bestScore = rescuedRawScore;
        }
      }
    }
  }

  const meanShift = computeMeanCornerShift(rawCorners, best);
  const improved = bestScore > initialScore + 0.004 && meanShift > 1e-4;

  return {
    corners: improved ? best : rawCorners,
    improved,
    initialScore,
    finalScore: improved ? bestScore : initialScore,
    meanShift: improved ? meanShift : 0,
  };
}

/* ============================================================================
 * Deterministic FEN Placement Comparison (Physical vs Authoritative Game State)
 * ========================================================================== */

function diffPlacementClasses(expectedFen: string, observedPlacement: string): VlmDiscrepancy[] {
  const expectedClasses = fenToBoardClasses(expectedFen);
  const observedClasses = fenToBoardClasses(`${observedPlacement} w - - 0 1`);
  const diffs: VlmDiscrepancy[] = [];
  for (let sq = 0; sq < 64; sq++) {
    if (expectedClasses[sq] !== observedClasses[sq]) {
      diffs.push({
        square: indexToSquare(sq),
        expected: PIECE_CLASSES[expectedClasses[sq]],
        observed: PIECE_CLASSES[observedClasses[sq]],
      });
    }
  }
  return diffs;
}

export interface PieceConservationResult {
  valid: boolean;
  reason: string | null;
}

/**
 * Verify physical piece-count conservation between `expectedFen` and `observedPlacement`.
 * Neither side can lose/duplicate its king, gain total pieces, gain pawns, or gain more
 * non-pawn pieces (Q/R/B/N) than the number of pawns dropped on that side.
 */
export function checkVlmPieceConservation(
  expectedFen: string,
  observedPlacement: string
): PieceConservationResult {
  if (!isValidFenPlacement(observedPlacement)) {
    return { valid: false, reason: 'Invalid 8×8 board FEN placement.' };
  }
  const expClasses = fenToBoardClasses(expectedFen);
  const obsClasses = fenToBoardClasses(observedPlacement);

  const expCounts = new Array<number>(PIECE_CLASSES.length).fill(0);
  const obsCounts = new Array<number>(PIECE_CLASSES.length).fill(0);
  for (let sq = 0; sq < 64; sq++) {
    expCounts[expClasses[sq] ?? 0]++;
    obsCounts[obsClasses[sq] ?? 0]++;
  }

  const checkSide = (sideName: 'White' | 'Black', pawnIdx: number, kingIdx: number): string | null => {
    if (obsCounts[kingIdx] !== 1) {
      return `${sideName} king count is ${obsCounts[kingIdx]} (expected 1).`;
    }
    let expTotal = 0;
    let obsTotal = 0;
    for (let i = pawnIdx; i <= kingIdx; i++) {
      expTotal += expCounts[i];
      obsTotal += obsCounts[i];
    }
    if (obsTotal > expTotal) {
      return `${sideName} piece count increased (${obsTotal} > ${expTotal}), indicating a phantom or double-counted piece.`;
    }
    if (obsCounts[pawnIdx] > expCounts[pawnIdx]) {
      return `${sideName} pawn count increased (${obsCounts[pawnIdx]} > ${expCounts[pawnIdx]}).`;
    }
    const pawnDrops = Math.max(0, expCounts[pawnIdx] - obsCounts[pawnIdx]);
    let excessPromotions = 0;
    for (let i = pawnIdx + 1; i < kingIdx; i++) {
      if (obsCounts[i] > expCounts[i]) {
        excessPromotions += obsCounts[i] - expCounts[i];
      }
    }
    if (excessPromotions > pawnDrops) {
      return `${sideName} gained ${excessPromotions} non-pawn piece(s) with only ${pawnDrops} pawn drop(s).`;
    }
    return null;
  };

  const whiteViolation = checkSide('White', 1, 6);
  if (whiteViolation) return { valid: false, reason: whiteViolation };
  const blackViolation = checkSide('Black', 7, 12);
  if (blackViolation) return { valid: false, reason: blackViolation };
  return { valid: true, reason: null };
}

function isOccludedBystanderDiscrepancy(
  expectedFen: string,
  d: VlmDiscrepancy,
  perspectiveBleedDir?: readonly [number, number] | null
): boolean {
  if (!perspectiveBleedDir) return false;
  if (d.observed !== 'Empty' || d.expected === 'Empty') return false;
  return isSquareOccludedByTallerPiece(expectedFen, d.square, perspectiveBleedDir);
}

/**
 * Returns true when the latest camera observation already shows a clear physical change
 * OUTSIDE the opponent move's footprint (e.g. player already executed their reply like `5. e4`
 * before tapping "I Placed It"), so manual confirmation does not poison the pre-reply BEFORE baseline.
 */
export function doesObservationShowExtraChangeBeyondOpponent(
  obs: Pick<BoardObservation, 'diffScores' | 'probs' | 'perspectiveBleedDir'> | null | undefined,
  opponentMove: MoveDetail
): boolean {
  if (!obs) return false;

  if (
    hasUnexplainedExtraBoardChange(opponentMove, obs.diffScores, obs.perspectiveBleedDir, {
      probs: obs.probs,
      referenceFenAfter: opponentMove.fenAfter,
    })
  ) {
    return true;
  }

  // Also check on-device neural probabilities against opponentMove.fenAfter in case diffScores
  // were already stale or unavailable: require >= 2 non-occluded disagreeing squares (counting
  // a player recapture on opponentMove.to so direct recaptures like 4...dxc4 5.Nxc4 yield 2
  // squares), OR 1 disagreeing square corroborated by local diff >= 0.25. Avoids false triggers
  // on a single noisy oblique square.
  if (obs.probs && obs.probs.length === 64) {
    const expectedClasses = fenToBoardClasses(opponentMove.fenAfter);
    const oppToIdx = squareToIndex(opponentMove.to);
    const oppSkipSquares = new Set<number>(opponentMove.changedSquares);
    oppSkipSquares.add(squareToIndex(opponentMove.from));
    oppSkipSquares.delete(oppToIdx);
    const replyIsWhite = opponentMove.color === 'b';

    let disagreeCount = 0;
    let hasCorroboratedDisagree = false;

    for (let sq = 0; sq < 64; sq++) {
      if (oppSkipSquares.has(sq)) continue;
      const row = obs.probs[sq];
      if (!row) continue;
      const expCls = expectedClasses[sq] ?? 0;
      const expProb = row[expCls] ?? 0;
      let topCls = 0;
      let topProb = -1;
      for (let c = 0; c < row.length; c++) {
        if ((row[c] ?? 0) > topProb) {
          topProb = row[c] ?? 0;
          topCls = c;
        }
      }
      if (topCls === expCls || topProb < 0.78 || expProb >= 0.15) continue;

      if (sq === oppToIdx) {
        // Only count opponentMove.to if neural sees a piece of the REPLYING side's color
        // (direct recapture such as 5.Nxc4), NOT empty/occlusion or opponent's own piece.
        const isReplyColorPiece = replyIsWhite
          ? topCls >= PieceClassIndex.wP && topCls <= PieceClassIndex.wK
          : topCls >= PieceClassIndex.bP && topCls <= PieceClassIndex.bK;
        if (!isReplyColorPiece) continue;
      } else {
        const sqName = indexToSquare(sq);
        if (
          topCls === PieceClassIndex.Empty &&
          expCls !== PieceClassIndex.Empty &&
          isSquareOccludedByTallerPiece(opponentMove.fenAfter, sqName, obs.perspectiveBleedDir)
        ) {
          continue;
        }
      }

      disagreeCount++;
      if (
        sq !== oppToIdx &&
        obs.diffScores &&
        obs.diffScores.length === 64 &&
        (obs.diffScores[sq] ?? 0) >= 0.25
      ) {
        hasCorroboratedDisagree = true;
      }
      if (disagreeCount >= 2 || hasCorroboratedDisagree) {
        return true;
      }
    }
  }

  return false;
}

/**
 * Compare a VLM-read physical board placement against the authoritative game FEN,
 * any pending opponent move awaiting physical placement, and current legal moves.
 */
export function compareVlmPlacementWithGame(
  observedPlacement: string | null | undefined,
  currentFen: string,
  pendingOpponentMove?: MoveDetail | null,
  options?: { perspectiveBleedDir?: readonly [number, number] | null }
): VlmSyncComparison {
  if (!observedPlacement || !isValidFenPlacement(observedPlacement)) {
    return {
      kind: 'no_fen',
      discrepancies: [],
      matchedLegalMove: null,
      hint: 'Could not read a valid 8×8 board position from the camera frame.',
    };
  }

  const bleedDir = options?.perspectiveBleedDir ?? null;

  // 1. Check if physical board matches the expected post-opponent-move position!
  if (pendingOpponentMove) {
    const oppDiffs = diffPlacementClasses(pendingOpponentMove.fenAfter, observedPlacement);
    if (oppDiffs.length === 0) {
      return {
        kind: 'matched_opponent_move',
        discrepancies: [],
        matchedLegalMove: pendingOpponentMove,
        hint: `Verified opponent move ${pendingOpponentMove.san} (${pendingOpponentMove.from} → ${pendingOpponentMove.to}) on the board.`,
      };
    }

    // 1b. Fast play: check if physical board already shows opponent's move PLUS one legal player reply
    const replies = enumerateLegalMoves(pendingOpponentMove.fenAfter);
    for (const reply of replies) {
      const replyDiffs = diffPlacementClasses(reply.fenAfter, observedPlacement);
      if (replyDiffs.length === 0) {
        return {
          kind: 'matched_opponent_and_player_move',
          discrepancies: [],
          matchedLegalMove: reply,
          hint: `Verified opponent's ${pendingOpponentMove.san} and your reply ${reply.san} (${reply.from} → ${reply.to}).`,
        };
      }
    }

    if (bleedDir) {
      // 1c. Occlusion-tolerant opponent-only match: opponent's destination itself (e.g. 4...dxc4
      // hidden behind Nc3) OR a static bystander square (e.g. c4 during a later 5...Nf6 or 6...O-O)
      // is hidden behind a substantially taller foreground piece while opponent's origin cleanly vacated.
      const isCastleOpp =
        pendingOpponentMove.flags.includes('k') || pendingOpponentMove.flags.includes('q');
      if (
        oppDiffs.length === 1 &&
        oppDiffs[0].square !== pendingOpponentMove.from &&
        (!isCastleOpp ||
          !pendingOpponentMove.changedSquares.includes(squareToIndex(oppDiffs[0].square))) &&
        isOccludedBystanderDiscrepancy(pendingOpponentMove.fenAfter, oppDiffs[0], bleedDir)
      ) {
        return {
          kind: 'matched_opponent_move',
          discrepancies: [],
          matchedLegalMove: pendingOpponentMove,
          hint: `Verified opponent move ${pendingOpponentMove.san} (${pendingOpponentMove.from} → ${pendingOpponentMove.to}) on the board.`,
        };
      }

      // 1d. Occlusion-tolerant combo match: opponent's destination or a static bystander was occluded
      // behind a substantially taller foreground piece while opponent's origin vacated AND a unique
      // legal player reply matches with 0 discrepancies on any of its own changedSquares.
      const occludedReplyMatches: MoveDetail[] = [];
      for (const reply of replies) {
        const replyDiffs = diffPlacementClasses(reply.fenAfter, observedPlacement);
        if (
          replyDiffs.length === 1 &&
          !reply.changedSquares.includes(squareToIndex(replyDiffs[0].square)) &&
          replyDiffs[0].square !== pendingOpponentMove.from &&
          isOccludedBystanderDiscrepancy(reply.fenAfter, replyDiffs[0], bleedDir)
        ) {
          occludedReplyMatches.push(reply);
        }
      }
      if (occludedReplyMatches.length === 1) {
        const reply = occludedReplyMatches[0];
        return {
          kind: 'matched_opponent_and_player_move',
          discrepancies: [],
          matchedLegalMove: reply,
          hint: `Verified opponent's ${pendingOpponentMove.san} and your reply ${reply.san} (${reply.from} → ${reply.to}).`,
        };
      }
    }
  }

  // 2. Check if physical board matches current authoritative FEN (tolerating at most 1 occluded
  //    bystander behind a substantially taller foreground piece, both during YOUR_TURN and while
  //    awaiting a pending opponent move so static occluded pawns never trigger false mismatches).
  const currDiffs = diffPlacementClasses(currentFen, observedPlacement);
  if (
    currDiffs.length === 0 ||
    (bleedDir &&
      currDiffs.length === 1 &&
      isOccludedBystanderDiscrepancy(currentFen, currDiffs[0], bleedDir))
  ) {
    return {
      kind: 'matched_current',
      discrepancies: [],
      matchedLegalMove: null,
      hint: pendingOpponentMove
        ? `Board still shows position before opponent's ${pendingOpponentMove.san} (${pendingOpponentMove.from} → ${pendingOpponentMove.to}).`
        : 'Physical board matches the current game position.',
    };
  }

  // 3. If no opponent placement is pending, check if physical board matches a legal move from currentFen
  if (!pendingOpponentMove) {
    const legal = enumerateLegalMoves(currentFen);
    for (const move of legal) {
      const moveDiffs = diffPlacementClasses(move.fenAfter, observedPlacement);
      if (moveDiffs.length === 0) {
        return {
          kind: 'matched_legal_move',
          discrepancies: currDiffs,
          matchedLegalMove: move,
          hint: `Detected unsubmitted legal move ${move.san} (${move.from} → ${move.to}) on the board.`,
        };
      }
    }

    // 3b. Occlusion-tolerant legal move match: if a single bystander square outside the move's own
    // changedSquares is physically hidden behind a substantially taller foreground piece (e.g. bP
    // on c4 behind wN on c3) while a UNIQUE legal move (e.g. 5. e4) matches cleanly, accept it!
    if (bleedDir) {
      const occludedMoveMatches: MoveDetail[] = [];
      for (const move of legal) {
        const moveDiffs = diffPlacementClasses(move.fenAfter, observedPlacement);
        if (
          moveDiffs.length === 1 &&
          !move.changedSquares.includes(squareToIndex(moveDiffs[0].square)) &&
          isOccludedBystanderDiscrepancy(move.fenAfter, moveDiffs[0], bleedDir)
        ) {
          occludedMoveMatches.push(move);
        }
      }
      if (occludedMoveMatches.length === 1) {
        const move = occludedMoveMatches[0];
        return {
          kind: 'matched_legal_move',
          discrepancies: currDiffs,
          matchedLegalMove: move,
          hint: `Detected unsubmitted legal move ${move.san} (${move.from} → ${move.to}) on the board.`,
        };
      }
    }
  }

  // 4. Genuine mismatch — always format piece names in plain English (never raw wP/bN codes)
  const conservation = checkVlmPieceConservation(currentFen, observedPlacement);
  const targetDiffs = pendingOpponentMove
    ? diffPlacementClasses(pendingOpponentMove.fenAfter, observedPlacement)
    : currDiffs;
  const sqList = targetDiffs
    .slice(0, 4)
    .map(
      (d) =>
        `${d.square} (expected ${spokenPieceClass(d.expected)}, saw ${spokenPieceClass(d.observed)})`
    )
    .join(', ');

  return {
    kind: 'mismatch',
    discrepancies: targetDiffs,
    matchedLegalMove: null,
    conservationViolation: conservation.valid ? null : conservation.reason,
    hint:
      targetDiffs.length > 0
        ? `Board differs on ${targetDiffs.length} square${targetDiffs.length === 1 ? '' : 's'}: ${sqList}.`
        : 'Physical board does not match expected position.',
  };
}

const PIECE_LABEL_SPOKEN: Record<string, string> = {
  wP: 'white pawn',
  wN: 'white knight',
  wB: 'white bishop',
  wR: 'white rook',
  wQ: 'white queen',
  wK: 'white king',
  bP: 'black pawn',
  bN: 'black knight',
  bB: 'black bishop',
  bR: 'black rook',
  bQ: 'black queen',
  bK: 'black king',
  Empty: 'empty square',
};

export function spokenPieceClass(label: string): string {
  return PIECE_LABEL_SPOKEN[label] ?? label;
}

function rotateFenPlacement180(placement: string): string | null {
  if (!isValidFenPlacement(placement)) return null;
  return placement
    .trim()
    .split('/')
    .reverse()
    .map((rank) => rank.split('').reverse().join(''))
    .join('/');
}

function squareDistSq(a: string, b: string): number {
  const ia = squareToIndex(a);
  const ib = squareToIndex(b);
  const df = (ia & 7) - (ib & 7);
  const dr = (ia >> 3) - (ib >> 3);
  return df * df + dr * dr;
}

/**
 * Turn raw per-square board discrepancies into concise, natural spoken instructions
 * by pairing direct piece swaps (e.g. swapped king/queen or bishop/knight) and
 * misplaced pieces (e.g. pawn on c3 instead of c2, or stray pawns on d5/e6).
 */
export function formatBoardSetupMismatchHint(
  discrepancies: readonly VlmDiscrepancy[],
  observedPlacement?: string | null,
  expectedFen?: string | null
): string {
  if (discrepancies.length === 0) {
    return 'Board setup looks correct.';
  }

  if (observedPlacement && expectedFen && discrepancies.length >= 8) {
    const rotated = rotateFenPlacement180(observedPlacement);
    if (rotated && diffPlacementClasses(expectedFen, rotated).length <= 2) {
      return 'Check board setup. Board appears rotated 180 degrees. Make sure White is on ranks 1 and 2.';
    }
  }

  if (discrepancies.length > 8) {
    return `Check board setup. ${discrepancies.length} squares do not match the starting position. Please reset the pieces.`;
  }

  const used = new Set<number>();
  const actions: string[] = [];

  // 1. Pair direct swaps (A expects X saw Y, B expects Y saw X)
  for (let i = 0; i < discrepancies.length; i++) {
    if (used.has(i)) continue;
    const a = discrepancies[i];
    if (a.expected === 'Empty' || a.observed === 'Empty') continue;
    for (let j = i + 1; j < discrepancies.length; j++) {
      if (used.has(j)) continue;
      const b = discrepancies[j];
      if (a.expected === b.observed && b.expected === a.observed) {
        used.add(i);
        used.add(j);
        actions.push(
          `Swap ${spokenPieceClass(a.observed)} on ${a.square} and ${spokenPieceClass(b.observed)} on ${b.square}`
        );
        break;
      }
    }
  }

  // 2. Pair misplaced pieces (extra piece of type X on B + missing X on A, nearest first)
  const missingIndices: number[] = [];
  const extraIndices: number[] = [];
  for (let i = 0; i < discrepancies.length; i++) {
    if (used.has(i)) continue;
    const d = discrepancies[i];
    if (d.observed === 'Empty' && d.expected !== 'Empty') missingIndices.push(i);
    else if (d.expected === 'Empty' && d.observed !== 'Empty') extraIndices.push(i);
  }

  for (const eIdx of extraIndices) {
    if (used.has(eIdx)) continue;
    const extra = discrepancies[eIdx];
    let bestMIdx = -1;
    let bestDist = Infinity;
    for (const mIdx of missingIndices) {
      if (used.has(mIdx)) continue;
      const missing = discrepancies[mIdx];
      if (missing.expected !== extra.observed) continue;
      const dist = squareDistSq(extra.square, missing.square);
      if (dist < bestDist) {
        bestDist = dist;
        bestMIdx = mIdx;
      }
    }
    if (bestMIdx >= 0) {
      used.add(eIdx);
      used.add(bestMIdx);
      const missing = discrepancies[bestMIdx];
      actions.push(
        `Move ${spokenPieceClass(extra.observed)} from ${extra.square} to ${missing.square}`
      );
    }
  }

  // 3. Remaining unpaired discrepancies
  for (let i = 0; i < discrepancies.length; i++) {
    if (used.has(i)) continue;
    const d = discrepancies[i];
    if (d.expected === 'Empty') {
      actions.push(`Remove ${spokenPieceClass(d.observed)} on ${d.square}`);
    } else if (d.observed === 'Empty') {
      actions.push(`Place ${spokenPieceClass(d.expected)} on ${d.square}`);
    } else {
      actions.push(
        `Put ${spokenPieceClass(d.expected)} on ${d.square} instead of ${spokenPieceClass(d.observed)}`
      );
    }
  }

  const shown = actions.slice(0, 3);
  const suffix = actions.length > 3 ? `. And check ${actions.length - 3} more.` : '.';
  return `Check board setup. ${shown.join('. ')}${suffix}`;
}

export interface StartBoardSetupEvaluation {
  status: 'ok' | 'mismatch' | 'unreadable';
  hint: string | null;
  discrepancies: VlmDiscrepancy[];
  alreadyMoved: boolean;
  matchKind?: VlmSyncMatchKind;
  matchedMove?: MoveDetail | null;
  conservationViolation?: string | null;
}

/**
 * Evaluate a VLM board inventory (`resync`) captured right after game start against
 * the starting/resumed position `expectedFen` (tolerating a player or opponent who already
 * executed a valid opening move while the scan was in flight).
 */
export function evaluateStartBoardSetup(
  observedPlacement: string | null | undefined,
  expectedFen: string,
  pendingOpponentMove?: MoveDetail | null,
  options?: { allowAlreadyMoved?: boolean }
): StartBoardSetupEvaluation {
  const allowAlreadyMoved = options?.allowAlreadyMoved ?? true;
  if (!observedPlacement || !isValidFenPlacement(observedPlacement)) {
    return {
      status: 'unreadable',
      hint: null,
      discrepancies: [],
      alreadyMoved: false,
      matchKind: 'no_fen',
      matchedMove: null,
    };
  }

  // Check exact starting position FIRST so a pending opponent opening move (when playing Black)
  // doesn't falsely flag the unplayed opening move as a setup mismatch.
  const baseCmp = compareVlmPlacementWithGame(observedPlacement, expectedFen, null);
  if (baseCmp.kind === 'matched_current') {
    return {
      status: 'ok',
      hint: 'Board setup verified.',
      discrepancies: [],
      alreadyMoved: false,
      matchKind: 'matched_current',
      matchedMove: null,
    };
  }

  // Only accept an already-played opening move AFTER the game has started (`allowAlreadyMoved: true`).
  // During pre-game verification (IDLE), a board with d2-d4 or e2-e4 already played is a setup mismatch
  // and must block game/clock launch until reset to the starting position.
  if (allowAlreadyMoved) {
    // If playing Black and user already placed White's opening move (or opening + reply), setup is valid
    if (pendingOpponentMove) {
      const oppCmp = compareVlmPlacementWithGame(
        observedPlacement,
        expectedFen,
        pendingOpponentMove
      );
      if (
        oppCmp.kind === 'matched_opponent_move' ||
        oppCmp.kind === 'matched_opponent_and_player_move'
      ) {
        return {
          status: 'ok',
          hint: null,
          discrepancies: [],
          alreadyMoved: true,
          matchKind: oppCmp.kind,
          matchedMove: oppCmp.matchedLegalMove,
        };
      }
    } else if (baseCmp.kind === 'matched_legal_move') {
      return {
        status: 'ok',
        hint: null,
        discrepancies: [],
        alreadyMoved: true,
        matchKind: 'matched_legal_move',
        matchedMove: baseCmp.matchedLegalMove,
      };
    }
  }

  if (baseCmp.conservationViolation) {
    return {
      status: 'unreadable',
      hint: `Discarded impossible cloud board read (${baseCmp.conservationViolation}).`,
      discrepancies: [],
      alreadyMoved: false,
      matchKind: 'no_fen',
      matchedMove: null,
      conservationViolation: baseCmp.conservationViolation,
    };
  }

  return {
    status: 'mismatch',
    hint: formatBoardSetupMismatchHint(baseCmp.discrepancies, observedPlacement, expectedFen),
    discrepancies: baseCmp.discrepancies,
    alreadyMoved: false,
    matchKind: 'mismatch',
    matchedMove: null,
  };
}

export interface LocalBoardSetupCheckResult {
  passed: boolean;
  /** Short machine-readable reason why local check passed or escalated to cloud. */
  reason: string;
  flaggedSquares: string[];
  severeMismatchCount: number;
  severeDiscrepancies: VlmDiscrepancy[];
  meanConfidence: number;
  minEmptyProb: number;
  minOccupiedProb: number;
}

/**
 * Fast on-device (~0ms) starting-board verification using MobileNetV4's 64x13 square probabilities.
 * Passes ONLY when every single empty square and occupied square matches `expectedFen` with high
 * confidence — otherwise returns a concise diagnostic reason for escalating to the cloud VLM.
 */
export function verifyBoardSetupLocally(
  probs: readonly (readonly number[] | Float32Array)[] | Float32Array | readonly number[] | null | undefined,
  expectedFen: string,
  options?: {
    minEmptyProb?: number;
    minOccupiedProb?: number;
    minMeanProb?: number;
  }
): LocalBoardSetupCheckResult {
  const numClasses = PIECE_CLASSES.length;
  const is2D =
    Array.isArray(probs) &&
    probs.length === 64 &&
    probs[0] !== undefined &&
    typeof probs[0] !== 'number' &&
    probs[0].length === numClasses;
  const isFlat =
    !is2D &&
    Boolean(probs) &&
    probs!.length === 64 * numClasses &&
    typeof (probs as readonly number[])[0] === 'number';

  if (!probs || (!is2D && !isFlat)) {
    return {
      passed: false,
      reason: 'neural_not_ready',
      flaggedSquares: [],
      severeMismatchCount: 0,
      severeDiscrepancies: [],
      meanConfidence: 0,
      minEmptyProb: 0,
      minOccupiedProb: 0,
    };
  }

  const getProb = (sq: number, cls: number): number => {
    if (is2D) {
      const row = (probs as readonly (readonly number[] | Float32Array)[])[sq];
      return row?.[cls] ?? 0;
    }
    return (probs as Float32Array | readonly number[])[sq * numClasses + cls] ?? 0;
  };

  const minEmptyThreshold = options?.minEmptyProb ?? 0.72;
  const minOccupiedThreshold = options?.minOccupiedProb ?? 0.52;
  const minMeanThreshold = options?.minMeanProb ?? 0.8;

  const expectedClasses = fenToBoardClasses(expectedFen);
  const flaggedSquares: string[] = [];
  const severeDiscrepancies: VlmDiscrepancy[] = [];
  let sumExpectedProb = 0;
  let minEmptyProb = 1;
  let minOccupiedProb = 1;
  let worstLowConfSquare: string | null = null;
  let worstLowConfProb = 1;

  for (let sq = 0; sq < 64; sq++) {
    const expectedIdx = expectedClasses[sq];
    if (expectedIdx === undefined || expectedIdx < 0 || expectedIdx >= numClasses) continue;

    let topIdx = 0;
    let topProb = -1;
    for (let c = 0; c < numClasses; c++) {
      const p = getProb(sq, c);
      if (p > topProb) {
        topProb = p;
        topIdx = c;
      }
    }

    const expectedProb = getProb(sq, expectedIdx);
    sumExpectedProb += expectedProb;

    const isEmpty = expectedIdx === 0;
    if (isEmpty) {
      if (expectedProb < minEmptyProb) minEmptyProb = expectedProb;
    } else if (expectedProb < minOccupiedProb) {
      minOccupiedProb = expectedProb;
    }

    if (topIdx !== expectedIdx && expectedProb < 0.15 && topProb >= 0.72) {
      severeDiscrepancies.push({
        square: indexToSquare(sq),
        expected: PIECE_CLASSES[expectedIdx],
        observed: PIECE_CLASSES[topIdx],
      });
    }

    const threshold = isEmpty ? minEmptyThreshold : minOccupiedThreshold;
    if (topIdx !== expectedIdx || expectedProb < threshold) {
      const sqName = indexToSquare(sq);
      flaggedSquares.push(sqName);
      if (expectedProb < worstLowConfProb) {
        worstLowConfProb = expectedProb;
        worstLowConfSquare = sqName;
      }
    }
  }

  const meanConfidence = sumExpectedProb / 64;

  if (flaggedSquares.length === 0 && meanConfidence >= minMeanThreshold) {
    return {
      passed: true,
      reason: `local_neural_verified(mean=${meanConfidence.toFixed(2)})`,
      flaggedSquares: [],
      severeMismatchCount: 0,
      severeDiscrepancies: [],
      meanConfidence,
      minEmptyProb,
      minOccupiedProb,
    };
  }

  if (flaggedSquares.length > 0) {
    const preview = flaggedSquares.slice(0, 4).join(',');
    const suffix = flaggedSquares.length > 4 ? `,+${flaggedSquares.length - 4}` : '';
    return {
      passed: false,
      reason: `neural_flagged_${flaggedSquares.length}_sq(${preview}${suffix})`,
      flaggedSquares,
      severeMismatchCount: severeDiscrepancies.length,
      severeDiscrepancies,
      meanConfidence,
      minEmptyProb,
      minOccupiedProb,
    };
  }

  return {
    passed: false,
    reason: `neural_low_mean_conf(${meanConfidence.toFixed(2)}${worstLowConfSquare ? `,min=${worstLowConfSquare}:${worstLowConfProb.toFixed(2)}` : ''})`,
    flaggedSquares,
    severeMismatchCount: severeDiscrepancies.length,
    severeDiscrepancies,
    meanConfidence,
    minEmptyProb,
    minOccupiedProb,
  };
}

/* ============================================================================
 * Smart Periodic Auto-Calibrate & Sync Gating
 * ========================================================================== */

export interface PeriodicVlmGateInput {
  intervalSec: PeriodicSyncIntervalSec;
  onlyWhenChangedOrUncertain: boolean;
  cameraActive: boolean;
  tabVisible: boolean;
  isBusy: boolean;
  isHandPresent: boolean;
  phase: string;
  lastConfidence: number;
  hasCalibratedWithAi: boolean;
  nowMs: number;
  lastRunAtMs: number;
  frameDiffSinceLastRun: number;
}

export function shouldTriggerPeriodicVlmSync(input: PeriodicVlmGateInput): {
  shouldRun: boolean;
  reason: string;
} {
  if (input.intervalSec <= 0) {
    return { shouldRun: false, reason: 'disabled' };
  }
  if (!input.cameraActive) {
    return { shouldRun: false, reason: 'camera_off' };
  }
  if (!input.tabVisible) {
    return { shouldRun: false, reason: 'tab_hidden' };
  }
  if (input.isBusy) {
    return { shouldRun: false, reason: 'busy' };
  }
  if (input.isHandPresent) {
    return { shouldRun: false, reason: 'hand_present' };
  }
  if (input.phase === 'PENDING_SEND' || input.phase === 'TIME_SCRAMBLE' || input.phase === 'GAME_OVER') {
    return { shouldRun: false, reason: 'phase_skipped' };
  }

  const minCooldownMs = Math.max(15_000, input.intervalSec * 1000);
  const elapsedMs = input.nowMs - input.lastRunAtMs;
  if (input.lastRunAtMs > 0 && elapsedMs < minCooldownMs) {
    return { shouldRun: false, reason: 'cooldown' };
  }

  if (!input.onlyWhenChangedOrUncertain) {
    return { shouldRun: true, reason: 'interval_elapsed' };
  }

  // Always run once if we haven't calibrated with AI yet
  if (!input.hasCalibratedWithAi) {
    return { shouldRun: true, reason: 'initial_calibration' };
  }
  // Run if we're in mismatch recovery or awaiting opponent placement
  if (input.phase === 'MISMATCH_RECOVERY' || input.phase === 'AWAITING_OPPONENT_EXECUTION') {
    return { shouldRun: true, reason: 'needs_verification' };
  }
  // Run if local CV confidence dropped
  if (input.lastConfidence > 0 && input.lastConfidence < 0.65) {
    return { shouldRun: true, reason: 'low_confidence' };
  }
  // Run if the camera view visually changed meaningfully since the last VLM call
  if (input.frameDiffSinceLastRun >= 0.025) {
    return { shouldRun: true, reason: 'frame_changed' };
  }

  return { shouldRun: false, reason: 'static_and_synced' };
}

/* ============================================================================
 * Shadow Mode Cost Estimation & Rolling Comparison Summary
 * ========================================================================== */

export function estimateUsageCostUsd(
  modelId: string,
  usage: VlmUsageMetrics | null | undefined
): number | null {
  if (!usage) return null;
  if (usage.costUsd !== null && Number.isFinite(usage.costUsd)) {
    return usage.costUsd;
  }
  const spec = VLM_MODEL_OPTIONS.find((m) => m.id === modelId);
  if (!spec) return null;
  return (
    (usage.promptTokens * spec.inputPerMillionUsd +
      usage.completionTokens * spec.outputPerMillionUsd) /
    1_000_000
  );
}

export function buildShadowLogEntry(
  resp: VlmVisionResponse,
  timestamp = Date.now()
): ShadowComparisonLogEntry | null {
  if (!resp.shadow || !resp.shadowComparison) return null;
  const s = resp.shadow;
  const c = resp.shadowComparison;
  return {
    timestamp,
    mode: resp.mode,
    primaryModel: resp.model,
    shadowModel: s.model,
    primaryLatencyMs: resp.latencyMs,
    shadowLatencyMs: s.latencyMs,
    latencyDeltaMs: c.latencyDeltaMs,
    primaryConfidence: resp.confidence,
    shadowConfidence: s.confidence,
    shadowOk: s.ok,
    orientationMatch: c.orientationMatch,
    meanCornerDelta: c.meanCornerDelta,
    fenExactMatch: c.fenExactMatch,
    fenDiffSquares: c.fenDiffSquares,
    primaryVerdict: resp.verdict ?? null,
    shadowVerdict: s.verdict ?? null,
    primaryUci: resp.detectedUci ?? null,
    shadowUci: s.detectedUci ?? null,
    verdictMatch: c.verdictMatch ?? null,
    uciMatch: c.uciMatch ?? null,
    exactOutcomeMatch: c.exactOutcomeMatch ?? null,
    primaryCostUsd: estimateUsageCostUsd(resp.model, resp.usage) ?? c.primaryCostUsd,
    shadowCostUsd: estimateUsageCostUsd(s.model, s.usage) ?? c.shadowCostUsd,
    primaryTokens: resp.usage?.totalTokens ?? null,
    shadowTokens: s.usage?.totalTokens ?? null,
    shadowError: s.error,
  };
}

export function summarizeShadowComparisons(
  entries: readonly ShadowComparisonLogEntry[]
): ShadowComparisonSummary {
  if (entries.length === 0) {
    return {
      totalRuns: 0,
      shadowSuccessCount: 0,
      avgPrimaryLatencyMs: 0,
      avgShadowLatencyMs: 0,
      orientationComparisons: 0,
      orientationAgreementRate: null,
      cornerComparisons: 0,
      avgMeanCornerDelta: null,
      fenComparisons: 0,
      fenExactMatchRate: null,
      avgFenDiffSquares: null,
      verdictComparisons: 0,
      verdictAgreementRate: null,
      exactOutcomeComparisons: 0,
      exactOutcomeAgreementRate: null,
      totalPrimaryCostUsd: 0,
      totalShadowCostUsd: 0,
    };
  }

  let shadowSuccessCount = 0;
  let primaryLatSum = 0;
  let shadowLatSum = 0;
  let orientTotal = 0;
  let orientMatches = 0;
  let cornerTotal = 0;
  let cornerDeltaSum = 0;
  let fenTotal = 0;
  let fenExact = 0;
  let fenDiffSum = 0;
  let verdictTotal = 0;
  let verdictMatches = 0;
  let exactTotal = 0;
  let exactMatches = 0;
  let totalPrimaryCostUsd = 0;
  let totalShadowCostUsd = 0;

  for (const e of entries) {
    if (e.shadowOk) shadowSuccessCount++;
    primaryLatSum += e.primaryLatencyMs;
    shadowLatSum += e.shadowLatencyMs;
    if (e.orientationMatch !== null) {
      orientTotal++;
      if (e.orientationMatch) orientMatches++;
    }
    if (e.meanCornerDelta !== null && Number.isFinite(e.meanCornerDelta)) {
      cornerTotal++;
      cornerDeltaSum += e.meanCornerDelta;
    }
    if (e.fenExactMatch !== null) {
      fenTotal++;
      if (e.fenExactMatch) fenExact++;
      if (e.fenDiffSquares !== null && Number.isFinite(e.fenDiffSquares)) {
        fenDiffSum += e.fenDiffSquares;
      }
    }
    if (e.verdictMatch !== null && e.verdictMatch !== undefined) {
      verdictTotal++;
      if (e.verdictMatch) verdictMatches++;
    }
    if (e.exactOutcomeMatch !== null && e.exactOutcomeMatch !== undefined) {
      exactTotal++;
      if (e.exactOutcomeMatch) exactMatches++;
    }
    if (e.primaryCostUsd !== null && Number.isFinite(e.primaryCostUsd)) {
      totalPrimaryCostUsd += e.primaryCostUsd;
    }
    if (e.shadowCostUsd !== null && Number.isFinite(e.shadowCostUsd)) {
      totalShadowCostUsd += e.shadowCostUsd;
    }
  }

  return {
    totalRuns: entries.length,
    shadowSuccessCount,
    avgPrimaryLatencyMs: Math.round(primaryLatSum / entries.length),
    avgShadowLatencyMs: Math.round(shadowLatSum / entries.length),
    orientationComparisons: orientTotal,
    orientationAgreementRate: orientTotal > 0 ? orientMatches / orientTotal : null,
    cornerComparisons: cornerTotal,
    avgMeanCornerDelta: cornerTotal > 0 ? cornerDeltaSum / cornerTotal : null,
    fenComparisons: fenTotal,
    fenExactMatchRate: fenTotal > 0 ? fenExact / fenTotal : null,
    avgFenDiffSquares: fenTotal > 0 ? fenDiffSum / fenTotal : null,
    verdictComparisons: verdictTotal,
    verdictAgreementRate: verdictTotal > 0 ? verdictMatches / verdictTotal : null,
    exactOutcomeComparisons: exactTotal,
    exactOutcomeAgreementRate: exactTotal > 0 ? exactMatches / exactTotal : null,
    totalPrimaryCostUsd,
    totalShadowCostUsd,
  };
}

/* ============================================================================
 * Firebase Hosting -> Cloud Function Proxy Client (/api/vision)
 * ========================================================================== */

const DEFAULT_HEALTH_TIMEOUT_MS = 10_000;
/** Must outlast the proxy's own 48 s deadline plus overhead, or paid answers are thrown away. */
const DEFAULT_VISION_PROXY_TIMEOUT_MS = 52_000;

function createLinkedAbortTimeout(
  timeoutMs: number,
  externalSignal?: AbortSignal
): { signal: AbortSignal; didTimeout: () => boolean; cleanup: () => void } {
  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = () => {
    controller.abort(externalSignal?.reason);
  };

  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort(externalSignal.reason);
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }

  const timeoutId = setTimeout(() => {
    timedOut = true;
    controller.abort(new Error(`Request timed out after ${timeoutMs}ms`));
  }, Math.max(10, timeoutMs));

  return {
    signal: controller.signal,
    didTimeout: () => timedOut,
    cleanup: () => {
      clearTimeout(timeoutId);
      if (externalSignal) {
        externalSignal.removeEventListener('abort', onExternalAbort);
      }
    },
  };
}

export async function checkVisionProxyHealth(
  baseUrl = DEFAULT_VISION_PROXY_URL,
  fetchFn: typeof fetch = fetch,
  options?: { signal?: AbortSignal; timeoutMs?: number }
): Promise<VlmProxyHealth> {
  const cleanBase = baseUrl.replace(/\/+$/, '');
  const timeoutMs = options?.timeoutMs ?? DEFAULT_HEALTH_TIMEOUT_MS;
  const { signal, didTimeout, cleanup } = createLinkedAbortTimeout(timeoutMs, options?.signal);

  try {
    const resp = await fetchFn(`${cleanBase}/health`, {
      method: 'GET',
      signal,
      headers: { Accept: 'application/json' },
    });
    const contentType = resp.headers.get('content-type') ?? '';
    if (!contentType.includes('application/json')) {
      return {
        checked: true,
        available: false,
        configured: false,
        error: 'Vision proxy not deployed yet (received non-JSON response).',
      };
    }

    let data: {
      ok?: boolean;
      configured?: boolean;
      defaultModel?: string;
      defaultShadowModel?: string;
      activeShadowModel?: string | null;
      allowedModels?: string[];
      error?: string;
    };
    try {
      data = (await resp.json()) as typeof data;
    } catch {
      return {
        checked: true,
        available: false,
        configured: false,
        error: 'Vision proxy health check returned empty or malformed JSON.',
      };
    }

    if (!resp.ok || !data || !data.ok) {
      return {
        checked: true,
        available: false,
        configured: false,
        error: data?.error ?? `Proxy health check failed (${resp.status})`,
      };
    }
    return {
      checked: true,
      available: true,
      configured: Boolean(data.configured),
      defaultModel: data.defaultModel,
      defaultShadowModel: data.defaultShadowModel,
      activeShadowModel: data.activeShadowModel ?? null,
      allowedModels: data.allowedModels,
      error: data.configured
        ? undefined
        : 'Proxy is reachable, but OPENROUTER_API_KEY secret is not configured yet.',
    };
  } catch (err) {
    return {
      checked: true,
      available: false,
      configured: false,
      error: didTimeout()
        ? `Vision proxy health check timed out after ${Math.round(timeoutMs / 1000)}s.`
        : err instanceof Error
          ? err.message
          : 'Unable to reach /api/vision proxy.',
    };
  } finally {
    cleanup();
  }
}

/** The server refuses bodies over 2.5 MB. Leave room for the rest of the request. */
const MAX_COMBINED_IMAGE_CHARS = 2_300_000;

/** Drop the clean photo rather than have the whole check refused for its size. */
function cleanImageWithinBudget(payload: VlmVisionRequestPayload): string | undefined {
  const clean = payload.cleanImageBase64;
  if (!clean) return undefined;
  return payload.imageBase64.length + clean.length <= MAX_COMBINED_IMAGE_CHARS ? clean : undefined;
}

export async function requestVisionProxy(
  payload: VlmVisionRequestPayload,
  options?: {
    baseUrl?: string;
    fetchFn?: typeof fetch;
    signal?: AbortSignal;
    timeoutMs?: number;
    headers?: Record<string, string>;
  }
): Promise<VlmVisionResponse> {
  const baseUrl = (options?.baseUrl ?? DEFAULT_VISION_PROXY_URL).replace(/\/+$/, '');
  const fetchFn = options?.fetchFn ?? fetch;
  const timeoutMs = options?.timeoutMs ?? DEFAULT_VISION_PROXY_TIMEOUT_MS;

  const callerHeaders = options?.headers ?? {};
  const hasCallerAppCheck = Object.keys(callerHeaders).some(
    (k) => k.toLowerCase() === 'x-firebase-appcheck'
  );
  const appCheckHeaders =
    !hasCallerAppCheck && (!options?.fetchFn || isAppCheckConfigured())
      ? await getAppCheckTokenHeader()
      : {};

  const { signal, didTimeout, cleanup } = createLinkedAbortTimeout(timeoutMs, options?.signal);

  try {
    const resp = await fetchFn(baseUrl, {
      method: 'POST',
      signal,
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
        ...appCheckHeaders,
        ...callerHeaders,
      },
      body: JSON.stringify({
        mode: payload.mode,
        imageBase64: payload.imageBase64,
        cleanImageBase64: cleanImageWithinBudget(payload),
        labelStyle: payload.labelStyle,
        model: payload.model,
        shadowModel: payload.shadowModel,
        expectedFen: payload.expectedFen,
        expectedOrientation: payload.expectedOrientation,
        hintCorners: payload.hintCorners ?? undefined,
        legalMoves: payload.legalMoves,
        pendingOpponentMove: payload.pendingOpponentMove,
        changedSquaresHint: payload.changedSquaresHint,
        hasBeforeAfterSplit: payload.hasBeforeAfterSplit,
        hasExpectedDiagram: payload.hasExpectedDiagram,
        perspectiveLeanAxis: payload.perspectiveLeanAxis,
        diagramLayout: payload.diagramLayout,
        hasGridOverlay: payload.hasGridOverlay,
        triggerReason: payload.triggerReason,
        gameId: (payload.gameId !== undefined ? payload.gameId : getLogGameId()) ?? undefined,
        localSignals: payload.localSignals,
      }),
    });

    const contentType = resp.headers.get('content-type') ?? '';
    if (!contentType.includes('application/json')) {
      throw new Error(
        'AI Vision proxy (/api/vision) is not deployed yet. Deploy the Firebase Cloud Function with OPENROUTER_API_KEY.'
      );
    }

    let data: Partial<VlmVisionResponse> & { error?: string };
    try {
      data = (await resp.json()) as Partial<VlmVisionResponse> & { error?: string };
    } catch {
      throw new Error('AI Vision proxy returned empty or malformed JSON response.');
    }

    if (!resp.ok || !data || !data.ok) {
      throw new Error(data?.error ?? `AI Vision proxy failed (${resp.status})`);
    }

    return data as VlmVisionResponse;
  } catch (err) {
    if (didTimeout()) {
      throw new Error(`AI Vision proxy timed out after ${Math.round(timeoutMs / 1000)}s.`);
    }
    throw err;
  } finally {
    cleanup();
  }
}
