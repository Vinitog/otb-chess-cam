import type { DiagramLayoutKey, PerspectiveLeanAxis, VisionProxyMode } from './prompts';

export type NormalizedPoint = [number, number];
export type BoardCorners = [NormalizedPoint, NormalizedPoint, NormalizedPoint, NormalizedPoint];

export const DEFAULT_OPENROUTER_MODEL = 'google/gemini-4-neon';
export const DEFAULT_SHADOW_MODEL = 'google/gemini-helium';

/**
 * Main model per mode when `OPENROUTER_MODEL` is not set (ADR-002 §7.3). Helium reads full boards
 * faster and at least as accurately; Neon stays where Helium missed a hard move / corner set.
 */
export const DEFAULT_MODEL_BY_MODE: Readonly<Record<VisionProxyMode, string>> = {
  calibrate: DEFAULT_OPENROUTER_MODEL,
  disambiguate: DEFAULT_OPENROUTER_MODEL,
  resync: 'google/gemini-helium',
  calibrate_and_sync: 'google/gemini-helium',
};

export const ALLOWED_OPENROUTER_MODELS = new Set<string>([
  'google/gemini-helium',
  'google/gemini-4-hydrogen',
  'google/gemini-4-neon',
  'google/gemini-3.8-flash',
  'qwen/qwen4-35b-a3b',
  'qwen/qwen4-max',
  'openai/gpt-6-luna',
  'openai/gpt-6.2-sol',
]);

export const MAX_IMAGE_BASE64_LENGTH = 1_800_000; // ~1.35 MB binary JPEG ceiling

export type DisambiguationVerdict =
  | 'matched_opponent_move'
  | 'matched_opponent_and_player_move'
  | 'matched_legal_move'
  | 'unchanged'
  | 'mismatch'
  | 'hand_present';

export interface ValidatedLocalSignals {
  motionScore?: number;
  maxDiff?: number;
  secondMaxDiff?: number;
  changedCount?: number;
  topDiffs?: string;
  neuralDisagreeCount?: number;
  maxNeuralDisagree?: number;
  topNeuralDisagree?: string;
  topNeuralSaw?: string;
  knownDoubtCount?: number;
  triggerRule?: string;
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

export interface ValidatedVisionRequest {
  mode: VisionProxyMode;
  imageDataUrl: string;
  /** The same view as `imageDataUrl`, larger and with nothing drawn on it. */
  cleanImageDataUrl?: string;
  /** `edge`: coordinates only around the board. Older clients label every square and send nothing. */
  labelStyle?: 'edge' | 'every_square';
  model: string;
  shadowModel?: string;
  expectedFen?: string;
  expectedOrientation?: 'white' | 'black';
  hintCorners?: BoardCorners;
  legalMoves?: string[];
  pendingOpponentMove?: string;
  changedSquaresHint?: string[];
  hasBeforeAfterSplit?: boolean;
  hasGridOverlay?: boolean;
  hasExpectedDiagram?: boolean;
  perspectiveLeanAxis?: PerspectiveLeanAxis;
  diagramLayout?: DiagramLayoutKey;
  triggerReason?: string;
  /** Client game id, used only for log correlation. */
  gameId?: string;
  /** Compact local CV telemetry for log/tuning correlation (never sent to upstream LLM). */
  localSignals?: ValidatedLocalSignals;
}

export interface VisionDiscrepancy {
  square: string;
  expected: string;
  observed: string;
}

export interface VisionUsageMetrics {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  costUsd: number | null;
}

export interface VisionShadowResult {
  ok: boolean;
  model: string;
  latencyMs: number;
  boardVisible: boolean;
  handPresent: boolean;
  orientation: 'white' | 'black' | null;
  corners: BoardCorners | null;
  fenPlacement: string | null;
  matchesExpected?: boolean | null;
  discrepancies?: VisionDiscrepancy[];
  suggestedHint?: string | null;
  verdict?: DisambiguationVerdict | null;
  detectedUci?: string | null;
  confidence: number;
  issues?: string[];
  usage: VisionUsageMetrics | null;
  timedOut?: boolean;
  error?: string;
}

export interface VisionShadowComparison {
  shadowModel: string;
  latencyDeltaMs: number;
  orientationMatch: boolean | null;
  meanCornerDelta: number | null;
  fenExactMatch: boolean | null;
  fenDiffSquares: number | null;
  verdictMatch: boolean | null;
  uciMatch: boolean | null;
  matchesExpectedMatch: boolean | null;
  handPresentMatch: boolean | null;
  boardVisibleMatch: boolean | null;
  exactOutcomeMatch: boolean | null;
  primaryCostUsd: number | null;
  shadowCostUsd: number | null;
}

export interface NormalizedVisionResult {
  ok: true;
  mode: VisionProxyMode;
  model: string;
  boardVisible: boolean;
  handPresent: boolean;
  orientation: 'white' | 'black';
  corners: BoardCorners | null;
  fenPlacement: string | null;
  matchesExpected: boolean | null;
  discrepancies: VisionDiscrepancy[];
  suggestedHint: string | null;
  verdict?: DisambiguationVerdict | null;
  detectedUci?: string | null;
  confidence: number;
  issues: string[];
  latencyMs: number;
  usage?: VisionUsageMetrics | null;
  fallbackUsed?: boolean;
  fallbackFromModel?: string | null;
  shadow?: VisionShadowResult | null;
  shadowComparison?: VisionShadowComparison | null;
}

const VALID_MODES = new Set<string>(['calibrate', 'resync', 'calibrate_and_sync', 'disambiguate']);
const ALLOWED_LEAN_AXES = new Set<string>(['h_to_a', 'a_to_h', '1_to_8', '8_to_1', 'overhead']);
const ALLOWED_DIAGRAM_LAYOUTS = new Set<string>([
  'files_a_to_h_ranks_1_to_8',
  'files_h_to_a_ranks_8_to_1',
  'ranks_8_to_1_files_a_to_h',
  'ranks_1_to_8_files_h_to_a',
]);
const PIECE_TOKEN_TO_FEN: Record<string, string> = {
  Empty: '.',
  '.': '.',
  wP: 'P',
  wN: 'N',
  wB: 'B',
  wR: 'R',
  wQ: 'Q',
  wK: 'K',
  bP: 'p',
  bN: 'n',
  bB: 'b',
  bR: 'r',
  bQ: 'q',
  bK: 'k',
  P: 'P',
  N: 'N',
  B: 'B',
  R: 'R',
  Q: 'Q',
  K: 'K',
  p: 'p',
  n: 'n',
  b: 'b',
  r: 'r',
  q: 'q',
  k: 'k',
};
const VALID_VERDICTS = new Set<string>([
  'matched_opponent_move',
  'matched_opponent_and_player_move',
  'matched_legal_move',
  'unchanged',
  'mismatch',
  'hand_present',
]);
const VALID_PIECE_CHARS = new Set<string>(['p', 'n', 'b', 'r', 'q', 'k', 'P', 'N', 'B', 'R', 'Q', 'K']);
const LEGAL_MOVE_TOKEN_RE =
  /^[a-h][1-8][a-h][1-8][qrbn]?(?: ?\((?:O-O(?:-O)?|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?)[+#]?\))?$/;
const LEADING_UCI_RE = /^([a-h][1-8][a-h][1-8][qrbn]?)(?:$|[ (])/;

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Parse a strictly finite number without JS coercions (never turns null, "", false, or [] into 0).
 */
export function parseStrictFiniteNumber(raw: unknown): number | null {
  if (typeof raw === 'number') {
    return Number.isFinite(raw) ? raw : null;
  }
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed) return null;
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

/**
 * Detect actual image format from binary magic bytes (JPEG, PNG, WebP only).
 */
export function detectImageMimeFromBytes(
  bytes: Buffer
): 'image/jpeg' | 'image/png' | 'image/webp' | null {
  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return 'image/jpeg';
  }
  if (
    bytes.length >= 8 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47 &&
    bytes[4] === 0x0d &&
    bytes[5] === 0x0a &&
    bytes[6] === 0x1a &&
    bytes[7] === 0x0a
  ) {
    return 'image/png';
  }
  if (
    bytes.length >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  ) {
    return 'image/webp';
  }
  return null;
}

export function isValidChessMoveToken(raw: string): boolean {
  return LEGAL_MOVE_TOKEN_RE.test(raw);
}

export function extractUciFromMoveToken(raw: string): string | null {
  const m = LEADING_UCI_RE.exec(raw.trim());
  return m ? m[1] : null;
}

export function extractAllowedUcis(
  legalMoves?: readonly string[],
  pendingOpponentMove?: string
): Set<string> {
  const allowed = new Set<string>();
  if (pendingOpponentMove) {
    const uci = extractUciFromMoveToken(pendingOpponentMove);
    if (uci) allowed.add(uci);
  }
  if (legalMoves) {
    for (const move of legalMoves) {
      const uci = extractUciFromMoveToken(move);
      if (uci) allowed.add(uci);
    }
  }
  return allowed;
}

export function isConvexQuad(corners: BoardCorners, minArea = 0.005): boolean {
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
    const cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]);
    if (Math.abs(cross) < 1e-6) return false;
    const s = cross > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (sign !== s) return false;
    area2 += p0[0] * p1[1] - p1[0] * p0[1];
  }
  return Math.abs(area2) * 0.5 >= minArea;
}

export function isValidFenPlacement(placement: string): boolean {
  const ranks = placement.trim().split('/');
  if (ranks.length !== 8) return false;
  for (const rank of ranks) {
    let count = 0;
    for (const ch of rank) {
      if (ch >= '1' && ch <= '8') {
        count += Number(ch);
      } else if (VALID_PIECE_CHARS.has(ch)) {
        count += 1;
      } else {
        return false;
      }
    }
    if (count !== 8) return false;
  }
  return true;
}

/**
 * Strictly validate a FEN placement or full FEN string (1 to 6 valid space-separated fields,
 * no newlines or trailing arbitrary text).
 */
export function isValidFenString(raw: string): boolean {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 128) return false;
  if (/[\r\n\t]/.test(trimmed)) return false;

  const parts = trimmed.split(' ');
  if (parts.length < 1 || parts.length > 6) return false;
  if (!isValidFenPlacement(parts[0])) return false;

  if (parts.length >= 2 && parts[1] !== 'w' && parts[1] !== 'b') return false;
  if (parts.length >= 3 && parts[2] !== '-') {
    if (!/^[KQkq]{1,4}$/.test(parts[2])) return false;
    if (new Set(parts[2]).size !== parts[2].length) return false;
  }
  if (parts.length >= 4 && parts[3] !== '-' && !/^[a-h][36]$/.test(parts[3])) {
    return false;
  }
  if (parts.length >= 5 && !/^\d{1,4}$/.test(parts[4])) return false;
  if (parts.length >= 6 && !/^[1-9]\d{0,3}$/.test(parts[5])) return false;

  return true;
}

function expandFenPlacement(placement: string): string[] | null {
  if (!isValidFenPlacement(placement)) return null;
  const squares: string[] = [];
  for (const rank of placement.trim().split('/')) {
    for (const ch of rank) {
      if (ch >= '1' && ch <= '8') {
        for (let k = 0; k < Number(ch); k++) squares.push('.');
      } else {
        squares.push(ch);
      }
    }
  }
  return squares.length === 64 ? squares : null;
}

function compressFenPlacement(squares: readonly string[]): string {
  const ranks: string[] = [];
  for (let r = 0; r < 8; r++) {
    let s = '';
    let empty = 0;
    for (let f = 0; f < 8; f++) {
      const ch = squares[r * 8 + f];
      if (ch === '.') {
        empty += 1;
      } else {
        if (empty > 0) {
          s += String(empty);
          empty = 0;
        }
        s += ch;
      }
    }
    if (empty > 0) s += String(empty);
    ranks.push(s);
  }
  return ranks.join('/');
}

export function mapPieceToken(raw: string): string | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  if (trimmed === '.' || trimmed.toLowerCase() === 'empty') return '.';
  if (trimmed.length === 1 && Object.prototype.hasOwnProperty.call(PIECE_TOKEN_TO_FEN, trimmed)) {
    return PIECE_TOKEN_TO_FEN[trimmed];
  }
  const two = /^([wb])([pnbrqk])$/i.exec(trimmed);
  if (two) {
    return two[1].toLowerCase() === 'w' ? two[2].toUpperCase() : two[2].toLowerCase();
  }
  return PIECE_TOKEN_TO_FEN[trimmed];
}

export function applySquareChangesToFen(
  expectedFen: string,
  changes: readonly VisionDiscrepancy[]
): string | null {
  const placement = expectedFen.trim().split(/\s+/)[0];
  const board = expandFenPlacement(placement);
  if (!board) return null;

  for (const ch of changes) {
    const sq = ch.square.trim().toLowerCase();
    if (!/^[a-h][1-8]$/.test(sq)) continue;
    const file = sq.charCodeAt(0) - 97;
    const rank = Number(sq[1]);
    const idx = (8 - rank) * 8 + file;
    const token = mapPieceToken(ch.observed);
    if (token !== undefined) {
      board[idx] = token;
    }
  }
  return compressFenPlacement(board);
}

export function resolveConfiguredShadowModel(
  rawEnv: string | undefined,
  primaryModel: string
): string | undefined {
  if (typeof rawEnv !== 'string') return undefined;
  const trimmed = rawEnv.trim();
  if (!trimmed) return undefined;
  const lower = trimmed.toLowerCase();
  if (lower === 'off' || lower === 'none' || lower === 'false' || lower === '0') {
    return undefined;
  }
  const candidate =
    lower === 'default' || lower === 'true' || lower === '1' ? DEFAULT_SHADOW_MODEL : trimmed;
  if (!ALLOWED_OPENROUTER_MODELS.has(candidate)) return undefined;
  if (candidate === primaryModel) return undefined;
  return candidate;
}

export function computeShadowComparison(
  primary: NormalizedVisionResult,
  shadow: VisionShadowResult
): VisionShadowComparison {
  let meanCornerDelta: number | null = null;
  if (primary.corners && shadow.ok && shadow.corners) {
    let sum = 0;
    for (let i = 0; i < 4; i++) {
      sum += Math.hypot(
        primary.corners[i][0] - shadow.corners[i][0],
        primary.corners[i][1] - shadow.corners[i][1]
      );
    }
    meanCornerDelta = Number((sum / 4).toFixed(5));
  }

  let fenExactMatch: boolean | null = null;
  let fenDiffSquares: number | null = null;
  if (primary.fenPlacement && shadow.ok && shadow.fenPlacement) {
    const a = expandFenPlacement(primary.fenPlacement);
    const b = expandFenPlacement(shadow.fenPlacement);
    if (a && b) {
      let diffs = 0;
      for (let i = 0; i < 64; i++) {
        if (a[i] !== b[i]) diffs++;
      }
      fenDiffSquares = diffs;
      fenExactMatch = diffs === 0;
    }
  }

  const orientationMatch =
    shadow.ok && shadow.orientation ? primary.orientation === shadow.orientation : null;
  const handPresentMatch = shadow.ok ? primary.handPresent === shadow.handPresent : null;
  const boardVisibleMatch = shadow.ok ? primary.boardVisible === shadow.boardVisible : null;
  const verdictMatch =
    shadow.ok && primary.mode === 'disambiguate'
      ? (primary.verdict ?? null) === (shadow.verdict ?? null)
      : null;
  const uciMatch =
    shadow.ok && primary.mode === 'disambiguate' && (primary.detectedUci || shadow.detectedUci)
      ? (primary.detectedUci ?? null) === (shadow.detectedUci ?? null)
      : null;
  const matchesExpectedMatch =
    shadow.ok &&
    primary.matchesExpected !== null &&
    shadow.matchesExpected !== null &&
    shadow.matchesExpected !== undefined
      ? primary.matchesExpected === shadow.matchesExpected
      : null;

  let exactOutcomeMatch: boolean | null = null;
  if (shadow.ok) {
    if (primary.mode === 'disambiguate') {
      exactOutcomeMatch =
        verdictMatch === true && (primary.detectedUci ?? null) === (shadow.detectedUci ?? null);
    } else if (!primary.boardVisible || primary.handPresent) {
      exactOutcomeMatch = boardVisibleMatch === true && handPresentMatch === true;
    } else if (primary.mode === 'calibrate') {
      const cornersOk = primary.corners
        ? shadow.corners !== null && meanCornerDelta !== null && meanCornerDelta <= 0.03
        : shadow.corners === null;
      exactOutcomeMatch =
        boardVisibleMatch === true &&
        handPresentMatch === true &&
        orientationMatch === true &&
        cornersOk;
    } else if (primary.mode === 'resync') {
      const syncOk = primary.fenPlacement
        ? fenExactMatch === true
        : (matchesExpectedMatch ?? (shadow.fenPlacement === null));
      exactOutcomeMatch = boardVisibleMatch === true && handPresentMatch === true && syncOk;
    } else {
      // calibrate_and_sync
      const cornersOk = primary.corners
        ? shadow.corners !== null && meanCornerDelta !== null && meanCornerDelta <= 0.03
        : shadow.corners === null;
      const syncOk = primary.fenPlacement ? fenExactMatch === true : true;
      exactOutcomeMatch =
        boardVisibleMatch === true &&
        handPresentMatch === true &&
        orientationMatch === true &&
        cornersOk &&
        syncOk;
    }
  }

  return {
    shadowModel: shadow.model,
    latencyDeltaMs: Math.round(shadow.latencyMs - primary.latencyMs),
    orientationMatch,
    meanCornerDelta,
    fenExactMatch,
    fenDiffSquares,
    verdictMatch,
    uciMatch,
    matchesExpectedMatch,
    handPresentMatch,
    boardVisibleMatch,
    exactOutcomeMatch,
    primaryCostUsd: primary.usage?.costUsd ?? null,
    shadowCostUsd: shadow.usage?.costUsd ?? null,
  };
}

function normalizeImageDataUrl(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > MAX_IMAGE_BASE64_LENGTH) return null;

  let declaredMime: 'image/jpeg' | 'image/png' | 'image/webp' | null = null;
  let b64: string;

  if (trimmed.startsWith('data:')) {
    const match = /^data:(image\/(?:jpeg|jpg|png|webp));base64,([A-Za-z0-9+/=\s]+)$/.exec(trimmed);
    if (!match) return null;
    declaredMime = (match[1] === 'image/jpg' ? 'image/jpeg' : match[1]) as
      | 'image/jpeg'
      | 'image/png'
      | 'image/webp';
    b64 = match[2].replace(/\s+/g, '');
  } else {
    b64 = trimmed.replace(/\s+/g, '');
  }

  if (b64.length < 100 || b64.length % 4 === 1 || !/^[A-Za-z0-9+/]+={0,2}$/.test(b64)) {
    return null;
  }

  // Decode the first 24 base64 chars (18 bytes) to verify real image magic bytes
  const headerBytes = Buffer.from(b64.slice(0, 24), 'base64');
  const detectedMime = detectImageMimeFromBytes(headerBytes);
  if (!detectedMime) return null;
  if (declaredMime && declaredMime !== detectedMime) return null;

  return `data:${detectedMime};base64,${b64}`;
}

function parseHintCorners(raw: unknown): BoardCorners | undefined {
  if (!Array.isArray(raw) || raw.length !== 4) return undefined;
  const pts: NormalizedPoint[] = [];
  for (const item of raw) {
    if (!Array.isArray(item) || item.length !== 2) return undefined;
    const x = parseStrictFiniteNumber(item[0]);
    const y = parseStrictFiniteNumber(item[1]);
    if (x === null || y === null) return undefined;
    if (x < -0.05 || x > 1.05 || y < -0.05 || y > 1.05) return undefined;
    pts.push([clamp01(x), clamp01(y)]);
  }
  const quad = pts as BoardCorners;
  return isConvexQuad(quad) ? quad : undefined;
}

export interface ValidateVisionRequestOptions {
  allowModelOverride?: boolean;
  defaultShadowModel?: string;
  /** Per-mode main model; takes precedence over `defaultModel`. */
  defaultModelByMode?: Readonly<Record<VisionProxyMode, string>>;
}

export function validateVisionRequest(
  body: unknown,
  defaultModel: string,
  options?: ValidateVisionRequestOptions
): { ok: true; value: ValidatedVisionRequest } | { ok: false; error: string; status: number } {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return { ok: false, error: 'Request body must be a JSON object.', status: 400 };
  }
  const rec = body as Record<string, unknown>;

  const modeRaw = typeof rec.mode === 'string' ? rec.mode : 'calibrate';
  if (!VALID_MODES.has(modeRaw)) {
    return {
      ok: false,
      error: `Invalid mode "${modeRaw}". Expected calibrate, resync, calibrate_and_sync, or disambiguate.`,
      status: 400,
    };
  }

  const imageDataUrl = normalizeImageDataUrl(rec.imageBase64 ?? rec.imageDataUrl);
  if (!imageDataUrl) {
    return {
      ok: false,
      error: 'Missing or invalid imageBase64 (valid JPEG/PNG/WebP base64 up to 1.8MB required).',
      status: 400,
    };
  }

  // Optional extra: a bad clean photo is left out rather than failing a check mid-game. The prompt
  // only mentions it when it is there.
  const cleanImageDataUrl = normalizeImageDataUrl(rec.cleanImageBase64) ?? undefined;
  const labelStyle =
    rec.labelStyle === 'edge' || rec.labelStyle === 'every_square' ? rec.labelStyle : undefined;

  const allowModelOverride = Boolean(options?.allowModelOverride);
  const configuredModel =
    options?.defaultModelByMode?.[modeRaw as VisionProxyMode] ?? defaultModel;
  const fallbackModel = ALLOWED_OPENROUTER_MODELS.has(configuredModel)
    ? configuredModel
    : DEFAULT_OPENROUTER_MODEL;

  let model = fallbackModel;
  let shadowModel: string | undefined =
    options?.defaultShadowModel && ALLOWED_OPENROUTER_MODELS.has(options.defaultShadowModel)
      ? options.defaultShadowModel
      : undefined;

  if (allowModelOverride) {
    const requestedModel = typeof rec.model === 'string' ? rec.model.trim() : '';
    if (requestedModel) {
      if (!ALLOWED_OPENROUTER_MODELS.has(requestedModel)) {
        return {
          ok: false,
          error: `Model "${requestedModel}" is not in the allowed vision model list.`,
          status: 400,
        };
      }
      model = requestedModel;
    }

    if (rec.shadowModel === null) {
      shadowModel = undefined;
    } else if (typeof rec.shadowModel === 'string' && rec.shadowModel.trim()) {
      const reqShadow = rec.shadowModel.trim();
      const lowerShadow = reqShadow.toLowerCase();
      if (lowerShadow === 'off' || lowerShadow === 'none' || lowerShadow === 'false') {
        shadowModel = undefined;
      } else {
        if (!ALLOWED_OPENROUTER_MODELS.has(reqShadow)) {
          return {
            ok: false,
            error: `Shadow model "${reqShadow}" is not in the allowed vision model list.`,
            status: 400,
          };
        }
        shadowModel = reqShadow;
      }
    }
  }

  if (shadowModel === model) {
    shadowModel = undefined;
  }

  let expectedFen: string | undefined;
  if (rec.expectedFen !== undefined && rec.expectedFen !== null) {
    if (typeof rec.expectedFen !== 'string') {
      return { ok: false, error: 'Invalid expectedFen format.', status: 400 };
    }
    const fenStr = rec.expectedFen.trim();
    if (fenStr) {
      if (!isValidFenString(fenStr)) {
        return { ok: false, error: 'Invalid expectedFen format.', status: 400 };
      }
      expectedFen = fenStr;
    }
  }

  const expectedOrientation =
    rec.expectedOrientation === 'white' || rec.expectedOrientation === 'black'
      ? rec.expectedOrientation
      : undefined;

  const hintCorners = parseHintCorners(rec.hintCorners);

  let legalMoves: string[] | undefined;
  if (rec.legalMoves !== undefined && rec.legalMoves !== null) {
    if (!Array.isArray(rec.legalMoves)) {
      return { ok: false, error: 'Invalid legalMoves format.', status: 400 };
    }
    const bounded = rec.legalMoves.slice(0, 200);
    const cleaned: string[] = [];
    for (const item of bounded) {
      if (typeof item !== 'string') {
        return { ok: false, error: 'Invalid legalMoves entry.', status: 400 };
      }
      const trimmed = item.trim();
      if (!isValidChessMoveToken(trimmed)) {
        return { ok: false, error: 'Invalid legalMoves entry.', status: 400 };
      }
      cleaned.push(trimmed);
    }
    if (cleaned.length > 0) legalMoves = cleaned;
  }

  let pendingOpponentMove: string | undefined;
  if (rec.pendingOpponentMove !== undefined && rec.pendingOpponentMove !== null) {
    if (typeof rec.pendingOpponentMove !== 'string') {
      return { ok: false, error: 'Invalid pendingOpponentMove format.', status: 400 };
    }
    const trimmed = rec.pendingOpponentMove.trim();
    if (trimmed) {
      if (!isValidChessMoveToken(trimmed)) {
        return { ok: false, error: 'Invalid pendingOpponentMove format.', status: 400 };
      }
      pendingOpponentMove = trimmed;
    }
  }

  let changedSquaresHint: string[] | undefined;
  if (Array.isArray(rec.changedSquaresHint)) {
    const cleaned = rec.changedSquaresHint
      .slice(0, 32)
      .filter((s): s is string => typeof s === 'string' && /^[a-h][1-8]$/i.test(s.trim()))
      .map((s) => s.trim().toLowerCase())
      .slice(0, 12);
    if (cleaned.length > 0) changedSquaresHint = cleaned;
  }

  const hasBeforeAfterSplit = Boolean(rec.hasBeforeAfterSplit);
  const hasGridOverlay = Boolean(rec.hasGridOverlay);
  const hasExpectedDiagram = Boolean(rec.hasExpectedDiagram);
  const perspectiveLeanAxis =
    typeof rec.perspectiveLeanAxis === 'string' && ALLOWED_LEAN_AXES.has(rec.perspectiveLeanAxis)
      ? (rec.perspectiveLeanAxis as PerspectiveLeanAxis)
      : undefined;
  const diagramLayout =
    typeof rec.diagramLayout === 'string' && ALLOWED_DIAGRAM_LAYOUTS.has(rec.diagramLayout)
      ? (rec.diagramLayout as DiagramLayoutKey)
      : undefined;
  let triggerReason: string | undefined;
  if (typeof rec.triggerReason === 'string') {
    const cleanedReason = rec.triggerReason
      .replace(/[\r\n\t\x00-\x1f\x7f]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim()
      .slice(0, 120);
    if (cleanedReason) triggerReason = cleanedReason;
  }
  let gameId: string | undefined;
  if (typeof rec.gameId === 'string') {
    const cleanedGameId = rec.gameId.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 64);
    if (cleanedGameId) gameId = cleanedGameId;
  }
  const localSignals = sanitizeLocalSignals(rec.localSignals);

  return {
    ok: true,
    value: {
      mode: modeRaw as VisionProxyMode,
      imageDataUrl,
      cleanImageDataUrl,
      labelStyle,
      model,
      shadowModel,
      expectedFen,
      expectedOrientation,
      hintCorners,
      legalMoves,
      pendingOpponentMove,
      changedSquaresHint,
      hasBeforeAfterSplit,
      hasGridOverlay,
      hasExpectedDiagram,
      perspectiveLeanAxis,
      diagramLayout,
      triggerReason,
      gameId,
      localSignals,
    },
  };
}

/**
 * Strictly validate and clamp compact local CV diagnostic telemetry sent for
 * Cloud Logging / GCS debug correlation. Never injected into LLM prompts.
 */
export function sanitizeLocalSignals(raw: unknown): ValidatedLocalSignals | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const rec = raw as Record<string, unknown>;
  const out: ValidatedLocalSignals = {};

  const num = (key: string, min: number, max: number, decimals = 3): number | undefined => {
    const v = rec[key];
    if (typeof v !== 'number' || !Number.isFinite(v)) return undefined;
    const clamped = Math.min(max, Math.max(min, v));
    const scale = 10 ** decimals;
    return Math.round(clamped * scale) / scale;
  };
  const int = (key: string, min: number, max: number): number | undefined => {
    const v = rec[key];
    if (typeof v !== 'number' || !Number.isFinite(v)) return undefined;
    return Math.min(max, Math.max(min, Math.round(v)));
  };
  const str = (key: string, maxLen = 64): string | undefined => {
    const v = rec[key];
    if (typeof v !== 'string') return undefined;
    const cleaned = v
      .replace(/[\r\n\t\x00-\x1f\x7f]/g, ' ')
      .replace(/[^A-Za-z0-9:.,_ -]/g, '')
      .trim()
      .slice(0, maxLen);
    return cleaned || undefined;
  };
  const bool = (key: string): boolean | undefined => {
    const v = rec[key];
    return typeof v === 'boolean' ? v : undefined;
  };

  const assign = <K extends keyof ValidatedLocalSignals>(
    k: K,
    val: ValidatedLocalSignals[K]
  ) => {
    if (val !== undefined) out[k] = val;
  };

  assign('motionScore', num('motionScore', 0, 1, 3));
  assign('maxDiff', num('maxDiff', 0, 1, 3));
  assign('secondMaxDiff', num('secondMaxDiff', 0, 1, 3));
  assign('changedCount', int('changedCount', 0, 64));
  assign('topDiffs', str('topDiffs', 64));
  assign('neuralDisagreeCount', int('neuralDisagreeCount', 0, 64));
  assign('maxNeuralDisagree', num('maxNeuralDisagree', 0, 1, 3));
  assign('topNeuralDisagree', str('topNeuralDisagree', 64));
  assign('topNeuralSaw', str('topNeuralSaw', 64));
  assign('knownDoubtCount', int('knownDoubtCount', 0, 64));
  assign('triggerRule', str('triggerRule', 32));
  assign('triggerMove', str('triggerMove', 8));
  assign('rimMaxFrac', num('rimMaxFrac', 0, 1, 3));
  assign('rimQuarterFrac', num('rimQuarterFrac', 0, 1, 3));
  assign('rimTopFrac', num('rimTopFrac', 0, 1, 3));
  assign('rimBottomFrac', num('rimBottomFrac', 0, 1, 3));
  assign('rimLeftFrac', num('rimLeftFrac', 0, 1, 3));
  assign('rimRightFrac', num('rimRightFrac', 0, 1, 3));
  assign('dLuma', num('dLuma', -255, 255, 2));
  assign('uncertainMs', int('uncertainMs', 0, 3_600_000));
  assign('msSinceLastHand', int('msSinceLastHand', 0, 3_600_000));
  assign('haloDeferMs', int('haloDeferMs', 0, 3_600_000));
  assign('wouldShadowVeto', bool('wouldShadowVeto'));
  assign('sawHandSinceRef', bool('sawHandSinceRef'));

  return Object.keys(out).length > 0 ? out : undefined;
}

/** Extract JSON object from raw LLM content, tolerating markdown code fences or stray text. */
export function extractJsonFromModelOutput(rawText: string): Record<string, unknown> {
  const trimmed = rawText.trim();
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(trimmed);
  const candidate = fenced ? fenced[1].trim() : trimmed;

  try {
    const parsed = JSON.parse(candidate);
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
    // Try extracting outermost { ... } slice
  }

  const start = candidate.indexOf('{');
  const end = candidate.lastIndexOf('}');
  if (start >= 0 && end > start) {
    const parsed = JSON.parse(candidate.slice(start, end + 1));
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
  }

  throw new Error('Model response did not contain a valid JSON object.');
}

function parseCornerPoint(raw: unknown): NormalizedPoint | null {
  if (Array.isArray(raw) && raw.length >= 2) {
    const x = parseStrictFiniteNumber(raw[0]);
    const y = parseStrictFiniteNumber(raw[1]);
    if (x === null || y === null) return null;
    return [x, y];
  }
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    const obj = raw as Record<string, unknown>;
    const x = parseStrictFiniteNumber(obj.x);
    const y = parseStrictFiniteNumber(obj.y);
    if (x === null || y === null) return null;
    return [x, y];
  }
  return null;
}

export function normalizeModelCorners(rawCorners: unknown): BoardCorners | null {
  let pts: (NormalizedPoint | null)[] = [];

  if (Array.isArray(rawCorners) && rawCorners.length === 4) {
    pts = rawCorners.map(parseCornerPoint);
  } else if (rawCorners && typeof rawCorners === 'object') {
    const rec = rawCorners as Record<string, unknown>;
    pts = [
      parseCornerPoint(rec.a8),
      parseCornerPoint(rec.h8),
      parseCornerPoint(rec.h1),
      parseCornerPoint(rec.a1),
    ];
  } else {
    return null;
  }

  if (pts.some((p) => p === null)) return null;
  const validPts = pts as NormalizedPoint[];

  // Determine coordinate scale: if any coordinate > 1.5, treat as 0..1000 scale
  const maxVal = Math.max(...validPts.flatMap(([x, y]) => [Math.abs(x), Math.abs(y)]));
  const scale = maxVal > 1.5 ? 1000 : 1;
  const minAllowed = scale === 1000 ? -50 : -0.05;
  const maxAllowed = scale === 1000 ? 1050 : 1.05;

  for (const [x, y] of validPts) {
    if (x < minAllowed || x > maxAllowed || y < minAllowed || y > maxAllowed) {
      return null;
    }
  }

  const normalized = validPts.map(([x, y]): NormalizedPoint => [
    clamp01(x / scale),
    clamp01(y / scale),
  ]) as BoardCorners;

  if (!isConvexQuad(normalized, 0.01)) return null;

  // Enforce physically valid clockwise winding [a8 -> h8 -> h1 -> a1] in image coords (+x right, +y down).
  // Reject CCW quads cleanly instead of silently rotating/swapping corners.
  let signedArea2 = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = normalized[i];
    const p1 = normalized[(i + 1) % 4];
    signedArea2 += p0[0] * p1[1] - p1[0] * p0[1];
  }
  if (signedArea2 <= 0) {
    return null;
  }
  return normalized;
}

export function normalizeModelResponse(
  rawText: string,
  meta: {
    mode: VisionProxyMode;
    model: string;
    latencyMs: number;
    fallbackOrientation: 'white' | 'black';
    usage?: VisionUsageMetrics | null;
    allowedUcis?: ReadonlySet<string>;
    expectedFen?: string;
    hasExpectedDiagram?: boolean;
  }
): NormalizedVisionResult {
  const obj = extractJsonFromModelOutput(rawText);
  if (Object.keys(obj).length === 0) {
    throw new Error('Model returned an empty JSON object.');
  }

  const boardVisible = typeof obj.boardVisible === 'boolean' ? obj.boardVisible : true;
  const handPresent = typeof obj.handPresent === 'boolean' ? obj.handPresent : false;
  const orientation: 'white' | 'black' =
    obj.orientation === 'black'
      ? 'black'
      : obj.orientation === 'white'
        ? 'white'
        : meta.fallbackOrientation;

  const corners = normalizeModelCorners(obj.corners);

  let fenPlacement: string | null = null;
  if (typeof obj.fenPlacement === 'string' && obj.fenPlacement.trim()) {
    const placement = obj.fenPlacement.trim().split(/\s+/)[0];
    if (isValidFenPlacement(placement)) {
      fenPlacement = placement;
    }
  } else if (typeof obj.fen === 'string' && obj.fen.trim()) {
    const placement = obj.fen.trim().split(/\s+/)[0];
    if (isValidFenPlacement(placement)) {
      fenPlacement = placement;
    }
  }

  let matchesExpected = typeof obj.matchesExpected === 'boolean' ? obj.matchesExpected : null;

  const discrepancies: VisionDiscrepancy[] = [];
  if (Array.isArray(obj.discrepancies)) {
    for (const item of obj.discrepancies.slice(0, 64)) {
      if (!item || typeof item !== 'object') continue;
      const d = item as Record<string, unknown>;
      const sq = typeof d.square === 'string' ? d.square.trim().toLowerCase() : '';
      if (!/^[a-h][1-8]$/.test(sq)) continue;
      discrepancies.push({
        square: sq,
        expected: typeof d.expected === 'string' ? d.expected.trim().slice(0, 16) : 'Unknown',
        observed: typeof d.observed === 'string' ? d.observed.trim().slice(0, 16) : 'Unknown',
      });
    }
  }

  const expectedPlacement = meta.expectedFen ? meta.expectedFen.trim().split(/\s+/)[0] : undefined;
  const expectedBoard = expectedPlacement ? expandFenPlacement(expectedPlacement) : null;
  const parsedChanges: VisionDiscrepancy[] = [];
  let hadUnparsedChange = false;
  let hadConflictingDuplicate = false;

  if (Array.isArray(obj.changes)) {
    const seenBySquare = new Map<string, { item: VisionDiscrepancy; mapped: string }>();
    for (const item of obj.changes.slice(0, 64)) {
      if (!item || typeof item !== 'object') {
        hadUnparsedChange = true;
        continue;
      }
      const d = item as Record<string, unknown>;
      const sq = typeof d.square === 'string' ? d.square.trim().toLowerCase() : '';
      const obsStr = typeof d.observed === 'string' ? d.observed.trim().slice(0, 16) : '';
      const mapped = obsStr ? mapPieceToken(obsStr) : undefined;
      if (!/^[a-h][1-8]$/.test(sq) || mapped === undefined) {
        hadUnparsedChange = true;
        continue;
      }
      const existing = seenBySquare.get(sq);
      if (existing) {
        if (existing.mapped !== mapped) {
          hadConflictingDuplicate = true;
        }
        continue;
      }
      seenBySquare.set(sq, {
        item: {
          square: sq,
          expected: typeof d.expected === 'string' ? d.expected.trim().slice(0, 16) : 'Unknown',
          observed: obsStr,
        },
        mapped,
      });
    }
    for (const [sq, entry] of seenBySquare.entries()) {
      if (expectedBoard) {
        const idx = (8 - Number(sq[1])) * 8 + (sq.charCodeAt(0) - 97);
        if (expectedBoard[idx] === entry.mapped) {
          // Ignore non-conflicting no-op entries where observed already matches expectedFen on that square
          continue;
        }
      }
      parsedChanges.push(entry.item);
    }
    if (discrepancies.length === 0 && parsedChanges.length > 0 && !hadConflictingDuplicate) {
      discrepancies.push(...parsedChanges);
    }
  }

  if (meta.mode === 'resync') {
    if (handPresent || !boardVisible) {
      fenPlacement = null;
      matchesExpected = null;
      discrepancies.length = 0;
    } else if (Array.isArray(obj.changes) && meta.expectedFen && expectedPlacement) {
      const shouldApplyChanges = Boolean(meta.hasExpectedDiagram) || !fenPlacement;
      if (hadConflictingDuplicate || hadUnparsedChange) {
        fenPlacement = null;
      } else if (shouldApplyChanges) {
        const patched = applySquareChangesToFen(meta.expectedFen, parsedChanges);
        if (patched) {
          const changedFromExpected = patched !== expectedPlacement;
          if (matchesExpected === false && !changedFromExpected) {
            fenPlacement = null;
          } else {
            fenPlacement = patched;
            if (changedFromExpected) {
              matchesExpected = false;
            } else if (matchesExpected === null) {
              matchesExpected = true;
            }
          }
        }
      }
    } else if (meta.hasExpectedDiagram && matchesExpected === true && meta.expectedFen && !fenPlacement) {
      const unchanged = applySquareChangesToFen(meta.expectedFen, []);
      if (unchanged) {
        fenPlacement = unchanged;
      }
    }
  }

  const suggestedHint =
    typeof obj.suggestedHint === 'string' && obj.suggestedHint.trim()
      ? obj.suggestedHint.trim().slice(0, 240)
      : null;

  const rawVerdict = typeof obj.verdict === 'string' ? obj.verdict.trim().toLowerCase() : '';
  const verdict: DisambiguationVerdict | null = VALID_VERDICTS.has(rawVerdict)
    ? (rawVerdict as DisambiguationVerdict)
    : null;

  const rawUci = typeof obj.uci === 'string' ? obj.uci.trim().toLowerCase() : '';
  let detectedUci = /^[a-h][1-8][a-h][1-8][qrbn]?$/.test(rawUci) ? rawUci : null;

  if (meta.mode === 'disambiguate') {
    if (!verdict) {
      throw new Error('Disambiguate response missing a valid verdict.');
    }
    if (
      verdict === 'matched_legal_move' ||
      verdict === 'matched_opponent_move' ||
      verdict === 'matched_opponent_and_player_move'
    ) {
      if (!detectedUci) {
        throw new Error(`Disambiguate verdict "${verdict}" requires a valid UCI move.`);
      }
      if (meta.allowedUcis && meta.allowedUcis.size > 0 && !meta.allowedUcis.has(detectedUci)) {
        throw new Error(
          `Disambiguate UCI "${detectedUci}" is not in the allowed legal move set.`
        );
      }
    } else if (verdict === 'unchanged') {
      if (detectedUci !== null) {
        throw new Error('Contradictory disambiguate verdict: "unchanged" returned a UCI move.');
      }
    } else {
      detectedUci = null;
    }
  }

  const rawConf = parseStrictFiniteNumber(obj.confidence);
  const confidence =
    rawConf !== null
      ? clamp01(rawConf > 1 ? rawConf / 100 : rawConf)
      : boardVisible
        ? 0.75
        : 0.2;

  const issues: string[] = [];
  if (Array.isArray(obj.issues)) {
    for (const entry of obj.issues.slice(0, 8)) {
      if (typeof entry === 'string' && entry.trim()) {
        issues.push(entry.trim().slice(0, 140));
      }
    }
  }

  return {
    ok: true,
    mode: meta.mode,
    model: meta.model,
    boardVisible,
    handPresent,
    orientation,
    corners,
    fenPlacement,
    matchesExpected,
    discrepancies,
    suggestedHint,
    verdict,
    detectedUci,
    confidence,
    issues,
    latencyMs: Math.round(meta.latencyMs),
    usage: meta.usage ?? null,
  };
}

/* ============================================================================
 * In-Memory Per-IP Sliding Window Rate Limiter
 * ========================================================================== */

interface RateBucket {
  minuteHits: number[];
  hourHits: number[];
}

export class SlidingWindowRateLimiter {
  private readonly buckets = new Map<string, RateBucket>();
  private readonly maxPerMinute: number;
  private readonly maxPerHour: number;
  private readonly maxBuckets: number;
  private readonly sweepIntervalMs: number;
  private lastSweepMs = 0;

  constructor(
    maxPerMinute = 20,
    maxPerHour = 120,
    maxBuckets = 2000,
    sweepIntervalMs = 30_000
  ) {
    this.maxPerMinute = maxPerMinute;
    this.maxPerHour = maxPerHour;
    this.maxBuckets = Math.max(1, maxBuckets);
    this.sweepIntervalMs = Math.max(0, sweepIntervalMs);
  }

  get size(): number {
    return this.buckets.size;
  }

  private sweepExpired(nowMs: number, oneHourAgo: number): void {
    if (nowMs - this.lastSweepMs < this.sweepIntervalMs) return;
    this.lastSweepMs = nowMs;
    for (const [k, b] of this.buckets) {
      if (b.hourHits.length === 0 || b.hourHits[b.hourHits.length - 1] <= oneHourAgo) {
        this.buckets.delete(k);
      }
    }
  }

  peek(key: string, nowMs = Date.now()): { allowed: boolean; retryAfterSec?: number } {
    const bucket = this.buckets.get(key);
    if (!bucket) return { allowed: true };

    const oneMinuteAgo = nowMs - 60_000;
    const oneHourAgo = nowMs - 3_600_000;
    bucket.minuteHits = bucket.minuteHits.filter((t) => t > oneMinuteAgo);
    bucket.hourHits = bucket.hourHits.filter((t) => t > oneHourAgo);

    if (bucket.minuteHits.length >= this.maxPerMinute) {
      const oldest = bucket.minuteHits[0];
      return {
        allowed: false,
        retryAfterSec: Math.max(1, Math.ceil((oldest + 60_000 - nowMs) / 1000)),
      };
    }
    if (bucket.hourHits.length >= this.maxPerHour) {
      const oldest = bucket.hourHits[0];
      return {
        allowed: false,
        retryAfterSec: Math.max(1, Math.ceil((oldest + 3_600_000 - nowMs) / 1000)),
      };
    }
    return { allowed: true };
  }

  checkAndConsume(key: string, nowMs = Date.now()): { allowed: boolean; retryAfterSec?: number } {
    const oneMinuteAgo = nowMs - 60_000;
    const oneHourAgo = nowMs - 3_600_000;

    let bucket = this.buckets.get(key);
    if (!bucket) {
      if (this.buckets.size >= this.maxBuckets) {
        this.sweepExpired(nowMs, oneHourAgo);
        while (this.buckets.size >= this.maxBuckets) {
          const oldestKey = this.buckets.keys().next().value;
          if (oldestKey === undefined) break;
          this.buckets.delete(oldestKey);
        }
      }
      bucket = { minuteHits: [], hourHits: [] };
      this.buckets.set(key, bucket);
    }

    bucket.minuteHits = bucket.minuteHits.filter((t) => t > oneMinuteAgo);
    bucket.hourHits = bucket.hourHits.filter((t) => t > oneHourAgo);

    if (bucket.minuteHits.length >= this.maxPerMinute) {
      const oldest = bucket.minuteHits[0];
      return { allowed: false, retryAfterSec: Math.max(1, Math.ceil((oldest + 60_000 - nowMs) / 1000)) };
    }
    if (bucket.hourHits.length >= this.maxPerHour) {
      const oldest = bucket.hourHits[0];
      return { allowed: false, retryAfterSec: Math.max(1, Math.ceil((oldest + 3_600_000 - nowMs) / 1000)) };
    }

    bucket.minuteHits.push(nowMs);
    bucket.hourHits.push(nowMs);

    if (this.buckets.size > Math.min(500, this.maxBuckets)) {
      this.sweepExpired(nowMs, oneHourAgo);
    }

    return { allowed: true };
  }
}
