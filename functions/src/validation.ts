import type { VisionProxyMode } from './prompts';

export type NormalizedPoint = [number, number];
export type BoardCorners = [NormalizedPoint, NormalizedPoint, NormalizedPoint, NormalizedPoint];

export const DEFAULT_OPENROUTER_MODEL = 'google/gemini-4-hydrogen';
export const DEFAULT_SHADOW_MODEL = 'google/gemini-4-neon';

export const ALLOWED_OPENROUTER_MODELS = new Set<string>([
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

export interface ValidatedVisionRequest {
  mode: VisionProxyMode;
  imageDataUrl: string;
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
  confidence: number;
  usage: VisionUsageMetrics | null;
  error?: string;
}

export interface VisionShadowComparison {
  shadowModel: string;
  latencyDeltaMs: number;
  orientationMatch: boolean | null;
  meanCornerDelta: number | null;
  fenExactMatch: boolean | null;
  fenDiffSquares: number | null;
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
const VALID_VERDICTS = new Set<string>([
  'matched_opponent_move',
  'matched_opponent_and_player_move',
  'matched_legal_move',
  'unchanged',
  'mismatch',
  'hand_present',
]);
const VALID_PIECE_CHARS = new Set<string>(['p', 'n', 'b', 'r', 'q', 'k', 'P', 'N', 'B', 'R', 'Q', 'K']);

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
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

  return {
    shadowModel: shadow.model,
    latencyDeltaMs: Math.round(shadow.latencyMs - primary.latencyMs),
    orientationMatch: shadow.ok && shadow.orientation ? primary.orientation === shadow.orientation : null,
    meanCornerDelta,
    fenExactMatch,
    fenDiffSquares,
    primaryCostUsd: primary.usage?.costUsd ?? null,
    shadowCostUsd: shadow.usage?.costUsd ?? null,
  };
}

function normalizeImageDataUrl(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > MAX_IMAGE_BASE64_LENGTH) return null;

  if (trimmed.startsWith('data:image/')) {
    const match = /^data:(image\/(?:jpeg|jpg|png|webp));base64,([A-Za-z0-9+/=\s]+)$/.exec(trimmed);
    if (!match) return null;
    const mime = match[1] === 'image/jpg' ? 'image/jpeg' : match[1];
    const b64 = match[2].replace(/\s+/g, '');
    if (b64.length < 100) return null;
    return `data:${mime};base64,${b64}`;
  }

  // Raw base64 fallback — assume JPEG
  const cleaned = trimmed.replace(/\s+/g, '');
  if (!/^[A-Za-z0-9+/=]+$/.test(cleaned) || cleaned.length < 100) return null;
  return `data:image/jpeg;base64,${cleaned}`;
}

function parseHintCorners(raw: unknown): BoardCorners | undefined {
  if (!Array.isArray(raw) || raw.length !== 4) return undefined;
  const pts: NormalizedPoint[] = [];
  for (const item of raw) {
    if (!Array.isArray(item) || item.length !== 2) return undefined;
    const x = Number(item[0]);
    const y = Number(item[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return undefined;
    pts.push([clamp01(x), clamp01(y)]);
  }
  const quad = pts as BoardCorners;
  return isConvexQuad(quad) ? quad : undefined;
}

export function validateVisionRequest(
  body: unknown,
  defaultModel: string
): { ok: true; value: ValidatedVisionRequest } | { ok: false; error: string; status: number } {
  if (!body || typeof body !== 'object') {
    return { ok: false, error: 'Request body must be a JSON object.', status: 400 };
  }
  const rec = body as Record<string, unknown>;

  const modeRaw = typeof rec.mode === 'string' ? rec.mode : 'calibrate';
  if (!VALID_MODES.has(modeRaw)) {
    return {
      ok: false,
      error: `Invalid mode "${modeRaw}". Expected calibrate, resync, or calibrate_and_sync.`,
      status: 400,
    };
  }

  const imageDataUrl = normalizeImageDataUrl(rec.imageBase64 ?? rec.imageDataUrl);
  if (!imageDataUrl) {
    return {
      ok: false,
      error: 'Missing or invalid imageBase64 (JPEG/PNG/WebP base64 up to 1.8MB required).',
      status: 400,
    };
  }

  const requestedModel = typeof rec.model === 'string' ? rec.model.trim() : '';
  const fallbackModel = ALLOWED_OPENROUTER_MODELS.has(defaultModel)
    ? defaultModel
    : DEFAULT_OPENROUTER_MODEL;
  const model = requestedModel
    ? ALLOWED_OPENROUTER_MODELS.has(requestedModel)
      ? requestedModel
      : ''
    : fallbackModel;
  if (!model) {
    return {
      ok: false,
      error: `Model "${requestedModel}" is not in the allowed vision model list.`,
      status: 400,
    };
  }

  let shadowModel: string | undefined;
  if (typeof rec.shadowModel === 'string' && rec.shadowModel.trim()) {
    const reqShadow = rec.shadowModel.trim();
    if (!ALLOWED_OPENROUTER_MODELS.has(reqShadow)) {
      return {
        ok: false,
        error: `Shadow model "${reqShadow}" is not in the allowed vision model list.`,
        status: 400,
      };
    }
    if (reqShadow !== model) {
      shadowModel = reqShadow;
    }
  }

  let expectedFen: string | undefined;
  if (typeof rec.expectedFen === 'string' && rec.expectedFen.trim()) {
    const fenStr = rec.expectedFen.trim().slice(0, 128);
    const placement = fenStr.split(/\s+/)[0];
    if (isValidFenPlacement(placement)) {
      expectedFen = fenStr;
    }
  }

  const expectedOrientation =
    rec.expectedOrientation === 'white' || rec.expectedOrientation === 'black'
      ? rec.expectedOrientation
      : undefined;

  const hintCorners = parseHintCorners(rec.hintCorners);

  let legalMoves: string[] | undefined;
  if (Array.isArray(rec.legalMoves)) {
    const cleaned = rec.legalMoves
      .filter((m): m is string => typeof m === 'string' && m.trim().length >= 4)
      .map((m) => m.trim().slice(0, 24))
      .slice(0, 120);
    if (cleaned.length > 0) legalMoves = cleaned;
  }

  const pendingOpponentMove =
    typeof rec.pendingOpponentMove === 'string' && rec.pendingOpponentMove.trim()
      ? rec.pendingOpponentMove.trim().slice(0, 32)
      : undefined;

  let changedSquaresHint: string[] | undefined;
  if (Array.isArray(rec.changedSquaresHint)) {
    const cleaned = rec.changedSquaresHint
      .filter((s): s is string => typeof s === 'string' && /^[a-h][1-8]$/i.test(s.trim()))
      .map((s) => s.trim().toLowerCase())
      .slice(0, 12);
    if (cleaned.length > 0) changedSquaresHint = cleaned;
  }

  const hasBeforeAfterSplit = Boolean(rec.hasBeforeAfterSplit);
  const hasGridOverlay = Boolean(rec.hasGridOverlay);

  return {
    ok: true,
    value: {
      mode: modeRaw as VisionProxyMode,
      imageDataUrl,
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
    },
  };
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
    const x = Number(raw[0]);
    const y = Number(raw[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    return [x, y];
  }
  if (raw && typeof raw === 'object') {
    const obj = raw as Record<string, unknown>;
    const x = Number(obj.x);
    const y = Number(obj.y);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    return [x, y];
  }
  return null;
}

function normalizeModelCorners(rawCorners: unknown): BoardCorners | null {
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

  const normalized = validPts.map(([x, y]): NormalizedPoint => [
    clamp01(x / scale),
    clamp01(y / scale),
  ]) as BoardCorners;

  if (!isConvexQuad(normalized, 0.01)) return null;

  // Enforce physically valid clockwise winding [a8 -> h8 -> h1 -> a1] in image coords (+x right, +y down).
  // A rear camera never mirror-reflects a physical board; CCW winding means the model swapped a<->h files.
  let signedArea2 = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = normalized[i];
    const p1 = normalized[(i + 1) % 4];
    signedArea2 += p0[0] * p1[1] - p1[0] * p0[1];
  }
  if (signedArea2 < 0) {
    // Swap a8 <-> h8 and a1 <-> h1 to restore clockwise [a8, h8, h1, a1] while preserving rank 8 vs rank 1
    return [normalized[1], normalized[0], normalized[3], normalized[2]];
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
  }
): NormalizedVisionResult {
  const obj = extractJsonFromModelOutput(rawText);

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

  const matchesExpected = typeof obj.matchesExpected === 'boolean' ? obj.matchesExpected : null;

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

  const suggestedHint =
    typeof obj.suggestedHint === 'string' && obj.suggestedHint.trim()
      ? obj.suggestedHint.trim().slice(0, 240)
      : null;

  const rawVerdict = typeof obj.verdict === 'string' ? obj.verdict.trim().toLowerCase() : '';
  const verdict: DisambiguationVerdict | null = VALID_VERDICTS.has(rawVerdict)
    ? (rawVerdict as DisambiguationVerdict)
    : null;

  const rawUci = typeof obj.uci === 'string' ? obj.uci.trim().toLowerCase() : '';
  const detectedUci = /^[a-h][1-8][a-h][1-8][qrbn]?$/.test(rawUci) ? rawUci : null;

  const rawConf = Number(obj.confidence);
  const confidence = Number.isFinite(rawConf)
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

  constructor(maxPerMinute = 20, maxPerHour = 120) {
    this.maxPerMinute = maxPerMinute;
    this.maxPerHour = maxPerHour;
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

    if (this.buckets.size > 500) {
      for (const [k, b] of this.buckets) {
        if (b.hourHits.length === 0 || b.hourHits[b.hourHits.length - 1] <= oneHourAgo) {
          this.buckets.delete(k);
        }
      }
    }

    return { allowed: true };
  }
}
