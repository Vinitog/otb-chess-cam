/**
 * Pure TypeScript Maia-3 encoding, decoding, mirroring, legal-move masking,
 * sampling, value-head evaluation, and worker protocol types.
 *
 * Zero DOM / Web Worker dependencies so it can be unit-tested in Node/Vitest
 * and imported safely in both the main thread and Web Workers.
 *
 * Verified against UofT CSSLab Maia-3 (Family A ONNX contract):
 * - Inputs:
 *   - `tokens`: float32 [batch, 64, 12] (a1=0..h8=63, channels PNBRQKpnbrqk)
 *   - `elo_self`: float32 [batch]
 *   - `elo_oppo`: float32 [batch]
 * - Outputs:
 *   - `logits_move`: float32 [batch, 4352] (0..4095 normal, 4096..4351 rank7->8 promos)
 *   - `logits_value`: float32 [batch, 3] ([loss, draw, win] for side to move)
 */

import { Chess } from 'chess.js';
import type { PlayerColor, PromotionPiece } from '../types/index.ts';

/* ============================================================================
 * Model Registry & Shared Worker Protocol Types
 * ========================================================================== */

export type Maia3ModelTier = '5m' | '23m';

export type Maia3ExecutionProvider = 'webgpu' | 'wasm';

export interface Maia3ModelSpec {
  tier: Maia3ModelTier;
  label: string;
  url: string;
  fallbackUrls: readonly string[];
  approxBytes: number;
}

export const MAIA3_MODELS: Record<Maia3ModelTier, Maia3ModelSpec> = {
  '5m': {
    tier: '5m',
    label: 'Maia-3 5M (Fast / Mobile, 10.8 MB)',
    url: 'https://huggingface.co/bqrio/maia3-onnx/resolve/main/maia3-5m.fp16.onnx',
    fallbackUrls: [],
    approxBytes: 10_755_531,
  },
  '23m': {
    tier: '23m',
    label: 'Maia-3 23M (High Accuracy, 45.8 MB)',
    url: 'https://huggingface.co/bqrio/maia3-onnx/resolve/main/maia3-23m.fp16.onnx',
    fallbackUrls: [
      'https://raw.githubusercontent.com/CSSLab/maia-platform-frontend/main/public/maia3/maia3_simplified.onnx',
    ],
    approxBytes: 45_790_054,
  },
};

export type Maia3LoadStatus =
  | 'idle'
  | 'downloading'
  | 'initializing'
  | 'ready'
  | 'fallback'
  | 'error';

export interface Maia3LoadProgress {
  status: Maia3LoadStatus;
  /** Download / initialization progress in [0, 100]. */
  percent: number;
  loadedBytes: number;
  totalBytes: number;
  fromCache: boolean;
  modelTier: Maia3ModelTier;
  provider: Maia3ExecutionProvider | null;
  error?: string;
}

/* ============================================================================
 * Maia-3 Tensor & Vocabulary Constants
 * ========================================================================== */

export const MAIA3_NUM_SQUARES = 64;
export const MAIA3_NUM_PIECE_CHANNELS = 12;
export const MAIA3_TOKEN_SIZE = MAIA3_NUM_SQUARES * MAIA3_NUM_PIECE_CHANNELS; // 768
export const MAIA3_VOCAB_SIZE = 4352;
export const MAIA3_PROMOTION_OFFSET = 4096;

/** Calibrated continuous Elo bounds exposed to UI / users. */
export const MAIA3_ELO_MIN = 600;
export const MAIA3_ELO_MAX = 2600;
/** Hard Elo clamp accepted by the ONNX graph. */
export const MAIA3_MODEL_ELO_MIN = 0;
export const MAIA3_MODEL_ELO_MAX = 5000;

/**
 * Exact 12-channel piece ordering for Maia-3 board tokens:
 * 0..5 = White P, N, B, R, Q, K
 * 6..11 = Black p, n, b, r, q, k
 */
export const MAIA3_PIECE_CHANNELS = [
  'P',
  'N',
  'B',
  'R',
  'Q',
  'K',
  'p',
  'n',
  'b',
  'r',
  'q',
  'k',
] as const;

const PIECE_CHANNEL_INDEX: Record<string, number> = {
  P: 0,
  N: 1,
  B: 2,
  R: 3,
  Q: 4,
  K: 5,
  p: 6,
  n: 7,
  b: 8,
  r: 9,
  q: 10,
  k: 11,
};

/** Exact promotion piece ordering in indices 4096..4351. */
export const MAIA3_PROMO_PIECES: readonly PromotionPiece[] = ['q', 'r', 'b', 'n'] as const;

const PROMO_CHAR_INDEX: Record<string, number> = {
  q: 0,
  r: 1,
  b: 2,
  n: 3,
};

/* ============================================================================
 * Codec & Inference Result Types
 * ========================================================================== */

export interface Maia3LegalMoveEntry {
  /** Move UCI in the original board's POV (e.g. 'e7e5', 'e2e1q'). */
  uci: string;
  /** Move SAN in the original board's POV (e.g. 'e5', 'e1=Q+', 'O-O'). */
  san: string;
  /** Move UCI in Maia-3's normalized White-to-move POV (e.g. 'e2e4', 'e7e8q'). */
  mirroredUci: string;
  /** Deterministic index into logits_move [0..4351]. */
  index: number;
}

export interface PreparedMaia3Position {
  originalFen: string;
  /** White-to-move FEN fed into Maia-3 (vertically mirrored if Black was to move). */
  normalizedFen: string;
  mirrored: boolean;
  turn: PlayerColor;
  /** Flattened [64, 12] float32 board token tensor. */
  tokens: Float32Array;
  legalMoves: Maia3LegalMoveEntry[];
}

export interface Maia3ScoredMove extends Maia3LegalMoveEntry {
  /** Raw unscaled logit from logits_move[index]. */
  logit: number;
  /** Calibrated softmax probability over legal moves at temperature=1.0. */
  probability: number;
}

export interface Maia3ValueEval {
  /** Side-to-move loss probability from softmax(logits_value)[0]. */
  lossProb: number;
  /** Side-to-move draw probability from softmax(logits_value)[1]. */
  drawProb: number;
  /** Side-to-move win probability from softmax(logits_value)[2]. */
  winProb: number;
  /** Side-to-move expected score: winProb + 0.5 * drawProb in [0, 1]. */
  expectedScore: number;
  /** White POV expected score in [0, 1] (flipped when Black to move). */
  whiteWinProb: number;
  /** Active color of the evaluated position. */
  turn: PlayerColor;
}

export interface Maia3SamplingOptions {
  /**
   * Sampling temperature:
   * - `<= 0` (default): deterministic argmax over legal moves.
   * - `> 0`: softmax(legalLogits / temperature), optionally filtered by `topP`.
   */
  temperature?: number;
  /**
   * Optional nucleus (top-p) threshold in `(0, 1]`. Always retains at least top-1.
   * Only applied when `temperature > 0`.
   */
  topP?: number;
  /** Optional random number generator returning [0, 1) for deterministic testing. */
  rng?: () => number;
}

export interface Maia3InferenceResult {
  /** Selected legal move, or null if the position has no legal moves (mate/stalemate). */
  move: Maia3ScoredMove | null;
  /** All legal moves sorted descending by logit/probability. */
  topMoves: Maia3ScoredMove[];
  /** Decoded [loss, draw, win] value head output. */
  value: Maia3ValueEval;
}

/* ============================================================================
 * Worker Message Protocol
 * ========================================================================== */

export type Maia3WorkerRequest =
  | {
      type: 'init';
      requestId: number;
      modelTier: Maia3ModelTier;
      modelUrl?: string;
    }
  | {
      type: 'predict';
      requestId: number;
      fen: string;
      eloSelf: number;
      eloOppo: number;
      temperature?: number;
      topP?: number;
    }
  | {
      type: 'dispose';
      requestId: number;
    };

export type Maia3WorkerResponse =
  | {
      type: 'progress';
      progress: Maia3LoadProgress;
    }
  | {
      type: 'ready';
      requestId: number;
      modelTier: Maia3ModelTier;
      provider: Maia3ExecutionProvider;
      fromCache: boolean;
    }
  | {
      type: 'prediction';
      requestId: number;
      result: Maia3InferenceResult;
      latencyMs: number;
      provider: Maia3ExecutionProvider;
    }
  | {
      type: 'disposed';
      requestId: number;
    }
  | {
      type: 'error';
      requestId?: number;
      message: string;
      code?: string;
    };

/* ============================================================================
 * Elo Clamping & Square Indexing (a1 = 0 .. h8 = 63)
 * ========================================================================== */

export const DEFAULT_MAIA3_ELO = 1000;

export function clampMaia3Elo(elo: number): number {
  if (!Number.isFinite(elo)) return DEFAULT_MAIA3_ELO;
  return Math.max(MAIA3_ELO_MIN, Math.min(MAIA3_ELO_MAX, Math.round(elo)));
}

export function clampModelElo(elo: number): number {
  if (!Number.isFinite(elo)) return DEFAULT_MAIA3_ELO;
  return Math.max(MAIA3_MODEL_ELO_MIN, Math.min(MAIA3_MODEL_ELO_MAX, elo));
}

/**
 * Convert algebraic square ('a1'..'h8') to Maia-3 / python-chess square index:
 * a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., a8 = 56, ..., h8 = 63.
 */
export function squareToMaia3Index(square: string): number {
  if (square.length !== 2) {
    throw new Error(`Invalid algebraic square: "${square}"`);
  }
  const file = square.charCodeAt(0) - 97; // 'a' = 97 -> 0..7
  const rank = square.charCodeAt(1) - 49; // '1' = 49 -> 0..7
  if (file < 0 || file > 7 || rank < 0 || rank > 7) {
    throw new Error(`Square out of bounds: "${square}"`);
  }
  return rank * 8 + file;
}

/**
 * Convert Maia-3 square index (0..63, a1=0..h8=63) back to algebraic square.
 */
export function maia3IndexToSquare(index: number): string {
  if (!Number.isInteger(index) || index < 0 || index >= MAIA3_NUM_SQUARES) {
    throw new RangeError(`Maia-3 square index out of range [0..63]: ${index}`);
  }
  const file = index & 7;
  const rank = index >> 3;
  return String.fromCharCode(97 + file) + String.fromCharCode(49 + rank);
}

/* ============================================================================
 * Vertical Mirroring for Black-to-Move Positions
 * ========================================================================== */

/**
 * Mirror an algebraic square vertically across ranks (rank r -> 9 - r, same file).
 * Examples: 'e2' <-> 'e7', 'a1' <-> 'a8', 'h4' <-> 'h5'.
 */
export function mirrorSquare(square: string): string {
  if (square.length !== 2) {
    throw new Error(`Invalid algebraic square: "${square}"`);
  }
  const fileCode = square.charCodeAt(0);
  const rankNum = square.charCodeAt(1) - 48; // '1'..'8' -> 1..8
  if (fileCode < 97 || fileCode > 104 || rankNum < 1 || rankNum > 8) {
    throw new Error(`Square out of bounds: "${square}"`);
  }
  return square[0] + String(9 - rankNum);
}

/**
 * Mirror a UCI move vertically (flips ranks of from/to squares, preserves promotion piece).
 * Examples: 'e7e5' <-> 'e2e4', 'e8g8' <-> 'e1g1', 'e2e1q' <-> 'e7e8q'.
 */
export function mirrorUci(uci: string): string {
  const normalized = uci.trim().toLowerCase();
  if (normalized.length !== 4 && normalized.length !== 5) {
    throw new Error(`Invalid UCI move: "${uci}"`);
  }
  const from = mirrorSquare(normalized.slice(0, 2));
  const to = mirrorSquare(normalized.slice(2, 4));
  const promo = normalized.length === 5 ? normalized[4] : '';
  if (promo && !(promo in PROMO_CHAR_INDEX)) {
    throw new Error(`Invalid promotion piece in UCI move: "${uci}"`);
  }
  return from + to + promo;
}

function swapPieceCase(ch: string): string {
  const code = ch.charCodeAt(0);
  if (code >= 65 && code <= 90) {
    return String.fromCharCode(code + 32); // A-Z -> a-z
  }
  if (code >= 97 && code <= 122) {
    return String.fromCharCode(code - 32); // a-z -> A-Z
  }
  return ch;
}

function mirrorCastlingRights(castling: string): string {
  if (!castling || castling === '-') return '-';
  const swapped = new Set<string>();
  for (let i = 0; i < castling.length; i++) {
    swapped.add(swapPieceCase(castling[i]));
  }
  let out = '';
  for (const right of ['K', 'Q', 'k', 'q']) {
    if (swapped.has(right)) out += right;
  }
  return out || '-';
}

/**
 * Vertically mirror a FEN string so colors are swapped and the board is flipped rank-wise:
 * - Ranks reversed (rank 8 <-> rank 1) and piece case swapped (White <-> Black)
 * - Active color flipped ('w' <-> 'b')
 * - Castling rights swapped ('K'<->'k', 'Q'<->'q') in canonical 'KQkq' order
 * - En passant square mirrored ('e3' <-> 'e6')
 * - Halfmove & fullmove clocks preserved
 */
export function mirrorFen(fen: string): string {
  const parts = fen.trim().split(/\s+/);
  if (parts.length < 2) {
    throw new Error(`Invalid FEN string: "${fen}"`);
  }

  const ranks = parts[0].split('/');
  if (ranks.length !== 8) {
    throw new Error(`Invalid FEN board placement (expected 8 ranks): "${fen}"`);
  }

  const mirroredRanks = new Array<string>(8);
  for (let i = 0; i < 8; i++) {
    const src = ranks[7 - i];
    let dst = '';
    for (let j = 0; j < src.length; j++) {
      dst += swapPieceCase(src[j]);
    }
    mirroredRanks[i] = dst;
  }

  const activeColor = parts[1] === 'w' ? 'b' : parts[1] === 'b' ? 'w' : null;
  if (!activeColor) {
    throw new Error(`Invalid FEN active color "${parts[1]}" in "${fen}"`);
  }

  const castling = parts.length > 2 ? mirrorCastlingRights(parts[2]) : '-';
  const ep = parts.length > 3 && parts[3] !== '-' ? mirrorSquare(parts[3]) : '-';

  const rest = parts.slice(4);
  if (rest.length > 0) {
    return `${mirroredRanks.join('/')} ${activeColor} ${castling} ${ep} ${rest.join(' ')}`;
  }
  return `${mirroredRanks.join('/')} ${activeColor} ${castling} ${ep}`;
}

export function getFenTurn(fen: string): PlayerColor {
  const parts = fen.trim().split(/\s+/);
  if (parts[1] === 'w' || parts[1] === 'b') {
    return parts[1];
  }
  throw new Error(`Invalid FEN active color in "${fen}"`);
}

/**
 * Normalize a FEN to Maia-3's White-to-move perspective (mirrors if Black to move).
 */
export function normalizeFenForMaia3(fen: string): {
  normalizedFen: string;
  mirrored: boolean;
  turn: PlayerColor;
} {
  const turn = getFenTurn(fen);
  if (turn === 'b') {
    return {
      normalizedFen: mirrorFen(fen),
      mirrored: true,
      turn,
    };
  }
  return {
    normalizedFen: fen.trim(),
    mirrored: false,
    turn,
  };
}

/* ============================================================================
 * Board Tokenization: Float32Array(64 * 12)
 * ========================================================================== */

/**
 * Encode a FEN's piece placement directly into Maia-3's `[64, 12]` float32 tensor.
 *
 * Square ordering: `a1 = 0 .. h1 = 7, a2 = 8 .. h8 = 63` (python-chess order).
 * Piece channels:  `0..11` = `P, N, B, R, Q, K, p, n, b, r, q, k`.
 *
 * Note: This encodes the FEN as given without auto-mirroring. For Black-to-move
 * inference, call `mirrorFen(fen)` first or use `prepareMaia3Position(fen)`.
 */
export function tokenizeBoard(fen: string): Float32Array {
  const boardPart = fen.trim().split(/\s+/)[0];
  const ranks = boardPart.split('/');
  if (ranks.length !== 8) {
    throw new Error(`Invalid FEN board placement: "${fen}"`);
  }

  const tokens = new Float32Array(MAIA3_TOKEN_SIZE);

  for (let fenRankIdx = 0; fenRankIdx < 8; fenRankIdx++) {
    const rank = 7 - fenRankIdx; // fenRankIdx 0 is rank 8 -> rank=7; fenRankIdx 7 is rank 1 -> rank=0
    const rankStr = ranks[fenRankIdx];
    let file = 0;

    for (let i = 0; i < rankStr.length; i++) {
      const ch = rankStr[i];
      const code = ch.charCodeAt(0);
      if (code >= 49 && code <= 56) {
        // '1'..'8'
        file += code - 48;
      } else {
        const pieceIdx = PIECE_CHANNEL_INDEX[ch];
        if (pieceIdx === undefined) {
          throw new Error(`Unexpected FEN piece character "${ch}" in "${fen}"`);
        }
        if (file > 7) {
          throw new Error(`FEN rank overflow in "${rankStr}"`);
        }
        const sq = rank * 8 + file;
        tokens[sq * MAIA3_NUM_PIECE_CHANNELS + pieceIdx] = 1.0;
        file += 1;
      }
    }

    if (file !== 8) {
      throw new Error(`FEN rank "${rankStr}" has ${file} files (expected 8)`);
    }
  }

  return tokens;
}

/* ============================================================================
 * Deterministic 4352-Move Index Codec
 * ========================================================================== */

/**
 * Map a normalized (White-to-move) UCI move string to its deterministic Maia-3
 * policy index in `0..4351`, or `-1` if the move is outside the Maia-3 vocabulary
 * (for example Black-POV rank 2 -> rank 1 promotions like `e2e1q`).
 *
 * Layout:
 * - `0..4095`:    `fromSq * 64 + toSq` (a1a1=0 .. h8h8=4095)
 * - `4096..4351`: `4096 + (fromFile * 8 + toFile) * 4 + promoIdx`
 *                 for rank 7 -> rank 8 promotions with `promoIdx` for `q,r,b,n` = `0,1,2,3`.
 */
export function uciToMaia3Index(uci: string): number {
  const normalized = uci.trim().toLowerCase();
  if (normalized.length !== 4 && normalized.length !== 5) {
    return -1;
  }

  const fromFile = normalized.charCodeAt(0) - 97;
  const fromRank = normalized.charCodeAt(1) - 49;
  const toFile = normalized.charCodeAt(2) - 97;
  const toRank = normalized.charCodeAt(3) - 49;

  if (
    fromFile < 0 ||
    fromFile > 7 ||
    fromRank < 0 ||
    fromRank > 7 ||
    toFile < 0 ||
    toFile > 7 ||
    toRank < 0 ||
    toRank > 7
  ) {
    return -1;
  }

  if (normalized.length === 4) {
    const fromSq = fromRank * 8 + fromFile;
    const toSq = toRank * 8 + toFile;
    return fromSq * 64 + toSq;
  }

  // Promotion move: Maia-3 vocabulary only contains rank 7 (rank=6) -> rank 8 (rank=7)
  if (fromRank !== 6 || toRank !== 7) {
    return -1;
  }
  const promoIdx = PROMO_CHAR_INDEX[normalized[4]];
  if (promoIdx === undefined) {
    return -1;
  }
  return MAIA3_PROMOTION_OFFSET + (fromFile * 8 + toFile) * 4 + promoIdx;
}

/**
 * Inverse of `uciToMaia3Index`: converts any index in `0..4351` back to its UCI string.
 */
export function maia3IndexToUci(index: number): string {
  if (!Number.isInteger(index) || index < 0 || index >= MAIA3_VOCAB_SIZE) {
    throw new RangeError(`Maia-3 move index out of range [0..4351]: ${index}`);
  }

  if (index < MAIA3_PROMOTION_OFFSET) {
    const fromSq = Math.floor(index / 64);
    const toSq = index % 64;
    return maia3IndexToSquare(fromSq) + maia3IndexToSquare(toSq);
  }

  const offset = index - MAIA3_PROMOTION_OFFSET;
  const promoIdx = offset % 4;
  const filePair = Math.floor(offset / 4);
  const fromFile = Math.floor(filePair / 8);
  const toFile = filePair % 8;
  return (
    String.fromCharCode(97 + fromFile) +
    '7' +
    String.fromCharCode(97 + toFile) +
    '8' +
    MAIA3_PROMO_PIECES[promoIdx]
  );
}

/* ============================================================================
 * Position Preparation & Legal Move Masking
 * ========================================================================== */

/**
 * Prepare a chess position for Maia-3 inference:
 * - Mirrors FEN vertically when Black is to move.
 * - Tokenizes the normalized board to `Float32Array(768)`.
 * - Enumerates all legal moves via `chess.js` and maps each to its `0..4351` index.
 */
export function prepareMaia3Position(fen: string): PreparedMaia3Position {
  const { normalizedFen, mirrored, turn } = normalizeFenForMaia3(fen);
  const tokens = tokenizeBoard(normalizedFen);

  const chess = new Chess(fen);
  const verboseMoves = chess.moves({ verbose: true });
  const legalMoves: Maia3LegalMoveEntry[] = [];

  for (const m of verboseMoves) {
    const uci = `${m.from}${m.to}${m.promotion ?? ''}`;
    const mirroredUci = mirrored ? mirrorUci(uci) : uci;
    const index = uciToMaia3Index(mirroredUci);
    if (index >= 0) {
      legalMoves.push({
        uci,
        san: m.san,
        mirroredUci,
        index,
      });
    }
  }

  return {
    originalFen: fen.trim(),
    normalizedFen,
    mirrored,
    turn,
    tokens,
    legalMoves,
  };
}

/* ============================================================================
 * Softmax, Value Head Decoding, Policy Masking & Sampling
 * ========================================================================== */

/**
 * Numerically stable softmax over an array of logits.
 */
export function softmax(logits: ArrayLike<number>): number[] {
  const n = logits.length;
  if (n === 0) return [];

  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = logits[i];
    if (v > maxVal) maxVal = v;
  }

  const exps = new Array<number>(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }

  if (sum <= 0 || !Number.isFinite(sum)) {
    const uniform = 1 / n;
    return new Array<number>(n).fill(uniform);
  }

  for (let i = 0; i < n; i++) {
    exps[i] /= sum;
  }
  return exps;
}

/**
 * Convert a side-to-move expected score in `[0, 1]` to White's point of view.
 */
export function toWhiteWinProb(sideToMoveWinProb: number, turn: PlayerColor): number {
  const clamped = Math.max(0, Math.min(1, sideToMoveWinProb));
  return turn === 'w' ? clamped : 1 - clamped;
}

/**
 * Decode Maia-3 `logits_value` (`[loss, draw, win]` for side to move).
 * Expected score = `pW + 0.5 * pD`.
 */
export function decodeValueLogits(
  logitsValue: ArrayLike<number>,
  turn: PlayerColor = 'w'
): Maia3ValueEval {
  if (logitsValue.length < 3) {
    throw new Error(`Expected logits_value of length >= 3, got ${logitsValue.length}`);
  }
  const [lossProb, drawProb, winProb] = softmax([
    logitsValue[0],
    logitsValue[1],
    logitsValue[2],
  ]);
  const expectedScore = winProb + 0.5 * drawProb;
  const whiteWinProb = toWhiteWinProb(expectedScore, turn);

  return {
    lossProb,
    drawProb,
    winProb,
    expectedScore,
    whiteWinProb,
    turn,
  };
}

/**
 * Mask raw 4352 policy logits to only legal moves in `fen`, apply softmax over
 * legal moves (at T=1.0 for calibrated human probabilities), and sort descending.
 */
export function decodePolicyLogits(
  fen: string,
  logitsMove: ArrayLike<number>,
  prepared?: PreparedMaia3Position
): Maia3ScoredMove[] {
  if (logitsMove.length < MAIA3_VOCAB_SIZE) {
    throw new Error(
      `Expected logits_move of length >= ${MAIA3_VOCAB_SIZE}, got ${logitsMove.length}`
    );
  }

  const pos = prepared ?? prepareMaia3Position(fen);
  if (pos.legalMoves.length === 0) return [];

  const legalLogits = new Array<number>(pos.legalMoves.length);
  for (let i = 0; i < pos.legalMoves.length; i++) {
    legalLogits[i] = logitsMove[pos.legalMoves[i].index];
  }

  const probs = softmax(legalLogits);
  const scored: Maia3ScoredMove[] = pos.legalMoves.map((entry, i) => ({
    ...entry,
    logit: legalLogits[i],
    probability: probs[i],
  }));

  scored.sort((a, b) => {
    if (b.logit !== a.logit) return b.logit - a.logit;
    return a.uci.localeCompare(b.uci);
  });

  return scored;
}

/**
 * Select a move from legal scored candidates using argmax (`temperature <= 0`)
 * or temperature-scaled softmax with optional nucleus (`topP`) filtering.
 */
export function sampleMaia3Move(
  scoredMoves: readonly Maia3ScoredMove[],
  options: Maia3SamplingOptions = {}
): Maia3ScoredMove {
  if (scoredMoves.length === 0) {
    throw new Error('Cannot sample a move from an empty legal move list');
  }

  // Sort a shallow copy descending by logit so callers don't need to pre-sort.
  const sorted = scoredMoves.slice().sort((a, b) => {
    if (b.logit !== a.logit) return b.logit - a.logit;
    return a.uci.localeCompare(b.uci);
  });

  const temperature = options.temperature ?? 0;
  if (temperature <= 0 || sorted.length === 1) {
    return sorted[0];
  }

  const scaledLogits = sorted.map((m) => m.logit / temperature);
  let probs = softmax(scaledLogits);

  // Nucleus (top-p) filtering: always keep top-1, include moves until cumulative prob >= topP
  const topP = options.topP;
  let keptCount = sorted.length;
  if (topP !== undefined && topP > 0 && topP < 1) {
    let cumProb = 0;
    keptCount = 0;
    for (let i = 0; i < probs.length; i++) {
      cumProb += probs[i];
      keptCount = i + 1;
      if (cumProb >= topP) break;
    }
    keptCount = Math.max(1, keptCount);

    let keptSum = 0;
    for (let i = 0; i < keptCount; i++) keptSum += probs[i];
    probs = probs.slice(0, keptCount).map((p) => (keptSum > 0 ? p / keptSum : 1 / keptCount));
  }

  const rng = options.rng ?? Math.random;
  const r = Math.max(0, Math.min(0.999999999999, rng()));
  let acc = 0;
  for (let i = 0; i < keptCount; i++) {
    acc += probs[i];
    if (r < acc) {
      return sorted[i];
    }
  }
  return sorted[keptCount - 1];
}

/**
 * Full postprocessing pipeline: decode legal policy moves, sample one move,
 * and decode the 3-class `[loss, draw, win]` value head.
 */
export function decodeMaia3Output(
  fen: string,
  logitsMove: ArrayLike<number>,
  logitsValue: ArrayLike<number>,
  options: Maia3SamplingOptions = {},
  prepared?: PreparedMaia3Position
): Maia3InferenceResult {
  const pos = prepared ?? prepareMaia3Position(fen);
  const topMoves = decodePolicyLogits(fen, logitsMove, pos);
  const value = decodeValueLogits(logitsValue, pos.turn);
  const move = topMoves.length > 0 ? sampleMaia3Move(topMoves, options) : null;

  return {
    move,
    topMoves,
    value,
  };
}

/* ============================================================================
 * Lightweight Offline Heuristic Fallback (Optional Demo/Offline Safety Net)
 * ========================================================================== */

const HEURISTIC_PIECE_VALUE: Record<string, number> = {
  p: 1,
  n: 3.1,
  b: 3.3,
  r: 5,
  q: 9,
  k: 0,
};

const CENTER_SQUARES = new Set(['d4', 'e4', 'd5', 'e5']);
const EXTENDED_CENTER = new Set(['c3', 'd3', 'e3', 'f3', 'c4', 'f4', 'c5', 'f5', 'c6', 'd6', 'e6', 'f6']);

/**
 * Lightweight deterministic/seeded heuristic move selector used ONLY when
 * ONNX model loading fails AND `allowHeuristicFallback` is explicitly enabled.
 */
export function selectHeuristicFallbackMove(
  fen: string,
  elo = DEFAULT_MAIA3_ELO,
  options: Maia3SamplingOptions = {}
): Maia3InferenceResult {
  const pos = prepareMaia3Position(fen);
  const chess = new Chess(fen);
  const verboseMoves = chess.moves({ verbose: true });

  // Evaluate material balance for value estimate
  let whiteMat = 0;
  let blackMat = 0;
  for (const row of chess.board()) {
    for (const sq of row) {
      if (!sq) continue;
      const v = HEURISTIC_PIECE_VALUE[sq.type] ?? 0;
      if (sq.color === 'w') whiteMat += v;
      else blackMat += v;
    }
  }
  const sideMatDiff = pos.turn === 'w' ? whiteMat - blackMat : blackMat - whiteMat;
  const valueLogits = [-sideMatDiff * 0.35, 0.3 - Math.abs(sideMatDiff) * 0.08, sideMatDiff * 0.35];
  const value = decodeValueLogits(valueLogits, pos.turn);

  if (verboseMoves.length === 0) {
    return { move: null, topMoves: [], value };
  }

  // Higher Elo -> sharper scoring; lower Elo -> flatter logits
  const skillScale = 0.5 + (clampMaia3Elo(elo) - MAIA3_ELO_MIN) / (MAIA3_ELO_MAX - MAIA3_ELO_MIN);
  const rng = options.rng ?? Math.random;

  const rawLogits = new Array<number>(verboseMoves.length);
  const entries: Maia3LegalMoveEntry[] = [];

  for (let i = 0; i < verboseMoves.length; i++) {
    const m = verboseMoves[i];
    const uci = `${m.from}${m.to}${m.promotion ?? ''}`;
    const mirroredUci = pos.mirrored ? mirrorUci(uci) : uci;
    const index = uciToMaia3Index(mirroredUci);
    entries.push({ uci, san: m.san, mirroredUci, index });

    let score = 0;
    if (m.san.endsWith('#')) {
      score += 20;
    } else if (m.san.endsWith('+')) {
      score += 0.45;
    }

    if (m.captured) {
      const capVal = HEURISTIC_PIECE_VALUE[m.captured] ?? 1;
      const attVal = HEURISTIC_PIECE_VALUE[m.piece] ?? 1;
      score += capVal * 1.1 - attVal * 0.15;
    }

    if (m.promotion) {
      score += (HEURISTIC_PIECE_VALUE[m.promotion] ?? 1) * 0.85;
    }

    if (m.flags.includes('k') || m.flags.includes('q')) {
      score += 0.9; // castling
    }

    if (CENTER_SQUARES.has(m.to)) {
      score += 0.45;
    } else if (EXTENDED_CENTER.has(m.to)) {
      score += 0.2;
    }

    if (m.piece === 'n' || m.piece === 'b') {
      const fromRank = m.from[1];
      if ((pos.turn === 'w' && fromRank === '1') || (pos.turn === 'b' && fromRank === '8')) {
        score += 0.35; // piece development
      }
    }

    // Small human-like jitter
    const noise = (rng() - 0.5) * (0.4 / skillScale);
    rawLogits[i] = score * skillScale + noise;
  }

  const probs = softmax(rawLogits);
  const topMoves: Maia3ScoredMove[] = entries.map((e, i) => ({
    ...e,
    logit: rawLogits[i],
    probability: probs[i],
  }));

  topMoves.sort((a, b) => {
    if (b.logit !== a.logit) return b.logit - a.logit;
    return a.uci.localeCompare(b.uci);
  });

  const move = sampleMaia3Move(topMoves, options);
  return { move, topMoves, value };
}
