import { Chess, type Move } from 'chess.js';
import {
  PIECE_CLASSES,
  PieceClassIndex,
  type BoardObservation,
  type FrameEvaluation,
  type LegalMoveTrackerConfig,
  type MismatchDiagnostics,
  type MoveDetail,
  type OpponentVerificationEvaluation,
  type PartialCastleInfo,
  type PieceClassId,
  type PieceClassLabel,
  type PieceType,
  type PlayerColor,
  type PromotionPiece,
  type ScoredMoveCandidate,
  type SquareChangeMap,
  type SquareDiscrepancy,
  type SquareIndex,
  type SquareName,
  type SquareProbabilities,
} from '../types/index.ts';

export const STARTING_FEN =
  'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

const EPS = 1e-6;

const PIECE_NAMES: Record<PieceType, string> = {
  p: 'Pawn',
  n: 'Knight',
  b: 'Bishop',
  r: 'Rook',
  q: 'Queen',
  k: 'King',
};

const FILES = 'abcdefgh';

export const DEFAULT_TRACKER_CONFIG: LegalMoveTrackerConfig = {
  stabilityMs: 900,
  motionThreshold: 0.25,
  probMinDeltaLL: 2.0,
  probMinMoveMargin: 1.0,
  probMinChangedSquareProb: 0.55,
  probUnchangedMismatchThreshold: 0.75,
  promotionNonQueenMargin: 0.8,
  diffSquareThreshold: 0.35,
  diffNoiseFloor: 0.15,
  diffMinMatchScore: 0.35,
  diffMinMoveMargin: 0.12,
  diffOutSquarePenaltyWeight: 1.35,
};

/**
 * Convert algebraic square (e.g. 'a8', 'e4', 'h1') to canonical 0..63 index (0=a8 .. 63=h1).
 */
export function squareToIndex(square: SquareName): SquareIndex {
  const file = square.charCodeAt(0) - 97; // 'a' = 97
  const rank = Number(square[1]);
  if (file < 0 || file > 7 || rank < 1 || rank > 8 || Number.isNaN(rank)) {
    throw new Error(`Invalid square name: "${square}"`);
  }
  return (8 - rank) * 8 + file;
}

/**
 * Convert canonical 0..63 index (0=a8 .. 63=h1) to algebraic square name.
 */
export function indexToSquare(index: SquareIndex): SquareName {
  if (index < 0 || index > 63 || !Number.isInteger(index)) {
    throw new Error(`Invalid square index: ${index}`);
  }
  const rank = 8 - Math.floor(index / 8);
  const file = FILES[index % 8];
  return `${file}${rank}`;
}

/**
 * Map a chess.js color + piece type to canonical PieceClassId (1..12).
 */
export function pieceToClassId(color: PlayerColor, piece: PieceType): PieceClassId {
  const offset = color === 'w' ? 1 : 7;
  switch (piece) {
    case 'p':
      return (offset + 0) as PieceClassId;
    case 'n':
      return (offset + 1) as PieceClassId;
    case 'b':
      return (offset + 2) as PieceClassId;
    case 'r':
      return (offset + 3) as PieceClassId;
    case 'q':
      return (offset + 4) as PieceClassId;
    case 'k':
      return (offset + 5) as PieceClassId;
  }
}

export function classIdToLabel(id: PieceClassId): PieceClassLabel {
  return PIECE_CLASSES[id];
}

export function classIdToSpokenName(id: PieceClassId): string {
  if (id === PieceClassIndex.Empty) return 'Empty';
  const label = PIECE_CLASSES[id];
  const color = label[0] === 'w' ? 'White' : 'Black';
  const piece = PIECE_NAMES[label[1].toLowerCase() as PieceType];
  return `${color} ${piece}`;
}

const FEN_CHAR_TO_CLASS: Record<string, PieceClassId> = {
  P: PieceClassIndex.wP,
  N: PieceClassIndex.wN,
  B: PieceClassIndex.wB,
  R: PieceClassIndex.wR,
  Q: PieceClassIndex.wQ,
  K: PieceClassIndex.wK,
  p: PieceClassIndex.bP,
  n: PieceClassIndex.bN,
  b: PieceClassIndex.bB,
  r: PieceClassIndex.bR,
  q: PieceClassIndex.bQ,
  k: PieceClassIndex.bK,
};

/**
 * Parse the board placement field of a FEN string into a 64-element array of PieceClassId (a8..h1).
 */
export function fenToBoardClasses(fen: string): PieceClassId[] {
  const placement = fen.trim().split(/\s+/)[0];
  const result: PieceClassId[] = new Array<PieceClassId>(64).fill(PieceClassIndex.Empty);
  let idx = 0;
  for (let i = 0; i < placement.length; i++) {
    const ch = placement[i];
    if (ch === '/') continue;
    const digit = Number(ch);
    if (digit >= 1 && digit <= 8) {
      idx += digit;
    } else {
      const cls = FEN_CHAR_TO_CLASS[ch];
      if (cls === undefined) {
        throw new Error(`Invalid FEN character "${ch}" in "${fen}"`);
      }
      result[idx++] = cls;
    }
  }
  if (idx !== 64) {
    throw new Error(`FEN placement did not resolve to 64 squares (got ${idx}): "${fen}"`);
  }
  return result;
}

/**
 * Get castling square tuples [kingFrom, kingTo, rookFrom, rookTo] if move is a castle.
 */
export function getCastlingSquares(move: {
  color: PlayerColor;
  flags: string;
}): [SquareName, SquareName, SquareName, SquareName] | null {
  const rank = move.color === 'w' ? '1' : '8';
  if (move.flags.includes('k')) {
    return [`e${rank}`, `g${rank}`, `h${rank}`, `f${rank}`];
  }
  if (move.flags.includes('q')) {
    return [`e${rank}`, `c${rank}`, `a${rank}`, `d${rank}`];
  }
  return null;
}

/**
 * Compute canonical indices (0..63) expected to visually change for a legal chess move.
 * - Normal move / capture: 2 squares [from, to]
 * - En passant: 3 squares [from, to, capturedPawnSquare]
 * - Castling: 4 squares [kingFrom, kingTo, rookFrom, rookTo]
 */
export function getExpectedChangedSquares(move: {
  from: SquareName;
  to: SquareName;
  color: PlayerColor;
  flags: string;
}): SquareIndex[] {
  const castle = getCastlingSquares(move);
  if (castle) {
    return castle.map(squareToIndex);
  }
  if (move.flags.includes('e')) {
    const capturedSq = `${move.to[0]}${move.from[1]}`;
    return [squareToIndex(move.from), squareToIndex(move.to), squareToIndex(capturedSq)];
  }
  return [squareToIndex(move.from), squareToIndex(move.to)];
}

/**
 * Format a chess.js verbose Move into natural spoken phrasing.
 * - `short`: concise readout for PENDING_SEND_READOUT (e.g. "Knight f3", "Bishop takes c6").
 * - `full`: explicit origin+destination for ANNOUNCE_OPPONENT_MOVE (e.g. "Knight from g8 to f6").
 */
export function formatMoveSpoken(move: Move, style: 'short' | 'full'): string {
  const castle = getCastlingSquares({ color: move.color, flags: move.flags });
  const isCheckmate = move.san.endsWith('#');
  const isCheck = !isCheckmate && move.san.endsWith('+');
  const suffix = isCheckmate ? ', checkmate' : isCheck ? ', check' : '';

  if (castle) {
    const side = move.flags.includes('k') ? 'kingside' : 'queenside';
    if (style === 'short') {
      return `Castles ${side}${suffix}`;
    }
    const [kFrom, kTo, rFrom, rTo] = castle;
    return `Castles ${side}: King from ${kFrom} to ${kTo}, Rook from ${rFrom} to ${rTo}${suffix}`;
  }

  const pieceName = PIECE_NAMES[move.piece];
  const isCapture = Boolean(move.captured) || move.flags.includes('c') || move.flags.includes('e');
  const isEnPassant = move.flags.includes('e');
  const promoName = move.promotion ? PIECE_NAMES[move.promotion as PromotionPiece] : null;

  if (style === 'short') {
    let base = isCapture ? `${pieceName} takes ${move.to}` : `${pieceName} ${move.to}`;
    if (isEnPassant) base += ' en passant';
    if (promoName) base += ` promotes to ${promoName}`;
    return `${base}${suffix}`;
  }

  let base = isCapture
    ? `${pieceName} from ${move.from} takes ${move.to}`
    : `${pieceName} from ${move.from} to ${move.to}`;
  if (isEnPassant) base += ' en passant';
  if (promoName) base += `, promotes to ${promoName}`;
  return `${base}${suffix}`;
}

export function verboseMoveToDetail(move: Move): MoveDetail {
  const uci = `${move.from}${move.to}${move.promotion ?? ''}`;
  return {
    uci,
    san: move.san,
    from: move.from,
    to: move.to,
    piece: move.piece,
    color: move.color,
    captured: move.captured,
    promotion: move.promotion as PromotionPiece | undefined,
    flags: move.flags,
    fenBefore: move.before,
    fenAfter: move.after,
    changedSquares: getExpectedChangedSquares({
      from: move.from,
      to: move.to,
      color: move.color,
      flags: move.flags,
    }),
    spokenShort: formatMoveSpoken(move, 'short'),
    spokenFull: formatMoveSpoken(move, 'full'),
  };
}

/**
 * Enumerate all legal moves from a FEN position with precomputed metadata.
 */
export function enumerateLegalMoves(fen: string): MoveDetail[] {
  const chess = new Chess(fen);
  const verboseMoves = chess.moves({ verbose: true });
  return verboseMoves.map(verboseMoveToDetail);
}

/**
 * Resolve a UCI move string (e.g. 'e2e4', 'e7e8q') against a FEN position.
 * Returns null if the move is not legal.
 */
export function resolveUciMove(fen: string, uci: string): MoveDetail | null {
  const normalized = uci.trim().toLowerCase();
  const moves = enumerateLegalMoves(fen);
  return moves.find((m) => m.uci === normalized) ?? null;
}

interface CachedMoveEntry {
  detail: MoveDetail;
  afterClasses: PieceClassId[];
  changedSet: Set<SquareIndex>;
}

function argmaxClass(vec: readonly number[]): { classId: PieceClassId; prob: number } {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let c = 0; c < vec.length; c++) {
    if (vec[c] > bestVal) {
      bestVal = vec[c];
      bestIdx = c;
    }
  }
  return { classId: bestIdx as PieceClassId, prob: bestVal };
}

function boardLogLikelihood(probs: SquareProbabilities, classes: readonly PieceClassId[]): number {
  let ll = 0;
  for (let i = 0; i < 64; i++) {
    const p = probs[i]?.[classes[i]] ?? EPS;
    ll += Math.log(Math.max(p, EPS));
  }
  return ll;
}

function findProbDiscrepancies(
  probs: SquareProbabilities,
  expectedClasses: readonly PieceClassId[],
  probThreshold: number,
  expectedMaxProb = 0.3,
  skipIndices?: Set<SquareIndex>
): SquareDiscrepancy[] {
  const discrepancies: SquareDiscrepancy[] = [];
  for (let i = 0; i < 64; i++) {
    if (skipIndices?.has(i)) continue;
    const vec = probs[i];
    if (!vec) continue;
    const expected = expectedClasses[i];
    const { classId: observed, prob: observedProb } = argmaxClass(vec);
    const expectedProb = vec[expected] ?? 0;
    if (observed !== expected && observedProb >= probThreshold && expectedProb < expectedMaxProb) {
      discrepancies.push({
        square: indexToSquare(i),
        index: i,
        expected: classIdToLabel(expected),
        observed: classIdToLabel(observed),
        observedProb,
      });
    }
  }
  return discrepancies;
}

const PROB_PIECE_HEIGHT_RANK: Record<number, number> = {
  [PieceClassIndex.wP]: 1,
  [PieceClassIndex.bP]: 1,
  [PieceClassIndex.wR]: 2,
  [PieceClassIndex.bR]: 2,
  [PieceClassIndex.wN]: 3,
  [PieceClassIndex.bN]: 3,
  [PieceClassIndex.wB]: 3,
  [PieceClassIndex.bB]: 3,
  [PieceClassIndex.wQ]: 4,
  [PieceClassIndex.bQ]: 4,
  [PieceClassIndex.wK]: 5,
  [PieceClassIndex.bK]: 5,
};

/**
 * True when a missing-piece discrepancy (`observed === 'Empty'`) sits directly behind a
 * strictly taller foreground piece 1 step closer to the camera along `bleedDir`
 * (e.g. a short pawn on c4 hidden behind a knight on c3 on a shallow White-bottom camera).
 */
function isProbDiscrepancyOccluded(
  expectedClasses: readonly PieceClassId[],
  disc: SquareDiscrepancy,
  bleedDir: [number, number] | null
): boolean {
  if (!bleedDir || disc.observed !== 'Empty') return false;
  const [df, dr] = bleedDir;
  if (df === 0 && dr === 0) return false;
  const targetCls = expectedClasses[disc.index];
  const targetRank = PROB_PIECE_HEIGHT_RANK[targetCls] ?? 0;
  if (targetRank === 0) return false;
  const f = disc.index & 7;
  const r = disc.index >> 3;
  const fgF = f - df;
  const fgR = r - dr;
  if (fgF < 0 || fgF >= 8 || fgR < 0 || fgR >= 8) return false;
  const fgCls = expectedClasses[(fgR << 3) | fgF];
  const fgRank = PROB_PIECE_HEIGHT_RANK[fgCls] ?? 0;
  return fgRank - targetRank >= 2;
}

/**
 * Strip a single bystander discrepancy when it is the ONLY foreground-occluded piece on
 * the board (never strips >= 2 occluded discrepancies so genuinely disturbed boards fail).
 */
function filterSingleOccludedDiscrepancy(
  expectedClasses: readonly PieceClassId[],
  discrepancies: SquareDiscrepancy[],
  bleedDir: [number, number] | null
): SquareDiscrepancy[] {
  if (!bleedDir || discrepancies.length === 0) return discrepancies;
  const occluded = discrepancies.filter((d) =>
    isProbDiscrepancyOccluded(expectedClasses, d, bleedDir)
  );
  if (occluded.length === 1) {
    return discrepancies.filter((d) => d !== occluded[0]);
  }
  return discrepancies;
}

function buildProbMismatchHint(
  discrepancies: SquareDiscrepancy[],
  expectedMove?: MoveDetail
): MismatchDiagnostics {
  const wrongSquares = discrepancies.map((d) => d.square);
  if (discrepancies.length === 0) {
    return {
      hint: expectedMove
        ? `Board does not match expected move ${expectedMove.spokenFull}.`
        : 'Board position does not match any legal move.',
      wrongSquares: [],
      discrepancies: [],
      isPartialCastle: false,
    };
  }

  const top = discrepancies.slice(0, 3);
  const parts = top.map((d) => {
    const expName = classIdToSpokenName(PieceClassIndex[d.expected]);
    const obsName = d.observed ? classIdToSpokenName(PieceClassIndex[d.observed]) : 'unknown';
    return `${d.square} (expected ${expName}, saw ${obsName})`;
  });

  return {
    hint: `Board mismatch on ${parts.join('; ')}.`,
    wrongSquares,
    discrepancies,
    isPartialCastle: false,
  };
}

function buildPartialCastleInfo(
  move: MoveDetail,
  movedPart: 'king' | 'rook'
): PartialCastleInfo {
  const castle = getCastlingSquares({ color: move.color, flags: move.flags })!;
  const [kFrom, kTo, rFrom, rTo] = castle;
  const colorName = move.color === 'w' ? 'White' : 'Black';

  if (movedPart === 'king') {
    return {
      move,
      movedPart,
      hint: `Castling incomplete: move ${colorName} Rook from ${rFrom} to ${rTo}.`,
      remainingSquares: [rFrom, rTo],
    };
  }
  return {
    move,
    movedPart,
    hint: `Castling incomplete: move ${colorName} King from ${kFrom} to ${kTo}.`,
    remainingSquares: [kFrom, kTo],
  };
}

function makePartialCastleClasses(
  baseClasses: readonly PieceClassId[],
  move: MoveDetail,
  movedPart: 'king' | 'rook'
): PieceClassId[] {
  const classes = baseClasses.slice();
  const castle = getCastlingSquares({ color: move.color, flags: move.flags })!;
  const [kFrom, kTo, rFrom, rTo] = castle.map(squareToIndex);
  if (movedPart === 'king') {
    classes[kTo] = classes[kFrom];
    classes[kFrom] = PieceClassIndex.Empty;
  } else {
    classes[rTo] = classes[rFrom];
    classes[rFrom] = PieceClassIndex.Empty;
  }
  return classes;
}

/**
 * Legal-move-constrained physical board move tracker & opponent move verifier.
 *
 * Supports both:
 * - Probabilistic 64x13 piece-class likelihood scoring
 * - Classical 64-square normalized visual change-map (diff) scoring
 *
 * Includes timestamp-based multi-frame stability debounce after hand-clear,
 * castling half-move tolerance (king-first or rook-first), en passant (3-square),
 * and promotion resolution (Queen default unless a non-Queen class wins clearly).
 */
export class LegalMoveTracker {
  private config: LegalMoveTrackerConfig;
  private fen: string = STARTING_FEN;
  private baseClasses: PieceClassId[] = fenToBoardClasses(STARTING_FEN);
  private cachedMoves: CachedMoveEntry[] = [];

  // Stability state for outgoing move detection
  private activeHypothesisKey: string | null = null;
  private hypothesisStartedAtMs: number | null = null;
  private outgoingMissCount = 0;
  private lastOutgoingCandidateAtMs: number | null = null;

  // Stability state for opponent move verification
  private activeVerifyKey: string | null = null;
  private verifyStartedAtMs: number | null = null;

  constructor(initialFen = STARTING_FEN, config?: Partial<LegalMoveTrackerConfig>) {
    this.config = { ...DEFAULT_TRACKER_CONFIG, ...config };
    this.setFen(initialFen);
  }

  public getConfig(): LegalMoveTrackerConfig {
    return { ...this.config };
  }

  public updateConfig(patch: Partial<LegalMoveTrackerConfig>): void {
    this.config = { ...this.config, ...patch };
  }

  public getFen(): string {
    return this.fen;
  }

  public getLegalMoves(): MoveDetail[] {
    return this.cachedMoves.map((m) => m.detail);
  }

  public setFen(fen: string): void {
    this.fen = fen;
    this.baseClasses = fenToBoardClasses(fen);
    const legal = enumerateLegalMoves(fen);
    this.cachedMoves = legal.map((detail) => ({
      detail,
      afterClasses: fenToBoardClasses(detail.fenAfter),
      changedSet: new Set(detail.changedSquares),
    }));
    this.resetStability();
  }

  public resetStability(): void {
    this.activeHypothesisKey = null;
    this.hypothesisStartedAtMs = null;
    this.outgoingMissCount = 0;
    this.lastOutgoingCandidateAtMs = null;
    this.activeVerifyKey = null;
    this.verifyStartedAtMs = null;
  }

  /**
   * Evaluate a single camera observation against current FEN `S_curr` and all legal next moves.
   * Uses probabilistic 64x13 scoring when `observation.probs` is present,
   * otherwise falls back to classical 64-square diff scoring (`observation.diffScores`).
   */
  public evaluateFrame(observation: BoardObservation): FrameEvaluation {
    if (observation.isHandPresent || observation.motionScore > this.config.motionThreshold) {
      this.activeHypothesisKey = null;
      this.hypothesisStartedAtMs = null;
      this.outgoingMissCount = 0;
      this.lastOutgoingCandidateAtMs = null;
      return {
        kind: 'HAND_OCCLUDED',
        mode: observation.probs ? 'probabilistic' : observation.diffScores ? 'diff' : 'none',
        margin: 0,
        isStable: false,
        stableDurationMs: 0,
      };
    }

    let raw: Omit<FrameEvaluation, 'isStable' | 'stableDurationMs'>;

    const hasProbs = Boolean(observation.probs && observation.probs.length === 64);
    const hasDiff = Boolean(observation.diffScores && observation.diffScores.length === 64);

    if (hasProbs && hasDiff) {
      raw = this.evaluateHybrid(
        observation.probs!,
        observation.diffScores!,
        observation.perspectiveBleedDir ?? null
      );
    } else if (hasProbs) {
      raw = this.evaluateProbabilistic(
        observation.probs!,
        observation.perspectiveBleedDir ?? null
      );
    } else if (hasDiff) {
      raw = this.evaluateDiff(observation.diffScores!, observation.perspectiveBleedDir ?? null);
    } else {
      this.activeHypothesisKey = null;
      this.hypothesisStartedAtMs = null;
      this.outgoingMissCount = 0;
      this.lastOutgoingCandidateAtMs = null;
      return {
        kind: 'NO_DATA',
        mode: 'none',
        margin: 0,
        isStable: false,
        stableDurationMs: 0,
      };
    }

    const hypothesisKey =
      raw.kind === 'MOVE_CANDIDATE' && raw.bestCandidate
        ? `MOVE:${raw.bestCandidate.move.uci}`
        : raw.kind === 'PARTIAL_CASTLE' && raw.partialCastle
          ? `PARTIAL:${raw.partialCastle.move.uci}:${raw.partialCastle.movedPart}`
          : raw.kind;

    const stableDurationMs = this.updateOutgoingStability(hypothesisKey, observation.timestamp);
    const isStable =
      raw.kind === 'MOVE_CANDIDATE' && stableDurationMs >= this.config.stabilityMs;

    return {
      ...raw,
      isStable,
      stableDurationMs,
    };
  }

  /**
   * Targeted hypothesis testing during AWAITING_OPPONENT_EXECUTION / MISMATCH_RECOVERY.
   * Compares observation against S_prev (`prevFen`), S_expected (`expectedFen`),
   * and partial-castling states if `expectedMove` is castling.
   */
  public verifyOpponentMove(
    observation: BoardObservation,
    prevFen: string,
    expectedMove: MoveDetail,
    expectedFen: string
  ): OpponentVerificationEvaluation {
    if (observation.isHandPresent || observation.motionScore > this.config.motionThreshold) {
      this.activeVerifyKey = null;
      this.verifyStartedAtMs = null;
      return {
        kind: 'HAND_OCCLUDED',
        mode: observation.probs ? 'probabilistic' : observation.diffScores ? 'diff' : 'none',
        confidence: 0,
        stableDurationMs: 0,
      };
    }

    let raw: Omit<OpponentVerificationEvaluation, 'stableDurationMs'>;
    const hasProbs = Boolean(observation.probs && observation.probs.length === 64);
    const hasDiff = Boolean(observation.diffScores && observation.diffScores.length === 64);

    if (hasProbs && hasDiff) {
      raw = this.verifyOpponentHybrid(
        observation.probs!,
        observation.diffScores!,
        prevFen,
        expectedMove,
        expectedFen,
        observation.perspectiveBleedDir ?? null
      );
    } else if (hasProbs) {
      raw = this.verifyOpponentProbabilistic(
        observation.probs!,
        prevFen,
        expectedMove,
        expectedFen,
        observation.perspectiveBleedDir ?? null
      );
    } else if (hasDiff) {
      raw = this.verifyOpponentDiff(
        observation.diffScores!,
        prevFen,
        expectedMove,
        expectedFen,
        observation.perspectiveBleedDir ?? null
      );
    } else {
      this.activeVerifyKey = null;
      this.verifyStartedAtMs = null;
      return {
        kind: 'NO_DATA',
        mode: 'none',
        confidence: 0,
        stableDurationMs: 0,
      };
    }

    const verifyKey =
      raw.kind === 'MATCH_EXPECTED_AND_PLAYER_MOVE' && raw.playerReplyCandidate
        ? `COMBO:${raw.playerReplyCandidate.move.uci}`
        : raw.kind;
    const stableDurationMs = this.updateVerifyStability(verifyKey, observation.timestamp);
    return {
      ...raw,
      stableDurationMs,
    };
  }

  private maxDiffOnSquares(diffScores: SquareChangeMap, squares: readonly SquareIndex[]): number {
    let best = 0;
    for (const idx of squares) {
      const v = diffScores[idx] ?? 0;
      if (v > best) best = v;
    }
    return best;
  }

  private maxDiffOverall(diffScores: SquareChangeMap): number {
    let best = 0;
    for (let i = 0; i < 64; i++) {
      const v = diffScores[i] ?? 0;
      if (v > best) best = v;
    }
    return best;
  }

  /**
   * Fuse MobileNetV4 (64x13 probs) with Classical Diff (64-square physical change map):
   * - Both agree -> high-confidence local move confirmation
   * - Neural move on physically untouched board -> hallucination veto (STAY)
   * - Diff move on neural-confirmed unchanged squares -> lighting/shadow veto (STAY)
   * - Genuine disagreement between engines -> AMBIGUOUS (escalates cleanly to Hydrogen)
   */
  private evaluateHybrid(
    probs: SquareProbabilities,
    diffScores: SquareChangeMap,
    perspectiveBleedDir: [number, number] | null
  ): Omit<FrameEvaluation, 'isStable' | 'stableDurationMs'> {
    const probRaw = this.evaluateProbabilistic(probs, perspectiveBleedDir);
    const diffRaw = this.evaluateDiff(diffScores, perspectiveBleedDir);
    const overallMaxDiff = this.maxDiffOverall(diffScores);

    // 1. Both engines agree on the exact same legal move
    if (
      probRaw.kind === 'MOVE_CANDIDATE' &&
      diffRaw.kind === 'MOVE_CANDIDATE' &&
      probRaw.bestCandidate &&
      diffRaw.bestCandidate &&
      probRaw.bestCandidate.move.uci === diffRaw.bestCandidate.move.uci
    ) {
      return probRaw;
    }

    // 2. Both engines agree on STAY, MISMATCH, or PARTIAL_CASTLE
    if (
      (probRaw.kind === 'STAY' && diffRaw.kind === 'STAY') ||
      (probRaw.kind === 'MISMATCH' && diffRaw.kind === 'MISMATCH') ||
      (probRaw.kind === 'PARTIAL_CASTLE' && diffRaw.kind === 'PARTIAL_CASTLE')
    ) {
      return probRaw;
    }

    // 3. Neural engine proposes a legal move
    if (probRaw.kind === 'MOVE_CANDIDATE' && probRaw.bestCandidate) {
      // Disagreement on two different legal moves -> never guess; escalate to Hydrogen
      // (a physical diff cannot tell which piece a pawn became: trust the neural read for that)
      const probMove = probRaw.bestCandidate.move;
      const diffMove = diffRaw.bestCandidate?.move;
      const differsOnlyByPromotionPiece =
        diffRaw.kind === 'MOVE_CANDIDATE' &&
        Boolean(probMove.promotion && diffMove?.promotion) &&
        probMove.from === diffMove?.from &&
        probMove.to === diffMove?.to;
      if (differsOnlyByPromotionPiece) return probRaw;
      if (diffRaw.kind === 'MOVE_CANDIDATE') {
        return {
          kind: 'AMBIGUOUS',
          mode: 'probabilistic',
          bestCandidate: probRaw.bestCandidate,
          secondBestCandidate: diffRaw.bestCandidate,
          margin: 0,
        };
      }
      const moveMaxDiff = this.maxDiffOnSquares(diffScores, probRaw.bestCandidate.move.changedSquares);
      // Veto neural hallucination if zero physical pixels changed on the move's squares
      if (moveMaxDiff < 0.18) {
        return overallMaxDiff < 0.25
          ? { kind: 'STAY', mode: 'probabilistic', margin: 0 }
          : { kind: 'AMBIGUOUS', mode: 'probabilistic', margin: 0 };
      }
      // Physical change confirmed on the move's squares + confident neural piece read
      return probRaw;
    }

    // 4. Classical Diff proposes a legal move while Neural says STAY / AMBIGUOUS / MISMATCH
    if (diffRaw.kind === 'MOVE_CANDIDATE' && diffRaw.bestCandidate) {
      const m = diffRaw.bestCandidate.move;
      const fromIdx = squareToIndex(m.from);
      const toIdx = squareToIndex(m.to);
      const pFromOrig = probs[fromIdx]?.[this.baseClasses[fromIdx]] ?? 0;
      const pToOrig = probs[toIdx]?.[this.baseClasses[toIdx]] ?? 0;

      // Neural is highly confident BOTH squares still hold their original pieces -> lighting/shadow false diff
      if (probRaw.kind === 'STAY' && pFromOrig >= 0.8 && pToOrig >= 0.8) {
        return { kind: 'STAY', mode: 'probabilistic', margin: 0 };
      }

      // Neural agrees the piece clearly left `from` (e.g. non-Staunton set or oblique destination)
      // and Diff nailed a unique non-promotion move cleanly -> accept Diff locally
      if (pFromOrig < 0.35 && !m.promotion && diffRaw.margin >= 0.18) {
        return diffRaw;
      }

      return {
        kind: 'AMBIGUOUS',
        mode: 'probabilistic',
        bestCandidate: diffRaw.bestCandidate,
        margin: 0,
      };
    }

    // 4b. Classical Diff found a pawn push that was only flagged AMBIGUOUS due to oblique
    //     sightline bleed onto the collinear 1-step/2-step square (e.g. f2->f3 bleeding onto f4,
    //     or d2->d4 with shadow on d3). If MobileNetV4 confirms `from` vacated, `bestTo` is
    //     occupied, and the competing collinear square is clearly EMPTY, accept locally!
    if (
      diffRaw.kind === 'AMBIGUOUS' &&
      diffRaw.bestCandidate &&
      diffRaw.sightlineConflict &&
      diffRaw.bestCandidate.move.piece === 'p' &&
      !diffRaw.bestCandidate.move.promotion
    ) {
      const m = diffRaw.bestCandidate.move;
      const conflictMove = diffRaw.sightlineConflict;
      const fromIdx = squareToIndex(m.from);
      const bestToIdx = squareToIndex(m.to);
      const conflictToIdx = squareToIndex(conflictMove.to);
      const expectedPawnClass = pieceToClassId(m.color, 'p');

      const pFromOrig = probs[fromIdx]?.[this.baseClasses[fromIdx]] ?? 0;
      const pBestToEmpty = probs[bestToIdx]?.[PieceClassIndex.Empty] ?? 1;
      const pBestToPawn = probs[bestToIdx]?.[expectedPawnClass] ?? 0;
      const pConflictToEmpty = probs[conflictToIdx]?.[PieceClassIndex.Empty] ?? 0;

      if (
        pFromOrig < 0.35 &&
        (pBestToPawn >= 0.45 || pBestToEmpty < 0.35) &&
        pConflictToEmpty >= 0.65
      ) {
        return {
          kind: 'MOVE_CANDIDATE',
          mode: 'diff',
          bestCandidate: diffRaw.bestCandidate,
          secondBestCandidate: diffRaw.secondBestCandidate,
          margin: Math.max(diffRaw.margin, this.config.diffMinMoveMargin),
        };
      }
    }

    // 5. Static-board veto: if literally no pixels moved since verified reference,
    //    suppress static neural MISMATCH / AMBIGUOUS false alarms
    if (
      (probRaw.kind === 'MISMATCH' || probRaw.kind === 'AMBIGUOUS') &&
      diffRaw.kind === 'STAY' &&
      overallMaxDiff < 0.18
    ) {
      return { kind: 'STAY', mode: 'probabilistic', margin: 0 };
    }

    // 6. Partial castling detected by either engine with real physical movement
    if (probRaw.kind === 'PARTIAL_CASTLE' && overallMaxDiff >= 0.18) {
      return probRaw;
    }
    if (diffRaw.kind === 'PARTIAL_CASTLE' && probRaw.kind !== 'STAY') {
      return diffRaw;
    }

    // 7. Physical change exists but engines don't agree -> AMBIGUOUS for Hydrogen rescue
    if (overallMaxDiff >= 0.28) {
      return {
        kind: 'AMBIGUOUS',
        mode: 'probabilistic',
        mismatch: probRaw.mismatch ?? diffRaw.mismatch,
        margin: 0,
      };
    }

    return probRaw;
  }

  /**
   * Hybrid opponent-move verification fusing MobileNetV4 (probs) + Classical Diff (diffScores).
   */
  private verifyOpponentHybrid(
    probs: SquareProbabilities,
    diffScores: SquareChangeMap,
    prevFen: string,
    expectedMove: MoveDetail,
    expectedFen: string,
    perspectiveBleedDir: [number, number] | null
  ): Omit<OpponentVerificationEvaluation, 'stableDurationMs'> {
    const probRaw = this.verifyOpponentProbabilistic(
      probs,
      prevFen,
      expectedMove,
      expectedFen,
      perspectiveBleedDir
    );
    const diffRaw = this.verifyOpponentDiff(
      diffScores,
      prevFen,
      expectedMove,
      expectedFen,
      perspectiveBleedDir
    );
    const overallMaxDiff = this.maxDiffOverall(diffScores);
    const oppMaxDiff = this.maxDiffOnSquares(diffScores, expectedMove.changedSquares);

    // 1. Exact agreement between both engines
    if (
      probRaw.kind === diffRaw.kind &&
      (probRaw.kind !== 'MATCH_EXPECTED_AND_PLAYER_MOVE' ||
        probRaw.playerReplyCandidate?.move.uci === diffRaw.playerReplyCandidate?.move.uci)
    ) {
      return probRaw;
    }

    // 2. Neural confirms opponent move: require physical movement on opponent's squares
    if (probRaw.kind === 'MATCH_EXPECTED') {
      if (oppMaxDiff < 0.15) {
        return { kind: 'MATCH_PREV', mode: 'probabilistic', confidence: 0 };
      }
      return probRaw;
    }

    // 3. Neural detects combo (opponent move + player reply): require physical diff on both
    if (probRaw.kind === 'MATCH_EXPECTED_AND_PLAYER_MOVE' && probRaw.playerReplyCandidate) {
      const replyFromIdx = squareToIndex(probRaw.playerReplyCandidate.move.from);
      const replyFromDiff = diffScores[replyFromIdx] ?? 0;
      if (oppMaxDiff >= 0.15 && replyFromDiff >= 0.18) {
        return probRaw;
      }
      // If opponent's squares moved but reply's origin square didn't, safely confirm ONLY opponent move
      if (oppMaxDiff >= 0.15) {
        return { kind: 'MATCH_EXPECTED', mode: 'probabilistic', confidence: probRaw.confidence };
      }
      return { kind: 'MATCH_PREV', mode: 'probabilistic', confidence: 0 };
    }

    // 4. Diff confirms opponent move cleanly while Neural is uncertain/noisy:
    //    accept if Neural agrees the opponent's origin square emptied
    if (diffRaw.kind === 'MATCH_EXPECTED') {
      const prevClasses = fenToBoardClasses(prevFen);
      const oppFromIdx = squareToIndex(expectedMove.from);
      const pFromStillPrev = probs[oppFromIdx]?.[prevClasses[oppFromIdx]] ?? 0;
      if (pFromStillPrev < 0.45) {
        return diffRaw;
      }
      const mismatch: MismatchDiagnostics = probRaw.mismatch ?? {
        hint: `Check ${expectedMove.from}: piece may still be on ${expectedMove.from} for ${expectedMove.spokenFull}.`,
        wrongSquares: [expectedMove.from],
        discrepancies: [
          {
            square: expectedMove.from,
            index: oppFromIdx,
            expected: PIECE_CLASSES[PieceClassIndex.Empty],
            observed: PIECE_CLASSES[prevClasses[oppFromIdx]],
            observedProb: pFromStillPrev,
          },
        ],
        isPartialCastle: false,
      };
      return {
        kind: 'MISMATCH',
        mode: 'probabilistic',
        confidence: 0,
        mismatch,
      };
    }

    // 5. Partial castle from either engine when physical movement occurred
    if (probRaw.kind === 'PARTIAL_CASTLE' && overallMaxDiff >= 0.18) {
      return probRaw;
    }
    if (diffRaw.kind === 'PARTIAL_CASTLE' && probRaw.kind !== 'MATCH_PREV') {
      return diffRaw;
    }

    // 6. Suppress false neural MISMATCH if literally nothing moved on the board yet
    if (probRaw.kind === 'MISMATCH' && diffRaw.kind === 'MATCH_PREV' && overallMaxDiff < 0.18) {
      return { kind: 'MATCH_PREV', mode: 'probabilistic', confidence: 0 };
    }

    // 7. Neural still sees the pre-move board (MATCH_PREV):
    //    only raise MISMATCH if a strong physical diff (>= 0.35) contradicts it;
    //    mild lighting jitter (< 0.35) stays MATCH_PREV instead of triggering false MISMATCH_RECOVERY.
    if (probRaw.kind === 'MATCH_PREV') {
      if (overallMaxDiff >= 0.35) {
        return {
          kind: 'MISMATCH',
          mode: 'probabilistic',
          confidence: 0,
          mismatch: diffRaw.mismatch,
        };
      }
      return probRaw;
    }

    return {
      kind: 'MISMATCH',
      mode: 'probabilistic',
      confidence: 0,
      mismatch: probRaw.mismatch ?? diffRaw.mismatch,
    };
  }

  private updateOutgoingStability(key: string, timestamp: number): number {
    if (this.activeHypothesisKey === key && this.hypothesisStartedAtMs !== null) {
      if (key.startsWith('MOVE:')) {
        this.outgoingMissCount = 0;
        this.lastOutgoingCandidateAtMs = timestamp;
      }
      return Math.max(0, timestamp - this.hypothesisStartedAtMs);
    }

    // Tolerate brief 1-2 frame AMBIGUOUS jitter blips (<= 350ms) without resetting
    // an active MOVE hypothesis back to 0ms. STAY, MISMATCH, PARTIAL, or a different
    // MOVE immediately resets the hypothesis.
    if (
      key === 'AMBIGUOUS' &&
      this.activeHypothesisKey !== null &&
      this.activeHypothesisKey.startsWith('MOVE:') &&
      this.hypothesisStartedAtMs !== null &&
      this.lastOutgoingCandidateAtMs !== null &&
      this.outgoingMissCount < 2 &&
      timestamp - this.lastOutgoingCandidateAtMs <= 350
    ) {
      this.outgoingMissCount += 1;
      return Math.max(0, this.lastOutgoingCandidateAtMs - this.hypothesisStartedAtMs);
    }

    this.activeHypothesisKey = key;
    this.hypothesisStartedAtMs = timestamp;
    this.outgoingMissCount = 0;
    this.lastOutgoingCandidateAtMs = key.startsWith('MOVE:') ? timestamp : null;
    return 0;
  }

  private updateVerifyStability(key: string, timestamp: number): number {
    if (this.activeVerifyKey !== key || this.verifyStartedAtMs === null) {
      this.activeVerifyKey = key;
      this.verifyStartedAtMs = timestamp;
      return 0;
    }
    return Math.max(0, timestamp - this.verifyStartedAtMs);
  }

  /* ==========================================================================
   * Probabilistic (64x13) Outgoing Scoring
   * ======================================================================== */

  private evaluateProbabilistic(
    probs: SquareProbabilities,
    bleedDir: [number, number] | null = null
  ): Omit<FrameEvaluation, 'isStable' | 'stableDurationMs'> {
    const stayLL = boardLogLikelihood(probs, this.baseClasses);

    // Group moves by origin+destination so 4 promotion variants share a single slot
    const groups = new Map<string, CachedMoveEntry[]>();
    for (const entry of this.cachedMoves) {
      const key = `${entry.detail.from}${entry.detail.to}`;
      const list = groups.get(key);
      if (list) list.push(entry);
      else groups.set(key, [entry]);
    }

    interface GroupScore {
      entry: CachedMoveEntry;
      ll: number;
      deltaLL: number;
      changedMeanProb: number;
    }

    const scoredGroups: GroupScore[] = [];

    for (const entries of groups.values()) {
      let chosenEntry: CachedMoveEntry;
      let chosenLL: number;

      if (entries.length === 1) {
        chosenEntry = entries[0];
        chosenLL = boardLogLikelihood(probs, chosenEntry.afterClasses);
      } else {
        // Promotion group: default to Queen unless a non-Queen clearly wins
        const queenEntry = entries.find((e) => e.detail.promotion === 'q') ?? entries[0];
        const queenLL = boardLogLikelihood(probs, queenEntry.afterClasses);

        chosenEntry = queenEntry;
        chosenLL = queenLL;

        let bestNonQueen: CachedMoveEntry | null = null;
        let bestNonQueenLL = -Infinity;
        for (const e of entries) {
          if (e === queenEntry) continue;
          const ll = boardLogLikelihood(probs, e.afterClasses);
          if (ll > bestNonQueenLL) {
            bestNonQueenLL = ll;
            bestNonQueen = e;
          }
        }

        if (
          bestNonQueen &&
          bestNonQueenLL - queenLL >= this.config.promotionNonQueenMargin
        ) {
          chosenEntry = bestNonQueen;
          chosenLL = bestNonQueenLL;
        }
      }

      const changedMeanProb =
        chosenEntry.detail.changedSquares.reduce((acc, idx) => {
          const cls = chosenEntry.afterClasses[idx];
          return acc + (probs[idx]?.[cls] ?? 0);
        }, 0) / chosenEntry.detail.changedSquares.length;

      scoredGroups.push({
        entry: chosenEntry,
        ll: chosenLL,
        deltaLL: chosenLL - stayLL,
        changedMeanProb,
      });
    }

    scoredGroups.sort((a, b) => b.deltaLL - a.deltaLL);

    const best = scoredGroups[0];
    const second = scoredGroups[1];

    // Check king-first partial castling before concluding MISMATCH or weak match
    const partialCastle = this.detectProbPartialCastle(probs, stayLL, best?.ll ?? -Infinity);
    if (partialCastle) {
      return {
        kind: 'PARTIAL_CASTLE',
        mode: 'probabilistic',
        partialCastle,
        margin: 0,
      };
    }

    if (best && best.deltaLL >= this.config.probMinDeltaLL) {
      const margin = second ? best.ll - second.ll : best.deltaLL;
      const rawUnchangedDiscrepancies = findProbDiscrepancies(
        probs,
        this.baseClasses,
        this.config.probUnchangedMismatchThreshold,
        0.25,
        best.entry.changedSet
      );
      const unchangedDiscrepancies = filterSingleOccludedDiscrepancy(
        best.entry.afterClasses,
        rawUnchangedDiscrepancies,
        bleedDir
      );

      if (
        best.changedMeanProb >= this.config.probMinChangedSquareProb &&
        unchangedDiscrepancies.length === 0
      ) {
        const bestCandidate: ScoredMoveCandidate = {
          move: best.entry.detail,
          score: best.deltaLL,
          confidence: Math.min(1, best.changedMeanProb),
          mode: 'probabilistic',
        };
        const secondBestCandidate: ScoredMoveCandidate | undefined = second
          ? {
              move: second.entry.detail,
              score: second.deltaLL,
              confidence: Math.min(1, second.changedMeanProb),
              mode: 'probabilistic',
            }
          : undefined;

        if (margin >= this.config.probMinMoveMargin) {
          return {
            kind: 'MOVE_CANDIDATE',
            mode: 'probabilistic',
            bestCandidate,
            secondBestCandidate,
            margin,
          };
        }

        return {
          kind: 'AMBIGUOUS',
          mode: 'probabilistic',
          bestCandidate,
          secondBestCandidate,
          margin,
        };
      }
    }

    // Check if the board still cleanly matches S_curr (tolerating at most 1 occluded piece behind a taller piece)
    const rawStayDiscrepancies = findProbDiscrepancies(
      probs,
      this.baseClasses,
      this.config.probUnchangedMismatchThreshold,
      0.3
    );
    const stayDiscrepancies = filterSingleOccludedDiscrepancy(
      this.baseClasses,
      rawStayDiscrepancies,
      bleedDir
    );

    if (stayDiscrepancies.length === 0) {
      return {
        kind: 'STAY',
        mode: 'probabilistic',
        margin: best ? -best.deltaLL : 0,
      };
    }

    return {
      kind: 'MISMATCH',
      mode: 'probabilistic',
      mismatch: buildProbMismatchHint(stayDiscrepancies),
      margin: 0,
    };
  }

  private detectProbPartialCastle(
    probs: SquareProbabilities,
    stayLL: number,
    bestLegalMoveLL: number
  ): PartialCastleInfo | null {
    const castleEntries = this.cachedMoves.filter(
      (e) => e.detail.flags.includes('k') || e.detail.flags.includes('q')
    );

    for (const entry of castleEntries) {
      // King-first mid-action (not itself a legal move, so must be explicitly recognized)
      const kingOnly = makePartialCastleClasses(this.baseClasses, entry.detail, 'king');
      const kingOnlyLL = boardLogLikelihood(probs, kingOnly);
      if (
        kingOnlyLL - stayLL >= this.config.probMinDeltaLL &&
        kingOnlyLL > bestLegalMoveLL + 0.5
      ) {
        const discrepancies = findProbDiscrepancies(
          probs,
          kingOnly,
          this.config.probUnchangedMismatchThreshold,
          0.3
        );
        if (discrepancies.length === 0) {
          return buildPartialCastleInfo(entry.detail, 'king');
        }
      }
    }

    return null;
  }

  /* ==========================================================================
   * Classical Diff-Map (64-square) Outgoing Scoring
   * ======================================================================== */

  /**
   * Build the set of squares behind `changedSquares` along the camera's perspective
   * projection cone where tall 3D chess pieces naturally project in oblique views.
   *
   * Because a real perspective camera looks radially outward from near the board midline,
   * pieces on the upper half (ranks 8–6) also lean slightly toward rank 8 and pieces on
   * the lower half (ranks 3–1) lean slightly toward rank 1 (symmetrically across files
   * for front/back oblique cameras).
   */
  private getPerspectiveBleedSet(
    changedSquares: readonly SquareIndex[],
    bleedDir: [number, number] | null,
    options?: { tallPiece?: boolean }
  ): Set<SquareIndex> {
    const bleed = new Set<SquareIndex>();
    if (!bleedDir) return bleed;
    const [df, dr] = bleedDir;
    if (df === 0 && dr === 0) return bleed;

    const tall = Boolean(options?.tallPiece);
    const maxStep = tall ? 3 : 2;
    const addSq = (f: number, r: number) => {
      if (f >= 0 && f < 8 && r >= 0 && r < 8) {
        bleed.add((r << 3) | f);
      }
    };
    const isAdjacentToOtherExpected = (f: number, r: number, selfIdx: SquareIndex): boolean => {
      for (const other of changedSquares) {
        if (other === selfIdx) continue;
        const of = other & 7;
        const or = other >> 3;
        if (Math.abs(of - f) <= 1 && Math.abs(or - r) <= 1) return true;
      }
      return false;
    };

    for (const idx of changedSquares) {
      const r0 = idx >> 3;
      const f0 = idx & 7;

      // Primary sightline projection
      for (let step = 1; step <= maxStep; step++) {
        addSq(f0 + df * step, r0 + dr * step);
      }

      if (df !== 0 && dr === 0) {
        // Side-angle camera: perspective rays fan radially toward rank 8 (r<=2) or rank 1 (r>=5)
        const fanR = r0 <= 2 ? -1 : r0 >= 5 ? 1 : 0;
        if (fanR !== 0) {
          for (let step = 1; step <= maxStep; step++) {
            addSq(f0 + df * step, r0 + fanR);
          }
          if (tall && isAdjacentToOtherExpected(f0, r0 + fanR, idx)) {
            // Tall pieces (e.g. knight jumping g8->f6) overhang/shadow the intermediate square between from & to
            addSq(f0, r0 + fanR);
          }
        }
      } else if (dr !== 0 && df === 0) {
        // Front/back-angle camera: perspective rays fan radially toward a-file (f<=2) or h-file (f>=5)
        const fanF = f0 <= 2 ? -1 : f0 >= 5 ? 1 : 0;
        if (fanF !== 0) {
          for (let step = 1; step <= maxStep; step++) {
            addSq(f0 + fanF, r0 + dr * step);
          }
          if (tall && isAdjacentToOtherExpected(f0 + fanF, r0, idx)) {
            addSq(f0 + fanF, r0);
          }
        }
      } else {
        // Diagonal corner camera
        addSq(f0 + df, r0);
        addSq(f0, r0 + dr);
      }
    }
    return bleed;
  }

  private isOuterRimSquare(idx: SquareIndex): boolean {
    const r = idx >> 3;
    const f = idx & 7;
    return r === 0 || r === 7 || f === 0 || f === 7;
  }

  private isFarEdgeSquare(idx: SquareIndex, bleedDir: [number, number] | null): boolean {
    if (!bleedDir) return false;
    const [df, dr] = bleedDir;
    const r = idx >> 3;
    const f = idx & 7;
    if (df < 0 && f === 0) return true;
    if (df > 0 && f === 7) return true;
    if (dr < 0 && r === 0) return true;
    if (dr > 0 && r === 7) return true;
    return false;
  }

  /**
   * True when two destination squares from the same origin square lie on the same
   * straight line parallel to the camera's oblique 3D bleed direction.
   *
   * Example: on a side-angle camera (bleedDir = [-1, 0]), Re1->d1 and Re1->b1 are collinear
   * along rank 1, so the vacated rook's 3D bleed on d1 can masquerade as Re1->d1 while the
   * actual landing square b1 is absorbed into Re1->d1's bleed cone.
   */
  private isCollinearAlongBleed(
    fromIdx: SquareIndex,
    toIdxA: SquareIndex,
    toIdxB: SquareIndex,
    bleedDir: [number, number]
  ): boolean {
    const [df, dr] = bleedDir;
    const f0 = fromIdx & 7;
    const r0 = fromIdx >> 3;
    const fa = toIdxA & 7;
    const ra = toIdxA >> 3;
    const fb = toIdxB & 7;
    const rb = toIdxB >> 3;

    if (df !== 0 && dr === 0) {
      return ra === r0 && rb === r0;
    }
    if (dr !== 0 && df === 0) {
      return fa === f0 && fb === f0;
    }

    const dfa = fa - f0;
    const dra = ra - r0;
    const dfb = fb - f0;
    const drb = rb - r0;
    const dirProd = Math.sign(df) * Math.sign(dr);
    return (
      dfa !== 0 &&
      dfb !== 0 &&
      Math.abs(dfa) === Math.abs(dra) &&
      Math.abs(dfb) === Math.abs(drb) &&
      Math.sign(dfa) * Math.sign(dra) === dirProd &&
      Math.sign(dfb) * Math.sign(drb) === dirProd
    );
  }

  /**
   * Detect when an oblique diff match has a competing legal destination from the SAME origin
   * square along the camera's 3D bleed line that also exhibits visual change (either directly
   * on the destination square, or via a strong 1-step bleed square beyond the winning move).
   */
  private hasObliqueSightlineAmbiguity(
    bestMove: MoveDetail,
    allMoves: readonly MoveDetail[],
    diffScores: SquareChangeMap,
    bleedDir: [number, number] | null
  ): MoveDetail | null {
    if (!bleedDir) return null;
    // 4-square castling verified both king and rook squares — not ambiguous with 1-square king moves
    if (bestMove.flags.includes('k') || bestMove.flags.includes('q')) return null;

    const fromIdx = squareToIndex(bestMove.from);
    const bestToIdx = squareToIndex(bestMove.to);
    const [df, dr] = bleedDir;
    const bestStep1BleedF = (bestToIdx & 7) + df;
    const bestStep1BleedR = (bestToIdx >> 3) + dr;
    const bestStep1BleedIdx =
      bestStep1BleedF >= 0 && bestStep1BleedF < 8 && bestStep1BleedR >= 0 && bestStep1BleedR < 8
        ? (bestStep1BleedR << 3) | bestStep1BleedF
        : -1;

    const directThreshold = this.config.diffSquareThreshold * 0.72;
    const indirectDestFloor = this.config.diffNoiseFloor;

    for (const other of allMoves) {
      if (other.uci === bestMove.uci) continue;
      if (other.from !== bestMove.from) continue;
      if (other.flags.includes('k') || other.flags.includes('q')) continue;
      const otherToIdx = squareToIndex(other.to);
      if (otherToIdx === bestToIdx) continue;
      if (!this.isCollinearAlongBleed(fromIdx, bestToIdx, otherToIdx, bleedDir)) continue;

      const otherDiff = diffScores[otherToIdx] ?? 0;
      if (otherDiff >= directThreshold) {
        return other;
      }

      // Also catch low-contrast landing squares (e.g. White rook on light b1) whose tall 3D body
      // casts a strong diff onto the adjacent square along bleedDir (e.g. dark a1) outside best's step-1 bleed.
      const obF = (otherToIdx & 7) + df;
      const obR = (otherToIdx >> 3) + dr;
      if (obF >= 0 && obF < 8 && obR >= 0 && obR < 8) {
        const obIdx = (obR << 3) | obF;
        if (
          obIdx !== bestToIdx &&
          obIdx !== bestStep1BleedIdx &&
          otherDiff >= indirectDestFloor &&
          (diffScores[obIdx] ?? 0) >= this.config.diffSquareThreshold
        ) {
          return other;
        }
      }
    }

    return null;
  }

  private evaluateDiff(
    diffScores: SquareChangeMap,
    bleedDir: [number, number] | null = null
  ): Omit<FrameEvaluation, 'isStable' | 'stableDurationMs'> & { sightlineConflict?: MoveDetail } {
    const {
      diffSquareThreshold,
      diffNoiseFloor,
      diffMinMatchScore,
      diffMinMoveMargin,
      diffOutSquarePenaltyWeight,
    } = this.config;

    let maxDiff = 0;
    const highSquares: SquareIndex[] = [];
    for (let i = 0; i < 64; i++) {
      const v = diffScores[i] ?? 0;
      if (v > maxDiff) maxDiff = v;
      if (v >= diffSquareThreshold) highSquares.push(i);
    }

    if (highSquares.length === 0) {
      return {
        kind: 'STAY',
        mode: 'diff',
        margin: diffSquareThreshold - maxDiff,
      };
    }

    // Deduplicate promotions by (from, to) — default to Queen in diff mode
    const uniqueMoves: CachedMoveEntry[] = [];
    const seenFromTo = new Set<string>();
    for (const entry of this.cachedMoves) {
      const key = `${entry.detail.from}${entry.detail.to}`;
      if (seenFromTo.has(key)) continue;
      if (entry.detail.promotion && entry.detail.promotion !== 'q') continue;
      seenFromTo.add(key);
      uniqueMoves.push(entry);
    }

    interface DiffCandidate {
      entry: CachedMoveEntry;
      score: number;
      inMean: number;
      inMin: number;
      outPenalty: number;
    }

    const candidates: DiffCandidate[] = [];
    const minInRequired = diffSquareThreshold * 0.65;
    const isOblique = bleedDir !== null;
    // In oblique phone-stand views, distant far-edge border squares & 3D piece projections
    // create bounded secondary diffs; attenuate them while still catching bumps/wrong moves.
    const effectiveOutWeight = isOblique
      ? Math.min(diffOutSquarePenaltyWeight, 0.45)
      : diffOutSquarePenaltyWeight;

    for (const entry of uniqueMoves) {
      const expected = entry.detail.changedSquares;
      let inSum = 0;
      let inMin = Infinity;
      for (const idx of expected) {
        const val = diffScores[idx] ?? 0;
        inSum += val;
        if (val < inMin) inMin = val;
      }
      const inMean = inSum / expected.length;
      const bleedSet = this.getPerspectiveBleedSet(expected, bleedDir);

      let outPenalty = 0;
      for (let i = 0; i < 64; i++) {
        if (entry.changedSet.has(i)) continue;
        const excess = (diffScores[i] ?? 0) - diffNoiseFloor;
        if (excess <= 0) continue;
        if (bleedSet.has(i)) {
          outPenalty += excess * 0.08;
        } else if (isOblique && this.isFarEdgeSquare(i, bleedDir)) {
          outPenalty += excess * 0.45;
        } else {
          outPenalty += excess;
        }
      }

      const score = inMean - effectiveOutWeight * outPenalty;
      candidates.push({ entry, score, inMean, inMin, outPenalty });
    }

    candidates.sort((a, b) => b.score - a.score);

    // Check king-first partial castling before rejecting
    const partialCastle = this.detectDiffPartialCastle(diffScores, candidates[0]?.score ?? -Infinity);
    if (partialCastle) {
      return {
        kind: 'PARTIAL_CASTLE',
        mode: 'diff',
        partialCastle,
        margin: 0,
      };
    }

    const best = candidates[0];
    const second = candidates[1];

    if (
      best &&
      best.inMin >= minInRequired &&
      best.inMean >= diffSquareThreshold &&
      best.score >= diffMinMatchScore
    ) {
      const margin = second ? best.score - second.score : best.score;
      const bestCandidate: ScoredMoveCandidate = {
        move: best.entry.detail,
        score: best.score,
        confidence: Math.max(0, Math.min(1, best.score)),
        mode: 'diff',
      };
      const secondBestCandidate: ScoredMoveCandidate | undefined = second
        ? {
            move: second.entry.detail,
            score: second.score,
            confidence: Math.max(0, Math.min(1, second.score)),
            mode: 'diff',
          }
        : undefined;

      // Guard against oblique 3D bleed confusing collinear slides (e.g. Re1->b1 misread as Re1->d1):
      // yield AMBIGUOUS so the VLM disambiguates the exact square under the piece's base.
      const sightlineConflict = this.hasObliqueSightlineAmbiguity(
        best.entry.detail,
        uniqueMoves.map((m) => m.detail),
        diffScores,
        bleedDir
      );
      if (sightlineConflict) {
        return {
          kind: 'AMBIGUOUS',
          mode: 'diff',
          bestCandidate,
          secondBestCandidate,
          margin: 0,
          sightlineConflict,
        };
      }

      if (margin >= diffMinMoveMargin) {
        return {
          kind: 'MOVE_CANDIDATE',
          mode: 'diff',
          bestCandidate,
          secondBestCandidate,
          margin,
        };
      }

      return {
        kind: 'AMBIGUOUS',
        mode: 'diff',
        bestCandidate,
        secondBestCandidate,
        margin,
      };
    }

    const wrongSquares = highSquares.map(indexToSquare);
    const discrepancies: SquareDiscrepancy[] = highSquares.map((idx) => ({
      square: indexToSquare(idx),
      index: idx,
      expected: classIdToLabel(this.baseClasses[idx]),
      diffScore: diffScores[idx],
    }));

    return {
      kind: 'MISMATCH',
      mode: 'diff',
      mismatch: {
        hint: `Unexpected board change on ${wrongSquares.join(', ')}.`,
        wrongSquares,
        discrepancies,
        isPartialCastle: false,
      },
      margin: 0,
    };
  }

  private detectDiffPartialCastle(
    diffScores: SquareChangeMap,
    bestLegalMoveScore: number
  ): PartialCastleInfo | null {
    const { diffSquareThreshold, diffNoiseFloor } = this.config;
    const minInRequired = diffSquareThreshold * 0.65;

    const castleEntries = this.cachedMoves.filter(
      (e) => e.detail.flags.includes('k') || e.detail.flags.includes('q')
    );

    for (const entry of castleEntries) {
      const [kFrom, kTo, rFrom, rTo] = entry.detail.changedSquares;
      const kingSet = new Set([kFrom, kTo]);

      const kFromV = diffScores[kFrom] ?? 0;
      const kToV = diffScores[kTo] ?? 0;
      const rFromV = diffScores[rFrom] ?? 0;
      const rToV = diffScores[rTo] ?? 0;

      // King moved first, rook not yet moved, no other squares changed
      if (
        Math.min(kFromV, kToV) >= minInRequired &&
        (kFromV + kToV) / 2 >= diffSquareThreshold &&
        Math.max(rFromV, rToV) < diffSquareThreshold
      ) {
        let outPenalty = 0;
        for (let i = 0; i < 64; i++) {
          if (kingSet.has(i)) continue;
          const excess = (diffScores[i] ?? 0) - diffNoiseFloor;
          if (excess > 0) outPenalty += excess;
        }
        const partialScore = (kFromV + kToV) / 2 - this.config.diffOutSquarePenaltyWeight * outPenalty;
        if (outPenalty < 0.2 && partialScore > bestLegalMoveScore) {
          return buildPartialCastleInfo(entry.detail, 'king');
        }
      }
    }

    return null;
  }

  /* ==========================================================================
   * Opponent Move Verification (Probabilistic & Diff)
   * ======================================================================== */

  private verifyOpponentProbabilistic(
    probs: SquareProbabilities,
    prevFen: string,
    expectedMove: MoveDetail,
    expectedFen: string,
    bleedDir: [number, number] | null = null
  ): Omit<OpponentVerificationEvaluation, 'stableDurationMs'> {
    const prevClasses = fenToBoardClasses(prevFen);
    const expClasses = fenToBoardClasses(expectedFen);

    const llPrev = boardLogLikelihood(probs, prevClasses);
    const llExp = boardLogLikelihood(probs, expClasses);

    const rawExpDiscrepancies = findProbDiscrepancies(probs, expClasses, 0.6, 0.3);
    const expDiscrepancies =
      rawExpDiscrepancies.length === 1 &&
      !expectedMove.changedSquares.includes(rawExpDiscrepancies[0].index) &&
      isProbDiscrepancyOccluded(expClasses, rawExpDiscrepancies[0], bleedDir)
        ? []
        : rawExpDiscrepancies;

    const changedMeanExp =
      expectedMove.changedSquares.reduce(
        (sum, idx) => sum + (probs[idx]?.[expClasses[idx]] ?? 0),
        0
      ) / expectedMove.changedSquares.length;

    if (
      llExp > llPrev + 1.0 &&
      expDiscrepancies.length === 0 &&
      changedMeanExp >= this.config.probMinChangedSquareProb
    ) {
      return {
        kind: 'MATCH_EXPECTED',
        mode: 'probabilistic',
        confidence: Math.min(1, changedMeanExp),
      };
    }

    const prevDiscrepancies = filterSingleOccludedDiscrepancy(
      prevClasses,
      findProbDiscrepancies(probs, prevClasses, 0.6, 0.3),
      bleedDir
    );

    if (prevDiscrepancies.length === 0 && llPrev >= llExp - 0.5) {
      return {
        kind: 'MATCH_PREV',
        mode: 'probabilistic',
        confidence: 1,
      };
    }

    // Check both king-first and rook-first partial castling for opponent's castling move
    if (expectedMove.flags.includes('k') || expectedMove.flags.includes('q')) {
      for (const movedPart of ['king', 'rook'] as const) {
        const partialClasses = makePartialCastleClasses(prevClasses, expectedMove, movedPart);
        const partialDiscrepancies = findProbDiscrepancies(probs, partialClasses, 0.6, 0.3);
        const partialLL = boardLogLikelihood(probs, partialClasses);
        if (partialDiscrepancies.length === 0 && partialLL > llPrev + 1.0) {
          const partialCastle = buildPartialCastleInfo(expectedMove, movedPart);
          return {
            kind: 'PARTIAL_CASTLE',
            mode: 'probabilistic',
            confidence: 0.9,
            partialCastle,
            mismatch: {
              hint: partialCastle.hint,
              wrongSquares: partialCastle.remainingSquares,
              discrepancies: expDiscrepancies,
              isPartialCastle: true,
            },
          };
        }
      }
    }

    // Fast play: check if user already executed expectedMove AND immediately played one legal reply
    const comboReply = this.detectOpponentPlusPlayerReplyProb(
      probs,
      llPrev,
      llExp,
      prevClasses,
      expectedMove,
      expectedFen,
      bleedDir
    );
    if (comboReply) {
      return {
        kind: 'MATCH_EXPECTED_AND_PLAYER_MOVE',
        mode: 'probabilistic',
        confidence: comboReply.confidence,
        playerReplyCandidate: comboReply,
      };
    }

    return {
      kind: 'MISMATCH',
      mode: 'probabilistic',
      confidence: 0,
      mismatch: buildProbMismatchHint(expDiscrepancies, expectedMove),
    };
  }

  private detectOpponentPlusPlayerReplyProb(
    probs: SquareProbabilities,
    llPrev: number,
    llExp: number,
    prevClasses: readonly PieceClassId[],
    expectedMove: MoveDetail,
    expectedFen: string,
    bleedDir: [number, number] | null = null
  ): ScoredMoveCandidate | null {
    const legalReplies = enumerateLegalMoves(expectedFen);
    if (legalReplies.length === 0) return null;

    // Group promotions by (from, to) defaulting to Queen unless non-Queen clearly wins
    const groups = new Map<string, MoveDetail[]>();
    for (const move of legalReplies) {
      const key = `${move.from}${move.to}`;
      const list = groups.get(key);
      if (list) list.push(move);
      else groups.set(key, [move]);
    }

    interface ReplyScore {
      move: MoveDetail;
      afterClasses: PieceClassId[];
      ll: number;
      changedMeanProb: number;
    }

    const scored: ReplyScore[] = [];
    for (const entries of groups.values()) {
      let chosen = entries[0];
      let chosenClasses = fenToBoardClasses(chosen.fenAfter);
      let chosenLL = boardLogLikelihood(probs, chosenClasses);

      if (entries.length > 1) {
        const queen = entries.find((m) => m.promotion === 'q') ?? entries[0];
        const queenClasses = fenToBoardClasses(queen.fenAfter);
        const queenLL = boardLogLikelihood(probs, queenClasses);
        chosen = queen;
        chosenClasses = queenClasses;
        chosenLL = queenLL;

        for (const e of entries) {
          if (e === queen) continue;
          const cls = fenToBoardClasses(e.fenAfter);
          const ll = boardLogLikelihood(probs, cls);
          if (ll - queenLL >= this.config.promotionNonQueenMargin && ll > chosenLL) {
            chosen = e;
            chosenClasses = cls;
            chosenLL = ll;
          }
        }
      }

      const changedMeanProb =
        chosen.changedSquares.reduce(
          (sum, idx) => sum + (probs[idx]?.[chosenClasses[idx]] ?? 0),
          0
        ) / chosen.changedSquares.length;

      scored.push({ move: chosen, afterClasses: chosenClasses, ll: chosenLL, changedMeanProb });
    }

    scored.sort((a, b) => b.ll - a.ll);
    const best = scored[0];
    const second = scored[1];
    if (!best) return null;

    const margin = second ? best.ll - second.ll : best.ll - llExp;
    if (
      best.ll <= llPrev + 2.0 ||
      best.ll <= llExp + 1.5 ||
      margin < this.config.probMinMoveMargin ||
      best.changedMeanProb < this.config.probMinChangedSquareProb
    ) {
      return null;
    }

    const rawDiscrepancies = findProbDiscrepancies(probs, best.afterClasses, 0.6, 0.3);
    if (rawDiscrepancies.length > 0) {
      // Tolerate at most 1 occluded bystander square (e.g. opponent's captured pawn on c4
      // hidden behind a foreground knight on c3) ONLY when the discrepancy is outside the
      // reply move itself AND the opponent's origin square cleanly vacated.
      const oppFromIdx = squareToIndex(expectedMove.from);
      const oppFromOrigProb = probs[oppFromIdx]?.[prevClasses[oppFromIdx]] ?? 0;
      const oppFromEmptyProb = probs[oppFromIdx]?.[PieceClassIndex.Empty] ?? 0;
      const oppOriginVacated =
        oppFromOrigProb < 0.3 &&
        (oppFromEmptyProb >= 0.6 || best.move.to === expectedMove.from);
      const singleOccludedBystander =
        rawDiscrepancies.length === 1 &&
        oppOriginVacated &&
        !best.move.changedSquares.includes(rawDiscrepancies[0].index) &&
        isProbDiscrepancyOccluded(best.afterClasses, rawDiscrepancies[0], bleedDir);
      if (!singleOccludedBystander) return null;
    }

    return {
      move: best.move,
      score: best.ll - llExp,
      confidence: Math.min(1, best.changedMeanProb),
      mode: 'probabilistic',
    };
  }

  private detectOpponentPlusPlayerReplyDiff(
    diffScores: SquareChangeMap,
    prevFen: string,
    expectedMove: MoveDetail,
    expectedFen: string,
    bleedDir: [number, number] | null
  ): ScoredMoveCandidate | null {
    const {
      diffSquareThreshold,
      diffNoiseFloor,
      diffMinMatchScore,
      diffMinMoveMargin,
      diffOutSquarePenaltyWeight,
    } = this.config;

    const prevClasses = fenToBoardClasses(prevFen);
    const oppFromIdx = squareToIndex(expectedMove.from);
    const minInRequired = diffSquareThreshold * 0.65;
    if ((diffScores[oppFromIdx] ?? 0) < minInRequired) {
      return null;
    }

    const rawReplies = enumerateLegalMoves(expectedFen);
    if (rawReplies.length === 0) return null;

    // Deduplicate promotions to Queen in diff mode
    const uniqueReplies: MoveDetail[] = [];
    const seenFromTo = new Set<string>();
    for (const m of rawReplies) {
      const key = `${m.from}${m.to}`;
      if (seenFromTo.has(key)) continue;
      if (m.promotion && m.promotion !== 'q') continue;
      seenFromTo.add(key);
      uniqueReplies.push(m);
    }

    const isOblique = bleedDir !== null;
    const effectiveOutWeight = isOblique
      ? Math.min(diffOutSquarePenaltyWeight, 0.45)
      : diffOutSquarePenaltyWeight;
    const oppBleedSet = this.getPerspectiveBleedSet(expectedMove.changedSquares, bleedDir, {
      tallPiece: expectedMove.piece !== 'p',
    });
    const oppToIdx = squareToIndex(expectedMove.to);

    interface ComboCandidate {
      move: MoveDetail;
      score: number;
      inMean: number;
      inMin: number;
      replyFromDiff: number;
    }

    const candidates: ComboCandidate[] = [];
    for (const reply of uniqueReplies) {
      const replyFromIdx = squareToIndex(reply.from);
      const replyToIdx = squareToIndex(reply.to);
      const isDirectRecapture = replyToIdx === oppToIdx;

      // Never guess a local combo when the reply's origin or destination lies inside the
      // opponent move's 3D perspective bleed shadow (e.g., Ne5 bleeding onto d5/c5 causing a
      // phantom c6->c5 detection). Escalate to VLM instead.
      if (oppBleedSet.has(replyFromIdx)) continue;
      if (!isDirectRecapture && oppBleedSet.has(replyToIdx)) continue;

      const replyFromDiff = diffScores[replyFromIdx] ?? 0;
      const replyToDiff = diffScores[replyToIdx] ?? 0;
      // Player's own piece MUST have clearly vacated its origin square and (unless recapturing
      // on the opponent's landing square) clearly appeared on its destination square.
      if (replyFromDiff < Math.max(diffSquareThreshold, 0.5)) continue;
      if (!isDirectRecapture && replyToDiff < Math.max(diffSquareThreshold, 0.45)) continue;

      const afterClasses = fenToBoardClasses(reply.fenAfter);
      const netChanged: SquareIndex[] = [];
      for (let i = 0; i < 64; i++) {
        if (prevClasses[i] !== afterClasses[i]) {
          netChanged.push(i);
        }
      }
      if (netChanged.length < 2) continue;

      let inSum = 0;
      let inMin = Infinity;
      for (const idx of netChanged) {
        const val = diffScores[idx] ?? 0;
        inSum += val;
        if (val < inMin) inMin = val;
      }
      const inMean = inSum / netChanged.length;
      const netSet = new Set(netChanged);
      const bleedSet = this.getPerspectiveBleedSet(netChanged, bleedDir, {
        tallPiece: expectedMove.piece !== 'p' || reply.piece !== 'p',
      });

      let outPenalty = 0;
      for (let i = 0; i < 64; i++) {
        if (netSet.has(i)) continue;
        const excess = (diffScores[i] ?? 0) - diffNoiseFloor;
        if (excess <= 0) continue;
        if (bleedSet.has(i)) {
          outPenalty += excess * 0.08;
        } else if (isOblique && this.isFarEdgeSquare(i, bleedDir)) {
          outPenalty += excess * 0.45;
        } else {
          outPenalty += excess;
        }
      }

      const score = inMean - effectiveOutWeight * outPenalty;
      candidates.push({ move: reply, score, inMean, inMin, replyFromDiff });
    }

    if (candidates.length === 0) return null;
    candidates.sort((a, b) => b.score - a.score);

    const best = candidates[0];
    const second = candidates[1];
    const margin = second ? best.score - second.score : best.score;

    if (
      best.inMin < minInRequired ||
      best.inMean < Math.max(diffSquareThreshold, 0.52) ||
      best.score < Math.max(diffMinMatchScore, 0.46) ||
      margin < Math.max(diffMinMoveMargin, 0.16)
    ) {
      return null;
    }

    // If the player's reply is a collinear slide along the oblique bleed axis with a competing
    // changed square, let the VLM disambiguate rather than guessing locally.
    if (this.hasObliqueSightlineAmbiguity(best.move, uniqueReplies, diffScores, bleedDir)) {
      return null;
    }

    return {
      move: best.move,
      score: best.score,
      confidence: Math.max(0, Math.min(1, best.score)),
      mode: 'diff',
    };
  }

  private verifyOpponentDiff(
    diffScores: SquareChangeMap,
    prevFen: string,
    expectedMove: MoveDetail,
    expectedFen: string,
    bleedDir: [number, number] | null = null
  ): Omit<OpponentVerificationEvaluation, 'stableDurationMs'> {
    const { diffSquareThreshold, diffNoiseFloor } = this.config;
    const minInRequired = diffSquareThreshold * 0.65;

    const changedIndices: SquareIndex[] = [];
    for (let i = 0; i < 64; i++) {
      if ((diffScores[i] ?? 0) >= diffSquareThreshold) {
        changedIndices.push(i);
      }
    }

    if (changedIndices.length === 0) {
      return {
        kind: 'MATCH_PREV',
        mode: 'diff',
        confidence: 1,
      };
    }

    const expected = expectedMove.changedSquares;
    const expectedSet = new Set(expected);
    const bleedSet = this.getPerspectiveBleedSet(expected, bleedDir, {
      tallPiece: expectedMove.piece !== 'p',
    });
    const isOblique = bleedDir !== null;

    const missingIndices = expected.filter((idx) => (diffScores[idx] ?? 0) < minInRequired);
    // Ignore squares directly behind the expected move along the 3D camera sightline (piece body projection)
    const unexpectedIndices = changedIndices.filter(
      (idx) => !expectedSet.has(idx) && !bleedSet.has(idx)
    );

    const expectedVals = expected.map((idx) => diffScores[idx] ?? 0);
    const inMean = expectedVals.reduce((sum, v) => sum + v, 0) / expected.length;
    const inMax = Math.max(...expectedVals);

    let outExcess = 0;
    let nonRimOutExcess = 0;
    for (let i = 0; i < 64; i++) {
      if (expectedSet.has(i) || bleedSet.has(i)) continue;
      const ex = (diffScores[i] ?? 0) - diffNoiseFloor;
      if (ex > 0) {
        const isRim = this.isOuterRimSquare(i);
        if (!isRim) nonRimOutExcess += ex;
        outExcess += isOblique && this.isFarEdgeSquare(i, bleedDir) ? ex * 0.45 : ex;
      }
    }

    const maxAllowedOutExcess = isOblique ? 0.65 : 0.35;
    if (
      missingIndices.length === 0 &&
      unexpectedIndices.length === 0 &&
      inMean >= diffSquareThreshold &&
      outExcess < maxAllowedOutExcess
    ) {
      return {
        kind: 'MATCH_EXPECTED',
        mode: 'diff',
        confidence: Math.min(1, inMean),
      };
    }

    // In oblique phone-stand views, a tiny 1-2px stand/mat vibration while placing the opponent's piece
    // can trigger mild edge-diff spikes on occupied outer-rim squares (ranks 1/8 or files a/h).
    // Accept when every expected square clearly changed (strong peak) and all unexpected diffs are
    // strictly weaker outer-rim vibration with quiet interior squares.
    if (
      isOblique &&
      missingIndices.length === 0 &&
      inMean >= 0.55 &&
      inMax >= 0.7 &&
      unexpectedIndices.length > 0 &&
      unexpectedIndices.length <= 3 &&
      nonRimOutExcess < 0.35
    ) {
      const rimCap = Math.min(0.75, Math.max(inMean, 0.65));
      const onlyMildRimVibration = unexpectedIndices.every(
        (idx) => this.isOuterRimSquare(idx) && (diffScores[idx] ?? 0) < rimCap
      );
      if (onlyMildRimVibration) {
        return {
          kind: 'MATCH_EXPECTED',
          mode: 'diff',
          confidence: Math.min(0.92, inMean),
        };
      }
    }

    // Check king-first or rook-first partial castling
    if (
      (expectedMove.flags.includes('k') || expectedMove.flags.includes('q')) &&
      unexpectedIndices.length === 0
    ) {
      const [kFrom, kTo, rFrom, rTo] = expected;
      const kingMoved =
        (diffScores[kFrom] ?? 0) >= minInRequired &&
        (diffScores[kTo] ?? 0) >= minInRequired &&
        Math.max(diffScores[rFrom] ?? 0, diffScores[rTo] ?? 0) < diffSquareThreshold;
      const rookMoved =
        (diffScores[rFrom] ?? 0) >= minInRequired &&
        (diffScores[rTo] ?? 0) >= minInRequired &&
        Math.max(diffScores[kFrom] ?? 0, diffScores[kTo] ?? 0) < diffSquareThreshold;

      if (kingMoved || rookMoved) {
        const movedPart = kingMoved ? 'king' : 'rook';
        const partialCastle = buildPartialCastleInfo(expectedMove, movedPart);
        return {
          kind: 'PARTIAL_CASTLE',
          mode: 'diff',
          confidence: 0.85,
          partialCastle,
          mismatch: {
            hint: partialCastle.hint,
            wrongSquares: partialCastle.remainingSquares,
            discrepancies: [],
            isPartialCastle: true,
          },
        };
      }
    }

    // Fast play: check if user played BOTH the opponent's move AND their own legal reply immediately
    const comboReply = this.detectOpponentPlusPlayerReplyDiff(
      diffScores,
      prevFen,
      expectedMove,
      expectedFen,
      bleedDir
    );
    if (comboReply) {
      return {
        kind: 'MATCH_EXPECTED_AND_PLAYER_MOVE',
        mode: 'diff',
        confidence: comboReply.confidence,
        playerReplyCandidate: comboReply,
      };
    }

    const missingSquares = missingIndices.map(indexToSquare);
    const unexpectedSquares = unexpectedIndices.map(indexToSquare);
    const wrongSquares = [...new Set([...missingSquares, ...unexpectedSquares])];

    const parts: string[] = [];
    if (missingSquares.length > 0) {
      parts.push(`missing expected move on ${missingSquares.join(', ')}`);
    }
    if (unexpectedSquares.length > 0) {
      parts.push(`unexpected change on ${unexpectedSquares.join(', ')}`);
    }

    const expClasses = fenToBoardClasses(expectedMove.fenAfter);
    const discrepancies: SquareDiscrepancy[] = wrongSquares.map((sq) => {
      const idx = squareToIndex(sq);
      return {
        square: sq,
        index: idx,
        expected: classIdToLabel(expClasses[idx]),
        diffScore: diffScores[idx],
      };
    });

    return {
      kind: 'MISMATCH',
      mode: 'diff',
      confidence: 0,
      mismatch: {
        hint: `Board mismatch: ${parts.join('; ')}. Expected ${expectedMove.spokenFull}.`,
        wrongSquares,
        discrepancies,
        isPartialCastle: false,
      },
    };
  }
}
