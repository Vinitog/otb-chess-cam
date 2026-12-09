import { Chess } from 'chess.js';
import {
  PieceClassIndex,
  type BoardCorners,
  type BoardObservation,
  type BoardVisionEngine,
  type PieceClassId,
  type PlayerColor,
  type SquareChangeMap,
  type SquareName,
  type SquareProbabilities,
  type VisionFrameContext,
  type VisionEngineMode,
} from '../types/index.ts';

const STARTING_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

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

const CLASS_TO_FEN_CHAR: readonly string[] = [
  '',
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
];

export interface SimulatedEngineOptions {
  /** Initial physical board FEN. Default: standard starting position. */
  initialFen?: string;
  /** Output modality: 'hybrid' (both probs + diffScores), 'probabilistic', or 'diff'. Default: 'hybrid'. */
  outputMode?: VisionEngineMode;
  /** Synthetic observation probability noise in [0, 0.45]. Default: 0.04. */
  noiseLevel?: number;
  /** Simulated board corners emitted for overlay visualization. */
  corners?: BoardCorners;
}

export interface SimulatedMoveResult {
  ok: boolean;
  fen: string;
  san?: string;
  uci?: string;
  error?: string;
}

const DEFAULT_SIMULATED_CORNERS: BoardCorners = [
  [0.14, 0.14],
  [0.86, 0.14],
  [0.86, 0.86],
  [0.14, 0.86],
];

function squareToIndex(square: SquareName): number {
  const file = square.charCodeAt(0) - 97;
  const rank = Number(square[1]);
  if (file < 0 || file > 7 || rank < 1 || rank > 8 || Number.isNaN(rank)) {
    throw new Error(`Invalid square name: "${square}"`);
  }
  return (8 - rank) * 8 + file;
}

/**
 * Parse a FEN placement field into a 64-element array of canonical PieceClassId (0=a8 .. 63=h1).
 */
export function parseFenToClasses(fen: string): PieceClassId[] {
  const placement = fen.trim().split(/\s+/)[0];
  const out = new Array<PieceClassId>(64).fill(PieceClassIndex.Empty);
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
      out[idx++] = cls;
    }
  }
  if (idx !== 64) {
    throw new Error(`FEN placement did not resolve to 64 squares: "${fen}"`);
  }
  return out;
}

/**
 * Serialize a 64-element PieceClassId array back into a FEN placement string.
 */
export function classesToFenPlacement(classes: readonly PieceClassId[]): string {
  const ranks: string[] = [];
  for (let r = 0; r < 8; r++) {
    let emptyRun = 0;
    let rankStr = '';
    for (let f = 0; f < 8; f++) {
      const cls = classes[r * 8 + f];
      if (cls === PieceClassIndex.Empty) {
        emptyRun++;
      } else {
        if (emptyRun > 0) {
          rankStr += String(emptyRun);
          emptyRun = 0;
        }
        rankStr += CLASS_TO_FEN_CHAR[cls];
      }
    }
    if (emptyRun > 0) rankStr += String(emptyRun);
    ranks.push(rankStr);
  }
  return ranks.join('/');
}

/**
 * Build realistic calibrated 64x13 softmax probabilities from 64 piece classes.
 */
export function boardClassesToProbs(
  classes: readonly PieceClassId[],
  noiseLevel = 0.04
): SquareProbabilities {
  const clampedNoise = Math.min(0.45, Math.max(0, noiseLevel));
  const trueProb = 1 - clampedNoise;
  const otherProb = clampedNoise / 12;

  const probs: SquareProbabilities = new Array(64);
  for (let sq = 0; sq < 64; sq++) {
    const row = new Array<number>(13).fill(otherProb);
    row[classes[sq]] = trueProb;
    probs[sq] = row;
  }
  return probs;
}

/**
 * Convert any FEN directly into synthetic 64x13 calibrated piece probabilities.
 */
export function fenToSyntheticProbs(fen: string, noiseLevel = 0.04): SquareProbabilities {
  return boardClassesToProbs(parseFenToClasses(fen), noiseLevel);
}

/**
 * Compute synthetic 64-square normalized diff scores [0, 1] between a reference and current board.
 */
export function computeSyntheticDiffScores(
  refClasses: readonly PieceClassId[],
  curClasses: readonly PieceClassId[],
  noiseLevel = 0.04
): SquareChangeMap {
  const clampedNoise = Math.min(0.45, Math.max(0, noiseLevel));
  const unchangedScore = Math.min(0.12, clampedNoise * 0.6);
  const changedScore = Math.max(0.55, 0.9 - clampedNoise * 0.5);

  const diffs: SquareChangeMap = new Array<number>(64);
  for (let sq = 0; sq < 64; sq++) {
    diffs[sq] = refClasses[sq] === curClasses[sq] ? unchangedScore : changedScore;
  }
  return diffs;
}

/**
 * Camera-less dry-run engine for testing the full hands-free game & verification loop
 * without a physical chessboard or webcam.
 *
 * Allows the UI or automated tests to inject:
 * - Exact legal moves (`injectMove('e2e4')`)
 * - Wrong-square mistakes (`injectWrongMove('g8', 'e7')`)
 * - Half-completed castling (`injectPartialCastle('k', 'w', 'king')`)
 * - Hand-in-frame occlusion (`setHandPresent(true)`)
 * - Physical move-back undo (`injectUndoToReference()`)
 */
export class SimulatedCameraEngine implements BoardVisionEngine {
  readonly id = 'simulated';
  readonly name = 'Simulated Camera (Dry-Run)';
  readonly description =
    'Camera-less simulator for testing moves, opponent verification, castling, hand occlusion, and mistakes.';
  readonly mode: VisionEngineMode;

  private ready = false;
  private outputMode: VisionEngineMode;
  private noiseLevel: number;
  private corners: BoardCorners;

  private physicalClasses: PieceClassId[];
  private physicalFen: string;
  private referenceClasses: PieceClassId[];
  private referenceFen: string;
  private hasExplicitPhysicalState = false;

  private handPresent = false;
  private motionScore = 0.01;

  constructor(options?: SimulatedEngineOptions) {
    const startFen = options?.initialFen ?? STARTING_FEN;
    this.outputMode = options?.outputMode ?? 'hybrid';
    this.mode = this.outputMode;
    this.noiseLevel = options?.noiseLevel ?? 0.04;
    this.corners = options?.corners ?? DEFAULT_SIMULATED_CORNERS;
    this.physicalFen = startFen;
    this.referenceFen = startFen;
    this.physicalClasses = parseFenToClasses(startFen);
    this.referenceClasses = [...this.physicalClasses];
  }

  async init(): Promise<void> {
    this.ready = true;
  }

  dispose(): void {
    this.ready = false;
  }

  isReady(): boolean {
    return this.ready;
  }

  setCorners(corners: BoardCorners): void {
    this.corners = corners;
  }

  setReferenceFrame(_imageData: ImageData, fen?: string): void {
    if (fen) {
      this.setReferenceFen(fen);
    } else {
      this.referenceClasses = [...this.physicalClasses];
      this.referenceFen = this.physicalFen;
    }
  }

  setOutputMode(mode: VisionEngineMode): void {
    this.outputMode = mode;
  }

  getOutputMode(): VisionEngineMode {
    return this.outputMode;
  }

  setNoiseLevel(noise: number): void {
    this.noiseLevel = Math.min(0.45, Math.max(0, noise));
  }

  getPhysicalFen(): string {
    return this.physicalFen;
  }

  getReferenceFen(): string {
    return this.referenceFen;
  }

  getPhysicalClasses(): PieceClassId[] {
    return [...this.physicalClasses];
  }

  /** Reset both physical and reference boards to a clean FEN (defaults to starting position). */
  reset(fen = STARTING_FEN): void {
    this.physicalFen = fen;
    this.referenceFen = fen;
    this.physicalClasses = parseFenToClasses(fen);
    this.referenceClasses = [...this.physicalClasses];
    this.hasExplicitPhysicalState = true;
    this.handPresent = false;
    this.motionScore = 0.01;
  }

  /** Directly place the simulated physical board into any FEN state. */
  setPhysicalFen(fen: string): void {
    this.physicalClasses = parseFenToClasses(fen);
    this.physicalFen = fen;
    this.hasExplicitPhysicalState = true;
  }

  /** Set the baseline reference FEN used to synthesize `diffScores`. */
  setReferenceFen(fen: string): void {
    this.referenceClasses = parseFenToClasses(fen);
    this.referenceFen = fen;
  }

  /**
   * Apply a legal UCI move (e.g. 'e2e4', 'e1g1', 'e7e8q') onto the physical board.
   * Uses the provided baseFen if given, otherwise applies on top of the current physical FEN.
   */
  injectMove(uci: string, baseFen?: string): SimulatedMoveResult {
    const cleanUci = uci.trim().toLowerCase();
    const startFen = baseFen ?? this.physicalFen;
    try {
      const chess = new Chess(startFen);
      const from = cleanUci.slice(0, 2);
      const to = cleanUci.slice(2, 4);
      const promotion = cleanUci.length >= 5 ? (cleanUci[4] as 'q' | 'r' | 'b' | 'n') : undefined;
      const move = chess.move({ from, to, promotion });
      if (!move) {
        return { ok: false, fen: this.physicalFen, error: `Illegal move "${uci}"` };
      }
      const nextFen = chess.fen();
      this.physicalFen = nextFen;
      this.physicalClasses = parseFenToClasses(nextFen);
      this.hasExplicitPhysicalState = true;
      return { ok: true, fen: nextFen, san: move.san, uci: cleanUci };
    } catch (err) {
      return {
        ok: false,
        fen: this.physicalFen,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  /**
   * Move any piece arbitrarily from `from` to `to` (bypassing chess legality) to simulate
   * human mistakes such as placing an opponent's piece on the wrong square.
   */
  injectWrongMove(from: SquareName, to: SquareName): { ok: boolean; fen: string } {
    const fromIdx = squareToIndex(from.toLowerCase());
    const toIdx = squareToIndex(to.toLowerCase());
    const next = [...this.physicalClasses];
    const movingPiece = next[fromIdx];
    if (movingPiece === PieceClassIndex.Empty) {
      return { ok: false, fen: this.physicalFen };
    }
    next[fromIdx] = PieceClassIndex.Empty;
    next[toIdx] = movingPiece;
    this.physicalClasses = next;
    const parts = this.physicalFen.split(/\s+/);
    parts[0] = classesToFenPlacement(next);
    this.physicalFen = parts.join(' ');
    this.hasExplicitPhysicalState = true;
    return { ok: true, fen: this.physicalFen };
  }

  /**
   * Simulate half-completed castling (moving ONLY the king or ONLY the rook) so tests
   * and UI demos can verify PARTIAL_CASTLE tolerance without premature mismatch alerts.
   */
  injectPartialCastle(
    side: 'k' | 'q',
    color: PlayerColor,
    movedPart: 'king' | 'rook' = 'king'
  ): { ok: boolean; fen: string } {
    const rank = color === 'w' ? '1' : '8';
    const [kFrom, kTo, rFrom, rTo]: [SquareName, SquareName, SquareName, SquareName] =
      side === 'k'
        ? [`e${rank}`, `g${rank}`, `h${rank}`, `f${rank}`]
        : [`e${rank}`, `c${rank}`, `a${rank}`, `d${rank}`];

    return movedPart === 'king'
      ? this.injectWrongMove(kFrom, kTo)
      : this.injectWrongMove(rFrom, rTo);
  }

  /**
   * Physically move pieces back to the reference state (`S_curr`) to exercise the
   * PENDING_SEND physical undo window.
   */
  injectUndoToReference(): void {
    this.physicalClasses = [...this.referenceClasses];
    this.physicalFen = this.referenceFen;
    this.hasExplicitPhysicalState = true;
  }

  /** Toggle simulated hand-in-frame occlusion and optional motion energy. */
  setHandPresent(present: boolean, motionScore?: number): void {
    this.handPresent = present;
    this.motionScore = motionScore ?? (present ? 0.55 : 0.01);
  }

  async processFrame(_imageData: ImageData, ctx: VisionFrameContext): Promise<BoardObservation> {
    return this.generateObservation(ctx);
  }

  /** Convenience method usable without constructing a dummy ImageData in UI dry-runs or tests. */
  generateObservation(ctx: VisionFrameContext): BoardObservation {
    const start = performance.now();

    if (!this.hasExplicitPhysicalState && ctx.fen) {
      this.physicalFen = ctx.fen;
      this.physicalClasses = parseFenToClasses(ctx.fen);
      this.referenceFen = ctx.fen;
      this.referenceClasses = [...this.physicalClasses];
      this.hasExplicitPhysicalState = true;
    }

    if (ctx.captureReference) {
      if (ctx.fen) {
        this.setReferenceFen(ctx.fen);
      } else {
        this.referenceClasses = [...this.physicalClasses];
        this.referenceFen = this.physicalFen;
      }
    }

    if (this.handPresent) {
      return {
        timestamp: ctx.timestamp,
        isHandPresent: true,
        motionScore: this.motionScore,
        probs: null,
        diffScores: null,
        detectedCorners: this.corners,
        confidence: 0,
        latencyMs: performance.now() - start,
        engineId: this.id,
      };
    }

    const includeProbs = this.outputMode === 'hybrid' || this.outputMode === 'probabilistic';
    const includeDiff = this.outputMode === 'hybrid' || this.outputMode === 'diff';

    const probs = includeProbs ? boardClassesToProbs(this.physicalClasses, this.noiseLevel) : null;
    const diffScores = includeDiff
      ? computeSyntheticDiffScores(this.referenceClasses, this.physicalClasses, this.noiseLevel)
      : null;

    return {
      timestamp: ctx.timestamp,
      isHandPresent: false,
      motionScore: this.motionScore,
      probs,
      diffScores,
      detectedCorners: this.corners,
      confidence: Math.max(0.5, 1 - this.noiseLevel),
      latencyMs: performance.now() - start,
      engineId: this.id,
    };
  }
}
