/**
 * Shared TypeScript contracts for OTB Chess Cam.
 *
 * Canonical Board Indexing Convention (used across all CV engines, tracker, and UI):
 * - 64 squares ordered in FEN / row-major order:
 *   0 = a8, 1 = b8, ..., 7 = h8,
 *   8 = a7, ..., 15 = h7,
 *   ...
 *   56 = a1, ..., 63 = h1.
 *   Formula: index = (8 - rank) * 8 + fileIndex, where fileIndex = file.charCodeAt(0) - 97 (a=0..h=7).
 *
 * Canonical 13-Class Piece Ordering (for SquareProbabilities):
 *   0: Empty
 *   1: wP, 2: wN, 3: wB, 4: wR, 5: wQ, 6: wK
 *   7: bP, 8: bN, 9: bB, 10: bR, 11: bQ, 12: bK
 */

export type PlayerColor = 'w' | 'b';

export type BoardOrientation = 'white' | 'black';

export type PieceType = 'p' | 'n' | 'b' | 'r' | 'q' | 'k';

export type PromotionPiece = 'q' | 'r' | 'b' | 'n';

/** Algebraic square name, e.g. 'e4', 'a8', 'h1'. */
export type SquareName = string;

/** Canonical square index 0..63 where 0 = a8 and 63 = h1. */
export type SquareIndex = number;

/**
 * Canonical 13 piece classes matching SquareProbabilities inner axis.
 */
export const PIECE_CLASSES = [
  'Empty',
  'wP',
  'wN',
  'wB',
  'wR',
  'wQ',
  'wK',
  'bP',
  'bN',
  'bB',
  'bR',
  'bQ',
  'bK',
] as const;

export type PieceClassLabel = (typeof PIECE_CLASSES)[number];

export const PieceClassIndex = {
  Empty: 0,
  wP: 1,
  wN: 2,
  wB: 3,
  wR: 4,
  wQ: 5,
  wK: 6,
  bP: 7,
  bN: 8,
  bB: 9,
  bR: 10,
  bQ: 11,
  bK: 12,
} as const;

export type PieceClassId = (typeof PieceClassIndex)[keyof typeof PieceClassIndex];

/**
 * 13-element calibrated probability vector for a single square, summing to ~1.0.
 * Indexed by PieceClassIndex (0 = Empty, 1..6 = White P..K, 7..12 = Black P..K).
 */
export type SquarePieceProbabilities = number[];

/**
 * 64x13 calibrated probability matrix ordered a8 (index 0) through h1 (index 63).
 */
export type SquareProbabilities = SquarePieceProbabilities[];

/**
 * 64-element normalized visual change / diff map in [0, 1] ordered a8 (0) .. h1 (63).
 * Used by classical perspective-warp + reference-diff vision engines.
 */
export type SquareChangeMap = number[];

/**
 * Normalized image coordinate [x, y] in [0, 1] relative to video frame width/height.
 */
export type NormalizedPoint = [number, number];

/**
 * 4 normalized [x, y] corners of the chessboard in canonical clockwise order:
 * [a8, h8, h1, a1] (top-left, top-right, bottom-right, bottom-left when White is at bottom;
 * when playing Black at bottom, engines or callers map player-oriented corners consistently
 * to canonical [a8, h8, h1, a1] before producing SquareProbabilities / SquareChangeMap).
 */
export type BoardCorners = [
  NormalizedPoint,
  NormalizedPoint,
  NormalizedPoint,
  NormalizedPoint,
];

/**
 * Frame-level context passed into a BoardVisionEngine during processFrame().
 */
export interface VisionFrameContext {
  /** Frame capture timestamp in milliseconds (Date.now() or monotonic clock). */
  timestamp: number;
  /** Current authoritative board FEN (S_curr). */
  fen: string;
  /** Expected FEN during AWAITING_OPPONENT_EXECUTION (S_expected), if applicable. */
  expectedFen?: string | null;
  /** Local player's color ('w' or 'b'). */
  playerColor: PlayerColor;
  /** Current calibrated board corners, if known. */
  corners?: BoardCorners | null;
  /**
   * When true, diff-based engines should snapshot this clean frame as the new
   * reference baseline for S_curr (e.g. after a move is committed or opponent move verified).
   */
  captureReference?: boolean;
}

/**
 * Standardized observation emitted by any BoardVisionEngine on each processed camera frame.
 * Engines provide `probs` (64x13), `diffScores` (64), or both (hybrid).
 */
export interface BoardObservation {
  /** Timestamp in milliseconds when this frame was captured. */
  timestamp: number;
  /** True when a hand, arm, or strong foreground motion occludes the board. */
  isHandPresent: boolean;
  /** Normalized inter-frame motion energy in [0, 1]. */
  motionScore: number;
  /** Optional 64x13 calibrated piece class probabilities (a8..h1). */
  probs?: SquareProbabilities | null;
  /** Optional 64-element normalized change/diff scores relative to reference frame (a8..h1). */
  diffScores?: SquareChangeMap | null;
  /** Optional auto-detected board corners [a8, h8, h1, a1] in normalized [0..1] frame coordinates. */
  detectedCorners?: BoardCorners | null;
  /**
   * Optional 3D piece-projection bleed direction [dFile, dRow] in board-grid coordinates
   * inferred from corner foreshortening (e.g. [-1, 0] when viewing from the h-file toward the a-file).
   */
  perspectiveBleedDir?: [number, number] | null;
  /** Overall observation confidence in [0, 1]. */
  confidence: number;
  /** Inference / processing latency in milliseconds. */
  latencyMs: number;
  /** Identifier of the BoardVisionEngine that produced this observation. */
  engineId: string;
  /** True when `probs` were reused from cache rather than freshly inferred on this frame. */
  isCached?: boolean;
  /** Optional raw median square shift before background noise-floor subtraction (for bump/drift detection). */
  rawGlobalDrift?: number;
}

export type VisionEngineMode = 'probabilistic' | 'diff' | 'hybrid';

/**
 * Pluggable Computer Vision engine interface.
 * Implementations: ClassicalDiffEngine, NeuralWasmEngine, HybridVisionEngine.
 */
export interface BoardVisionEngine {
  readonly id: string;
  readonly name: string;
  readonly description: string;
  readonly mode?: VisionEngineMode;

  init(): Promise<void>;
  dispose(): Promise<void> | void;
  processFrame(imageData: ImageData, ctx: VisionFrameContext): Promise<BoardObservation>;
  setCorners?(corners: BoardCorners): void;
  setReferenceFrame?(imageData: ImageData, fen?: string): void;
  isReady?(): boolean;
}

/* ============================================================================
 * Platform Adapter Contracts (Lichess Board API, Local Maia-3, Local Stockfish)
 * ========================================================================== */

export interface TimeControlConfig {
  /** Initial clock time in seconds (e.g. 900 for 15 minutes). */
  initialSeconds: number;
  /** Increment per move in seconds (e.g. 10 for +10s). */
  incrementSeconds: number;
  /** Whether the game is rated (Lichess seeks default to casual unless opted in). */
  rated?: boolean;
}

export interface StartGameConfig {
  /** Game creation mode. */
  mode: 'seek' | 'ai' | 'challenge' | 'local';
  /** Preferred player color. */
  color?: 'white' | 'black' | 'random';
  /** Clock configuration (optional for correspondence / untimed local play). */
  timeControl?: TimeControlConfig;
  /** Target opponent username when mode === 'challenge'. */
  opponentUsername?: string;
  /** Lichess Stockfish AI level (1..8) when mode === 'ai'. */
  aiLevel?: number;
  /** Target human-like Elo rating (e.g. 600..2600) for Maia-3 local engine. */
  elo?: number;
  /** Optional custom starting FEN (defaults to standard starting position). */
  initialFen?: string;
}

export interface GameClock {
  /** White remaining time in milliseconds. */
  wtimeMs: number;
  /** Black remaining time in milliseconds. */
  btimeMs: number;
  /** White increment in milliseconds. */
  wincMs?: number;
  /** Black increment in milliseconds. */
  bincMs?: number;
}

export type GameStatus =
  | 'created'
  | 'started'
  | 'aborted'
  | 'mate'
  | 'resign'
  | 'stalemate'
  | 'timeout'
  | 'draw'
  | 'outoftime'
  | 'cheat'
  | 'noStart'
  | 'unknownFinish'
  | 'variantEnd';

export type PlatformEvent =
  | {
      type: 'connected';
      username?: string;
    }
  | {
      type: 'disconnected';
      reason?: string;
    }
  | {
      type: 'gameStart';
      gameId: string;
      playerColor: PlayerColor;
      initialFen: string;
      opponentName: string;
      opponentRating?: number;
      clock?: GameClock;
      /** UCI move list already played in the game (empty for fresh games). */
      moves: string[];
    }
  | {
      type: 'gameState';
      gameId: string;
      /** Full authoritative space-split UCI move history from initialFen. */
      moves: string[];
      /** Optional authoritative FEN (if omitted, derived from initialFen + moves). */
      fen?: string;
      clock?: GameClock;
      status: GameStatus;
      winner?: PlayerColor;
      drawOfferBy?: PlayerColor | null;
      takebackOfferBy?: PlayerColor | null;
    }
  | {
      type: 'moveRejected';
      gameId: string;
      uci: string;
      reason: string;
    }
  | {
      type: 'gameOver';
      gameId: string;
      status: GameStatus;
      winner?: PlayerColor;
      reason?: string;
    }
  | {
      type: 'opponentGone';
      gameId: string;
      gone: boolean;
      claimWinInSeconds?: number;
    }
  | {
      type: 'error';
      message: string;
      code?: string;
    };

export type PlatformEventCallback = (event: PlatformEvent) => void;

export interface PlatformConnectOptions {
  /** OAuth / Personal Access Token for online adapters (e.g. Lichess). */
  token?: string;
}

/**
 * Pluggable online or local chess opponent adapter.
 * Implementations: LichessBoardAdapter, Maia3LocalAdapter.
 */
export interface PlatformAdapter {
  readonly id: string;
  readonly name: string;

  connect(options?: PlatformConnectOptions): Promise<void>;
  disconnect(): Promise<void>;
  startGame(config: StartGameConfig): Promise<{ gameId: string }>;
  submitMove(uci: string): Promise<void>;
  resign(): Promise<void>;
  abort(): Promise<void>;
  /** Offer (or accept) a draw. A local bot answers at once: resolves to whether it accepted. */
  offerDraw(): Promise<boolean | void>;
  /** Subscribe to platform events. Returns an unsubscribe function. */
  onEvent(cb: PlatformEventCallback): () => void;
}

/* ============================================================================
 * Sync State Machine & Audio Cue Contracts
 * ========================================================================== */

export type SyncPhase =
  | 'IDLE'
  | 'CALIBRATING'
  | 'YOUR_TURN'
  | 'PENDING_SEND'
  | 'WAITING_OPPONENT_ONLINE'
  | 'AWAITING_OPPONENT_EXECUTION'
  | 'MISMATCH_RECOVERY'
  | 'TIME_SCRAMBLE'
  | 'GAME_OVER';

export type AudioCueType =
  | 'ANNOUNCE_OPPONENT_MOVE'
  | 'REPEAT_OPPONENT_MOVE'
  | 'CONFIRM_OPPONENT_PLACED'
  | 'MISMATCH_WARNING'
  | 'PENDING_SEND_READOUT'
  | 'SEND_CANCELED'
  | 'MOVE_SENT'
  | 'GAME_EVENT';

export type AudioCuePriority = 'low' | 'normal' | 'high' | 'urgent';

export interface AudioCue {
  type: AudioCueType;
  /** Natural spoken phrasing suitable for Web Speech TTS / HUD banner. */
  text: string;
  priority: AudioCuePriority;
  timestamp: number;
  /** Associated UCI move, when applicable. */
  uci?: string;
  /** Associated SAN move, when applicable. */
  san?: string;
  /** Optional structured metadata (e.g. mismatch squares, game status). */
  details?: Record<string, unknown>;
}

/**
 * Optional consumer interface for the Audio UX module.
 */
export interface AudioCueHandler {
  playCue(cue: AudioCue): void;
  stopAll?(): void;
}

/* ============================================================================
 * Legal Move Tracker & Verification Diagnostics
 * ========================================================================== */

export interface MoveDetail {
  uci: string;
  san: string;
  from: SquareName;
  to: SquareName;
  piece: PieceType;
  color: PlayerColor;
  captured?: PieceType;
  promotion?: PromotionPiece;
  flags: string;
  fenBefore: string;
  fenAfter: string;
  /** Canonical indices (0..63, a8..h1) expected to change visually during this move. */
  changedSquares: SquareIndex[];
  /** Concise readout for PENDING_SEND_READOUT (e.g. "Knight f3"). */
  spokenShort: string;
  /** Full origin + destination readout for ANNOUNCE_OPPONENT_MOVE (e.g. "Knight from g8 to f6"). */
  spokenFull: string;
}

export interface ScoredMoveCandidate {
  move: MoveDetail;
  /** Primary ranking score (delta log-likelihood in probabilistic mode, diff match score in diff mode). */
  score: number;
  /** Normalized confidence in [0, 1]. */
  confidence: number;
  /** Which observation modality produced this score. */
  mode: 'probabilistic' | 'diff';
}

export interface PartialCastleInfo {
  move: MoveDetail;
  /** Which piece has already been moved on the board. */
  movedPart: 'king' | 'rook';
  /** Human-readable instruction to complete castling. */
  hint: string;
  /** Squares still waiting to be moved. */
  remainingSquares: SquareName[];
}

export interface SquareDiscrepancy {
  square: SquareName;
  index: SquareIndex;
  expected: PieceClassLabel;
  observed?: PieceClassLabel;
  observedProb?: number;
  diffScore?: number;
}

export interface MismatchDiagnostics {
  /** Concise human-readable summary for TTS & HUD alert. */
  hint: string;
  /** Squares expected to change or hold a specific piece that do not match. */
  wrongSquares: SquareName[];
  /** Detailed per-square breakdown (probabilistic and/or diff). */
  discrepancies: SquareDiscrepancy[];
  /** True if the board appears to be stuck halfway through a castling move. */
  isPartialCastle: boolean;
}

export type FrameClassificationKind =
  | 'HAND_OCCLUDED'
  | 'NO_DATA'
  | 'STAY'
  | 'MOVE_CANDIDATE'
  | 'PARTIAL_CASTLE'
  | 'AMBIGUOUS'
  | 'MISMATCH';

export interface FrameEvaluation {
  kind: FrameClassificationKind;
  mode: 'probabilistic' | 'diff' | 'none';
  bestCandidate?: ScoredMoveCandidate;
  secondBestCandidate?: ScoredMoveCandidate;
  partialCastle?: PartialCastleInfo;
  mismatch?: MismatchDiagnostics;
  /** Margin between top hypothesis and runner-up (or STAY). */
  margin: number;
  /** True once the same move candidate has held steady for >= stabilityMs. */
  isStable: boolean;
  /** Milliseconds the current hypothesis has been held steadily without hand/motion. */
  stableDurationMs: number;
}

export type OpponentVerificationKind =
  | 'HAND_OCCLUDED'
  | 'NO_DATA'
  | 'MATCH_PREV'
  | 'MATCH_EXPECTED'
  | 'MATCH_EXPECTED_AND_PLAYER_MOVE'
  | 'PARTIAL_CASTLE'
  | 'MISMATCH';

export interface OpponentVerificationEvaluation {
  kind: OpponentVerificationKind;
  mode: 'probabilistic' | 'diff' | 'none';
  confidence: number;
  partialCastle?: PartialCastleInfo;
  mismatch?: MismatchDiagnostics;
  /** Player reply candidate when user executed both opponent's move and their own reply back-to-back. */
  playerReplyCandidate?: ScoredMoveCandidate;
  /** Milliseconds this verification outcome has remained steady without hand/motion. */
  stableDurationMs: number;
}

export interface LegalMoveTrackerConfig {
  /** Steady frame duration (ms) required to confirm a detected outgoing move. Default: 900. */
  stabilityMs: number;
  /** Motion score above which a frame is treated as unstable/hand-moving. Default: 0.25. */
  motionThreshold: number;
  /** Probabilistic mode: minimum log-likelihood gain LL(S_next) - LL(S_curr) to prefer a move over STAY. Default: 2.0. */
  probMinDeltaLL: number;
  /** Probabilistic mode: minimum margin between best and second-best legal move LL. Default: 1.0. */
  probMinMoveMargin: number;
  /** Probabilistic mode: minimum mean probability on changed squares for a valid match. Default: 0.55. */
  probMinChangedSquareProb: number;
  /** Probabilistic mode: max allowed unexpected high-confidence discrepancies on unchanged squares. Default: 0.75. */
  probUnchangedMismatchThreshold: number;
  /** Probabilistic mode: minimum log-likelihood advantage for non-Queen promotion over Queen. Default: 0.8. */
  promotionNonQueenMargin: number;
  /** Diff mode: minimum square diff score to consider a square "changed". Default: 0.35. */
  diffSquareThreshold: number;
  /** Diff mode: noise floor below which non-move square diffs are ignored. Default: 0.15. */
  diffNoiseFloor: number;
  /** Diff mode: minimum combined match score to accept a legal move. Default: 0.35. */
  diffMinMatchScore: number;
  /** Diff mode: minimum margin over second-best legal move. Default: 0.12. */
  diffMinMoveMargin: number;
  /** Diff mode: penalty multiplier applied to changed squares outside the candidate move. Default: 1.35. */
  diffOutSquarePenaltyWeight: number;
}

/* ============================================================================
 * Game Sync State Machine Contracts
 * ========================================================================== */

export interface GameSyncConfig {
  /** Steady duration (ms) before entering PENDING_SEND for an outgoing move. Default: 1000. */
  outgoingStabilityMs: number;
  /** Physical undo grace window (ms) in PENDING_SEND before submitting UCI. Default: 1500. */
  undoWindowMs: number;
  /** Pause the PENDING_SEND countdown if the user puts their hand back in frame. Default: true. */
  pauseUndoTimerOnHand: boolean;
  /** Repeat interval (ms) for REPEAT_OPPONENT_MOVE callouts while awaiting placement. Default: 12000. */
  repeatOpponentMoveMs: number;
  /** Steady duration (ms) to confirm opponent move placement (S_expected). Default: 350. */
  opponentVerifyStabilityMs: number;
  /** Settled duration (ms) in a wrong board state before emitting MISMATCH_WARNING. Default: 1500. */
  mismatchSettleMs: number;
  /** Repeat interval (ms) for mismatch warnings if board remains wrong. Default: 8000. */
  mismatchRepeatMs: number;
  /**
   * Max sustained duration (ms) that PENDING_SEND may stay paused on an invalid/ambiguous
   * board before auto-canceling back to YOUR_TURN so local CV or AI vision can recover.
   * Set to 0 to disable auto-cancel. Default: 2000.
   */
  pendingInvalidCancelMs?: number;
  /** Optional tracker tuning overrides. */
  tracker?: Partial<LegalMoveTrackerConfig>;
}

export interface PendingOutgoingMove {
  move: MoveDetail;
  enteredAtMs: number;
  /** Remaining undo window in milliseconds (updated on each observation/tick). */
  remainingUndoMs: number;
  /** True when countdown is paused due to hand returning to frame. */
  pausedByHand: boolean;
  /** True when countdown is paused because the board is temporarily ambiguous/invalid. */
  pausedByInvalidBoard?: boolean;
  /** True when countdown is paused because camera frames stopped arriving. */
  pausedByStaleCamera?: boolean;
  /** Origin of the detection: local CV tracker or VLM disambiguation. */
  source?: 'local' | 'vlm';
}

/** Why a pending outgoing move was cancelled (logged as `send_canceled`). */
export type SendCancelReason =
  /** The camera check said the board went back to the position before the move. */
  | 'board_went_back'
  /** The camera check saw a different legal move during the undo window. */
  | 'different_move'
  /** The board stayed unreadable or illegal for too long. */
  | 'board_unclear'
  /** The picture changed after the cloud confirmed the move. */
  | 'board_moved_after_cloud'
  | 'user_tapped'
  | 'camera_stopped';

export interface PendingOpponentMove {
  move: MoveDetail;
  receivedAtMs: number;
  lastAnnouncedAtMs: number;
  announceCount: number;
  /** Next scheduled repeat announcement timestamp (accounts for exponential backoff). */
  nextRepeatAtMs?: number;
}

export interface GameSyncSnapshot {
  phase: SyncPhase;
  gameId: string | null;
  playerColor: PlayerColor;
  opponentName: string | null;
  opponentRating?: number;
  /** Current authoritative physical-synced FEN. */
  currentFen: string;
  /** Initial FEN of the game. */
  initialFen: string;
  /** Space-separated / array UCI history of verified moves. */
  moveHistory: MoveDetail[];
  clock: GameClock | null;
  status: GameStatus | null;
  winner?: PlayerColor;
  /** Active outgoing move during PENDING_SEND. */
  pendingOutgoing: PendingOutgoingMove | null;
  /** Active opponent move awaiting physical execution during AWAITING_OPPONENT_EXECUTION / MISMATCH_RECOVERY. */
  pendingOpponent: PendingOpponentMove | null;
  /** Latest mismatch diagnostics during MISMATCH_RECOVERY (or early warning). */
  mismatch: MismatchDiagnostics | null;
  /** True when CV engines should refresh their diff reference frame for currentFen. */
  needsReferenceRefresh: boolean;
  /** Progress [0..1] of current move stability detection in YOUR_TURN. */
  stabilityProgress: number;
  /** Currently tracked candidate move (before stability completes). */
  candidateMove: MoveDetail | null;
  /** Latest observation metadata for HUD telemetry. */
  lastObservation: Pick<
    BoardObservation,
    'timestamp' | 'isHandPresent' | 'motionScore' | 'confidence' | 'latencyMs' | 'engineId'
  > | null;
  /** True if TIME_SCRAMBLE manual override mode is currently active. */
  isTimeScramble: boolean;
  /** Wall-clock time the platform last reported `clock` (anchor for local countdown display). */
  clockUpdatedAtMs?: number | null;
  /**
   * A move that is still standing on the board but was deliberately NOT sent: the player
   * canceled it, or the platform refused it. It will not be auto-sent again.
   */
  heldMove?: { move: MoveDetail; reason: 'canceled' | 'rejected' } | null;
  /**
   * True after a takeback / history rewrite while the physical board still shows the old
   * position. Move detection is paused until the board matches `currentFen` again.
   */
  awaitingBoardRestore?: boolean;
}

export type GameSyncOutputAction =
  | { type: 'SUBMIT_MOVE'; uci: string; move: MoveDetail }
  | { type: 'AUDIO_CUE'; cue: AudioCue }
  | { type: 'REQUEST_REFERENCE_FRAME'; fen: string }
  | { type: 'PHASE_CHANGED'; from: SyncPhase; to: SyncPhase };

export interface GameSyncListeners {
  onSubmitMove?: (uci: string, move: MoveDetail) => void;
  onAudioCue?: (cue: AudioCue) => void;
  onRequestReferenceFrame?: (fen: string) => void;
  onStateChange?: (snapshot: GameSyncSnapshot) => void;
}
