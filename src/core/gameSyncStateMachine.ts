import { Chess } from 'chess.js';
import {
  type AudioCue,
  type BoardObservation,
  type GameClock,
  type GameStatus,
  type GameSyncConfig,
  type GameSyncListeners,
  type GameSyncOutputAction,
  type GameSyncSnapshot,
  type MismatchDiagnostics,
  type MoveDetail,
  type PendingOpponentMove,
  type PendingOutgoingMove,
  type PlatformEvent,
  type PlayerColor,
  type SendCancelReason,
  type SyncPhase,
} from '../types/index.ts';
import {
  LegalMoveTracker,
  STARTING_FEN,
  fenToBoardClasses,
  getCastlingSquares,
  resolveUciMove,
  squareToIndex,
} from './legalMoveTracker.ts';

export const DEFAULT_SYNC_CONFIG: GameSyncConfig = {
  outgoingStabilityMs: 1000,
  undoWindowMs: 1500,
  pauseUndoTimerOnHand: true,
  repeatOpponentMoveMs: 12000,
  opponentVerifyStabilityMs: 350,
  mismatchSettleMs: 1500,
  mismatchRepeatMs: 8000,
  pendingInvalidCancelMs: 2000,
};

/** How long the board must look back at the pre-move position before a pending send is canceled. */
const PENDING_STAY_CANCEL_MS = 250;
/** Never advance the undo countdown on camera observations older than this. */
const MAX_STALE_OBSERVATION_MS = 900;
/** How long the board must match the rewound position before play resumes after a takeback. */
const BOARD_RESTORE_STABLE_MS = 600;

export interface StartGameParams {
  gameId: string;
  playerColor: PlayerColor;
  initialFen?: string;
  opponentName?: string;
  opponentRating?: number;
  clock?: GameClock;
  moves?: string[];
  nowMs?: number;
}

export interface ManualMoveResult {
  ok: boolean;
  move?: MoveDetail;
  error?: string;
}

const TERMINAL_STATUSES = new Set<GameStatus>([
  'aborted',
  'mate',
  'resign',
  'stalemate',
  'timeout',
  'draw',
  'outoftime',
  'cheat',
  'noStart',
  'unknownFinish',
  'variantEnd',
]);

/**
 * Detect when a hybrid observation only failed to confirm a VLM-verified move (producing `STAY`,
 * `MATCH_PREV`, or downgraded `MATCH_EXPECTED`) because the BEFORE diff reference is flat/poisoned,
 * while on-device neural probabilities still clearly see `move` standing on the board (including
 * castling rook squares) rather than a wrong piece or physical undo.
 */
function isFlatDiffPoisonedVlmMove(
  observation: BoardObservation,
  baseFen: string,
  move: MoveDetail,
  requireFlatDiff = true
): boolean {
  const { probs, diffScores } = observation;
  if (!probs || probs.length !== 64 || !diffScores || diffScores.length !== 64) {
    return false;
  }
  if (requireFlatDiff) {
    let maxDiff = 0;
    for (let i = 0; i < 64; i++) {
      const v = diffScores[i] ?? 0;
      if (v > maxDiff) maxDiff = v;
    }
    if (maxDiff >= 0.25) return false;
  }

  const baseClasses = fenToBoardClasses(baseFen);
  const afterClasses = fenToBoardClasses(move.fenAfter);
  const fromIdx = squareToIndex(move.from);
  const toIdx = squareToIndex(move.to);
  const pFromOrig = probs[fromIdx]?.[baseClasses[fromIdx]] ?? 0;
  const pToAfter = probs[toIdx]?.[afterClasses[toIdx]] ?? 0;
  if (pFromOrig >= 0.35 || pToAfter < 0.45) {
    return false;
  }

  const castle = getCastlingSquares({ color: move.color, flags: move.flags });
  if (castle) {
    const rookFromIdx = squareToIndex(castle[2]);
    const rookToIdx = squareToIndex(castle[3]);
    const pRookFromOrig = probs[rookFromIdx]?.[baseClasses[rookFromIdx]] ?? 0;
    const pRookToAfter = probs[rookToIdx]?.[afterClasses[rookToIdx]] ?? 0;
    if (pRookFromOrig >= 0.35 || pRookToAfter < 0.45) {
      return false;
    }
  }
  return true;
}

/**
 * Check if on-device neural probabilities cleanly match every square of `targetFen`
 * (used to recover a canceled combo `YOUR_TURN` back to `S_1` even if `BEFORE` was poisoned).
 */
function neuralCleanlyMatchesFen(observation: BoardObservation, targetFen: string): boolean {
  const { probs } = observation;
  if (!probs || probs.length !== 64) return false;
  const expected = fenToBoardClasses(targetFen);
  for (let i = 0; i < 64; i++) {
    const pExp = probs[i]?.[expected[i]] ?? 0;
    if (pExp < 0.55) return false;
  }
  return true;
}

function describeGameOver(status: GameStatus, winner?: PlayerColor): string {
  const winnerLabel = winner === 'w' ? 'White' : winner === 'b' ? 'Black' : null;
  switch (status) {
    case 'mate':
      return winnerLabel ? `Checkmate. ${winnerLabel} wins.` : 'Checkmate.';
    case 'resign':
      return winnerLabel ? `Resignation. ${winnerLabel} wins.` : 'Game ended by resignation.';
    case 'timeout':
    case 'outoftime':
      return winnerLabel ? `Time out. ${winnerLabel} wins.` : 'Game ended on time.';
    case 'stalemate':
      return 'Stalemate. Game drawn.';
    case 'draw':
      return 'Game drawn.';
    case 'aborted':
      return 'Game aborted.';
    default:
      return winnerLabel ? `Game over. ${winnerLabel} wins.` : 'Game over.';
  }
}

/**
 * Deterministic Over-The-Board (OTB) Chess Sync & Verification State Machine.
 *
 * Orchestrates:
 * - Hands-free outgoing move detection (~1s steady frame) -> PENDING_SEND readout -> 1.5s physical undo window -> UCI commit
 * - Incoming opponent move callout -> periodic repeat (default 6s) -> strict outgoing lock until S_expected verified -> confirmation chime
 * - Mismatch detection (>=1.5s settled non-prev/non-expected board) -> targeted square / castling hint -> stays locked until fixed or manually overridden
 * - TIME_SCRAMBLE manual 2D board escape hatch bypassing CV locks cleanly
 */
export class GameSyncStateMachine {
  private config: GameSyncConfig;
  private tracker: LegalMoveTracker;
  private listeners: GameSyncListeners;

  private phase: SyncPhase = 'IDLE';
  private gameId: string | null = null;
  private playerColor: PlayerColor = 'w';
  private opponentName: string | null = null;
  private opponentRating?: number;
  private initialFen: string = STARTING_FEN;
  private currentFen: string = STARTING_FEN;
  private moveHistory: MoveDetail[] = [];
  private clock: GameClock | null = null;
  private status: GameStatus | null = null;
  private winner?: PlayerColor;

  private pendingOutgoing: PendingOutgoingMove | null = null;
  private undoAccumulatedMs = 0;
  private lastUndoTickMs = 0;
  private lastPendingObservationAtMs = 0;
  private undoPausedByInvalidBoard = false;
  private undoInvalidBoardSinceMs: number | null = null;
  private lastCommittedBeforeFen: string | null = null;
  private lastCommittedUci: string | null = null;
  private comboBaseFen: string | null = null;
  private comboOpponentMove: MoveDetail | null = null;
  private canceledComboReplyUci: string | null = null;
  /**
   * UCI of a normal (non-combo) PENDING_SEND the player canceled with the Cancel button.
   * While the board still shows that move, YOUR_TURN must not re-detect it and auto-send it
   * again ~2.5s later. Cleared once the board returns to the reference (STAY), a different
   * move stabilizes into PENDING_SEND, or the game state advances.
   */
  private canceledPendingUci: string | null = null;
  /** Why `canceledPendingUci` is being held back (drives the HUD wording). */
  private heldMoveReason: 'canceled' | 'rejected' = 'canceled';
  /** First observation of the current "piece went back" streak during PENDING_SEND. */
  private pendingStaySinceMs: number | null = null;
  private awaitingBoardRestore = false;
  private boardRestoredSinceMs: number | null = null;
  private clockUpdatedAtMs: number | null = null;

  private pendingOpponent: PendingOpponentMove | null = null;
  private mismatch: MismatchDiagnostics | null = null;
  private mismatchSettledSinceMs: number | null = null;
  private lastMismatchWarnAtMs: number | null = null;
  private mismatchWarnCount = 0;

  private needsReferenceRefresh = false;
  private stabilityProgress = 0;
  private candidateMove: MoveDetail | null = null;
  private candidateGraceMisses = 0;
  private candidateLastSeenAtMs: number | null = null;
  private lastObservation: GameSyncSnapshot['lastObservation'] = null;

  constructor(config?: Partial<GameSyncConfig>, listeners?: GameSyncListeners) {
    this.config = { ...DEFAULT_SYNC_CONFIG, ...config };
    this.tracker = new LegalMoveTracker(STARTING_FEN, {
      stabilityMs: this.config.outgoingStabilityMs,
      ...this.config.tracker,
    });
    this.listeners = listeners ?? {};
  }

  public setListeners(listeners: GameSyncListeners): void {
    this.listeners = listeners;
  }

  public getConfig(): GameSyncConfig {
    return { ...this.config };
  }

  public updateConfig(patch: Partial<GameSyncConfig>): void {
    this.config = { ...this.config, ...patch };
    if (patch.outgoingStabilityMs !== undefined || patch.tracker) {
      this.tracker.updateConfig({
        stabilityMs: this.config.outgoingStabilityMs,
        ...patch.tracker,
      });
    }
    if (patch.repeatOpponentMoveMs !== undefined) {
      this.refreshPendingOpponentNextRepeat();
    }
  }

  public getTracker(): LegalMoveTracker {
    return this.tracker;
  }

  /**
   * Push back the next opponent-move repeat callout (e.g. while AI vision is verifying the board).
   */
  public deferOpponentRepeat(nowMs = Date.now()): void {
    if (this.pendingOpponent && nowMs > this.pendingOpponent.lastAnnouncedAtMs) {
      this.pendingOpponent.lastAnnouncedAtMs = nowMs;
      this.refreshPendingOpponentNextRepeat();
    }
  }

  public getSnapshot(): GameSyncSnapshot {
    return {
      phase: this.phase,
      gameId: this.gameId,
      playerColor: this.playerColor,
      opponentName: this.opponentName,
      opponentRating: this.opponentRating,
      currentFen: this.currentFen,
      initialFen: this.initialFen,
      moveHistory: this.moveHistory.slice(),
      clock: this.clock ? { ...this.clock } : null,
      status: this.status,
      winner: this.winner,
      pendingOutgoing: this.pendingOutgoing ? { ...this.pendingOutgoing } : null,
      pendingOpponent: this.pendingOpponent ? { ...this.pendingOpponent } : null,
      mismatch: this.mismatch ? { ...this.mismatch } : null,
      needsReferenceRefresh: this.needsReferenceRefresh,
      stabilityProgress: this.stabilityProgress,
      candidateMove: this.candidateMove,
      lastObservation: this.lastObservation ? { ...this.lastObservation } : null,
      isTimeScramble: this.phase === 'TIME_SCRAMBLE',
      clockUpdatedAtMs: this.clockUpdatedAtMs,
      heldMove: this.getHeldMove(),
      awaitingBoardRestore: this.awaitingBoardRestore,
    };
  }

  private getHeldMove(): GameSyncSnapshot['heldMove'] {
    if (this.phase !== 'YOUR_TURN') return null;
    const uci = this.canceledPendingUci ?? this.canceledComboReplyUci;
    const move = uci ? resolveUciMove(this.currentFen, uci) : null;
    return move ? { move, reason: this.heldMoveReason } : null;
  }

  private clearBoardRestoreHold(): void {
    this.awaitingBoardRestore = false;
    this.boardRestoredSinceMs = null;
  }

  /**
   * The player says the physical board matches the rewound position after a takeback
   * (also called automatically once the camera sees it).
   */
  public confirmBoardRestored(): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];
    if (!this.awaitingBoardRestore) return actions;
    this.clearBoardRestoreHold();
    this.tracker.resetStability();
    this.requestReferenceFrame(actions);
    this.notifyStateChange();
    return actions;
  }

  /**
   * Compare the camera's piece read with the rewound position. The diff reference still shows the
   * old position, so only absolute (neural) evidence counts here; without it the player confirms.
   */
  private observeBoardRestore(
    observation: BoardObservation,
    nowMs: number,
    actions: GameSyncOutputAction[]
  ): void {
    // The player may set the board back and play the opponent's new move in one go
    const alreadyPlayed =
      this.pendingOpponent !== null &&
      !observation.isHandPresent &&
      neuralCleanlyMatchesFen(observation, this.pendingOpponent.move.fenAfter);
    const restored =
      alreadyPlayed ||
      (Boolean(observation.probs) &&
        this.tracker.evaluateFrame({ ...observation, diffScores: undefined }).kind === 'STAY');
    if (!restored) {
      this.boardRestoredSinceMs = null;
      return;
    }
    this.boardRestoredSinceMs ??= nowMs;
    if (nowMs - this.boardRestoredSinceMs >= BOARD_RESTORE_STABLE_MS) {
      if (alreadyPlayed) {
        this.confirmOpponentPlaced(nowMs, actions);
      } else {
        actions.push(...this.confirmBoardRestored());
      }
    }
  }

  /* ==========================================================================
   * Lifecycle & Calibration Controls
   * ======================================================================== */

  public reset(): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];
    const prev = this.phase;
    this.phase = 'IDLE';
    this.gameId = null;
    this.opponentName = null;
    this.opponentRating = undefined;
    this.initialFen = STARTING_FEN;
    this.currentFen = STARTING_FEN;
    this.moveHistory = [];
    this.clock = null;
    this.clockUpdatedAtMs = null;
    this.clearBoardRestoreHold();
    this.status = null;
    this.winner = undefined;
    this.pendingOutgoing = null;
    this.undoAccumulatedMs = 0;
    this.lastPendingObservationAtMs = 0;
    this.undoPausedByInvalidBoard = false;
    this.undoInvalidBoardSinceMs = null;
    this.lastCommittedBeforeFen = null;
    this.lastCommittedUci = null;
    this.comboBaseFen = null;
    this.comboOpponentMove = null;
    this.canceledComboReplyUci = null;
    this.canceledPendingUci = null;
    this.pendingOpponent = null;
    this.mismatch = null;
    this.mismatchSettledSinceMs = null;
    this.lastMismatchWarnAtMs = null;
    this.mismatchWarnCount = 0;
    this.needsReferenceRefresh = false;
    this.stabilityProgress = 0;
    this.candidateMove = null;
    this.candidateGraceMisses = 0;
    this.candidateLastSeenAtMs = null;
    this.lastObservation = null;
    this.tracker.setFen(STARTING_FEN);

    if (prev !== 'IDLE') {
      actions.push({ type: 'PHASE_CHANGED', from: prev, to: 'IDLE' });
    }
    this.notifyStateChange();
    return actions;
  }

  public startCalibration(): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];
    this.transitionTo('CALIBRATING', actions);
    this.notifyStateChange();
    return actions;
  }

  public completeCalibration(): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];
    if (this.phase === 'CALIBRATING') {
      if (this.gameId && this.status === 'started') {
        const turn = new Chess(this.currentFen).turn() as PlayerColor;
        this.transitionTo(
          turn === this.playerColor ? 'YOUR_TURN' : 'WAITING_OPPONENT_ONLINE',
          actions
        );
        this.requestReferenceFrame(actions);
      } else {
        this.transitionTo('IDLE', actions);
      }
      this.notifyStateChange();
    }
    return actions;
  }

  public acknowledgeReferenceFrame(): void {
    if (this.needsReferenceRefresh) {
      this.needsReferenceRefresh = false;
      this.notifyStateChange();
    }
  }

  /**
   * Initialize or resume a game (also called automatically by onPlatformEvent('gameStart')).
   */
  public startGame(params: StartGameParams): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];
    const nowMs = params.nowMs ?? Date.now();
    const initialFen =
      params.initialFen && params.initialFen !== 'startpos'
        ? params.initialFen
        : STARTING_FEN;

    this.gameId = params.gameId;
    this.playerColor = params.playerColor;
    this.opponentName = params.opponentName ?? 'Opponent';
    this.opponentRating = params.opponentRating;
    this.initialFen = initialFen;
    this.clock = params.clock ? { ...params.clock } : null;
    this.clockUpdatedAtMs = params.clock ? nowMs : null;
    this.clearBoardRestoreHold();
    this.status = 'started';
    this.winner = undefined;
    this.pendingOutgoing = null;
    this.undoAccumulatedMs = 0;
    this.undoPausedByInvalidBoard = false;
    this.undoInvalidBoardSinceMs = null;
    this.lastCommittedBeforeFen = null;
    this.lastCommittedUci = null;
    this.comboBaseFen = null;
    this.comboOpponentMove = null;
    this.canceledComboReplyUci = null;
    this.canceledPendingUci = null;
    this.pendingOpponent = null;
    this.mismatch = null;
    this.mismatchSettledSinceMs = null;
    this.lastMismatchWarnAtMs = null;
    this.mismatchWarnCount = 0;
    this.stabilityProgress = 0;
    this.candidateMove = null;

    // Replay any existing moves cleanly
    const history: MoveDetail[] = [];
    let fenCursor = initialFen;
    for (const uci of params.moves ?? []) {
      const detail = resolveUciMove(fenCursor, uci);
      if (!detail) break;
      history.push(detail);
      fenCursor = detail.fenAfter;
    }

    this.moveHistory = history;
    this.currentFen = fenCursor;
    this.tracker.setFen(this.currentFen);

    const chess = new Chess(this.currentFen);
    if (chess.isGameOver()) {
      const inferred = this.inferLocalGameOver(chess);
      this.finishGame(inferred.status, inferred.winner, nowMs, actions);
    } else {
      const turn = chess.turn() as PlayerColor;
      this.transitionTo(
        turn === this.playerColor ? 'YOUR_TURN' : 'WAITING_OPPONENT_ONLINE',
        actions
      );
      this.requestReferenceFrame(actions);
      this.emitAudio(
        {
          type: 'GAME_EVENT',
          text: `Game started against ${this.opponentName}. You are playing ${
            this.playerColor === 'w' ? 'White' : 'Black'
          }.`,
          priority: 'normal',
          timestamp: nowMs,
          details: { gameId: this.gameId, playerColor: this.playerColor },
        },
        actions
      );
    }

    this.notifyStateChange();
    return actions;
  }

  /* ==========================================================================
   * Platform Events & Opponent Move Ingestion
   * ======================================================================== */

  public onPlatformEvent(event: PlatformEvent, nowMs = Date.now()): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];

    switch (event.type) {
      case 'gameStart': {
        return this.startGame({
          gameId: event.gameId,
          playerColor: event.playerColor,
          initialFen: event.initialFen,
          opponentName: event.opponentName,
          opponentRating: event.opponentRating,
          clock: event.clock,
          moves: event.moves,
          nowMs,
        });
      }

      case 'gameState': {
        if (this.phase === 'IDLE' || !this.gameId || event.gameId !== this.gameId) {
          return actions;
        }
        if (event.clock) {
          this.clock = { ...event.clock };
          this.clockUpdatedAtMs = nowMs;
        }
        this.status = event.status;
        if (event.winner) this.winner = event.winner;

        const knownUcis = this.moveHistory.map((m) => m.uci.toLowerCase());
        if (this.pendingOpponent) {
          knownUcis.push(this.pendingOpponent.move.uci.toLowerCase());
        }
        const knownCount = knownUcis.length;

        let prefixMatches = event.moves.length >= knownCount;
        if (prefixMatches) {
          for (let i = 0; i < knownCount; i++) {
            if ((event.moves[i] ?? '').trim().toLowerCase() !== knownUcis[i]) {
              prefixMatches = false;
              break;
            }
          }
        }

        // A state sent just before the server saw our last move (e.g. a draw offer crossing it on
        // the wire) is merely older, not a takeback: keep the optimistic move.
        const isStaleBeforeOptimisticMove =
          !prefixMatches &&
          this.lastCommittedUci !== null &&
          !this.pendingOpponent &&
          !TERMINAL_STATUSES.has(event.status) &&
          event.moves.length === knownCount - 1 &&
          event.moves.every((m, i) => m.trim().toLowerCase() === knownUcis[i]);
        if (isStaleBeforeOptimisticMove) {
          this.notifyStateChange();
          return actions;
        }

        // Takeback or diverged move history: rebuild authoritatively from initialFen + event.moves
        if (!prefixMatches) {
          const wasTakeback = event.moves.length < knownCount;
          const rebuilt: MoveDetail[] = [];
          let fenCursor = this.initialFen;
          for (const uci of event.moves) {
            const detail = resolveUciMove(fenCursor, uci);
            if (!detail) break;
            rebuilt.push(detail);
            fenCursor = detail.fenAfter;
          }
          this.moveHistory = rebuilt;
          this.currentFen = fenCursor;
          this.pendingOpponent = null;
          this.pendingOutgoing = null;
          this.comboBaseFen = null;
          this.comboOpponentMove = null;
          this.canceledComboReplyUci = null;
          this.canceledPendingUci = null;
          this.undoAccumulatedMs = 0;
          this.undoPausedByInvalidBoard = false;
          this.undoInvalidBoardSinceMs = null;
          this.lastCommittedBeforeFen = null;
          this.lastCommittedUci = null;
          this.mismatch = null;
          this.mismatchSettledSinceMs = null;
          this.lastMismatchWarnAtMs = null;
          this.mismatchWarnCount = 0;
          this.candidateMove = null;
          this.stabilityProgress = 0;
          this.tracker.setFen(this.currentFen);

          if (TERMINAL_STATUSES.has(event.status)) {
            if (this.phase !== 'GAME_OVER') {
              this.finishGame(event.status, event.winner, nowMs, actions);
            }
          } else if (this.phase !== 'TIME_SCRAMBLE') {
            const turn = new Chess(this.currentFen).turn() as PlayerColor;
            this.transitionTo(
              turn === this.playerColor ? 'YOUR_TURN' : 'WAITING_OPPONENT_ONLINE',
              actions
            );
            // The physical board still shows the retracted moves. Do not anchor a reference or
            // detect moves until it matches again, or the retracted move would be re-sent.
            this.awaitingBoardRestore = true;
            this.boardRestoredSinceMs = null;
            this.needsReferenceRefresh = false;
            this.emitAudio(
              {
                type: 'GAME_EVENT',
                text: wasTakeback
                  ? 'Takeback. Set the board back to match the screen.'
                  : 'The game changed online. Set the board to match the screen.',
                priority: 'high',
                timestamp: nowMs,
              },
              actions
            );
          }

          this.notifyStateChange();
          return actions;
        }

        // Server confirmed our last optimistically committed move
        if (
          this.lastCommittedUci !== null &&
          !this.pendingOpponent &&
          this.moveHistory.length > 0 &&
          (event.moves[this.moveHistory.length - 1] ?? '').trim().toLowerCase() ===
            this.lastCommittedUci.toLowerCase()
        ) {
          this.lastCommittedBeforeFen = null;
          this.lastCommittedUci = null;
        }

        if (event.moves.length > knownCount) {
          // Any previously committed move in the matching prefix is now server-confirmed
          this.lastCommittedBeforeFen = null;
          this.lastCommittedUci = null;

          for (let i = knownCount; i < event.moves.length; i++) {
            // Flush any active pendingOpponent before applying subsequent plies
            this.flushPendingOpponent();

            const uci = event.moves[i];
            const detail = resolveUciMove(this.currentFen, uci);
            if (!detail) break;

            const isFinalPly = i === event.moves.length - 1;
            if (!isFinalPly) {
              // Intermediate ply in a multi-ply catch-up batch: advance logical board directly
              this.currentFen = detail.fenAfter;
              this.moveHistory.push(detail);
              this.canceledComboReplyUci = null;
              this.canceledPendingUci = null;
              this.tracker.setFen(this.currentFen);
              continue;
            }

            if (detail.color !== this.playerColor) {
              // If game ended on this opponent move (e.g. opponent checkmated us), announce and finish
              if (TERMINAL_STATUSES.has(event.status)) {
                this.currentFen = detail.fenAfter;
                this.moveHistory.push(detail);
                this.tracker.setFen(this.currentFen);
                this.emitAudio(
                  {
                    type: 'ANNOUNCE_OPPONENT_MOVE',
                    text: detail.spokenFull,
                    priority: 'high',
                    timestamp: nowMs,
                    uci: detail.uci,
                    san: detail.san,
                  },
                  actions
                );
              } else {
                this.ingestOpponentMoveDetail(detail, nowMs, actions);
              }
            } else {
              // Own move mirrored from another client / reconnect
              this.currentFen = detail.fenAfter;
              this.moveHistory.push(detail);
              this.pendingOutgoing = null;
              this.comboBaseFen = null;
              this.comboOpponentMove = null;
              this.canceledComboReplyUci = null;
              this.canceledPendingUci = null;
              this.undoAccumulatedMs = 0;
              this.undoPausedByInvalidBoard = false;
              this.undoInvalidBoardSinceMs = null;
              this.candidateMove = null;
              this.stabilityProgress = 0;
              this.tracker.setFen(this.currentFen);
              if (
                this.phase === 'YOUR_TURN' ||
                this.phase === 'PENDING_SEND' ||
                this.phase === 'AWAITING_OPPONENT_EXECUTION' ||
                this.phase === 'MISMATCH_RECOVERY'
              ) {
                this.transitionTo('WAITING_OPPONENT_ONLINE', actions);
              }
              this.clearBoardRestoreHold();
              this.requestReferenceFrame(actions);
            }
          }
        }

        if (TERMINAL_STATUSES.has(event.status) && this.phase !== 'GAME_OVER') {
          this.flushPendingOpponent();
          this.finishGame(event.status, event.winner, nowMs, actions);
        }

        this.notifyStateChange();
        return actions;
      }

      case 'moveRejected': {
        if (
          this.phase === 'IDLE' ||
          !this.gameId ||
          (event.gameId && event.gameId !== this.gameId)
        ) {
          return actions;
        }
        const normalizedRejectedUci = event.uci.trim().toLowerCase();
        const matchesLastCommitted =
          this.lastCommittedBeforeFen !== null &&
          !this.pendingOpponent &&
          (this.lastCommittedUci === null ||
            normalizedRejectedUci === this.lastCommittedUci.toLowerCase());
        if (matchesLastCommitted && this.lastCommittedBeforeFen) {
          this.currentFen = this.lastCommittedBeforeFen;
          this.lastCommittedBeforeFen = null;
          this.lastCommittedUci = null;
          if (this.moveHistory.length > 0) {
            this.moveHistory.pop();
          }
          // Roll back out of optimistic GAME_OVER if a mating/drawing move was rejected
          if (this.phase === 'GAME_OVER') {
            this.status = 'started';
            this.winner = undefined;
          }
          this.tracker.setFen(this.currentFen);
          // Do NOT request a fresh reference frame here: the physical board still holds the
          // rejected post-move piece placement, so snapshotting it for the pre-move FEN would
          // poison ClassicalDiffEngine. Clear any pending post-move refresh flag as well.
          this.needsReferenceRefresh = false;
          if (this.phase !== 'TIME_SCRAMBLE') {
            // The refused move is still on the board: hold it instead of re-sending it forever.
            this.canceledPendingUci = normalizedRejectedUci;
            this.heldMoveReason = 'rejected';
            this.transitionTo('YOUR_TURN', actions);
          }
        }
        this.emitAudio(
          {
            type: 'MISMATCH_WARNING',
            text: `Move ${event.uci} rejected: ${event.reason}`,
            priority: 'urgent',
            timestamp: nowMs,
            uci: event.uci,
          },
          actions
        );
        this.notifyStateChange();
        return actions;
      }

      case 'gameOver': {
        if (
          this.phase === 'IDLE' ||
          this.phase === 'GAME_OVER' ||
          !this.gameId ||
          event.gameId !== this.gameId
        ) {
          return actions;
        }
        this.flushPendingOpponent();
        this.finishGame(event.status, event.winner, nowMs, actions);
        this.notifyStateChange();
        return actions;
      }

      default:
        return actions;
    }
  }

  /**
   * Convenience method to inject an opponent's UCI move directly (useful for local engines & tests).
   */
  public receiveOpponentMove(uci: string, nowMs = Date.now()): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];
    if (this.phase === 'IDLE' || this.phase === 'GAME_OVER') return actions;

    const baseFen = this.pendingOpponent ? this.pendingOpponent.move.fenAfter : this.currentFen;
    const detail = resolveUciMove(baseFen, uci);
    if (!detail) {
      throw new Error(`Illegal opponent UCI move "${uci}" for FEN "${baseFen}"`);
    }

    if (this.pendingOpponent) {
      this.flushPendingOpponent();
    }
    this.ingestOpponentMoveDetail(detail, nowMs, actions);
    this.notifyStateChange();
    return actions;
  }

  /* ==========================================================================
   * Camera Observation & Time Tick Processing
   * ======================================================================== */

  public onObservation(observation: BoardObservation): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];
    const nowMs = observation.timestamp;

    this.lastObservation = {
      timestamp: observation.timestamp,
      isHandPresent: observation.isHandPresent,
      motionScore: observation.motionScore,
      confidence: observation.confidence,
      latencyMs: observation.latencyMs,
      engineId: observation.engineId,
    };

    if (
      this.awaitingBoardRestore &&
      (this.phase === 'YOUR_TURN' ||
        this.phase === 'WAITING_OPPONENT_ONLINE' ||
        this.phase === 'AWAITING_OPPONENT_EXECUTION')
    ) {
      this.observeBoardRestore(observation, nowMs, actions);
      this.notifyStateChange();
      return actions;
    }

    switch (this.phase) {
      case 'YOUR_TURN': {
        // After a combo PENDING_SEND was manually canceled or switched to another reply,
        // the diff reference is still S_0 (before opponent move). Wait for physical S_1
        // (MATCH_EXPECTED) before anchoring a fresh reference, or allow a different reply
        // to stabilize for the full outgoingStabilityMs.
        if (this.comboBaseFen && this.comboOpponentMove) {
          const verify = this.tracker.verifyOpponentMove(
            observation,
            this.comboBaseFen,
            this.comboOpponentMove,
            this.currentFen
          );
          if (
            verify.kind === 'MATCH_EXPECTED' ||
            (!observation.isHandPresent &&
              observation.motionScore <= this.tracker.getConfig().motionThreshold &&
              neuralCleanlyMatchesFen(observation, this.currentFen))
          ) {
            this.comboBaseFen = null;
            this.comboOpponentMove = null;
            this.canceledComboReplyUci = null;
            this.canceledPendingUci = null;
            this.candidateMove = null;
            this.stabilityProgress = 0;
            this.tracker.resetStability();
            this.requestReferenceFrame(actions);
          } else if (
            verify.kind === 'MATCH_EXPECTED_AND_PLAYER_MOVE' &&
            verify.playerReplyCandidate &&
            verify.playerReplyCandidate.move.uci !== this.canceledComboReplyUci
          ) {
            this.candidateMove = verify.playerReplyCandidate.move;
            this.stabilityProgress = Math.min(
              1,
              verify.stableDurationMs / Math.max(1, this.config.outgoingStabilityMs)
            );
            if (verify.stableDurationMs >= this.config.outgoingStabilityMs) {
              this.canceledComboReplyUci = null;
              this.canceledPendingUci = null;
              this.enterPendingSend(verify.playerReplyCandidate.move, nowMs, actions, 'local');
            }
          } else {
            this.candidateMove = null;
            this.stabilityProgress = 0;
          }
          break;
        }

        const evaluation = this.tracker.evaluateFrame(observation);

        if (this.canceledPendingUci !== null) {
          if (evaluation.kind === 'STAY') {
            // Board is back to the reference position: the cancel is resolved. After a rejection
            // the reference may already contain the refused move, so a flat diff proves nothing;
            // require the pieces themselves to read as the pre-move position.
            if (
              this.heldMoveReason === 'canceled' ||
              neuralCleanlyMatchesFen(observation, this.currentFen)
            ) {
              this.canceledPendingUci = null;
            }
          } else if (
            evaluation.kind === 'MOVE_CANDIDATE' &&
            evaluation.bestCandidate &&
            evaluation.bestCandidate.move.uci === this.canceledPendingUci
          ) {
            // Same physical board as when the player hit Cancel: do not re-send it.
            this.candidateMove = null;
            this.stabilityProgress = 0;
            break;
          }
          // For a different MOVE_CANDIDATE, do not clear canceledPendingUci on a single noisy
          // frame; let it accumulate stability below and clear inside enterPendingSend() once stable.
        }

        if (evaluation.kind === 'MOVE_CANDIDATE' && evaluation.bestCandidate) {
          this.candidateMove = evaluation.bestCandidate.move;
          this.candidateGraceMisses = 0;
          this.candidateLastSeenAtMs = nowMs;
          this.stabilityProgress = Math.min(
            1,
            evaluation.stableDurationMs / Math.max(1, this.config.outgoingStabilityMs)
          );

          if (evaluation.stableDurationMs >= this.config.outgoingStabilityMs) {
            this.candidateGraceMisses = 0;
            this.candidateLastSeenAtMs = null;
            this.enterPendingSend(evaluation.bestCandidate.move, nowMs, actions);
          }
        } else if (
          evaluation.kind === 'AMBIGUOUS' &&
          this.candidateMove !== null &&
          this.candidateLastSeenAtMs !== null &&
          this.candidateGraceMisses < 2 &&
          nowMs - this.candidateLastSeenAtMs <= 350
        ) {
          // Tolerate 1-2 transient AMBIGUOUS frames (<= 350ms) without flickering the
          // "Holding <move>..." banner off and back on; STAY, HAND_OCCLUDED, and MISMATCH
          // still clear immediately.
          this.candidateGraceMisses += 1;
        } else {
          this.candidateMove = null;
          this.candidateGraceMisses = 0;
          this.candidateLastSeenAtMs = null;
          this.stabilityProgress = 0;
        }
        break;
      }

      case 'PENDING_SEND': {
        if (!this.pendingOutgoing) {
          this.comboBaseFen = null;
          this.comboOpponentMove = null;
          this.canceledComboReplyUci = null;
          this.canceledPendingUci = null;
          this.undoPausedByInvalidBoard = false;
          this.undoInvalidBoardSinceMs = null;
          this.transitionTo('YOUR_TURN', actions);
          break;
        }

        this.pendingOutgoing.pausedByStaleCamera = false;

        const motionThreshold = this.tracker.getConfig().motionThreshold;
        if (observation.isHandPresent || observation.motionScore > motionThreshold) {
          this.pendingStaySinceMs = null;
          if (this.config.pauseUndoTimerOnHand) {
            this.pendingOutgoing.pausedByHand = true;
            this.pendingOutgoing.pausedByInvalidBoard = false;
            this.undoInvalidBoardSinceMs = null;
            this.lastUndoTickMs = nowMs;
          }
          break;
        }

        const isVlmPending = this.pendingOutgoing.source === 'vlm';

        if (this.comboBaseFen && this.comboOpponentMove) {
          // Fast-combo PENDING_SEND: diff reference is still S_0 (before opponent move).
          const verify = this.tracker.verifyOpponentMove(
            observation,
            this.comboBaseFen,
            this.comboOpponentMove,
            this.currentFen
          );

          // When BEFORE was already poisoned (flat diffs) or replyFromDiff was low while neural
          // clearly sees the VLM combo reply on the board, do not let hybrid diff-veto downgrade
          // into a false MATCH_PREV deadlock or false MATCH_EXPECTED cancel.
          const isPoisonedComboVlm =
            isVlmPending &&
            (verify.kind === 'MATCH_PREV'
              ? isFlatDiffPoisonedVlmMove(observation, this.currentFen, this.pendingOutgoing.move, true)
              : verify.kind === 'MATCH_EXPECTED'
                ? isFlatDiffPoisonedVlmMove(
                    observation,
                    this.currentFen,
                    this.pendingOutgoing.move,
                    false
                  )
                : false);

          // Player physically took back their own move (board back to S_1 = after opponent move)
          // Allowed for both local AND VLM pending moves!
          if (verify.kind === 'MATCH_EXPECTED' && !isPoisonedComboVlm) {
            if (!this.isPendingStayConfirmed(nowMs)) break;
            const canceled = this.pendingOutgoing;
            this.pendingOutgoing = null;
            this.comboBaseFen = null;
            this.comboOpponentMove = null;
            this.canceledComboReplyUci = null;
            this.canceledPendingUci = null;
            this.undoAccumulatedMs = 0;
            this.undoPausedByInvalidBoard = false;
            this.undoInvalidBoardSinceMs = null;
            this.candidateMove = null;
            this.stabilityProgress = 0;
            this.tracker.resetStability();
            this.requestReferenceFrame(actions);
            this.transitionTo('YOUR_TURN', actions);
            this.emitSendCanceled(canceled, 'board_went_back', nowMs, actions, { observation });
            break;
          }

          this.pendingStaySinceMs = null;

          // Player changed to a different legal reply during undo window -> return to YOUR_TURN
          // so the new reply must earn full outgoingStabilityMs instead of instant 0ms re-entry.
          if (
            verify.kind === 'MATCH_EXPECTED_AND_PLAYER_MOVE' &&
            verify.playerReplyCandidate &&
            verify.playerReplyCandidate.move.uci !== this.pendingOutgoing.move.uci
          ) {
            const canceled = this.pendingOutgoing;
            this.pendingOutgoing = null;
            this.canceledComboReplyUci = null;
            this.canceledPendingUci = null;
            this.undoAccumulatedMs = 0;
            this.undoPausedByInvalidBoard = false;
            this.undoInvalidBoardSinceMs = null;
            this.candidateMove = verify.playerReplyCandidate.move;
            this.stabilityProgress = 0;
            this.tracker.resetStability();
            this.transitionTo('YOUR_TURN', actions);
            this.emitSendCanceled(canceled, 'different_move', nowMs, actions, {
              observation,
              replacedBy: verify.playerReplyCandidate.move.uci,
            });
            break;
          }

          // Do NOT advance/commit undo countdown on MATCH_PREV, PARTIAL_CASTLE, or local MISMATCH/NO_DATA;
          // auto-cancel back to YOUR_TURN after sustained invalid frames so CV/AI can recover.
          if (
            (verify.kind === 'MATCH_PREV' && !isPoisonedComboVlm) ||
            verify.kind === 'PARTIAL_CASTLE' ||
            (!isVlmPending && (verify.kind === 'MISMATCH' || verify.kind === 'NO_DATA'))
          ) {
            this.handlePendingInvalidBoard(nowMs, actions, observation, verify.kind);
            break;
          }

          this.undoPausedByInvalidBoard = false;
          this.undoInvalidBoardSinceMs = null;
          this.pendingOutgoing.pausedByInvalidBoard = false;
        } else {
          const evaluation = this.tracker.evaluateFrame(observation);

          // Board physically returned to S_curr -> cancel outgoing move (even for VLM pending),
          // EXCEPT when a hybrid observation only returned STAY because its BEFORE diff baseline
          // is flat/poisoned while neural probabilities still clearly see the VLM move on the board!
          const isFlatDiffPoisonedStay =
            isVlmPending &&
            evaluation.kind === 'STAY' &&
            isFlatDiffPoisonedVlmMove(observation, this.currentFen, this.pendingOutgoing.move, true);

          if (evaluation.kind === 'STAY' && !isFlatDiffPoisonedStay) {
            if (!this.isPendingStayConfirmed(nowMs)) break;
            const canceled = this.pendingOutgoing;
            this.pendingOutgoing = null;
            this.canceledPendingUci = null;
            this.undoAccumulatedMs = 0;
            this.undoPausedByInvalidBoard = false;
            this.undoInvalidBoardSinceMs = null;
            this.candidateMove = null;
            this.stabilityProgress = 0;
            this.tracker.resetStability();
            this.transitionTo('YOUR_TURN', actions);
            this.emitSendCanceled(canceled, 'board_went_back', nowMs, actions, { observation });
            break;
          }

          this.pendingStaySinceMs = null;

          // Player changed board to a different legal move during undo window -> cancel old pending send
          if (
            evaluation.kind === 'MOVE_CANDIDATE' &&
            evaluation.bestCandidate &&
            evaluation.bestCandidate.move.uci !== this.pendingOutgoing.move.uci
          ) {
            const canceled = this.pendingOutgoing;
            this.pendingOutgoing = null;
            this.canceledPendingUci = null;
            this.undoAccumulatedMs = 0;
            this.undoPausedByInvalidBoard = false;
            this.undoInvalidBoardSinceMs = null;
            this.candidateMove = evaluation.bestCandidate.move;
            this.stabilityProgress = 0;
            this.tracker.resetStability();
            this.transitionTo('YOUR_TURN', actions);
            this.emitSendCanceled(canceled, 'different_move', nowMs, actions, {
              observation,
              replacedBy: evaluation.bestCandidate.move.uci,
            });
            break;
          }

          // Do NOT advance/commit undo countdown on PARTIAL_CASTLE or local MISMATCH/AMBIGUOUS/NO_DATA;
          // auto-cancel back to YOUR_TURN after sustained invalid frames so CV/AI can recover.
          if (
            evaluation.kind === 'PARTIAL_CASTLE' ||
            (!isVlmPending &&
              (evaluation.kind === 'MISMATCH' ||
                evaluation.kind === 'AMBIGUOUS' ||
                evaluation.kind === 'NO_DATA'))
          ) {
            this.handlePendingInvalidBoard(nowMs, actions, observation, evaluation.kind);
            break;
          }

          this.undoPausedByInvalidBoard = false;
          this.undoInvalidBoardSinceMs = null;
          this.pendingOutgoing.pausedByInvalidBoard = false;
        }

        this.lastPendingObservationAtMs = nowMs;

        // Advance physical undo countdown (do not charge hand-paused time when resuming)
        if (this.pendingOutgoing.pausedByHand) {
          this.pendingOutgoing.pausedByHand = false;
          this.lastUndoTickMs = nowMs;
        } else {
          const delta = Math.max(0, nowMs - this.lastUndoTickMs);
          this.undoAccumulatedMs += delta;
          this.lastUndoTickMs = nowMs;
        }
        this.pendingOutgoing.remainingUndoMs = Math.max(
          0,
          this.config.undoWindowMs - this.undoAccumulatedMs
        );

        if (this.undoAccumulatedMs >= this.config.undoWindowMs) {
          this.commitOutgoingMove(this.pendingOutgoing.move, nowMs, actions);
        }
        break;
      }

      case 'AWAITING_OPPONENT_EXECUTION':
      case 'MISMATCH_RECOVERY': {
        if (!this.pendingOpponent) break;

        const verify = this.tracker.verifyOpponentMove(
          observation,
          this.currentFen,
          this.pendingOpponent.move,
          this.pendingOpponent.move.fenAfter
        );

        if (verify.kind === 'HAND_OCCLUDED') {
          this.mismatchSettledSinceMs = null;
          // Give the user breathing room after removing their hand before repeating again
          const nextRepeatMs = this.getNextOpponentRepeatIntervalMs();
          if (nextRepeatMs > 0) {
            const minGrace = Math.min(4000, nextRepeatMs);
            const floorAnnouncedAt = nowMs - nextRepeatMs + minGrace;
            if (this.pendingOpponent.lastAnnouncedAtMs < floorAnnouncedAt) {
              this.pendingOpponent.lastAnnouncedAtMs = floorAnnouncedAt;
              this.refreshPendingOpponentNextRepeat();
            }
          }
          break;
        }

        if (verify.kind === 'NO_DATA') {
          this.mismatchSettledSinceMs = null;
          break;
        }

        if (verify.kind === 'MATCH_PREV') {
          this.mismatchSettledSinceMs = null;
          this.candidateMove = null;
          this.stabilityProgress = 0;
          if (
            this.phase === 'MISMATCH_RECOVERY' &&
            verify.stableDurationMs >= this.config.opponentVerifyStabilityMs
          ) {
            this.mismatch = null;
            this.lastMismatchWarnAtMs = null;
            this.mismatchWarnCount = 0;
            this.transitionTo('AWAITING_OPPONENT_EXECUTION', actions);
          }
          // Only repeat opponent move when board is truly still untouched (MATCH_PREV)
          if (this.phase === 'AWAITING_OPPONENT_EXECUTION') {
            this.maybeEmitOpponentRepeat(nowMs, actions);
          }
          break;
        }

        if (verify.kind === 'MATCH_EXPECTED') {
          this.mismatchSettledSinceMs = null;
          this.candidateMove = null;
          this.stabilityProgress = 0;
          if (verify.stableDurationMs >= this.config.opponentVerifyStabilityMs) {
            this.confirmOpponentPlaced(nowMs, actions);
          }
          break;
        }

        if (
          verify.kind === 'MATCH_EXPECTED_AND_PLAYER_MOVE' &&
          verify.playerReplyCandidate
        ) {
          this.mismatchSettledSinceMs = null;
          this.candidateMove = verify.playerReplyCandidate.move;
          this.stabilityProgress = Math.min(
            1,
            verify.stableDurationMs / Math.max(1, this.config.outgoingStabilityMs)
          );
          if (verify.stableDurationMs >= this.config.outgoingStabilityMs) {
            this.confirmOpponentAndEnterPendingSend(
              verify.playerReplyCandidate.move,
              nowMs,
              actions
            );
          }
          break;
        }

        // MISMATCH or PARTIAL_CASTLE: board settled in neither S_prev nor S_expected
        this.candidateMove = null;
        this.stabilityProgress = 0;
        if (this.mismatchSettledSinceMs === null) {
          this.mismatchSettledSinceMs = nowMs;
        }
        const settledMs = nowMs - this.mismatchSettledSinceMs;

        if (settledMs >= this.config.mismatchSettleMs) {
          const diagnostics: MismatchDiagnostics = verify.mismatch ?? {
            hint: `Board does not match ${this.pendingOpponent.move.spokenFull}.`,
            wrongSquares: [],
            discrepancies: [],
            isPartialCastle: verify.kind === 'PARTIAL_CASTLE',
          };
          this.mismatch = diagnostics;

          if (this.phase === 'AWAITING_OPPONENT_EXECUTION') {
            this.transitionTo('MISMATCH_RECOVERY', actions);
            this.lastMismatchWarnAtMs = nowMs;
            this.mismatchWarnCount = 1;
            this.emitAudio(
              {
                type: 'MISMATCH_WARNING',
                text: diagnostics.hint,
                priority: 'urgent',
                timestamp: nowMs,
                uci: this.pendingOpponent.move.uci,
                san: this.pendingOpponent.move.san,
                details: {
                  wrongSquares: diagnostics.wrongSquares,
                  isPartialCastle: diagnostics.isPartialCastle,
                  warnCount: this.mismatchWarnCount,
                },
              },
              actions
            );
          } else if (
            this.lastMismatchWarnAtMs !== null &&
            nowMs - this.lastMismatchWarnAtMs >= this.getNextMismatchRepeatIntervalMs()
          ) {
            this.lastMismatchWarnAtMs = nowMs;
            this.mismatchWarnCount += 1;
            this.emitAudio(
              {
                type: 'MISMATCH_WARNING',
                text: diagnostics.hint,
                priority: 'urgent',
                timestamp: nowMs,
                uci: this.pendingOpponent.move.uci,
                san: this.pendingOpponent.move.san,
                details: {
                  wrongSquares: diagnostics.wrongSquares,
                  isPartialCastle: diagnostics.isPartialCastle,
                  warnCount: this.mismatchWarnCount,
                },
              },
              actions
            );
          }
        }
        break;
      }

      case 'IDLE':
      case 'CALIBRATING':
      case 'WAITING_OPPONENT_ONLINE':
      case 'TIME_SCRAMBLE':
      case 'GAME_OVER':
      default:
        break;
    }

    this.notifyStateChange();
    return actions;
  }

  /**
   * Periodic deterministic time tick for countdowns & voice repeats even between camera frames.
   */
  public tick(nowMs: number): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];

    if (this.phase === 'PENDING_SEND' && this.pendingOutgoing) {
      const observationStale =
        nowMs - this.lastPendingObservationAtMs > MAX_STALE_OBSERVATION_MS;
      this.pendingOutgoing.pausedByStaleCamera =
        observationStale && !this.pendingOutgoing.pausedByHand && !this.undoPausedByInvalidBoard;
      if (
        this.pendingOutgoing.pausedByHand ||
        this.undoPausedByInvalidBoard ||
        this.pendingStaySinceMs !== null ||
        observationStale
      ) {
        this.lastUndoTickMs = nowMs;
      } else {
        const delta = Math.max(0, nowMs - this.lastUndoTickMs);
        this.undoAccumulatedMs += delta;
        this.lastUndoTickMs = nowMs;
        this.pendingOutgoing.remainingUndoMs = Math.max(
          0,
          this.config.undoWindowMs - this.undoAccumulatedMs
        );
        if (this.undoAccumulatedMs >= this.config.undoWindowMs) {
          this.commitOutgoingMove(this.pendingOutgoing.move, nowMs, actions);
        }
      }
      this.notifyStateChange();
      return actions;
    }

    if (
      this.phase === 'AWAITING_OPPONENT_EXECUTION' &&
      this.pendingOpponent &&
      this.mismatchSettledSinceMs === null &&
      this.candidateMove === null &&
      !this.lastObservation?.isHandPresent
    ) {
      this.maybeEmitOpponentRepeat(nowMs, actions);
      if (actions.length > 0) this.notifyStateChange();
      return actions;
    }

    return actions;
  }

  /* ==========================================================================
   * Manual Overrides & TIME_SCRAMBLE Escape Hatch
   * ======================================================================== */

  /**
   * Manual override to confirm opponent's move on the board (resyncs out of MISMATCH_RECOVERY or AWAITING_OPPONENT_EXECUTION).
   */
  public confirmOpponentMoveManually(nowMs = Date.now()): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];
    if (
      (this.phase === 'AWAITING_OPPONENT_EXECUTION' || this.phase === 'MISMATCH_RECOVERY') &&
      this.pendingOpponent
    ) {
      this.confirmOpponentPlaced(nowMs, actions);
      this.notifyStateChange();
    }
    return actions;
  }

  /**
   * Confirm pending opponent move AND immediately submit the player's legal reply move
   * (used when fast play executes both moves back-to-back and VLM verifies the combined state).
   */
  public confirmOpponentAndSubmitPlayerMove(
    playerUci: string,
    nowMs = Date.now()
  ): { result: ManualMoveResult; actions: GameSyncOutputAction[] } {
    const actions: GameSyncOutputAction[] = [];
    if (
      (this.phase !== 'AWAITING_OPPONENT_EXECUTION' && this.phase !== 'MISMATCH_RECOVERY') ||
      !this.pendingOpponent
    ) {
      return {
        result: {
          ok: false,
          error: `No pending opponent move to confirm in phase ${this.phase}.`,
        },
        actions,
      };
    }

    const oppMove = this.pendingOpponent.move;
    const replyDetail = resolveUciMove(oppMove.fenAfter, playerUci);
    if (!replyDetail) {
      return {
        result: {
          ok: false,
          error: `Illegal reply "${playerUci}" after opponent move ${oppMove.uci}.`,
        },
        actions,
      };
    }

    this.currentFen = oppMove.fenAfter;
    this.moveHistory.push(oppMove);
    this.pendingOpponent = null;
    this.mismatch = null;
    this.mismatchSettledSinceMs = null;
    this.lastMismatchWarnAtMs = null;
    this.mismatchWarnCount = 0;
    this.comboBaseFen = null;
    this.comboOpponentMove = null;
    this.tracker.setFen(this.currentFen);

    this.emitAudio(
      {
        type: 'CONFIRM_OPPONENT_PLACED',
        text: `Confirmed ${oppMove.spokenShort}`,
        priority: 'normal',
        timestamp: nowMs,
        uci: oppMove.uci,
        san: oppMove.san,
      },
      actions
    );

    this.commitOutgoingMove(replyDetail, nowMs, actions, false);
    this.notifyStateChange();

    return {
      result: { ok: true, move: replyDetail },
      actions,
    };
  }

  /**
   * Confirm pending opponent move AND enter cancelable PENDING_SEND (1.5s undo window + spoken
   * readout) for the player's reply move — safer than immediate submit for VLM combo detections.
   */
  public confirmOpponentAndStartPendingSend(
    playerUci: string,
    nowMs = Date.now(),
    source: 'local' | 'vlm' = 'vlm'
  ): { result: ManualMoveResult; actions: GameSyncOutputAction[] } {
    const actions: GameSyncOutputAction[] = [];
    if (
      (this.phase !== 'AWAITING_OPPONENT_EXECUTION' && this.phase !== 'MISMATCH_RECOVERY') ||
      !this.pendingOpponent
    ) {
      return {
        result: {
          ok: false,
          error: `No pending opponent move to confirm in phase ${this.phase}.`,
        },
        actions,
      };
    }

    const oppMove = this.pendingOpponent.move;
    const replyDetail = resolveUciMove(oppMove.fenAfter, playerUci);
    if (!replyDetail) {
      return {
        result: {
          ok: false,
          error: `Illegal reply "${playerUci}" after opponent move ${oppMove.uci}.`,
        },
        actions,
      };
    }

    this.confirmOpponentAndEnterPendingSend(replyDetail, nowMs, actions, source);
    this.notifyStateChange();

    return {
      result: { ok: true, move: replyDetail },
      actions,
    };
  }

  /**
   * Enter cancelable PENDING_SEND (spoken "Sending ..." readout + 1.5s undo window + Cancel button)
   * for a player move identified by VLM disambiguation during YOUR_TURN.
   */
  public startPendingSendFromVlm(
    uci: string,
    nowMs = Date.now()
  ): { result: ManualMoveResult; actions: GameSyncOutputAction[] } {
    const actions: GameSyncOutputAction[] = [];
    if (this.phase !== 'YOUR_TURN') {
      return {
        result: {
          ok: false,
          error: `Cannot start VLM pending send during phase ${this.phase}.`,
        },
        actions,
      };
    }
    if (this.awaitingBoardRestore) {
      return {
        result: { ok: false, error: 'Waiting for the board to be set back after a takeback.' },
        actions,
      };
    }

    const chess = new Chess(this.currentFen);
    if (chess.turn() !== this.playerColor) {
      return {
        result: {
          ok: false,
          error: 'Not your turn.',
        },
        actions,
      };
    }

    const detail = resolveUciMove(this.currentFen, uci);
    if (!detail) {
      return {
        result: {
          ok: false,
          error: `Illegal move "${uci}".`,
        },
        actions,
      };
    }

    if (this.canceledPendingUci === detail.uci || this.canceledComboReplyUci === detail.uci) {
      return {
        result: {
          ok: false,
          error: `Move "${detail.san}" was just canceled.`,
        },
        actions,
      };
    }

    this.enterPendingSend(detail, nowMs, actions, 'vlm');
    this.notifyStateChange();

    return {
      result: { ok: true, move: detail },
      actions,
    };
  }

  /**
   * Cancel an active PENDING_SEND manually (e.g. tap "Cancel" button on HUD).
   *
   * By default the canceled move is held back while it still stands on the board. Pass
   * `holdMove: false` when the cancel was not the player's decision (e.g. the camera stopped), so
   * the same move is picked up again as soon as the board is visible.
   */
  public cancelPendingSend(
    nowMs = Date.now(),
    {
      holdMove = true,
      reason = 'user_tapped',
    }: { holdMove?: boolean; reason?: SendCancelReason } = {}
  ): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];
    if (this.phase === 'PENDING_SEND' && this.pendingOutgoing) {
      const canceled = this.pendingOutgoing;
      const move = canceled.move;
      const wasCombo = Boolean(this.comboBaseFen && this.comboOpponentMove);
      this.pendingOutgoing = null;
      this.undoAccumulatedMs = 0;
      this.undoPausedByInvalidBoard = false;
      this.undoInvalidBoardSinceMs = null;
      this.candidateMove = null;
      this.stabilityProgress = 0;
      this.tracker.resetStability();
      this.heldMoveReason = 'canceled';
      if (wasCombo) {
        // Do NOT snapshot the physical board right now: the player's canceled reply piece is
        // still sitting at S_2. Preserve comboBaseFen/comboOpponentMove and remember the
        // canceled UCI so YOUR_TURN waits for S_1 verification (MATCH_EXPECTED) before
        // anchoring a fresh reference frame (or accepts a different reply move after stability).
        this.canceledComboReplyUci = holdMove ? move.uci : null;
      } else {
        this.comboBaseFen = null;
        this.comboOpponentMove = null;
        this.canceledComboReplyUci = null;
        // The piece is usually still on the target square: remember the canceled move so the
        // tracker's next stable MOVE_CANDIDATE for it is not auto-sent again.
        this.canceledPendingUci = holdMove ? move.uci : null;
      }
      this.transitionTo('YOUR_TURN', actions);
      this.emitSendCanceled(canceled, reason, nowMs, actions);
      this.notifyStateChange();
    }
    return actions;
  }

  /**
   * Enter TIME_SCRAMBLE escape hatch: disables CV verification lock and allows immediate 2D board move submission.
   */
  public enterTimeScramble(nowMs = Date.now()): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];
    if (
      this.phase === 'IDLE' ||
      this.phase === 'CALIBRATING' ||
      this.phase === 'GAME_OVER' ||
      this.phase === 'TIME_SCRAMBLE'
    ) {
      return actions;
    }

    // Cancel pending outgoing CV detection
    this.clearBoardRestoreHold();
    this.pendingOutgoing = null;
    this.comboBaseFen = null;
    this.comboOpponentMove = null;
    this.canceledComboReplyUci = null;
    this.canceledPendingUci = null;
    this.undoAccumulatedMs = 0;
    this.undoPausedByInvalidBoard = false;
    this.undoInvalidBoardSinceMs = null;
    this.candidateMove = null;
    this.stabilityProgress = 0;

    // If opponent's move was awaiting physical board placement, advance logical board immediately
    if (this.pendingOpponent) {
      this.currentFen = this.pendingOpponent.move.fenAfter;
      this.moveHistory.push(this.pendingOpponent.move);
      this.pendingOpponent = null;
      this.mismatch = null;
      this.mismatchSettledSinceMs = null;
      this.lastMismatchWarnAtMs = null;
      this.mismatchWarnCount = 0;
      this.tracker.setFen(this.currentFen);
    }

    this.transitionTo('TIME_SCRAMBLE', actions);
    this.emitAudio(
      {
        type: 'GAME_EVENT',
        text: 'Time scramble mode active. Use the on-screen board.',
        priority: 'normal',
        timestamp: nowMs,
      },
      actions
    );
    this.notifyStateChange();
    return actions;
  }

  /**
   * Exit TIME_SCRAMBLE back to normal CV-tracked OTB play (requests a fresh reference frame).
   */
  public exitTimeScramble(): GameSyncOutputAction[] {
    const actions: GameSyncOutputAction[] = [];
    if (this.phase !== 'TIME_SCRAMBLE') return actions;

    const chess = new Chess(this.currentFen);
    if (chess.isGameOver()) {
      const inferred = this.inferLocalGameOver(chess);
      this.finishGame(inferred.status, inferred.winner, Date.now(), actions);
    } else {
      const turn = chess.turn() as PlayerColor;
      this.tracker.setFen(this.currentFen);
      this.transitionTo(
        turn === this.playerColor ? 'YOUR_TURN' : 'WAITING_OPPONENT_ONLINE',
        actions
      );
      this.requestReferenceFrame(actions);
    }

    this.notifyStateChange();
    return actions;
  }

  /**
   * Submit a manual move from the 2D board UI.
   * - In TIME_SCRAMBLE: bypasses CV lock completely and submits immediately.
   * - In YOUR_TURN / PENDING_SEND: also allows immediate manual submission.
   * - In AWAITING_OPPONENT_EXECUTION / MISMATCH_RECOVERY: blocked unless user enters TIME_SCRAMBLE or confirms opponent move first!
   */
  public submitManualMove(
    uci: string,
    nowMs = Date.now()
  ): { result: ManualMoveResult; actions: GameSyncOutputAction[] } {
    const actions: GameSyncOutputAction[] = [];

    if (
      this.phase !== 'TIME_SCRAMBLE' &&
      this.phase !== 'YOUR_TURN' &&
      this.phase !== 'PENDING_SEND'
    ) {
      return {
        result: {
          ok: false,
          error: `Cannot submit manual move during phase ${this.phase}.`,
        },
        actions,
      };
    }

    const chess = new Chess(this.currentFen);
    if (chess.turn() !== this.playerColor) {
      return {
        result: {
          ok: false,
          error: 'Not your turn.',
        },
        actions,
      };
    }

    const detail = resolveUciMove(this.currentFen, uci);
    if (!detail) {
      return {
        result: {
          ok: false,
          error: `Illegal move "${uci}".`,
        },
        actions,
      };
    }

    const stayInTimeScramble = this.phase === 'TIME_SCRAMBLE';
    this.pendingOutgoing = null;
    this.undoAccumulatedMs = 0;
    this.commitOutgoingMove(detail, nowMs, actions, stayInTimeScramble);
    this.notifyStateChange();

    return {
      result: { ok: true, move: detail },
      actions,
    };
  }

  /* ==========================================================================
   * Internal State Transition Helpers
   * ======================================================================== */

  /**
   * One noisy frame that looks like the pre-move position must not cancel a good move. Pauses the
   * countdown while the player seems to be taking the piece back, and confirms after a short streak.
   */
  private isPendingStayConfirmed(nowMs: number): boolean {
    this.lastUndoTickMs = nowMs;
    this.lastPendingObservationAtMs = nowMs;
    this.pendingStaySinceMs ??= nowMs;
    if (nowMs - this.pendingStaySinceMs < PENDING_STAY_CANCEL_MS) return false;
    this.pendingStaySinceMs = null;
    return true;
  }

  /** Announce a cancelled move, with the evidence needed to explain it from the logs afterwards. */
  private emitSendCanceled(
    canceled: PendingOutgoingMove,
    reason: SendCancelReason,
    nowMs: number,
    actions: GameSyncOutputAction[],
    context: { observation?: BoardObservation; boardRead?: string; replacedBy?: string } = {}
  ): void {
    const { move } = canceled;
    const { probs, diffScores } = context.observation ?? {};
    const from = squareToIndex(move.from);
    const to = squareToIndex(move.to);
    this.emitAudio(
      {
        type: 'SEND_CANCELED',
        text: `Canceled ${move.spokenShort}`,
        priority: 'high',
        timestamp: nowMs,
        uci: move.uci,
        san: move.san,
        details: {
          reason,
          source: canceled.source ?? 'local',
          pendingMs: Math.max(0, nowMs - canceled.enteredAtMs),
          fenBefore: move.fenBefore,
          boardRead: context.boardRead,
          replacedBy: context.replacedBy,
          fromDiff: diffScores?.[from],
          toDiff: diffScores?.[to],
          maxDiff: diffScores?.length ? Math.max(...diffScores) : undefined,
          pStillOnOrigin: probs?.[from]?.[fenToBoardClasses(move.fenBefore)[from]],
          // High here with `board_went_back` means a false alarm: the piece never left.
          pOnTarget: probs?.[to]?.[fenToBoardClasses(move.fenAfter)[to]],
        },
      },
      actions
    );
  }

  private handlePendingInvalidBoard(
    nowMs: number,
    actions: GameSyncOutputAction[],
    observation: BoardObservation,
    boardRead: string
  ): void {
    if (!this.pendingOutgoing) return;
    this.undoPausedByInvalidBoard = true;
    this.pendingOutgoing.pausedByHand = false;
    this.pendingOutgoing.pausedByInvalidBoard = true;
    this.pendingOutgoing.pausedByStaleCamera = false;
    this.lastUndoTickMs = nowMs;

    if (this.undoInvalidBoardSinceMs === null) {
      this.undoInvalidBoardSinceMs = nowMs;
      return;
    }

    const cancelAfterMs = this.config.pendingInvalidCancelMs ?? 2000;
    if (cancelAfterMs > 0 && nowMs - this.undoInvalidBoardSinceMs >= cancelAfterMs) {
      const canceled = this.pendingOutgoing;
      this.pendingOutgoing = null;
      this.canceledComboReplyUci = null;
      this.canceledPendingUci = null;
      this.undoAccumulatedMs = 0;
      this.undoPausedByInvalidBoard = false;
      this.undoInvalidBoardSinceMs = null;
      this.candidateMove = null;
      this.stabilityProgress = 0;
      this.tracker.resetStability();
      this.transitionTo('YOUR_TURN', actions);
      this.emitSendCanceled(canceled, 'board_unclear', nowMs, actions, { observation, boardRead });
    }
  }

  private enterPendingSend(
    move: MoveDetail,
    nowMs: number,
    actions: GameSyncOutputAction[],
    source: 'local' | 'vlm' = 'local'
  ): void {
    this.pendingOutgoing = {
      move,
      enteredAtMs: nowMs,
      remainingUndoMs: this.config.undoWindowMs,
      pausedByHand: false,
      pausedByInvalidBoard: false,
      pausedByStaleCamera: false,
      source,
    };
    this.undoAccumulatedMs = 0;
    this.lastUndoTickMs = nowMs;
    this.lastPendingObservationAtMs = nowMs;
    this.pendingStaySinceMs = null;
    this.undoPausedByInvalidBoard = false;
    this.undoInvalidBoardSinceMs = null;
    this.canceledPendingUci = null;
    this.stabilityProgress = 1;
    this.candidateMove = move;

    this.transitionTo('PENDING_SEND', actions);
    this.emitAudio(
      {
        type: 'PENDING_SEND_READOUT',
        text: `Sending ${move.spokenShort}`,
        priority: 'high',
        timestamp: nowMs,
        uci: move.uci,
        san: move.san,
      },
      actions
    );
  }

  private commitOutgoingMove(
    move: MoveDetail,
    nowMs: number,
    actions: GameSyncOutputAction[],
    stayInTimeScramble = false
  ): void {
    this.clearBoardRestoreHold();
    this.lastCommittedBeforeFen = this.currentFen;
    this.lastCommittedUci = move.uci;
    this.currentFen = move.fenAfter;
    this.moveHistory.push(move);
    this.pendingOutgoing = null;
    this.comboBaseFen = null;
    this.comboOpponentMove = null;
    this.canceledComboReplyUci = null;
    this.canceledPendingUci = null;
    this.undoAccumulatedMs = 0;
    this.undoPausedByInvalidBoard = false;
    this.undoInvalidBoardSinceMs = null;
    this.candidateMove = null;
    this.stabilityProgress = 0;
    this.tracker.setFen(this.currentFen);

    actions.push({ type: 'SUBMIT_MOVE', uci: move.uci, move });
    this.listeners.onSubmitMove?.(move.uci, move);

    this.emitAudio(
      {
        type: 'MOVE_SENT',
        text: `${move.spokenShort} sent`,
        priority: 'normal',
        timestamp: nowMs,
        uci: move.uci,
        san: move.san,
      },
      actions
    );

    if (!stayInTimeScramble) {
      this.requestReferenceFrame(actions);
    }

    const chess = new Chess(this.currentFen);
    if (chess.isGameOver()) {
      const inferred = this.inferLocalGameOver(chess);
      this.finishGame(inferred.status, inferred.winner, nowMs, actions);
    } else if (!stayInTimeScramble) {
      this.transitionTo('WAITING_OPPONENT_ONLINE', actions);
    }
  }

  private flushPendingOpponent(): void {
    if (!this.pendingOpponent) return;
    this.currentFen = this.pendingOpponent.move.fenAfter;
    this.moveHistory.push(this.pendingOpponent.move);
    this.pendingOpponent = null;
    this.mismatch = null;
    this.mismatchSettledSinceMs = null;
    this.lastMismatchWarnAtMs = null;
    this.mismatchWarnCount = 0;
    this.comboBaseFen = null;
    this.comboOpponentMove = null;
    this.canceledComboReplyUci = null;
    this.canceledPendingUci = null;
    this.candidateMove = null;
    this.stabilityProgress = 0;
    this.tracker.setFen(this.currentFen);
  }

  private refreshPendingOpponentNextRepeat(): void {
    if (!this.pendingOpponent) return;
    const intervalMs = this.getNextOpponentRepeatIntervalMs();
    this.pendingOpponent.nextRepeatAtMs =
      intervalMs > 0 ? this.pendingOpponent.lastAnnouncedAtMs + intervalMs : undefined;
  }

  private ingestOpponentMoveDetail(
    detail: MoveDetail,
    nowMs: number,
    actions: GameSyncOutputAction[]
  ): void {
    // An opponent move arriving confirms our previous move is settled on the server. A board that
    // still has to be set back after a takeback stays on hold: it cannot be verified until then.
    this.lastCommittedBeforeFen = null;
    this.lastCommittedUci = null;
    this.canceledComboReplyUci = null;
    this.canceledPendingUci = null;

    if (this.phase === 'TIME_SCRAMBLE') {
      this.currentFen = detail.fenAfter;
      this.moveHistory.push(detail);
      this.tracker.setFen(this.currentFen);
      this.emitAudio(
        {
          type: 'ANNOUNCE_OPPONENT_MOVE',
          text: detail.spokenFull,
          priority: 'high',
          timestamp: nowMs,
          uci: detail.uci,
          san: detail.san,
        },
        actions
      );

      const chess = new Chess(this.currentFen);
      if (chess.isGameOver()) {
        const inferred = this.inferLocalGameOver(chess);
        this.finishGame(inferred.status, inferred.winner, nowMs, actions);
      }
      return;
    }

    this.pendingOpponent = {
      move: detail,
      receivedAtMs: nowMs,
      lastAnnouncedAtMs: nowMs,
      announceCount: 1,
    };
    this.refreshPendingOpponentNextRepeat();
    this.mismatch = null;
    this.mismatchSettledSinceMs = null;
    this.lastMismatchWarnAtMs = null;
    this.mismatchWarnCount = 0;
    this.tracker.resetStability();

    this.transitionTo('AWAITING_OPPONENT_EXECUTION', actions);
    this.emitAudio(
      {
        type: 'ANNOUNCE_OPPONENT_MOVE',
        text: detail.spokenFull,
        priority: 'high',
        timestamp: nowMs,
        uci: detail.uci,
        san: detail.san,
      },
      actions
    );
  }

  /**
   * Exponential backoff interval for opponent move repeats:
   * 1st repeat after 1× base, 2nd after 2×, 3rd after 4×, ..., capped at 2 minutes.
   * Returns 0 when automatic opponent move reminders are turned Off (`repeatOpponentMoveMs <= 0`).
   */
  private getNextOpponentRepeatIntervalMs(): number {
    if (this.config.repeatOpponentMoveMs <= 0) return 0;
    const base = Math.max(1000, this.config.repeatOpponentMoveMs);
    const repeatsDone = Math.max(0, (this.pendingOpponent?.announceCount ?? 1) - 1);
    const cap = Math.max(120_000, base * 8);
    return Math.min(cap, base * Math.pow(2, Math.min(repeatsDone, 6)));
  }

  /**
   * Exponential backoff interval for repeated mismatch warnings:
   * 1× base, 2×, 4×, ..., capped at 2 minutes.
   */
  private getNextMismatchRepeatIntervalMs(): number {
    const base = Math.max(1000, this.config.mismatchRepeatMs);
    const repeatsDone = Math.max(0, this.mismatchWarnCount - 1);
    const cap = Math.max(120_000, base * 8);
    return Math.min(cap, base * Math.pow(2, Math.min(repeatsDone, 6)));
  }

  private maybeEmitOpponentRepeat(nowMs: number, actions: GameSyncOutputAction[]): void {
    if (!this.pendingOpponent) return;
    if (this.config.repeatOpponentMoveMs <= 0) return;
    const intervalMs = this.getNextOpponentRepeatIntervalMs();
    if (intervalMs <= 0) return;
    if (nowMs - this.pendingOpponent.lastAnnouncedAtMs >= intervalMs) {
      this.pendingOpponent.lastAnnouncedAtMs = nowMs;
      this.pendingOpponent.announceCount += 1;
      this.refreshPendingOpponentNextRepeat();
      this.emitAudio(
        {
          type: 'REPEAT_OPPONENT_MOVE',
          text: this.pendingOpponent.move.spokenFull,
          priority: 'normal',
          timestamp: nowMs,
          uci: this.pendingOpponent.move.uci,
          san: this.pendingOpponent.move.san,
          details: {
            announceCount: this.pendingOpponent.announceCount,
            nextIntervalMs: this.getNextOpponentRepeatIntervalMs(),
          },
        },
        actions
      );
    }
  }

  private confirmOpponentPlaced(nowMs: number, actions: GameSyncOutputAction[]): void {
    this.clearBoardRestoreHold();
    if (!this.pendingOpponent) return;
    const move = this.pendingOpponent.move;
    this.currentFen = move.fenAfter;
    this.moveHistory.push(move);
    this.pendingOpponent = null;
    this.mismatch = null;
    this.mismatchSettledSinceMs = null;
    this.lastMismatchWarnAtMs = null;
    this.mismatchWarnCount = 0;
    this.canceledComboReplyUci = null;
    this.canceledPendingUci = null;
    this.tracker.setFen(this.currentFen);
    this.requestReferenceFrame(actions);

    this.emitAudio(
      {
        type: 'CONFIRM_OPPONENT_PLACED',
        text: `Confirmed ${move.spokenShort}`,
        priority: 'normal',
        timestamp: nowMs,
        uci: move.uci,
        san: move.san,
      },
      actions
    );

    const chess = new Chess(this.currentFen);
    if (chess.isGameOver()) {
      const inferred = this.inferLocalGameOver(chess);
      this.finishGame(inferred.status, inferred.winner, nowMs, actions);
    } else {
      this.transitionTo('YOUR_TURN', actions);
    }
  }

  private confirmOpponentAndEnterPendingSend(
    playerReply: MoveDetail,
    nowMs: number,
    actions: GameSyncOutputAction[],
    source: 'local' | 'vlm' = 'local'
  ): void {
    if (!this.pendingOpponent) return;
    const baseFen = this.currentFen;
    const oppMove = this.pendingOpponent.move;

    this.currentFen = oppMove.fenAfter;
    this.moveHistory.push(oppMove);
    this.pendingOpponent = null;
    this.mismatch = null;
    this.mismatchSettledSinceMs = null;
    this.lastMismatchWarnAtMs = null;
    this.mismatchWarnCount = 0;
    this.tracker.setFen(this.currentFen);

    this.emitAudio(
      {
        type: 'CONFIRM_OPPONENT_PLACED',
        text: `Confirmed ${oppMove.spokenShort}`,
        priority: 'normal',
        timestamp: nowMs,
        uci: oppMove.uci,
        san: oppMove.san,
      },
      actions
    );

    const chess = new Chess(this.currentFen);
    if (chess.isGameOver()) {
      const inferred = this.inferLocalGameOver(chess);
      this.finishGame(inferred.status, inferred.winner, nowMs, actions);
      return;
    }

    // Keep S_0 + oppMove context so PENDING_SEND can detect if user undoes their reply back to S_1
    this.comboBaseFen = baseFen;
    this.comboOpponentMove = oppMove;
    this.canceledComboReplyUci = null;
    this.canceledPendingUci = null;
    this.enterPendingSend(playerReply, nowMs, actions, source);
  }

  private inferLocalGameOver(chess: Chess): { status: GameStatus; winner?: PlayerColor } {
    if (chess.isCheckmate()) {
      const winner: PlayerColor = chess.turn() === 'w' ? 'b' : 'w';
      return { status: 'mate', winner };
    }
    if (chess.isStalemate()) {
      return { status: 'stalemate' };
    }
    return { status: 'draw' };
  }

  private finishGame(
    status: GameStatus,
    winner: PlayerColor | undefined,
    nowMs: number,
    actions: GameSyncOutputAction[]
  ): void {
    this.status = status;
    this.winner = winner;
    this.clearBoardRestoreHold();
    this.pendingOutgoing = null;
    this.comboBaseFen = null;
    this.comboOpponentMove = null;
    this.canceledComboReplyUci = null;
    this.canceledPendingUci = null;
    this.undoPausedByInvalidBoard = false;
    this.undoInvalidBoardSinceMs = null;
    this.pendingOpponent = null;
    this.mismatch = null;
    this.mismatchSettledSinceMs = null;
    this.lastMismatchWarnAtMs = null;
    this.mismatchWarnCount = 0;
    this.candidateMove = null;
    this.stabilityProgress = 0;

    this.transitionTo('GAME_OVER', actions);
    this.emitAudio(
      {
        type: 'GAME_EVENT',
        text: describeGameOver(status, winner),
        priority: 'high',
        timestamp: nowMs,
        details: { status, winner },
      },
      actions
    );
  }

  private transitionTo(next: SyncPhase, actions: GameSyncOutputAction[]): void {
    if (this.phase === next) return;
    const prev = this.phase;
    this.phase = next;
    actions.push({ type: 'PHASE_CHANGED', from: prev, to: next });
  }

  private emitAudio(cue: AudioCue, actions: GameSyncOutputAction[]): void {
    actions.push({ type: 'AUDIO_CUE', cue });
    this.listeners.onAudioCue?.(cue);
  }

  private requestReferenceFrame(actions: GameSyncOutputAction[]): void {
    this.needsReferenceRefresh = true;
    actions.push({ type: 'REQUEST_REFERENCE_FRAME', fen: this.currentFen });
    this.listeners.onRequestReferenceFrame?.(this.currentFen);
  }

  private notifyStateChange(): void {
    this.listeners.onStateChange?.(this.getSnapshot());
  }
}
