/**
 * In-browser Maia-3 local practice opponent implementing `PlatformAdapter`.
 *
 * Features:
 * - Runs Maia-3 ONNX inference off the main thread via `maia3.worker.ts`
 * - Configurable `maiaElo` (600..2600), `playerElo` (600..2600), `modelTier` ('5m' | '23m'),
 *   `temperature`, `topP`, and natural human-like `thinkingDelayMs` (default 600..1200ms)
 * - Working local chess clock ticking with increment and automatic flag/outoftime handling
 * - Exposes `getEval()`, `getTopMoves()`, `getLoadProgress()`, `onLoadProgress()`, `preloadModel()`,
 *   and `evaluatePosition()` for rich PWA UI telemetry
 * - Graceful offline fallback: surfaces clear `MAIA3_LOAD_FAILED` error events and supports
 *   an optional lightweight heuristic fallback toggle so offline tests/demos never hard-crash
 */

import { Chess } from 'chess.js';
import type {
  GameClock,
  GameStatus,
  PlatformAdapter,
  PlatformConnectOptions,
  PlatformEvent,
  PlatformEventCallback,
  PlayerColor,
  StartGameConfig,
} from '../types/index.ts';
import {
  MAIA3_ELO_MAX,
  MAIA3_ELO_MIN,
  MAIA3_MODELS,
  clampMaia3Elo,
  selectHeuristicFallbackMove,
  type Maia3ExecutionProvider,
  type Maia3InferenceResult,
  type Maia3LoadProgress,
  type Maia3ModelTier,
  type Maia3ScoredMove,
  type Maia3ValueEval,
  type Maia3WorkerRequest,
  type Maia3WorkerResponse,
} from './maia3Codec.ts';

export {
  MAIA3_ELO_MAX,
  MAIA3_ELO_MIN,
  MAIA3_MODELS,
  type Maia3ExecutionProvider,
  type Maia3InferenceResult,
  type Maia3LoadProgress,
  type Maia3ModelTier,
  type Maia3ScoredMove,
  type Maia3ValueEval,
};

const STARTING_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const DEFAULT_INIT_TIMEOUT_MS = 120_000;
const DEFAULT_PREDICT_TIMEOUT_MS = 30_000;
export const DEFAULT_MAIA3_TEMPERATURE = 1.0;
/**
 * Default nucleus threshold. 1.0 = sample the full Maia policy distribution: the model is
 * calibrated per Elo over the *whole* distribution, so trimming the tail (e.g. 0.95) removes
 * mostly human blunders and makes Maia play noticeably above its configured Elo.
 */
export const DEFAULT_MAIA3_TOP_P = 1.0;

function normalizeTemperature(value: number | undefined, fallback: number): number {
  if (value === undefined || !Number.isFinite(value)) return fallback;
  return Math.max(0, value);
}

function normalizeTopP(value: number | undefined, fallback: number): number {
  if (value === undefined || !Number.isFinite(value) || value <= 0) return fallback;
  return Math.min(1, value);
}

/* ============================================================================
 * Public Configuration & Injection Interfaces
 * ========================================================================== */

/** Minimal Worker interface so unit tests can inject a mock Web Worker cleanly. */
export interface Maia3WorkerLike {
  postMessage(message: Maia3WorkerRequest): void;
  addEventListener(
    type: 'message',
    listener: (event: { data: Maia3WorkerResponse }) => void
  ): void;
  addEventListener(type: 'error', listener: (event: { message?: string; error?: unknown }) => void): void;
  addEventListener(
    type: 'messageerror',
    listener: (event: { data?: unknown; message?: string }) => void
  ): void;
  removeEventListener?(
    type: 'message' | 'error' | 'messageerror',
    listener: (...args: never[]) => void
  ): void;
  terminate(): void;
}

export interface Maia3PredictParams {
  fen: string;
  eloSelf: number;
  eloOppo: number;
  temperature: number;
  topP?: number;
}

export type Maia3PredictorFn = (params: Maia3PredictParams) => Promise<Maia3InferenceResult>;

export type Maia3LoadProgressCallback = (progress: Maia3LoadProgress) => void;

export interface Maia3AdapterConfig {
  /** Target Maia-3 Elo rating (600..2600). Default: 1000. */
  maiaElo?: number;
  /** Assumed human opponent Elo for conditioning (600..2600). Default: 1000. */
  playerElo?: number;
  /** Model tier: '23m' (45.8 MB high-accuracy, default) or '5m' (10.8 MB). Default: '23m'. */
  modelTier?: Maia3ModelTier;
  /** Optional custom ONNX model URL override. */
  modelUrl?: string;
  /**
   * Sampling temperature for Maia-3 move selection:
   * - `1.0` (default): calibrated human move-distribution sampling matching target Elo
   * - `0`: deterministic argmax (consensus top-1 move; plays stronger than target Elo)
   * - `> 0` (e.g. `0.8`, `1.0`): stochastic sampling for human-like play & variety
   */
  temperature?: number;
  /** Optional nucleus (top-p) threshold in `(0, 1]` when `temperature > 0`. Default: 1.0 (full distribution, Elo-calibrated). */
  topP?: number;
  /**
   * Natural human-like thinking delay in milliseconds.
   * Pass a `[minMs, maxMs]` tuple (default `[600, 1200]`) or a fixed number.
   */
  thinkingDelayMs?: number | [number, number];
  /** Local clock tick interval in ms while a timed game is active. Default: 500. */
  clockTickIntervalMs?: number;
  /** Timeout in ms for worker model initialization requests. Default: 120000 (120s). */
  initTimeoutMs?: number;
  /** Timeout in ms for worker prediction requests. Default: 30000 (30s). */
  predictTimeoutMs?: number;
  /**
   * If true, falls back to a lightweight local heuristic opponent when ONNX / network
   * loading fails (still emits a clear `MAIA3_LOAD_FAILED` error event). Default: false.
   */
  allowHeuristicFallback?: boolean;
  /** Optional custom Web Worker factory (for testing or custom environments). */
  workerFactory?: () => Maia3WorkerLike;
  /** Optional direct inference function (bypasses Web Worker; ideal for unit tests). */
  predictor?: Maia3PredictorFn;
  /** Optional RNG returning [0, 1) for deterministic testing. */
  rng?: () => number;
  /** Optional monotonic/wall clock returning ms (defaults to `Date.now`). */
  now?: () => number;
}

export type Maia3RuntimePatch = Partial<
  Pick<
    Maia3AdapterConfig,
    | 'maiaElo'
    | 'playerElo'
    | 'modelTier'
    | 'modelUrl'
    | 'temperature'
    | 'topP'
    | 'thinkingDelayMs'
    | 'allowHeuristicFallback'
  >
>;

interface PendingWorkerRequest<T = unknown> {
  resolve: (value: T) => void;
  reject: (err: Error) => void;
  /** Restart the request's timeout because the worker reported progress. */
  keepAlive?: () => void;
}

/* ============================================================================
 * Maia3PlatformAdapter
 * ========================================================================== */

let globalGameCounter = 0;

export class Maia3PlatformAdapter implements PlatformAdapter {
  public readonly id = 'maia3';
  public readonly name = 'Maia-3 (Local)';

  private maiaElo: number;
  private playerElo: number;
  private modelTier: Maia3ModelTier;
  private modelUrl?: string;
  private temperature: number;
  private topP: number;
  private thinkingDelayMs: number | [number, number];
  private clockTickIntervalMs: number;
  private initTimeoutMs: number;
  private predictTimeoutMs: number;
  private allowHeuristicFallback: boolean;

  private readonly workerFactory?: () => Maia3WorkerLike;
  private readonly predictor?: Maia3PredictorFn;
  private readonly rng: () => number;
  private readonly now: () => number;

  private listeners = new Set<PlatformEventCallback>();
  private progressListeners = new Set<Maia3LoadProgressCallback>();

  // Worker & model load state
  private worker: Maia3WorkerLike | null = null;
  private nextRequestId = 1;
  private pendingRequests = new Map<number, PendingWorkerRequest>();
  private preloadPromise: Promise<void> | null = null;
  private preloadTargetTier: Maia3ModelTier | null = null;
  private preloadTargetUrl: string | undefined = undefined;
  private loadedTier: Maia3ModelTier | null = null;
  private loadedUrl: string | undefined = undefined;
  private connected = false;
  private usingFallback = false;
  private loadProgress: Maia3LoadProgress;

  // Active game state
  private gameId: string | null = null;
  private playerColor: PlayerColor = 'w';
  private initialFen: string = STARTING_FEN;
  private chess: Chess | null = null;
  private moves: string[] = [];
  private status: GameStatus | null = null;
  private winner?: PlayerColor;
  private clock: GameClock | null = null;
  private lastClockUpdateMs = 0;
  private clockTimerId: ReturnType<typeof setInterval> | null = null;

  // Async turn control & latest Maia-3 telemetry
  private turnToken = 0;
  private startSeq = 0;
  private thinkingTimerId: ReturnType<typeof setTimeout> | null = null;
  private lastEval: Maia3ValueEval | null = null;
  private lastTopMoves: Maia3ScoredMove[] = [];
  private lastLatencyMs: number | null = null;

  constructor(config: Maia3AdapterConfig = {}) {
    this.maiaElo = clampMaia3Elo(config.maiaElo ?? 1000);
    this.playerElo = clampMaia3Elo(config.playerElo ?? 1000);
    this.modelTier = config.modelTier ?? '23m';
    this.modelUrl = config.modelUrl;
    this.temperature = normalizeTemperature(config.temperature, DEFAULT_MAIA3_TEMPERATURE);
    this.topP = normalizeTopP(config.topP, DEFAULT_MAIA3_TOP_P);
    this.thinkingDelayMs = config.thinkingDelayMs ?? [600, 1200];
    this.clockTickIntervalMs = Math.max(50, config.clockTickIntervalMs ?? 500);
    this.initTimeoutMs = config.initTimeoutMs ?? DEFAULT_INIT_TIMEOUT_MS;
    this.predictTimeoutMs = config.predictTimeoutMs ?? DEFAULT_PREDICT_TIMEOUT_MS;
    this.allowHeuristicFallback = config.allowHeuristicFallback ?? false;

    this.workerFactory = config.workerFactory;
    this.predictor = config.predictor;
    this.rng = config.rng ?? Math.random;
    this.now = config.now ?? Date.now;

    const spec = MAIA3_MODELS[this.modelTier];
    this.loadProgress = {
      status: 'idle',
      percent: 0,
      loadedBytes: 0,
      totalBytes: spec.approxBytes,
      fromCache: false,
      modelTier: this.modelTier,
      provider: null,
    };
  }

  /* ==========================================================================
   * Configuration & Inspection APIs
   * ======================================================================== */

  public configure(patch: Maia3RuntimePatch): void {
    if (patch.maiaElo !== undefined) {
      this.maiaElo = clampMaia3Elo(patch.maiaElo);
    }
    if (patch.playerElo !== undefined) {
      this.playerElo = clampMaia3Elo(patch.playerElo);
    }
    if (patch.temperature !== undefined) {
      this.temperature = normalizeTemperature(patch.temperature, this.temperature);
    }
    if (patch.topP !== undefined) {
      this.topP = normalizeTopP(patch.topP, this.topP);
    }
    if (patch.thinkingDelayMs !== undefined) {
      this.thinkingDelayMs = patch.thinkingDelayMs;
    }
    if (patch.modelTier !== undefined) {
      this.modelTier = patch.modelTier;
    }
    if (patch.modelUrl !== undefined) {
      this.modelUrl = patch.modelUrl;
    }
    if (patch.allowHeuristicFallback !== undefined) {
      this.setHeuristicFallback(patch.allowHeuristicFallback);
    }
  }

  public setHeuristicFallback(enabled: boolean): void {
    this.allowHeuristicFallback = enabled;
    if (enabled && this.loadProgress.status === 'error') {
      this.usingFallback = true;
      this.updateLoadProgress({
        ...this.loadProgress,
        status: 'fallback',
      });
    } else if (!enabled && this.usingFallback) {
      this.usingFallback = false;
      this.updateLoadProgress({
        ...this.loadProgress,
        status: this.loadedTier ? 'ready' : 'idle',
      });
    }
  }

  public isUsingFallback(): boolean {
    return this.usingFallback;
  }

  public getEval(): Maia3ValueEval | null {
    return this.lastEval ? { ...this.lastEval } : null;
  }

  public getTopMoves(limit?: number): Maia3ScoredMove[] {
    const slice = limit !== undefined ? this.lastTopMoves.slice(0, Math.max(0, limit)) : this.lastTopMoves;
    return slice.map((m) => ({ ...m }));
  }

  public getLoadProgress(): Maia3LoadProgress {
    return { ...this.loadProgress };
  }

  public getLastLatencyMs(): number | null {
    return this.lastLatencyMs;
  }

  public getClock(): GameClock | null {
    return this.cloneClock();
  }

  public getActiveGameId(): string | null {
    return this.gameId;
  }

  public getInitialFen(): string {
    return this.initialFen;
  }

  public getCurrentFen(): string | null {
    return this.chess ? this.chess.fen() : null;
  }

  public getMoves(): string[] {
    return this.moves.slice();
  }

  public onLoadProgress(cb: Maia3LoadProgressCallback): () => void {
    this.progressListeners.add(cb);
    return () => {
      this.progressListeners.delete(cb);
    };
  }

  /* ==========================================================================
   * PlatformAdapter Implementation
   * ======================================================================== */

  public onEvent(cb: PlatformEventCallback): () => void {
    this.listeners.add(cb);
    return () => {
      this.listeners.delete(cb);
    };
  }

  public async connect(_options?: PlatformConnectOptions): Promise<void> {
    try {
      await this.preloadModel();
      this.connected = true;
      this.emit({
        type: 'connected',
        username: this.usingFallback ? 'Local Player (Offline Fallback)' : 'Local Player',
      });
    } catch (err) {
      // preloadModel already emitted the MAIA3_LOAD_FAILED event and updated progress
      throw err;
    }
  }

  public async disconnect(): Promise<void> {
    this.cancelPendingTurn();
    this.stopClockTicker();
    this.connected = false;
    this.usingFallback = false;
    this.gameId = null;
    this.chess = null;
    this.moves = [];
    this.status = null;
    this.winner = undefined;
    this.clock = null;
    this.preloadPromise = null;
    this.preloadTargetTier = null;
    this.preloadTargetUrl = undefined;

    await this.disposeWorker();

    this.emit({ type: 'disconnected', reason: 'Disconnected by user' });
  }

  public async preloadModel(tier?: Maia3ModelTier): Promise<void> {
    if (tier !== undefined) {
      this.modelTier = tier;
    }
    const targetTier = this.modelTier;
    const targetUrl = this.modelUrl;

    // Fast path: custom predictor injected (e.g. unit tests)
    if (this.predictor) {
      this.usingFallback = false;
      this.loadedTier = targetTier;
      this.loadedUrl = targetUrl;
      const spec = MAIA3_MODELS[targetTier];
      this.updateLoadProgress({
        status: 'ready',
        percent: 100,
        loadedBytes: spec.approxBytes,
        totalBytes: spec.approxBytes,
        fromCache: true,
        modelTier: targetTier,
        provider: 'wasm',
      });
      return;
    }

    // Already loaded requested tier & URL
    if (
      this.worker &&
      this.loadedTier === targetTier &&
      this.loadedUrl === targetUrl &&
      this.loadProgress.status === 'ready'
    ) {
      return;
    }

    if (
      this.preloadPromise &&
      this.preloadTargetTier === targetTier &&
      this.preloadTargetUrl === targetUrl
    ) {
      return this.preloadPromise;
    }

    const spec = MAIA3_MODELS[targetTier];
    this.usingFallback = false;
    this.updateLoadProgress({
      status: 'downloading',
      percent: 0,
      loadedBytes: 0,
      totalBytes: spec.approxBytes,
      fromCache: false,
      modelTier: targetTier,
      provider: null,
    });

    const loadTask = (async () => {
      try {
        const worker = this.ensureWorker();
        const readyMsg = await this.sendWorkerRequest<
          Extract<Maia3WorkerResponse, { type: 'ready' }>
        >(
          worker,
          {
            type: 'init',
            requestId: this.nextRequestId++,
            modelTier: targetTier,
            modelUrl: targetUrl,
          },
          this.initTimeoutMs
        );

        this.loadedTier = readyMsg.modelTier;
        this.loadedUrl = targetUrl;
        this.usingFallback = false;
        this.updateLoadProgress({
          status: 'ready',
          percent: 100,
          loadedBytes: this.loadProgress.totalBytes || spec.approxBytes,
          totalBytes: this.loadProgress.totalBytes || spec.approxBytes,
          fromCache: readyMsg.fromCache,
          modelTier: readyMsg.modelTier,
          provider: readyMsg.provider,
        });
      } catch (err) {
        const reason = err instanceof Error ? err.message : String(err);
        const clearMessage = `Maia-3 model (${targetTier}) failed to load: ${reason}`;

        this.emit({
          type: 'error',
          code: 'MAIA3_LOAD_FAILED',
          message: clearMessage,
        });

        if (this.allowHeuristicFallback) {
          this.usingFallback = true;
          this.updateLoadProgress({
            status: 'fallback',
            percent: 0,
            loadedBytes: 0,
            totalBytes: spec.approxBytes,
            fromCache: false,
            modelTier: targetTier,
            provider: null,
            error: clearMessage,
          });
          return;
        }

        this.updateLoadProgress({
          status: 'error',
          percent: 0,
          loadedBytes: 0,
          totalBytes: spec.approxBytes,
          fromCache: false,
          modelTier: targetTier,
          provider: null,
          error: clearMessage,
        });
        throw new Error(clearMessage);
      }
    })();

    this.preloadTargetTier = targetTier;
    this.preloadTargetUrl = targetUrl;
    this.preloadPromise = loadTask;
    try {
      await loadTask;
    } finally {
      if (this.preloadPromise === loadTask) {
        this.preloadPromise = null;
        this.preloadTargetTier = null;
        this.preloadTargetUrl = undefined;
      }
    }
  }

  public async startGame(config: StartGameConfig): Promise<{ gameId: string }> {
    // Stop any previous game cleanly before starting a new one
    this.cancelPendingTurn();
    this.stopClockTicker();
    const startSeq = ++this.startSeq;

    if (config.elo !== undefined) {
      this.maiaElo = clampMaia3Elo(config.elo);
    }

    // Ensure engine is ready (or fallback active) AND matches current configured tier/URL
    const needsReload =
      !this.usingFallback &&
      (this.loadedTier !== this.modelTier || this.loadedUrl !== this.modelUrl);
    if (!this.connected && this.loadProgress.status !== 'ready' && !this.usingFallback) {
      await this.connect();
    } else if (needsReload) {
      await this.preloadModel();
    }
    // The model can take a while to load; only the latest start request may create a game.
    if (startSeq !== this.startSeq) {
      throw Object.assign(new Error('Superseded by a newer game request.'), {
        code: 'SUPERSEDED',
      });
    }

    const initialFen =
      config.initialFen && config.initialFen !== 'startpos'
        ? config.initialFen.trim()
        : STARTING_FEN;

    const chess = new Chess(initialFen);
    const playerColor: PlayerColor =
      config.color === 'black'
        ? 'b'
        : config.color === 'white'
          ? 'w'
          : config.color === 'random'
            ? this.rng() < 0.5
              ? 'w'
              : 'b'
            : 'w';

    globalGameCounter += 1;
    const gameId = `maia3-${globalGameCounter}-${this.now()}`;

    this.gameId = gameId;
    this.playerColor = playerColor;
    this.initialFen = initialFen;
    this.chess = chess;
    this.moves = [];
    this.status = 'started';
    this.winner = undefined;
    this.lastEval = null;
    this.lastTopMoves = [];

    if (config.timeControl) {
      const initialMs = Math.max(0, Math.round(config.timeControl.initialSeconds * 1000));
      const incMs = Math.max(0, Math.round(config.timeControl.incrementSeconds * 1000));
      this.clock = {
        wtimeMs: initialMs,
        btimeMs: initialMs,
        wincMs: incMs,
        bincMs: incMs,
      };
      this.lastClockUpdateMs = this.now();
    } else {
      this.clock = null;
    }

    this.emit({
      type: 'gameStart',
      gameId,
      playerColor,
      initialFen,
      opponentName: this.usingFallback
        ? `Maia-3 Fallback (${this.maiaElo})`
        : `Maia-3 (${this.maiaElo})`,
      opponentRating: this.maiaElo,
      clock: this.cloneClock() ?? undefined,
      moves: [],
    });

    // Check if the supplied custom FEN is already terminal
    const terminal = this.inspectTerminalState(chess);
    if (terminal) {
      this.finishGame(terminal.status, terminal.winner, terminal.reason);
      return { gameId };
    }

    // Standard chess / Lichess convention: do not tick clocks until Move 1 is played.
    // The clock ticker starts automatically once the first move is committed.

    // If it is Maia's turn immediately (e.g. player chose Black), schedule Maia's first move
    if ((chess.turn() as PlayerColor) !== this.playerColor) {
      void this.scheduleMaiaMove();
    }

    return { gameId };
  }

  public async submitMove(uci: string): Promise<void> {
    if (!this.gameId || !this.chess || this.status !== 'started') {
      this.emit({
        type: 'moveRejected',
        gameId: this.gameId ?? '',
        uci,
        reason: 'No active game in progress',
      });
      return;
    }

    const currentTurn = this.chess.turn() as PlayerColor;
    if (currentTurn !== this.playerColor) {
      this.emit({
        type: 'moveRejected',
        gameId: this.gameId,
        uci,
        reason: 'It is not your turn',
      });
      return;
    }

    // Sync player's clock first; if player already flagged on time, terminate instead
    if (this.syncClock(false)) {
      return;
    }

    const normalized = uci.trim().toLowerCase();
    if (normalized.length !== 4 && normalized.length !== 5) {
      this.emit({
        type: 'moveRejected',
        gameId: this.gameId,
        uci,
        reason: `Malformed UCI move "${uci}"`,
      });
      return;
    }

    const from = normalized.slice(0, 2);
    const to = normalized.slice(2, 4);
    const promotion = normalized.length === 5 ? normalized[4] : undefined;

    let applied;
    try {
      applied = this.chess.move({ from, to, promotion });
    } catch {
      applied = null;
    }

    if (!applied) {
      this.emit({
        type: 'moveRejected',
        gameId: this.gameId,
        uci,
        reason: `Illegal move "${uci}"`,
      });
      return;
    }

    // Award increment only once the clock has started (Move 2+), and start ticker after Move 1
    const wasFirstMove = this.moves.length === 0;
    if (!wasFirstMove) {
      this.applyIncrement(currentTurn);
    }
    const canonicalUci = `${applied.from}${applied.to}${applied.promotion ?? ''}`;
    this.moves.push(canonicalUci);

    const terminal = this.inspectTerminalState(this.chess);
    if (terminal) {
      this.finishGame(terminal.status, terminal.winner, terminal.reason);
      return;
    }

    if (wasFirstMove && this.clock) {
      this.startClockTicker();
    }

    this.emitGameState();

    // Now it is Maia-3's turn
    void this.scheduleMaiaMove();
  }

  /** Ask Maia for its move again after a failed inference left the bot stuck on its turn. */
  public retryTurn(): void {
    if (!this.gameId || !this.chess || this.status !== 'started') return;
    if (this.chess.turn() === this.playerColor) return;
    this.cancelPendingTurn();
    void this.scheduleMaiaMove();
  }

  public async resign(): Promise<void> {
    if (!this.gameId || this.status !== 'started') return;
    const opponentColor: PlayerColor = this.playerColor === 'w' ? 'b' : 'w';
    this.finishGame('resign', opponentColor, 'Player resigned');
  }

  public async abort(): Promise<void> {
    if (!this.gameId || this.status !== 'started') return;
    this.finishGame('aborted', undefined, 'Game aborted');
  }

  /**
   * Stop the active local game silently (cancels pending bot turns and clock ticks)
   * without emitting a gameOver event or disposing the loaded ONNX worker.
   */
  public stopGame(): void {
    this.startSeq += 1;
    this.cancelPendingTurn();
    this.stopClockTicker();
    this.gameId = null;
    this.chess = null;
    this.moves = [];
    this.status = null;
    this.winner = undefined;
    this.clock = null;
    this.lastEval = null;
    this.lastTopMoves = [];
  }

  /** Offer Maia a draw. Resolves to whether it accepted. */
  public async offerDraw(): Promise<boolean> {
    if (!this.gameId || !this.chess || this.status !== 'started') return false;

    // Accept draw if position is drawable or Maia is not clearly winning
    const maiaColor: PlayerColor = this.playerColor === 'w' ? 'b' : 'w';
    let maiaWinProb = 0.5;
    if (this.lastEval) {
      maiaWinProb =
        maiaColor === 'w' ? this.lastEval.whiteWinProb : 1 - this.lastEval.whiteWinProb;
    }

    if (maiaWinProb <= 0.55) {
      this.finishGame('draw', undefined, 'Draw agreed');
      return true;
    } else {
      // Politely decline draw when Maia is clearly better
      this.emit({
        type: 'gameState',
        gameId: this.gameId,
        moves: this.moves.slice(),
        fen: this.chess.fen(),
        clock: this.cloneClock() ?? undefined,
        status: 'started',
        drawOfferBy: null,
      });
      return false;
    }
  }

  /* ==========================================================================
   * Direct Position Evaluation API (for UI / Analysis)
   * ======================================================================== */

  public async evaluatePosition(
    fen: string,
    options?: {
      eloSelf?: number;
      eloOppo?: number;
      temperature?: number;
      topP?: number;
    }
  ): Promise<Maia3InferenceResult> {
    const eloSelf = clampMaia3Elo(options?.eloSelf ?? this.maiaElo);
    const eloOppo = clampMaia3Elo(options?.eloOppo ?? this.playerElo);
    const temperature = normalizeTemperature(options?.temperature, this.temperature);
    const topP = normalizeTopP(options?.topP, this.topP);

    const result = await this.runInference({
      fen,
      eloSelf,
      eloOppo,
      temperature,
      topP,
    });

    this.lastEval = result.value;
    this.lastTopMoves = result.topMoves;
    return result;
  }

  /* ==========================================================================
   * Internal Maia-3 Turn Scheduling & Inference
   * ======================================================================== */

  private async scheduleMaiaMove(): Promise<void> {
    if (!this.gameId || !this.chess || this.status !== 'started') return;

    const myToken = ++this.turnToken;
    const myGameId = this.gameId;
    const fen = this.chess.fen();
    const maiaColor = this.chess.turn() as PlayerColor;
    const targetDelayMs = this.computeThinkingDelayMs();
    const startedAtMs = this.now();

    let result: Maia3InferenceResult;
    let retriedAfterWorkerError = false;
    while (true) {
      try {
        result = await this.runInference({
          fen,
          eloSelf: this.maiaElo,
          eloOppo: this.playerElo,
          temperature: this.temperature,
          topP: this.topP,
        });
        break;
      } catch (err) {
        if (myToken !== this.turnToken || this.gameId !== myGameId || this.status !== 'started') {
          return;
        }

        if (!retriedAfterWorkerError && !this.predictor && !this.usingFallback) {
          retriedAfterWorkerError = true;
          await this.disposeWorker();
          try {
            await this.preloadModel();
            if (
              myToken !== this.turnToken ||
              this.gameId !== myGameId ||
              this.status !== 'started'
            ) {
              return;
            }
            continue;
          } catch (reloadErr) {
            err = reloadErr;
          }
        }

        const message = err instanceof Error ? err.message : String(err);
        this.emit({
          type: 'error',
          code: 'MAIA3_INFERENCE_FAILED',
          message: `Maia-3 inference failed: ${message}`,
        });

        if (!this.allowHeuristicFallback) {
          return;
        }
        this.usingFallback = true;
        result = selectHeuristicFallbackMove(fen, this.maiaElo, {
          temperature: this.temperature,
          topP: this.topP,
          rng: this.rng,
        });
        break;
      }
    }

    if (myToken !== this.turnToken || this.gameId !== myGameId || this.status !== 'started') {
      return;
    }

    const elapsedMs = Math.max(0, this.now() - startedAtMs);
    const remainingDelayMs = Math.max(0, targetDelayMs - elapsedMs);
    if (remainingDelayMs > 0) {
      const completed = await this.waitThinkingDelay(remainingDelayMs, myToken);
      if (!completed || myToken !== this.turnToken || this.gameId !== myGameId || this.status !== 'started') {
        return;
      }
    }

    if (!this.chess || this.status !== 'started') return;

    // Update clock for Maia's thinking time; check if Maia flagged on time
    if (this.syncClock(false)) {
      return;
    }

    this.lastEval = result.value;
    this.lastTopMoves = result.topMoves;

    if (!result.move) {
      const terminal = this.inspectTerminalState(this.chess);
      if (terminal) {
        this.finishGame(terminal.status, terminal.winner, terminal.reason);
      }
      return;
    }

    const chosenUci = result.move.uci;
    let applied;
    try {
      applied = this.chess.move({
        from: chosenUci.slice(0, 2),
        to: chosenUci.slice(2, 4),
        promotion: chosenUci.length === 5 ? chosenUci[4] : undefined,
      });
    } catch {
      applied = null;
    }

    if (!applied) {
      this.emit({
        type: 'error',
        code: 'MAIA3_ILLEGAL_OUTPUT',
        message: `Maia-3 selected illegal move "${chosenUci}"`,
      });
      return;
    }

    const wasFirstMove = this.moves.length === 0;
    if (!wasFirstMove) {
      this.applyIncrement(maiaColor);
    }
    const canonicalUci = `${applied.from}${applied.to}${applied.promotion ?? ''}`;
    this.moves.push(canonicalUci);

    const terminal = this.inspectTerminalState(this.chess);
    if (terminal) {
      this.finishGame(terminal.status, terminal.winner, terminal.reason);
      return;
    }

    if (wasFirstMove && this.clock) {
      this.startClockTicker();
    }

    this.emitGameState();
  }

  private async runInference(params: Maia3PredictParams): Promise<Maia3InferenceResult> {
    if (this.predictor) {
      const t0 = this.now();
      const res = await this.predictor(params);
      this.lastLatencyMs = Math.max(0, this.now() - t0);
      return res;
    }

    if (this.usingFallback) {
      const t0 = this.now();
      const res = selectHeuristicFallbackMove(params.fen, params.eloSelf, {
        temperature: params.temperature,
        topP: params.topP,
        rng: this.rng,
      });
      this.lastLatencyMs = Math.max(0, this.now() - t0);
      return res;
    }

    if (
      !this.worker ||
      this.loadProgress.status !== 'ready' ||
      this.loadedTier !== this.modelTier ||
      this.loadedUrl !== this.modelUrl
    ) {
      await this.preloadModel();
      if (this.usingFallback) {
        return selectHeuristicFallbackMove(params.fen, params.eloSelf, {
          temperature: params.temperature,
          topP: params.topP,
          rng: this.rng,
        });
      }
    }

    const worker = this.ensureWorker();
    const response = await this.sendWorkerRequest<
      Extract<Maia3WorkerResponse, { type: 'prediction' }>
    >(
      worker,
      {
        type: 'predict',
        requestId: this.nextRequestId++,
        fen: params.fen,
        eloSelf: params.eloSelf,
        eloOppo: params.eloOppo,
        temperature: params.temperature,
        topP: params.topP,
      },
      this.predictTimeoutMs
    );

    this.lastLatencyMs = response.latencyMs;
    return response.result;
  }

  private computeThinkingDelayMs(): number {
    if (typeof this.thinkingDelayMs === 'number') {
      return Math.max(0, this.thinkingDelayMs);
    }
    const [minMs, maxMs] = this.thinkingDelayMs;
    const lo = Math.max(0, Math.min(minMs, maxMs));
    const hi = Math.max(lo, Math.max(minMs, maxMs));
    if (hi === lo) return lo;
    return Math.round(lo + this.rng() * (hi - lo));
  }

  private waitThinkingDelay(ms: number, expectedToken: number): Promise<boolean> {
    return new Promise((resolve) => {
      if (this.thinkingTimerId !== null) {
        clearTimeout(this.thinkingTimerId);
        this.thinkingTimerId = null;
      }
      this.thinkingTimerId = setTimeout(() => {
        this.thinkingTimerId = null;
        resolve(expectedToken === this.turnToken);
      }, ms);
    });
  }

  private cancelPendingTurn(): void {
    this.turnToken += 1;
    if (this.thinkingTimerId !== null) {
      clearTimeout(this.thinkingTimerId);
      this.thinkingTimerId = null;
    }
  }

  /* ==========================================================================
   * Local Chess Clock Management
   * ======================================================================== */

  private startClockTicker(): void {
    this.stopClockTicker();
    if (!this.clock) return;
    this.lastClockUpdateMs = this.now();
    this.clockTimerId = setInterval(() => {
      this.syncClock(true);
    }, this.clockTickIntervalMs);
  }

  private stopClockTicker(): void {
    if (this.clockTimerId !== null) {
      clearInterval(this.clockTimerId);
      this.clockTimerId = null;
    }
  }

  /**
   * Deduct elapsed time from the active player's clock.
   * Returns `true` if a timeout/flag occurred and ended the game.
   */
  private syncClock(emitTickEvent: boolean): boolean {
    if (!this.clock || !this.chess || this.status !== 'started' || this.moves.length === 0) {
      return false;
    }

    const currentMs = this.now();
    const elapsed = Math.max(0, currentMs - this.lastClockUpdateMs);
    this.lastClockUpdateMs = currentMs;

    const turn = this.chess.turn() as PlayerColor;
    if (turn === 'w') {
      this.clock.wtimeMs = Math.max(0, this.clock.wtimeMs - elapsed);
      if (this.clock.wtimeMs === 0) {
        this.finishGame('outoftime', 'b', 'White ran out of time');
        return true;
      }
    } else {
      this.clock.btimeMs = Math.max(0, this.clock.btimeMs - elapsed);
      if (this.clock.btimeMs === 0) {
        this.finishGame('outoftime', 'w', 'Black ran out of time');
        return true;
      }
    }

    if (emitTickEvent) {
      this.emitGameState();
    }
    return false;
  }

  private applyIncrement(mover: PlayerColor): void {
    if (!this.clock) return;
    if (mover === 'w' && this.clock.wincMs) {
      this.clock.wtimeMs += this.clock.wincMs;
    } else if (mover === 'b' && this.clock.bincMs) {
      this.clock.btimeMs += this.clock.bincMs;
    }
    this.lastClockUpdateMs = this.now();
  }

  private cloneClock(): GameClock | null {
    return this.clock ? { ...this.clock } : null;
  }

  /* ==========================================================================
   * Terminal State & Event Emission Helpers
   * ======================================================================== */

  private inspectTerminalState(
    chess: Chess
  ): { status: GameStatus; winner?: PlayerColor; reason: string } | null {
    if (chess.isCheckmate()) {
      const winner: PlayerColor = chess.turn() === 'w' ? 'b' : 'w';
      return {
        status: 'mate',
        winner,
        reason: `Checkmate. ${winner === 'w' ? 'White' : 'Black'} wins.`,
      };
    }
    if (chess.isStalemate()) {
      return { status: 'stalemate', reason: 'Stalemate' };
    }
    if (chess.isThreefoldRepetition()) {
      return { status: 'draw', reason: 'Threefold repetition' };
    }
    if (chess.isInsufficientMaterial()) {
      return { status: 'draw', reason: 'Insufficient material' };
    }
    if (chess.isDraw()) {
      return { status: 'draw', reason: '50-move rule / draw' };
    }
    return null;
  }

  private finishGame(status: GameStatus, winner?: PlayerColor, reason?: string): void {
    if (!this.gameId) return;
    this.cancelPendingTurn();
    this.stopClockTicker();
    this.status = status;
    this.winner = winner;

    this.emitGameState();
    this.emit({
      type: 'gameOver',
      gameId: this.gameId,
      status,
      winner,
      reason,
    });
  }

  private emitGameState(): void {
    if (!this.gameId || !this.chess || !this.status) return;
    this.emit({
      type: 'gameState',
      gameId: this.gameId,
      moves: this.moves.slice(),
      fen: this.chess.fen(),
      clock: this.cloneClock() ?? undefined,
      status: this.status,
      winner: this.winner,
    });
  }

  private emit(event: PlatformEvent): void {
    for (const cb of this.listeners) {
      cb(event);
    }
  }

  private updateLoadProgress(progress: Maia3LoadProgress): void {
    this.loadProgress = { ...progress };
    for (const cb of this.progressListeners) {
      cb({ ...progress });
    }
  }

  /* ==========================================================================
   * Worker Lifecycle & Request/Response Multiplexing
   * ======================================================================== */

  private ensureWorker(): Maia3WorkerLike {
    if (this.worker) return this.worker;

    let worker: Maia3WorkerLike;
    if (this.workerFactory) {
      worker = this.workerFactory();
    } else if (typeof Worker !== 'undefined') {
      worker = new Worker(new URL('./maia3.worker.ts', import.meta.url), {
        type: 'module',
      }) as unknown as Maia3WorkerLike;
    } else {
      throw new Error('Web Workers are not available in this environment');
    }

    worker.addEventListener('message', (event) => {
      if (this.worker !== worker) return;
      this.handleWorkerMessage(event.data);
    });
    worker.addEventListener('error', (event) => {
      const msg = event.message || 'Maia-3 worker crashed unexpectedly';
      this.handleWorkerCrash(worker, msg);
    });
    worker.addEventListener('messageerror', (event) => {
      const msg = event.message || 'Maia-3 worker message deserialization error';
      this.handleWorkerCrash(worker, msg);
    });

    this.worker = worker;
    return worker;
  }

  private handleWorkerCrash(crashedWorker: Maia3WorkerLike, message: string): void {
    if (this.worker === crashedWorker) {
      this.worker = null;
      this.loadedTier = null;
      this.loadedUrl = undefined;
    }

    try {
      crashedWorker.terminate();
    } catch {
      // Ignore worker termination errors
    }

    this.updateLoadProgress({
      ...this.loadProgress,
      status: 'error',
      provider: null,
      error: message,
    });

    this.rejectAllPending(new Error(message));
  }

  private handleWorkerMessage(msg: Maia3WorkerResponse): void {
    if (!msg || typeof msg !== 'object') return;

    if (msg.type === 'progress') {
      // A slow download that is still moving is not a hang: every progress message restarts the
      // load timeout.
      for (const pending of this.pendingRequests.values()) pending.keepAlive?.();
      this.updateLoadProgress(msg.progress);
      return;
    }

    if (msg.type === 'error') {
      const err = new Error(msg.message || 'Maia-3 worker error');
      if (msg.requestId !== undefined) {
        const pending = this.pendingRequests.get(msg.requestId);
        if (pending) {
          this.pendingRequests.delete(msg.requestId);
          pending.reject(err);
          return;
        }
      }
      this.emit({
        type: 'error',
        code: msg.code ?? 'MAIA3_WORKER_ERROR',
        message: err.message,
      });
      return;
    }

    if ('requestId' in msg) {
      const pending = this.pendingRequests.get(msg.requestId);
      if (pending) {
        this.pendingRequests.delete(msg.requestId);
        pending.resolve(msg);
      }
    }
  }

  private sendWorkerRequest<T>(
    worker: Maia3WorkerLike,
    request: Maia3WorkerRequest,
    timeoutMs?: number
  ): Promise<T> {
    const effectiveTimeoutMs =
      timeoutMs ?? (request.type === 'init' ? this.initTimeoutMs : this.predictTimeoutMs);

    return new Promise<T>((resolve, reject) => {
      let timer: ReturnType<typeof setTimeout> | null = null;
      const clearTimer = () => {
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
      };

      const startTimer = () => {
        clearTimer();
        if (!(effectiveTimeoutMs > 0 && Number.isFinite(effectiveTimeoutMs))) return;
        timer = setTimeout(() => {
          timer = null;
          if (!this.pendingRequests.has(request.requestId)) return;
          const timeoutMsg =
            request.type === 'init'
              ? `No progress for ${Math.round(effectiveTimeoutMs / 1000)}s. Check your connection and try again.`
              : `Maia-3 worker ${request.type} request timed out after ${effectiveTimeoutMs}ms`;
          this.handleWorkerCrash(worker, timeoutMsg);
        }, effectiveTimeoutMs);
      };

      this.pendingRequests.set(request.requestId, {
        keepAlive: request.type === 'init' ? startTimer : undefined,
        resolve: (value: unknown) => {
          clearTimer();
          resolve(value as T);
        },
        reject: (err: Error) => {
          clearTimer();
          reject(err);
        },
      });

      startTimer();

      try {
        worker.postMessage(request);
      } catch (err) {
        this.pendingRequests.delete(request.requestId);
        clearTimer();
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  private rejectAllPending(err: Error): void {
    for (const pending of this.pendingRequests.values()) {
      pending.reject(err);
    }
    this.pendingRequests.clear();
  }

  private async disposeWorker(): Promise<void> {
    const worker = this.worker;
    this.worker = null;
    this.loadedTier = null;
    this.loadedUrl = undefined;

    if (worker) {
      this.rejectAllPending(new Error('Maia-3 worker disposed'));
      try {
        worker.terminate();
      } catch {
        // Ignore worker termination errors
      }
    }

    const spec = MAIA3_MODELS[this.modelTier];
    this.updateLoadProgress({
      status: 'idle',
      percent: 0,
      loadedBytes: 0,
      totalBytes: spec.approxBytes,
      fromCache: false,
      modelTier: this.modelTier,
      provider: null,
    });
  }
}
