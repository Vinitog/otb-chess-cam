import {
  type GameClock,
  type GameStatus,
  type PlatformAdapter,
  type PlatformConnectOptions,
  type PlatformEvent,
  type PlatformEventCallback,
  type PlayerColor,
  type StartGameConfig,
  type TimeControlConfig,
} from '../types/index.ts';

/* ============================================================================
 * Constants & Defaults
 * ========================================================================== */

export const LICHESS_BASE_URL = 'https://lichess.org';

export const LICHESS_DEFAULT_SCOPES = [
  'board:play',
  'challenge:read',
  'challenge:write',
] as const;

export const LICHESS_RATE_LIMIT_COOLDOWN_MS = 60_000;

/**
 * Lichess Board API public seeks (`POST /api/board/seek`) only allow Rapid,
 * Classical, and Correspondence time controls. Lichess classifies speed by
 * `estimatedDuration = initialSeconds + 40 * incrementSeconds`:
 * - UltraBullet: < 29s
 * - Bullet: < 180s
 * - Blitz: 180s .. < 480s (3m .. < 8m)
 * - Rapid: 480s .. < 1500s (8m .. < 25m)
 * - Classical: >= 1500s (25m+)
 */
export const LICHESS_BOARD_SEEK_MIN_ESTIMATED_SECONDS = 480;

export const LICHESS_STARTING_FEN =
  'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

export const LICHESS_STORAGE_KEYS = {
  token: 'otb_chess_cam.lichess.token',
  pkceVerifier: 'otb_chess_cam.lichess.pkce_verifier',
  oauthState: 'otb_chess_cam.lichess.oauth_state',
  oauthClientId: 'otb_chess_cam.lichess.oauth_client_id',
  oauthRedirectUri: 'otb_chess_cam.lichess.oauth_redirect_uri',
} as const;

export const LICHESS_RECOMMENDED_TIME_CONTROLS: ReadonlyArray<{
  label: string;
  config: TimeControlConfig;
}> = [
  { label: '10+5 Rapid', config: { initialSeconds: 600, incrementSeconds: 5, rated: false } },
  { label: '15+10 Rapid', config: { initialSeconds: 900, incrementSeconds: 10, rated: false } },
  { label: '20+0 Rapid', config: { initialSeconds: 1200, incrementSeconds: 0, rated: false } },
  { label: '30+0 Classical', config: { initialSeconds: 1800, incrementSeconds: 0, rated: false } },
  { label: '30+20 Classical', config: { initialSeconds: 1800, incrementSeconds: 20, rated: false } },
];

const TERMINAL_GAME_STATUSES = new Set<GameStatus>([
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

const VALID_UCI_REGEX = /^[a-h][1-8][a-h][1-8][qrbn]?$/i;

/* ============================================================================
 * Public Types & Errors
 * ========================================================================== */

export type LichessSpeed = 'ultraBullet' | 'bullet' | 'blitz' | 'rapid' | 'classical';

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface LichessAdapterOptions {
  baseUrl?: string;
  fetchFn?: typeof fetch;
  storage?: StorageLike | null;
  now?: () => number;
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
  /** Automatically attach to board-compatible ongoing games reported by /api/stream/event. Default: true. */
  autoAttachOngoingGames?: boolean;
  /** Initial reconnect delay (ms) for dropped streams. Default: 1000. */
  reconnectBaseDelayMs?: number;
  /** Maximum reconnect delay (ms) for dropped streams. Default: 30000. */
  reconnectMaxDelayMs?: number;
}

export interface LichessAccountInfo {
  id: string;
  username: string;
  title?: string | null;
  url?: string;
  perfs?: Record<
    string,
    {
      games?: number;
      rating?: number;
      rd?: number;
      prog?: number;
      prov?: boolean;
    }
  >;
  playing?: string;
}

export interface LichessOAuthStartOptions {
  scopes?: readonly string[];
  /** If true and running in a browser with window.location, automatically navigate to the OAuth URL. Default: false. */
  redirect?: boolean;
}

export interface LichessOAuthStartResult {
  url: string;
  state: string;
  codeVerifier: string;
  codeChallenge: string;
}

export interface LichessOAuthTokenResult {
  accessToken: string;
  tokenType: string;
  expiresIn?: number;
}

export interface LichessPlayerInfo {
  id?: string;
  name?: string;
  title?: string | null;
  rating?: number;
  provisional?: boolean;
  aiLevel?: number;
}

export interface LichessOngoingGame {
  gameId: string;
  fullId?: string;
  color?: 'white' | 'black';
  fen?: string;
  hasMoved?: boolean;
  isMyTurn?: boolean;
  lastMove?: string;
  opponent?: {
    id?: string | null;
    username?: string;
    rating?: number;
    ai?: number;
  };
  perf?: string;
  rated?: boolean;
  secondsLeft?: number;
  source?: string;
  speed?: string;
  status?: { id?: number; name?: GameStatus };
  compat?: { bot?: boolean; board?: boolean };
}

export interface LichessChallengeInfo {
  id: string;
  url?: string;
  status?: string;
  challenger?: { id?: string; name?: string; rating?: number; title?: string | null };
  destUser?: { id?: string; name?: string; rating?: number; title?: string | null };
  variant?: { key?: string; name?: string };
  rated?: boolean;
  speed?: string;
  timeControl?: {
    type?: string;
    limit?: number;
    increment?: number;
    show?: string;
    daysPerTurn?: number;
  };
  color?: 'white' | 'black' | 'random';
  finalColor?: 'white' | 'black';
  perf?: { icon?: string; name?: string };
}

export interface LichessGameFullMessage {
  type: 'gameFull';
  id: string;
  rated?: boolean;
  variant?: { key: string; name: string; short?: string };
  clock?: { initial: number; increment: number };
  speed?: string;
  perf?: { name: string };
  createdAt?: number;
  white: LichessPlayerInfo;
  black: LichessPlayerInfo;
  initialFen: string;
  state: LichessGameStateMessage;
}

export interface LichessGameStateMessage {
  type: 'gameState';
  moves: string;
  wtime?: number;
  btime?: number;
  winc?: number;
  binc?: number;
  status: GameStatus;
  winner?: 'white' | 'black';
  wdraw?: boolean;
  bdraw?: boolean;
  wtakeback?: boolean;
  btakeback?: boolean;
}

export interface LichessChatLineMessage {
  type: 'chatLine';
  username: string;
  text: string;
  room: 'player' | 'spectator';
}

export interface LichessOpponentGoneMessage {
  type: 'opponentGone';
  gone: boolean;
  claimWinInSeconds?: number;
}

export type LichessGameStreamMessage =
  | LichessGameFullMessage
  | LichessGameStateMessage
  | LichessChatLineMessage
  | LichessOpponentGoneMessage;

export interface LichessEventStreamMessage {
  type:
    | 'gameStart'
    | 'gameFinish'
    | 'challenge'
    | 'challengeCanceled'
    | 'challengeDeclined';
  game?: LichessOngoingGame & { id?: string };
  challenge?: LichessChallengeInfo;
}

/**
 * Rich Lichess-specific events emitted in addition to the canonical `PlatformEvent` union.
 * Useful for Lichess UI panels (chat, seek progress, challenge inbox, opponent move notifications).
 */
export type LichessRichEvent =
  | {
      type: 'opponentMove';
      gameId: string;
      uci: string;
      moveIndex: number;
      moves: string[];
    }
  | {
      type: 'clockUpdate';
      gameId: string;
      clock: GameClock;
    }
  | {
      type: 'chatLine';
      gameId: string;
      username: string;
      text: string;
      room: 'player' | 'spectator';
    }
  | {
      type: 'status';
      status:
        | 'connecting'
        | 'connected'
        | 'reconnecting'
        | 'seeking'
        | 'seek_canceled'
        | 'challenge_sent'
        | 'in_game'
        | 'disconnected';
      message: string;
      gameId?: string;
      challengeId?: string;
    }
  | {
      type: 'challenge';
      challenge: LichessChallengeInfo;
    }
  | {
      type: 'challengeCanceled';
      challenge: LichessChallengeInfo;
    }
  | {
      type: 'challengeDeclined';
      challenge: LichessChallengeInfo;
    }
  | {
      type: 'rateLimited';
      retryAfterMs: number;
      untilMs: number;
    };

export type LichessRichEventCallback = (event: LichessRichEvent) => void;

export class LichessApiError extends Error {
  public readonly status: number;
  public readonly code: string;
  public readonly details?: unknown;

  constructor(message: string, status = 0, code = 'LICHESS_API_ERROR', details?: unknown) {
    super(message);
    this.name = 'LichessApiError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export class LichessRateLimitError extends LichessApiError {
  public readonly retryAfterMs: number;
  public readonly untilMs: number;

  constructor(retryAfterMs: number, untilMs: number, message?: string) {
    const secs = Math.ceil(retryAfterMs / 1000);
    super(
      message ?? `Lichess rate limit (HTTP 429) active. Wait ${secs}s before retrying.`,
      429,
      'RATE_LIMITED',
      { retryAfterMs, untilMs }
    );
    this.name = 'LichessRateLimitError';
    this.retryAfterMs = retryAfterMs;
    this.untilMs = untilMs;
  }
}

/* ============================================================================
 * Pure Utility Helpers (PKCE, Time Control Validation, NDJSON Streaming)
 * ========================================================================== */

const BASE64URL_ALPHABET =
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_';

/**
 * Pure isomorphic RFC 7636 Base64URL encoder (no padding).
 */
export function base64UrlEncode(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i]!;
    const hasB1 = i + 1 < bytes.length;
    const hasB2 = i + 2 < bytes.length;
    const b1 = hasB1 ? bytes[i + 1]! : 0;
    const b2 = hasB2 ? bytes[i + 2]! : 0;

    const triple = (b0 << 16) | (b1 << 8) | b2;
    out += BASE64URL_ALPHABET[(triple >> 18) & 0x3f];
    out += BASE64URL_ALPHABET[(triple >> 12) & 0x3f];
    if (hasB1) out += BASE64URL_ALPHABET[(triple >> 6) & 0x3f];
    if (hasB2) out += BASE64URL_ALPHABET[triple & 0x3f];
  }
  return out;
}

function getCrypto(): Crypto {
  if (
    typeof globalThis.crypto !== 'undefined' &&
    typeof globalThis.crypto.getRandomValues === 'function'
  ) {
    return globalThis.crypto;
  }
  throw new Error('Web Crypto API (crypto.getRandomValues / crypto.subtle) is unavailable.');
}

/**
 * Generate a cryptographically random PKCE code verifier (RFC 7636: 43..128 URL-safe chars).
 */
export function generateCodeVerifier(byteLength = 48): string {
  const safeBytes = Math.max(32, Math.min(96, byteLength));
  const random = new Uint8Array(safeBytes);
  getCrypto().getRandomValues(random);
  return base64UrlEncode(random);
}

/**
 * Compute the PKCE S256 code challenge: BASE64URL(SHA256(ASCII(verifier))).
 */
export async function generateCodeChallenge(codeVerifier: string): Promise<string> {
  const cryptoObj = getCrypto();
  if (!cryptoObj.subtle) {
    throw new Error('crypto.subtle is required for OAuth PKCE S256 challenge generation.');
  }
  const encoded = new TextEncoder().encode(codeVerifier);
  const digest = await cryptoObj.subtle.digest('SHA-256', encoded);
  return base64UrlEncode(new Uint8Array(digest));
}

/**
 * Generate a random OAuth CSRF state token.
 */
export function generateOAuthState(byteLength = 24): string {
  const random = new Uint8Array(byteLength);
  getCrypto().getRandomValues(random);
  return base64UrlEncode(random);
}

/**
 * Compute Lichess estimated game duration in seconds: `initial + 40 * increment`.
 */
export function estimateLichessDurationSeconds(tc: TimeControlConfig): number {
  return tc.initialSeconds + 40 * tc.incrementSeconds;
}

/**
 * Classify a time control using Lichess's official speed brackets.
 */
export function classifyLichessSpeed(tc: TimeControlConfig): LichessSpeed {
  const est = estimateLichessDurationSeconds(tc);
  if (est < 29) return 'ultraBullet';
  if (est < 180) return 'bullet';
  if (est < 480) return 'blitz';
  if (est < 1500) return 'rapid';
  return 'classical';
}

export interface SeekTimeControlValidation {
  valid: boolean;
  speed: LichessSpeed;
  estimatedSeconds: number;
  timeMinutes: number;
  incrementSeconds: number;
  error?: string;
}

/**
 * Validate a time control for Lichess Board API public seeks (`POST /api/board/seek`).
 * Enforces Rapid or Classical (`initial + 40 * increment >= 480s`) and converts
 * `initialSeconds` into minutes for the seek payload.
 */
export function validateBoardSeekTimeControl(
  tc: TimeControlConfig
): SeekTimeControlValidation {
  const speed = classifyLichessSpeed(tc);
  const estimatedSeconds = estimateLichessDurationSeconds(tc);
  const timeMinutes = tc.initialSeconds / 60;
  const incrementSeconds = tc.incrementSeconds;

  if (!Number.isFinite(tc.initialSeconds) || !Number.isFinite(tc.incrementSeconds)) {
    return {
      valid: false,
      speed,
      estimatedSeconds,
      timeMinutes,
      incrementSeconds,
      error: 'Time control values must be finite numbers.',
    };
  }

  if (tc.initialSeconds <= 0 || tc.incrementSeconds < 0) {
    return {
      valid: false,
      speed,
      estimatedSeconds,
      timeMinutes,
      incrementSeconds,
      error: 'Seek time control requires positive initial time and non-negative increment.',
    };
  }

  if (estimatedSeconds < LICHESS_BOARD_SEEK_MIN_ESTIMATED_SECONDS) {
    return {
      valid: false,
      speed,
      estimatedSeconds,
      timeMinutes,
      incrementSeconds,
      error:
        `Lichess Board API public seeks only allow Rapid, Classical, or Correspondence ` +
        `(initial + 40*increment >= 480s). Requested ${timeMinutes}+${incrementSeconds} is ${speed}. ` +
        `Use 10+5, 15+10, 20+0, or 30+0 for public seeks, or use AI / direct friend challenges for Blitz.`,
    };
  }

  return {
    valid: true,
    speed,
    estimatedSeconds,
    timeMinutes,
    incrementSeconds,
  };
}

/**
 * Format a numeric minute value cleanly for Lichess `POST /api/board/seek` `time` field.
 */
function formatMinutesParam(minutes: number): string {
  if (Number.isInteger(minutes)) return String(minutes);
  return String(Number(minutes.toFixed(4)));
}

/**
 * Parse an NDJSON (newline-delimited JSON) `ReadableStream<Uint8Array>`.
 * - Handles arbitrary chunk boundaries (JSON split across chunks, multi-byte UTF-8).
 * - Gracefully ignores empty/whitespace-only keepalive lines (`\n`, `\r\n`).
 * - Supports cancellation via `AbortSignal`.
 */
export async function* parseNdjsonStream<T = unknown>(
  stream: ReadableStream<Uint8Array>,
  options?: {
    signal?: AbortSignal;
    onMalformedLine?: (line: string, error: unknown) => void;
  }
): AsyncGenerator<T, void, void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const onAbort = () => {
    void reader.cancel().catch(() => {});
  };
  if (options?.signal) {
    if (options.signal.aborted) {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
      return;
    }
    options.signal.addEventListener('abort', onAbort, { once: true });
  }

  try {
    while (true) {
      if (options?.signal?.aborted) break;
      const { value, done } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;

      buffer += decoder.decode(value, { stream: true });

      let newlineIdx = buffer.indexOf('\n');
      while (newlineIdx !== -1) {
        const rawLine = buffer.slice(0, newlineIdx);
        buffer = buffer.slice(newlineIdx + 1);
        const trimmed = rawLine.trim();
        if (trimmed.length > 0) {
          try {
            yield JSON.parse(trimmed) as T;
          } catch (err) {
            options?.onMalformedLine?.(trimmed, err);
          }
        }
        newlineIdx = buffer.indexOf('\n');
      }
    }

    // Flush remaining decoder bytes and trailing line without newline
    buffer += decoder.decode();
    const trailing = buffer.trim();
    if (trailing.length > 0 && !options?.signal?.aborted) {
      try {
        yield JSON.parse(trailing) as T;
      } catch (err) {
        options?.onMalformedLine?.(trailing, err);
      }
    }
  } finally {
    if (options?.signal) {
      options.signal.removeEventListener('abort', onAbort);
    }
    try {
      await reader.cancel();
    } catch {
      // Ignore cancel errors on already-closed streams
    }
    try {
      reader.releaseLock();
    } catch {
      // Ignore release errors
    }
  }
}

function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function getDefaultStorage(): StorageLike | null {
  try {
    if (typeof globalThis.localStorage !== 'undefined') {
      return globalThis.localStorage;
    }
  } catch {
    // Restricted storage contexts
  }
  return null;
}

function normalizeFen(fen: string | undefined): string {
  if (!fen || fen === 'startpos') return LICHESS_STARTING_FEN;
  return fen;
}

function splitMoves(movesStr: string | undefined): string[] {
  if (!movesStr) return [];
  const trimmed = movesStr.trim();
  if (!trimmed) return [];
  return trimmed.split(/\s+/);
}

function mapLichessWinner(winner?: 'white' | 'black'): PlayerColor | undefined {
  if (winner === 'white') return 'w';
  if (winner === 'black') return 'b';
  return undefined;
}

function isAbortError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const name = (err as { name?: string }).name;
  return name === 'AbortError';
}

function parseRetryAfterMs(headers: Headers): number {
  const retryAfter = headers.get('Retry-After');
  if (!retryAfter) return LICHESS_RATE_LIMIT_COOLDOWN_MS;
  const numeric = Number(retryAfter);
  if (Number.isFinite(numeric) && numeric > 0) {
    return Math.max(LICHESS_RATE_LIMIT_COOLDOWN_MS, Math.ceil(numeric * 1000));
  }
  const dateMs = Date.parse(retryAfter);
  if (Number.isFinite(dateMs)) {
    const delta = dateMs - Date.now();
    return Math.max(LICHESS_RATE_LIMIT_COOLDOWN_MS, delta);
  }
  return LICHESS_RATE_LIMIT_COOLDOWN_MS;
}

/* ============================================================================
 * LichessPlatformAdapter
 * ========================================================================== */

interface ActiveGameContext {
  gameId: string;
  playerColor: PlayerColor;
  initialFen: string;
  moves: string[];
  status: GameStatus;
  clock?: GameClock;
  gameOverEmitted: boolean;
}

interface PendingGameStartWaiter {
  expectedChallengeId?: string;
  resolve: (gameId: string) => void;
  reject: (err: Error) => void;
}

/**
 * Official Lichess Board API adapter conforming to `PlatformAdapter`.
 *
 * Highlights:
 * - Supports OAuth 2.0 Authorization Code + PKCE (`board:play challenge:read challenge:write`)
 *   AND Personal Access Token (PAT) authentication.
 * - Maintains a single `/api/stream/event` stream opened BEFORE seeks/challenges,
 *   handling empty-line keepalives, reconnect backoff, and ongoing-game reconnection.
 * - Streams active games over `/api/board/game/stream/{gameId}` (`gameFull`, `gameState`,
 *   `chatLine`, `opponentGone`).
 * - Enforces unit conventions: `POST /api/board/seek` uses **minutes** for `time` (and Rapid/
 *   Classical/Correspondence validation, holding the HTTP stream open while seeking), whereas
 *   `/api/challenge/ai` and `/api/challenge/{username}` use **seconds** for `clock.limit`.
 * - Serializes finite move & action requests sequentially (1 at a time) and enforces a strict
 *   60-second cooldown on HTTP 429 responses.
 */
export class LichessPlatformAdapter implements PlatformAdapter {
  public readonly id = 'lichess';
  public readonly name = 'Lichess Board API';

  private readonly baseUrl: string;
  private readonly fetchFn: typeof fetch;
  private readonly storage: StorageLike | null;
  private readonly now: () => number;
  private readonly sleepFn: (ms: number, signal?: AbortSignal) => Promise<void>;
  private readonly autoAttachOngoingGames: boolean;
  private readonly reconnectBaseDelayMs: number;
  private readonly reconnectMaxDelayMs: number;

  private token: string | null = null;
  private accountInfo: LichessAccountInfo | null = null;

  private connected = false;
  private eventStreamController: AbortController | null = null;
  private eventStreamLoopPromise: Promise<void> | null = null;
  private eventStreamOpenPromise: Promise<void> | null = null;

  private activeGameId: string | null = null;
  private activeGame: ActiveGameContext | null = null;
  private gameStreamController: AbortController | null = null;
  private gameStreamLoopPromise: Promise<void> | null = null;

  private seekController: AbortController | null = null;
  private activeChallengeId: string | null = null;
  private pendingStartWaiter: PendingGameStartWaiter | null = null;

  private ongoingGames = new Map<string, LichessOngoingGame>();
  private incomingChallenges = new Map<string, LichessChallengeInfo>();
  private detachedGameIds = new Set<string>();

  private rateLimitedUntilMs = 0;
  private requestQueue: Promise<unknown> = Promise.resolve();

  private platformListeners = new Set<PlatformEventCallback>();
  private richListeners = new Set<LichessRichEventCallback>();

  constructor(options?: LichessAdapterOptions) {
    this.baseUrl = (options?.baseUrl ?? LICHESS_BASE_URL).replace(/\/+$/, '');
    this.fetchFn = options?.fetchFn ?? ((...args) => globalThis.fetch(...args));
    this.storage = options?.storage === undefined ? getDefaultStorage() : options.storage;
    this.now = options?.now ?? (() => Date.now());
    this.sleepFn = options?.sleep ?? defaultSleep;
    this.autoAttachOngoingGames = options?.autoAttachOngoingGames ?? true;
    this.reconnectBaseDelayMs = options?.reconnectBaseDelayMs ?? 1000;
    this.reconnectMaxDelayMs = options?.reconnectMaxDelayMs ?? 30_000;

    // Hydrate persisted token from storage if present
    const stored = this.storage?.getItem(LICHESS_STORAGE_KEYS.token);
    if (stored && stored.trim().length > 0) {
      this.token = stored.trim();
    }
  }

  /* ==========================================================================
   * Event Subscription
   * ======================================================================== */

  public onEvent(cb: PlatformEventCallback): () => void {
    this.platformListeners.add(cb);
    return () => {
      this.platformListeners.delete(cb);
    };
  }

  public onLichessEvent(cb: LichessRichEventCallback): () => void {
    this.richListeners.add(cb);
    return () => {
      this.richListeners.delete(cb);
    };
  }

  private emit(event: PlatformEvent): void {
    for (const cb of this.platformListeners) {
      try {
        cb(event);
      } catch {
        // Isolate subscriber exceptions from stream processing
      }
    }
  }

  private emitRich(event: LichessRichEvent): void {
    for (const cb of this.richListeners) {
      try {
        cb(event);
      } catch {
        // Isolate subscriber exceptions
      }
    }
  }

  /* ==========================================================================
   * Authentication (OAuth 2.0 + PKCE and Personal Access Token)
   * ======================================================================== */

  public isAuthenticated(): boolean {
    return Boolean(this.token && this.token.trim().length > 0);
  }

  public getToken(): string | null {
    return this.token;
  }

  public setPersonalToken(token: string | null): void {
    const trimmed = token?.trim() ?? '';
    if (trimmed.length === 0) {
      this.token = null;
      this.accountInfo = null;
      this.storage?.removeItem(LICHESS_STORAGE_KEYS.token);
      return;
    }
    if (this.token !== trimmed) {
      this.accountInfo = null;
    }
    this.token = trimmed;
    this.storage?.setItem(LICHESS_STORAGE_KEYS.token, trimmed);
  }

  /**
   * Initiate Lichess OAuth 2.0 Authorization Code + PKCE login.
   * Stores PKCE verifier, CSRF state, clientId, and redirectUri in storage and returns the authorize URL.
   */
  public async startOAuthLogin(
    clientId: string,
    redirectUri: string,
    options?: LichessOAuthStartOptions
  ): Promise<LichessOAuthStartResult> {
    if (!clientId.trim()) {
      throw new Error('OAuth clientId is required.');
    }
    if (!redirectUri.trim()) {
      throw new Error('OAuth redirectUri is required.');
    }

    const codeVerifier = generateCodeVerifier();
    const codeChallenge = await generateCodeChallenge(codeVerifier);
    const state = generateOAuthState();
    const scopes = options?.scopes ?? LICHESS_DEFAULT_SCOPES;

    this.storage?.setItem(LICHESS_STORAGE_KEYS.pkceVerifier, codeVerifier);
    this.storage?.setItem(LICHESS_STORAGE_KEYS.oauthState, state);
    this.storage?.setItem(LICHESS_STORAGE_KEYS.oauthClientId, clientId);
    this.storage?.setItem(LICHESS_STORAGE_KEYS.oauthRedirectUri, redirectUri);

    const params = new URLSearchParams({
      response_type: 'code',
      client_id: clientId,
      redirect_uri: redirectUri,
      scope: scopes.join(' '),
      code_challenge_method: 'S256',
      code_challenge: codeChallenge,
      state,
    });

    const url = `${this.baseUrl}/oauth?${params.toString()}`;

    if (options?.redirect && typeof window !== 'undefined' && window.location) {
      window.location.assign(url);
    }

    return { url, state, codeVerifier, codeChallenge };
  }

  /**
   * Complete Lichess OAuth 2.0 PKCE callback by validating `state` and exchanging `code` for an access token.
   */
  public async handleOAuthCallback(
    callbackUrl: string | URL,
    overrides?: { clientId?: string; redirectUri?: string; codeVerifier?: string }
  ): Promise<LichessOAuthTokenResult> {
    const parsed =
      typeof callbackUrl === 'string' ? new URL(callbackUrl) : callbackUrl;

    const oauthError = parsed.searchParams.get('error');
    if (oauthError) {
      const desc = parsed.searchParams.get('error_description') ?? oauthError;
      this.clearTransientOAuthStorage();
      const err = new LichessApiError(`Lichess OAuth failed: ${desc}`, 400, 'OAUTH_ERROR');
      this.emit({ type: 'error', message: err.message, code: err.code });
      throw err;
    }

    const code = parsed.searchParams.get('code');
    if (!code) {
      throw new LichessApiError('OAuth callback URL is missing "code" parameter.', 400, 'OAUTH_MISSING_CODE');
    }

    const returnedState = parsed.searchParams.get('state');
    const storedState = this.storage?.getItem(LICHESS_STORAGE_KEYS.oauthState);
    if (storedState && returnedState !== storedState) {
      this.clearTransientOAuthStorage();
      const err = new LichessApiError(
        'OAuth state mismatch (possible CSRF). Please retry login.',
        400,
        'OAUTH_STATE_MISMATCH'
      );
      this.emit({ type: 'error', message: err.message, code: err.code });
      throw err;
    }

    const codeVerifier =
      overrides?.codeVerifier ?? this.storage?.getItem(LICHESS_STORAGE_KEYS.pkceVerifier);
    const clientId =
      overrides?.clientId ?? this.storage?.getItem(LICHESS_STORAGE_KEYS.oauthClientId);
    const redirectUri =
      overrides?.redirectUri ??
      this.storage?.getItem(LICHESS_STORAGE_KEYS.oauthRedirectUri) ??
      `${parsed.origin}${parsed.pathname}`;

    if (!codeVerifier) {
      throw new LichessApiError(
        'Missing PKCE code_verifier in storage. Restart OAuth login.',
        400,
        'OAUTH_MISSING_VERIFIER'
      );
    }
    if (!clientId) {
      throw new LichessApiError(
        'Missing OAuth client_id in storage. Restart OAuth login.',
        400,
        'OAUTH_MISSING_CLIENT_ID'
      );
    }

    this.assertNotRateLimited();

    const body = new URLSearchParams({
      grant_type: 'authorization_code',
      code,
      code_verifier: codeVerifier,
      redirect_uri: redirectUri,
      client_id: clientId,
    });

    const response = await this.fetchFn(`${this.baseUrl}/api/token`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/x-www-form-urlencoded',
        Accept: 'application/json',
      },
      body: body.toString(),
    });

    if (response.status === 429) {
      throw this.handleRateLimitResponse(response);
    }

    if (!response.ok) {
      const errText = await this.safeReadErrorMessage(response);
      this.clearTransientOAuthStorage();
      const err = new LichessApiError(
        `Lichess token exchange failed (${response.status}): ${errText}`,
        response.status,
        'OAUTH_TOKEN_ERROR'
      );
      this.emit({ type: 'error', message: err.message, code: err.code });
      throw err;
    }

    const payload = (await response.json()) as {
      access_token?: string;
      token_type?: string;
      expires_in?: number;
    };

    if (!payload.access_token) {
      throw new LichessApiError('Lichess token response missing access_token.', 500, 'OAUTH_TOKEN_ERROR');
    }

    this.setPersonalToken(payload.access_token);
    this.clearTransientOAuthStorage();

    return {
      accessToken: payload.access_token,
      tokenType: payload.token_type ?? 'Bearer',
      expiresIn: payload.expires_in,
    };
  }

  private clearTransientOAuthStorage(): void {
    this.storage?.removeItem(LICHESS_STORAGE_KEYS.pkceVerifier);
    this.storage?.removeItem(LICHESS_STORAGE_KEYS.oauthState);
    this.storage?.removeItem(LICHESS_STORAGE_KEYS.oauthClientId);
    this.storage?.removeItem(LICHESS_STORAGE_KEYS.oauthRedirectUri);
  }

  /**
   * Fetch authenticated Lichess account details (`GET /api/account`).
   */
  public async getAccountInfo(forceRefresh = false): Promise<LichessAccountInfo> {
    this.requireToken();
    if (this.accountInfo && !forceRefresh) {
      return this.accountInfo;
    }

    const data = await this.enqueueRequest(async () => {
      const res = await this.authorizedFetch('/api/account', {
        method: 'GET',
        headers: { Accept: 'application/json' },
      });
      return (await res.json()) as LichessAccountInfo;
    });

    if (data.title === 'BOT') {
      const msg =
        'Lichess Board API does not support BOT-flagged accounts. Please sign in with a standard human account.';
      this.emit({ type: 'error', message: msg, code: 'BOT_ACCOUNT_UNSUPPORTED' });
    }

    this.accountInfo = data;
    return data;
  }

  /**
   * Disconnect streams and clear stored credentials (optionally revoking the OAuth token).
   */
  public async logout(revokeRemoteToken = false): Promise<void> {
    const tokenToRevoke = this.token;
    await this.disconnect();
    if (revokeRemoteToken && tokenToRevoke) {
      try {
        await this.fetchFn(`${this.baseUrl}/api/token`, {
          method: 'DELETE',
          headers: { Authorization: `Bearer ${tokenToRevoke}` },
        });
      } catch {
        // Best-effort revocation
      }
    }
    this.setPersonalToken(null);
    this.clearTransientOAuthStorage();
  }

  /* ==========================================================================
   * Rate Limiting (Strict 60s HTTP 429 Cooldown)
   * ======================================================================== */

  public getRateLimitRemainingMs(): number {
    return Math.max(0, this.rateLimitedUntilMs - this.now());
  }

  public isRateLimited(): boolean {
    return this.getRateLimitRemainingMs() > 0;
  }

  private assertNotRateLimited(): void {
    const remaining = this.getRateLimitRemainingMs();
    if (remaining > 0) {
      const err = new LichessRateLimitError(remaining, this.rateLimitedUntilMs);
      this.emit({ type: 'error', message: err.message, code: err.code });
      throw err;
    }
  }

  private handleRateLimitResponse(response: Response): LichessRateLimitError {
    const cooldownMs = parseRetryAfterMs(response.headers);
    const untilMs = this.now() + cooldownMs;
    this.rateLimitedUntilMs = Math.max(this.rateLimitedUntilMs, untilMs);

    const err = new LichessRateLimitError(
      this.rateLimitedUntilMs - this.now(),
      this.rateLimitedUntilMs
    );
    this.emit({ type: 'error', message: err.message, code: err.code });
    this.emitRich({
      type: 'rateLimited',
      retryAfterMs: err.retryAfterMs,
      untilMs: this.rateLimitedUntilMs,
    });
    return err;
  }

  /* ==========================================================================
   * Connection Lifecycle & Single /api/stream/event Stream
   * ======================================================================== */

  public isConnected(): boolean {
    return this.connected;
  }

  public getOngoingGames(): LichessOngoingGame[] {
    return Array.from(this.ongoingGames.values());
  }

  public getIncomingChallenges(): LichessChallengeInfo[] {
    return Array.from(this.incomingChallenges.values());
  }

  public getActiveGameId(): string | null {
    return this.activeGameId;
  }

  /**
   * Connect to Lichess: verifies account info and opens the single `/api/stream/event` NDJSON stream.
   */
  public async connect(options?: PlatformConnectOptions): Promise<void> {
    if (options?.token) {
      this.setPersonalToken(options.token);
    }
    this.requireToken();

    if (this.connected && this.eventStreamController && !this.eventStreamController.signal.aborted) {
      if (this.eventStreamOpenPromise) {
        await this.eventStreamOpenPromise;
      }
      return;
    }

    this.emitRich({
      type: 'status',
      status: 'connecting',
      message: 'Connecting to Lichess Board API...',
    });

    const account = await this.getAccountInfo();

    // Enforce single active /api/stream/event per token
    this.closeEventStream();
    this.connected = true;

    await this.startEventStream();

    this.emit({ type: 'connected', username: account.username });
    this.emitRich({
      type: 'status',
      status: 'connected',
      message: `Connected to Lichess as ${account.username}`,
    });
  }

  public async disconnect(): Promise<void> {
    const wasConnected = this.connected;
    this.connected = false;

    this.cancelSeek();
    if (this.pendingStartWaiter) {
      this.pendingStartWaiter.reject(new LichessApiError('Disconnected from Lichess.', 0, 'DISCONNECTED'));
      this.pendingStartWaiter = null;
    }

    this.closeGameStream();
    this.closeEventStream();

    const loops: Promise<void>[] = [];
    if (this.eventStreamLoopPromise) loops.push(this.eventStreamLoopPromise);
    if (this.gameStreamLoopPromise) loops.push(this.gameStreamLoopPromise);
    await Promise.allSettled(loops);

    this.eventStreamLoopPromise = null;
    this.eventStreamOpenPromise = null;
    this.gameStreamLoopPromise = null;
    this.activeGameId = null;
    this.activeGame = null;
    this.activeChallengeId = null;
    this.detachedGameIds.clear();

    if (wasConnected) {
      this.emit({ type: 'disconnected', reason: 'Disconnected by user' });
      this.emitRich({
        type: 'status',
        status: 'disconnected',
        message: 'Disconnected from Lichess',
      });
    }
  }

  private closeEventStream(): void {
    if (this.eventStreamController) {
      this.eventStreamController.abort();
      this.eventStreamController = null;
    }
  }

  private closeGameStream(): void {
    if (this.gameStreamController) {
      this.gameStreamController.abort();
      this.gameStreamController = null;
    }
  }

  /**
   * Open the single `/api/stream/event` stream and resolve once the initial HTTP 200 stream is established.
   * Continues running in the background with exponential reconnect backoff.
   */
  private startEventStream(): Promise<void> {
    this.closeEventStream();
    const controller = new AbortController();
    this.eventStreamController = controller;

    let resolveInitialOpen!: () => void;
    let rejectInitialOpen!: (err: unknown) => void;
    let initialSettled = false;

    const openPromise = new Promise<void>((resolve, reject) => {
      resolveInitialOpen = resolve;
      rejectInitialOpen = reject;
    });
    this.eventStreamOpenPromise = openPromise;

    const settleInitial = (err?: unknown) => {
      if (initialSettled) return;
      initialSettled = true;
      if (err) rejectInitialOpen(err);
      else resolveInitialOpen();
    };

    const runLoop = async () => {
      let attempt = 0;

      while (this.connected && !controller.signal.aborted) {
        try {
          if (this.isRateLimited()) {
            const waitMs = this.getRateLimitRemainingMs();
            if (!initialSettled) {
              const err = new LichessRateLimitError(waitMs, this.rateLimitedUntilMs);
              this.emit({ type: 'error', message: err.message, code: err.code });
              settleInitial(err);
              return;
            }
            await this.sleepFn(waitMs, controller.signal);
            continue;
          }

          const response = await this.fetchFn(`${this.baseUrl}/api/stream/event`, {
            method: 'GET',
            headers: {
              Authorization: `Bearer ${this.requireToken()}`,
              Accept: 'application/x-ndjson',
            },
            signal: controller.signal,
          });

          if (response.status === 429) {
            const rlErr = this.handleRateLimitResponse(response);
            if (!initialSettled) {
              settleInitial(rlErr);
              return;
            }
            await this.sleepFn(rlErr.retryAfterMs, controller.signal);
            continue;
          }

          if (response.status === 401 || response.status === 403) {
            const msg = await this.safeReadErrorMessage(response);
            const authErr = new LichessApiError(
              `Lichess authentication failed (${response.status}): ${msg}`,
              response.status,
              'AUTH_FAILED'
            );
            this.emit({ type: 'error', message: authErr.message, code: authErr.code });
            this.connected = false;
            settleInitial(authErr);
            return;
          }

          if (!response.ok || !response.body) {
            const msg = await this.safeReadErrorMessage(response);
            throw new LichessApiError(
              `Lichess event stream failed (${response.status}): ${msg}`,
              response.status,
              'EVENT_STREAM_ERROR'
            );
          }

          attempt = 0;
          settleInitial();

          for await (const msg of parseNdjsonStream<LichessEventStreamMessage>(response.body, {
            signal: controller.signal,
          })) {
            this.handleEventStreamMessage(msg);
          }

          // Stream ended cleanly on server side; reconnect if still connected
          if (!this.connected || controller.signal.aborted) break;
        } catch (err) {
          if (controller.signal.aborted || isAbortError(err) || !this.connected) {
            settleInitial(err);
            break;
          }
          if (!initialSettled) {
            const apiErr =
              err instanceof Error
                ? err
                : new LichessApiError(String(err), 0, 'EVENT_STREAM_ERROR');
            this.emit({ type: 'error', message: apiErr.message, code: 'EVENT_STREAM_ERROR' });
            settleInitial(apiErr);
            return;
          }
          this.emit({
            type: 'error',
            message: `Lichess event stream interrupted: ${err instanceof Error ? err.message : String(err)}`,
            code: 'EVENT_STREAM_RECONNECTING',
          });
        }

        if (!this.connected || controller.signal.aborted) break;

        attempt += 1;
        const backoffMs = Math.min(
          this.reconnectMaxDelayMs,
          this.reconnectBaseDelayMs * Math.pow(2, Math.min(attempt - 1, 6))
        );
        const waitMs = Math.max(backoffMs, this.getRateLimitRemainingMs());

        this.emitRich({
          type: 'status',
          status: 'reconnecting',
          message: `Reconnecting to Lichess event stream in ${Math.ceil(waitMs / 1000)}s...`,
        });

        try {
          await this.sleepFn(waitMs, controller.signal);
        } catch {
          break;
        }
      }
    };

    this.eventStreamLoopPromise = runLoop();
    return openPromise;
  }

  private handleEventStreamMessage(msg: LichessEventStreamMessage): void {
    switch (msg.type) {
      case 'gameStart': {
        const rawGame = msg.game;
        if (!rawGame) return;
        const gameId = rawGame.gameId ?? rawGame.id;
        if (!gameId) return;

        const normalized: LichessOngoingGame = { ...rawGame, gameId };
        this.ongoingGames.set(gameId, normalized);

        // Board API compatibility check
        if (normalized.compat && normalized.compat.board === false) {
          this.emit({
            type: 'error',
            message: `Ongoing game ${gameId} is not compatible with Lichess Board API (e.g. Bullet/Blitz tournament).`,
            code: 'GAME_NOT_BOARD_COMPATIBLE',
          });
          return;
        }

        // If we were waiting for a seek or direct challenge to start, resolve it!
        if (this.pendingStartWaiter) {
          const waiter = this.pendingStartWaiter;
          if (!waiter.expectedChallengeId || waiter.expectedChallengeId === gameId) {
            this.pendingStartWaiter = null;
            this.activeChallengeId = null;
            this.abortActiveSeekStream();
            this.openGameStream(gameId);
            waiter.resolve(gameId);
            return;
          }
        }

        // Auto-reconnect to an already-active ongoing game from /api/stream/event snapshot
        if (
          this.autoAttachOngoingGames &&
          !this.detachedGameIds.has(gameId) &&
          (!this.activeGameId || this.activeGame?.gameOverEmitted)
        ) {
          this.openGameStream(gameId);
        }
        break;
      }

      case 'gameFinish': {
        const rawGame = msg.game;
        const gameId = rawGame?.gameId ?? rawGame?.id;
        if (gameId) {
          this.ongoingGames.delete(gameId);
          this.detachedGameIds.delete(gameId);
          if (
            this.activeGame &&
            this.activeGame.gameId === gameId &&
            !this.activeGame.gameOverEmitted
          ) {
            const status: GameStatus = rawGame?.status?.name ?? 'unknownFinish';
            this.activeGame.gameOverEmitted = true;
            this.activeGame.status = status;
            this.emit({
              type: 'gameOver',
              gameId,
              status,
              reason: status,
            });
          }
        }
        break;
      }

      case 'challenge': {
        if (msg.challenge?.id) {
          this.incomingChallenges.set(msg.challenge.id, msg.challenge);
          this.emitRich({ type: 'challenge', challenge: msg.challenge });
        }
        break;
      }

      case 'challengeCanceled': {
        if (msg.challenge?.id) {
          this.incomingChallenges.delete(msg.challenge.id);
          this.emitRich({ type: 'challengeCanceled', challenge: msg.challenge });
          if (
            this.pendingStartWaiter &&
            this.pendingStartWaiter.expectedChallengeId === msg.challenge.id
          ) {
            const waiter = this.pendingStartWaiter;
            this.pendingStartWaiter = null;
            this.activeChallengeId = null;
            waiter.reject(
              new LichessApiError('Challenge was canceled.', 0, 'CHALLENGE_CANCELED')
            );
          }
        }
        break;
      }

      case 'challengeDeclined': {
        if (msg.challenge?.id) {
          this.incomingChallenges.delete(msg.challenge.id);
          this.emitRich({ type: 'challengeDeclined', challenge: msg.challenge });
          const reason = `Challenge ${msg.challenge.id} was declined.`;
          this.emit({ type: 'error', message: reason, code: 'CHALLENGE_DECLINED' });
          if (
            this.pendingStartWaiter &&
            this.pendingStartWaiter.expectedChallengeId === msg.challenge.id
          ) {
            const waiter = this.pendingStartWaiter;
            this.pendingStartWaiter = null;
            this.activeChallengeId = null;
            waiter.reject(new LichessApiError(reason, 0, 'CHALLENGE_DECLINED'));
          }
        }
        break;
      }
    }
  }

  /* ==========================================================================
   * Game Stream (/api/board/game/stream/{gameId})
   * ======================================================================== */

  /**
   * Reconnect to an already-active ongoing game reported in `/api/stream/event` snapshot
   * (or attach directly by known `gameId`).
   */
  public async reconnectToOngoingGame(gameId?: string): Promise<{ gameId: string }> {
    if (!this.connected) {
      await this.connect();
    }

    let targetId = gameId;
    if (!targetId) {
      const boardCompatible = Array.from(this.ongoingGames.values()).find(
        (g) => g.compat?.board !== false
      );
      if (!boardCompatible) {
        throw new LichessApiError(
          'No active Board-API-compatible ongoing game found in Lichess event stream.',
          404,
          'NO_ONGOING_GAME'
        );
      }
      targetId = boardCompatible.gameId;
    }

    this.openGameStream(targetId);
    return { gameId: targetId };
  }

  /**
   * Detach from the currently streamed game (e.g. when returning to the Home screen)
   * without resigning/aborting the online game or disconnecting `/api/stream/event`.
   * The game remains in `getOngoingGames()` and can be resumed via `reconnectToOngoingGame()`.
   */
  public detachGame(): void {
    if (this.activeGameId) {
      this.detachedGameIds.add(this.activeGameId);
    }
    this.closeGameStream();
    this.cancelSeek();
    this.activeGameId = null;
    this.activeGame = null;
    this.gameStreamLoopPromise = null;
  }

  /**
   * Open the NDJSON stream for a specific Board API game.
   * Safe to call multiple times for the same gameId (deduped).
   */
  public openGameStream(gameId: string): void {
    this.detachedGameIds.delete(gameId);
    if (
      this.activeGameId === gameId &&
      this.gameStreamController &&
      !this.gameStreamController.signal.aborted
    ) {
      return;
    }

    this.closeGameStream();
    this.activeGameId = gameId;
    this.activeGame = null;

    const controller = new AbortController();
    this.gameStreamController = controller;

    this.emitRich({
      type: 'status',
      status: 'in_game',
      gameId,
      message: `Connected to Lichess game ${gameId}`,
    });

    const runGameLoop = async () => {
      let attempt = 0;

      while (
        this.connected &&
        this.activeGameId === gameId &&
        !controller.signal.aborted
      ) {
        try {
          if (this.isRateLimited()) {
            await this.sleepFn(this.getRateLimitRemainingMs(), controller.signal);
            continue;
          }

          const response = await this.fetchFn(
            `${this.baseUrl}/api/board/game/stream/${encodeURIComponent(gameId)}`,
            {
              method: 'GET',
              headers: {
                Authorization: `Bearer ${this.requireToken()}`,
                Accept: 'application/x-ndjson',
              },
              signal: controller.signal,
            }
          );

          if (response.status === 429) {
            const rlErr = this.handleRateLimitResponse(response);
            await this.sleepFn(rlErr.retryAfterMs, controller.signal);
            continue;
          }

          if (!response.ok || !response.body) {
            const msg = await this.safeReadErrorMessage(response);
            const err = new LichessApiError(
              `Game stream ${gameId} failed (${response.status}): ${msg}`,
              response.status,
              'GAME_STREAM_ERROR'
            );
            this.emit({ type: 'error', message: err.message, code: err.code });
            // Fatal 4xx errors should not spin forever
            if (response.status >= 400 && response.status < 500) {
              return;
            }
            throw err;
          }

          attempt = 0;

          for await (const msg of parseNdjsonStream<LichessGameStreamMessage>(response.body, {
            signal: controller.signal,
          })) {
            if (controller.signal.aborted || this.activeGameId !== gameId) {
              return;
            }
            this.handleGameStreamMessage(gameId, msg);
            if (this.activeGame?.gameOverEmitted) {
              return;
            }
          }

          // Stream closed naturally; stop if game is already finished
          if (this.activeGame?.gameOverEmitted) {
            return;
          }
          if (!this.connected || controller.signal.aborted || this.activeGameId !== gameId) {
            return;
          }
        } catch (err) {
          if (
            controller.signal.aborted ||
            isAbortError(err) ||
            !this.connected ||
            this.activeGameId !== gameId
          ) {
            return;
          }
          this.emit({
            type: 'error',
            message: `Game stream ${gameId} interrupted: ${err instanceof Error ? err.message : String(err)}`,
            code: 'GAME_STREAM_RECONNECTING',
          });
        }

        if (
          !this.connected ||
          controller.signal.aborted ||
          this.activeGameId !== gameId ||
          this.activeGame?.gameOverEmitted
        ) {
          return;
        }

        attempt += 1;
        const backoffMs = Math.min(
          this.reconnectMaxDelayMs,
          this.reconnectBaseDelayMs * Math.pow(2, Math.min(attempt - 1, 6))
        );
        const waitMs = Math.max(backoffMs, this.getRateLimitRemainingMs());

        try {
          await this.sleepFn(waitMs, controller.signal);
        } catch {
          return;
        }
      }
    };

    this.gameStreamLoopPromise = runGameLoop();
  }

  private handleGameStreamMessage(gameId: string, msg: LichessGameStreamMessage): void {
    switch (msg.type) {
      case 'gameFull': {
        const playerColor = this.resolvePlayerColor(gameId, msg);
        const opponent = playerColor === 'w' ? msg.black : msg.white;
        const opponentName =
          opponent.name ??
          opponent.id ??
          (opponent.aiLevel !== undefined ? `Stockfish Level ${opponent.aiLevel}` : 'Opponent');
        const initialFen = normalizeFen(msg.initialFen);
        const moves = splitMoves(msg.state.moves);
        const clock = this.extractClock(msg.state, msg.clock?.increment);
        const status = msg.state.status;
        const winner = mapLichessWinner(msg.state.winner);
        const isTerminal = TERMINAL_GAME_STATUSES.has(status);

        this.activeGame = {
          gameId,
          playerColor,
          initialFen,
          moves,
          status,
          clock,
          gameOverEmitted: isTerminal,
        };

        this.emit({
          type: 'gameStart',
          gameId,
          playerColor,
          initialFen,
          opponentName,
          opponentRating: opponent.rating,
          clock,
          moves,
        });

        if (clock) {
          this.emitRich({ type: 'clockUpdate', gameId, clock });
        }

        if (isTerminal) {
          this.emit({
            type: 'gameOver',
            gameId,
            status,
            winner,
            reason: status,
          });
        }
        break;
      }

      case 'gameState': {
        const moves = splitMoves(msg.moves);
        const clock = this.extractClock(msg, this.activeGame?.clock?.wincMs);
        const winner = mapLichessWinner(msg.winner);
        const drawOfferBy: PlayerColor | null = msg.wdraw ? 'w' : msg.bdraw ? 'b' : null;
        const takebackOfferBy: PlayerColor | null = msg.wtakeback
          ? 'w'
          : msg.btakeback
            ? 'b'
            : null;

        // Detect newly played opponent moves and emit rich opponentMove events
        if (this.activeGame) {
          const prevCount = this.activeGame.moves.length;
          const initialTurn: PlayerColor =
            this.activeGame.initialFen.split(' ')[1] === 'b' ? 'b' : 'w';

          for (let i = prevCount; i < moves.length; i++) {
            const moverColor: PlayerColor =
              i % 2 === 0 ? initialTurn : initialTurn === 'w' ? 'b' : 'w';
            if (moverColor !== this.activeGame.playerColor) {
              this.emitRich({
                type: 'opponentMove',
                gameId,
                uci: moves[i]!,
                moveIndex: i,
                moves,
              });
            }
          }

          this.activeGame.moves = moves;
          this.activeGame.status = msg.status;
          if (clock) this.activeGame.clock = clock;
        }

        this.emit({
          type: 'gameState',
          gameId,
          moves,
          clock,
          status: msg.status,
          winner,
          drawOfferBy,
          takebackOfferBy,
        });

        if (clock) {
          this.emitRich({ type: 'clockUpdate', gameId, clock });
        }

        if (TERMINAL_GAME_STATUSES.has(msg.status)) {
          const alreadyEmitted = this.activeGame?.gameOverEmitted ?? false;
          if (this.activeGame) this.activeGame.gameOverEmitted = true;
          if (!alreadyEmitted) {
            this.emit({
              type: 'gameOver',
              gameId,
              status: msg.status,
              winner,
              reason: msg.status,
            });
          }
        }
        break;
      }

      case 'chatLine': {
        this.emitRich({
          type: 'chatLine',
          gameId,
          username: msg.username,
          text: msg.text,
          room: msg.room,
        });
        break;
      }

      case 'opponentGone': {
        this.emit({
          type: 'opponentGone',
          gameId,
          gone: msg.gone,
          claimWinInSeconds: msg.claimWinInSeconds,
        });
        break;
      }
    }
  }

  private resolvePlayerColor(gameId: string, msg: LichessGameFullMessage): PlayerColor {
    const myId = this.accountInfo?.id?.toLowerCase();
    const myName = this.accountInfo?.username?.toLowerCase();

    const whiteId = msg.white.id?.toLowerCase();
    const whiteName = msg.white.name?.toLowerCase();
    const blackId = msg.black.id?.toLowerCase();
    const blackName = msg.black.name?.toLowerCase();

    if (myId && whiteId === myId) return 'w';
    if (myId && blackId === myId) return 'b';
    if (myName && whiteName === myName) return 'w';
    if (myName && blackName === myName) return 'b';

    const ongoing = this.ongoingGames.get(gameId);
    if (ongoing?.color === 'black') return 'b';
    if (ongoing?.color === 'white') return 'w';

    if (msg.white.aiLevel !== undefined && msg.black.aiLevel === undefined) return 'b';
    return 'w';
  }

  private extractClock(
    state: LichessGameStateMessage,
    fallbackIncMs?: number
  ): GameClock | undefined {
    if (state.wtime === undefined || state.btime === undefined) return undefined;
    return {
      wtimeMs: state.wtime,
      btimeMs: state.btime,
      wincMs: state.winc ?? fallbackIncMs,
      bincMs: state.binc ?? fallbackIncMs,
    };
  }

  /* ==========================================================================
   * Game Creation (Public Seek, Lichess AI, Direct Friend Challenge)
   * ======================================================================== */

  /**
   * Start a new Lichess game via public seek, Lichess Stockfish AI, or direct friend challenge.
   * Ensures `/api/stream/event` is open BEFORE issuing seeks or challenges so `gameStart` is never missed.
   */
  public async startGame(config: StartGameConfig): Promise<{ gameId: string }> {
    if (config.mode === 'local') {
      throw new LichessApiError(
        'LichessPlatformAdapter does not run local offline games. Use mode "ai" for Lichess Stockfish or Maia3PlatformAdapter for local play.',
        400,
        'UNSUPPORTED_MODE'
      );
    }

    // Ensure /api/stream/event is open BEFORE creating seeks or challenges!
    if (!this.connected || !this.eventStreamController || this.eventStreamController.signal.aborted) {
      await this.connect();
    } else if (this.eventStreamOpenPromise) {
      await this.eventStreamOpenPromise;
    }

    switch (config.mode) {
      case 'seek':
        return this.startPublicSeek(config);
      case 'ai':
        return this.startAiChallenge(config);
      case 'challenge':
        return this.startFriendChallenge(config);
    }
  }

  /**
   * Cancel an active real-time public seek by aborting its open HTTP stream.
   */
  public cancelSeek(): void {
    const hadSeek = this.seekController !== null;
    this.abortActiveSeekStream();

    if (this.pendingStartWaiter && !this.pendingStartWaiter.expectedChallengeId) {
      const waiter = this.pendingStartWaiter;
      this.pendingStartWaiter = null;
      waiter.reject(new LichessApiError('Seek canceled by user.', 0, 'SEEK_CANCELED'));
    }

    if (hadSeek) {
      this.emitRich({
        type: 'status',
        status: 'seek_canceled',
        message: 'Public seek canceled.',
      });
    }
  }

  private abortActiveSeekStream(): void {
    if (this.seekController) {
      this.seekController.abort();
      this.seekController = null;
    }
  }

  private async startPublicSeek(config: StartGameConfig): Promise<{ gameId: string }> {
    this.assertNotRateLimited();

    const params = new URLSearchParams();
    params.set('rated', String(Boolean(config.timeControl?.rated)));
    params.set('variant', 'standard');
    params.set('color', config.color ?? 'random');

    let isCorrespondence = false;
    if (config.timeControl) {
      const validation = validateBoardSeekTimeControl(config.timeControl);
      if (!validation.valid) {
        const err = new LichessApiError(
          validation.error ?? 'Invalid Board API seek time control.',
          400,
          'INVALID_SEEK_TIME_CONTROL'
        );
        this.emit({ type: 'error', message: err.message, code: err.code });
        throw err;
      }
      // CRITICAL Lichess unit rule: /api/board/seek takes `time` in MINUTES and `increment` in SECONDS!
      params.set('time', formatMinutesParam(validation.timeMinutes));
      params.set('increment', String(Math.round(validation.incrementSeconds)));
    } else {
      // Correspondence seek when timeControl is omitted
      isCorrespondence = true;
      params.set('days', '3');
    }

    // Cancel any previous seek before opening a new one
    this.abortActiveSeekStream();
    const seekController = new AbortController();
    this.seekController = seekController;

    const gameIdPromise = new Promise<string>((resolve, reject) => {
      if (this.pendingStartWaiter) {
        this.pendingStartWaiter.reject(
          new LichessApiError('Superseded by a new game request.', 0, 'SUPERSEDED')
        );
      }
      this.pendingStartWaiter = { resolve, reject };
    });

    this.emitRich({
      type: 'status',
      status: 'seeking',
      message: isCorrespondence
        ? 'Creating Lichess correspondence seek (3 days/move)...'
        : `Seeking Lichess opponent (${params.get('time')}+${params.get('increment')})...`,
    });

    // Launch POST /api/board/seek — keep the HTTP stream open while seeking!
    const seekRequestPromise = (async () => {
      try {
        const response = await this.fetchFn(`${this.baseUrl}/api/board/seek`, {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${this.requireToken()}`,
            'Content-Type': 'application/x-www-form-urlencoded',
          },
          body: params.toString(),
          signal: seekController.signal,
        });

        if (response.status === 429) {
          throw this.handleRateLimitResponse(response);
        }

        if (!response.ok) {
          const msg = await this.safeReadErrorMessage(response);
          const err = new LichessApiError(
            `Lichess seek failed (${response.status}): ${msg}`,
            response.status,
            'SEEK_FAILED'
          );
          this.emit({ type: 'error', message: err.message, code: err.code });
          throw err;
        }

        // Hold stream open by reading keepalive chunks until matched or aborted
        if (response.body) {
          const reader = response.body.getReader();
          try {
            while (!seekController.signal.aborted) {
              const { done } = await reader.read();
              if (done) break;
            }
          } catch (readErr) {
            if (!seekController.signal.aborted && !isAbortError(readErr)) {
              throw readErr;
            }
          } finally {
            try {
              reader.releaseLock();
            } catch {
              // Ignore
            }
          }
        }
      } catch (err) {
        if (seekController.signal.aborted || isAbortError(err)) {
          return;
        }
        if (this.pendingStartWaiter && !this.pendingStartWaiter.expectedChallengeId) {
          const waiter = this.pendingStartWaiter;
          this.pendingStartWaiter = null;
          waiter.reject(
            err instanceof Error ? err : new LichessApiError(String(err), 0, 'SEEK_FAILED')
          );
        }
      } finally {
        if (this.seekController === seekController) {
          this.seekController = null;
        }
      }
    })();

    // Prevent unhandled rejection if gameIdPromise settles first
    void seekRequestPromise.catch(() => {});

    const gameId = await gameIdPromise;
    return { gameId };
  }

  private async startAiChallenge(config: StartGameConfig): Promise<{ gameId: string }> {
    const level = config.aiLevel ?? 3;
    if (!Number.isInteger(level) || level < 1 || level > 8) {
      const err = new LichessApiError(
        `Lichess AI level must be an integer between 1 and 8 (received ${level}).`,
        400,
        'INVALID_AI_LEVEL'
      );
      this.emit({ type: 'error', message: err.message, code: err.code });
      throw err;
    }

    const params = new URLSearchParams();
    params.set('level', String(level));
    params.set('color', config.color ?? 'random');

    if (config.timeControl) {
      // CRITICAL Lichess unit rule: /api/challenge/ai uses SECONDS for clock.limit!
      params.set('clock.limit', String(Math.round(config.timeControl.initialSeconds)));
      params.set('clock.increment', String(Math.round(config.timeControl.incrementSeconds)));
    }
    if (config.initialFen && config.initialFen !== 'startpos') {
      params.set('fen', config.initialFen);
    }

    const data = await this.enqueueRequest(async () => {
      const res = await this.authorizedFetch('/api/challenge/ai', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/x-www-form-urlencoded',
          Accept: 'application/json',
        },
        body: params.toString(),
      });
      return (await res.json()) as { id?: string; fullId?: string };
    });

    const gameId = data.id;
    if (!gameId) {
      throw new LichessApiError('Lichess AI challenge response missing game id.', 500, 'AI_CHALLENGE_ERROR');
    }

    this.openGameStream(gameId);
    return { gameId };
  }

  private async startFriendChallenge(config: StartGameConfig): Promise<{ gameId: string }> {
    const username = config.opponentUsername?.trim();
    if (!username) {
      const err = new LichessApiError(
        'opponentUsername is required when mode is "challenge".',
        400,
        'MISSING_OPPONENT_USERNAME'
      );
      this.emit({ type: 'error', message: err.message, code: err.code });
      throw err;
    }

    const params = new URLSearchParams();
    params.set('rated', String(Boolean(config.timeControl?.rated)));
    params.set('color', config.color ?? 'random');

    if (config.timeControl) {
      // CRITICAL Lichess unit rule: /api/challenge/{username} uses SECONDS for clock.limit!
      params.set('clock.limit', String(Math.round(config.timeControl.initialSeconds)));
      params.set('clock.increment', String(Math.round(config.timeControl.incrementSeconds)));
    }
    if (config.initialFen && config.initialFen !== 'startpos') {
      params.set('fen', config.initialFen);
    }

    const data = await this.enqueueRequest(async () => {
      const res = await this.authorizedFetch(
        `/api/challenge/${encodeURIComponent(username)}`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/x-www-form-urlencoded',
            Accept: 'application/json',
          },
          body: params.toString(),
        }
      );
      return (await res.json()) as { id?: string; challenge?: { id?: string } };
    });

    const challengeId = data.challenge?.id ?? data.id;
    if (!challengeId) {
      throw new LichessApiError(
        'Lichess challenge response missing challenge id.',
        500,
        'CHALLENGE_ERROR'
      );
    }

    this.activeChallengeId = challengeId;
    this.emitRich({
      type: 'status',
      status: 'challenge_sent',
      challengeId,
      message: `Challenge sent to ${username}. Waiting for acceptance...`,
    });

    // If the game already appeared on /api/stream/event before this line ran
    if (this.ongoingGames.has(challengeId)) {
      this.openGameStream(challengeId);
      return { gameId: challengeId };
    }

    const gameId = await new Promise<string>((resolve, reject) => {
      if (this.pendingStartWaiter) {
        this.pendingStartWaiter.reject(
          new LichessApiError('Superseded by a new game request.', 0, 'SUPERSEDED')
        );
      }
      this.pendingStartWaiter = {
        expectedChallengeId: challengeId,
        resolve,
        reject,
      };
    });

    return { gameId };
  }

  public async cancelChallenge(challengeId?: string): Promise<void> {
    const targetId = challengeId ?? this.activeChallengeId;
    if (!targetId) return;

    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/challenge/${encodeURIComponent(targetId)}/cancel`, {
        method: 'POST',
      });
    });

    if (this.activeChallengeId === targetId) {
      this.activeChallengeId = null;
    }
    if (this.pendingStartWaiter?.expectedChallengeId === targetId) {
      const waiter = this.pendingStartWaiter;
      this.pendingStartWaiter = null;
      waiter.reject(new LichessApiError('Challenge canceled by user.', 0, 'CHALLENGE_CANCELED'));
    }
  }

  public async acceptChallenge(challengeId: string): Promise<void> {
    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/challenge/${encodeURIComponent(challengeId)}/accept`, {
        method: 'POST',
      });
    });
    this.incomingChallenges.delete(challengeId);
  }

  public async declineChallenge(challengeId: string, reason?: string): Promise<void> {
    const body = reason ? new URLSearchParams({ reason }).toString() : undefined;
    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/challenge/${encodeURIComponent(challengeId)}/decline`, {
        method: 'POST',
        headers: body ? { 'Content-Type': 'application/x-www-form-urlencoded' } : undefined,
        body,
      });
    });
    this.incomingChallenges.delete(challengeId);
  }

  /* ==========================================================================
   * Moves & Game Actions (Strictly Sequential Queue)
   * ======================================================================== */

  /**
   * Submit a UCI move (`POST /api/board/game/{gameId}/move/{uci}`).
   * Enqueued sequentially to respect Lichess's 1-request-at-a-time guideline.
   */
  public async submitMove(
    uci: string,
    options?: { offeringDraw?: boolean }
  ): Promise<void> {
    const gameId = this.requireActiveGameId();
    const normalizedUci = uci.trim().toLowerCase();

    if (!VALID_UCI_REGEX.test(normalizedUci)) {
      const reason = `Invalid UCI move format: "${uci}"`;
      this.emit({ type: 'moveRejected', gameId, uci, reason });
      throw new LichessApiError(reason, 400, 'INVALID_UCI');
    }

    const query = options?.offeringDraw ? '?offeringDraw=true' : '';
    const path = `/api/board/game/${encodeURIComponent(gameId)}/move/${encodeURIComponent(normalizedUci)}${query}`;

    await this.enqueueRequest(async () => {
      this.assertNotRateLimited();
      const response = await this.fetchFn(`${this.baseUrl}${path}`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${this.requireToken()}`,
          Accept: 'application/json',
        },
      });

      if (response.status === 429) {
        throw this.handleRateLimitResponse(response);
      }

      if (response.status === 400) {
        const reason = await this.safeReadErrorMessage(response);
        this.emit({
          type: 'moveRejected',
          gameId,
          uci: normalizedUci,
          reason,
        });
        throw new LichessApiError(
          `Move ${normalizedUci} rejected: ${reason}`,
          400,
          'MOVE_REJECTED'
        );
      }

      if (!response.ok) {
        const msg = await this.safeReadErrorMessage(response);
        const err = new LichessApiError(
          `Lichess move request failed (${response.status}): ${msg}`,
          response.status,
          'MOVE_REQUEST_FAILED'
        );
        this.emit({ type: 'error', message: err.message, code: err.code });
        throw err;
      }
    });
  }

  public async resign(): Promise<void> {
    const gameId = this.requireActiveGameId();
    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/board/game/${encodeURIComponent(gameId)}/resign`, {
        method: 'POST',
      });
    });
  }

  public async abort(): Promise<void> {
    const gameId = this.requireActiveGameId();
    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/board/game/${encodeURIComponent(gameId)}/abort`, {
        method: 'POST',
      });
    });
  }

  public async offerDraw(): Promise<void> {
    const gameId = this.requireActiveGameId();
    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/board/game/${encodeURIComponent(gameId)}/draw/yes`, {
        method: 'POST',
      });
    });
  }

  public async declineDraw(): Promise<void> {
    const gameId = this.requireActiveGameId();
    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/board/game/${encodeURIComponent(gameId)}/draw/no`, {
        method: 'POST',
      });
    });
  }

  public async claimDraw(): Promise<void> {
    const gameId = this.requireActiveGameId();
    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/board/game/${encodeURIComponent(gameId)}/claim-draw`, {
        method: 'POST',
      });
    });
  }

  public async acceptTakeback(): Promise<void> {
    const gameId = this.requireActiveGameId();
    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/board/game/${encodeURIComponent(gameId)}/takeback/yes`, {
        method: 'POST',
      });
    });
  }

  public async declineTakeback(): Promise<void> {
    const gameId = this.requireActiveGameId();
    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/board/game/${encodeURIComponent(gameId)}/takeback/no`, {
        method: 'POST',
      });
    });
  }

  public async claimVictory(): Promise<void> {
    const gameId = this.requireActiveGameId();
    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/board/game/${encodeURIComponent(gameId)}/claim-victory`, {
        method: 'POST',
      });
    });
  }

  public async sendChat(text: string, room: 'player' | 'spectator' = 'player'): Promise<void> {
    const gameId = this.requireActiveGameId();
    const body = new URLSearchParams({ room, text }).toString();
    await this.enqueueRequest(async () => {
      await this.authorizedFetch(`/api/board/game/${encodeURIComponent(gameId)}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body,
      });
    });
  }

  /* ==========================================================================
   * Internal HTTP & Queue Helpers
   * ======================================================================== */

  private requireToken(): string {
    if (!this.token) {
      throw new LichessApiError(
        'Not authenticated with Lichess. Sign in via OAuth PKCE or set a Personal Access Token.',
        401,
        'NOT_AUTHENTICATED'
      );
    }
    return this.token;
  }

  private requireActiveGameId(): string {
    if (!this.activeGameId) {
      throw new LichessApiError('No active Lichess game.', 400, 'NO_ACTIVE_GAME');
    }
    return this.activeGameId;
  }

  /**
   * Strictly serialize finite REST requests (1-at-a-time per Lichess rate-limit guidance).
   */
  private enqueueRequest<T>(task: () => Promise<T>): Promise<T> {
    const next = this.requestQueue.then(task, task);
    // Keep queue chain alive even if a task rejects
    this.requestQueue = next.then(
      () => undefined,
      () => undefined
    );
    return next;
  }

  private async authorizedFetch(path: string, init: RequestInit): Promise<Response> {
    this.assertNotRateLimited();

    const headers = new Headers(init.headers);
    headers.set('Authorization', `Bearer ${this.requireToken()}`);

    const response = await this.fetchFn(`${this.baseUrl}${path}`, {
      ...init,
      headers,
    });

    if (response.status === 429) {
      throw this.handleRateLimitResponse(response);
    }

    if (!response.ok) {
      const msg = await this.safeReadErrorMessage(response);
      const err = new LichessApiError(
        `Lichess API error (${response.status} ${path}): ${msg}`,
        response.status,
        response.status === 401 || response.status === 403 ? 'AUTH_FAILED' : 'LICHESS_API_ERROR'
      );
      this.emit({ type: 'error', message: err.message, code: err.code });
      throw err;
    }

    return response;
  }

  private async safeReadErrorMessage(response: Response): Promise<string> {
    try {
      const text = await response.text();
      if (!text) return response.statusText || `HTTP ${response.status}`;
      try {
        const parsed = JSON.parse(text) as { error?: string; message?: string };
        return parsed.error ?? parsed.message ?? text;
      } catch {
        return text;
      }
    } catch {
      return response.statusText || `HTTP ${response.status}`;
    }
  }
}
