import { describe, expect, it, vi } from 'vitest';
import {
  LICHESS_RATE_LIMIT_COOLDOWN_MS,
  LICHESS_STARTING_FEN,
  LICHESS_STORAGE_KEYS,
  LichessApiError,
  LichessPlatformAdapter,
  LichessRateLimitError,
  base64UrlEncode,
  classifyLichessSpeed,
  generateCodeChallenge,
  generateCodeVerifier,
  parseNdjsonStream,
  validateBoardSeekTimeControl,
  type LichessRichEvent,
  type StorageLike,
} from '../lichess.ts';
import type { PlatformEvent } from '../../types/index.ts';

/* ============================================================================
 * Test Helpers (In-Memory Storage, Controllable NDJSON Streams)
 * ========================================================================== */

class MemoryStorage implements StorageLike {
  private map = new Map<string, string>();
  getItem(key: string): string | null {
    return this.map.has(key) ? this.map.get(key)! : null;
  }
  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }
  removeItem(key: string): void {
    this.map.delete(key);
  }
}

interface ControlledStream {
  stream: ReadableStream<Uint8Array>;
  pushText: (text: string) => void;
  pushBytes: (bytes: Uint8Array) => void;
  pushJsonLine: (obj: unknown) => void;
  close: () => void;
  error: (err: unknown) => void;
  isCanceled: () => boolean;
}

function createControlledStream(): ControlledStream {
  const encoder = new TextEncoder();
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  let canceled = false;

  const stream = new ReadableStream<Uint8Array>({
    start(ctrl) {
      controller = ctrl;
    },
    cancel() {
      canceled = true;
    },
  });

  return {
    stream,
    pushText(text: string) {
      if (!canceled) controller.enqueue(encoder.encode(text));
    },
    pushBytes(bytes: Uint8Array) {
      if (!canceled) controller.enqueue(bytes);
    },
    pushJsonLine(obj: unknown) {
      if (!canceled) controller.enqueue(encoder.encode(`${JSON.stringify(obj)}\n`));
    },
    close() {
      if (!canceled) controller.close();
    },
    error(err: unknown) {
      if (!canceled) controller.error(err);
    },
    isCanceled() {
      return canceled;
    },
  };
}

function jsonResponse(body: unknown, status = 200, headers?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...headers },
  });
}

function streamResponse(stream: ReadableStream<Uint8Array>, status = 200): Response {
  return new Response(stream, {
    status,
    headers: { 'Content-Type': 'application/x-ndjson' },
  });
}

async function flushAsync(turns = 3): Promise<void> {
  for (let i = 0; i < turns; i++) {
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }
}

/* ============================================================================
 * 1. PKCE & Authentication Tests
 * ========================================================================== */

describe('PKCE & Lichess OAuth / PAT Authentication', () => {
  it('computes RFC 7636 Appendix B S256 code_challenge accurately via crypto.subtle', async () => {
    // Official RFC 7636 Appendix B test vector
    const verifier = 'dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk';
    const expectedChallenge = 'E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM';

    const challenge = await generateCodeChallenge(verifier);
    expect(challenge).toBe(expectedChallenge);
  });

  it('generates RFC 7636 compliant URL-safe code verifiers without padding', () => {
    const verifier = generateCodeVerifier();
    expect(verifier.length).toBeGreaterThanOrEqual(43);
    expect(verifier.length).toBeLessThanOrEqual(128);
    expect(verifier).toMatch(/^[A-Za-z0-9\-_]+$/);
    expect(base64UrlEncode(new Uint8Array([0xfb, 0xff, 0xbf]))).toBe('-_-_');
    const encoded = base64UrlEncode(new Uint8Array([0xfb, 0xff, 0xbf, 0x01]));
    expect(encoded).not.toMatch(/[+/=]/);
  });

  it('runs full OAuth 2.0 PKCE start -> callback -> token exchange flow and stores token', async () => {
    const storage = new MemoryStorage();
    let capturedTokenBody = '';

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      if (url.endsWith('/api/token')) {
        expect(init?.method).toBe('POST');
        capturedTokenBody = String(init?.body ?? '');
        return jsonResponse({
          access_token: 'lip_oauth_secret_token',
          token_type: 'Bearer',
          expires_in: 31536000,
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const adapter = new LichessPlatformAdapter({ fetchFn: mockFetch, storage });
    expect(adapter.isAuthenticated()).toBe(false);

    const start = await adapter.startOAuthLogin(
      'otb-chess-cam-app',
      'https://otb.example.com/auth/callback'
    );

    const authUrl = new URL(start.url);
    expect(authUrl.origin).toBe('https://lichess.org');
    expect(authUrl.pathname).toBe('/oauth');
    expect(authUrl.searchParams.get('response_type')).toBe('code');
    expect(authUrl.searchParams.get('client_id')).toBe('otb-chess-cam-app');
    expect(authUrl.searchParams.get('redirect_uri')).toBe('https://otb.example.com/auth/callback');
    expect(authUrl.searchParams.get('scope')).toBe('board:play challenge:read challenge:write');
    expect(authUrl.searchParams.get('code_challenge_method')).toBe('S256');
    expect(authUrl.searchParams.get('code_challenge')).toBe(start.codeChallenge);
    expect(authUrl.searchParams.get('state')).toBe(start.state);

    // Persisted in storage before redirect
    expect(storage.getItem(LICHESS_STORAGE_KEYS.pkceVerifier)).toBe(start.codeVerifier);
    expect(storage.getItem(LICHESS_STORAGE_KEYS.oauthState)).toBe(start.state);

    // Simulate redirect callback from Lichess
    const callbackUrl = `https://otb.example.com/auth/callback?code=auth_code_999&state=${encodeURIComponent(start.state)}`;
    const tokenResult = await adapter.handleOAuthCallback(callbackUrl);

    expect(tokenResult.accessToken).toBe('lip_oauth_secret_token');
    expect(adapter.isAuthenticated()).toBe(true);
    expect(storage.getItem(LICHESS_STORAGE_KEYS.token)).toBe('lip_oauth_secret_token');

    // Transient PKCE state cleaned up
    expect(storage.getItem(LICHESS_STORAGE_KEYS.pkceVerifier)).toBeNull();
    expect(storage.getItem(LICHESS_STORAGE_KEYS.oauthState)).toBeNull();

    // Verify token exchange body contained the exact PKCE code_verifier
    const tokenParams = new URLSearchParams(capturedTokenBody);
    expect(tokenParams.get('grant_type')).toBe('authorization_code');
    expect(tokenParams.get('code')).toBe('auth_code_999');
    expect(tokenParams.get('code_verifier')).toBe(start.codeVerifier);
    expect(tokenParams.get('client_id')).toBe('otb-chess-cam-app');
    expect(tokenParams.get('redirect_uri')).toBe('https://otb.example.com/auth/callback');
  });

  it('rejects OAuth callback on CSRF state mismatch', async () => {
    const storage = new MemoryStorage();
    const adapter = new LichessPlatformAdapter({ storage });
    await adapter.startOAuthLogin('client-1', 'https://app.test/cb');

    await expect(
      adapter.handleOAuthCallback('https://app.test/cb?code=abc&state=wrong-state')
    ).rejects.toMatchObject({ code: 'OAUTH_STATE_MISMATCH' });
    expect(adapter.isAuthenticated()).toBe(false);
  });

  it('supports Personal Access Token persistence, hydration, and account info (including BOT warning)', async () => {
    const storage = new MemoryStorage();
    const events: PlatformEvent[] = [];

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      if (url.endsWith('/api/account')) {
        const auth = new Headers(init?.headers).get('Authorization');
        expect(auth).toBe('Bearer lip_pat_123');
        return jsonResponse({ id: 'botplayer', username: 'BotPlayer', title: 'BOT' });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const adapter1 = new LichessPlatformAdapter({ fetchFn: mockFetch, storage });
    adapter1.setPersonalToken('  lip_pat_123  ');
    expect(adapter1.isAuthenticated()).toBe(true);

    // Hydrate a second adapter from the same storage
    const adapter2 = new LichessPlatformAdapter({ fetchFn: mockFetch, storage });
    adapter2.onEvent((e) => events.push(e));
    expect(adapter2.isAuthenticated()).toBe(true);

    const info = await adapter2.getAccountInfo();
    expect(info.username).toBe('BotPlayer');
    expect(events.some((e) => e.type === 'error' && e.code === 'BOT_ACCOUNT_UNSUPPORTED')).toBe(true);
  });
});

/* ============================================================================
 * 2. NDJSON Chunked Stream Parsing Tests
 * ========================================================================== */

describe('parseNdjsonStream', () => {
  it('parses split JSON lines, multiple lines per chunk, empty keepalives, UTF-8 splits, and trailing EOF lines', async () => {
    const ctrl = createControlledStream();
    const encoder = new TextEncoder();

    const parsedPromise = (async () => {
      const items: unknown[] = [];
      for await (const item of parseNdjsonStream(ctrl.stream)) {
        items.push(item);
      }
      return items;
    })();

    // Empty keepalive lines (Lichess sends \n every ~7s)
    ctrl.pushText('\n\n   \r\n');

    // JSON object split across 3 chunks
    ctrl.pushText('{"type":"game');
    ctrl.pushText('State","moves":"e2e4');
    ctrl.pushText(' e7e5"}\n');

    // Two JSON objects packed in a single chunk + keepalives between them
    ctrl.pushText('\n{"type":"keep1"}\r\n\n{"type":"keep2"}\n');

    // Multi-byte UTF-8 character ('♟' = E2 99 9F) split right across two chunks
    const chatBytes = encoder.encode('{"type":"chatLine","text":"Nice ♟ move!"}\n');
    const pawnBytePos = chatBytes.indexOf(0xe2);
    ctrl.pushBytes(chatBytes.slice(0, pawnBytePos + 1));
    ctrl.pushBytes(chatBytes.slice(pawnBytePos + 1));

    // Final trailing line without a newline at EOF
    ctrl.pushText('{"type":"final"}');
    ctrl.close();

    const items = await parsedPromise;
    expect(items).toEqual([
      { type: 'gameState', moves: 'e2e4 e7e5' },
      { type: 'keep1' },
      { type: 'keep2' },
      { type: 'chatLine', text: 'Nice ♟ move!' },
      { type: 'final' },
    ]);
  });

  it('stops cleanly when AbortSignal fires mid-stream', async () => {
    const ctrl = createControlledStream();
    const ac = new AbortController();

    const items: unknown[] = [];
    const consumer = (async () => {
      for await (const item of parseNdjsonStream(ctrl.stream, { signal: ac.signal })) {
        items.push(item);
        if (items.length === 1) {
          ac.abort();
        }
      }
    })();

    ctrl.pushJsonLine({ seq: 1 });
    await consumer;

    expect(items).toEqual([{ seq: 1 }]);
    expect(ctrl.isCanceled()).toBe(true);
  });
});

/* ============================================================================
 * 3. Seek / AI / Friend Challenge Unit Conversion & Time Control Rules
 * ========================================================================== */

describe('Time Control Validation & Unit Conversion (Minutes vs Seconds)', () => {
  it('classifies Lichess speeds and validates Board API public seek constraints', () => {
    expect(classifyLichessSpeed({ initialSeconds: 60, incrementSeconds: 0 })).toBe('bullet');
    expect(classifyLichessSpeed({ initialSeconds: 180, incrementSeconds: 2 })).toBe('blitz');
    expect(classifyLichessSpeed({ initialSeconds: 300, incrementSeconds: 3 })).toBe('blitz');
    expect(classifyLichessSpeed({ initialSeconds: 600, incrementSeconds: 5 })).toBe('rapid');
    expect(classifyLichessSpeed({ initialSeconds: 900, incrementSeconds: 10 })).toBe('rapid');
    expect(classifyLichessSpeed({ initialSeconds: 1800, incrementSeconds: 0 })).toBe('classical');

    // Public seek rejects Bullet & Blitz
    expect(validateBoardSeekTimeControl({ initialSeconds: 60, incrementSeconds: 0 }).valid).toBe(false);
    expect(validateBoardSeekTimeControl({ initialSeconds: 300, incrementSeconds: 0 }).valid).toBe(false);
    expect(validateBoardSeekTimeControl({ initialSeconds: 300, incrementSeconds: 3 }).valid).toBe(false);

    // Public seek accepts Rapid & Classical and converts initialSeconds to minutes
    const rapid10_5 = validateBoardSeekTimeControl({ initialSeconds: 600, incrementSeconds: 5 });
    expect(rapid10_5.valid).toBe(true);
    expect(rapid10_5.timeMinutes).toBe(10);
    expect(rapid10_5.incrementSeconds).toBe(5);

    const rapid15_10 = validateBoardSeekTimeControl({ initialSeconds: 900, incrementSeconds: 10 });
    expect(rapid15_10.valid).toBe(true);
    expect(rapid15_10.timeMinutes).toBe(15);

    const classical30 = validateBoardSeekTimeControl({ initialSeconds: 1800, incrementSeconds: 0 });
    expect(classical30.valid).toBe(true);
    expect(classical30.timeMinutes).toBe(30);
  });

  it('opens /api/stream/event BEFORE POST /api/board/seek, sends time in MINUTES, holds stream open, and aborts cleanly on gameStart', async () => {
    const callOrder: string[] = [];
    const eventStream = createControlledStream();
    const seekStream = createControlledStream();
    const gameStream = createControlledStream();

    let seekBody = '';
    let seekSignalAborted = false;

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      if (url.endsWith('/api/account')) {
        callOrder.push('account');
        return jsonResponse({ id: 'alice', username: 'Alice' });
      }
      if (url.endsWith('/api/stream/event')) {
        callOrder.push('event-stream');
        return streamResponse(eventStream.stream);
      }
      if (url.endsWith('/api/board/seek')) {
        callOrder.push('seek');
        seekBody = String(init?.body ?? '');
        init?.signal?.addEventListener('abort', () => {
          seekSignalAborted = true;
        });
        return streamResponse(seekStream.stream);
      }
      if (url.endsWith('/api/board/game/stream/seekGame42')) {
        callOrder.push('game-stream:seekGame42');
        return streamResponse(gameStream.stream);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const adapter = new LichessPlatformAdapter({ fetchFn: mockFetch, storage: new MemoryStorage() });
    adapter.setPersonalToken('lip_test');

    // Calling startGame without explicit connect() must still open /api/stream/event first!
    const startPromise = adapter.startGame({
      mode: 'seek',
      color: 'white',
      timeControl: { initialSeconds: 900, incrementSeconds: 10, rated: false },
    });

    await flushAsync();

    // Event stream MUST be opened before seek
    expect(callOrder.slice(0, 3)).toEqual(['account', 'event-stream', 'seek']);

    // Verify minutes unit for `time`, seconds for `increment`
    const params = new URLSearchParams(seekBody);
    expect(params.get('time')).toBe('15');
    expect(params.get('increment')).toBe('10');
    expect(params.get('rated')).toBe('false');
    expect(params.get('color')).toBe('white');

    // Seek stream is still open while waiting for a match
    expect(seekSignalAborted).toBe(false);

    // Match arrives on /api/stream/event
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: { gameId: 'seekGame42', compat: { board: true } },
    });

    const result = await startPromise;
    expect(result).toEqual({ gameId: 'seekGame42' });

    // Seek HTTP stream was cleanly aborted once matched, and game stream opened
    expect(seekSignalAborted).toBe(true);
    expect(callOrder).toContain('game-stream:seekGame42');

    await adapter.disconnect();
  });

  it('rejects Blitz public seek immediately without calling /api/board/seek and supports cancelSeek()', async () => {
    const eventStream = createControlledStream();
    const seekStream = createControlledStream();
    let seekFetchCount = 0;
    let seekAborted = false;

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      if (url.endsWith('/api/account')) return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.endsWith('/api/stream/event')) return streamResponse(eventStream.stream);
      if (url.endsWith('/api/board/seek')) {
        seekFetchCount += 1;
        init?.signal?.addEventListener('abort', () => {
          seekAborted = true;
        });
        return streamResponse(seekStream.stream);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const events: PlatformEvent[] = [];
    const adapter = new LichessPlatformAdapter({ fetchFn: mockFetch, storage: new MemoryStorage() });
    adapter.onEvent((e) => events.push(e));
    await adapter.connect({ token: 'lip_test' });

    // Blitz 5+0 rejected locally
    await expect(
      adapter.startGame({
        mode: 'seek',
        timeControl: { initialSeconds: 300, incrementSeconds: 0 },
      })
    ).rejects.toMatchObject({ code: 'INVALID_SEEK_TIME_CONTROL' });
    expect(seekFetchCount).toBe(0);
    expect(events.some((e) => e.type === 'error' && e.code === 'INVALID_SEEK_TIME_CONTROL')).toBe(
      true
    );

    // Valid Rapid 10+5 seek can be canceled cleanly via cancelSeek()
    const seekPromise = adapter.startGame({
      mode: 'seek',
      timeControl: { initialSeconds: 600, incrementSeconds: 5 },
    });
    await flushAsync();
    expect(seekFetchCount).toBe(1);
    expect(seekAborted).toBe(false);

    adapter.cancelSeek();
    await expect(seekPromise).rejects.toMatchObject({ code: 'SEEK_CANCELED' });
    expect(seekAborted).toBe(true);

    await adapter.disconnect();
  });

  it('sends clock.limit in SECONDS for Lichess AI (/api/challenge/ai) and Friend Challenges (/api/challenge/{user})', async () => {
    const eventStream = createControlledStream();
    const aiGameStream = createControlledStream();
    const friendGameStream = createControlledStream();

    let aiBody = '';
    let challengeBody = '';

    const mockFetch: typeof fetch = async (input, init) => {
      const url = String(input);
      if (url.endsWith('/api/account')) return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.endsWith('/api/stream/event')) return streamResponse(eventStream.stream);
      if (url.endsWith('/api/challenge/ai')) {
        aiBody = String(init?.body ?? '');
        return jsonResponse({ id: 'aiGame77' });
      }
      if (url.endsWith('/api/challenge/BobChess')) {
        challengeBody = String(init?.body ?? '');
        return jsonResponse({ challenge: { id: 'friendGame88' } });
      }
      if (url.endsWith('/api/board/game/stream/aiGame77')) {
        return streamResponse(aiGameStream.stream);
      }
      if (url.endsWith('/api/board/game/stream/friendGame88')) {
        return streamResponse(friendGameStream.stream);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const adapter = new LichessPlatformAdapter({ fetchFn: mockFetch, storage: new MemoryStorage() });
    await adapter.connect({ token: 'lip_test' });

    // 1. AI Challenge (Blitz 5+3 IS allowed, clock.limit MUST be 300 seconds!)
    const aiRes = await adapter.startGame({
      mode: 'ai',
      aiLevel: 6,
      color: 'black',
      timeControl: { initialSeconds: 300, incrementSeconds: 3 },
    });
    expect(aiRes).toEqual({ gameId: 'aiGame77' });
    const aiParams = new URLSearchParams(aiBody);
    expect(aiParams.get('level')).toBe('6');
    expect(aiParams.get('color')).toBe('black');
    expect(aiParams.get('clock.limit')).toBe('300');
    expect(aiParams.get('clock.increment')).toBe('3');

    // Invalid AI level rejected
    await expect(adapter.startGame({ mode: 'ai', aiLevel: 9 })).rejects.toMatchObject({
      code: 'INVALID_AI_LEVEL',
    });

    // 2. Direct Friend Challenge (Blitz 3+2 IS allowed, clock.limit MUST be 180 seconds!)
    const friendPromise = adapter.startGame({
      mode: 'challenge',
      opponentUsername: 'BobChess',
      color: 'white',
      timeControl: { initialSeconds: 180, incrementSeconds: 2, rated: true },
    });
    await flushAsync();

    const friendParams = new URLSearchParams(challengeBody);
    expect(friendParams.get('clock.limit')).toBe('180');
    expect(friendParams.get('clock.increment')).toBe('2');
    expect(friendParams.get('rated')).toBe('true');
    expect(friendParams.get('color')).toBe('white');

    // Opponent accepts -> gameStart arrives on /api/stream/event
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: { gameId: 'friendGame88', compat: { board: true } },
    });

    const friendRes = await friendPromise;
    expect(friendRes).toEqual({ gameId: 'friendGame88' });

    await adapter.disconnect();
  });
});

/* ============================================================================
 * 4. Event + Game Stream Lifecycle, Opponent Moves & Ongoing Reconnect
 * ========================================================================== */

describe('Event & Game Stream Lifecycle', () => {
  it('auto-reconnects to ongoing game from /api/stream/event snapshot and emits gameStart, gameState, opponentMove, clockUpdate, chatLine, opponentGone, and gameOver', async () => {
    const eventStream = createControlledStream();
    const gameStream = createControlledStream();
    let eventStreamOpenCount = 0;

    const mockFetch: typeof fetch = async (input) => {
      const url = String(input);
      if (url.endsWith('/api/account')) {
        return jsonResponse({ id: 'alice', username: 'Alice' });
      }
      if (url.endsWith('/api/stream/event')) {
        eventStreamOpenCount += 1;
        return streamResponse(eventStream.stream);
      }
      if (url.endsWith('/api/board/game/stream/ongoing99')) {
        return streamResponse(gameStream.stream);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const platformEvents: PlatformEvent[] = [];
    const richEvents: LichessRichEvent[] = [];

    const adapter = new LichessPlatformAdapter({ fetchFn: mockFetch, storage: new MemoryStorage() });
    adapter.onEvent((e) => platformEvents.push(e));
    adapter.onLichessEvent((e) => richEvents.push(e));

    await adapter.connect({ token: 'lip_test' });
    // Calling connect() a second time must NOT open a duplicate /api/stream/event
    await adapter.connect();
    expect(eventStreamOpenCount).toBe(1);

    // /api/stream/event sends snapshot of an ongoing game
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: {
        gameId: 'ongoing99',
        color: 'white',
        isMyTurn: true,
        compat: { board: true },
      },
    });
    await flushAsync();

    expect(adapter.getActiveGameId()).toBe('ongoing99');
    expect(adapter.getOngoingGames()).toHaveLength(1);

    // Game stream delivers gameFull
    gameStream.pushJsonLine({
      type: 'gameFull',
      id: 'ongoing99',
      white: { id: 'alice', name: 'Alice', rating: 1750 },
      black: { id: 'bob', name: 'Bob', rating: 1780 },
      initialFen: 'startpos',
      clock: { initial: 900000, increment: 10000 },
      state: {
        type: 'gameState',
        moves: '',
        wtime: 900000,
        btime: 900000,
        winc: 10000,
        binc: 10000,
        status: 'started',
      },
    });
    await flushAsync();

    const startEv = platformEvents.find((e) => e.type === 'gameStart');
    expect(startEv).toEqual({
      type: 'gameStart',
      gameId: 'ongoing99',
      playerColor: 'w',
      initialFen: LICHESS_STARTING_FEN,
      opponentName: 'Bob',
      opponentRating: 1780,
      clock: { wtimeMs: 900000, btimeMs: 900000, wincMs: 10000, bincMs: 10000 },
      moves: [],
    });

    // Keepalive empty line in game stream
    gameStream.pushText('\n');

    // Own move (White plays e2e4) -> emits gameState, NOT opponentMove
    gameStream.pushJsonLine({
      type: 'gameState',
      moves: 'e2e4',
      wtime: 895000,
      btime: 900000,
      status: 'started',
    });
    await flushAsync();
    expect(richEvents.filter((e) => e.type === 'opponentMove')).toHaveLength(0);

    // Opponent move (Black plays e7e5) -> emits gameState AND opponentMove AND clockUpdate
    gameStream.pushJsonLine({
      type: 'gameState',
      moves: 'e2e4 e7e5',
      wtime: 895000,
      btime: 892000,
      status: 'started',
      bdraw: true,
    });
    await flushAsync();

    const oppMoves = richEvents.filter((e) => e.type === 'opponentMove');
    expect(oppMoves).toEqual([
      {
        type: 'opponentMove',
        gameId: 'ongoing99',
        uci: 'e7e5',
        moveIndex: 1,
        moves: ['e2e4', 'e7e5'],
      },
    ]);

    const lastState = platformEvents.filter((e) => e.type === 'gameState').at(-1);
    expect(lastState).toMatchObject({
      type: 'gameState',
      gameId: 'ongoing99',
      moves: ['e2e4', 'e7e5'],
      clock: { wtimeMs: 895000, btimeMs: 892000, wincMs: 10000, bincMs: 10000 },
      status: 'started',
      drawOfferBy: 'b',
    });

    // Chat line & opponentGone
    gameStream.pushJsonLine({
      type: 'chatLine',
      username: 'Bob',
      text: 'Good game!',
      room: 'player',
    });
    gameStream.pushJsonLine({
      type: 'opponentGone',
      gone: true,
      claimWinInSeconds: 30,
    });
    await flushAsync();

    expect(richEvents.some((e) => e.type === 'chatLine' && e.text === 'Good game!')).toBe(true);
    expect(platformEvents).toContainEqual({
      type: 'opponentGone',
      gameId: 'ongoing99',
      gone: true,
      claimWinInSeconds: 30,
    });

    // Checkmate ends game
    gameStream.pushJsonLine({
      type: 'gameState',
      moves: 'e2e4 e7e5 d1h5 b8c6 f1c4 g8f6 h5f7',
      wtime: 880000,
      btime: 870000,
      status: 'mate',
      winner: 'white',
    });
    await flushAsync();

    const gameOverEvents = platformEvents.filter((e) => e.type === 'gameOver');
    expect(gameOverEvents).toHaveLength(1);
    expect(gameOverEvents[0]).toEqual({
      type: 'gameOver',
      gameId: 'ongoing99',
      status: 'mate',
      winner: 'w',
      reason: 'mate',
    });

    await adapter.disconnect();
  });

  it('reconnects /api/stream/event with exponential backoff when the stream drops', async () => {
    const stream1 = createControlledStream();
    const stream2 = createControlledStream();
    let eventAttempts = 0;
    const sleepCalls: number[] = [];

    const mockFetch: typeof fetch = async (input) => {
      const url = String(input);
      if (url.endsWith('/api/account')) return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.endsWith('/api/stream/event')) {
        eventAttempts += 1;
        return streamResponse(eventAttempts === 1 ? stream1.stream : stream2.stream);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const adapter = new LichessPlatformAdapter({
      fetchFn: mockFetch,
      storage: new MemoryStorage(),
      reconnectBaseDelayMs: 500,
      sleep: async (ms) => {
        sleepCalls.push(ms);
      },
    });

    await adapter.connect({ token: 'lip_test' });
    expect(eventAttempts).toBe(1);

    // Drop the first stream
    stream1.close();
    await flushAsync();

    expect(sleepCalls).toEqual([500]);
    expect(eventAttempts).toBe(2);

    await adapter.disconnect();
  });

  it('supports manual reconnectToOngoingGame() when autoAttachOngoingGames is false and rejects on challengeDeclined', async () => {
    const eventStream = createControlledStream();
    const gameStream = createControlledStream();

    const mockFetch: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/board/game/stream/snap7') return streamResponse(gameStream.stream);
      if (url.pathname === '/api/challenge/Charlie') {
        return jsonResponse({ challenge: { id: 'chal77' } });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const adapter = new LichessPlatformAdapter({
      fetchFn: mockFetch,
      storage: new MemoryStorage(),
      autoAttachOngoingGames: false,
    });

    await adapter.connect({ token: 'lip_test' });

    // Snapshot delivers an ongoing game, but autoAttachOngoingGames is false
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: { gameId: 'snap7', color: 'black', compat: { board: true } },
    });
    await flushAsync();
    expect(adapter.getActiveGameId()).toBeNull();
    expect(adapter.getOngoingGames()).toHaveLength(1);

    // Explicitly reconnect to ongoing game from snapshot
    const reconnected = await adapter.reconnectToOngoingGame();
    expect(reconnected).toEqual({ gameId: 'snap7' });
    expect(adapter.getActiveGameId()).toBe('snap7');

    // Outgoing direct challenge rejected when opponent declines
    const chalPromise = adapter.startGame({
      mode: 'challenge',
      opponentUsername: 'Charlie',
      timeControl: { initialSeconds: 300, incrementSeconds: 0 },
    });
    await flushAsync();

    eventStream.pushJsonLine({
      type: 'challengeDeclined',
      challenge: { id: 'chal77' },
    });
    await expect(chalPromise).rejects.toMatchObject({ code: 'CHALLENGE_DECLINED' });

    await adapter.disconnect();
  });

  it('detachGame() stops active game stream without resigning, suppresses auto-reattach, and allows explicit resume', async () => {
    const eventStream = createControlledStream();
    let gameStreamOpenCount = 0;
    const gameStreams: ReturnType<typeof createControlledStream>[] = [];

    const mockFetch: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/board/game/stream/live9') {
        gameStreamOpenCount += 1;
        const gs = createControlledStream();
        gameStreams.push(gs);
        return streamResponse(gs.stream);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const adapter = new LichessPlatformAdapter({
      fetchFn: mockFetch,
      storage: new MemoryStorage(),
      autoAttachOngoingGames: true,
    });
    const events: PlatformEvent[] = [];
    adapter.onEvent((e) => events.push(e));

    await adapter.connect({ token: 'lip_test' });
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: { gameId: 'live9', color: 'white', compat: { board: true } },
    });
    await flushAsync();
    expect(adapter.getActiveGameId()).toBe('live9');
    expect(gameStreamOpenCount).toBe(1);

    gameStreams[0]!.pushJsonLine({
      type: 'gameFull',
      id: 'live9',
      white: { id: 'alice', name: 'Alice' },
      black: { id: 'bob', name: 'Bob' },
      initialFen: 'startpos',
      state: { type: 'gameState', moves: 'e2e4', status: 'started', wtime: 600000, btime: 600000 },
    });
    await flushAsync();

    // User clicks "Return to Home" -> detach without disconnecting /api/stream/event
    events.length = 0;
    adapter.detachGame();
    expect(adapter.getActiveGameId()).toBeNull();
    expect(adapter.isConnected()).toBe(true);
    expect(adapter.getOngoingGames()).toHaveLength(1);

    // Late gameState on the aborted stream must NOT emit anything
    gameStreams[0]!.pushJsonLine({
      type: 'gameState',
      moves: 'e2e4 e7e5',
      status: 'started',
      wtime: 600000,
      btime: 595000,
    });
    await flushAsync();
    expect(events).toEqual([]);

    // Repeated gameStart from event stream must NOT auto-yank the user back into the detached game
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: { gameId: 'live9', color: 'white', compat: { board: true } },
    });
    await flushAsync();
    expect(adapter.getActiveGameId()).toBeNull();
    expect(gameStreamOpenCount).toBe(1);

    // Explicit "Resume" on Home screen re-opens the game stream cleanly
    await adapter.reconnectToOngoingGame('live9');
    await flushAsync();
    expect(adapter.getActiveGameId()).toBe('live9');
    expect(gameStreamOpenCount).toBe(2);

    await adapter.disconnect();
  });
});

/* ============================================================================
 * 5. Sequential Move Queue, Game Actions & Move Rejection
 * ========================================================================== */

describe('Move Submission, Sequential Request Queue & Game Actions', () => {
  it('enforces strictly sequential (1-at-a-time) move and action requests and calls exact endpoints', async () => {
    const eventStream = createControlledStream();
    const gameStream = createControlledStream();

    let inFlight = 0;
    let maxInFlight = 0;
    const calledPaths: string[] = [];
    const resolvers: Array<() => void> = [];

    const mockFetch: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/challenge/ai') return jsonResponse({ id: 'g1' });
      if (url.pathname === '/api/board/game/stream/g1') return streamResponse(gameStream.stream);

      calledPaths.push(url.pathname + url.search);
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);

      await new Promise<void>((resolve) => {
        resolvers.push(() => {
          inFlight -= 1;
          resolve();
        });
      });

      return jsonResponse({ ok: true });
    };

    const adapter = new LichessPlatformAdapter({ fetchFn: mockFetch, storage: new MemoryStorage() });
    await adapter.connect({ token: 'lip_test' });
    await adapter.startGame({ mode: 'ai', aiLevel: 2 });

    // Fire 6 actions concurrently
    const p1 = adapter.submitMove('e2e4');
    const p2 = adapter.offerDraw();
    const p3 = adapter.acceptTakeback();
    const p4 = adapter.declineTakeback();
    const p5 = adapter.abort();
    const p6 = adapter.resign();

    // Drain each queued request one by one
    for (let i = 0; i < 6; i++) {
      await flushAsync();
      expect(resolvers.length).toBe(i + 1);
      expect(inFlight).toBe(1);
      resolvers[i]!();
    }

    await Promise.all([p1, p2, p3, p4, p5, p6]);

    expect(maxInFlight).toBe(1);
    expect(calledPaths).toEqual([
      '/api/board/game/g1/move/e2e4',
      '/api/board/game/g1/draw/yes',
      '/api/board/game/g1/takeback/yes',
      '/api/board/game/g1/takeback/no',
      '/api/board/game/g1/abort',
      '/api/board/game/g1/resign',
    ]);

    await adapter.disconnect();
  });

  it('times out a hung queued request so later moves/resign are not blocked forever', async () => {
    const eventStream = createControlledStream();
    const gameStream = createControlledStream();
    const calledPaths: string[] = [];
    let hangNextMove = true;

    const mockFetch: typeof fetch = async (input, init) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/challenge/ai') return jsonResponse({ id: 'g1' });
      if (url.pathname === '/api/board/game/stream/g1') return streamResponse(gameStream.stream);
      calledPaths.push(url.pathname);
      if (url.pathname.includes('/move/') && hangNextMove) {
        hangNextMove = false;
        // Never resolves on its own — only the adapter's abort signal can end it
        return new Promise<Response>((_, reject) => {
          init?.signal?.addEventListener('abort', () =>
            reject(new DOMException('aborted', 'AbortError'))
          );
        });
      }
      return jsonResponse({ ok: true });
    };

    const adapter = new LichessPlatformAdapter({
      fetchFn: mockFetch,
      storage: new MemoryStorage(),
      requestTimeoutMs: 30,
    });
    await adapter.connect({ token: 'lip_test' });
    await adapter.startGame({ mode: 'ai', aiLevel: 2 });

    const rejected: PlatformEvent[] = [];
    adapter.onEvent((e) => {
      if (e.type === 'moveRejected') rejected.push(e);
    });

    const hung = adapter.submitMove('e2e4');
    const resign = adapter.resign();
    await expect(hung).rejects.toMatchObject({ code: 'REQUEST_TIMEOUT' });
    await expect(resign).resolves.toBeUndefined();
    expect(rejected).toHaveLength(1);
    expect(calledPaths).toEqual(['/api/board/game/g1/move/e2e4', '/api/board/game/g1/resign']);

    await adapter.disconnect();
  });

  it('times out a hung DELETE /api/token during logout(true) and still clears local credentials', async () => {
    const mockFetch: typeof fetch = async (input, init) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/token' && init?.method === 'DELETE') {
        return new Promise<Response>((_, reject) => {
          init?.signal?.addEventListener('abort', () =>
            reject(new DOMException('aborted', 'AbortError'))
          );
        });
      }
      return jsonResponse({ ok: true });
    };

    const adapter = new LichessPlatformAdapter({
      fetchFn: mockFetch,
      storage: new MemoryStorage(),
      requestTimeoutMs: 25,
    });
    adapter.setPersonalToken('lip_test');
    expect(adapter.isAuthenticated()).toBe(true);

    await adapter.logout(true);
    expect(adapter.isAuthenticated()).toBe(false);
  });

  it('emits moveRejected on HTTP 400 without tearing down the game stream', async () => {
    const eventStream = createControlledStream();
    const gameStream = createControlledStream();
    const events: PlatformEvent[] = [];

    const mockFetch: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/challenge/ai') return jsonResponse({ id: 'g400' });
      if (url.pathname === '/api/board/game/stream/g400') return streamResponse(gameStream.stream);
      if (url.pathname === '/api/board/game/g400/move/e2e5') {
        return jsonResponse({ error: 'Not your turn, or move is illegal' }, 400);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const adapter = new LichessPlatformAdapter({ fetchFn: mockFetch, storage: new MemoryStorage() });
    adapter.onEvent((e) => events.push(e));
    await adapter.connect({ token: 'lip_test' });
    await adapter.startGame({ mode: 'ai', aiLevel: 1 });

    await expect(adapter.submitMove('e2e5')).rejects.toBeInstanceOf(LichessApiError);

    expect(events).toContainEqual({
      type: 'moveRejected',
      gameId: 'g400',
      uci: 'e2e5',
      reason: 'Not your turn, or move is illegal',
    });
    // Game stream remains alive
    expect(gameStream.isCanceled()).toBe(false);

    await adapter.disconnect();
  });
});

/* ============================================================================
 * 6. Strict HTTP 429 Cooldown (60s Backoff)
 * ========================================================================== */

describe('Strict HTTP 429 Rate-Limit Cooldown', () => {
  it('enforces a full 60s cooldown on HTTP 429, emits error, blocks further network calls during cooldown, and recovers after 60s', async () => {
    const eventStream = createControlledStream();
    const gameStream = createControlledStream();

    let fakeNow = 1_000_000;
    let moveNetworkCalls = 0;

    const mockFetch = vi.fn<typeof fetch>(async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/challenge/ai') return jsonResponse({ id: 'g429' });
      if (url.pathname === '/api/board/game/stream/g429') return streamResponse(gameStream.stream);
      if (url.pathname.includes('/move/')) {
        moveNetworkCalls += 1;
        if (moveNetworkCalls === 1) {
          return jsonResponse({ error: 'Too Many Requests' }, 429);
        }
        return jsonResponse({ ok: true }, 200);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const events: PlatformEvent[] = [];
    const richEvents: LichessRichEvent[] = [];

    const adapter = new LichessPlatformAdapter({
      fetchFn: mockFetch,
      storage: new MemoryStorage(),
      now: () => fakeNow,
    });
    adapter.onEvent((e) => events.push(e));
    adapter.onLichessEvent((e) => richEvents.push(e));

    await adapter.connect({ token: 'lip_test' });
    await adapter.startGame({ mode: 'ai', aiLevel: 1 });

    // First move hits HTTP 429
    await expect(adapter.submitMove('e2e4')).rejects.toBeInstanceOf(LichessRateLimitError);
    expect(moveNetworkCalls).toBe(1);
    expect(adapter.isRateLimited()).toBe(true);
    expect(adapter.getRateLimitRemainingMs()).toBe(LICHESS_RATE_LIMIT_COOLDOWN_MS);
    expect(events.some((e) => e.type === 'error' && e.code === 'RATE_LIMITED')).toBe(true);
    expect(
      richEvents.some(
        (e) => e.type === 'rateLimited' && e.retryAfterMs === LICHESS_RATE_LIMIT_COOLDOWN_MS
      )
    ).toBe(true);

    // 30 seconds later: still in cooldown -> fails fast WITHOUT touching the network!
    fakeNow += 30_000;
    expect(adapter.getRateLimitRemainingMs()).toBe(30_000);
    await expect(adapter.submitMove('d2d4')).rejects.toBeInstanceOf(LichessRateLimitError);
    expect(moveNetworkCalls).toBe(1); // Network was NOT called!

    // After full 60 seconds: cooldown expires and move succeeds
    fakeNow += 30_000;
    expect(adapter.isRateLimited()).toBe(false);
    expect(adapter.getRateLimitRemainingMs()).toBe(0);

    await expect(adapter.submitMove('d2d4')).resolves.toBeUndefined();
    expect(moveNetworkCalls).toBe(2);

    await adapter.disconnect();
  });
});

/* ============================================================================
 * 7. Adversarial Review Fixes (C3, C4, C6, H13, H14, H15, H16, M12, M15, L9)
 * ========================================================================== */

describe('LichessPlatformAdapter hardening & edge cases', () => {
  it('C3: submitMove emits moveRejected on 429, 401/403 (with AUTH_FAILED), 5xx, and network errors', async () => {
    const eventStream = createControlledStream();
    const gameStream = createControlledStream();
    let step = 0;

    const mockFetch: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/challenge/ai') return jsonResponse({ id: 'gFail' });
      if (url.pathname === '/api/board/game/stream/gFail') return streamResponse(gameStream.stream);
      if (url.pathname.includes('/move/')) {
        step += 1;
        if (step === 1) return jsonResponse({ error: 'Unauthorized' }, 401);
        if (step === 2) return jsonResponse({ error: 'Forbidden' }, 403);
        if (step === 3) return jsonResponse({ error: 'Server exploded' }, 502);
        if (step === 4) throw new TypeError('Network disconnected');
        if (step === 5) return jsonResponse({ error: 'Too many requests' }, 429);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const events: PlatformEvent[] = [];
    const adapter = new LichessPlatformAdapter({ fetchFn: mockFetch, storage: new MemoryStorage() });
    adapter.onEvent((e) => events.push(e));
    await adapter.connect({ token: 'lip_test' });
    await adapter.startGame({ mode: 'ai', aiLevel: 1 });

    // 401 -> AUTH_FAILED + moveRejected
    await expect(adapter.submitMove('e2e4')).rejects.toMatchObject({
      status: 401,
      code: 'AUTH_FAILED',
    });
    // 403 -> AUTH_FAILED + moveRejected
    await expect(adapter.submitMove('d2d4')).rejects.toMatchObject({
      status: 403,
      code: 'AUTH_FAILED',
    });
    // 502 -> MOVE_REQUEST_FAILED + moveRejected
    await expect(adapter.submitMove('c2c4')).rejects.toMatchObject({
      status: 502,
      code: 'MOVE_REQUEST_FAILED',
    });
    // Network exception -> moveRejected
    await expect(adapter.submitMove('g1f3')).rejects.toThrow(/Network disconnected/);
    // 429 -> LichessRateLimitError + moveRejected
    await expect(adapter.submitMove('b1c3')).rejects.toBeInstanceOf(LichessRateLimitError);

    const rejected = events.filter(
      (e): e is Extract<PlatformEvent, { type: 'moveRejected' }> => e.type === 'moveRejected'
    );
    expect(rejected.map((r) => r.uci)).toEqual(['e2e4', 'd2d4', 'c2c4', 'g1f3', 'b1c3']);

    await adapter.disconnect();
  });

  it('C4: gameFull on game stream reconnect does NOT re-emit gameStart and reconciles missed moves via gameState', async () => {
    const eventStream = createControlledStream();
    const gameStream1 = createControlledStream();
    const gameStream2 = createControlledStream();
    let gameStreamCount = 0;

    const mockFetch: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/challenge/ai') return jsonResponse({ id: 'gRecon' });
      if (url.pathname === '/api/board/game/stream/gRecon') {
        gameStreamCount += 1;
        return streamResponse(gameStreamCount === 1 ? gameStream1.stream : gameStream2.stream);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const events: PlatformEvent[] = [];
    const rich: LichessRichEvent[] = [];
    const adapter = new LichessPlatformAdapter({
      fetchFn: mockFetch,
      storage: new MemoryStorage(),
      sleep: async () => {},
    });
    adapter.onEvent((e) => events.push(e));
    adapter.onLichessEvent((e) => rich.push(e));

    await adapter.connect({ token: 'lip_test' });
    await adapter.startGame({ mode: 'ai', aiLevel: 2 });

    // Initial gameFull
    gameStream1.pushJsonLine({
      type: 'gameFull',
      id: 'gRecon',
      white: { id: 'alice', name: 'Alice' },
      black: { aiLevel: 2 },
      initialFen: 'startpos',
      clock: { initial: 600000, increment: 5000 },
      state: {
        type: 'gameState',
        moves: 'e2e4',
        wtime: 595000,
        btime: 600000,
        status: 'started',
      },
    });
    await flushAsync();
    expect(events.filter((e) => e.type === 'gameStart')).toHaveLength(1);

    // Drop game stream -> reconnect opens gameStream2
    gameStream1.close();
    await flushAsync(5);
    expect(gameStreamCount).toBe(2);

    // Reconnect sends gameFull with a missed opponent move (e7e5) and a draw offer
    gameStream2.pushJsonLine({
      type: 'gameFull',
      id: 'gRecon',
      white: { id: 'alice', name: 'Alice' },
      black: { aiLevel: 2 },
      initialFen: 'startpos',
      clock: { initial: 600000, increment: 5000 },
      state: {
        type: 'gameState',
        moves: 'e2e4 e7e5',
        wtime: 595000,
        btime: 591000,
        status: 'started',
        bdraw: true,
      },
    });
    await flushAsync();

    // Must NOT emit a second gameStart!
    expect(events.filter((e) => e.type === 'gameStart')).toHaveLength(1);

    // Must emit gameState and rich opponentMove for the missed move
    const states = events.filter((e) => e.type === 'gameState');
    expect(states).toHaveLength(1);
    expect(states[0]).toMatchObject({
      gameId: 'gRecon',
      moves: ['e2e4', 'e7e5'],
      drawOfferBy: 'b',
      clock: { wtimeMs: 595000, btimeMs: 591000, wincMs: 5000, bincMs: 5000 },
    });
    expect(rich.filter((e) => e.type === 'opponentMove')).toEqual([
      {
        type: 'opponentMove',
        gameId: 'gRecon',
        uci: 'e7e5',
        moveIndex: 1,
        moves: ['e2e4', 'e7e5'],
      },
    ]);

    await adapter.disconnect();
  });

  it('C6: connect() recovers cleanly after initial event stream failure (5xx, 429, network error) without bricking itself', async () => {
    const eventStreamOk = createControlledStream();
    let eventStreamAttempts = 0;

    const mockFetch: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') {
        eventStreamAttempts += 1;
        if (eventStreamAttempts === 1) return jsonResponse({ error: 'Upstream 503' }, 503);
        if (eventStreamAttempts === 2) throw new Error('ECONNRESET');
        return streamResponse(eventStreamOk.stream);
      }
      throw new Error(`Unexpected fetch: ${url}`);
    };

    const adapter = new LichessPlatformAdapter({ fetchFn: mockFetch, storage: new MemoryStorage() });

    await expect(adapter.connect({ token: 'lip_test' })).rejects.toThrow(/503/);
    expect(adapter.isConnected()).toBe(false);

    await expect(adapter.connect()).rejects.toThrow(/ECONNRESET/);
    expect(adapter.isConnected()).toBe(false);

    // Third attempt succeeds cleanly
    await expect(adapter.connect()).resolves.toBeUndefined();
    expect(adapter.isConnected()).toBe(true);
    expect(eventStreamAttempts).toBe(3);

    await adapter.disconnect();
  });

  it('H13: parseNdjsonStream resets idle timeout on keepalive newlines and throws STREAM_IDLE_TIMEOUT when silent; adapter auto-reconnects', async () => {
    // 1. Keepalive newline resets idle timer, then silence triggers STREAM_IDLE_TIMEOUT
    const ctrl = createControlledStream();
    const received: unknown[] = [];

    const consumePromise = (async () => {
      for await (const item of parseNdjsonStream(ctrl.stream, { idleTimeoutMs: 60 })) {
        received.push(item);
      }
    })();

    // Wait 30ms, push keepalive '\n' (resets timer), wait 30ms, push JSON, then let it time out
    await new Promise((r) => setTimeout(r, 30));
    ctrl.pushText('\n');
    await new Promise((r) => setTimeout(r, 30));
    ctrl.pushJsonLine({ ok: true });

    await expect(consumePromise).rejects.toMatchObject({ code: 'STREAM_IDLE_TIMEOUT' });
    expect(received).toEqual([{ ok: true }]);
    expect(ctrl.isCanceled()).toBe(true);

    // 2. Adapter reconnects automatically when /api/stream/event goes silent past streamIdleTimeoutMs
    const createdStreams: ControlledStream[] = [];
    let opens = 0;

    const adapter = new LichessPlatformAdapter({
      storage: new MemoryStorage(),
      streamIdleTimeoutMs: 40,
      reconnectBaseDelayMs: 5,
      sleep: async () => {},
      fetchFn: async (input) => {
        const url = new URL(String(input));
        if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
        if (url.pathname === '/api/stream/event') {
          opens += 1;
          const next = createControlledStream();
          createdStreams.push(next);
          return streamResponse(next.stream);
        }
        throw new Error(`Unexpected: ${url}`);
      },
    });

    await adapter.connect({ token: 'lip_test' });
    expect(opens).toBe(1);

    await new Promise((r) => setTimeout(r, 70));
    expect(opens).toBeGreaterThanOrEqual(2);
    expect(createdStreams[0]!.isCanceled()).toBe(true);

    await adapter.disconnect();
  });

  it('H14: gameFinish defers gameOver while game stream is active so final gameState wins, and parses winner in fallback', async () => {
    const eventStream = createControlledStream();
    const gameStream1 = createControlledStream();
    const gameStream2 = createControlledStream();

    const mockFetch: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/board/game/stream/gRace1') return streamResponse(gameStream1.stream);
      if (url.pathname === '/api/board/game/stream/gRace2') return streamResponse(gameStream2.stream);
      throw new Error(`Unexpected: ${url}`);
    };

    const events: PlatformEvent[] = [];
    const adapter = new LichessPlatformAdapter({
      fetchFn: mockFetch,
      storage: new MemoryStorage(),
      autoAttachOngoingGames: false,
      gameFinishFallbackDelayMs: 50,
    });
    adapter.onEvent((e) => events.push(e));

    await adapter.connect({ token: 'lip_test' });

    // Case 1: gameFinish arrives BEFORE final gameState -> final gameState delivers moves & winner cleanly
    adapter.openGameStream('gRace1');
    await flushAsync();
    gameStream1.pushJsonLine({
      type: 'gameFull',
      id: 'gRace1',
      white: { id: 'alice', name: 'Alice' },
      black: { id: 'bob', name: 'Bob' },
      initialFen: 'startpos',
      state: { type: 'gameState', moves: 'e2e4', status: 'started' },
    });
    await flushAsync();

    // Event stream delivers gameFinish first
    eventStream.pushJsonLine({
      type: 'gameFinish',
      game: { gameId: 'gRace1', status: { name: 'mate' }, winner: 'black' },
    });
    await flushAsync();

    // Not emitted yet because game stream is still active!
    expect(events.filter((e) => e.type === 'gameOver')).toHaveLength(0);
    expect(gameStream1.isCanceled()).toBe(false);

    // Final gameState arrives 10ms later with the checkmate move
    gameStream1.pushJsonLine({
      type: 'gameState',
      moves: 'e2e4 f7f6 d2d4 g7g5 d1h5',
      status: 'mate',
      winner: 'white',
    });
    await flushAsync();

    const over1 = events.filter((e) => e.type === 'gameOver');
    expect(over1).toHaveLength(1);
    expect(over1[0]).toMatchObject({ gameId: 'gRace1', status: 'mate', winner: 'w' });

    // Wait past fallback delay to ensure no duplicate gameOver fires
    await new Promise((r) => setTimeout(r, 80));
    expect(events.filter((e) => e.type === 'gameOver')).toHaveLength(1);

    // Case 2: gameFinish arrives and game stream never sends terminal gameState -> fallback fires with parsed winner!
    adapter.openGameStream('gRace2');
    await flushAsync();
    gameStream2.pushJsonLine({
      type: 'gameFull',
      id: 'gRace2',
      white: { id: 'alice', name: 'Alice' },
      black: { id: 'bob', name: 'Bob' },
      initialFen: 'startpos',
      state: { type: 'gameState', moves: 'e2e4', status: 'started' },
    });
    await flushAsync();

    eventStream.pushJsonLine({
      type: 'gameFinish',
      game: { gameId: 'gRace2', status: { name: 'resign' }, winner: 'black' },
    });
    await new Promise((r) => setTimeout(r, 90));

    const over2 = events.filter((e) => e.type === 'gameOver' && e.gameId === 'gRace2');
    expect(over2).toHaveLength(1);
    expect(over2[0]).toMatchObject({ gameId: 'gRace2', status: 'resign', winner: 'b' });

    await adapter.disconnect();
  });

  it('H15: startPublicSeek cancels reader on abort, ignores pre-existing ongoing gameStart, and rejects with SEEK_ENDED if stream closes cleanly', async () => {
    const eventStream = createControlledStream();
    const seekStream1 = createControlledStream();
    const seekStream2 = createControlledStream();
    const newGameStream = createControlledStream();
    let seekCount = 0;

    const mockFetch: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/board/seek') {
        seekCount += 1;
        return streamResponse(seekCount === 1 ? seekStream1.stream : seekStream2.stream);
      }
      if (url.pathname === '/api/board/game/stream/freshSeekGame') {
        return streamResponse(newGameStream.stream);
      }
      throw new Error(`Unexpected: ${url}`);
    };

    const adapter = new LichessPlatformAdapter({
      fetchFn: mockFetch,
      storage: new MemoryStorage(),
      autoAttachOngoingGames: false,
      seekEndGraceMs: 40,
    });
    await adapter.connect({ token: 'lip_test' });

    // Pre-existing ongoing game is in snapshot before seek starts
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: { gameId: 'preExistingCorr', compat: { board: true } },
    });
    await flushAsync();
    expect(adapter.getOngoingGames().map((g) => g.gameId)).toEqual(['preExistingCorr']);

    // Start seek 1
    const seek1 = adapter.startGame({
      mode: 'seek',
      timeControl: { initialSeconds: 600, incrementSeconds: 5 },
    });
    await flushAsync();

    // Re-emitted gameStart for preExistingCorr MUST be ignored by the seek waiter!
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: { gameId: 'preExistingCorr', compat: { board: true } },
    });
    await flushAsync();
    expect(seekStream1.isCanceled()).toBe(false);

    // Genuine new game resolves seek 1 AND cancels the seek stream reader!
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: { gameId: 'freshSeekGame', compat: { board: true } },
    });
    await expect(seek1).resolves.toEqual({ gameId: 'freshSeekGame' });
    await flushAsync();
    expect(seekStream1.isCanceled()).toBe(true);

    // Start seek 2: server closes seek stream cleanly without matching -> SEEK_ENDED after grace window
    const seek2 = adapter.startGame({
      mode: 'seek',
      timeControl: { initialSeconds: 900, incrementSeconds: 10 },
    });
    await flushAsync();
    seekStream2.close();

    await expect(seek2).rejects.toMatchObject({ code: 'SEEK_ENDED' });

    await adapter.disconnect();
  });

  it('H16: skips unsupported variants (Chess960) on auto-attach, emits UNSUPPORTED_VARIANT on explicit attach, and handles takebacks via LCP diff', async () => {
    const eventStream = createControlledStream();
    const variantStream = createControlledStream();
    const takebackStream = createControlledStream();

    const mockFetch: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/board/game/stream/g960Direct') {
        return streamResponse(variantStream.stream);
      }
      if (url.pathname === '/api/board/game/stream/gTakeback') {
        return streamResponse(takebackStream.stream);
      }
      throw new Error(`Unexpected: ${url}`);
    };

    const events: PlatformEvent[] = [];
    const rich: LichessRichEvent[] = [];
    const adapter = new LichessPlatformAdapter({
      fetchFn: mockFetch,
      storage: new MemoryStorage(),
      autoAttachOngoingGames: true,
    });
    adapter.onEvent((e) => events.push(e));
    adapter.onLichessEvent((e) => rich.push(e));

    await adapter.connect({ token: 'lip_test' });

    // Chess960 game in event stream must NOT auto-attach
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: {
        gameId: 'g960Snap',
        variant: { key: 'chess960', name: 'Chess960' },
        compat: { board: true },
      },
    });
    await flushAsync();
    expect(adapter.getActiveGameId()).toBeNull();

    // Explicit reconnect to known Chess960 game rejects with UNSUPPORTED_VARIANT
    await expect(adapter.reconnectToOngoingGame('g960Snap')).rejects.toMatchObject({
      code: 'UNSUPPORTED_VARIANT',
    });

    // Explicit openGameStream where gameFull reports Chess960 emits UNSUPPORTED_VARIANT and closes stream
    adapter.openGameStream('g960Direct');
    await flushAsync();
    variantStream.pushJsonLine({
      type: 'gameFull',
      id: 'g960Direct',
      variant: { key: 'chess960', name: 'Chess960' },
      white: { id: 'alice', name: 'Alice' },
      black: { id: 'bob', name: 'Bob' },
      initialFen: 'startpos',
      state: { type: 'gameState', moves: '', status: 'started' },
    });
    await flushAsync();
    expect(events.some((e) => e.type === 'error' && e.code === 'UNSUPPORTED_VARIANT')).toBe(true);
    expect(adapter.getActiveGameId()).toBeNull();
    expect(variantStream.isCanceled()).toBe(true);

    // Takeback LCP diff on standard game
    adapter.openGameStream('gTakeback');
    await flushAsync();
    takebackStream.pushJsonLine({
      type: 'gameFull',
      id: 'gTakeback',
      variant: { key: 'standard', name: 'Standard' },
      white: { id: 'alice', name: 'Alice' },
      black: { id: 'bob', name: 'Bob' },
      initialFen: 'startpos',
      state: { type: 'gameState', moves: 'e2e4 e7e5 g1f3', status: 'started' },
    });
    await flushAsync();

    // Takeback shortens moves from 3 -> 1 (no bogus opponentMove!)
    rich.length = 0;
    takebackStream.pushJsonLine({
      type: 'gameState',
      moves: 'e2e4',
      status: 'started',
    });
    await flushAsync();
    expect(rich.filter((e) => e.type === 'opponentMove')).toEqual([]);
    expect(events.filter((e) => e.type === 'gameState').at(-1)).toMatchObject({
      moves: ['e2e4'],
    });

    // Opponent plays replacement move c7c5 -> emits opponentMove at index 1!
    takebackStream.pushJsonLine({
      type: 'gameState',
      moves: 'e2e4 c7c5',
      status: 'started',
    });
    await flushAsync();
    expect(rich.filter((e) => e.type === 'opponentMove')).toEqual([
      {
        type: 'opponentMove',
        gameId: 'gTakeback',
        uci: 'c7c5',
        moveIndex: 1,
        moves: ['e2e4', 'c7c5'],
      },
    ]);

    // Simultaneous takeback + replacement in a single gameState (diverged move at index 1)
    rich.length = 0;
    takebackStream.pushJsonLine({
      type: 'gameState',
      moves: 'e2e4 d7d5',
      status: 'started',
    });
    await flushAsync();
    expect(rich.filter((e) => e.type === 'opponentMove')).toEqual([
      {
        type: 'opponentMove',
        gameId: 'gTakeback',
        uci: 'd7d5',
        moveIndex: 1,
        moves: ['e2e4', 'd7d5'],
      },
    ]);

    await adapter.disconnect();
  });

  it('M12: fails closed on missing OAuth state, uses sessionStorage by default when available, and catches storage exceptions', async () => {
    // 1. Missing storedState or returnedState -> OAUTH_STATE_MISMATCH (fail-closed)
    const storage = new MemoryStorage();
    const adapter1 = new LichessPlatformAdapter({ storage });

    // No startOAuthLogin called (storedState is null)
    await expect(
      adapter1.handleOAuthCallback('https://app.test/cb?code=abc&state=some-state')
    ).rejects.toMatchObject({ code: 'OAUTH_STATE_MISMATCH' });

    // startOAuthLogin called, but callback omits `state` param
    await adapter1.startOAuthLogin('client-1', 'https://app.test/cb');
    await expect(
      adapter1.handleOAuthCallback('https://app.test/cb?code=abc')
    ).rejects.toMatchObject({ code: 'OAUTH_STATE_MISMATCH' });

    // 2. When no storage is explicitly passed, uses sessionStorage for PKCE/state & localStorage for token
    const fakeLocal = new MemoryStorage();
    const fakeSession = new MemoryStorage();
    const origLocal = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
    const origSession = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
    Object.defineProperty(globalThis, 'localStorage', { value: fakeLocal, configurable: true });
    Object.defineProperty(globalThis, 'sessionStorage', { value: fakeSession, configurable: true });
    try {
      const adapter2 = new LichessPlatformAdapter({
        fetchFn: async () => jsonResponse({ access_token: 'lip_tok_session', token_type: 'Bearer' }),
      });
      const started = await adapter2.startOAuthLogin('c2', 'https://app.test/cb');
      expect(fakeSession.getItem(LICHESS_STORAGE_KEYS.pkceVerifier)).toBe(started.codeVerifier);
      expect(fakeSession.getItem(LICHESS_STORAGE_KEYS.oauthState)).toBe(started.state);
      expect(fakeLocal.getItem(LICHESS_STORAGE_KEYS.pkceVerifier)).toBeNull();
      expect(fakeLocal.getItem(LICHESS_STORAGE_KEYS.oauthState)).toBeNull();

      await adapter2.handleOAuthCallback(
        `https://app.test/cb?code=xyz&state=${encodeURIComponent(started.state)}`
      );
      expect(fakeLocal.getItem(LICHESS_STORAGE_KEYS.token)).toBe('lip_tok_session');
      expect(fakeSession.getItem(LICHESS_STORAGE_KEYS.oauthState)).toBeNull();
    } finally {
      if (origLocal) Object.defineProperty(globalThis, 'localStorage', origLocal);
      else delete (globalThis as { localStorage?: unknown }).localStorage;
      if (origSession) Object.defineProperty(globalThis, 'sessionStorage', origSession);
      else delete (globalThis as { sessionStorage?: unknown }).sessionStorage;
    }

    // 3. Throwing storage never crashes adapter methods
    const throwingStorage: StorageLike = {
      getItem: () => {
        throw new Error('Quota / Private mode blocked');
      },
      setItem: () => {
        throw new Error('Quota / Private mode blocked');
      },
      removeItem: () => {
        throw new Error('Quota / Private mode blocked');
      },
    };
    expect(() => {
      const a = new LichessPlatformAdapter({ storage: throwingStorage });
      a.setPersonalToken('lip_ok');
      expect(a.isAuthenticated()).toBe(true);
      a.setPersonalToken(null);
      expect(a.isAuthenticated()).toBe(false);
    }).not.toThrow();
  });

  it('M15 & L9: deduplicates concurrent connect(), disconnects on token swap, clears state on fatal 4xx & disconnect, and emits disconnected on mid-session 401', async () => {
    const eventStream1 = createControlledStream();
    const eventStream2 = createControlledStream();
    const gameStream = createControlledStream();
    let accountCalls = 0;
    let eventCalls = 0;

    const mockFetch: typeof fetch = async (input, init) => {
      const url = new URL(String(input));
      const auth = new Headers(init?.headers).get('Authorization');
      if (url.pathname === '/api/account') {
        accountCalls += 1;
        await new Promise((r) => setTimeout(r, 10));
        return jsonResponse({
          id: auth === 'Bearer tok_b' ? 'bob' : 'alice',
          username: auth === 'Bearer tok_b' ? 'Bob' : 'Alice',
        });
      }
      if (url.pathname === '/api/stream/event') {
        eventCalls += 1;
        if (auth === 'Bearer tok_a') return streamResponse(eventStream1.stream);
        if (eventCalls === 2) return streamResponse(eventStream2.stream);
        // Mid-session 401 after eventStream2 drops!
        return jsonResponse({ error: 'Token revoked' }, 401);
      }
      if (url.pathname === '/api/board/game/stream/g401') {
        return jsonResponse({ error: 'Invalid token' }, 401);
      }
      if (url.pathname === '/api/board/game/stream/gLive') {
        return streamResponse(gameStream.stream);
      }
      throw new Error(`Unexpected: ${url}`);
    };

    const events: PlatformEvent[] = [];
    const adapter = new LichessPlatformAdapter({
      fetchFn: mockFetch,
      storage: new MemoryStorage(),
      autoAttachOngoingGames: false,
      sleep: async () => {},
    });
    adapter.onEvent((e) => events.push(e));

    // Concurrent connect() calls deduplicate into a single /api/account + /api/stream/event
    await Promise.all([adapter.connect({ token: 'tok_a' }), adapter.connect({ token: 'tok_a' })]);
    expect(accountCalls).toBe(1);
    expect(eventCalls).toBe(1);

    // Populate ongoingGames & incomingChallenges for Account A
    eventStream1.pushJsonLine({ type: 'gameStart', game: { gameId: 'aliceGame', compat: { board: true } } });
    eventStream1.pushJsonLine({ type: 'challenge', challenge: { id: 'aliceChal' } });
    await flushAsync();
    expect(adapter.getOngoingGames()).toHaveLength(1);
    expect(adapter.getIncomingChallenges()).toHaveLength(1);

    // Fatal 401 on game stream clears activeGameId and emits AUTH_FAILED
    adapter.openGameStream('g401');
    await flushAsync();
    expect(adapter.getActiveGameId()).toBeNull();
    expect(events.some((e) => e.type === 'error' && e.code === 'AUTH_FAILED')).toBe(true);

    // Token swap via connect({ token: 'tok_b' }) disconnects tok_a and clears Alice's games/challenges
    await adapter.connect({ token: 'tok_b' });
    expect(eventStream1.isCanceled()).toBe(true);
    expect(adapter.getOngoingGames()).toEqual([]);
    expect(adapter.getIncomingChallenges()).toEqual([]);
    expect(events.some((e) => e.type === 'connected' && e.username === 'Bob')).toBe(true);

    // Open a live game stream, then drop eventStream2 so reconnect hits mid-session 401 (L9)
    adapter.openGameStream('gLive');
    await flushAsync();
    expect(adapter.getActiveGameId()).toBe('gLive');

    const disconnectEventsBefore = events.filter((e) => e.type === 'disconnected').length;
    eventStream2.close();
    await flushAsync(6);

    expect(adapter.isConnected()).toBe(false);
    expect(adapter.getActiveGameId()).toBeNull();
    expect(gameStream.isCanceled()).toBe(true);
    expect(events.filter((e) => e.type === 'disconnected').length).toBe(disconnectEventsBefore + 1);
  });

  it('separates outgoing and incoming friend challenges and clears outgoing state on cancelChallenge', async () => {
    const eventStream = createControlledStream();
    let cancelHits = 0;

    const fetchFn: typeof fetch = async (input) => {
      const url = new URL(typeof input === 'string' ? input : input.toString());
      if (url.pathname === '/api/account') {
        return jsonResponse({ id: 'alice', username: 'Alice' });
      }
      if (url.pathname === '/api/stream/event') {
        return streamResponse(eventStream.stream);
      }
      if (url.pathname === '/api/challenge/Bob') {
        return jsonResponse({
          challenge: {
            id: 'outChal99',
            direction: 'out',
            challenger: { id: 'alice', name: 'Alice' },
            destUser: { id: 'bob', name: 'Bob' },
            rated: false,
            timeControl: { type: 'clock', limit: 900, increment: 10, show: '15+10' },
          },
        });
      }
      if (url.pathname === '/api/challenge/outChal99/cancel') {
        cancelHits += 1;
        return jsonResponse({ ok: true });
      }
      return jsonResponse({}, 404);
    };

    const adapter = new LichessPlatformAdapter({ fetchFn, storage: new MemoryStorage() });
    await adapter.connect({ token: 'tok_alice' });

    const startPromise = adapter.startGame({
      mode: 'challenge',
      opponentUsername: 'Bob',
      color: 'random',
      timeControl: { initialSeconds: 900, incrementSeconds: 10, rated: false },
    });
    const startRejection = startPromise.catch((err: unknown) => err);
    await flushAsync();

    // Outgoing challenge is tracked in getOutgoingChallenges(), NOT getIncomingChallenges()
    expect(adapter.getOutgoingChallenges().map((c) => c.id)).toEqual(['outChal99']);
    expect(adapter.getIncomingChallenges()).toEqual([]);

    // Echo of Alice's own challenge on /api/stream/event stays in outgoingChallenges
    eventStream.pushJsonLine({
      type: 'challenge',
      challenge: {
        id: 'outChal99',
        challenger: { id: 'alice', name: 'Alice' },
        destUser: { id: 'bob', name: 'Bob' },
      },
    });
    // Genuine incoming challenge from Carol appears in incomingChallenges
    eventStream.pushJsonLine({
      type: 'challenge',
      challenge: {
        id: 'inChal42',
        direction: 'in',
        challenger: { id: 'carol', name: 'Carol', rating: 1420 },
        destUser: { id: 'alice', name: 'Alice' },
      },
    });
    await flushAsync();

    expect(adapter.getOutgoingChallenges().map((c) => c.id)).toEqual(['outChal99']);
    expect(adapter.getIncomingChallenges().map((c) => c.id)).toEqual(['inChal42']);

    // Canceling outgoing challenge removes it cleanly and rejects pending startGame with CHALLENGE_CANCELED
    await adapter.cancelChallenge('outChal99');
    expect(cancelHits).toBe(1);
    expect(adapter.getOutgoingChallenges()).toEqual([]);
    const err = (await startRejection) as LichessApiError;
    expect(err.code).toBe('CHALLENGE_CANCELED');

    await adapter.disconnect();
  });

  it('attaches game stream on acceptChallenge even when autoAttachOngoingGames is false', async () => {
    const eventStream = createControlledStream();
    const gameStream = createControlledStream();
    let gameStreamOpens = 0;

    const fetchFn: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/challenge/friendGame77/accept') return jsonResponse({ ok: true });
      if (url.pathname === '/api/board/game/stream/friendGame77') {
        gameStreamOpens += 1;
        return streamResponse(gameStream.stream);
      }
      return jsonResponse({}, 404);
    };

    const adapter = new LichessPlatformAdapter({
      fetchFn,
      storage: new MemoryStorage(),
      autoAttachOngoingGames: false,
    });
    await adapter.connect({ token: 'tok_alice' });

    // Background ongoing game should NOT stealth-open while autoAttachOngoingGames is false
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: { gameId: 'oldGame1', compat: { board: true } },
    });
    eventStream.pushJsonLine({
      type: 'challenge',
      challenge: {
        id: 'friendGame77',
        direction: 'in',
        challenger: { id: 'bob', name: 'Bob' },
      },
    });
    await flushAsync();
    expect(gameStreamOpens).toBe(0);

    // Explicitly accepting friend's challenge MUST attach when gameStart arrives
    await adapter.acceptChallenge('friendGame77');
    eventStream.pushJsonLine({
      type: 'gameStart',
      game: { gameId: 'friendGame77', compat: { board: true } },
    });
    await flushAsync();
    expect(gameStreamOpens).toBe(1);
    expect(adapter.getIncomingChallenges()).toEqual([]);

    await adapter.disconnect();
  });

  it('cleans up local outgoing challenge state when cancelChallenge returns HTTP 404 (expired)', async () => {
    const eventStream = createControlledStream();
    const fetchFn: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(eventStream.stream);
      if (url.pathname === '/api/challenge/Bob') {
        return jsonResponse({
          challenge: { id: 'expired404', direction: 'out', destUser: { name: 'Bob' } },
        });
      }
      if (url.pathname === '/api/challenge/expired404/cancel') {
        return jsonResponse({ error: 'Not found' }, 404);
      }
      return jsonResponse({}, 404);
    };

    const adapter = new LichessPlatformAdapter({ fetchFn, storage: new MemoryStorage() });
    await adapter.connect({ token: 'tok_alice' });

    const startPromise = adapter.startGame({
      mode: 'challenge',
      opponentUsername: 'Bob',
      color: 'white',
    });
    const startRejection = startPromise.catch((err: unknown) => err);
    await flushAsync();
    expect(adapter.getOutgoingChallenges().map((c) => c.id)).toEqual(['expired404']);

    await expect(adapter.cancelChallenge('expired404')).resolves.toBeUndefined();
    expect(adapter.getOutgoingChallenges()).toEqual([]);
    const err = (await startRejection) as LichessApiError;
    expect(err.code).toBe('CHALLENGE_CANCELED');

    await adapter.disconnect();
  });
});


/* ============================================================================
 * Friend challenge keep-alive, reconnect status and untimed games
 * ========================================================================== */

describe('LichessPlatformAdapter — challenges that wait, streams that recover', () => {
  function setup(extra: (url: URL, init?: RequestInit) => Response | null = () => null) {
    const events = createControlledStream();
    const challenge = createControlledStream();
    let challengeBody = '';
    const fetchFn: typeof fetch = async (input, init) => {
      const url = new URL(typeof input === 'string' ? input : input.toString());
      const custom = extra(url, init);
      if (custom) return custom;
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') return streamResponse(events.stream);
      if (url.pathname === '/api/challenge/Bob') {
        challengeBody = String(init?.body);
        return streamResponse(challenge.stream);
      }
      if (url.pathname.endsWith('/cancel')) return jsonResponse({ ok: true });
      return jsonResponse({}, 404);
    };
    const adapter = new LichessPlatformAdapter({ fetchFn, storage: new MemoryStorage() });
    return { adapter, events, challenge, body: () => new URLSearchParams(challengeBody) };
  }
  const invite = {
    mode: 'challenge',
    opponentUsername: 'Bob',
    timeControl: { initialSeconds: 900, incrementSeconds: 10, rated: false },
  } as const;

  it('keeps a friend challenge open until it is resolved, and reports when it lapses', async () => {
    const { adapter, events, challenge, body } = setup();
    await adapter.connect({ token: 't' });
    const outcome = adapter.startGame(invite).catch((err: unknown) => err);
    await flushAsync();
    challenge.pushJsonLine({ id: 'c1', destUser: { id: 'bob', name: 'Bob' } });
    await flushAsync();

    expect(body().get('keepAliveStream')).toBe('true');
    expect(adapter.getOutgoingChallenges().map((c) => c.id)).toEqual(['c1']);
    expect(challenge.isCanceled()).toBe(false);

    events.pushJsonLine({ type: 'challengeCanceled', challenge: { id: 'c1', destUser: { name: 'Bob' } } });
    await flushAsync();
    expect(await outcome).toMatchObject({ code: 'CHALLENGE_EXPIRED' });
    expect(challenge.isCanceled()).toBe(true);
    await adapter.disconnect();
  });

  it('treats the echo of our own cancel as a user cancel, not an expiry', async () => {
    let echo = () => {};
    const { adapter, events, challenge } = setup((url) => {
      if (url.pathname.endsWith('/cancel')) echo();
      return null;
    });
    echo = () => events.pushJsonLine({ type: 'challengeCanceled', challenge: { id: 'c1' } });
    await adapter.connect({ token: 't' });
    const outcome = adapter.startGame(invite).catch((err: unknown) => err);
    await flushAsync();
    challenge.pushJsonLine({ id: 'c1' });
    await flushAsync();
    await adapter.cancelChallenge('c1');
    expect(await outcome).toMatchObject({ code: 'CHALLENGE_CANCELED' });
    expect(challenge.isCanceled()).toBe(true);
    await adapter.disconnect();
  });

  it('announces when a dropped event stream is back', async () => {
    const second = createControlledStream();
    let opens = 0;
    const events = createControlledStream();
    const fetchFn: typeof fetch = async (input) => {
      const url = new URL(String(input));
      if (url.pathname === '/api/account') return jsonResponse({ id: 'alice', username: 'Alice' });
      if (url.pathname === '/api/stream/event') {
        opens += 1;
        return streamResponse(opens === 1 ? events.stream : second.stream);
      }
      return jsonResponse({}, 404);
    };
    const adapter = new LichessPlatformAdapter({
      fetchFn,
      storage: new MemoryStorage(),
      sleep: async () => {},
    });
    const statuses: string[] = [];
    adapter.onLichessEvent((e) => {
      if (e.type === 'status') statuses.push(e.status);
    });
    await adapter.connect({ token: 't' });
    statuses.length = 0;
    events.error(new Error('network down'));
    await flushAsync(6);
    expect(opens).toBe(2);
    expect(statuses).toEqual(['reconnecting', 'connected']);
    await adapter.disconnect();
  });

  it('reports no clock for an untimed game', async () => {
    const game = createControlledStream();
    const { adapter } = setup((url) =>
      url.pathname === '/api/board/game/stream/g1' ? streamResponse(game.stream) : null
    );
    const seen: PlatformEvent[] = [];
    adapter.onEvent((e) => seen.push(e));
    await adapter.connect({ token: 't' });
    await adapter.reconnectToOngoingGame('g1');
    game.pushJsonLine({
      type: 'gameFull',
      id: 'g1',
      variant: { key: 'standard' },
      white: { id: 'alice', name: 'Alice' },
      black: { id: 'bob', name: 'Bob' },
      initialFen: 'startpos',
      state: {
        type: 'gameState',
        moves: '',
        wtime: 2147483647,
        btime: 2147483647,
        winc: 0,
        binc: 0,
        status: 'started',
      },
    });
    await flushAsync();
    const start = seen.find((e) => e.type === 'gameStart');
    expect(start).toBeDefined();
    expect(start && 'clock' in start ? start.clock : null).toBeUndefined();
    await adapter.disconnect();
  });
});
