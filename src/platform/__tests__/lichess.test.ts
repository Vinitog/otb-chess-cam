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
