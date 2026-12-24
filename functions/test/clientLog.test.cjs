const test = require('node:test');
const assert = require('node:assert/strict');
const { createClientLogHandler, validateClientLogBatch } = require('../lib/clientLog.js');
const { isAllowedOrigin, extractClientIp } = require('../lib/index.js');
const { SlidingWindowRateLimiter } = require('../lib/validation.js');

function createMockRes() {
  const headers = {};
  let statusCode = 200;
  let jsonBody = null;
  let textBody = null;
  const res = {
    set(k, v) {
      headers[k.toLowerCase()] = v;
      return res;
    },
    status(code) {
      statusCode = code;
      return res;
    },
    json(payload) {
      jsonBody = payload;
      return res;
    },
    send(body) {
      textBody = body;
      return res;
    },
    get statusCode() {
      return statusCode;
    },
    get jsonBody() {
      return jsonBody;
    },
    get textBody() {
      return textBody;
    },
    headers,
  };
  return res;
}

test('validateClientLogBatch keeps cancelled moves and their reason', () => {
  const data = { uci: 'c3e4', reason: 'board_went_back', pOnTarget: 0.99 };
  const result = validateClientLogBatch({
    sessionId: 'sess-1',
    events: [{ type: 'send_canceled', severity: 'info', ts: 1700000000000, data }],
  });
  assert.equal(result.ok, true);
  assert.deepEqual(result.value.events[0].data, data);
});

test('validateClientLogBatch sanitizes events and drops unknown event types', () => {
  const result = validateClientLogBatch({
    sessionId: 'sess-123',
    appVersion: '0.1.0',
    displayMode: 'standalone',
    events: [
      {
        type: 'vision_metrics',
        severity: 'info',
        ts: 1700000000000,
        data: { p50Ms: 24.123456, localMoves: 5, hydrogenCalls: 1, nested: { ignore: true } },
      },
      {
        type: 'unknown_type',
        severity: 'info',
        ts: 1700000000001,
        data: {},
      },
    ],
  });

  assert.equal(result.ok, true);
  assert.equal(result.value.events.length, 1);
  assert.equal(result.value.events[0].type, 'vision_metrics');
  assert.equal(result.value.events[0].data.p50Ms, 24.123);
  assert.equal('nested' in result.value.events[0].data, false);
});

test('validateClientLogBatch keeps every field of a full cloud-call record (more than 24 keys)', () => {
  const data = Object.fromEntries(Array.from({ length: 34 }, (_, i) => [`k${i}`, i]));
  const result = validateClientLogBatch({
    sessionId: 's',
    events: [{ type: 'hydrogen_call', severity: 'info', ts: 1, data }],
  });
  assert.equal(result.ok, true);
  assert.deepEqual(result.value.events[0].data, data);
});

test('createClientLogHandler enforces App Check, nests untrusted data (no log field injection), and emits structured logs', async () => {
  const logged = [];
  const handler = createClientLogHandler({
    isAllowedOrigin,
    extractClientIp,
    verifyAppCheckToken: async (token) => token === 'valid-token',
    requireAppCheck: true,
    logSink: {
      info: (msg, data) => logged.push({ level: 'info', msg, data }),
      warn: (msg, data) => logged.push({ level: 'warn', msg, data }),
      error: (msg, data) => logged.push({ level: 'error', msg, data }),
    },
  });

  // Missing App Check -> 401
  const res401 = createMockRes();
  await handler(
    {
      method: 'POST',
      headers: { origin: 'https://otb-chess-cam.web.app' },
      body: {
        sessionId: 's1',
        events: [{ type: 'tts_error', severity: 'error', ts: 123, data: { error: 'synthesis-failed' } }],
      },
      ip: '1.2.3.4',
    },
    res401
  );
  assert.equal(res401.statusCode, 401);

  // Valid App Check with attempted top-level log field injection -> nested under `data`
  const res200 = createMockRes();
  await handler(
    {
      method: 'POST',
      headers: {
        origin: 'https://otb-chess-cam.web.app',
        'x-firebase-appcheck': 'valid-token',
        'user-agent': 'Android Chrome Test',
      },
      body: {
        sessionId: 's1',
        appVersion: '0.1.0',
        displayMode: 'standalone',
        events: [
          {
            type: 'hydrogen_call',
            severity: 'info',
            ts: 123456,
            data: {
              eventType: 'forged',
              sessionId: 'forged-session',
              severity: 'CRITICAL',
              mode: 'disambiguate',
              triggerReason: 'your_turn_uncertain',
              latencyMs: 1800,
            },
          },
          {
            type: 'tts_error',
            severity: 'error',
            ts: 123457,
            data: { error: 'synthesis-failed', voiceCount: 0 },
          },
        ],
      },
      ip: '1.2.3.4',
    },
    res200
  );
  assert.equal(res200.statusCode, 200);
  assert.deepEqual(res200.jsonBody, { ok: true, accepted: 2 });
  assert.equal(logged.length, 2);
  assert.equal(logged[0].msg, 'client_hydrogen_call');
  assert.equal(logged[0].level, 'info');
  // Server-controlled top-level fields cannot be overwritten by client data
  assert.equal(logged[0].data.eventType, 'hydrogen_call');
  assert.equal(logged[0].data.sessionId, 's1');
  assert.equal(logged[0].data.severity, undefined);
  assert.equal(logged[0].data.data.triggerReason, 'your_turn_uncertain');
  assert.equal(logged[1].msg, 'client_tts_error');
  assert.equal(logged[1].level, 'error');
  assert.equal(logged[1].data.data.voiceCount, 0);
});

test('createClientLogHandler enforces OPTIONS origin, 405, 413 chunked body cap, and 429 rate limit', async () => {
  const handler = createClientLogHandler({
    isAllowedOrigin,
    extractClientIp,
    verifyAppCheckToken: async (token) => token === 'valid-token',
    requireAppCheck: true,
    rateLimiter: new SlidingWindowRateLimiter(2, 10),
    logSink: { info: () => {}, warn: () => {}, error: () => {} },
  });

  // OPTIONS with bogus App Check header and missing Origin -> 403
  const optMissingOrigin = createMockRes();
  await handler(
    { method: 'OPTIONS', headers: { 'x-firebase-appcheck': 'bogus' }, body: null, ip: '9.9.9.9' },
    optMissingOrigin
  );
  assert.equal(optMissingOrigin.statusCode, 403);

  // OPTIONS with allowed origin -> 204
  const optOk = createMockRes();
  await handler(
    { method: 'OPTIONS', headers: { origin: 'https://otb-chess-cam.web.app' }, body: null, ip: '9.9.9.9' },
    optOk
  );
  assert.equal(optOk.statusCode, 204);

  // Non-POST -> 405
  const res405 = createMockRes();
  await handler(
    { method: 'GET', headers: { origin: 'https://otb-chess-cam.web.app' }, body: null, ip: '9.9.9.9' },
    res405
  );
  assert.equal(res405.statusCode, 405);

  // Oversized body without rawBody or content-length -> 413
  const res413 = createMockRes();
  await handler(
    {
      method: 'POST',
      headers: { origin: 'https://otb-chess-cam.web.app', 'x-firebase-appcheck': 'valid-token' },
      body: { sessionId: 's1', events: [{ type: 'client_error', data: { blob: 'x'.repeat(40000) } }] },
      ip: '9.9.9.9',
    },
    res413
  );
  assert.equal(res413.statusCode, 413);

  // Rate limit after 2 requests -> 429 with Retry-After
  for (let i = 0; i < 2; i++) {
    const r = createMockRes();
    await handler(
      {
        method: 'POST',
        headers: { origin: 'https://otb-chess-cam.web.app', 'x-firebase-appcheck': 'valid-token' },
        body: { sessionId: 's1', events: [{ type: 'tts_test', data: { outcome: 'started' } }] },
        ip: '8.8.8.8',
      },
      r
    );
    assert.equal(r.statusCode, 200);
  }
  const res429 = createMockRes();
  await handler(
    {
      method: 'POST',
      headers: { origin: 'https://otb-chess-cam.web.app', 'x-firebase-appcheck': 'valid-token' },
      body: { sessionId: 's1', events: [{ type: 'tts_test', data: { outcome: 'started' } }] },
      ip: '8.8.8.8',
    },
    res429
  );
  assert.equal(res429.statusCode, 429);
  assert.ok(res429.headers['retry-after']);
});

test('client log accepts game_summary and promotes a sanitized gameId to the top level', async () => {
  const logged = [];
  const handler = createClientLogHandler({
    isAllowedOrigin,
    extractClientIp,
    verifyAppCheckToken: async (token) => token === 'valid-token',
    requireAppCheck: true,
    logSink: {
      info: (msg, data) => logged.push({ level: 'info', msg, data }),
      warn: (msg, data) => logged.push({ level: 'warn', msg, data }),
      error: (msg, data) => logged.push({ level: 'error', msg, data }),
    },
  });
  const res = createMockRes();
  await handler(
    {
      method: 'POST',
      headers: { origin: 'https://otb-chess-cam.web.app', 'x-firebase-appcheck': 'valid-token' },
      body: {
        sessionId: 's1',
        events: [
          {
            type: 'game_summary',
            severity: 'info',
            ts: 1,
            data: { gameId: 'maia3-1-17971<script>', plies: 2, moves_1: 'e2e4 e7e5' },
          },
          { type: 'vision_metrics', severity: 'info', ts: 2, data: { frameCount: 3 } },
        ],
      },
      ip: '1.2.3.4',
    },
    res
  );
  assert.equal(res.statusCode, 200);
  assert.equal(logged.length, 2);
  assert.equal(logged[0].msg, 'client_game_summary');
  assert.equal(logged[0].data.gameId, 'maia3-1-17971script');
  assert.equal(logged[0].data.data.moves_1, 'e2e4 e7e5');
  assert.equal(logged[1].data.gameId, null);
});
