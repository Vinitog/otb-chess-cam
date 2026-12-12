const test = require('node:test');
const assert = require('node:assert/strict');

const {
  extractDebugToken,
  hasOriginHeader,
  isValidBearerSecret,
  parseDebugRoute,
} = require('../lib/debugAuth.js');
const { isValidCaptureDay, isValidCaptureId } = require('../lib/debugStorage.js');
const { SlidingWindowRateLimiter } = require('../lib/validation.js');
const { visionDebug } = require('../lib/index.js');

function createMockRes() {
  const headers = {};
  let statusCode = 200;
  let body = null;
  let doneResolve;
  const done = new Promise((resolve) => {
    doneResolve = resolve;
  });

  const res = {
    set(key, value) {
      headers[String(key).toLowerCase()] = String(value);
      return res;
    },
    status(code) {
      statusCode = code;
      return res;
    },
    json(payload) {
      body = payload;
      doneResolve();
      return res;
    },
    send(payload) {
      body = payload;
      doneResolve();
      return res;
    },
  };

  return {
    res,
    done,
    get statusCode() {
      return statusCode;
    },
    get headers() {
      return headers;
    },
    get body() {
      return body;
    },
  };
}

async function invokeVisionDebug({
  method = 'GET',
  path = '/api/vision/debug/recent',
  query = {},
  headers = {},
  ip = '203.0.113.10',
} = {}) {
  const mock = createMockRes();
  const normalizedHeaders = {};
  for (const [k, v] of Object.entries(headers)) {
    normalizedHeaders[k.toLowerCase()] = v;
  }
  const req = {
    method,
    path,
    query,
    headers: normalizedHeaders,
    ip,
  };
  await visionDebug(req, mock.res);
  await mock.done;
  return mock;
}

test('isValidBearerSecret performs strict constant-time comparison', () => {
  const secret = 'a'.repeat(64);
  assert.equal(isValidBearerSecret(secret, secret), true);
  assert.equal(isValidBearerSecret(secret, `  ${secret}  `), true);
  assert.equal(isValidBearerSecret(secret, 'a'.repeat(63) + 'b'), false);
  assert.equal(isValidBearerSecret(secret, 'short'), false);
  assert.equal(isValidBearerSecret(secret, ''), false);
  assert.equal(isValidBearerSecret('', secret), false);
});

test('extractDebugToken reads Authorization Bearer or X-Debug-Token only', () => {
  assert.equal(extractDebugToken({ authorization: 'Bearer tok_123' }), 'tok_123');
  assert.equal(extractDebugToken({ authorization: 'bearer   tok_456' }), 'tok_456');
  assert.equal(extractDebugToken({ 'x-debug-token': 'tok_789' }), 'tok_789');
  assert.equal(extractDebugToken({ authorization: 'Basic dXNlcjpwYXNz' }), null);
  assert.equal(extractDebugToken({}), null);
});

test('hasOriginHeader detects browser cross-origin headers', () => {
  assert.equal(hasOriginHeader({ origin: 'https://evil.example' }), true);
  assert.equal(hasOriginHeader({ origin: 'https://otb-chess-cam.web.app' }), true);
  assert.equal(hasOriginHeader({ origin: '   ' }), false);
  assert.equal(hasOriginHeader({}), false);
});

test('parseDebugRoute parses query, path-pair, and bounded options safely', () => {
  assert.deepEqual(parseDebugRoute('/api/vision/debug/days', { limit: '200' }), {
    kind: 'days',
    limitDays: 90,
  });
  assert.deepEqual(parseDebugRoute('/api/vision/debug', {}), {
    kind: 'recent',
    day: undefined,
    limit: 20,
    includeResults: true,
  });
  assert.deepEqual(
    parseDebugRoute('/api/vision/debug/recent/', {
      day: '2026-12-09',
      limit: '500',
      includeResults: 'false',
    }),
    {
      kind: 'recent',
      day: '2026-12-09',
      limit: 50,
      includeResults: false,
    }
  );
  assert.deepEqual(parseDebugRoute('/api/vision/debug/capture/2026-12-09/abc12345', {}), {
    kind: 'capture',
    day: '2026-12-09',
    id: 'abc12345',
  });
  assert.deepEqual(parseDebugRoute('/frame/2026-12-09/%E0%A4%A', {}), {
    kind: 'frame',
    day: '2026-12-09',
    id: '',
  });
  assert.deepEqual(parseDebugRoute('/api/vision/debug/unknown', {}), {
    kind: 'not_found',
  });
});

test('capture day and id validation rejects traversal and malformed values', () => {
  assert.equal(isValidCaptureDay('2026-12-09'), true);
  assert.equal(isValidCaptureDay('../2026-12-09'), false);
  assert.equal(isValidCaptureDay('2026/12/09'), false);

  assert.equal(isValidCaptureId('ab12_cd-34ef'), true);
  assert.equal(isValidCaptureId('../secret'), false);
  assert.equal(isValidCaptureId('a/b'), false);
  assert.equal(isValidCaptureId('abc'), false);
});

test('SlidingWindowRateLimiter.peek checks threshold without consuming tokens', () => {
  const limiter = new SlidingWindowRateLimiter(2, 10);
  const t0 = 1_000_000;
  assert.equal(limiter.peek('1.2.3.4', t0).allowed, true);
  assert.equal(limiter.checkAndConsume('1.2.3.4', t0).allowed, true);
  assert.equal(limiter.peek('1.2.3.4', t0 + 100).allowed, true);
  assert.equal(limiter.checkAndConsume('1.2.3.4', t0 + 200).allowed, true);

  const locked = limiter.peek('1.2.3.4', t0 + 300);
  assert.equal(locked.allowed, false);
  assert.ok(locked.retryAfterSec >= 1);

  // Recovers after 1-minute window passes
  assert.equal(limiter.peek('1.2.3.4', t0 + 61_000).allowed, true);
});

test('visionDebug rejects cross-origin browser requests and non-GET methods', async () => {
  const originRes = await invokeVisionDebug({
    headers: { origin: 'https://attacker.example' },
    ip: '198.51.100.1',
  });
  assert.equal(originRes.statusCode, 403);
  assert.equal(originRes.headers['cache-control'], 'no-store');
  assert.equal(originRes.headers['x-content-type-options'], 'nosniff');
  assert.equal(originRes.headers['referrer-policy'], 'no-referrer');

  const postRes = await invokeVisionDebug({
    method: 'POST',
    ip: '198.51.100.2',
  });
  assert.equal(postRes.statusCode, 405);
});

test('visionDebug fails closed (503) when DEBUG_READ_TOKEN is unset', async () => {
  const prev = process.env.DEBUG_READ_TOKEN;
  delete process.env.DEBUG_READ_TOKEN;
  try {
    const res = await invokeVisionDebug({
      headers: { authorization: 'Bearer anything' },
      ip: '198.51.100.3',
    });
    assert.equal(res.statusCode, 503);
    assert.equal(res.body.ok, false);
  } finally {
    if (prev !== undefined) process.env.DEBUG_READ_TOKEN = prev;
  }
});

test('visionDebug rejects bad tokens before touching GCS and locks out brute-force IPs', async () => {
  const prevSecret = process.env.DEBUG_READ_TOKEN;
  const origFetch = global.fetch;
  let fetchCalls = 0;
  global.fetch = async () => {
    fetchCalls++;
    throw new Error('GCS must never be called on unauthorized requests');
  };
  process.env.DEBUG_READ_TOKEN = 'super-secret-256-bit-token-value-for-testing-1234567890';

  try {
    // 5 failed attempts return 401
    for (let i = 0; i < 5; i++) {
      const r = await invokeVisionDebug({
        headers: { authorization: 'Bearer wrong-token' },
        ip: '198.51.100.40',
      });
      assert.equal(r.statusCode, 401);
    }
    // 6th attempt from same IP is locked out with 429 even if token were sent
    const locked = await invokeVisionDebug({
      headers: { authorization: `Bearer ${process.env.DEBUG_READ_TOKEN}` },
      ip: '198.51.100.40',
    });
    assert.equal(locked.statusCode, 429);
    assert.ok(locked.headers['retry-after']);
    assert.equal(fetchCalls, 0);
  } finally {
    global.fetch = origFetch;
    if (prevSecret === undefined) delete process.env.DEBUG_READ_TOKEN;
    else process.env.DEBUG_READ_TOKEN = prevSecret;
  }
});

test('visionDebug serves authenticated days/capture/frame requests and rejects traversal', async () => {
  const prevSecret = process.env.DEBUG_READ_TOKEN;
  const origFetch = global.fetch;
  const token = 'valid-debug-token-abcdef1234567890abcdef1234567890';
  process.env.DEBUG_READ_TOKEN = token;

  const fakeJpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]);

  global.fetch = async (url) => {
    const u = String(url);
    if (u.startsWith('http://metadata.google.internal/')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({ access_token: 'mock-gcp-token', expires_in: 3600 }),
      };
    }
    if (u.includes('delimiter=%2F')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          prefixes: ['captures/2026-12-08/', 'captures/2026-12-09/'],
        }),
      };
    }
    if (u.includes('result.json') && u.includes('alt=media')) {
      const payload = Buffer.from(JSON.stringify({ requestId: 'req12345', verdict: 'matched_legal_move' }));
      return {
        ok: true,
        status: 200,
        headers: new Headers({ 'content-type': 'application/json' }),
        arrayBuffer: async () => payload.buffer.slice(payload.byteOffset, payload.byteOffset + payload.byteLength),
      };
    }
    if (u.includes('frame.') && !u.includes('alt=media')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          items: [{ name: 'captures/2026-12-09/req12345/frame.jpg', contentType: 'image/jpeg' }],
        }),
      };
    }
    if (u.includes('frame.jpg') && u.includes('alt=media')) {
      return {
        ok: true,
        status: 200,
        headers: new Headers({ 'content-type': 'image/jpeg' }),
        arrayBuffer: async () => fakeJpeg.buffer.slice(fakeJpeg.byteOffset, fakeJpeg.byteOffset + fakeJpeg.byteLength),
      };
    }
    return {
      ok: false,
      status: 404,
      statusText: 'Not Found',
      text: async () => 'Not Found',
    };
  };

  try {
    const daysRes = await invokeVisionDebug({
      path: '/api/vision/debug/days',
      headers: { authorization: `Bearer ${token}` },
      ip: '198.51.100.50',
    });
    assert.equal(daysRes.statusCode, 200);
    assert.deepEqual(daysRes.body, { ok: true, days: ['2026-12-09', '2026-12-08'] });

    const capRes = await invokeVisionDebug({
      path: '/api/vision/debug/capture',
      query: { day: '2026-12-09', id: 'req12345' },
      headers: { authorization: `Bearer ${token}` },
      ip: '198.51.100.50',
    });
    assert.equal(capRes.statusCode, 200);
    assert.equal(capRes.body.ok, true);
    assert.equal(capRes.body.result.verdict, 'matched_legal_move');

    const frameRes = await invokeVisionDebug({
      path: '/api/vision/debug/frame/2026-12-09/req12345',
      headers: { authorization: `Bearer ${token}` },
      ip: '198.51.100.50',
    });
    assert.equal(frameRes.statusCode, 200);
    assert.equal(frameRes.headers['content-type'], 'image/jpeg');
    assert.equal(frameRes.headers['content-security-policy'], "default-src 'none'; sandbox");
    assert.equal(frameRes.headers['cache-control'], 'no-store');
    assert.equal(Buffer.isBuffer(frameRes.body), true);
    assert.deepEqual(frameRes.body, fakeJpeg);

    const badTraversal = await invokeVisionDebug({
      path: '/api/vision/debug/capture',
      query: { day: '2026-12-09', id: '../other' },
      headers: { authorization: `Bearer ${token}` },
      ip: '198.51.100.50',
    });
    assert.equal(badTraversal.statusCode, 400);
  } finally {
    global.fetch = origFetch;
    if (prevSecret === undefined) delete process.env.DEBUG_READ_TOKEN;
    else process.env.DEBUG_READ_TOKEN = prevSecret;
  }
});

test('resync supports single-frame audit and Expected vs Live diagram comparison while disambiguate omits noisy sensor hints', () => {
  const { buildSystemPrompt, buildUserPrompt } = require('../lib/prompts.js');
  const { DEFAULT_OPENROUTER_MODEL, validateVisionRequest } = require('../lib/validation.js');

  assert.equal(DEFAULT_OPENROUTER_MODEL, 'google/gemini-4-neon');

  const sampleFen = 'r2q1rk1/pp1n1ppp/2pNpn2/6B1/3P4/3Q1N2/PPP2PPP/R4RK1 b - - 0 12';
  const samplePlacement = sampleFen.split(' ')[0];

  const resyncPrompt = buildUserPrompt({
    mode: 'resync',
    expectedFen: sampleFen,
    expectedOrientation: 'black',
    hasGridOverlay: true,
  });
  assert.equal(resyncPrompt.includes(samplePlacement), true);
  assert.equal(resyncPrompt.includes('Nd6'), true);
  assert.equal(resyncPrompt.includes('Bg5'), true);
  assert.match(resyncPrompt, /EMPTY-SQUARE SWEEP/i);
  assert.match(resyncPrompt, /OCCUPIED-SQUARE VERIFICATION/i);
  assert.match(resyncPrompt, /NEVER blindly copy/i);
  assert.match(resyncPrompt, /circular BASE/i);
  assert.match(resyncPrompt, /per-square coordinate labels/i);

  const diagramResyncPrompt = buildUserPrompt({
    mode: 'resync',
    expectedFen: sampleFen,
    expectedOrientation: 'black',
    hasGridOverlay: true,
    hasExpectedDiagram: true,
    perspectiveLeanAxis: 'h_to_a',
    diagramLayout: 'files_a_to_h_ranks_1_to_8',
  });
  assert.match(diagramResyncPrompt, /EXPECTED POSITION/i);
  assert.match(diagramResyncPrompt, /LIVE CAMERA/i);
  assert.match(diagramResyncPrompt, /files a\.\.h top-to-bottom, ranks 1\.\.8 left-to-right/i);
  assert.match(diagramResyncPrompt, /from file h toward file a/i);
  assert.match(diagramResyncPrompt, /STEP 0 — LIVE CAMERA HAND\/ARM CHECK/i);
  assert.match(diagramResyncPrompt, /STEP 2 — ANTI-PARALLAX & PIECE CONSERVATION CHECK/i);
  assert.match(diagramResyncPrompt, /"changes"/);

  // Without expectedFen, resync falls back cleanly to blind visual inventory
  const blindResyncPrompt = buildUserPrompt({
    mode: 'resync',
    expectedOrientation: 'white',
    hasGridOverlay: true,
  });
  assert.match(blindResyncPrompt, /blind visual inventory/i);

  const calSyncPrompt = buildUserPrompt({
    mode: 'calibrate_and_sync',
    expectedFen: sampleFen,
    expectedOrientation: 'black',
  });
  assert.equal(calSyncPrompt.includes(samplePlacement), false);
  assert.equal(calSyncPrompt.includes('matchesExpected'), false);
  assert.match(calSyncPrompt, /blind visual inventory/i);

  const disambigPrompt = buildUserPrompt({
    mode: 'disambiguate',
    expectedFen: sampleFen,
    expectedOrientation: 'black',
    hasBeforeAfterSplit: true,
    changedSquaresHint: ['a2', 'z9_sensor_noise'],
    legalMoves: ['d6e7 (Be7)', 'b8d7 (Nbd7)'],
  });
  assert.equal(disambigPrompt.includes(samplePlacement), true);
  assert.equal(disambigPrompt.includes('z9_sensor_noise'), false);
  assert.equal(disambigPrompt.includes('changedSquaresHint'), false);
  assert.match(disambigPrompt, /per-square coordinate labels/i);
  assert.match(disambigPrompt, /ORIGIN CHECK/i);
  assert.match(disambigPrompt, /DESTINATION BASE CHECK/i);
  assert.match(disambigPrompt, /UNCHANGED CHECK/i);

  const oppDisambigPrompt = buildUserPrompt({
    mode: 'disambiguate',
    expectedFen: 'rnbqkb1r/ppp1pppp/5n2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR b KQkq - 2 3',
    expectedOrientation: 'white',
    hasBeforeAfterSplit: true,
    pendingOpponentMove: 'e7e6 (e6)',
    changedSquaresHint: ['b2', 'h7_sensor_noise'],
    perspectiveLeanAxis: 'a_to_h',
    legalMoves: ['c1g5 (Bg5)', 'g1f3 (Nf3)'],
  });
  assert.equal(oppDisambigPrompt.includes('DEFAULT TO "matched_opponent_move"'), false);
  assert.equal(oppDisambigPrompt.includes('h7_sensor_noise'), false);
  assert.match(oppDisambigPrompt, /MANDATORY VERIFICATION STEPS/i);
  assert.match(oppDisambigPrompt, /EXACT ORIGIN & DESTINATION BASE CHECK/i);
  assert.match(oppDisambigPrompt, /STRICT COMBO CHECK/i);
  assert.match(oppDisambigPrompt, /WRONG square/i);
  assert.match(oppDisambigPrompt, /from file a toward file h/i);

  const sysResyncLean = buildSystemPrompt('resync', '1_to_8');
  assert.match(sysResyncLean, /from rank 1 toward rank 8/i);
  assert.match(sysResyncLean, /circular BASE/);

  const validJpegBase64 = Buffer.concat([
    Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]),
    Buffer.alloc(120, 0x11),
  ]).toString('base64');

  const validReq = validateVisionRequest(
    {
      mode: 'resync',
      imageBase64: `data:image/jpeg;base64,${validJpegBase64}`,
      hasGridOverlay: true,
      hasExpectedDiagram: true,
      perspectiveLeanAxis: '1_to_8',
      diagramLayout: 'ranks_1_to_8_files_h_to_a',
      expectedFen: sampleFen,
    },
    'google/gemini-4-neon'
  );
  assert.equal(validReq.ok, true);
  if (validReq.ok) {
    assert.equal(validReq.value.hasGridOverlay, true);
    assert.equal(validReq.value.hasExpectedDiagram, true);
    assert.equal(validReq.value.perspectiveLeanAxis, '1_to_8');
    assert.equal(validReq.value.diagramLayout, 'ranks_1_to_8_files_h_to_a');
  }

  const invalidHintReq = validateVisionRequest(
    {
      mode: 'resync',
      imageBase64: `data:image/jpeg;base64,${validJpegBase64}`,
      perspectiveLeanAxis: 'bogus_axis',
      diagramLayout: 'bogus_layout',
    },
    'google/gemini-4-neon'
  );
  assert.equal(invalidHintReq.ok, true);
  if (invalidHintReq.ok) {
    assert.equal(invalidHintReq.value.perspectiveLeanAxis, undefined);
    assert.equal(invalidHintReq.value.diagramLayout, undefined);
  }
});
