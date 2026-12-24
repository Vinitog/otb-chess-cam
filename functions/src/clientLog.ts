import * as logger from 'firebase-functions/logger';
import { SlidingWindowRateLimiter } from './validation';

export const MAX_CLIENT_LOG_BYTES = 32_768;
export const MAX_CLIENT_LOG_BATCH = 25;

export const ALLOWED_CLIENT_LOG_TYPES = new Set([
  'tts_error',
  'tts_test',
  'vision_metrics',
  'hydrogen_call',
  'game_summary',
  'send_canceled',
  'client_error',
] as const);

export type ClientLogEventType =
  | 'tts_error'
  | 'tts_test'
  | 'vision_metrics'
  | 'hydrogen_call'
  | 'game_summary'
  | 'send_canceled'
  | 'client_error';

export type ClientLogSeverity = 'info' | 'warn' | 'error';

export interface SanitizedClientLogEvent {
  type: ClientLogEventType;
  severity: ClientLogSeverity;
  ts: number;
  data: Record<string, string | number | boolean | null>;
}

export interface SanitizedClientLogBatch {
  sessionId: string;
  appVersion: string;
  displayMode: string;
  events: SanitizedClientLogEvent[];
}

export type ClientLogValidationResult =
  | { ok: true; value: SanitizedClientLogBatch }
  | { ok: false; status: number; error: string };

/** Keep in step with `MAX_DATA_KEYS` in src/platform/clientTelemetry.ts; extra keys are dropped. */
const MAX_DATA_KEYS = 40;
const MAX_STRING_LEN = 240;

function sanitizeString(value: unknown, maxLen = MAX_STRING_LEN): string {
  if (typeof value !== 'string') return '';
  return value.replace(/[\u0000-\u001f\u007f]/g, ' ').trim().slice(0, maxLen);
}

function sanitizeFlatData(
  raw: unknown
): Record<string, string | number | boolean | null> {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return {};
  }
  const out: Record<string, string | number | boolean | null> = {};
  const rec = raw as Record<string, unknown>;
  let count = 0;
  for (const k in rec) {
    if (!Object.prototype.hasOwnProperty.call(rec, k)) continue;
    if (count >= MAX_DATA_KEYS) break;
    const key = sanitizeString(k, 48);
    if (!key) continue;
    const v = rec[k];
    if (v === null || v === undefined) {
      out[key] = null;
      count++;
    } else if (typeof v === 'boolean') {
      out[key] = v;
      count++;
    } else if (typeof v === 'number' && Number.isFinite(v)) {
      out[key] = Math.round(v * 1000) / 1000;
      count++;
    } else if (typeof v === 'string') {
      out[key] = sanitizeString(v, MAX_STRING_LEN);
      count++;
    }
  }
  return out;
}

export function validateClientLogBatch(body: unknown): ClientLogValidationResult {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return { ok: false, status: 400, error: 'Invalid JSON payload.' };
  }
  const rec = body as Record<string, unknown>;
  if (!Array.isArray(rec.events) || rec.events.length === 0) {
    return { ok: false, status: 400, error: 'Missing non-empty events array.' };
  }
  if (rec.events.length > MAX_CLIENT_LOG_BATCH) {
    return {
      ok: false,
      status: 400,
      error: `Too many events in batch (max ${MAX_CLIENT_LOG_BATCH}).`,
    };
  }

  const sessionId = sanitizeString(rec.sessionId, 64) || 'unknown';
  const appVersion = sanitizeString(rec.appVersion, 32) || 'unknown';
  const displayMode = sanitizeString(rec.displayMode, 24) || 'unknown';

  const events: SanitizedClientLogEvent[] = [];
  for (const item of rec.events) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
    const ev = item as Record<string, unknown>;
    const rawType = typeof ev.type === 'string' ? ev.type.trim() : '';
    if (!ALLOWED_CLIENT_LOG_TYPES.has(rawType as ClientLogEventType)) continue;

    const rawSev = typeof ev.severity === 'string' ? ev.severity.trim() : 'info';
    const severity: ClientLogSeverity =
      rawSev === 'error' || rawSev === 'warn' || rawSev === 'info' ? rawSev : 'info';

    const ts =
      typeof ev.ts === 'number' && Number.isFinite(ev.ts) && ev.ts > 0
        ? Math.floor(ev.ts)
        : Date.now();

    events.push({
      type: rawType as ClientLogEventType,
      severity,
      ts,
      data: sanitizeFlatData(ev.data),
    });
  }

  if (events.length === 0) {
    return { ok: false, status: 400, error: 'No valid log events in batch.' };
  }

  return {
    ok: true,
    value: {
      sessionId,
      appVersion,
      displayMode,
      events,
    },
  };
}

export interface ClientLogRequestLike {
  method: string;
  headers: Record<string, string | string[] | undefined>;
  body: unknown;
  rawBody?: Buffer;
  ip?: string;
}

export interface ClientLogResponseLike {
  set(name: string, value: string): unknown;
  status(code: number): ClientLogResponseLike;
  json(payload: unknown): unknown;
  send(body: string): unknown;
}

export interface ClientLogHandlerDeps {
  isAllowedOrigin: (origin: string | undefined, opts?: { hasAuthenticatedToken?: boolean }) => boolean;
  extractClientIp: (headers: Record<string, string | string[] | undefined>, fallbackIp?: string) => string;
  verifyAppCheckToken: (token: string) => Promise<boolean>;
  rateLimiter?: SlidingWindowRateLimiter;
  requireAppCheck?: boolean;
  logSink?: {
    info: (msg: string, data: Record<string, unknown>) => void;
    warn: (msg: string, data: Record<string, unknown>) => void;
    error: (msg: string, data: Record<string, unknown>) => void;
  };
}

export function createClientLogHandler(deps: ClientLogHandlerDeps) {
  const limiter = deps.rateLimiter ?? new SlidingWindowRateLimiter(30, 120);
  const sink = deps.logSink ?? logger;

  return async (req: ClientLogRequestLike, res: ClientLogResponseLike): Promise<void> => {
    const originHeader = req.headers.origin;
    const origin = Array.isArray(originHeader) ? originHeader[0] : originHeader;
    const appCheckHeader = req.headers['x-firebase-appcheck'];
    const appCheckToken = (
      Array.isArray(appCheckHeader) ? appCheckHeader[0] : appCheckHeader || ''
    ).trim();

    // Never trust an unverified App Check header for CORS preflight or origin checks
    const originAllowedUnverified = deps.isAllowedOrigin(origin, {
      hasAuthenticatedToken: false,
    });

    if (origin && originAllowedUnverified) {
      res.set('Access-Control-Allow-Origin', origin);
      res.set('Vary', 'Origin');
    }
    res.set('Access-Control-Allow-Methods', 'POST, OPTIONS');
    res.set('Access-Control-Allow-Headers', 'Content-Type, X-Firebase-AppCheck');
    res.set('Cache-Control', 'no-store');
    res.set('X-Content-Type-Options', 'nosniff');

    if (req.method === 'OPTIONS') {
      if (!originAllowedUnverified) {
        res.status(403).send('Forbidden');
        return;
      }
      res.status(204).send('');
      return;
    }

    if (req.method !== 'POST') {
      res.status(405).json({ ok: false, error: 'Method not allowed. Use POST.' });
      return;
    }

    const contentLengthRaw = req.headers['content-length'];
    const contentLengthStr = Array.isArray(contentLengthRaw)
      ? contentLengthRaw[0]
      : contentLengthRaw;
    const contentLength = contentLengthStr ? Number(contentLengthStr) : 0;
    const rawByteLen = req.rawBody ? req.rawBody.byteLength : 0;
    let bodyByteLen = rawByteLen;
    if (bodyByteLen === 0 && req.body !== undefined) {
      try {
        bodyByteLen = Buffer.byteLength(
          typeof req.body === 'string' ? req.body : JSON.stringify(req.body),
          'utf8'
        );
      } catch {
        res.status(400).json({ ok: false, error: 'Invalid JSON payload.' });
        return;
      }
    }
    if (
      (Number.isFinite(contentLength) && contentLength > MAX_CLIENT_LOG_BYTES) ||
      bodyByteLen > MAX_CLIENT_LOG_BYTES
    ) {
      res.status(413).json({ ok: false, error: 'Payload too large.' });
      return;
    }

    const clientIp = deps.extractClientIp(req.headers, req.ip);
    const rate = limiter.checkAndConsume(clientIp);
    if (!rate.allowed) {
      if (rate.retryAfterSec) {
        res.set('Retry-After', String(rate.retryAfterSec));
      }
      res.status(429).json({ ok: false, error: 'Rate limit exceeded.' });
      return;
    }

    const requireAppCheck =
      deps.requireAppCheck ?? process.env.FUNCTIONS_EMULATOR !== 'true';
    let hasVerifiedAppCheck = false;
    if (requireAppCheck) {
      if (!appCheckToken) {
        res.status(401).json({ ok: false, error: 'Missing App Check token.' });
        return;
      }
      const valid = await deps.verifyAppCheckToken(appCheckToken);
      if (!valid) {
        res.status(401).json({ ok: false, error: 'Invalid App Check token.' });
        return;
      }
      hasVerifiedAppCheck = true;
    }

    const originAllowed =
      originAllowedUnverified ||
      (hasVerifiedAppCheck &&
        deps.isAllowedOrigin(origin, { hasAuthenticatedToken: true }));
    if (!originAllowed) {
      res.status(403).json({ ok: false, error: 'Origin not allowed.' });
      return;
    }

    const parsed = validateClientLogBatch(req.body);
    if (!parsed.ok) {
      res.status(parsed.status).json({ ok: false, error: parsed.error });
      return;
    }

    const uaHeader = req.headers['user-agent'];
    const userAgent = sanitizeString(
      Array.isArray(uaHeader) ? uaHeader[0] : uaHeader,
      200
    );

    const { sessionId, appVersion, displayMode, events } = parsed.value;
    for (const ev of events) {
      // Nest untrusted client properties under `data` so clients can never overwrite
      // server metadata or inject Cloud Logging reserved top-level fields.
      const record: Record<string, unknown> = {
        eventType: ev.type,
        sessionId,
        appVersion,
        displayMode,
        clientTs: ev.ts,
        // Promoted out of `data` so logs can be filtered by jsonPayload.gameId.
        gameId:
          typeof ev.data.gameId === 'string'
            ? ev.data.gameId.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 64) || null
            : null,
        userAgent,
        data: ev.data,
      };
      const label = `client_${ev.type}`;
      if (ev.severity === 'error') {
        sink.error(label, record);
      } else if (ev.severity === 'warn') {
        sink.warn(label, record);
      } else {
        sink.info(label, record);
      }
    }

    res.status(200).json({ ok: true, accepted: events.length });
  };
}
