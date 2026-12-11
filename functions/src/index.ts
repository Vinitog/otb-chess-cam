import { randomUUID } from 'node:crypto';
import { onRequest } from 'firebase-functions/v2/https';
import { defineSecret } from 'firebase-functions/params';
import * as logger from 'firebase-functions/logger';
import { buildUserPrompt, SYSTEM_PROMPT, type VisionProxyMode } from './prompts';
import {
  extractDebugToken,
  hasOriginHeader,
  isValidBearerSecret,
  parseDebugRoute,
} from './debugAuth';
import {
  listDebugCaptureDays,
  listRecentDebugCaptures,
  readDebugCaptureFrame,
  readDebugCaptureResult,
  saveDebugCapture,
} from './debugStorage';
import {
  ALLOWED_OPENROUTER_MODELS,
  computeShadowComparison,
  DEFAULT_OPENROUTER_MODEL,
  DEFAULT_SHADOW_MODEL,
  normalizeModelResponse,
  SlidingWindowRateLimiter,
  validateVisionRequest,
  type NormalizedVisionResult,
  type VisionShadowResult,
  type VisionUsageMetrics,
} from './validation';

const openRouterApiKey = defineSecret('OPENROUTER_API_KEY');
const debugReadToken = defineSecret('DEBUG_READ_TOKEN');

const OPENROUTER_CHAT_URL = 'https://openrouter.ai/api/v1/chat/completions';
const UPSTREAM_TIMEOUT_MS = 40_000;

const rateLimiter = new SlidingWindowRateLimiter(20, 120);
const debugRateLimiter = new SlidingWindowRateLimiter(30, 180);
const debugAuthFailLimiter = new SlidingWindowRateLimiter(5, 20);

function isAllowedOrigin(origin: string | undefined): boolean {
  if (!origin) return true;
  try {
    const url = new URL(origin);
    const host = url.hostname.toLowerCase();
    if (host === 'localhost' || host === '127.0.0.1') return true;
    if (host === 'otb-chess-cam.web.app' || host === 'otb-chess-cam.firebaseapp.com') return true;
    if (/^otb-chess-cam--[a-z0-9-]+\.web\.app$/.test(host)) return true;
    return false;
  } catch {
    return false;
  }
}

function extractClientIp(
  headers: Record<string, string | string[] | undefined>,
  fallbackIp?: string
): string {
  const xff = headers['x-forwarded-for'];
  if (typeof xff === 'string' && xff.trim()) {
    return xff.split(',')[0].trim();
  }
  if (Array.isArray(xff) && xff[0]) {
    return xff[0].split(',')[0].trim();
  }
  return fallbackIp || 'unknown';
}

function inferModeFromPath(path: string, bodyMode?: unknown): unknown {
  if (typeof bodyMode === 'string' && bodyMode.trim()) return bodyMode;
  if (path.endsWith('/disambiguate')) return 'disambiguate';
  if (path.endsWith('/resync')) return 'resync';
  if (path.endsWith('/sync')) return 'calibrate_and_sync';
  if (path.endsWith('/calibrate')) return 'calibrate';
  return 'calibrate';
}

interface OpenRouterCallParams {
  requestId: string;
  apiKey: string;
  model: string;
  mode: VisionProxyMode;
  userPrompt: string;
  imageDataUrl: string;
  fallbackOrientation: 'white' | 'black';
  reasoningEffort: 'minimal' | 'low' | 'medium';
  timeoutMs?: number;
}

interface OpenRouterCallOutput {
  result: NormalizedVisionResult;
  finishReason: string | null;
  nativeFinishReason: string | null;
  rawContent: string;
}

class UpstreamHttpError extends Error {
  readonly status: number;
  readonly finishReason: string | null;
  readonly nativeFinishReason: string | null;
  readonly usage: VisionUsageMetrics | null;
  readonly rawContentPreview: string | null;
  readonly hasReasoning: boolean;

  constructor(
    status: number,
    message: string,
    meta?: {
      finishReason?: string | null;
      nativeFinishReason?: string | null;
      usage?: VisionUsageMetrics | null;
      rawContentPreview?: string | null;
      hasReasoning?: boolean;
    }
  ) {
    super(message);
    this.status = status;
    this.finishReason = meta?.finishReason ?? null;
    this.nativeFinishReason = meta?.nativeFinishReason ?? null;
    this.usage = meta?.usage ?? null;
    this.rawContentPreview = meta?.rawContentPreview ?? null;
    this.hasReasoning = Boolean(meta?.hasReasoning);
  }
}

function parseUsage(rawUsage: unknown): VisionUsageMetrics | null {
  if (!rawUsage || typeof rawUsage !== 'object') return null;
  const u = rawUsage as Record<string, unknown>;
  const promptTokens = Number(u.prompt_tokens) || 0;
  const completionTokens = Number(u.completion_tokens) || 0;
  const totalTokens = Number(u.total_tokens) || promptTokens + completionTokens;
  const rawCost = Number(u.cost);
  return {
    promptTokens,
    completionTokens,
    totalTokens,
    costUsd: Number.isFinite(rawCost) && rawCost >= 0 ? rawCost : null,
  };
}

async function callOpenRouterOnce(params: OpenRouterCallParams): Promise<OpenRouterCallOutput> {
  const startMs = Date.now();
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), params.timeoutMs ?? UPSTREAM_TIMEOUT_MS);

  try {
    const upstreamResp = await fetch(OPENROUTER_CHAT_URL, {
      method: 'POST',
      signal: controller.signal,
      headers: {
        Authorization: `Bearer ${params.apiKey}`,
        'Content-Type': 'application/json',
        'HTTP-Referer': 'https://otb-chess-cam.web.app',
        'X-Title': 'OTB Chess Cam',
      },
      body: JSON.stringify({
        model: params.model,
        temperature: 0.1,
        // Generous outer ceiling + effort cap so Gemini 4 stays responsive and never starves JSON output
        max_tokens: 4096,
        reasoning: { effort: params.reasoningEffort },
        response_format: { type: 'json_object' },
        messages: [
          { role: 'system', content: SYSTEM_PROMPT },
          {
            role: 'user',
            content: [
              { type: 'text', text: params.userPrompt },
              {
                type: 'image_url',
                image_url: { url: params.imageDataUrl },
              },
            ],
          },
        ],
      }),
    });

    if (!upstreamResp.ok) {
      const errText = await upstreamResp.text().catch(() => '');
      const status = upstreamResp.status === 429 ? 429 : 502;
      throw new UpstreamHttpError(
        status,
        `OpenRouter upstream error (${upstreamResp.status}): ${errText.slice(0, 260) || upstreamResp.statusText}`
      );
    }

    const data = (await upstreamResp.json()) as {
      choices?: Array<{
        finish_reason?: string;
        native_finish_reason?: string;
        message?: {
          content?: string | Array<{ type?: string; text?: string }> | null;
          reasoning?: string | null;
          reasoning_details?: unknown;
        };
      }>;
      usage?: unknown;
      error?: { message?: string; code?: number };
    };

    const usage = parseUsage(data.usage);

    if (data.error?.message) {
      throw new UpstreamHttpError(502, `OpenRouter (${params.model}): ${data.error.message}`, {
        usage,
      });
    }

    const choice = data.choices?.[0];
    const finishReason = choice?.finish_reason ?? null;
    const nativeFinishReason = choice?.native_finish_reason ?? null;
    const msg = choice?.message;
    const hasReasoning = Boolean(msg?.reasoning || msg?.reasoning_details);
    const content = msg?.content;

    const textContent =
      typeof content === 'string'
        ? content
        : Array.isArray(content)
          ? content.map((part) => (typeof part?.text === 'string' ? part.text : '')).join('\n')
          : '';

    if (!textContent.trim()) {
      throw new UpstreamHttpError(
        502,
        `OpenRouter (${params.model}) returned an empty response (finish_reason=${finishReason ?? 'unknown'}).`,
        {
          finishReason,
          nativeFinishReason,
          usage,
          rawContentPreview: null,
          hasReasoning,
        }
      );
    }

    try {
      const result = normalizeModelResponse(textContent, {
        mode: params.mode,
        model: params.model,
        latencyMs: Date.now() - startMs,
        fallbackOrientation: params.fallbackOrientation,
        usage,
      });
      return {
        result,
        finishReason,
        nativeFinishReason,
        rawContent: textContent,
      };
    } catch (parseErr) {
      throw new UpstreamHttpError(
        502,
        `Model (${params.model}) returned unparseable JSON: ${
          parseErr instanceof Error ? parseErr.message : 'parse error'
        }`,
        {
          finishReason,
          nativeFinishReason,
          usage,
          rawContentPreview: textContent.slice(0, 500),
          hasReasoning,
        }
      );
    }
  } catch (err) {
    if (err instanceof UpstreamHttpError) throw err;
    const isAbort = err instanceof Error && err.name === 'AbortError';
    if (isAbort) {
      throw new UpstreamHttpError(504, `Vision request (${params.model}) timed out.`);
    }
    throw new UpstreamHttpError(
      502,
      err instanceof Error ? err.message : 'Unexpected vision proxy error.'
    );
  } finally {
    clearTimeout(timeoutId);
  }
}

async function callOpenRouterWithRetry(params: OpenRouterCallParams): Promise<OpenRouterCallOutput> {
  try {
    return await callOpenRouterOnce(params);
  } catch (err) {
    // Retry once with minimal reasoning if the first attempt returned empty / truncated output
    const shouldRetry =
      err instanceof UpstreamHttpError &&
      err.status === 502 &&
      (err.finishReason === 'length' || err.message.includes('empty response'));

    if (!shouldRetry) {
      throw err;
    }

    logger.warn('vision_proxy_retry', {
      requestId: params.requestId,
      mode: params.mode,
      model: params.model,
      reason: err.message,
      finishReason: err.finishReason,
      usage: err.usage,
      hasReasoning: err.hasReasoning,
    });

    return callOpenRouterOnce({
      ...params,
      reasoningEffort: 'minimal',
      timeoutMs: Math.min(25_000, params.timeoutMs ?? UPSTREAM_TIMEOUT_MS),
    });
  }
}

export const visionProxy = onRequest(
  {
    region: 'us-central1',
    memory: '256MiB',
    timeoutSeconds: 55,
    maxInstances: 5,
    secrets: [openRouterApiKey],
  },
  async (req, res) => {
    const origin = typeof req.headers.origin === 'string' ? req.headers.origin : undefined;

    if (!isAllowedOrigin(origin)) {
      res.status(403).json({ ok: false, error: 'Origin not allowed.' });
      return;
    }

    if (origin) {
      res.set('Access-Control-Allow-Origin', origin);
      res.set('Vary', 'Origin');
    }
    res.set('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    res.set('Access-Control-Allow-Headers', 'Content-Type');
    res.set('Cache-Control', 'no-store');

    if (req.method === 'OPTIONS') {
      res.status(204).send('');
      return;
    }

    const reqPath = (req.path || '/').replace(/\/+$/, '');
    const apiKey = (openRouterApiKey.value() || process.env.OPENROUTER_API_KEY || '').trim();
    const defaultModel = (process.env.OPENROUTER_MODEL || DEFAULT_OPENROUTER_MODEL).trim();

    if (
      req.method === 'GET' &&
      (reqPath === '' || reqPath === '/api/vision' || reqPath.endsWith('/health'))
    ) {
      res.status(200).json({
        ok: true,
        configured: Boolean(apiKey),
        defaultModel: ALLOWED_OPENROUTER_MODELS.has(defaultModel)
          ? defaultModel
          : DEFAULT_OPENROUTER_MODEL,
        defaultShadowModel: DEFAULT_SHADOW_MODEL,
        allowedModels: Array.from(ALLOWED_OPENROUTER_MODELS),
        modes: ['calibrate', 'resync', 'calibrate_and_sync', 'disambiguate'],
      });
      return;
    }

    if (req.method !== 'POST') {
      res.status(405).json({ ok: false, error: 'Method not allowed. Use GET /health or POST.' });
      return;
    }

    if (!apiKey) {
      res.status(503).json({
        ok: false,
        error:
          'OpenRouter API key is not configured on the server (set OPENROUTER_API_KEY secret).',
      });
      return;
    }

    const clientIp = extractClientIp(req.headers, req.ip);
    const rate = rateLimiter.checkAndConsume(clientIp);
    if (!rate.allowed) {
      if (rate.retryAfterSec) {
        res.set('Retry-After', String(rate.retryAfterSec));
      }
      res.status(429).json({
        ok: false,
        error: `Rate limit exceeded. Try again in ${rate.retryAfterSec ?? 10}s.`,
      });
      return;
    }

    const rawBody =
      req.body && typeof req.body === 'object'
        ? {
            ...(req.body as Record<string, unknown>),
            mode: inferModeFromPath(reqPath, (req.body as Record<string, unknown>).mode),
          }
        : req.body;

    const validated = validateVisionRequest(rawBody, defaultModel);
    if (!validated.ok) {
      res.status(validated.status).json({ ok: false, error: validated.error });
      return;
    }

    const requestId = randomUUID().slice(0, 12);
    const payload = validated.value;
    const userPrompt = buildUserPrompt({
      mode: payload.mode,
      expectedFen: payload.expectedFen,
      expectedOrientation: payload.expectedOrientation,
      hintCorners: payload.hintCorners,
      legalMoves: payload.legalMoves,
      pendingOpponentMove: payload.pendingOpponentMove,
      changedSquaresHint: payload.changedSquaresHint,
      hasBeforeAfterSplit: payload.hasBeforeAfterSplit,
      hasGridOverlay: payload.hasGridOverlay,
    });
    const fallbackOrientation = payload.expectedOrientation ?? 'white';
    // Use minimal effort for calibration, low for fast Before/After disambiguation,
    // and medium for full 64-square board resync audits so oblique coordinates are verified accurately.
    const reasoningEffort: 'minimal' | 'low' | 'medium' =
      payload.mode === 'calibrate'
        ? 'minimal'
        : payload.mode === 'disambiguate'
          ? 'low'
          : 'medium';

    const primaryPromise = callOpenRouterWithRetry({
      requestId,
      apiKey,
      model: payload.model,
      mode: payload.mode,
      userPrompt,
      imageDataUrl: payload.imageDataUrl,
      fallbackOrientation,
      reasoningEffort,
    });

    interface ShadowRunOutcome {
      shadow: VisionShadowResult;
      fullResult: NormalizedVisionResult | null;
      finishReason: string | null;
      rawContent: string | null;
    }

    let shadowPromise: Promise<ShadowRunOutcome> | null = null;
    if (payload.shadowModel) {
      const shadowModel = payload.shadowModel;
      const shadowStart = Date.now();
      shadowPromise = callOpenRouterOnce({
        requestId,
        apiKey,
        model: shadowModel,
        mode: payload.mode,
        userPrompt,
        imageDataUrl: payload.imageDataUrl,
        fallbackOrientation,
        reasoningEffort,
        timeoutMs: 32_000,
      })
        .then((out): ShadowRunOutcome => ({
          fullResult: out.result,
          finishReason: out.finishReason,
          rawContent: out.rawContent,
          shadow: {
            ok: true,
            model: shadowModel,
            latencyMs: out.result.latencyMs,
            boardVisible: out.result.boardVisible,
            handPresent: out.result.handPresent,
            orientation: out.result.orientation,
            corners: out.result.corners,
            fenPlacement: out.result.fenPlacement,
            confidence: out.result.confidence,
            usage: out.result.usage ?? null,
          },
        }))
        .catch((err): ShadowRunOutcome => ({
          fullResult: null,
          finishReason: err instanceof UpstreamHttpError ? err.finishReason : null,
          rawContent: err instanceof UpstreamHttpError ? err.rawContentPreview : null,
          shadow: {
            ok: false,
            model: shadowModel,
            latencyMs: Date.now() - shadowStart,
            boardVisible: false,
            handPresent: false,
            orientation: null,
            corners: null,
            fenPlacement: null,
            confidence: 0,
            usage: err instanceof UpstreamHttpError ? err.usage : null,
            error: err instanceof Error ? err.message : 'Shadow model failed.',
          },
        }));
    }

    const [primarySettled, shadowOutcome] = await Promise.all([
      primaryPromise.then(
        (value) => ({ ok: true as const, value }),
        (error) => ({ ok: false as const, error })
      ),
      shadowPromise ?? Promise.resolve(null),
    ]);

    if (primarySettled.ok) {
      const { result: primary, finishReason, nativeFinishReason, rawContent } = primarySettled.value;

      if (shadowOutcome) {
        const comparison = computeShadowComparison(primary, shadowOutcome.shadow);
        primary.shadow = shadowOutcome.shadow;
        primary.shadowComparison = comparison;
      }

      const logRecord = {
        requestId,
        mode: payload.mode,
        model: primary.model,
        latencyMs: primary.latencyMs,
        finishReason,
        nativeFinishReason,
        fallbackUsed: false,
        expectedFen: payload.expectedFen ?? null,
        expectedOrientation: payload.expectedOrientation ?? null,
        pendingOpponentMove: payload.pendingOpponentMove ?? null,
        changedSquaresHint: payload.changedSquaresHint ?? null,
        hasBeforeAfterSplit: payload.hasBeforeAfterSplit ?? false,
        hasGridOverlay: payload.hasGridOverlay ?? false,
        legalMovesCount: payload.legalMoves?.length ?? 0,
        boardVisible: primary.boardVisible,
        handPresent: primary.handPresent,
        orientation: primary.orientation,
        corners: primary.corners,
        fenPlacement: primary.fenPlacement,
        matchesExpected: primary.matchesExpected,
        discrepancies: primary.discrepancies,
        suggestedHint: primary.suggestedHint,
        verdict: primary.verdict ?? null,
        detectedUci: primary.detectedUci ?? null,
        confidence: primary.confidence,
        issues: primary.issues,
        usage: primary.usage ?? null,
        rawContent: rawContent.slice(0, 1200),
        shadow: shadowOutcome
          ? {
              ...shadowOutcome.shadow,
              finishReason: shadowOutcome.finishReason,
              rawContent: shadowOutcome.rawContent?.slice(0, 800) ?? null,
            }
          : null,
        shadowComparison: primary.shadowComparison ?? null,
      };

      const debugUri = await saveDebugCapture({
        requestId,
        imageDataUrl: payload.imageDataUrl,
        metadata: logRecord,
      });

      logger.info('vision_proxy_response', {
        ...logRecord,
        debugCaptureUri: debugUri,
      });

      res.status(200).json(primary);
      return;
    }

    // Primary failed — log full diagnostic details
    const err = primarySettled.error;
    const status = err instanceof UpstreamHttpError ? err.status : 502;
    const msg = err instanceof Error ? err.message : 'Unexpected vision proxy error.';

    const errorRecord = {
      requestId,
      mode: payload.mode,
      model: payload.model,
      status,
      error: msg,
      expectedFen: payload.expectedFen ?? null,
      pendingOpponentMove: payload.pendingOpponentMove ?? null,
      changedSquaresHint: payload.changedSquaresHint ?? null,
      hasBeforeAfterSplit: payload.hasBeforeAfterSplit ?? false,
      hasGridOverlay: payload.hasGridOverlay ?? false,
      legalMovesCount: payload.legalMoves?.length ?? 0,
      finishReason: err instanceof UpstreamHttpError ? err.finishReason : null,
      nativeFinishReason: err instanceof UpstreamHttpError ? err.nativeFinishReason : null,
      usage: err instanceof UpstreamHttpError ? err.usage : null,
      rawContentPreview: err instanceof UpstreamHttpError ? err.rawContentPreview : null,
      hasReasoning: err instanceof UpstreamHttpError ? err.hasReasoning : false,
      shadowFallbackAvailable: Boolean(shadowOutcome?.fullResult),
      shadow: shadowOutcome
        ? {
            ...shadowOutcome.shadow,
            finishReason: shadowOutcome.finishReason,
            rawContent: shadowOutcome.rawContent?.slice(0, 800) ?? null,
          }
        : null,
    };

    const errorDebugUri = await saveDebugCapture({
      requestId,
      imageDataUrl: payload.imageDataUrl,
      metadata: errorRecord,
    });

    logger.error('vision_proxy_error', {
      ...errorRecord,
      debugCaptureUri: errorDebugUri,
    });

    // If parallel shadow model succeeded, gracefully promote it instead of failing the user!
    if (shadowOutcome?.fullResult) {
      const promoted: NormalizedVisionResult = {
        ...shadowOutcome.fullResult,
        fallbackUsed: true,
        fallbackFromModel: payload.model,
      };
      logger.info('vision_proxy_response', {
        requestId,
        mode: payload.mode,
        model: promoted.model,
        latencyMs: promoted.latencyMs,
        finishReason: shadowOutcome.finishReason,
        fallbackUsed: true,
        fallbackFromModel: payload.model,
        boardVisible: promoted.boardVisible,
        handPresent: promoted.handPresent,
        orientation: promoted.orientation,
        corners: promoted.corners,
        fenPlacement: promoted.fenPlacement,
        confidence: promoted.confidence,
        usage: promoted.usage ?? null,
        rawContent: shadowOutcome.rawContent?.slice(0, 1200) ?? null,
      });
      res.status(200).json(promoted);
      return;
    }

    res.status(status).json({ ok: false, error: msg });
  }
);

/**
 * Isolated, read-only debug capture retrieval function.
 * Protected by a 256-bit DEBUG_READ_TOKEN secret (constant-time verification),
 * cross-origin browser rejection, per-IP rate limiting + auth-failure lockout,
 * and strict GCS path validation. The GCS bucket remains 100% private.
 */
export const visionDebug = onRequest(
  {
    region: 'us-central1',
    memory: '256MiB',
    timeoutSeconds: 20,
    maxInstances: 1,
    secrets: [debugReadToken],
  },
  async (req, res) => {
    res.set('Cache-Control', 'no-store');
    res.set('Pragma', 'no-cache');
    res.set('X-Content-Type-Options', 'nosniff');
    res.set('Referrer-Policy', 'no-referrer');

    // Never allow cross-origin browser scripts to invoke or read debug endpoints
    if (hasOriginHeader(req.headers)) {
      res.status(403).json({ ok: false, error: 'Cross-origin browser access is not allowed.' });
      return;
    }

    if (req.method !== 'GET') {
      res.status(405).json({ ok: false, error: 'Method not allowed. Use GET.' });
      return;
    }

    const clientIp = extractClientIp(req.headers, req.ip);

    // Rate-limit all requests per IP before secret verification or GCS access
    const rate = debugRateLimiter.checkAndConsume(clientIp);
    if (!rate.allowed) {
      if (rate.retryAfterSec) {
        res.set('Retry-After', String(rate.retryAfterSec));
      }
      res.status(429).json({
        ok: false,
        error: `Rate limit exceeded. Try again in ${rate.retryAfterSec ?? 10}s.`,
      });
      return;
    }

    // Enforce lockout if this IP has already exceeded failed-auth threshold
    const authLock = debugAuthFailLimiter.peek(clientIp);
    if (!authLock.allowed) {
      if (authLock.retryAfterSec) {
        res.set('Retry-After', String(authLock.retryAfterSec));
      }
      res.status(429).json({
        ok: false,
        error: `Too many authentication failures. Try again in ${authLock.retryAfterSec ?? 60}s.`,
      });
      return;
    }

    // Fail closed if DEBUG_READ_TOKEN secret is unset
    const expectedToken = (debugReadToken.value() || process.env.DEBUG_READ_TOKEN || '').trim();
    if (!expectedToken) {
      res.status(503).json({
        ok: false,
        error: 'Debug read endpoint is not configured (set DEBUG_READ_TOKEN secret).',
      });
      return;
    }

    const providedToken = extractDebugToken(req.headers);
    if (!providedToken || !isValidBearerSecret(expectedToken, providedToken)) {
      debugAuthFailLimiter.checkAndConsume(clientIp);
      logger.warn('vision_debug_auth_failed', {
        path: req.path || '/',
        clientIp,
      });
      res.status(401).json({ ok: false, error: 'Unauthorized.' });
      return;
    }

    const route = parseDebugRoute(
      req.path || '/',
      (req.query ?? {}) as Record<string, unknown>
    );

    if (route.kind === 'days') {
      const daysRes = await listDebugCaptureDays(route.limitDays);
      logger.info('vision_debug_access', {
        route: route.kind,
        status: daysRes.ok ? 200 : daysRes.status,
        clientIp,
      });
      if (!daysRes.ok) {
        res.status(daysRes.status).json({ ok: false, error: daysRes.error });
        return;
      }
      res.status(200).json({ ok: true, days: daysRes.days });
      return;
    }

    if (route.kind === 'recent') {
      const listRes = await listRecentDebugCaptures({
        day: route.day,
        limit: route.limit,
        includeResults: route.includeResults,
      });
      logger.info('vision_debug_access', {
        route: route.kind,
        day: route.day ?? null,
        limit: route.limit,
        status: listRes.ok ? 200 : listRes.status,
        clientIp,
      });
      if (!listRes.ok) {
        res.status(listRes.status).json({ ok: false, error: listRes.error });
        return;
      }
      res.status(200).json({
        ok: true,
        bucket: listRes.bucket,
        daysScanned: listRes.daysScanned,
        count: listRes.captures.length,
        captures: listRes.captures,
      });
      return;
    }

    if (route.kind === 'capture') {
      const capRes = await readDebugCaptureResult(route.day, route.id);
      logger.info('vision_debug_access', {
        route: route.kind,
        day: route.day,
        id: route.id,
        status: capRes.ok ? 200 : capRes.status,
        clientIp,
      });
      if (!capRes.ok) {
        res.status(capRes.status).json({ ok: false, error: capRes.error });
        return;
      }
      res.status(200).json({
        ok: true,
        day: capRes.day,
        id: capRes.id,
        result: capRes.result,
      });
      return;
    }

    if (route.kind === 'frame') {
      const frameRes = await readDebugCaptureFrame(route.day, route.id);
      logger.info('vision_debug_access', {
        route: route.kind,
        day: route.day,
        id: route.id,
        status: frameRes.ok ? 200 : frameRes.status,
        clientIp,
      });
      if (!frameRes.ok) {
        res.status(frameRes.status).json({ ok: false, error: frameRes.error });
        return;
      }
      res.set('Content-Type', frameRes.contentType);
      res.set(
        'Content-Disposition',
        `inline; filename="${route.day}-${route.id}.${frameRes.ext}"`
      );
      res.status(200).send(frameRes.bytes);
      return;
    }

    res.status(404).json({
      ok: false,
      error: 'Unknown debug endpoint. Use /days, /recent, /capture, or /frame.',
    });
  }
);

