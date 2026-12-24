import { randomUUID } from 'node:crypto';
import { getApp, getApps, initializeApp } from 'firebase-admin/app';
import { getAppCheck } from 'firebase-admin/app-check';
import { onRequest } from 'firebase-functions/v2/https';
import { defineSecret } from 'firebase-functions/params';
import * as logger from 'firebase-functions/logger';
import { createClientLogHandler } from './clientLog';
import {
  buildSystemPrompt,
  buildUserPrompt,
  type PerspectiveLeanAxis,
  type VisionProxyMode,
} from './prompts';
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
  DEFAULT_MODEL_BY_MODE,
  DEFAULT_OPENROUTER_MODEL,
  DEFAULT_SHADOW_MODEL,
  extractAllowedUcis,
  normalizeModelResponse,
  parseStrictFiniteNumber,
  resolveConfiguredShadowModel,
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
const REQUEST_DEADLINE_MS = 48_000;
const SHADOW_TIMEOUT_MS = 32_000;
const SHADOW_GRACE_MS = 2_500;
const MIN_RETRY_BUDGET_MS = 10_000;
const MAX_REQUEST_BYTES = 2_500_000;
const DEBUG_REQUEST_DEADLINE_MS = 15_000;

const rateLimiter = new SlidingWindowRateLimiter(20, 120);
const clientLogRateLimiter = new SlidingWindowRateLimiter(30, 120);
const debugRateLimiter = new SlidingWindowRateLimiter(30, 180);
const debugAuthFailLimiter = new SlidingWindowRateLimiter(5, 20);

export interface IsAllowedOriginOptions {
  isEmulator?: boolean;
  hasAuthenticatedToken?: boolean;
}

export function isAllowedOrigin(
  origin: string | undefined,
  options?: IsAllowedOriginOptions
): boolean {
  const isEmulator = options?.isEmulator ?? process.env.FUNCTIONS_EMULATOR === 'true';
  if (!origin) {
    return Boolean(isEmulator || options?.hasAuthenticatedToken);
  }
  try {
    const url = new URL(origin);
    if (url.origin !== origin) return false;
    const host = url.hostname.toLowerCase();
    if (host === 'localhost' || host === '127.0.0.1') {
      return isEmulator && (url.protocol === 'http:' || url.protocol === 'https:');
    }
    if (url.protocol !== 'https:') {
      return false;
    }
    if (host === 'otb-chess-cam.web.app' || host === 'otb-chess-cam.firebaseapp.com') {
      return true;
    }
    if (/^otb-chess-cam--[a-z0-9-]+\.web\.app$/.test(host)) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

/**
 * Extract the trusted client IP behind Cloud Run / GFE / Firebase Hosting.
 * Never trusts the attacker-spoofable leftmost X-Forwarded-For entry; takes the
 * rightmost proxy-appended entry, falling back to Express req.ip.
 */
export function extractClientIp(
  headers: Record<string, string | string[] | undefined>,
  fallbackIp?: string
): string {
  const xff = headers['x-forwarded-for'];
  const rawValues = Array.isArray(xff) ? xff : typeof xff === 'string' ? [xff] : [];
  const hops = rawValues
    .flatMap((entry) => entry.split(','))
    .map((part) => part.trim())
    .filter(Boolean);
  if (hops.length > 0) {
    return hops[hops.length - 1];
  }
  if (typeof fallbackIp === 'string' && fallbackIp.trim()) {
    return fallbackIp.trim();
  }
  return 'unknown';
}

function inferModeFromPath(path: string, bodyMode?: unknown): unknown {
  if (typeof bodyMode === 'string' && bodyMode.trim()) return bodyMode;
  if (path.endsWith('/disambiguate')) return 'disambiguate';
  if (path.endsWith('/resync')) return 'resync';
  if (path.endsWith('/sync')) return 'calibrate_and_sync';
  if (path.endsWith('/calibrate')) return 'calibrate';
  return 'calibrate';
}

async function defaultVerifyAppCheckToken(token: string): Promise<boolean> {
  const clean = token.trim();
  if (!clean) return false;
  try {
    const app = getApps().length > 0 ? getApp() : initializeApp();
    await getAppCheck(app).verifyToken(clean);
    return true;
  } catch {
    return false;
  }
}

interface OpenRouterCallParams {
  requestId: string;
  apiKey: string;
  model: string;
  mode: VisionProxyMode;
  userPrompt: string;
  imageDataUrl: string;
  cleanImageDataUrl?: string;
  labelStyle?: 'edge' | 'every_square';
  fallbackOrientation: 'white' | 'black';
  reasoningEffort: 'minimal' | 'low' | 'medium';
  allowedUcis?: ReadonlySet<string>;
  expectedFen?: string;
  hasExpectedDiagram?: boolean;
  perspectiveLeanAxis?: PerspectiveLeanAxis;
  timeoutMs?: number;
  deadlineMs?: number;
  parentSignal?: AbortSignal;
  fetchImpl?: typeof fetch;
  shouldSkipRetry?: () => boolean;
}

interface OpenRouterCallOutput {
  result: NormalizedVisionResult;
  finishReason: string | null;
  nativeFinishReason: string | null;
  rawContent: string;
  retried?: boolean;
  retryReason?: string | null;
  initialReasoningEffort?: 'minimal' | 'low' | 'medium';
  finalReasoningEffort?: 'minimal' | 'low' | 'medium';
}

class UpstreamHttpError extends Error {
  readonly status: number;
  readonly publicMessage: string;
  readonly finishReason: string | null;
  readonly nativeFinishReason: string | null;
  readonly usage: VisionUsageMetrics | null;
  readonly rawContentPreview: string | null;
  readonly hasReasoning: boolean;

  constructor(
    status: number,
    message: string,
    publicMessage: string,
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
    this.publicMessage = publicMessage;
    this.finishReason = meta?.finishReason ?? null;
    this.nativeFinishReason = meta?.nativeFinishReason ?? null;
    this.usage = meta?.usage ?? null;
    this.rawContentPreview = meta?.rawContentPreview ?? null;
    this.hasReasoning = Boolean(meta?.hasReasoning);
  }
}

export function parseUsage(rawUsage: unknown): VisionUsageMetrics | null {
  if (!rawUsage || typeof rawUsage !== 'object' || Array.isArray(rawUsage)) return null;
  const u = rawUsage as Record<string, unknown>;
  const rawPrompt = parseStrictFiniteNumber(u.prompt_tokens);
  const rawCompletion = parseStrictFiniteNumber(u.completion_tokens);
  const rawTotal = parseStrictFiniteNumber(u.total_tokens);
  const rawCost = parseStrictFiniteNumber(u.cost);

  if (rawPrompt === null && rawCompletion === null && rawTotal === null && rawCost === null) {
    return null;
  }

  const promptTokens = rawPrompt !== null && rawPrompt >= 0 ? Math.round(rawPrompt) : 0;
  const completionTokens =
    rawCompletion !== null && rawCompletion >= 0 ? Math.round(rawCompletion) : 0;
  const totalTokens =
    rawTotal !== null && rawTotal >= 0 ? Math.round(rawTotal) : promptTokens + completionTokens;

  return {
    promptTokens,
    completionTokens,
    totalTokens,
    costUsd: rawCost !== null && rawCost >= 0 ? rawCost : null,
  };
}

export function mergeUsageMetrics(
  a: VisionUsageMetrics | null | undefined,
  b: VisionUsageMetrics | null | undefined
): VisionUsageMetrics | null {
  if (!a) return b ?? null;
  if (!b) return a;
  const costUsd =
    a.costUsd !== null || b.costUsd !== null
      ? Number(((a.costUsd ?? 0) + (b.costUsd ?? 0)).toFixed(8))
      : null;
  return {
    promptTokens: a.promptTokens + b.promptTokens,
    completionTokens: a.completionTokens + b.completionTokens,
    totalTokens: a.totalTokens + b.totalTokens,
    costUsd,
  };
}

async function callOpenRouterOnce(params: OpenRouterCallParams): Promise<OpenRouterCallOutput> {
  const startMs = Date.now();
  const remainingBudget =
    params.deadlineMs !== undefined ? params.deadlineMs - startMs : UPSTREAM_TIMEOUT_MS;
  if (remainingBudget <= 100 || params.parentSignal?.aborted) {
    throw new UpstreamHttpError(
      504,
      `Vision request (${params.model}) exceeded per-request deadline before upstream call.`,
      'Vision request timed out.'
    );
  }

  const effectiveTimeoutMs = Math.max(
    1,
    Math.min(params.timeoutMs ?? UPSTREAM_TIMEOUT_MS, remainingBudget)
  );
  const fetchFn = params.fetchImpl ?? fetch;
  const controller = new AbortController();
  const onParentAbort = () => controller.abort(params.parentSignal?.reason);
  if (params.parentSignal) {
    params.parentSignal.addEventListener('abort', onParentAbort, { once: true });
  }
  const timeoutId = setTimeout(() => controller.abort(), effectiveTimeoutMs);

  try {
    const upstreamResp = await fetchFn(OPENROUTER_CHAT_URL, {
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
        temperature: 0,
        // Generous outer ceiling + effort cap so Gemini 4 stays responsive and never starves JSON output
        max_tokens: params.mode === 'resync' ? 12288 : 8192,
        reasoning: { effort: params.reasoningEffort },
        response_format: { type: 'json_object' },
        messages: [
          { role: 'system', content: buildSystemPrompt(params.mode, params.perspectiveLeanAxis, params.labelStyle) },
          {
            role: 'user',
            content: [
              { type: 'text', text: params.userPrompt },
              ...(params.cleanImageDataUrl ? [{ type: 'text', text: 'IMAGE 1 (labelled):' }] : []),
              {
                type: 'image_url',
                image_url: { url: params.imageDataUrl },
              },
              ...(params.cleanImageDataUrl
                ? [
                    { type: 'text', text: 'IMAGE 2 (clean):' },
                    { type: 'image_url', image_url: { url: params.cleanImageDataUrl } },
                  ]
                : []),
            ],
          },
        ],
      }),
    });

    if (!upstreamResp.ok) {
      const errText = await upstreamResp.text().catch(() => '');
      const status = upstreamResp.status === 429 ? 429 : 502;
      const publicMsg =
        status === 429
          ? 'Vision provider rate limit exceeded. Please try again shortly.'
          : 'Vision provider returned an upstream error.';
      throw new UpstreamHttpError(
        status,
        `OpenRouter upstream error (${upstreamResp.status}): ${errText.slice(0, 260) || upstreamResp.statusText}`,
        publicMsg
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
      throw new UpstreamHttpError(
        502,
        `OpenRouter (${params.model}): ${data.error.message}`,
        'Vision provider returned an error.',
        { usage }
      );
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
        'Vision model returned an empty response.',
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
        allowedUcis: params.allowedUcis,
        expectedFen: params.expectedFen,
        hasExpectedDiagram: params.hasExpectedDiagram,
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
        `Model (${params.model}) returned invalid/unparseable JSON: ${
          parseErr instanceof Error ? parseErr.message : 'parse error'
        }`,
        'Vision model returned an invalid response.',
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
      throw new UpstreamHttpError(
        504,
        `Vision request (${params.model}) timed out.`,
        'Vision request timed out.'
      );
    }
    throw new UpstreamHttpError(
      502,
      err instanceof Error ? err.message : 'Unexpected vision proxy error.',
      'Vision service encountered an unexpected error.'
    );
  } finally {
    clearTimeout(timeoutId);
    if (params.parentSignal) {
      params.parentSignal.removeEventListener('abort', onParentAbort);
    }
  }
}

async function callOpenRouterWithRetry(params: OpenRouterCallParams): Promise<OpenRouterCallOutput> {
  const outerStartMs = Date.now();
  try {
    const out = await callOpenRouterOnce(params);
    return {
      ...out,
      retried: false,
      retryReason: null,
      initialReasoningEffort: params.reasoningEffort,
      finalReasoningEffort: params.reasoningEffort,
    };
  } catch (err) {
    // Retry once with minimal reasoning if the first attempt returned empty / truncated output
    const isRetryableError =
      err instanceof UpstreamHttpError &&
      err.status === 502 &&
      (err.finishReason === 'length' || err.message.includes('empty response'));

    const remainingMs =
      params.deadlineMs !== undefined ? params.deadlineMs - Date.now() : UPSTREAM_TIMEOUT_MS;

    // Skip retry if error is non-retryable, parameters would be identical (minimal reasoning / calibrate),
    // remaining deadline budget < 10s, or parallel shadow already succeeded.
    const wouldUseIdenticalParams = params.reasoningEffort === 'minimal';
    const shadowAlreadyReady = Boolean(params.shouldSkipRetry?.());

    if (
      !isRetryableError ||
      wouldUseIdenticalParams ||
      remainingMs < MIN_RETRY_BUDGET_MS ||
      shadowAlreadyReady
    ) {
      throw err;
    }

    logger.warn('vision_proxy_retry', {
      requestId: params.requestId,
      mode: params.mode,
      model: params.model,
      initialReasoningEffort: params.reasoningEffort,
      reason: err.message,
      finishReason: err.finishReason,
      usage: err.usage,
      hasReasoning: err.hasReasoning,
      remainingMs,
    });

    try {
      const retryOutput = await callOpenRouterOnce({
        ...params,
        reasoningEffort: 'minimal',
        timeoutMs: Math.min(25_000, remainingMs),
      });
      retryOutput.result.usage = mergeUsageMetrics(err.usage, retryOutput.result.usage);
      retryOutput.result.latencyMs = Math.max(
        retryOutput.result.latencyMs,
        Date.now() - outerStartMs
      );
      return {
        ...retryOutput,
        retried: true,
        retryReason: err.finishReason === 'length' ? 'length_truncated' : 'empty_response',
        initialReasoningEffort: params.reasoningEffort,
        finalReasoningEffort: 'minimal',
      };
    } catch (retryErr) {
      if (retryErr instanceof UpstreamHttpError) {
        throw new UpstreamHttpError(retryErr.status, retryErr.message, retryErr.publicMessage, {
          finishReason: retryErr.finishReason,
          nativeFinishReason: retryErr.nativeFinishReason,
          usage: mergeUsageMetrics(err.usage, retryErr.usage),
          rawContentPreview: retryErr.rawContentPreview,
          hasReasoning: retryErr.hasReasoning,
        });
      }
      throw retryErr;
    }
  }
}

interface ShadowRunOutcome {
  shadow: VisionShadowResult;
  fullResult: NormalizedVisionResult | null;
  finishReason: string | null;
  nativeFinishReason: string | null;
  rawContent: string | null;
}

async function raceWithGraceWindow<T>(promise: Promise<T>, graceMs: number): Promise<T | null> {
  if (graceMs <= 0) return null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  try {
    return await Promise.race([
      promise,
      new Promise<null>((resolve) => {
        timer = setTimeout(() => resolve(null), Math.max(1, Math.floor(graceMs)));
      }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

export interface VisionProxyHandlerDeps {
  verifyAppCheckToken?: (token: string) => Promise<boolean>;
  fetchImpl?: typeof fetch;
  saveDebugCaptureImpl?: typeof saveDebugCapture;
  rateLimiterImpl?: SlidingWindowRateLimiter;
  getOpenRouterApiKey?: () => string;
  getDebugReadToken?: () => string;
  requestDeadlineMs?: number;
  shadowGraceMs?: number;
}

type ProxyRequest = {
  method: string;
  path?: string;
  headers: Record<string, string | string[] | undefined>;
  ip?: string;
  body?: unknown;
  rawBody?: Buffer;
};

type ProxyResponse = {
  set: (key: string, value: string) => unknown;
  status: (code: number) => ProxyResponse;
  json: (payload: unknown) => unknown;
  send: (payload: unknown) => unknown;
};

export function createVisionProxyHandler(deps: VisionProxyHandlerDeps = {}) {
  const verifyAppCheck = deps.verifyAppCheckToken ?? defaultVerifyAppCheckToken;
  const fetchImpl = deps.fetchImpl ?? fetch;
  const saveDebugCaptureImpl = deps.saveDebugCaptureImpl ?? saveDebugCapture;
  const activeRateLimiter = deps.rateLimiterImpl ?? rateLimiter;
  const getApiKey =
    deps.getOpenRouterApiKey ??
    (() => (openRouterApiKey.value() || process.env.OPENROUTER_API_KEY || '').trim());
  const getDebugToken =
    deps.getDebugReadToken ??
    (() => (debugReadToken.value() || process.env.DEBUG_READ_TOKEN || '').trim());
  const requestDeadlineBudgetMs = deps.requestDeadlineMs ?? REQUEST_DEADLINE_MS;
  const shadowGraceMs = deps.shadowGraceMs ?? SHADOW_GRACE_MS;

  return async (req: ProxyRequest, res: ProxyResponse): Promise<void> => {
    const isEmulator = process.env.FUNCTIONS_EMULATOR === 'true';
    const rawOrigin = req.headers.origin;
    const origin =
      typeof rawOrigin === 'string' && rawOrigin.trim() ? rawOrigin.trim() : undefined;

    res.set('Cache-Control', 'no-store');
    res.set('X-Content-Type-Options', 'nosniff');
    res.set('Referrer-Policy', 'no-referrer');
    res.set('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    res.set('Access-Control-Allow-Headers', 'Content-Type, X-Firebase-AppCheck');

    if (origin) {
      if (!isAllowedOrigin(origin, { isEmulator })) {
        res.status(403).json({ ok: false, error: 'Origin not allowed.' });
        return;
      }
      res.set('Access-Control-Allow-Origin', origin);
      res.set('Vary', 'Origin');
    }

    if (req.method === 'OPTIONS') {
      res.status(204).send('');
      return;
    }

    const reqPath = (req.path || '/').replace(/\/+$/, '');
    const apiKey = getApiKey();
    const envModel = (process.env.OPENROUTER_MODEL || '').trim();
    const hasEnvModel = ALLOWED_OPENROUTER_MODELS.has(envModel);
    const effectiveDefaultModel = hasEnvModel ? envModel : DEFAULT_OPENROUTER_MODEL;
    // An explicitly configured model applies to every mode.
    const modelByMode = hasEnvModel
      ? {
          calibrate: envModel,
          disambiguate: envModel,
          resync: envModel,
          calibrate_and_sync: envModel,
        }
      : DEFAULT_MODEL_BY_MODE;
    const activeShadowModel = resolveConfiguredShadowModel(
      process.env.OPENROUTER_SHADOW_MODEL,
      effectiveDefaultModel
    );

    if (
      req.method === 'GET' &&
      (reqPath === '' || reqPath === '/api/vision' || reqPath.endsWith('/health'))
    ) {
      res.status(200).json({
        ok: true,
        configured: Boolean(apiKey),
        defaultModel: effectiveDefaultModel,
        defaultShadowModel: DEFAULT_SHADOW_MODEL,
        activeShadowModel: activeShadowModel ?? null,
        modelByMode,
        // A mode whose main model is the shadow model runs without a shadow.
        shadowModelByMode: Object.fromEntries(
          Object.entries(modelByMode).map(([mode, model]) => [
            mode,
            activeShadowModel && activeShadowModel !== model ? activeShadowModel : null,
          ])
        ),
        allowedModels: Array.from(ALLOWED_OPENROUTER_MODELS),
        modes: ['calibrate', 'resync', 'calibrate_and_sync', 'disambiguate'],
      });
      return;
    }

    if (req.method !== 'POST') {
      res.status(405).json({ ok: false, error: 'Method not allowed. Use GET /health or POST.' });
      return;
    }

    // Reject oversized payloads before inspecting req.body
    const clHeader = req.headers['content-length'];
    const clStr = Array.isArray(clHeader) ? clHeader[0] : clHeader;
    const parsedContentLength = clStr ? Number(clStr) : 0;
    const rawBodyLength = Buffer.isBuffer(req.rawBody) ? req.rawBody.length : 0;
    if (
      (Number.isFinite(parsedContentLength) && parsedContentLength > MAX_REQUEST_BYTES) ||
      rawBodyLength > MAX_REQUEST_BYTES
    ) {
      res.status(413).json({ ok: false, error: 'Request payload too large.' });
      return;
    }

    const clientIp = extractClientIp(req.headers, req.ip);
    const rate = activeRateLimiter.checkAndConsume(clientIp);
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

    // Check optional authorized debug token (bypasses App Check & unlocks model/shadow overrides)
    const expectedDebugToken = getDebugToken();
    const providedDebugToken = extractDebugToken(req.headers);
    const hasValidDebugToken =
      Boolean(expectedDebugToken && providedDebugToken) &&
      isValidBearerSecret(expectedDebugToken, providedDebugToken!);

    // Verify Firebase App Check token when enforced (or when missing Origin in production)
    const appCheckEnforced =
      !isEmulator && process.env.VISION_ENFORCE_APP_CHECK !== 'false';
    const rawAppCheck = req.headers['x-firebase-appcheck'];
    const appCheckToken =
      (Array.isArray(rawAppCheck) ? rawAppCheck[0] : rawAppCheck)?.trim() || '';

    let hasValidAppCheck = false;
    if (!hasValidDebugToken && appCheckToken && (appCheckEnforced || (!origin && !isEmulator))) {
      hasValidAppCheck = await verifyAppCheck(appCheckToken);
    }

    if (appCheckEnforced && !hasValidDebugToken && !hasValidAppCheck) {
      res.status(401).json({ ok: false, error: 'Missing or invalid App Check token.' });
      return;
    }

    if (
      !origin &&
      !isAllowedOrigin(undefined, {
        isEmulator,
        hasAuthenticatedToken: hasValidDebugToken || hasValidAppCheck,
      })
    ) {
      res.status(403).json({ ok: false, error: 'Origin not allowed.' });
      return;
    }

    if (!apiKey) {
      res.status(503).json({
        ok: false,
        error: 'Vision service is not configured.',
      });
      return;
    }

    // Read only explicit known fields (avoid cloning arbitrary untrusted req.body properties)
    const bodyObj =
      req.body && typeof req.body === 'object' && !Array.isArray(req.body)
        ? (req.body as Record<string, unknown>)
        : null;
    const explicitBody = bodyObj
      ? {
          mode: inferModeFromPath(reqPath, bodyObj.mode),
          imageBase64: bodyObj.imageBase64,
          imageDataUrl: bodyObj.imageDataUrl,
          cleanImageBase64: bodyObj.cleanImageBase64,
          labelStyle: bodyObj.labelStyle,
          model: bodyObj.model,
          shadowModel: bodyObj.shadowModel,
          expectedFen: bodyObj.expectedFen,
          expectedOrientation: bodyObj.expectedOrientation,
          hintCorners: bodyObj.hintCorners,
          legalMoves: bodyObj.legalMoves,
          pendingOpponentMove: bodyObj.pendingOpponentMove,
          changedSquaresHint: bodyObj.changedSquaresHint,
          hasBeforeAfterSplit: bodyObj.hasBeforeAfterSplit,
          hasGridOverlay: bodyObj.hasGridOverlay,
          hasExpectedDiagram: bodyObj.hasExpectedDiagram,
          perspectiveLeanAxis: bodyObj.perspectiveLeanAxis,
          diagramLayout: bodyObj.diagramLayout,
          triggerReason: bodyObj.triggerReason,
          gameId: bodyObj.gameId,
          localSignals: bodyObj.localSignals,
        }
      : req.body;

    const allowModelOverride =
      hasValidDebugToken || process.env.VISION_ALLOW_CLIENT_MODEL_OVERRIDE === 'true';

    const validated = validateVisionRequest(explicitBody, effectiveDefaultModel, {
      allowModelOverride,
      defaultShadowModel: activeShadowModel,
      defaultModelByMode: modelByMode,
    });
    if (!validated.ok) {
      res.status(validated.status).json({ ok: false, error: validated.error });
      return;
    }

    const requestId = randomUUID().slice(0, 12);
    const payload = validated.value;
    const allowedUcis = extractAllowedUcis(payload.legalMoves, payload.pendingOpponentMove);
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
      hasExpectedDiagram: payload.hasExpectedDiagram,
      perspectiveLeanAxis: payload.perspectiveLeanAxis,
      diagramLayout: payload.diagramLayout,
      labelStyle: payload.labelStyle,
      hasCleanPhoto: Boolean(payload.cleanImageDataUrl),
    });
    const fallbackOrientation = payload.expectedOrientation ?? 'white';
    // Use low effort across calibrate, disambiguate, resync, and calibrate_and_sync
    const reasoningEffort: 'low' = 'low';

    const deadlineMs = Date.now() + requestDeadlineBudgetMs;
    const remainingMs = () => Math.max(0, deadlineMs - Date.now());

    let shadowSucceeded = false;
    let shadowStartMs = 0;
    let shadowAbortController: AbortController | null = null;
    let shadowPromise: Promise<ShadowRunOutcome> | null = null;
    if (payload.shadowModel) {
      const shadowModel = payload.shadowModel;
      shadowStartMs = Date.now();
      shadowAbortController = new AbortController();
      shadowPromise = callOpenRouterOnce({
        requestId,
        apiKey,
        model: shadowModel,
        mode: payload.mode,
        userPrompt,
        imageDataUrl: payload.imageDataUrl,
        cleanImageDataUrl: payload.cleanImageDataUrl,
        labelStyle: payload.labelStyle,
        fallbackOrientation,
        reasoningEffort,
        allowedUcis,
        expectedFen: payload.expectedFen,
        hasExpectedDiagram: payload.hasExpectedDiagram,
        perspectiveLeanAxis: payload.perspectiveLeanAxis,
        timeoutMs: SHADOW_TIMEOUT_MS,
        deadlineMs,
        parentSignal: shadowAbortController.signal,
        fetchImpl,
      })
        .then((out): ShadowRunOutcome => {
          shadowSucceeded = true;
          return {
            fullResult: out.result,
            finishReason: out.finishReason,
            nativeFinishReason: out.nativeFinishReason,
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
              matchesExpected: out.result.matchesExpected,
              discrepancies: out.result.discrepancies,
              suggestedHint: out.result.suggestedHint,
              verdict: out.result.verdict ?? null,
              detectedUci: out.result.detectedUci ?? null,
              confidence: out.result.confidence,
              issues: out.result.issues,
              usage: out.result.usage ?? null,
            },
          };
        })
        .catch((err): ShadowRunOutcome => ({
          fullResult: null,
          finishReason: err instanceof UpstreamHttpError ? err.finishReason : null,
          nativeFinishReason: err instanceof UpstreamHttpError ? err.nativeFinishReason : null,
          rawContent: err instanceof UpstreamHttpError ? err.rawContentPreview : null,
          shadow: {
            ok: false,
            model: shadowModel,
            latencyMs: Date.now() - shadowStartMs,
            boardVisible: false,
            handPresent: false,
            orientation: null,
            corners: null,
            fenPlacement: null,
            matchesExpected: null,
            discrepancies: [],
            suggestedHint: null,
            verdict: null,
            detectedUci: null,
            confidence: 0,
            issues: [],
            usage: err instanceof UpstreamHttpError ? err.usage : null,
            error: err instanceof Error ? err.message : 'Shadow model failed.',
          },
        }));
    }

    const primarySettled = await callOpenRouterWithRetry({
      requestId,
      apiKey,
      model: payload.model,
      mode: payload.mode,
      userPrompt,
      imageDataUrl: payload.imageDataUrl,
      cleanImageDataUrl: payload.cleanImageDataUrl,
      labelStyle: payload.labelStyle,
      fallbackOrientation,
      reasoningEffort,
      allowedUcis,
      expectedFen: payload.expectedFen,
      hasExpectedDiagram: payload.hasExpectedDiagram,
      perspectiveLeanAxis: payload.perspectiveLeanAxis,
      deadlineMs,
      fetchImpl,
      shouldSkipRetry: () => shadowSucceeded,
    }).then(
      (value) => ({ ok: true as const, value }),
      (error) => ({ ok: false as const, error })
    );

    const requestLogMeta = {
      expectedFen: payload.expectedFen ?? null,
      expectedOrientation: payload.expectedOrientation ?? null,
      pendingOpponentMove: payload.pendingOpponentMove ?? null,
      changedSquaresHint: payload.changedSquaresHint ?? null,
      labelStyle: payload.labelStyle ?? null,
      hasCleanPhoto: Boolean(payload.cleanImageDataUrl),
      imageChars: payload.imageDataUrl.length,
      cleanImageChars: payload.cleanImageDataUrl?.length ?? 0,
      hasBeforeAfterSplit: payload.hasBeforeAfterSplit ?? false,
      hasGridOverlay: payload.hasGridOverlay ?? false,
      hasExpectedDiagram: payload.hasExpectedDiagram ?? false,
      perspectiveLeanAxis: payload.perspectiveLeanAxis ?? null,
      diagramLayout: payload.diagramLayout ?? null,
      legalMovesCount: payload.legalMoves?.length ?? 0,
      localSignals: payload.localSignals ?? null,
    };

    if (primarySettled.ok) {
      const {
        result: primary,
        finishReason,
        nativeFinishReason,
        rawContent,
        retried,
        retryReason,
        initialReasoningEffort,
        finalReasoningEffort,
      } = primarySettled.value;

      // Never let an optional shadow run block a successful primary response past the grace window
      const shadowOutcome = shadowPromise
        ? await raceWithGraceWindow(shadowPromise, Math.min(shadowGraceMs, remainingMs()))
        : null;

      if (!shadowOutcome && shadowAbortController) {
        shadowAbortController.abort();
      }

      if (shadowOutcome) {
        const comparison = computeShadowComparison(primary, shadowOutcome.shadow);
        primary.shadow = shadowOutcome.shadow;
        primary.shadowComparison = comparison;
      }

      const shadowStatus = !payload.shadowModel
        ? 'disabled'
        : !shadowOutcome
          ? 'grace_timeout'
          : shadowOutcome.shadow.ok
            ? 'completed'
            : 'error';

      const shadowLogPayload = shadowOutcome
        ? {
            ...shadowOutcome.shadow,
            finishReason: shadowOutcome.finishReason,
            nativeFinishReason: shadowOutcome.nativeFinishReason,
            rawContent: shadowOutcome.rawContent?.slice(0, 1200) ?? null,
          }
        : payload.shadowModel
          ? {
              ok: false,
              timedOut: true,
              model: payload.shadowModel,
              latencyMs: Math.max(0, Date.now() - shadowStartMs),
              boardVisible: false,
              handPresent: false,
              orientation: null,
              corners: null,
              fenPlacement: null,
              matchesExpected: null,
              discrepancies: [],
              suggestedHint: null,
              verdict: null,
              detectedUci: null,
              confidence: 0,
              issues: [],
              usage: null,
              finishReason: null,
              nativeFinishReason: null,
              rawContent: null,
              error: 'Shadow exceeded grace window and was aborted.',
            }
          : null;

      const logRecord = {
        requestId,
        mode: payload.mode,
        triggerReason: payload.triggerReason ?? null,
        gameId: payload.gameId ?? null,
        model: primary.model,
        latencyMs: primary.latencyMs,
        initialReasoningEffort: initialReasoningEffort ?? reasoningEffort,
        finalReasoningEffort: finalReasoningEffort ?? reasoningEffort,
        retried: Boolean(retried),
        retryReason: retryReason ?? null,
        finishReason,
        nativeFinishReason,
        fallbackUsed: false,
        shadowAttempted: Boolean(payload.shadowModel),
        shadowStatus,
        ...requestLogMeta,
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
        shadow: shadowLogPayload,
        shadowComparison: primary.shadowComparison ?? null,
      };

      const debugUri = await saveDebugCaptureImpl({
        requestId,
        imageDataUrl: payload.imageDataUrl,
        cleanImageDataUrl: payload.cleanImageDataUrl,
        metadata: logRecord,
      });

      logger.info('vision_proxy_response', {
        ...logRecord,
        debugCaptureUri: debugUri,
      });

      res.status(200).json(primary);
      return;
    }

    // Primary failed — await shadow (within remaining request deadline) BEFORE finalizing debug capture
    const shadowOutcome = shadowPromise
      ? await raceWithGraceWindow(shadowPromise, remainingMs())
      : null;

    if (!shadowOutcome && shadowAbortController) {
      shadowAbortController.abort();
    }

    const err = primarySettled.error;
    const status = err instanceof UpstreamHttpError ? err.status : 502;
    const internalMsg = err instanceof Error ? err.message : 'Unexpected vision proxy error.';
    const publicMsg =
      err instanceof UpstreamHttpError
        ? err.publicMessage
        : 'Vision service encountered an unexpected error.';

    const errorShadowStatus = !payload.shadowModel
      ? 'disabled'
      : !shadowOutcome
        ? 'grace_timeout'
        : shadowOutcome.fullResult
          ? 'promoted_fallback'
          : 'error';

    const primaryErrorDiagnostics = {
      requestId,
      mode: payload.mode,
      triggerReason: payload.triggerReason ?? null,
      gameId: payload.gameId ?? null,
      model: payload.model,
      reasoningEffort,
      status,
      error: internalMsg,
      shadowAttempted: Boolean(payload.shadowModel),
      shadowStatus: errorShadowStatus,
      ...requestLogMeta,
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
            nativeFinishReason: shadowOutcome.nativeFinishReason,
            rawContent: shadowOutcome.rawContent?.slice(0, 1200) ?? null,
          }
        : null,
    };

    // Decide final outcome BEFORE calling saveDebugCapture once so result.json matches the HTTP response
    if (shadowOutcome?.fullResult) {
      const promoted: NormalizedVisionResult = {
        ...shadowOutcome.fullResult,
        fallbackUsed: true,
        fallbackFromModel: payload.model,
      };

      const promotedRecord = {
        requestId,
        mode: payload.mode,
        triggerReason: payload.triggerReason ?? null,
        gameId: payload.gameId ?? null,
        model: promoted.model,
        latencyMs: promoted.latencyMs,
        reasoningEffort,
        finishReason: shadowOutcome.finishReason,
        nativeFinishReason: shadowOutcome.nativeFinishReason,
        fallbackUsed: true,
        fallbackFromModel: payload.model,
        shadowAttempted: true,
        shadowStatus: 'promoted_fallback',
        ...requestLogMeta,
        boardVisible: promoted.boardVisible,
        handPresent: promoted.handPresent,
        orientation: promoted.orientation,
        corners: promoted.corners,
        fenPlacement: promoted.fenPlacement,
        matchesExpected: promoted.matchesExpected,
        discrepancies: promoted.discrepancies,
        suggestedHint: promoted.suggestedHint,
        verdict: promoted.verdict ?? null,
        detectedUci: promoted.detectedUci ?? null,
        confidence: promoted.confidence,
        issues: promoted.issues,
        usage: promoted.usage ?? null,
        rawContent: shadowOutcome.rawContent?.slice(0, 1200) ?? null,
        primaryError: {
          model: payload.model,
          status,
          error: internalMsg,
          finishReason: primaryErrorDiagnostics.finishReason,
          nativeFinishReason: primaryErrorDiagnostics.nativeFinishReason,
          usage: primaryErrorDiagnostics.usage,
          rawContentPreview: primaryErrorDiagnostics.rawContentPreview,
          hasReasoning: primaryErrorDiagnostics.hasReasoning,
        },
      };

      const promotedDebugUri = await saveDebugCaptureImpl({
        requestId,
        imageDataUrl: payload.imageDataUrl,
        cleanImageDataUrl: payload.cleanImageDataUrl,
        metadata: promotedRecord,
      });

      logger.error('vision_proxy_error', {
        ...primaryErrorDiagnostics,
        debugCaptureUri: promotedDebugUri,
      });

      logger.info('vision_proxy_response', {
        ...promotedRecord,
        debugCaptureUri: promotedDebugUri,
      });

      res.status(200).json(promoted);
      return;
    }

    const errorDebugUri = await saveDebugCaptureImpl({
      requestId,
      imageDataUrl: payload.imageDataUrl,
      cleanImageDataUrl: payload.cleanImageDataUrl,
      metadata: primaryErrorDiagnostics,
    });

    logger.error('vision_proxy_error', {
      ...primaryErrorDiagnostics,
      debugCaptureUri: errorDebugUri,
    });

    res.status(status).json({ ok: false, error: publicMsg });
  };
}

export const visionProxy = onRequest(
  {
    region: 'us-central1',
    memory: '512MiB',
    concurrency: 8,
    timeoutSeconds: 55,
    maxInstances: 5,
    secrets: [openRouterApiKey, debugReadToken],
  },
  createVisionProxyHandler()
);

/**
 * Lightweight, App-Check-protected client telemetry endpoint for TTS errors/tests,
 * aggregated local vision detection latency, Hydrogen escalation reasons/frequency,
 * and unhandled client errors. Writes structured JSON directly to Cloud Logging.
 */
export const clientLog = onRequest(
  {
    region: 'us-central1',
    memory: '256MiB',
    concurrency: 16,
    timeoutSeconds: 10,
    maxInstances: 2,
  },
  createClientLogHandler({
    isAllowedOrigin,
    extractClientIp,
    verifyAppCheckToken: defaultVerifyAppCheckToken,
    rateLimiter: clientLogRateLimiter,
  })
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
        error: 'Debug read endpoint is not configured.',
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

    const deadlineController = new AbortController();
    const deadlineTimer = setTimeout(() => deadlineController.abort(), DEBUG_REQUEST_DEADLINE_MS);

    try {
      if (route.kind === 'days') {
        const daysRes = await listDebugCaptureDays(route.limitDays, deadlineController.signal);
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
          signal: deadlineController.signal,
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
        const capRes = await readDebugCaptureResult(route.day, route.id, deadlineController.signal);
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
        const frameRes = await readDebugCaptureFrame(
          route.day,
          route.id,
          deadlineController.signal
        );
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
        res.set('Content-Security-Policy', "default-src 'none'; sandbox");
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
    } finally {
      clearTimeout(deadlineTimer);
    }
  }
);
