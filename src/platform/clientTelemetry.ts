/**
 * Lightweight, batched client telemetry for Overboard.
 *
 * Sends structured diagnostics (TTS errors/tests, aggregated local CV latency,
 * Hydrogen escalation frequency/reasons, and unhandled JS errors) to
 * `POST /api/client-log` with Firebase App Check protection.
 *
 * Designed to never throw, never block gameplay, and stay strictly bounded in
 * memory and request volume.
 */

import { getAppCheckTokenHeader } from './firebaseAppCheck.ts';
import { getLogGameId } from './logContext.ts';

export type TelemetryEventType =
  | 'tts_error'
  | 'tts_test'
  | 'vision_metrics'
  | 'hydrogen_call'
  | 'game_summary'
  | 'client_error';

export type TelemetrySeverity = 'info' | 'warn' | 'error';

export type TelemetryData = Record<string, string | number | boolean | null | undefined>;

export interface TelemetryEvent {
  type: TelemetryEventType;
  severity: TelemetrySeverity;
  ts: number;
  data: Record<string, string | number | boolean | null>;
}

export interface ClientTelemetryOptions {
  endpoint?: string;
  flushIntervalMs?: number;
  maxQueueSize?: number;
  maxBatchSize?: number;
  appVersion?: string;
  fetchImpl?: typeof fetch;
  getAuthHeaders?: () => Promise<Record<string, string>>;
}

/** Release baked in at build time; `unknown` if this module runs without the Vite config. */
export const APP_RELEASE = typeof __APP_RELEASE__ === 'string' ? __APP_RELEASE__ : 'unknown';

const DEFAULT_ENDPOINT = '/api/client-log';
const DEFAULT_FLUSH_INTERVAL_MS = 15_000;
const DEFAULT_MAX_QUEUE_SIZE = 50;
const DEFAULT_MAX_BATCH_SIZE = 20;

function generateSessionId(): string {
  try {
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
      return crypto.randomUUID().slice(0, 16);
    }
  } catch {
    // Fallback below
  }
  return `s_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function detectDisplayMode(): string {
  if (typeof window === 'undefined') return 'node';
  try {
    const nav = navigator as unknown as { standalone?: boolean };
    if (nav.standalone === true) return 'standalone_ios';
    if (typeof window.matchMedia === 'function') {
      if (window.matchMedia('(display-mode: standalone)').matches) return 'standalone';
      if (window.matchMedia('(display-mode: fullscreen)').matches) return 'fullscreen';
      if (window.matchMedia('(display-mode: minimal-ui)').matches) return 'minimal-ui';
    }
  } catch {
    // Ignore matchMedia errors
  }
  return 'browser';
}

function cleanData(data: TelemetryData): Record<string, string | number | boolean | null> {
  const out: Record<string, string | number | boolean | null> = {};
  let count = 0;
  for (const [k, v] of Object.entries(data)) {
    if (count >= 24) break;
    if (v === undefined) continue;
    const key = k.slice(0, 48);
    if (typeof v === 'number') {
      if (!Number.isFinite(v)) continue;
      out[key] = Math.round(v * 1000) / 1000;
      count++;
    } else if (typeof v === 'string') {
      out[key] = v.slice(0, 240);
      count++;
    } else if (typeof v === 'boolean' || v === null) {
      out[key] = v;
      count++;
    }
  }
  return out;
}

export class ClientTelemetry {
  private readonly endpoint: string;
  private readonly flushIntervalMs: number;
  private readonly maxQueueSize: number;
  private readonly maxBatchSize: number;
  private readonly appVersion: string;
  private readonly sessionId: string;
  private readonly fetchImpl: typeof fetch | null;
  private readonly hasCustomFetch: boolean;
  private readonly getAuthHeaders: () => Promise<Record<string, string>>;

  private queue: TelemetryEvent[] = [];
  private flushTimer: ReturnType<typeof setTimeout> | null = null;
  private inFlightCount = 0;
  private cachedAuthHeaders: Record<string, string> = {};
  private cachedAuthAtMs = 0;
  private recentErrorFingerprints = new Map<string, number>();

  constructor(options: ClientTelemetryOptions = {}) {
    this.endpoint = options.endpoint ?? DEFAULT_ENDPOINT;
    this.flushIntervalMs = Math.max(1000, options.flushIntervalMs ?? DEFAULT_FLUSH_INTERVAL_MS);
    this.maxQueueSize = Math.max(5, options.maxQueueSize ?? DEFAULT_MAX_QUEUE_SIZE);
    this.maxBatchSize = Math.min(25, Math.max(1, options.maxBatchSize ?? DEFAULT_MAX_BATCH_SIZE));
    this.appVersion = options.appVersion ?? APP_RELEASE;
    this.sessionId = generateSessionId();
    this.hasCustomFetch = Boolean(options.fetchImpl);
    this.fetchImpl =
      options.fetchImpl ??
      (typeof fetch === 'function' ? fetch.bind(globalThis) : null);
    this.getAuthHeaders = options.getAuthHeaders ?? (() => getAppCheckTokenHeader(2000));
  }

  /** Eagerly warm the cached App Check header so synchronous keepalive flushes on unload have it ready. */
  public warmAuthHeaders(): void {
    if (typeof window === 'undefined' && !this.hasCustomFetch) return;
    void this.resolveAuthHeaders();
  }

  private async resolveAuthHeaders(): Promise<Record<string, string>> {
    try {
      const headers = await this.getAuthHeaders();
      if (headers && Object.keys(headers).length > 0) {
        this.cachedAuthHeaders = { ...headers };
        this.cachedAuthAtMs = Date.now();
      }
      return headers;
    } catch {
      return this.cachedAuthHeaders;
    }
  }

  private getSyncCachedAuthHeaders(): Record<string, string> {
    // Reuse cached App Check token up to 45 min old for synchronous keepalive flushes on unload
    if (this.cachedAuthAtMs > 0 && Date.now() - this.cachedAuthAtMs < 45 * 60_000) {
      return this.cachedAuthHeaders;
    }
    return {};
  }

  public getSessionId(): string {
    return this.sessionId;
  }

  public getQueueLength(): number {
    return this.queue.length;
  }

  public record(
    type: TelemetryEventType,
    data: TelemetryData,
    options: { severity?: TelemetrySeverity; immediate?: boolean; dedupeKey?: string; dedupeWindowMs?: number } = {}
  ): void {
    const now = Date.now();
    if (options.dedupeKey) {
      const windowMs = options.dedupeWindowMs ?? 30_000;
      const last = this.recentErrorFingerprints.get(options.dedupeKey);
      if (last !== undefined && now - last < windowMs) {
        return;
      }
      this.recentErrorFingerprints.set(options.dedupeKey, now);
      if (this.recentErrorFingerprints.size > 64) {
        const oldestKey = this.recentErrorFingerprints.keys().next().value;
        if (oldestKey !== undefined) this.recentErrorFingerprints.delete(oldestKey);
      }
    }

    this.queue.push({
      type,
      severity: options.severity ?? 'info',
      ts: now,
      // The current game id goes first so the 24-key cap can never drop it.
      data: cleanData({ gameId: getLogGameId() ?? undefined, ...data }),
    });

    if (this.queue.length > this.maxQueueSize) {
      this.queue.splice(0, this.queue.length - this.maxQueueSize);
    }

    if (options.immediate || this.queue.length >= this.maxBatchSize) {
      void this.flush();
    } else {
      this.scheduleFlush();
    }
  }

  private scheduleFlush(): void {
    if (this.flushTimer !== null) return;
    this.flushTimer = setTimeout(() => {
      this.flushTimer = null;
      void this.flush();
    }, this.flushIntervalMs);
  }

  public async flush(options: { keepalive?: boolean } = {}): Promise<boolean> {
    if (this.flushTimer !== null) {
      clearTimeout(this.flushTimer);
      this.flushTimer = null;
    }
    if (this.queue.length === 0 || !this.fetchImpl) {
      return false;
    }
    // Skip network calls in non-browser unit tests unless fetchImpl was explicitly injected
    if (typeof window === 'undefined' && !this.hasCustomFetch) {
      this.queue = [];
      return false;
    }
    if (this.inFlightCount > 0 && !options.keepalive) {
      this.scheduleFlush();
      return false;
    }

    const batch = this.queue.splice(0, this.maxBatchSize);
    this.inFlightCount += 1;
    try {
      // On keepalive/unload flushes, invoke fetch synchronously without awaiting async token IPC
      // so browsers preserve the request during page teardown.
      const authHeaders = options.keepalive
        ? this.getSyncCachedAuthHeaders()
        : await this.resolveAuthHeaders();
      const res = await this.fetchImpl(this.endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...authHeaders,
        },
        body: JSON.stringify({
          sessionId: this.sessionId,
          appVersion: this.appVersion,
          displayMode: detectDisplayMode(),
          events: batch,
        }),
        keepalive: Boolean(options.keepalive),
      });
      return res.ok;
    } catch {
      return false;
    } finally {
      this.inFlightCount = Math.max(0, this.inFlightCount - 1);
      if (this.queue.length > 0 && !options.keepalive) {
        this.scheduleFlush();
      }
    }
  }

  public dispose(): void {
    if (this.flushTimer !== null) {
      clearTimeout(this.flushTimer);
      this.flushTimer = null;
    }
    this.queue = [];
  }
}

export interface VisionMetricsSummary {
  engineId: string;
  frameCount: number;
  handFrames: number;
  p50Ms: number;
  p95Ms: number;
  maxMs: number;
  avgMs: number;
  localMoves: number;
  hydrogenCalls: number;
  hydrogenRatio: number;
  windowSec: number;
}

/**
 * Aggregates per-frame local CV inference latencies and local-vs-Hydrogen move counts
 * into compact periodic summaries (zero per-frame network overhead).
 */
export class VisionLatencyTracker {
  private latenciesMs: number[] = [];
  private maxSampleCount = 600;
  private totalFrames = 0;
  private handFrames = 0;
  private localMoves = 0;
  private hydrogenCalls = 0;
  private engineId = 'unknown';
  private windowStartedAtMs = Date.now();

  public recordFrame(
    latencyMs: number,
    opts: { engineId: string; isHandPresent: boolean }
  ): void {
    this.engineId = opts.engineId;
    this.totalFrames += 1;
    if (opts.isHandPresent) {
      this.handFrames += 1;
    }
    if (Number.isFinite(latencyMs) && latencyMs >= 0) {
      if (this.latenciesMs.length < this.maxSampleCount) {
        this.latenciesMs.push(latencyMs);
      } else {
        // Uniform reservoir sampling (Algorithm R) so >600-frame windows stay unbiased
        const idx = Math.floor(Math.random() * this.totalFrames);
        if (idx < this.maxSampleCount) {
          this.latenciesMs[idx] = latencyMs;
        }
      }
    }
  }

  public recordLocalMove(): void {
    this.localMoves += 1;
  }

  public recordHydrogenCall(): void {
    this.hydrogenCalls += 1;
  }

  public snapshotAndReset(nowMs = Date.now()): VisionMetricsSummary | null {
    const sampleCount = this.latenciesMs.length;
    if (this.totalFrames === 0 && this.localMoves === 0 && this.hydrogenCalls === 0) {
      this.windowStartedAtMs = nowMs;
      return null;
    }

    let p50Ms = 0;
    let p95Ms = 0;
    let maxMs = 0;
    let avgMs = 0;

    if (sampleCount > 0) {
      const sorted = this.latenciesMs.slice().sort((a, b) => a - b);
      let sum = 0;
      for (const v of sorted) sum += v;
      avgMs = Math.round((sum / sampleCount) * 10) / 10;
      p50Ms = Math.round(sorted[Math.floor((sampleCount - 1) * 0.5)] * 10) / 10;
      p95Ms = Math.round(sorted[Math.floor((sampleCount - 1) * 0.95)] * 10) / 10;
      maxMs = Math.round(sorted[sampleCount - 1] * 10) / 10;
    }

    const totalResolutions = this.localMoves + this.hydrogenCalls;
    const hydrogenRatio =
      totalResolutions > 0
        ? Math.round((this.hydrogenCalls / totalResolutions) * 1000) / 1000
        : 0;
    const windowSec = Math.max(1, Math.round((nowMs - this.windowStartedAtMs) / 1000));

    const summary: VisionMetricsSummary = {
      engineId: this.engineId,
      frameCount: this.totalFrames,
      handFrames: this.handFrames,
      p50Ms,
      p95Ms,
      maxMs,
      avgMs,
      localMoves: this.localMoves,
      hydrogenCalls: this.hydrogenCalls,
      hydrogenRatio,
      windowSec,
    };

    this.latenciesMs = [];
    this.totalFrames = 0;
    this.handFrames = 0;
    this.localMoves = 0;
    this.hydrogenCalls = 0;
    this.windowStartedAtMs = nowMs;
    return summary;
  }
}

export const clientTelemetry = new ClientTelemetry();

export function installGlobalErrorTelemetry(
  telemetry: ClientTelemetry = clientTelemetry,
  options: { onBeforeUnloadFlush?: () => void } = {}
): () => void {
  if (typeof window === 'undefined') {
    return () => {};
  }

  telemetry.warmAuthHeaders();

  const onError = (event: ErrorEvent) => {
    const message = String(event.message || 'Unknown error').slice(0, 200);
    const source = String(event.filename || '').slice(-80);
    telemetry.record(
      'client_error',
      {
        kind: 'window_error',
        message,
        source,
        line: event.lineno || 0,
        col: event.colno || 0,
      },
      { severity: 'error', dedupeKey: `err:${message}:${event.lineno}` }
    );
  };

  const onRejection = (event: PromiseRejectionEvent) => {
    const reason = event.reason;
    const message =
      reason instanceof Error
        ? reason.message
        : typeof reason === 'string'
          ? reason
          : 'Unhandled promise rejection';
    telemetry.record(
      'client_error',
      {
        kind: 'unhandled_rejection',
        message: message.slice(0, 200),
      },
      { severity: 'error', dedupeKey: `rej:${message.slice(0, 80)}` }
    );
  };

  const flushOnUnload = () => {
    try {
      options.onBeforeUnloadFlush?.();
    } catch {
      // Never block page teardown
    }
    void telemetry.flush({ keepalive: true });
  };

  const onVisibilityChange = () => {
    if (document.visibilityState === 'hidden') {
      flushOnUnload();
    }
  };

  const onPageHide = () => {
    flushOnUnload();
  };

  window.addEventListener('error', onError);
  window.addEventListener('unhandledrejection', onRejection);
  document.addEventListener('visibilitychange', onVisibilityChange);
  window.addEventListener('pagehide', onPageHide);

  return () => {
    window.removeEventListener('error', onError);
    window.removeEventListener('unhandledrejection', onRejection);
    document.removeEventListener('visibilitychange', onVisibilityChange);
    window.removeEventListener('pagehide', onPageHide);
  };
}
