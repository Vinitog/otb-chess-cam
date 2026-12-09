import type {
  BoardCorners,
  BoardObservation,
  BoardOrientation,
  BoardVisionEngine,
  NormalizedPoint,
  SquareChangeMap,
  SquareProbabilities,
  VisionFrameContext,
} from '../types/index.ts';
import type { ImageDataLike } from './wakeOnMotion.ts';

export type RemoteServerEngineId = 'classical_opencv' | 'onnx_square_query' | 'yolo_stub';

export type RemoteConnectionState = 'disconnected' | 'connecting' | 'connected' | 'error';

export interface RemoteEngineHealthInfo {
  id: string;
  name: string;
  description: string;
  ready: boolean;
  modelLoaded: boolean;
  requiresWeights: boolean;
  runtime: string;
  details: Record<string, unknown>;
}

export interface RemoteRuntimeInfo {
  installed: boolean;
  version?: string | null;
  providers?: string[] | null;
}

export interface RemoteGpuInfo {
  available: boolean;
  backends: string[];
  devices: string[];
}

export interface RemoteHealthResponse {
  status: 'ok' | 'degraded';
  version: string;
  engines: RemoteEngineHealthInfo[];
  runtimes: Record<string, RemoteRuntimeInfo>;
  gpu: RemoteGpuInfo;
}

export interface RemoteAutoCornersResponse {
  detectedCorners: BoardCorners | null;
  confidence: number;
  latencyMs: number;
  method: string;
  debugOverlayDataUrl?: string;
}

export interface WebSocketLike {
  readonly readyState: number;
  binaryType: string;
  onopen: ((ev: unknown) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  send(data: string | ArrayBuffer | ArrayBufferView | Blob): void;
  close(code?: number, reason?: string): void;
}

export interface RemotePythonEngineOptions {
  /** WebSocket endpoint (e.g. 'ws://localhost:8000/ws/cv' or 'wss://host/ws/cv'). */
  wsUrl?: string;
  /** Optional explicit HTTP base URL for /api/health & /api/cv/auto-corners (derived from wsUrl if omitted). */
  baseUrl?: string;
  /** Companion Python server sub-engine. Default: 'classical_opencv'. */
  serverEngine?: RemoteServerEngineId;
  /** Board orientation sent to the server. Default: 'white'. */
  orientation?: BoardOrientation;
  /** Initial calibrated corners [a8, h8, h1, a1]. */
  corners?: BoardCorners | null;
  /** Request base64 JPEG diagnostic overlays in server responses. Default: false. */
  includeDebugOverlay?: boolean;
  /** Ask server to auto-detect corners when none are set. Default: false. */
  autoDetectCorners?: boolean;
  /** Max width/height in pixels before JPEG compression (capped 640-720px). Default: 640. */
  maxFrameDimension?: number;
  /** JPEG encoding quality in (0, 1]. Default: 0.8. */
  jpegQuality?: number;
  /** Per-frame round-trip timeout in ms. Default: 5000. */
  requestTimeoutMs?: number;
  /** Automatically attempt reconnect on closed socket during processFrame. Default: true. */
  autoReconnect?: boolean;
  /** Injectable WebSocket factory (for testing or custom transports). */
  webSocketFactory?: (url: string) => WebSocketLike;
  /** Injectable JPEG frame encoder returning binary JPEG bytes or base64 JPEG string. */
  frameEncoder?: (
    imageData: ImageDataLike,
    maxDimension: number,
    quality: number
  ) => Promise<Uint8Array | string>;
  /** Injectable fetch implementation (for testing). */
  fetchImpl?: typeof fetch;
}

interface RawRemoteObservation {
  type?: string;
  engineId?: string;
  timestamp?: number;
  latencyMs?: number;
  motionScore?: number;
  isHandPresent?: boolean;
  diffScores?: number[] | null;
  probs?: number[][] | null;
  detectedCorners?: number[][] | null;
  confidence?: number;
  debugOverlayJpegB64?: string | null;
  warning?: string | null;
  detail?: string;
  error?: string;
}

const WS_OPEN = 1;

export const DEFAULT_REMOTE_WS_URL = 'ws://localhost:8000/ws/cv';

/** Convert a ws:// or http:// endpoint URL into its clean HTTP base URL (no trailing slash). */
export function deriveHttpBaseUrl(url: string): string {
  const trimmed = url.trim().replace(/\/+$/, '');
  const httpUrl = trimmed
    .replace(/^wss:\/\//i, 'https://')
    .replace(/^ws:\/\//i, 'http://')
    .replace(/\/ws\/cv$/i, '');
  return httpUrl;
}

/** Convert an http:// or ws:// URL into the `/ws/cv` WebSocket URL. */
export function deriveWsUrl(url: string): string {
  const trimmed = url.trim().replace(/\/+$/, '');
  const wsBase = trimmed
    .replace(/^https:\/\//i, 'wss://')
    .replace(/^http:\/\//i, 'ws://');
  return /\/ws\/cv$/i.test(wsBase) ? wsBase : `${wsBase}/ws/cv`;
}

function uint8ToBase64(bytes: Uint8Array): string {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  }
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const sub = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...sub);
  }
  return btoa(binary);
}

function toJpegDataUrl(b64: string | null | undefined): string | undefined {
  if (!b64) return undefined;
  return b64.startsWith('data:') ? b64 : `data:image/jpeg;base64,${b64}`;
}

function parseCorners(raw: unknown): BoardCorners | null {
  if (!Array.isArray(raw) || raw.length !== 4) return null;
  const pts: NormalizedPoint[] = [];
  for (const pt of raw) {
    if (!Array.isArray(pt) || pt.length !== 2) return null;
    const x = Number(pt[0]);
    const y = Number(pt[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    pts.push([x, y]);
  }
  return pts as BoardCorners;
}

/**
 * Parse a companion Python server observation JSON object into the canonical `BoardObservation`.
 */
export function parseRemoteObservation(
  payload: unknown,
  fallbackTimestamp = Date.now(),
  engineId = 'remote-python'
): BoardObservation {
  if (!payload || typeof payload !== 'object') {
    throw new Error('Invalid remote observation payload: expected JSON object');
  }
  const raw = payload as RawRemoteObservation;

  let diffScores: SquareChangeMap | null = null;
  if (Array.isArray(raw.diffScores) && raw.diffScores.length === 64) {
    diffScores = raw.diffScores.map((v) => {
      const n = Number(v);
      return Number.isFinite(n) ? Math.min(1, Math.max(0, n)) : 0;
    });
  }

  let probs: SquareProbabilities | null = null;
  if (Array.isArray(raw.probs) && raw.probs.length === 64) {
    probs = raw.probs.map((sq) =>
      Array.isArray(sq) && sq.length === 13
        ? sq.map((v) => (Number.isFinite(Number(v)) ? Number(v) : 0))
        : new Array<number>(13).fill(1 / 13)
    );
  }

  const detectedCorners = parseCorners(raw.detectedCorners);
  const motionScore = Math.min(1, Math.max(0, Number(raw.motionScore ?? 0) || 0));
  const confidence = Math.min(1, Math.max(0, Number(raw.confidence ?? 0) || 0));

  return {
    timestamp: Number.isFinite(Number(raw.timestamp)) ? Number(raw.timestamp) : fallbackTimestamp,
    isHandPresent: Boolean(raw.isHandPresent),
    motionScore,
    probs,
    diffScores,
    detectedCorners,
    confidence,
    latencyMs: Number.isFinite(Number(raw.latencyMs)) ? Number(raw.latencyMs) : 0,
    engineId: raw.engineId ? `${engineId}:${raw.engineId}` : engineId,
    debugOverlayDataUrl: toJpegDataUrl(raw.debugOverlayJpegB64),
  };
}

/**
 * Default browser JPEG frame encoder capping longest edge to `maxDimension` (640-720px).
 */
export async function encodeImageDataToJpeg(
  imageData: ImageDataLike,
  maxDimension = 640,
  quality = 0.8
): Promise<Uint8Array> {
  const { width, height, data } = imageData;
  const cappedMax = Math.min(720, Math.max(160, maxDimension));
  const scale = Math.min(1, cappedMax / Math.max(width, height));
  const outW = Math.max(1, Math.round(width * scale));
  const outH = Math.max(1, Math.round(height * scale));

  // Prefer OffscreenCanvas when available (works in Workers & modern browsers)
  if (typeof OffscreenCanvas !== 'undefined') {
    const srcCanvas = new OffscreenCanvas(width, height);
    const srcCtx = srcCanvas.getContext('2d');
    if (srcCtx) {
      const clamped =
        data instanceof Uint8ClampedArray ? data : new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength);
      const browserImg =
        typeof ImageData !== 'undefined'
          ? new ImageData(new Uint8ClampedArray(clamped), width, height)
          : (imageData as unknown as ImageData);
      srcCtx.putImageData(browserImg, 0, 0);

      let targetCanvas = srcCanvas;
      if (outW !== width || outH !== height) {
        targetCanvas = new OffscreenCanvas(outW, outH);
        const dstCtx = targetCanvas.getContext('2d');
        dstCtx?.drawImage(srcCanvas, 0, 0, outW, outH);
      }

      const blob = await targetCanvas.convertToBlob({ type: 'image/jpeg', quality });
      return new Uint8Array(await blob.arrayBuffer());
    }
  }

  // Fallback to HTMLCanvasElement in older Safari/WebViews
  if (typeof document !== 'undefined') {
    const srcCanvas = document.createElement('canvas');
    srcCanvas.width = width;
    srcCanvas.height = height;
    const srcCtx = srcCanvas.getContext('2d');
    if (srcCtx) {
      const browserImg = srcCtx.createImageData(width, height);
      browserImg.data.set(data);
      srcCtx.putImageData(browserImg, 0, 0);

      let targetCanvas = srcCanvas;
      if (outW !== width || outH !== height) {
        targetCanvas = document.createElement('canvas');
        targetCanvas.width = outW;
        targetCanvas.height = outH;
        const dstCtx = targetCanvas.getContext('2d');
        dstCtx?.drawImage(srcCanvas, 0, 0, outW, outH);
      }

      const blob = await new Promise<Blob | null>((resolve) =>
        targetCanvas.toBlob((b) => resolve(b), 'image/jpeg', quality)
      );
      if (blob) {
        return new Uint8Array(await blob.arrayBuffer());
      }
    }
  }

  throw new Error(
    'Unable to encode ImageData to JPEG in this environment; provide a custom frameEncoder.'
  );
}

/**
 * Query companion Python FastAPI server health (`GET /api/health`).
 */
export async function checkServerHealth(
  baseUrl: string,
  fetchImpl: typeof fetch = fetch
): Promise<RemoteHealthResponse> {
  const cleanBase = deriveHttpBaseUrl(baseUrl);
  const res = await fetchImpl(`${cleanBase}/api/health`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) {
    throw new Error(`Companion CV server health check failed (${res.status} ${res.statusText})`);
  }
  return (await res.json()) as RemoteHealthResponse;
}

/**
 * Request automatic board corner detection from companion Python server (`POST /api/cv/auto-corners`).
 */
export async function requestAutoCorners(
  baseUrl: string,
  jpegData: Blob | Uint8Array,
  options?: { includeDebugOverlay?: boolean; fetchImpl?: typeof fetch }
): Promise<RemoteAutoCornersResponse> {
  const cleanBase = deriveHttpBaseUrl(baseUrl);
  const fetchImpl = options?.fetchImpl ?? fetch;
  const includeOverlay = options?.includeDebugOverlay ?? false;

  let res: Response;
  if (typeof Blob !== 'undefined' && jpegData instanceof Blob && typeof FormData !== 'undefined') {
    const form = new FormData();
    form.append('file', jpegData, 'frame.jpg');
    form.append('include_debug_overlay', String(includeOverlay));
    res = await fetchImpl(`${cleanBase}/api/cv/auto-corners`, {
      method: 'POST',
      body: form,
    });
  } else {
    const bytes =
      jpegData instanceof Uint8Array
        ? jpegData
        : new Uint8Array(await (jpegData as Blob).arrayBuffer());
    res = await fetchImpl(`${cleanBase}/api/cv/auto-corners`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        jpeg_b64: uint8ToBase64(bytes),
        include_debug_overlay: includeOverlay,
      }),
    });
  }

  if (!res.ok) {
    throw new Error(`Auto-corner detection failed (${res.status} ${res.statusText})`);
  }

  const raw = (await res.json()) as {
    detectedCorners?: number[][] | null;
    confidence?: number;
    latencyMs?: number;
    method?: string;
    debugOverlayJpegB64?: string | null;
  };

  return {
    detectedCorners: parseCorners(raw.detectedCorners),
    confidence: Number(raw.confidence ?? 0) || 0,
    latencyMs: Number(raw.latencyMs ?? 0) || 0,
    method: raw.method ?? 'unknown',
    debugOverlayDataUrl: toJpegDataUrl(raw.debugOverlayJpegB64),
  };
}

interface PendingFrameRequest {
  resolve: (obs: BoardObservation) => void;
  reject: (err: Error) => void;
  timeoutId: ReturnType<typeof setTimeout>;
  timestamp: number;
  startedAt: number;
}

/**
 * Companion Python FastAPI WebSocket CV engine (`ws://localhost:8000/ws/cv`).
 *
 * Encodes camera frames to capped 640-720px JPEGs, streams binary frames over WebSocket,
 * selects server sub-engines (`classical_opencv`, `onnx_square_query`, `yolo_stub`),
 * forwards `corners`/`fen`/`resetReference`, and parses `BoardObservation` + optional
 * `debugOverlayDataUrl`.
 */
export class RemotePythonEngine implements BoardVisionEngine {
  readonly id = 'remote-python';
  readonly name = 'Companion Python Server (WebSocket)';
  readonly description =
    'Streams JPEG frames to the local Python FastAPI CV server (OpenCV, ONNX Square-Query, or YOLO).';
  readonly mode = 'hybrid' as const;

  private wsUrl: string;
  private baseUrl: string;
  private serverEngine: RemoteServerEngineId;
  private orientation: BoardOrientation;
  private corners: BoardCorners | null;
  private includeDebugOverlay: boolean;
  private autoDetectCorners: boolean;
  private readonly maxFrameDimension: number;
  private readonly jpegQuality: number;
  private readonly requestTimeoutMs: number;
  private readonly autoReconnect: boolean;
  private readonly webSocketFactory: (url: string) => WebSocketLike;
  private readonly frameEncoder: (
    imageData: ImageDataLike,
    maxDimension: number,
    quality: number
  ) => Promise<Uint8Array | string>;
  private readonly fetchImpl: typeof fetch;

  private ws: WebSocketLike | null = null;
  private connectionState: RemoteConnectionState = 'disconnected';
  private pendingQueue: PendingFrameRequest[] = [];
  private lastSentFen: string | null = null;
  private configDirty = true;
  private lastWarning: string | null = null;
  private lastServerAck: Record<string, unknown> | null = null;
  private lastPongAtMs: number | null = null;
  private pendingReferencePromise: Promise<void> | null = null;

  constructor(options?: RemotePythonEngineOptions) {
    this.wsUrl = deriveWsUrl(options?.wsUrl ?? DEFAULT_REMOTE_WS_URL);
    this.baseUrl = options?.baseUrl
      ? deriveHttpBaseUrl(options.baseUrl)
      : deriveHttpBaseUrl(this.wsUrl);
    this.serverEngine = options?.serverEngine ?? 'classical_opencv';
    this.orientation = options?.orientation ?? 'white';
    this.corners = options?.corners ?? null;
    this.includeDebugOverlay = options?.includeDebugOverlay ?? false;
    this.autoDetectCorners = options?.autoDetectCorners ?? false;
    this.maxFrameDimension = Math.min(720, Math.max(160, options?.maxFrameDimension ?? 640));
    this.jpegQuality = Math.min(1, Math.max(0.3, options?.jpegQuality ?? 0.8));
    this.requestTimeoutMs = options?.requestTimeoutMs ?? 5000;
    this.autoReconnect = options?.autoReconnect ?? true;
    this.webSocketFactory =
      options?.webSocketFactory ?? ((url) => new WebSocket(url) as unknown as WebSocketLike);
    this.frameEncoder = options?.frameEncoder ?? encodeImageDataToJpeg;
    this.fetchImpl = options?.fetchImpl ?? fetch;
  }

  getWsUrl(): string {
    return this.wsUrl;
  }

  getBaseUrl(): string {
    return this.baseUrl;
  }

  getServerEngine(): RemoteServerEngineId {
    return this.serverEngine;
  }

  getConnectionState(): RemoteConnectionState {
    return this.connectionState;
  }

  getLastWarning(): string | null {
    return this.lastWarning;
  }

  getLastServerAck(): Record<string, unknown> | null {
    return this.lastServerAck;
  }

  getLastPongAtMs(): number | null {
    return this.lastPongAtMs;
  }

  isReady(): boolean {
    return this.connectionState === 'connected' && this.ws !== null && this.ws.readyState === WS_OPEN;
  }

  setServerEngine(engine: RemoteServerEngineId): void {
    this.serverEngine = engine;
    this.configDirty = true;
    if (this.isReady()) {
      this.sendConfig(false);
    }
  }

  setOrientation(orientation: BoardOrientation): void {
    this.orientation = orientation;
    this.configDirty = true;
    if (this.isReady()) {
      this.sendConfig(false);
    }
  }

  setIncludeDebugOverlay(enabled: boolean): void {
    this.includeDebugOverlay = enabled;
    this.configDirty = true;
    if (this.isReady()) {
      this.sendConfig(false);
    }
  }

  setAutoDetectCorners(enabled: boolean): void {
    this.autoDetectCorners = enabled;
    this.configDirty = true;
    if (this.isReady()) {
      this.sendConfig(false);
    }
  }

  setCorners(corners: BoardCorners): void {
    this.corners = corners;
    this.configDirty = true;
    if (this.isReady()) {
      this.sendConfig(false);
    }
  }

  /** Ask the companion server to clear its reference frame so the next still frame becomes baseline. */
  resetReference(): void {
    if (this.isReady() && this.ws) {
      this.ws.send(JSON.stringify({ type: 'reset_reference' }));
    } else {
      this.configDirty = true;
    }
  }

  setReferenceFrame(imageData: ImageData, fen?: string): void {
    if (fen) this.lastSentFen = fen;
    if (!this.isReady() || !this.ws) {
      this.configDirty = true;
      return;
    }
    const prev = this.pendingReferencePromise ?? Promise.resolve();
    const task = prev
      .catch(() => {})
      .then(async () => {
        if (!this.ws || this.ws.readyState !== WS_OPEN) return;
        if (this.configDirty) {
          this.sendConfig(false, fen);
        }
        const encoded = await this.frameEncoder(
          imageData,
          this.maxFrameDimension,
          this.jpegQuality
        );
        if (!this.ws || this.ws.readyState !== WS_OPEN) return;
        const jpegB64 = typeof encoded === 'string' ? encoded : uint8ToBase64(encoded);
        this.ws.send(JSON.stringify({ type: 'set_reference', jpeg_b64: jpegB64 }));
      })
      .catch(() => {
        this.resetReference();
      })
      .finally(() => {
        if (this.pendingReferencePromise === task) {
          this.pendingReferencePromise = null;
        }
      });
    this.pendingReferencePromise = task;
  }

  ping(): void {
    if (this.isReady() && this.ws) {
      this.ws.send(JSON.stringify({ type: 'ping' }));
    }
  }

  async checkHealth(): Promise<RemoteHealthResponse> {
    return checkServerHealth(this.baseUrl, this.fetchImpl);
  }

  async requestAutoCornersFromFrame(
    imageData: ImageDataLike,
    includeDebugOverlay = false
  ): Promise<RemoteAutoCornersResponse> {
    const encoded = await this.frameEncoder(imageData, this.maxFrameDimension, this.jpegQuality);
    const bytes =
      typeof encoded === 'string'
        ? Uint8Array.from(atob(encoded), (ch) => ch.charCodeAt(0))
        : encoded;
    return requestAutoCorners(this.baseUrl, bytes, {
      includeDebugOverlay,
      fetchImpl: this.fetchImpl,
    });
  }

  async init(): Promise<void> {
    if (this.isReady()) return;
    await this.connectSocket();
  }

  dispose(): void {
    this.pendingReferencePromise = null;
    this.rejectAllPending(new Error('RemotePythonEngine disposed'));
    if (this.ws) {
      this.ws.onopen = null;
      this.ws.onclose = null;
      this.ws.onerror = null;
      this.ws.onmessage = null;
      try {
        this.ws.close(1000, 'Engine disposed');
      } catch {
        // Ignore close errors
      }
      this.ws = null;
    }
    this.connectionState = 'disconnected';
  }

  private connectSocket(): Promise<void> {
    if (this.ws && this.ws.readyState === WS_OPEN) {
      return Promise.resolve();
    }

    this.connectionState = 'connecting';
    return new Promise<void>((resolve, reject) => {
      let settled = false;
      const ws = this.webSocketFactory(this.wsUrl);
      ws.binaryType = 'arraybuffer';
      this.ws = ws;

      const connectTimeout = setTimeout(() => {
        if (!settled) {
          settled = true;
          this.connectionState = 'error';
          reject(new Error(`Timed out connecting to companion CV server at ${this.wsUrl}`));
        }
      }, this.requestTimeoutMs);

      ws.onopen = () => {
        clearTimeout(connectTimeout);
        this.connectionState = 'connected';
        this.configDirty = true;
        this.sendConfig(false);
        if (!settled) {
          settled = true;
          resolve();
        }
      };

      ws.onerror = () => {
        clearTimeout(connectTimeout);
        this.connectionState = 'error';
        if (!settled) {
          settled = true;
          reject(new Error(`WebSocket error connecting to ${this.wsUrl}`));
        }
      };

      ws.onclose = () => {
        clearTimeout(connectTimeout);
        if (this.ws === ws) {
          this.ws = null;
        }
        this.connectionState = 'disconnected';
        this.rejectAllPending(new Error('WebSocket connection closed'));
        if (!settled) {
          settled = true;
          reject(new Error(`WebSocket closed before opening (${this.wsUrl})`));
        }
      };

      ws.onmessage = (ev) => {
        this.handleMessage(ev.data);
      };
    });
  }

  private sendConfig(resetReference: boolean, fen?: string): void {
    if (!this.ws || this.ws.readyState !== WS_OPEN) return;
    const payload: Record<string, unknown> = {
      type: 'config',
      engine: this.serverEngine,
      orientation: this.orientation,
      includeDebugOverlay: this.includeDebugOverlay,
      autoDetectCorners: this.autoDetectCorners,
      resetReference,
    };
    if (this.corners) {
      payload.corners = this.corners;
    }
    if (fen ?? this.lastSentFen) {
      payload.fen = fen ?? this.lastSentFen;
      this.lastSentFen = (fen ?? this.lastSentFen) as string;
    }
    this.ws.send(JSON.stringify(payload));
    this.configDirty = false;
  }

  private handleMessage(rawData: unknown): void {
    if (typeof rawData !== 'string') return;
    let parsed: RawRemoteObservation;
    try {
      parsed = JSON.parse(rawData) as RawRemoteObservation;
    } catch {
      return;
    }

    // Handle control / acknowledgement messages without consuming a pending frame slot
    if (parsed.type === 'config_ack') {
      this.lastServerAck = parsed as unknown as Record<string, unknown>;
      return;
    }
    if (parsed.type === 'reference_ack') {
      return;
    }
    if (parsed.type === 'pong') {
      this.lastPongAtMs = Number(parsed.timestamp ?? Date.now());
      return;
    }
    if (parsed.type === 'error' || parsed.error) {
      const msg = parsed.error ?? parsed.detail ?? 'Companion CV server error';
      this.lastWarning = msg;
      const req = this.pendingQueue.shift();
      if (req) {
        clearTimeout(req.timeoutId);
        req.reject(new Error(msg));
      }
      return;
    }

    if (parsed.warning) {
      this.lastWarning = parsed.warning;
    }

    const req = this.pendingQueue.shift();
    if (!req) return;
    clearTimeout(req.timeoutId);

    try {
      const obs = parseRemoteObservation(parsed, req.timestamp, this.id);
      if (obs.latencyMs <= 0) {
        obs.latencyMs = performance.now() - req.startedAt;
      }
      if (obs.detectedCorners) {
        this.corners = obs.detectedCorners;
      }
      req.resolve(obs);
    } catch (err) {
      req.reject(err instanceof Error ? err : new Error(String(err)));
    }
  }

  private rejectAllPending(err: Error): void {
    while (this.pendingQueue.length > 0) {
      const req = this.pendingQueue.shift()!;
      clearTimeout(req.timeoutId);
      req.reject(err);
    }
  }

  async processFrame(imageData: ImageData, ctx: VisionFrameContext): Promise<BoardObservation> {
    return this.processFrameLike(imageData, ctx);
  }

  /** Accepts either browser ImageData or plain ImageDataLike. */
  async processFrameLike(
    imageData: ImageDataLike,
    ctx: VisionFrameContext
  ): Promise<BoardObservation> {
    const startedAt = performance.now();

    if (!this.isReady()) {
      if (!this.autoReconnect) {
        throw new Error('RemotePythonEngine is not connected');
      }
      await this.connectSocket();
    }

    if (this.pendingReferencePromise) {
      await this.pendingReferencePromise;
    }

    if (ctx.corners && ctx.corners !== this.corners) {
      this.corners = ctx.corners;
      this.configDirty = true;
    }
    if (ctx.fen && ctx.fen !== this.lastSentFen) {
      this.lastSentFen = ctx.fen;
      this.configDirty = true;
    }
    if (ctx.captureReference || this.configDirty) {
      this.sendConfig(Boolean(ctx.captureReference), ctx.fen);
    }

    const encoded = await this.frameEncoder(imageData, this.maxFrameDimension, this.jpegQuality);

    if (!this.ws || this.ws.readyState !== WS_OPEN) {
      throw new Error('WebSocket disconnected while encoding frame');
    }

    return new Promise<BoardObservation>((resolve, reject) => {
      const timeoutId = setTimeout(() => {
        const idx = this.pendingQueue.findIndex((item) => item.timeoutId === timeoutId);
        if (idx >= 0) this.pendingQueue.splice(idx, 1);
        reject(new Error(`Companion CV server frame timed out after ${this.requestTimeoutMs}ms`));
      }, this.requestTimeoutMs);

      this.pendingQueue.push({
        resolve,
        reject,
        timeoutId,
        timestamp: ctx.timestamp,
        startedAt,
      });

      if (typeof encoded === 'string') {
        this.ws!.send(
          JSON.stringify({
            type: 'frame',
            jpeg_b64: encoded,
            timestamp: ctx.timestamp,
            includeDebugOverlay: this.includeDebugOverlay,
          })
        );
      } else {
        // Stream compact binary JPEG frame over WebSocket per #14
        this.ws!.send(encoded);
      }
    });
  }
}
