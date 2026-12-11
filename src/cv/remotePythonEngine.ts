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
  /** WebSocket endpoint (e.g. 'ws://localhost:8765/ws/cv' or 'wss://host/ws/cv'). */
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
  /** Initial exponential reconnect backoff delay in ms (doubles up to 10s). Default: 500. */
  reconnectBaseDelayMs?: number;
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
  requestId?: number;
  scope?: string;
  forType?: string;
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

export const DEFAULT_REMOTE_WS_URL = 'ws://localhost:8765/ws/cv';

/** Reusable source/target canvas pool for zero-allocation JPEG encoding across frames. */
export interface JpegEncoderCanvasCache {
  offscreenSrc?: OffscreenCanvas | null;
  offscreenDst?: OffscreenCanvas | null;
  htmlSrc?: HTMLCanvasElement | null;
  htmlDst?: HTMLCanvasElement | null;
}

export function disposeJpegCanvasCache(cache: JpegEncoderCanvasCache): void {
  if (cache.offscreenSrc) {
    cache.offscreenSrc.width = 0;
    cache.offscreenSrc.height = 0;
    cache.offscreenSrc = null;
  }
  if (cache.offscreenDst) {
    cache.offscreenDst.width = 0;
    cache.offscreenDst.height = 0;
    cache.offscreenDst = null;
  }
  if (cache.htmlSrc) {
    cache.htmlSrc.width = 0;
    cache.htmlSrc.height = 0;
    cache.htmlSrc = null;
  }
  if (cache.htmlDst) {
    cache.htmlDst.width = 0;
    cache.htmlDst.height = 0;
    cache.htmlDst = null;
  }
}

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

function toBrowserImageData(imageData: ImageDataLike): ImageData {
  if (typeof ImageData !== 'undefined' && imageData instanceof ImageData) {
    return imageData;
  }
  const { width, height, data } = imageData;
  if (typeof ImageData !== 'undefined') {
    if (data instanceof Uint8ClampedArray && data.buffer instanceof ArrayBuffer) {
      return new ImageData(data as Uint8ClampedArray<ArrayBuffer>, width, height);
    }
    const clamped = new Uint8ClampedArray(data.byteLength);
    clamped.set(data);
    return new ImageData(clamped, width, height);
  }
  return imageData as unknown as ImageData;
}

const sharedEncoderCanvasCache: JpegEncoderCanvasCache = {};

/**
 * Default browser JPEG frame encoder capping longest edge to `maxDimension` (640-720px).
 * Reuses persistent source/target canvases across frames and avoids redundant pixel copies
 * when `imageData.data` is already a `Uint8ClampedArray`.
 */
export async function encodeImageDataToJpeg(
  imageData: ImageDataLike,
  maxDimension = 640,
  quality = 0.8,
  canvasCache: JpegEncoderCanvasCache = sharedEncoderCanvasCache
): Promise<Uint8Array> {
  const { width, height } = imageData;
  const cappedMax = Math.min(720, Math.max(160, maxDimension));
  const scale = Math.min(1, cappedMax / Math.max(width, height));
  const outW = Math.max(1, Math.round(width * scale));
  const outH = Math.max(1, Math.round(height * scale));

  // Prefer OffscreenCanvas when available (works in Workers & modern browsers)
  if (typeof OffscreenCanvas !== 'undefined') {
    let srcCanvas = canvasCache.offscreenSrc;
    if (!srcCanvas) {
      srcCanvas = new OffscreenCanvas(width, height);
      canvasCache.offscreenSrc = srcCanvas;
    } else if (srcCanvas.width !== width || srcCanvas.height !== height) {
      srcCanvas.width = width;
      srcCanvas.height = height;
    }
    const srcCtx = srcCanvas.getContext('2d');
    if (srcCtx) {
      srcCtx.putImageData(toBrowserImageData(imageData), 0, 0);

      let targetCanvas = srcCanvas;
      if (outW !== width || outH !== height) {
        let dstCanvas = canvasCache.offscreenDst;
        if (!dstCanvas) {
          dstCanvas = new OffscreenCanvas(outW, outH);
          canvasCache.offscreenDst = dstCanvas;
        } else if (dstCanvas.width !== outW || dstCanvas.height !== outH) {
          dstCanvas.width = outW;
          dstCanvas.height = outH;
        }
        const dstCtx = dstCanvas.getContext('2d');
        dstCtx?.drawImage(srcCanvas, 0, 0, outW, outH);
        targetCanvas = dstCanvas;
      }

      const blob = await targetCanvas.convertToBlob({ type: 'image/jpeg', quality });
      return new Uint8Array(await blob.arrayBuffer());
    }
  }

  // Fallback to HTMLCanvasElement in older Safari/WebViews
  if (typeof document !== 'undefined') {
    let srcCanvas = canvasCache.htmlSrc;
    if (!srcCanvas) {
      srcCanvas = document.createElement('canvas');
      canvasCache.htmlSrc = srcCanvas;
    }
    if (srcCanvas.width !== width || srcCanvas.height !== height) {
      srcCanvas.width = width;
      srcCanvas.height = height;
    }
    const srcCtx = srcCanvas.getContext('2d');
    if (srcCtx) {
      if (typeof ImageData !== 'undefined') {
        srcCtx.putImageData(toBrowserImageData(imageData), 0, 0);
      } else {
        const browserImg = srcCtx.createImageData(width, height);
        browserImg.data.set(imageData.data);
        srcCtx.putImageData(browserImg, 0, 0);
      }

      let targetCanvas = srcCanvas;
      if (outW !== width || outH !== height) {
        let dstCanvas = canvasCache.htmlDst;
        if (!dstCanvas) {
          dstCanvas = document.createElement('canvas');
          canvasCache.htmlDst = dstCanvas;
        }
        if (dstCanvas.width !== outW || dstCanvas.height !== outH) {
          dstCanvas.width = outW;
          dstCanvas.height = outH;
        }
        const dstCtx = dstCanvas.getContext('2d');
        dstCtx?.drawImage(srcCanvas, 0, 0, outW, outH);
        targetCanvas = dstCanvas;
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
  requestId: number;
  resolve: (obs: BoardObservation) => void;
  reject: (err: Error) => void;
  timeoutId: ReturnType<typeof setTimeout>;
  timestamp: number;
  startedAt: number;
}

const MAX_RECONNECT_BACKOFF_MS = 10_000;

/**
 * Companion Python FastAPI WebSocket CV engine (`ws://localhost:8765/ws/cv`).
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
  private readonly reconnectBaseDelayMs: number;
  private readonly webSocketFactory: (url: string) => WebSocketLike;
  private readonly canvasCache: JpegEncoderCanvasCache = {};
  private readonly frameEncoder: (
    imageData: ImageDataLike,
    maxDimension: number,
    quality: number
  ) => Promise<Uint8Array | string>;
  private readonly fetchImpl: typeof fetch;

  private ws: WebSocketLike | null = null;
  private connectPromise: Promise<void> | null = null;
  private connectionState: RemoteConnectionState = 'disconnected';
  private pendingQueue: PendingFrameRequest[] = [];
  private nextRequestId = 1;
  private lastSentFen: string | null = null;
  private configDirty = true;
  private pendingResetReference = false;
  private reconnectAttempts = 0;
  private nextReconnectAllowedAtMs = 0;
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
    this.reconnectBaseDelayMs = Math.max(0, options?.reconnectBaseDelayMs ?? 500);
    this.webSocketFactory =
      options?.webSocketFactory ?? ((url) => new WebSocket(url) as unknown as WebSocketLike);
    this.frameEncoder =
      options?.frameEncoder ??
      ((img, maxDim, quality) => encodeImageDataToJpeg(img, maxDim, quality, this.canvasCache));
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
      try {
        this.ws.send(JSON.stringify({ type: 'reset_reference' }));
        this.pendingResetReference = false;
      } catch {
        this.pendingResetReference = true;
        this.configDirty = true;
      }
    } else {
      this.pendingResetReference = true;
      this.configDirty = true;
    }
  }

  setReferenceFrame(imageData: ImageData, fen?: string): void {
    if (fen) this.lastSentFen = fen;
    if (!this.isReady() || !this.ws) {
      this.pendingResetReference = true;
      this.configDirty = true;
      return;
    }
    const prev = this.pendingReferencePromise ?? Promise.resolve();
    const task = prev
      .catch(() => {})
      .then(async () => {
        if (!this.ws || this.ws.readyState !== WS_OPEN) {
          this.pendingResetReference = true;
          this.configDirty = true;
          return;
        }
        if (this.configDirty) {
          this.sendConfig(false, fen);
        }
        const encoded = await this.frameEncoder(
          imageData,
          this.maxFrameDimension,
          this.jpegQuality
        );
        if (!this.ws || this.ws.readyState !== WS_OPEN) {
          this.pendingResetReference = true;
          this.configDirty = true;
          return;
        }
        const jpegB64 = typeof encoded === 'string' ? encoded : uint8ToBase64(encoded);
        this.ws.send(JSON.stringify({ type: 'set_reference', jpeg_b64: jpegB64 }));
        this.pendingResetReference = false;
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
      try {
        this.ws.send(JSON.stringify({ type: 'ping' }));
      } catch {
        // Ignore ping errors on closing socket
      }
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
    // Explicit init bypasses reconnect backoff
    this.reconnectAttempts = 0;
    this.nextReconnectAllowedAtMs = 0;
    await this.connectSocket();
  }

  dispose(): void {
    this.pendingReferencePromise = null;
    this.connectPromise = null;
    this.pendingResetReference = false;
    this.reconnectAttempts = 0;
    this.nextReconnectAllowedAtMs = 0;
    this.rejectAllPending(new Error('RemotePythonEngine disposed'));
    if (this.ws) {
      this.detachAndCloseSocket(this.ws, 1000, 'Engine disposed');
      this.ws = null;
    }
    disposeJpegCanvasCache(this.canvasCache);
    this.connectionState = 'disconnected';
  }

  private detachAndCloseSocket(ws: WebSocketLike, code?: number, reason?: string): void {
    ws.onopen = null;
    ws.onclose = null;
    ws.onerror = null;
    ws.onmessage = null;
    try {
      ws.close(code, reason);
    } catch {
      // Ignore close errors
    }
  }

  private scheduleReconnectBackoff(): void {
    if (this.reconnectBaseDelayMs <= 0) return;
    const delay = Math.min(
      MAX_RECONNECT_BACKOFF_MS,
      this.reconnectBaseDelayMs * Math.pow(2, Math.min(this.reconnectAttempts, 5))
    );
    this.reconnectAttempts++;
    this.nextReconnectAllowedAtMs = Date.now() + delay;
  }

  private resetSocketAfterDesync(reason: string): void {
    const ws = this.ws;
    this.ws = null;
    this.connectPromise = null;
    this.connectionState = 'disconnected';
    if (ws) {
      this.detachAndCloseSocket(ws, 1000, reason);
    }
    this.rejectAllPending(new Error(reason));
  }

  private connectSocket(): Promise<void> {
    if (this.ws && this.ws.readyState === WS_OPEN) {
      return Promise.resolve();
    }
    if (this.connectPromise) {
      return this.connectPromise;
    }

    const now = Date.now();
    if (this.reconnectAttempts > 0 && now < this.nextReconnectAllowedAtMs) {
      const remainingMs = this.nextReconnectAllowedAtMs - now;
      return Promise.reject(
        new Error(`Companion CV server reconnect backoff active (${remainingMs}ms remaining)`)
      );
    }

    this.connectionState = 'connecting';
    const promise = new Promise<void>((resolve, reject) => {
      let settled = false;
      const ws = this.webSocketFactory(this.wsUrl);
      ws.binaryType = 'arraybuffer';
      this.ws = ws;

      const connectTimeout = setTimeout(() => {
        if (!settled) {
          settled = true;
          if (this.connectPromise === promise) {
            this.connectPromise = null;
          }
          if (this.ws === ws) {
            this.ws = null;
          }
          this.connectionState = 'error';
          this.scheduleReconnectBackoff();
          this.detachAndCloseSocket(ws, 1000, 'Connect timeout');
          reject(new Error(`Timed out connecting to companion CV server at ${this.wsUrl}`));
        }
      }, this.requestTimeoutMs);

      ws.onopen = () => {
        if (this.ws !== ws) return;
        clearTimeout(connectTimeout);
        if (this.connectPromise === promise) {
          this.connectPromise = null;
        }
        this.connectionState = 'connected';
        this.reconnectAttempts = 0;
        this.nextReconnectAllowedAtMs = 0;
        this.configDirty = true;
        const shouldResetRef = this.pendingResetReference;
        this.pendingResetReference = false;
        this.sendConfig(shouldResetRef);
        if (!settled) {
          settled = true;
          resolve();
        }
      };

      ws.onerror = () => {
        if (this.ws !== ws) return;
        clearTimeout(connectTimeout);
        this.connectionState = 'error';
        if (!settled) {
          settled = true;
          if (this.connectPromise === promise) {
            this.connectPromise = null;
          }
          this.ws = null;
          this.scheduleReconnectBackoff();
          this.detachAndCloseSocket(ws);
          reject(new Error(`WebSocket error connecting to ${this.wsUrl}`));
        }
      };

      ws.onclose = () => {
        if (this.ws !== ws) return;
        clearTimeout(connectTimeout);
        this.ws = null;
        if (this.connectPromise === promise) {
          this.connectPromise = null;
        }
        this.connectionState = 'disconnected';
        this.rejectAllPending(new Error('WebSocket connection closed'));
        this.scheduleReconnectBackoff();
        if (!settled) {
          settled = true;
          reject(new Error(`WebSocket closed before opening (${this.wsUrl})`));
        }
      };

      ws.onmessage = (ev) => {
        if (this.ws !== ws) return;
        this.handleMessage(ev.data);
      };
    });

    this.connectPromise = promise;
    return promise;
  }

  private sendConfig(resetReference: boolean, fen?: string): void {
    if (!this.ws || this.ws.readyState !== WS_OPEN) return;
    const effectiveReset = resetReference || this.pendingResetReference;
    const payload: Record<string, unknown> = {
      type: 'config',
      engine: this.serverEngine,
      orientation: this.orientation,
      includeDebugOverlay: this.includeDebugOverlay,
      autoDetectCorners: this.autoDetectCorners,
      resetReference: effectiveReset,
    };
    if (this.corners) {
      payload.corners = this.corners;
    }
    if (fen ?? this.lastSentFen) {
      payload.fen = fen ?? this.lastSentFen;
      this.lastSentFen = (fen ?? this.lastSentFen) as string;
    }
    try {
      this.ws.send(JSON.stringify(payload));
      this.configDirty = false;
      if (effectiveReset) {
        this.pendingResetReference = false;
      }
    } catch {
      this.configDirty = true;
      if (effectiveReset) {
        this.pendingResetReference = true;
      }
    }
  }

  private takePendingRequest(requestId?: number): PendingFrameRequest | undefined {
    if (typeof requestId === 'number' && Number.isFinite(requestId)) {
      const idx = this.pendingQueue.findIndex((item) => item.requestId === requestId);
      if (idx >= 0) {
        return this.pendingQueue.splice(idx, 1)[0];
      }
      return undefined;
    }
    return this.pendingQueue.shift();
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

      // Do not consume/reject an unrelated pending frame request for control-message errors
      const scope = (parsed.scope ?? parsed.forType ?? '').toLowerCase();
      const isControlError =
        scope === 'config' ||
        scope === 'set_reference' ||
        scope === 'reset_reference' ||
        scope === 'ping' ||
        (parsed.requestId === undefined &&
          /\b(config|set_reference|reset_reference|ping)\b/i.test(msg));
      if (isControlError) {
        return;
      }

      const req = this.takePendingRequest(parsed.requestId);
      if (req) {
        clearTimeout(req.timeoutId);
        req.reject(new Error(msg));
      }
      return;
    }

    if (parsed.warning) {
      this.lastWarning = parsed.warning;
    }

    const req = this.takePendingRequest(parsed.requestId);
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
    if (ctx.captureReference || this.configDirty || this.pendingResetReference) {
      this.sendConfig(Boolean(ctx.captureReference), ctx.fen);
    }

    const encoded = await this.frameEncoder(imageData, this.maxFrameDimension, this.jpegQuality);

    if (!this.ws || this.ws.readyState !== WS_OPEN) {
      throw new Error('WebSocket disconnected while encoding frame');
    }

    const activeWs = this.ws;
    const requestId = this.nextRequestId++;

    return new Promise<BoardObservation>((resolve, reject) => {
      const entry: PendingFrameRequest = {
        requestId,
        resolve,
        reject,
        timeoutId: setTimeout(() => {
          const idx = this.pendingQueue.indexOf(entry);
          if (idx >= 0) this.pendingQueue.splice(idx, 1);
          const timeoutErr = new Error(
            `Companion CV server frame timed out after ${this.requestTimeoutMs}ms`
          );
          reject(timeoutErr);
          // Close the desynced socket so a late orphan server response can never shift FIFO responses
          if (this.ws === activeWs) {
            this.resetSocketAfterDesync('WebSocket reset after frame timeout');
          }
        }, this.requestTimeoutMs),
        timestamp: ctx.timestamp,
        startedAt,
      };

      this.pendingQueue.push(entry);

      try {
        if (typeof encoded === 'string') {
          activeWs.send(
            JSON.stringify({
              type: 'frame',
              requestId,
              jpeg_b64: encoded,
              timestamp: ctx.timestamp,
              includeDebugOverlay: this.includeDebugOverlay,
            })
          );
        } else {
          // Stream compact binary JPEG frame over WebSocket per #14
          activeWs.send(encoded);
        }
      } catch (err) {
        const idx = this.pendingQueue.indexOf(entry);
        if (idx >= 0) this.pendingQueue.splice(idx, 1);
        clearTimeout(entry.timeoutId);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }
}
