/**
 * Maia-3 ONNX Runtime Web Worker (Module Worker).
 *
 * Implements all verified Maia-3 Family A browser runtime rules:
 * - Family A FP16 models (`maia3-5m.fp16.onnx` 10.8 MB default, `maia3-23m.fp16.onnx` 45.8 MB optional)
 * - MANDATORY `graphOptimizationLevel: 'basic'` (prevents FP16 SimplifiedLayerNormFusion accuracy bug)
 * - Execution providers `['webgpu', 'wasm']` with graceful fallback to `['wasm']`
 * - Respects `crossOriginIsolated` for `ort.env.wasm.numThreads`
 * - iOS Safari `WebAssembly.Memory` wrapper clamping `descriptor.maximum` to 4096 pages when `shared: true`
 * - Cache Storage primary cache with IndexedDB raw `ArrayBuffer` fallback (avoids Safari Blob refusal)
 * - Streaming download progress updates (0..100%)
 */

import * as ort from 'onnxruntime-web';
import {
  MAIA3_MODELS,
  clampModelElo,
  decodeMaia3Output,
  prepareMaia3Position,
  type Maia3ExecutionProvider,
  type Maia3LoadProgress,
  type Maia3ModelTier,
  type Maia3WorkerRequest,
  type Maia3WorkerResponse,
} from './maia3Codec.ts';

/* ============================================================================
 * Worker Scope & Constants
 * ========================================================================== */

interface MinimalWorkerScope {
  postMessage(message: Maia3WorkerResponse): void;
  addEventListener(
    type: 'message',
    listener: (event: MessageEvent<Maia3WorkerRequest>) => void
  ): void;
}

const CACHE_STORAGE_NAME = 'maia3-onnx-models-v1';
const IDB_NAME = 'maia3-onnx-cache-v1';
const IDB_STORE_NAME = 'models';
const IOS_MAX_SHARED_WASM_PAGES = 4096; // 256 MiB ceiling to avoid iOS Safari OOM on reload

/* ============================================================================
 * iOS Safari Shared WebAssembly.Memory Clamp
 * ========================================================================== */

/**
 * Wraps `WebAssembly.Memory` to clamp `descriptor.maximum` to 4096 pages (256 MiB)
 * whenever `descriptor.shared` is true. Prevents iOS Safari `RangeError: Out of memory`
 * during WASM pthread allocation / page reloads.
 */
export function installIosSafariWasmMemoryFix(): void {
  try {
    const wasm = globalThis.WebAssembly;
    if (!wasm || typeof wasm.Memory !== 'function') return;

    const OriginalMemory = wasm.Memory as typeof WebAssembly.Memory & {
      __maia3Clamped?: boolean;
    };
    if (OriginalMemory.__maia3Clamped) return;

    const PatchedMemory = new Proxy(OriginalMemory, {
      construct(target, argArray, newTarget) {
        const descriptor = argArray[0] as WebAssembly.MemoryDescriptor | undefined;
        if (
          descriptor &&
          descriptor.shared &&
          typeof descriptor.maximum === 'number' &&
          descriptor.maximum > IOS_MAX_SHARED_WASM_PAGES
        ) {
          const clampedDescriptor: WebAssembly.MemoryDescriptor = {
            ...descriptor,
            maximum: IOS_MAX_SHARED_WASM_PAGES,
          };
          const nextArgs = [clampedDescriptor, ...argArray.slice(1)];
          return Reflect.construct(target, nextArgs, newTarget);
        }
        return Reflect.construct(target, argArray, newTarget);
      },
    }) as typeof WebAssembly.Memory & { __maia3Clamped?: boolean };

    PatchedMemory.__maia3Clamped = true;
    wasm.Memory = PatchedMemory;
  } catch {
    // Non-writable WebAssembly.Memory in restricted runtimes: ignore safely.
  }
}

installIosSafariWasmMemoryFix();

/* ============================================================================
 * Cache Storage + IndexedDB (ArrayBuffer) Persistence
 * ========================================================================== */

async function readFromCacheStorage(url: string): Promise<ArrayBuffer | null> {
  try {
    if (typeof caches === 'undefined') return null;
    const cache = await caches.open(CACHE_STORAGE_NAME);
    const matched = await cache.match(url);
    if (!matched) return null;
    const buf = await matched.arrayBuffer();
    return buf.byteLength > 0 ? buf : null;
  } catch {
    return null;
  }
}

async function writeToCacheStorage(url: string, data: Uint8Array): Promise<boolean> {
  try {
    if (typeof caches === 'undefined' || typeof Response === 'undefined') return false;
    const cache = await caches.open(CACHE_STORAGE_NAME);
    // Copy into a standalone ArrayBuffer so Response gets a non-shared buffer
    const copy = new Uint8Array(data.byteLength);
    copy.set(data);
    const response = new Response(copy.buffer, {
      status: 200,
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(copy.byteLength),
      },
    });
    await cache.put(url, response);
    return true;
  } catch {
    return false;
  }
}

function openModelIdb(): Promise<IDBDatabase | null> {
  return new Promise((resolve) => {
    try {
      if (typeof indexedDB === 'undefined') {
        resolve(null);
        return;
      }
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE_NAME)) {
          db.createObjectStore(IDB_STORE_NAME);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function readFromIndexedDb(url: string): Promise<ArrayBuffer | null> {
  const db = await openModelIdb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE_NAME, 'readonly');
      const store = tx.objectStore(IDB_STORE_NAME);
      const req = store.get(url);
      req.onsuccess = () => {
        const val = req.result;
        db.close();
        if (val instanceof ArrayBuffer && val.byteLength > 0) {
          resolve(val);
        } else if (val instanceof Uint8Array && val.byteLength > 0) {
          const copy = new Uint8Array(val.byteLength);
          copy.set(val);
          resolve(copy.buffer);
        } else {
          resolve(null);
        }
      };
      req.onerror = () => {
        db.close();
        resolve(null);
      };
    } catch {
      db.close();
      resolve(null);
    }
  });
}

/**
 * Stores raw ArrayBuffer (never Blob) in IndexedDB so Safari / Private Mode
 * does not reject the write.
 */
async function writeToIndexedDb(url: string, data: Uint8Array): Promise<boolean> {
  const db = await openModelIdb();
  if (!db) return false;
  return new Promise((resolve) => {
    try {
      const copy = new ArrayBuffer(data.byteLength);
      new Uint8Array(copy).set(data);
      const tx = db.transaction(IDB_STORE_NAME, 'readwrite');
      const store = tx.objectStore(IDB_STORE_NAME);
      const req = store.put(copy, url);
      req.onsuccess = () => {
        db.close();
        resolve(true);
      };
      req.onerror = () => {
        db.close();
        resolve(false);
      };
    } catch {
      db.close();
      resolve(false);
    }
  });
}

async function readCachedModel(url: string): Promise<ArrayBuffer | null> {
  const fromCache = await readFromCacheStorage(url);
  if (fromCache) return fromCache;
  return readFromIndexedDb(url);
}

async function persistCachedModel(url: string, bytes: Uint8Array): Promise<void> {
  const storedInCache = await writeToCacheStorage(url, bytes);
  if (!storedInCache) {
    await writeToIndexedDb(url, bytes);
  }
}

/* ============================================================================
 * Model Download with Incremental Progress
 * ========================================================================== */

async function fetchModelBytesWithProgress(
  urls: readonly string[],
  approxBytes: number,
  modelTier: Maia3ModelTier,
  emitProgress: (progress: Maia3LoadProgress) => void
): Promise<{ bytes: Uint8Array; fromCache: boolean; resolvedUrl: string }> {
  // 1. Check local cache for any candidate URL first
  for (const url of urls) {
    const cached = await readCachedModel(url);
    if (cached && cached.byteLength > 0) {
      const bytes = new Uint8Array(cached);
      emitProgress({
        status: 'downloading',
        percent: 100,
        loadedBytes: bytes.byteLength,
        totalBytes: bytes.byteLength,
        fromCache: true,
        modelTier,
        provider: null,
      });
      return { bytes, fromCache: true, resolvedUrl: url };
    }
  }

  // 2. Download over network with streaming progress
  let lastError: Error | null = null;
  for (const url of urls) {
    try {
      emitProgress({
        status: 'downloading',
        percent: 0,
        loadedBytes: 0,
        totalBytes: approxBytes,
        fromCache: false,
        modelTier,
        provider: null,
      });

      const response = await fetch(url, { mode: 'cors', credentials: 'omit' });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status} ${response.statusText} fetching ${url}`);
      }

      const contentLengthHeader = response.headers.get('content-length');
      const parsedLength = contentLengthHeader ? Number.parseInt(contentLengthHeader, 10) : NaN;
      const totalBytes =
        Number.isFinite(parsedLength) && parsedLength > 0 ? parsedLength : approxBytes;

      let bytes: Uint8Array;

      if (response.body && typeof response.body.getReader === 'function') {
        const reader = response.body.getReader();
        const chunks: Uint8Array[] = [];
        let loadedBytes = 0;
        let lastEmittedPercent = -1;
        let lastEmitTime = 0;

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            chunks.push(value);
            loadedBytes += value.byteLength;

            const denom = Math.max(totalBytes, loadedBytes);
            const percent = Math.min(99, Math.round((loadedBytes / denom) * 100));
            const now = Date.now();
            if (percent > lastEmittedPercent || now - lastEmitTime >= 150) {
              lastEmittedPercent = percent;
              lastEmitTime = now;
              emitProgress({
                status: 'downloading',
                percent,
                loadedBytes,
                totalBytes: denom,
                fromCache: false,
                modelTier,
                provider: null,
              });
            }
          }
        }

        bytes = new Uint8Array(loadedBytes);
        let offset = 0;
        for (const chunk of chunks) {
          bytes.set(chunk, offset);
          offset += chunk.byteLength;
        }
      } else {
        const buf = await response.arrayBuffer();
        bytes = new Uint8Array(buf);
      }

      if (bytes.byteLength === 0) {
        throw new Error(`Downloaded empty ONNX model from ${url}`);
      }

      emitProgress({
        status: 'downloading',
        percent: 100,
        loadedBytes: bytes.byteLength,
        totalBytes: bytes.byteLength,
        fromCache: false,
        modelTier,
        provider: null,
      });

      // Best-effort cache write (non-fatal if quota exceeded)
      await persistCachedModel(url, bytes);

      return { bytes, fromCache: false, resolvedUrl: url };
    } catch (err) {
      lastError = err instanceof Error ? err : new Error(String(err));
    }
  }

  throw lastError ?? new Error('Failed to download Maia-3 ONNX model');
}

/* ============================================================================
 * ONNX Runtime Session Management
 * ========================================================================== */

let activeSession: ort.InferenceSession | null = null;
let activeModelTier: Maia3ModelTier | null = null;
let activeModelUrl: string | null = null;
let activeProvider: Maia3ExecutionProvider | null = null;

function configureOrtEnvironment(): void {
  installIosSafariWasmMemoryFix();

  const isolated = Boolean(
    (globalThis as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated
  );
  const hwThreads =
    typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
      ? navigator.hardwareConcurrency
      : 4;

  ort.env.wasm.numThreads = isolated ? Math.min(4, Math.max(1, hwThreads)) : 1;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false; // Already running inside a dedicated Web Worker
}

function hasWebGpuSupport(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    'gpu' in navigator &&
    Boolean((navigator as Navigator & { gpu?: unknown }).gpu)
  );
}

async function createMaia3Session(
  modelBytes: Uint8Array
): Promise<{ session: ort.InferenceSession; provider: Maia3ExecutionProvider }> {
  configureOrtEnvironment();

  // CRITICAL: graphOptimizationLevel MUST be 'basic' for Maia-3 FP16 correctness
  // (avoids ORT SimplifiedLayerNormFusion bug & matches PyTorch probabilities).
  if (hasWebGpuSupport()) {
    try {
      const session = await ort.InferenceSession.create(modelBytes, {
        graphOptimizationLevel: 'basic',
        executionProviders: ['webgpu', 'wasm'],
      });
      return { session, provider: 'webgpu' };
    } catch {
      // Gracefully fall back to pure WASM if WebGPU adapter/shader init fails.
    }
  }

  const session = await ort.InferenceSession.create(modelBytes, {
    graphOptimizationLevel: 'basic',
    executionProviders: ['wasm'],
  });
  return { session, provider: 'wasm' };
}

async function releaseSession(): Promise<void> {
  if (activeSession) {
    try {
      await activeSession.release();
    } catch {
      // Ignore release errors during shutdown
    }
    activeSession = null;
    activeModelTier = null;
    activeModelUrl = null;
    activeProvider = null;
  }
}

/* ============================================================================
 * Worker Request Dispatcher
 * ========================================================================== */

function postToMain(msg: Maia3WorkerResponse): void {
  const scope = globalThis as unknown as MinimalWorkerScope;
  if (typeof scope.postMessage === 'function') {
    scope.postMessage(msg);
  }
}

async function handleInit(req: Extract<Maia3WorkerRequest, { type: 'init' }>): Promise<void> {
  const spec = MAIA3_MODELS[req.modelTier] ?? MAIA3_MODELS['23m'];
  const candidateUrls = req.modelUrl
    ? [req.modelUrl]
    : [spec.url, ...spec.fallbackUrls];
  const primaryUrl = candidateUrls[0];

  // Reuse already-loaded session if same tier & URL
  if (
    activeSession &&
    activeModelTier === req.modelTier &&
    activeModelUrl === primaryUrl &&
    activeProvider
  ) {
    postToMain({
      type: 'progress',
      progress: {
        status: 'ready',
        percent: 100,
        loadedBytes: spec.approxBytes,
        totalBytes: spec.approxBytes,
        fromCache: true,
        modelTier: req.modelTier,
        provider: activeProvider,
      },
    });
    postToMain({
      type: 'ready',
      requestId: req.requestId,
      modelTier: req.modelTier,
      provider: activeProvider,
      fromCache: true,
    });
    return;
  }

  await releaseSession();

  const emitProgress = (progress: Maia3LoadProgress) => {
    postToMain({ type: 'progress', progress });
  };

  try {
    const { bytes, fromCache } = await fetchModelBytesWithProgress(
      candidateUrls,
      spec.approxBytes,
      req.modelTier,
      emitProgress
    );

    emitProgress({
      status: 'initializing',
      percent: 100,
      loadedBytes: bytes.byteLength,
      totalBytes: bytes.byteLength,
      fromCache,
      modelTier: req.modelTier,
      provider: null,
    });

    const { session, provider } = await createMaia3Session(bytes);
    activeSession = session;
    activeModelTier = req.modelTier;
    activeModelUrl = primaryUrl;
    activeProvider = provider;

    emitProgress({
      status: 'ready',
      percent: 100,
      loadedBytes: bytes.byteLength,
      totalBytes: bytes.byteLength,
      fromCache,
      modelTier: req.modelTier,
      provider,
    });

    postToMain({
      type: 'ready',
      requestId: req.requestId,
      modelTier: req.modelTier,
      provider,
      fromCache,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    emitProgress({
      status: 'error',
      percent: 0,
      loadedBytes: 0,
      totalBytes: spec.approxBytes,
      fromCache: false,
      modelTier: req.modelTier,
      provider: null,
      error: message,
    });
    postToMain({
      type: 'error',
      requestId: req.requestId,
      message,
      code: 'MAIA3_INIT_FAILED',
    });
  }
}

async function handlePredict(
  req: Extract<Maia3WorkerRequest, { type: 'predict' }>
): Promise<void> {
  if (!activeSession || !activeProvider) {
    postToMain({
      type: 'error',
      requestId: req.requestId,
      message: 'Maia-3 ONNX session is not initialized',
      code: 'MAIA3_NOT_INITIALIZED',
    });
    return;
  }

  const startedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();
  let tokensTensor: ort.Tensor | null = null;
  let eloSelfTensor: ort.Tensor | null = null;
  let eloOppoTensor: ort.Tensor | null = null;
  let outputs: ort.InferenceSession.OnnxValueMapType | null = null;

  try {
    const prepared = prepareMaia3Position(req.fen);

    tokensTensor = new ort.Tensor('float32', prepared.tokens, [1, 64, 12]);
    eloSelfTensor = new ort.Tensor('float32', Float32Array.of(clampModelElo(req.eloSelf)), [1]);
    eloOppoTensor = new ort.Tensor('float32', Float32Array.of(clampModelElo(req.eloOppo)), [1]);

    outputs = await activeSession.run({
      tokens: tokensTensor,
      elo_self: eloSelfTensor,
      elo_oppo: eloOppoTensor,
    });

    const moveTensor = outputs.logits_move;
    const valueTensor = outputs.logits_value;
    if (!moveTensor || !valueTensor) {
      throw new Error('Maia-3 ONNX model did not return expected logits_move / logits_value outputs');
    }

    const logitsMove = moveTensor.data as Float32Array;
    const logitsValue = valueTensor.data as Float32Array;

    const result = decodeMaia3Output(
      req.fen,
      logitsMove,
      logitsValue,
      {
        temperature: req.temperature ?? 0,
        topP: req.topP,
      },
      prepared
    );

    const finishedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();
    postToMain({
      type: 'prediction',
      requestId: req.requestId,
      result,
      latencyMs: Math.max(0, finishedAt - startedAt),
      provider: activeProvider,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    postToMain({
      type: 'error',
      requestId: req.requestId,
      message,
      code: 'MAIA3_PREDICT_FAILED',
    });
  } finally {
    tokensTensor?.dispose?.();
    eloSelfTensor?.dispose?.();
    eloOppoTensor?.dispose?.();
    if (outputs) {
      for (const val of Object.values(outputs)) {
        val?.dispose?.();
      }
    }
  }
}

async function handleDispose(
  req: Extract<Maia3WorkerRequest, { type: 'dispose' }>
): Promise<void> {
  await releaseSession();
  postToMain({
    type: 'disposed',
    requestId: req.requestId,
  });
}

// Register worker message handler when running inside a Web Worker context
const scope = globalThis as unknown as Partial<MinimalWorkerScope>;
if (typeof scope.addEventListener === 'function' && typeof scope.postMessage === 'function') {
  scope.addEventListener('message', (event: MessageEvent<Maia3WorkerRequest>) => {
    const req = event.data;
    if (!req || typeof req !== 'object' || !('type' in req)) return;

    switch (req.type) {
      case 'init':
        void handleInit(req);
        break;
      case 'predict':
        void handlePredict(req);
        break;
      case 'dispose':
        void handleDispose(req);
        break;
    }
  });
}
