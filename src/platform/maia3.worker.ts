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

/**
 * Returns a standalone non-shared `ArrayBuffer` for Cache Storage / IndexedDB writes,
 * avoiding a redundant 45.8 MB copy when `data` already owns an exact unshared `ArrayBuffer`.
 */
export function toStandaloneArrayBuffer(data: Uint8Array): ArrayBuffer {
  const isShared =
    typeof SharedArrayBuffer !== 'undefined' && data.buffer instanceof SharedArrayBuffer;
  if (!isShared && data.byteOffset === 0 && data.byteLength === data.buffer.byteLength) {
    return data.buffer as ArrayBuffer;
  }
  const copy = new Uint8Array(data.byteLength);
  copy.set(data);
  return copy.buffer;
}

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
    const buf = toStandaloneArrayBuffer(data);
    const response = new Response(buf, {
      status: 200,
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(buf.byteLength),
      },
    });
    await cache.put(url, response);
    return true;
  } catch {
    return false;
  }
}

async function deleteFromCacheStorage(url: string): Promise<void> {
  try {
    if (typeof caches === 'undefined') return;
    const cache = await caches.open(CACHE_STORAGE_NAME);
    await cache.delete(url);
  } catch {
    // Ignore cache eviction errors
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
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function readFromIndexedDb(url: string): Promise<ArrayBuffer | null> {
  const db = await openModelIdb();
  if (!db) return null;
  return new Promise((resolve) => {
    let settled = false;
    const finish = (val: ArrayBuffer | null) => {
      if (settled) return;
      settled = true;
      try {
        db.close();
      } catch {
        // Ignore close errors
      }
      resolve(val);
    };
    try {
      const tx = db.transaction(IDB_STORE_NAME, 'readonly');
      const store = tx.objectStore(IDB_STORE_NAME);
      const req = store.get(url);
      req.onsuccess = () => {
        const val = req.result;
        if (val instanceof ArrayBuffer && val.byteLength > 0) {
          finish(val);
        } else if (val instanceof Uint8Array && val.byteLength > 0) {
          finish(toStandaloneArrayBuffer(val));
        } else {
          finish(null);
        }
      };
      req.onerror = () => finish(null);
      tx.onabort = () => finish(null);
      tx.onerror = () => finish(null);
    } catch {
      finish(null);
    }
  });
}

/**
 * Stores raw ArrayBuffer (never Blob) in IndexedDB so Safari / Private Mode
 * does not reject the write. Resolves on `tx.oncomplete` to guarantee durability.
 */
async function writeToIndexedDb(url: string, data: Uint8Array): Promise<boolean> {
  const db = await openModelIdb();
  if (!db) return false;
  return new Promise((resolve) => {
    let settled = false;
    const finish = (ok: boolean) => {
      if (settled) return;
      settled = true;
      try {
        db.close();
      } catch {
        // Ignore close errors
      }
      resolve(ok);
    };
    try {
      const buf = toStandaloneArrayBuffer(data);
      const tx = db.transaction(IDB_STORE_NAME, 'readwrite');
      tx.oncomplete = () => finish(true);
      tx.onabort = () => finish(false);
      tx.onerror = () => finish(false);
      const store = tx.objectStore(IDB_STORE_NAME);
      const req = store.put(buf, url);
      req.onerror = () => finish(false);
    } catch {
      finish(false);
    }
  });
}

async function deleteFromIndexedDb(url: string): Promise<void> {
  const db = await openModelIdb();
  if (!db) return;
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      try {
        db.close();
      } catch {
        // Ignore close errors
      }
      resolve();
    };
    try {
      const tx = db.transaction(IDB_STORE_NAME, 'readwrite');
      tx.oncomplete = finish;
      tx.onabort = finish;
      tx.onerror = finish;
      const store = tx.objectStore(IDB_STORE_NAME);
      const req = store.delete(url);
      req.onerror = finish;
    } catch {
      finish();
    }
  });
}

async function readCachedModel(url: string): Promise<ArrayBuffer | null> {
  const fromCache = await readFromCacheStorage(url);
  if (fromCache) return fromCache;
  return readFromIndexedDb(url);
}

async function persistCachedModel(url: string, bytes: Uint8Array): Promise<boolean> {
  const storedInCache = await writeToCacheStorage(url, bytes);
  if (storedInCache) return true;
  return writeToIndexedDb(url, bytes);
}

export async function deleteCachedModel(url: string): Promise<void> {
  await Promise.all([deleteFromCacheStorage(url), deleteFromIndexedDb(url)]);
}

/* ============================================================================
 * Model Download with Incremental Progress & Integrity Checks
 * ========================================================================== */

async function fetchModelBytesWithProgress(
  urls: readonly string[],
  approxBytes: number,
  modelTier: Maia3ModelTier,
  emitProgress: (progress: Maia3LoadProgress) => void,
  options?: { skipCache?: boolean }
): Promise<{ bytes: Uint8Array; fromCache: boolean; resolvedUrl: string }> {
  // 1. Check local cache for any candidate URL first (unless explicitly bypassed)
  if (!options?.skipCache) {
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
  }

  // 2. Download over network with streaming progress & Content-Length verification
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
      const contentEncodingHeader = response.headers.get('content-encoding')?.trim().toLowerCase();
      const hasIdentityEncoding = !contentEncodingHeader || contentEncodingHeader === 'identity';
      const parsedLength = contentLengthHeader ? Number.parseInt(contentLengthHeader, 10) : NaN;
      const hasValidContentLength = Number.isFinite(parsedLength) && parsedLength > 0;
      const totalBytes = hasValidContentLength ? parsedLength : approxBytes;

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

      if (hasIdentityEncoding && hasValidContentLength && bytes.byteLength !== parsedLength) {
        throw new Error(
          `Incomplete ONNX download from ${url}: expected ${parsedLength} bytes, received ${bytes.byteLength} bytes`
        );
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

      // NOTE: Cache persistence is deferred until AFTER createMaia3Session(bytes) succeeds
      // so corrupt or truncated downloads can never poison Cache Storage or IndexedDB.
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
let activeResolvedUrl: string | null = null;
let activeCandidateUrls: string[] = [];
let activeProvider: Maia3ExecutionProvider | null = null;
let activeWebGpuFallbackBytes: Uint8Array | null = null;

function isBrowserOrWorkerEnv(): boolean {
  return (
    typeof self !== 'undefined' ||
    typeof window !== 'undefined' ||
    typeof (globalThis as { location?: unknown }).location !== 'undefined' ||
    typeof (globalThis as { postMessage?: unknown }).postMessage === 'function'
  );
}

function configureOrtEnvironment(): void {
  installIosSafariWasmMemoryFix();

  if (isBrowserOrWorkerEnv()) {
    // Versioned directory (see scripts/copy-ort.mjs): /ort/** is cached immutable, so the path
    // must change whenever the onnxruntime-web JS glue changes.
    const ortVersion = (ort.env as { versions?: { web?: string } }).versions?.web;
    ort.env.wasm.wasmPaths = ortVersion ? `/ort/${ortVersion}/` : '/ort/';
  }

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

export async function hasWebGpuSupport(): Promise<boolean> {
  try {
    if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
      return false;
    }
    const gpu = (
      navigator as Navigator & {
        gpu?: { requestAdapter?: () => Promise<unknown | null> };
      }
    ).gpu;
    if (!gpu || typeof gpu.requestAdapter !== 'function') {
      return false;
    }
    const adapter = await gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function createMaia3Session(
  modelBytes: Uint8Array,
  options?: { forceWasm?: boolean }
): Promise<{ session: ort.InferenceSession; provider: Maia3ExecutionProvider }> {
  configureOrtEnvironment();

  // CRITICAL: graphOptimizationLevel MUST be 'basic' for Maia-3 FP16 correctness
  // (avoids ORT SimplifiedLayerNormFusion bug & matches PyTorch probabilities).
  if (!options?.forceWasm && (await hasWebGpuSupport())) {
    try {
      // Request ['webgpu'] alone so reported provider === 'webgpu' is truthful
      const session = await ort.InferenceSession.create(modelBytes, {
        graphOptimizationLevel: 'basic',
        executionProviders: ['webgpu'],
      });
      return { session, provider: 'webgpu' };
    } catch {
      // Gracefully fall back to pure WASM if WebGPU adapter/shader init fails.
    }
  }

  try {
    const session = await ort.InferenceSession.create(modelBytes, {
      graphOptimizationLevel: 'basic',
      executionProviders: ['wasm'],
    });
    return { session, provider: 'wasm' };
  } catch (wasmErr) {
    // If threaded WASM initialization fails, retry with single-threaded WASM
    if (typeof ort.env.wasm.numThreads === 'number' && ort.env.wasm.numThreads > 1) {
      ort.env.wasm.numThreads = 1;
      const session = await ort.InferenceSession.create(modelBytes, {
        graphOptimizationLevel: 'basic',
        executionProviders: ['wasm'],
      });
      return { session, provider: 'wasm' };
    }
    throw wasmErr;
  }
}

async function releaseSession(): Promise<void> {
  const sessionToRelease = activeSession;
  activeSession = null;
  activeModelTier = null;
  activeModelUrl = null;
  activeResolvedUrl = null;
  activeCandidateUrls = [];
  activeProvider = null;
  activeWebGpuFallbackBytes = null;

  if (sessionToRelease) {
    try {
      await sessionToRelease.release();
    } catch {
      // Ignore release errors during shutdown
    }
  }
}

/* ============================================================================
 * Worker Request Dispatcher (Strictly Serialized FIFO Queue)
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
  const primaryUrl = candidateUrls[0]!;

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
    let fetched = await fetchModelBytesWithProgress(
      candidateUrls,
      spec.approxBytes,
      req.modelTier,
      emitProgress
    );

    emitProgress({
      status: 'initializing',
      percent: 100,
      loadedBytes: fetched.bytes.byteLength,
      totalBytes: fetched.bytes.byteLength,
      fromCache: fetched.fromCache,
      modelTier: req.modelTier,
      provider: null,
    });

    let created: { session: ort.InferenceSession; provider: Maia3ExecutionProvider };
    try {
      created = await createMaia3Session(fetched.bytes);
    } catch (sessionErr) {
      if (!fetched.fromCache) {
        throw sessionErr;
      }

      // Cached bytes failed to construct a valid ORT session: evict from BOTH Cache Storage
      // and IndexedDB, then retry downloading fresh bytes from the network once.
      await deleteCachedModel(fetched.resolvedUrl);
      fetched = await fetchModelBytesWithProgress(
        candidateUrls,
        spec.approxBytes,
        req.modelTier,
        emitProgress,
        { skipCache: true }
      );

      emitProgress({
        status: 'initializing',
        percent: 100,
        loadedBytes: fetched.bytes.byteLength,
        totalBytes: fetched.bytes.byteLength,
        fromCache: false,
        modelTier: req.modelTier,
        provider: null,
      });

      created = await createMaia3Session(fetched.bytes);
    }

    // Persist to cache ONLY AFTER createMaia3Session() has validated the model bytes!
    let cachedOnDisk = fetched.fromCache;
    if (!fetched.fromCache) {
      cachedOnDisk = await persistCachedModel(fetched.resolvedUrl, fetched.bytes);
    }

    activeSession = created.session;
    activeModelTier = req.modelTier;
    activeModelUrl = primaryUrl;
    activeResolvedUrl = fetched.resolvedUrl;
    activeCandidateUrls = candidateUrls.slice();
    activeProvider = created.provider;
    // Keep bytes in memory ONLY if running WebGPU and cache storage/IDB could not persist,
    // so runtime WebGPU -> WASM fallback can still reconstruct a WASM session offline.
    activeWebGpuFallbackBytes =
      created.provider === 'webgpu' && !cachedOnDisk ? fetched.bytes : null;

    emitProgress({
      status: 'ready',
      percent: 100,
      loadedBytes: fetched.bytes.byteLength,
      totalBytes: fetched.bytes.byteLength,
      fromCache: fetched.fromCache,
      modelTier: req.modelTier,
      provider: created.provider,
    });

    postToMain({
      type: 'ready',
      requestId: req.requestId,
      modelTier: req.modelTier,
      provider: created.provider,
      fromCache: fetched.fromCache,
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

async function runMaia3SessionOnce(
  targetSession: ort.InferenceSession,
  prepared: ReturnType<typeof prepareMaia3Position>,
  eloSelf: number,
  eloOppo: number
): Promise<{ logitsMove: Float32Array; logitsValue: Float32Array }> {
  let tokensTensor: ort.Tensor | null = null;
  let eloSelfTensor: ort.Tensor | null = null;
  let eloOppoTensor: ort.Tensor | null = null;
  let outputs: ort.InferenceSession.OnnxValueMapType | null = null;

  try {
    tokensTensor = new ort.Tensor('float32', prepared.tokens, [1, 64, 12]);
    eloSelfTensor = new ort.Tensor('float32', Float32Array.of(clampModelElo(eloSelf)), [1]);
    eloOppoTensor = new ort.Tensor('float32', Float32Array.of(clampModelElo(eloOppo)), [1]);

    outputs = await targetSession.run({
      tokens: tokensTensor,
      elo_self: eloSelfTensor,
      elo_oppo: eloOppoTensor,
    });

    const moveTensor = outputs.logits_move;
    const valueTensor = outputs.logits_value;
    if (!moveTensor || !valueTensor) {
      throw new Error('Maia-3 ONNX model did not return expected logits_move / logits_value outputs');
    }

    const rawMove = moveTensor.data as Float32Array;
    const rawValue = valueTensor.data as Float32Array;
    return {
      logitsMove: new Float32Array(rawMove),
      logitsValue: new Float32Array(rawValue),
    };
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

async function handlePredict(
  req: Extract<Maia3WorkerRequest, { type: 'predict' }>
): Promise<void> {
  // Snapshot session & provider locally before any await
  let session = activeSession;
  let provider = activeProvider;

  if (!session || !provider) {
    postToMain({
      type: 'error',
      requestId: req.requestId,
      message: 'Maia-3 ONNX session is not initialized',
      code: 'MAIA3_NOT_INITIALIZED',
    });
    return;
  }

  const startedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();

  try {
    const prepared = prepareMaia3Position(req.fen);
    let logits: { logitsMove: Float32Array; logitsValue: Float32Array };

    try {
      logits = await runMaia3SessionOnce(session, prepared, req.eloSelf, req.eloOppo);
    } catch (runErr) {
      if (provider !== 'webgpu') {
        throw runErr;
      }

      // Runtime WebGPU failure: release WebGPU session, recreate WASM session from cached bytes, and retry once
      const modelTier = activeModelTier ?? '23m';
      const modelUrl = activeModelUrl;
      const resolvedUrl = activeResolvedUrl;
      const candidateUrls = activeCandidateUrls.slice();
      const inMemFallbackBytes = activeWebGpuFallbackBytes;

      await releaseSession();

      let modelBytes: Uint8Array | null = null;
      if (resolvedUrl) {
        const cached = await readCachedModel(resolvedUrl);
        if (cached && cached.byteLength > 0) {
          modelBytes = new Uint8Array(cached);
        }
      }
      if (!modelBytes && inMemFallbackBytes && inMemFallbackBytes.byteLength > 0) {
        modelBytes = inMemFallbackBytes;
      }
      if (!modelBytes && candidateUrls.length > 0) {
        const spec = MAIA3_MODELS[modelTier] ?? MAIA3_MODELS['23m'];
        const redownloaded = await fetchModelBytesWithProgress(
          candidateUrls,
          spec.approxBytes,
          modelTier,
          () => {},
          { skipCache: true }
        );
        modelBytes = redownloaded.bytes;
      }

      if (!modelBytes) {
        throw runErr;
      }

      const wasmCreated = await createMaia3Session(modelBytes, { forceWasm: true });
      activeSession = wasmCreated.session;
      activeModelTier = modelTier;
      activeModelUrl = modelUrl;
      activeResolvedUrl = resolvedUrl;
      activeCandidateUrls = candidateUrls;
      activeProvider = wasmCreated.provider;
      activeWebGpuFallbackBytes = null;

      session = wasmCreated.session;
      provider = wasmCreated.provider;

      postToMain({
        type: 'progress',
        progress: {
          status: 'ready',
          percent: 100,
          loadedBytes: modelBytes.byteLength,
          totalBytes: modelBytes.byteLength,
          fromCache: true,
          modelTier,
          provider,
        },
      });

      logits = await runMaia3SessionOnce(session, prepared, req.eloSelf, req.eloOppo);
    }

    const result = decodeMaia3Output(
      req.fen,
      logits.logitsMove,
      logits.logitsValue,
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
      provider,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    postToMain({
      type: 'error',
      requestId: req.requestId,
      message,
      code: 'MAIA3_PREDICT_FAILED',
    });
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

let opQueue: Promise<void> = Promise.resolve();

/**
 * Enqueues a worker request on the single FIFO operation chain so `init`, `predict`,
 * and `dispose` never execute concurrently against the shared ONNX `InferenceSession`.
 */
export function enqueueWorkerOperation(req: Maia3WorkerRequest): Promise<void> {
  opQueue = opQueue
    .then(async () => {
      switch (req.type) {
        case 'init':
          await handleInit(req);
          break;
        case 'predict':
          await handlePredict(req);
          break;
        case 'dispose':
          await handleDispose(req);
          break;
      }
    })
    .catch((err) => {
      const message = err instanceof Error ? err.message : String(err);
      postToMain({
        type: 'error',
        requestId: req.requestId,
        message,
        code: 'MAIA3_WORKER_ERROR',
      });
    });
  return opQueue;
}

// Register worker message handler when running inside a Web Worker context
const scope = globalThis as unknown as Partial<MinimalWorkerScope>;
if (typeof scope.addEventListener === 'function' && typeof scope.postMessage === 'function') {
  scope.addEventListener('message', (event: MessageEvent<Maia3WorkerRequest>) => {
    const req = event.data;
    if (!req || typeof req !== 'object' || !('type' in req)) return;
    void enqueueWorkerOperation(req);
  });
}
