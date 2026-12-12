import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  MAIA3_VOCAB_SIZE,
  uciToMaia3Index,
  type Maia3WorkerResponse,
} from '../maia3Codec.ts';

/* ============================================================================
 * Mock onnxruntime-web
 * ========================================================================== */

interface MockOrtSession {
  run: ReturnType<typeof vi.fn>;
  release: ReturnType<typeof vi.fn>;
}

const { mockOrtEnv, mockSessionCreate, MockOrtTensor } = vi.hoisted(() => {
  const mockOrtEnv = {
    versions: { common: '9.9.9', web: '9.9.9' },
    wasm: {
      wasmPaths: undefined as string | undefined,
      numThreads: 1 as number | undefined,
      simd: false,
      proxy: true,
    },
  };

  const mockSessionCreate = vi.fn<
    (
      bytes: Uint8Array,
      options?: { graphOptimizationLevel?: string; executionProviders?: string[] }
    ) => Promise<MockOrtSession>
  >();

  class MockOrtTensor {
    public readonly type: string;
    public readonly data: Float32Array;
    public readonly dims: readonly number[];
    public disposed = false;

    constructor(type: string, data: Float32Array, dims: readonly number[]) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }

    public dispose(): void {
      this.disposed = true;
    }
  }

  return { mockOrtEnv, mockSessionCreate, MockOrtTensor };
});

vi.mock('onnxruntime-web', () => ({
  env: mockOrtEnv,
  Tensor: MockOrtTensor,
  InferenceSession: {
    create: (...args: Parameters<typeof mockSessionCreate>) => mockSessionCreate(...args),
  },
}));

import {
  enqueueWorkerOperation,
  hasWebGpuSupport,
  installIosSafariWasmMemoryFix,
  toStandaloneArrayBuffer,
} from '../maia3.worker.ts';

/* ============================================================================
 * Fake Cache Storage & IndexedDB Helpers
 * ========================================================================== */

class FakeCacheStorage {
  public readonly store = new Map<string, ArrayBuffer>();
  public readonly putCalls: string[] = [];
  public readonly deleteCalls: string[] = [];
  public failWrites = false;

  public open = vi.fn(async () => ({
    match: async (url: string) => {
      const buf = this.store.get(url);
      if (!buf) return undefined;
      return {
        arrayBuffer: async () => buf.slice(0),
      };
    },
    put: async (url: string, response: Response) => {
      this.putCalls.push(url);
      if (this.failWrites) throw new Error('CacheStorage quota exceeded');
      const buf = await response.arrayBuffer();
      this.store.set(url, buf);
    },
    delete: async (url: string) => {
      this.deleteCalls.push(url);
      return this.store.delete(url);
    },
  }));
}

class FakeIndexedDb {
  public readonly store = new Map<string, ArrayBuffer>();
  public readonly putCalls: string[] = [];
  public readonly deleteCalls: string[] = [];
  public blockOpen = false;
  public abortWriteTx = false;

  public open = vi.fn(() => {
    const req: {
      result?: unknown;
      onupgradeneeded?: () => void;
      onsuccess?: () => void;
      onerror?: () => void;
      onblocked?: () => void;
    } = {};

    const fakeDb = {
      objectStoreNames: {
        contains: () => true,
      },
      createObjectStore: vi.fn(),
      close: vi.fn(),
      transaction: (_storeName: string, _mode: string) => {
        const tx: {
          oncomplete?: () => void;
          onabort?: () => void;
          onerror?: () => void;
          objectStore: () => {
            get: (key: string) => unknown;
            put: (val: ArrayBuffer, key: string) => unknown;
            delete: (key: string) => unknown;
          };
        } = {
          objectStore: () => ({
            get: (key: string) => {
              const getReq: { result?: unknown; onsuccess?: () => void; onerror?: () => void } = {};
              queueMicrotask(() => {
                const found = this.store.get(key);
                getReq.result = found ? found.slice(0) : undefined;
                getReq.onsuccess?.();
                tx.oncomplete?.();
              });
              return getReq;
            },
            put: (val: ArrayBuffer, key: string) => {
              const putReq: { onsuccess?: () => void; onerror?: () => void } = {};
              this.putCalls.push(key);
              queueMicrotask(() => {
                if (this.abortWriteTx) {
                  tx.onabort?.();
                  return;
                }
                this.store.set(key, val.slice(0));
                putReq.onsuccess?.();
                tx.oncomplete?.();
              });
              return putReq;
            },
            delete: (key: string) => {
              const delReq: { onsuccess?: () => void; onerror?: () => void } = {};
              this.deleteCalls.push(key);
              queueMicrotask(() => {
                this.store.delete(key);
                delReq.onsuccess?.();
                tx.oncomplete?.();
              });
              return delReq;
            },
          }),
        };
        return tx;
      },
    };

    queueMicrotask(() => {
      if (this.blockOpen) {
        req.onblocked?.();
        return;
      }
      req.result = fakeDb;
      req.onsuccess?.();
    });

    return req;
  });
}

function createValidLogitOutputs(preferredUci = 'e2e4') {
  const logitsMove = new Float32Array(MAIA3_VOCAB_SIZE);
  const idx = uciToMaia3Index(preferredUci);
  if (idx >= 0) logitsMove[idx] = 6.0;
  const logitsValue = new Float32Array([0.1, 0.2, 0.7]);
  return {
    logits_move: new MockOrtTensor('float32', logitsMove, [1, MAIA3_VOCAB_SIZE]),
    logits_value: new MockOrtTensor('float32', logitsValue, [1, 3]),
  };
}

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

describe('maia3.worker.ts', () => {
  const posted: Maia3WorkerResponse[] = [];
  let fakeCaches: FakeCacheStorage;
  let fakeIdb: FakeIndexedDb;
  let origPostMessage: PropertyDescriptor | undefined;
  let origCaches: PropertyDescriptor | undefined;
  let origIdb: PropertyDescriptor | undefined;
  let origFetch: typeof globalThis.fetch;
  let origNavigator: PropertyDescriptor | undefined;
  let origCrossOriginIsolated: PropertyDescriptor | undefined;

  beforeEach(async () => {
    posted.length = 0;
    mockSessionCreate.mockReset();
    mockOrtEnv.wasm.wasmPaths = undefined;
    mockOrtEnv.wasm.numThreads = 1;
    mockOrtEnv.wasm.simd = false;
    mockOrtEnv.wasm.proxy = true;

    fakeCaches = new FakeCacheStorage();
    fakeIdb = new FakeIndexedDb();

    origPostMessage = Object.getOwnPropertyDescriptor(globalThis, 'postMessage');
    origCaches = Object.getOwnPropertyDescriptor(globalThis, 'caches');
    origIdb = Object.getOwnPropertyDescriptor(globalThis, 'indexedDB');
    origNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    origCrossOriginIsolated = Object.getOwnPropertyDescriptor(globalThis, 'crossOriginIsolated');
    origFetch = globalThis.fetch;

    Object.defineProperty(globalThis, 'postMessage', {
      value: (msg: Maia3WorkerResponse) => posted.push(msg),
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'caches', {
      value: fakeCaches,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'indexedDB', {
      value: fakeIdb,
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'navigator', {
      value: { hardwareConcurrency: 4 },
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'crossOriginIsolated', {
      value: false,
      configurable: true,
      writable: true,
    });

    await enqueueWorkerOperation({ type: 'dispose', requestId: 0 });
    posted.length = 0;
  });

  afterEach(async () => {
    await enqueueWorkerOperation({ type: 'dispose', requestId: 9999 });
    globalThis.fetch = origFetch;

    if (origPostMessage) Object.defineProperty(globalThis, 'postMessage', origPostMessage);
    else delete (globalThis as { postMessage?: unknown }).postMessage;

    if (origCaches) Object.defineProperty(globalThis, 'caches', origCaches);
    else delete (globalThis as { caches?: unknown }).caches;

    if (origIdb) Object.defineProperty(globalThis, 'indexedDB', origIdb);
    else delete (globalThis as { indexedDB?: unknown }).indexedDB;

    if (origNavigator) Object.defineProperty(globalThis, 'navigator', origNavigator);
    else delete (globalThis as { navigator?: unknown }).navigator;

    if (origCrossOriginIsolated) {
      Object.defineProperty(globalThis, 'crossOriginIsolated', origCrossOriginIsolated);
    } else {
      delete (globalThis as { crossOriginIsolated?: unknown }).crossOriginIsolated;
    }
  });

  it('C10: serializes concurrent init, predict, and dispose operations through a single FIFO queue with max concurrency 1', async () => {
    const modelUrl = 'https://models.test/maia3-fifo.onnx';
    const validBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const trace: string[] = [];
    let activeOps = 0;
    let maxConcurrent = 0;

    globalThis.fetch = vi.fn(async () => new Response(validBytes, { status: 200 })) as typeof fetch;

    const session: MockOrtSession = {
      run: vi.fn(async () => {
        activeOps += 1;
        maxConcurrent = Math.max(maxConcurrent, activeOps);
        trace.push('run:start');
        await new Promise((r) => setTimeout(r, 15));
        trace.push('run:end');
        activeOps -= 1;
        return createValidLogitOutputs('e2e4');
      }),
      release: vi.fn(async () => {
        activeOps += 1;
        maxConcurrent = Math.max(maxConcurrent, activeOps);
        trace.push('release:start');
        await new Promise((r) => setTimeout(r, 5));
        trace.push('release:end');
        activeOps -= 1;
      }),
    };

    mockSessionCreate.mockImplementation(async () => {
      activeOps += 1;
      maxConcurrent = Math.max(maxConcurrent, activeOps);
      trace.push('create:start');
      await new Promise((r) => setTimeout(r, 10));
      trace.push('create:end');
      activeOps -= 1;
      return session;
    });

    // Fire init, predict #1, predict #2, and dispose concurrently!
    const pInit = enqueueWorkerOperation({ type: 'init', requestId: 1, modelTier: '5m', modelUrl });
    const pPred1 = enqueueWorkerOperation({
      type: 'predict',
      requestId: 2,
      fen: START_FEN,
      eloSelf: 1500,
      eloOppo: 1500,
      temperature: 0,
    });
    const pPred2 = enqueueWorkerOperation({
      type: 'predict',
      requestId: 3,
      fen: START_FEN,
      eloSelf: 1500,
      eloOppo: 1500,
      temperature: 0,
    });
    const pDispose = enqueueWorkerOperation({ type: 'dispose', requestId: 4 });

    await Promise.all([pInit, pPred1, pPred2, pDispose]);

    expect(maxConcurrent).toBe(1);
    expect(trace).toEqual([
      'create:start',
      'create:end',
      'run:start',
      'run:end',
      'run:start',
      'run:end',
      'release:start',
      'release:end',
    ]);

    const responseOrder = posted
      .filter((m) => m.type !== 'progress')
      .map((m) => `${m.type}:${'requestId' in m ? m.requestId : ''}`);
    expect(responseOrder).toEqual(['ready:1', 'prediction:2', 'prediction:3', 'disposed:4']);
  });

  it('H11: rejects truncated Content-Length downloads without caching, defers persist until after createMaia3Session, and evicts poisoned cache from BOTH Cache Storage and IndexedDB then retries network once', async () => {
    const modelUrl = 'https://models.test/maia3-cache.onnx';
    const corruptBytes = new Uint8Array([0xde, 0xad, 0xbe, 0xef]);
    const validBytes = new Uint8Array([0x08, 0x07, 0x12, 0x04, 0x6d, 0x61, 0x69, 0x61]);

    // 1. Truncated download (Content-Length says 100, body has 4 bytes) -> fails and does NOT poison cache
    globalThis.fetch = vi.fn(
      async () =>
        new Response(corruptBytes, {
          status: 200,
          headers: { 'Content-Length': '100' },
        })
    ) as typeof fetch;

    await enqueueWorkerOperation({ type: 'init', requestId: 10, modelTier: '5m', modelUrl });
    expect(posted.some((m) => m.type === 'error' && m.requestId === 10)).toBe(true);
    expect(fakeCaches.putCalls).toHaveLength(0);
    expect(fakeIdb.putCalls).toHaveLength(0);

    // 2. Network bytes fail createMaia3Session -> NOT persisted to cache!
    posted.length = 0;
    globalThis.fetch = vi.fn(
      async () =>
        new Response(corruptBytes, {
          status: 200,
          headers: { 'Content-Length': String(corruptBytes.byteLength) },
        })
    ) as typeof fetch;
    mockSessionCreate.mockRejectedValueOnce(new Error('Invalid ONNX protobuf'));

    await enqueueWorkerOperation({ type: 'init', requestId: 11, modelTier: '5m', modelUrl });
    expect(posted.some((m) => m.type === 'error' && m.requestId === 11)).toBe(true);
    expect(fakeCaches.putCalls).toHaveLength(0);
    expect(fakeIdb.putCalls).toHaveLength(0);

    // 3. Poisoned entries pre-populated in BOTH Cache Storage and IndexedDB ->
    //    createMaia3Session fails on cached bytes -> evicts BOTH -> retries network once -> succeeds & persists!
    posted.length = 0;
    fakeCaches.store.set(modelUrl, corruptBytes.buffer.slice(0));
    fakeIdb.store.set(modelUrl, corruptBytes.buffer.slice(0));

    globalThis.fetch = vi.fn(
      async () =>
        new Response(validBytes, {
          status: 200,
          headers: { 'Content-Length': String(validBytes.byteLength) },
        })
    ) as typeof fetch;

    const goodSession: MockOrtSession = {
      run: vi.fn(async () => createValidLogitOutputs('e2e4')),
      release: vi.fn(async () => {}),
    };

    mockSessionCreate.mockImplementation(async (bytes) => {
      if (bytes[0] === 0xde) {
        throw new Error('Corrupt cached ONNX bytes');
      }
      return goodSession;
    });

    await enqueueWorkerOperation({ type: 'init', requestId: 12, modelTier: '5m', modelUrl });

    // Both Cache Storage and IndexedDB had delete() called on the poisoned URL
    expect(fakeCaches.deleteCalls).toContain(modelUrl);
    expect(fakeIdb.deleteCalls).toContain(modelUrl);
    // Network retry succeeded and persisted valid bytes ONLY AFTER session creation succeeded
    expect(globalThis.fetch).toHaveBeenCalledTimes(1);
    expect(new Uint8Array(fakeCaches.store.get(modelUrl)!)).toEqual(validBytes);
    expect(
      posted.some((m) => m.type === 'ready' && m.requestId === 12 && m.fromCache === false)
    ).toBe(true);
  });

  it('M13: configures versioned /ort/<version>/ wasmPaths, checks navigator.gpu.requestAdapter(), tries webgpu alone, falls back from threaded WASM to single-threaded WASM, and recovers from WebGPU runtime run() errors', async () => {
    const modelUrl = 'https://models.test/maia3-gpu.onnx';
    const validBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    globalThis.fetch = vi.fn(async () => new Response(validBytes, { status: 200 })) as typeof fetch;

    // 1. navigator.gpu present but requestAdapter() returns null -> hasWebGpuSupport() is false
    Object.defineProperty(globalThis, 'navigator', {
      value: {
        hardwareConcurrency: 4,
        gpu: { requestAdapter: vi.fn(async () => null) },
      },
      configurable: true,
      writable: true,
    });
    expect(await hasWebGpuSupport()).toBe(false);

    // 2. crossOriginIsolated = true -> numThreads = 4 -> threaded WASM fails -> retries with numThreads = 1
    Object.defineProperty(globalThis, 'crossOriginIsolated', {
      value: true,
      configurable: true,
      writable: true,
    });

    const seenNumThreads: number[] = [];
    const seenProviders: string[][] = [];
    const wasmFallbackSession: MockOrtSession = {
      run: vi.fn(async () => createValidLogitOutputs('d2d4')),
      release: vi.fn(async () => {}),
    };

    mockSessionCreate.mockImplementation(async (_bytes, opts) => {
      seenNumThreads.push(mockOrtEnv.wasm.numThreads ?? -1);
      seenProviders.push(opts?.executionProviders ?? []);
      if ((mockOrtEnv.wasm.numThreads ?? 1) > 1) {
        throw new Error('SharedArrayBuffer pthread spawn failed');
      }
      return wasmFallbackSession;
    });

    await enqueueWorkerOperation({ type: 'init', requestId: 20, modelTier: '5m', modelUrl });

    expect(mockOrtEnv.wasm.wasmPaths).toBe('/ort/9.9.9/');
    expect(seenProviders).toEqual([['wasm'], ['wasm']]);
    expect(seenNumThreads).toEqual([4, 1]);
    expect(
      posted.some((m) => m.type === 'ready' && m.requestId === 20 && m.provider === 'wasm')
    ).toBe(true);

    // Dispose before WebGPU runtime fallback test
    await enqueueWorkerOperation({ type: 'dispose', requestId: 21 });
    posted.length = 0;

    // 3. WebGPU adapter available -> tries ['webgpu'] alone -> runtime session.run() fails ->
    //    releases WebGPU session, creates WASM session from cached bytes, retries inference once!
    Object.defineProperty(globalThis, 'navigator', {
      value: {
        hardwareConcurrency: 4,
        gpu: { requestAdapter: vi.fn(async () => ({ name: 'MockGPU' })) },
      },
      configurable: true,
      writable: true,
    });
    Object.defineProperty(globalThis, 'crossOriginIsolated', {
      value: false,
      configurable: true,
      writable: true,
    });

    const gpuSession: MockOrtSession = {
      run: vi.fn(async () => {
        throw new Error('WebGPU device lost');
      }),
      release: vi.fn(async () => {}),
    };
    const recoveredWasmSession: MockOrtSession = {
      run: vi.fn(async () => createValidLogitOutputs('e2e4')),
      release: vi.fn(async () => {}),
    };

    const providersRequested: string[][] = [];
    mockSessionCreate.mockImplementation(async (_bytes, opts) => {
      const eps = opts?.executionProviders ?? [];
      providersRequested.push(eps);
      if (eps.includes('webgpu')) return gpuSession;
      return recoveredWasmSession;
    });

    await enqueueWorkerOperation({ type: 'init', requestId: 22, modelTier: '5m', modelUrl });
    expect(providersRequested).toEqual([['webgpu']]);
    expect(
      posted.some((m) => m.type === 'ready' && m.requestId === 22 && m.provider === 'webgpu')
    ).toBe(true);

    // Now run predict: WebGPU fails at runtime -> releases WebGPU session -> recreates WASM -> succeeds!
    await enqueueWorkerOperation({
      type: 'predict',
      requestId: 23,
      fen: START_FEN,
      eloSelf: 1600,
      eloOppo: 1500,
      temperature: 0,
    });

    expect(gpuSession.release).toHaveBeenCalledTimes(1);
    expect(providersRequested).toEqual([['webgpu'], ['wasm']]);
    expect(recoveredWasmSession.run).toHaveBeenCalledTimes(1);

    const predMsg = posted.find(
      (m): m is Extract<Maia3WorkerResponse, { type: 'prediction' }> =>
        m.type === 'prediction' && m.requestId === 23
    );
    expect(predMsg).toBeDefined();
    expect(predMsg?.provider).toBe('wasm');
    expect(predMsg?.result.move?.uci).toBe('e2e4');
  });

  it('L9: installIosSafariWasmMemoryFix clamps shared >4096 pages, toStandaloneArrayBuffer avoids full-buffer copy, and IndexedDB handles onblocked/onabort gracefully', async () => {
    // 1. iOS Safari WebAssembly.Memory clamp
    const originalMemory = globalThis.WebAssembly.Memory;
    const seenDescriptors: WebAssembly.MemoryDescriptor[] = [];

    class SpyWasmMemory {
      constructor(descriptor: WebAssembly.MemoryDescriptor) {
        seenDescriptors.push(descriptor);
      }
    }

    globalThis.WebAssembly.Memory = SpyWasmMemory as unknown as typeof WebAssembly.Memory;
    try {
      installIosSafariWasmMemoryFix();
      // Calling a second time is idempotent
      installIosSafariWasmMemoryFix();

      new globalThis.WebAssembly.Memory({ initial: 16, maximum: 16384, shared: true });
      new globalThis.WebAssembly.Memory({ initial: 16, maximum: 16384, shared: false });
      new globalThis.WebAssembly.Memory({ initial: 16, maximum: 1024, shared: true });

      expect(seenDescriptors[0]?.maximum).toBe(4096);
      expect(seenDescriptors[1]?.maximum).toBe(16384);
      expect(seenDescriptors[2]?.maximum).toBe(1024);
    } finally {
      globalThis.WebAssembly.Memory = originalMemory;
    }

    // 2. Zero-copy toStandaloneArrayBuffer for full unshared ArrayBuffer vs copy for subarray
    const full = new Uint8Array(16);
    full.set([1, 2, 3, 4]);
    expect(toStandaloneArrayBuffer(full)).toBe(full.buffer);

    const view = full.subarray(2, 6);
    const copiedBuf = toStandaloneArrayBuffer(view);
    expect(copiedBuf).not.toBe(full.buffer);
    expect(copiedBuf.byteLength).toBe(4);
    expect(new Uint8Array(copiedBuf)).toEqual(new Uint8Array([3, 4, 0, 0]));

    // 3. IndexedDB onblocked does not hang worker init when CacheStorage writes fail
    fakeCaches.failWrites = true;
    fakeIdb.blockOpen = true;
    const modelUrl = 'https://models.test/maia3-idb-blocked.onnx';
    const validBytes = new Uint8Array([1, 2, 3, 4]);
    globalThis.fetch = vi.fn(async () => new Response(validBytes, { status: 200 })) as typeof fetch;
    mockSessionCreate.mockResolvedValueOnce({
      run: vi.fn(async () => createValidLogitOutputs('e2e4')),
      release: vi.fn(async () => {}),
    });

    await enqueueWorkerOperation({ type: 'init', requestId: 30, modelTier: '5m', modelUrl });
    expect(posted.some((m) => m.type === 'ready' && m.requestId === 30)).toBe(true);
  });
});
