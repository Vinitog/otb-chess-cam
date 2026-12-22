import type {
  BoardCorners,
  BoardObservation,
  BoardOrientation,
  BoardVisionEngine,
  NormalizedPoint,
  SquareProbabilities,
  VisionFrameContext,
} from '../types/index.ts';
import {
  computeUprightPanelRotationDeg,
  fitBoardFromSquareCenters,
  isConvexQuad,
  rotateCorners180,
  unrotateNormalizedPoint,
  type BoardFitOptions,
  type BoardFitResult,
  type QuarterTurnDeg,
} from './homography.ts';
import {
  WakeOnMotionGate,
  type ImageDataLike,
  type WakeOnMotionConfig,
  type WakeOnMotionStats,
} from './wakeOnMotion.ts';

/** Verified pinned MIT-licensed ChessCam MobileNetV4-320 v5 FP16 LiteRT artifact (#11). */
export const CHESSCAM_MODEL_V5_URL =
  'https://huggingface.co/PBatch23888/chesscam-mobilenetv4/resolve/32f77664af84a98363d0b6e9988ebb3535fe59c2/chesscam-mobilenetv4-320-v5-cal-fp16.tflite';

export const CHESSCAM_MODEL_V5_SHA256 =
  '3cff3a3fb69d2143551b17987d9cfbed1716346e3dc3cbd4973644010e9adf3d';

export const CHESSCAM_MODEL_V5_SIZE_BYTES = 21_784_640;

/** Same-origin directory holding @litertjs/core@2.6.0 WASM + JS pthread assets. */
export const DEFAULT_LITERT_WASM_PATH = '/litert/2.6.0/';

export const NEURAL_INPUT_SIZE = 320;
const EXPECTED_PROBS_LEN = 64 * 13; // 832
const EXPECTED_POSITIONS_LEN = 64 * 3; // 192
const EXPECTED_CENTROIDS_LEN = 64 * 2; // 128

const CACHE_NAME = 'otb-chess-cam-models-v1';
const IDB_NAME = 'otb-chess-cam-models';
const IDB_STORE = 'weights';

export type NeuralLoadStage =
  | 'idle'
  | 'checking-cache'
  | 'downloading'
  | 'loading-wasm'
  | 'compiling'
  | 'ready'
  | 'error';

export interface NeuralDownloadProgress {
  stage: NeuralLoadStage;
  loadedBytes: number;
  totalBytes: number;
  /** 0..100 */
  percent: number;
  message: string;
  cached: boolean;
  threaded: boolean;
}

export interface ParsedNeuralOutputs {
  probs: SquareProbabilities;
  positions: Float32Array | null;
  centroids: Float32Array | null;
}

export interface NeuralInferenceRunner {
  init(onProgress?: (progress: NeuralDownloadProgress) => void): Promise<{ threaded: boolean }>;
  run(inputRgba320: Uint8Array): Promise<Float32Array[]>;
  dispose(): Promise<void> | void;
}

export interface NeuralWasmEngineOptions {
  /** Override model URL (defaults to pinned MIT chesscam-mobilenetv4-320-v5-cal-fp16.tflite). */
  modelUrl?: string;
  /** Same-origin path to @litertjs/core@2.6.0 WASM assets. Default: '/litert/2.6.0/'. */
  wasmBasePath?: string;
  /** Initial board orientation lock ('white' | 'black' at bottom of frame). Default: 'white'. */
  orientation?: BoardOrientation;
  /** Enforce orientation against 180-degree symmetric-endgame flips. Default: true. */
  lockOrientation?: boolean;
  /** Initial manual 4-corner fallback [a8, h8, h1, a1] in normalized [0..1] coords. */
  corners?: BoardCorners | null;
  /** Padding around known corners when loosely cropping input to 320x320. Default: 0.14. */
  cropPadding?: number;
  /** Wake-on-Motion stillness gate tuning. */
  wakeOnMotion?: Partial<WakeOnMotionConfig>;
  /** IRLS square-center homography fit tuning. */
  boardFit?: BoardFitOptions;
  /** Progress listener invoked during model cache check, download, WASM init, and compile. */
  onProgress?: (progress: NeuralDownloadProgress) => void;
  /** Optional custom runner for dependency injection in tests or Web Worker wrappers. */
  runner?: NeuralInferenceRunner;
}

export interface NeuralTelemetry {
  wakeOnMotion: WakeOnMotionStats;
  lastFit: BoardFitResult | null;
  loadProgress: NeuralDownloadProgress;
  threaded: boolean;
  orientation: BoardOrientation;
  usingCropFallback: boolean;
}

interface CropRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Resize an RGBA frame (or normalized sub-crop) directly to 320x320 uint8 NHWC RGBA
 * using bilinear interpolation, optionally applying a 90°/180°/270° clockwise upright
 * rotation so sideways portrait cameras present standing pieces to MobileNetV4.
 * No pixel normalization is applied because RGBANormalize is baked into the
 * chesscam-mobilenetv4 .tflite graph (#11).
 */
export function resizeRgbaTo320(
  imageData: ImageDataLike,
  crop?: CropRect | null,
  targetSize = NEURAL_INPUT_SIZE,
  rotationDeg: QuarterTurnDeg = 0
): Uint8Array {
  const { data: src, width, height } = imageData;
  const dst = new Uint8Array(targetSize * targetSize * 4);
  if (width <= 0 || height <= 0 || src.length < width * height * 4) {
    return dst;
  }

  const x0 = crop ? clamp01(crop.x0) * width : 0;
  const y0 = crop ? clamp01(crop.y0) * height : 0;
  const x1 = crop ? clamp01(crop.x1) * width : width;
  const y1 = crop ? clamp01(crop.y1) * height : height;
  const cropW = Math.max(1, x1 - x0);
  const cropH = Math.max(1, y1 - y0);
  const maxX = width - 1;
  const maxY = height - 1;

  let outIdx = 0;
  for (let y = 0; y < targetSize; y++) {
    const vRot = (y + 0.5) / targetSize;
    for (let x = 0; x < targetSize; x++) {
      const uRot = (x + 0.5) / targetSize;
      const [uSrc, vSrc] =
        rotationDeg === 0
          ? [uRot, vRot]
          : unrotateNormalizedPoint([uRot, vRot], rotationDeg);

      const sx = x0 + uSrc * cropW - 0.5;
      const sy = y0 + vSrc * cropH - 0.5;
      const cx = sx < 0 ? 0 : sx > maxX ? maxX : sx;
      const cy = sy < 0 ? 0 : sy > maxY ? maxY : sy;
      const ix0 = Math.floor(cx);
      const iy0 = Math.floor(cy);
      const ix1 = ix0 < maxX ? ix0 + 1 : maxX;
      const iy1 = iy0 < maxY ? iy0 + 1 : maxY;
      const fx = cx - ix0;
      const fy = cy - iy0;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const p00 = (iy0 * width + ix0) * 4;
      const p10 = (iy0 * width + ix1) * 4;
      const p01 = (iy1 * width + ix0) * 4;
      const p11 = (iy1 * width + ix1) * 4;

      dst[outIdx] = Math.round(
        w00 * src[p00] + w10 * src[p10] + w01 * src[p01] + w11 * src[p11]
      );
      dst[outIdx + 1] = Math.round(
        w00 * src[p00 + 1] + w10 * src[p10 + 1] + w01 * src[p01 + 1] + w11 * src[p11 + 1]
      );
      dst[outIdx + 2] = Math.round(
        w00 * src[p00 + 2] + w10 * src[p10 + 2] + w01 * src[p01 + 2] + w11 * src[p11 + 2]
      );
      dst[outIdx + 3] = 255;
      outIdx += 4;
    }
  }
  return dst;
}

/**
 * Select model output tensors strictly by flat length (NEVER by tensor index, per #11):
 * - 832 -> probs (64x13 calibrated softmax probabilities, FEN order a8..h1)
 * - 192 -> positions (64x3 [x, y, sigma] in [0, 1])
 * - 128 -> centroids (64x2 attention [x, y] in [0, 1])
 */
export function parseModelOutputs(
  tensors: readonly (Float32Array | readonly number[])[]
): ParsedNeuralOutputs {
  let rawProbs: Float32Array | readonly number[] | null = null;
  let positions: Float32Array | null = null;
  let centroids: Float32Array | null = null;

  for (const t of tensors) {
    if (t.length === EXPECTED_PROBS_LEN) {
      rawProbs = t;
    } else if (t.length === EXPECTED_POSITIONS_LEN) {
      positions = t instanceof Float32Array ? t : Float32Array.from(t);
    } else if (t.length === EXPECTED_CENTROIDS_LEN) {
      centroids = t instanceof Float32Array ? t : Float32Array.from(t);
    }
  }

  if (!rawProbs) {
    throw new Error(
      `Expected probs output tensor of flat length ${EXPECTED_PROBS_LEN}; received lengths [${tensors
        .map((t) => t.length)
        .join(', ')}]`
    );
  }

  const probs: SquareProbabilities = new Array(64);
  for (let sq = 0; sq < 64; sq++) {
    const row = new Array<number>(13);
    const base = sq * 13;
    let sum = 0;
    for (let c = 0; c < 13; c++) {
      const v = Math.max(0, Number(rawProbs[base + c]) || 0);
      row[c] = v;
      sum += v;
    }
    if (sum > 1e-6 && Math.abs(sum - 1) > 1e-3) {
      for (let c = 0; c < 13; c++) row[c] /= sum;
    }
    probs[sq] = row;
  }

  return { probs, positions, centroids };
}

/**
 * Check if the model's predicted rank-8 -> rank-1 axis is 180-degree inverted relative to
 * either the calibrated physical corners `[a8, h8, h1, a1]` (2D vector dot product, working
 * at ANY camera angle including sideways portrait/landscape mounts) or the locked vertical
 * camera orientation ('white' => rank 8 nearer top; 'black' => rank 8 nearer bottom).
 * If inverted, flips the 64 squares by 180 degrees and rotates corners accordingly.
 */
export function enforceBoardOrientation(
  probs: SquareProbabilities,
  positions: Float32Array | null,
  centroids: Float32Array | null,
  corners: BoardCorners | null,
  orientation: BoardOrientation,
  referenceCorners?: BoardCorners | null
): { probs: SquareProbabilities; corners: BoardCorners | null; flipped180: boolean } {
  let rank8X = 0;
  let rank8Y = 0;
  let rank1X = 0;
  let rank1Y = 0;
  let count = 0;

  if (positions && positions.length >= EXPECTED_POSITIONS_LEN) {
    for (let f = 0; f < 8; f++) {
      const x8 = positions[f * 3];
      const y8 = positions[f * 3 + 1];
      const x1 = positions[(56 + f) * 3];
      const y1 = positions[(56 + f) * 3 + 1];
      if (Number.isFinite(x8) && Number.isFinite(y8) && Number.isFinite(x1) && Number.isFinite(y1)) {
        rank8X += x8;
        rank8Y += y8;
        rank1X += x1;
        rank1Y += y1;
        count++;
      }
    }
  } else if (centroids && centroids.length >= EXPECTED_CENTROIDS_LEN) {
    for (let f = 0; f < 8; f++) {
      const x8 = centroids[f * 2];
      const y8 = centroids[f * 2 + 1];
      const x1 = centroids[(56 + f) * 2];
      const y1 = centroids[(56 + f) * 2 + 1];
      if (Number.isFinite(x8) && Number.isFinite(y8) && Number.isFinite(x1) && Number.isFinite(y1)) {
        rank8X += x8;
        rank8Y += y8;
        rank1X += x1;
        rank1Y += y1;
        count++;
      }
    }
  }

  if (count < 4) {
    return { probs, corners, flipped180: false };
  }

  rank8X /= count;
  rank8Y /= count;
  rank1X /= count;
  rank1Y /= count;

  let shouldFlip = false;
  if (referenceCorners && isConvexQuad(referenceCorners, 0.005)) {
    const expRank8X = 0.5 * (referenceCorners[0][0] + referenceCorners[1][0]);
    const expRank8Y = 0.5 * (referenceCorners[0][1] + referenceCorners[1][1]);
    const expRank1X = 0.5 * (referenceCorners[2][0] + referenceCorners[3][0]);
    const expRank1Y = 0.5 * (referenceCorners[2][1] + referenceCorners[3][1]);

    const predDx = rank1X - rank8X;
    const predDy = rank1Y - rank8Y;
    const expDx = expRank1X - expRank8X;
    const expDy = expRank1Y - expRank8Y;
    const predLen = Math.hypot(predDx, predDy);
    const expLen = Math.hypot(expDx, expDy);
    if (predLen >= 0.06 && expLen >= 0.06) {
      const cosSim = (predDx * expDx + predDy * expDy) / (predLen * expLen);
      shouldFlip = cosSim < -0.25;
    }
  } else {
    const dy = rank1Y - rank8Y; // positive when rank 8 is above rank 1 in the image
    // Only flip when vertical separation is unambiguous (ignore side-on edge case where |dy| < 0.06)
    shouldFlip =
      (orientation === 'white' && dy < -0.06) || (orientation === 'black' && dy > 0.06);
  }

  if (!shouldFlip) {
    return { probs, corners, flipped180: false };
  }

  const flippedProbs: SquareProbabilities = new Array(64);
  for (let i = 0; i < 64; i++) {
    flippedProbs[i] = probs[63 - i];
  }
  const flippedCorners = corners ? rotateCorners180(corners) : null;
  return { probs: flippedProbs, corners: flippedCorners, flipped180: true };
}

/* ============================================================================
 * Browser Model Caching (Cache Storage + IndexedDB fallback)
 * ========================================================================== */

function openModelIdb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    let settled = false;
    const finish = (db: IDBDatabase | null) => {
      if (settled) return;
      settled = true;
      resolve(db);
    };
    try {
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          db.createObjectStore(IDB_STORE);
        }
      };
      req.onsuccess = () => finish(req.result);
      req.onerror = () => finish(null);
      req.onblocked = () => finish(null);
    } catch {
      finish(null);
    }
  });
}

async function readFromIdb(key: string): Promise<Uint8Array | null> {
  const db = await openModelIdb();
  if (!db) return null;
  return new Promise((resolve) => {
    let settled = false;
    const finish = (value: Uint8Array | null) => {
      if (settled) return;
      settled = true;
      try {
        db.close();
      } catch {
        // Ignore close errors
      }
      resolve(value);
    };
    try {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => {
        const val = req.result;
        if (val instanceof ArrayBuffer) finish(new Uint8Array(val));
        else if (val instanceof Uint8Array) finish(val);
        else finish(null);
      };
      req.onerror = () => finish(null);
      tx.onerror = () => finish(null);
      tx.onabort = () => finish(null);
    } catch {
      finish(null);
    }
  });
}

async function writeToIdb(key: string, bytes: Uint8Array): Promise<void> {
  const db = await openModelIdb();
  if (!db) return;
  await new Promise<void>((resolve) => {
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
      const tx = db.transaction(IDB_STORE, 'readwrite');
      // Copy into plain ArrayBuffer for broad Safari IDB compatibility
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      tx.objectStore(IDB_STORE).put(copy.buffer, key);
      tx.oncomplete = finish;
      tx.onerror = finish;
      // Quota / commit-time failures fire ONLY `abort` (no `error`). Without this handler the
      // promise never settles and NeuralWasmEngine.init() hangs forever on iOS / private mode.
      tx.onabort = finish;
    } catch {
      finish();
    }
  });
}

async function readCachedModelBytes(url: string): Promise<Uint8Array | null> {
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      const match = await cache.match(url);
      if (match && match.ok) {
        return new Uint8Array(await match.arrayBuffer());
      }
    } catch {
      // Fall through to IndexedDB
    }
  }
  return readFromIdb(url);
}

async function writeCachedModelBytes(url: string, bytes: Uint8Array): Promise<void> {
  let storedInCacheApi = false;
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      await cache.put(
        url,
        new Response(copy.buffer, {
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(bytes.byteLength),
          },
        })
      );
      storedInCacheApi = true;
    } catch {
      // Fall back to IndexedDB
    }
  }
  if (!storedInCacheApi) {
    await writeToIdb(url, bytes);
  }
}

export async function clearNeuralModelCache(url = CHESSCAM_MODEL_V5_URL): Promise<void> {
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.delete(url);
    } catch {
      // Ignore cache delete failures
    }
  }
  const db = await openModelIdb();
  if (db) {
    await new Promise<void>((resolve) => {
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
        const tx = db.transaction(IDB_STORE, 'readwrite');
        tx.objectStore(IDB_STORE).delete(url);
        tx.oncomplete = finish;
        tx.onerror = finish;
        tx.onabort = finish;
      } catch {
        finish();
      }
    });
  }
}

/** Give up when no bytes arrive for this long (a slow but moving download may take minutes). */
const MODEL_FETCH_TIMEOUT_MS = 45_000;

/**
 * Verify downloaded or cached TFLite model bytes:
 * - Requires byteLength > 1024 and valid FlatBuffer 'TFL3' file identifier at bytes 4..7.
 * - For the default pinned ChessCam v5 artifact, strictly verifies SHA-256 via SubtleCrypto.
 */
export async function verifyModelBytes(
  bytes: Uint8Array,
  modelUrl: string,
  expectedSha256?: string
): Promise<void> {
  if (bytes.byteLength <= 1024) {
    throw new Error(`Neural model payload is too small (${bytes.byteLength} bytes)`);
  }
  // TFLite FlatBuffer magic identifier 'TFL3' at byte offsets 4..7
  if (
    bytes[4] !== 0x54 ||
    bytes[5] !== 0x46 ||
    bytes[6] !== 0x4c ||
    bytes[7] !== 0x33
  ) {
    throw new Error('Invalid TFLite model header: missing TFL3 magic identifier');
  }

  const targetHash =
    expectedSha256 ?? (modelUrl === CHESSCAM_MODEL_V5_URL ? CHESSCAM_MODEL_V5_SHA256 : undefined);
  if (targetHash) {
    if (typeof crypto !== 'undefined' && crypto.subtle) {
      const copy = new Uint8Array(bytes.byteLength);
      copy.set(bytes);
      const digest = await crypto.subtle.digest('SHA-256', copy.buffer);
      const hex = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join(
        ''
      );
      if (hex !== targetHash.toLowerCase()) {
        throw new Error(
          `Neural model SHA-256 mismatch (expected ${targetHash.toLowerCase()}, got ${hex})`
        );
      }
    } else if (
      modelUrl === CHESSCAM_MODEL_V5_URL &&
      bytes.byteLength !== CHESSCAM_MODEL_V5_SIZE_BYTES
    ) {
      throw new Error(
        `Neural model size mismatch (expected ${CHESSCAM_MODEL_V5_SIZE_BYTES} bytes, got ${bytes.byteLength})`
      );
    }
  }
}

async function fetchModelBytesWithProgress(
  url: string,
  onProgress?: (loadedBytes: number, totalBytes: number) => void,
  timeoutMs = MODEL_FETCH_TIMEOUT_MS
): Promise<Uint8Array> {
  const controller = new AbortController();
  let timedOut = false;
  const timeoutMessage = `Neural model download stalled for ${Math.round(timeoutMs / 1000)}s`;
  const startStallTimer = () =>
    setTimeout(() => {
      timedOut = true;
      controller.abort(new Error(timeoutMessage));
    }, timeoutMs);
  let timeoutId = startStallTimer();

  let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
  try {
    const response = await fetch(url, { mode: 'cors', signal: controller.signal });
    if (!response.ok) {
      throw new Error(`Failed to fetch neural model (${response.status} ${response.statusText})`);
    }

    const headerTotal = Number(response.headers.get('content-length') ?? '0');
    const totalBytes = headerTotal > 0 ? headerTotal : CHESSCAM_MODEL_V5_SIZE_BYTES;

    if (!response.body) {
      const buf = new Uint8Array(await response.arrayBuffer());
      onProgress?.(buf.byteLength, buf.byteLength);
      return buf;
    }

    reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        clearTimeout(timeoutId);
        timeoutId = startStallTimer();
        chunks.push(value);
        loaded += value.byteLength;
        onProgress?.(loaded, Math.max(totalBytes, loaded));
      }
    }

    const combined = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      combined.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return combined;
  } catch (err) {
    if (reader) {
      try {
        await reader.cancel();
      } catch {
        // Ignore stream cancel errors
      }
    }
    if (timedOut) {
      throw new Error(timeoutMessage);
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

/* ============================================================================
 * Default LiteRT.js 2.6.0 WASM Runner
 * ========================================================================== */

export class LiteRtWasmRunner implements NeuralInferenceRunner {
  private readonly modelUrl: string;
  private readonly wasmBasePath: string;
  private compiledModel: import('@litertjs/core').CompiledModel | null = null;
  private litertModule: typeof import('@litertjs/core') | null = null;
  private threaded = false;
  private disposed = false;
  private initGeneration = 0;
  private runQueue: Promise<unknown> = Promise.resolve();
  private inFlightRuns = 0;
  private pendingDeleteModel: import('@litertjs/core').CompiledModel | null = null;

  constructor(modelUrl: string, wasmBasePath: string) {
    this.modelUrl = modelUrl;
    this.wasmBasePath = wasmBasePath.endsWith('/') ? wasmBasePath : `${wasmBasePath}/`;
  }

  private assertInitAlive(gen: number): void {
    if (this.disposed || this.initGeneration !== gen) {
      throw new Error('LiteRT runner disposed during initialization');
    }
  }

  private async downloadAndVerify(
    emit: (p: NeuralDownloadProgress) => void,
    gen: number
  ): Promise<Uint8Array> {
    emit({
      stage: 'downloading',
      loadedBytes: 0,
      totalBytes: CHESSCAM_MODEL_V5_SIZE_BYTES,
      percent: 0,
      message: 'Downloading MobileNetV4-320 FP16 (21.8 MB)…',
      cached: false,
      threaded: false,
    });

    const bytes = await fetchModelBytesWithProgress(this.modelUrl, (loaded, total) => {
      const pct = total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 0;
      emit({
        stage: 'downloading',
        loadedBytes: loaded,
        totalBytes: total,
        percent: pct,
        message: `Downloading MobileNetV4-320 FP16 (${(loaded / 1_048_576).toFixed(1)} / ${(
          total / 1_048_576
        ).toFixed(1)} MB)…`,
        cached: false,
        threaded: false,
      });
    });
    this.assertInitAlive(gen);
    await verifyModelBytes(bytes, this.modelUrl);
    this.assertInitAlive(gen);
    return bytes;
  }

  async init(
    onProgress?: (progress: NeuralDownloadProgress) => void
  ): Promise<{ threaded: boolean }> {
    const gen = ++this.initGeneration;
    this.disposed = false;
    const emit = (p: NeuralDownloadProgress) => onProgress?.(p);

    emit({
      stage: 'checking-cache',
      loadedBytes: 0,
      totalBytes: CHESSCAM_MODEL_V5_SIZE_BYTES,
      percent: 0,
      message: 'Checking local cache for MobileNetV4 weights…',
      cached: false,
      threaded: false,
    });

    let modelBytes = await readCachedModelBytes(this.modelUrl);
    this.assertInitAlive(gen);
    let cached = Boolean(modelBytes);

    if (modelBytes) {
      try {
        await verifyModelBytes(modelBytes, this.modelUrl);
        this.assertInitAlive(gen);
      } catch {
        // Evict corrupt/tampered cached weights and fall through to fresh network download
        await clearNeuralModelCache(this.modelUrl);
        this.assertInitAlive(gen);
        modelBytes = null;
        cached = false;
      }
    }

    if (!modelBytes) {
      modelBytes = await this.downloadAndVerify(emit, gen);
      cached = false;
    }

    const canUseThreads =
      typeof globalThis !== 'undefined' &&
      Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated) &&
      typeof SharedArrayBuffer !== 'undefined';

    emit({
      stage: 'loading-wasm',
      loadedBytes: modelBytes.byteLength,
      totalBytes: modelBytes.byteLength,
      percent: 100,
      message: canUseThreads
        ? 'Initializing LiteRT.js WASM (multi-threaded)…'
        : 'Initializing LiteRT.js WASM (single-threaded fallback)…',
      cached,
      threaded: canUseThreads,
    });

    const litert = await import('@litertjs/core');
    this.assertInitAlive(gen);
    this.litertModule = litert;

    const existingPromise = litert.getGlobalLiteRtPromise();
    if (!existingPromise) {
      if (canUseThreads) {
        try {
          await litert.loadLiteRt(this.wasmBasePath, { threads: true });
          this.threaded = true;
        } catch {
          // Automatic single-threaded fallback if pthreads/COOP/COEP fail
          await litert.loadLiteRt(this.wasmBasePath, { threads: false });
          this.threaded = false;
        }
      } else {
        await litert.loadLiteRt(this.wasmBasePath, { threads: false });
        this.threaded = false;
      }
    } else {
      await existingPromise;
      this.threaded = canUseThreads;
    }
    this.assertInitAlive(gen);

    emit({
      stage: 'compiling',
      loadedBytes: modelBytes.byteLength,
      totalBytes: modelBytes.byteLength,
      percent: 100,
      message: 'Compiling MobileNetV4 LiteRT model…',
      cached,
      threaded: this.threaded,
    });

    let compiled: import('@litertjs/core').CompiledModel;
    try {
      compiled = await litert.loadAndCompile(modelBytes, { accelerator: 'wasm' });
    } catch (compileErr) {
      if (!cached) {
        throw compileErr;
      }
      // Cached bytes failed to compile -> evict corrupt cache entry and retry network download once
      await clearNeuralModelCache(this.modelUrl);
      this.assertInitAlive(gen);
      modelBytes = await this.downloadAndVerify(emit, gen);
      cached = false;

      emit({
        stage: 'compiling',
        loadedBytes: modelBytes.byteLength,
        totalBytes: modelBytes.byteLength,
        percent: 100,
        message: 'Compiling freshly downloaded MobileNetV4 LiteRT model…',
        cached: false,
        threaded: this.threaded,
      });
      compiled = await litert.loadAndCompile(modelBytes, { accelerator: 'wasm' });
    }

    if (this.disposed || this.initGeneration !== gen) {
      if (!compiled.deleted) {
        compiled.delete();
      }
      throw new Error('LiteRT runner disposed during initialization');
    }

    if (this.compiledModel && !this.compiledModel.deleted) {
      if (this.inFlightRuns > 0) {
        this.pendingDeleteModel = this.compiledModel;
      } else {
        this.compiledModel.delete();
      }
    }
    this.compiledModel = compiled;

    // Cache bytes ONLY after verification AND loadAndCompile succeed. Persisting is best-effort
    // and must never gate readiness: the model is already compiled in memory, and a slow or
    // wedged storage backend (quota prompts, iOS private mode) would otherwise stall init().
    if (!cached) {
      void writeCachedModelBytes(this.modelUrl, modelBytes).catch(() => {
        // Non-fatal: storage quota errors should not break an already compiled model
      });
    }

    emit({
      stage: 'ready',
      loadedBytes: modelBytes.byteLength,
      totalBytes: modelBytes.byteLength,
      percent: 100,
      message: this.threaded
        ? 'Neural engine ready (LiteRT WASM multi-threaded).'
        : 'Neural engine ready (LiteRT WASM single-threaded).',
      cached,
      threaded: this.threaded,
    });

    return { threaded: this.threaded };
  }

  run(inputRgba320: Uint8Array): Promise<Float32Array[]> {
    const execute = async (): Promise<Float32Array[]> => {
      if (this.disposed || !this.compiledModel || !this.litertModule) {
        throw new Error('LiteRT model not initialized; call init() first');
      }
      const model = this.compiledModel;
      const { Tensor } = this.litertModule;
      this.inFlightRuns++;
      const inputTensor = new Tensor(inputRgba320, [1, NEURAL_INPUT_SIZE, NEURAL_INPUT_SIZE, 4]);
      let outputTensors: import('@litertjs/core').Tensor[] = [];
      try {
        outputTensors = await model.run(inputTensor);
        return outputTensors.map((t) => {
          const arr = t.toTypedArray();
          if (arr instanceof Float32Array) {
            return new Float32Array(arr);
          }
          const out = new Float32Array(arr.length);
          for (let i = 0; i < arr.length; i++) {
            out[i] = Number(arr[i]);
          }
          return out;
        });
      } finally {
        inputTensor.delete();
        for (const out of outputTensors) {
          out.delete();
        }
        this.inFlightRuns--;
        if (this.pendingDeleteModel && this.inFlightRuns === 0) {
          const toDelete = this.pendingDeleteModel;
          this.pendingDeleteModel = null;
          if (!toDelete.deleted) {
            toDelete.delete();
          }
        }
      }
    };

    const next = this.runQueue.then(execute, execute);
    this.runQueue = next.then(
      () => undefined,
      () => undefined
    );
    return next;
  }

  dispose(): void {
    this.disposed = true;
    this.initGeneration++;
    const model = this.compiledModel;
    this.compiledModel = null;
    if (model && !model.deleted) {
      if (this.inFlightRuns > 0) {
        this.pendingDeleteModel = model;
      } else {
        model.delete();
      }
    }
  }
}

/* ============================================================================
 * NeuralWasmEngine
 * ========================================================================== */

/**
 * On-device neural square-query engine running MIT-licensed `chesscam-mobilenetv4-320-v5-cal-fp16.tflite`
 * via `@litertjs/core@2.6.0` WASM with:
 * - Same-origin `/litert/2.6.0/` WASM assets & automatic single-threaded fallback
 * - Local Cache Storage / IndexedDB caching with streaming download progress
 * - Wake-on-Motion stillness gate (skips ~85-90% of static frames, returning cached probs)
 * - Strict output tensor selection by flat length (`832 -> probs`, `192 -> positions`, `128 -> centroids`)
 * - IRLS square-center homography auto-corner detection (`inliers >= 40`, `medianSigma <= 0.6`)
 * - Orientation lock (`white` / `black` bottom) + loose 4-corner crop fallback
 */
export class NeuralWasmEngine implements BoardVisionEngine {
  readonly id = 'neural-wasm';
  readonly name = 'Browser Neural (MobileNetV4 LiteRT)';
  readonly description =
    'On-device MobileNetV4-320 FP16 square-query model via LiteRT.js WASM (21.8 MB MIT weights, cached locally).';
  readonly mode = 'probabilistic' as const;

  private readonly modelUrl: string;
  private readonly wasmBasePath: string;
  private readonly cropPadding: number;
  private readonly lockOrientation: boolean;
  private readonly boardFitOptions: BoardFitOptions;
  private readonly wakeOnMotion: WakeOnMotionGate;
  private readonly runner: NeuralInferenceRunner;
  private readonly progressListeners = new Set<(progress: NeuralDownloadProgress) => void>();

  private ready = false;
  private disposed = false;
  private initGeneration = 0;
  private initPromise: Promise<void> | null = null;
  private threaded = false;
  private orientation: BoardOrientation;
  private manualCorners: BoardCorners | null;
  private lastDetectedCorners: BoardCorners | null = null;
  private lastProbs: SquareProbabilities | null = null;
  private lastConfidence = 0;
  private lastFit: BoardFitResult | null = null;
  private consecutiveCropMisses = 0;
  private fullFrameFallbackCount = 0;

  private loadProgress: NeuralDownloadProgress = {
    stage: 'idle',
    loadedBytes: 0,
    totalBytes: CHESSCAM_MODEL_V5_SIZE_BYTES,
    percent: 0,
    message: 'Not loaded',
    cached: false,
    threaded: false,
  };

  constructor(options?: NeuralWasmEngineOptions) {
    this.modelUrl = options?.modelUrl ?? CHESSCAM_MODEL_V5_URL;
    this.wasmBasePath = options?.wasmBasePath ?? DEFAULT_LITERT_WASM_PATH;
    this.orientation = options?.orientation ?? 'white';
    this.lockOrientation = options?.lockOrientation ?? true;
    this.manualCorners = options?.corners ?? null;
    this.cropPadding = options?.cropPadding ?? 0.14;
    this.boardFitOptions = options?.boardFit ?? {};
    this.wakeOnMotion = new WakeOnMotionGate(options?.wakeOnMotion);
    this.runner = options?.runner ?? new LiteRtWasmRunner(this.modelUrl, this.wasmBasePath);
    if (options?.onProgress) {
      this.progressListeners.add(options.onProgress);
    }
  }

  onProgress(cb: (progress: NeuralDownloadProgress) => void): () => void {
    this.progressListeners.add(cb);
    cb(this.loadProgress);
    return () => {
      this.progressListeners.delete(cb);
    };
  }

  private emitProgress(progress: NeuralDownloadProgress): void {
    this.loadProgress = progress;
    for (const cb of this.progressListeners) {
      cb(progress);
    }
  }

  async init(): Promise<void> {
    if (this.ready && !this.disposed) return;
    if (this.initPromise) return this.initPromise;

    const gen = ++this.initGeneration;
    this.disposed = false;

    const task = (async () => {
      try {
        const { threaded } = await this.runner.init((p) => {
          if (!this.disposed && this.initGeneration === gen) {
            this.emitProgress(p);
          }
        });
        if (this.disposed || this.initGeneration !== gen) {
          await this.runner.dispose();
          return;
        }
        this.threaded = threaded;
        this.ready = true;
      } catch (err) {
        if (this.disposed || this.initGeneration !== gen) {
          return;
        }
        const message = err instanceof Error ? err.message : String(err);
        this.emitProgress({
          ...this.loadProgress,
          stage: 'error',
          message,
        });
        if (this.initGeneration === gen) {
          this.initPromise = null;
        }
        throw err;
      }
    })();

    this.initPromise = task;
    return task;
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    this.initGeneration++;
    this.ready = false;
    this.initPromise = null;
    this.lastProbs = null;
    this.lastConfidence = 0;
    this.lastFit = null;
    this.lastDetectedCorners = null;
    this.consecutiveCropMisses = 0;
    this.fullFrameFallbackCount = 0;
    this.wakeOnMotion.reset();
    await this.runner.dispose();
  }

  isReady(): boolean {
    return this.ready && !this.disposed;
  }

  setCorners(corners: BoardCorners): void {
    if (!isConvexQuad(corners)) {
      throw new Error('Invalid board corners: quadrilateral must be convex');
    }
    this.manualCorners = corners;
    this.consecutiveCropMisses = 0;
    this.fullFrameFallbackCount = 0;
    this.wakeOnMotion.forceNextInference();
  }

  clearManualCorners(): void {
    this.manualCorners = null;
    this.consecutiveCropMisses = 0;
    this.fullFrameFallbackCount = 0;
    this.wakeOnMotion.forceNextInference();
  }

  setOrientation(orientation: BoardOrientation): void {
    if (this.orientation !== orientation) {
      this.orientation = orientation;
      this.wakeOnMotion.forceNextInference();
    }
  }

  /** Force neural inference on the next clean frame (bypasses static cache). */
  forceNextInference(): void {
    this.wakeOnMotion.forceNextInference();
  }

  /** Clear cached neural probabilities (e.g. when reference frame resets in HybridVisionEngine). */
  clearCachedProbs(): void {
    this.lastProbs = null;
    this.lastConfidence = 0;
  }

  /** Re-anchor internal Wake-on-Motion baseline (e.g. when hand clears in HybridVisionEngine). */
  syncMotionBaseline(imageData: ImageDataLike, corners?: BoardCorners | null): void {
    this.wakeOnMotion.updateBaseline(
      imageData,
      corners ?? this.manualCorners ?? this.lastDetectedCorners
    );
  }

  getOrientation(): BoardOrientation {
    return this.orientation;
  }

  getLoadProgress(): NeuralDownloadProgress {
    return { ...this.loadProgress };
  }

  getWakeOnMotionStats(): WakeOnMotionStats {
    return this.wakeOnMotion.getStats();
  }

  getTelemetry(): NeuralTelemetry {
    return {
      wakeOnMotion: this.wakeOnMotion.getStats(),
      lastFit: this.lastFit,
      loadProgress: this.getLoadProgress(),
      threaded: this.threaded,
      orientation: this.orientation,
      usingCropFallback: this.manualCorners !== null,
    };
  }

  private computeLooseCrop(corners: BoardCorners | null): CropRect | null {
    if (!corners || !isConvexQuad(corners)) return null;
    let minX = 1;
    let minY = 1;
    let maxX = 0;
    let maxY = 0;
    for (const [x, y] of corners) {
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
    const w = maxX - minX;
    const h = maxY - minY;
    if (w < 0.12 || h < 0.12) return null;
    const padX = Math.max(this.cropPadding * w, 0.04);
    const padY = Math.max(this.cropPadding * h, 0.04);
    const rect: CropRect = {
      x0: clamp01(minX - padX),
      y0: clamp01(minY - padY),
      x1: clamp01(maxX + padX),
      y1: clamp01(maxY + padY),
    };
    // If loose crop is nearly the whole frame, skip cropping overhead
    if (rect.x0 <= 0.02 && rect.y0 <= 0.02 && rect.x1 >= 0.98 && rect.y1 >= 0.98) {
      return null;
    }
    return rect;
  }

  private mapCropPointToFullFrame(
    pt: NormalizedPoint,
    crop: CropRect | null,
    rotDeg: QuarterTurnDeg
  ): NormalizedPoint {
    const [ux, uy] = rotDeg === 0 ? pt : unrotateNormalizedPoint(pt, rotDeg);
    if (!crop) return [ux, uy];
    const cw = crop.x1 - crop.x0;
    const ch = crop.y1 - crop.y0;
    return [crop.x0 + ux * cw, crop.y0 + uy * ch];
  }

  private mapCropCornersToFullFrame(
    corners: BoardCorners,
    crop: CropRect | null,
    rotDeg: QuarterTurnDeg = 0
  ): BoardCorners {
    if (!crop && rotDeg === 0) return corners;
    return corners.map((pt) => this.mapCropPointToFullFrame(pt, crop, rotDeg)) as BoardCorners;
  }

  private mapCropPositionsToFullFrame(
    positions: Float32Array | null,
    crop: CropRect | null,
    rotDeg: QuarterTurnDeg
  ): Float32Array | null {
    if (!positions || (!crop && rotDeg === 0)) return positions;
    const out = new Float32Array(positions.length);
    for (let i = 0; i < 64 && i * 3 + 2 < positions.length; i++) {
      const [fx, fy] = this.mapCropPointToFullFrame(
        [positions[i * 3], positions[i * 3 + 1]],
        crop,
        rotDeg
      );
      out[i * 3] = fx;
      out[i * 3 + 1] = fy;
      out[i * 3 + 2] = positions[i * 3 + 2];
    }
    return out;
  }

  private mapCropCentroidsToFullFrame(
    centroids: Float32Array | null,
    crop: CropRect | null,
    rotDeg: QuarterTurnDeg
  ): Float32Array | null {
    if (!centroids || (!crop && rotDeg === 0)) return centroids;
    const out = new Float32Array(centroids.length);
    for (let i = 0; i < 64 && i * 2 + 1 < centroids.length; i++) {
      const [fx, fy] = this.mapCropPointToFullFrame(
        [centroids[i * 2], centroids[i * 2 + 1]],
        crop,
        rotDeg
      );
      out[i * 2] = fx;
      out[i * 2 + 1] = fy;
    }
    return out;
  }

  async processFrame(imageData: ImageData, ctx: VisionFrameContext): Promise<BoardObservation> {
    return this.processFrameLike(imageData, ctx);
  }

  /** Accepts either browser ImageData or plain ImageDataLike. */
  async processFrameLike(
    imageData: ImageDataLike,
    ctx: VisionFrameContext
  ): Promise<BoardObservation> {
    const start = performance.now();
    if (!this.ready) {
      await this.init();
    }
    if (this.disposed) {
      throw new Error('NeuralWasmEngine has been disposed');
    }

    const activeOrientation: BoardOrientation =
      this.orientation ?? (ctx.playerColor === 'b' ? 'black' : 'white');
    const calibratedCorners = ctx.corners ?? this.manualCorners ?? null;
    const roiCorners = calibratedCorners ?? this.lastDetectedCorners;

    // 1. Cheap Wake-on-Motion stillness gate
    const gate = this.wakeOnMotion.evaluate(imageData, ctx.timestamp, roiCorners);

    if (gate.isHandPresent) {
      return {
        timestamp: ctx.timestamp,
        isHandPresent: true,
        motionScore: gate.motionScore,
        probs: null,
        detectedCorners: this.lastDetectedCorners,
        confidence: 0,
        isCached: false,
        latencyMs: performance.now() - start,
        engineId: this.id,
      };
    }

    // 2. Skip neural compute when board is static and we already have cached probs
    if (!gate.shouldRunInference && this.lastProbs) {
      return {
        timestamp: ctx.timestamp,
        isHandPresent: false,
        motionScore: gate.motionScore,
        probs: this.lastProbs,
        detectedCorners: this.lastDetectedCorners,
        confidence: this.lastConfidence,
        isCached: true,
        latencyMs: performance.now() - start,
        engineId: this.id,
      };
    }

    // 3. Prepare 320x320 uint8 RGBA tensor.
    //    Compute upright rotation independently of tight-crop fallback so sideways cameras never
    //    lose upright orientation, and periodically retry cropped mode every 10 fallback frames.
    let useTightCrop = this.consecutiveCropMisses < 2;
    if (!useTightCrop && roiCorners) {
      this.fullFrameFallbackCount++;
      if (this.fullFrameFallbackCount >= 10) {
        useTightCrop = true;
        this.fullFrameFallbackCount = 0;
      }
    } else {
      this.fullFrameFallbackCount = 0;
    }
    const cropSource = useTightCrop ? roiCorners : null;
    const crop = this.computeLooseCrop(cropSource);
    const rotationSource = calibratedCorners ?? roiCorners;
    const rotDeg: QuarterTurnDeg = rotationSource
      ? computeUprightPanelRotationDeg(rotationSource, imageData.width, imageData.height)
      : 0;
    const inputRgba = resizeRgbaTo320(imageData, crop, NEURAL_INPUT_SIZE, rotDeg);

    // 4. Execute neural inference & select outputs strictly by flat length
    const rawOutputs = await this.runner.run(inputRgba);
    if (this.disposed) {
      throw new Error('NeuralWasmEngine disposed during inference');
    }
    const parsed = parseModelOutputs(rawOutputs);

    // 5. Fit board outer corners via IRLS square-center homography & map back to full-frame space
    let detectedCorners: BoardCorners | null = null;
    if (parsed.positions) {
      const fit = fitBoardFromSquareCenters(parsed.positions, this.boardFitOptions);
      this.lastFit = fit;
      if (fit.valid && fit.corners) {
        detectedCorners = this.mapCropCornersToFullFrame(fit.corners, crop, rotDeg);
        this.consecutiveCropMisses = 0;
        this.fullFrameFallbackCount = 0;
      } else if (crop) {
        this.consecutiveCropMisses++;
      }
    }

    const fullPositions = this.mapCropPositionsToFullFrame(parsed.positions, crop, rotDeg);
    const fullCentroids = this.mapCropCentroidsToFullFrame(parsed.centroids, crop, rotDeg);

    // 6. Enforce locked orientation (aligns 2D rank8->rank1 axis with calibrated corners when
    //    available, or falls back to vertical orientation lock to prevent 180° endgame flips)
    let probs = parsed.probs;
    if (this.lockOrientation) {
      const oriented = enforceBoardOrientation(
        probs,
        fullPositions,
        fullCentroids,
        detectedCorners,
        activeOrientation,
        calibratedCorners
      );
      probs = oriented.probs;
      detectedCorners = oriented.corners;
    }

    if (detectedCorners) {
      const firstLock = this.lastDetectedCorners === null && this.manualCorners === null;
      this.lastDetectedCorners = detectedCorners;
      if (firstLock) {
        this.wakeOnMotion.updateBaseline(imageData, detectedCorners);
      }
    }

    // Compute overall confidence from mean max-class probability & board fit inlier ratio.
    // Penalize confidence strongly when positions were predicted but geometric fit failed.
    let maxProbSum = 0;
    for (let sq = 0; sq < 64; sq++) {
      let bestP = 0;
      const row = probs[sq];
      for (let c = 0; c < 13; c++) {
        if (row[c] > bestP) bestP = row[c];
      }
      maxProbSum += bestP;
    }
    const meanMaxProb = maxProbSum / 64;
    const fitBoost = this.lastFit
      ? this.lastFit.valid
        ? 0.5 + 0.5 * (this.lastFit.inliers / 64)
        : 0.2 + 0.3 * (this.lastFit.inliers / 64)
      : 0.85;
    const confidence = clamp01(meanMaxProb * fitBoost);

    // Do not overwrite cached lastProbs with a garbage read from a failed low-inlier board fit
    const minInliersForCache = Math.max(16, Math.floor((this.boardFitOptions.minInliers ?? 40) * 0.5));
    const isLowInlierInvalidFit =
      this.lastFit !== null && !this.lastFit.valid && this.lastFit.inliers < minInliersForCache;
    if (!isLowInlierInvalidFit) {
      this.lastProbs = probs;
      this.lastConfidence = confidence;
    }

    return {
      timestamp: ctx.timestamp,
      isHandPresent: false,
      motionScore: gate.motionScore,
      probs,
      detectedCorners: detectedCorners ?? this.manualCorners ?? this.lastDetectedCorners,
      confidence,
      isCached: false,
      latencyMs: performance.now() - start,
      engineId: this.id,
    };
  }
}
