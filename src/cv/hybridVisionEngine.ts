import type {
  BoardCorners,
  BoardObservation,
  BoardOrientation,
  BoardVisionEngine,
  VisionFrameContext,
} from '../types/index.ts';
import { ClassicalDiffEngine, type ClassicalDiffEngineOptions } from './classicalDiffEngine.ts';
import {
  NeuralWasmEngine,
  type NeuralDownloadProgress,
  type NeuralWasmEngineOptions,
} from './neuralWasmEngine.ts';
import type { ImageDataLike } from './wakeOnMotion.ts';

export interface HybridVisionEngineOptions {
  /** Initial calibrated corners [a8, h8, h1, a1] in normalized [0..1] coords. */
  corners?: BoardCorners | null;
  /** Board orientation ('white' | 'black' at bottom of frame). Default: 'white'. */
  orientation?: BoardOrientation;
  /** Options forwarded to the ClassicalDiffEngine branch. */
  classical?: ClassicalDiffEngineOptions;
  /** Options forwarded to the NeuralWasmEngine (MobileNetV4 v5) branch. */
  neural?: NeuralWasmEngineOptions;
  /** Optional pre-constructed engines (useful for testing / dependency injection). */
  classicalEngine?: ClassicalDiffEngine;
  neuralEngine?: NeuralWasmEngine;
  /** Progress listener forwarded to the MobileNetV4 v5 download & compile lifecycle. */
  onProgress?: (progress: NeuralDownloadProgress) => void;
}

/** Longest time a covered-looking board may delay capturing a new BEFORE reference. */
const OCCLUDED_REFERENCE_MAX_HOLD_MS = 5000;

/**
 * Fused Hybrid Vision Engine: runs `ClassicalDiffEngine` (~2-4 ms, 0 MB, instant startup)
 * alongside `NeuralWasmEngine` (`chesscam-mobilenetv4-320-v5-cal-fp16.tflite`, 21.8 MB cached).
 *
 * - Immediately ready on startup via Classical Diff while MobileNetV4 v5 downloads/compiles
 *   in the background.
 * - Once MobileNetV4 v5 is ready, emits fused `BoardObservation`s containing BOTH `probs` (64x13)
 *   and `diffScores` (64) so `LegalMoveTracker` can veto neural hallucinations on untouched
 *   squares, self-heal lighting drift locally, and escalate disagreements cleanly to Hydrogen.
 * - If MobileNetV4 v5 fails to load (e.g. offline on first visit), degrades gracefully to
 *   Classical Diff without interrupting live camera tracking.
 */
export class HybridVisionEngine implements BoardVisionEngine {
  readonly id = 'hybrid-neural';
  readonly name = 'Hybrid (MobileNetV4 v5 + Classical Diff)';
  readonly description =
    'Default fused tracker: instant Classical Diff + on-device MobileNetV4-320 v5 LiteRT WASM (21.8 MB cached), backed by Cloud Vision.';
  readonly mode = 'hybrid' as const;

  private readonly classical: ClassicalDiffEngine;
  private readonly neural: NeuralWasmEngine;
  private ready = false;
  private neuralInitPromise: Promise<void> | null = null;
  private neuralError: string | null = null;
  private neuralDirty = true;
  private wasHandPresent = false;
  private lastNeuralDiffScores: Float32Array | null = null;

  constructor(options?: HybridVisionEngineOptions) {
    const corners = options?.corners ?? null;
    const orientation = options?.orientation ?? 'white';

    this.classical =
      options?.classicalEngine ??
      new ClassicalDiffEngine({
        corners,
        orientation,
        ...options?.classical,
      });

    this.neural =
      options?.neuralEngine ??
      new NeuralWasmEngine({
        corners,
        orientation,
        ...options?.neural,
        onProgress: options?.onProgress ?? options?.neural?.onProgress,
      });
  }

  onProgress(cb: (progress: NeuralDownloadProgress) => void): () => void {
    return this.neural.onProgress(cb);
  }

  getLoadProgress(): NeuralDownloadProgress {
    return this.neural.getLoadProgress();
  }

  isNeuralReady(): boolean {
    return this.neural.isReady();
  }

  getNeuralError(): string | null {
    return this.neuralError;
  }

  /**
   * Initialize Classical Diff synchronously so live tracking starts immediately,
   * and kick off MobileNetV4 v5 download/cache/compile in the background.
   */
  async init(): Promise<void> {
    if (!this.classical.isReady()) {
      await this.classical.init();
    }
    this.ready = true;
    this.neuralDirty = true;
    this.wasHandPresent = false;
    this.lowConfidenceCooldownUntilMs = 0;
    void this.startNeuralInit();
  }

  /**
   * Start (or await) MobileNetV4 v5 initialization in the background.
   * Rejects are captured into `neuralError` so the Classical Diff branch stays alive.
   */
  startNeuralInit(): Promise<void> {
    if (this.neural.isReady()) {
      this.neuralError = null;
      return Promise.resolve();
    }
    if (this.neuralInitPromise) {
      return this.neuralInitPromise;
    }

    this.neuralError = null;
    this.neuralInitPromise = this.neural
      .init()
      .then(() => {
        this.neuralError = null;
        this.neuralDirty = true;
      })
      .catch((err) => {
        this.neuralError = err instanceof Error ? err.message : String(err);
      })
      .finally(() => {
        this.neuralInitPromise = null;
      });

    return this.neuralInitPromise;
  }

  async retryNeuralInit(): Promise<void> {
    this.neuralError = null;
    this.neuralInitPromise = null;
    await this.startNeuralInit();
  }

  isReady(): boolean {
    return this.ready && this.classical.isReady();
  }

  async dispose(): Promise<void> {
    this.ready = false;
    this.neuralInitPromise = null;
    this.neuralDirty = true;
    this.wasHandPresent = false;
    this.lowConfidenceCooldownUntilMs = 0;
    this.lastNeuralDiffScores = null;
    this.classical.dispose();
    await this.neural.dispose();
  }

  setReferenceFrame(frame: ImageData, fen: string): void {
    this.classical.setReferenceFrame(frame, fen);
    this.neural.clearCachedProbs();
    this.neuralDirty = true;
    this.lowConfidenceCooldownUntilMs = 0;
    this.lastNeuralDiffScores = null;
  }

  setReferenceFrameLike(frame: ImageDataLike, fen: string): void {
    this.classical.setReferenceFrameLike(frame, fen);
    this.neural.clearCachedProbs();
    this.neuralDirty = true;
    this.lowConfidenceCooldownUntilMs = 0;
    this.lastNeuralDiffScores = null;
  }

  hasReferenceFrame(): boolean {
    return this.classical.hasReferenceFrame();
  }

  setCorners(corners: BoardCorners): void {
    this.classical.setCorners(corners);
    this.neural.setCorners(corners);
    this.neural.clearCachedProbs();
    this.neuralDirty = true;
    this.lowConfidenceCooldownUntilMs = 0;
    this.lastNeuralDiffScores = null;
  }

  getCorners(): BoardCorners | null {
    return this.classical.getCorners();
  }

  setOrientation(orientation: BoardOrientation): void {
    this.classical.setOrientation(orientation);
    this.neural.setOrientation(orientation);
    this.neural.clearCachedProbs();
    this.neuralDirty = true;
  }

  getOrientation(): BoardOrientation {
    return this.neural.getOrientation();
  }

  getClassicalEngine(): ClassicalDiffEngine {
    return this.classical;
  }

  getNeuralEngine(): NeuralWasmEngine {
    return this.neural;
  }

  private hasDiffScoresShifted(current: readonly number[] | null | undefined): boolean {
    if (!current || current.length !== 64) return false;
    if (!this.lastNeuralDiffScores) return true;
    for (let i = 0; i < 64; i++) {
      if (Math.abs((current[i] ?? 0) - this.lastNeuralDiffScores[i]) >= 0.15) {
        return true;
      }
    }
    return false;
  }

  private lowConfidenceCooldownUntilMs = 0;
  /**
   * Since when a new BEFORE reference has been refused because the board looks covered. Kept until
   * the next clear read, so a board the model never reads well is only held up once.
   */
  private occludedReferenceSinceMs: number | null = null;

  private isRefusingOccludedReference(nowMs: number): boolean {
    return (
      this.occludedReferenceSinceMs !== null &&
      nowMs - this.occludedReferenceSinceMs < OCCLUDED_REFERENCE_MAX_HOLD_MS
    );
  }

  async processFrame(imageData: ImageData, ctx: VisionFrameContext): Promise<BoardObservation> {
    return this.processFrameLike(imageData, ctx);
  }

  async processFrameLike(
    imageData: ImageDataLike,
    ctx: VisionFrameContext
  ): Promise<BoardObservation> {
    if (!this.ready) {
      await this.init();
    }

    // 1. Always run fast Classical Diff (~2-4ms) for physical change map & motion gate
    const classicalHadRef = this.classical.hasReferenceFrame();
    const classicalObs = await this.classical.processFrameLike(imageData, ctx);

    // Mark neural cache dirty whenever a hand or noticeable motion passes over the board
    // so MobileNetV4 re-reads immediately once the hand leaves (never serving stale pre-move probs).
    if (classicalObs.isHandPresent || classicalObs.motionScore >= 0.05 || ctx.captureReference) {
      this.neuralDirty = true;
    }

    if (classicalObs.isHandPresent) {
      this.wasHandPresent = true;
    }

    // 2. If MobileNetV4 v5 is not ready yet (downloading/compiling/error), hand is over board,
    //    or Classical Diff intentionally withheld diffScores (initial / settling frame before
    //    capturing a clean BEFORE reference), return immediately without running neural.
    if (!this.neural.isReady() || classicalObs.isHandPresent || classicalObs.diffScores === null) {
      return {
        ...classicalObs,
        probs: null,
        engineId: this.id,
      };
    }

    // Sync neural's Wake-on-Motion baseline when hand clears so its internal motion gate
    // doesn't stay desynchronized against an old pre-hand frame.
    if (this.wasHandPresent) {
      this.wasHandPresent = false;
      this.neural.syncMotionBaseline(imageData, ctx.corners ?? this.getCorners());
    }

    // 3. Force fresh neural inference on the first still frame after hand/motion or any
    //    meaningful shift in Classical Diff's 64-square map (handles fast moves too).
    const isStill = classicalObs.motionScore <= 0.1;
    const diffShifted = this.hasDiffScoresShifted(classicalObs.diffScores);
    if (diffShifted) {
      this.neuralDirty = true;
    }
    if (isStill && this.neuralDirty && ctx.timestamp >= this.lowConfidenceCooldownUntilMs) {
      this.neural.forceNextInference();
    }

    // 4. Run Wake-on-Motion-gated MobileNetV4 v5 neural inference and fuse both signals
    try {
      const neuralObs = await this.neural.processFrameLike(imageData, ctx);
      const isHandPresent = classicalObs.isHandPresent || neuralObs.isHandPresent;
      const motionScore = Math.max(classicalObs.motionScore, neuralObs.motionScore);
      const hasProbs = Boolean(neuralObs.probs && neuralObs.probs.length === 64);
      const isFreshNeural = hasProbs && neuralObs.isCached !== true;

      const lowNeuralConfidence = isFreshNeural && neuralObs.confidence < 0.35;

      if (isHandPresent) {
        this.wasHandPresent = true;
        this.neuralDirty = true;
        this.lowConfidenceCooldownUntilMs = 0;
      } else if (lowNeuralConfidence) {
        // MobileNetV4 failed to read a clear board (e.g. a motionless hand covering the board):
        // never keep a freshly captured BEFORE reference from this occluded frame, and throttle
        // retries so a motionless hovering hand cannot spin WASM back-to-back at 100% CPU.
        if (ctx.captureReference || !classicalHadRef) {
          this.occludedReferenceSinceMs ??= ctx.timestamp;
          if (this.isRefusingOccludedReference(ctx.timestamp)) {
            this.classical.clearReferenceFrame();
          }
        }
        this.neuralDirty = true;
        this.lowConfidenceCooldownUntilMs = ctx.timestamp + 450;
      } else if (
        !classicalHadRef &&
        ctx.timestamp < this.lowConfidenceCooldownUntilMs &&
        this.isRefusingOccludedReference(ctx.timestamp)
      ) {
        // Between throttled neural retries the cached read says nothing about this frame, and
        // Classical Diff has just captured the still-covered board again.
        this.classical.clearReferenceFrame();
        return { ...classicalObs, probs: null, diffScores: null, confidence: 0, engineId: this.id };
      } else if (isFreshNeural && motionScore <= 0.1) {
        this.occludedReferenceSinceMs = null;
        this.neuralDirty = false;
        this.lowConfidenceCooldownUntilMs = 0;
        if (classicalObs.diffScores && classicalObs.diffScores.length === 64) {
          this.lastNeuralDiffScores = Float32Array.from(classicalObs.diffScores);
        }
      }

      // Never fuse stale pre-move neural probs with post-move diffScores while neuralDirty is true
      const emitProbs = !isHandPresent && !this.neuralDirty && hasProbs;
      const suppressDiffScores = isHandPresent || lowNeuralConfidence;

      return {
        timestamp: ctx.timestamp,
        isHandPresent,
        motionScore,
        probs: emitProbs ? neuralObs.probs ?? null : null,
        diffScores: suppressDiffScores ? null : classicalObs.diffScores ?? null,
        perspectiveBleedDir: classicalObs.perspectiveBleedDir ?? null,
        detectedCorners: neuralObs.detectedCorners ?? classicalObs.detectedCorners,
        confidence: isHandPresent
          ? 0
          : lowNeuralConfidence
            ? Math.min(neuralObs.confidence, classicalObs.confidence)
            : emitProbs
              ? 0.65 * neuralObs.confidence + 0.35 * classicalObs.confidence
              : classicalObs.confidence,
        isCached: emitProbs ? Boolean(neuralObs.isCached) : undefined,
        rawGlobalDrift: classicalObs.rawGlobalDrift,
        latencyMs: classicalObs.latencyMs + neuralObs.latencyMs,
        engineId: this.id,
      };
    } catch {
      // Never crash the frame loop if a transient neural inference error occurs
      return {
        ...classicalObs,
        probs: null,
        engineId: this.id,
      };
    }
  }
}
