import { Chess } from 'chess.js';
import {
  PieceClassIndex,
  type BoardCorners,
  type BoardObservation,
  type BoardOrientation,
  type BoardVisionEngine,
  type MoveDetail,
  type NormalizedPoint,
  type PieceClassId,
  type PlayerColor,
  type SyncPhase,
} from '../types/index.ts';
import {
  applyHomography,
  computeHomography,
  inferOrientationFromCorners,
  rotateCorners180,
  type Point2D,
} from '../cv/homography.ts';
import { ClassicalDiffEngine } from '../cv/classicalDiffEngine.ts';
import { HybridVisionEngine } from '../cv/hybridVisionEngine.ts';
import { NeuralWasmEngine } from '../cv/neuralWasmEngine.ts';
import { fenToBoardClasses, STARTING_FEN } from '../core/legalMoveTracker.ts';

export interface CameraDeviceOption {
  deviceId: string;
  label: string;
}

export interface CameraZoomState {
  supported: boolean;
  min: number;
  max: number;
  step: number;
  value: number;
}

export const DEFAULT_CAMERA_ZOOM: CameraZoomState = {
  supported: false,
  min: 1,
  max: 1,
  step: 0.1,
  value: 1,
};

/**
 * Inspect optical/digital zoom range exposed by the active video track (including 0.5x/0.7x ultra-wide on supported phones).
 */
export function readTrackZoomCapabilities(stream: MediaStream | null | undefined): CameraZoomState {
  if (!stream) return { ...DEFAULT_CAMERA_ZOOM };
  const track = stream.getVideoTracks()[0];
  if (!track || typeof track.getCapabilities !== 'function') {
    return { ...DEFAULT_CAMERA_ZOOM };
  }
  try {
    const caps = track.getCapabilities() as MediaTrackCapabilities & {
      zoom?: { min?: number; max?: number; step?: number };
    };
    const z = caps?.zoom;
    if (
      !z ||
      typeof z.min !== 'number' ||
      typeof z.max !== 'number' ||
      !Number.isFinite(z.min) ||
      !Number.isFinite(z.max) ||
      z.max <= z.min + 0.01
    ) {
      return { ...DEFAULT_CAMERA_ZOOM };
    }
    const settings = (typeof track.getSettings === 'function' ? track.getSettings() : {}) as MediaTrackSettings & {
      zoom?: number;
    };
    const current =
      typeof settings.zoom === 'number' && Number.isFinite(settings.zoom)
        ? Math.min(z.max, Math.max(z.min, settings.zoom))
        : Math.min(z.max, Math.max(z.min, 1));
    const step = typeof z.step === 'number' && z.step > 0 ? z.step : 0.1;
    return {
      supported: true,
      min: Number(z.min.toFixed(2)),
      max: Number(z.max.toFixed(2)),
      step,
      value: Number(current.toFixed(2)),
    };
  } catch {
    return { ...DEFAULT_CAMERA_ZOOM };
  }
}

/**
 * Apply a requested zoom factor on the active MediaStreamTrack (clamped to hardware [min, max]).
 */
export async function applyTrackZoom(
  stream: MediaStream | null | undefined,
  requestedZoom: number
): Promise<CameraZoomState> {
  const caps = readTrackZoomCapabilities(stream);
  if (!stream || !caps.supported) return caps;
  const track = stream.getVideoTracks()[0];
  if (!track || typeof track.applyConstraints !== 'function') return caps;

  const clamped = Math.min(caps.max, Math.max(caps.min, requestedZoom));
  const snapped =
    caps.step > 0
      ? Math.min(
          caps.max,
          Math.max(caps.min, Math.round((clamped - caps.min) / caps.step) * caps.step + caps.min)
        )
      : clamped;

  try {
    await track.applyConstraints({
      advanced: [{ zoom: snapped } as MediaTrackConstraintSet],
    });
  } catch {
    // Fallback for browsers expecting top-level zoom constraint
    await track.applyConstraints({ zoom: snapped } as MediaTrackConstraints);
  }

  return {
    ...caps,
    value: Number(snapped.toFixed(2)),
  };
}

/**
 * Locate a dedicated Ultra-Wide rear camera device when a phone exposes 0.5x/0.7x as a separate lens
 * rather than via track zoom capabilities.
 */
export function findUltraWideCameraDevice(
  devices: readonly CameraDeviceOption[]
): CameraDeviceOption | null {
  for (const dev of devices) {
    if (/ultra[\s-]*wide|0\.[567]x?/i.test(dev.label)) {
      return dev;
    }
  }
  return null;
}

/**
 * Compute clean quick-tap zoom preset buttons for the hardware zoom range (e.g. [0.7, 1, 1.5, 2]).
 */
export function buildZoomPresets(zoom: CameraZoomState): number[] {
  if (!zoom.supported) return [];
  const candidates: number[] = [];
  if (zoom.min < 0.95) {
    candidates.push(Number(zoom.min.toFixed(1)));
    if (zoom.min <= 0.65 && zoom.max >= 0.7) {
      candidates.push(0.7);
    }
  }
  if (zoom.min <= 1 && zoom.max >= 1) candidates.push(1);
  if (zoom.max >= 1.5) candidates.push(1.5);
  if (zoom.max >= 2) candidates.push(2);

  // Deduplicate closely spaced values
  const unique: number[] = [];
  for (const val of candidates) {
    const clamped = Number(Math.min(zoom.max, Math.max(zoom.min, val)).toFixed(2));
    if (!unique.some((u) => Math.abs(u - clamped) < 0.08)) {
      unique.push(clamped);
    }
  }
  return unique;
}

export interface RequestCameraOptions {
  deviceId?: string | null;
  facingMode?: 'environment' | 'user';
  width?: number;
  height?: number;
  frameRate?: number;
}

/**
 * CRITICAL camera-switch fix (per Pbatch/ChessCam#159):
 * Always stop all active MediaStreamTracks BEFORE requesting a new camera lens/device
 * to prevent 10-second mobile hardware lockups and black frames.
 */
export function stopMediaStreamTracks(stream: MediaStream | null | undefined): void {
  if (!stream) return;
  const tracks = stream.getTracks();
  for (const track of tracks) {
    try {
      track.stop();
    } catch {
      // Ignore already-stopped track errors
    }
  }
}

/**
 * Invoke `onEnded` (at most once) when any video track of `stream` ends on its own —
 * e.g. the OS reclaims the camera on backgrounding / incoming call, or a USB camera is
 * unplugged. Without this the capture <video> keeps its last frame and the vision loop
 * silently processes a frozen picture. Returns an unsubscribe function; call it BEFORE
 * deliberately stopping the tracks (track.stop() does not fire `ended`, but be explicit).
 */
export function watchStreamEnded(
  stream: MediaStream | null | undefined,
  onEnded: (track: MediaStreamTrack) => void
): () => void {
  const tracks = stream?.getVideoTracks?.() ?? [];
  if (tracks.length === 0) return () => {};
  let fired = false;
  let active = true;
  const cleanups: Array<() => void> = [];
  const detachListeners = () => {
    while (cleanups.length > 0) cleanups.pop()!();
  };
  const unsubscribe = () => {
    active = false;
    detachListeners();
  };
  for (const track of tracks) {
    const handler = () => {
      if (fired || !active) return;
      fired = true;
      detachListeners();
      onEnded(track);
    };
    track.addEventListener('ended', handler);
    cleanups.push(() => track.removeEventListener('ended', handler));
  }
  // A track may already be dead by the time we subscribe (ended fires only once).
  const alreadyEnded = tracks.find((t) => t.readyState === 'ended');
  if (alreadyEnded) {
    fired = true;
    detachListeners();
    queueMicrotask(() => {
      if (active) onEnded(alreadyEnded);
    });
  }
  return unsubscribe;
}

/**
 * Safely enumerate available video input devices.
 */
export async function enumerateVideoDevices(): Promise<CameraDeviceOption[]> {
  if (typeof navigator === 'undefined' || !navigator.mediaDevices?.enumerateDevices) {
    return [];
  }
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cameras = devices.filter((d) => d.kind === 'videoinput');
    return cameras.map((cam, idx) => ({
      deviceId: cam.deviceId,
      label: cam.label || `Camera ${idx + 1}`,
    }));
  } catch {
    return [];
  }
}

/**
 * Safely check whether browser camera permission is already `'granted'` without prompting.
 * Never throws on Safari, Firefox, or environments lacking `navigator.permissions.query`.
 */
export async function checkCameraPermissionGranted(): Promise<boolean> {
  if (
    typeof navigator === 'undefined' ||
    !navigator.permissions ||
    typeof navigator.permissions.query !== 'function'
  ) {
    return false;
  }
  try {
    const status = await navigator.permissions.query({ name: 'camera' as PermissionName });
    return status?.state === 'granted';
  } catch {
    return false;
  }
}

/**
 * Request a 720p @ ~15 FPS camera stream after stopping any previous stream's tracks.
 */
export async function requestCameraStream(
  previousStream: MediaStream | null | undefined,
  options: RequestCameraOptions = {}
): Promise<MediaStream> {
  stopMediaStreamTracks(previousStream);

  if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
    throw new Error('Camera access (getUserMedia) is unavailable in this browser context.');
  }

  const maxW = Math.min(1280, options.width ?? 1280);
  const maxH = Math.min(720, options.height ?? 720);
  const fps = Math.min(15, Math.max(5, options.frameRate ?? 15));

  const videoConstraints: MediaTrackConstraints = {
    width: { ideal: maxW, max: 1280 },
    height: { ideal: maxH, max: 720 },
    frameRate: { ideal: fps, max: 15 },
  };

  if (options.deviceId) {
    videoConstraints.deviceId = { exact: options.deviceId };
  } else {
    videoConstraints.facingMode = { ideal: options.facingMode ?? 'environment' };
  }

  try {
    return await navigator.mediaDevices.getUserMedia({
      video: {
        ...videoConstraints,
        // Request zoom capability permission on Chrome/Android where supported
        zoom: true,
      } as MediaTrackConstraints,
      audio: false,
    });
  } catch (err) {
    // Fallback without zoom constraint or exact deviceId/facingMode
    try {
      return await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
    } catch {
      if (options.deviceId || options.facingMode) {
        return navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: maxW, max: 1280 },
            height: { ideal: maxH, max: 720 },
          },
          audio: false,
        });
      }
      throw err;
    }
  }
}

/* ============================================================================
 * Default Board Corners & Geometry Helpers
 * ========================================================================== */

export const DEFAULT_BOARD_CORNERS: BoardCorners = [
  [0.14, 0.14], // a8
  [0.86, 0.14], // h8
  [0.86, 0.86], // h1
  [0.14, 0.86], // a1
];

export const CORNER_LABELS: readonly ['a8', 'h8', 'h1', 'a1'] = ['a8', 'h8', 'h1', 'a1'];

export function clampNormalized(v: number): number {
  return Math.min(0.99, Math.max(0.01, v));
}

/**
 * Smooth ease-out curve with subtle spring overshoot (`~1.25` by default) so the
 * calibrated 8x8 grid locks satisfyingly onto the detected board corners.
 */
export function easeOutBack(t: number, overshoot = 1.25): number {
  const clamped = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0));
  const c3 = overshoot + 1;
  const x = clamped - 1;
  return 1 + c3 * x * x * x + overshoot * x * x;
}

/**
 * Interpolate a 4-corner board quad from `from` to `to` at progress `t` in `[0, 1]`.
 * Uses `easeOutBack` by default and clamps all output coordinates to `[0.01, 0.99]`.
 */
export function interpolateCorners(
  from: BoardCorners,
  to: BoardCorners,
  t: number,
  easing: (progress: number) => number = easeOutBack
): BoardCorners {
  const eased = easing(Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)));
  const lerpPt = (a: NormalizedPoint, b: NormalizedPoint): NormalizedPoint => [
    clampNormalized(a[0] + (b[0] - a[0]) * eased),
    clampNormalized(a[1] + (b[1] - a[1]) * eased),
  ];
  return [
    lerpPt(from[0], to[0]),
    lerpPt(from[1], to[1]),
    lerpPt(from[2], to[2]),
    lerpPt(from[3], to[3]),
  ];
}

/**
 * Pick the cyclic rotation of `from` (0°/90°/180°/270°) that minimizes total
 * corner-to-corner Euclidean distance to `to`. Prevents 180° Black-at-bottom and
 * 90°/270° sideways quads from crossing through a degenerate collinear bowtie
 * during spring lock-on interpolation.
 */
export function alignQuadRotationForInterpolation(
  from: BoardCorners,
  to: BoardCorners
): BoardCorners {
  let bestShift = 0;
  let bestDist = Infinity;

  for (let shift = 0; shift < 4; shift++) {
    let totalDist = 0;
    for (let i = 0; i < 4; i++) {
      const a = from[(i + shift) & 3];
      const b = to[i];
      totalDist += Math.hypot(a[0] - b[0], a[1] - b[1]);
    }
    if (totalDist < bestDist) {
      bestDist = totalDist;
      bestShift = shift;
    }
  }

  return [
    [from[bestShift & 3][0], from[bestShift & 3][1]],
    [from[(bestShift + 1) & 3][0], from[(bestShift + 1) & 3][1]],
    [from[(bestShift + 2) & 3][0], from[(bestShift + 2) & 3][1]],
    [from[(bestShift + 3) & 3][0], from[(bestShift + 3) & 3][1]],
  ];
}

export const STILLNESS_THUMB_WIDTH = 32;
export const STILLNESS_THUMB_HEIGHT = 24;

/**
 * Convert an RGBA pixel buffer into a compact grayscale luma `Uint8Array` for
 * lightweight stillness detection before calibration or engine initialization completes.
 */
export function extractGrayscaleLuma(rgba: Uint8ClampedArray | Uint8Array): Uint8Array {
  const pixelCount = Math.floor(rgba.length / 4);
  const gray = new Uint8Array(pixelCount);
  for (let i = 0; i < pixelCount; i++) {
    const p = i * 4;
    gray[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
  }
  return gray;
}

/**
 * Compute normalized mean absolute luminance delta in `[0, 1]` between two matching
 * grayscale thumbnails (e.g. 32x24 = 768 bytes). Returns `1` if empty or mismatched.
 */
export function computeFrameStabilityDelta(
  prevGray: Uint8Array,
  nextGray: Uint8Array
): number {
  const len = prevGray.length;
  if (len === 0 || len !== nextGray.length) return 1;
  let sumAbs = 0;
  for (let i = 0; i < len; i++) {
    const diff = prevGray[i] - nextGray[i];
    sumAbs += diff < 0 ? -diff : diff;
  }
  return sumAbs / (len * 255);
}

/**
 * Exposure-compensated mean absolute structural delta in `[0, 1]` between two matching
 * grayscale thumbnails. Subtracts global brightness shift (`meanNext - meanPrev`) so indoor
 * 50/60Hz lighting flicker or phone auto-exposure breathing does not break stillness detection,
 * while genuine camera panning/tilting still produces strong structural deltas.
 */
export function computeExposureCompensatedFrameDelta(
  prevGray: Uint8Array,
  nextGray: Uint8Array
): number {
  const len = prevGray.length;
  if (len === 0 || len !== nextGray.length) return 1;
  let sumPrev = 0;
  let sumNext = 0;
  for (let i = 0; i < len; i++) {
    sumPrev += prevGray[i];
    sumNext += nextGray[i];
  }
  const meanShift = (sumNext - sumPrev) / len;
  let sumAbs = 0;
  for (let i = 0; i < len; i++) {
    const diff = nextGray[i] - prevGray[i] - meanShift;
    sumAbs += diff < 0 ? -diff : diff;
  }
  return sumAbs / (len * 255);
}

export interface AutoScanStillnessState {
  steadySinceMs: number | null;
  jitterTicks: number;
  needsReposition: boolean;
  autoScanPaused: boolean;
  failedScanCount: number;
}

export interface AutoScanStillnessStepInput {
  state: AutoScanStillnessState;
  nowMs: number;
  frameDelta: number;
  refDelta: number;
  cooldownUntilMs: number;
  lastFailedAtMs: number;
  handPresent: boolean;
  stillDeltaThreshold?: number;
  jitterGraceDeltaThreshold?: number;
  stillnessHoldMs?: number;
  repositionFrameDelta?: number;
  repositionRefDelta?: number;
  maxRepositionWaitMs?: number;
}

export interface AutoScanStillnessStepResult {
  nextState: AutoScanStillnessState;
  progress: number;
  shouldTriggerScan: boolean;
  rearmedFromPause: boolean;
}

/**
 * Pure stillness & auto-rearm state transition for zero-tap board calibration:
 * - Tolerates 1 micro-jitter tick (e.g. phone autofocus/AE pulse) without wiping stillness progress.
 * - Automatically re-arms `autoScanPaused` or `needsReposition` as soon as the user repositions
 *   the camera to a new framing (so adjusting the camera for a while never dead-locks auto-scan).
 * - Falls back after `maxRepositionWaitMs` when not paused so subtle adjustments still retry.
 */
export function stepAutoScanStillness(
  input: AutoScanStillnessStepInput
): AutoScanStillnessStepResult {
  const stillThreshold = input.stillDeltaThreshold ?? 0.028;
  const jitterGraceThreshold = input.jitterGraceDeltaThreshold ?? 0.045;
  const holdMs = input.stillnessHoldMs ?? 1000;
  const repoFrameDelta = input.repositionFrameDelta ?? 0.04;
  const repoRefDelta = input.repositionRefDelta ?? 0.045;
  const maxRepoWaitMs = input.maxRepositionWaitMs ?? 12_000;

  let { steadySinceMs, jitterTicks, needsReposition, autoScanPaused, failedScanCount } = input.state;
  let rearmedFromPause = false;

  const repositioned =
    input.frameDelta >= repoFrameDelta || input.refDelta >= repoRefDelta;

  // Even if auto-scan paused after earlier framing failures, repositioning the camera to a new
  // view automatically unpauses and re-arms zero-tap calibration.
  if (autoScanPaused) {
    if (repositioned && !input.handPresent) {
      autoScanPaused = false;
      needsReposition = false;
      failedScanCount = 0;
      steadySinceMs = null;
      jitterTicks = 0;
      rearmedFromPause = true;
    } else {
      return {
        nextState: {
          steadySinceMs: null,
          jitterTicks: 0,
          needsReposition,
          autoScanPaused: true,
          failedScanCount,
        },
        progress: 0,
        shouldTriggerScan: false,
        rearmedFromPause: false,
      };
    }
  }

  if (input.handPresent) {
    return {
      nextState: {
        steadySinceMs: null,
        jitterTicks: 0,
        needsReposition,
        autoScanPaused,
        failedScanCount,
      },
      progress: 0,
      shouldTriggerScan: false,
      rearmedFromPause,
    };
  }

  if (needsReposition) {
    const timedOut =
      input.lastFailedAtMs > 0 && input.nowMs - input.lastFailedAtMs >= maxRepoWaitMs;
    if (repositioned || timedOut) {
      needsReposition = false;
      steadySinceMs = null;
      jitterTicks = 0;
    } else {
      return {
        nextState: {
          steadySinceMs: null,
          jitterTicks: 0,
          needsReposition: true,
          autoScanPaused,
          failedScanCount,
        },
        progress: 0,
        shouldTriggerScan: false,
        rearmedFromPause,
      };
    }
  }

  if (input.nowMs < input.cooldownUntilMs) {
    return {
      nextState: {
        steadySinceMs: null,
        jitterTicks: 0,
        needsReposition,
        autoScanPaused,
        failedScanCount,
      },
      progress: 0,
      shouldTriggerScan: false,
      rearmedFromPause,
    };
  }

  if (input.frameDelta <= stillThreshold) {
    jitterTicks = 0;
    if (steadySinceMs === null) {
      steadySinceMs = input.nowMs;
    }
  } else if (
    steadySinceMs !== null &&
    input.frameDelta <= jitterGraceThreshold &&
    jitterTicks < 1
  ) {
    // Allow 1 brief autofocus/exposure ripple tick without resetting the stillness bar to 0%
    jitterTicks += 1;
  } else {
    steadySinceMs = null;
    jitterTicks = 0;
  }

  if (steadySinceMs === null) {
    return {
      nextState: {
        steadySinceMs: null,
        jitterTicks,
        needsReposition,
        autoScanPaused,
        failedScanCount,
      },
      progress: 0,
      shouldTriggerScan: false,
      rearmedFromPause,
    };
  }

  const elapsed = Math.max(0, input.nowMs - steadySinceMs);
  const progress = Math.min(1, elapsed / holdMs);
  if (elapsed >= holdMs) {
    return {
      nextState: {
        steadySinceMs: null,
        jitterTicks: 0,
        needsReposition,
        autoScanPaused,
        failedScanCount,
      },
      progress: 0,
      shouldTriggerScan: true,
      rearmedFromPause,
    };
  }

  return {
    nextState: {
      steadySinceMs,
      jitterTicks,
      needsReposition,
      autoScanPaused,
      failedScanCount,
    },
    progress,
    shouldTriggerScan: false,
    rearmedFromPause,
  };
}

export const FRESH_OBSERVATION_MAX_AGE_MS = 2000;

/**
 * Check whether an observation actively reports a hand over the board AND is fresh
 * (prevents stale `isHandPresent: true` observations after camera stop or mode switch
 * from blocking auto-calibration).
 */
export function isFreshHandPresent(
  obs: BoardObservation | null | undefined,
  now = Date.now(),
  maxAgeMs = FRESH_OBSERVATION_MAX_AGE_MS
): boolean {
  if (!obs || !obs.isHandPresent) return false;
  if (!Number.isFinite(obs.timestamp)) return false;
  const age = now - obs.timestamp;
  return age >= -500 && age < maxAgeMs;
}

export interface RenderedVideoRect {
  offsetX: number;
  offsetY: number;
  width: number;
  height: number;
}

/**
 * Compute the exact pixel rectangle where an `object-fit: contain` video of intrinsic
 * size `(videoWidth, videoHeight)` renders inside a stage of size `(stageWidth, stageHeight)`.
 * Guarantees 1:1 pixel alignment between normalized video coordinates [0..1] and overlay/handles
 * across portrait (9:16), landscape (16:9), and 4:3 camera streams.
 */
export function computeContainedVideoRect(
  stageWidth: number,
  stageHeight: number,
  videoWidth: number,
  videoHeight: number
): RenderedVideoRect {
  if (stageWidth <= 0 || stageHeight <= 0 || videoWidth <= 0 || videoHeight <= 0) {
    return { offsetX: 0, offsetY: 0, width: Math.max(1, stageWidth), height: Math.max(1, stageHeight) };
  }
  const stageAspect = stageWidth / stageHeight;
  const videoAspect = videoWidth / videoHeight;

  if (videoAspect > stageAspect) {
    // Letterboxed top/bottom
    const width = stageWidth;
    const height = stageWidth / videoAspect;
    return { offsetX: 0, offsetY: (stageHeight - height) / 2, width, height };
  }
  // Pillarboxed left/right
  const height = stageHeight;
  const width = stageHeight * videoAspect;
  return { offsetX: (stageWidth - width) / 2, offsetY: 0, width, height };
}

/**
 * Draw an 8x8 perspective-warped chessboard grid + corner labels onto a 2D canvas.
 */
export function drawPerspectiveGridOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  corners: BoardCorners,
  options?: {
    heatmap?: number[] | null;
    heatmapMode?: 'confidence' | 'diff';
    showHeatmap?: boolean;
    videoRect?: RenderedVideoRect | null;
    accentColor?: string;
    glowIntensity?: number;
  }
): void {
  ctx.clearRect(0, 0, width, height);

  const vr = options?.videoRect ?? { offsetX: 0, offsetY: 0, width, height };
  const accentColor = options?.accentColor ?? 'rgba(126, 232, 234, 0.95)';
  const glow = Math.min(1, Math.max(0, Number.isFinite(options?.glowIntensity) ? (options?.glowIntensity ?? 0) : 0));

  const srcBoard: [Point2D, Point2D, Point2D, Point2D] = [
    [0, 0],
    [8, 0],
    [8, 8],
    [0, 8],
  ];
  const dstImg: [Point2D, Point2D, Point2D, Point2D] = [
    [vr.offsetX + corners[0][0] * vr.width, vr.offsetY + corners[0][1] * vr.height],
    [vr.offsetX + corners[1][0] * vr.width, vr.offsetY + corners[1][1] * vr.height],
    [vr.offsetX + corners[2][0] * vr.width, vr.offsetY + corners[2][1] * vr.height],
    [vr.offsetX + corners[3][0] * vr.width, vr.offsetY + corners[3][1] * vr.height],
  ];

  let H: ReturnType<typeof computeHomography> | null = null;
  try {
    H = computeHomography(srcBoard, dstImg);
  } catch {
    H = null;
  }

  // Outer board quad highlight
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(dstImg[0][0], dstImg[0][1]);
  ctx.lineTo(dstImg[1][0], dstImg[1][1]);
  ctx.lineTo(dstImg[2][0], dstImg[2][1]);
  ctx.lineTo(dstImg[3][0], dstImg[3][1]);
  ctx.closePath();
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 2.5 + glow * 1.25;
  if (glow > 0) {
    ctx.shadowColor = accentColor;
    ctx.shadowBlur = 18 * glow;
  }
  ctx.stroke();

  if (H) {
    // Optional per-square heatmap fill (drawn without glow)
    if (options?.showHeatmap && options.heatmap && options.heatmap.length === 64) {
      ctx.save();
      ctx.shadowBlur = 0;
      const mode = options.heatmapMode ?? 'diff';
      for (let sq = 0; sq < 64; sq++) {
        const row = sq >> 3;
        const col = sq & 7;
        const val = Math.min(1, Math.max(0, options.heatmap[sq] ?? 0));
        const p0 = applyHomography(H, [col, row]);
        const p1 = applyHomography(H, [col + 1, row]);
        const p2 = applyHomography(H, [col + 1, row + 1]);
        const p3 = applyHomography(H, [col, row + 1]);

        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]);
        ctx.lineTo(p1[0], p1[1]);
        ctx.lineTo(p2[0], p2[1]);
        ctx.lineTo(p3[0], p3[1]);
        ctx.closePath();

        if (mode === 'diff') {
          ctx.fillStyle =
            val >= 0.35
              ? `rgba(245, 158, 11, ${0.22 + val * 0.45})`
              : `rgba(16, 185, 129, ${0.06 + val * 0.16})`;
        } else {
          // Confidence: green high, amber medium, rose low
          ctx.fillStyle =
            val >= 0.75
              ? `rgba(16, 185, 129, 0.24)`
              : val >= 0.45
                ? `rgba(245, 158, 11, 0.34)`
                : `rgba(244, 63, 94, 0.46)`;
        }
        ctx.fill();
      }
      ctx.restore();
    }

    // Internal 8x8 perspective grid lines
    ctx.save();
    if (options?.accentColor) {
      ctx.strokeStyle = options.accentColor;
      ctx.globalAlpha = 0.56 + glow * 0.18;
    } else {
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.52)';
    }
    ctx.lineWidth = 1.25;
    if (glow > 0) {
      ctx.shadowColor = accentColor;
      ctx.shadowBlur = 8 * glow;
    }
    for (let i = 1; i < 8; i++) {
      const top = applyHomography(H, [i, 0]);
      const bot = applyHomography(H, [i, 8]);
      ctx.beginPath();
      ctx.moveTo(top[0], top[1]);
      ctx.lineTo(bot[0], bot[1]);
      ctx.stroke();

      const left = applyHomography(H, [0, i]);
      const right = applyHomography(H, [8, i]);
      ctx.beginPath();
      ctx.moveTo(left[0], left[1]);
      ctx.lineTo(right[0], right[1]);
      ctx.stroke();
    }
    ctx.restore();

    // File & rank coordinate labels inside edge squares for unmistakable orientation
    ctx.shadowBlur = 0;
    const files = 'abcdefgh';
    ctx.font = `600 ${Math.max(10, Math.round(Math.min(width, height) * 0.024))}px Inter, system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    for (let f = 0; f < 8; f++) {
      const pt = applyHomography(H, [f + 0.5, 7.62]);
      drawBadgeText(ctx, files[f], pt[0], pt[1]);
    }
    for (let r = 0; r < 8; r++) {
      const rankLabel = String(8 - r);
      const pt = applyHomography(H, [0.32, r + 0.5]);
      drawBadgeText(ctx, rankLabel, pt[0], pt[1]);
    }
  }

  // Corner markers near each handle
  ctx.shadowBlur = glow > 0 ? 10 * glow : 0;
  ctx.shadowColor = accentColor;
  const cornerColors = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24'];
  for (let i = 0; i < 4; i++) {
    const [cx, cy] = dstImg[i];
    ctx.beginPath();
    ctx.arc(cx, cy, 7, 0, Math.PI * 2);
    ctx.fillStyle = glow > 0 && options?.accentColor ? options.accentColor : cornerColors[i];
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#020617';
    ctx.stroke();
  }

  ctx.restore();
}

function drawBadgeText(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number
): void {
  ctx.fillStyle = 'rgba(2, 6, 23, 0.72)';
  ctx.beginPath();
  ctx.roundRect(x - 9, y - 8, 18, 16, 4);
  ctx.fill();
  ctx.fillStyle = '#e2e8f0';
  ctx.fillText(text, x, y + 0.5);
}

/* ============================================================================
 * Heatmap & Telemetry Helpers
 * ========================================================================== */

export interface ExtractedHeatmap {
  values: number[];
  mode: 'confidence' | 'diff';
}

/**
 * Extract a 64-element heatmap (a8..h1) from any BoardObservation.
 * Prefers `diffScores` for diff engines and max-class probability for probabilistic engines.
 */
export function extractSquareHeatmap(
  obs: BoardObservation | null | undefined
): ExtractedHeatmap | null {
  if (!obs) return null;
  if (obs.probs && obs.probs.length === 64) {
    const values = obs.probs.map((row) => {
      let maxP = 0;
      for (let i = 0; i < row.length; i++) {
        if (row[i] > maxP) maxP = row[i];
      }
      return maxP;
    });
    return { values, mode: 'confidence' };
  }
  if (obs.diffScores && obs.diffScores.length === 64) {
    return { values: obs.diffScores.slice(), mode: 'diff' };
  }
  return null;
}

/* ============================================================================
 * Clocks, PGN & Phase Formatting
 * ========================================================================== */

export function formatClockMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return '--:--';
  const clamped = Math.max(0, ms);
  if (clamped < 10_000) {
    const secs = clamped / 1000;
    return `0:0${secs.toFixed(1)}`.replace('0:010.0', '0:10.0');
  }
  const totalSecs = Math.ceil(clamped / 1000);
  const mins = Math.floor(totalSecs / 60);
  const secs = totalSecs % 60;
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

export function buildPgnFromHistory(
  moves: readonly MoveDetail[],
  options?: {
    whiteName?: string;
    blackName?: string;
    result?: string;
    /** PGN date, `YYYY.MM.DD`. */
    date?: string;
    site?: string;
    /** Overboard / platform game id, written as a custom `GameId` tag. */
    gameId?: string;
    /** Start position when it is not the standard one (adds `SetUp` + `FEN`). */
    initialFen?: string;
  }
): string {
  const esc = (v: string) => v.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  const headers: string[] = [`[Event "Overboard"]`];
  if (options?.site) headers.push(`[Site "${esc(options.site)}"]`);
  if (options?.date) headers.push(`[Date "${esc(options.date)}"]`);
  headers.push(
    `[White "${esc(options?.whiteName ?? 'White')}"]`,
    `[Black "${esc(options?.blackName ?? 'Black')}"]`,
    `[Result "${options?.result ?? '*'}"]`
  );
  if (options?.gameId) headers.push(`[GameId "${esc(options.gameId)}"]`);
  if (options?.initialFen) {
    headers.push(`[SetUp "1"]`, `[FEN "${esc(options.initialFen)}"]`);
  }

  const moveTokens: string[] = [];
  // Honour a custom start position: its side to move and full-move number.
  const fenParts = options?.initialFen?.split(' ') ?? [];
  const blackStarts = fenParts[1] === 'b';
  const startMoveNo = Number.parseInt(fenParts[5] ?? '1', 10) || 1;
  for (let i = 0; i < moves.length; i++) {
    const ply = i + (blackStarts ? 1 : 0);
    const moveNo = startMoveNo + Math.floor(ply / 2);
    if (ply % 2 === 0) {
      moveTokens.push(`${moveNo}. ${moves[i].san}`);
    } else if (i === 0) {
      moveTokens.push(`${moveNo}... ${moves[i].san}`);
    } else {
      moveTokens.push(moves[i].san);
    }
  }
  // PGN movetext always ends with a game termination marker ('*' = unfinished).
  moveTokens.push(options?.result ?? '*');
  return `${headers.join('\n')}\n\n${moveTokens.join(' ')}`.trim();
}

export function getPhaseDisplay(phase: SyncPhase): {
  label: string;
  shortLabel: string;
  tone: 'idle' | 'emerald' | 'cyan' | 'amber' | 'rose' | 'purple' | 'indigo';
} {
  switch (phase) {
    case 'IDLE':
      return { label: 'Ready', shortLabel: 'IDLE', tone: 'idle' };
    case 'CALIBRATING':
      return { label: 'Calibrating Board', shortLabel: 'CALIBRATE', tone: 'cyan' };
    case 'YOUR_TURN':
      return { label: 'Your Turn', shortLabel: 'YOUR TURN', tone: 'emerald' };
    case 'PENDING_SEND':
      return { label: 'Sending Move', shortLabel: 'PENDING', tone: 'cyan' };
    case 'WAITING_OPPONENT_ONLINE':
      return { label: 'Opponent Thinking', shortLabel: 'WAITING', tone: 'indigo' };
    case 'AWAITING_OPPONENT_EXECUTION':
      return { label: 'Place Opponent Move', shortLabel: 'PLACE MOVE', tone: 'amber' };
    case 'MISMATCH_RECOVERY':
      return { label: 'Board Mismatch', shortLabel: 'MISMATCH', tone: 'rose' };
    case 'TIME_SCRAMBLE':
      return { label: 'Time Scramble', shortLabel: 'SCRAMBLE', tone: 'purple' };
    case 'GAME_OVER':
      return { label: 'Game Over', shortLabel: 'FINISHED', tone: 'idle' };
  }
}

/* ============================================================================
 * Synthetic Test Frame Generator for CV Lab
 * ========================================================================== */

export interface SyntheticPreset {
  id: string;
  label: string;
  description: string;
  referenceFen: string;
  testFen: string;
  expectedUci: string | null;
}

function deriveFenAfterMoves(ucis: string[], startFen = STARTING_FEN): string {
  const chess = new Chess(startFen);
  for (const uci of ucis) {
    chess.move({
      from: uci.slice(0, 2),
      to: uci.slice(2, 4),
      promotion: uci.length >= 5 ? (uci[4] as 'q' | 'r' | 'b' | 'n') : undefined,
    });
  }
  return chess.fen();
}

export const SYNTHETIC_TEST_PRESETS: readonly SyntheticPreset[] = [
  {
    id: 'startpos',
    label: 'Start Position (No Move)',
    description: 'Clean starting board matching reference — tests zero false-positives.',
    referenceFen: STARTING_FEN,
    testFen: STARTING_FEN,
    expectedUci: null,
  },
  {
    id: 'e2e4',
    label: '1. e4 (Pawn Push)',
    description: 'Standard two-square king pawn opening from starting position.',
    referenceFen: STARTING_FEN,
    testFen: deriveFenAfterMoves(['e2e4']),
    expectedUci: 'e2e4',
  },
  {
    id: 'nf3',
    label: '2. Nf3 (Knight Development)',
    description: 'Knight jumps g1 → f3 after 1. e4 e5.',
    referenceFen: deriveFenAfterMoves(['e2e4', 'e7e5']),
    testFen: deriveFenAfterMoves(['e2e4', 'e7e5', 'g1f3']),
    expectedUci: 'g1f3',
  },
  {
    id: 'castle-oo',
    label: 'Kingside Castling (O-O)',
    description: 'Four-square simultaneous change (e1, g1, h1, f1) from Italian position.',
    referenceFen: deriveFenAfterMoves(['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1c4', 'f8c5']),
    testFen: deriveFenAfterMoves(['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1c4', 'f8c5', 'e1g1']),
    expectedUci: 'e1g1',
  },
];

export interface SyntheticFrameOptions {
  width?: number;
  height?: number;
  /** Perspective keystone tilt in [0, 0.2] (pinches top edge inward). Default: 0.05. */
  tilt?: number;
  /** Additive global brightness shift in [-55, 55]. Default: 0. */
  brightnessShift?: number;
  /** Optional synthetic hand blob occluding center squares. Default: false. */
  withHand?: boolean;
}

export interface SyntheticFrameResult {
  imageData: ImageData;
  corners: BoardCorners;
}

function makeImageData(data: Uint8ClampedArray, width: number, height: number): ImageData {
  if (typeof ImageData !== 'undefined') {
    return new ImageData(new Uint8ClampedArray(data), width, height);
  }
  return { data, width, height, colorSpace: 'srgb' } as ImageData;
}

/**
 * Pure software renderer creating realistic perspective-projected chessboard ImageData frames
 * for CV Lab benchmarking (works in both browser and Node/Vitest without DOM canvas).
 */
export function renderSyntheticChessboardFrame(
  fen: string,
  options: SyntheticFrameOptions = {}
): SyntheticFrameResult {
  const width = options.width ?? 320;
  const height = options.height ?? 320;
  const tilt = Math.min(0.2, Math.max(0, options.tilt ?? 0.05));
  const brightness = Math.min(60, Math.max(-60, options.brightnessShift ?? 0));
  const withHand = Boolean(options.withHand);

  const corners: BoardCorners = [
    [0.12 + tilt * 0.7, 0.12 + tilt * 0.3],
    [0.88 - tilt * 0.7, 0.12 + tilt * 0.3],
    [0.88, 0.88],
    [0.12, 0.88],
  ];

  const classes: PieceClassId[] = fenToBoardClasses(fen);
  const data = new Uint8ClampedArray(width * height * 4);

  // Dark matte table backdrop
  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    data[p] = clampByte(24 + brightness * 0.5);
    data[p + 1] = clampByte(28 + brightness * 0.5);
    data[p + 2] = clampByte(36 + brightness * 0.5);
    data[p + 3] = 255;
  }

  // Inverse homography maps image pixel (x, y) -> board coordinate (u, v) in [0..8]x[0..8]
  const imgQuad: [Point2D, Point2D, Point2D, Point2D] = [
    [corners[0][0] * width, corners[0][1] * height],
    [corners[1][0] * width, corners[1][1] * height],
    [corners[2][0] * width, corners[2][1] * height],
    [corners[3][0] * width, corners[3][1] * height],
  ];
  const boardQuad: [Point2D, Point2D, Point2D, Point2D] = [
    [0, 0],
    [8, 0],
    [8, 8],
    [0, 8],
  ];
  const Hinv = computeHomography(imgQuad, boardQuad);

  if (Hinv) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const [u, v] = applyHomography(Hinv, [x + 0.5, y + 0.5]);

        // Subtle wooden board border
        if (u >= -0.35 && u <= 8.35 && v >= -0.35 && v <= 8.35) {
          const p = (y * width + x) * 4;
          if (u < 0 || u >= 8 || v < 0 || v >= 8) {
            data[p] = clampByte(72 + brightness);
            data[p + 1] = clampByte(52 + brightness);
            data[p + 2] = clampByte(36 + brightness);
            continue;
          }

          const col = Math.min(7, Math.floor(u));
          const row = Math.min(7, Math.floor(v));
          const isLight = (row + col) % 2 === 0;

          // Subtle illumination gradient across the board (leaves headroom for brightness shifts)
          const grad = (u / 8 - 0.5) * 10 + (v / 8 - 0.5) * 8;
          let r = isLight ? 202 : 102;
          let g = isLight ? 186 : 134;
          let b = isLight ? 158 : 96;

          const cls = classes[row * 8 + col];
          if (cls !== PieceClassIndex.Empty) {
            const fx = u - col - 0.5;
            const fy = v - row - 0.5;
            const dist = Math.hypot(fx, fy);
            const isWhite = cls >= PieceClassIndex.wP && cls <= PieceClassIndex.wK;
            const pieceKind = isWhite ? cls - 1 : cls - 7; // 0=P,1=N,2=B,3=R,4=Q,5=K
            const radius = 0.27 + pieceKind * 0.018;

            if (dist <= radius) {
              // Crisp outer collar & contrasting piece body so Sobel & chroma clearly see white-on-light
              const outerRim = dist > radius - 0.065;
              if (isWhite) {
                r = outerRim ? 82 : 236;
                g = outerRim ? 74 : 230;
                b = outerRim ? 62 : 212;
              } else {
                r = outerRim ? 70 : 28;
                g = outerRim ? 64 : 28;
                b = outerRim ? 62 : 34;
              }
              // Center top detail differentiating pieces
              if (dist < 0.095) {
                r = isWhite ? 148 : 88;
                g = isWhite ? 132 : 82;
                b = isWhite ? 108 : 78;
              }
            } else if (dist <= radius + 0.05) {
              // Cast shadow halo
              r *= 0.74;
              g *= 0.74;
              b *= 0.74;
            }
          }

          data[p] = clampByte(r + grad + brightness * 0.7);
          data[p + 1] = clampByte(g + grad + brightness * 0.7);
          data[p + 2] = clampByte(b + grad + brightness * 0.7);
        }
      }
    }
  }

  // Optional synthetic hand occluding the lower-right / center region
  if (withHand) {
    for (let y = Math.floor(height * 0.35); y < height; y++) {
      for (let x = Math.floor(width * 0.38); x < Math.floor(width * 0.82); x++) {
        const dx = (x - width * 0.6) / (width * 0.22);
        const dy = (y - height * 0.68) / (height * 0.36);
        if (dx * dx + dy * dy <= 1.0) {
          const p = (y * width + x) * 4;
          data[p] = clampByte(206 + brightness * 0.6);
          data[p + 1] = clampByte(154 + brightness * 0.6);
          data[p + 2] = clampByte(122 + brightness * 0.6);
        }
      }
    }
  }

  return {
    imageData: makeImageData(data, width, height),
    corners,
  };
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

export function cornersToPoints(corners: BoardCorners): NormalizedPoint[] {
  return [corners[0], corners[1], corners[2], corners[3]];
}

/**
 * Rotate canonical [a8, h8, h1, a1] corners by 180° when switching between
 * White-at-bottom and Black-at-bottom perspectives.
 */
export function transitionCanonicalCorners(
  currentCorners: BoardCorners,
  prevOrientation: BoardOrientation,
  nextOrientation: BoardOrientation
): BoardCorners {
  if (prevOrientation === nextOrientation) {
    return currentCorners;
  }
  return rotateCorners180(currentCorners);
}

/**
 * Resolve canonical camera corners [a8, h8, h1, a1] and camera-view orientation when a
 * new game starts:
 * - If the board is ALREADY calibrated (AI Calibrate, manual corner drag, or auto-corners),
 *   preserve the physical [a8, h8, h1, a1] corners verbatim! Starting a game as White or Black
 *   changes the player's color (and 2D UI board view), NOT the physical chessboard sitting
 *   under a fixed/side-mounted camera.
 * - If the board is NOT calibrated yet (still on default uncalibrated corners), orient the
 *   default corners to match the player's color.
 */
export function resolveGameStartOrientationAndCorners(params: {
  currentCorners: BoardCorners;
  currentOrientation: BoardOrientation;
  playerColor: PlayerColor;
  isBoardCalibrated: boolean;
}): { corners: BoardCorners; orientation: BoardOrientation } {
  if (params.isBoardCalibrated) {
    return {
      corners: params.currentCorners,
      orientation: inferOrientationFromCorners(
        params.currentCorners,
        params.currentOrientation
      ),
    };
  }
  const nextOrientation: BoardOrientation = params.playerColor === 'b' ? 'black' : 'white';
  return {
    corners: transitionCanonicalCorners(
      params.currentCorners,
      params.currentOrientation,
      nextOrientation
    ),
    orientation: nextOrientation,
  };
}

/**
 * Synchronize canonical [a8, h8, h1, a1] corners and board orientation across all
 * pluggable CV engines consistently:
 * - ClassicalDiffEngine: warps `corners` directly assuming canonical [a8, h8, h1, a1].
 * - NeuralWasmEngine: uses `orientation` to lock rank-8 vertical symmetry disambiguation.
 */
export function syncEngineOrientationAndCorners(
  engine: BoardVisionEngine | null | undefined,
  canonicalCorners: BoardCorners,
  boardOrientation: BoardOrientation
): void {
  if (!engine) return;

  if (
    engine instanceof HybridVisionEngine ||
    engine instanceof ClassicalDiffEngine ||
    engine instanceof NeuralWasmEngine
  ) {
    engine.setOrientation(boardOrientation);
  }

  try {
    engine.setCorners?.(canonicalCorners);
  } catch {
    // Ignore non-convex transient quads during live pointer drag
  }
}
