/**
 * Photos for the cloud checks (ADR-002 §7.7).
 *
 * The phone's own vision works on a small ImageData (an upright 720x1280 video becomes 405x720) and
 * its thresholds are tuned to that size, so it must not change. The cloud reads pieces better from
 * the full picture. Each small frame therefore gets a full-size twin, drawn in the same tick, which
 * only the cloud checks use. Twins stay on canvases: nothing is read back in the vision loop.
 */
import type { BoardCorners } from '../../types/index.ts';
import {
  computePerspectiveLeanAxis,
  encodeBoardComparisonForVlm,
  encodeBoardExpectedVsLiveForVlm,
  encodeFrameForVlm,
  isConvexQuad,
} from '../../cv/index.ts';
import type { VlmPhoto, VlmVisionRequestPayload } from '../../cv/index.ts';
import type { ControllerCtx } from './context.ts';

interface FullFrameSlot {
  owner: ImageData;
  canvas: HTMLCanvasElement;
}

export interface FullFrames {
  /** Oldest first. */
  slots: FullFrameSlot[];
  /** Frames of the last two cloud checks. An answer can turn either of them into BEFORE. */
  cloudFrames: ImageData[];
}

/** About 3.7 MB each at 720x1280. Normally 4 to 6 are in use. */
const MAX_FULL_FRAMES = 10;
/** The newest frames may still be in the vision engine, with no ref pointing at them yet. */
const NEWEST_ALWAYS_KEPT = 3;
/** Clean photos may be larger than the labelled ones; crops are never scaled up. */
const CLEAN_PANEL_MAX_DIM = 1024;
const CLEAN_QUALITY = 0.88;

type FullFrameCtx = Pick<
  ControllerCtx,
  | 'fullFramesRef'
  | 'lastCleanFrameRef'
  | 'referenceFrameImageDataRef'
  | 'preCommitRefRef'
  | 'verifiedSetupFrameRef'
>;

/** Keep the full-size picture behind `small`. Call in the same tick `small` was drawn. */
export function rememberFullFrame(
  ctx: FullFrameCtx,
  small: ImageData,
  video: HTMLVideoElement
): void {
  if (video.videoWidth <= small.width || typeof document === 'undefined') return;
  const store = ctx.fullFramesRef.current;
  const inUse = new Set<ImageData | null | undefined>([
    ctx.lastCleanFrameRef.current?.imageData,
    ctx.referenceFrameImageDataRef.current,
    ctx.preCommitRefRef.current?.imageData,
    ctx.verifiedSetupFrameRef.current,
    ...store.cloudFrames,
  ]);
  const reusable = store.slots.findIndex(
    (slot, i) => i < store.slots.length - NEWEST_ALWAYS_KEPT && !inUse.has(slot.owner)
  );
  let canvas: HTMLCanvasElement;
  if (reusable >= 0) {
    canvas = store.slots.splice(reusable, 1)[0].canvas;
  } else if (store.slots.length < MAX_FULL_FRAMES) {
    canvas = document.createElement('canvas');
  } else {
    return;
  }
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
  const canvasCtx = canvas.getContext('2d');
  if (!canvasCtx) return;
  canvasCtx.drawImage(video, 0, 0, canvas.width, canvas.height);
  store.slots.push({ owner: small, canvas });
}

function fullFrameOf(ctx: FullFrameCtx, small: ImageData): HTMLCanvasElement | null {
  return ctx.fullFramesRef.current.slots.find((slot) => slot.owner === small)?.canvas ?? null;
}

/** Keep the full-size twin of a frame that a cloud check is using. Call before the first await. */
export function noteCloudFrame(ctx: FullFrameCtx, small: ImageData): void {
  const store = ctx.fullFramesRef.current;
  store.cloudFrames = [...store.cloudFrames.filter((f) => f !== small), small].slice(-2);
}

type PhotoFields = Pick<
  VlmVisionRequestPayload,
  | 'imageBase64'
  | 'cleanImageBase64'
  | 'labelStyle'
  | 'hasBeforeAfterSplit'
  | 'hasGridOverlay'
  | 'hasExpectedDiagram'
  | 'diagramLayout'
  | 'perspectiveLeanAxis'
>;

export interface CloudPhotos {
  /** Spread into the request. */
  fields: PhotoFields;
  /** For the call log: `photo=full` or `photo=small`. */
  note: string;
}

/** Photos for a before/after check: a labelled pair and the same pair with nothing drawn on it. */
export function buildBeforeAfterPhotos(
  ctx: FullFrameCtx,
  before: ImageData | null,
  after: ImageData,
  corners: BoardCorners
): CloudPhotos {
  noteCloudFrame(ctx, after);
  const fullAfter = fullFrameOf(ctx, after);
  const fullBefore = before ? fullFrameOf(ctx, before) : null;
  // Never compare a sharp picture with a blurry one: use both full-size pictures or neither.
  const useFull = fullAfter !== null && (before === null || fullBefore !== null);
  const beforePhoto: VlmPhoto | null = useFull ? fullBefore : before;
  const afterPhoto: VlmPhoto = useFull ? fullAfter : after;
  const hasCorners = isConvexQuad(corners, 0.01);

  const labelled = encodeBoardComparisonForVlm(beforePhoto, afterPhoto, corners, {
    showSquareLabels: false,
  });
  const clean = hasCorners
    ? encodeBoardComparisonForVlm(beforePhoto, afterPhoto, corners, {
        overlay: false,
        maxPanelDim: CLEAN_PANEL_MAX_DIM,
        quality: CLEAN_QUALITY,
      })
    : null;
  return {
    fields: {
      imageBase64: labelled.dataUrl,
      cleanImageBase64: clean?.dataUrl,
      labelStyle: 'edge',
      hasBeforeAfterSplit: labelled.hasBeforeAfterSplit,
      hasGridOverlay: hasCorners,
      perspectiveLeanAxis: hasCorners
        ? computePerspectiveLeanAxis(corners, after.width, after.height)
        : undefined,
    },
    note: `photo=${useFull ? 'full' : 'small'}`,
  };
}

/**
 * Photos for a full-board check: the expected diagram beside the labelled live photo, and the live
 * photo again with nothing drawn on it. Without corners or a position, one plain photo as before.
 */
export function buildFullBoardPhotos(
  ctx: FullFrameCtx,
  expectedFen: string | null | undefined,
  live: ImageData,
  corners: BoardCorners
): CloudPhotos {
  noteCloudFrame(ctx, live);
  const full = fullFrameOf(ctx, live);
  const photo: VlmPhoto = full ?? live;
  const note = `photo=${full ? 'full' : 'small'}`;
  const hasCorners = isConvexQuad(corners, 0.01);
  const leanAxis = hasCorners
    ? computePerspectiveLeanAxis(corners, live.width, live.height)
    : undefined;

  if (!hasCorners || !expectedFen) {
    return {
      fields: {
        imageBase64: encodeFrameForVlm(photo, 768, 0.82),
        hasGridOverlay: hasCorners,
        hasExpectedDiagram: false,
        perspectiveLeanAxis: leanAxis,
      },
      note,
    };
  }

  const diagram = encodeBoardExpectedVsLiveForVlm(expectedFen, photo, corners, {
    maxPanelDim: 720,
    quality: 0.87,
    showSquareLabels: false,
  });
  return {
    fields: {
      imageBase64: diagram.dataUrl,
      cleanImageBase64: diagram.hasExpectedDiagram
        ? encodeBoardComparisonForVlm(null, photo, corners, {
            overlay: false,
            maxPanelDim: CLEAN_PANEL_MAX_DIM,
            quality: CLEAN_QUALITY,
          }).dataUrl
        : undefined,
      labelStyle: 'edge',
      hasGridOverlay: true,
      hasExpectedDiagram: diagram.hasExpectedDiagram,
      diagramLayout: diagram.diagramLayout,
      perspectiveLeanAxis: diagram.perspectiveLeanAxis ?? leanAxis,
    },
    note,
  };
}
