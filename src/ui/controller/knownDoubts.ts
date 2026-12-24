import type { BoardCorners, BoardObservation, BoardOrientation } from '../../types/index.ts';
import { collectKnownNeuralDoubts, computeMeanCornerShift, type VisionEngineId } from '../../cv/index.ts';

import type { ControllerCtx } from './context.ts';

/**
 * Piece-model misreads seen on a board that was CONFIRMED to be right (setup check or full-board
 * check). The model keeps making the same mistakes for a whole game (e.g. an empty-looking b1 and a
 * "knight" on c3), so they must not count as evidence that a piece moved.
 *
 * Doubts are only valid for the camera view they were seen in, so the view is stored with them and
 * compared on every read. That covers all the places corners, orientation or engine can change.
 */
export interface KnownDoubtBaseline {
  view: DoubtView;
  doubts: ReadonlySet<string>;
}

export interface DoubtView {
  corners: BoardCorners;
  orientation: BoardOrientation;
  engineId: VisionEngineId;
}

/** Piece-model output captured when a check STARTS, so a slow answer is paired with the right frame. */
export interface DoubtSnapshot {
  view: DoubtView;
  probs: NonNullable<BoardObservation['probs']>;
}

export type DoubtCtx = Pick<
  ControllerCtx,
  'cornersRef' | 'orientationRef' | 'engineIdRef' | 'knownDoubtBaselineRef'
>;

const MAX_OBS_AGE_MS = 2500;
/** Corner jitter below this is the same view; recalibration that matters moves them further. */
const SAME_VIEW_MAX_CORNER_SHIFT = 0.006;

export function currentView(ctx: DoubtCtx): DoubtView {
  return {
    corners: ctx.cornersRef.current,
    orientation: ctx.orientationRef.current,
    engineId: ctx.engineIdRef.current,
  };
}

export function isSameView(a: DoubtView, b: DoubtView): boolean {
  return (
    a.orientation === b.orientation &&
    a.engineId === b.engineId &&
    computeMeanCornerShift(a.corners, b.corners) < SAME_VIEW_MAX_CORNER_SHIFT
  );
}

/** Take the piece model's view of the board now, or null if it is stale, missing or hand-covered. */
export function snapshotDoubts(
  ctx: DoubtCtx,
  obs: BoardObservation | null | undefined
): DoubtSnapshot | null {
  if (!obs?.probs || obs.isHandPresent || Date.now() - obs.timestamp >= MAX_OBS_AGE_MS) return null;
  return { view: currentView(ctx), probs: obs.probs };
}

/** Remember the snapshot's doubts, now that its board is confirmed to match `confirmedFen`. */
export function rememberConfirmedDoubts(
  ctx: DoubtCtx,
  snapshot: DoubtSnapshot | null,
  confirmedFen: string
): void {
  // Corners moved while the answer was on its way: these doubts belong to the old view.
  if (!snapshot || !isSameView(snapshot.view, currentView(ctx))) return;
  const doubts = new Set(getKnownDoubts(ctx) ?? []);
  for (const key of collectKnownNeuralDoubts(snapshot.probs, confirmedFen)) doubts.add(key);
  ctx.knownDoubtBaselineRef.current = { view: snapshot.view, doubts };
}

/** Known doubts for the current camera view, or null if nothing was confirmed in this view. */
export function getKnownDoubts(ctx: DoubtCtx): ReadonlySet<string> | null {
  const baseline = ctx.knownDoubtBaselineRef.current;
  return baseline && isSameView(baseline.view, currentView(ctx)) ? baseline.doubts : null;
}
