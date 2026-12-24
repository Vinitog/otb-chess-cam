import { PIECE_CLASSES, type BoardObservation, type MoveDetail } from '../../types/index.ts';
import { findNeuralLegalMove } from '../../cv/index.ts';
import { fenToBoardClasses, indexToSquare, squareToIndex } from '../../core/legalMoveTracker.ts';

import type { ControllerCtx } from './context.ts';
import {
  currentView,
  getKnownDoubts,
  isSameView,
  type DoubtCtx,
  type DoubtSnapshot,
  type DoubtView,
} from './knownDoubts.ts';

/**
 * Guard against losing a move the player has already made (ADR-002 §7.6).
 *
 * If the cloud says "the board matches" while the phone has just seen a piece leave one square and
 * turn up on another, saving that picture as BEFORE would hide the move for good. The guard keeps
 * such a picture out of BEFORE and asks again. It never plays a move itself.
 *
 * The phone also misreads some squares all game long (an "empty" b1 with a "knight" on c3), and that
 * looks exactly like a move. So the guard needs proof of a CHANGE: in this same camera view, the
 * phone must earlier have read both squares as they were before the move.
 */

/** A frame known to show the opponent's move, taken before the frame now being checked. */
export interface CleanAnchor {
  frame: ImageData;
  /** The phone's reading of exactly that frame. */
  reading: DoubtSnapshot | null;
}

/** What the phone has read on each square in one camera view: `square:piece` -> number of frames. */
export interface SquareSightings {
  view: DoubtView;
  counts: Map<string, number>;
}

/** Extra checks spent on one suspected move, and the position it was suspected in. */
export interface SuspectedMove {
  view: DoubtView;
  uci: string;
  posKey: string;
  rechecks: number;
  /** What its two squares hold when the move has NOT been played, as `square:piece`. */
  unmovedKeys: readonly string[];
  /** Fresh readings in a row that showed both squares unmoved again. */
  unmovedInARow: number;
}

type GuardCtx = DoubtCtx & Pick<ControllerCtx, 'squareSightingsRef' | 'suspectedMoveRef'>;

const SIGHTING_MIN_PROB = 0.65;
/**
 * One flickering frame is not proof that a piece ever stood there. On a still board the piece model
 * runs about every 2 seconds, so this takes a few seconds, not a few frames.
 */
const SIGHTING_MIN_FRAMES = 3;
/** The target may hold a piece that has only just arrived (a quick recapture), so once is enough. */
const TARGET_SIGHTING_MIN_FRAMES = 1;
export const MAX_SUSPECTED_MOVE_RECHECKS = 2;

/** Remember what the phone reads on every square of a clean, hand-free frame. */
export function recordSightings(ctx: GuardCtx, obs: BoardObservation): void {
  if (!obs.probs || obs.probs.length !== 64 || obs.isHandPresent || obs.isCached) return;
  const view = currentView(ctx);
  let sightings = ctx.squareSightingsRef.current;
  if (!sightings || !isSameView(sightings.view, view)) {
    sightings = { view, counts: new Map() };
    ctx.squareSightingsRef.current = sightings;
  }
  const seenNow = new Set<string>();
  for (let i = 0; i < 64; i++) {
    const row = obs.probs[i];
    const cls = row.findIndex((p) => p >= SIGHTING_MIN_PROB);
    if (cls < 0) continue;
    const key = `${indexToSquare(i)}:${PIECE_CLASSES[cls]}`;
    sightings.counts.set(key, (sightings.counts.get(key) ?? 0) + 1);
    seenNow.add(key);
  }
  const suspected = ctx.suspectedMoveRef.current;
  if (suspected && !wasTakenBack(suspected) && isSameView(suspected.view, view)) {
    const unmoved = suspected.unmovedKeys.every((key) => seenNow.has(key));
    suspected.unmovedInARow = unmoved ? suspected.unmovedInARow + 1 : 0;
  }
}

/** The phone saw the piece back where it came from: seeing the move again later is a new move. */
function wasTakenBack(suspected: SuspectedMove): boolean {
  return suspected.unmovedInARow >= SIGHTING_MIN_FRAMES;
}

/** What the move's origin and target hold before it is played, as `square:piece`. */
function unmovedKeysOf(move: MoveDetail): [from: string, to: string] {
  const before = fenToBoardClasses(move.fenBefore);
  const keyOf = (sq: MoveDetail['from']) => `${sq}:${PIECE_CLASSES[before[squareToIndex(sq)]]}`;
  return [keyOf(move.from), keyOf(move.to)];
}

function hasSeenSquaresUnmoved(ctx: GuardCtx, move: MoveDetail): boolean {
  const sightings = ctx.squareSightingsRef.current;
  if (!sightings || !isSameView(sightings.view, currentView(ctx))) return false;
  const [from, to] = unmovedKeysOf(move);
  return (
    (sightings.counts.get(from) ?? 0) >= SIGHTING_MIN_FRAMES &&
    (sightings.counts.get(to) ?? 0) >= TARGET_SIGHTING_MIN_FRAMES
  );
}

/** The legal move the phone has just seen played from `fen`, or null. */
export function findSuspectedMove(
  ctx: GuardCtx,
  readings: ReadonlyArray<DoubtSnapshot | null>,
  fen: string
): MoveDetail | null {
  for (const reading of readings) {
    if (!reading || !isSameView(reading.view, currentView(ctx))) continue;
    const move = findNeuralLegalMove(reading.probs, fen, getKnownDoubts(ctx), (m) =>
      hasSeenSquaresUnmoved(ctx, m)
    );
    if (move) return move;
  }
  return null;
}

/**
 * The player's reply that a newer frame shows and `anchor` does not, or null. When there is one,
 * the anchor's frame must become BEFORE instead of the newer frame.
 */
export function findReplyMissingFromAnchor(
  ctx: GuardCtx,
  anchor: CleanAnchor | null | undefined,
  readings: ReadonlyArray<DoubtSnapshot | null>,
  fenAfterOpponentMove: string
): MoveDetail | null {
  const anchorReading = anchor?.reading;
  if (!anchorReading || !isSameView(anchorReading.view, currentView(ctx))) return null;
  const before = fenToBoardClasses(fenAfterOpponentMove);
  const anchorShowsUnmoved = (move: MoveDetail) =>
    [move.from, move.to].every((sq) => {
      const idx = squareToIndex(sq);
      return (anchorReading.probs[idx]?.[before[idx]] ?? 0) > 0.5;
    });
  for (const reading of readings) {
    if (!reading || !isSameView(reading.view, currentView(ctx))) continue;
    const move = findNeuralLegalMove(
      reading.probs,
      fenAfterOpponentMove,
      getKnownDoubts(ctx),
      anchorShowsUnmoved
    );
    if (move) return move;
  }
  return null;
}

export type SuspectedMoveStep =
  /** Do not trust the "board matches" answer yet: ask again. */
  | { action: 'recheck'; n: number }
  /** Asked often enough here. Accept the answer, but do not learn the doubts as misreads. */
  | { action: 'give_up' }
  /** The game went on and the phone still sees it: it is a misread, not a move. */
  | { action: 'misread' };

/** Decide what to do about a suspected move the cloud does not see. Counts the check it grants. */
export function stepSuspectedMove(ctx: GuardCtx, move: MoveDetail, posKey: string): SuspectedMoveStep {
  const view = currentView(ctx);
  const stored = ctx.suspectedMoveRef.current;
  const last = stored && isSameView(stored.view, view) ? stored : null;
  if (last && last.uci === move.uci && last.posKey !== posKey && !wasTakenBack(last)) {
    return { action: 'misread' };
  }
  // Counted per position, so two alternating misreads cannot keep buying checks.
  const spent = last?.posKey === posKey ? last.rechecks : 0;
  if (spent >= MAX_SUSPECTED_MOVE_RECHECKS) return { action: 'give_up' };
  ctx.suspectedMoveRef.current = {
    view,
    uci: move.uci,
    posKey,
    rechecks: spent + 1,
    unmovedKeys: unmovedKeysOf(move),
    unmovedInARow: 0,
  };
  return { action: 'recheck', n: spent + 1 };
}
