import type { GameClock, GameSyncSnapshot, PlayerColor } from '../types/index.ts';

type ClockSnapshot = Pick<
  GameSyncSnapshot,
  | 'clock'
  | 'clockUpdatedAtMs'
  | 'currentFen'
  | 'moveHistory'
  | 'pendingOpponent'
  | 'phase'
  | 'playerColor'
  | 'status'
>;

/**
 * Whose clock is running, or null when both stand still.
 *
 * The opponent's move counts from the moment it arrives, not from when the player has copied it
 * onto the wooden board, so a pending opponent move already means the player's time is running.
 */
export function getRunningClockColor(snapshot: ClockSnapshot): PlayerColor | null {
  if (!snapshot.clock || snapshot.status !== 'started') return null;
  if (snapshot.phase === 'IDLE' || snapshot.phase === 'GAME_OVER') return null;
  const plies = snapshot.moveHistory.length + (snapshot.pendingOpponent ? 1 : 0);
  // Lichess starts the clocks once both sides have moved
  if (plies < 2) return null;
  if (snapshot.pendingOpponent) return snapshot.playerColor;
  return snapshot.currentFen.split(' ')[1] === 'b' ? 'b' : 'w';
}

/** Time from which the running side's time should be counted, on top of `clock`. */
export interface ClockAnchor {
  clock: GameClock;
  /** Clock as the server last reported it, before local time was charged. */
  serverClock: GameClock;
  clockUpdatedAtMs: number;
  running: PlayerColor | null;
  sinceMs: number;
}

/**
 * Follow the clock between platform updates. When the turn passes without a fresh server clock
 * (the player's move was sent but not yet confirmed) the time used so far is charged to the side
 * that spent it.
 */
export function advanceClockAnchor(
  prev: ClockAnchor | null,
  snapshot: ClockSnapshot,
  nowMs: number
): ClockAnchor | null {
  if (!snapshot.clock || snapshot.clockUpdatedAtMs == null) return null;
  const running = getRunningClockColor(snapshot);
  // A draw offer or a reconnect can repeat the clock of the turn that is already running. That is
  // no new information, and must not hand back the time spent since.
  const isRepeat =
    prev !== null &&
    running !== null &&
    prev.running === running &&
    prev.serverClock.wtimeMs === snapshot.clock.wtimeMs &&
    prev.serverClock.btimeMs === snapshot.clock.btimeMs;
  if (isRepeat) return prev;
  if (!prev || prev.clockUpdatedAtMs !== snapshot.clockUpdatedAtMs) {
    return {
      clock: snapshot.clock,
      serverClock: snapshot.clock,
      clockUpdatedAtMs: snapshot.clockUpdatedAtMs,
      running,
      sinceMs: snapshot.clockUpdatedAtMs,
    };
  }
  if (prev.running === running) return prev;
  return { ...prev, clock: readClock(prev, nowMs), running, sinceMs: nowMs };
}

export function readClock(anchor: ClockAnchor, nowMs: number): GameClock {
  if (!anchor.running) return anchor.clock;
  const key = anchor.running === 'w' ? 'wtimeMs' : 'btimeMs';
  const elapsedMs = Math.max(0, nowMs - anchor.sinceMs);
  return { ...anchor.clock, [key]: Math.max(0, anchor.clock[key] - elapsedMs) };
}
