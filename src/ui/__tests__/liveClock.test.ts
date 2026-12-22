import { describe, expect, it } from 'vitest';
import type { GameSyncSnapshot, MoveDetail } from '../../types/index.ts';
import { advanceClockAnchor, getRunningClockColor, readClock } from '../liveClock.ts';

const W = 'x w - - 0 1';
const B = 'x b - - 0 1';
const ply = {} as MoveDetail;

const snap = (patch: Partial<GameSyncSnapshot> = {}) =>
  ({
    clock: { wtimeMs: 60_000, btimeMs: 90_000 },
    clockUpdatedAtMs: 1000,
    currentFen: W,
    moveHistory: [ply, ply],
    pendingOpponent: null,
    phase: 'YOUR_TURN',
    playerColor: 'w',
    status: 'started',
    ...patch,
  }) as GameSyncSnapshot;

describe('live Lichess clock', () => {
  it('stands still until both sides have moved, and after the game', () => {
    expect(getRunningClockColor(snap({ moveHistory: [ply] }))).toBeNull();
    expect(getRunningClockColor(snap({ phase: 'GAME_OVER' }))).toBeNull();
    expect(getRunningClockColor(snap({ status: 'resign' }))).toBeNull();
    expect(getRunningClockColor(snap({ clock: null }))).toBeNull();
  });

  it("runs the player's time as soon as the opponent's move arrives", () => {
    const s = snap({
      currentFen: B,
      phase: 'AWAITING_OPPONENT_EXECUTION',
      pendingOpponent: { move: ply } as GameSyncSnapshot['pendingOpponent'],
    });
    expect(getRunningClockColor(s)).toBe('w');
  });

  it('counts down the side to move and never goes below zero', () => {
    const anchor = advanceClockAnchor(null, snap(), 1000)!;
    expect(readClock(anchor, 11_000)).toMatchObject({ wtimeMs: 50_000, btimeMs: 90_000 });
    expect(readClock(anchor, 999_000).wtimeMs).toBe(0);
  });

  it('charges the thinking time to the player when their move is sent but not yet confirmed', () => {
    const mine = advanceClockAnchor(null, snap(), 1000);
    const sent = snap({ currentFen: B, phase: 'WAITING_OPPONENT_ONLINE' });
    const theirs = advanceClockAnchor(mine, sent, 6000)!;
    expect(readClock(theirs, 8000)).toMatchObject({ wtimeMs: 55_000, btimeMs: 88_000 });
  });

  it('does not give time back when a draw offer repeats the same clock', () => {
    const anchor = advanceClockAnchor(null, snap(), 1000);
    const repeated = advanceClockAnchor(anchor, snap({ clockUpdatedAtMs: 41_000 }), 41_000)!;
    expect(readClock(repeated, 41_000).wtimeMs).toBe(20_000);
  });

  it('snaps to each new server clock', () => {
    const old = advanceClockAnchor(null, snap(), 1000);
    const fresh = snap({ clock: { wtimeMs: 58_000, btimeMs: 90_000 }, clockUpdatedAtMs: 5000 });
    expect(readClock(advanceClockAnchor(old, fresh, 5000)!, 6000).wtimeMs).toBe(57_000);
  });
});
