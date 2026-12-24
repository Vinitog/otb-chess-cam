import { describe, expect, it } from 'vitest';
import { GameSyncStateMachine } from '../gameSyncStateMachine.ts';
import {
  STARTING_FEN,
  fenToBoardClasses,
  resolveUciMove,
  squareToIndex,
} from '../legalMoveTracker.ts';
import {
  PieceClassIndex,
  type AudioCue,
  type BoardObservation,
  type PieceClassId,
  type SquareName,
  type SquareProbabilities,
} from '../../types/index.ts';

function probsFromFen(
  fen: string,
  confidence = 0.96,
  overrides?: Partial<Record<SquareName, Partial<Record<PieceClassId, number>>>>
): SquareProbabilities {
  const classes = fenToBoardClasses(fen);
  const bg = (1 - confidence) / 12;
  const matrix: SquareProbabilities = classes.map((cls) => {
    const row = new Array<number>(13).fill(bg);
    row[cls] = confidence;
    return row;
  });
  if (overrides) {
    for (const [sq, custom] of Object.entries(overrides)) {
      if (!custom) continue;
      const idx = squareToIndex(sq);
      const row = new Array<number>(13).fill(0.001);
      for (const [clsStr, p] of Object.entries(custom)) {
        row[Number(clsStr)] = p ?? 0;
      }
      const sum = row.reduce((a, b) => a + b, 0);
      matrix[idx] = row.map((v) => v / sum);
    }
  }
  return matrix;
}

function obs(
  timestamp: number,
  fen: string,
  extra: Partial<BoardObservation> = {}
): BoardObservation {
  return {
    timestamp,
    isHandPresent: false,
    motionScore: 0.01,
    probs: probsFromFen(fen),
    confidence: 0.96,
    latencyMs: 10,
    engineId: 'sim',
    ...extra,
  };
}

describe('GameSyncStateMachine — Hands-free outgoing move & 1.5s physical undo window', () => {
  it('waits ~1s steady -> PENDING_SEND readout -> 1.5s undo window -> commits UCI to platform', () => {
    const submitted: string[] = [];
    const cues: AudioCue[] = [];
    const refFrames: string[] = [];

    const sm = new GameSyncStateMachine(
      { outgoingStabilityMs: 1000, undoWindowMs: 1500 },
      {
        onSubmitMove: (uci) => submitted.push(uci),
        onAudioCue: (cue) => cues.push(cue),
        onRequestReferenceFrame: (fen) => refFrames.push(fen),
      }
    );

    sm.startGame({
      gameId: 'g1',
      playerColor: 'w',
      opponentName: 'Maia-1500',
      nowMs: 0,
    });
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');

    const nf3 = resolveUciMove(STARTING_FEN, 'g1f3')!;

    // Steady frames for 800ms -> still YOUR_TURN
    sm.onObservation(obs(1000, nf3.fenAfter));
    sm.onObservation(obs(1800, nf3.fenAfter));
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm.getSnapshot().stabilityProgress).toBeCloseTo(0.8, 2);

    // At 2000ms (1000ms steady) -> enters PENDING_SEND with readout
    sm.onObservation(obs(2000, nf3.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(submitted).toEqual([]);
    const readout = cues.find((c) => c.type === 'PENDING_SEND_READOUT');
    expect(readout?.text).toBe('Sending Knight f3');

    // During undo window at +1000ms (t=3000) -> still PENDING_SEND, 500ms left
    sm.onObservation(obs(3000, nf3.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.remainingUndoMs).toBe(500);
    expect(submitted).toEqual([]);

    // At +1500ms (t=3500) -> commits UCI and transitions to WAITING_OPPONENT_ONLINE
    sm.onObservation(obs(3500, nf3.fenAfter));
    expect(sm.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');
    expect(submitted).toEqual(['g1f3']);
    expect(cues.some((c) => c.type === 'MOVE_SENT' && c.uci === 'g1f3')).toBe(true);
    expect(sm.getSnapshot().currentFen).toBe(nf3.fenAfter);
    expect(refFrames.at(-1)).toBe(nf3.fenAfter);
  });

  it('cancels PENDING_SEND if user reaches in and physically returns piece to S_curr within 1.5s', () => {
    const submitted: string[] = [];
    const cues: AudioCue[] = [];

    const sm = new GameSyncStateMachine(
      { outgoingStabilityMs: 1000, undoWindowMs: 1500 },
      {
        onSubmitMove: (uci) => submitted.push(uci),
        onAudioCue: (cue) => cues.push(cue),
      }
    );

    sm.startGame({ gameId: 'g2', playerColor: 'w', nowMs: 0 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;

    // Trigger PENDING_SEND
    sm.onObservation(obs(1000, e4.fenAfter));
    sm.onObservation(obs(2000, e4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');

    // At t=2800 (800ms elapsed), user puts hand back in frame to take back piece
    sm.onObservation(obs(2800, e4.fenAfter));
    expect(sm.getSnapshot().pendingOutgoing?.remainingUndoMs).toBe(700);

    // Hand occludes board across t=3000..4200 -> countdown pauses cleanly so move isn't prematurely sent!
    sm.onObservation(obs(3000, e4.fenAfter, { isHandPresent: true }));
    sm.tick(4200);
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.pausedByHand).toBe(true);
    expect(submitted).toEqual([]);

    // Hand clears and board is back to STARTING_FEN (S_curr) -> SEND_CANCELED!
    sm.onObservation(obs(4400, STARTING_FEN));
    sm.onObservation(obs(4700, STARTING_FEN));
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm.getSnapshot().pendingOutgoing).toBeNull();
    expect(submitted).toEqual([]);
    expect(cues.some((c) => c.type === 'SEND_CANCELED' && c.uci === 'e2e4')).toBe(true);
  });

  it('keeps a manual Cancel sticky while the piece is still on the target square', () => {
    const submitted: string[] = [];
    const sm = new GameSyncStateMachine(
      { outgoingStabilityMs: 1000, undoWindowMs: 1500 },
      { onSubmitMove: (uci) => submitted.push(uci) }
    );
    sm.startGame({ gameId: 'g-cancel', playerColor: 'w', nowMs: 0 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const d4 = resolveUciMove(STARTING_FEN, 'd2d4')!;

    sm.onObservation(obs(1000, e4.fenAfter));
    sm.onObservation(obs(2000, e4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');

    // Player taps Cancel without touching the board
    sm.cancelPendingSend(2200);
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');

    // Board unchanged for many seconds: e2e4 must NOT re-enter PENDING_SEND or be submitted
    for (let t = 2300; t <= 8000; t += 300) {
      sm.onObservation(obs(t, e4.fenAfter));
      sm.tick(t);
    }
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm.getSnapshot().candidateMove).toBeNull();
    expect(submitted).toEqual([]);

    // Player resets the pawn (STAY) and then plays a different move -> normal flow resumes
    sm.onObservation(obs(8300, STARTING_FEN));
    sm.onObservation(obs(9000, d4.fenAfter));
    sm.onObservation(obs(10000, d4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.move.uci).toBe('d2d4');
  });

  it('allows re-playing the canceled move after the board returned to the start position', () => {
    const sm = new GameSyncStateMachine({ outgoingStabilityMs: 1000, undoWindowMs: 1500 }, {});
    sm.startGame({ gameId: 'g-cancel2', playerColor: 'w', nowMs: 0 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    sm.onObservation(obs(1000, e4.fenAfter));
    sm.onObservation(obs(2000, e4.fenAfter));
    sm.cancelPendingSend(2100);
    sm.onObservation(obs(2500, STARTING_FEN));
    sm.onObservation(obs(3000, e4.fenAfter));
    sm.onObservation(obs(4000, e4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.move.uci).toBe('e2e4');
  });

  it('keeps manual Cancel sticky across a single-frame alternate candidate flicker and clears it on VLM pending or next turn', () => {
    const submitted: string[] = [];
    const sm = new GameSyncStateMachine(
      { outgoingStabilityMs: 1000, undoWindowMs: 1500 },
      { onSubmitMove: (uci) => submitted.push(uci) }
    );
    sm.startGame({ gameId: 'g-cancel-edge', playerColor: 'w', nowMs: 0 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const d4 = resolveUciMove(STARTING_FEN, 'd2d4')!;

    // Trigger and cancel e2e4
    sm.onObservation(obs(1000, e4.fenAfter));
    sm.onObservation(obs(2000, e4.fenAfter));
    sm.cancelPendingSend(2100);
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');

    // A single transient flicker to d2d4 must NOT wipe sticky cancel for e2e4
    sm.onObservation(obs(2200, d4.fenAfter));
    sm.onObservation(obs(2300, e4.fenAfter));
    sm.onObservation(obs(3500, e4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(submitted).toEqual([]);

    // VLM enters PENDING_SEND for d2d4 -> clears stale e2e4 cancel; switching to e2e4 works after stability
    expect(sm.startPendingSendFromVlm('d2d4', 3600).result.ok).toBe(true);
    sm.onObservation(obs(3700, e4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    sm.onObservation(obs(3800, e4.fenAfter));
    sm.onObservation(obs(4900, e4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.move.uci).toBe('e2e4');

    // Cancel g1f3, then advance a full turn via multi-ply catch-up -> g1f3 is allowed on the next turn
    sm.reset();
    sm.startGame({ gameId: 'g-cancel-turn', playerColor: 'w', nowMs: 0 });
    const nf3 = resolveUciMove(STARTING_FEN, 'g1f3')!;
    sm.onObservation(obs(1000, nf3.fenAfter));
    sm.onObservation(obs(2000, nf3.fenAfter));
    sm.cancelPendingSend(2100);

    sm.onPlatformEvent(
      { type: 'gameState', gameId: 'g-cancel-turn', moves: ['e2e4', 'e7e5'], status: 'started' },
      2500
    );
    sm.confirmOpponentMoveManually(2600);
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');

    const nf3Turn2 = resolveUciMove(sm.getSnapshot().currentFen, 'g1f3')!;
    sm.onObservation(obs(3000, nf3Turn2.fenAfter));
    sm.onObservation(obs(4100, nf3Turn2.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.move.uci).toBe('g1f3');
  });

  it('pauses PENDING_SEND tick() instead of blindly committing when observations go stale (e.g. backgrounded tab)', () => {
    const submitted: string[] = [];
    const sm = new GameSyncStateMachine(
      { outgoingStabilityMs: 1000, undoWindowMs: 1500 },
      { onSubmitMove: (uci) => submitted.push(uci) }
    );
    sm.startGame({ gameId: 'g-stale-tick', playerColor: 'w', nowMs: 0 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;

    sm.onObservation(obs(1000, e4.fenAfter));
    sm.onObservation(obs(2000, e4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');

    // No fresh observations arrive and wall clock jumps by 5s (tab backgrounded / camera stalled)
    sm.tick(7000);
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(submitted).toEqual([]);
  });
});

describe('GameSyncStateMachine — Incoming opponent move verification, repeats, and mismatch recovery', () => {
  it('announces opponent move, repeats every 6s, locks outgoing moves, and confirms placement', () => {
    const cues: AudioCue[] = [];
    const submitted: string[] = [];

    const sm = new GameSyncStateMachine(
      {
        outgoingStabilityMs: 900,
        undoWindowMs: 1500,
        repeatOpponentMoveMs: 6000,
        opponentVerifyStabilityMs: 350,
      },
      {
        onAudioCue: (cue) => cues.push(cue),
        onSubmitMove: (uci) => submitted.push(uci),
      }
    );

    // Start as White after 1. e4 already played (waiting for Black)
    sm.startGame({
      gameId: 'g3',
      playerColor: 'w',
      moves: ['e2e4'],
      nowMs: 0,
    });
    expect(sm.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');
    const fenAfterE4 = sm.getSnapshot().currentFen;

    // Platform delivers Black's response 1... Nf6 (g8f6)
    sm.onPlatformEvent(
      {
        type: 'gameState',
        gameId: 'g3',
        moves: ['e2e4', 'g8f6'],
        status: 'started',
      },
      1000
    );

    expect(sm.getSnapshot().phase).toBe('AWAITING_OPPONENT_EXECUTION');
    const announce = cues.find((c) => c.type === 'ANNOUNCE_OPPONENT_MOVE');
    expect(announce?.text).toBe('Knight from g8 to f6');

    // Outgoing manual move is strictly locked while awaiting opponent placement!
    const blocked = sm.submitManualMove('g1f3', 1500);
    expect(blocked.result.ok).toBe(false);
    expect(submitted).toEqual([]);

    // Board still at S_prev -> repeat fires at t=7000 (+6000ms)
    sm.onObservation(obs(4000, fenAfterE4));
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(0);

    sm.tick(7000);
    const repeats = cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE');
    expect(repeats).toHaveLength(1);
    expect(repeats[0].text).toBe('Knight from g8 to f6');

    // Player physically executes Black's g8->f6 on the board
    const nf6 = resolveUciMove(fenAfterE4, 'g8f6')!;
    sm.onObservation(obs(8000, nf6.fenAfter));
    expect(sm.getSnapshot().phase).toBe('AWAITING_OPPONENT_EXECUTION');

    // Steady for >=350ms -> confirms and transitions to YOUR_TURN!
    sm.onObservation(obs(8400, nf6.fenAfter));
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm.getSnapshot().currentFen).toBe(nf6.fenAfter);
    expect(cues.some((c) => c.type === 'CONFIRM_OPPONENT_PLACED')).toBe(true);
  });

  it('detects wrong-square mismatch after 1.5s settle, stays locked, and recovers when fixed', () => {
    const cues: AudioCue[] = [];
    const sm = new GameSyncStateMachine(
      {
        mismatchSettleMs: 1500,
        opponentVerifyStabilityMs: 300,
      },
      { onAudioCue: (cue) => cues.push(cue) }
    );

    sm.startGame({ gameId: 'g4', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    const fenAfterE4 = sm.getSnapshot().currentFen;
    const expected = resolveUciMove(fenAfterE4, 'g8f6')!;

    sm.receiveOpponentMove('g8f6', 1000);
    expect(sm.getSnapshot().phase).toBe('AWAITING_OPPONENT_EXECUTION');

    // User accidentally puts Black Knight on h6 instead of f6!
    const wrongBoardProbs = probsFromFen(fenAfterE4, 0.96, {
      g8: { [PieceClassIndex.Empty]: 0.96 },
      h6: { [PieceClassIndex.bN]: 0.96 },
    });

    // Settled for 1000ms -> not yet MISMATCH_RECOVERY
    sm.onObservation({
      timestamp: 2000,
      isHandPresent: false,
      motionScore: 0.01,
      probs: wrongBoardProbs,
      confidence: 0.95,
      latencyMs: 10,
      engineId: 'sim',
    });
    sm.onObservation({
      timestamp: 3000,
      isHandPresent: false,
      motionScore: 0.01,
      probs: wrongBoardProbs,
      confidence: 0.95,
      latencyMs: 10,
      engineId: 'sim',
    });
    expect(sm.getSnapshot().phase).toBe('AWAITING_OPPONENT_EXECUTION');

    // At t=3600 (1600ms >= 1500ms) -> MISMATCH_RECOVERY + targeted warning!
    sm.onObservation({
      timestamp: 3600,
      isHandPresent: false,
      motionScore: 0.01,
      probs: wrongBoardProbs,
      confidence: 0.95,
      latencyMs: 10,
      engineId: 'sim',
    });
    expect(sm.getSnapshot().phase).toBe('MISMATCH_RECOVERY');
    const warn = cues.find((c) => c.type === 'MISMATCH_WARNING');
    expect(warn).toBeDefined();
    expect(warn?.text).toContain('f6');
    expect(sm.getSnapshot().mismatch?.wrongSquares).toContain('f6');

    // Still locked against outgoing moves
    expect(sm.submitManualMove('g1f3', 3700).result.ok).toBe(false);

    // User fixes the Knight from h6 to f6 -> confirmed!
    sm.onObservation(obs(4500, expected.fenAfter));
    sm.onObservation(obs(4900, expected.fenAfter));
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm.getSnapshot().mismatch).toBeNull();
    expect(cues.some((c) => c.type === 'CONFIRM_OPPONENT_PLACED')).toBe(true);
  });

  it('emits targeted castling hint if player forgets to move the rook during opponent castling', () => {
    const cues: AudioCue[] = [];
    const sm = new GameSyncStateMachine(
      { mismatchSettleMs: 1500, opponentVerifyStabilityMs: 300 },
      { onAudioCue: (cue) => cues.push(cue) }
    );

    const fen = 'r3k2r/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
    sm.startGame({ gameId: 'g5', playerColor: 'w', initialFen: fen, nowMs: 0 });
    sm.receiveOpponentMove('e8g8', 500);

    // User moves Black King e8->g8 but forgets Rook h8->f8
    const kingOnlyProbs = probsFromFen(fen, 0.96, {
      e8: { [PieceClassIndex.Empty]: 0.96 },
      g8: { [PieceClassIndex.bK]: 0.96 },
    });

    sm.onObservation({
      timestamp: 1000,
      isHandPresent: false,
      motionScore: 0.01,
      probs: kingOnlyProbs,
      confidence: 0.95,
      latencyMs: 10,
      engineId: 'sim',
    });
    sm.onObservation({
      timestamp: 2600,
      isHandPresent: false,
      motionScore: 0.01,
      probs: kingOnlyProbs,
      confidence: 0.95,
      latencyMs: 10,
      engineId: 'sim',
    });

    expect(sm.getSnapshot().phase).toBe('MISMATCH_RECOVERY');
    const warn = cues.find((c) => c.type === 'MISMATCH_WARNING');
    expect(warn?.text).toContain('Rook from h8 to f8');
    expect(sm.getSnapshot().mismatch?.isPartialCastle).toBe(true);

    // Manual override also recovers cleanly
    sm.confirmOpponentMoveManually(3000);
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
  });
});

describe('GameSyncStateMachine — TIME_SCRAMBLE escape hatch & edge cases', () => {
  it('bypasses CV lock cleanly in TIME_SCRAMBLE, submits 2D moves immediately, and resumes CV on exit', () => {
    const submitted: string[] = [];
    const cues: AudioCue[] = [];

    const sm = new GameSyncStateMachine(
      {},
      {
        onSubmitMove: (uci) => submitted.push(uci),
        onAudioCue: (cue) => cues.push(cue),
      }
    );

    sm.startGame({ gameId: 'g6', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    sm.receiveOpponentMove('e7e5', 1000);
    expect(sm.getSnapshot().phase).toBe('AWAITING_OPPONENT_EXECUTION');

    // Enter TIME_SCRAMBLE while opponent's e7e5 was still unverified on the physical board
    sm.enterTimeScramble(1200);
    expect(sm.getSnapshot().phase).toBe('TIME_SCRAMBLE');
    expect(sm.getSnapshot().isTimeScramble).toBe(true);
    expect(sm.getSnapshot().pendingOpponent).toBeNull();
    // Logical FEN must now include e7e5 so White can play immediately on the 2D board
    expect(sm.getSnapshot().moveHistory.map((m) => m.uci)).toEqual(['e2e4', 'e7e5']);

    // Submit manual move g1f3 immediately without CV wait
    const { result } = sm.submitManualMove('g1f3', 1300);
    expect(result.ok).toBe(true);
    expect(submitted).toEqual(['g1f3']);
    expect(sm.getSnapshot().phase).toBe('TIME_SCRAMBLE');

    // Opponent responds b8c6 during TIME_SCRAMBLE -> announces & updates FEN immediately without locking
    sm.receiveOpponentMove('b8c6', 2000);
    expect(sm.getSnapshot().phase).toBe('TIME_SCRAMBLE');
    expect(sm.getSnapshot().moveHistory.map((m) => m.uci)).toEqual([
      'e2e4',
      'e7e5',
      'g1f3',
      'b8c6',
    ]);
    expect(cues.some((c) => c.type === 'ANNOUNCE_OPPONENT_MOVE' && c.uci === 'b8c6')).toBe(true);

    // Exit TIME_SCRAMBLE -> back to YOUR_TURN with reference frame refresh requested
    sm.exitTimeScramble();
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm.getSnapshot().needsReferenceRefresh).toBe(true);
  });

  it('handles playing as Black, platform moveRejected rollback, and checkmate GAME_OVER', () => {
    const cues: AudioCue[] = [];
    const sm = new GameSyncStateMachine({}, { onAudioCue: (cue) => cues.push(cue) });

    // Playing Black -> starts in WAITING_OPPONENT_ONLINE
    sm.startGame({ gameId: 'g7', playerColor: 'b', nowMs: 0 });
    expect(sm.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');

    // Opponent (White) plays e2e4 -> confirm manually -> now Black's turn
    sm.receiveOpponentMove('e2e4', 100);
    sm.confirmOpponentMoveManually(200);
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');

    const fenBeforeBlackMove = sm.getSnapshot().currentFen;
    sm.submitManualMove('e7e5', 300);
    expect(sm.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');

    // Platform rejects move -> rolls back FEN to before move and returns to YOUR_TURN
    sm.onPlatformEvent(
      { type: 'moveRejected', gameId: 'g7', uci: 'e7e5', reason: 'Network conflict' },
      400
    );
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm.getSnapshot().currentFen).toBe(fenBeforeBlackMove);

    // Fool's mate checkmate detection
    const smMate = new GameSyncStateMachine({}, { onAudioCue: (cue) => cues.push(cue) });
    smMate.startGame({
      gameId: 'g8',
      playerColor: 'b',
      moves: ['f2f3', 'e7e5', 'g2g4'],
      nowMs: 0,
    });
    expect(smMate.getSnapshot().phase).toBe('YOUR_TURN');
    smMate.submitManualMove('d8h4', 500);
    expect(smMate.getSnapshot().phase).toBe('GAME_OVER');
    expect(smMate.getSnapshot().status).toBe('mate');
    expect(smMate.getSnapshot().winner).toBe('b');
    expect(cues.some((c) => c.type === 'GAME_EVENT' && c.text.includes('Checkmate'))).toBe(true);
  });
});

describe('GameSyncStateMachine — Calm repeats & fast back-to-back play', () => {
  it('defaults to 12s repeats, defers repeats during hand/LLM checks, and never repeats once board changed', () => {
    const cues: AudioCue[] = [];
    const sm = new GameSyncStateMachine({}, { onAudioCue: (cue) => cues.push(cue) });
    expect(sm.getConfig().repeatOpponentMoveMs).toBe(12000);

    sm.startGame({ gameId: 'g-calm', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    const fenAfterE4 = sm.getSnapshot().currentFen;
    sm.receiveOpponentMove('g8f6', 1000);

    // At t=8000 (7s elapsed < 12s) -> no repeat yet
    sm.onObservation(obs(8000, fenAfterE4));
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(0);

    // Explicit deferral (e.g. while AI vision is checking) pushes repeat forward cleanly
    sm.deferOpponentRepeat(10000);
    sm.tick(15000);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(0);

    // Hand in frame suppresses repeat and grants post-hand breathing room
    sm.onObservation(obs(21500, fenAfterE4, { isHandPresent: true }));
    sm.tick(22500);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(0);

    // Once user starts settling a wrong board (mismatch settling), tick must NOT emit repeat
    const wrongBoardProbs = probsFromFen(fenAfterE4, 0.96, {
      g8: { [PieceClassIndex.Empty]: 0.96 },
      h6: { [PieceClassIndex.bN]: 0.96 },
    });
    sm.onObservation({
      timestamp: 26000,
      isHandPresent: false,
      motionScore: 0.01,
      probs: wrongBoardProbs,
      confidence: 0.95,
      latencyMs: 10,
      engineId: 'sim',
    });
    sm.tick(26500);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(0);
  });

  it('handles fast back-to-back opponent move + player reply seamlessly (commit and physical undo)', () => {
    const submitted: string[] = [];
    const cues: AudioCue[] = [];
    const refFrames: string[] = [];

    const sm = new GameSyncStateMachine(
      { outgoingStabilityMs: 800, undoWindowMs: 1500 },
      {
        onSubmitMove: (uci) => submitted.push(uci),
        onAudioCue: (cue) => cues.push(cue),
        onRequestReferenceFrame: (fen) => refFrames.push(fen),
      }
    );

    sm.startGame({ gameId: 'g-fast', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    const fenAfterE4 = sm.getSnapshot().currentFen;
    const nf6 = resolveUciMove(fenAfterE4, 'g8f6')!;
    const d4 = resolveUciMove(nf6.fenAfter, 'd2d4')!;

    sm.receiveOpponentMove('g8f6', 1000);

    // User immediately plays BOTH opponent's Nf6 AND their own d4 without pausing!
    sm.onObservation(obs(1500, d4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('AWAITING_OPPONENT_EXECUTION');
    expect(sm.getSnapshot().candidateMove?.uci).toBe('d2d4');

    // Stabilizes for 800ms -> confirms Nf6 and enters PENDING_SEND for d4
    sm.onObservation(obs(2350, d4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.move.uci).toBe('d2d4');
    expect(cues.some((c) => c.type === 'CONFIRM_OPPONENT_PLACED' && c.uci === 'g8f6')).toBe(true);
    expect(cues.some((c) => c.type === 'PENDING_SEND_READOUT' && c.uci === 'd2d4')).toBe(true);

    // If user takes back d4 during undo window (board returns to post-Nf6 position S_1):
    sm.onObservation(obs(2900, nf6.fenAfter));
    sm.onObservation(obs(3200, nf6.fenAfter));
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm.getSnapshot().currentFen).toBe(nf6.fenAfter);
    expect(submitted).toEqual([]);
    expect(cues.some((c) => c.type === 'SEND_CANCELED' && c.uci === 'd2d4')).toBe(true);
    expect(refFrames.at(-1)).toBe(nf6.fenAfter);

    // Second scenario: fast play commits through undo window cleanly
    const sm2 = new GameSyncStateMachine(
      { outgoingStabilityMs: 600, undoWindowMs: 1000 },
      { onSubmitMove: (uci) => submitted.push(uci) }
    );
    sm2.startGame({ gameId: 'g-fast2', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    sm2.receiveOpponentMove('g8f6', 1000);
    sm2.onObservation(obs(1200, d4.fenAfter));
    sm2.onObservation(obs(1900, d4.fenAfter));
    expect(sm2.getSnapshot().phase).toBe('PENDING_SEND');
    sm2.onObservation(obs(3000, d4.fenAfter));
    expect(sm2.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');
    expect(submitted).toEqual(['d2d4']);
    expect(sm2.getSnapshot().currentFen).toBe(d4.fenAfter);

    // Third scenario: VLM-assisted confirmOpponentAndSubmitPlayerMove
    const sm3 = new GameSyncStateMachine({}, { onSubmitMove: (uci) => submitted.push(uci) });
    sm3.startGame({ gameId: 'g-fast3', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    sm3.receiveOpponentMove('g8f6', 1000);
    const res = sm3.confirmOpponentAndSubmitPlayerMove('d2d4', 1500);
    expect(res.result.ok).toBe(true);
    expect(sm3.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');
    expect(sm3.getSnapshot().currentFen).toBe(d4.fenAfter);
    expect(submitted).toEqual(['d2d4', 'd2d4']);

    // Fourth scenario: VLM-assisted confirmOpponentAndStartPendingSend enters cancelable PENDING_SEND
    const sm4 = new GameSyncStateMachine(
      { undoWindowMs: 1500 },
      { onSubmitMove: (uci) => submitted.push(uci) }
    );
    sm4.startGame({ gameId: 'g-fast4', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    sm4.receiveOpponentMove('g8f6', 1000);
    const pendingRes = sm4.confirmOpponentAndStartPendingSend('d2d4', 1500);
    expect(pendingRes.result.ok).toBe(true);
    expect(sm4.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm4.getSnapshot().pendingOutgoing?.move.uci).toBe('d2d4');
    const cancelActions = sm4.cancelPendingSend(2000);
    expect(sm4.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm4.getSnapshot().currentFen).toBe(nf6.fenAfter);
    // Must NOT snapshot physical S_2 board as reference for S_1 before user undoes their reply!
    expect(cancelActions.some((a) => a.type === 'REQUEST_REFERENCE_FRAME')).toBe(false);
    // Once physical board returns to S_1 (nf6.fenAfter), reference frame IS requested cleanly
    const afterReturnActions = sm4.onObservation(obs(2300, nf6.fenAfter));
    expect(
      afterReturnActions.some(
        (a) => a.type === 'REQUEST_REFERENCE_FRAME' && a.fen === nf6.fenAfter
      )
    ).toBe(true);
  });

  it('applies exponential backoff (1x, 2x, 4x...) to opponent move repeats and mismatch warnings', () => {
    const cues: AudioCue[] = [];
    const sm = new GameSyncStateMachine(
      { repeatOpponentMoveMs: 10000, mismatchSettleMs: 1000, mismatchRepeatMs: 8000 },
      { onAudioCue: (cue) => cues.push(cue) }
    );

    sm.startGame({ gameId: 'g-backoff', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    const fenAfterE4 = sm.getSnapshot().currentFen;
    sm.receiveOpponentMove('g8f6', 1000);

    // 1st repeat at +10s (t=11000)
    sm.tick(10999);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(0);
    sm.tick(11000);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(1);

    // 2nd repeat requires +20s (t=31000), NOT +10s (t=21000)
    sm.tick(21000);
    sm.tick(30999);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(1);
    sm.tick(31000);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(2);

    // 3rd repeat requires +40s (t=71000)
    sm.tick(65000);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(2);
    sm.tick(71000);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(3);

    // Now test mismatch warning exponential backoff (8s -> 16s -> 32s)
    const wrongProbs = probsFromFen(fenAfterE4, 0.96, {
      g8: { [PieceClassIndex.Empty]: 0.96 },
      h6: { [PieceClassIndex.bN]: 0.96 },
    });
    const wrongObs = (ts: number) => ({
      timestamp: ts,
      isHandPresent: false,
      motionScore: 0.01,
      probs: wrongProbs,
      confidence: 0.95,
      latencyMs: 10,
      engineId: 'sim',
    });

    // Settles at t=80000 -> 1st mismatch warning at t=81000
    sm.onObservation(wrongObs(80000));
    sm.onObservation(wrongObs(81000));
    expect(cues.filter((c) => c.type === 'MISMATCH_WARNING')).toHaveLength(1);

    // 2nd mismatch warning at +8s (t=89000)
    sm.onObservation(wrongObs(88500));
    expect(cues.filter((c) => c.type === 'MISMATCH_WARNING')).toHaveLength(1);
    sm.onObservation(wrongObs(89000));
    expect(cues.filter((c) => c.type === 'MISMATCH_WARNING')).toHaveLength(2);

    // 3rd mismatch warning requires +16s (t=105000), NOT +8s (t=97000)
    sm.onObservation(wrongObs(97000));
    sm.onObservation(wrongObs(104500));
    expect(cues.filter((c) => c.type === 'MISMATCH_WARNING')).toHaveLength(2);
    sm.onObservation(wrongObs(105000));
    expect(cues.filter((c) => c.type === 'MISMATCH_WARNING')).toHaveLength(3);
  });

  it('routes VLM-detected player moves through spoken cancelable PENDING_SEND and allows physical STAY undo', () => {
    const cues: AudioCue[] = [];
    const submitted: string[] = [];
    const fen = 'rn1q1rk1/pp3ppp/2pbpn2/6B1/3PN3/3Q1N2/PPP2PPP/R4RK1 b - - 5 11';
    const sm = new GameSyncStateMachine(
      { undoWindowMs: 1500 },
      {
        onAudioCue: (cue) => cues.push(cue),
        onSubmitMove: (uci) => submitted.push(uci),
      }
    );

    sm.startGame({
      gameId: 'g-vlm-pending',
      playerColor: 'b',
      initialFen: fen,
      moves: [],
      nowMs: 0,
    });
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');

    // VLM detects Be7 (d6e7) -> enters PENDING_SEND with spoken readout and source='vlm'
    const startRes = sm.startPendingSendFromVlm('d6e7', 1000);
    expect(startRes.result.ok).toBe(true);
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.source).toBe('vlm');
    expect(sm.getSnapshot().pendingOutgoing?.move.uci).toBe('d6e7');
    expect(
      cues.some((c) => c.type === 'PENDING_SEND_READOUT' && c.text.includes('Bishop e7'))
    ).toBe(true);

    // Uncertain/ambiguous local CV observation (the reason VLM escalated) still advances VLM countdown
    const uncertainMovedObs = (ts: number, extra: Partial<BoardObservation> = {}): BoardObservation => ({
      timestamp: ts,
      isHandPresent: false,
      motionScore: 0.01,
      probs: probsFromFen(fen, 0.96, {
        d6: { [PieceClassIndex.Empty]: 0.95 },
        e7: { [PieceClassIndex.bQ]: 0.52, [PieceClassIndex.bB]: 0.45 },
      }),
      confidence: 0.85,
      latencyMs: 10,
      engineId: 'hybrid-neural',
      ...extra,
    });

    sm.onObservation(uncertainMovedObs(1500));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.remainingUndoMs).toBe(1000);

    // Hand entering frame pauses the countdown
    sm.onObservation(uncertainMovedObs(2000, { isHandPresent: true }));
    expect(sm.getSnapshot().pendingOutgoing?.pausedByHand).toBe(true);
    sm.tick(4000);
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(submitted).toHaveLength(0);

    // Hand clears and remaining 1000ms elapses -> commits cleanly with REQUEST_REFERENCE_FRAME
    sm.onObservation(uncertainMovedObs(4100, { isHandPresent: false }));
    sm.onObservation(uncertainMovedObs(4600, { isHandPresent: false }));
    const commitActions = sm.tick(5200);
    expect(sm.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');
    expect(submitted).toEqual(['d6e7']);
    expect(commitActions.some((a) => a.type === 'REQUEST_REFERENCE_FRAME')).toBe(true);

    // Second scenario: user physically undoes a VLM-detected move (board returns to STAY) -> cancels!
    const submittedUndo: string[] = [];
    const smUndo = new GameSyncStateMachine(
      { undoWindowMs: 1500 },
      { onSubmitMove: (uci) => submittedUndo.push(uci) }
    );
    smUndo.startGame({
      gameId: 'g-vlm-stay-undo',
      playerColor: 'b',
      initialFen: fen,
      moves: [],
      nowMs: 0,
    });
    expect(smUndo.startPendingSendFromVlm('d6e7', 1000).result.ok).toBe(true);
    smUndo.onObservation(obs(1400, fen));
    const undoActions = smUndo.onObservation(obs(1700, fen));
    expect(smUndo.getSnapshot().phase).toBe('YOUR_TURN');
    expect(smUndo.getSnapshot().pendingOutgoing).toBeNull();
    expect(submittedUndo).toHaveLength(0);
    expect(
      undoActions.some((a) => a.type === 'AUDIO_CUE' && a.cue.type === 'SEND_CANCELED')
    ).toBe(true);

    // Third scenario: user hears wrong VLM move ("Sending Knight d7") and cancels manually
    const submitted2: string[] = [];
    const sm2 = new GameSyncStateMachine(
      { undoWindowMs: 1500 },
      { onSubmitMove: (uci) => submitted2.push(uci) }
    );
    sm2.startGame({
      gameId: 'g-vlm-cancel',
      playerColor: 'b',
      initialFen: fen,
      moves: [],
      nowMs: 0,
    });
    const wrongRes = sm2.startPendingSendFromVlm('b8d7', 1000);
    expect(wrongRes.result.ok).toBe(true);
    expect(sm2.getSnapshot().phase).toBe('PENDING_SEND');
    const cancelActions = sm2.cancelPendingSend(1400);
    expect(sm2.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm2.getSnapshot().currentFen).toBe(fen);
    expect(submitted2).toHaveLength(0);
    expect(
      cancelActions.some((a) => a.type === 'AUDIO_CUE' && a.cue.type === 'SEND_CANCELED')
    ).toBe(true);
  });

  it('ignores stale gameState, moveRejected, and gameOver events while IDLE after reset()', () => {
    const cues: AudioCue[] = [];
    const sm = new GameSyncStateMachine({}, { onAudioCue: (cue) => cues.push(cue) });

    sm.startGame({
      gameId: 'maia3-1',
      playerColor: 'w',
      moves: ['e2e4', 'e7e5'],
      nowMs: 1000,
    });
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');

    // Return to Home
    sm.reset();
    cues.length = 0;
    expect(sm.getSnapshot().phase).toBe('IDLE');
    expect(sm.getSnapshot().gameId).toBeNull();

    // Stale clock-tick gameState from old game must NOT jump back to board or announce moves
    const stateActions = sm.onPlatformEvent(
      {
        type: 'gameState',
        gameId: 'maia3-1',
        moves: ['e2e4', 'e7e5'],
        status: 'started',
      },
      1500
    );
    expect(stateActions).toEqual([]);
    expect(sm.getSnapshot().phase).toBe('IDLE');
    expect(sm.getSnapshot().moveHistory).toHaveLength(0);
    expect(sm.getSnapshot().pendingOpponent).toBeNull();
    expect(cues).toHaveLength(0);

    // Stale moveRejected & gameOver while IDLE must also be ignored
    expect(
      sm.onPlatformEvent(
        { type: 'moveRejected', gameId: 'maia3-1', uci: 'g1f3', reason: 'stale' },
        1600
      )
    ).toEqual([]);
    expect(
      sm.onPlatformEvent({ type: 'gameOver', gameId: 'maia3-1', status: 'outoftime' }, 1700)
    ).toEqual([]);
    expect(sm.getSnapshot().phase).toBe('IDLE');
    expect(cues).toHaveLength(0);
  });

  it('disables automatic opponent move repeat reminders cleanly when repeatOpponentMoveMs is 0 (Off)', () => {
    const cues: AudioCue[] = [];
    const sm = new GameSyncStateMachine(
      { repeatOpponentMoveMs: 0, opponentVerifyStabilityMs: 300 },
      { onAudioCue: (cue) => cues.push(cue) }
    );

    sm.startGame({ gameId: 'g-repeat-off', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    const fenAfterE4 = sm.getSnapshot().currentFen;
    sm.receiveOpponentMove('g8f6', 1000);

    // Initial announcement must still fire once
    expect(cues.filter((c) => c.type === 'ANNOUNCE_OPPONENT_MOVE')).toHaveLength(1);
    expect(sm.getSnapshot().pendingOpponent?.nextRepeatAtMs).toBeUndefined();

    // Long ticks, untouched observations, and hand occlusion must NEVER emit REPEAT_OPPONENT_MOVE
    sm.tick(15_000);
    sm.onObservation(obs(30_000, fenAfterE4));
    sm.onObservation(obs(45_000, fenAfterE4, { isHandPresent: true }));
    sm.onObservation(obs(60_000, fenAfterE4));
    sm.tick(300_000);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(0);

    // Turning reminders back on via updateConfig resumes repeats cleanly
    sm.updateConfig({ repeatOpponentMoveMs: 10_000 });
    sm.tick(310_000);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(1);

    // Turning back off silences subsequent repeats again
    sm.updateConfig({ repeatOpponentMoveMs: 0 });
    sm.tick(500_000);
    expect(cues.filter((c) => c.type === 'REPEAT_OPPONENT_MOVE')).toHaveLength(1);

    // Opponent move verification still works normally
    const nf6 = resolveUciMove(fenAfterE4, 'g8f6')!;
    sm.onObservation(obs(501_000, nf6.fenAfter));
    sm.onObservation(obs(501_400, nf6.fenAfter));
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
  });
});

describe('GameSyncStateMachine — Adversarial review regressions (C3/M2, C5, M1, L2)', () => {
  it('guards moveRejected against stale/mismatched UCIs and rolls back optimistic GAME_OVER without poisoning reference', () => {
    const sm = new GameSyncStateMachine();
    sm.startGame({ gameId: 'g-c3', playerColor: 'w', nowMs: 0 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;

    sm.submitManualMove('e2e4', 100);
    expect(sm.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');

    // Mismatched UCI must NOT roll back e2e4
    sm.onPlatformEvent(
      { type: 'moveRejected', gameId: 'g-c3', uci: 'd2d4', reason: 'stale other move' },
      150
    );
    expect(sm.getSnapshot().currentFen).toBe(e4.fenAfter);
    expect(sm.getSnapshot().moveHistory.map((m) => m.uci)).toEqual(['e2e4']);

    // Server confirms e2e4 via gameState -> clears lastCommittedBeforeFen/lastCommittedUci
    sm.onPlatformEvent(
      { type: 'gameState', gameId: 'g-c3', moves: ['e2e4'], status: 'started' },
      200
    );
    // Late duplicate moveRejected for already-confirmed e2e4 must NOT corrupt state
    sm.onPlatformEvent(
      { type: 'moveRejected', gameId: 'g-c3', uci: 'e2e4', reason: 'late error' },
      250
    );
    expect(sm.getSnapshot().currentFen).toBe(e4.fenAfter);
    expect(sm.getSnapshot().moveHistory.map((m) => m.uci)).toEqual(['e2e4']);

    // Optimistic mating move rejected -> MUST roll back out of GAME_OVER cleanly without REQUEST_REFERENCE_FRAME
    const smMate = new GameSyncStateMachine();
    smMate.startGame({
      gameId: 'g-mate-reject',
      playerColor: 'b',
      moves: ['f2f3', 'e7e5', 'g2g4'],
      nowMs: 0,
    });
    const preMateFen = smMate.getSnapshot().currentFen;
    smMate.submitManualMove('d8h4', 100);
    expect(smMate.getSnapshot().phase).toBe('GAME_OVER');
    expect(smMate.getSnapshot().status).toBe('mate');

    const rejectActions = smMate.onPlatformEvent(
      { type: 'moveRejected', gameId: 'g-mate-reject', uci: 'd8h4', reason: '503 service unavailable' },
      200
    );
    expect(smMate.getSnapshot().phase).toBe('YOUR_TURN');
    expect(smMate.getSnapshot().status).toBe('started');
    expect(smMate.getSnapshot().winner).toBeUndefined();
    expect(smMate.getSnapshot().currentFen).toBe(preMateFen);
    expect(smMate.getSnapshot().needsReferenceRefresh).toBe(false);
    expect(rejectActions.some((a) => a.type === 'REQUEST_REFERENCE_FRAME')).toBe(false);
  });

  it('flushes active pendingOpponent on multi-ply gameState, own-move echo, game end, and handles takebacks', () => {
    const sm = new GameSyncStateMachine();
    sm.startGame({ gameId: 'g-c5', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    sm.receiveOpponentMove('e7e5', 100);
    expect(sm.getSnapshot().phase).toBe('AWAITING_OPPONENT_EXECUTION');

    // Own move g1f3 arrives from another client while e7e5 is still pendingOpponent
    sm.onPlatformEvent(
      {
        type: 'gameState',
        gameId: 'g-c5',
        moves: ['e2e4', 'e7e5', 'g1f3'],
        status: 'started',
      },
      200
    );
    expect(sm.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');
    expect(sm.getSnapshot().pendingOpponent).toBeNull();
    expect(sm.getSnapshot().moveHistory.map((m) => m.uci)).toEqual(['e2e4', 'e7e5', 'g1f3']);

    // Multi-ply catch-up while another opponent move is pending
    sm.receiveOpponentMove('b8c6', 300);
    expect(sm.getSnapshot().phase).toBe('AWAITING_OPPONENT_EXECUTION');
    sm.onPlatformEvent(
      {
        type: 'gameState',
        gameId: 'g-c5',
        moves: ['e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1c4', 'g8f6'],
        status: 'started',
      },
      400
    );
    expect(sm.getSnapshot().phase).toBe('AWAITING_OPPONENT_EXECUTION');
    expect(sm.getSnapshot().pendingOpponent?.move.uci).toBe('g8f6');
    expect(sm.getSnapshot().moveHistory.map((m) => m.uci)).toEqual([
      'e2e4',
      'e7e5',
      'g1f3',
      'b8c6',
      'f1c4',
    ]);

    // Takeback shortens event.moves -> rebuilds from initialFen, clears pendingOpponent, and waits for the
    // physical board to be rewound before anchoring a reference frame
    const tbActions = sm.onPlatformEvent(
      {
        type: 'gameState',
        gameId: 'g-c5',
        moves: ['e2e4', 'e7e5'],
        status: 'started',
      },
      500
    );
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm.getSnapshot().pendingOpponent).toBeNull();
    expect(sm.getSnapshot().moveHistory.map((m) => m.uci)).toEqual(['e2e4', 'e7e5']);
    expect(tbActions.some((a) => a.type === 'REQUEST_REFERENCE_FRAME')).toBe(false);
    expect(sm.getSnapshot().awaitingBoardRestore).toBe(true);

    // Terminal gameState while pendingOpponent active flushes opponent move into moveHistory
    sm.submitManualMove('g1f3', 600);
    sm.receiveOpponentMove('b8c6', 700);
    sm.onPlatformEvent(
      {
        type: 'gameState',
        gameId: 'g-c5',
        moves: ['e2e4', 'e7e5', 'g1f3', 'b8c6'],
        status: 'resign',
        winner: 'b',
      },
      800
    );
    expect(sm.getSnapshot().phase).toBe('GAME_OVER');
    expect(sm.getSnapshot().moveHistory.map((m) => m.uci)).toEqual([
      'e2e4',
      'e7e5',
      'g1f3',
      'b8c6',
    ]);
  });

  it('pauses local PENDING_SEND countdown on MISMATCH/PARTIAL_CASTLE and requires stability on combo reply switch', () => {
    const submitted: string[] = [];
    const sm = new GameSyncStateMachine(
      { outgoingStabilityMs: 600, undoWindowMs: 1000 },
      { onSubmitMove: (uci) => submitted.push(uci) }
    );
    sm.startGame({ gameId: 'g-m1', playerColor: 'w', nowMs: 0 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;

    // Enter PENDING_SEND for e2e4
    sm.onObservation(obs(100, e4.fenAfter));
    sm.onObservation(obs(750, e4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');

    // Board becomes MISMATCH during undo window -> countdown must NOT advance or commit even across ticks
    const illegalProbs = probsFromFen(STARTING_FEN, 0.96, {
      e2: { [PieceClassIndex.Empty]: 0.96 },
      e5: { [PieceClassIndex.wP]: 0.96 },
    });
    sm.onObservation({
      timestamp: 1000,
      isHandPresent: false,
      motionScore: 0.01,
      probs: illegalProbs,
      confidence: 0.95,
      latencyMs: 10,
      engineId: 'sim',
    });
    sm.tick(5000);
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(submitted).toEqual([]);

    // Combo reply switch: d2d4 -> g1f3 must return to YOUR_TURN and require full stability (not 0ms instant PENDING_SEND)
    const smCombo = new GameSyncStateMachine(
      { outgoingStabilityMs: 600, undoWindowMs: 1000 },
      { onSubmitMove: (uci) => submitted.push(uci) }
    );
    smCombo.startGame({ gameId: 'g-m1-combo', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    const fenAfterE4 = smCombo.getSnapshot().currentFen;
    const nf6 = resolveUciMove(fenAfterE4, 'g8f6')!;
    const d4 = resolveUciMove(nf6.fenAfter, 'd2d4')!;
    const nf3 = resolveUciMove(nf6.fenAfter, 'g1f3')!;

    smCombo.receiveOpponentMove('g8f6', 100);
    smCombo.onObservation(obs(200, d4.fenAfter));
    smCombo.onObservation(obs(850, d4.fenAfter));
    expect(smCombo.getSnapshot().phase).toBe('PENDING_SEND');
    expect(smCombo.getSnapshot().pendingOutgoing?.move.uci).toBe('d2d4');

    // If board reverts all the way to S_0 (MATCH_PREV), combo countdown pauses and never commits
    smCombo.onObservation(obs(1100, fenAfterE4));
    smCombo.tick(5000);
    expect(smCombo.getSnapshot().phase).toBe('PENDING_SEND');
    expect(submitted).toEqual([]);

    // Player switches reply from d2d4 to g1f3 -> returns to YOUR_TURN (not instant PENDING_SEND)
    smCombo.onObservation(obs(5200, nf3.fenAfter));
    expect(smCombo.getSnapshot().phase).toBe('YOUR_TURN');
    expect(smCombo.getSnapshot().pendingOutgoing).toBeNull();
    // Requires full 600ms stability before entering PENDING_SEND for g1f3
    smCombo.onObservation(obs(5400, nf3.fenAfter));
    expect(smCombo.getSnapshot().phase).toBe('YOUR_TURN');
    smCombo.onObservation(obs(6050, nf3.fenAfter));
    expect(smCombo.getSnapshot().phase).toBe('PENDING_SEND');
    expect(smCombo.getSnapshot().pendingOutgoing?.move.uci).toBe('g1f3');
  });

  it('tracks exponential-backoff nextRepeatAtMs accurately on PendingOpponentMove (L2)', () => {
    const sm = new GameSyncStateMachine({ repeatOpponentMoveMs: 10_000 });
    sm.startGame({ gameId: 'g-l2', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    sm.receiveOpponentMove('g8f6', 1000);

    // 1st repeat scheduled at 1000 + 10000 = 11000
    expect(sm.getSnapshot().pendingOpponent?.nextRepeatAtMs).toBe(11_000);

    // Deferring to 5000 pushes nextRepeatAtMs to 15000
    sm.deferOpponentRepeat(5000);
    expect(sm.getSnapshot().pendingOpponent?.nextRepeatAtMs).toBe(15_000);

    // After 1st repeat fires at 15000, announceCount becomes 2 -> 2x backoff (20000) -> 35000
    sm.tick(15_000);
    expect(sm.getSnapshot().pendingOpponent?.announceCount).toBe(2);
    expect(sm.getSnapshot().pendingOpponent?.nextRepeatAtMs).toBe(35_000);

    // After 2nd repeat fires at 35000, announceCount becomes 3 -> 4x backoff (40000) -> 75000
    sm.tick(35_000);
    expect(sm.getSnapshot().pendingOpponent?.announceCount).toBe(3);
    expect(sm.getSnapshot().pendingOpponent?.nextRepeatAtMs).toBe(75_000);
  });

  it('commits VLM PENDING_SEND on poisoned flat-diff hybrid observations without false STAY cancel, while still canceling on true physical undo', () => {
    const submitted: string[] = [];
    const sm = new GameSyncStateMachine(
      { undoWindowMs: 1200 },
      { onSubmitMove: (uci) => submitted.push(uci) }
    );
    sm.startGame({ gameId: 'g-flat-diff-vlm', playerColor: 'w', nowMs: 0 });
    const d4 = resolveUciMove(STARTING_FEN, 'd2d4')!;
    const flatDiffs = new Array<number>(64).fill(0.01);

    // Resync detected 1. d4 even though BEFORE reference was poisoned with 1. d4 (flat diffs)
    expect(sm.startPendingSendFromVlm('d2d4', 1000).result.ok).toBe(true);
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');

    // Hybrid observation: diffScores flat (0.01), probs clearly show d2->d4 on board
    sm.onObservation({
      ...obs(1600, d4.fenAfter),
      diffScores: flatDiffs,
    });
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.remainingUndoMs).toBe(600);

    // Completes 1200ms undo window cleanly and submits d2d4 instead of looping cancel!
    sm.onObservation({
      ...obs(2300, d4.fenAfter),
      diffScores: flatDiffs,
    });
    expect(sm.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');
    expect(submitted).toEqual(['d2d4']);

    // True physical undo: if player puts d4 pawn back on d2 (probs match STARTING_FEN), MUST cancel!
    const submitted2: string[] = [];
    const smUndo = new GameSyncStateMachine(
      { undoWindowMs: 1200 },
      { onSubmitMove: (uci) => submitted2.push(uci) }
    );
    smUndo.startGame({ gameId: 'g-flat-diff-undo', playerColor: 'w', nowMs: 0 });
    expect(smUndo.startPendingSendFromVlm('d2d4', 1000).result.ok).toBe(true);
    for (const t of [1400, 1700]) {
      smUndo.onObservation({ ...obs(t, STARTING_FEN), diffScores: flatDiffs });
    }
    expect(smUndo.getSnapshot().phase).toBe('YOUR_TURN');
    expect(submitted2).toEqual([]);

    // Combo VLM PENDING_SEND with poisoned flat BEFORE must NOT deadlock on MATCH_PREV,
    // and canceling + returning to S_1 must cleanly clear comboBaseFen & request a reference frame!
    const comboSubmitted: string[] = [];
    const comboRefFrames: string[] = [];
    const smComboFlat = new GameSyncStateMachine(
      { undoWindowMs: 1200 },
      {
        onSubmitMove: (uci) => comboSubmitted.push(uci),
        onRequestReferenceFrame: (fen) => comboRefFrames.push(fen),
      }
    );
    smComboFlat.startGame({ gameId: 'g-combo-flat', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    const fenAfterE4 = smComboFlat.getSnapshot().currentFen;
    const nf6 = resolveUciMove(fenAfterE4, 'g8f6')!;
    const d4AfterNf6 = resolveUciMove(nf6.fenAfter, 'd2d4')!;
    smComboFlat.receiveOpponentMove('g8f6', 100);
    expect(smComboFlat.confirmOpponentAndStartPendingSend('d2d4', 1000, 'vlm').result.ok).toBe(
      true
    );
    expect(smComboFlat.getSnapshot().phase).toBe('PENDING_SEND');

    // Flat diff (BEFORE poisoned with S_2) + neural sees d4AfterNf6 -> advances & commits!
    smComboFlat.onObservation({
      ...obs(1600, d4AfterNf6.fenAfter),
      diffScores: flatDiffs,
    });
    expect(smComboFlat.getSnapshot().phase).toBe('PENDING_SEND');
    expect(smComboFlat.getSnapshot().pendingOutgoing?.remainingUndoMs).toBe(600);
    smComboFlat.onObservation({
      ...obs(2300, d4AfterNf6.fenAfter),
      diffScores: flatDiffs,
    });
    expect(smComboFlat.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');
    expect(comboSubmitted).toEqual(['d2d4']);

    // Cancel combo VLM PENDING_SEND on poisoned BEFORE, then physically undo reply to S_1:
    // neuralCleanlyMatchesFen(S_1) must clear comboBaseFen and request fresh reference for S_1!
    const smComboCancel = new GameSyncStateMachine(
      { undoWindowMs: 1200 },
      { onRequestReferenceFrame: (fen) => comboRefFrames.push(fen) }
    );
    smComboCancel.startGame({
      gameId: 'g-combo-cancel-flat',
      playerColor: 'w',
      moves: ['e2e4'],
      nowMs: 0,
    });
    smComboCancel.receiveOpponentMove('g8f6', 100);
    expect(smComboCancel.confirmOpponentAndStartPendingSend('d2d4', 1000, 'vlm').result.ok).toBe(
      true
    );
    smComboCancel.cancelPendingSend(1300);
    expect(smComboCancel.getSnapshot().phase).toBe('YOUR_TURN');
    const recoveryActs = smComboCancel.onObservation({
      ...obs(1600, nf6.fenAfter),
      diffScores: flatDiffs,
    });
    expect(
      recoveryActs.some((a) => a.type === 'REQUEST_REFERENCE_FRAME' && a.fen === nf6.fenAfter)
    ).toBe(true);
  });

  it('every cancel says why, with enough evidence to spot a false one', () => {
    // Real game maia3-1-1798098795314, move 17: the saved "before" picture already had the knight
    // on e4, so replaying Ne4 looked like taking it back.
    const fen = '5rk1/3bbpp1/p2q1n1p/2p5/2BP4/P1N1PQ2/1P3PPP/1R3RK1 w - - 2 17';
    const ne4 = resolveUciMove(fen, 'c3e4')!;
    const nd5 = resolveUciMove(fen, 'c3d5')!;
    const diffs = (changed: Partial<Record<SquareName, number>>) => {
      const d = new Array<number>(64).fill(0.02);
      for (const [sq, v] of Object.entries(changed)) d[squareToIndex(sq)] = v ?? 0;
      return d;
    };
    const pendingNe4 = () => {
      const cues: AudioCue[] = [];
      const sm = new GameSyncStateMachine({}, { onAudioCue: (c) => cues.push(c) });
      sm.startGame({ gameId: 'g-cancel-why', playerColor: 'w', initialFen: fen, nowMs: 0 });
      for (const t of [100, 700, 1200]) {
        sm.onObservation(obs(t, ne4.fenAfter, { diffScores: diffs({ c3: 0.8, e4: 0.8 }) }));
      }
      expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
      return { sm, why: () => cues.find((c) => c.type === 'SEND_CANCELED')?.details };
    };

    const falseCancel = pendingNe4();
    for (const t of [1300, 1600]) {
      falseCancel.sm.onObservation(obs(t, ne4.fenAfter, { diffScores: diffs({}) }));
    }
    expect(falseCancel.why()).toMatchObject({
      reason: 'board_went_back',
      source: 'local',
      pendingMs: 400,
      fenBefore: fen,
      maxDiff: 0.02,
    });
    expect(falseCancel.why()?.pOnTarget).toBeGreaterThan(0.9);

    const changedMind = pendingNe4();
    changedMind.sm.onObservation(
      obs(1300, nd5.fenAfter, { diffScores: diffs({ c3: 0.8, d5: 0.8 }) })
    );
    expect(changedMind.why()).toMatchObject({ reason: 'different_move', replacedBy: 'c3d5' });

    const unclear = pendingNe4();
    for (const t of [1300, 2400, 3400]) unclear.sm.onObservation(obs(t, STARTING_FEN));
    expect(unclear.why()).toMatchObject({ reason: 'board_unclear' });
    expect(unclear.why()?.boardRead).toBeTruthy();

    const tapped = pendingNe4();
    tapped.sm.cancelPendingSend(1500);
    expect(tapped.why()).toMatchObject({ reason: 'user_tapped', pendingMs: 300 });
  });

  it('auto-cancels PENDING_SEND back to YOUR_TURN on sustained MISMATCH/AMBIGUOUS instead of deadlocking halfway', () => {
    const submitted: string[] = [];
    const sm = new GameSyncStateMachine(
      { outgoingStabilityMs: 600, undoWindowMs: 1500, pendingInvalidCancelMs: 2000 },
      { onSubmitMove: (uci) => submitted.push(uci) }
    );
    const fen = 'rnb2rk1/pp2q1pp/8/2p5/4n3/4PN2/PP4PP/R2QKB1R w KQ - 1 13';
    sm.startGame({ gameId: 'g-bc4-hang', playerColor: 'w', initialFen: fen, nowMs: 0 });
    const bc4 = resolveUciMove(fen, 'f1c4')!;

    // Detect Bc4+ and advance halfway through undo window
    sm.onObservation(obs(100, bc4.fenAfter));
    sm.onObservation(obs(750, bc4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.move.san).toBe('Bc4+');

    sm.onObservation(obs(1450, bc4.fenAfter));
    expect(sm.getSnapshot().pendingOutgoing?.remainingUndoMs).toBe(800);

    // Hand passes over, then leaves into a mismatched/ambiguous board (e.g. 8th rank discrepancy)
    sm.onObservation(obs(1550, bc4.fenAfter, { isHandPresent: true }));
    expect(sm.getSnapshot().pendingOutgoing?.pausedByHand).toBe(true);

    const mismatchedProbs = probsFromFen(bc4.fenAfter, 0.96, {
      g8: { [PieceClassIndex.Empty]: 0.96 },
      e8: { [PieceClassIndex.bK]: 0.96 },
      h8: { [PieceClassIndex.bR]: 0.96 },
    });
    const invalidObs = (ts: number): BoardObservation => ({
      timestamp: ts,
      isHandPresent: false,
      motionScore: 0.01,
      probs: mismatchedProbs,
      confidence: 0.95,
      latencyMs: 10,
      engineId: 'hybrid-neural',
    });

    // First invalid frame clears pausedByHand and exposes pausedByInvalidBoard
    sm.onObservation(invalidObs(1700));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.pausedByHand).toBe(false);
    expect(sm.getSnapshot().pendingOutgoing?.pausedByInvalidBoard).toBe(true);
    expect(sm.getSnapshot().pendingOutgoing?.remainingUndoMs).toBe(800);

    // Still paused before pendingInvalidCancelMs (2000ms)
    sm.onObservation(invalidObs(3200));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.pausedByInvalidBoard).toBe(true);
    expect(submitted).toEqual([]);

    // At >= 2000ms of sustained invalid frames, auto-cancels back to YOUR_TURN so AI/CV can recover
    const cancelActs = sm.onObservation(invalidObs(3750));
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm.getSnapshot().pendingOutgoing).toBeNull();
    expect(
      cancelActs.some((a) => a.type === 'AUDIO_CUE' && a.cue.type === 'SEND_CANCELED')
    ).toBe(true);
    expect(submitted).toEqual([]);

    // Does NOT set sticky canceledPendingUci — if Bc4+ becomes cleanly readable again, it can re-enter PENDING_SEND
    sm.onObservation(obs(4000, bc4.fenAfter));
    sm.onObservation(obs(4650, bc4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.move.uci).toBe('f1c4');

    // Transient invalid flicker (< 2000ms) pauses briefly, then resumes and commits when board clears
    sm.onObservation(invalidObs(5000));
    expect(sm.getSnapshot().pendingOutgoing?.pausedByInvalidBoard).toBe(true);
    sm.onObservation(obs(5500, bc4.fenAfter));
    expect(sm.getSnapshot().pendingOutgoing?.pausedByInvalidBoard).toBe(false);
    sm.onObservation(obs(7100, bc4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');
    expect(submitted).toEqual(['f1c4']);
  });

  it('exposes pausedByStaleCamera on tick() timeout and allows Send Now manual commit while paused', () => {
    const submitted: string[] = [];
    const sm = new GameSyncStateMachine(
      { outgoingStabilityMs: 500, undoWindowMs: 1500, pendingInvalidCancelMs: 2000 },
      { onSubmitMove: (uci) => submitted.push(uci) }
    );
    sm.startGame({ gameId: 'g-stale-send-now', playerColor: 'w', nowMs: 0 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;

    sm.onObservation(obs(100, e4.fenAfter));
    sm.onObservation(obs(650, e4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');

    // Advance partway, then stop observations so tick() hits stale-camera guard
    sm.tick(1250);
    expect(sm.getSnapshot().pendingOutgoing?.pausedByStaleCamera).toBe(false);
    sm.tick(2600);
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.pausedByStaleCamera).toBe(true);
    expect(submitted).toEqual([]);

    // User taps "Send Now" -> immediately submits and leaves PENDING_SEND
    const { result } = sm.submitManualMove('e2e4', 2700);
    expect(result.ok).toBe(true);
    expect(sm.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');
    expect(submitted).toEqual(['e2e4']);
  });

  it('prevents startPendingSendFromVlm from re-sending a move the user just canceled', () => {
    const sm = new GameSyncStateMachine({ outgoingStabilityMs: 500, undoWindowMs: 1500 });
    sm.startGame({ gameId: 'g-cancel-vlm-guard', playerColor: 'w', nowMs: 0 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;

    // Normal cancel sets canceledPendingUci
    sm.onObservation(obs(100, e4.fenAfter));
    sm.onObservation(obs(650, e4.fenAfter));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    sm.cancelPendingSend(800);
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');

    const retrySame = sm.startPendingSendFromVlm('e2e4', 900);
    expect(retrySame.result.ok).toBe(false);
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');

    // A different move is still allowed
    const otherMove = sm.startPendingSendFromVlm('d2d4', 950);
    expect(otherMove.result.ok).toBe(true);
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.move.uci).toBe('d2d4');

    // Combo cancel sets canceledComboReplyUci
    const smCombo = new GameSyncStateMachine({ outgoingStabilityMs: 500, undoWindowMs: 1500 });
    smCombo.startGame({ gameId: 'g-cancel-combo-vlm-guard', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    const fenAfterE4 = smCombo.getSnapshot().currentFen;
    const nf6 = resolveUciMove(fenAfterE4, 'g8f6')!;
    const d4 = resolveUciMove(nf6.fenAfter, 'd2d4')!;
    smCombo.receiveOpponentMove('g8f6', 100);
    smCombo.onObservation(obs(200, d4.fenAfter));
    smCombo.onObservation(obs(800, d4.fenAfter));
    expect(smCombo.getSnapshot().phase).toBe('PENDING_SEND');
    smCombo.cancelPendingSend(900);
    expect(smCombo.getSnapshot().phase).toBe('YOUR_TURN');

    const retryComboSame = smCombo.startPendingSendFromVlm('d2d4', 950);
    expect(retryComboSame.result.ok).toBe(false);
    expect(smCombo.getSnapshot().phase).toBe('YOUR_TURN');
  });

  it('holds candidateMove steady across 1-2 transient AMBIGUOUS frames without flickering Holding banner, and clears on sustained AMBIGUOUS or STAY', () => {
    const sm = new GameSyncStateMachine({ outgoingStabilityMs: 600, undoWindowMs: 1500 });
    sm.startGame({ gameId: 'g-hold-flicker', playerColor: 'w', nowMs: 0 });

    const diffObs = (ts: number, sqs: Record<string, number>): BoardObservation => {
      const scores = new Array<number>(64).fill(0.01);
      for (const [sq, v] of Object.entries(sqs)) {
        const file = sq.charCodeAt(0) - 97;
        const rank = Number(sq[1]);
        scores[(8 - rank) * 8 + file] = v;
      }
      return {
        timestamp: ts,
        probs: null,
        diffScores: scores,
        isHandPresent: false,
        motionScore: 0.01,
        confidence: 0.9,
        latencyMs: 10,
        engineId: 'classical-diff',
        perspectiveBleedDir: [0, -1],
      };
    };

    // Detect e2e4 at t=100 & t=300
    sm.onObservation(diffObs(100, { e2: 0.85, e4: 0.84 }));
    sm.onObservation(diffObs(300, { e2: 0.85, e4: 0.84 }));
    expect(sm.getSnapshot().candidateMove?.uci).toBe('e2e4');
    expect(sm.getSnapshot().stabilityProgress).toBeGreaterThan(0);

    // 1-2 transient AMBIGUOUS frames (e3 bleed) -> candidateMove stays held without flickering to null
    sm.onObservation(diffObs(380, { e2: 0.85, e4: 0.84, e3: 0.8 }));
    expect(sm.getSnapshot().candidateMove?.uci).toBe('e2e4');
    sm.onObservation(diffObs(460, { e2: 0.85, e4: 0.84, e3: 0.8 }));
    expect(sm.getSnapshot().candidateMove?.uci).toBe('e2e4');

    // 3rd consecutive AMBIGUOUS frame clears candidateMove
    sm.onObservation(diffObs(540, { e2: 0.85, e4: 0.84, e3: 0.8 }));
    expect(sm.getSnapshot().candidateMove).toBeNull();
  });

  it('requires steady MATCH_PREV stability before leaving MISMATCH_RECOVERY to prevent rapid phase oscillation', () => {
    const sm = new GameSyncStateMachine({
      mismatchSettleMs: 500,
      opponentVerifyStabilityMs: 400,
    });
    sm.startGame({ gameId: 'g-mismatch-hyst', playerColor: 'w', moves: ['e2e4'], nowMs: 0 });
    const prevFen = sm.getSnapshot().currentFen;
    sm.receiveOpponentMove('e7e5', 100);

    // Trigger MISMATCH_RECOVERY with wrong move e7e6
    const wrongFen = resolveUciMove(prevFen, 'e7e6')!.fenAfter;
    sm.onObservation(obs(200, wrongFen));
    sm.onObservation(obs(800, wrongFen));
    expect(sm.getSnapshot().phase).toBe('MISMATCH_RECOVERY');

    // Single noisy MATCH_PREV frame must NOT immediately bounce back to AWAITING_OPPONENT_EXECUTION
    sm.onObservation(obs(900, prevFen));
    expect(sm.getSnapshot().phase).toBe('MISMATCH_RECOVERY');

    // Sustained MATCH_PREV (>= opponentVerifyStabilityMs = 400ms) cleanly returns to AWAITING_OPPONENT_EXECUTION
    sm.onObservation(obs(1350, prevFen));
    expect(sm.getSnapshot().phase).toBe('AWAITING_OPPONENT_EXECUTION');
  });
});


describe('GameSyncStateMachine — held moves, takebacks and noisy frames', () => {
  const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
  const start = () => {
    const submitted: string[] = [];
    const cues: AudioCue[] = [];
    const sm = new GameSyncStateMachine(
      {},
      { onSubmitMove: (uci) => submitted.push(uci), onAudioCue: (cue) => cues.push(cue) }
    );
    sm.startGame({ gameId: 'g', playerColor: 'w', nowMs: 0 });
    return { sm, submitted, cues };
  };
  /** Feed the same board every 100 ms over (from, to]. */
  const hold = (sm: GameSyncStateMachine, fen: string, from: number, to: number) => {
    for (let t = from; t <= to; t += 100) {
      sm.onObservation(obs(t, fen));
      sm.tick(t + 50);
    }
  };

  it('does not re-send a refused move that is still standing on the board', () => {
    const { sm, submitted } = start();
    hold(sm, e4.fenAfter, 100, 3000);
    expect(submitted).toEqual(['e2e4']);
    sm.onPlatformEvent({ type: 'moveRejected', gameId: 'g', uci: 'e2e4', reason: 'offline' }, 3100);
    expect(sm.getSnapshot().heldMove).toMatchObject({ reason: 'rejected', move: { uci: 'e2e4' } });

    hold(sm, e4.fenAfter, 3200, 15_000);
    expect(submitted).toEqual(['e2e4']);
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');

    // The player can retry explicitly
    expect(sm.submitManualMove('e2e4', 15_100).result.ok).toBe(true);
    expect(submitted).toEqual(['e2e4', 'e2e4']);
    expect(sm.getSnapshot().heldMove).toBeNull();
  });

  it('exposes a canceled move as held, but re-detects it when the camera dropped out', () => {
    const canceled = start();
    hold(canceled.sm, e4.fenAfter, 100, 1200);
    canceled.sm.cancelPendingSend(1300);
    expect(canceled.sm.getSnapshot().heldMove?.reason).toBe('canceled');
    hold(canceled.sm, STARTING_FEN, 1400, 1600);
    expect(canceled.sm.getSnapshot().heldMove).toBeNull();

    const dropped = start();
    hold(dropped.sm, e4.fenAfter, 100, 1200);
    dropped.sm.cancelPendingSend(1300, { holdMove: false });
    expect(dropped.sm.getSnapshot().heldMove).toBeNull();
    hold(dropped.sm, e4.fenAfter, 5000, 8000);
    expect(dropped.submitted).toEqual(['e2e4']);
  });

  it('waits for the board to be set back after a takeback instead of replaying the old move', () => {
    const { sm, submitted, cues } = start();
    hold(sm, e4.fenAfter, 100, 3000);
    sm.onPlatformEvent({ type: 'gameState', gameId: 'g', moves: ['e2e4'], status: 'started' }, 3000);
    const actions = sm.onPlatformEvent(
      { type: 'gameState', gameId: 'g', moves: [], status: 'started' },
      3100
    );
    expect(actions.some((a) => a.type === 'REQUEST_REFERENCE_FRAME')).toBe(false);
    expect(cues.at(-1)?.text).toMatch(/^Takeback/);
    expect(sm.getSnapshot()).toMatchObject({ phase: 'YOUR_TURN', awaitingBoardRestore: true });

    hold(sm, e4.fenAfter, 3200, 10_000);
    expect(submitted).toEqual(['e2e4']);
    expect(sm.startPendingSendFromVlm('e2e4', 10_050).result.ok).toBe(false);

    hold(sm, STARTING_FEN, 10_100, 11_000);
    expect(sm.getSnapshot().awaitingBoardRestore).toBe(false);
    expect(sm.getSnapshot().needsReferenceRefresh).toBe(true);
    hold(sm, resolveUciMove(STARTING_FEN, 'd2d4')!.fenAfter, 11_100, 14_000);
    expect(submitted).toEqual(['e2e4', 'd2d4']);
  });

  describe('when the opponent replays before the board was set back', () => {
    const e5 = resolveUciMove(e4.fenAfter, 'e7e5')!;
    const c5 = resolveUciMove(e4.fenAfter, 'c7c5')!;
    const takenBack = () => {
      const game = start();
      const state = (moves: string[], at: number) =>
        game.sm.onPlatformEvent({ type: 'gameState', gameId: 'g', moves, status: 'started' }, at);
      hold(game.sm, e4.fenAfter, 100, 3000);
      state(['e2e4'], 3000);
      state(['e2e4', 'e7e5'], 3100);
      hold(game.sm, e5.fenAfter, 3200, 5000);
      state(['e2e4'], 5100);
      state(['e2e4', 'c7c5'], 5200);
      hold(game.sm, e5.fenAfter, 5300, 9000);
      return game;
    };

    it('keeps asking for the board first, then verifies the new move', () => {
      const { sm } = takenBack();
      expect(sm.getSnapshot()).toMatchObject({
        phase: 'AWAITING_OPPONENT_EXECUTION',
        awaitingBoardRestore: true,
        mismatch: null,
      });
      hold(sm, e4.fenAfter, 9100, 10_000);
      expect(sm.getSnapshot()).toMatchObject({
        awaitingBoardRestore: false,
        needsReferenceRefresh: true,
      });
      hold(sm, c5.fenAfter, 10_100, 13_000);
      expect(sm.getSnapshot()).toMatchObject({ phase: 'YOUR_TURN', currentFen: c5.fenAfter });
    });

    it('accepts both steps done at once', () => {
      const { sm } = takenBack();
      hold(sm, c5.fenAfter, 9100, 11_000);
      expect(sm.getSnapshot()).toMatchObject({
        phase: 'YOUR_TURN',
        currentFen: c5.fenAfter,
        awaitingBoardRestore: false,
      });
    });
  });

  it('lets the player confirm a restored board by hand when the camera cannot read pieces', () => {
    const { sm } = start();
    sm.submitManualMove('e2e4', 100);
    sm.onPlatformEvent({ type: 'gameState', gameId: 'g', moves: ['e2e4'], status: 'started' }, 200);
    sm.onPlatformEvent({ type: 'gameState', gameId: 'g', moves: [], status: 'started' }, 300);
    for (let t = 400; t < 3000; t += 100) {
      sm.onObservation(obs(t, STARTING_FEN, { probs: undefined, diffScores: new Array(64).fill(0) }));
    }
    expect(sm.getSnapshot().awaitingBoardRestore).toBe(true);
    const actions = sm.confirmBoardRestored();
    expect(actions.some((a) => a.type === 'REQUEST_REFERENCE_FRAME')).toBe(true);
    expect(sm.getSnapshot().awaitingBoardRestore).toBe(false);
  });

  it('keeps an optimistic move when an older gameState crosses it on the wire', () => {
    const { sm } = start();
    sm.submitManualMove('e2e4', 100);
    sm.onPlatformEvent(
      { type: 'gameState', gameId: 'g', moves: [], status: 'started', drawOfferBy: 'b' },
      150
    );
    expect(sm.getSnapshot()).toMatchObject({
      phase: 'WAITING_OPPONENT_ONLINE',
      currentFen: e4.fenAfter,
      awaitingBoardRestore: false,
    });
  });

  it('does not cancel a pending send on one noisy frame that looks like the old position', () => {
    const { sm, submitted, cues } = start();
    hold(sm, e4.fenAfter, 100, 1500);
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    sm.onObservation(obs(1600, STARTING_FEN));
    hold(sm, e4.fenAfter, 1700, 3000);
    expect(submitted).toEqual(['e2e4']);
    expect(cues.some((c) => c.type === 'SEND_CANCELED')).toBe(false);
  });

  it('never sends a move on the strength of a frozen camera', () => {
    const { sm, submitted } = start();
    hold(sm, e4.fenAfter, 100, 1100);
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    for (let t = 1200; t < 9000; t += 100) sm.tick(t);
    expect(submitted).toEqual([]);
    expect(sm.getSnapshot().pendingOutgoing?.pausedByStaleCamera).toBe(true);
  });

  it('timestamps platform clocks so the UI can count down between moves', () => {
    const sm = new GameSyncStateMachine();
    sm.startGame({ gameId: 'g', playerColor: 'w', clock: { wtimeMs: 60_000, btimeMs: 60_000 }, nowMs: 5 });
    expect(sm.getSnapshot().clockUpdatedAtMs).toBe(5);
    sm.onPlatformEvent(
      { type: 'gameState', gameId: 'g', moves: [], status: 'started', clock: { wtimeMs: 9, btimeMs: 9 } },
      77
    );
    expect(sm.getSnapshot().clockUpdatedAtMs).toBe(77);
  });
});
