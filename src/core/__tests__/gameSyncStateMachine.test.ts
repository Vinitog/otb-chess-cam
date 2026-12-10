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
    expect(sm.getSnapshot().phase).toBe('YOUR_TURN');
    expect(sm.getSnapshot().pendingOutgoing).toBeNull();
    expect(submitted).toEqual([]);
    expect(cues.some((c) => c.type === 'SEND_CANCELED' && c.uci === 'e2e4')).toBe(true);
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
    expect(
      cancelActions.some(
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

  it('routes VLM-detected player moves through spoken cancelable PENDING_SEND without local STAY auto-cancel', () => {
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

    // Local CV STAY observation (zero diff / unchanged probs) must NOT auto-cancel VLM PENDING_SEND
    sm.onObservation(obs(1500, fen));
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(sm.getSnapshot().pendingOutgoing?.remainingUndoMs).toBe(1000);

    // Hand entering frame still pauses the countdown
    sm.onObservation(obs(2000, fen, { isHandPresent: true }));
    expect(sm.getSnapshot().pendingOutgoing?.pausedByHand).toBe(true);
    sm.tick(4000);
    expect(sm.getSnapshot().phase).toBe('PENDING_SEND');
    expect(submitted).toHaveLength(0);

    // Hand clears and remaining 1000ms elapses -> commits cleanly with REQUEST_REFERENCE_FRAME
    sm.onObservation(obs(4100, fen, { isHandPresent: false }));
    const commitActions = sm.tick(5200);
    expect(sm.getSnapshot().phase).toBe('WAITING_OPPONENT_ONLINE');
    expect(submitted).toEqual(['d6e7']);
    expect(commitActions.some((a) => a.type === 'REQUEST_REFERENCE_FRAME')).toBe(true);

    // Second scenario: user hears wrong VLM move ("Sending Knight d7") and cancels manually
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
