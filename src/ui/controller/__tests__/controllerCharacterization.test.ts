/**
 * Characterization tests for the orchestration functions extracted from useOtbGameController
 * (ADR-001). They pin down CURRENT behaviour (including intentional quirks) so that the
 * phase-2 kernel deduplication can be done safely.
 *
 * The real `useControllerStore` runs under a minimal React shim (node env, no DOM), so every
 * ref starts with exactly the initial value the app uses; only the singletons that would talk
 * to the outside world (audio, platform, engine, state machine) are replaced by fakes.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('react', () => ({
  useRef: <T,>(init: T) => ({ current: init }),
  useState: <T,>(init: T | (() => T)) => [
    typeof init === 'function' ? (init as () => T)() : init,
    vi.fn(),
  ],
  useCallback: <T,>(fn: T) => fn,
  useMemo: <T,>(fn: () => T) => fn(),
}));

import type {
  GameSyncOutputAction,
  GameSyncSnapshot,
  MoveDetail,
  PlatformEvent,
} from '../../../types/index.ts';
import { STARTING_FEN } from '../../../core/legalMoveTracker.ts';
import { useControllerStore } from '../useControllerStore.ts';
import { createControllerCtx, type ControllerCtx } from '../context.ts';
import { clientTelemetry } from '../../../platform/clientTelemetry.ts';
import { applySyncActions } from '../syncActions.ts';
import { runSyncTick } from '../tickLoop.ts';
import { handlePlatformEvent } from '../platformEvents.ts';

type Mock = ReturnType<typeof vi.fn>;

const FEN_AFTER_E4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';

function fakeImage(fill = 0, w = 16, h = 16): ImageData {
  const data = new Uint8ClampedArray(w * h * 4).fill(fill);
  return { data, width: w, height: h, colorSpace: 'srgb' } as ImageData;
}

function move(uci = 'e2e4'): MoveDetail {
  return {
    uci,
    san: 'e4',
    fenBefore: STARTING_FEN,
    fenAfter: FEN_AFTER_E4,
  } as unknown as MoveDetail;
}

function snapshot(patch: Partial<GameSyncSnapshot> = {}): GameSyncSnapshot {
  return {
    phase: 'YOUR_TURN',
    gameId: 'g1',
    currentFen: STARTING_FEN,
    playerColor: 'w',
    moveHistory: [],
    pendingOpponent: null,
    pendingOutgoing: null,
    needsReferenceRefresh: false,
    ...patch,
  } as unknown as GameSyncSnapshot;
}

interface Fakes {
  ctx: ControllerCtx;
  sm: {
    getSnapshot: Mock;
    onPlatformEvent: Mock;
    deferOpponentRepeat: Mock;
    acknowledgeReferenceFrame: Mock;
    tick: Mock;
    getConfig: Mock;
  };
  audio: { playCue: Mock; cancelSpeechForTypes: Mock };
  platform: { submitMove: Mock };
  engine: { setReferenceFrame: Mock };
}

function makeCtx(snap: GameSyncSnapshot = snapshot()): Fakes {
  const store = useControllerStore();
  const ctx = createControllerCtx(store.refs, store.setters);
  const sm = {
    getSnapshot: vi.fn(() => snap),
    onPlatformEvent: vi.fn((): GameSyncOutputAction[] => []),
    deferOpponentRepeat: vi.fn(),
    acknowledgeReferenceFrame: vi.fn(),
    tick: vi.fn((): GameSyncOutputAction[] => []),
    getConfig: vi.fn(() => ({ repeatOpponentMoveMs: 10_000 })),
  };
  const audio = { playCue: vi.fn(), cancelSpeechForTypes: vi.fn() };
  const platform = { submitMove: vi.fn(() => Promise.resolve()) };
  const engine = { setReferenceFrame: vi.fn() };
  ctx.stateMachineRef.current = sm as never;
  ctx.audioManagerRef.current = audio as never;
  ctx.visionEngineRef.current = engine as never;
  ctx.lichessAdapterRef.current = { getRateLimitRemainingMs: () => 0 } as never;
  Object.assign(ctx.ports, {
    executeSyncActions: vi.fn((actions: GameSyncOutputAction[], f?: ImageData | null) =>
      applySyncActions(ctx, actions, f)
    ),
    syncSnapshot: vi.fn(() => sm.getSnapshot()),
    speakSystemError: vi.fn(),
    getActivePlatform: vi.fn(() => platform),
  });
  return { ctx, sm, audio, platform, engine };
}

const flush = () => new Promise((r) => setTimeout(r, 0));

describe('applySyncActions (executeSyncActions)', () => {
  beforeEach(() => vi.useRealTimers());

  it('suppresses an opponent repeat while a hand is in frame, and defers it while AI is busy', () => {
    const f = makeCtx(snapshot({ phase: 'AWAITING_OPPONENT_EXECUTION' }));
    const cue: GameSyncOutputAction = {
      type: 'AUDIO_CUE',
      cue: { type: 'REPEAT_OPPONENT_MOVE', text: 'e5', priority: 'normal', timestamp: 1 },
    };
    f.ctx.lastObservationRef.current = { isHandPresent: true } as never;
    applySyncActions(f.ctx, [cue]);
    expect(f.audio.playCue).not.toHaveBeenCalled();
    expect(f.sm.deferOpponentRepeat).not.toHaveBeenCalled();

    f.ctx.lastObservationRef.current = null;
    f.ctx.aiVisionBusyRef.current = true;
    applySyncActions(f.ctx, [cue]);
    expect(f.audio.playCue).not.toHaveBeenCalled();
    expect(f.sm.deferOpponentRepeat).toHaveBeenCalledTimes(1);

    f.ctx.aiVisionBusyRef.current = false;
    applySyncActions(f.ctx, [cue]);
    expect(f.audio.playCue).toHaveBeenCalledTimes(1);
  });

  it('logs every cancelled move with its reason', () => {
    const record = vi.spyOn(clientTelemetry, 'record').mockImplementation(() => {});
    const f = makeCtx();
    applySyncActions(f.ctx, [
      {
        type: 'AUDIO_CUE',
        cue: {
          type: 'SEND_CANCELED',
          text: 'Canceled Knight e4',
          priority: 'high',
          timestamp: 1,
          uci: 'c3e4',
          details: { reason: 'board_went_back', pOnTarget: 0.99 },
        },
      },
    ]);
    expect(record).toHaveBeenCalledTimes(1);
    expect(record).toHaveBeenCalledWith(
      'send_canceled',
      expect.objectContaining({ uci: 'c3e4', reason: 'board_went_back', pOnTarget: 0.99 })
    );
    expect(f.audio.playCue).toHaveBeenCalledTimes(1);
    record.mockRestore();
  });

  it('SUBMIT_MOVE snapshots the pre-commit reference and resets the escalation bookkeeping', () => {
    const f = makeCtx();
    const refImg = fakeImage(7);
    f.ctx.referenceFrameImageDataRef.current = refImg;
    f.ctx.referenceFrameFenRef.current = STARTING_FEN;
    f.ctx.uncertainSinceMsRef.current = 123;
    f.ctx.lastEscalatedAtRef.current = 456;
    f.ctx.lastEscalatedFingerprintRef.current = new Float32Array(1);
    f.ctx.aiEscalationFailedRef.current = true;
    f.ctx.lastAiSpokenMismatchFpRef.current = new Float32Array(1);
    f.ctx.consecutiveUnchangedRef.current = 3;
    f.ctx.consecutiveResyncMismatchRef.current = 2;
    f.ctx.resyncVerifiedCurrentPosKeyRef.current = 'k';
    f.ctx.pendingVlmCommitRef.current = { uci: 'x' } as never;
    f.ctx.lastEscalationPosKeyRef.current = 'keep-me';

    applySyncActions(f.ctx, [{ type: 'SUBMIT_MOVE', uci: 'e2e4', move: move() }]);

    expect(f.ctx.preCommitRefRef.current).toEqual({ fen: STARTING_FEN, imageData: refImg });
    expect(f.ctx.pendingVlmCommitRef.current).toBeNull();
    expect(f.ctx.uncertainSinceMsRef.current).toBeNull();
    expect(f.ctx.lastEscalatedAtRef.current).toBe(0);
    expect(f.ctx.lastEscalatedFingerprintRef.current).toBeNull();
    expect(f.ctx.aiEscalationFailedRef.current).toBe(false);
    expect(f.ctx.lastAiSpokenMismatchFpRef.current).toBeNull();
    expect(f.ctx.consecutiveUnchangedRef.current).toBe(0);
    expect(f.ctx.consecutiveResyncMismatchRef.current).toBe(0);
    expect(f.ctx.resyncVerifiedCurrentPosKeyRef.current).toBeNull();
    // Variant detail (ADR-001 §6): SUBMIT_MOVE leaves the escalation position key alone.
    expect(f.ctx.lastEscalationPosKeyRef.current).toBe('keep-me');
    expect(f.ctx.setAiVisionError).toHaveBeenCalledWith(null);
    expect(f.platform.submitMove).toHaveBeenCalledWith('e2e4');
  });

  it('SUBMIT_MOVE without a matching reference clears the pre-commit snapshot', () => {
    const f = makeCtx();
    f.ctx.preCommitRefRef.current = { fen: 'old', imageData: fakeImage() };
    f.ctx.referenceFrameFenRef.current = 'some-other-fen';
    f.ctx.referenceFrameImageDataRef.current = fakeImage();
    applySyncActions(f.ctx, [{ type: 'SUBMIT_MOVE', uci: 'e2e4', move: move() }]);
    expect(f.ctx.preCommitRefRef.current).toBeNull();
  });

  it('a network failure synthesizes exactly one moveRejected rollback and restores the pre-commit reference', async () => {
    const f = makeCtx();
    const refImg = fakeImage(9);
    f.ctx.referenceFrameImageDataRef.current = refImg;
    f.ctx.referenceFrameFenRef.current = STARTING_FEN;
    f.platform.submitMove.mockImplementation(() => Promise.reject(new Error('network down')));

    applySyncActions(f.ctx, [{ type: 'SUBMIT_MOVE', uci: 'e2e4', move: move() }]);
    // Simulate the reference having moved on to the post-move position before the failure.
    f.ctx.referenceFrameFenRef.current = FEN_AFTER_E4;
    f.ctx.captureRefNextFrameRef.current = true;
    await flush();

    expect(f.ctx.setPlatformError).toHaveBeenCalledWith('Failed to send e4: network down');
    expect(f.sm.onPlatformEvent).toHaveBeenCalledTimes(1);
    expect(f.sm.onPlatformEvent.mock.calls[0][0]).toMatchObject({
      type: 'moveRejected',
      gameId: 'g1',
      uci: 'e2e4',
      reason: 'network down',
    });
    expect(f.ctx.captureRefNextFrameRef.current).toBe(false);
    expect(f.engine.setReferenceFrame).toHaveBeenCalledWith(refImg, STARTING_FEN);
    expect(f.ctx.referenceFrameFenRef.current).toBe(STARTING_FEN);
    expect(f.ctx.referenceFrameImageDataRef.current).toBe(refImg);
  });

  it('does not synthesize a second rollback when the adapter already emitted moveRejected', async () => {
    const f = makeCtx();
    const err = Object.assign(new Error('illegal'), { code: 'MOVE_REJECTED' });
    f.platform.submitMove.mockImplementation(() => Promise.reject(err));
    applySyncActions(f.ctx, [{ type: 'SUBMIT_MOVE', uci: 'e2e4', move: move() }]);
    await flush();
    expect(f.ctx.setPlatformError).toHaveBeenCalledWith('Failed to send e4: illegal');
    expect(f.sm.onPlatformEvent).not.toHaveBeenCalled();
  });

  it('also skips the rollback when a matching moveRejected was recorded during the request', async () => {
    const f = makeCtx();
    f.platform.submitMove.mockImplementation(() => {
      f.ctx.lastRejectedMoveRef.current = { gameId: 'g1', uci: 'e2e4', atMs: Date.now() + 1 };
      return Promise.reject(new Error('400'));
    });
    applySyncActions(f.ctx, [{ type: 'SUBMIT_MOVE', uci: 'e2e4', move: move() }]);
    await flush();
    expect(f.sm.onPlatformEvent).not.toHaveBeenCalled();
  });

  it('REQUEST_REFERENCE_FRAME: verified frame anchors immediately (engine + refs + ack)', () => {
    const f = makeCtx();
    const img = fakeImage(3);
    applySyncActions(f.ctx, [{ type: 'REQUEST_REFERENCE_FRAME', fen: FEN_AFTER_E4 }], img);
    expect(f.engine.setReferenceFrame).toHaveBeenCalledWith(img, FEN_AFTER_E4);
    expect(f.ctx.referenceFrameImageDataRef.current).toBe(img);
    expect(f.ctx.referenceFrameFenRef.current).toBe(FEN_AFTER_E4);
    expect(f.sm.acknowledgeReferenceFrame).toHaveBeenCalledTimes(1);
    expect(f.ctx.captureRefNextFrameRef.current).toBe(false);
  });

  it('REQUEST_REFERENCE_FRAME: without a verified frame defers capture to the next clean frame', () => {
    const f = makeCtx();
    applySyncActions(f.ctx, [{ type: 'REQUEST_REFERENCE_FRAME', fen: FEN_AFTER_E4 }]);
    expect(f.engine.setReferenceFrame).not.toHaveBeenCalled();
    expect(f.sm.acknowledgeReferenceFrame).not.toHaveBeenCalled();
    expect(f.ctx.captureRefNextFrameRef.current).toBe(true);
  });
});

describe('runSyncTick', () => {
  const submit: GameSyncOutputAction = { type: 'SUBMIT_MOVE', uci: 'e2e4', move: move() };
  const FIXED_NOW = 1_700_000_000_000;

  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(FIXED_NOW);
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('commits a PENDING_SEND move with a fresh hand-free frame as the verified frame', () => {
    const f = makeCtx(snapshot({ phase: 'PENDING_SEND' }));
    const clean = fakeImage(1);
    f.ctx.lastCleanFrameRef.current = { imageData: clean, timestamp: FIXED_NOW - 100 };
    f.sm.tick.mockReturnValue([submit]);
    runSyncTick(f.ctx);
    expect(f.ctx.ports.executeSyncActions).toHaveBeenCalledWith([submit], clean);
  });

  it('does not use a clean frame older than 600 ms or one taken while a hand is present', () => {
    const f = makeCtx(snapshot({ phase: 'PENDING_SEND' }));
    f.sm.tick.mockReturnValue([submit]);
    f.ctx.lastCleanFrameRef.current = { imageData: fakeImage(1), timestamp: FIXED_NOW - 5_000 };
    runSyncTick(f.ctx);
    expect(f.ctx.ports.executeSyncActions).toHaveBeenLastCalledWith([submit], null);

    f.ctx.lastCleanFrameRef.current = { imageData: fakeImage(1), timestamp: FIXED_NOW };
    f.ctx.lastObservationRef.current = { isHandPresent: true } as never;
    runSyncTick(f.ctx);
    expect(f.ctx.ports.executeSyncActions).toHaveBeenLastCalledWith([submit], null);
  });

  it('falls back to the VLM-verified frame for a VLM-confirmed pending move when no clean frame exists', () => {
    const f = makeCtx(
      snapshot({ phase: 'PENDING_SEND', pendingOutgoing: { move: move() } as never })
    );
    const vlmFrame = fakeImage(5);
    f.ctx.pendingVlmCommitRef.current = {
      uci: 'e2e4',
      fenAfter: FEN_AFTER_E4,
      frameImg: vlmFrame,
      fp: new Float32Array(64),
    };
    f.sm.tick.mockReturnValue([submit]);
    runSyncTick(f.ctx);
    expect(f.ctx.ports.executeSyncActions).toHaveBeenCalledWith([submit], vlmFrame);
  });

  it('publishes the opponent-repeat countdown while awaiting physical execution', () => {
    const f = makeCtx(
      snapshot({
        phase: 'AWAITING_OPPONENT_EXECUTION',
        pendingOpponent: {
          move: move(),
          nextRepeatAtMs: FIXED_NOW + 4_000,
          lastAnnouncedAtMs: FIXED_NOW,
        } as never,
      })
    );
    runSyncTick(f.ctx);
    const ms = (f.ctx.setRepeatCountdownMs as Mock).mock.calls[0][0] as number;
    expect(ms).toBe(4_000);
    expect(f.ctx.ports.executeSyncActions).not.toHaveBeenCalled();
  });
});

describe('handlePlatformEvent', () => {
  const gameStart = (patch: Partial<Extract<PlatformEvent, { type: 'gameStart' }>> = {}) =>
    ({
      type: 'gameStart',
      gameId: 'g2',
      playerColor: 'w',
      initialFen: 'startpos',
      opponentName: 'Maia',
      moves: [],
      ...patch,
    }) as PlatformEvent;

  function scope(f: Fakes) {
    return {
      maia: {
        getEval: () => null,
        getTopMoves: () => [],
        isUsingFallback: () => false,
      } as never,
      lichess: { getOngoingGames: () => [], getIncomingChallenges: () => [] } as never,
      sm: f.sm as never,
    };
  }

  it('ignores events from the platform that is not active', () => {
    const f = makeCtx();
    f.ctx.platformIdRef.current = 'maia3';
    handlePlatformEvent(f.ctx, scope(f), 'lichess', { type: 'error', message: 'x' } as PlatformEvent);
    expect(f.ctx.setPlatformError).not.toHaveBeenCalled();
    expect(f.sm.onPlatformEvent).not.toHaveBeenCalled();
  });

  it('speaks and shows generic platform errors', () => {
    const f = makeCtx();
    handlePlatformEvent(f.ctx, scope(f), 'maia3', { type: 'error', message: 'boom' } as PlatformEvent);
    expect(f.ctx.setPlatformError).toHaveBeenCalledWith('boom');
    expect(f.ctx.ports.speakSystemError).toHaveBeenCalledWith('boom', 'urgent');
    expect(f.sm.onPlatformEvent).toHaveBeenCalledTimes(1);
  });

  it('gameStart after a verified pre-game check anchors the verified frame BEFORE the state machine sees the event', () => {
    const f = makeCtx(snapshot({ phase: 'IDLE', gameId: null }));
    const verified = fakeImage(4);
    f.ctx.isBoardCalibratedRef.current = true;
    f.ctx.verifiedSetupFingerprintRef.current = new Float32Array(64);
    f.ctx.verifiedSetupFrameRef.current = verified;
    f.ctx.boardSetupCheckRef.current = {
      status: 'ok',
      gameId: null,
      hint: 'Board setup verified.',
      discrepancies: [],
      checkedAtMs: 42,
      source: 'local_neural',
    };
    const order: string[] = [];
    f.engine.setReferenceFrame.mockImplementation(() => order.push('anchor'));
    f.sm.onPlatformEvent.mockImplementation(() => {
      order.push('sm');
      return [];
    });

    handlePlatformEvent(f.ctx, scope(f), 'maia3', gameStart());

    expect(order).toEqual(['anchor', 'sm']);
    expect(f.engine.setReferenceFrame).toHaveBeenCalledWith(verified, STARTING_FEN);
    expect(f.ctx.referenceFrameFenRef.current).toBe(STARTING_FEN);
    expect(f.ctx.captureRefNextFrameRef.current).toBe(false);
    // Variant detail (ADR-001 §6): this anchor does NOT acknowledge the reference frame.
    expect(f.sm.acknowledgeReferenceFrame).not.toHaveBeenCalled();
    expect(f.ctx.boardSetupCheckRef.current).toMatchObject({
      status: 'ok',
      gameId: 'g2',
      checkedAtMs: 42,
      source: 'local_neural',
    });
    expect(f.ctx.pendingStartSetupCheckGameIdRef.current).toBeNull();
  });

  it('gameStart without a verified pre-game check schedules an in-game setup check when auto-escalation is on', () => {
    const f = makeCtx(snapshot({ phase: 'IDLE', gameId: null }));
    f.ctx.isBoardCalibratedRef.current = true;
    f.ctx.aiVisionSettingsRef.current = {
      ...f.ctx.aiVisionSettingsRef.current,
      autoEscalateOnUncertain: true,
    };
    handlePlatformEvent(f.ctx, scope(f), 'maia3', gameStart());
    expect(f.ctx.pendingStartSetupCheckGameIdRef.current).toBe('g2');
    expect(f.ctx.boardSetupCheckRef.current.status).toBe('checking');
    expect(f.engine.setReferenceFrame).not.toHaveBeenCalled();
  });

  it('gameStart as Black on an uncalibrated board flips the orientation', () => {
    const f = makeCtx(snapshot({ phase: 'IDLE', gameId: null }));
    handlePlatformEvent(f.ctx, scope(f), 'maia3', gameStart({ playerColor: 'b' }));
    expect(f.ctx.orientationRef.current).toBe('black');
    expect(f.ctx.setBoardOrientation).toHaveBeenCalledWith('black');
  });
});

describe('handlePlatformEvent — opponent requests, reconnects and rematches', () => {
  const scope = (f: Fakes) => ({
    maia: {
      getEval: () => null,
      getTopMoves: () => [],
      isUsingFallback: () => false,
      stopGame: vi.fn(),
    } as never,
    lichess: {
      getOngoingGames: () => [],
      getIncomingChallenges: () => [],
      getOutgoingChallenges: () => [],
    } as never,
    sm: f.sm as never,
  });
  const lichessCtx = (patch: Partial<GameSyncSnapshot> = {}) => {
    const f = makeCtx(snapshot(patch));
    f.ctx.platformIdRef.current = 'lichess';
    return f;
  };
  const state = (patch: object) =>
    ({ type: 'gameState', gameId: 'g1', moves: [], status: 'started', ...patch }) as PlatformEvent;

  it('raises a draw offer once, by voice and on screen, and drops it when withdrawn', () => {
    const f = lichessCtx();
    handlePlatformEvent(f.ctx, scope(f), 'lichess', state({ drawOfferBy: 'b' }));
    handlePlatformEvent(f.ctx, scope(f), 'lichess', state({ drawOfferBy: 'b' }));
    expect(f.ctx.opponentStatusRef.current.offersDraw).toBe(true);
    expect(f.audio.playCue).toHaveBeenCalledTimes(1);
    expect(f.audio.playCue.mock.calls[0][0].text).toBe('Your opponent offers a draw.');
    handlePlatformEvent(f.ctx, scope(f), 'lichess', state({ drawOfferBy: null }));
    expect(f.ctx.opponentStatusRef.current.offersDraw).toBe(false);
  });

  it("does not mistake the player's own offer for the opponent's", () => {
    const f = lichessCtx();
    handlePlatformEvent(f.ctx, scope(f), 'lichess', state({ drawOfferBy: 'w' }));
    expect(f.ctx.opponentStatusRef.current).toMatchObject({ offersDraw: false, drawOfferSent: true });
    expect(f.audio.playCue).not.toHaveBeenCalled();
  });

  it('tracks an opponent who left, and when the win can be claimed', () => {
    const f = lichessCtx();
    const before = Date.now();
    handlePlatformEvent(f.ctx, scope(f), 'lichess', {
      type: 'opponentGone',
      gameId: 'g1',
      gone: true,
      claimWinInSeconds: 30,
    });
    const claimAtMs = f.ctx.opponentStatusRef.current.gone?.claimAtMs ?? 0;
    expect(claimAtMs).toBeGreaterThanOrEqual(before + 30_000);
    handlePlatformEvent(f.ctx, scope(f), 'lichess', { type: 'opponentGone', gameId: 'g1', gone: false });
    expect(f.ctx.opponentStatusRef.current.gone).toBeNull();
  });

  it('shows a reconnect without reading a technical error aloud', () => {
    const f = lichessCtx();
    handlePlatformEvent(f.ctx, scope(f), 'lichess', {
      type: 'error',
      code: 'GAME_STREAM_RECONNECTING',
      message: 'Game stream abc interrupted: TypeError',
    });
    expect(f.ctx.setPlatformError).toHaveBeenCalledWith(expect.stringContaining('Reconnecting'));
    expect(f.ctx.ports.speakSystemError).not.toHaveBeenCalled();
  });

  it('keeps the bot retry offer through clock ticks, until a move arrives', () => {
    const f = makeCtx(snapshot({ phase: 'WAITING_OPPONENT_ONLINE' }));
    f.ctx.platformIdRef.current = 'maia3';
    const plies = snapshot({}).moveHistory.length;
    const at = (n: number) => state({ moves: new Array(n).fill('e2e4') });
    handlePlatformEvent(f.ctx, scope(f), 'maia3', at(plies));
    expect(f.ctx.setBotMoveFailed).not.toHaveBeenCalled();
    handlePlatformEvent(f.ctx, scope(f), 'maia3', at(plies + 1));
    expect(f.ctx.setBotMoveFailed).toHaveBeenCalledWith(false);
  });

  it('follows an online game that starts while the player is on the bot tab', () => {
    const f = makeCtx(snapshot({ phase: 'IDLE', gameId: null }));
    f.ctx.platformIdRef.current = 'maia3';
    handlePlatformEvent(f.ctx, scope(f), 'lichess', {
      type: 'gameStart',
      gameId: 'online',
      playerColor: 'w',
      initialFen: 'startpos',
      opponentName: 'Bob',
      moves: [],
    });
    expect(f.ctx.platformIdRef.current).toBe('lichess');
    expect(f.sm.onPlatformEvent).toHaveBeenCalledTimes(1);
  });

  it('uses a pre-game board check for one game only, so a rematch is checked again', () => {
    const f = makeCtx(snapshot({ phase: 'IDLE', gameId: null }));
    const start = (gameId: string) =>
      handlePlatformEvent(f.ctx, scope(f), 'maia3', {
        type: 'gameStart',
        gameId,
        playerColor: 'w',
        initialFen: 'startpos',
        opponentName: 'Maia',
        moves: [],
      });
    f.ctx.platformIdRef.current = 'maia3';
    f.ctx.isBoardCalibratedRef.current = true;
    f.ctx.verifiedSetupFingerprintRef.current = new Float32Array(64);
    f.ctx.verifiedSetupFrameRef.current = fakeImage(4);
    f.ctx.boardSetupCheckRef.current = { ...f.ctx.boardSetupCheckRef.current, status: 'ok' };
    start('first');
    expect(f.ctx.boardSetupCheckRef.current.status).toBe('ok');
    start('rematch');
    expect(f.ctx.boardSetupCheckRef.current).toMatchObject({ status: 'checking', gameId: 'rematch' });
  });
});
