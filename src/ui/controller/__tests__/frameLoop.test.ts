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
  BoardObservation,
  BoardVisionEngine,
  GameSyncSnapshot,
  VisionFrameContext,
} from '../../../types/index.ts';
import { resolveUciMove, STARTING_FEN, squareToIndex } from '../../../core/legalMoveTracker.ts';
import { fenToSyntheticProbs } from '../../../cv/simulatedEngine.ts';
import { MAX_HALO_STATIC_DEFER_MS } from '../../../cv/index.ts';
import { clientTelemetry, VisionLatencyTracker } from '../../../platform/clientTelemetry.ts';
import { useControllerStore } from '../useControllerStore.ts';
import { createControllerCtx } from '../context.ts';
import { applySyncActions } from '../syncActions.ts';
import { handleFrameObservation } from '../frameLoop.ts';
import { getKnownDoubts, rememberConfirmedDoubts, snapshotDoubts } from '../knownDoubts.ts';

function fakeImage(fill = 128, w = 16, h = 16): ImageData {
  const data = new Uint8ClampedArray(w * h * 4).fill(fill);
  return { data, width: w, height: h, colorSpace: 'srgb' } as ImageData;
}

function makeSnapshot(patch: Partial<GameSyncSnapshot> = {}): GameSyncSnapshot {
  return {
    phase: 'YOUR_TURN',
    gameId: 'g1',
    currentFen: STARTING_FEN,
    playerColor: 'w',
    moveHistory: [],
    pendingOpponent: null,
    pendingOutgoing: null,
    candidateMove: null,
    needsReferenceRefresh: false,
    ...patch,
  } as unknown as GameSyncSnapshot;
}

function makeObs(patch: Partial<BoardObservation> = {}): BoardObservation {
  return {
    timestamp: 1000,
    isHandPresent: false,
    motionScore: 0,
    diffScores: new Array(64).fill(0),
    probs: null,
    confidence: 0.9,
    latencyMs: 5,
    engineId: 'hybrid-neural',
    ...patch,
  };
}

function setupHarness(initialSnap: GameSyncSnapshot) {
  const store = useControllerStore();
  const ctx = createControllerCtx(store.refs, store.setters);

  let currentSnap = initialSnap;
  let nextSnap = initialSnap;
  let nextActions: unknown[] = [];

  const sm = {
    getSnapshot: vi.fn(() => currentSnap),
    onObservation: vi.fn(() => {
      currentSnap = nextSnap;
      const out = nextActions;
      nextActions = [];
      return out;
    }),
    acknowledgeReferenceFrame: vi.fn(),
    cancelPendingSend: vi.fn(() => []),
  };

  const engine = {
    id: 'hybrid-neural',
    setReferenceFrame: vi.fn(),
  } as unknown as BoardVisionEngine;

  ctx.stateMachineRef.current = sm as never;
  ctx.audioManagerRef.current = { playCue: vi.fn(), cancelSpeechForTypes: vi.fn() } as never;
  ctx.visionEngineRef.current = engine;
  ctx.streamRef.current = {} as MediaStream;
  ctx.engineIdRef.current = 'hybrid-neural';
  ctx.visionLatencyTrackerRef.current = new VisionLatencyTracker();
  ctx.ports.executeSyncActions = vi.fn((actions, verifiedFrame) => {
    applySyncActions(ctx, actions, verifiedFrame);
  });

  const frameCtx: VisionFrameContext = {
    timestamp: 1000,
    fen: initialSnap.currentFen,
    playerColor: 'w',
  };

  const makeScope = (shouldCaptureRef = false) => ({
    cancelled: false,
    sm: sm as never,
    shouldCaptureRef,
    frameCtx,
    imageData: fakeImage(),
    reqEngine: engine,
    reqGameId: initialSnap.gameId,
    reqPosKey: `${currentSnap.gameId ?? ''}|${currentSnap.currentFen}|${currentSnap.phase}|${currentSnap.pendingOpponent?.move.uci ?? ''}`,
    frameStartMs: 0,
  });

  return {
    ctx,
    sm,
    makeScope,
    setNextSnap: (snap: GameSyncSnapshot, actions: unknown[] = []) => {
      nextSnap = snap;
      nextActions = actions;
    },
    setCurrentSnap: (snap: GameSyncSnapshot) => {
      currentSnap = snap;
      nextSnap = snap;
    },
  };
}

describe('handleFrameObservation & syncActions GAME_OVER telemetry', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('flushes vision_metrics exactly once on PHASE_CHANGED into GAME_OVER (frameLoop or platform event) and skips post-GAME_OVER frames', () => {
    const recordSpy = vi.spyOn(clientTelemetry, 'record').mockImplementation(() => {});
    const h = setupHarness(makeSnapshot({ phase: 'YOUR_TURN' }));

    // Frame 1: normal YOUR_TURN frame -> recorded, no GAME_OVER flush
    handleFrameObservation(h.ctx, h.makeScope(false), makeObs({ timestamp: 1000 }));
    expect(recordSpy).not.toHaveBeenCalledWith('vision_metrics', expect.anything(), expect.anything());

    // Simulate platform event (e.g. opponent resign/timeout) transitioning into GAME_OVER
    // BEFORE the next camera frame arrives -> applySyncActions must flush immediately!
    h.setCurrentSnap(makeSnapshot({ phase: 'GAME_OVER' }));
    applySyncActions(h.ctx, [{ type: 'PHASE_CHANGED', from: 'YOUR_TURN', to: 'GAME_OVER' }]);

    const visionCallsAfterPlatformGameOver = recordSpy.mock.calls.filter(
      ([t]) => t === 'vision_metrics'
    );
    expect(visionCallsAfterPlatformGameOver).toHaveLength(1);
    expect(visionCallsAfterPlatformGameOver[0][1]).toMatchObject({ frameCount: 1 });

    // Frames 2..6 arriving after GAME_OVER -> must NOT record or spam vision_metrics!
    for (let i = 0; i < 5; i++) {
      handleFrameObservation(h.ctx, h.makeScope(false), makeObs({ timestamp: 1170 + i * 85 }));
    }
    const visionCallsAfterIdle = recordSpy.mock.calls.filter(([t]) => t === 'vision_metrics');
    expect(visionCallsAfterIdle).toHaveLength(1);
    expect(h.ctx.visionLatencyTrackerRef.current?.snapshotAndReset()).toBeNull();
  });

  it('does not acknowledge reference frame capture or pollute lastCleanFrameRef on low-confidence or diff-missing hybrid observations', () => {
    const h = setupHarness(makeSnapshot({ phase: 'YOUR_TURN', needsReferenceRefresh: true }));
    h.ctx.captureRefNextFrameRef.current = true;

    // Low-confidence observation (e.g. occluded board) -> must NOT ack or save lastCleanFrameRef
    handleFrameObservation(
      h.ctx,
      h.makeScope(true),
      makeObs({ confidence: 0.2, diffScores: new Array(64).fill(0) })
    );
    expect(h.sm.acknowledgeReferenceFrame).not.toHaveBeenCalled();
    expect(h.ctx.captureRefNextFrameRef.current).toBe(true);
    expect(h.ctx.lastCleanFrameRef.current).toBeNull();

    // Hybrid observation with probs but diffScores: null (e.g. classical settling) -> must NOT ack
    const dummyProbs = Array.from({ length: 64 }, () => new Array(13).fill(1 / 13));
    handleFrameObservation(
      h.ctx,
      h.makeScope(true),
      makeObs({ confidence: 0.62, diffScores: null, probs: dummyProbs })
    );
    expect(h.sm.acknowledgeReferenceFrame).not.toHaveBeenCalled();
    expect(h.ctx.captureRefNextFrameRef.current).toBe(true);
    expect(h.ctx.lastCleanFrameRef.current).toBeNull();

    // Clean confident board observation with diffScores -> acknowledges cleanly
    handleFrameObservation(
      h.ctx,
      h.makeScope(true),
      makeObs({ confidence: 0.85, diffScores: new Array(64).fill(0) })
    );
    expect(h.sm.acknowledgeReferenceFrame).toHaveBeenCalledTimes(1);
    expect(h.ctx.captureRefNextFrameRef.current).toBe(false);
    expect(h.ctx.lastCleanFrameRef.current).not.toBeNull();
  });

  it('routes auto-escalation to resync instead of disambiguate when BEFORE reference FEN is stale', () => {
    const postDxc4Fen = 'rnbqk1nr/ppp2ppp/4p3/8/1bpP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 0 5';
    const preDxc4Fen = 'rnbqk1nr/ppp2ppp/4p3/3p4/1bPP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 3 4';
    const h = setupHarness(makeSnapshot({ phase: 'YOUR_TURN', currentFen: postDxc4Fen }));
    h.ctx.aiVisionSettingsRef.current = {
      ...h.ctx.aiVisionSettingsRef.current,
      autoEscalateOnUncertain: true,
    };
    // Simulate preserved pre-reply BEFORE reference (still at preDxc4Fen while currentFen is postDxc4Fen)
    h.ctx.referenceFrameImageDataRef.current = fakeImage(60);
    h.ctx.referenceFrameFenRef.current = preDxc4Fen;
    h.ctx.lastEscalationPosKeyRef.current = `g1|${postDxc4Fen}|`;
    h.ctx.uncertainSinceMsRef.current = Date.now() - 5000;

    const resyncSpy = vi.fn(async () => {});
    const disambigSpy = vi.fn(async () => {});
    h.ctx.runAiVisionTaskRef.current = resyncSpy as never;
    h.ctx.runAiDisambiguateRef.current = disambigSpy as never;

    const diffScores = new Array<number>(64).fill(0.02);
    diffScores[27] = 0.72; // d5
    diffScores[52] = 0.85; // e2
    diffScores[36] = 0.82; // e4

    handleFrameObservation(h.ctx, h.makeScope(false), makeObs({ diffScores }));

    expect(resyncSpy).toHaveBeenCalledTimes(1);
    expect(resyncSpy).toHaveBeenCalledWith(
      'resync',
      'periodic',
      expect.objectContaining({
        triggerReason: 'escalate_resync_stale_before',
        fromAutoEscalation: true,
      })
    );
    expect(disambigSpy).not.toHaveBeenCalled();
  });

  it('ADR-002 Pillar A: resets uncertainSinceMsRef during slow motion (> 0.05) and defers escalation on outer-halo arm until 2.5s cap', () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(new Date('2026-12-22T12:00:00Z'));
      const w = 160;
      const hImg = 160;
      const makeRectImg = (pixelFn: (x: number, y: number) => number): ImageData => {
        const data = new Uint8ClampedArray(w * hImg * 4);
        for (let y = 0; y < hImg; y++) {
          for (let x = 0; x < w; x++) {
            const v = pixelFn(x, y);
            const i = (y * w + x) * 4;
            data[i] = v;
            data[i + 1] = v;
            data[i + 2] = v;
            data[i + 3] = 255;
          }
        }
        return { data, width: w, height: hImg, colorSpace: 'srgb' } as ImageData;
      };
      const inBoard = (x: number, y: number) => x >= 32 && x < 128 && y >= 32 && y < 128;
      const refImg = makeRectImg((x, y) => (inBoard(x, y) ? 130 : 210));
      const armImg = makeRectImg((x, y) =>
        y >= 12 && y <= 30 && x >= 32 && x <= 115 ? 85 : inBoard(x, y) ? 122 : 210
      );

      const h = setupHarness(makeSnapshot({ phase: 'YOUR_TURN', currentFen: STARTING_FEN }));
      h.ctx.aiVisionSettingsRef.current = {
        ...h.ctx.aiVisionSettingsRef.current,
        autoEscalateOnUncertain: true,
      };
      h.ctx.isBoardCalibratedRef.current = true;
      h.ctx.cornersRef.current = [
        [0.2, 0.2],
        [0.8, 0.2],
        [0.8, 0.8],
        [0.2, 0.8],
      ];
      h.ctx.referenceFrameImageDataRef.current = refImg;
      h.ctx.referenceFrameFenRef.current = STARTING_FEN;
      h.ctx.lastEscalationPosKeyRef.current = `g1|${STARTING_FEN}|`;

      const disambigSpy = vi.fn(async () => {});
      h.ctx.runAiDisambiguateRef.current = disambigSpy as never;

      const diffScores = new Array<number>(64).fill(0.01);
      diffScores[squareToIndex('h1')] = 0.42;
      diffScores[squareToIndex('g1')] = 0.28;

      // 1) Slow motion (> 0.05) resets uncertainSinceMsRef and blocks escalation
      h.ctx.uncertainSinceMsRef.current = Date.now() - 5000;
      handleFrameObservation(
        h.ctx,
        { ...h.makeScope(false), imageData: refImg },
        makeObs({ diffScores, motionScore: 0.08 })
      );
      expect(h.ctx.uncertainSinceMsRef.current).toBeNull();
      expect(disambigSpy).not.toHaveBeenCalled();

      // 2) Arm enters outer halo (still frame, motionScore=0) -> deferred while < 2.5s
      handleFrameObservation(
        h.ctx,
        { ...h.makeScope(false), imageData: armImg },
        makeObs({ diffScores, motionScore: 0 })
      );
      expect(disambigSpy).not.toHaveBeenCalled();
      expect(h.ctx.haloHoldStartedAtMsRef.current).not.toBeNull();

      vi.advanceTimersByTime(1800);
      handleFrameObservation(
        h.ctx,
        { ...h.makeScope(false), imageData: armImg },
        makeObs({ diffScores, motionScore: 0 })
      );
      expect(disambigSpy).not.toHaveBeenCalled();

      // 3) Once static deferral cap (2.5s) is reached, escalates immediately with localSignals
      vi.advanceTimersByTime(MAX_HALO_STATIC_DEFER_MS);
      handleFrameObservation(
        h.ctx,
        { ...h.makeScope(false), imageData: armImg },
        makeObs({ diffScores, motionScore: 0 })
      );
      expect(disambigSpy).toHaveBeenCalledTimes(1);
      expect(disambigSpy).toHaveBeenCalledWith(
        armImg,
        expect.anything(),
        expect.objectContaining({
          localSignals: expect.objectContaining({
            haloDeferMs: expect.any(Number),
            rimMaxFrac: expect.any(Number),
            sawHandSinceRef: true,
          }),
        })
      );
    } finally {
      vi.useRealTimers();
    }
  });

  it('ADR-002 Pillar B: suppresses flat-diff resync on untouched oblique boards until hand/motion passes over the board', () => {
    vi.useFakeTimers();
    try {
      vi.setSystemTime(new Date('2026-12-22T12:00:00Z'));
      const h = setupHarness(makeSnapshot({ phase: 'YOUR_TURN', currentFen: STARTING_FEN }));
      h.ctx.aiVisionSettingsRef.current = {
        ...h.ctx.aiVisionSettingsRef.current,
        autoEscalateOnUncertain: true,
      };
      h.ctx.referenceFrameImageDataRef.current = fakeImage(100);
      h.ctx.referenceFrameFenRef.current = STARTING_FEN;
      h.ctx.lastEscalationPosKeyRef.current = `g1|${STARTING_FEN}|`;
      h.ctx.sawHandSinceRefCaptureRef.current = false;

      const resyncSpy = vi.fn(async () => {});
      h.ctx.runAiVisionTaskRef.current = resyncSpy as never;

      // 2 mild oblique uncertain squares (1 - P = 0.50) with flat diffScores
      const mildObliqueProbs = fenToSyntheticProbs(STARTING_FEN, 0.02).map((r) => [...r]);
      const c1 = squareToIndex('c1');
      const d8 = squareToIndex('d8');
      mildObliqueProbs[c1] = mildObliqueProbs[c1].map((_, idx) => (idx === 3 ? 0.5 : idx === 0 ? 0.5 : 0));
      mildObliqueProbs[d8] = mildObliqueProbs[d8].map((_, idx) => (idx === 11 ? 0.5 : idx === 0 ? 0.5 : 0));
      const flatDiffs = new Array<number>(64).fill(0.01);

      // Untouched board (sawHandSinceRefCaptureRef = false) -> stays suppressed even after 5s!
      handleFrameObservation(h.ctx, h.makeScope(false), makeObs({ diffScores: flatDiffs, probs: mildObliqueProbs }));
      vi.advanceTimersByTime(5000);
      handleFrameObservation(h.ctx, h.makeScope(false), makeObs({ diffScores: flatDiffs, probs: mildObliqueProbs }));
      expect(resyncSpy).not.toHaveBeenCalled();

      // Now a hand passes over the board -> arms sawHandSinceRefCaptureRef
      handleFrameObservation(h.ctx, h.makeScope(false), makeObs({ isHandPresent: true, diffScores: null, probs: null }));
      expect(h.ctx.sawHandSinceRefCaptureRef.current).toBe(true);

      // After hand leaves and settles for >= 1.6s, flat-diff resync fires normally
      vi.advanceTimersByTime(200);
      handleFrameObservation(h.ctx, h.makeScope(false), makeObs({ diffScores: flatDiffs, probs: mildObliqueProbs }));
      vi.advanceTimersByTime(1700);
      handleFrameObservation(h.ctx, h.makeScope(false), makeObs({ diffScores: flatDiffs, probs: mildObliqueProbs }));
      expect(resyncSpy).toHaveBeenCalledTimes(1);
      expect(resyncSpy).toHaveBeenCalledWith(
        'resync',
        'periodic',
        expect.objectContaining({
          triggerReason: 'escalate_resync_diff_flat',
          localSignals: expect.objectContaining({
            sawHandSinceRef: true,
            neuralDisagreeCount: 2,
          }),
        })
      );
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('known piece-model doubts', () => {
  const E4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
  const FEN_E4_E5 = resolveUciMove(E4.fenAfter, 'e7e5')!.fenAfter;
  const flatDiffs = new Array<number>(64).fill(0.01);

  /** The Dec 24 board: b1 always read as empty and c3 as a white knight. */
  const withPhantomNc3 = (fen: string): number[][] => {
    const probs = fenToSyntheticProbs(fen, 0.02).map((r) => [...r]);
    const b1 = squareToIndex('b1');
    const c3 = squareToIndex('c3');
    probs[b1] = probs[b1].map((_, c) => (c === 0 ? 0.93 : c === 2 ? 0.07 : 0));
    probs[c3] = probs[c3].map((_, c) => (c === 2 ? 0.89 : c === 0 ? 0.11 : 0));
    return probs;
  };

  function setup() {
    vi.setSystemTime(new Date('2026-12-24T12:00:00Z'));
    const h = setupHarness(makeSnapshot());
    h.ctx.aiVisionSettingsRef.current = {
      ...h.ctx.aiVisionSettingsRef.current,
      autoEscalateOnUncertain: true,
    };
    h.ctx.referenceFrameImageDataRef.current = fakeImage(100);
    h.ctx.referenceFrameFenRef.current = STARTING_FEN;
    h.ctx.sawHandSinceRefCaptureRef.current = false;
    const cloudSpy = vi.fn(async () => {});
    h.ctx.runAiVisionTaskRef.current = cloudSpy as never;
    return {
      ...h,
      cloudSpy,
      confirm: (fen: string, probs: number[][]) =>
        rememberConfirmedDoubts(
          h.ctx,
          snapshotDoubts(h.ctx, makeObs({ timestamp: Date.now(), probs })),
          fen
        ),
      moveOnTo: (fen: string) => {
        h.setCurrentSnap(makeSnapshot({ currentFen: fen }));
        h.ctx.referenceFrameFenRef.current = fen;
      },
      /** Show the same flat, hand-free frame for longer than FLAT_DIFF_RESYNC_MIN_MS. */
      hold: (probs: number[][], diffScores = flatDiffs) => {
        for (let i = 0; i < 6; i++) {
          handleFrameObservation(
            h.ctx,
            h.makeScope(false),
            makeObs({ timestamp: Date.now(), diffScores, probs })
          );
          vi.advanceTimersByTime(1000);
        }
      },
    };
  }

  beforeEach(() => {
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('calls the cloud about a phantom move on an unconfirmed board, and logs which rule asked', () => {
    const h = setup();
    h.hold(withPhantomNc3(STARTING_FEN));
    expect(h.cloudSpy).toHaveBeenCalledTimes(1);
    expect(h.cloudSpy).toHaveBeenCalledWith(
      'resync',
      'periodic',
      expect.objectContaining({
        localSignals: expect.objectContaining({
          triggerRule: 'legal_move',
          triggerMove: 'b1c3',
          topNeuralSaw: 'b1:Empty:0.93,c3:wN:0.89',
        }),
      })
    );
  });

  it('stays quiet once the board was confirmed with the same doubts, including after later moves', () => {
    const h = setup();
    h.confirm(STARTING_FEN, withPhantomNc3(STARTING_FEN));
    h.hold(withPhantomNc3(STARTING_FEN));
    h.moveOnTo(FEN_E4_E5);
    h.hold(withPhantomNc3(FEN_E4_E5));
    expect(h.cloudSpy).not.toHaveBeenCalled();

    // Control: the same frames do call the cloud without the confirmed baseline.
    h.ctx.knownDoubtBaselineRef.current = null;
    h.hold(withPhantomNc3(FEN_E4_E5));
    expect(h.cloudSpy).toHaveBeenCalledTimes(1);
  });

  it('still calls about a new move that the pixel check missed', () => {
    const h = setup();
    h.confirm(STARTING_FEN, withPhantomNc3(STARTING_FEN));
    h.moveOnTo(FEN_E4_E5);
    h.hold(withPhantomNc3(resolveUciMove(FEN_E4_E5, 'g1f3')!.fenAfter));
    expect(h.cloudSpy).toHaveBeenCalledTimes(1);
    expect(h.cloudSpy).toHaveBeenCalledWith(
      'resync',
      'periodic',
      expect.objectContaining({
        localSignals: expect.objectContaining({ triggerMove: 'g1f3', knownDoubtCount: 2 }),
      })
    );
  });

  it('still calls about known doubts once a hand has been over the board', () => {
    const h = setup();
    h.confirm(STARTING_FEN, withPhantomNc3(STARTING_FEN));
    h.hold(withPhantomNc3(STARTING_FEN));
    expect(h.cloudSpy).not.toHaveBeenCalled();
    handleFrameObservation(
      h.ctx,
      h.makeScope(false),
      makeObs({ timestamp: Date.now(), isHandPresent: true, diffScores: null })
    );
    vi.advanceTimersByTime(200);
    h.hold(withPhantomNc3(STARTING_FEN));
    expect(h.cloudSpy).toHaveBeenCalledWith(
      'resync',
      'periodic',
      expect.objectContaining({
        localSignals: expect.objectContaining({ triggerRule: 'hand_seen' }),
      })
    );
  });

  it('forgets doubts when the corners, orientation or calibration change', () => {
    const h = setup();
    const confirm = () => h.confirm(STARTING_FEN, withPhantomNc3(STARTING_FEN));
    confirm();
    expect(getKnownDoubts(h.ctx)?.size).toBe(2);

    const corners = h.ctx.cornersRef.current;
    h.ctx.cornersRef.current = corners.map(([x, y]) => [x + 0.02, y]) as typeof corners;
    expect(getKnownDoubts(h.ctx)).toBeNull();
    h.ctx.cornersRef.current = corners;

    const orientation = h.ctx.orientationRef.current;
    h.ctx.orientationRef.current = orientation === 'white' ? 'black' : 'white';
    expect(getKnownDoubts(h.ctx)).toBeNull();
    h.ctx.orientationRef.current = orientation;
    expect(getKnownDoubts(h.ctx)?.size).toBe(2);

    h.ctx.setIsBoardCalibrated(false);
    expect(h.ctx.knownDoubtBaselineRef.current).toBeNull();
  });

  it('never learns doubts from a stale, hand-covered or since-moved view', () => {
    const h = setup();
    const probs = withPhantomNc3(STARTING_FEN);
    const now = Date.now();
    expect(snapshotDoubts(h.ctx, makeObs({ timestamp: now - 3000, probs }))).toBeNull();
    expect(snapshotDoubts(h.ctx, makeObs({ timestamp: now, probs, isHandPresent: true }))).toBeNull();

    const snapshot = snapshotDoubts(h.ctx, makeObs({ timestamp: now, probs }));
    const corners = h.ctx.cornersRef.current;
    h.ctx.cornersRef.current = corners.map(([x, y]) => [x + 0.02, y]) as typeof corners;
    rememberConfirmedDoubts(h.ctx, snapshot, STARTING_FEN);
    expect(h.ctx.knownDoubtBaselineRef.current).toBeNull();
  });

  // What the reply guard relies on after it has acted (see replyGuard.ts).
  const FEN_QD6 = '5rk1/3bbpp1/p2q1n1p/2p5/2BP4/P1N1PQ2/1P3PPP/1R3RK1 w - - 2 17';
  const NE4_PROBS = fenToSyntheticProbs(resolveUciMove(FEN_QD6, 'c3e4')!.fenAfter, 0.02);

  it('a BEFORE from before Ne4 makes the move visible again: a before/after check, not a blind one', () => {
    const h = setup();
    h.moveOnTo(FEN_QD6);
    const disambiguateSpy = vi.fn(async () => {});
    h.ctx.runAiDisambiguateRef.current = disambiguateSpy as never;
    const diffs = [...flatDiffs];
    diffs[squareToIndex('c3')] = 0.7;
    diffs[squareToIndex('e4')] = 0.8;
    h.hold(NE4_PROBS, diffs);
    expect(disambiguateSpy).toHaveBeenCalled();
    expect(h.cloudSpy).not.toHaveBeenCalled();
  });

  it('a re-check really happens on a board that has not changed since the last check', () => {
    const answers = { clearsFingerprint: true, keepsFingerprint: false };
    for (const [name, clears] of Object.entries(answers)) {
      const h = setup();
      h.moveOnTo(FEN_QD6);
      h.hold(NE4_PROBS);
      expect(h.cloudSpy, name).toHaveBeenCalledTimes(1);
      h.ctx.lastEscalatedAtRef.current = Date.now();
      if (clears) h.ctx.lastEscalatedFingerprintRef.current = null;
      h.hold(NE4_PROBS);
      expect(h.cloudSpy, name).toHaveBeenCalledTimes(clears ? 2 : 1);
    }
  });

  it('sightings come from clean frames only, and are dropped when the camera view changes', () => {
    const h = setup();
    h.moveOnTo(FEN_QD6);
    const show = (patch: Partial<BoardObservation>) =>
      handleFrameObservation(
        h.ctx,
        h.makeScope(false),
        makeObs({ timestamp: Date.now(), diffScores: flatDiffs, probs: fenToSyntheticProbs(FEN_QD6, 0.02), ...patch })
      );
    const seen = () => h.ctx.squareSightingsRef.current?.counts.get('c3:wN') ?? 0;
    show({ isHandPresent: true });
    show({ motionScore: 0.5 });
    show({ isCached: true });
    expect(seen()).toBe(0);
    show({});
    show({});
    expect(seen()).toBe(2);
    h.ctx.cornersRef.current = h.ctx.cornersRef.current.map(([x, y]) => [x + 0.02, y]) as never;
    show({});
    expect(seen()).toBe(1);
  });
});
