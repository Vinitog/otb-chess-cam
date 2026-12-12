import { afterEach, describe, expect, it, vi } from 'vitest';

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
import { STARTING_FEN } from '../../../core/legalMoveTracker.ts';
import { clientTelemetry, VisionLatencyTracker } from '../../../platform/clientTelemetry.ts';
import { useControllerStore } from '../useControllerStore.ts';
import { createControllerCtx } from '../context.ts';
import { applySyncActions } from '../syncActions.ts';
import { handleFrameObservation } from '../frameLoop.ts';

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
    reqPosKey: `${initialSnap.gameId ?? ''}|${initialSnap.currentFen}|${currentSnap.phase}|${currentSnap.pendingOpponent?.move.uci ?? ''}`,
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
});
