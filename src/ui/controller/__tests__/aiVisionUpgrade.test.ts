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
  BoardCorners,
  BoardObservation,
  BoardVisionEngine,
  GameSyncSnapshot,
} from '../../../types/index.ts';
import { STARTING_FEN, resolveUciMove, squareToIndex } from '../../../core/legalMoveTracker.ts';
import {
  DEFAULT_SHADOW_VLM_MODEL,
  DEFAULT_VLM_MODEL,
  computeBoardFingerprint,
  computeFingerprintDiff,
  shouldAutoEscalateToVlm,
} from '../../../cv/index.ts';
import { fenToSyntheticProbs } from '../../../cv/simulatedEngine.ts';
import { useControllerStore } from '../useControllerStore.ts';
import { createControllerCtx, type ControllerCtx } from '../context.ts';
import { AI_VISION_SETTINGS_STORAGE_KEY, loadSavedAiVisionSettings } from '../persistence.ts';
import { runAiVisionTaskImpl } from '../aiVisionTask.ts';
import {
  findSuspectedMove,
  MAX_SUSPECTED_MOVE_RECHECKS,
  recordSightings,
} from '../replyGuard.ts';
import { rememberFullFrame } from '../cloudPhotos.ts';
import { applySyncActions } from '../syncActions.ts';
import { runStartSetupCheckImpl } from '../setupCheck.ts';
import { MAX_REJECTED_MOVE_RETRIES, runAiDisambiguateImpl } from '../disambiguate.ts';

const FEN_AFTER_E4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
const FEN_AFTER_E4_E5 = 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2';

const VALID_CORNERS: BoardCorners = [
  [0.2, 0.15],
  [0.8, 0.15],
  [0.88, 0.85],
  [0.12, 0.85],
];

function fakeImage(fill = 120, w = 64, h = 64): ImageData {
  const data = new Uint8ClampedArray(w * h * 4).fill(fill);
  return { data, width: w, height: h, colorSpace: 'srgb' } as ImageData;
}

function makeSnapshot(patch: Partial<GameSyncSnapshot> = {}): GameSyncSnapshot {
  return {
    phase: 'YOUR_TURN',
    gameId: 'g-test-1',
    currentFen: FEN_AFTER_E4,
    playerColor: 'w',
    moveHistory: [],
    pendingOpponent: null,
    pendingOutgoing: null,
    candidateMove: null,
    mismatch: null,
    needsReferenceRefresh: false,
    ...patch,
  } as unknown as GameSyncSnapshot;
}

function makeObs(patch: Partial<BoardObservation> = {}): BoardObservation {
  return {
    timestamp: Date.now(),
    isHandPresent: false,
    motionScore: 0,
    diffScores: new Array(64).fill(0),
    probs: null,
    confidence: 0.9,
    latencyMs: 6,
    engineId: 'hybrid-neural',
    ...patch,
  };
}

function makeHarness(snap: GameSyncSnapshot = makeSnapshot()) {
  const store = useControllerStore();
  const ctx = createControllerCtx(store.refs, store.setters);

  const sm = {
    getSnapshot: vi.fn(() => snap),
    acknowledgeReferenceFrame: vi.fn(),
    deferOpponentRepeat: vi.fn(),
    confirmOpponentMoveManually: vi.fn(() => []),
    confirmOpponentAndStartPendingSend: vi.fn(() => ({ result: { ok: true }, actions: [] })),
    startPendingSendFromVlm: vi.fn(() => ({ result: { ok: true }, actions: [] })),
  };
  const audio = {
    playCue: vi.fn(),
    cancelSpeechForTypes: vi.fn(),
    playBoardLockedChime: vi.fn(),
  };
  const engine = {
    id: 'hybrid-neural',
    setReferenceFrame: vi.fn(),
  } as unknown as BoardVisionEngine;

  ctx.stateMachineRef.current = sm as never;
  ctx.audioManagerRef.current = audio as never;
  ctx.visionEngineRef.current = engine;
  ctx.streamRef.current = {} as MediaStream;
  ctx.engineIdRef.current = 'hybrid-neural';
  ctx.cornersRef.current = VALID_CORNERS;
  ctx.isBoardCalibratedRef.current = true;
  ctx.orientationRef.current = 'white';

  const frame = fakeImage();
  ctx.ports.executeSyncActions = vi.fn();
  ctx.ports.syncSnapshot = vi.fn(() => snap);
  ctx.ports.speakSystemError = vi.fn();
  ctx.ports.reprojectReferenceFrameIfValid = vi.fn();
  ctx.ports.captureCurrentFrameImageData = vi.fn(() => frame);
  ctx.ports.isLiveBoardStillMatchingAnalyzedFrame = vi.fn(() => true);

  return { ctx, sm, audio, engine, frame };
}

function installFakeCanvasDom(): () => void {
  const origDoc = globalThis.document;
  const fakeCtx = {
    save: vi.fn(),
    restore: vi.fn(),
    fillRect: vi.fn(),
    strokeRect: vi.fn(),
    fillText: vi.fn(),
    beginPath: vi.fn(),
    arc: vi.fn(),
    fill: vi.fn(),
    stroke: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    rect: vi.fn(),
    clip: vi.fn(),
    translate: vi.fn(),
    rotate: vi.fn(),
    drawImage: vi.fn(),
    putImageData: vi.fn(),
    measureText: vi.fn(() => ({ width: 50 })),
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    imageSmoothingEnabled: true,
    imageSmoothingQuality: 'high',
  };
  const fakeCanvas = {
    width: 0,
    height: 0,
    getContext: vi.fn(() => fakeCtx),
    toDataURL: vi.fn(() => 'data:image/jpeg;base64,' + 'A'.repeat(200)),
  };
  (globalThis as unknown as { document: unknown }).document = {
    createElement: vi.fn(() => ({ ...fakeCanvas })),
  };
  return () => {
    (globalThis as unknown as { document: unknown }).document = origDoc;
  };
}

function mockVisionFetch(responseBody: Record<string, unknown>) {
  const calls: Array<{ url: string; body: Record<string, unknown> }> = [];
  const fetchMock = vi.fn(async (url: string | URL, init?: RequestInit) => {
    const parsed = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
    calls.push({ url: String(url), body: parsed });
    return new Response(JSON.stringify({ ok: true, latencyMs: 120, model: DEFAULT_VLM_MODEL, ...responseBody }), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
  });
  vi.stubGlobal('fetch', fetchMock);
  return { calls, fetchMock };
}

describe('AI Vision Upgrade & Smart Manual Rescan', () => {
  let restoreDom: (() => void) | null = null;
  const origWindow = globalThis.window;

  beforeEach(() => {
    restoreDom = installFakeCanvasDom();
  });

  afterEach(() => {
    restoreDom?.();
    restoreDom = null;
    (globalThis as unknown as { window: unknown }).window = origWindow;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('loadSavedAiVisionSettings locks model, shadow compare, and periodic sync off even when legacy storage exists', () => {
    const store = new Map<string, string>();
    store.set(
      AI_VISION_SETTINGS_STORAGE_KEY,
      JSON.stringify({
        model: 'google/gemini-4-hydrogen',
        shadowModel: 'qwen/qwen4-35b-a3b',
        shadowCompareEnabled: true,
        periodicIntervalSec: 60,
        autoEscalateOnUncertain: false,
        onlyWhenChangedOrUncertain: false,
        autoRefineCorners: false,
      })
    );
    (globalThis as unknown as { window: unknown }).window = {
      localStorage: {
        getItem: (k: string) => store.get(k) ?? null,
      },
    };

    const loaded = loadSavedAiVisionSettings();
    expect(loaded.model).toBe(DEFAULT_VLM_MODEL);
    expect(loaded.shadowModel).toBe(DEFAULT_SHADOW_VLM_MODEL);
    expect(loaded.shadowCompareEnabled).toBe(false);
    expect(loaded.periodicIntervalSec).toBe(0);
    expect(loaded.autoEscalateOnUncertain).toBe(false);
    expect(loaded.autoRefineCorners).toBe(false);
  });

  it('runAiVisionTaskImpl preserves BEFORE on matched_current echo when MobileNetV4 disagrees (even if ref was null), and omits model fields', async () => {
    const { ctx, sm, engine, frame } = makeHarness(makeSnapshot({ currentFen: STARTING_FEN }));
    const oldRef = fakeImage(11, 64, 64);
    ctx.referenceFrameImageDataRef.current = oldRef;
    ctx.referenceFrameFenRef.current = STARTING_FEN;
    ctx.lastObservationRef.current = makeObs({
      timestamp: Date.now(),
      probs: fenToSyntheticProbs(FEN_AFTER_E4_E5, 0.02),
    });

    const { calls } = mockVisionFetch({
      mode: 'resync',
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      fenPlacement: STARTING_FEN.split(' ')[0],
      matchesExpected: true,
      discrepancies: [],
      suggestedHint: null,
      confidence: 0.95,
      issues: [],
    });

    await runAiVisionTaskImpl(ctx, 'resync', 'manual', { overrideFrame: frame });

    expect(calls).toHaveLength(1);
    expect(calls[0].body.model).toBeUndefined();
    expect(calls[0].body.shadowModel).toBeUndefined();
    expect(calls[0].body.hasExpectedDiagram).toBe(true);
    expect(calls[0].body.perspectiveLeanAxis).toBe('1_to_8');
    expect(calls[0].body.diagramLayout).toBe('ranks_8_to_1_files_a_to_h');
    // BEFORE baseline MUST NOT be overwritten when neural detector strongly disagrees with currentFen
    expect(ctx.referenceFrameImageDataRef.current).toBe(oldRef);
    expect(engine.setReferenceFrame).not.toHaveBeenCalled();
    expect(sm.acknowledgeReferenceFrame).not.toHaveBeenCalled();

    // Also protects when referenceFrameImageDataRef was null (refuses to anchor a moved frame as BEFORE)
    ctx.referenceFrameImageDataRef.current = null;
    await runAiVisionTaskImpl(ctx, 'resync', 'manual', { overrideFrame: frame });
    expect(ctx.referenceFrameImageDataRef.current).toBeNull();
    expect(engine.setReferenceFrame).not.toHaveBeenCalled();
  });

  it('runAiVisionTaskImpl discards conservation-violating mismatch reads cleanly', async () => {
    const { ctx, frame } = makeHarness(makeSnapshot({ currentFen: STARTING_FEN }));
    // Impossible board: 9 black pawns (extra black pawn added on d5 with all 8 on 7th rank)
    const bogusPlacement = 'rnbqkbnr/pppppppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR';
    mockVisionFetch({
      mode: 'resync',
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      fenPlacement: bogusPlacement,
      matchesExpected: false,
      discrepancies: [],
      suggestedHint: null,
      confidence: 0.93,
      issues: [],
    });

    const setErrSpy = vi.spyOn(ctx, 'setAiVisionError');
    const setLastSpy = vi.spyOn(ctx, 'setAiVisionLastResult');

    await runAiVisionTaskImpl(ctx, 'resync', 'manual', { overrideFrame: frame });

    expect(ctx.consecutiveResyncMismatchRef.current).toBe(0);
    expect(setErrSpy).toHaveBeenCalledWith(expect.stringContaining('Discarded impossible cloud board read'));
    expect(setLastSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        syncKind: 'no_fen',
        discrepancies: [],
      })
    );
  });

  it('runStartSetupCheckImpl fast-fails locally on pre-game unreset board and omits model/pendingOpponentMove on manual cloud recheck', async () => {
    const preGameSnap = makeSnapshot({ phase: 'IDLE', gameId: null, currentFen: STARTING_FEN });
    const { ctx, frame } = makeHarness(preGameSnap);
    const unresetFen = 'r2q1rk1/pp1n1ppp/2pNpn2/6B1/3P4/3Q1N2/PPP2PPP/R4RK1 b - - 0 12';
    const { fetchMock } = mockVisionFetch({
      mode: 'resync',
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      fenPlacement: STARTING_FEN.split(' ')[0],
      discrepancies: [],
      suggestedHint: null,
      confidence: 0.96,
      issues: [],
    });

    const setSetupSpy = vi.spyOn(ctx, 'setBoardSetupCheck');

    // Non-manual pre-game check sees 6+ severe mismatches -> $0/0ms local fast-fail without cloud call
    await runStartSetupCheckImpl(ctx, frame, false, {
      reason: 'pre_game_start_check',
      obs: makeObs({
        timestamp: Date.now(),
        confidence: 0.85,
        probs: fenToSyntheticProbs(unresetFen, 0.02),
      }),
    });

    expect(fetchMock).not.toHaveBeenCalled();
    expect(setSetupSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        status: 'mismatch',
        source: 'local_neural',
      })
    );

    // Manual recheck bypasses fast-fail and calls cloud resync without model or pendingOpponentMove
    ctx.setupMismatchFingerprintRef.current = null;
    await runStartSetupCheckImpl(ctx, frame, true, {
      reason: 'pre_game_recheck_manual',
      obs: makeObs({
        timestamp: Date.now(),
        confidence: 0.85,
        probs: fenToSyntheticProbs(unresetFen, 0.02),
      }),
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const sentBody = JSON.parse(String(fetchMock.mock.calls[0]?.[1]?.body ?? '{}'));
    expect(sentBody.model).toBeUndefined();
    expect(sentBody.pendingOpponentMove).toBeUndefined();
    expect(sentBody.hasExpectedDiagram).toBe(true);
  });

  it('runAiDisambiguateImpl manual trigger awaits resync fallback on unchanged and aborts without fallback on hand_present', async () => {
    const { ctx, audio, frame } = makeHarness(makeSnapshot({ currentFen: STARTING_FEN }));
    ctx.referenceFrameImageDataRef.current = fakeImage(50, 64, 64);
    ctx.referenceFrameFenRef.current = STARTING_FEN;

    const e2Idx = squareToIndex('e2');
    const e4Idx = squareToIndex('e4');
    const diffScores = new Array<number>(64).fill(0.01);
    diffScores[e2Idx] = 0.85;
    diffScores[e4Idx] = 0.85;
    const obs = makeObs({ timestamp: Date.now(), diffScores, probs: fenToSyntheticProbs(FEN_AFTER_E4, 0.03) });

    let fallbackWasBusyWhenCalled: boolean | null = null;
    const followUpSpy = vi.fn(async () => {
      fallbackWasBusyWhenCalled = ctx.aiVisionBusyRef.current;
    });
    ctx.runAiVisionTaskRef.current = followUpSpy as unknown as ControllerCtx['runAiVisionTaskRef']['current'];

    const { calls } = mockVisionFetch({
      mode: 'disambiguate',
      verdict: 'unchanged',
      detectedUci: null,
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      discrepancies: [],
      suggestedHint: null,
      confidence: 0.88,
      issues: [],
    });

    await runAiDisambiguateImpl(ctx, frame, obs, {
      trigger: 'manual',
      triggerReason: 'manual_rescan_disambiguate',
    });

    expect(calls).toHaveLength(1);
    expect(calls[0].body.model).toBeUndefined();
    expect(calls[0].body.shadowModel).toBeUndefined();
    expect(calls[0].body.perspectiveLeanAxis).toBe('1_to_8');
    expect(fallbackWasBusyWhenCalled).toBe(false);
    expect(ctx.aiVisionBusyRef.current).toBe(false);
    expect(followUpSpy).toHaveBeenCalledWith('resync', 'manual', {
      triggerReason: 'manual_rescan_fallback_after_unchanged',
      overrideFrame: frame,
      fromAutoEscalation: false,
    });

    // Now test hand_present on manual trigger: sets error and does NOT trigger resync fallback
    followUpSpy.mockClear();
    const setErrSpy = vi.spyOn(ctx, 'setAiVisionError');
    mockVisionFetch({
      mode: 'disambiguate',
      verdict: 'hand_present',
      detectedUci: null,
      boardVisible: true,
      handPresent: true,
      orientation: 'white',
      discrepancies: [],
      suggestedHint: 'Hand covering center squares',
      confidence: 0.9,
      issues: [],
    });

    await runAiDisambiguateImpl(ctx, frame, obs, {
      trigger: 'manual',
      triggerReason: 'manual_rescan_disambiguate',
    });

    expect(setErrSpy).toHaveBeenCalledWith('Hand detected over the board — remove hand and try again.');
    expect(followUpSpy).not.toHaveBeenCalled();

    // Ensure resolveUciMove wasn't unused import check if any
    expect(resolveUciMove(STARTING_FEN, 'e2e4')?.san).toBe('e4');
    expect(audio.cancelSpeechForTypes).toHaveBeenCalled();
  });

  it('rescues an in-flight disambiguate matched_opponent_and_player_move (5.e4) if user tapped I Placed It mid-request', async () => {
    const preDxc4Fen = 'rnbqk1nr/ppp2ppp/4p3/3p4/1bPP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 3 4';
    const dxc4 = resolveUciMove(preDxc4Fen, 'd5c4')!;
    const postDxc4Fen = dxc4.fenAfter;
    const e4Reply = resolveUciMove(postDxc4Fen, 'e2e4')!;

    let currentSnap = makeSnapshot({
      phase: 'AWAITING_OPPONENT_EXECUTION',
      currentFen: preDxc4Fen,
      pendingOpponent: {
        move: dxc4,
        receivedAtMs: 1000,
        lastAnnouncedAtMs: 1000,
        announceCount: 1,
      },
    });
    const { ctx, sm, frame } = makeHarness(currentSnap);
    sm.getSnapshot = vi.fn(() => currentSnap);
    ctx.referenceFrameImageDataRef.current = fakeImage(50, 64, 64);
    ctx.referenceFrameFenRef.current = preDxc4Fen;

    const diffScores = new Array<number>(64).fill(0.02);
    diffScores[squareToIndex('d5')] = 0.72;
    diffScores[squareToIndex('e2')] = 0.85;
    diffScores[squareToIndex('e4')] = 0.82;
    const obs = makeObs({
      timestamp: Date.now(),
      diffScores,
      probs: fenToSyntheticProbs(e4Reply.fenAfter, 0.03),
      perspectiveBleedDir: [0, -1],
    });

    // Simulate user tapping "I Placed It" while the VLM disambiguate fetch is still in-flight!
    const fetchMock = vi.fn(async () => {
      currentSnap = makeSnapshot({
        phase: 'YOUR_TURN',
        currentFen: postDxc4Fen,
        pendingOpponent: null,
      });
      return new Response(
        JSON.stringify({
          ok: true,
          latencyMs: 180,
          model: DEFAULT_VLM_MODEL,
          mode: 'disambiguate',
          verdict: 'matched_opponent_and_player_move',
          detectedUci: 'e2e4',
          boardVisible: true,
          handPresent: false,
          orientation: 'white',
          discrepancies: [],
          suggestedHint: 'Confirmed 4...dxc4 and White reply 5.e4.',
          confidence: 0.94,
          issues: [],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    });
    vi.stubGlobal('fetch', fetchMock);

    await runAiDisambiguateImpl(ctx, frame, obs, { trigger: 'periodic' });

    expect(sm.startPendingSendFromVlm).toHaveBeenCalledWith('e2e4', expect.any(Number));
    expect(ctx.pendingVlmCommitRef.current?.uci).toBe('e2e4');
  });

  it('passes perspectiveBleedDir during resync so 5.e4 is detected even when c4 pawn is hidden behind Nc3', async () => {
    const preDxc4Fen = 'rnbqk1nr/ppp2ppp/4p3/3p4/1bPP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 3 4';
    const dxc4 = resolveUciMove(preDxc4Fen, 'd5c4')!;
    const postDxc4Fen = dxc4.fenAfter;

    const { ctx, sm, frame } = makeHarness(
      makeSnapshot({
        phase: 'YOUR_TURN',
        currentFen: postDxc4Fen,
        pendingOpponent: null,
      })
    );
    ctx.lastObservationRef.current = makeObs({
      timestamp: Date.now(),
      perspectiveBleedDir: [0, -1],
    });

    // Observed placement has 5.e4 played AND c4 missing (hidden behind Nc3)
    mockVisionFetch({
      mode: 'resync',
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      fenPlacement: 'rnbqk1nr/ppp2ppp/4p3/8/1b1PP3/2N2N2/PP3PPP/R1BQKB1R',
      matchesExpected: false,
      discrepancies: [],
      suggestedHint: null,
      confidence: 0.95,
      issues: [],
    });

    await runAiVisionTaskImpl(ctx, 'resync', 'periodic', {
      overrideFrame: frame,
      fromAutoEscalation: true,
    });

    expect(sm.startPendingSendFromVlm).toHaveBeenCalledWith('e2e4', expect.any(Number));
  });

  it('rescues an in-flight resync matched_opponent_and_player_move if user tapped I Placed It mid-request', async () => {
    const preDxc4Fen = 'rnbqk1nr/ppp2ppp/4p3/3p4/1bPP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 3 4';
    const dxc4 = resolveUciMove(preDxc4Fen, 'd5c4')!;
    const postDxc4Fen = dxc4.fenAfter;

    let currentSnap = makeSnapshot({
      phase: 'AWAITING_OPPONENT_EXECUTION',
      currentFen: preDxc4Fen,
      pendingOpponent: {
        move: dxc4,
        receivedAtMs: 1000,
        lastAnnouncedAtMs: 1000,
        announceCount: 1,
      },
    });
    const { ctx, sm, frame } = makeHarness(currentSnap);
    sm.getSnapshot = vi.fn(() => currentSnap);
    ctx.lastObservationRef.current = makeObs({
      timestamp: Date.now(),
      perspectiveBleedDir: [0, -1],
    });

    const fetchMock = vi.fn(async () => {
      currentSnap = makeSnapshot({
        phase: 'YOUR_TURN',
        currentFen: postDxc4Fen,
        pendingOpponent: null,
      });
      return new Response(
        JSON.stringify({
          ok: true,
          latencyMs: 210,
          model: DEFAULT_VLM_MODEL,
          mode: 'resync',
          boardVisible: true,
          handPresent: false,
          orientation: 'white',
          fenPlacement: 'rnbqk1nr/ppp2ppp/4p3/8/1b1PP3/2N2N2/PP3PPP/R1BQKB1R',
          matchesExpected: false,
          discrepancies: [],
          suggestedHint: null,
          confidence: 0.94,
          issues: [],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    });
    vi.stubGlobal('fetch', fetchMock);

    await runAiVisionTaskImpl(ctx, 'resync', 'periodic', {
      overrideFrame: frame,
      fromAutoEscalation: true,
    });

    expect(sm.startPendingSendFromVlm).toHaveBeenCalledWith('e2e4', expect.any(Number));
    expect(ctx.pendingVlmCommitRef.current?.uci).toBe('e2e4');
  });

  it('uses plain-English piece names in local neural setup mismatch hints and aborts in-flight rescue if move was canceled or board changed', async () => {
    // 1. Pre-game unreset local neural mismatch must never expose raw wP/bR codes
    const { ctx: setupCtx, frame: setupFrame } = makeHarness(
      makeSnapshot({ phase: 'IDLE', gameId: null, currentFen: STARTING_FEN })
    );
    const setCheckSpy = vi.spyOn(setupCtx, 'setBoardSetupCheck');
    const unresetObs = makeObs({
      timestamp: Date.now(),
      probs: fenToSyntheticProbs('8/8/8/8/8/8/8/4K2k w - - 0 1', 0.02),
    });
    await runStartSetupCheckImpl(setupCtx, setupFrame, false, {
      reason: 'pre_game_start_check',
      obs: unresetObs,
    });
    const mismatchCall = setCheckSpy.mock.calls.find(
      ([arg]) => typeof arg === 'object' && arg?.status === 'mismatch'
    );
    expect(mismatchCall).toBeDefined();
    const mismatchHint = String((mismatchCall?.[0] as { hint?: string })?.hint ?? '');
    expect(mismatchHint).toMatch(/black rook|black knight|white pawn|empty square/i);
    expect(mismatchHint).not.toMatch(/\b[wb][PNBRQK]\b/);

    // 2. In-flight disambiguate rescue aborts cleanly when startPendingSendFromVlm rejects (e.g. just canceled)
    const preDxc4Fen = 'rnbqk1nr/ppp2ppp/4p3/3p4/1bPP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 3 4';
    const dxc4 = resolveUciMove(preDxc4Fen, 'd5c4')!;
    const postDxc4Fen = dxc4.fenAfter;
    const e4Reply = resolveUciMove(postDxc4Fen, 'e2e4')!;

    let currentSnap = makeSnapshot({
      phase: 'AWAITING_OPPONENT_EXECUTION',
      currentFen: preDxc4Fen,
      pendingOpponent: {
        move: dxc4,
        receivedAtMs: 1000,
        lastAnnouncedAtMs: 1000,
        announceCount: 1,
      },
    });
    const { ctx, sm, frame } = makeHarness(currentSnap);
    sm.getSnapshot = vi.fn(() => currentSnap);
    sm.startPendingSendFromVlm = vi.fn(() => ({
      result: { ok: false, error: 'Move "e4" was just canceled.' },
      actions: [],
    }));
    const setLastResultSpy = vi.spyOn(ctx, 'setAiVisionLastResult');
    ctx.referenceFrameImageDataRef.current = fakeImage(50, 64, 64);
    ctx.referenceFrameFenRef.current = preDxc4Fen;

    const diffScores = new Array<number>(64).fill(0.02);
    diffScores[squareToIndex('d5')] = 0.72;
    diffScores[squareToIndex('e2')] = 0.85;
    diffScores[squareToIndex('e4')] = 0.82;
    const obs = makeObs({
      timestamp: Date.now(),
      diffScores,
      probs: fenToSyntheticProbs(e4Reply.fenAfter, 0.03),
      perspectiveBleedDir: [0, -1],
    });

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        currentSnap = makeSnapshot({
          phase: 'YOUR_TURN',
          currentFen: postDxc4Fen,
          pendingOpponent: null,
        });
        return new Response(
          JSON.stringify({
            ok: true,
            latencyMs: 180,
            model: DEFAULT_VLM_MODEL,
            mode: 'disambiguate',
            verdict: 'matched_opponent_and_player_move',
            detectedUci: 'e2e4',
            boardVisible: true,
            handPresent: false,
            orientation: 'white',
            discrepancies: [],
            suggestedHint: 'Confirmed dxc4 and wP moved to e4.',
            confidence: 0.94,
            issues: [],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      })
    );

    await runAiDisambiguateImpl(ctx, frame, obs, { trigger: 'periodic' });

    expect(ctx.pendingVlmCommitRef.current).toBeNull();
    expect(setLastResultSpy).not.toHaveBeenCalled();
  });

  it('ADR-002 Pillar B: high-confidence matched_current on flat diff marks position verified without overwriting BEFORE', async () => {
    const { ctx, engine, frame } = makeHarness(makeSnapshot({ currentFen: STARTING_FEN }));
    const oldRef = fakeImage(11, 64, 64);
    ctx.referenceFrameImageDataRef.current = oldRef;
    ctx.referenceFrameFenRef.current = STARTING_FEN;
    ctx.lastObservationRef.current = makeObs({
      timestamp: Date.now(),
      diffScores: new Array(64).fill(0.01),
      probs: fenToSyntheticProbs(FEN_AFTER_E4_E5, 0.02),
    });

    mockVisionFetch({
      mode: 'resync',
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      fenPlacement: STARTING_FEN.split(' ')[0],
      matchesExpected: true,
      discrepancies: [],
      suggestedHint: null,
      confidence: 0.96,
      issues: [],
    });

    await runAiVisionTaskImpl(ctx, 'resync', 'periodic', {
      triggerReason: 'escalate_resync_diff_flat',
      overrideFrame: frame,
      fromAutoEscalation: true,
    });

    // BEFORE must remain untouched while neural disagrees, AND position is marked verified to prevent loops
    expect(ctx.referenceFrameImageDataRef.current).toBe(oldRef);
    expect(engine.setReferenceFrame).not.toHaveBeenCalled();
    expect(ctx.resyncVerifiedCurrentPosKeyRef.current).toBe(`g-test-1|${STARTING_FEN}|`);
    expect(ctx.lastEscalatedAtRef.current).toBeGreaterThan(0);
  });

  it('ADR-002 Phase 1/3: forwards localSignals (including wouldShadowVeto) to visionProxy on disambiguate', async () => {
    const { ctx, frame } = makeHarness(makeSnapshot({ currentFen: STARTING_FEN }));
    ctx.referenceFrameImageDataRef.current = fakeImage(50, 64, 64);
    ctx.referenceFrameFenRef.current = STARTING_FEN;

    const shadowDiffs = new Array<number>(64).fill(0.01);
    shadowDiffs[squareToIndex('h1')] = 0.38;
    shadowDiffs[squareToIndex('g1')] = 0.25;
    const obs = makeObs({
      timestamp: Date.now(),
      diffScores: shadowDiffs,
      probs: fenToSyntheticProbs(STARTING_FEN, 0.03),
    });

    const { calls } = mockVisionFetch({
      mode: 'disambiguate',
      verdict: 'unchanged',
      detectedUci: null,
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      discrepancies: [],
      suggestedHint: null,
      confidence: 0.98,
      issues: [],
    });

    await runAiDisambiguateImpl(ctx, frame, obs, { trigger: 'periodic' });

    expect(calls).toHaveLength(1);
    expect(calls[0].body.localSignals).toMatchObject({
      changedCount: 2,
      maxDiff: 0.38,
      wouldShadowVeto: true,
    });
  });

  describe('a confident cloud move the phone rejects (Bxb8 in game maia3-1-1798098795314)', () => {
    const FEN = '1r1q1rk1/3bbpp1/p4n1p/2p5/2BP1B2/P1N1PQ2/1P3PPP/1R2K2R w K - 0 15';
    const BXB8 = {
      mode: 'disambiguate',
      verdict: 'matched_legal_move',
      detectedUci: 'f4b8',
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      discrepancies: [],
      suggestedHint: null,
      confidence: 0.98,
      issues: [],
    };

    /** The reading from the game: f4 clearly empty, and glare making b8 look empty as well. */
    function setup(b8Empty: number, f4Empty = 1) {
      const probs = fenToSyntheticProbs(resolveUciMove(FEN, 'f4b8')!.fenAfter, 0.02).map((r) => [...r]);
      const set = (sq: string, empty: number, other: number) => {
        const i = squareToIndex(sq);
        probs[i] = probs[i].map((_, c) => (c === 0 ? empty : c === other ? 1 - empty : 0));
      };
      set('b8', b8Empty, 10);
      set('f4', f4Empty, 3);
      const diffScores = new Array<number>(64).fill(0.02);
      diffScores[squareToIndex('b8')] = 0.87;
      diffScores[squareToIndex('f4')] = 0.87;
      const h = makeHarness(makeSnapshot({ currentFen: FEN }));
      h.ctx.referenceFrameImageDataRef.current = fakeImage(50);
      h.ctx.referenceFrameFenRef.current = FEN;
      const logSpy = vi.fn();
      h.ctx.recordVisionInvocation = logSpy;
      const run = (response: Record<string, unknown> = BXB8) => {
        mockVisionFetch(response);
        return runAiDisambiguateImpl(h.ctx, h.frame, makeObs({ probs, diffScores }));
      };
      /** Would the frame loop ask again `ms` from now about this same, unchanged picture? */
      const asksAgainAfter = (ms: number) => {
        const fpDiff = computeFingerprintDiff(
          h.ctx.lastEscalatedFingerprintRef.current,
          computeBoardFingerprint(h.frame, VALID_CORNERS)
        );
        return shouldAutoEscalateToVlm({
          enabled: true,
          cameraActive: true,
          tabVisible: true,
          isBusy: false,
          isHandPresent: false,
          phase: 'YOUR_TURN',
          uncertainDurationMs: ms,
          nowMs: Date.now() + ms,
          lastEscalatedAtMs: h.ctx.lastEscalatedAtRef.current,
          frameDiffSinceLastEscalation: fpDiff,
          cooldownMs: fpDiff >= 0.022 ? 2500 : 8000,
        }).shouldRun;
      };
      return { ...h, logSpy, run, asksAgainAfter };
    }

    it('asks again after a few seconds on an unchanged picture, at most 3 times', async () => {
      const h = setup(0.82);
      for (let i = 1; i <= MAX_REJECTED_MOVE_RETRIES; i++) {
        await h.run();
        expect(h.logSpy.mock.lastCall![0]).toMatchObject({
          disposition: 'discarded_contradicted',
          details: expect.stringContaining(`rejected=destination_empty_neural retry=${i}/3`),
        });
        expect(h.asksAgainAfter(1000)).toBe(false);
        expect(h.asksAgainAfter(3000)).toBe(true);
      }
      await h.run();
      expect(h.logSpy.mock.lastCall![0].details).not.toContain('retry=');
      expect(h.asksAgainAfter(60_000)).toBe(false);
      // Asking again never loosens the check itself.
      expect(h.sm.startPendingSendFromVlm).not.toHaveBeenCalled();
    });

    it('plays the move once the phone no longer contradicts it', async () => {
      const h = setup(0.61);
      await h.run();
      expect(h.sm.startPendingSendFromVlm).toHaveBeenCalledWith('f4b8', expect.any(Number));
    });

    it('does not ask again when the cloud is less sure or the piece may not have left', async () => {
      const unsure = setup(0.82);
      await unsure.run({ ...BXB8, confidence: 0.9 });
      expect(unsure.asksAgainAfter(60_000)).toBe(false);

      const maybeStillThere = setup(0.82, 0.7);
      await maybeStillThere.run();
      expect(maybeStillThere.asksAgainAfter(60_000)).toBe(false);
    });
  });

  describe('one log entry per cloud call, with what happened to the answer', () => {
    const MATCHING_BOARD = {
      mode: 'resync',
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      fenPlacement: STARTING_FEN.split(' ')[0],
      matchesExpected: true,
      discrepancies: [],
      suggestedHint: null,
      confidence: 0.96,
      issues: [],
    };
    const UNCHANGED = {
      mode: 'disambiguate',
      verdict: 'unchanged',
      detectedUci: null,
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      discrepancies: [],
      suggestedHint: null,
      confidence: 0.98,
      issues: [],
    };

    /** b1 read as empty and c3 as a white knight on a board that is actually fine. */
    const phantomNc3Probs = () => {
      const probs = fenToSyntheticProbs(STARTING_FEN, 0.02).map((r) => [...r]);
      const b1 = squareToIndex('b1');
      const c3 = squareToIndex('c3');
      probs[b1] = probs[b1].map((_, c) => (c === 0 ? 0.93 : c === 2 ? 0.07 : 0));
      probs[c3] = probs[c3].map((_, c) => (c === 2 ? 0.89 : c === 0 ? 0.11 : 0));
      return probs;
    };

    function harness(diffScores = new Array<number>(64).fill(0.01)) {
      const h = makeHarness(makeSnapshot({ currentFen: STARTING_FEN }));
      h.ctx.referenceFrameImageDataRef.current = fakeImage(50);
      h.ctx.referenceFrameFenRef.current = STARTING_FEN;
      h.ctx.lastObservationRef.current = makeObs({ diffScores, probs: phantomNc3Probs() });
      const logSpy = vi.fn();
      h.ctx.recordVisionInvocation = logSpy;
      return { ...h, logSpy };
    }

    it('confirmed board: logs used_position and remembers the doubts seen when the check started', async () => {
      const { ctx, frame, logSpy } = harness();
      mockVisionFetch(MATCHING_BOARD);
      await runAiVisionTaskImpl(ctx, 'resync', 'periodic', {
          overrideFrame: frame,
          obs: ctx.lastObservationRef.current,
          fromAutoEscalation: true,
        });

      expect(logSpy).toHaveBeenCalledTimes(1);
      expect(logSpy.mock.calls[0][0]).toMatchObject({
        source: 'cloud_vlm',
        mode: 'resync',
        outcome: 'ok',
        disposition: 'used_position',
        requestPhase: 'YOUR_TURN',
        phase: 'YOUR_TURN',
      });
      expect([...ctx.knownDoubtBaselineRef.current!.doubts].sort()).toEqual(['b1:wN:Empty', 'c3:Empty:wN']);
    });

    it('does not learn doubts from an unsure answer, a wrong board or a frame with pixel changes', async () => {
      const moved = new Array<number>(64).fill(0.01);
      moved[squareToIndex('b1')] = 0.5;
      moved[squareToIndex('c3')] = 0.5;
      const cases: Array<[number[] | undefined, Record<string, unknown>]> = [
        [undefined, { ...MATCHING_BOARD, confidence: 0.8 }],
        [undefined, { ...MATCHING_BOARD, fenPlacement: FEN_AFTER_E4_E5.split(' ')[0], matchesExpected: false }],
        [moved, MATCHING_BOARD],
      ];
      for (const [diffs, answer] of cases) {
        const { ctx, frame, logSpy } = harness(diffs);
        mockVisionFetch(answer);
        await runAiVisionTaskImpl(ctx, 'resync', 'periodic', {
          overrideFrame: frame,
          obs: ctx.lastObservationRef.current,
          fromAutoEscalation: true,
        });
        expect(ctx.knownDoubtBaselineRef.current).toBeNull();
        expect(logSpy).toHaveBeenCalledTimes(1);
      }
    });

    it('checking an older frame never teaches it doubts from the live one', async () => {
      // Follow-up checks re-send a frame from before the previous cloud call.
      const staleObs = makeObs({
        timestamp: Date.now() - 6000,
        diffScores: new Array(64).fill(0.01),
        probs: fenToSyntheticProbs(STARTING_FEN, 0.02),
      });
      for (const obs of [undefined, staleObs]) {
        const { ctx, frame, logSpy } = harness();
        mockVisionFetch(MATCHING_BOARD);
        await runAiVisionTaskImpl(ctx, 'resync', 'periodic', {
          overrideFrame: frame,
          fromAutoEscalation: true,
          obs,
        });
        expect(logSpy.mock.calls[0][0]).toMatchObject({ disposition: 'used_position' });
        expect(ctx.knownDoubtBaselineRef.current).toBeNull();
      }
    });

    it('answer that arrives after the game moved on: discarded_stale, for both kinds of check', async () => {
      for (const kind of ['resync', 'disambiguate'] as const) {
        const { ctx, sm, frame, logSpy } = harness();
        const { fetchMock } = mockVisionFetch(kind === 'resync' ? MATCHING_BOARD : UNCHANGED);
        const respond = fetchMock.getMockImplementation()!;
        fetchMock.mockImplementation(async (url, init) => {
          sm.getSnapshot.mockReturnValue(
            makeSnapshot({ currentFen: FEN_AFTER_E4, phase: 'WAITING_FOR_OPPONENT' as never })
          );
          return respond(url, init);
        });
        if (kind === 'resync') {
          await runAiVisionTaskImpl(ctx, 'resync', 'periodic', {
          overrideFrame: frame,
          obs: ctx.lastObservationRef.current,
          fromAutoEscalation: true,
        });
        } else {
          await runAiDisambiguateImpl(ctx, frame, ctx.lastObservationRef.current!, { trigger: 'periodic' });
        }
        expect(logSpy).toHaveBeenCalledTimes(1);
        expect(logSpy.mock.calls[0][0]).toMatchObject({
          mode: kind,
          disposition: 'discarded_stale',
          requestPhase: 'YOUR_TURN',
          phase: 'WAITING_FOR_OPPONENT',
        });
        expect(ctx.knownDoubtBaselineRef.current).toBeNull();
      }
    });

    it('failed request: one error entry for every kind of check', async () => {
      vi.spyOn(console, 'warn').mockImplementation(() => {});
      for (const kind of ['resync', 'disambiguate', 'setup'] as const) {
        const { ctx, frame, logSpy } = harness();
        vi.stubGlobal('fetch', vi.fn(async () => { throw new Error('network down'); }));
        if (kind === 'resync') {
          await runAiVisionTaskImpl(ctx, 'resync', 'periodic', {
          overrideFrame: frame,
          obs: ctx.lastObservationRef.current,
          fromAutoEscalation: true,
        });
        } else if (kind === 'disambiguate') {
          await runAiDisambiguateImpl(ctx, frame, ctx.lastObservationRef.current!, { trigger: 'periodic' });
        } else {
          ctx.lastObservationRef.current = makeObs({ probs: null });
          await runStartSetupCheckImpl(ctx, frame, false);
        }
        const cloud = logSpy.mock.calls.map(([e]) => e).filter((e) => e.source === 'cloud_vlm');
        expect(cloud).toHaveLength(1);
        expect(cloud[0]).toMatchObject({ outcome: 'error', disposition: 'failed' });
        expect(cloud[0].details).toContain('network down');
        expect(ctx.aiVisionBusyRef.current).toBe(false);
      }
    });

    it('start setup check confirmed by the cloud remembers the doubts and logs the piece-model reads', async () => {
      const { ctx, frame, logSpy } = harness();
      mockVisionFetch(MATCHING_BOARD);
      await runStartSetupCheckImpl(ctx, frame, false);

      const cloud = logSpy.mock.calls.map(([e]) => e).filter((e) => e.source === 'cloud_vlm');
      expect(cloud).toHaveLength(1);
      expect(cloud[0]).toMatchObject({ disposition: 'used_position', outcome: 'ok' });
      expect(cloud[0].localSignals.topNeuralSaw).toBe('b1:Empty:0.93,c3:wN:0.89');
      expect(ctx.knownDoubtBaselineRef.current?.doubts.has('b1:wN:Empty')).toBe(true);
    });
  });

  it('a corner check keeps its picture full size for the full-board check that follows', async () => {
    const { ctx, frame } = makeHarness();
    const logSpy = vi.fn();
    ctx.recordVisionInvocation = logSpy;
    const video = { videoWidth: 720, videoHeight: 1280 } as HTMLVideoElement;
    rememberFullFrame(ctx, frame, video);
    const { calls, fetchMock } = mockVisionFetch({
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      corners: VALID_CORNERS,
      fenPlacement: FEN_AFTER_E4.split(' ')[0],
      matchesExpected: true,
      discrepancies: [],
      suggestedHint: null,
      confidence: 0.95,
      issues: [],
    });
    const answer = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementationOnce(async (url, init) => {
      // The camera keeps running while the corner answer is on its way.
      for (let i = 0; i < 100; i++) rememberFullFrame(ctx, fakeImage(), video);
      return answer(url, init);
    });
    await runAiVisionTaskImpl(ctx, 'calibrate_and_sync', 'manual');
    expect(calls.map((c) => c.body.mode)).toEqual(['calibrate', 'resync']);
    expect(logSpy.mock.lastCall![0].details).toContain('photo=full');
  });

  // Rebuilt from the logged readings of the 2026-12-24 07:53 UTC game (the logs keep only the four
  // strongest doubts per check, so the other squares are assumed to read correctly).
  describe('reply guard: a move the phone has just seen is not saved away', () => {
    const BEFORE_QD6 = '1q3rk1/3bbpp1/p4n1p/2p5/2BP4/P1N1PQ2/1P3PPP/1R3RK1 b - - 1 16';
    const QD6 = resolveUciMove(BEFORE_QD6, 'b8d6')!;
    const NE4 = resolveUciMove(QD6.fenAfter, 'c3e4')!;

    /** The board after `fen`, with some squares misread as `[piece class index, probability]`. */
    const read = (fen: string, misreads: Record<string, [number, number]> = {}) => {
      const probs = fenToSyntheticProbs(fen, 0.02).map((r) => [...r]);
      for (const [sq, [cls, p]] of Object.entries(misreads)) {
        const i = squareToIndex(sq as never);
        const was = probs[i].indexOf(Math.max(...probs[i]));
        probs[i] = probs[i].map((_, c) => (c === cls ? p : c === was ? 1 - p : 0));
      }
      return probs;
    };
    const CHRONIC = { d7: [0, 0.86], d4: [0, 0.78] } as Record<string, [number, number]>;
    const flat = () => new Array<number>(64).fill(0.05);
    const see = (ctx: ControllerCtx, probs: number[][], frames = 3) => {
      for (let i = 0; i < frames; i++) recordSightings(ctx, makeObs({ probs }));
    };
    const matches = (fen: string, confidence: number) => ({
      mode: 'resync',
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      fenPlacement: fen.split(' ')[0],
      matchesExpected: true,
      discrepancies: [],
      suggestedHint: null,
      confidence,
      issues: [],
    });
    const awaitingQd6 = () =>
      makeSnapshot({
        phase: 'AWAITING_OPPONENT_EXECUTION',
        currentFen: BEFORE_QD6,
        pendingOpponent: { move: QD6 } as never,
      });

    it('Ne4 played while Qd6 was being checked: keeps the earlier picture as BEFORE', async () => {
      const { ctx, sm, frame: newer } = makeHarness(awaitingQd6());
      const earlier = fakeImage(90);
      ctx.referenceFrameImageDataRef.current = fakeImage(50);
      ctx.referenceFrameFenRef.current = BEFORE_QD6;
      ctx.ports.isLiveBoardStillMatchingAnalyzedFrame = vi.fn(() => false);
      const logSpy = vi.fn();
      ctx.recordVisionInvocation = logSpy;
      ctx.runAiVisionTaskRef.current = (mode, trigger, opts) =>
        runAiVisionTaskImpl(ctx, mode, trigger, opts);

      const diffScores = flat();
      for (const [sq, v] of [['b8', 1], ['c8', 0.99], ['d8', 0.96], ['c6', 0.95], ['d6', 0.9]] as const) {
        diffScores[squareToIndex(sq)] = v;
      }
      const { fetchMock } = mockVisionFetch(matches(QD6.fenAfter, 0.9));
      fetchMock.mockImplementationOnce(async () => {
        // Ne4 happens while the first answer is on its way.
        ctx.lastObservationRef.current = makeObs({
          diffScores,
          probs: read(NE4.fenAfter, CHRONIC),
        });
        return new Response(
          JSON.stringify({
            ok: true,
            latencyMs: 7000,
            model: DEFAULT_VLM_MODEL,
            mode: 'disambiguate',
            boardVisible: true,
            handPresent: false,
            verdict: 'matched_opponent_move',
            detectedUci: 'b8d6',
            confidence: 0.97,
            issues: [],
            discrepancies: [],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      });

      await runAiDisambiguateImpl(
        ctx,
        earlier,
        makeObs({ diffScores, probs: read(QD6.fenAfter, { d7: [0, 0.76] }) })
      );
      await vi.waitFor(() => expect(logSpy).toHaveBeenCalledTimes(2));

      expect(fetchMock).toHaveBeenCalledTimes(2);
      expect(sm.confirmOpponentMoveManually).toHaveBeenCalledTimes(1);
      expect(ctx.ports.executeSyncActions).toHaveBeenCalledTimes(1);
      const saved = vi.mocked(ctx.ports.executeSyncActions).mock.calls[0][1];
      expect(saved).toBe(earlier);
      expect(saved).not.toBe(newer);
      expect(logSpy.mock.calls[1][0].details).toContain('guard=kept_earlier_before move=c3e4');
      // The guard never plays the move itself.
      expect(sm.startPendingSendFromVlm).not.toHaveBeenCalled();
      expect(sm.confirmOpponentAndStartPendingSend).not.toHaveBeenCalled();
    });

    it('uses the newer picture when there is no reply, or the earlier one cannot vouch for it', async () => {
      const VIEW = { orientation: 'white' as const, engineId: 'hybrid-neural' as const };
      const same = { corners: VALID_CORNERS, ...VIEW };
      const moved = { corners: VALID_CORNERS.map(([x, y]) => [x + 0.03, y]) as BoardCorners, ...VIEW };
      const cases: Array<[string, number[][], { view: typeof same; probs: number[][] } | null]> = [
        ['no reply yet', read(QD6.fenAfter, CHRONIC), { view: same, probs: read(QD6.fenAfter) }],
        ['earlier picture has the reply too', read(NE4.fenAfter), { view: same, probs: read(NE4.fenAfter) }],
        ['camera view changed since', read(NE4.fenAfter), { view: moved, probs: read(QD6.fenAfter) }],
        ['no reading of the earlier picture', read(NE4.fenAfter), null],
      ];
      for (const [name, live, reading] of cases) {
        const { ctx, frame } = makeHarness(awaitingQd6());
        ctx.lastObservationRef.current = makeObs({ diffScores: flat(), probs: live });
        mockVisionFetch(matches(QD6.fenAfter, 0.9));
        await runAiVisionTaskImpl(ctx, 'resync', 'periodic', {
          overrideFrame: frame,
          fromAutoEscalation: true,
          cleanAnchor: { frame: fakeImage(90), reading },
        });
        expect(vi.mocked(ctx.ports.executeSyncActions).mock.calls[0][1], name).toBe(frame);
      }
    });

    async function resyncSaysMatches(ctx: ControllerCtx, frame: ImageData, fen: string, probs: number[][]) {
      ctx.lastObservationRef.current = makeObs({ diffScores: flat(), probs });
      mockVisionFetch(matches(fen, 0.95));
      await runAiVisionTaskImpl(ctx, 'resync', 'periodic', {
        overrideFrame: frame,
        obs: ctx.lastObservationRef.current,
        fromAutoEscalation: true,
      });
    }

    it('flat picture, phone sees Ne4: asks again twice, then stops without learning it as a misread', async () => {
      const { ctx, sm, frame } = makeHarness(makeSnapshot({ currentFen: QD6.fenAfter }));
      const logSpy = vi.fn();
      ctx.recordVisionInvocation = logSpy;
      see(ctx, read(QD6.fenAfter, CHRONIC));

      for (let n = 1; n <= MAX_SUSPECTED_MOVE_RECHECKS; n++) {
        await resyncSaysMatches(ctx, frame, QD6.fenAfter, read(NE4.fenAfter, CHRONIC));
        expect(logSpy).toHaveBeenLastCalledWith(
          expect.objectContaining({
            disposition: 'followup',
            details: expect.stringContaining(`guard=recheck_${n}/2 move=c3e4`),
          })
        );
        expect(ctx.resyncVerifiedCurrentPosKeyRef.current).toBeNull();
        // Otherwise the unchanged picture would be held back as already checked.
        expect(ctx.lastEscalatedFingerprintRef.current).toBeNull();
      }
      await resyncSaysMatches(ctx, frame, QD6.fenAfter, read(NE4.fenAfter, CHRONIC));
      expect(logSpy.mock.lastCall![0]).toMatchObject({ disposition: 'used_position' });
      expect(logSpy.mock.lastCall![0].details).toContain('guard=give_up');
      expect(ctx.resyncVerifiedCurrentPosKeyRef.current).toContain(QD6.fenAfter);
      expect(ctx.knownDoubtBaselineRef.current).toBeNull();
      expect(sm.startPendingSendFromVlm).not.toHaveBeenCalled();
    });

    it('a doubt that outlives the position is learned as a misread after all', async () => {
      const snap = makeSnapshot({ currentFen: QD6.fenAfter });
      const { ctx, sm, frame } = makeHarness(snap);
      see(ctx, read(QD6.fenAfter));
      await resyncSaysMatches(ctx, frame, QD6.fenAfter, read(NE4.fenAfter));
      expect(ctx.knownDoubtBaselineRef.current).toBeNull();

      const h3 = resolveUciMove(QD6.fenAfter, 'h2h3')!;
      const later = resolveUciMove(h3.fenAfter, 'f8e8')!.fenAfter;
      sm.getSnapshot.mockReturnValue(makeSnapshot({ currentFen: later }));
      await resyncSaysMatches(ctx, frame, later, read(resolveUciMove(later, 'c3e4')!.fenAfter));
      expect([...ctx.knownDoubtBaselineRef.current!.doubts].sort()).toEqual([
        'c3:wN:Empty',
        'e4:Empty:wN',
      ]);
    });

    it('a suspected move that was then played is not called a misread when it is played again', async () => {
      const play = (fen: string, ...ucis: string[]) =>
        ucis.reduce((f, uci) => resolveUciMove(f, uci)!.fenAfter, fen);
      const again = play(QD6.fenAfter, 'c3e4', 'f8e8', 'e4c3', 'e8f8');
      for (const [submitted, expected] of [
        [NE4, 'guard=recheck_1/2 move=c3e4'],
        [resolveUciMove(QD6.fenAfter, 'h2h3')!, 'guard=misread move=c3e4'],
      ] as const) {
        const { ctx, sm, frame } = makeHarness(makeSnapshot({ currentFen: QD6.fenAfter }));
        ctx.ports.getActivePlatform = vi.fn(() => ({ submitMove: vi.fn(async () => {}) })) as never;
        const logSpy = vi.fn();
        ctx.recordVisionInvocation = logSpy;
        see(ctx, read(QD6.fenAfter));
        await resyncSaysMatches(ctx, frame, QD6.fenAfter, read(NE4.fenAfter));
        applySyncActions(ctx, [{ type: 'SUBMIT_MOVE', uci: submitted.uci, move: submitted }]);

        sm.getSnapshot.mockReturnValue(makeSnapshot({ currentFen: again }));
        await resyncSaysMatches(ctx, frame, again, read(play(again, 'c3e4')));
        expect(logSpy.mock.lastCall![0].details, submitted.uci).toContain(expected);
      }
    });

    it('a suspected move that was taken back is not called a misread when it is played later', async () => {
      const h3 = resolveUciMove(QD6.fenAfter, 'h2h3')!;
      const later = resolveUciMove(h3.fenAfter, 'f8e8')!.fenAfter;
      const played = read(resolveUciMove(later, 'c3e4')!.fenAfter);
      for (const [unmovedReadings, expected] of [
        [3, 'guard=recheck_1/2 move=c3e4'],
        // Too few in a row: a flickering misread, not a piece that went back.
        [2, 'guard=misread move=c3e4'],
      ] as const) {
        const { ctx, sm, frame } = makeHarness(makeSnapshot({ currentFen: QD6.fenAfter }));
        const logSpy = vi.fn();
        ctx.recordVisionInvocation = logSpy;
        see(ctx, read(QD6.fenAfter));
        await resyncSaysMatches(ctx, frame, QD6.fenAfter, read(NE4.fenAfter));
        see(ctx, read(QD6.fenAfter), unmovedReadings);
        see(ctx, played, 1);

        sm.getSnapshot.mockReturnValue(makeSnapshot({ currentFen: later }));
        await resyncSaysMatches(ctx, frame, later, played);
        expect(logSpy.mock.lastCall![0].details, `${unmovedReadings}`).toContain(expected);
      }
    });

    it('taking a move back does not buy extra checks in the same position', async () => {
      const { ctx, frame } = makeHarness(makeSnapshot({ currentFen: QD6.fenAfter }));
      const logSpy = vi.fn();
      ctx.recordVisionInvocation = logSpy;
      for (const expected of ['recheck_1/2', 'recheck_2/2', 'give_up']) {
        see(ctx, read(QD6.fenAfter), 5);
        await resyncSaysMatches(ctx, frame, QD6.fenAfter, read(NE4.fenAfter));
        expect(logSpy.mock.lastCall![0].details).toContain(`guard=${expected}`);
      }
    });

    it('a quick recapture is suspected after one reading of the piece that just arrived', () => {
      const before = 'rnbqkbnr/ppp1pppp/8/3p4/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 1 2';
      const taken = resolveUciMove(before, 'd5e4')!;
      const recapture = resolveUciMove(taken.fenAfter, 'c3e4')!;
      const view = { corners: VALID_CORNERS, orientation: 'white' as const, engineId: 'hybrid-neural' as const };
      const reading = { view, probs: read(recapture.fenAfter) };
      const { ctx } = makeHarness();
      see(ctx, read(before));
      expect(findSuspectedMove(ctx, [reading], taken.fenAfter)).toBeNull();
      see(ctx, read(taken.fenAfter), 1);
      expect(findSuspectedMove(ctx, [reading], taken.fenAfter)?.uci).toBe('c3e4');
    });

    it('a re-check is not blocked by an earlier check that settled the same position', async () => {
      const { ctx } = makeHarness(makeSnapshot({ currentFen: QD6.fenAfter }));
      see(ctx, read(QD6.fenAfter));
      ctx.resyncVerifiedCurrentPosKeyRef.current = `game-1|${QD6.fenAfter}|`;
      ctx.lastObservationRef.current = makeObs({ diffScores: flat(), probs: read(NE4.fenAfter) });
      mockVisionFetch(matches(QD6.fenAfter, 0.95));
      await runAiVisionTaskImpl(ctx, 'resync', 'manual');
      expect(ctx.resyncVerifiedCurrentPosKeyRef.current).toBeNull();
    });

    it('a rescan the player asked for always gets an answer; automatic checks stay quiet', async () => {
      const cases = [
        ['manual', true, 'A move from c3 to e4 may have been played — checking again.'],
        ['manual', false, 'A move from c3 to e4 may have been played — scan again to confirm.'],
        ['periodic', true, null],
      ] as const;
      for (const [trigger, autoEscalateOnUncertain, text] of cases) {
        const { ctx, audio } = makeHarness(makeSnapshot({ currentFen: QD6.fenAfter }));
        ctx.aiVisionSettingsRef.current = { ...ctx.aiVisionSettingsRef.current, autoEscalateOnUncertain };
        see(ctx, read(QD6.fenAfter));
        ctx.lastObservationRef.current = makeObs({ diffScores: flat(), probs: read(NE4.fenAfter) });
        mockVisionFetch(matches(QD6.fenAfter, 0.95));
        await runAiVisionTaskImpl(ctx, 'resync', trigger);
        if (text) {
          expect(audio.playCue).toHaveBeenCalledTimes(1);
          expect(audio.playCue).toHaveBeenCalledWith(
            expect.objectContaining({ type: 'GAME_EVENT', text })
          );
        } else {
          expect(audio.playCue).not.toHaveBeenCalled();
        }
        expect(ctx.setAiVisionLastResult).toHaveBeenLastCalledWith(
          expect.objectContaining({ hint: text })
        );
      }
    });

    it('05:17 UTC game: the all-game b1/c3 misread never triggers it, even right after recalibration', async () => {
      const phantomNc3 = read(STARTING_FEN, { b1: [0, 0.93], c3: [2, 0.89] });
      const { ctx, frame } = makeHarness(makeSnapshot({ currentFen: STARTING_FEN }));
      const logSpy = vi.fn();
      ctx.recordVisionInvocation = logSpy;
      see(ctx, phantomNc3, 50);
      await resyncSaysMatches(ctx, frame, STARTING_FEN, phantomNc3);
      expect(logSpy.mock.lastCall![0]).toMatchObject({ disposition: 'used_position' });
      expect(logSpy.mock.lastCall![0].details).not.toContain('guard=');

      // Moving the corners forgets both the known misreads and the sightings.
      ctx.cornersRef.current = VALID_CORNERS.map(([x, y]) => [x + 0.03, y]) as BoardCorners;
      see(ctx, phantomNc3, 50);
      ctx.resyncVerifiedCurrentPosKeyRef.current = null;
      await resyncSaysMatches(ctx, frame, STARTING_FEN, phantomNc3);
      expect(logSpy.mock.lastCall![0]).toMatchObject({ disposition: 'used_position' });
      expect(logSpy.mock.lastCall![0].details).not.toContain('guard=');
      expect(ctx.suspectedMoveRef.current).toBeNull();
    });

    it('one flickering frame is not proof that the piece was there', () => {
      const { ctx } = makeHarness();
      see(ctx, read(QD6.fenAfter), 2);
      const reading = { view: { corners: VALID_CORNERS, orientation: 'white' as const, engineId: 'hybrid-neural' as const }, probs: read(NE4.fenAfter) };
      expect(findSuspectedMove(ctx, [reading], QD6.fenAfter)).toBeNull();
      see(ctx, read(QD6.fenAfter), 1);
      expect(findSuspectedMove(ctx, [reading], QD6.fenAfter)?.uci).toBe('c3e4');
    });
  });
});
