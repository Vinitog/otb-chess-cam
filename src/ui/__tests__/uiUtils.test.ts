import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import {
  DEFAULT_BOARD_CORNERS,
  SYNTHETIC_TEST_PRESETS,
  alignQuadRotationForInterpolation,
  buildPgnFromHistory,
  buildZoomPresets,
  checkCameraPermissionGranted,
  computeContainedVideoRect,
  computeExposureCompensatedFrameDelta,
  computeFrameStabilityDelta,
  drawPerspectiveGridOverlay,
  easeOutBack,
  extractGrayscaleLuma,
  extractSquareHeatmap,
  findUltraWideCameraDevice,
  formatClockMs,
  getPhaseDisplay,
  interpolateCorners,
  isFreshHandPresent,
  renderSyntheticChessboardFrame,
  resolveGameStartOrientationAndCorners,
  stepAutoScanStillness,
  stopMediaStreamTracks,
  syncEngineOrientationAndCorners,
  transitionCanonicalCorners,
} from '../cameraUtils.ts';
import { isConvexQuad } from '../../cv/homography.ts';
import { ClassicalDiffEngine } from '../../cv/classicalDiffEngine.ts';
import { NeuralWasmEngine } from '../../cv/neuralWasmEngine.ts';
import { RemotePythonEngine, type WebSocketLike } from '../../cv/remotePythonEngine.ts';
import { SimulatedCameraEngine } from '../../cv/simulatedEngine.ts';
import { AudioFeedbackManager } from '../../audio/index.ts';
import { LegalMoveTracker, STARTING_FEN, resolveUciMove } from '../../core/legalMoveTracker.ts';
import type { BoardCorners, BoardObservation } from '../../types/index.ts';

describe('UI & Camera Utilities', () => {
  it('stops all existing MediaStreamTracks cleanly before lens switches (ChessCam#159 fix)', () => {
    const stopA = vi.fn();
    const stopB = vi.fn();
    const fakeStream = {
      getTracks: () => [{ stop: stopA }, { stop: stopB }],
    } as unknown as MediaStream;

    stopMediaStreamTracks(fakeStream);
    expect(stopA).toHaveBeenCalledTimes(1);
    expect(stopB).toHaveBeenCalledTimes(1);

    // Safely handles null/undefined
    expect(() => stopMediaStreamTracks(null)).not.toThrow();
    expect(() => stopMediaStreamTracks(undefined)).not.toThrow();
  });

  it('formats clocks accurately across minutes, seconds, and sub-10s tenths', () => {
    expect(formatClockMs(null)).toBe('--:--');
    expect(formatClockMs(900_000)).toBe('15:00');
    expect(formatClockMs(65_000)).toBe('1:05');
    expect(formatClockMs(9_400)).toBe('0:09.4');
    expect(formatClockMs(0)).toBe('0:00.0');
  });

  it('builds copyable PGN from MoveDetail history', () => {
    const m1 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const m2 = resolveUciMove(m1.fenAfter, 'e7e5')!;
    const m3 = resolveUciMove(m2.fenAfter, 'g1f3')!;

    const pgn = buildPgnFromHistory([m1, m2, m3], {
      whiteName: 'You',
      blackName: 'Maia-3 (1500)',
      result: '*',
    });

    expect(pgn).toContain('[Event "Overboard"]');
    expect(pgn).toContain('[White "You"]');
    expect(pgn).toContain('[Black "Maia-3 (1500)"]');
    expect(pgn).toContain('1. e4 e5 2. Nf3');
  });

  it('extracts per-square heatmaps from both probabilistic and diff observations', () => {
    const probs = Array.from({ length: 64 }, () => {
      const row = new Array<number>(13).fill(0.01);
      row[0] = 0.88;
      return row;
    });
    const probObs: BoardObservation = {
      timestamp: 1000,
      isHandPresent: false,
      motionScore: 0.01,
      probs,
      confidence: 0.88,
      latencyMs: 12,
      engineId: 'neural-wasm',
    };
    const hmProb = extractSquareHeatmap(probObs);
    expect(hmProb?.mode).toBe('confidence');
    expect(hmProb?.values).toHaveLength(64);
    expect(hmProb?.values[0]).toBeCloseTo(0.88, 2);

    const diffScores = new Array<number>(64).fill(0.05);
    diffScores[52] = 0.82;
    const diffObs: BoardObservation = {
      timestamp: 1000,
      isHandPresent: false,
      motionScore: 0.02,
      diffScores,
      confidence: 0.9,
      latencyMs: 3,
      engineId: 'classical-diff',
    };
    const hmDiff = extractSquareHeatmap(diffObs);
    expect(hmDiff?.mode).toBe('diff');
    expect(hmDiff?.values[52]).toBeCloseTo(0.82, 2);
  });

  it('provides clear phase display labels for all sync phases', () => {
    expect(getPhaseDisplay('AWAITING_OPPONENT_EXECUTION').tone).toBe('amber');
    expect(getPhaseDisplay('MISMATCH_RECOVERY').tone).toBe('rose');
    expect(getPhaseDisplay('YOUR_TURN').tone).toBe('emerald');
    expect(getPhaseDisplay('TIME_SCRAMBLE').tone).toBe('purple');
  });

  it('renders synthetic CV Lab test frames that ClassicalDiffEngine + LegalMoveTracker classify accurately', async () => {
    const e4Preset = SYNTHETIC_TEST_PRESETS.find((p) => p.id === 'e2e4')!;
    const refFrame = renderSyntheticChessboardFrame(e4Preset.referenceFen, {
      width: 256,
      height: 256,
      tilt: 0.06,
      brightnessShift: 0,
    });
    const testFrame = renderSyntheticChessboardFrame(e4Preset.testFen, {
      width: 256,
      height: 256,
      tilt: 0.06,
      brightnessShift: 15,
    });

    const engine = new ClassicalDiffEngine({ corners: refFrame.corners });
    await engine.init();
    engine.setReferenceFrame(refFrame.imageData, e4Preset.referenceFen);

    const obs = await engine.processFrame(testFrame.imageData, {
      timestamp: 2000,
      fen: e4Preset.referenceFen,
      playerColor: 'w',
      corners: testFrame.corners,
    });

    const tracker = new LegalMoveTracker(e4Preset.referenceFen);
    const evaluation = tracker.evaluateFrame(obs);
    expect(evaluation.kind).toBe('MOVE_CANDIDATE');
    expect(evaluation.bestCandidate?.move.uci).toBe('e2e4');
  });

  it('recovers SimulatedCameraEngine and AudioFeedbackManager across StrictMode dispose -> remount', async () => {
    const sim = new SimulatedCameraEngine({ initialFen: STARTING_FEN, outputMode: 'hybrid' });
    await sim.init();
    expect(sim.isReady()).toBe(true);

    // Simulated React StrictMode unmount cleanup
    sim.dispose();
    expect(sim.isReady()).toBe(false);

    // Simulated remount re-init restores full readiness
    await sim.init();
    expect(sim.isReady()).toBe(true);

    const audio1 = new AudioFeedbackManager({ settings: { muted: true, speechRate: 1.2 } });
    const savedSettings = audio1.getSettings();
    audio1.dispose();

    const audio2 = new AudioFeedbackManager({ settings: savedSettings });
    const logSpy = vi.fn();
    audio2.onLogUpdate(logSpy);
    audio2.playCue({
      type: 'GAME_EVENT',
      text: 'Remounted cleanly',
      priority: 'normal',
      timestamp: Date.now(),
    });
    expect(logSpy).toHaveBeenCalledTimes(1);
    expect(audio2.getSettings().speechRate).toBeCloseTo(1.2, 2);
    audio2.dispose();
  });

  it('keeps canonical [a8,h8,h1,a1] corners consistent across ClassicalDiff, NeuralWasm, and RemotePython without double 180° flip', () => {
    const blackCorners = transitionCanonicalCorners(DEFAULT_BOARD_CORNERS, 'white', 'black');
    expect(blackCorners[0]).toEqual(DEFAULT_BOARD_CORNERS[2]); // a8 moved to bottom-right
    expect(blackCorners[2]).toEqual(DEFAULT_BOARD_CORNERS[0]); // h1 moved to top-left

    // No-op when orientation unchanged
    expect(transitionCanonicalCorners(blackCorners, 'black', 'black')).toBe(blackCorners);

    // ClassicalDiff receives rotated canonical corners
    const classical = new ClassicalDiffEngine({ corners: DEFAULT_BOARD_CORNERS });
    syncEngineOrientationAndCorners(classical, blackCorners, 'black');
    expect(classical.getCorners()).toEqual(blackCorners);

    // NeuralWasm receives actual boardOrientation ('black') for 180° endgame symmetry lock
    const neural = new NeuralWasmEngine({ orientation: 'white' });
    syncEngineOrientationAndCorners(neural, blackCorners, 'black');
    expect(neural.getOrientation()).toBe('black');

    // RemotePython receives orientation='white' alongside canonical corners so server doesn't double-rotate 180°
    const remote = new RemotePythonEngine({ wsUrl: 'ws://localhost:8000/ws/cv' });
    const setOrientationSpy = vi.spyOn(remote, 'setOrientation');
    const setCornersSpy = vi.spyOn(remote, 'setCorners');
    syncEngineOrientationAndCorners(remote, blackCorners, 'black');
    expect(setOrientationSpy).toHaveBeenCalledWith('white');
    expect(setCornersSpy).toHaveBeenCalledTimes(1);
    expect(setCornersSpy).toHaveBeenCalledWith(blackCorners);
  });

  it('preserves already-calibrated physical corners on gameStart even when playerColor differs from camera orientation', () => {
    // Real portrait side-mounted camera calibration where Black (ranks 7-8) sits near the bottom
    // and White (ranks 1-2) sits near the top of the raw frame.
    const calibratedSidePortraitCorners: BoardCorners = [
      [0.604, 0.706], // a8 (bottom-right)
      [0.159, 0.847], // h8 (bottom-left)
      [0.185, 0.232], // h1 (top-left)
      [0.628, 0.355], // a1 (top-right)
    ];

    // Starting a game as White MUST NOT rotate calibrated [a8,h8,h1,a1] corners 180° (which turned d2-d4 into e7-e5)
    const asWhite = resolveGameStartOrientationAndCorners({
      currentCorners: calibratedSidePortraitCorners,
      currentOrientation: 'black',
      playerColor: 'w',
      isBoardCalibrated: true,
    });
    expect(asWhite.corners).toEqual(calibratedSidePortraitCorners);
    expect(asWhite.orientation).toBe('black');

    // Starting a game as Black also preserves calibrated corners verbatim
    const asBlack = resolveGameStartOrientationAndCorners({
      currentCorners: calibratedSidePortraitCorners,
      currentOrientation: 'black',
      playerColor: 'b',
      isBoardCalibrated: true,
    });
    expect(asBlack.corners).toEqual(calibratedSidePortraitCorners);
    expect(asBlack.orientation).toBe('black');

    // Uncalibrated default corners still follow the player's color as a fallback
    const uncalibratedBlack = resolveGameStartOrientationAndCorners({
      currentCorners: DEFAULT_BOARD_CORNERS,
      currentOrientation: 'white',
      playerColor: 'b',
      isBoardCalibrated: false,
    });
    expect(uncalibratedBlack.orientation).toBe('black');
    expect(uncalibratedBlack.corners[0]).toEqual(DEFAULT_BOARD_CORNERS[2]);
  });

  it('serializes RemotePythonEngine processFrame strictly behind async setReferenceFrame', async () => {
    const sentMessages: Array<{ kind: 'text' | 'binary'; payload: string | number }> = [];
    let activeSocket: WebSocketLike | null = null;

    const fakeWsFactory = (): WebSocketLike => {
      const ws: WebSocketLike = {
        readyState: 0,
        binaryType: 'arraybuffer',
        onopen: null,
        onclose: null,
        onerror: null,
        onmessage: null,
        send(data) {
          if (typeof data === 'string') {
            const parsed = JSON.parse(data) as { type?: string };
            sentMessages.push({ kind: 'text', payload: parsed.type ?? 'unknown' });
          } else {
            sentMessages.push({ kind: 'binary', payload: (data as Uint8Array).byteLength });
            // Simulate immediate server observation response
            ws.onmessage?.({
              data: JSON.stringify({
                type: 'observation',
                engineId: 'classical_opencv',
                timestamp: 5000,
                latencyMs: 5,
                motionScore: 0.01,
                isHandPresent: false,
                diffScores: new Array(64).fill(0),
                confidence: 0.92,
              }),
            });
          }
        },
        close() {
          (ws as { readyState: number }).readyState = 3;
        },
      };
      activeSocket = ws;
      queueMicrotask(() => {
        (ws as { readyState: number }).readyState = 1;
        ws.onopen?.({});
      });
      return ws;
    };

    let encodeCount = 0;
    const remote = new RemotePythonEngine({
      wsUrl: 'ws://localhost:8000/ws/cv',
      webSocketFactory: fakeWsFactory,
      frameEncoder: async () => {
        encodeCount++;
        // Make first encode (setReferenceFrame) noticeably slower than second (processFrame)
        await new Promise((r) => setTimeout(r, encodeCount === 1 ? 35 : 2));
        return new Uint8Array([0xff, 0xd8, 0xff, encodeCount]);
      },
    });

    await remote.init();
    expect(activeSocket).not.toBeNull();

    const frame = renderSyntheticChessboardFrame(STARTING_FEN, { width: 64, height: 64 }).imageData;
    remote.setReferenceFrame(frame, STARTING_FEN);
    await remote.processFrame(frame, {
      timestamp: 5000,
      fen: STARTING_FEN,
      playerColor: 'w',
      corners: DEFAULT_BOARD_CORNERS,
    });

    const refIdx = sentMessages.findIndex((m) => m.kind === 'text' && m.payload === 'set_reference');
    const frameIdx = sentMessages.findIndex((m) => m.kind === 'binary');
    expect(refIdx).toBeGreaterThanOrEqual(0);
    expect(frameIdx).toBeGreaterThan(refIdx);

    remote.dispose();
  });

  it('preserves ML model caches in public/sw.js during activate cleanup', () => {
    const swSource = readFileSync(resolve(process.cwd(), 'public/sw.js'), 'utf8');
    expect(swSource).toContain('otb-chess-cam-models-v1');
    expect(swSource).toContain('maia3-onnx-models-v1');
    expect(swSource).toContain('/^otb-chess-cam-v\\d+$/');
  });

  it('computes exact contained video rectangles for portrait and landscape streams', () => {
    // Portrait 9:16 phone camera (720x1280) inside 400x300 stage -> pillarboxed left/right
    const portrait = computeContainedVideoRect(400, 300, 720, 1280);
    expect(portrait.height).toBeCloseTo(300, 2);
    expect(portrait.width).toBeCloseTo(168.75, 2);
    expect(portrait.offsetY).toBe(0);
    expect(portrait.offsetX).toBeCloseTo((400 - 168.75) / 2, 2);

    // Landscape 16:9 camera (1280x720) inside 400x300 stage -> letterboxed top/bottom
    const landscape = computeContainedVideoRect(400, 300, 1280, 720);
    expect(landscape.width).toBeCloseTo(400, 2);
    expect(landscape.height).toBeCloseTo(225, 2);
    expect(landscape.offsetX).toBe(0);
    expect(landscape.offsetY).toBeCloseTo(37.5, 2);
  });

  it('builds zoom presets including 0.7x ultra-wide and detects dedicated ultra-wide lenses', () => {
    expect(
      buildZoomPresets({ supported: true, min: 0.6, max: 5, step: 0.1, value: 1 })
    ).toEqual([0.6, 0.7, 1, 1.5, 2]);
    expect(
      buildZoomPresets({ supported: true, min: 0.7, max: 4, step: 0.1, value: 1 })
    ).toEqual([0.7, 1, 1.5, 2]);
    expect(
      buildZoomPresets({ supported: false, min: 1, max: 1, step: 0.1, value: 1 })
    ).toEqual([]);

    const found = findUltraWideCameraDevice([
      { deviceId: 'cam1', label: 'Back Camera' },
      { deviceId: 'cam2', label: 'Back Ultra Wide Camera' },
    ]);
    expect(found?.deviceId).toBe('cam2');
  });

  it('unwinds nested UI layers via BackNavigationController without stale history entries or button-close races', async () => {
    const { BackNavigationController } = await import('../backNavigation.ts');

    // Minimal synchronous-popstate History + Window simulator
    const entries: unknown[] = [null];
    let index = 0;
    const listeners = new Set<(ev: { state: unknown }) => void>();
    const emitPop = () => {
      const state = entries[index];
      for (const fn of listeners) fn({ state });
    };

    const fakeHistory = {
      get state() {
        return entries[index];
      },
      pushState(data: unknown) {
        entries.splice(index + 1);
        entries.push(data);
        index = entries.length - 1;
      },
      replaceState(data: unknown) {
        entries[index] = data;
      },
      go(delta = 0) {
        index = Math.max(0, Math.min(entries.length - 1, index + delta));
        emitPop();
      },
    };

    const fakeWin = {
      addEventListener(_type: 'popstate', listener: (ev: { state: unknown }) => void) {
        listeners.add(listener);
      },
      removeEventListener(_type: 'popstate', listener: (ev: { state: unknown }) => void) {
        listeners.delete(listener);
      },
    };

    const nav = new BackNavigationController(fakeHistory, fakeWin);
    nav.attach();
    expect(nav.getDepth()).toBe(0);

    const closed: string[] = [];

    // 1. Pre-game Camera Alignment -> Adjust Corners -> Back unwinds Corners, then Camera back to Home
    nav.syncLayers([
      { id: 'camera-align', onBack: () => closed.push('camera-align') },
      { id: 'manual-corners', onBack: () => closed.push('manual-corners') },
    ]);
    expect(nav.getDepth()).toBe(2);
    expect(index).toBe(2);

    // Simulate browser Back press #1
    index -= 1;
    emitPop();
    expect(closed).toEqual(['manual-corners']);
    expect(nav.getDepth()).toBe(1);

    // Simulate browser Back press #2
    index -= 1;
    emitPop();
    expect(closed).toEqual(['manual-corners', 'camera-align']);
    expect(nav.getDepth()).toBe(0);
    expect(index).toBe(0);

    // 2. Atomic swap (Settings -> Open CV Lab) keeps depth 1 with zero spurious onBack
    closed.length = 0;
    nav.syncLayers([{ id: 'settings', onBack: () => closed.push('settings') }]);
    expect(index).toBe(1);
    nav.syncLayers([{ id: 'cv-lab', onBack: () => closed.push('cv-lab') }]);
    expect(index).toBe(1);
    expect(closed).toEqual([]);

    // 3. Closing via in-app X button pops browser history without firing onBack
    nav.syncLayers([]);
    expect(index).toBe(0);
    expect(nav.getDepth()).toBe(0);
    expect(closed).toEqual([]);

    nav.detach();
  });

  it('computes easeOutBack with subtle overshoot and safe boundary clamping', () => {
    expect(easeOutBack(0)).toBeCloseTo(0, 6);
    expect(easeOutBack(1)).toBeCloseTo(1, 6);
    expect(easeOutBack(-0.5)).toBeCloseTo(0, 6);
    expect(easeOutBack(2.5)).toBeCloseTo(1, 6);
    expect(easeOutBack(Number.NaN)).toBeCloseTo(0, 6);

    const mid = easeOutBack(0.65);
    expect(mid).toBeGreaterThan(1);
    expect(mid).toBeLessThan(1.12);
  });

  it('interpolates board corners smoothly with easeOutBack and clamps strictly to [0.01, 0.99]', () => {
    const from: BoardCorners = [
      [0.08, 0.08],
      [0.92, 0.08],
      [0.92, 0.92],
      [0.08, 0.92],
    ];
    const to: BoardCorners = [
      [0.2, 0.18],
      [0.8, 0.16],
      [0.84, 0.85],
      [0.16, 0.84],
    ];

    expect(interpolateCorners(from, to, 0)).toEqual(from);
    expect(interpolateCorners(from, to, 1)).toEqual(to);

    // Subtle overshoot past `to` along the movement vector at t=0.65
    const overshootFrame = interpolateCorners(from, to, 0.65);
    expect(overshootFrame[0][0]).toBeGreaterThan(to[0][0]);
    expect(overshootFrame[1][0]).toBeLessThan(to[1][0]);

    // Extreme target near edge stays safely clamped within [0.01, 0.99] even during overshoot
    const edgeFrom: BoardCorners = [
      [0.5, 0.5],
      [0.5, 0.5],
      [0.5, 0.5],
      [0.5, 0.5],
    ];
    const edgeTo: BoardCorners = [
      [0.01, 0.01],
      [0.99, 0.01],
      [0.99, 0.99],
      [0.01, 0.99],
    ];
    const clampedFrame = interpolateCorners(edgeFrom, edgeTo, 0.65);
    for (const [x, y] of clampedFrame) {
      expect(x).toBeGreaterThanOrEqual(0.01);
      expect(x).toBeLessThanOrEqual(0.99);
      expect(y).toBeGreaterThanOrEqual(0.01);
      expect(y).toBeLessThanOrEqual(0.99);
    }

    // Custom linear easing is supported
    const linearMid = interpolateCorners(from, to, 0.5, (p) => p);
    expect(linearMid[0][0]).toBeCloseTo(0.14, 6);
    expect(linearMid[0][1]).toBeCloseTo(0.13, 6);
  });

  it('computes grayscale luma and normalized frame stability deltas accurately', () => {
    // 3 pixels: black, mid-gray, white
    const rgba = new Uint8ClampedArray([
      0, 0, 0, 255,
      128, 128, 128, 255,
      255, 255, 255, 255,
    ]);
    const gray = extractGrayscaleLuma(rgba);
    expect(gray).toHaveLength(3);
    expect(gray[0]).toBe(0);
    expect(gray[1]).toBeGreaterThanOrEqual(126);
    expect(gray[1]).toBeLessThanOrEqual(129);
    expect(gray[2]).toBeGreaterThanOrEqual(254);

    // Identical frames -> 0 delta
    const a = new Uint8Array(32 * 24).fill(100);
    const b = new Uint8Array(32 * 24).fill(100);
    expect(computeFrameStabilityDelta(a, b)).toBe(0);

    // Mild sensor noise (+5 luma) -> ~0.0196 (below stillness threshold)
    const noisy = new Uint8Array(32 * 24).fill(105);
    expect(computeFrameStabilityDelta(a, noisy)).toBeCloseTo(5 / 255, 4);

    // Maximum possible contrast flip -> 1.0
    const zeros = new Uint8Array(16).fill(0);
    const maxes = new Uint8Array(16).fill(255);
    expect(computeFrameStabilityDelta(zeros, maxes)).toBeCloseTo(1, 6);

    // Empty or mismatched buffers safely return 1 (unstable)
    expect(computeFrameStabilityDelta(new Uint8Array(0), new Uint8Array(0))).toBe(1);
    expect(computeFrameStabilityDelta(new Uint8Array(10), new Uint8Array(12))).toBe(1);
  });

  it('safely checks camera permission granted without throwing on unsupported browsers', async () => {
    const origNav = globalThis.navigator;
    const setMockNavigator = (val: unknown) => {
      Object.defineProperty(globalThis, 'navigator', {
        value: val,
        configurable: true,
        writable: true,
      });
    };

    try {
      // Granted -> true
      setMockNavigator({
        permissions: {
          query: vi.fn().mockResolvedValue({ state: 'granted' }),
        },
      });
      await expect(checkCameraPermissionGranted()).resolves.toBe(true);

      // Prompt / Denied -> false
      setMockNavigator({
        permissions: {
          query: vi.fn().mockResolvedValue({ state: 'prompt' }),
        },
      });
      await expect(checkCameraPermissionGranted()).resolves.toBe(false);

      setMockNavigator({
        permissions: {
          query: vi.fn().mockResolvedValue({ state: 'denied' }),
        },
      });
      await expect(checkCameraPermissionGranted()).resolves.toBe(false);

      // Safari / unsupported query throwing TypeError -> false without throwing
      setMockNavigator({
        permissions: {
          query: vi.fn().mockRejectedValue(new TypeError('camera permission unsupported')),
        },
      });
      await expect(checkCameraPermissionGranted()).resolves.toBe(false);

      // Missing navigator.permissions -> false
      setMockNavigator({});
      await expect(checkCameraPermissionGranted()).resolves.toBe(false);
    } finally {
      setMockNavigator(origNav);
    }
  });

  it('draws perspective grid overlay with custom emerald accentColor and glowIntensity', () => {
    const strokeColors: string[] = [];
    const shadowBlurs: number[] = [];
    const mockCtx = {
      clearRect: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      closePath: vi.fn(),
      stroke: vi.fn(function (this: { strokeStyle: string; shadowBlur: number }) {
        strokeColors.push(this.strokeStyle);
        shadowBlurs.push(this.shadowBlur);
      }),
      fill: vi.fn(),
      arc: vi.fn(),
      roundRect: vi.fn(),
      fillText: vi.fn(),
      strokeStyle: '',
      fillStyle: '',
      lineWidth: 1,
      shadowColor: '',
      shadowBlur: 0,
      globalAlpha: 1,
      font: '',
      textAlign: 'center',
      textBaseline: 'middle',
    } as unknown as CanvasRenderingContext2D;

    const emerald = 'rgba(16, 185, 129, 0.96)';
    drawPerspectiveGridOverlay(mockCtx, 400, 300, DEFAULT_BOARD_CORNERS, {
      accentColor: emerald,
      glowIntensity: 1,
    });

    expect(strokeColors[0]).toBe(emerald);
    expect(shadowBlurs[0]).toBeCloseTo(18, 2);
    expect(mockCtx.clearRect).toHaveBeenCalledWith(0, 0, 400, 300);
  });

  it('requires fresh BoardObservation timestamps in isFreshHandPresent to avoid stale hand locks', () => {
    const now = 10_000;
    const baseObs: BoardObservation = {
      timestamp: now - 400,
      isHandPresent: true,
      motionScore: 0.2,
      confidence: 0.9,
      latencyMs: 5,
      engineId: 'classical-diff',
    };

    expect(isFreshHandPresent(baseObs, now)).toBe(true);
    expect(isFreshHandPresent({ ...baseObs, timestamp: now - 2500 }, now)).toBe(false);
    expect(isFreshHandPresent({ ...baseObs, isHandPresent: false }, now)).toBe(false);
    expect(isFreshHandPresent({ ...baseObs, timestamp: Number.NaN }, now)).toBe(false);
    expect(isFreshHandPresent(null, now)).toBe(false);
    expect(isFreshHandPresent(undefined, now)).toBe(false);
  });

  it('picks nearest cyclic viewfinder rotation for 180° Black-at-bottom and sideways boards without collinear bowties (C2)', () => {
    const viewfinder: BoardCorners = [
      [0.08, 0.08],
      [0.92, 0.08],
      [0.92, 0.92],
      [0.08, 0.92],
    ];

    // Black-at-bottom (180° rotated canonical [a8, h8, h1, a1])
    const blackTarget: BoardCorners = [
      [0.85, 0.86],
      [0.15, 0.85],
      [0.16, 0.14],
      [0.84, 0.15],
    ];
    const alignedBlack = alignQuadRotationForInterpolation(viewfinder, blackTarget);
    expect(alignedBlack[0]).toEqual([0.92, 0.92]);
    // Mid-spring quad (t=0.5) must stay strictly convex and never collapse into a bowtie
    const midBlack = interpolateCorners(alignedBlack, blackTarget, 0.5);
    expect(isConvexQuad(midBlack, 0.05)).toBe(true);

    // 90° clockwise sideways board
    const side90Target: BoardCorners = [
      [0.86, 0.14],
      [0.85, 0.86],
      [0.14, 0.85],
      [0.15, 0.15],
    ];
    const aligned90 = alignQuadRotationForInterpolation(viewfinder, side90Target);
    expect(aligned90[0]).toEqual([0.92, 0.08]);
    expect(isConvexQuad(interpolateCorners(aligned90, side90Target, 0.5), 0.05)).toBe(true);

    // 270° counter-clockwise sideways board
    const side270Target: BoardCorners = [
      [0.15, 0.85],
      [0.14, 0.15],
      [0.85, 0.14],
      [0.86, 0.86],
    ];
    const aligned270 = alignQuadRotationForInterpolation(viewfinder, side270Target);
    expect(aligned270[0]).toEqual([0.08, 0.92]);
    expect(isConvexQuad(interpolateCorners(aligned270, side270Target, 0.5), 0.05)).toBe(true);
  });

  it('guards drawPerspectiveGridOverlay against degenerate/collinear quads without throwing (C2)', () => {
    const mockCtx = {
      clearRect: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      closePath: vi.fn(),
      stroke: vi.fn(),
      fill: vi.fn(),
      arc: vi.fn(),
      roundRect: vi.fn(),
      fillText: vi.fn(),
      strokeStyle: '',
      fillStyle: '',
      lineWidth: 1,
      shadowColor: '',
      shadowBlur: 0,
      globalAlpha: 1,
      font: '',
      textAlign: 'center',
      textBaseline: 'middle',
    } as unknown as CanvasRenderingContext2D;

    const collinearQuad: BoardCorners = [
      [0.5, 0.5],
      [0.5, 0.5],
      [0.5, 0.5],
      [0.5, 0.5],
    ];
    expect(() => drawPerspectiveGridOverlay(mockCtx, 400, 300, collinearQuad)).not.toThrow();
    expect(mockCtx.clearRect).toHaveBeenCalledWith(0, 0, 400, 300);
  });

  it('hardens public/sw.js against HTML cache poisoning, preserves immutable asset cache, and returns 503 offline Response (H5/L4)', async () => {
    const swPath = resolve(process.cwd(), 'public/sw.js');
    const swCode = readFileSync(swPath, 'utf8');

    // Minimal in-memory CacheStorage + ServiceWorkerGlobalScope harness
    const store = new Map<string, Map<string, Response>>();
    const getOrCreateCache = (name: string) => {
      let bucket = store.get(name);
      if (!bucket) {
        bucket = new Map<string, Response>();
        store.set(name, bucket);
      }
      return {
        put: async (req: Request | string, res: Response) => {
          const key = typeof req === 'string' ? req : new URL(req.url).pathname;
          bucket!.set(key, res);
        },
        addAll: async (urls: string[]) => {
          for (const u of urls) {
            bucket!.set(u, new Response(`shell:${u}`, { status: 200 }));
          }
        },
        match: async (req: Request | string) => {
          const key = typeof req === 'string' ? req : new URL(req.url).pathname;
          return bucket!.get(key);
        },
      };
    };

    const cachesMock = {
      open: async (name: string) => getOrCreateCache(name),
      keys: async () => Array.from(store.keys()),
      delete: async (name: string) => store.delete(name),
      match: async (req: Request | string) => {
        const key = typeof req === 'string' ? req : new URL(req.url).pathname;
        for (const bucket of store.values()) {
          if (bucket.has(key)) return bucket.get(key);
        }
        return undefined;
      },
    };

    const listeners = new Map<string, (ev: unknown) => void>();
    const fetchMock = vi.fn();
    const selfMock = {
      location: { origin: 'https://overboard.example' },
      skipWaiting: vi.fn(async () => {}),
      clients: { claim: vi.fn(async () => {}) },
      addEventListener: (type: string, cb: (ev: unknown) => void) => {
        listeners.set(type, cb);
      },
    };

    const runSw = new Function('self', 'caches', 'fetch', 'Response', 'URL', swCode);
    runSw(selfMock, cachesMock, fetchMock, Response, URL);

    const dispatchFetch = async (url: string, mode = 'cors'): Promise<Response | undefined> => {
      let respPromise: Promise<Response> | undefined;
      const req = { url, method: 'GET', mode } as Request;
      listeners.get('fetch')?.({
        request: req,
        respondWith: (p: Promise<Response>) => {
          respPromise = p;
        },
      });
      return respPromise ? await respPromise : undefined;
    };

    // 1. Navigation to '/' updates BOTH '/' and '/index.html'
    const navHtml = new Response('<html>v10</html>', {
      status: 200,
      headers: { 'content-type': 'text/html; charset=utf-8' },
    });
    Object.defineProperty(navHtml, 'type', { value: 'basic' });
    fetchMock.mockResolvedValueOnce(navHtml);
    const navRes = await dispatchFetch('https://overboard.example/', 'navigate');
    expect(navRes?.status).toBe(200);
    // Allow microtask cache.put to settle
    await new Promise((r) => setTimeout(r, 0));
    const shellCacheName = Array.from(store.keys()).find((k) => /^otb-chess-cam-v\d+$/.test(k))!;
    expect(store.get(shellCacheName)?.has('/')).toBe(true);
    expect(store.get(shellCacheName)?.has('/index.html')).toBe(true);

    // 2. Non-navigation /assets/* request returning SPA fallback text/html MUST NOT be cached
    const htmlFallback = new Response('<html>404 fallback</html>', {
      status: 200,
      headers: { 'content-type': 'text/html' },
    });
    Object.defineProperty(htmlFallback, 'type', { value: 'basic' });
    fetchMock.mockResolvedValueOnce(htmlFallback);
    await dispatchFetch('https://overboard.example/assets/chunk-old.js');
    await new Promise((r) => setTimeout(r, 0));
    expect(store.get('otb-chess-cam-assets-v1')?.has('/assets/chunk-old.js')).toBeFalsy();

    // 3. Valid JS /assets/* chunk is cached and subsequent hit is strict cache-first (zero network fetch)
    const validChunk = new Response('console.log(1);', {
      status: 200,
      headers: { 'content-type': 'application/javascript' },
    });
    Object.defineProperty(validChunk, 'type', { value: 'basic' });
    fetchMock.mockResolvedValueOnce(validChunk);
    const firstChunk = await dispatchFetch('https://overboard.example/assets/chunk-abc.js');
    expect(firstChunk?.status).toBe(200);
    await new Promise((r) => setTimeout(r, 0));
    const callsBeforeHit = fetchMock.mock.calls.length;
    const hitChunk = await dispatchFetch('https://overboard.example/assets/chunk-abc.js');
    expect(hitChunk?.status).toBe(200);
    expect(fetchMock.mock.calls.length).toBe(callsBeforeHit);

    // 4. Offline cache miss returns a valid 503 Response (never undefined)
    fetchMock.mockRejectedValueOnce(new TypeError('Failed to fetch'));
    const offlineAsset = await dispatchFetch('https://overboard.example/assets/missing.js');
    expect(offlineAsset).toBeInstanceOf(Response);
    expect(offlineAsset?.status).toBe(503);

    // 5. Activate cleans old shell cache (v9) while preserving immutable asset cache
    store.set('otb-chess-cam-v9', new Map([['/', new Response('old')]]));
    let activatePromise: Promise<unknown> | undefined;
    listeners.get('activate')?.({
      waitUntil: (p: Promise<unknown>) => {
        activatePromise = p;
      },
    });
    await activatePromise;
    expect(store.has('otb-chess-cam-v9')).toBe(false);
    expect(store.has('otb-chess-cam-assets-v1')).toBe(true);
  });

  it('ignores uniform exposure flicker in computeExposureCompensatedFrameDelta while detecting structural camera motion', () => {
    const base = new Uint8Array(64);
    const brighter = new Uint8Array(64);
    const shifted = new Uint8Array(64);
    for (let i = 0; i < 64; i++) {
      base[i] = i % 2 === 0 ? 60 : 180;
      // Uniform +25 brightness shift (indoor auto-exposure / LED flicker)
      brighter[i] = base[i] + 25;
      // Structural scene shift (camera moved onto a different framing)
      shifted[i] = i % 2 === 0 ? 180 : 60;
    }

    expect(computeFrameStabilityDelta(base, brighter)).toBeCloseTo(25 / 255, 4);
    expect(computeExposureCompensatedFrameDelta(base, brighter)).toBeCloseTo(0, 6);
    expect(computeExposureCompensatedFrameDelta(base, shifted)).toBeCloseTo(120 / 255, 4);
  });

  it('auto-rearms paused calibration on camera reposition, tolerates 1-tick autofocus jitter, and falls back after reposition timeout', () => {
    // 1. Paused after earlier framing failures -> moving camera to new view automatically unpauses & re-arms
    const pausedState = {
      steadySinceMs: null,
      jitterTicks: 0,
      needsReposition: true,
      autoScanPaused: true,
      failedScanCount: 4,
    };
    const stillPaused = stepAutoScanStillness({
      state: pausedState,
      nowMs: 10_000,
      frameDelta: 0.005,
      refDelta: 0.01,
      cooldownUntilMs: 0,
      lastFailedAtMs: 5_000,
      handPresent: false,
    });
    expect(stillPaused.nextState.autoScanPaused).toBe(true);
    expect(stillPaused.shouldTriggerScan).toBe(false);

    const movedView = stepAutoScanStillness({
      state: pausedState,
      nowMs: 11_000,
      frameDelta: 0.08,
      refDelta: 0.12,
      cooldownUntilMs: 0,
      lastFailedAtMs: 5_000,
      handPresent: false,
    });
    expect(movedView.rearmedFromPause).toBe(true);
    expect(movedView.nextState.autoScanPaused).toBe(false);
    expect(movedView.nextState.needsReposition).toBe(false);
    expect(movedView.nextState.failedScanCount).toBe(0);

    // 2. Holding steady accumulates progress and tolerates 1 brief autofocus/AE jitter tick (0.035)
    let st = movedView.nextState;
    let res = stepAutoScanStillness({
      state: st,
      nowMs: 12_000,
      frameDelta: 0.01,
      refDelta: 0,
      cooldownUntilMs: 0,
      lastFailedAtMs: 0,
      handPresent: false,
    });
    expect(res.nextState.steadySinceMs).toBe(12_000);

    // Single jitter tick (0.035 <= 0.045) preserves steadySinceMs instead of wiping to 0%
    res = stepAutoScanStillness({
      state: res.nextState,
      nowMs: 12_500,
      frameDelta: 0.035,
      refDelta: 0,
      cooldownUntilMs: 0,
      lastFailedAtMs: 0,
      handPresent: false,
    });
    expect(res.nextState.steadySinceMs).toBe(12_000);
    expect(res.progress).toBeCloseTo(0.5, 2);

    // Next still tick reaches 1000ms hold and triggers auto-calibration
    res = stepAutoScanStillness({
      state: res.nextState,
      nowMs: 13_050,
      frameDelta: 0.008,
      refDelta: 0,
      cooldownUntilMs: 0,
      lastFailedAtMs: 0,
      handPresent: false,
    });
    expect(res.shouldTriggerScan).toBe(true);

    // 3. Subtle camera tweak while needsReposition=true eventually auto-clears after maxRepositionWaitMs
    st = {
      steadySinceMs: null,
      jitterTicks: 0,
      needsReposition: true,
      autoScanPaused: false,
      failedScanCount: 1,
    };
    const timedOut = stepAutoScanStillness({
      state: st,
      nowMs: 25_000,
      frameDelta: 0.01,
      refDelta: 0.02,
      cooldownUntilMs: 14_000,
      lastFailedAtMs: 10_000,
      handPresent: false,
      maxRepositionWaitMs: 12_000,
    });
    expect(timedOut.nextState.needsReposition).toBe(false);
    expect(timedOut.nextState.steadySinceMs).toBe(25_000);
  });
});
