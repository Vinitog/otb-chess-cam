import { describe, expect, it, vi } from 'vitest';
import { LegalMoveTracker, STARTING_FEN, squareToIndex } from '../../core/legalMoveTracker.ts';
import {
  PieceClassIndex,
  type BoardCorners,
  type PieceClassId,
  type VisionFrameContext,
} from '../../types/index.ts';
import {
  CHESSCAM_MODEL_V5_URL,
  ClassicalDiffEngine,
  HybridVisionEngine,
  NeuralWasmEngine,
  SimulatedCameraEngine,
  VISION_ENGINE_CATALOG,
  WakeOnMotionGate,
  analyzeBoardLighting,
  applyHomography,
  computeHomography,
  computePerspectiveBleedDir,
  createVisionEngine,
  enforceBoardOrientation,
  estimateBoardCorners,
  fenToSyntheticProbs,
  fitBoardFromSquareCenters,
  inferOrientationFromCorners,
  inferUprightPanelOrientation,
  invertHomography,
  isConvexQuad,
  parseFenToClasses,
  parseModelOutputs,
  resizeRgbaTo320,
  rotateNormalizedPoint,
  warpBoardGrid,
  type ImageDataLike,
  type NeuralInferenceRunner,
} from '../index.ts';
import { LiteRtWasmRunner, verifyModelBytes } from '../neuralWasmEngine.ts';

/* ============================================================================
 * Synthetic Image Helpers (pure RGBA buffers, zero DOM dependencies)
 * ========================================================================== */

function makeSolidImage(
  width: number,
  height: number,
  r: number,
  g: number,
  b: number
): ImageDataLike {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    data[p] = r;
    data[p + 1] = g;
    data[p + 2] = b;
    data[p + 3] = 255;
  }
  return { data, width, height };
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

/**
 * Render a realistic synthetic wooden chessboard with pieces from a FEN string,
 * optionally applying global brightness/contrast shifts or a hand occlusion rectangle.
 */
function renderSyntheticBoardImage(options: {
  fen: string;
  width?: number;
  height?: number;
  boardMargin?: number;
  brightnessShift?: number;
  contrastScale?: number;
  handRect?: { x0: number; y0: number; x1: number; y1: number };
}): ImageDataLike {
  const width = options.width ?? 320;
  const height = options.height ?? 320;
  const margin = options.boardMargin ?? 0.1;
  const brightness = options.brightnessShift ?? 0;
  const contrast = options.contrastScale ?? 1;
  const classes = parseFenToClasses(options.fen);

  const data = new Uint8ClampedArray(width * height * 4);
  const bx0 = margin * width;
  const by0 = margin * height;
  const bw = (1 - 2 * margin) * width;
  const bh = (1 - 2 * margin) * height;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 28;
      let g = 34;
      let b = 42;

      if (x >= bx0 && x < bx0 + bw && y >= by0 && y < by0 + bh) {
        const fx = ((x - bx0) / bw) * 8;
        const fy = ((y - by0) / bh) * 8;
        const col = Math.min(7, Math.floor(fx));
        const row = Math.min(7, Math.floor(fy));
        const isLight = (row + col) % 2 === 0;

        // Warm tan light square vs rich walnut dark square
        r = isLight ? 218 : 112;
        g = isLight ? 194 : 76;
        b = isLight ? 152 : 52;

        // Draw piece glyph inside square
        const cls: PieceClassId = classes[row * 8 + col];
        if (cls !== PieceClassIndex.Empty) {
          const lx = fx - col - 0.5;
          const ly = fy - row - 0.5;
          const dist = Math.hypot(lx, ly);
          const isWhite = cls >= PieceClassIndex.wP && cls <= PieceClassIndex.wK;
          const pieceRadius = cls === PieceClassIndex.wP || cls === PieceClassIndex.bP ? 0.27 : 0.34;
          if (dist <= pieceRadius) {
            // Subtle concentric ring texture for strong Sobel signature
            const ring = Math.abs(dist - pieceRadius * 0.6) < 0.05 ? -24 : 0;
            if (isWhite) {
              r = 245 + ring;
              g = 240 + ring;
              b = 228 + ring;
            } else {
              r = 26 - ring * 0.5;
              g = 24 - ring * 0.5;
              b = 28 - ring * 0.5;
            }
          }
        }
      }

      if (options.handRect) {
        const nx = x / width;
        const ny = y / height;
        if (
          nx >= options.handRect.x0 &&
          nx <= options.handRect.x1 &&
          ny >= options.handRect.y0 &&
          ny <= options.handRect.y1
        ) {
          // Skin-tone hand/forearm block
          r = 212;
          g = 158;
          b = 128;
        }
      }

      // Apply global contrast & brightness illumination shift
      const p = (y * width + x) * 4;
      data[p] = clampByte((r - 128) * contrast + 128 + brightness);
      data[p + 1] = clampByte((g - 128) * contrast + 128 + brightness);
      data[p + 2] = clampByte((b - 128) * contrast + 128 + brightness);
      data[p + 3] = 255;
    }
  }

  return { data, width, height };
}

function makeCtx(overrides?: Partial<VisionFrameContext>): VisionFrameContext {
  return {
    timestamp: 1000,
    fen: STARTING_FEN,
    playerColor: 'w',
    ...overrides,
  };
}

/* ============================================================================
 * 1. Wake-on-Motion Stillness Gate Tests
 * ========================================================================== */

describe('WakeOnMotionGate', () => {
  it('runs initial inference, skips static frames, wakes on heartbeat, and reports skip stats', () => {
    const gate = new WakeOnMotionGate({ settleMs: 400, heartbeatMs: 2000 });
    const board = renderSyntheticBoardImage({ fen: STARTING_FEN });

    const r0 = gate.evaluate(board, 1000);
    expect(r0.shouldRunInference).toBe(true);
    expect(r0.reason).toBe('initial');
    expect(r0.isHandPresent).toBe(false);

    // 9 static frames at 200ms intervals (1200..2800ms) -> skipped until 3000ms heartbeat
    let skipped = 0;
    for (let t = 1200; t <= 2800; t += 200) {
      const r = gate.evaluate(board, t);
      expect(r.isMoving).toBe(false);
      expect(r.isHandPresent).toBe(false);
      expect(r.shouldRunInference).toBe(false);
      expect(r.reason).toBe('skipped_static');
      skipped++;
    }
    expect(skipped).toBe(9);

    // Heartbeat fires at t = 3000ms (2000ms after t=1000 initial inference)
    const hb = gate.evaluate(board, 3000);
    expect(hb.shouldRunInference).toBe(true);
    expect(hb.reason).toBe('heartbeat');
    expect(hb.stats.totalFrames).toBe(11);
    expect(hb.stats.inferredFrames).toBe(2);
    expect(hb.stats.skippedFrames).toBe(9);
    expect(hb.stats.skipPercent).toBeGreaterThan(80);
  });

  it('detects hand-in-frame motion and wakes neural inference only after stillness settles', () => {
    const gate = new WakeOnMotionGate({ settleMs: 400, heartbeatMs: 5000 });
    const clean = renderSyntheticBoardImage({ fen: STARTING_FEN });
    const withHand = renderSyntheticBoardImage({
      fen: STARTING_FEN,
      handRect: { x0: 0.25, y0: 0.25, x1: 0.95, y1: 0.85 },
    });

    gate.evaluate(clean, 1000);

    // Hand enters frame -> flagged immediately, inference skipped
    const handRes = gate.evaluate(withHand, 1200);
    expect(handRes.isHandPresent).toBe(true);
    expect(handRes.isMoving).toBe(true);
    expect(handRes.shouldRunInference).toBe(false);
    expect(handRes.reason).toBe('skipped_motion');

    // Hand exits frame -> transition frame still has big motion delta
    const exitRes = gate.evaluate(clean, 1400);
    expect(exitRes.isMoving).toBe(true);
    expect(exitRes.shouldRunInference).toBe(false);

    // Frame settles: at 1600ms (stillDuration = 0ms), 1800ms (200ms < 400ms) -> wait
    const s1 = gate.evaluate(clean, 1600);
    expect(s1.isMoving).toBe(false);
    expect(s1.shouldRunInference).toBe(false);

    const s2 = gate.evaluate(clean, 1800);
    expect(s2.stillDurationMs).toBe(200);
    expect(s2.shouldRunInference).toBe(false);

    // At 2050ms (stillDuration = 450ms >= 400ms) -> wakes neural inference!
    const wake = gate.evaluate(clean, 2050);
    expect(wake.shouldRunInference).toBe(true);
    expect(wake.reason).toBe('settled_after_motion');
    expect(wake.isHandPresent).toBe(false);
  });

  it('ignores uniform global brightness flicker without flagging a false hand', () => {
    const gate = new WakeOnMotionGate();
    const base = renderSyntheticBoardImage({ fen: STARTING_FEN, brightnessShift: 0 });
    const brighter = renderSyntheticBoardImage({ fen: STARTING_FEN, brightnessShift: 30 });

    gate.evaluate(base, 1000);
    const res = gate.evaluate(brighter, 1200);
    expect(res.isHandPresent).toBe(false);
    expect(res.motionScore).toBeLessThan(0.12);
  });

  it('ignores heavy torso/background motion outside the calibrated trapezoidal board quad', () => {
    // Oblique trapezoid in the center/left of a portrait frame: large wedges of the axis-aligned
    // bounding box (top-left, top-right, above rank 8) lie completely outside the board quad.
    const width = 240;
    const height = 320;
    const quad: BoardCorners = [
      [0.24, 0.28], // a8 (narrower far top edge)
      [0.64, 0.30], // h8
      [0.82, 0.84], // h1 (wider near bottom edge)
      [0.10, 0.82], // a1
    ];

    const pointInQuad = (nx: number, ny: number): boolean => {
      // All cross products have the same sign for interior points of a CW convex quad
      let sign = 0;
      for (let i = 0; i < 4; i++) {
        const a = quad[i];
        const b = quad[(i + 1) % 4];
        const cross = (b[0] - a[0]) * (ny - a[1]) - (b[1] - a[1]) * (nx - a[0]);
        const s = cross >= 0 ? 1 : -1;
        if (sign === 0) sign = s;
        else if (sign !== s) return false;
      }
      return true;
    };

    const makeFrame = (bgPhase: number): ImageDataLike => {
      const data = new Uint8ClampedArray(width * height * 4);
      for (let y = 0; y < height; y++) {
        const ny = (y + 0.5) / height;
        for (let x = 0; x < width; x++) {
          const nx = (x + 0.5) / width;
          const p = (y * width + x) * 4;
          if (pointInQuad(nx, ny)) {
            // Static chessboard interior
            const checker = ((Math.floor(nx * 16) + Math.floor(ny * 16)) & 1) === 0;
            const v = checker ? 200 : 88;
            data[p] = v;
            data[p + 1] = v;
            data[p + 2] = v;
          } else {
            // Heavy torso/shirt/head motion everywhere outside the quad (including bounding-box wedges!)
            const v = bgPhase === 0 ? 25 : 235;
            data[p] = v;
            data[p + 1] = bgPhase === 0 ? 40 : 210;
            data[p + 2] = bgPhase === 0 ? 60 : 190;
          }
          data[p + 3] = 255;
        }
      }
      return { data, width, height };
    };

    const gate = new WakeOnMotionGate({ settleMs: 400, heartbeatMs: 5000 });
    const f0 = makeFrame(0);
    const f1 = makeFrame(1);

    const init = gate.evaluate(f0, 1000, quad);
    expect(init.reason).toBe('initial');

    // Massive luminance flip everywhere outside the trapezoid MUST NOT trigger motion or hand!
    const res1 = gate.evaluate(f1, 1100, quad);
    expect(res1.isHandPresent).toBe(false);
    expect(res1.isMoving).toBe(false);
    expect(res1.motionScore).toBeLessThan(0.02);

    const res2 = gate.evaluate(f0, 1200, quad);
    expect(res2.isHandPresent).toBe(false);
    expect(res2.isMoving).toBe(false);
  });

  it('clears isHandPresent immediately after a hand leaves a moved piece + directional shadow gradient', () => {
    const corners: BoardCorners = [
      [0.1, 0.1],
      [0.9, 0.1],
      [0.9, 0.9],
      [0.1, 0.9],
    ];
    const clean = renderSyntheticBoardImage({ fen: STARTING_FEN, boardMargin: 0.1 });
    const withHand = renderSyntheticBoardImage({
      fen: STARTING_FEN,
      boardMargin: 0.1,
      handRect: { x0: 0.2, y0: 0.15, x1: 0.85, y1: 0.85 },
    });

    // After move (f1e2-style shift) + realistic directional body shadow gradient:
    // -16 luma on one side transitioning to +22 luma on the opposite side.
    const afterMoveBase = renderSyntheticBoardImage({
      fen: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
      boardMargin: 0.1,
    });
    const afterMoveShadowData = new Uint8ClampedArray(afterMoveBase.data.length);
    for (let y = 0; y < afterMoveBase.height; y++) {
      for (let x = 0; x < afterMoveBase.width; x++) {
        const u = x / Math.max(1, afterMoveBase.width - 1);
        const shift = -16 + 38 * u; // -16 on left edge -> +22 on right edge
        const p = (y * afterMoveBase.width + x) * 4;
        afterMoveShadowData[p] = clampByte(afterMoveBase.data[p] + shift);
        afterMoveShadowData[p + 1] = clampByte(afterMoveBase.data[p + 1] + shift);
        afterMoveShadowData[p + 2] = clampByte(afterMoveBase.data[p + 2] + shift);
        afterMoveShadowData[p + 3] = 255;
      }
    }
    const afterMoveWithShadow: ImageDataLike = {
      data: afterMoveShadowData,
      width: afterMoveBase.width,
      height: afterMoveBase.height,
    };

    const gate = new WakeOnMotionGate({ settleMs: 400, heartbeatMs: 5000 });
    gate.evaluate(clean, 1000, corners);

    // Hand sweeps across board -> flagged
    const handRes = gate.evaluate(withHand, 1100, corners);
    expect(handRes.isHandPresent).toBe(true);

    // Hand exits leaving moved piece + shadow gradient (transition frame)
    const exitRes = gate.evaluate(afterMoveWithShadow, 1200, corners);
    expect(exitRes.isMoving).toBe(true);

    // First settled frame (100ms later, well under old 5000ms lock!) -> isHandPresent MUST clear immediately!
    const settled1 = gate.evaluate(afterMoveWithShadow, 1300, corners);
    expect(settled1.isHandPresent).toBe(false);
    expect(settled1.isMoving).toBe(false);
    expect(settled1.isSettling).toBe(true);

    // After settleMs (400ms), wakes neural inference cleanly (no 5-second lockout!)
    const wake = gate.evaluate(afterMoveWithShadow, 1750, corners);
    expect(wake.isHandPresent).toBe(false);
    expect(wake.shouldRunInference).toBe(true);
    expect(wake.reason).toBe('settled_after_motion');
  });

  it('tolerates moderate shadow drift across a >250ms WASM gap while still flagging a real hand entry', () => {
    const corners: BoardCorners = [
      [0.1, 0.1],
      [0.9, 0.1],
      [0.9, 0.9],
      [0.1, 0.9],
    ];
    const base = renderSyntheticBoardImage({ fen: STARTING_FEN, boardMargin: 0.1 });

    // Moderate directional shadow drift (-15 to +18 across frame) accumulated over a 500ms WASM stall
    const driftedData = new Uint8ClampedArray(base.data.length);
    for (let y = 0; y < base.height; y++) {
      for (let x = 0; x < base.width; x++) {
        const u = x / Math.max(1, base.width - 1);
        const shift = -15 + 33 * u;
        const p = (y * base.width + x) * 4;
        driftedData[p] = clampByte(base.data[p] + shift);
        driftedData[p + 1] = clampByte(base.data[p + 1] + shift);
        driftedData[p + 2] = clampByte(base.data[p + 2] + shift);
        driftedData[p + 3] = 255;
      }
    }
    const drifted: ImageDataLike = { data: driftedData, width: base.width, height: base.height };
    const withHand = renderSyntheticBoardImage({
      fen: STARTING_FEN,
      boardMargin: 0.1,
      handRect: { x0: 0.2, y0: 0.15, x1: 0.85, y1: 0.85 },
    });

    const gate = new WakeOnMotionGate({ settleMs: 400, heartbeatMs: 5000 });
    gate.evaluate(base, 1000, corners);

    // 500ms gap with moderate drift -> NOT falsely flagged as Hand in Frame
    const driftRes = gate.evaluate(drifted, 1500, corners);
    expect(driftRes.isHandPresent).toBe(false);

    // 500ms gap with a real hand covering the board -> STILL flagged as Hand in Frame & moving!
    const handRes = gate.evaluate(withHand, 2000, corners);
    expect(handRes.isHandPresent).toBe(true);
    expect(handRes.isMoving).toBe(true);
  });
});

/* ============================================================================
 * 2. Homography, Warping, IRLS Square-Center Fit & Lighting Diagnostics
 * ========================================================================== */

describe('Homography & Board Geometry', () => {
  it('computes exact projective homography and inverse round-trip', () => {
    const src: [number, number][] = [
      [0, 0],
      [8, 0],
      [8, 8],
      [0, 8],
    ];
    const dst: [number, number][] = [
      [0.2, 0.12],
      [0.78, 0.16],
      [0.9, 0.88],
      [0.08, 0.84],
    ];

    const H = computeHomography(src, dst);
    const Hinv = invertHomography(H);
    expect(Hinv).not.toBeNull();

    for (let i = 0; i < 4; i++) {
      const mapped = applyHomography(H, src[i]);
      expect(mapped[0]).toBeCloseTo(dst[i][0], 6);
      expect(mapped[1]).toBeCloseTo(dst[i][1], 6);

      const roundTrip = applyHomography(Hinv!, mapped);
      expect(roundTrip[0]).toBeCloseTo(src[i][0], 5);
      expect(roundTrip[1]).toBeCloseTo(src[i][1], 5);
    }

    // Interior point round-trip
    const centerImg = applyHomography(H, [3.5, 4.5]);
    const centerBack = applyHomography(Hinv!, centerImg);
    expect(centerBack[0]).toBeCloseTo(3.5, 5);
    expect(centerBack[1]).toBeCloseTo(4.5, 5);
  });

  it('warps a chessboard image cleanly into canonical a8..h1 square grid', () => {
    const margin = 0.1;
    const corners: BoardCorners = [
      [margin, margin],
      [1 - margin, margin],
      [1 - margin, 1 - margin],
      [margin, 1 - margin],
    ];
    // Empty board so we can check pure light/dark square checker colors
    const emptyFen = '8/8/8/8/8/8/8/8 w - - 0 1';
    const img = renderSyntheticBoardImage({ fen: emptyFen, boardMargin: margin });
    const warped = warpBoardGrid(img, corners, 128);

    expect(warped.width).toBe(128);
    expect(warped.height).toBe(128);

    // Sample center of a8 (light square, cell 0,0) vs b8 (dark square, cell 1,0)
    const sampleLuma = (col: number, row: number) => {
      const x = col * 16 + 8;
      const y = row * 16 + 8;
      const p = (y * 128 + x) * 4;
      return 0.299 * warped.data[p] + 0.587 * warped.data[p + 1] + 0.114 * warped.data[p + 2];
    };

    expect(sampleLuma(0, 0)).toBeGreaterThan(175); // a8 light
    expect(sampleLuma(1, 0)).toBeLessThan(110); // b8 dark
    expect(sampleLuma(7, 7)).toBeGreaterThan(175); // h1 light
    expect(sampleLuma(0, 7)).toBeLessThan(110); // a1 dark
  });

  it('recovers perspective board corners via IRLS from noisy 64x3 square centers with 10 severe outliers', () => {
    const trueCorners: BoardCorners = [
      [0.21, 0.14], // a8
      [0.79, 0.17], // h8
      [0.91, 0.87], // h1
      [0.09, 0.85], // a1
    ];
    const trueH = computeHomography(
      [
        [0, 0],
        [8, 0],
        [8, 8],
        [0, 8],
      ],
      trueCorners
    );

    const positions = new Float32Array(64 * 3);
    // Deterministic pseudo-noise + 10 hand-occluded outlier squares
    const outlierSquares = new Set([18, 19, 20, 26, 27, 28, 34, 35, 36, 44]);

    for (let i = 0; i < 64; i++) {
      const row = i >> 3;
      const file = i & 7;
      const [px, py] = applyHomography(trueH, [file + 0.5, row + 0.5]);
      if (outlierSquares.has(i)) {
        // Grossly corrupted hand-occluded predictions
        positions[i * 3] = 0.02 + (i % 5) * 0.05;
        positions[i * 3 + 1] = 0.95 - (i % 3) * 0.04;
        positions[i * 3 + 2] = 0.85;
      } else {
        const jx = Math.sin(i * 12.9898) * 0.0025;
        const jy = Math.cos(i * 78.233) * 0.0025;
        positions[i * 3] = px + jx;
        positions[i * 3 + 1] = py + jy;
        positions[i * 3 + 2] = 0.12 + (i % 4) * 0.03;
      }
    }

    const fit = fitBoardFromSquareCenters(positions);
    expect(fit.valid).toBe(true);
    expect(fit.inliers).toBeGreaterThanOrEqual(52);
    expect(fit.medianSigma).toBeLessThanOrEqual(0.6);
    expect(fit.corners).not.toBeNull();

    for (let c = 0; c < 4; c++) {
      expect(Math.abs(fit.corners![c][0] - trueCorners[c][0])).toBeLessThan(0.015);
      expect(Math.abs(fit.corners![c][1] - trueCorners[c][1])).toBeLessThan(0.015);
    }

    // Reject when median sigma exceeds 0.6
    const highSigma = new Float32Array(positions);
    for (let i = 0; i < 64; i++) highSigma[i * 3 + 2] = 0.75;
    const rejected = fitBoardFromSquareCenters(highSigma);
    expect(rejected.valid).toBe(false);
    expect(rejected.medianSigma).toBeGreaterThan(0.6);
  });

  it('produces actionable lighting/glare diagnostics for glare, dark, and balanced scenes', () => {
    const corners: BoardCorners = [
      [0.1, 0.1],
      [0.9, 0.1],
      [0.9, 0.9],
      [0.1, 0.9],
    ];

    const balanced = renderSyntheticBoardImage({ fen: STARTING_FEN });
    const goodDiag = analyzeBoardLighting(balanced, corners);
    expect(goodDiag.status).toBe('good');
    expect(goodDiag.glarePercent).toBeLessThan(5);
    expect(goodDiag.contrastScore).toBeGreaterThan(0.35);

    const glareImg = makeSolidImage(128, 128, 254, 254, 254);
    const glareDiag = analyzeBoardLighting(glareImg, corners);
    expect(glareDiag.status).toBe('poor');
    expect(glareDiag.glarePercent).toBeGreaterThan(90);
    expect(glareDiag.tip.toLowerCase()).toContain('glare');

    const darkImg = makeSolidImage(128, 128, 18, 18, 18);
    const darkDiag = analyzeBoardLighting(darkImg, corners);
    expect(darkDiag.status).toBe('poor');
    expect(darkDiag.tip.toLowerCase()).toContain('dark');
  });
});

/* ============================================================================
 * 3. ClassicalDiffEngine Tests
 * ========================================================================== */

describe('ClassicalDiffEngine', () => {
  const boardCorners: BoardCorners = [
    [0.1, 0.1],
    [0.9, 0.1],
    [0.9, 0.9],
    [0.1, 0.9],
  ];

  it('detects synthetic e2e4 under +35 brightness and 1.15x contrast shift & feeds LegalMoveTracker', async () => {
    const engine = new ClassicalDiffEngine({ corners: boardCorners });
    await engine.init();

    const refImg = renderSyntheticBoardImage({ fen: STARTING_FEN, boardMargin: 0.1 });
    // Frame 1 ('initial') must NOT snapshot reference prematurely (C9 guard)
    const initialObs = await engine.processFrameLike(
      refImg,
      makeCtx({ timestamp: 1000, captureReference: true })
    );
    expect(initialObs.diffScores).toBeNull();
    expect(engine.hasReferenceFrame()).toBe(false);

    // Frame 2 (confirmed still) captures clean reference baseline
    const refObs = await engine.processFrameLike(
      refImg,
      makeCtx({ timestamp: 1100, captureReference: true })
    );
    expect(refObs.engineId).toBe('classical-diff');
    expect(refObs.diffScores).toHaveLength(64);
    expect(Math.max(...refObs.diffScores!)).toBe(0);

    // Same position with strong brightness + contrast shift -> all squares stay quiet
    const shiftedSameImg = renderSyntheticBoardImage({
      fen: STARTING_FEN,
      boardMargin: 0.1,
      brightnessShift: 35,
      contrastScale: 1.15,
    });
    const sameObs = await engine.processFrameLike(shiftedSameImg, makeCtx({ timestamp: 1200 }));
    expect(sameObs.isHandPresent).toBe(false);
    expect(Math.max(...sameObs.diffScores!)).toBeLessThan(0.15);

    // Now play e2e4 under brightness + contrast shift
    const afterE4Fen = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
    const e4Img = renderSyntheticBoardImage({
      fen: afterE4Fen,
      boardMargin: 0.1,
      brightnessShift: 35,
      contrastScale: 1.15,
    });
    const e4Obs = await engine.processFrameLike(e4Img, makeCtx({ timestamp: 1500 }));
    expect(e4Obs.isHandPresent).toBe(false);
    expect(e4Obs.diffScores).not.toBeNull();

    const e2Idx = squareToIndex('e2');
    const e4Idx = squareToIndex('e4');
    expect(e4Obs.diffScores![e2Idx]).toBeGreaterThan(0.45);
    expect(e4Obs.diffScores![e4Idx]).toBeGreaterThan(0.45);

    // All 62 unchanged squares remain below noise floor
    for (let sq = 0; sq < 64; sq++) {
      if (sq === e2Idx || sq === e4Idx) continue;
      expect(e4Obs.diffScores![sq]).toBeLessThan(0.15);
    }

    // Verify end-to-end compatibility with LegalMoveTracker!
    const tracker = new LegalMoveTracker(STARTING_FEN, { stabilityMs: 500 });
    const eval1 = tracker.evaluateFrame(e4Obs);
    expect(eval1.kind).toBe('MOVE_CANDIDATE');
    expect(eval1.bestCandidate?.move.uci).toBe('e2e4');
    expect(engine.getLastDiffScoresFloat32()).toBeInstanceOf(Float32Array);
  });

  it('detects synthetic kingside castling (4 changed squares: e1, g1, h1, f1)', async () => {
    const preCastleFen = 'rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4';
    const postCastleFen = 'rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4';

    const engine = new ClassicalDiffEngine({ corners: boardCorners });
    await engine.init();

    const refImg = renderSyntheticBoardImage({ fen: preCastleFen, boardMargin: 0.1 });
    await engine.processFrameLike(
      refImg,
      makeCtx({ timestamp: 1000, fen: preCastleFen, captureReference: true })
    );
    await engine.processFrameLike(
      refImg,
      makeCtx({ timestamp: 1100, fen: preCastleFen })
    );

    const castleImg = renderSyntheticBoardImage({ fen: postCastleFen, boardMargin: 0.1 });
    const obs = await engine.processFrameLike(
      castleImg,
      makeCtx({ timestamp: 1500, fen: preCastleFen })
    );

    const expected = ['e1', 'g1', 'h1', 'f1'].map(squareToIndex);
    for (const idx of expected) {
      expect(obs.diffScores![idx]).toBeGreaterThan(0.45);
    }
    for (let sq = 0; sq < 64; sq++) {
      if (expected.includes(sq)) continue;
      expect(obs.diffScores![sq]).toBeLessThan(0.15);
    }

    const tracker = new LegalMoveTracker(preCastleFen);
    const evalRes = tracker.evaluateFrame(obs);
    expect(evalRes.kind).toBe('MOVE_CANDIDATE');
    expect(evalRes.bestCandidate?.move.uci).toBe('e1g1');
  });

  it('exposes rawGlobalDrift and triggers bumpPenalty when >16 squares shift (C7 noise-floor fix)', async () => {
    const engine = new ClassicalDiffEngine({
      corners: boardCorners,
      wakeOnMotion: { handMotionThreshold: 0.99, handAreaThreshold: 0.99, motionThreshold: 0.99 },
    });
    await engine.init();

    const refImg = renderSyntheticBoardImage({ fen: STARTING_FEN, boardMargin: 0.1 });
    engine.setReferenceFrameLike(refImg, STARTING_FEN);

    // Simulate camera bump: board shifted inside frame (margin 0.1 -> 0.16) so nearly all 64 squares misalign
    const bumpedImg = renderSyntheticBoardImage({ fen: STARTING_FEN, boardMargin: 0.16 });
    const obs = await engine.processFrameLike(bumpedImg, makeCtx({ timestamp: 1200 }));

    expect(obs.diffScores).toHaveLength(64);
    expect(obs.rawGlobalDrift).toBeDefined();
    expect(obs.rawGlobalDrift!).toBeGreaterThan(0.2);

    // With capped 38th-percentile noise floor, >15 squares MUST light up (old 75th-pct bug capped at 15)
    const activeSquares = obs.diffScores!.filter((s) => s >= 0.35).length;
    expect(activeSquares).toBeGreaterThan(15);
    expect(obs.confidence).toBeLessThan(0.5);
  });

  it('invalidates reference on ctx.corners shift and never snapshots while moving or hand-occluded (C9)', async () => {
    const engine = new ClassicalDiffEngine({ corners: boardCorners });
    await engine.init();

    const refImg = renderSyntheticBoardImage({ fen: STARTING_FEN, boardMargin: 0.1 });
    const handImg = renderSyntheticBoardImage({
      fen: STARTING_FEN,
      boardMargin: 0.1,
      handRect: { x0: 0.2, y0: 0.2, x1: 0.85, y1: 0.85 },
    });

    // Seed baseline explicitly, then shift corners in ctx -> must invalidate referenceFeatures
    engine.setReferenceFrameLike(refImg, STARTING_FEN);
    expect(engine.hasReferenceFrame()).toBe(true);

    const shiftedCorners: BoardCorners = [
      [0.12, 0.12],
      [0.92, 0.12],
      [0.92, 0.92],
      [0.12, 0.92],
    ];
    // First frame with shifted corners is 'initial' or moving -> reference must be invalidated, not falsely diffed
    const shiftObs = await engine.processFrameLike(
      refImg,
      makeCtx({ timestamp: 1000, corners: shiftedCorners })
    );
    expect(shiftObs.diffScores).toBeNull();
    expect(engine.hasReferenceFrame()).toBe(false);

    // Hand appears before settling -> must NOT snapshot reference
    const handObs = await engine.processFrameLike(
      handImg,
      makeCtx({ timestamp: 1100, corners: shiftedCorners, captureReference: true })
    );
    expect(handObs.isHandPresent).toBe(true);
    expect(engine.hasReferenceFrame()).toBe(false);

    // Brief motionless pause 85ms after hand enters (before settleMs) -> still settling, so NO snapshot!
    const hoverObs = await engine.processFrameLike(
      handImg,
      makeCtx({ timestamp: 1185, corners: shiftedCorners, captureReference: true })
    );
    expect(hoverObs.diffScores).toBeNull();
    expect(hoverObs.confidence).toBe(0);
    expect(engine.hasReferenceFrame()).toBe(false);
  });

  it('estimates board corners on a synthetic framed board', () => {
    const img = renderSyntheticBoardImage({
      fen: '8/8/8/8/8/8/8/8 w - - 0 1',
      width: 320,
      height: 320,
      boardMargin: 0.15,
    });
    const est = estimateBoardCorners(img);
    expect(est.corners).not.toBeNull();
    expect(est.confidence).toBeGreaterThan(0.5);
    expect(est.corners![0][0]).toBeGreaterThan(0.08);
    expect(est.corners![0][0]).toBeLessThan(0.24);
    expect(est.corners![2][0]).toBeGreaterThan(0.76);
    expect(est.corners![2][0]).toBeLessThan(0.92);
  });
});

/* ============================================================================
 * 4. NeuralWasmEngine Tests (tensor selection, resize, orientation, Wake-on-Motion)
 * ========================================================================== */

describe('NeuralWasmEngine', () => {
  it('resizes RGBA frames to exact 320x320x4 uint8 without normalization', () => {
    const img = makeSolidImage(640, 480, 200, 100, 50);
    const resized = resizeRgbaTo320(img);
    expect(resized).toBeInstanceOf(Uint8Array);
    expect(resized.length).toBe(320 * 320 * 4);
    expect(resized[0]).toBe(200);
    expect(resized[1]).toBe(100);
    expect(resized[2]).toBe(50);
    expect(resized[3]).toBe(255);
  });

  it('selects probs (832), positions (192), and centroids (128) strictly by flat length', () => {
    const probsFlat = new Float32Array(832);
    for (let sq = 0; sq < 64; sq++) probsFlat[sq * 13 + 0] = 1.0;
    probsFlat[0 * 13 + 0] = 0;
    probsFlat[0 * 13 + PieceClassIndex.bR] = 1.0;

    const positionsFlat = new Float32Array(192).fill(0.25);
    const centroidsFlat = new Float32Array(128).fill(0.5);

    // Deliberately shuffle output order: [centroids, positions, probs]
    const parsed = parseModelOutputs([centroidsFlat, positionsFlat, probsFlat]);
    expect(parsed.probs).toHaveLength(64);
    expect(parsed.probs[0][PieceClassIndex.bR]).toBeCloseTo(1.0, 5);
    expect(parsed.positions).toHaveLength(192);
    expect(parsed.centroids).toHaveLength(128);
  });

  it('auto-corrects 180-degree flipped outputs according to locked orientation', () => {
    const probs = fenToSyntheticProbs(STARTING_FEN, 0.02);
    // Build positions upside down: rank 8 at y=0.85, rank 1 at y=0.15
    const upsideDownPos = new Float32Array(192);
    for (let i = 0; i < 64; i++) {
      const row = i >> 3;
      const col = i & 7;
      upsideDownPos[i * 3] = 0.85 - (col / 7) * 0.7;
      upsideDownPos[i * 3 + 1] = 0.85 - (row / 7) * 0.7;
      upsideDownPos[i * 3 + 2] = 0.1;
    }
    const corners: BoardCorners = [
      [0.85, 0.85],
      [0.15, 0.85],
      [0.15, 0.15],
      [0.85, 0.15],
    ];

    // With white at bottom, rank 8 should be near top -> must flip 180!
    const corrected = enforceBoardOrientation(probs, upsideDownPos, null, corners, 'white');
    expect(corrected.flipped180).toBe(true);
    // Square 0 (a8) got swapped with square 63 (h1)
    expect(corrected.probs[0][PieceClassIndex.wR]).toBeGreaterThan(0.9);
    expect(corrected.corners![0]).toEqual([0.15, 0.15]);

    // With black at bottom, rank 8 near bottom is expected -> no flip
    const blackOriented = enforceBoardOrientation(probs, upsideDownPos, null, corners, 'black');
    expect(blackOriented.flipped180).toBe(false);
  });

  it('integrates Wake-on-Motion skipping, IRLS corner fit, and mock LiteRT runner', async () => {
    const probs2d = fenToSyntheticProbs(STARTING_FEN, 0.03);
    const probsFlat = new Float32Array(832);
    for (let sq = 0; sq < 64; sq++) {
      for (let c = 0; c < 13; c++) probsFlat[sq * 13 + c] = probs2d[sq][c];
    }

    const trueCorners: BoardCorners = [
      [0.15, 0.15],
      [0.85, 0.15],
      [0.85, 0.85],
      [0.15, 0.85],
    ];
    const H = computeHomography(
      [
        [0, 0],
        [8, 0],
        [8, 8],
        [0, 8],
      ],
      trueCorners
    );
    const posFlat = new Float32Array(192);
    for (let i = 0; i < 64; i++) {
      const [x, y] = applyHomography(H, [(i & 7) + 0.5, (i >> 3) + 0.5]);
      posFlat[i * 3] = x;
      posFlat[i * 3 + 1] = y;
      posFlat[i * 3 + 2] = 0.1;
    }
    const centroidsFlat = new Float32Array(128);

    const runSpy = vi.fn(async (input: Uint8Array) => {
      expect(input.length).toBe(320 * 320 * 4);
      // Shuffled order to verify flat-length routing
      return [posFlat, centroidsFlat, probsFlat];
    });

    const mockRunner: NeuralInferenceRunner = {
      init: vi.fn(async () => ({ threaded: true })),
      run: runSpy,
      dispose: vi.fn(),
    };

    const engine = new NeuralWasmEngine({
      runner: mockRunner,
      wakeOnMotion: { settleMs: 400, heartbeatMs: 2000 },
    });
    await engine.init();
    expect(engine.isReady()).toBe(true);

    const img = renderSyntheticBoardImage({ fen: STARTING_FEN });
    const o1 = await engine.processFrameLike(img, makeCtx({ timestamp: 1000 }));
    expect(runSpy).toHaveBeenCalledTimes(1);
    expect(o1.probs).toHaveLength(64);
    expect(o1.detectedCorners).not.toBeNull();
    expect(o1.detectedCorners![0][0]).toBeCloseTo(0.15, 2);

    // 4 static frames within heartbeat window -> neural inference MUST be skipped!
    for (let t = 1200; t <= 1800; t += 200) {
      const cached = await engine.processFrameLike(img, makeCtx({ timestamp: t }));
      expect(cached.probs).toHaveLength(64);
    }
    expect(runSpy).toHaveBeenCalledTimes(1);
    expect(engine.getWakeOnMotionStats().skipPercent).toBeGreaterThan(75);
  });

  it('infers raw and upright-rotated orientation accurately for sideways portrait cameras', () => {
    // Real portrait 432x768 calibration: Black at bottom (y~0.78), White at top (y~0.29), h-file near left
    const portraitCorners: BoardCorners = [
      [0.604, 0.706], // a8
      [0.159, 0.847], // h8
      [0.185, 0.232], // h1
      [0.628, 0.355], // a1
    ];
    expect(inferOrientationFromCorners(portraitCorners)).toBe('black');
    // After 270° CW (90° CCW) upright rotation, White sits on the left -> 'white'
    expect(inferUprightPanelOrientation(portraitCorners, 432, 768)).toBe('white');
  });

  it('rotates sideways portrait crops upright for MobileNetV4 and enforces 2D orientation against calibrated corners', async () => {
    // 4x4 synthetic image with distinct colors in each quadrant:
    // top-left=red, top-right=green, bottom-left=blue, bottom-right=yellow
    const quadImg: ImageDataLike = {
      width: 4,
      height: 4,
      data: new Uint8ClampedArray(4 * 4 * 4),
    };
    for (let y = 0; y < 4; y++) {
      for (let x = 0; x < 4; x++) {
        const p = (y * 4 + x) * 4;
        const top = y < 2;
        const left = x < 2;
        quadImg.data[p] = top && left ? 255 : !top && !left ? 255 : 0; // R
        quadImg.data[p + 1] = top && !left ? 255 : !top && !left ? 255 : 0; // G
        quadImg.data[p + 2] = !top && left ? 255 : 0; // B
        quadImg.data[p + 3] = 255;
      }
    }
    // Rotate 270° CW (90° CCW): left edge (red top-left, blue bottom-left) moves to bottom (red bottom-left, blue bottom-right)
    const rot270 = resizeRgbaTo320(quadImg, null, 4, 270);
    const blIdx = (3 * 4 + 0) * 4; // bottom-left should be red (old top-left)
    const brIdx = (3 * 4 + 3) * 4; // bottom-right should be blue (old bottom-left)
    expect(rot270[blIdx]).toBe(255);
    expect(rot270[blIdx + 1]).toBe(0);
    expect(rot270[blIdx + 2]).toBe(0);
    expect(rot270[brIdx]).toBe(0);
    expect(rot270[brIdx + 2]).toBe(255);

    // 2D calibrated reference-corner alignment works even for horizontal side-on boards (dy === 0)
    const sideOnCorners: BoardCorners = [
      [0.85, 0.15], // a8 (top-right)
      [0.85, 0.85], // h8 (bottom-right)
      [0.15, 0.85], // h1 (bottom-left)
      [0.15, 0.15], // a1 (top-left)
    ];
    const probs = fenToSyntheticProbs(STARTING_FEN, 0.02);
    // Build inverted predictions (rank 8 on left, rank 1 on right -> opposite of sideOnCorners)
    const invertedSidePos = new Float32Array(192);
    for (let i = 0; i < 64; i++) {
      const row = i >> 3;
      const col = i & 7;
      invertedSidePos[i * 3] = 0.15 + (row / 7) * 0.7;
      invertedSidePos[i * 3 + 1] = 0.85 - (col / 7) * 0.7;
      invertedSidePos[i * 3 + 2] = 0.1;
    }
    const fixedSide = enforceBoardOrientation(
      probs,
      invertedSidePos,
      null,
      null,
      'white',
      sideOnCorners
    );
    expect(fixedSide.flipped180).toBe(true);
    expect(fixedSide.probs[0][PieceClassIndex.wR]).toBeGreaterThan(0.9);

    // End-to-end NeuralWasmEngine with sideways portrait calibration (Black at bottom) while playing White:
    // MUST NOT flip 180° when runner predicts upright square centers matching calibrated corners!
    const portraitCorners: BoardCorners = [
      [0.604, 0.706],
      [0.159, 0.847],
      [0.185, 0.232],
      [0.628, 0.355],
    ];
    const d4Fen = 'rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1';
    const d4Probs = fenToSyntheticProbs(d4Fen, 0.02);
    const probsFlat = new Float32Array(832);
    for (let sq = 0; sq < 64; sq++) {
      for (let c = 0; c < 13; c++) probsFlat[sq * 13 + c] = d4Probs[sq][c];
    }

    // Compute the exact loose crop and 270°-rotated positions matching portraitCorners
    const minX = 0.159;
    const maxX = 0.628;
    const minY = 0.232;
    const maxY = 0.847;
    const padX = Math.max(0.14 * (maxX - minX), 0.04);
    const padY = Math.max(0.14 * (maxY - minY), 0.04);
    const crop = {
      x0: Math.max(0, minX - padX),
      y0: Math.max(0, minY - padY),
      x1: Math.min(1, maxX + padX),
      y1: Math.min(1, maxY + padY),
    };
    const rotCorners = portraitCorners.map(([nx, ny]) => {
      const ux = (nx - crop.x0) / (crop.x1 - crop.x0);
      const uy = (ny - crop.y0) / (crop.y1 - crop.y0);
      return rotateNormalizedPoint([ux, uy], 270);
    }) as BoardCorners;
    const Hrot = computeHomography(
      [
        [0, 0],
        [8, 0],
        [8, 8],
        [0, 8],
      ],
      rotCorners
    );
    const posFlat = new Float32Array(192);
    for (let i = 0; i < 64; i++) {
      const [rx, ry] = applyHomography(Hrot, [(i & 7) + 0.5, (i >> 3) + 0.5]);
      posFlat[i * 3] = rx;
      posFlat[i * 3 + 1] = ry;
      posFlat[i * 3 + 2] = 0.1;
    }

    const portraitEngine = new NeuralWasmEngine({
      corners: portraitCorners,
      orientation: 'black',
      runner: {
        init: vi.fn(async () => ({ threaded: false })),
        run: vi.fn(async () => [probsFlat, posFlat, new Float32Array(128)]),
        dispose: vi.fn(),
      },
    });
    await portraitEngine.init();
    const portraitFrame = makeSolidImage(432, 768, 120, 120, 120);
    const obs = await portraitEngine.processFrameLike(
      portraitFrame,
      makeCtx({ timestamp: 2000, playerColor: 'w', corners: portraitCorners })
    );
    // White's d2->d4 pawn MUST remain on d4 (NOT flipped to e5!)
    expect(obs.probs![squareToIndex('d4')][PieceClassIndex.wP]).toBeGreaterThan(0.9);
    expect(obs.probs![squareToIndex('e5')][PieceClassIndex.Empty]).toBeGreaterThan(0.9);
    // Un-rotated detectedCorners must match the original full-frame calibrated corners
    expect(obs.detectedCorners).not.toBeNull();
    expect(obs.detectedCorners![0][0]).toBeCloseTo(portraitCorners[0][0], 2);
    expect(obs.detectedCorners![0][1]).toBeCloseTo(portraitCorners[0][1], 2);
    expect(obs.detectedCorners![2][0]).toBeCloseTo(portraitCorners[2][0], 2);
    expect(obs.detectedCorners![2][1]).toBeCloseTo(portraitCorners[2][1], 2);
  });
});

/* ============================================================================
 * 5. SimulatedCameraEngine Tests
 * ========================================================================== */

describe('SimulatedCameraEngine', () => {
  it('simulates legal moves, wrong squares, partial castling, hand occlusion, and physical undo', async () => {
    const sim = new SimulatedCameraEngine({ initialFen: STARTING_FEN, outputMode: 'hybrid' });
    await sim.init();

    // 1. Exact legal move e2e4
    const moveRes = sim.injectMove('e2e4');
    expect(moveRes.ok).toBe(true);
    const e4Obs = sim.generateObservation(makeCtx({ timestamp: 1000 }));
    expect(e4Obs.probs).toHaveLength(64);
    expect(e4Obs.diffScores).toHaveLength(64);
    expect(e4Obs.diffScores![squareToIndex('e2')]).toBeGreaterThan(0.7);
    expect(e4Obs.diffScores![squareToIndex('e4')]).toBeGreaterThan(0.7);

    const tracker = new LegalMoveTracker(STARTING_FEN);
    expect(tracker.evaluateFrame(e4Obs).bestCandidate?.move.uci).toBe('e2e4');

    // 2. Physical undo back to reference S_curr
    sim.injectUndoToReference();
    const undoObs = sim.generateObservation(makeCtx({ timestamp: 1500 }));
    expect(tracker.evaluateFrame(undoObs).kind).toBe('STAY');

    // 3. Hand-in-frame occlusion
    sim.setHandPresent(true);
    const handObs = sim.generateObservation(makeCtx({ timestamp: 1800 }));
    expect(handObs.isHandPresent).toBe(true);
    expect(handObs.probs).toBeNull();
    sim.setHandPresent(false);

    // 4. Half-completed castling (king moved e1->g1, rook still on h1)
    const preCastle = 'rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4';
    sim.reset(preCastle);
    sim.injectPartialCastle('k', 'w', 'king');
    const partialObs = sim.generateObservation(makeCtx({ timestamp: 2000, fen: preCastle }));
    const castleTracker = new LegalMoveTracker(preCastle);
    expect(castleTracker.evaluateFrame(partialObs).kind).toBe('PARTIAL_CASTLE');

    // 5. Wrong-square mistake (move knight g8 to e7 instead of f6)
    sim.reset(STARTING_FEN);
    const wrong = sim.injectWrongMove('g8', 'e7');
    expect(wrong.ok).toBe(true);
    const wrongObs = sim.generateObservation(makeCtx({ timestamp: 2500 }));
    expect(wrongObs.probs![squareToIndex('e7')][PieceClassIndex.bN]).toBeGreaterThan(0.9);
  });
});

describe('Vision engine factory & HybridVisionEngine', () => {
  it('factory instantiates all 3 camera engines cleanly with hybrid-neural as default catalog entry', () => {
    expect(VISION_ENGINE_CATALOG[0].id).toBe('hybrid-neural');
    expect(createVisionEngine('hybrid-neural').id).toBe('hybrid-neural');
    expect(createVisionEngine('classical-diff').id).toBe('classical-diff');
    expect(createVisionEngine('neural-wasm').id).toBe('neural-wasm');
  });

  it('HybridVisionEngine runs Classical Diff immediately, fuses MobileNetV4 once loaded, and degrades cleanly on neural init failure', async () => {
    const corners: BoardCorners = [
      [0.1, 0.1],
      [0.9, 0.1],
      [0.9, 0.9],
      [0.1, 0.9],
    ];
    const frame = renderSyntheticBoardImage({
      fen: STARTING_FEN,
      width: 256,
      height: 256,
      boardMargin: 0.1,
    });

    // 1. Deferred neural runner: Classical Diff works immediately while MobileNetV4 is still downloading
    let resolveNeuralInit!: () => void;
    const deferredRunner: NeuralInferenceRunner = {
      init: () =>
        new Promise((resolve) => {
          resolveNeuralInit = () => resolve({ threaded: true });
        }),
      run: async () => {
        const probs = fenToSyntheticProbs(STARTING_FEN, 0.04);
        const flatProbs = new Float32Array(64 * 13);
        for (let sq = 0; sq < 64; sq++) {
          for (let c = 0; c < 13; c++) flatProbs[sq * 13 + c] = probs[sq][c];
        }
        return [flatProbs];
      },
      dispose: () => {},
    };

    const hybrid = new HybridVisionEngine({
      corners,
      orientation: 'white',
      neural: { runner: deferredRunner },
    });

    await hybrid.init();
    expect(hybrid.isReady()).toBe(true);
    expect(hybrid.isNeuralReady()).toBe(false);
    hybrid.setReferenceFrameLike(frame, STARTING_FEN);

    const ctx: VisionFrameContext = {
      timestamp: 1000,
      fen: STARTING_FEN,
      playerColor: 'w',
      corners,
    };

    const obsBeforeNeural = await hybrid.processFrameLike(frame, ctx);
    expect(obsBeforeNeural.engineId).toBe('hybrid-neural');
    expect(obsBeforeNeural.diffScores).toHaveLength(64);
    expect(obsBeforeNeural.probs ?? null).toBeNull();

    // Finish neural download/compile -> next frame fuses BOTH probs and diffScores!
    resolveNeuralInit();
    await hybrid.startNeuralInit();
    expect(hybrid.isNeuralReady()).toBe(true);

    const obsFused = await hybrid.processFrameLike(frame, { ...ctx, timestamp: 1600 });
    expect(obsFused.engineId).toBe('hybrid-neural');
    expect(obsFused.diffScores).toHaveLength(64);
    expect(obsFused.probs).toHaveLength(64);
    await hybrid.dispose();

    // 2. Failing neural runner (offline first visit) -> degrades gracefully to Classical Diff
    const failingRunner: NeuralInferenceRunner = {
      init: async () => {
        throw new Error('Offline simulated');
      },
      run: async () => [],
      dispose: () => {},
    };
    const offlineHybrid = new HybridVisionEngine({
      corners,
      neural: { runner: failingRunner },
    });
    await offlineHybrid.init();
    await offlineHybrid.startNeuralInit();
    expect(offlineHybrid.isReady()).toBe(true);
    expect(offlineHybrid.isNeuralReady()).toBe(false);
    expect(offlineHybrid.getNeuralError()).toMatch(/Offline simulated/);
    offlineHybrid.setReferenceFrameLike(frame, STARTING_FEN);
    const offlineObs = await offlineHybrid.processFrameLike(frame, ctx);
    expect(offlineObs.diffScores).toHaveLength(64);
    await offlineHybrid.dispose();
  });

  it('HybridVisionEngine forces fresh MobileNetV4 inference immediately after a hand clears or a move occurs without waiting for heartbeat', async () => {
    const corners: BoardCorners = [
      [0.1, 0.1],
      [0.9, 0.1],
      [0.9, 0.9],
      [0.1, 0.9],
    ];
    const startFrame = renderSyntheticBoardImage({
      fen: STARTING_FEN,
      width: 256,
      height: 256,
      boardMargin: 0.1,
    });
    const handFrame = renderSyntheticBoardImage({
      fen: STARTING_FEN,
      width: 256,
      height: 256,
      boardMargin: 0.1,
      handRect: { x0: 0.25, y0: 0.25, x1: 0.8, y1: 0.8 },
    });
    const e4Fen = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
    const e4Frame = renderSyntheticBoardImage({
      fen: e4Fen,
      width: 256,
      height: 256,
      boardMargin: 0.1,
    });

    let currentTrueFen = STARTING_FEN;
    let neuralRunCalls = 0;
    const runner: NeuralInferenceRunner = {
      init: async () => ({ threaded: true }),
      run: async () => {
        neuralRunCalls++;
        const probs = fenToSyntheticProbs(currentTrueFen, 0.04);
        const flat = new Float32Array(64 * 13);
        for (let sq = 0; sq < 64; sq++) {
          for (let c = 0; c < 13; c++) flat[sq * 13 + c] = probs[sq][c];
        }
        return [flat];
      },
      dispose: () => {},
    };

    const hybrid = new HybridVisionEngine({
      corners,
      orientation: 'white',
      neural: { runner },
    });
    await hybrid.init();
    await hybrid.startNeuralInit();
    hybrid.setReferenceFrameLike(startFrame, STARTING_FEN);

    const baseCtx: VisionFrameContext = {
      timestamp: 1000,
      fen: STARTING_FEN,
      playerColor: 'w',
      corners,
    };

    // Frame 1 (initial still): neural runs once
    await hybrid.processFrameLike(startFrame, { ...baseCtx, timestamp: 1000 });
    expect(neuralRunCalls).toBe(1);

    // Frame 2 (unchanged static 100ms later): WakeOnMotion skips neural inference
    await hybrid.processFrameLike(startFrame, { ...baseCtx, timestamp: 1100 });
    expect(neuralRunCalls).toBe(1);

    // Frame 3 (hand sweeps over board): neural is NOT run, dirty flag is armed
    const handObs = await hybrid.processFrameLike(handFrame, { ...baseCtx, timestamp: 1200 });
    expect(handObs.isHandPresent).toBe(true);
    expect(neuralRunCalls).toBe(1);

    // Frame 4 (hand clears 100ms later, still board on e4 — well before 2000ms heartbeat):
    // Classical sees still frame after hand clears on Frame 5; neural MUST refresh immediately with e4 probs!
    currentTrueFen = e4Fen;
    await hybrid.processFrameLike(e4Frame, { ...baseCtx, timestamp: 1300 });
    const settledObs = await hybrid.processFrameLike(e4Frame, { ...baseCtx, timestamp: 1400 });
    expect(settledObs.isHandPresent).toBe(false);
    expect(neuralRunCalls).toBeGreaterThanOrEqual(2);
    // Verify e4 square (index 36) reflects fresh wP probability, not stale Empty from startFrame
    const e4Idx = squareToIndex('e4');
    expect(settledObs.probs?.[e4Idx]?.[PieceClassIndex.wP] ?? 0).toBeGreaterThan(0.8);

    await hybrid.dispose();
  });
});

/* ============================================================================
 * 7. Adversarial Review Hardening Regression Tests
 * ========================================================================== */

describe('Adversarial Review Hardening (CV, Homography, Neural, Hybrid)', () => {
  it('WakeOnMotionGate uses pure inter-frame gating: flags active hand motion, waits for settleMs, and wakes without a 5s hold lock (C9)', () => {
    const gate = new WakeOnMotionGate({ settleMs: 400, heartbeatMs: 5000 });
    const clean = renderSyntheticBoardImage({ fen: STARTING_FEN });
    const withHand = renderSyntheticBoardImage({
      fen: STARTING_FEN,
      handRect: { x0: 0.25, y0: 0.25, x1: 0.9, y1: 0.85 },
    });
    const afterE4 = renderSyntheticBoardImage({
      fen: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
    });

    gate.evaluate(clean, 1000);
    const enter = gate.evaluate(withHand, 1200);
    expect(enter.isHandPresent).toBe(true);
    expect(enter.isSettling).toBe(true);

    // While still settling (< settleMs after motion), inference stays suppressed without holding isHandPresent forever
    for (let t = 1285; t <= 1540; t += 85) {
      const settling = gate.evaluate(withHand, t);
      expect(settling.isHandPresent).toBe(false);
      expect(settling.isSettling).toBe(true);
      expect(settling.shouldRunInference).toBe(false);
    }

    // Hand leaves with e2e4 played -> exit transition flags motion, then settles cleanly after settleMs
    const exit = gate.evaluate(afterE4, 1750);
    expect(exit.isMoving).toBe(true);
    expect(exit.shouldRunInference).toBe(false);

    const still1 = gate.evaluate(afterE4, 1850);
    expect(still1.isMoving).toBe(false);
    expect(still1.isHandPresent).toBe(false);
    expect(still1.isSettling).toBe(true);
    const wake = gate.evaluate(afterE4, 2300);
    expect(wake.shouldRunInference).toBe(true);
    expect(wake.isSettling).toBe(false);
    expect(wake.reason).toBe('settled_after_motion');
  });

  it('enforces CW winding, cheirality, pixel-space bleed dir, and safe warpBoardGrid guard (M8, C2, M9)', () => {
    const cwCorners: BoardCorners = [
      [0.15, 0.15],
      [0.85, 0.15],
      [0.85, 0.85],
      [0.15, 0.85],
    ];
    const ccwMirrored: BoardCorners = [
      [0.85, 0.15],
      [0.15, 0.15],
      [0.15, 0.85],
      [0.85, 0.85],
    ];
    expect(isConvexQuad(cwCorners, 0.01, true)).toBe(true);
    expect(isConvexQuad(ccwMirrored, 0.01, false)).toBe(true);
    expect(isConvexQuad(ccwMirrored, 0.01, true)).toBe(false);

    // fitBoardFromSquareCenters must reject mirrored/CCW square centers
    const Hmirrored = computeHomography(
      [
        [0, 0],
        [8, 0],
        [8, 8],
        [0, 8],
      ],
      ccwMirrored
    );
    const mirroredPos = new Float32Array(64 * 3);
    for (let i = 0; i < 64; i++) {
      const [x, y] = applyHomography(Hmirrored, [(i & 7) + 0.5, (i >> 3) + 0.5]);
      mirroredPos[i * 3] = x;
      mirroredPos[i * 3 + 1] = y;
      mirroredPos[i * 3 + 2] = 0.08;
    }
    const mirroredFit = fitBoardFromSquareCenters(mirroredPos);
    expect(mirroredFit.valid).toBe(false);
    expect(mirroredFit.corners).toBeNull();

    // warpBoardGrid must never throw on collinear/degenerate/NaN corners
    const solid = makeSolidImage(64, 64, 100, 120, 140);
    const degenerateCollinear: BoardCorners = [
      [0.2, 0.2],
      [0.4, 0.4],
      [0.6, 0.6],
      [0.8, 0.8],
    ];
    const warpedDeg = warpBoardGrid(solid, degenerateCollinear, 64);
    expect(warpedDeg.width).toBe(64);
    expect(warpedDeg.data.every((v) => v === 0)).toBe(true);

    const nanCorners: BoardCorners = [
      [Number.NaN, 0.1],
      [0.9, 0.1],
      [0.9, 0.9],
      [0.1, 0.9],
    ];
    expect(() => warpBoardGrid(solid, nanCorners, 64)).not.toThrow();

    // M9: Pixel-coordinate foreshortening on an aspect-stretched portrait frame (400x800)
    // Top edge (a8->h8) is rotated obliquely so its true pixel length differs from normalized length
    const obliquePortrait: BoardCorners = [
      [0.25, 0.2], // a8
      [0.75, 0.2], // h8 (dx=0.5 -> 200px)
      [0.72, 0.72], // h1
      [0.22, 0.58], // a1 (rank1 dx=0.5, dy=0.14 -> norm len ~0.519 vs 0.500 = 3.7%, pixel len ~229px vs 200px = 12.7%; let's exaggerate dy=0.22)
    ];
    const strongerOblique: BoardCorners = [
      [0.25, 0.2], // a8
      [0.75, 0.2], // h8: norm=0.5, px=200
      [0.75, 0.85], // h1
      [0.25, 0.6], // a1: rank1 dx=0.5, dy=0.25 -> norm=0.559 (ratio 10.5% < 15%), px=(200,200)=282.8 (ratio 29.3% >= 15%!)
    ];
    expect(computePerspectiveBleedDir(strongerOblique, 0.15, 1, 1)?.[1] ?? 0).toBe(0);
    expect(computePerspectiveBleedDir(strongerOblique, 0.15, 400, 800)?.[1]).toBe(-1);
    expect(obliquePortrait).toHaveLength(4);
  });

  it('verifies TFL3 header and SHA-256 integrity for LiteRT models (H6)', async () => {
    const validCustom = new Uint8Array(2048);
    validCustom[4] = 0x54; // 'T'
    validCustom[5] = 0x46; // 'F'
    validCustom[6] = 0x4c; // 'L'
    validCustom[7] = 0x33; // '3'

    // Custom URL passes header + size validation
    await expect(
      verifyModelBytes(validCustom, 'https://example.com/custom.tflite')
    ).resolves.toBeUndefined();

    // Truncated payload rejected
    await expect(
      verifyModelBytes(validCustom.subarray(0, 512), 'https://example.com/custom.tflite')
    ).rejects.toThrow(/too small/i);

    // Missing 'TFL3' header rejected
    const badHeader = new Uint8Array(2048);
    await expect(
      verifyModelBytes(badHeader, 'https://example.com/custom.tflite')
    ).rejects.toThrow(/TFL3/i);

    // Default pinned URL strictly rejects SHA-256 mismatch
    await expect(verifyModelBytes(validCustom, CHESSCAM_MODEL_V5_URL)).rejects.toThrow(/SHA-256/i);
  });

  it('serializes concurrent LiteRtWasmRunner.run() calls, defers dispose() during in-flight run, and handles NeuralWasmEngine mid-init disposal (H7)', async () => {
    // 1. Mid-init disposal on NeuralWasmEngine
    let resolveInit!: (v: { threaded: boolean }) => void;
    const disposeSpy = vi.fn();
    const slowRunner: NeuralInferenceRunner = {
      init: () =>
        new Promise((resolve) => {
          resolveInit = resolve;
        }),
      run: async () => [],
      dispose: disposeSpy,
    };
    const eng = new NeuralWasmEngine({ runner: slowRunner });
    const initPromise = eng.init();
    await eng.dispose();
    resolveInit({ threaded: true });
    await initPromise;
    expect(eng.isReady()).toBe(false);
    expect(disposeSpy).toHaveBeenCalled();

    // 2. LiteRtWasmRunner concurrency mutex + deferred model.delete() during in-flight run
    const runner = new LiteRtWasmRunner('https://example.com/custom.tflite', '/litert/2.6.0/');
    let activeRuns = 0;
    let maxConcurrentRuns = 0;
    let deletedAtRun = -1;
    let finishFirstRun!: () => void;
    let runCounter = 0;

    const fakeCompiledModel = {
      deleted: false,
      run: vi.fn(async () => {
        const myRun = ++runCounter;
        activeRuns++;
        maxConcurrentRuns = Math.max(maxConcurrentRuns, activeRuns);
        if (myRun === 1) {
          await new Promise<void>((r) => {
            finishFirstRun = r;
          });
        }
        activeRuns--;
        return [
          {
            toTypedArray: () => new Float32Array(832).fill(1 / 13),
            delete: vi.fn(),
          },
        ];
      }),
      delete: vi.fn(function (this: { deleted: boolean }) {
        this.deleted = true;
        deletedAtRun = activeRuns;
      }),
    };

    // Inject fake compiledModel & litertModule for deterministic mutex/disposal verification
    const internal = runner as unknown as {
      compiledModel: unknown;
      litertModule: unknown;
    };
    internal.compiledModel = fakeCompiledModel;
    internal.litertModule = {
      Tensor: class FakeTensor {
        delete = vi.fn();
      },
    };

    const dummyInput = new Uint8Array(320 * 320 * 4);
    const p1 = runner.run(dummyInput);
    const p2 = runner.run(dummyInput);

    // Let p1 enter model.run(), then dispose while p1 is still in-flight!
    await new Promise((r) => setTimeout(r, 10));
    expect(activeRuns).toBe(1);
    runner.dispose();
    // Must NOT delete compiledModel while run #1 is still executing!
    expect(fakeCompiledModel.delete).not.toHaveBeenCalled();

    finishFirstRun();
    await expect(p1).resolves.toHaveLength(1);
    // p2 was queued behind p1 and sees disposed=true when its turn arrives
    await expect(p2).rejects.toThrow(/not initialized/i);
    // Compiled model deleted cleanly only after activeRuns dropped to 0
    expect(fakeCompiledModel.delete).toHaveBeenCalledTimes(1);
    expect(deletedAtRun).toBe(0);
    expect(maxConcurrentRuns).toBe(1);
  });

  it('NeuralWasmEngine preserves sideways rotation across crop fallbacks, penalizes invalid fitBoost, protects lastProbs, and marks isCached (H10, L8)', async () => {
    const sidewaysCorners: BoardCorners = [
      [0.604, 0.706],
      [0.159, 0.847],
      [0.185, 0.232],
      [0.628, 0.355],
    ];
    const startProbs = fenToSyntheticProbs(STARTING_FEN, 0.02);
    const startProbsFlat = new Float32Array(832);
    for (let sq = 0; sq < 64; sq++) {
      for (let c = 0; c < 13; c++) startProbsFlat[sq * 13 + c] = startProbs[sq][c];
    }

    // Build a 432x768 image with distinct left-vs-bottom quadrant colors to detect 270° rotation
    const portraitImg: ImageDataLike = {
      width: 432,
      height: 768,
      data: new Uint8ClampedArray(432 * 768 * 4),
    };
    for (let y = 0; y < 768; y++) {
      for (let x = 0; x < 432; x++) {
        const p = (y * 432 + x) * 4;
        // Left half red, right half blue -> after 270° CW rotation, left half moves to BOTTOM half!
        portraitImg.data[p] = x < 216 ? 250 : 10;
        portraitImg.data[p + 1] = 20;
        portraitImg.data[p + 2] = x < 216 ? 10 : 250;
        portraitImg.data[p + 3] = 255;
      }
    }

    // Degenerate positions (all zeros -> invalid fit with 0 inliers)
    const badPos = new Float32Array(192);
    const altProbs = fenToSyntheticProbs(
      'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
      0.02
    );
    const altProbsFlat = new Float32Array(832);
    for (let sq = 0; sq < 64; sq++) {
      for (let c = 0; c < 13; c++) altProbsFlat[sq * 13 + c] = altProbs[sq][c];
    }

    let returnBadFit = false;
    const seenBottomRedRatios: number[] = [];
    const runner: NeuralInferenceRunner = {
      init: async () => ({ threaded: false }),
      run: async (inputRgba) => {
        // Check bottom row pixel (x=160, y=310) -> should be RED (>200) if 270° rotation stayed active!
        const p = (310 * 320 + 160) * 4;
        seenBottomRedRatios.push(inputRgba[p]);
        if (returnBadFit) {
          return [altProbsFlat, badPos, new Float32Array(128)];
        }
        return [startProbsFlat];
      },
      dispose: () => {},
    };

    const engine = new NeuralWasmEngine({
      corners: sidewaysCorners,
      orientation: 'black',
      runner,
      wakeOnMotion: { heartbeatMs: 10_000 },
    });
    await engine.init();

    // Frame 1: fresh inference (valid baseline, no positions tensor -> isCached: false)
    const o1 = await engine.processFrameLike(
      portraitImg,
      makeCtx({ timestamp: 1000, corners: sidewaysCorners })
    );
    expect(o1.isCached).toBe(false);
    expect(o1.confidence).toBeGreaterThan(0.7);

    // Frame 2: static frame -> cached observation (isCached: true)
    const o2 = await engine.processFrameLike(
      portraitImg,
      makeCtx({ timestamp: 1100, corners: sidewaysCorners })
    );
    expect(o2.isCached).toBe(true);

    // Frames 3..5: force fresh inference with invalid 0-inlier positions -> triggers consecutiveCropMisses >= 2
    returnBadFit = true;
    for (let k = 0; k < 3; k++) {
      engine.forceNextInference();
      const badObs = await engine.processFrameLike(
        portraitImg,
        makeCtx({ timestamp: 1200 + k * 100, corners: sidewaysCorners })
      );
      expect(badObs.isCached).toBe(false);
      // Invalid 0-inlier fitBoost = 0.2 -> confidence MUST be strongly penalized (<= 0.25)
      expect(badObs.confidence).toBeLessThanOrEqual(0.25);
    }

    // Even on frame 5 (after consecutiveCropMisses >= 2 full-frame fallback), 270° upright rotation MUST stay intact!
    expect(seenBottomRedRatios.at(-1)!).toBeGreaterThan(180);

    // Next static cached frame MUST still serve the clean starting probs (NOT overwritten by invalid low-inlier altProbs!)
    const cachedAfterBad = await engine.processFrameLike(
      portraitImg,
      makeCtx({ timestamp: 1600, corners: sidewaysCorners })
    );
    expect(cachedAfterBad.isCached).toBe(true);
    expect(cachedAfterBad.probs![squareToIndex('e4')][PieceClassIndex.Empty]).toBeGreaterThan(0.9);
  });

  it('HybridVisionEngine suppresses stale cached probs while neuralDirty and clears neural cache on setReferenceFrame (M10)', async () => {
    const corners: BoardCorners = [
      [0.1, 0.1],
      [0.9, 0.1],
      [0.9, 0.9],
      [0.1, 0.9],
    ];
    const startFrame = renderSyntheticBoardImage({ fen: STARTING_FEN, width: 160, height: 160, boardMargin: 0.1 });
    const e4Fen = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
    const e4Frame = renderSyntheticBoardImage({ fen: e4Fen, width: 160, height: 160, boardMargin: 0.1 });

    const startProbs = fenToSyntheticProbs(STARTING_FEN, 0.02);
    const startFlat = new Float32Array(832);
    for (let sq = 0; sq < 64; sq++) {
      for (let c = 0; c < 13; c++) startFlat[sq * 13 + c] = startProbs[sq][c];
    }

    const neural = new NeuralWasmEngine({
      corners,
      runner: {
        init: async () => ({ threaded: false }),
        run: async () => [startFlat],
        dispose: () => {},
      },
    });
    const classical = new ClassicalDiffEngine({ corners });
    const hybrid = new HybridVisionEngine({ corners, classicalEngine: classical, neuralEngine: neural });
    await hybrid.init();
    await hybrid.startNeuralInit();
    hybrid.setReferenceFrameLike(startFrame, STARTING_FEN);

    // Frame 1: fresh neural runs and fuses cleanly
    const f1 = await hybrid.processFrameLike(startFrame, makeCtx({ timestamp: 1000, corners }));
    expect(f1.probs).toHaveLength(64);
    expect(f1.isCached).toBe(false);

    // Simulate neural returning a stale cached observation while hybrid is dirty (e.g. after a move)
    const spy = vi.spyOn(neural, 'processFrameLike').mockResolvedValueOnce({
      timestamp: 1200,
      isHandPresent: false,
      motionScore: 0,
      probs: startProbs,
      confidence: 0.9,
      isCached: true,
      latencyMs: 1,
      engineId: 'neural-wasm',
    });

    const f2 = await hybrid.processFrameLike(e4Frame, makeCtx({ timestamp: 1200, corners }));
    // Because diffScores shifted (e2e4) -> neuralDirty=true, and neural returned isCached=true,
    // HybridVisionEngine MUST emit probs: null instead of fusing stale startProbs with e4 diffScores!
    expect(f2.probs).toBeNull();
    expect(f2.diffScores).toHaveLength(64);
    spy.mockRestore();

    // setReferenceFrameLike must clear neural's cached probs
    const clearSpy = vi.spyOn(neural, 'clearCachedProbs');
    hybrid.setReferenceFrameLike(e4Frame, e4Fen);
    expect(clearSpy).toHaveBeenCalledTimes(1);

    await hybrid.dispose();
  });

  it('WakeOnMotionGate detects a mid-tone hand on a dim/wooden board without gain contraction hiding it, and preserves border detection at 3.5 FPS', () => {
    const w = 160;
    const h = 160;
    const makeDimBoard = (withHand: boolean, borderOnly = false): ImageDataLike => {
      const data = new Uint8ClampedArray(w * h * 4);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const sq = ((x >> 4) + (y >> 4)) & 1;
          let v = sq === 0 ? 78 : 114;
          if (withHand && !borderOnly && x < w / 2) {
            v = 96; // mid-tone uniform hand covering 50% of dim board
          }
          if (withHand && borderOnly && y < 22) {
            v = 190; // bright arm entering top border at 3.5 FPS
          }
          const p = (y * w + x) * 4;
          data[p] = v;
          data[p + 1] = v;
          data[p + 2] = v;
          data[p + 3] = 255;
        }
      }
      return { data, width: w, height: h };
    };

    const gate = new WakeOnMotionGate();
    const clean = makeDimBoard(false);
    const halfHand = makeDimBoard(true, false);
    gate.evaluate(clean, 1000, null);
    const handRes = gate.evaluate(halfHand, 1085, null);
    expect(handRes.isHandPresent).toBe(true);

    // Slow 3.5 FPS device (dt = 285ms < 350ms LONG_GAP_MS) must still catch border entry
    const slowGate = new WakeOnMotionGate();
    slowGate.evaluate(clean, 1000, null);
    const borderRes = slowGate.evaluate(makeDimBoard(true, true), 1285, null);
    expect(borderRes.isHandPresent).toBe(true);
  });

  it('HybridVisionEngine skips neural on classical initial/settling frames and clears occluded ref + suppresses diffScores + throttles WASM on lowNeuralConfidence', async () => {
    const corners: BoardCorners = [
      [0.1, 0.1],
      [0.9, 0.1],
      [0.9, 0.9],
      [0.1, 0.9],
    ];
    const startFrame = renderSyntheticBoardImage({
      fen: STARTING_FEN,
      width: 160,
      height: 160,
      boardMargin: 0.1,
    });
    const runSpy = vi.fn(async () => {
      // Flat uniform probabilities (1/13) -> low confidence (~0.07 < 0.35)
      const flat = new Float32Array(64 * 13).fill(1 / 13);
      return [flat];
    });
    const neural = new NeuralWasmEngine({
      corners,
      runner: {
        init: async () => ({ threaded: false }),
        run: runSpy,
        dispose: () => {},
      },
    });
    const classical = new ClassicalDiffEngine({ corners });
    const hybrid = new HybridVisionEngine({ corners, classicalEngine: classical, neuralEngine: neural });
    await hybrid.init();
    await hybrid.startNeuralInit();

    // Frame 1 (initial, no reference yet): Classical refuses capture (diffScores=null) -> Hybrid MUST return early without running neural!
    const f1 = await hybrid.processFrameLike(
      startFrame,
      makeCtx({ timestamp: 1000, corners, captureReference: true })
    );
    expect(f1.diffScores).toBeNull();
    expect(f1.probs).toBeNull();
    expect(f1.confidence).toBe(0);
    expect(runSpy).not.toHaveBeenCalled();
    expect(classical.hasReferenceFrame()).toBe(false);

    // Frame 2 (still, captureReference: false, classical had NO ref -> classical snapshots, neural returns low confidence < 0.35):
    // Hybrid MUST clear the occluded classical reference, suppress diffScores, and cap confidence < 0.35!
    const f2 = await hybrid.processFrameLike(
      startFrame,
      makeCtx({ timestamp: 1085, corners, captureReference: false })
    );
    expect(runSpy).toHaveBeenCalledTimes(1);
    expect(classical.hasReferenceFrame()).toBe(false);
    expect(f2.diffScores).toBeNull();
    expect(f2.probs).toBeNull();
    expect(f2.confidence).toBeLessThan(0.35);

    // Re-seed classical reference to verify WASM cooldown throttles back-to-back retries within 450ms
    classical.setReferenceFrameLike(startFrame, STARTING_FEN);
    const f3 = await hybrid.processFrameLike(
      startFrame,
      makeCtx({ timestamp: 1170, corners, captureReference: false })
    );
    expect(runSpy).toHaveBeenCalledTimes(1); // throttled during 450ms cooldown!
    expect(f3.probs).toBeNull();

    // After 450ms cooldown expires (1085 + 450 = 1535) -> retries neural inference
    await hybrid.processFrameLike(
      startFrame,
      makeCtx({ timestamp: 1600, corners, captureReference: false })
    );
    expect(runSpy).toHaveBeenCalledTimes(2);

    // Every frame in between stays without a BEFORE reference, not only the ones the model reads...
    classical.clearReferenceFrame();
    for (let t = 1685; t < 6000; t += 85) {
      await hybrid.processFrameLike(startFrame, makeCtx({ timestamp: t, corners }));
      expect(classical.hasReferenceFrame()).toBe(false);
    }
    // ...but a board the model can never read must not block the game forever
    for (let t = 6200; t < 7500; t += 85) {
      await hybrid.processFrameLike(startFrame, makeCtx({ timestamp: t, corners }));
    }
    expect(classical.hasReferenceFrame()).toBe(true);

    await hybrid.dispose();
  });
});
