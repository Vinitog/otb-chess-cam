import { describe, expect, it, vi } from 'vitest';
import { LegalMoveTracker, STARTING_FEN, squareToIndex } from '../../core/legalMoveTracker.ts';
import {
  PieceClassIndex,
  type BoardCorners,
  type PieceClassId,
  type VisionFrameContext,
} from '../../types/index.ts';
import {
  ClassicalDiffEngine,
  HybridVisionEngine,
  NeuralWasmEngine,
  RemotePythonEngine,
  SimulatedCameraEngine,
  VISION_ENGINE_CATALOG,
  WakeOnMotionGate,
  analyzeBoardLighting,
  applyHomography,
  checkServerHealth,
  computeHomography,
  createVisionEngine,
  deriveHttpBaseUrl,
  deriveWsUrl,
  enforceBoardOrientation,
  estimateBoardCorners,
  fenToSyntheticProbs,
  fitBoardFromSquareCenters,
  inferOrientationFromCorners,
  inferUprightPanelOrientation,
  invertHomography,
  parseFenToClasses,
  parseModelOutputs,
  parseRemoteObservation,
  requestAutoCorners,
  resizeRgbaTo320,
  rotateNormalizedPoint,
  warpBoardGrid,
  type ImageDataLike,
  type NeuralInferenceRunner,
  type WebSocketLike,
} from '../index.ts';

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
    const refObs = await engine.processFrameLike(
      refImg,
      makeCtx({ timestamp: 1000, captureReference: true })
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

/* ============================================================================
 * 6. RemotePythonEngine WebSocket & REST Protocol Tests
 * ========================================================================== */

class MockWebSocket implements WebSocketLike {
  readyState = 0;
  binaryType = 'arraybuffer';
  onopen: ((ev: unknown) => void) | null = null;
  onclose: ((ev: unknown) => void) | null = null;
  onerror: ((ev: unknown) => void) | null = null;
  onmessage: ((ev: { data: unknown }) => void) | null = null;

  readonly sent: (string | Uint8Array | ArrayBuffer)[] = [];

  open(): void {
    this.readyState = 1;
    this.onopen?.({});
  }

  emitJson(obj: unknown): void {
    this.onmessage?.({ data: JSON.stringify(obj) });
  }

  send(data: string | ArrayBuffer | ArrayBufferView | Blob): void {
    if (typeof data === 'string') {
      this.sent.push(data);
    } else if (data instanceof Uint8Array) {
      this.sent.push(new Uint8Array(data));
    } else if (data instanceof ArrayBuffer) {
      this.sent.push(data);
    }
  }

  close(): void {
    this.readyState = 3;
    this.onclose?.({});
  }
}

describe('RemotePythonEngine', () => {
  it('derives clean HTTP & WebSocket URLs cleanly', () => {
    expect(deriveHttpBaseUrl('ws://localhost:8000/ws/cv')).toBe('http://localhost:8000');
    expect(deriveHttpBaseUrl('wss://cam.example.com/ws/cv/')).toBe('https://cam.example.com');
    expect(deriveWsUrl('http://192.168.1.10:8000')).toBe('ws://192.168.1.10:8000/ws/cv');
    expect(deriveWsUrl('https://cam.example.com/')).toBe('wss://cam.example.com/ws/cv');
  });

  it('serializes config + binary JPEG frames over /ws/cv and parses BoardObservation + overlay', async () => {
    let mockSocket: MockWebSocket | null = null;
    const fakeJpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x01, 0x02, 0xff, 0xd9]);

    const engine = new RemotePythonEngine({
      wsUrl: 'ws://localhost:8000/ws/cv',
      serverEngine: 'onnx_square_query',
      includeDebugOverlay: true,
      orientation: 'white',
      corners: [
        [0.1, 0.1],
        [0.9, 0.1],
        [0.9, 0.9],
        [0.1, 0.9],
      ],
      webSocketFactory: () => {
        mockSocket = new MockWebSocket();
        queueMicrotask(() => mockSocket!.open());
        return mockSocket;
      },
      frameEncoder: async () => fakeJpeg,
    });

    await engine.init();
    expect(engine.isReady()).toBe(true);
    expect(mockSocket).not.toBeNull();

    // First message sent on open must be config matching server/schemas.py WSConfigMessage
    const initCfg = JSON.parse(mockSocket!.sent[0] as string);
    expect(initCfg).toMatchObject({
      type: 'config',
      engine: 'onnx_square_query',
      includeDebugOverlay: true,
      orientation: 'white',
      resetReference: false,
    });

    // Server sends config_ack and pong -> must not break frame queue
    mockSocket!.emitJson({
      type: 'config_ack',
      ok: true,
      engineId: 'onnx_square_query',
      ready: true,
      modelLoaded: true,
    });
    mockSocket!.emitJson({ type: 'pong', timestamp: 12345 });
    expect(engine.getLastPongAtMs()).toBe(12345);

    const img = makeSolidImage(64, 64, 128, 128, 128);
    const obsPromise = engine.processFrameLike(
      img,
      makeCtx({ timestamp: 5000, captureReference: true })
    );

    // Wait a tick for async frameEncoder + ws.send
    await new Promise((r) => setTimeout(r, 10));

    // Verify updated config with resetReference=true + FEN was sent, followed by binary JPEG
    const secondCfg = JSON.parse(mockSocket!.sent[1] as string);
    expect(secondCfg.type).toBe('config');
    expect(secondCfg.resetReference).toBe(true);
    expect(secondCfg.fen).toBe(STARTING_FEN);
    expect(mockSocket!.sent[2]).toBeInstanceOf(Uint8Array);
    expect((mockSocket!.sent[2] as Uint8Array)[0]).toBe(0xff);

    // Server replies with observation JSON
    mockSocket!.emitJson({
      engineId: 'onnx_square_query',
      timestamp: 5000,
      latencyMs: 24.5,
      motionScore: 0.02,
      isHandPresent: false,
      diffScores: new Array(64).fill(0),
      probs: fenToSyntheticProbs(STARTING_FEN, 0.02),
      detectedCorners: [
        [0.12, 0.12],
        [0.88, 0.12],
        [0.88, 0.88],
        [0.12, 0.88],
      ],
      confidence: 0.94,
      debugOverlayJpegB64: 'AAAA',
    });

    const obs = await obsPromise;
    expect(obs.engineId).toBe('remote-python:onnx_square_query');
    expect(obs.latencyMs).toBe(24.5);
    expect(obs.confidence).toBe(0.94);
    expect(obs.probs).toHaveLength(64);
    expect(obs.diffScores).toHaveLength(64);
    expect(obs.debugOverlayDataUrl).toBe('data:image/jpeg;base64,AAAA');
    expect(obs.detectedCorners![0]).toEqual([0.12, 0.12]);

    engine.dispose();
  });

  it('parses standalone observation and calls /api/health & /api/cv/auto-corners', async () => {
    const parsed = parseRemoteObservation({
      engineId: 'classical_opencv',
      timestamp: 999,
      latencyMs: 8,
      motionScore: 0.05,
      isHandPresent: false,
      diffScores: new Array(64).fill(0.1),
      confidence: 0.88,
      debugOverlayJpegB64: 'ZmFrZQ==',
    });
    expect(parsed.debugOverlayDataUrl).toBe('data:image/jpeg;base64,ZmFrZQ==');
    expect(parsed.diffScores).toHaveLength(64);

    const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith('/api/health')) {
        return new Response(
          JSON.stringify({
            status: 'ok',
            version: '0.1.0',
            engines: [
              {
                id: 'classical_opencv',
                name: 'Classical OpenCV',
                description: 'OpenCV diff',
                ready: true,
                modelLoaded: false,
                requiresWeights: false,
                runtime: 'opencv',
                details: {},
              },
            ],
            runtimes: { cv2: { installed: true, version: '5.1.0' } },
            gpu: { available: false, backends: [], devices: [] },
          }),
          { status: 200 }
        );
      }
      if (url.endsWith('/api/cv/auto-corners')) {
        return new Response(
          JSON.stringify({
            detectedCorners: [
              [0.1, 0.1],
              [0.9, 0.1],
              [0.9, 0.9],
              [0.1, 0.9],
            ],
            confidence: 0.91,
            latencyMs: 14,
            method: 'chessboard_sb',
            debugOverlayJpegB64: 'QkJC',
          }),
          { status: 200 }
        );
      }
      return new Response('not found', { status: 404 });
    }) as unknown as typeof fetch;

    const health = await checkServerHealth('ws://localhost:8000/ws/cv', mockFetch);
    expect(health.status).toBe('ok');
    expect(health.engines[0].id).toBe('classical_opencv');

    const cornersRes = await requestAutoCorners(
      'http://localhost:8000',
      new Uint8Array([0xff, 0xd8, 0xff, 0xd9]),
      { includeDebugOverlay: true, fetchImpl: mockFetch }
    );
    expect(cornersRes.detectedCorners).toHaveLength(4);
    expect(cornersRes.confidence).toBe(0.91);
    expect(cornersRes.debugOverlayDataUrl).toBe('data:image/jpeg;base64,QkJC');
  });

  it('factory instantiates all 5 engines cleanly with hybrid-neural as default catalog entry', () => {
    expect(VISION_ENGINE_CATALOG[0].id).toBe('hybrid-neural');
    expect(createVisionEngine('hybrid-neural').id).toBe('hybrid-neural');
    expect(createVisionEngine('classical-diff').id).toBe('classical-diff');
    expect(createVisionEngine('neural-wasm').id).toBe('neural-wasm');
    expect(createVisionEngine('remote-python').id).toBe('remote-python');
    expect(createVisionEngine('simulated').id).toBe('simulated');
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
