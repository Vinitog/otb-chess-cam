import { describe, expect, it } from 'vitest';
import {
  ALLOWED_VLM_MODEL_IDS,
  buildShadowLogEntry,
  buildVlmLocalSignals,
  checkVisionProxyHealth,
  checkVlmPieceConservation,
  chooseVlmEscalationMode,
  compareVlmPlacementWithGame,
  computeBoardCropRect,
  computeBoardFingerprint,
  computeBoardOuterHaloMetrics,
  computeDiagramGridLayout,
  computeFingerprintDiff,
  computeFrameFingerprint,
  computeMeanCornerShift,
  computeObservationSquareChangeScores,
  computePerspectiveLeanAxis,
  computeUprightPanelRotationDeg,
  detectCameraShiftFromObservation,
  doesObservationShowExtraChangeBeyondOpponent,
  estimateUsageCostUsd,
  evaluateLocalizedShadowVeto,
  evaluateStartBoardSetup,
  extractDisambiguationChangedSquares,
  extractTopChangedSquares,
  hasHighConfidenceNeuralMoveOrDesync,
  collectKnownNeuralDoubts,
  evaluateNeuralMoveOrDesync,
  hasMeaningfulBoardChange,
  hasNeuralBoardDisagreement,
  hasObservationBoardChange,
  hasUnexplainedExtraBoardChange,
  isLocalizedShadowVetoedByNeural,
  isSquareOccludedByTallerPiece,
  isValidFenPlacement,
  isVlmCameraShiftReported,
  MAX_HALO_MOVING_DEFER_MS,
  MAX_HALO_STATIC_DEFER_MS,
  refineBoardCornersLocally,
  requestVisionProxy,
  resolveOpponentVlmDisambiguation,
  shouldAutoEscalateToVlm,
  shouldDeferEscalationForHalo,
  shouldSpeakDisambiguateMismatch,
  shouldTriggerPeriodicVlmSync,
  spokenPieceClass,
  summarizeShadowComparisons,
  verifyBoardSetupLocally,
  verifyVlmMoveAgainstLocalDiff,
} from '../vlmCalibration.ts';
import { fenToSyntheticProbs } from '../simulatedEngine.ts';
import { renderSyntheticChessboardFrame } from '../../ui/cameraUtils.ts';
import { resolveUciMove, squareToIndex, STARTING_FEN } from '../../core/legalMoveTracker.ts';
import { getAppCheckTokenHeader } from '../../platform/firebaseAppCheck.ts';
import type { BoardCorners } from '../../types/index.ts';

describe('VLM Calibration & Sync Client', () => {
  it('validates FEN placement strings strictly', () => {
    expect(isValidFenPlacement('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR')).toBe(true);
    expect(isValidFenPlacement('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR')).toBe(true);
    expect(isValidFenPlacement('rnbqkbnr/pppppppp/8/8/4P4/8/PPPP1PPP/RNBQKBNR')).toBe(false); // rank sums to 9
    expect(isValidFenPlacement('rnbqkbnr/pppppppp/8/8/8/PPPPPPPP/RNBQKBNR')).toBe(false); // only 7 ranks
    expect(isValidFenPlacement('invalid')).toBe(false);
  });

  it('refines jittered VLM corners locally toward true checkerboard seams', () => {
    const { imageData, corners: trueCorners } = renderSyntheticChessboardFrame(STARTING_FEN, {
      width: 320,
      height: 320,
      tilt: 0.06,
    });

    // Simulate ~1.8% VLM pointing jitter on all 4 corners
    const jittered: BoardCorners = [
      [trueCorners[0][0] + 0.018, trueCorners[0][1] - 0.015],
      [trueCorners[1][0] - 0.014, trueCorners[1][1] + 0.016],
      [trueCorners[2][0] + 0.015, trueCorners[2][1] + 0.014],
      [trueCorners[3][0] - 0.016, trueCorners[3][1] - 0.015],
    ];

    const initialErr = computeMeanCornerShift(jittered, trueCorners);
    const result = refineBoardCornersLocally(imageData, jittered);
    const refinedErr = computeMeanCornerShift(result.corners, trueCorners);

    expect(result.improved).toBe(true);
    expect(result.finalScore).toBeGreaterThan(result.initialScore);
    expect(refinedErr).toBeLessThan(initialErr);
  });

  it('compares VLM placement against current position, pending opponent move, and legal moves', () => {
    const startPlacement = STARTING_FEN.split(' ')[0];

    // 1. Matches current position
    const matchCurr = compareVlmPlacementWithGame(startPlacement, STARTING_FEN);
    expect(matchCurr.kind).toBe('matched_current');
    expect(matchCurr.discrepancies).toHaveLength(0);

    // 2. Matches an unsubmitted legal move (1. e4)
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const matchLegal = compareVlmPlacementWithGame(e4.fenAfter.split(' ')[0], STARTING_FEN);
    expect(matchLegal.kind).toBe('matched_legal_move');
    expect(matchLegal.matchedLegalMove?.uci).toBe('e2e4');

    // 3. Matches pending opponent move placement (1... e5 after 1. e4)
    const e5 = resolveUciMove(e4.fenAfter, 'e7e5')!;
    const matchOpp = compareVlmPlacementWithGame(e5.fenAfter.split(' ')[0], e4.fenAfter, e5);
    expect(matchOpp.kind).toBe('matched_opponent_move');
    expect(matchOpp.matchedLegalMove?.uci).toBe('e7e5');

    // 3b. Fast play: physical board shows pending opponent move (1... e5) AND player's reply (2. Nf3)
    const nf3 = resolveUciMove(e5.fenAfter, 'g1f3')!;
    const matchCombo = compareVlmPlacementWithGame(nf3.fenAfter.split(' ')[0], e4.fenAfter, e5);
    expect(matchCombo.kind).toBe('matched_opponent_and_player_move');
    expect(matchCombo.matchedLegalMove?.uci).toBe('g1f3');

    // 4. Detects genuine mismatch with exact squares
    const badPlacement = 'rnbqkbnr/pppppppp/8/8/3P4/8/PPPPPPPP/RNBQKBNR'; // extra white pawn on d4
    const mismatch = compareVlmPlacementWithGame(badPlacement, STARTING_FEN);
    expect(mismatch.kind).toBe('mismatch');
    expect(mismatch.discrepancies.some((d) => d.square === 'd4')).toBe(true);

    // 5. Rejects invalid placement cleanly
    const noFen = compareVlmPlacementWithGame('not-a-fen', STARTING_FEN);
    expect(noFen.kind).toBe('no_fen');
  });

  it('computes frame fingerprints that detect real board changes vs identical frames', () => {
    const f1 = renderSyntheticChessboardFrame(STARTING_FEN, { width: 160, height: 160 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const f2 = renderSyntheticChessboardFrame(e4.fenAfter, { width: 160, height: 160 });

    const fp1 = computeFrameFingerprint(f1.imageData);
    const fp1Copy = computeFrameFingerprint(f1.imageData);
    const fp2 = computeFrameFingerprint(f2.imageData);

    expect(computeFingerprintDiff(fp1, fp1Copy)).toBe(0);
    expect(computeFingerprintDiff(fp1, fp2)).toBeGreaterThan(0);
  });

  it('gates periodic auto-calibrate & sync intelligently to avoid wasting calls', () => {
    const base = {
      intervalSec: 60 as const,
      onlyWhenChangedOrUncertain: true,
      cameraActive: true,
      tabVisible: true,
      isBusy: false,
      isHandPresent: false,
      phase: 'YOUR_TURN',
      lastConfidence: 0.92,
      hasCalibratedWithAi: true,
      nowMs: 120_000,
      lastRunAtMs: 50_000,
      frameDiffSinceLastRun: 0.004,
    };

    // Static, synced, high confidence -> skip!
    expect(shouldTriggerPeriodicVlmSync(base)).toEqual({
      shouldRun: false,
      reason: 'static_and_synced',
    });

    // Disabled -> skip
    expect(shouldTriggerPeriodicVlmSync({ ...base, intervalSec: 0 }).shouldRun).toBe(false);

    // Hand in frame -> skip
    expect(shouldTriggerPeriodicVlmSync({ ...base, isHandPresent: true }).shouldRun).toBe(false);

    // Tab hidden -> skip
    expect(shouldTriggerPeriodicVlmSync({ ...base, tabVisible: false }).shouldRun).toBe(false);

    // Within cooldown -> skip
    expect(shouldTriggerPeriodicVlmSync({ ...base, lastRunAtMs: 100_000 }).shouldRun).toBe(false);

    // Not yet AI-calibrated -> run!
    expect(
      shouldTriggerPeriodicVlmSync({ ...base, hasCalibratedWithAi: false })
    ).toEqual({ shouldRun: true, reason: 'initial_calibration' });

    // Mismatch recovery -> run!
    expect(
      shouldTriggerPeriodicVlmSync({ ...base, phase: 'MISMATCH_RECOVERY' })
    ).toEqual({ shouldRun: true, reason: 'needs_verification' });

    // Frame changed significantly (board bumped / move made) -> run!
    expect(
      shouldTriggerPeriodicVlmSync({ ...base, frameDiffSinceLastRun: 0.06 })
    ).toEqual({ shouldRun: true, reason: 'frame_changed' });

    // Low CV confidence -> run!
    expect(
      shouldTriggerPeriodicVlmSync({ ...base, lastConfidence: 0.45 })
    ).toEqual({ shouldRun: true, reason: 'low_confidence' });
  });

  it('handles vision proxy health and request responses cleanly', async () => {
    const okHealthFetch = (async () =>
      new Response(
        JSON.stringify({
          ok: true,
          configured: true,
          defaultModel: 'google/gemini-4-neon',
          defaultShadowModel: 'google/gemini-4-hydrogen',
          allowedModels: ['google/gemini-4-neon', 'google/gemini-4-hydrogen'],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )) as unknown as typeof fetch;

    const health = await checkVisionProxyHealth('/api/vision', okHealthFetch);
    expect(health.available).toBe(true);
    expect(health.configured).toBe(true);

    // Non-JSON HTML fallback (e.g. proxy not deployed yet)
    const htmlFetch = (async () =>
      new Response('<!doctype html><html></html>', {
        status: 200,
        headers: { 'Content-Type': 'text/html' },
      })) as unknown as typeof fetch;
    const unconfiguredHealth = await checkVisionProxyHealth('/api/vision', htmlFetch);
    expect(unconfiguredHealth.available).toBe(false);

    await expect(
      requestVisionProxy(
        { mode: 'calibrate', imageBase64: 'data:image/jpeg;base64,AAAA' },
        { fetchFn: htmlFetch }
      )
    ).rejects.toThrow(/not deployed/i);

    // Valid calibration response
    const calibrateFetch = (async () =>
      new Response(
        JSON.stringify({
          ok: true,
          mode: 'calibrate',
          model: 'google/gemini-4-neon',
          boardVisible: true,
          handPresent: false,
          orientation: 'white',
          corners: [
            [0.15, 0.15],
            [0.85, 0.15],
            [0.85, 0.85],
            [0.15, 0.85],
          ],
          fenPlacement: null,
          matchesExpected: null,
          discrepancies: [],
          suggestedHint: null,
          confidence: 0.94,
          issues: [],
          latencyMs: 850,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )) as unknown as typeof fetch;

    const res = await requestVisionProxy(
      { mode: 'calibrate', imageBase64: 'data:image/jpeg;base64,AAAA' },
      { fetchFn: calibrateFetch }
    );
    expect(res.ok).toBe(true);
    expect(res.orientation).toBe('white');
    expect(res.corners).toHaveLength(4);
  });

  it('aggregates Neon vs Hydrogen shadow comparison metrics and costs', () => {
    const costNeon = estimateUsageCostUsd('google/gemini-4-neon', {
      promptTokens: 1000,
      completionTokens: 400,
      totalTokens: 1400,
      costUsd: null,
    });
    const costHydrogen = estimateUsageCostUsd('google/gemini-4-hydrogen', {
      promptTokens: 1000,
      completionTokens: 400,
      totalTokens: 1400,
      costUsd: null,
    });
    expect(costNeon).toBeCloseTo(0.009, 6);
    expect(costHydrogen).toBeCloseTo(0.0045, 6);

    const entry1 = buildShadowLogEntry({
      ok: true,
      mode: 'calibrate_and_sync',
      model: 'google/gemini-4-neon',
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      corners: [
        [0.14, 0.15],
        [0.86, 0.15],
        [0.88, 0.86],
        [0.12, 0.86],
      ],
      fenPlacement: STARTING_FEN.split(' ')[0],
      matchesExpected: true,
      discrepancies: [],
      suggestedHint: 'Matches',
      confidence: 0.95,
      issues: [],
      latencyMs: 1400,
      usage: { promptTokens: 1000, completionTokens: 300, totalTokens: 1300, costUsd: 0.0075 },
      shadow: {
        ok: true,
        model: 'google/gemini-4-hydrogen',
        latencyMs: 900,
        boardVisible: true,
        handPresent: false,
        orientation: 'white',
        corners: [
          [0.145, 0.15],
          [0.855, 0.15],
          [0.88, 0.86],
          [0.12, 0.86],
        ],
        fenPlacement: STARTING_FEN.split(' ')[0],
        confidence: 0.91,
        usage: { promptTokens: 1000, completionTokens: 300, totalTokens: 1300, costUsd: 0.0038 },
      },
      shadowComparison: {
        shadowModel: 'google/gemini-helium',
        latencyDeltaMs: -500,
        orientationMatch: true,
        meanCornerDelta: 0.0025,
        fenExactMatch: true,
        fenDiffSquares: 0,
        exactOutcomeMatch: true,
        primaryCostUsd: 0.0075,
        shadowCostUsd: 0.0038,
      },
    });

    const entry2 = buildShadowLogEntry({
      ok: true,
      mode: 'disambiguate',
      model: 'google/gemini-4-neon',
      boardVisible: true,
      handPresent: false,
      orientation: 'white',
      corners: null,
      fenPlacement: null,
      matchesExpected: null,
      discrepancies: [],
      suggestedHint: null,
      verdict: 'matched_opponent_move',
      detectedUci: 'b8c6',
      confidence: 0.96,
      issues: [],
      latencyMs: 6200,
      usage: { promptTokens: 1500, completionTokens: 200, totalTokens: 1700, costUsd: 0.0075 },
      shadow: {
        ok: true,
        model: 'google/gemini-helium',
        latencyMs: 3100,
        boardVisible: true,
        handPresent: false,
        orientation: 'white',
        corners: null,
        fenPlacement: null,
        verdict: 'matched_opponent_move',
        detectedUci: 'b8c6',
        confidence: 0.94,
        usage: { promptTokens: 1500, completionTokens: 180, totalTokens: 1680, costUsd: 0.0036 },
      },
      shadowComparison: {
        shadowModel: 'google/gemini-helium',
        latencyDeltaMs: -3100,
        orientationMatch: true,
        meanCornerDelta: null,
        fenExactMatch: null,
        fenDiffSquares: null,
        verdictMatch: true,
        uciMatch: true,
        exactOutcomeMatch: true,
        primaryCostUsd: 0.0075,
        shadowCostUsd: 0.0036,
      },
    });

    expect(entry1).not.toBeNull();
    expect(entry2).not.toBeNull();
    expect(entry2!.primaryVerdict).toBe('matched_opponent_move');
    expect(entry2!.shadowUci).toBe('b8c6');
    const summary = summarizeShadowComparisons([entry1!, entry2!]);
    expect(summary.totalRuns).toBe(2);
    expect(summary.avgPrimaryLatencyMs).toBe(3800);
    expect(summary.avgShadowLatencyMs).toBe(2000);
    expect(summary.orientationAgreementRate).toBe(1);
    expect(summary.fenExactMatchRate).toBe(1);
    expect(summary.verdictComparisons).toBe(1);
    expect(summary.verdictAgreementRate).toBe(1);
    expect(summary.exactOutcomeComparisons).toBe(2);
    expect(summary.exactOutcomeAgreementRate).toBe(1);
    expect(summary.totalPrimaryCostUsd).toBeCloseTo(0.015, 4);
    expect(summary.totalShadowCostUsd).toBeCloseTo(0.0074, 4);
  });

  it('computes tight padded board crop rects, top changed squares, and auto-escalation gating', () => {
    const crop = computeBoardCropRect(
      [
        [0.72, 0.73],
        [0.32, 0.88],
        [0.36, 0.24],
        [0.73, 0.36],
      ],
      0.16
    );
    expect(crop.x0).toBeLessThan(0.32);
    expect(crop.x1).toBeGreaterThan(0.73);
    expect(crop.y0).toBeLessThan(0.24);
    expect(crop.y1).toBeGreaterThan(0.88);

    const diffs = new Array<number>(64).fill(0.02);
    diffs[18] = 0.99; // c6
    diffs[10] = 0.57; // c7
    diffs[0] = 0.62; // a8
    expect(extractTopChangedSquares(diffs, 0.25, 4)).toEqual(['c6', 'a8', 'c7']);

    const baseGate = {
      enabled: true,
      cameraActive: true,
      tabVisible: true,
      isBusy: false,
      isHandPresent: false,
      phase: 'YOUR_TURN',
      uncertainDurationMs: 2200,
      nowMs: 30_000,
      lastEscalatedAtMs: 0,
      frameDiffSinceLastEscalation: 0.08,
    };
    expect(shouldAutoEscalateToVlm(baseGate).shouldRun).toBe(true);
    // Dedupes unchanged board after prior escalation
    expect(
      shouldAutoEscalateToVlm({
        ...baseGate,
        lastEscalatedAtMs: 10_000,
        frameDiffSinceLastEscalation: 0.005,
      })
    ).toEqual({ shouldRun: false, reason: 'same_frame' });
    // Respects cooldown
    expect(
      shouldAutoEscalateToVlm({
        ...baseGate,
        lastEscalatedAtMs: 25_000,
      })
    ).toEqual({ shouldRun: false, reason: 'cooldown' });
    // Waits for settle duration
    expect(
      shouldAutoEscalateToVlm({
        ...baseGate,
        uncertainDurationMs: 500,
      })
    ).toEqual({ shouldRun: false, reason: 'settling' });
    // Faster opponent verification escalation (1.1s vs 1.6s on YOUR_TURN) and MISMATCH_RECOVERY (0.6s)
    expect(
      shouldAutoEscalateToVlm({
        ...baseGate,
        phase: 'AWAITING_OPPONENT_EXECUTION',
        uncertainDurationMs: 1200,
      }).shouldRun
    ).toBe(true);
    expect(
      shouldAutoEscalateToVlm({
        ...baseGate,
        phase: 'MISMATCH_RECOVERY',
        uncertainDurationMs: 650,
      }).shouldRun
    ).toBe(true);
  });

  it('auto-detects upright rotation for sideways portrait cameras using perspective foreshortening', () => {
    // Real portrait phone calibration (405x720) filming from h-file on left toward a-file on right:
    // near edge (h1-h8) is on the left, far edge (a1-a8) on the right -> rotate 270° (90° CCW)
    const sidewaysLeftNear: BoardCorners = [
      [0.675, 0.75],
      [0.144, 0.895],
      [0.165, 0.218],
      [0.685, 0.325],
    ];
    expect(computeUprightPanelRotationDeg(sidewaysLeftNear, 405, 720)).toBe(270);

    // Mirrored sideways camera (near edge on right, far edge on left) -> rotate 90° CW
    const sidewaysRightNear: BoardCorners = [
      [0.325, 0.325],
      [0.835, 0.218],
      [0.856, 0.895],
      [0.325, 0.75],
    ];
    expect(computeUprightPanelRotationDeg(sidewaysRightNear, 405, 720)).toBe(90);

    // Standard upright angled view (near edge at bottom, far edge at top) -> 0°
    const upright: BoardCorners = [
      [0.2, 0.18],
      [0.8, 0.18],
      [0.92, 0.86],
      [0.08, 0.86],
    ];
    expect(computeUprightPanelRotationDeg(upright, 1280, 720)).toBe(0);

    // Upside-down angled view (near edge at top, far edge at bottom) -> 180°
    const upsideDown: BoardCorners = [
      [0.08, 0.14],
      [0.92, 0.14],
      [0.8, 0.82],
      [0.2, 0.82],
    ];
    expect(computeUprightPanelRotationDeg(upsideDown, 1280, 720)).toBe(180);

    // Flat top-down overhead view (equal opposite edge lengths) -> 0°
    const overhead: BoardCorners = [
      [0.2, 0.2],
      [0.8, 0.2],
      [0.8, 0.8],
      [0.2, 0.8],
    ];
    expect(computeUprightPanelRotationDeg(overhead, 720, 720)).toBe(0);
  });

  it('rejects single-square glare flicker in hasMeaningfulBoardChange while allowing real 2-square moves', () => {
    const emptyDiffs = new Array<number>(64).fill(0.02);
    expect(hasMeaningfulBoardChange(emptyDiffs)).toBe(false);

    // Single noisy square (e.g. e6 glare = 0.38, all others quiet) must NOT trigger VLM escalation
    const singleGlare = new Array<number>(64).fill(0.03);
    singleGlare[squareToIndex('e6')] = 0.38;
    expect(hasMeaningfulBoardChange(singleGlare)).toBe(false);

    // Low-contrast 2-square move (0.42 on from, 0.18 on to/bleed) MUST pass
    const lowContrastMove = new Array<number>(64).fill(0.03);
    lowContrastMove[squareToIndex('d6')] = 0.42;
    lowContrastMove[squareToIndex('e7')] = 0.18;
    expect(hasMeaningfulBoardChange(lowContrastMove)).toBe(true);

    // Extreme single-square occlusion (>= 0.65) still passes as safety net
    const extremeSingle = new Array<number>(64).fill(0.02);
    extremeSingle[squareToIndex('e4')] = 0.7;
    expect(hasMeaningfulBoardChange(extremeSingle)).toBe(true);
  });

  it('filters noisy rim squares in extractDisambiguationChangedSquares while preserving low-contrast fallback', () => {
    const diffs = new Array<number>(64).fill(0.02);
    diffs[squareToIndex('d6')] = 0.65;
    diffs[squareToIndex('d7')] = 0.58;
    diffs[squareToIndex('e7')] = 0.44;
    diffs[squareToIndex('c6')] = 0.36;
    diffs[squareToIndex('c8')] = 0.27; // weak rim jitter
    diffs[squareToIndex('b8')] = 0.25; // weak rim jitter
    expect(extractDisambiguationChangedSquares(diffs)).toEqual(['d6', 'd7', 'e7', 'c6']);

    // Low-contrast move where fewer than 2 squares exceed 0.30 falls back to >= 0.24 (max 3)
    const lowDiffs = new Array<number>(64).fill(0.02);
    lowDiffs[squareToIndex('e8')] = 0.35;
    lowDiffs[squareToIndex('b8')] = 0.25;
    expect(extractDisambiguationChangedSquares(lowDiffs)).toEqual(['e8', 'b8']);
  });

  it('verifies VLM moves against local diff (blocks e6e5 hallucination, allows oblique low-contrast slides & rejects half-castling)', () => {
    // 1. Hallucinated e6e5 when ONLY e6 flickered and e5 is untouched (even if bleedDir points e5->e6!)
    const fen = 'r2q1rk1/pp1n1ppp/2pNpn2/6B1/3P4/3Q1N2/PPP2PPP/R4RK1 b - - 0 12';
    const e5Move = resolveUciMove(fen, 'e6e5')!;
    const glareOnlyE6 = new Array<number>(64).fill(0.02);
    glareOnlyE6[squareToIndex('e6')] = 0.41;
    const resGlare = verifyVlmMoveAgainstLocalDiff(e5Move, glareOnlyE6, [0, -1]);
    expect(resGlare.supported).toBe(false);
    expect(resGlare.reason).toBe('destination_unchanged');

    // 2. Genuine Bishop move d6e7 passes cleanly
    const fenBe7 = 'rn1q1rk1/pp3ppp/2pbpn2/6B1/3PN3/3Q1N2/PPP2PPP/R4RK1 b - - 5 11';
    const be7 = resolveUciMove(fenBe7, 'd6e7')!;
    const be7Diffs = new Array<number>(64).fill(0.03);
    be7Diffs[squareToIndex('d6')] = 0.55;
    be7Diffs[squareToIndex('e7')] = 0.31;
    expect(verifyVlmMoveAgainstLocalDiff(be7, be7Diffs, [-1, 0]).supported).toBe(true);

    // 3. Low-contrast oblique slide Re8-b8 where b8 has mild 0.11 diff but a8 bleed has 0.42
    const fenRook = '4r1k1/5ppp/8/8/8/8/5PPP/4R1K1 b - - 0 1';
    const re8b8 = resolveUciMove(fenRook, 'e8b8')!;
    const rookDiffs = new Array<number>(64).fill(0.02);
    rookDiffs[squareToIndex('e8')] = 0.62;
    rookDiffs[squareToIndex('b8')] = 0.11;
    rookDiffs[squareToIndex('a8')] = 0.42;
    expect(verifyVlmMoveAgainstLocalDiff(re8b8, rookDiffs, [-1, 0]).supported).toBe(true);

    // 4. Half-castling (King moved e1->g1, Rook h1/f1 untouched) is rejected
    const fenCastle = 'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1';
    const ooo = resolveUciMove(fenCastle, 'e1g1')!;
    const halfCastle = new Array<number>(64).fill(0.02);
    halfCastle[squareToIndex('e1')] = 0.72;
    halfCastle[squareToIndex('g1')] = 0.68;
    const resHalf = verifyVlmMoveAgainstLocalDiff(ooo, halfCastle, null);
    expect(resHalf.supported).toBe(false);
    expect(resHalf.reason).toBe('castling_rook_unchanged');
    halfCastle[squareToIndex('h1')] = 0.58;
    halfCastle[squareToIndex('f1')] = 0.54;
    expect(verifyVlmMoveAgainstLocalDiff(ooo, halfCastle, null).supported).toBe(true);
  });

  it('detects board changes and extracts changed squares from probabilistic neural observations (no diffScores)', () => {
    const startProbs = fenToSyntheticProbs(STARTING_FEN, 0.04);
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const e4Probs = fenToSyntheticProbs(e4.fenAfter, 0.04);

    // Unchanged starting board -> no change
    expect(hasObservationBoardChange({ probs: startProbs, diffScores: null }, STARTING_FEN)).toBe(
      false
    );

    // After 1. e4 -> detects board change and flags e2 & e4 as top changed squares
    const obsE4 = { probs: e4Probs, diffScores: null };
    expect(hasObservationBoardChange(obsE4, STARTING_FEN)).toBe(true);
    const scores = computeObservationSquareChangeScores(obsE4, STARTING_FEN);
    expect(scores).toHaveLength(64);
    const topChanged = extractTopChangedSquares(scores, 0.35, 6);
    expect(topChanged).toContain('e2');
    expect(topChanged).toContain('e4');
  });

  it('announces illegal moves on YOUR_TURN via shouldSpeakDisambiguateMismatch while deduplicating static frames', () => {
    // Player moved king into check on YOUR_TURN -> MUST speak the VLM hint
    expect(
      shouldSpeakDisambiguateMismatch({
        phase: 'YOUR_TURN',
        hint: 'White moved the king from d3 to e3, which is illegal (into check from the black queen on e6).',
        frameDiffSinceLastSpoken: 1,
      })
    ).toEqual({
      shouldSpeak: true,
      text: 'White moved the king from d3 to e3, which is illegal (into check from the black queen on e6).',
    });

    // Fallback phrasing if hint is omitted during YOUR_TURN
    expect(
      shouldSpeakDisambiguateMismatch({
        phase: 'YOUR_TURN',
        hint: null,
        frameDiffSinceLastSpoken: 1,
      })
    ).toEqual({
      shouldSpeak: true,
      text: 'Illegal move. Please take it back.',
    });

    // Deduplicate same unchanged board state (< 0.015 diff) so it never nags repeatedly
    expect(
      shouldSpeakDisambiguateMismatch({
        phase: 'YOUR_TURN',
        hint: 'Illegal move.',
        frameDiffSinceLastSpoken: 0.005,
      }).shouldSpeak
    ).toBe(false);

    // Still speaks on opponent-verification mismatch phases, and stays silent on GAME_OVER / PENDING_SEND
    expect(
      shouldSpeakDisambiguateMismatch({
        phase: 'MISMATCH_RECOVERY',
        hint: 'Place the black queen on b1.',
        frameDiffSinceLastSpoken: 0.08,
      }).shouldSpeak
    ).toBe(true);
    expect(
      shouldSpeakDisambiguateMismatch({
        phase: 'GAME_OVER',
        hint: 'Illegal move.',
        frameDiffSinceLastSpoken: 1,
      }).shouldSpeak
    ).toBe(false);
  });

  it('blocks hallucinated VLM opponent confirmations when e7-e6 is placed on d6 or Be7 leaves e7 empty', () => {
    // Real Incident 1: Black played e7-e6, user moved pawn diagonally e7->d6 (leaving e6 empty).
    // Even with oblique bleedDir [-1, 0] (where d6 is e6's bleed neighbor!) and faint 0.10 shadow on e6,
    // a pawn destination cannot be rescued by bleed -> MUST reject VLM's 0.98 matched_opponent_move as mismatch!
    const fenBeforeE6 = 'rnbqkb1r/ppp1pppp/5n2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR b KQkq - 2 3';
    const e7e6 = resolveUciMove(fenBeforeE6, 'e7e6')!;
    const wrongD6Diffs = new Array<number>(64).fill(0.02);
    wrongD6Diffs[squareToIndex('e7')] = 0.82;
    wrongD6Diffs[squareToIndex('d6')] = 0.85;
    wrongD6Diffs[squareToIndex('e6')] = 0.10; // faint edge shadow only; e6 is empty

    const resE6 = resolveOpponentVlmDisambiguation({
      verdict: 'matched_opponent_move',
      confidence: 0.98,
      detectedUci: 'e7e6',
      opponentMove: e7e6,
      diffScores: wrongD6Diffs,
      perspectiveBleedDir: [-1, 0],
    });
    expect(resE6.action).toBe('reject_mismatch');
    expect(resE6.reason).toBe('opponent_destination_unchanged');
    expect(resE6.mismatchHint).toContain('e6');

    // Real Incident 2: Black played Be7 (f8e7), user moved bishop off f8 onto e6 / removed d6 leaving e7 empty.
    const fenBeforeBe7 = 'rnbqkb1r/ppp2ppp/4pn2/3p2B1/2PP4/2N5/PP2PPPP/R2QKBNR b KQkq - 1 4';
    const f8e7 = resolveUciMove(fenBeforeBe7, 'f8e7')!;
    const wrongBe7Diffs = new Array<number>(64).fill(0.02);
    wrongBe7Diffs[squareToIndex('f8')] = 0.78;
    wrongBe7Diffs[squareToIndex('d6')] = 0.74;
    wrongBe7Diffs[squareToIndex('e6')] = 0.56;
    wrongBe7Diffs[squareToIndex('e7')] = 0.03;

    const resBe7 = resolveOpponentVlmDisambiguation({
      verdict: 'matched_opponent_move',
      confidence: 0.98,
      detectedUci: 'f8e7',
      opponentMove: f8e7,
      diffScores: wrongBe7Diffs,
      perspectiveBleedDir: [-1, 0],
    });
    expect(resBe7.action).toBe('reject_mismatch');
    expect(resBe7.reason).toBe('opponent_destination_unchanged');
    expect(resBe7.mismatchHint).toContain('e7');

    // Hallucinated combo (matched_opponent_and_player_move) when opponent's own destination e7 is untouched
    // must NOT fall back to confirming opponent's move either!
    const resFakeCombo = resolveOpponentVlmDisambiguation({
      verdict: 'matched_opponent_and_player_move',
      confidence: 0.95,
      detectedUci: 'g1f3',
      opponentMove: f8e7,
      diffScores: wrongBe7Diffs,
      perspectiveBleedDir: [-1, 0],
    });
    expect(resFakeCombo.action).toBe('reject_mismatch');
    expect(resFakeCombo.reason).toBe('opponent_destination_unchanged');

    // When the user actually fixes the board (moves pawn to e6), confirmation succeeds cleanly
    const validE6Diffs = new Array<number>(64).fill(0.02);
    validE6Diffs[squareToIndex('e7')] = 0.78;
    validE6Diffs[squareToIndex('e6')] = 0.64;
    expect(
      resolveOpponentVlmDisambiguation({
        verdict: 'matched_opponent_move',
        confidence: 0.98,
        detectedUci: 'e7e6',
        opponentMove: e7e6,
        diffScores: validE6Diffs,
        perspectiveBleedDir: [-1, 0],
      }).action
    ).toBe('confirm_opponent');

    // Valid combo where reply is a hallucination still safely falls back to confirm_opponent
    // ONLY when the opponent move itself is physically verified
    expect(
      resolveOpponentVlmDisambiguation({
        verdict: 'matched_opponent_and_player_move',
        confidence: 0.95,
        detectedUci: 'g1f3',
        opponentMove: e7e6,
        diffScores: validE6Diffs,
        perspectiveBleedDir: [-1, 0],
      }).action
    ).toBe('confirm_opponent');

    // Valid fast-play direct recapture combo (Black exd4 + White cxd4: d4 has White pawn before & after!)
    const fenRecap = 'rnbqkbnr/ppp2ppp/8/4p3/3P4/2P5/PP2PPPP/RNBQKBNR b KQkq - 0 3';
    const exd4 = resolveUciMove(fenRecap, 'e5d4')!;
    const recapDiffs = new Array<number>(64).fill(0.02);
    recapDiffs[squareToIndex('e5')] = 0.72;
    recapDiffs[squareToIndex('c3')] = 0.75;
    recapDiffs[squareToIndex('d4')] = 0.04; // White pawn replaced White pawn -> unchanged!
    const resRecap = resolveOpponentVlmDisambiguation({
      verdict: 'matched_opponent_and_player_move',
      confidence: 0.94,
      detectedUci: 'c3d4',
      opponentMove: exd4,
      diffScores: recapDiffs,
      perspectiveBleedDir: null,
    });
    expect(resRecap.action).toBe('confirm_opponent_and_pending_send');
    expect(resRecap.replyMove?.uci).toBe('c3d4');

    // Quiet glare frame (no real board movement) must reject quietly without nagging mismatch
    const glareOnlyDiffs = new Array<number>(64).fill(0.02);
    glareOnlyDiffs[squareToIndex('b1')] = 0.24;
    expect(
      resolveOpponentVlmDisambiguation({
        verdict: 'matched_opponent_move',
        confidence: 0.85,
        detectedUci: 'e7e6',
        opponentMove: e7e6,
        diffScores: glareOnlyDiffs,
        perspectiveBleedDir: [-1, 0],
      }).action
    ).toBe('reject_unchanged');
  });

  it('computes exposure-invariant board-cropped fingerprints that ignore background motion and exposure drift', () => {
    const rendered = renderSyntheticChessboardFrame(STARTING_FEN, { width: 200, height: 200 });
    const base = rendered.imageData;
    const corners = rendered.corners;
    const rect = computeBoardCropRect(corners, 0.02);

    // 1. Shift global brightness by +24 inside the board (auto-exposure drift) + alter outer table border
    const drifted = {
      width: base.width,
      height: base.height,
      data: new Uint8ClampedArray(base.data),
    };
    for (let y = 0; y < base.height; y++) {
      for (let x = 0; x < base.width; x++) {
        const idx = (y * base.width + x) * 4;
        const nx = x / base.width;
        const ny = y / base.height;
        const outsideBoard = nx < rect.x0 || nx > rect.x1 || ny < rect.y0 || ny > rect.y1;
        if (outsideBoard) {
          drifted.data[idx] = 20;
          drifted.data[idx + 1] = 20;
          drifted.data[idx + 2] = 20;
        } else {
          drifted.data[idx] = Math.min(255, drifted.data[idx] + 24);
          drifted.data[idx + 1] = Math.min(255, drifted.data[idx + 1] + 24);
          drifted.data[idx + 2] = Math.min(255, drifted.data[idx + 2] + 24);
        }
      }
    }

    // Raw full-frame fingerprint spikes > 0.05 on exposure + background shift,
    // while mean-centered board fingerprint stays near zero (< 0.01)!
    const rawDiff = computeFingerprintDiff(
      computeFrameFingerprint(base),
      computeFrameFingerprint(drifted)
    );
    const boardDiff = computeFingerprintDiff(
      computeBoardFingerprint(base, corners),
      computeBoardFingerprint(drifted, corners)
    );
    expect(rawDiff).toBeGreaterThan(0.05);
    expect(boardDiff).toBeLessThan(0.01);

    // 2. Placing a dark piece inside the board ROI produces a clear board fingerprint delta
    const pieceMoved = {
      width: base.width,
      height: base.height,
      data: new Uint8ClampedArray(base.data),
    };
    for (let y = 80; y < 120; y++) {
      for (let x = 80; x < 120; x++) {
        const idx = (y * base.width + x) * 4;
        pieceMoved.data[idx] = 15;
        pieceMoved.data[idx + 1] = 15;
        pieceMoved.data[idx + 2] = 15;
      }
    }
    const moveDiff = computeFingerprintDiff(
      computeBoardFingerprint(base, corners),
      computeBoardFingerprint(pieceMoved, corners)
    );
    expect(moveDiff).toBeGreaterThan(0.025);
  });

  it('verifies starting board setup and generates natural spoken hints for misplaced or swapped pieces', () => {
    const startPlacement = STARTING_FEN.split(' ')[0];
    const e4Move = resolveUciMove(STARTING_FEN, 'e2e4')!;

    // 1. Exact starting position passes cleanly (even when playing Black with pending 1. e4)
    expect(evaluateStartBoardSetup(startPlacement, STARTING_FEN, e4Move)).toEqual({
      status: 'ok',
      hint: 'Board setup verified.',
      discrepancies: [],
      alreadyMoved: false,
      matchKind: 'matched_current',
      matchedMove: null,
    });

    // 2. Real session bug: two black pawns left out on d5 and e6 instead of d7 and e7
    const strayPawns = 'rnbqkbnr/ppp2ppp/4p3/3p4/8/8/PPPPPPPP/RNBQKBNR';
    const resStray = evaluateStartBoardSetup(strayPawns, STARTING_FEN, e4Move);
    expect(resStray.status).toBe('mismatch');
    expect(resStray.discrepancies).toHaveLength(4);
    expect(resStray.hint).toMatch(/Check board setup\./);
    expect(resStray.hint).toMatch(/Move black pawn from d5 to d7/i);
    expect(resStray.hint).toMatch(/Move black pawn from e6 to e7/i);

    // 2b. Pre-game regression: d2-d4 already on board before game starts MUST be rejected as mismatch
    const d4Placement = 'rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR';
    const resPreGameD4 = evaluateStartBoardSetup(d4Placement, STARTING_FEN, null, {
      allowAlreadyMoved: false,
    });
    expect(resPreGameD4.status).toBe('mismatch');
    expect(resPreGameD4.alreadyMoved).toBe(false);
    expect(resPreGameD4.discrepancies.length).toBeGreaterThanOrEqual(2);
    expect(resPreGameD4.hint).toMatch(/d4.*d2|d2.*d4/i);

    // 3. Real session test: white pawn on c3 instead of c2 + white f1/g1 bishop & knight swapped
    const swappedAndPawn = 'rnbqkbnr/pppppppp/8/8/8/2P5/PP1PPPPP/RNBQKNBR';
    const resSwap = evaluateStartBoardSetup(swappedAndPawn, STARTING_FEN, null);
    expect(resSwap.status).toBe('mismatch');
    expect(resSwap.hint).toMatch(/Move white pawn from c3 to c2/i);
    expect(resSwap.hint).toMatch(/Swap/i);

    // 4. 180-degree rotated starting board gives targeted rotation guidance
    const rotated = 'RNBKQBNR/PPPPPPPP/8/8/8/8/pppppppp/rnbkqbnr';
    const resRot = evaluateStartBoardSetup(rotated, STARTING_FEN, null);
    expect(resRot.status).toBe('mismatch');
    expect(resRot.hint).toMatch(/rotated 180 degrees/i);

    // 5. If player already played 1. e4 (as White) before setup check returned, expose matched_legal_move
    const afterE4 = e4Move.fenAfter.split(' ')[0];
    const resMoved = evaluateStartBoardSetup(afterE4, STARTING_FEN, null);
    expect(resMoved.status).toBe('ok');
    expect(resMoved.alreadyMoved).toBe(true);
    expect(resMoved.matchKind).toBe('matched_legal_move');
    expect(resMoved.matchedMove?.uci).toBe('e2e4');

    // 6. Playing Black with pending 1. e4: board showing 1. e4 reports matched_opponent_move,
    //    board showing 1. e4 c6 reports matched_opponent_and_player_move (c7c6), and wrong 1. d4 flags mismatch
    const resOppOnly = evaluateStartBoardSetup(afterE4, STARTING_FEN, e4Move);
    expect(resOppOnly.status).toBe('ok');
    expect(resOppOnly.alreadyMoved).toBe(true);
    expect(resOppOnly.matchKind).toBe('matched_opponent_move');
    expect(resOppOnly.matchedMove?.uci).toBe('e2e4');

    const c6Move = resolveUciMove(e4Move.fenAfter, 'c7c6')!;
    const afterE4C6 = c6Move.fenAfter.split(' ')[0];
    const resCombo = evaluateStartBoardSetup(afterE4C6, STARTING_FEN, e4Move);
    expect(resCombo.status).toBe('ok');
    expect(resCombo.alreadyMoved).toBe(true);
    expect(resCombo.matchKind).toBe('matched_opponent_and_player_move');
    expect(resCombo.matchedMove?.uci).toBe('c7c6');

    const d4Move = resolveUciMove(STARTING_FEN, 'd2d4')!;
    const resWrongOpp = evaluateStartBoardSetup(d4Move.fenAfter.split(' ')[0], STARTING_FEN, e4Move);
    expect(resWrongOpp.status).toBe('mismatch');
  });

  it('rescues a 1.5-square single-corner occlusion miss via projective edge-vector sweep', () => {
    const { imageData, corners: trueCorners } = renderSyntheticChessboardFrame(STARTING_FEN, {
      width: 320,
      height: 320,
    });

    // Pull a8 inward along rank/file edges by ~1.5 squares (simulating occluded far-corner miss)
    const spanX = trueCorners[1][0] - trueCorners[0][0];
    const spanY = trueCorners[3][1] - trueCorners[0][1];
    const badCorners: BoardCorners = [
      [trueCorners[0][0] + (1.5 / 8) * spanX, trueCorners[0][1] + (0.4 / 8) * spanY],
      [trueCorners[1][0], trueCorners[1][1]],
      [trueCorners[2][0], trueCorners[2][1]],
      [trueCorners[3][0], trueCorners[3][1]],
    ];

    const initialErr = computeMeanCornerShift(badCorners, trueCorners);
    const refined = refineBoardCornersLocally(imageData, badCorners);
    const finalErr = computeMeanCornerShift(refined.corners, trueCorners);

    expect(refined.improved).toBe(true);
    expect(refined.finalScore).toBeGreaterThan(0.55);
    expect(finalErr).toBeLessThan(initialErr * 0.35);
    expect(finalErr).toBeLessThan(0.015);
  });

  it('respects raised minFrameDiff after repeated unchanged verdicts to stop static-board spam', () => {
    const baseInput = {
      enabled: true,
      cameraActive: true,
      tabVisible: true,
      isBusy: false,
      isHandPresent: false,
      phase: 'YOUR_TURN',
      uncertainDurationMs: 2500,
      nowMs: 20_000,
      lastEscalatedAtMs: 10_000,
      cooldownMs: 8_000,
    };

    // Minor lighting wobble (0.022) passes default 0.015 threshold, but is blocked once backoff raises minFrameDiff to 0.045
    expect(
      shouldAutoEscalateToVlm({ ...baseInput, frameDiffSinceLastEscalation: 0.022 }).shouldRun
    ).toBe(true);
    expect(
      shouldAutoEscalateToVlm({
        ...baseInput,
        frameDiffSinceLastEscalation: 0.022,
        minFrameDiff: 0.045,
      })
    ).toEqual({ shouldRun: false, reason: 'same_frame' });

    // A genuine piece move (0.06) still escalates immediately even under backoff
    expect(
      shouldAutoEscalateToVlm({
        ...baseInput,
        frameDiffSinceLastEscalation: 0.06,
        minFrameDiff: 0.045,
      }).shouldRun
    ).toBe(true);
  });

  it('verifies starting board setup locally with MobileNetV4 probs and escalates with diagnostic reason on mismatch or missing model', () => {
    // Missing probs -> neural_not_ready
    const notReady = verifyBoardSetupLocally(null, STARTING_FEN);
    expect(notReady.passed).toBe(false);
    expect(notReady.reason).toBe('neural_not_ready');

    // Clean starting position probs (noiseLevel=0.06 -> 0.94 trueProb) -> passes immediately
    const startProbs = fenToSyntheticProbs(STARTING_FEN, 0.06);
    const ok = verifyBoardSetupLocally(startProbs, STARTING_FEN);
    expect(ok.passed).toBe(true);
    expect(ok.flaggedSquares).toEqual([]);
    expect(ok.meanConfidence).toBeGreaterThan(0.9);

    // Misplaced pawn (e2 -> e4) -> fails and names the flagged squares
    const e4Fen = resolveUciMove(STARTING_FEN, 'e2e4')!.fenAfter;
    const e4Probs = fenToSyntheticProbs(e4Fen, 0.06);
    const mismatch = verifyBoardSetupLocally(e4Probs, STARTING_FEN);
    expect(mismatch.passed).toBe(false);
    expect(mismatch.flaggedSquares).toContain('e2');
    expect(mismatch.flaggedSquares).toContain('e4');
    expect(mismatch.reason).toMatch(/neural_flagged_2_sq/);
  });

  it('breaks same_frame on a localized 2-square piece move (C8) and scopes to board corners when provided', () => {
    const f1 = renderSyntheticChessboardFrame(STARTING_FEN, { width: 240, height: 240 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const f2 = renderSyntheticChessboardFrame(e4.fenAfter, { width: 240, height: 240 });

    // Both uncropped and corner-scoped area-averaged fingerprints MUST exceed the 0.015 same_frame gate
    const fp1NoCorners = computeFrameFingerprint(f1.imageData);
    const fp2NoCorners = computeFrameFingerprint(f2.imageData);
    const diffNoCorners = computeFingerprintDiff(fp1NoCorners, fp2NoCorners);
    expect(diffNoCorners).toBeGreaterThanOrEqual(0.015);

    const fp1Board = computeFrameFingerprint(f1.imageData, 16, f1.corners);
    const fp2Board = computeFrameFingerprint(f2.imageData, 16, f1.corners);
    const diffBoard = computeFingerprintDiff(fp1Board, fp2Board);
    expect(diffBoard).toBeGreaterThanOrEqual(0.015);

    // Confirm this breaks same_frame in shouldAutoEscalateToVlm
    const gate = shouldAutoEscalateToVlm({
      enabled: true,
      cameraActive: true,
      tabVisible: true,
      isBusy: false,
      isHandPresent: false,
      phase: 'YOUR_TURN',
      uncertainDurationMs: 2000,
      nowMs: 30_000,
      lastEscalatedAtMs: 10_000,
      frameDiffSinceLastEscalation: diffBoard,
    });
    expect(gate.shouldRun).toBe(true);

    // Table clutter strictly outside calibrated board corners must NOT pollute corner-scoped fingerprint
    const cluttered = {
      width: f1.imageData.width,
      height: f1.imageData.height,
      data: new Uint8ClampedArray(f1.imageData.data),
    };
    for (let y = 0; y < 12; y++) {
      for (let x = 0; x < cluttered.width; x++) {
        const p = (y * cluttered.width + x) * 4;
        cluttered.data[p] = 255;
        cluttered.data[p + 1] = 255;
        cluttered.data[p + 2] = 255;
      }
    }
    const fpClutteredBoard = computeFrameFingerprint(cluttered, 16, f1.corners);
    expect(computeFingerprintDiff(fp1Board, fpClutteredBoard)).toBeLessThan(0.005);
  });

  it('checks BOTH diffScores and neural probs in hasObservationBoardChange so stale zeroed diffs never blind escalation (C9)', () => {
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const e4Probs = fenToSyntheticProbs(e4.fenAfter, 0.03);
    const zeroDiffs = new Array<number>(64).fill(0);

    // Zeroed/stale diffScores + moved neural probs -> MUST return true!
    expect(
      hasObservationBoardChange({ diffScores: zeroDiffs, probs: e4Probs }, STARTING_FEN)
    ).toBe(true);

    // Matching startProbs + zeroed diffScores -> still false
    const startProbs = fenToSyntheticProbs(STARTING_FEN, 0.03);
    expect(
      hasObservationBoardChange({ diffScores: zeroDiffs, probs: startProbs }, STARTING_FEN)
    ).toBe(false);
  });

  it('verifies en passant captured-pawn square in verifyVlmMoveAgainstLocalDiff (M11)', () => {
    // White pawn on e5 captures Black pawn on d5 en passant (e5d6)
    const epFen = 'rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3';
    const epMove = resolveUciMove(epFen, 'e5d6')!;
    expect(epMove.flags).toContain('e');
    expect(epMove.changedSquares).toHaveLength(3);

    // Missing diff on captured pawn square d5 -> rejected!
    const missingCaptured = new Array<number>(64).fill(0.02);
    missingCaptured[squareToIndex('e5')] = 0.65;
    missingCaptured[squareToIndex('d6')] = 0.58;
    const resRejected = verifyVlmMoveAgainstLocalDiff(epMove, missingCaptured, null);
    expect(resRejected.supported).toBe(false);
    expect(resRejected.reason).toBe('en_passant_captured_unchanged');

    // Diff on d5 >= 0.16 -> accepted!
    const validEp = [...missingCaptured];
    validEp[squareToIndex('d5')] = 0.42;
    expect(verifyVlmMoveAgainstLocalDiff(epMove, validEp, null).supported).toBe(true);

    // Oblique bleed support for low-contrast d5 (d5=0.10, bleed neighbor c5=0.35 with bleedDir=[-1, 0]) -> accepted!
    const bleedEp = [...missingCaptured];
    bleedEp[squareToIndex('d5')] = 0.1;
    bleedEp[squareToIndex('c5')] = 0.35;
    expect(verifyVlmMoveAgainstLocalDiff(epMove, bleedEp, [-1, 0]).supported).toBe(true);
  });

  it('enforces fetch timeouts, malformed JSON guards, and App Check header merging in vision proxy client (Item 1, H9)', async () => {
    // Firebase App Check gracefully returns {} in non-browser/unconfigured test environments
    await expect(getAppCheckTokenHeader()).resolves.toEqual({});

    // Malformed JSON guarded in both health check and requestVisionProxy
    const badJsonFetch = (async () =>
      new Response('{not-valid-json', {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })) as unknown as typeof fetch;

    const badHealth = await checkVisionProxyHealth('/api/vision', badJsonFetch);
    expect(badHealth.available).toBe(false);
    expect(badHealth.error).toMatch(/malformed JSON/i);

    await expect(
      requestVisionProxy(
        { mode: 'calibrate', imageBase64: 'data:image/jpeg;base64,AAAA' },
        { fetchFn: badJsonFetch }
      )
    ).rejects.toThrow(/malformed JSON/i);

    // Timeout enforcement aborts hanging fetch cleanly
    const hangingFetch = ((_url: RequestInfo | URL, init?: RequestInit) =>
      new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          reject(init.signal?.reason ?? new Error('Aborted'));
        });
      })) as unknown as typeof fetch;

    const timedOutHealth = await checkVisionProxyHealth('/api/vision', hangingFetch, {
      timeoutMs: 30,
    });
    expect(timedOutHealth.available).toBe(false);
    expect(timedOutHealth.error).toMatch(/timed out/i);

    await expect(
      requestVisionProxy(
        { mode: 'calibrate', imageBase64: 'data:image/jpeg;base64,AAAA' },
        { fetchFn: hangingFetch, timeoutMs: 30 }
      )
    ).rejects.toThrow(/timed out/i);

    // Caller-supplied X-Firebase-AppCheck header is merged & preserved on POST
    let capturedHeaders: Record<string, string> = {};
    const captureHeaderFetch = (async (_url: RequestInfo | URL, init?: RequestInit) => {
      capturedHeaders = (init?.headers as Record<string, string>) ?? {};
      return new Response(
        JSON.stringify({
          ok: true,
          mode: 'calibrate',
          model: 'google/gemini-4-hydrogen',
          boardVisible: true,
          handPresent: false,
          orientation: 'white',
          corners: null,
          fenPlacement: null,
          matchesExpected: null,
          discrepancies: [],
          suggestedHint: null,
          confidence: 0.9,
          issues: [],
          latencyMs: 100,
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }) as unknown as typeof fetch;

    await requestVisionProxy(
      { mode: 'calibrate', imageBase64: 'data:image/jpeg;base64,AAAA' },
      {
        fetchFn: captureHeaderFetch,
        headers: { 'X-Firebase-AppCheck': 'test-token-123' },
      }
    );
    expect(capturedHeaders['X-Firebase-AppCheck']).toBe('test-token-123');
    expect(capturedHeaders['Content-Type']).toBe('application/json');
  });

  it('guards opponent-only VLM confirmation with needs_resync when unexplained extra board changes exist', () => {
    const preNc6Fen = 'rnbb1rk1/pp3pp1/7p/2P5/2p5/4PN2/PP3PPP/R4RK1 b - - 1 13';
    const nc6 = resolveUciMove(preNc6Fen, 'b8c6')!;

    // 1. Clean opponent move (plus 1-step oblique bleed neighbor) -> no extra change -> confirm_opponent
    const cleanOppDiffs = new Array<number>(64).fill(0.02);
    cleanOppDiffs[squareToIndex('b8')] = 0.55;
    cleanOppDiffs[squareToIndex('c6')] = 0.62;
    cleanOppDiffs[squareToIndex('b6')] = 0.38; // 1-step bleed from c6 with dir [-1, 0]
    expect(hasUnexplainedExtraBoardChange(nc6, cleanOppDiffs, [-1, 0])).toBe(false);
    expect(
      resolveOpponentVlmDisambiguation({
        verdict: 'matched_opponent_move',
        confidence: 0.98,
        detectedUci: 'b8c6',
        opponentMove: nc6,
        diffScores: cleanOppDiffs,
        perspectiveBleedDir: [-1, 0],
      }).action
    ).toBe('confirm_opponent');

    // 2. Global mild lighting drift across >=12 squares -> ignored, still confirms cleanly
    const lightingDriftDiffs = new Array<number>(64).fill(0.28);
    lightingDriftDiffs[squareToIndex('b8')] = 0.52;
    lightingDriftDiffs[squareToIndex('c6')] = 0.51;
    expect(hasUnexplainedExtraBoardChange(nc6, lightingDriftDiffs, [-1, 0])).toBe(false);

    // 3. Combo move (Nb8-c6 + Ra1-c1) where VLM missed the White rook move and returned matched_opponent_move:
    //    must return needs_resync instead of poisoning the BEFORE reference frame!
    const comboDiffs = new Array<number>(64).fill(0.02);
    comboDiffs[squareToIndex('b8')] = 0.45;
    comboDiffs[squareToIndex('c6')] = 0.72;
    comboDiffs[squareToIndex('a1')] = 0.48;
    comboDiffs[squareToIndex('c1')] = 0.66;
    comboDiffs[squareToIndex('b1')] = 0.42;
    expect(hasUnexplainedExtraBoardChange(nc6, comboDiffs, [-1, 0])).toBe(true);
    const decision = resolveOpponentVlmDisambiguation({
      verdict: 'matched_opponent_move',
      confidence: 0.98,
      detectedUci: 'b8c6',
      opponentMove: nc6,
      diffScores: comboDiffs,
      perspectiveBleedDir: [-1, 0],
    });
    expect(decision.action).toBe('needs_resync');
    expect(decision.reason).toBe('opponent_supported_extra_board_change');

    // 4. When VLM properly detects the combo move (matched_opponent_and_player_move: a1c1),
    //    it still confirms both immediately via confirm_opponent_and_pending_send.
    const comboDetected = resolveOpponentVlmDisambiguation({
      verdict: 'matched_opponent_and_player_move',
      confidence: 0.95,
      detectedUci: 'a1c1',
      opponentMove: nc6,
      diffScores: comboDiffs,
      perspectiveBleedDir: [-1, 0],
    });
    expect(comboDetected.action).toBe('confirm_opponent_and_pending_send');
    expect(comboDetected.replyMove?.uci).toBe('a1c1');
  });

  it('routes diff-flat neural disagreements to full-board resync instead of looping disambiguate', () => {
    const expectedFen = 'r1bb1rk1/pp3pp1/2n4p/2P5/2p5/4PN2/PP3PPP/R4RK1 w - - 2 14';
    const rc1 = resolveUciMove(expectedFen, 'a1c1')!;
    const flatDiffs = new Array<number>(64).fill(0.01);
    const activeDiffs = new Array<number>(64).fill(0.01);
    activeDiffs[squareToIndex('a1')] = 0.55;
    activeDiffs[squareToIndex('c1')] = 0.68;

    const matchingProbs = fenToSyntheticProbs(expectedFen, 0.04);
    const rc1Probs = fenToSyntheticProbs(rc1.fenAfter, 0.04);

    // Flat diff + neural sees Rc1 (poisoned BEFORE reference!) -> must choose 'resync'
    expect(hasNeuralBoardDisagreement(rc1Probs, expectedFen)).toBe(true);
    expect(
      chooseVlmEscalationMode({ diffScores: flatDiffs, probs: rc1Probs }, expectedFen)
    ).toBe('resync');

    // Active diff + neural sees Rc1 (normal move with clean BEFORE) -> fast 'disambiguate'
    expect(
      chooseVlmEscalationMode({ diffScores: activeDiffs, probs: rc1Probs }, expectedFen)
    ).toBe('disambiguate');

    // Flat diff + neural agrees with expectedFen -> 'disambiguate'
    expect(hasNeuralBoardDisagreement(matchingProbs, expectedFen)).toBe(false);
    expect(
      chooseVlmEscalationMode({ diffScores: flatDiffs, probs: matchingProbs }, expectedFen)
    ).toBe('disambiguate');

    // Classical-Diff-only (no probs) -> 'disambiguate'
    expect(chooseVlmEscalationMode({ diffScores: flatDiffs }, expectedFen)).toBe('disambiguate');

    // Single-square oblique neural occlusion glitch (1 square disagrees, 63 squares match)
    // must NOT trigger a 15s full-board resync on an untouched board!
    const singleGlitchProbs = matchingProbs.map((row) => [...row]);
    singleGlitchProbs[squareToIndex('a8')] = new Array<number>(13).fill(0.01);
    singleGlitchProbs[squareToIndex('a8')][0] = 0.88; // Empty instead of bR on a8 only
    expect(hasNeuralBoardDisagreement(singleGlitchProbs, expectedFen)).toBe(false);
    expect(
      chooseVlmEscalationMode({ diffScores: flatDiffs, probs: singleGlitchProbs }, expectedFen)
    ).toBe('disambiguate');
  });

  it('blocks phantom combo moves via neural Empty veto and poisoned-BEFORE extra diff check (Bc4/c6/Bb3 incident)', () => {
    const fenAfterBc4 = 'r1bqk2r/ppp1ppn1/7p/1N1n4/2B3p1/4P3/PP1N1PPP/R2QK2R b KQkq - 0 13';
    const oppC6 = resolveUciMove(fenAfterBc4, 'c7c6')!;

    // Poisoned BEFORE (still had bishop on f1 & black pawn on c4) caused diffs on c7, c6, c4, b4, f1,
    // plus faint 0.19 shadow on b3 while b3 is actually EMPTY and c4 still holds the white bishop.
    const poisonedDiffs = new Array<number>(64).fill(0.02);
    poisonedDiffs[squareToIndex('c7')] = 0.55;
    poisonedDiffs[squareToIndex('c6')] = 0.68;
    poisonedDiffs[squareToIndex('c4')] = 0.72;
    poisonedDiffs[squareToIndex('b4')] = 0.61;
    poisonedDiffs[squareToIndex('f1')] = 0.74;
    poisonedDiffs[squareToIndex('b3')] = 0.19;

    // 1. Even WITHOUT neural probs, unexplained diff on f1 outside [c7c6, c4b3] forces needs_resync
    //    instead of blindly submitting phantom Bb3!
    const noProbsRes = resolveOpponentVlmDisambiguation({
      verdict: 'matched_opponent_and_player_move',
      confidence: 0.98,
      detectedUci: 'c4b3',
      opponentMove: oppC6,
      diffScores: poisonedDiffs,
      perspectiveBleedDir: [-1, 0],
    });
    expect(noProbsRes.action).toBe('needs_resync');
    expect(noProbsRes.reason).toBe('combo_extra_board_change');

    // 2. WITH neural probs matching actual board (after c7c6: c4=wB, b3=Empty), verifyVlmMoveAgainstLocalDiff
    //    directly vetoes c4b3 via origin_occupied_neural (and if c4 vacated to another square while b3 stays empty,
    //    vetoes via destination_empty_neural)!
    const actualAfterC6Probs = fenToSyntheticProbs(oppC6.fenAfter, 0.05);
    const bb3Move = resolveUciMove(oppC6.fenAfter, 'c4b3')!;
    const bb3Check = verifyVlmMoveAgainstLocalDiff(bb3Move, poisonedDiffs, [-1, 0], {
      probs: actualAfterC6Probs,
    });
    expect(bb3Check.supported).toBe(false);
    expect(bb3Check.reason).toBe('origin_occupied_neural');

    const be2Move = resolveUciMove(oppC6.fenAfter, 'c4e2')!;
    const afterBe2Probs = fenToSyntheticProbs(be2Move.fenAfter, 0.05);
    const bb3DestEmpty = verifyVlmMoveAgainstLocalDiff(bb3Move, poisonedDiffs, [-1, 0], {
      probs: afterBe2Probs,
    });
    expect(bb3DestEmpty.supported).toBe(false);
    expect(bb3DestEmpty.reason).toBe('destination_empty_neural');

    // 2b. On a completely untouched board awaiting a non-capture opponent move (c7c6),
    //     origin_occupied_neural MUST fire before destination_empty_neural so a false VLM
    //     matched_opponent_move returns quiet reject_unchanged instead of nagging MISMATCH!
    const untouchedDiffs = new Array<number>(64).fill(0.01);
    const untouchedProbs = fenToSyntheticProbs(fenAfterBc4, 0.05);
    const untouchedDecision = resolveOpponentVlmDisambiguation({
      verdict: 'matched_opponent_move',
      confidence: 0.92,
      detectedUci: 'c7c6',
      opponentMove: oppC6,
      diffScores: untouchedDiffs,
      perspectiveBleedDir: [-1, 0],
      probs: untouchedProbs,
    });
    expect(untouchedDecision.action).toBe('reject_unchanged');
    expect(untouchedDecision.reason).toBe('opponent_origin_occupied_neural_quiet');

    // 3. Clean opponent move Nxg7 (f5g7) with 2-step oblique bleed (f7, e7) + mild shadow noise (e8, e3)
    //    when neural probs confirm every square outside Nxg7 matches post-Nxg7 FEN -> confirms immediately!
    const fenBeforeNxg7 = 'r1bqk2r/ppp1ppB1/7p/1N1n1n2/2p3p1/4P3/PP1N1PPP/R2QKB1R b KQkq - 0 12';
    const nxg7 = resolveUciMove(fenBeforeNxg7, 'f5g7')!;
    const nxg7Diffs = new Array<number>(64).fill(0.02);
    nxg7Diffs[squareToIndex('f5')] = 0.78;
    nxg7Diffs[squareToIndex('g7')] = 0.65;
    nxg7Diffs[squareToIndex('f7')] = 0.42; // 1-step oblique bleed
    nxg7Diffs[squareToIndex('e7')] = 0.36; // 2-step oblique bleed of tall knight on g7
    nxg7Diffs[squareToIndex('e8')] = 0.38; // mild rim shadow
    nxg7Diffs[squareToIndex('e3')] = 0.29; // mild shadow
    const nxg7Probs = fenToSyntheticProbs(nxg7.fenAfter, 0.05);
    const nxg7Decision = resolveOpponentVlmDisambiguation({
      verdict: 'matched_opponent_move',
      confidence: 0.98,
      detectedUci: 'f5g7',
      opponentMove: nxg7,
      diffScores: nxg7Diffs,
      perspectiveBleedDir: [-1, 0],
      probs: nxg7Probs,
    });
    expect(nxg7Decision.action).toBe('confirm_opponent');
  });

  it('uses area-averaged board fingerprints so isolated 1px edge noise stays below same_frame threshold', () => {
    const rendered = renderSyntheticChessboardFrame(STARTING_FEN, { width: 240, height: 240 });
    const base = rendered.imageData;
    const noisy = {
      width: base.width,
      height: base.height,
      data: new Uint8ClampedArray(base.data),
    };
    // Perturb 4 isolated single pixels inside the board (simulating 1px edge/compression jitter)
    for (const [px, py] of [
      [60, 60],
      [110, 90],
      [140, 130],
      [180, 170],
    ]) {
      const idx = (py * base.width + px) * 4;
      noisy.data[idx] = 255 - noisy.data[idx];
      noisy.data[idx + 1] = 255 - noisy.data[idx + 1];
      noisy.data[idx + 2] = 255 - noisy.data[idx + 2];
    }
    const diff = computeFingerprintDiff(
      computeBoardFingerprint(base, rendered.corners),
      computeBoardFingerprint(noisy, rendered.corners)
    );
    expect(diff).toBeLessThan(0.015);
  });

  it('computes perspectiveLeanAxis across all 5 axes and invalid inputs', () => {
    // 1_to_8: bottom edge (a1..h1) wider than top edge (a8..h8) -> pieces lean toward rank 8
    expect(
      computePerspectiveLeanAxis(
        [
          [0.25, 0.15],
          [0.75, 0.15],
          [0.9, 0.85],
          [0.1, 0.85],
        ],
        1000,
        1000
      )
    ).toBe('1_to_8');

    // 8_to_1: top rank 8 edge wider than bottom rank 1 edge -> pieces lean toward rank 1
    expect(
      computePerspectiveLeanAxis(
        [
          [0.1, 0.15],
          [0.9, 0.15],
          [0.75, 0.85],
          [0.25, 0.85],
        ],
        1000,
        1000
      )
    ).toBe('8_to_1');

    // h_to_a: h-file edge longer than a-file edge
    expect(
      computePerspectiveLeanAxis(
        [
          [0.15, 0.25],
          [0.85, 0.1],
          [0.85, 0.9],
          [0.15, 0.75],
        ],
        1000,
        1000
      )
    ).toBe('h_to_a');

    // a_to_h: a-file edge longer than h-file edge
    expect(
      computePerspectiveLeanAxis(
        [
          [0.15, 0.1],
          [0.85, 0.25],
          [0.85, 0.75],
          [0.15, 0.9],
        ],
        1000,
        1000
      )
    ).toBe('a_to_h');

    // overhead: roughly symmetric opposite edges (< 1.12x ratio)
    expect(
      computePerspectiveLeanAxis(
        [
          [0.15, 0.15],
          [0.85, 0.15],
          [0.85, 0.85],
          [0.15, 0.85],
        ],
        1000,
        1000
      )
    ).toBe('overhead');

    // Invalid corners or zero dimensions -> undefined
    expect(computePerspectiveLeanAxis(null, 1000, 1000)).toBeUndefined();
    expect(
      computePerspectiveLeanAxis(
        [
          [0.1, 0.1],
          [0.2, 0.2],
          [0.3, 0.3],
          [0.4, 0.4],
        ],
        1000,
        1000
      )
    ).toBeUndefined();
    expect(
      computePerspectiveLeanAxis(
        [
          [0.1, 0.1],
          [0.9, 0.1],
          [0.9, 0.9],
          [0.1, 0.9],
        ],
        0,
        1000
      )
    ).toBeUndefined();
  });

  it('computes orientation-matched 2D DiagramGridLayout across all 4 rotated board orientations', () => {
    // 1. White at bottom (upright 0 deg)
    const whiteBottom = computeDiagramGridLayout(
      [
        [0.1, 0.1],
        [0.9, 0.1],
        [0.9, 0.9],
        [0.1, 0.9],
      ],
      1000,
      1000
    );
    expect(whiteBottom.layoutKey).toBe('ranks_8_to_1_files_a_to_h');
    expect(whiteBottom.squareAt(0, 0)).toBe('a8');
    expect(whiteBottom.squareAt(7, 7)).toBe('h1');
    expect(whiteBottom.isDarkSquare(0, 0)).toBe(false); // a8 light
    expect(whiteBottom.isDarkSquare(7, 0)).toBe(true); // a1 dark
    expect(whiteBottom.isDarkSquare(7, 7)).toBe(false); // h1 light
    expect(whiteBottom.isDarkSquare(0, 7)).toBe(true); // h8 dark

    // 2. Black at bottom (180 deg clockwise)
    const blackBottom = computeDiagramGridLayout(
      [
        [0.9, 0.9],
        [0.1, 0.9],
        [0.1, 0.1],
        [0.9, 0.1],
      ],
      1000,
      1000
    );
    expect(blackBottom.layoutKey).toBe('ranks_1_to_8_files_h_to_a');
    expect(blackBottom.squareAt(0, 0)).toBe('h1');
    expect(blackBottom.squareAt(7, 7)).toBe('a8');
    expect(blackBottom.isDarkSquare(0, 0)).toBe(false); // h1 light
    expect(blackBottom.isDarkSquare(7, 7)).toBe(false); // a8 light
    expect(blackBottom.isDarkSquare(0, 7)).toBe(true); // a1 dark

    // 3. White on left (rotated 90 deg on wide landscape frame: a8 top-right, h8 bottom-right, h1 bottom-left, a1 top-left)
    const whiteLeft = computeDiagramGridLayout(
      [
        [0.85, 0.1],
        [0.85, 0.9],
        [0.15, 0.9],
        [0.15, 0.1],
      ],
      1000,
      600
    );
    expect(whiteLeft.layoutKey).toBe('files_a_to_h_ranks_1_to_8');
    expect(whiteLeft.squareAt(0, 0)).toBe('a1');
    expect(whiteLeft.squareAt(7, 7)).toBe('h8');
    expect(whiteLeft.isDarkSquare(0, 0)).toBe(true); // a1 dark
    expect(whiteLeft.isDarkSquare(7, 0)).toBe(false); // h1 light

    // 4. White on right (rotated 270 deg on wide landscape frame: a8 bottom-left, h8 top-left, h1 top-right, a1 bottom-right)
    const whiteRight = computeDiagramGridLayout(
      [
        [0.15, 0.9],
        [0.15, 0.1],
        [0.85, 0.1],
        [0.85, 0.9],
      ],
      1000,
      600
    );
    expect(whiteRight.layoutKey).toBe('files_h_to_a_ranks_8_to_1');
    expect(whiteRight.squareAt(0, 0)).toBe('h8');
    expect(whiteRight.squareAt(7, 7)).toBe('a1');
    expect(whiteRight.isDarkSquare(0, 0)).toBe(true); // h8 dark
    expect(whiteRight.isDarkSquare(7, 0)).toBe(false); // a8 light
  });

  it('enforces physical piece conservation and catches phantom double-counts like Qh6 + extra pe7', () => {
    const expFen = 'r2q1rk1/pp1pbppp/2p2n2/8/3P4/3B1N2/PPPQ1PPP/R4RK1 w - - 0 12';
    // Regression (abb31639): White played Qh6 (Qd2->h6), and VLM double-counted leaning Be7 on d7 + phantom pe7
    const phantomExtraPawn = 'r2qb1k1/pp1ppppp/2p2n1Q/8/3P4/3B1N2/PPP2PPP/R4RK1';
    expect(checkVlmPieceConservation(expFen, phantomExtraPawn)).toEqual(
      expect.objectContaining({
        valid: false,
      })
    );

    const cmp = compareVlmPlacementWithGame(phantomExtraPawn, expFen);
    expect(cmp.kind).toBe('mismatch');
    expect(cmp.conservationViolation).toBeTruthy();

    // Valid legal capture (fewer pieces) -> valid conservation
    const validCapturePlacement = 'r2q1rk1/pp1pbppp/2p2B2/8/3P4/5N2/PPPQ1PPP/R4RK1';
    expect(checkVlmPieceConservation(expFen, validCapturePlacement)).toEqual({
      valid: true,
      reason: null,
    });

    // Valid pawn promotion (-1 wP, +1 wQ) -> valid conservation
    const beforePromo = '4k3/P7/8/8/8/8/8/4K3 w - - 0 1';
    const afterPromo = 'Q3k3/8/8/8/8/8/8/4K3';
    expect(checkVlmPieceConservation(beforePromo, afterPromo)).toEqual({
      valid: true,
      reason: null,
    });

    // Impossible extra queen without pawn drop -> invalid conservation
    const extraQueenNoDrop = 'Q3k3/P7/8/8/8/8/8/4K3';
    expect(checkVlmPieceConservation(beforePromo, extraQueenNoDrop).valid).toBe(false);

    // Missing or duplicate king -> invalid conservation
    const missingKing = '4k3/P7/8/8/8/8/8/8';
    expect(checkVlmPieceConservation(beforePromo, missingKing).valid).toBe(false);
  });

  it('tracks severeMismatchCount and severeDiscrepancies in verifyBoardSetupLocally', () => {
    // Clean starting board -> 0 severe mismatches
    const startProbs = fenToSyntheticProbs(STARTING_FEN, 0.02);
    const cleanRes = verifyBoardSetupLocally(startProbs, STARTING_FEN);
    expect(cleanRes.passed).toBe(true);
    expect(cleanRes.severeMismatchCount).toBe(0);
    expect(cleanRes.severeDiscrepancies).toEqual([]);

    // Unreset board differing sharply on 6+ squares -> severeMismatchCount >= 6
    const midGameFen = 'r2q1rk1/pp1n1ppp/2pNpn2/6B1/3P4/3Q1N2/PPP2PPP/R4RK1 b - - 0 12';
    const unresetRes = verifyBoardSetupLocally(fenToSyntheticProbs(midGameFen, 0.02), STARTING_FEN);
    expect(unresetRes.passed).toBe(false);
    expect(unresetRes.severeMismatchCount).toBeGreaterThanOrEqual(6);
    expect(unresetRes.severeDiscrepancies.length).toBe(unresetRes.severeMismatchCount);

    // Mild low-confidence square (expectedProb = 0.40, topProb = 0.55) is flagged but NOT counted as severe
    const mildProbs = fenToSyntheticProbs(STARTING_FEN, 0.02);
    const e2Idx = squareToIndex('e2');
    const e2Row = new Array<number>(13).fill(0.005);
    e2Row[1] = 0.4; // expected wP still high enough not to be < 0.15
    e2Row[0] = 0.55; // top Empty below 0.72 threshold
    mildProbs[e2Idx] = e2Row;
    const mildRes = verifyBoardSetupLocally(mildProbs, STARTING_FEN);
    expect(mildRes.passed).toBe(false);
    expect(mildRes.flaggedSquares).toContain('e2');
    expect(mildRes.severeMismatchCount).toBe(0);
    expect(mildRes.severeDiscrepancies).toEqual([]);
  });

  it('uses rotated pixel space in computeDiagramGridLayout on 16:9 angled frames and marks impossible reads unreadable in evaluateStartBoardSetup', () => {
    // On a 1280x720 16:9 frame, a 38 deg rotated square has a->h pixel delta [315.2, 246.3]
    // (horizontal dominates in pixels, even though normalized y delta 246/720 > x delta 315/1280).
    const cx = 640;
    const cy = 360;
    const half = 200;
    const rad = (38 * Math.PI) / 180;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    const rotPt = (dx: number, dy: number): [number, number] => [
      (cx + dx * c - dy * s) / 1280,
      (cy + dx * s + dy * c) / 720,
    ];
    const angled16x9: BoardCorners = [
      rotPt(-half, -half), // a8
      rotPt(half, -half), // h8
      rotPt(half, half), // h1
      rotPt(-half, half), // a1
    ];
    const layout16x9 = computeDiagramGridLayout(angled16x9, 1280, 720);
    expect(layout16x9.layoutKey).toBe('ranks_8_to_1_files_a_to_h');

    // Impossible extra white rook on e4 -> evaluateStartBoardSetup returns unreadable instead of blocking setup
    const impossibleStart = 'rnbqkbnr/pppppppp/8/8/4R3/8/PPPPPPPP/RNBQKBNR';
    const setupEval = evaluateStartBoardSetup(impossibleStart, STARTING_FEN, null, {
      allowAlreadyMoved: false,
    });
    expect(setupEval.status).toBe('unreadable');
    expect(setupEval.conservationViolation).toBeTruthy();
  });

  it('detects foreground occlusion behind taller pieces and avoids false vetoes or raw wP/bP mismatch codes (move-4 regression)', () => {
    const preDxc4Fen = 'rnbqk1nr/ppp2ppp/4p3/3p4/1bPP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 3 4';
    const dxc4 = resolveUciMove(preDxc4Fen, 'd5c4')!;
    const postDxc4Fen = dxc4.fenAfter;
    const e4Reply = resolveUciMove(postDxc4Fen, 'e2e4')!;

    // 1. isSquareOccludedByTallerPiece: bP on c4 is directly behind wN on c3 along [0, -1]
    expect(isSquareOccludedByTallerPiece(postDxc4Fen, 'c4', [0, -1])).toBe(true);
    // Pawn behind same-height pawn (d5 behind d4) is NOT occluded by a strictly taller piece
    expect(isSquareOccludedByTallerPiece(preDxc4Fen, 'd5', [0, -1])).toBe(false);
    // Unobstructed square (e6 with empty e5) is NOT occluded
    expect(isSquareOccludedByTallerPiece(postDxc4Fen, 'e6', [0, -1])).toBe(false);
    // Top-down camera (bleedDir = null) reports no foreground occlusion
    expect(isSquareOccludedByTallerPiece(postDxc4Fen, 'c4', null)).toBe(false);

    // 2. verifyVlmMoveAgainstLocalDiff: accepts 4...dxc4 when d5 clearly vacated and c4 is hidden behind Nc3
    const scoresDxc4Occluded = new Array<number>(64).fill(0.02);
    scoresDxc4Occluded[squareToIndex('d5')] = 0.65;
    scoresDxc4Occluded[squareToIndex('c4')] = 0.04; // hidden behind Nc3
    const probsDxc4Occluded = fenToSyntheticProbs(postDxc4Fen, 0.02);
    probsDxc4Occluded[squareToIndex('c4')] = new Array<number>(13).fill(0.005);
    probsDxc4Occluded[squareToIndex('c4')][0] = 0.94; // neural reads Empty behind Nc3

    expect(
      verifyVlmMoveAgainstLocalDiff(dxc4, scoresDxc4Occluded, [0, -1], {
        probs: probsDxc4Occluded,
      }).supported
    ).toBe(true);

    // Still rejects when origin did NOT strongly vacate (< 0.28)
    const weakOriginScores = [...scoresDxc4Occluded];
    weakOriginScores[squareToIndex('d5')] = 0.14;
    expect(
      verifyVlmMoveAgainstLocalDiff(dxc4, weakOriginScores, [0, -1], {
        probs: probsDxc4Occluded,
      }).supported
    ).toBe(false);

    // Still rejects when bleedDir is null (unoccluded camera)
    expect(
      verifyVlmMoveAgainstLocalDiff(dxc4, scoresDxc4Occluded, null, {
        probs: probsDxc4Occluded,
      }).supported
    ).toBe(false);

    // 3. doesObservationShowExtraChangeBeyondOpponent: true when 5.e4 already played, false when only dxc4
    const probsAfterCombo = fenToSyntheticProbs(e4Reply.fenAfter, 0.02);
    probsAfterCombo[squareToIndex('c4')] = probsDxc4Occluded[squareToIndex('c4')];
    const scoresCombo = [...scoresDxc4Occluded];
    scoresCombo[squareToIndex('e2')] = 0.78;
    scoresCombo[squareToIndex('e4')] = 0.74;

    expect(
      doesObservationShowExtraChangeBeyondOpponent(
        {
          diffScores: scoresCombo,
          probs: probsAfterCombo,
          perspectiveBleedDir: [0, -1],
        },
        dxc4
      )
    ).toBe(true);

    expect(
      doesObservationShowExtraChangeBeyondOpponent(
        {
          diffScores: scoresDxc4Occluded,
          probs: probsDxc4Occluded,
          perspectiveBleedDir: [0, -1],
        },
        dxc4
      )
    ).toBe(false);

    // 4. compareVlmPlacementWithGame on exact move-4 resync placement (e4 played, c4 occluded behind Nc3)
    const observedMove4 = 'rnbqk1nr/ppp2ppp/4p3/8/1b1PP3/2N2N2/PP3PPP/R1BQKB1R';

    // With perspectiveBleedDir [0, -1]: matches 5.e4 cleanly in YOUR_TURN and in combo mode!
    const cmpYourTurn = compareVlmPlacementWithGame(observedMove4, postDxc4Fen, null, {
      perspectiveBleedDir: [0, -1],
    });
    expect(cmpYourTurn.kind).toBe('matched_legal_move');
    expect(cmpYourTurn.matchedLegalMove?.uci).toBe('e2e4');

    const cmpCombo = compareVlmPlacementWithGame(observedMove4, preDxc4Fen, dxc4, {
      perspectiveBleedDir: [0, -1],
    });
    expect(cmpCombo.kind).toBe('matched_opponent_and_player_move');
    expect(cmpCombo.matchedLegalMove?.uci).toBe('e2e4');

    // Quiet post-dxc4 board with only occluded c4 missing -> matched_current
    const observedQuietOccluded = 'rnbqk1nr/ppp2ppp/4p3/8/1b1P4/2N2N2/PP2PPPP/R1BQKB1R';
    const cmpQuiet = compareVlmPlacementWithGame(observedQuietOccluded, postDxc4Fen, null, {
      perspectiveBleedDir: [0, -1],
    });
    expect(cmpQuiet.kind).toBe('matched_current');

    // Without perspectiveBleedDir (unoccluded mismatch): returns mismatch with plain-English piece names (NO wP/bP!)
    const cmpMismatch = compareVlmPlacementWithGame(observedMove4, postDxc4Fen, null);
    expect(cmpMismatch.kind).toBe('mismatch');
    expect(cmpMismatch.hint).toContain('white pawn');
    expect(cmpMismatch.hint).toContain('black pawn');
    expect(cmpMismatch.hint).toContain('empty square');
    expect(cmpMismatch.hint).not.toMatch(/\b[wb][PNBRQK]\b/);

    // 5. resolveOpponentVlmDisambiguation accepts combo 4...dxc4 (occluded behind Nc3) + 5.e4
    const comboDecision = resolveOpponentVlmDisambiguation({
      verdict: 'matched_opponent_and_player_move',
      confidence: 0.94,
      detectedUci: 'e2e4',
      opponentMove: dxc4,
      diffScores: scoresCombo,
      perspectiveBleedDir: [0, -1],
      probs: probsAfterCombo,
    });
    expect(comboDecision.action).toBe('confirm_opponent_and_pending_send');
    expect(comboDecision.replyMove?.uci).toBe('e2e4');

    // 6. Non-combo opponent-only occlusion: placing ONLY 4...dxc4 with c4 occluded behind Nc3 -> matched_opponent_move
    const cmpOppOnly = compareVlmPlacementWithGame(observedQuietOccluded, preDxc4Fen, dxc4, {
      perspectiveBleedDir: [0, -1],
    });
    expect(cmpOppOnly.kind).toBe('matched_opponent_move');
    expect(cmpOppOnly.matchedLegalMove?.uci).toBe('d5c4');

    // Pre-dxc4 board with c4 occluded behind Nc3 while awaiting 4...dxc4 -> matched_current (not false mismatch!)
    const observedPreDxc4Occluded = 'rnbqk1nr/ppp2ppp/4p3/3p4/1b1P4/2N2N2/PP2PPPP/R1BQKB1R';
    const cmpPendingCurrent = compareVlmPlacementWithGame(
      observedPreDxc4Occluded,
      preDxc4Fen,
      dxc4,
      { perspectiveBleedDir: [0, -1] }
    );
    expect(cmpPendingCurrent.kind).toBe('matched_current');

    // 7. Safety checks: Queen behind King (height diff 1 < 2) is NOT treated as occluded;
    //    tall companion reply (5.Bg5 bleeding onto g6) still allows combo dxc4 verification;
    //    single noisy neural square does NOT trigger doesObservationShowExtraChangeBeyondOpponent
    expect(isSquareOccludedByTallerPiece('4k3/8/8/8/4q3/4K3/8/8 w - - 0 1', 'e4', [0, -1])).toBe(
      false
    );

    const bg5 = resolveUciMove(postDxc4Fen, 'c1g5')!;
    const scoresComboTall = [...scoresDxc4Occluded];
    scoresComboTall[squareToIndex('c1')] = 0.72;
    scoresComboTall[squareToIndex('g5')] = 0.76;
    scoresComboTall[squareToIndex('g6')] = 0.42; // tall bishop bleed onto g6
    const probsAfterBg5 = fenToSyntheticProbs(bg5.fenAfter, 0.02);
    probsAfterBg5[squareToIndex('c4')] = probsDxc4Occluded[squareToIndex('c4')];
    const tallComboDecision = resolveOpponentVlmDisambiguation({
      verdict: 'matched_opponent_and_player_move',
      confidence: 0.94,
      detectedUci: 'c1g5',
      opponentMove: dxc4,
      diffScores: scoresComboTall,
      perspectiveBleedDir: [0, -1],
      probs: probsAfterBg5,
    });
    expect(tallComboDecision.action).toBe('confirm_opponent_and_pending_send');
    expect(tallComboDecision.replyMove?.uci).toBe('c1g5');

    const singleNoisySquareProbs = fenToSyntheticProbs(postDxc4Fen, 0.02);
    singleNoisySquareProbs[squareToIndex('a8')] = new Array<number>(13).fill(0.005);
    singleNoisySquareProbs[squareToIndex('a8')][0] = 0.88; // single noisy far corner, 0 diff
    expect(
      doesObservationShowExtraChangeBeyondOpponent(
        {
          diffScores: scoresDxc4Occluded,
          probs: singleNoisySquareProbs,
          perspectiveBleedDir: [0, -1],
        },
        dxc4
      )
    ).toBe(false);

    // 8. spokenPieceClass maps all labels to plain English
    expect(spokenPieceClass('wP')).toBe('white pawn');
    expect(spokenPieceClass('bN')).toBe('black knight');
    expect(spokenPieceClass('Empty')).toBe('empty square');
  });

  it('detectCameraShiftFromObservation distinguishes real camera shifts from normal moves, hands, and lighting drift', () => {
    const fen = 'rnb1kb1r/p1p1pppp/5n2/1q6/2pPP3/1P3P2/P5PP/R1BQKBNR b KQkq - 0 7';
    const matchingProbs = fenToSyntheticProbs(fen, 0.04);

    // 1. Real camera shift: high rawGlobalDrift + many diff squares + >=8 neural disagreements
    const shiftedDiffs = new Array<number>(64).fill(0.42);
    const shiftedProbs = matchingProbs.map((row, idx) => {
      if (idx < 14) {
        const wrong = new Array<number>(13).fill(0.01);
        wrong[0] = 0.88; // neural disagrees with expected piece
        return wrong;
      }
      return row;
    });
    expect(
      detectCameraShiftFromObservation(
        { isHandPresent: false, diffScores: shiftedDiffs, probs: shiftedProbs, rawGlobalDrift: 0.31 },
        fen
      )
    ).toBe(true);

    // 2. Global lighting drift: high diff across many squares, but neural still agrees with FEN -> false
    expect(
      detectCameraShiftFromObservation(
        { isHandPresent: false, diffScores: shiftedDiffs, probs: matchingProbs, rawGlobalDrift: 0.25 },
        fen
      )
    ).toBe(false);

    // 3. Hand over board -> false
    expect(
      detectCameraShiftFromObservation(
        { isHandPresent: true, diffScores: shiftedDiffs, probs: shiftedProbs, rawGlobalDrift: 0.35 },
        fen
      )
    ).toBe(false);

    // 4. Normal 2-square move -> false
    const moveDiffs = new Array<number>(64).fill(0.02);
    moveDiffs[squareToIndex('b5')] = 0.85;
    moveDiffs[squareToIndex('b4')] = 0.82;
    expect(
      detectCameraShiftFromObservation(
        { isHandPresent: false, diffScores: moveDiffs, probs: matchingProbs, rawGlobalDrift: 0.03 },
        fen
      )
    ).toBe(false);
  });

  it('isVlmCameraShiftReported matches explicit camera_shifted tags and natural-language VLM shift issues', () => {
    expect(isVlmCameraShiftReported(['camera_shifted'])).toBe(true);
    expect(
      isVlmCameraShiftReported([
        'Camera view shifted relative to the calibrated grid; the physical board position is unchanged.',
      ])
    ).toBe(true);
    expect(
      isVlmCameraShiftReported([], 'No move detected on the board; the camera shifted.')
    ).toBe(true);
    expect(
      isVlmCameraShiftReported(['White pawn on e4 slightly occluded'], 'Black queen is missing from b4.')
    ).toBe(false);
  });

  it('includes google/gemini-helium in allowed VLM models with Hydrogen-tier pricing', () => {
    expect(ALLOWED_VLM_MODEL_IDS.has('google/gemini-helium')).toBe(true);
    const cost = estimateUsageCostUsd('google/gemini-helium', {
      promptTokens: 1_000_000,
      completionTokens: 1_000_000,
      totalTokens: 2_000_000,
      costUsd: null,
    });
    expect(cost).toBeCloseTo(9.0, 5);
  });

  it('computeBoardOuterHaloMetrics rejects uniform exposure shifts and board-only shadows while catching outer-rim arms and corner hands', () => {
    const w = 160;
    const h = 160;
    const corners: BoardCorners = [
      [0.2, 0.2],
      [0.8, 0.2],
      [0.8, 0.8],
      [0.2, 0.8],
    ];
    const makeFrame = (pixelFn: (x: number, y: number) => number) => {
      const data = new Uint8ClampedArray(w * h * 4);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const v = Math.max(0, Math.min(255, Math.round(pixelFn(x, y))));
          const i = (y * w + x) * 4;
          data[i] = v;
          data[i + 1] = v;
          data[i + 2] = v;
          data[i + 3] = 255;
        }
      }
      return { data, width: w, height: h };
    };

    const inBoard = (x: number, y: number) => x >= 32 && x < 128 && y >= 32 && y < 128;
    // Reference frame: bright floor on top (210), dark table on bottom (20), mid board (130)
    const ref = makeFrame((x, y) => (inBoard(x, y) ? 130 : y < 80 ? 210 : 20));

    // 1) Identical frame -> halo clear
    const identical = computeBoardOuterHaloMetrics(ref, ref, corners);
    expect(identical.valid).toBe(true);
    expect(identical.haloHandLikely).toBe(false);
    expect(identical.maxRimFrac).toBe(0);

    // 2) Uniform 15% exposure drop across entire scene -> gain compensation rejects false positive
    const dimmedAll = makeFrame((x, y) => (inBoard(x, y) ? 130 : y < 80 ? 210 : 20) * 0.85);
    const expShift = computeBoardOuterHaloMetrics(dimmedAll, ref, corners);
    expect(expShift.valid).toBe(true);
    expect(expShift.haloHandLikely).toBe(false);
    expect(expShift.maxRimFrac).toBe(0);

    // 3) Board-only shadow (-12 luma on board, static bright floor & dark table outside) -> min(raw, gain) rejects false positive
    const boardShadowOnly = makeFrame((x, y) => (inBoard(x, y) ? 118 : y < 80 ? 210 : 20));
    const shadowOnlyRes = computeBoardOuterHaloMetrics(boardShadowOnly, ref, corners);
    expect(shadowOnlyRes.valid).toBe(true);
    expect(shadowOnlyRes.dLuma).toBeCloseTo(-12, 0);
    expect(shadowOnlyRes.haloHandLikely).toBe(false);
    expect(shadowOnlyRes.maxRimFrac).toBe(0);

    // 4) Forearm enters top outer halo strip (y in 12..30, x in 32..110) -> caught!
    const armOverTop = makeFrame((x, y) => {
      if (y >= 12 && y <= 30 && x >= 32 && x <= 110) return 95;
      return inBoard(x, y) ? 120 : y < 80 ? 210 : 20;
    });
    const armRes = computeBoardOuterHaloMetrics(armOverTop, ref, corners);
    expect(armRes.valid).toBe(true);
    expect(armRes.topFrac).toBeGreaterThan(0.5);
    expect(armRes.haloHandLikely).toBe(true);

    // 5) Corner hand holding castling rook in first quarter of top strip only -> maxQuarterFrac catches it!
    const cornerHand = makeFrame((x, y) => {
      if (y >= 14 && y <= 28 && x >= 32 && x <= 56) return 85;
      return inBoard(x, y) ? 130 : y < 80 ? 210 : 20;
    });
    const cornerRes = computeBoardOuterHaloMetrics(cornerHand, ref, corners);
    expect(cornerRes.valid).toBe(true);
    expect(cornerRes.maxQuarterFrac).toBeGreaterThanOrEqual(0.22);
    expect(cornerRes.haloHandLikely).toBe(true);

    // 6) Inter-frame motion check: static repeated arm frame has 0 interMotionFrac, shifted arm has >0.04
    const staticRepeat = computeBoardOuterHaloMetrics(armOverTop, ref, corners, armRes.haloGray);
    expect(staticRepeat.interMotionFrac).toBe(0);
    const shiftedArm = makeFrame((x, y) => {
      if (y >= 12 && y <= 30 && x >= 55 && x <= 128) return 95;
      return inBoard(x, y) ? 120 : y < 80 ? 210 : 20;
    });
    const movingRes = computeBoardOuterHaloMetrics(shiftedArm, ref, corners, armRes.haloGray);
    expect(movingRes.interMotionFrac).toBeGreaterThan(0.04);

    // 7) Tightly framed camera (corners at [0,0]..[1,1]) skips all out-of-bounds strips cleanly
    const fullFrameCorners: BoardCorners = [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ];
    const tightRes = computeBoardOuterHaloMetrics(armOverTop, ref, fullFrameCorners);
    expect(tightRes.valid).toBe(false);
    expect(tightRes.haloHandLikely).toBe(false);
  });

  it('shouldDeferEscalationForHalo bounds static deferral at 2.5s and moving deferral at 4.0s', () => {
    const staticHand = { valid: true, haloHandLikely: true, interMotionFrac: 0.01 };
    expect(shouldDeferEscalationForHalo(staticHand, 500)).toEqual({ defer: true, reason: 'halo_hand_defer' });
    expect(shouldDeferEscalationForHalo(staticHand, MAX_HALO_STATIC_DEFER_MS)).toEqual({
      defer: false,
      reason: 'halo_defer_cap_reached',
    });

    const movingHand = { valid: true, haloHandLikely: true, interMotionFrac: 0.08 };
    expect(shouldDeferEscalationForHalo(movingHand, MAX_HALO_STATIC_DEFER_MS)).toEqual({
      defer: true,
      reason: 'halo_hand_defer',
    });
    expect(shouldDeferEscalationForHalo(movingHand, MAX_HALO_MOVING_DEFER_MS)).toEqual({
      defer: false,
      reason: 'halo_defer_cap_reached',
    });

    expect(shouldDeferEscalationForHalo({ valid: true, haloHandLikely: false, interMotionFrac: 0 }, 100)).toEqual({
      defer: false,
      reason: 'halo_clear',
    });
  });

  it('hasHighConfidenceNeuralMoveOrDesync ignores mild 2-square oblique noise and triggers on severe desync or opponent-move alignment', () => {
    const baseProbs = fenToSyntheticProbs(STARTING_FEN, 0.02);
    // 2 mild oblique squares with 1 - P = 0.50 -> triggers hasNeuralBoardDisagreement, NOT high-bar escape hatch
    const mildNoise = baseProbs.map((r) => [...r]);
    const c1 = squareToIndex('c1');
    const d8 = squareToIndex('d8');
    mildNoise[c1] = mildNoise[c1].map((_, idx) => (idx === 3 ? 0.5 : idx === 0 ? 0.5 : 0));
    mildNoise[d8] = mildNoise[d8].map((_, idx) => (idx === 11 ? 0.5 : idx === 0 ? 0.5 : 0));
    expect(hasNeuralBoardDisagreement(mildNoise, STARTING_FEN)).toBe(true);
    expect(hasHighConfidenceNeuralMoveOrDesync(mildNoise, STARTING_FEN, null)).toBe(false);

    // >= 3 strong disagreeing squares -> triggers high-bar escape hatch
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const e5 = resolveUciMove(e4.fenAfter, 'e7e5')!;
    const severeProbs = fenToSyntheticProbs(e5.fenAfter, 0.02);
    expect(hasHighConfidenceNeuralMoveOrDesync(severeProbs, STARTING_FEN, null)).toBe(true);

    // Pending opponent move aligned on both from & to -> triggers high-bar escape hatch
    const afterE4Probs = fenToSyntheticProbs(e4.fenAfter, 0.05);
    expect(hasHighConfidenceNeuralMoveOrDesync(afterE4Probs, STARTING_FEN, e4)).toBe(true);
  });

  it('known doubts silence a constant phantom Nb1-c3 but never a move with a new doubt', () => {
    // The Dec 24 game: b1 always read as empty and c3 as a white knight.
    const withPhantomNc3 = (fen: string) => {
      const probs = fenToSyntheticProbs(fen, 0.02).map((r) => [...r]);
      probs[squareToIndex('b1')] = probs[squareToIndex('b1')].map((_, c) => (c === 0 ? 0.93 : c === 2 ? 0.07 : 0));
      probs[squareToIndex('c3')] = probs[squareToIndex('c3')].map((_, c) => (c === 2 ? 0.89 : c === 0 ? 0.11 : 0));
      return probs;
    };
    const startProbs = withPhantomNc3(STARTING_FEN);
    expect(evaluateNeuralMoveOrDesync(startProbs, STARTING_FEN)).toEqual({
      fired: true,
      rule: 'legal_move',
      move: 'b1c3',
    });

    const known = new Set(collectKnownNeuralDoubts(startProbs, STARTING_FEN));
    expect([...known].sort()).toEqual(['b1:wN:Empty', 'c3:Empty:wN']);
    expect(evaluateNeuralMoveOrDesync(startProbs, STARTING_FEN, null, known).fired).toBe(false);

    // Still silent after the game moves on, because those two squares did not change.
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const e5 = resolveUciMove(e4.fenAfter, 'e7e5')!;
    expect(evaluateNeuralMoveOrDesync(withPhantomNc3(e5.fenAfter), e5.fenAfter, null, known).fired).toBe(false);

    // A real move is reported, including one that shares a known-doubt square (Nb1-a3).
    const nf3 = resolveUciMove(e5.fenAfter, 'g1f3')!;
    expect(evaluateNeuralMoveOrDesync(withPhantomNc3(nf3.fenAfter), e5.fenAfter, null, known)).toMatchObject({
      fired: true,
      move: 'g1f3',
    });
    const na3 = resolveUciMove(STARTING_FEN, 'b1a3')!;
    expect(
      evaluateNeuralMoveOrDesync(fenToSyntheticProbs(na3.fenAfter, 0.02), STARTING_FEN, null, known)
    ).toEqual({ fired: true, rule: 'legal_move', move: 'b1a3' });
    // So is the opponent's expected move.
    expect(
      evaluateNeuralMoveOrDesync(withPhantomNc3(e4.fenAfter), STARTING_FEN, e4, known)
    ).toMatchObject({ rule: 'opponent_move', move: 'e2e4' });
  });

  it('buildVlmLocalSignals reports what the piece model saw, known doubts and the trigger', () => {
    const probs = fenToSyntheticProbs(STARTING_FEN, 0.02).map((r) => [...r]);
    probs[squareToIndex('b1')] = probs[squareToIndex('b1')].map((_, c) => (c === 0 ? 0.93 : c === 2 ? 0.07 : 0));
    probs[squareToIndex('c3')] = probs[squareToIndex('c3')].map((_, c) => (c === 2 ? 0.89 : c === 0 ? 0.11 : 0));
    const input = {
      obs: { diffScores: null, probs, motionScore: 0 },
      referenceFen: STARTING_FEN,
    } as unknown as Parameters<typeof buildVlmLocalSignals>[0];
    const signals = buildVlmLocalSignals({
      ...input,
      knownDoubts: new Set(['b1:wN:Empty']),
      triggerRule: 'legal_move',
      triggerMove: 'b1c3',
    });
    expect(signals).toMatchObject({
      topNeuralSaw: 'b1:Empty:0.93,c3:wN:0.89',
      knownDoubtCount: 1,
      triggerRule: 'legal_move',
      triggerMove: 'b1c3',
    });
    expect(buildVlmLocalSignals(input)).not.toHaveProperty('knownDoubtCount');
  });

  it('evaluateLocalizedShadowVeto flags moderate 2-square corner shadows while respecting all safety exemptions', () => {
    const cleanProbs = fenToSyntheticProbs(STARTING_FEN, 0.03);
    const shadowDiffs = new Array<number>(64).fill(0.02);
    shadowDiffs[squareToIndex('h1')] = 0.39;
    shadowDiffs[squareToIndex('g1')] = 0.26;

    // 1) Localized corner shadow with neural strongly agreeing on expected pieces -> wouldVeto: true
    const vetoRes = evaluateLocalizedShadowVeto(
      { diffScores: shadowDiffs, probs: cleanProbs, confidence: 0.9, isCached: false },
      STARTING_FEN,
      'd7d5',
      'AWAITING_OPPONENT_EXECUTION'
    );
    expect(vetoRes.wouldVeto).toBe(true);
    expect(vetoRes.flaggedSquares).toEqual(['g1', 'h1']);

    // 2) Overlaps pending opponent move -> NEVER veto
    expect(
      isLocalizedShadowVetoedByNeural(
        { diffScores: shadowDiffs, probs: cleanProbs, confidence: 0.9, isCached: false },
        STARTING_FEN,
        'g1f3',
        'AWAITING_OPPONENT_EXECUTION'
      )
    ).toBe(false);

    // 3) Peak diff >= 0.55 -> NEVER veto
    const strongDiffs = [...shadowDiffs];
    strongDiffs[squareToIndex('h1')] = 0.6;
    expect(
      isLocalizedShadowVetoedByNeural(
        { diffScores: strongDiffs, probs: cleanProbs, confidence: 0.9, isCached: false },
        STARTING_FEN,
        null,
        'YOUR_TURN'
      )
    ).toBe(false);

    // 4) MISMATCH_RECOVERY -> NEVER veto
    expect(
      isLocalizedShadowVetoedByNeural(
        { diffScores: shadowDiffs, probs: cleanProbs, confidence: 0.9, isCached: false },
        STARTING_FEN,
        null,
        'MISMATCH_RECOVERY'
      )
    ).toBe(false);

    // 5) buildVlmLocalSignals packages shadow veto + diff/neural/halo diagnostics cleanly
    const sig = buildVlmLocalSignals({
      obs: { motionScore: 0.02, diffScores: shadowDiffs, probs: cleanProbs, confidence: 0.9, isCached: false },
      referenceFen: STARTING_FEN,
      pendingOpponentUci: 'd7d5',
      phase: 'AWAITING_OPPONENT_EXECUTION',
      uncertainMs: 1250,
      msSinceLastHand: 4200,
      haloDeferMs: 0,
      sawHandSinceRef: false,
    });
    expect(sig.wouldShadowVeto).toBe(true);
    expect(sig.changedCount).toBe(2);
    expect(sig.maxDiff).toBe(0.39);
    expect(sig.topDiffs).toContain('h1:0.39');
    expect(sig.uncertainMs).toBe(1250);
    expect(sig.msSinceLastHand).toBe(4200);
    expect(sig.sawHandSinceRef).toBe(false);
  });
});




