import type {
  BoardObservation,
  MoveDetail,
} from '../../types/index.ts';
import {
  expandPieceCodesInText,
} from '../../audio/index.ts';
import {
  buildShadowLogEntry,
  buildVlmLocalSignals,
  compareVlmPlacementWithGame,
  computeBoardFingerprint,
  computeFingerprintDiff,
  computeFrameFingerprint,
  computeMeanCornerShift,
  computePerspectiveBleedDir,
  computePerspectiveLeanAxis,
  encodeBoardExpectedVsLiveForVlm,
  encodeFrameForVlm,
  hasMeaningfulBoardChange,
  hasNeuralBoardDisagreement,
  inferOrientationFromCorners,
  inferUprightPanelOrientation,
  isConvexQuad,
  refineBoardCornersLocally,
  requestVisionProxy,
  shouldSpeakDisambiguateMismatch,
  type VlmDiscrepancy,
  type VlmLocalSignals,
  type VlmMode,
  type VlmSyncMatchKind,
} from '../../cv/index.ts';
import {
  syncEngineOrientationAndCorners,
} from '../cameraUtils.ts';

import {
  AI_SHADOW_LOG_STORAGE_KEY,
  MAX_SHADOW_LOG_ENTRIES,
} from './persistence.ts';

import type { ControllerCtx } from './context.ts';
import { getKnownDoubts, rememberConfirmedDoubts, snapshotDoubts } from './knownDoubts.ts';
import {
  findReplyMissingFromAnchor,
  findSuspectedMove,
  MAX_SUSPECTED_MOVE_RECHECKS,
  stepSuspectedMove,
  type CleanAnchor,
} from './replyGuard.ts';
import { startVisionCallLog, type VisionCallLog } from './visionCallLog.ts';

/**
 * Cloud VLM calibrate / resync / periodic / escalate task: frame capture, proxy call, corner refinement, game-sync matching and auto-commit of verified moves.
 *
 * Moved verbatim out of useOtbGameController.ts (ADR-001): the body below is the original
 * useCallback body; only the ctx destructuring header was added. Original deps: [captureCurrentFrameImageData,
      executeSyncActions,
      isLiveBoardStillMatchingAnalyzedFrame,
      reprojectReferenceFrameIfValid,
      setBoardSetupCheck,
      setIsBoardCalibrated,
      syncSnapshot,].
 */
export async function runAiVisionTaskImpl(
  ctx: ControllerCtx,
  mode: VlmMode,
      trigger: 'manual' | 'periodic',
      opts?: {
        triggerReason?: string;
        overrideFrame?: ImageData | null;
        fromAutoEscalation?: boolean;
        localSignals?: VlmLocalSignals;
        /** Local vision's reading of `overrideFrame`. Without it, nothing is learned from the answer. */
        obs?: BoardObservation | null;
        /** Earlier frame that already shows the opponent's move. BEFORE if this one shows a reply. */
        cleanAnchor?: CleanAnchor | null;
      }
) {
  const {
    stateMachineRef,
    audioManagerRef,
    visionEngineRef,
    streamRef,
    cameraReqIdRef,
    captureRefNextFrameRef,
    cornerEpochRef,
    cornersRef,
    isBoardCalibratedRef,
    orientationRef,
    aiVisionSettingsRef,
    aiVisionBusyRef,
    lastAiRunAtRef,
    lastAiFingerprintRef,
    hasCalibratedWithAiRef,
    lastObservationRef,
    referenceFrameImageDataRef,
    referenceFrameFenRef,
    uncertainSinceMsRef,
    lastEscalatedAtRef,
    lastEscalatedFingerprintRef,
    aiEscalationFailedRef,
    lastAiSpokenMismatchFpRef,
    consecutiveUnchangedRef,
    consecutiveResyncMismatchRef,
    resyncVerifiedCurrentPosKeyRef,
    haloHoldStartedAtMsRef,
    prevHaloGrayRef,
    sawHandSinceRefCaptureRef,
    cameraShiftSinceMsRef,
    pendingVlmCommitRef,
    boardSetupCheckRef,
    setupMismatchFingerprintRef,
    setupRecheckChangedSinceMsRef,
    setCornersState,
    setBoardOrientation,
    setAiVisionHealth,
    setAiVisionBusy,
    setAiVisionError,
    setCameraShiftDetected,
    setAiVisionLastResult,
    setAiVisionCallCount,
    setShadowComparisonLog,
    setIsBoardCalibrated,
    setBoardSetupCheck,
  } = ctx;
  const { executeSyncActions, syncSnapshot, reprojectReferenceFrameIfValid, captureCurrentFrameImageData, isLiveBoardStillMatchingAnalyzedFrame } = ctx.ports;

  if (aiVisionBusyRef.current) return;

  const img = opts?.overrideFrame ?? captureCurrentFrameImageData();
  if (!img) {
    if (trigger === 'manual') {
      setAiVisionError('Start the camera first to run AI Vision calibration or sync.');
    }
    return;
  }
  if (!opts?.overrideFrame && trigger === 'periodic' && lastObservationRef.current?.isHandPresent) {
    return;
  }

  const settings = aiVisionSettingsRef.current;
  const sm = stateMachineRef.current!;
  let snap!: ReturnType<typeof sm.getSnapshot>;
  const startCameraReqId = cameraReqIdRef.current;
  const startCornerEpoch = cornerEpochRef.current;
  let boardFp: Float32Array | null = null;
  let skipEscalationCooldownUpdate = false;
  let callLog: VisionCallLog | null = null;
  // Piece-model reads of the very frame being checked. A caller's own frame may be seconds old, so
  // the live observation must not stand in for it: a move made since then would become "known".
  // Skipped when pixels changed, for the same reason.
  const checkedObs = opts?.obs ?? (opts?.overrideFrame ? null : lastObservationRef.current);
  const doubtSnapshot = hasMeaningfulBoardChange(checkedObs?.diffScores)
    ? null
    : snapshotDoubts(ctx, checkedObs);
  // Only the reply guard uses this one: the reading closest to the checked frame, moved or not.
  const startReading = snapshotDoubts(ctx, opts?.obs ?? lastObservationRef.current);

  const isCameraOrEngineStale = () =>
    !streamRef.current ||
    cameraReqIdRef.current !== startCameraReqId;

  const recordShadow = (r: Awaited<ReturnType<typeof requestVisionProxy>>) => {
    const shadowEntry = buildShadowLogEntry(r);
    if (!shadowEntry) return;
    setShadowComparisonLog((prev) => {
      const next = [...prev, shadowEntry].slice(-MAX_SHADOW_LOG_ENTRIES);
      try {
        window.localStorage?.setItem(AI_SHADOW_LOG_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage quota errors
      }
      return next;
    });
  };

  aiVisionBusyRef.current = true;
  setAiVisionBusy(
    opts?.fromAutoEscalation
      ? 'escalate'
      : trigger === 'periodic'
        ? 'periodic'
        : mode === 'resync'
          ? 'resync'
          : 'calibrate'
  );
  if (trigger === 'manual') {
    setAiVisionError(null);
  }

  try {
    snap = sm.getSnapshot();
    const fingerprint = computeFrameFingerprint(
      img,
      16,
      isBoardCalibratedRef.current ? cornersRef.current : null
    );
    boardFp = computeBoardFingerprint(
      img,
      isBoardCalibratedRef.current ? cornersRef.current : null
    );
    const expectedFenForLog = snap.pendingOpponent?.move.fenAfter ?? snap.currentFen;

    let cornersUpdated = false;
    let refinedLocally = false;
    let meanRefinementShift = 0;
    let totalLatencyMs = 0;
    let activeCorners = cornersRef.current;
    let resp: Awaited<ReturnType<typeof requestVisionProxy>>;

    // Step 1 (calibrate or calibrate_and_sync): locate outer board corners on the raw full frame
    if (mode === 'calibrate' || mode === 'calibrate_and_sync') {
      const rawImageBase64 = encodeFrameForVlm(img, 768, 0.82);
      callLog = startVisionCallLog(ctx, {
        mode: 'calibrate',
        triggerReason: `${trigger}_${mode}`,
      });
      const calResp = await requestVisionProxy({
        mode: 'calibrate',
        imageBase64: rawImageBase64,
        expectedOrientation: orientationRef.current,
        hintCorners: hasCalibratedWithAiRef.current ? cornersRef.current : undefined,
        triggerReason: `${trigger}_${mode}`,
      });
      setAiVisionCallCount((c) => c + 1);
      totalLatencyMs += calResp.latencyMs;
      recordShadow(calResp);
      callLog.answered({
        latencyMs: calResp.latencyMs,
        outcome: calResp.boardVisible && calResp.corners ? 'ok' : 'skipped',
        model: calResp.model,
        details: `conf=${calResp.confidence.toFixed(2)}`,
      });
      resp = calResp;

      if (isCameraOrEngineStale()) {
        callLog.disposition = 'discarded_camera_changed';
        skipEscalationCooldownUpdate = true;
        return;
      }

      const manualCornersEditedInFlight = cornerEpochRef.current !== startCornerEpoch;
      if (calResp.handPresent) {
        callLog.disposition = 'discarded_hand';
      } else if (!calResp.boardVisible || !calResp.corners) {
        callLog.disposition = 'discarded_unreadable';
      } else if (manualCornersEditedInFlight) {
        callLog.disposition = 'discarded_stale';
      }
      if (
        !manualCornersEditedInFlight &&
        calResp.boardVisible &&
        !calResp.handPresent &&
        calResp.corners
      ) {
        let finalCorners = calResp.corners;
        if (settings.autoRefineCorners) {
          const refined = refineBoardCornersLocally(img, calResp.corners);
          finalCorners = refined.corners;
          refinedLocally = refined.improved;
          meanRefinementShift = refined.meanShift;
        }

        const resolvedOrientation = inferOrientationFromCorners(
          finalCorners,
          calResp.orientation
        );
        const shiftFromCurrent = computeMeanCornerShift(cornersRef.current, finalCorners);
        const orientationChanged = resolvedOrientation !== orientationRef.current;
        const shouldApplyCorners =
          (mode === 'calibrate' && trigger === 'manual') ||
          !hasCalibratedWithAiRef.current ||
          shiftFromCurrent >= 0.012 ||
          orientationChanged;

        if (shouldApplyCorners) {
          orientationRef.current = resolvedOrientation;
          setBoardOrientation(resolvedOrientation);
          cornersRef.current = finalCorners;
          setCornersState(finalCorners);
          syncEngineOrientationAndCorners(
            visionEngineRef.current,
            finalCorners,
            resolvedOrientation
          );
          cornersUpdated = true;
          callLog.disposition = 'used_corners';
          hasCalibratedWithAiRef.current = true;
          setIsBoardCalibrated(true);
          cameraShiftSinceMsRef.current = null;
          setCameraShiftDetected(false);
          activeCorners = finalCorners;
          // Recompute boardFp under the newly calibrated corners so Step 2's live-frame
          // staleness check & escalation fingerprint compare apples to apples!
          boardFp = computeBoardFingerprint(img, activeCorners);

          // Only anchor the diff baseline immediately on pure calibrate BEFORE a game starts;
          // mid-game, avoid baking an unconfirmed opponent/player move into S_prev — re-project
          // the existing clean pre-move baseline onto the newly corrected corners instead.
          if (mode === 'calibrate') {
            const latestCalSnap = sm.getSnapshot();
            const isPreGame =
              latestCalSnap.phase === 'IDLE' ||
              latestCalSnap.phase === 'CALIBRATING' ||
              latestCalSnap.phase === 'GAME_OVER';
            if (isPreGame) {
              const eng = visionEngineRef.current;
              eng?.setReferenceFrame?.(img, latestCalSnap.currentFen);
              referenceFrameImageDataRef.current = img;
              referenceFrameFenRef.current = latestCalSnap.currentFen;
              sawHandSinceRefCaptureRef.current = false;
              haloHoldStartedAtMsRef.current = null;
              prevHaloGrayRef.current = null;
              sm.acknowledgeReferenceFrame();
              captureRefNextFrameRef.current = false;
            } else {
              reprojectReferenceFrameIfValid(visionEngineRef.current);
            }
          } else {
            // For calibrate_and_sync, preserve clean BEFORE reference under new corners until Step 2 finishes
            reprojectReferenceFrameIfValid(visionEngineRef.current);
          }
        }
      }

      callLog.flush();

      // Step 2 (calibrate_and_sync): audit pieces on Expected vs Live diagram + upright cyan-gridded board
      if (mode === 'calibrate_and_sync' && calResp.boardVisible && !calResp.handPresent) {
        const hasValidCorners = isConvexQuad(activeCorners, 0.01);
        const diagramRes =
          hasValidCorners && expectedFenForLog
            ? encodeBoardExpectedVsLiveForVlm(expectedFenForLog, img, activeCorners, {
                maxPanelDim: 720,
                quality: 0.87,
                showSquareLabels: true,
              })
            : null;
        const syncImageBase64 = diagramRes ? diagramRes.dataUrl : rawImageBase64;
        const syncExpectedOrientation = hasValidCorners
          ? inferUprightPanelOrientation(
              activeCorners,
              img.width,
              img.height,
              orientationRef.current
            )
          : orientationRef.current;
        const step2LocalSignals =
          opts?.localSignals ??
          buildVlmLocalSignals({
            obs: lastObservationRef.current,
            referenceFen: snap.currentFen,
            pendingOpponentUci: snap.pendingOpponent?.move.uci ?? null,
            phase: snap.phase,
            sawHandSinceRef: sawHandSinceRefCaptureRef.current,
            knownDoubts: getKnownDoubts(ctx),
          });
        callLog = startVisionCallLog(ctx, {
          mode: 'resync',
          triggerReason: `${trigger}_calibrate_and_sync_step2`,
          localSignals: step2LocalSignals,
        });
        const syncResp = await requestVisionProxy({
          mode: 'resync',
          imageBase64: syncImageBase64,
          hasGridOverlay: hasValidCorners,
          hasExpectedDiagram: diagramRes?.hasExpectedDiagram ?? false,
          diagramLayout: diagramRes?.diagramLayout,
          perspectiveLeanAxis: hasValidCorners
            ? (diagramRes?.perspectiveLeanAxis ??
              computePerspectiveLeanAxis(activeCorners, img.width, img.height))
            : undefined,
          pendingOpponentMove: snap.pendingOpponent
            ? `${snap.pendingOpponent.move.uci} (${snap.pendingOpponent.move.san})`
            : undefined,
          expectedFen: expectedFenForLog,
          expectedOrientation: syncExpectedOrientation,
          triggerReason: `${trigger}_calibrate_and_sync_step2`,
          localSignals: step2LocalSignals,
        });
        setAiVisionCallCount((c) => c + 1);
        totalLatencyMs += syncResp.latencyMs;
        recordShadow(syncResp);
        callLog.answered({
          latencyMs: syncResp.latencyMs,
          outcome: syncResp.boardVisible && syncResp.fenPlacement ? 'ok' : 'skipped',
          model: syncResp.model,
          details: `conf=${syncResp.confidence.toFixed(2)}`,
        });
        resp = syncResp;
        if (isCameraOrEngineStale()) {
          callLog.disposition = 'discarded_camera_changed';
          return;
        }
      }
    } else {
      // Pure resync: send Expected Diagram vs Live Camera comparison when calibrated
      const hasValidCorners = isConvexQuad(activeCorners, 0.01);
      const diagramRes =
        hasValidCorners && expectedFenForLog
          ? encodeBoardExpectedVsLiveForVlm(expectedFenForLog, img, activeCorners, {
              maxPanelDim: 720,
              quality: 0.87,
              showSquareLabels: true,
            })
          : null;
      const syncImageBase64 = diagramRes
        ? diagramRes.dataUrl
        : encodeFrameForVlm(img, 768, 0.82);
      const syncExpectedOrientation = hasValidCorners
        ? inferUprightPanelOrientation(
            activeCorners,
            img.width,
            img.height,
            orientationRef.current
          )
        : orientationRef.current;
      const resyncReason = opts?.triggerReason ?? `${trigger}_resync`;
      const resyncLocalSignals =
        opts?.localSignals ??
        buildVlmLocalSignals({
          obs: lastObservationRef.current,
          referenceFen: snap.currentFen,
          pendingOpponentUci: snap.pendingOpponent?.move.uci ?? null,
          phase: snap.phase,
          sawHandSinceRef: sawHandSinceRefCaptureRef.current,
          knownDoubts: getKnownDoubts(ctx),
        });
      callLog = startVisionCallLog(ctx, {
        mode: 'resync',
        triggerReason: resyncReason,
        localSignals: resyncLocalSignals,
      });
      resp = await requestVisionProxy({
        mode: 'resync',
        imageBase64: syncImageBase64,
        hasGridOverlay: hasValidCorners,
        hasExpectedDiagram: diagramRes?.hasExpectedDiagram ?? false,
        diagramLayout: diagramRes?.diagramLayout,
        perspectiveLeanAxis: hasValidCorners
          ? (diagramRes?.perspectiveLeanAxis ??
            computePerspectiveLeanAxis(activeCorners, img.width, img.height))
          : undefined,
        pendingOpponentMove: snap.pendingOpponent
          ? `${snap.pendingOpponent.move.uci} (${snap.pendingOpponent.move.san})`
          : undefined,
        expectedFen: expectedFenForLog,
        expectedOrientation: syncExpectedOrientation,
        triggerReason: resyncReason,
        localSignals: resyncLocalSignals,
      });
      setAiVisionCallCount((c) => c + 1);
      totalLatencyMs += resp.latencyMs;
      recordShadow(resp);
      callLog.answered({
        latencyMs: resp.latencyMs,
        outcome: resp.boardVisible && resp.fenPlacement ? 'ok' : 'skipped',
        model: resp.model,
        details: `conf=${resp.confidence.toFixed(2)}`,
      });
      if (isCameraOrEngineStale()) {
        callLog.disposition = 'discarded_camera_changed';
        skipEscalationCooldownUpdate = true;
        return;
      }
    }

    lastAiFingerprintRef.current = fingerprint;

    setAiVisionHealth((prev) => ({
      ...prev,
      checked: true,
      available: true,
      configured: true,
      error: undefined,
    }));

    // Compare blind VLM-read board placement against logical game state deterministically
    let syncKind: VlmSyncMatchKind | null = null;
    let discrepancies: VlmDiscrepancy[] = resp.discrepancies;
    let matchedLegalMove: MoveDetail | null = null;
    const sanitizedRespHint = resp.suggestedHint
      ? expandPieceCodesInText(resp.suggestedHint)
      : null;
    let hint: string | null = sanitizedRespHint;
    let startedPendingSend = false;
    let resultFen = snap.currentFen;

    // No-op when the calibrate step above already logged its own call.
    const setDisposition = (d: VisionCallLog['disposition']) => {
      if (callLog) callLog.disposition = d;
    };
    if (resp.handPresent) {
      setDisposition('discarded_hand');
    } else if (!resp.boardVisible || !resp.fenPlacement) {
      setDisposition('discarded_unreadable');
    } else if (resp.confidence < 0.85) {
      setDisposition('discarded_low_confidence');
    }

    if (mode !== 'calibrate' && resp.boardVisible && !resp.handPresent && resp.fenPlacement) {
      const latestSnap = sm.getSnapshot();
      const stateUnchanged =
        latestSnap.gameId === snap.gameId &&
        latestSnap.currentFen === snap.currentFen &&
        (latestSnap.pendingOpponent?.move.uci ?? null) ===
          (snap.pendingOpponent?.move.uci ?? null) &&
        latestSnap.phase !== 'PENDING_SEND' &&
        latestSnap.phase !== 'TIME_SCRAMBLE' &&
        latestSnap.phase !== 'GAME_OVER' &&
        latestSnap.phase !== 'IDLE';

      const resyncBleedDir = isConvexQuad(activeCorners, 0.01)
        ? computePerspectiveBleedDir(activeCorners, 0.15, img.width, img.height)
        : (lastObservationRef.current?.perspectiveBleedDir ?? null);
      const cmp = compareVlmPlacementWithGame(
        resp.fenPlacement,
        snap.currentFen,
        snap.pendingOpponent?.move ?? null,
        { perspectiveBleedDir: resyncBleedDir }
      );
      syncKind = cmp.kind;
      discrepancies = cmp.discrepancies;
      matchedLegalMove = cmp.matchedLegalMove;
      // Deterministic chess comparison ALWAYS takes priority over any free-form model text
      hint = cmp.hint || sanitizedRespHint;

      const clearStartSetupIfBlocking = () => {
        if (
          boardSetupCheckRef.current.status === 'mismatch' &&
          boardSetupCheckRef.current.gameId === latestSnap.gameId
        ) {
          setupMismatchFingerprintRef.current = null;
          setupRecheckChangedSinceMsRef.current = null;
          setBoardSetupCheck({
            status: 'ok',
            gameId: latestSnap.gameId,
            hint: null,
            discrepancies: [],
            checkedAtMs: Date.now(),
          });
        }
      };

      const opponentJustConfirmed = Boolean(
        snap.pendingOpponent &&
          latestSnap.gameId === snap.gameId &&
          !latestSnap.pendingOpponent &&
          latestSnap.phase === 'YOUR_TURN' &&
          latestSnap.currentFen === snap.pendingOpponent.move.fenAfter
      );

      if (stateUnchanged) {
        if (
          cmp.kind === 'matched_opponent_move' &&
          resp.confidence >= 0.75 &&
          latestSnap.pendingOpponent
        ) {
          clearStartSetupIfBlocking();
          // The opponent's move is right, but the player may have replied before this frame was
          // taken. Saving it as BEFORE would hide the reply for good, so use the earlier frame.
          const hiddenReply = findReplyMissingFromAnchor(
            ctx,
            opts?.cleanAnchor,
            [startReading, snapshotDoubts(ctx, lastObservationRef.current)],
            latestSnap.pendingOpponent.move.fenAfter
          );
          if (hiddenReply) callLog?.note(`guard=kept_earlier_before move=${hiddenReply.uci}`);
          const actions = sm.confirmOpponentMoveManually(Date.now());
          setDisposition('used_move');
          executeSyncActions(actions, hiddenReply ? opts!.cleanAnchor!.frame : img);
          syncSnapshot();
          uncertainSinceMsRef.current = null;
          lastEscalatedAtRef.current = 0;
          lastEscalatedFingerprintRef.current = null;
          lastAiSpokenMismatchFpRef.current = null;
          consecutiveUnchangedRef.current = 0;
          consecutiveResyncMismatchRef.current = 0;
          skipEscalationCooldownUpdate = true;
        } else if (
          cmp.kind === 'matched_opponent_and_player_move' &&
          cmp.matchedLegalMove &&
          resp.confidence >= 0.85 &&
          latestSnap.pendingOpponent
        ) {
          if (!isLiveBoardStillMatchingAnalyzedFrame(boardFp)) {
            // Physical board changed while resync was in-flight (e.g. user undid reply) — do not commit stale move!
            lastEscalatedFingerprintRef.current = null;
            lastEscalatedAtRef.current = Date.now() - 6000;
            uncertainSinceMsRef.current = null;
            skipEscalationCooldownUpdate = true;
            setDisposition('discarded_board_changed');
            hint = 'Board changed while verifying — re-checking...';
          } else {
            clearStartSetupIfBlocking();
            const oppSan = latestSnap.pendingOpponent.move.san;
            const { result, actions } = sm.confirmOpponentAndStartPendingSend(
              cmp.matchedLegalMove.uci,
              Date.now(),
              'vlm'
            );
            if (actions.length > 0) executeSyncActions(actions);
            syncSnapshot();
            if (result.ok) {
              startedPendingSend = true;
              setDisposition('used_move');
              pendingVlmCommitRef.current = {
                uci: cmp.matchedLegalMove.uci,
                fenAfter: cmp.matchedLegalMove.fenAfter,
                frameImg: img,
                fp: boardFp,
              };
              uncertainSinceMsRef.current = null;
              lastAiSpokenMismatchFpRef.current = null;
              consecutiveUnchangedRef.current = 0;
              consecutiveResyncMismatchRef.current = 0;
              hint = `AI confirmed opponent's ${oppSan} — sending ${cmp.matchedLegalMove.san}.`;
            }
          }
        } else if (
          cmp.kind === 'matched_legal_move' &&
          cmp.matchedLegalMove &&
          resp.confidence >= 0.85 &&
          !latestSnap.pendingOpponent &&
          latestSnap.phase === 'YOUR_TURN'
        ) {
          if (!isLiveBoardStillMatchingAnalyzedFrame(boardFp)) {
            lastEscalatedFingerprintRef.current = null;
            lastEscalatedAtRef.current = Date.now() - 6000;
            uncertainSinceMsRef.current = null;
            skipEscalationCooldownUpdate = true;
            setDisposition('discarded_board_changed');
            hint = 'Board changed while verifying — re-checking...';
          } else {
            clearStartSetupIfBlocking();
            const { result, actions } = sm.startPendingSendFromVlm(
              cmp.matchedLegalMove.uci,
              Date.now()
            );
            if (actions.length > 0) executeSyncActions(actions);
            syncSnapshot();
            if (result.ok) {
              startedPendingSend = true;
              setDisposition('used_move');
              pendingVlmCommitRef.current = {
                uci: cmp.matchedLegalMove.uci,
                fenAfter: cmp.matchedLegalMove.fenAfter,
                frameImg: img,
                fp: boardFp,
              };
              uncertainSinceMsRef.current = null;
              lastAiSpokenMismatchFpRef.current = null;
              consecutiveUnchangedRef.current = 0;
              consecutiveResyncMismatchRef.current = 0;
              hint = `AI detected ${cmp.matchedLegalMove.san} (${cmp.matchedLegalMove.from} → ${cmp.matchedLegalMove.to}) — sending...`;
            }
          }
        } else if (cmp.kind === 'matched_current') {
          clearStartSetupIfBlocking();
          const currentObs = lastObservationRef.current;
          const obsFreshAndClean =
            Boolean(currentObs?.probs) &&
            !currentObs!.isHandPresent &&
            Date.now() - currentObs!.timestamp < 2500;
          const neuralDisagreesWithCurrent =
            obsFreshAndClean &&
            hasNeuralBoardDisagreement(currentObs!.probs, latestSnap.currentFen);
          const verifiedPosKey = `${latestSnap.gameId ?? ''}|${latestSnap.currentFen}|${latestSnap.pendingOpponent?.move.uci ?? ''}`;
          const suspectedMove =
            neuralDisagreesWithCurrent &&
            !latestSnap.pendingOpponent &&
            latestSnap.phase === 'YOUR_TURN'
              ? findSuspectedMove(
                  ctx,
                  [doubtSnapshot, snapshotDoubts(ctx, currentObs)],
                  latestSnap.currentFen
                )
              : null;
          const confirmPosition = (learnDoubts = true) => {
            setDisposition('used_position');
            if (learnDoubts) rememberConfirmedDoubts(ctx, doubtSnapshot, latestSnap.currentFen);
          };

          if (!neuralDisagreesWithCurrent) {
            if (resp.confidence >= 0.85) confirmPosition();
            else setDisposition('used_position');
            const shouldHealPendingBefore =
              Boolean(latestSnap.pendingOpponent) &&
              resp.confidence >= 0.85 &&
              (latestSnap.phase === 'MISMATCH_RECOVERY' ||
                hasMeaningfulBoardChange(lastObservationRef.current?.diffScores));
            if (!latestSnap.pendingOpponent || shouldHealPendingBefore) {
              const eng = visionEngineRef.current;
              eng?.setReferenceFrame?.(img, latestSnap.currentFen);
              referenceFrameImageDataRef.current = img;
              referenceFrameFenRef.current = latestSnap.currentFen;
              sawHandSinceRefCaptureRef.current = false;
              haloHoldStartedAtMsRef.current = null;
              prevHaloGrayRef.current = null;
              sm.acknowledgeReferenceFrame();
              captureRefNextFrameRef.current = false;
            }
            consecutiveUnchangedRef.current = 0;
            consecutiveResyncMismatchRef.current = 0;
            uncertainSinceMsRef.current = null;
            lastAiSpokenMismatchFpRef.current = null;
            resyncVerifiedCurrentPosKeyRef.current = verifiedPosKey;
            lastEscalatedAtRef.current = Date.now();
            lastEscalatedFingerprintRef.current = boardFp;
          } else if (resp.confidence >= 0.85 && !hasMeaningfulBoardChange(currentObs?.diffScores)) {
            // ADR-002 Pillar B: high-confidence cloud resync confirmed the position on a flat diff.
            // Keep BEFORE untouched (never poison baseline while neural disagrees), but mark this
            // position verified so chronic oblique neural noise cannot re-trigger resync in a loop.
            // Exception: the phone has just seen a piece change squares. Ask again a few times first.
            const step = suspectedMove
              ? stepSuspectedMove(ctx, suspectedMove, verifiedPosKey)
              : null;
            consecutiveUnchangedRef.current = 0;
            consecutiveResyncMismatchRef.current = 0;
            uncertainSinceMsRef.current = null;
            lastAiSpokenMismatchFpRef.current = null;
            lastEscalatedAtRef.current = Date.now();
            if (step?.action === 'recheck') {
              setDisposition('followup');
              callLog?.note(
                `guard=recheck_${step.n}/${MAX_SUSPECTED_MOVE_RECHECKS} move=${suspectedMove!.uci}`
              );
              hint = null;
              // No fingerprint = the still picture is not held back as "already checked".
              lastEscalatedFingerprintRef.current = null;
              skipEscalationCooldownUpdate = true;
            } else {
              confirmPosition(step?.action !== 'give_up');
              if (step) callLog?.note(`guard=${step.action} move=${suspectedMove!.uci}`);
              hint =
                'Cloud vision confirmed the current position while local neural tracking sees static uncertainty — kept baseline reference.';
              resyncVerifiedCurrentPosKeyRef.current = verifiedPosKey;
              lastEscalatedFingerprintRef.current = boardFp;
            }
          } else {
            setDisposition('discarded_contradicted');
            hint =
              'Cloud vision echoed the current position while local neural tracking sees board changes — kept baseline reference.';
            skipEscalationCooldownUpdate = true;
          }
        } else if (cmp.kind === 'mismatch') {
          if (cmp.conservationViolation) {
            syncKind = 'no_fen';
            setDisposition('discarded_unreadable');
            discrepancies = [];
            hint = `Discarded impossible cloud board read (${cmp.conservationViolation}).`;
            skipEscalationCooldownUpdate = true;
            if (trigger === 'manual') {
              setAiVisionError(hint);
            }
          } else {
            consecutiveResyncMismatchRef.current += 1;
            setDisposition('used_mismatch');
            sm.deferOpponentRepeat(Date.now());
            if (opts?.fromAutoEscalation) {
              const speakDecision = shouldSpeakDisambiguateMismatch({
                phase: latestSnap.phase,
                hint,
                frameDiffSinceLastSpoken: computeFingerprintDiff(
                  lastAiSpokenMismatchFpRef.current,
                  boardFp
                ),
              });
              if (speakDecision.shouldSpeak && speakDecision.text) {
                lastAiSpokenMismatchFpRef.current = boardFp;
                audioManagerRef.current?.playCue({
                  type: 'MISMATCH_WARNING',
                  text: speakDecision.text,
                  priority: 'high',
                  timestamp: Date.now(),
                });
              }
            }
          }
        }
      } else if (
        opponentJustConfirmed &&
        cmp.kind === 'matched_opponent_and_player_move' &&
        cmp.matchedLegalMove &&
        resp.confidence >= 0.85
      ) {
        // User tapped "I Placed It" while this resync was in-flight and had already played their reply.
        if (!isLiveBoardStillMatchingAnalyzedFrame(boardFp)) {
          syncKind = null;
          matchedLegalMove = null;
          lastEscalatedFingerprintRef.current = null;
          lastEscalatedAtRef.current = Date.now() - 6000;
          uncertainSinceMsRef.current = null;
          skipEscalationCooldownUpdate = true;
          setDisposition('discarded_board_changed');
          hint = 'Board changed while verifying — re-checking...';
        } else {
          clearStartSetupIfBlocking();
          const { result, actions } = sm.startPendingSendFromVlm(
            cmp.matchedLegalMove.uci,
            Date.now()
          );
          if (actions.length > 0) executeSyncActions(actions);
          syncSnapshot();
          if (result.ok) {
            startedPendingSend = true;
            setDisposition('used_move');
            syncKind = 'matched_legal_move';
            resultFen = latestSnap.currentFen;
            pendingVlmCommitRef.current = {
              uci: cmp.matchedLegalMove.uci,
              fenAfter: cmp.matchedLegalMove.fenAfter,
              frameImg: img,
              fp: boardFp,
            };
            uncertainSinceMsRef.current = null;
            lastAiSpokenMismatchFpRef.current = null;
            consecutiveUnchangedRef.current = 0;
            consecutiveResyncMismatchRef.current = 0;
            hint = `AI detected ${cmp.matchedLegalMove.san} (${cmp.matchedLegalMove.from} → ${cmp.matchedLegalMove.to}) — sending...`;
          } else {
            syncKind = null;
            matchedLegalMove = null;
            skipEscalationCooldownUpdate = true;
          }
        }
      } else {
        // Game state changed while resync was in-flight: never stamp old boardFp onto new state!
        setDisposition('discarded_stale');
        skipEscalationCooldownUpdate = true;
      }
    } else if (mode !== 'calibrate' && resp.handPresent && opts?.fromAutoEscalation) {
      lastEscalatedFingerprintRef.current = null;
      lastEscalatedAtRef.current = Date.now() - 6000;
      uncertainSinceMsRef.current = null;
      skipEscalationCooldownUpdate = true;
      sm.deferOpponentRepeat(Date.now());
    }

    if (trigger === 'manual') {
      const cueSnap = sm!.getSnapshot();
      const cueStateStillCurrent =
        cueSnap.gameId === snap.gameId &&
        cueSnap.currentFen === snap.currentFen &&
        (cueSnap.pendingOpponent?.move.uci ?? null) === (snap.pendingOpponent?.move.uci ?? null);
      if (!resp.boardVisible) {
        const issueMsg = resp.issues[0] ?? 'Chessboard not clearly visible in camera frame.';
        setAiVisionError(issueMsg);
      } else if (resp.handPresent) {
        setAiVisionError('Hand detected over the board — remove hand and try again.');
      } else if (
        mode !== 'calibrate' &&
        hint &&
        !startedPendingSend &&
        syncKind !== 'no_fen' &&
        cueStateStillCurrent
      ) {
        audioManagerRef.current?.playCue({
          type: syncKind === 'mismatch' ? 'MISMATCH_WARNING' : 'GAME_EVENT',
          text: hint,
          priority: syncKind === 'mismatch' ? 'high' : 'normal',
          timestamp: Date.now(),
        });
      }
    }

    setAiVisionLastResult({
      mode,
      trigger,
      timestamp: Date.now(),
      latencyMs: totalLatencyMs,
      model: resp.model,
      boardVisible: resp.boardVisible,
      handPresent: resp.handPresent,
      orientation: resp.orientation,
      confidence: resp.confidence,
      cornersUpdated,
      refinedLocally,
      meanRefinementShift,
      issues: resp.issues,
      fenPlacement: resp.fenPlacement,
      syncKind,
      discrepancies,
      matchedLegalMove,
      hint,
      fallbackUsed: Boolean(resp.fallbackUsed),
      fallbackFromModel: resp.fallbackFromModel ?? null,
      shadowComparison: resp.shadowComparison ?? null,
      fen: resultFen,
      gameId: snap.gameId,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    callLog?.failed(err);
    setAiVisionError(msg);
    if (opts?.fromAutoEscalation) {
      aiEscalationFailedRef.current = true;
      // Apply cooldown on transient error, but NEVER lock out retries via same_frame!
      lastEscalatedAtRef.current = Date.now();
      lastEscalatedFingerprintRef.current = null;
      skipEscalationCooldownUpdate = true;
    }
  } finally {
    const finishedAt = Date.now();
    lastAiRunAtRef.current = finishedAt;
    if (opts?.fromAutoEscalation && !skipEscalationCooldownUpdate && boardFp) {
      lastEscalatedAtRef.current = finishedAt;
      lastEscalatedFingerprintRef.current = boardFp;
    }
    aiVisionBusyRef.current = false;
    setAiVisionBusy(null);
    callLog?.flush();
  }
}
