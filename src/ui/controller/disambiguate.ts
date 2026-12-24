import {
  PieceClassIndex,
  type BoardObservation,
  type MoveDetail,
} from '../../types/index.ts';
import {
  enumerateLegalMoves,
  resolveUciMove,
  squareToIndex,
} from '../../core/legalMoveTracker.ts';
import {
  expandPieceCodesInText,
} from '../../audio/index.ts';
import {
  buildShadowLogEntry,
  buildVlmLocalSignals,
  computeBoardFingerprint,
  computeFingerprintDiff,
  computeObservationSquareChangeScores,
  computePerspectiveLeanAxis,
  encodeBoardComparisonForVlm,
  extractDisambiguationChangedSquares,
  hasUnexplainedExtraBoardChange,
  inferUprightPanelOrientation,
  isConvexQuad,
  isVlmCameraShiftReported,
  requestVisionProxy,
  resolveOpponentVlmDisambiguation,
  shouldSpeakDisambiguateMismatch,
  verifyVlmMoveAgainstLocalDiff,
  type VlmLocalSignals,
  type VlmSyncMatchKind,
} from '../../cv/index.ts';

import {
  AI_SHADOW_LOG_STORAGE_KEY,
  MAX_SHADOW_LOG_ENTRIES,
} from './persistence.ts';

import type { ControllerCtx } from './context.ts';
import { getKnownDoubts, snapshotDoubts } from './knownDoubts.ts';
import type { CleanAnchor } from './replyGuard.ts';
import { startVisionCallLog, type VisionCallLog } from './visionCallLog.ts';

/**
 * A cloud move is asked about again when the cloud was at least this sure, the phone sees the piece
 * gone from its old square, and only the phone's "new square looks empty" stood in the way.
 * Bounded, because each re-check is a paid cloud call.
 */
const RETRY_MIN_CLOUD_CONFIDENCE = 0.95;
const RETRY_MIN_ORIGIN_EMPTY = 0.9;
export const MAX_REJECTED_MOVE_RETRIES = 3;

/**
 * VLM disambiguation of an uncertain opponent / player move from a single frame, verified against the local diff before committing.
 *
 * Moved verbatim out of useOtbGameController.ts (ADR-001): the body below is the original
 * useCallback body; only the ctx destructuring header was added. Original deps: [executeSyncActions, isLiveBoardStillMatchingAnalyzedFrame, syncSnapshot].
 */
export async function runAiDisambiguateImpl(
  ctx: ControllerCtx,
  frameImg: ImageData,
  obs: BoardObservation,
  opts?: { trigger?: 'manual' | 'periodic'; triggerReason?: string; localSignals?: VlmLocalSignals }
) {
  const {
    stateMachineRef,
    audioManagerRef,
    visionEngineRef,
    streamRef,
    cameraReqIdRef,
    captureRefNextFrameRef,
    cornersRef,
    isBoardCalibratedRef,
    orientationRef,
    aiVisionBusyRef,
    lastAiRunAtRef,
    lastAiFingerprintRef,
    referenceFrameImageDataRef,
    referenceFrameFenRef,
    uncertainSinceMsRef,
    lastEscalatedAtRef,
    lastEscalatedFingerprintRef,
    aiEscalationFailedRef,
    lastAiSpokenMismatchFpRef,
    consecutiveUnchangedRef,
    consecutiveResyncMismatchRef,
    rejectedCloudMoveRetryRef,
    haloHoldStartedAtMsRef,
    prevHaloGrayRef,
    sawHandSinceRefCaptureRef,
    lastAutoRecalibrateAtRef,
    pendingVlmCommitRef,
    runAiVisionTaskRef,
    setAiVisionBusy,
    setAiVisionError,
    setCameraShiftDetected,
    setAiVisionLastResult,
    setAiVisionCallCount,
    setShadowComparisonLog,
  } = ctx;
  const { executeSyncActions, syncSnapshot, isLiveBoardStillMatchingAnalyzedFrame } = ctx.ports;

  if (aiVisionBusyRef.current) return;

  const trigger = opts?.trigger ?? 'periodic';
  const sm = stateMachineRef.current!;
  const snap = sm.getSnapshot();
  const startCameraReqId = cameraReqIdRef.current;
  const fp = computeBoardFingerprint(
    frameImg,
    isBoardCalibratedRef.current ? cornersRef.current : null
  );

  // Silence repetitive opponent-move reminders and push back repeat timer, but NEVER
  // chop off an active MISMATCH_WARNING ("Wrong move..." / "Illegal move...") mid-sentence!
  audioManagerRef.current?.cancelSpeechForTypes(['REPEAT_OPPONENT_MOVE']);
  sm.deferOpponentRepeat(Date.now());

  aiVisionBusyRef.current = true;
  lastEscalatedAtRef.current = Date.now();
  lastEscalatedFingerprintRef.current = fp;
  setAiVisionBusy(trigger === 'manual' ? 'resync' : 'escalate');
  if (trigger === 'manual') {
    setAiVisionError(null);
  }

  // Taken now, so the reading is stored with the camera view it was made in.
  const frameReading = snapshotDoubts(ctx, obs);
  let cleanAnchor: CleanAnchor | null = null;
  let shouldTriggerFollowUpResync = false;
  let followUpResyncMode: 'resync' | 'calibrate_and_sync' = 'resync';
  let followUpResyncReason = 'followup_resync_extra_diff';
  let followUpResyncTrigger: 'manual' | 'periodic' = 'periodic';
  let skipEscalationCooldownUpdate = false;
  let callLog: VisionCallLog | null = null;
  try {
    const { dataUrl, hasBeforeAfterSplit } = encodeBoardComparisonForVlm(
      referenceFrameImageDataRef.current,
      frameImg,
      cornersRef.current,
      { showSquareLabels: true }
    );

    const pendingMove = snap.pendingOpponent?.move ?? null;
    // Always supply legal moves: during opponent verification this lets Cloud Vision detect
    // fast play where the user executed BOTH the opponent's move and their own reply.
    const legalMovesList = pendingMove
      ? enumerateLegalMoves(pendingMove.fenAfter).map((m) => `${m.uci} (${m.san})`)
      : enumerateLegalMoves(snap.currentFen).map((m) => `${m.uci} (${m.san})`);
    const effectiveSquareScores = computeObservationSquareChangeScores(obs, snap.currentFen);
    const changedSquaresHint = extractDisambiguationChangedSquares(effectiveSquareScores);

    const hasValidCorners = isConvexQuad(cornersRef.current, 0.01);
    const panelExpectedOrientation = hasValidCorners
      ? inferUprightPanelOrientation(
          cornersRef.current,
          frameImg.width,
          frameImg.height,
          orientationRef.current
        )
      : orientationRef.current;
    const perspectiveLeanAxis = hasValidCorners
      ? computePerspectiveLeanAxis(cornersRef.current, frameImg.width, frameImg.height)
      : undefined;

    const disambiguateReason =
      opts?.triggerReason ??
      `escalate_${pendingMove ? 'opponent' : 'player'}_${snap.phase.toLowerCase()}${changedSquaresHint.length > 0 ? `(${changedSquaresHint.slice(0, 3).join(',')})` : ''}`;
    const localSignals =
      opts?.localSignals ??
      buildVlmLocalSignals({
        obs,
        referenceFen: snap.currentFen,
        pendingOpponentUci: pendingMove?.uci ?? null,
        phase: snap.phase,
        sawHandSinceRef: sawHandSinceRefCaptureRef.current,
        knownDoubts: getKnownDoubts(ctx),
      });
    callLog = startVisionCallLog(ctx, {
      mode: 'disambiguate',
      triggerReason: disambiguateReason,
      localSignals,
    });
    const resp = await requestVisionProxy({
      mode: 'disambiguate',
      imageBase64: dataUrl,
      hasBeforeAfterSplit,
      hasGridOverlay: hasValidCorners,
      perspectiveLeanAxis,
      expectedFen: snap.currentFen,
      expectedOrientation: panelExpectedOrientation,
      pendingOpponentMove: pendingMove
        ? `${pendingMove.uci} (${pendingMove.san})`
        : undefined,
      legalMoves: legalMovesList,
      changedSquaresHint,
      triggerReason: disambiguateReason,
      localSignals,
    });

    aiEscalationFailedRef.current = false;
    setAiVisionError(null);
    setAiVisionCallCount((c) => c + 1);
    lastAiFingerprintRef.current = fp;
    callLog.answered({
      latencyMs: resp.latencyMs,
      outcome: resp.verdict === 'mismatch' ? 'mismatch' : 'ok',
      model: resp.model,
      details: `verdict=${resp.verdict ?? 'none'}${resp.detectedUci ? ` uci=${resp.detectedUci}` : ''}`,
    });

    const shadowEntry = buildShadowLogEntry(resp);
    if (shadowEntry) {
      setShadowComparisonLog((prev) => {
        const next = [...prev, shadowEntry].slice(-MAX_SHADOW_LOG_ENTRIES);
        try {
          window.localStorage?.setItem(AI_SHADOW_LOG_STORAGE_KEY, JSON.stringify(next));
        } catch {
          // Ignore storage quota errors
        }
        return next;
      });
    }

    // Verify camera/engine and game state did not already advance or exit play while waiting for AI
    if (
      !streamRef.current ||
      cameraReqIdRef.current !== startCameraReqId
    ) {
      callLog.disposition = 'discarded_camera_changed';
      skipEscalationCooldownUpdate = true;
      return;
    }

    const latestSnap = sm.getSnapshot();
    const opponentJustConfirmed = Boolean(
      snap.pendingOpponent &&
        latestSnap.gameId === snap.gameId &&
        !latestSnap.pendingOpponent &&
        latestSnap.phase === 'YOUR_TURN' &&
        latestSnap.currentFen === snap.pendingOpponent.move.fenAfter
    );
    const stateUnchanged =
      latestSnap.gameId === snap.gameId &&
      latestSnap.currentFen === snap.currentFen &&
      (latestSnap.pendingOpponent?.move.uci ?? null) ===
        (snap.pendingOpponent?.move.uci ?? null) &&
      latestSnap.phase !== 'PENDING_SEND' &&
      latestSnap.phase !== 'TIME_SCRAMBLE' &&
      latestSnap.phase !== 'GAME_OVER' &&
      latestSnap.phase !== 'IDLE';

    if (!stateUnchanged && !opponentJustConfirmed) {
      callLog.disposition = 'discarded_stale';
      skipEscalationCooldownUpdate = true;
      return;
    }

    const verdict = resp.verdict ?? null;
    let syncKind: VlmSyncMatchKind | null = null;
    let matchedLegalMove: MoveDetail | null = null;
    let hint = resp.suggestedHint ? expandPieceCodesInText(resp.suggestedHint) : null;
    let abortedDueToBoardChange = false;
    if (!resp.boardVisible) {
      callLog.disposition = 'discarded_unreadable';
    } else if (resp.confidence < 0.72) {
      callLog.disposition = 'discarded_low_confidence';
    }

    if (opponentJustConfirmed) {
      // User tapped "I Placed It" while this disambiguate call was in-flight.
      // Rescue a verified combo reply (e.g. 4...dxc4 + 5.e4) instead of discarding it!
      if (
        !resp.handPresent &&
        verdict === 'matched_opponent_and_player_move' &&
        resp.detectedUci &&
        resp.confidence >= 0.85 &&
        snap.pendingOpponent
      ) {
        const resolvedReply = resolveUciMove(latestSnap.currentFen, resp.detectedUci);
        if (resolvedReply) {
          const replyCheck = verifyVlmMoveAgainstLocalDiff(
            resolvedReply,
            effectiveSquareScores,
            obs.perspectiveBleedDir,
            {
              allowRecaptureOnSquare: snap.pendingOpponent.move.to,
              probs: obs.probs,
              knownCompanionMoves: [snap.pendingOpponent.move],
            }
          );
          const hasExtraUnexplained = hasUnexplainedExtraBoardChange(
            [snap.pendingOpponent.move, resolvedReply],
            effectiveSquareScores,
            obs.perspectiveBleedDir,
            {
              probs: obs.probs,
              referenceFenAfter: resolvedReply.fenAfter,
              vlmConfidence: resp.confidence,
            }
          );
          if (replyCheck.supported && !hasExtraUnexplained) {
            if (!isLiveBoardStillMatchingAnalyzedFrame(fp)) {
              abortedDueToBoardChange = true;
              callLog.disposition = 'discarded_board_changed';
              lastEscalatedFingerprintRef.current = null;
              lastEscalatedAtRef.current = Date.now() - 6000;
              uncertainSinceMsRef.current = null;
              skipEscalationCooldownUpdate = true;
              hint = 'Board changed while verifying — re-checking...';
            } else {
              const { result, actions } = sm.startPendingSendFromVlm(
                resolvedReply.uci,
                Date.now()
              );
              if (actions.length > 0) executeSyncActions(actions);
              syncSnapshot();
              if (result.ok) {
                callLog.disposition = 'used_move';
                syncKind = 'matched_legal_move';
                matchedLegalMove = resolvedReply;
                pendingVlmCommitRef.current = {
                  uci: resolvedReply.uci,
                  fenAfter: resolvedReply.fenAfter,
                  frameImg,
                  fp,
                };
                uncertainSinceMsRef.current = null;
                lastAiSpokenMismatchFpRef.current = null;
                consecutiveUnchangedRef.current = 0;
                consecutiveResyncMismatchRef.current = 0;
                hint = `AI detected ${resolvedReply.san} (${resolvedReply.from} → ${resolvedReply.to}) — sending...`;
              } else {
                skipEscalationCooldownUpdate = true;
                return;
              }
            }
          } else {
            callLog.disposition = 'discarded_contradicted';
            skipEscalationCooldownUpdate = true;
            return;
          }
        } else {
          callLog.disposition = 'discarded_contradicted';
          skipEscalationCooldownUpdate = true;
          return;
        }
      } else {
        callLog.disposition = 'discarded_stale';
        skipEscalationCooldownUpdate = true;
        return;
      }
    } else if (!resp.boardVisible && trigger === 'manual') {
      setAiVisionError(resp.issues[0] ?? 'Chessboard not clearly visible in camera frame.');
    } else if (
      (verdict === 'matched_opponent_move' ||
        verdict === 'matched_opponent_and_player_move') &&
      resp.confidence >= 0.72 &&
      latestSnap.pendingOpponent
    ) {
      consecutiveUnchangedRef.current = 0;
      const oppMove = latestSnap.pendingOpponent.move;
      const decision = resolveOpponentVlmDisambiguation({
        verdict,
        confidence: resp.confidence,
        detectedUci: resp.detectedUci,
        opponentMove: oppMove,
        diffScores: effectiveSquareScores,
        perspectiveBleedDir: obs.perspectiveBleedDir,
        localMismatchHint: latestSnap.mismatch?.hint,
        probs: obs.probs,
      });

      if (decision.action === 'confirm_opponent_and_pending_send' && decision.replyMove) {
        if (!isLiveBoardStillMatchingAnalyzedFrame(fp)) {
          // Physical board changed while disambiguate was in-flight (e.g. user took back reply
          // after an earlier mismatch warning) — discard stale move so we never poison BEFORE!
          abortedDueToBoardChange = true;
          callLog.disposition = 'discarded_board_changed';
          lastEscalatedFingerprintRef.current = null;
          lastEscalatedAtRef.current = Date.now() - 6000;
          uncertainSinceMsRef.current = null;
          skipEscalationCooldownUpdate = true;
          hint = 'Board changed while verifying — re-checking...';
        } else {
          // Route through cancelable PENDING_SEND (spoken readout + 1.5s undo window + Cancel)
          // rather than silently committing immediately.
          syncKind = 'matched_opponent_and_player_move';
          matchedLegalMove = decision.replyMove;
          const { result, actions } = sm.confirmOpponentAndStartPendingSend(
            decision.replyMove.uci,
            Date.now(),
            'vlm'
          );
          if (actions.length > 0) executeSyncActions(actions);
          syncSnapshot();
          if (result.ok) {
            callLog.disposition = 'used_move';
            pendingVlmCommitRef.current = {
              uci: decision.replyMove.uci,
              fenAfter: decision.replyMove.fenAfter,
              frameImg,
              fp,
            };
            uncertainSinceMsRef.current = null;
            lastAiSpokenMismatchFpRef.current = null;
            consecutiveResyncMismatchRef.current = 0;
            hint = `AI confirmed opponent's ${oppMove.san} — sending ${decision.replyMove.san}.`;
          }
        }
      } else if (decision.action === 'confirm_opponent') {
        syncKind = 'matched_opponent_move';
        matchedLegalMove = oppMove;
        const actions = sm.confirmOpponentMoveManually(Date.now());
        callLog.disposition = 'used_move';
        executeSyncActions(actions, frameImg);
        syncSnapshot();
        uncertainSinceMsRef.current = null;
        lastEscalatedAtRef.current = 0;
        lastEscalatedFingerprintRef.current = null;
        lastAiSpokenMismatchFpRef.current = null;
        consecutiveResyncMismatchRef.current = 0;
        skipEscalationCooldownUpdate = true;
        if (verdict === 'matched_opponent_and_player_move') {
          hint = `Confirmed opponent's ${oppMove.san} on the board.`;
        }
      } else if (decision.action === 'needs_resync') {
        // Opponent move occurred, but local diff also shows unexplained changes outside the
        // move footprint (e.g. a fast player reply missed by VLM, or a poisoned BEFORE reference).
        // Keep the BEFORE reference intact and run a blind single-frame resync directly on `frameImg`.
        syncKind = null;
        matchedLegalMove = null;
        hint = 'Verifying full board state...';
        sm.deferOpponentRepeat(Date.now());
        shouldTriggerFollowUpResync = true;
        // The opponent's move is in this frame. If the player replies before the follow-up looks,
        // this frame is still a clean BEFORE for that reply.
        cleanAnchor = { frame: frameImg, reading: frameReading };
        if (trigger === 'manual') {
          followUpResyncTrigger = 'manual';
          followUpResyncReason = 'manual_rescan_fallback_needs_resync';
        }
        skipEscalationCooldownUpdate = true;
      } else if (decision.action === 'reject_mismatch') {
        // Local physical diff contradicts VLM's opponent confirmation (e.g. pawn placed on d6
        // instead of e6, or bishop missing from e7): keep reference frame untouched and warn!
        callLog.disposition = 'discarded_contradicted';
        syncKind = 'mismatch';
        matchedLegalMove = null;
        hint = decision.mismatchHint;
        sm.deferOpponentRepeat(Date.now());
        const speakDecision = shouldSpeakDisambiguateMismatch({
          phase: latestSnap.phase,
          hint: decision.mismatchHint,
          frameDiffSinceLastSpoken: computeFingerprintDiff(
            lastAiSpokenMismatchFpRef.current,
            fp
          ),
        });
        if (speakDecision.shouldSpeak && speakDecision.text) {
          lastAiSpokenMismatchFpRef.current = fp;
          audioManagerRef.current?.playCue({
            type: 'MISMATCH_WARNING',
            text: speakDecision.text,
            priority: 'high',
            timestamp: Date.now(),
          });
        } else if (trigger === 'manual' && hint) {
          audioManagerRef.current?.playCue({
            type: 'MISMATCH_WARNING',
            text: hint,
            priority: 'high',
            timestamp: Date.now(),
          });
        }
      } else {
        // Untouched board with glare/noise where VLM falsely claimed opponent moved
        callLog.disposition = 'discarded_contradicted';
        syncKind = 'matched_current';
        matchedLegalMove = null;
        hint = null;
        uncertainSinceMsRef.current = null;
        sm.deferOpponentRepeat(Date.now());
        if (trigger === 'manual') {
          shouldTriggerFollowUpResync = true;
          followUpResyncTrigger = 'manual';
          followUpResyncReason = 'manual_rescan_fallback_unchanged';
          skipEscalationCooldownUpdate = true;
        }
      }
    } else if (
      verdict === 'matched_legal_move' &&
      resp.detectedUci &&
      latestSnap.phase === 'YOUR_TURN'
    ) {
      consecutiveUnchangedRef.current = 0;
      const resolved = resolveUciMove(latestSnap.currentFen, resp.detectedUci);
      if (resolved) {
        const diffCheck = verifyVlmMoveAgainstLocalDiff(
          resolved,
          effectiveSquareScores,
          obs.perspectiveBleedDir,
          { probs: obs.probs }
        );
        if (resp.confidence >= 0.78 && diffCheck.supported) {
          if (!isLiveBoardStillMatchingAnalyzedFrame(fp)) {
            abortedDueToBoardChange = true;
            callLog.disposition = 'discarded_board_changed';
            lastEscalatedFingerprintRef.current = null;
            lastEscalatedAtRef.current = Date.now() - 6000;
            uncertainSinceMsRef.current = null;
            skipEscalationCooldownUpdate = true;
            hint = 'Board changed while verifying — re-checking...';
          } else {
            syncKind = 'matched_legal_move';
            matchedLegalMove = resolved;
            // Route through spoken, cancelable PENDING_SEND ("Sending ..." + 1.5s Cancel window)
            // instead of silently submitting immediately.
            const { result, actions } = sm.startPendingSendFromVlm(resolved.uci, Date.now());
            if (actions.length > 0) executeSyncActions(actions);
            syncSnapshot();
            if (result.ok) {
              callLog.disposition = 'used_move';
              pendingVlmCommitRef.current = {
                uci: resolved.uci,
                fenAfter: resolved.fenAfter,
                frameImg,
                fp,
              };
              uncertainSinceMsRef.current = null;
              lastAiSpokenMismatchFpRef.current = null;
              consecutiveResyncMismatchRef.current = 0;
              hint = `AI detected ${resolved.san} (${resolved.from} → ${resolved.to}) — sending...`;
            }
          }
        } else {
          // Reject unverified hallucination (e.g. single-square flicker where destination had 0 diff or empty neural)
          callLog.disposition = diffCheck.supported
            ? 'discarded_low_confidence'
            : 'discarded_contradicted';
          if (!diffCheck.supported) callLog.note(`rejected=${diffCheck.reason}`);
          syncKind = 'matched_current';
          matchedLegalMove = null;
          hint = null;
          uncertainSinceMsRef.current = null;
          if (trigger === 'manual') {
            shouldTriggerFollowUpResync = true;
            followUpResyncTrigger = 'manual';
            followUpResyncReason = 'manual_rescan_fallback_unverified';
            skipEscalationCooldownUpdate = true;
          } else if (
            diffCheck.reason === 'destination_empty_neural' &&
            resp.confidence >= RETRY_MIN_CLOUD_CONFIDENCE &&
            (obs.probs?.[squareToIndex(resolved.from)]?.[PieceClassIndex.Empty] ?? 0) >=
              RETRY_MIN_ORIGIN_EMPTY
          ) {
            // The piece has clearly left, and only the phone's read of its new square disagrees.
            // Look again shortly even though the picture has not changed. The same checks apply.
            const posKey = `${latestSnap.gameId ?? ''}|${latestSnap.currentFen}`;
            const spent =
              rejectedCloudMoveRetryRef.current?.posKey === posKey
                ? rejectedCloudMoveRetryRef.current.count
                : 0;
            if (spent < MAX_REJECTED_MOVE_RETRIES) {
              rejectedCloudMoveRetryRef.current = { posKey, count: spent + 1 };
              callLog.note(`retry=${spent + 1}/${MAX_REJECTED_MOVE_RETRIES}`);
              // No fingerprint = not held back as the same picture; the short cooldown still applies.
              lastEscalatedFingerprintRef.current = null;
              lastEscalatedAtRef.current = Date.now();
              skipEscalationCooldownUpdate = true;
            }
          }
        }
      }
    } else if (verdict === 'hand_present' || resp.handPresent) {
      callLog.disposition = 'discarded_hand';
      consecutiveUnchangedRef.current = 0;
      // Hand was caught mid-move — allow a prompt retry (~2s) once the hand clears
      // instead of sitting on the full cooldown.
      lastEscalatedFingerprintRef.current = null;
      lastEscalatedAtRef.current = Date.now() - 6000;
      uncertainSinceMsRef.current = null;
      skipEscalationCooldownUpdate = true;
      sm.deferOpponentRepeat(Date.now());
      if (trigger === 'manual') {
        setAiVisionError('Hand detected over the board — remove hand and try again.');
      }
    } else if (
      verdict === 'unchanged' &&
      resp.confidence >= 0.72 &&
      !latestSnap.pendingOpponent &&
      latestSnap.phase === 'YOUR_TURN'
    ) {
      callLog.disposition = 'used_position';
      syncKind = 'matched_current';
      consecutiveUnchangedRef.current += 1;
      if (trigger === 'manual') {
        shouldTriggerFollowUpResync = true;
        followUpResyncTrigger = 'manual';
        followUpResyncReason = 'manual_rescan_fallback_after_unchanged';
        skipEscalationCooldownUpdate = true;
      } else {
        let mildChanged = 0;
        let peakDiff = 0;
        if (obs.diffScores) {
          for (let i = 0; i < obs.diffScores.length; i++) {
            const v = obs.diffScores[i];
            if (v > peakDiff) peakDiff = v;
            if (v >= 0.25) mildChanged++;
          }
        }
        const isGlobalLightingDrift = Boolean(obs.diffScores) && mildChanged >= 12 && peakDiff < 0.55;
        const isHandClearedFromBefore =
          resp.confidence >= 0.9 &&
          !resp.handPresent &&
          (/\b(hand|arm|finger)\b/i.test(hint || '') ||
            consecutiveUnchangedRef.current === 2);
        if (isGlobalLightingDrift || isHandClearedFromBefore) {
          const eng = visionEngineRef.current;
          eng?.setReferenceFrame?.(frameImg, latestSnap.currentFen);
          referenceFrameImageDataRef.current = frameImg;
          referenceFrameFenRef.current = latestSnap.currentFen;
          sawHandSinceRefCaptureRef.current = false;
          haloHoldStartedAtMsRef.current = null;
          prevHaloGrayRef.current = null;
          sm.acknowledgeReferenceFrame();
          captureRefNextFrameRef.current = false;
          hint =
            hint ||
            (isGlobalLightingDrift
              ? 'Lighting drift healed — refreshed camera reference.'
              : 'Refreshed clean camera reference.');
        }
      }
      uncertainSinceMsRef.current = null;
      lastAiSpokenMismatchFpRef.current = null;
    } else if (verdict === 'mismatch') {
      consecutiveUnchangedRef.current = 0;
      callLog.disposition = 'used_mismatch';
      syncKind = 'mismatch';
      sm.deferOpponentRepeat(Date.now());
      const speakDecision = shouldSpeakDisambiguateMismatch({
        phase: latestSnap.phase,
        hint,
        frameDiffSinceLastSpoken: computeFingerprintDiff(
          lastAiSpokenMismatchFpRef.current,
          fp
        ),
      });
      if (speakDecision.shouldSpeak && speakDecision.text) {
        lastAiSpokenMismatchFpRef.current = fp;
        audioManagerRef.current?.playCue({
          type: 'MISMATCH_WARNING',
          text: speakDecision.text,
          priority: 'high',
          timestamp: Date.now(),
        });
      } else if (trigger === 'manual' && hint) {
        audioManagerRef.current?.playCue({
          type: 'MISMATCH_WARNING',
          text: hint,
          priority: 'high',
          timestamp: Date.now(),
        });
      }
    } else if (verdict === 'unchanged' && latestSnap.pendingOpponent) {
      callLog.disposition = 'used_position';
      consecutiveUnchangedRef.current += 1;
      sm.deferOpponentRepeat(Date.now());
      if (trigger === 'manual') {
        shouldTriggerFollowUpResync = true;
        followUpResyncTrigger = 'manual';
        followUpResyncReason = 'manual_rescan_fallback_after_unchanged';
        skipEscalationCooldownUpdate = true;
      } else if (
        // Also heal a hand-poisoned BEFORE reference frame while awaiting opponent execution
        resp.confidence >= 0.9 &&
        !resp.handPresent &&
        /\b(hand|arm|finger)\b/i.test(hint || '')
      ) {
        const eng = visionEngineRef.current;
        eng?.setReferenceFrame?.(frameImg, latestSnap.currentFen);
        referenceFrameImageDataRef.current = frameImg;
        referenceFrameFenRef.current = latestSnap.currentFen;
        sawHandSinceRefCaptureRef.current = false;
        haloHoldStartedAtMsRef.current = null;
        prevHaloGrayRef.current = null;
        sm.acknowledgeReferenceFrame();
        captureRefNextFrameRef.current = false;
      }
    }

    const vlmReportedShift =
      !abortedDueToBoardChange &&
      !resp.handPresent &&
      isVlmCameraShiftReported(resp.issues, hint);

    if (vlmReportedShift) {
      setCameraShiftDetected(true);
      const nowShiftMs = Date.now();
      if (trigger === 'manual' || nowShiftMs - lastAutoRecalibrateAtRef.current >= 20_000) {
        lastAutoRecalibrateAtRef.current = nowShiftMs;
        shouldTriggerFollowUpResync = true;
        followUpResyncMode = 'calibrate_and_sync';
        followUpResyncTrigger = trigger;
        followUpResyncReason = 'auto_camera_shift_vlm_recalibrate';
        skipEscalationCooldownUpdate = true;
      }
    }

    if (
      trigger === 'manual' &&
      !abortedDueToBoardChange &&
      resp.boardVisible &&
      !resp.handPresent &&
      verdict !== 'hand_present' &&
      !shouldTriggerFollowUpResync &&
      syncKind !== 'matched_opponent_move' &&
      syncKind !== 'matched_opponent_and_player_move' &&
      syncKind !== 'matched_legal_move' &&
      syncKind !== 'mismatch'
    ) {
      shouldTriggerFollowUpResync = true;
      followUpResyncTrigger = 'manual';
      followUpResyncReason = 'manual_rescan_fallback_inconclusive';
      skipEscalationCooldownUpdate = true;
    }

    if (shouldTriggerFollowUpResync && callLog.disposition !== 'used_move') {
      callLog.disposition = 'followup';
    }

    setAiVisionLastResult({
      mode: 'disambiguate',
      trigger,
      timestamp: Date.now(),
      latencyMs: resp.latencyMs,
      model: resp.model,
      boardVisible: resp.boardVisible,
      handPresent: resp.handPresent,
      orientation: resp.orientation,
      confidence: resp.confidence,
      cornersUpdated: false,
      refinedLocally: false,
      meanRefinementShift: 0,
      issues: resp.issues,
      fenPlacement: resp.fenPlacement,
      syncKind,
      discrepancies: resp.discrepancies,
      matchedLegalMove,
      hint,
      fallbackUsed: Boolean(resp.fallbackUsed),
      fallbackFromModel: resp.fallbackFromModel ?? null,
      shadowComparison: resp.shadowComparison ?? null,
      fen: opponentJustConfirmed ? latestSnap.currentFen : snap.currentFen,
      gameId: snap.gameId,
    });
  } catch (err) {
    // Fallback: if AI escalation fails while in MISMATCH_RECOVERY, unblock local mismatch cue & banner,
    // and apply cooldown without locking out future retries via same_frame.
    callLog?.failed(err);
    aiEscalationFailedRef.current = true;
    lastEscalatedAtRef.current = Date.now();
    lastEscalatedFingerprintRef.current = null;
    skipEscalationCooldownUpdate = true;
    setAiVisionError(err instanceof Error ? err.message : 'AI vision check failed.');
  } finally {
    const finishedAt = Date.now();
    lastAiRunAtRef.current = finishedAt;
    if (!skipEscalationCooldownUpdate) {
      lastEscalatedAtRef.current = finishedAt;
      lastEscalatedFingerprintRef.current = fp;
    }
    aiVisionBusyRef.current = false;
    setAiVisionBusy(null);
    callLog?.flush();
  }

  if (shouldTriggerFollowUpResync && runAiVisionTaskRef.current) {
    const fallbackFrame = isLiveBoardStillMatchingAnalyzedFrame(fp)
      ? frameImg
      : (ctx.ports.captureCurrentFrameImageData?.() ?? frameImg);
    const followUpPromise = runAiVisionTaskRef.current(followUpResyncMode, followUpResyncTrigger, {
      triggerReason: followUpResyncReason,
      overrideFrame: fallbackFrame,
      fromAutoEscalation: followUpResyncTrigger !== 'manual',
      ...(cleanAnchor && fallbackFrame !== frameImg ? { cleanAnchor } : {}),
    });
    if (followUpResyncTrigger === 'manual') {
      await followUpPromise;
    }
  }
}
