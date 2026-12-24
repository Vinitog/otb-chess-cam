import type {
  BoardObservation,
  BoardVisionEngine,
} from '../../types/index.ts';
import {
  buildVlmLocalSignals,
  chooseVlmEscalationMode,
  computeBoardFingerprint,
  computeBoardOuterHaloMetrics,
  computeFingerprintDiff,
  computeObservationSquareChangeScores,
  detectCameraShiftFromObservation,
  FLAT_DIFF_RESYNC_MIN_MS,
  evaluateNeuralMoveOrDesync,
  hasMeaningfulBoardChange,
  hasNeuralBoardDisagreement,
  hasObservationBoardChange,
  shouldAutoEscalateToVlm,
  shouldDeferEscalationForHalo,
  SLOW_MOTION_SETTLE_THRESHOLD,
} from '../../cv/index.ts';
import {
  extractSquareHeatmap,
} from '../cameraUtils.ts';

import {
  DEFAULT_BOARD_SETUP_CHECK,
} from './types.ts';

import type { ControllerCtx } from './context.ts';
import { getKnownDoubts } from './knownDoubts.ts';
import { recordSightings } from './replyGuard.ts';
import type { VisionFrameContext } from '../../types/index.ts';
import type { GameSyncStateMachine } from '../../core/gameSyncStateMachine.ts';

/**
 * Handle one processed camera frame: reference capture, observation/heatmap state, pre-game setup auto-recheck, state-machine feed, pending VLM commit verification and AI auto-escalation scheduling.
 *
 * Moved verbatim out of useOtbGameController.ts (ADR-001); only the ctx / scope
 * destructuring header was added. `scope` carries the effect-local values the body closed over.
 */
export function handleFrameObservation(ctx: ControllerCtx, scope: { cancelled: boolean; sm: GameSyncStateMachine; shouldCaptureRef: boolean; frameCtx: VisionFrameContext; imageData: ImageData; reqEngine: BoardVisionEngine; reqGameId: string | null; reqPosKey: string; frameStartMs: number }, obs: BoardObservation) {
  const {
    audioManagerRef,
    visionLatencyTrackerRef,
    visionEngineRef,
    streamRef,
    captureRefNextFrameRef,
    engineIdRef,
    cornersRef,
    isBoardCalibratedRef,
    aiVisionSettingsRef,
    aiVisionBusyRef,
    lastObservationRef,
    lastCleanFrameRef,
    referenceFrameImageDataRef,
    referenceFrameFenRef,
    uncertainSinceMsRef,
    lastEscalatedAtRef,
    lastEscalatedFingerprintRef,
    lastEscalationPosKeyRef,
    aiEscalationFailedRef,
    lastAiSpokenMismatchFpRef,
    consecutiveUnchangedRef,
    consecutiveResyncMismatchRef,
    resyncVerifiedCurrentPosKeyRef,
    lastHandSeenAtMsRef,
    haloHoldStartedAtMsRef,
    prevHaloGrayRef,
    sawHandSinceRefCaptureRef,
    cameraShiftSinceMsRef,
    lastAutoRecalibrateAtRef,
    pendingVlmCommitRef,
    runAiVisionTaskRef,
    runAiDisambiguateRef,
    boardSetupCheckRef,
    pendingStartSetupCheckGameIdRef,
    setupMismatchFingerprintRef,
    setupRecheckChangedSinceMsRef,
    lastSetupCheckAtRef,
    proactivePreGameCheckPendingRef,
    runStartSetupCheckRef,
    setSnapshot,
    setCornersState,
    setLastObservation,
    setLastHeatmap,
    setAiVisionError,
    setCameraShiftDetected,
    setAiVisionLastResult,
    setBoardSetupCheck,
  } = ctx;
  const { executeSyncActions } = ctx.ports;
  const { cancelled, sm, shouldCaptureRef, frameCtx, imageData, reqEngine, reqGameId, reqPosKey, frameStartMs } = scope;

  if (cancelled || visionEngineRef.current !== reqEngine || !streamRef.current) {
    return;
  }

  const currentSnap = sm.getSnapshot();
  const frameNowMs = Date.now();
  if (obs.isHandPresent) {
    lastHandSeenAtMsRef.current = frameNowMs;
    sawHandSinceRefCaptureRef.current = true;
  } else if (obs.motionScore >= 0.1) {
    sawHandSinceRefCaptureRef.current = true;
  }
  const frameLatencyMs =
    (typeof performance !== 'undefined' ? performance.now() : Date.now()) - frameStartMs;
  if (currentSnap.phase !== 'GAME_OVER') {
    visionLatencyTrackerRef.current?.recordFrame(frameLatencyMs, {
      engineId: engineIdRef.current,
      isHandPresent: obs.isHandPresent,
    });
  }

  const isStillCleanFrame = !obs.isHandPresent && obs.motionScore <= 0.12;
  const requiresDiffForRef =
    engineIdRef.current === 'classical-diff' || engineIdRef.current === 'hybrid-neural';
  const hasConfidentBoardRead =
    obs.confidence >= 0.35 &&
    (requiresDiffForRef ? obs.diffScores != null : obs.diffScores != null || obs.probs != null);
  if (
    shouldCaptureRef &&
    !currentSnap.awaitingBoardRestore &&
    isStillCleanFrame &&
    hasConfidentBoardRead &&
    currentSnap.gameId === reqGameId &&
    currentSnap.currentFen === frameCtx.fen
  ) {
    captureRefNextFrameRef.current = false;
    referenceFrameImageDataRef.current = imageData;
    referenceFrameFenRef.current = frameCtx.fen;
    sawHandSinceRefCaptureRef.current = false;
    haloHoldStartedAtMsRef.current = null;
    prevHaloGrayRef.current = null;
    sm.acknowledgeReferenceFrame();
  }
  if (isStillCleanFrame && hasConfidentBoardRead) {
    lastCleanFrameRef.current = { imageData, timestamp: obs.timestamp };
  }
  if (isStillCleanFrame) recordSightings(ctx, obs);
  setLastObservation(obs);
  lastObservationRef.current = obs;
  setLastHeatmap(extractSquareHeatmap(obs));
  if (
    obs.detectedCorners &&
    !isBoardCalibratedRef.current &&
    (engineIdRef.current === 'neural-wasm' || engineIdRef.current === 'hybrid-neural')
  ) {
    cornersRef.current = obs.detectedCorners;
    setCornersState(obs.detectedCorners);
  }

  // Abort feeding observation if logical game/position changed while processFrame was in-flight
  const currentPosKey = `${currentSnap.gameId ?? ''}|${currentSnap.currentFen}|${currentSnap.phase}|${currentSnap.pendingOpponent?.move.uci ?? ''}`;
  if (currentPosKey !== reqPosKey) {
    return;
  }

  // Silence repetitive opponent-move reminders as soon as a hand enters the frame,
  // but NEVER cut off an active MISMATCH_WARNING ("Wrong move..." / "Illegal move...")
  // while the player is still listening to which square needs to be fixed.
  if (obs.isHandPresent && currentSnap.pendingOpponent) {
    audioManagerRef.current?.cancelSpeechForTypes(['REPEAT_OPPONENT_MOVE']);
  }

  // Pre-game (IDLE) proactive post-calibration verification & auto-recheck after fixing pieces
  if (currentSnap.phase === 'IDLE' && isBoardCalibratedRef.current) {
    if (
      boardSetupCheckRef.current.status === 'mismatch' &&
      boardSetupCheckRef.current.gameId === null
    ) {
      if (isStillCleanFrame && !aiVisionBusyRef.current) {
        const boardFp = computeBoardFingerprint(imageData, cornersRef.current);
        const fpDiff = computeFingerprintDiff(setupMismatchFingerprintRef.current, boardFp);
        const nowMs = Date.now();
        if (fpDiff >= 0.02) {
          if (setupRecheckChangedSinceMsRef.current === null) {
            setupRecheckChangedSinceMsRef.current = nowMs;
          }
          if (
            nowMs - setupRecheckChangedSinceMsRef.current >= 1000 &&
            nowMs - lastSetupCheckAtRef.current >= 4000
          ) {
            setupRecheckChangedSinceMsRef.current = null;
            void runStartSetupCheckRef.current?.(imageData, true, {
              reason: 'pre_game_recheck_auto',
              obs,
            });
          }
        } else {
          setupRecheckChangedSinceMsRef.current = null;
        }
      } else {
        setupRecheckChangedSinceMsRef.current = null;
      }
    } else if (
      proactivePreGameCheckPendingRef.current &&
      isStillCleanFrame &&
      !aiVisionBusyRef.current &&
      aiVisionSettingsRef.current.autoEscalateOnUncertain
    ) {
      proactivePreGameCheckPendingRef.current = false;
      void runStartSetupCheckRef.current?.(imageData, false, {
        reason: 'pre_game_post_calibration',
        obs,
      });
    }
  }

  // While a game-start board setup mismatch is active, pause move tracking so resetting
  // misplaced pieces never submits a phantom move, and automatically re-verify once settled.
  if (
    currentSnap.gameId &&
    boardSetupCheckRef.current.status === 'mismatch' &&
    boardSetupCheckRef.current.gameId === currentSnap.gameId &&
    currentSnap.phase !== 'TIME_SCRAMBLE' &&
    currentSnap.phase !== 'GAME_OVER' &&
    currentSnap.phase !== 'IDLE'
  ) {
    if (isStillCleanFrame && !aiVisionBusyRef.current) {
      const boardFp = computeBoardFingerprint(
        imageData,
        isBoardCalibratedRef.current ? cornersRef.current : null
      );
      const fpDiff = computeFingerprintDiff(setupMismatchFingerprintRef.current, boardFp);
      const nowMs = Date.now();
      if (fpDiff >= 0.02) {
        if (setupRecheckChangedSinceMsRef.current === null) {
          setupRecheckChangedSinceMsRef.current = nowMs;
        }
        if (
          nowMs - setupRecheckChangedSinceMsRef.current >= 1000 &&
          nowMs - lastSetupCheckAtRef.current >= 4000
        ) {
          setupRecheckChangedSinceMsRef.current = null;
          void runStartSetupCheckRef.current?.(imageData, true, {
            reason: 'in_game_recheck_auto',
            obs,
          });
        }
      } else {
        setupRecheckChangedSinceMsRef.current = null;
      }
    } else {
      setupRecheckChangedSinceMsRef.current = null;
    }
    return;
  }

  // Guard VLM-initiated PENDING_SEND during its 1.5s undo window: if the player physically
  // moved/undid pieces relative to the VLM-verified frame (even when local CV cannot classify
  // the change cleanly), cancel immediately instead of committing & poisoning BEFORE!
  if (
    isStillCleanFrame &&
    currentSnap.phase === 'PENDING_SEND' &&
    currentSnap.pendingOutgoing?.source === 'vlm' &&
    pendingVlmCommitRef.current &&
    pendingVlmCommitRef.current.uci === currentSnap.pendingOutgoing.move.uci
  ) {
    const livePendingFp = computeBoardFingerprint(
      imageData,
      isBoardCalibratedRef.current ? cornersRef.current : null
    );
    if (computeFingerprintDiff(pendingVlmCommitRef.current.fp, livePendingFp) >= 0.022) {
      pendingVlmCommitRef.current = null;
      lastEscalatedFingerprintRef.current = null;
      lastEscalatedAtRef.current = Date.now() - 6000;
      uncertainSinceMsRef.current = null;
      const cancelActs = sm.cancelPendingSend(obs.timestamp, {
        reason: 'board_moved_after_cloud',
      });
      if (cancelActs.length > 0) executeSyncActions(cancelActs);
      setSnapshot(sm.getSnapshot());
      return;
    }
  }

  const actions = sm.onObservation(obs);
  if (actions.length > 0) {
    for (const act of actions) {
      if (
        act.type === 'AUDIO_CUE' &&
        (act.cue.type === 'PENDING_SEND_READOUT' ||
          act.cue.type === 'CONFIRM_OPPONENT_PLACED')
      ) {
        visionLatencyTrackerRef.current?.recordLocalMove();
      }
    }
    let verifiedFrameForActions: ImageData | null =
      isStillCleanFrame && hasConfidentBoardRead ? imageData : null;
    const didSubmitMove = actions.some((a) => a.type === 'SUBMIT_MOVE');
    const vlmPending = pendingVlmCommitRef.current;
    if (
      didSubmitMove &&
      currentSnap.phase === 'PENDING_SEND' &&
      vlmPending &&
      vlmPending.uci === currentSnap.pendingOutgoing?.move.uci
    ) {
      if (verifiedFrameForActions) {
        const liveFp = computeBoardFingerprint(
          verifiedFrameForActions,
          isBoardCalibratedRef.current ? cornersRef.current : null
        );
        if (computeFingerprintDiff(vlmPending.fp, liveFp) >= 0.02) {
          verifiedFrameForActions = vlmPending.frameImg;
        }
      } else {
        verifiedFrameForActions = vlmPending.frameImg;
      }
    }
    executeSyncActions(actions, verifiedFrameForActions);
  }
  const nextSnap = sm.getSnapshot();
  if (nextSnap.phase !== 'PENDING_SEND') {
    pendingVlmCommitRef.current = null;
  }
  setSnapshot(nextSnap);
  // After a takeback the board is expected to disagree with currentFen until it is set back:
  // nothing to escalate or recalibrate.
  if (nextSnap.awaitingBoardRestore) return;

  // Kick off one-shot automatic board setup verification on the first clean frame of a new game
  // (fallback for resumed games or when game started bypassing pre-game check)
  if (
    pendingStartSetupCheckGameIdRef.current &&
    pendingStartSetupCheckGameIdRef.current === nextSnap.gameId &&
    isStillCleanFrame &&
    !aiVisionBusyRef.current
  ) {
    pendingStartSetupCheckGameIdRef.current = null;
    if (
      nextSnap.moveHistory.length === 0 &&
      nextSnap.phase !== 'GAME_OVER' &&
      nextSnap.phase !== 'IDLE' &&
      nextSnap.phase !== 'TIME_SCRAMBLE'
    ) {
      void runStartSetupCheckRef.current?.(imageData, false, {
        reason: 'in_game_start_check',
        obs,
      });
    } else {
      setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
    }
  }

  // Hybrid self-healing: when Classical Diff sees global lighting/shadow drift
  // (>=12 mild squares, peak <0.55) while MobileNetV4 confirms every square still
  // matches currentFen, refresh Classical Diff's baseline locally at 0ms / $0!
  if (
    isStillCleanFrame &&
    obs.probs &&
    obs.diffScores &&
    nextSnap.phase === 'YOUR_TURN' &&
    !nextSnap.pendingOpponent &&
    !nextSnap.candidateMove &&
    obs.confidence >= 0.78
  ) {
    let mildDiffCount = 0;
    let peakDiff = 0;
    for (let i = 0; i < obs.diffScores.length; i++) {
      const v = obs.diffScores[i] ?? 0;
      if (v > peakDiff) peakDiff = v;
      if (v >= 0.25) mildDiffCount++;
    }
    if (mildDiffCount >= 12 && peakDiff < 0.55) {
      const probScores = computeObservationSquareChangeScores(
        { probs: obs.probs, diffScores: null },
        nextSnap.currentFen
      );
      let maxProbDisagree = 0;
      if (probScores) {
        for (let i = 0; i < probScores.length; i++) {
          if (probScores[i] > maxProbDisagree) maxProbDisagree = probScores[i];
        }
      }
      if (probScores && maxProbDisagree < 0.35) {
        reqEngine.setReferenceFrame?.(imageData, nextSnap.currentFen);
        referenceFrameImageDataRef.current = imageData;
        referenceFrameFenRef.current = nextSnap.currentFen;
        sawHandSinceRefCaptureRef.current = false;
        haloHoldStartedAtMsRef.current = null;
        prevHaloGrayRef.current = null;
      }
    }
  }

  // Reset auto-escalation cooldown and stale AI sync banner whenever position advances
  const posKey = `${nextSnap.gameId ?? ''}|${nextSnap.currentFen}|${nextSnap.pendingOpponent?.move.uci ?? ''}`;
  if (posKey !== lastEscalationPosKeyRef.current) {
    lastEscalationPosKeyRef.current = posKey;
    uncertainSinceMsRef.current = null;
    lastEscalatedAtRef.current = 0;
    lastEscalatedFingerprintRef.current = null;
    aiEscalationFailedRef.current = false;
    lastAiSpokenMismatchFpRef.current = null;
    consecutiveUnchangedRef.current = 0;
    consecutiveResyncMismatchRef.current = 0;
    resyncVerifiedCurrentPosKeyRef.current = null;
    haloHoldStartedAtMsRef.current = null;
    prevHaloGrayRef.current = null;
    sawHandSinceRefCaptureRef.current = false;
    cameraShiftSinceMsRef.current = null;
    setCameraShiftDetected(false);
    setAiVisionError(null);
    setAiVisionLastResult((prev) => (prev?.mode === 'calibrate' ? prev : null));
  }

  // Event-driven auto-escalation to Hydrogen when local CV is stuck/uncertain
  const nowMs = Date.now();

  // Detect sustained camera/board geometric shift (e.g. bumped phone stand or slid roll-up mat)
  // before running normal move disambiguation. When confirmed for >=1.2s of steady hand-free
  // frames, surface a calm Camera Shifted state and auto-run calibrate_and_sync (max 1/20s).
  const isActivePlayPhase =
    nextSnap.phase === 'YOUR_TURN' ||
    nextSnap.phase === 'AWAITING_OPPONENT_EXECUTION' ||
    nextSnap.phase === 'MISMATCH_RECOVERY';
  if (isBoardCalibratedRef.current && isActivePlayPhase) {
    if (isStillCleanFrame && detectCameraShiftFromObservation(obs, nextSnap.currentFen)) {
      if (cameraShiftSinceMsRef.current === null) {
        cameraShiftSinceMsRef.current = nowMs;
      }
      if (nowMs - cameraShiftSinceMsRef.current >= 1200) {
        setCameraShiftDetected(true);
        const tabVisible =
          typeof document === 'undefined' ? true : document.visibilityState === 'visible';
        if (
          aiVisionSettingsRef.current.autoEscalateOnUncertain &&
          Boolean(streamRef.current) &&
          tabVisible &&
          !aiVisionBusyRef.current &&
          runAiVisionTaskRef.current &&
          nowMs - lastAutoRecalibrateAtRef.current >= 20_000
        ) {
          lastAutoRecalibrateAtRef.current = nowMs;
          lastEscalatedAtRef.current = nowMs;
          void runAiVisionTaskRef.current('calibrate_and_sync', 'periodic', {
            triggerReason: 'auto_camera_shift_recalibrate',
            overrideFrame: imageData,
            fromAutoEscalation: true,
          });
        }
        return;
      }
    } else if (isStillCleanFrame && (obs.rawGlobalDrift ?? 0) < 0.14) {
      cameraShiftSinceMsRef.current = null;
      setCameraShiftDetected(false);
    }
  } else if (!isActivePlayPhase) {
    cameraShiftSinceMsRef.current = null;
    setCameraShiftDetected(false);
  }

  const hasDiffChange = hasMeaningfulBoardChange(obs.diffScores);
  if (hasDiffChange) {
    resyncVerifiedCurrentPosKeyRef.current = null;
  }
  const beforeMatchesCurrent =
    Boolean(referenceFrameImageDataRef.current) &&
    referenceFrameFenRef.current === nextSnap.currentFen;
  const escalationMode = beforeMatchesCurrent
    ? chooseVlmEscalationMode(obs, nextSnap.currentFen)
    : 'resync';

  // ADR-002 Pillar B: when BEFORE matches currentFen and diffScores is flat, suppress spurious
  // blind resyncs caused by chronic oblique neural uncertainty unless a hand/motion crossed
  // the board since baseline capture OR high-confidence neural desync persists >= 4s.
  const isUntouchedFlatDiffResync =
    beforeMatchesCurrent &&
    escalationMode === 'resync' &&
    !hasDiffChange &&
    nextSnap.phase !== 'MISMATCH_RECOVERY';
  // Misreads already present when this view was last confirmed are not evidence of a move.
  const neuralDesync =
    isUntouchedFlatDiffResync && !sawHandSinceRefCaptureRef.current
      ? evaluateNeuralMoveOrDesync(
          obs.probs,
          nextSnap.currentFen,
          nextSnap.pendingOpponent?.move ?? null,
          getKnownDoubts(ctx)
        )
      : null;
  const hasHighBarNeuralDesync = neuralDesync?.fired ?? false;
  const hasBoardChange = hasDiffChange
    ? true
    : isUntouchedFlatDiffResync
      ? (sawHandSinceRefCaptureRef.current || hasHighBarNeuralDesync) &&
        hasNeuralBoardDisagreement(obs.probs, nextSnap.currentFen)
      : hasObservationBoardChange(obs, nextSnap.currentFen);

  const alreadyVerifiedCurrentByResync =
    escalationMode === 'resync' &&
    resyncVerifiedCurrentPosKeyRef.current === posKey &&
    nextSnap.phase !== 'MISMATCH_RECOVERY';
  // ADR-002 Pillar A: reset settle timer while slow hand/piece motion is still active
  const isSlowMotionSettling = obs.motionScore > SLOW_MOTION_SETTLE_THRESHOLD;
  const localUncertain =
    !obs.isHandPresent &&
    !isSlowMotionSettling &&
    !alreadyVerifiedCurrentByResync &&
    (nextSnap.phase === 'MISMATCH_RECOVERY' ||
      (nextSnap.phase === 'YOUR_TURN' && hasBoardChange && !nextSnap.candidateMove) ||
      (nextSnap.phase === 'AWAITING_OPPONENT_EXECUTION' &&
        hasBoardChange &&
        !nextSnap.candidateMove));

  if (localUncertain) {
    // Logged with the call. Taken before the halo check below, which may set the hand flag itself.
    const triggerRule =
      nextSnap.phase === 'MISMATCH_RECOVERY'
        ? 'mismatch_recovery'
        : !beforeMatchesCurrent
          ? 'stale_reference'
          : hasDiffChange
            ? 'pixel_change'
            : (neuralDesync?.rule ??
              (sawHandSinceRefCaptureRef.current ? 'hand_seen' : 'neural_doubt'));
    // ADR-002 Pillar A: bounded outer-halo hand deferral (cloud escalation path only).
    const haloMetrics =
      beforeMatchesCurrent && referenceFrameImageDataRef.current && isBoardCalibratedRef.current
        ? computeBoardOuterHaloMetrics(
            imageData,
            referenceFrameImageDataRef.current,
            cornersRef.current,
            prevHaloGrayRef.current
          )
        : null;
    let haloDeferElapsedMs = 0;
    let haloCapReached = false;
    if (haloMetrics?.valid) {
      prevHaloGrayRef.current = haloMetrics.haloGray;
      if (haloMetrics.haloHandLikely) {
        sawHandSinceRefCaptureRef.current = true;
        if (haloHoldStartedAtMsRef.current === null) {
          haloHoldStartedAtMsRef.current = nowMs;
        }
        haloDeferElapsedMs = Math.max(0, nowMs - haloHoldStartedAtMsRef.current);
        const haloDecision = shouldDeferEscalationForHalo(haloMetrics, haloDeferElapsedMs);
        if (haloDecision.defer) {
          uncertainSinceMsRef.current = null;
          return;
        }
        haloCapReached = haloDecision.reason === 'halo_defer_cap_reached';
      } else {
        haloHoldStartedAtMsRef.current = null;
      }
    } else {
      haloHoldStartedAtMsRef.current = null;
      prevHaloGrayRef.current = null;
    }

    if (uncertainSinceMsRef.current === null) {
      uncertainSinceMsRef.current = nowMs;
    }
    const rawUncertainDurationMs = nowMs - uncertainSinceMsRef.current;
    const uncertainDurationMs = haloCapReached
      ? Math.max(rawUncertainDurationMs, haloDeferElapsedMs)
      : rawUncertainDurationMs;
    const fp = computeBoardFingerprint(
      imageData,
      isBoardCalibratedRef.current ? cornersRef.current : null
    );
    const fpDiff = computeFingerprintDiff(lastEscalatedFingerprintRef.current, fp);
    // If the physical board genuinely changed after an earlier escalation, allow a prompt re-check
    // while keeping the full 8s cooldown + same_frame dedupe for static frames. With 3x3
    // homography-warped board fingerprints, stationary jitter stays <= 0.008 while real
    // single-piece moves score >= 0.025, so backoff thresholds (0.022-0.025) block stationary
    // resync loops without ever locking out a real piece move or mismatch fix.
    const effectiveCooldownMs = fpDiff >= 0.022 ? 2500 : 8000;
    const effectiveMinFrameDiff =
      consecutiveUnchangedRef.current >= 2
        ? 0.025
        : consecutiveResyncMismatchRef.current >= 1
          ? 0.022
          : 0.015;
    const gate = shouldAutoEscalateToVlm({
      enabled: aiVisionSettingsRef.current.autoEscalateOnUncertain,
      cameraActive: Boolean(streamRef.current),
      tabVisible:
        typeof document === 'undefined' ? true : document.visibilityState === 'visible',
      isBusy: aiVisionBusyRef.current,
      isHandPresent: obs.isHandPresent,
      phase: nextSnap.phase,
      uncertainDurationMs,
      nowMs,
      lastEscalatedAtMs: lastEscalatedAtRef.current,
      frameDiffSinceLastEscalation: fpDiff,
      cooldownMs: effectiveCooldownMs,
      minFrameDiff: effectiveMinFrameDiff,
      minUncertainMsOverride:
        hasHighBarNeuralDesync && !sawHandSinceRefCaptureRef.current
          ? FLAT_DIFF_RESYNC_MIN_MS
          : undefined,
    });
    if (gate.shouldRun) {
      const localSignals = buildVlmLocalSignals({
        obs,
        referenceFen: nextSnap.currentFen,
        pendingOpponentUci: nextSnap.pendingOpponent?.move.uci ?? null,
        phase: nextSnap.phase,
        haloMetrics,
        uncertainMs: uncertainDurationMs,
        msSinceLastHand:
          lastHandSeenAtMsRef.current > 0
            ? Math.max(0, nowMs - lastHandSeenAtMsRef.current)
            : undefined,
        haloDeferMs: haloDeferElapsedMs,
        sawHandSinceRef: sawHandSinceRefCaptureRef.current,
        knownDoubts: getKnownDoubts(ctx),
        triggerRule,
        triggerMove: neuralDesync?.move,
      });
      if (escalationMode === 'resync' && runAiVisionTaskRef.current) {
        lastEscalatedAtRef.current = nowMs;
        lastEscalatedFingerprintRef.current = fp;
        void runAiVisionTaskRef.current('resync', 'periodic', {
          triggerReason: beforeMatchesCurrent
            ? 'escalate_resync_diff_flat'
            : 'escalate_resync_stale_before',
          overrideFrame: imageData,
          fromAutoEscalation: true,
          localSignals,
          obs,
        });
      } else if (runAiDisambiguateRef.current) {
        void runAiDisambiguateRef.current(imageData, obs, { localSignals });
      }
    }
  } else {
    uncertainSinceMsRef.current = null;
    haloHoldStartedAtMsRef.current = null;
    prevHaloGrayRef.current = null;
    if (
      isStillCleanFrame &&
      !hasBoardChange &&
      (nextSnap.phase === 'YOUR_TURN' || nextSnap.phase === 'AWAITING_OPPONENT_EXECUTION')
    ) {
      lastAiSpokenMismatchFpRef.current = null;
    }
  }
}
