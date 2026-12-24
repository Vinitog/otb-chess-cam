import type {
  BoardObservation,
} from '../../types/index.ts';
import {
  STARTING_FEN,
} from '../../core/legalMoveTracker.ts';
import {
  buildShadowLogEntry,
  buildVlmLocalSignals,
  computeBoardFingerprint,
  computeFingerprintDiff,
  computePerspectiveLeanAxis,
  encodeBoardExpectedVsLiveForVlm,
  encodeFrameForVlm,
  evaluateStartBoardSetup,
  inferUprightPanelOrientation,
  isConvexQuad,
  requestVisionProxy,
  spokenPieceClass,
  verifyBoardSetupLocally,
} from '../../cv/index.ts';

import {
  DEFAULT_BOARD_SETUP_CHECK,
} from './types.ts';
import {
  AI_SHADOW_LOG_STORAGE_KEY,
  MAX_SHADOW_LOG_ENTRIES,
} from './persistence.ts';

import type { ControllerCtx } from './context.ts';
import { getKnownDoubts, rememberConfirmedDoubts, snapshotDoubts } from './knownDoubts.ts';
import { startVisionCallLog, type VisionCallLog } from './visionCallLog.ts';

/**
 * Pre-game / game-start board setup verification (local neural first, cloud VLM fallback) and the resulting boardSetupCheck state + launch gating.
 *
 * Moved verbatim out of useOtbGameController.ts (ADR-001): the body below is the original
 * useCallback body; only the ctx destructuring header was added. Original deps: [executeSyncActions,
      isLiveBoardStillMatchingAnalyzedFrame,
      recordVisionInvocation,
      setBoardSetupCheck,
      setPendingStartGameConfig,
      syncSnapshot,].
 */
export async function runStartSetupCheckImpl(
  ctx: ControllerCtx,
  frameImg: ImageData,
      isRecheck: boolean,
      opts?: { reason?: string; obs?: BoardObservation | null }
) {
  const {
    stateMachineRef,
    audioManagerRef,
    visionEngineRef,
    captureRefNextFrameRef,
    cornersRef,
    orientationRef,
    aiVisionBusyRef,
    lastObservationRef,
    referenceFrameImageDataRef,
    referenceFrameFenRef,
    pendingVlmCommitRef,
    boardSetupCheckRef,
    pendingStartSetupCheckGameIdRef,
    setupMismatchFingerprintRef,
    setupRecheckChangedSinceMsRef,
    lastSetupCheckAtRef,
    verifiedSetupFingerprintRef,
    verifiedSetupFrameRef,
    proactivePreGameCheckPendingRef,
    pendingStartGameConfigRef,
    launchPlatformGameRef,
    setAiVisionBusy,
    setAiVisionCallCount,
    setBoardSetupCheck,
    setPendingStartGameConfig,
    setShadowComparisonLog,
    recordVisionInvocation,
  } = ctx;
  const { executeSyncActions, syncSnapshot, isLiveBoardStillMatchingAnalyzedFrame } = ctx.ports;

  if (aiVisionBusyRef.current) return;

  const sm = stateMachineRef.current!;
  const snap = sm.getSnapshot();
  const isPreGame = snap.phase === 'IDLE';
  if (
    !isPreGame &&
    (!snap.gameId || snap.phase === 'GAME_OVER' || snap.phase === 'TIME_SCRAMBLE')
  ) {
    setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
    return;
  }

  const targetGameId = isPreGame ? null : snap.gameId;
  const expectedFen = isPreGame ? STARTING_FEN : snap.currentFen;
  const baseReason =
    opts?.reason ??
    (isPreGame
      ? isRecheck
        ? 'pre_game_recheck'
        : 'pre_game_start_check'
      : isRecheck
        ? 'in_game_recheck'
        : 'in_game_start_check');

  const activeCorners = cornersRef.current;
  const hasValidCorners = isConvexQuad(activeCorners, 0.01);
  const boardFp = computeBoardFingerprint(frameImg, hasValidCorners ? activeCorners : null);

  const maybeAutoLaunchPending = () => {
    if (!isPreGame) return;
    const queued = pendingStartGameConfigRef.current;
    if (queued) {
      setPendingStartGameConfig(null);
      void launchPlatformGameRef.current?.(queued);
    }
  };

  // 1) Cached post-calibration fingerprint fast-path (0ms, $0)
  if (
    isPreGame &&
    !isRecheck &&
    verifiedSetupFingerprintRef.current &&
    computeFingerprintDiff(verifiedSetupFingerprintRef.current, boardFp) < 0.025
  ) {
    recordVisionInvocation({
      timestamp: Date.now(),
      source: 'cached_precheck',
      mode: 'setup_check',
      triggerReason: `${baseReason}:cached_fingerprint`,
      latencyMs: 0,
      outcome: 'ok',
    });
    setBoardSetupCheck({
      status: 'ok',
      gameId: null,
      hint: 'Board setup verified.',
      discrepancies: [],
      checkedAtMs: Date.now(),
      source: 'cached_precheck',
    });
    maybeAutoLaunchPending();
    return;
  }

  // 2) On-device MobileNetV4 64-square fast-path (~0ms, $0)
  const activeObs = opts?.obs ?? lastObservationRef.current;
  const obsFreshAndClean =
    Boolean(activeObs?.probs) &&
    !activeObs!.isHandPresent &&
    Date.now() - activeObs!.timestamp < 2500;
  const doubtSnapshot = snapshotDoubts(ctx, activeObs);
  const localCheck = verifyBoardSetupLocally(
    obsFreshAndClean ? activeObs!.probs : null,
    expectedFen
  );

  if (
    !localCheck.passed &&
    isPreGame &&
    obsFreshAndClean &&
    !baseReason.includes('manual') &&
    localCheck.severeMismatchCount >= 6 &&
    (activeObs?.confidence ?? 0) >= 0.65
  ) {
    verifiedSetupFingerprintRef.current = null;
    verifiedSetupFrameRef.current = null;
    setupMismatchFingerprintRef.current = boardFp;
    setupRecheckChangedSinceMsRef.current = null;
    lastSetupCheckAtRef.current = Date.now();
    const preview = localCheck.severeDiscrepancies
      .slice(0, 4)
      .map(
        (d) =>
          `${d.square} (expected ${spokenPieceClass(d.expected)}, saw ${spokenPieceClass(d.observed)})`
      )
      .join(', ');
    const hint = `Pieces do not look reset to the starting position (${localCheck.severeMismatchCount} differences, e.g. ${preview}).`;
    recordVisionInvocation({
      timestamp: Date.now(),
      source: 'local_neural',
      mode: 'setup_check',
      triggerReason: `${baseReason}:neural_unreset(${localCheck.severeMismatchCount})`,
      latencyMs: 0,
      outcome: 'mismatch',
      details: localCheck.reason,
    });
    setBoardSetupCheck({
      status: 'mismatch',
      gameId: targetGameId,
      hint,
      discrepancies: localCheck.severeDiscrepancies,
      checkedAtMs: Date.now(),
      source: 'local_neural',
    });
    if (isRecheck || Boolean(pendingStartGameConfigRef.current)) {
      audioManagerRef.current?.playCue({
        type: 'MISMATCH_WARNING',
        text: hint,
        priority: 'high',
        timestamp: Date.now(),
      });
    }
    return;
  }

  if (localCheck.passed) {
    rememberConfirmedDoubts(ctx, doubtSnapshot, expectedFen);
    setupMismatchFingerprintRef.current = null;
    setupRecheckChangedSinceMsRef.current = null;
    if (isPreGame) {
      verifiedSetupFingerprintRef.current = boardFp;
      verifiedSetupFrameRef.current = frameImg;
    } else {
      const eng = visionEngineRef.current;
      eng?.setReferenceFrame?.(frameImg, expectedFen);
      referenceFrameImageDataRef.current = frameImg;
      referenceFrameFenRef.current = expectedFen;
      sm.acknowledgeReferenceFrame();
      captureRefNextFrameRef.current = false;
    }
    recordVisionInvocation({
      timestamp: Date.now(),
      source: 'local_neural',
      mode: 'setup_check',
      triggerReason: `${baseReason}:${localCheck.reason}`,
      latencyMs: 0,
      outcome: 'ok',
      details: `mean=${localCheck.meanConfidence.toFixed(2)}`,
    });
    setBoardSetupCheck({
      status: 'ok',
      gameId: targetGameId,
      hint: 'Board setup verified.',
      discrepancies: [],
      checkedAtMs: Date.now(),
      source: 'local_neural',
    });
    if (isRecheck) {
      audioManagerRef.current?.playBoardLockedChime();
      audioManagerRef.current?.playCue({
        type: 'GAME_EVENT',
        text: 'Board setup verified.',
        priority: 'normal',
        timestamp: Date.now(),
      });
    }
    maybeAutoLaunchPending();
    return;
  }

  // 3) Cloud VLM escalation (low reasoning effort -> ~3-5s)
  const triggerReason = `${baseReason}:${localCheck.reason}`;
  const priorCheck = boardSetupCheckRef.current;
  aiVisionBusyRef.current = true;
  lastSetupCheckAtRef.current = Date.now();
  setAiVisionBusy('resync');
  setBoardSetupCheck({
    status: 'checking',
    gameId: targetGameId,
    hint: isRecheck ? 'Re-checking board setup...' : null,
    discrepancies: boardSetupCheckRef.current.discrepancies,
    checkedAtMs: boardSetupCheckRef.current.checkedAtMs,
    source: null,
  });

  const cloudStartMs = Date.now();
  let callLog: VisionCallLog | null = null;
  try {
    const diagramRes = hasValidCorners
      ? encodeBoardExpectedVsLiveForVlm(expectedFen, frameImg, activeCorners, {
          maxPanelDim: 720,
          quality: 0.87,
          showSquareLabels: true,
        })
      : null;
    const imageBase64 = diagramRes
      ? diagramRes.dataUrl
      : encodeFrameForVlm(frameImg, 768, 0.82);
    const expectedOrientation = hasValidCorners
      ? inferUprightPanelOrientation(
          activeCorners,
          frameImg.width,
          frameImg.height,
          orientationRef.current
        )
      : orientationRef.current;

    const setupLocalSignals = buildVlmLocalSignals({
      obs: opts?.obs ?? lastObservationRef.current,
      referenceFen: expectedFen,
      phase: snap.phase,
      knownDoubts: getKnownDoubts(ctx),
    });
    callLog = startVisionCallLog(ctx, {
      mode: 'resync',
      triggerReason,
      localSignals: setupLocalSignals,
    });
    const resp = await requestVisionProxy({
      mode: 'resync',
      imageBase64,
      hasGridOverlay: hasValidCorners,
      hasExpectedDiagram: diagramRes?.hasExpectedDiagram ?? false,
      diagramLayout: diagramRes?.diagramLayout,
      perspectiveLeanAxis: hasValidCorners
        ? (diagramRes?.perspectiveLeanAxis ??
          computePerspectiveLeanAxis(activeCorners, frameImg.width, frameImg.height))
        : undefined,
      expectedFen,
      expectedOrientation,
      triggerReason,
      localSignals: setupLocalSignals,
    });

    setAiVisionCallCount((c) => c + 1);
    const logAnswer = (outcome: 'ok' | 'mismatch' | 'skipped', details: string) =>
      callLog?.answered({
        latencyMs: resp.latencyMs || Date.now() - cloudStartMs,
        outcome,
        model: resp.model,
        details,
      });
    logAnswer('ok', `conf=${resp.confidence.toFixed(2)}`);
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

    const latestSnap = sm.getSnapshot();
    if (isPreGame) {
      if (latestSnap.phase !== 'IDLE') {
        callLog.disposition = 'discarded_stale';
        return;
      }
    } else if (
      latestSnap.gameId !== snap.gameId ||
      latestSnap.currentFen !== snap.currentFen ||
      latestSnap.phase === 'IDLE' ||
      latestSnap.phase === 'GAME_OVER' ||
      latestSnap.phase === 'TIME_SCRAMBLE'
    ) {
      callLog.disposition = 'discarded_stale';
      setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
      return;
    }

    if (!resp.boardVisible || resp.handPresent || resp.confidence < 0.7 || !resp.fenPlacement) {
      logAnswer(
        'skipped',
        resp.handPresent
          ? 'hand_present'
          : !resp.boardVisible
            ? 'board_not_visible'
            : `low_conf(${resp.confidence.toFixed(2)})`
      );
      callLog.disposition = resp.handPresent
        ? 'discarded_hand'
        : resp.boardVisible && resp.confidence < 0.7
          ? 'discarded_low_confidence'
          : 'discarded_unreadable';
      if (!isRecheck && resp.handPresent) {
        if (isPreGame) {
          proactivePreGameCheckPendingRef.current = true;
        } else {
          pendingStartSetupCheckGameIdRef.current = latestSnap.gameId;
        }
      } else {
        if (isRecheck) {
          // This view of the board could not be read. Remember it so the auto-recheck waits for the
          // next physical change instead of paying for the same unreadable picture every 4 s.
          setupMismatchFingerprintRef.current = boardFp;
          setupRecheckChangedSinceMsRef.current = null;
          setBoardSetupCheck({
            ...boardSetupCheckRef.current,
            status: 'mismatch',
            hint:
              priorCheck.status === 'mismatch' && priorCheck.hint
                ? priorCheck.hint
                : 'Could not see the whole board clearly.',
            checkedAtMs: Date.now(),
          });
        } else {
          setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
        }
        if (!isRecheck && isPreGame && pendingStartGameConfigRef.current) {
          maybeAutoLaunchPending();
        }
      }
      return;
    }

    const evalRes = evaluateStartBoardSetup(
      resp.fenPlacement,
      expectedFen,
      isPreGame ? null : (latestSnap.pendingOpponent?.move ?? null),
      { allowAlreadyMoved: !isPreGame }
    );

    if (evalRes.status === 'ok') {
      setupMismatchFingerprintRef.current = null;
      setupRecheckChangedSinceMsRef.current = null;
      let appliedAlreadyMoved = false;
      if (!evalRes.alreadyMoved) {
        rememberConfirmedDoubts(ctx, doubtSnapshot, expectedFen);
      }
      if (isPreGame) {
        verifiedSetupFingerprintRef.current = boardFp;
        verifiedSetupFrameRef.current = frameImg;
      } else if (!evalRes.alreadyMoved) {
        const eng = visionEngineRef.current;
        eng?.setReferenceFrame?.(frameImg, latestSnap.currentFen);
        referenceFrameImageDataRef.current = frameImg;
        referenceFrameFenRef.current = latestSnap.currentFen;
        sm.acknowledgeReferenceFrame();
        captureRefNextFrameRef.current = false;
      } else if (resp.confidence >= 0.85) {
        if (evalRes.matchKind === 'matched_opponent_move' && latestSnap.pendingOpponent) {
          const actions = sm.confirmOpponentMoveManually(Date.now());
          executeSyncActions(actions, frameImg);
          syncSnapshot();
          appliedAlreadyMoved = true;
        } else if (
          evalRes.matchKind === 'matched_opponent_and_player_move' &&
          evalRes.matchedMove &&
          latestSnap.pendingOpponent &&
          isLiveBoardStillMatchingAnalyzedFrame(boardFp)
        ) {
          const { result, actions } = sm.confirmOpponentAndStartPendingSend(
            evalRes.matchedMove.uci,
            Date.now(),
            'vlm'
          );
          if (actions.length > 0) executeSyncActions(actions);
          syncSnapshot();
          appliedAlreadyMoved = result.ok;
          if (result.ok) {
            pendingVlmCommitRef.current = {
              uci: evalRes.matchedMove.uci,
              fenAfter: evalRes.matchedMove.fenAfter,
              frameImg,
              fp: boardFp,
            };
          }
        } else if (
          evalRes.matchKind === 'matched_legal_move' &&
          evalRes.matchedMove &&
          latestSnap.phase === 'YOUR_TURN' &&
          !latestSnap.pendingOpponent &&
          isLiveBoardStillMatchingAnalyzedFrame(boardFp)
        ) {
          const { result, actions } = sm.startPendingSendFromVlm(
            evalRes.matchedMove.uci,
            Date.now()
          );
          if (actions.length > 0) executeSyncActions(actions);
          syncSnapshot();
          appliedAlreadyMoved = result.ok;
          if (result.ok) {
            pendingVlmCommitRef.current = {
              uci: evalRes.matchedMove.uci,
              fenAfter: evalRes.matchedMove.fenAfter,
              frameImg,
              fp: boardFp,
            };
          }
        }
      }
      callLog.disposition = !evalRes.alreadyMoved
        ? 'used_position'
        : appliedAlreadyMoved
          ? 'used_move'
          : 'no_action';
      setBoardSetupCheck({
        status: 'ok',
        gameId: targetGameId,
        hint: evalRes.hint,
        discrepancies: [],
        checkedAtMs: Date.now(),
        source: 'cloud_vlm',
      });
      if (isRecheck && !appliedAlreadyMoved) {
        audioManagerRef.current?.playBoardLockedChime();
        audioManagerRef.current?.playCue({
          type: 'GAME_EVENT',
          text: 'Board setup verified.',
          priority: 'normal',
          timestamp: Date.now(),
        });
      }
      maybeAutoLaunchPending();
    } else if (evalRes.status === 'mismatch') {
      verifiedSetupFingerprintRef.current = null;
      verifiedSetupFrameRef.current = null;
      setupMismatchFingerprintRef.current = boardFp;
      setupRecheckChangedSinceMsRef.current = null;
      logAnswer('mismatch', `${evalRes.discrepancies.length}_discrepancies`);
      callLog.disposition = 'used_mismatch';
      setBoardSetupCheck({
        status: 'mismatch',
        gameId: targetGameId,
        hint: evalRes.hint,
        discrepancies: evalRes.discrepancies,
        checkedAtMs: Date.now(),
        source: 'cloud_vlm',
      });
      const shouldSpeak = !isPreGame || isRecheck || Boolean(pendingStartGameConfigRef.current);
      if (evalRes.hint && shouldSpeak) {
        audioManagerRef.current?.playCue({
          type: 'MISMATCH_WARNING',
          text: evalRes.hint,
          priority: 'high',
          timestamp: Date.now(),
        });
      }
    } else {
      if (evalRes.conservationViolation) {
        logAnswer('skipped', 'conservation_violation');
      }
      callLog.disposition = 'discarded_unreadable';
      setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
      maybeAutoLaunchPending();
    }
  } catch (err) {
    callLog?.failed(err);
    // Network/proxy failure must never lock the user out of playing
    setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
    maybeAutoLaunchPending();
  } finally {
    lastSetupCheckAtRef.current = Date.now();
    aiVisionBusyRef.current = false;
    setAiVisionBusy(null);
    callLog?.flush();
  }
}
