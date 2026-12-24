import type {
  GameSyncOutputAction,
  MoveDetail,
} from '../../types/index.ts';
import {
  clientTelemetry,
  type TelemetryData,
} from '../../platform/clientTelemetry.ts';
import {
  hasObservationBoardChange,
} from '../../cv/index.ts';

import type { ControllerCtx } from './context.ts';

/**
 * Execute every GameSyncOutputAction emitted by GameSyncStateMachine (audio cues with suppression rules, move submission with rollback, reference-frame requests).
 *
 * Moved verbatim out of useOtbGameController.ts (ADR-001): the body below is the original
 * useCallback body; only the ctx destructuring header was added. Original deps: [getActivePlatform, syncSnapshot].
 */
export function applySyncActions(
  ctx: ControllerCtx,
  actions: GameSyncOutputAction[], verifiedFrame?: ImageData | null
) {
  const {
    stateMachineRef,
    audioManagerRef,
    visionLatencyTrackerRef,
    visionEngineRef,
    captureRefNextFrameRef,
    lastRejectedMoveRef,
    preCommitRefRef,
    aiVisionSettingsRef,
    aiVisionBusyRef,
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
    pendingVlmCommitRef,
    setPlatformError,
    setAiVisionError,
    setAiVisionLastResult,
  } = ctx;
  const { executeSyncActions, syncSnapshot, getActivePlatform } = ctx.ports;

  if (actions.length === 0) return;
  const sm = stateMachineRef.current!;
  const audio = audioManagerRef.current!;
  const snap = sm.getSnapshot();

  for (const action of actions) {
    switch (action.type) {
      case 'AUDIO_CUE': {
        if (action.cue.type === 'SEND_CANCELED') {
          clientTelemetry.record('send_canceled', {
            uci: action.cue.uci,
            engineId: ctx.engineIdRef.current,
            ...(action.cue.details as TelemetryData | undefined),
          });
        }
        const obs = lastObservationRef.current;
        const obsHasBoardChange = hasObservationBoardChange(obs, snap.currentFen);
        const aiEscalationActive = aiVisionSettingsRef.current.autoEscalateOnUncertain;

        // Never nag the user with opponent move repeats while they are moving, while the board
        // has already changed / is settling for verification, or while AI is checking.
        if (
          action.cue.type === 'REPEAT_OPPONENT_MOVE' &&
          (aiVisionBusyRef.current ||
            obs?.isHandPresent ||
            uncertainSinceMsRef.current !== null ||
            obsHasBoardChange)
        ) {
          if (aiVisionBusyRef.current) {
            sm.deferOpponentRepeat(Date.now());
          }
          break;
        }

        // When AI auto-escalation is enabled on a real camera, suppress raw local-CV
        // "Check [squares]" warnings — Hydrogen will either auto-confirm the move cleanly
        // or speak a single accurate mismatch hint (unless the proxy errors out).
        if (
          action.cue.type === 'MISMATCH_WARNING' &&
          snap.phase === 'MISMATCH_RECOVERY' &&
          snap.pendingOpponent &&
          aiEscalationActive &&
          !aiEscalationFailedRef.current
        ) {
          break;
        }

        const detail: MoveDetail | undefined =
          (snap.pendingOpponent?.move.uci === action.cue.uci
            ? snap.pendingOpponent?.move
            : undefined) ??
          (snap.pendingOutgoing?.move.uci === action.cue.uci
            ? snap.pendingOutgoing?.move
            : undefined) ??
          snap.moveHistory[snap.moveHistory.length - 1];
        const matchedDetail =
          detail && action.cue.uci && detail.uci === action.cue.uci ? detail : undefined;
        audio.playCue(action.cue, matchedDetail);
        break;
      }

      case 'SUBMIT_MOVE': {
        // Preserve pre-move clean reference so a rejected move can restore it
        if (
          referenceFrameImageDataRef.current &&
          referenceFrameFenRef.current === action.move.fenBefore
        ) {
          preCommitRefRef.current = {
            fen: action.move.fenBefore,
            imageData: referenceFrameImageDataRef.current,
          };
        } else {
          preCommitRefRef.current = null;
        }
        // New position after player move -> clear escalation cooldown & stale AI sync banner
        pendingVlmCommitRef.current = null;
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
        setAiVisionError(null);
        setAiVisionLastResult((prev) => (prev?.mode === 'calibrate' ? prev : null));

        const adapter = getActivePlatform();
        const submitGameId = snap.gameId;
        const submittedUci = action.uci.trim().toLowerCase();
        // The suspected move was real. Seeing it again later is a new move, not a misread.
        if (ctx.suspectedMoveRef.current?.uci === submittedUci) ctx.suspectedMoveRef.current = null;
        const submitStartedAt = Date.now();
        void adapter.submitMove(action.uci).catch((err) => {
          const reason = err instanceof Error ? err.message : String(err);
          const errCode =
            typeof err === 'object' && err !== null && 'code' in err
              ? String((err as { code?: unknown }).code ?? '')
              : '';
          const alreadyEmittedRejection =
            errCode === 'MOVE_REJECTED' ||
            errCode === 'INVALID_UCI' ||
            (lastRejectedMoveRef.current !== null &&
              lastRejectedMoveRef.current.uci === submittedUci &&
              lastRejectedMoveRef.current.atMs >= submitStartedAt &&
              (!submitGameId || lastRejectedMoveRef.current.gameId === submitGameId));

          setPlatformError(`Failed to send ${action.move.san}: ${reason}`);

          if (!alreadyEmittedRejection) {
            // Non-400 error (429 / 5xx / network failure): adapter did not emit moveRejected.
            // Synthesize one into the state machine to roll back out of WAITING_OPPONENT_ONLINE
            // / GAME_OVER cleanly instead of deadlocking (and avoid double-speaking).
            const latestSm = stateMachineRef.current!;
            captureRefNextFrameRef.current = false;
            const rollbackActions = latestSm.onPlatformEvent(
              {
                type: 'moveRejected',
                gameId: submitGameId ?? latestSm.getSnapshot().gameId ?? '',
                uci: action.uci,
                reason,
              },
              Date.now()
            );
            const rolledSnap = latestSm.getSnapshot();
            if (
              preCommitRefRef.current &&
              preCommitRefRef.current.fen === rolledSnap.currentFen
            ) {
              visionEngineRef.current?.setReferenceFrame?.(
                preCommitRefRef.current.imageData,
                preCommitRefRef.current.fen
              );
              referenceFrameImageDataRef.current = preCommitRefRef.current.imageData;
              referenceFrameFenRef.current = preCommitRefRef.current.fen;
            }
            executeSyncActions(rollbackActions);
            syncSnapshot();
          }
        });
        break;
      }

      case 'REQUEST_REFERENCE_FRAME': {
        const engine = visionEngineRef.current;
        if (verifiedFrame) {
          // Anchor the verified hand-free frame IMMEDIATELY so fast back-to-back moves
          // are never swallowed into a delayed future reference capture (and Hydrogen's
          // BEFORE panel stays fresh for both Hybrid and pure Neural engines).
          engine?.setReferenceFrame?.(verifiedFrame, action.fen);
          referenceFrameImageDataRef.current = verifiedFrame;
          referenceFrameFenRef.current = action.fen;
          sawHandSinceRefCaptureRef.current = false;
          haloHoldStartedAtMsRef.current = null;
          prevHaloGrayRef.current = null;
          sm.acknowledgeReferenceFrame();
          captureRefNextFrameRef.current = false;
        } else {
          captureRefNextFrameRef.current = true;
        }
        break;
      }

      case 'PHASE_CHANGED': {
        if (action.from !== 'GAME_OVER' && action.to === 'GAME_OVER') {
          const summary = visionLatencyTrackerRef.current?.snapshotAndReset();
          if (summary) {
            clientTelemetry.record('vision_metrics', { ...summary }, { severity: 'info' });
          }
        }
        break;
      }
    }
  }
}
