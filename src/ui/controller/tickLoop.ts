import {
  computeBoardFingerprint,
  computeFingerprintDiff,
} from '../../cv/index.ts';

import type { ControllerCtx } from './context.ts';

/**
 * One ~150 ms sync tick: drive GameSyncStateMachine timers (PENDING_SEND commit with verified-frame substitution, opponent repeat countdown) and the Lichess rate-limit countdown.
 *
 * Moved verbatim out of useOtbGameController.ts (ADR-001); only the ctx / scope
 * destructuring header was added. `scope` carries the effect-local values the body closed over.
 */
export function runSyncTick(ctx: ControllerCtx) {
  const {
    stateMachineRef,
    lichessAdapterRef,
    cornersRef,
    isBoardCalibratedRef,
    aiVisionBusyRef,
    lastObservationRef,
    lastCleanFrameRef,
    pendingVlmCommitRef,
    setSnapshot,
    setRepeatCountdownMs,
    setLichessRateLimitSec,
  } = ctx;
  const { executeSyncActions, syncSnapshot } = ctx.ports;

  const now = Date.now();
  const sm = stateMachineRef.current!;
  const beforeSnap = sm.getSnapshot();
  const beforePhase = beforeSnap.phase;
  const actions = sm.tick(now);
  if (actions.length > 0) {
    let cleanFrame: ImageData | null =
      beforePhase === 'PENDING_SEND' &&
      !lastObservationRef.current?.isHandPresent &&
      lastCleanFrameRef.current &&
      now - lastCleanFrameRef.current.timestamp <= 600
        ? lastCleanFrameRef.current.imageData
        : null;
    const didSubmitMove = actions.some((a) => a.type === 'SUBMIT_MOVE');
    const vlmPending = pendingVlmCommitRef.current;
    if (
      didSubmitMove &&
      beforePhase === 'PENDING_SEND' &&
      vlmPending &&
      vlmPending.uci === beforeSnap.pendingOutgoing?.move.uci
    ) {
      if (cleanFrame) {
        const liveFp = computeBoardFingerprint(
          cleanFrame,
          isBoardCalibratedRef.current ? cornersRef.current : null
        );
        if (computeFingerprintDiff(vlmPending.fp, liveFp) >= 0.02) {
          cleanFrame = vlmPending.frameImg;
        }
      } else {
        cleanFrame = vlmPending.frameImg;
      }
    }
    executeSyncActions(actions, cleanFrame);
    syncSnapshot();
  } else {
    const snap = sm.getSnapshot();
    if (snap.phase === 'PENDING_SEND') {
      setSnapshot(snap);
    }
    if (
      snap.phase === 'AWAITING_OPPONENT_EXECUTION' &&
      snap.pendingOpponent &&
      !aiVisionBusyRef.current
    ) {
      const nextRepeatAtMs = snap.pendingOpponent.nextRepeatAtMs;
      if (typeof nextRepeatAtMs === 'number') {
        setRepeatCountdownMs(Math.max(0, nextRepeatAtMs - now));
      } else {
        const cfg = sm.getConfig();
        if (cfg.repeatOpponentMoveMs <= 0) {
          setRepeatCountdownMs(0);
        } else {
          const elapsed = now - snap.pendingOpponent.lastAnnouncedAtMs;
          setRepeatCountdownMs(Math.max(0, cfg.repeatOpponentMoveMs - elapsed));
        }
      }
    } else {
      setRepeatCountdownMs(0);
    }
  }

  const lichess = lichessAdapterRef.current!;
  const rlMs = lichess.getRateLimitRemainingMs();
  setLichessRateLimitSec(rlMs > 0 ? Math.ceil(rlMs / 1000) : 0);
}
