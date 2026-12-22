import type {
  PlatformEvent,
  PlayerColor,
} from '../../types/index.ts';
import {
  STARTING_FEN,
} from '../../core/legalMoveTracker.ts';
import {
  ClassicalDiffEngine,
  HybridVisionEngine,
  NeuralWasmEngine,
} from '../../cv/index.ts';
import {
  resolveGameStartOrientationAndCorners,
  syncEngineOrientationAndCorners,
} from '../cameraUtils.ts';

import {
  DEFAULT_BOARD_SETUP_CHECK,
  DEFAULT_OPPONENT_STATUS,
  type PlatformId,
} from './types.ts';

import type { ControllerCtx } from './context.ts';
import type { GameSyncStateMachine } from '../../core/gameSyncStateMachine.ts';
import type { Maia3PlatformAdapter } from '../../platform/maia3.ts';
import type { LichessPlatformAdapter } from '../../platform/lichess.ts';

/** Shown while a dropped Lichess stream is being reopened; cleared once it is back. */
export const RECONNECTING_NOTICE = 'Connection interrupted. Reconnecting…';

/**
 * Mirror draw offers, takeback requests and "opponent left" into UI state, and say new ones aloud:
 * the player is looking at the wooden board, not the phone.
 */
function trackOpponentStatus(ctx: ControllerCtx, event: PlatformEvent, playerColor: PlayerColor) {
  const prev = ctx.opponentStatusRef.current;
  let next = prev;
  if (event.type === 'gameStart' || event.type === 'gameOver') {
    next = DEFAULT_OPPONENT_STATUS;
  } else if (event.type === 'gameState') {
    const offersDraw = event.drawOfferBy != null && event.drawOfferBy !== playerColor;
    next = {
      ...prev,
      offersDraw,
      drawOfferSent: event.drawOfferBy === playerColor,
      requestsTakeback: event.takebackOfferBy != null && event.takebackOfferBy !== playerColor,
    };
  } else if (event.type === 'opponentGone') {
    next = {
      ...prev,
      gone: event.gone
        ? {
            claimAtMs:
              event.claimWinInSeconds === undefined
                ? null
                : Date.now() + event.claimWinInSeconds * 1000,
          }
        : null,
    };
  }
  if (
    next.offersDraw === prev.offersDraw &&
    next.requestsTakeback === prev.requestsTakeback &&
    next.drawOfferSent === prev.drawOfferSent &&
    next.gone === prev.gone
  ) {
    return;
  }
  ctx.setOpponentStatus(next);

  const text =
    next.offersDraw && !prev.offersDraw
      ? 'Your opponent offers a draw.'
      : next.requestsTakeback && !prev.requestsTakeback
        ? 'Your opponent asks to take back a move.'
        : next.gone && !prev.gone
          ? 'Your opponent left the game.'
          : null;
  if (text) {
    ctx.audioManagerRef.current?.playCue({
      type: 'GAME_EVENT',
      text,
      priority: 'high',
      timestamp: Date.now(),
    });
  }
}

/**
 * Apply one Maia-3 / Lichess platform event: connection + error UI, gameStart orientation/corners/reference anchoring and setup-check scheduling, adapter-derived state, then feed the state machine.
 *
 * Moved verbatim out of useOtbGameController.ts (ADR-001); only the ctx / scope
 * destructuring header was added. `scope` carries the effect-local values the body closed over.
 */
export function handlePlatformEvent(ctx: ControllerCtx, scope: { maia: Maia3PlatformAdapter; lichess: LichessPlatformAdapter; sm: GameSyncStateMachine }, source: PlatformId, event: PlatformEvent) {
  const {
    visionEngineRef,
    captureRefNextFrameRef,
    lastRejectedMoveRef,
    preCommitRefRef,
    platformIdRef,
    cornersRef,
    isBoardCalibratedRef,
    orientationRef,
    aiVisionSettingsRef,
    referenceFrameImageDataRef,
    referenceFrameFenRef,
    haloHoldStartedAtMsRef,
    prevHaloGrayRef,
    sawHandSinceRefCaptureRef,
    boardSetupCheckRef,
    pendingStartSetupCheckGameIdRef,
    setupMismatchFingerprintRef,
    setupRecheckChangedSinceMsRef,
    verifiedSetupFingerprintRef,
    verifiedSetupFrameRef,
    setTimeScrambleDismissedGameId,
    setPlatformConnected,
    setPlatformStatusText,
    setPlatformError,
    setIsSeeking,
    setPlatformIdState,
    setBotMoveFailed,
    setGameNotice,
    setMaiaEval,
    setMaiaTopMoves,
    setMaiaUsingFallback,
    setLichessOngoingGames,
    setLichessChallenges,
    setLichessOutgoingChallenges,
    setCornersState,
    setBoardOrientation,
    setAiVisionLastResult,
    setBoardSetupCheck,
  } = ctx;
  const { executeSyncActions, syncSnapshot, speakSystemError } = ctx.ports;
  const { maia, lichess, sm } = scope;

  // An online game the player asked for (seek, challenge, invite) can start after they wandered off
  // to the other tab. Follow it rather than leaving them absent from a running game.
  if (
    source === 'lichess' &&
    platformIdRef.current !== 'lichess' &&
    event.type === 'gameStart' &&
    sm.getSnapshot().phase === 'IDLE'
  ) {
    maia.stopGame();
    platformIdRef.current = 'lichess';
    setPlatformIdState('lichess');
    setPlatformConnected(true);
  }
  if (source !== platformIdRef.current) return;

  // Clock ticks arrive as gameState too: only an actual move means the bot recovered
  const { moveHistory, pendingOpponent } = sm.getSnapshot();
  if (
    event.type === 'gameStart' ||
    event.type === 'gameOver' ||
    (event.type === 'gameState' &&
      event.moves.length !== moveHistory.length + (pendingOpponent ? 1 : 0))
  ) {
    setBotMoveFailed(false);
  }
  if (event.type === 'gameStart') setGameNotice(null);

  if (event.type === 'connected') {
    setPlatformConnected(true);
    setPlatformError(null);
    setPlatformStatusText(
      event.username
        ? `Connected as ${event.username}`
        : source === 'maia3'
          ? 'Maia-3 23M ready'
          : 'Connected to Lichess'
    );
  } else if (event.type === 'disconnected') {
    setPlatformConnected(false);
    setPlatformStatusText(event.reason || 'Disconnected');
    if (sm.getSnapshot().phase !== 'IDLE' && sm.getSnapshot().phase !== 'GAME_OVER') {
      speakSystemError('Connection lost. Attempting to reconnect.', 'high');
    }
  } else if (event.type === 'error') {
    if (event.code === 'MAIA3_LOAD_FAILED') {
      setMaiaUsingFallback(false);
      if (sm.getSnapshot().phase !== 'IDLE') {
        setPlatformError(event.message);
        speakSystemError(`Maia 3 model could not load. ${event.message}`, 'high');
      }
    } else if (event.code?.endsWith('_RECONNECTING')) {
      // Self-healing hiccup: show it, but do not read a technical message aloud mid-game
      setPlatformError(RECONNECTING_NOTICE);
    } else {
      if (event.code === 'MAIA3_INFERENCE_FAILED' || event.code === 'MAIA3_ILLEGAL_OUTPUT') {
        setBotMoveFailed(true);
      }
      setPlatformError(event.message);
      speakSystemError(event.message, 'urgent');
    }
  } else if (event.type === 'moveRejected') {
    lastRejectedMoveRef.current = {
      gameId: event.gameId || sm.getSnapshot().gameId,
      uci: event.uci.trim().toLowerCase(),
      atMs: Date.now(),
    };
    captureRefNextFrameRef.current = false;
  } else if (event.type === 'gameStart') {
    setIsSeeking(false);
    setPlatformError(null);
    setTimeScrambleDismissedGameId(null);
    preCommitRefRef.current = null;
    setAiVisionLastResult((prev) => (prev?.mode === 'calibrate' ? prev : null));

    const { corners: nextCorners, orientation: nextOrientation } =
      resolveGameStartOrientationAndCorners({
        currentCorners: cornersRef.current,
        currentOrientation: orientationRef.current,
        playerColor: event.playerColor,
        isBoardCalibrated: isBoardCalibratedRef.current,
      });
    if (nextOrientation !== orientationRef.current) {
      orientationRef.current = nextOrientation;
      setBoardOrientation(nextOrientation);
    }
    if (nextCorners !== cornersRef.current) {
      cornersRef.current = nextCorners;
      setCornersState(nextCorners);
    }

    const eng = visionEngineRef.current;
    if (isBoardCalibratedRef.current) {
      syncEngineOrientationAndCorners(eng, nextCorners, nextOrientation);
    } else if (
      eng instanceof HybridVisionEngine ||
      eng instanceof ClassicalDiffEngine ||
      eng instanceof NeuralWasmEngine
    ) {
      eng.setOrientation(nextOrientation);
    }
    setupMismatchFingerprintRef.current = null;
    setupRecheckChangedSinceMsRef.current = null;
    const isStandardStart =
      event.moves.length === 0 &&
      (!event.initialFen || event.initialFen === 'startpos' || event.initialFen === STARTING_FEN);
    const alreadyVerifiedPreGame =
      isStandardStart &&
      Boolean(verifiedSetupFingerprintRef.current) &&
      boardSetupCheckRef.current.status === 'ok';
    if (alreadyVerifiedPreGame) {
      pendingStartSetupCheckGameIdRef.current = null;
      if (verifiedSetupFrameRef.current) {
        if (eng && 'setReferenceFrame' in eng && typeof eng.setReferenceFrame === 'function') {
          eng.setReferenceFrame(verifiedSetupFrameRef.current, STARTING_FEN);
        }
        referenceFrameImageDataRef.current = verifiedSetupFrameRef.current;
        referenceFrameFenRef.current = STARTING_FEN;
        sawHandSinceRefCaptureRef.current = false;
        haloHoldStartedAtMsRef.current = null;
        prevHaloGrayRef.current = null;
        captureRefNextFrameRef.current = false;
      }
      setBoardSetupCheck({
        status: 'ok',
        gameId: event.gameId,
        hint: boardSetupCheckRef.current.hint ?? 'Board setup verified.',
        discrepancies: [],
        checkedAtMs: boardSetupCheckRef.current.checkedAtMs || Date.now(),
        source: boardSetupCheckRef.current.source ?? 'cached_precheck',
      });
      // The pre-game check vouches for this game only: after a rematch the pieces are elsewhere.
      verifiedSetupFingerprintRef.current = null;
      verifiedSetupFrameRef.current = null;
    } else if (
      isBoardCalibratedRef.current &&
      aiVisionSettingsRef.current.autoEscalateOnUncertain &&
      !alreadyVerifiedPreGame
    ) {
      pendingStartSetupCheckGameIdRef.current = event.gameId;
      setBoardSetupCheck({
        status: 'checking',
        gameId: event.gameId,
        hint: null,
        discrepancies: [],
        checkedAtMs: 0,
        source: null,
      });
    } else {
      pendingStartSetupCheckGameIdRef.current = null;
      setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
    }
  }

  if (source === 'maia3') {
    setMaiaEval(maia.getEval());
    setMaiaTopMoves(maia.getTopMoves(4));
    setMaiaUsingFallback(maia.isUsingFallback());
  } else {
    setLichessOngoingGames(lichess.getOngoingGames());
    setLichessChallenges(lichess.getIncomingChallenges());
    setLichessOutgoingChallenges(lichess.getOutgoingChallenges());
  }

  const actions = sm.onPlatformEvent(event, Date.now());
  trackOpponentStatus(ctx, event, sm.getSnapshot().playerColor);
  if (event.type === 'moveRejected') {
    const rolledSnap = sm.getSnapshot();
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
  }
  executeSyncActions(actions);
  syncSnapshot();
}
