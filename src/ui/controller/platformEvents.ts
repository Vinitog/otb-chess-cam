import { Chess } from 'chess.js';
import type {
  PlatformEvent,
} from '../../types/index.ts';
import {
  STARTING_FEN,
} from '../../core/legalMoveTracker.ts';
import {
  ClassicalDiffEngine,
  HybridVisionEngine,
  NeuralWasmEngine,
  SimulatedCameraEngine,
} from '../../cv/index.ts';
import {
  resolveGameStartOrientationAndCorners,
  syncEngineOrientationAndCorners,
} from '../cameraUtils.ts';

import {
  DEFAULT_BOARD_SETUP_CHECK,
  type PlatformId,
} from './types.ts';

import type { ControllerCtx } from './context.ts';
import type { GameSyncStateMachine } from '../../core/gameSyncStateMachine.ts';
import type { Maia3PlatformAdapter } from '../../platform/maia3.ts';
import type { LichessPlatformAdapter } from '../../platform/lichess.ts';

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
    setMaiaEval,
    setMaiaTopMoves,
    setMaiaUsingFallback,
    setLichessOngoingGames,
    setLichessChallenges,
    setCornersState,
    setBoardOrientation,
    setAiVisionLastResult,
    setSimPhysicalFen,
    setSimHandPresent,
    setBoardSetupCheck,
  } = ctx;
  const { executeSyncActions, syncSnapshot, speakSystemError } = ctx.ports;
  const { maia, lichess, sm } = scope;

  if (source !== platformIdRef.current) return;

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
    } else {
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
    if (eng instanceof SimulatedCameraEngine) {
      // Initialize simulated board to current position of started game
      const startFen =
        event.initialFen && event.initialFen !== 'startpos' ? event.initialFen : STARTING_FEN;
      const chess = new Chess(startFen);
      for (const uci of event.moves) {
        chess.move({
          from: uci.slice(0, 2),
          to: uci.slice(2, 4),
          promotion: uci.length >= 5 ? (uci[4] as 'q' | 'r' | 'b' | 'n') : undefined,
        });
      }
      eng.reset(chess.fen());
      setSimPhysicalFen(chess.fen());
      setSimHandPresent(false);
      pendingStartSetupCheckGameIdRef.current = null;
      setupMismatchFingerprintRef.current = null;
      setupRecheckChangedSinceMsRef.current = null;
      setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
    } else {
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
  }

  if (source === 'maia3') {
    setMaiaEval(maia.getEval());
    setMaiaTopMoves(maia.getTopMoves(4));
    setMaiaUsingFallback(maia.isUsingFallback());
  } else {
    setLichessOngoingGames(lichess.getOngoingGames());
    setLichessChallenges(lichess.getIncomingChallenges());
  }

  const actions = sm.onPlatformEvent(event, Date.now());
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
