import { useCallback, useEffect, useMemo, useReducer, useRef } from 'react';
import type {
  AudioCue,
  BoardCorners,
  BoardObservation,
  BoardOrientation,
  BoardVisionEngine,
  GameSyncOutputAction,
  PlatformEvent,
  StartGameConfig,
} from '../types/index.ts';
import {
  enumerateLegalMoves,
  STARTING_FEN,
} from '../core/legalMoveTracker.ts';
import {
  type AudioFeedbackSettings,
} from '../audio/index.ts';
import {
  clientTelemetry,
  installGlobalErrorTelemetry,
} from '../platform/clientTelemetry.ts';
import { setLogGameId } from '../platform/logContext.ts';
import { buildGameSummaryData } from './controller/gameSummary.ts';
import {
  ClassicalDiffEngine,
  DEFAULT_SHADOW_VLM_MODEL,
  DEFAULT_VLM_MODEL,
  HybridVisionEngine,
  NeuralWasmEngine,
  analyzeBoardLighting,
  checkVisionProxyHealth,
  chooseVlmEscalationMode,
  clearNeuralModelCache,
  computeBoardFingerprint,
  computeBoardOuterHaloMetrics,
  computeFingerprintDiff,
  computeFrameFingerprint,
  doesObservationShowExtraChangeBeyondOpponent,
  estimateBoardCorners,
  inferOrientationFromCorners,
  isConvexQuad,
  rotateCorners180,
  shouldTriggerPeriodicVlmSync,
  SLOW_MOTION_SETTLE_THRESHOLD,
  summarizeShadowComparisons,
  verifyBoardSetupLocally,
  type AiVisionSettings,
  type VisionEngineId,
  type VlmLocalSignals,
  type VlmMode,
} from '../cv/index.ts';
import {
  DEFAULT_CAMERA_ZOOM,
  applyTrackZoom,
  enumerateVideoDevices,
  readTrackZoomCapabilities,
  requestCameraStream,
  stopMediaStreamTracks,
  watchStreamEnded,
  syncEngineOrientationAndCorners,
  transitionCanonicalCorners,
} from './cameraUtils.ts';

import { useControllerStore } from './controller/useControllerStore.ts';
import { rememberFullFrame } from './controller/cloudPhotos.ts';
import { createControllerCtx, type ControllerCtx } from './controller/context.ts';
import { applySyncActions } from './controller/syncActions.ts';
import { runAiVisionTaskImpl } from './controller/aiVisionTask.ts';
import { runStartSetupCheckImpl } from './controller/setupCheck.ts';
import { runAiDisambiguateImpl } from './controller/disambiguate.ts';
import { handleFrameObservation } from './controller/frameLoop.ts';
import {
  RECONNECTING_NOTICE,
  handlePlatformEvent as applyPlatformEvent,
} from './controller/platformEvents.ts';
import { runSyncTick } from './controller/tickLoop.ts';
import type { CleanAnchor } from './controller/replyGuard.ts';
import {
  DEFAULT_BOARD_SETUP_CHECK,
  DEFAULT_NEURAL_PROGRESS,
  DEFAULT_OPPONENT_STATUS,
  type Maia3UiSettings,
  type OtbGameController,
  type PlatformId,
} from './controller/types.ts';
import {
  AI_SHADOW_LOG_STORAGE_KEY,
  AI_VISION_SETTINGS_STORAGE_KEY,
  saveUserPreferences,
} from './controller/persistence.ts';
import {
  advanceClockAnchor,
  getRunningClockColor,
  readClock,
  type ClockAnchor,
} from './liveClock.ts';
import type { LichessPlatformAdapter } from '../platform/lichess.ts';

/** Spoken low-time warnings, most urgent first. */
const LOW_TIME_WARNINGS = [
  { atMs: 10_000, text: 'Ten seconds left.' },
  { atMs: 60_000, text: 'One minute left.' },
];

export type {
  AiVisionLastResult,
  BoardSetupCheckState,
  Maia3UiSettings,
  OtbGameController,
  PlatformId,
  VisionInvocationLogEntry,
} from './controller/types.ts';

/**
 * Root controller hook. Architecture: docs/ADR-001-controller-decomposition.md (option A′).
 *
 * - All state and refs are declared in `useControllerStore()`; `ctx` (refs + setters + ports)
 *   is created once and is identity-stable for the life of the component.
 * - Large orchestration bodies live in `./controller/*` as plain `fn(ctx, ...)` functions.
 *   Cross-domain callbacks are reached through `ctx.ports`, refreshed every render and read
 *   only at call time (never put a port in a dependency array).
 *
 * EFFECT ORDER IS PART OF THE BEHAVIOUR (React runs effects in declaration order). Keep it:
 *   1. mount lifecycle (audio/engine re-create, engine init, Maia preload)
 *   2. telemetry (error hooks, vision latency flush)
 *   3. first-gesture audio unlock
 *   4. platform events (Maia-3 + Lichess) -> controller/platformEvents.ts
 *   5. Lichess OAuth callback
 *   6. wake lock
 *   7. visibility (camera auto-resume + wake lock re-acquire)
 *   8. sync tick (~150 ms) -> controller/tickLoop.ts
 *   9. frame loop (~85 ms) -> controller/frameLoop.ts
 *  10. unmount cleanup
 *  11. periodic AI scheduler
 *  12. game log context + end-of-game summary (controller/gameSummary.ts)
 *  13. re-render while a Lichess clock runs (liveClock.ts)
 *  14. spoken low-time warnings
 * The only known load-bearing pair is 1 -> 4 (Maia preload starts before the progress
 * subscription); the rest are kept in place deliberately.
 */
export function useOtbGameController(): OtbGameController {
  const store = useControllerStore();
  const {
    stateMachineRef,
    audioManagerRef,
    audioDisposedRef,
    audioSettingsRef,
    visionLatencyTrackerRef,
    ttsTestTimerRef,
    maiaAdapterRef,
    lichessAdapterRef,
    visionEngineRef,
    visionEngineDisposedRef,
    engineSwitchReqIdRef,
    captureVideoRef,
    captureCanvasRef,
    streamRef,
    cameraReqIdRef,
    streamEndedUnsubRef,
    resumeCameraOnVisibleRef,
    startCameraRef,
    inFlightFrameRef,
    frameReqSeqRef,
    captureRefNextFrameRef,
    wakeLockSentinelRef,
    wakeLockGenRef,
    cornerEpochRef,
    preCommitRefRef,
    platformIdRef,
    opponentStatusRef,
    engineIdRef,
    cornersRef,
    isBoardCalibratedRef,
    orientationRef,
    aiVisionSettingsRef,
    aiVisionBusyRef,
    lastAiRunAtRef,
    lastAiFingerprintRef,
    hasCalibratedWithAiRef,
    lastObservationRef,
    lastCleanFrameRef,
    fullFramesRef,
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
    knownDoubtBaselineRef,
    squareSightingsRef,
    suspectedMoveRef,
    haloHoldStartedAtMsRef,
    prevHaloGrayRef,
    sawHandSinceRefCaptureRef,
    pendingVlmCommitRef,
    runAiVisionTaskRef,
    runAiDisambiguateRef,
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
    runStartSetupCheckRef,
  } = store.refs;
  const {
    snapshot,
    repeatIntervalMs,
    repeatCountdownMs,
    timeScrambleDismissedGameId,
    platformId,
    platformConnected,
    platformStatusText,
    platformError,
    isSeeking,
    maiaSettings,
    maiaLoadProgress,
    maiaEval,
    maiaTopMoves,
    maiaUsingFallback,
    opponentStatus,
    gameNotice,
    botMoveFailed,
    lichessAuthenticated,
    lichessAccount,
    lichessOngoingGames,
    lichessChallenges,
    lichessOutgoingChallenges,
    lichessRateLimitSec,
    lichessTokenInput,
    audioUnlocked,
    audioSettings,
    audioLog,
    ttsDiagnostics,
    ttsTestStatus,
    wakeLockEnabled,
    wakeLockActive,
    engineId,
    engineReady,
    engineLoading,
    engineError,
    neuralProgress,
    cameraActive,
    cameraStream,
    cameraError,
    cameraFacingMode,
    cameraDevices,
    selectedDeviceId,
    cameraZoom,
    corners,
    isBoardCalibrated,
    boardOrientation,
    autoDetectingCorners,
    lightingDiagnostics,
    lastObservation,
    lastHeatmap,
    aiVisionSettings,
    aiVisionHealth,
    aiVisionHealthLoading,
    aiVisionBusy,
    aiVisionError,
    cameraShiftDetected,
    aiVisionLastResult,
    aiVisionCallCount,
    shadowComparisonLog,
    boardSetupCheck,
    pendingStartGameConfig,
    visionInvocationLog,
    wakeLockSupported,
  } = store.values;
  const {
    setSnapshot,
    setRepeatIntervalMsState,
    setRepeatCountdownMs,
    setTimeScrambleDismissedGameId,
    setPlatformIdState,
    setPlatformConnected,
    setPlatformStatusText,
    setPlatformError,
    setIsSeeking,
    setOpponentStatus,
    setGameNotice,
    setBotMoveFailed,
    setMaiaSettings,
    setMaiaLoadProgress,
    setMaiaEval,
    setMaiaTopMoves,
    setMaiaUsingFallback,
    setLichessAuthenticated,
    setLichessAccount,
    setLichessOngoingGames,
    setLichessChallenges,
    setLichessOutgoingChallenges,
    setLichessRateLimitSec,
    setLichessTokenInput,
    setAudioUnlocked,
    setAudioSettings,
    setAudioLog,
    setTtsDiagnostics,
    setTtsTestStatus,
    setWakeLockEnabled,
    setWakeLockActive,
    setEngineId,
    setEngineReady,
    setEngineLoading,
    setEngineError,
    setNeuralProgress,
    setCameraActive,
    setCameraStream,
    setCameraError,
    setCameraFacingMode,
    setCameraDevices,
    setSelectedDeviceId,
    setCameraZoomState,
    setCornersState,
    setBoardOrientation,
    setAutoDetectingCorners,
    setLightingDiagnostics,
    setLastObservation,
    setAiVisionSettings,
    setAiVisionHealth,
    setAiVisionHealthLoading,
    setAiVisionError,
    setAiVisionLastResult,
    setShadowComparisonLog,
    createAudioManager,
    setIsBoardCalibrated,
    setBoardSetupCheck,
    setPendingStartGameConfig,
    recordVisionInvocation,
    clearVisionInvocationLog,
  } = store.setters;
  // One stable context object for the extracted orchestration functions (ADR-001 §4.1).
  const ctxRef = useRef<ControllerCtx | null>(null);
  if (!ctxRef.current) {
    ctxRef.current = createControllerCtx(store.refs, store.setters);
  }
  const ctx = ctxRef.current;

  const syncSnapshot = useCallback(() => {
    const next = stateMachineRef.current!.getSnapshot();
    setSnapshot(next);
    return next;
  }, []);

  /** Speak a connection or API error aloud so hands-free players are never silently stranded. */
  const speakSystemError = useCallback((message: string, priority: 'high' | 'urgent' = 'urgent') => {
    const audio = audioManagerRef.current!;
    const cue: AudioCue = {
      type: 'MISMATCH_WARNING',
      text: message,
      priority,
      timestamp: Date.now(),
    };
    audio.playCue(cue);
  }, []);

  const getActivePlatform = useCallback(() => {
    return platformIdRef.current === 'lichess'
      ? lichessAdapterRef.current!
      : maiaAdapterRef.current!;
  }, []);

  const reprojectReferenceFrameIfValid = useCallback((eng: BoardVisionEngine | null) => {
    if (!eng) return;
    const refImg = referenceFrameImageDataRef.current;
    const refFen = referenceFrameFenRef.current;
    const snap = stateMachineRef.current?.getSnapshot();
    if (!refImg || !refFen || !snap) return;
    if (
      snap.phase !== 'IDLE' &&
      snap.phase !== 'CALIBRATING' &&
      snap.phase !== 'GAME_OVER' &&
      refFen === snap.currentFen
    ) {
      eng.setReferenceFrame?.(refImg, refFen);
    }
  }, []);

  /**
   * Give a freshly selected engine its BEFORE picture. Reuse the one already verified for this
   * position when there is one: the live board may already show a move that is not registered yet.
   */
  const adoptReferenceFrame = useCallback(
    (eng: BoardVisionEngine | null) => {
      const hasReference =
        referenceFrameImageDataRef.current !== null &&
        referenceFrameFenRef.current === stateMachineRef.current?.getSnapshot().currentFen;
      reprojectReferenceFrameIfValid(eng);
      captureRefNextFrameRef.current = !hasReference;
    },
    [reprojectReferenceFrameIfValid]
  );

  /**
   * Execute every GameSyncOutputAction emitted by GameSyncStateMachine.
   */
  const executeSyncActions = useCallback(
    (actions: GameSyncOutputAction[], verifiedFrame?: ImageData | null) => applySyncActions(ctx, actions, verifiedFrame),
    [ctx]
  );

  // StrictMode-safe resource lifecycle:
  // Re-creates AudioFeedbackManager and VisionEngine if disposed during React dev double-mount,
  // subscribes log updates, auto-downloads/caches MobileNetV4 v5 + Maia-3 23M in background, and cleans up.
  useEffect(() => {
    let cancelled = false;

    if (audioDisposedRef.current || !audioManagerRef.current) {
      audioManagerRef.current = createAudioManager();
      audioDisposedRef.current = false;
    }

    if (visionEngineDisposedRef.current || !visionEngineRef.current) {
      visionEngineDisposedRef.current = false;
      const calibratedCorners = isBoardCalibratedRef.current ? cornersRef.current : null;
      const curId = engineIdRef.current;
      if (curId === 'classical-diff') {
        visionEngineRef.current = new ClassicalDiffEngine({
          corners: cornersRef.current,
          orientation: orientationRef.current,
        });
      } else if (curId === 'neural-wasm') {
        visionEngineRef.current = new NeuralWasmEngine({
          orientation: orientationRef.current,
          corners: calibratedCorners,
        });
      } else {
        visionEngineRef.current = new HybridVisionEngine({
          corners: calibratedCorners,
          orientation: orientationRef.current,
        });
      }
    }

    const audio = audioManagerRef.current;
    setAudioLog(audio.getLog());
    const unsubAudioLog = audio.onLogUpdate((entries) => {
      setAudioLog(entries);
    });

    const eng = visionEngineRef.current;
    let unsubNeuralProg: (() => void) | null = null;
    if (eng instanceof HybridVisionEngine || eng instanceof NeuralWasmEngine) {
      unsubNeuralProg = eng.onProgress((p) => {
        if (!cancelled && visionEngineRef.current === eng) setNeuralProgress(p);
      });
    }

    if (eng) {
      if (eng instanceof HybridVisionEngine) {
        void eng
          .init()
          .then(() => {
            if (!cancelled && visionEngineRef.current === eng) {
              setEngineReady(true);
              setEngineLoading(false);
            }
          })
          .catch((err) => {
            if (!cancelled && visionEngineRef.current === eng) {
              setEngineError(err instanceof Error ? err.message : String(err));
              setEngineReady(false);
              setEngineLoading(false);
            }
          });
      } else if (eng.isReady && !eng.isReady()) {
        setEngineLoading(true);
        void eng
          .init()
          .then(() => {
            if (!cancelled && visionEngineRef.current === eng) {
              setEngineReady(true);
              setEngineLoading(false);
            }
          })
          .catch((err) => {
            if (!cancelled && visionEngineRef.current === eng) {
              setEngineError(err instanceof Error ? err.message : String(err));
              setEngineReady(false);
              setEngineLoading(false);
            }
          });
      }
    }

    // Auto-download & cache Maia-3 23M ONNX (45.8 MB) in the background on app load
    if (typeof window !== 'undefined' && maiaAdapterRef.current) {
      void maiaAdapterRef.current.preloadModel('23m').catch(() => {
        // Error state is surfaced via maiaLoadProgress & UI retry button
      });
    }

    return () => {
      cancelled = true;
      unsubAudioLog();
      unsubNeuralProg?.();
    };
  }, []);

  // Install global error telemetry & periodic vision latency summary flushing
  useEffect(() => {
    const flushVisionMetrics = () => {
      const summary = visionLatencyTrackerRef.current?.snapshotAndReset();
      if (summary) {
        clientTelemetry.record('vision_metrics', { ...summary }, { severity: 'info' });
      }
    };
    const unsubGlobalErrors = installGlobalErrorTelemetry(clientTelemetry, {
      onBeforeUnloadFlush: flushVisionMetrics,
    });
    const intervalId = setInterval(flushVisionMetrics, 30_000);
    return () => {
      clearInterval(intervalId);
      if (ttsTestTimerRef.current !== null) {
        clearTimeout(ttsTestTimerRef.current);
        ttsTestTimerRef.current = null;
      }
      flushVisionMetrics();
      void clientTelemetry.flush({ keepalive: true });
      unsubGlobalErrors();
    };
  }, []);

  // Unlock Web Audio + TTS on first user tap anywhere
  const unlockAudio = useCallback(async (opts?: { skipSpeechPrimer?: boolean }) => {
    if (audioDisposedRef.current || !audioManagerRef.current) {
      audioManagerRef.current = createAudioManager();
      audioDisposedRef.current = false;
    }
    const audio = audioManagerRef.current;
    const res = await audio.unlock(opts);
    setAudioUnlocked(res.audioUnlocked || res.speechUnlocked);
    setTtsDiagnostics(audio.getSpeechDiagnostics());
  }, [createAudioManager]);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const handleFirstGesture = (ev: Event) => {
      const target = ev.target as Element | null;
      const skipSpeechPrimer = Boolean(
        target && typeof target.closest === 'function' && target.closest('[data-skip-speech-primer]')
      );
      void unlockAudio({ skipSpeechPrimer });
    };
    window.addEventListener('pointerdown', handleFirstGesture, { once: true, passive: true });
    window.addEventListener('keydown', handleFirstGesture, { once: true, passive: true });
    return () => {
      window.removeEventListener('pointerdown', handleFirstGesture);
      window.removeEventListener('keydown', handleFirstGesture);
    };
  }, [unlockAudio]);

  // Platform event handlers (Maia-3 + Lichess)
  useEffect(() => {
    const maia = maiaAdapterRef.current!;
    const lichess = lichessAdapterRef.current!;
    const sm = stateMachineRef.current!;

    const handlePlatformEvent = (source: PlatformId, event: PlatformEvent) => applyPlatformEvent(ctx, { maia, lichess, sm }, source, event);

    const unsubMaia = maia.onEvent((e) => handlePlatformEvent('maia3', e));
    const unsubMaiaProg = maia.onLoadProgress((p) => {
      setMaiaLoadProgress(p);
      setMaiaUsingFallback(maia.isUsingFallback());
    });
    const unsubLichess = lichess.onEvent((e) => handlePlatformEvent('lichess', e));
    const announcedChallengeIds = new Set<string>();
    const unsubLichessRich = lichess.onLichessEvent((ev) => {
      const incoming = lichess.getIncomingChallenges();
      const outgoing = lichess.getOutgoingChallenges();
      setLichessOngoingGames(lichess.getOngoingGames());
      setLichessChallenges(incoming);
      setLichessOutgoingChallenges(outgoing);
      if (ev.type === 'rateLimited') {
        setLichessRateLimitSec(Math.ceil(ev.retryAfterMs / 1000));
      } else if (ev.type === 'status') {
        if (ev.status === 'disconnected') {
          announcedChallengeIds.clear();
        }
        if (platformIdRef.current === 'lichess') {
          setPlatformStatusText(ev.message);
          if (ev.status === 'connected') {
            setPlatformError((prev) => (prev === RECONNECTING_NOTICE ? null : prev));
          }
        }
      } else if (
        ev.type === 'challengeCanceled' ||
        ev.type === 'challengeDeclined'
      ) {
        announcedChallengeIds.delete(ev.challenge.id);
      } else if (
        ev.type === 'challenge' &&
        incoming.some((c) => c.id === ev.challenge.id) &&
        !announcedChallengeIds.has(ev.challenge.id) &&
        stateMachineRef.current?.getSnapshot().phase === 'IDLE'
      ) {
        announcedChallengeIds.add(ev.challenge.id);
        const challenger = ev.challenge.challenger?.name ?? 'a friend';
        audioManagerRef.current?.playCue({
          type: 'GAME_EVENT',
          text: `Challenge from ${challenger}.`,
          priority: 'high',
          timestamp: Date.now(),
        });
      }
    });

    return () => {
      unsubMaia();
      unsubMaiaProg();
      unsubLichess();
      unsubLichessRich();
    };
  }, [ctx]);

  // Handle Lichess OAuth 2.0 PKCE callback URL (?code=...&state=...) OR auto-connect saved session
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const params = new URLSearchParams(window.location.search);
    const lichess = lichessAdapterRef.current!;

    if (!params.has('code') && !params.has('error')) {
      // Returning user with a saved Lichess token: auto-connect silently so incoming friend
      // challenges and ongoing games appear immediately without another sign-in tap.
      if (lichess.isAuthenticated() && !lichess.isConnected()) {
        void lichess
          .connect()
          .then(async () => {
            if (!lichess.isConnected() || !lichess.isAuthenticated()) return;
            const acct = await lichess.getAccountInfo();
            if (!lichess.isConnected() || !lichess.isAuthenticated()) return;
            setLichessAccount(acct);
            setLichessOngoingGames(lichess.getOngoingGames());
            setLichessChallenges(lichess.getIncomingChallenges());
            setLichessOutgoingChallenges(lichess.getOutgoingChallenges());
            if (platformIdRef.current === 'lichess') {
              setPlatformConnected(true);
              setPlatformStatusText(`Connected as ${acct.username}`);
            }
          })
          .catch(() => {
            // Silent auto-connect failure (e.g. offline or revoked token); user can still re-auth manually
          });
      }
      return;
    }

    const callbackUrl = window.location.href;
    const cleanUrl = `${window.location.origin}${window.location.pathname}${window.location.hash}`;
    try {
      window.history.replaceState(window.history.state ?? {}, document.title, cleanUrl);
    } catch {
      // Ignore history errors in sandboxed iframes
    }

    platformIdRef.current = 'lichess';
    setPlatformIdState('lichess');
    setPlatformStatusText('Completing Lichess OAuth sign-in...');

    void lichess
      .handleOAuthCallback(callbackUrl)
      .then(async () => {
        setLichessAuthenticated(true);
        await lichess.connect();
        const acct = await lichess.getAccountInfo();
        setLichessAccount(acct);
        setLichessOngoingGames(lichess.getOngoingGames());
        setLichessChallenges(lichess.getIncomingChallenges());
        setLichessOutgoingChallenges(lichess.getOutgoingChallenges());
        setPlatformConnected(true);
        setPlatformStatusText(`Signed in to Lichess as ${acct.username}`);
        audioManagerRef.current!.playCue({
          type: 'GAME_EVENT',
          text: `Connected to Lichess as ${acct.username}.`,
          priority: 'normal',
          timestamp: Date.now(),
        });
      })
      .catch((err) => {
        const msg = err instanceof Error ? err.message : String(err);
        setPlatformError(msg);
        speakSystemError(`Lichess sign in failed. ${msg}`);
      });
  }, [speakSystemError]);

  // WakeLock management: keep screen awake while active game or camera is running
  const releaseWakeLock = useCallback(async () => {
    wakeLockGenRef.current += 1;
    const sentinel = wakeLockSentinelRef.current;
    wakeLockSentinelRef.current = null;
    if (sentinel && !sentinel.released) {
      try {
        await sentinel.release();
      } catch {
        // Ignore release errors
      }
    }
    setWakeLockActive(false);
  }, []);

  const acquireWakeLock = useCallback(async () => {
    if (!wakeLockSupported || typeof navigator === 'undefined') return;
    if (!navigator.wakeLock) return;
    if (wakeLockSentinelRef.current && !wakeLockSentinelRef.current.released) {
      setWakeLockActive(true);
      return;
    }
    const gen = ++wakeLockGenRef.current;
    try {
      const sentinel = await navigator.wakeLock.request('screen');
      if (gen !== wakeLockGenRef.current) {
        try {
          await sentinel.release();
        } catch {
          // Ignore release errors
        }
        return;
      }
      wakeLockSentinelRef.current = sentinel;
      setWakeLockActive(true);
      sentinel.addEventListener?.('release', () => {
        if (wakeLockSentinelRef.current === sentinel) {
          wakeLockSentinelRef.current = null;
          setWakeLockActive(false);
        }
      });
    } catch {
      if (gen === wakeLockGenRef.current) {
        setWakeLockActive(false);
      }
    }
  }, [wakeLockSupported]);

  const isGameActive =
    snapshot.phase !== 'IDLE' &&
    snapshot.phase !== 'GAME_OVER' &&
    snapshot.phase !== 'CALIBRATING';

  useEffect(() => {
    if (wakeLockEnabled && (isGameActive || cameraActive)) {
      void acquireWakeLock();
    } else {
      void releaseWakeLock();
    }
  }, [wakeLockEnabled, isGameActive, cameraActive, acquireWakeLock, releaseWakeLock]);

  useEffect(() => {
    if (typeof document === 'undefined') return;
    const onVisibility = () => {
      if (document.visibilityState !== 'visible') return;
      if (resumeCameraOnVisibleRef.current) {
        resumeCameraOnVisibleRef.current = false;
        void startCameraRef.current?.();
      }
      if (wakeLockEnabled && (isGameActive || cameraActive)) {
        void acquireWakeLock();
      }
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [wakeLockEnabled, isGameActive, cameraActive, acquireWakeLock]);

  // Periodic tick loop (~150ms): drives GameSyncStateMachine timers + Lichess rate-limit countdown
  useEffect(() => {
    const timer = window.setInterval(() => runSyncTick(ctx), 150);

    return () => window.clearInterval(timer);
  }, [ctx]);

  // Capture current video frame into an ImageData object (capped at 720p). The phone's vision is
  // tuned to this size; cloud checks use the full-size twin kept by rememberFullFrame.
  const captureCurrentFrameImageData = useCallback((): ImageData | null => {
    const video = captureVideoRef.current;
    if (!video || video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) {
      return null;
    }
    const maxW = 1280;
    const maxH = 720;
    const scale = Math.min(1, maxW / video.videoWidth, maxH / video.videoHeight);
    const w = Math.max(1, Math.round(video.videoWidth * scale));
    const h = Math.max(1, Math.round(video.videoHeight * scale));

    if (!captureCanvasRef.current && typeof document !== 'undefined') {
      captureCanvasRef.current = document.createElement('canvas');
    }
    const canvas = captureCanvasRef.current;
    if (!canvas) return null;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const canvasCtx = canvas.getContext('2d', { willReadFrequently: true });
    if (!canvasCtx) return null;
    canvasCtx.drawImage(video, 0, 0, w, h);
    const small = canvasCtx.getImageData(0, 0, w, h);
    rememberFullFrame(ctx, small, video);
    return small;
  }, [ctx]);

  // Vision processing loop: ~12 FPS (~85ms) for camera engines
  useEffect(() => {
    let cancelled = false;
    const intervalMs = 85;

    const timer = window.setInterval(() => {
      if (cancelled || inFlightFrameRef.current) return;
      const engine = visionEngineRef.current;
      if (!engine) return;
      if (engine.isReady && !engine.isReady()) return;

      const sm = stateMachineRef.current!;
      const snap = sm.getSnapshot();
      const shouldCaptureRef = 
        !snap.awaitingBoardRestore &&
        (captureRefNextFrameRef.current || snap.needsReferenceRefresh);

      const frameCtx = {
        timestamp: Date.now(),
        fen: snap.currentFen,
        expectedFen: snap.pendingOpponent?.move.fenAfter ?? null,
        playerColor: snap.playerColor,
        corners: isBoardCalibratedRef.current ? cornersRef.current : null,
        captureReference: shouldCaptureRef,
      };

      if (!cameraActive || !streamRef.current) return;
      const imageData = captureCurrentFrameImageData();
      if (!imageData) return;

      const reqEngine = engine;
      const reqGameId = snap.gameId;
      const reqPosKey = `${snap.gameId ?? ''}|${snap.currentFen}|${snap.phase}|${snap.pendingOpponent?.move.uci ?? ''}`;
      const frameReqId = ++frameReqSeqRef.current;
      const frameStartMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
      inFlightFrameRef.current = true;

      void reqEngine
        .processFrame(imageData, frameCtx)
        .then((obs) => handleFrameObservation(ctx, { cancelled, sm, shouldCaptureRef, frameCtx, imageData, reqEngine, reqGameId, reqPosKey, frameStartMs }, obs))
        .catch((err) => {
          if (cancelled || visionEngineRef.current !== reqEngine) return;
          const msg = err instanceof Error ? err.message : String(err);
          setEngineError(msg);
        })
        .finally(() => {
          if (frameReqSeqRef.current === frameReqId) {
            inFlightFrameRef.current = false;
          }
        });
    }, intervalMs);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
      inFlightFrameRef.current = false;
    };
  }, [ctx, engineId, cameraActive, captureCurrentFrameImageData, executeSyncActions]);

  // Camera controls (strictly stops previous tracks before requesting new camera!)
  const refreshCameraDevices = useCallback(async () => {
    const devs = await enumerateVideoDevices();
    setCameraDevices(devs);
  }, []);

  const stopCamera = useCallback(() => {
    cameraReqIdRef.current += 1;
    resumeCameraOnVisibleRef.current = false;
    streamEndedUnsubRef.current?.();
    streamEndedUnsubRef.current = null;
    stopMediaStreamTracks(streamRef.current);
    streamRef.current = null;
    referenceFrameImageDataRef.current = null;
    referenceFrameFenRef.current = null;
    fullFramesRef.current = { slots: [], cloudFrames: [] };
    if (captureVideoRef.current) {
      captureVideoRef.current.srcObject = null;
    }
    lastObservationRef.current = null;
    setLastObservation(null);
    setCameraStream(null);
    setCameraActive(false);
    setCameraZoomState({ ...DEFAULT_CAMERA_ZOOM });
    // Never let a PENDING_SEND countdown blindly commit after the camera stopped or disconnected.
    const sm = stateMachineRef.current;
    if (sm && sm.getSnapshot().phase === 'PENDING_SEND') {
      const actions = sm.cancelPendingSend(Date.now(), {
        holdMove: false,
        reason: 'camera_stopped',
      });
      if (actions.length > 0) executeSyncActions(actions);
      syncSnapshot();
    }
  }, [executeSyncActions, syncSnapshot]);

  const setCameraZoom = useCallback(async (zoom: number) => {
    const stream = streamRef.current;
    if (!stream) return;
    try {
      const nextZoom = await applyTrackZoom(stream, zoom);
      setCameraZoomState(nextZoom);
      // Changing focal length changes board framing — invalidate old reference & prompt fresh alignment
      referenceFrameImageDataRef.current = null;
      referenceFrameFenRef.current = null;
      setIsBoardCalibrated(false);
    } catch {
      // Ignore transient zoom constraint rejections on mobile drivers
    }
  }, [setIsBoardCalibrated]);

  const startCamera = useCallback(
    async (opts?: { deviceId?: string | null; facingMode?: 'environment' | 'user' }) => {
      void unlockAudio();
      setCameraError(null);
      const reqId = ++cameraReqIdRef.current;
      // Clear any pending visibility auto-resume and detach the previous stream's ended watcher
      // before stopping prevStream tracks, so an `ended` event on prevStream cannot abort this switch.
      resumeCameraOnVisibleRef.current = false;
      streamEndedUnsubRef.current?.();
      streamEndedUnsubRef.current = null;
      const prevStream = streamRef.current;
      const prevTrackDeviceId =
        prevStream?.getVideoTracks?.()[0]?.getSettings?.().deviceId ?? null;
      const facing = opts?.facingMode ?? cameraFacingMode;
      const devId = opts?.deviceId !== undefined ? opts.deviceId : selectedDeviceId;
      const lensChanged = facing !== cameraFacingMode || devId !== selectedDeviceId;

      try {
        // CRITICAL: requestCameraStream always calls stopMediaStreamTracks(previousStream) first
        const nextStream = await requestCameraStream(prevStream, {
          deviceId: devId,
          facingMode: facing,
          width: 1280,
          height: 720,
          frameRate: 15,
        });

        // Superseded by stopCamera(), another startCamera(), or unmount while awaiting permission
        if (reqId !== cameraReqIdRef.current) {
          stopMediaStreamTracks(nextStream);
          return;
        }

        // Stop any interim stream that may have been assigned before installing nextStream
        if (streamRef.current && streamRef.current !== nextStream) {
          stopMediaStreamTracks(streamRef.current);
        }

        const nextTrackDeviceId =
          nextStream.getVideoTracks?.()[0]?.getSettings?.().deviceId ?? null;
        const sensorChanged =
          lensChanged ||
          (Boolean(prevStream) &&
            prevTrackDeviceId !== null &&
            nextTrackDeviceId !== null &&
            prevTrackDeviceId !== nextTrackDeviceId);

        streamRef.current = nextStream;
        streamEndedUnsubRef.current = watchStreamEnded(nextStream, () => {
          // The OS / browser reclaimed the camera (backgrounding, phone call, unplugged USB).
          // Tear down explicitly so the UI stops claiming "Camera Ready" over a frozen frame.
          if (streamRef.current !== nextStream) return;
          const hidden =
            typeof document !== 'undefined' && document.visibilityState === 'hidden';
          stopCamera();
          if (hidden) {
            resumeCameraOnVisibleRef.current = true;
            setCameraError('Camera was paused by the system. Resuming when you return…');
          } else {
            setCameraError('Camera disconnected. Tap Start Camera to resume.');
            speakSystemError('Camera disconnected. Tap start camera to resume.', 'urgent');
          }
        });
        setCameraStream(nextStream);
        setCameraFacingMode(facing);
        if (opts?.deviceId !== undefined) {
          setSelectedDeviceId(opts.deviceId ?? null);
        }
        if (sensorChanged) {
          hasCalibratedWithAiRef.current = false;
          referenceFrameImageDataRef.current = null;
          referenceFrameFenRef.current = null;
          setIsBoardCalibrated(false);
          lastObservationRef.current = null;
          setLastObservation(null);
        }

        if (typeof document !== 'undefined') {
          if (!captureVideoRef.current) {
            const v = document.createElement('video');
            v.muted = true;
            v.playsInline = true;
            v.autoplay = true;
            captureVideoRef.current = v;
          }
          captureVideoRef.current.srcObject = nextStream;
          try {
            await captureVideoRef.current.play();
          } catch {
            // Autoplay promise may resolve after metadata loads
          }
        }

        if (reqId !== cameraReqIdRef.current) {
          if (streamRef.current === nextStream) {
            streamEndedUnsubRef.current?.();
            streamEndedUnsubRef.current = null;
            stopMediaStreamTracks(nextStream);
            streamRef.current = null;
          }
          return;
        }

        setCameraActive(true);
        setCameraZoomState(readTrackZoomCapabilities(nextStream));
        await refreshCameraDevices();
      } catch (err) {
        if (reqId !== cameraReqIdRef.current) return;
        streamEndedUnsubRef.current?.();
        streamEndedUnsubRef.current = null;
        stopMediaStreamTracks(streamRef.current);
        streamRef.current = null;
        if (captureVideoRef.current) {
          captureVideoRef.current.srcObject = null;
        }
        setCameraStream(null);
        setCameraActive(false);
        setCameraZoomState({ ...DEFAULT_CAMERA_ZOOM });
        const msg = err instanceof Error ? err.message : String(err);
        setCameraError(msg);
        speakSystemError(`Camera error: ${msg}`, 'high');
      }
    },
    [
      cameraFacingMode,
      selectedDeviceId,
      refreshCameraDevices,
      setIsBoardCalibrated,
      speakSystemError,
      stopCamera,
      unlockAudio,
    ]
  );
  startCameraRef.current = () => startCamera();

  const switchCameraFacing = useCallback(async () => {
    const nextFacing = cameraFacingMode === 'environment' ? 'user' : 'environment';
    setSelectedDeviceId(null);
    await startCamera({ deviceId: null, facingMode: nextFacing });
  }, [cameraFacingMode, startCamera]);

  const selectCameraDevice = useCallback(
    async (deviceId: string) => {
      setSelectedDeviceId(deviceId);
      await startCamera({ deviceId, facingMode: cameraFacingMode });
    },
    [cameraFacingMode, startCamera]
  );

  // Cleanup camera, engine, wake lock, and audio on unmount
  useEffect(() => {
    return () => {
      cameraReqIdRef.current += 1;
      engineSwitchReqIdRef.current += 1;
      streamEndedUnsubRef.current?.();
      streamEndedUnsubRef.current = null;
      stopMediaStreamTracks(streamRef.current);
      streamRef.current = null;
      void releaseWakeLock();
      visionEngineDisposedRef.current = true;
      void visionEngineRef.current?.dispose();
      visionEngineRef.current = null;
      audioManagerRef.current?.dispose();
      audioDisposedRef.current = true;
      void maiaAdapterRef.current?.disconnect();
      void lichessAdapterRef.current?.disconnect();
    };
  }, [releaseWakeLock]);

  // Vision Engine Switcher (monotonic request ID prevents stale async init races)
  const selectVisionEngine = useCallback(
    async (nextId: VisionEngineId) => {
      const reqId = ++engineSwitchReqIdRef.current;
      setEngineError(null);
      setEngineLoading(true);
      setEngineReady(false);
      lastObservationRef.current = null;
      setLastObservation(null);

      const prevEngine = visionEngineRef.current;
      visionEngineRef.current = null;
      try {
        await prevEngine?.dispose();
      } catch {
        // Ignore previous engine dispose errors
      }

      if (reqId !== engineSwitchReqIdRef.current) return;

      engineIdRef.current = nextId;
      setEngineId(nextId);

      const calibratedCorners = isBoardCalibratedRef.current ? cornersRef.current : null;
      let candidateEngine: BoardVisionEngine | null = null;

      try {
        if (nextId === 'hybrid-neural') {
          const hybrid = new HybridVisionEngine({
            orientation: orientationRef.current,
            corners: calibratedCorners,
            onProgress: (p) => {
              if (visionEngineRef.current === hybrid) {
                setNeuralProgress(p);
              }
            },
          });
          candidateEngine = hybrid;
          visionEngineRef.current = hybrid;
          await hybrid.init();
          if (reqId !== engineSwitchReqIdRef.current) {
            void Promise.resolve(hybrid.dispose()).catch(() => {});
            return;
          }
        } else if (nextId === 'classical-diff') {
          const classical = new ClassicalDiffEngine({
            corners: cornersRef.current,
            orientation: orientationRef.current,
          });
          candidateEngine = classical;
          await classical.init();
          if (reqId !== engineSwitchReqIdRef.current) {
            void Promise.resolve(classical.dispose()).catch(() => {});
            return;
          }
        } else if (nextId === 'neural-wasm') {
          const neural = new NeuralWasmEngine({
            orientation: orientationRef.current,
            corners: calibratedCorners,
            onProgress: (p) => {
              if (visionEngineRef.current === neural) {
                setNeuralProgress(p);
              }
            },
          });
          candidateEngine = neural;
          visionEngineRef.current = neural;
          await neural.init();
          if (reqId !== engineSwitchReqIdRef.current) {
            void Promise.resolve(neural.dispose()).catch(() => {});
            return;
          }
        }

        visionEngineRef.current = candidateEngine;
        visionEngineDisposedRef.current = false;
        adoptReferenceFrame(candidateEngine);
        setEngineReady(true);
      } catch (err) {
        if (reqId !== engineSwitchReqIdRef.current) {
          if (candidateEngine) {
            void Promise.resolve(candidateEngine.dispose()).catch(() => {});
          }
          return;
        }
        const msg = err instanceof Error ? err.message : String(err);
        if (candidateEngine) {
          if (visionEngineRef.current === candidateEngine) visionEngineRef.current = null;
          void Promise.resolve(candidateEngine.dispose()).catch(() => {});
        }
        // Never leave the player with no vision (a mid-game switch would otherwise strand
        // them): fall back to the zero-download classical engine, which cannot fail to load.
        if (nextId !== 'classical-diff') {
          try {
            const fallback = new ClassicalDiffEngine({
              corners: cornersRef.current,
              orientation: orientationRef.current,
            });
            await fallback.init();
            if (reqId !== engineSwitchReqIdRef.current) {
              void Promise.resolve(fallback.dispose()).catch(() => {});
              return;
            }
            visionEngineRef.current = fallback;
            visionEngineDisposedRef.current = false;
            adoptReferenceFrame(fallback);
            engineIdRef.current = 'classical-diff';
            setEngineId('classical-diff');
            setEngineError(`${msg} — switched to Classical Diff.`);
            setEngineReady(true);
            speakSystemError('Vision engine failed to load. Using classical vision instead.', 'high');
            return;
          } catch {
            // Fall through to the plain error state below
          }
        }
        setEngineError(msg);
        setEngineReady(false);
        speakSystemError(`Vision engine error: ${msg}`, 'high');
      } finally {
        if (reqId === engineSwitchReqIdRef.current) {
          setEngineLoading(false);
        }
      }
    },
    [adoptReferenceFrame, speakSystemError]
  );

  const clearNeuralCache = useCallback(async () => {
    await clearNeuralModelCache();
    setNeuralProgress({
      ...DEFAULT_NEURAL_PROGRESS,
      message: 'Cached model cleared',
    });
  }, []);

  const retryNeuralDownload = useCallback(async () => {
    setEngineError(null);
    const eng = visionEngineRef.current;
    if (eng instanceof HybridVisionEngine) {
      await eng.retryNeuralInit();
      return;
    }
    if (eng instanceof NeuralWasmEngine) {
      setEngineLoading(true);
      try {
        await eng.init();
        if (visionEngineRef.current === eng) {
          setEngineReady(true);
        }
      } catch (err) {
        if (visionEngineRef.current === eng) {
          setEngineError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (visionEngineRef.current === eng) {
          setEngineLoading(false);
        }
      }
    }
  }, []);

  // Calibration Actions
  const setCorners = useCallback(
    (next: BoardCorners) => {
      cornerEpochRef.current += 1;
      cornersRef.current = next;
      setCornersState(next);
      const eng = visionEngineRef.current;
      if (isConvexQuad(next, 0.01)) {
        const inferredOrient = inferOrientationFromCorners(next, orientationRef.current);
        if (inferredOrient !== orientationRef.current) {
          orientationRef.current = inferredOrient;
          setBoardOrientation(inferredOrient);
        }
        syncEngineOrientationAndCorners(eng, next, inferredOrient);
        reprojectReferenceFrameIfValid(eng);
        return;
      }
      try {
        eng?.setCorners?.(next);
        reprojectReferenceFrameIfValid(eng);
      } catch {
        // Ignore non-convex transient drags while pointer is moving
      }
    },
    [reprojectReferenceFrameIfValid]
  );

  const flipBoardOrientation = useCallback(() => {
    cornerEpochRef.current += 1;
    const prevOrient = orientationRef.current;
    const nextOrient: BoardOrientation = prevOrient === 'white' ? 'black' : 'white';
    orientationRef.current = nextOrient;
    setBoardOrientation(nextOrient);

    const rotated = transitionCanonicalCorners(cornersRef.current, prevOrient, nextOrient);
    cornersRef.current = rotated;
    setCornersState(rotated);

    const eng = visionEngineRef.current;
    syncEngineOrientationAndCorners(eng, rotated, nextOrient);
    reprojectReferenceFrameIfValid(eng);
  }, [reprojectReferenceFrameIfValid]);

  const autoDetectCorners = useCallback(async () => {
    setAutoDetectingCorners(true);
    setEngineError(null);
    try {
      const img = captureCurrentFrameImageData();
      if (!img) {
        throw new Error('Start the camera first to auto-detect board corners.');
      }

      const eng = visionEngineRef.current;
      if (
        (eng instanceof NeuralWasmEngine && eng.isReady()) ||
        (eng instanceof HybridVisionEngine && eng.isNeuralReady())
      ) {
        const neuralTarget = eng instanceof HybridVisionEngine ? eng.getNeuralEngine() : eng;
        const obs = await neuralTarget.processFrame(img, {
          timestamp: Date.now(),
          fen: stateMachineRef.current!.getSnapshot().currentFen,
          playerColor: orientationRef.current === 'black' ? 'b' : 'w',
        });
        if (obs.detectedCorners) {
          setCorners(obs.detectedCorners);
          setIsBoardCalibrated(true);
          return;
        }
      }

      const est = estimateBoardCorners(img);
      if (est.corners) {
        const nextCorners =
          orientationRef.current === 'black' ? rotateCorners180(est.corners) : est.corners;
        setCorners(nextCorners);
        setIsBoardCalibrated(true);
      } else {
        throw new Error('Could not detect board edges automatically — drag the 4 corner handles.');
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setEngineError(msg);
    } finally {
      setAutoDetectingCorners(false);
    }
  }, [captureCurrentFrameImageData, setCorners, setIsBoardCalibrated]);

  const captureReferenceFrameNow = useCallback(() => {
    const sm = stateMachineRef.current!;
    const fen = sm.getSnapshot().currentFen;
    const eng = visionEngineRef.current;

    const img = captureCurrentFrameImageData();
    if (img) {
      eng?.setReferenceFrame?.(img, fen);
      referenceFrameImageDataRef.current = img;
      referenceFrameFenRef.current = fen;
      sawHandSinceRefCaptureRef.current = false;
      haloHoldStartedAtMsRef.current = null;
      prevHaloGrayRef.current = null;
      sm.acknowledgeReferenceFrame();
      captureRefNextFrameRef.current = false;
    } else {
      captureRefNextFrameRef.current = true;
    }
  }, [captureCurrentFrameImageData]);

  const confirmManualCalibration = useCallback(() => {
    setIsBoardCalibrated(true);
    captureReferenceFrameNow();
  }, [captureReferenceFrameNow]);

  const runLightingDiagnostics = useCallback(() => {
    const img = captureCurrentFrameImageData();
    if (!img) {
      setLightingDiagnostics({
        glarePercent: 0,
        darkShadowPercent: 0,
        meanLuminance: 0,
        contrastScore: 0,
        evennessScore: 0,
        status: 'poor',
        tip: 'Start the camera to run live glare and contrast diagnostics.',
      });
      return;
    }
    const diag = analyzeBoardLighting(img, cornersRef.current);
    setLightingDiagnostics(diag);
  }, [captureCurrentFrameImageData]);

  // AI Vision Proxy (Firebase Cloud Function -> OpenRouter VLM)
  const updateAiVisionSettings = useCallback((patch: Partial<AiVisionSettings>) => {
    setAiVisionSettings((prev) => {
      const next: AiVisionSettings = {
        ...prev,
        ...patch,
        model: DEFAULT_VLM_MODEL,
        shadowModel: DEFAULT_SHADOW_VLM_MODEL,
        shadowCompareEnabled: false,
        periodicIntervalSec: 0,
      };
      aiVisionSettingsRef.current = next;
      try {
        window.localStorage?.setItem(AI_VISION_SETTINGS_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage quota or private-mode errors
      }
      return next;
    });
  }, []);

  const checkAiVisionHealth = useCallback(async () => {
    setAiVisionHealthLoading(true);
    try {
      const health = await checkVisionProxyHealth();
      setAiVisionHealth(health);
    } finally {
      setAiVisionHealthLoading(false);
    }
  }, []);

  const isLiveBoardStillMatchingAnalyzedFrame = useCallback(
    (analyzedBoardFp: Float32Array, maxDiff = 0.02): boolean => {
      if (lastObservationRef.current?.isHandPresent) return false;
      const liveImg = captureCurrentFrameImageData() ?? lastCleanFrameRef.current?.imageData ?? null;
      if (!liveImg) return true;
      const liveFp = computeBoardFingerprint(
        liveImg,
        isBoardCalibratedRef.current ? cornersRef.current : null
      );
      return computeFingerprintDiff(analyzedBoardFp, liveFp) < maxDiff;
    },
    [captureCurrentFrameImageData]
  );

  const runAiVisionTask = useCallback(
    (mode: VlmMode,
      trigger: 'manual' | 'periodic',
      opts?: {
        triggerReason?: string;
        overrideFrame?: ImageData | null;
        fromAutoEscalation?: boolean;
        localSignals?: VlmLocalSignals;
        obs?: BoardObservation | null;
        cleanAnchor?: CleanAnchor | null;
      }) => runAiVisionTaskImpl(ctx, mode, trigger, opts),
    [ctx]
  );

  runAiVisionTaskRef.current = runAiVisionTask;

  const aiCalibrateBoard = useCallback(async () => {
    const sm = stateMachineRef.current;
    const phase = sm?.getSnapshot().phase ?? 'IDLE';
    const isMidGame =
      phase !== 'IDLE' &&
      phase !== 'CALIBRATING' &&
      phase !== 'GAME_OVER' &&
      phase !== 'TIME_SCRAMBLE';
    await runAiVisionTask(isMidGame ? 'calibrate_and_sync' : 'calibrate', 'manual');
  }, [runAiVisionTask]);

  const aiResyncBoard = useCallback(
    async (opts?: { alsoRecalibrate?: boolean }) => {
      if (aiVisionBusyRef.current) return;

      if (opts?.alsoRecalibrate) {
        await runAiVisionTask('calibrate_and_sync', 'manual');
        return;
      }

      const img = captureCurrentFrameImageData();
      const snap = stateMachineRef.current?.getSnapshot();
      const obs = lastObservationRef.current;
      const obsFresh = Boolean(obs) && Date.now() - obs!.timestamp < 2000;
      const isMidGame =
        Boolean(snap) &&
        snap!.phase !== 'IDLE' &&
        snap!.phase !== 'GAME_OVER' &&
        snap!.phase !== 'TIME_SCRAMBLE' &&
        snap!.phase !== 'PENDING_SEND';
      const hasCalibrated =
        isBoardCalibratedRef.current && isConvexQuad(cornersRef.current, 0.01);
      const beforeMatchesCurrent =
        Boolean(referenceFrameImageDataRef.current) &&
        referenceFrameFenRef.current === snap?.currentFen;

      if (
        img &&
        obs &&
        obsFresh &&
        !obs.isHandPresent &&
        isMidGame &&
        hasCalibrated &&
        beforeMatchesCurrent &&
        chooseVlmEscalationMode(obs, snap!.currentFen) === 'disambiguate'
      ) {
        await runAiDisambiguateImpl(ctx, img, obs, {
          trigger: 'manual',
          triggerReason: 'manual_rescan_disambiguate',
        });
        return;
      }

      await runAiVisionTask('resync', 'manual', { overrideFrame: img, obs });
    },
    [captureCurrentFrameImageData, ctx, runAiVisionTask]
  );

  // Pre-game (IDLE) and game-start board setup verification:
  // 1) Instant 0ms pass if board fingerprint already verified post-calibration,
  // 2) Instant ~0ms local MobileNetV4 64-square fast-path when loaded and confident,
  // 3) Fast cloud VLM `resync` (low reasoning) with full triggerReason logging if neural is unavailable or flags a square.
  const runStartSetupCheck = useCallback(
    (frameImg: ImageData,
      isRecheck: boolean,
      opts?: { reason?: string; obs?: BoardObservation | null }) => runStartSetupCheckImpl(ctx, frameImg, isRecheck, opts),
    [ctx]
  );

  runStartSetupCheckRef.current = runStartSetupCheck;

  const recheckBoardSetup = useCallback(async () => {
    const img = captureCurrentFrameImageData();
    if (!img) return;
    const isPreGame = stateMachineRef.current?.getSnapshot().phase === 'IDLE';
    await runStartSetupCheck(img, true, {
      reason: isPreGame ? 'pre_game_recheck_manual' : 'in_game_recheck_manual',
      obs: lastObservationRef.current,
    });
  }, [captureCurrentFrameImageData, runStartSetupCheck]);

  const cancelPendingStartGame = useCallback(() => {
    setPendingStartGameConfig(null);
  }, [setPendingStartGameConfig]);

  const dismissBoardSetupCheck = useCallback(() => {
    const sm = stateMachineRef.current!;
    const snap = sm.getSnapshot();
    const isPreGame = snap.phase === 'IDLE';
    pendingStartSetupCheckGameIdRef.current = null;
    proactivePreGameCheckPendingRef.current = false;
    setupMismatchFingerprintRef.current = null;
    setupRecheckChangedSinceMsRef.current = null;
    const img = captureCurrentFrameImageData();
    if (img) {
      if (isPreGame) {
        verifiedSetupFingerprintRef.current = computeBoardFingerprint(
          img,
          isBoardCalibratedRef.current ? cornersRef.current : null
        );
        verifiedSetupFrameRef.current = img;
      } else {
        visionEngineRef.current?.setReferenceFrame?.(img, snap.currentFen);
        referenceFrameImageDataRef.current = img;
        referenceFrameFenRef.current = snap.currentFen;
        sawHandSinceRefCaptureRef.current = false;
        haloHoldStartedAtMsRef.current = null;
        prevHaloGrayRef.current = null;
        sm.acknowledgeReferenceFrame();
        captureRefNextFrameRef.current = false;
      }
    }
    setBoardSetupCheck({
      status: 'ok',
      gameId: isPreGame ? null : snap.gameId,
      hint: null,
      discrepancies: [],
      checkedAtMs: Date.now(),
      source: null,
    });
    if (isPreGame && pendingStartGameConfigRef.current) {
      const queued = pendingStartGameConfigRef.current;
      setPendingStartGameConfig(null);
      void launchPlatformGameRef.current?.(queued);
    }
  }, [captureCurrentFrameImageData, setBoardSetupCheck, setPendingStartGameConfig]);

  // Event-driven Cloud Vision disambiguation when local CV is stuck/uncertain:
  // sends tightly cropped BEFORE|AFTER board composite + exact legal move list (~2-4s).
  const runAiDisambiguate = useCallback(
    (
      frameImg: ImageData,
      obs: BoardObservation,
      opts?: { trigger?: 'manual' | 'periodic'; triggerReason?: string; localSignals?: VlmLocalSignals }
    ) => runAiDisambiguateImpl(ctx, frameImg, obs, opts),
    [ctx]
  );

  runAiDisambiguateRef.current = runAiDisambiguate;

  // Gated Periodic Auto-Calibrate & Sync Scheduler (checks every 5s; skips static/hidden/hand frames)
  useEffect(() => {
    if (aiVisionSettings.periodicIntervalSec <= 0 || !cameraActive) return;

    const timer = window.setInterval(() => {
      const img = captureCurrentFrameImageData();
      if (!img) return;

      const sm = stateMachineRef.current!;
      const snap = sm.getSnapshot();
      const obs = lastObservationRef.current;
      const fp = computeFrameFingerprint(
        img,
        16,
        isBoardCalibratedRef.current ? cornersRef.current : null
      );
      const frameDiff = computeFingerprintDiff(lastAiFingerprintRef.current, fp);

      // ADR-002 Pillar A: skip this 5s periodic tick if slow motion or an arm in the outer halo
      // indicates a hand is over the board (zero deadlock risk since the timer checks every 5s).
      const periodicSlowMotion = Boolean(obs && obs.motionScore > SLOW_MOTION_SETTLE_THRESHOLD);
      const periodicHaloHand =
        isBoardCalibratedRef.current && referenceFrameImageDataRef.current
          ? computeBoardOuterHaloMetrics(
              img,
              referenceFrameImageDataRef.current,
              cornersRef.current
            ).haloHandLikely
          : false;

      const gate = shouldTriggerPeriodicVlmSync({
        intervalSec: aiVisionSettingsRef.current.periodicIntervalSec,
        onlyWhenChangedOrUncertain: aiVisionSettingsRef.current.onlyWhenChangedOrUncertain,
        cameraActive,
        tabVisible: typeof document === 'undefined' ? true : document.visibilityState === 'visible',
        isBusy: aiVisionBusyRef.current,
        isHandPresent: Boolean(obs?.isHandPresent) || periodicSlowMotion || periodicHaloHand,
        phase: snap.phase,
        lastConfidence: obs?.confidence ?? 0,
        hasCalibratedWithAi: hasCalibratedWithAiRef.current,
        nowMs: Date.now(),
        lastRunAtMs: lastAiRunAtRef.current,
        frameDiffSinceLastRun: frameDiff,
      });

      if (gate.shouldRun) {
        const mode: VlmMode =
          snap.phase === 'IDLE' || snap.phase === 'CALIBRATING'
            ? 'calibrate'
            : 'calibrate_and_sync';
        void runAiVisionTask(mode, 'periodic');
      }
    }, 5000);

    return () => window.clearInterval(timer);
  }, [
    aiVisionSettings.periodicIntervalSec,
    cameraActive,
    captureCurrentFrameImageData,
    runAiVisionTask,
  ]);

  // Platform controls
  const setPlatformId = useCallback((id: PlatformId) => {
    if (platformIdRef.current === 'lichess' && id !== 'lichess') {
      lichessAdapterRef.current?.cancelSeek();
      setIsSeeking(false);
    }
    if (platformIdRef.current !== id) {
      // A start queued behind the board check belongs to the tab it was made on
      setPendingStartGameConfig(null);
    }
    platformIdRef.current = id;
    setPlatformIdState(id);
    saveUserPreferences({ platformId: id });
    setPlatformError(null);
    if (id === 'maia3') {
      setPlatformConnected(true);
      setPlatformStatusText('Maia-3 local engine');
    } else {
      const lichess = lichessAdapterRef.current!;
      setPlatformConnected(lichess.isConnected());
      if (lichess.isConnected()) {
        const cachedUser = lichessAccount?.username;
        setPlatformStatusText(cachedUser ? `Connected as ${cachedUser}` : 'Connected to Lichess');
      } else if (lichess.isAuthenticated()) {
        setPlatformStatusText('Connecting to Lichess...');
        void lichess
          .connect()
          .then(async () => {
            if (!lichess.isConnected() || !lichess.isAuthenticated()) return;
            const acct = await lichess.getAccountInfo();
            if (!lichess.isConnected() || !lichess.isAuthenticated()) return;
            setLichessAccount(acct);
            setLichessOngoingGames(lichess.getOngoingGames());
            setLichessChallenges(lichess.getIncomingChallenges());
            setLichessOutgoingChallenges(lichess.getOutgoingChallenges());
            if (platformIdRef.current === 'lichess') {
              setPlatformConnected(true);
              setPlatformStatusText(`Connected as ${acct.username}`);
            }
          })
          .catch((err) => {
            const msg = err instanceof Error ? err.message : String(err);
            if (platformIdRef.current === 'lichess') {
              setPlatformConnected(false);
              setPlatformError(msg);
            }
          });
      } else {
        setPlatformStatusText('Sign in to Lichess to play online');
      }
    }
  }, [lichessAccount, setPendingStartGameConfig]);

  const updateMaiaSettings = useCallback((patch: Partial<Maia3UiSettings>) => {
    setMaiaSettings((prev) => {
      const mirroredPatch: Partial<Maia3UiSettings> =
        patch.maiaElo !== undefined && patch.playerElo === undefined
          ? { ...patch, playerElo: patch.maiaElo }
          : patch;
      const next = { ...prev, ...mirroredPatch };
      maiaAdapterRef.current!.configure({
        maiaElo: next.maiaElo,
        playerElo: next.playerElo,
        modelTier: '23m',
        allowHeuristicFallback: false,
        temperature: next.temperature,
      });
      saveUserPreferences({ maia: next });
      return next;
    });
  }, []);

  const preloadMaiaModel = useCallback(async () => {
    setPlatformError(null);
    try {
      await maiaAdapterRef.current!.preloadModel('23m');
      setMaiaUsingFallback(false);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setPlatformError(msg);
    }
  }, []);

  // Lichess Auth & Controls
  const lichessSaveAndConnectToken = useCallback(
    async (token: string) => {
      setPlatformError(null);
      const lichess = lichessAdapterRef.current!;
      try {
        lichess.setPersonalToken(token);
        setLichessAuthenticated(lichess.isAuthenticated());
        await lichess.connect({ token });
        const acct = await lichess.getAccountInfo();
        setLichessAccount(acct);
        setLichessOngoingGames(lichess.getOngoingGames());
        setLichessChallenges(lichess.getIncomingChallenges());
        setLichessOutgoingChallenges(lichess.getOutgoingChallenges());
        setPlatformConnected(true);
        setPlatformStatusText(`Connected as ${acct.username}`);
        setLichessTokenInput('');
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setPlatformError(msg);
        speakSystemError(`Lichess connection failed. ${msg}`);
      }
    },
    [speakSystemError]
  );

  const lichessStartOAuth = useCallback(
    async (clientId: string) => {
      setPlatformError(null);
      const lichess = lichessAdapterRef.current!;
      const redirectUri =
        typeof window !== 'undefined'
          ? `${window.location.origin}${window.location.pathname}`
          : 'http://localhost:5173/';
      try {
        await lichess.startOAuthLogin(clientId.trim() || 'overboard', redirectUri, {
          redirect: true,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setPlatformError(msg);
      }
    },
    []
  );

  const lichessLogout = useCallback(async () => {
    const lichess = lichessAdapterRef.current!;
    await lichess.logout(false);
    setLichessAuthenticated(false);
    setLichessAccount(null);
    setLichessOngoingGames([]);
    setLichessChallenges([]);
    setLichessOutgoingChallenges([]);
    setPlatformConnected(false);
    setPlatformStatusText('Signed out of Lichess');
  }, []);

  const lichessReconnectOngoing = useCallback(
    async (gameId?: string) => {
      setPlatformError(null);
      try {
        await lichessAdapterRef.current!.reconnectToOngoingGame(gameId);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setPlatformError(msg);
        speakSystemError(msg, 'high');
      }
    },
    [speakSystemError]
  );

  const lichessCancelSeek = useCallback(() => {
    lichessAdapterRef.current!.cancelSeek();
    setIsSeeking(false);
    setPlatformStatusText('Seek canceled');
  }, []);

  const lichessCancelChallenge = useCallback(async (challengeId?: string) => {
    setPlatformError(null);
    try {
      await lichessAdapterRef.current!.cancelChallenge(challengeId);
      setLichessOutgoingChallenges(lichessAdapterRef.current!.getOutgoingChallenges());
      setPlatformStatusText('Challenge canceled');
    } catch (err) {
      setLichessOutgoingChallenges(lichessAdapterRef.current!.getOutgoingChallenges());
      const msg = err instanceof Error ? err.message : String(err);
      setPlatformError(msg);
    }
  }, []);

  const lichessAcceptChallenge = useCallback(
    async (challengeId: string) => {
      setPlatformError(null);
      try {
        await lichessAdapterRef.current!.acceptChallenge(challengeId);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setPlatformError(msg);
        speakSystemError(msg, 'high');
      } finally {
        setLichessChallenges(lichessAdapterRef.current!.getIncomingChallenges());
      }
    },
    [speakSystemError]
  );

  const lichessDeclineChallenge = useCallback(async (challengeId: string) => {
    try {
      await lichessAdapterRef.current!.declineChallenge(challengeId);
    } catch {
      // Ignore
    } finally {
      setLichessChallenges(lichessAdapterRef.current!.getIncomingChallenges());
    }
  }, []);

  // Launch game directly on the active platform (Maia-3 or Lichess)
  const launchPlatformGame = useCallback(
    async (config: StartGameConfig) => {
      void unlockAudio();
      setPlatformError(null);
      setPendingStartGameConfig(null);
      const adapter = getActivePlatform();

      if (platformIdRef.current === 'lichess' && config.mode === 'seek') {
        setIsSeeking(true);
        setPlatformStatusText('Seeking Lichess opponent...');
      }

      try {
        if (platformIdRef.current === 'lichess') {
          const lichess = lichessAdapterRef.current!;
          if (!lichess.isConnected()) {
            await lichess.connect();
          }
        } else {
          // Nobody would be at the board if a friend accepted halfway through a bot game
          const lichess = lichessAdapterRef.current!;
          for (const { id } of lichess.getOutgoingChallenges()) {
            void lichess.cancelChallenge(id).catch(() => {});
          }
          const maia = maiaAdapterRef.current!;
          maia.configure({
            maiaElo: maiaSettings.maiaElo,
            playerElo: maiaSettings.playerElo,
            modelTier: '23m',
            allowHeuristicFallback: false,
            temperature: maiaSettings.temperature,
          });
        }

        await adapter.startGame(config);
      } catch (err) {
        if (config.mode === 'seek') {
          setIsSeeking(false);
        }
        const errCode =
          typeof err === 'object' && err !== null && 'code' in err
            ? String((err as { code?: unknown }).code ?? '')
            : '';
        if (
          errCode === 'SEEK_CANCELED' ||
          errCode === 'CHALLENGE_CANCELED' ||
          errCode === 'SUPERSEDED'
        ) {
          return;
        }
        const msg = err instanceof Error ? err.message : String(err);
        setPlatformError(msg);
        speakSystemError(`Could not start game. ${msg}`);
      }
    },
    [getActivePlatform, maiaSettings, setPendingStartGameConfig, speakSystemError, unlockAudio]
  );

  launchPlatformGameRef.current = launchPlatformGame;

  // Start / Control Game — gates live game & clock start behind fast pre-game board verification
  const startGame = useCallback(
    async (config: StartGameConfig) => {
      void unlockAudio();
      setPlatformError(null);

      const isStandardStart =
        !config.initialFen ||
        config.initialFen === 'startpos' ||
        config.initialFen === STARTING_FEN;
      const shouldVerifyPreGame =
        isBoardCalibratedRef.current &&
        aiVisionSettingsRef.current.autoEscalateOnUncertain &&
        isStandardStart &&
        stateMachineRef.current?.getSnapshot().phase === 'IDLE';

      if (!shouldVerifyPreGame) {
        await launchPlatformGame(config);
        return;
      }

      const frameImg = captureCurrentFrameImageData() ?? lastCleanFrameRef.current?.imageData ?? null;
      if (!frameImg) {
        await launchPlatformGame(config);
        return;
      }

      const activeCorners = cornersRef.current;
      const hasValidCorners = isConvexQuad(activeCorners, 0.01);
      const boardFp = computeBoardFingerprint(frameImg, hasValidCorners ? activeCorners : null);

      // Fast-path 1: already verified post-calibration and board hasn't changed -> 0ms launch
      if (
        verifiedSetupFingerprintRef.current &&
        boardSetupCheckRef.current.status === 'ok' &&
        computeFingerprintDiff(verifiedSetupFingerprintRef.current, boardFp) < 0.025
      ) {
        recordVisionInvocation({
          timestamp: Date.now(),
          source: 'cached_precheck',
          mode: 'setup_check',
          triggerReason: 'pre_game_start_check:cached_fingerprint',
          latencyMs: 0,
          outcome: 'ok',
        });
        verifiedSetupFrameRef.current = frameImg;
        await launchPlatformGame(config);
        return;
      }

      // Fast-path 2: on-device MobileNetV4 confirms all 64 starting squares -> ~0ms launch
      const activeObs = lastObservationRef.current;
      const obsFreshAndClean =
        Boolean(activeObs?.probs) &&
        !activeObs!.isHandPresent &&
        Date.now() - activeObs!.timestamp < 2500;
      if (obsFreshAndClean) {
        const localCheck = verifyBoardSetupLocally(activeObs!.probs, STARTING_FEN);
        if (localCheck.passed) {
          verifiedSetupFingerprintRef.current = boardFp;
          verifiedSetupFrameRef.current = frameImg;
          recordVisionInvocation({
            timestamp: Date.now(),
            source: 'local_neural',
            mode: 'setup_check',
            triggerReason: `pre_game_start_check:${localCheck.reason}`,
            latencyMs: 0,
            outcome: 'ok',
            details: `mean=${localCheck.meanConfidence.toFixed(2)}`,
          });
          setBoardSetupCheck({
            status: 'ok',
            gameId: null,
            hint: 'Board setup verified.',
            discrepancies: [],
            checkedAtMs: Date.now(),
            source: 'local_neural',
          });
          await launchPlatformGame(config);
          return;
        }
      }

      // Otherwise, hold game & clock start while verification runs (or while user fixes mismatch)
      setPendingStartGameConfig(config);

      // If a proactive check is already in-flight, just wait for it to finish and auto-launch
      if (aiVisionBusyRef.current && boardSetupCheckRef.current.status === 'checking') {
        return;
      }

      // If a pre-game mismatch is already known for this unchanged board, speak it right away
      if (
        boardSetupCheckRef.current.status === 'mismatch' &&
        boardSetupCheckRef.current.gameId === null &&
        setupMismatchFingerprintRef.current &&
        computeFingerprintDiff(setupMismatchFingerprintRef.current, boardFp) < 0.02
      ) {
        if (boardSetupCheckRef.current.hint) {
          audioManagerRef.current?.playCue({
            type: 'MISMATCH_WARNING',
            text: boardSetupCheckRef.current.hint,
            priority: 'high',
            timestamp: Date.now(),
          });
        }
        return;
      }

      await runStartSetupCheck(frameImg, false, {
        reason: 'pre_game_start_check',
        obs: activeObs,
      });
    },
    [
      captureCurrentFrameImageData,
      launchPlatformGame,
      recordVisionInvocation,
      runStartSetupCheck,
      setBoardSetupCheck,
      setPendingStartGameConfig,
      unlockAudio,
    ]
  );

  const resignGame = useCallback(async () => {
    try {
      await getActivePlatform().resign();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setPlatformError(msg);
      speakSystemError(msg, 'high');
    }
  }, [getActivePlatform, speakSystemError]);

  const abortGame = useCallback(async () => {
    try {
      await getActivePlatform().abort();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setPlatformError(msg);
      speakSystemError(msg, 'high');
    }
  }, [getActivePlatform, speakSystemError]);

  /** Say something and show it briefly on screen. */
  const announceNotice = useCallback((text: string) => {
    setGameNotice({ id: Date.now(), text });
    audioManagerRef.current?.playCue({
      type: 'GAME_EVENT',
      text,
      priority: 'normal',
      timestamp: Date.now(),
    });
  }, []);

  const offerDraw = useCallback(async () => {
    try {
      const accepted = await getActivePlatform().offerDraw();
      // An accepted draw ends the game, and the result announces itself
      if (accepted === true) return;
      announceNotice(accepted === false ? 'Maia declines the draw.' : 'Draw offer sent.');
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setPlatformError(msg);
      speakSystemError(msg, 'high');
    }
  }, [announceNotice, getActivePlatform, speakSystemError]);

  /** Run one Lichess game action, surfacing a failure instead of swallowing it. */
  const runLichessAction = useCallback(
    async (action: (lichess: LichessPlatformAdapter) => Promise<void>) => {
      try {
        await action(lichessAdapterRef.current!);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setPlatformError(msg);
        speakSystemError(msg, 'high');
      }
    },
    [speakSystemError]
  );

  const respondToDraw = useCallback(
    async (accept: boolean) => {
      setOpponentStatus({ ...opponentStatusRef.current, offersDraw: false });
      await runLichessAction((l) => (accept ? l.offerDraw() : l.declineDraw()));
    },
    [runLichessAction, setOpponentStatus]
  );

  const respondToTakeback = useCallback(
    async (accept: boolean) => {
      setOpponentStatus({ ...opponentStatusRef.current, requestsTakeback: false });
      await runLichessAction((l) => (accept ? l.acceptTakeback() : l.declineTakeback()));
    },
    [runLichessAction, setOpponentStatus]
  );

  const claimVictory = useCallback(
    () => runLichessAction((l) => l.claimVictory()),
    [runLichessAction]
  );

  const retryBotMove = useCallback(() => {
    setBotMoveFailed(false);
    setPlatformError(null);
    maiaAdapterRef.current?.retryTurn();
  }, []);

  const resetGame = useCallback(() => {
    // Stop any running local bot clock/turn and detach any active Lichess game stream
    // so stale gameState/gameOver ticks cannot pull the user back off the Home screen.
    maiaAdapterRef.current?.stopGame();
    lichessAdapterRef.current?.detachGame();
    setLichessOngoingGames(lichessAdapterRef.current!.getOngoingGames());
    audioManagerRef.current?.stopAll();

    const sm = stateMachineRef.current!;
    const actions = sm.reset();
    executeSyncActions(actions);
    syncSnapshot();
    setRepeatCountdownMs(0);
    setMaiaEval(null);
    setMaiaTopMoves([]);
    setIsSeeking(false);
    setPlatformError(null);
    setOpponentStatus(DEFAULT_OPPONENT_STATUS);
    setGameNotice(null);
    setBotMoveFailed(false);
    captureRefNextFrameRef.current = false;
    preCommitRefRef.current = null;
    referenceFrameImageDataRef.current = null;
    referenceFrameFenRef.current = null;
    uncertainSinceMsRef.current = null;
    lastEscalatedAtRef.current = 0;
    lastEscalatedFingerprintRef.current = null;
    lastEscalationPosKeyRef.current = '';
    aiEscalationFailedRef.current = false;
    lastAiSpokenMismatchFpRef.current = null;
    consecutiveUnchangedRef.current = 0;
    consecutiveResyncMismatchRef.current = 0;
    resyncVerifiedCurrentPosKeyRef.current = null;
    knownDoubtBaselineRef.current = null;
    squareSightingsRef.current = null;
    suspectedMoveRef.current = null;
    pendingVlmCommitRef.current = null;
    lastCleanFrameRef.current = null;
    pendingStartSetupCheckGameIdRef.current = null;
    setupMismatchFingerprintRef.current = null;
    setupRecheckChangedSinceMsRef.current = null;
    lastSetupCheckAtRef.current = 0;
    verifiedSetupFingerprintRef.current = null;
    verifiedSetupFrameRef.current = null;
    proactivePreGameCheckPendingRef.current = false;
    setPendingStartGameConfig(null);
    setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
    setAiVisionError(null);
    setAiVisionLastResult((prev) => (prev?.mode === 'calibrate' ? prev : null));
  }, [
    executeSyncActions,
    setBoardSetupCheck,
    setOpponentStatus,
    setPendingStartGameConfig,
    syncSnapshot,
  ]);

  // Manual sync & voice controls
  const repeatOpponentAnnouncement = useCallback(() => {
    void unlockAudio({ skipSpeechPrimer: true });
    const snap = stateMachineRef.current!.getSnapshot();
    if (!snap.pendingOpponent) return;
    const move = snap.pendingOpponent.move;
    audioManagerRef.current!.playCue(
      {
        type: 'REPEAT_OPPONENT_MOVE',
        text: move.spokenFull,
        priority: 'high',
        timestamp: Date.now(),
        uci: move.uci,
        san: move.san,
      },
      move
    );
  }, [unlockAudio]);

  const confirmOpponentPlacedManually = useCallback(() => {
    void unlockAudio();
    const sm = stateMachineRef.current!;
    const prevSnap = sm.getSnapshot();
    const oppMove = prevSnap.pendingOpponent?.move ?? null;
    const obs = lastObservationRef.current;
    const cleanNow = !obs?.isHandPresent ? captureCurrentFrameImageData() : null;
    const extraChangePresent = Boolean(
      oppMove &&
        obs &&
        !obs.isHandPresent &&
        doesObservationShowExtraChangeBeyondOpponent(obs, oppMove)
    );
    const actions = sm.confirmOpponentMoveManually(Date.now());
    if (extraChangePresent) {
      // The player already executed their own reply (e.g. 4...dxc4 + 5.e4) before tapping
      // "I Placed It". Keep the pre-reply BEFORE baseline intact so we do not poison classical
      // diff with the reply move, clear stale cooldowns, and trigger an immediate clean resync
      // if no cloud vision check is already in-flight.
      const filteredActions = actions.filter((a) => a.type !== 'REQUEST_REFERENCE_FRAME');
      sm.acknowledgeReferenceFrame();
      captureRefNextFrameRef.current = false;
      uncertainSinceMsRef.current = null;
      lastEscalatedAtRef.current = 0;
      lastEscalatedFingerprintRef.current = null;
      lastAiSpokenMismatchFpRef.current = null;
      consecutiveUnchangedRef.current = 0;
      consecutiveResyncMismatchRef.current = 0;
      resyncVerifiedCurrentPosKeyRef.current = null;
      executeSyncActions(filteredActions);
      syncSnapshot();
      if (
        sm.getSnapshot().phase === 'YOUR_TURN' &&
        aiVisionSettingsRef.current.autoEscalateOnUncertain &&
        !aiVisionBusyRef.current &&
        cleanNow &&
        runAiVisionTaskRef.current
      ) {
        void runAiVisionTaskRef.current('resync', 'periodic', {
          triggerReason: 'post_manual_confirm_reply_check',
          overrideFrame: cleanNow,
          fromAutoEscalation: true,
        });
      }
      return;
    }
    executeSyncActions(actions, cleanNow);
    syncSnapshot();
  }, [captureCurrentFrameImageData, executeSyncActions, syncSnapshot, unlockAudio]);

  const confirmBoardRestored = useCallback(() => {
    void unlockAudio();
    const cleanNow = !lastObservationRef.current?.isHandPresent
      ? captureCurrentFrameImageData()
      : null;
    executeSyncActions(stateMachineRef.current!.confirmBoardRestored(), cleanNow);
    syncSnapshot();
  }, [captureCurrentFrameImageData, executeSyncActions, syncSnapshot, unlockAudio]);

  const cancelPendingSend = useCallback(() => {
    void unlockAudio();
    pendingVlmCommitRef.current = null;
    const sm = stateMachineRef.current!;
    const nowImg = captureCurrentFrameImageData();
    if (nowImg) {
      lastEscalatedFingerprintRef.current = computeBoardFingerprint(
        nowImg,
        isBoardCalibratedRef.current ? cornersRef.current : null
      );
    }
    lastEscalatedAtRef.current = Date.now();
    uncertainSinceMsRef.current = null;
    const actions = sm.cancelPendingSend(Date.now());
    executeSyncActions(actions);
    syncSnapshot();
  }, [captureCurrentFrameImageData, executeSyncActions, syncSnapshot, unlockAudio]);

  const enterTimeScramble = useCallback(() => {
    void unlockAudio();
    const sm = stateMachineRef.current!;
    const actions = sm.enterTimeScramble(Date.now());
    executeSyncActions(actions);
    syncSnapshot();
  }, [executeSyncActions, syncSnapshot, unlockAudio]);

  const exitTimeScramble = useCallback(() => {
    const sm = stateMachineRef.current!;
    const actions = sm.exitTimeScramble();
    executeSyncActions(actions);
    syncSnapshot();
  }, [executeSyncActions, syncSnapshot]);

  const submitManualBoardMove = useCallback(
    (uci: string): { ok: boolean; error?: string } => {
      void unlockAudio();
      const sm = stateMachineRef.current!;
      const { result, actions } = sm.submitManualMove(uci, Date.now());
      if (actions.length > 0) {
        executeSyncActions(actions);
      }
      syncSnapshot();
      return { ok: result.ok, error: result.error };
    },
    [executeSyncActions, syncSnapshot, unlockAudio]
  );

  // Audio settings controls
  const updateAudioSettings = useCallback((patch: Partial<AudioFeedbackSettings>) => {
    const updated = audioManagerRef.current!.updateSettings(patch);
    audioSettingsRef.current = updated;
    setAudioSettings(updated);
    saveUserPreferences({ audio: updated });
  }, []);

  const setRepeatIntervalMs = useCallback((ms: number) => {
    const normalized = ms <= 0 ? 0 : Math.min(30_000, Math.max(5000, Math.round(ms)));
    setRepeatIntervalMsState(normalized);
    stateMachineRef.current!.updateConfig({ repeatOpponentMoveMs: normalized });
    saveUserPreferences({ repeatIntervalMs: normalized });
    if (normalized === 0) {
      setRepeatCountdownMs(0);
    }
  }, []);

  const testVoiceCue = useCallback(() => {
    const audio = audioManagerRef.current!;
    const curSettings = audio.getSettings();
    if (curSettings.muted || !curSettings.speechEnabled || curSettings.volume <= 0) {
      setTtsTestStatus(null);
      setTtsDiagnostics(audio.getSpeechDiagnostics());
      return;
    }

    void unlockAudio({ skipSpeechPrimer: true });
    const testStartedAtMs = Date.now();
    const startedBefore = audio.getLastSpeechStartedAtMs();
    setTtsTestStatus('testing');
    audio.playCue({
      type: 'ANNOUNCE_OPPONENT_MOVE',
      text: 'Knight g8 to f6',
      priority: 'high',
      timestamp: testStartedAtMs,
      uci: 'g8f6',
      san: 'Nf6',
    });
    setTtsDiagnostics(audio.getSpeechDiagnostics());

    if (ttsTestTimerRef.current !== null) {
      clearTimeout(ttsTestTimerRef.current);
    }
    ttsTestTimerRef.current = setTimeout(() => {
      ttsTestTimerRef.current = null;
      const diag = audio.getSpeechDiagnostics();
      setTtsDiagnostics(diag);
      const hasFreshError = Boolean(diag.lastError && diag.lastErrorAtMs >= testStartedAtMs);
      const outcome: 'started' | 'error' | 'silent_timeout' =
        diag.lastStartedAtMs > startedBefore
          ? 'started'
          : hasFreshError
            ? 'error'
            : 'silent_timeout';
      setTtsTestStatus(outcome);
      clientTelemetry.record(
        'tts_test',
        {
          outcome,
          supported: diag.supported,
          voiceCount: diag.voiceCount,
          voiceName: diag.selectedVoiceName,
          voiceLocal: diag.selectedVoiceLocal,
          avoidExplicitVoice: diag.avoidExplicitVoice,
          lastError: hasFreshError ? diag.lastError : null,
          speaking: diag.speaking,
          pending: diag.pending,
          paused: diag.paused,
        },
        { severity: outcome === 'started' ? 'info' : 'warn', immediate: true }
      );
    }, 1500);
  }, [unlockAudio]);

  const playBoardLockedChime = useCallback(() => {
    audioManagerRef.current?.playBoardLockedChime();
  }, []);

  const clearAudioLog = useCallback(() => {
    audioManagerRef.current!.clearLog();
  }, []);

  const toggleWakeLock = useCallback(async () => {
    const next = !wakeLockEnabled;
    setWakeLockEnabled(next);
    saveUserPreferences({ wakeLockEnabled: next });
    if (next) {
      await acquireWakeLock();
    } else {
      await releaseWakeLock();
    }
  }, [wakeLockEnabled, acquireWakeLock, releaseWakeLock]);

  const clearShadowComparisonLog = useCallback(() => {
    setShadowComparisonLog([]);
    try {
      window.localStorage?.removeItem(AI_SHADOW_LOG_STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
  }, []);

  const shadowComparisonSummary = useMemo(
    () => summarizeShadowComparisons(shadowComparisonLog),
    [shadowComparisonLog]
  );

  // Derived legal moves for current position
  const legalMoves = useMemo(() => {
    try {
      return enumerateLegalMoves(snapshot.currentFen);
    } catch {
      return [];
    }
  }, [snapshot.currentFen]);

  // Lichess only reports clocks once per move, so count down locally in between.
  // (Maia's local clock already ticks by itself.)
  const clockAnchorRef = useRef<ClockAnchor | null>(null);
  const isClockRunning =
    isGameActive && platformId === 'lichess' && getRunningClockColor(snapshot) !== null;
  const [, renderClockTick] = useReducer((n: number) => n + 1, 0);
  let liveClock = snapshot.clock;
  if (platformId === 'lichess') {
    const nowMs = Date.now();
    clockAnchorRef.current = advanceClockAnchor(clockAnchorRef.current, snapshot, nowMs);
    if (clockAnchorRef.current) liveClock = readClock(clockAnchorRef.current, nowMs);
  }

  // Auto-offer Time Scramble banner when player clock < 60s
  const playerRemainingMs =
    liveClock === null
      ? null
      : snapshot.playerColor === 'w'
        ? liveClock.wtimeMs
        : liveClock.btimeMs;

  const shouldOfferTimeScramble = Boolean(
    isGameActive &&
      snapshot.phase !== 'TIME_SCRAMBLE' &&
      playerRemainingMs !== null &&
      playerRemainingMs > 0 &&
      playerRemainingMs < 60_000 &&
      timeScrambleDismissedGameId !== snapshot.gameId
  );

  const dismissTimeScrambleOffer = useCallback(() => {
    setTimeScrambleDismissedGameId(snapshot.gameId ?? 'dismissed');
  }, [snapshot.gameId]);

  // 12. Game log context + end-of-game summary. Appended after effects 1–11 so their order
  // is unchanged. Keeps the telemetry / VLM log context on the current game id, and records
  // one `game_summary` (result + full UCI move list) per finished game.
  const gameLogRef = useRef<{
    gameId: string | null;
    startedAtMs: number | null;
    summarizedGameId: string | null;
  }>({ gameId: null, startedAtMs: null, summarizedGameId: null });
  useEffect(() => {
    const log = gameLogRef.current;
    if (snapshot.gameId !== log.gameId) {
      log.gameId = snapshot.gameId;
      log.startedAtMs = snapshot.gameId ? Date.now() : null;
    }
    setLogGameId(snapshot.gameId);
    // An optimistic GAME_OVER (our mating/drawing move) can be rolled back if the platform
    // rejects the move; re-arm so the real end of the game is still summarized.
    if (snapshot.phase !== 'GAME_OVER' && log.summarizedGameId === snapshot.gameId) {
      log.summarizedGameId = null;
    }
    if (
      snapshot.phase === 'GAME_OVER' &&
      snapshot.gameId &&
      log.summarizedGameId !== snapshot.gameId
    ) {
      log.summarizedGameId = snapshot.gameId;
      clientTelemetry.record(
        'game_summary',
        buildGameSummaryData(snapshot, {
          platformId,
          engineId,
          startedAtMs: log.startedAtMs,
        }),
        { severity: 'info', immediate: true }
      );
    }
  }, [snapshot, platformId, engineId]);

  // 13. Re-render while a Lichess clock is running so the countdown stays live.
  useEffect(() => {
    if (!isClockRunning) return;
    const timer = window.setInterval(renderClockTick, 200);
    return () => window.clearInterval(timer);
  }, [isClockRunning]);

  // 14. Say "one minute" / "ten seconds" once each: nobody watches a phone clock mid-game.
  const lastPlayerRemainingRef = useRef<{ gameId: string | null; ms: number } | null>(null);
  useEffect(() => {
    const prev = lastPlayerRemainingRef.current;
    lastPlayerRemainingRef.current =
      playerRemainingMs === null ? null : { gameId: snapshot.gameId, ms: playerRemainingMs };
    if (!prev || playerRemainingMs === null || prev.gameId !== snapshot.gameId || !isGameActive) {
      return;
    }
    const warning = LOW_TIME_WARNINGS.find(
      (w) => prev.ms > w.atMs && playerRemainingMs <= w.atMs && playerRemainingMs > 0
    );
    if (warning) {
      audioManagerRef.current?.playCue({
        type: 'GAME_EVENT',
        text: warning.text,
        priority: 'high',
        timestamp: Date.now(),
      });
    }
  }, [playerRemainingMs, snapshot.gameId, isGameActive]);

  // Late-bound cross-domain ports for the extracted orchestration functions (ADR-001 §4.1).
  // Refreshed every render; read only at call time, never placed in dependency arrays.
  Object.assign(ctx.ports, {
    executeSyncActions,
    syncSnapshot,
    speakSystemError,
    getActivePlatform,
    reprojectReferenceFrameIfValid,
    captureCurrentFrameImageData,
    isLiveBoardStillMatchingAnalyzedFrame,
  } satisfies ControllerCtx['ports']);

  return {
    snapshot,
    repeatCountdownMs,
    repeatIntervalMs,
    setRepeatIntervalMs,
    legalMoves,
    shouldOfferTimeScramble,
    dismissTimeScrambleOffer,

    platformId,
    setPlatformId,
    platformConnected,
    platformStatusText,
    platformError,
    clearPlatformError: () => setPlatformError(null),
    isSeeking,

    maiaSettings,
    updateMaiaSettings,
    maiaLoadProgress,
    maiaEval,
    maiaTopMoves,
    maiaUsingFallback,
    preloadMaiaModel,

    lichessAuthenticated,
    lichessAccount,
    lichessOngoingGames,
    lichessChallenges,
    lichessOutgoingChallenges,
    lichessRateLimitSec,
    lichessTokenInput,
    setLichessTokenInput,
    lichessSaveAndConnectToken,
    lichessStartOAuth,
    lichessLogout,
    lichessReconnectOngoing,
    lichessCancelSeek,
    lichessCancelChallenge,
    lichessAcceptChallenge,
    lichessDeclineChallenge,

    startGame,
    resignGame,
    abortGame,
    offerDraw,
    opponentStatus,
    respondToDraw,
    respondToTakeback,
    claimVictory,
    gameNotice,
    clearGameNotice: () => setGameNotice(null),
    botMoveFailed,
    retryBotMove,
    liveClock,
    confirmBoardRestored,
    resetGame,
    repeatOpponentAnnouncement,
    confirmOpponentPlacedManually,
    cancelPendingSend,
    enterTimeScramble,
    exitTimeScramble,
    submitManualBoardMove,

    audioUnlocked,
    audioSettings,
    audioLog,
    ttsDiagnostics,
    ttsTestStatus,
    unlockAudio,
    updateAudioSettings,
    testVoiceCue,
    playBoardLockedChime,
    clearAudioLog,

    wakeLockSupported,
    wakeLockActive,
    wakeLockEnabled,
    toggleWakeLock,

    engineId,
    selectVisionEngine,
    engineReady,
    engineLoading,
    engineError,
    neuralProgress,
    clearNeuralCache,
    retryNeuralDownload,

    cameraActive,
    cameraError,
    cameraFacingMode,
    cameraDevices,
    selectedDeviceId,
    cameraStream,
    cameraZoom,
    setCameraZoom,
    startCamera,
    stopCamera,
    switchCameraFacing,
    selectCameraDevice,
    refreshCameraDevices,

    corners,
    setCorners,
    isBoardCalibrated,
    confirmManualCalibration,
    boardOrientation,
    flipBoardOrientation,
    autoDetectingCorners,
    autoDetectCorners,
    captureReferenceFrameNow,
    lightingDiagnostics,
    runLightingDiagnostics,
    lastObservation,
    lastHeatmap,
    captureCurrentFrameImageData,

    aiVisionSettings,
    updateAiVisionSettings,
    aiVisionHealth,
    aiVisionHealthLoading,
    checkAiVisionHealth,
    aiVisionBusy,
    aiVisionError,
    clearAiVisionError: () => setAiVisionError(null),
    cameraShiftDetected,
    aiVisionLastResult,
    aiVisionCallCount,
    shadowComparisonLog,
    shadowComparisonSummary,
    clearShadowComparisonLog,
    aiCalibrateBoard,
    aiResyncBoard,
    boardSetupCheck,
    pendingStartGameConfig,
    cancelPendingStartGame,
    recheckBoardSetup,
    dismissBoardSetupCheck,
    visionInvocationLog,
    clearVisionInvocationLog,
  };
}
