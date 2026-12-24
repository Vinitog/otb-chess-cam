import { useCallback, useRef, useState } from 'react';
import type {
  BoardCorners,
  BoardObservation,
  BoardOrientation,
  BoardVisionEngine,
  GameSyncSnapshot,
  StartGameConfig,
} from '../../types/index.ts';
import { GameSyncStateMachine } from '../../core/gameSyncStateMachine.ts';
import {
  AudioFeedbackManager,
  type AudioEventLogEntry,
  type AudioFeedbackSettings,
  type SpeechDiagnostics,
  type SpeechErrorInfo,
} from '../../audio/index.ts';
import {
  clientTelemetry,
  VisionLatencyTracker,
} from '../../platform/clientTelemetry.ts';
import {
  DEFAULT_MAIA3_TEMPERATURE,
  Maia3PlatformAdapter,
  type Maia3LoadProgress,
  type Maia3ScoredMove,
  type Maia3ValueEval,
} from '../../platform/maia3.ts';
import {
  LichessPlatformAdapter,
  type LichessAccountInfo,
  type LichessChallengeInfo,
  type LichessOngoingGame,
} from '../../platform/lichess.ts';
import {
  HybridVisionEngine,
  type AiVisionSettings,
  type LightingDiagnostics,
  type NeuralDownloadProgress,
  type ShadowComparisonLogEntry,
  type VisionEngineId,
  type VlmLocalSignals,
  type VlmMode,
  type VlmProxyHealth,
} from '../../cv/index.ts';
import {
  DEFAULT_BOARD_CORNERS,
  DEFAULT_CAMERA_ZOOM,
  type CameraDeviceOption,
  type CameraZoomState,
  type ExtractedHeatmap,
} from '../cameraUtils.ts';

import {
  DEFAULT_BOARD_SETUP_CHECK,
  DEFAULT_NEURAL_PROGRESS,
  type AiVisionLastResult,
  type BoardSetupCheckState,
  DEFAULT_OPPONENT_STATUS,
  type GameNotice,
  type Maia3UiSettings,
  type OpponentStatus,
  type PlatformId,
  type VisionInvocationLogEntry,
  type WakeLockSentinelLike,
} from './types.ts';
import type { KnownDoubtBaseline } from './knownDoubts.ts';
import type { FullFrames } from './cloudPhotos.ts';
import type { CleanAnchor, SquareSightings, SuspectedMove } from './replyGuard.ts';
import {
  AI_INVOCATION_LOG_STORAGE_KEY,
  MAX_INVOCATION_LOG_ENTRIES,
  loadSavedAiVisionSettings,
  loadSavedInvocationLog,
  loadSavedShadowLog,
  loadUserPreferences,
} from './persistence.ts';


/**
 * Every ref, state slot and mirror-writing setter of the OTB game controller, declared in
 * one place (moved verbatim from useOtbGameController.ts – see docs/ADR-001).
 *
 * - `refs`: stable MutableRefObjects (current values for async code)
 * - `values`: render-time React state values (NEVER read these from async/extracted code –
 *   they are stale closures; read the mirrored ref instead)
 * - `setters`: stable React state setters + the stable mirror-writing wrappers
 */
export function useControllerStore() {
  // Saved player preferences seed the singletons and state below (read once per mount)
  const [savedPreferences] = useState(loadUserPreferences);

  // Core singleton instances (stable across renders)
  const stateMachineRef = useRef<GameSyncStateMachine | null>(null);
  if (!stateMachineRef.current) {
    stateMachineRef.current = new GameSyncStateMachine({
      repeatOpponentMoveMs: savedPreferences.repeatIntervalMs,
    });
  }

  const audioManagerRef = useRef<AudioFeedbackManager | null>(null);
  const audioDisposedRef = useRef<boolean>(false);
  const audioSettingsRef = useRef<AudioFeedbackSettings>(savedPreferences.audio);
  const visionLatencyTrackerRef = useRef<VisionLatencyTracker | null>(null);
  if (!visionLatencyTrackerRef.current) {
    visionLatencyTrackerRef.current = new VisionLatencyTracker();
  }
  const ttsTestTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const onSpeechErrorRef = useRef<(info: SpeechErrorInfo) => void>(() => {});
  const createAudioManager = useCallback(
    () =>
      new AudioFeedbackManager({
        settings: audioSettingsRef.current,
        onSpeechError: (info) => onSpeechErrorRef.current(info),
      }),
    []
  );
  if (!audioManagerRef.current) {
    audioManagerRef.current = createAudioManager();
  }

  const maiaAdapterRef = useRef<Maia3PlatformAdapter | null>(null);
  if (!maiaAdapterRef.current) {
    maiaAdapterRef.current = new Maia3PlatformAdapter({
      maiaElo: savedPreferences.maia.maiaElo,
      playerElo: savedPreferences.maia.playerElo,
      modelTier: '23m',
      temperature: DEFAULT_MAIA3_TEMPERATURE,
      allowHeuristicFallback: false,
    });
  }

  const lichessAdapterRef = useRef<LichessPlatformAdapter | null>(null);
  if (!lichessAdapterRef.current) {
    lichessAdapterRef.current = new LichessPlatformAdapter({
      autoAttachOngoingGames: false,
    });
  }

  // Vision engine ref (defaults to 'hybrid-neural': Classical Diff ready instantly + MobileNetV4 v5 auto-cached in background)
  // Pass corners: null until board is calibrated so Black-at-bottom boards are not flipped 180° pre-calibration.
  const visionEngineRef = useRef<BoardVisionEngine | null>(null);
  const visionEngineDisposedRef = useRef<boolean>(false);
  const engineSwitchReqIdRef = useRef<number>(0);
  if (!visionEngineRef.current) {
    const hybrid = new HybridVisionEngine({
      corners: null,
      orientation: 'white',
    });
    visionEngineRef.current = hybrid;
  }

  // Hidden offscreen video + canvas elements for camera frame capture
  const captureVideoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const cameraReqIdRef = useRef<number>(0);
  /** Unsubscribes the `ended` watcher of the currently installed camera stream. */
  const streamEndedUnsubRef = useRef<(() => void) | null>(null);
  /** Set when the OS killed the camera while the page was hidden; auto-restart on return. */
  const resumeCameraOnVisibleRef = useRef<boolean>(false);
  /** Latest startCamera (it is declared after the visibility effect that needs it). */
  const startCameraRef = useRef<(() => Promise<void>) | null>(null);
  const inFlightFrameRef = useRef<boolean>(false);
  const frameReqSeqRef = useRef<number>(0);
  const captureRefNextFrameRef = useRef<boolean>(false);
  const wakeLockSentinelRef = useRef<WakeLockSentinelLike | null>(null);
  const wakeLockGenRef = useRef<number>(0);
  const cornerEpochRef = useRef<number>(0);
  const lastRejectedMoveRef = useRef<{ gameId: string | null; uci: string; atMs: number } | null>(
    null
  );
  const preCommitRefRef = useRef<{ fen: string; imageData: ImageData } | null>(null);

  // React state slices
  const [snapshot, setSnapshot] = useState<GameSyncSnapshot>(() =>
    stateMachineRef.current!.getSnapshot()
  );
  const [repeatIntervalMs, setRepeatIntervalMsState] = useState<number>(
    savedPreferences.repeatIntervalMs
  );
  const [repeatCountdownMs, setRepeatCountdownMs] = useState<number>(0);
  const [timeScrambleDismissedGameId, setTimeScrambleDismissedGameId] = useState<string | null>(
    null
  );

  // Platform state
  const [platformId, setPlatformIdState] = useState<PlatformId>(savedPreferences.platformId);
  const platformIdRef = useRef<PlatformId>(savedPreferences.platformId);
  const [platformConnected, setPlatformConnected] = useState<boolean>(false);
  const [platformStatusText, setPlatformStatusText] = useState<string>(
    savedPreferences.platformId === 'maia3' ? 'Maia-3 23M' : 'Sign in to Lichess to play online'
  );
  const [platformError, setPlatformError] = useState<string | null>(null);
  const [isSeeking, setIsSeeking] = useState<boolean>(false);
  const [opponentStatus, setOpponentStatusState] =
    useState<OpponentStatus>(DEFAULT_OPPONENT_STATUS);
  const opponentStatusRef = useRef<OpponentStatus>(DEFAULT_OPPONENT_STATUS);
  const setOpponentStatus = useCallback((next: OpponentStatus) => {
    opponentStatusRef.current = next;
    setOpponentStatusState(next);
  }, []);
  const [gameNotice, setGameNotice] = useState<GameNotice | null>(null);
  const [botMoveFailed, setBotMoveFailed] = useState<boolean>(false);

  // Maia-3 state (locked to 23M ONNX model, calibrated human sampling temperature=1.0)
  const [maiaSettings, setMaiaSettings] = useState<Maia3UiSettings>(savedPreferences.maia);
  const [maiaLoadProgress, setMaiaLoadProgress] = useState<Maia3LoadProgress>(() =>
    maiaAdapterRef.current!.getLoadProgress()
  );
  const [maiaEval, setMaiaEval] = useState<Maia3ValueEval | null>(null);
  const [maiaTopMoves, setMaiaTopMoves] = useState<Maia3ScoredMove[]>([]);
  const [maiaUsingFallback, setMaiaUsingFallback] = useState<boolean>(false);

  // Lichess state
  const [lichessAuthenticated, setLichessAuthenticated] = useState<boolean>(() =>
    lichessAdapterRef.current!.isAuthenticated()
  );
  const [lichessAccount, setLichessAccount] = useState<LichessAccountInfo | null>(null);
  const [lichessOngoingGames, setLichessOngoingGames] = useState<LichessOngoingGame[]>([]);
  const [lichessChallenges, setLichessChallenges] = useState<LichessChallengeInfo[]>([]);
  const [lichessOutgoingChallenges, setLichessOutgoingChallenges] = useState<LichessChallengeInfo[]>([]);
  const [lichessRateLimitSec, setLichessRateLimitSec] = useState<number>(0);
  const [lichessTokenInput, setLichessTokenInput] = useState<string>('');

  // Audio state
  const [audioUnlocked, setAudioUnlocked] = useState<boolean>(false);
  const [audioSettings, setAudioSettings] = useState<AudioFeedbackSettings>(savedPreferences.audio);
  const [audioLog, setAudioLog] = useState<AudioEventLogEntry[]>([]);
  const [ttsDiagnostics, setTtsDiagnostics] = useState<SpeechDiagnostics | null>(() =>
    audioManagerRef.current?.getSpeechDiagnostics() ?? null
  );
  const [ttsTestStatus, setTtsTestStatus] = useState<
    null | 'testing' | 'started' | 'error' | 'silent_timeout'
  >(null);

  onSpeechErrorRef.current = (info: SpeechErrorInfo) => {
    setTtsDiagnostics(audioManagerRef.current?.getSpeechDiagnostics() ?? null);
    clientTelemetry.record(
      'tts_error',
      {
        error: info.error,
        cueType: info.cueType,
        voiceName: info.voiceName,
        voiceLocal: info.voiceLocal,
        voiceCount: info.voiceCount,
        retriedWithDefault: info.retriedWithDefault,
        speaking: info.speaking,
        pending: info.pending,
        paused: info.paused,
      },
      {
        severity: 'error',
        dedupeKey: `tts:${info.error}:${info.voiceName ?? 'default'}`,
        dedupeWindowMs: 15_000,
      }
    );
  };

  // WakeLock state
  const wakeLockSupported =
    typeof navigator !== 'undefined' && 'wakeLock' in navigator && Boolean(navigator.wakeLock);
  const [wakeLockEnabled, setWakeLockEnabled] = useState<boolean>(
    savedPreferences.wakeLockEnabled
  );
  const [wakeLockActive, setWakeLockActive] = useState<boolean>(false);

  // Vision engine state (defaults to fused Hybrid: Classical Diff + MobileNetV4 v5 LiteRT WASM)
  const [engineId, setEngineId] = useState<VisionEngineId>('hybrid-neural');
  const engineIdRef = useRef<VisionEngineId>('hybrid-neural');
  const [engineReady, setEngineReady] = useState<boolean>(true);
  const [engineLoading, setEngineLoading] = useState<boolean>(false);
  const [engineError, setEngineError] = useState<string | null>(null);
  const [neuralProgress, setNeuralProgress] =
    useState<NeuralDownloadProgress>(DEFAULT_NEURAL_PROGRESS);

  // Camera & calibration state
  const [cameraActive, setCameraActive] = useState<boolean>(false);
  const [cameraStream, setCameraStream] = useState<MediaStream | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraFacingMode, setCameraFacingMode] = useState<'environment' | 'user'>('environment');
  const [cameraDevices, setCameraDevices] = useState<CameraDeviceOption[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string | null>(null);
  const [cameraZoom, setCameraZoomState] = useState<CameraZoomState>(() => ({
    ...DEFAULT_CAMERA_ZOOM,
  }));

  const [corners, setCornersState] = useState<BoardCorners>(DEFAULT_BOARD_CORNERS);
  const cornersRef = useRef<BoardCorners>(DEFAULT_BOARD_CORNERS);
  const [isBoardCalibrated, setIsBoardCalibratedState] = useState<boolean>(false);
  const isBoardCalibratedRef = useRef<boolean>(false);
  const resetPreGameSetupStateRef = useRef<(() => void) | null>(null);
  const setIsBoardCalibrated = useCallback((next: boolean) => {
    const wasCalibrated = isBoardCalibratedRef.current;
    isBoardCalibratedRef.current = next;
    setIsBoardCalibratedState(next);
    verifiedSetupFingerprintRef.current = null;
    verifiedSetupFrameRef.current = null;
    if (!next) {
      knownDoubtBaselineRef.current = null;
      squareSightingsRef.current = null;
      suspectedMoveRef.current = null;
      proactivePreGameCheckPendingRef.current = false;
      setupMismatchFingerprintRef.current = null;
      setupRecheckChangedSinceMsRef.current = null;
      resetPreGameSetupStateRef.current?.();
    } else if (!wasCalibrated) {
      const snap = stateMachineRef.current?.getSnapshot();
      if (!snap || snap.phase === 'IDLE') {
        proactivePreGameCheckPendingRef.current = true;
      }
    }
  }, []);
  const [boardOrientation, setBoardOrientation] = useState<BoardOrientation>('white');
  const orientationRef = useRef<BoardOrientation>('white');
  const [autoDetectingCorners, setAutoDetectingCorners] = useState<boolean>(false);
  const [lightingDiagnostics, setLightingDiagnostics] = useState<LightingDiagnostics | null>(null);
  const [lastObservation, setLastObservation] = useState<BoardObservation | null>(null);
  const [lastHeatmap, setLastHeatmap] = useState<ExtractedHeatmap | null>(null);

  // AI Vision Proxy state
  const [aiVisionSettings, setAiVisionSettings] = useState<AiVisionSettings>(() =>
    loadSavedAiVisionSettings()
  );
  const aiVisionSettingsRef = useRef<AiVisionSettings>(aiVisionSettings);
  const [aiVisionHealth, setAiVisionHealth] = useState<VlmProxyHealth>({
    checked: false,
    available: false,
    configured: false,
  });
  const [aiVisionHealthLoading, setAiVisionHealthLoading] = useState<boolean>(false);
  const [aiVisionBusy, setAiVisionBusy] = useState<
    null | 'calibrate' | 'resync' | 'periodic' | 'escalate'
  >(null);
  const aiVisionBusyRef = useRef<boolean>(false);
  const [aiVisionError, setAiVisionError] = useState<string | null>(null);
  const [aiVisionLastResult, setAiVisionLastResult] = useState<AiVisionLastResult | null>(null);
  const [aiVisionCallCount, setAiVisionCallCount] = useState<number>(0);
  const [shadowComparisonLog, setShadowComparisonLog] = useState<ShadowComparisonLogEntry[]>(() =>
    loadSavedShadowLog()
  );
  const lastAiRunAtRef = useRef<number>(0);
  const lastAiFingerprintRef = useRef<Float32Array | null>(null);
  const hasCalibratedWithAiRef = useRef<boolean>(false);
  const lastObservationRef = useRef<BoardObservation | null>(null);
  const lastCleanFrameRef = useRef<{ imageData: ImageData; timestamp: number } | null>(null);
  const referenceFrameImageDataRef = useRef<ImageData | null>(null);
  /** Full-size twins of the small vision frames, used only for cloud photos. */
  const fullFramesRef = useRef<FullFrames>({ slots: [], cloudFrames: [] });
  const referenceFrameFenRef = useRef<string | null>(null);
  const uncertainSinceMsRef = useRef<number | null>(null);
  const lastEscalatedAtRef = useRef<number>(0);
  const lastEscalatedFingerprintRef = useRef<Float32Array | null>(null);
  const lastEscalationPosKeyRef = useRef<string>('');
  const aiEscalationFailedRef = useRef<boolean>(false);
  const lastAiSpokenMismatchFpRef = useRef<Float32Array | null>(null);
  const consecutiveUnchangedRef = useRef<number>(0);
  const consecutiveResyncMismatchRef = useRef<number>(0);
  /** Re-checks already spent on a confident cloud move the phone rejected, per position. */
  const rejectedCloudMoveRetryRef = useRef<{ posKey: string; count: number } | null>(null);
  const resyncVerifiedCurrentPosKeyRef = useRef<string | null>(null);
  const knownDoubtBaselineRef = useRef<KnownDoubtBaseline | null>(null);
  const squareSightingsRef = useRef<SquareSightings | null>(null);
  const suspectedMoveRef = useRef<SuspectedMove | null>(null);
  const lastHandSeenAtMsRef = useRef<number>(0);
  const haloHoldStartedAtMsRef = useRef<number | null>(null);
  const prevHaloGrayRef = useRef<Int16Array | null>(null);
  const sawHandSinceRefCaptureRef = useRef<boolean>(false);
  const [cameraShiftDetected, setCameraShiftDetected] = useState<boolean>(false);
  const cameraShiftSinceMsRef = useRef<number | null>(null);
  const lastAutoRecalibrateAtRef = useRef<number>(0);
  const pendingVlmCommitRef = useRef<{
    uci: string;
    fenAfter: string;
    frameImg: ImageData;
    fp: Float32Array;
  } | null>(null);
  const runAiVisionTaskRef = useRef<
    ((
      mode: VlmMode,
      trigger: 'manual' | 'periodic',
      opts?: {
        triggerReason?: string;
        overrideFrame?: ImageData | null;
        fromAutoEscalation?: boolean;
        localSignals?: VlmLocalSignals;
        obs?: BoardObservation | null;
        cleanAnchor?: CleanAnchor | null;
      }
    ) => Promise<void>) | null
  >(null);
  const runAiDisambiguateRef = useRef<
    ((
      img: ImageData,
      obs: BoardObservation,
      opts?: { trigger?: 'manual' | 'periodic'; triggerReason?: string; localSignals?: VlmLocalSignals }
    ) => Promise<void>) | null
  >(null);
  const [boardSetupCheck, setBoardSetupCheckState] = useState<BoardSetupCheckState>(
    DEFAULT_BOARD_SETUP_CHECK
  );
  const boardSetupCheckRef = useRef<BoardSetupCheckState>(DEFAULT_BOARD_SETUP_CHECK);
  const setBoardSetupCheck = useCallback((next: BoardSetupCheckState) => {
    boardSetupCheckRef.current = next;
    setBoardSetupCheckState(next);
  }, []);
  resetPreGameSetupStateRef.current = () => {
    if (boardSetupCheckRef.current.gameId === null) {
      setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
    }
  };
  const pendingStartSetupCheckGameIdRef = useRef<string | null>(null);
  const setupMismatchFingerprintRef = useRef<Float32Array | null>(null);
  const setupRecheckChangedSinceMsRef = useRef<number | null>(null);
  const lastSetupCheckAtRef = useRef<number>(0);
  const verifiedSetupFingerprintRef = useRef<Float32Array | null>(null);
  const verifiedSetupFrameRef = useRef<ImageData | null>(null);
  const proactivePreGameCheckPendingRef = useRef<boolean>(false);
  const [pendingStartGameConfig, setPendingStartGameConfigState] =
    useState<StartGameConfig | null>(null);
  const pendingStartGameConfigRef = useRef<StartGameConfig | null>(null);
  const setPendingStartGameConfig = useCallback((next: StartGameConfig | null) => {
    pendingStartGameConfigRef.current = next;
    setPendingStartGameConfigState(next);
  }, []);
  const launchPlatformGameRef = useRef<((config: StartGameConfig) => Promise<void>) | null>(null);
  const runStartSetupCheckRef = useRef<
    ((
      img: ImageData,
      isRecheck: boolean,
      opts?: { reason?: string; obs?: BoardObservation | null }
    ) => Promise<void>) | null
  >(null);

  const [visionInvocationLog, setVisionInvocationLog] = useState<VisionInvocationLogEntry[]>(() =>
    loadSavedInvocationLog()
  );
  const recordVisionInvocation = useCallback((entry: VisionInvocationLogEntry) => {
    if (typeof console !== 'undefined' && typeof console.info === 'function') {
      console.info(
        `[OTB Vision] source=${entry.source} mode=${entry.mode} reason=${entry.triggerReason} outcome=${entry.outcome} latencyMs=${entry.latencyMs}${entry.model ? ` model=${entry.model}` : ''}${entry.details ? ` details=${entry.details}` : ''}`
      );
    }
    if (entry.source === 'cloud_vlm') {
      visionLatencyTrackerRef.current?.recordHydrogenCall();
      const sig = entry.localSignals;
      const sigFields: Record<string, string | number | boolean | null> = {};
      if (sig) {
        if (sig.motionScore !== undefined) sigFields.motionScore = sig.motionScore;
        if (sig.maxDiff !== undefined) sigFields.maxDiff = sig.maxDiff;
        if (sig.changedCount !== undefined) sigFields.changedCount = sig.changedCount;
        if (sig.neuralDisagreeCount !== undefined) sigFields.neuralDisagreeCount = sig.neuralDisagreeCount;
        if (sig.maxNeuralDisagree !== undefined) sigFields.maxNeuralDisagree = sig.maxNeuralDisagree;
        if (sig.rimMaxFrac !== undefined) sigFields.rimMaxFrac = sig.rimMaxFrac;
        if (sig.rimQuarterFrac !== undefined) sigFields.rimQuarterFrac = sig.rimQuarterFrac;
        if (sig.dLuma !== undefined) sigFields.dLuma = sig.dLuma;
        if (sig.uncertainMs !== undefined) sigFields.uncertainMs = sig.uncertainMs;
        if (sig.msSinceLastHand !== undefined) sigFields.msSinceLastHand = sig.msSinceLastHand;
        if (sig.haloDeferMs !== undefined) sigFields.haloDeferMs = sig.haloDeferMs;
        if (sig.wouldShadowVeto !== undefined) sigFields.wouldShadowVeto = sig.wouldShadowVeto;
        if (sig.sawHandSinceRef !== undefined) sigFields.sawHandSinceRef = sig.sawHandSinceRef;
        if (sig.triggerRule !== undefined) sigFields.triggerRule = sig.triggerRule;
        if (sig.triggerMove !== undefined) sigFields.triggerMove = sig.triggerMove;
        if (sig.topNeuralSaw !== undefined) sigFields.topNeuralSaw = sig.topNeuralSaw;
        if (sig.knownDoubtCount !== undefined) sigFields.knownDoubtCount = sig.knownDoubtCount;
      }
      clientTelemetry.record(
        'hydrogen_call',
        {
          mode: entry.mode,
          triggerReason: entry.triggerReason,
          outcome: entry.outcome,
          latencyMs: entry.latencyMs,
          model: entry.model ?? null,
          details: entry.details ?? null,
          engineId: engineIdRef.current,
          phase: entry.phase ?? stateMachineRef.current?.getSnapshot().phase ?? 'IDLE',
          requestPhase: entry.requestPhase ?? null,
          disposition: entry.disposition ?? null,
          ...sigFields,
        },
        { severity: entry.outcome === 'error' ? 'warn' : 'info' }
      );
    }
    setVisionInvocationLog((prev) => {
      const next = [...prev, entry].slice(-MAX_INVOCATION_LOG_ENTRIES);
      try {
        window.localStorage?.setItem(AI_INVOCATION_LOG_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage quota errors
      }
      return next;
    });
  }, []);
  const clearVisionInvocationLog = useCallback(() => {
    setVisionInvocationLog([]);
    try {
      window.localStorage?.removeItem(AI_INVOCATION_LOG_STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
  }, []);

  return {
    refs: {
      stateMachineRef,
      audioManagerRef,
      audioDisposedRef,
      audioSettingsRef,
      visionLatencyTrackerRef,
      ttsTestTimerRef,
      onSpeechErrorRef,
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
      lastRejectedMoveRef,
      preCommitRefRef,
      platformIdRef,
      opponentStatusRef,
      engineIdRef,
      cornersRef,
      isBoardCalibratedRef,
      resetPreGameSetupStateRef,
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
      rejectedCloudMoveRetryRef,
      resyncVerifiedCurrentPosKeyRef,
      knownDoubtBaselineRef,
      squareSightingsRef,
      suspectedMoveRef,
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
      verifiedSetupFingerprintRef,
      verifiedSetupFrameRef,
      proactivePreGameCheckPendingRef,
      pendingStartGameConfigRef,
      launchPlatformGameRef,
      runStartSetupCheckRef,
    },
    values: {
      snapshot,
      repeatIntervalMs,
      repeatCountdownMs,
      timeScrambleDismissedGameId,
      platformId,
      platformConnected,
      platformStatusText,
      platformError,
      isSeeking,
      opponentStatus,
      gameNotice,
      botMoveFailed,
      maiaSettings,
      maiaLoadProgress,
      maiaEval,
      maiaTopMoves,
      maiaUsingFallback,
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
    },
    setters: {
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
      setLastHeatmap,
      setAiVisionSettings,
      setAiVisionHealth,
      setAiVisionHealthLoading,
      setAiVisionBusy,
      setAiVisionError,
      setCameraShiftDetected,
      setAiVisionLastResult,
      setAiVisionCallCount,
      setShadowComparisonLog,
      setVisionInvocationLog,
      createAudioManager,
      setIsBoardCalibrated,
      setBoardSetupCheck,
      setPendingStartGameConfig,
      recordVisionInvocation,
      clearVisionInvocationLog,
    },
  };
}

export type ControllerStore = ReturnType<typeof useControllerStore>;
export type ControllerRefs = ControllerStore['refs'];
export type ControllerSetters = ControllerStore['setters'];
