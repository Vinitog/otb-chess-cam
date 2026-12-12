import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Chess } from 'chess.js';
import type {
  AudioCue,
  BoardCorners,
  BoardObservation,
  BoardOrientation,
  BoardVisionEngine,
  GameSyncOutputAction,
  GameSyncSnapshot,
  MoveDetail,
  PlatformEvent,
  PlayerColor,
  StartGameConfig,
} from '../types/index.ts';
import { GameSyncStateMachine } from '../core/gameSyncStateMachine.ts';
import {
  enumerateLegalMoves,
  resolveUciMove,
  STARTING_FEN,
} from '../core/legalMoveTracker.ts';
import {
  AudioFeedbackManager,
  DEFAULT_AUDIO_SETTINGS,
  type AudioEventLogEntry,
  type AudioFeedbackSettings,
  type SpeechDiagnostics,
  type SpeechErrorInfo,
} from '../audio/index.ts';
import {
  clientTelemetry,
  installGlobalErrorTelemetry,
  VisionLatencyTracker,
} from '../platform/clientTelemetry.ts';
import {
  DEFAULT_MAIA3_TEMPERATURE,
  Maia3PlatformAdapter,
  type Maia3LoadProgress,
  type Maia3ScoredMove,
  type Maia3ValueEval,
} from '../platform/maia3.ts';
import {
  LichessPlatformAdapter,
  type LichessAccountInfo,
  type LichessChallengeInfo,
  type LichessOngoingGame,
} from '../platform/lichess.ts';
import {
  ALLOWED_VLM_MODEL_IDS,
  ClassicalDiffEngine,
  DEFAULT_AI_VISION_SETTINGS,
  HybridVisionEngine,
  NeuralWasmEngine,
  RemotePythonEngine,
  SimulatedCameraEngine,
  analyzeBoardLighting,
  buildShadowLogEntry,
  checkVisionProxyHealth,
  chooseVlmEscalationMode,
  clearNeuralModelCache,
  compareVlmPlacementWithGame,
  computeBoardFingerprint,
  computeFingerprintDiff,
  computeFrameFingerprint,
  computeMeanCornerShift,
  computeObservationSquareChangeScores,
  encodeBoardComparisonForVlm,
  encodeFrameForVlm,
  estimateBoardCorners,
  evaluateStartBoardSetup,
  extractDisambiguationChangedSquares,
  hasMeaningfulBoardChange,
  hasObservationBoardChange,
  inferOrientationFromCorners,
  inferUprightPanelOrientation,
  isConvexQuad,
  refineBoardCornersLocally,
  requestVisionProxy,
  resolveOpponentVlmDisambiguation,
  rotateCorners180,
  shouldAutoEscalateToVlm,
  shouldSpeakDisambiguateMismatch,
  shouldTriggerPeriodicVlmSync,
  summarizeShadowComparisons,
  verifyBoardSetupLocally,
  verifyVlmMoveAgainstLocalDiff,
  type AiVisionSettings,
  type LightingDiagnostics,
  type NeuralDownloadProgress,
  type RemoteHealthResponse,
  type RemoteServerEngineId,
  type ShadowComparisonLogEntry,
  type ShadowComparisonSummary,
  type VisionEngineId,
  type VlmDiscrepancy,
  type VlmMode,
  type VlmModelId,
  type VlmProxyHealth,
  type VlmShadowComparison,
  type VlmSyncMatchKind,
} from '../cv/index.ts';
import {
  DEFAULT_BOARD_CORNERS,
  DEFAULT_CAMERA_ZOOM,
  applyTrackZoom,
  enumerateVideoDevices,
  extractSquareHeatmap,
  readTrackZoomCapabilities,
  requestCameraStream,
  resolveGameStartOrientationAndCorners,
  stopMediaStreamTracks,
  syncEngineOrientationAndCorners,
  transitionCanonicalCorners,
  type CameraDeviceOption,
  type CameraZoomState,
  type ExtractedHeatmap,
} from './cameraUtils.ts';

export type PlatformId = 'maia3' | 'lichess';

const DEFAULT_CONTROLLER_REMOTE_WS_URL = 'ws://localhost:8765/ws/cv';

export interface Maia3UiSettings {
  maiaElo: number;
  playerElo: number;
  temperature: number;
}

export interface RemoteServerUiSettings {
  wsUrl: string;
  serverEngine: RemoteServerEngineId;
  includeDebugOverlay: boolean;
}

export interface AiVisionLastResult {
  mode: VlmMode;
  trigger: 'manual' | 'periodic';
  timestamp: number;
  latencyMs: number;
  model: string;
  boardVisible: boolean;
  handPresent: boolean;
  orientation: BoardOrientation;
  confidence: number;
  cornersUpdated: boolean;
  refinedLocally: boolean;
  meanRefinementShift: number;
  issues: string[];
  fenPlacement: string | null;
  syncKind: VlmSyncMatchKind | null;
  discrepancies: VlmDiscrepancy[];
  matchedLegalMove: MoveDetail | null;
  hint: string | null;
  fallbackUsed: boolean;
  fallbackFromModel: string | null;
  shadowComparison: VlmShadowComparison | null;
  fen?: string;
  gameId?: string | null;
}

export interface BoardSetupCheckState {
  status: 'idle' | 'checking' | 'ok' | 'mismatch';
  gameId: string | null;
  hint: string | null;
  discrepancies: VlmDiscrepancy[];
  checkedAtMs: number;
  source?: 'local_neural' | 'cached_precheck' | 'cloud_vlm' | null;
}

export interface VisionInvocationLogEntry {
  timestamp: number;
  source: 'local_neural' | 'cached_precheck' | 'cloud_vlm';
  mode: VlmMode | 'setup_check';
  triggerReason: string;
  latencyMs: number;
  outcome: 'ok' | 'mismatch' | 'skipped' | 'error';
  model?: string;
  details?: string;
}

const DEFAULT_BOARD_SETUP_CHECK: BoardSetupCheckState = {
  status: 'idle',
  gameId: null,
  hint: null,
  discrepancies: [],
  checkedAtMs: 0,
  source: null,
};

const AI_VISION_SETTINGS_STORAGE_KEY = 'otb_ai_vision_settings_v2';
const AI_SHADOW_LOG_STORAGE_KEY = 'otb_ai_shadow_log_v1';
const AI_INVOCATION_LOG_STORAGE_KEY = 'otb_vision_invocation_log_v1';
const MAX_SHADOW_LOG_ENTRIES = 50;
const MAX_INVOCATION_LOG_ENTRIES = 60;

function loadSavedAiVisionSettings(): AiVisionSettings {
  if (typeof window === 'undefined') {
    return { ...DEFAULT_AI_VISION_SETTINGS };
  }
  try {
    const raw = window.localStorage?.getItem(AI_VISION_SETTINGS_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_AI_VISION_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<AiVisionSettings>;
    const model: VlmModelId =
      typeof parsed.model === 'string' && ALLOWED_VLM_MODEL_IDS.has(parsed.model)
        ? (parsed.model as VlmModelId)
        : DEFAULT_AI_VISION_SETTINGS.model;
    const shadowModel: VlmModelId =
      typeof parsed.shadowModel === 'string' && ALLOWED_VLM_MODEL_IDS.has(parsed.shadowModel)
        ? (parsed.shadowModel as VlmModelId)
        : DEFAULT_AI_VISION_SETTINGS.shadowModel;
    return {
      model,
      autoEscalateOnUncertain:
        typeof parsed.autoEscalateOnUncertain === 'boolean'
          ? parsed.autoEscalateOnUncertain
          : DEFAULT_AI_VISION_SETTINGS.autoEscalateOnUncertain,
      shadowCompareEnabled:
        typeof parsed.shadowCompareEnabled === 'boolean'
          ? parsed.shadowCompareEnabled
          : DEFAULT_AI_VISION_SETTINGS.shadowCompareEnabled,
      shadowModel,
      periodicIntervalSec:
        parsed.periodicIntervalSec === 0 ||
        parsed.periodicIntervalSec === 30 ||
        parsed.periodicIntervalSec === 60 ||
        parsed.periodicIntervalSec === 120
          ? parsed.periodicIntervalSec
          : DEFAULT_AI_VISION_SETTINGS.periodicIntervalSec,
      onlyWhenChangedOrUncertain:
        typeof parsed.onlyWhenChangedOrUncertain === 'boolean'
          ? parsed.onlyWhenChangedOrUncertain
          : DEFAULT_AI_VISION_SETTINGS.onlyWhenChangedOrUncertain,
      autoRefineCorners:
        typeof parsed.autoRefineCorners === 'boolean'
          ? parsed.autoRefineCorners
          : DEFAULT_AI_VISION_SETTINGS.autoRefineCorners,
    };
  } catch {
    return { ...DEFAULT_AI_VISION_SETTINGS };
  }
}

function loadSavedShadowLog(): ShadowComparisonLogEntry[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage?.getItem(AI_SHADOW_LOG_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as ShadowComparisonLogEntry[]).slice(-MAX_SHADOW_LOG_ENTRIES) : [];
  } catch {
    return [];
  }
}

function loadSavedInvocationLog(): VisionInvocationLogEntry[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage?.getItem(AI_INVOCATION_LOG_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? (parsed as VisionInvocationLogEntry[]).slice(-MAX_INVOCATION_LOG_ENTRIES)
      : [];
  } catch {
    return [];
  }
}

interface WakeLockSentinelLike {
  released?: boolean;
  release(): Promise<void>;
  addEventListener?(type: 'release', listener: () => void): void;
}

const DEFAULT_NEURAL_PROGRESS: NeuralDownloadProgress = {
  stage: 'idle',
  loadedBytes: 0,
  totalBytes: 21_784_640,
  percent: 0,
  message: 'Not loaded yet',
  cached: false,
  threaded: false,
};

export interface OtbGameController {
  // Core sync state
  snapshot: GameSyncSnapshot;
  repeatCountdownMs: number;
  repeatIntervalMs: number;
  setRepeatIntervalMs: (ms: number) => void;
  legalMoves: MoveDetail[];
  shouldOfferTimeScramble: boolean;
  dismissTimeScrambleOffer: () => void;

  // Platform state & controls
  platformId: PlatformId;
  setPlatformId: (id: PlatformId) => void;
  platformConnected: boolean;
  platformStatusText: string;
  platformError: string | null;
  clearPlatformError: () => void;
  isSeeking: boolean;

  // Maia-3 specific
  maiaSettings: Maia3UiSettings;
  updateMaiaSettings: (patch: Partial<Maia3UiSettings>) => void;
  maiaLoadProgress: Maia3LoadProgress;
  maiaEval: Maia3ValueEval | null;
  maiaTopMoves: Maia3ScoredMove[];
  maiaUsingFallback: boolean;
  preloadMaiaModel: () => Promise<void>;

  // Lichess specific
  lichessAuthenticated: boolean;
  lichessAccount: LichessAccountInfo | null;
  lichessOngoingGames: LichessOngoingGame[];
  lichessChallenges: LichessChallengeInfo[];
  lichessRateLimitSec: number;
  lichessTokenInput: string;
  setLichessTokenInput: (val: string) => void;
  lichessSaveAndConnectToken: (token: string) => Promise<void>;
  lichessStartOAuth: (clientId: string) => Promise<void>;
  lichessLogout: () => Promise<void>;
  lichessReconnectOngoing: (gameId?: string) => Promise<void>;
  lichessCancelSeek: () => void;
  lichessAcceptChallenge: (challengeId: string) => Promise<void>;
  lichessDeclineChallenge: (challengeId: string) => Promise<void>;

  // Game actions
  startGame: (config: StartGameConfig) => Promise<void>;
  resignGame: () => Promise<void>;
  abortGame: () => Promise<void>;
  offerDraw: () => Promise<void>;
  resetGame: () => void;
  repeatOpponentAnnouncement: () => void;
  confirmOpponentPlacedManually: () => void;
  cancelPendingSend: () => void;
  enterTimeScramble: () => void;
  exitTimeScramble: () => void;
  submitManualBoardMove: (uci: string) => { ok: boolean; error?: string };

  // Audio state & controls
  audioUnlocked: boolean;
  audioSettings: AudioFeedbackSettings;
  audioLog: AudioEventLogEntry[];
  ttsDiagnostics: SpeechDiagnostics | null;
  ttsTestStatus: null | 'testing' | 'started' | 'error' | 'silent_timeout';
  unlockAudio: () => Promise<void>;
  updateAudioSettings: (patch: Partial<AudioFeedbackSettings>) => void;
  testVoiceCue: () => void;
  playBoardLockedChime: () => void;
  clearAudioLog: () => void;

  // WakeLock
  wakeLockSupported: boolean;
  wakeLockActive: boolean;
  wakeLockEnabled: boolean;
  toggleWakeLock: () => Promise<void>;

  // Vision Engine state & controls
  engineId: VisionEngineId;
  selectVisionEngine: (id: VisionEngineId) => Promise<void>;
  engineReady: boolean;
  engineLoading: boolean;
  engineError: string | null;
  neuralProgress: NeuralDownloadProgress;
  clearNeuralCache: () => Promise<void>;
  retryNeuralDownload: () => Promise<void>;
  remoteSettings: RemoteServerUiSettings;
  updateRemoteSettings: (patch: Partial<RemoteServerUiSettings>) => void;
  remoteHealth: RemoteHealthResponse | null;
  remoteHealthLoading: boolean;
  checkRemoteServerHealth: () => Promise<void>;

  // Camera & Calibration
  cameraActive: boolean;
  cameraError: string | null;
  cameraFacingMode: 'environment' | 'user';
  cameraDevices: CameraDeviceOption[];
  selectedDeviceId: string | null;
  cameraStream: MediaStream | null;
  cameraZoom: CameraZoomState;
  setCameraZoom: (zoom: number) => Promise<void>;
  startCamera: (opts?: { deviceId?: string | null; facingMode?: 'environment' | 'user' }) => Promise<void>;
  stopCamera: () => void;
  switchCameraFacing: () => Promise<void>;
  selectCameraDevice: (deviceId: string) => Promise<void>;
  refreshCameraDevices: () => Promise<void>;

  corners: BoardCorners;
  setCorners: (corners: BoardCorners) => void;
  isBoardCalibrated: boolean;
  confirmManualCalibration: () => void;
  boardOrientation: BoardOrientation;
  flipBoardOrientation: () => void;
  autoDetectingCorners: boolean;
  autoDetectCorners: () => Promise<void>;
  captureReferenceFrameNow: () => void;
  lightingDiagnostics: LightingDiagnostics | null;
  runLightingDiagnostics: () => void;
  lastObservation: BoardObservation | null;
  lastHeatmap: ExtractedHeatmap | null;
  captureCurrentFrameImageData: () => ImageData | null;

  // AI Vision Proxy (Firebase Cloud Function -> OpenRouter VLM)
  aiVisionSettings: AiVisionSettings;
  updateAiVisionSettings: (patch: Partial<AiVisionSettings>) => void;
  aiVisionHealth: VlmProxyHealth;
  aiVisionHealthLoading: boolean;
  checkAiVisionHealth: () => Promise<void>;
  aiVisionBusy: null | 'calibrate' | 'resync' | 'periodic' | 'escalate';
  aiVisionError: string | null;
  clearAiVisionError: () => void;
  aiVisionLastResult: AiVisionLastResult | null;
  aiVisionCallCount: number;
  shadowComparisonLog: ShadowComparisonLogEntry[];
  shadowComparisonSummary: ShadowComparisonSummary;
  clearShadowComparisonLog: () => void;
  aiCalibrateBoard: () => Promise<void>;
  aiResyncBoard: (opts?: { alsoRecalibrate?: boolean }) => Promise<void>;
  boardSetupCheck: BoardSetupCheckState;
  pendingStartGameConfig: StartGameConfig | null;
  cancelPendingStartGame: () => void;
  recheckBoardSetup: () => Promise<void>;
  dismissBoardSetupCheck: () => void;
  visionInvocationLog: VisionInvocationLogEntry[];
  clearVisionInvocationLog: () => void;

  // Simulated Camera Dry-Run Dock controls
  simPhysicalFen: string;
  simHandPresent: boolean;
  simInjectPlayerMove: (uci: string) => { ok: boolean; error?: string };
  simPlaceOpponentCorrectly: () => void;
  simPlaceOpponentWrongSquare: () => void;
  simHalfCompleteCastling: () => void;
  simToggleHand: (present: boolean) => void;
  simUndoToReference: () => void;
  simSyncPhysicalToLogical: () => void;
}

export function useOtbGameController(): OtbGameController {
  // Core singleton instances (stable across renders)
  const stateMachineRef = useRef<GameSyncStateMachine | null>(null);
  if (!stateMachineRef.current) {
    stateMachineRef.current = new GameSyncStateMachine({ repeatOpponentMoveMs: 10_000 });
  }

  const audioManagerRef = useRef<AudioFeedbackManager | null>(null);
  const audioDisposedRef = useRef<boolean>(false);
  const audioSettingsRef = useRef<AudioFeedbackSettings>({ ...DEFAULT_AUDIO_SETTINGS });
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
      maiaElo: 1500,
      playerElo: 1500,
      modelTier: '23m',
      temperature: DEFAULT_MAIA3_TEMPERATURE,
      allowHeuristicFallback: false,
    });
  }

  const lichessAdapterRef = useRef<LichessPlatformAdapter | null>(null);
  if (!lichessAdapterRef.current) {
    lichessAdapterRef.current = new LichessPlatformAdapter();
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
  const [repeatIntervalMs, setRepeatIntervalMsState] = useState<number>(10_000);
  const [repeatCountdownMs, setRepeatCountdownMs] = useState<number>(0);
  const [timeScrambleDismissedGameId, setTimeScrambleDismissedGameId] = useState<string | null>(
    null
  );

  // Platform state
  const [platformId, setPlatformIdState] = useState<PlatformId>('maia3');
  const platformIdRef = useRef<PlatformId>('maia3');
  const [platformConnected, setPlatformConnected] = useState<boolean>(false);
  const [platformStatusText, setPlatformStatusText] = useState<string>('Maia-3 23M');
  const [platformError, setPlatformError] = useState<string | null>(null);
  const [isSeeking, setIsSeeking] = useState<boolean>(false);

  // Maia-3 state (locked to 23M ONNX model, calibrated human sampling temperature=1.0)
  const [maiaSettings, setMaiaSettings] = useState<Maia3UiSettings>({
    maiaElo: 1500,
    playerElo: 1500,
    temperature: DEFAULT_MAIA3_TEMPERATURE,
  });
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
  const [lichessRateLimitSec, setLichessRateLimitSec] = useState<number>(0);
  const [lichessTokenInput, setLichessTokenInput] = useState<string>('');

  // Audio state
  const [audioUnlocked, setAudioUnlocked] = useState<boolean>(false);
  const [audioSettings, setAudioSettings] = useState<AudioFeedbackSettings>(() => ({
    ...DEFAULT_AUDIO_SETTINGS,
  }));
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
  const [wakeLockEnabled, setWakeLockEnabled] = useState<boolean>(true);
  const [wakeLockActive, setWakeLockActive] = useState<boolean>(false);

  // Vision engine state (defaults to fused Hybrid: Classical Diff + MobileNetV4 v5 LiteRT WASM)
  const [engineId, setEngineId] = useState<VisionEngineId>('hybrid-neural');
  const engineIdRef = useRef<VisionEngineId>('hybrid-neural');
  const [engineReady, setEngineReady] = useState<boolean>(true);
  const [engineLoading, setEngineLoading] = useState<boolean>(false);
  const [engineError, setEngineError] = useState<string | null>(null);
  const [neuralProgress, setNeuralProgress] =
    useState<NeuralDownloadProgress>(DEFAULT_NEURAL_PROGRESS);
  const [remoteSettings, setRemoteSettings] = useState<RemoteServerUiSettings>({
    wsUrl: DEFAULT_CONTROLLER_REMOTE_WS_URL,
    serverEngine: 'classical_opencv',
    includeDebugOverlay: true,
  });
  const remoteSettingsRef = useRef<RemoteServerUiSettings>(remoteSettings);
  const [remoteHealth, setRemoteHealth] = useState<RemoteHealthResponse | null>(null);
  const [remoteHealthLoading, setRemoteHealthLoading] = useState<boolean>(false);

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
  const referenceFrameFenRef = useRef<string | null>(null);
  const uncertainSinceMsRef = useRef<number | null>(null);
  const lastEscalatedAtRef = useRef<number>(0);
  const lastEscalatedFingerprintRef = useRef<Float32Array | null>(null);
  const lastEscalationPosKeyRef = useRef<string>('');
  const aiEscalationFailedRef = useRef<boolean>(false);
  const lastAiSpokenMismatchFpRef = useRef<Float32Array | null>(null);
  const consecutiveUnchangedRef = useRef<number>(0);
  const consecutiveResyncMismatchRef = useRef<number>(0);
  const resyncVerifiedCurrentPosKeyRef = useRef<string | null>(null);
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
      }
    ) => Promise<void>) | null
  >(null);
  const runAiDisambiguateRef = useRef<
    ((img: ImageData, obs: BoardObservation) => Promise<void>) | null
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
          phase: stateMachineRef.current?.getSnapshot().phase ?? 'IDLE',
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

  // Simulator state
  const [simPhysicalFen, setSimPhysicalFen] = useState<string>(STARTING_FEN);
  const [simHandPresent, setSimHandPresent] = useState<boolean>(false);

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
    if (!eng || eng instanceof SimulatedCameraEngine) return;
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
   * Execute every GameSyncOutputAction emitted by GameSyncStateMachine.
   */
  const executeSyncActions = useCallback(
    (actions: GameSyncOutputAction[], verifiedFrame?: ImageData | null) => {
      if (actions.length === 0) return;
      const sm = stateMachineRef.current!;
      const audio = audioManagerRef.current!;
      const snap = sm.getSnapshot();

      for (const action of actions) {
        switch (action.type) {
          case 'AUDIO_CUE': {
            const obs = lastObservationRef.current;
            const obsHasBoardChange = hasObservationBoardChange(obs, snap.currentFen);
            const aiEscalationActive =
              aiVisionSettingsRef.current.autoEscalateOnUncertain &&
              !(visionEngineRef.current instanceof SimulatedCameraEngine);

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
            setAiVisionError(null);
            setAiVisionLastResult((prev) => (prev?.mode === 'calibrate' ? prev : null));

            const adapter = getActivePlatform();
            const submitGameId = snap.gameId;
            const submittedUci = action.uci.trim().toLowerCase();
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
            if (engine instanceof SimulatedCameraEngine) {
              engine.setReferenceFen(action.fen);
              sm.acknowledgeReferenceFrame();
              captureRefNextFrameRef.current = false;
            } else if (verifiedFrame) {
              // Anchor the verified hand-free frame IMMEDIATELY so fast back-to-back moves
              // are never swallowed into a delayed future reference capture (and Hydrogen's
              // BEFORE panel stays fresh for both Hybrid and pure Neural engines).
              engine?.setReferenceFrame?.(verifiedFrame, action.fen);
              referenceFrameImageDataRef.current = verifiedFrame;
              referenceFrameFenRef.current = action.fen;
              sm.acknowledgeReferenceFrame();
              captureRefNextFrameRef.current = false;
            } else {
              captureRefNextFrameRef.current = true;
              if (engine instanceof RemotePythonEngine && engine.isReady()) {
                engine.resetReference();
              }
            }
            break;
          }

          case 'PHASE_CHANGED': {
            break;
          }
        }
      }
    },
    [getActivePlatform, syncSnapshot]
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
      if (curId === 'simulated') {
        visionEngineRef.current = new SimulatedCameraEngine({
          initialFen: stateMachineRef.current!.getSnapshot().currentFen,
          outputMode: 'hybrid',
        });
      } else if (curId === 'classical-diff') {
        visionEngineRef.current = new ClassicalDiffEngine({
          corners: cornersRef.current,
          orientation: orientationRef.current,
        });
      } else if (curId === 'neural-wasm') {
        visionEngineRef.current = new NeuralWasmEngine({
          orientation: orientationRef.current,
          corners: calibratedCorners,
        });
      } else if (curId === 'remote-python') {
        const cfg = remoteSettingsRef.current;
        visionEngineRef.current = new RemotePythonEngine({
          wsUrl: cfg.wsUrl,
          serverEngine: cfg.serverEngine,
          orientation: 'white',
          corners: cornersRef.current,
          includeDebugOverlay: cfg.includeDebugOverlay,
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
        void eng.init().then(() => {
          if (!cancelled && visionEngineRef.current === eng) {
            setEngineReady(true);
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

    const handlePlatformEvent = (source: PlatformId, event: PlatformEvent) => {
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
    };

    const unsubMaia = maia.onEvent((e) => handlePlatformEvent('maia3', e));
    const unsubMaiaProg = maia.onLoadProgress((p) => {
      setMaiaLoadProgress(p);
      setMaiaUsingFallback(maia.isUsingFallback());
    });
    const unsubLichess = lichess.onEvent((e) => handlePlatformEvent('lichess', e));
    const unsubLichessRich = lichess.onLichessEvent((ev) => {
      setLichessOngoingGames(lichess.getOngoingGames());
      setLichessChallenges(lichess.getIncomingChallenges());
      if (ev.type === 'rateLimited') {
        setLichessRateLimitSec(Math.ceil(ev.retryAfterMs / 1000));
      } else if (ev.type === 'status' && platformIdRef.current === 'lichess') {
        setPlatformStatusText(ev.message);
      }
    });

    return () => {
      unsubMaia();
      unsubMaiaProg();
      unsubLichess();
      unsubLichessRich();
    };
  }, [executeSyncActions, setBoardSetupCheck, speakSystemError, syncSnapshot]);

  // Handle Lichess OAuth 2.0 PKCE callback URL (?code=...&state=...) on startup
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const params = new URLSearchParams(window.location.search);
    if (!params.has('code') && !params.has('error')) return;

    const callbackUrl = window.location.href;
    const cleanUrl = `${window.location.origin}${window.location.pathname}${window.location.hash}`;
    try {
      window.history.replaceState(window.history.state ?? {}, document.title, cleanUrl);
    } catch {
      // Ignore history errors in sandboxed iframes
    }

    const lichess = lichessAdapterRef.current!;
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
      if (document.visibilityState === 'visible' && wakeLockEnabled && (isGameActive || cameraActive)) {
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
    const timer = window.setInterval(() => {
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
    }, 150);

    return () => window.clearInterval(timer);
  }, [executeSyncActions, syncSnapshot]);

  // Capture current video frame into an ImageData object (capped at 720p)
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
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, w, h);
    return ctx.getImageData(0, 0, w, h);
  }, []);

  // Vision processing loop: ~12 FPS (~85ms) for camera engines, ~150ms for Simulated dry-run
  useEffect(() => {
    let cancelled = false;
    const intervalMs = engineId === 'simulated' ? 150 : 85;

    const timer = window.setInterval(() => {
      if (cancelled || inFlightFrameRef.current) return;
      const engine = visionEngineRef.current;
      if (!engine) return;
      if (engine.isReady && !engine.isReady()) return;

      const sm = stateMachineRef.current!;
      const snap = sm.getSnapshot();
      const shouldCaptureRef = captureRefNextFrameRef.current || snap.needsReferenceRefresh;

      const frameCtx = {
        timestamp: Date.now(),
        fen: snap.currentFen,
        expectedFen: snap.pendingOpponent?.move.fenAfter ?? null,
        playerColor: snap.playerColor,
        corners: isBoardCalibratedRef.current ? cornersRef.current : null,
        captureReference: shouldCaptureRef,
      };

      if (engine instanceof SimulatedCameraEngine) {
        const obs = engine.generateObservation(frameCtx);
        if (shouldCaptureRef) {
          captureRefNextFrameRef.current = false;
          sm.acknowledgeReferenceFrame();
        }
        setLastObservation(obs);
        setLastHeatmap(extractSquareHeatmap(obs));
        const actions = sm.onObservation(obs);
        if (actions.length > 0) {
          executeSyncActions(actions);
        }
        setSnapshot(sm.getSnapshot());
        return;
      }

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
        .then((obs) => {
          if (cancelled || visionEngineRef.current !== reqEngine || !streamRef.current) {
            return;
          }

          const frameLatencyMs =
            (typeof performance !== 'undefined' ? performance.now() : Date.now()) - frameStartMs;
          visionLatencyTrackerRef.current?.recordFrame(frameLatencyMs, {
            engineId: engineIdRef.current,
            isHandPresent: obs.isHandPresent,
          });

          const currentSnap = sm.getSnapshot();
          const isStillCleanFrame = !obs.isHandPresent && obs.motionScore <= 0.12;
          if (
            shouldCaptureRef &&
            isStillCleanFrame &&
            currentSnap.gameId === reqGameId &&
            currentSnap.currentFen === frameCtx.fen
          ) {
            captureRefNextFrameRef.current = false;
            referenceFrameImageDataRef.current = imageData;
            referenceFrameFenRef.current = frameCtx.fen;
            sm.acknowledgeReferenceFrame();
          }
          if (isStillCleanFrame) {
            lastCleanFrameRef.current = { imageData, timestamp: obs.timestamp };
          }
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
              const cancelActs = sm.cancelPendingSend(obs.timestamp);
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
            let verifiedFrameForActions: ImageData | null = isStillCleanFrame ? imageData : null;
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
          if (nextSnap.phase === 'GAME_OVER') {
            const summary = visionLatencyTrackerRef.current?.snapshotAndReset();
            if (summary) {
              clientTelemetry.record('vision_metrics', { ...summary }, { severity: 'info' });
            }
          }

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
            setAiVisionError(null);
            setAiVisionLastResult((prev) => (prev?.mode === 'calibrate' ? prev : null));
          }

          // Event-driven auto-escalation to Hydrogen when local CV is stuck/uncertain
          const nowMs = Date.now();
          const hasDiffChange = hasMeaningfulBoardChange(obs.diffScores);
          if (hasDiffChange) {
            resyncVerifiedCurrentPosKeyRef.current = null;
          }
          const hasBoardChange = hasObservationBoardChange(obs, nextSnap.currentFen);
          const escalationMode = chooseVlmEscalationMode(obs, nextSnap.currentFen);
          const alreadyVerifiedCurrentByResync =
            escalationMode === 'resync' &&
            resyncVerifiedCurrentPosKeyRef.current === posKey &&
            nextSnap.phase !== 'MISMATCH_RECOVERY';
          const localUncertain =
            !obs.isHandPresent &&
            !alreadyVerifiedCurrentByResync &&
            (nextSnap.phase === 'MISMATCH_RECOVERY' ||
              (nextSnap.phase === 'YOUR_TURN' && hasBoardChange && !nextSnap.candidateMove) ||
              (nextSnap.phase === 'AWAITING_OPPONENT_EXECUTION' &&
                hasBoardChange &&
                !nextSnap.candidateMove));

          if (localUncertain) {
            if (uncertainSinceMsRef.current === null) {
              uncertainSinceMsRef.current = nowMs;
            }
            const uncertainDurationMs = nowMs - uncertainSinceMsRef.current;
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
            });
            if (gate.shouldRun) {
              if (escalationMode === 'resync' && runAiVisionTaskRef.current) {
                lastEscalatedAtRef.current = nowMs;
                lastEscalatedFingerprintRef.current = fp;
                void runAiVisionTaskRef.current('resync', 'periodic', {
                  triggerReason: 'escalate_resync_diff_flat',
                  overrideFrame: imageData,
                  fromAutoEscalation: true,
                });
              } else if (runAiDisambiguateRef.current) {
                void runAiDisambiguateRef.current(imageData, obs);
              }
            }
          } else {
            uncertainSinceMsRef.current = null;
            if (
              isStillCleanFrame &&
              !hasBoardChange &&
              (nextSnap.phase === 'YOUR_TURN' || nextSnap.phase === 'AWAITING_OPPONENT_EXECUTION')
            ) {
              lastAiSpokenMismatchFpRef.current = null;
            }
          }
        })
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
  }, [engineId, cameraActive, captureCurrentFrameImageData, executeSyncActions, setBoardSetupCheck]);

  // Camera controls (strictly stops previous tracks before requesting new camera!)
  const refreshCameraDevices = useCallback(async () => {
    const devs = await enumerateVideoDevices();
    setCameraDevices(devs);
  }, []);

  const stopCamera = useCallback(() => {
    cameraReqIdRef.current += 1;
    stopMediaStreamTracks(streamRef.current);
    streamRef.current = null;
    referenceFrameImageDataRef.current = null;
    referenceFrameFenRef.current = null;
    if (captureVideoRef.current) {
      captureVideoRef.current.srcObject = null;
    }
    lastObservationRef.current = null;
    setLastObservation(null);
    setCameraStream(null);
    setCameraActive(false);
    setCameraZoomState({ ...DEFAULT_CAMERA_ZOOM });
  }, []);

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
      unlockAudio,
    ]
  );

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
        if (nextId === 'simulated') {
          const sim = new SimulatedCameraEngine({
            initialFen: stateMachineRef.current!.getSnapshot().currentFen,
            outputMode: 'hybrid',
          });
          candidateEngine = sim;
          await sim.init();
          if (reqId !== engineSwitchReqIdRef.current) {
            void Promise.resolve(sim.dispose()).catch(() => {});
            return;
          }
          setSimPhysicalFen(sim.getPhysicalFen());
          setSimHandPresent(false);
        } else if (nextId === 'hybrid-neural') {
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
        } else {
          const cfg = remoteSettingsRef.current;
          // Canonical corners already encode [a8, h8, h1, a1], so keep server orientation='white'
          // to prevent classical_opencv.py from applying a second 180° rotation.
          const remote = new RemotePythonEngine({
            wsUrl: cfg.wsUrl,
            serverEngine: cfg.serverEngine,
            orientation: 'white',
            corners: cornersRef.current,
            includeDebugOverlay: cfg.includeDebugOverlay,
          });
          candidateEngine = remote;
          visionEngineRef.current = remote;
          await remote.init();
          if (reqId !== engineSwitchReqIdRef.current) {
            void Promise.resolve(remote.dispose()).catch(() => {});
            return;
          }
        }

        visionEngineRef.current = candidateEngine;
        visionEngineDisposedRef.current = false;
        captureRefNextFrameRef.current = true;
        setEngineReady(true);
      } catch (err) {
        if (reqId !== engineSwitchReqIdRef.current) {
          if (candidateEngine) {
            void Promise.resolve(candidateEngine.dispose()).catch(() => {});
          }
          return;
        }
        const msg = err instanceof Error ? err.message : String(err);
        setEngineError(msg);
        setEngineReady(false);
        speakSystemError(`Vision engine error: ${msg}`, 'high');
      } finally {
        if (reqId === engineSwitchReqIdRef.current) {
          setEngineLoading(false);
        }
      }
    },
    [speakSystemError]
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

  const updateRemoteSettings = useCallback((patch: Partial<RemoteServerUiSettings>) => {
    setRemoteSettings((prev) => {
      const next = { ...prev, ...patch };
      remoteSettingsRef.current = next;
      const eng = visionEngineRef.current;
      if (eng instanceof RemotePythonEngine) {
        eng.setServerEngine(next.serverEngine);
        eng.setIncludeDebugOverlay(next.includeDebugOverlay);
      }
      return next;
    });
  }, []);

  const checkRemoteServerHealth = useCallback(async () => {
    setRemoteHealthLoading(true);
    setEngineError(null);
    try {
      const probe = new RemotePythonEngine({ wsUrl: remoteSettingsRef.current.wsUrl });
      const res = await probe.checkHealth();
      setRemoteHealth(res);
    } catch (err) {
      setRemoteHealth(null);
      const msg = err instanceof Error ? err.message : String(err);
      setEngineError(`Companion server unreachable: ${msg}`);
    } finally {
      setRemoteHealthLoading(false);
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
      if (eng instanceof RemotePythonEngine) {
        const res = await eng.requestAutoCornersFromFrame(img, true);
        if (res.detectedCorners) {
          setCorners(res.detectedCorners);
          setIsBoardCalibrated(true);
          return;
        }
      } else if (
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

    if (eng instanceof SimulatedCameraEngine) {
      eng.setReferenceFen(fen);
      sm.acknowledgeReferenceFrame();
      return;
    }

    const img = captureCurrentFrameImageData();
    if (img) {
      eng?.setReferenceFrame?.(img, fen);
      referenceFrameImageDataRef.current = img;
      referenceFrameFenRef.current = fen;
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
      const next: AiVisionSettings = { ...prev, ...patch };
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
    async (
      mode: VlmMode,
      trigger: 'manual' | 'periodic',
      opts?: {
        triggerReason?: string;
        overrideFrame?: ImageData | null;
        fromAutoEscalation?: boolean;
      }
    ) => {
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

      const settings = aiVisionSettingsRef.current;
      const sm = stateMachineRef.current!;
      const snap = sm.getSnapshot();
      const startCameraReqId = cameraReqIdRef.current;
      const startCornerEpoch = cornerEpochRef.current;
      const fingerprint = computeFrameFingerprint(
        img,
        16,
        isBoardCalibratedRef.current ? cornersRef.current : null
      );
      let boardFp = computeBoardFingerprint(
        img,
        isBoardCalibratedRef.current ? cornersRef.current : null
      );
      let skipEscalationCooldownUpdate = false;

      const isCameraOrEngineStale = () =>
        !streamRef.current ||
        cameraReqIdRef.current !== startCameraReqId ||
        engineIdRef.current === 'simulated' ||
        visionEngineRef.current instanceof SimulatedCameraEngine;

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

      try {
        const activeShadowModel =
          settings.shadowCompareEnabled && settings.shadowModel !== settings.model
            ? settings.shadowModel
            : undefined;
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
          const calResp = await requestVisionProxy({
            mode: 'calibrate',
            imageBase64: rawImageBase64,
            model: settings.model,
            shadowModel: activeShadowModel,
            expectedOrientation: orientationRef.current,
            hintCorners: hasCalibratedWithAiRef.current ? cornersRef.current : undefined,
            triggerReason: `${trigger}_${mode}`,
          });
          setAiVisionCallCount((c) => c + 1);
          totalLatencyMs += calResp.latencyMs;
          recordShadow(calResp);
          recordVisionInvocation({
            timestamp: Date.now(),
            source: 'cloud_vlm',
            mode: 'calibrate',
            triggerReason: `${trigger}_${mode}`,
            latencyMs: calResp.latencyMs,
            outcome: calResp.boardVisible && calResp.corners ? 'ok' : 'skipped',
            model: calResp.model,
            details: `conf=${calResp.confidence.toFixed(2)}`,
          });
          resp = calResp;

          if (isCameraOrEngineStale()) {
            skipEscalationCooldownUpdate = true;
            return;
          }

          const manualCornersEditedInFlight = cornerEpochRef.current !== startCornerEpoch;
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
              hasCalibratedWithAiRef.current = true;
              setIsBoardCalibrated(true);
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

          // Step 2 (calibrate_and_sync): audit pieces on upright cropped cyan-gridded board with square labels
          if (mode === 'calibrate_and_sync' && calResp.boardVisible && !calResp.handPresent) {
            const hasValidCorners = isConvexQuad(activeCorners, 0.01);
            const syncImageBase64 = hasValidCorners
              ? encodeBoardComparisonForVlm(null, img, activeCorners, {
                  maxPanelDim: 768,
                  quality: 0.87,
                  showSquareLabels: true,
                }).dataUrl
              : rawImageBase64;
            const syncExpectedOrientation = hasValidCorners
              ? inferUprightPanelOrientation(
                  activeCorners,
                  img.width,
                  img.height,
                  orientationRef.current
                )
              : orientationRef.current;
            const syncResp = await requestVisionProxy({
              mode: 'resync',
              imageBase64: syncImageBase64,
              hasGridOverlay: hasValidCorners,
              model: settings.model,
              shadowModel: activeShadowModel,
              expectedFen: expectedFenForLog,
              expectedOrientation: syncExpectedOrientation,
              triggerReason: `${trigger}_calibrate_and_sync_step2`,
            });
            setAiVisionCallCount((c) => c + 1);
            totalLatencyMs += syncResp.latencyMs;
            recordShadow(syncResp);
            recordVisionInvocation({
              timestamp: Date.now(),
              source: 'cloud_vlm',
              mode: 'resync',
              triggerReason: `${trigger}_calibrate_and_sync_step2`,
              latencyMs: syncResp.latencyMs,
              outcome: syncResp.boardVisible && syncResp.fenPlacement ? 'ok' : 'skipped',
              model: syncResp.model,
              details: `conf=${syncResp.confidence.toFixed(2)}`,
            });
            resp = syncResp;
            if (isCameraOrEngineStale()) {
              return;
            }
          }
        } else {
          // Pure resync: send upright cropped cyan-gridded board with per-square labels when calibrated
          const hasValidCorners = isConvexQuad(activeCorners, 0.01);
          const syncImageBase64 = hasValidCorners
            ? encodeBoardComparisonForVlm(null, img, activeCorners, {
                maxPanelDim: 768,
                quality: 0.87,
                showSquareLabels: true,
              }).dataUrl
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
          resp = await requestVisionProxy({
            mode: 'resync',
            imageBase64: syncImageBase64,
            hasGridOverlay: hasValidCorners,
            model: settings.model,
            shadowModel: activeShadowModel,
            expectedFen: expectedFenForLog,
            expectedOrientation: syncExpectedOrientation,
            triggerReason: resyncReason,
          });
          setAiVisionCallCount((c) => c + 1);
          totalLatencyMs += resp.latencyMs;
          recordShadow(resp);
          recordVisionInvocation({
            timestamp: Date.now(),
            source: 'cloud_vlm',
            mode: 'resync',
            triggerReason: resyncReason,
            latencyMs: resp.latencyMs,
            outcome: resp.boardVisible && resp.fenPlacement ? 'ok' : 'skipped',
            model: resp.model,
            details: `conf=${resp.confidence.toFixed(2)}`,
          });
          if (isCameraOrEngineStale()) {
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
        let hint: string | null = resp.suggestedHint;
        let startedPendingSend = false;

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

          const cmp = compareVlmPlacementWithGame(
            resp.fenPlacement,
            snap.currentFen,
            snap.pendingOpponent?.move ?? null
          );
          syncKind = cmp.kind;
          discrepancies = cmp.discrepancies;
          matchedLegalMove = cmp.matchedLegalMove;
          // Deterministic chess comparison ALWAYS takes priority over any free-form model text
          hint = cmp.hint || resp.suggestedHint;

          if (stateUnchanged) {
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

            if (
              cmp.kind === 'matched_opponent_move' &&
              resp.confidence >= 0.75 &&
              latestSnap.pendingOpponent
            ) {
              clearStartSetupIfBlocking();
              const actions = sm.confirmOpponentMoveManually(Date.now());
              executeSyncActions(actions, img);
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
                sm.acknowledgeReferenceFrame();
                captureRefNextFrameRef.current = false;
              }
              consecutiveUnchangedRef.current = 0;
              consecutiveResyncMismatchRef.current = 0;
              uncertainSinceMsRef.current = null;
              lastAiSpokenMismatchFpRef.current = null;
              resyncVerifiedCurrentPosKeyRef.current = `${latestSnap.gameId ?? ''}|${latestSnap.currentFen}|${latestSnap.pendingOpponent?.move.uci ?? ''}`;
              lastEscalatedAtRef.current = Date.now();
              lastEscalatedFingerprintRef.current = boardFp;
            } else if (cmp.kind === 'mismatch') {
              consecutiveResyncMismatchRef.current += 1;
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
          } else {
            // Game state changed while resync was in-flight: never stamp old boardFp onto new state!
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
          if (!resp.boardVisible) {
            const issueMsg = resp.issues[0] ?? 'Chessboard not clearly visible in camera frame.';
            setAiVisionError(issueMsg);
          } else if (resp.handPresent) {
            setAiVisionError('Hand detected over the board — remove hand and try again.');
          } else if (mode !== 'calibrate' && hint && !startedPendingSend) {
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
          fen: snap.currentFen,
          gameId: snap.gameId,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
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
        if (opts?.fromAutoEscalation && !skipEscalationCooldownUpdate) {
          lastEscalatedAtRef.current = finishedAt;
          lastEscalatedFingerprintRef.current = boardFp;
        }
        aiVisionBusyRef.current = false;
        setAiVisionBusy(null);
      }
    },
    [
      captureCurrentFrameImageData,
      executeSyncActions,
      isLiveBoardStillMatchingAnalyzedFrame,
      reprojectReferenceFrameIfValid,
      setBoardSetupCheck,
      setIsBoardCalibrated,
      syncSnapshot,
    ]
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
      await runAiVisionTask(opts?.alsoRecalibrate ? 'calibrate_and_sync' : 'resync', 'manual');
    },
    [runAiVisionTask]
  );

  // Pre-game (IDLE) and game-start board setup verification:
  // 1) Instant 0ms pass if board fingerprint already verified post-calibration,
  // 2) Instant ~0ms local MobileNetV4 64-square fast-path when loaded and confident,
  // 3) Fast cloud VLM `resync` (low reasoning) with full triggerReason logging if neural is unavailable or flags a square.
  const runStartSetupCheck = useCallback(
    async (
      frameImg: ImageData,
      isRecheck: boolean,
      opts?: { reason?: string; obs?: BoardObservation | null }
    ) => {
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
      const localCheck = verifyBoardSetupLocally(
        obsFreshAndClean ? activeObs!.probs : null,
        expectedFen
      );

      if (localCheck.passed) {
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

      const settings = aiVisionSettingsRef.current;
      const cloudStartMs = Date.now();
      try {
        const imageBase64 = hasValidCorners
          ? encodeBoardComparisonForVlm(null, frameImg, activeCorners, {
              maxPanelDim: 768,
              quality: 0.87,
              showSquareLabels: true,
            }).dataUrl
          : encodeFrameForVlm(frameImg, 768, 0.82);
        const expectedOrientation = hasValidCorners
          ? inferUprightPanelOrientation(
              activeCorners,
              frameImg.width,
              frameImg.height,
              orientationRef.current
            )
          : orientationRef.current;

        const resp = await requestVisionProxy({
          mode: 'resync',
          imageBase64,
          hasGridOverlay: hasValidCorners,
          model: settings.model,
          expectedFen,
          expectedOrientation,
          triggerReason,
        });

        setAiVisionCallCount((c) => c + 1);
        const cloudLatencyMs = resp.latencyMs || Date.now() - cloudStartMs;

        const latestSnap = sm.getSnapshot();
        if (isPreGame) {
          if (latestSnap.phase !== 'IDLE') {
            return;
          }
        } else if (
          latestSnap.gameId !== snap.gameId ||
          latestSnap.currentFen !== snap.currentFen ||
          latestSnap.phase === 'IDLE' ||
          latestSnap.phase === 'GAME_OVER' ||
          latestSnap.phase === 'TIME_SCRAMBLE'
        ) {
          setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
          return;
        }

        if (!resp.boardVisible || resp.handPresent || resp.confidence < 0.7 || !resp.fenPlacement) {
          recordVisionInvocation({
            timestamp: Date.now(),
            source: 'cloud_vlm',
            mode: 'resync',
            triggerReason,
            latencyMs: cloudLatencyMs,
            outcome: 'skipped',
            model: resp.model,
            details: resp.handPresent
              ? 'hand_present'
              : !resp.boardVisible
                ? 'board_not_visible'
                : `low_conf(${resp.confidence.toFixed(2)})`,
          });
          if (!isRecheck && resp.handPresent) {
            if (isPreGame) {
              proactivePreGameCheckPendingRef.current = true;
            } else {
              pendingStartSetupCheckGameIdRef.current = latestSnap.gameId;
            }
          } else {
            setBoardSetupCheck(
              isRecheck
                ? {
                    ...boardSetupCheckRef.current,
                    status: 'mismatch',
                    checkedAtMs: Date.now(),
                  }
                : DEFAULT_BOARD_SETUP_CHECK
            );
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
          recordVisionInvocation({
            timestamp: Date.now(),
            source: 'cloud_vlm',
            mode: 'resync',
            triggerReason,
            latencyMs: cloudLatencyMs,
            outcome: 'ok',
            model: resp.model,
            details: `conf=${resp.confidence.toFixed(2)}`,
          });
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
          recordVisionInvocation({
            timestamp: Date.now(),
            source: 'cloud_vlm',
            mode: 'resync',
            triggerReason,
            latencyMs: cloudLatencyMs,
            outcome: 'mismatch',
            model: resp.model,
            details: `${evalRes.discrepancies.length}_discrepancies`,
          });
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
          setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
          maybeAutoLaunchPending();
        }
      } catch (err) {
        recordVisionInvocation({
          timestamp: Date.now(),
          source: 'cloud_vlm',
          mode: 'resync',
          triggerReason,
          latencyMs: Date.now() - cloudStartMs,
          outcome: 'error',
          model: settings.model,
          details: err instanceof Error ? err.message.slice(0, 80) : 'proxy_error',
        });
        // Network/proxy failure must never lock the user out of playing
        setBoardSetupCheck(DEFAULT_BOARD_SETUP_CHECK);
        maybeAutoLaunchPending();
      } finally {
        lastSetupCheckAtRef.current = Date.now();
        aiVisionBusyRef.current = false;
        setAiVisionBusy(null);
      }
    },
    [
      executeSyncActions,
      isLiveBoardStillMatchingAnalyzedFrame,
      recordVisionInvocation,
      setBoardSetupCheck,
      setPendingStartGameConfig,
      syncSnapshot,
    ]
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

  // Event-driven Hydrogen disambiguation when local CV is stuck/uncertain:
  // sends tightly cropped BEFORE|AFTER board composite + exact legal move list (~2-4s).
  const runAiDisambiguate = useCallback(
    async (frameImg: ImageData, obs: BoardObservation) => {
      if (aiVisionBusyRef.current) return;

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
      setAiVisionBusy('escalate');

      const settings = aiVisionSettingsRef.current;
      let shouldTriggerFollowUpResync = false;
      let skipEscalationCooldownUpdate = false;
      try {
        const { dataUrl, hasBeforeAfterSplit } = encodeBoardComparisonForVlm(
          referenceFrameImageDataRef.current,
          frameImg,
          cornersRef.current,
          { showSquareLabels: true }
        );

        const pendingMove = snap.pendingOpponent?.move ?? null;
        // Always supply legal moves: during opponent verification this lets Hydrogen detect
        // fast play where the user executed BOTH the opponent's move and their own reply.
        const legalMovesList = pendingMove
          ? enumerateLegalMoves(pendingMove.fenAfter).map((m) => `${m.uci} (${m.san})`)
          : enumerateLegalMoves(snap.currentFen).map((m) => `${m.uci} (${m.san})`);
        const effectiveSquareScores = computeObservationSquareChangeScores(obs, snap.currentFen);
        const changedSquaresHint = extractDisambiguationChangedSquares(effectiveSquareScores);
        const activeShadowModel =
          settings.shadowCompareEnabled && settings.shadowModel !== settings.model
            ? settings.shadowModel
            : undefined;

        const hasValidCorners = isConvexQuad(cornersRef.current, 0.01);
        const panelExpectedOrientation = hasValidCorners
          ? inferUprightPanelOrientation(
              cornersRef.current,
              frameImg.width,
              frameImg.height,
              orientationRef.current
            )
          : orientationRef.current;

        const disambiguateReason = `escalate_${pendingMove ? 'opponent' : 'player'}_${snap.phase.toLowerCase()}${changedSquaresHint.length > 0 ? `(${changedSquaresHint.slice(0, 3).join(',')})` : ''}`;
        const resp = await requestVisionProxy({
          mode: 'disambiguate',
          imageBase64: dataUrl,
          hasBeforeAfterSplit,
          hasGridOverlay: hasValidCorners,
          model: settings.model,
          shadowModel: activeShadowModel,
          expectedFen: snap.currentFen,
          expectedOrientation: panelExpectedOrientation,
          pendingOpponentMove: pendingMove
            ? `${pendingMove.uci} (${pendingMove.san})`
            : undefined,
          legalMoves: legalMovesList,
          changedSquaresHint,
          triggerReason: disambiguateReason,
        });

        aiEscalationFailedRef.current = false;
        setAiVisionError(null);
        setAiVisionCallCount((c) => c + 1);
        lastAiFingerprintRef.current = fp;
        recordVisionInvocation({
          timestamp: Date.now(),
          source: 'cloud_vlm',
          mode: 'disambiguate',
          triggerReason: disambiguateReason,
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
          cameraReqIdRef.current !== startCameraReqId ||
          engineIdRef.current === 'simulated' ||
          visionEngineRef.current instanceof SimulatedCameraEngine
        ) {
          skipEscalationCooldownUpdate = true;
          return;
        }

        const latestSnap = sm.getSnapshot();
        if (
          latestSnap.gameId !== snap.gameId ||
          latestSnap.currentFen !== snap.currentFen ||
          (latestSnap.pendingOpponent?.move.uci ?? null) !==
            (snap.pendingOpponent?.move.uci ?? null) ||
          latestSnap.phase === 'PENDING_SEND' ||
          latestSnap.phase === 'TIME_SCRAMBLE' ||
          latestSnap.phase === 'GAME_OVER' ||
          latestSnap.phase === 'IDLE'
        ) {
          skipEscalationCooldownUpdate = true;
          return;
        }

        const verdict = resp.verdict ?? null;
        let syncKind: VlmSyncMatchKind | null = null;
        let matchedLegalMove: MoveDetail | null = null;
        let hint = resp.suggestedHint;

        if (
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
            skipEscalationCooldownUpdate = true;
          } else if (decision.action === 'reject_mismatch') {
            // Local physical diff contradicts VLM's opponent confirmation (e.g. pawn placed on d6
            // instead of e6, or bishop missing from e7): keep reference frame untouched and warn!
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
            }
          } else {
            // Untouched board with glare/noise where VLM falsely claimed opponent moved
            syncKind = 'matched_current';
            matchedLegalMove = null;
            hint = null;
            uncertainSinceMsRef.current = null;
            sm.deferOpponentRepeat(Date.now());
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
              syncKind = 'matched_current';
              matchedLegalMove = null;
              hint = null;
              uncertainSinceMsRef.current = null;
            }
          }
        } else if (verdict === 'hand_present' || resp.handPresent) {
          consecutiveUnchangedRef.current = 0;
          // Hand was caught mid-move — allow a prompt retry (~2s) once the hand clears
          // instead of sitting on the full cooldown.
          lastEscalatedFingerprintRef.current = null;
          lastEscalatedAtRef.current = Date.now() - 6000;
          uncertainSinceMsRef.current = null;
          skipEscalationCooldownUpdate = true;
          sm.deferOpponentRepeat(Date.now());
        } else if (
          verdict === 'unchanged' &&
          resp.confidence >= 0.72 &&
          !latestSnap.pendingOpponent &&
          latestSnap.phase === 'YOUR_TURN'
        ) {
          syncKind = 'matched_current';
          consecutiveUnchangedRef.current += 1;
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
            sm.acknowledgeReferenceFrame();
            captureRefNextFrameRef.current = false;
            hint =
              hint ||
              (isGlobalLightingDrift
                ? 'Lighting drift healed — refreshed camera reference.'
                : 'Refreshed clean camera reference.');
          }
          uncertainSinceMsRef.current = null;
          lastAiSpokenMismatchFpRef.current = null;
        } else if (verdict === 'mismatch') {
          consecutiveUnchangedRef.current = 0;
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
          }
        } else if (verdict === 'unchanged' && latestSnap.pendingOpponent) {
          consecutiveUnchangedRef.current += 1;
          sm.deferOpponentRepeat(Date.now());
          // Also heal a hand-poisoned BEFORE reference frame while awaiting opponent execution
          if (
            resp.confidence >= 0.9 &&
            !resp.handPresent &&
            /\b(hand|arm|finger)\b/i.test(hint || '')
          ) {
            const eng = visionEngineRef.current;
            eng?.setReferenceFrame?.(frameImg, latestSnap.currentFen);
            referenceFrameImageDataRef.current = frameImg;
            referenceFrameFenRef.current = latestSnap.currentFen;
            sm.acknowledgeReferenceFrame();
            captureRefNextFrameRef.current = false;
          }
        }

        setAiVisionLastResult({
          mode: 'disambiguate',
          trigger: 'periodic',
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
          fen: snap.currentFen,
          gameId: snap.gameId,
        });
      } catch (err) {
        // Fallback: if AI escalation fails while in MISMATCH_RECOVERY, unblock local mismatch cue & banner,
        // and apply cooldown without locking out future retries via same_frame.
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
      }

      if (shouldTriggerFollowUpResync && runAiVisionTaskRef.current) {
        void runAiVisionTaskRef.current('resync', 'periodic', {
          triggerReason: 'followup_resync_extra_diff',
          overrideFrame: frameImg,
          fromAutoEscalation: true,
        });
      }
    },
    [executeSyncActions, isLiveBoardStillMatchingAnalyzedFrame, syncSnapshot]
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

      const gate = shouldTriggerPeriodicVlmSync({
        intervalSec: aiVisionSettingsRef.current.periodicIntervalSec,
        onlyWhenChangedOrUncertain: aiVisionSettingsRef.current.onlyWhenChangedOrUncertain,
        cameraActive,
        tabVisible: typeof document === 'undefined' ? true : document.visibilityState === 'visible',
        isBusy: aiVisionBusyRef.current,
        isHandPresent: Boolean(obs?.isHandPresent),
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
    platformIdRef.current = id;
    setPlatformIdState(id);
    setPlatformError(null);
    if (id === 'maia3') {
      setPlatformConnected(true);
      setPlatformStatusText('Maia-3 local engine');
    } else {
      const lichess = lichessAdapterRef.current!;
      setPlatformConnected(lichess.isConnected());
      setPlatformStatusText(
        lichess.isConnected() ? 'Connected to Lichess' : 'Sign in to Lichess to play online'
      );
    }
  }, []);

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

  const lichessAcceptChallenge = useCallback(
    async (challengeId: string) => {
      setPlatformError(null);
      try {
        await lichessAdapterRef.current!.acceptChallenge(challengeId);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setPlatformError(msg);
        speakSystemError(msg, 'high');
      }
    },
    [speakSystemError]
  );

  const lichessDeclineChallenge = useCallback(async (challengeId: string) => {
    try {
      await lichessAdapterRef.current!.declineChallenge(challengeId);
      setLichessChallenges(lichessAdapterRef.current!.getIncomingChallenges());
    } catch {
      // Ignore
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
        setIsSeeking(false);
        const errCode =
          typeof err === 'object' && err !== null && 'code' in err
            ? String((err as { code?: unknown }).code ?? '')
            : '';
        if (errCode === 'SEEK_CANCELED') {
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

      const eng = visionEngineRef.current;
      const isStandardStart =
        !config.initialFen ||
        config.initialFen === 'startpos' ||
        config.initialFen === STARTING_FEN;
      const shouldVerifyPreGame =
        !(eng instanceof SimulatedCameraEngine) &&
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

  const offerDraw = useCallback(async () => {
    try {
      await getActivePlatform().offerDraw();
      audioManagerRef.current!.playCue({
        type: 'GAME_EVENT',
        text: 'Draw offer sent.',
        priority: 'normal',
        timestamp: Date.now(),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setPlatformError(msg);
      speakSystemError(msg, 'high');
    }
  }, [getActivePlatform, speakSystemError]);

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
    const eng = visionEngineRef.current;
    if (eng instanceof SimulatedCameraEngine) {
      eng.reset(STARTING_FEN);
      setSimPhysicalFen(STARTING_FEN);
      setSimHandPresent(false);
    }
  }, [executeSyncActions, setBoardSetupCheck, setPendingStartGameConfig, syncSnapshot]);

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
    const snapBefore = sm.getSnapshot();
    const targetFen = snapBefore.pendingOpponent?.move.fenAfter;
    const eng = visionEngineRef.current;
    if (eng instanceof SimulatedCameraEngine && targetFen) {
      eng.setPhysicalFen(targetFen);
      eng.setReferenceFen(targetFen);
      setSimPhysicalFen(targetFen);
    }
    const cleanNow = !lastObservationRef.current?.isHandPresent
      ? captureCurrentFrameImageData()
      : null;
    const actions = sm.confirmOpponentMoveManually(Date.now());
    executeSyncActions(actions, cleanNow);
    syncSnapshot();
  }, [captureCurrentFrameImageData, executeSyncActions, syncSnapshot, unlockAudio]);

  const cancelPendingSend = useCallback(() => {
    void unlockAudio();
    pendingVlmCommitRef.current = null;
    const sm = stateMachineRef.current!;
    const eng = visionEngineRef.current;
    if (eng instanceof SimulatedCameraEngine) {
      eng.injectUndoToReference();
      setSimPhysicalFen(eng.getPhysicalFen());
    }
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
    const snap = syncSnapshot();
    const eng = visionEngineRef.current;
    if (eng instanceof SimulatedCameraEngine) {
      eng.reset(snap.currentFen);
      setSimPhysicalFen(snap.currentFen);
    }
  }, [executeSyncActions, syncSnapshot]);

  const submitManualBoardMove = useCallback(
    (uci: string): { ok: boolean; error?: string } => {
      void unlockAudio();
      const sm = stateMachineRef.current!;
      const { result, actions } = sm.submitManualMove(uci, Date.now());
      if (actions.length > 0) {
        executeSyncActions(actions);
      }
      const snap = syncSnapshot();
      const eng = visionEngineRef.current;
      if (result.ok && eng instanceof SimulatedCameraEngine) {
        eng.reset(snap.currentFen);
        setSimPhysicalFen(snap.currentFen);
      }
      return { ok: result.ok, error: result.error };
    },
    [executeSyncActions, syncSnapshot, unlockAudio]
  );

  // Audio settings controls
  const updateAudioSettings = useCallback((patch: Partial<AudioFeedbackSettings>) => {
    const updated = audioManagerRef.current!.updateSettings(patch);
    audioSettingsRef.current = updated;
    setAudioSettings(updated);
  }, []);

  const setRepeatIntervalMs = useCallback((ms: number) => {
    const normalized = ms <= 0 ? 0 : Math.min(30_000, Math.max(5000, Math.round(ms)));
    setRepeatIntervalMsState(normalized);
    stateMachineRef.current!.updateConfig({ repeatOpponentMoveMs: normalized });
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
    if (next) {
      await acquireWakeLock();
    } else {
      await releaseWakeLock();
    }
  }, [wakeLockEnabled, acquireWakeLock, releaseWakeLock]);

  // Simulated Camera Dry-Run controls
  const simInjectPlayerMove = useCallback(
    (uci: string): { ok: boolean; error?: string } => {
      void unlockAudio();
      const eng = visionEngineRef.current;
      if (!(eng instanceof SimulatedCameraEngine)) {
        return { ok: false, error: 'Switch CV Engine to Simulated to inject physical moves.' };
      }
      const snap = stateMachineRef.current!.getSnapshot();
      const res = eng.injectMove(uci, snap.currentFen);
      setSimPhysicalFen(eng.getPhysicalFen());
      return { ok: res.ok, error: res.error };
    },
    [unlockAudio]
  );

  const simPlaceOpponentCorrectly = useCallback(() => {
    void unlockAudio();
    const eng = visionEngineRef.current;
    const snap = stateMachineRef.current!.getSnapshot();
    if (!(eng instanceof SimulatedCameraEngine) || !snap.pendingOpponent) return;
    eng.setPhysicalFen(snap.pendingOpponent.move.fenAfter);
    setSimPhysicalFen(eng.getPhysicalFen());
  }, [unlockAudio]);

  const simPlaceOpponentWrongSquare = useCallback(() => {
    void unlockAudio();
    const eng = visionEngineRef.current;
    const snap = stateMachineRef.current!.getSnapshot();
    if (!(eng instanceof SimulatedCameraEngine) || !snap.pendingOpponent) return;
    const move = snap.pendingOpponent.move;
    // Start from currentFen so the wrong move is unmistakably wrong (shifted by 1 file or rank)
    eng.setPhysicalFen(snap.currentFen);
    const toFile = move.to.charCodeAt(0) - 97;
    const toRank = Number(move.to[1]);
    const altFile = toFile < 7 ? toFile + 1 : toFile - 1;
    const altRank = toRank > 1 && altFile === toFile ? toRank - 1 : toRank;
    const wrongTo = `${String.fromCharCode(97 + altFile)}${altRank}`;
    const finalWrongTo = wrongTo === move.from ? `${String.fromCharCode(97 + altFile)}${toRank === 8 ? 7 : toRank + 1}` : wrongTo;
    eng.injectWrongMove(move.from, finalWrongTo);
    setSimPhysicalFen(eng.getPhysicalFen());
  }, [unlockAudio]);

  const simHalfCompleteCastling = useCallback(() => {
    void unlockAudio();
    const eng = visionEngineRef.current;
    const snap = stateMachineRef.current!.getSnapshot();
    if (!(eng instanceof SimulatedCameraEngine)) return;

    if (snap.pendingOpponent) {
      const m = snap.pendingOpponent.move;
      eng.setPhysicalFen(snap.currentFen);
      if (m.flags.includes('k') || m.flags.includes('q')) {
        const side = m.flags.includes('k') ? 'k' : 'q';
        eng.injectPartialCastle(side, m.color, 'king');
        setSimPhysicalFen(eng.getPhysicalFen());
        return;
      }
      // Even if opponent didn't castle, demonstrate partial-castle state cleanly if king is on e1/e8
      const color: PlayerColor = m.color;
      const res = eng.injectPartialCastle('k', color, 'king');
      if (!res.ok) {
        eng.injectWrongMove(m.from, m.to === 'e4' ? 'e3' : 'd5');
      }
      setSimPhysicalFen(eng.getPhysicalFen());
      return;
    }

    // During player turn: move player's king e1->g1 (or e8->g8) without moving rook
    eng.setPhysicalFen(snap.currentFen);
    const res = eng.injectPartialCastle('k', snap.playerColor, 'king');
    if (res.ok) {
      setSimPhysicalFen(eng.getPhysicalFen());
    }
  }, [unlockAudio]);

  const simToggleHand = useCallback((present: boolean) => {
    const eng = visionEngineRef.current;
    if (!(eng instanceof SimulatedCameraEngine)) return;
    eng.setHandPresent(present);
    setSimHandPresent(present);
  }, []);

  const simUndoToReference = useCallback(() => {
    const eng = visionEngineRef.current;
    if (!(eng instanceof SimulatedCameraEngine)) return;
    eng.injectUndoToReference();
    setSimPhysicalFen(eng.getPhysicalFen());
  }, []);

  const simSyncPhysicalToLogical = useCallback(() => {
    const eng = visionEngineRef.current;
    if (!(eng instanceof SimulatedCameraEngine)) return;
    const fen = stateMachineRef.current!.getSnapshot().currentFen;
    eng.reset(fen);
    setSimPhysicalFen(fen);
    setSimHandPresent(false);
  }, []);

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

  // Auto-offer Time Scramble banner when player clock < 60s
  const playerRemainingMs =
    snapshot.clock === null
      ? null
      : snapshot.playerColor === 'w'
        ? snapshot.clock.wtimeMs
        : snapshot.clock.btimeMs;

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
    lichessRateLimitSec,
    lichessTokenInput,
    setLichessTokenInput,
    lichessSaveAndConnectToken,
    lichessStartOAuth,
    lichessLogout,
    lichessReconnectOngoing,
    lichessCancelSeek,
    lichessAcceptChallenge,
    lichessDeclineChallenge,

    startGame,
    resignGame,
    abortGame,
    offerDraw,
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
    remoteSettings,
    updateRemoteSettings,
    remoteHealth,
    remoteHealthLoading,
    checkRemoteServerHealth,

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

    simPhysicalFen,
    simHandPresent,
    simInjectPlayerMove,
    simPlaceOpponentCorrectly,
    simPlaceOpponentWrongSquare,
    simHalfCompleteCastling,
    simToggleHand,
    simUndoToReference,
    simSyncPhysicalToLogical,
  };
}
