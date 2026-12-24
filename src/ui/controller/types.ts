/**
 * Public types and defaults of the OTB game controller.
 * Moved verbatim out of useOtbGameController.ts (ADR-001); re-exported from there so
 * existing `import { … } from './useOtbGameController.ts'` sites keep working.
 */
import type {
  BoardCorners,
  BoardObservation,
  BoardOrientation,
  GameClock,
  GameSyncSnapshot,
  MoveDetail,
  StartGameConfig,
} from '../../types/index.ts';
import type {
  AudioEventLogEntry,
  AudioFeedbackSettings,
  SpeechDiagnostics,
} from '../../audio/index.ts';
import type {
  Maia3LoadProgress,
  Maia3ScoredMove,
  Maia3ValueEval,
} from '../../platform/maia3.ts';
import type {
  LichessAccountInfo,
  LichessChallengeInfo,
  LichessOngoingGame,
} from '../../platform/lichess.ts';
import type {
  AiVisionSettings,
  LightingDiagnostics,
  NeuralDownloadProgress,
  ShadowComparisonLogEntry,
  ShadowComparisonSummary,
  VisionEngineId,
  VlmDiscrepancy,
  VlmLocalSignals,
  VlmMode,
  VlmProxyHealth,
  VlmShadowComparison,
  VlmSyncMatchKind,
} from '../../cv/index.ts';
import type { CameraDeviceOption, CameraZoomState, ExtractedHeatmap } from '../cameraUtils.ts';

export type PlatformId = 'maia3' | 'lichess';

export interface Maia3UiSettings {
  maiaElo: number;
  playerElo: number;
  temperature: number;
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

/** What the app did with a cloud vision answer. */
export type VisionAnswerDisposition =
  /** Confirmed the opponent's move and/or started sending the player's. */
  | 'used_move'
  /** Confirmed the board already matches the game. */
  | 'used_position'
  /** Reported a board that does not match the game. */
  | 'used_mismatch'
  | 'used_corners'
  /** Asked for another check instead of deciding. */
  | 'followup'
  /** The game had already moved on when the answer arrived. */
  | 'discarded_stale'
  /** Pieces moved while the answer was on its way. */
  | 'discarded_board_changed'
  | 'discarded_camera_changed'
  | 'discarded_hand'
  | 'discarded_unreadable'
  | 'discarded_low_confidence'
  /** Local vision contradicts the answer. */
  | 'discarded_contradicted'
  | 'no_action'
  | 'failed';

export interface VisionInvocationLogEntry {
  timestamp: number;
  source: 'local_neural' | 'cached_precheck' | 'cloud_vlm';
  mode: VlmMode | 'setup_check';
  triggerReason: string;
  latencyMs: number;
  outcome: 'ok' | 'mismatch' | 'skipped' | 'error';
  model?: string;
  details?: string;
  localSignals?: VlmLocalSignals;
  /** Cloud calls only: what happened to the answer. */
  disposition?: VisionAnswerDisposition;
  /** Game phase when the cloud call was sent, and when its answer arrived. */
  requestPhase?: string;
  phase?: string;
}

export const DEFAULT_BOARD_SETUP_CHECK: BoardSetupCheckState = {
  status: 'idle',
  gameId: null,
  hint: null,
  discrepancies: [],
  checkedAtMs: 0,
  source: null,
};

export interface WakeLockSentinelLike {
  released?: boolean;
  release(): Promise<void>;
  addEventListener?(type: 'release', listener: () => void): void;
}

export const DEFAULT_NEURAL_PROGRESS: NeuralDownloadProgress = {
  stage: 'idle',
  loadedBytes: 0,
  totalBytes: 21_784_640,
  percent: 0,
  message: 'Not loaded yet',
  cached: false,
  threaded: false,
};

/** What the online opponent is currently asking for, or whether they left. */
export interface OpponentStatus {
  offersDraw: boolean;
  requestsTakeback: boolean;
  /** Our own draw offer is still open. */
  drawOfferSent: boolean;
  /** Opponent left the game; `claimAtMs` is when the win may be claimed (null = unknown). */
  gone: { claimAtMs: number | null } | null;
}

export const DEFAULT_OPPONENT_STATUS: OpponentStatus = {
  offersDraw: false,
  requestsTakeback: false,
  drawOfferSent: false,
  gone: null,
};

/** Short-lived feedback line ("Maia declines the draw."). A new `id` restarts its timer. */
export interface GameNotice {
  id: number;
  text: string;
}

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
  lichessOutgoingChallenges: LichessChallengeInfo[];
  lichessRateLimitSec: number;
  lichessTokenInput: string;
  setLichessTokenInput: (val: string) => void;
  lichessSaveAndConnectToken: (token: string) => Promise<void>;
  lichessStartOAuth: (clientId: string) => Promise<void>;
  lichessLogout: () => Promise<void>;
  lichessReconnectOngoing: (gameId?: string) => Promise<void>;
  lichessCancelSeek: () => void;
  lichessCancelChallenge: (challengeId?: string) => Promise<void>;
  lichessAcceptChallenge: (challengeId: string) => Promise<void>;
  lichessDeclineChallenge: (challengeId: string) => Promise<void>;

  // Game actions
  startGame: (config: StartGameConfig) => Promise<void>;
  resignGame: () => Promise<void>;
  abortGame: () => Promise<void>;
  offerDraw: () => Promise<void>;
  opponentStatus: OpponentStatus;
  respondToDraw: (accept: boolean) => Promise<void>;
  respondToTakeback: (accept: boolean) => Promise<void>;
  claimVictory: () => Promise<void>;
  gameNotice: GameNotice | null;
  clearGameNotice: () => void;
  /** The bot failed to produce a move and is waiting for `retryBotMove`. */
  botMoveFailed: boolean;
  retryBotMove: () => void;
  /** Clock with the running side counted down to now (`snapshot.clock` only moves per event). */
  liveClock: GameClock | null;
  confirmBoardRestored: () => void;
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
  cameraShiftDetected: boolean;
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
}
