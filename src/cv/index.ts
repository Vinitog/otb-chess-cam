export {
  WakeOnMotionGate,
  DEFAULT_WAKE_ON_MOTION_CONFIG,
  downsampleGrayscaleRoi,
  type ImageDataLike,
  type WakeOnMotionConfig,
  type WakeOnMotionReason,
  type WakeOnMotionResult,
  type WakeOnMotionStats,
} from './wakeOnMotion.ts';

export {
  computeHomography,
  computeHomographyWeightedDLT,
  applyHomography,
  invertHomography,
  isConvexQuad,
  rotateCorners180,
  orientCorners,
  computePerspectiveBleedDir,
  warpBoardGrid,
  fitBoardFromSquareCenters,
  analyzeBoardLighting,
  type Point2D,
  type Matrix3x3,
  type WarpedBoardImage,
  type BoardFitOptions,
  type BoardFitResult,
  type LightingDiagnostics,
} from './homography.ts';

export {
  ClassicalDiffEngine,
  estimateBoardCorners,
  type ClassicalDiffEngineOptions,
  type EstimatedCornersResult,
} from './classicalDiffEngine.ts';

export {
  NeuralWasmEngine,
  CHESSCAM_MODEL_V5_URL,
  CHESSCAM_MODEL_V5_SHA256,
  CHESSCAM_MODEL_V5_SIZE_BYTES,
  DEFAULT_LITERT_WASM_PATH,
  NEURAL_INPUT_SIZE,
  resizeRgbaTo320,
  parseModelOutputs,
  enforceBoardOrientation,
  clearNeuralModelCache,
  type NeuralLoadStage,
  type NeuralDownloadProgress,
  type ParsedNeuralOutputs,
  type NeuralInferenceRunner,
  type NeuralWasmEngineOptions,
  type NeuralTelemetry,
} from './neuralWasmEngine.ts';

export {
  RemotePythonEngine,
  DEFAULT_REMOTE_WS_URL,
  deriveHttpBaseUrl,
  deriveWsUrl,
  parseRemoteObservation,
  encodeImageDataToJpeg,
  checkServerHealth,
  requestAutoCorners,
  type RemoteServerEngineId,
  type RemoteConnectionState,
  type RemoteEngineHealthInfo,
  type RemoteRuntimeInfo,
  type RemoteGpuInfo,
  type RemoteHealthResponse,
  type RemoteAutoCornersResponse,
  type WebSocketLike,
  type RemotePythonEngineOptions,
} from './remotePythonEngine.ts';

export {
  SimulatedCameraEngine,
  parseFenToClasses,
  classesToFenPlacement,
  boardClassesToProbs,
  fenToSyntheticProbs,
  computeSyntheticDiffScores,
  type SimulatedEngineOptions,
  type SimulatedMoveResult,
} from './simulatedEngine.ts';

export {
  ALLOWED_VLM_MODEL_IDS,
  DEFAULT_VLM_MODEL,
  DEFAULT_SHADOW_VLM_MODEL,
  DEFAULT_AI_VISION_SETTINGS,
  DEFAULT_VISION_PROXY_URL,
  VLM_MODEL_OPTIONS,
  isValidFenPlacement,
  encodeFrameForVlm,
  computeBoardCropRect,
  encodeBoardComparisonForVlm,
  extractTopChangedSquares,
  hasMeaningfulBoardChange,
  extractDisambiguationChangedSquares,
  verifyVlmMoveAgainstLocalDiff,
  shouldAutoEscalateToVlm,
  computeFrameFingerprint,
  computeFingerprintDiff,
  computeMeanCornerShift,
  refineBoardCornersLocally,
  compareVlmPlacementWithGame,
  shouldTriggerPeriodicVlmSync,
  estimateUsageCostUsd,
  buildShadowLogEntry,
  summarizeShadowComparisons,
  checkVisionProxyHealth,
  requestVisionProxy,
  type VlmMode,
  type VlmDisambiguationVerdict,
  type VlmModelId,
  type VlmModelOption,
  type PeriodicSyncIntervalSec,
  type AiVisionSettings,
  type NormalizedCropRect,
  type VlmMoveDiffVerification,
  type AutoEscalationGateInput,
  type VlmProxyHealth,
  type VlmUsageMetrics,
  type VlmShadowResult,
  type VlmShadowComparison,
  type ShadowComparisonLogEntry,
  type ShadowComparisonSummary,
  type VlmDiscrepancy,
  type VlmVisionResponse,
  type VlmVisionRequestPayload,
  type CornerRefinementOptions,
  type CornerRefinementResult,
  type VlmSyncMatchKind,
  type VlmSyncComparison,
  type PeriodicVlmGateInput,
} from './vlmCalibration.ts';

import type { BoardVisionEngine, VisionEngineMode } from '../types/index.ts';
import { ClassicalDiffEngine, type ClassicalDiffEngineOptions } from './classicalDiffEngine.ts';
import { NeuralWasmEngine, type NeuralWasmEngineOptions } from './neuralWasmEngine.ts';
import { RemotePythonEngine, type RemotePythonEngineOptions } from './remotePythonEngine.ts';
import { SimulatedCameraEngine, type SimulatedEngineOptions } from './simulatedEngine.ts';

export type VisionEngineId = 'classical-diff' | 'neural-wasm' | 'remote-python' | 'simulated';

export interface VisionEngineDescriptor {
  id: VisionEngineId;
  name: string;
  shortName: string;
  description: string;
  mode: VisionEngineMode;
  downloadLabel: string;
  requiresCamera: boolean;
  requiresServer: boolean;
}

export const VISION_ENGINE_CATALOG: readonly VisionEngineDescriptor[] = [
  {
    id: 'classical-diff',
    name: 'Classical Diff (Zero Download)',
    shortName: 'Classical Diff',
    description:
      '0 MB on-device 4-corner perspective warp + illumination-normalized color & Sobel edge diff.',
    mode: 'diff',
    downloadLabel: '0 MB (Instant)',
    requiresCamera: true,
    requiresServer: false,
  },
  {
    id: 'neural-wasm',
    name: 'Browser Neural (MobileNetV4 LiteRT)',
    shortName: 'Browser Neural',
    description:
      'On-device MobileNetV4-320 FP16 square-query model via LiteRT.js WASM with auto-corner IRLS and Wake-on-Motion.',
    mode: 'probabilistic',
    downloadLabel: '21.8 MB (Cached)',
    requiresCamera: true,
    requiresServer: false,
  },
  {
    id: 'remote-python',
    name: 'Companion Python Server (WebSocket)',
    shortName: 'Python Server',
    description:
      'Streams 640px JPEG frames over WebSocket to local FastAPI CV server (OpenCV / ONNX / YOLO).',
    mode: 'hybrid',
    downloadLabel: 'Local Server',
    requiresCamera: true,
    requiresServer: true,
  },
  {
    id: 'simulated',
    name: 'Simulated Camera (Dry-Run)',
    shortName: 'Simulator',
    description:
      'Camera-less synthetic board engine for testing moves, mistakes, castling, and hand occlusion.',
    mode: 'hybrid',
    downloadLabel: '0 MB (Dry-Run)',
    requiresCamera: false,
    requiresServer: false,
  },
] as const;

export interface CreateVisionEngineOptionsMap {
  'classical-diff'?: ClassicalDiffEngineOptions;
  'neural-wasm'?: NeuralWasmEngineOptions;
  'remote-python'?: RemotePythonEngineOptions;
  simulated?: SimulatedEngineOptions;
}

/**
 * Factory helper to instantiate any of the 4 pluggable BoardVisionEngine implementations by ID.
 */
export function createVisionEngine<K extends VisionEngineId>(
  id: K,
  options?: CreateVisionEngineOptionsMap[K]
): BoardVisionEngine {
  switch (id) {
    case 'classical-diff':
      return new ClassicalDiffEngine(options as ClassicalDiffEngineOptions | undefined);
    case 'neural-wasm':
      return new NeuralWasmEngine(options as NeuralWasmEngineOptions | undefined);
    case 'remote-python':
      return new RemotePythonEngine(options as RemotePythonEngineOptions | undefined);
    case 'simulated':
      return new SimulatedCameraEngine(options as SimulatedEngineOptions | undefined);
  }
}
