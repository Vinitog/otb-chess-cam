/**
 * The controller context (`ctx`) handed to every orchestration function extracted from
 * useOtbGameController (ADR-001, option A′).
 *
 * `ctx` is ONE stable object per controller instance:
 *   - every ref of the controller (stable MutableRefObjects – read `.current` at call time),
 *   - every React state setter + the mirror-writing setter wrappers (stable by React contract),
 *   - `ports`: late-bound cross-domain callbacks, refreshed on every render.
 *
 * Rules (see ADR-001 §4.3):
 *   1. Never read React state VALUES through ctx (they are intentionally not in it) – async
 *      code reads the mirrored ref; render-time values are passed as explicit parameters.
 *   2. Ports are read at call time (`ctx.ports.x(...)` / destructured inside the function
 *      body), never captured at module scope and never placed in a hook dependency array.
 */
import type { GameSyncOutputAction, GameSyncSnapshot, BoardVisionEngine, BoardObservation, StartGameConfig } from '../../types/index.ts';
import type { VlmMode } from '../../cv/index.ts';
import type { Maia3PlatformAdapter } from '../../platform/maia3.ts';
import type { LichessPlatformAdapter } from '../../platform/lichess.ts';
import type { ControllerRefs, ControllerSetters } from './useControllerStore.ts';

export interface ControllerPorts {
  executeSyncActions: (actions: GameSyncOutputAction[], verifiedFrame?: ImageData | null) => void;
  syncSnapshot: () => GameSyncSnapshot;
  speakSystemError: (message: string, priority?: 'high' | 'urgent') => void;
  getActivePlatform: () => Maia3PlatformAdapter | LichessPlatformAdapter;
  reprojectReferenceFrameIfValid: (eng: BoardVisionEngine | null) => void;
  captureCurrentFrameImageData: () => ImageData | null;
  isLiveBoardStillMatchingAnalyzedFrame: (analyzedBoardFp: Float32Array, maxDiff?: number) => boolean;
  runAiVisionTask: (
    mode: VlmMode,
    trigger: 'manual' | 'periodic',
    opts?: { triggerReason?: string; overrideFrame?: ImageData | null; fromAutoEscalation?: boolean }
  ) => Promise<void>;
  runStartSetupCheck: (
    frameImg: ImageData,
    isRecheck: boolean,
    opts?: { reason?: string; obs?: BoardObservation | null }
  ) => Promise<void>;
  runAiDisambiguate: (frameImg: ImageData, obs: BoardObservation) => Promise<void>;
  launchPlatformGame: (config: StartGameConfig) => Promise<void>;
}

export type ControllerCtx = ControllerRefs & ControllerSetters & { ports: ControllerPorts };

/** Build the ctx object once; refs/setters are stable so a shallow copy is safe. */
export function createControllerCtx(refs: ControllerRefs, setters: ControllerSetters): ControllerCtx {
  return { ...refs, ...setters, ports: {} as ControllerPorts };
}
