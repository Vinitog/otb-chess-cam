import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  CheckCircle2,
  Move,
  RefreshCw,
  RotateCw,
  ScanLine,
  Sparkles,
  Sun,
  SwitchCamera,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type { BoardCorners, NormalizedPoint } from '../types/index.ts';
import {
  CORNER_LABELS,
  DEFAULT_BOARD_CORNERS,
  STILLNESS_THUMB_HEIGHT,
  STILLNESS_THUMB_WIDTH,
  alignQuadRotationForInterpolation,
  buildZoomPresets,
  checkCameraPermissionGranted,
  clampNormalized,
  computeContainedVideoRect,
  computeExposureCompensatedFrameDelta,
  drawPerspectiveGridOverlay,
  extractGrayscaleLuma,
  findUltraWideCameraDevice,
  interpolateCorners,
  isFreshHandPresent,
  stepAutoScanStillness,
} from './cameraUtils.ts';
import type { OtbGameController } from './useOtbGameController.ts';

export interface CameraAlignCardProps {
  controller: OtbGameController;
  /** When true, always render the full camera view (e.g. inside the mid-game Camera modal). */
  alwaysExpanded?: boolean;
  /** Optional callback when the user finishes aligning in a modal. */
  onDone?: () => void;
  /** Optional controlled manual-corner-adjustment state for Back navigation integration. */
  manualAdjust?: boolean;
  onManualAdjustChange?: (next: boolean) => void;
  /** Optional controlled collapsed state (pre-game ready bar) for Back navigation integration. */
  collapsed?: boolean;
  onCollapsedChange?: (next: boolean) => void;
  /** Invoked once the lock-on celebration completes and reference frame is captured. */
  onAutoLocked?: () => void;
  /** Banner copy shown when user tapped Start Game before calibrating. */
  pendingAutoStartLabel?: string | null;
  /** Optional cancel handler for a pending auto-start flow. */
  onCancelPendingAutoStart?: () => void;
  /** Auto-start the camera on mount when camera permission is already granted. Default: false. */
  autoStartIfPermitted?: boolean;
}

type LockCelebrationStage = 'idle' | 'springing' | 'confirmed';

const CORNER_COLORS = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24'] as const;
const LOCK_EMERALD = 'rgba(16, 185, 129, 0.96)';

const VIEWFINDER_QUAD: BoardCorners = [
  [0.08, 0.08],
  [0.92, 0.08],
  [0.92, 0.92],
  [0.08, 0.92],
];

const STILLNESS_POLL_MS = 120;
const STILLNESS_HOLD_MS = 1000;
const STILL_DELTA_THRESHOLD = 0.028;
const JITTER_GRACE_DELTA_THRESHOLD = 0.045;
const REPOSITION_FRAME_DELTA = 0.04;
const REPOSITION_REF_DELTA = 0.045;
const RETRY_COOLDOWN_MS = 3500;
const HAND_RETRY_COOLDOWN_MS = 2500;
const MAX_REPOSITION_WAIT_MS = 12_000;
const MAX_AUTO_SCAN_FAILURES = 4;

const LOCK_SPRING_MS = 420;
const LOCK_CONFIRM_HOLD_MS = 900;

/** Track explicit user Stop clicks across remounts in the current session. */
let userStoppedCameraInSession = false;

export function CameraAlignCard({
  controller,
  alwaysExpanded = false,
  onDone,
  manualAdjust: controlledManualAdjust,
  onManualAdjustChange,
  collapsed: controlledCollapsed,
  onCollapsedChange,
  onAutoLocked,
  pendingAutoStartLabel = null,
  onCancelPendingAutoStart,
  autoStartIfPermitted = false,
}: CameraAlignCardProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const thumbCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [uncontrolledManualAdjust, setUncontrolledManualAdjust] = useState<boolean>(false);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const [uncontrolledCollapsed, setUncontrolledCollapsed] = useState<boolean>(false);
  const [videoDims, setVideoDims] = useState<{ w: number; h: number } | null>(null);
  const [stageDims, setStageDims] = useState<{ w: number; h: number }>({ w: 400, h: 300 });

  // Zero-tap auto-calibration & stillness state
  const [stillnessProgress, setStillnessProgress] = useState<number>(0);
  const [needsReposition, setNeedsReposition] = useState<boolean>(false);
  const [failedScanCount, setFailedScanCount] = useState<number>(0);
  const [autoScanPaused, setAutoScanPaused] = useState<boolean>(false);

  // 2-stage lock-on celebration state
  const [lockStage, setLockStage] = useState<LockCelebrationStage>('idle');
  const [lockOrientation, setLockOrientation] = useState<'white' | 'black'>(
    controller.boardOrientation
  );

  // Refs for stable timers, RAF loops, and callbacks
  const autoStartAttemptedRef = useRef<boolean>(false);
  const prevGrayRef = useRef<Uint8Array | null>(null);
  const lastScanThumbRef = useRef<Uint8Array | null>(null);
  const failedThumbRef = useRef<Uint8Array | null>(null);
  const steadySinceRef = useRef<number | null>(null);
  const jitterTicksRef = useRef<number>(0);
  const cooldownUntilRef = useRef<number>(0);
  const lastFailedAtRef = useRef<number>(0);
  const needsRepositionRef = useRef<boolean>(false);
  const autoScanPausedRef = useRef<boolean>(false);
  const failedScanCountRef = useRef<number>(0);
  const prevBusyRef = useRef<OtbGameController['aiVisionBusy']>(controller.aiVisionBusy);
  const calibrationStartedAtRef = useRef<number>(0);
  const lastHandledCalibrationTsRef = useRef<number>(
    controller.aiVisionLastResult?.timestamp ?? 0
  );
  const lockRafRef = useRef<number | null>(null);
  const lockTimerRef = useRef<number | null>(null);
  const videoDimsRef = useRef<{ w: number; h: number } | null>(videoDims);
  const controllerRef = useRef<OtbGameController>(controller);
  const onAutoLockedRef = useRef(onAutoLocked);
  const onDoneRef = useRef(onDone);
  const alwaysExpandedRef = useRef(alwaysExpanded);

  videoDimsRef.current = videoDims;
  controllerRef.current = controller;
  onAutoLockedRef.current = onAutoLocked;
  onDoneRef.current = onDone;
  alwaysExpandedRef.current = alwaysExpanded;

  const manualAdjust = controlledManualAdjust ?? uncontrolledManualAdjust;
  const setManualAdjust = useCallback(
    (next: boolean) => {
      setUncontrolledManualAdjust(next);
      onManualAdjustChange?.(next);
    },
    [onManualAdjustChange]
  );

  const collapsed = controlledCollapsed ?? uncontrolledCollapsed;
  const setCollapsed = useCallback(
    (next: boolean) => {
      setUncontrolledCollapsed(next);
      onCollapsedChange?.(next);
    },
    [onCollapsedChange]
  );

  const cancelLockCelebration = useCallback(() => {
    if (lockRafRef.current !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(lockRafRef.current);
      lockRafRef.current = null;
    }
    if (lockTimerRef.current !== null) {
      window.clearTimeout(lockTimerRef.current);
      lockTimerRef.current = null;
    }
    setLockStage('idle');
  }, []);

  const resetAutoScanTracking = useCallback((clearFailures = false) => {
    prevGrayRef.current = null;
    steadySinceRef.current = null;
    jitterTicksRef.current = 0;
    cooldownUntilRef.current = 0;
    needsRepositionRef.current = false;
    setNeedsReposition(false);
    setStillnessProgress(0);
    if (clearFailures) {
      failedThumbRef.current = null;
      lastFailedAtRef.current = 0;
      failedScanCountRef.current = 0;
      setFailedScanCount(0);
      autoScanPausedRef.current = false;
      setAutoScanPaused(false);
    }
  }, []);

  const showCollapsedReadyBar =
    !alwaysExpanded &&
    collapsed &&
    !manualAdjust &&
    lockStage === 'idle' &&
    controller.cameraActive &&
    controller.isBoardCalibrated &&
    !controller.aiVisionError;

  // Cancel any in-flight lock celebration if the camera turns off externally
  useEffect(() => {
    if (!controller.cameraActive && lockStage !== 'idle') {
      cancelLockCelebration();
    }
  }, [controller.cameraActive, lockStage, cancelLockCelebration]);

  // Cleanup animation timers on unmount
  useEffect(() => {
    return () => {
      cancelLockCelebration();
    };
  }, [cancelLockCelebration]);

  // Auto-start camera on mount if permission is already granted and user hasn't explicitly stopped it
  useEffect(() => {
    if (
      !autoStartIfPermitted ||
      controller.cameraActive ||
      userStoppedCameraInSession ||
      autoStartAttemptedRef.current
    ) {
      return;
    }
    let cancelled = false;
    void checkCameraPermissionGranted().then((granted) => {
      if (cancelled) return;
      autoStartAttemptedRef.current = true;
      if (
        !granted ||
        userStoppedCameraInSession ||
        controllerRef.current.cameraActive
      ) {
        return;
      }
      void controllerRef.current.startCamera();
    });
    return () => {
      cancelled = true;
    };
  }, [autoStartIfPermitted, controller.cameraActive]);

  // Attach controller's live MediaStream to the visible <video> element & track intrinsic video dimensions
  useEffect(() => {
    const video = videoRef.current;
    if (!video || showCollapsedReadyBar) return;

    const syncDims = () => {
      if (video.videoWidth > 0 && video.videoHeight > 0) {
        setVideoDims({ w: video.videoWidth, h: video.videoHeight });
      }
    };

    video.addEventListener('loadedmetadata', syncDims);
    video.addEventListener('resize', syncDims);

    if (controller.cameraStream) {
      video.srcObject = controller.cameraStream;
      void video.play().catch(() => {
        // Ignore muted autoplay promise rejection
      });
      syncDims();
    } else {
      video.srcObject = null;
      setVideoDims(null);
    }

    return () => {
      video.removeEventListener('loadedmetadata', syncDims);
      video.removeEventListener('resize', syncDims);
    };
  }, [controller.cameraStream, showCollapsedReadyBar]);

  // Helper to paint a grid frame onto the overlay canvas at exact stage dimensions
  const paintOverlayGrid = useCallback(
    (
      corners: BoardCorners | null,
      opts?: { accentColor?: string; glowIntensity?: number }
    ) => {
      const canvas = overlayCanvasRef.current;
      const stage = stageRef.current;
      if (!canvas || !stage) return;

      const rect = stage.getBoundingClientRect();
      const w = Math.max(200, Math.round(rect.width));
      const h = Math.max(150, Math.round(rect.height));
      setStageDims((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      if (!corners) {
        ctx.clearRect(0, 0, w, h);
        return;
      }

      const dims = videoDimsRef.current;
      const videoRect = dims ? computeContainedVideoRect(w, h, dims.w, dims.h) : null;
      drawPerspectiveGridOverlay(ctx, w, h, corners, {
        showHeatmap: false,
        videoRect,
        accentColor: opts?.accentColor,
        glowIntensity: opts?.glowIntensity,
      });
    },
    []
  );

  // Draw 8x8 perspective grid overlay aligned 1:1 with the contained video rectangle
  useEffect(() => {
    if (showCollapsedReadyBar) return;
    if (lockStage === 'springing') return;
    const stage = stageRef.current;
    if (!stage) return;

    const shouldDrawGrid =
      controller.isBoardCalibrated || manualAdjust || lockStage === 'confirmed';

    const renderOverlay = () => {
      if (!shouldDrawGrid) {
        paintOverlayGrid(null);
        return;
      }
      if (lockStage === 'confirmed') {
        paintOverlayGrid(controller.corners, {
          accentColor: LOCK_EMERALD,
          glowIntensity: 0.9,
        });
      } else {
        paintOverlayGrid(controller.corners);
      }
    };

    renderOverlay();
    const observer =
      typeof ResizeObserver !== 'undefined' ? new ResizeObserver(renderOverlay) : null;
    observer?.observe(stage);
    return () => observer?.disconnect();
  }, [
    controller.corners,
    controller.isBoardCalibrated,
    lockStage,
    manualAdjust,
    paintOverlayGrid,
    showCollapsedReadyBar,
    videoDims,
  ]);

  // Automatic unobtrusive lighting diagnostics: run once ~1.5s after camera starts, then every 6s while expanded
  useEffect(() => {
    if (!controller.cameraActive || showCollapsedReadyBar) return;

    const initialTimer = window.setTimeout(() => {
      controllerRef.current.runLightingDiagnostics();
    }, 1500);

    const interval = window.setInterval(() => {
      controllerRef.current.runLightingDiagnostics();
    }, 6000);

    return () => {
      window.clearTimeout(initialTimer);
      window.clearInterval(interval);
    };
  }, [controller.cameraActive, showCollapsedReadyBar]);

  // Automatic stillness-triggered board scan when uncalibrated & camera active
  // (keeps polling even while autoScanPaused so repositioning the camera automatically re-arms)
  useEffect(() => {
    const canAutoScan =
      !showCollapsedReadyBar &&
      controller.cameraActive &&
      !controller.isBoardCalibrated &&
      !manualAdjust &&
      controller.aiVisionBusy === null &&
      lockStage === 'idle';

    if (!canAutoScan) {
      steadySinceRef.current = null;
      jitterTicksRef.current = 0;
      setStillnessProgress(0);
      return;
    }

    if (!thumbCanvasRef.current && typeof document !== 'undefined') {
      const c = document.createElement('canvas');
      c.width = STILLNESS_THUMB_WIDTH;
      c.height = STILLNESS_THUMB_HEIGHT;
      thumbCanvasRef.current = c;
    }

    let effectAlive = true;
    let triggeredInEffect = false;

    const interval = window.setInterval(() => {
      if (!effectAlive || triggeredInEffect) return;
      const video = videoRef.current;
      const thumbCanvas = thumbCanvasRef.current;
      if (!video || !thumbCanvas || video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) {
        return;
      }

      const ctx = thumbCanvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return;

      ctx.drawImage(video, 0, 0, STILLNESS_THUMB_WIDTH, STILLNESS_THUMB_HEIGHT);
      const rgba = ctx.getImageData(0, 0, STILLNESS_THUMB_WIDTH, STILLNESS_THUMB_HEIGHT).data;
      const gray = extractGrayscaleLuma(rgba);

      // Ignore dark/uninitialized video frames
      let lumaSum = 0;
      for (let i = 0; i < gray.length; i++) lumaSum += gray[i];
      if (lumaSum / gray.length < 4) {
        return;
      }

      const now = Date.now();
      const prevGray = prevGrayRef.current;
      const frameDelta = prevGray ? computeExposureCompensatedFrameDelta(prevGray, gray) : 1;
      prevGrayRef.current = gray;

      const refDelta = failedThumbRef.current
        ? computeExposureCompensatedFrameDelta(failedThumbRef.current, gray)
        : 0;

      const step = stepAutoScanStillness({
        state: {
          steadySinceMs: steadySinceRef.current,
          jitterTicks: jitterTicksRef.current,
          needsReposition: needsRepositionRef.current,
          autoScanPaused: autoScanPausedRef.current,
          failedScanCount: failedScanCountRef.current,
        },
        nowMs: now,
        frameDelta,
        refDelta,
        cooldownUntilMs: cooldownUntilRef.current,
        lastFailedAtMs: lastFailedAtRef.current,
        handPresent: isFreshHandPresent(controllerRef.current.lastObservation),
        stillDeltaThreshold: STILL_DELTA_THRESHOLD,
        jitterGraceDeltaThreshold: JITTER_GRACE_DELTA_THRESHOLD,
        stillnessHoldMs: STILLNESS_HOLD_MS,
        repositionFrameDelta: REPOSITION_FRAME_DELTA,
        repositionRefDelta: REPOSITION_REF_DELTA,
        maxRepositionWaitMs: MAX_REPOSITION_WAIT_MS,
      });

      steadySinceRef.current = step.nextState.steadySinceMs;
      jitterTicksRef.current = step.nextState.jitterTicks;

      if (needsRepositionRef.current !== step.nextState.needsReposition) {
        needsRepositionRef.current = step.nextState.needsReposition;
        setNeedsReposition(step.nextState.needsReposition);
      }
      if (autoScanPausedRef.current !== step.nextState.autoScanPaused) {
        autoScanPausedRef.current = step.nextState.autoScanPaused;
        setAutoScanPaused(step.nextState.autoScanPaused);
      }
      if (failedScanCountRef.current !== step.nextState.failedScanCount) {
        failedScanCountRef.current = step.nextState.failedScanCount;
        setFailedScanCount(step.nextState.failedScanCount);
      }
      if (step.rearmedFromPause) {
        failedThumbRef.current = null;
        lastFailedAtRef.current = 0;
        cooldownUntilRef.current = 0;
      }

      setStillnessProgress(step.progress);

      if (step.shouldTriggerScan) {
        triggeredInEffect = true;
        lastScanThumbRef.current = gray;
        controllerRef.current.clearAiVisionError();
        void Promise.resolve(controllerRef.current.aiCalibrateBoard()).finally(() => {
          if (!effectAlive) return;
          // Recover cleanly if aiCalibrateBoard returned early without toggling aiVisionBusy
          triggeredInEffect = false;
          cooldownUntilRef.current = Math.max(cooldownUntilRef.current, Date.now() + 1000);
        });
      }
    }, STILLNESS_POLL_MS);

    return () => {
      effectAlive = false;
      window.clearInterval(interval);
    };
  }, [
    controller.aiVisionBusy,
    controller.cameraActive,
    controller.isBoardCalibrated,
    lockStage,
    manualAdjust,
    showCollapsedReadyBar,
  ]);

  // Track failed calibration attempts for smart cooldown + max auto-retry cap
  useEffect(() => {
    const prevBusy = prevBusyRef.current;
    prevBusyRef.current = controller.aiVisionBusy;

    if (prevBusy !== 'calibrate' && controller.aiVisionBusy === 'calibrate') {
      calibrationStartedAtRef.current = Date.now();
      return;
    }

    if (prevBusy === 'calibrate' && controller.aiVisionBusy === null) {
      const res = controller.aiVisionLastResult;
      const isFreshResult = Boolean(res && res.timestamp >= calibrationStartedAtRef.current - 50);
      const succeeded = Boolean(
        isFreshResult &&
          res?.boardVisible &&
          !res.handPresent &&
          controller.isBoardCalibrated &&
          !controller.aiVisionError
      );

      if (!succeeded) {
        const now = Date.now();
        steadySinceRef.current = null;
        jitterTicksRef.current = 0;
        setStillnessProgress(0);

        // If calibration failed only because a hand passed over the board while adjusting,
        // wait briefly for the hand to clear without burning retries or requiring camera movement.
        if (isFreshResult && res?.handPresent) {
          cooldownUntilRef.current = now + HAND_RETRY_COOLDOWN_MS;
          return;
        }

        const nextFails = failedScanCountRef.current + 1;
        failedScanCountRef.current = nextFails;
        setFailedScanCount(nextFails);
        lastFailedAtRef.current = now;
        cooldownUntilRef.current = now + RETRY_COOLDOWN_MS;
        failedThumbRef.current = lastScanThumbRef.current ?? prevGrayRef.current;
        needsRepositionRef.current = true;
        setNeedsReposition(true);
        if (nextFails >= MAX_AUTO_SCAN_FAILURES) {
          autoScanPausedRef.current = true;
          setAutoScanPaused(true);
        }
      }
    }
  }, [
    controller.aiVisionBusy,
    controller.aiVisionError,
    controller.aiVisionLastResult,
    controller.isBoardCalibrated,
  ]);

  // Trigger 2-stage Lock-On Celebration -> Interceptable Auto-Advance on fresh calibration success
  useEffect(() => {
    const res = controller.aiVisionLastResult;
    if (!res) return;
    if (res.timestamp <= lastHandledCalibrationTsRef.current) return;
    if (res.trigger === 'periodic') {
      lastHandledCalibrationTsRef.current = res.timestamp;
      return;
    }
    if (res.mode !== 'calibrate' && res.mode !== 'calibrate_and_sync') return;
    if (!res.boardVisible || res.handPresent || !controller.isBoardCalibrated) return;

    lastHandledCalibrationTsRef.current = res.timestamp;

    // If user is manually dragging corners or camera stopped, skip celebration
    if (manualAdjust || !controller.cameraActive || showCollapsedReadyBar) {
      return;
    }

    resetAutoScanTracking(true);
    cancelLockCelebration();

    const latestCorners = controllerRef.current.corners;
    const targetCorners: BoardCorners = [
      [...latestCorners[0]],
      [...latestCorners[1]],
      [...latestCorners[2]],
      [...latestCorners[3]],
    ];
    setLockOrientation(controllerRef.current.boardOrientation);

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const enterConfirmedStage = () => {
      setLockStage('confirmed');
      paintOverlayGrid(targetCorners, {
        accentColor: LOCK_EMERALD,
        glowIntensity: 0.92,
      });

      // Play warm ascending lock-on chime & subtle haptic tap
      controllerRef.current.playBoardLockedChime?.();
      try {
        if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
          navigator.vibrate(35);
        }
      } catch {
        // Ignore unsupported haptics
      }

      lockTimerRef.current = window.setTimeout(() => {
        lockTimerRef.current = null;
        setLockStage('idle');
        if (!alwaysExpandedRef.current) {
          setCollapsed(true);
        }
        onAutoLockedRef.current?.();
        if (alwaysExpandedRef.current) {
          onDoneRef.current?.();
        }
      }, LOCK_CONFIRM_HOLD_MS);
    };

    if (prefersReducedMotion || typeof requestAnimationFrame !== 'function') {
      enterConfirmedStage();
      return;
    }

    setLockStage('springing');
    const startQuad = alignQuadRotationForInterpolation(VIEWFINDER_QUAD, targetCorners);
    const startTs = performance.now();

    const step = (now: number) => {
      const progress = Math.min(1, (now - startTs) / LOCK_SPRING_MS);
      const currentQuad = interpolateCorners(startQuad, targetCorners, progress);
      paintOverlayGrid(currentQuad, {
        accentColor: LOCK_EMERALD,
        glowIntensity: 0.35 + 0.65 * progress,
      });

      if (progress < 1) {
        lockRafRef.current = requestAnimationFrame(step);
      } else {
        lockRafRef.current = null;
        enterConfirmedStage();
      }
    };

    lockRafRef.current = requestAnimationFrame(step);
  }, [
    cancelLockCelebration,
    controller.aiVisionLastResult,
    controller.cameraActive,
    controller.isBoardCalibrated,
    manualAdjust,
    paintOverlayGrid,
    resetAutoScanTracking,
    setCollapsed,
    showCollapsedReadyBar,
  ]);

  const activeVideoRect = videoDims
    ? computeContainedVideoRect(stageDims.w, stageDims.h, videoDims.w, videoDims.h)
    : { offsetX: 0, offsetY: 0, width: stageDims.w, height: stageDims.h };

  const updateCornerFromPointer = (idx: number, clientX: number, clientY: number) => {
    const stage = stageRef.current;
    if (!stage) return;
    const rect = stage.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const vr = videoDims
      ? computeContainedVideoRect(rect.width, rect.height, videoDims.w, videoDims.h)
      : { offsetX: 0, offsetY: 0, width: rect.width, height: rect.height };

    const nx = clampNormalized((clientX - rect.left - vr.offsetX) / vr.width);
    const ny = clampNormalized((clientY - rect.top - vr.offsetY) / vr.height);
    const next: BoardCorners = [
      controller.corners[0],
      controller.corners[1],
      controller.corners[2],
      controller.corners[3],
    ];
    next[idx] = [nx, ny] as NormalizedPoint;
    controller.setCorners(next);
  };

  // Collapsed green "Board Locked" ready bar once Step 1 is done
  if (showCollapsedReadyBar) {
    return (
      <div className="flow-ready-bar is-ready">
        <div className="flow-ready-left">
          <div className="ready-board-badge" aria-hidden="true">
            <span className="ready-board-mini-grid">
              {Array.from({ length: 16 }).map((_, idx) => (
                <span
                  key={idx}
                  className={
                    (Math.floor(idx / 4) + (idx % 4)) % 2 === 0
                      ? 'mini-sq-light'
                      : 'mini-sq-dark'
                  }
                />
              ))}
            </span>
            <span className="ready-board-dot" />
          </div>
          <div>
            <strong>Board Locked</strong>
            <span className="muted-sm">
              {controller.boardOrientation === 'white' ? 'White' : 'Black'} facing you
            </span>
          </div>
        </div>
        <div className="btn-row">
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setCollapsed(false)}
          >
            Adjust
          </button>
        </div>
      </div>
    );
  }

  const handleManualScan = async () => {
    cancelLockCelebration();
    setManualAdjust(false);
    setCollapsed(false);
    resetAutoScanTracking(true);
    controller.clearAiVisionError();
    lastScanThumbRef.current = prevGrayRef.current;
    await controller.aiCalibrateBoard();
  };

  const handleStopCamera = () => {
    userStoppedCameraInSession = true;
    cancelLockCelebration();
    resetAutoScanTracking(true);
    onCancelPendingAutoStart?.();
    controller.stopCamera();
  };

  const handleStartCamera = () => {
    userStoppedCameraInSession = false;
    resetAutoScanTracking(true);
    if (!controller.audioUnlocked) {
      void controller.unlockAudio();
    }
    void controller.startCamera();
  };

  const handleInterceptAdjust = () => {
    cancelLockCelebration();
    setManualAdjust(true);
  };

  const zoomPresets = buildZoomPresets(controller.cameraZoom);
  const ultraWideDevice = findUltraWideCameraDevice(controller.cameraDevices);
  const showUltraWideLensBtn =
    Boolean(ultraWideDevice) &&
    (!controller.cameraZoom.supported || controller.cameraZoom.min >= 0.95);
  const isUsingUltraWide =
    Boolean(ultraWideDevice) && controller.selectedDeviceId === ultraWideDevice?.deviceId;

  const stepZoom = (delta: number) => {
    const z = controller.cameraZoom;
    if (!z.supported) return;
    const step = Math.max(0.1, z.step);
    resetAutoScanTracking(true);
    void controller.setCameraZoom(Number((z.value + delta * step).toFixed(2)));
  };

  const showNeuralStatus =
    (controller.engineId === 'hybrid-neural' || controller.engineId === 'neural-wasm') &&
    (controller.neuralProgress.stage === 'checking-cache' ||
      controller.neuralProgress.stage === 'downloading' ||
      controller.neuralProgress.stage === 'loading-wasm' ||
      controller.neuralProgress.stage === 'compiling' ||
      controller.neuralProgress.stage === 'error');

  const isScanning = controller.aiVisionBusy === 'calibrate';
  const showViewfinder =
    controller.cameraActive &&
    !controller.isBoardCalibrated &&
    !manualAdjust &&
    lockStage === 'idle';
  const isLocking = lockStage !== 'idle';
  const handPresentNow = isFreshHandPresent(controller.lastObservation);

  // Suppress noisy red error banners for routine framing hints (already shown as gentle amber pill)
  const isFramingHintError =
    !controller.isBoardCalibrated &&
    Boolean(controller.aiVisionLastResult) &&
    (!controller.aiVisionLastResult!.boardVisible ||
      controller.aiVisionLastResult!.handPresent) &&
    controller.aiVisionError !== null &&
    (controller.aiVisionLastResult!.issues.includes(controller.aiVisionError) ||
      /not clearly visible|hand detected/i.test(controller.aiVisionError));

  const showLightingTip =
    controller.cameraActive &&
    !manualAdjust &&
    lockStage === 'idle' &&
    Boolean(controller.lightingDiagnostics) &&
    (controller.lightingDiagnostics!.status === 'poor' ||
      controller.lightingDiagnostics!.status === 'warning');

  const viewfinderRectStyle = videoDims
    ? {
        left: `${((activeVideoRect.offsetX + activeVideoRect.width * 0.08) / stageDims.w) * 100}%`,
        top: `${((activeVideoRect.offsetY + activeVideoRect.height * 0.08) / stageDims.h) * 100}%`,
        width: `${((activeVideoRect.width * 0.84) / stageDims.w) * 100}%`,
        height: `${((activeVideoRect.height * 0.84) / stageDims.h) * 100}%`,
      }
    : undefined;

  const ContainerTag = alwaysExpanded ? 'div' : 'section';
  const containerClassName = alwaysExpanded ? 'stack-sm' : 'panel flow-card stack-sm';

  return (
    <ContainerTag className={containerClassName}>
      {!alwaysExpanded && (
        <div className="panel-header">
          <div className="panel-title-row">
            <span className="step-num">1</span>
            <h3>Point Camera at Board</h3>
          </div>
          <div className="btn-row">
            {controller.cameraActive && (
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={handleStopCamera}
                title="Turn off camera"
              >
                <CameraOff size={14} /> Stop
              </button>
            )}
            {controller.cameraActive &&
              controller.isBoardCalibrated &&
              !manualAdjust &&
              lockStage === 'idle' && (
                <button
                  type="button"
                  className="btn btn-emerald btn-sm"
                  onClick={() => {
                    setManualAdjust(false);
                    setCollapsed(true);
                    if (!isFreshHandPresent(controller.lastObservation)) {
                      controller.captureReferenceFrameNow();
                    }
                    if (pendingAutoStartLabel) {
                      onAutoLocked?.();
                    }
                  }}
                >
                  <CheckCircle2 size={14} /> Done
                </button>
              )}
          </div>
        </div>
      )}

      {pendingAutoStartLabel && (
        <div className="camera-autostart-banner" role="status">
          <div className="camera-autostart-text">
            <Sparkles size={14} className="text-cyan" />
            <span>{pendingAutoStartLabel}</span>
          </div>
          {onCancelPendingAutoStart && (
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={onCancelPendingAutoStart}
            >
              Cancel
            </button>
          )}
        </div>
      )}

      {showNeuralStatus && (
        <div className="subcard stack-xs">
          <div className="progress-meta-row">
            <span className="muted-sm">
              {controller.neuralProgress.stage === 'error'
                ? 'Offline board tracking active'
                : 'Preparing board tracker…'}
            </span>
            {controller.neuralProgress.stage === 'error' ? (
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => void controller.retryNeuralDownload()}
              >
                <RefreshCw size={12} /> Retry
              </button>
            ) : (
              <span className="mono-sm">{Math.round(controller.neuralProgress.percent)}%</span>
            )}
          </div>
          {controller.neuralProgress.stage !== 'error' && (
            <div className="progress-track">
              <div
                className="progress-fill fill-emerald"
                style={{ width: `${Math.min(100, controller.neuralProgress.percent)}%` }}
              />
            </div>
          )}
        </div>
      )}

      {controller.cameraError && (
        <div className="inline-alert alert-rose">{controller.cameraError}</div>
      )}

      {controller.aiVisionError && !isFramingHintError && (
        <div className="inline-alert alert-rose">
          <span>{controller.aiVisionError}</span>
          <button
            type="button"
            className="icon-btn"
            onClick={controller.clearAiVisionError}
            aria-label="Dismiss error"
          >
            <X size={14} />
          </button>
        </div>
      )}

      {/* Camera Viewport — matches live camera aspect ratio cleanly with 1:1 overlay mapping */}
      <div
        ref={stageRef}
        className={`camera-stage camera-stage-compact${
          !controller.cameraActive ? ' is-empty' : ''
        }${isLocking ? ' is-locking' : ''}`}
        style={videoDims ? { aspectRatio: `${videoDims.w} / ${videoDims.h}` } : undefined}
        onPointerMove={(e) => {
          if (draggingIdx === null) return;
          e.preventDefault();
          updateCornerFromPointer(draggingIdx, e.clientX, e.clientY);
        }}
        onPointerUp={() => setDraggingIdx(null)}
        onPointerCancel={() => setDraggingIdx(null)}
      >
        <video ref={videoRef} className="camera-video" autoPlay playsInline muted />

        {!controller.cameraActive && (
          <div className="camera-placeholder">
            <Camera size={34} className="text-cyan" />
            <strong>Position your phone facing the chessboard</strong>
            <span>Keep all 4 board corners visible in frame.</span>
            <button
              type="button"
              className="btn btn-primary btn-lg"
              onClick={handleStartCamera}
            >
              <Camera size={17} /> Turn On Camera
            </button>
            <span className="camera-placeholder-hint">
              Keep phone &amp; board still once locked — recalibrate if either moves.
            </span>
          </div>
        )}

        <canvas ref={overlayCanvasRef} className="camera-overlay-canvas" />

        {/* Translucent Viewfinder Brackets & Live Status Pill while uncalibrated */}
        {showViewfinder && (
          <>
            <div
              className={`vf-overlay${isScanning ? ' is-scanning' : ''}${
                stillnessProgress > 0.35 ? ' is-steady' : ''
              }`}
              style={viewfinderRectStyle}
              aria-hidden="true"
            >
              <span className="vf-bracket vf-tl" />
              <span className="vf-bracket vf-tr" />
              <span className="vf-bracket vf-bl" />
              <span className="vf-bracket vf-br" />
            </div>

            {isScanning && <div className="scan-line-sweep" aria-hidden="true" />}

            <div
              className={`camera-hud-pill${
                isScanning
                  ? ' is-scanning'
                  : autoScanPaused || needsReposition || handPresentNow
                    ? ' is-amber'
                    : ''
              }`}
              role="status"
            >
              {isScanning ? (
                <span>Finding board…</span>
              ) : autoScanPaused ? (
                <div className="camera-hud-pill-row">
                  <span>Show all 4 board corners to lock on</span>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => void handleManualScan()}
                  >
                    Tap to Scan
                  </button>
                </div>
              ) : needsReposition ? (
                <div className="camera-hud-pill-row">
                  <span>Show all 4 board corners to lock on</span>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => void handleManualScan()}
                  >
                    Scan Again
                  </button>
                </div>
              ) : handPresentNow ? (
                <span>Move hand away from board…</span>
              ) : (
                <>
                  <span>Point at your chessboard — hold steady…</span>
                  <div className="vf-stillness-track" aria-hidden="true">
                    <div
                      className="vf-stillness-fill"
                      style={{ width: `${Math.round(stillnessProgress * 100)}%` }}
                    />
                  </div>
                </>
              )}
            </div>
          </>
        )}

        {/* Scan-line sweep also displays when re-aligning an already calibrated board */}
        {controller.cameraActive && controller.isBoardCalibrated && isScanning && (
          <>
            <div className="scan-line-sweep" aria-hidden="true" />
            <div className="camera-hud-pill is-scanning" role="status">
              <span>Finding board…</span>
            </div>
          </>
        )}

        {/* Lock-On Celebration Overlay with Interceptable Adjust Button */}
        {isLocking && (
          <div className="camera-lock-overlay" role="status">
            {lockStage === 'confirmed' && (
              <div className="camera-lock-badge">
                <CheckCircle2 size={16} />
                <span>
                  Board Locked · {lockOrientation === 'white' ? 'White' : 'Black'} at bottom
                </span>
              </div>
            )}
            <button
              type="button"
              className="camera-lock-adjust-btn"
              onClick={handleInterceptAdjust}
            >
              <Move size={13} /> Adjust
            </button>
          </div>
        )}

        {/* 1-tap side compass pill in top-right corner when camera is active */}
        {controller.cameraActive && !manualAdjust && !isLocking && (
          <button
            type="button"
            className="camera-compass-pill"
            onClick={controller.flipBoardOrientation}
            title="Switch which side of the board is nearest to you"
          >
            <RotateCw size={12} />{' '}
            {controller.boardOrientation === 'white' ? 'White Near' : 'Black Near'}
          </button>
        )}

        {/* Draggable corner handles ONLY shown when user taps "Adjust" */}
        {controller.cameraActive &&
          manualAdjust &&
          controller.corners.map(([nx, ny], idx) => {
            const leftPct =
              ((activeVideoRect.offsetX + nx * activeVideoRect.width) / stageDims.w) * 100;
            const topPct =
              ((activeVideoRect.offsetY + ny * activeVideoRect.height) / stageDims.h) * 100;
            return (
              <button
                key={CORNER_LABELS[idx]}
                type="button"
                className={`corner-handle ${draggingIdx === idx ? 'is-dragging' : ''}`}
                style={{
                  left: `${leftPct}%`,
                  top: `${topPct}%`,
                  borderColor: CORNER_COLORS[idx],
                }}
                aria-label={`Drag corner ${CORNER_LABELS[idx]}`}
                onPointerDown={(e) => {
                  e.preventDefault();
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setDraggingIdx(idx);
                }}
              >
                <span className="corner-tag" style={{ backgroundColor: CORNER_COLORS[idx] }}>
                  {CORNER_LABELS[idx]}
                </span>
              </button>
            );
          })}
      </div>

      {/* Subtle automatic lighting tip — ONLY rendered for warning/poor lighting */}
      {showLightingTip && controller.lightingDiagnostics && (
        <div className="camera-lighting-tip" role="status">
          <Sun size={13} />
          <span>{controller.lightingDiagnostics.tip}</span>
        </div>
      )}

      {/* Camera Action Controls when active */}
      {controller.cameraActive && (
        <div className="stack-xs">
          {!manualAdjust ? (
            <>
              {(autoScanPaused || controller.isBoardCalibrated) && !isLocking && (
                <button
                  type="button"
                  className={`btn ${autoScanPaused ? 'btn-primary' : 'btn-secondary'} full-width`}
                  disabled={controller.aiVisionBusy !== null}
                  onClick={() => void handleManualScan()}
                >
                  {autoScanPaused ? <ScanLine size={16} /> : <Sparkles size={16} />}
                  {isScanning
                    ? 'Finding board…'
                    : autoScanPaused
                      ? 'Tap to Scan Board'
                      : 'Re-Align Board'}
                </button>
              )}

              <div className="flow-secondary-row">
                {!controller.isBoardCalibrated && !autoScanPaused && !isLocking && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    disabled={controller.aiVisionBusy !== null}
                    onClick={() => void handleManualScan()}
                  >
                    <ScanLine size={14} /> {failedScanCount > 0 ? 'Scan Again' : 'Scan Now'}
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => {
                    resetAutoScanTracking(true);
                    void controller.switchCameraFacing();
                  }}
                >
                  <SwitchCamera size={14} />{' '}
                  {controller.cameraFacingMode === 'environment' ? 'Rear Camera' : 'Front Camera'}
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => {
                    cancelLockCelebration();
                    setManualAdjust(true);
                  }}
                >
                  <Move size={14} /> Adjust Corners
                </button>
                {controller.isBoardCalibrated && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={controller.flipBoardOrientation}
                  >
                    <RotateCw size={14} />{' '}
                    {controller.boardOrientation === 'white' ? 'White Bottom' : 'Black Bottom'}
                  </button>
                )}
                {alwaysExpanded && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={handleStopCamera}
                    title="Turn off camera"
                  >
                    <CameraOff size={14} /> Stop
                  </button>
                )}
              </div>

              {/* Optical / Digital Zoom & Ultra-Wide (0.5x / 0.7x) Controls */}
              {(controller.cameraZoom.supported || showUltraWideLensBtn) && (
                <div className="zoom-bar" aria-label="Camera zoom controls">
                  {showUltraWideLensBtn && ultraWideDevice && (
                    <button
                      type="button"
                      className={`chip-btn ${isUsingUltraWide ? 'active' : ''}`}
                      onClick={() => {
                        resetAutoScanTracking(true);
                        void (isUsingUltraWide
                          ? controller.startCamera({ deviceId: null, facingMode: 'environment' })
                          : controller.selectCameraDevice(ultraWideDevice.deviceId));
                      }}
                    >
                      0.5× Wide
                    </button>
                  )}

                  {controller.cameraZoom.supported && (
                    <>
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label="Zoom out"
                        disabled={controller.cameraZoom.value <= controller.cameraZoom.min + 0.01}
                        onClick={() => stepZoom(-2)}
                      >
                        <ZoomOut size={15} />
                      </button>

                      {zoomPresets.map((preset) => {
                        const active = Math.abs(controller.cameraZoom.value - preset) < 0.08;
                        return (
                          <button
                            key={preset}
                            type="button"
                            className={`chip-btn ${active ? 'active' : ''}`}
                            onClick={() => {
                              resetAutoScanTracking(true);
                              void controller.setCameraZoom(preset);
                            }}
                          >
                            {preset}×
                          </button>
                        );
                      })}

                      <button
                        type="button"
                        className="icon-btn"
                        aria-label="Zoom in"
                        disabled={controller.cameraZoom.value >= controller.cameraZoom.max - 0.01}
                        onClick={() => stepZoom(2)}
                      >
                        <ZoomIn size={15} />
                      </button>

                      <span className="mono-sm">{controller.cameraZoom.value.toFixed(1)}×</span>
                    </>
                  )}
                </div>
              )}
            </>
          ) : (
            <div className="stack-xs">
              <div className="muted-sm">
                Drag <strong>a8, h8, h1, a1</strong> onto the 4 outer corners of the 8×8 squares.
              </div>
              <div className="btn-row">
                <button
                  type="button"
                  className="btn btn-emerald btn-sm"
                  onClick={() => {
                    controller.confirmManualCalibration();
                    setManualAdjust(false);
                    if (!alwaysExpanded) {
                      setCollapsed(true);
                    }
                    onAutoLocked?.();
                    if (alwaysExpanded) {
                      onDone?.();
                    }
                  }}
                >
                  <CheckCircle2 size={14} /> Save Alignment
                </button>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={controller.flipBoardOrientation}
                >
                  <RotateCw size={14} /> Flip Side
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => controller.setCorners(DEFAULT_BOARD_CORNERS)}
                >
                  <RefreshCw size={14} /> Reset
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => {
                    setManualAdjust(false);
                    if (controller.isBoardCalibrated) {
                      onCancelPendingAutoStart?.();
                    }
                  }}
                >
                  Cancel
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </ContainerTag>
  );
}
