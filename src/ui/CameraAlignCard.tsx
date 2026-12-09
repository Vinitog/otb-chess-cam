import { useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  CheckCircle2,
  Move,
  RefreshCw,
  RotateCw,
  Sparkles,
  SwitchCamera,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type { BoardCorners, NormalizedPoint } from '../types/index.ts';
import {
  CORNER_LABELS,
  DEFAULT_BOARD_CORNERS,
  buildZoomPresets,
  clampNormalized,
  computeContainedVideoRect,
  drawPerspectiveGridOverlay,
  findUltraWideCameraDevice,
} from './cameraUtils.ts';
import type { OtbGameController } from './useOtbGameController.ts';

interface CameraAlignCardProps {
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
}

const CORNER_COLORS = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24'] as const;

export function CameraAlignCard({
  controller,
  alwaysExpanded = false,
  onDone,
  manualAdjust: controlledManualAdjust,
  onManualAdjustChange,
  collapsed: controlledCollapsed,
  onCollapsedChange,
}: CameraAlignCardProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);

  const [uncontrolledManualAdjust, setUncontrolledManualAdjust] = useState<boolean>(false);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const [uncontrolledCollapsed, setUncontrolledCollapsed] = useState<boolean>(false);
  const [videoDims, setVideoDims] = useState<{ w: number; h: number } | null>(null);
  const [stageDims, setStageDims] = useState<{ w: number; h: number }>({ w: 400, h: 300 });

  const manualAdjust = controlledManualAdjust ?? uncontrolledManualAdjust;
  const setManualAdjust = (next: boolean) => {
    setUncontrolledManualAdjust(next);
    onManualAdjustChange?.(next);
  };

  const collapsed = controlledCollapsed ?? uncontrolledCollapsed;
  const setCollapsed = (next: boolean) => {
    setUncontrolledCollapsed(next);
    onCollapsedChange?.(next);
  };

  const isSimulated = controller.engineId === 'simulated';
  const showCollapsedReadyBar =
    !alwaysExpanded &&
    collapsed &&
    !manualAdjust &&
    controller.cameraActive &&
    controller.isBoardCalibrated &&
    !controller.aiVisionError;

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

  // Draw 8x8 perspective grid overlay aligned 1:1 with the contained video rectangle
  useEffect(() => {
    if (showCollapsedReadyBar) return;
    const canvas = overlayCanvasRef.current;
    const stage = stageRef.current;
    if (!canvas || !stage) return;

    const shouldDrawGrid = controller.isBoardCalibrated || manualAdjust;

    const renderOverlay = () => {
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
      if (!shouldDrawGrid) {
        ctx.clearRect(0, 0, w, h);
        return;
      }
      const videoRect = videoDims
        ? computeContainedVideoRect(w, h, videoDims.w, videoDims.h)
        : null;
      drawPerspectiveGridOverlay(ctx, w, h, controller.corners, {
        showHeatmap: false,
        videoRect,
      });
    };

    renderOverlay();
    const observer =
      typeof ResizeObserver !== 'undefined' ? new ResizeObserver(renderOverlay) : null;
    observer?.observe(stage);
    return () => observer?.disconnect();
  }, [controller.corners, controller.isBoardCalibrated, manualAdjust, showCollapsedReadyBar, videoDims]);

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

  // Simulator mode slim bar
  if (isSimulated && !alwaysExpanded) {
    return (
      <div className="flow-ready-bar is-sim">
        <div className="flow-ready-left">
          <Sparkles size={16} className="text-cyan" />
          <div>
            <strong>Simulator Mode</strong>
            <span className="muted-sm">Testing without a physical camera</span>
          </div>
        </div>
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          onClick={() => void controller.selectVisionEngine('hybrid-neural')}
        >
          Use Camera
        </button>
      </div>
    );
  }

  // Collapsed green "Board Aligned" bar once Step 1 is done
  if (showCollapsedReadyBar) {
    return (
      <div className="flow-ready-bar is-ready">
        <div className="flow-ready-left">
          <CheckCircle2 size={18} className="text-emerald" />
          <div>
            <strong>Board Aligned</strong>
            <span className="muted-sm">
              {controller.boardOrientation === 'white' ? 'White' : 'Black'} at bottom
              {controller.aiVisionLastResult?.boardVisible
                ? ` · ${Math.round(controller.aiVisionLastResult.confidence * 100)}%`
                : ''}
            </span>
          </div>
        </div>
        <div className="btn-row">
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => setCollapsed(false)}
          >
            Preview / Adjust
          </button>
        </div>
      </div>
    );
  }

  const handleAutoAlign = async () => {
    setManualAdjust(false);
    setCollapsed(false);
    await controller.aiCalibrateBoard();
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
    void controller.setCameraZoom(Number((z.value + delta * step).toFixed(2)));
  };

  const showNeuralStatus =
    (controller.engineId === 'hybrid-neural' || controller.engineId === 'neural-wasm') &&
    (controller.neuralProgress.stage === 'checking-cache' ||
      controller.neuralProgress.stage === 'downloading' ||
      controller.neuralProgress.stage === 'loading-wasm' ||
      controller.neuralProgress.stage === 'compiling' ||
      controller.neuralProgress.stage === 'error');

  return (
    <section className="panel flow-card stack-sm">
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
              onClick={controller.stopCamera}
              title="Turn off camera"
            >
              <CameraOff size={14} /> Stop
            </button>
          )}
          {!alwaysExpanded && controller.isBoardCalibrated && (
            <button
              type="button"
              className="btn btn-emerald btn-sm"
              onClick={() => {
                setManualAdjust(false);
                setCollapsed(true);
                controller.captureReferenceFrameNow();
              }}
            >
              <CheckCircle2 size={14} /> Looks Good
            </button>
          )}
        </div>
      </div>

      {showNeuralStatus && (
        <div className="subcard stack-xs">
          <div className="progress-meta-row">
            <span className="muted-sm">
              {controller.neuralProgress.stage === 'error'
                ? `MobileNetV4 v5 offline (${controller.neuralProgress.message}) — Classical Diff active`
                : controller.neuralProgress.message}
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

      {controller.aiVisionError && (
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
        className="camera-stage camera-stage-compact"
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
              onClick={() => void controller.startCamera()}
            >
              <Camera size={17} /> Turn On Camera
            </button>
            {!alwaysExpanded && (
              <button
                type="button"
                className="text-link-btn"
                onClick={() => void controller.selectVisionEngine('simulated')}
              >
                No board handy? Try Simulator instead
              </button>
            )}
          </div>
        )}

        <canvas ref={overlayCanvasRef} className="camera-overlay-canvas" />

        {/* Draggable corner handles ONLY shown when user taps "Adjust" */}
        {controller.cameraActive &&
          manualAdjust &&
          controller.corners.map(([nx, ny], idx) => {
            const leftPct = ((activeVideoRect.offsetX + nx * activeVideoRect.width) / stageDims.w) * 100;
            const topPct = ((activeVideoRect.offsetY + ny * activeVideoRect.height) / stageDims.h) * 100;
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

      {/* Primary Action Row when camera is active */}
      {controller.cameraActive && (
        <div className="stack-xs">
          {!manualAdjust ? (
            <>
              <button
                type="button"
                className="btn btn-primary btn-lg full-width"
                disabled={controller.aiVisionBusy !== null}
                onClick={() => void handleAutoAlign()}
              >
                <Sparkles size={17} />
                {controller.aiVisionBusy === 'calibrate'
                  ? 'Aligning Board with AI...'
                  : controller.isBoardCalibrated
                    ? 'Re-Align Board with AI'
                    : 'Auto-Align Board'}
              </button>

              <div className="flow-secondary-row">
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => void controller.switchCameraFacing()}
                >
                  <SwitchCamera size={14} />{' '}
                  {controller.cameraFacingMode === 'environment' ? 'Rear Lens' : 'Front Lens'}
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => setManualAdjust(true)}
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
              </div>

              {/* Optical / Digital Zoom & Ultra-Wide (0.5x / 0.7x) Controls */}
              {(controller.cameraZoom.supported || showUltraWideLensBtn) && (
                <div className="zoom-bar" aria-label="Camera zoom controls">
                  {showUltraWideLensBtn && ultraWideDevice && (
                    <button
                      type="button"
                      className={`chip-btn ${isUsingUltraWide ? 'active' : ''}`}
                      onClick={() =>
                        void (isUsingUltraWide
                          ? controller.startCamera({ deviceId: null, facingMode: 'environment' })
                          : controller.selectCameraDevice(ultraWideDevice.deviceId))
                      }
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
                            onClick={() => void controller.setCameraZoom(preset)}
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
                    setCollapsed(true);
                    onDone?.();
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
                  onClick={() => setManualAdjust(false)}
                >
                  Cancel
                </button>
              </div>
            </div>
          )}

          {/* Concise AI alignment confirmation */}
          {controller.aiVisionLastResult && !manualAdjust && (
            <div
              className={`inline-alert ${
                controller.aiVisionLastResult.issues.length > 0 ||
                !controller.aiVisionLastResult.boardVisible
                  ? 'alert-amber'
                  : 'alert-emerald'
              }`}
            >
              <div>
                <strong>
                  {controller.aiVisionLastResult.boardVisible
                    ? `Board aligned (${controller.aiVisionLastResult.orientation === 'white' ? 'White' : 'Black'} at bottom)`
                    : 'Board not clearly visible'}
                </strong>
                {controller.aiVisionLastResult.issues.length > 0 && (
                  <div className="muted-sm">{controller.aiVisionLastResult.issues.join(' · ')}</div>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
