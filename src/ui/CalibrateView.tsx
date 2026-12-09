import { useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  CheckCircle2,
  Crosshair,
  Grid3x3,
  RefreshCw,
  RotateCw,
  Scan,
  Sparkles,
  Sun,
  SwitchCamera,
  X,
} from 'lucide-react';
import type { BoardCorners, NormalizedPoint } from '../types/index.ts';
import type { PeriodicSyncIntervalSec } from '../cv/index.ts';
import { indexToSquare } from '../core/legalMoveTracker.ts';
import {
  CORNER_LABELS,
  DEFAULT_BOARD_CORNERS,
  clampNormalized,
  drawPerspectiveGridOverlay,
} from './cameraUtils.ts';
import type { OtbGameController } from './useOtbGameController.ts';

interface CalibrateViewProps {
  controller: OtbGameController;
  onDoneCalibrating: () => void;
}

const CORNER_COLORS = ['#38bdf8', '#a78bfa', '#34d399', '#fbbf24'] as const;

export function CalibrateView({ controller, onDoneCalibrating }: CalibrateViewProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);

  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const [showHeatmap, setShowHeatmap] = useState<boolean>(true);
  const [refCapturedFlash, setRefCapturedFlash] = useState<boolean>(false);

  // Attach controller's live MediaStream to the visible <video> element
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    if (controller.cameraStream) {
      video.srcObject = controller.cameraStream;
      void video.play().catch(() => {
        // Ignore autoplay promise rejection if muted already handled
      });
    } else {
      video.srcObject = null;
    }
  }, [controller.cameraStream]);

  // Continuously render 8x8 perspective grid + optional heatmap onto overlay canvas
  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    const stage = stageRef.current;
    if (!canvas || !stage) return;

    const renderOverlay = () => {
      const rect = stage.getBoundingClientRect();
      const w = Math.max(200, Math.round(rect.width));
      const h = Math.max(150, Math.round(rect.height));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      drawPerspectiveGridOverlay(ctx, w, h, controller.corners, {
        heatmap: controller.lastHeatmap?.values ?? null,
        heatmapMode: controller.lastHeatmap?.mode ?? 'diff',
        showHeatmap,
      });
    };

    renderOverlay();

    const observer =
      typeof ResizeObserver !== 'undefined' ? new ResizeObserver(renderOverlay) : null;
    observer?.observe(stage);
    return () => observer?.disconnect();
  }, [controller.corners, controller.lastHeatmap, showHeatmap]);

  // Run lighting diagnostics periodically when camera is active
  useEffect(() => {
    if (!controller.cameraActive) return;
    controller.runLightingDiagnostics();
    const id = window.setInterval(() => {
      controller.runLightingDiagnostics();
    }, 2500);
    return () => window.clearInterval(id);
  }, [controller.cameraActive, controller.runLightingDiagnostics]);

  // Pointer drag handlers for the 4 corner handles (mouse + touch)
  const updateCornerFromPointer = (idx: number, clientX: number, clientY: number) => {
    const stage = stageRef.current;
    if (!stage) return;
    const rect = stage.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const nx = clampNormalized((clientX - rect.left) / rect.width);
    const ny = clampNormalized((clientY - rect.top) / rect.height);
    const next: BoardCorners = [
      controller.corners[0],
      controller.corners[1],
      controller.corners[2],
      controller.corners[3],
    ];
    next[idx] = [nx, ny] as NormalizedPoint;
    controller.setCorners(next);
  };

  const handleCaptureReference = () => {
    controller.captureReferenceFrameNow();
    setRefCapturedFlash(true);
    setTimeout(() => setRefCapturedFlash(false), 1600);
  };

  const lighting = controller.lightingDiagnostics;

  return (
    <div className="calibrate-layout">
      {/* ==================== CAMERA STAGE + DRAGGABLE CORNERS ==================== */}
      <div className="calibrate-stage-col">
        <section className="panel">
          <div className="panel-header">
            <div className="panel-title-row">
              <Crosshair size={16} className="text-cyan" />
              <h3>4-Corner Perspective Calibration</h3>
            </div>
            <div className="btn-row">
              <span className="pill">
                Orientation: {controller.boardOrientation === 'white' ? 'White Bottom' : 'Black Bottom'}
              </span>
              {controller.cameraActive ? (
                <button
                  type="button"
                  className="btn btn-rose-outline btn-sm"
                  onClick={controller.stopCamera}
                >
                  <CameraOff size={14} /> Stop
                </button>
              ) : (
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => void controller.startCamera()}
                >
                  <Camera size={14} /> Start Camera
                </button>
              )}
            </div>
          </div>

          {controller.cameraError && (
            <div className="inline-alert alert-rose">{controller.cameraError}</div>
          )}
          {controller.engineError && (
            <div className="inline-alert alert-amber">{controller.engineError}</div>
          )}
          {controller.aiVisionError && (
            <div className="inline-alert alert-rose">
              <span>{controller.aiVisionError}</span>
              <button
                type="button"
                className="icon-btn"
                onClick={controller.clearAiVisionError}
                aria-label="Dismiss AI vision error"
              >
                <X size={14} />
              </button>
            </div>
          )}

          {/* Video + Perspective Grid Canvas + 4 Touch-Draggable Corner Handles */}
          <div
            ref={stageRef}
            className="camera-stage"
            onPointerMove={(e) => {
              if (draggingIdx === null) return;
              e.preventDefault();
              updateCornerFromPointer(draggingIdx, e.clientX, e.clientY);
            }}
            onPointerUp={() => setDraggingIdx(null)}
            onPointerCancel={() => setDraggingIdx(null)}
          >
            <video
              ref={videoRef}
              className="camera-video"
              autoPlay
              playsInline
              muted
            />

            {!controller.cameraActive && (
              <div className="camera-placeholder">
                <Camera size={36} className="text-muted" />
                <strong>Camera preview stopped</strong>
                <span>
                  Tap &quot;Start Camera&quot; to align the 4 board corners (a8, h8, h1, a1).
                  You can still drag the handles below to pre-position the grid.
                </span>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => void controller.startCamera()}
                >
                  <Camera size={16} /> Enable Camera (720p)
                </button>
              </div>
            )}

            <canvas ref={overlayCanvasRef} className="camera-overlay-canvas" />

            {/* Draggable 4-corner handles with >=44px touch target */}
            {controller.corners.map(([nx, ny], idx) => (
              <button
                key={CORNER_LABELS[idx]}
                type="button"
                className={`corner-handle ${draggingIdx === idx ? 'is-dragging' : ''}`}
                style={{
                  left: `${nx * 100}%`,
                  top: `${ny * 100}%`,
                  borderColor: CORNER_COLORS[idx],
                }}
                aria-label={`Drag corner ${CORNER_LABELS[idx]}`}
                onPointerDown={(e) => {
                  e.preventDefault();
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setDraggingIdx(idx);
                }}
              >
                <span
                  className="corner-tag"
                  style={{ backgroundColor: CORNER_COLORS[idx] }}
                >
                  {CORNER_LABELS[idx]}
                </span>
              </button>
            ))}
          </div>

          {/* Primary Calibration Toolbar */}
          <div className="calibrate-toolbar">
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void controller.switchCameraFacing()}
            >
              <SwitchCamera size={15} />{' '}
              {controller.cameraFacingMode === 'environment' ? 'Rear Lens' : 'Front Lens'}
            </button>

            <button
              type="button"
              className="btn btn-secondary"
              onClick={controller.flipBoardOrientation}
            >
              <RotateCw size={15} /> Flip Orientation
            </button>

            <button
              type="button"
              className="btn btn-primary"
              disabled={controller.aiVisionBusy !== null || !controller.cameraActive}
              onClick={() => void controller.aiCalibrateBoard()}
            >
              <Sparkles size={15} />{' '}
              {controller.aiVisionBusy === 'calibrate'
                ? 'AI Calibrating...'
                : 'AI Auto-Calibrate'}
            </button>

            <button
              type="button"
              className="btn btn-secondary"
              disabled={controller.autoDetectingCorners || !controller.cameraActive}
              onClick={() => void controller.autoDetectCorners()}
            >
              <Scan size={15} />{' '}
              {controller.autoDetectingCorners ? 'Detecting...' : 'Local Auto-Detect'}
            </button>

            <button
              type="button"
              className="btn btn-emerald"
              onClick={handleCaptureReference}
            >
              <CheckCircle2 size={15} />{' '}
              {refCapturedFlash ? 'Reference Captured!' : 'Capture Reference Frame'}
            </button>

            <button
              type="button"
              className="btn btn-ghost"
              onClick={() => controller.setCorners(DEFAULT_BOARD_CORNERS)}
            >
              <RefreshCw size={14} /> Reset Quad
            </button>
          </div>

          {/* Device selector when multiple lenses are available */}
          {controller.cameraDevices.length > 1 && (
            <div className="input-row">
              <label htmlFor="camera-device-select" className="field-label-inline">
                Camera Device
              </label>
              <select
                id="camera-device-select"
                className="select-input"
                value={controller.selectedDeviceId ?? ''}
                onChange={(e) => {
                  if (e.target.value) {
                    void controller.selectCameraDevice(e.target.value);
                  }
                }}
              >
                <option value="">Default ({controller.cameraFacingMode})</option>
                {controller.cameraDevices.map((dev) => (
                  <option key={dev.deviceId} value={dev.deviceId}>
                    {dev.label}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="row-between">
            <span className="muted-sm">
              Tip: Position <strong>a8</strong> (top-left) through <strong>a1</strong> (bottom-left)
              so the rank/file labels match your physical board.
            </span>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={onDoneCalibrating}
            >
              Back to Play
            </button>
          </div>
        </section>
      </div>

      {/* ==================== PRE-GAME DIAGNOSTICS & HEATMAP ==================== */}
      <div className="calibrate-diag-col">
        {/* AI Auto-Calibrate & Periodic Sync */}
        <section className="panel stack-sm">
          <div className="panel-header">
            <div className="panel-title-row">
              <Sparkles size={16} className="text-cyan" />
              <h3>AI Auto-Calibrate &amp; Periodic Sync</h3>
            </div>
            <span className="pill-sm">{controller.aiVisionCallCount} calls</span>
          </div>

          <p className="muted-sm">
            Uses the Firebase OpenRouter VLM proxy to locate the exact 8×8 playing grid, detect
            White/Black orientation automatically, and refine corners locally onto checkerboard
            seams.
          </p>

          <div className="field-group">
            <span className="field-label">Periodic Auto-Calibrate &amp; Sync</span>
            <div className="chip-row">
              {([0, 30, 60, 120] as PeriodicSyncIntervalSec[]).map((sec) => (
                <button
                  key={sec}
                  type="button"
                  className={`chip-btn ${
                    controller.aiVisionSettings.periodicIntervalSec === sec ? 'active' : ''
                  }`}
                  onClick={() =>
                    controller.updateAiVisionSettings({ periodicIntervalSec: sec })
                  }
                >
                  {sec === 0 ? 'Off' : `Every ${sec}s`}
                </button>
              ))}
            </div>
          </div>

          <label className="toggle-row">
            <span>
              <strong>Smart Change Gate</strong>
              <small>Skip periodic cloud calls when the board is static &amp; synced</small>
            </span>
            <input
              type="checkbox"
              checked={controller.aiVisionSettings.onlyWhenChangedOrUncertain}
              onChange={(e) =>
                controller.updateAiVisionSettings({
                  onlyWhenChangedOrUncertain: e.target.checked,
                })
              }
            />
          </label>

          {controller.aiVisionLastResult && (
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
                    ? `AI Locked (${Math.round(controller.aiVisionLastResult.confidence * 100)}% conf · ${controller.aiVisionLastResult.latencyMs}ms)`
                    : 'Board Not Fully Visible'}
                </strong>
                <div className="muted-sm">
                  {controller.aiVisionLastResult.orientation === 'white'
                    ? 'White Bottom'
                    : 'Black Bottom'}
                  {controller.aiVisionLastResult.refinedLocally
                    ? ` · Snapped locally (${(controller.aiVisionLastResult.meanRefinementShift * 100).toFixed(1)}%)`
                    : ''}
                  {controller.aiVisionLastResult.issues.length > 0
                    ? ` · ${controller.aiVisionLastResult.issues.join('; ')}`
                    : ''}
                </div>
                {controller.aiVisionLastResult.shadowComparison && (
                  <div className="muted-sm">
                    Shadow ({controller.aiVisionLastResult.shadowComparison.shadowModel.split('/')[1]}):{' '}
                    {controller.aiVisionLastResult.shadowComparison.latencyDeltaMs >= 0 ? '+' : ''}
                    {controller.aiVisionLastResult.shadowComparison.latencyDeltaMs}ms
                    {controller.aiVisionLastResult.shadowComparison.meanCornerDelta !== null
                      ? ` · corner Δ ${(controller.aiVisionLastResult.shadowComparison.meanCornerDelta * 100).toFixed(2)}%`
                      : ''}
                    {controller.aiVisionLastResult.shadowComparison.orientationMatch !== null
                      ? ` · orient ${controller.aiVisionLastResult.shadowComparison.orientationMatch ? 'match' : 'DIFF'}`
                      : ''}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>

        {/* Lighting & Glare Diagnostics */}
        <section className="panel stack-sm">
          <div className="panel-header">
            <div className="panel-title-row">
              <Sun size={16} className="text-amber" />
              <h3>Pre-Game Lighting Diagnostics</h3>
            </div>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={controller.runLightingDiagnostics}
            >
              <RefreshCw size={13} /> Analyze
            </button>
          </div>

          {lighting ? (
            <>
              <div className={`inline-alert alert-${lighting.status === 'good' ? 'emerald' : lighting.status === 'warning' ? 'amber' : 'rose'}`}>
                <strong>{lighting.status.toUpperCase()}:</strong> {lighting.tip}
              </div>

              <div className="diag-metrics-grid">
                <div className="metric-box">
                  <span className="metric-label">Glare</span>
                  <strong className="metric-val">{lighting.glarePercent.toFixed(1)}%</strong>
                  <div className="progress-track">
                    <div
                      className={`progress-fill ${lighting.glarePercent > 10 ? 'fill-rose' : 'fill-emerald'}`}
                      style={{ width: `${Math.min(100, lighting.glarePercent * 4)}%` }}
                    />
                  </div>
                </div>

                <div className="metric-box">
                  <span className="metric-label">Contrast</span>
                  <strong className="metric-val">{Math.round(lighting.contrastScore * 100)}%</strong>
                  <div className="progress-track">
                    <div
                      className="progress-fill fill-cyan"
                      style={{ width: `${Math.round(lighting.contrastScore * 100)}%` }}
                    />
                  </div>
                </div>

                <div className="metric-box">
                  <span className="metric-label">Evenness</span>
                  <strong className="metric-val">{Math.round(lighting.evennessScore * 100)}%</strong>
                  <div className="progress-track">
                    <div
                      className="progress-fill fill-emerald"
                      style={{ width: `${Math.round(lighting.evennessScore * 100)}%` }}
                    />
                  </div>
                </div>

                <div className="metric-box">
                  <span className="metric-label">Deep Shadow</span>
                  <strong className="metric-val">{lighting.darkShadowPercent.toFixed(1)}%</strong>
                  <div className="progress-track">
                    <div
                      className={`progress-fill ${lighting.darkShadowPercent > 25 ? 'fill-amber' : 'fill-cyan'}`}
                      style={{ width: `${Math.min(100, lighting.darkShadowPercent * 2)}%` }}
                    />
                  </div>
                </div>
              </div>
            </>
          ) : (
            <div className="empty-state">
              Start the camera and click Analyze to check overhead glare, contrast, and shadow
              evenness across the board.
            </div>
          )}
        </section>

        {/* 8x8 Per-Square Confidence / Diff Heatmap */}
        <section className="panel stack-sm">
          <div className="panel-header">
            <div className="panel-title-row">
              <Grid3x3 size={16} className="text-emerald" />
              <h3>8×8 Per-Square Heatmap</h3>
            </div>
            <label className="inline-toggle">
              <input
                type="checkbox"
                checked={showHeatmap}
                onChange={(e) => setShowHeatmap(e.target.checked)}
              />
              <span>Overlay on Video</span>
            </label>
          </div>

          <p className="muted-sm">
            {controller.lastHeatmap
              ? controller.lastHeatmap.mode === 'confidence'
                ? 'Showing per-square Neural piece-classification confidence (green = high, rose = low).'
                : 'Showing per-square Classical visual diff vs reference frame (amber = changed).'
              : 'Waiting for first vision observation...'}
          </p>

          <div className="heatmap-grid" aria-label="8x8 square confidence and diff heatmap">
            {Array.from({ length: 64 }, (_, sq) => {
              const val = controller.lastHeatmap?.values[sq] ?? 0;
              const mode = controller.lastHeatmap?.mode ?? 'diff';
              const bg = !controller.lastHeatmap
                ? 'rgba(30, 41, 59, 0.55)'
                : mode === 'diff'
                  ? val >= 0.35
                    ? `rgba(245, 158, 11, ${0.28 + val * 0.65})`
                    : `rgba(16, 185, 129, ${0.08 + val * 0.25})`
                  : val >= 0.75
                    ? `rgba(16, 185, 129, ${0.25 + val * 0.45})`
                    : val >= 0.45
                      ? `rgba(245, 158, 11, 0.5)`
                      : `rgba(244, 63, 94, 0.65)`;

              return (
                <div
                  key={sq}
                  className="heatmap-cell"
                  style={{ backgroundColor: bg }}
                  title={`${indexToSquare(sq)}: ${Math.round(val * 100)}%`}
                >
                  <span className="hm-sq">{indexToSquare(sq)}</span>
                  <span className="hm-val">{Math.round(val * 100)}</span>
                </div>
              );
            })}
          </div>
        </section>
      </div>
    </div>
  );
}
