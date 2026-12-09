import { useEffect, useState } from 'react';
import {
  Activity,
  Bot,
  Copy,
  Cpu,
  Download,
  FlaskConical,
  RefreshCw,
  Sliders,
  Sparkles,
  Sun,
  Trash2,
  Volume2,
  X,
} from 'lucide-react';
import {
  MAIA3_ELO_MAX,
  MAIA3_ELO_MIN,
  MAIA3_MODELS,
} from '../platform/maia3.ts';
import {
  VISION_ENGINE_CATALOG,
  VLM_MODEL_OPTIONS,
  type PeriodicSyncIntervalSec,
  type VisionEngineId,
  type VlmModelId,
} from '../cv/index.ts';
import type { OtbGameController } from './useOtbGameController.ts';

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  controller: OtbGameController;
  showMaiaEval: boolean;
  onToggleMaiaEval: (next: boolean) => void;
  onOpenCvLab: () => void;
}

export function SettingsModal({
  open,
  onClose,
  controller,
  showMaiaEval,
  onToggleMaiaEval,
  onOpenCvLab,
}: SettingsModalProps) {
  const [tab, setTab] = useState<'ai' | 'audio' | 'advanced'>('ai');
  const [copiedShadow, setCopiedShadow] = useState<boolean>(false);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleCopyShadowLog = async () => {
    try {
      await navigator.clipboard.writeText(
        JSON.stringify(
          {
            summary: controller.shadowComparisonSummary,
            runs: controller.shadowComparisonLog,
          },
          null,
          2
        )
      );
      setCopiedShadow(true);
      setTimeout(() => setCopiedShadow(false), 1800);
    } catch {
      // Ignore clipboard failures
    }
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Settings"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-sheet">
        <div className="modal-header">
          <div className="panel-title-row">
            <Sliders size={17} className="text-cyan" />
            <h3>Settings</h3>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close settings"
          >
            <X size={18} />
          </button>
        </div>

        <div className="segmented-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'ai'}
            className={`seg-tab ${tab === 'ai' ? 'active' : ''}`}
            onClick={() => setTab('ai')}
          >
            <Sparkles size={14} /> AI &amp; Camera
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'audio'}
            className={`seg-tab ${tab === 'audio' ? 'active' : ''}`}
            onClick={() => setTab('audio')}
          >
            <Volume2 size={14} /> Voice &amp; Bot
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'advanced'}
            className={`seg-tab ${tab === 'advanced' ? 'active' : ''}`}
            onClick={() => setTab('advanced')}
          >
            <Cpu size={14} /> Advanced
          </button>
        </div>

        <div className="modal-body stack-md">
          {/* ==================== AI & CAMERA TAB ==================== */}
          {tab === 'ai' && (
            <>
              <div className="subcard stack-sm">
                <div className="row-between">
                  <div className="subcard-title">
                    <Sparkles size={15} className="text-cyan" /> AI Alignment &amp; Sync
                  </div>
                  <span className="pill-sm">{controller.aiVisionCallCount} calls</span>
                </div>

                <div className="field-group">
                  <label htmlFor="settings-primary-model" className="field-label">
                    Primary Vision Model
                  </label>
                  <select
                    id="settings-primary-model"
                    className="select-input"
                    value={controller.aiVisionSettings.model}
                    onChange={(e) =>
                      controller.updateAiVisionSettings({ model: e.target.value as VlmModelId })
                    }
                  >
                    {VLM_MODEL_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>

                <label className="toggle-row">
                  <span>
                    <strong>Auto-Ask AI When Unsure</strong>
                    <small>
                      Automatically send a cropped Before/After check to Hydrogen when local tracking
                      is uncertain or sees a mismatch
                    </small>
                  </span>
                  <input
                    type="checkbox"
                    checked={controller.aiVisionSettings.autoEscalateOnUncertain}
                    onChange={(e) =>
                      controller.updateAiVisionSettings({
                        autoEscalateOnUncertain: e.target.checked,
                      })
                    }
                  />
                </label>

                <div className="field-group">
                  <span className="field-label">Periodic Auto-Align &amp; Sync</span>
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
                    <small>Skip periodic cloud calls while the board is static &amp; synced</small>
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

                <label className="toggle-row">
                  <span>
                    <strong>Local Checkerboard Corner Snap</strong>
                    <small>Refine AI corners onto exact 8×8 square seams locally</small>
                  </span>
                  <input
                    type="checkbox"
                    checked={controller.aiVisionSettings.autoRefineCorners}
                    onChange={(e) =>
                      controller.updateAiVisionSettings({
                        autoRefineCorners: e.target.checked,
                      })
                    }
                  />
                </label>
              </div>

              {/* Shadow Comparison Block */}
              <div className="subcard stack-sm">
                <label className="toggle-row">
                  <span>
                    <strong>Shadow Mode Comparison</strong>
                    <small>Run a second model in parallel to log accuracy, speed &amp; cost</small>
                  </span>
                  <input
                    type="checkbox"
                    checked={controller.aiVisionSettings.shadowCompareEnabled}
                    onChange={(e) =>
                      controller.updateAiVisionSettings({
                        shadowCompareEnabled: e.target.checked,
                      })
                    }
                  />
                </label>

                {controller.aiVisionSettings.shadowCompareEnabled && (
                  <div className="field-group">
                    <label htmlFor="settings-shadow-model" className="field-label">
                      Shadow Model
                    </label>
                    <select
                      id="settings-shadow-model"
                      className="select-input"
                      value={controller.aiVisionSettings.shadowModel}
                      onChange={(e) =>
                        controller.updateAiVisionSettings({
                          shadowModel: e.target.value as VlmModelId,
                        })
                      }
                    >
                      {VLM_MODEL_OPTIONS.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {controller.shadowComparisonSummary.totalRuns > 0 && (
                  <div className="stack-xs">
                    <div className="row-between">
                      <span className="field-label">
                        Logged Runs ({controller.shadowComparisonSummary.totalRuns})
                      </span>
                      <div className="btn-row">
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => void handleCopyShadowLog()}
                        >
                          <Copy size={12} /> {copiedShadow ? 'Copied!' : 'Copy JSON'}
                        </button>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={controller.clearShadowComparisonLog}
                        >
                          <Trash2 size={12} /> Clear
                        </button>
                      </div>
                    </div>
                    <div className="muted-sm">
                      Latency: Primary{' '}
                      <strong>{controller.shadowComparisonSummary.avgPrimaryLatencyMs}ms</strong> vs
                      Shadow{' '}
                      <strong>{controller.shadowComparisonSummary.avgShadowLatencyMs}ms</strong>
                    </div>
                    <div className="muted-sm">
                      {controller.shadowComparisonSummary.orientationAgreementRate !== null && (
                        <>
                          Orient match:{' '}
                          <strong>
                            {Math.round(
                              controller.shadowComparisonSummary.orientationAgreementRate * 100
                            )}
                            %
                          </strong>
                        </>
                      )}
                      {controller.shadowComparisonSummary.avgMeanCornerDelta !== null && (
                        <>
                          {' '}
                          · Corner Δ:{' '}
                          <strong>
                            {(controller.shadowComparisonSummary.avgMeanCornerDelta * 100).toFixed(
                              2
                            )}
                            %
                          </strong>
                        </>
                      )}
                      {controller.shadowComparisonSummary.fenExactMatchRate !== null && (
                        <>
                          {' '}
                          · FEN match:{' '}
                          <strong>
                            {Math.round(controller.shadowComparisonSummary.fenExactMatchRate * 100)}%
                          </strong>
                        </>
                      )}
                    </div>
                    <div className="muted-sm">
                      Cost: Primary{' '}
                      <strong>
                        ${controller.shadowComparisonSummary.totalPrimaryCostUsd.toFixed(4)}
                      </strong>{' '}
                      vs Shadow{' '}
                      <strong>
                        ${controller.shadowComparisonSummary.totalShadowCostUsd.toFixed(4)}
                      </strong>
                    </div>
                  </div>
                )}
              </div>

              {/* Camera Device & Lighting Check */}
              {controller.cameraDevices.length > 1 && (
                <div className="subcard stack-xs">
                  <label htmlFor="settings-cam-device" className="field-label">
                    Camera Lens / Device
                  </label>
                  <select
                    id="settings-cam-device"
                    className="select-input"
                    value={controller.selectedDeviceId ?? ''}
                    onChange={(e) => {
                      if (e.target.value) void controller.selectCameraDevice(e.target.value);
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

              {controller.cameraActive && (
                <div className="subcard stack-xs">
                  <div className="row-between">
                    <div className="subcard-title">
                      <Sun size={14} className="text-amber" /> Lighting Check
                    </div>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={controller.runLightingDiagnostics}
                    >
                      <RefreshCw size={12} /> Analyze
                    </button>
                  </div>
                  {controller.lightingDiagnostics ? (
                    <div
                      className={`inline-alert alert-${
                        controller.lightingDiagnostics.status === 'good'
                          ? 'emerald'
                          : controller.lightingDiagnostics.status === 'warning'
                            ? 'amber'
                            : 'rose'
                      }`}
                    >
                      <strong>{controller.lightingDiagnostics.status.toUpperCase()}:</strong>{' '}
                      {controller.lightingDiagnostics.tip}
                    </div>
                  ) : (
                    <span className="muted-sm">
                      Tap Analyze to check glare, contrast, and shadow evenness.
                    </span>
                  )}
                </div>
              )}
            </>
          )}

          {/* ==================== VOICE & BOT TAB ==================== */}
          {tab === 'audio' && (
            <>
              <div className="subcard stack-sm">
                <div className="subcard-title">
                  <Volume2 size={15} className="text-cyan" /> Voice &amp; Screen
                </div>

                <label className="toggle-row">
                  <span>
                    <strong>Spoken Opponent Moves</strong>
                    <small>Read opponent moves aloud over TTS</small>
                  </span>
                  <input
                    type="checkbox"
                    checked={controller.audioSettings.speechEnabled}
                    onChange={(e) =>
                      controller.updateAudioSettings({ speechEnabled: e.target.checked })
                    }
                  />
                </label>

                <label className="toggle-row">
                  <span>
                    <strong>Audio Chimes</strong>
                    <small>Confirm, cancel, and mismatch tones</small>
                  </span>
                  <input
                    type="checkbox"
                    checked={controller.audioSettings.chimesEnabled}
                    onChange={(e) =>
                      controller.updateAudioSettings({ chimesEnabled: e.target.checked })
                    }
                  />
                </label>

                <label className="toggle-row">
                  <span>
                    <strong>Keep Screen Awake</strong>
                    <small>Prevent screen sleep during a game</small>
                  </span>
                  <input
                    type="checkbox"
                    checked={controller.wakeLockEnabled}
                    disabled={!controller.wakeLockSupported}
                    onChange={() => void controller.toggleWakeLock()}
                  />
                </label>

                <label className="toggle-row">
                  <span>
                    <strong>Show Bot Win-Probability Bar</strong>
                    <small>Off by default for authentic OTB play</small>
                  </span>
                  <input
                    type="checkbox"
                    checked={showMaiaEval}
                    onChange={(e) => onToggleMaiaEval(e.target.checked)}
                  />
                </label>

                <div className="slider-row">
                  <div className="slider-label-line">
                    <label htmlFor="settings-repeat-ms">Opponent Move Repeat (1st)</label>
                    <span className="mono-badge">
                      {(controller.repeatIntervalMs / 1000).toFixed(0)}s → 2m
                    </span>
                  </div>
                  <input
                    id="settings-repeat-ms"
                    type="range"
                    min={5000}
                    max={30000}
                    step={1000}
                    value={controller.repeatIntervalMs}
                    onChange={(e) => controller.setRepeatIntervalMs(Number(e.target.value))}
                  />
                  <span className="muted-sm">
                    Uses exponential backoff (1×, 2×, 4×…) up to 2 min while untouched.
                  </span>
                </div>

                <div className="slider-row">
                  <div className="slider-label-line">
                    <label htmlFor="settings-speech-rate">Voice Speed</label>
                    <span className="mono-badge">
                      {controller.audioSettings.speechRate.toFixed(2)}×
                    </span>
                  </div>
                  <input
                    id="settings-speech-rate"
                    type="range"
                    min={0.75}
                    max={1.4}
                    step={0.05}
                    value={controller.audioSettings.speechRate}
                    onChange={(e) =>
                      controller.updateAudioSettings({ speechRate: Number(e.target.value) })
                    }
                  />
                </div>

                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={controller.testVoiceCue}
                >
                  <Volume2 size={14} /> Test Voice Callout
                </button>
              </div>

              <div className="subcard stack-sm">
                <div className="subcard-title">
                  <Bot size={15} /> Maia-3 Bot Options
                </div>

                <div className="slider-row">
                  <div className="slider-label-line">
                    <label htmlFor="settings-player-elo">Your Assumed Elo (Conditioning)</label>
                    <span className="mono-badge">{controller.maiaSettings.playerElo}</span>
                  </div>
                  <input
                    id="settings-player-elo"
                    type="range"
                    min={MAIA3_ELO_MIN}
                    max={MAIA3_ELO_MAX}
                    step={50}
                    value={controller.maiaSettings.playerElo}
                    onChange={(e) =>
                      controller.updateMaiaSettings({ playerElo: Number(e.target.value) })
                    }
                  />
                </div>

                <div className="field-group">
                  <div className="row-between">
                    <span className="field-label">
                      Maia-3 23M Engine ({(MAIA3_MODELS['23m'].approxBytes / 1_048_576).toFixed(1)}{' '}
                      MB)
                    </span>
                    {controller.maiaLoadProgress.status !== 'ready' && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => void controller.preloadMaiaModel()}
                        disabled={
                          controller.maiaLoadProgress.status === 'downloading' ||
                          controller.maiaLoadProgress.status === 'initializing'
                        }
                      >
                        <Download size={13} />{' '}
                        {controller.maiaLoadProgress.status === 'error' ? 'Retry' : 'Download'}
                      </button>
                    )}
                  </div>
                  <div className="progress-meta-row">
                    <span className="muted-sm">
                      Status: <strong>{controller.maiaLoadProgress.status}</strong>
                      {controller.maiaLoadProgress.fromCache ? ' (cached)' : ''}
                      {controller.maiaLoadProgress.provider
                        ? ` · ${controller.maiaLoadProgress.provider.toUpperCase()}`
                        : ''}
                    </span>
                    <span className="mono-sm">
                      {Math.round(controller.maiaLoadProgress.percent)}%
                    </span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill fill-cyan"
                      style={{ width: `${Math.min(100, controller.maiaLoadProgress.percent)}%` }}
                    />
                  </div>
                  {controller.maiaLoadProgress.error && (
                    <div className="inline-alert alert-rose">
                      {controller.maiaLoadProgress.error}
                    </div>
                  )}
                </div>
              </div>
            </>
          )}

          {/* ==================== ADVANCED / DEVELOPER TAB ==================== */}
          {tab === 'advanced' && (
            <>
              <div className="subcard stack-sm">
                <div className="subcard-title">
                  <Cpu size={15} /> Local Move-Tracking Engine
                </div>
                <div className="engine-grid">
                  {VISION_ENGINE_CATALOG.filter((item) => item.id !== 'remote-python').map((item) => {
                    const selected = controller.engineId === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        className={`choice-card ${selected ? 'selected' : ''}`}
                        onClick={() =>
                          void controller.selectVisionEngine(item.id as VisionEngineId)
                        }
                        disabled={controller.engineLoading}
                      >
                        <div className="choice-card-top">
                          <strong>{item.shortName}</strong>
                          <span className="pill-sm">{item.downloadLabel}</span>
                        </div>
                        <span>{item.description}</span>
                      </button>
                    );
                  })}
                </div>

                {controller.engineError && (
                  <div className="inline-alert alert-rose">{controller.engineError}</div>
                )}

                {(controller.engineId === 'hybrid-neural' ||
                  controller.engineId === 'neural-wasm') && (
                  <div className="stack-xs">
                    <div className="row-between">
                      <span className="muted-sm">{controller.neuralProgress.message}</span>
                      <div className="btn-row">
                        {controller.neuralProgress.stage === 'error' && (
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => void controller.retryNeuralDownload()}
                          >
                            <Download size={12} /> Retry
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => void controller.clearNeuralCache()}
                        >
                          <Trash2 size={12} /> Clear Cache
                        </button>
                      </div>
                    </div>
                    <div className="progress-track">
                      <div
                        className="progress-fill fill-emerald"
                        style={{ width: `${Math.min(100, controller.neuralProgress.percent)}%` }}
                      />
                    </div>
                  </div>
                )}
              </div>

              <div className="subcard stack-sm">
                <div className="row-between">
                  <div className="subcard-title">
                    <Activity size={15} /> Proxy Health &amp; Developer Tools
                  </div>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={controller.aiVisionHealthLoading}
                    onClick={() => void controller.checkAiVisionHealth()}
                  >
                    {controller.aiVisionHealthLoading ? 'Checking...' : 'Check /api/vision'}
                  </button>
                </div>

                {controller.aiVisionHealth.checked && (
                  <div
                    className={`inline-alert ${
                      controller.aiVisionHealth.available && controller.aiVisionHealth.configured
                        ? 'alert-emerald'
                        : 'alert-amber'
                    }`}
                  >
                    {controller.aiVisionHealth.available && controller.aiVisionHealth.configured
                      ? `Proxy Ready (default: ${controller.aiVisionHealth.defaultModel ?? 'configured'})`
                      : controller.aiVisionHealth.error ?? 'Proxy unavailable'}
                  </div>
                )}

                <button
                  type="button"
                  className="btn btn-secondary full-width"
                  onClick={() => {
                    onClose();
                    onOpenCvLab();
                  }}
                >
                  <FlaskConical size={15} /> Open Developer CV Lab
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
