import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Bot,
  Camera,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
  Download,
  EyeOff,
  FlaskConical,
  Palette,
  RefreshCw,
  Sliders,
  Sparkles,
  Sun,
  Trash2,
  Volume2,
  Wrench,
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
import type { BoardTheme } from './ChessBoard2D.tsx';
import type { OtbGameController } from './useOtbGameController.ts';

const DEV_MODE_STORAGE_KEY = 'overboard_dev_mode_v1';
const DEV_TAP_TARGET = 5;
const DEV_TAP_WINDOW_MS = 3000;

const BOARD_THEME_OPTIONS: ReadonlyArray<{
  id: BoardTheme;
  label: string;
  swatchClass: string;
}> = [
  { id: 'green', label: 'Tournament Green', swatchClass: 'swatch-green' },
  { id: 'walnut', label: 'Warm Walnut', swatchClass: 'swatch-walnut' },
  { id: 'slate', label: 'Midnight Slate', swatchClass: 'swatch-slate' },
];

const REMINDER_OPTIONS: ReadonlyArray<{ label: string; ms: number }> = [
  { label: '10s', ms: 10_000 },
  { label: '20s', ms: 20_000 },
  { label: 'Off', ms: 0 },
];

function loadInitialDevMode(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    const params = new URLSearchParams(window.location.search);
    if (params.get('dev') === '1') return true;
  } catch {
    // Ignore URL parsing errors
  }
  try {
    return window.localStorage?.getItem(DEV_MODE_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

function saveDevMode(enabled: boolean): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage?.setItem(DEV_MODE_STORAGE_KEY, enabled ? '1' : '0');
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  controller: OtbGameController;
  boardTheme: BoardTheme;
  onSelectBoardTheme: (theme: BoardTheme) => void;
  showMaiaEval: boolean;
  onToggleMaiaEval: (next: boolean) => void;
  onOpenCvLab: () => void;
}

export function SettingsModal({
  open,
  onClose,
  controller,
  boardTheme,
  onSelectBoardTheme,
  showMaiaEval,
  onToggleMaiaEval,
  onOpenCvLab,
}: SettingsModalProps) {
  const [devMode, setDevMode] = useState<boolean>(() => loadInitialDevMode());
  const [devToolsExpanded, setDevToolsExpanded] = useState<boolean>(() => loadInitialDevMode());
  const [copiedShadow, setCopiedShadow] = useState<boolean>(false);
  const versionTapTimesRef = useRef<number[]>([]);
  const copyTimeoutRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimeoutRef.current !== null) {
        window.clearTimeout(copyTimeoutRef.current);
        copyTimeoutRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleVersionFooterTap = () => {
    const now = Date.now();
    const recent = versionTapTimesRef.current.filter((t) => now - t <= DEV_TAP_WINDOW_MS);
    recent.push(now);
    if (recent.length >= DEV_TAP_TARGET) {
      versionTapTimesRef.current = [];
      const next = !devMode;
      setDevMode(next);
      setDevToolsExpanded(next);
      saveDevMode(next);
    } else {
      versionTapTimesRef.current = recent;
    }
  };

  const handleHideDevMode = () => {
    versionTapTimesRef.current = [];
    setDevMode(false);
    setDevToolsExpanded(false);
    saveDevMode(false);
  };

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
      if (copyTimeoutRef.current !== null) {
        window.clearTimeout(copyTimeoutRef.current);
      }
      copyTimeoutRef.current = window.setTimeout(() => {
        copyTimeoutRef.current = null;
        setCopiedShadow(false);
      }, 1800);
    } catch {
      // Ignore clipboard failures
    }
  };

  const isReminderOptionActive = (optionMs: number): boolean => {
    if (optionMs === 0) return controller.repeatIntervalMs <= 0;
    if (optionMs === 10_000) {
      return controller.repeatIntervalMs > 0 && controller.repeatIntervalMs <= 15_000;
    }
    return controller.repeatIntervalMs > 15_000;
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
      <div className="modal-sheet settings-sheet">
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

        <div className="modal-body stack-md">
          {/* ==================== VOICE & SOUND ==================== */}
          <div className="subcard stack-sm">
            <div className="subcard-title">
              <Volume2 size={15} className="text-cyan" /> Voice &amp; Audio
            </div>

            <label className="toggle-row">
              <span>
                <strong>Voice Announcements</strong>
                <small>Read opponent moves aloud as they arrive</small>
              </span>
              <input
                type="checkbox"
                checked={controller.audioSettings.speechEnabled}
                onChange={(e) =>
                  controller.updateAudioSettings({ speechEnabled: e.target.checked })
                }
              />
            </label>

            <div className="field-group">
              <span className="field-label">Voice Style</span>
              <div className="voice-style-grid" role="group" aria-label="Voice style">
                <button
                  type="button"
                  aria-pressed={controller.audioSettings.verbosity === 'guided'}
                  className={`voice-style-chip ${
                    controller.audioSettings.verbosity === 'guided' ? 'active' : ''
                  }`}
                  onClick={() => controller.updateAudioSettings({ verbosity: 'guided' })}
                >
                  <strong>Guided</strong>
                  <small>&ldquo;Knight g8 to f6&rdquo;</small>
                </button>
                <button
                  type="button"
                  aria-pressed={controller.audioSettings.verbosity === 'concise'}
                  className={`voice-style-chip ${
                    controller.audioSettings.verbosity === 'concise' ? 'active' : ''
                  }`}
                  onClick={() => controller.updateAudioSettings({ verbosity: 'concise' })}
                >
                  <strong>Short</strong>
                  <small>&ldquo;Knight f6&rdquo;</small>
                </button>
              </div>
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
                min={0.8}
                max={1.4}
                step={0.05}
                value={controller.audioSettings.speechRate}
                onChange={(e) =>
                  controller.updateAudioSettings({ speechRate: Number(e.target.value) })
                }
              />
            </div>

            <div className="settings-voice-test-row">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                data-skip-speech-primer="true"
                disabled={
                  controller.audioSettings.muted ||
                  !controller.audioSettings.speechEnabled ||
                  controller.audioSettings.volume <= 0
                }
                onClick={controller.testVoiceCue}
              >
                <Volume2 size={14} /> Test Voice
              </button>
              {controller.audioSettings.muted || !controller.audioSettings.speechEnabled ? (
                <small className="field-hint">
                  {controller.audioSettings.muted
                    ? 'Audio is muted — unmute to test voice.'
                    : 'Voice Announcements are off.'}
                </small>
              ) : (
                controller.ttsDiagnostics &&
                (controller.ttsTestStatus || controller.ttsDiagnostics.lastError) && (
                  <small className="field-hint">
                    {!controller.ttsDiagnostics.supported
                      ? 'Web Speech API unavailable in this browser.'
                      : controller.ttsTestStatus === 'testing'
                        ? `Testing… (${controller.ttsDiagnostics.voiceCount} voices)`
                        : controller.ttsTestStatus === 'started'
                          ? `Voice OK · ${controller.ttsDiagnostics.selectedVoiceName ?? 'System default'} (${controller.ttsDiagnostics.voiceCount} voices)`
                          : controller.ttsTestStatus === 'error' && controller.ttsDiagnostics.lastError
                            ? controller.ttsDiagnostics.lastError === 'synthesis-failed'
                              ? `TTS error: synthesis-failed (${controller.ttsDiagnostics.voiceCount} voices) — open Android Settings → Text-to-speech output and tap Play, or restart Chrome.`
                              : `TTS error: ${controller.ttsDiagnostics.lastError} (${controller.ttsDiagnostics.voiceCount} voices)`
                            : controller.ttsTestStatus === 'silent_timeout'
                              ? `No speech callback (${controller.ttsDiagnostics.voiceCount} voices) — check device Text-to-Speech settings.`
                              : `Last TTS error: ${controller.ttsDiagnostics.lastError} (${controller.ttsDiagnostics.voiceCount} voices)`}
                  </small>
                )
              )}
            </div>

            <label className="toggle-row">
              <span>
                <strong>Sound Effects</strong>
                <small>Board lock, move confirmation, and check chimes</small>
              </span>
              <input
                type="checkbox"
                checked={controller.audioSettings.chimesEnabled}
                onChange={(e) =>
                  controller.updateAudioSettings({ chimesEnabled: e.target.checked })
                }
              />
            </label>

            <div className="field-group">
              <span className="field-label">Move Reminders</span>
              <div className="chip-row" role="group" aria-label="Move reminders">
                {REMINDER_OPTIONS.map((opt) => {
                  const active = isReminderOptionActive(opt.ms);
                  return (
                    <button
                      key={opt.ms}
                      type="button"
                      aria-pressed={active}
                      className={`chip-btn ${active ? 'active' : ''}`}
                      onClick={() => controller.setRepeatIntervalMs(opt.ms)}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* ==================== BOARD & DISPLAY ==================== */}
          <div className="subcard stack-sm">
            <div className="subcard-title">
              <Palette size={15} className="text-cyan" /> Board &amp; Display
            </div>

            <div className="field-group">
              <span className="field-label">Board Theme</span>
              <div className="theme-swatch-grid" role="group" aria-label="Board theme">
                {BOARD_THEME_OPTIONS.map((opt) => {
                  const active = boardTheme === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      aria-pressed={active}
                      className={`theme-swatch-btn ${active ? 'active' : ''}`}
                      onClick={() => onSelectBoardTheme(opt.id)}
                    >
                      <span className={`theme-swatch-preview ${opt.swatchClass}`} aria-hidden="true">
                        <span className="swatch-light" />
                        <span className="swatch-dark" />
                        <span className="swatch-dark" />
                        <span className="swatch-light" />
                      </span>
                      <span>{opt.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <label className={`toggle-row ${!controller.wakeLockSupported ? 'is-disabled' : ''}`}>
              <span>
                <strong>Keep Screen Awake</strong>
                <small>
                  {controller.wakeLockSupported
                    ? 'Prevent screen sleep during a game'
                    : 'Not supported on this browser'}
                </small>
              </span>
              <input
                type="checkbox"
                checked={controller.wakeLockSupported && controller.wakeLockEnabled}
                disabled={!controller.wakeLockSupported}
                onChange={() => void controller.toggleWakeLock()}
              />
            </label>

            <label className="toggle-row">
              <span>
                <strong>Win Probability Bar</strong>
                <small>Off by default for authentic over-the-board play</small>
              </span>
              <input
                type="checkbox"
                checked={showMaiaEval}
                onChange={(e) => onToggleMaiaEval(e.target.checked)}
              />
            </label>
          </div>

          {/* ==================== CAMERA LENS (ONLY IF > 1 CAMERA) ==================== */}
          {controller.cameraDevices.length > 1 && (
            <div className="subcard stack-xs">
              <div className="subcard-title">
                <Camera size={15} className="text-cyan" /> Camera Lens
              </div>
              <select
                id="settings-cam-device"
                className="select-input"
                aria-label="Camera Lens"
                value={controller.selectedDeviceId ?? ''}
                onChange={(e) => {
                  const nextDeviceId = e.target.value;
                  if (nextDeviceId) {
                    void controller.selectCameraDevice(nextDeviceId);
                  } else {
                    void controller.startCamera({ deviceId: null });
                  }
                }}
              >
                <option value="">
                  Default ({controller.cameraFacingMode === 'user' ? 'Front Camera' : 'Rear Camera'})
                </option>
                {controller.cameraDevices.map((dev) => (
                  <option key={dev.deviceId} value={dev.deviceId}>
                    {dev.label}
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* ==================== HIDDEN DEVELOPER TOOLS ==================== */}
          {devMode && (
            <section className="dev-tools-section stack-sm" aria-label="Developer Tools">
              <button
                type="button"
                className="dev-tools-toggle"
                aria-expanded={devToolsExpanded}
                onClick={() => setDevToolsExpanded((prev) => !prev)}
              >
                <span className="subcard-title">
                  <Wrench size={15} className="text-amber" /> Developer Tools
                </span>
                {devToolsExpanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
              </button>

              {devToolsExpanded && (
                <div className="dev-tools-body stack-md">
                  {/* AI Alignment & Sync */}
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
                          Send a cropped Before/After check to cloud VLM when local tracking is
                          uncertain or sees a mismatch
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
                              controller.aiVisionSettings.periodicIntervalSec === sec
                                ? 'active'
                                : ''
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
                          <strong>{controller.shadowComparisonSummary.avgPrimaryLatencyMs}ms</strong>{' '}
                          vs Shadow{' '}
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
                                {(
                                  controller.shadowComparisonSummary.avgMeanCornerDelta * 100
                                ).toFixed(2)}
                                %
                              </strong>
                            </>
                          )}
                          {controller.shadowComparisonSummary.fenExactMatchRate !== null && (
                            <>
                              {' '}
                              · FEN match:{' '}
                              <strong>
                                {Math.round(
                                  controller.shadowComparisonSummary.fenExactMatchRate * 100
                                )}
                                %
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

                  {/* Local Move-Tracking Engine */}
                  <div className="subcard stack-sm">
                    <div className="subcard-title">
                      <Cpu size={15} /> Local Move-Tracking Engine
                    </div>
                    <div className="engine-grid">
                      {VISION_ENGINE_CATALOG.filter((item) => item.id !== 'remote-python').map(
                        (item) => {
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
                        }
                      )}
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

                  {/* Maia-3 Conditioning & Download Telemetry */}
                  <div className="subcard stack-sm">
                    <div className="subcard-title">
                      <Bot size={15} /> Maia-3 Conditioning &amp; Model Cache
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

                  {/* Lighting Check */}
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

                  {/* Proxy Health & CV Lab */}
                  <div className="subcard stack-sm">
                    <div className="row-between">
                      <div className="subcard-title">
                        <Activity size={15} /> /api/vision Proxy Health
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
                          controller.aiVisionHealth.available &&
                          controller.aiVisionHealth.configured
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

                    <button
                      type="button"
                      className="btn btn-ghost full-width"
                      onClick={handleHideDevMode}
                    >
                      <EyeOff size={15} /> Hide Developer Mode
                    </button>
                  </div>
                </div>
              )}
            </section>
          )}

          {/* ==================== SUBTLE VERSION FOOTER (5-TAP DEV UNLOCK) ==================== */}
          <button
            type="button"
            className="settings-version-footer"
            onClick={handleVersionFooterTap}
          >
            <span>Overboard v0.1.0</span>
            {devMode && <span className="settings-dev-badge">Dev</span>}
          </button>
        </div>
      </div>
    </div>
  );
}
