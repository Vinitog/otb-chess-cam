import { useState } from 'react';
import {
  Activity,
  Bot,
  CheckCircle2,
  Copy,
  Cpu,
  Download,
  Globe,
  KeyRound,
  LogOut,
  Play,
  RefreshCw,
  Server,
  Sliders,
  Sparkles,
  Trash2,
  UserPlus,
  Volume2,
  X,
} from 'lucide-react';
import type { StartGameConfig, TimeControlConfig } from '../types/index.ts';
import {
  LICHESS_RECOMMENDED_TIME_CONTROLS,
} from '../platform/lichess.ts';
import {
  MAIA3_ELO_MAX,
  MAIA3_ELO_MIN,
  MAIA3_MODELS,
} from '../platform/maia3.ts';
import {
  VISION_ENGINE_CATALOG,
  VLM_MODEL_OPTIONS,
  type PeriodicSyncIntervalSec,
  type RemoteServerEngineId,
  type VisionEngineId,
  type VlmModelId,
} from '../cv/index.ts';
import type { OtbGameController } from './useOtbGameController.ts';

interface SetupPanelProps {
  controller: OtbGameController;
  defaultOpen?: boolean;
}

const MAIA_TIME_PRESETS: ReadonlyArray<{ label: string; config?: TimeControlConfig }> = [
  { label: '10+5', config: { initialSeconds: 600, incrementSeconds: 5 } },
  { label: '15+10', config: { initialSeconds: 900, incrementSeconds: 10 } },
  { label: '20+0', config: { initialSeconds: 1200, incrementSeconds: 0 } },
  { label: '30+0', config: { initialSeconds: 1800, incrementSeconds: 0 } },
  { label: 'Untimed', config: undefined },
];

const AI_CHALLENGE_PRESETS: ReadonlyArray<{ label: string; config: TimeControlConfig }> = [
  { label: '5+3 Blitz', config: { initialSeconds: 300, incrementSeconds: 3 } },
  { label: '10+5 Rapid', config: { initialSeconds: 600, incrementSeconds: 5 } },
  { label: '15+10 Rapid', config: { initialSeconds: 900, incrementSeconds: 10 } },
  { label: '30+0 Classical', config: { initialSeconds: 1800, incrementSeconds: 0 } },
];

export function SetupPanel({ controller, defaultOpen = true }: SetupPanelProps) {
  const [section, setSection] = useState<'opponent' | 'vision' | 'audio'>('opponent');
  const [collapsed, setCollapsed] = useState<boolean>(!defaultOpen);

  // Maia-3 form state
  const [maiaColor, setMaiaColor] = useState<'white' | 'black' | 'random'>('white');
  const [maiaTcIndex, setMaiaTcIndex] = useState<number>(1); // 15+10

  // Lichess form state
  const [lichessMode, setLichessMode] = useState<'seek' | 'ai' | 'challenge'>('seek');
  const [lichessColor, setLichessColor] = useState<'white' | 'black' | 'random'>('random');
  const [lichessSeekIdx, setLichessSeekIdx] = useState<number>(1); // 15+10
  const [lichessRated, setLichessRated] = useState<boolean>(false);
  const [lichessAiLevel, setLichessAiLevel] = useState<number>(3);
  const [lichessAiTcIdx, setLichessAiTcIdx] = useState<number>(2); // 15+10
  const [lichessFriendName, setLichessFriendName] = useState<string>('');
  const [oauthClientId, setOauthClientId] = useState<string>('otb-chess-cam');
  const [copiedShadowLog, setCopiedShadowLog] = useState<boolean>(false);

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
      setCopiedShadowLog(true);
      setTimeout(() => setCopiedShadowLog(false), 1800);
    } catch {
      // Clipboard may be unavailable in restricted contexts
    }
  };

  const isGameActive =
    controller.snapshot.phase !== 'IDLE' && controller.snapshot.phase !== 'GAME_OVER';

  const handleStartMaia = () => {
    const preset = MAIA_TIME_PRESETS[maiaTcIndex];
    const config: StartGameConfig = {
      mode: 'local',
      color: maiaColor,
      elo: controller.maiaSettings.maiaElo,
      timeControl: preset?.config,
    };
    void controller.startGame(config);
  };

  const handleStartLichess = () => {
    if (lichessMode === 'seek') {
      const preset = LICHESS_RECOMMENDED_TIME_CONTROLS[lichessSeekIdx];
      void controller.startGame({
        mode: 'seek',
        color: lichessColor,
        timeControl: {
          ...preset.config,
          rated: lichessRated,
        },
      });
    } else if (lichessMode === 'ai') {
      const preset = AI_CHALLENGE_PRESETS[lichessAiTcIdx];
      void controller.startGame({
        mode: 'ai',
        color: lichessColor,
        aiLevel: lichessAiLevel,
        timeControl: preset.config,
      });
    } else {
      const trimmed = lichessFriendName.trim();
      if (!trimmed) return;
      const preset = AI_CHALLENGE_PRESETS[lichessAiTcIdx];
      void controller.startGame({
        mode: 'challenge',
        color: lichessColor,
        opponentUsername: trimmed,
        timeControl: { ...preset.config, rated: lichessRated },
      });
    }
  };

  return (
    <section className="panel setup-panel">
      <div className="panel-header">
        <div className="panel-title-row">
          <Sliders size={16} />
          <h3>Game Setup, Vision &amp; Audio</h3>
        </div>
        <button
          type="button"
          className="btn btn-ghost btn-sm"
          onClick={() => setCollapsed((v) => !v)}
        >
          {collapsed ? 'Expand' : 'Collapse'}
        </button>
      </div>

      {!collapsed && (
        <>
          <div className="segmented-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={section === 'opponent'}
              className={`seg-tab ${section === 'opponent' ? 'active' : ''}`}
              onClick={() => setSection('opponent')}
            >
              <Globe size={14} /> Opponent
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={section === 'vision'}
              className={`seg-tab ${section === 'vision' ? 'active' : ''}`}
              onClick={() => setSection('vision')}
            >
              <Cpu size={14} /> CV Engine
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={section === 'audio'}
              className={`seg-tab ${section === 'audio' ? 'active' : ''}`}
              onClick={() => setSection('audio')}
            >
              <Volume2 size={14} /> Audio &amp; Voice
            </button>
          </div>

          {/* ================= OPPONENT TAB ================= */}
          {section === 'opponent' && (
            <div className="setup-body">
              <div className="platform-toggle-grid">
                <button
                  type="button"
                  className={`choice-card ${controller.platformId === 'maia3' ? 'selected' : ''}`}
                  onClick={() => controller.setPlatformId('maia3')}
                >
                  <div className="choice-card-top">
                    <Bot size={16} />
                    <strong>Maia-3 Practice</strong>
                  </div>
                  <span>Human-like local ONNX (600–2600 Elo)</span>
                </button>
                <button
                  type="button"
                  className={`choice-card ${controller.platformId === 'lichess' ? 'selected' : ''}`}
                  onClick={() => controller.setPlatformId('lichess')}
                >
                  <div className="choice-card-top">
                    <Globe size={16} />
                    <strong>Lichess Board API</strong>
                  </div>
                  <span>Online Rapid/Classical, AI &amp; Friends</span>
                </button>
              </div>

              {controller.platformError && (
                <div className="inline-alert alert-rose">
                  <span>{controller.platformError}</span>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={controller.clearPlatformError}
                    aria-label="Dismiss error"
                  >
                    <X size={14} />
                  </button>
                </div>
              )}

              {controller.platformId === 'maia3' ? (
                <div className="stack-md">
                  {/* ELO Sliders */}
                  <div className="slider-row">
                    <div className="slider-label-line">
                      <label htmlFor="maia-elo">Maia-3 Target Elo</label>
                      <span className="mono-badge">{controller.maiaSettings.maiaElo}</span>
                    </div>
                    <input
                      id="maia-elo"
                      type="range"
                      min={MAIA3_ELO_MIN}
                      max={MAIA3_ELO_MAX}
                      step={50}
                      value={controller.maiaSettings.maiaElo}
                      onChange={(e) =>
                        controller.updateMaiaSettings({ maiaElo: Number(e.target.value) })
                      }
                    />
                  </div>

                  <div className="slider-row">
                    <div className="slider-label-line">
                      <label htmlFor="player-elo">Your Assumed Elo (Conditioning)</label>
                      <span className="mono-badge">{controller.maiaSettings.playerElo}</span>
                    </div>
                    <input
                      id="player-elo"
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

                  {/* Model Tier + Preload */}
                  <div className="field-group">
                    <span className="field-label">Maia-3 Model Tier</span>
                    <div className="chip-row">
                      {(['5m', '23m'] as const).map((tier) => {
                        const spec = MAIA3_MODELS[tier];
                        return (
                          <button
                            key={tier}
                            type="button"
                            className={`chip-btn ${
                              controller.maiaSettings.modelTier === tier ? 'active' : ''
                            }`}
                            onClick={() => controller.updateMaiaSettings({ modelTier: tier })}
                          >
                            {tier.toUpperCase()} ({(spec.approxBytes / 1_048_576).toFixed(1)} MB)
                          </button>
                        );
                      })}
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => void controller.preloadMaiaModel()}
                        disabled={
                          controller.maiaLoadProgress.status === 'downloading' ||
                          controller.maiaLoadProgress.status === 'initializing'
                        }
                      >
                        <Download size={14} /> Preload
                      </button>
                    </div>

                    <div className="progress-meta-row">
                      <span className="muted-sm">
                        Status: <strong>{controller.maiaLoadProgress.status}</strong>
                        {controller.maiaLoadProgress.fromCache ? ' (cached)' : ''}
                        {controller.maiaLoadProgress.provider
                          ? ` · ${controller.maiaLoadProgress.provider.toUpperCase()}`
                          : ''}
                        {controller.maiaUsingFallback ? ' · Offline Heuristic Active' : ''}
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
                  </div>

                  {/* Offline Fallback Toggle */}
                  <label className="toggle-row">
                    <span>
                      <strong>Offline Heuristic Fallback</strong>
                      <small>Keep practicing instantly if ONNX weights cannot download</small>
                    </span>
                    <input
                      type="checkbox"
                      checked={controller.maiaSettings.allowHeuristicFallback}
                      onChange={(e) =>
                        controller.updateMaiaSettings({
                          allowHeuristicFallback: e.target.checked,
                        })
                      }
                    />
                  </label>

                  {/* Color & Time Control */}
                  <div className="two-col">
                    <div className="field-group">
                      <span className="field-label">Play As</span>
                      <div className="chip-row">
                        {(['white', 'random', 'black'] as const).map((c) => (
                          <button
                            key={c}
                            type="button"
                            className={`chip-btn ${maiaColor === c ? 'active' : ''}`}
                            onClick={() => setMaiaColor(c)}
                          >
                            {c[0].toUpperCase() + c.slice(1)}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="field-group">
                      <span className="field-label">Time Control</span>
                      <div className="chip-row">
                        {MAIA_TIME_PRESETS.map((p, idx) => (
                          <button
                            key={p.label}
                            type="button"
                            className={`chip-btn ${maiaTcIndex === idx ? 'active' : ''}`}
                            onClick={() => setMaiaTcIndex(idx)}
                          >
                            {p.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>

                  <button
                    type="button"
                    className="btn btn-primary btn-lg full-width"
                    onClick={handleStartMaia}
                  >
                    <Play size={16} />
                    {isGameActive ? 'Start New Maia-3 Game' : 'Start Maia-3 Practice Game'}
                  </button>
                </div>
              ) : (
                <div className="stack-md">
                  {/* Lichess Authentication Block */}
                  {!controller.lichessAuthenticated || !controller.platformConnected ? (
                    <div className="subcard stack-sm">
                      <div className="subcard-title">
                        <KeyRound size={15} /> Connect to Lichess Board API
                      </div>
                      <p className="muted-sm">
                        Sign in via OAuth 2.0 PKCE or paste a Lichess Personal Access Token with{' '}
                        <code>board:play</code>, <code>challenge:read</code>, and{' '}
                        <code>challenge:write</code> scopes.
                      </p>

                      <div className="input-row">
                        <input
                          type="password"
                          className="text-input"
                          placeholder="Personal Access Token (lip_...)"
                          value={controller.lichessTokenInput}
                          onChange={(e) => controller.setLichessTokenInput(e.target.value)}
                        />
                        <button
                          type="button"
                          className="btn btn-primary"
                          disabled={!controller.lichessTokenInput.trim()}
                          onClick={() =>
                            void controller.lichessSaveAndConnectToken(
                              controller.lichessTokenInput
                            )
                          }
                        >
                          Connect
                        </button>
                      </div>

                      <div className="divider-text">or OAuth 2.0 PKCE</div>

                      <div className="input-row">
                        <input
                          type="text"
                          className="text-input"
                          placeholder="OAuth Client ID (e.g. otb-chess-cam)"
                          value={oauthClientId}
                          onChange={(e) => setOauthClientId(e.target.value)}
                        />
                        <button
                          type="button"
                          className="btn btn-secondary"
                          onClick={() => void controller.lichessStartOAuth(oauthClientId)}
                        >
                          OAuth Login
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="subcard row-between">
                      <div>
                        <div className="account-badge">
                          <CheckCircle2 size={15} className="text-emerald" />
                          <strong>{controller.lichessAccount?.username ?? 'Lichess Connected'}</strong>
                          {controller.lichessAccount?.perfs?.rapid?.rating && (
                            <span className="mono-badge">
                              Rapid {controller.lichessAccount.perfs.rapid.rating}
                            </span>
                          )}
                        </div>
                        <div className="muted-sm">{controller.platformStatusText}</div>
                      </div>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() => void controller.lichessLogout()}
                      >
                        <LogOut size={14} /> Sign Out
                      </button>
                    </div>
                  )}

                  {controller.lichessRateLimitSec > 0 && (
                    <div className="inline-alert alert-amber">
                      Lichess HTTP 429 cooldown active — retry in {controller.lichessRateLimitSec}s.
                    </div>
                  )}

                  {/* Ongoing Games Reconnect */}
                  {controller.lichessOngoingGames.length > 0 && (
                    <div className="subcard stack-xs">
                      <span className="field-label">Ongoing Lichess Games</span>
                      {controller.lichessOngoingGames.map((g) => (
                        <div key={g.gameId} className="row-between">
                          <span className="muted-sm">
                            vs <strong>{g.opponent?.username ?? 'Opponent'}</strong> ({g.speed ?? 'board'})
                          </span>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={() => void controller.lichessReconnectOngoing(g.gameId)}
                          >
                            <RefreshCw size={13} /> Reconnect
                          </button>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Incoming Challenges */}
                  {controller.lichessChallenges.length > 0 && (
                    <div className="subcard stack-xs">
                      <span className="field-label">Incoming Challenges</span>
                      {controller.lichessChallenges.map((c) => (
                        <div key={c.id} className="row-between">
                          <span className="muted-sm">
                            <strong>{c.challenger?.name ?? 'Player'}</strong> ({c.timeControl?.show ?? c.speed})
                          </span>
                          <div className="btn-row">
                            <button
                              type="button"
                              className="btn btn-emerald btn-sm"
                              onClick={() => void controller.lichessAcceptChallenge(c.id)}
                            >
                              Accept
                            </button>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={() => void controller.lichessDeclineChallenge(c.id)}
                            >
                              Decline
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Lichess Game Creation Modes */}
                  <div className="chip-row">
                    <button
                      type="button"
                      className={`chip-btn ${lichessMode === 'seek' ? 'active' : ''}`}
                      onClick={() => setLichessMode('seek')}
                    >
                      Public Seek
                    </button>
                    <button
                      type="button"
                      className={`chip-btn ${lichessMode === 'ai' ? 'active' : ''}`}
                      onClick={() => setLichessMode('ai')}
                    >
                      Lichess AI (1–8)
                    </button>
                    <button
                      type="button"
                      className={`chip-btn ${lichessMode === 'challenge' ? 'active' : ''}`}
                      onClick={() => setLichessMode('challenge')}
                    >
                      <UserPlus size={13} /> Friend
                    </button>
                  </div>

                  {lichessMode === 'seek' && (
                    <>
                      <div className="info-note">
                        Blitz &amp; Bullet are disabled for public seeks per Lichess Board API
                        policy (Rapid 8m+ / Classical only). Use AI or Friend Challenge for Blitz.
                      </div>
                      <div className="chip-row">
                        {LICHESS_RECOMMENDED_TIME_CONTROLS.slice(0, 4).map((tc, idx) => (
                          <button
                            key={tc.label}
                            type="button"
                            className={`chip-btn ${lichessSeekIdx === idx ? 'active' : ''}`}
                            onClick={() => setLichessSeekIdx(idx)}
                          >
                            {tc.label}
                          </button>
                        ))}
                      </div>
                      <label className="toggle-row">
                        <span>
                          <strong>Rated Game</strong>
                          <small>Default is casual for safe OTB testing</small>
                        </span>
                        <input
                          type="checkbox"
                          checked={lichessRated}
                          onChange={(e) => setLichessRated(e.target.checked)}
                        />
                      </label>
                    </>
                  )}

                  {lichessMode === 'ai' && (
                    <>
                      <div className="slider-row">
                        <div className="slider-label-line">
                          <label htmlFor="lichess-ai-lvl">Lichess Stockfish AI Level</label>
                          <span className="mono-badge">Level {lichessAiLevel}</span>
                        </div>
                        <input
                          id="lichess-ai-lvl"
                          type="range"
                          min={1}
                          max={8}
                          step={1}
                          value={lichessAiLevel}
                          onChange={(e) => setLichessAiLevel(Number(e.target.value))}
                        />
                      </div>
                      <div className="chip-row">
                        {AI_CHALLENGE_PRESETS.map((tc, idx) => (
                          <button
                            key={tc.label}
                            type="button"
                            className={`chip-btn ${lichessAiTcIdx === idx ? 'active' : ''}`}
                            onClick={() => setLichessAiTcIdx(idx)}
                          >
                            {tc.label}
                          </button>
                        ))}
                      </div>
                    </>
                  )}

                  {lichessMode === 'challenge' && (
                    <>
                      <input
                        type="text"
                        className="text-input"
                        placeholder="Opponent Lichess username"
                        value={lichessFriendName}
                        onChange={(e) => setLichessFriendName(e.target.value)}
                      />
                      <div className="chip-row">
                        {AI_CHALLENGE_PRESETS.map((tc, idx) => (
                          <button
                            key={tc.label}
                            type="button"
                            className={`chip-btn ${lichessAiTcIdx === idx ? 'active' : ''}`}
                            onClick={() => setLichessAiTcIdx(idx)}
                          >
                            {tc.label}
                          </button>
                        ))}
                      </div>
                    </>
                  )}

                  <div className="field-group">
                    <span className="field-label">Color</span>
                    <div className="chip-row">
                      {(['white', 'random', 'black'] as const).map((c) => (
                        <button
                          key={c}
                          type="button"
                          className={`chip-btn ${lichessColor === c ? 'active' : ''}`}
                          onClick={() => setLichessColor(c)}
                        >
                          {c[0].toUpperCase() + c.slice(1)}
                        </button>
                      ))}
                    </div>
                  </div>

                  {controller.isSeeking ? (
                    <button
                      type="button"
                      className="btn btn-rose btn-lg full-width"
                      onClick={controller.lichessCancelSeek}
                    >
                      Cancel Active Seek...
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary btn-lg full-width"
                      disabled={
                        !controller.lichessAuthenticated ||
                        controller.lichessRateLimitSec > 0 ||
                        (lichessMode === 'challenge' && !lichessFriendName.trim())
                      }
                      onClick={handleStartLichess}
                    >
                      <Play size={16} />
                      {lichessMode === 'seek'
                        ? 'Seek Online Opponent'
                        : lichessMode === 'ai'
                          ? `Play Lichess AI Level ${lichessAiLevel}`
                          : 'Challenge Friend'}
                    </button>
                  )}
                </div>
              )}
            </div>
          )}

          {/* ================= CV ENGINE TAB ================= */}
          {section === 'vision' && (
            <div className="setup-body stack-md">
              <div className="engine-grid">
                {VISION_ENGINE_CATALOG.map((item) => {
                  const selected = controller.engineId === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={`choice-card ${selected ? 'selected' : ''}`}
                      onClick={() => void controller.selectVisionEngine(item.id as VisionEngineId)}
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

              {controller.engineId === 'neural-wasm' && (
                <div className="subcard stack-xs">
                  <div className="row-between">
                    <strong>MobileNetV4-320 LiteRT WASM</strong>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => void controller.clearNeuralCache()}
                    >
                      <Trash2 size={13} /> Clear Cache
                    </button>
                  </div>
                  <div className="progress-meta-row">
                    <span className="muted-sm">{controller.neuralProgress.message}</span>
                    <span className="mono-sm">{Math.round(controller.neuralProgress.percent)}%</span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill fill-emerald"
                      style={{ width: `${Math.min(100, controller.neuralProgress.percent)}%` }}
                    />
                  </div>
                </div>
              )}

              {controller.engineId === 'remote-python' && (
                <div className="subcard stack-sm">
                  <div className="subcard-title">
                    <Server size={15} /> Companion Python CV Server
                  </div>
                  <div className="input-row">
                    <input
                      type="text"
                      className="text-input"
                      placeholder="ws://localhost:8000/ws/cv"
                      value={controller.remoteSettings.wsUrl}
                      onChange={(e) =>
                        controller.updateRemoteSettings({ wsUrl: e.target.value })
                      }
                    />
                    <button
                      type="button"
                      className="btn btn-secondary"
                      disabled={controller.remoteHealthLoading}
                      onClick={() => void controller.checkRemoteServerHealth()}
                    >
                      <Activity size={14} /> Health
                    </button>
                  </div>

                  <div className="input-row">
                    <select
                      className="select-input"
                      value={controller.remoteSettings.serverEngine}
                      onChange={(e) =>
                        controller.updateRemoteSettings({
                          serverEngine: e.target.value as RemoteServerEngineId,
                        })
                      }
                    >
                      <option value="classical_opencv">Classical OpenCV (Zero Weights)</option>
                      <option value="onnx_square_query">ONNX Square-Query (CUDA/CPU)</option>
                      <option value="yolo_stub">YOLO Detector (Optional)</option>
                    </select>
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={() => void controller.selectVisionEngine('remote-python')}
                    >
                      Reconnect WS
                    </button>
                  </div>

                  {controller.remoteHealth && (
                    <div className="health-summary">
                      <span className="pill pill-emerald">
                        Server {controller.remoteHealth.status.toUpperCase()} v
                        {controller.remoteHealth.version}
                      </span>
                      <span className="pill">
                        GPU:{' '}
                        {controller.remoteHealth.gpu.available
                          ? controller.remoteHealth.gpu.backends.join(', ')
                          : 'CPU only'}
                      </span>
                    </div>
                  )}
                </div>
              )}

              {/* AI Vision Calibration & Sync Proxy Settings (Firebase Cloud Function) */}
              <div className="subcard stack-sm">
                <div className="row-between">
                  <div className="subcard-title">
                    <Sparkles size={15} className="text-cyan" /> AI Calibration &amp; Sync Proxy
                  </div>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={controller.aiVisionHealthLoading}
                    onClick={() => void controller.checkAiVisionHealth()}
                  >
                    <Activity size={13} />{' '}
                    {controller.aiVisionHealthLoading ? 'Checking...' : 'Check Proxy'}
                  </button>
                </div>

                <p className="muted-sm">
                  Server-hosted OpenRouter VLM proxy at <code>/api/vision</code> for one-tap corner
                  calibration, orientation detection, and mid-game position re-sync.
                </p>

                {controller.aiVisionHealth.checked && (
                  <div className="health-summary">
                    <span
                      className={`pill ${
                        controller.aiVisionHealth.available && controller.aiVisionHealth.configured
                          ? 'pill-emerald'
                          : 'pill-amber'
                      }`}
                    >
                      {controller.aiVisionHealth.available && controller.aiVisionHealth.configured
                        ? 'Proxy Ready'
                        : controller.aiVisionHealth.available
                          ? 'Key Not Set'
                          : 'Proxy Offline'}
                    </span>
                    <span className="pill-sm">{controller.aiVisionCallCount} calls this session</span>
                  </div>
                )}

                {controller.aiVisionHealth.error && (
                  <div className="inline-alert alert-amber">{controller.aiVisionHealth.error}</div>
                )}

                <div className="field-group">
                  <label htmlFor="ai-vision-model" className="field-label">
                    Primary Vision Model
                  </label>
                  <select
                    id="ai-vision-model"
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
                    <strong>Shadow Mode Comparison</strong>
                    <small>Run a second model in parallel to collect latency, corner &amp; FEN diffs</small>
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
                    <label htmlFor="ai-shadow-model" className="field-label">
                      Shadow Comparison Model
                    </label>
                    <select
                      id="ai-shadow-model"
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
                  <div className="subcard stack-xs">
                    <div className="row-between">
                      <strong>
                        Shadow Benchmark ({controller.shadowComparisonSummary.totalRuns} runs)
                      </strong>
                      <div className="btn-row">
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          onClick={() => void handleCopyShadowLog()}
                        >
                          <Copy size={12} /> {copiedShadowLog ? 'Copied!' : 'Copy JSON'}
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
                      Avg latency: Primary{' '}
                      <strong>{controller.shadowComparisonSummary.avgPrimaryLatencyMs}ms</strong> vs
                      Shadow{' '}
                      <strong>{controller.shadowComparisonSummary.avgShadowLatencyMs}ms</strong>
                    </div>
                    <div className="muted-sm">
                      {controller.shadowComparisonSummary.orientationAgreementRate !== null && (
                        <>
                          Orientation match:{' '}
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
                          · Avg corner Δ:{' '}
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
                      Logged cost: Primary{' '}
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
                    <small>Skip periodic calls when board is static &amp; synced</small>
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
                    <small>Refine AI corners locally onto exact 8×8 seams</small>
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
            </div>
          )}

          {/* ================= AUDIO TAB ================= */}
          {section === 'audio' && (
            <div className="setup-body stack-md">
              <div className="toggle-grid">
                <label className="toggle-row">
                  <span>
                    <strong>Mute All Audio</strong>
                    <small>Captions still update live on screen</small>
                  </span>
                  <input
                    type="checkbox"
                    checked={controller.audioSettings.muted}
                    onChange={(e) => controller.updateAudioSettings({ muted: e.target.checked })}
                  />
                </label>

                <label className="toggle-row">
                  <span>
                    <strong>Web Audio Chimes</strong>
                    <small>Distinct confirm, cancel, and mismatch tones</small>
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
                    <strong>Spoken Voice Callouts (TTS)</strong>
                    <small>Spaced algebraic coordinates (&quot;g 8 to f 6&quot;)</small>
                  </span>
                  <input
                    type="checkbox"
                    checked={controller.audioSettings.speechEnabled}
                    onChange={(e) =>
                      controller.updateAudioSettings({ speechEnabled: e.target.checked })
                    }
                  />
                </label>
              </div>

              <div className="field-group">
                <span className="field-label">Announcement Verbosity</span>
                <div className="chip-row">
                  <button
                    type="button"
                    className={`chip-btn ${
                      controller.audioSettings.verbosity === 'guided' ? 'active' : ''
                    }`}
                    onClick={() => controller.updateAudioSettings({ verbosity: 'guided' })}
                  >
                    Guided From→To (&quot;Knight g8 to f6&quot;)
                  </button>
                  <button
                    type="button"
                    className={`chip-btn ${
                      controller.audioSettings.verbosity === 'concise' ? 'active' : ''
                    }`}
                    onClick={() => controller.updateAudioSettings({ verbosity: 'concise' })}
                  >
                    Concise SAN (&quot;Knight f6&quot;)
                  </button>
                </div>
              </div>

              <div className="slider-row">
                <div className="slider-label-line">
                  <label htmlFor="speech-rate">Speech Rate</label>
                  <span className="mono-badge">
                    {controller.audioSettings.speechRate.toFixed(2)}×
                  </span>
                </div>
                <input
                  id="speech-rate"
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

              <div className="slider-row">
                <div className="slider-label-line">
                  <label htmlFor="repeat-interval">Opponent Move Repeat Interval</label>
                  <span className="mono-badge">
                    {(controller.repeatIntervalMs / 1000).toFixed(0)}s
                  </span>
                </div>
                <input
                  id="repeat-interval"
                  type="range"
                  min={3000}
                  max={12000}
                  step={1000}
                  value={controller.repeatIntervalMs}
                  onChange={(e) => controller.setRepeatIntervalMs(Number(e.target.value))}
                />
              </div>

              <button
                type="button"
                className="btn btn-secondary full-width"
                onClick={controller.testVoiceCue}
              >
                <Volume2 size={15} /> Test Voice Callout (&quot;Knight g8 to f6&quot;)
              </button>
            </div>
          )}
        </>
      )}
    </section>
  );
}
