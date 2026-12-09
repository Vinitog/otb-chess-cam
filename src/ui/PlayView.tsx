import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  Camera,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  Flag,
  Globe,
  Hand,
  Handshake,
  KeyRound,
  LogOut,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Undo2,
  UserPlus,
  Volume2,
  X,
  Zap,
} from 'lucide-react';
import { Chess } from 'chess.js';
import type { StartGameConfig, TimeControlConfig } from '../types/index.ts';
import { LICHESS_RECOMMENDED_TIME_CONTROLS } from '../platform/lichess.ts';
import { MAIA3_ELO_MAX, MAIA3_ELO_MIN } from '../platform/maia3.ts';
import type { BoardArrow } from './ChessBoard2D.tsx';
import { ChessBoard2D } from './ChessBoard2D.tsx';
import { CameraAlignCard } from './CameraAlignCard.tsx';
import { buildPgnFromHistory, formatClockMs } from './cameraUtils.ts';
import type { BackLayer } from './backNavigation.ts';
import type { OtbGameController } from './useOtbGameController.ts';

interface PlayViewProps {
  controller: OtbGameController;
  showMaiaEval: boolean;
  onBackLayersChange?: (layers: readonly BackLayer[]) => void;
}

const BOT_TIME_PRESETS: ReadonlyArray<{ label: string; config?: TimeControlConfig }> = [
  { label: '10+5', config: { initialSeconds: 600, incrementSeconds: 5 } },
  { label: '15+10', config: { initialSeconds: 900, incrementSeconds: 10 } },
  { label: 'Untimed', config: undefined },
];

const LICHESS_AI_PRESETS: ReadonlyArray<{ label: string; config: TimeControlConfig }> = [
  { label: '5+3', config: { initialSeconds: 300, incrementSeconds: 3 } },
  { label: '10+5', config: { initialSeconds: 600, incrementSeconds: 5 } },
  { label: '15+10', config: { initialSeconds: 900, incrementSeconds: 10 } },
];

function describeElo(elo: number): string {
  if (elo < 1000) return 'Beginner';
  if (elo < 1400) return 'Casual';
  if (elo < 1800) return 'Club';
  if (elo < 2100) return 'Strong Club';
  return 'Master';
}

export function PlayView({ controller, showMaiaEval, onBackLayersChange }: PlayViewProps) {
  const { snapshot } = controller;

  // Pre-game setup state
  const [botColor, setBotColor] = useState<'white' | 'random' | 'black'>('white');
  const [botTcIdx, setBotTcIdx] = useState<number>(1); // 15+10
  const [lichessMode, setLichessMode] = useState<'seek' | 'ai' | 'challenge'>('seek');
  const [lichessColor, setLichessColor] = useState<'white' | 'random' | 'black'>('random');
  const [lichessSeekIdx, setLichessSeekIdx] = useState<number>(1);
  const [lichessAiLevel, setLichessAiLevel] = useState<number>(3);
  const [lichessAiTcIdx, setLichessAiTcIdx] = useState<number>(2);
  const [lichessFriend, setLichessFriend] = useState<string>('');
  const [showTokenInput, setShowTokenInput] = useState<boolean>(false);
  const [preGameCameraCollapsed, setPreGameCameraCollapsed] = useState<boolean>(false);
  const [preGameManualAdjust, setPreGameManualAdjust] = useState<boolean>(false);

  // Active game UI state
  const [showCameraModal, setShowCameraModal] = useState<boolean>(false);
  const [modalManualAdjust, setModalManualAdjust] = useState<boolean>(false);
  const [showMoreDrawer, setShowMoreDrawer] = useState<boolean>(false);
  const [showLeaveGameConfirm, setShowLeaveGameConfirm] = useState<boolean>(false);
  const [copiedPgn, setCopiedPgn] = useState<boolean>(false);
  const [selectedSimUci, setSelectedSimUci] = useState<string>('');

  const isSimulated = controller.engineId === 'simulated';
  const isIdle = snapshot.phase === 'IDLE';
  const isGameActive = snapshot.phase !== 'IDLE' && snapshot.phase !== 'GAME_OVER';

  // Reset modal/drawer state when returning to IDLE
  useEffect(() => {
    if (isIdle) {
      setShowCameraModal(false);
      setModalManualAdjust(false);
      setShowMoreDrawer(false);
      setShowLeaveGameConfirm(false);
    }
  }, [isIdle]);

  // Synchronize PlayView's ordered UI layers with browser/device Back button navigation
  useEffect(() => {
    if (!onBackLayersChange) return;
    const layers: BackLayer[] = [];

    if (isIdle) {
      const preGameCameraExpanded =
        !isSimulated &&
        controller.cameraActive &&
        (!preGameCameraCollapsed || !controller.isBoardCalibrated || Boolean(controller.aiVisionError));

      if (preGameCameraExpanded) {
        layers.push({
          id: 'pregame-camera-align',
          onBack: () => {
            setPreGameManualAdjust(false);
            if (controller.isBoardCalibrated && !controller.aiVisionError) {
              setPreGameCameraCollapsed(true);
            } else {
              controller.stopCamera();
            }
          },
        });
        if (preGameManualAdjust) {
          layers.push({
            id: 'pregame-manual-corners',
            onBack: () => setPreGameManualAdjust(false),
          });
        }
      }
    } else {
      layers.push({
        id: 'game-screen',
        onBack: () => {
          if (
            snapshot.phase === 'GAME_OVER' ||
            (snapshot.moveHistory.length === 0 &&
              !snapshot.pendingOpponent &&
              !snapshot.pendingOutgoing)
          ) {
            controller.resetGame();
          } else {
            setShowLeaveGameConfirm(true);
          }
        },
      });

      if (showMoreDrawer) {
        layers.push({
          id: 'more-drawer',
          onBack: () => setShowMoreDrawer(false),
        });
      }

      if (showCameraModal) {
        layers.push({
          id: 'camera-modal',
          onBack: () => {
            setModalManualAdjust(false);
            setShowCameraModal(false);
          },
        });
        if (modalManualAdjust) {
          layers.push({
            id: 'modal-manual-corners',
            onBack: () => setModalManualAdjust(false),
          });
        }
      }

      if (showLeaveGameConfirm) {
        layers.push({
          id: 'leave-game-confirm',
          onBack: () => setShowLeaveGameConfirm(false),
        });
      }
    }

    onBackLayersChange(layers);
  }, [
    onBackLayersChange,
    isIdle,
    isSimulated,
    controller.cameraActive,
    controller.isBoardCalibrated,
    controller.aiVisionError,
    controller.stopCamera,
    controller.resetGame,
    preGameCameraCollapsed,
    preGameManualAdjust,
    snapshot.phase,
    snapshot.moveHistory.length,
    snapshot.pendingOpponent,
    snapshot.pendingOutgoing,
    showMoreDrawer,
    showCameraModal,
    modalManualAdjust,
    showLeaveGameConfirm,
  ]);

  const currentTurn = useMemo(() => {
    try {
      return new Chess(snapshot.currentFen).turn();
    } catch {
      return 'w';
    }
  }, [snapshot.currentFen]);

  const playerIsWhite = snapshot.playerColor === 'w';
  const boardOrientation = playerIsWhite ? 'white' : 'black';

  const canTapBoard =
    (snapshot.phase === 'TIME_SCRAMBLE' && currentTurn === snapshot.playerColor) ||
    (isSimulated && snapshot.phase === 'YOUR_TURN' && currentTurn === snapshot.playerColor);

  const handleBoardMoveUci = (uci: string) => {
    if (snapshot.phase === 'TIME_SCRAMBLE') {
      controller.submitManualBoardMove(uci);
    } else if (isSimulated) {
      controller.simInjectPlayerMove(uci);
    }
  };

  const activeArrow: BoardArrow | null = useMemo(() => {
    if (snapshot.pendingOpponent) {
      return {
        from: snapshot.pendingOpponent.move.from,
        to: snapshot.pendingOpponent.move.to,
        color: snapshot.phase === 'MISMATCH_RECOVERY' ? 'rose' : 'amber',
      };
    }
    if (snapshot.pendingOutgoing) {
      return {
        from: snapshot.pendingOutgoing.move.from,
        to: snapshot.pendingOutgoing.move.to,
        color: 'cyan',
      };
    }
    if (snapshot.candidateMove) {
      return {
        from: snapshot.candidateMove.from,
        to: snapshot.candidateMove.to,
        color: 'emerald',
      };
    }
    return null;
  }, [snapshot.pendingOpponent, snapshot.pendingOutgoing, snapshot.candidateMove, snapshot.phase]);

  const lastMove = useMemo(() => {
    const last = snapshot.moveHistory[snapshot.moveHistory.length - 1];
    return last ? { from: last.from, to: last.to } : null;
  }, [snapshot.moveHistory]);

  const pendingMoveSquares = useMemo(() => {
    if (snapshot.pendingOpponent) {
      return {
        from: snapshot.pendingOpponent.move.from,
        to: snapshot.pendingOpponent.move.to,
      };
    }
    if (snapshot.pendingOutgoing) {
      return {
        from: snapshot.pendingOutgoing.move.from,
        to: snapshot.pendingOutgoing.move.to,
      };
    }
    return null;
  }, [snapshot.pendingOpponent, snapshot.pendingOutgoing]);

  const opponentClockMs = snapshot.clock
    ? playerIsWhite
      ? snapshot.clock.btimeMs
      : snapshot.clock.wtimeMs
    : null;
  const playerClockMs = snapshot.clock
    ? playerIsWhite
      ? snapshot.clock.wtimeMs
      : snapshot.clock.btimeMs
    : null;

  const opponentTurnActive =
    isGameActive &&
    (snapshot.phase === 'WAITING_OPPONENT_ONLINE' ||
      (snapshot.phase === 'TIME_SCRAMBLE' && currentTurn !== snapshot.playerColor));
  const playerTurnActive =
    isGameActive &&
    (snapshot.phase === 'YOUR_TURN' ||
      snapshot.phase === 'PENDING_SEND' ||
      snapshot.phase === 'AWAITING_OPPONENT_EXECUTION' ||
      snapshot.phase === 'MISMATCH_RECOVERY' ||
      (snapshot.phase === 'TIME_SCRAMBLE' && currentTurn === snapshot.playerColor));

  const pgnText = useMemo(() => {
    const resultStr =
      snapshot.phase === 'GAME_OVER'
        ? snapshot.winner === 'w'
          ? '1-0'
          : snapshot.winner === 'b'
            ? '0-1'
            : '1/2-1/2'
        : '*';
    const whiteName = playerIsWhite ? 'You' : snapshot.opponentName ?? 'Opponent';
    const blackName = playerIsWhite ? snapshot.opponentName ?? 'Opponent' : 'You';
    return buildPgnFromHistory(snapshot.moveHistory, {
      whiteName,
      blackName,
      result: resultStr,
    });
  }, [snapshot.moveHistory, snapshot.phase, snapshot.winner, snapshot.opponentName, playerIsWhite]);

  const handleCopyPgn = async () => {
    try {
      await navigator.clipboard.writeText(pgnText);
      setCopiedPgn(true);
      setTimeout(() => setCopiedPgn(false), 1800);
    } catch {
      // Ignore clipboard failures
    }
  };

  const movePairs = useMemo(() => {
    const pairs: Array<{ num: number; white?: string; black?: string }> = [];
    for (let i = 0; i < snapshot.moveHistory.length; i += 2) {
      pairs.push({
        num: Math.floor(i / 2) + 1,
        white: snapshot.moveHistory[i]?.san,
        black: snapshot.moveHistory[i + 1]?.san,
      });
    }
    return pairs;
  }, [snapshot.moveHistory]);

  const handleStartBot = () => {
    const preset = BOT_TIME_PRESETS[botTcIdx];
    const config: StartGameConfig = {
      mode: 'local',
      color: botColor,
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
        timeControl: { ...preset.config, rated: false },
      });
    } else if (lichessMode === 'ai') {
      const preset = LICHESS_AI_PRESETS[lichessAiTcIdx];
      void controller.startGame({
        mode: 'ai',
        color: lichessColor,
        aiLevel: lichessAiLevel,
        timeControl: preset.config,
      });
    } else {
      const trimmed = lichessFriend.trim();
      if (!trimmed) return;
      const preset = LICHESS_AI_PRESETS[lichessAiTcIdx];
      void controller.startGame({
        mode: 'challenge',
        color: lichessColor,
        opponentUsername: trimmed,
        timeControl: { ...preset.config, rated: false },
      });
    }
  };

  const undoPercent = snapshot.pendingOutgoing
    ? Math.max(0, Math.min(100, (snapshot.pendingOutgoing.remainingUndoMs / 1500) * 100))
    : 0;
  const isHandDetected = Boolean(snapshot.lastObservation?.isHandPresent);
  const effectiveSimUci =
    selectedSimUci && controller.legalMoves.some((m) => m.uci === selectedSimUci)
      ? selectedSimUci
      : controller.legalMoves[0]?.uci ?? '';

  /* ============================================================================
   * PRE-GAME VIEW: Simple 2-Step Guided Setup (Camera -> Start Game)
   * ========================================================================== */
  if (isIdle) {
    return (
      <div className="flow-container">
        {/* Step 1: Point Camera & Auto-Align */}
        <CameraAlignCard
          controller={controller}
          collapsed={preGameCameraCollapsed}
          onCollapsedChange={setPreGameCameraCollapsed}
          manualAdjust={preGameManualAdjust}
          onManualAdjustChange={setPreGameManualAdjust}
        />

        {/* Step 2: Pick Opponent & Start */}
        <section className="panel flow-card stack-md">
          <div className="panel-header">
            <div className="panel-title-row">
              <span className="step-num">2</span>
              <h3>Start a Game</h3>
            </div>
          </div>

          <div className="segmented-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={controller.platformId === 'maia3'}
              className={`seg-tab ${controller.platformId === 'maia3' ? 'active' : ''}`}
              onClick={() => controller.setPlatformId('maia3')}
            >
              <Bot size={15} /> Play Bot
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={controller.platformId === 'lichess'}
              className={`seg-tab ${controller.platformId === 'lichess' ? 'active' : ''}`}
              onClick={() => controller.setPlatformId('lichess')}
            >
              <Globe size={15} /> Play on Lichess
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
              <div className="slider-row">
                <div className="slider-label-line">
                  <label htmlFor="bot-elo-slider">Bot Strength</label>
                  <span className="mono-badge">
                    {controller.maiaSettings.maiaElo} Elo ·{' '}
                    {describeElo(controller.maiaSettings.maiaElo)}
                  </span>
                </div>
                <input
                  id="bot-elo-slider"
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

              <div className="two-col">
                <div className="field-group">
                  <span className="field-label">Play As</span>
                  <div className="chip-row">
                    {(['white', 'random', 'black'] as const).map((c) => (
                      <button
                        key={c}
                        type="button"
                        className={`chip-btn ${botColor === c ? 'active' : ''}`}
                        onClick={() => setBotColor(c)}
                      >
                        {c[0].toUpperCase() + c.slice(1)}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="field-group">
                  <span className="field-label">Clock</span>
                  <div className="chip-row">
                    {BOT_TIME_PRESETS.map((p, idx) => (
                      <button
                        key={p.label}
                        type="button"
                        className={`chip-btn ${botTcIdx === idx ? 'active' : ''}`}
                        onClick={() => setBotTcIdx(idx)}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {controller.maiaLoadProgress.status !== 'ready' && (
                <div className="subcard stack-xs">
                  <div className="progress-meta-row">
                    <span className="muted-sm">
                      {controller.maiaLoadProgress.status === 'error'
                        ? `Maia-3 23M download failed${controller.maiaLoadProgress.error ? `: ${controller.maiaLoadProgress.error}` : ''}`
                        : controller.maiaLoadProgress.status === 'initializing'
                          ? 'Initializing Maia-3 23M ONNX…'
                          : 'Downloading Maia-3 23M (45.8 MB)…'}
                    </span>
                    {controller.maiaLoadProgress.status === 'error' ? (
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() => void controller.preloadMaiaModel()}
                      >
                        <RefreshCw size={12} /> Retry
                      </button>
                    ) : (
                      <span className="mono-sm">
                        {Math.round(controller.maiaLoadProgress.percent)}%
                      </span>
                    )}
                  </div>
                  {controller.maiaLoadProgress.status !== 'error' && (
                    <div className="progress-track">
                      <div
                        className="progress-fill fill-cyan"
                        style={{
                          width: `${Math.min(100, controller.maiaLoadProgress.percent)}%`,
                        }}
                      />
                    </div>
                  )}
                </div>
              )}

              <button
                type="button"
                className="btn btn-primary btn-lg full-width"
                onClick={handleStartBot}
              >
                <Play size={17} />{' '}
                {controller.maiaLoadProgress.status === 'downloading'
                  ? `Start Game (Loading Maia-3 23M ${Math.round(controller.maiaLoadProgress.percent)}%)`
                  : 'Start Game'}
              </button>
            </div>
          ) : (
            <div className="stack-md">
              {!controller.lichessAuthenticated || !controller.platformConnected ? (
                <div className="stack-sm">
                  <button
                    type="button"
                    className="btn btn-primary btn-lg full-width"
                    onClick={() => void controller.lichessStartOAuth('otb-chess-cam')}
                  >
                    <Globe size={17} /> Sign in with Lichess
                  </button>

                  {!showTokenInput ? (
                    <button
                      type="button"
                      className="text-link-btn"
                      onClick={() => setShowTokenInput(true)}
                    >
                      <KeyRound size={12} /> Or connect with a Personal Access Token
                    </button>
                  ) : (
                    <div className="input-row">
                      <input
                        type="password"
                        className="text-input"
                        placeholder="Lichess Token (lip_...)"
                        value={controller.lichessTokenInput}
                        onChange={(e) => controller.setLichessTokenInput(e.target.value)}
                      />
                      <button
                        type="button"
                        className="btn btn-secondary"
                        disabled={!controller.lichessTokenInput.trim()}
                        onClick={() =>
                          void controller.lichessSaveAndConnectToken(controller.lichessTokenInput)
                        }
                      >
                        Connect
                      </button>
                    </div>
                  )}
                </div>
              ) : (
                <>
                  <div className="subcard row-between">
                    <div className="account-badge">
                      <CheckCircle2 size={15} className="text-emerald" />
                      <strong>{controller.lichessAccount?.username ?? 'Connected'}</strong>
                    </div>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => void controller.lichessLogout()}
                    >
                      <LogOut size={13} /> Sign Out
                    </button>
                  </div>

                  {controller.lichessOngoingGames.length > 0 && (
                    <div className="subcard stack-xs">
                      <span className="field-label">Resume Ongoing Game</span>
                      {controller.lichessOngoingGames.map((g) => (
                        <div key={g.gameId} className="row-between">
                          <span className="muted-sm">
                            vs <strong>{g.opponent?.username ?? 'Opponent'}</strong>
                          </span>
                          <button
                            type="button"
                            className="btn btn-emerald btn-sm"
                            onClick={() => void controller.lichessReconnectOngoing(g.gameId)}
                          >
                            <RefreshCw size={13} /> Resume
                          </button>
                        </div>
                      ))}
                    </div>
                  )}

                  {controller.lichessChallenges.length > 0 && (
                    <div className="subcard stack-xs">
                      <span className="field-label">Incoming Challenges</span>
                      {controller.lichessChallenges.map((c) => (
                        <div key={c.id} className="row-between">
                          <span className="muted-sm">
                            <strong>{c.challenger?.name ?? 'Player'}</strong>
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

                  <div className="chip-row">
                    <button
                      type="button"
                      className={`chip-btn ${lichessMode === 'seek' ? 'active' : ''}`}
                      onClick={() => setLichessMode('seek')}
                    >
                      Quick Match
                    </button>
                    <button
                      type="button"
                      className={`chip-btn ${lichessMode === 'ai' ? 'active' : ''}`}
                      onClick={() => setLichessMode('ai')}
                    >
                      Stockfish AI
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
                    <div className="chip-row">
                      {LICHESS_RECOMMENDED_TIME_CONTROLS.slice(0, 3).map((tc, idx) => (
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
                  )}

                  {lichessMode === 'ai' && (
                    <div className="stack-xs">
                      <div className="slider-row">
                        <div className="slider-label-line">
                          <label htmlFor="lichess-lvl">Stockfish Level</label>
                          <span className="mono-badge">Level {lichessAiLevel}</span>
                        </div>
                        <input
                          id="lichess-lvl"
                          type="range"
                          min={1}
                          max={8}
                          step={1}
                          value={lichessAiLevel}
                          onChange={(e) => setLichessAiLevel(Number(e.target.value))}
                        />
                      </div>
                      <div className="chip-row">
                        {LICHESS_AI_PRESETS.map((tc, idx) => (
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
                    </div>
                  )}

                  {lichessMode === 'challenge' && (
                    <div className="stack-xs">
                      <input
                        type="text"
                        className="text-input"
                        placeholder="Friend's Lichess username"
                        value={lichessFriend}
                        onChange={(e) => setLichessFriend(e.target.value)}
                      />
                      <div className="chip-row">
                        {LICHESS_AI_PRESETS.map((tc, idx) => (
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
                    </div>
                  )}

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

                  {controller.isSeeking ? (
                    <button
                      type="button"
                      className="btn btn-rose btn-lg full-width"
                      onClick={controller.lichessCancelSeek}
                    >
                      Cancel Match Search...
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary btn-lg full-width"
                      disabled={
                        controller.lichessRateLimitSec > 0 ||
                        (lichessMode === 'challenge' && !lichessFriend.trim())
                      }
                      onClick={handleStartLichess}
                    >
                      <Play size={17} /> Start Lichess Game
                    </button>
                  )}
                </>
              )}
            </div>
          )}
        </section>
      </div>
    );
  }

  /* ============================================================================
   * ACTIVE GAME / GAME OVER VIEW: Focused Hands-Free Playing Screen
   * ========================================================================== */
  return (
    <div className="flow-container flow-play">
      {/* Auto-offered Time Scramble prompt when player clock < 60s */}
      {controller.shouldOfferTimeScramble && (
        <div className="scramble-offer-banner" role="alert">
          <div className="scramble-offer-text">
            <Zap size={17} />
            <span>
              <strong>Under 60s left!</strong> Switch to tapping moves on screen?
            </span>
          </div>
          <div className="btn-row">
            <button
              type="button"
              className="btn btn-purple btn-sm"
              onClick={controller.enterTimeScramble}
            >
              Tap Moves
            </button>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={controller.dismissTimeScrambleOffer}
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* ==================== GLANCEABLE STATUS BANNER ==================== */}
      {snapshot.phase === 'AWAITING_OPPONENT_EXECUTION' && snapshot.pendingOpponent && (
        <div className="state-banner banner-amber" role="status" aria-live="polite">
          <div className="banner-eyebrow">
            <span>MOVE OPPONENT&apos;S PIECE ON YOUR BOARD</span>
            <span className="banner-timer">
              {controller.aiVisionBusy === 'escalate'
                ? 'AI verifying...'
                : snapshot.candidateMove
                  ? `Holding ${snapshot.candidateMove.san}...`
                  : controller.repeatCountdownMs > 0
                    ? `Repeat in ${Math.ceil(controller.repeatCountdownMs / 1000)}s`
                    : 'Waiting'}
            </span>
          </div>
          <div className="banner-headline">
            <span className="move-callout">
              {snapshot.pendingOpponent.move.from} → {snapshot.pendingOpponent.move.to}
            </span>{' '}
            <span className="san-callout">({snapshot.pendingOpponent.move.san})</span>
          </div>
          {snapshot.candidateMove && snapshot.stabilityProgress > 0 && (
            <div className="banner-progress-wrap">
              <div className="progress-track">
                <div
                  className="progress-fill fill-emerald"
                  style={{ width: `${Math.round(snapshot.stabilityProgress * 100)}%` }}
                />
              </div>
            </div>
          )}
          <div className="banner-actions">
            <button
              type="button"
              className="btn btn-amber-solid"
              onClick={controller.repeatOpponentAnnouncement}
            >
              <Volume2 size={16} /> Repeat
            </button>
            <button
              type="button"
              className="btn btn-outline-light"
              onClick={controller.confirmOpponentPlacedManually}
            >
              <CheckCircle2 size={16} /> I Placed It
            </button>
          </div>
        </div>
      )}

      {snapshot.phase === 'YOUR_TURN' && (
        <div className="state-banner banner-emerald" role="status" aria-live="polite">
          <div className="banner-eyebrow">
            <span>YOUR TURN</span>
            <span className={`stillness-badge ${isHandDetected ? 'hand' : 'still'}`}>
              {isHandDetected ? (
                <>
                  <Hand size={13} /> Hand in Frame
                </>
              ) : (
                <>
                  <Check size={13} /> Watching Board
                </>
              )}
            </span>
          </div>
          <div className="banner-headline">
            {controller.aiVisionBusy === 'escalate'
              ? 'AI checking move on board...'
              : snapshot.candidateMove
                ? `Holding ${snapshot.candidateMove.san} (${snapshot.candidateMove.from} → ${snapshot.candidateMove.to})...`
                : 'Make your move on the physical board'}
          </div>
          {snapshot.stabilityProgress > 0 && (
            <div className="banner-progress-wrap">
              <div className="progress-track">
                <div
                  className="progress-fill fill-emerald"
                  style={{ width: `${Math.round(snapshot.stabilityProgress * 100)}%` }}
                />
              </div>
            </div>
          )}
        </div>
      )}

      {snapshot.phase === 'PENDING_SEND' && snapshot.pendingOutgoing && (
        <div className="state-banner banner-cyan" role="status" aria-live="assertive">
          <div className="banner-eyebrow">
            <span>
              {snapshot.pendingOutgoing.pausedByHand ? 'PAUSED — HAND DETECTED' : 'SENDING MOVE'}
            </span>
            <span className="banner-timer">
              {(snapshot.pendingOutgoing.remainingUndoMs / 1000).toFixed(1)}s
            </span>
          </div>
          <div className="banner-headline">
            Sending <span className="move-callout">{snapshot.pendingOutgoing.move.san}</span>
          </div>
          <div className="banner-progress-wrap">
            <div className="progress-track">
              <div className="progress-fill fill-amber" style={{ width: `${undoPercent}%` }} />
            </div>
          </div>
          <div className="banner-actions">
            <button
              type="button"
              className="btn btn-rose"
              onClick={controller.cancelPendingSend}
            >
              <Undo2 size={16} /> Cancel
            </button>
          </div>
        </div>
      )}

      {snapshot.phase === 'MISMATCH_RECOVERY' &&
        (() => {
          const aiConfirmedMismatch =
            controller.aiVisionLastResult?.syncKind === 'mismatch' &&
            controller.aiVisionBusy === null &&
            controller.aiVisionLastResult.timestamp >=
              (snapshot.pendingOpponent?.receivedAtMs ?? 0);
          const aiCheckingQuietly =
            !isSimulated &&
            controller.cameraActive &&
            controller.aiVisionSettings.autoEscalateOnUncertain &&
            !controller.aiVisionError &&
            !aiConfirmedMismatch;

          return (
            <div
              className={`state-banner ${aiCheckingQuietly ? 'banner-amber' : 'banner-rose'}`}
              role={aiCheckingQuietly ? 'status' : 'alert'}
              aria-live={aiCheckingQuietly ? 'polite' : 'assertive'}
            >
              <div className="banner-eyebrow">
                <span>
                  {aiCheckingQuietly ? (
                    <>
                      <Sparkles size={14} />{' '}
                      {controller.aiVisionBusy === 'escalate'
                        ? 'AI VERIFYING BOARD'
                        : 'CHECKING BOARD WITH AI'}
                    </>
                  ) : (
                    <>
                      <AlertTriangle size={14} /> BOARD MISMATCH
                    </>
                  )}
                </span>
              </div>
              <div className="banner-headline">
                {aiCheckingQuietly
                  ? `Verifying ${snapshot.pendingOpponent?.move.san ?? 'move'} on the board...`
                  : (aiConfirmedMismatch && controller.aiVisionLastResult?.hint) ||
                    snapshot.mismatch?.hint ||
                    'Board does not match expected position'}
              </div>
              <div className="banner-actions">
                {controller.cameraActive && !isSimulated && (
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={controller.aiVisionBusy !== null}
                    onClick={() => void controller.aiResyncBoard({ alsoRecalibrate: true })}
                  >
                    <Sparkles size={16} />{' '}
                    {controller.aiVisionBusy ? 'Checking...' : 'AI Re-sync Board'}
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-outline-light"
                  onClick={controller.confirmOpponentPlacedManually}
                >
                  <CheckCircle2 size={16} /> {aiCheckingQuietly ? 'I Placed It' : 'I Fixed It'}
                </button>
              </div>
            </div>
          );
        })()}

      {snapshot.phase === 'TIME_SCRAMBLE' && (
        <div className="state-banner banner-purple" role="status">
          <div className="banner-eyebrow">
            <span>
              <Zap size={14} /> TAP-TO-MOVE MODE
            </span>
          </div>
          <div className="banner-headline">
            {currentTurn === snapshot.playerColor
              ? 'Tap a piece and destination square'
              : 'Waiting for opponent...'}
          </div>
          <div className="banner-actions">
            <button
              type="button"
              className="btn btn-outline-light"
              onClick={controller.exitTimeScramble}
            >
              <Camera size={15} /> Back to Camera
            </button>
          </div>
        </div>
      )}

      {snapshot.phase === 'WAITING_OPPONENT_ONLINE' && (
        <div className="state-banner banner-indigo" role="status">
          <div className="banner-eyebrow">
            <span>OPPONENT THINKING</span>
          </div>
          <div className="banner-headline">
            Waiting for {snapshot.opponentName ?? 'Opponent'}...
          </div>
        </div>
      )}

      {snapshot.phase === 'GAME_OVER' && (
        <div className="state-banner banner-neutral" role="status">
          <div className="banner-eyebrow">
            <span>GAME OVER</span>
            <span>{snapshot.status?.toUpperCase()}</span>
          </div>
          <div className="banner-headline">
            {snapshot.winner === snapshot.playerColor
              ? 'You Won!'
              : snapshot.winner
                ? 'Opponent Won'
                : 'Game Drawn'}
          </div>
          <div className="banner-actions">
            <button type="button" className="btn btn-primary" onClick={controller.resetGame}>
              <RotateCcw size={15} /> New Game
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void handleCopyPgn()}
            >
              <Copy size={15} /> {copiedPgn ? 'Copied PGN!' : 'Copy PGN'}
            </button>
          </div>
        </div>
      )}

      {/* ==================== BOARD & CLOCKS ==================== */}
      <div className="board-stage">
        <div className={`clock-strip ${opponentTurnActive ? 'is-active' : ''}`}>
          <div className="player-meta">
            <span className={`color-dot ${playerIsWhite ? 'dot-black' : 'dot-white'}`} />
            <div>
              <strong>{snapshot.opponentName ?? 'Opponent'}</strong>
              {snapshot.opponentRating && (
                <span className="rating-tag">{snapshot.opponentRating}</span>
              )}
            </div>
          </div>
          <div
            className={`clock-readout ${
              opponentClockMs !== null && opponentClockMs < 60_000 ? 'low-time' : ''
            }`}
          >
            <Clock size={14} />
            <span>{formatClockMs(opponentClockMs)}</span>
          </div>
        </div>

        {showMaiaEval && controller.platformId === 'maia3' && controller.maiaEval && (
          <div className="maia-eval-card">
            <div className="maia-eval-header">
              <span className="maia-eval-title">
                <Sparkles size={13} /> Win Probability
              </span>
              <span className="mono-sm">
                W {Math.round(controller.maiaEval.whiteWinProb * 100)}% · D{' '}
                {Math.round(controller.maiaEval.drawProb * 100)}%
              </span>
            </div>
            <div className="eval-bar-track">
              <div
                className="eval-bar-white"
                style={{ width: `${Math.round(controller.maiaEval.whiteWinProb * 100)}%` }}
              />
            </div>
          </div>
        )}

        <ChessBoard2D
          fen={snapshot.currentFen}
          orientation={boardOrientation}
          interactive={canTapBoard}
          legalMoves={controller.legalMoves}
          onMoveUci={handleBoardMoveUci}
          arrow={activeArrow}
          lastMove={lastMove}
          pendingMove={pendingMoveSquares}
          mismatchSquares={snapshot.mismatch?.wrongSquares}
          interactionHint={
            snapshot.phase === 'TIME_SCRAMBLE'
              ? 'Tap a piece and destination square to move immediately.'
              : isSimulated && canTapBoard
                ? 'Simulator: tap a piece to simulate moving it on your board.'
                : undefined
          }
        />

        <div className={`clock-strip ${playerTurnActive ? 'is-active' : ''}`}>
          <div className="player-meta">
            <span className={`color-dot ${playerIsWhite ? 'dot-white' : 'dot-black'}`} />
            <strong>You ({playerIsWhite ? 'White' : 'Black'})</strong>
          </div>
          <div
            className={`clock-readout ${
              playerClockMs !== null && playerClockMs < 60_000 ? 'low-time' : ''
            }`}
          >
            <Clock size={14} />
            <span>{formatClockMs(playerClockMs)}</span>
          </div>
        </div>

        {/* AI Re-sync Feedback Strip */}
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

        {controller.aiVisionLastResult &&
          controller.aiVisionLastResult.mode !== 'calibrate' &&
          controller.aiVisionLastResult.hint && (
            <div
              className={`inline-alert ${
                controller.aiVisionLastResult.syncKind === 'mismatch'
                  ? 'alert-amber'
                  : 'alert-emerald'
              }`}
            >
              <div>
                <strong>AI Sync:</strong> {controller.aiVisionLastResult.hint}
              </div>
              {controller.aiVisionLastResult.syncKind === 'matched_legal_move' &&
                controller.aiVisionLastResult.matchedLegalMove &&
                snapshot.phase === 'YOUR_TURN' && (
                  <button
                    type="button"
                    className="btn btn-emerald btn-sm"
                    onClick={() =>
                      controller.submitManualBoardMove(
                        controller.aiVisionLastResult!.matchedLegalMove!.uci
                      )
                    }
                  >
                    Apply {controller.aiVisionLastResult.matchedLegalMove.san}
                  </button>
                )}
            </div>
          )}

        {/* Compact Mid-Game Action Bar */}
        {isGameActive && (
          <div className="game-action-bar">
            {!isSimulated && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={!controller.cameraActive || controller.aiVisionBusy !== null}
                onClick={() => void controller.aiResyncBoard({ alsoRecalibrate: true })}
              >
                <Sparkles size={14} />{' '}
                {controller.aiVisionBusy === 'escalate'
                  ? 'AI Checking...'
                  : controller.aiVisionBusy
                    ? 'Syncing...'
                    : 'AI Re-sync'}
              </button>
            )}

            {!isSimulated && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setShowCameraModal(true)}
              >
                <Camera size={14} /> Camera
              </button>
            )}

            {snapshot.phase !== 'TIME_SCRAMBLE' ? (
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={controller.enterTimeScramble}
              >
                <Zap size={14} /> Tap Moves
              </button>
            ) : (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={controller.exitTimeScramble}
              >
                <Camera size={14} /> Use Camera
              </button>
            )}

            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => setShowMoreDrawer((v) => !v)}
            >
              More {showMoreDrawer ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            </button>
          </div>
        )}

        {/* Collapsible Secondary Controls (Draw, Resign, Moves, Captions) */}
        {showMoreDrawer && (
          <div className="panel stack-sm">
            {isGameActive && (
              <div className="btn-row">
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => void controller.offerDraw()}
                >
                  <Handshake size={14} /> Offer Draw
                </button>
                {snapshot.moveHistory.length < 2 ? (
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => void controller.abortGame()}
                  >
                    <RotateCcw size={14} /> Abort
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-rose-outline btn-sm"
                    onClick={() => void controller.resignGame()}
                  >
                    <Flag size={14} /> Resign
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  disabled={snapshot.moveHistory.length === 0}
                  onClick={() => void handleCopyPgn()}
                >
                  <Copy size={14} /> {copiedPgn ? 'Copied!' : 'Copy PGN'}
                </button>
              </div>
            )}

            {movePairs.length > 0 && (
              <div className="stack-xs">
                <span className="field-label">Moves ({snapshot.moveHistory.length} ply)</span>
                <div className="moves-compact-list">
                  {movePairs.map((pair) => (
                    <span key={pair.num} className="move-pair-chip">
                      {pair.num}. {pair.white ?? ''} {pair.black ?? ''}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {controller.audioLog.length > 0 && (
              <div className="stack-xs">
                <div className="row-between">
                  <span className="field-label">Recent Voice Callouts</span>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={controller.clearAudioLog}
                  >
                    Clear
                  </button>
                </div>
                <div className="caption-feed caption-feed-compact">
                  {[...controller.audioLog]
                    .reverse()
                    .slice(0, 5)
                    .map((entry) => (
                      <div key={entry.id} className="muted-sm">
                        {entry.text}
                      </div>
                    ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Simulator Dock — ONLY visible when user explicitly enabled Simulator mode */}
      {isSimulated && (
        <section className="panel sim-dock">
          <div className="panel-header">
            <div className="panel-title-row">
              <Sparkles size={15} className="text-cyan" />
              <h3>Simulator Controls</h3>
            </div>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={() => void controller.selectVisionEngine('hybrid-neural')}
            >
              Switch to Camera
            </button>
          </div>

          <div className="input-row">
            <select
              className="select-input"
              aria-label="Choose a legal move to simulate"
              value={effectiveSimUci}
              onChange={(e) => setSelectedSimUci(e.target.value)}
              disabled={controller.legalMoves.length === 0 || !isGameActive}
            >
              {controller.legalMoves.length === 0 ? (
                <option value="">No legal moves</option>
              ) : (
                controller.legalMoves.map((m) => (
                  <option key={m.uci} value={m.uci}>
                    {m.san} ({m.from} → {m.to})
                  </option>
                ))
              )}
            </select>
            <button
              type="button"
              className="btn btn-emerald btn-sm"
              disabled={!isGameActive || !effectiveSimUci || snapshot.phase !== 'YOUR_TURN'}
              onClick={() => controller.simInjectPlayerMove(effectiveSimUci)}
            >
              Move
            </button>
          </div>

          <div className="sim-btn-grid">
            <button
              type="button"
              className="btn btn-emerald-outline btn-sm"
              disabled={!snapshot.pendingOpponent}
              onClick={controller.simPlaceOpponentCorrectly}
            >
              <CheckCircle2 size={14} /> Place Opponent Move
            </button>
            <button
              type="button"
              className="btn btn-rose-outline btn-sm"
              disabled={!snapshot.pendingOpponent}
              onClick={controller.simPlaceOpponentWrongSquare}
            >
              <ShieldAlert size={14} /> Wrong Square
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => controller.simToggleHand(!controller.simHandPresent)}
            >
              <Hand size={14} /> {controller.simHandPresent ? 'Remove Hand' : 'Hold Hand'}
            </button>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={controller.simUndoToReference}
            >
              <Undo2 size={14} /> Put Back
            </button>
          </div>
        </section>
      )}

      {/* Mid-Game Quick Camera & Re-Align Modal */}
      {showCameraModal && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Camera alignment"
          onClick={(e) => {
            if (e.target === e.currentTarget) {
              setModalManualAdjust(false);
              setShowCameraModal(false);
            }
          }}
        >
          <div className="modal-sheet">
            <div className="modal-header">
              <div className="panel-title-row">
                <Camera size={16} className="text-cyan" />
                <h3>Camera &amp; Board Alignment</h3>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={() => {
                  setModalManualAdjust(false);
                  setShowCameraModal(false);
                }}
                aria-label="Close camera preview"
              >
                <X size={18} />
              </button>
            </div>
            <div className="modal-body">
              <CameraAlignCard
                controller={controller}
                alwaysExpanded
                manualAdjust={modalManualAdjust}
                onManualAdjustChange={setModalManualAdjust}
                onDone={() => {
                  setModalManualAdjust(false);
                  setShowCameraModal(false);
                }}
              />
            </div>
          </div>
        </div>
      )}

      {/* Back-button guard while an active game is in progress */}
      {showLeaveGameConfirm && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Leave current game"
          onClick={(e) => {
            if (e.target === e.currentTarget) setShowLeaveGameConfirm(false);
          }}
        >
          <div className="modal-sheet">
            <div className="modal-header">
              <div className="panel-title-row">
                <AlertTriangle size={16} className="text-amber" />
                <h3>Leave Current Game?</h3>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setShowLeaveGameConfirm(false)}
                aria-label="Stay in game"
              >
                <X size={18} />
              </button>
            </div>
            <div className="modal-body stack-md">
              <p className="muted-sm">
                Return to the home screen?{' '}
                {controller.platformId === 'lichess'
                  ? 'Your Lichess game stays active online and can be resumed from the home screen.'
                  : 'This will end the current bot game session.'}
              </p>
              <div className="btn-row">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setShowLeaveGameConfirm(false)}
                >
                  Stay in Game
                </button>
                <button
                  type="button"
                  className="btn btn-rose"
                  onClick={() => {
                    setShowLeaveGameConfirm(false);
                    controller.resetGame();
                  }}
                >
                  Return to Home
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
