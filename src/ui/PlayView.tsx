import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  Download,
  ExternalLink,
  Flag,
  Globe,
  Hand,
  Handshake,
  KeyRound,
  LogOut,
  Play,
  RefreshCw,
  RotateCcw,
  Share2,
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
import type { BoardArrow, BoardTheme } from './ChessBoard2D.tsx';
import { ChessBoard2D } from './ChessBoard2D.tsx';
import { CameraAlignCard } from './CameraAlignCard.tsx';
import { formatClockMs } from './cameraUtils.ts';
import {
  buildGamePgn,
  buildLichessOpenUrl,
  buildPgnFileName,
  buildShareText,
  CHESS_COM_ANALYSIS_URL,
  copyText,
  downloadTextFile,
  shareGameText,
} from './gameExport.ts';
import {
  computeMaterialState,
  formatGameStatus,
  type CapturedPieceType,
} from './materialUtils.ts';
import type { BackLayer } from './backNavigation.ts';
import type { OtbGameController } from './useOtbGameController.ts';

export interface PlayViewProps {
  controller: OtbGameController;
  boardTheme?: BoardTheme;
  onBackLayersChange?: (layers: readonly BackLayer[]) => void;
}

interface ScopedStartConfig {
  platformId: OtbGameController['platformId'];
  config: StartGameConfig;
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

function CapturedPieceIcon({ piece, color }: { piece: CapturedPieceType; color: 'w' | 'b' }) {
  const fill = color === 'w' ? '#e2e8f0' : '#475569';
  const stroke = color === 'w' ? '#0f172a' : '#cbd5e1';

  switch (piece) {
    case 'q':
      return (
        <svg viewBox="0 0 24 24" className="captured-piece-svg" aria-hidden="true">
          <path
            d="M4 18h16v2H4v-2zm1-2L3 8l4.5 3.5L12 5l4.5 6.5L21 8l-2 8H5z"
            fill={fill}
            stroke={stroke}
            strokeWidth="1.5"
            strokeLinejoin="round"
          />
        </svg>
      );
    case 'r':
      return (
        <svg viewBox="0 0 24 24" className="captured-piece-svg" aria-hidden="true">
          <path
            d="M5 19h14v2H5v-2zm2-2l1-7H6V5h3v2h2V5h2v2h2V5h3v5h-2l1 7H7z"
            fill={fill}
            stroke={stroke}
            strokeWidth="1.5"
            strokeLinejoin="round"
          />
        </svg>
      );
    case 'b':
      return (
        <svg viewBox="0 0 24 24" className="captured-piece-svg" aria-hidden="true">
          <path
            d="M6 19h12v2H6v-2zm2-2c0-3 2-5 4-9 2 4 4 6 4 9H8zm4-11a2 2 0 1 1 0-4 2 2 0 0 1 0 4z"
            fill={fill}
            stroke={stroke}
            strokeWidth="1.5"
            strokeLinejoin="round"
          />
        </svg>
      );
    case 'n':
      return (
        <svg viewBox="0 0 24 24" className="captured-piece-svg" aria-hidden="true">
          <path
            d="M5 19h14v2H5v-2zm2-2c0-4 3-5 3-8-2 0-3 1-4 1l2-5 4-2 2 2c2 1 3 4 3 12H7z"
            fill={fill}
            stroke={stroke}
            strokeWidth="1.5"
            strokeLinejoin="round"
          />
        </svg>
      );
    case 'p':
      return (
        <svg viewBox="0 0 24 24" className="captured-piece-svg" aria-hidden="true">
          <path
            d="M6 19h12v2H6v-2zm2-2c0-3 1.8-4.5 2.8-5.5a3 3 0 1 1 2.4 0C14.2 12.5 16 14 16 17H8z"
            fill={fill}
            stroke={stroke}
            strokeWidth="1.5"
            strokeLinejoin="round"
          />
        </svg>
      );
  }
}

function CapturedMaterialStrip({
  pieces,
  capturedColor,
  advantage,
}: {
  pieces: readonly CapturedPieceType[];
  capturedColor: 'w' | 'b';
  advantage: number;
}) {
  if (pieces.length === 0 && advantage <= 0) return null;
  return (
    <div
      className="captured-strip"
      aria-label={advantage > 0 ? `Material advantage plus ${advantage}` : 'Captured pieces'}
    >
      {pieces.length > 0 && (
        <span className="captured-pieces">
          {pieces.map((p, idx) => (
            <CapturedPieceIcon key={`${p}-${idx}`} piece={p} color={capturedColor} />
          ))}
        </span>
      )}
      {advantage > 0 && <span className="material-diff">+{advantage}</span>}
    </div>
  );
}

export function PlayView({
  controller,
  boardTheme = 'green',
  onBackLayersChange,
}: PlayViewProps) {
  const { snapshot } = controller;

  // Pre-game setup state
  const [botColor, setBotColor] = useState<'white' | 'random' | 'black'>('white');
  const [botTcIdx, setBotTcIdx] = useState<number>(1); // 15+10
  const [lichessMode, setLichessMode] = useState<'seek' | 'ai' | 'challenge'>('seek');
  const [lichessRated, setLichessRated] = useState<boolean>(false);
  const [lichessColor, setLichessColor] = useState<'white' | 'random' | 'black'>('random');
  const [lichessSeekIdx, setLichessSeekIdx] = useState<number>(1);
  const [lichessAiLevel, setLichessAiLevel] = useState<number>(3);
  const [lichessAiTcIdx, setLichessAiTcIdx] = useState<number>(2);
  const [lichessFriend, setLichessFriend] = useState<string>('');
  const [showTokenInput, setShowTokenInput] = useState<boolean>(false);
  const [preGameCameraCollapsed, setPreGameCameraCollapsed] = useState<boolean>(false);
  const [preGameManualAdjust, setPreGameManualAdjust] = useState<boolean>(false);
  const [pendingAutoStartConfig, setPendingAutoStartConfig] = useState<ScopedStartConfig | null>(
    null
  );
  const [step2Highlight, setStep2Highlight] = useState<boolean>(false);

  const lastStartConfigRef = useRef<ScopedStartConfig | null>(null);
  const pendingAutoStartRef = useRef<ScopedStartConfig | null>(null);
  const platformIdRef = useRef<OtbGameController['platformId']>(controller.platformId);
  const step2HighlightTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  pendingAutoStartRef.current = pendingAutoStartConfig;
  platformIdRef.current = controller.platformId;

  // Active game UI state
  const [showCameraModal, setShowCameraModal] = useState<boolean>(false);
  const [modalManualAdjust, setModalManualAdjust] = useState<boolean>(false);
  const [showMoreDrawer, setShowMoreDrawer] = useState<boolean>(false);
  const [showLeaveGameConfirm, setShowLeaveGameConfirm] = useState<boolean>(false);
  /** Short-lived confirmation for export actions ("pgn", "id", "shared", ...). */
  const [exportFlash, setExportFlash] = useState<string | null>(null);
  const copiedPgn = exportFlash === 'pgn';
  const [dismissedAiSyncTs, setDismissedAiSyncTs] = useState<number | null>(null);
  const [selectedSimUci, setSelectedSimUci] = useState<string>('');

  const isSimulated = controller.engineId === 'simulated';
  const isIdle = snapshot.phase === 'IDLE';
  const isGameActive = snapshot.phase !== 'IDLE' && snapshot.phase !== 'GAME_OVER';

  // Cleanup timers on unmount
  useEffect(() => {
    return () => {
      if (step2HighlightTimerRef.current) {
        clearTimeout(step2HighlightTimerRef.current);
      }
      if (copyTimerRef.current) {
        clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  // Reset modal state when returning to IDLE, and clear queued auto-start once game begins
  useEffect(() => {
    if (isIdle) {
      setShowCameraModal(false);
      setModalManualAdjust(false);
      setShowLeaveGameConfirm(false);
    } else {
      pendingAutoStartRef.current = null;
      setPendingAutoStartConfig(null);
    }
  }, [isIdle]);

  // Collapse More drawer whenever the game is no longer active (including GAME_OVER)
  useEffect(() => {
    if (!isGameActive) {
      setShowMoreDrawer(false);
    }
  }, [isGameActive]);

  // Clear pending auto-start if user switches to Simulator mode or switches platform tab
  useEffect(() => {
    if (isSimulated && pendingAutoStartRef.current) {
      pendingAutoStartRef.current = null;
      setPendingAutoStartConfig(null);
    }
  }, [isSimulated]);

  useEffect(() => {
    if (
      pendingAutoStartRef.current &&
      pendingAutoStartRef.current.platformId !== controller.platformId
    ) {
      pendingAutoStartRef.current = null;
      setPendingAutoStartConfig(null);
    }
  }, [controller.platformId]);

  useEffect(() => {
    if (controller.cameraError && pendingAutoStartRef.current) {
      pendingAutoStartRef.current = null;
      setPendingAutoStartConfig(null);
    }
  }, [controller.cameraError]);

  // Escape key closes PlayView modals cleanly
  useEffect(() => {
    if (!showCameraModal && !showLeaveGameConfirm) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (showLeaveGameConfirm) {
        setShowLeaveGameConfirm(false);
      } else if (modalManualAdjust) {
        setModalManualAdjust(false);
      } else if (showCameraModal) {
        setShowCameraModal(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [showCameraModal, showLeaveGameConfirm, modalManualAdjust]);

  // Auto-dismiss non-error, non-actionable transient AI sync feedback after 3.8s
  const rawAiSyncResult = controller.aiVisionLastResult;
  const isStaleAiSyncResult = Boolean(
    rawAiSyncResult &&
      ((rawAiSyncResult.fen !== undefined && rawAiSyncResult.fen !== snapshot.currentFen) ||
        (rawAiSyncResult.gameId !== undefined && rawAiSyncResult.gameId !== snapshot.gameId))
  );
  const activeAiSyncResult =
    rawAiSyncResult &&
    rawAiSyncResult.mode !== 'calibrate' &&
    rawAiSyncResult.hint &&
    !isStaleAiSyncResult
      ? rawAiSyncResult
      : null;

  const isActionableAiSync = Boolean(
    activeAiSyncResult &&
      (activeAiSyncResult.syncKind === 'mismatch' ||
        (activeAiSyncResult.syncKind === 'matched_legal_move' &&
          activeAiSyncResult.matchedLegalMove &&
          snapshot.phase === 'YOUR_TURN'))
  );

  useEffect(() => {
    if (!activeAiSyncResult || isActionableAiSync) return;
    const ts = activeAiSyncResult.timestamp;
    const timer = setTimeout(() => {
      setDismissedAiSyncTs(ts);
    }, 3800);
    return () => clearTimeout(timer);
  }, [activeAiSyncResult, isActionableAiSync]);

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
            pendingAutoStartRef.current = null;
            setPendingAutoStartConfig(null);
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
            onBack: () => {
              setPreGameManualAdjust(false);
              if (controller.isBoardCalibrated) {
                pendingAutoStartRef.current = null;
                setPendingAutoStartConfig(null);
              }
            },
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

  const materialState = useMemo(
    () => computeMaterialState(snapshot.currentFen),
    [snapshot.currentFen]
  );

  const playerIsWhite = snapshot.playerColor === 'w';
  const boardOrientation = playerIsWhite ? 'white' : 'black';

  const opponentCaptured = playerIsWhite
    ? materialState.capturedByBlack
    : materialState.capturedByWhite;
  const opponentCapturedColor: 'w' | 'b' = playerIsWhite ? 'w' : 'b';
  const opponentAdvantage = playerIsWhite
    ? Math.max(0, -materialState.whiteAdvantage)
    : Math.max(0, materialState.whiteAdvantage);

  const playerCaptured = playerIsWhite
    ? materialState.capturedByWhite
    : materialState.capturedByBlack;
  const playerCapturedColor: 'w' | 'b' = playerIsWhite ? 'b' : 'w';
  const playerAdvantage = playerIsWhite
    ? Math.max(0, materialState.whiteAdvantage)
    : Math.max(0, -materialState.whiteAdvantage);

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

  const pgnText = useMemo(
    () => buildGamePgn(snapshot, { platformId: controller.platformId }),
    [snapshot, controller.platformId]
  );
  const lichessOpen = useMemo(
    () => buildLichessOpenUrl(snapshot, controller.platformId),
    [snapshot, controller.platformId]
  );

  const flashExport = (key: string) => {
    setExportFlash(key);
    if (copyTimerRef.current) {
      clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = setTimeout(() => {
      setExportFlash(null);
      copyTimerRef.current = null;
    }, 1800);
  };

  const handleCopyPgn = async () => {
    flashExport((await copyText(pgnText)) ? 'pgn' : 'copy-failed');
  };

  const handleCopyGameId = async () => {
    if (snapshot.gameId) flashExport((await copyText(snapshot.gameId)) ? 'id' : 'copy-failed');
  };

  const handleShareGame = async () => {
    const outcome = await shareGameText(
      'Overboard game',
      buildShareText(snapshot.gameId, pgnText)
    );
    if (outcome) flashExport(outcome);
  };

  const handleDownloadPgn = () => {
    downloadTextFile(buildPgnFileName(snapshot.gameId), pgnText);
    flashExport('download');
  };

  /** Chess.com has no deep-link import: copy the PGN, then open its analysis board to paste. */
  const handleOpenChessCom = () => {
    void handleCopyPgn();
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

  const launchOrQueueGame = (
    platformId: OtbGameController['platformId'],
    config: StartGameConfig
  ) => {
    const scoped: ScopedStartConfig = { platformId, config };
    lastStartConfigRef.current = scoped;
    if (!isSimulated && !controller.isBoardCalibrated) {
      pendingAutoStartRef.current = scoped;
      setPendingAutoStartConfig(scoped);
      setPreGameCameraCollapsed(false);
      setPreGameManualAdjust(false);
      if (!controller.cameraActive) {
        void controller.startCamera();
      }
      if (typeof window !== 'undefined' && typeof window.scrollTo === 'function') {
        window.scrollTo({ top: 0, behavior: 'smooth' });
      }
      return;
    }
    pendingAutoStartRef.current = null;
    setPendingAutoStartConfig(null);
    void controller.startGame(config);
  };

  const handlePreGameAutoLocked = () => {
    const queued = pendingAutoStartRef.current;
    if (queued) {
      pendingAutoStartRef.current = null;
      setPendingAutoStartConfig(null);
      if (queued.platformId === platformIdRef.current) {
        void controller.startGame(queued.config);
        return;
      }
    }
    setPreGameCameraCollapsed(true);
    setStep2Highlight(true);
    if (step2HighlightTimerRef.current) {
      clearTimeout(step2HighlightTimerRef.current);
    }
    step2HighlightTimerRef.current = setTimeout(() => {
      setStep2Highlight(false);
      step2HighlightTimerRef.current = null;
    }, 1500);
  };

  const handleCancelPendingAutoStart = () => {
    pendingAutoStartRef.current = null;
    setPendingAutoStartConfig(null);
  };

  const handleStartBot = () => {
    const preset = BOT_TIME_PRESETS[botTcIdx];
    const config: StartGameConfig = {
      mode: 'local',
      color: botColor,
      elo: controller.maiaSettings.maiaElo,
      timeControl: preset?.config,
    };
    launchOrQueueGame('maia3', config);
  };

  const handleStartLichess = () => {
    if (lichessMode === 'seek') {
      const preset = LICHESS_RECOMMENDED_TIME_CONTROLS[lichessSeekIdx];
      launchOrQueueGame('lichess', {
        mode: 'seek',
        color: lichessColor,
        timeControl: { ...preset.config, rated: lichessRated },
      });
    } else if (lichessMode === 'ai') {
      const preset = LICHESS_AI_PRESETS[lichessAiTcIdx];
      launchOrQueueGame('lichess', {
        mode: 'ai',
        color: lichessColor,
        aiLevel: lichessAiLevel,
        timeControl: preset.config,
      });
    } else {
      const trimmed = lichessFriend.trim();
      if (!trimmed) return;
      const preset = LICHESS_AI_PRESETS[lichessAiTcIdx];
      launchOrQueueGame('lichess', {
        mode: 'challenge',
        color: lichessColor,
        opponentUsername: trimmed,
        timeControl: { ...preset.config, rated: false },
      });
    }
  };

  const handleRematch = () => {
    const last = lastStartConfigRef.current;
    if (last && last.platformId === controller.platformId) {
      void controller.startGame(last.config);
    } else {
      controller.resetGame();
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
          onAutoLocked={handlePreGameAutoLocked}
          pendingAutoStartLabel={
            pendingAutoStartConfig ? 'Starting game as soon as board locks…' : null
          }
          onCancelPendingAutoStart={
            pendingAutoStartConfig ? handleCancelPendingAutoStart : undefined
          }
        />

        {/* Pre-game starting board verification banner (runs before clock/game starts) */}
        {controller.isBoardCalibrated &&
          controller.boardSetupCheck.gameId === null &&
          controller.boardSetupCheck.status === 'checking' && (
            <div className="state-banner banner-indigo banner-enter" role="status">
              <div className="banner-eyebrow">
                <span>
                  <Sparkles size={14} />{' '}
                  {controller.pendingStartGameConfig
                    ? 'VERIFYING BOARD BEFORE STARTING CLOCK'
                    : 'PRE-CHECKING STARTING BOARD'}
                </span>
              </div>
              <div className="banner-headline">
                {controller.boardSetupCheck.hint ||
                  'Verifying all pieces are on their starting squares...'}
              </div>
              {controller.pendingStartGameConfig && (
                <div className="banner-actions">
                  <button
                    type="button"
                    className="btn btn-outline-light"
                    onClick={controller.dismissBoardSetupCheck}
                  >
                    <CheckCircle2 size={15} /> Start Anyway
                  </button>
                  <button
                    type="button"
                    className="btn btn-outline-light"
                    onClick={controller.cancelPendingStartGame}
                  >
                    <X size={15} /> Cancel
                  </button>
                </div>
              )}
            </div>
          )}

        {controller.isBoardCalibrated &&
          controller.boardSetupCheck.gameId === null &&
          controller.boardSetupCheck.status === 'mismatch' && (
            <div className="state-banner banner-rose banner-enter" role="alert">
              <div className="banner-eyebrow">
                <span>
                  <AlertTriangle size={14} /> CHECK STARTING BOARD SETUP
                </span>
                <span className="banner-timer">
                  {controller.pendingStartGameConfig
                    ? 'Clock paused · Auto-starts when fixed'
                    : 'Auto-checks when fixed'}
                </span>
              </div>
              <div className="banner-headline">
                {controller.boardSetupCheck.hint ||
                  'Physical board does not match the starting position.'}
              </div>
              <div className="banner-actions">
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={controller.aiVisionBusy !== null}
                  onClick={() => void controller.recheckBoardSetup()}
                >
                  <RefreshCw size={15} />{' '}
                  {controller.aiVisionBusy ? 'Checking…' : 'Re-check Setup'}
                </button>
                <button
                  type="button"
                  className="btn btn-outline-light"
                  onClick={controller.dismissBoardSetupCheck}
                >
                  <CheckCircle2 size={15} />{' '}
                  {controller.pendingStartGameConfig ? 'Start Anyway' : 'Looks Good'}
                </button>
                {controller.pendingStartGameConfig && (
                  <button
                    type="button"
                    className="btn btn-outline-light"
                    onClick={controller.cancelPendingStartGame}
                  >
                    <X size={15} /> Cancel
                  </button>
                )}
              </div>
            </div>
          )}

        {/* Step 2: Pick Opponent & Start */}
        <section
          className={`panel flow-card stack-md ${step2Highlight ? 'step-highlight-pulse' : ''}`}
        >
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
              onClick={() => {
                handleCancelPendingAutoStart();
                controller.setPlatformId('maia3');
              }}
            >
              <Bot size={15} /> Play Bot
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={controller.platformId === 'lichess'}
              className={`seg-tab ${controller.platformId === 'lichess' ? 'active' : ''}`}
              onClick={() => {
                handleCancelPendingAutoStart();
                controller.setPlatformId('lichess');
              }}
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
                  <div className="chip-row" role="group" aria-label="Play as color">
                    {(['white', 'random', 'black'] as const).map((c) => (
                      <button
                        key={c}
                        type="button"
                        aria-pressed={botColor === c}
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
                  <div className="chip-row" role="group" aria-label="Bot clock time control">
                    {BOT_TIME_PRESETS.map((p, idx) => (
                      <button
                        key={p.label}
                        type="button"
                        aria-pressed={botTcIdx === idx}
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
                        ? `Bot engine download failed${controller.maiaLoadProgress.error ? `: ${controller.maiaLoadProgress.error}` : ''}`
                        : controller.maiaLoadProgress.status === 'initializing'
                          ? 'Starting bot engine…'
                          : 'Preparing human-like bot…'}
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
                {pendingAutoStartConfig
                  ? 'Aligning Board to Start…'
                  : controller.maiaLoadProgress.status === 'downloading'
                    ? 'Start Game (Preparing bot…)'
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
                    onClick={() => void controller.lichessStartOAuth('overboard')}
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
                      onClick={() => {
                        handleCancelPendingAutoStart();
                        void controller.lichessLogout();
                      }}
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
                            onClick={() => {
                              handleCancelPendingAutoStart();
                              lastStartConfigRef.current = null;
                              void controller.lichessReconnectOngoing(g.gameId);
                            }}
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
                              onClick={() => {
                                handleCancelPendingAutoStart();
                                lastStartConfigRef.current = null;
                                void controller.lichessAcceptChallenge(c.id);
                              }}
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

                  <div className="chip-row" role="group" aria-label="Lichess game mode">
                    <button
                      type="button"
                      aria-pressed={lichessMode === 'seek'}
                      className={`chip-btn ${lichessMode === 'seek' ? 'active' : ''}`}
                      onClick={() => setLichessMode('seek')}
                    >
                      Quick Match
                    </button>
                    <button
                      type="button"
                      aria-pressed={lichessMode === 'ai'}
                      className={`chip-btn ${lichessMode === 'ai' ? 'active' : ''}`}
                      onClick={() => setLichessMode('ai')}
                    >
                      Stockfish AI
                    </button>
                    <button
                      type="button"
                      aria-pressed={lichessMode === 'challenge'}
                      className={`chip-btn ${lichessMode === 'challenge' ? 'active' : ''}`}
                      onClick={() => setLichessMode('challenge')}
                    >
                      <UserPlus size={13} /> Friend
                    </button>
                  </div>

                  {lichessMode === 'seek' && (
                    <div className="stack-xs">
                      <div className="chip-row" role="group" aria-label="Quick match clock">
                        {LICHESS_RECOMMENDED_TIME_CONTROLS.slice(0, 3).map((tc, idx) => (
                          <button
                            key={tc.label}
                            type="button"
                            aria-pressed={lichessSeekIdx === idx}
                            className={`chip-btn ${lichessSeekIdx === idx ? 'active' : ''}`}
                            onClick={() => setLichessSeekIdx(idx)}
                          >
                            {tc.label}
                          </button>
                        ))}
                      </div>
                      <div className="chip-row" role="group" aria-label="Match type">
                        <button
                          type="button"
                          aria-pressed={!lichessRated}
                          className={`chip-btn ${!lichessRated ? 'active' : ''}`}
                          onClick={() => setLichessRated(false)}
                        >
                          Casual
                        </button>
                        <button
                          type="button"
                          aria-pressed={lichessRated}
                          className={`chip-btn ${lichessRated ? 'active' : ''}`}
                          onClick={() => setLichessRated(true)}
                        >
                          Rated
                        </button>
                      </div>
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
                      <div className="chip-row" role="group" aria-label="Stockfish AI clock">
                        {LICHESS_AI_PRESETS.map((tc, idx) => (
                          <button
                            key={tc.label}
                            type="button"
                            aria-pressed={lichessAiTcIdx === idx}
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
                      <div className="chip-row" role="group" aria-label="Friend challenge clock">
                        {LICHESS_AI_PRESETS.map((tc, idx) => (
                          <button
                            key={tc.label}
                            type="button"
                            aria-pressed={lichessAiTcIdx === idx}
                            className={`chip-btn ${lichessAiTcIdx === idx ? 'active' : ''}`}
                            onClick={() => setLichessAiTcIdx(idx)}
                          >
                            {tc.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="chip-row" role="group" aria-label="Lichess piece color">
                    {(['white', 'random', 'black'] as const).map((c) => (
                      <button
                        key={c}
                        type="button"
                        aria-pressed={lichessColor === c}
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
                      <Play size={17} />{' '}
                      {pendingAutoStartConfig ? 'Aligning Board to Start…' : 'Start Lichess Game'}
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

  const bannerKey = `${snapshot.phase}-${snapshot.pendingOpponent?.move.uci ?? ''}`;
  const showAiSyncBanner = Boolean(
    activeAiSyncResult && dismissedAiSyncTs !== activeAiSyncResult.timestamp
  );
  const playerWon = snapshot.phase === 'GAME_OVER' && snapshot.winner === snapshot.playerColor;
  const hasRematchConfig = Boolean(
    lastStartConfigRef.current &&
      lastStartConfigRef.current.platformId === controller.platformId
  );

  /* ============================================================================
   * ACTIVE GAME / GAME OVER VIEW: Focused Hands-Free Playing Screen
   * ========================================================================== */
  return (
    <div className="flow-container flow-play">
      <div className="play-desktop-grid">
        {/* ==================== HUD & CONTROLS COLUMN (first in DOM for mobile a11y) ==================== */}
        <div className="play-hud-col">
          <div className="play-hud-top">
            {/* Automatic game-start physical board setup verification banner */}
            {isGameActive &&
              controller.boardSetupCheck.gameId === snapshot.gameId &&
              controller.boardSetupCheck.status === 'checking' && (
                <div className="state-banner banner-indigo banner-enter" role="status">
                  <div className="banner-eyebrow">
                    <span>
                      <Sparkles size={14} /> CHECKING STARTING BOARD SETUP
                    </span>
                  </div>
                  <div className="banner-headline">
                    {controller.boardSetupCheck.hint || 'Verifying all pieces are on their starting squares...'}
                  </div>
                </div>
              )}

            {isGameActive &&
              controller.boardSetupCheck.gameId === snapshot.gameId &&
              controller.boardSetupCheck.status === 'mismatch' && (
                <div className="state-banner banner-rose banner-enter" role="alert">
                  <div className="banner-eyebrow">
                    <span>
                      <AlertTriangle size={14} /> CHECK BOARD SETUP
                    </span>
                    <span className="banner-timer">Auto-checks when fixed</span>
                  </div>
                  <div className="banner-headline">
                    {controller.boardSetupCheck.hint ||
                      'Physical board does not match the starting position.'}
                  </div>
                  <div className="banner-actions">
                    <button
                      type="button"
                      className="btn btn-primary"
                      disabled={controller.aiVisionBusy !== null}
                      onClick={() => void controller.recheckBoardSetup()}
                    >
                      <RefreshCw size={15} />{' '}
                      {controller.aiVisionBusy ? 'Checking…' : 'Re-check Setup'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-outline-light"
                      onClick={controller.dismissBoardSetupCheck}
                    >
                      <CheckCircle2 size={15} /> Start Anyway
                    </button>
                  </div>
                </div>
              )}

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
            {/* Persistent live region wrapper so keyed banner animations don't drop screen-reader updates */}
            <div
              className="play-banner-live-region"
              role="status"
              aria-live="polite"
              aria-atomic="false"
            >
              {snapshot.phase === 'AWAITING_OPPONENT_EXECUTION' && snapshot.pendingOpponent && (
                <div key={bannerKey} className="state-banner banner-amber banner-enter">
                  <div className="banner-eyebrow">
                    <span>MOVE OPPONENT&apos;S PIECE ON YOUR BOARD</span>
                    <span className="banner-timer" aria-live="off">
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
                <div key={bannerKey} className="state-banner banner-emerald banner-enter">
                  <div className="banner-eyebrow">
                    <span>YOUR TURN</span>
                    <span className={`stillness-badge ${isHandDetected ? 'hand' : 'still'}`}>
                      {isHandDetected ? (
                        <>
                          <span className="hand-wave-dot" aria-hidden="true" />
                          <Hand size={13} /> Hand in Frame
                        </>
                      ) : (
                        <>
                          <span className="live-pulse-dot" aria-hidden="true" />
                          Watching Board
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
                <div key={bannerKey} className="state-banner banner-cyan banner-enter">
                  <div className="banner-eyebrow">
                    <span>
                      {snapshot.pendingOutgoing.pausedByHand
                        ? 'PAUSED — HAND DETECTED'
                        : snapshot.pendingOutgoing.pausedByInvalidBoard
                          ? 'PAUSED — VERIFYING BOARD'
                          : snapshot.pendingOutgoing.pausedByStaleCamera
                            ? 'PAUSED — WAITING FOR CAMERA'
                            : 'SENDING MOVE'}
                    </span>
                    <span className="banner-timer" aria-live="off">
                      {(snapshot.pendingOutgoing.remainingUndoMs / 1000).toFixed(1)}s
                    </span>
                  </div>
                  <div className="banner-headline">
                    Sending <span className="move-callout">{snapshot.pendingOutgoing.move.san}</span>
                  </div>
                  <div className="banner-progress-wrap">
                    <div className="progress-track">
                      <div
                        className="progress-fill fill-amber"
                        style={{ width: `${undoPercent}%` }}
                      />
                    </div>
                  </div>
                  <div className="banner-actions">
                    <button
                      type="button"
                      className="btn btn-emerald"
                      onClick={() =>
                        controller.submitManualBoardMove(snapshot.pendingOutgoing!.move.uci)
                      }
                    >
                      <CheckCircle2 size={16} /> Send Now
                    </button>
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
                      key={bannerKey}
                      className={`state-banner banner-enter ${
                        aiCheckingQuietly ? 'banner-amber' : 'banner-rose'
                      }`}
                      role={aiCheckingQuietly ? undefined : 'alert'}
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
                            onClick={() =>
                              void controller.aiResyncBoard({
                                alsoRecalibrate: !controller.isBoardCalibrated,
                              })
                            }
                          >
                            <Sparkles size={16} />{' '}
                            {controller.aiVisionBusy ? 'Scanning…' : 'Re-scan Board'}
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn-outline-light"
                          onClick={controller.confirmOpponentPlacedManually}
                        >
                          <CheckCircle2 size={16} />{' '}
                          {aiCheckingQuietly ? 'I Placed It' : 'I Fixed It'}
                        </button>
                      </div>
                    </div>
                  );
                })()}

              {snapshot.phase === 'TIME_SCRAMBLE' && (
                <div key={bannerKey} className="state-banner banner-purple banner-enter">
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
                <div key={bannerKey} className="state-banner banner-indigo banner-enter">
                  <div className="banner-eyebrow">
                    <span>OPPONENT THINKING</span>
                  </div>
                  <div className="banner-headline">
                    Waiting for {snapshot.opponentName ?? 'Opponent'}...
                  </div>
                </div>
              )}

              {snapshot.phase === 'GAME_OVER' && (
                <div
                  key={bannerKey}
                  className={`state-banner banner-neutral banner-enter ${
                    playerWon ? 'banner-victory' : ''
                  }`}
                >
                  <div className="banner-eyebrow">
                    <span>GAME OVER</span>
                    <span>{formatGameStatus(snapshot.status)}</span>
                  </div>
                  <div className="banner-headline">
                    {playerWon
                      ? 'You Won!'
                      : snapshot.winner
                        ? 'Opponent Won'
                        : snapshot.status === 'aborted'
                          ? 'Game Aborted'
                          : snapshot.status === 'noStart'
                            ? 'Game Not Started'
                            : 'Game Drawn'}
                  </div>
                  <div className="banner-actions">
                    {controller.isSeeking ? (
                      <button
                        type="button"
                        className="btn btn-rose"
                        onClick={controller.lichessCancelSeek}
                      >
                        Cancel Match Search...
                      </button>
                    ) : hasRematchConfig ? (
                      <>
                        <button
                          type="button"
                          className="btn btn-primary"
                          disabled={
                            controller.platformId === 'lichess' && controller.lichessRateLimitSec > 0
                          }
                          onClick={handleRematch}
                        >
                          <RotateCcw size={15} /> Rematch
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary"
                          onClick={controller.resetGame}
                        >
                          New Setup
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className="btn btn-primary"
                        onClick={controller.resetGame}
                      >
                        <RotateCcw size={15} /> New Setup
                      </button>
                    )}
                  </div>
                  {snapshot.gameId && (
                    <div className="game-id-row">
                      <span className="field-label">Game ID</span>
                      <code className="game-id-code" title={snapshot.gameId}>
                        {snapshot.gameId}
                      </code>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={() => void handleCopyGameId()}
                      >
                        <Copy size={13} /> {exportFlash === 'id' ? 'Copied!' : 'Copy'}
                      </button>
                    </div>
                  )}
                  <div className="banner-actions">
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => void handleShareGame()}
                    >
                      <Share2 size={14} />{' '}
                      {exportFlash === 'shared'
                        ? 'Shared!'
                        : exportFlash === 'copied'
                          ? 'Copied to share!'
                          : 'Share'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => void handleCopyPgn()}
                    >
                      <Copy size={14} />{' '}
                      {copiedPgn ? 'Copied PGN!' : exportFlash === 'copy-failed' ? 'Copy failed' : 'Copy PGN'}
                    </button>
                    <button type="button" className="btn btn-ghost btn-sm" onClick={handleDownloadPgn}>
                      <Download size={14} /> {exportFlash === 'download' ? 'Saved!' : 'Download PGN'}
                    </button>
                    <a
                      href={lichessOpen.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn btn-ghost btn-sm"
                      onClick={lichessOpen.needsPaste ? () => void handleCopyPgn() : undefined}
                      title={lichessOpen.needsPaste ? 'Copies the PGN, then paste it on Lichess' : undefined}
                    >
                      <ExternalLink size={14} /> Open in Lichess
                    </a>
                    <a
                      href={CHESS_COM_ANALYSIS_URL}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn btn-ghost btn-sm"
                      onClick={handleOpenChessCom}
                      title="Copies the PGN, then paste it into Chess.com analysis"
                    >
                      <ExternalLink size={14} /> Open in Chess.com
                    </a>
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="play-hud-controls">
            {/* Platform Error Strip (surfaces Rematch / Resign / Draw / Abort errors) */}
            {controller.platformError && (
              <div className="inline-alert alert-rose" role="alert">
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

            {/* Re-scan / AI Sync Feedback Strip */}
            {controller.aiVisionError && (
              <div className="inline-alert alert-rose" role="alert">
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

            {showAiSyncBanner && activeAiSyncResult && (
              <div
                className={`inline-alert ${
                  activeAiSyncResult.syncKind === 'mismatch' ? 'alert-amber' : 'alert-emerald'
                }`}
              >
                <div>
                  <strong>Board Scan:</strong> {activeAiSyncResult.hint}
                </div>
                <div className="btn-row">
                  {activeAiSyncResult.syncKind === 'matched_legal_move' &&
                    activeAiSyncResult.matchedLegalMove &&
                    snapshot.phase === 'YOUR_TURN' && (
                      <button
                        type="button"
                        className="btn btn-emerald btn-sm"
                        onClick={() => {
                          const uci = activeAiSyncResult.matchedLegalMove!.uci;
                          setDismissedAiSyncTs(activeAiSyncResult.timestamp);
                          controller.submitManualBoardMove(uci);
                        }}
                      >
                        Apply {activeAiSyncResult.matchedLegalMove.san}
                      </button>
                    )}
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => setDismissedAiSyncTs(activeAiSyncResult.timestamp)}
                    aria-label="Dismiss message"
                  >
                    <X size={14} />
                  </button>
                </div>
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
                    onClick={() =>
                      void controller.aiResyncBoard({
                        alsoRecalibrate: !controller.isBoardCalibrated,
                      })
                    }
                  >
                    <Sparkles size={14} />{' '}
                    {controller.aiVisionBusy === 'escalate'
                      ? 'Checking…'
                      : controller.aiVisionBusy
                        ? 'Scanning…'
                        : 'Re-scan Board'}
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
                  aria-expanded={showMoreDrawer}
                  onClick={() => setShowMoreDrawer((v) => !v)}
                >
                  More {showMoreDrawer ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                </button>
              </div>
            )}

            {/* Smooth Collapsible Secondary Controls — mounted only during active games */}
            {isGameActive && (
              <div
                className={`drawer-collapse ${showMoreDrawer ? 'is-open' : ''}`}
                aria-hidden={!showMoreDrawer}
              >
                <div className="drawer-collapse-inner">
                  <div className="panel stack-sm">
                    <div className="btn-row">
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        tabIndex={showMoreDrawer ? 0 : -1}
                        onClick={() => void controller.offerDraw()}
                      >
                        <Handshake size={14} /> Offer Draw
                      </button>
                      {snapshot.moveHistory.length + (snapshot.pendingOpponent ? 1 : 0) < 2 ? (
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          tabIndex={showMoreDrawer ? 0 : -1}
                          onClick={() => void controller.abortGame()}
                        >
                          <RotateCcw size={14} /> Abort
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="btn btn-rose-outline btn-sm"
                          tabIndex={showMoreDrawer ? 0 : -1}
                          onClick={() => void controller.resignGame()}
                        >
                          <Flag size={14} /> Resign
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        tabIndex={showMoreDrawer ? 0 : -1}
                        disabled={snapshot.moveHistory.length === 0}
                        onClick={() => void handleCopyPgn()}
                      >
                        <Copy size={14} /> {copiedPgn ? 'Copied!' : 'Copy PGN'}
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        tabIndex={showMoreDrawer ? 0 : -1}
                        onClick={() => void handleShareGame()}
                      >
                        <Share2 size={14} />{' '}
                        {exportFlash === 'shared' || exportFlash === 'copied' ? 'Shared!' : 'Share'}
                      </button>
                    </div>

                    {snapshot.gameId && (
                      <div className="game-id-row">
                        <span className="field-label">Game ID</span>
                        <code className="game-id-code" title={snapshot.gameId}>
                          {snapshot.gameId}
                        </code>
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          tabIndex={showMoreDrawer ? 0 : -1}
                          onClick={() => void handleCopyGameId()}
                        >
                          <Copy size={13} /> {exportFlash === 'id' ? 'Copied!' : 'Copy'}
                        </button>
                      </div>
                    )}

                    {movePairs.length > 0 && (
                      <div className="stack-xs">
                        <span className="field-label">Moves ({movePairs.length})</span>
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
                            tabIndex={showMoreDrawer ? 0 : -1}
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
                </div>
              </div>
            )}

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
          </div>
        </div>

        {/* ==================== BOARD & CLOCKS COLUMN ==================== */}
        <div className="play-board-col">
          <div className="board-stage">
            <div className={`clock-strip ${opponentTurnActive ? 'is-active' : ''}`}>
              <div className="player-meta">
                <span className={`color-dot ${playerIsWhite ? 'dot-black' : 'dot-white'}`} />
                <div className="player-meta-copy">
                  <div className="player-name-line">
                    <strong>{snapshot.opponentName ?? 'Opponent'}</strong>
                    {snapshot.opponentRating && (
                      <span className="rating-tag">{snapshot.opponentRating}</span>
                    )}
                    {opponentTurnActive && (
                      <span className="thinking-dots" aria-label="Opponent thinking">
                        <span />
                        <span />
                        <span />
                      </span>
                    )}
                  </div>
                  <CapturedMaterialStrip
                    pieces={opponentCaptured}
                    capturedColor={opponentCapturedColor}
                    advantage={opponentAdvantage}
                  />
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

            <ChessBoard2D
              fen={snapshot.currentFen}
              orientation={boardOrientation}
              boardTheme={boardTheme}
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
                <div className="player-meta-copy">
                  <div className="player-name-line">
                    <strong>You ({playerIsWhite ? 'White' : 'Black'})</strong>
                  </div>
                  <CapturedMaterialStrip
                    pieces={playerCaptured}
                    capturedColor={playerCapturedColor}
                    advantage={playerAdvantage}
                  />
                </div>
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
          </div>
        </div>
      </div>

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
