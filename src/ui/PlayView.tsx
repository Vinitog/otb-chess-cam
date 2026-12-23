import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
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
  Share2,
  Smartphone,
  Sparkles,
  Undo2,
  UserPlus,
  Volume2,
  X,
} from 'lucide-react';
import { Chess } from 'chess.js';
import {
  PieceClassIndex,
  type MoveDetail,
  type PieceClassId,
  type StartGameConfig,
  type TimeControlConfig,
} from '../types/index.ts';
import {
  LICHESS_RECOMMENDED_TIME_CONTROLS,
  type LichessChallengeInfo,
} from '../platform/lichess.ts';
import { MAIA3_ELO_MAX, MAIA3_ELO_MIN } from '../platform/maia3.ts';
import type { BoardArrow, BoardGhostMove } from './ChessBoard2D.tsx';
import { ChessBoard2D } from './ChessBoard2D.tsx';
import { DEFAULT_BOARD_THEME, type BoardTheme } from './boardThemes.ts';
import { Creature, PERSONAS, personaForElo, type CreatureId } from './art/creatures.tsx';
import { PieceSvg } from './art/pieces.tsx';
import { LifeRingShape, Tide } from './art/scenes.tsx';
import { CameraAlignCard } from './CameraAlignCard.tsx';
import { formatClockMs } from './cameraUtils.ts';
import {
  buildFriendInviteUrl,
  buildGamePgn,
  buildLichessOpenUrl,
  buildPgnFileName,
  buildShareText,
  copyText,
  downloadTextFile,
  parseFriendInviteUrl,
  shareGameText,
  type FriendInviteParams,
} from './gameExport.ts';
import {
  computeMaterialDifference,
  formatMoveNumberPrefix,
  type CapturedPieceType,
} from './materialUtils.ts';
import { ConfirmSheet } from './ConfirmSheet.tsx';
import { GameOverCard, VictoryConfetti } from './GameOverCard.tsx';
import { MovesPanel } from './MovesPanel.tsx';
import { findOpeningName } from './openings.ts';
import { NoticeToast, OpponentRequests } from './OpponentRequests.tsx';
import { intBetween, oneOf, usePersistentState } from './usePersistentState.ts';
import { RECONNECTING_NOTICE } from './controller/platformEvents.ts';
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

type ColorChoice = 'white' | 'random' | 'black';
const isColorChoice = oneOf<ColorChoice>('white', 'random', 'black');
const isLichessMode = oneOf<'seek' | 'ai' | 'challenge'>('seek', 'ai', 'challenge');

/** Time per half-move when a finished game replays itself. */
const REPLAY_STEP_MS = 850;

const PENDING_FRIEND_INVITE_KEY = 'overboard_pending_friend_invite_v1';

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

/** OTB-friendly clocks for two physical boards playing over Lichess. */
const LICHESS_FRIEND_PRESETS: ReadonlyArray<{ label: string; config?: TimeControlConfig }> = [
  { label: '10+5', config: { initialSeconds: 600, incrementSeconds: 5 } },
  { label: '15+10', config: { initialSeconds: 900, incrementSeconds: 10 } },
  { label: '20+10', config: { initialSeconds: 1200, incrementSeconds: 10 } },
  { label: '30+10', config: { initialSeconds: 1800, incrementSeconds: 10 } },
  { label: 'Untimed', config: undefined },
];

function formatChallengeSummary(c: LichessChallengeInfo): string {
  const parts: string[] = [];
  if (c.timeControl?.show) {
    parts.push(c.timeControl.show);
  } else if (
    c.timeControl?.limit !== undefined &&
    c.timeControl?.increment !== undefined
  ) {
    parts.push(`${Math.round(c.timeControl.limit / 60)}+${c.timeControl.increment}`);
  } else if (c.timeControl?.type === 'unlimited') {
    parts.push('Untimed');
  } else if (c.timeControl?.daysPerTurn) {
    parts.push(`${c.timeControl.daysPerTurn}d/move`);
  }
  parts.push(c.rated ? 'Rated' : 'Casual');
  if (c.color && c.color !== 'random') {
    parts.push(`Host ${c.color}`);
  }
  return parts.join(' · ');
}

function readAndClearPendingFriendInvite(): FriendInviteParams | null {
  if (typeof window === 'undefined') return null;
  const fromUrl = parseFriendInviteUrl(window.location.search);
  if (fromUrl) {
    try {
      window.sessionStorage?.setItem(PENDING_FRIEND_INVITE_KEY, JSON.stringify(fromUrl));
      const remaining = new URLSearchParams(window.location.search);
      remaining.delete('playFriend');
      remaining.delete('tc');
      remaining.delete('color');
      remaining.delete('rated');
      const qs = remaining.toString();
      const cleanUrl = `${window.location.origin}${window.location.pathname}${qs ? `?${qs}` : ''}${window.location.hash}`;
      window.history?.replaceState?.(window.history.state ?? {}, document.title, cleanUrl);
    } catch {
      // Ignore storage/history errors
    }
    return fromUrl;
  }
  try {
    const raw = window.sessionStorage?.getItem(PENDING_FRIEND_INVITE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as FriendInviteParams;
    if (parsed && typeof parsed.username === 'string' && parsed.username.trim()) {
      return parsed;
    }
  } catch {
    // Ignore storage errors
  }
  return null;
}

function moveToGhostPiece(move: MoveDetail): BoardGhostMove {
  const kind = move.promotion ?? move.piece;
  const isWhite = move.color === 'w';
  let pieceId: PieceClassId;
  switch (kind) {
    case 'p':
      pieceId = isWhite ? PieceClassIndex.wP : PieceClassIndex.bP;
      break;
    case 'n':
      pieceId = isWhite ? PieceClassIndex.wN : PieceClassIndex.bN;
      break;
    case 'b':
      pieceId = isWhite ? PieceClassIndex.wB : PieceClassIndex.bB;
      break;
    case 'r':
      pieceId = isWhite ? PieceClassIndex.wR : PieceClassIndex.bR;
      break;
    case 'q':
      pieceId = isWhite ? PieceClassIndex.wQ : PieceClassIndex.bQ;
      break;
    case 'k':
    default:
      pieceId = isWhite ? PieceClassIndex.wK : PieceClassIndex.bK;
      break;
  }
  return { to: move.to, pieceId };
}

const CAPTURED_PIECE_IDS: Record<CapturedPieceType, { w: PieceClassId; b: PieceClassId }> = {
  p: { w: PieceClassIndex.wP, b: PieceClassIndex.bP },
  n: { w: PieceClassIndex.wN, b: PieceClassIndex.bN },
  b: { w: PieceClassIndex.wB, b: PieceClassIndex.bB },
  r: { w: PieceClassIndex.wR, b: PieceClassIndex.bR },
  q: { w: PieceClassIndex.wQ, b: PieceClassIndex.bQ },
};

/** The move itself, as large as the banner allows. */
function BigMove({ san }: { san: string }) {
  return <span className={`banner-move-san ${san.length > 4 ? 'is-long' : ''}`}>{san}</span>;
}

/** Player strip portrait: the bot's creature, or a king in that player's colour. */
function Avatar({
  isWhite,
  creature,
  thinking = false,
}: {
  isWhite: boolean;
  creature?: CreatureId;
  thinking?: boolean;
}) {
  return (
    <span
      className={`player-avatar ${isWhite ? '' : 'is-light'} ${thinking ? 'is-thinking' : ''}`}
      aria-hidden="true"
    >
      {creature ? (
        <Creature id={creature} />
      ) : (
        <PieceSvg pieceId={isWhite ? PieceClassIndex.wK : PieceClassIndex.bK} />
      )}
    </span>
  );
}

function MaterialDifferenceStrip({
  pieces,
  pieceColor,
  advantage,
}: {
  pieces: readonly CapturedPieceType[];
  pieceColor: 'w' | 'b';
  advantage: number;
}) {
  if (pieces.length === 0 && advantage <= 0) return null;
  return (
    <div
      className="captured-strip"
      aria-label={advantage > 0 ? `Material advantage plus ${advantage}` : 'Piece difference'}
    >
      {pieces.length > 0 && (
        <span className="captured-pieces">
          {pieces.map((p, idx) => (
            <PieceSvg
              key={`${p}-${idx}`}
              pieceId={CAPTURED_PIECE_IDS[p][pieceColor]}
              className="captured-piece-svg"
            />
          ))}
        </span>
      )}
      {advantage > 0 && <span className="material-diff">+{advantage}</span>}
    </div>
  );
}

export function PlayView({
  controller,
  boardTheme = DEFAULT_BOARD_THEME,
  onBackLayersChange,
}: PlayViewProps) {
  const { snapshot } = controller;
  const undoRingMaskId = `${useId()}-undo-ring`;

  // Pre-game setup state
  const [botColor, setBotColor] = usePersistentState('overboard_bot_color', 'white', isColorChoice);
  const [botTcIdx, setBotTcIdx] = usePersistentState(
    'overboard_bot_clock',
    1, // 15+10
    intBetween(0, BOT_TIME_PRESETS.length - 1)
  );
  const [lichessMode, setLichessMode] = usePersistentState(
    'overboard_lichess_mode',
    'seek',
    isLichessMode
  );
  const [lichessRated, setLichessRated] = useState<boolean>(false);
  const [lichessColor, setLichessColor] = usePersistentState(
    'overboard_lichess_color',
    'random',
    isColorChoice
  );
  const [lichessSeekIdx, setLichessSeekIdx] = usePersistentState(
    'overboard_lichess_seek_clock',
    1,
    intBetween(0, 2)
  );
  const [lichessAiLevel, setLichessAiLevel] = usePersistentState(
    'overboard_lichess_ai_level',
    3,
    intBetween(1, 8)
  );
  const [lichessAiTcIdx, setLichessAiTcIdx] = usePersistentState(
    'overboard_lichess_ai_clock',
    2,
    intBetween(0, LICHESS_AI_PRESETS.length - 1)
  );
  const [lichessFriendTcIdx, setLichessFriendTcIdx] = usePersistentState(
    'overboard_lichess_friend_clock',
    1, // 15+10
    intBetween(0, LICHESS_FRIEND_PRESETS.length - 1)
  );
  const [lichessFriend, setLichessFriend] = useState<string>('');
  const [showTokenInput, setShowTokenInput] = useState<boolean>(false);
  const [preGameCameraCollapsed, setPreGameCameraCollapsed] = useState<boolean>(false);
  const [preGameManualAdjust, setPreGameManualAdjust] = useState<boolean>(false);
  const [pendingAutoStartConfig, setPendingAutoStartConfig] = useState<ScopedStartConfig | null>(
    null
  );
  const [pendingAcceptChallengeId, setPendingAcceptChallengeId] = useState<string | null>(null);
  const [step2Highlight, setStep2Highlight] = useState<boolean>(false);

  const lastStartConfigRef = useRef<ScopedStartConfig | null>(null);
  const pendingAutoStartRef = useRef<ScopedStartConfig | null>(null);
  const pendingAcceptChallengeIdRef = useRef<string | null>(null);
  const platformIdRef = useRef<OtbGameController['platformId']>(controller.platformId);
  const step2HighlightTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  pendingAutoStartRef.current = pendingAutoStartConfig;
  pendingAcceptChallengeIdRef.current = pendingAcceptChallengeId;
  platformIdRef.current = controller.platformId;

  // Apply ?playFriend=<username> invite link (persisted across Lichess OAuth redirect)
  const inviteConsumedRef = useRef<boolean>(false);
  useEffect(() => {
    if (inviteConsumedRef.current) return;
    const invite = readAndClearPendingFriendInvite();
    if (!invite) return;
    inviteConsumedRef.current = true;
    controller.setPlatformId('lichess');
    setLichessMode('challenge');
    setLichessFriend(invite.username);
    if (invite.color) setLichessColor(invite.color);
    if (invite.rated !== undefined) setLichessRated(invite.rated);
    if (invite.tc) {
      const idx = LICHESS_FRIEND_PRESETS.findIndex(
        (p) => p.label.toLowerCase() === invite.tc!.toLowerCase()
      );
      if (idx >= 0) setLichessFriendTcIdx(idx);
    }
    if (
      controller.platformId === 'lichess' &&
      controller.lichessAuthenticated &&
      controller.platformConnected &&
      Boolean(controller.lichessAccount)
    ) {
      try {
        window.sessionStorage?.removeItem(PENDING_FRIEND_INVITE_KEY);
      } catch {
        // Ignore storage errors
      }
    }
  }, [controller, setLichessColor, setLichessFriendTcIdx, setLichessMode]);

  // Clear saved invite once Lichess is connected and pre-filled
  useEffect(() => {
    if (
      controller.platformId !== 'lichess' ||
      !controller.lichessAuthenticated ||
      !controller.platformConnected ||
      !controller.lichessAccount
    ) {
      return;
    }
    try {
      window.sessionStorage?.removeItem(PENDING_FRIEND_INVITE_KEY);
    } catch {
      // Ignore storage errors
    }
  }, [
    controller.platformId,
    controller.lichessAuthenticated,
    controller.platformConnected,
    controller.lichessAccount,
  ]);

  // Active game UI state
  const [showCameraModal, setShowCameraModal] = useState<boolean>(false);
  const [modalManualAdjust, setModalManualAdjust] = useState<boolean>(false);
  const [showMoreDrawer, setShowMoreDrawer] = useState<boolean>(false);
  const [showResignConfirm, setShowResignConfirm] = useState<boolean>(false);
  /** Tab whose start is still in progress; an open friend challenge must not block the bot. */
  const [startingPlatform, setStartingPlatform] = useState<OtbGameController['platformId'] | null>(
    null
  );
  const isStarting = startingPlatform === controller.platformId;
  const startSeqRef = useRef<number>(0);
  /** Closes the board's promotion picker while it is open. */
  const [closePromotion, setClosePromotion] = useState<{ close: () => void } | null>(null);
  const handlePromotionPickerChange = useCallback(
    (close: (() => void) | null) => setClosePromotion(close ? { close } : null),
    []
  );
  /** Half-moves shown on the board while looking back; null = live position. */
  const [reviewPly, setReviewPly] = useState<number | null>(null);
  const [replaying, setReplaying] = useState<boolean>(false);
  const [showLeaveGameConfirm, setShowLeaveGameConfirm] = useState<boolean>(false);
  /** Short-lived confirmation for export actions ("pgn", "id", "shared", "invite", ...). */
  const [exportFlash, setExportFlash] = useState<string | null>(null);
  const copiedPgn = exportFlash === 'pgn';
  const [dismissedAiSyncTs, setDismissedAiSyncTs] = useState<number | null>(null);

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
      pendingAcceptChallengeIdRef.current = null;
      setPendingAcceptChallengeId(null);
    }
  }, [isIdle]);

  // Collapse More drawer whenever the game is no longer active (including GAME_OVER)
  useEffect(() => {
    if (!isGameActive) {
      setShowMoreDrawer(false);
      setShowResignConfirm(false);
    }
  }, [isGameActive]);

  // Looking back never hides something new: any change in the game returns to the live board
  const plyCount = snapshot.moveHistory.length;
  const pendingOpponentUci = snapshot.pendingOpponent?.move.uci ?? null;
  useEffect(() => {
    setReviewPly(null);
    setReplaying(false);
  }, [plyCount, pendingOpponentUci, snapshot.gameId, snapshot.phase]);

  useEffect(() => {
    if (!replaying) return;
    const timer = setTimeout(() => {
      const next = (reviewPly ?? 0) + 1;
      if (next >= plyCount) {
        setReviewPly(null);
        setReplaying(false);
      } else {
        setReviewPly(next);
      }
    }, REPLAY_STEP_MS);
    return () => clearTimeout(timer);
  }, [replaying, reviewPly, plyCount]);

  const handleReview = (ply: number | null) => {
    setReplaying(false);
    setReviewPly(ply);
  };

  const handleToggleReplay = () => {
    if (replaying) {
      setReplaying(false);
      return;
    }
    if (reviewPly === null) setReviewPly(0);
    setReplaying(true);
  };

  // Arrow keys step through a finished game
  const canStepWithKeys =
    snapshot.phase === 'GAME_OVER' && plyCount > 0 && !showCameraModal && !showLeaveGameConfirm;
  useEffect(() => {
    if (!canStepWithKeys) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      const field = 'input, select, textarea, dialog, [role="dialog"]';
      if (e.target instanceof Element && e.target.closest(field)) return;
      e.preventDefault();
      setReplaying(false);
      setReviewPly((prev) => {
        const next = (prev ?? plyCount) + (e.key === 'ArrowLeft' ? -1 : 1);
        return next >= plyCount ? null : Math.max(0, next);
      });
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [canStepWithKeys, plyCount]);

  const openingName = useMemo(() => findOpeningName(snapshot.moveHistory), [snapshot.moveHistory]);

  useEffect(() => {
    if (
      pendingAutoStartRef.current &&
      pendingAutoStartRef.current.platformId !== controller.platformId
    ) {
      pendingAutoStartRef.current = null;
      setPendingAutoStartConfig(null);
    }
    if (pendingAcceptChallengeIdRef.current && controller.platformId !== 'lichess') {
      pendingAcceptChallengeIdRef.current = null;
      setPendingAcceptChallengeId(null);
    }
  }, [controller.platformId]);

  useEffect(() => {
    if (controller.cameraError) {
      if (pendingAutoStartRef.current) {
        pendingAutoStartRef.current = null;
        setPendingAutoStartConfig(null);
      }
      if (pendingAcceptChallengeIdRef.current) {
        pendingAcceptChallengeIdRef.current = null;
        setPendingAcceptChallengeId(null);
      }
    }
  }, [controller.cameraError]);

  // Clear queued challenge accept if that challenge was canceled/expired/declined before board locked
  useEffect(() => {
    if (
      pendingAcceptChallengeId &&
      !controller.lichessChallenges.some((c) => c.id === pendingAcceptChallengeId)
    ) {
      pendingAcceptChallengeIdRef.current = null;
      setPendingAcceptChallengeId(null);
    }
  }, [pendingAcceptChallengeId, controller.lichessChallenges]);

  // Escape key closes PlayView modals cleanly
  useEffect(() => {
    if (!showCameraModal && !showLeaveGameConfirm && !showResignConfirm) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (showLeaveGameConfirm) {
        setShowLeaveGameConfirm(false);
      } else if (showResignConfirm) {
        setShowResignConfirm(false);
      } else if (modalManualAdjust) {
        setModalManualAdjust(false);
      } else if (showCameraModal) {
        setShowCameraModal(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [showCameraModal, showLeaveGameConfirm, showResignConfirm, modalManualAdjust]);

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
        controller.cameraActive &&
        (!preGameCameraCollapsed || !controller.isBoardCalibrated || Boolean(controller.aiVisionError));

      if (preGameCameraExpanded) {
        layers.push({
          id: 'pregame-camera-align',
          onBack: () => {
            setPreGameManualAdjust(false);
            pendingAutoStartRef.current = null;
            setPendingAutoStartConfig(null);
            pendingAcceptChallengeIdRef.current = null;
            setPendingAcceptChallengeId(null);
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
                pendingAcceptChallengeIdRef.current = null;
                setPendingAcceptChallengeId(null);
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

      if (closePromotion) {
        layers.push({ id: 'promotion-picker', onBack: closePromotion.close });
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

      if (showResignConfirm) {
        layers.push({
          id: 'resign-confirm',
          onBack: () => setShowResignConfirm(false),
        });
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
    closePromotion,
    showCameraModal,
    modalManualAdjust,
    showResignConfirm,
    showLeaveGameConfirm,
  ]);

  const currentTurn = useMemo(() => {
    try {
      return new Chess(snapshot.currentFen).turn();
    } catch {
      return 'w';
    }
  }, [snapshot.currentFen]);

  const isReviewing = reviewPly !== null && reviewPly < plyCount;
  const shownFen = isReviewing
    ? reviewPly === 0
      ? snapshot.moveHistory[0].fenBefore
      : snapshot.moveHistory[reviewPly - 1].fenAfter
    : snapshot.currentFen;

  const materialDiff = useMemo(
    () => computeMaterialDifference(shownFen),
    [shownFen]
  );

  const playerIsWhite = snapshot.playerColor === 'w';
  const boardOrientation = playerIsWhite ? 'white' : 'black';

  // Chess.com-style material difference: each color displays its own net extra pieces (equal types cancel out)
  const opponentDiffPieces = playerIsWhite ? materialDiff.blackPieces : materialDiff.whitePieces;
  const opponentPieceColor: 'w' | 'b' = playerIsWhite ? 'b' : 'w';
  const opponentAdvantage = playerIsWhite
    ? Math.max(0, -materialDiff.whiteAdvantage)
    : Math.max(0, materialDiff.whiteAdvantage);

  const playerDiffPieces = playerIsWhite ? materialDiff.whitePieces : materialDiff.blackPieces;
  const playerPieceColor: 'w' | 'b' = playerIsWhite ? 'w' : 'b';
  const playerAdvantage = playerIsWhite
    ? Math.max(0, materialDiff.whiteAdvantage)
    : Math.max(0, -materialDiff.whiteAdvantage);

  const canTapBoard =
    snapshot.phase === 'TIME_SCRAMBLE' && currentTurn === snapshot.playerColor;

  const handleBoardMoveUci = (uci: string) => {
    if (snapshot.phase === 'TIME_SCRAMBLE') {
      controller.submitManualBoardMove(uci);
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

  const opponentGhostMove = useMemo(
    () =>
      snapshot.phase === 'AWAITING_OPPONENT_EXECUTION' && snapshot.pendingOpponent
        ? moveToGhostPiece(snapshot.pendingOpponent.move)
        : null,
    [snapshot.phase, snapshot.pendingOpponent]
  );

  const lastMove = useMemo(() => {
    const last = snapshot.moveHistory[(isReviewing ? reviewPly : plyCount) - 1];
    return last ? { from: last.from, to: last.to } : null;
  }, [snapshot.moveHistory, isReviewing, reviewPly, plyCount]);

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

  const clock = controller.liveClock;
  const opponentClockMs = clock ? (playerIsWhite ? clock.btimeMs : clock.wtimeMs) : null;
  const playerClockMs = clock ? (playerIsWhite ? clock.wtimeMs : clock.btimeMs) : null;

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

  /** Start once: the button stays busy while the bot engine loads or Lichess answers. */
  const runStart = (config: StartGameConfig) => {
    const seq = ++startSeqRef.current;
    setStartingPlatform(platformIdRef.current);
    void controller.startGame(config).finally(() => {
      if (startSeqRef.current === seq) setStartingPlatform(null);
    });
  };

  const launchOrQueueGame = (
    platformId: OtbGameController['platformId'],
    config: StartGameConfig
  ) => {
    pendingAcceptChallengeIdRef.current = null;
    setPendingAcceptChallengeId(null);
    const scoped: ScopedStartConfig = { platformId, config };
    lastStartConfigRef.current = scoped;
    if (!controller.isBoardCalibrated) {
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
    runStart(config);
  };

  const handlePreGameAutoLocked = () => {
    const queuedAcceptId = pendingAcceptChallengeIdRef.current;
    if (queuedAcceptId) {
      pendingAcceptChallengeIdRef.current = null;
      setPendingAcceptChallengeId(null);
      if (platformIdRef.current === 'lichess') {
        void controller.lichessAcceptChallenge(queuedAcceptId);
        return;
      }
    }
    const queued = pendingAutoStartRef.current;
    if (queued) {
      pendingAutoStartRef.current = null;
      setPendingAutoStartConfig(null);
      if (queued.platformId === platformIdRef.current) {
        runStart(queued.config);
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
    pendingAcceptChallengeIdRef.current = null;
    setPendingAcceptChallengeId(null);
  };

  const handleAcceptIncomingChallenge = (challengeId: string) => {
    pendingAutoStartRef.current = null;
    setPendingAutoStartConfig(null);
    lastStartConfigRef.current = null;
    if (!controller.isBoardCalibrated) {
      pendingAcceptChallengeIdRef.current = challengeId;
      setPendingAcceptChallengeId(challengeId);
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
    void controller.lichessAcceptChallenge(challengeId);
  };

  const selectedFriendPreset = LICHESS_FRIEND_PRESETS[lichessFriendTcIdx];
  const friendIsUntimed = !selectedFriendPreset?.config;
  const effectiveFriendRated = !friendIsUntimed && lichessRated;

  const handleShareFriendInvite = async () => {
    const myUsername = controller.lichessAccount?.username;
    if (!myUsername || typeof window === 'undefined') return;
    const inviteUrl = buildFriendInviteUrl(
      `${window.location.origin}${window.location.pathname}`,
      {
        username: myUsername,
        tc: selectedFriendPreset?.label,
        color: lichessColor,
        rated: effectiveFriendRated,
      }
    );
    const outcome = await shareGameText(
      `Play chess over the board with ${myUsername} on Overboard`,
      `Play me over the board on Overboard (${selectedFriendPreset?.label ?? '15+10'} ${effectiveFriendRated ? 'Rated' : 'Casual'}): ${inviteUrl}`
    );
    if (outcome) {
      flashExport(outcome === 'shared' ? 'invite-shared' : 'invite-copied');
    }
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
      launchOrQueueGame('lichess', {
        mode: 'challenge',
        color: lichessColor,
        opponentUsername: trimmed,
        timeControl: selectedFriendPreset?.config
          ? { ...selectedFriendPreset.config, rated: effectiveFriendRated }
          : undefined,
      });
    }
  };

  const handleRematch = () => {
    const last = lastStartConfigRef.current;
    if (last && last.platformId === controller.platformId) {
      runStart(last.config);
    } else {
      controller.resetGame();
    }
  };

  const undoPercent = snapshot.pendingOutgoing
    ? Math.max(0, Math.min(100, (snapshot.pendingOutgoing.remainingUndoMs / 1500) * 100))
    : 0;
  const isHandDetected = Boolean(snapshot.lastObservation?.isHandPresent);
  /** The bot's portrait in the player strip; online opponents get a king instead. */
  const opponentCreature =
    controller.platformId === 'maia3'
      ? personaForElo(snapshot.opponentRating ?? controller.maiaSettings.maiaElo).id
      : undefined;
  const isReconnecting = controller.platformError === RECONNECTING_NOTICE;
  const maiaPersona = personaForElo(controller.maiaSettings.maiaElo);

  /* ============================================================================
   * PRE-GAME VIEW: Simple 2-Step Guided Setup (Camera -> Start Game)
   * ========================================================================== */
  if (isIdle) {
    return (
      <div className="flow-container flow-setup">
        <div className="setup-camera">
          {/* Step 1: Point Camera & Auto-Align */}
          <CameraAlignCard
            controller={controller}
            collapsed={preGameCameraCollapsed}
            onCollapsedChange={setPreGameCameraCollapsed}
            manualAdjust={preGameManualAdjust}
            onManualAdjustChange={setPreGameManualAdjust}
            onAutoLocked={handlePreGameAutoLocked}
            pendingAutoStartLabel={
              pendingAcceptChallengeId
                ? 'Accepting challenge as soon as board locks…'
                : pendingAutoStartConfig
                  ? 'Starting game as soon as board locks…'
                  : null
            }
            onCancelPendingAutoStart={
              pendingAutoStartConfig || pendingAcceptChallengeId
                ? handleCancelPendingAutoStart
                : undefined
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
                      ? 'Checking the board before the clock starts'
                      : 'Checking the starting position'}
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
                    <AlertTriangle size={14} /> Check the starting position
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

        </div>

        {/* Step 2: Pick Opponent & Start */}
        <section
          className={`panel flow-card stack-md ${step2Highlight ? 'step-highlight-pulse' : ''}`}
        >
          <div className="panel-header">
            <div className="panel-title-row">
              <span className="step-num">2</span>
              <h3>Choose your opponent</h3>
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
              <Bot size={17} /> Bot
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
              <Globe size={17} /> Lichess
              {controller.lichessChallenges.length > 0 && (
                <span className="pill-sm" aria-label={`${controller.lichessChallenges.length} incoming challenges`}>
                  {controller.lichessChallenges.length}
                </span>
              )}
            </button>
          </div>

          {controller.platformError && (
            <div
              className={`inline-alert ${isReconnecting ? 'alert-amber' : 'alert-rose'}`}
              role="alert"
            >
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
              <div className="stack-xs">
                <div className="dive">
                  <div className="dive-copy">
                    <strong className="dive-name">{maiaPersona.name}</strong>
                    <span className="dive-tag">{maiaPersona.tag}</span>
                    <span className="dive-desc">{maiaPersona.desc}</span>
                  </div>
                  <div key={maiaPersona.id} className="dive-creature">
                    <Creature id={maiaPersona.id} />
                  </div>
                </div>

                <div className="depth-slider">
                  <input
                    id="bot-elo-slider"
                    type="range"
                    min={MAIA3_ELO_MIN}
                    max={MAIA3_ELO_MAX}
                    step={50}
                    value={controller.maiaSettings.maiaElo}
                    aria-valuetext={`${controller.maiaSettings.maiaElo} Elo, ${maiaPersona.tag}`}
                    onChange={(e) =>
                      controller.updateMaiaSettings({ maiaElo: Number(e.target.value) })
                    }
                  />
                  <span className="depth-ticks" aria-hidden="true">
                    {PERSONAS.slice(1).map((p) => (
                      <i
                        key={p.id}
                        style={{
                          left: `${((p.from - MAIA3_ELO_MIN) / (MAIA3_ELO_MAX - MAIA3_ELO_MIN)) * 100}%`,
                        }}
                      />
                    ))}
                  </span>
                </div>
                <div className="slider-label-line">
                  <label htmlFor="bot-elo-slider">Bot strength</label>
                  <span className="dive-elo">{controller.maiaSettings.maiaElo} Elo</span>
                </div>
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
                disabled={isStarting}
                onClick={handleStartBot}
              >
                <Play size={17} />{' '}
                {pendingAutoStartConfig
                  ? 'Aligning Board to Start…'
                  : isStarting && controller.maiaLoadProgress.status !== 'ready'
                    ? `Getting Maia Ready… ${Math.round(controller.maiaLoadProgress.percent)}%`
                    : isStarting
                      ? 'Starting…'
                  : controller.maiaLoadProgress.status === 'downloading'
                    ? 'Start Game (Preparing bot…)'
                    : `Play Maia ${controller.maiaSettings.maiaElo}`}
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
                    <div className="subcard subcard-amber stack-xs">
                      <span className="field-label">Incoming Challenges</span>
                      {controller.lichessChallenges.map((c) => (
                        <div key={c.id} className="row-between">
                          <div className="stack-xs">
                            <span className="muted-sm">
                              <strong>{c.challenger?.name ?? 'Player'}</strong>
                              {c.challenger?.rating ? ` (${c.challenger.rating})` : ''}
                            </span>
                            <small className="field-hint">{formatChallengeSummary(c)}</small>
                          </div>
                          <div className="btn-row">
                            <button
                              type="button"
                              className="btn btn-emerald btn-sm"
                              onClick={() => handleAcceptIncomingChallenge(c.id)}
                            >
                              Accept
                            </button>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={() => {
                                if (pendingAcceptChallengeIdRef.current === c.id) {
                                  pendingAcceptChallengeIdRef.current = null;
                                  setPendingAcceptChallengeId(null);
                                }
                                void controller.lichessDeclineChallenge(c.id);
                              }}
                            >
                              Decline
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {controller.lichessOutgoingChallenges.length > 0 && (
                    <div className="subcard subcard-cyan stack-xs" role="status">
                      <span className="field-label">Waiting for Friend</span>
                      {controller.lichessOutgoingChallenges.map((c) => (
                        <div key={c.id} className="row-between">
                          <div className="stack-xs">
                            <span className="muted-sm">
                              Challenge sent to <strong>{c.destUser?.name ?? 'Friend'}</strong>
                            </span>
                            <small className="field-hint">{formatChallengeSummary(c)}</small>
                          </div>
                          <button
                            type="button"
                            className="btn btn-rose-outline btn-sm"
                            onClick={() => void controller.lichessCancelChallenge(c.id)}
                          >
                            Cancel
                          </button>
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
                    <div className="stack-sm">
                      <div className="dual-board-banner" aria-hidden="true">
                        <div className="dual-board-node is-local">
                          <span className="dual-board-icon">♟</span>
                          <span>Your Board</span>
                        </div>
                        <svg viewBox="0 0 180 48" className="dual-board-arc-svg">
                          <path
                            d="M 12 34 Q 90 -6 168 34"
                            fill="none"
                            stroke="rgba(56,189,248,0.28)"
                            strokeWidth="2.4"
                          />
                          <path
                            d="M 12 34 Q 90 -6 168 34"
                            fill="none"
                            stroke="#38bdf8"
                            strokeWidth="2.4"
                            className="dual-board-arc-flow"
                          />
                        </svg>
                        <div className="dual-board-node">
                          <span className="dual-board-icon">♞</span>
                          <span>{lichessFriend.trim() || 'Friend'}</span>
                        </div>
                      </div>

                      <input
                        type="text"
                        className="text-input"
                        placeholder="Friend's Lichess username"
                        value={lichessFriend}
                        onChange={(e) => setLichessFriend(e.target.value)}
                      />
                      <div className="chip-row" role="group" aria-label="Friend challenge clock">
                        {LICHESS_FRIEND_PRESETS.map((tc, idx) => (
                          <button
                            key={tc.label}
                            type="button"
                            aria-pressed={lichessFriendTcIdx === idx}
                            className={`chip-btn ${lichessFriendTcIdx === idx ? 'active' : ''}`}
                            onClick={() => {
                              setLichessFriendTcIdx(idx);
                              if (!tc.config) {
                                setLichessRated(false);
                              }
                            }}
                          >
                            {tc.label}
                          </button>
                        ))}
                      </div>
                      <div className="chip-row" role="group" aria-label="Friend match type">
                        <button
                          type="button"
                          aria-pressed={!effectiveFriendRated}
                          className={`chip-btn ${!effectiveFriendRated ? 'active' : ''}`}
                          onClick={() => setLichessRated(false)}
                        >
                          Casual
                        </button>
                        <button
                          type="button"
                          aria-pressed={effectiveFriendRated}
                          disabled={friendIsUntimed}
                          title={friendIsUntimed ? 'Lichess untimed games are always Casual' : undefined}
                          className={`chip-btn ${effectiveFriendRated ? 'active' : ''}`}
                          onClick={() => setLichessRated(true)}
                        >
                          Rated
                        </button>
                      </div>
                      {controller.lichessAccount?.username && (
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm full-width"
                          onClick={() => void handleShareFriendInvite()}
                        >
                          <Share2 size={14} />{' '}
                          {exportFlash === 'invite-shared'
                            ? 'Invite Shared!'
                            : exportFlash === 'invite-copied'
                              ? 'Overboard Invite Link Copied!'
                              : 'Share Overboard Invite Link'}
                        </button>
                      )}
                      <small className="field-hint">
                        Playing with another Overboard user? Both sign into Lichess, lock your boards,
                        and challenge each other or share your invite link.
                      </small>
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
                  ) : controller.lichessOutgoingChallenges.length > 0 &&
                    lichessMode === 'challenge' ? (
                    <button
                      type="button"
                      className="btn btn-rose btn-lg full-width"
                      onClick={() =>
                        void controller.lichessCancelChallenge(
                          controller.lichessOutgoingChallenges[0]?.id
                        )
                      }
                    >
                      Cancel Friend Challenge...
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary btn-lg full-width"
                      disabled={
                        isStarting ||
                        controller.lichessRateLimitSec > 0 ||
                        (lichessMode === 'challenge' && !lichessFriend.trim())
                      }
                      onClick={handleStartLichess}
                    >
                      <Play size={17} />{' '}
                      {pendingAutoStartConfig
                        ? 'Aligning Board to Start…'
                        : isStarting
                          ? 'Contacting Lichess…'
                          : lichessMode === 'challenge'
                            ? 'Send Friend Challenge'
                            : 'Start Lichess Game'}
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

  const isCameraShiftBanner =
    controller.cameraShiftDetected &&
    controller.cameraActive &&
    (snapshot.phase === 'YOUR_TURN' ||
      snapshot.phase === 'AWAITING_OPPONENT_EXECUTION' ||
      snapshot.phase === 'MISMATCH_RECOVERY');

  const heldMove = snapshot.phase === 'YOUR_TURN' ? (snapshot.heldMove ?? null) : null;
  const restoringBoard = Boolean(snapshot.awaitingBoardRestore) && isGameActive;

  const bannerGroup =
    isCameraShiftBanner
      ? 'CAMERA_SHIFT'
      : snapshot.phase === 'AWAITING_OPPONENT_EXECUTION' ||
          snapshot.phase === 'MISMATCH_RECOVERY'
        ? 'OPPONENT_WAIT'
        : snapshot.phase;
  const bannerKey = `${bannerGroup}-${snapshot.pendingOpponent?.move.uci ?? ''}`;
  const showAiSyncBanner = Boolean(
    activeAiSyncResult && dismissedAiSyncTs !== activeAiSyncResult.timestamp
  );
  const playerWon = snapshot.phase === 'GAME_OVER' && snapshot.winner === snapshot.playerColor;
  const hasRematchConfig = Boolean(
    lastStartConfigRef.current &&
      lastStartConfigRef.current.platformId === controller.platformId
  );

  const aiConfirmedMismatchForAura =
    snapshot.phase === 'MISMATCH_RECOVERY' &&
    controller.aiVisionLastResult?.syncKind === 'mismatch' &&
    controller.aiVisionBusy === null &&
    controller.aiVisionLastResult.timestamp >= (snapshot.pendingOpponent?.receivedAtMs ?? 0);
  const aiCheckingMismatchQuietly =
    snapshot.phase === 'MISMATCH_RECOVERY' &&
    controller.cameraActive &&
    controller.aiVisionSettings.autoEscalateOnUncertain &&
    !controller.aiVisionError &&
    !aiConfirmedMismatchForAura;

  const auraClass = isCameraShiftBanner
    ? 'aura-amber'
    : snapshot.phase === 'YOUR_TURN'
      ? isHandDetected
        ? 'aura-cyan'
        : 'aura-emerald'
      : snapshot.phase === 'PENDING_SEND'
        ? 'aura-cyan'
        : snapshot.phase === 'AWAITING_OPPONENT_EXECUTION'
          ? 'aura-buoy'
          : aiCheckingMismatchQuietly
            ? 'aura-amber'
            : snapshot.phase === 'WAITING_OPPONENT_ONLINE'
              ? 'aura-indigo'
              : snapshot.phase === 'MISMATCH_RECOVERY'
                ? 'aura-rose'
                : snapshot.phase === 'TIME_SCRAMBLE'
                  ? 'aura-purple'
                  : playerWon
                    ? 'aura-victory'
                    : '';

  const undoRingCircumference = 2 * Math.PI * 40;
  const undoRingOffset = undoRingCircumference * (1 - undoPercent / 100);

  /* ============================================================================
   * ACTIVE GAME / GAME OVER VIEW: Focused Hands-Free Playing Screen
   * ========================================================================== */
  return (
    <div className="flow-container flow-play">
      <div className={`ambient ${auraClass}`} aria-hidden="true" />
      {playerWon && <VictoryConfetti key={snapshot.gameId} />}
      <NoticeToast controller={controller} />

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
                      <Sparkles size={14} /> Checking the starting position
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
                      <AlertTriangle size={14} /> Check the starting position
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

            {isGameActive && <OpponentRequests controller={controller} />}

            {/* Auto-offered Continue on Device prompt when player clock < 60s */}
            {controller.shouldOfferTimeScramble && (
              <div className="scramble-offer-banner" role="alert">
                <div className="scramble-offer-text">
                  <Smartphone size={17} />
                  <span>
                    <strong>Under 60s left!</strong> Continue playing directly on this device?
                  </span>
                </div>
                <div className="btn-row">
                  <button
                    type="button"
                    className="btn btn-purple btn-sm"
                    onClick={controller.enterTimeScramble}
                  >
                    Continue on Device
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
              {isCameraShiftBanner && (
                <div key={bannerKey} className="state-banner banner-amber banner-enter">
                  <div className="banner-eyebrow">
                    <span>
                      <Sparkles size={14} />{' '}
                      {controller.aiVisionBusy ? 'Recalibrating board' : 'Camera shifted'}
                    </span>
                  </div>
                  <div className="banner-headline">
                    {controller.aiVisionBusy
                      ? 'Camera or board moved — re-aligning grid...'
                      : 'Camera or board shifted — tap Recalibrate or slide it back'}
                  </div>
                  <div className="banner-actions">
                    <button
                      type="button"
                      className="btn btn-primary"
                      disabled={controller.aiVisionBusy !== null}
                      onClick={() =>
                        void controller.aiResyncBoard({ alsoRecalibrate: true })
                      }
                    >
                      <Sparkles size={16} />{' '}
                      {controller.aiVisionBusy ? 'Recalibrating…' : 'Recalibrate Board'}
                    </button>
                  </div>
                </div>
              )}

              {!isCameraShiftBanner && !restoringBoard && snapshot.phase === 'AWAITING_OPPONENT_EXECUTION' && snapshot.pendingOpponent && (() => {
                const oppMove = snapshot.pendingOpponent.move;
                const oppPrefix = formatMoveNumberPrefix(oppMove, snapshot.moveHistory.length);
                const voiceCueText =
                  controller.audioSettings.verbosity === 'concise'
                    ? oppMove.spokenShort
                    : oppMove.spokenFull;

                return (
                  <div key={bannerKey} className="state-banner banner-buoy banner-enter">
                    {snapshot.candidateMove && <Tide level={snapshot.stabilityProgress} />}
                    <PieceSvg
                      pieceId={moveToGhostPiece(oppMove).pieceId}
                      className="banner-figure is-piece"
                    />
                    <div className="banner-text">
                      <div className="banner-eyebrow">
                        <span>Play their move</span>
                        <button
                          type="button"
                          className="voice-wave-pill"
                          onClick={controller.repeatOpponentAnnouncement}
                          title="Tap to repeat voice callout"
                        >
                          <span className="voice-wave-bars" aria-hidden="true">
                            <span />
                            <span />
                            <span />
                          </span>
                          <span>&ldquo;{voiceCueText}&rdquo;</span>
                        </button>
                      </div>
                      <BigMove san={oppMove.san} />
                      <span className="banner-sub">
                        <span className="move-num-prefix">{oppPrefix}</span> {oppMove.from} →{' '}
                        {oppMove.to}
                      </span>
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
                          <CheckCircle2 size={16} /> I placed it
                        </button>
                        {controller.repeatCountdownMs > 0 && (
                          <span className="banner-timer" aria-live="off">
                            {controller.aiVisionBusy === 'escalate'
                              ? 'AI verifying…'
                              : `Repeat in ${Math.ceil(controller.repeatCountdownMs / 1000)}s`}
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                );
              })()}

              {restoringBoard && (
                <div key={`restore-${plyCount}`} className="state-banner banner-amber banner-enter">
                  <div className="banner-eyebrow">
                    <span>
                      <Undo2 size={16} /> Move taken back
                    </span>
                  </div>
                  <div className="banner-headline">
                    Set your board to match the screen
                    {snapshot.pendingOpponent &&
                      `, then play ${snapshot.pendingOpponent.move.san}`}
                  </div>
                  <div className="banner-actions">
                    <button
                      type="button"
                      className="btn btn-amber-solid"
                      onClick={controller.confirmBoardRestored}
                    >
                      <CheckCircle2 size={16} /> Board Restored
                    </button>
                  </div>
                </div>
              )}

              {!isCameraShiftBanner && !restoringBoard && heldMove && (
                <div
                  key={`held-${heldMove.move.uci}`}
                  className="state-banner banner-amber banner-enter"
                >
                  <div className="banner-eyebrow">
                    <span>
                      <Hand size={16} /> {heldMove.move.san} not sent
                    </span>
                  </div>
                  <div className="banner-headline">
                    {heldMove.reason === 'rejected'
                      ? `${heldMove.move.san} was refused. Take it back, or try again`
                      : 'Put the piece back and play another move'}
                  </div>
                  <div className="banner-actions">
                    <button
                      type="button"
                      className="btn btn-outline-light"
                      onClick={() => controller.submitManualBoardMove(heldMove.move.uci)}
                    >
                      <CheckCircle2 size={16} /> Send {heldMove.move.san}{' '}
                      {heldMove.reason === 'rejected' ? 'Again' : 'After All'}
                    </button>
                  </div>
                </div>
              )}

              {!isCameraShiftBanner &&
                !restoringBoard &&
                !heldMove &&
                snapshot.phase === 'YOUR_TURN' && (
                <div key={bannerKey} className="state-banner banner-emerald banner-enter">
                  <Tide level={snapshot.stabilityProgress} />
                  {snapshot.candidateMove && (
                    <PieceSvg
                      key={snapshot.candidateMove.uci}
                      pieceId={moveToGhostPiece(snapshot.candidateMove).pieceId}
                      className="banner-figure is-piece"
                    />
                  )}
                  <div className="banner-text">
                    <div className="banner-eyebrow">
                      <span className="stillness-badge">
                        {isHandDetected ? (
                          <>
                            <span className="hand-wave-dot" aria-hidden="true" /> Hand over the board
                          </>
                        ) : (
                          <>
                            <span className="live-pulse-dot" aria-hidden="true" /> Watching the board
                          </>
                        )}
                      </span>
                    </div>
                    {snapshot.candidateMove && controller.aiVisionBusy !== 'escalate' ? (
                      <>
                        <BigMove san={snapshot.candidateMove.san} />
                        <span className="banner-sub">
                          {snapshot.candidateMove.from} → {snapshot.candidateMove.to}. Hold still…
                        </span>
                      </>
                    ) : (
                      <>
                        <span className="banner-move-san is-long">Your move</span>
                        <span className="banner-sub">
                          {controller.aiVisionBusy === 'escalate'
                            ? 'AI is checking the board…'
                            : 'Play it on the real board.'}
                        </span>
                      </>
                    )}
                  </div>
                </div>
              )}

              {snapshot.phase === 'PENDING_SEND' && snapshot.pendingOutgoing && (() => {
                const outMove = snapshot.pendingOutgoing.move;
                return (
                  <div key={bannerKey} className="state-banner banner-cyan banner-enter">
                    <div className="undo-ring-row">
                      <div className="undo-ring-wrap" aria-hidden="true">
                        <svg viewBox="0 0 100 100" className="undo-ring-svg">
                          <circle
                            cx="50"
                            cy="50"
                            r="40"
                            fill="none"
                            stroke="rgb(4 34 45 / 0.16)"
                            strokeWidth="18"
                          />
                          <g
                            mask={`url(#${undoRingMaskId})`}
                            transform="translate(50 50)"
                          >
                            <LifeRingShape r={40} width={18} />
                          </g>
                          <mask id={undoRingMaskId} maskUnits="userSpaceOnUse" x="-50" y="-50" width="100" height="100">
                            <circle
                              r="40"
                              fill="none"
                              stroke="#fff"
                              strokeWidth="20"
                              strokeDasharray={undoRingCircumference}
                              strokeDashoffset={undoRingOffset}
                              className="undo-ring-progress"
                            />
                          </mask>
                        </svg>
                        <span className="undo-ring-time">
                          {(snapshot.pendingOutgoing.remainingUndoMs / 1000).toFixed(1)}
                        </span>
                      </div>
                      <div className="undo-ring-copy">
                        <span className="banner-eyebrow">
                          {snapshot.pendingOutgoing.pausedByHand
                            ? 'Paused while your hand is there'
                            : snapshot.pendingOutgoing.pausedByInvalidBoard
                              ? 'Paused to check the board'
                              : snapshot.pendingOutgoing.pausedByStaleCamera
                                ? 'Paused for the camera'
                                : 'Sending your move'}
                        </span>
                        <BigMove san={outMove.san} />
                        <span className="banner-sub">Put the piece back to cancel</span>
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
                );
              })()}

              {!isCameraShiftBanner && snapshot.phase === 'MISMATCH_RECOVERY' &&
                (() => {
                  const aiConfirmedMismatch =
                    controller.aiVisionLastResult?.syncKind === 'mismatch' &&
                    controller.aiVisionBusy === null &&
                    controller.aiVisionLastResult.timestamp >=
                      (snapshot.pendingOpponent?.receivedAtMs ?? 0);
                  const aiCheckingQuietly =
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
                                ? 'AI is checking the board'
                                : 'Checking the board with AI'}
                            </>
                          ) : (
                            <>
                              <AlertTriangle size={14} /> Board does not match
                            </>
                          )}
                        </span>
                      </div>
                      <div className="banner-headline">
                        {aiCheckingQuietly
                          ? `Verifying ${
                              snapshot.pendingOpponent
                                ? `${formatMoveNumberPrefix(snapshot.pendingOpponent.move, snapshot.moveHistory.length)} ${snapshot.pendingOpponent.move.san}`
                                : 'move'
                            } on the board...`
                          : (aiConfirmedMismatch && controller.aiVisionLastResult?.hint) ||
                            snapshot.mismatch?.hint ||
                            'Board does not match expected position'}
                      </div>
                      <div className="banner-actions">
                        {controller.cameraActive && (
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
                      <Smartphone size={14} /> Playing on this device
                    </span>
                  </div>
                  <div className="banner-headline">
                    {currentTurn === snapshot.playerColor
                      ? 'Tap a piece, then where it goes'
                      : `Waiting for ${snapshot.opponentName ?? 'opponent'}…`}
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

              {controller.botMoveFailed && isGameActive && (
                <div key="bot-failed" className="state-banner banner-rose banner-enter" role="alert">
                  <div className="banner-eyebrow">
                    <span>
                      <AlertTriangle size={14} /> Bot needs a nudge
                    </span>
                  </div>
                  <div className="banner-headline">Maia could not finish its move</div>
                  <div className="banner-actions">
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={controller.retryBotMove}
                    >
                      <RefreshCw size={16} /> Try Again
                    </button>
                  </div>
                </div>
              )}

              {!restoringBoard &&
                !controller.botMoveFailed &&
                snapshot.phase === 'WAITING_OPPONENT_ONLINE' && (
                <div key={bannerKey} className="state-banner banner-indigo banner-enter">
                  <div className="banner-text">
                    <div className="banner-headline">
                      {snapshot.opponentName ?? 'Your opponent'} is thinking
                    </div>
                    <span className="banner-sub">Their move will be read out loud.</span>
                  </div>
                </div>
              )}

              {snapshot.phase === 'GAME_OVER' && (
                <GameOverCard
                  key={bannerKey}
                  snapshot={snapshot}
                  openingName={openingName}
                  lichessOpen={lichessOpen}
                  exportFlash={exportFlash}
                  onShare={() => void handleShareGame()}
                  onCopyPgn={() => void handleCopyPgn()}
                  onDownloadPgn={handleDownloadPgn}
                  onCopyGameId={() => void handleCopyGameId()}
                >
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
                          isStarting ||
                            (controller.platformId === 'lichess' &&
                              controller.lichessRateLimitSec > 0)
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
                </GameOverCard>
              )}
            </div>
          </div>

          <div className="play-hud-controls">
            {/* Platform Error Strip (surfaces Rematch / Resign / Draw / Abort errors) */}
            {controller.platformError && (
              <div
                className={`inline-alert ${isReconnecting ? 'alert-amber' : 'alert-rose'}`}
                role="alert"
              >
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
                {snapshot.phase !== 'TIME_SCRAMBLE' && (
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

                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => setShowCameraModal(true)}
                >
                  <Camera size={14} /> Camera
                </button>

                {snapshot.phase !== 'TIME_SCRAMBLE' && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={controller.enterTimeScramble}
                  >
                    <Smartphone size={14} /> Continue on Device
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
                        disabled={controller.opponentStatus.drawOfferSent}
                        onClick={() => void controller.offerDraw()}
                      >
                        <Handshake size={14} />{' '}
                        {controller.opponentStatus.drawOfferSent ? 'Draw Offered' : 'Offer Draw'}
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
                          onClick={() => setShowResignConfirm(true)}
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
          </div>
        </div>

        {/* ==================== BOARD & CLOCKS COLUMN ==================== */}
        <div className="play-board-col">
          <div className={`board-stage ${isReviewing ? 'is-reviewing' : ''}`}>
            <div className={`clock-strip ${opponentTurnActive ? 'is-active' : ''}`}>
              <div className="player-meta">
                <Avatar
                  isWhite={!playerIsWhite}
                  creature={opponentCreature}
                  thinking={opponentTurnActive}
                />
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
                  <MaterialDifferenceStrip
                    pieces={opponentDiffPieces}
                    pieceColor={opponentPieceColor}
                    advantage={opponentAdvantage}
                  />
                </div>
              </div>
              {opponentClockMs !== null && (
                <div className={`clock-readout ${isGameActive && opponentClockMs < 60_000 ? 'low-time' : ''}`}>
                  <span>{formatClockMs(opponentClockMs)}</span>
                </div>
              )}
            </div>

            <ChessBoard2D
              fen={shownFen}
              orientation={boardOrientation}
              boardTheme={boardTheme}
              interactive={canTapBoard && !isReviewing}
              legalMoves={controller.legalMoves}
              onMoveUci={handleBoardMoveUci}
              onPromotionPickerChange={handlePromotionPickerChange}
              arrow={isReviewing ? null : activeArrow}
              ghostMove={isReviewing ? null : opponentGhostMove}
              lastMove={lastMove}
              pendingMove={isReviewing ? null : pendingMoveSquares}
              mismatchSquares={isReviewing ? undefined : snapshot.mismatch?.wrongSquares}
              spotlightMismatch={snapshot.phase === 'MISMATCH_RECOVERY'}
            />

            <div className={`clock-strip ${playerTurnActive ? 'is-active' : ''}`}>
              <div className="player-meta">
                <Avatar isWhite={playerIsWhite} />
                <div className="player-meta-copy">
                  <div className="player-name-line">
                    <strong>You</strong>
                    <span className="rating-tag">{playerIsWhite ? 'White' : 'Black'}</span>
                  </div>
                  <MaterialDifferenceStrip
                    pieces={playerDiffPieces}
                    pieceColor={playerPieceColor}
                    advantage={playerAdvantage}
                  />
                </div>
              </div>
              {playerClockMs !== null && (
                <div className={`clock-readout ${isGameActive && playerClockMs < 60_000 ? 'low-time' : ''}`}>
                  <span>{formatClockMs(playerClockMs)}</span>
                </div>
              )}
            </div>

            <MovesPanel
              moves={snapshot.moveHistory}
              openingName={openingName}
              reviewPly={reviewPly}
              onReview={handleReview}
              showControls={snapshot.phase === 'GAME_OVER'}
              autoPlaying={replaying}
              onToggleAutoPlay={handleToggleReplay}
            />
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
        <ConfirmSheet
          title="Leave Current Game?"
          cancelLabel="Stay in Game"
          confirmLabel="Return to Home"
          onCancel={() => setShowLeaveGameConfirm(false)}
          onConfirm={() => {
            setShowLeaveGameConfirm(false);
            controller.resetGame();
          }}
        >
          {controller.platformId === 'lichess'
            ? 'Your Lichess game stays active online and can be resumed from the home screen.'
            : 'This will end the current bot game.'}
        </ConfirmSheet>
      )}

      {showResignConfirm && (
        <ConfirmSheet
          title="Resign This Game?"
          cancelLabel="Keep Playing"
          confirmLabel="Resign"
          onCancel={() => setShowResignConfirm(false)}
          onConfirm={() => {
            setShowResignConfirm(false);
            void controller.resignGame();
          }}
        >
          {snapshot.opponentName ?? 'Your opponent'} will be awarded the win.
        </ConfirmSheet>
      )}
    </div>
  );
}
