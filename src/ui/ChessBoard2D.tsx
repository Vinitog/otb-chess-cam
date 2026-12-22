import { useEffect, useMemo, useState, type CSSProperties } from 'react';
import {
  PieceClassIndex,
  type BoardOrientation,
  type MoveDetail,
  type PieceClassId,
  type SquareName,
} from '../types/index.ts';
import { fenToBoardClasses, indexToSquare, squareToIndex } from '../core/legalMoveTracker.ts';
import { findCheckedKingSquare } from './materialUtils.ts';

export type BoardTheme = 'green' | 'walnut' | 'slate' | 'brass';

export interface BoardArrow {
  from: SquareName;
  to: SquareName;
  color: 'amber' | 'cyan' | 'emerald' | 'rose';
}

export interface BoardGhostMove {
  to: SquareName;
  pieceId: PieceClassId;
}

export interface ChessBoard2DProps {
  fen: string;
  orientation: BoardOrientation;
  /** Visual color palette for the 2D board squares. Defaults to 'green'. */
  boardTheme?: BoardTheme;
  /** Enables tap-to-move (used in Continue on Device / TIME_SCRAMBLE mode). */
  interactive?: boolean;
  /** Legal moves available for tap-to-move highlighting & validation. */
  legalMoves?: readonly MoveDetail[];
  /** Callback when the user completes a tap-to-move on the 2D board. */
  onMoveUci?: (uci: string) => void;
  /** Told how to close the promotion picker while it is open (null once closed). */
  onPromotionPickerChange?: (close: (() => void) | null) => void;
  /** Optional primary arrow (e.g. pending opponent move g8 -> f6). */
  arrow?: BoardArrow | null;
  /** Optional bobbing ghost piece preview at the opponent's destination square. */
  ghostMove?: BoardGhostMove | null;
  /** Optional last move squares to highlight subtly. */
  lastMove?: { from: SquareName; to: SquareName } | null;
  /** Optional pending outgoing move squares to highlight in cyan/amber. */
  pendingMove?: { from: SquareName; to: SquareName } | null;
  /** Optional mismatch squares highlighted in pulsing rose/red. */
  mismatchSquares?: readonly SquareName[];
  /** When true and mismatchSquares is non-empty, dims non-mismatch squares for instant recovery focus. */
  spotlightMismatch?: boolean;
  /** Optional 64-element heatmap (a8..h1) overlay. */
  heatmap?: { values: number[]; mode: 'confidence' | 'diff' } | null;
  /** Optional subtle caption shown if interactive mode is active. */
  interactionHint?: string;
}

const FILES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'] as const;

/**
 * Crisp inline vector SVG chess pieces with high contrast on dark-OLED themes.
 */
function PieceSvg({ pieceId }: { pieceId: PieceClassId }) {
  const isWhite = pieceId >= PieceClassIndex.wP && pieceId <= PieceClassIndex.wK;
  const fill = isWhite ? '#f8fafc' : '#111827';
  const stroke = isWhite ? '#0f172a' : '#e2e8f0';
  const detailStroke = isWhite ? '#1e293b' : '#cbd5e1';

  const kind = isWhite ? pieceId - 1 : pieceId - 7; // 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K

  switch (kind) {
    case 0: // Pawn
      return (
        <svg viewBox="0 0 45 45" className="chess-piece-svg" aria-hidden="true">
          <path
            d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z"
            fill={fill}
            stroke={stroke}
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      );
    case 1: // Knight
      return (
        <svg viewBox="0 0 45 45" className="chess-piece-svg" aria-hidden="true">
          <g fill={fill} stroke={stroke} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21" />
            <path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3" />
            <circle cx="15" cy="15.5" r="1.2" fill={detailStroke} stroke="none" />
          </g>
        </svg>
      );
    case 2: // Bishop
      return (
        <svg viewBox="0 0 45 45" className="chess-piece-svg" aria-hidden="true">
          <g fill={fill} stroke={stroke} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z" />
            <path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z" />
            <circle cx="22.5" cy="8" r="2.5" />
            <path d="M17.5 26h10M15 30h15M22.5 15.5v5M20 18h5" fill="none" stroke={detailStroke} strokeWidth="1.5" />
          </g>
        </svg>
      );
    case 3: // Rook
      return (
        <svg viewBox="0 0 45 45" className="chess-piece-svg" aria-hidden="true">
          <g fill={fill} stroke={stroke} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5" />
            <path d="M34 14l-3 3H14l-3-3" />
            <path d="M31 17v12.5H14V17" />
            <path d="M31 29.5l1.5 2.5h-20l1.5-2.5" />
            <path d="M14 17h17M14 29.5h17" fill="none" stroke={detailStroke} strokeWidth="1.4" />
          </g>
        </svg>
      );
    case 4: // Queen
      return (
        <svg viewBox="0 0 45 45" className="chess-piece-svg" aria-hidden="true">
          <g fill={fill} stroke={stroke} strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
            <circle cx="6" cy="12" r="2.4" />
            <circle cx="14" cy="9" r="2.4" />
            <circle cx="22.5" cy="8" r="2.4" />
            <circle cx="31" cy="9" r="2.4" />
            <circle cx="39" cy="12" r="2.4" />
            <path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z" />
            <path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z" />
            <path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" fill="none" stroke={detailStroke} strokeWidth="1.4" />
          </g>
        </svg>
      );
    case 5: // King
      return (
        <svg viewBox="0 0 45 45" className="chess-piece-svg" aria-hidden="true">
          <g fill={fill} stroke={stroke} strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M22.5 11.63V6M20 8h5" fill="none" strokeWidth="2.1" />
            <path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5" />
            <path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z" />
            <path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0" fill="none" stroke={detailStroke} strokeWidth="1.4" />
          </g>
        </svg>
      );
    default:
      return null;
  }
}

function squareToVisualPos(
  sq: SquareName,
  orientation: BoardOrientation
): { row: number; col: number } {
  const idx = squareToIndex(sq);
  const canonRow = idx >> 3; // 0 = rank 8, 7 = rank 1
  const canonCol = idx & 7; // 0 = file a, 7 = file h
  return {
    row: orientation === 'white' ? canonRow : 7 - canonRow,
    col: orientation === 'white' ? canonCol : 7 - canonCol,
  };
}

function squareToBoardCoords(
  sq: SquareName,
  orientation: BoardOrientation
): { x: number; y: number } {
  const { row, col } = squareToVisualPos(sq, orientation);
  return {
    x: col * 12.5 + 6.25,
    y: row * 12.5 + 6.25,
  };
}

interface GlideOffset {
  dx: number;
  dy: number;
}

const CASTLE_ROOK_MOVES: ReadonlyArray<{
  kingFrom: SquareName;
  kingTo: SquareName;
  kingPiece: PieceClassId;
  rookFrom: SquareName;
  rookTo: SquareName;
  rookPiece: PieceClassId;
}> = [
  {
    kingFrom: 'e1',
    kingTo: 'g1',
    kingPiece: PieceClassIndex.wK,
    rookFrom: 'h1',
    rookTo: 'f1',
    rookPiece: PieceClassIndex.wR,
  },
  {
    kingFrom: 'e1',
    kingTo: 'c1',
    kingPiece: PieceClassIndex.wK,
    rookFrom: 'a1',
    rookTo: 'd1',
    rookPiece: PieceClassIndex.wR,
  },
  {
    kingFrom: 'e8',
    kingTo: 'g8',
    kingPiece: PieceClassIndex.bK,
    rookFrom: 'h8',
    rookTo: 'f8',
    rookPiece: PieceClassIndex.bR,
  },
  {
    kingFrom: 'e8',
    kingTo: 'c8',
    kingPiece: PieceClassIndex.bK,
    rookFrom: 'a8',
    rookTo: 'd8',
    rookPiece: PieceClassIndex.bR,
  },
];

/**
 * Computes visual (dx, dy) square offsets for pieces that just moved between `prevFen` and `nextFen`.
 * Returns null if the transition is not a single-move delta (e.g. game reset or arbitrary FEN jump)
 * so pieces never glitch-glide across unrelated positions.
 */
export function computeGlideOffsets(
  prevFen: string,
  nextFen: string,
  lastMove: { from: SquareName; to: SquareName } | null,
  orientation: BoardOrientation
): Record<SquareName, GlideOffset> | null {
  if (!lastMove || prevFen === nextFen || lastMove.from === lastMove.to) return null;

  let prevClasses: PieceClassId[];
  let nextClasses: PieceClassId[];
  let fromIdx: number;
  let toIdx: number;
  try {
    prevClasses = fenToBoardClasses(prevFen);
    nextClasses = fenToBoardClasses(nextFen);
    fromIdx = squareToIndex(lastMove.from);
    toIdx = squareToIndex(lastMove.to);
  } catch {
    return null;
  }

  if (
    prevClasses[fromIdx] === PieceClassIndex.Empty ||
    nextClasses[fromIdx] !== PieceClassIndex.Empty ||
    nextClasses[toIdx] === PieceClassIndex.Empty
  ) {
    return null;
  }

  // Ensure the moving/promoting piece kept the same color at the destination square.
  const prevWasWhite =
    prevClasses[fromIdx] >= PieceClassIndex.wP && prevClasses[fromIdx] <= PieceClassIndex.wK;
  const nextIsWhite =
    nextClasses[toIdx] >= PieceClassIndex.wP && nextClasses[toIdx] <= PieceClassIndex.wK;
  if (prevWasWhite !== nextIsWhite) {
    return null;
  }

  // Normal move/capture/promotion touches 2 squares, en passant touches 3, castling touches 4.
  let changedSquares = 0;
  for (let i = 0; i < 64; i++) {
    if (prevClasses[i] !== nextClasses[i]) {
      changedSquares += 1;
      if (changedSquares > 4) return null;
    }
  }
  if (changedSquares < 2) return null;

  const fromPos = squareToVisualPos(lastMove.from, orientation);
  const toPos = squareToVisualPos(lastMove.to, orientation);
  const offsets: Record<SquareName, GlideOffset> = {
    [lastMove.to]: {
      dx: fromPos.col - toPos.col,
      dy: fromPos.row - toPos.row,
    },
  };

  for (const castle of CASTLE_ROOK_MOVES) {
    if (lastMove.from === castle.kingFrom && lastMove.to === castle.kingTo) {
      const rookFromIdx = squareToIndex(castle.rookFrom);
      const rookToIdx = squareToIndex(castle.rookTo);
      if (
        prevClasses[fromIdx] === castle.kingPiece &&
        nextClasses[toIdx] === castle.kingPiece &&
        prevClasses[rookFromIdx] === castle.rookPiece &&
        nextClasses[rookToIdx] === castle.rookPiece &&
        nextClasses[rookFromIdx] === PieceClassIndex.Empty
      ) {
        const rookFromPos = squareToVisualPos(castle.rookFrom, orientation);
        const rookToPos = squareToVisualPos(castle.rookTo, orientation);
        offsets[castle.rookTo] = {
          dx: rookFromPos.col - rookToPos.col,
          dy: rookFromPos.row - rookToPos.row,
        };
      }
      break;
    }
  }

  return offsets;
}

const PIECE_ARIA_LABELS: Readonly<Record<PieceClassId, string>> = {
  [PieceClassIndex.Empty]: 'empty',
  [PieceClassIndex.wP]: 'White Pawn',
  [PieceClassIndex.wN]: 'White Knight',
  [PieceClassIndex.wB]: 'White Bishop',
  [PieceClassIndex.wR]: 'White Rook',
  [PieceClassIndex.wQ]: 'White Queen',
  [PieceClassIndex.wK]: 'White King',
  [PieceClassIndex.bP]: 'Black Pawn',
  [PieceClassIndex.bN]: 'Black Knight',
  [PieceClassIndex.bB]: 'Black Bishop',
  [PieceClassIndex.bR]: 'Black Rook',
  [PieceClassIndex.bQ]: 'Black Queen',
  [PieceClassIndex.bK]: 'Black King',
};

const PROMOTION_CHOICES = [
  { piece: 'q', label: 'queen', white: PieceClassIndex.wQ, black: PieceClassIndex.bQ },
  { piece: 'n', label: 'knight', white: PieceClassIndex.wN, black: PieceClassIndex.bN },
  { piece: 'r', label: 'rook', white: PieceClassIndex.wR, black: PieceClassIndex.bR },
  { piece: 'b', label: 'bishop', white: PieceClassIndex.wB, black: PieceClassIndex.bB },
] as const;

const ARROW_COLOR_MAP: Record<BoardArrow['color'], string> = {
  amber: '#f59e0b',
  cyan: '#38bdf8',
  emerald: '#10b981',
  rose: '#f43f5e',
};

interface GlideTransitionState {
  prevFen: string;
  prevOrientation: BoardOrientation;
  seq: number;
  glides: Record<SquareName, GlideOffset>;
}

export function ChessBoard2D({
  fen,
  orientation,
  boardTheme = 'green',
  interactive = false,
  legalMoves = [],
  onMoveUci,
  onPromotionPickerChange,
  arrow,
  ghostMove,
  lastMove,
  pendingMove,
  mismatchSquares = [],
  spotlightMismatch = false,
  heatmap,
  interactionHint,
}: ChessBoard2DProps) {
  const [selectedSquare, setSelectedSquare] = useState<SquareName | null>(null);
  /** Destination awaiting a promotion piece choice. */
  const [promotionSquare, setPromotionSquare] = useState<SquareName | null>(null);
  const [glideState, setGlideState] = useState<GlideTransitionState>(() => ({
    prevFen: fen,
    prevOrientation: orientation,
    seq: 0,
    glides: {},
  }));

  useEffect(() => {
    setSelectedSquare(null);
    setPromotionSquare(null);
  }, [fen, interactive]);

  useEffect(() => {
    if (!promotionSquare) return;
    onPromotionPickerChange?.(() => setPromotionSquare(null));
    return () => onPromotionPickerChange?.(null);
  }, [promotionSquare, onPromotionPickerChange]);

  useEffect(() => {
    if (!promotionSquare) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPromotionSquare(null);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [promotionSquare]);

  if (glideState.prevFen !== fen || glideState.prevOrientation !== orientation) {
    const nextGlides =
      glideState.prevOrientation === orientation && glideState.prevFen !== fen
        ? computeGlideOffsets(glideState.prevFen, fen, lastMove ?? null, orientation)
        : null;
    setGlideState({
      prevFen: fen,
      prevOrientation: orientation,
      seq: nextGlides ? glideState.seq + 1 : glideState.seq,
      glides: nextGlides ?? {},
    });
  }

  const activeSelectedSquare = interactive ? selectedSquare : null;

  const classes = useMemo(() => {
    try {
      return fenToBoardClasses(fen);
    } catch {
      return new Array<PieceClassId>(64).fill(PieceClassIndex.Empty);
    }
  }, [fen]);

  const checkedKingSquare = useMemo(() => findCheckedKingSquare(fen), [fen]);

  const mismatchSet = useMemo(
    () => new Set(mismatchSquares.map((s) => s.toLowerCase())),
    [mismatchSquares]
  );

  // Legal destinations from currently selected square
  const legalTargets = useMemo(() => {
    const map = new Map<SquareName, MoveDetail>();
    if (!activeSelectedSquare) return map;
    for (const m of legalMoves) {
      if (m.from === activeSelectedSquare) {
        if (!map.has(m.to)) map.set(m.to, m);
      }
    }
    return map;
  }, [legalMoves, activeSelectedSquare]);

  // All squares that have at least one legal move
  const movableFromSet = useMemo(() => {
    const set = new Set<SquareName>();
    for (const m of legalMoves) set.add(m.from);
    return set;
  }, [legalMoves]);

  const handleSquareClick = (sq: SquareName) => {
    if (!interactive || !onMoveUci) return;

    if (activeSelectedSquare && legalTargets.has(sq)) {
      const move = legalTargets.get(sq)!;
      if (move.promotion) {
        setPromotionSquare(sq);
        return;
      }
      setSelectedSquare(null);
      onMoveUci(move.uci);
      return;
    }

    if (activeSelectedSquare === sq) {
      setSelectedSquare(null);
      return;
    }

    if (movableFromSet.has(sq)) {
      setSelectedSquare(sq);
    } else {
      setSelectedSquare(null);
    }
  };

  // Visual 0..63 order depending on board orientation
  const visualSquares = useMemo(() => {
    const list: Array<{
      canonIndex: number;
      square: SquareName;
      visualRow: number;
      visualCol: number;
      isLight: boolean;
    }> = [];
    for (let vRow = 0; vRow < 8; vRow++) {
      for (let vCol = 0; vCol < 8; vCol++) {
        const canonRow = orientation === 'white' ? vRow : 7 - vRow;
        const canonCol = orientation === 'white' ? vCol : 7 - vCol;
        const canonIndex = canonRow * 8 + canonCol;
        list.push({
          canonIndex,
          square: indexToSquare(canonIndex),
          visualRow: vRow,
          visualCol: vCol,
          isLight: (canonRow + canonCol) % 2 === 0,
        });
      }
    }
    return list;
  }, [orientation]);

  const arrowGeom = useMemo(() => {
    if (!arrow) return null;
    try {
      const from = squareToBoardCoords(arrow.from, orientation);
      const to = squareToBoardCoords(arrow.to, orientation);
      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const len = Math.hypot(dx, dy);
      if (len < 0.1) return null;

      // Subtle quadratic arc curvature so trajectories feel fluid and never obscure intermediate squares
      const arcSign = dx >= 0 ? -1 : 1;
      const curveOffset = Math.min(8.5, Math.max(2.6, len * 0.16)) * arcSign;
      const mx = (from.x + to.x) / 2;
      const my = (from.y + to.y) / 2;
      const nx = -dy / len;
      const ny = dx / len;
      const cx = mx + nx * curveOffset;
      const cy = my + ny * curveOffset;

      // Tangent at the endpoint of quadratic Bézier Q(from, ctrl, to) points along (to - ctrl)
      const tdx = to.x - cx;
      const tdy = to.y - cy;
      const tLen = Math.hypot(tdx, tdy) || 1;
      const ux = tdx / tLen;
      const uy = tdy / tLen;
      const px = -uy;
      const py = ux;

      const headLength = 5.4;
      const headHalfWidth = 3.2;
      const tipX = to.x + ux * 1.1;
      const tipY = to.y + uy * 1.1;
      const baseX = tipX - ux * headLength;
      const baseY = tipY - uy * headLength;
      const endX = baseX + ux * 0.7;
      const endY = baseY + uy * 0.7;

      const leftX = baseX + px * headHalfWidth;
      const leftY = baseY + py * headHalfWidth;
      const rightX = baseX - px * headHalfWidth;
      const rightY = baseY - py * headHalfWidth;

      return {
        fromX: from.x,
        fromY: from.y,
        pathD: `M ${from.x.toFixed(2)} ${from.y.toFixed(2)} Q ${cx.toFixed(2)} ${cy.toFixed(2)} ${endX.toFixed(2)} ${endY.toFixed(2)}`,
        headPoints: `${tipX.toFixed(2)},${tipY.toFixed(2)} ${leftX.toFixed(2)},${leftY.toFixed(2)} ${rightX.toFixed(2)},${rightY.toFixed(2)}`,
        color: ARROW_COLOR_MAP[arrow.color],
      };
    } catch {
      return null;
    }
  }, [arrow, orientation]);

  // Choices run from the promotion square back toward the player, queen first
  const promotionPicker = useMemo(() => {
    if (!promotionSquare || !activeSelectedSquare) return null;
    const { row, col } = squareToVisualPos(promotionSquare, orientation);
    const isWhite = promotionSquare.endsWith('8');
    const options = PROMOTION_CHOICES.flatMap((choice) => {
      const move = legalMoves.find(
        (m) =>
          m.from === activeSelectedSquare && m.to === promotionSquare && m.promotion === choice.piece
      );
      return move
        ? [{ uci: move.uci, label: choice.label, pieceId: isWhite ? choice.white : choice.black }]
        : [];
    });
    return { col, fromTop: row === 0, options };
  }, [promotionSquare, activeSelectedSquare, legalMoves, orientation]);

  const spotlightActive = spotlightMismatch && mismatchSet.size > 0;
  const themeClass = `board-theme-${boardTheme}`;

  return (
    <div className={`chessboard-shell ${themeClass}`}>
      <div
        className={`chessboard-grid ${themeClass} ${interactive ? 'is-interactive' : ''} ${
          spotlightActive ? 'is-spotlight' : ''
        }`}
        role="group"
        aria-label="Chessboard"
      >
        {visualSquares.map(({ canonIndex, square, visualRow, visualCol, isLight }) => {
          const pieceId = classes[canonIndex];
          const isSelected = activeSelectedSquare === square;
          const isTarget = legalTargets.has(square);
          const isLast = lastMove && (lastMove.from === square || lastMove.to === square);
          const isPending =
            pendingMove && (pendingMove.from === square || pendingMove.to === square);
          const isMismatch = mismatchSet.has(square);
          const isSpotlightDimmed =
            spotlightActive && !isMismatch && !(arrow && (arrow.from === square || arrow.to === square));
          const isGhostTarget = Boolean(ghostMove && ghostMove.to === square);
          const isMovable = interactive && movableFromSet.has(square);
          const isInCheck = checkedKingSquare === square;
          const glide = glideState.glides[square];

          const heatVal = heatmap ? heatmap.values[canonIndex] : null;
          let heatStyle: string | undefined;
          if (heatVal !== null && heatVal !== undefined) {
            if (heatmap?.mode === 'diff') {
              heatStyle =
                heatVal >= 0.35
                  ? `rgba(245, 158, 11, ${Math.min(0.65, 0.2 + heatVal * 0.45)})`
                  : undefined;
            } else {
              heatStyle =
                heatVal < 0.55
                  ? `rgba(244, 63, 94, ${Math.min(0.58, (1 - heatVal) * 0.65)})`
                  : undefined;
            }
          }

          const showRankLabel = visualCol === 0;
          const showFileLabel = visualRow === 7;
          const rankLabel = String(8 - (canonIndex >> 3));
          const fileLabel = FILES[canonIndex & 7];

          return (
            <button
              key={square}
              type="button"
              className={[
                'board-sq',
                isLight ? 'sq-light' : 'sq-dark',
                isLast ? 'sq-last' : '',
                isPending ? 'sq-pending' : '',
                isSelected ? 'sq-selected' : '',
                isMismatch ? 'sq-mismatch' : '',
                isSpotlightDimmed ? 'sq-spotlight-dim' : '',
                isGhostTarget ? 'sq-ghost-target' : '',
                isMovable ? 'sq-movable' : '',
                isInCheck ? 'sq-in-check' : '',
                glide ? 'sq-gliding' : '',
              ]
                .filter(Boolean)
                .join(' ')}
              onClick={() => handleSquareClick(square)}
              aria-label={`${square}, ${PIECE_ARIA_LABELS[pieceId]}`}
              disabled={!interactive}
            >
              {heatStyle && (
                <span className="sq-heat-layer" style={{ backgroundColor: heatStyle }} />
              )}

              {showRankLabel && <span className="sq-coord sq-rank">{rankLabel}</span>}
              {showFileLabel && <span className="sq-coord sq-file">{fileLabel}</span>}

              {pieceId !== PieceClassIndex.Empty && (
                <span
                  key={glide ? `glide-${glideState.seq}` : 'piece'}
                  className={`board-piece-wrap ${glide ? 'piece-gliding' : ''}`}
                  style={
                    glide
                      ? ({
                          '--glide-x': glide.dx,
                          '--glide-y': glide.dy,
                        } as CSSProperties)
                      : undefined
                  }
                >
                  <PieceSvg pieceId={pieceId} />
                </span>
              )}

              {isGhostTarget && ghostMove && (
                <span className="board-ghost-piece" aria-hidden="true">
                  <PieceSvg pieceId={ghostMove.pieceId} />
                </span>
              )}

              {isTarget && (
                <span
                  className={
                    pieceId !== PieceClassIndex.Empty ? 'sq-capture-ring' : 'sq-move-dot'
                  }
                />
              )}
            </button>
          );
        })}

        {arrowGeom && arrow && (
          <svg
            key={`${arrow.from}-${arrow.to}-${arrow.color}`}
            className={`chessboard-arrow-layer arrow-animate ${
              arrow.color === 'amber' ? 'arrow-pulse' : ''
            }`}
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            aria-hidden="true"
          >
            <circle
              className="chessboard-arrow-origin"
              cx={arrowGeom.fromX}
              cy={arrowGeom.fromY}
              r="2.4"
              fill={arrowGeom.color}
              fillOpacity="0.82"
            />
            <path
              className="chessboard-arrow-line"
              pathLength={100}
              d={arrowGeom.pathD}
              fill="none"
              stroke={arrowGeom.color}
              strokeWidth="2.45"
              strokeLinecap="round"
              strokeOpacity="0.9"
            />
            <polygon
              className="chessboard-arrow-head"
              points={arrowGeom.headPoints}
              fill={arrowGeom.color}
              fillOpacity="0.94"
            />
          </svg>
        )}

        {promotionPicker && (
          <div
            className="promotion-scrim"
            role="dialog"
            aria-label="Choose promotion piece"
            onClick={() => setPromotionSquare(null)}
          >
            <div
              className={`promotion-column ${promotionPicker.fromTop ? 'from-top' : 'from-bottom'}`}
              style={{ left: `${promotionPicker.col * 12.5}%` }}
            >
              {promotionPicker.options.map((opt, i) => (
                <button
                  key={opt.uci}
                  type="button"
                  className="promotion-choice"
                  autoFocus={i === 0}
                  aria-label={`Promote to ${opt.label}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    setPromotionSquare(null);
                    setSelectedSquare(null);
                    onMoveUci?.(opt.uci);
                  }}
                >
                  <PieceSvg pieceId={opt.pieceId} />
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {interactionHint && <div className="chessboard-hint">{interactionHint}</div>}
    </div>
  );
}
