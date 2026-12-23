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
import { DEFAULT_BOARD_THEME, type BoardTheme } from './boardThemes.ts';
import { PieceSvg } from './art/pieces.tsx';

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
  /** Visual color palette for the 2D board squares. Defaults to the app's own. */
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
  amber: '#ff6b2c',
  cyan: '#0b7f96',
  emerald: '#12a673',
  rose: '#d42a46',
};

const countPieces = (fen: string) => fen.split(' ')[0].replace(/[^a-z]/gi, '').length;

interface GlideTransitionState {
  prevFen: string;
  prevOrientation: BoardOrientation;
  seq: number;
  glides: Record<SquareName, GlideOffset>;
  /** Where the last piece came down, and whether it took something. */
  landing: { square: SquareName; isCapture: boolean } | null;
}

export function ChessBoard2D({
  fen,
  orientation,
  boardTheme = DEFAULT_BOARD_THEME,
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
    landing: null,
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
      landing:
        nextGlides && lastMove
          ? { square: lastMove.to, isCapture: countPieces(fen) < countPieces(glideState.prevFen) }
          : null,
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

              {glideState.landing?.square === square && (
                <span
                  key={`landing-${glideState.seq}`}
                  className={`piece-landing ${glideState.landing.isCapture ? 'is-capture' : ''}`}
                  aria-hidden="true"
                />
              )}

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
