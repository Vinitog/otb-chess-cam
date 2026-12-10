import { Chess } from 'chess.js';
import type { SquareName } from '../types/index.ts';

export type CapturedPieceType = 'q' | 'r' | 'b' | 'n' | 'p';

export interface MaterialState {
  /** Black pieces captured by White, ordered Q, R, B, N, P. */
  capturedByWhite: CapturedPieceType[];
  /** White pieces captured by Black, ordered Q, R, B, N, P. */
  capturedByBlack: CapturedPieceType[];
  /**
   * Standard material balance from White's perspective (Q=9, R=5, B=3, N=3, P=1).
   * Positive when White is ahead, negative when Black is ahead, 0 when equal.
   */
  whiteAdvantage: number;
}

const PIECE_ORDER: readonly CapturedPieceType[] = ['q', 'r', 'b', 'n', 'p'];

const STARTING_COUNTS: Readonly<Record<CapturedPieceType, number>> = {
  q: 1,
  r: 2,
  b: 2,
  n: 2,
  p: 8,
};

const PIECE_VALUES: Readonly<Record<CapturedPieceType, number>> = {
  q: 9,
  r: 5,
  b: 3,
  n: 3,
  p: 1,
};

export const LICHESS_PASTE_URL = 'https://lichess.org/paste';

/**
 * Computes captured pieces for both sides and standard material advantage from a FEN string.
 * Handles promotions safely by clamping missing counts per piece type to >= 0 while
 * calculating material balance from the actual pieces remaining on the board.
 */
export function computeMaterialState(fen: string): MaterialState {
  const empty: MaterialState = {
    capturedByWhite: [],
    capturedByBlack: [],
    whiteAdvantage: 0,
  };

  if (typeof fen !== 'string') return empty;
  const placement = fen.trim().split(/\s+/)[0];
  if (!placement) return empty;

  const ranks = placement.split('/');
  if (ranks.length !== 8) return empty;

  const whiteCounts: Record<CapturedPieceType, number> = { q: 0, r: 0, b: 0, n: 0, p: 0 };
  const blackCounts: Record<CapturedPieceType, number> = { q: 0, r: 0, b: 0, n: 0, p: 0 };

  for (const rank of ranks) {
    let files = 0;
    for (let i = 0; i < rank.length; i++) {
      const ch = rank[i];
      if (ch >= '1' && ch <= '8') {
        files += Number(ch);
        continue;
      }
      files += 1;
      switch (ch) {
        case 'Q':
          whiteCounts.q += 1;
          break;
        case 'R':
          whiteCounts.r += 1;
          break;
        case 'B':
          whiteCounts.b += 1;
          break;
        case 'N':
          whiteCounts.n += 1;
          break;
        case 'P':
          whiteCounts.p += 1;
          break;
        case 'q':
          blackCounts.q += 1;
          break;
        case 'r':
          blackCounts.r += 1;
          break;
        case 'b':
          blackCounts.b += 1;
          break;
        case 'n':
          blackCounts.n += 1;
          break;
        case 'p':
          blackCounts.p += 1;
          break;
        case 'K':
        case 'k':
          break;
        default:
          return empty;
      }
    }
    if (files !== 8) return empty;
  }

  const capturedByWhite: CapturedPieceType[] = [];
  const capturedByBlack: CapturedPieceType[] = [];
  let whiteMaterial = 0;
  let blackMaterial = 0;

  for (const type of PIECE_ORDER) {
    const missingBlack = Math.max(0, STARTING_COUNTS[type] - blackCounts[type]);
    for (let i = 0; i < missingBlack; i++) {
      capturedByWhite.push(type);
    }

    const missingWhite = Math.max(0, STARTING_COUNTS[type] - whiteCounts[type]);
    for (let i = 0; i < missingWhite; i++) {
      capturedByBlack.push(type);
    }

    whiteMaterial += whiteCounts[type] * PIECE_VALUES[type];
    blackMaterial += blackCounts[type] * PIECE_VALUES[type];
  }

  return {
    capturedByWhite,
    capturedByBlack,
    whiteAdvantage: whiteMaterial - blackMaterial,
  };
}

/**
 * Returns the algebraic square name (e.g. 'e1') of the king currently in check,
 * or null if the side to move is not in check (or if the FEN is invalid).
 */
export function findCheckedKingSquare(fen: string): SquareName | null {
  if (typeof fen !== 'string' || !fen.trim()) return null;
  try {
    const chess = new Chess(fen);
    if (!chess.inCheck()) return null;
    const turn = chess.turn();
    const board = chess.board();
    for (let r = 0; r < board.length; r++) {
      const row = board[r];
      for (let c = 0; c < row.length; c++) {
        const cell = row[c];
        if (cell && cell.type === 'k' && cell.color === turn) {
          return cell.square;
        }
      }
    }
    return null;
  } catch {
    return null;
  }
}

/**
 * Returns the Lichess PGN import / analysis URL.
 * Paired with copying the game PGN to clipboard so players can paste and analyze
 * full games of any length with headers intact.
 */
export function buildLichessAnalysisUrl(_pgn: string): string {
  return LICHESS_PASTE_URL;
}

const GAME_STATUS_LABELS: Readonly<Record<string, string>> = {
  mate: 'Checkmate',
  resign: 'Resignation',
  stalemate: 'Stalemate',
  timeout: 'Time Out',
  outoftime: 'Time Out',
  draw: 'Draw',
  aborted: 'Aborted',
  nostart: 'Not Started',
  cheat: 'Fair Play',
  variantend: 'Variant End',
  unknownfinish: 'Finished',
};

/**
 * Formats an internal GameStatus string (e.g. 'outoftime', 'mate', 'noStart')
 * into a clean human-readable label for the Game Over banner.
 */
export function formatGameStatus(status?: string | null): string {
  if (!status) return 'Finished';
  const normalized = status.trim().toLowerCase();
  return GAME_STATUS_LABELS[normalized] ?? 'Finished';
}
