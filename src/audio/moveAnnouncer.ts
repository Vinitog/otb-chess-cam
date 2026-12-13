/**
 * Pure spoken-English chess move and cue formatter for hands-free TTS callouts.
 *
 * Supports two verbosity presets:
 * - `concise` (default): Standard spoken SAN (e.g. "Knight f 6", "Bishop takes f 7, check", "e 4").
 * - `guided`: Explicit origin + destination for effortless physical piece placement
 *   (e.g. "Knight g 8 to f 6", "Bishop c 4 takes f 7, check", "White castles kingside",
 *   "Pawn e 7 to e 8, promotes to Queen", "e 5 takes d 6, en passant").
 *
 * Separates algebraic file letters and rank digits ("g 8" instead of "g8") so mobile TTS
 * engines (iOS Safari, Android Chrome) pronounce squares clearly instead of slurring them.
 */

import type {
  AudioCue,
  MismatchDiagnostics,
  MoveDetail,
  PieceType,
  PlayerColor,
  PromotionPiece,
  SquareName,
} from '../types/index.ts';
import type { GameEventSoundKind } from './soundEffects.ts';

export type AnnouncementVerbosity = 'guided' | 'concise';

export interface FormatCueOptions {
  verbosity?: AnnouncementVerbosity;
  /** Optional rich MoveDetail when available alongside an AudioCue. */
  moveDetail?: MoveDetail;
}

const PIECE_NAMES: Record<PieceType, string> = {
  p: 'Pawn',
  n: 'Knight',
  b: 'Bishop',
  r: 'Rook',
  q: 'Queen',
  k: 'King',
};

const SAN_LETTER_TO_PIECE: Record<string, PieceType> = {
  N: 'n',
  B: 'b',
  R: 'r',
  Q: 'q',
  K: 'k',
};

interface NormalizedMoveInput {
  from: SquareName;
  to: SquareName;
  piece: PieceType;
  color: PlayerColor;
  san: string;
  isCapture: boolean;
  isEnPassant: boolean;
  castleSide: 'kingside' | 'queenside' | null;
  promotion?: PromotionPiece;
}

/**
 * Format an algebraic square name for crisp TTS pronunciation: "g8" -> "g 8".
 */
export function formatSquareSpoken(square: SquareName): string {
  const trimmed = square.trim().toLowerCase();
  if (/^[a-h][1-8]$/.test(trimmed)) {
    return `${trimmed[0]} ${trimmed[1]}`;
  }
  return trimmed;
}

const PIECE_CODE_NAMES: Record<string, string> = {
  wP: 'white pawn',
  wN: 'white knight',
  wB: 'white bishop',
  wR: 'white rook',
  wQ: 'white queen',
  wK: 'white king',
  bP: 'black pawn',
  bN: 'black knight',
  bB: 'black bishop',
  bR: 'black rook',
  bQ: 'black queen',
  bK: 'black king',
};

/**
 * Replace internal 2-char piece codes (e.g. "wP", "bN") with natural spoken English
 * ("white pawn", "black knight"). Case-sensitive so normal words are untouched.
 */
export function expandPieceCodesInText(text: string): string {
  return text.replace(/\b([wb][PNBRQK])\b/g, (match) => PIECE_CODE_NAMES[match] ?? match);
}

/**
 * Expand standalone algebraic squares and any stray internal piece codes inside
 * freeform sentences so TTS reads "wP on b2" as "white pawn on b 2" and
 * "Move rook h8 to f8" as "Move rook h 8 to f 8".
 */
export function expandSquaresInText(text: string): string {
  return expandPieceCodesInText(text).replace(
    /\b([a-h])([1-8])\b/gi,
    (_, file: string, rank: string) => {
      return `${file.toLowerCase()} ${rank}`;
    }
  );
}

function extractSanDisambiguation(san: string, piece: PieceType): string {
  if (piece === 'p') return '';
  let body = san.replace(/[+#!?]+$/g, '');
  if (body.length > 0 && SAN_LETTER_TO_PIECE[body[0]]) {
    body = body.slice(1);
  }
  // Remove promotion suffix if any (not applicable to non-pawns, defensive)
  body = body.replace(/=[QRBN]/i, '');
  // Remove capture marker
  body = body.replace('x', '');
  // Remaining string ends with the 2-char destination square (e.g. "ae1", "1e2", "h4e1", "f6")
  if (body.length <= 2) return '';
  return body.slice(0, body.length - 2);
}

function formatDisambiguationSpoken(disambig: string): string {
  if (!disambig) return '';
  if (disambig.length === 2 && /^[a-h][1-8]$/i.test(disambig)) {
    return formatSquareSpoken(disambig);
  }
  return disambig.toLowerCase();
}

function normalizeMoveDetail(move: MoveDetail): NormalizedMoveInput {
  const castleSide: 'kingside' | 'queenside' | null =
    move.flags.includes('k') || (move.san.startsWith('O-O') && !move.san.startsWith('O-O-O'))
      ? 'kingside'
      : move.flags.includes('q') || move.san.startsWith('O-O-O')
        ? 'queenside'
        : null;

  const isEnPassant = move.flags.includes('e');
  const isCapture =
    Boolean(move.captured) ||
    move.flags.includes('c') ||
    isEnPassant ||
    move.san.includes('x');

  return {
    from: move.from,
    to: move.to,
    piece: move.piece,
    color: move.color,
    san: move.san,
    isCapture,
    isEnPassant,
    castleSide,
    promotion: move.promotion,
  };
}

/**
 * Reconstruct a NormalizedMoveInput from an AudioCue's `uci`, `san`, and `text`/`details`
 * when a full `MoveDetail` object was not explicitly attached.
 */
function inferMoveFromCue(cue: AudioCue): NormalizedMoveInput | null {
  const detailsMove = cue.details?.move as MoveDetail | undefined;
  if (detailsMove && typeof detailsMove.from === 'string' && typeof detailsMove.to === 'string') {
    return normalizeMoveDetail(detailsMove);
  }

  const uci = cue.uci?.trim().toLowerCase();
  const san = cue.san?.trim();
  if (!uci || uci.length < 4 || !san) return null;

  const from = uci.slice(0, 2);
  const to = uci.slice(2, 4);
  const promoChar = uci[4] as PromotionPiece | undefined;
  const promotion =
    promoChar && ['q', 'r', 'b', 'n'].includes(promoChar) ? promoChar : undefined;

  const castleSide: 'kingside' | 'queenside' | null = san.startsWith('O-O-O')
    ? 'queenside'
    : san.startsWith('O-O')
      ? 'kingside'
      : null;

  const piece: PieceType = castleSide
    ? 'k'
    : (SAN_LETTER_TO_PIECE[san[0]] ?? 'p');

  let color: PlayerColor = 'w';
  if (cue.details?.color === 'w' || cue.details?.color === 'b') {
    color = cue.details.color;
  } else if (castleSide) {
    color = from[1] === '8' ? 'b' : 'w';
  } else if (piece === 'p') {
    const fromRank = Number(from[1]);
    const toRank = Number(to[1]);
    color = toRank < fromRank ? 'b' : 'w';
  } else if (cue.text.toLowerCase().includes('black')) {
    color = 'b';
  }

  const isEnPassant =
    Boolean(cue.details?.enPassant) ||
    cue.text.toLowerCase().includes('en passant');
  const isCapture = san.includes('x') || isEnPassant;

  return {
    from,
    to,
    piece,
    color,
    san,
    isCapture,
    isEnPassant,
    castleSide,
    promotion,
  };
}

function formatNormalizedMove(
  move: NormalizedMoveInput,
  verbosity: AnnouncementVerbosity
): string {
  const isCheckmate = move.san.endsWith('#');
  const isCheck = !isCheckmate && move.san.endsWith('+');
  const suffix = isCheckmate ? ', checkmate' : isCheck ? ', check' : '';

  // Castling
  if (move.castleSide) {
    if (verbosity === 'guided') {
      const colorName = move.color === 'w' ? 'White' : 'Black';
      return `${colorName} castles ${move.castleSide}${suffix}`;
    }
    return `Castles ${move.castleSide}${suffix}`;
  }

  const fromSpoken = formatSquareSpoken(move.from);
  const toSpoken = formatSquareSpoken(move.to);
  const promoName = move.promotion ? PIECE_NAMES[move.promotion] : null;
  const promoSuffix = promoName ? `, promotes to ${promoName}` : '';

  // En passant
  if (move.isEnPassant) {
    if (verbosity === 'guided') {
      return `${fromSpoken} takes ${toSpoken}, en passant${suffix}`;
    }
    return `${move.from[0].toLowerCase()} takes ${toSpoken}, en passant${suffix}`;
  }

  // Pawn moves
  if (move.piece === 'p') {
    if (verbosity === 'guided') {
      const verb = move.isCapture ? 'takes' : 'to';
      return `Pawn ${fromSpoken} ${verb} ${toSpoken}${promoSuffix}${suffix}`;
    }
    // Concise SAN pawn phrasing
    if (move.isCapture) {
      return `${move.from[0].toLowerCase()} takes ${toSpoken}${promoSuffix}${suffix}`;
    }
    return `${toSpoken}${promoSuffix}${suffix}`;
  }

  // Piece moves (N, B, R, Q, K)
  const pieceName = PIECE_NAMES[move.piece];
  if (verbosity === 'guided') {
    const verb = move.isCapture ? 'takes' : 'to';
    return `${pieceName} ${fromSpoken} ${verb} ${toSpoken}${suffix}`;
  }

  // Concise SAN piece phrasing with disambiguation support (e.g. Rae1 -> "Rook a to e 1")
  const disambig = formatDisambiguationSpoken(extractSanDisambiguation(move.san, move.piece));
  if (disambig) {
    const verb = move.isCapture ? 'takes' : 'to';
    return `${pieceName} ${disambig} ${verb} ${toSpoken}${suffix}`;
  }
  if (move.isCapture) {
    return `${pieceName} takes ${toSpoken}${suffix}`;
  }
  return `${pieceName} ${toSpoken}${suffix}`;
}

/**
 * Format a MoveDetail into natural spoken English for the requested verbosity preset.
 */
export function formatMoveAnnouncement(
  move: MoveDetail,
  verbosity: AnnouncementVerbosity = 'concise'
): string {
  return formatNormalizedMove(normalizeMoveDetail(move), verbosity);
}

/**
 * Format a concise natural mismatch hint from MismatchDiagnostics or an AudioCue's hint/details.
 *
 * Examples:
 * - Single wrong square `['f6']` -> `"Check f 6"`
 * - Two wrong squares `['g8', 'f6']` -> `"Check g 8 and f 6"`
 * - Partial castling `"Castling incomplete: move Black Rook from h8 to f8."` ->
 *   `"Move rook h 8 to f 8 to finish castling"`
 */
export function formatMismatchDiagnostics(diagnostics: MismatchDiagnostics): string {
  if (diagnostics.isPartialCastle) {
    const formatted = formatPartialCastleHint(diagnostics.hint);
    if (formatted) return formatted;
  }

  if (diagnostics.wrongSquares.length > 0) {
    return formatCheckSquaresHint(diagnostics.wrongSquares);
  }

  return expandSquaresInText(diagnostics.hint.replace(/\.$/, ''));
}

function formatPartialCastleHint(hint: string): string | null {
  // Match tracker phrasing: "Castling incomplete: move Black Rook from h8 to f8."
  const trackerMatch = /move\s+(?:(?:white|black)\s+)?(rook|king)\s+(?:from\s+)?([a-h][1-8])\s+to\s+([a-h][1-8])/i.exec(
    hint
  );
  if (trackerMatch) {
    const piece = trackerMatch[1].toLowerCase();
    const from = formatSquareSpoken(trackerMatch[2]);
    const to = formatSquareSpoken(trackerMatch[3]);
    return `Move ${piece} ${from} to ${to} to finish castling`;
  }
  if (hint.trim().length > 0) {
    return expandSquaresInText(hint.replace(/\.$/, ''));
  }
  return null;
}

function formatCheckSquaresHint(squares: readonly SquareName[]): string {
  const unique = Array.from(new Set(squares.map((sq) => sq.trim().toLowerCase()))).slice(0, 3);
  const spoken = unique.map(formatSquareSpoken);
  if (spoken.length === 1) {
    return `Check ${spoken[0]}`;
  }
  if (spoken.length === 2) {
    return `Check ${spoken[0]} and ${spoken[1]}`;
  }
  return `Check ${spoken[0]}, ${spoken[1]}, and ${spoken[2]}`;
}

/**
 * Format any `AudioCue` emitted by `GameSyncStateMachine` into natural spoken English
 * honoring the configured verbosity preset (`concise` default vs `guided`).
 */
export function formatCueAnnouncement(
  cue: AudioCue,
  options: FormatCueOptions = {}
): string {
  const verbosity: AnnouncementVerbosity = options.verbosity ?? 'concise';
  const move = options.moveDetail
    ? normalizeMoveDetail(options.moveDetail)
    : inferMoveFromCue(cue);

  switch (cue.type) {
    case 'ANNOUNCE_OPPONENT_MOVE': {
      if (move) {
        return formatNormalizedMove(move, verbosity);
      }
      return expandSquaresInText(cue.text);
    }

    case 'REPEAT_OPPONENT_MOVE': {
      const base = move
        ? formatNormalizedMove(move, verbosity)
        : expandSquaresInText(cue.text.replace(/^repeat:\s*/i, ''));
      return `Repeat: ${base}`;
    }

    case 'PENDING_SEND_READOUT': {
      if (move) {
        return `Sending ${formatNormalizedMove(move, 'concise')}`;
      }
      return expandSquaresInText(cue.text);
    }

    case 'SEND_CANCELED': {
      return 'Canceled';
    }

    case 'MOVE_SENT': {
      if (move) {
        return `${formatNormalizedMove(move, 'concise')} sent`;
      }
      return expandSquaresInText(cue.text);
    }

    case 'CONFIRM_OPPONENT_PLACED': {
      if (move) {
        return `Confirmed ${formatNormalizedMove(move, 'concise')}`;
      }
      return expandSquaresInText(cue.text);
    }

    case 'MISMATCH_WARNING': {
      const diagnostics = cue.details?.diagnostics as MismatchDiagnostics | undefined;
      if (diagnostics) {
        return formatMismatchDiagnostics(diagnostics);
      }

      const isPartialCastle = Boolean(cue.details?.isPartialCastle);
      if (isPartialCastle || /castling\s+incomplete/i.test(cue.text)) {
        const formatted = formatPartialCastleHint(cue.text);
        if (formatted) return formatted;
      }

      const wrongSquares = cue.details?.wrongSquares;
      if (Array.isArray(wrongSquares) && wrongSquares.length > 0) {
        return formatCheckSquaresHint(wrongSquares.filter((s): s is string => typeof s === 'string'));
      }

      // If text is a move rejection or custom diagnostic, preserve it with clear squares
      return expandSquaresInText(cue.text.replace(/\.$/, ''));
    }

    case 'GAME_EVENT': {
      return expandSquaresInText(cue.text);
    }
  }
}

/**
 * Infer which `GameEventSoundKind` chime corresponds to a `GAME_EVENT` AudioCue.
 */
export function inferGameEventSoundKind(
  cue: AudioCue,
  playerColor?: PlayerColor
): GameEventSoundKind {
  const explicitKind = cue.details?.kind;
  if (
    explicitKind === 'start' ||
    explicitKind === 'check' ||
    explicitKind === 'victory' ||
    explicitKind === 'loss' ||
    explicitKind === 'draw'
  ) {
    return explicitKind;
  }

  const lower = cue.text.toLowerCase();
  if (lower.includes('game started') || cue.details?.gameId) {
    return 'start';
  }

  const status = cue.details?.status as string | undefined;
  const winner = cue.details?.winner as PlayerColor | undefined;

  if (status === 'draw' || status === 'stalemate' || status === 'aborted') {
    return 'draw';
  }

  if (winner) {
    if (playerColor) {
      return winner === playerColor ? 'victory' : 'loss';
    }
    return 'victory';
  }

  if (lower.includes('draw') || lower.includes('stalemate') || lower.includes('aborted')) {
    return 'draw';
  }
  if (lower.includes('checkmate') || lower.includes('wins') || lower.includes('victory')) {
    return 'victory';
  }
  if (lower.includes('you lose') || lower.includes('defeat') || lower.includes('lost')) {
    return 'loss';
  }
  if (lower.includes('check')) {
    return 'check';
  }

  return 'start';
}
