import { describe, expect, it } from 'vitest';
import { computeGlideOffsets } from '../ChessBoard2D.tsx';
import {
  computeMaterialDifference,
  computeMaterialState,
  findCheckedKingSquare,
  formatGameStatus,
  formatMoveNumberPrefix,
} from '../materialUtils.ts';

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

describe('computeMaterialState', () => {
  it('returns no captures and 0 advantage for the starting position', () => {
    const result = computeMaterialState(START_FEN);
    expect(result.capturedByWhite).toEqual([]);
    expect(result.capturedByBlack).toEqual([]);
    expect(result.whiteAdvantage).toBe(0);
  });

  it('orders captured pieces Q, R, B, N, P and computes positive White advantage', () => {
    // Black is missing queen, one rook, one bishop, one knight, and two pawns (9+5+3+3+2 = 22)
    // White is missing one pawn (1) -> whiteAdvantage = +21
    const fen = '1r2k1n1/p1ppp1pp/8/8/8/8/PPPPPPP1/RNBQKBNR w KQ - 0 10';
    const result = computeMaterialState(fen);
    expect(result.capturedByWhite).toEqual(['q', 'r', 'b', 'b', 'n', 'p', 'p']);
    expect(result.capturedByBlack).toEqual(['p']);
    // Black missing Q(9) + R(5) + 2B(6) + N(3) + 2P(2) = 25; White missing P(1) -> +24
    expect(result.whiteAdvantage).toBe(24);
  });

  it('computes negative whiteAdvantage when Black is ahead', () => {
    // White missing Queen (9) and Rook (5), Black missing Knight (3) -> -11
    const fen = 'rnbqkb1r/pppppppp/8/8/8/8/PPPPPPPP/1NB1KBNR w Kkq - 0 8';
    const result = computeMaterialState(fen);
    expect(result.capturedByWhite).toEqual(['n']);
    expect(result.capturedByBlack).toEqual(['q', 'r']);
    expect(result.whiteAdvantage).toBe(-11);
  });

  it('handles promotions safely by clamping captured counts to >= 0 while preserving material balance', () => {
    // White promoted a pawn into a second queen (2 Q, 7 P) while Black has full starting set
    const fen = 'rnbqkbnr/pppppppp/8/8/8/3Q4/PPPPPPP1/RNBQKBNR b KQkq - 0 20';
    const result = computeMaterialState(fen);
    expect(result.capturedByWhite).toEqual([]);
    // White has 2 queens (clamped to 0 missing queens) and 7 pawns (1 missing pawn)
    expect(result.capturedByBlack).toEqual(['p']);
    // Material advantage: +9 (extra Q) - 1 (promoted P) = +8
    expect(result.whiteAdvantage).toBe(8);
  });

  it('handles multiple promotions for both sides without negative counts', () => {
    // White: K + 3Q, Black: K + 2R + 2N
    const fen = '4k3/8/8/8/2n1n3/r6r/QQQ5/4K3 w - - 0 50';
    const result = computeMaterialState(fen);
    expect(result.capturedByWhite).toEqual(['q', 'b', 'b', 'p', 'p', 'p', 'p', 'p', 'p', 'p', 'p']);
    expect(result.capturedByBlack).toEqual([
      'r',
      'r',
      'b',
      'b',
      'n',
      'n',
      'p',
      'p',
      'p',
      'p',
      'p',
      'p',
      'p',
      'p',
    ]);
    // White: 27, Black: 10 + 6 = 16 -> +11
    expect(result.whiteAdvantage).toBe(11);
  });

  it('returns empty neutral state for malformed or empty FEN strings', () => {
    expect(computeMaterialState('')).toEqual({
      capturedByWhite: [],
      capturedByBlack: [],
      whiteAdvantage: 0,
    });
    expect(computeMaterialState('not-a-valid-fen')).toEqual({
      capturedByWhite: [],
      capturedByBlack: [],
      whiteAdvantage: 0,
    });
    expect(computeMaterialState('8/8/8/8/8/8/8/9 w - - 0 1')).toEqual({
      capturedByWhite: [],
      capturedByBlack: [],
      whiteAdvantage: 0,
    });
  });
});

describe('findCheckedKingSquare', () => {
  it('returns null when neither side is in check', () => {
    expect(findCheckedKingSquare(START_FEN)).toBeNull();
  });

  it('returns the White king square when White is in check', () => {
    // Fool's mate checkmate position: Black Qh4+ checks White king on e1
    const foolsMateFen = 'rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3';
    expect(findCheckedKingSquare(foolsMateFen)).toBe('e1');
  });

  it('returns the Black king square when Black is in check on a castled square', () => {
    // Black king castled on g8, checked by White queen on g7
    const fen = 'r4rk1/ppppp1Qp/8/8/8/8/PPPPPPPP/RNB1KBNR b KQ - 0 12';
    expect(findCheckedKingSquare(fen)).toBe('g8');
  });

  it('returns null for invalid or empty FEN strings', () => {
    expect(findCheckedKingSquare('')).toBeNull();
    expect(findCheckedKingSquare('garbage')).toBeNull();
  });
});

describe('computeGlideOffsets', () => {
  it('computes visual square delta for a single move in white and black orientation', () => {
    const afterE4 = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
    expect(
      computeGlideOffsets(START_FEN, afterE4, { from: 'e2', to: 'e4' }, 'white')
    ).toEqual({
      e4: { dx: 0, dy: 2 },
    });
    expect(
      computeGlideOffsets(START_FEN, afterE4, { from: 'e2', to: 'e4' }, 'black')
    ).toEqual({
      e4: { dx: 0, dy: -2 },
    });
  });

  it('glides both king and rook for white kingside and queenside castling', () => {
    const beforeWhiteCastle = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1';
    const afterOO = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R4RK1 b kq - 1 1';
    expect(
      computeGlideOffsets(beforeWhiteCastle, afterOO, { from: 'e1', to: 'g1' }, 'white')
    ).toEqual({
      g1: { dx: -2, dy: 0 },
      f1: { dx: 2, dy: 0 },
    });

    const afterOOO = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/2KR3R b kq - 1 1';
    expect(
      computeGlideOffsets(beforeWhiteCastle, afterOOO, { from: 'e1', to: 'c1' }, 'white')
    ).toEqual({
      c1: { dx: 2, dy: 0 },
      d1: { dx: -3, dy: 0 },
    });
  });

  it('glides both king and rook for black castling in black orientation', () => {
    const beforeBlackCastle = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1';
    const afterBlackOO = 'r4rk1/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQ - 1 2';
    expect(
      computeGlideOffsets(beforeBlackCastle, afterBlackOO, { from: 'e8', to: 'g8' }, 'black')
    ).toEqual({
      g8: { dx: 2, dy: 0 },
      f8: { dx: -2, dy: 0 },
    });

    const afterBlackOOO = '2kr3r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQ - 1 2';
    expect(
      computeGlideOffsets(beforeBlackCastle, afterBlackOOO, { from: 'e8', to: 'c8' }, 'black')
    ).toEqual({
      c8: { dx: -2, dy: 0 },
      d8: { dx: 3, dy: 0 },
    });
  });

  it('returns null gracefully on game resets or arbitrary multi-square FEN jumps', () => {
    const midgameFen = 'r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4';
    expect(
      computeGlideOffsets(midgameFen, START_FEN, { from: 'e2', to: 'e4' }, 'white')
    ).toBeNull();
    expect(computeGlideOffsets(START_FEN, midgameFen, null, 'white')).toBeNull();
    expect(
      computeGlideOffsets(START_FEN, START_FEN, { from: 'e2', to: 'e4' }, 'white')
    ).toBeNull();
  });

  it('rejects glides when piece color at destination does not match origin piece color', () => {
    // Artificial 2-square edit replacing white pawn on e2 with black pawn on e4
    const mismatchedColorFen = 'rnbqkbnr/pppppppp/8/8/4p3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
    expect(
      computeGlideOffsets(START_FEN, mismatchedColorFen, { from: 'e2', to: 'e4' }, 'white')
    ).toBeNull();
  });
});

describe('formatGameStatus', () => {
  it('formats internal game status tokens into clean human-readable labels', () => {
    expect(formatGameStatus('mate')).toBe('Checkmate');
    expect(formatGameStatus('resign')).toBe('Resignation');
    expect(formatGameStatus('stalemate')).toBe('Stalemate');
    expect(formatGameStatus('outoftime')).toBe('Time Out');
    expect(formatGameStatus('timeout')).toBe('Time Out');
    expect(formatGameStatus('draw')).toBe('Draw');
    expect(formatGameStatus('aborted')).toBe('Aborted');
    expect(formatGameStatus('noStart')).toBe('Not Started');
    expect(formatGameStatus(undefined)).toBe('Finished');
    expect(formatGameStatus(null)).toBe('Finished');
    expect(formatGameStatus('unknownFinish')).toBe('Finished');
  });
});

describe('computeMaterialDifference', () => {
  it('cancels equal piece counts and returns empty lists at start position', () => {
    expect(computeMaterialDifference(START_FEN)).toEqual({
      whitePieces: [],
      blackPieces: [],
      whiteAdvantage: 0,
    });
  });

  it('shows net piece difference for both colors like Chess.com (e.g. White N+P vs Black B)', () => {
    // White has Q, 2R, 1B, 2N, 8P; Black has Q, 2R, 2B, 1N, 7P
    // Same-type cancellation: White has +1 N, +1 P; Black has +1 B -> net whiteAdvantage = +1
    const balancedFen = 'rnbqkb1r/ppppppp1/8/8/8/8/PPPPPPPP/RN1QKBNR w KQkq - 0 1';
    expect(computeMaterialDifference(balancedFen)).toEqual({
      whitePieces: ['n', 'p'],
      blackPieces: ['b'],
      whiteAdvantage: 1,
    });
    // Also verify when White has extra queen as well (Black missing d8 queen and g8 knight)
    const queenPlusFen = 'rnb1kb1r/ppppppp1/8/8/8/8/PPPPPPPP/RN1QKBNR w KQkq - 0 1';
    expect(computeMaterialDifference(queenPlusFen).whitePieces).toEqual(['q', 'n', 'p']);
    expect(computeMaterialDifference(queenPlusFen).blackPieces).toEqual(['b']);
    expect(computeMaterialDifference(queenPlusFen).whiteAdvantage).toBe(10);
  });

  it('handles promotions and invalid FENs cleanly', () => {
    // White promoted pawn -> 2Q, 7P; Black has 1Q, 8P -> White +Q, Black +P, +8
    const promoFen = 'rnbqkbnr/pppppppp/8/8/8/3Q4/PPPPPPP1/RNBQKBNR b KQkq - 0 20';
    expect(computeMaterialDifference(promoFen)).toEqual({
      whitePieces: ['q'],
      blackPieces: ['p'],
      whiteAdvantage: 8,
    });
    expect(computeMaterialDifference('invalid')).toEqual({
      whitePieces: [],
      blackPieces: [],
      whiteAdvantage: 0,
    });
  });
});

describe('formatMoveNumberPrefix', () => {
  it('formats White and Black move numbers from fenBefore fullmove field', () => {
    expect(
      formatMoveNumberPrefix({
        color: 'w',
        fenBefore: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
      })
    ).toBe('1.');
    expect(
      formatMoveNumberPrefix({
        color: 'b',
        fenBefore: 'r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
      })
    ).toBe('2...');
    expect(
      formatMoveNumberPrefix({
        color: 'w',
        fenBefore: 'r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3',
      })
    ).toBe('3.');
  });

  it('falls back to ply index when fenBefore is absent or malformed', () => {
    expect(formatMoveNumberPrefix({ color: 'w' }, 0)).toBe('1.');
    expect(formatMoveNumberPrefix({ color: 'b' }, 1)).toBe('1...');
    expect(formatMoveNumberPrefix({ color: 'b', fenBefore: 'bad' }, 3)).toBe('2...');
  });
});
