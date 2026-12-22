import { describe, expect, it } from 'vitest';
import {
  LegalMoveTracker,
  STARTING_FEN,
  fenToBoardClasses,
  indexToSquare,
  resolveUciMove,
  squareToIndex,
} from '../legalMoveTracker.ts';
import {
  PieceClassIndex,
  type BoardObservation,
  type PieceClassId,
  type SquareChangeMap,
  type SquareName,
  type SquareProbabilities,
} from '../../types/index.ts';

/**
 * Helper: build a clean 64x13 probability distribution from a FEN,
 * with optional per-square overrides.
 */
function probsFromFen(
  fen: string,
  confidence = 0.96,
  overrides?: Partial<Record<SquareName, Partial<Record<PieceClassId, number>>>>
): SquareProbabilities {
  const classes = fenToBoardClasses(fen);
  const bg = (1 - confidence) / 12;

  const matrix: SquareProbabilities = classes.map((cls) => {
    const row = new Array<number>(13).fill(bg);
    row[cls] = confidence;
    return row;
  });

  if (overrides) {
    for (const [sq, custom] of Object.entries(overrides)) {
      if (!custom) continue;
      const idx = squareToIndex(sq);
      const row = new Array<number>(13).fill(0.001);
      for (const [clsStr, p] of Object.entries(custom)) {
        row[Number(clsStr)] = p ?? 0;
      }
      const sum = row.reduce((a, b) => a + b, 0);
      matrix[idx] = row.map((v) => v / sum);
    }
  }

  return matrix;
}

/**
 * Helper: build a 64-square diff map with low noise everywhere except specified changed squares.
 */
function diffMapForSquares(
  changed: Partial<Record<SquareName, number>>,
  noise = 0.03
): SquareChangeMap {
  const map = new Array<number>(64).fill(noise);
  for (const [sq, val] of Object.entries(changed)) {
    map[squareToIndex(sq)] = val ?? 0;
  }
  return map;
}

function makeProbObs(
  timestamp: number,
  probs: SquareProbabilities,
  opts: Partial<BoardObservation> = {}
): BoardObservation {
  return {
    timestamp,
    isHandPresent: false,
    motionScore: 0.02,
    probs,
    confidence: 0.95,
    latencyMs: 12,
    engineId: 'test-prob',
    ...opts,
  };
}

function makeDiffObs(
  timestamp: number,
  diffScores: SquareChangeMap,
  opts: Partial<BoardObservation> = {}
): BoardObservation {
  return {
    timestamp,
    isHandPresent: false,
    motionScore: 0.02,
    diffScores,
    confidence: 0.9,
    latencyMs: 5,
    engineId: 'test-diff',
    ...opts,
  };
}

describe('LegalMoveTracker — Board helpers', () => {
  it('maps square names <-> canonical 0..63 indices consistently', () => {
    expect(squareToIndex('a8')).toBe(0);
    expect(squareToIndex('h8')).toBe(7);
    expect(squareToIndex('a1')).toBe(56);
    expect(squareToIndex('h1')).toBe(63);
    expect(squareToIndex('e4')).toBe(36);
    expect(indexToSquare(0)).toBe('a8');
    expect(indexToSquare(63)).toBe('h1');
    expect(indexToSquare(36)).toBe('e4');
  });

  it('formats natural spoken phrasing for normal moves, captures, castling, en passant, and promotions', () => {
    const nf3 = resolveUciMove(STARTING_FEN, 'g1f3')!;
    expect(nf3.spokenShort).toBe('Knight f3');
    expect(nf3.spokenFull).toBe('Knight from g1 to f3');

    const epFen = 'rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3';
    const ep = resolveUciMove(epFen, 'e5d6')!;
    expect(ep.changedSquares).toHaveLength(3);
    expect(ep.spokenFull).toContain('en passant');

    const castleFen = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1';
    const oo = resolveUciMove(castleFen, 'e1g1')!;
    expect(oo.changedSquares).toHaveLength(4);
    expect(oo.spokenFull).toBe('Castles kingside: King from e1 to g1, Rook from h1 to f1');
  });
});

describe('LegalMoveTracker — Probabilistic (64x13) mode', () => {
  it('detects a normal opening move with multi-frame stability debounce and hand-occlusion reset', () => {
    const tracker = new LegalMoveTracker(STARTING_FEN, { stabilityMs: 900 });
    const nf3 = resolveUciMove(STARTING_FEN, 'g1f3')!;

    // Still at starting position -> STAY
    const stayEval = tracker.evaluateFrame(makeProbObs(0, probsFromFen(STARTING_FEN)));
    expect(stayEval.kind).toBe('STAY');
    expect(stayEval.isStable).toBe(false);

    // Move made at t=1000, not yet stable
    const e1 = tracker.evaluateFrame(makeProbObs(1000, probsFromFen(nf3.fenAfter)));
    expect(e1.kind).toBe('MOVE_CANDIDATE');
    expect(e1.bestCandidate?.move.uci).toBe('g1f3');
    expect(e1.isStable).toBe(false);

    // Hand enters frame at t=1500 -> resets stability timer!
    const handEval = tracker.evaluateFrame(
      makeProbObs(1500, probsFromFen(nf3.fenAfter), { isHandPresent: true })
    );
    expect(handEval.kind).toBe('HAND_OCCLUDED');
    expect(handEval.stableDurationMs).toBe(0);

    // Steady again from t=2000 -> at t=2600 (600ms) not yet stable
    tracker.evaluateFrame(makeProbObs(2000, probsFromFen(nf3.fenAfter)));
    const eMid = tracker.evaluateFrame(makeProbObs(2600, probsFromFen(nf3.fenAfter)));
    expect(eMid.isStable).toBe(false);
    expect(eMid.stableDurationMs).toBe(600);

    // At t=2950 (950ms >= 900ms) -> stable!
    const eDone = tracker.evaluateFrame(makeProbObs(2950, probsFromFen(nf3.fenAfter)));
    expect(eDone.kind).toBe('MOVE_CANDIDATE');
    expect(eDone.bestCandidate?.move.uci).toBe('g1f3');
    expect(eDone.isStable).toBe(true);
  });

  it('detects captures cleanly', () => {
    const fen = 'rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2';
    const tracker = new LegalMoveTracker(fen, { stabilityMs: 500 });
    const exd5 = resolveUciMove(fen, 'e4d5')!;

    tracker.evaluateFrame(makeProbObs(100, probsFromFen(exd5.fenAfter)));
    const res = tracker.evaluateFrame(makeProbObs(700, probsFromFen(exd5.fenAfter)));
    expect(res.kind).toBe('MOVE_CANDIDATE');
    expect(res.bestCandidate?.move.uci).toBe('e4d5');
    expect(res.isStable).toBe(true);
  });

  it('detects en passant (3 changed squares)', () => {
    const fen = 'rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3';
    const tracker = new LegalMoveTracker(fen, { stabilityMs: 500 });
    const ep = resolveUciMove(fen, 'e5d6')!;

    tracker.evaluateFrame(makeProbObs(100, probsFromFen(ep.fenAfter)));
    const res = tracker.evaluateFrame(makeProbObs(700, probsFromFen(ep.fenAfter)));
    expect(res.kind).toBe('MOVE_CANDIDATE');
    expect(res.bestCandidate?.move.uci).toBe('e5d6');
    expect(res.isStable).toBe(true);
  });

  it('tolerates king-first partial castling and detects completed castling (kingside & queenside)', () => {
    const fen = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1';
    const tracker = new LegalMoveTracker(fen, { stabilityMs: 500 });
    const oo = resolveUciMove(fen, 'e1g1')!;

    // Mid-castle: King moved e1->g1, Rook still on h1
    const kingOnlyProbs = probsFromFen(fen, 0.96, {
      e1: { [PieceClassIndex.Empty]: 0.96 },
      g1: { [PieceClassIndex.wK]: 0.96 },
    });
    const midRes = tracker.evaluateFrame(makeProbObs(100, kingOnlyProbs));
    expect(midRes.kind).toBe('PARTIAL_CASTLE');
    expect(midRes.partialCastle?.movedPart).toBe('king');
    expect(midRes.partialCastle?.hint).toContain('h1');

    // Rook completed h1->f1 -> full kingside castle detected
    tracker.evaluateFrame(makeProbObs(300, probsFromFen(oo.fenAfter)));
    const doneRes = tracker.evaluateFrame(makeProbObs(900, probsFromFen(oo.fenAfter)));
    expect(doneRes.kind).toBe('MOVE_CANDIDATE');
    expect(doneRes.bestCandidate?.move.uci).toBe('e1g1');
    expect(doneRes.isStable).toBe(true);

    // Also verify queenside castle
    const ooo = resolveUciMove(fen, 'e1c1')!;
    tracker.resetStability();
    tracker.evaluateFrame(makeProbObs(1000, probsFromFen(ooo.fenAfter)));
    const qRes = tracker.evaluateFrame(makeProbObs(1600, probsFromFen(ooo.fenAfter)));
    expect(qRes.kind).toBe('MOVE_CANDIDATE');
    expect(qRes.bestCandidate?.move.uci).toBe('e1c1');
    expect(qRes.isStable).toBe(true);
  });

  it('defaults promotion to Queen unless a non-Queen piece class clearly wins', () => {
    const fen = '8/4P2k/8/8/8/8/8/4K3 w - - 0 1';
    const tracker = new LegalMoveTracker(fen, { stabilityMs: 300 });
    const promoQ = resolveUciMove(fen, 'e7e8q')!;
    const promoN = resolveUciMove(fen, 'e7e8n')!;

    // Slight Rook confusion (e.g. wR=0.45, wQ=0.42 -> margin < 0.8) -> still auto-Queen!
    const ambiguousPromoProbs = probsFromFen(promoQ.fenAfter, 0.96, {
      e8: { [PieceClassIndex.wQ]: 0.42, [PieceClassIndex.wR]: 0.48 },
    });
    tracker.evaluateFrame(makeProbObs(100, ambiguousPromoProbs));
    const qRes = tracker.evaluateFrame(makeProbObs(500, ambiguousPromoProbs));
    expect(qRes.kind).toBe('MOVE_CANDIDATE');
    expect(qRes.bestCandidate?.move.uci).toBe('e7e8q');

    // Clear Knight underpromotion (wN=0.95, wQ=0.01) -> chooses Knight!
    tracker.resetStability();
    tracker.evaluateFrame(makeProbObs(1000, probsFromFen(promoN.fenAfter)));
    const nRes = tracker.evaluateFrame(makeProbObs(1400, probsFromFen(promoN.fenAfter)));
    expect(nRes.kind).toBe('MOVE_CANDIDATE');
    expect(nRes.bestCandidate?.move.uci).toBe('e7e8n');
    expect(nRes.isStable).toBe(true);
  });

  it('accepts an underpromotion in hybrid mode: the diff only knows that a pawn promoted', () => {
    const fen = '8/4P2k/8/8/8/8/8/4K3 w - - 0 1';
    const tracker = new LegalMoveTracker(fen, { stabilityMs: 300 });
    const promoN = resolveUciMove(fen, 'e7e8n')!;
    const diffScores = new Array<number>(64).fill(0.02);
    diffScores[squareToIndex('e7')] = 0.9;
    diffScores[squareToIndex('e8')] = 0.9;
    const res = tracker.evaluateFrame({ ...makeProbObs(100, probsFromFen(promoN.fenAfter)), diffScores });
    expect(res.kind).toBe('MOVE_CANDIDATE');
    expect(res.bestCandidate?.move.uci).toBe('e7e8n');
  });

  it('verifies opponent castling in both king-first and rook-first orders and flags mismatches', () => {
    const prevFen = 'r3k2r/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
    const expected = resolveUciMove(prevFen, 'e8g8')!;
    const tracker = new LegalMoveTracker(prevFen);

    // Still at S_prev
    expect(
      tracker.verifyOpponentMove(makeProbObs(100, probsFromFen(prevFen)), prevFen, expected, expected.fenAfter).kind
    ).toBe('MATCH_PREV');

    // King-first partial castle
    const kingFirst = probsFromFen(prevFen, 0.96, {
      e8: { [PieceClassIndex.Empty]: 0.96 },
      g8: { [PieceClassIndex.bK]: 0.96 },
    });
    const resKing = tracker.verifyOpponentMove(
      makeProbObs(200, kingFirst),
      prevFen,
      expected,
      expected.fenAfter
    );
    expect(resKing.kind).toBe('PARTIAL_CASTLE');
    expect(resKing.partialCastle?.movedPart).toBe('king');
    expect(resKing.partialCastle?.hint).toContain('Rook from h8 to f8');

    // Rook-first partial castle
    const rookFirst = probsFromFen(prevFen, 0.96, {
      h8: { [PieceClassIndex.Empty]: 0.96 },
      f8: { [PieceClassIndex.bR]: 0.96 },
    });
    const resRook = tracker.verifyOpponentMove(
      makeProbObs(300, rookFirst),
      prevFen,
      expected,
      expected.fenAfter
    );
    expect(resRook.kind).toBe('PARTIAL_CASTLE');
    expect(resRook.partialCastle?.movedPart).toBe('rook');
    expect(resRook.partialCastle?.hint).toContain('King from e8 to g8');

    // Wrong square placed (King placed on f8 instead of g8)
    const wrongBoard = probsFromFen(prevFen, 0.96, {
      e8: { [PieceClassIndex.Empty]: 0.96 },
      f8: { [PieceClassIndex.bK]: 0.96 },
    });
    const resWrong = tracker.verifyOpponentMove(
      makeProbObs(400, wrongBoard),
      prevFen,
      expected,
      expected.fenAfter
    );
    expect(resWrong.kind).toBe('MISMATCH');
    expect(resWrong.mismatch?.wrongSquares).toContain('g8');

    // Fully executed castling -> MATCH_EXPECTED
    const resDone = tracker.verifyOpponentMove(
      makeProbObs(500, probsFromFen(expected.fenAfter)),
      prevFen,
      expected,
      expected.fenAfter
    );
    expect(resDone.kind).toBe('MATCH_EXPECTED');
  });
});

describe('LegalMoveTracker — Classical Diff-Map (64-square) mode', () => {
  it('matches normal moves, captures, and rejects single-square lift or noisy extraneous squares', () => {
    const tracker = new LegalMoveTracker(STARTING_FEN, { stabilityMs: 500 });

    // Only e2 lifted (e4 not placed yet) -> must NOT match e2e4!
    const lifted = tracker.evaluateFrame(makeDiffObs(100, diffMapForSquares({ e2: 0.85 })));
    expect(lifted.kind).toBe('MISMATCH');

    // Normal move e2 -> e4
    tracker.evaluateFrame(makeDiffObs(200, diffMapForSquares({ e2: 0.85, e4: 0.82 })));
    const e4Res = tracker.evaluateFrame(makeDiffObs(800, diffMapForSquares({ e2: 0.86, e4: 0.81 })));
    expect(e4Res.kind).toBe('MOVE_CANDIDATE');
    expect(e4Res.bestCandidate?.move.uci).toBe('e2e4');
    expect(e4Res.isStable).toBe(true);

    // Extraneous changed square a1 penalized -> rejected as MISMATCH
    const noisy = tracker.evaluateFrame(
      makeDiffObs(1200, diffMapForSquares({ e2: 0.8, e4: 0.8, a1: 0.9 }))
    );
    expect(noisy.kind).toBe('MISMATCH');
  });

  it('matches 4-square castling (tolerating king-first mid-action) and 3-square en passant', () => {
    const castleFen = 'r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1';
    const tracker = new LegalMoveTracker(castleFen, { stabilityMs: 400 });

    // King moved first: e1 & g1 changed only -> PARTIAL_CASTLE
    const partial = tracker.evaluateFrame(makeDiffObs(100, diffMapForSquares({ e1: 0.85, g1: 0.85 })));
    expect(partial.kind).toBe('PARTIAL_CASTLE');
    expect(partial.partialCastle?.movedPart).toBe('king');

    // All 4 castling squares changed -> wins cleanly over 2-square rook move h1f1
    tracker.evaluateFrame(
      makeDiffObs(200, diffMapForSquares({ e1: 0.85, g1: 0.84, h1: 0.86, f1: 0.82 }))
    );
    const castled = tracker.evaluateFrame(
      makeDiffObs(700, diffMapForSquares({ e1: 0.85, g1: 0.84, h1: 0.86, f1: 0.82 }))
    );
    expect(castled.kind).toBe('MOVE_CANDIDATE');
    expect(castled.bestCandidate?.move.uci).toBe('e1g1');
    expect(castled.isStable).toBe(true);

    // En passant: 3 squares (e5, d6, d5)
    const epFen = 'rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3';
    tracker.setFen(epFen);
    tracker.evaluateFrame(makeDiffObs(1000, diffMapForSquares({ e5: 0.85, d6: 0.84, d5: 0.83 })));
    const epRes = tracker.evaluateFrame(
      makeDiffObs(1500, diffMapForSquares({ e5: 0.85, d6: 0.84, d5: 0.83 }))
    );
    expect(epRes.kind).toBe('MOVE_CANDIDATE');
    expect(epRes.bestCandidate?.move.uci).toBe('e5d6');
    expect(epRes.isStable).toBe(true);
  });

  it('auto-defaults promotions to Queen in diff mode', () => {
    const fen = '8/4P2k/8/8/8/8/8/4K3 w - - 0 1';
    const tracker = new LegalMoveTracker(fen, { stabilityMs: 300 });

    tracker.evaluateFrame(makeDiffObs(100, diffMapForSquares({ e7: 0.85, e8: 0.85 })));
    const res = tracker.evaluateFrame(makeDiffObs(500, diffMapForSquares({ e7: 0.85, e8: 0.85 })));
    expect(res.kind).toBe('MOVE_CANDIDATE');
    expect(res.bestCandidate?.move.uci).toBe('e7e8q');
    expect(res.isStable).toBe(true);
  });

  it('verifies opponent castling (both orders) and wrong-square mismatch in diff mode', () => {
    const prevFen = 'r3k2r/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
    const expected = resolveUciMove(prevFen, 'e8c8')!;
    const tracker = new LegalMoveTracker(prevFen);

    // Rook moved first (a8 -> d8)
    const rookFirst = tracker.verifyOpponentMove(
      makeDiffObs(100, diffMapForSquares({ a8: 0.85, d8: 0.85 })),
      prevFen,
      expected,
      expected.fenAfter
    );
    expect(rookFirst.kind).toBe('PARTIAL_CASTLE');
    expect(rookFirst.partialCastle?.movedPart).toBe('rook');
    expect(rookFirst.partialCastle?.hint).toContain('King from e8 to c8');

    // King moved first (e8 -> c8)
    const kingFirst = tracker.verifyOpponentMove(
      makeDiffObs(200, diffMapForSquares({ e8: 0.85, c8: 0.85 })),
      prevFen,
      expected,
      expected.fenAfter
    );
    expect(kingFirst.kind).toBe('PARTIAL_CASTLE');
    expect(kingFirst.partialCastle?.movedPart).toBe('king');
    expect(kingFirst.partialCastle?.hint).toContain('Rook from a8 to d8');

    // Wrong square changed (e8 -> f8)
    const mismatch = tracker.verifyOpponentMove(
      makeDiffObs(300, diffMapForSquares({ e8: 0.85, f8: 0.85 })),
      prevFen,
      expected,
      expected.fenAfter
    );
    expect(mismatch.kind).toBe('MISMATCH');
    expect(mismatch.mismatch?.wrongSquares).toContain('f8');
    expect(mismatch.mismatch?.wrongSquares).toContain('c8');

    // All 4 queenside castling squares changed -> MATCH_EXPECTED
    const ok = tracker.verifyOpponentMove(
      makeDiffObs(400, diffMapForSquares({ e8: 0.85, c8: 0.85, a8: 0.85, d8: 0.85 })),
      prevFen,
      expected,
      expected.fenAfter
    );
    expect(ok.kind).toBe('MATCH_EXPECTED');
  });

  it('tolerates 3D piece-projection bleed along the oblique camera sightline while still catching wrong squares', () => {
    // Side-angle camera (h-file near, a-file far => perspectiveBleedDir = [-1, 0])
    const tracker = new LegalMoveTracker(STARTING_FEN, { stabilityMs: 400 });
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;

    // Pawn placed on e4 projects its 3D body across d4 and c4 along [-1, 0]
    const oppBleedObs = makeDiffObs(
      100,
      diffMapForSquares({ e2: 0.96, e4: 0.98, d4: 0.53, c4: 0.96 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    const verified = tracker.verifyOpponentMove(oppBleedObs, STARTING_FEN, e4, e4.fenAfter);
    expect(verified.kind).toBe('MATCH_EXPECTED');

    // Wrong placement (pawn placed on e3 instead of e4) still triggers MISMATCH even with bleedDir!
    const wrongOppObs = makeDiffObs(
      200,
      diffMapForSquares({ e2: 0.95, e3: 0.95, d3: 0.6 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    expect(tracker.verifyOpponentMove(wrongOppObs, STARTING_FEN, e4, e4.fenAfter).kind).toBe(
      'MISMATCH'
    );

    // Outgoing Black move 1... c6 with 3D bleed on b6/a6 and minor far-edge a8 noise
    tracker.setFen(e4.fenAfter);
    const c6Obs1 = makeDiffObs(
      1000,
      diffMapForSquares({ c6: 0.99, c7: 0.57, a8: 0.62, a6: 0.24, b6: 0.19 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    const c6Obs2 = makeDiffObs(
      1500,
      diffMapForSquares({ c6: 0.99, c7: 0.57, a8: 0.62, a6: 0.24, b6: 0.19 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    tracker.evaluateFrame(c6Obs1);
    const c6Res = tracker.evaluateFrame(c6Obs2);
    expect(c6Res.kind).toBe('MOVE_CANDIDATE');
    expect(c6Res.bestCandidate?.move.uci).toBe('c7c6');
    expect(c6Res.isStable).toBe(true);
  });

  it('handles radial 3D perspective bleed for tall knights, lower-half moves, and oblique rim vibration without false positives', () => {
    // 1) Upper-half opponent pawn move 1... d5 with diagonal radial bleed onto b8
    const afterD4 = resolveUciMove(STARTING_FEN, 'd2d4')!;
    const d5 = resolveUciMove(afterD4.fenAfter, 'd7d5')!;
    const tracker = new LegalMoveTracker(afterD4.fenAfter, { stabilityMs: 300 });
    const d5Obs = makeDiffObs(
      100,
      diffMapForSquares({ d5: 0.99, d7: 0.96, b5: 0.96, b8: 0.51, c5: 0.25 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    expect(tracker.verifyOpponentMove(d5Obs, afterD4.fenAfter, d5, d5.fenAfter).kind).toBe(
      'MATCH_EXPECTED'
    );

    // 2) Tall knight jump 3... Nf6 projecting radially across e6, d7, c7, e7, and intermediate f7
    const fenBeforeNf6 = 'rnbqkbnr/ppp1pppp/8/8/2pPP3/8/PP3PPP/RNBQKBNR b KQkq - 0 3';
    const nf6 = resolveUciMove(fenBeforeNf6, 'g8f6')!;
    const nh6 = resolveUciMove(fenBeforeNf6, 'g8h6')!;
    tracker.setFen(fenBeforeNf6);
    const nf6Obs = makeDiffObs(
      200,
      diffMapForSquares({ d7: 0.99, g8: 0.94, e6: 0.92, f6: 0.73, c7: 0.69, f7: 0.53, e7: 0.5 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    expect(tracker.verifyOpponentMove(nf6Obs, fenBeforeNf6, nf6, nf6.fenAfter).kind).toBe(
      'MATCH_EXPECTED'
    );
    tracker.resetStability();
    expect(tracker.verifyOpponentMove(nf6Obs, fenBeforeNf6, nh6, nh6.fenAfter).kind).toBe(
      'MISMATCH'
    );

    // 3) Lower-half player move 3. e4 with radial downward-left bleed onto c1
    const fenBeforeE4 = 'rnbqkbnr/ppp1pppp/8/8/2pP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3';
    tracker.setFen(fenBeforeE4);
    const e4Obs1 = makeDiffObs(
      1000,
      diffMapForSquares({ e4: 0.97, e2: 0.96, c1: 0.78 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    const e4Obs2 = makeDiffObs(
      1400,
      diffMapForSquares({ e4: 0.97, e2: 0.96, c1: 0.78 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    tracker.evaluateFrame(e4Obs1);
    const e4Res = tracker.evaluateFrame(e4Obs2);
    expect(e4Res.kind).toBe('MOVE_CANDIDATE');
    expect(e4Res.bestCandidate?.move.uci).toBe('e2e4');

    // 4) Oblique opponent move 4... e6 with mild outer-rim vibration on h7/c8/g8:
    //    accepts true e7e6, rejects competing c8e6 (Be6) and d7d6!
    const fenBeforeE6 = 'rnbqkb1r/ppp1pppp/5n2/8/2BPP3/8/PP3PPP/RNBQK1NR b KQkq - 0 4';
    const e6 = resolveUciMove(fenBeforeE6, 'e7e6')!;
    const be6 = resolveUciMove(fenBeforeE6, 'c8e6')!;
    tracker.setFen(fenBeforeE6);
    const e6Obs = makeDiffObs(
      2000,
      diffMapForSquares({ e6: 0.91, h7: 0.62, c8: 0.54, g8: 0.49, e7: 0.37 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    expect(tracker.verifyOpponentMove(e6Obs, fenBeforeE6, e6, e6.fenAfter).kind).toBe(
      'MATCH_EXPECTED'
    );
    tracker.resetStability();
    expect(tracker.verifyOpponentMove(e6Obs, fenBeforeE6, be6, be6.fenAfter).kind).toBe(
      'MISMATCH'
    );
  });

  it('prevents oblique 3D bleed from misreading collinear sliding moves (Re1-b1 as Re1-d1) and yields AMBIGUOUS for VLM', () => {
    // White Rook on e1 with empty d1, c1, b1, a1 on a side-angle camera (bleedDir = [-1, 0])
    const fen = '4k3/8/8/8/8/8/5PPP/4R1K1 w - - 0 1';
    const tracker = new LegalMoveTracker(fen, { stabilityMs: 300 });

    // Case 1: True Re1-b1 with strong vacated rook bleed on d1 (0.92), landing on b1 (0.72), bleed on a1 (0.65)
    const re1b1Bleed = makeDiffObs(
      100,
      diffMapForSquares({ e1: 0.95, d1: 0.92, c1: 0.40, b1: 0.72, a1: 0.65 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    const res1 = tracker.evaluateFrame(re1b1Bleed);
    expect(res1.kind).toBe('AMBIGUOUS');

    // Case 2: Low-contrast White Rook on light square b1 (0.22) casting strong bleed onto dark a1 (0.72)
    tracker.resetStability();
    const re1b1LowContrast = makeDiffObs(
      200,
      diffMapForSquares({ e1: 0.94, d1: 0.88, b1: 0.22, a1: 0.72 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    const res2 = tracker.evaluateFrame(re1b1LowContrast);
    expect(res2.kind).toBe('AMBIGUOUS');

    // Case 3: Clean Re1-d1 with quiet c1/b1/a1 still confirms locally without escalation
    tracker.resetStability();
    tracker.evaluateFrame(
      makeDiffObs(300, diffMapForSquares({ e1: 0.92, d1: 0.89 }), {
        perspectiveBleedDir: [-1, 0],
      })
    );
    const res3 = tracker.evaluateFrame(
      makeDiffObs(700, diffMapForSquares({ e1: 0.92, d1: 0.89 }), {
        perspectiveBleedDir: [-1, 0],
      })
    );
    expect(res3.kind).toBe('MOVE_CANDIDATE');
    expect(res3.bestCandidate?.move.uci).toBe('e1d1');
    expect(res3.isStable).toBe(true);
  });

  it('detects fast back-to-back opponent move + player reply in both diff and probabilistic modes', () => {
    const afterE4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const e5 = resolveUciMove(afterE4.fenAfter, 'e7e5')!;
    const nf3 = resolveUciMove(e5.fenAfter, 'g1f3')!;
    const tracker = new LegalMoveTracker(afterE4.fenAfter, { stabilityMs: 400 });

    // Diff mode: opponent's e7->e5 AND player's g1->f3 both played back-to-back
    const comboDiffObs = makeDiffObs(
      100,
      diffMapForSquares({ e7: 0.9, e5: 0.88, g1: 0.92, f3: 0.86 })
    );
    const comboRes = tracker.verifyOpponentMove(
      comboDiffObs,
      afterE4.fenAfter,
      e5,
      e5.fenAfter
    );
    expect(comboRes.kind).toBe('MATCH_EXPECTED_AND_PLAYER_MOVE');
    expect(comboRes.playerReplyCandidate?.move.uci).toBe('g1f3');

    // Diff mode capture + immediate recapture (3 net changed squares: d7, e4, d5)
    const d5 = resolveUciMove(afterE4.fenAfter, 'd7d5')!;
    tracker.resetStability();
    const captureComboObs = makeDiffObs(
      200,
      diffMapForSquares({ d7: 0.91, e4: 0.89, d5: 0.87 })
    );
    const capRes = tracker.verifyOpponentMove(
      captureComboObs,
      afterE4.fenAfter,
      d5,
      d5.fenAfter
    );
    expect(capRes.kind).toBe('MATCH_EXPECTED_AND_PLAYER_MOVE');
    expect(capRes.playerReplyCandidate?.move.uci).toBe('e4d5');

    // Wrong opponent move (e7->e6) with no player move stays MISMATCH
    tracker.resetStability();
    const wrongOppObs = makeDiffObs(300, diffMapForSquares({ e7: 0.9, e6: 0.88 }));
    expect(
      tracker.verifyOpponentMove(wrongOppObs, afterE4.fenAfter, e5, e5.fenAfter).kind
    ).toBe('MISMATCH');

    // Probabilistic mode: board already shows S_2 (after e5 + Nf3)
    tracker.resetStability();
    const probCombo = tracker.verifyOpponentMove(
      makeProbObs(400, probsFromFen(nf3.fenAfter)),
      afterE4.fenAfter,
      e5,
      e5.fenAfter
    );
    expect(probCombo.kind).toBe('MATCH_EXPECTED_AND_PLAYER_MOVE');
    expect(probCombo.playerReplyCandidate?.move.uci).toBe('g1f3');
  });

  it('never triggers a phantom local fast-combo when reply squares overlap the opponent move 3D bleed zone (Ne5 -> phantom c5)', () => {
    // Exact game position before 10. Ne5 (f3->e5): White Knight on f3 moves to e5, casting
    // oblique 3D bleed onto d5 & c5 (bleedDir = [-1, 0]) while Black's c6 pawn stays put.
    const fenBeforeNe5 = 'rn1qk2r/pp2nppp/2p1p1b1/b7/3P4/2PB1NN1/PP3PPP/R1BQ1RK1 w kq - 2 10';
    const ne5 = resolveUciMove(fenBeforeNe5, 'f3e5')!;
    const tracker = new LegalMoveTracker(fenBeforeNe5, { stabilityMs: 400 });

    const bleedObs = makeDiffObs(
      100,
      diffMapForSquares({ f3: 0.92, e5: 0.9, d5: 0.78, c5: 0.65, c6: 0.56 }),
      { perspectiveBleedDir: [-1, 0] }
    );
    const res = tracker.verifyOpponentMove(bleedObs, fenBeforeNe5, ne5, ne5.fenAfter);
    // Must NOT hallucinate c6->c5 locally; should escalate as MISMATCH to VLM instead
    expect(res.kind).not.toBe('MATCH_EXPECTED_AND_PLAYER_MOVE');
    expect(res.kind).toBe('MISMATCH');
  });

  it('fuses MobileNetV4 probs + Classical Diff scores in hybrid mode (vetoes hallucinations & shadow diffs, escalates disagreements)', () => {
    const e4 = resolveUciMove(STARTING_FEN, 'e2e4')!;
    const tracker = new LegalMoveTracker(STARTING_FEN, { stabilityMs: 300 });

    const makeHybridObs = (
      timestamp: number,
      probs: ReturnType<typeof probsFromFen>,
      diffScores: ReturnType<typeof diffMapForSquares>
    ) => ({
      timestamp,
      isHandPresent: false,
      motionScore: 0.01,
      probs,
      diffScores,
      confidence: 0.94,
      latencyMs: 12,
      engineId: 'hybrid-neural',
    });

    // 1. Both agree on e2e4 -> MOVE_CANDIDATE
    const bothAgree = tracker.evaluateFrame(
      makeHybridObs(100, probsFromFen(e4.fenAfter), diffMapForSquares({ e2: 0.9, e4: 0.88 }))
    );
    expect(bothAgree.kind).toBe('MOVE_CANDIDATE');
    expect(bothAgree.bestCandidate?.move.uci).toBe('e2e4');

    // 2. Neural hallucinates e2e4 on physically untouched board (all diffs ~0) -> VETOED (STAY)!
    tracker.resetStability();
    const neuralHallucination = tracker.evaluateFrame(
      makeHybridObs(200, probsFromFen(e4.fenAfter), diffMapForSquares({}))
    );
    expect(neuralHallucination.kind).toBe('STAY');

    // 3. Classical Diff sees lighting/shadow false move on e2/e4 while Neural is confident board unchanged -> VETOED (STAY)!
    tracker.resetStability();
    const shadowFalseDiff = tracker.evaluateFrame(
      makeHybridObs(300, probsFromFen(STARTING_FEN), diffMapForSquares({ e2: 0.72, e4: 0.7 }))
    );
    expect(shadowFalseDiff.kind).toBe('STAY');

    // 4. Genuine disagreement (Neural says e2e4, Diff says d2d4) -> AMBIGUOUS (escalates to Hydrogen)
    tracker.resetStability();
    const disagreement = tracker.evaluateFrame(
      makeHybridObs(400, probsFromFen(e4.fenAfter), diffMapForSquares({ d2: 0.9, d4: 0.88 }))
    );
    expect(disagreement.kind).toBe('AMBIGUOUS');

    // 5. Subtle dark-on-dark pixel change (0.22, below diff-only threshold) + confident Neural e2e4 -> accepted!
    tracker.resetStability();
    const subtlePhysicalMove = tracker.evaluateFrame(
      makeHybridObs(500, probsFromFen(e4.fenAfter), diffMapForSquares({ e2: 0.24, e4: 0.22 }))
    );
    expect(subtlePhysicalMove.kind).toBe('MOVE_CANDIDATE');
    expect(subtlePhysicalMove.bestCandidate?.move.uci).toBe('e2e4');

    // 6. Opponent verification hybrid: Neural confirms MATCH_EXPECTED with zero physical diff -> vetoed (MATCH_PREV)
    const e5 = resolveUciMove(e4.fenAfter, 'e7e5')!;
    tracker.setFen(e4.fenAfter);
    const phantomOppConfirm = tracker.verifyOpponentMove(
      makeHybridObs(600, probsFromFen(e5.fenAfter), diffMapForSquares({})),
      e4.fenAfter,
      e5,
      e5.fenAfter
    );
    expect(phantomOppConfirm.kind).toBe('MATCH_PREV');

    // 7. Opponent verification hybrid: Neural confirms MATCH_EXPECTED with real physical diff -> MATCH_EXPECTED
    const validOppConfirm = tracker.verifyOpponentMove(
      makeHybridObs(700, probsFromFen(e5.fenAfter), diffMapForSquares({ e7: 0.25, e5: 0.22 })),
      e4.fenAfter,
      e5,
      e5.fenAfter
    );
    expect(validOppConfirm.kind).toBe('MATCH_EXPECTED');

    // 8. Opponent verification hybrid: mild lighting jitter (< 0.35) while Neural still sees pre-move board -> MATCH_PREV (not false MISMATCH)
    const mildLightingJitter = tracker.verifyOpponentMove(
      makeHybridObs(800, probsFromFen(e4.fenAfter), diffMapForSquares({ a4: 0.24, b4: 0.22 })),
      e4.fenAfter,
      e5,
      e5.fenAfter
    );
    expect(mildLightingJitter.kind).toBe('MATCH_PREV');

    // 9. M3 regression: Diff confirms MATCH_EXPECTED while Neural still sees piece on origin (pFromStillPrev >= 0.45)
    //    must return MISMATCH with diagnostics (never NO_DATA which stalls offline recovery indefinitely)
    tracker.resetStability();
    const diffConfirmNeuralStillOnOrigin = tracker.verifyOpponentMove(
      makeHybridObs(
        900,
        probsFromFen(e4.fenAfter, 0.96, {
          e7: { [PieceClassIndex.bP]: 0.72, [PieceClassIndex.Empty]: 0.28 },
          e5: { [PieceClassIndex.bP]: 0.55, [PieceClassIndex.Empty]: 0.45 },
        }),
        diffMapForSquares({ e7: 0.88, e5: 0.86 })
      ),
      e4.fenAfter,
      e5,
      e5.fenAfter
    );
    expect(diffConfirmNeuralStillOnOrigin.kind).toBe('MISMATCH');
    expect(diffConfirmNeuralStillOnOrigin.mismatch).toBeDefined();
    expect(diffConfirmNeuralStillOnOrigin.mismatch?.hint).toContain('e7');
    expect(diffConfirmNeuralStillOnOrigin.mismatch?.wrongSquares).toContain('e7');
  });

  it('tolerates a single foreground-occluded pawn behind a taller piece (move-4 dxc4 behind Nc3 + 5.e4)', () => {
    const preDxc4Fen = 'rnbqk1nr/ppp2ppp/4p3/3p4/1bPP4/2N2N2/PP2PPPP/R1BQKB1R b KQkq - 3 4';
    const dxc4 = resolveUciMove(preDxc4Fen, 'd5c4')!;
    const postDxc4Fen = dxc4.fenAfter;
    const e4Reply = resolveUciMove(postDxc4Fen, 'e2e4')!;
    const tracker = new LegalMoveTracker(postDxc4Fen, { stabilityMs: 100 });

    const makeOccludedHybridObs = (
      ts: number,
      probs: SquareProbabilities,
      diffScores: number[],
      bleedDir: [number, number] | null
    ): BoardObservation => ({
      timestamp: ts,
      isHandPresent: false,
      motionScore: 0.01,
      probs,
      diffScores,
      confidence: 0.95,
      latencyMs: 6,
      engineId: 'hybrid-neural',
      perspectiveBleedDir: bleedDir,
    });

    // 1. Quiet post-dxc4 board with c4 black pawn hidden behind foreground Nc3 knight -> STAY (not MISMATCH)
    const quietProbs = probsFromFen(postDxc4Fen, 0.96, {
      c4: { [PieceClassIndex.Empty]: 0.92, [PieceClassIndex.bP]: 0.04 },
    });
    const quietWithBleed = tracker.evaluateFrame(
      makeOccludedHybridObs(100, quietProbs, diffMapForSquares({}), [0, -1])
    );
    expect(quietWithBleed.kind).toBe('STAY');

    // 2. Player plays 5.e4 while c4 remains hidden behind Nc3 -> MOVE_CANDIDATE e2e4 locally!
    const afterE4Probs = probsFromFen(e4Reply.fenAfter, 0.96, {
      c4: { [PieceClassIndex.Empty]: 0.92, [PieceClassIndex.bP]: 0.04 },
    });
    tracker.resetStability();
    const replyWithBleed = tracker.evaluateFrame(
      makeOccludedHybridObs(
        200,
        afterE4Probs,
        diffMapForSquares({ e2: 0.78, e4: 0.74, d5: 0.68 }),
        [0, -1]
      )
    );
    expect(replyWithBleed.kind).toBe('MOVE_CANDIDATE');
    expect(replyWithBleed.bestCandidate?.move.uci).toBe('e2e4');

    // Without oblique perspective bleed (top-down camera), missing c4 is NOT silently ignored
    tracker.resetStability();
    const replyWithoutBleed = tracker.evaluateFrame(
      makeOccludedHybridObs(
        300,
        afterE4Probs,
        diffMapForSquares({ e2: 0.78, e4: 0.74, d5: 0.68 }),
        null
      )
    );
    expect(replyWithoutBleed.kind).not.toBe('MOVE_CANDIDATE');

    // 3. During AWAITING_OPPONENT_EXECUTION for 4...dxc4, fast combo (dxc4 + 5.e4) with c4 occluded behind Nc3
    tracker.setFen(preDxc4Fen);
    const comboResult = tracker.verifyOpponentMove(
      makeOccludedHybridObs(
        400,
        afterE4Probs,
        diffMapForSquares({ d5: 0.72, e2: 0.8, e4: 0.78 }),
        [0, -1]
      ),
      preDxc4Fen,
      dxc4,
      postDxc4Fen
    );
    expect(comboResult.kind).toBe('MATCH_EXPECTED_AND_PLAYER_MOVE');
    expect(comboResult.playerReplyCandidate?.move.uci).toBe('e2e4');

    // 4. Subsequent non-combo opponent move (5...Nf6) while c4 pawn stays occluded behind Nc3 -> MATCH_EXPECTED
    const nf6 = resolveUciMove(e4Reply.fenAfter, 'g8f6')!;
    tracker.setFen(e4Reply.fenAfter);
    const afterNf6OccludedProbs = probsFromFen(nf6.fenAfter, 0.96, {
      c4: { [PieceClassIndex.Empty]: 0.92, [PieceClassIndex.bP]: 0.04 },
    });
    const futureOppResult = tracker.verifyOpponentMove(
      makeOccludedHybridObs(
        500,
        afterNf6OccludedProbs,
        diffMapForSquares({ g8: 0.76, f6: 0.8 }),
        [0, -1]
      ),
      e4Reply.fenAfter,
      nf6,
      nf6.fenAfter
    );
    expect(futureOppResult.kind).toBe('MATCH_EXPECTED');
  });

  it('resolves oblique collinear pawn-push sightline ambiguity locally when neural confirms landing occupied and competing square empty', () => {
    // Exact move-6 position from game maia3-1-1797182840981: White plays f2->f3, oblique 1_to_8 bleed hits f4
    const fen = 'rnb1kb1r/p1pqpppp/5n2/1N6/2pPP3/8/PP3PPP/R1BQKBNR w KQkq - 1 6';
    const tracker = new LegalMoveTracker(fen, { stabilityMs: 400 });

    // Neural is slightly soft on f3 (so evaluateProbabilistic alone stays STAY/AMBIGUOUS),
    // but clearly sees f2 vacated, f3 occupied by wP, and f4 EMPTY.
    const probs = probsFromFen(fen, 0.94, {
      f2: { [PieceClassIndex.Empty]: 0.85, [PieceClassIndex.wP]: 0.05 },
      f3: { [PieceClassIndex.wP]: 0.52, [PieceClassIndex.Empty]: 0.25 },
      f4: { [PieceClassIndex.Empty]: 0.88, [PieceClassIndex.wP]: 0.04 },
      // Keep one unrelated square noisy so evaluateProbabilistic doesn't win purely on its own
      a8: { [PieceClassIndex.Empty]: 0.6, [PieceClassIndex.bR]: 0.3 },
    });

    const bleedDiffs = diffMapForSquares({ f2: 0.78, f3: 0.72, f4: 0.34 });
    const res = tracker.evaluateFrame({
      timestamp: 100,
      probs,
      diffScores: bleedDiffs,
      isHandPresent: false,
      motionScore: 0.01,
      confidence: 0.9,
      latencyMs: 12,
      engineId: 'hybrid-neural',
      perspectiveBleedDir: [0, -1],
    });
    expect(res.kind).toBe('MOVE_CANDIDATE');
    expect(res.bestCandidate?.move.uci).toBe('f2f3');

    // If neural is NOT confident f4 is empty (e.g. f4 might actually hold the pawn), stay AMBIGUOUS
    const uncertainF4Probs = probsFromFen(fen, 0.94, {
      f2: { [PieceClassIndex.Empty]: 0.85, [PieceClassIndex.wP]: 0.05 },
      f3: { [PieceClassIndex.wP]: 0.48, [PieceClassIndex.Empty]: 0.35 },
      f4: { [PieceClassIndex.Empty]: 0.42, [PieceClassIndex.wP]: 0.45 },
      a8: { [PieceClassIndex.Empty]: 0.6, [PieceClassIndex.bR]: 0.3 },
    });
    const ambiguousRes = tracker.evaluateFrame({
      timestamp: 200,
      probs: uncertainF4Probs,
      diffScores: bleedDiffs,
      isHandPresent: false,
      motionScore: 0.01,
      confidence: 0.9,
      latencyMs: 12,
      engineId: 'hybrid-neural',
      perspectiveBleedDir: [0, -1],
    });
    expect(ambiguousRes.kind).toBe('AMBIGUOUS');
  });

  it('preserves outgoing MOVE stability across 1-2 brief AMBIGUOUS jitter frames (<=350ms) while resetting on STAY', () => {
    const tracker = new LegalMoveTracker(STARTING_FEN, { stabilityMs: 500 });
    const e4Diffs = diffMapForSquares({ e2: 0.85, e4: 0.84 });
    const ambigDiffs = diffMapForSquares({ e2: 0.85, e4: 0.84, e3: 0.82 }); // triggers sightline ambiguity

    // Start holding e2e4 at t=100
    const r1 = tracker.evaluateFrame(makeDiffObs(100, e4Diffs, { perspectiveBleedDir: [0, -1] }));
    expect(r1.kind).toBe('MOVE_CANDIDATE');
    expect(r1.stableDurationMs).toBe(0);

    const r2 = tracker.evaluateFrame(makeDiffObs(300, e4Diffs, { perspectiveBleedDir: [0, -1] }));
    expect(r2.kind).toBe('MOVE_CANDIDATE');
    expect(r2.stableDurationMs).toBe(200);

    // 1 transient AMBIGUOUS frame at t=380 -> does NOT wipe hypothesisStartedAtMs
    const r3 = tracker.evaluateFrame(makeDiffObs(380, ambigDiffs, { perspectiveBleedDir: [0, -1] }));
    expect(r3.kind).toBe('AMBIGUOUS');

    // Next clean frame at t=620 resumes accumulated stability (620 - 100 = 520 >= 500)
    const r4 = tracker.evaluateFrame(makeDiffObs(620, e4Diffs, { perspectiveBleedDir: [0, -1] }));
    expect(r4.kind).toBe('MOVE_CANDIDATE');
    expect(r4.stableDurationMs).toBe(520);
    expect(r4.isStable).toBe(true);

    // STAY immediately resets stability
    const rStay = tracker.evaluateFrame(makeDiffObs(700, diffMapForSquares({})));
    expect(rStay.kind).toBe('STAY');
    const rAfterStay = tracker.evaluateFrame(makeDiffObs(800, e4Diffs, { perspectiveBleedDir: [0, -1] }));
    expect(rAfterStay.stableDurationMs).toBe(0);
  });
});

