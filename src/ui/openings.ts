/**
 * Small offline opening book used to name the game in progress ("Italian Game").
 * Lookup is by position, so transpositions are recognised as well.
 */
import { Chess } from 'chess.js';

export const OPENING_LINES: ReadonlyArray<readonly [name: string, moves: string]> = [
  ["King's Pawn Opening", 'e4'],
  ["Queen's Pawn Opening", 'd4'],
  ['English Opening', 'c4'],
  ['Réti Opening', 'Nf3'],
  ["Bird's Opening", 'f4'],
  ['Larsen Opening', 'b3'],
  ['Polish Opening', 'b4'],
  ["King's Fianchetto Opening", 'g3'],
  ['Grob Attack', 'g4'],
  ['Van Geet Opening', 'Nc3'],

  ['Open Game', 'e4 e5'],
  ["King's Knight Opening", 'e4 e5 Nf3'],
  ['Three Knights Opening', 'e4 e5 Nf3 Nc6 Nc3'],
  ['Four Knights Game', 'e4 e5 Nf3 Nc6 Nc3 Nf6'],
  ['Italian Game', 'e4 e5 Nf3 Nc6 Bc4'],
  ['Giuoco Piano', 'e4 e5 Nf3 Nc6 Bc4 Bc5'],
  ['Giuoco Piano: Main Line', 'e4 e5 Nf3 Nc6 Bc4 Bc5 c3'],
  ['Evans Gambit', 'e4 e5 Nf3 Nc6 Bc4 Bc5 b4'],
  ['Two Knights Defense', 'e4 e5 Nf3 Nc6 Bc4 Nf6'],
  ['Two Knights Defense: Knight Attack', 'e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5'],
  ['Fried Liver Attack', 'e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Nxd5 Nxf7'],
  ['Hungarian Defense', 'e4 e5 Nf3 Nc6 Bc4 Be7'],
  ['Ruy Lopez', 'e4 e5 Nf3 Nc6 Bb5'],
  ['Ruy Lopez: Morphy Defense', 'e4 e5 Nf3 Nc6 Bb5 a6'],
  ['Ruy Lopez: Exchange Variation', 'e4 e5 Nf3 Nc6 Bb5 a6 Bxc6'],
  ['Ruy Lopez: Berlin Defense', 'e4 e5 Nf3 Nc6 Bb5 Nf6'],
  ['Ruy Lopez: Closed', 'e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7'],
  ['Scotch Game', 'e4 e5 Nf3 Nc6 d4'],
  ['Ponziani Opening', 'e4 e5 Nf3 Nc6 c3'],
  ["Petrov's Defense", 'e4 e5 Nf3 Nf6'],
  ['Philidor Defense', 'e4 e5 Nf3 d6'],
  ['Latvian Gambit', 'e4 e5 Nf3 f5'],
  ['Damiano Defense', 'e4 e5 Nf3 f6'],
  ["King's Gambit", 'e4 e5 f4'],
  ["King's Gambit Accepted", 'e4 e5 f4 exf4'],
  ['Falkbeer Countergambit', 'e4 e5 f4 d5'],
  ['Vienna Game', 'e4 e5 Nc3'],
  ['Vienna Gambit', 'e4 e5 Nc3 Nf6 f4'],
  ["Bishop's Opening", 'e4 e5 Bc4'],
  ["Scholar's Mate Attempt", 'e4 e5 Bc4 Nc6 Qh5'],
  ['Wayward Queen Attack', 'e4 e5 Qh5'],
  ['Center Game', 'e4 e5 d4'],
  ['Danish Gambit', 'e4 e5 d4 exd4 c3'],

  ['Sicilian Defense', 'e4 c5'],
  ['Sicilian Defense: Open', 'e4 c5 Nf3 d6 d4'],
  ['Sicilian Defense: Najdorf', 'e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6'],
  ['Sicilian Defense: Dragon', 'e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6'],
  ['Sicilian Defense: Classical', 'e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 Nc6'],
  ['Sicilian Defense: Alapin', 'e4 c5 c3'],
  ['Sicilian Defense: Closed', 'e4 c5 Nc3'],
  ['Smith-Morra Gambit', 'e4 c5 d4 cxd4 c3'],
  ['French Defense', 'e4 e6'],
  ['French Defense', 'e4 e6 d4 d5'],
  ['French Defense: Advance', 'e4 e6 d4 d5 e5'],
  ['French Defense: Exchange', 'e4 e6 d4 d5 exd5'],
  ['French Defense: Tarrasch', 'e4 e6 d4 d5 Nd2'],
  ['French Defense: Winawer', 'e4 e6 d4 d5 Nc3 Bb4'],
  ['Caro-Kann Defense', 'e4 c6'],
  ['Caro-Kann Defense', 'e4 c6 d4 d5'],
  ['Caro-Kann Defense: Advance', 'e4 c6 d4 d5 e5'],
  ['Caro-Kann Defense: Exchange', 'e4 c6 d4 d5 exd5'],
  ['Caro-Kann Defense: Classical', 'e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5'],
  ['Scandinavian Defense', 'e4 d5'],
  ["Alekhine's Defense", 'e4 Nf6'],
  ['Pirc Defense', 'e4 d6'],
  ['Modern Defense', 'e4 g6'],
  ['Nimzowitsch Defense', 'e4 Nc6'],
  ["Owen's Defense", 'e4 b6'],

  ['Closed Game', 'd4 d5'],
  ["Queen's Gambit", 'd4 d5 c4'],
  ["Queen's Gambit Accepted", 'd4 d5 c4 dxc4'],
  ["Queen's Gambit Declined", 'd4 d5 c4 e6'],
  ['Slav Defense', 'd4 d5 c4 c6'],
  ['Semi-Slav Defense', 'd4 d5 c4 c6 Nf3 Nf6 Nc3 e6'],
  ['Albin Countergambit', 'd4 d5 c4 e5'],
  ['London System', 'd4 d5 Bf4'],
  ['London System', 'd4 d5 Nf3 Nf6 Bf4'],
  ['London System', 'd4 Nf6 Bf4'],
  ['Colle System', 'd4 d5 Nf3 Nf6 e3'],
  ['Blackmar-Diemer Gambit', 'd4 d5 e4'],
  ['Indian Defense', 'd4 Nf6'],
  ["King's Indian Defense", 'd4 Nf6 c4 g6 Nc3 Bg7'],
  ['Grünfeld Defense', 'd4 Nf6 c4 g6 Nc3 d5'],
  ['Nimzo-Indian Defense', 'd4 Nf6 c4 e6 Nc3 Bb4'],
  ["Queen's Indian Defense", 'd4 Nf6 c4 e6 Nf3 b6'],
  ['Bogo-Indian Defense', 'd4 Nf6 c4 e6 Nf3 Bb4+'],
  ['Catalan Opening', 'd4 Nf6 c4 e6 g3'],
  ['Benoni Defense', 'd4 Nf6 c4 c5'],
  ['Benko Gambit', 'd4 Nf6 c4 c5 d5 b5'],
  ['Budapest Gambit', 'd4 Nf6 c4 e5'],
  ['Trompowsky Attack', 'd4 Nf6 Bg5'],
  ['Dutch Defense', 'd4 f5'],
  ['Englund Gambit', 'd4 e5'],

  ['English Opening: Symmetrical', 'c4 c5'],
  ['English Opening: Reversed Sicilian', 'c4 e5'],
  ["King's Indian Attack", 'Nf3 d5 g3'],
];

/** Openings are over well before this; no need to look at later positions. */
const MAX_BOOK_PLY = 16;

/** Piece placement and side to move identify the position; counters and rights do not matter. */
function positionKey(fen: string): string {
  return fen.split(' ', 2).join(' ');
}

let book: Map<string, string> | null = null;

function getBook(): Map<string, string> {
  if (book) return book;
  book = new Map();
  for (const [name, moves] of OPENING_LINES) {
    const chess = new Chess();
    for (const san of moves.split(' ')) chess.move(san);
    book.set(positionKey(chess.fen()), name);
  }
  return book;
}

/** Name of the most specific known opening reached, or null (also for custom start positions). */
export function findOpeningName(moves: ReadonlyArray<{ fenAfter: string }>): string | null {
  const known = getBook();
  for (let i = Math.min(moves.length, MAX_BOOK_PLY) - 1; i >= 0; i--) {
    const name = known.get(positionKey(moves[i].fenAfter));
    if (name) return name;
  }
  return null;
}
