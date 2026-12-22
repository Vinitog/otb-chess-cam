import { describe, expect, it } from 'vitest';
import { Chess } from 'chess.js';
import { findOpeningName, OPENING_LINES } from '../openings.ts';

function play(line: string) {
  const chess = new Chess();
  return line.split(' ').map((san) => {
    chess.move(san);
    return { fenAfter: chess.fen() };
  });
}

describe('opening names', () => {
  it('contains only legal lines, and names each of them', () => {
    for (const [name, line] of OPENING_LINES) {
      expect(findOpeningName(play(line)), line).toBe(name);
    }
  });

  it('keeps the most specific name once the game leaves the book', () => {
    expect(findOpeningName(play('e4 e5 Nf3 Nc6 Bc4 Bc5 O-O a6 a4 h6'))).toBe('Giuoco Piano');
  });

  it('recognises a transposition', () => {
    expect(findOpeningName(play('d4 e6 e4 d5'))).toBe(findOpeningName(play('e4 e6 d4 d5')));
    expect(findOpeningName(play('c4 e6 d4 d5'))).toBe("Queen's Gambit Declined");
  });

  it('has no name before the first move', () => {
    expect(findOpeningName([])).toBeNull();
  });
});
