import { describe, expect, it } from 'vitest';
import type { MoveDetail } from '../../types/index.ts';
import { describeGameResult } from '../gameResult.ts';

const move = (san: string, captured?: 'p') => ({ san, captured }) as MoveDetail;
type Input = Parameters<typeof describeGameResult>[0];
const base: Input = {
  status: 'mate',
  winner: 'w',
  playerColor: 'w',
  opponentName: 'Maia 1100',
  moveHistory: [move('e4'), move('e5'), move('Qxe5+', 'p')],
};
const describeIt = (patch: Partial<Input>) => describeGameResult({ ...base, ...patch });

describe('describeGameResult', () => {
  it('celebrates a win and counts the game', () => {
    expect(describeIt({})).toEqual({
      outcome: 'win',
      title: 'You Won!',
      detail: 'Checkmate in 2 moves.',
      facts: ['2 moves', '1 capture', '1 check'],
    });
  });

  it('names who resigned or ran out of time', () => {
    expect(describeIt({ status: 'resign' }).detail).toBe('Maia 1100 resigned.');
    expect(describeIt({ status: 'resign', winner: 'b' })).toMatchObject({
      outcome: 'loss',
      title: 'Maia 1100 Won',
      detail: 'You resigned.',
    });
    expect(describeIt({ status: 'outoftime', winner: 'b' }).detail).toBe('You ran out of time.');
  });

  it('separates draws from games without a result', () => {
    expect(describeIt({ status: 'stalemate', winner: undefined }).outcome).toBe('draw');
    expect(describeIt({ status: 'aborted', winner: undefined, moveHistory: [] })).toMatchObject({
      outcome: 'none',
      title: 'Game Aborted',
      facts: [],
    });
  });
});
