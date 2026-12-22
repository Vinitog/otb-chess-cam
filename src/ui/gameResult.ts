import type { GameSyncSnapshot } from '../types/index.ts';

export interface GameResultSummary {
  outcome: 'win' | 'loss' | 'draw' | 'none';
  title: string;
  /** How it ended, as a sentence fragment ("by checkmate in 24 moves"). */
  detail: string;
  facts: string[];
}

const count = (n: number, noun: string) => `${n} ${noun}${n === 1 ? '' : 's'}`;

/** Plain-language headline, reason and a few numbers for a finished game. */
export function describeGameResult(
  snapshot: Pick<
    GameSyncSnapshot,
    'status' | 'winner' | 'playerColor' | 'opponentName' | 'moveHistory'
  >
): GameResultSummary {
  const { winner, playerColor, moveHistory } = snapshot;
  const status = (snapshot.status ?? '').toLowerCase();
  const opponent = snapshot.opponentName ?? 'Your opponent';
  const won = Boolean(winner) && winner === playerColor;
  const loser = won ? opponent : 'You';
  const moves = Math.ceil(moveHistory.length / 2);

  const captures = moveHistory.filter((m) => m.captured).length;
  const checks = moveHistory.filter((m) => /[+#]$/.test(m.san)).length;
  const facts = [
    moves > 0 && count(moves, 'move'),
    captures > 0 && count(captures, 'capture'),
    checks > 0 && count(checks, 'check'),
  ].filter((fact): fact is string => Boolean(fact));

  if (!winner) {
    if (status === 'aborted' || status === 'nostart') {
      return {
        outcome: 'none',
        title: status === 'aborted' ? 'Game Aborted' : 'Game Not Started',
        detail: 'No result was recorded.',
        facts,
      };
    }
    return {
      outcome: 'draw',
      title: "It's a Draw",
      detail:
        status === 'stalemate'
          ? 'Stalemate: no legal move left.'
          : status === 'outoftime' || status === 'timeout'
            ? 'Time ran out, but there was not enough material to win.'
            : 'Honors shared.',
      facts,
    };
  }

  const reasons: Record<string, string> = {
    mate: `Checkmate in ${count(moves, 'move')}.`,
    resign: `${loser} resigned.`,
    outoftime: `${loser} ran out of time.`,
    timeout: `${loser} left the game.`,
    cheat: 'Decided by fair play review.',
  };
  return {
    outcome: won ? 'win' : 'loss',
    title: won ? 'You Won!' : `${opponent} Won`,
    detail: reasons[status] ?? 'Game finished.',
    facts,
  };
}
