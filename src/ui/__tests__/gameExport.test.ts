import { afterEach, describe, expect, it, vi } from 'vitest';
import { resolveUciMove, STARTING_FEN } from '../../core/legalMoveTracker.ts';
import type { MoveDetail } from '../../types/index.ts';
import {
  buildFriendInviteUrl,
  buildGamePgn,
  buildLichessOpenUrl,
  buildPgnFileName,
  buildShareText,
  parseFriendInviteUrl,
  pgnResult,
} from '../gameExport.ts';
import { buildGameSummaryData, chunkTokens, MAX_MOVE_CHUNKS } from '../controller/gameSummary.ts';
import { getLogGameId, sanitizeLogGameId, setLogGameId } from '../../platform/logContext.ts';
import { ClientTelemetry } from '../../platform/clientTelemetry.ts';
import { requestVisionProxy } from '../../cv/vlmCalibration.ts';

function play(fen: string, ucis: string[]): MoveDetail[] {
  const out: MoveDetail[] = [];
  let cur = fen;
  for (const u of ucis) {
    const m = resolveUciMove(cur, u)!;
    out.push(m);
    cur = m.fenAfter;
  }
  return out;
}

const base = {
  gameId: 'maia3-1-1797102445100',
  phase: 'GAME_OVER' as const,
  status: 'mate' as const,
  winner: 'w' as const,
  playerColor: 'w' as const,
  opponentName: 'Maia-3 (1500)',
  opponentRating: 1500,
  initialFen: STARTING_FEN,
  moveHistory: play(STARTING_FEN, ['f2f3', 'e7e5', 'g2g4', 'd8h4']),
};

afterEach(() => setLogGameId(null));

describe('PGN export', () => {
  it('writes date, site, game id and result headers', () => {
    const pgn = buildGamePgn(
      { ...base, winner: 'b' },
      { platformId: 'maia3', date: new Date(2026, 11, 13) }
    );
    expect(pgn).toContain('[Site "Overboard"]');
    expect(pgn).toContain('[Date "2026.12.13"]');
    expect(pgn).toContain('[White "You"]');
    expect(pgn).toContain('[Black "Maia-3 (1500)"]');
    expect(pgn).toContain('[Result "0-1"]');
    expect(pgn).toContain('[GameId "maia3-1-1797102445100"]');
    expect(pgn).not.toContain('[FEN');
    expect(pgn).toMatch(/1\. f3 e5 2\. g4 Qh4# 0-1$/);
  });

  it('links Lichess platform games to their game page in the Site header', () => {
    const pgn = buildGamePgn({ ...base, gameId: 'AbCd1234' }, { platformId: 'lichess' });
    expect(pgn).toContain('[Site "https://lichess.org/AbCd1234"]');
  });

  it('adds SetUp/FEN and correct numbering for a custom start with Black to move', () => {
    const fen = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
    const pgn = buildGamePgn(
      { ...base, phase: 'YOUR_TURN', initialFen: fen, moveHistory: play(fen, ['e7e5', 'g1f3']) },
      { platformId: 'maia3' }
    );
    expect(pgn).toContain('[SetUp "1"]');
    expect(pgn).toContain(`[FEN "${fen}"]`);
    expect(pgn).toContain('[Result "*"]');
    expect(pgn).toMatch(/1\.\.\. e5 2\. Nf3 \*$/);
  });

  it('escapes quotes in header values', () => {
    const pgn = buildGamePgn({ ...base, opponentName: 'Bob "the" Bot' }, { platformId: 'maia3' });
    expect(pgn).toContain('[Black "Bob \\"the\\" Bot"]');
  });

  it('reports unfinished results as *', () => {
    expect(pgnResult({ phase: 'GAME_OVER', status: 'aborted', winner: undefined })).toBe('*');
    expect(pgnResult({ phase: 'GAME_OVER', status: 'draw', winner: undefined })).toBe('1/2-1/2');
  });
});

describe('Open in Lichess', () => {
  it('links straight to the game for Lichess platform games', () => {
    expect(buildLichessOpenUrl({ ...base, gameId: 'AbCd1234' }, 'lichess')).toEqual({
      url: 'https://lichess.org/AbCd1234',
      needsPaste: false,
    });
  });

  it('preloads the moves on the analysis board for standard-start games', () => {
    const r = buildLichessOpenUrl(base, 'maia3');
    expect(r.needsPaste).toBe(false);
    expect(r.url).toBe('https://lichess.org/analysis/pgn/f3_e5_g4_Qh4%23');
  });

  it('falls back to the paste page for custom starts or empty games', () => {
    const fen = 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1';
    expect(buildLichessOpenUrl({ ...base, initialFen: fen }, 'maia3').needsPaste).toBe(true);
    expect(buildLichessOpenUrl({ ...base, moveHistory: [] }, 'maia3').needsPaste).toBe(true);
  });
});

describe('file name and share text', () => {
  it('builds a safe dated file name', () => {
    expect(buildPgnFileName('maia3-1-17/97', new Date(2026, 0, 5))).toBe(
      'overboard-2026-01-05-maia3-1-1797.pgn'
    );
    expect(buildPgnFileName(null, new Date(2026, 0, 5))).toBe('overboard-2026-01-05-game.pgn');
  });

  it('prefixes the game id in share text', () => {
    expect(buildShareText('g1', 'PGN')).toBe('Overboard game ID: g1\n\nPGN');
    expect(buildShareText(null, 'PGN')).toBe('PGN');
  });
});

describe('friend invite link', () => {
  it('builds and parses an Overboard Lichess friend invite URL with flipped recipient color', () => {
    const url = buildFriendInviteUrl('https://otb-chess-cam.web.app/', {
      username: 'AliceOTB',
      tc: '15+10',
      color: 'white',
      rated: true,
    });
    const parsedUrl = new URL(url);
    expect(parsedUrl.searchParams.get('playFriend')).toBe('AliceOTB');
    expect(parsedUrl.searchParams.get('tc')).toBe('15+10');
    expect(parsedUrl.searchParams.get('color')).toBe('black');
    expect(parsedUrl.searchParams.get('rated')).toBe('1');

    expect(parseFriendInviteUrl(parsedUrl.search)).toEqual({
      username: 'AliceOTB',
      tc: '15+10',
      color: 'black',
      rated: true,
    });
  });

  it('omits color and rated params when random/casual and returns null without playFriend', () => {
    const url = buildFriendInviteUrl('https://otb-chess-cam.web.app/', {
      username: 'BobOTB',
      tc: '20+10',
      color: 'random',
      rated: false,
    });
    const parsedUrl = new URL(url);
    expect(parsedUrl.searchParams.has('color')).toBe(false);
    expect(parsedUrl.searchParams.has('rated')).toBe(false);
    expect(parseFriendInviteUrl(parsedUrl.search)).toEqual({
      username: 'BobOTB',
      tc: '20+10',
      color: undefined,
      rated: undefined,
    });
    expect(parseFriendInviteUrl('?foo=bar')).toBeNull();
  });
});

describe('game_summary telemetry', () => {
  it('splits moves into <=240-char chunks without breaking tokens', () => {
    const toks = Array.from({ length: 100 }, () => 'e2e4');
    const chunks = chunkTokens(toks);
    expect(chunks.every((c) => c.length <= 240)).toBe(true);
    expect(chunks.join(' ').split(' ')).toEqual(toks);
  });

  it('summarizes result, plies, duration and the full UCI move list', () => {
    const data = buildGameSummaryData(base, {
      platformId: 'maia3',
      engineId: 'hybrid-neural',
      startedAtMs: 1_000,
      nowMs: 61_000,
    });
    expect(data).toMatchObject({
      platform: 'maia3',
      result: '1-0',
      status: 'mate',
      plies: 4,
      durationSec: 60,
      moves_1: 'f2f3 e7e5 g2g4 d8h4',
      movesTruncated: false,
    });
    // gameId (added by telemetry) + all fields must fit the 24-key cap.
    expect(Object.keys(data).length + 1).toBeLessThanOrEqual(24);
  });

  it('flags truncation for extremely long games while staying within the key cap', () => {
    const many = Array.from({ length: 2_000 }, () => ({ uci: 'g1f3' }) as MoveDetail);
    const data = buildGameSummaryData(
      { ...base, moveHistory: many },
      { platformId: 'maia3', engineId: 'x', startedAtMs: null }
    );
    expect(data.movesTruncated).toBe(true);
    expect(data[`moves_${MAX_MOVE_CHUNKS}`]).toBeTruthy();
    expect(Object.keys(data).length + 1).toBeLessThanOrEqual(24);
  });
});

describe('log context', () => {
  it('sanitizes ids', () => {
    expect(sanitizeLogGameId('ab c/12_-')).toBe('abc12_-');
    expect(sanitizeLogGameId('')).toBeNull();
    expect(sanitizeLogGameId(null)).toBeNull();
  });

  it('stamps every telemetry event with the current game id', async () => {
    const fetchMock = vi.fn(async () => new Response('{"ok":true}', { status: 200 }));
    const t = new ClientTelemetry({ endpoint: '/x', fetchImpl: fetchMock as unknown as typeof fetch });
    setLogGameId('game-42');
    t.record('vision_metrics', { frameCount: 1 });
    setLogGameId(null);
    t.record('vision_metrics', { frameCount: 2 });
    await t.flush();
    const body = JSON.parse((fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1].body as string);
    expect(body.events[0].data.gameId).toBe('game-42');
    expect('gameId' in body.events[1].data).toBe(false);
    t.dispose();
  });

  it('sends the current game id with AI Vision requests', async () => {
    setLogGameId('game-7');
    expect(getLogGameId()).toBe('game-7');
    const fetchFn = vi.fn(async () => new Response('{"ok":false,"error":"x"}', { status: 500 }));
    await requestVisionProxy(
      { mode: 'calibrate', imageBase64: 'data:image/jpeg;base64,AAAA' },
      { fetchFn: fetchFn as unknown as typeof fetch, headers: { 'X-Firebase-AppCheck': 't' } }
    ).catch(() => undefined);
    const sent = JSON.parse((fetchFn.mock.calls[0] as unknown as [string, RequestInit])[1].body as string);
    expect(sent.gameId).toBe('game-7');
  });
});
