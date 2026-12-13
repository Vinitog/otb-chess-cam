/**
 * Game export helpers: PGN text, "open in" URLs for Lichess / Chess.com, file download and
 * Web Share. Pure string builders are kept separate from the DOM helpers so they can be
 * unit-tested in the node test environment.
 */
import type { GameSyncSnapshot, MoveDetail } from '../types/index.ts';
import { STARTING_FEN } from '../core/legalMoveTracker.ts';
import { buildPgnFromHistory } from './cameraUtils.ts';
import { LICHESS_PASTE_URL } from './materialUtils.ts';

export const CHESS_COM_ANALYSIS_URL = 'https://www.chess.com/analysis';
const LICHESS_ORIGIN = 'https://lichess.org';
/** Lichess game ids are 8 alphanumeric characters (12 when a player suffix is appended). */
const LICHESS_GAME_ID = /^[A-Za-z0-9]{8}([A-Za-z0-9]{4})?$/;

type ExportSnapshot = Pick<
  GameSyncSnapshot,
  | 'gameId'
  | 'phase'
  | 'status'
  | 'winner'
  | 'playerColor'
  | 'opponentName'
  | 'initialFen'
  | 'moveHistory'
>;

/** True when two FENs describe the same position (ignores move counters). */
function isStandardStart(fen: string | null | undefined): boolean {
  if (!fen || fen === 'startpos') return true;
  return fen.split(' ').slice(0, 4).join(' ') === STARTING_FEN.split(' ').slice(0, 4).join(' ');
}

export function pgnResult(snapshot: Pick<GameSyncSnapshot, 'phase' | 'status' | 'winner'>): string {
  const unfinished = snapshot.status === 'aborted' || snapshot.status === 'noStart';
  if (snapshot.phase !== 'GAME_OVER' || unfinished) return '*';
  if (snapshot.winner === 'w') return '1-0';
  if (snapshot.winner === 'b') return '0-1';
  return '1/2-1/2';
}

function pgnDate(date: Date): string {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  return `${y}.${m}.${d}`;
}

export function isLichessPlatformGame(platformId: string, gameId: string | null): boolean {
  return platformId === 'lichess' && !!gameId && LICHESS_GAME_ID.test(gameId);
}

/** Full PGN for the current game, with game id, date, site and non-standard start position. */
export function buildGamePgn(
  snapshot: ExportSnapshot,
  options: { platformId: string; date?: Date }
): string {
  const playerIsWhite = snapshot.playerColor === 'w';
  const opponent = snapshot.opponentName ?? 'Opponent';
  return buildPgnFromHistory(snapshot.moveHistory, {
    whiteName: playerIsWhite ? 'You' : opponent,
    blackName: playerIsWhite ? opponent : 'You',
    result: pgnResult(snapshot),
    date: pgnDate(options.date ?? new Date()),
    site: isLichessPlatformGame(options.platformId, snapshot.gameId)
      ? `${LICHESS_ORIGIN}/${snapshot.gameId}`
      : 'Overboard',
    gameId: snapshot.gameId ?? undefined,
    initialFen: isStandardStart(snapshot.initialFen) ? undefined : snapshot.initialFen,
  });
}

/**
 * URL that opens the game in Lichess.
 * - Lichess platform games link straight to the game page.
 * - Games from the standard start open the analysis board with the moves preloaded.
 * - Anything else (custom start position, no moves) falls back to the PGN paste page;
 *   the caller copies the PGN to the clipboard first.
 */
export function buildLichessOpenUrl(
  snapshot: Pick<ExportSnapshot, 'gameId' | 'initialFen' | 'moveHistory'>,
  platformId: string
): { url: string; needsPaste: boolean } {
  if (isLichessPlatformGame(platformId, snapshot.gameId)) {
    return { url: `${LICHESS_ORIGIN}/${snapshot.gameId}`, needsPaste: false };
  }
  if (snapshot.moveHistory.length > 0 && isStandardStart(snapshot.initialFen)) {
    const path = snapshot.moveHistory.map((m: MoveDetail) => encodeURIComponent(m.san)).join('_');
    return { url: `${LICHESS_ORIGIN}/analysis/pgn/${path}`, needsPaste: false };
  }
  return { url: LICHESS_PASTE_URL, needsPaste: true };
}

/** File name like `overboard-2026-12-13-maia3-1-1797102445100.pgn`. */
export function buildPgnFileName(gameId: string | null, date: Date = new Date()): string {
  const day = pgnDate(date).replace(/\./g, '-');
  const safeId = (gameId ?? 'game').replace(/[^A-Za-z0-9_-]/g, '').slice(0, 64) || 'game';
  return `overboard-${day}-${safeId}.pgn`;
}

export function buildShareText(gameId: string | null, pgn: string): string {
  return gameId ? `Overboard game ID: ${gameId}\n\n${pgn}` : pgn;
}

export interface FriendInviteParams {
  username: string;
  tc?: string;
  color?: 'white' | 'black' | 'random';
  rated?: boolean;
}

/**
 * Build a shareable Overboard invite URL that opens the app directly into the
 * Lichess Friend Challenge screen pre-filled with the host's Lichess username.
 */
export function buildFriendInviteUrl(baseUrl: string, params: FriendInviteParams): string {
  const url = new URL(baseUrl);
  url.search = '';
  url.searchParams.set('playFriend', params.username.trim());
  if (params.tc) {
    url.searchParams.set('tc', params.tc);
  }
  if (params.color && params.color !== 'random') {
    // Flip preferred color for the recipient so if host wants White, invitee plays Black
    const recipientColor = params.color === 'white' ? 'black' : 'white';
    url.searchParams.set('color', recipientColor);
  }
  if (params.rated) {
    url.searchParams.set('rated', '1');
  }
  return url.toString();
}

/**
 * Parse a `?playFriend=...` invite query string into structured friend-challenge defaults.
 */
export function parseFriendInviteUrl(search: string): FriendInviteParams | null {
  try {
    const params = new URLSearchParams(search);
    const username = params.get('playFriend')?.trim();
    if (!username) return null;
    const tc = params.get('tc')?.trim() || undefined;
    const rawColor = params.get('color');
    const color: 'white' | 'black' | 'random' | undefined =
      rawColor === 'white' || rawColor === 'black' || rawColor === 'random'
        ? rawColor
        : undefined;
    const ratedParam = params.get('rated');
    const rated = ratedParam === '1' || ratedParam === 'true' ? true : undefined;
    return { username, tc, color, rated };
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------------------
// DOM helpers (browser only)
// ---------------------------------------------------------------------------------------

export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

export function downloadTextFile(fileName: string, text: string, mime = 'application/x-chess-pgn'): void {
  const blob = new Blob([text], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  a.rel = 'noopener';
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Revoke late: slow/lazy downloads (notably mobile) still need the URL.
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

/**
 * Share via the Web Share API when available, otherwise copy to the clipboard.
 * Returns how the share was delivered, or null when it failed or the user cancelled.
 */
export async function shareGameText(
  title: string,
  text: string
): Promise<'shared' | 'copied' | null> {
  const nav = navigator as Navigator & { share?: (data: ShareData) => Promise<void> };
  if (typeof nav.share === 'function') {
    try {
      await nav.share({ title, text });
      return 'shared';
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return null;
      // Fall through to clipboard on other share failures.
    }
  }
  return (await copyText(text)) ? 'copied' : null;
}
