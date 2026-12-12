/**
 * Builds the `game_summary` telemetry payload recorded once when a game ends, so a game can
 * be reconstructed from server logs (filter on `jsonPayload.gameId`).
 *
 * Telemetry values are flat and capped at 240 characters per value and 24 keys per event
 * (client `cleanData` and the server sanitizer), so the UCI move list is split across
 * `moves_1`, `moves_2`, … chunks. `gameId` is added automatically by `clientTelemetry` from
 * the log context.
 */
import type { GameSyncSnapshot } from '../../types/index.ts';
import type { TelemetryData } from '../../platform/clientTelemetry.ts';
import { pgnResult } from '../gameExport.ts';

/** Per-value cap enforced by the client and server log sanitizers. */
export const SUMMARY_CHUNK_LEN = 240;
/** Keys reserved for the auto-added gameId (1) + the 11 fixed summary fields below. */
const FIXED_KEYS = 12;
const MAX_KEYS = 24;
export const MAX_MOVE_CHUNKS = MAX_KEYS - FIXED_KEYS;

/** Split space-separated tokens into chunks no longer than `maxLen`, never splitting a token. */
export function chunkTokens(tokens: readonly string[], maxLen = SUMMARY_CHUNK_LEN): string[] {
  const chunks: string[] = [];
  let current = '';
  for (const tok of tokens) {
    const next = current ? `${current} ${tok}` : tok;
    if (next.length > maxLen && current) {
      chunks.push(current);
      current = tok;
    } else {
      current = next;
    }
  }
  if (current) chunks.push(current);
  return chunks;
}

export function buildGameSummaryData(
  snapshot: Pick<
    GameSyncSnapshot,
    | 'gameId'
    | 'phase'
    | 'status'
    | 'winner'
    | 'playerColor'
    | 'opponentName'
    | 'opponentRating'
    | 'initialFen'
    | 'moveHistory'
  >,
  extra: { platformId: string; engineId: string; startedAtMs: number | null; nowMs?: number }
): TelemetryData {
  const uci = snapshot.moveHistory.map((m) => m.uci);
  const chunks = chunkTokens(uci);
  const data: TelemetryData = {
    platform: extra.platformId,
    engineId: extra.engineId,
    playerColor: snapshot.playerColor,
    opponent: snapshot.opponentName ?? null,
    opponentRating: snapshot.opponentRating ?? null,
    result: pgnResult(snapshot),
    status: snapshot.status ?? null,
    plies: uci.length,
    durationSec:
      extra.startedAtMs !== null
        ? Math.round(((extra.nowMs ?? Date.now()) - extra.startedAtMs) / 1000)
        : null,
    initialFen: snapshot.initialFen && snapshot.initialFen !== 'startpos' ? snapshot.initialFen : null,
    movesTruncated: chunks.length > MAX_MOVE_CHUNKS,
  };
  chunks.slice(0, MAX_MOVE_CHUNKS).forEach((chunk, i) => {
    data[`moves_${i + 1}`] = chunk;
  });
  return data;
}
