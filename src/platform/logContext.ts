/**
 * Process-wide diagnostic context that is attached to every telemetry event and every
 * AI Vision proxy request, so server logs can be grouped per game.
 *
 * The controller keeps it in sync with the state machine's current game id. It is
 * deliberately tiny and dependency-free so both `clientTelemetry` and `vlmCalibration`
 * can read it without importing UI code.
 */

let currentGameId: string | null = null;

/** Characters allowed in a logged game id (mirrors the server-side sanitizer). */
const GAME_ID_PATTERN = /[^A-Za-z0-9_-]/g;
export const MAX_LOG_GAME_ID_LENGTH = 64;

export function sanitizeLogGameId(id: string | null | undefined): string | null {
  if (typeof id !== 'string') return null;
  const cleaned = id.replace(GAME_ID_PATTERN, '').slice(0, MAX_LOG_GAME_ID_LENGTH);
  return cleaned.length > 0 ? cleaned : null;
}

export function setLogGameId(id: string | null | undefined): void {
  currentGameId = sanitizeLogGameId(id);
}

export function getLogGameId(): string | null {
  return currentGameId;
}
