import { createHash, timingSafeEqual } from 'node:crypto';

/**
 * Constant-time secret comparison using SHA-256 digests so token length is never leaked
 * and timingSafeEqual never throws on mismatched lengths.
 */
export function isValidBearerSecret(expected: string, provided: string): boolean {
  const cleanExpected = expected.trim();
  const cleanProvided = provided.trim();
  if (!cleanExpected || !cleanProvided) return false;

  const expectedDigest = createHash('sha256').update(cleanExpected, 'utf8').digest();
  const providedDigest = createHash('sha256').update(cleanProvided, 'utf8').digest();
  return timingSafeEqual(expectedDigest, providedDigest);
}

/**
 * Extract bearer token from Authorization or X-Debug-Token headers only.
 * Query-string tokens are intentionally unsupported so secrets never land in URLs/logs.
 */
export function extractDebugToken(
  headers: Record<string, string | string[] | undefined>
): string | null {
  const auth = headers['authorization'];
  const authStr = Array.isArray(auth) ? auth[0] : auth;
  if (typeof authStr === 'string') {
    const match = /^Bearer\s+(\S+)$/i.exec(authStr.trim());
    if (match?.[1]) return match[1];
  }

  const custom = headers['x-debug-token'];
  const customStr = Array.isArray(custom) ? custom[0] : custom;
  if (typeof customStr === 'string' && customStr.trim()) {
    return customStr.trim();
  }

  return null;
}

export function hasOriginHeader(
  headers: Record<string, string | string[] | undefined>
): boolean {
  const origin = headers['origin'];
  if (typeof origin === 'string') return origin.trim().length > 0;
  if (Array.isArray(origin)) return origin.some((v) => typeof v === 'string' && v.trim().length > 0);
  return false;
}

export type ParsedDebugRoute =
  | { kind: 'days'; limitDays: number }
  | { kind: 'recent'; day?: string; limit: number; includeResults: boolean }
  | { kind: 'capture'; day: string; id: string }
  | { kind: 'frame'; day: string; id: string }
  | { kind: 'not_found' };

function singleQueryString(query: Record<string, unknown>, key: string): string | undefined {
  const val = query[key];
  if (typeof val === 'string') {
    const trimmed = val.trim();
    return trimmed.length > 0 ? trimmed : undefined;
  }
  return undefined;
}

function parseBoundedInt(
  raw: string | undefined,
  fallback: number,
  min: number,
  max: number
): number {
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(min, Math.min(max, parsed));
}

function safeDecodeURIComponent(raw: string): string {
  try {
    return decodeURIComponent(raw);
  } catch {
    return '';
  }
}

export function parseDebugRoute(
  rawPath: string,
  query: Record<string, unknown> = {}
): ParsedDebugRoute {
  const trimmedPath = (rawPath || '/').replace(/\/+$/, '');
  const subPath = trimmedPath.replace(/^\/api\/vision\/debug/, '') || '/';

  if (subPath === '/days') {
    return {
      kind: 'days',
      limitDays: parseBoundedInt(singleQueryString(query, 'limit'), 30, 1, 90),
    };
  }

  if (subPath === '/' || subPath === '/recent') {
    const includeRaw = singleQueryString(query, 'includeResults')?.toLowerCase();
    const includeResults = includeRaw !== 'false' && includeRaw !== '0';
    return {
      kind: 'recent',
      day: singleQueryString(query, 'day'),
      limit: parseBoundedInt(singleQueryString(query, 'limit'), 20, 1, 50),
      includeResults,
    };
  }

  if (subPath === '/capture') {
    return {
      kind: 'capture',
      day: singleQueryString(query, 'day') ?? '',
      id: singleQueryString(query, 'id') ?? '',
    };
  }

  if (subPath === '/frame') {
    return {
      kind: 'frame',
      day: singleQueryString(query, 'day') ?? '',
      id: singleQueryString(query, 'id') ?? '',
    };
  }

  const pathPair = /^\/(capture|frame)\/([^/]+)\/([^/]+)$/.exec(subPath);
  if (pathPair) {
    const [, kind, day, id] = pathPair;
    return {
      kind: kind as 'capture' | 'frame',
      day: safeDecodeURIComponent(day),
      id: safeDecodeURIComponent(id),
    };
  }

  return { kind: 'not_found' };
}
