import * as logger from 'firebase-functions/logger';
import { detectImageMimeFromBytes } from './validation';

const DEFAULT_DEBUG_BUCKET = 'otb-chess-cam-vision-debug';
const METADATA_TOKEN_URL =
  'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token';
const DEBUG_SAVE_DEADLINE_MS = 1500;
const ALLOWED_FRAME_MIMES = new Set<string>(['image/jpeg', 'image/png', 'image/webp']);

let cachedToken: { accessToken: string; expiresAtMs: number } | null = null;
let inFlightTokenPromise: Promise<string | null> | null = null;

export function invalidateGcpAccessToken(): void {
  cachedToken = null;
}

function createLinkedAbort(
  timeoutMs: number,
  parentSignal?: AbortSignal
): { signal: AbortSignal; cleanup: () => void } {
  const controller = new AbortController();
  const safeTimeout = Math.max(1, Math.floor(timeoutMs));

  const onParentAbort = () => {
    controller.abort(parentSignal?.reason);
  };

  if (parentSignal) {
    if (parentSignal.aborted) {
      controller.abort(parentSignal.reason);
    } else {
      parentSignal.addEventListener('abort', onParentAbort, { once: true });
    }
  }

  const timer = setTimeout(() => controller.abort(), safeTimeout);

  return {
    signal: controller.signal,
    cleanup: () => {
      clearTimeout(timer);
      if (parentSignal) {
        parentSignal.removeEventListener('abort', onParentAbort);
      }
    },
  };
}

async function fetchMetadataAccessToken(): Promise<string | null> {
  const now = Date.now();
  const { signal, cleanup } = createLinkedAbort(2000);
  try {
    const resp = await fetch(METADATA_TOKEN_URL, {
      signal,
      headers: { 'Metadata-Flavor': 'Google' },
    });
    if (!resp.ok) return null;
    const data = (await resp.json()) as { access_token?: string; expires_in?: number };
    if (!data.access_token) return null;
    const expiresIn =
      typeof data.expires_in === 'number' && Number.isFinite(data.expires_in) && data.expires_in > 0
        ? data.expires_in
        : 300;
    cachedToken = {
      accessToken: data.access_token,
      expiresAtMs: now + expiresIn * 1000,
    };
    return cachedToken.accessToken;
  } catch {
    return null;
  } finally {
    cleanup();
  }
}

async function getGcpAccessToken(
  timeoutMs = 2000,
  parentSignal?: AbortSignal
): Promise<string | null> {
  const now = Date.now();
  if (cachedToken && cachedToken.expiresAtMs > now + 60_000) {
    return cachedToken.accessToken;
  }
  if (parentSignal?.aborted || timeoutMs <= 0) return null;

  if (!inFlightTokenPromise) {
    inFlightTokenPromise = fetchMetadataAccessToken().finally(() => {
      inFlightTokenPromise = null;
    });
  }

  const pending = inFlightTokenPromise;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let onParentAbort: (() => void) | null = null;

  try {
    return await new Promise<string | null>((resolve) => {
      let settled = false;
      const finish = (val: string | null) => {
        if (settled) return;
        settled = true;
        resolve(val);
      };

      timer = setTimeout(() => finish(null), Math.max(1, Math.floor(timeoutMs)));
      if (parentSignal) {
        onParentAbort = () => finish(null);
        if (parentSignal.aborted) {
          finish(null);
          return;
        }
        parentSignal.addEventListener('abort', onParentAbort, { once: true });
      }

      pending.then(
        (tok) => finish(tok),
        () => finish(null)
      );
    });
  } finally {
    if (timer) clearTimeout(timer);
    if (parentSignal && onParentAbort) {
      parentSignal.removeEventListener('abort', onParentAbort);
    }
  }
}

export interface GcsUploadResult {
  ok: boolean;
  status: number | null;
  error: string | null;
}

async function uploadToGcs(
  bucket: string,
  objectPath: string,
  contentType: string,
  body: Buffer | string,
  accessToken: string,
  timeoutMs: number
): Promise<GcsUploadResult> {
  if (timeoutMs <= 10) {
    return { ok: false, status: null, error: 'Upload deadline exceeded before request.' };
  }

  const url = `https://storage.googleapis.com/upload/storage/v1/b/${encodeURIComponent(
    bucket
  )}/o?uploadType=media&name=${encodeURIComponent(objectPath)}`;

  const { signal, cleanup } = createLinkedAbort(timeoutMs);
  try {
    const resp = await fetch(url, {
      method: 'POST',
      signal,
      headers: {
        Authorization: `Bearer ${accessToken}`,
        'Content-Type': contentType,
      },
      body:
        typeof body === 'string'
          ? body
          : new Uint8Array(body.buffer as ArrayBuffer, body.byteOffset, body.byteLength),
    });
    if (resp.status === 401) {
      invalidateGcpAccessToken();
    }
    if (!resp.ok) {
      const errText = await resp.text().catch(() => '');
      return {
        ok: false,
        status: resp.status,
        error: errText.slice(0, 200) || resp.statusText || `HTTP ${resp.status}`,
      };
    }
    return { ok: true, status: resp.status, error: null };
  } catch (err) {
    return {
      ok: false,
      status: null,
      error: err instanceof Error ? err.message : String(err),
    };
  } finally {
    cleanup();
  }
}

function decodeDataUrl(dataUrl: string): { mime: string; ext: string; bytes: Buffer } | null {
  const match = /^data:(image\/(jpeg|png|webp));base64,([A-Za-z0-9+/=]+)$/.exec(dataUrl);
  if (!match) return null;
  const declaredMime = match[1];
  const bytes = Buffer.from(match[3], 'base64');
  const detectedMime = detectImageMimeFromBytes(bytes);
  if (!detectedMime || detectedMime !== declaredMime) return null;
  const ext = match[2] === 'jpeg' ? 'jpg' : match[2];
  return {
    mime: detectedMime,
    ext,
    bytes,
  };
}

export interface DebugCapturePayload {
  requestId: string;
  imageDataUrl: string;
  /** Saved beside the frame as `clean.<ext>`. */
  cleanImageDataUrl?: string;
  metadata: Record<string, unknown>;
}

/**
 * Save captured camera frame + full model outputs to private Cloud Storage bucket
 * under `captures/YYYY-MM-DD/<invertedTs>-<requestId>/frame.<ext>` and `result.json`, plus
 * `clean.<ext>` when the check also sent a photo with nothing drawn on it.
 * Hardened with magic-byte validation, <= 1500ms total deadline, single-flight token dedup,
 * and 401 token refresh. Never throws or blocks user response if storage is unavailable.
 */
export async function saveDebugCapture(capture: DebugCapturePayload): Promise<string | null> {
  if (process.env.VISION_DEBUG_SAVE === 'false') return null;
  const bucket = (process.env.VISION_DEBUG_BUCKET || DEFAULT_DEBUG_BUCKET).trim();
  if (!bucket) return null;

  const startMs = Date.now();
  const deadlineMs = startMs + DEBUG_SAVE_DEADLINE_MS;
  const remainingMs = () => Math.max(0, deadlineMs - Date.now());

  try {
    const decoded = decodeDataUrl(capture.imageDataUrl);
    if (!decoded) {
      logger.warn('vision_debug_capture_invalid_image', {
        requestId: capture.requestId,
      });
      return null;
    }

    const clean = capture.cleanImageDataUrl ? decodeDataUrl(capture.cleanImageDataUrl) : null;

    let token = await getGcpAccessToken(remainingMs());
    if (!token) {
      logger.warn('vision_debug_capture_no_token', {
        requestId: capture.requestId,
        elapsedMs: Date.now() - startMs,
      });
      return null;
    }

    if (remainingMs() <= 50) {
      logger.warn('vision_debug_capture_deadline_exceeded', {
        requestId: capture.requestId,
        stage: 'token',
        elapsedMs: Date.now() - startMs,
      });
      return null;
    }

    const nowMs = Date.now();
    const day = new Date(nowMs).toISOString().slice(0, 10);
    const invertedTs = String(Math.max(0, 9_999_999_999_999 - nowMs)).padStart(13, '0');
    const folderId = `${invertedTs}-${capture.requestId}`;
    const prefix = `captures/${day}/${folderId}`;
    const imgPath = `${prefix}/frame.${decoded.ext}`;
    const metaPath = `${prefix}/result.json`;
    const cleanPath = clean ? `${prefix}/clean.${clean.ext}` : null;

    const jsonBody = JSON.stringify(
      {
        savedAt: new Date(nowMs).toISOString(),
        imageObject: `gs://${bucket}/${imgPath}`,
        ...(cleanPath ? { cleanImageObject: `gs://${bucket}/${cleanPath}` } : {}),
        ...capture.metadata,
      },
      null,
      2
    );

    const uploadClean = (accessToken: string) =>
      clean && cleanPath
        ? uploadToGcs(bucket, cleanPath, clean.mime, clean.bytes, accessToken, remainingMs())
        : Promise.resolve(null);

    let [imgRes, metaRes, cleanRes] = await Promise.all([
      uploadToGcs(bucket, imgPath, decoded.mime, decoded.bytes, token, remainingMs()),
      uploadToGcs(bucket, metaPath, 'application/json', jsonBody, token, remainingMs()),
      uploadClean(token),
    ]);

    // If GCS rejected a stale token with 401 and budget remains, refresh once and retry failed uploads
    if (
      (imgRes.status === 401 || metaRes.status === 401 || cleanRes?.status === 401) &&
      remainingMs() > 250
    ) {
      invalidateGcpAccessToken();
      token = await getGcpAccessToken(remainingMs());
      if (token && remainingMs() > 100) {
        const retryImg = imgRes.ok
          ? Promise.resolve(imgRes)
          : uploadToGcs(bucket, imgPath, decoded.mime, decoded.bytes, token, remainingMs());
        const retryMeta = metaRes.ok
          ? Promise.resolve(metaRes)
          : uploadToGcs(bucket, metaPath, 'application/json', jsonBody, token, remainingMs());
        const retryClean = cleanRes?.status === 401 ? uploadClean(token) : Promise.resolve(cleanRes);
        [imgRes, metaRes, cleanRes] = await Promise.all([retryImg, retryMeta, retryClean]);
      }
    }

    // The capture is still useful without the clean photo, so this is only worth a warning.
    if (cleanRes && !cleanRes.ok) {
      logger.warn('vision_debug_capture_clean_missing', {
        requestId: capture.requestId,
        status: cleanRes.status,
        error: cleanRes.error,
      });
    }

    if (imgRes.ok && metaRes.ok) {
      return `gs://${bucket}/${prefix}/`;
    }

    logger.warn('vision_debug_capture_partial', {
      requestId: capture.requestId,
      bucket,
      prefix,
      elapsedMs: Date.now() - startMs,
      imgOk: imgRes.ok,
      imgStatus: imgRes.status,
      imgError: imgRes.error,
      metaOk: metaRes.ok,
      metaStatus: metaRes.status,
      metaError: metaRes.error,
    });
    return null;
  } catch (err) {
    logger.warn('vision_debug_capture_failed', {
      requestId: capture.requestId,
      elapsedMs: Date.now() - startMs,
      error: err instanceof Error ? err.message : String(err),
    });
    return null;
  }
}

/* ============================================================================
 * Read-Only Private GCS Retrieval Helpers (for authenticated visionDebug API)
 * ========================================================================== */

const DAY_RE = /^\d{4}-\d{2}-\d{2}$/;
const REQUEST_ID_RE = /^[a-zA-Z0-9_-]{4,64}$/;
const CAPTURE_OBJECT_RE = /^captures\/(\d{4}-\d{2}-\d{2})\/([a-zA-Z0-9_-]{4,64})\/(result\.json|frame\.(jpg|png|webp))$/;

export function isValidCaptureDay(day: string): boolean {
  return DAY_RE.test(day);
}

export function isValidCaptureId(id: string): boolean {
  return REQUEST_ID_RE.test(id);
}

function getActiveDebugBucket(): string {
  return (process.env.VISION_DEBUG_BUCKET || DEFAULT_DEBUG_BUCKET).trim();
}

interface GcsListItem {
  name?: string;
  size?: string;
  timeCreated?: string;
  updated?: string;
  contentType?: string;
}

interface GcsListResponse {
  prefixes?: string[];
  items?: GcsListItem[];
  nextPageToken?: string;
}

async function gcsListOnce(
  bucket: string,
  accessToken: string,
  params: Record<string, string>,
  parentSignal?: AbortSignal
): Promise<{ ok: true; data: GcsListResponse } | { ok: false; status: number; error: string }> {
  if (parentSignal?.aborted) {
    return { ok: false, status: 504, error: 'Debug storage request timed out.' };
  }
  const qs = new URLSearchParams(params);
  const url = `https://storage.googleapis.com/storage/v1/b/${encodeURIComponent(bucket)}/o?${qs.toString()}`;
  const { signal, cleanup } = createLinkedAbort(8000, parentSignal);
  try {
    const resp = await fetch(url, {
      method: 'GET',
      signal,
      headers: { Authorization: `Bearer ${accessToken}` },
    });
    if (resp.status === 401) {
      invalidateGcpAccessToken();
      return { ok: false, status: 401, error: 'GCS access token unauthorized.' };
    }
    if (!resp.ok) {
      const txt = await resp.text().catch(() => '');
      return {
        ok: false,
        status: resp.status === 403 ? 403 : 502,
        error: `GCS list error (${resp.status}): ${txt.slice(0, 220) || resp.statusText}`,
      };
    }
    const data = (await resp.json()) as GcsListResponse;
    return { ok: true, data };
  } catch (err) {
    if (parentSignal?.aborted || (err instanceof Error && err.name === 'AbortError')) {
      return { ok: false, status: 504, error: 'Debug storage request timed out.' };
    }
    return {
      ok: false,
      status: 502,
      error: err instanceof Error ? err.message : 'GCS list request failed.',
    };
  } finally {
    cleanup();
  }
}

async function gcsList(
  bucket: string,
  accessToken: string,
  params: Record<string, string>,
  parentSignal?: AbortSignal
): Promise<{ ok: true; data: GcsListResponse } | { ok: false; status: number; error: string }> {
  const first = await gcsListOnce(bucket, accessToken, params, parentSignal);
  if (first.ok || first.status !== 401 || parentSignal?.aborted) {
    return first;
  }
  const refreshed = await getGcpAccessToken(2000, parentSignal);
  if (!refreshed) {
    return { ok: false, status: 503, error: 'GCP metadata access token unavailable.' };
  }
  return gcsListOnce(bucket, refreshed, params, parentSignal);
}

async function gcsDownloadOnce(
  bucket: string,
  objectPath: string,
  accessToken: string,
  parentSignal?: AbortSignal
): Promise<
  | { ok: true; bytes: Buffer; contentType: string }
  | { ok: false; status: number; error: string }
> {
  if (parentSignal?.aborted) {
    return { ok: false, status: 504, error: 'Debug storage request timed out.' };
  }
  const url = `https://storage.googleapis.com/storage/v1/b/${encodeURIComponent(
    bucket
  )}/o/${encodeURIComponent(objectPath)}?alt=media`;
  const { signal, cleanup } = createLinkedAbort(8000, parentSignal);
  try {
    const resp = await fetch(url, {
      method: 'GET',
      signal,
      headers: { Authorization: `Bearer ${accessToken}` },
    });
    if (resp.status === 401) {
      invalidateGcpAccessToken();
      return { ok: false, status: 401, error: 'GCS access token unauthorized.' };
    }
    if (resp.status === 404) {
      return { ok: false, status: 404, error: 'Capture object not found.' };
    }
    if (!resp.ok) {
      const txt = await resp.text().catch(() => '');
      return {
        ok: false,
        status: resp.status === 403 ? 403 : 502,
        error: `GCS download error (${resp.status}): ${txt.slice(0, 220) || resp.statusText}`,
      };
    }
    const ab = await resp.arrayBuffer();
    return {
      ok: true,
      bytes: Buffer.from(ab),
      contentType: resp.headers.get('content-type') || 'application/octet-stream',
    };
  } catch (err) {
    if (parentSignal?.aborted || (err instanceof Error && err.name === 'AbortError')) {
      return { ok: false, status: 504, error: 'Debug storage request timed out.' };
    }
    return {
      ok: false,
      status: 502,
      error: err instanceof Error ? err.message : 'GCS download request failed.',
    };
  } finally {
    cleanup();
  }
}

async function gcsDownload(
  bucket: string,
  objectPath: string,
  accessToken: string,
  parentSignal?: AbortSignal
): Promise<
  | { ok: true; bytes: Buffer; contentType: string }
  | { ok: false; status: number; error: string }
> {
  const first = await gcsDownloadOnce(bucket, objectPath, accessToken, parentSignal);
  if (first.ok || first.status !== 401 || parentSignal?.aborted) {
    return first;
  }
  const refreshed = await getGcpAccessToken(2000, parentSignal);
  if (!refreshed) {
    return { ok: false, status: 503, error: 'GCP metadata access token unavailable.' };
  }
  return gcsDownloadOnce(bucket, objectPath, refreshed, parentSignal);
}

export async function listDebugCaptureDays(
  limitDays = 30,
  signal?: AbortSignal
): Promise<{ ok: true; days: string[] } | { ok: false; status: number; error: string }> {
  const bucket = getActiveDebugBucket();
  if (!bucket) return { ok: false, status: 503, error: 'Debug bucket not configured.' };
  const token = await getGcpAccessToken(2000, signal);
  if (!token) return { ok: false, status: 503, error: 'GCP metadata access token unavailable.' };

  const allPrefixes: string[] = [];
  let pageToken: string | undefined;
  let pages = 0;

  do {
    if (signal?.aborted) {
      return { ok: false, status: 504, error: 'Debug storage request timed out.' };
    }
    const params: Record<string, string> = {
      prefix: 'captures/',
      delimiter: '/',
      fields: 'prefixes,nextPageToken',
    };
    if (pageToken) params.pageToken = pageToken;

    const res = await gcsList(bucket, token, params, signal);
    if (!res.ok) return res;

    if (res.data.prefixes) {
      allPrefixes.push(...res.data.prefixes);
    }
    pageToken = res.data.nextPageToken;
    pages++;
  } while (pageToken && pages < 20);

  const uniqueDays = new Set<string>();
  for (const p of allPrefixes) {
    const m = /^captures\/(\d{4}-\d{2}-\d{2})\/$/.exec(p);
    if (m) uniqueDays.add(m[1]);
  }

  const days = Array.from(uniqueDays)
    .sort((a, b) => b.localeCompare(a))
    .slice(0, Math.max(1, Math.min(90, limitDays)));

  return { ok: true, days };
}

export interface DebugCaptureSummary {
  day: string;
  id: string;
  createdAt: string;
  hasResult: boolean;
  hasFrame: boolean;
  frameExt: string | null;
  frameBytes: number | null;
  result?: Record<string, unknown> | null;
}

export async function listRecentDebugCaptures(opts: {
  day?: string;
  limit?: number;
  includeResults?: boolean;
  signal?: AbortSignal;
}): Promise<
  | { ok: true; bucket: string; daysScanned: string[]; captures: DebugCaptureSummary[] }
  | { ok: false; status: number; error: string }
> {
  const bucket = getActiveDebugBucket();
  if (!bucket) return { ok: false, status: 503, error: 'Debug bucket not configured.' };
  const token = await getGcpAccessToken(2000, opts.signal);
  if (!token) return { ok: false, status: 503, error: 'GCP metadata access token unavailable.' };

  const limit = Math.max(1, Math.min(50, Math.round(opts.limit ?? 20)));
  const includeResults = opts.includeResults !== false;

  let targetDays: string[];
  if (opts.day) {
    if (!isValidCaptureDay(opts.day)) {
      return { ok: false, status: 400, error: 'Invalid day format. Expected YYYY-MM-DD.' };
    }
    targetDays = [opts.day];
  } else {
    const daysRes = await listDebugCaptureDays(7, opts.signal);
    if (!daysRes.ok) return daysRes;
    targetDays = daysRes.days;
  }

  const byKey = new Map<string, DebugCaptureSummary>();
  const daysScanned: string[] = [];

  for (const day of targetDays) {
    if (opts.signal?.aborted) {
      return { ok: false, status: 504, error: 'Debug storage request timed out.' };
    }
    daysScanned.push(day);
    let pageToken: string | undefined;
    let pages = 0;

    do {
      const params: Record<string, string> = {
        prefix: `captures/${day}/`,
        maxResults: '500',
        fields: 'items(name,size,timeCreated,contentType),nextPageToken',
      };
      if (pageToken) params.pageToken = pageToken;

      const listRes = await gcsList(bucket, token, params, opts.signal);
      if (!listRes.ok) return listRes;

      for (const item of listRes.data.items ?? []) {
        if (!item.name) continue;
        const m = CAPTURE_OBJECT_RE.exec(item.name);
        if (!m) continue;
        const [, itemDay, id, fileName, ext] = m;
        const key = `${itemDay}/${id}`;
        const created = item.timeCreated || '';
        let entry = byKey.get(key);
        if (!entry) {
          entry = {
            day: itemDay,
            id,
            createdAt: created,
            hasResult: false,
            hasFrame: false,
            frameExt: null,
            frameBytes: null,
          };
          byKey.set(key, entry);
        }
        if (created && (!entry.createdAt || created > entry.createdAt)) {
          entry.createdAt = created;
        }
        if (fileName === 'result.json') {
          entry.hasResult = true;
        } else if (ext) {
          entry.hasFrame = true;
          entry.frameExt = ext;
          entry.frameBytes = Number(item.size) || null;
        }
      }

      pageToken = listRes.data.nextPageToken;
      pages++;
    } while (pageToken && pages < 4 && !opts.signal?.aborted);

    if (byKey.size >= limit && !opts.day) {
      break;
    }
  }

  const sorted = Array.from(byKey.values())
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
    .slice(0, limit);

  if (includeResults) {
    // Bounded parallel fetch of result.json objects (6 at a time)
    const batchSize = 6;
    for (let i = 0; i < sorted.length; i += batchSize) {
      if (opts.signal?.aborted) {
        logger.warn('vision_debug_recent_results_aborted', {
          fetched: i,
          total: sorted.length,
        });
        break;
      }
      const slice = sorted.slice(i, i + batchSize);
      await Promise.all(
        slice.map(async (entry) => {
          if (!entry.hasResult) {
            entry.result = null;
            return;
          }
          const dl = await gcsDownload(
            bucket,
            `captures/${entry.day}/${entry.id}/result.json`,
            token,
            opts.signal
          );
          if (dl.ok) {
            try {
              entry.result = JSON.parse(dl.bytes.toString('utf8')) as Record<string, unknown>;
            } catch (parseErr) {
              entry.result = null;
              logger.warn('vision_debug_result_parse_failed', {
                day: entry.day,
                id: entry.id,
                error: parseErr instanceof Error ? parseErr.message : String(parseErr),
              });
            }
          } else {
            entry.result = null;
            logger.warn('vision_debug_result_download_failed', {
              day: entry.day,
              id: entry.id,
              status: dl.status,
              error: dl.error,
            });
          }
        })
      );
    }
  }

  return { ok: true, bucket, daysScanned, captures: sorted };
}

export async function readDebugCaptureResult(
  day: string,
  id: string,
  signal?: AbortSignal
): Promise<
  | { ok: true; day: string; id: string; result: Record<string, unknown> }
  | { ok: false; status: number; error: string }
> {
  if (!isValidCaptureDay(day) || !isValidCaptureId(id)) {
    return { ok: false, status: 400, error: 'Invalid day (YYYY-MM-DD) or id parameter.' };
  }
  const bucket = getActiveDebugBucket();
  if (!bucket) return { ok: false, status: 503, error: 'Debug bucket not configured.' };
  const token = await getGcpAccessToken(2000, signal);
  if (!token) return { ok: false, status: 503, error: 'GCP metadata access token unavailable.' };

  const dl = await gcsDownload(bucket, `captures/${day}/${id}/result.json`, token, signal);
  if (!dl.ok) return dl;
  try {
    const parsed = JSON.parse(dl.bytes.toString('utf8')) as Record<string, unknown>;
    return { ok: true, day, id, result: parsed };
  } catch {
    return { ok: false, status: 502, error: 'Stored result.json is not valid JSON.' };
  }
}

export async function readDebugCaptureFrame(
  day: string,
  id: string,
  signal?: AbortSignal
): Promise<
  | { ok: true; bytes: Buffer; contentType: string; ext: string }
  | { ok: false; status: number; error: string }
> {
  if (!isValidCaptureDay(day) || !isValidCaptureId(id)) {
    return { ok: false, status: 400, error: 'Invalid day (YYYY-MM-DD) or id parameter.' };
  }
  const bucket = getActiveDebugBucket();
  if (!bucket) return { ok: false, status: 503, error: 'Debug bucket not configured.' };
  const token = await getGcpAccessToken(2000, signal);
  if (!token) return { ok: false, status: 503, error: 'GCP metadata access token unavailable.' };

  // Find the exact frame.<ext> file under captures/<day>/<id>/
  const listRes = await gcsList(
    bucket,
    token,
    {
      prefix: `captures/${day}/${id}/frame.`,
      maxResults: '5',
      fields: 'items(name,contentType)',
    },
    signal
  );
  if (!listRes.ok) return listRes;

  const frameObj = (listRes.data.items ?? []).find(
    (item) => item.name && CAPTURE_OBJECT_RE.test(item.name)
  );
  if (!frameObj?.name) {
    return { ok: false, status: 404, error: 'Capture frame image not found.' };
  }

  const extMatch = /\.([a-z]+)$/.exec(frameObj.name);
  const ext = extMatch ? extMatch[1] : 'jpg';
  const dl = await gcsDownload(bucket, frameObj.name, token, signal);
  if (!dl.ok) return dl;

  const fallbackMime =
    ext === 'png' ? 'image/png' : ext === 'webp' ? 'image/webp' : 'image/jpeg';
  const detectedMime = detectImageMimeFromBytes(dl.bytes);
  const headerMime = dl.contentType.split(';')[0].trim().toLowerCase();
  const safeContentType = detectedMime
    ? detectedMime
    : ALLOWED_FRAME_MIMES.has(headerMime)
      ? headerMime
      : fallbackMime;

  return {
    ok: true,
    bytes: dl.bytes,
    contentType: safeContentType,
    ext,
  };
}
