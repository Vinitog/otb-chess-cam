import * as logger from 'firebase-functions/logger';

const DEFAULT_DEBUG_BUCKET = 'otb-chess-cam-vision-debug';
const METADATA_TOKEN_URL =
  'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token';

let cachedToken: { accessToken: string; expiresAtMs: number } | null = null;

async function getGcpAccessToken(): Promise<string | null> {
  const now = Date.now();
  if (cachedToken && cachedToken.expiresAtMs > now + 60_000) {
    return cachedToken.accessToken;
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 2500);
  try {
    const resp = await fetch(METADATA_TOKEN_URL, {
      signal: controller.signal,
      headers: { 'Metadata-Flavor': 'Google' },
    });
    if (!resp.ok) return null;
    const data = (await resp.json()) as { access_token?: string; expires_in?: number };
    if (!data.access_token) return null;
    cachedToken = {
      accessToken: data.access_token,
      expiresAtMs: now + (Number(data.expires_in) || 300) * 1000,
    };
    return cachedToken.accessToken;
  } catch {
    return null;
  } finally {
    clearTimeout(timeout);
  }
}

async function uploadToGcs(
  bucket: string,
  objectPath: string,
  contentType: string,
  body: Buffer | string,
  accessToken: string
): Promise<boolean> {
  const url = `https://storage.googleapis.com/upload/storage/v1/b/${encodeURIComponent(
    bucket
  )}/o?uploadType=media&name=${encodeURIComponent(objectPath)}`;

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 5000);
  try {
    const resp = await fetch(url, {
      method: 'POST',
      signal: controller.signal,
      headers: {
        Authorization: `Bearer ${accessToken}`,
        'Content-Type': contentType,
      },
      body: typeof body === 'string' ? body : new Uint8Array(body),
    });
    return resp.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timeout);
  }
}

function decodeDataUrl(dataUrl: string): { mime: string; ext: string; bytes: Buffer } | null {
  const match = /^data:(image\/(jpeg|png|webp));base64,(.+)$/.exec(dataUrl);
  if (!match) return null;
  const mime = match[1];
  const ext = match[2] === 'jpeg' ? 'jpg' : match[2];
  return {
    mime,
    ext,
    bytes: Buffer.from(match[3], 'base64'),
  };
}

export interface DebugCapturePayload {
  requestId: string;
  imageDataUrl: string;
  metadata: Record<string, unknown>;
}

/**
 * Save captured camera frame + full model outputs to private Cloud Storage bucket
 * under `captures/YYYY-MM-DD/<requestId>/frame.<ext>` and `result.json`.
 * Never throws or blocks user response if storage is unavailable (e.g. local emulator).
 */
export async function saveDebugCapture(capture: DebugCapturePayload): Promise<string | null> {
  if (process.env.VISION_DEBUG_SAVE === 'false') return null;
  const bucket = (process.env.VISION_DEBUG_BUCKET || DEFAULT_DEBUG_BUCKET).trim();
  if (!bucket) return null;

  try {
    const token = await getGcpAccessToken();
    if (!token) return null;

    const decoded = decodeDataUrl(capture.imageDataUrl);
    if (!decoded) return null;

    const day = new Date().toISOString().slice(0, 10);
    const prefix = `captures/${day}/${capture.requestId}`;
    const imgPath = `${prefix}/frame.${decoded.ext}`;
    const metaPath = `${prefix}/result.json`;

    const jsonBody = JSON.stringify(
      {
        savedAt: new Date().toISOString(),
        imageObject: `gs://${bucket}/${imgPath}`,
        ...capture.metadata,
      },
      null,
      2
    );

    const [imgOk, metaOk] = await Promise.all([
      uploadToGcs(bucket, imgPath, decoded.mime, decoded.bytes, token),
      uploadToGcs(bucket, metaPath, 'application/json', jsonBody, token),
    ]);

    if (imgOk && metaOk) {
      return `gs://${bucket}/${prefix}/`;
    }
    logger.warn('vision_debug_capture_partial', {
      requestId: capture.requestId,
      imgOk,
      metaOk,
      bucket,
    });
    return null;
  } catch (err) {
    logger.warn('vision_debug_capture_failed', {
      requestId: capture.requestId,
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

async function gcsList(
  bucket: string,
  accessToken: string,
  params: Record<string, string>
): Promise<{ ok: true; data: GcsListResponse } | { ok: false; status: number; error: string }> {
  const qs = new URLSearchParams(params);
  const url = `https://storage.googleapis.com/storage/v1/b/${encodeURIComponent(bucket)}/o?${qs.toString()}`;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const resp = await fetch(url, {
      method: 'GET',
      signal: controller.signal,
      headers: { Authorization: `Bearer ${accessToken}` },
    });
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
    return {
      ok: false,
      status: 502,
      error: err instanceof Error ? err.message : 'GCS list request failed.',
    };
  } finally {
    clearTimeout(timeout);
  }
}

async function gcsDownload(
  bucket: string,
  objectPath: string,
  accessToken: string
): Promise<
  | { ok: true; bytes: Buffer; contentType: string }
  | { ok: false; status: number; error: string }
> {
  const url = `https://storage.googleapis.com/storage/v1/b/${encodeURIComponent(
    bucket
  )}/o/${encodeURIComponent(objectPath)}?alt=media`;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const resp = await fetch(url, {
      method: 'GET',
      signal: controller.signal,
      headers: { Authorization: `Bearer ${accessToken}` },
    });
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
    return {
      ok: false,
      status: 502,
      error: err instanceof Error ? err.message : 'GCS download request failed.',
    };
  } finally {
    clearTimeout(timeout);
  }
}

export async function listDebugCaptureDays(
  limitDays = 30
): Promise<{ ok: true; days: string[] } | { ok: false; status: number; error: string }> {
  const bucket = getActiveDebugBucket();
  if (!bucket) return { ok: false, status: 503, error: 'Debug bucket not configured.' };
  const token = await getGcpAccessToken();
  if (!token) return { ok: false, status: 503, error: 'GCP metadata access token unavailable.' };

  const res = await gcsList(bucket, token, {
    prefix: 'captures/',
    delimiter: '/',
    fields: 'prefixes',
  });
  if (!res.ok) return res;

  const days = (res.data.prefixes ?? [])
    .map((p) => {
      const m = /^captures\/(\d{4}-\d{2}-\d{2})\/$/.exec(p);
      return m ? m[1] : null;
    })
    .filter((d): d is string => d !== null)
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
}): Promise<
  | { ok: true; bucket: string; daysScanned: string[]; captures: DebugCaptureSummary[] }
  | { ok: false; status: number; error: string }
> {
  const bucket = getActiveDebugBucket();
  if (!bucket) return { ok: false, status: 503, error: 'Debug bucket not configured.' };
  const token = await getGcpAccessToken();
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
    const daysRes = await listDebugCaptureDays(7);
    if (!daysRes.ok) return daysRes;
    targetDays = daysRes.days;
  }

  const byKey = new Map<string, DebugCaptureSummary>();
  const daysScanned: string[] = [];

  for (const day of targetDays) {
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

      const listRes = await gcsList(bucket, token, params);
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
    } while (pageToken && pages < 4);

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
            token
          );
          if (dl.ok) {
            try {
              entry.result = JSON.parse(dl.bytes.toString('utf8')) as Record<string, unknown>;
            } catch {
              entry.result = null;
            }
          } else {
            entry.result = null;
          }
        })
      );
    }
  }

  return { ok: true, bucket, daysScanned, captures: sorted };
}

export async function readDebugCaptureResult(
  day: string,
  id: string
): Promise<
  | { ok: true; day: string; id: string; result: Record<string, unknown> }
  | { ok: false; status: number; error: string }
> {
  if (!isValidCaptureDay(day) || !isValidCaptureId(id)) {
    return { ok: false, status: 400, error: 'Invalid day (YYYY-MM-DD) or id parameter.' };
  }
  const bucket = getActiveDebugBucket();
  if (!bucket) return { ok: false, status: 503, error: 'Debug bucket not configured.' };
  const token = await getGcpAccessToken();
  if (!token) return { ok: false, status: 503, error: 'GCP metadata access token unavailable.' };

  const dl = await gcsDownload(bucket, `captures/${day}/${id}/result.json`, token);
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
  id: string
): Promise<
  | { ok: true; bytes: Buffer; contentType: string; ext: string }
  | { ok: false; status: number; error: string }
> {
  if (!isValidCaptureDay(day) || !isValidCaptureId(id)) {
    return { ok: false, status: 400, error: 'Invalid day (YYYY-MM-DD) or id parameter.' };
  }
  const bucket = getActiveDebugBucket();
  if (!bucket) return { ok: false, status: 503, error: 'Debug bucket not configured.' };
  const token = await getGcpAccessToken();
  if (!token) return { ok: false, status: 503, error: 'GCP metadata access token unavailable.' };

  // Find the exact frame.<ext> file under captures/<day>/<id>/
  const listRes = await gcsList(bucket, token, {
    prefix: `captures/${day}/${id}/frame.`,
    maxResults: '5',
    fields: 'items(name,contentType)',
  });
  if (!listRes.ok) return listRes;

  const frameObj = (listRes.data.items ?? []).find(
    (item) => item.name && CAPTURE_OBJECT_RE.test(item.name)
  );
  if (!frameObj?.name) {
    return { ok: false, status: 404, error: 'Capture frame image not found.' };
  }

  const extMatch = /\.([a-z]+)$/.exec(frameObj.name);
  const ext = extMatch ? extMatch[1] : 'jpg';
  const dl = await gcsDownload(bucket, frameObj.name, token);
  if (!dl.ok) return dl;

  const fallbackMime =
    ext === 'png' ? 'image/png' : ext === 'webp' ? 'image/webp' : 'image/jpeg';
  return {
    ok: true,
    bytes: dl.bytes,
    contentType: dl.contentType.startsWith('image/') ? dl.contentType : fallbackMime,
    ext,
  };
}
