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
