import { getApp, getApps, initializeApp, type FirebaseOptions } from 'firebase/app';
import {
  ReCaptchaEnterpriseProvider,
  getToken,
  initializeAppCheck,
  type AppCheck,
} from 'firebase/app-check';

const DEFAULT_TOKEN_TIMEOUT_MS = 3000;

interface FirebaseEnvConfig {
  firebaseOptions: FirebaseOptions;
  recaptchaKey: string;
  debugToken?: string;
}

let cachedAppCheck: AppCheck | null = null;
let initAttempted = false;

function readEnvString(key: string): string | undefined {
  const env = (import.meta as { env?: Record<string, unknown> }).env;
  const raw = env?.[key];
  if (typeof raw !== 'string') return undefined;
  const trimmed = raw.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function readFirebaseAppCheckEnv(): FirebaseEnvConfig | null {
  const recaptchaKey = readEnvString('VITE_FIREBASE_APPCHECK_RECAPTCHA_KEY');
  const apiKey = readEnvString('VITE_FIREBASE_API_KEY');
  const authDomain = readEnvString('VITE_FIREBASE_AUTH_DOMAIN');
  const projectId = readEnvString('VITE_FIREBASE_PROJECT_ID');
  const appId = readEnvString('VITE_FIREBASE_APP_ID');
  const debugToken = readEnvString('VITE_FIREBASE_APPCHECK_DEBUG_TOKEN');

  if (!recaptchaKey || !apiKey || !projectId || !appId) {
    return null;
  }

  return {
    firebaseOptions: {
      apiKey,
      authDomain,
      projectId,
      appId,
    },
    recaptchaKey,
    debugToken,
  };
}

/** Returns true when running in a browser environment with Firebase App Check env vars configured. */
export function isAppCheckConfigured(): boolean {
  if (typeof window === 'undefined') return false;
  return readFirebaseAppCheckEnv() !== null;
}

function ensureAppCheckInitialized(): AppCheck | null {
  if (cachedAppCheck) return cachedAppCheck;
  if (initAttempted) return null;
  if (typeof window === 'undefined') return null;

  const envConfig = readFirebaseAppCheckEnv();
  if (!envConfig) return null;

  initAttempted = true;
  try {
    if (envConfig.debugToken) {
      const target = (typeof self !== 'undefined' ? self : globalThis) as unknown as {
        FIREBASE_APPCHECK_DEBUG_TOKEN?: boolean | string;
      };
      target.FIREBASE_APPCHECK_DEBUG_TOKEN =
        envConfig.debugToken.toLowerCase() === 'true' ? true : envConfig.debugToken;
    }

    const app = getApps().length > 0 ? getApp() : initializeApp(envConfig.firebaseOptions);
    cachedAppCheck = initializeAppCheck(app, {
      provider: new ReCaptchaEnterpriseProvider(envConfig.recaptchaKey),
      isTokenAutoRefreshEnabled: true,
    });
    return cachedAppCheck;
  } catch {
    cachedAppCheck = null;
    return null;
  }
}

/**
 * Lazily initializes Firebase App + App Check in browser environments when configured,
 * and resolves `{ 'X-Firebase-AppCheck': token }`.
 *
 * Gracefully returns `{}` when unconfigured, in non-browser/test environments, or if
 * token retrieval times out or fails so callers and tests never hang.
 */
export async function getAppCheckTokenHeader(
  timeoutMs = DEFAULT_TOKEN_TIMEOUT_MS
): Promise<Record<string, string>> {
  const appCheck = ensureAppCheckInitialized();
  if (!appCheck) {
    return {};
  }

  let timeoutId: ReturnType<typeof setTimeout> | undefined;
  try {
    const tokenPromise = getToken(appCheck, false).catch(() => null);
    const result = await Promise.race([
      tokenPromise,
      new Promise<null>((resolve) => {
        timeoutId = setTimeout(() => resolve(null), Math.max(50, timeoutMs));
      }),
    ]);

    if (result && typeof result.token === 'string' && result.token.length > 0) {
      return { 'X-Firebase-AppCheck': result.token };
    }
    return {};
  } catch {
    return {};
  } finally {
    if (timeoutId !== undefined) {
      clearTimeout(timeoutId);
    }
  }
}

/** Reset cached singleton state (intended for unit tests). */
export function resetAppCheckClientForTests(): void {
  cachedAppCheck = null;
  initAttempted = false;
}
