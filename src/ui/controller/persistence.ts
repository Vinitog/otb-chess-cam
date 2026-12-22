/**
 * localStorage persistence for AI-vision settings and the shadow / invocation logs.
 * Moved verbatim out of useOtbGameController.ts (ADR-001).
 */
import {
  DEFAULT_AI_VISION_SETTINGS,
  type AiVisionSettings,
  type ShadowComparisonLogEntry,
} from '../../cv/index.ts';
import { DEFAULT_AUDIO_SETTINGS, type AudioFeedbackSettings } from '../../audio/index.ts';
import { DEFAULT_MAIA3_TEMPERATURE } from '../../platform/maia3.ts';
import type { Maia3UiSettings, PlatformId, VisionInvocationLogEntry } from './types.ts';

export const AI_VISION_SETTINGS_STORAGE_KEY = 'otb_ai_vision_settings_v2';
export const AI_SHADOW_LOG_STORAGE_KEY = 'otb_ai_shadow_log_v1';
export const AI_INVOCATION_LOG_STORAGE_KEY = 'otb_vision_invocation_log_v1';
export const MAX_SHADOW_LOG_ENTRIES = 50;
export const MAX_INVOCATION_LOG_ENTRIES = 60;

export function loadSavedAiVisionSettings(): AiVisionSettings {
  if (typeof window === 'undefined') {
    return { ...DEFAULT_AI_VISION_SETTINGS };
  }
  try {
    const raw = window.localStorage?.getItem(AI_VISION_SETTINGS_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_AI_VISION_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<AiVisionSettings>;
    return {
      model: DEFAULT_AI_VISION_SETTINGS.model,
      autoEscalateOnUncertain:
        typeof parsed.autoEscalateOnUncertain === 'boolean'
          ? parsed.autoEscalateOnUncertain
          : DEFAULT_AI_VISION_SETTINGS.autoEscalateOnUncertain,
      shadowCompareEnabled: false,
      shadowModel: DEFAULT_AI_VISION_SETTINGS.shadowModel,
      periodicIntervalSec: 0,
      onlyWhenChangedOrUncertain:
        typeof parsed.onlyWhenChangedOrUncertain === 'boolean'
          ? parsed.onlyWhenChangedOrUncertain
          : DEFAULT_AI_VISION_SETTINGS.onlyWhenChangedOrUncertain,
      autoRefineCorners:
        typeof parsed.autoRefineCorners === 'boolean'
          ? parsed.autoRefineCorners
          : DEFAULT_AI_VISION_SETTINGS.autoRefineCorners,
    };
  } catch {
    return { ...DEFAULT_AI_VISION_SETTINGS };
  }
}

export function loadSavedShadowLog(): ShadowComparisonLogEntry[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage?.getItem(AI_SHADOW_LOG_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as ShadowComparisonLogEntry[]).slice(-MAX_SHADOW_LOG_ENTRIES) : [];
  } catch {
    return [];
  }
}

export function loadSavedInvocationLog(): VisionInvocationLogEntry[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage?.getItem(AI_INVOCATION_LOG_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed)
      ? (parsed as VisionInvocationLogEntry[]).slice(-MAX_INVOCATION_LOG_ENTRIES)
      : [];
  } catch {
    return [];
  }
}

export const USER_PREFERENCES_STORAGE_KEY = 'overboard_preferences_v1';

/** Everything the player can set that should still be there after a reload. */
export interface UserPreferences {
  audio: AudioFeedbackSettings;
  maia: Maia3UiSettings;
  repeatIntervalMs: number;
  wakeLockEnabled: boolean;
  platformId: PlatformId;
}

function readStoredPreferences(): Record<string, unknown> {
  if (typeof window === 'undefined') return {};
  try {
    const parsed: unknown = JSON.parse(
      window.localStorage?.getItem(USER_PREFERENCES_STORAGE_KEY) ?? '{}'
    );
    return typeof parsed === 'object' && parsed !== null ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null;
const boolOr = (v: unknown, fallback: boolean) => (typeof v === 'boolean' ? v : fallback);
const numberInRange = (v: unknown, min: number, max: number, fallback: number) =>
  typeof v === 'number' && v >= min && v <= max ? v : fallback;

/** Load saved preferences, falling back field by field so one bad value never loses the rest. */
export function loadUserPreferences(): UserPreferences {
  const raw = readStoredPreferences();
  const audio = isRecord(raw.audio) ? raw.audio : {};
  const maia = isRecord(raw.maia) ? raw.maia : {};
  const d = DEFAULT_AUDIO_SETTINGS;
  return {
    audio: {
      muted: boolOr(audio.muted, d.muted),
      chimesEnabled: boolOr(audio.chimesEnabled, d.chimesEnabled),
      speechEnabled: boolOr(audio.speechEnabled, d.speechEnabled),
      verbosity:
        audio.verbosity === 'guided' || audio.verbosity === 'concise'
          ? audio.verbosity
          : d.verbosity,
      speechRate: numberInRange(audio.speechRate, 0.8, 1.4, d.speechRate),
      volume: numberInRange(audio.volume, 0, 1, d.volume),
    },
    maia: {
      maiaElo: numberInRange(maia.maiaElo, 600, 2600, 1000),
      playerElo: numberInRange(maia.playerElo, 600, 2600, 1000),
      temperature: DEFAULT_MAIA3_TEMPERATURE,
    },
    repeatIntervalMs:
      raw.repeatIntervalMs === 0 ? 0 : numberInRange(raw.repeatIntervalMs, 5000, 30_000, 10_000),
    wakeLockEnabled: boolOr(raw.wakeLockEnabled, true),
    platformId: raw.platformId === 'lichess' ? 'lichess' : 'maia3',
  };
}

export function saveUserPreferences(patch: Partial<UserPreferences>): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage?.setItem(
      USER_PREFERENCES_STORAGE_KEY,
      JSON.stringify({ ...readStoredPreferences(), ...patch })
    );
  } catch {
    // Private mode / quota: the setting still applies for this session
  }
}
