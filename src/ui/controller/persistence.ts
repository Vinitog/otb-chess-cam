/**
 * localStorage persistence for AI-vision settings and the shadow / invocation logs.
 * Moved verbatim out of useOtbGameController.ts (ADR-001).
 */
import {
  ALLOWED_VLM_MODEL_IDS,
  DEFAULT_AI_VISION_SETTINGS,
  type AiVisionSettings,
  type ShadowComparisonLogEntry,
  type VlmModelId,
} from '../../cv/index.ts';
import type { VisionInvocationLogEntry } from './types.ts';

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
    const model: VlmModelId =
      typeof parsed.model === 'string' && ALLOWED_VLM_MODEL_IDS.has(parsed.model)
        ? (parsed.model as VlmModelId)
        : DEFAULT_AI_VISION_SETTINGS.model;
    const shadowModel: VlmModelId =
      typeof parsed.shadowModel === 'string' && ALLOWED_VLM_MODEL_IDS.has(parsed.shadowModel)
        ? (parsed.shadowModel as VlmModelId)
        : DEFAULT_AI_VISION_SETTINGS.shadowModel;
    return {
      model,
      autoEscalateOnUncertain:
        typeof parsed.autoEscalateOnUncertain === 'boolean'
          ? parsed.autoEscalateOnUncertain
          : DEFAULT_AI_VISION_SETTINGS.autoEscalateOnUncertain,
      shadowCompareEnabled:
        typeof parsed.shadowCompareEnabled === 'boolean'
          ? parsed.shadowCompareEnabled
          : DEFAULT_AI_VISION_SETTINGS.shadowCompareEnabled,
      shadowModel,
      periodicIntervalSec:
        parsed.periodicIntervalSec === 0 ||
        parsed.periodicIntervalSec === 30 ||
        parsed.periodicIntervalSec === 60 ||
        parsed.periodicIntervalSec === 120
          ? parsed.periodicIntervalSec
          : DEFAULT_AI_VISION_SETTINGS.periodicIntervalSec,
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
