import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  USER_PREFERENCES_STORAGE_KEY,
  loadUserPreferences,
  saveUserPreferences,
} from '../persistence.ts';

describe('user preferences', () => {
  let store: Map<string, string>;
  beforeEach(() => {
    store = new Map();
    vi.stubGlobal('window', {
      localStorage: {
        getItem: (k: string) => store.get(k) ?? null,
        setItem: (k: string, v: string) => void store.set(k, v),
      },
    });
  });
  afterEach(() => vi.unstubAllGlobals());

  it('round-trips and merges patches', () => {
    const { audio, maia } = loadUserPreferences();
    saveUserPreferences({ audio: { ...audio, muted: true, volume: 0.4 } });
    saveUserPreferences({ maia: { ...maia, maiaElo: 1700 } });
    saveUserPreferences({ repeatIntervalMs: 0, wakeLockEnabled: false, platformId: 'lichess' });
    expect(loadUserPreferences()).toMatchObject({
      audio: { muted: true, volume: 0.4, speechEnabled: true },
      maia: { maiaElo: 1700 },
      repeatIntervalMs: 0,
      wakeLockEnabled: false,
      platformId: 'lichess',
    });
  });

  it('ignores bad values field by field', () => {
    store.set(
      USER_PREFERENCES_STORAGE_KEY,
      JSON.stringify({ audio: { volume: 99, muted: true }, maia: null, repeatIntervalMs: 'x' })
    );
    expect(loadUserPreferences()).toMatchObject({
      audio: { volume: 0.9, muted: true },
      maia: { maiaElo: 1000 },
      repeatIntervalMs: 10_000,
    });
    store.set(USER_PREFERENCES_STORAGE_KEY, '{broken');
    expect(loadUserPreferences().platformId).toBe('maia3');
  });
});
