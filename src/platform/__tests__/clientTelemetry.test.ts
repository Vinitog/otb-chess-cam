import { describe, expect, it, vi } from 'vitest';
import { formatRelease, readCommit } from '../../../scripts/app-release.ts';
import { APP_RELEASE, ClientTelemetry, VisionLatencyTracker } from '../clientTelemetry.ts';

describe('VisionLatencyTracker', () => {
  it('computes p50, p95, max, avg latencies and hydrogen escalation ratio', () => {
    const tracker = new VisionLatencyTracker();
    const samples = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
    for (let i = 0; i < samples.length; i++) {
      tracker.recordFrame(samples[i], {
        engineId: 'hybrid-neural',
        isHandPresent: i < 2,
      });
    }
    tracker.recordLocalMove();
    tracker.recordLocalMove();
    tracker.recordLocalMove();
    tracker.recordHydrogenCall();

    const summary = tracker.snapshotAndReset(Date.now() + 30_000);
    expect(summary).not.toBeNull();
    expect(summary!.engineId).toBe('hybrid-neural');
    expect(summary!.frameCount).toBe(10);
    expect(summary!.handFrames).toBe(2);
    expect(summary!.avgMs).toBe(55);
    expect(summary!.p50Ms).toBe(50);
    expect(summary!.p95Ms).toBe(90);
    expect(summary!.maxMs).toBe(100);
    expect(summary!.localMoves).toBe(3);
    expect(summary!.hydrogenCalls).toBe(1);
    expect(summary!.hydrogenRatio).toBe(0.25);

    // Subsequent empty snapshot returns null
    expect(tracker.snapshotAndReset()).toBeNull();
  });

  it('tracks total frameCount accurately past 600-sample reservoir cap', () => {
    const tracker = new VisionLatencyTracker();
    for (let i = 0; i < 750; i++) {
      tracker.recordFrame(20, { engineId: 'hybrid-neural', isHandPresent: i < 650 });
    }
    const summary = tracker.snapshotAndReset(Date.now() + 30_000);
    expect(summary).not.toBeNull();
    expect(summary!.frameCount).toBe(750);
    expect(summary!.handFrames).toBe(650);
    expect(summary!.frameCount).toBeGreaterThanOrEqual(summary!.handFrames);
  });
});

describe('app release', () => {
  const sha = '69a6f8c1d2e3f405162738495a6b7c8d9e0f1a2b';

  it('identifies the commit and stays within the 32 characters clientLog keeps', () => {
    expect(formatRelease('0.1.0', { sha, dirty: false })).toBe('0.1.0+69a6f8c1d2e3');
    const dirty = formatRelease('10.20.30', { sha, dirty: true });
    expect(dirty).toBe('10.20.30+69a6f8c1d2e3-dirty');
    expect(dirty.length).toBeLessThanOrEqual(32);
  });

  it('falls back to a local release when there is no usable commit', () => {
    expect(formatRelease('0.1.0', null)).toBe('0.1.0+local');
    expect(formatRelease('0.1.0', { sha: 'not-a-sha', dirty: false })).toBe('0.1.0+local');
    expect(readCommit('/nonexistent-dir', {})).toBeNull();
  });

  it('prefers the commit supplied by CI', () => {
    expect(readCommit('/nonexistent-dir', { APP_COMMIT_SHA: sha })).toEqual({ sha, dirty: false });
  });

  it('sends the build release with every batch by default', async () => {
    const fetchMock = vi.fn(async () => new Response('{}', { status: 200 }));
    const telemetry = new ClientTelemetry({
      fetchImpl: fetchMock as unknown as typeof fetch,
      getAuthHeaders: async () => ({}),
    });
    telemetry.record('tts_test', { outcome: 'started' });
    await telemetry.flush();
    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(APP_RELEASE).toMatch(/^\d+\.\d+\.\d+\+local$/);
    expect(JSON.parse(String(init.body)).appVersion).toBe(APP_RELEASE);
  });
});

describe('ClientTelemetry', () => {
  it('batches, deduplicates, and flushes events with App Check headers', async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ ok: true }), { status: 200 }));
    const telemetry = new ClientTelemetry({
      endpoint: '/api/client-log',
      fetchImpl: fetchMock as unknown as typeof fetch,
      getAuthHeaders: async () => ({ 'X-Firebase-AppCheck': 'test-token' }),
    });

    telemetry.record('tts_error', { error: 'synthesis-failed', voiceCount: 3 }, {
      severity: 'error',
      dedupeKey: 'tts:synthesis-failed',
    });
    // Duplicate within dedupe window should be dropped
    telemetry.record('tts_error', { error: 'synthesis-failed', voiceCount: 3 }, {
      severity: 'error',
      dedupeKey: 'tts:synthesis-failed',
    });
    telemetry.record('hydrogen_call', { mode: 'disambiguate', triggerReason: 'your_turn_uncertain', latencyMs: 1420 });

    expect(telemetry.getQueueLength()).toBe(2);
    const ok = await telemetry.flush();
    expect(ok).toBe(true);
    expect(telemetry.getQueueLength()).toBe(0);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('/api/client-log');
    expect((init.headers as Record<string, string>)['X-Firebase-AppCheck']).toBe('test-token');
    const body = JSON.parse(String(init.body));
    expect(body.events).toHaveLength(2);
    expect(body.events[0].type).toBe('tts_error');
    expect(body.events[1].type).toBe('hydrogen_call');

    telemetry.dispose();
  });

  it('invokes fetch synchronously on keepalive flush using cached auth headers', async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ ok: true }), { status: 200 }));
    let authCalls = 0;
    const telemetry = new ClientTelemetry({
      endpoint: '/api/client-log',
      fetchImpl: fetchMock as unknown as typeof fetch,
      getAuthHeaders: async () => {
        authCalls += 1;
        return { 'X-Firebase-AppCheck': 'cached-token' };
      },
    });

    // Warm auth cache via normal flush
    telemetry.record('tts_test', { outcome: 'started' });
    await telemetry.flush();
    expect(authCalls).toBe(1);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Keepalive flush must call fetch synchronously without awaiting getAuthHeaders again
    telemetry.record('vision_metrics', { p50Ms: 25, localMoves: 2, hydrogenCalls: 0 });
    const promise = telemetry.flush({ keepalive: true });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(authCalls).toBe(1);
    await promise;

    const [, init] = fetchMock.mock.calls[1] as unknown as [string, RequestInit];
    expect(init.keepalive).toBe(true);
    expect((init.headers as Record<string, string>)['X-Firebase-AppCheck']).toBe('cached-token');

    telemetry.dispose();
  });

  it('skips network fetch in Node/test environment when no custom fetchImpl is provided', async () => {
    const globalFetchSpy = vi.spyOn(globalThis, 'fetch');
    const telemetry = new ClientTelemetry({ endpoint: '/api/client-log' });
    telemetry.record('tts_test', { outcome: 'started' });
    const ok = await telemetry.flush();
    expect(ok).toBe(false);
    expect(globalFetchSpy).not.toHaveBeenCalled();
    expect(telemetry.getQueueLength()).toBe(0);
    globalFetchSpy.mockRestore();
    telemetry.dispose();
  });
});
