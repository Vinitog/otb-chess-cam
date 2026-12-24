import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('react', () => ({
  useRef: <T,>(init: T) => ({ current: init }),
  useState: <T,>(init: T | (() => T)) => [
    typeof init === 'function' ? (init as () => T)() : init,
    vi.fn(),
  ],
  useCallback: <T,>(fn: T) => fn,
  useMemo: <T,>(fn: () => T) => fn(),
}));

import { requestVisionProxy } from '../../../cv/index.ts';
import type { BoardCorners } from '../../../types/index.ts';
import { STARTING_FEN } from '../../../core/legalMoveTracker.ts';
import { buildBeforeAfterPhotos, buildFullBoardPhotos, rememberFullFrame } from '../cloudPhotos.ts';
import { createControllerCtx } from '../context.ts';
import { useControllerStore } from '../useControllerStore.ts';

const CORNERS: BoardCorners = [
  [0.2, 0.3],
  [0.8, 0.3],
  [0.95, 0.7],
  [0.05, 0.7],
];

/** A canvas that remembers which picture (by id) was drawn on it, and which words. */
interface FakeCanvas {
  width: number;
  height: number;
  pictures: string[];
  words: string[];
}
let created: FakeCanvas[] = [];

function fakeCanvas(): FakeCanvas {
  const c: FakeCanvas & Record<string, unknown> = { width: 0, height: 0, pictures: [], words: [] };
  const special: Record<string, unknown> = {
    drawImage: (src: { id?: string; pictures?: string[] }) => {
      const drawn = src.id ? [src.id] : (src.pictures ?? []);
      // Drawing a whole video frame covers whatever the reused canvas held before.
      c.pictures = src.id ? drawn : [...c.pictures, ...drawn];
    },
    putImageData: (img: { id?: string }) => {
      c.pictures = [`small:${img.id}`];
    },
    fillText: (text: string) => c.words.push(text),
    measureText: () => ({ width: 10 }),
  };
  const context = new Proxy(special, {
    get: (t, k) => t[k as string] ?? (() => {}),
    set: () => true,
  });
  c.getContext = () => context;
  c.toDataURL = () =>
    JSON.stringify({ w: c.width, h: c.height, pictures: c.pictures, words: c.words });
  created.push(c);
  return c;
}

const read = (dataUrl: string | undefined) =>
  JSON.parse(dataUrl!) as { w: number; h: number; pictures: string[]; words: string[] };

const small = (id: string, width = 405, height = 720) =>
  ({ id, width, height, data: new Uint8ClampedArray(4), colorSpace: 'srgb' }) as unknown as ImageData;
const video = (id: string, videoWidth = 720, videoHeight = 1280) =>
  ({ id, videoWidth, videoHeight }) as unknown as HTMLVideoElement;

describe('cloud photos', () => {
  const origDoc = globalThis.document;
  beforeEach(() => {
    created = [];
    (globalThis as unknown as { document: unknown }).document = { createElement: fakeCanvas };
  });
  afterEach(() => {
    (globalThis as unknown as { document: unknown }).document = origDoc;
  });

  function setup() {
    const store = useControllerStore();
    const ctx = createControllerCtx(store.refs, store.setters);
    const tick = (id: string) => {
      const img = small(id);
      rememberFullFrame(ctx, img, video(id));
      return img;
    };
    return { ctx, tick };
  }

  it('before/after: a labelled pair without per-square labels, and a larger clean pair', () => {
    const { ctx, tick } = setup();
    const before = tick('before');
    const after = tick('after');
    const { fields, note } = buildBeforeAfterPhotos(ctx, before, after, CORNERS);
    expect(note).toBe('photo=full');
    expect(fields).toMatchObject({ labelStyle: 'edge', hasBeforeAfterSplit: true, hasGridOverlay: true });

    const labelled = read(fields.imageBase64);
    expect(labelled.pictures).toEqual(['before', 'after']);
    expect(labelled.words).toEqual(expect.arrayContaining(['a', 'h', '1', '8', 'BEFORE', 'AFTER']));
    expect(labelled.words).not.toContain('e4');

    const clean = read(fields.cleanImageBase64);
    expect(clean.pictures).toEqual(['before', 'after']);
    expect(clean.words).toEqual([]);
    // The small frame would give a panel at most 405 wide.
    expect(clean.w).toBeGreaterThan(600);
  });

  it('never pairs a sharp picture with a blurry one', () => {
    const { ctx, tick } = setup();
    const { fields, note } = buildBeforeAfterPhotos(ctx, small('old'), tick('after'), CORNERS);
    expect(note).toBe('photo=small');
    expect(fields.hasBeforeAfterSplit).toBe(true);
    expect(read(fields.cleanImageBase64).pictures).toEqual(['small:old', 'small:after']);
  });

  it('full-board check: the clean photo leaves the diagram out', () => {
    const { ctx, tick } = setup();
    const { fields } = buildFullBoardPhotos(ctx, STARTING_FEN, tick('live'), CORNERS);
    expect(fields).toMatchObject({ labelStyle: 'edge', hasExpectedDiagram: true });
    expect(read(fields.imageBase64).words).toContain('LIVE CAMERA');
    expect(read(fields.cleanImageBase64)).toMatchObject({ pictures: ['live'], words: [] });
  });

  it('BEFORE and the last two checked pictures stay full size through a long wait, in bounded memory', () => {
    const { ctx, tick } = setup();
    const before = tick('before');
    ctx.referenceFrameImageDataRef.current = before;
    const checked = tick('checked');
    buildBeforeAfterPhotos(ctx, before, checked, CORNERS);
    created = [];
    for (let i = 0; i < 300; i++) {
      const img = tick(`tick${i}`);
      ctx.lastCleanFrameRef.current = { imageData: img, timestamp: i };
    }
    expect(created.length).toBeLessThanOrEqual(8);

    // The answer makes `checked` the new BEFORE; the next check still compares full-size pictures.
    ctx.referenceFrameImageDataRef.current = checked;
    const { fields, note } = buildBeforeAfterPhotos(ctx, checked, tick('next'), CORNERS);
    expect(note).toBe('photo=full');
    expect(read(fields.cleanImageBase64).pictures).toEqual(['checked', 'next']);
  });

  it('the picture the reply guard holds on to stays full size through the long check that follows', () => {
    const { ctx, tick } = setup();
    const before = tick('before');
    ctx.referenceFrameImageDataRef.current = before;
    // The guard keeps the AFTER of the move check while a full-board check runs on a newer frame.
    const guardKept = tick('opponent moved');
    buildBeforeAfterPhotos(ctx, before, guardKept, CORNERS);
    buildFullBoardPhotos(ctx, STARTING_FEN, tick('full board'), CORNERS);
    for (let i = 0; i < 300; i++) {
      ctx.lastCleanFrameRef.current = { imageData: tick(`tick${i}`), timestamp: i };
    }
    ctx.referenceFrameImageDataRef.current = guardKept;
    const { fields, note } = buildBeforeAfterPhotos(ctx, guardKept, tick('Ne4'), CORNERS);
    expect(note).toBe('photo=full');
    expect(read(fields.cleanImageBase64).pictures).toEqual(['opponent moved', 'Ne4']);
  });

  it('a landscape camera needs no second copy: the small frame already is the full picture', () => {
    const { ctx } = setup();
    const img = small('wide', 1280, 720);
    rememberFullFrame(ctx, img, video('wide', 1280, 720));
    expect(ctx.fullFramesRef.current.slots).toHaveLength(0);
    const { fields } = buildFullBoardPhotos(ctx, STARTING_FEN, img, CORNERS);
    expect(fields.cleanImageBase64).toBeDefined();
  });

  it('drops the clean photo when both together would be refused for size', async () => {
    const bodies: Array<Record<string, unknown>> = [];
    const fetchFn = vi.fn(async (_url: unknown, init?: RequestInit) => {
      bodies.push(JSON.parse(String(init?.body)));
      return new Response(JSON.stringify({ ok: true }), {
        headers: { 'Content-Type': 'application/json' },
      });
    });
    const ask = (cleanImageBase64: string) =>
      requestVisionProxy(
        { mode: 'resync', imageBase64: 'x'.repeat(1_000_000), cleanImageBase64, labelStyle: 'edge' },
        { fetchFn: fetchFn as never }
      );
    await ask('y'.repeat(1_000_000));
    await ask('y'.repeat(1_400_000));
    expect(bodies[0].cleanImageBase64).toBeDefined();
    expect(bodies[1].cleanImageBase64).toBeUndefined();
    expect(bodies.every((b) => b.labelStyle === 'edge')).toBe(true);
  });
});
