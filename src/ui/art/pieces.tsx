import { PieceClassIndex, type PieceClassId } from '../../types/index.ts';

/**
 * Overboard's own piece set, on a 100x100 grid.
 *
 * Every piece but the knight is turned on a lathe: only the right half of the profile is written
 * down (x = distance from the centre line) and mirrored, so the pieces are exactly symmetrical and
 * share one plinth. Light comes from the upper left.
 */

type Pt = readonly [number, number];
/** One point is a line, three points are a cubic curve. */
type Seg = readonly [Pt] | readonly [Pt, Pt, Pt];

const n = (v: number) => String(Math.round(v * 100) / 100);

function lathe(start: Pt, segs: readonly Seg[]): string {
  const right = ([x, y]: Pt) => `${n(50 + x)} ${n(y)}`;
  const left = ([x, y]: Pt) => `${n(50 - x)} ${n(y)}`;
  let d = `M${right(start)}`;
  for (const s of segs) {
    d += s.length === 1 ? `L${right(s[0])}` : `C${s.map(right).join(' ')}`;
  }
  for (let i = segs.length - 1; i >= 0; i--) {
    const s = segs[i];
    const prev = i === 0 ? start : segs[i - 1][segs[i - 1].length - 1]!;
    d += s.length === 1 ? `L${left(prev)}` : `C${left(s[1])} ${left(s[0])} ${left(prev)}`;
  }
  return `${d}Z`;
}

/** Collar, waist and plinth shared by the tall pieces; `w` widens it for the heavier ones. */
const foot = (neckY: number, w: number): Seg[] => [
  [[8.5 + w, neckY]],
  [[9.5 + w, 70], [13 + w, 75], [19.5 + w, 78]],
  [[24.5 + w, 80.5], [26 + w, 83], [26 + w, 86]],
  [[28 + w, 87.5]],
  [[29.5 + w, 88.5], [29.5 + w, 92.5], [27.5 + w, 93.5]],
  [[0, 93.5]],
];

type Kind = 'p' | 'n' | 'b' | 'r' | 'q' | 'k';

const BODY: Record<Kind, string> = {
  p: lathe([0, 21], [
    [[9, 21], [15, 27.5], [15, 35.5]],
    [[15, 41.5], [12, 46], [8, 48.5]],
    [[15, 50.5]],
    [[18, 51.5], [18, 56], [15, 57]],
    [[8.5, 58]],
    [[9.5, 67], [12.5, 73], [19, 77]],
    [[23.5, 79.5], [25, 82.5], [25, 86]],
    [[27, 87.5]],
    [[28.5, 88.5], [28.5, 92.5], [26.5, 93.5]],
    [[0, 93.5]],
  ]),
  r: lathe([0, 18], [
    [[6, 18]],
    [[6, 25.5]],
    [[13, 25.5]],
    [[13, 18]],
    [[24, 18]],
    [[24, 32]],
    [[24, 36], [21, 38], [16.5, 41]],
    [[15.5, 45]],
    [[15.5, 58], [17, 68], [21, 75]],
    [[26, 78.5], [28, 82], [28, 86]],
    [[30, 87.5]],
    [[31.5, 88.5], [31.5, 92.5], [29.5, 93.5]],
    [[0, 93.5]],
  ]),
  b: lathe([0, 7], [
    [[3.8, 7], [6, 9.8], [6, 12.8]],
    [[6, 15.4], [4.8, 17.2], [3.2, 18.6]],
    [[11.5, 25], [17, 33], [17, 41]],
    [[17, 47.5], [13.5, 51.5], [9, 54]],
    [[15, 56]],
    [[18, 57], [18, 61.5], [15, 62.5]],
    ...foot(63.5, 0),
  ]),
  q: lathe([0, 9], [
    [[3.8, 9], [6, 11.8], [6, 14.8]],
    [[6, 17], [5, 18.6], [3.6, 19.8]],
    [[8, 33]],
    [[15, 19]],
    [[18.5, 34]],
    [[29, 24]],
    [[23, 47]],
    [[22, 50], [18.5, 52], [14.5, 53.5]],
    [[17.5, 55]],
    [[20.5, 56], [20.5, 60.5], [17.5, 61.5]],
    ...foot(62.5, 2.2),
  ]),
  k: lathe([0, 3], [
    [[3.6, 3]],
    [[3.6, 8]],
    [[8.8, 8]],
    [[8.8, 14.6]],
    [[3.6, 14.6]],
    [[3.6, 20]],
    [[9, 20.8], [13, 23], [15, 26.5]],
    [[21.5, 26.5]],
    [[26, 26.5], [27, 30], [26, 33.5]],
    [[23.5, 42], [19.5, 48.5], [14.5, 53.5]],
    [[17.5, 55]],
    [[20.5, 56], [20.5, 60.5], [17.5, 61.5]],
    ...foot(62.5, 2.6),
  ]),
  n:
    'M22 93.5C20 92.500 20 88.500 21.500 87.500L24 85.500C24 78 29 73 36 67.500C41.500 63 45.500 58.500 46.500 51.500' +
    'C42 56.500 37 58.500 32.500 59.500L26 65C23.500 67 20 66.500 17.500 64C14.500 61 14.500 57.500 16.500 54.500L27.500 37.500' +
    'C29.500 29.500 34.500 23 42 19L43.500 9.500C44 8 45.500 8 46.500 9L54.500 17.500C72.500 23.500 80.500 40 79 62C78.500 70 76.500 76 75.500 80.500' +
    'C76 82.500 76 84 76 85.500L78.500 87.500C80 88.500 80 92.500 78 93.500Z',
};

/** Balls on the queen's coronet, drawn with the body so the outline stays continuous. */
const QUEEN_BALLS: readonly Pt[] = [
  [35, 17], [65, 17], [21, 22], [79, 22],
];

/** Inner lines: collar, base ring and what makes each piece itself. */
const DETAIL: Record<Kind, string> = {
  p: 'M26 86H74',
  r: 'M26.500 33H73.500M34.500 45H65.500M29.500 75.500H70.500M23 86H77',
  b: 'M57 25L49 38M35 62H65M25 86H75',
  q: 'M29 46C41 42.500 59 42.500 71 46M34 61H66M22.500 86H77.500',
  k: 'M26 33.500H74M34 61H66M22 86H78',
  n: 'M57 24C67.500 32 71 45 69.500 60M63.500 24.500C73 33 76 47 74 62M25 86H75.500M21.500 60.500L27.500 57.500',
};

const KIND_BY_OFFSET: readonly Kind[] = ['p', 'n', 'b', 'r', 'q', 'k'];

function describe(pieceId: PieceClassId): { kind: Kind; white: boolean } | null {
  if (pieceId === PieceClassIndex.Empty) return null;
  const white = pieceId <= PieceClassIndex.wK;
  const kind = KIND_BY_OFFSET[white ? pieceId - PieceClassIndex.wP : pieceId - PieceClassIndex.bP];
  return kind ? { kind, white } : null;
}

/** The shapes alone, for placing pieces inside a larger drawing. */
export function PieceShape({ kind, white }: { kind: Kind; white: boolean }) {
  const side = white ? 'w' : 'b';
  return (
    <g className={`piece-${side}`} strokeLinejoin="round" strokeLinecap="round">
      <g fill={`url(#piece-${side})`} stroke="var(--piece-line)" strokeWidth="4">
        {kind === 'q' && QUEEN_BALLS.map(([x, y]) => <circle key={x} cx={x} cy={y} r="4.4" />)}
        <path d={BODY[kind]} />
      </g>
      <path d={DETAIL[kind]} fill="none" stroke="var(--piece-detail)" strokeWidth="2.6" />
      {kind === 'n' && <circle cx="40" cy="32.500" r="2.900" fill="var(--piece-eye)" />}
    </g>
  );
}

export function PieceSvg({ pieceId, className }: { pieceId: PieceClassId; className?: string }) {
  const piece = describe(pieceId);
  if (!piece) return null;
  return (
    <svg viewBox="0 0 100 100" className={className ?? 'chess-piece-svg'} aria-hidden="true">
      <PieceShape {...piece} />
    </svg>
  );
}

/** Shared gradients. Rendered once at the app root; every piece refers to them by id. */
export function ArtDefs() {
  return (
    <svg className="art-defs" width="0" height="0" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id="piece-w" x1="0.15" y1="0" x2="0.85" y2="0.35">
          <stop offset="0" stopColor="#ffffff" />
          <stop offset="0.45" stopColor="#fbf4e4" />
          <stop offset="1" stopColor="#d9cbb0" />
        </linearGradient>
        <linearGradient id="piece-b" x1="0.15" y1="0" x2="0.85" y2="0.35">
          <stop offset="0" stopColor="#3f6673" />
          <stop offset="0.45" stopColor="#17343f" />
          <stop offset="1" stopColor="#0a1c24" />
        </linearGradient>
      </defs>
    </svg>
  );
}
