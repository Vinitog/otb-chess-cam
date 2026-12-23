import { useId, type CSSProperties } from 'react';
import { PieceShape } from './pieces.tsx';

const RING = '#ff6b2c';
const FOAM = '#f7fbf4';

/** Orange and white life ring, centred on the origin. */
export function LifeRingShape({ r = 40, width = 16 }: { r?: number; width?: number }) {
  const quarter = (Math.PI * r) / 2;
  const band = quarter * 0.42;
  return (
    <g fill="none">
      <circle r={r} stroke={RING} strokeWidth={width} />
      <circle
        r={r}
        stroke={FOAM}
        strokeWidth={width}
        strokeDasharray={`${band} ${quarter - band}`}
        strokeDashoffset={band / 2}
        transform="rotate(45)"
      />
      <circle r={r - width * 0.27} stroke="#05222d" strokeOpacity=".16" strokeWidth={width * 0.46} />
    </g>
  );
}

/** The O of the wordmark. */
export function LifeRingIcon({ className }: { className?: string }) {
  return (
    <svg viewBox="-50 -50 100 100" className={className} aria-hidden="true">
      <LifeRingShape r={34} width={27} />
    </svg>
  );
}

/** "Overboard", with a life ring where the O goes. */
export function Wordmark({ as: Tag = 'span', id }: { as?: 'h1' | 'span'; id?: string }) {
  return (
    <Tag className="wordmark" id={id} aria-label="Overboard">
      <LifeRingIcon className="wordmark-ring" />
      <span aria-hidden="true">verboard</span>
    </Tag>
  );
}

/** One wave crest, repeated by the shapes below. */
function wavePath(width: number, y: number, amp: number, length: number, bottom: number): string {
  let d = `M${-length * 2} ${y}`;
  for (let x = -length * 2; x < width + length * 2; x += length) {
    d += `q${length / 4} ${-amp} ${length / 2} 0t${length / 2} 0`;
  }
  return `${d}V${bottom}H${-length * 2}Z`;
}

/* ----------------------------------------------------------------------------
 * The board as a raft, seen the way the camera should see it
 * -------------------------------------------------------------------------- */

const QUAD = { tl: [122, 98], tr: [278, 98], br: [344, 212], bl: [56, 212] } as const;

/** Unit square (u right, v toward the viewer) to the drawn board, in true perspective. */
function project(u: number, v: number): readonly [number, number] {
  // Symmetrical trapezoid: solve the projective depth from the two edge widths
  const wTop = QUAD.tr[0] - QUAD.tl[0];
  const wBottom = QUAD.br[0] - QUAD.bl[0];
  const k = wTop / wBottom;
  const t = (v * k) / (1 + v * (k - 1));
  const width = wTop + (wBottom - wTop) * t;
  return [200 + (u - 0.5) * width, QUAD.tl[1] + (QUAD.bl[1] - QUAD.tl[1]) * t];
}

const RAFT_PIECES = [
  // [file, rank from the far side, kind, white]
  [0, 0, 'r', false], [1, 0, 'n', false], [2, 0, 'b', false], [3, 0, 'q', false],
  [4, 0, 'k', false], [5, 0, 'b', false], [7, 0, 'r', false],
  [0, 1, 'p', false], [1, 1, 'p', false], [2, 1, 'p', false], [5, 1, 'p', false],
  [6, 1, 'p', false], [7, 1, 'p', false], [5, 2, 'n', false], [4, 3, 'p', false],
  [4, 4, 'p', true], [2, 4, 'b', true], [0, 6, 'p', true], [1, 6, 'p', true],
  [3, 6, 'p', true], [6, 6, 'p', true], [7, 6, 'p', true], [0, 7, 'r', true],
  [1, 7, 'n', true], [3, 7, 'q', true], [4, 7, 'k', true], [7, 7, 'r', true],
] as const;

const cells: Array<{ points: string; light: boolean }> = [];
for (let r = 0; r < 8; r++) {
  for (let f = 0; f < 8; f++) {
    cells.push({
      light: (r + f) % 2 === 0,
      points: [[f, r], [f + 1, r], [f + 1, r + 1], [f, r + 1]]
        .map(([x, y]) => project(x / 8, y / 8).map((c) => c.toFixed(1)).join(','))
        .join(' '),
    });
  }
}

function Buoy({ x, y, s, delay }: { x: number; y: number; s: number; delay: number }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`}>
      <g className="buoy" style={{ animationDelay: `${delay * -0.7}s` }}>
        <circle className="buoy-ping" r="16" cy="-20" style={{ animationDelay: `${delay * 0.35}s` }} />
        <path d="M-9 0L-5 -17H5L9 0C6 4 -6 4 -9 0Z" fill={RING} />
        <path d="M-7.400 -7L-6.200 -12H6.200L7.400 -7Z" fill={FOAM} />
        <path d="M0 2.900V-17H5L9 0C7 2.200 3.500 2.900 0 2.900Z" fill="#05222d" opacity=".18" />
        <circle cy="-20" r="4.200" fill="#ffe27a" />
      </g>
    </g>
  );
}

/** What "all four corners in view" looks like: a board afloat, a lit buoy at each corner. */
export function RaftScene({ className = '' }: { className?: string }) {
  const uid = useId();
  const skyId = `${uid}-sky`;
  const seaId = `${uid}-sea`;

  return (
    <svg
      viewBox="0 32 400 300"
      preserveAspectRatio="xMidYMid slice"
      className={`raft-scene ${className}`}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={skyId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#0d5566" />
          <stop offset="1" stopColor="#1fa39f" />
        </linearGradient>
        <linearGradient id={seaId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#13808a" />
          <stop offset="1" stopColor="#07394a" />
        </linearGradient>
      </defs>
      <rect x="-200" width="800" height="90" fill={`url(#${skyId})`} />
      <circle cx="318" cy="62" r="15" fill="#ffd98a" />
      <path d="M-200 78C-120 66 -70 74 -20 70S60 76 100 73S190 77 240 72S350 76 420 71S540 74 600 72V100H-200Z" fill="#0f6673" opacity=".55" />
      <rect x="-200" y="80" width="800" height="260" fill={`url(#${seaId})`} />
      <g stroke="#ffe2a6" strokeWidth="2.400" strokeLinecap="round" opacity=".55" className="glints">
        <path d="M302 88H336M308 95H328M296 102H318M326 104H346" />
        <path d="M-60 96H-20M20 104H52M60 92H84M372 118H398M430 100H470" stroke="#8fe6df" opacity=".5" />
        <path d="M8 170H34M366 168H392M-40 214H-6M18 250H60M340 246H392M420 220H466" stroke="#8fe6df" opacity=".4" />
      </g>

      <g className="raft">
        <path d="M52 220C120 236 280 236 348 220L356 236C280 254 120 254 44 236Z" fill="#052a38" opacity=".55" />
        <path d="M114 92H286L356 214V229H44V214Z" fill="#8a5a33" />
        <path d="M44 214H356V229H44Z" fill="#5d3a20" />
        <path d="M114 92H286L356 214H44Z" fill="#a87242" />
        {cells.map((c) => (
          <polygon key={c.points} points={c.points} fill={c.light ? '#eadfc6' : '#2b7f86'} />
        ))}
        {RAFT_PIECES.map(([file, rank, kind, white]) => {
          const [x, y] = project((file + 0.5) / 8, (rank + 0.62) / 8);
          const [x2] = project((file + 1.5) / 8, (rank + 0.62) / 8);
          const s = ((x2 - x) / 100) * 1.22;
          return (
            <g key={`${file}${rank}`} transform={`translate(${x - 50 * s} ${y - 93 * s}) scale(${s})`}>
              <ellipse cx="60" cy="91" rx="38" ry="9" fill="#05222d" opacity=".28" />
              <PieceShape kind={kind} white={white} />
            </g>
          );
        })}
      </g>

      <Buoy x={108} y={98} s={0.8} delay={0} />
      <Buoy x={292} y={98} s={0.8} delay={1} />
      <Buoy x={366} y={228} s={1.35} delay={2} />
      <Buoy x={34} y={228} s={1.35} delay={3} />

      <path className="swell swell-a" d={wavePath(600, 298, 6, 90, 350)} fill="#0b4c5c" />
      <path className="swell swell-b" d={wavePath(600, 314, 5, 70, 350)} fill="#063342" />
    </svg>
  );
}

/* ----------------------------------------------------------------------------
 * Game over: somebody's king goes overboard
 * -------------------------------------------------------------------------- */

export interface OverboardSceneProps {
  outcome: 'win' | 'loss' | 'draw' | 'none';
  playerIsWhite: boolean;
}

const DROPS = [
  [-34, -30], [-20, -46], [-6, -52], [10, -48], [24, -38], [36, -22], [-44, -14], [44, -8],
] as const;

export function OverboardScene({ outcome, playerIsWhite }: OverboardSceneProps) {
  const decided = outcome === 'win' || outcome === 'loss';
  const winnerIsWhite = outcome === 'win' ? playerIsWhite : !playerIsWhite;

  return (
    <svg
      viewBox="0 0 400 168"
      preserveAspectRatio="xMidYMax slice"
      className={`overboard-scene is-${outcome}`}
      aria-hidden="true"
    >
      <rect x="-200" y="0" width="800" height="168" fill="var(--scene-sky)" />
      <circle cx="322" cy="44" r="22" fill="var(--scene-sun)" />
      <path className="swell swell-a" d={wavePath(600, 100, 5, 110, 170)} fill="var(--scene-far)" />

      {decided && (
        <>
          <g className="deck">
            <path d="M-200 104H168L178 120H-200Z" fill="#a87242" />
            {Array.from({ length: 9 }, (_, i) => (
              <path
                key={i}
                d={`M${-186 + i * 40} 106h20l4 11h-20z`}
                fill="#eadfc6"
              />
            ))}
            <path d="M-200 120H178V132H-200Z" fill="#5d3a20" />
            <g transform="translate(62 16) scale(1.02)">
              <ellipse cx="60" cy="92" rx="42" ry="7" fill="#05222d" opacity=".25" />
              <PieceShape kind="k" white={winnerIsWhite} />
            </g>
          </g>
          <g className="falling-king">
            <g transform="translate(-50 -60)">
              <PieceShape kind="k" white={!winnerIsWhite} />
            </g>
          </g>
          <g transform="translate(262 116)" fill="var(--scene-foam)">
            {DROPS.map(([dx, dy], i) => (
              <circle
                key={dx}
                className="splash-drop"
                r={i % 3 === 0 ? 4 : 2.800}
                style={{ '--dx': `${dx}px`, '--dy': `${dy}px` } as CSSProperties}
              />
            ))}
          </g>
        </>
      )}

      {outcome === 'draw' && (
        <g className="shared-ring">
          <g transform="translate(118 18) rotate(-7 50 90)"><PieceShape kind="k" white={playerIsWhite} /></g>
          <g transform="translate(182 18) rotate(7 50 90)"><PieceShape kind="k" white={!playerIsWhite} /></g>
          <g transform="translate(200 106) scale(1.9 .62)"><LifeRingShape r={40} width={17} /></g>
        </g>
      )}

      {outcome === 'none' && (
        <g className="shared-ring" transform="translate(0 0)">
          <g transform="translate(200 108) scale(1.2 .5)"><LifeRingShape r={40} width={17} /></g>
        </g>
      )}

      <path className="swell swell-b" d={wavePath(600, 124, 6, 84, 170)} fill="var(--scene-near)" />
      <path className="swell swell-a" d={wavePath(600, 144, 5, 66, 170)} fill="var(--scene-front)" />
    </svg>
  );
}

/** Water rising inside a banner while the camera holds a move. */
export function Tide({ level }: { level: number }) {
  if (level <= 0) return null;
  return (
    <span
      className="banner-tide"
      style={{ transform: `translateY(${(1 - Math.min(1, level)) * 100}%)` }}
      aria-hidden="true"
    >
      <svg viewBox="0 0 240 12" preserveAspectRatio="none">
        <path d="M0 8q15 -10 30 0t30 0t30 0t30 0t30 0t30 0t30 0t30 0V12H0Z" />
      </svg>
    </span>
  );
}
