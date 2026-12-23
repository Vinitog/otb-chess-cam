import { useId, type ReactNode } from 'react';

/**
 * The bot's five characters. Each one is a sea creature and the chess piece it plays like, and
 * lives at the depth its rating suggests.
 */
export type CreatureId = 'jelly' | 'seahorse' | 'squid' | 'crab' | 'angler';

function Eye({ x, y, r = 5, look = -1 }: { x: number; y: number; r?: number; look?: number }) {
  return (
    <g className="creature-eye" style={{ transformOrigin: `${x}px ${y}px` }}>
      <circle cx={x} cy={y} r={r} fill="#fff" />
      <circle cx={x + look * r * 0.28} cy={y + r * 0.08} r={r * 0.62} fill="#07222c" />
      <circle cx={x + look * r * 0.28 + r * 0.2} cy={y - r * 0.22} r={r * 0.2} fill="#fff" />
    </g>
  );
}

const line = { fill: 'none', strokeLinecap: 'round', strokeLinejoin: 'round' } as const;

/** Pawn: ball, collar and skirt, with tentacles for a foot. */
const Jelly = (
  <>
    <g {...line} strokeWidth="4.5">
      <path className="sway sway-1" d="M42 80C36 90 47 96 40 110" stroke="#ff86a4" />
      <path className="sway sway-2" d="M54 82C49 93 59 100 53 115" stroke="#ffb0c3" />
      <path className="sway sway-3" d="M66 82C62 93 72 100 66 115" stroke="#ff86a4" />
      <path className="sway sway-1" d="M78 80C73 90 84 96 79 110" stroke="#ffb0c3" />
    </g>
    <path d="M50 52C48 64 36 66 32 80C31 85 37 87 41 83C45 88 51 88 54.500 84C58 88 62 88 65.500 84C69 88 75 88 79 83C83 87 89 85 88 80C84 66 72 64 70 52Z" fill="#ff86a4" />
    <path d="M60 52H70C72 64 84 66 88 80C89 85 83 87 79 83C75 88 69 88 65.500 84C74 74 62 66 60 52Z" fill="#e8628a" />
    <path d="M43 47H77C82 48 82 55 77 56H43C38 55 38 48 43 47Z" fill="#ffc2d0" />
    <circle cx="60" cy="29" r="20" fill="#ff9db5" />
    <path d="M60 9A20 20 0 0 1 60 49C70 40 71 19 60 9Z" fill="#f0739a" />
    <path d="M46 24C48 18 53 15 57 15" {...line} stroke="#fff" strokeWidth="4" opacity=".75" />
    <Eye x={50} y={32} />
    <Eye x={65} y={32} />
    <path d="M54 40C56 42.500 59 42.500 61 40" {...line} stroke="#7a1f42" strokeWidth="2.600" />
  </>
);

/** Knight: the horse was always a seahorse. */
const Seahorse = (
  <>
    <path className="fin" d="M75 58C86 52 97 55 101 62C95 63 97 67 100 71C94 71 94 76 95 80C87 81 78 79 73 73Z" fill="#ff8a3c" />
    <path d="M62 88C68 101 60 113 48 111C38 109 37 97 45 95C52 94 54 102 48 103" {...line} stroke="#f59a1d" strokeWidth="8.500" />
    <path d="M52 17L50 7L58 12L63 4L67 13L76 10L73 21C82 30 83 42 79 53C76 62 79 68 77 78C75 88 69 94 60 95C48 94 38 84 38 71C38 61 45 56 48 50L29 52C24 53 20 51 19 47C18 43 20 39 24 38L40 32C42 25 46 20 52 17Z" fill="#ffc145" />
    <path d="M73 21C82 30 83 42 79 53C76 62 79 68 77 78C75 88 69 94 60 95C70 84 66 72 68 60C70 47 72 34 63 4L67 13L76 10Z" fill="#f59a1d" />
    <g {...line} stroke="#d97a10" strokeWidth="2.800">
      <path d="M43 62C50 66 58 66 65 62" />
      <path d="M40 71C48 76 58 76 66 71" />
      <path d="M42 81C50 85 58 85 66 80" />
    </g>
    <path d="M24 43L34 40" {...line} stroke="#fff" strokeWidth="3.400" opacity=".7" />
    <Eye x={52} y={33} r={6} />
  </>
);

/** Bishop: the mitre is a squid's mantle, slit and all. */
const Squid = (
  <>
    <g {...line} strokeWidth="7">
      <path className="sway sway-1" d="M44 74C32 84 40 96 29 106" stroke="#7d68e8" />
      <path className="sway sway-2" d="M52 78C44 92 54 101 46 114" stroke="#a795ff" />
      <path className="sway sway-3" d="M61 78C58 92 66 102 61 115" stroke="#7d68e8" />
      <path className="sway sway-2" d="M69 78C74 91 68 101 77 112" stroke="#a795ff" />
      <path className="sway sway-1" d="M76 74C88 84 80 95 92 104" stroke="#7d68e8" />
    </g>
    <path d="M42 28C32 30 25 38 24 48C31 47 37 45 41 42ZM78 28C88 30 95 38 96 48C89 47 83 45 79 42Z" fill="#7d68e8" />
    <circle cx="60" cy="8" r="5" fill="#cfc4ff" />
    <path d="M60 11C75 24 84 40 84 57C84 72 74 81 60 81C46 81 36 72 36 57C36 40 45 24 60 11Z" fill="#a795ff" />
    <path d="M60 11C75 24 84 40 84 57C84 72 74 81 60 81C72 68 74 36 60 11Z" fill="#8571ee" />
    <path d="M67 26L58 42" {...line} stroke="#4a35b5" strokeWidth="5" />
    <path d="M44 48C44 41 47 34 51 29" {...line} stroke="#fff" strokeWidth="3.600" opacity=".6" />
    <Eye x={49} y={62} r={7} />
    <Eye x={68} y={62} r={7} />
  </>
);

/** Rook: a hermit crab that moved into a castle. */
const Crab = (
  <>
    <g {...line} stroke="#c93b34" strokeWidth="6">
      <path d="M36 92L24 98L21 108" />
      <path d="M45 97L36 105L35 113" />
      <path d="M84 92L96 98L99 108" />
      <path d="M75 97L84 105L85 113" />
    </g>
    <path d="M34 12H45V20H54V12H66V20H75V12H86V32L80 38L84 84H36L40 38L34 32Z" fill="#f6e3b8" />
    <path d="M66 12V20H75V12H86V32L80 38L84 84H66C70 60 68 36 66 12Z" fill="#dcbf85" />
    <g {...line} stroke="#c09c5c" strokeWidth="2.800">
      <path d="M41 38H79" />
      <path d="M45 50H54M64 46H73" />
    </g>
    <g className="claw claw-l">
      <path d="M36 86C26 84 20 78 19 70" {...line} stroke="#ff6552" strokeWidth="7" />
      <path d="M22 74C9 73 4 62 9 51C12 56 16 58 19 57C18 51 21 46 27 44C35 53 33 70 22 74Z" fill="#ff6552" />
    </g>
    <g className="claw claw-r">
      <path d="M84 86C94 84 100 78 101 70" {...line} stroke="#d94a3e" strokeWidth="7" />
      <path d="M98 74C111 73 116 62 111 51C108 56 104 58 101 57C102 51 99 46 93 44C85 53 87 70 98 74Z" fill="#d94a3e" />
    </g>
    <path d="M50 82V68M70 82V68" {...line} stroke="#ff7a63" strokeWidth="19" />
    <path d="M32 90C32 79 44 75 60 75C76 75 88 79 88 90C88 100 76 104 60 104C44 104 32 100 32 90Z" fill="#ff7a63" />
    <path d="M60 75C76 75 88 79 88 90C88 100 76 104 60 104C76 98 76 82 60 75Z" fill="#e05546" />
    <Eye x={50} y={68} r={7} />
    <Eye x={70} y={68} r={7} />
    <path d="M53 91C57 95 63 95 67 91" {...line} stroke="#7a1710" strokeWidth="3" />
  </>
);

/** Queen: she brings her own light, and she is not here to help. */
function Angler({ lureId }: { lureId: string }) {
  return (
    <>
      <circle className="lure-glow" cx="19" cy="25" r="19" fill={`url(#${lureId})`} />
      <path d="M56 33C52 12 32 8 22 20" {...line} stroke="#2f8f9b" strokeWidth="4" />
      <circle cx="19" cy="25" r="7" fill="#fff3a8" />
      <path className="fin" d="M97 66C104 54 113 50 118 51C113 60 113 74 118 86C110 86 102 82 96 74Z" fill="#1d6d7a" />
      <path d="M62 101C66 109 74 112 82 111C80 105 79 101 79 96Z" fill="#1d6d7a" />
      <path d="M22 70C24 44 44 31 66 32C88 33 101 50 101 69C101 90 84 104 61 104C41 104 26 97 20 84C17 78 18 72 22 70Z" fill="#2f8f9b" />
      <path d="M66 32C88 33 101 50 101 69C101 90 84 104 61 104C82 92 88 58 66 32Z" fill="#1d6d7a" />
      <path d="M17 70C30 77 47 75 57 63C62 80 48 95 30 91C21 88 15 79 17 70Z" fill="#051d26" />
      <g fill="#f4fbf3">
        <path d="M22 72L26 82L30 74.500ZM33 75L38 85L42 73.500ZM45 72L50 80L53 67Z" />
        <path d="M24 87L28 79L32 91ZM36 92L41 83L45 90ZM48 87L51 79L55 80Z" />
      </g>
      <path d="M71 70C79 66 86 69 88 76C82 80 75 79 71 70Z" fill="#46b3bd" />
      <Eye x={52} y={51} r={8.5} />
      <path d="M42 43L58 41" {...line} stroke="#0c414c" strokeWidth="4.500" />
      <g className="crown">
        <path d="M60 32L56 11L66 20L74 6L80 21L91 15L86 36C78 31 68 30 60 32Z" fill="#ffd23f" />
        <path d="M74 6L80 21L91 15L86 36C82 33.500 78 32.200 75 31.600Z" fill="#f0a81c" />
      </g>
    </>
  );
}

const STATIC_DRAWINGS: Record<Exclude<CreatureId, 'angler'>, ReactNode> = {
  jelly: Jelly,
  seahorse: Seahorse,
  squid: Squid,
  crab: Crab,
};

export function Creature({ id, className = '' }: { id: CreatureId; className?: string }) {
  const lureId = `${useId()}-lure`;
  return (
    <svg viewBox="0 0 120 120" className={`creature creature-${id} ${className}`} aria-hidden="true">
      {id === 'angler' && (
        <defs>
          <radialGradient id={lureId}>
            <stop offset="0" stopColor="#fff3a8" stopOpacity=".95" />
            <stop offset="1" stopColor="#fff3a8" stopOpacity="0" />
          </radialGradient>
        </defs>
      )}
      {id === 'angler' ? <Angler lureId={lureId} /> : STATIC_DRAWINGS[id]}
    </svg>
  );
}

export interface Persona {
  id: CreatureId;
  /** Rating where this character takes over. */
  from: number;
  name: string;
  tag: string;
  desc: string;
  zone: string;
}

export const PERSONAS: readonly Persona[] = [
  {
    id: 'jelly',
    from: 600,
    name: 'Jelly',
    tag: 'Learning partner',
    desc: 'Forgiving openings with the odd human oversight.',
    zone: 'Shallows',
  },
  {
    id: 'seahorse',
    from: 900,
    name: 'Seahorse',
    tag: 'Casual club',
    desc: 'Natural openings and everyday tactics. A good first game.',
    zone: 'Reef',
  },
  {
    id: 'squid',
    from: 1200,
    name: 'Squid',
    tag: 'Club player',
    desc: 'Solid development, practical traps and active pieces.',
    zone: 'Open water',
  },
  {
    id: 'crab',
    from: 1550,
    name: 'Hermit',
    tag: 'Tournament player',
    desc: 'Sharp calculation and a patient endgame.',
    zone: 'Twilight',
  },
  {
    id: 'angler',
    from: 1900,
    name: 'Anglerfish',
    tag: 'Master',
    desc: 'Deep positional pressure. Punishes every slip.',
    zone: 'Abyss',
  },
];

export function personaForElo(elo: number): Persona {
  let found = PERSONAS[0];
  for (const p of PERSONAS) if (elo >= p.from) found = p;
  return found;
}
