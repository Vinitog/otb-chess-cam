import { useLayoutEffect, useRef, useState } from 'react';

const PASS_MS = 1400;

const Crest = () => (
  <svg viewBox="0 0 400 60" preserveAspectRatio="none">
    <path d="M0 60V34C40 2 80 2 120 30C150 50 180 50 210 26C246 -2 290 4 318 30C346 54 374 50 400 34V60Z" />
  </svg>
);

/**
 * One wave across the whole screen when `active` turns on. Purely decorative: it sits above the
 * page but ignores input, so nobody waits for it.
 */
export function Breaker({ active }: { active: boolean }) {
  const [passing, setPassing] = useState(false);
  const wasActive = useRef(active);

  // Layout effect: the wave has to be up before the new screen is painted
  useLayoutEffect(() => {
    const rose = active && !wasActive.current;
    wasActive.current = active;
    if (!rose) {
      if (!active) setPassing(false);
      return;
    }
    setPassing(true);
    const timer = setTimeout(() => setPassing(false), PASS_MS);
    return () => clearTimeout(timer);
  }, [active]);

  if (!passing) return null;
  return (
    <div className="breaker" aria-hidden="true">
      {[0, 1, 2].map((i) => (
        <div key={i}>
          <Crest />
          <Crest />
        </div>
      ))}
    </div>
  );
}
