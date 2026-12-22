import { useCallback, useState } from 'react';

/**
 * `useState` that survives a reload. A stored value that `isValid` rejects (older app
 * version, hand-edited storage) falls back to `initial`.
 */
export function usePersistentState<T>(
  key: string,
  initial: T,
  isValid: (value: unknown) => value is T
): [T, (next: T) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = window.localStorage?.getItem(key);
      if (raw !== null && raw !== undefined) {
        const parsed: unknown = JSON.parse(raw);
        if (isValid(parsed)) return parsed;
      }
    } catch {
      // Blocked or corrupt storage: use the default
    }
    return initial;
  });
  const set = useCallback(
    (next: T) => {
      setValue(next);
      try {
        window.localStorage?.setItem(key, JSON.stringify(next));
      } catch {
        // Private mode or full storage: keep the choice for this session only
      }
    },
    [key]
  );
  return [value, set];
}

/** Validator for "one of these literals". */
export function oneOf<T extends string>(...options: readonly T[]) {
  return (value: unknown): value is T => options.includes(value as T);
}

/** Validator for an integer in `min..max`, e.g. an index into a preset list. */
export function intBetween(min: number, max: number) {
  return (value: unknown): value is number =>
    typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max;
}
