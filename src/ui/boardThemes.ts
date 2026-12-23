/** Board colours. The palettes themselves are in index.css (`.board-theme-*`). */
export const BOARD_THEMES = [
  { id: 'tide', label: 'Deep tide' },
  { id: 'coral', label: 'Coral reef' },
  { id: 'green', label: 'Tournament' },
  { id: 'walnut', label: 'Walnut deck' },
  { id: 'slate', label: 'Slate' },
  { id: 'brass', label: 'Brass & marble' },
] as const;

export type BoardTheme = (typeof BOARD_THEMES)[number]['id'];

export const DEFAULT_BOARD_THEME: BoardTheme = 'tide';

export function isBoardTheme(value: unknown): value is BoardTheme {
  return BOARD_THEMES.some((theme) => theme.id === value);
}
