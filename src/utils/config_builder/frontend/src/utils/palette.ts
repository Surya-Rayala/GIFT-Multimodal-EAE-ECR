// Colors for the room drawings. Camera point pairs cycle through
// `pairPalette`; zones and the outline use the fixed colors below.
export const pairPalette: ReadonlyArray<string> = [
  '#ef4444', '#22c55e', '#3b82f6', '#eab308', '#a855f7', '#06b6d4',
  '#f97316', '#ec4899', '#84cc16', '#14b8a6', '#f43f5e', '#8b5cf6',
];

/** Entry zones. */
export const ZONE_COLOR = '#3b82f6';
/** The room outline. */
export const OUTLINE_COLOR = '#22c55e';
/** A shape being drawn (not confirmed yet). */
export const DRAFT_COLOR = '#ef4444';
/** Other shapes shown for context. */
export const CONTEXT_COLOR = 'rgba(229, 231, 235, 0.35)';
