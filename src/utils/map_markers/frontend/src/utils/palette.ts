// Colors on the map. Measurement colors also tag the matching input field.

export const WALL = '#64748b'; // a wall (slate)
export const WALL_SELECTED = '#f59e0b'; // the wall being edited (amber)
export const MAP_LINE = 'rgba(14, 165, 233, 0.45)'; // a line found on the map (sky)
export const SNAP = '#0ea5e9'; // where a click will snap (sky)
export const DRAFT = '#06b6d4'; // a wall being drawn (cyan)
export const MARKER = '#111827'; // a saved marker (near black, as on the image)
export const MARKER_OPEN = '#f97316'; // the marker being placed or edited (orange)
export const PROBLEM = '#dc2626'; // a marker that cannot be placed (red)

/** Measurement A, B, C, ... */
export const MEASURE = ['#2563eb', '#16a34a', '#9333ea', '#db2777', '#0891b2', '#ca8a04'];
export const measureColor = (i: number): string => MEASURE[i % MEASURE.length];
export const measureLetter = (i: number): string => String.fromCharCode(65 + i);
