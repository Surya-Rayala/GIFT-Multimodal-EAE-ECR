// Shared types for Map Markers.

import type { Ref, Vec2 } from '@/utils/geometry';
import type { Unit } from '@/utils/units';

export type { Ref, Vec2 } from '@/utils/geometry';

/** A marker set as the sidecar reads and writes it (see marker_files.py).
 * Each length is in its own ``unit`` (feet for ft); ``unit`` at the top is
 * the one new lengths start in. */
export interface ProjectFile {
  name: string;
  map: string;
  map_size: [number, number] | null;
  unit: Unit;
  stretched: boolean;
  walls: Array<{ id: number; a: Vec2; b: Vec2; length: number | null; unit: Unit }>;
  markers: Array<{
    id: number;
    x: number;
    y: number;
    guess: Vec2;
    measurements: Array<{ ref: Ref; distance: number; unit: Unit; side?: 1 | -1 }>;
  }>;
  legacy?: boolean;
}

export interface Opened {
  path: string;
  folder: string;
  project: ProjectFile;
  notes: string[];
}

export interface FilePlan {
  folder: string;
  name: string;
  files: Array<{ kind: 'image' | 'points' | 'project'; path: string; exists: boolean }>;
}

export interface Saved {
  ok: boolean;
  files: Record<'image' | 'points' | 'project', string>;
  count: number;
}

export interface MapLinesPayload {
  lines: Array<[number, number, number, number]>;
  points: Vec2[];
  note: string;
}

// Wizard steps, in order.
export const STEPS = [
  { id: 1, key: 'setup', title: 'Setup', subtitle: 'Choose the map, or open a saved marker set.' },
  { id: 2, key: 'walls', title: 'Walls', subtitle: 'Trace the walls you measured from; their lengths set the scale.' },
  { id: 3, key: 'markers', title: 'Markers', subtitle: 'Click near a marker, then type its distances to two walls.' },
  { id: 4, key: 'save', title: 'Save', subtitle: 'Write the marked map and the marker files.' },
] as const;

export type StepKey = (typeof STEPS)[number]['key'];
