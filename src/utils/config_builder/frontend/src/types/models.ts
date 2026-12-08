// Shared types for the Config Builder.

export type Point = [number, number];

export type FieldType = 'int' | 'float' | 'bool' | 'choice' | 'text' | 'phrases';
export type FieldValue = number | boolean | string | string[];

export interface Field {
  key: string;
  step: StepKey;
  section?: string;
  label: string;
  help: string;
  type: FieldType;
  default: FieldValue;
  min?: number;
  max?: number;
  increment?: number;
  unit?: string;
  choices?: string[];
}

export interface RoomField {
  key: string;
  label: string;
  help: string;
}

export interface Schema {
  steps: { key: StepKey; title: string }[];
  room: RoomField[];
  fields: Field[];
  sections: Record<string, { title: string; help: string }>;
}

/** One camera-to-map pair. ``mx``/``my`` are null while the map click is pending. */
export interface MappingPair {
  fx: number;
  fy: number;
  mx: number | null;
  my: number | null;
}

/** The room as edited in the Room and Map steps (see backend/roomplan.py). */
export interface RoomState {
  folder: string;
  name: string;
  clean_map: string;
  /** Map the points are picked on (markers are fine); '' = the clean map. */
  picking_map: string;
  camera_video: string;
  camera_frame: number;
  camera_image: string;
  pairs: MappingPair[];
  entry_polygons: Point[][];
  boundary: Point[];
}

/** The room as the sidecar sends and receives it (complete pairs only). */
export interface RoomPayload extends Omit<RoomState, 'pairs'> {
  pairs: number[][];
}

export interface OpenedConfig {
  path: string;
  folder: string;
  filename: string;
  values: Record<string, FieldValue>;
  room: RoomPayload;
  kept: Record<string, unknown>;
  dropped: { legacy: string[]; redundant: string[] };
  notes: string[];
}

export interface RoomFile {
  kind: 'map' | 'mapping' | 'entry_polygons' | 'room_boundary' | 'manifest';
  label: string;
  file: string;
  path: string;
  /** new: no file yet; replace: the file differs; same: already up to date. */
  action: 'new' | 'replace' | 'same';
}

export interface Preview {
  path: string;
  exists: boolean;
  errors: string[];
  warnings: string[];
  json: string;
  room_files: RoomFile[];
  /** Existing files a save would change (room files and the config). */
  replace: string[];
}

export interface RoomFolderLookup {
  folder: string;
  names: string[];
  name: string;
  room: RoomPayload | null;
  found: Partial<Record<RoomFile['kind'], boolean>>;
  notes: string[];
}

export interface VideoProbe {
  path: string;
  frame_count: number;
  fps: number;
  width: number;
  height: number;
}

export type MapTab = 'points' | 'zones' | 'outline';

// Steps in the wizard, in order.
export const STEPS = [
  { id: 1, key: 'setup',      title: 'Setup',      subtitle: 'Start a new config or open one, and choose where to save it.' },
  { id: 2, key: 'room',       title: 'Room',       subtitle: 'Use a saved room, or start a new one: its maps and camera view.' },
  { id: 3, key: 'map',        title: 'Map',        subtitle: 'Camera points, entry zones and the room outline.' },
  { id: 4, key: 'scoring',    title: 'Scoring',    subtitle: 'Team size and the timing allowances the metrics use.' },
  { id: 5, key: 'speech',     title: 'Speech',     subtitle: 'How the drill end is found from the call ("room clear").' },
  { id: 6, key: 'processing', title: 'Processing', subtitle: 'Where the models run, and live-stream limits.' },
  { id: 7, key: 'save',       title: 'Save',       subtitle: 'Check everything, then write the room files and the config.' },
] as const;

export type StepKey = (typeof STEPS)[number]['key'];
