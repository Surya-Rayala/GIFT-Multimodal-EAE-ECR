// All state of a marker set: the map and its lines, the walls (and the scale
// they give), the markers, the marker being placed or edited, and saving.

import { defineStore } from 'pinia';
import { computed, ref } from 'vue';

import * as api from '@/api/client';
import type { FilePlan, ProjectFile } from '@/types/models';
import {
  dist,
  fitScale,
  fitToMapLine,
  nearestWalls,
  sideOf,
  solveAll,
  solveMarker,
  type MapLines,
  type Marker,
  type Measurement,
  type Ref,
  type Solve,
  type Vec2,
  type Wall,
} from '@/utils/geometry';
import { fieldParts, formatLength, fromUnit, parseParts, toUnit, type Parsed, type Unit } from '@/utils/units';

// Lengths are kept in metres; each one also keeps the unit it is shown in.

/** A wall and the unit its length is shown in. */
export interface WallEntry extends Wall {
  unit: Unit;
}

/** A measurement and the unit its distance is shown in. */
export interface MeasurementEntry extends Measurement {
  unit: Unit;
}

export interface MarkerEntry extends Marker {
  measurements: MeasurementEntry[];
}

/** One measurement row of the marker being edited. */
export interface Row {
  ref: Ref | null;
  /** The distance as typed or shown (see utils/units.ts); in ft-in, the feet. */
  text: string;
  /** In ft-in, the inch box. */
  inches: string;
  /** The unit a plain number is in, and the unit box shows. */
  unit: Unit;
  /** The exact distance while ``text`` is untouched (the text is rounded). */
  exact: number | null;
  side: 1 | -1;
}

export interface Draft {
  /** The marker being edited, or null for a new one. */
  editingId: number | null;
  /** Where the user clicked: picks the side of each wall. */
  guess: Vec2;
  rows: Row[];
  /** The row waiting for a click on the map (what it was measured from). */
  picking: number | null;
}

/** A scale check worth a warning: the map and the typed length differ by more. */
export const LENGTH_WARN = 0.03;

function stemOf(path: string): string {
  const base = path.split(/[\\/]/).pop() || '';
  return base.replace(/\.[^.]+$/, '');
}

function dirOf(path: string): string {
  const i = Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\'));
  return i > 0 ? path.slice(0, i) : '';
}

export const useMarkersStore = defineStore('markers', () => {
  // --- the map ---------------------------------------------------------
  const mapPath = ref('');
  const mapSize = ref<[number, number] | null>(null);
  const mapError = ref('');
  const mapLines = ref<MapLines>({ lines: [], points: [] });
  const linesState = ref<'idle' | 'loading' | 'ready' | 'error'>('idle');
  const linesNote = ref('');

  // --- the set ---------------------------------------------------------
  const folder = ref<string>((import.meta.env.VITE_INITIAL_PROJECT_DIR as string | undefined) ?? '');
  const name = ref('');
  /** The unit new lengths start in (Setup). */
  const unit = ref<Unit>('ft');
  /** New walls and new measurements start in the unit used last for each. */
  const wallUnit = ref<Unit>('ft');
  const distanceUnit = ref<Unit>('ft');
  const stretched = ref(false);
  const walls = ref<WallEntry[]>([]);
  const markers = ref<MarkerEntry[]>([]);
  const numbered = ref(true);
  let wallSeq = 1;
  let markerSeq = 1;

  const openedPath = ref('');
  const openNotes = ref<string[]>([]);
  const savedSnapshot = ref('');

  // --- editing ---------------------------------------------------------
  const wallStart = ref<Vec2 | null>(null);
  const selectedWall = ref<number | null>(null);
  const draft = ref<Draft | null>(null);

  // --- derived ---------------------------------------------------------
  const scaleFit = computed(() => fitScale(walls.value, stretched.value));
  const scale = computed(() => scaleFit.value.scale);
  const wallMap = computed(() => new Map(walls.value.map((w) => [w.id, w] as const)));
  const solves = computed(() => solveAll(markers.value, walls.value, scale.value));
  const placed = computed(() => {
    const out = new Map<number, Vec2>();
    for (const [id, s] of solves.value) if (s.ok) out.set(id, s.p);
    return out;
  });
  /** Map position to draw each marker at (its guess when it cannot be placed). */
  const positions = computed(() => {
    const out = new Map<number, Vec2>();
    for (const m of markers.value) out.set(m.id, solves.value.get(m.id)?.p ?? m.guess);
    return out;
  });
  const markerNumber = (id: number): number => markers.value.findIndex((m) => m.id === id) + 1;

  /** Markers the open marker may measure from: those listed before it. */
  const earlierIds = computed(() => {
    const d = draft.value;
    if (!d || d.editingId == null) return new Set(markers.value.map((m) => m.id));
    const idx = markers.value.findIndex((m) => m.id === d.editingId);
    return new Set(markers.value.slice(0, Math.max(0, idx)).map((m) => m.id));
  });

  const rowParse = computed<Parsed[]>(() =>
    (draft.value?.rows ?? []).map((r) =>
      r.exact != null ? { value: r.exact, unit: r.unit, error: '' } : parseParts(r, r.unit),
    ),
  );

  /** The rows that count: a reference and a valid distance. */
  const draftMeasurements = computed<MeasurementEntry[]>(() => {
    const d = draft.value;
    if (!d) return [];
    const out: MeasurementEntry[] = [];
    d.rows.forEach((r, i) => {
      const p = rowParse.value[i];
      if (r.ref && p.value != null) out.push({ ref: r.ref, distance: p.value, side: r.side, unit: p.unit });
    });
    return out;
  });

  const draftSolve = computed<Solve | null>(() => {
    const d = draft.value;
    if (!d) return null;
    const before = new Map<number, Vec2>();
    for (const id of earlierIds.value) {
      const p = placed.value.get(id);
      if (p) before.set(id, p);
    }
    return solveMarker({ guess: d.guess, measurements: draftMeasurements.value }, wallMap.value, before, scale.value);
  });

  /** Why the open marker cannot be saved yet ('' when it can). */
  const draftBlocked = computed(() => {
    const d = draft.value;
    if (!d) return '';
    for (let i = 0; i < d.rows.length; i++) {
      const r = d.rows[i];
      const p = rowParse.value[i];
      const letter = String.fromCharCode(65 + i);
      if (p.error) return `Measurement ${letter}: ${p.error}`;
      if ((r.text.trim() || r.inches.trim()) && !r.ref) return `Measurement ${letter}: click what it was measured from.`;
    }
    if (!draftMeasurements.value.length) return 'Type the distances (or place it by hand).';
    const s = draftSolve.value;
    if (!s || !s.ok) return s?.error || 'Cannot place it yet.';
    return '';
  });

  // --- the map ---------------------------------------------------------
  async function setMap(path: string): Promise<void> {
    mapPath.value = path.trim();
    mapSize.value = null;
    mapError.value = '';
    mapLines.value = { lines: [], points: [] };
    linesState.value = 'idle';
    linesNote.value = '';
    if (!mapPath.value) return;
    if (!name.value) name.value = stemOf(mapPath.value);
    if (!folder.value) folder.value = dirOf(mapPath.value);
    const want = mapPath.value;
    try {
      const r = await api.imageSize(want);
      if (want !== mapPath.value) return; // the map changed meanwhile
      mapSize.value = [r.width, r.height];
    } catch (e) {
      if (want === mapPath.value) mapError.value = api.message(e);
      return;
    }
    void loadLines(want);
  }

  async function loadLines(path: string): Promise<void> {
    linesState.value = 'loading';
    try {
      const r = await api.mapLines(path);
      if (path !== mapPath.value) return; // the map changed meanwhile
      mapLines.value = {
        lines: r.lines.map(([x1, y1, x2, y2]) => [[x1, y1], [x2, y2]] as [Vec2, Vec2]),
        points: r.points,
      };
      linesNote.value = r.note;
      linesState.value = 'ready';
    } catch (e) {
      if (path !== mapPath.value) return;
      linesState.value = 'error';
      linesNote.value = `Could not find the map's lines (${api.message(e)}); walls won't snap.`;
    }
  }

  // --- walls -----------------------------------------------------------
  /** A click while drawing walls (already snapped): first end, then second. */
  function wallClick(p: Vec2): number | null {
    if (!wallStart.value) {
      wallStart.value = p;
      return null;
    }
    if (dist(p, wallStart.value) < 2) return null;
    const [a, b] = fitToMapLine(wallStart.value, p, mapLines.value);
    const w: WallEntry = { id: wallSeq++, a, b, length: null, unit: wallUnit.value };
    walls.value = [...walls.value, w];
    wallStart.value = null;
    selectedWall.value = w.id;
    return w.id;
  }

  function cancelWall(): void {
    wallStart.value = null;
  }

  function moveWallEnd(id: number, end: 'a' | 'b', p: Vec2): void {
    walls.value = walls.value.map((w) => (w.id === id ? { ...w, [end]: p } : w));
  }

  /** After dragging an end: fit the wall back onto its map line. */
  function refitWall(id: number): void {
    walls.value = walls.value.map((w) => {
      if (w.id !== id) return w;
      const [a, b] = fitToMapLine(w.a, w.b, mapLines.value);
      return { ...w, a, b };
    });
  }

  /** A typed length (metres) and the unit it was typed in. */
  function setWallLength(id: number, length: number | null, u: Unit): void {
    walls.value = walls.value.map((w) => (w.id === id ? { ...w, length: length != null && length > 0 ? length : null, unit: u } : w));
    wallUnit.value = u;
  }

  /** Show a wall's length in another unit (the length stays the same). */
  function setWallUnit(id: number, u: Unit): void {
    walls.value = walls.value.map((w) => (w.id === id ? { ...w, unit: u } : w));
    wallUnit.value = u;
  }

  /** Markers that measure from this wall (or its corners). */
  function wallUsers(id: number): number[] {
    return markers.value
      .filter((m) => m.measurements.some((x) => x.ref.kind !== 'marker' && x.ref.id === id))
      .map((m) => m.id);
  }

  function deleteWall(id: number): void {
    walls.value = walls.value.filter((w) => w.id !== id);
    markers.value = markers.value.map((m) => ({
      ...m,
      measurements: m.measurements.filter((x) => x.ref.kind === 'marker' || x.ref.id !== id),
    }));
    if (draft.value) {
      draft.value = {
        ...draft.value,
        rows: draft.value.rows.map((r) => (r.ref && r.ref.kind !== 'marker' && r.ref.id === id ? { ...r, ref: null } : r)),
      };
    }
    if (selectedWall.value === id) selectedWall.value = null;
  }

  // --- the open marker -------------------------------------------------
  function newRow(refValue: Ref | null, side: 1 | -1): Row {
    return { ref: refValue, text: '', inches: '', unit: distanceUnit.value, exact: null, side };
  }

  function rowsFor(p: Vec2): Row[] {
    const near = nearestWalls(walls.value, p);
    const rows: Row[] = near.map((w) => newRow({ kind: 'wall', id: w.id }, sideOf(w, p)));
    while (rows.length < 2) rows.push(newRow(null, 1));
    return rows;
  }

  function startDraft(p: Vec2): void {
    const rows = rowsFor(p);
    const empty = rows.findIndex((r) => !r.ref);
    draft.value = { editingId: null, guess: p, rows, picking: empty >= 0 ? empty : null };
  }

  function openMarker(id: number): void {
    const m = markers.value.find((x) => x.id === id);
    if (!m) return;
    const rows: Row[] = m.measurements.map((x) => ({
      ref: x.ref, ...fieldParts(x.distance, x.unit), unit: x.unit, exact: x.distance, side: x.side,
    }));
    if (!rows.length) rows.push(newRow(null, 1), newRow(null, 1));
    draft.value = { editingId: id, guess: positions.value.get(id) ?? m.guess, rows, picking: null };
  }

  function cancelDraft(): void {
    draft.value = null;
  }

  function patchDraft(patch: Partial<Draft>): void {
    if (draft.value) draft.value = { ...draft.value, ...patch };
  }

  /** Change a row; new text drops the exact value it showed. */
  function patchRow(i: number, patch: Partial<Row>): void {
    if (!draft.value) return;
    const reset = ('text' in patch || 'inches' in patch) && !('exact' in patch) ? { exact: null } : {};
    patchDraft({ rows: draft.value.rows.map((r, k) => (k === i ? { ...r, ...reset, ...patch } : r)) });
  }

  /** Show a row's distance in another unit (the distance stays the same). */
  function setRowUnit(i: number, u: Unit): void {
    const v = rowParse.value[i]?.value;
    patchRow(i, v != null ? { unit: u, ...fieldParts(v, u), exact: v } : { unit: u, inches: u === 'ft' ? draft.value?.rows[i]?.inches ?? '' : '' });
    distanceUnit.value = u;
  }

  /** After typing: show the distance in the unit it was typed in (30" -> 2' 6"). */
  function tidyRow(i: number): void {
    const r = draft.value?.rows[i];
    const p = rowParse.value[i];
    if (!r || r.exact != null || p == null || p.value == null || p.error) return;
    patchRow(i, { ...fieldParts(p.value, p.unit), unit: p.unit, exact: p.value });
    distanceUnit.value = p.unit;
  }

  /** Move the rough spot. Untouched rows re-pick the nearest walls; walls
   * already chosen keep their side only if the spot stays on it. */
  function moveGuess(p: Vec2): void {
    const d = draft.value;
    if (!d) return;
    const untouched = d.rows.every((r) => !r.text.trim() && !r.inches.trim());
    const rows = untouched && d.editingId == null
      ? rowsFor(p)
      : d.rows.map((r) => {
          if (r.ref?.kind !== 'wall') return r;
          const w = wallMap.value.get(r.ref.id);
          return w ? { ...r, side: sideOf(w, p) } : r;
        });
    patchDraft({ guess: p, rows, picking: null });
  }

  function setRowRef(i: number, refValue: Ref): void {
    const d = draft.value;
    if (!d) return;
    let side: 1 | -1 = 1;
    if (refValue.kind === 'wall') {
      const w = wallMap.value.get(refValue.id);
      if (w) side = sideOf(w, d.guess);
    }
    patchDraft({
      rows: d.rows.map((r, k) => (k === i ? { ...r, ref: refValue, side } : r)),
      picking: null,
    });
  }

  function addRow(): void {
    const d = draft.value;
    if (!d) return;
    patchDraft({ rows: [...d.rows, newRow(null, 1)], picking: d.rows.length });
  }

  function removeRow(i: number): void {
    const d = draft.value;
    if (!d) return;
    patchDraft({ rows: d.rows.filter((_, k) => k !== i), picking: null });
  }

  function commitDraft(byHand = false): boolean {
    const d = draft.value;
    if (!d || (!byHand && draftBlocked.value)) return false;
    const s = draftSolve.value;
    const last = draftMeasurements.value.at(-1);
    if (!byHand && last) distanceUnit.value = last.unit;
    const marker: MarkerEntry = {
      id: d.editingId ?? markerSeq++,
      guess: byHand ? d.guess : (s?.p ?? d.guess),
      measurements: byHand ? [] : draftMeasurements.value,
    };
    markers.value = d.editingId == null
      ? [...markers.value, marker]
      : markers.value.map((m) => (m.id === d.editingId ? marker : m));
    draft.value = null;
    return true;
  }

  /** Markers that measure from this marker. */
  function markerUsers(id: number): number[] {
    return markers.value
      .filter((m) => m.measurements.some((x) => x.ref.kind === 'marker' && x.ref.id === id))
      .map((m) => m.id);
  }

  function deleteMarker(id: number): void {
    markers.value = markers.value
      .filter((m) => m.id !== id)
      .map((m) => ({ ...m, measurements: m.measurements.filter((x) => !(x.ref.kind === 'marker' && x.ref.id === id)) }));
    if (draft.value?.editingId === id) draft.value = null;
  }

  // --- units ---------------------------------------------------------
  /** The unit new lengths start in. Lengths already typed keep theirs. */
  function setDefaultUnit(u: Unit): void {
    unit.value = u;
    wallUnit.value = u;
    distanceUnit.value = u;
  }

  /** The units the typed lengths are shown in. */
  const unitsInUse = computed(() => new Set<Unit>([
    ...walls.value.filter((w) => w.length != null).map((w) => w.unit),
    ...markers.value.flatMap((m) => m.measurements.map((x) => x.unit)),
  ]));

  /** Show every length in one unit (the lengths stay the same). */
  function showAllIn(u: Unit): void {
    walls.value = walls.value.map((w) => ({ ...w, unit: u }));
    markers.value = markers.value.map((m) => ({ ...m, measurements: m.measurements.map((x) => ({ ...x, unit: u })) }));
    if (draft.value) {
      patchDraft({
        rows: draft.value.rows.map((r, i) => {
          const v = rowParse.value[i]?.value;
          return v != null ? { ...r, unit: u, ...fieldParts(v, u), exact: v } : { ...r, unit: u };
        }),
      });
    }
    setDefaultUnit(u);
  }

  // --- files -----------------------------------------------------------
  function toProject(): ProjectFile {
    return {
      name: name.value,
      map: mapPath.value,
      map_size: mapSize.value,
      unit: unit.value,
      stretched: stretched.value,
      walls: walls.value.map((w) => ({
        id: w.id, a: w.a, b: w.b, length: w.length == null ? null : toUnit(w.length, w.unit), unit: w.unit,
      })),
      markers: markers.value.map((m) => {
        const p = positions.value.get(m.id) ?? m.guess;
        const measurements = m.measurements.map((x) => ({
          ref: x.ref, distance: toUnit(x.distance, x.unit), unit: x.unit, side: x.side,
        }));
        return { id: m.id, x: p[0], y: p[1], guess: m.guess, measurements };
      }),
    };
  }

  const dirty = computed(() => JSON.stringify(toProject()) !== savedSnapshot.value);

  function markSaved(): void {
    savedSnapshot.value = JSON.stringify(toProject());
  }

  function clearAll(): void {
    walls.value = [];
    markers.value = [];
    draft.value = null;
    wallStart.value = null;
    selectedWall.value = null;
    wallSeq = 1;
    markerSeq = 1;
    stretched.value = false;
    openedPath.value = '';
    openNotes.value = [];
  }

  async function newSet(): Promise<void> {
    clearAll();
    name.value = '';
    await setMap('');
    markSaved();
  }

  async function openFile(path: string): Promise<void> {
    const opened = await api.openSet(path);
    const p = opened.project;
    clearAll();
    stretched.value = p.stretched;
    walls.value = p.walls.map((w) => ({
      id: w.id, a: w.a, b: w.b, length: w.length == null ? null : fromUnit(w.length, w.unit), unit: w.unit,
    }));
    markers.value = p.markers.map((m) => ({
      id: m.id,
      guess: m.guess,
      measurements: m.measurements.map((x) => ({
        ref: x.ref, distance: fromUnit(x.distance, x.unit), unit: x.unit, side: x.side ?? 1,
      })),
    }));
    unit.value = p.unit;
    wallUnit.value = [...walls.value].reverse().find((w) => w.length != null)?.unit ?? p.unit;
    distanceUnit.value = markers.value.flatMap((m) => m.measurements).at(-1)?.unit ?? p.unit;
    wallSeq = Math.max(0, ...walls.value.map((w) => w.id)) + 1;
    markerSeq = Math.max(0, ...markers.value.map((m) => m.id)) + 1;
    openedPath.value = opened.path;
    openNotes.value = opened.notes;
    folder.value = opened.folder;
    name.value = p.name;
    await setMap(p.map);
    if (p.legacy) savedSnapshot.value = '';
    else markSaved();
  }

  const plan = ref<FilePlan | null>(null);
  const planError = ref('');

  async function refreshPlan(): Promise<void> {
    plan.value = null;
    planError.value = '';
    if (!folder.value.trim() || !name.value.trim()) return;
    try {
      plan.value = await api.planSet(folder.value.trim(), name.value.trim());
    } catch (e) {
      planError.value = api.message(e);
    }
  }

  async function save(overwrite: boolean) {
    const res = await api.saveSet({
      folder: folder.value.trim(),
      name: name.value.trim(),
      project: toProject(),
      numbered: numbered.value,
      overwrite,
    });
    markSaved();
    await refreshPlan();
    return res;
  }

  /** Markers that need a look before saving. */
  const problems = computed(() => {
    const out: Array<{ id: number; text: string; severe: boolean }> = [];
    for (const m of markers.value) {
      const s = solves.value.get(m.id);
      const n = markerNumber(m.id);
      if (!s) continue;
      if (!s.ok) out.push({ id: m.id, text: `Marker ${n}: ${s.error}`, severe: true });
      else if (!s.byHand && s.worst > s.tolerance) {
        out.push({ id: m.id, text: `Marker ${n}: its measurements disagree by up to ${formatLength(s.worst, unit.value)}.`, severe: false });
      } else if (!s.byHand && s.angle < 20) {
        out.push({ id: m.id, text: `Marker ${n}: its measurements cross at only ${Math.round(s.angle)} degrees, so it is less certain.`, severe: false });
      }
    }
    return out;
  });

  return {
    // map
    mapPath, mapSize, mapError, mapLines, linesState, linesNote, setMap,
    // set
    folder, name, unit, wallUnit, distanceUnit, unitsInUse, stretched, walls, markers, numbered, openedPath, openNotes, dirty,
    // derived
    scaleFit, scale, wallMap, solves, placed, positions, markerNumber, earlierIds, problems,
    // walls
    wallStart, selectedWall, wallClick, cancelWall, moveWallEnd, refitWall, setWallLength, setWallUnit, wallUsers, deleteWall,
    // markers
    draft, rowParse, draftMeasurements, draftSolve, draftBlocked, startDraft, openMarker, cancelDraft,
    patchRow, setRowUnit, tidyRow, moveGuess, setRowRef, addRow, removeRow, commitDraft, markerUsers, deleteMarker, patchDraft,
    // units + files
    setDefaultUnit, showAllIn, toProject, markSaved, newSet, openFile, plan, planError, refreshPlan, save,
  };
});
