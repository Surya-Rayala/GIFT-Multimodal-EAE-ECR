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
import { convert, lengthText, parseLength, type Unit } from '@/utils/units';

/** One measurement row of the marker being edited. */
export interface Row {
  ref: Ref | null;
  /** The distance as typed (any unit; see utils/units.ts). */
  text: string;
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
  const unit = ref<Unit>('ft');
  const stretched = ref(false);
  const walls = ref<Wall[]>([]);
  const markers = ref<Marker[]>([]);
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

  const rowParse = computed(() => (draft.value?.rows ?? []).map((r) => parseLength(r.text, unit.value)));

  /** The rows that count: a reference and a valid distance. */
  const draftMeasurements = computed<Measurement[]>(() => {
    const d = draft.value;
    if (!d) return [];
    const out: Measurement[] = [];
    d.rows.forEach((r, i) => {
      const v = rowParse.value[i].value;
      if (r.ref && v != null) out.push({ ref: r.ref, distance: v, side: r.side });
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
      if (r.text.trim() && !r.ref) return `Measurement ${letter}: click what it was measured from.`;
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
    const w: Wall = { id: wallSeq++, a, b, length: null };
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

  function setWallLength(id: number, length: number | null): void {
    walls.value = walls.value.map((w) => (w.id === id ? { ...w, length: length != null && length > 0 ? length : null } : w));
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
  function rowsFor(p: Vec2): Row[] {
    const near = nearestWalls(walls.value, p);
    const rows: Row[] = near.map((w) => ({ ref: { kind: 'wall', id: w.id }, text: '', side: sideOf(w, p) }));
    while (rows.length < 2) rows.push({ ref: null, text: '', side: 1 });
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
    const rows: Row[] = m.measurements.map((x) => ({ ref: x.ref, text: lengthText(x.distance), side: x.side }));
    if (!rows.length) rows.push({ ref: null, text: '', side: 1 }, { ref: null, text: '', side: 1 });
    draft.value = { editingId: id, guess: positions.value.get(id) ?? m.guess, rows, picking: null };
  }

  function cancelDraft(): void {
    draft.value = null;
  }

  function patchDraft(patch: Partial<Draft>): void {
    if (draft.value) draft.value = { ...draft.value, ...patch };
  }

  function patchRow(i: number, patch: Partial<Row>): void {
    if (!draft.value) return;
    patchDraft({ rows: draft.value.rows.map((r, k) => (k === i ? { ...r, ...patch } : r)) });
  }

  /** Move the rough spot. Untouched rows re-pick the nearest walls; walls
   * already chosen keep their side only if the spot stays on it. */
  function moveGuess(p: Vec2): void {
    const d = draft.value;
    if (!d) return;
    const untouched = d.rows.every((r) => !r.text.trim());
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
    patchDraft({ rows: [...d.rows, { ref: null, text: '', side: 1 }], picking: d.rows.length });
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
    const marker: Marker = {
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

  // --- unit ------------------------------------------------------------
  /** Change the unit; every length and distance converts with it. */
  function setUnit(next: Unit): void {
    const prev = unit.value;
    if (next === prev) return;
    const k = convert(1, prev, next);
    walls.value = walls.value.map((w) => ({ ...w, length: w.length == null ? null : w.length * k }));
    markers.value = markers.value.map((m) => ({
      ...m,
      measurements: m.measurements.map((x) => ({ ...x, distance: x.distance * k })),
    }));
    if (draft.value) {
      patchDraft({
        rows: draft.value.rows.map((r) => {
          const v = parseLength(r.text, prev).value;
          return v == null ? r : { ...r, text: lengthText(v * k) };
        }),
      });
    }
    unit.value = next;
  }

  // --- files -----------------------------------------------------------
  function toProject(): ProjectFile {
    return {
      name: name.value,
      map: mapPath.value,
      map_size: mapSize.value,
      unit: unit.value,
      stretched: stretched.value,
      walls: walls.value.map((w) => ({ id: w.id, a: w.a, b: w.b, length: w.length })),
      markers: markers.value.map((m) => {
        const p = positions.value.get(m.id) ?? m.guess;
        return { id: m.id, x: p[0], y: p[1], guess: m.guess, measurements: m.measurements };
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
    unit.value = p.unit;
    stretched.value = p.stretched;
    walls.value = p.walls.map((w) => ({ id: w.id, a: w.a, b: w.b, length: w.length }));
    markers.value = p.markers.map((m) => ({
      id: m.id,
      guess: m.guess,
      measurements: m.measurements.map((x) => ({ ref: x.ref, distance: x.distance, side: x.side ?? 1 })),
    }));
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
        out.push({ id: m.id, text: `Marker ${n}: its measurements disagree by up to ${s.worst.toFixed(2)} ${unit.value}.`, severe: false });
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
    folder, name, unit, stretched, walls, markers, numbered, openedPath, openNotes, dirty,
    // derived
    scaleFit, scale, wallMap, solves, placed, positions, markerNumber, earlierIds, problems,
    // walls
    wallStart, selectedWall, wallClick, cancelWall, moveWallEnd, refitWall, setWallLength, wallUsers, deleteWall,
    // markers
    draft, rowParse, draftMeasurements, draftSolve, draftBlocked, startDraft, openMarker, cancelDraft,
    patchRow, moveGuess, setRowRef, addRow, removeRow, commitDraft, markerUsers, deleteMarker, patchDraft,
    // unit + files
    setUnit, toProject, markSaved, newSet, openFile, plan, planError, refreshPlan, save,
  };
});
