// Everything the config is built from: the schema (from the sidecar), the
// field values, the room (its maps, camera view and points), and where the
// file is saved. Steps edit their own slice; App.vue handles navigation and
// saving.

import { defineStore } from 'pinia';
import { computed, ref } from 'vue';

import {
  getSchema, imageSize, imageUrl, mapMarkers, openConfig, previewConfig, probeVideo, roomFolder, videoFrameUrl,
  type ConfigPayload,
} from '@/api/client';
import type {
  Field, FieldValue, MappingPair, OpenedConfig, Point, Preview, RoomPayload, RoomState, Schema,
} from '@/types/models';

function emptyRoom(): RoomState {
  return {
    folder: '', name: '', clean_map: '', picking_map: '', camera_video: '', camera_frame: 0,
    camera_image: '', pairs: [], entry_polygons: [], boundary: [],
  };
}

function message(e: unknown): string {
  return (e as Error)?.message || String(e);
}

type Size = [number, number];

export const useBuilderStore = defineStore('builder', () => {
  const schema = ref<Schema | null>(null);
  const schemaError = ref('');

  // Setup
  const saveDir = ref<string>((import.meta.env.VITE_INITIAL_PROJECT_DIR as string | undefined) ?? '');
  const filename = ref<string>('config.json');
  const opened = ref<OpenedConfig | null>(null);

  // Settings (schema fields) + keys kept as-is from an opened config
  const values = ref<Record<string, FieldValue>>({});
  const kept = ref<Record<string, unknown>>({});

  const fields = computed<Field[]>(() => schema.value?.fields ?? []);
  const fieldsFor = (step: string) => fields.value.filter((f) => f.step === step);

  function copy(v: FieldValue): FieldValue {
    return Array.isArray(v) ? [...v] : v;
  }

  function defaults(): Record<string, FieldValue> {
    return Object.fromEntries(fields.value.map((f) => [f.key, copy(f.default)]));
  }

  function isChanged(f: Field): boolean {
    return JSON.stringify(values.value[f.key]) !== JSON.stringify(f.default);
  }

  function resetField(f: Field): void {
    values.value[f.key] = copy(f.default);
  }

  async function loadSchema(): Promise<void> {
    try {
      schema.value = await getSchema();
      values.value = defaults();
      schemaError.value = '';
    } catch (e) {
      schemaError.value = `Could not reach the sidecar: ${message(e)}`;
    }
  }

  // ---- Room ----------------------------------------------------------------
  // 'saved': filled from a room folder (or an opened config); 'new': mapped here.

  const room = ref<RoomState>(emptyRoom());
  const roomSource = ref<'saved' | 'new'>('saved');
  const roomEdited = ref(false);

  const savedFolder = ref('');           // folder the room was loaded from
  const savedNames = ref<string[]>([]);  // rooms found in it
  const roomMessage = ref('');
  const roomNotes = ref<string[]>([]);
  const roomLoadError = ref('');

  const mapSize = ref<{ clean: Size | null; picking: Size | null }>({ clean: null, picking: null });
  const mapError = ref<{ clean: string; picking: string }>({ clean: '', picking: '' });
  const cameraFrames = ref(0);
  const cameraError = ref('');
  /** Markers on the picking map when it is a Map Markers image: map clicks snap to them. */
  const pickingMarkers = ref<Point[]>([]);

  /** The map the points are picked on (the clean map when none is set). */
  const pickingMap = computed(() => room.value.picking_map || room.value.clean_map);
  const pickingSrc = computed(() => (pickingMap.value && !mapError.value.picking && !(
    pickingMap.value === room.value.clean_map && mapError.value.clean)) ? imageUrl(pickingMap.value) : '');
  const cleanSrc = computed(() => (room.value.clean_map && !mapError.value.clean ? imageUrl(room.value.clean_map) : ''));
  const cameraSrc = computed(() => {
    if (room.value.camera_video && !cameraError.value) {
      return videoFrameUrl(room.value.camera_video, room.value.camera_frame);
    }
    if (room.value.camera_image && !cameraError.value) return imageUrl(room.value.camera_image);
    return '';
  });
  const hasCamera = computed(() => !!cameraSrc.value);

  function fromPayload(p: RoomPayload): RoomState {
    return {
      ...emptyRoom(),
      ...p,
      camera_frame: Number(p.camera_frame) || 0,
      pairs: (p.pairs || []).map(([fx, fy, mx, my]) => ({ fx, fy, mx, my })),
      entry_polygons: (p.entry_polygons || []).map((poly) => poly.map(([x, y]) => [x, y] as Point)),
      boundary: (p.boundary || []).map(([x, y]) => [x, y] as Point),
    };
  }

  function toPayload(r: RoomState): RoomPayload {
    return {
      ...r,
      pairs: r.pairs
        .filter((p) => p.mx != null && p.my != null)
        .map((p) => [p.fx, p.fy, p.mx as number, p.my as number]),
    };
  }

  async function checkMap(which: 'clean' | 'picking'): Promise<void> {
    const path = which === 'clean' ? room.value.clean_map : room.value.picking_map;
    mapSize.value = { ...mapSize.value, [which]: null };
    mapError.value = { ...mapError.value, [which]: '' };
    if (path) {
      try {
        const r = await imageSize(path);
        mapSize.value = { ...mapSize.value, [which]: [r.width, r.height] as Size };
      } catch (e) {
        mapError.value = { ...mapError.value, [which]: message(e) };
      }
    }
    await loadPickingMarkers();
  }

  async function loadPickingMarkers(): Promise<void> {
    const path = pickingMap.value;
    if (!path) {
      pickingMarkers.value = [];
      return;
    }
    try {
      const r = await mapMarkers(path);
      if (path === pickingMap.value) pickingMarkers.value = r.points;
    } catch {
      if (path === pickingMap.value) pickingMarkers.value = [];
    }
  }

  async function checkCamera(): Promise<void> {
    cameraError.value = '';
    cameraFrames.value = 0;
    const r = room.value;
    if (r.camera_video) {
      try {
        cameraFrames.value = (await probeVideo(r.camera_video)).frame_count;
        if (r.camera_frame >= cameraFrames.value) room.value = { ...r, camera_frame: 0 };
      } catch (e) {
        cameraError.value = message(e);
      }
    } else if (r.camera_image) {
      try {
        await imageSize(r.camera_image);
      } catch (e) {
        cameraError.value = message(e);
      }
    }
  }

  /** Replace the whole room (loaded or new) and check its images. */
  async function setRoom(next: RoomState): Promise<void> {
    room.value = next;
    roomEdited.value = false;
    entryDraft.value = [];
    await Promise.all([checkMap('clean'), checkMap('picking'), checkCamera()]);
  }

  async function setCleanMap(path: string): Promise<void> {
    // A picking map that only mirrored the clean map follows it.
    const followed = room.value.picking_map === room.value.clean_map;
    room.value = { ...room.value, clean_map: path.trim(), picking_map: followed ? '' : room.value.picking_map };
    await Promise.all([checkMap('clean'), checkMap('picking')]);
  }

  async function setPickingMap(path: string): Promise<void> {
    room.value = { ...room.value, picking_map: path.trim() };
    await checkMap('picking');
  }

  async function setCameraVideo(path: string): Promise<void> {
    room.value = { ...room.value, camera_video: path.trim(), camera_image: '', camera_frame: 0 };
    await checkCamera();
  }

  async function setCameraImage(path: string): Promise<void> {
    room.value = { ...room.value, camera_image: path.trim(), camera_video: '', camera_frame: 0 };
    await checkCamera();
  }

  function setCameraFrame(frame: number): void {
    const max = Math.max(0, cameraFrames.value - 1);
    room.value = { ...room.value, camera_frame: Math.max(0, Math.min(max, Math.round(frame))) };
  }

  /** Look in a room folder; with one room there (or ``name``), load it. */
  async function loadRoomFolder(folder: string, name = ''): Promise<void> {
    savedFolder.value = folder.trim();
    roomLoadError.value = '';
    roomMessage.value = '';
    roomNotes.value = [];
    if (!savedFolder.value) {
      savedNames.value = [];
      return;
    }
    try {
      const res = await roomFolder(savedFolder.value, name);
      savedFolder.value = res.folder;
      savedNames.value = res.names;
      if (!res.names.length) {
        roomLoadError.value = 'No saved room in this folder.';
        return;
      }
      if (!res.room) {
        roomMessage.value = `${res.names.length} rooms here - pick one.`;
        return;
      }
      await setRoom(fromPayload(res.room));
      roomNotes.value = res.notes;
      const missing = (['map', 'mapping', 'entry_polygons', 'room_boundary'] as const)
        .filter((k) => !res.found[k])
        .map((k) => ({ map: 'clean map', mapping: 'camera points', entry_polygons: 'entry zones',
          room_boundary: 'outline' })[k]);
      roomMessage.value = missing.length
        ? `Loaded room "${res.name}". Missing: ${missing.join(', ')}.`
        : `Loaded room "${res.name}".`;
    } catch (e) {
      roomLoadError.value = message(e);
    }
  }

  function defaultRoomName(): string {
    const stem = filename.value.replace(/\.json$/i, '').trim();
    return stem && stem.toLowerCase() !== 'config' ? stem : '';
  }

  /** Start mapping a room here: empty points, saved next to the config. */
  async function startNewRoom(): Promise<void> {
    await setRoom({ ...emptyRoom(), folder: saveDir.value, name: defaultRoomName() });
    savedFolder.value = '';
    savedNames.value = [];
    roomMessage.value = '';
    roomNotes.value = [];
    roomLoadError.value = '';
  }

  /** What still blocks the Room step (shown in the footer). */
  const roomMissing = computed<string[]>(() => {
    const r = room.value;
    const out: string[] = [];
    if (!r.clean_map) out.push('clean map');
    if (!r.name.trim()) out.push('room name');
    if (!r.folder.trim()) out.push('room folder');
    return out;
  });

  const sizeMismatch = computed(() => {
    const { clean, picking } = mapSize.value;
    if (!clean || !picking || !room.value.picking_map || room.value.picking_map === room.value.clean_map) return '';
    if (clean[0] === picking[0] && clean[1] === picking[1]) return '';
    return `The map to pick points on is ${picking[0]} x ${picking[1]} and the clean map is ` +
      `${clean[0]} x ${clean[1]}. They must be the same size.`;
  });

  const roomBlocked = computed(() => {
    if (roomMissing.value.length) return `Still needed: ${roomMissing.value.join(', ')}.`;
    if (mapError.value.clean) return 'The clean map could not be read.';
    if (mapError.value.picking) return 'The map to pick points on could not be read.';
    if (sizeMismatch.value) return 'The two maps must be the same size.';
    return '';
  });

  // ---- Map: camera points ----------------------------------------------------

  const expectedClick = computed<'camera' | 'map'>(() => {
    const last = room.value.pairs[room.value.pairs.length - 1];
    return last && last.mx == null ? 'map' : 'camera';
  });
  const completePairs = computed(() => room.value.pairs.filter((p) => p.mx != null && p.my != null).length);

  function setPairs(pairs: MappingPair[]): void {
    room.value = { ...room.value, pairs };
    roomEdited.value = true;
  }
  function appendCameraPoint(p: Point): void {
    if (expectedClick.value !== 'camera') return;
    setPairs([...room.value.pairs, { fx: p[0], fy: p[1], mx: null, my: null }]);
  }
  function appendMapPoint(p: Point): void {
    if (expectedClick.value !== 'map') return;
    const pairs = [...room.value.pairs];
    pairs[pairs.length - 1] = { ...pairs[pairs.length - 1], mx: p[0], my: p[1] };
    setPairs(pairs);
  }
  function undoPair(): void {
    setPairs(room.value.pairs.slice(0, -1));
  }
  function deletePair(idx: number): void {
    setPairs(room.value.pairs.filter((_, i) => i !== idx));
  }
  function clearPairs(): void {
    setPairs([]);
  }
  function moveCameraPoint(idx: number, p: Point): void {
    setPairs(room.value.pairs.map((q, i) => (i === idx ? { ...q, fx: p[0], fy: p[1] } : q)));
  }
  function moveMapPoint(idx: number, p: Point): void {
    setPairs(room.value.pairs.map((q, i) => (i === idx && q.mx != null ? { ...q, mx: p[0], my: p[1] } : q)));
  }

  // ---- Map: entry zones ------------------------------------------------------

  const entryDraft = ref<Point[]>([]);

  function setZones(zones: Point[][]): void {
    room.value = { ...room.value, entry_polygons: zones };
    roomEdited.value = true;
  }
  function entryAddPoint(p: Point): void {
    entryDraft.value = [...entryDraft.value, p];
  }
  function entryUndo(): void {
    entryDraft.value = entryDraft.value.slice(0, -1);
  }
  function entryConfirm(): boolean {
    if (entryDraft.value.length < 3) return false;
    setZones([...room.value.entry_polygons, entryDraft.value]);
    entryDraft.value = [];
    return true;
  }
  function entryDiscardDraft(): void {
    entryDraft.value = [];
  }
  function entryDelete(idx: number): void {
    setZones(room.value.entry_polygons.filter((_, i) => i !== idx));
  }
  function entryClear(): void {
    entryDraft.value = [];
    setZones([]);
  }
  /** Move a vertex: of a saved zone (zone >= 0) or of the draft (zone = -1). */
  function entryMovePoint(zone: number, idx: number, p: Point): void {
    if (zone < 0) {
      entryDraft.value = entryDraft.value.map((q, i) => (i === idx ? p : q));
      return;
    }
    setZones(room.value.entry_polygons.map((poly, z) => (z === zone ? poly.map((q, i) => (i === idx ? p : q)) : poly)));
  }

  // ---- Map: room outline -----------------------------------------------------

  function setOutline(points: Point[]): void {
    room.value = { ...room.value, boundary: points };
    roomEdited.value = true;
  }
  function outlineAdd(p: Point): void {
    setOutline([...room.value.boundary, p]);
  }
  function outlineUndo(): void {
    setOutline(room.value.boundary.slice(0, -1));
  }
  function outlineMove(idx: number, p: Point): void {
    setOutline(room.value.boundary.map((q, i) => (i === idx ? p : q)));
  }
  function outlineClear(): void {
    setOutline([]);
  }

  /** What still blocks the Map step (shown in the footer and on the tabs). */
  const mapMissing = computed<string[]>(() => {
    const r = room.value;
    const out: string[] = [];
    if (expectedClick.value === 'map') out.push('the map point of the last camera point');
    if (completePairs.value < 4) out.push(`${4 - completePairs.value} more camera point pair${4 - completePairs.value === 1 ? '' : 's'}`);
    if (entryDraft.value.length) out.push('confirm or discard the entry-zone draft');
    else if (!r.entry_polygons.length) out.push('an entry zone');
    if (r.boundary.length < 3) out.push('the room outline (3+ points)');
    return out;
  });

  // ---- Setup ---------------------------------------------------------------

  async function openExisting(path: string): Promise<void> {
    const cfg = await openConfig(path);
    opened.value = cfg;
    values.value = { ...defaults(), ...cfg.values };
    kept.value = { ...cfg.kept };
    saveDir.value = cfg.folder;
    filename.value = cfg.filename;
    roomSource.value = 'saved';
    savedFolder.value = cfg.room.folder;
    savedNames.value = [];
    roomMessage.value = `Filled from ${cfg.filename}.`;
    roomNotes.value = [];
    roomLoadError.value = '';
    await setRoom(fromPayload(cfg.room));
  }

  function startNew(): void {
    opened.value = null;
    values.value = defaults();
    kept.value = {};
    room.value = emptyRoom();
    roomSource.value = 'saved';
    roomEdited.value = false;
    entryDraft.value = [];
    savedFolder.value = '';
    savedNames.value = [];
    roomMessage.value = '';
    roomNotes.value = [];
    roomLoadError.value = '';
    mapSize.value = { clean: null, picking: null };
    mapError.value = { clean: '', picking: '' };
    pickingMarkers.value = [];
    cameraFrames.value = 0;
    cameraError.value = '';
  }

  // ---- Save ----------------------------------------------------------------

  const preview = ref<Preview | null>(null);
  const previewError = ref('');

  async function refreshPreview(): Promise<void> {
    try {
      preview.value = await previewConfig(payload());
      previewError.value = '';
    } catch (e) {
      preview.value = null;
      previewError.value = message(e);
    }
  }

  function payload(overwrite = false): ConfigPayload {
    return {
      save_dir: saveDir.value,
      filename: filename.value,
      values: values.value,
      room: toPayload(room.value),
      kept: kept.value,
      overwrite,
    };
  }

  function reset(): void {
    startNew();
    preview.value = null;
    filename.value = 'config.json';
  }

  return {
    schema, schemaError, fields, fieldsFor, isChanged, resetField, loadSchema,
    saveDir, filename, opened, openExisting, startNew,
    room, roomSource, roomEdited, savedFolder, savedNames, roomMessage, roomNotes, roomLoadError,
    mapSize, mapError, cameraFrames, cameraError, pickingMap, pickingSrc, cleanSrc, cameraSrc, hasCamera, pickingMarkers,
    setCleanMap, setPickingMap, setCameraVideo, setCameraImage, setCameraFrame, loadRoomFolder,
    startNewRoom, roomMissing, sizeMismatch, roomBlocked,
    expectedClick, completePairs, appendCameraPoint, appendMapPoint, undoPair, deletePair, clearPairs,
    moveCameraPoint, moveMapPoint,
    entryDraft, entryAddPoint, entryUndo, entryConfirm, entryDiscardDraft, entryDelete, entryClear, entryMovePoint,
    outlineAdd, outlineUndo, outlineMove, outlineClear, mapMissing,
    values, kept, preview, previewError, refreshPreview, payload, reset,
  };
});
