<template>
  <div class="room">
    <div class="side">
      <HelpCard
        title="The room"
        :steps="builder.roomSource === 'saved' ? [
          'Choose the folder a room was saved in - everything is filled in.',
          'Check the preview: the outline and the entry zones should sit on the walls and doors.',
          'Change the points in the Map step if needed. Saving writes the changed files back.',
        ] : [
          'Pick the clean map, and the map to click points on if it has markers.',
          'Pick the camera view: a video and a frame, or a frame image.',
          'Name the room. Its files are saved as <name>_* in the room folder.',
          'Press Next to mark the points.',
        ]"
        why="People are placed on the map through the camera points. Entries are detected in the entry zones, and wall distance is measured from the outline. The room's files can be reused by other configs."
      />

      <section class="card">
        <div class="tabs">
          <button type="button" :class="{ active: builder.roomSource === 'saved' }" @click="chooseSaved">
            Use a saved room
          </button>
          <button type="button" :class="{ active: builder.roomSource === 'new' }" @click="chooseNew">
            Map a new room
          </button>
        </div>

        <template v-if="builder.roomSource === 'saved'">
          <PathField
            id="saved-folder"
            label="Room folder"
            :modelValue="builder.savedFolder"
            kind="folder"
            placeholder="Folder with <name>_mapping.txt, <name>_map.png, ..."
            :error="builder.roomLoadError"
            :status="builder.roomMessage"
            @update:modelValue="onSavedFolder"
          />
          <div v-if="builder.savedNames.length > 1" class="row">
            <label for="saved-name">Rooms in this folder</label>
            <select id="saved-name" class="text" :value="builder.room.name" @change="onPickName(($event.target as HTMLSelectElement).value)">
              <option value="" disabled>Pick a room...</option>
              <option v-for="n in builder.savedNames" :key="n" :value="n">{{ n }}</option>
            </select>
          </div>
          <ul v-if="builder.roomNotes.length" class="notes">
            <li v-for="n in builder.roomNotes" :key="n">{{ n }}</li>
          </ul>
        </template>
        <p v-else class="muted small">
          Start from empty points. Pick the maps and the camera view below, then mark the points in the Map step.
        </p>
      </section>

      <section class="card">
        <h3>Room</h3>
        <div class="row">
          <label for="room-name">Room name</label>
          <input
            id="room-name"
            class="text"
            type="text"
            spellcheck="false"
            placeholder="e.g. Iguana"
            :value="builder.room.name"
            @change="setName(($event.target as HTMLInputElement).value)"
          />
          <p class="help">Its files are named {{ prefix }}_map{{ mapExt }}, {{ prefix }}_mapping.txt, ...</p>
        </div>
        <PathField
          id="room-folder"
          label="Room folder"
          :modelValue="builder.room.folder"
          kind="folder"
          placeholder="Where the room's files are saved"
          help="Rooms can share a folder: their files have different names."
          @update:modelValue="setFolder"
        />
      </section>

      <section class="card">
        <h3>Maps</h3>
        <PathField
          id="clean-map"
          label="Clean map"
          :modelValue="builder.room.clean_map"
          :kind="{ name: 'Image', extensions: IMAGE_EXTS }"
          help="Top-down map without markers. The engine draws on it; it is saved with the room."
          :error="builder.mapError.clean"
          :status="sizeText(builder.mapSize.clean)"
          @update:modelValue="(v) => builder.setCleanMap(v)"
        />
        <PathField
          id="picking-map"
          label="Map to pick points on (optional)"
          :modelValue="builder.room.picking_map === builder.room.clean_map ? '' : builder.room.picking_map"
          :kind="{ name: 'Image', extensions: IMAGE_EXTS }"
          placeholder="Same as the clean map"
          help="The map with the floor markers, e.g. a *_markers.png from Map Markers (clicks then snap to its markers). Same size as the clean map."
          :error="builder.mapError.picking || builder.sizeMismatch"
          :status="builder.room.picking_map && builder.room.picking_map !== builder.room.clean_map ? pickingText : ''"
          @update:modelValue="(v) => builder.setPickingMap(v)"
        />
      </section>

      <section class="card">
        <h3>Camera view</h3>
        <div class="tabs small-tabs">
          <button type="button" :class="{ active: camMode === 'video' }" @click="camMode = 'video'">Video</button>
          <button type="button" :class="{ active: camMode === 'image' }" @click="camMode = 'image'">Frame image</button>
        </div>
        <template v-if="camMode === 'video'">
          <PathField
            id="camera-video"
            label="Video"
            :modelValue="builder.room.camera_video"
            :kind="{ name: 'Video', extensions: VIDEO_EXTS }"
            :error="builder.room.camera_video ? builder.cameraError : ''"
            @update:modelValue="(v) => builder.setCameraVideo(v)"
          />
          <div v-if="builder.cameraFrames > 0" class="row">
            <label for="camera-frame">Frame</label>
            <div class="frame-row">
              <input
                id="camera-frame"
                type="range"
                :min="0"
                :max="Math.max(0, builder.cameraFrames - 1)"
                :value="builder.room.camera_frame"
                @change="builder.setCameraFrame(Number(($event.target as HTMLInputElement).value))"
              />
              <span class="frame-readout">{{ builder.room.camera_frame + 1 }} / {{ builder.cameraFrames }}</span>
            </div>
          </div>
        </template>
        <PathField
          v-else
          id="camera-image"
          label="Frame image"
          :modelValue="builder.room.camera_image"
          :kind="{ name: 'Image', extensions: IMAGE_EXTS }"
          :error="builder.room.camera_image ? builder.cameraError : ''"
          @update:modelValue="(v) => builder.setCameraImage(v)"
        />
        <p class="help">The camera points are clicked on this view. Use a frame where the floor and doors are clear.</p>
        <img v-if="builder.cameraSrc" class="cam-thumb" :src="builder.cameraSrc" alt="Camera view" />
      </section>
    </div>

    <div class="preview">
      <MapperCanvas
        :src="builder.cleanSrc || builder.pickingSrc"
        title="Preview"
        hint="Drag to pan, Ctrl + scroll to zoom."
        emptyText="Choose the clean map to see the preview."
        :readonly="true"
        :polylines="polylines"
        :markers="markers"
      />
      <div class="legend small">
        <span><i class="swatch" :style="{ background: OUTLINE_COLOR }" /> Room outline ({{ plural(builder.room.boundary.length, 'point') }})</span>
        <span><i class="swatch" :style="{ background: ZONE_COLOR }" /> Entry zones ({{ builder.room.entry_polygons.length }})</span>
        <span><i class="dot" /> Camera points ({{ builder.completePairs }})</span>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, watch } from 'vue';

import HelpCard from './HelpCard.vue';
import MapperCanvas from './MapperCanvas.vue';
import PathField from './PathField.vue';
import { useBuilderStore } from '@/stores/builder';
import { plural } from '@/utils/format';
import { OUTLINE_COLOR, pairPalette, ZONE_COLOR } from '@/utils/palette';

const IMAGE_EXTS = ['png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff', 'webp'];
const VIDEO_EXTS = ['mp4', 'mov', 'avi', 'mkv', 'm4v', 'webm', 'wmv', 'mpg', 'mpeg', 'mts', 'm2ts', 'ts'];

const builder = useBuilderStore();

const camMode = ref<'video' | 'image'>(builder.room.camera_image ? 'image' : 'video');
watch(() => [builder.room.camera_video, builder.room.camera_image], () => {
  if (builder.room.camera_image) camMode.value = 'image';
  else if (builder.room.camera_video) camMode.value = 'video';
});

// Same rule as room_files.safe_name; the placeholder itself is shown as-is.
const prefix = computed(() => {
  const name = builder.room.name.trim();
  return name ? name.replace(/[^A-Za-z0-9._-]/g, '_') : '<name>';
});
const mapExt = computed(() => {
  const m = /\.[A-Za-z0-9]+$/.exec(builder.room.clean_map.trim());
  return m ? m[0].toLowerCase() : '.png';
});

function sizeText(size: [number, number] | null): string {
  return size ? `${size[0]} x ${size[1]} pixels.` : '';
}

const pickingText = computed(() => {
  const size = sizeText(builder.mapSize.picking);
  const n = builder.pickingMarkers.length;
  return n ? `${size} ${n} marker${n === 1 ? '' : 's'}: map clicks snap to them.` : size;
});

function confirmDiscard(): boolean {
  return !builder.roomEdited || window.confirm('Discard the changes made to this room\'s points?');
}

async function onSavedFolder(v: string): Promise<void> {
  if (!confirmDiscard()) return;
  await builder.loadRoomFolder(v);
}

async function onPickName(name: string): Promise<void> {
  if (!confirmDiscard()) return;
  await builder.loadRoomFolder(builder.savedFolder, name);
}

function chooseSaved(): void {
  builder.roomSource = 'saved';
}

async function chooseNew(): Promise<void> {
  if (builder.roomSource === 'new') return;
  const r = builder.room;
  const hasData = r.pairs.length || r.entry_polygons.length || r.boundary.length || r.clean_map;
  if (hasData && !window.confirm('Start a new room? The current room is cleared (its saved files stay as they are).')) return;
  builder.roomSource = 'new';
  await builder.startNewRoom();
}

function setName(v: string): void {
  builder.room = { ...builder.room, name: v.trim() };
}

function setFolder(v: string): void {
  builder.room = { ...builder.room, folder: v.trim() };
}

const polylines = computed(() => [
  ...builder.room.entry_polygons.map((poly) => ({ points: poly, closed: true, color: ZONE_COLOR, width: 2.5 })),
  ...(builder.room.boundary.length ? [{ points: builder.room.boundary, closed: true, color: OUTLINE_COLOR, width: 2.5 }] : []),
]);

const markers = computed(() => builder.room.pairs
  .map((p, i) => (p.mx != null && p.my != null
    ? { x: p.mx, y: p.my, label: String(i + 1), color: pairPalette[i % pairPalette.length], radius: 5 }
    : null))
  .filter((m): m is NonNullable<typeof m> => m != null));
</script>

<style scoped>
.room {
  display: grid;
  grid-template-columns: minmax(360px, 440px) 1fr;
  gap: 16px;
  padding: 14px 16px;
  height: 100%;
  min-height: 0;
}
.side {
  display: flex;
  flex-direction: column;
  gap: 12px;
  overflow: auto;
  min-height: 0;
  padding-right: 4px;
}
.card {
  background: var(--color-bg-elev);
  border: 1px solid var(--color-border);
  border-radius: 6px;
  padding: 14px 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.card h3 {
  margin: 0;
  font-size: 0.88em;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--color-muted);
}
.tabs {
  display: inline-flex;
  border: 1px solid var(--color-border);
  border-radius: 6px;
  overflow: hidden;
  align-self: flex-start;
}
.tabs button {
  background: transparent;
  color: var(--color-muted);
  border: none;
  padding: 6px 14px;
  font-size: 0.88em;
  cursor: pointer;
  border-right: 1px solid var(--color-border);
}
.tabs button:last-child { border-right: none; }
.tabs button.active { background: var(--color-accent); color: var(--color-bg); font-weight: 600; }
.small-tabs button { padding: 4px 12px; font-size: 0.84em; }
.row {
  display: grid;
  gap: 6px;
}
.row label {
  font-size: 0.78em;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--color-muted);
}
.text {
  background: var(--color-bg-deep);
  color: var(--color-text);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 6px 8px;
  font-size: 0.88em;
}
.text:focus { outline: none; box-shadow: var(--focus-ring); }
.help {
  margin: 0;
  font-size: 0.82em;
  color: var(--color-muted);
}
.notes {
  margin: 0;
  padding-left: 18px;
  font-size: 0.84em;
  color: var(--color-warning);
}
.frame-row {
  display: flex;
  align-items: center;
  gap: 10px;
}
.frame-row input { flex: 1; }
.frame-readout {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.82em;
  color: var(--color-text-secondary);
  white-space: nowrap;
}
.cam-thumb {
  width: 100%;
  max-height: 180px;
  object-fit: contain;
  background: var(--color-bg-deep);
  border: 1px solid var(--color-border);
  border-radius: 4px;
}
.preview {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-height: 0;
  min-width: 0;
}
.preview > :first-child { flex: 1; min-height: 0; }
.legend {
  display: flex;
  gap: 16px;
  color: var(--color-muted);
}
.swatch {
  display: inline-block;
  width: 14px;
  height: 3px;
  vertical-align: middle;
  margin-right: 4px;
  border-radius: 2px;
}
.dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #ef4444;
  border: 1px solid #fff;
  vertical-align: middle;
  margin-right: 4px;
}
.muted { color: var(--color-muted); }
.small { font-size: 0.85em; }
</style>
