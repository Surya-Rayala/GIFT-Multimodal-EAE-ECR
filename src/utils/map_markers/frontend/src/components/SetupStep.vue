<template>
  <div class="page">
    <div class="page-grid">
      <HelpCard
        title="Start a marker set"
        :steps="[
          'New: choose the clean map (the floor plan without markers).',
          'Or open a saved marker set (*_markers.json) to change it. Projects from the old Scaled Point Viewer open too.',
          'Choose the unit you measured in. Lengths in other units can still be typed in any field.',
        ]"
        why="Map Markers places the room's floor markers on the map from tape measurements. The marked map it saves is the map to pick points on in the Config Builder, where clicks snap to the markers."
      />

      <form class="form" @submit.prevent>
        <div class="row">
          <label>Start from</label>
          <div class="tabs">
            <button type="button" :class="{ active: mode === 'new' }" @click="chooseNew">New marker set</button>
            <button type="button" :class="{ active: mode === 'open' }" @click="mode = 'open'">Open saved</button>
          </div>
        </div>

        <template v-if="mode === 'open'">
          <PathField
            id="open-path"
            label="Marker set"
            :modelValue="openPath"
            :kind="{ name: 'Marker set (JSON)', extensions: ['json'] }"
            :error="openError"
            :status="openStatus"
            placeholder="A *_markers.json (or an old *_scaler_project.json)"
            @update:modelValue="onOpen"
          />
          <p v-for="n in store.openNotes" :key="n" class="note">{{ n }}</p>
        </template>

        <div class="divider" />

        <PathField
          id="map-path"
          label="Map image"
          :modelValue="store.mapPath"
          :kind="{ name: 'Image', extensions: IMAGE_EXTS }"
          :error="store.mapError"
          :status="mapStatus"
          help="The clean floor plan: no markers on it. Every marker is placed in its pixels."
          @update:modelValue="onMap"
        />
        <div v-if="store.mapSize" class="preview">
          <img :src="imageUrl(store.mapPath)" alt="Map preview" />
        </div>

        <div class="row">
          <label>Unit you measured in</label>
          <div class="tabs">
            <button
              v-for="u in UNITS"
              :key="u"
              type="button"
              :class="{ active: store.unit === u }"
              @click="store.setDefaultUnit(u)"
            >
              {{ UNIT_LABEL[u] }}
            </button>
          </div>
          <p class="help">
            New lengths start in this unit. Each length has its own unit box, so walls and markers measured in
            different units mix freely; new ones start in the unit used last. ft-in has a feet box and an inch
            box: inches past 12 carry into feet (30 in the inch box is 2' 6") and decimal feet become inches
            (12.5 in the feet box is 12' 6"). Text with units works in any box: 12' 6", 150", 3.2 m, 320 cm,
            3200 mm.
          </p>
          <button v-if="mixed" class="show-all" type="button" @click="store.showAllIn(store.unit)">
            Show every length in {{ UNIT_LABEL[store.unit] }}
          </button>
        </div>
      </form>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue';

import HelpCard from './HelpCard.vue';
import PathField from './PathField.vue';
import { imageUrl, message } from '@/api/client';
import { useMarkersStore } from '@/stores/markers';
import { useUIStore } from '@/stores/ui';
import { UNIT_LABEL, UNITS } from '@/utils/units';

const IMAGE_EXTS = ['png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff', 'webp'];

const store = useMarkersStore();
const ui = useUIStore();

const mode = ref<'new' | 'open'>(store.openedPath ? 'open' : 'new');

/** Some typed lengths show in another unit than the one chosen here. */
const mixed = computed(() => [...store.unitsInUse].some((u) => u !== store.unit));
const openPath = ref(store.openedPath);
const openError = ref('');

const openStatus = computed(() => {
  if (!store.openedPath) return '';
  const n = store.markers.length;
  return `Opened: ${store.walls.length} wall${store.walls.length === 1 ? '' : 's'}, ${n} marker${n === 1 ? '' : 's'}.`;
});

const mapStatus = computed(() => {
  if (!store.mapSize) return '';
  const size = `${store.mapSize[0]} x ${store.mapSize[1]} px`;
  if (store.linesState === 'loading') return `${size}. Finding the map's lines...`;
  if (store.linesState === 'ready') {
    if (store.linesNote) return `${size}. ${store.linesNote}`;
    const n = store.mapLines.lines.length;
    return `${size}. ${n} line${n === 1 ? '' : 's'} found: wall ends snap to their corners.`;
  }
  if (store.linesState === 'error') return `${size}. ${store.linesNote}`;
  return size;
});

function confirmDiscard(): boolean {
  return !store.dirty || !(store.walls.length || store.markers.length)
    || window.confirm('Discard the walls and markers you have not saved?');
}

async function chooseNew(): Promise<void> {
  if (mode.value === 'new') return;
  if (store.openedPath && !confirmDiscard()) return;
  mode.value = 'new';
  openPath.value = '';
  openError.value = '';
  if (store.openedPath) {
    await store.newSet();
    ui.reset();
  }
}

async function onOpen(path: string): Promise<void> {
  openError.value = '';
  if (!path) return;
  if (!confirmDiscard()) return;
  openPath.value = path;
  try {
    await store.openFile(path);
    ui.reset();
    ui.visitAll();
  } catch (e) {
    openError.value = message(e);
  }
}

async function onMap(path: string): Promise<void> {
  await store.setMap(path);
}
</script>

<style scoped>
.page {
  padding: 18px;
  overflow: auto;
  height: 100%;
}
.page-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 18px;
  max-width: 760px;
  margin: 0 auto;
}
@media (min-width: 900px) {
  .page-grid {
    grid-template-columns: 300px 1fr;
    max-width: 1100px;
    align-items: start;
  }
}
.form {
  background: var(--color-bg-elev);
  border: 1px solid var(--color-border);
  border-radius: 6px;
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.row {
  display: grid;
  gap: 6px;
}
.row > label {
  font-size: 0.78em;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--color-muted);
}
.tabs {
  display: inline-flex;
  border: 1px solid var(--color-border);
  border-radius: 6px;
  overflow: hidden;
  width: fit-content;
}
.tabs button {
  background: transparent;
  color: var(--color-muted);
  border: none;
  border-right: 1px solid var(--color-border);
  padding: 6px 16px;
  font-size: 0.88em;
  cursor: pointer;
}
.tabs button:last-child { border-right: none; }
.tabs button.active {
  background: var(--color-accent);
  color: var(--color-bg);
  font-weight: 600;
}
.divider {
  height: 1px;
  background: var(--color-border);
}
.help,
.note {
  margin: 0;
  font-size: 0.82em;
  color: var(--color-muted);
}
.note {
  padding: 6px 10px;
  background: var(--color-bg-deep);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  color: var(--color-text-secondary);
}
.preview {
  background: #fff;
  border: 1px solid var(--color-border);
  border-radius: 6px;
  overflow: hidden;
}
.preview img {
  display: block;
  width: 100%;
  max-height: 260px;
  object-fit: contain;
}
.show-all {
  justify-self: start;
  background: var(--color-bg-deep);
  color: var(--color-text);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 5px 12px;
  font-size: 0.85em;
  cursor: pointer;
}
.show-all:hover { border-color: var(--color-accent); }
</style>
