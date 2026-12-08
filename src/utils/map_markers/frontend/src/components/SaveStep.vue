<template>
  <div class="pane">
    <div class="side">
      <HelpCard
        title="Save the marker set"
        :steps="[
          'Choose the folder and a name; the files are named after it.',
          'Save writes the three files below. Files that exist are replaced only after you confirm.',
        ]"
        why="In the Config Builder (Room step), choose the _markers.png as the map to pick points on. Its clicks snap to these markers, so each camera point lands exactly on its marker."
      />

      <section class="card">
        <h3>Where</h3>
        <PathField
          id="save-folder"
          label="Save folder"
          :modelValue="store.folder"
          kind="folder"
          placeholder="Folder to save in (e.g. next to the map)"
          @update:modelValue="(v) => (store.folder = v)"
        />
        <div class="field">
          <label for="set-name">Name</label>
          <input
            id="set-name"
            class="text"
            type="text"
            spellcheck="false"
            :value="store.name"
            placeholder="e.g. building_a"
            @change="store.name = ($event.target as HTMLInputElement).value.trim()"
          />
        </div>
        <label class="check">
          <input type="checkbox" :checked="store.numbered" @change="store.numbered = ($event.target as HTMLInputElement).checked" />
          Number the markers on the image
        </label>
      </section>

      <section class="card">
        <h3>Files</h3>
        <p v-if="store.planError" class="notice bad">{{ store.planError }}</p>
        <ul v-else-if="store.plan" class="list files">
          <li v-for="f in store.plan.files" :key="f.kind">
            <span class="grow">
              <span class="mono fname">{{ baseName(f.path) }}</span>
              <span class="muted small">{{ KIND_TEXT[f.kind] }}</span>
            </span>
            <span class="badge" :class="f.exists ? 'warn' : 'ok'">{{ f.exists ? 'replace' : 'new' }}</span>
          </li>
        </ul>
        <p v-else class="muted small">Choose a folder and a name.</p>
      </section>

      <section class="card">
        <h3>Check</h3>
        <p class="small">
          {{ store.markers.length }} marker{{ store.markers.length === 1 ? '' : 's' }}
          ({{ measured }} measured{{ byHand ? `, ${byHand} by hand` : '' }}),
          {{ store.walls.length }} wall{{ store.walls.length === 1 ? '' : 's' }}.
        </p>
        <p v-for="p in store.problems" :key="p.id" class="notice" :class="{ bad: p.severe }">{{ p.text }}</p>
        <p v-if="!store.problems.length && store.markers.length" class="good small">Every marker is placed and its measurements agree.</p>
      </section>
    </div>

    <div class="main">
      <MapCanvas
        :src="mapSrc"
        emptyText="Choose the map in Setup."
        hint="The markers as they will be drawn on the saved image."
        :shapes="shapes"
        :scaleBar="null"
        cursor="default"
      />
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, watch } from 'vue';

import HelpCard from './HelpCard.vue';
import MapCanvas, { type Shape } from './MapCanvas.vue';
import PathField from './PathField.vue';
import './pane.css';
import { imageUrl } from '@/api/client';
import { useMarkersStore } from '@/stores/markers';
import type { Vec2 } from '@/utils/geometry';
import { MARKER, PROBLEM } from '@/utils/palette';

const KIND_TEXT: Record<string, string> = {
  image: 'the map with the markers',
  points: 'x, y per marker',
  project: 'reopen and edit here',
};

const store = useMarkersStore();
const mapSrc = computed(() => (store.mapSize ? imageUrl(store.mapPath) : ''));

const byHand = computed(() => store.markers.filter((m) => !m.measurements.length).length);
const measured = computed(() => store.markers.length - byHand.value);

const shapes = computed<Shape[]>(() =>
  store.markers.map((m, i) => {
    const s = store.solves.get(m.id);
    return {
      kind: 'dot',
      p: store.positions.get(m.id) as Vec2,
      color: s && !s.ok ? PROBLEM : MARKER,
      r: 4,
      label: store.numbered ? String(i + 1) : undefined,
    };
  }),
);

function baseName(p: string): string {
  return p.split(/[\\/]/).pop() || p;
}

let timer: ReturnType<typeof setTimeout> | null = null;
watch(() => [store.folder, store.name], () => {
  if (timer) clearTimeout(timer);
  timer = setTimeout(() => void store.refreshPlan(), 250);
});
onMounted(() => void store.refreshPlan());
</script>

<style scoped>
.field {
  display: grid;
  gap: 6px;
}
.field label {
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
  font-size: 0.9em;
}
.text:focus { outline: none; box-shadow: var(--focus-ring); }
.check {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.86em;
  color: var(--color-text-secondary);
  cursor: pointer;
}
.files li { align-items: flex-start; }
.files .grow { display: flex; flex-direction: column; gap: 1px; }
.fname { font-size: 0.95em; word-break: break-all; }
</style>
