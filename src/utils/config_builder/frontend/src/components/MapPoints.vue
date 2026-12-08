<template>
  <div class="map-pane">
    <div class="side">
      <HelpCard
        title="Match points on the camera and the map"
        :steps="[
          'Click a spot you can find on both: a floor corner, a door edge.',
          'Click the same spot on the map.',
          'Repeat at least 4 times, spread across the floor.',
          'Drag a point to fine-tune it.',
          'On a map from Map Markers, clicks snap to the nearest marker (blue ring).',
        ]"
        why="These pairs place every tracked person on the map. Well-spread pairs on the floor give the most accurate positions."
      />

      <div v-if="!builder.hasCamera" class="notice">
        <p>No camera view yet, so camera points can't be added or moved. The map side is shown.</p>
        <button class="secondary" type="button" @click="ui.goTo('room')">Choose it in Room</button>
      </div>
      <div v-else class="status-line" :class="{ awaiting: builder.expectedClick === 'map' }">
        <strong>Next:</strong>
        {{ builder.expectedClick === 'map' ? 'click the SAME spot on the map.' : 'click a spot on the camera view.' }}
      </div>

      <section class="card list-card">
        <h3>Pairs ({{ builder.completePairs }})</h3>
        <ol v-if="builder.room.pairs.length" class="pairs">
          <li v-for="(p, i) in builder.room.pairs" :key="i">
            <i class="dot" :style="{ background: color(i) }" />
            <span class="num">{{ i + 1 }}</span>
            <span class="coords">({{ p.fx }}, {{ p.fy }}) -> {{ p.mx == null ? '...' : `(${p.mx}, ${p.my})` }}</span>
            <button class="icon" type="button" title="Delete this pair" @click="builder.deletePair(i)">&times;</button>
          </li>
        </ol>
        <p v-else class="muted small">No pairs yet.</p>
        <div class="actions">
          <button class="secondary" type="button" :disabled="!builder.room.pairs.length" @click="builder.undoPair()">Undo</button>
          <button class="secondary" type="button" :disabled="!builder.room.pairs.length" @click="onClear">Clear all</button>
        </div>
      </section>
    </div>

    <div class="canvases">
      <MapperCanvas
        :src="builder.cameraSrc"
        title="Camera"
        emptyText="No camera view - choose a video or a frame image in the Room step."
        :markers="camMarkers"
        @pointClicked="onCameraClick"
        @pointMoved="onCameraMove"
      />
      <MapperCanvas
        :src="builder.pickingSrc"
        title="Map"
        emptyText="Choose the map in the Room step."
        :markers="mapMarkers"
        :snapPoints="builder.pickingMarkers"
        @pointClicked="onMapClick"
        @pointMoved="onMapMove"
      />
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue';

import HelpCard from './HelpCard.vue';
import MapperCanvas from './MapperCanvas.vue';
import { useBuilderStore } from '@/stores/builder';
import { useUIStore } from '@/stores/ui';
import { pairPalette } from '@/utils/palette';

const builder = useBuilderStore();
const ui = useUIStore();

const color = (i: number) => pairPalette[i % pairPalette.length];

const camMarkers = computed(() => builder.room.pairs.map((p, i) => ({
  x: p.fx, y: p.fy, label: String(i + 1), color: color(i), handleId: `cam:${i}`,
})));

const mapMarkers = computed(() => builder.room.pairs
  .map((p, i) => (p.mx != null && p.my != null
    ? { x: p.mx, y: p.my, label: String(i + 1), color: color(i), handleId: `map:${i}` }
    : null))
  .filter((m): m is NonNullable<typeof m> => m != null));

function onCameraClick(x: number, y: number): void {
  if (builder.hasCamera && builder.pickingSrc) builder.appendCameraPoint([x, y]);
}
function onMapClick(x: number, y: number): void {
  if (builder.hasCamera) builder.appendMapPoint([x, y]);
}
function onCameraMove(id: string, x: number, y: number): void {
  if (builder.hasCamera && id.startsWith('cam:')) builder.moveCameraPoint(Number(id.slice(4)), [x, y]);
}
function onMapMove(id: string, x: number, y: number): void {
  if (id.startsWith('map:')) builder.moveMapPoint(Number(id.slice(4)), [x, y]);
}
function onClear(): void {
  if (window.confirm('Clear all camera point pairs?')) builder.clearPairs();
}
</script>

<style scoped>
.canvases {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14px;
  min-height: 0;
  min-width: 0;
}
.pairs {
  list-style: none;
  margin: 0;
  padding: 0;
  max-height: 260px;
  overflow: auto;
  font-size: 0.86em;
}
.pairs li {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 3px 0;
  border-bottom: 1px solid var(--color-border);
}
.num { width: 18px; color: var(--color-text-secondary); font-weight: 600; }
.coords { flex: 1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.92em; }
</style>
