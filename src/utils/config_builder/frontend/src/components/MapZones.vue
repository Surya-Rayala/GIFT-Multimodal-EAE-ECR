<template>
  <div class="map-pane">
    <div class="side">
      <HelpCard
        title="Mark the entry zones"
        :steps="[
          'Click around the door region on the map, point by point.',
          'Press Confirm zone - it closes by itself. Repeat for each door.',
          'Drag any corner to fine-tune a zone.',
        ]"
        why="Anyone inside an entry zone is at the door: entries, and so every entry metric, are detected here."
      />

      <section class="card">
        <h3>Zones ({{ builder.room.entry_polygons.length }})</h3>
        <ol v-if="builder.room.entry_polygons.length" class="zones">
          <li v-for="(z, i) in builder.room.entry_polygons" :key="i">
            <span>Zone {{ i + 1 }}</span>
            <span class="muted small">{{ plural(z.length, 'point') }}</span>
            <button class="icon" type="button" title="Delete this zone" @click="builder.entryDelete(i)">&times;</button>
          </li>
        </ol>
        <p v-else class="muted small">No zones yet.</p>
        <div class="actions">
          <button class="secondary" type="button" :disabled="!builder.room.entry_polygons.length && !builder.entryDraft.length" @click="onClear">Clear all</button>
        </div>
      </section>

      <section class="card">
        <h3>Drawing</h3>
        <p class="small" :class="builder.entryDraft.length ? '' : 'muted'">
          {{ builder.entryDraft.length ? `${plural(builder.entryDraft.length, 'point')} - Confirm when the zone is complete.` : 'Click on the map to start a zone.' }}
        </p>
        <div class="actions">
          <button class="primary" type="button" :disabled="builder.entryDraft.length < 3" @click="builder.entryConfirm()">Confirm zone</button>
          <button class="secondary" type="button" :disabled="!builder.entryDraft.length" @click="builder.entryUndo()">Undo point</button>
          <button class="secondary" type="button" :disabled="!builder.entryDraft.length" @click="builder.entryDiscardDraft()">Discard</button>
        </div>
      </section>
    </div>

    <div class="main">
      <MapperCanvas
        :src="builder.pickingSrc"
        title="Map"
        hint="Click to add a point. Drag a corner to move it."
        emptyText="Choose the map in the Room step."
        :markers="markers"
        :polylines="polylines"
        @pointClicked="(x, y) => builder.entryAddPoint([x, y])"
        @pointMoved="onMove"
      />
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue';

import HelpCard from './HelpCard.vue';
import MapperCanvas from './MapperCanvas.vue';
import { useBuilderStore } from '@/stores/builder';
import { plural } from '@/utils/format';
import { CONTEXT_COLOR, DRAFT_COLOR, ZONE_COLOR } from '@/utils/palette';

const builder = useBuilderStore();

const polylines = computed(() => [
  ...(builder.room.boundary.length ? [{ points: builder.room.boundary, closed: true, color: CONTEXT_COLOR, width: 1.5 }] : []),
  ...builder.room.entry_polygons.map((poly) => ({ points: poly, closed: true, color: ZONE_COLOR, width: 2.5 })),
  ...(builder.entryDraft.length ? [{ points: builder.entryDraft, closed: false, color: DRAFT_COLOR, width: 2.5 }] : []),
]);

const markers = computed(() => [
  ...builder.room.entry_polygons.flatMap((poly, z) => poly.map(([x, y], i) => ({
    x, y, color: ZONE_COLOR, radius: 4, handleId: `z:${z}:${i}`,
  }))),
  ...builder.entryDraft.map(([x, y], i) => ({
    x, y, label: String(i + 1), color: DRAFT_COLOR, handleId: `d:${i}`,
  })),
]);

function onMove(id: string, x: number, y: number): void {
  const parts = id.split(':');
  if (parts[0] === 'z') builder.entryMovePoint(Number(parts[1]), Number(parts[2]), [x, y]);
  else if (parts[0] === 'd') builder.entryMovePoint(-1, Number(parts[1]), [x, y]);
}

function onClear(): void {
  if (window.confirm('Clear all entry zones (and the one being drawn)?')) builder.entryClear();
}
</script>

<style scoped>
.zones {
  list-style: none;
  margin: 0;
  padding: 0;
  font-size: 0.88em;
}
.zones li {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 3px 0;
  border-bottom: 1px solid var(--color-border);
}
.zones li span:first-child { flex: 1; }
</style>
