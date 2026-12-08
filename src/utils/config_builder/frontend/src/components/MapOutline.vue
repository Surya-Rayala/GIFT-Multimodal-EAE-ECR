<template>
  <div class="map-pane">
    <div class="side">
      <HelpCard
        title="Outline the room"
        :steps="[
          'Click the room\'s corners in order, along the inside of the walls.',
          'The outline closes by itself once it has 3 points.',
          'Drag a corner to fine-tune it. Undo removes the last one.',
        ]"
        why="Stay along wall measures each person's distance from these walls, and POD sector coverage measures how much of this area the team covers."
      />

      <section class="card">
        <h3>Outline</h3>
        <p class="small">
          {{ plural(builder.room.boundary.length, 'point') }}
          <span v-if="builder.room.boundary.length >= 3" class="ok">- closed</span>
          <span v-else class="muted">- needs at least 3</span>
        </p>
        <div class="actions">
          <button class="secondary" type="button" :disabled="!builder.room.boundary.length" @click="builder.outlineUndo()">Undo</button>
          <button class="secondary" type="button" :disabled="!builder.room.boundary.length" @click="onClear">Clear</button>
        </div>
      </section>
    </div>

    <div class="main">
      <MapperCanvas
        :src="builder.pickingSrc"
        title="Map"
        hint="Click to add a corner. Drag a corner to move it."
        emptyText="Choose the map in the Room step."
        :markers="markers"
        :polylines="polylines"
        @pointClicked="(x, y) => builder.outlineAdd([x, y])"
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
import { CONTEXT_COLOR, DRAFT_COLOR, OUTLINE_COLOR } from '@/utils/palette';

const builder = useBuilderStore();

const closed = computed(() => builder.room.boundary.length >= 3);

const polylines = computed(() => [
  ...builder.room.entry_polygons.map((poly) => ({ points: poly, closed: true, color: CONTEXT_COLOR, width: 1.5 })),
  ...(builder.room.boundary.length
    ? [{ points: builder.room.boundary, closed: closed.value, color: closed.value ? OUTLINE_COLOR : DRAFT_COLOR, width: 2.5 }]
    : []),
]);

const markers = computed(() => builder.room.boundary.map(([x, y], i) => ({
  x, y, label: String(i + 1), color: closed.value ? OUTLINE_COLOR : DRAFT_COLOR, handleId: `o:${i}`,
})));

function onMove(id: string, x: number, y: number): void {
  if (id.startsWith('o:')) builder.outlineMove(Number(id.slice(2)), [x, y]);
}

function onClear(): void {
  if (window.confirm('Clear the room outline?')) builder.outlineClear();
}
</script>

<style scoped>
.ok { color: var(--color-success); }
</style>
