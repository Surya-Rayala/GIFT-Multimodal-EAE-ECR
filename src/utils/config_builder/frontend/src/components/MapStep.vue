<template>
  <div class="map-step">
    <nav class="map-tabs">
      <button
        v-for="t in tabs"
        :id="`map-tab-${t.key}`"
        :key="t.key"
        type="button"
        :class="{ active: ui.mapTab === t.key, done: t.done }"
        @click="ui.mapTab = t.key"
      >
        <span class="mark">{{ t.done ? '✓' : '' }}</span>
        {{ t.title }} <span class="count">{{ t.count }}</span>
      </button>
      <span class="room-name muted small">
        Room <strong>{{ builder.room.name || '(no name)' }}</strong>
        <span v-if="builder.roomEdited" class="edited">- edited, saved with the config</span>
      </span>
    </nav>
    <MapPoints v-if="ui.mapTab === 'points'" />
    <MapZones v-else-if="ui.mapTab === 'zones'" />
    <MapOutline v-else />
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue';

import './map-pane.css';
import MapOutline from './MapOutline.vue';
import MapPoints from './MapPoints.vue';
import MapZones from './MapZones.vue';
import { useBuilderStore } from '@/stores/builder';
import { useUIStore } from '@/stores/ui';
import type { MapTab } from '@/types/models';
import { plural } from '@/utils/format';

const builder = useBuilderStore();
const ui = useUIStore();

const tabs = computed<{ key: MapTab; title: string; count: string; done: boolean }[]>(() => {
  const r = builder.room;
  return [
    { key: 'points', title: 'Camera points', count: plural(builder.completePairs, 'pair'),
      done: builder.completePairs >= 4 && builder.expectedClick === 'camera' },
    { key: 'zones', title: 'Entry zones', count: `${r.entry_polygons.length}`,
      done: r.entry_polygons.length > 0 && !builder.entryDraft.length },
    { key: 'outline', title: 'Room outline', count: plural(r.boundary.length, 'point'), done: r.boundary.length >= 3 },
  ];
});
</script>

<style scoped>
.map-step {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
}
.map-tabs {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 10px 16px 0;
  border-bottom: 1px solid var(--color-border);
}
.map-tabs button {
  background: transparent;
  color: var(--color-muted);
  border: 1px solid transparent;
  border-bottom: none;
  border-radius: 6px 6px 0 0;
  padding: 7px 14px;
  font-size: 0.9em;
  cursor: pointer;
  margin-bottom: -1px;
}
.map-tabs button:hover { color: var(--color-text); }
.map-tabs button.active {
  background: var(--color-bg-elev);
  color: var(--color-text);
  border-color: var(--color-border);
  font-weight: 600;
}
.mark {
  display: inline-block;
  width: 12px;
  color: var(--color-success);
  font-weight: 700;
}
.count {
  margin-left: 4px;
  font-size: 0.85em;
  color: var(--color-muted);
  font-weight: 400;
}
.room-name { margin-left: auto; padding-bottom: 6px; }
.edited { color: var(--color-accent); margin-left: 4px; }
.muted { color: var(--color-muted); }
.small { font-size: 0.85em; }
</style>
