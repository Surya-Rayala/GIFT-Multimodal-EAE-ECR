<template>
  <select
    class="unit-select"
    :value="unit"
    tabindex="-1"
    title="The unit this length is shown in. Switching converts it; the length stays the same."
    @change="emit('change', ($event.target as HTMLSelectElement).value as Unit)"
  >
    <option v-for="u in UNITS" :key="u" :value="u">{{ UNIT_LABEL[u] }}</option>
  </select>
</template>

<script setup lang="ts">
// The unit box beside a length.

import { UNIT_LABEL, UNITS, type Unit } from '@/utils/units';

defineProps<{ unit: Unit }>();
const emit = defineEmits<{ (e: 'change', u: Unit): void }>();
</script>

<style scoped>
.unit-select {
  flex: none;
  width: 54px;
  background: var(--color-bg-deep);
  color: var(--color-text-secondary);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 3px 2px;
  font-size: 0.8em;
  cursor: pointer;
}
.unit-select:hover { border-color: var(--color-accent); }
.unit-select:focus { outline: none; box-shadow: var(--focus-ring); }
</style>
