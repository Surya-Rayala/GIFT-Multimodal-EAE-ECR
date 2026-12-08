<template>
  <span ref="root" class="length-input" @focusout="onFocusOut">
    <template v-if="unit === 'ft'">
      <input
        ref="first"
        class="num feet"
        :class="{ bad: !!error }"
        type="text"
        inputmode="decimal"
        spellcheck="false"
        :value="parts.text"
        placeholder="ft"
        :title="error || 'Feet. 12.5 here is 12\' 6&quot;. Any length can be typed here too: 12\' 6&quot;, 3.2 m.'"
        @input="onInput"
        @keydown.enter.prevent="emit('enter')"
      />
      <span class="mark">'</span>
      <input
        ref="second"
        class="num inches"
        :class="{ bad: !!error }"
        type="text"
        inputmode="decimal"
        spellcheck="false"
        :value="parts.inches"
        placeholder="in"
        :title="error || 'Inches: 6, 6.5 or 6 1/2. Past 12 carries into feet (30 is 2\' 6&quot;).'"
        @input="onInput"
        @keydown.enter.prevent="emit('enter')"
      />
      <span class="mark">"</span>
    </template>
    <input
      v-else
      ref="first"
      class="num one"
      :class="{ bad: !!error }"
      type="text"
      inputmode="decimal"
      spellcheck="false"
      :value="parts.text"
      :placeholder="placeholder ?? UNIT_LABEL[unit]"
      :title="error || `In ${unit}. Any length can be typed too: 12' 6&quot;, 3.2 m, 320 cm.`"
      @input="onInput"
      @keydown.enter.prevent="emit('enter')"
    />
    <UnitSelect :unit="unit" @change="(u) => emit('unit', u)" />
  </span>
</template>

<script setup lang="ts">
// The boxes of one length: one box in m / cm / mm, a feet box and an inch
// box in ft-in, then the unit box. Controlled: shows ``parts``, emits what is
// typed. ``done`` fires when focus leaves the whole group (not when moving
// from the feet box to the inch box), so the length can be tidied then.

import { ref } from 'vue';

import UnitSelect from './UnitSelect.vue';
import { UNIT_LABEL, type Parts, type Unit } from '@/utils/units';

defineProps<{
  parts: Parts;
  unit: Unit;
  error?: string;
  placeholder?: string;
}>();

const emit = defineEmits<{
  (e: 'input', parts: Parts): void;
  (e: 'done'): void;
  (e: 'enter'): void;
  (e: 'unit', u: Unit): void;
}>();

const root = ref<HTMLElement>();
const first = ref<HTMLInputElement>();
const second = ref<HTMLInputElement>();

// Read both boxes as they are on the page: the ``parts`` prop can lag a
// keystroke behind (paste, autofill, fast typing across the two boxes).
function onInput(): void {
  emit('input', { text: first.value?.value ?? '', inches: second.value?.value ?? '' });
}

function onFocusOut(ev: FocusEvent): void {
  const to = ev.relatedTarget as Node | null;
  if (to && root.value?.contains(to)) return;
  emit('done');
}

defineExpose({ focus: () => first.value?.focus() });
</script>

<style scoped>
.length-input {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  min-width: 0;
}
.num {
  min-width: 0;
  background: var(--color-bg-deep);
  color: var(--color-text);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 4px 5px;
  font-size: 0.9em;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.num:focus { outline: none; box-shadow: var(--focus-ring); }
.num.bad { border-color: var(--color-danger-text); }
.one { flex: 1 1 0; width: 0; }
.feet { flex: 0 0 38px; width: 38px; text-align: right; }
.inches { flex: 1 1 0; width: 0; }
.mark { color: var(--color-muted); font-size: 0.9em; margin-right: 2px; }
.length-input :deep(.unit-select) { margin-left: 2px; }
</style>
