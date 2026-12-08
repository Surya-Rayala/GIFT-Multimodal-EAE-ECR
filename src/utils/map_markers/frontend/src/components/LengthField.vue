<template>
  <span class="length-field">
    <input
      ref="input"
      class="num"
      :class="{ bad: !!error }"
      type="text"
      inputmode="decimal"
      spellcheck="false"
      :value="text"
      :placeholder="placeholder ?? unit"
      :title="error || `In ${unit}, or with units: 12' 6&quot;, 3.2 m, 320 cm`"
      @focus="editing = true"
      @input="onInput(($event.target as HTMLInputElement).value)"
      @change="commit"
      @blur="onBlur"
      @keydown.enter.prevent="commit(); emit('enter')"
    />
    <span class="unit">{{ unit }}</span>
  </span>
</template>

<script setup lang="ts">
// A length typed the way it is read off a tape (12' 6", 3.2 m, 41.5). Shows
// the stored value; emits the parsed value (in ``unit``) when committed.

import { computed, ref, watch } from 'vue';

import { lengthText, parseLength, type Unit } from '@/utils/units';

const props = defineProps<{
  value: number | null;
  unit: Unit;
  placeholder?: string;
}>();

const emit = defineEmits<{
  (e: 'update', v: number | null): void;
  (e: 'enter'): void;
}>();

const input = ref<HTMLInputElement>();
const editing = ref(false);
const draft = ref(lengthText(props.value));

const text = computed(() => (editing.value ? draft.value : lengthText(props.value)));
const error = computed(() => parseLength(draft.value, props.unit).error);

watch(() => [props.value, props.unit], () => {
  if (!editing.value) draft.value = lengthText(props.value);
});

function onInput(v: string): void {
  draft.value = v;
}

function commit(): void {
  const p = parseLength(draft.value, props.unit);
  if (p.error) return;
  emit('update', p.value);
}

function onBlur(): void {
  commit();
  editing.value = false;
  draft.value = lengthText(props.value);
}

defineExpose({ focus: () => input.value?.focus() });
</script>

<style scoped>
.length-field {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.num {
  width: 86px;
  background: var(--color-bg-deep);
  color: var(--color-text);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 4px 7px;
  font-size: 0.9em;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.num:focus { outline: none; box-shadow: var(--focus-ring); }
.num.bad { border-color: var(--color-danger-text); }
.unit { color: var(--color-muted); font-size: 0.85em; min-width: 16px; }
</style>
