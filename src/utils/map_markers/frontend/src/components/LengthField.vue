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
      :placeholder="placeholder ?? ''"
      :title="error || `Type it as read: 12' 6&quot;, 3.2 m, 320 cm. A plain number is in ${UNIT_LABEL[unit]}.`"
      @focus="begin"
      @input="onInput(($event.target as HTMLInputElement).value)"
      @change="commit"
      @blur="onBlur"
      @keydown.enter.prevent="commit(); emit('enter')"
    />
    <UnitSelect :unit="unit" @change="(u) => emit('unit', u)" />
  </span>
</template>

<script setup lang="ts">
// A length typed the way it is read off a tape (12' 6", 3.2 m, 41.5). Shows
// the stored length (metres) in ``unit``; emits the parsed length and the
// unit it was typed in when committed.

import { computed, nextTick, ref } from 'vue';

import UnitSelect from './UnitSelect.vue';
import { fieldText, parseLength, UNIT_LABEL, type Unit } from '@/utils/units';

const props = defineProps<{
  value: number | null;
  unit: Unit;
  placeholder?: string;
}>();

const emit = defineEmits<{
  (e: 'update', v: number | null, u: Unit): void;
  /** The unit box changed: show the same length in ``u``. */
  (e: 'unit', u: Unit): void;
  (e: 'enter'): void;
}>();

const input = ref<HTMLInputElement>();
const editing = ref(false);
const draft = ref('');
let shown = ''; // the text when editing started

const text = computed(() => (editing.value ? draft.value : fieldText(props.value, props.unit)));
const error = computed(() => (editing.value ? parseLength(draft.value, props.unit).error : ''));

function begin(): void {
  if (editing.value) return;
  shown = fieldText(props.value, props.unit);
  draft.value = shown;
  editing.value = true;
}

function onInput(v: string): void {
  begin();
  draft.value = v;
}

/** Only typed text counts: the shown text is rounded (1/16", 0.1 mm). */
function commit(): void {
  if (!editing.value || draft.value === shown) return;
  const p = parseLength(draft.value, props.unit);
  if (p.error) return;
  shown = fieldText(p.value, p.unit);
  draft.value = shown;
  emit('update', p.value, p.unit);
}

function onBlur(): void {
  commit();
  if (parseLength(draft.value, props.unit).error) return; // keep the text, marked, until it is fixed
  editing.value = false;
  // Show the stored length again, even when the rendered text did not change
  // (e.g. invalid text typed into an empty field).
  void nextTick(() => {
    if (!editing.value && input.value) input.value.value = fieldText(props.value, props.unit);
  });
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
  width: 104px;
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
</style>
