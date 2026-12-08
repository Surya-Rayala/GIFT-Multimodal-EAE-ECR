<template>
  <LengthInput
    ref="box"
    class="length-field"
    :parts="shown"
    :unit="unit"
    :error="error"
    :placeholder="placeholder"
    @input="(p) => (typed = p)"
    @done="commit"
    @enter="commit(); emit('enter')"
    @unit="onUnit"
  />
</template>

<script setup lang="ts">
// A stored length (metres) in its unit's boxes. What is typed is kept until
// focus leaves the boxes (or Enter); then it is read, tidied (30" -> 2' 6")
// and emitted with the unit it was typed in. A typo stays, marked, until fixed.

import { computed, ref } from 'vue';

import LengthInput from './LengthInput.vue';
import { fieldParts, parseParts, type Parts, type Unit } from '@/utils/units';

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

const box = ref<{ focus: () => void }>();
const typed = ref<Parts | null>(null);

const shown = computed(() => typed.value ?? fieldParts(props.value, props.unit));
const error = computed(() => (typed.value ? parseParts(typed.value, props.unit).error : ''));

function commit(): void {
  const t = typed.value;
  if (!t) return;
  const same = fieldParts(props.value, props.unit);
  if (t.text === same.text && t.inches === same.inches) {
    typed.value = null; // nothing changed: keep the exact length
    return;
  }
  const p = parseParts(t, props.unit);
  if (p.error) return;
  typed.value = null;
  emit('update', p.value, p.unit);
}

function onUnit(u: Unit): void {
  commit();
  emit('unit', u);
}

defineExpose({ focus: () => box.value?.focus() });
</script>

<style scoped>
.length-field {
  flex: none;
  width: 196px;
}
</style>
