<template>
  <div class="row">
    <label :for="id">{{ label }}</label>
    <div class="value-row">
      <input
        :id="id"
        ref="input"
        class="path-input"
        type="text"
        spellcheck="false"
        :value="modelValue"
        :placeholder="placeholder || 'Paste a path or choose…'"
        :title="modelValue"
        @change="commit(($event.target as HTMLInputElement).value)"
        @keydown.enter.prevent="commit(($event.target as HTMLInputElement).value)"
        @blur="showEnd"
      />
      <button class="primary" type="button" @click="browse">Choose…</button>
    </div>
    <p v-if="error" class="row-error">{{ error }}</p>
    <p v-else-if="status" class="row-ok">{{ status }}</p>
    <p v-if="help" class="help">{{ help }}</p>
  </div>
</template>

<script setup lang="ts">
import { nextTick, onMounted, ref, watch } from 'vue';

import { pickFile, pickFolder } from '@/api/client';

const props = defineProps<{
  id: string;
  label: string;
  modelValue: string;
  /** 'folder', or a file filter. */
  kind: 'folder' | { name: string; extensions: string[] };
  help?: string;
  error?: string;
  status?: string;
  placeholder?: string;
}>();

const emit = defineEmits<{ (e: 'update:modelValue', v: string): void }>();

// Long paths: keep the end (the file name) in view while not editing.
const input = ref<HTMLInputElement | null>(null);
function showEnd(): void {
  const el = input.value;
  if (el && document.activeElement !== el) el.scrollLeft = el.scrollWidth;
}
onMounted(showEnd);
watch(() => props.modelValue, () => void nextTick(showEnd));

function commit(v: string): void {
  if (v.trim() !== props.modelValue) emit('update:modelValue', v.trim());
}

async function browse(): Promise<void> {
  const picked = props.kind === 'folder'
    ? await pickFolder()
    : await pickFile(props.kind.name, props.kind.extensions);
  if (picked) emit('update:modelValue', picked);
}
</script>

<style scoped>
.row {
  display: grid;
  grid-template-columns: 1fr;
  gap: 6px;
}
.row label {
  font-size: 0.78em;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--color-muted);
}
.value-row {
  display: flex;
  align-items: center;
  gap: 8px;
}
.path-input {
  flex: 1;
  min-width: 0;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.85em;
  color: var(--color-text);
  background: var(--color-bg-deep);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 6px 8px;
}
.path-input:focus {
  outline: none;
  box-shadow: var(--focus-ring);
}
.primary {
  background: var(--color-accent);
  color: var(--color-bg);
  border: none;
  padding: 6px 14px;
  border-radius: 4px;
  cursor: pointer;
  font-size: 0.88em;
  font-weight: 600;
  white-space: nowrap;
}
.primary:hover { background: var(--color-accent-soft); color: var(--color-text); }
.help {
  margin: 0;
  font-size: 0.82em;
  color: var(--color-muted);
}
.row-error,
.row-ok {
  margin: 0;
  padding: 6px 10px;
  font-size: 0.85em;
  border-radius: 4px;
}
.row-error {
  color: var(--color-danger-text);
  background: var(--color-danger-bg);
  border: 1px solid var(--color-danger-text);
}
.row-ok {
  color: var(--color-success);
  background: var(--color-bg-deep);
  border: 1px solid var(--color-border);
}
</style>
