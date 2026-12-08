<template>
  <div class="page">
    <div class="page-grid">
      <HelpCard
        title="Start a config"
        :steps="[
          'Start a new config, or open an existing config.json to change it.',
          'Choose the folder to save it in and a file name (e.g. Iguana.json) - usually your Input Folder, next to the vmeta files.',
          'Press Next to pick the room.',
        ]"
        why="The vmeta of every recording in this room names this file (space_metadata_file). Room files inside its folder are stored relative to it, so the folder can move as a whole."
      />

      <form class="form" @submit.prevent>
        <div class="row">
          <label>Start from</label>
          <div class="tabs">
            <button type="button" :class="{ active: mode === 'new' }" @click="chooseNew">New config</button>
            <button type="button" :class="{ active: mode === 'open' }" @click="mode = 'open'">Open existing</button>
          </div>
        </div>

        <template v-if="mode === 'open'">
          <PathField
            id="open-path"
            label="Config file"
            :modelValue="openPath"
            :kind="{ name: 'Config (JSON)', extensions: ['json'] }"
            :error="openError"
            :status="openStatus"
            @update:modelValue="onOpen"
          />
          <div v-if="builder.opened" class="opened">
            <p v-if="builder.opened.dropped.legacy.length">
              <strong>Not used anymore, will be left out:</strong>
              <code v-for="k in builder.opened.dropped.legacy" :key="k">{{ k }}</code>
            </p>
            <p v-if="builder.opened.dropped.redundant.length">
              <strong>Same as the built-in default, will be left out:</strong>
              <code v-for="k in builder.opened.dropped.redundant" :key="k">{{ k }}</code>
            </p>
            <p v-if="Object.keys(builder.opened.kept).length">
              <strong>Kept as they are:</strong>
              <code v-for="k in Object.keys(builder.opened.kept)" :key="k">{{ k }}</code>
            </p>
            <p v-for="n in builder.opened.notes" :key="n" class="note">{{ n }}</p>
          </div>
        </template>

        <div class="divider" />

        <PathField
          id="save-dir"
          label="Save folder"
          :modelValue="builder.saveDir"
          kind="folder"
          placeholder="Folder to save the config in"
          @update:modelValue="(v) => (builder.saveDir = v)"
        />
        <div class="row">
          <label for="file-name">File name</label>
          <input
            id="file-name"
            class="text"
            type="text"
            spellcheck="false"
            v-model.trim="builder.filename"
            placeholder="e.g. Iguana.json"
            @blur="addJsonSuffix"
          />
        </div>
      </form>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue';

import HelpCard from './HelpCard.vue';
import PathField from './PathField.vue';
import { useBuilderStore } from '@/stores/builder';

const builder = useBuilderStore();
const mode = ref<'new' | 'open'>(builder.opened ? 'open' : 'new');
const openPath = ref<string>(builder.opened?.path ?? '');
const openError = ref('');

const openStatus = computed(() => {
  const o = builder.opened;
  if (!o) return '';
  return `Opened ${o.filename}. Its settings are filled in on the next steps.`;
});

async function onOpen(path: string): Promise<void> {
  openPath.value = path;
  openError.value = '';
  if (!path) return;
  try {
    await builder.openExisting(path);
  } catch (e) {
    openError.value = (e as Error).message;
  }
}

function chooseNew(): void {
  if (mode.value === 'new') return;
  if (builder.opened && !window.confirm('Start a new config? The values from the opened file are cleared.')) return;
  mode.value = 'new';
  openPath.value = '';
  openError.value = '';
  builder.startNew();
}

function addJsonSuffix(): void {
  const f = builder.filename.trim();
  if (f && !f.toLowerCase().endsWith('.json')) builder.filename = `${f}.json`;
}
</script>

<style scoped>
.page {
  padding: 18px;
  overflow: auto;
  height: 100%;
}
.page-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 18px;
  max-width: 760px;
  margin: 0 auto;
}
@media (min-width: 900px) {
  .page-grid {
    grid-template-columns: 300px 1fr;
    max-width: 1100px;
    align-items: start;
  }
}
.form {
  background: var(--color-bg-elev);
  border: 1px solid var(--color-border);
  border-radius: 6px;
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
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
.tabs {
  display: inline-flex;
  border: 1px solid var(--color-border);
  border-radius: 6px;
  overflow: hidden;
  width: fit-content;
}
.tabs button {
  background: transparent;
  color: var(--color-muted);
  border: none;
  padding: 5px 14px;
  font-size: 0.88em;
  cursor: pointer;
  border-right: 1px solid var(--color-border);
}
.tabs button:last-child { border-right: none; }
.tabs button.active {
  background: var(--color-accent);
  color: var(--color-bg);
}
.text {
  background: var(--color-bg-deep);
  color: var(--color-text);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 6px 8px;
  font-size: 0.9em;
}
.divider {
  height: 1px;
  background: var(--color-border);
}
.opened {
  font-size: 0.85em;
  color: var(--color-text-secondary);
  background: var(--color-bg-deep);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 8px 10px;
}
.opened p { margin: 0 0 6px; line-height: 1.7; }
.opened p:last-child { margin-bottom: 0; }
.opened strong { font-weight: 600; color: var(--color-text); margin-right: 4px; }
.opened code {
  display: inline-block;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.92em;
  background: var(--color-bg-elev-2);
  border: 1px solid var(--color-border);
  border-radius: 3px;
  padding: 0 5px;
  margin: 0 4px 2px 0;
}
.note { color: var(--color-warning); }
</style>
