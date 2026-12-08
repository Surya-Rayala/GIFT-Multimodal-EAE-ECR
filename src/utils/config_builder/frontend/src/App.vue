<template>
  <div class="app">
    <header class="topbar">
      <h1>Config Builder</h1>
      <p class="muted">{{ subtitle }}</p>
    </header>

    <!-- Completion view replaces the wizard once the config is saved. -->
    <section v-if="ui.savedPath" class="complete">
      <div class="complete-card">
        <div class="check">✓</div>
        <h2>Config saved</h2>
        <p class="path-line">{{ ui.savedPath }}</p>
        <template v-if="ui.savedRoomFiles.length">
          <p class="muted small">Room files written:</p>
          <ul class="written">
            <li v-for="f in ui.savedRoomFiles" :key="f">{{ f }}</li>
          </ul>
        </template>
        <p v-else class="muted small">The room files were already up to date.</p>
        <p class="muted small">
          Name this file as <code>space_metadata_file</code> in the vmeta of each recording in this
          room, then run the engine.
        </p>
        <div class="complete-actions">
          <button class="secondary" @click="onStartOver">Make another config</button>
          <button class="secondary" @click="onKeepEditing">Keep editing</button>
          <button class="primary" @click="closeWindow">Close</button>
        </div>
      </div>
    </section>

    <template v-else>
      <StepBar />

      <main class="body">
        <p v-if="builder.schemaError" class="fatal">{{ builder.schemaError }}</p>
        <template v-else-if="builder.schema">
          <SetupStep v-if="ui.currentStep === 'setup'" />
          <RoomStep v-else-if="ui.currentStep === 'room'" />
          <MapStep v-else-if="ui.currentStep === 'map'" />
          <SaveStep v-else-if="ui.currentStep === 'save'" />
          <FieldsStep v-else :key="ui.currentStep" :step="ui.currentStep" />
        </template>
      </main>

      <footer class="footer">
        <button class="secondary" @click="onBack" :disabled="!canGoBack">← Back</button>

        <p v-if="saveError" class="status error">{{ saveError }}</p>
        <p v-else-if="nextBlockedReason" class="status muted">{{ nextBlockedReason }}</p>
        <p v-else class="status muted">{{ footerText }}</p>

        <button
          v-if="ui.currentStep !== 'save'"
          class="primary"
          @click="onNext"
          :disabled="!canGoNext"
          :title="nextBlockedReason"
        >
          Next →
        </button>
        <button
          v-else
          class="primary"
          @click="onSave"
          :disabled="saving || !canSave"
          :title="canSave ? '' : 'Fix the items under Needs fixing first.'"
        >
          {{ saving ? 'Saving…' : 'Save' }}
        </button>
      </footer>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from 'vue';

import StepBar from './components/StepBar.vue';
import SetupStep from './components/SetupStep.vue';
import RoomStep from './components/RoomStep.vue';
import MapStep from './components/MapStep.vue';
import FieldsStep from './components/FieldsStep.vue';
import SaveStep from './components/SaveStep.vue';

import { ApiError, saveConfig } from '@/api/client';
import { useBuilderStore } from '@/stores/builder';
import { useUIStore } from '@/stores/ui';
import { STEPS, type StepKey } from '@/types/models';

const ui = useUIStore();
const builder = useBuilderStore();

const saving = ref(false);
const saveError = ref('');

onMounted(() => void builder.loadSchema());

const subtitle = computed(() =>
  ui.savedPath ? 'The config is written.' : STEPS.find((s) => s.key === ui.currentStep)?.subtitle ?? '');
const stepIndex = computed(() => STEPS.findIndex((s) => s.key === ui.currentStep));
const canGoBack = computed(() => stepIndex.value > 0);
const canGoNext = computed(() => stepIndex.value < STEPS.length - 1 && !nextBlockedReason.value);

// Next is gated only on missing required inputs.
const nextBlockedReason = computed(() => {
  if (ui.currentStep === 'setup') {
    if (!builder.saveDir) return 'Choose a save folder first.';
    if (!builder.filename.trim()) return 'Enter a file name first.';
  }
  if (ui.currentStep === 'room') return builder.roomBlocked;
  if (ui.currentStep === 'map' && builder.mapMissing.length) return `Still needed: ${builder.mapMissing.join('; ')}.`;
  return '';
});

const footerText = computed(() => {
  switch (ui.currentStep) {
    case 'setup': return 'Fill in the fields, then press Next.';
    case 'room': return 'Check the preview, then press Next to see or mark the points.';
    case 'map': return 'Camera points, entry zones and outline are complete. Press Next.';
    case 'save': return canSave.value ? 'Ready to save.' : 'Fix the items under Needs fixing first.';
    default: return 'The defaults are fine for most rooms. Press Next.';
  }
});

const canSave = computed(() => !!builder.preview && !builder.preview.errors.length);

function go(delta: number): void {
  ui.goTo(STEPS[stepIndex.value + delta].key as StepKey);
  saveError.value = '';
}
function onBack(): void {
  if (canGoBack.value) go(-1);
}
function onNext(): void {
  if (canGoNext.value) go(1);
}

async function onSave(): Promise<void> {
  if (!canSave.value) return;
  saveError.value = '';
  let overwrite = false;
  const replace = builder.preview?.replace ?? [];
  if (replace.length) {
    if (!window.confirm(`These files exist and will be replaced:\n${replace.join('\n')}\n\nReplace them?`)) return;
    overwrite = true;
  }
  saving.value = true;
  try {
    let res;
    try {
      res = await saveConfig(builder.payload(overwrite));
    } catch (e) {
      // Changed by something else since the preview: ask, then retry.
      if (!(e instanceof ApiError && e.status === 409)) throw e;
      if (!window.confirm(`${e.message}\n\nReplace them?`)) return;
      res = await saveConfig(builder.payload(true));
    }
    ui.savedPath = res.path;
    ui.savedRoomFiles = res.room_files;
    builder.roomEdited = false;
  } catch (e) {
    saveError.value = `Save failed: ${(e as Error).message}`;
  } finally {
    saving.value = false;
  }
}

function onKeepEditing(): void {
  ui.savedPath = '';
  void builder.refreshPreview();
}

function onStartOver(): void {
  builder.reset();
  ui.reset();
  saveError.value = '';
}

async function closeWindow(): Promise<void> {
  try {
    const { getCurrentWindow } = await import('@tauri-apps/api/window');
    await getCurrentWindow().close();
  } catch {
    window.alert('Done. You can close this window now.');
  }
}
</script>

<style scoped>
.app {
  display: flex;
  flex-direction: column;
  height: 100vh;
  background: var(--color-bg);
  color: var(--color-text);
}
.topbar {
  padding: 12px 16px 8px;
  border-bottom: 1px solid var(--color-border);
  background: var(--color-bg-elev);
}
.topbar h1 {
  margin: 0;
  font-size: 1.15em;
  font-weight: 700;
  letter-spacing: 0.02em;
}
.topbar p {
  margin: 2px 0 0;
  font-size: 0.85em;
}
.muted { color: var(--color-muted); }
.small { font-size: 0.85em; }

.body {
  flex: 1;
  min-height: 0;
  overflow: hidden;
}
.body > * {
  height: 100%;
}
.fatal {
  margin: 24px;
  height: auto !important;
  padding: 12px 14px;
  color: var(--color-danger-text);
  background: var(--color-danger-bg);
  border: 1px solid var(--color-danger-text);
  border-radius: 6px;
}

.footer {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 16px;
  background: var(--color-bg-elev);
  border-top: 1px solid var(--color-border);
}
.footer .status {
  flex: 1;
  margin: 0;
  font-size: 0.88em;
}
.status.error { color: var(--color-danger-text); }
.status.muted { color: var(--color-muted); }

button.primary, button.secondary {
  border: none;
  padding: 8px 18px;
  border-radius: 5px;
  font-size: 0.9em;
  font-weight: 600;
  cursor: pointer;
}
button.primary {
  background: var(--color-accent);
  color: var(--color-bg);
}
button.primary:hover:not(:disabled) { background: var(--color-accent-soft); color: var(--color-text); }
button.primary:disabled { opacity: 0.5; cursor: not-allowed; }
button.secondary {
  background: var(--color-bg-deep);
  color: var(--color-text);
  border: 1px solid var(--color-border);
}
button.secondary:hover:not(:disabled) { background: var(--color-border); }
button.secondary:disabled { opacity: 0.5; cursor: not-allowed; }

/* ----- Completion screen ----- */
.complete {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 28px;
  overflow: auto;
}
.complete-card {
  width: 100%;
  max-width: 600px;
  background: var(--color-bg-elev);
  border: 1px solid var(--color-border);
  border-radius: 8px;
  padding: 28px 28px 24px;
  text-align: center;
}
.complete-card .check {
  width: 56px;
  height: 56px;
  border-radius: 50%;
  background: var(--color-success-bg);
  color: var(--color-success);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.6em;
  font-weight: 700;
  margin: 0 auto 12px;
}
.complete-card h2 {
  margin: 0 0 10px;
  font-size: 1.4em;
  font-weight: 700;
}
.complete-card .path-line {
  margin: 4px 0 14px;
  padding: 6px 10px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.85em;
  background: var(--color-bg-deep);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  word-break: break-all;
}
.complete-card code {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.written {
  margin: 4px 0 10px;
  padding: 6px 10px;
  list-style: none;
  text-align: left;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.8em;
  background: var(--color-bg-deep);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  word-break: break-all;
}
.complete-actions {
  display: flex;
  justify-content: center;
  gap: 12px;
  margin-top: 16px;
}
</style>
