<template>
  <div class="app">
    <header class="topbar">
      <h1>Map Markers</h1>
      <p class="muted">{{ subtitle }}</p>
    </header>

    <!-- Completion view after a save. -->
    <section v-if="ui.showDone" class="complete">
      <div class="complete-card">
        <div class="check">✓</div>
        <h2>Marker set saved</h2>
        <ul class="written">
          <li v-for="f in ui.savedFiles" :key="f">{{ f }}</li>
        </ul>
        <p class="muted small">
          In the Config Builder (Room step), choose <code>{{ imageName }}</code> as the map to pick points on.
          Its clicks snap to these markers.
        </p>
        <div class="complete-actions">
          <button class="secondary" @click="onNewSet">Start a new set</button>
          <button class="secondary" @click="ui.showDone = false">Keep editing</button>
          <button class="primary" @click="closeWindow">Close</button>
        </div>
      </div>
    </section>

    <template v-else>
      <StepBar />

      <main class="body">
        <SetupStep v-if="ui.currentStep === 'setup'" />
        <WallsStep v-else-if="ui.currentStep === 'walls'" />
        <MarkersStep v-else-if="ui.currentStep === 'markers'" />
        <SaveStep v-else-if="ui.currentStep === 'save'" />
      </main>

      <footer class="footer">
        <button class="secondary" @click="onBack" :disabled="!canGoBack">← Back</button>

        <p v-if="saveError" class="status error">{{ saveError }}</p>
        <p v-else-if="blockedReason" class="status muted">{{ blockedReason }}</p>
        <p v-else class="status muted">{{ footerText }}</p>

        <button
          v-if="ui.currentStep !== 'save'"
          class="primary"
          @click="onNext"
          :disabled="!!blockedReason"
          :title="blockedReason"
        >
          Next →
        </button>
        <button v-else class="primary" @click="onSave" :disabled="saving || !!blockedReason" :title="blockedReason">
          {{ saving ? 'Saving…' : 'Save' }}
        </button>
      </footer>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed, ref } from 'vue';

import MarkersStep from './components/MarkersStep.vue';
import SaveStep from './components/SaveStep.vue';
import SetupStep from './components/SetupStep.vue';
import StepBar from './components/StepBar.vue';
import WallsStep from './components/WallsStep.vue';

import { ApiError } from '@/api/client';
import { useMarkersStore } from '@/stores/markers';
import { useUIStore } from '@/stores/ui';
import { STEPS, type StepKey } from '@/types/models';
import { formatNumber, metresPer } from '@/utils/units';

const ui = useUIStore();
const store = useMarkersStore();

const saving = ref(false);
const saveError = ref('');

const subtitle = computed(() => STEPS.find((s) => s.key === ui.currentStep)?.subtitle ?? '');
const stepIndex = computed(() => STEPS.findIndex((s) => s.key === ui.currentStep));
const canGoBack = computed(() => stepIndex.value > 0);
const imageName = computed(() => (ui.savedFiles[0] || '').split(/[\\/]/).pop() || '');

/** Why Next (or Save) is not possible yet ('' when it is). */
const blockedReason = computed(() => {
  switch (ui.currentStep) {
    case 'setup':
      if (!store.mapPath) return 'Choose the map image.';
      if (store.mapError || !store.mapSize) return 'The map image could not be read.';
      return '';
    case 'walls':
      return store.scale ? '' : store.scaleFit.problem;
    case 'markers':
      if (store.draft) return 'Add or cancel the open marker first.';
      return store.markers.length ? '' : 'Place at least one marker.';
    case 'save': {
      if (!store.folder.trim()) return 'Choose a save folder.';
      if (!store.name.trim()) return 'Type a name.';
      if (!store.markers.length) return 'There are no markers to save.';
      const severe = store.problems.find((p) => p.severe);
      return severe ? `${severe.text} Fix or delete it in Markers.` : '';
    }
  }
  return '';
});

const footerText = computed(() => {
  switch (ui.currentStep) {
    case 'setup':
      return 'Press Next to trace the walls.';
    case 'walls': {
      const s = store.scale;
      const n = store.walls.length;
      return s ? `${n} wall${n === 1 ? '' : 's'}; scale ${formatNumber(s.sx * metresPer(store.unit), 2)} px per ${store.unit}.` : '';
    }
    case 'markers': {
      const n = store.markers.length;
      return `${n} marker${n === 1 ? '' : 's'}.`;
    }
    case 'save':
      return store.dirty || !ui.saved ? 'Not saved yet.' : 'Saved.';
  }
  return '';
});

function onBack(): void {
  if (stepIndex.value <= 0) return;
  ui.goTo(STEPS[stepIndex.value - 1].key as StepKey);
  saveError.value = '';
}

function onNext(): void {
  if (blockedReason.value || stepIndex.value >= STEPS.length - 1) return;
  ui.goTo(STEPS[stepIndex.value + 1].key as StepKey);
  saveError.value = '';
}

async function onSave(): Promise<void> {
  if (blockedReason.value) return;
  saveError.value = '';
  await store.refreshPlan();
  const existing = (store.plan?.files ?? []).filter((f) => f.exists).map((f) => f.path);
  let overwrite = false;
  if (existing.length) {
    if (!window.confirm(`These files exist and will be replaced:\n${existing.join('\n')}\n\nReplace them?`)) return;
    overwrite = true;
  }
  saving.value = true;
  try {
    let res;
    try {
      res = await store.save(overwrite);
    } catch (e) {
      // Created by something else since the check: ask, then retry.
      if (!(e instanceof ApiError && e.status === 409)) throw e;
      if (!window.confirm(`${e.message}\n\nReplace them?`)) return;
      res = await store.save(true);
    }
    ui.saved = true;
    ui.savedFiles = [res.files.image, res.files.points, res.files.project];
    ui.showDone = true;
  } catch (e) {
    saveError.value = `Save failed: ${(e as Error).message}`;
  } finally {
    saving.value = false;
  }
}

async function onNewSet(): Promise<void> {
  await store.newSet();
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
  max-width: 640px;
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
.complete-card code {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.written {
  margin: 4px 0 12px;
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
