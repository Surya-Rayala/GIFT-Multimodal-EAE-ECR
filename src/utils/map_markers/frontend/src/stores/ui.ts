import { defineStore } from 'pinia';
import { ref } from 'vue';

import { STEPS, type StepKey } from '@/types/models';

const fresh = (): Record<StepKey, boolean> =>
  Object.fromEntries(STEPS.map((s) => [s.key, s.key === 'setup'])) as Record<StepKey, boolean>;

export const useUIStore = defineStore('ui', () => {
  const currentStep = ref<StepKey>('setup');
  const visited = ref<Record<StepKey, boolean>>(fresh());
  /** Saved at least once this session; ``savedFiles`` lists what was written. */
  const saved = ref(false);
  const savedFiles = ref<string[]>([]);
  /** Show the completion card (after a save, until "Keep editing"). */
  const showDone = ref(false);

  function goTo(step: StepKey): void {
    currentStep.value = step;
    visited.value = { ...visited.value, [step]: true };
  }

  /** Mark every step visited (an opened set can go straight to any step). */
  function visitAll(): void {
    visited.value = Object.fromEntries(STEPS.map((s) => [s.key, true])) as Record<StepKey, boolean>;
  }

  function reset(): void {
    currentStep.value = 'setup';
    visited.value = fresh();
    saved.value = false;
    savedFiles.value = [];
    showDone.value = false;
  }

  return { currentStep, visited, saved, savedFiles, showDone, goTo, visitAll, reset };
});
