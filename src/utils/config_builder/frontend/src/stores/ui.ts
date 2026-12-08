import { defineStore } from 'pinia';
import { ref } from 'vue';

import { STEPS, type MapTab, type StepKey } from '@/types/models';

function freshVisited(): Record<StepKey, boolean> {
  return Object.fromEntries(STEPS.map((s) => [s.key, s.key === 'setup'])) as Record<StepKey, boolean>;
}

export const useUIStore = defineStore('ui', () => {
  const currentStep = ref<StepKey>('setup');

  // Per-step "have I been here before" — drives the StepBar's visited state
  // and lets the user jump back to any visited step.
  const visited = ref<Record<StepKey, boolean>>(freshVisited());

  // When set, the shell shows the completion screen (the saved file's path),
  // with the room files the save wrote.
  const savedPath = ref<string>('');
  const savedRoomFiles = ref<string[]>([]);

  // The Map step's open tab.
  const mapTab = ref<MapTab>('points');

  function goTo(step: StepKey): void {
    currentStep.value = step;
    visited.value = { ...visited.value, [step]: true };
  }

  function reset(): void {
    currentStep.value = 'setup';
    visited.value = freshVisited();
    savedPath.value = '';
    savedRoomFiles.value = [];
    mapTab.value = 'points';
  }

  return { currentStep, visited, savedPath, savedRoomFiles, mapTab, goTo, reset };
});
