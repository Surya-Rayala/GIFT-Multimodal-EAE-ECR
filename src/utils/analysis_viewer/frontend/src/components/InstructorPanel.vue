<template>
  <section v-if="control && rows.length" class="instructors">
    <h4>Instructors</h4>
    <p class="muted small">{{ endLine }}</p>
    <ul>
      <li v-for="row in rows" :key="row.id" class="inst-row">
        <div class="line">
          <label class="show" title="Show this instructor's presses on the timeline">
            <input
              type="checkbox"
              :checked="row.visible"
              @change="ui.setInstructorVisible(row.id, ($event.target as HTMLInputElement).checked)"
            />
            <span class="swatch" :style="{ background: row.color }" />
            <span class="name">{{ row.id }}</span>
          </label>
          <!-- Only a stop press can end the drill, so only those who pressed
               stop after the drill start can be the reference. -->
          <label
            class="ref"
            :class="{ disabled: row.stopFrame == null }"
            :title="!row.started
              ? 'Never pressed start'
              : row.stopFrame == null
                ? 'No stop press after the drill start'
                : 'Use as the reference instructor'"
          >
            <input
              type="radio"
              name="reference-instructor"
              :checked="row.id === reference"
              :disabled="row.stopFrame == null || busy"
              @change="session.chooseReferenceInstructor(row.id)"
            />
            reference
          </label>
        </div>
        <div class="line">
          <button
            v-for="(p, i) in row.presses"
            :key="i"
            class="press"
            :class="{ uncounted: !p.counted }"
            :title="pressTitle(p)"
            :disabled="p.frame == null"
            @click="p.frame != null && playback.requestSeek(p.frame)"
          >
            {{ p.action === 'start' ? '▶' : '■' }} {{ formatTime(p.time_sec) }}
          </button>
          <button
            v-if="row.stopFrame != null"
            class="end-here"
            :title="row.stopFrame === endFrame
              ? 'The drill already ends at this stop'
              : 'Set the drill end to this instructor\'s stop (metrics recompute)'"
            :disabled="busy || row.stopFrame === endFrame"
            @click="session.adjustDrillEnd(row.stopFrame)"
          >
            End here
          </button>
        </div>
      </li>
    </ul>
    <p class="muted small hint">
      {{ refHint }}
      <button
        v-if="session.session?.overrides?.reference_instructor"
        class="reset"
        title="Back to the automatic choice"
        :disabled="busy"
        @click="session.chooseReferenceInstructor(null)"
      >
        ⟲ Reset
      </button>
    </p>
  </section>
</template>

<script setup lang="ts">
// Live-stream sessions: every instructor's start/stop presses, which of them
// are shown on the timeline, and the reference instructor (whose stop press
// ends a drill in which no drill-end call was heard).
import { computed } from 'vue';
import { useSessionStore } from '@/stores/session';
import { usePlaybackStore } from '@/stores/playback';
import { useUIStore } from '@/stores/ui';
import { instructorColor, instructorOrder } from '@/theme/tokens';
import type { InstructorPress } from '@/types/models';
import { formatTime } from '@/utils/formatters';

const session = useSessionStore();
const playback = usePlaybackStore();
const ui = useUIStore();

const control = computed(() => session.session?.session_control ?? null);
const busy = computed(() => session.mutating || ui.podAdjustActive);

const reference = computed<string | null>(
  () =>
    session.session?.overrides?.reference_instructor ??
    session.session?.drill_window?.reference_instructor ??
    control.value?.reference_instructor ??
    null,
);

const rows = computed(() => {
  const c = control.value;
  if (!c) return [];
  const start = session.session?.drill_window?.start_frame ?? 1;
  return instructorOrder(c.started_by, c.presses).map((id, i) => {
    const presses = c.presses.filter((p) => p.instructor_id === id);
    const stops = presses.filter((p) => p.action === 'stop' && p.counted && p.frame != null);
    const stop = stops.length ? stops[stops.length - 1].frame! : null;
    return {
      id,
      color: instructorColor(i),
      visible: !ui.hiddenInstructors.includes(id),
      started: c.started_by.includes(id),
      presses,
      stopFrame: stop != null && stop > start ? stop : null,
    };
  });
});

// Why the analysis stopped (not the drill end, which is set below).
const END_REASON: Record<string, string> = {
  instructor_stop: 'The analysis ran until the last instructor pressed stop.',
  ended_by_gift: 'The analysis ran until GIFT ended the session.',
  stream_ended: 'The analysis ran until the stream stopped.',
  max_after_drill_end: 'The analysis stopped at the time limit after the drill end (nobody pressed stop).',
  max_after_entry: 'The analysis stopped at the time limit after the first entry (no drill end heard).',
  max_duration: 'The analysis stopped at the maximum session length.',
  max_frames_after_first_entry: 'The analysis stopped at the frame limit after the first entry.',
};

const endLine = computed(() => {
  const r = control.value?.end_reason ?? '';
  return END_REASON[r] ?? (r ? `The analysis stopped: ${r.replace(/_/g, ' ')}.` : '');
});

const endFrame = computed(() => session.session?.drill_window?.end_frame ?? null);

const refHint = computed(() => {
  const dw = session.session?.drill_window;
  if (dw?.end_source === 'instructor') {
    return 'The drill end was set by hand (Reset on the drill-end flag undoes it).';
  }
  const fromSpeech =
    dw?.end_source === 'speech' || (dw?.end_source == null && !dw?.end_uncertain);
  if (fromSpeech) {
    return "The drill end comes from the drill-end call heard; the reference instructor's stop is used only when no call is heard.";
  }
  // The engine's reference is the first to press start; when they pressed
  // no stop, the next in start order who did stands in.
  const first = control.value?.started_by?.[0];
  const ref = dw?.reference_instructor;
  const standIn =
    dw?.end_source === 'instructor_stop' && !session.session?.overrides?.reference_instructor &&
    first && ref && first !== ref;
  return standIn
    ? `No drill-end call was heard: the drill ends at ${ref}'s stop (${first}, who started first, pressed no stop).`
    : "No drill-end call was heard: the drill ends at the reference instructor's stop.";
});

const EFFECT: Record<string, string> = {
  started: 'started the session',
  joined: 'joined',
  stopped: 'stopped (others still observing)',
  ended: 'stopped last - ended the session',
  already_started: 'repeat (already started)',
  already_stopped: 'repeat (already stopped)',
  not_started: 'not counted (never pressed start)',
  after_end: 'after the end (not counted)',
};

function pressTitle(p: InstructorPress): string {
  const what = EFFECT[p.effect] ?? p.effect;
  return `${p.instructor_id}: ${p.action} - ${what}\nframe ${p.frame ?? '-'} · received ${p.received_at}`;
}
</script>

<style scoped>
h4 {
  margin: 16px 0 8px;
  font-size: 0.78em;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--color-muted);
}
.muted {
  color: var(--color-muted);
}
.small {
  font-size: 0.85em;
}
ul {
  list-style: none;
  padding: 0;
  margin: 0;
}
.inst-row {
  padding: 5px 0;
  border-bottom: 1px solid var(--color-border);
}
.line {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
}
.line + .line {
  margin-top: 4px;
  padding-left: 20px;
}
.show {
  display: flex;
  align-items: center;
  gap: 6px;
  flex: 1;
  min-width: 0;
  cursor: pointer;
}
.swatch {
  width: 10px;
  height: 10px;
  border-radius: 2px;
  flex: none;
}
.name {
  font-size: 0.88em;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.ref {
  font-size: 0.78em;
  color: var(--color-muted);
  display: flex;
  align-items: center;
  gap: 3px;
  cursor: pointer;
}
.ref.disabled {
  opacity: 0.5;
  cursor: default;
}
.press,
.end-here,
.reset {
  background: var(--color-bg-elev);
  color: var(--color-text);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 0.76em;
  cursor: pointer;
}
.press.uncounted {
  opacity: 0.5;
  border-style: dashed;
}
.end-here {
  border-color: #86efac;
}
.press:disabled,
.end-here:disabled,
.reset:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
.hint {
  margin-top: 6px;
}
</style>
