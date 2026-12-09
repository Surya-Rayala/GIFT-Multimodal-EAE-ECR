<template>
  <section v-if="control && rows.length" class="instructors">
    <h4>Instructors</h4>
    <p class="muted small">{{ endLine }}</p>
    <ul>
      <li v-for="row in rows" :key="row.id" class="inst-row">
        <div class="line">
          <label class="show" title="Show this instructor's lane on the timeline">
            <input
              type="checkbox"
              :checked="row.visible"
              @change="ui.setInstructorVisible(row.id, ($event.target as HTMLInputElement).checked)"
            />
            <span class="swatch" :style="{ background: row.color }" />
            <span class="name">{{ row.id }}</span>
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
    <p v-if="endHint" class="muted small hint">{{ endHint }}</p>
  </section>
</template>

<script setup lang="ts">
// Live-stream sessions: every instructor's start/stop presses, which of them
// are shown on the timeline, and "End here" to move the drill end to a stop.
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

// With no drill-end call heard, the engine ends the drill at the stop of the
// first instructor to press start, or of the next in start order who pressed
// stop when they did not. Other ends are explained by the drill-end flag.
const endHint = computed(() => {
  const dw = session.session?.drill_window;
  const who = dw?.reference_instructor;
  if (dw?.end_source !== 'instructor_stop' || !who) return '';
  const first = control.value?.started_by?.[0];
  return first && first !== who
    ? `No drill-end call was heard, so the drill ends at ${who}'s stop (${first}, who started first, pressed no stop).`
    : `No drill-end call was heard, so the drill ends at ${who}'s stop (the first to press start).`;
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
.press,
.end-here {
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
  border-color: var(--color-drill);
}
.press:disabled,
.end-here:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
.hint {
  margin-top: 6px;
}
</style>
