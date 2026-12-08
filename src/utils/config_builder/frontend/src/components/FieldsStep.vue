<template>
  <div class="page">
    <div class="page-grid">
      <HelpCard :title="guide.title" :steps="guide.steps" :why="guide.why" />

      <div class="groups">
        <section v-for="g in groups" :key="g.key" class="form">
          <header v-if="g.title" class="group-head">
            <h3>{{ g.title }}</h3>
            <p class="muted small">{{ g.help }}</p>
          </header>

          <div v-for="f in g.fields" :key="f.key" class="field" :class="{ changed: builder.isChanged(f) }">
            <div class="field-head">
              <label :for="f.key">{{ f.label }}</label>
              <button
                v-if="builder.isChanged(f)"
                class="reset"
                type="button"
                :title="`Back to the default (${show(f.default, f)})`"
                @click="builder.resetField(f)"
              >Reset to {{ show(f.default, f) }}</button>
            </div>

            <div class="control">
              <template v-if="f.type === 'int' || f.type === 'float'">
                <input
                  :id="f.key"
                  class="num"
                  type="number"
                  :min="f.min"
                  :max="f.max"
                  :step="f.increment"
                  :value="builder.values[f.key]"
                  @change="setNumber(f, ($event.target as HTMLInputElement).value)"
                />
                <span v-if="f.unit" class="unit">{{ f.unit }}</span>
                <span v-if="f.unit === 's' && Number(builder.values[f.key]) >= 120" class="muted small">
                  = {{ minutes(Number(builder.values[f.key])) }}
                </span>
              </template>

              <label v-else-if="f.type === 'bool'" class="toggle">
                <input :id="f.key" type="checkbox" v-model="builder.values[f.key]" />
                <span>{{ builder.values[f.key] ? 'On' : 'Off' }}</span>
              </label>

              <div v-else-if="f.type === 'choice'" class="seg">
                <button
                  v-for="c in f.choices"
                  :id="`${f.key}-${c}`"
                  :key="c"
                  type="button"
                  :class="{ active: builder.values[f.key] === c }"
                  @click="builder.values[f.key] = c"
                >{{ c }}</button>
              </div>

              <div v-else-if="f.type === 'phrases'" class="phrases">
                <div v-for="(p, i) in phrases(f)" :key="i" class="phrase-row">
                  <input
                    :id="i === 0 ? f.key : `${f.key}-${i}`"
                    class="text"
                    type="text"
                    spellcheck="false"
                    placeholder="e.g. room clear"
                    :value="p"
                    @change="setPhrase(f, i, ($event.target as HTMLInputElement).value)"
                  />
                  <button
                    class="icon"
                    type="button"
                    :title="phrases(f).length > 1 ? 'Remove this call' : 'At least one call is needed'"
                    :disabled="phrases(f).length <= 1"
                    @click="removePhrase(f, i)"
                  >&times;</button>
                </div>
                <button class="add" type="button" @click="addPhrase(f)">+ Add call</button>
              </div>

              <input
                v-else
                :id="f.key"
                class="text"
                type="text"
                spellcheck="false"
                v-model.trim="builder.values[f.key]"
              />
            </div>

            <p v-if="rangeError(f)" class="row-error">{{ rangeError(f) }}</p>
            <p class="help">{{ f.help }}</p>
          </div>
        </section>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue';

import HelpCard from './HelpCard.vue';
import { useBuilderStore } from '@/stores/builder';
import type { Field, FieldValue, StepKey } from '@/types/models';

const props = defineProps<{ step: StepKey }>();
const builder = useBuilderStore();

const GUIDES: Partial<Record<StepKey, { title: string; steps: string[]; why: string }>> = {
  scoring: {
    title: 'Scoring settings',
    steps: [
      'Set how many people enter the room.',
      'The two gaps are how long a pause between entrants may last before it counts as hesitation.',
      'The defaults follow doctrine - change them only if your unit trains to different times.',
    ],
    why: 'The entry metrics and the two POD metrics use these values. Move along wall needs no setting: it scales to each person\'s own arm length.',
  },
  speech: {
    title: 'Finding the drill end',
    steps: [
      'Keep speech on, so the drill ends at the "room clear" call.',
      'Add a call for each way your teams say it (e.g. "all clear"). Any of them ends the drill.',
      'Turn on Clean up noisy audio if calls are missed in loud rooms.',
    ],
    why: 'Metrics are scored from the first entry to the call. Processing continues past it, so the instructor can still move the drill end in the Analysis Viewer.',
  },
  processing: {
    title: 'Where it runs',
    steps: [
      'Pick cuda on an NVIDIA machine, mps on a Mac with Apple silicon, cpu otherwise.',
      'Turn off Transcribe while processing video only on laptops that run out of memory.',
      'The live-stream limits matter only for GIFT sessions; the defaults are fine.',
    ],
    why: 'These settings affect speed and memory use, not how the drill is scored.',
  },
};

const guide = computed(() => GUIDES[props.step] ?? { title: '', steps: [], why: '' });

const groups = computed(() => {
  const fields = builder.fieldsFor(props.step);
  const out: { key: string; title: string; help: string; fields: Field[] }[] = [];
  const plain = fields.filter((f) => !f.section);
  if (plain.length) out.push({ key: '', title: '', help: '', fields: plain });
  const sections = [...new Set(fields.map((f) => f.section).filter((s): s is string => !!s))];
  for (const s of sections) {
    const meta = builder.schema?.sections[s];
    out.push({ key: s, title: meta?.title ?? s, help: meta?.help ?? '', fields: fields.filter((f) => f.section === s) });
  }
  return out;
});

function show(v: FieldValue, f: Field): string {
  if (f.type === 'bool') return v ? 'On' : 'Off';
  if (Array.isArray(v)) return v.map((p) => `"${p}"`).join(', ');
  return f.unit ? `${v} ${f.unit}` : String(v);
}

// Drill-end calls: one text box per call. Empty boxes are dropped on save.
function phrases(f: Field): string[] {
  const v = builder.values[f.key];
  return Array.isArray(v) && v.length ? v : [''];
}
function setPhrase(f: Field, i: number, raw: string): void {
  const next = [...phrases(f)];
  next[i] = raw.replace(/\s+/g, ' ').trim().toLowerCase();
  builder.values[f.key] = next;
}
function addPhrase(f: Field): void {
  builder.values[f.key] = [...phrases(f), ''];
}
function removePhrase(f: Field, i: number): void {
  const next = phrases(f).filter((_, j) => j !== i);
  builder.values[f.key] = next.length ? next : [''];
}

function minutes(sec: number): string {
  const h = Math.floor(sec / 3600);
  const m = Math.round((sec % 3600) / 60);
  return h ? `${h} h${m ? ` ${m} min` : ''}` : `${m} min`;
}

function setNumber(f: Field, raw: string): void {
  const n = Number(raw);
  if (raw.trim() === '' || !Number.isFinite(n)) return;
  builder.values[f.key] = f.type === 'int' ? Math.round(n) : n;
}

function rangeError(f: Field): string {
  if (f.type !== 'int' && f.type !== 'float') return '';
  const v = Number(builder.values[f.key]);
  if (f.min != null && f.max != null && (v < f.min || v > f.max)) {
    return `Must be between ${f.min} and ${f.max}.`;
  }
  return '';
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
.groups {
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.form {
  background: var(--color-bg-elev);
  border: 1px solid var(--color-border);
  border-radius: 6px;
  padding: 14px 18px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.group-head h3 {
  margin: 0;
  font-size: 0.95em;
  font-weight: 600;
}
.group-head p { margin: 2px 0 0; }
.field {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding-left: 10px;
  border-left: 2px solid transparent;
}
.field.changed { border-left-color: var(--color-accent); }
.field-head {
  display: flex;
  align-items: baseline;
  gap: 10px;
}
.field-head label {
  font-size: 0.78em;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--color-muted);
}
.reset {
  margin-left: auto;
  background: transparent;
  border: none;
  color: var(--color-accent);
  font-size: 0.8em;
  cursor: pointer;
  padding: 0;
}
.reset:hover { text-decoration: underline; }
.control {
  display: flex;
  align-items: center;
  gap: 8px;
}
.num,
.text {
  background: var(--color-bg-deep);
  color: var(--color-text);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 6px 8px;
  font-size: 0.9em;
}
.num { width: 120px; }
.text { flex: 1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.num:focus, .text:focus { outline: none; box-shadow: var(--focus-ring); }
.unit { color: var(--color-text-secondary); font-size: 0.88em; }
.phrases {
  display: flex;
  flex-direction: column;
  gap: 6px;
  flex: 1;
  max-width: 420px;
}
.phrase-row {
  display: flex;
  gap: 6px;
}
.icon {
  background: transparent;
  color: var(--color-muted);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  width: 30px;
  cursor: pointer;
  font-size: 1em;
}
.icon:hover:not(:disabled) { color: var(--color-danger-text); border-color: var(--color-danger-text); }
.icon:disabled { opacity: 0.35; cursor: default; }
.add {
  align-self: flex-start;
  background: transparent;
  border: none;
  color: var(--color-accent);
  font-size: 0.85em;
  cursor: pointer;
  padding: 2px 0;
}
.add:hover { text-decoration: underline; }
.toggle {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  cursor: pointer;
  font-size: 0.9em;
}
.toggle input { width: 16px; height: 16px; }
.seg {
  display: inline-flex;
  border: 1px solid var(--color-border);
  border-radius: 6px;
  overflow: hidden;
}
.seg button {
  background: transparent;
  color: var(--color-muted);
  border: none;
  padding: 5px 16px;
  font-size: 0.88em;
  cursor: pointer;
  border-right: 1px solid var(--color-border);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.seg button:last-child { border-right: none; }
.seg button.active {
  background: var(--color-accent);
  color: var(--color-bg);
}
.help {
  margin: 0;
  font-size: 0.84em;
  color: var(--color-muted);
  line-height: 1.45;
}
.row-error {
  margin: 0;
  padding: 6px 10px;
  font-size: 0.85em;
  color: var(--color-danger-text);
  background: var(--color-danger-bg);
  border: 1px solid var(--color-danger-text);
  border-radius: 4px;
}
.muted { color: var(--color-muted); }
.small { font-size: 0.85em; }
</style>
