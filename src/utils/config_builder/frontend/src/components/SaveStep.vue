<template>
  <div class="page">
    <div class="page-grid">
      <div class="side">
        <HelpCard
          title="Check and save"
          :steps="[
            'Fix anything listed under Needs fixing - Save stays off until then.',
            'Look over the room files and the values; changed ones are marked.',
            'Press Save. The room files that changed are written first, then the config. Existing files are replaced only after you confirm.',
          ]"
          why="The config points at the room's files and holds only these settings. Everything else (models, tracker) uses the engine's built-in defaults, so configs stay short and the same across rooms."
        />

        <section class="card">
          <h3>Target</h3>
          <p class="path-line">{{ builder.preview?.path || '(set the save folder and file name in Setup)' }}</p>
          <p v-if="builder.preview?.exists" class="warn small">This file exists and will be replaced.</p>
        </section>

        <section class="card">
          <h3>Room files</h3>
          <p class="path-line">{{ builder.room.folder || '(set the room folder in Room)' }}</p>
          <table v-if="roomFiles.length" class="files">
            <tbody>
              <tr v-for="f in roomFiles" :key="f.kind">
                <td class="fname" :title="f.path">{{ f.file }}</td>
                <td class="badge-cell"><span class="badge" :class="f.action">{{ ACTION[f.action] }}</span></td>
              </tr>
            </tbody>
          </table>
          <p v-else class="muted small">Listed once the room has nothing to fix.</p>
          <p v-if="roomFiles.length && !toWrite" class="muted small">All up to date - only the config is written.</p>
        </section>

        <section v-if="builder.previewError" class="card">
          <p class="err">{{ builder.previewError }}</p>
        </section>

        <section v-if="errors.length" class="card">
          <h3 class="err">Needs fixing</h3>
          <ul class="msgs"><li v-for="m in errors" :key="m" class="err">{{ m }}</li></ul>
        </section>
        <section v-if="warnings.length" class="card">
          <h3 class="warn">Worth a look</h3>
          <ul class="msgs"><li v-for="m in warnings" :key="m" class="warn">{{ m }}</li></ul>
        </section>
        <section v-if="!errors.length && builder.preview" class="card">
          <p class="ok">Ready to save.</p>
        </section>

        <section v-if="builder.opened" class="card">
          <h3>From <span class="fname">{{ builder.opened.filename }}</span></h3>
          <p v-if="builder.opened.dropped.legacy.length" class="small">
            Left out (not used anymore):
            <code v-for="k in builder.opened.dropped.legacy" :key="k">{{ k }}</code>
          </p>
          <p v-if="builder.opened.dropped.redundant.length" class="small">
            Left out (same as the built-in default):
            <code v-for="k in builder.opened.dropped.redundant" :key="k">{{ k }}</code>
          </p>
          <p v-if="Object.keys(builder.kept).length" class="small">
            Kept as they are:
            <code v-for="k in Object.keys(builder.kept)" :key="k">{{ k }}</code>
          </p>
        </section>
      </div>

      <div class="main">
        <section class="card">
          <h3>Values</h3>
          <table class="review">
            <colgroup><col class="c-label" /><col /><col class="c-mark" /></colgroup>
            <tbody>
              <template v-for="g in review" :key="g.title">
                <tr class="group"><td colspan="3">{{ g.title }}</td></tr>
                <tr v-for="r in g.rows" :key="r.label" :class="{ changed: r.changed }">
                  <td class="label">{{ r.label }}</td>
                  <td class="value" :title="r.title || r.value">{{ r.value }}</td>
                  <td class="mark">{{ r.changed ? 'changed' : '' }}</td>
                </tr>
              </template>
            </tbody>
          </table>
        </section>

        <details class="card" open>
          <summary>config file (JSON)</summary>
          <pre v-if="builder.preview?.json" class="json">{{ builder.preview.json }}</pre>
          <p v-else class="muted small">Shown once nothing needs fixing.</p>
        </details>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted } from 'vue';

import HelpCard from './HelpCard.vue';
import { useBuilderStore } from '@/stores/builder';
import type { Field, FieldValue, RoomFile } from '@/types/models';
import { plural } from '@/utils/format';

const builder = useBuilderStore();

onMounted(() => void builder.refreshPreview());

const errors = computed(() => builder.preview?.errors ?? []);
const warnings = computed(() => builder.preview?.warnings ?? []);
const roomFiles = computed(() => builder.preview?.room_files ?? []);
const toWrite = computed(() => roomFiles.value.filter((f) => f.action !== 'same').length);
const ACTION: Record<string, string> = { new: 'new', replace: 'replaced', same: 'up to date' };

function show(v: FieldValue, f: Field): string {
  if (f.type === 'bool') return v ? 'On' : 'Off';
  if (Array.isArray(v)) return v.filter(Boolean).map((p) => `"${p}"`).join(', ') || '-';
  return f.unit ? `${v} ${f.unit}` : String(v);
}

const STEP_TITLES: Record<string, string> = { scoring: 'Scoring', speech: 'Speech', processing: 'Processing' };

function tail(p: string): string {
  const parts = p.split(/[\\/]/).filter(Boolean);
  return parts.length > 3 ? `.../${parts.slice(-3).join('/')}` : p;
}

type Row = { label: string; value: string; title?: string; changed: boolean };

const review = computed(() => {
  const r = builder.room;
  // A room row is marked when its file in the plan is new or will be replaced.
  const plan = new Map(roomFiles.value.map((f) => [f.kind, f.action]));
  const differs = (kind: RoomFile['kind']) => (plan.get(kind) ?? 'same') !== 'same';
  const pathRow = (label: string, p: string, empty = '-'): Row =>
    ({ label, value: p ? tail(p) : empty, title: p || undefined, changed: false });
  const camera = r.camera_video
    ? `${tail(r.camera_video)}, frame ${r.camera_frame + 1}`
    : (r.camera_image ? tail(r.camera_image) : '-');
  const groups: { title: string; rows: Row[] }[] = [{
    title: 'Room',
    rows: [
      { label: 'Room name', value: r.name || '-', changed: false },
      { ...pathRow('Clean map', r.clean_map), changed: differs('map') },
      pathRow('Map to pick points on', r.picking_map && r.picking_map !== r.clean_map ? r.picking_map : '',
        'same as the clean map'),
      { label: 'Camera view', value: camera, title: r.camera_video || r.camera_image || undefined, changed: false },
      { label: 'Camera points', value: plural(builder.completePairs, 'pair'), changed: differs('mapping') },
      { label: 'Entry zones', value: String(r.entry_polygons.length), changed: differs('entry_polygons') },
      { label: 'Room outline', value: r.boundary.length ? plural(r.boundary.length, 'point') : '-',
        changed: differs('room_boundary') },
    ],
  }];
  for (const step of ['scoring', 'speech', 'processing']) {
    groups.push({
      title: STEP_TITLES[step],
      rows: builder.fieldsFor(step).map((f) => ({
        label: f.section ? `${f.label} (stream)` : f.label,
        value: show(builder.values[f.key], f),
        changed: builder.isChanged(f),
      })),
    });
  }
  return groups;
});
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
    grid-template-columns: 340px 1fr;
    max-width: 1200px;
    align-items: start;
  }
}
.side, .main {
  display: flex;
  flex-direction: column;
  gap: 12px;
  min-width: 0;
}
.card {
  background: var(--color-bg-elev);
  border: 1px solid var(--color-border);
  border-radius: 6px;
  padding: 12px 14px;
}
.card h3 {
  margin: 0 0 8px;
  font-size: 0.88em;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--color-muted);
}
.card p { margin: 0 0 6px; line-height: 1.7; }
.card h3 .fname { text-transform: none; letter-spacing: normal; }
.card p:last-child { margin-bottom: 0; }
.path-line {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.85em;
  background: var(--color-bg-deep);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 6px 8px;
  word-break: break-all;
}
.msgs { margin: 0; padding-left: 18px; font-size: 0.88em; }
.msgs li { margin-bottom: 4px; }
.err { color: var(--color-danger-text) !important; }
.warn { color: var(--color-warning) !important; }
.ok { color: var(--color-success); font-weight: 600; }
code {
  display: inline-block;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.92em;
  background: var(--color-bg-elev-2);
  border: 1px solid var(--color-border);
  border-radius: 3px;
  padding: 0 5px;
  margin: 0 4px 2px 0;
}
.review {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.88em;
  table-layout: fixed;
}
.review td {
  padding: 4px 6px;
  border-bottom: 1px solid var(--color-border);
  vertical-align: top;
}
.review tr.group td {
  padding-top: 12px;
  font-weight: 600;
  color: var(--color-text);
  border-bottom: 1px solid var(--color-border-strong);
}
.review tr.group:first-child td { padding-top: 0; }
.review .c-label { width: 38%; }
.review .c-mark { width: 70px; }
.review .label { color: var(--color-text-secondary); }
.review .value {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.review .mark { text-align: right; color: var(--color-accent); font-size: 0.9em; }
.review tr.changed .value { color: var(--color-text); font-weight: 600; }
summary {
  cursor: pointer;
  font-size: 0.88em;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--color-muted);
}
.json {
  margin: 10px 0 0;
  max-height: 420px;
  overflow: auto;
  background: var(--color-bg-deep);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 10px;
  font-size: 0.8em;
  line-height: 1.4;
}
.files {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.86em;
}
.files td {
  padding: 3px 4px;
  border-bottom: 1px solid var(--color-border);
}
.files .fname {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  word-break: break-all;
}
.badge-cell { text-align: right; white-space: nowrap; }
.badge {
  display: inline-block;
  padding: 1px 8px;
  border-radius: 10px;
  font-size: 0.85em;
  border: 1px solid var(--color-border);
  color: var(--color-muted);
}
.badge.new { color: var(--color-success); border-color: var(--color-success); }
.badge.replace { color: var(--color-warning); border-color: var(--color-warning); }
.muted { color: var(--color-muted); }
.small { font-size: 0.85em; }
</style>
