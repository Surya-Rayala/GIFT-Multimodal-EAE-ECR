<template>
  <div class="pane">
    <div class="side">
      <HelpCard
        title="Place each marker from its measurements"
        :steps="[
          'Click the map near a marker. The two nearest walls become A and B.',
          'Type its distance to each wall: straight out from the wall, at a right angle (the dashed lines). Type it as read (2\' 6&quot;, 0.76 m); the box beside it is its unit.',
          'Wrong wall? Click its letter, then the wall, corner or marker it was measured from. Add C to check.',
          'Enter adds the marker. Click a marker to change it.',
        ]"
        why="Two distances fix a marker: the walls do not have to meet at a corner. Each wall's side is the side you clicked, so markers in corridors or outside a room work too."
      />

      <section v-if="d" class="card focus">
        <h3>{{ d.editingId == null ? 'New marker' : `Marker ${store.markerNumber(d.editingId)}` }}</h3>

        <div v-for="(r, i) in d.rows" :key="i" class="mrow">
          <div class="mline">
            <span class="tag" :style="{ background: measureColor(i) }">{{ measureLetter(i) }}</span>
            <button
              class="ref"
              :class="{ empty: !r.ref, picking: d.picking === i }"
              type="button"
              tabindex="-1"
              title="Change what it was measured from: click here, then on the map"
              @click="togglePick(i)"
            >
              {{ d.picking === i ? 'click on the map...' : refLabel(r.ref) }}
            </button>
            <input
              :ref="(el) => (inputs[i] = el as HTMLInputElement | null)"
              class="num"
              :class="{ bad: !!store.rowParse[i]?.error }"
              type="text"
              inputmode="decimal"
              spellcheck="false"
              :value="r.text"
              :placeholder="r.ref?.kind === 'wall' ? 'out from wall' : 'straight line'"
              :title="store.rowParse[i]?.error || `Type it as read: 2' 6&quot;, 0.76 m, 76 cm. A plain number is in ${UNIT_LABEL[r.unit]}.`"
              @input="store.patchRow(i, { text: ($event.target as HTMLInputElement).value })"
              @blur="store.tidyRow(i)"
              @keydown.enter.prevent="onCommit"
            />
            <UnitSelect :unit="r.unit" @change="(u) => store.setRowUnit(i, u)" />
            <button
              v-if="r.ref?.kind === 'wall'"
              class="icon plain"
              type="button"
              tabindex="-1"
              title="The marker is on the other side of this wall"
              @click="store.patchRow(i, { side: r.side === 1 ? -1 : 1 })"
            >&#8693;</button>
            <button class="icon" type="button" tabindex="-1" title="Remove this measurement" @click="store.removeRow(i)">&times;</button>
          </div>
          <p v-if="store.rowParse[i]?.error" class="rnote bad">{{ store.rowParse[i].error }}</p>
          <p v-else-if="residualText(i)" class="rnote" :class="residualClass(i)">{{ residualText(i) }}</p>
        </div>

        <button class="link" type="button" @click="onAddRow">+ Add a measurement</button>

        <p v-if="store.draftBlocked" class="notice">{{ store.draftBlocked }}</p>
        <p v-else class="good small">{{ placedText }}</p>
        <p v-if="!store.draftBlocked && warning" class="notice">{{ warning }}</p>

        <div class="actions">
          <button class="primary" type="button" :disabled="!!store.draftBlocked" @click="onCommit">
            {{ d.editingId == null ? 'Add marker' : 'Save changes' }}
          </button>
          <button class="secondary" type="button" @click="store.cancelDraft()">Cancel</button>
          <button v-if="d.editingId != null" class="secondary" type="button" @click="onDelete(d.editingId)">Delete</button>
        </div>
        <button class="link small" type="button" @click="onByHand">
          Place by hand instead (no measurements: it stays where you clicked)
        </button>
      </section>

      <div v-else class="status-line">
        <strong>Next:</strong>
        {{ store.scale ? 'click the map near a marker.' : 'set the scale first: type a wall length in the Walls step.' }}
      </div>

      <p v-if="pickMessage" class="notice">{{ pickMessage }}</p>

      <section class="card">
        <h3>Markers ({{ store.markers.length }})</h3>
        <ol v-if="store.markers.length" class="list">
          <li
            v-for="(m, i) in store.markers"
            :key="m.id"
            class="clickable"
            :class="{ selected: d?.editingId === m.id }"
            @click="onOpen(m.id)"
          >
            <span class="tag" :style="{ background: tagColor(m.id) }">{{ i + 1 }}</span>
            <span class="grow small summary">{{ summary(m) }}</span>
            <span class="badge" :class="status(m.id).cls" :title="status(m.id).title">{{ status(m.id).text }}</span>
            <button class="icon" type="button" title="Delete this marker" @click.stop="onDelete(m.id)">&times;</button>
          </li>
        </ol>
        <p v-else class="muted small">No markers yet.</p>
      </section>
    </div>

    <div class="main">
      <MapCanvas
        :src="mapSrc"
        emptyText="Choose the map in Setup."
        :hint="hint"
        :shapes="shapes"
        :scaleBar="scaleBar"
        @click="onClick"
        @hover="onHover"
      />
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue';

import HelpCard from './HelpCard.vue';
import MapCanvas, { type Shape } from './MapCanvas.vue';
import UnitSelect from './UnitSelect.vue';
import './pane.css';
import { imageUrl } from '@/api/client';
import { useMarkersStore, type MarkerEntry } from '@/stores/markers';
import {
  dist,
  measurementEnd,
  toSegment,
  WEAK_ANGLE,
  wallEnd,
  type Ref,
  type Vec2,
} from '@/utils/geometry';
import { MARKER, MARKER_OPEN, PROBLEM, measureColor, measureLetter } from '@/utils/palette';
import { formatLength, formatNumber, metresPer, UNIT_LABEL, type Unit } from '@/utils/units';

const WALL_FAINT = '#94a3b8';

const store = useMarkersStore();
const d = computed(() => store.draft);
const inputs = ref<Array<HTMLInputElement | null>>([]);
const pickMessage = ref('');
const hoverAt = ref<{ p: Vec2; tol: number } | null>(null);

const mapSrc = computed(() => (store.mapSize ? imageUrl(store.mapPath) : ''));
const scaleBar = computed(() => (store.scale ? { pxPerUnit: store.scale.sx * metresPer(store.unit), unit: store.unit } : null));

// ----------------------------- labels ----------------------------------
/** The walls meeting at a corner ref's point (just its own wall at a free end). */
function cornerWalls(r: Extract<Ref, { kind: 'corner' }>): number[] {
  const w = store.wallMap.get(r.id);
  if (!w) return [r.id];
  const p = wallEnd(w, r.end);
  const ids = store.walls.filter((x) => dist(x.a, p) < 0.5 || dist(x.b, p) < 0.5).map((x) => x.id);
  return ids.length ? ids.sort((a, b) => a - b) : [r.id];
}

function refLabel(r: Ref | null): string {
  if (!r) return 'choose...';
  if (r.kind === 'wall') return `wall W${r.id}`;
  if (r.kind === 'corner') {
    const ids = cornerWalls(r);
    return ids.length > 1 ? `corner W${ids.join('/W')}` : `end of W${r.id}`;
  }
  return `marker ${store.markerNumber(r.id)}`;
}

function shortRef(r: Ref): string {
  if (r.kind === 'wall') return `W${r.id}`;
  if (r.kind === 'corner') {
    const ids = cornerWalls(r);
    return ids.length > 1 ? `W${ids.join('/W')} corner` : `W${r.id} end`;
  }
  return `M${store.markerNumber(r.id)}`;
}

function summary(m: MarkerEntry): string {
  if (!m.measurements.length) return 'by hand';
  return m.measurements.map((x) => `${shortRef(x.ref)} ${formatLength(x.distance, x.unit)}`).join(' · ');
}

/** The unit to report a marker's disagreement in: its first measurement's. */
function markerUnit(id: number): Unit {
  return store.markers.find((m) => m.id === id)?.measurements[0]?.unit ?? store.unit;
}

function status(id: number): { text: string; cls: string; title: string } {
  const s = store.solves.get(id);
  if (!s) return { text: '', cls: 'none', title: '' };
  if (!s.ok) return { text: 'not placed', cls: 'bad', title: s.error };
  if (s.byHand) return { text: 'by hand', cls: 'none', title: 'No measurements: placed where it was clicked.' };
  if (s.worst > s.tolerance) {
    return { text: 'check', cls: 'warn', title: `Its measurements disagree by up to ${formatLength(s.worst, markerUnit(id))}.` };
  }
  if (s.angle < WEAK_ANGLE) {
    return { text: 'weak', cls: 'warn', title: `Its measurements cross at only ${Math.round(s.angle)} degrees.` };
  }
  return { text: 'ok', cls: 'ok', title: '' };
}

function tagColor(id: number): string {
  const s = store.solves.get(id);
  return s && !s.ok ? PROBLEM : MARKER;
}

/** Row index -> index among the measurements that count. */
const countedIndex = computed(() => {
  const out = new Map<number, number>();
  let k = 0;
  (d.value?.rows ?? []).forEach((r, i) => {
    if (r.ref && store.rowParse[i]?.value != null) out.set(i, k++);
  });
  return out;
});

function residualText(i: number): string {
  const s = store.draftSolve;
  const k = countedIndex.value.get(i);
  if (!s || !s.ok || k == null || store.draftMeasurements.length < 3) return '';
  const r = Math.abs(s.residuals[k]);
  const u = store.rowParse[i].unit;
  const off = formatLength(r, u);
  if (r > s.tolerance) return `off by ${off}: check this one`;
  return off === formatLength(0, u) ? 'fits' : `fits (off by ${off})`;
}

function residualClass(i: number): string {
  const s = store.draftSolve;
  const k = countedIndex.value.get(i);
  if (!s || k == null) return '';
  return Math.abs(s.residuals[k]) <= s.tolerance ? 'good' : 'warn';
}

const placedText = computed(() => {
  const s = store.draftSolve;
  if (!s || !s.ok) return '';
  const at = `(${formatNumber(s.p[0], 1)}, ${formatNumber(s.p[1], 1)}) px`;
  if (store.draftMeasurements.length >= 3 && s.worst <= s.tolerance) {
    return `Placed at ${at}. The ${store.draftMeasurements.length} measurements agree.`;
  }
  return `Placed at ${at}.`;
});

const warning = computed(() => {
  const s = store.draftSolve;
  if (!s || !s.ok || s.byHand) return '';
  if (s.worst > s.tolerance) {
    const u = store.draftMeasurements[0]?.unit ?? store.unit;
    return `The measurements disagree by up to ${formatLength(s.worst, u)}: the marker sits at the best fit. Check the one marked above.`;
  }
  if (s.angle < WEAK_ANGLE) {
    return `These measurements cross at only ${Math.round(s.angle)} degrees, so a small measuring error moves the marker a lot. Measure from a wall in another direction if you can.`;
  }
  return '';
});

const hint = computed(() => {
  const dr = d.value;
  if (dr?.picking != null) {
    return `Click what ${measureLetter(dr.picking)} was measured from: a wall, a wall corner, or an earlier marker.`;
  }
  if (dr) return 'Type the distances. Click the map to move the rough spot (it picks the side of each wall).';
  return 'Click near a marker to place it, or click a marker to change it.';
});

// ----------------------------- picking ---------------------------------
function markerAt(p: Vec2, tol: number, skip: number | null = null): number | null {
  let best: number | null = null;
  let bestD = tol;
  for (const [id, q] of store.positions) {
    if (id === skip) continue;
    const dd = dist(p, q);
    if (dd <= bestD) {
      best = id;
      bestD = dd;
    }
  }
  return best;
}

/** What a click picks as a reference: a corner or a marker under it, else a wall. */
function pickAt(p: Vec2, tol: number): { ref: Ref | null; error: string } {
  const skip = d.value?.editingId ?? null;
  let best: { ref: Ref; d: number } | null = null;
  for (const w of store.walls) {
    for (const end of ['a', 'b'] as const) {
      const dd = dist(p, wallEnd(w, end));
      if (dd <= tol * 0.7 && (!best || dd < best.d)) best = { ref: { kind: 'corner', id: w.id, end }, d: dd };
    }
  }
  const mk = markerAt(p, tol, skip);
  if (mk != null) {
    const dd = dist(p, store.positions.get(mk) as Vec2);
    if (!best || dd < best.d) {
      if (!store.earlierIds.has(mk)) {
        return { ref: null, error: 'A marker can be measured only from markers listed before it.' };
      }
      if (!store.placed.has(mk)) return { ref: null, error: 'That marker is not placed itself.' };
      best = { ref: { kind: 'marker', id: mk }, d: dd };
    }
  }
  if (best) return { ref: best.ref, error: '' };
  let wall: { id: number; d: number } | null = null;
  for (const w of store.walls) {
    const dd = toSegment(p, w.a, w.b).d;
    if (dd <= tol && (!wall || dd < wall.d)) wall = { id: w.id, d: dd };
  }
  if (wall) return { ref: { kind: 'wall', id: wall.id }, error: '' };
  return { ref: null, error: 'Click on a wall, a wall corner, or an earlier marker.' };
}

function togglePick(i: number): void {
  if (!d.value) return;
  pickMessage.value = '';
  store.patchDraft({ picking: d.value.picking === i ? null : i });
}

async function focusRow(i: number): Promise<void> {
  await nextTick();
  inputs.value[i]?.focus();
}

async function onClick(p: Vec2, tol: number): Promise<void> {
  pickMessage.value = '';
  const dr = d.value;
  if (dr && dr.picking != null) {
    const row = dr.picking;
    const res = pickAt(p, tol);
    if (!res.ref) {
      pickMessage.value = res.error;
      return;
    }
    store.setRowRef(row, res.ref);
    await focusRow(row);
    return;
  }
  if (!dr) {
    const hit = markerAt(p, tol);
    if (hit != null) {
      onOpen(hit);
      return;
    }
    store.startDraft(p);
    const first = store.draft?.rows.findIndex((r) => r.ref) ?? -1;
    if (first >= 0) await focusRow(first);
    return;
  }
  store.moveGuess(p);
}

function onHover(p: Vec2 | null, tol: number): void {
  hoverAt.value = p ? { p, tol } : null;
}

function onOpen(id: number): void {
  pickMessage.value = '';
  store.openMarker(id);
}

async function onAddRow(): Promise<void> {
  store.addRow();
}

function onCommit(): void {
  if (store.draftBlocked) return;
  store.commitDraft(false);
  pickMessage.value = '';
}

function onByHand(): void {
  store.commitDraft(true);
}

function onDelete(id: number): void {
  const n = store.markerNumber(id);
  const users = store.markerUsers(id).map((m) => store.markerNumber(m));
  const msg = users.length
    ? `Delete marker ${n}? Marker${users.length === 1 ? '' : 's'} ${users.join(', ')} measured from it and will lose that measurement.`
    : `Delete marker ${n}?`;
  if (window.confirm(msg)) store.deleteMarker(id);
}

// ----------------------------- drawing ---------------------------------
const shapes = computed<Shape[]>(() => {
  const out: Shape[] = [];
  const dr = d.value;
  const rowsByWall = new Map<number, number>();
  dr?.rows.forEach((r, i) => {
    if (r.ref && r.ref.kind !== 'marker' && !rowsByWall.has(r.ref.id)) rowsByWall.set(r.ref.id, i);
  });

  for (const w of store.walls) {
    const i = rowsByWall.get(w.id);
    const used = i != null && dr?.rows[i].ref?.kind === 'wall';
    out.push({
      kind: 'line', a: w.a, b: w.b, color: used ? measureColor(i as number) : WALL_FAINT, width: used ? 4 : 2,
      label: `W${w.id}`, labelColor: used ? measureColor(i as number) : '#64748b',
    });
  }

  store.markers.forEach((m, idx) => {
    if (dr?.editingId === m.id) return;
    const s = store.solves.get(m.id);
    const p = store.positions.get(m.id) as Vec2;
    out.push({ kind: 'dot', p, color: s && !s.ok ? PROBLEM : MARKER, r: 5, label: String(idx + 1) });
  });

  // hover feedback
  const h = hoverAt.value;
  if (h && dr?.picking != null) {
    const res = pickAt(h.p, h.tol);
    const color = measureColor(dr.picking);
    if (res.ref?.kind === 'wall') {
      const w = store.wallMap.get(res.ref.id);
      if (w) out.push({ kind: 'line', a: w.a, b: w.b, color, width: 6 });
    } else if (res.ref?.kind === 'corner') {
      const w = store.wallMap.get(res.ref.id);
      if (w) out.push({ kind: 'ring', p: wallEnd(w, res.ref.end), color, r: 9, width: 2.5 });
    } else if (res.ref?.kind === 'marker') {
      out.push({ kind: 'ring', p: store.positions.get(res.ref.id) as Vec2, color, r: 10, width: 2.5 });
    }
  } else if (h && !dr) {
    const mk = markerAt(h.p, h.tol);
    if (mk != null) out.push({ kind: 'ring', p: store.positions.get(mk) as Vec2, color: MARKER_OPEN, r: 10, width: 2 });
  }

  if (!dr) return out;

  // the open marker: dimension lines, then the marker itself
  const s = store.draftSolve;
  const from: Vec2 = s && s.ok ? s.p : dr.guess;
  const before = new Map<number, Vec2>();
  for (const id of store.earlierIds) {
    const q = store.placed.get(id);
    if (q) before.set(id, q);
  }
  dr.rows.forEach((r, i) => {
    if (!r.ref) return;
    const color = measureColor(i);
    const end = measurementEnd(r.ref, from, store.wallMap, before, store.scale);
    if (!end) return;
    if (r.ref.kind === 'wall') {
      const w = store.wallMap.get(r.ref.id);
      if (w) {
        // the wall's line, extended to the foot when the foot is past its end
        const t = toSegment(end, w.a, w.b);
        if (t.d > 0.5) out.push({ kind: 'line', a: t.q, b: end, color, width: 1.5, dash: [3, 4] });
      }
    } else {
      out.push({ kind: 'ring', p: end, color, r: 7, width: 2 });
    }
    const p = store.rowParse[i];
    const text = `${measureLetter(i)} ${p?.value != null ? formatLength(p.value, p.unit) : '?'}`;
    out.push({ kind: 'line', a: from, b: end, color, width: 2, dash: [6, 4], label: text });
  });
  const number = dr.editingId != null ? String(store.markerNumber(dr.editingId)) : undefined;
  if (s && s.ok) out.push({ kind: 'dot', p: s.p, color: MARKER_OPEN, r: 6, label: number });
  else out.push({ kind: 'ring', p: dr.guess, color: MARKER_OPEN, r: 7, width: 2, dash: [3, 3] });
  return out;
});

// ----------------------------- keys ------------------------------------
function onKey(ev: KeyboardEvent): void {
  if (ev.key !== 'Escape') return;
  if (d.value?.picking != null) store.patchDraft({ picking: null });
  else if (d.value) store.cancelDraft();
  pickMessage.value = '';
}
onMounted(() => window.addEventListener('keydown', onKey));
onUnmounted(() => window.removeEventListener('keydown', onKey));
</script>

<style scoped>
.mrow {
  display: flex;
  flex-direction: column;
  gap: 3px;
}
.mline {
  display: flex;
  align-items: center;
  gap: 5px;
}
.ref {
  flex: 0 1 84px;
  min-width: 0;
  text-align: left;
  background: var(--color-bg-deep);
  color: var(--color-text);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 4px 7px;
  font-size: 0.85em;
  cursor: pointer;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.ref:hover { border-color: var(--color-accent); }
.ref.empty { color: var(--color-muted); font-style: italic; }
.ref.picking { border-color: var(--color-warning); color: var(--color-warning); font-style: italic; }
.num {
  flex: 1 1 0;
  width: 0;
  min-width: 0;
  background: var(--color-bg-deep);
  color: var(--color-text);
  border: 1px solid var(--color-border);
  border-radius: 4px;
  padding: 4px 7px;
  font-size: 0.9em;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.num:focus { outline: none; box-shadow: var(--focus-ring); }
.num.bad { border-color: var(--color-danger-text); }
.rnote {
  margin: 0 0 0 30px;
  font-size: 0.8em;
  color: var(--color-muted);
}
.rnote.bad { color: var(--color-danger-text); }
.rnote.warn { color: var(--color-warning); }
.rnote.good { color: var(--color-success); }
.summary {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
</style>
