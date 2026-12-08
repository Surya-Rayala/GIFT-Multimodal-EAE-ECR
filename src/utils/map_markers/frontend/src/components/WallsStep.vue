<template>
  <div class="pane">
    <div class="side">
      <HelpCard
        title="Trace the walls you measured from"
        :steps="[
          'Click one end of a wall, then the other. Clicks snap to the map\'s corners and lines (blue ring).',
          'Type the real length of the walls you know: feet and inches in their two boxes (42 and 7), or 12.98 m, 1298 cm; the box at the end is the unit. They set the map scale; long walls give the best scale.',
          'Drag a wall\'s end to adjust it. Esc cancels a wall you started.',
        ]"
        why="Markers are measured from these walls, so trace every wall a marker was measured from. A wall without a known length still works to measure from; only the lengths you type set the scale."
      />

      <div class="status-line" :class="{ awaiting: !!store.wallStart }">
        <strong>Next:</strong>
        {{ store.wallStart ? "click the wall's other end (Esc cancels)." : 'click one end of a wall.' }}
      </div>

      <section class="card">
        <h3>Map scale</h3>
        <p v-if="store.scale" class="mono scale">{{ scaleText }}</p>
        <p v-else class="notice">{{ store.scaleFit.problem }}</p>
        <p v-if="store.scale" class="small muted">
          From {{ known }} wall{{ known === 1 ? '' : 's' }} with a length.
          {{ known === 1 ? 'Add another to check it.' : 'Each wall shows how its map length agrees.' }}
        </p>
        <label class="check">
          <input type="checkbox" :checked="store.stretched" @change="store.stretched = ($event.target as HTMLInputElement).checked" />
          The map is stretched: a separate scale across and down
        </label>
      </section>

      <section class="card">
        <h3>Walls ({{ store.walls.length }})</h3>
        <ul v-if="store.walls.length" class="list">
          <li
            v-for="w in store.walls"
            :key="w.id"
            class="clickable"
            :class="{ selected: store.selectedWall === w.id }"
            @click="store.selectedWall = w.id"
          >
            <span class="tag" :style="{ background: w.id === store.selectedWall ? WALL_SELECTED : WALL }">W{{ w.id }}</span>
            <LengthField
              :ref="(el) => setField(w.id, el)"
              :value="w.length"
              :unit="w.unit"
              placeholder="length?"
              @update="(v, u) => store.setWallLength(w.id, v, u)"
              @unit="(u) => store.setWallUnit(w.id, u)"
              @click.stop="store.selectedWall = w.id"
            />
            <span class="badge" :class="check(w).cls" :title="check(w).title">{{ check(w).text }}</span>
            <span class="grow" />
            <button class="icon" type="button" title="Delete this wall" @click.stop="onDelete(w.id)">&times;</button>
          </li>
        </ul>
        <p v-else class="muted small">No walls yet.</p>
        <div class="actions">
          <button class="secondary" type="button" :disabled="!store.walls.length" @click="onClear">Clear all</button>
        </div>
      </section>
    </div>

    <div class="main">
      <MapCanvas
        :src="mapSrc"
        emptyText="Choose the map in Setup."
        :hint="hint"
        :shapes="shapes"
        :handles="handles"
        :scaleBar="scaleBar"
        @click="onClick"
        @hover="onHover"
        @drag="onDrag"
        @dragEnd="onDragEnd"
      />
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue';

import HelpCard from './HelpCard.vue';
import LengthField from './LengthField.vue';
import MapCanvas, { type Shape } from './MapCanvas.vue';
import './pane.css';
import { imageUrl } from '@/api/client';
import { LENGTH_WARN, useMarkersStore, type WallEntry } from '@/stores/markers';
import { realLength, snap, type Snap, type Vec2 } from '@/utils/geometry';
import { DRAFT, MAP_LINE, SNAP, WALL, WALL_SELECTED } from '@/utils/palette';
import { formatLength, formatNumber, metresPer } from '@/utils/units';

const store = useMarkersStore();

const mapSrc = computed(() => (store.mapSize ? imageUrl(store.mapPath) : ''));
const hover = ref<Snap | null>(null);
const fields = new Map<number, { focus: () => void }>();

function setField(id: number, el: unknown): void {
  if (el) fields.set(id, el as { focus: () => void });
  else fields.delete(id);
}

const known = computed(() => store.walls.filter((w) => w.length != null).length);

const scaleText = computed(() => {
  const s = store.scale;
  if (!s) return '';
  const u = store.unit;
  const k = metresPer(u);
  return store.stretched
    ? `${formatNumber(s.sx * k, 3)} px per ${u} across, ${formatNumber(s.sy * k, 3)} down`
    : `${formatNumber(s.sx * k, 3)} px per ${u}`;
});

const scaleBar = computed(() => (store.scale ? { pxPerUnit: store.scale.sx * metresPer(store.unit), unit: store.unit } : null));

const hint = computed(() => {
  if (store.linesState === 'loading') return "Finding the map's lines...";
  if (store.wallStart) return "Click the wall's other end.";
  return 'Click a wall end to start a wall.';
});

function check(w: WallEntry): { text: string; cls: string; title: string } {
  const s = store.scale;
  if (!s) return { text: 'no scale yet', cls: 'none', title: '' };
  const onMap = realLength(w.a, w.b, s);
  if (w.length == null) {
    return { text: `map ${formatLength(onMap, w.unit)}`, cls: 'none', title: 'Its length on the map at this scale.' };
  }
  const c = store.scaleFit.checks.find((x) => x.id === w.id);
  if (!c) return { text: '', cls: 'none', title: '' };
  if (known.value === 1) return { text: 'sets the scale', cls: 'ok', title: '' };
  const pct = c.error * 100;
  return {
    text: `${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%`,
    cls: Math.abs(c.error) > LENGTH_WARN ? 'warn' : 'ok',
    title: `On the map ${formatLength(c.mapLength, w.unit)} at this scale; typed ${formatLength(w.length, w.unit)}. `
      + 'A big difference means a typo, or the wrong wall.',
  };
}

const handles = computed(() =>
  store.walls.flatMap((w) => [
    { id: `${w.id}:a`, p: w.a },
    { id: `${w.id}:b`, p: w.b },
  ]),
);

const shapes = computed<Shape[]>(() => {
  const out: Shape[] = [];
  for (const [a, b] of store.mapLines.lines) out.push({ kind: 'line', a, b, color: MAP_LINE, width: 1 });
  for (const w of store.walls) {
    const sel = w.id === store.selectedWall;
    const label = w.length != null ? `W${w.id} · ${formatLength(w.length, w.unit)}` : `W${w.id}`;
    out.push({ kind: 'line', a: w.a, b: w.b, color: sel ? WALL_SELECTED : WALL, width: sel ? 4 : 3, label });
    out.push({ kind: 'dot', p: w.a, color: sel ? WALL_SELECTED : WALL, r: 3.5 });
    out.push({ kind: 'dot', p: w.b, color: sel ? WALL_SELECTED : WALL, r: 3.5 });
  }
  if (store.wallStart) {
    out.push({ kind: 'dot', p: store.wallStart, color: DRAFT, r: 4.5 });
    if (hover.value) out.push({ kind: 'line', a: store.wallStart, b: hover.value.p, color: DRAFT, width: 2, dash: [6, 4] });
  }
  if (hover.value?.kind === 'corner') out.push({ kind: 'ring', p: hover.value.p, color: SNAP, r: 8, width: 2 });
  else if (hover.value?.kind === 'line') out.push({ kind: 'square', p: hover.value.p, color: SNAP, r: 4 });
  return out;
});

function snapAt(p: Vec2, tol: number, skipWall: number | null = null): Snap {
  const walls = skipWall == null ? store.walls : store.walls.filter((w) => w.id !== skipWall);
  return snap(p, tol, store.mapLines, walls);
}

function onHover(p: Vec2 | null, tol: number): void {
  hover.value = p ? snapAt(p, tol) : null;
}

async function onClick(p: Vec2, tol: number): Promise<void> {
  const id = store.wallClick(snapAt(p, tol).p);
  if (id != null) {
    await nextTick();
    fields.get(id)?.focus();
  }
}

function parseHandle(id: string): [number, 'a' | 'b'] {
  const [w, end] = id.split(':');
  return [Number(w), end === 'a' ? 'a' : 'b'];
}

function onDrag(id: string, p: Vec2, tol: number): void {
  const [wid, end] = parseHandle(id);
  const s = snapAt(p, tol, wid);
  hover.value = s;
  store.moveWallEnd(wid, end, s.p);
  store.selectedWall = wid;
}

function onDragEnd(id: string): void {
  store.refitWall(parseHandle(id)[0]);
}

function onDelete(id: number): void {
  const users = store.wallUsers(id).map((m) => store.markerNumber(m));
  if (users.length && !window.confirm(
    `Marker${users.length === 1 ? '' : 's'} ${users.join(', ')} measure${users.length === 1 ? 's' : ''} from W${id}. `
    + 'Delete the wall and those measurements?',
  )) return;
  store.deleteWall(id);
}

function onClear(): void {
  const users = new Set(store.walls.flatMap((w) => store.wallUsers(w.id)));
  const msg = users.size
    ? `Delete all walls? ${users.size} marker${users.size === 1 ? '' : 's'} measured from them will lose those measurements.`
    : 'Delete all walls?';
  if (!window.confirm(msg)) return;
  for (const w of [...store.walls]) store.deleteWall(w.id);
}

function onKey(ev: KeyboardEvent): void {
  if (ev.key === 'Escape' && store.wallStart) store.cancelWall();
}
onMounted(() => window.addEventListener('keydown', onKey));
onUnmounted(() => window.removeEventListener('keydown', onKey));
</script>

<style scoped>
.scale { font-size: 0.92em; }
.check {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.85em;
  color: var(--color-text-secondary);
  cursor: pointer;
}
</style>
