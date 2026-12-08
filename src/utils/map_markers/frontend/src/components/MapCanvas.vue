<template>
  <div class="canvas-wrap">
    <header class="canvas-header">
      <span class="hint">{{ hint }}</span>
      <div class="zoom">
        <button type="button" title="Zoom out" :disabled="!imageReady" @click="zoomBy(1 / 1.25)">&minus;</button>
        <button type="button" title="Zoom in" :disabled="!imageReady" @click="zoomBy(1.25)">+</button>
        <button type="button" title="Show the whole map" :disabled="!imageReady" @click="resetView">Fit</button>
      </div>
    </header>
    <div class="canvas-host" ref="hostRef">
      <canvas
        ref="canvasRef"
        :style="{ cursor: dragId ? 'grabbing' : panning && moved ? 'grabbing' : hoverHandle ? 'grab' : cursor || 'crosshair' }"
        @mousedown="onMouseDown"
        @mousemove="onMouseMove"
        @mouseup="onMouseUp"
        @mouseleave="onMouseLeave"
        @wheel.prevent="onWheel"
      />
      <div v-if="!imageReady" class="empty">{{ emptyText }}</div>
    </div>
    <p class="nav muted">Drag to pan &middot; Ctrl + scroll (or + / &minus;) to zoom</p>
  </div>
</template>

<script setup lang="ts">
import { onMounted, onUnmounted, ref, watch } from 'vue';

import type { Vec2 } from '@/utils/geometry';
import { savedView, saveView, type View } from '@/utils/view';

export type Shape =
  | { kind: 'line'; a: Vec2; b: Vec2; color: string; width?: number; dash?: number[]; label?: string; labelColor?: string }
  | { kind: 'dot'; p: Vec2; color: string; r?: number; stroke?: string; label?: string; labelColor?: string }
  | { kind: 'ring'; p: Vec2; color: string; r?: number; width?: number; dash?: number[] }
  | { kind: 'square'; p: Vec2; color: string; r?: number };

const props = defineProps<{
  src: string;
  emptyText?: string;
  hint?: string;
  shapes: Shape[];
  /** Draggable points (e.g. wall ends). */
  handles?: Array<{ id: string; p: Vec2 }>;
  /** Map pixels per unit across, for the scale bar. */
  scaleBar?: { pxPerUnit: number; unit: string } | null;
  cursor?: string;
}>();

const emit = defineEmits<{
  /** A click (not a drag) at a map point; ``tol`` = 10 screen px in map px. */
  (e: 'click', p: Vec2, tol: number): void;
  (e: 'hover', p: Vec2 | null, tol: number): void;
  (e: 'drag', id: string, p: Vec2, tol: number): void;
  (e: 'dragEnd', id: string): void;
}>();

const PICK_PX = 10; // click and snap reach, screen pixels
const HANDLE_PX = 8;

const hostRef = ref<HTMLElement>();
const canvasRef = ref<HTMLCanvasElement>();
const imageReady = ref(false);
const imgEl = new Image();
imgEl.crossOrigin = '';

const view = ref<View>({ x: 0, y: 0, s: 1 });
const panning = ref(false);
const moved = ref(false);
const dragId = ref<string | null>(null);
const hoverHandle = ref(false);
let downAt: { x: number; y: number; vx: number; vy: number } | null = null;
// A handle pressed but not yet moved: becomes a drag past 4 px, else a click.
let pressed: string | null = null;
let resizeObserver: ResizeObserver | null = null;
let rafHandle: number | null = null;

// ----------------------------- image -----------------------------------
watch(
  () => props.src,
  (url) => {
    imageReady.value = false;
    requestDraw();
    if (!url) return;
    imgEl.onload = () => {
      imageReady.value = true;
      const v = savedView(url);
      if (v) view.value = v;
      else fitView();
      requestDraw();
    };
    imgEl.onerror = () => {
      imageReady.value = false;
      requestDraw();
    };
    imgEl.src = url;
  },
  { immediate: true },
);

// ----------------------------- view ------------------------------------
const toImage = (sx: number, sy: number): Vec2 => [(sx - view.value.x) / view.value.s, (sy - view.value.y) / view.value.s];
const toScreen = (p: Vec2): Vec2 => [p[0] * view.value.s + view.value.x, p[1] * view.value.s + view.value.y];
const tol = (): number => PICK_PX / view.value.s;

function setView(v: View): void {
  view.value = v;
  if (props.src) saveView(props.src, v);
  requestDraw();
}

function fitView(): void {
  const host = hostRef.value;
  if (!host || !imageReady.value) return;
  const ww = host.clientWidth;
  const hh = host.clientHeight;
  if (ww <= 0 || hh <= 0) return;
  const s = Math.min(ww / imgEl.naturalWidth, hh / imgEl.naturalHeight) * 0.97;
  setView({ s, x: (ww - imgEl.naturalWidth * s) / 2, y: (hh - imgEl.naturalHeight * s) / 2 });
}

function resetView(): void {
  fitView();
}

function zoomAt(sx: number, sy: number, factor: number): void {
  const [ix, iy] = toImage(sx, sy);
  const s = Math.max(0.05, Math.min(60, view.value.s * factor));
  setView({ s, x: sx - ix * s, y: sy - iy * s });
}

function zoomBy(factor: number): void {
  const host = hostRef.value;
  if (host) zoomAt(host.clientWidth / 2, host.clientHeight / 2, factor);
}

function clampToImage(p: Vec2): Vec2 {
  return [
    Math.max(0, Math.min(imgEl.naturalWidth - 1, p[0])),
    Math.max(0, Math.min(imgEl.naturalHeight - 1, p[1])),
  ];
}

// ----------------------------- events ----------------------------------
function local(ev: MouseEvent): { x: number; y: number } {
  const rect = canvasRef.value!.getBoundingClientRect();
  return { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
}

function handleAt(x: number, y: number): string | null {
  let best: string | null = null;
  let bestD = HANDLE_PX;
  for (const h of props.handles || []) {
    const [hx, hy] = toScreen(h.p);
    const d = Math.hypot(hx - x, hy - y);
    if (d <= bestD) {
      best = h.id;
      bestD = d;
    }
  }
  return best;
}

function onMouseDown(ev: MouseEvent): void {
  if (!imageReady.value || ev.button !== 0) return;
  const { x, y } = local(ev);
  moved.value = false;
  downAt = { x, y, vx: view.value.x, vy: view.value.y };
  pressed = handleAt(x, y);
  panning.value = !pressed;
}

function onMouseMove(ev: MouseEvent): void {
  if (!imageReady.value) return;
  const { x, y } = local(ev);
  if (pressed && downAt && Math.hypot(x - downAt.x, y - downAt.y) > 4) {
    dragId.value = pressed;
    pressed = null;
  }
  if (dragId.value) {
    emit('drag', dragId.value, clampToImage(toImage(x, y)), tol());
    return;
  }
  if (pressed) return;
  if (panning.value && downAt) {
    if (Math.hypot(x - downAt.x, y - downAt.y) > 4) moved.value = true;
    if (moved.value) setView({ ...view.value, x: downAt.vx + (x - downAt.x), y: downAt.vy + (y - downAt.y) });
    return;
  }
  hoverHandle.value = !!handleAt(x, y);
  emit('hover', toImage(x, y), tol());
}

function onMouseUp(ev: MouseEvent): void {
  if (ev.button !== 0) return;
  if (dragId.value) {
    emit('dragEnd', dragId.value);
    dragId.value = null;
    downAt = null;
    return;
  }
  if ((pressed || (panning.value && !moved.value)) && imageReady.value) {
    const { x, y } = local(ev);
    emit('click', clampToImage(toImage(x, y)), tol());
  }
  pressed = null;
  panning.value = false;
  moved.value = false;
  downAt = null;
}

function onMouseLeave(): void {
  pressed = null;
  if (dragId.value) emit('dragEnd', dragId.value);
  dragId.value = null;
  panning.value = false;
  moved.value = false;
  downAt = null;
  hoverHandle.value = false;
  emit('hover', null, tol());
}

function onWheel(ev: WheelEvent): void {
  if (!imageReady.value) return;
  const { x, y } = local(ev);
  if (ev.ctrlKey || ev.metaKey) zoomAt(x, y, -ev.deltaY > 0 ? 1.1 : 1 / 1.1);
  else setView({ ...view.value, x: view.value.x - ev.deltaX, y: view.value.y - ev.deltaY });
}

// ----------------------------- drawing ---------------------------------
function requestDraw(): void {
  if (rafHandle != null) return;
  rafHandle = requestAnimationFrame(() => {
    rafHandle = null;
    draw();
  });
}

function text(ctx: CanvasRenderingContext2D, t: string, x: number, y: number, fill: string): void {
  ctx.font = '600 12px ui-sans-serif, system-ui, sans-serif';
  ctx.lineJoin = 'round';
  ctx.lineWidth = 3.5;
  ctx.strokeStyle = '#ffffff';
  ctx.strokeText(t, x, y);
  ctx.fillStyle = fill;
  ctx.fillText(t, x, y);
}

function drawShape(ctx: CanvasRenderingContext2D, sh: Shape): void {
  if (sh.kind === 'line') {
    const [ax, ay] = toScreen(sh.a);
    const [bx, by] = toScreen(sh.b);
    ctx.beginPath();
    ctx.setLineDash(sh.dash ?? []);
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.strokeStyle = sh.color;
    ctx.lineWidth = sh.width ?? 2;
    ctx.lineCap = 'round';
    ctx.stroke();
    ctx.setLineDash([]);
    if (sh.label) {
      // beside the middle, off the line
      const l = Math.hypot(bx - ax, by - ay) || 1;
      const nx = -(by - ay) / l;
      const ny = (bx - ax) / l;
      const flip = ny > 0 ? -1 : 1; // prefer above
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      text(ctx, sh.label, (ax + bx) / 2 + nx * 11 * flip, (ay + by) / 2 + ny * 11 * flip, sh.labelColor ?? sh.color);
      ctx.textAlign = 'start';
      ctx.textBaseline = 'alphabetic';
    }
  } else if (sh.kind === 'dot') {
    const [x, y] = toScreen(sh.p);
    ctx.beginPath();
    ctx.arc(x, y, sh.r ?? 5, 0, Math.PI * 2);
    ctx.fillStyle = sh.color;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = sh.stroke ?? '#ffffff';
    ctx.stroke();
    if (sh.label) text(ctx, sh.label, x + (sh.r ?? 5) + 4, y - (sh.r ?? 5) - 2, sh.labelColor ?? '#111827');
  } else if (sh.kind === 'ring') {
    const [x, y] = toScreen(sh.p);
    ctx.beginPath();
    ctx.setLineDash(sh.dash ?? []);
    ctx.arc(x, y, sh.r ?? 9, 0, Math.PI * 2);
    ctx.strokeStyle = sh.color;
    ctx.lineWidth = sh.width ?? 2;
    ctx.stroke();
    ctx.setLineDash([]);
  } else {
    const [x, y] = toScreen(sh.p);
    const r = sh.r ?? 5;
    ctx.strokeStyle = sh.color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x - r, y - r, 2 * r, 2 * r);
  }
}

function niceLength(target: number): number {
  const p = Math.pow(10, Math.floor(Math.log10(target)));
  for (const m of [1, 2, 5, 10]) if (m * p >= target) return m * p;
  return 10 * p;
}

function drawScaleBar(ctx: CanvasRenderingContext2D, hh: number): void {
  const sb = props.scaleBar;
  if (!sb || !(sb.pxPerUnit > 0)) return;
  const screenPerUnit = sb.pxPerUnit * view.value.s;
  const units = niceLength(100 / screenPerUnit);
  const w = units * screenPerUnit;
  const x = 14;
  const y = hh - 16;
  ctx.fillStyle = 'rgba(255,255,255,0.85)';
  ctx.fillRect(x - 6, y - 22, w + 12, 30);
  ctx.strokeStyle = '#111827';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x, y - 5);
  ctx.lineTo(x, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y - 5);
  ctx.stroke();
  ctx.font = '600 11px ui-sans-serif, system-ui, sans-serif';
  ctx.fillStyle = '#111827';
  ctx.fillText(`${units} ${sb.unit}`, x, y - 9);
}

function draw(): void {
  const canvas = canvasRef.value;
  const host = hostRef.value;
  if (!canvas || !host) return;
  const dpr = window.devicePixelRatio || 1;
  const ww = host.clientWidth;
  const hh = host.clientHeight;
  if (canvas.width !== Math.floor(ww * dpr) || canvas.height !== Math.floor(hh * dpr)) {
    canvas.width = Math.floor(ww * dpr);
    canvas.height = Math.floor(hh * dpr);
    canvas.style.width = `${ww}px`;
    canvas.style.height = `${hh}px`;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, ww, hh);
  if (!imageReady.value) return;

  ctx.save();
  ctx.translate(view.value.x, view.value.y);
  ctx.scale(view.value.s, view.value.s);
  ctx.imageSmoothingEnabled = view.value.s < 4; // see the pixels when zoomed in
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(imgEl, 0, 0);
  ctx.restore();

  for (const sh of props.shapes) drawShape(ctx, sh);
  drawScaleBar(ctx, hh);
}

// ----------------------------- lifecycle -------------------------------
onMounted(() => {
  resizeObserver = new ResizeObserver(() => {
    if (imageReady.value && !savedView(props.src)) fitView();
    requestDraw();
  });
  if (hostRef.value) resizeObserver.observe(hostRef.value);
  requestDraw();
});

onUnmounted(() => {
  resizeObserver?.disconnect();
  if (rafHandle != null) cancelAnimationFrame(rafHandle);
});

watch(() => [props.shapes, props.scaleBar], () => requestDraw(), { deep: true });

defineExpose({ resetView });
</script>

<style scoped>
.canvas-wrap {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-width: 0;
  min-height: 0;
}
.canvas-header {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 0 0 6px;
  min-height: 28px;
}
.hint {
  flex: 1;
  font-size: 0.88em;
  color: var(--color-text-secondary);
}
.zoom {
  display: inline-flex;
  gap: 4px;
}
.zoom button {
  background: var(--color-bg-elev);
  color: var(--color-text);
  border: 1px solid var(--color-border);
  padding: 2px 10px;
  border-radius: 4px;
  font-size: 0.85em;
  cursor: pointer;
  min-width: 30px;
}
.zoom button:hover:not(:disabled) { background: var(--color-border); }
.zoom button:disabled { opacity: 0.5; cursor: not-allowed; }
.canvas-host {
  position: relative;
  flex: 1;
  border: 1px solid var(--color-border);
  border-radius: 6px;
  background: var(--color-bg-deep);
  overflow: hidden;
  user-select: none;
  min-height: 280px;
}
.canvas-host canvas { display: block; }
.empty {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 16px;
  text-align: center;
  font-size: 0.9em;
  color: var(--color-muted);
  pointer-events: none;
}
.nav {
  margin: 4px 0 0;
  font-size: 0.78em;
}
.muted { color: var(--color-muted); }
</style>
