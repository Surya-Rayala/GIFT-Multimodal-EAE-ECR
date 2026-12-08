// Geometry for Map Markers: the map scale, the marker solve, and snapping.
//
// Everything is solved in real lengths, in metres (units.ts converts what is
// typed), not map pixels:
//   real = (x / sx, y / sy)        sx, sy = map pixels per metre
// The scale comes from the walls whose real length is known. Normally the map
// has one scale (sx = sy); a stretched map can have one across and one down.
//
// A marker is placed from its measurements, each one of:
//   - distance to a wall: straight out from the wall, at a right angle (the
//     wall's line, extended past its ends if needed);
//   - distance to a point: a wall corner or another marker, in a straight line.
// The marker is the spot that best fits all of them (least squares, started at
// the spot the user clicked). Two measurements fix it; a third is a check.
// Which side of each wall the marker is on comes from that click.

export type Vec2 = [number, number];

export const sub = (a: Vec2, b: Vec2): Vec2 => [a[0] - b[0], a[1] - b[1]];
export const add = (a: Vec2, b: Vec2): Vec2 => [a[0] + b[0], a[1] + b[1]];
export const mul = (a: Vec2, s: number): Vec2 => [a[0] * s, a[1] * s];
export const dot = (a: Vec2, b: Vec2): number => a[0] * b[0] + a[1] * b[1];
export const len = (a: Vec2): number => Math.hypot(a[0], a[1]);
export const dist = (a: Vec2, b: Vec2): number => Math.hypot(a[0] - b[0], a[1] - b[1]);
/** Rotate 90 degrees: (x, y) -> (-y, x). */
export const perp = (a: Vec2): Vec2 => [-a[1], a[0]];
export function unit(a: Vec2): Vec2 {
  const l = len(a);
  return l > 0 ? [a[0] / l, a[1] / l] : [0, 0];
}

// ---------------------------------------------------------------------------
// Walls and scale
// ---------------------------------------------------------------------------

export interface Wall {
  id: number;
  a: Vec2; // map pixels
  b: Vec2;
  /** Real length in metres, or null when not known (the wall still works to measure from). */
  length: number | null;
}

export interface Scale {
  sx: number; // map pixels per metre, across
  sy: number; // map pixels per metre, down
}

export interface WallCheck {
  id: number;
  /** The wall's length on the map, in metres, at the fitted scale. */
  mapLength: number;
  /** mapLength / length - 1 (0 = agrees exactly). */
  error: number;
}

export interface ScaleFit {
  scale: Scale | null;
  checks: WallCheck[];
  /** Why there is no scale (empty when there is one). */
  problem: string;
}

/** Wall length in metres at a scale. */
export function realLength(a: Vec2, b: Vec2, s: Scale): number {
  return Math.hypot((b[0] - a[0]) / s.sx, (b[1] - a[1]) / s.sy);
}

/**
 * The map scale from the walls with a known length.
 *   one scale:  pixels = s * length, least squares over the walls
 *               (s = sum(px * L) / sum(L^2); long walls count most)
 *   stretched:  L^2 = dx^2 / sx^2 + dy^2 / sy^2 for every wall, least squares
 *               in relative terms; needs walls both across and down.
 */
export function fitScale(walls: Wall[], stretched: boolean): ScaleFit {
  const known = walls.filter((w) => w.length != null && w.length > 0 && dist(w.a, w.b) > 0);
  if (!known.length) {
    return { scale: null, checks: [], problem: 'Type the real length of at least one wall.' };
  }
  let scale: Scale;
  if (!stretched) {
    let num = 0;
    let den = 0;
    for (const w of known) {
      const L = w.length as number;
      num += dist(w.a, w.b) * L;
      den += L * L;
    }
    const s = num / den;
    scale = { sx: s, sy: s };
  } else {
    // Unknowns p = 1/sx^2, q = 1/sy^2; row: (dx^2/L^2) p + (dy^2/L^2) q = 1.
    let a11 = 0;
    let a12 = 0;
    let a22 = 0;
    let b1 = 0;
    let b2 = 0;
    for (const w of known) {
      const L2 = (w.length as number) ** 2;
      const u = (w.b[0] - w.a[0]) ** 2 / L2;
      const v = (w.b[1] - w.a[1]) ** 2 / L2;
      a11 += u * u;
      a12 += u * v;
      a22 += v * v;
      b1 += u;
      b2 += v;
    }
    const det = a11 * a22 - a12 * a12;
    // Well posed only with walls in both directions: compare det to its scale.
    if (!(det > 1e-6 * a11 * a22)) {
      return {
        scale: null,
        checks: [],
        problem: 'A stretched scale needs known lengths both across and down the map.',
      };
    }
    const p = (b1 * a22 - b2 * a12) / det;
    const q = (a11 * b2 - a12 * b1) / det;
    if (!(p > 0 && q > 0)) {
      return { scale: null, checks: [], problem: 'These lengths do not fit any stretched scale: check them.' };
    }
    scale = { sx: 1 / Math.sqrt(p), sy: 1 / Math.sqrt(q) };
  }
  const checks = known.map((w) => {
    const mapLength = realLength(w.a, w.b, scale);
    return { id: w.id, mapLength, error: mapLength / (w.length as number) - 1 };
  });
  return { scale, checks, problem: '' };
}

export const toReal = (p: Vec2, s: Scale): Vec2 => [p[0] / s.sx, p[1] / s.sy];
export const toPx = (r: Vec2, s: Scale): Vec2 => [r[0] * s.sx, r[1] * s.sy];

// ---------------------------------------------------------------------------
// Markers
// ---------------------------------------------------------------------------

export type Ref =
  | { kind: 'wall'; id: number }
  | { kind: 'corner'; id: number; end: 'a' | 'b' }
  | { kind: 'marker'; id: number };

export interface Measurement {
  ref: Ref;
  distance: number; // metres, >= 0
  /** For a wall: the side of the wall the marker is on (see sideOf). */
  side: 1 | -1;
}

export interface Marker {
  id: number;
  /** The spot the user clicked: picks the side of each wall and starts the solve. */
  guess: Vec2;
  measurements: Measurement[];
}

/** Which side of wall a->b the point is on: the sign of perp(b - a) . (p - a). */
export function sideOf(w: { a: Vec2; b: Vec2 }, p: Vec2): 1 | -1 {
  return dot(perp(sub(w.b, w.a)), sub(p, w.a)) < 0 ? -1 : 1;
}

export function wallEnd(w: Wall, end: 'a' | 'b'): Vec2 {
  return end === 'a' ? w.a : w.b;
}

/** A measurement as the solver sees it, in metres. */
type Constraint =
  | { kind: 'line'; a: Vec2; n: Vec2; d: number } // n: unit normal toward the marker's side
  | { kind: 'point'; q: Vec2; d: number };

export interface Solve {
  ok: boolean;
  /** Map pixels (ok), else the best guess to draw at. */
  p: Vec2;
  /** Placed by hand: no measurements. */
  byHand: boolean;
  /** Per measurement (in order): measured minus fitted distance, metres. */
  residuals: number[];
  /** Largest |residual|, metres. */
  worst: number;
  /** Residual above which the measurements disagree, metres. */
  tolerance: number;
  /** How squarely the measurements cross, degrees (90 = best; small = weak). */
  angle: number;
  error: string;
}

export const WEAK_ANGLE = 20; // below this the marker moves a lot with small errors
const MIN_ANGLE = 5; // below this it cannot be placed

/** Resolve measurements to constraints; null when a reference is missing. */
function constraints(
  ms: Measurement[],
  walls: Map<number, Wall>,
  placed: Map<number, Vec2>,
  s: Scale,
): Constraint[] | string {
  const out: Constraint[] = [];
  for (const m of ms) {
    if (m.ref.kind === 'wall') {
      const w = walls.get(m.ref.id);
      if (!w) return 'A wall it was measured from was deleted.';
      const a = toReal(w.a, s);
      const b = toReal(w.b, s);
      const n = unit(perp(sub(b, a)));
      if (len(n) === 0) return 'A wall it was measured from has no length.';
      out.push({ kind: 'line', a, n: mul(n, m.side), d: m.distance });
    } else if (m.ref.kind === 'corner') {
      const w = walls.get(m.ref.id);
      if (!w) return 'A wall corner it was measured from was deleted.';
      out.push({ kind: 'point', q: toReal(wallEnd(w, m.ref.end), s), d: m.distance });
    } else {
      const q = placed.get(m.ref.id);
      if (!q) return 'A marker it was measured from is missing or not placed.';
      out.push({ kind: 'point', q: toReal(q, s), d: m.distance });
    }
  }
  return out;
}

function residualsAt(P: Vec2, cs: Constraint[]): number[] {
  return cs.map((c) => (c.kind === 'line' ? dot(c.n, sub(P, c.a)) - c.d : dist(P, c.q) - c.d));
}

/** Gradient of each residual (a unit vector). At a point's own centre the
 * direction is taken from the guess instead. */
function rowsAt(P: Vec2, cs: Constraint[], guess: Vec2): Vec2[] {
  return cs.map((c) => {
    if (c.kind === 'line') return c.n;
    for (const v of [sub(P, c.q), sub(guess, c.q)]) {
      if (len(v) > 1e-12) return unit(v);
    }
    return [1, 0];
  });
}

/** Crossing angle of unit rows: from the eigenvalues of J^T J. */
function crossingAngle(rows: Vec2[]): number {
  let a = 0;
  let b = 0;
  let c = 0;
  for (const r of rows) {
    a += r[0] * r[0];
    b += r[0] * r[1];
    c += r[1] * r[1];
  }
  const tr = a + c;
  const disc = Math.sqrt(Math.max(0, ((a - c) / 2) ** 2 + b * b));
  const lmax = tr / 2 + disc;
  const lmin = Math.max(0, tr / 2 - disc);
  if (lmax <= 0) return 0;
  // Two unit rows at angle t: lmin / lmax = (1 - cos t) / (1 + cos t).
  const ratio = lmin / lmax;
  return (Math.acos(Math.min(1, (1 - ratio) / (1 + ratio))) * 180) / Math.PI;
}

/** Least squares from the guess (Levenberg-Marquardt), in metres. */
function leastSquares(G: Vec2, cs: Constraint[]): Vec2 {
  let P: Vec2 = [G[0], G[1]];
  let cost = residualsAt(P, cs).reduce((s, r) => s + r * r, 0);
  let lambda = 1e-3;
  for (let it = 0; it < 100; it++) {
    const r = residualsAt(P, cs);
    const J = rowsAt(P, cs, G);
    let a = lambda;
    let b = 0;
    let c = lambda;
    let g0 = 0;
    let g1 = 0;
    J.forEach((row, i) => {
      a += row[0] * row[0];
      b += row[0] * row[1];
      c += row[1] * row[1];
      g0 += row[0] * r[i];
      g1 += row[1] * r[i];
    });
    const det = a * c - b * b;
    if (!(Math.abs(det) > 1e-18)) break;
    const step: Vec2 = [-(c * g0 - b * g1) / det, -(a * g1 - b * g0) / det];
    const next = add(P, step);
    const nextCost = residualsAt(next, cs).reduce((s, x) => s + x * x, 0);
    if (nextCost <= cost) {
      P = next;
      lambda = Math.max(1e-12, lambda / 4);
      if (len(step) < 1e-10 * (1 + len(P)) || Math.abs(cost - nextCost) < 1e-24) {
        cost = nextCost;
        break;
      }
      cost = nextCost;
    } else {
      lambda *= 8;
      if (lambda > 1e12) break;
    }
  }
  return P;
}

/**
 * Place one marker. ``placed`` holds the map positions of markers solved
 * before it (a marker measures only from earlier markers).
 */
export function solveMarker(
  m: { guess: Vec2; measurements: Measurement[] },
  walls: Map<number, Wall>,
  placed: Map<number, Vec2>,
  s: Scale | null,
): Solve {
  const base: Solve = {
    ok: false, p: m.guess, byHand: false, residuals: [], worst: 0, tolerance: 0, angle: 90, error: '',
  };
  if (!m.measurements.length) return { ...base, ok: true, byHand: true };
  if (!s) return { ...base, error: 'No map scale yet: type the real length of a wall (Walls step).' };
  const cs = constraints(m.measurements, walls, placed, s);
  if (typeof cs === 'string') return { ...base, error: cs };

  const G = toReal(m.guess, s);
  // A point at distance 0 is the marker itself.
  const at = cs.find((c) => c.kind === 'point' && c.d === 0) as { q: Vec2 } | undefined;
  const P = at ? at.q : null;
  if (!P && cs.length < 2) {
    return { ...base, error: 'Add a second measurement: one alone does not fix the spot.' };
  }
  const sol = P ?? leastSquares(G, cs);
  const residuals = residualsAt(sol, cs).map((r) => -r);
  const worst = residuals.reduce((w, r) => Math.max(w, Math.abs(r)), 0);
  const maxD = cs.reduce((w, c) => Math.max(w, c.d), 0);
  const tolerance = Math.max(2 / Math.min(s.sx, s.sy), 0.01 * maxD);
  const angle = P ? 90 : crossingAngle(rowsAt(sol, cs, G));
  const out: Solve = { ...base, ok: true, p: toPx(sol, s), residuals, worst, tolerance, angle };
  if (!P && angle < MIN_ANGLE) {
    return {
      ...out,
      ok: false,
      p: m.guess,
      error: 'These measurements run almost parallel, so they cannot fix the spot. Measure from a wall (or point) in another direction.',
    };
  }
  return out;
}

/** Place every marker in order (later markers may measure from earlier ones). */
export function solveAll(markers: Marker[], walls: Wall[], s: Scale | null): Map<number, Solve> {
  const wallMap = new Map(walls.map((w) => [w.id, w] as const));
  const placed = new Map<number, Vec2>();
  const out = new Map<number, Solve>();
  for (const m of markers) {
    const res = solveMarker(m, wallMap, placed, s);
    out.set(m.id, res);
    if (res.ok) placed.set(m.id, res.p);
  }
  return out;
}

/** Where a measurement's dimension line ends, in map pixels (the foot on the
 * wall's line, or the point), for drawing. */
export function measurementEnd(
  ref: Ref,
  from: Vec2,
  walls: Map<number, Wall>,
  placed: Map<number, Vec2>,
  s: Scale | null,
): Vec2 | null {
  if (ref.kind === 'wall') {
    const w = walls.get(ref.id);
    if (!w) return null;
    if (!s) return footOnLine(from, w.a, w.b);
    const a = toReal(w.a, s);
    const n = unit(perp(sub(toReal(w.b, s), a)));
    const P = toReal(from, s);
    return toPx(sub(P, mul(n, dot(n, sub(P, a)))), s);
  }
  if (ref.kind === 'corner') {
    const w = walls.get(ref.id);
    return w ? wallEnd(w, ref.end) : null;
  }
  return placed.get(ref.id) ?? null;
}

// ---------------------------------------------------------------------------
// Picking and snapping (map pixels)
// ---------------------------------------------------------------------------

/** The foot of the perpendicular from p on the (infinite) line a-b. */
export function footOnLine(p: Vec2, a: Vec2, b: Vec2): Vec2 {
  const d = sub(b, a);
  const l2 = dot(d, d);
  if (l2 === 0) return a;
  return add(a, mul(d, dot(sub(p, a), d) / l2));
}

/** Distance from p to the segment a-b, and the closest point on it. */
export function toSegment(p: Vec2, a: Vec2, b: Vec2): { d: number; q: Vec2; t: number } {
  const d = sub(b, a);
  const l2 = dot(d, d);
  const t = l2 === 0 ? 0 : Math.max(0, Math.min(1, dot(sub(p, a), d) / l2));
  const q = add(a, mul(d, t));
  return { d: dist(p, q), q, t };
}

/**
 * The walls a marker at p is most likely measured from: the nearest wall,
 * then the nearest one crossing it at 30 degrees or more.
 */
export function nearestWalls(walls: Wall[], p: Vec2): Wall[] {
  const byDist = [...walls].sort((w1, w2) => toSegment(p, w1.a, w1.b).d - toSegment(p, w2.a, w2.b).d);
  if (!byDist.length) return [];
  const first = byDist[0];
  const u = unit(sub(first.b, first.a));
  const second = byDist.slice(1).find((w) => Math.abs(dot(u, unit(sub(w.b, w.a)))) <= Math.cos(Math.PI / 6));
  return second ? [first, second] : [first];
}

export interface MapLines {
  lines: Array<[Vec2, Vec2]>;
  points: Vec2[];
}

export interface Snap {
  p: Vec2;
  kind: 'corner' | 'line' | 'none';
}

/**
 * Snap a click to the map: a corner or line end (the map's, or a wall's)
 * within tol; else onto a map line within tol; else the click itself.
 */
export function snap(p: Vec2, tol: number, map: MapLines, walls: Wall[]): Snap {
  const ends: Vec2[] = [...map.points, ...walls.flatMap((w) => [w.a, w.b])];
  let best: Vec2 | null = null;
  let bestD = tol;
  for (const q of ends) {
    const d = dist(p, q);
    if (d <= bestD) {
      best = q;
      bestD = d;
    }
  }
  if (best) return { p: best, kind: 'corner' };
  let onLine: Vec2 | null = null;
  let lineD = tol * 0.75;
  for (const [a, b] of map.lines) {
    const r = toSegment(p, a, b);
    if (r.d <= lineD) {
      onLine = r.q;
      lineD = r.d;
    }
  }
  return onLine ? { p: onLine, kind: 'line' } : { p, kind: 'none' };
}

/**
 * Fit a drawn wall onto the map line it was drawn along: when both ends lie
 * within tol of one map line (and it runs the same way), move the ends onto
 * that line so the wall follows the drawing exactly.
 */
export function fitToMapLine(a: Vec2, b: Vec2, map: MapLines, tol = 2.5): [Vec2, Vec2] {
  const u = unit(sub(b, a));
  let best: [Vec2, Vec2] | null = null;
  let bestErr = Infinity;
  for (const [p, q] of map.lines) {
    if (Math.abs(dot(u, unit(sub(q, p)))) < Math.cos((3 * Math.PI) / 180)) continue;
    const fa = footOnLine(a, p, q);
    const fb = footOnLine(b, p, q);
    const err = Math.max(dist(a, fa), dist(b, fb));
    if (err <= tol && err < bestErr) {
      best = [fa, fb];
      bestErr = err;
    }
  }
  return best ?? [a, b];
}
