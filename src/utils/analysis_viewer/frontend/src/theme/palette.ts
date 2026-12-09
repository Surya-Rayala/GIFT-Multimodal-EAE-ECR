// Colour maths for the timeline: perceptual distance between colours, as
// seen with normal vision and with the two common colour-vision deficiencies,
// and the automatic choice of instructor colours.
//
// Distances are Euclidean in OKLab, x100 ("dE"). Colour-vision deficiency is
// simulated with Machado, Oliveira & Fernandes (2009) at full severity
// (protanopia, deuteranopia). Two colours are told apart reliably when
// dE >= 15 with normal vision and dE >= 6 under the simulation (the floor
// when something else also identifies the mark: here every lane has a label).

type Vec3 = [number, number, number];

const MACHADO_PROTAN: Vec3[] = [
  [0.152286, 1.052583, -0.204868],
  [0.114503, 0.786281, 0.099216],
  [-0.003882, -0.048116, 1.051998],
];
const MACHADO_DEUTAN: Vec3[] = [
  [0.367322, 0.860646, -0.227968],
  [0.280085, 0.672501, 0.047413],
  [-0.01182, 0.04294, 0.968881],
];

const NORMAL_FLOOR = 15;
const CVD_FLOOR = 6;

const toLinear = (c: number): number => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toGamma = (c: number): number => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
const clamp01 = (c: number): number => Math.max(0, Math.min(1, c));

function hexToLinear(hex: string): Vec3 {
  const h = hex.replace('#', '');
  return [0, 2, 4].map((i) => toLinear(parseInt(h.slice(i, i + 2), 16) / 255)) as Vec3;
}

function linearToHex(lin: Vec3): string {
  return '#' + lin.map((c) => Math.round(toGamma(clamp01(c)) * 255).toString(16).padStart(2, '0')).join('');
}

function oklab([r, g, b]: Vec3): Vec3 {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

/** Linear sRGB of an OKLCH colour (may fall outside [0, 1]: out of gamut). */
function oklchToLinear(L: number, C: number, hueDeg: number): Vec3 {
  const h = (hueDeg * Math.PI) / 180;
  const a = C * Math.cos(h);
  const b = C * Math.sin(h);
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ];
}

function simulate(lin: Vec3, M: Vec3[]): Vec3 {
  return M.map((row) => clamp01(row[0] * lin[0] + row[1] * lin[1] + row[2] * lin[2])) as Vec3;
}

/** A colour with its OKLab coordinates under normal vision and both
 *  simulated deficiencies, precomputed for distance checks. */
type Probe = { hex: string; chroma: number; normal: Vec3; protan: Vec3; deutan: Vec3 };

function probe(hex: string, chroma = 0): Probe {
  const lin = hexToLinear(hex);
  return {
    hex,
    chroma,
    normal: oklab(lin),
    protan: oklab(simulate(lin, MACHADO_PROTAN)),
    deutan: oklab(simulate(lin, MACHADO_DEUTAN)),
  };
}

const dE = (a: Vec3, b: Vec3): number => 100 * Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** How well two colours are told apart: 1 = exactly at the floors (normal
 *  vision dE 15, simulated deficiency dE 6); higher is better. */
function separation(a: Probe, b: Probe): number {
  return Math.min(
    dE(a.normal, b.normal) / NORMAL_FLOOR,
    dE(a.protan, b.protan) / CVD_FLOOR,
    dE(a.deutan, b.deutan) / CVD_FLOOR,
  );
}

/** WCAG relative luminance. */
function luminance(hex: string): number {
  const [r, g, b] = hexToLinear(hex);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** WCAG contrast ratio between two colours. */
export function contrastRatio(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

// APCA 0.0.98G lightness contrast (Lc), after Color.js (MIT). Negative: light
// text on a dark background. Used to choose the ink drawn on a coloured fill.
function apcaY(hex: string): number {
  const h = hex.replace('#', '');
  const [r, g, b] = [0, 2, 4].map((i) => (parseInt(h.slice(i, i + 2), 16) / 255) ** 2.4);
  const y = 0.2126729 * r + 0.7151522 * g + 0.072175 * b;
  return y >= 0.022 ? y : y + (0.022 - y) ** 1.414;
}

function apca(text: string, background: string): number {
  const t = apcaY(text);
  const b = apcaY(background);
  if (Math.abs(b - t) < 0.0005) return 0;
  const c = 1.14 * (b > t ? b ** 0.56 - t ** 0.57 : b ** 0.65 - t ** 0.62);
  return Math.abs(c) < 0.1 ? 0 : (c - Math.sign(c) * 0.027) * 100;
}

const LIGHT_INK = '#ffffff';
const DARK_INK = '#1a1d20';

/** The more readable ink (white or near-black) for text on a coloured fill. */
export function inkOn(fill: string): string {
  return Math.abs(apca(LIGHT_INK, fill)) >= Math.abs(apca(DARK_INK, fill)) ? LIGHT_INK : DARK_INK;
}

// -- instructor colours --------------------------------------------------------

// Instructor colours are picked from bright, clearly coloured candidates
// (OKLCH lightness 0.62-0.78, chroma 0.13-0.18, every 3 degrees of hue) that
// stay readable on the panel (>= 3:1).
const CANDIDATE_L = [0.62, 0.66, 0.7, 0.74, 0.78];
const CANDIDATE_C = [0.13, 0.14, 0.15, 0.16, 0.17, 0.18];
const HUE_STEP = 3;
const PANEL = '#1f2226';

// Instructors share marker shapes and sit in neighbouring lanes, so they must
// differ from each other most; from the other timeline colours they also
// differ by lane and shape, so those count a little less.
const OTHER_COLOURS_WEIGHT = 1.25;

let candidates: Probe[] | null = null;

function candidatePool(): Probe[] {
  if (candidates) return candidates;
  const out: Probe[] = [];
  for (const L of CANDIDATE_L) {
    for (const C of CANDIDATE_C) {
      for (let h = 0; h < 360; h += HUE_STEP) {
        const lin = oklchToLinear(L, C, h);
        if (lin.some((c) => c < -1e-4 || c > 1 + 1e-4)) continue;
        const hex = linearToHex(lin);
        if (contrastRatio(hex, PANEL) < 3) continue;
        out.push(probe(hex, C));
      }
    }
  }
  candidates = out;
  return out;
}

/**
 * A sequence of instructor colours, each as distinct as possible from the
 * colours already on the timeline (``fixed``) and from the instructors before
 * it: every next instructor gets the candidate farthest from all of those.
 * The sequence is deterministic, so an instructor's colour depends only on
 * their place in the start order, never on who is shown or hidden.
 */
export function makeInstructorPalette(fixed: ReadonlyArray<string>): (index: number) => string {
  const fixedProbes = fixed.map((hex) => probe(hex));
  const picked: Probe[] = [];
  const pick = (): void => {
    let best: Probe | null = null;
    let bestScore = -1;
    for (const c of candidatePool()) {
      let toFixed = Infinity;
      for (const f of fixedProbes) toFixed = Math.min(toFixed, separation(c, f));
      let toPicked = Infinity;
      for (const p of picked) toPicked = Math.min(toPicked, separation(c, p));
      const score = Math.min(toPicked, OTHER_COLOURS_WEIGHT * toFixed);
      if (score > bestScore + 1e-9 || (best && Math.abs(score - bestScore) <= 1e-9 && c.chroma > best.chroma)) {
        best = c;
        bestScore = score;
      }
    }
    picked.push(best as Probe);
  };
  return (index: number): string => {
    const i = Math.max(0, Math.trunc(index));
    while (picked.length <= i) pick();
    return picked[i].hex;
  };
}
