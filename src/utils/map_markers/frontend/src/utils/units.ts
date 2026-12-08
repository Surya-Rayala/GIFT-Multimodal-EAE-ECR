// Lengths as people type them off a tape measure.
//
// A plain number is in the project's unit. With units, any mix adds up:
//   12' 6"   12ft 6in   12 ft 6 1/2 in   6 1/2"   3.2 m   320cm   1m 20cm
// The result is converted to the project's unit.

export type Unit = 'ft' | 'in' | 'm' | 'cm';
export const UNITS: Unit[] = ['ft', 'in', 'm', 'cm'];

const METERS: Record<Unit, number> = { ft: 0.3048, in: 0.0254, m: 1, cm: 0.01 };

const UNIT_WORDS: Array<[RegExp, Unit]> = [
  [/^(ft|feet|foot|')$/i, 'ft'],
  [/^(in|inch|inches|")$/i, 'in'],
  [/^(m|meter|meters|metre|metres)$/i, 'm'],
  [/^(cm|centimeter|centimeters|centimetre|centimetres)$/i, 'cm'],
];

// a fraction ("1/2"), or a number with an optional fraction ("6 1/2"), then
// an optional unit word
const TERM = /^\s*(?:(\d+)\s*\/\s*(\d+)|(\d+(?:\.\d*)?|\.\d+)(?:\s+(\d+)\s*\/\s*(\d+))?)\s*([a-z]+|'|")?/i;

/** Convert a length between units. */
export function convert(value: number, from: Unit, to: Unit): number {
  return (value * METERS[from]) / METERS[to];
}

export interface Parsed {
  /** Length in the project's unit; null when empty or invalid. */
  value: number | null;
  error: string;
}

export function parseLength(text: string, unit: Unit): Parsed {
  let rest = (text || '').replace(/[’′]/g, "'").replace(/[”″]|''/g, '"').trim();
  if (!rest) return { value: null, error: '' };
  let meters = 0;
  let terms = 0;
  let unitless = 0;
  while (rest.length) {
    const m = TERM.exec(rest);
    if (!m || !m[0].trim()) return { value: null, error: `Not a length: "${text.trim()}"` };
    let v: number;
    if (m[1] !== undefined) {
      if (Number(m[2]) === 0) return { value: null, error: 'Fraction with zero below the line.' };
      v = Number(m[1]) / Number(m[2]);
    } else {
      v = Number(m[3]);
      if (m[4] !== undefined) {
        if (Number(m[5]) === 0) return { value: null, error: 'Fraction with zero below the line.' };
        v += Number(m[4]) / Number(m[5]);
      }
    }
    let u: Unit = unit;
    if (m[6] !== undefined) {
      const hit = UNIT_WORDS.find(([re]) => re.test(m[6]));
      if (!hit) return { value: null, error: `Unknown unit "${m[6]}" (use ft, in, m or cm).` };
      u = hit[1];
    } else {
      unitless += 1;
    }
    meters += v * METERS[u];
    terms += 1;
    rest = rest.slice(m[0].length).replace(/^[\s,+]+/, '');
  }
  if (terms > 1 && unitless) return { value: null, error: `Give each part a unit, e.g. 12' 6".` };
  return { value: meters / METERS[unit], error: '' };
}

/** A length for display: up to 2 decimals, trailing zeros dropped. */
export function formatLength(value: number, unit: Unit, digits = 2): string {
  return `${formatNumber(value, digits)} ${unit}`;
}

export function formatNumber(value: number, digits = 2): string {
  const s = value.toFixed(digits);
  return s.includes('.') ? s.replace(/\.?0+$/, '') : s;
}

/** The text a length field shows for a stored value. */
export function lengthText(value: number | null): string {
  return value == null ? '' : formatNumber(value, 3);
}

/** Feet as feet and inches, to the nearest 1/8 in (e.g. 12' 6 1/2"). */
export function feetInches(feet: number): string {
  const eighths = Math.round(feet * 96);
  const ft = Math.floor(eighths / 96);
  const restEighths = eighths - ft * 96;
  const inch = Math.floor(restEighths / 8);
  let frac = restEighths - inch * 8;
  let fracText = '';
  if (frac) {
    let den = 8;
    while (frac % 2 === 0) {
      frac /= 2;
      den /= 2;
    }
    fracText = ` ${frac}/${den}`;
  }
  return `${ft}' ${inch}${fracText}"`;
}
