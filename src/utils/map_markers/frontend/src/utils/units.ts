// Lengths as people read them off a tape or a laser measure.
//
// Every length is kept in metres and shown in its own unit:
//   ft  feet and inches, to 1/16 in: 12' 6 1/2"   (inches over 12 carry into feet)
//   m   cm   mm
// Typing: a plain number is in the field's unit. With units, the parts add up:
//   12' 6"   12'-6 1/2"   12' 6   12 ft 6 in   12.5 ft   150"   6 1/2"   1/2"   4 yd
//   3.2 m   320 cm   3200 mm   1 m 20 cm
// Inches, yards and decimal feet become feet and inches; metric keeps the
// first unit typed.

export type Unit = 'ft' | 'm' | 'cm' | 'mm';
export const UNITS: Unit[] = ['ft', 'm', 'cm', 'mm'];
export const UNIT_LABEL: Record<Unit, string> = { ft: 'ft-in', m: 'm', cm: 'cm', mm: 'mm' };

type Word = Unit | 'in' | 'yd';
const METRES: Record<Word, number> = { ft: 0.3048, in: 0.0254, yd: 0.9144, m: 1, cm: 0.01, mm: 0.001 };
const IMPERIAL = new Set<Word>(['ft', 'in', 'yd']);

const WORDS: Array<[RegExp, Word]> = [
  [/^(ft|feet|foot|')$/i, 'ft'],
  [/^(in|inch|inches|")$/i, 'in'],
  [/^(yd|yds|yard|yards)$/i, 'yd'],
  [/^(m|meter|meters|metre|metres)$/i, 'm'],
  [/^(cm|centimeter|centimeters|centimetre|centimetres)$/i, 'cm'],
  [/^(mm|millimeter|millimeters|millimetre|millimetres)$/i, 'mm'],
];

// a fraction ("1/2"), or a number with an optional fraction ("6 1/2",
// "6-1/2"), then an optional unit ("ft", "ft.", ', ")
const TERM = /^\s*(?:(\d+)\s*\/\s*(\d+)|(\d+(?:\.\d*)?|\.\d+)(?:(?:\s+|\s*-\s*)(\d+)\s*\/\s*(\d+))?)\s*([a-z]+\.?|'|")?/i;

/** Metres in one unit. */
export function metresPer(unit: Unit): number {
  return METRES[unit];
}

/** A length in metres, in ``unit``. */
export function toUnit(metres: number, unit: Unit): number {
  return metres / METRES[unit];
}

/** A length in ``unit``, in metres. */
export function fromUnit(value: number, unit: Unit): number {
  return value * METRES[unit];
}

export interface Parsed {
  /** Length in metres; null when empty or invalid. */
  value: number | null;
  /** The unit to show it in: the one typed, or the field's. */
  unit: Unit;
  error: string;
}

/** Read a typed length. A plain number is in ``unit`` (the field's). */
export function parseLength(text: string, unit: Unit): Parsed {
  const src = (text || '').replace(/[’′]/g, "'").replace(/[”″]|''/g, '"').trim();
  const bad = (error: string): Parsed => ({ value: null, unit, error });
  if (!src) return { value: null, unit, error: '' };
  if (/\d,\d/.test(src)) return bad('Use a point for decimals, e.g. 3.25.');
  let rest = src;
  let metres = 0;
  const words: Array<Word | null> = [];
  while (rest.length) {
    const m = TERM.exec(rest);
    if (!m || !m[0].trim()) return bad(`Not a length: "${src}". Try 12' 6", 3.2 m or 320 cm.`);
    let v: number;
    if (m[1] !== undefined) {
      if (Number(m[2]) === 0) return bad('Fraction with zero below the line.');
      v = Number(m[1]) / Number(m[2]);
    } else {
      v = Number(m[3]);
      if (m[4] !== undefined) {
        if (Number(m[5]) === 0) return bad('Fraction with zero below the line.');
        v += Number(m[4]) / Number(m[5]);
      }
    }
    let w: Word | null = null;
    if (m[6] !== undefined) {
      const hit = WORDS.find(([re]) => re.test(m[6].replace(/\.$/, '')));
      if (!hit) return bad(`Unknown unit "${m[6]}": use ft, in, yd, m, cm or mm.`);
      w = hit[1];
    } else if (words.length && words[words.length - 1] === 'ft') {
      w = 'in'; // 12' 6 reads as 12' 6"
    }
    words.push(w);
    metres += v * METRES[w ?? unit];
    rest = rest.slice(m[0].length).replace(/^[\s,+-]+/, '');
  }
  if (words.length > 1 && words.includes(null)) return bad(`Give each part a unit, e.g. 12' 6" or 1 m 20 cm.`);
  const typed = words.filter((w): w is Word => w != null);
  const imperial = typed.some((w) => IMPERIAL.has(w));
  if (imperial && typed.some((w) => !IMPERIAL.has(w))) return bad('Use feet and inches, or metric: not both.');
  const shown: Unit = !typed.length ? unit : imperial ? 'ft' : (typed[0] as Unit);
  return { value: metres, unit: shown, error: '' };
}

// Decimals shown for each metric unit (0.1 mm).
const DIGITS: Record<Exclude<Unit, 'ft'>, number> = { m: 4, cm: 2, mm: 1 };

/** A length with its unit, for labels: 12' 6 1/2", 6 1/2", 3.25 m. */
export function formatLength(metres: number, unit: Unit): string {
  if (unit === 'ft') return feetInches(metres / METRES.ft);
  return `${formatNumber(metres / METRES[unit], DIGITS[unit])} ${unit}`;
}

/** What a length field shows (its unit is beside it; feet and inches keep their marks). */
export function fieldText(metres: number | null, unit: Unit): string {
  if (metres == null) return '';
  if (unit === 'ft') return feetInches(metres / METRES.ft);
  return formatNumber(metres / METRES[unit], DIGITS[unit]);
}

export function formatNumber(value: number, digits = 2): string {
  const s = value.toFixed(digits);
  return s.includes('.') ? s.replace(/\.?0+$/, '') : s;
}

/** Feet as feet and inches, to the nearest 1/16 in: 12' 6 1/2", 12' 0", 6 1/2", 1/4". */
export function feetInches(feet: number): string {
  const n = Math.round(Math.abs(feet) * 192); // sixteenths of an inch
  const sign = feet < 0 && n ? '-' : '';
  const ft = Math.floor(n / 192);
  const rest = n - ft * 192;
  const inch = Math.floor(rest / 16);
  let num = rest - inch * 16;
  let den = 16;
  while (num && num % 2 === 0) {
    num /= 2;
    den /= 2;
  }
  const frac = num ? `${num}/${den}` : '';
  if (ft) return `${sign}${ft}' ${inch}${frac ? ` ${frac}` : ''}"`;
  if (inch) return `${sign}${inch}${frac ? ` ${frac}` : ''}"`;
  return frac ? `${sign}${frac}"` : '0"';
}
