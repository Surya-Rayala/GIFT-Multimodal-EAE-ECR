// Lengths as people read them off a tape or a laser measure.
//
// Every length is kept in metres and shown in its own unit:
//   ft  feet and inches, to 1/16 in: 12' 6 1/2"   (inches over 12 carry into feet)
//   m   cm   mm
// Typing: a plain number is in the field's unit (in ft-in: feet in the feet box,
// inches in the inch box). With units, the parts add up:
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

interface Raw {
  metres: number;
  /** The units written in the text (empty for a plain number). */
  typed: Word[];
  /** Some part was a plain number (in the ``plain`` unit). */
  plain: boolean;
  empty: boolean;
  error: string;
}

/** Add up the parts of a typed length; a plain number is in ``plain``. */
function parseRaw(text: string, plain: Word): Raw {
  const src = (text || '').replace(/[’′]/g, "'").replace(/[”″]|''/g, '"').trim();
  const bad = (error: string): Raw => ({ metres: 0, typed: [], plain: false, empty: false, error });
  if (!src) return { metres: 0, typed: [], plain: false, empty: true, error: '' };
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
    metres += v * METRES[w ?? plain];
    rest = rest.slice(m[0].length).replace(/^[\s,+-]+/, '');
  }
  if (words.length > 1 && words.includes(null)) return bad(`Give each part a unit, e.g. 12' 6" or 1 m 20 cm.`);
  return { metres, typed: words.filter((w): w is Word => w != null), plain: words.includes(null), empty: false, error: '' };
}

/** Combine parsed boxes into one length: shown in feet and inches, or in
 * the first metric unit typed; ``unit`` when nothing says otherwise. */
function combine(raws: Raw[], unit: Unit): Parsed {
  const failed = raws.find((r) => r.error);
  if (failed) return { value: null, unit, error: failed.error };
  if (raws.every((r) => r.empty)) return { value: null, unit, error: '' };
  const typed = raws.flatMap((r) => r.typed);
  const imperial = typed.some((w) => IMPERIAL.has(w));
  const metric = typed.find((w) => !IMPERIAL.has(w)) as Unit | undefined;
  if (imperial && metric) return { value: null, unit, error: 'Use feet and inches, or metric: not both.' };
  const shown: Unit = metric ?? (imperial ? 'ft' : unit);
  return { value: raws.reduce((t, r) => t + r.metres, 0), unit: shown, error: '' };
}

/** Read a typed length. A plain number is in ``unit`` (the field's). */
export function parseLength(text: string, unit: Unit): Parsed {
  return combine([parseRaw(text, unit)], unit);
}

/** What a length's boxes hold: ``text``, plus ``inches`` when it is in ft-in. */
export interface Parts {
  text: string;
  inches: string;
}

export const NO_PARTS: Parts = { text: '', inches: '' };

/** Read a length's boxes. In ft-in, a plain number is feet in the first box
 * and inches in the second; they add up (12.5 | 0 and 0 | 150 are 12' 6"). */
export function parseParts(parts: Parts, unit: Unit): Parsed {
  if (unit !== 'ft') return parseLength(parts.text, unit);
  // a plain number in either box is feet or inches, so it cannot mix with metric
  const raws = [parseRaw(parts.text, 'ft'), parseRaw(parts.inches, 'in')].map((r, k) =>
    r.plain ? { ...r, typed: [...r.typed, (k ? 'in' : 'ft') as Word] } : r,
  );
  return combine(raws, unit);
}

/** What a length's boxes show: feet and inches (to 1/16") split in two. */
export function fieldParts(metres: number | null, unit: Unit): Parts {
  if (metres == null) return NO_PARTS;
  if (unit !== 'ft') return { text: formatNumber(metres / METRES[unit], DIGITS[unit]), inches: '' };
  const n = Math.round(metres / METRES.ft * 192); // sixteenths of an inch
  const ft = Math.floor(n / 192);
  return { text: String(ft), inches: inchText(n - ft * 192) };
}

/** Sixteenths of an inch as inches: 6 1/2, 0, 1/4. */
function inchText(sixteenths: number): string {
  const inch = Math.floor(sixteenths / 16);
  let num = sixteenths - inch * 16;
  let den = 16;
  while (num && num % 2 === 0) {
    num /= 2;
    den /= 2;
  }
  if (!num) return String(inch);
  return inch ? `${inch} ${num}/${den}` : `${num}/${den}`;
}

// Decimals shown for each metric unit (0.1 mm).
const DIGITS: Record<Exclude<Unit, 'ft'>, number> = { m: 4, cm: 2, mm: 1 };

/** A length with its unit, for labels: 12' 6 1/2", 6 1/2", 3.25 m. */
export function formatLength(metres: number, unit: Unit): string {
  if (unit === 'ft') return feetInches(metres / METRES.ft);
  return `${formatNumber(metres / METRES[unit], DIGITS[unit])} ${unit}`;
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
