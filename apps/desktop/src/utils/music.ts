import type {
  CueColorDto,
  HarmonicRelationDto,
  PhraseLabelDto,
  QuantizeResolutionDto,
  RampCurveDto,
} from "../bindings";

export type KeyNotationMode = "camelot" | "classic" | "openkey";

export type WaveformMode = "three_band" | "rgb" | "blue";

export type PitchRangePercent = 6 | 10 | 16 | 100;

/** Pioneer CDJ-3000 hardware Active Loop red (`Kind == 4`) vs standard Memory Loop orange. */
export const PIONEER_ACTIVE_LOOP_HEX = "#e62828";
export const MEMORY_LOOP_HEX = "#ff8c00";

interface KeyEntry {
  readonly camelot: string;
  readonly classic: string;
  readonly openKey: string;
  readonly hour: number;
  readonly ring: "A" | "B";
  readonly hue: number;
}

/**
 * Exact 24-key lookup matching `opendj_core::MusicalKey` (`MusicKey::keyNameStr` indices 0..=23).
 */
const KEY_ENTRIES: readonly KeyEntry[] = [
  { camelot: "1A", classic: "Abm", openKey: "6m", hour: 1, ring: "A", hue: 195 },
  { camelot: "1B", classic: "B", openKey: "6d", hour: 1, ring: "B", hue: 195 },
  { camelot: "2A", classic: "Ebm", openKey: "7m", hour: 2, ring: "A", hue: 165 },
  { camelot: "2B", classic: "F#", openKey: "7d", hour: 2, ring: "B", hue: 165 },
  { camelot: "3A", classic: "Bbm", openKey: "8m", hour: 3, ring: "A", hue: 135 },
  { camelot: "3B", classic: "Db", openKey: "8d", hour: 3, ring: "B", hue: 135 },
  { camelot: "4A", classic: "Fm", openKey: "9m", hour: 4, ring: "A", hue: 105 },
  { camelot: "4B", classic: "Ab", openKey: "9d", hour: 4, ring: "B", hue: 105 },
  { camelot: "5A", classic: "Cm", openKey: "10m", hour: 5, ring: "A", hue: 75 },
  { camelot: "5B", classic: "Eb", openKey: "10d", hour: 5, ring: "B", hue: 75 },
  { camelot: "6A", classic: "Gm", openKey: "11m", hour: 6, ring: "A", hue: 45 },
  { camelot: "6B", classic: "Bb", openKey: "11d", hour: 6, ring: "B", hue: 45 },
  { camelot: "7A", classic: "Dm", openKey: "12m", hour: 7, ring: "A", hue: 20 },
  { camelot: "7B", classic: "F", openKey: "12d", hour: 7, ring: "B", hue: 20 },
  { camelot: "8A", classic: "Am", openKey: "1m", hour: 8, ring: "A", hue: 355 },
  { camelot: "8B", classic: "C", openKey: "1d", hour: 8, ring: "B", hue: 355 },
  { camelot: "9A", classic: "Em", openKey: "2m", hour: 9, ring: "A", hue: 325 },
  { camelot: "9B", classic: "G", openKey: "2d", hour: 9, ring: "B", hue: 325 },
  { camelot: "10A", classic: "Bm", openKey: "3m", hour: 10, ring: "A", hue: 295 },
  { camelot: "10B", classic: "D", openKey: "3d", hour: 10, ring: "B", hue: 295 },
  { camelot: "11A", classic: "F#m", openKey: "4m", hour: 11, ring: "A", hue: 260 },
  { camelot: "11B", classic: "A", openKey: "4d", hour: 11, ring: "B", hue: 260 },
  { camelot: "12A", classic: "Dbm", openKey: "5m", hour: 12, ring: "A", hue: 225 },
  { camelot: "12B", classic: "E", openKey: "5d", hour: 12, ring: "B", hue: 225 },
];

const KEY_BY_CAMELOT = new Map<string, KeyEntry>(
  KEY_ENTRIES.map((entry) => [entry.camelot.toUpperCase(), entry]),
);

const KEY_BY_CLASSIC = new Map<string, KeyEntry>(
  KEY_ENTRIES.map((entry) => [entry.classic.toUpperCase(), entry]),
);

function lookupKeyEntry(
  keyCamelot: string | null,
  keyClassic: string | null,
): KeyEntry | undefined {
  return (
    (keyCamelot !== null ? KEY_BY_CAMELOT.get(keyCamelot.trim().toUpperCase()) : undefined) ??
    (keyClassic !== null ? KEY_BY_CLASSIC.get(keyClassic.trim().toUpperCase()) : undefined)
  );
}

export function formatMusicalKey(
  keyCamelot: string | null,
  keyClassic: string | null,
  notation: KeyNotationMode,
): string {
  const entry = lookupKeyEntry(keyCamelot, keyClassic);

  if (entry === undefined) {
    return keyCamelot ?? keyClassic ?? "--";
  }
  switch (notation) {
    case "camelot":
      return entry.camelot;
    case "classic":
      return entry.classic;
    case "openkey":
      return entry.openKey;
  }
}

export function getKeyAccentColor(keyCamelot: string | null): string {
  if (keyCamelot === null) {
    return "#64748b";
  }
  const entry = KEY_BY_CAMELOT.get(keyCamelot.trim().toUpperCase());
  if (entry === undefined) {
    return "#64748b";
  }
  return `hsl(${String(entry.hue)}, 78%, 62%)`;
}

interface EffectivePitchKey {
  readonly shifted: boolean;
  readonly semitoneShift: number;
  readonly detuneCents: number;
  readonly inDeadZone: boolean;
  readonly effectiveCamelot: string | null;
  readonly effectiveClassic: string | null;
}

/**
 * Physics-exact dual-mode Key Lock ON vs. OFF pitch-shift evaluation matching
 * `opendj-planner::compat` (`12 * log2(r)`, `+7k mod 12` Camelot rotation, `<= 25¢` clean snap).
 */
export function computeEffectivePitchKey(
  keyCamelot: string | null,
  keyClassic: string | null,
  playbackRate: number,
  keyLock: boolean,
  maxCleanCents = 25,
): EffectivePitchKey {
  const entry = lookupKeyEntry(keyCamelot, keyClassic);
  const safeRate = Number.isFinite(playbackRate) && playbackRate > 0 ? playbackRate : 1.0;

  if (keyLock || Math.abs(safeRate - 1.0) < 0.0005) {
    return {
      shifted: false,
      semitoneShift: 0,
      detuneCents: 0,
      inDeadZone: false,
      effectiveCamelot: entry?.camelot ?? keyCamelot,
      effectiveClassic: entry?.classic ?? keyClassic,
    };
  }

  const rawSemitones = 12 * Math.log2(safeRate);
  const semitoneShift = Math.round(rawSemitones);
  const detuneCents = (rawSemitones - semitoneShift) * 100;
  const inDeadZone = Math.abs(detuneCents) > maxCleanCents;

  if (entry === undefined) {
    return {
      shifted: semitoneShift !== 0 || Math.abs(detuneCents) >= 1,
      semitoneShift,
      detuneCents,
      inDeadZone,
      effectiveCamelot: keyCamelot,
      effectiveClassic: keyClassic,
    };
  }

  const rotatedHour = ((((entry.hour - 1 + 7 * semitoneShift) % 12) + 12) % 12) + 1;
  const shiftedEntry = KEY_BY_CAMELOT.get(`${String(rotatedHour)}${entry.ring}`);

  return {
    shifted: semitoneShift !== 0 || Math.abs(detuneCents) >= 1,
    semitoneShift,
    detuneCents,
    inDeadZone,
    effectiveCamelot: shiftedEntry?.camelot ?? entry.camelot,
    effectiveClassic: shiftedEntry?.classic ?? entry.classic,
  };
}

/**
 * Evaluates Camelot wheel harmonic relationship and compatibility score (`0..=100`) between two
 * effective keys.
 */
export function evaluateHarmonicRelation(
  keyACamelot: string | null,
  keyBCamelot: string | null,
): { readonly relation: HarmonicRelationDto; readonly score: number } {
  const a = lookupKeyEntry(keyACamelot, null);
  const b = lookupKeyEntry(keyBCamelot, null);
  if (a === undefined || b === undefined) {
    return { relation: "unknown", score: 65 };
  }

  const cwDist = (b.hour - a.hour + 12) % 12;
  const sameRing = a.ring === b.ring;

  if (cwDist === 0 && sameRing) {
    return { relation: "same_key", score: 100 };
  }
  if (cwDist === 0 && !sameRing) {
    return { relation: "relative", score: 94 };
  }
  if ((cwDist === 1 || cwDist === 11) && sameRing) {
    return { relation: "adjacent", score: 92 };
  }
  if (cwDist === 2 && sameRing) {
    return { relation: "energy_boost_plus2", score: 84 };
  }
  if (cwDist === 7 && sameRing) {
    return { relation: "semitone_lift_plus7", score: 82 };
  }
  if ((cwDist === 1 || cwDist === 11) && !sameRing) {
    return { relation: "diagonal_mood_shift", score: 78 };
  }
  if (cwDist === 10 && sameRing) {
    return { relation: "energy_drop_minus2", score: 74 };
  }
  if (
    (cwDist === 3 && a.ring === "A" && b.ring === "B") ||
    (cwDist === 9 && a.ring === "B" && b.ring === "A")
  ) {
    return { relation: "parallel_mode", score: 76 };
  }
  return { relation: "clash", score: 24 };
}

export function formatCents(cents: number): string {
  const rounded = Math.round(cents);
  return `${rounded >= 0 ? "+" : ""}${String(rounded)}¢`;
}

/**
 * Evaluates canonical `opendj-core::RampCurve` shapes in `[0, 1] -> [0, 1]`.
 */
export function evalRampCurve(curve: RampCurveDto, rawT: number): number {
  const t = Math.max(0, Math.min(1, rawT));
  switch (curve) {
    case "linear":
      return t;
    case "ease_in":
      return t * t;
    case "ease_out":
      return t * (2 - t);
    case "s_curve":
      return t * t * (3 - 2 * t);
    case "equal_power":
      return Math.sin(t * Math.PI * 0.5);
    case "exponential_db": {
      if (t <= 0) return 0;
      if (t >= 1) return 1;
      // Pedestal-corrected exponential perceptual curve matching opendj-core (-48 dB floor)
      const k = 5.52620422318571; // ln(251.18864) ~= 48 dB dynamic range
      return (Math.exp(k * t) - 1) / (Math.exp(k) - 1);
    }
    case "step_at_end":
      return t >= 1 ? 1 : 0;
  }
}

interface PhraseVisualMeta {
  readonly shortLabel: string;
  readonly hex: string;
  readonly rgb: readonly [number, number, number];
}

/**
 * Canonical 7-variant `PhraseLabelDto` colors & HUD badges (`#105` §2.3).
 */
export const PHRASE_VISUAL_META: Record<PhraseLabelDto, PhraseVisualMeta> = {
  intro: { shortLabel: "INTRO", hex: "#14b8a6", rgb: [0x14 / 255, 0xb8 / 255, 0xa6 / 255] },
  groove: { shortLabel: "GROOVE", hex: "#0ea5e9", rgb: [0x0e / 255, 0xa5 / 255, 0xe9 / 255] },
  verse: { shortLabel: "VERSE", hex: "#64748b", rgb: [0x64 / 255, 0x74 / 255, 0x8b / 255] },
  breakdown: { shortLabel: "BREAK", hex: "#6366f1", rgb: [0x63 / 255, 0x66 / 255, 0xf1 / 255] },
  buildup: { shortLabel: "BUILD", hex: "#f59e0b", rgb: [0xf5 / 255, 0x9e / 255, 0x0b / 255] },
  drop: { shortLabel: "DROP", hex: "#ec4899", rgb: [0xec / 255, 0x48 / 255, 0x99 / 255] },
  outro: { shortLabel: "OUTRO", hex: "#38bdf8", rgb: [0x38 / 255, 0xbd / 255, 0xf8 / 255] },
};

interface PaletteColor {
  readonly name: string;
  readonly colorId: number;
  readonly r: number;
  readonly g: number;
  readonly b: number;
  readonly hex: string;
}

/**
 * Exact 8-color rekordbox Memory Cue palette (`color_id` 1..=8) matching `opendj_core::MemoryCueColor`.
 */
export const REKORDBOX_MEMORY_PALETTE: readonly PaletteColor[] = [
  { name: "Pink", colorId: 1, r: 0xff, g: 0x12, b: 0x7b, hex: "#ff127b" },
  { name: "Red", colorId: 2, r: 0xe6, g: 0x28, b: 0x28, hex: "#e62828" },
  { name: "Orange", colorId: 3, r: 0xff, g: 0x8c, b: 0x00, hex: "#ff8c00" },
  { name: "Yellow", colorId: 4, r: 0xe6, g: 0xd2, b: 0x00, hex: "#e6d200" },
  { name: "Green", colorId: 5, r: 0x28, g: 0xe2, b: 0x14, hex: "#28e214" },
  { name: "Aqua", colorId: 6, r: 0x00, g: 0xd2, b: 0xe6, hex: "#00d2e6" },
  { name: "Blue", colorId: 7, r: 0x00, g: 0x5a, b: 0xff, hex: "#005aff" },
  { name: "Purple", colorId: 8, r: 0xaa, g: 0x28, b: 0xff, hex: "#aa28ff" },
];

export const DEFAULT_HOT_CUE_COLORS: readonly string[] = [
  "#28e214",
  "#e62828",
  "#ff8c00",
  "#e6d200",
  "#00d2e6",
  "#005aff",
  "#aa28ff",
  "#ff127b",
];

export function cueColorToCss(color: CueColorDto | null, fallbackIndex = 0): string {
  if (color === null) {
    return DEFAULT_HOT_CUE_COLORS[fallbackIndex % DEFAULT_HOT_CUE_COLORS.length] ?? "#28e214";
  }
  return `rgb(${String(color.r)}, ${String(color.g)}, ${String(color.b)})`;
}

export function cueColorToHex(color: CueColorDto | null): string {
  if (color === null) {
    return "#28e214";
  }
  const toHex = (value: number): string =>
    Math.max(0, Math.min(255, Math.round(value)))
      .toString(16)
      .padStart(2, "0");
  return `#${toHex(color.r)}${toHex(color.g)}${toHex(color.b)}`;
}

export function hexToCueColor(hex: string, colorId = 0): CueColorDto {
  const clean = hex.replace(/^#/, "");
  if (clean.length !== 6) {
    return { color_id: colorId, color_table_index: null, r: 40, g: 226, b: 20 };
  }
  const r = Number.parseInt(clean.slice(0, 2), 16);
  const g = Number.parseInt(clean.slice(2, 4), 16);
  const b = Number.parseInt(clean.slice(4, 6), 16);
  return {
    color_id: colorId,
    color_table_index: null,
    r: Number.isNaN(r) ? 40 : r,
    g: Number.isNaN(g) ? 226 : g,
    b: Number.isNaN(b) ? 20 : b,
  };
}

export function hotCueLetter(index: number): string {
  return String.fromCharCode(65 + Math.max(0, Math.min(15, index)));
}

export function formatDurationMs(ms: number): string {
  const safe = Math.max(0, Math.floor(ms));
  const totalSec = Math.floor(safe / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${String(mins)}:${String(secs).padStart(2, "0")}`;
}

export function formatTimecodeMs(ms: number): string {
  const safe = Math.max(0, ms);
  const totalSec = Math.floor(safe / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  const tenths = Math.floor((safe % 1000) / 10);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(tenths).padStart(2, "0")}`;
}

export function formatBpm(bpm: number | null): string {
  if (bpm === null || !Number.isFinite(bpm) || bpm <= 0) {
    return "---.--";
  }
  return bpm.toFixed(2);
}

export function formatPitchPercent(rate: number): string {
  const pct = (rate - 1) * 100;
  const sign = pct >= 0 ? "+" : "";
  return `${sign}${pct.toFixed(2)}%`;
}

export function formatLufs(lufs: number | null): string {
  if (lufs === null || !Number.isFinite(lufs)) {
    return "--";
  }
  return `${lufs.toFixed(1)} LUFS`;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return "0 B";
  }
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  const unit = units[idx] ?? "B";
  return idx === 0 ? `${String(Math.round(value))} ${unit}` : `${value.toFixed(1)} ${unit}`;
}

interface BeatLoopOption {
  readonly label: string;
  readonly numerator: number;
  readonly denominator: number;
}

export const BEAT_LOOP_OPTIONS: readonly BeatLoopOption[] = [
  { label: "1/16", numerator: 1, denominator: 16 },
  { label: "1/8", numerator: 1, denominator: 8 },
  { label: "1/4", numerator: 1, denominator: 4 },
  { label: "1/2", numerator: 1, denominator: 2 },
  { label: "1", numerator: 1, denominator: 1 },
  { label: "2", numerator: 2, denominator: 1 },
  { label: "4", numerator: 4, denominator: 1 },
  { label: "8", numerator: 8, denominator: 1 },
  { label: "16", numerator: 16, denominator: 1 },
  { label: "32", numerator: 32, denominator: 1 },
];

export const QUANTIZE_OPTIONS: readonly {
  readonly value: QuantizeResolutionDto;
  readonly label: string;
}[] = [
  { value: "eighth", label: "1/8" },
  { value: "quarter", label: "1/4" },
  { value: "half", label: "1/2" },
  { value: "one_beat", label: "1" },
];
