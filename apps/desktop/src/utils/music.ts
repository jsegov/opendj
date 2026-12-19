import type { CueColorDto, QuantizeResolutionDto } from "../bindings";

export type KeyNotationMode = "camelot" | "classic" | "openkey";

export type WaveformMode = "three_band" | "rgb" | "blue";

export type PitchRangePercent = 6 | 10 | 16 | 100;

interface KeyEntry {
  readonly camelot: string;
  readonly classic: string;
  readonly openKey: string;
  readonly hue: number;
}

/**
 * Exact 24-key lookup matching `opendj_core::MusicalKey` (`MusicKey::keyNameStr` indices 0..=23).
 */
const KEY_ENTRIES: readonly KeyEntry[] = [
  { camelot: "1A", classic: "Abm", openKey: "6m", hue: 195 },
  { camelot: "1B", classic: "B", openKey: "6d", hue: 195 },
  { camelot: "2A", classic: "Ebm", openKey: "7m", hue: 165 },
  { camelot: "2B", classic: "F#", openKey: "7d", hue: 165 },
  { camelot: "3A", classic: "Bbm", openKey: "8m", hue: 135 },
  { camelot: "3B", classic: "Db", openKey: "8d", hue: 135 },
  { camelot: "4A", classic: "Fm", openKey: "9m", hue: 105 },
  { camelot: "4B", classic: "Ab", openKey: "9d", hue: 105 },
  { camelot: "5A", classic: "Cm", openKey: "10m", hue: 75 },
  { camelot: "5B", classic: "Eb", openKey: "10d", hue: 75 },
  { camelot: "6A", classic: "Gm", openKey: "11m", hue: 45 },
  { camelot: "6B", classic: "Bb", openKey: "11d", hue: 45 },
  { camelot: "7A", classic: "Dm", openKey: "12m", hue: 20 },
  { camelot: "7B", classic: "F", openKey: "12d", hue: 20 },
  { camelot: "8A", classic: "Am", openKey: "1m", hue: 355 },
  { camelot: "8B", classic: "C", openKey: "1d", hue: 355 },
  { camelot: "9A", classic: "Em", openKey: "2m", hue: 325 },
  { camelot: "9B", classic: "G", openKey: "2d", hue: 325 },
  { camelot: "10A", classic: "Bm", openKey: "3m", hue: 295 },
  { camelot: "10B", classic: "D", openKey: "3d", hue: 295 },
  { camelot: "11A", classic: "F#m", openKey: "4m", hue: 260 },
  { camelot: "11B", classic: "A", openKey: "4d", hue: 260 },
  { camelot: "12A", classic: "Dbm", openKey: "5m", hue: 225 },
  { camelot: "12B", classic: "E", openKey: "5d", hue: 225 },
];

const KEY_BY_CAMELOT = new Map<string, KeyEntry>(
  KEY_ENTRIES.map((entry) => [entry.camelot.toUpperCase(), entry]),
);

const KEY_BY_CLASSIC = new Map<string, KeyEntry>(
  KEY_ENTRIES.map((entry) => [entry.classic.toUpperCase(), entry]),
);

export function formatMusicalKey(
  keyCamelot: string | null,
  keyClassic: string | null,
  notation: KeyNotationMode,
): string {
  const entry =
    (keyCamelot !== null ? KEY_BY_CAMELOT.get(keyCamelot.trim().toUpperCase()) : undefined) ??
    (keyClassic !== null ? KEY_BY_CLASSIC.get(keyClassic.trim().toUpperCase()) : undefined);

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
