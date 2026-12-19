import type { BeatEntryDto } from "../bindings";
import type { DeckTelemetryFrame, ParsedWaveformFrame } from "../ipc/binary";
import type { WaveformMode } from "../utils/music";

/** Default visible columns at 1x zoom (`scaleIdx = 1000`) -> 8 seconds @ 150 fps. */
export const DEFAULT_BASE_VISIBLE_COLS = 1200;

/** Default horizontal playhead anchor in the scrolling waveform viewport (35% from left). */
export const DEFAULT_PLAYHEAD_X = 0.35;

/**
 * Exact rekordbox zoom curve: `1.5^(1 - scaleIdx / 1000)`.
 *
 * - `scaleIdx = 1000` -> `1.0` (baseline)
 * - higher `scaleIdx` -> zoomed IN (fewer columns visible)
 * - lower `scaleIdx` -> zoomed OUT (more columns visible)
 */
export function computeZoomFactor(scaleIdx: number): number {
  return 1.5 ** (1 - scaleIdx / 1000);
}

/**
 * Exact rekordbox tempo scaling factor: `max(effectiveBpm / originalBpm, 0.1)`.
 * Keeps stacked Deck A & Deck B beatgrids aligned visually when decks are pitched differently.
 */
export function computeTempoScale(effectiveBpm: number, originalBpm: number): number {
  if (
    !Number.isFinite(effectiveBpm) ||
    !Number.isFinite(originalBpm) ||
    effectiveBpm <= 0 ||
    originalBpm <= 0
  ) {
    return 1.0;
  }
  return Math.max(effectiveBpm / originalBpm, 0.1);
}

export function computeVisibleColumns(
  baseVisibleCols: number,
  scaleIdx: number,
  effectiveBpm: number,
  originalBpm: number,
): number {
  const cols =
    baseVisibleCols * computeZoomFactor(scaleIdx) * computeTempoScale(effectiveBpm, originalBpm);
  return Math.max(32, Math.min(24_000, cols));
}

/**
 * Smooth 120 fps playhead interpolation between incoming 152-byte binary telemetry packets
 * using the monotonic browser clock (`performance.now()`), respecting reverse playback and
 * active loop wrapping.
 */
export function interpolateSamplePos(
  deck: DeckTelemetryFrame,
  receivedAtMs: number,
  nowMs: number,
): number {
  if (!deck.trackLoaded || deck.sampleRateHz <= 0) {
    return 0;
  }
  if (!deck.playing) {
    return Math.max(0, Math.min(deck.durationFrames, deck.samplePos));
  }

  // Cap extrapolation window to 80 ms to prevent runaway visual drift if a tab suspends.
  const dtSec = Math.max(0, Math.min(0.08, (nowMs - receivedAtMs) / 1000));
  const direction = deck.reverse ? -1 : 1;
  let pos = deck.samplePos + dtSec * deck.sampleRateHz * deck.playbackRate * direction;

  if (
    deck.loopActive &&
    deck.activeLoopInMs !== null &&
    deck.activeLoopOutMs !== null &&
    deck.activeLoopOutMs > deck.activeLoopInMs
  ) {
    const inFrame = (deck.activeLoopInMs / 1000) * deck.sampleRateHz;
    const outFrame = (deck.activeLoopOutMs / 1000) * deck.sampleRateHz;
    const loopLen = outFrame - inFrame;
    if (loopLen > 1 && pos >= outFrame) {
      pos = inFrame + ((pos - outFrame) % loopLen);
    }
  }

  return Math.max(0, Math.min(deck.durationFrames, pos));
}

export function samplePosToColumn(
  samplePos: number,
  sampleRateHz: number,
  detailedFps: number,
): number {
  if (sampleRateHz <= 0 || detailedFps <= 0) {
    return 0;
  }
  return (samplePos / sampleRateHz) * detailedFps;
}

export function msToColumn(timeMs: number, timeUs: number, detailedFps: number): number {
  return ((timeMs + timeUs / 1000) / 1000) * detailedFps;
}

export function waveformModeToShaderInt(mode: WaveformMode): number {
  switch (mode) {
    case "three_band":
      return 0;
    case "rgb":
      return 1;
    case "blue":
      return 2;
  }
}

interface PackedIntegerTexture {
  readonly modeInt: number;
  readonly texWidth: number;
  readonly texHeight: number;
  readonly totalCols: number;
  readonly channels: 1 | 2 | 4;
  readonly data: Uint8Array;
}

/**
 * Packs a parsed `ODJW` detailed waveform stream into a row-major WebGL2 integer texture buffer
 * matching `waveform_detail.frag` (`RGBA8UI` for PWV7, `RG8UI` for PWV5, `R8UI` for PWV3).
 */
export function packDetailTextureData(
  frame: ParsedWaveformFrame,
  preferredMode: WaveformMode,
  maxTexWidth = 4096,
): PackedIntegerTexture {
  const safeMaxWidth = Math.max(64, Math.min(4096, maxTexWidth));

  let activeMode: WaveformMode = preferredMode;
  if (activeMode === "three_band" && frame.pwv7.byteLength === 0) {
    activeMode = frame.pwv5.byteLength > 0 ? "rgb" : "blue";
  } else if (activeMode === "rgb" && frame.pwv5.byteLength === 0) {
    activeMode = frame.pwv7.byteLength > 0 ? "three_band" : "blue";
  } else if (activeMode === "blue" && frame.pwv3.byteLength === 0) {
    activeMode = frame.pwv7.byteLength > 0 ? "three_band" : "rgb";
  }

  if (activeMode === "three_band") {
    const totalCols = Math.floor(frame.pwv7.byteLength / 3);
    const texWidth = Math.max(1, Math.min(safeMaxWidth, Math.max(totalCols, 1)));
    const texHeight = Math.max(1, Math.ceil(Math.max(totalCols, 1) / texWidth));
    const data = new Uint8Array(texWidth * texHeight * 4);
    for (let i = 0; i < totalCols; i += 1) {
      data[i * 4] = frame.pwv7[i * 3] ?? 0;
      data[i * 4 + 1] = frame.pwv7[i * 3 + 1] ?? 0;
      data[i * 4 + 2] = frame.pwv7[i * 3 + 2] ?? 0;
      data[i * 4 + 3] = 255;
    }
    return { modeInt: 0, texWidth, texHeight, totalCols, channels: 4, data };
  }

  if (activeMode === "rgb") {
    const totalCols = Math.floor(frame.pwv5.byteLength / 2);
    const texWidth = Math.max(1, Math.min(safeMaxWidth, Math.max(totalCols, 1)));
    const texHeight = Math.max(1, Math.ceil(Math.max(totalCols, 1) / texWidth));
    const data = new Uint8Array(texWidth * texHeight * 2);
    data.set(frame.pwv5.subarray(0, totalCols * 2), 0);
    return { modeInt: 1, texWidth, texHeight, totalCols, channels: 2, data };
  }

  const totalCols = frame.pwv3.byteLength;
  const texWidth = Math.max(1, Math.min(safeMaxWidth, Math.max(totalCols, 1)));
  const texHeight = Math.max(1, Math.ceil(Math.max(totalCols, 1) / texWidth));
  const data = new Uint8Array(texWidth * texHeight);
  data.set(frame.pwv3.subarray(0, totalCols), 0);
  return { modeInt: 2, texWidth, texHeight, totalCols, channels: 1, data };
}

/**
 * Packs a parsed `ODJW` preview stream (`PWV6` / `PWV4` / `PWAV`) into a 1-row WebGL2 integer
 * texture buffer matching `waveform_overview.frag`.
 */
export function packOverviewTextureData(
  frame: ParsedWaveformFrame,
  preferredMode: WaveformMode,
): PackedIntegerTexture {
  let activeMode: WaveformMode = preferredMode;
  if (activeMode === "three_band" && frame.pwv6.byteLength === 0) {
    activeMode = frame.pwv4.byteLength > 0 ? "rgb" : "blue";
  } else if (activeMode === "rgb" && frame.pwv4.byteLength === 0) {
    activeMode = frame.pwv6.byteLength > 0 ? "three_band" : "blue";
  } else if (activeMode === "blue" && frame.pwav.byteLength === 0) {
    activeMode = frame.pwv6.byteLength > 0 ? "three_band" : "rgb";
  }

  if (activeMode === "three_band") {
    const totalCols = Math.floor(frame.pwv6.byteLength / 3);
    const texWidth = Math.max(1, totalCols);
    const data = new Uint8Array(texWidth * 4);
    for (let i = 0; i < totalCols; i += 1) {
      data[i * 4] = frame.pwv6[i * 3] ?? 0;
      data[i * 4 + 1] = frame.pwv6[i * 3 + 1] ?? 0;
      data[i * 4 + 2] = frame.pwv6[i * 3 + 2] ?? 0;
      data[i * 4 + 3] = 255;
    }
    return { modeInt: 0, texWidth, texHeight: 1, totalCols, channels: 4, data };
  }

  if (activeMode === "rgb") {
    const totalCols = Math.floor(frame.pwv4.byteLength / 6);
    const texWidth = Math.max(1, totalCols);
    const data = new Uint8Array(texWidth * 4);
    for (let i = 0; i < totalCols; i += 1) {
      const posPeak = Math.abs(frame.pwv4[i * 6] ?? 0);
      const negTrough = Math.abs(frame.pwv4[i * 6 + 1] ?? 0);
      const low = Math.abs(frame.pwv4[i * 6 + 3] ?? 0);
      const mid = Math.abs(frame.pwv4[i * 6 + 4] ?? 0);
      const high = Math.abs(frame.pwv4[i * 6 + 5] ?? 0);
      data[i * 4] = Math.min(127, Math.max(posPeak, negTrough));
      data[i * 4 + 1] = Math.min(127, low);
      data[i * 4 + 2] = Math.min(127, mid);
      data[i * 4 + 3] = Math.min(127, high);
    }
    return { modeInt: 1, texWidth, texHeight: 1, totalCols, channels: 4, data };
  }

  const totalCols = frame.pwav.byteLength;
  const texWidth = Math.max(1, totalCols);
  const data = new Uint8Array(texWidth);
  data.set(frame.pwav.subarray(0, totalCols), 0);
  return { modeInt: 2, texWidth, texHeight: 1, totalCols, channels: 1, data };
}

/**
 * Binary search returning the index of the first `BeatEntryDto` whose timestamp is `>= targetMs`.
 */
export function lowerBoundBeatIndex(entries: readonly BeatEntryDto[], targetMs: number): number {
  let lo = 0;
  let hi = entries.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    const entry = entries[mid];
    if (entry !== undefined && entry.time_ms + entry.time_us / 1000 < targetMs) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}
