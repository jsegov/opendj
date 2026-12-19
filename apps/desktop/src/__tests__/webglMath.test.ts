import { describe, expect, it } from "vitest";
import { createEmptyDeckTelemetry, encodeOdjwFrame, parseOdjwFrame } from "../ipc/binary";
import {
  cueColorToHex,
  formatBytes,
  formatDurationMs,
  formatMusicalKey,
  formatPitchPercent,
  formatTimecodeMs,
  hexToCueColor,
} from "../utils/music";
import {
  computeTempoScale,
  computeVisibleColumns,
  computeZoomFactor,
  interpolateSamplePos,
  lowerBoundBeatIndex,
  msToColumn,
  packDetailTextureData,
  packOverviewTextureData,
  samplePosToColumn,
  waveformModeToShaderInt,
} from "../webgl/math";

describe("rekordbox waveform zoom, tempo scaling & playhead math", () => {
  it("implements exact 1.5^(1 - scaleIdx/1000) zoom curve", () => {
    expect(computeZoomFactor(1000)).toBeCloseTo(1.0, 10);
    expect(computeZoomFactor(0)).toBeCloseTo(1.5, 10);
    expect(computeZoomFactor(-1000)).toBeCloseTo(2.25, 10);
    expect(computeZoomFactor(2000)).toBeCloseTo(1 / 1.5, 10);
    expect(computeZoomFactor(3000)).toBeCloseTo(1 / 2.25, 10);
  });

  it("implements max(effectiveBpm / originalBpm, 0.1) tempo scaling", () => {
    expect(computeTempoScale(128, 128)).toBeCloseTo(1.0, 10);
    expect(computeTempoScale(140.8, 128)).toBeCloseTo(1.1, 10);
    expect(computeTempoScale(1, 200)).toBeCloseTo(0.1, 10);
    expect(computeTempoScale(0, 128)).toBe(1.0);
    expect(computeTempoScale(128, 0)).toBe(1.0);

    const colsDefault = computeVisibleColumns(1200, 1000, 128, 128);
    const colsZoomedIn = computeVisibleColumns(1200, 2000, 128, 128);
    const colsFaster = computeVisibleColumns(1200, 1000, 140.8, 128);
    expect(colsDefault).toBeCloseTo(1200, 6);
    expect(colsZoomedIn).toBeCloseTo(800, 6);
    expect(colsFaster).toBeCloseTo(1320, 6);
  });

  it("interpolates playhead smoothly with active loop wrapping and suspend clamp", () => {
    const deck = {
      ...createEmptyDeckTelemetry(),
      trackLoaded: true,
      playing: true,
      sampleRateHz: 44_100,
      durationFrames: 4_410_000,
      samplePos: 44_100,
      playbackRate: 1.0,
    };

    // 10 ms forward @ 44.1 kHz = +441 frames
    expect(interpolateSamplePos(deck, 1000, 1010)).toBeCloseTo(44_541, 4);

    // Paused holds exact samplePos
    expect(interpolateSamplePos({ ...deck, playing: false }, 1000, 1050)).toBe(44_100);

    // Suspend clamp at 80 ms (+3528 frames)
    expect(interpolateSamplePos(deck, 1000, 5000)).toBeCloseTo(44_100 + 0.08 * 44_100, 4);

    // Active loop wrap-around: loop 1000..2000 ms (44100..88200), playhead at 88000 + 20ms (882 frames) -> wraps past 44100
    const loopingDeck = {
      ...deck,
      samplePos: 88_000,
      loopActive: true,
      activeLoopInMs: 1000,
      activeLoopOutMs: 2000,
    };
    const wrapped = interpolateSamplePos(loopingDeck, 1000, 1020);
    expect(wrapped).toBeGreaterThanOrEqual(44_100);
    expect(wrapped).toBeLessThan(88_200);
    expect(wrapped).toBeCloseTo(44_100 + (88_000 + 882 - 88_200), 3);
  });

  it("packs PWV7/PWV5/PWV3 detail textures and PWV6/PWV4/PWAV overview textures cleanly", () => {
    const raw = encodeOdjwFrame({
      sampleRateHz: 44_100,
      durationMs: 10_000,
      pwv3: new Uint8Array([0x25, 0x4a]),
      pwv5: new Uint8Array([0x10, 0xf2, 0x20, 0x84]),
      pwv6: new Uint8Array([100, 60, 20, 90, 50, 15]),
      pwv7: new Uint8Array([120, 70, 30, 110, 65, 25]),
      pwv4: new Int8Array([115, -120, 90, 100, 60, 30]),
      pwav: new Uint8Array([0x55, 0x7f]),
    });
    const frame = parseOdjwFrame(raw);

    const tex3Band = packDetailTextureData(frame, "three_band");
    expect(tex3Band.modeInt).toBe(0);
    expect(tex3Band.channels).toBe(4);
    expect(tex3Band.totalCols).toBe(2);
    expect(Array.from(tex3Band.data.subarray(0, 8))).toEqual([120, 70, 30, 255, 110, 65, 25, 255]);

    const texRgb = packDetailTextureData(frame, "rgb");
    expect(texRgb.modeInt).toBe(1);
    expect(texRgb.channels).toBe(2);
    expect(Array.from(texRgb.data.subarray(0, 4))).toEqual([0x10, 0xf2, 0x20, 0x84]);

    const texBlue = packDetailTextureData(frame, "blue");
    expect(texBlue.modeInt).toBe(2);
    expect(texBlue.channels).toBe(1);
    expect(Array.from(texBlue.data.subarray(0, 2))).toEqual([0x25, 0x4a]);

    const ovRgb = packOverviewTextureData(frame, "rgb");
    expect(ovRgb.modeInt).toBe(1);
    expect(ovRgb.channels).toBe(4);
    // Peak = max(|115|, |-120|) = 120, G=100, B=60, A=30
    expect(Array.from(ovRgb.data.subarray(0, 4))).toEqual([120, 100, 60, 30]);

    const ovBlue = packOverviewTextureData(frame, "blue");
    expect(ovBlue.modeInt).toBe(2);
    expect(Array.from(ovBlue.data)).toEqual([0x55, 0x7f]);

    expect(waveformModeToShaderInt("three_band")).toBe(0);
    expect(waveformModeToShaderInt("rgb")).toBe(1);
    expect(waveformModeToShaderInt("blue")).toBe(2);
    expect(samplePosToColumn(44_100, 44_100, 150)).toBeCloseTo(150, 6);
    expect(msToColumn(1000, 500, 150)).toBeCloseTo(150.075, 6);

    const beats = [
      { beat_num: 1, bpm_x100: 12000, time_ms: 0, time_us: 0 },
      { beat_num: 2, bpm_x100: 12000, time_ms: 500, time_us: 0 },
      { beat_num: 3, bpm_x100: 12000, time_ms: 1000, time_us: 0 },
    ];
    expect(lowerBoundBeatIndex(beats, 500)).toBe(1);
    expect(lowerBoundBeatIndex(beats, 750)).toBe(2);
  });

  it("formats musical keys (Camelot/Classic/OpenKey), colors, and DJ units accurately", () => {
    expect(formatMusicalKey("8A", "Am", "camelot")).toBe("8A");
    expect(formatMusicalKey("8A", "Am", "classic")).toBe("Am");
    expect(formatMusicalKey("8A", "Am", "openkey")).toBe("1m");
    expect(formatMusicalKey("1A", "Abm", "openkey")).toBe("6m");

    expect(formatDurationMs(245_000)).toBe("4:05");
    expect(formatTimecodeMs(65_430)).toBe("01:05.43");
    expect(formatPitchPercent(1.0325)).toBe("+3.25%");
    expect(formatPitchPercent(0.95)).toBe("-5.00%");
    expect(formatBytes(1_572_864)).toBe("1.5 MB");

    const col = hexToCueColor("#ff8c00", 3);
    expect(col).toEqual({ color_id: 3, color_table_index: null, r: 255, g: 140, b: 0 });
    expect(cueColorToHex(col)).toBe("#ff8c00");
  });
});
