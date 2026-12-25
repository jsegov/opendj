import { describe, expect, it } from "vitest";
import {
  ODJT_VERSION,
  ODJW_FLAG_PWAV,
  ODJW_FLAG_PWV3,
  ODJW_FLAG_PWV4,
  ODJW_FLAG_PWV5,
  ODJW_FLAG_PWV6,
  ODJW_FLAG_PWV7,
  ODJW_HEADER_BYTES,
  TELEMETRY_FRAME_BYTES,
  TELEMETRY_V1_FRAME_BYTES,
} from "../bindings";
import {
  AUTOMATED_PARAM_EQ_LOW,
  AUTOMATED_PARAM_FADER,
  AUTOMATED_PARAM_FILTER,
  AUTOMATED_PARAM_PITCH_RATIO,
  createEmptyDeckTelemetry,
  encodeOdjwFrame,
  encodeTelemetryFrame,
  encodeTelemetryFrameV2,
  parseOdjwFrame,
  parseTelemetryFrame,
  telemetryDtoToFrame,
} from "../ipc/binary";

describe("ODJW 48-byte binary waveform codec", () => {
  it("encodes and zero-copy decodes all 6 waveform streams bit-for-bit", () => {
    const pwv3 = new Uint8Array([0xe0 | 15, 0x40 | 31, 0x20 | 5, 0x00 | 1]);
    const pwv5 = new Uint8Array([0x04, 0xe8, 0x7c, 0x1f, 0x00, 0x80, 0xfc, 0xff]);
    const pwv6 = new Uint8Array([10, 20, 30, 40, 50, 60]);
    const pwv7 = new Uint8Array([120, 80, 40, 100, 60, 20, 90, 50, 10, 80, 40, 5]);
    const pwv4 = new Int8Array([120, -110, 80, 100, 70, 40, 60, -55, 30, 50, 35, 20]);
    const pwav = new Uint8Array([0x21, 0x62, 0xa3]);

    const raw = encodeOdjwFrame({
      sampleRateHz: 44_100,
      durationMs: 245_120,
      pwvc: [112, 98, 105],
      detailedFps: 150,
      pwv3,
      pwv5,
      pwv6,
      pwv7,
      pwv4,
      pwav,
    });

    expect(raw.byteLength).toBe(
      ODJW_HEADER_BYTES +
        pwv3.byteLength +
        pwv5.byteLength +
        pwv6.byteLength +
        pwv7.byteLength +
        pwv4.byteLength +
        pwav.byteLength,
    );

    const parsed = parseOdjwFrame(raw);
    expect(parsed.version).toBe(1);
    expect(parsed.flags).toBe(
      ODJW_FLAG_PWV3 |
        ODJW_FLAG_PWV5 |
        ODJW_FLAG_PWV6 |
        ODJW_FLAG_PWV7 |
        ODJW_FLAG_PWV4 |
        ODJW_FLAG_PWAV,
    );
    expect(parsed.sampleRateHz).toBe(44_100);
    expect(parsed.durationMs).toBe(245_120);
    expect(parsed.pwvc).toEqual([112, 98, 105]);
    expect(parsed.detailedFps).toBe(150);

    // Zero-copy guarantee: every typed array view points directly into the same ArrayBuffer.
    expect(parsed.pwv3.buffer).toBe(raw);
    expect(parsed.pwv5.buffer).toBe(raw);
    expect(parsed.pwv6.buffer).toBe(raw);
    expect(parsed.pwv7.buffer).toBe(raw);
    expect(parsed.pwv4.buffer).toBe(raw);
    expect(parsed.pwav.buffer).toBe(raw);

    expect(Array.from(parsed.pwv3)).toEqual(Array.from(pwv3));
    expect(Array.from(parsed.pwv5)).toEqual(Array.from(pwv5));
    expect(Array.from(parsed.pwv6)).toEqual(Array.from(pwv6));
    expect(Array.from(parsed.pwv7)).toEqual(Array.from(pwv7));
    expect(Array.from(parsed.pwv4)).toEqual(Array.from(pwv4));
    expect(Array.from(parsed.pwav)).toEqual(Array.from(pwav));
    expect(parsed.detailedColumns).toBe(4);
    expect(parsed.overview3BandColumns).toBe(2);
    expect(parsed.overviewRgbColumns).toBe(2);
    expect(parsed.overviewBlueColumns).toBe(3);
  });

  it("parses a frame sliced at a non-zero byteOffset inside a larger buffer", () => {
    const frame = encodeOdjwFrame({
      sampleRateHz: 48_000,
      durationMs: 120_000,
      pwv7: new Uint8Array([11, 22, 33, 44, 55, 66]),
    });
    const wrapper = new Uint8Array(frame.byteLength + 13);
    wrapper.set(new Uint8Array(frame), 7);
    const slice = wrapper.subarray(7, 7 + frame.byteLength);

    const parsed = parseOdjwFrame(slice);
    expect(parsed.sampleRateHz).toBe(48_000);
    expect(Array.from(parsed.pwv7)).toEqual([11, 22, 33, 44, 55, 66]);
  });

  it("rejects truncated, invalid magic, wrong version, and corrupt payload lengths", () => {
    expect(() => parseOdjwFrame(new ArrayBuffer(12))).toThrow(/truncated/i);

    const badMagic = new Uint8Array(ODJW_HEADER_BYTES);
    badMagic.set([0x41, 0x42, 0x43, 0x44], 0);
    expect(() => parseOdjwFrame(badMagic)).toThrow(/magic/i);

    const badVersion = encodeOdjwFrame({ sampleRateHz: 44_100, durationMs: 1000 });
    new DataView(badVersion).setUint16(4, 99, true);
    expect(() => parseOdjwFrame(badVersion)).toThrow(/version/i);

    const badLength = encodeOdjwFrame({ sampleRateHz: 44_100, durationMs: 1000 });
    new DataView(badLength).setUint32(36, 9, true);
    expect(() => parseOdjwFrame(badLength)).toThrow(/length mismatch/i);

    const badStride = encodeOdjwFrame({ sampleRateHz: 44_100, durationMs: 1000 });
    new DataView(badStride).setUint32(36, 5, true);
    expect(() => parseOdjwFrame(badStride)).toThrow(/multiple of 3/i);
  });
});

describe("280-byte ODJT V2 & 152-byte V1 binary telemetry frame codecs", () => {
  it("matches Rust canonical 280-byte ODJT V2 wire layout bit-for-bit", () => {
    const raw = encodeTelemetryFrameV2({
      hostTimestampNs: 987_654_321_012n,
      outputSampleRateHz: 48_000,
      crossfader: -0.25,
      masterVuLeft: 0.75,
      masterVuRight: 0.625,
      masterGainDb: -1.5,
      masterMonitorDuckDb: -15.0,
      activeAutomationGroup: 7,
      activeRampCount: 3,
      pendingActionCount: 2,
      crossfaderAutomated: true,
      masterGainAutomated: false,
      monitorDuckActive: true,
      undoAvailable: true,
      automationSequence: 19,
      deckA: {
        ...createEmptyDeckTelemetry(),
        samplePos: 123_456,
        durationFrames: 1_000_000,
        playbackRate: 1.05,
        cuePointFrame: 44_100,
        sampleRateHz: 44_100,
        effectiveBpmX100: 13_440,
        originalBpmX100: 12_800,
        activeLoopInMs: 10_000,
        activeLoopOutMs: 12_000,
        vuLeft: 0.5,
        vuRight: 0.6,
        playing: true,
        loopActive: true,
        trackLoaded: true,
        keyLock: true,
        reverse: false,
        quantizeEnabled: true,
        eqLowKill: true,
        eqMidKill: false,
        eqHighKill: false,
        syncLocked: true,
        syncAlignDownbeat: true,
        autoGainEnabled: true,
        automatedParamMask:
          AUTOMATED_PARAM_EQ_LOW | AUTOMATED_PARAM_FILTER | AUTOMATED_PARAM_PITCH_RATIO,
        eqLowDb: -24.0,
        eqMidDb: -1.5,
        eqHighDb: 2.0,
        filterPosition: -0.35,
        filterQX100: 141,
        fader: 0.85,
        trimDb: 1.25,
        beatPhase: 0.375,
        beatIndex: 64,
        beatInBar: 2,
        barBeats: 4,
        pendingActionCount: 5,
        activeAutomationGroup: 7,
        nextScheduledFrame: 264_600,
      },
      deckB: {
        ...createEmptyDeckTelemetry(),
        samplePos: 88_200,
        durationFrames: 8_820_000,
        playbackRate: 0.98,
        cuePointFrame: 22_050,
        sampleRateHz: 44_100,
        effectiveBpmX100: 12_348,
        originalBpmX100: 12_600,
        activeLoopInMs: null,
        activeLoopOutMs: null,
        vuLeft: 0.25,
        vuRight: 0.3,
        playing: false,
        loopActive: false,
        trackLoaded: true,
        keyLock: false,
        reverse: true,
        quantizeEnabled: false,
        automatedParamMask: AUTOMATED_PARAM_FADER,
        fader: 0.4,
        beatIndex: null,
        nextScheduledFrame: null,
      },
    });

    expect(raw.byteLength).toBe(TELEMETRY_FRAME_BYTES);
    const view = new DataView(raw);

    // Verify exact #105 §1 / crates/opendj-audio/src/telemetry.rs header offsets
    expect(
      String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3)),
    ).toBe("ODJT");
    expect(view.getUint16(4, true)).toBe(ODJT_VERSION);
    expect(view.getUint16(6, true)).toBe(280);
    expect(view.getBigUint64(8, true)).toBe(987_654_321_012n);
    expect(view.getUint32(16, true)).toBe(48_000);
    expect(view.getFloat32(20, true)).toBeCloseTo(-0.25, 6);
    expect(view.getFloat32(32, true)).toBeCloseTo(-1.5, 6);
    expect(view.getFloat32(36, true)).toBeCloseTo(-15.0, 6);
    expect(view.getUint32(40, true)).toBe(7);
    expect(view.getUint32(44, true)).toBe(3 | (2 << 8) | (1 << 16) | (1 << 18) | (1 << 19));
    expect(view.getUint32(48, true)).toBe(19);
    expect(view.getUint32(52, true)).toBe(56 | (112 << 16));

    // Verify Deck A block offsets (base 56, 112 bytes)
    expect(view.getBigUint64(56, true)).toBe(123_456n);
    expect(view.getUint32(56 + 56, true)).toBe(
      0x01 | 0x02 | 0x04 | 0x08 | 0x20 | (1 << 6) | (1 << 9) | (1 << 10) | (1 << 11),
    );
    expect(view.getUint32(56 + 60, true)).toBe((1 << 0) | (1 << 3) | (1 << 6));
    expect(view.getFloat32(56 + 64, true)).toBeCloseTo(-24.0, 5);
    expect(view.getFloat32(56 + 76, true)).toBeCloseTo(-0.35, 5);
    expect(view.getFloat32(56 + 80, true)).toBeCloseTo(0.85, 5);
    expect(view.getFloat32(56 + 84, true)).toBeCloseTo(1.25, 5);
    expect(view.getFloat32(56 + 88, true)).toBeCloseTo(0.375, 5);
    expect(view.getUint32(56 + 92, true)).toBe(64);
    expect(view.getUint32(56 + 96, true)).toBe((4 << 4) | 2 | (5 << 8) | (141 << 16));
    expect(view.getUint32(56 + 100, true)).toBe(7);
    expect(view.getBigUint64(56 + 104, true)).toBe(264_600n);

    // Verify Deck B null sentinels (base 168)
    expect(view.getUint32(168 + 92, true)).toBe(0xffffffff);
    expect(view.getBigUint64(168 + 104, true)).toBe(0xffffffffffffffffn);

    const parsed = parseTelemetryFrame(raw, 777.25);
    expect(parsed.receivedAtMs).toBe(777.25);
    expect(parsed.masterGainDb).toBeCloseTo(-1.5, 5);
    expect(parsed.masterMonitorDuckDb).toBeCloseTo(-15.0, 5);
    expect(parsed.activeAutomationGroup).toBe(7);
    expect(parsed.activeRampCount).toBe(3);
    expect(parsed.pendingActionCount).toBe(2);
    expect(parsed.crossfaderAutomated).toBe(true);
    expect(parsed.masterGainAutomated).toBe(false);
    expect(parsed.monitorDuckActive).toBe(true);
    expect(parsed.undoAvailable).toBe(true);
    expect(parsed.automationSequence).toBe(19);

    expect(parsed.deckA.eqLowKill).toBe(true);
    expect(parsed.deckA.syncLocked).toBe(true);
    expect(parsed.deckA.syncAlignDownbeat).toBe(true);
    expect(parsed.deckA.autoGainEnabled).toBe(true);
    expect(parsed.deckA.eqLowDb).toBeCloseTo(-24.0, 5);
    expect(parsed.deckA.eqMidDb).toBeCloseTo(-1.5, 5);
    expect(parsed.deckA.eqHighDb).toBeCloseTo(2.0, 5);
    expect(parsed.deckA.filterPosition).toBeCloseTo(-0.35, 5);
    expect(parsed.deckA.filterQX100).toBe(141);
    expect(parsed.deckA.fader).toBeCloseTo(0.85, 5);
    expect(parsed.deckA.trimDb).toBeCloseTo(1.25, 5);
    expect(parsed.deckA.beatPhase).toBeCloseTo(0.375, 5);
    expect(parsed.deckA.beatIndex).toBe(64);
    expect(parsed.deckA.beatInBar).toBe(2);
    expect(parsed.deckA.barBeats).toBe(4);
    expect(parsed.deckA.pendingActionCount).toBe(5);
    expect(parsed.deckA.activeAutomationGroup).toBe(7);
    expect(parsed.deckA.nextScheduledFrame).toBe(264_600);

    expect(parsed.deckB.beatIndex).toBeNull();
    expect(parsed.deckB.nextScheduledFrame).toBeNull();
    expect(parsed.deckB.automatedParamMask).toBe(AUTOMATED_PARAM_FADER);
    expect(parsed.deckB.fader).toBeCloseTo(0.4, 5);
  });

  it("retains 152-byte V1 fallback compatibility bit-for-bit", () => {
    const raw = encodeTelemetryFrame({
      hostTimestampNs: 987_654_321_012n,
      outputSampleRateHz: 48_000,
      crossfader: -0.25,
      masterVuLeft: 0.75,
      masterVuRight: 0.625,
      masterGainDb: 0,
      masterMonitorDuckDb: 0,
      activeAutomationGroup: 0,
      activeRampCount: 0,
      pendingActionCount: 0,
      crossfaderAutomated: false,
      masterGainAutomated: false,
      monitorDuckActive: false,
      undoAvailable: false,
      automationSequence: 0,
      deckA: {
        ...createEmptyDeckTelemetry(),
        samplePos: 123_456,
        durationFrames: 1_000_000,
        playbackRate: 1.05,
        cuePointFrame: 44_100,
        sampleRateHz: 44_100,
        effectiveBpmX100: 13_440,
        originalBpmX100: 12_800,
        activeLoopInMs: 10_000,
        activeLoopOutMs: 12_000,
        vuLeft: 0.5,
        vuRight: 0.6,
        playing: true,
        loopActive: true,
        trackLoaded: true,
        keyLock: true,
        reverse: false,
        quantizeEnabled: true,
      },
      deckB: {
        ...createEmptyDeckTelemetry(),
        samplePos: 88_200,
        durationFrames: 8_820_000,
        playbackRate: 0.98,
        cuePointFrame: 22_050,
        sampleRateHz: 44_100,
        effectiveBpmX100: 12_348,
        originalBpmX100: 12_600,
        activeLoopInMs: null,
        activeLoopOutMs: null,
        vuLeft: 0.25,
        vuRight: 0.3,
        playing: false,
        loopActive: false,
        trackLoaded: true,
        keyLock: false,
        reverse: true,
        quantizeEnabled: false,
      },
    });

    expect(raw.byteLength).toBe(TELEMETRY_V1_FRAME_BYTES);
    const parsed = parseTelemetryFrame(raw, 555.5);
    expect(parsed.receivedAtMs).toBe(555.5);
    expect(parsed.hostTimestampNs).toBe(987_654_321_012n);
    expect(parsed.deckA.samplePos).toBe(123_456);
    expect(parsed.deckA.fader).toBe(1.0);
    expect(parsed.deckA.filterQX100).toBe(141);
    expect(parsed.deckB.reverse).toBe(true);
    expect(parsed.deckB.activeLoopInMs).toBeNull();
  });

  it("rejects malformed lengths and invalid ODJT V2 headers", () => {
    expect(() => parseTelemetryFrame(new ArrayBuffer(151))).toThrow(/152/);
    expect(() => parseTelemetryFrame(new ArrayBuffer(160))).toThrow(/280/);

    const badMagic = new ArrayBuffer(TELEMETRY_FRAME_BYTES);
    expect(() => parseTelemetryFrame(badMagic)).toThrow(/magic/i);

    const badVer = encodeTelemetryFrameV2({
      hostTimestampNs: 1n,
      outputSampleRateHz: 48_000,
      crossfader: 0,
      masterVuLeft: 0,
      masterVuRight: 0,
      masterGainDb: 0,
      masterMonitorDuckDb: 0,
      activeAutomationGroup: 0,
      activeRampCount: 0,
      pendingActionCount: 0,
      crossfaderAutomated: false,
      masterGainAutomated: false,
      monitorDuckActive: false,
      undoAvailable: false,
      automationSequence: 0,
      deckA: createEmptyDeckTelemetry(),
      deckB: createEmptyDeckTelemetry(),
    });
    new DataView(badVer).setUint16(4, 9, true);
    expect(() => parseTelemetryFrame(badVer)).toThrow(/version/i);
  });

  it("converts JSON TelemetrySnapshotDto cleanly including all V2 fields", () => {
    const frame = telemetryDtoToFrame(
      {
        host_timestamp_ns: 42_000,
        output_sample_rate_hz: 48_000,
        crossfader: 0.5,
        master_vu_left: 0.4,
        master_vu_right: 0.45,
        sequence: 9,
        master_gain_db: -2.0,
        master_monitor_duck_db: -15.0,
        active_automation_group: 4,
        active_ramp_count: 2,
        pending_action_count: 1,
        crossfader_automated: false,
        master_gain_automated: false,
        monitor_duck_active: true,
        undo_available: true,
        automation_sequence: 12,
        deck_a: {
          sample_pos: 1000,
          duration_frames: 500_000,
          sample_rate_hz: 44_100,
          effective_bpm_x100: 12_800,
          original_bpm_x100: 12_800,
          playback_rate: 1.0,
          playing: true,
          active_loop_in_ms: null,
          active_loop_out_ms: null,
          loop_active: false,
          cue_point_frame: 0,
          vu_left: 0.3,
          vu_right: 0.3,
          track_loaded: true,
          flags: { key_lock: true, reverse: false, quantize_enabled: true },
          host_timestamp_ns: 42_000,
          eq_low_kill: true,
          eq_mid_kill: false,
          eq_high_kill: false,
          sync_locked: true,
          sync_align_downbeat: true,
          auto_gain_enabled: true,
          automated_param_mask: AUTOMATED_PARAM_EQ_LOW,
          eq_low_db: -60,
          eq_mid_db: -4,
          eq_high_db: 0,
          filter_position: 0.35,
          filter_q_x100: 141,
          fader: 0.75,
          trim_db: 0.5,
          beat_phase: 0.25,
          beat_index: 12,
          beat_in_bar: 1,
          bar_beats: 4,
          pending_action_count: 2,
          active_automation_group: 4,
          next_scheduled_frame: 88_200,
        },
        deck_b: {
          sample_pos: 0,
          duration_frames: 0,
          sample_rate_hz: 44_100,
          effective_bpm_x100: 0,
          original_bpm_x100: 0,
          playback_rate: 1.0,
          playing: false,
          active_loop_in_ms: null,
          active_loop_out_ms: null,
          loop_active: false,
          cue_point_frame: 0,
          vu_left: 0,
          vu_right: 0,
          track_loaded: false,
          flags: { key_lock: false, reverse: false, quantize_enabled: false },
          host_timestamp_ns: 42_000,
          eq_low_kill: false,
          eq_mid_kill: false,
          eq_high_kill: false,
          sync_locked: false,
          sync_align_downbeat: false,
          auto_gain_enabled: true,
          automated_param_mask: 0,
          eq_low_db: 0,
          eq_mid_db: 0,
          eq_high_db: 0,
          filter_position: 0,
          filter_q_x100: 141,
          fader: 1,
          trim_db: 0,
          beat_phase: 0,
          beat_index: null,
          beat_in_bar: 0,
          bar_beats: 0,
          pending_action_count: 0,
          active_automation_group: 0,
          next_scheduled_frame: null,
        },
      },
      123.0,
    );

    expect(frame.hostTimestampNs).toBe(42_000n);
    expect(frame.masterGainDb).toBe(-2.0);
    expect(frame.masterMonitorDuckDb).toBe(-15.0);
    expect(frame.monitorDuckActive).toBe(true);
    expect(frame.undoAvailable).toBe(true);
    expect(frame.automationSequence).toBe(12);
    expect(frame.deckA.eqLowKill).toBe(true);
    expect(frame.deckA.filterPosition).toBe(0.35);
    expect(frame.deckA.beatInBar).toBe(1);
    expect(frame.deckA.nextScheduledFrame).toBe(88_200);
    expect(frame.deckB.trackLoaded).toBe(false);
    expect(frame.receivedAtMs).toBe(123.0);
  });

  it("parses ODJW frames delivered as plain number[] arrays (postMessage fallback)", () => {
    const encoded = encodeOdjwFrame({
      sampleRateHz: 44_100,
      durationMs: 180_000,
      pwvc: [95, 110, 130],
      pwv7: new Uint8Array([10, 20, 30, 40, 50, 60]),
      pwv6: new Uint8Array([11, 22, 33]),
    });
    const asNumberArray = Array.from(new Uint8Array(encoded));
    const parsed = parseOdjwFrame(asNumberArray);
    expect(parsed.sampleRateHz).toBe(44_100);
    expect(parsed.durationMs).toBe(180_000);
    expect(parsed.pwvc).toEqual([95, 110, 130]);
    expect(parsed.detailedColumns).toBe(2);
    expect(Array.from(parsed.pwv7)).toEqual([10, 20, 30, 40, 50, 60]);
  });
});
