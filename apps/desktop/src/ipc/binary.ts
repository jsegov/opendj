import {
  ODJT_VERSION,
  ODJW_FLAG_PWAV,
  ODJW_FLAG_PWV3,
  ODJW_FLAG_PWV4,
  ODJW_FLAG_PWV5,
  ODJW_FLAG_PWV6,
  ODJW_FLAG_PWV7,
  ODJW_HEADER_BYTES,
  ODJW_VERSION,
  TELEMETRY_FRAME_BYTES,
  TELEMETRY_V1_FRAME_BYTES,
  type TelemetrySnapshotDto,
} from "../bindings";

const ODJW_MAGIC_0 = 0x4f; // 'O'
const ODJW_MAGIC_1 = 0x44; // 'D'
const ODJW_MAGIC_2 = 0x4a; // 'J'
const ODJW_MAGIC_3 = 0x57; // 'W'
const ODJT_MAGIC_3 = 0x54; // 'T'

const LOOP_MS_NONE = 0xffffffff;

const TELEMETRY_HEADER_BYTES = 24;
const TELEMETRY_DECK_BYTES = 64;
const TELEMETRY_V2_HEADER_BYTES = 56;
const TELEMETRY_V2_DECK_BYTES = 112;

const FLAG_PLAYING = 1 << 0;
const FLAG_LOOP_ACTIVE = 1 << 1;
const FLAG_TRACK_LOADED = 1 << 2;
const FLAG_KEY_LOCK = 1 << 3;
const FLAG_REVERSE = 1 << 4;
const FLAG_QUANTIZE_ENABLED = 1 << 5;

export interface ParsedWaveformFrame {
  readonly version: number;
  readonly flags: number;
  readonly sampleRateHz: number;
  readonly durationMs: number;
  readonly pwvc: readonly [number, number, number];
  readonly detailedFps: number;
  /** 1 byte/col detailed monochrome/blue waveform (`bits 7..5` whiteness, `bits 4..0` height). */
  readonly pwv3: Uint8Array;
  /** 2 bytes/col detailed RGB waveform (`u16 LE`: `RRRGGGBBBHHHHH00`). */
  readonly pwv5: Uint8Array;
  /** 3 bytes/col × 1200 preview 3-band `[Low, Mid, High]`. */
  readonly pwv6: Uint8Array;
  /** 3 bytes/col × N detailed 3-band `[Low, Mid, High]`. */
  readonly pwv7: Uint8Array;
  /** 6 bytes/col × 1200 signed `i8` RGB preview `[+peak, -trough, LPF_400Hz_env, Low, Mid, High]`. */
  readonly pwv4: Int8Array;
  /** 1 byte/col × 400 mono preview waveform. */
  readonly pwav: Uint8Array;
  /** Derived column counts for convenience. */
  readonly detailedColumns: number;
  readonly overview3BandColumns: number;
  readonly overviewRgbColumns: number;
  readonly overviewBlueColumns: number;
}

interface EncodeWaveformFrameInput {
  readonly sampleRateHz: number;
  readonly durationMs: number;
  readonly pwvc?: readonly [number, number, number];
  readonly detailedFps?: number;
  readonly pwv3?: Uint8Array;
  readonly pwv5?: Uint8Array;
  readonly pwv6?: Uint8Array;
  readonly pwv7?: Uint8Array;
  readonly pwv4?: Int8Array;
  readonly pwav?: Uint8Array;
}

export interface DeckTelemetryFrame {
  readonly samplePos: number;
  readonly durationFrames: number;
  readonly playbackRate: number;
  readonly cuePointFrame: number;
  readonly sampleRateHz: number;
  readonly effectiveBpmX100: number;
  readonly originalBpmX100: number;
  readonly activeLoopInMs: number | null;
  readonly activeLoopOutMs: number | null;
  readonly vuLeft: number;
  readonly vuRight: number;
  readonly playing: boolean;
  readonly loopActive: boolean;
  readonly trackLoaded: boolean;
  readonly keyLock: boolean;
  readonly reverse: boolean;
  readonly quantizeEnabled: boolean;
}

export interface TelemetryFrame {
  readonly hostTimestampNs: bigint;
  readonly outputSampleRateHz: number;
  readonly crossfader: number;
  readonly masterVuLeft: number;
  readonly masterVuRight: number;
  readonly deckA: DeckTelemetryFrame;
  readonly deckB: DeckTelemetryFrame;
  /** Monotonic browser arrival timestamp (`performance.now()`) for rAF playhead interpolation. */
  readonly receivedAtMs: number;
}

function toView(input: ArrayBuffer | ArrayBufferView | readonly number[]): {
  buffer: ArrayBufferLike;
  byteOffset: number;
  byteLength: number;
  view: DataView;
} {
  if (input instanceof ArrayBuffer) {
    return {
      buffer: input,
      byteOffset: 0,
      byteLength: input.byteLength,
      view: new DataView(input, 0, input.byteLength),
    };
  }
  if (Array.isArray(input)) {
    const bytes = new Uint8Array(input);
    return {
      buffer: bytes.buffer,
      byteOffset: bytes.byteOffset,
      byteLength: bytes.byteLength,
      view: new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength),
    };
  }
  const viewInput = input as ArrayBufferView;
  return {
    buffer: viewInput.buffer,
    byteOffset: viewInput.byteOffset,
    byteLength: viewInput.byteLength,
    view: new DataView(viewInput.buffer, viewInput.byteOffset, viewInput.byteLength),
  };
}

/**
 * Zero-copy `DataView` parser for the 48-byte-header `ODJW` binary waveform frame emitted by
 * `get_track_waveforms`. Returned typed arrays are direct views into the supplied `ArrayBuffer`.
 * Also accepts `number[]` defensively in case a webview falls back to JSON `postMessage` IPC.
 */
export function parseOdjwFrame(
  input: ArrayBuffer | ArrayBufferView | readonly number[],
): ParsedWaveformFrame {
  const { buffer, byteOffset, byteLength, view } = toView(input);

  if (byteLength < ODJW_HEADER_BYTES) {
    throw new Error(
      `ODJW frame truncated: expected at least ${String(ODJW_HEADER_BYTES)} bytes, got ${String(byteLength)}`,
    );
  }

  if (
    view.getUint8(0) !== ODJW_MAGIC_0 ||
    view.getUint8(1) !== ODJW_MAGIC_1 ||
    view.getUint8(2) !== ODJW_MAGIC_2 ||
    view.getUint8(3) !== ODJW_MAGIC_3
  ) {
    throw new Error("Invalid ODJW magic header");
  }

  const version = view.getUint16(4, true);
  if (version !== ODJW_VERSION) {
    throw new Error(`Unsupported ODJW version ${String(version)}`);
  }

  const flags = view.getUint16(6, true);
  const sampleRateHz = view.getUint32(8, true);
  const durationMs = view.getUint32(12, true);
  const pwvc: readonly [number, number, number] = [
    view.getUint16(16, true),
    view.getUint16(18, true),
    view.getUint16(20, true),
  ];
  const detailedFps = view.getUint16(22, true);

  const pwv3Len = view.getUint32(24, true);
  const pwv5Len = view.getUint32(28, true);
  const pwv6Len = view.getUint32(32, true);
  const pwv7Len = view.getUint32(36, true);
  const pwv4Len = view.getUint32(40, true);
  const pwavLen = view.getUint32(44, true);

  if (pwv5Len % 2 !== 0) {
    throw new Error(`Invalid PWV5 byte length ${String(pwv5Len)}: must be a multiple of 2`);
  }
  if (pwv6Len % 3 !== 0) {
    throw new Error(`Invalid PWV6 byte length ${String(pwv6Len)}: must be a multiple of 3`);
  }
  if (pwv7Len % 3 !== 0) {
    throw new Error(`Invalid PWV7 byte length ${String(pwv7Len)}: must be a multiple of 3`);
  }
  if (pwv4Len % 6 !== 0) {
    throw new Error(`Invalid PWV4 byte length ${String(pwv4Len)}: must be a multiple of 6`);
  }

  const expectedTotal =
    ODJW_HEADER_BYTES + pwv3Len + pwv5Len + pwv6Len + pwv7Len + pwv4Len + pwavLen;
  if (byteLength !== expectedTotal) {
    throw new Error(
      `ODJW payload length mismatch: expected ${String(expectedTotal)} bytes, got ${String(byteLength)}`,
    );
  }

  let cursor = byteOffset + ODJW_HEADER_BYTES;
  const pwv3 = new Uint8Array(buffer, cursor, pwv3Len);
  cursor += pwv3Len;
  const pwv5 = new Uint8Array(buffer, cursor, pwv5Len);
  cursor += pwv5Len;
  const pwv6 = new Uint8Array(buffer, cursor, pwv6Len);
  cursor += pwv6Len;
  const pwv7 = new Uint8Array(buffer, cursor, pwv7Len);
  cursor += pwv7Len;
  const pwv4 = new Int8Array(buffer, cursor, pwv4Len);
  cursor += pwv4Len;
  const pwav = new Uint8Array(buffer, cursor, pwavLen);

  const detailedColumns = Math.max(pwv7Len / 3, pwv5Len / 2, pwv3Len);

  return {
    version,
    flags,
    sampleRateHz,
    durationMs,
    pwvc,
    detailedFps,
    pwv3,
    pwv5,
    pwv6,
    pwv7,
    pwv4,
    pwav,
    detailedColumns,
    overview3BandColumns: pwv6Len / 3,
    overviewRgbColumns: pwv4Len / 6,
    overviewBlueColumns: pwavLen,
  };
}

/**
 * Encodes waveform slices into the exact 48-byte-header `ODJW` binary wire format (little-endian).
 * Used for deterministic unit tests and browser-preview synthetic tracks.
 */
export function encodeOdjwFrame(input: EncodeWaveformFrameInput): ArrayBuffer {
  const pwv3 = input.pwv3 ?? new Uint8Array(0);
  const pwv5 = input.pwv5 ?? new Uint8Array(0);
  const pwv6 = input.pwv6 ?? new Uint8Array(0);
  const pwv7 = input.pwv7 ?? new Uint8Array(0);
  const pwv4 = input.pwv4 ?? new Int8Array(0);
  const pwav = input.pwav ?? new Uint8Array(0);
  const pwvc = input.pwvc ?? [100, 100, 100];
  const detailedFps = input.detailedFps ?? 150;

  let flags = 0;
  if (pwv3.byteLength > 0) flags |= ODJW_FLAG_PWV3;
  if (pwv5.byteLength > 0) flags |= ODJW_FLAG_PWV5;
  if (pwv6.byteLength > 0) flags |= ODJW_FLAG_PWV6;
  if (pwv7.byteLength > 0) flags |= ODJW_FLAG_PWV7;
  if (pwv4.byteLength > 0) flags |= ODJW_FLAG_PWV4;
  if (pwav.byteLength > 0) flags |= ODJW_FLAG_PWAV;

  const totalBytes =
    ODJW_HEADER_BYTES +
    pwv3.byteLength +
    pwv5.byteLength +
    pwv6.byteLength +
    pwv7.byteLength +
    pwv4.byteLength +
    pwav.byteLength;

  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);
  const out = new Uint8Array(buffer);

  view.setUint8(0, ODJW_MAGIC_0);
  view.setUint8(1, ODJW_MAGIC_1);
  view.setUint8(2, ODJW_MAGIC_2);
  view.setUint8(3, ODJW_MAGIC_3);
  view.setUint16(4, ODJW_VERSION, true);
  view.setUint16(6, flags, true);
  view.setUint32(8, input.sampleRateHz, true);
  view.setUint32(12, input.durationMs, true);
  view.setUint16(16, pwvc[0], true);
  view.setUint16(18, pwvc[1], true);
  view.setUint16(20, pwvc[2], true);
  view.setUint16(22, detailedFps, true);
  view.setUint32(24, pwv3.byteLength, true);
  view.setUint32(28, pwv5.byteLength, true);
  view.setUint32(32, pwv6.byteLength, true);
  view.setUint32(36, pwv7.byteLength, true);
  view.setUint32(40, pwv4.byteLength, true);
  view.setUint32(44, pwav.byteLength, true);

  let cursor = ODJW_HEADER_BYTES;
  out.set(pwv3, cursor);
  cursor += pwv3.byteLength;
  out.set(pwv5, cursor);
  cursor += pwv5.byteLength;
  out.set(pwv6, cursor);
  cursor += pwv6.byteLength;
  out.set(pwv7, cursor);
  cursor += pwv7.byteLength;
  out.set(new Uint8Array(pwv4.buffer, pwv4.byteOffset, pwv4.byteLength), cursor);
  cursor += pwv4.byteLength;
  out.set(pwav, cursor);

  return buffer;
}

function readDeckTelemetry(view: DataView, base: number): DeckTelemetryFrame {
  const samplePos = Number(view.getBigUint64(base, true));
  const durationFrames = Number(view.getBigUint64(base + 8, true));
  const playbackRate = view.getFloat64(base + 16, true);
  const cuePointFrame = Number(view.getBigUint64(base + 24, true));
  const sampleRateHz = view.getUint32(base + 32, true);
  const bpmsPacked = view.getUint32(base + 36, true);
  const effectiveBpmX100 = bpmsPacked & 0xffff;
  const originalBpmX100 = (bpmsPacked >>> 16) & 0xffff;
  const loopInRaw = view.getUint32(base + 40, true);
  const loopOutRaw = view.getUint32(base + 44, true);
  const vuLeft = view.getFloat32(base + 48, true);
  const vuRight = view.getFloat32(base + 52, true);
  const flags = view.getUint32(base + 56, true);

  return {
    samplePos,
    durationFrames,
    playbackRate,
    cuePointFrame,
    sampleRateHz,
    effectiveBpmX100,
    originalBpmX100,
    activeLoopInMs: loopInRaw === LOOP_MS_NONE ? null : loopInRaw,
    activeLoopOutMs: loopOutRaw === LOOP_MS_NONE ? null : loopOutRaw,
    vuLeft,
    vuRight,
    playing: (flags & FLAG_PLAYING) !== 0,
    loopActive: (flags & FLAG_LOOP_ACTIVE) !== 0,
    trackLoaded: (flags & FLAG_TRACK_LOADED) !== 0,
    keyLock: (flags & FLAG_KEY_LOCK) !== 0,
    reverse: (flags & FLAG_REVERSE) !== 0,
    quantizeEnabled: (flags & FLAG_QUANTIZE_ENABLED) !== 0,
  };
}

function writeDeckTelemetry(view: DataView, base: number, deck: DeckTelemetryFrame): void {
  view.setBigUint64(base, BigInt(Math.max(0, Math.round(deck.samplePos))), true);
  view.setBigUint64(base + 8, BigInt(Math.max(0, Math.round(deck.durationFrames))), true);
  view.setFloat64(base + 16, deck.playbackRate, true);
  view.setBigUint64(base + 24, BigInt(Math.max(0, Math.round(deck.cuePointFrame))), true);
  view.setUint32(base + 32, deck.sampleRateHz >>> 0, true);
  const bpmsPacked =
    ((deck.effectiveBpmX100 & 0xffff) | ((deck.originalBpmX100 & 0xffff) << 16)) >>> 0;
  view.setUint32(base + 36, bpmsPacked, true);
  view.setUint32(
    base + 40,
    deck.activeLoopInMs === null ? LOOP_MS_NONE : deck.activeLoopInMs >>> 0,
    true,
  );
  view.setUint32(
    base + 44,
    deck.activeLoopOutMs === null ? LOOP_MS_NONE : deck.activeLoopOutMs >>> 0,
    true,
  );
  view.setFloat32(base + 48, deck.vuLeft, true);
  view.setFloat32(base + 52, deck.vuRight, true);
  let flags = 0;
  if (deck.playing) flags |= FLAG_PLAYING;
  if (deck.loopActive) flags |= FLAG_LOOP_ACTIVE;
  if (deck.trackLoaded) flags |= FLAG_TRACK_LOADED;
  if (deck.keyLock) flags |= FLAG_KEY_LOCK;
  if (deck.reverse) flags |= FLAG_REVERSE;
  if (deck.quantizeEnabled) flags |= FLAG_QUANTIZE_ENABLED;
  view.setUint32(base + 56, flags >>> 0, true);
  view.setUint32(base + 60, 0, true);
}

/**
 * Zero-copy `DataView` parser for binary telemetry frames pushed over `subscribe_playhead` at
 * ~125 Hz, supporting both canonical 280-byte `ODJT` V2 and legacy 152-byte V1 frames.
 */
export function parseTelemetryFrame(
  input: ArrayBuffer | ArrayBufferView,
  receivedAtMs: number = performance.now(),
): TelemetryFrame {
  const { byteLength, view } = toView(input);

  if (
    byteLength === TELEMETRY_FRAME_BYTES &&
    view.getUint8(0) === ODJW_MAGIC_0 &&
    view.getUint8(1) === ODJW_MAGIC_1 &&
    view.getUint8(2) === ODJW_MAGIC_2 &&
    view.getUint8(3) === ODJT_MAGIC_3 &&
    view.getUint16(4, true) === ODJT_VERSION
  ) {
    const hostTimestampNs = view.getBigUint64(8, true);
    const outputSampleRateHz = view.getUint32(16, true);
    const crossfader = view.getFloat32(20, true);
    const masterVuLeft = view.getFloat32(24, true);
    const masterVuRight = view.getFloat32(28, true);
    const deckA = readDeckTelemetry(view, TELEMETRY_V2_HEADER_BYTES);
    const deckB = readDeckTelemetry(view, TELEMETRY_V2_HEADER_BYTES + TELEMETRY_V2_DECK_BYTES);

    return {
      hostTimestampNs,
      outputSampleRateHz,
      crossfader,
      masterVuLeft,
      masterVuRight,
      deckA,
      deckB,
      receivedAtMs,
    };
  }

  if (byteLength !== TELEMETRY_V1_FRAME_BYTES) {
    throw new Error(
      `Invalid telemetry frame length: expected ${String(TELEMETRY_V1_FRAME_BYTES)} or ${String(TELEMETRY_FRAME_BYTES)} bytes, got ${String(byteLength)}`,
    );
  }

  const hostTimestampNs = view.getBigUint64(0, true);
  const outputSampleRateHz = view.getUint32(8, true);
  const crossfader = view.getFloat32(12, true);
  const masterVuLeft = view.getFloat32(16, true);
  const masterVuRight = view.getFloat32(20, true);
  const deckA = readDeckTelemetry(view, TELEMETRY_HEADER_BYTES);
  const deckB = readDeckTelemetry(view, TELEMETRY_HEADER_BYTES + TELEMETRY_DECK_BYTES);

  return {
    hostTimestampNs,
    outputSampleRateHz,
    crossfader,
    masterVuLeft,
    masterVuRight,
    deckA,
    deckB,
    receivedAtMs,
  };
}

/**
 * Encodes a `TelemetryFrame` back into the 152-byte little-endian V1 binary wire layout.
 */
export function encodeTelemetryFrame(frame: Omit<TelemetryFrame, "receivedAtMs">): ArrayBuffer {
  const buffer = new ArrayBuffer(TELEMETRY_V1_FRAME_BYTES);
  const view = new DataView(buffer);

  view.setBigUint64(0, frame.hostTimestampNs, true);
  view.setUint32(8, frame.outputSampleRateHz >>> 0, true);
  view.setFloat32(12, frame.crossfader, true);
  view.setFloat32(16, frame.masterVuLeft, true);
  view.setFloat32(20, frame.masterVuRight, true);
  writeDeckTelemetry(view, TELEMETRY_HEADER_BYTES, frame.deckA);
  writeDeckTelemetry(view, TELEMETRY_HEADER_BYTES + TELEMETRY_DECK_BYTES, frame.deckB);

  return buffer;
}

export function createEmptyDeckTelemetry(): DeckTelemetryFrame {
  return {
    samplePos: 0,
    durationFrames: 0,
    playbackRate: 1.0,
    cuePointFrame: 0,
    sampleRateHz: 44_100,
    effectiveBpmX100: 0,
    originalBpmX100: 0,
    activeLoopInMs: null,
    activeLoopOutMs: null,
    vuLeft: 0,
    vuRight: 0,
    playing: false,
    loopActive: false,
    trackLoaded: false,
    keyLock: false,
    reverse: false,
    quantizeEnabled: true,
  };
}

export function createEmptyTelemetryFrame(
  receivedAtMs: number = performance.now(),
): TelemetryFrame {
  return {
    hostTimestampNs: 0n,
    outputSampleRateHz: 48_000,
    crossfader: 0,
    masterVuLeft: 0,
    masterVuRight: 0,
    deckA: createEmptyDeckTelemetry(),
    deckB: createEmptyDeckTelemetry(),
    receivedAtMs,
  };
}

export function telemetryDtoToFrame(
  dto: TelemetrySnapshotDto,
  receivedAtMs: number = performance.now(),
): TelemetryFrame {
  return {
    hostTimestampNs: BigInt(Math.max(0, Math.round(dto.host_timestamp_ns))),
    outputSampleRateHz: dto.output_sample_rate_hz,
    crossfader: dto.crossfader,
    masterVuLeft: dto.master_vu_left,
    masterVuRight: dto.master_vu_right,
    deckA: {
      samplePos: dto.deck_a.sample_pos,
      durationFrames: dto.deck_a.duration_frames,
      playbackRate: dto.deck_a.playback_rate,
      cuePointFrame: dto.deck_a.cue_point_frame,
      sampleRateHz: dto.deck_a.sample_rate_hz,
      effectiveBpmX100: dto.deck_a.effective_bpm_x100,
      originalBpmX100: dto.deck_a.original_bpm_x100,
      activeLoopInMs: dto.deck_a.active_loop_in_ms,
      activeLoopOutMs: dto.deck_a.active_loop_out_ms,
      vuLeft: dto.deck_a.vu_left,
      vuRight: dto.deck_a.vu_right,
      playing: dto.deck_a.playing,
      loopActive: dto.deck_a.loop_active,
      trackLoaded: dto.deck_a.track_loaded,
      keyLock: dto.deck_a.flags.key_lock,
      reverse: dto.deck_a.flags.reverse,
      quantizeEnabled: dto.deck_a.flags.quantize_enabled,
    },
    deckB: {
      samplePos: dto.deck_b.sample_pos,
      durationFrames: dto.deck_b.duration_frames,
      playbackRate: dto.deck_b.playback_rate,
      cuePointFrame: dto.deck_b.cue_point_frame,
      sampleRateHz: dto.deck_b.sample_rate_hz,
      effectiveBpmX100: dto.deck_b.effective_bpm_x100,
      originalBpmX100: dto.deck_b.original_bpm_x100,
      activeLoopInMs: dto.deck_b.active_loop_in_ms,
      activeLoopOutMs: dto.deck_b.active_loop_out_ms,
      vuLeft: dto.deck_b.vu_left,
      vuRight: dto.deck_b.vu_right,
      playing: dto.deck_b.playing,
      loopActive: dto.deck_b.loop_active,
      trackLoaded: dto.deck_b.track_loaded,
      keyLock: dto.deck_b.flags.key_lock,
      reverse: dto.deck_b.flags.reverse,
      quantizeEnabled: dto.deck_b.flags.quantize_enabled,
    },
    receivedAtMs,
  };
}
