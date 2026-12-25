import {
  type DeckTelemetryDto,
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

const U32_NONE = 0xffffffff;
const U64_NONE = 0xffffffffffffffffn;

const TELEMETRY_V1_HEADER_BYTES = 24;
const TELEMETRY_V1_DECK_BYTES = 64;
const TELEMETRY_V2_HEADER_BYTES = 56;
const TELEMETRY_V2_DECK_BYTES = 112;

/** Per-deck telemetry flag bits (`+56..60`). */
const FLAG_PLAYING = 1 << 0;
const FLAG_LOOP_ACTIVE = 1 << 1;
const FLAG_TRACK_LOADED = 1 << 2;
const FLAG_KEY_LOCK = 1 << 3;
const FLAG_REVERSE = 1 << 4;
const FLAG_QUANTIZE_ENABLED = 1 << 5;
const FLAG_EQ_LOW_KILL = 1 << 6;
const FLAG_EQ_MID_KILL = 1 << 7;
const FLAG_EQ_HIGH_KILL = 1 << 8;
const FLAG_SYNC_LOCKED = 1 << 9;
const FLAG_SYNC_ALIGN_DOWNBEAT = 1 << 10;
const FLAG_AUTO_GAIN_ENABLED = 1 << 11;

/** Master telemetry flag bits (`44..48` upper 16 bits). */
const MASTER_FLAG_XFADER_AUTO = 1 << 16;
const MASTER_FLAG_MASTER_GAIN_AUTO = 1 << 17;
const MASTER_FLAG_MONITOR_DUCK_ACTIVE = 1 << 18;
const MASTER_FLAG_UNDO_AVAILABLE = 1 << 19;

/** Canonical per-deck `automated_param_mask` bits (`+60..64`, matches `opendj-audio`). */
export const AUTOMATED_PARAM_EQ_LOW = 1 << 0;
export const AUTOMATED_PARAM_EQ_MID = 1 << 1;
export const AUTOMATED_PARAM_EQ_HIGH = 1 << 2;
export const AUTOMATED_PARAM_FILTER = 1 << 3;
export const AUTOMATED_PARAM_FADER = 1 << 4;
export const AUTOMATED_PARAM_TRIM_DB = 1 << 5;
export const AUTOMATED_PARAM_PITCH_RATIO = 1 << 6;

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
  // ODJT V2 per-deck extensions
  readonly eqLowKill: boolean;
  readonly eqMidKill: boolean;
  readonly eqHighKill: boolean;
  readonly syncLocked: boolean;
  readonly syncAlignDownbeat: boolean;
  readonly autoGainEnabled: boolean;
  readonly automatedParamMask: number;
  readonly eqLowDb: number;
  readonly eqMidDb: number;
  readonly eqHighDb: number;
  readonly filterPosition: number;
  readonly filterQX100: number;
  readonly fader: number;
  readonly trimDb: number;
  readonly beatPhase: number;
  readonly beatIndex: number | null;
  readonly beatInBar: number;
  readonly barBeats: number;
  readonly pendingActionCount: number;
  readonly activeAutomationGroup: number;
  readonly nextScheduledFrame: number | null;
}

export interface TelemetryFrame {
  readonly hostTimestampNs: bigint;
  readonly outputSampleRateHz: number;
  readonly crossfader: number;
  readonly masterVuLeft: number;
  readonly masterVuRight: number;
  // ODJT V2 global extensions
  readonly masterGainDb: number;
  readonly masterMonitorDuckDb: number;
  readonly activeAutomationGroup: number;
  readonly activeRampCount: number;
  readonly pendingActionCount: number;
  readonly crossfaderAutomated: boolean;
  readonly masterGainAutomated: boolean;
  readonly monitorDuckActive: boolean;
  readonly undoAvailable: boolean;
  readonly automationSequence: number;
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

function readDeckTelemetryV1(view: DataView, base: number): DeckTelemetryFrame {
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
    activeLoopInMs: loopInRaw === U32_NONE ? null : loopInRaw,
    activeLoopOutMs: loopOutRaw === U32_NONE ? null : loopOutRaw,
    vuLeft,
    vuRight,
    playing: (flags & FLAG_PLAYING) !== 0,
    loopActive: (flags & FLAG_LOOP_ACTIVE) !== 0,
    trackLoaded: (flags & FLAG_TRACK_LOADED) !== 0,
    keyLock: (flags & FLAG_KEY_LOCK) !== 0,
    reverse: (flags & FLAG_REVERSE) !== 0,
    quantizeEnabled: (flags & FLAG_QUANTIZE_ENABLED) !== 0,
    eqLowKill: false,
    eqMidKill: false,
    eqHighKill: false,
    syncLocked: false,
    syncAlignDownbeat: false,
    autoGainEnabled: true,
    automatedParamMask: 0,
    eqLowDb: 0,
    eqMidDb: 0,
    eqHighDb: 0,
    filterPosition: 0,
    filterQX100: 141,
    fader: 1.0,
    trimDb: 0,
    beatPhase: 0,
    beatIndex: null,
    beatInBar: 0,
    barBeats: 0,
    pendingActionCount: 0,
    activeAutomationGroup: 0,
    nextScheduledFrame: null,
  };
}

function readDeckTelemetryV2(view: DataView, base: number): DeckTelemetryFrame {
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
  const automatedParamMask = view.getUint32(base + 60, true);
  const eqLowDb = view.getFloat32(base + 64, true);
  const eqMidDb = view.getFloat32(base + 68, true);
  const eqHighDb = view.getFloat32(base + 72, true);
  const filterPosition = view.getFloat32(base + 76, true);
  const fader = view.getFloat32(base + 80, true);
  const trimDb = view.getFloat32(base + 84, true);
  const beatPhase = view.getFloat32(base + 88, true);
  const beatIndexRaw = view.getUint32(base + 92, true);
  const beatAndFilterPacked = view.getUint32(base + 96, true);
  const byte0 = beatAndFilterPacked & 0xff;
  const beatInBar = byte0 & 0x0f;
  const barBeats = (byte0 >>> 4) & 0x0f;
  const pendingActionCount = (beatAndFilterPacked >>> 8) & 0xff;
  const filterQX100 = (beatAndFilterPacked >>> 16) & 0xffff;
  const activeAutomationGroup = view.getUint32(base + 100, true);
  const nextScheduledRaw = view.getBigUint64(base + 104, true);

  return {
    samplePos,
    durationFrames,
    playbackRate,
    cuePointFrame,
    sampleRateHz,
    effectiveBpmX100,
    originalBpmX100,
    activeLoopInMs: loopInRaw === U32_NONE ? null : loopInRaw,
    activeLoopOutMs: loopOutRaw === U32_NONE ? null : loopOutRaw,
    vuLeft,
    vuRight,
    playing: (flags & FLAG_PLAYING) !== 0,
    loopActive: (flags & FLAG_LOOP_ACTIVE) !== 0,
    trackLoaded: (flags & FLAG_TRACK_LOADED) !== 0,
    keyLock: (flags & FLAG_KEY_LOCK) !== 0,
    reverse: (flags & FLAG_REVERSE) !== 0,
    quantizeEnabled: (flags & FLAG_QUANTIZE_ENABLED) !== 0,
    eqLowKill: (flags & FLAG_EQ_LOW_KILL) !== 0,
    eqMidKill: (flags & FLAG_EQ_MID_KILL) !== 0,
    eqHighKill: (flags & FLAG_EQ_HIGH_KILL) !== 0,
    syncLocked: (flags & FLAG_SYNC_LOCKED) !== 0,
    syncAlignDownbeat: (flags & FLAG_SYNC_ALIGN_DOWNBEAT) !== 0,
    autoGainEnabled: (flags & FLAG_AUTO_GAIN_ENABLED) !== 0,
    automatedParamMask,
    eqLowDb,
    eqMidDb,
    eqHighDb,
    filterPosition,
    filterQX100,
    fader,
    trimDb,
    beatPhase,
    beatIndex: beatIndexRaw === U32_NONE ? null : beatIndexRaw,
    beatInBar,
    barBeats,
    pendingActionCount,
    activeAutomationGroup,
    nextScheduledFrame: nextScheduledRaw === U64_NONE ? null : Number(nextScheduledRaw),
  };
}

function packDeckFlagsV1(deck: DeckTelemetryFrame): number {
  let flags = 0;
  if (deck.playing) flags |= FLAG_PLAYING;
  if (deck.loopActive) flags |= FLAG_LOOP_ACTIVE;
  if (deck.trackLoaded) flags |= FLAG_TRACK_LOADED;
  if (deck.keyLock) flags |= FLAG_KEY_LOCK;
  if (deck.reverse) flags |= FLAG_REVERSE;
  if (deck.quantizeEnabled) flags |= FLAG_QUANTIZE_ENABLED;
  return flags >>> 0;
}

function packDeckFlagsV2(deck: DeckTelemetryFrame): number {
  let flags = packDeckFlagsV1(deck);
  if (deck.eqLowKill) flags |= FLAG_EQ_LOW_KILL;
  if (deck.eqMidKill) flags |= FLAG_EQ_MID_KILL;
  if (deck.eqHighKill) flags |= FLAG_EQ_HIGH_KILL;
  if (deck.syncLocked) flags |= FLAG_SYNC_LOCKED;
  if (deck.syncAlignDownbeat) flags |= FLAG_SYNC_ALIGN_DOWNBEAT;
  if (deck.autoGainEnabled) flags |= FLAG_AUTO_GAIN_ENABLED;
  return flags >>> 0;
}

function writeDeckPrefix60(view: DataView, base: number, deck: DeckTelemetryFrame): void {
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
    deck.activeLoopInMs === null ? U32_NONE : deck.activeLoopInMs >>> 0,
    true,
  );
  view.setUint32(
    base + 44,
    deck.activeLoopOutMs === null ? U32_NONE : deck.activeLoopOutMs >>> 0,
    true,
  );
  view.setFloat32(base + 48, deck.vuLeft, true);
  view.setFloat32(base + 52, deck.vuRight, true);
}

function writeDeckTelemetryV1(view: DataView, base: number, deck: DeckTelemetryFrame): void {
  writeDeckPrefix60(view, base, deck);
  view.setUint32(base + 56, packDeckFlagsV1(deck), true);
  view.setUint32(base + 60, 0, true);
}

function writeDeckTelemetryV2(view: DataView, base: number, deck: DeckTelemetryFrame): void {
  writeDeckPrefix60(view, base, deck);
  view.setUint32(base + 56, packDeckFlagsV2(deck), true);
  view.setUint32(base + 60, deck.automatedParamMask >>> 0, true);
  view.setFloat32(base + 64, deck.eqLowDb, true);
  view.setFloat32(base + 68, deck.eqMidDb, true);
  view.setFloat32(base + 72, deck.eqHighDb, true);
  view.setFloat32(base + 76, deck.filterPosition, true);
  view.setFloat32(base + 80, deck.fader, true);
  view.setFloat32(base + 84, deck.trimDb, true);
  view.setFloat32(base + 88, deck.beatPhase, true);
  view.setUint32(base + 92, deck.beatIndex === null ? U32_NONE : deck.beatIndex >>> 0, true);
  const byte0 = ((deck.barBeats & 0x0f) << 4) | (deck.beatInBar & 0x0f);
  const byte1 = (deck.pendingActionCount & 0xff) << 8;
  const hi16 = (deck.filterQX100 & 0xffff) << 16;
  view.setUint32(base + 96, (byte0 | byte1 | hi16) >>> 0, true);
  view.setUint32(base + 100, deck.activeAutomationGroup >>> 0, true);
  view.setBigUint64(
    base + 104,
    deck.nextScheduledFrame === null
      ? U64_NONE
      : BigInt(Math.max(0, Math.round(deck.nextScheduledFrame))),
    true,
  );
}

/**
 * Zero-copy `DataView` parser for binary telemetry frames pushed over `subscribe_playhead` at
 * ~120 fps, supporting canonical **280-byte `ODJT` V2** (`56 B` header + `112 B × 2` decks)
 * and legacy **152-byte V1** frames.
 */
export function parseTelemetryFrame(
  input: ArrayBuffer | ArrayBufferView,
  receivedAtMs: number = performance.now(),
): TelemetryFrame {
  const { byteLength, view } = toView(input);

  if (byteLength === TELEMETRY_FRAME_BYTES) {
    if (
      view.getUint8(0) !== ODJW_MAGIC_0 ||
      view.getUint8(1) !== ODJW_MAGIC_1 ||
      view.getUint8(2) !== ODJW_MAGIC_2 ||
      view.getUint8(3) !== ODJT_MAGIC_3
    ) {
      throw new Error("Invalid ODJT telemetry magic header");
    }
    const version = view.getUint16(4, true);
    if (version !== ODJT_VERSION) {
      throw new Error(`Unsupported ODJT telemetry version ${String(version)}`);
    }
    const declaredBytes = view.getUint16(6, true);
    if (declaredBytes !== TELEMETRY_FRAME_BYTES) {
      throw new Error(
        `Invalid ODJT frame_bytes header: expected ${String(TELEMETRY_FRAME_BYTES)}, got ${String(declaredBytes)}`,
      );
    }

    const hostTimestampNs = view.getBigUint64(8, true);
    const outputSampleRateHz = view.getUint32(16, true);
    const crossfader = view.getFloat32(20, true);
    const masterVuLeft = view.getFloat32(24, true);
    const masterVuRight = view.getFloat32(28, true);
    const masterGainDb = view.getFloat32(32, true);
    const masterMonitorDuckDb = view.getFloat32(36, true);
    const activeAutomationGroup = view.getUint32(40, true);
    const masterFc = view.getUint32(44, true);
    const activeRampCount = masterFc & 0xff;
    const pendingActionCount = (masterFc >>> 8) & 0xff;
    const crossfaderAutomated = (masterFc & MASTER_FLAG_XFADER_AUTO) !== 0;
    const masterGainAutomated = (masterFc & MASTER_FLAG_MASTER_GAIN_AUTO) !== 0;
    const monitorDuckActive = (masterFc & MASTER_FLAG_MONITOR_DUCK_ACTIVE) !== 0;
    const undoAvailable = (masterFc & MASTER_FLAG_UNDO_AVAILABLE) !== 0;
    const automationSequence = view.getUint32(48, true);
    const deckA = readDeckTelemetryV2(view, TELEMETRY_V2_HEADER_BYTES);
    const deckB = readDeckTelemetryV2(view, TELEMETRY_V2_HEADER_BYTES + TELEMETRY_V2_DECK_BYTES);

    return {
      hostTimestampNs,
      outputSampleRateHz,
      crossfader,
      masterVuLeft,
      masterVuRight,
      masterGainDb,
      masterMonitorDuckDb,
      activeAutomationGroup,
      activeRampCount,
      pendingActionCount,
      crossfaderAutomated,
      masterGainAutomated,
      monitorDuckActive,
      undoAvailable,
      automationSequence,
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
  const deckA = readDeckTelemetryV1(view, TELEMETRY_V1_HEADER_BYTES);
  const deckB = readDeckTelemetryV1(view, TELEMETRY_V1_HEADER_BYTES + TELEMETRY_V1_DECK_BYTES);

  return {
    hostTimestampNs,
    outputSampleRateHz,
    crossfader,
    masterVuLeft,
    masterVuRight,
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
    deckA,
    deckB,
    receivedAtMs,
  };
}

/**
 * Encodes a `TelemetryFrame` into the legacy 152-byte little-endian V1 binary wire layout.
 */
export function encodeTelemetryFrame(frame: Omit<TelemetryFrame, "receivedAtMs">): ArrayBuffer {
  const buffer = new ArrayBuffer(TELEMETRY_V1_FRAME_BYTES);
  const view = new DataView(buffer);

  view.setBigUint64(0, frame.hostTimestampNs, true);
  view.setUint32(8, frame.outputSampleRateHz >>> 0, true);
  view.setFloat32(12, frame.crossfader, true);
  view.setFloat32(16, frame.masterVuLeft, true);
  view.setFloat32(20, frame.masterVuRight, true);
  writeDeckTelemetryV1(view, TELEMETRY_V1_HEADER_BYTES, frame.deckA);
  writeDeckTelemetryV1(view, TELEMETRY_V1_HEADER_BYTES + TELEMETRY_V1_DECK_BYTES, frame.deckB);

  return buffer;
}

/**
 * Encodes a `TelemetryFrame` into the canonical 280-byte `ODJT` V2 little-endian binary wire
 * layout (`56 B` header + `112 B × 2` decks), bit-for-bit identical to
 * `opendj_audio::EngineTelemetrySnapshot::to_binary_frame_v2`.
 */
export function encodeTelemetryFrameV2(frame: Omit<TelemetryFrame, "receivedAtMs">): ArrayBuffer {
  const buffer = new ArrayBuffer(TELEMETRY_FRAME_BYTES);
  const view = new DataView(buffer);

  view.setUint8(0, ODJW_MAGIC_0);
  view.setUint8(1, ODJW_MAGIC_1);
  view.setUint8(2, ODJW_MAGIC_2);
  view.setUint8(3, ODJT_MAGIC_3);
  view.setUint16(4, ODJT_VERSION, true);
  view.setUint16(6, TELEMETRY_FRAME_BYTES, true);
  view.setBigUint64(8, frame.hostTimestampNs, true);
  view.setUint32(16, frame.outputSampleRateHz >>> 0, true);
  view.setFloat32(20, frame.crossfader, true);
  view.setFloat32(24, frame.masterVuLeft, true);
  view.setFloat32(28, frame.masterVuRight, true);
  view.setFloat32(32, frame.masterGainDb, true);
  view.setFloat32(36, frame.masterMonitorDuckDb, true);
  view.setUint32(40, frame.activeAutomationGroup >>> 0, true);

  let masterFc = (frame.activeRampCount & 0xff) | ((frame.pendingActionCount & 0xff) << 8);
  if (frame.crossfaderAutomated) masterFc |= MASTER_FLAG_XFADER_AUTO;
  if (frame.masterGainAutomated) masterFc |= MASTER_FLAG_MASTER_GAIN_AUTO;
  if (frame.monitorDuckActive) masterFc |= MASTER_FLAG_MONITOR_DUCK_ACTIVE;
  if (frame.undoAvailable) masterFc |= MASTER_FLAG_UNDO_AVAILABLE;
  view.setUint32(44, masterFc >>> 0, true);
  view.setUint32(48, frame.automationSequence >>> 0, true);
  const layoutMeta = (TELEMETRY_V2_HEADER_BYTES | (TELEMETRY_V2_DECK_BYTES << 16)) >>> 0;
  view.setUint32(52, layoutMeta, true);

  writeDeckTelemetryV2(view, TELEMETRY_V2_HEADER_BYTES, frame.deckA);
  writeDeckTelemetryV2(view, TELEMETRY_V2_HEADER_BYTES + TELEMETRY_V2_DECK_BYTES, frame.deckB);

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
    eqLowKill: false,
    eqMidKill: false,
    eqHighKill: false,
    syncLocked: false,
    syncAlignDownbeat: false,
    autoGainEnabled: true,
    automatedParamMask: 0,
    eqLowDb: 0,
    eqMidDb: 0,
    eqHighDb: 0,
    filterPosition: 0,
    filterQX100: 141,
    fader: 1.0,
    trimDb: 0,
    beatPhase: 0,
    beatIndex: null,
    beatInBar: 0,
    barBeats: 0,
    pendingActionCount: 0,
    activeAutomationGroup: 0,
    nextScheduledFrame: null,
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
    receivedAtMs,
  };
}

function deckDtoToFrame(dto: DeckTelemetryDto): DeckTelemetryFrame {
  return {
    samplePos: dto.sample_pos,
    durationFrames: dto.duration_frames,
    playbackRate: dto.playback_rate,
    cuePointFrame: dto.cue_point_frame,
    sampleRateHz: dto.sample_rate_hz,
    effectiveBpmX100: dto.effective_bpm_x100,
    originalBpmX100: dto.original_bpm_x100,
    activeLoopInMs: dto.active_loop_in_ms,
    activeLoopOutMs: dto.active_loop_out_ms,
    vuLeft: dto.vu_left,
    vuRight: dto.vu_right,
    playing: dto.playing,
    loopActive: dto.loop_active,
    trackLoaded: dto.track_loaded,
    keyLock: dto.flags.key_lock,
    reverse: dto.flags.reverse,
    quantizeEnabled: dto.flags.quantize_enabled,
    eqLowKill: dto.eq_low_kill,
    eqMidKill: dto.eq_mid_kill,
    eqHighKill: dto.eq_high_kill,
    syncLocked: dto.sync_locked,
    syncAlignDownbeat: dto.sync_align_downbeat,
    autoGainEnabled: dto.auto_gain_enabled,
    automatedParamMask: dto.automated_param_mask,
    eqLowDb: dto.eq_low_db,
    eqMidDb: dto.eq_mid_db,
    eqHighDb: dto.eq_high_db,
    filterPosition: dto.filter_position,
    filterQX100: dto.filter_q_x100,
    fader: dto.fader,
    trimDb: dto.trim_db,
    beatPhase: dto.beat_phase,
    beatIndex: dto.beat_index,
    beatInBar: dto.beat_in_bar,
    barBeats: dto.bar_beats,
    pendingActionCount: dto.pending_action_count,
    activeAutomationGroup: dto.active_automation_group,
    nextScheduledFrame: dto.next_scheduled_frame,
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
    masterGainDb: dto.master_gain_db,
    masterMonitorDuckDb: dto.master_monitor_duck_db,
    activeAutomationGroup: dto.active_automation_group,
    activeRampCount: dto.active_ramp_count,
    pendingActionCount: dto.pending_action_count,
    crossfaderAutomated: dto.crossfader_automated,
    masterGainAutomated: dto.master_gain_automated,
    monitorDuckActive: dto.monitor_duck_active,
    undoAvailable: dto.undo_available,
    automationSequence: dto.automation_sequence,
    deckA: deckDtoToFrame(dto.deck_a),
    deckB: deckDtoToFrame(dto.deck_b),
    receivedAtMs,
  };
}
