import type {
  AnalysisProgressEvent,
  BeatEntryDto,
  BeatGridDto,
  BeatGridEditOp,
  CueInputDto,
  CueRecordDto,
  DeckIdDto,
  ExportPreviewDto,
  ExportProgressEvent,
  ExportRequestDto,
  ExportSummaryDto,
  ExportWarningDto,
  FolderImportStartDto,
  ImportSummaryDto,
  LoadedDeckInfoDto,
  PlaylistDto,
  PlaylistTrackDto,
  QuantizeResolutionDto,
  TrackDetailDto,
  TrackDto,
  TrackFileFormatDto,
  TrackPageDto,
  TrackQueryDto,
  VolumeInfoDto,
} from "../bindings";
import { REKORDBOX_MEMORY_PALETTE } from "../utils/music";
import {
  type DeckTelemetryFrame,
  type ParsedWaveformFrame,
  type TelemetryFrame,
  createEmptyDeckTelemetry,
  encodeOdjwFrame,
  encodeTelemetryFrame,
  parseOdjwFrame,
  parseTelemetryFrame,
} from "./binary";
import type { FileDropEvent, OpenDjClient } from "./client";

const ARTISTS = [
  "Amelie Lens",
  "Bicep",
  "Charlotte de Witte",
  "Dixon",
  "Four Tet",
  "Fred again..",
  "Jamie xx",
  "Maceo Plex",
  "Nina Kraviz",
  "Overmono",
  "Peggy Gou",
  "RUFUS DU SOL",
  "Solomun",
  "Tale Of Us",
  "Stephan Bodzin",
  "Ben Bohmer",
  "Klangkuenstler",
  "I Hate Models",
  "Ki/Ki",
  "Floating Points",
] as const;

const TITLES = [
  "Subterranean Pulse",
  "Neon Horizon",
  "Acid Cathedral",
  "Midnight Telemetry",
  "Velvet Kick",
  "Warehouse Echo",
  "Solaris Drift",
  "Analog Mirage",
  "Kinetic Shift",
  "Concrete Bloom",
  "Monolith Groove",
  "Hyperion Lights",
  "Nocturne 909",
  "Resonance Field",
  "Phase Locked",
  "Deep Current",
  "Polaris Dub",
  "Chrome Signal",
  "Afterhours Tape",
  "Orbital Bassline",
] as const;

const ALBUMS = [
  "Club Cuts Vol. 1",
  "Berlin Sessions",
  "Late Night Transmission",
  "Warehouse Tools",
  "Parallel Frequencies",
  "Subsonic Archive",
  "Mainroom Chronicles",
  "Modular Sketches",
] as const;

const GENRES = [
  "Techno",
  "Melodic Techno",
  "House",
  "Deep House",
  "Progressive House",
  "Acid Techno",
  "Drum & Bass",
  "Breaks",
] as const;

const LABELS = [
  "Drumcode",
  "Afterlife",
  "Ninja Tune",
  "Innervisions",
  "Kompakt",
  "XL Recordings",
  "Anjunadeep",
  "KNTXT",
] as const;

const KEY_PAIRS: readonly (readonly [string, string])[] = [
  ["1A", "Abm"],
  ["2A", "Ebm"],
  ["3A", "Bbm"],
  ["4A", "Fm"],
  ["5A", "Cm"],
  ["6A", "Gm"],
  ["7A", "Dm"],
  ["8A", "Am"],
  ["9A", "Em"],
  ["10A", "Bm"],
  ["11A", "F#m"],
  ["12A", "Dbm"],
  ["8B", "C"],
  ["9B", "G"],
  ["10B", "D"],
  ["11B", "A"],
];

const FORMATS: readonly TrackFileFormatDto[] = ["flac", "wav", "aiff", "mp_3", "m_4a_aac"];

interface SimulatedDeckState {
  trackId: number | null;
  samplePos: number;
  durationFrames: number;
  sampleRateHz: number;
  originalBpmX100: number;
  playbackRate: number;
  cuePointFrame: number;
  playing: boolean;
  loopActive: boolean;
  loopInMs: number | null;
  loopOutMs: number | null;
  keyLock: boolean;
  reverse: boolean;
  quantizeEnabled: boolean;
  quantizeResolution: QuantizeResolutionDto;
  eqLow: number;
  eqMid: number;
  eqHigh: number;
  fader: number;
}

interface InternalPlaylist {
  id: number;
  parentId: number | null;
  name: string;
  isFolder: boolean;
  sortOrder: number;
  trackIds: number[];
}

function createBeatGrid(bpm: number, durationMs: number): BeatGridDto {
  const stepMs = 60_000 / bpm;
  const bpmX100 = Math.round(bpm * 100);
  const entries: BeatEntryDto[] = [];
  let idx = 0;
  for (let t = 0; t <= durationMs; t += stepMs) {
    const timeMs = Math.floor(t);
    const timeUs = Math.min(999, Math.round((t - timeMs) * 1000));
    entries.push({
      beat_num: (idx % 4) + 1,
      bpm_x100: bpmX100,
      time_ms: timeMs,
      time_us: timeUs,
    });
    idx += 1;
  }
  return {
    mode: "normal",
    beat_adjust_offset: 0,
    beat_num_offset: 0,
    entries,
  };
}

function buildSyntheticWaveformBuffer(track: TrackDto): ArrayBuffer {
  const detailedFps = 150;
  const sampleRateHz = track.sample_rate_hz;
  const durationMs = track.duration_ms;
  // Cap synthetic detailed columns to ~45s worth for snappy memory in preview while still covering real track length proportionally.
  const totalCols = Math.max(900, Math.min(12_000, Math.ceil((durationMs / 1000) * detailedFps)));
  const bpm = track.bpm ?? 128;
  const colsPerBeat = (60 / bpm) * detailedFps;
  const seed = track.id * 17.31;

  const pwv7 = new Uint8Array(totalCols * 3);
  const pwv5 = new Uint8Array(totalCols * 2);
  const pwv3 = new Uint8Array(totalCols);

  for (let i = 0; i < totalCols; i += 1) {
    const posNorm = i / totalCols;
    const beatPhase = (i % colsPerBeat) / colsPerBeat;
    const phraseIndex = Math.floor(i / (colsPerBeat * 16));
    const isBreakdown = phraseIndex % 4 === 2;
    const introFade = Math.min(1, posNorm * 14);
    const outroFade = Math.min(1, (1 - posNorm) * 14);
    const env = introFade * outroFade;

    const kick = isBreakdown ? 0.15 : Math.exp(-beatPhase * 9.5);
    const bass = (0.45 + 0.35 * Math.sin(i * 0.045 + seed)) * (isBreakdown ? 0.3 : 1.0);
    const low = Math.min(127, Math.round((0.18 + kick * 0.62 + bass * 0.28) * 127 * env));

    const offbeat = Math.exp(-Math.abs(beatPhase - 0.5) * 14);
    const melody = 0.5 + 0.5 * Math.sin(i * 0.017 + seed * 1.7);
    const mid = Math.min(127, Math.round((0.16 + melody * 0.45 + offbeat * 0.35) * 116 * env));

    const hat = Math.exp(-((beatPhase * 2) % 1) * 16);
    const shimmer = 0.5 + 0.5 * Math.cos(i * 0.11 + seed * 2.3);
    const high = Math.min(127, Math.round((0.08 + hat * 0.48 + shimmer * 0.25) * 108 * env));

    pwv7[i * 3] = low;
    pwv7[i * 3 + 1] = mid;
    pwv7[i * 3 + 2] = high;

    const height31 = Math.min(31, Math.round((Math.max(low, mid, high) / 127) * 31));
    const r3 = Math.min(7, Math.round((low / 127) * 7));
    const g3 = Math.min(7, Math.round((mid / 127) * 7));
    const b3 = Math.min(7, Math.round((high / 127) * 7));
    const word = ((r3 & 7) << 13) | ((g3 & 7) << 10) | ((b3 & 7) << 7) | ((height31 & 31) << 2);
    pwv5[i * 2] = word & 0xff;
    pwv5[i * 2 + 1] = (word >>> 8) & 0xff;

    const whiteness7 = Math.min(7, Math.round((high / 127) * 7));
    pwv3[i] = ((whiteness7 & 7) << 5) | (height31 & 31);
  }

  const overviewCols = 1200;
  const pwv6 = new Uint8Array(overviewCols * 3);
  const pwv4 = new Int8Array(overviewCols * 6);
  for (let c = 0; c < overviewCols; c += 1) {
    const start = Math.floor((c * totalCols) / overviewCols);
    const end = Math.max(start + 1, Math.floor(((c + 1) * totalCols) / overviewCols));
    let maxLow = 0;
    let maxMid = 0;
    let maxHigh = 0;
    for (let j = start; j < end && j < totalCols; j += 1) {
      maxLow = Math.max(maxLow, pwv7[j * 3] ?? 0);
      maxMid = Math.max(maxMid, pwv7[j * 3 + 1] ?? 0);
      maxHigh = Math.max(maxHigh, pwv7[j * 3 + 2] ?? 0);
    }
    pwv6[c * 3] = maxLow;
    pwv6[c * 3 + 1] = maxMid;
    pwv6[c * 3 + 2] = maxHigh;

    const peak = Math.min(127, Math.max(maxLow, maxMid, maxHigh));
    pwv4[c * 6] = peak;
    pwv4[c * 6 + 1] = -Math.min(127, Math.round(peak * 0.92));
    pwv4[c * 6 + 2] = Math.min(127, Math.round(maxLow * 0.9));
    pwv4[c * 6 + 3] = maxLow;
    pwv4[c * 6 + 4] = maxMid;
    pwv4[c * 6 + 5] = maxHigh;
  }

  const pwavCols = 400;
  const pwav = new Uint8Array(pwavCols);
  for (let c = 0; c < pwavCols; c += 1) {
    const srcIdx = Math.min(totalCols - 1, Math.floor((c * totalCols) / pwavCols));
    pwav[c] = pwv3[srcIdx] ?? 0;
  }

  return encodeOdjwFrame({
    sampleRateHz,
    durationMs,
    pwvc: [104, 100, 96],
    detailedFps,
    pwv3,
    pwv5,
    pwv6,
    pwv7,
    pwv4,
    pwav,
  });
}

function createInitialSimDeck(): SimulatedDeckState {
  return {
    trackId: null,
    samplePos: 0,
    durationFrames: 0,
    sampleRateHz: 44_100,
    originalBpmX100: 12_800,
    playbackRate: 1.0,
    cuePointFrame: 0,
    playing: false,
    loopActive: false,
    loopInMs: null,
    loopOutMs: null,
    keyLock: true,
    reverse: false,
    quantizeEnabled: true,
    quantizeResolution: "quarter",
    eqLow: 0,
    eqMid: 0,
    eqHigh: 0,
    fader: 1.0,
  };
}

/**
 * Browser-preview & Playwright E2E adapter activated ONLY when `window.__TAURI_INTERNALS__` is absent.
 * Uses the exact same `ODJW` & 152-byte binary telemetry wire codecs as live Rust Tauri IPC.
 */
export class PreviewBackendAdapter implements OpenDjClient {
  readonly isNativeTauri = false;

  private readonly tracks: TrackDto[] = [];
  private readonly beatGrids = new Map<number, BeatGridDto>();
  private readonly cues = new Map<number, CueRecordDto[]>();
  private readonly waveformCache = new Map<number, ArrayBuffer>();
  private readonly playlists: InternalPlaylist[] = [];
  private nextCueId = 1000;
  private nextPlaylistId = 100;
  private nextTrackId = 2000;

  private readonly decks: Record<DeckIdDto, SimulatedDeckState> = {
    A: createInitialSimDeck(),
    B: createInitialSimDeck(),
  };
  private crossfader = 0;
  private masterGainDb = 0;
  private telemetryTimer: ReturnType<typeof setInterval> | null = null;
  private lastTickMs = performance.now();
  private analysisListeners = new Set<(event: AnalysisProgressEvent) => void>();
  private fileDropListeners = new Set<(event: FileDropEvent) => void>();
  private analysisCancelled = false;

  constructor() {
    this.seedLibrary();
  }

  private seedLibrary(): void {
    const totalTracks = 1250;
    for (let i = 0; i < totalTracks; i += 1) {
      const id = i + 1;
      const artist = ARTISTS[i % ARTISTS.length] ?? "OpenDJ";
      const baseTitle = TITLES[Math.floor(i / ARTISTS.length) % TITLES.length] ?? "Track";
      const remixNum = Math.floor(i / (ARTISTS.length * TITLES.length));
      const title = remixNum === 0 ? baseTitle : `${baseTitle} (Dub ${String(remixNum + 1)})`;
      const album = ALBUMS[i % ALBUMS.length] ?? "Sessions";
      const genre = GENRES[i % GENRES.length] ?? "Techno";
      const label = LABELS[i % LABELS.length] ?? "OpenDJ Records";
      const keyPair = KEY_PAIRS[i % KEY_PAIRS.length] ?? (["8A", "Am"] as const);
      const bpm = Number((122 + (i % 19) * 0.75 + ((i * 7) % 10) * 0.05).toFixed(2));
      const durationMs = (240 + (i % 180)) * 1000;
      const format = FORMATS[i % FORMATS.length] ?? "flac";
      const lufs = Number((-10.4 + (i % 9) * 0.45).toFixed(1));

      this.tracks.push({
        id,
        uuid: `00000000-0000-4000-8000-${String(id).padStart(12, "0")}`,
        file_path: `/Music/OpenDJ/${artist}/${title}.${format === "mp_3" ? "mp3" : format}`,
        file_format: format,
        file_size_bytes: 38_000_000 + (i % 25) * 1_500_000,
        title,
        artist,
        album,
        genre,
        label,
        comment: i % 3 === 0 ? "Peak-time club tool" : null,
        year: 2021 + (i % 5),
        duration_ms: durationMs,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: format === "mp_3" ? 320 : 1411,
        bpm,
        bpm_x100: Math.round(bpm * 100),
        key_camelot: keyPair[0],
        key_classic: keyPair[1],
        rating: (i % 5) + 1,
        color_id: (i % 8) + 1,
        play_count: i % 24,
        date_added: `2026-0${String((i % 9) + 1)}-${String((i % 28) + 1).padStart(2, "0")}`,
        lufs,
        auto_gain_db: Number((-8.5 - lufs).toFixed(2)),
        artwork_id: null,
        analyzed: true,
        disable_quantize: false,
      });

      if (i < 12) {
        this.beatGrids.set(id, createBeatGrid(bpm, durationMs));
        const beatMs = Math.round(60_000 / bpm);
        const green = REKORDBOX_MEMORY_PALETTE[4];
        const red = REKORDBOX_MEMORY_PALETTE[1];
        const orange = REKORDBOX_MEMORY_PALETTE[2];
        const blue = REKORDBOX_MEMORY_PALETTE[6];
        this.cues.set(id, [
          {
            id: this.nextCueId++,
            track_id: id,
            slot: { kind: "hot", index: 0 },
            is_active_loop: false,
            in_time_ms: beatMs * 8,
            in_time_us: 0,
            out_time_ms: null,
            out_time_us: 0,
            color:
              green !== undefined
                ? { color_id: 0, color_table_index: 22, r: green.r, g: green.g, b: green.b }
                : null,
            comment: "Intro Kick",
            loop_fraction: null,
          },
          {
            id: this.nextCueId++,
            track_id: id,
            slot: { kind: "hot", index: 1 },
            is_active_loop: false,
            in_time_ms: beatMs * 32,
            in_time_us: 0,
            out_time_ms: null,
            out_time_us: 0,
            color:
              red !== undefined
                ? { color_id: 0, color_table_index: 1, r: red.r, g: red.g, b: red.b }
                : null,
            comment: "Main Drop",
            loop_fraction: null,
          },
          {
            id: this.nextCueId++,
            track_id: id,
            slot: { kind: "hot", index: 2 },
            is_active_loop: false,
            in_time_ms: beatMs * 64,
            in_time_us: 0,
            out_time_ms: null,
            out_time_us: 0,
            color:
              blue !== undefined
                ? { color_id: 0, color_table_index: 26, r: blue.r, g: blue.g, b: blue.b }
                : null,
            comment: "Break",
            loop_fraction: null,
          },
          {
            id: this.nextCueId++,
            track_id: id,
            slot: { kind: "memory" },
            is_active_loop: true,
            in_time_ms: beatMs * 96,
            in_time_us: 0,
            out_time_ms: beatMs * 112,
            out_time_us: 0,
            color:
              orange !== undefined
                ? {
                    color_id: orange.colorId,
                    color_table_index: null,
                    r: orange.r,
                    g: orange.g,
                    b: orange.b,
                  }
                : null,
            comment: "Outro Active Loop",
            loop_fraction: { numerator: 16, denominator: 1 },
          },
        ]);
      }
    }

    this.playlists.push(
      { id: 1, parentId: null, name: "Club Sets", isFolder: true, sortOrder: 0, trackIds: [] },
      {
        id: 2,
        parentId: 1,
        name: "Warmup Grooves",
        isFolder: false,
        sortOrder: 0,
        trackIds: Array.from({ length: 28 }, (_, i) => i + 1),
      },
      {
        id: 3,
        parentId: 1,
        name: "Peak Time Techno",
        isFolder: false,
        sortOrder: 1,
        trackIds: Array.from({ length: 42 }, (_, i) => i + 10),
      },
      {
        id: 4,
        parentId: null,
        name: "Festival Vault (1,250)",
        isFolder: false,
        sortOrder: 1,
        trackIds: Array.from({ length: 1250 }, (_, i) => i + 1),
      },
    );
  }

  private ensureTrackArtifacts(track: TrackDto): { grid: BeatGridDto; cues: CueRecordDto[] } {
    let grid = this.beatGrids.get(track.id);
    if (grid === undefined) {
      grid = createBeatGrid(track.bpm ?? 128, track.duration_ms);
      this.beatGrids.set(track.id, grid);
    }
    let cues = this.cues.get(track.id);
    if (cues === undefined) {
      cues = [];
      this.cues.set(track.id, cues);
    }
    return { grid, cues };
  }

  private buildPlaylistTree(parentId: number | null): PlaylistDto[] {
    return this.playlists
      .filter((p) => p.parentId === parentId)
      .sort((a, b) => a.sortOrder - b.sortOrder)
      .map((p) => {
        const children = p.isFolder ? this.buildPlaylistTree(p.id) : [];
        const trackCount = p.isFolder
          ? children.reduce((acc, c) => acc + c.track_count, 0)
          : p.trackIds.length;
        return {
          id: p.id,
          parent_id: p.parentId,
          name: p.name,
          is_folder: p.isFolder,
          sort_order: p.sortOrder,
          track_count: trackCount,
          children,
        };
      });
  }

  private deckToTelemetry(deck: SimulatedDeckState): DeckTelemetryFrame {
    if (deck.trackId === null) {
      return createEmptyDeckTelemetry();
    }
    const effectiveBpmX100 = Math.round(deck.originalBpmX100 * deck.playbackRate);
    const beatPhase =
      deck.sampleRateHz > 0
        ? ((deck.samplePos / deck.sampleRateHz) * (effectiveBpmX100 / 6000)) % 1
        : 0;
    const eqEnergy =
      Math.max(0, 1 + deck.eqLow / 60) * 0.45 +
      Math.max(0, 1 + deck.eqMid / 60) * 0.35 +
      Math.max(0, 1 + deck.eqHigh / 60) * 0.2;
    const pulse = deck.playing
      ? (0.35 + 0.55 * Math.exp(-beatPhase * 6)) * deck.fader * eqEnergy
      : 0;
    return {
      samplePos: deck.samplePos,
      durationFrames: deck.durationFrames,
      playbackRate: deck.playbackRate,
      cuePointFrame: deck.cuePointFrame,
      sampleRateHz: deck.sampleRateHz,
      effectiveBpmX100,
      originalBpmX100: deck.originalBpmX100,
      activeLoopInMs: deck.loopInMs,
      activeLoopOutMs: deck.loopOutMs,
      vuLeft: Math.min(1, pulse),
      vuRight: Math.min(1, pulse * 0.94),
      playing: deck.playing,
      loopActive: deck.loopActive,
      trackLoaded: true,
      keyLock: deck.keyLock,
      reverse: deck.reverse,
      quantizeEnabled: deck.quantizeEnabled,
    };
  }

  private advanceSimulation(nowMs: number): TelemetryFrame {
    const dtSec = Math.max(0, Math.min(0.1, (nowMs - this.lastTickMs) / 1000));
    this.lastTickMs = nowMs;

    for (const deck of [this.decks.A, this.decks.B]) {
      if (deck.trackId === null || !deck.playing) {
        continue;
      }
      const deltaFrames = dtSec * deck.sampleRateHz * deck.playbackRate;
      deck.samplePos += deck.reverse ? -deltaFrames : deltaFrames;

      if (deck.loopActive && deck.loopInMs !== null && deck.loopOutMs !== null) {
        const inFrame = (deck.loopInMs / 1000) * deck.sampleRateHz;
        const outFrame = (deck.loopOutMs / 1000) * deck.sampleRateHz;
        if (deck.samplePos >= outFrame && outFrame > inFrame) {
          deck.samplePos = inFrame + ((deck.samplePos - outFrame) % (outFrame - inFrame));
        }
      }

      if (deck.samplePos >= deck.durationFrames) {
        deck.samplePos = deck.durationFrames;
        deck.playing = false;
      } else if (deck.samplePos < 0) {
        deck.samplePos = 0;
      }
    }

    const deckATel = this.deckToTelemetry(this.decks.A);
    const deckBTel = this.deckToTelemetry(this.decks.B);
    const gainA = Math.min(1, 1 - Math.max(0, this.crossfader));
    const gainB = Math.min(1, 1 + Math.min(0, this.crossfader));
    const masterLin = this.masterGainDb <= -60 ? 0 : 10 ** (this.masterGainDb / 20);
    const masterL = Math.min(1, (deckATel.vuLeft * gainA + deckBTel.vuLeft * gainB) * masterLin);
    const masterR = Math.min(1, (deckATel.vuRight * gainA + deckBTel.vuRight * gainB) * masterLin);

    const raw = encodeTelemetryFrame({
      hostTimestampNs: BigInt(Math.round(nowMs * 1_000_000)),
      outputSampleRateHz: 48_000,
      crossfader: this.crossfader,
      masterVuLeft: masterL,
      masterVuRight: masterR,
      deckA: deckATel,
      deckB: deckBTel,
    });
    return parseTelemetryFrame(raw, nowMs);
  }

  listTracks(query: TrackQueryDto): Promise<TrackPageDto> {
    const search = query.search?.trim().toLowerCase() ?? "";
    let filtered = this.tracks.filter((track) => {
      if (search.length > 0) {
        const haystack = [
          track.title,
          track.artist,
          track.album ?? "",
          track.genre ?? "",
          track.label ?? "",
          track.key_camelot ?? "",
          track.key_classic ?? "",
          track.comment ?? "",
        ]
          .join(" ")
          .toLowerCase();
        if (!haystack.includes(search)) {
          return false;
        }
      }
      if (query.genre !== null && track.genre?.toLowerCase() !== query.genre.toLowerCase()) {
        return false;
      }
      if (query.min_rating !== null && track.rating < query.min_rating) {
        return false;
      }
      if (query.min_bpm_x100 !== null && (track.bpm_x100 ?? 0) < query.min_bpm_x100) {
        return false;
      }
      if (query.max_bpm_x100 !== null && (track.bpm_x100 ?? 0) > query.max_bpm_x100) {
        return false;
      }
      if (query.only_unanalyzed && track.analyzed) {
        return false;
      }
      return true;
    });

    const sortSpecs =
      query.sort.length > 0
        ? query.sort
        : [
            { column: "artist" as const, direction: "asc" as const },
            { column: "title" as const, direction: "asc" as const },
          ];

    filtered = [...filtered].sort((a, b) => {
      for (const spec of sortSpecs) {
        const dir = spec.direction === "asc" ? 1 : -1;
        let cmp = 0;
        switch (spec.column) {
          case "id":
            cmp = a.id - b.id;
            break;
          case "title":
            cmp = a.title.localeCompare(b.title);
            break;
          case "artist":
            cmp = a.artist.localeCompare(b.artist);
            break;
          case "album":
            cmp = (a.album ?? "").localeCompare(b.album ?? "");
            break;
          case "genre":
            cmp = (a.genre ?? "").localeCompare(b.genre ?? "");
            break;
          case "label":
            cmp = (a.label ?? "").localeCompare(b.label ?? "");
            break;
          case "bpm":
            cmp = (a.bpm_x100 ?? 0) - (b.bpm_x100 ?? 0);
            break;
          case "key":
            cmp = (a.key_camelot ?? "").localeCompare(b.key_camelot ?? "");
            break;
          case "duration":
            cmp = a.duration_ms - b.duration_ms;
            break;
          case "rating":
            cmp = a.rating - b.rating;
            break;
          case "play_count":
            cmp = a.play_count - b.play_count;
            break;
          case "year":
            cmp = (a.year ?? 0) - (b.year ?? 0);
            break;
          case "date_added":
          case "created_at":
          case "updated_at":
            cmp = (a.date_added ?? "").localeCompare(b.date_added ?? "");
            break;
          case "file_path":
            cmp = a.file_path.localeCompare(b.file_path);
            break;
        }
        if (cmp !== 0) {
          return cmp * dir;
        }
      }
      return a.id - b.id;
    });

    const totalCount = filtered.length;
    const slice = filtered.slice(query.offset, query.offset + query.limit);
    return Promise.resolve({
      tracks: slice,
      total_count: totalCount,
      offset: query.offset,
      limit: query.limit,
    });
  }

  getTrackDetail(trackId: number): Promise<TrackDetailDto> {
    const track = this.tracks.find((t) => t.id === trackId);
    if (track === undefined) {
      return Promise.reject(new Error(`Track ${String(trackId)} not found`));
    }
    const { grid, cues } = this.ensureTrackArtifacts(track);
    return Promise.resolve({
      track,
      beat_grid: grid,
      cues: [...cues],
    });
  }

  listPlaylists(): Promise<PlaylistDto[]> {
    return Promise.resolve(this.buildPlaylistTree(null));
  }

  getPlaylistTracks(playlistId: number): Promise<PlaylistTrackDto[]> {
    const playlist = this.playlists.find((p) => p.id === playlistId);
    if (playlist === undefined) {
      return Promise.resolve([]);
    }
    const rows: PlaylistTrackDto[] = [];
    for (let i = 0; i < playlist.trackIds.length; i += 1) {
      const tid = playlist.trackIds[i];
      const track = this.tracks.find((t) => t.id === tid);
      if (track !== undefined) {
        rows.push({
          position: i,
          track,
          added_at: 1_735_000_000 + i,
        });
      }
    }
    return Promise.resolve(rows);
  }

  createPlaylist(parentId: number | null, name: string, isFolder: boolean): Promise<number> {
    const trimmed = name.trim();
    if (trimmed.length === 0) {
      return Promise.reject(new Error("Playlist name must not be empty"));
    }
    const id = this.nextPlaylistId++;
    this.playlists.push({
      id,
      parentId,
      name: trimmed,
      isFolder,
      sortOrder: this.playlists.filter((p) => p.parentId === parentId).length,
      trackIds: [],
    });
    return Promise.resolve(id);
  }

  deletePlaylist(playlistId: number): Promise<boolean> {
    const toRemove = new Set<number>([playlistId]);
    let expanded = true;
    while (expanded) {
      expanded = false;
      for (const pl of this.playlists) {
        if (pl.parentId !== null && toRemove.has(pl.parentId) && !toRemove.has(pl.id)) {
          toRemove.add(pl.id);
          expanded = true;
        }
      }
    }
    const before = this.playlists.length;
    for (let i = this.playlists.length - 1; i >= 0; i -= 1) {
      const item = this.playlists[i];
      if (item !== undefined && toRemove.has(item.id)) {
        this.playlists.splice(i, 1);
      }
    }
    return Promise.resolve(this.playlists.length < before);
  }

  addTracksToPlaylist(playlistId: number, trackIds: number[]): Promise<number> {
    const playlist = this.playlists.find((p) => p.id === playlistId && !p.isFolder);
    if (playlist === undefined) {
      return Promise.reject(new Error("Target playlist not found"));
    }
    let added = 0;
    for (const id of trackIds) {
      if (!playlist.trackIds.includes(id)) {
        playlist.trackIds.push(id);
        added += 1;
      }
    }
    return Promise.resolve(added);
  }

  removeTrackFromPlaylist(playlistId: number, trackId: number): Promise<number> {
    const playlist = this.playlists.find((p) => p.id === playlistId);
    if (playlist === undefined) {
      return Promise.resolve(0);
    }
    const before = playlist.trackIds.length;
    playlist.trackIds = playlist.trackIds.filter((id) => id !== trackId);
    return Promise.resolve(before - playlist.trackIds.length);
  }

  importPaths(paths: string[]): Promise<FolderImportStartDto> {
    const label =
      paths.length === 1 ? (paths[0] ?? "Selected Item") : `${String(paths.length)} items`;
    return this.importFolder(label);
  }

  importFolder(path: string): Promise<FolderImportStartDto> {
    this.analysisCancelled = false;
    const total = 4;
    const emit = (ev: AnalysisProgressEvent): void => {
      for (const listener of this.analysisListeners) {
        listener(ev);
      }
    };
    emit({
      status: "scanning",
      completed: 0,
      total,
      succeeded: 0,
      failed: 0,
      current_file: path,
      message: "Scanning audio files...",
    });

    let step = 0;
    const interval = setInterval(() => {
      if (this.analysisCancelled) {
        clearInterval(interval);
        emit({
          status: "cancelled",
          completed: step,
          total,
          succeeded: step,
          failed: 0,
          current_file: null,
          message: "Analysis cancelled by user.",
        });
        return;
      }
      step += 1;
      const newId = this.nextTrackId++;
      this.tracks.unshift({
        id: newId,
        uuid: `00000000-0000-4000-9000-${String(newId).padStart(12, "0")}`,
        file_path: `${path}/Imported_Track_${String(step)}.flac`,
        file_format: "flac",
        file_size_bytes: 42_000_000,
        title: `Imported Promo ${String(step)}`,
        artist: "Studio Import",
        album: "New Arrivals",
        genre: "Techno",
        label: "White Label",
        comment: "Imported in preview",
        year: 2026,
        duration_ms: 312_000,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: 1411,
        bpm: 130.0,
        bpm_x100: 13_000,
        key_camelot: "8A",
        key_classic: "Am",
        rating: 4,
        color_id: 5,
        play_count: 0,
        date_added: "2026-12-15",
        lufs: -8.2,
        auto_gain_db: -0.3,
        artwork_id: null,
        analyzed: true,
        disable_quantize: false,
      });

      if (step >= total) {
        clearInterval(interval);
        emit({
          status: "completed",
          completed: total,
          total,
          succeeded: total,
          failed: 0,
          current_file: null,
          message: `Analyzed ${String(total)} tracks cleanly.`,
        });
      } else {
        emit({
          status: "analyzing",
          completed: step,
          total,
          succeeded: step,
          failed: 0,
          current_file: `Imported_Track_${String(step)}.flac`,
          message: null,
        });
      }
    }, 30);

    return Promise.resolve({
      path,
      queued_new: total,
      queued_modified: 0,
      skipped_unchanged: 0,
      ignored_files: 0,
    });
  }

  cancelAnalysis(): Promise<boolean> {
    this.analysisCancelled = true;
    return Promise.resolve(true);
  }

  importRekordboxXml(): Promise<ImportSummaryDto> {
    return Promise.resolve({
      tracks_imported: 12,
      tracks_updated: 3,
      beat_grids_imported: 15,
      cues_imported: 48,
      folders_created: 1,
      playlists_created: 2,
      playlist_entries_linked: 15,
      skipped_playlist_refs: 0,
    });
  }

  getTrackWaveforms(trackId: number): Promise<ParsedWaveformFrame> {
    const track = this.tracks.find((t) => t.id === trackId);
    if (track === undefined) {
      return Promise.reject(new Error(`Track ${String(trackId)} not found`));
    }
    let buf = this.waveformCache.get(trackId);
    if (buf === undefined) {
      buf = buildSyntheticWaveformBuffer(track);
      this.waveformCache.set(trackId, buf);
    }
    return Promise.resolve(parseOdjwFrame(buf));
  }

  loadDeck(deckId: DeckIdDto, trackId: number): Promise<LoadedDeckInfoDto> {
    const track = this.tracks.find((t) => t.id === trackId);
    if (track === undefined) {
      return Promise.reject(new Error(`Track ${String(trackId)} not found`));
    }
    this.ensureTrackArtifacts(track);
    const durationFrames = Math.round((track.duration_ms / 1000) * track.sample_rate_hz);
    const deck = this.decks[deckId];
    deck.trackId = track.id;
    deck.samplePos = 0;
    deck.durationFrames = durationFrames;
    deck.sampleRateHz = track.sample_rate_hz;
    deck.originalBpmX100 = track.bpm_x100 ?? 12_800;
    deck.playbackRate = 1.0;
    deck.cuePointFrame = 0;
    deck.playing = false;
    deck.loopActive = false;
    deck.loopInMs = null;
    deck.loopOutMs = null;

    return Promise.resolve({
      deck: deckId,
      track_id: track.id,
      track_uuid: track.uuid,
      duration_frames: durationFrames,
      sample_rate_hz: track.sample_rate_hz,
      auto_cue_frame: 0,
      original_bpm_x100: deck.originalBpmX100,
    });
  }

  deckPlayPause(deckId: DeckIdDto): Promise<void> {
    const deck = this.decks[deckId];
    if (deck.trackId !== null) {
      deck.playing = !deck.playing;
    }
    return Promise.resolve();
  }

  deckCue(deckId: DeckIdDto, pressed: boolean): Promise<void> {
    const deck = this.decks[deckId];
    if (deck.trackId === null) {
      return Promise.resolve();
    }
    if (pressed) {
      if (!deck.playing) {
        deck.cuePointFrame = deck.samplePos;
        deck.playing = true;
      } else {
        deck.samplePos = deck.cuePointFrame;
        deck.playing = false;
      }
    } else if (deck.playing) {
      deck.samplePos = deck.cuePointFrame;
      deck.playing = false;
    }
    return Promise.resolve();
  }

  deckSeek(deckId: DeckIdDto, frame: number): Promise<void> {
    const deck = this.decks[deckId];
    deck.samplePos = Math.max(0, Math.min(deck.durationFrames, frame));
    return Promise.resolve();
  }

  deckSetPitch(deckId: DeckIdDto, rate: number): Promise<void> {
    const deck = this.decks[deckId];
    deck.playbackRate = Math.max(0.5, Math.min(2.0, rate));
    return Promise.resolve();
  }

  deckSetKeyLock(deckId: DeckIdDto, enabled: boolean): Promise<void> {
    this.decks[deckId].keyLock = enabled;
    return Promise.resolve();
  }

  deckSync(deckId: DeckIdDto): Promise<void> {
    const follower = this.decks[deckId];
    const leader = this.decks[deckId === "A" ? "B" : "A"];
    if (follower.originalBpmX100 > 0 && leader.originalBpmX100 > 0 && leader.trackId !== null) {
      const targetBpm = leader.originalBpmX100 * leader.playbackRate;
      follower.playbackRate = Math.max(0.5, Math.min(2.0, targetBpm / follower.originalBpmX100));
    }
    return Promise.resolve();
  }

  deckBeatJump(deckId: DeckIdDto, beats: number): Promise<void> {
    const deck = this.decks[deckId];
    if (deck.originalBpmX100 <= 0) {
      return Promise.resolve();
    }
    const framesPerBeat = (60 / (deck.originalBpmX100 / 100)) * deck.sampleRateHz;
    deck.samplePos = Math.max(
      0,
      Math.min(deck.durationFrames, deck.samplePos + beats * framesPerBeat),
    );
    return Promise.resolve();
  }

  deckTriggerHotCue(deckId: DeckIdDto, slot: number): Promise<void> {
    const deck = this.decks[deckId];
    if (deck.trackId === null) {
      return Promise.resolve();
    }
    const trackCues = this.cues.get(deck.trackId) ?? [];
    const found = trackCues.find((c) => c.slot.kind === "hot" && c.slot.index === slot);
    if (found !== undefined) {
      deck.samplePos = Math.round((found.in_time_ms / 1000) * deck.sampleRateHz);
      if (found.out_time_ms !== null) {
        deck.loopActive = true;
        deck.loopInMs = found.in_time_ms;
        deck.loopOutMs = found.out_time_ms;
      }
      deck.playing = true;
    } else {
      return this.deckSetHotCue(deckId, slot);
    }
    return Promise.resolve();
  }

  deckSetHotCue(deckId: DeckIdDto, slot: number): Promise<void> {
    const deck = this.decks[deckId];
    if (deck.trackId === null) {
      return Promise.resolve();
    }
    const inMs = Math.round((deck.samplePos / Math.max(1, deck.sampleRateHz)) * 1000);
    const palette = REKORDBOX_MEMORY_PALETTE[slot % REKORDBOX_MEMORY_PALETTE.length];
    const existing = this.cues.get(deck.trackId) ?? [];
    const filtered = existing.filter((c) => !(c.slot.kind === "hot" && c.slot.index === slot));
    filtered.push({
      id: this.nextCueId++,
      track_id: deck.trackId,
      slot: { kind: "hot", index: slot },
      is_active_loop: false,
      in_time_ms: inMs,
      in_time_us: 0,
      out_time_ms: null,
      out_time_us: 0,
      color:
        palette !== undefined
          ? { color_id: 0, color_table_index: 22, r: palette.r, g: palette.g, b: palette.b }
          : null,
      comment: `Cue ${String.fromCharCode(65 + slot)}`,
      loop_fraction: null,
    });
    this.cues.set(deck.trackId, filtered);
    return Promise.resolve();
  }

  deckDeleteHotCue(deckId: DeckIdDto, slot: number): Promise<void> {
    const deck = this.decks[deckId];
    if (deck.trackId === null) {
      return Promise.resolve();
    }
    const existing = this.cues.get(deck.trackId) ?? [];
    this.cues.set(
      deck.trackId,
      existing.filter((c) => !(c.slot.kind === "hot" && c.slot.index === slot)),
    );
    return Promise.resolve();
  }

  deckSetBeatLoop(deckId: DeckIdDto, numerator: number, denominator: number): Promise<void> {
    const deck = this.decks[deckId];
    if (deck.trackId === null || denominator <= 0) {
      return Promise.resolve();
    }
    const bpm = Math.max(20, deck.originalBpmX100 / 100);
    const beatMs = 60_000 / bpm;
    const inMs = Math.round((deck.samplePos / Math.max(1, deck.sampleRateHz)) * 1000);
    const lengthMs = Math.max(40, Math.round(beatMs * (numerator / denominator)));
    deck.loopActive = true;
    deck.loopInMs = inMs;
    deck.loopOutMs = inMs + lengthMs;
    return Promise.resolve();
  }

  deckExitLoop(deckId: DeckIdDto): Promise<void> {
    const deck = this.decks[deckId];
    deck.loopActive = false;
    deck.loopInMs = null;
    deck.loopOutMs = null;
    return Promise.resolve();
  }

  deckSetQuantize(
    deckId: DeckIdDto,
    enabled: boolean,
    resolution: QuantizeResolutionDto,
  ): Promise<void> {
    const deck = this.decks[deckId];
    deck.quantizeEnabled = enabled;
    deck.quantizeResolution = resolution;
    return Promise.resolve();
  }

  mixerSetEq(deckId: DeckIdDto, low: number, mid: number, high: number): Promise<void> {
    const deck = this.decks[deckId];
    deck.eqLow = low;
    deck.eqMid = mid;
    deck.eqHigh = high;
    return Promise.resolve();
  }

  mixerSetFader(deckId: DeckIdDto, value: number): Promise<void> {
    this.decks[deckId].fader = Math.max(0, Math.min(1, value));
    return Promise.resolve();
  }

  mixerSetCrossfader(value: number): Promise<void> {
    this.crossfader = Math.max(-1, Math.min(1, value));
    return Promise.resolve();
  }

  mixerSetMaster(value: number): Promise<void> {
    this.masterGainDb = value;
    return Promise.resolve();
  }

  getTelemetrySnapshot(): Promise<TelemetryFrame> {
    return Promise.resolve(this.advanceSimulation(performance.now()));
  }

  subscribePlayhead(onFrame: (frame: TelemetryFrame) => void): Promise<() => void> {
    if (this.telemetryTimer !== null) {
      clearInterval(this.telemetryTimer);
    }
    this.lastTickMs = performance.now();
    this.telemetryTimer = setInterval(() => {
      onFrame(this.advanceSimulation(performance.now()));
    }, 16);

    return Promise.resolve(() => {
      if (this.telemetryTimer !== null) {
        clearInterval(this.telemetryTimer);
        this.telemetryTimer = null;
      }
    });
  }

  upsertCue(trackId: number, cue: CueInputDto): Promise<CueRecordDto> {
    const list = this.cues.get(trackId) ?? [];
    let existingIndex = -1;
    if (cue.slot.kind === "hot") {
      const targetSlot = cue.slot.index;
      existingIndex = list.findIndex((c) => c.slot.kind === "hot" && c.slot.index === targetSlot);
    } else {
      existingIndex = list.findIndex(
        (c) => c.slot.kind === "memory" && Math.abs(c.in_time_ms - cue.in_time_ms) < 5,
      );
    }

    const existing = existingIndex >= 0 ? list[existingIndex] : undefined;
    const record: CueRecordDto = {
      id: existing?.id ?? this.nextCueId++,
      track_id: trackId,
      slot: cue.slot,
      is_active_loop: cue.is_active_loop,
      in_time_ms: cue.in_time_ms,
      in_time_us: cue.in_time_us,
      out_time_ms: cue.out_time_ms,
      out_time_us: cue.out_time_us,
      color: cue.color,
      comment: cue.comment,
      loop_fraction: cue.loop_fraction,
    };

    if (existingIndex >= 0) {
      list[existingIndex] = record;
    } else {
      list.push(record);
    }
    this.cues.set(trackId, list);
    return Promise.resolve(record);
  }

  deleteCue(trackId: number, cueId: number): Promise<boolean> {
    const list = this.cues.get(trackId) ?? [];
    const next = list.filter((c) => c.id !== cueId);
    this.cues.set(trackId, next);
    return Promise.resolve(next.length < list.length);
  }

  updateBeatGrid(trackId: number, op: BeatGridEditOp): Promise<BeatGridDto> {
    const track = this.tracks.find((t) => t.id === trackId);
    if (track === undefined) {
      return Promise.reject(new Error(`Track ${String(trackId)} not found`));
    }
    const { grid } = this.ensureTrackArtifacts(track);
    const currentBpm = (grid.entries[0]?.bpm_x100 ?? track.bpm_x100 ?? 12_800) / 100;
    let updated: BeatGridDto;

    switch (op.op) {
      case "nudge_ms": {
        const deltaUs = Math.round(op.delta_ms * 1000);
        updated = {
          ...grid,
          entries: grid.entries.map((e) => {
            const totalUs = Math.max(0, e.time_ms * 1000 + e.time_us + deltaUs);
            return {
              ...e,
              time_ms: Math.floor(totalUs / 1000),
              time_us: totalUs % 1000,
            };
          }),
        };
        break;
      }
      case "half_bpm": {
        const nextBpm = Math.max(20, currentBpm * 0.5);
        updated = createBeatGrid(nextBpm, track.duration_ms);
        track.bpm = Number(nextBpm.toFixed(2));
        track.bpm_x100 = Math.round(nextBpm * 100);
        break;
      }
      case "double_bpm": {
        const nextBpm = Math.min(400, currentBpm * 2);
        updated = createBeatGrid(nextBpm, track.duration_ms);
        track.bpm = Number(nextBpm.toFixed(2));
        track.bpm_x100 = Math.round(nextBpm * 100);
        break;
      }
      case "set_first_beat": {
        const stepUs = Math.round(60_000_000 / currentBpm);
        const anchorUs = op.time_ms * 1000 + op.time_us;
        const entries: BeatEntryDto[] = [];
        const bpmX100 = Math.round(currentBpm * 100);
        const totalUs = track.duration_ms * 1000;
        const startOffset = -Math.floor(anchorUs / stepUs);
        const endOffset = Math.floor((totalUs - anchorUs) / stepUs);
        for (let offset = startOffset; offset <= endOffset; offset += 1) {
          const ts = anchorUs + offset * stepUs;
          if (ts < 0) continue;
          const beatIdx = ((offset % 4) + 4) % 4;
          entries.push({
            beat_num: beatIdx + 1,
            bpm_x100: bpmX100,
            time_ms: Math.floor(ts / 1000),
            time_us: ts % 1000,
          });
        }
        updated = { ...grid, entries };
        break;
      }
      case "set_bpm": {
        const clamped = Math.max(20, Math.min(300, op.bpm));
        updated = createBeatGrid(clamped, track.duration_ms);
        track.bpm = Number(clamped.toFixed(2));
        track.bpm_x100 = Math.round(clamped * 100);
        break;
      }
    }

    this.beatGrids.set(trackId, updated);
    for (const deck of [this.decks.A, this.decks.B]) {
      if (deck.trackId === trackId && track.bpm_x100 !== null) {
        deck.originalBpmX100 = track.bpm_x100;
      }
    }
    return Promise.resolve(updated);
  }

  listMountedVolumes(): Promise<VolumeInfoDto[]> {
    return Promise.resolve([
      {
        name: "PIONEER_USB_128G",
        mount_path: "/Volumes/PIONEER_USB_128G",
        total_bytes: 128_000_000_000,
        free_bytes: 94_200_000_000,
        has_export_pdb: true,
        has_opendsync_manifest: false,
        manifest_track_count: null,
      },
      {
        name: "OPENDJ_SSD_1TB",
        mount_path: "/Volumes/OPENDJ_SSD_1TB",
        total_bytes: 1_000_000_000_000,
        free_bytes: 782_500_000_000,
        has_export_pdb: true,
        has_opendsync_manifest: true,
        manifest_track_count: 42,
      },
    ]);
  }

  previewUsbExport(request: ExportRequestDto): Promise<ExportPreviewDto> {
    const selectedPlaylists =
      request.playlist_names.length === 0
        ? this.playlists.filter((p) => !p.isFolder)
        : this.playlists.filter((p) => !p.isFolder && request.playlist_names.includes(p.name));

    const uniqueTrackIds = new Set<number>();
    const warnings: ExportWarningDto[] = [];
    let exportedPlaylists = 0;

    for (const pl of selectedPlaylists) {
      for (const id of pl.trackIds) {
        uniqueTrackIds.add(id);
      }
      if (pl.trackIds.length > 1000) {
        const partCount = Math.ceil(pl.trackIds.length / 1000);
        const parts = Array.from(
          { length: partCount },
          (_, idx) => `${pl.name} (Part ${String(idx + 1)})`,
        );
        exportedPlaylists += partCount;
        warnings.push({
          kind: "playlist_split",
          original_name: pl.name,
          track_count: pl.trackIds.length,
          parts,
        });
      } else {
        exportedPlaylists += 1;
      }
    }

    const totalTracks = uniqueTrackIds.size;
    const isManaged = request.target_root.includes("OPENDJ_SSD");
    const isExistingPdb = request.target_root.includes("PIONEER_USB");
    const unchangedTracks = isManaged ? Math.min(totalTracks, 30) : 0;
    const audioToCopy = Math.max(0, totalTracks - unchangedTracks);

    if (isExistingPdb) {
      warnings.push({
        kind: "existing_pdb_reconciled",
        existing_tracks: 184,
        preserved_tracks: request.reconcile_policy === "merge_existing" ? 184 : 0,
        policy: request.reconcile_policy,
      });
    }

    return Promise.resolve({
      target_root: request.target_root,
      target_state: isManaged ? "managed" : isExistingPdb ? "needs_reconcile" : "fresh",
      total_tracks: totalTracks,
      exported_playlists: exportedPlaylists,
      unchanged_tracks: unchangedTracks,
      audio_to_copy: audioToCopy,
      anlz_to_write: audioToCopy,
      artwork_to_write: Math.ceil(audioToCopy * 0.4),
      files_to_delete: isExistingPdb && request.reconcile_policy === "clean_sync" ? 184 : 0,
      estimated_bytes_to_write: audioToCopy * 39_500_000 + 512_000,
      available_bytes: isManaged ? 782_500_000_000 : 94_200_000_000,
      existing_pdb_tracks: isExistingPdb ? 184 : 0,
      pdb_needs_rebuild: true,
      diff_elapsed_ms: 14,
      warnings,
    });
  }

  async runUsbExport(
    request: ExportRequestDto,
    onProgress: (event: ExportProgressEvent) => void,
  ): Promise<ExportSummaryDto> {
    const preview = await this.previewUsbExport(request);
    const phases: readonly {
      phase: ExportProgressEvent["phase"];
      label: string;
      fraction: number;
      speed: number;
    }[] = [
      {
        phase: "scanning_and_diffing",
        label: "Scanning & diffing manifest",
        fraction: 0.08,
        speed: 0,
      },
      {
        phase: "copying_audio",
        label: "Streaming directory-sorted audio",
        fraction: 0.58,
        speed: 312.4,
      },
      {
        phase: "writing_anlz",
        label: "Writing ANLZ triplets + cue patches",
        fraction: 0.76,
        speed: 248.1,
      },
      {
        phase: "writing_artwork",
        label: "Writing 80px & 240px artwork JPEGs",
        fraction: 0.86,
        speed: 195.6,
      },
      {
        phase: "writing_databases",
        label: "Building DeviceSQL export.pdb in RAM",
        fraction: 0.94,
        speed: 410.0,
      },
      { phase: "final_sync", label: "Flushing USB volume cache", fraction: 0.99, speed: 298.5 },
      { phase: "completed", label: "Export complete", fraction: 1.0, speed: 304.2 },
    ];

    for (const step of phases) {
      onProgress({
        phase: step.phase,
        phase_label: step.label,
        files_done: Math.round(preview.audio_to_copy * step.fraction),
        files_total: Math.max(1, preview.audio_to_copy),
        bytes_written: Math.round(preview.estimated_bytes_to_write * step.fraction),
        bytes_total: Math.max(1, preview.estimated_bytes_to_write),
        throughput_mb_per_sec: step.speed,
      });
      await new Promise((resolve) => {
        setTimeout(resolve, 45);
      });
    }

    return {
      target_root: request.target_root,
      total_tracks: preview.total_tracks,
      exported_playlists: preview.exported_playlists,
      audio_copied: preview.audio_to_copy,
      anlz_written: preview.anlz_to_write,
      artwork_written: preview.artwork_to_write,
      files_deleted: preview.files_to_delete,
      unchanged_tracks: preview.unchanged_tracks,
      bytes_written: preview.estimated_bytes_to_write,
      databases_written: true,
      diff_elapsed_ms: preview.diff_elapsed_ms,
      pdb_build_elapsed_ms: 42,
      total_elapsed_ms: 410,
      throughput_mb_per_sec: 304.2,
      reconcile_summary:
        preview.existing_pdb_tracks > 0
          ? {
              policy: request.reconcile_policy,
              existing_tracks: preview.existing_pdb_tracks,
              preserved_tracks:
                request.reconcile_policy === "merge_existing" ? preview.existing_pdb_tracks : 0,
              existing_playlists: 6,
            }
          : null,
      warnings: preview.warnings,
    };
  }

  onAnalysisProgress(handler: (event: AnalysisProgressEvent) => void): Promise<() => void> {
    this.analysisListeners.add(handler);
    return Promise.resolve(() => {
      this.analysisListeners.delete(handler);
    });
  }

  onFileDrop(handler: (event: FileDropEvent) => void): Promise<() => void> {
    this.fileDropListeners.add(handler);
    return Promise.resolve(() => {
      this.fileDropListeners.delete(handler);
    });
  }

  simulateFileDrop(event: FileDropEvent): void {
    for (const listener of this.fileDropListeners) {
      listener(event);
    }
  }

  pickDirectory(): Promise<string | null> {
    return Promise.resolve("/Music/OpenDJ/Incoming_Promos");
  }

  pickAudioFiles(): Promise<string[] | null> {
    return Promise.resolve(["/Music/OpenDJ/Incoming_Promos/Track_01.flac"]);
  }

  pickXmlFile(): Promise<string | null> {
    return Promise.resolve("/Music/OpenDJ/rekordbox.xml");
  }
}
