import {
  type AiProviderKindDto,
  type AiSettingsStatusDto,
  type AiTraceDetailDto,
  type AiTraceFeedbackDto,
  type AiTraceSummaryDto,
  type AnalysisProgressEvent,
  type ApplySetProposalRequest,
  type AuditionSessionDto,
  type AuditionStateEvent,
  type AutomationCurveSegmentDto,
  BAR_ONE_CHECK_CONFIDENCE_THRESHOLD,
  type BakeConflictSummaryDto,
  type BakeCuesPreviewDto,
  type BakeCuesRequestDto,
  type BakeCuesResultDto,
  type BakeItemStatusDto,
  type BakeResolutionDto,
  type BarOneReanchorResultDto,
  type BeatEntryDto,
  type BeatGridDto,
  type BeatGridEditOp,
  type BridgePathsDto,
  type CancelSetIdeTurnRequest,
  type ConfirmBakeCuesRequestDto,
  type CreateSetPlanRequest,
  type CueInputDto,
  type CueRecordDto,
  type CurveVisualStateDto,
  type DeckAutomationParamDto,
  type DeckIdDto,
  type EmbeddingProgressEventDto,
  type EmbeddingStatusDto,
  type ExportPreviewDto,
  type ExportProgressEvent,
  type ExportRequestDto,
  type ExportSummaryDto,
  type ExportTraceEvalCaseRequest,
  type ExportTraceEvalCaseResultDto,
  type ExportWarningDto,
  type FindBridgeRequest,
  type FolderImportStartDto,
  type FunctionalRoleDto,
  type HardwareTargetProfileDto,
  type ImportSummaryDto,
  type ListAiTracesRequest,
  type LoadedDeckInfoDto,
  type ModeCompatDto,
  type PhraseLabelDto,
  type PivotExploreRequest,
  type PivotProposalsDto,
  type PlaylistDto,
  type PlaylistTrackDto,
  type ProposedCueBakeItemDto,
  type QuantizeResolutionDto,
  type RampCurveDto,
  type RevertSetRevisionRequest,
  type RunSetIdeTurnRequest,
  type RunSetIdeTurnResultDto,
  type SendVoiceTextTurnRequest,
  type SetIdeAgentEventDto,
  type SetPlanDetailDto,
  type SetPlanSummaryDto,
  type SetVoiceDuckPolicyRequest,
  type SetVoiceModeRequest,
  type SetVoiceReplyModeRequest,
  type SolveSetArcRequest,
  type StageAuditionRequestDto,
  type StageSetTransitionAuditionRequest,
  type StartVoiceSessionRequest,
  type StyleProfileSummaryDto,
  type SubmitTraceFeedbackRequest,
  type ToggleSetSlotPinRequest,
  type TrackCueBakePlanDto,
  type TrackDetailDto,
  type TrackDto,
  type TrackFileFormatDto,
  type TrackMirDetailDto,
  type TrackPageDto,
  type TrackPhraseDto,
  type TrackQueryDto,
  type TransitionArchetypeDto,
  type TransitionLintDto,
  type TransitionPreviewDto,
  type TransitionPreviewRequestDto,
  type TransitionRecipeDto,
  type UndoAutomationResultDto,
  type UpdateAiSettingsRequest,
  type VocalClassDto,
  type VocalSpanDto,
  type VoiceHudEventDto,
  type VoiceStatusDto,
  type VolumeInfoDto,
} from "../bindings";
import {
  REKORDBOX_MEMORY_PALETTE,
  computeEffectivePitchKey,
  evalRampCurve,
  evaluateHarmonicRelation,
  formatCents,
} from "../utils/music";
import {
  AUTOMATED_PARAM_EQ_HIGH,
  AUTOMATED_PARAM_EQ_LOW,
  AUTOMATED_PARAM_EQ_MID,
  AUTOMATED_PARAM_FADER,
  AUTOMATED_PARAM_FILTER,
  AUTOMATED_PARAM_PITCH_RATIO,
  AUTOMATED_PARAM_TRIM_DB,
  type DeckTelemetryFrame,
  type ParsedWaveformFrame,
  type TelemetryFrame,
  createEmptyDeckTelemetry,
  encodeOdjwFrame,
  encodeTelemetryFrameV2,
  parseOdjwFrame,
  parseTelemetryFrame,
} from "./binary";
import type { FileDropEvent, OpenDjClient } from "./client";
import { PreviewSetIdeEngine } from "./previewSetIde";
import { PreviewVoiceEngine } from "./previewVoice";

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

const FORMATS: readonly TrackFileFormatDto[] = ["flac", "wav", "aiff", "mp3", "m4a_aac"];
const ROLES: readonly FunctionalRoleDto[] = [
  "opener",
  "roller",
  "bridge",
  "peak_weapon",
  "breather",
];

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
  eqLowKill: boolean;
  eqMidKill: boolean;
  eqHighKill: boolean;
  filterPosition: number;
  filterQX100: number;
  fader: number;
  trimDb: number;
  syncLocked: boolean;
  syncAlignDownbeat: boolean;
  autoGainEnabled: boolean;
}

interface SimRamp {
  readonly groupId: number;
  readonly deck: DeckIdDto;
  readonly param: DeckAutomationParamDto;
  readonly clockDeck: DeckIdDto;
  readonly triggerDeck: DeckIdDto;
  readonly triggerFrame: number;
  readonly durationFrames: number;
  readonly startValue: number;
  readonly endValue: number;
  readonly killStart: boolean;
  readonly killEnd: boolean;
  readonly curve: RampCurveDto;
  started: boolean;
  startClockFrame: number;
  completed: boolean;
}

interface SimScheduledAction {
  readonly groupId: number;
  readonly triggerDeck: DeckIdDto;
  readonly triggerFrame: number;
  readonly kind: "start_deck_b" | "engage_loop_a" | "exit_loop_a";
  readonly frameArg?: number;
  readonly loopInMs?: number;
  readonly loopOutMs?: number;
  readonly keyLockArg?: boolean;
  executed: boolean;
}

interface SimTransportSnapshot {
  readonly deckA: SimulatedDeckState;
  readonly deckB: SimulatedDeckState;
  readonly crossfader: number;
  readonly masterGainDb: number;
}

interface SimUndoEntry {
  readonly groupId: number;
  readonly label: string;
  readonly snapshot: SimTransportSnapshot;
  readonly prevSession: AuditionSessionDto | null;
}

interface PendingPreviewBake {
  readonly preview: BakeCuesPreviewDto;
}

interface InternalPlaylist {
  id: number;
  parentId: number | null;
  name: string;
  isFolder: boolean;
  sortOrder: number;
  trackIds: number[];
}

function paramToMaskBit(param: DeckAutomationParamDto): number {
  switch (param) {
    case "eq_low":
      return AUTOMATED_PARAM_EQ_LOW;
    case "eq_mid":
      return AUTOMATED_PARAM_EQ_MID;
    case "eq_high":
      return AUTOMATED_PARAM_EQ_HIGH;
    case "filter":
      return AUTOMATED_PARAM_FILTER;
    case "fader":
      return AUTOMATED_PARAM_FADER;
    case "trim_db":
      return AUTOMATED_PARAM_TRIM_DB;
    case "pitch_ratio":
      return AUTOMATED_PARAM_PITCH_RATIO;
  }
}

function cloneDeckState(deck: SimulatedDeckState): SimulatedDeckState {
  return { ...deck };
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

function buildPhrasesForTrack(
  track: TrackDto,
  grid: BeatGridDto,
  barOffsetShift = 0,
): { phrases: TrackPhraseDto[]; vocalSpans: VocalSpanDto[] } {
  const totalBeats = Math.max(32, grid.entries.length);
  const totalBars = Math.max(8, Math.floor(totalBeats / 4));
  const bpm = track.bpm ?? 128;
  const beatMs = 60_000 / bpm;
  const hasLeadVocal = track.id % 2 === 0;
  const hasChops = track.id % 3 === 1;

  const beatToMs = (beatIdx: number): number => {
    const entry = grid.entries[beatIdx];
    if (entry !== undefined) {
      return entry.time_ms;
    }
    return Math.min(track.duration_ms, Math.round(beatIdx * beatMs));
  };

  const template: readonly { readonly bars: number; readonly label: PhraseLabelDto }[] = [
    { bars: 16, label: "intro" },
    { bars: 16, label: "groove" },
    { bars: 16, label: "verse" },
    { bars: 8, label: "breakdown" },
    { bars: 8, label: "buildup" },
    { bars: 16, label: "drop" },
    { bars: 16, label: "groove" },
  ];

  const phrases: TrackPhraseDto[] = [];
  const vocalSpans: VocalSpanDto[] = [];
  let curBar = Math.max(0, Math.min(4, barOffsetShift));
  let idx = 0;

  for (const item of template) {
    if (curBar >= totalBars - 8) {
      break;
    }
    const endBar = Math.min(totalBars - 8, curBar + item.bars);
    if (endBar <= curBar) {
      break;
    }
    const startBeat = curBar * 4;
    const endBeat = endBar * 4;
    const startMs = beatToMs(startBeat);
    const endMs = Math.max(startMs + 500, beatToMs(endBeat));
    const isVocalPhrase =
      (item.label === "verse" && hasLeadVocal) ||
      (item.label === "breakdown" && (hasLeadVocal || hasChops)) ||
      (item.label === "drop" && hasChops);
    const vocalClass: VocalClassDto =
      item.label === "verse" && hasLeadVocal ? "lead" : isVocalPhrase ? "chops" : "instrumental";
    const vocalRatio = vocalClass === "lead" ? 0.68 : vocalClass === "chops" ? 0.28 : 0.0;
    const energy =
      item.label === "drop"
        ? 88
        : item.label === "buildup"
          ? 74
          : item.label === "groove"
            ? 72
            : item.label === "verse"
              ? 64
              : item.label === "breakdown"
                ? 36
                : 46;
    const isAtonal = item.label === "intro" && track.id % 4 === 0;

    phrases.push({
      index: idx++,
      start_bar: curBar,
      end_bar: endBar,
      start_beat: startBeat,
      end_beat: endBeat,
      start_ms: startMs,
      end_ms: endMs,
      label: item.label,
      energy,
      energy_norm: energy / 100,
      vocal_ratio: vocalRatio,
      vocal_class: vocalClass,
      tonal_strength_x1000: isAtonal ? 210 : 720,
      is_atonal: isAtonal,
      is_mix_in_ok: item.label === "intro" || item.label === "groove",
      is_mix_out_ok: item.label === "groove",
    });

    if (vocalClass !== "instrumental") {
      const spanStart = startMs + Math.round((endMs - startMs) * 0.12);
      const spanEnd = endMs - Math.round((endMs - startMs) * 0.12);
      if (spanEnd > spanStart) {
        vocalSpans.push({
          start_ms: spanStart,
          end_ms: spanEnd,
          peak_level: vocalClass === "lead" ? 4 : 2,
          vocal_class: vocalClass,
        });
      }
    }
    curBar = endBar;
  }

  if (curBar < totalBars) {
    const startBeat = curBar * 4;
    const endBeat = totalBars * 4;
    const startMs = beatToMs(startBeat);
    const endMs = Math.max(startMs + 500, track.duration_ms);
    const outroAtonal = track.id % 3 === 0;
    phrases.push({
      index: idx,
      start_bar: curBar,
      end_bar: totalBars,
      start_beat: startBeat,
      end_beat: endBeat,
      start_ms: startMs,
      end_ms: endMs,
      label: "outro",
      energy: 42,
      energy_norm: 0.42,
      vocal_ratio: 0,
      vocal_class: "instrumental",
      tonal_strength_x1000: outroAtonal ? 220 : 610,
      is_atonal: outroAtonal,
      is_mix_in_ok: false,
      is_mix_out_ok: true,
    });
  }

  return { phrases, vocalSpans };
}

function buildSeededMir(track: TrackDto, grid: BeatGridDto): TrackMirDetailDto {
  const { phrases, vocalSpans } = buildPhrasesForTrack(track, grid, 0);
  const lowConf = track.id % 5 === 0;
  const phraseConf = lowConf ? 520 : 840 + (track.id % 140);
  const barOneVerified = !lowConf && track.id % 3 === 0;
  const energyOverall = 54 + ((track.id * 11) % 38);
  const energyPeak = Math.min(99, energyOverall + 12);
  const energy1to10 = Math.max(1, Math.min(10, Math.round(energyOverall / 10)));
  const introPhrase = phrases[0];
  const outroPhrase = phrases[phrases.length - 1];
  const hasLead = vocalSpans.some((v) => v.vocal_class === "lead");
  const hasAnyVocal = vocalSpans.length > 0;
  const vocalClass: VocalClassDto = hasLead ? "lead" : hasAnyVocal ? "chops" : "instrumental";

  return {
    track_id: track.id,
    has_mir: true,
    mir_version: 1,
    energy_overall: energyOverall,
    energy_peak: energyPeak,
    energy_1_10: energy1to10,
    functional_role: ROLES[track.id % ROLES.length] ?? "roller",
    subgenre_primary: track.genre,
    key_confidence_x1000: 820 + (track.id % 160),
    tonal_strength_x1000: 680,
    phrase_confidence_x1000: phraseConf,
    bar_one_verified: barOneVerified,
    needs_bar_one_check: !barOneVerified && phraseConf < BAR_ONE_CHECK_CONFIDENCE_THRESHOLD,
    vocal_ratio: hasLead ? 0.32 : hasAnyVocal ? 0.14 : 0.0,
    vocal_class: vocalClass,
    vocal_source: hasAnyVocal ? "onnx_svd" : "dsp_fallback",
    groove_swing_x1000: 500 + (track.id % 4) * 18,
    breakdown_depth_db_x100: 640 + (track.id % 5) * 90,
    intro_mix_start_bar: introPhrase?.start_bar ?? 0,
    intro_mix_bars:
      introPhrase !== undefined ? Math.max(8, introPhrase.end_bar - introPhrase.start_bar) : 16,
    intro_atonal: introPhrase?.is_atonal ?? false,
    outro_mix_start_bar: outroPhrase?.start_bar ?? 64,
    outro_mix_bars:
      outroPhrase !== undefined ? Math.max(8, outroPhrase.end_bar - outroPhrase.start_bar) : 16,
    outro_atonal: outroPhrase?.is_atonal ?? false,
    has_clap_embedding: false,
    phrases,
    vocal_spans: vocalSpans,
  };
}

function buildSyntheticWaveformBuffer(track: TrackDto): ArrayBuffer {
  const detailedFps = 150;
  const sampleRateHz = track.sample_rate_hz;
  const durationMs = track.duration_ms;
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
    eqLowKill: false,
    eqMidKill: false,
    eqHighKill: false,
    filterPosition: 0,
    filterQX100: 141,
    fader: 1.0,
    trimDb: 0,
    syncLocked: false,
    syncAlignDownbeat: false,
    autoGainEnabled: true,
  };
}

/**
 * Browser-preview & Playwright E2E adapter activated ONLY when `window.__TAURI_INTERNALS__` is absent.
 * Uses the exact same `ODJW` & **280-byte `ODJT` V2** binary telemetry codecs as live Rust Tauri IPC.
 */
export class PreviewBackendAdapter implements OpenDjClient {
  readonly isNativeTauri = false;

  private readonly tracks: TrackDto[] = [];
  private readonly beatGrids = new Map<number, BeatGridDto>();
  private readonly cues = new Map<number, CueRecordDto[]>();
  private readonly mirMap = new Map<number, TrackMirDetailDto>();
  private readonly waveformCache = new Map<number, ArrayBuffer>();
  private readonly playlists: InternalPlaylist[] = [];
  private nextCueId = 1000;
  private nextPlaylistId = 100;
  private nextTrackId = 2000;
  private nextAutomationGroupId = 1;
  private nextPreviewBakeId = 1;

  private readonly decks: Record<DeckIdDto, SimulatedDeckState> = {
    A: createInitialSimDeck(),
    B: createInitialSimDeck(),
  };
  private crossfader = 0;
  private masterGainDb = 0;
  private masterMonitorDuckDb = 0;
  private activeAutomationGroup = 0;
  private automationSequence = 0;
  private activeRamps: SimRamp[] = [];
  private scheduledActions: SimScheduledAction[] = [];
  private readonly undoStack: SimUndoEntry[] = [];
  private bookmark0: SimTransportSnapshot | null = null;
  private auditionSession: AuditionSessionDto | null = null;
  private readonly pendingBakePreviews = new Map<string, PendingPreviewBake>();

  private telemetryTimer: ReturnType<typeof setInterval> | null = null;
  private lastTickMs = performance.now();
  private analysisListeners = new Set<(event: AnalysisProgressEvent) => void>();
  private fileDropListeners = new Set<(event: FileDropEvent) => void>();
  private auditionListeners = new Set<(event: AuditionStateEvent) => void>();
  private analysisCancelled = false;
  private readonly setIde: PreviewSetIdeEngine;
  private readonly voice: PreviewVoiceEngine;

  constructor() {
    this.seedLibrary();
    this.setIde = new PreviewSetIdeEngine({
      tracks: this.tracks,
      ensureTrackMir: (track) => this.ensureTrackArtifacts(track).mir,
      evaluateCompat: (a, b, bpm, kl) => this.evaluateModeCompat(a, b, bpm, kl),
      buildRecipes: (a, mA, b, mB, bpm, recKl) =>
        this.buildDefaultRecipes(a, mA, b, mB, bpm, recKl),
      lintTransition: (a, mA, b, mB, recipe, compatOff) =>
        this.lintRecipe(a, mA, b, mB, recipe, compatOff),
      markClapEmbeddingsReady: (count) => {
        for (let i = 0; i < Math.min(count, this.tracks.length); i += 1) {
          const t = this.tracks[i];
          if (t === undefined) continue;
          const existing = this.mirMap.get(t.id);
          if (existing !== undefined && !existing.has_clap_embedding) {
            this.mirMap.set(t.id, { ...existing, has_clap_embedding: true });
          }
        }
      },
    });
    this.voice = new PreviewVoiceEngine({
      getActiveAuditionSession: () => this.auditionSession,
      getActiveVoiceModel: () => this.setIde.getAiSettings().voice_model,
      setMonitorDuckDb: (duckDb) => {
        this.masterMonitorDuckDb = Math.max(-60, Math.min(0, duckDb));
      },
      pausePlayingDecksForVoice: () => {
        const paused: DeckIdDto[] = [];
        for (const deckId of ["A", "B"] as const) {
          if (this.decks[deckId].playing) {
            this.decks[deckId].playing = false;
            paused.push(deckId);
          }
        }
        return paused;
      },
      resumeDecksFromVoice: (decks) => {
        for (const deckId of decks) {
          if (this.decks[deckId].trackId !== null) {
            this.decks[deckId].playing = true;
          }
        }
      },
      applyVoiceMixerRamp: async (commandText) => {
        const lower = commandText.toLowerCase();
        const groupId = this.nextAutomationGroupId++;
        this.undoStack.push({
          groupId,
          label: "Voice mixer ramp",
          snapshot: {
            deckA: cloneDeckState(this.decks.A),
            deckB: cloneDeckState(this.decks.B),
            crossfader: this.crossfader,
            masterGainDb: this.masterGainDb,
          },
          prevSession: this.auditionSession,
        });
        if (this.undoStack.length > 32) {
          this.undoStack.shift();
        }
        this.automationSequence += 1;

        if (lower.includes("filter")) {
          this.decks.A.filterPosition = 0.45;
          this.decks.B.filterPosition = -0.25;
          if (this.auditionSession !== null) {
            const updated = await this.updateAuditionRecipe({
              ...this.auditionSession.recipe,
              filter_sweep_a: 0.45,
              filter_sweep_b: -0.25,
            });
            this.emitAuditionEvent({ kind: "session_updated", session: updated });
          }
          return {
            summary: "Scheduled Deck A HPF washout (+0.45) & Deck B LPF reveal (-0.25)",
            args: { deck_a_filter: 0.45, deck_b_filter: -0.25, bars: 8 },
          };
        }

        this.decks.A.eqLow = -12;
        this.decks.A.eqLowKill = false;
        this.decks.B.eqLow = 0;
        this.decks.B.eqLowKill = false;
        if (this.auditionSession !== null) {
          const updated = await this.updateAuditionRecipe({
            ...this.auditionSession.recipe,
            bass_swap_offset_bars: this.auditionSession.recipe.bass_swap_offset_bars ?? 8,
          });
          this.emitAuditionEvent({ kind: "session_updated", session: updated });
        }
        return {
          summary: "Scheduled 8-bar bass EQ swap ramp (Deck A low -12 dB → Deck B 0 dB)",
          args: { deck_a_eq_low_db: -12, deck_b_eq_low_db: 0, bars: 8 },
        };
      },
      replayAuditionForVoice: async (preRollBars) => {
        if (this.auditionSession !== null) {
          const session = await this.rewindAuditionBlend(preRollBars);
          this.emitAuditionEvent({ kind: "session_updated", session });
          return {
            session,
            summary: `Rewound active audition blend ${String(preRollBars)} bars and re-armed curves`,
          };
        }
        const trackAId = this.decks.A.trackId ?? this.tracks[0]?.id ?? 1;
        const trackBId = this.decks.B.trackId ?? this.tracks[1]?.id ?? 2;
        const preview = await this.computeTransitionPreview({
          track_a_id: trackAId,
          track_b_id: trackBId,
          target_bpm: null,
          style_profile_id: null,
          recipe_override: null,
        });
        await this.stageAuditionBlend({
          track_a_id: trackAId,
          track_b_id: trackBId,
          recipe: preview.active_recipe,
          pre_roll_bars: preRollBars,
          style_profile_id: preview.style_profile_id,
        });
        const session = await this.playAuditionBlend();
        this.emitAuditionEvent({ kind: "session_updated", session });
        return {
          session,
          summary: `Staged & replayed audition blend (${String(preRollBars)}-bar pre-roll)`,
        };
      },
      previewBakeCuesForVoice: async () => {
        let preview: BakeCuesPreviewDto;
        if (this.auditionSession !== null) {
          preview = await this.previewBakeCues({
            target: { kind: "audition_current" },
            hardware_profile: "cdj3000",
          });
        } else {
          const trackAId = this.decks.A.trackId ?? this.tracks[0]?.id ?? 1;
          const trackBId = this.decks.B.trackId ?? this.tracks[1]?.id ?? 2;
          const trPreview = await this.computeTransitionPreview({
            track_a_id: trackAId,
            track_b_id: trackBId,
            target_bpm: null,
            style_profile_id: null,
            recipe_override: null,
          });
          preview = await this.previewBakeCues({
            target: {
              kind: "transition_pair",
              track_a_id: trackAId,
              track_b_id: trackBId,
              recipe: trPreview.active_recipe,
            },
            hardware_profile: "cdj3000",
          });
        }

        const conflicts: BakeConflictSummaryDto[] = [];
        for (const trackPlan of preview.tracks) {
          for (const item of trackPlan.items) {
            if (item.status.kind === "ready") {
              continue;
            }
            conflicts.push({
              track_label: `${trackPlan.artist} — ${trackPlan.title}`,
              proposed_cue_comment: item.cue.comment,
              conflict_kind: item.status.kind,
              existing_in_time_ms:
                "existing_in_time_ms" in item.status ? item.status.existing_in_time_ms : null,
              existing_comment:
                "existing_comment" in item.status ? item.status.existing_comment : null,
              slot_index: "slot_index" in item.status ? item.status.slot_index : null,
            });
          }
        }
        return { preview, conflicts };
      },
      abortAutomation: (groupId) => this.abortAutomation(groupId),
      undoLastAutomation: () => this.undoLastAutomation(),
      suggestNextTracksForVoice: () => {
        const anchorTrackId = this.decks.A.trackId ?? this.tracks[0]?.id ?? 1;
        const proposals = this.setIde.proposeVibePivot({
          track_id: anchorTrackId,
          track_uuid: null,
          active_bpm: null,
          current_key_lock: true,
          style_profile_id: null,
          played_track_uuids: null,
          top_n_per_lane: 3,
          allow_key_lock_off: true,
        });
        const maintain = proposals.lanes.find((l) => l.lane === "maintain")?.candidates ?? [];
        const suggestions = maintain
          .slice(0, 3)
          .map((c) => `${c.artist} — ${c.title} (${c.key_camelot ?? "?"})`);
        return {
          suggestions,
          summary:
            suggestions.length > 0
              ? `Top next tracks: ${suggestions.join(" · ")}`
              : "No harmonic candidates matched the active tempo window.",
        };
      },
      getTelemetryContextSummary: () => ({
        deck_a_track_id: this.decks.A.trackId,
        deck_a_bpm: Number(
          ((this.decks.A.originalBpmX100 * this.decks.A.playbackRate) / 100).toFixed(2),
        ),
        deck_b_track_id: this.decks.B.trackId,
        deck_b_bpm: Number(
          ((this.decks.B.originalBpmX100 * this.decks.B.playbackRate) / 100).toFixed(2),
        ),
        audition_active: this.auditionSession !== null,
        crossfader: this.crossfader,
      }),
      recordVoiceTrace: (detail) => {
        this.setIde.recordExternalTrace(detail);
      },
    });
  }

  private emitAuditionEvent(event: AuditionStateEvent): void {
    for (const listener of this.auditionListeners) {
      listener(event);
    }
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
        file_path: `/Music/OpenDJ/${artist}/${title}.${format === "mp3" ? "mp3" : format}`,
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
        bitrate_kbps: format === "mp3" ? 320 : 1411,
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
              red !== undefined
                ? {
                    color_id: red.colorId,
                    color_table_index: null,
                    r: red.r,
                    g: red.g,
                    b: red.b,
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

  private ensureTrackArtifacts(track: TrackDto): {
    grid: BeatGridDto;
    cues: CueRecordDto[];
    mir: TrackMirDetailDto;
  } {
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
    let mir = this.mirMap.get(track.id);
    if (mir === undefined) {
      mir = buildSeededMir(track, grid);
      this.mirMap.set(track.id, mir);
    }
    return { grid, cues, mir };
  }

  private beatToMs(track: TrackDto, grid: BeatGridDto, beatIdx: number): number {
    const entry = grid.entries[beatIdx];
    if (entry !== undefined) {
      return entry.time_ms;
    }
    const bpm = Math.max(20, track.bpm ?? 128);
    return Math.min(track.duration_ms, Math.round((beatIdx * 60_000) / bpm));
  }

  private beatToFrame(track: TrackDto, grid: BeatGridDto, beatIdx: number): number {
    const ms = this.beatToMs(track, grid, beatIdx);
    const maxFrames = Math.max(1, Math.round((track.duration_ms / 1000) * track.sample_rate_hz));
    return Math.min(maxFrames - 1, Math.round((ms / 1000) * track.sample_rate_hz));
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

  private computeDeckBeatInfo(deck: SimulatedDeckState): {
    beatPhase: number;
    beatIndex: number | null;
    beatInBar: number;
    barBeats: number;
  } {
    if (deck.trackId === null || deck.sampleRateHz <= 0) {
      return { beatPhase: 0, beatIndex: null, beatInBar: 0, barBeats: 0 };
    }
    const bpm = Math.max(20, deck.originalBpmX100 / 100);
    const framesPerBeat = (60 / bpm) * deck.sampleRateHz;
    if (framesPerBeat <= 0) {
      return { beatPhase: 0, beatIndex: null, beatInBar: 0, barBeats: 0 };
    }
    const rawBeat = Math.max(0, deck.samplePos / framesPerBeat);
    const beatIndex = Math.floor(rawBeat);
    const beatPhase = rawBeat - beatIndex;
    const grid = this.beatGrids.get(deck.trackId);
    const entry = grid?.entries[beatIndex];
    const beatInBar = entry !== undefined ? entry.beat_num : (beatIndex % 4) + 1;
    return { beatPhase, beatIndex, beatInBar, barBeats: 4 };
  }

  private deckToTelemetry(deckId: DeckIdDto, deck: SimulatedDeckState): DeckTelemetryFrame {
    if (deck.trackId === null) {
      return createEmptyDeckTelemetry();
    }
    const effectiveBpmX100 = Math.round(deck.originalBpmX100 * deck.playbackRate);
    const beat = this.computeDeckBeatInfo(deck);
    const lowGain = deck.eqLowKill ? 0 : Math.max(0, 1 + deck.eqLow / 60);
    const midGain = deck.eqMidKill ? 0 : Math.max(0, 1 + deck.eqMid / 60);
    const highGain = deck.eqHighKill ? 0 : Math.max(0, 1 + deck.eqHigh / 60);
    const eqEnergy = lowGain * 0.45 + midGain * 0.35 + highGain * 0.2;
    const filterAtten = 1 - Math.abs(deck.filterPosition) * 0.35;
    const pulse = deck.playing
      ? (0.35 + 0.55 * Math.exp(-beat.beatPhase * 6)) * deck.fader * eqEnergy * filterAtten
      : 0;

    let mask = 0;
    let pendingCount = 0;
    let deckGroup = 0;
    let nextScheduled: number | null = null;

    for (const ramp of this.activeRamps) {
      if (ramp.completed) continue;
      if (ramp.deck === deckId) {
        deckGroup = ramp.groupId;
        if (ramp.started) {
          mask |= paramToMaskBit(ramp.param);
        } else {
          pendingCount += 1;
        }
      }
      if (!ramp.started && ramp.triggerDeck === deckId) {
        if (nextScheduled === null || ramp.triggerFrame < nextScheduled) {
          nextScheduled = ramp.triggerFrame;
        }
      }
    }

    for (const act of this.scheduledActions) {
      if (act.executed) continue;
      if (act.triggerDeck === deckId) {
        pendingCount += 1;
        if (deckGroup === 0) deckGroup = act.groupId;
        if (nextScheduled === null || act.triggerFrame < nextScheduled) {
          nextScheduled = act.triggerFrame;
        }
      }
    }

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
      eqLowKill: deck.eqLowKill,
      eqMidKill: deck.eqMidKill,
      eqHighKill: deck.eqHighKill,
      syncLocked: deck.syncLocked,
      syncAlignDownbeat: deck.syncAlignDownbeat,
      autoGainEnabled: deck.autoGainEnabled,
      automatedParamMask: mask,
      eqLowDb: deck.eqLowKill ? -60 : deck.eqLow,
      eqMidDb: deck.eqMidKill ? -60 : deck.eqMid,
      eqHighDb: deck.eqHighKill ? -60 : deck.eqHigh,
      filterPosition: deck.filterPosition,
      filterQX100: deck.filterQX100,
      fader: deck.fader,
      trimDb: deck.trimDb,
      beatPhase: beat.beatPhase,
      beatIndex: beat.beatIndex,
      beatInBar: beat.beatInBar,
      barBeats: beat.barBeats,
      pendingActionCount: Math.min(64, pendingCount),
      activeAutomationGroup: deckGroup,
      nextScheduledFrame: nextScheduled,
    };
  }

  private applyRampValue(
    deck: SimulatedDeckState,
    param: DeckAutomationParamDto,
    value: number,
    killed: boolean,
  ): void {
    switch (param) {
      case "eq_low":
        deck.eqLow = Math.max(-60, Math.min(6, value));
        deck.eqLowKill = killed || value <= -59.5;
        break;
      case "eq_mid":
        deck.eqMid = Math.max(-60, Math.min(6, value));
        deck.eqMidKill = killed || value <= -59.5;
        break;
      case "eq_high":
        deck.eqHigh = Math.max(-60, Math.min(6, value));
        deck.eqHighKill = killed || value <= -59.5;
        break;
      case "filter":
        deck.filterPosition = Math.max(-1, Math.min(1, value));
        break;
      case "fader":
        deck.fader = Math.max(0, Math.min(1, value));
        break;
      case "trim_db":
        deck.trimDb = Math.max(-24, Math.min(12, value));
        break;
      case "pitch_ratio":
        deck.playbackRate = Math.max(0.5, Math.min(2.0, value));
        break;
    }
  }

  private preemptDeckParam(deckId: DeckIdDto, param: DeckAutomationParamDto): void {
    let preemptedGroup = 0;
    const remaining: SimRamp[] = [];
    for (const ramp of this.activeRamps) {
      if (!ramp.completed && ramp.deck === deckId && ramp.param === param) {
        preemptedGroup = ramp.groupId;
        continue;
      }
      remaining.push(ramp);
    }
    if (preemptedGroup === 0) {
      return;
    }
    this.activeRamps = remaining;
    this.automationSequence += 1;

    if (this.auditionSession !== null) {
      const updateCurves = (
        curves: readonly AutomationCurveSegmentDto[],
      ): AutomationCurveSegmentDto[] =>
        curves.map((seg) =>
          seg.deck === deckId &&
          seg.param === param &&
          (seg.visual_state === "active" || seg.visual_state === "ghost_pending")
            ? { ...seg, visual_state: "preempted_manual" as const }
            : seg,
        );
      this.auditionSession = {
        ...this.auditionSession,
        curves_a: updateCurves(this.auditionSession.curves_a),
        curves_b: updateCurves(this.auditionSession.curves_b),
      };
    }

    this.emitAuditionEvent({
      kind: "param_taken_over",
      automation_group_id: preemptedGroup,
      deck: deckId,
      param,
    });
  }

  private stepAutomation(): void {
    if (this.activeAutomationGroup === 0) {
      return;
    }

    let stateChanged = false;

    for (const action of this.scheduledActions) {
      if (action.executed) continue;
      const trigDeck = this.decks[action.triggerDeck];
      if (!trigDeck.playing || trigDeck.samplePos < action.triggerFrame) {
        continue;
      }
      action.executed = true;
      stateChanged = true;
      if (action.kind === "start_deck_b") {
        const deckB = this.decks.B;
        const deckA = this.decks.A;
        if (action.frameArg !== undefined) {
          deckB.samplePos = action.frameArg;
        }
        if (action.keyLockArg !== undefined) {
          deckB.keyLock = action.keyLockArg;
        }
        if (deckA.originalBpmX100 > 0 && deckB.originalBpmX100 > 0) {
          const targetBpm = deckA.originalBpmX100 * deckA.playbackRate;
          deckB.playbackRate = Math.max(0.5, Math.min(2.0, targetBpm / deckB.originalBpmX100));
        }
        deckB.syncLocked = true;
        deckB.syncAlignDownbeat = true;
        deckB.playing = true;
      } else if (action.kind === "engage_loop_a") {
        this.decks.A.loopActive = true;
        this.decks.A.loopInMs = action.loopInMs ?? null;
        this.decks.A.loopOutMs = action.loopOutMs ?? null;
      } else {
        this.decks.A.loopActive = false;
        this.decks.A.loopInMs = null;
        this.decks.A.loopOutMs = null;
      }
    }

    for (const ramp of this.activeRamps) {
      if (ramp.completed) continue;
      const trigDeck = this.decks[ramp.triggerDeck];
      if (!ramp.started) {
        if (trigDeck.playing && trigDeck.samplePos >= ramp.triggerFrame) {
          ramp.started = true;
          ramp.startClockFrame = this.decks[ramp.clockDeck].samplePos;
          stateChanged = true;
        } else {
          continue;
        }
      }

      const clockDeck = this.decks[ramp.clockDeck];
      const elapsed = Math.max(0, clockDeck.samplePos - ramp.startClockFrame);
      const t = ramp.durationFrames <= 0 ? 1 : Math.min(1, elapsed / ramp.durationFrames);
      const w = evalRampCurve(ramp.curve, t);
      const value = ramp.startValue + (ramp.endValue - ramp.startValue) * w;
      const killed = t <= 0 ? ramp.killStart : t >= 1 ? ramp.killEnd : value <= -59.5;
      this.applyRampValue(this.decks[ramp.deck], ramp.param, value, killed);

      if (t >= 1) {
        ramp.completed = true;
        stateChanged = true;
      }
    }

    const anyRemaining =
      this.activeRamps.some((r) => !r.completed) || this.scheduledActions.some((a) => !a.executed);
    if (!anyRemaining) {
      const finishedGroup = this.activeAutomationGroup;
      this.activeAutomationGroup = 0;
      this.activeRamps = [];
      this.scheduledActions = [];
      this.automationSequence += 1;
      if (this.auditionSession !== null && this.auditionSession.status === "playing") {
        const markDone = (
          curves: readonly AutomationCurveSegmentDto[],
        ): AutomationCurveSegmentDto[] =>
          curves.map((c) =>
            c.visual_state === "active" || c.visual_state === "ghost_pending"
              ? { ...c, visual_state: "completed" as const }
              : c,
          );
        this.auditionSession = {
          ...this.auditionSession,
          status: "completed",
          curves_a: markDone(this.auditionSession.curves_a),
          curves_b: markDone(this.auditionSession.curves_b),
        };
        this.emitAuditionEvent({
          kind: "blend_completed",
          session_id: this.auditionSession.session_id,
          automation_group_id: finishedGroup,
        });
      }
    } else if (stateChanged) {
      this.automationSequence += 1;
    }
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

    this.stepAutomation();

    const deckATel = this.deckToTelemetry("A", this.decks.A);
    const deckBTel = this.deckToTelemetry("B", this.decks.B);
    const gainA = Math.min(1, 1 - Math.max(0, this.crossfader));
    const gainB = Math.min(1, 1 + Math.min(0, this.crossfader));
    const masterLin = this.masterGainDb <= -60 ? 0 : 10 ** (this.masterGainDb / 20);
    const masterL = Math.min(1, (deckATel.vuLeft * gainA + deckBTel.vuLeft * gainB) * masterLin);
    const masterR = Math.min(1, (deckATel.vuRight * gainA + deckBTel.vuRight * gainB) * masterLin);

    const activeRampCount = this.activeRamps.filter((r) => !r.completed && r.started).length;
    const pendingActionCount =
      this.activeRamps.filter((r) => !r.completed && !r.started).length +
      this.scheduledActions.filter((a) => !a.executed).length;

    // Exercise the exact 280-byte ODJT V2 wire codec on every preview telemetry tick!
    const rawV2 = encodeTelemetryFrameV2({
      hostTimestampNs: BigInt(Math.round(nowMs * 1_000_000)),
      outputSampleRateHz: 48_000,
      crossfader: this.crossfader,
      masterVuLeft: masterL,
      masterVuRight: masterR,
      masterGainDb: this.masterGainDb,
      masterMonitorDuckDb: this.masterMonitorDuckDb,
      activeAutomationGroup: this.activeAutomationGroup,
      activeRampCount: Math.min(32, activeRampCount),
      pendingActionCount: Math.min(32, pendingActionCount),
      crossfaderAutomated: false,
      masterGainAutomated: false,
      monitorDuckActive: this.masterMonitorDuckDb < -0.5,
      undoAvailable: this.undoStack.length > 0,
      automationSequence: this.automationSequence,
      deckA: deckATel,
      deckB: deckBTel,
    });
    return parseTelemetryFrame(rawV2, nowMs);
  }

  private evaluateModeCompat(
    trackA: TrackDto,
    trackB: TrackDto,
    targetBpm: number,
    keyLockEnabled: boolean,
  ): ModeCompatDto {
    const bpmA = Math.max(40, trackA.bpm ?? 128);
    const bpmB = Math.max(40, trackB.bpm ?? 128);
    const rateB = targetBpm / bpmB;
    const pitchPct = (rateB - 1) * 100;
    const pitchKey = computeEffectivePitchKey(
      trackB.key_camelot,
      trackB.key_classic,
      rateB,
      keyLockEnabled,
    );
    const harmonic = evaluateHarmonicRelation(trackA.key_camelot, pitchKey.effectiveCamelot);
    const stretchExcess = keyLockEnabled ? Math.max(0, Math.abs(pitchPct) - 6.0) : 0;
    const feasible = keyLockEnabled
      ? Math.abs(pitchPct) <= 8.0
      : !pitchKey.inDeadZone && Math.abs(pitchKey.semitoneShift) <= 2;

    const rawScore =
      harmonic.score -
      Math.round(Math.abs(pitchPct) * 1.4) -
      Math.round(stretchExcess * 6) -
      (pitchKey.inDeadZone ? 35 : 0);
    const score = Math.max(10, Math.min(100, rawScore));

    const keyDisplay = pitchKey.effectiveCamelot ?? "--";
    const summaryBadge = keyLockEnabled
      ? `${targetBpm.toFixed(1)} BPM · KL ON → ${keyDisplay} (${pitchPct >= 0 ? "+" : ""}${pitchPct.toFixed(1)}%)`
      : pitchKey.inDeadZone
        ? `${targetBpm.toFixed(1)} BPM · KL OFF DEAD ZONE (${formatCents(pitchKey.detuneCents)})`
        : `${targetBpm.toFixed(1)} BPM · KL OFF → ${keyDisplay} (${formatCents(pitchKey.detuneCents)})`;

    return {
      key_lock_enabled: keyLockEnabled,
      feasible,
      transition_mode: Math.abs(targetBpm - bpmA) > 2.5 ? "tempo_glide" : "beatmatched_blend",
      track_a_effective_bpm: targetBpm,
      track_b_effective_bpm: targetBpm,
      track_b_pitch_percent: Number(pitchPct.toFixed(2)),
      semitone_shift: pitchKey.semitoneShift,
      detune_cents: Number(pitchKey.detuneCents.toFixed(1)),
      in_dead_zone: pitchKey.inDeadZone,
      effective_key_camelot: pitchKey.effectiveCamelot,
      effective_key_classic: pitchKey.effectiveClassic,
      harmonic_relation: harmonic.relation,
      score_0_100: score,
      summary_badge: summaryBadge,
    };
  }

  private compileRecipeCurves(
    trackA: TrackDto,
    gridA: BeatGridDto,
    trackB: TrackDto,
    gridB: BeatGridDto,
    recipe: TransitionRecipeDto,
    groupId: number,
    visualState: CurveVisualStateDto,
  ): { curvesA: AutomationCurveSegmentDto[]; curvesB: AutomationCurveSegmentDto[] } {
    const startBeatA = recipe.mix_out_bar_a * 4;
    const startBeatB = recipe.mix_in_bar_b * 4;
    const overlapBeats = Math.max(4, recipe.blend_bars * 4);
    const swapBeats =
      recipe.bass_swap_offset_bars !== null
        ? Math.min(overlapBeats - 1, Math.max(4, recipe.bass_swap_offset_bars * 4))
        : Math.floor(overlapBeats / 2);

    const makeSeg = (
      deck: DeckIdDto,
      param: DeckAutomationParamDto,
      relStart: number,
      relEnd: number,
      startVal: number,
      endVal: number,
      curve: RampCurveDto,
      milestone: string | null = null,
      killStart = false,
      killEnd = false,
    ): AutomationCurveSegmentDto => {
      const track = deck === "A" ? trackA : trackB;
      const grid = deck === "A" ? gridA : gridB;
      const baseBeat = deck === "A" ? startBeatA : startBeatB;
      const absStart = baseBeat + relStart;
      const absEnd = baseBeat + Math.max(relStart, relEnd);
      const startFrame = this.beatToFrame(track, grid, absStart);
      const endFrame = Math.max(startFrame, this.beatToFrame(track, grid, absEnd));
      const startMs = this.beatToMs(track, grid, absStart);
      const endMs = Math.max(startMs, this.beatToMs(track, grid, absEnd));
      return {
        group_id: groupId,
        deck,
        param,
        start_frame: startFrame,
        end_frame: endFrame,
        start_ms: startMs,
        end_ms: endMs,
        start_value: startVal,
        end_value: endVal,
        kill_start: killStart,
        kill_end: killEnd,
        curve,
        visual_state: visualState,
        milestone_label: milestone,
      };
    };

    const curvesA: AutomationCurveSegmentDto[] = [];
    const curvesB: AutomationCurveSegmentDto[] = [];

    // Fader curves
    if (recipe.archetype === "drop_swap" || recipe.archetype === "breakdown_cut") {
      curvesA.push(
        makeSeg("A", "fader", swapBeats, swapBeats + 1, 1.0, 0.0, "step_at_end", "DROP CUT"),
      );
      curvesB.push(
        makeSeg("B", "fader", swapBeats, swapBeats + 1, 0.0, 1.0, "step_at_end", "DROP CUT"),
      );
    } else {
      curvesB.push(
        makeSeg(
          "B",
          "fader",
          0,
          Math.max(4, Math.floor(overlapBeats * 0.4)),
          0.0,
          1.0,
          "equal_power",
        ),
      );
      curvesA.push(
        makeSeg(
          "A",
          "fader",
          Math.max(4, Math.floor(overlapBeats * 0.55)),
          overlapBeats,
          1.0,
          0.0,
          "equal_power",
        ),
      );
    }

    // Bass Swap curves
    if (recipe.bass_swap_offset_bars !== null) {
      const swapDur = Math.min(4, Math.max(1, Math.floor(overlapBeats / 8)));
      curvesA.push(
        makeSeg(
          "A",
          "eq_low",
          swapBeats,
          swapBeats + swapDur,
          0,
          -60,
          "s_curve",
          "LOW SWAP",
          false,
          true,
        ),
      );
      curvesB.push(makeSeg("B", "eq_low", 0, swapBeats, -60, -60, "linear", null, true, true));
      curvesB.push(
        makeSeg(
          "B",
          "eq_low",
          swapBeats,
          swapBeats + swapDur,
          -60,
          0,
          "s_curve",
          "LOW SWAP",
          true,
          false,
        ),
      );
    }

    // Mid-band vocal scoop on Deck B
    if (recipe.eq_mid_scoop_b_db < -0.5) {
      curvesB.push(
        makeSeg(
          "B",
          "eq_mid",
          0,
          swapBeats,
          recipe.eq_mid_scoop_b_db,
          recipe.eq_mid_scoop_b_db,
          "linear",
          "MID SCOOP",
        ),
      );
      curvesB.push(
        makeSeg(
          "B",
          "eq_mid",
          swapBeats,
          Math.min(overlapBeats, swapBeats + 8),
          recipe.eq_mid_scoop_b_db,
          0,
          "linear",
        ),
      );
    }

    // Filter sweeps
    if (Math.abs(recipe.filter_sweep_a) > 0.02) {
      curvesA.push(
        makeSeg(
          "A",
          "filter",
          0,
          overlapBeats,
          0,
          recipe.filter_sweep_a,
          "ease_in",
          recipe.filter_sweep_a > 0 ? "HPF WASHOUT" : "LPF CUT",
        ),
      );
    }
    if (Math.abs(recipe.filter_sweep_b) > 0.02) {
      curvesB.push(
        makeSeg(
          "B",
          "filter",
          0,
          Math.max(4, swapBeats),
          recipe.filter_sweep_b,
          0,
          "ease_out",
          recipe.filter_sweep_b < 0 ? "LPF REVEAL" : "HPF IN",
        ),
      );
    }

    // Optional BPM glide
    if (recipe.bpm_glide_bars > 0) {
      const bpmA = Math.max(40, trackA.bpm ?? 128);
      const targetRatio = Math.max(0.5, Math.min(2.0, recipe.target_bpm / bpmA));
      curvesA.push(
        makeSeg(
          "A",
          "pitch_ratio",
          0,
          recipe.bpm_glide_bars * 4,
          1.0,
          targetRatio,
          "s_curve",
          "BPM GLIDE",
        ),
      );
    }

    return { curvesA, curvesB };
  }

  private lintRecipe(
    trackA: TrackDto,
    mirA: TrackMirDetailDto,
    _trackB: TrackDto,
    mirB: TrackMirDetailDto,
    recipe: TransitionRecipeDto,
    compatOff: ModeCompatDto,
  ): TransitionLintDto[] {
    const diags: TransitionLintDto[] = [];
    const totalBarsA = Math.max(
      16,
      Math.floor(((trackA.duration_ms / 1000) * ((trackA.bpm ?? 128) / 60)) / 4),
    );

    if (
      mirA.vocal_class !== "instrumental" &&
      mirB.vocal_class !== "instrumental" &&
      recipe.eq_mid_scoop_b_db > -6
    ) {
      diags.push({
        code: "e001_vocal_clash",
        severity: "error",
        message: "Potential vocal overlap in blend window; scoop incoming Mid EQ by -12 dB.",
        start_rel_beat: 0,
        end_rel_beat: Math.max(4, Math.floor(recipe.blend_bars * 2)),
        offending_beats: Math.max(4, Math.floor(recipe.blend_bars * 2)),
        auto_fix_label: "Apply -12 dB Mid Scoop",
        auto_fix_recipe: {
          ...recipe,
          archetype: "vocal_mid_scoop",
          eq_mid_scoop_b_db: -12,
        },
      });
    }

    if (
      recipe.bass_swap_offset_bars === null &&
      recipe.archetype !== "drop_swap" &&
      recipe.archetype !== "breakdown_cut"
    ) {
      diags.push({
        code: "e002_sub_bass_overlap",
        severity: "error",
        message: "Both sub-bass bands active simultaneously; insert midpoint Bass Swap.",
        start_rel_beat: 0,
        end_rel_beat: recipe.blend_bars * 4,
        offending_beats: recipe.blend_bars * 4,
        auto_fix_label: "Insert Midpoint Bass Swap",
        auto_fix_recipe: {
          ...recipe,
          bass_swap_offset_bars: Math.max(4, Math.floor(recipe.blend_bars / 2)),
        },
      });
    }

    if (!recipe.key_lock_b && compatOff.in_dead_zone) {
      diags.push({
        code: "e005_pitch_or_detune_limit",
        severity: "error",
        message: `Key Lock OFF detunes Track B by ${formatCents(compatOff.detune_cents)} (quarter-tone dead zone).`,
        start_rel_beat: null,
        end_rel_beat: null,
        offending_beats: recipe.blend_bars * 4,
        auto_fix_label: "Switch to Key Lock ON",
        auto_fix_recipe: {
          ...recipe,
          key_lock_b: true,
        },
      });
    }

    if (
      recipe.mix_out_bar_a + recipe.blend_bars > totalBarsA &&
      recipe.outro_loop_a_bars === null
    ) {
      diags.push({
        code: "w007_tail_overrun",
        severity: "warning",
        message: "Transition overruns outgoing track tail without an Outro Active Loop.",
        start_rel_beat: Math.max(0, (totalBarsA - recipe.mix_out_bar_a) * 4),
        end_rel_beat: recipe.blend_bars * 4,
        offending_beats: (recipe.mix_out_bar_a + recipe.blend_bars - totalBarsA) * 4,
        auto_fix_label: "Enable 8-Bar Outro Loop",
        auto_fix_recipe: {
          ...recipe,
          archetype: "outro_active_loop",
          transition_mode: "loop_bridge",
          outro_loop_a_bars: 8,
        },
      });
    }

    return diags;
  }

  private buildDefaultRecipes(
    _trackA: TrackDto,
    mirA: TrackMirDetailDto,
    _trackB: TrackDto,
    mirB: TrackMirDetailDto,
    targetBpm: number,
    recommendedKeyLock: boolean,
  ): TransitionRecipeDto[] {
    const mixOutBar = Math.max(8, Math.min(mirA.outro_mix_start_bar, 64));
    const mixInBar = mirB.intro_mix_start_bar;

    const bassSwap: TransitionRecipeDto = {
      archetype: "bass_swap",
      transition_mode: "beatmatched_blend",
      mix_out_bar_a: mixOutBar,
      mix_in_bar_b: mixInBar,
      blend_bars: 16,
      bass_swap_offset_bars: 8,
      key_lock_b: recommendedKeyLock,
      target_bpm: targetBpm,
      bpm_glide_bars: 0,
      outro_loop_a_bars: null,
      eq_mid_scoop_b_db: 0,
      filter_sweep_a: 0,
      filter_sweep_b: 0,
      overrides: [],
      label: "Classic 16-Bar Bass Swap",
      rationale: "Phrase-aligned equal-power fader crossfade with Bar 9 sub-bass isolator swap.",
    };

    const outroLoop: TransitionRecipeDto = {
      archetype: "outro_active_loop",
      transition_mode: "loop_bridge",
      mix_out_bar_a: mixOutBar,
      mix_in_bar_b: mixInBar,
      blend_bars: 16,
      bass_swap_offset_bars: 8,
      key_lock_b: recommendedKeyLock,
      target_bpm: targetBpm,
      bpm_glide_bars: 0,
      outro_loop_a_bars: 8,
      eq_mid_scoop_b_db: -9,
      filter_sweep_a: 0.45,
      filter_sweep_b: 0,
      overrides: [],
      label: "Outro Active Loop Bridge",
      rationale: "Locks an 8-bar outgoing drum loop bed while sculpting the incoming intro.",
    };

    const vocalScoop: TransitionRecipeDto = {
      archetype: "vocal_mid_scoop",
      transition_mode: "beatmatched_blend",
      mix_out_bar_a: mixOutBar,
      mix_in_bar_b: mixInBar,
      blend_bars: 16,
      bass_swap_offset_bars: 8,
      key_lock_b: recommendedKeyLock,
      target_bpm: targetBpm,
      bpm_glide_bars: 0,
      outro_loop_a_bars: null,
      eq_mid_scoop_b_db: -12,
      filter_sweep_a: 0.55,
      filter_sweep_b: -0.35,
      overrides: [],
      label: "Vocal Mid-Scoop + Filter",
      rationale:
        "Clears 300 Hz–3.5 kHz vocal masking with -12 dB mid scoop and subtle HPF washout.",
    };

    return [outroLoop, bassSwap, vocalScoop];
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

  getTrackMir(trackId: number): Promise<TrackMirDetailDto> {
    const track = this.tracks.find((t) => t.id === trackId);
    if (track === undefined) {
      return Promise.reject(new Error(`Track ${String(trackId)} not found`));
    }
    const { mir } = this.ensureTrackArtifacts(track);
    return Promise.resolve({
      ...mir,
      phrases: [...mir.phrases],
      vocal_spans: [...mir.vocal_spans],
    });
  }

  setTrackBarOne(
    trackId: number,
    timeMs: number,
    timeUs: number,
  ): Promise<BarOneReanchorResultDto> {
    const track = this.tracks.find((t) => t.id === trackId);
    if (track === undefined) {
      return Promise.reject(new Error(`Track ${String(trackId)} not found`));
    }
    const { grid, mir } = this.ensureTrackArtifacts(track);
    const targetUs = timeMs * 1000 + timeUs;
    let nearestIdx = 0;
    let bestDiff = Number.POSITIVE_INFINITY;
    for (let i = 0; i < grid.entries.length; i += 1) {
      const e = grid.entries[i];
      if (e === undefined) continue;
      const diff = Math.abs(e.time_ms * 1000 + e.time_us - targetUs);
      if (diff < bestDiff) {
        bestDiff = diff;
        nearestIdx = i;
      }
    }
    const beatNumOffset = ((nearestIdx % 4) + 4) % 4;
    const updatedGrid: BeatGridDto = {
      ...grid,
      beat_num_offset: beatNumOffset,
      entries: grid.entries.map((entry, idx) => ({
        ...entry,
        beat_num: ((((idx - nearestIdx) % 4) + 4) % 4) + 1,
      })),
    };
    this.beatGrids.set(trackId, updatedGrid);

    const { phrases, vocalSpans } = buildPhrasesForTrack(
      track,
      updatedGrid,
      Math.floor(nearestIdx / 4) % 4,
    );
    const updatedMir: TrackMirDetailDto = {
      ...mir,
      bar_one_verified: true,
      needs_bar_one_check: false,
      phrase_confidence_x1000: Math.max(910, mir.phrase_confidence_x1000),
      phrases,
      vocal_spans: vocalSpans,
    };
    this.mirMap.set(trackId, updatedMir);

    let syncedDecks = 0;
    if (this.decks.A.trackId === trackId) syncedDecks += 1;
    if (this.decks.B.trackId === trackId) syncedDecks += 1;

    return Promise.resolve({
      beat_grid: updatedGrid,
      mir: updatedMir,
      synced_decks: syncedDecks,
      anlz_patched: true,
    });
  }

  computeTransitionPreview(req: TransitionPreviewRequestDto): Promise<TransitionPreviewDto> {
    const trackA = this.tracks.find((t) => t.id === req.track_a_id);
    const trackB = this.tracks.find((t) => t.id === req.track_b_id);
    if (trackA === undefined || trackB === undefined) {
      return Promise.reject(new Error("Track A or Track B not found for transition preview"));
    }
    const artA = this.ensureTrackArtifacts(trackA);
    const artB = this.ensureTrackArtifacts(trackB);
    const targetBpm = req.target_bpm ?? req.recipe_override?.target_bpm ?? trackA.bpm ?? 128;

    const compatOn = this.evaluateModeCompat(trackA, trackB, targetBpm, true);
    const compatOff = this.evaluateModeCompat(trackA, trackB, targetBpm, false);
    const recommendedKeyLock =
      compatOn.feasible && (!compatOff.feasible || compatOn.score_0_100 >= compatOff.score_0_100);

    const recipes = this.buildDefaultRecipes(
      trackA,
      artA.mir,
      trackB,
      artB.mir,
      targetBpm,
      recommendedKeyLock,
    );
    const activeRecipe = req.recipe_override ?? recipes[0];
    if (activeRecipe === undefined) {
      return Promise.reject(new Error("Failed to construct transition recipe"));
    }

    const { curvesA, curvesB } = this.compileRecipeCurves(
      trackA,
      artA.grid,
      trackB,
      artB.grid,
      activeRecipe,
      0,
      "planned",
    );
    const diagnostics = this.lintRecipe(
      trackA,
      artA.mir,
      trackB,
      artB.mir,
      activeRecipe,
      compatOff,
    );

    return Promise.resolve({
      style_profile_id: req.style_profile_id ?? "house_marathon",
      target_bpm: activeRecipe.target_bpm,
      compat_key_lock_on: compatOn,
      compat_key_lock_off: compatOff,
      recommended_key_lock: recommendedKeyLock,
      recipes,
      active_recipe: activeRecipe,
      curves_a: curvesA,
      curves_b: curvesB,
      diagnostics,
    });
  }

  async stageAuditionBlend(req: StageAuditionRequestDto): Promise<AuditionSessionDto> {
    const trackA = this.tracks.find((t) => t.id === req.track_a_id);
    const trackB = this.tracks.find((t) => t.id === req.track_b_id);
    if (trackA === undefined || trackB === undefined) {
      throw new Error("Track A or Track B not found for audition blend");
    }

    if (this.auditionSession === null) {
      this.bookmark0 = {
        deckA: cloneDeckState(this.decks.A),
        deckB: cloneDeckState(this.decks.B),
        crossfader: this.crossfader,
        masterGainDb: this.masterGainDb,
      };
    }

    this.activeRamps = [];
    this.scheduledActions = [];
    this.activeAutomationGroup = 0;

    if (this.decks.A.trackId !== trackA.id) {
      await this.loadDeck("A", trackA.id);
    }
    if (this.decks.B.trackId !== trackB.id) {
      await this.loadDeck("B", trackB.id);
    }

    const artA = this.ensureTrackArtifacts(trackA);
    const artB = this.ensureTrackArtifacts(trackB);
    const preRollBars = Math.max(0, Math.min(32, req.pre_roll_bars));
    const mixOutBeatA = req.recipe.mix_out_bar_a * 4;
    const preRollBeatA = Math.max(0, mixOutBeatA - preRollBars * 4);
    const mixInBeatB = req.recipe.mix_in_bar_b * 4;

    const preRollFrameA = this.beatToFrame(trackA, artA.grid, preRollBeatA);
    const mixOutFrameA = this.beatToFrame(trackA, artA.grid, mixOutBeatA);
    const mixInFrameB = this.beatToFrame(trackB, artB.grid, mixInBeatB);

    const deckA = this.decks.A;
    const deckB = this.decks.B;
    deckA.samplePos = preRollFrameA;
    deckA.playing = false;
    deckA.loopActive = false;
    deckA.loopInMs = null;
    deckA.loopOutMs = null;
    deckA.fader = 1.0;
    deckA.eqLow = 0;
    deckA.eqMid = 0;
    deckA.eqHigh = 0;
    deckA.eqLowKill = false;
    deckA.eqMidKill = false;
    deckA.eqHighKill = false;
    deckA.filterPosition = 0;
    const bpmA = Math.max(40, trackA.bpm ?? 128);
    deckA.playbackRate = Math.max(0.5, Math.min(2.0, req.recipe.target_bpm / bpmA));

    deckB.samplePos = mixInFrameB;
    deckB.playing = false;
    deckB.keyLock = req.recipe.key_lock_b;
    deckB.fader = 0.0;
    deckB.eqLow = req.recipe.bass_swap_offset_bars !== null ? -60 : 0;
    deckB.eqLowKill = req.recipe.bass_swap_offset_bars !== null;
    deckB.eqMid = req.recipe.eq_mid_scoop_b_db;
    deckB.eqMidKill = req.recipe.eq_mid_scoop_b_db <= -59.5;
    deckB.eqHigh = 0;
    deckB.eqHighKill = false;
    deckB.filterPosition = req.recipe.filter_sweep_b;
    const bpmB = Math.max(40, trackB.bpm ?? 128);
    deckB.playbackRate = Math.max(0.5, Math.min(2.0, req.recipe.target_bpm / bpmB));

    const compatOn = this.evaluateModeCompat(trackA, trackB, req.recipe.target_bpm, true);
    const compatOff = this.evaluateModeCompat(trackA, trackB, req.recipe.target_bpm, false);
    const { curvesA, curvesB } = this.compileRecipeCurves(
      trackA,
      artA.grid,
      trackB,
      artB.grid,
      req.recipe,
      0,
      "ghost_pending",
    );
    const diagnostics = this.lintRecipe(trackA, artA.mir, trackB, artB.mir, req.recipe, compatOff);

    const session: AuditionSessionDto = {
      session_id: this.auditionSession?.session_id ?? `audition-${String(Date.now())}`,
      automation_group_id: 0,
      status: "staged",
      track_a_id: trackA.id,
      track_b_id: trackB.id,
      pre_roll_bars: preRollBars,
      style_profile_id: req.style_profile_id ?? "house_marathon",
      deck_a_pre_roll_frame: preRollFrameA,
      deck_a_mix_out_frame: mixOutFrameA,
      deck_b_mix_in_frame: mixInFrameB,
      recipe: req.recipe,
      compat_key_lock_on: compatOn,
      compat_key_lock_off: compatOff,
      curves_a: curvesA,
      curves_b: curvesB,
      diagnostics,
      can_restore_previous: this.bookmark0 !== null,
    };
    this.auditionSession = session;
    this.automationSequence += 1;
    return session;
  }

  playAuditionBlend(): Promise<AuditionSessionDto> {
    const prev = this.auditionSession;
    if (prev === null) {
      return Promise.reject(new Error("No audition blend staged"));
    }
    const trackA = this.tracks.find((t) => t.id === prev.track_a_id);
    const trackB = this.tracks.find((t) => t.id === prev.track_b_id);
    if (trackA === undefined || trackB === undefined) {
      return Promise.reject(new Error("Audition tracks missing"));
    }
    const artA = this.ensureTrackArtifacts(trackA);
    const artB = this.ensureTrackArtifacts(trackB);

    const groupId = this.nextAutomationGroupId++;
    this.undoStack.push({
      groupId,
      label: `Audition ${prev.recipe.archetype}`,
      snapshot: {
        deckA: cloneDeckState(this.decks.A),
        deckB: cloneDeckState(this.decks.B),
        crossfader: this.crossfader,
        masterGainDb: this.masterGainDb,
      },
      prevSession: prev,
    });
    if (this.undoStack.length > 32) {
      this.undoStack.shift();
    }

    const { curvesA, curvesB } = this.compileRecipeCurves(
      trackA,
      artA.grid,
      trackB,
      artB.grid,
      prev.recipe,
      groupId,
      "active",
    );

    const mixOutFrame = prev.deck_a_mix_out_frame;
    const actions: SimScheduledAction[] = [
      {
        groupId,
        triggerDeck: "A",
        triggerFrame: mixOutFrame,
        kind: "start_deck_b",
        frameArg: prev.deck_b_mix_in_frame,
        keyLockArg: prev.recipe.key_lock_b,
        executed: false,
      },
    ];

    if (prev.recipe.outro_loop_a_bars !== null && prev.recipe.outro_loop_a_bars > 0) {
      const startBeat = prev.recipe.mix_out_bar_a * 4;
      const loopBeats = prev.recipe.outro_loop_a_bars * 4;
      const inMs = this.beatToMs(trackA, artA.grid, startBeat);
      const outMs = this.beatToMs(trackA, artA.grid, startBeat + loopBeats);
      actions.push({
        groupId,
        triggerDeck: "A",
        triggerFrame: mixOutFrame,
        kind: "engage_loop_a",
        loopInMs: inMs,
        loopOutMs: Math.max(inMs + 100, outMs),
        executed: false,
      });
      const exitFrameB = this.beatToFrame(
        trackB,
        artB.grid,
        prev.recipe.mix_in_bar_b * 4 + prev.recipe.blend_bars * 4,
      );
      actions.push({
        groupId,
        triggerDeck: "B",
        triggerFrame: exitFrameB,
        kind: "exit_loop_a",
        executed: false,
      });
    }

    const ramps: SimRamp[] = [];
    for (const seg of [...curvesA, ...curvesB]) {
      const isAtMixOut =
        (seg.deck === "A" && seg.start_frame <= mixOutFrame) ||
        (seg.deck === "B" && seg.start_frame <= prev.deck_b_mix_in_frame);
      ramps.push({
        groupId,
        deck: seg.deck,
        param: seg.param,
        clockDeck: seg.deck,
        triggerDeck: isAtMixOut ? "A" : seg.deck,
        triggerFrame: isAtMixOut ? mixOutFrame : seg.start_frame,
        durationFrames: Math.max(1, seg.end_frame - seg.start_frame),
        startValue: seg.start_value,
        endValue: seg.end_value,
        killStart: seg.kill_start,
        killEnd: seg.kill_end,
        curve: seg.curve,
        started: false,
        startClockFrame: 0,
        completed: false,
      });
    }

    this.activeAutomationGroup = groupId;
    this.activeRamps = ramps;
    this.scheduledActions = actions;
    this.decks.A.playing = true;
    this.automationSequence += 1;

    const updated: AuditionSessionDto = {
      ...prev,
      automation_group_id: groupId,
      status: "playing",
      curves_a: curvesA,
      curves_b: curvesB,
    };
    this.auditionSession = updated;
    return Promise.resolve(updated);
  }

  async rewindAuditionBlend(preRollBars: number | null): Promise<AuditionSessionDto> {
    const prev = this.auditionSession;
    if (prev === null) {
      throw new Error("No active audition blend to rewind");
    }
    await this.stageAuditionBlend({
      track_a_id: prev.track_a_id,
      track_b_id: prev.track_b_id,
      recipe: prev.recipe,
      pre_roll_bars: preRollBars ?? prev.pre_roll_bars,
      style_profile_id: prev.style_profile_id,
    });
    return this.playAuditionBlend();
  }

  async updateAuditionRecipe(recipe: TransitionRecipeDto): Promise<AuditionSessionDto> {
    const prev = this.auditionSession;
    if (prev === null) {
      throw new Error("No active audition blend to update");
    }
    const wasPlaying = prev.status === "playing";
    const staged = await this.stageAuditionBlend({
      track_a_id: prev.track_a_id,
      track_b_id: prev.track_b_id,
      recipe,
      pre_roll_bars: prev.pre_roll_bars,
      style_profile_id: prev.style_profile_id,
    });
    return wasPlaying ? this.playAuditionBlend() : staged;
  }

  exitAuditionBlend(restoreDecks: boolean): Promise<void> {
    this.activeRamps = [];
    this.scheduledActions = [];
    this.activeAutomationGroup = 0;
    this.auditionSession = null;
    if (restoreDecks && this.bookmark0 !== null) {
      this.decks.A = cloneDeckState(this.bookmark0.deckA);
      this.decks.B = cloneDeckState(this.bookmark0.deckB);
      this.crossfader = this.bookmark0.crossfader;
      this.masterGainDb = this.bookmark0.masterGainDb;
    }
    this.bookmark0 = null;
    this.automationSequence += 1;
    return Promise.resolve();
  }

  previewBakeCues(req: BakeCuesRequestDto): Promise<BakeCuesPreviewDto> {
    let trackAId: number;
    let trackBId: number;
    let recipe: TransitionRecipeDto;
    if (req.target.kind === "audition_current") {
      if (this.auditionSession === null) {
        return Promise.reject(new Error("No active audition blend to bake"));
      }
      trackAId = this.auditionSession.track_a_id;
      trackBId = this.auditionSession.track_b_id;
      recipe = this.auditionSession.recipe;
    } else {
      trackAId = req.target.track_a_id;
      trackBId = req.target.track_b_id;
      recipe = req.target.recipe;
    }

    const trackA = this.tracks.find((t) => t.id === trackAId);
    const trackB = this.tracks.find((t) => t.id === trackBId);
    if (trackA === undefined || trackB === undefined) {
      return Promise.reject(new Error("Tracks not found for cue bake"));
    }

    const artA = this.ensureTrackArtifacts(trackA);
    const artB = this.ensureTrackArtifacts(trackB);
    const profile: HardwareTargetProfileDto = req.hardware_profile;
    const hotCap = profile === "rekordbox_desktop" ? 16 : 8;
    const memCap = 10;
    const actCap = 1;

    const buildTrackPlan = (
      track: TrackDto,
      existingCues: readonly CueRecordDto[],
      proposedInputs: readonly {
        kind: ProposedCueBakeItemDto["kind"];
        beatIndex: number;
        cue: CueInputDto;
      }[],
    ): TrackCueBakePlanDto => {
      const hotUsed = existingCues.filter((c) => c.slot.kind === "hot").length;
      const memoryUsed = existingCues.filter((c) => c.slot.kind === "memory").length;
      const existingActiveLoop = existingCues.find((c) => c.is_active_loop) ?? null;
      const activeLoopUsed = existingActiveLoop !== null ? 1 : 0;
      const usedHotSlots = new Set<number>(
        existingCues
          .filter(
            (c): c is CueRecordDto & { slot: { kind: "hot"; index: number } } =>
              c.slot.kind === "hot",
          )
          .map((c) => c.slot.index),
      );
      const findFreeHotSlot = (): number | null => {
        for (let s = 0; s < hotCap; s += 1) {
          if (!usedHotSlots.has(s)) return s;
        }
        return null;
      };

      const items: ProposedCueBakeItemDto[] = proposedInputs.map((prop, idx) => {
        const itemId = `bake-${String(track.id)}-${String(idx)}-${String(this.nextPreviewBakeId++)}`;
        let status: BakeItemStatusDto = { kind: "ready" };
        let existingCue: CueRecordDto | null = null;
        let allowedResolutions: BakeResolutionDto[] = ["apply", "skip"];
        let defaultResolution: BakeResolutionDto = "apply";
        let suggestedFreeHotSlot: number | null = null;

        if (prop.cue.is_active_loop && existingActiveLoop !== null) {
          status = {
            kind: "active_loop_collision",
            existing_in_time_ms: existingActiveLoop.in_time_ms,
            existing_comment: existingActiveLoop.comment,
          };
          existingCue = existingActiveLoop;
          allowedResolutions = ["replace_existing", "downgrade_to_memory_loop", "skip"];
          defaultResolution = "downgrade_to_memory_loop";
        } else if (prop.cue.slot.kind === "hot") {
          const slotIdx = prop.cue.slot.index;
          const colliding =
            existingCues.find((c) => c.slot.kind === "hot" && c.slot.index === slotIdx) ?? null;
          if (slotIdx >= hotCap) {
            suggestedFreeHotSlot = findFreeHotSlot();
            status = { kind: "cdj_pad_out_of_range", slot_index: slotIdx, max_hot_cues: hotCap };
            allowedResolutions =
              suggestedFreeHotSlot !== null ? ["relocate_to_next_free_slot", "skip"] : ["skip"];
            defaultResolution =
              suggestedFreeHotSlot !== null ? "relocate_to_next_free_slot" : "skip";
          } else if (colliding !== null) {
            suggestedFreeHotSlot = findFreeHotSlot();
            status = {
              kind: "hot_cue_slot_overwrite",
              slot_index: slotIdx,
              existing_in_time_ms: colliding.in_time_ms,
              existing_comment: colliding.comment,
            };
            existingCue = colliding;
            allowedResolutions =
              suggestedFreeHotSlot !== null
                ? ["replace_existing", "relocate_to_next_free_slot", "skip"]
                : ["replace_existing", "skip"];
            defaultResolution =
              suggestedFreeHotSlot !== null ? "relocate_to_next_free_slot" : "skip";
          }
        } else {
          const nearMem =
            existingCues.find(
              (c) => c.slot.kind === "memory" && Math.abs(c.in_time_ms - prop.cue.in_time_ms) <= 5,
            ) ?? null;
          if (nearMem !== null) {
            status = {
              kind: "memory_cue_time_collision",
              existing_in_time_ms: nearMem.in_time_ms,
              existing_comment: nearMem.comment,
            };
            existingCue = nearMem;
            allowedResolutions = ["replace_existing", "skip"];
            defaultResolution = "skip";
          } else if (memoryUsed >= memCap) {
            status = {
              kind: "slot_cap_exceeded",
              category: "memory_cue",
              existing_count: memoryUsed,
              proposed_count: memoryUsed + 1,
              cap: memCap,
            };
            allowedResolutions = ["skip"];
            defaultResolution = "skip";
          }
        }

        return {
          item_id: itemId,
          kind: prop.kind,
          beat_index: prop.beatIndex,
          cue: prop.cue,
          status,
          existing_cue: existingCue,
          allowed_resolutions: allowedResolutions,
          default_resolution: defaultResolution,
          suggested_free_hot_slot: suggestedFreeHotSlot,
        };
      });

      return {
        track_id: track.id,
        track_uuid: track.uuid,
        title: track.title,
        artist: track.artist,
        hot_used: hotUsed,
        hot_cap: hotCap,
        memory_used: memoryUsed,
        memory_cap: memCap,
        active_loop_used: activeLoopUsed,
        active_loop_cap: actCap,
        existing_active_loop: existingActiveLoop,
        has_conflicts: items.some((it) => it.status.kind !== "ready"),
        items,
      };
    };

    const red = REKORDBOX_MEMORY_PALETTE[1];
    const orange = REKORDBOX_MEMORY_PALETTE[2];
    const green = REKORDBOX_MEMORY_PALETTE[4];
    const aqua = REKORDBOX_MEMORY_PALETTE[5];

    const mixOutBeatA = recipe.mix_out_bar_a * 4;
    const mixOutMsA = this.beatToMs(trackA, artA.grid, mixOutBeatA);
    const outgoingProposals: {
      kind: ProposedCueBakeItemDto["kind"];
      beatIndex: number;
      cue: CueInputDto;
    }[] = [];

    if (recipe.outro_loop_a_bars !== null && recipe.outro_loop_a_bars > 0) {
      const loopBeats = recipe.outro_loop_a_bars * 4;
      const loopOutMs = this.beatToMs(trackA, artA.grid, mixOutBeatA + loopBeats);
      outgoingProposals.push({
        kind: "outro_active_loop",
        beatIndex: mixOutBeatA,
        cue: {
          slot: { kind: "memory" },
          is_active_loop: true,
          in_time_ms: mixOutMsA,
          in_time_us: 0,
          out_time_ms: Math.max(mixOutMsA + 250, loopOutMs),
          out_time_us: 0,
          color:
            red !== undefined
              ? { color_id: red.colorId, color_table_index: null, r: red.r, g: red.g, b: red.b }
              : null,
          comment: `Outro Loop (${String(loopBeats)} beats)`,
          loop_fraction: { numerator: loopBeats, denominator: 1 },
        },
      });
    } else {
      outgoingProposals.push({
        kind: "mix_out_memory",
        beatIndex: mixOutBeatA,
        cue: {
          slot: { kind: "memory" },
          is_active_loop: false,
          in_time_ms: mixOutMsA,
          in_time_us: 0,
          out_time_ms: null,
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
          comment: `Mix Out (${recipe.archetype})`,
          loop_fraction: null,
        },
      });
    }

    const mixInBeatB = recipe.mix_in_bar_b * 4;
    const mixInMsB = this.beatToMs(trackB, artB.grid, mixInBeatB);
    const incomingProposals: {
      kind: ProposedCueBakeItemDto["kind"];
      beatIndex: number;
      cue: CueInputDto;
    }[] = [
      {
        kind: "mix_in_memory",
        beatIndex: mixInBeatB,
        cue: {
          slot: { kind: "memory" },
          is_active_loop: false,
          in_time_ms: mixInMsB,
          in_time_us: 0,
          out_time_ms: null,
          out_time_us: 0,
          color:
            green !== undefined
              ? {
                  color_id: green.colorId,
                  color_table_index: null,
                  r: green.r,
                  g: green.g,
                  b: green.b,
                }
              : null,
          comment: `Mix In (${recipe.archetype})`,
          loop_fraction: null,
        },
      },
    ];

    if (recipe.bass_swap_offset_bars !== null) {
      const swapBeatB = mixInBeatB + recipe.bass_swap_offset_bars * 4;
      incomingProposals.push({
        kind: "swap_hot_cue",
        beatIndex: swapBeatB,
        cue: {
          slot: { kind: "hot", index: 0 },
          is_active_loop: false,
          in_time_ms: this.beatToMs(trackB, artB.grid, swapBeatB),
          in_time_us: 0,
          out_time_ms: null,
          out_time_us: 0,
          color:
            aqua !== undefined
              ? { color_id: 0, color_table_index: 30, r: aqua.r, g: aqua.g, b: aqua.b }
              : null,
          comment: "Bass Swap Pivot",
          loop_fraction: null,
        },
      });
    }

    const plans = [
      buildTrackPlan(trackA, artA.cues, outgoingProposals),
      buildTrackPlan(trackB, artB.cues, incomingProposals),
    ];

    let totalAdding = 0;
    let totalConflicts = 0;
    let totalOverCap = 0;
    for (const plan of plans) {
      for (const item of plan.items) {
        if (item.status.kind === "ready") {
          totalAdding += 1;
        } else {
          totalConflicts += 1;
          if (
            item.status.kind === "slot_cap_exceeded" ||
            item.status.kind === "cdj_pad_out_of_range"
          ) {
            totalOverCap += 1;
          }
        }
      }
    }

    const previewId = `preview-${String(this.nextPreviewBakeId++)}`;
    const preview: BakeCuesPreviewDto = {
      preview_id: previewId,
      hardware_profile: profile,
      tracks: plans,
      total_adding: totalAdding,
      total_conflicts: totalConflicts,
      total_over_cap: totalOverCap,
    };
    this.pendingBakePreviews.set(previewId, { preview });
    return Promise.resolve(preview);
  }

  confirmBakeCues(req: ConfirmBakeCuesRequestDto): Promise<BakeCuesResultDto> {
    const pending = this.pendingBakePreviews.get(req.preview_id);
    if (pending === undefined) {
      return Promise.reject(new Error(`Bake preview '${req.preview_id}' not found`));
    }

    const decisionByTrack = new Map<number, Map<string, BakeResolutionDto>>();
    for (const tr of req.resolutions) {
      const m = new Map<string, BakeResolutionDto>();
      for (const d of tr.item_decisions) {
        m.set(d.item_id, d.resolution);
      }
      decisionByTrack.set(tr.track_id, m);
    }

    let cuesWritten = 0;
    let cuesReplaced = 0;
    let cuesRelocated = 0;
    let cuesDowngraded = 0;
    let cuesSkipped = 0;
    const updatedTrackIds: number[] = [];

    for (const trackPlan of pending.preview.tracks) {
      const existing = [...(this.cues.get(trackPlan.track_id) ?? [])];
      const decisions = decisionByTrack.get(trackPlan.track_id);
      let trackTouched = false;

      for (const item of trackPlan.items) {
        const res = decisions?.get(item.item_id) ?? item.default_resolution;
        if (res === "skip") {
          cuesSkipped += 1;
          continue;
        }

        if (res === "apply") {
          existing.push({
            id: this.nextCueId++,
            track_id: trackPlan.track_id,
            ...item.cue,
          });
          cuesWritten += 1;
          trackTouched = true;
        } else if (res === "replace_existing") {
          const nextFiltered = existing.filter((c) => {
            if (item.cue.is_active_loop && c.is_active_loop) return false;
            if (
              item.cue.slot.kind === "hot" &&
              c.slot.kind === "hot" &&
              c.slot.index === item.cue.slot.index
            ) {
              return false;
            }
            if (
              item.cue.slot.kind === "memory" &&
              c.slot.kind === "memory" &&
              Math.abs(c.in_time_ms - item.cue.in_time_ms) <= 5
            ) {
              return false;
            }
            return true;
          });
          existing.length = 0;
          existing.push(...nextFiltered, {
            id: this.nextCueId++,
            track_id: trackPlan.track_id,
            ...item.cue,
          });
          cuesWritten += 1;
          cuesReplaced += 1;
          trackTouched = true;
        } else if (res === "relocate_to_next_free_slot") {
          const targetSlot = item.suggested_free_hot_slot;
          if (targetSlot !== null) {
            existing.push({
              id: this.nextCueId++,
              track_id: trackPlan.track_id,
              ...item.cue,
              slot: { kind: "hot", index: targetSlot },
            });
            cuesWritten += 1;
            cuesRelocated += 1;
            trackTouched = true;
          } else {
            cuesSkipped += 1;
          }
        } else {
          // downgrade_to_memory_loop
          const orange = REKORDBOX_MEMORY_PALETTE[2];
          existing.push({
            id: this.nextCueId++,
            track_id: trackPlan.track_id,
            ...item.cue,
            is_active_loop: false,
            color:
              orange !== undefined
                ? {
                    color_id: orange.colorId,
                    color_table_index: null,
                    r: orange.r,
                    g: orange.g,
                    b: orange.b,
                  }
                : item.cue.color,
          });
          cuesWritten += 1;
          cuesDowngraded += 1;
          trackTouched = true;
        }
      }

      if (trackTouched) {
        this.cues.set(trackPlan.track_id, existing);
        updatedTrackIds.push(trackPlan.track_id);
      }
    }

    this.pendingBakePreviews.delete(req.preview_id);
    return Promise.resolve({
      cues_written: cuesWritten,
      cues_replaced: cuesReplaced,
      cues_relocated: cuesRelocated,
      cues_downgraded: cuesDowngraded,
      cues_skipped: cuesSkipped,
      updated_track_ids: updatedTrackIds,
    });
  }

  abortAutomation(groupId: number | null): Promise<number> {
    const targetGroup = groupId ?? this.activeAutomationGroup;
    const cancelledRamps = this.activeRamps.filter(
      (r) => !r.completed && (groupId === null || r.groupId === groupId),
    ).length;
    const cancelledActions = this.scheduledActions.filter(
      (a) => !a.executed && (groupId === null || a.groupId === groupId),
    ).length;

    if (groupId === null || groupId === this.activeAutomationGroup) {
      this.activeRamps = [];
      this.scheduledActions = [];
      this.activeAutomationGroup = 0;
    } else {
      this.activeRamps = this.activeRamps.filter((r) => r.groupId !== groupId);
      this.scheduledActions = this.scheduledActions.filter((a) => a.groupId !== groupId);
    }

    if (this.auditionSession !== null && this.auditionSession.status === "playing") {
      const markAborted = (
        curves: readonly AutomationCurveSegmentDto[],
      ): AutomationCurveSegmentDto[] =>
        curves.map((c) =>
          c.visual_state === "active" || c.visual_state === "ghost_pending"
            ? { ...c, visual_state: "aborted" as const }
            : c,
        );
      this.auditionSession = {
        ...this.auditionSession,
        status: "aborted",
        curves_a: markAborted(this.auditionSession.curves_a),
        curves_b: markAborted(this.auditionSession.curves_b),
      };
    }

    if (targetGroup !== 0) {
      this.automationSequence += 1;
      this.emitAuditionEvent({
        kind: "automation_aborted",
        automation_group_id: targetGroup,
      });
    }

    return Promise.resolve(cancelledRamps + cancelledActions);
  }

  undoLastAutomation(): Promise<UndoAutomationResultDto> {
    const entry = this.undoStack.pop();
    if (entry === undefined) {
      return Promise.resolve({
        undone: false,
        label: null,
        remaining_depth: 0,
      });
    }

    this.activeRamps = [];
    this.scheduledActions = [];
    this.activeAutomationGroup = 0;
    this.decks.A = cloneDeckState(entry.snapshot.deckA);
    this.decks.B = cloneDeckState(entry.snapshot.deckB);
    this.crossfader = entry.snapshot.crossfader;
    this.masterGainDb = entry.snapshot.masterGainDb;
    if (entry.prevSession !== null) {
      this.auditionSession = entry.prevSession;
    }
    this.automationSequence += 1;

    this.emitAuditionEvent({
      kind: "automation_undone",
      remaining_depth: this.undoStack.length,
      label: entry.label,
    });

    return Promise.resolve({
      undone: true,
      label: entry.label,
      remaining_depth: this.undoStack.length,
    });
  }

  onAuditionState(handler: (event: AuditionStateEvent) => void): Promise<() => void> {
    this.auditionListeners.add(handler);
    return Promise.resolve(() => {
      this.auditionListeners.delete(handler);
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
        uuid: `00000000-0000-4000-8000-${String(newId).padStart(12, "0")}`,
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
    deck.syncLocked = false;
    deck.syncAlignDownbeat = false;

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
    this.preemptDeckParam(deckId, "pitch_ratio");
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

  deckSyncPhase(deckId: DeckIdDto): Promise<void> {
    const follower = this.decks[deckId];
    const leader = this.decks[deckId === "A" ? "B" : "A"];
    if (follower.originalBpmX100 > 0 && leader.originalBpmX100 > 0 && leader.trackId !== null) {
      const targetBpm = leader.originalBpmX100 * leader.playbackRate;
      follower.playbackRate = Math.max(0.5, Math.min(2.0, targetBpm / follower.originalBpmX100));
      follower.syncLocked = true;
      follower.syncAlignDownbeat = true;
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
    const prevLow = deck.eqLowKill ? -60 : deck.eqLow;
    const prevMid = deck.eqMidKill ? -60 : deck.eqMid;
    const prevHigh = deck.eqHighKill ? -60 : deck.eqHigh;
    deck.eqLow = low;
    deck.eqMid = mid;
    deck.eqHigh = high;
    deck.eqLowKill = low <= -48;
    deck.eqMidKill = mid <= -48;
    deck.eqHighKill = high <= -48;
    if (Math.abs(low - prevLow) > 0.05) this.preemptDeckParam(deckId, "eq_low");
    if (Math.abs(mid - prevMid) > 0.05) this.preemptDeckParam(deckId, "eq_mid");
    if (Math.abs(high - prevHigh) > 0.05) this.preemptDeckParam(deckId, "eq_high");
    return Promise.resolve();
  }

  mixerSetFilter(deckId: DeckIdDto, value: number): Promise<void> {
    this.decks[deckId].filterPosition = Math.max(-1, Math.min(1, value));
    this.preemptDeckParam(deckId, "filter");
    return Promise.resolve();
  }

  mixerSetFader(deckId: DeckIdDto, value: number): Promise<void> {
    this.decks[deckId].fader = Math.max(0, Math.min(1, value));
    this.preemptDeckParam(deckId, "fader");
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

  // Phase-2 Set IDE, Vibe-Pivot, Bridges, Keychain AI Settings, Stage-2 CLAP & Rig Traces
  listStyleProfiles(): Promise<StyleProfileSummaryDto[]> {
    return Promise.resolve(this.setIde.listStyleProfiles());
  }

  listSetPlans(): Promise<SetPlanSummaryDto[]> {
    return Promise.resolve(this.setIde.listSetPlans());
  }

  getSetPlanDetail(planId: string): Promise<SetPlanDetailDto> {
    return Promise.resolve(this.setIde.getSetPlanDetail(planId));
  }

  createSetPlan(request: CreateSetPlanRequest): Promise<SetPlanDetailDto> {
    return Promise.resolve(this.setIde.createSetPlan(request));
  }

  deleteSetPlan(planId: string): Promise<boolean> {
    return Promise.resolve(this.setIde.deleteSetPlan(planId));
  }

  solveSetArcPlan(request: SolveSetArcRequest): Promise<SetPlanDetailDto> {
    return Promise.resolve(this.setIde.solveSetArcPlan(request));
  }

  runSetIdeTurn(request: RunSetIdeTurnRequest): Promise<RunSetIdeTurnResultDto> {
    return this.setIde.runSetIdeTurn(request);
  }

  cancelSetIdeTurn(request: CancelSetIdeTurnRequest): Promise<boolean> {
    return Promise.resolve(this.setIde.cancelSetIdeTurn(request));
  }

  applySetProposal(request: ApplySetProposalRequest): Promise<SetPlanDetailDto> {
    return Promise.resolve(this.setIde.applySetProposal(request));
  }

  revertSetPlanRevision(request: RevertSetRevisionRequest): Promise<SetPlanDetailDto> {
    return Promise.resolve(this.setIde.revertSetPlanRevision(request));
  }

  toggleSetSlotPin(request: ToggleSetSlotPinRequest): Promise<SetPlanDetailDto> {
    return Promise.resolve(this.setIde.toggleSetSlotPin(request));
  }

  proposeVibePivot(request: PivotExploreRequest): Promise<PivotProposalsDto> {
    return Promise.resolve(this.setIde.proposeVibePivot(request));
  }

  findSetBridges(request: FindBridgeRequest): Promise<BridgePathsDto> {
    return Promise.resolve(this.setIde.findSetBridges(request));
  }

  stageSetTransitionAudition(
    request: StageSetTransitionAuditionRequest,
  ): Promise<AuditionSessionDto> {
    const pair = this.setIde.getTransitionPairForAudition(request.plan_id, request.from_slot);
    return this.stageAuditionBlend({
      track_a_id: pair.trackAId,
      track_b_id: pair.trackBId,
      recipe: pair.recipe,
      pre_roll_bars: request.pre_roll_bars ?? 4,
      style_profile_id: pair.styleProfileId,
    });
  }

  getAiSettings(): Promise<AiSettingsStatusDto> {
    return Promise.resolve(this.setIde.getAiSettings());
  }

  updateAiSettings(request: UpdateAiSettingsRequest): Promise<AiSettingsStatusDto> {
    return Promise.resolve(this.setIde.updateAiSettings(request));
  }

  deleteAiApiKey(provider: AiProviderKindDto): Promise<AiSettingsStatusDto> {
    return Promise.resolve(this.setIde.deleteAiApiKey(provider));
  }

  getEmbeddingStatus(): Promise<EmbeddingStatusDto> {
    return Promise.resolve(this.setIde.getEmbeddingStatus());
  }

  triggerEmbeddingBackfill(priorityPlaylistId: number | null): Promise<EmbeddingStatusDto> {
    return Promise.resolve(this.setIde.triggerEmbeddingBackfill(priorityPlaylistId));
  }

  listAiTraces(request: ListAiTracesRequest): Promise<AiTraceSummaryDto[]> {
    return Promise.resolve(this.setIde.listAiTraces(request));
  }

  getAiTraceDetail(traceId: string): Promise<AiTraceDetailDto> {
    return Promise.resolve(this.setIde.getAiTraceDetail(traceId));
  }

  submitTraceFeedback(request: SubmitTraceFeedbackRequest): Promise<AiTraceFeedbackDto> {
    return Promise.resolve(this.setIde.submitTraceFeedback(request));
  }

  exportTraceEvalCase(request: ExportTraceEvalCaseRequest): Promise<ExportTraceEvalCaseResultDto> {
    return Promise.resolve(this.setIde.exportTraceEvalCase(request));
  }

  onSetIdeAgentEvent(handler: (event: SetIdeAgentEventDto) => void): Promise<() => void> {
    return Promise.resolve(this.setIde.onSetIdeAgentEvent(handler));
  }

  onEmbeddingProgress(handler: (event: EmbeddingProgressEventDto) => void): Promise<() => void> {
    return Promise.resolve(this.setIde.onEmbeddingProgress(handler));
  }

  // Phase-3 Set-Prep Voice Copilot
  getVoiceStatus(): Promise<VoiceStatusDto> {
    return Promise.resolve(this.voice.getVoiceStatus());
  }

  startVoiceSession(request: StartVoiceSessionRequest): Promise<VoiceStatusDto> {
    return this.voice.startVoiceSession(request);
  }

  stopVoiceSession(): Promise<VoiceStatusDto> {
    return this.voice.stopVoiceSession();
  }

  voicePttDown(): Promise<void> {
    return this.voice.voicePttDown();
  }

  voicePttUp(): Promise<void> {
    return this.voice.voicePttUp();
  }

  setVoiceMode(request: SetVoiceModeRequest): Promise<VoiceStatusDto> {
    return this.voice.setVoiceMode(request);
  }

  setVoiceDuckPolicy(request: SetVoiceDuckPolicyRequest): Promise<VoiceStatusDto> {
    return this.voice.setVoiceDuckPolicy(request);
  }

  setVoiceReplyMode(request: SetVoiceReplyModeRequest): Promise<VoiceStatusDto> {
    return this.voice.setVoiceReplyMode(request);
  }

  sendVoiceTextTurn(request: SendVoiceTextTurnRequest): Promise<void> {
    return this.voice.sendVoiceTextTurn(request);
  }

  onVoiceHudEvent(handler: (event: VoiceHudEventDto) => void): Promise<() => void> {
    return Promise.resolve(this.voice.onVoiceHudEvent(handler));
  }
}

export function describeArchetype(archetype: TransitionArchetypeDto): string {
  switch (archetype) {
    case "bass_swap":
      return "Bass Swap";
    case "vocal_mid_scoop":
      return "Vocal Scoop";
    case "outro_active_loop":
      return "Outro Loop";
    case "hpf_washout":
      return "HPF Washout";
    case "lpf_reveal":
      return "LPF Reveal";
    case "drop_swap":
      return "Drop Swap";
    case "tempo_glide_blend":
      return "BPM Glide";
    case "breakdown_cut":
      return "Break Cut";
    case "double_drop":
      return "Double Drop";
    case "quick_cut":
      return "Quick Cut";
    case "custom":
      return "Custom";
  }
}
