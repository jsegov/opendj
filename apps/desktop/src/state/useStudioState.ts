import { useCallback, useEffect, useRef, useState } from "react";
import type {
  BeatGridEditOp,
  CueInputDto,
  DeckIdDto,
  PlaylistDto,
  QuantizeResolutionDto,
  SortSpecDto,
  TrackDetailDto,
  TrackDto,
  TrackMirDetailDto,
} from "../bindings";
import {
  type ParsedWaveformFrame,
  type TelemetryFrame,
  createEmptyTelemetryFrame,
} from "../ipc/binary";
import type { OpenDjClient } from "../ipc/client";
import type { KeyNotationMode, PitchRangePercent, WaveformMode } from "../utils/music";
import { type AuditionStateHandle, useAuditionState } from "./useAuditionState";

export interface DeckUiState {
  readonly detail: TrackDetailDto | null;
  readonly mir: TrackMirDetailDto | null;
  readonly waveform: ParsedWaveformFrame | null;
  readonly loading: boolean;
  readonly pitchRange: PitchRangePercent;
  readonly quantizeResolution: QuantizeResolutionDto;
  readonly eqLow: number;
  readonly eqMid: number;
  readonly eqHigh: number;
  readonly eqLowKilled: boolean;
  readonly eqMidKilled: boolean;
  readonly eqHighKilled: boolean;
  readonly filter: number;
  readonly fader: number;
}

interface StudioState {
  readonly activeDeck: DeckIdDto;
  readonly setActiveDeck: (deck: DeckIdDto) => void;
  readonly decks: Record<DeckIdDto, DeckUiState>;
  readonly telemetryRef: React.RefObject<TelemetryFrame>;
  readonly telemetryUi: TelemetryFrame;
  readonly waveformMode: WaveformMode;
  readonly setWaveformMode: (mode: WaveformMode) => void;
  readonly zoomScaleIdx: number;
  readonly setZoomScaleIdx: (next: number | ((prev: number) => number)) => void;
  readonly keyNotation: KeyNotationMode;
  readonly setKeyNotation: (mode: KeyNotationMode) => void;
  readonly crossfader: number;
  readonly masterGainDb: number;
  readonly playlists: readonly PlaylistDto[];
  readonly selectedPlaylistId: number | null;
  readonly setSelectedPlaylistId: (id: number | null) => void;
  readonly tracks: readonly TrackDto[];
  readonly totalTrackCount: number;
  readonly libraryLoading: boolean;
  readonly searchQuery: string;
  readonly setSearchQuery: (q: string) => void;
  readonly sortSpecs: readonly SortSpecDto[];
  readonly toggleSortColumn: (col: SortSpecDto["column"], multi: boolean) => void;
  readonly selectedTrackDetail: TrackDetailDto | null;
  readonly selectedTrackMir: TrackMirDetailDto | null;
  readonly selectTrackById: (trackId: number) => Promise<void>;
  readonly statusMessage: string | null;
  readonly clearStatus: () => void;
  readonly loadTrackToDeck: (deck: DeckIdDto, trackId: number) => Promise<void>;
  readonly togglePlayPause: (deck: DeckIdDto) => Promise<void>;
  readonly triggerDeckCue: (deck: DeckIdDto, pressed: boolean) => Promise<void>;
  readonly seekDeckFrame: (deck: DeckIdDto, frame: number) => Promise<void>;
  readonly setDeckPitchRate: (deck: DeckIdDto, rate: number) => Promise<void>;
  readonly setDeckPitchRange: (deck: DeckIdDto, range: PitchRangePercent) => void;
  readonly setDeckKeyLock: (deck: DeckIdDto, enabled: boolean) => Promise<void>;
  readonly syncDeck: (deck: DeckIdDto) => Promise<void>;
  readonly syncDeckPhase: (deck: DeckIdDto) => Promise<void>;
  readonly beatJump: (deck: DeckIdDto, beats: number) => Promise<void>;
  readonly triggerHotCue: (deck: DeckIdDto, slot: number) => Promise<void>;
  readonly setHotCue: (deck: DeckIdDto, slot: number) => Promise<void>;
  readonly deleteHotCue: (deck: DeckIdDto, slot: number) => Promise<void>;
  readonly setBeatLoop: (deck: DeckIdDto, numerator: number, denominator: number) => Promise<void>;
  readonly exitLoop: (deck: DeckIdDto) => Promise<void>;
  readonly setQuantize: (
    deck: DeckIdDto,
    enabled: boolean,
    resolution: QuantizeResolutionDto,
  ) => Promise<void>;
  readonly setDeckEq: (
    deck: DeckIdDto,
    band: "low" | "mid" | "high",
    valueDb: number,
  ) => Promise<void>;
  readonly toggleDeckEqKill: (deck: DeckIdDto, band: "low" | "mid" | "high") => Promise<void>;
  readonly setDeckFilter: (deck: DeckIdDto, value: number) => Promise<void>;
  readonly setDeckFader: (deck: DeckIdDto, value: number) => Promise<void>;
  readonly setCrossfaderValue: (value: number) => Promise<void>;
  readonly setMasterGainValue: (valueDb: number) => Promise<void>;
  readonly upsertTrackCue: (trackId: number, input: CueInputDto) => Promise<void>;
  readonly deleteTrackCue: (trackId: number, cueId: number) => Promise<void>;
  readonly editTrackBeatGrid: (trackId: number, op: BeatGridEditOp) => Promise<void>;
  readonly reanchorTrackBarOne: (trackId: number, timeMs: number, timeUs: number) => Promise<void>;
  readonly createPlaylistNode: (
    parentId: number | null,
    name: string,
    isFolder: boolean,
  ) => Promise<void>;
  readonly deletePlaylistNode: (playlistId: number) => Promise<void>;
  readonly addTrackToPlaylist: (playlistId: number, trackId: number) => Promise<void>;
  readonly removeTrackFromSelectedPlaylist: (trackId: number) => Promise<void>;
  readonly refreshLibrary: () => Promise<void>;
  readonly audition: AuditionStateHandle;
}

function createInitialDeckUi(): DeckUiState {
  return {
    detail: null,
    mir: null,
    waveform: null,
    loading: false,
    pitchRange: 10,
    quantizeResolution: "quarter",
    eqLow: 0,
    eqMid: 0,
    eqHigh: 0,
    eqLowKilled: false,
    eqMidKilled: false,
    eqHighKilled: false,
    filter: 0,
    fader: 1.0,
  };
}

const DEFAULT_SORT: readonly SortSpecDto[] = [
  { column: "artist", direction: "asc" },
  { column: "title", direction: "asc" },
];

function hasDeckUiChanged(a: TelemetryFrame["deckA"], b: TelemetryFrame["deckA"]): boolean {
  return (
    a.playing !== b.playing ||
    a.samplePos !== b.samplePos ||
    a.durationFrames !== b.durationFrames ||
    a.playbackRate !== b.playbackRate ||
    a.effectiveBpmX100 !== b.effectiveBpmX100 ||
    a.originalBpmX100 !== b.originalBpmX100 ||
    a.loopActive !== b.loopActive ||
    a.activeLoopInMs !== b.activeLoopInMs ||
    a.activeLoopOutMs !== b.activeLoopOutMs ||
    a.trackLoaded !== b.trackLoaded ||
    a.keyLock !== b.keyLock ||
    a.quantizeEnabled !== b.quantizeEnabled ||
    a.beatInBar !== b.beatInBar ||
    a.syncLocked !== b.syncLocked ||
    a.eqLowKill !== b.eqLowKill ||
    a.eqMidKill !== b.eqMidKill ||
    a.eqHighKill !== b.eqHighKill ||
    a.automatedParamMask !== b.automatedParamMask ||
    Math.abs(a.eqLowDb - b.eqLowDb) > 0.2 ||
    Math.abs(a.eqMidDb - b.eqMidDb) > 0.2 ||
    Math.abs(a.eqHighDb - b.eqHighDb) > 0.2 ||
    Math.abs(a.filterPosition - b.filterPosition) > 0.01 ||
    Math.abs(a.fader - b.fader) > 0.01 ||
    Math.abs(a.vuLeft - b.vuLeft) > 0.01 ||
    Math.abs(a.vuRight - b.vuRight) > 0.01
  );
}

function hasTelemetryUiChanged(prev: TelemetryFrame, next: TelemetryFrame): boolean {
  return (
    hasDeckUiChanged(prev.deckA, next.deckA) ||
    hasDeckUiChanged(prev.deckB, next.deckB) ||
    prev.activeAutomationGroup !== next.activeAutomationGroup ||
    prev.automationSequence !== next.automationSequence ||
    prev.undoAvailable !== next.undoAvailable ||
    prev.monitorDuckActive !== next.monitorDuckActive ||
    Math.abs(prev.masterMonitorDuckDb - next.masterMonitorDuckDb) > 0.25 ||
    Math.abs(prev.crossfader - next.crossfader) > 0.005 ||
    Math.abs(prev.masterVuLeft - next.masterVuLeft) > 0.01 ||
    Math.abs(prev.masterVuRight - next.masterVuRight) > 0.01
  );
}

export function useStudioState(client: OpenDjClient): StudioState {
  const [activeDeck, setActiveDeck] = useState<DeckIdDto>("A");
  const [decks, setDecks] = useState<Record<DeckIdDto, DeckUiState>>({
    A: createInitialDeckUi(),
    B: createInitialDeckUi(),
  });
  const decksRef = useRef(decks);
  decksRef.current = decks;

  const mirCacheRef = useRef<Map<number, TrackMirDetailDto>>(new Map());
  const telemetryRef = useRef<TelemetryFrame>(createEmptyTelemetryFrame());
  const [telemetryUi, setTelemetryUi] = useState<TelemetryFrame>(() => telemetryRef.current);

  const [waveformMode, setWaveformMode] = useState<WaveformMode>("three_band");
  const [zoomScaleIdx, setZoomScaleIdx] = useState<number>(1000);
  const [keyNotation, setKeyNotation] = useState<KeyNotationMode>("camelot");
  const [crossfader, setCrossfader] = useState<number>(0);
  const [masterGainDb, setMasterGainDb] = useState<number>(0);

  const [playlists, setPlaylists] = useState<readonly PlaylistDto[]>([]);
  const [selectedPlaylistId, setSelectedPlaylistId] = useState<number | null>(null);
  const [tracks, setTracks] = useState<readonly TrackDto[]>([]);
  const [totalTrackCount, setTotalTrackCount] = useState<number>(0);
  const [libraryLoading, setLibraryLoading] = useState<boolean>(true);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [debouncedSearch, setDebouncedSearch] = useState<string>("");
  const [sortSpecs, setSortSpecs] = useState<readonly SortSpecDto[]>(DEFAULT_SORT);
  const [selectedTrackDetail, setSelectedTrackDetail] = useState<TrackDetailDto | null>(null);
  const [selectedTrackMir, setSelectedTrackMir] = useState<TrackMirDetailDto | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const reportError = useCallback((context: string, err: unknown): void => {
    const detail = err instanceof Error ? err.message : String(err);
    setStatusMessage(`${context}: ${detail}`);
  }, []);

  const setNotice = useCallback((message: string): void => {
    setStatusMessage(message);
  }, []);

  const clearStatus = useCallback((): void => {
    setStatusMessage(null);
  }, []);

  const fetchMirCached = useCallback(
    async (trackId: number, forceRefresh = false): Promise<TrackMirDetailDto | null> => {
      if (!forceRefresh) {
        const cached = mirCacheRef.current.get(trackId);
        if (cached !== undefined) {
          return cached;
        }
      }
      try {
        const mir = await client.getTrackMir(trackId);
        mirCacheRef.current.set(trackId, mir);
        return mir;
      } catch {
        return null;
      }
    },
    [client],
  );

  // Debounce library search input (120 ms)
  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedSearch(searchQuery);
    }, 120);
    return () => {
      clearTimeout(timer);
    };
  }, [searchQuery]);

  // Subscribe to binary 280-byte ODJT V2 telemetry channel and throttle DOM UI updates to ~16 Hz
  useEffect(() => {
    let active = true;
    let unsubscribe: (() => void) | null = null;
    let lastUiSyncMs = 0;
    let lastUiFrame = telemetryRef.current;

    const handleFrame = (frame: TelemetryFrame): void => {
      if (!active) {
        return;
      }
      telemetryRef.current = frame;
      if (frame.receivedAtMs - lastUiSyncMs >= 60 && hasTelemetryUiChanged(lastUiFrame, frame)) {
        lastUiSyncMs = frame.receivedAtMs;
        lastUiFrame = frame;
        setTelemetryUi(frame);
      }
    };

    void client
      .getTelemetrySnapshot()
      .then((snap) => {
        if (active) {
          telemetryRef.current = snap;
          lastUiFrame = snap;
          setTelemetryUi(snap);
        }
      })
      .catch((err: unknown) => {
        if (active) reportError("Telemetry snapshot failed", err);
      });

    void client
      .subscribePlayhead(handleFrame)
      .then((unsub) => {
        if (active) {
          unsubscribe = unsub;
        } else {
          unsub();
        }
      })
      .catch((err: unknown) => {
        if (active) reportError("Playhead channel failed", err);
      });

    return () => {
      active = false;
      if (unsubscribe !== null) {
        unsubscribe();
      }
    };
  }, [client, reportError]);

  const fetchPlaylists = useCallback(async (): Promise<void> => {
    try {
      const list = await client.listPlaylists();
      setPlaylists(list);
    } catch (err: unknown) {
      reportError("Failed to load playlists", err);
    }
  }, [client, reportError]);

  const fetchTracks = useCallback(async (): Promise<void> => {
    setLibraryLoading(true);
    try {
      if (selectedPlaylistId !== null) {
        const rows = await client.getPlaylistTracks(selectedPlaylistId);
        const searchLower = debouncedSearch.trim().toLowerCase();
        const filtered =
          searchLower.length > 0
            ? rows
                .map((r) => r.track)
                .filter((t) =>
                  `${t.title} ${t.artist} ${t.album ?? ""} ${t.genre ?? ""}`
                    .toLowerCase()
                    .includes(searchLower),
                )
            : rows.map((r) => r.track);
        setTracks(filtered);
        setTotalTrackCount(filtered.length);
      } else {
        const page = await client.listTracks({
          offset: 0,
          limit: 5000,
          search: debouncedSearch.trim().length > 0 ? debouncedSearch.trim() : null,
          sort: [...sortSpecs],
          genre: null,
          min_rating: null,
          min_bpm_x100: null,
          max_bpm_x100: null,
          key: null,
          only_unanalyzed: false,
        });
        setTracks(page.tracks);
        setTotalTrackCount(page.total_count);
      }
    } catch (err: unknown) {
      reportError("Failed to query tracks", err);
    } finally {
      setLibraryLoading(false);
    }
  }, [client, debouncedSearch, reportError, selectedPlaylistId, sortSpecs]);

  const refreshLibrary = useCallback(async (): Promise<void> => {
    await Promise.all([fetchPlaylists(), fetchTracks()]);
  }, [fetchPlaylists, fetchTracks]);

  useEffect(() => {
    void fetchPlaylists();
  }, [fetchPlaylists]);

  useEffect(() => {
    void fetchTracks();
  }, [fetchTracks]);

  const selectTrackById = useCallback(
    async (trackId: number): Promise<void> => {
      try {
        const [detail, mir] = await Promise.all([
          client.getTrackDetail(trackId),
          fetchMirCached(trackId),
        ]);
        setSelectedTrackDetail(detail);
        setSelectedTrackMir(mir);
      } catch (err: unknown) {
        reportError("Failed to load track detail", err);
      }
    },
    [client, fetchMirCached, reportError],
  );

  const loadTrackToDeck = useCallback(
    async (deck: DeckIdDto, trackId: number): Promise<void> => {
      setDecks((prev) => ({
        ...prev,
        [deck]: { ...prev[deck], loading: true },
      }));
      try {
        const [, detail, mir, waveformResult] = await Promise.all([
          client.loadDeck(deck, trackId),
          client.getTrackDetail(trackId),
          fetchMirCached(trackId),
          client.getTrackWaveforms(trackId).then(
            (wf) => ({ ok: true as const, waveform: wf }),
            (err: unknown) => ({ ok: false as const, error: err }),
          ),
        ]);
        const waveform = waveformResult.ok ? waveformResult.waveform : null;
        setDecks((prev) => ({
          ...prev,
          [deck]: {
            ...prev[deck],
            detail,
            mir,
            waveform,
            loading: false,
          },
        }));
        setSelectedTrackDetail(detail);
        setSelectedTrackMir(mir);
        if (!waveformResult.ok) {
          reportError(`Deck ${deck} waveform load failed`, waveformResult.error);
        }
        const snap = await client.getTelemetrySnapshot();
        telemetryRef.current = snap;
        setTelemetryUi(snap);
      } catch (err: unknown) {
        setDecks((prev) => ({
          ...prev,
          [deck]: { ...prev[deck], loading: false },
        }));
        reportError(`Load Deck ${deck} failed`, err);
      }
    },
    [client, fetchMirCached, reportError],
  );

  // Auto-load initial demo tracks into Deck A and Deck B on startup when library has tracks
  const bootstrappedRef = useRef(false);
  useEffect(() => {
    if (bootstrappedRef.current || tracks.length === 0) {
      return;
    }
    bootstrappedRef.current = true;
    const first = tracks.find((t) => t.id === 1) ?? tracks[0];
    const second =
      tracks.find((t) => t.id === 2 && t.id !== first?.id) ??
      tracks.find((t) => t.id !== first?.id);
    if (first !== undefined) {
      void loadTrackToDeck("A", first.id);
    }
    if (second !== undefined) {
      void loadTrackToDeck("B", second.id);
    }
  }, [loadTrackToDeck, tracks]);

  const syncTrackDetailEverywhere = useCallback(
    async (trackId: number): Promise<void> => {
      const detail = await client.getTrackDetail(trackId);
      setSelectedTrackDetail((prev) => (prev?.track.id === trackId ? detail : prev));
      setDecks((prev) => ({
        A: prev.A.detail?.track.id === trackId ? { ...prev.A, detail } : prev.A,
        B: prev.B.detail?.track.id === trackId ? { ...prev.B, detail } : prev.B,
      }));
    },
    [client],
  );

  const syncMixerStateFromFrame = useCallback((snap: TelemetryFrame): void => {
    setCrossfader(snap.crossfader);
    setMasterGainDb(snap.masterGainDb);
    setDecks((prev) => ({
      A: {
        ...prev.A,
        eqLow: snap.deckA.eqLowKill ? prev.A.eqLow : snap.deckA.eqLowDb,
        eqMid: snap.deckA.eqMidKill ? prev.A.eqMid : snap.deckA.eqMidDb,
        eqHigh: snap.deckA.eqHighKill ? prev.A.eqHigh : snap.deckA.eqHighDb,
        eqLowKilled: snap.deckA.eqLowKill,
        eqMidKilled: snap.deckA.eqMidKill,
        eqHighKilled: snap.deckA.eqHighKill,
        filter: snap.deckA.filterPosition,
        fader: snap.deckA.fader,
      },
      B: {
        ...prev.B,
        eqLow: snap.deckB.eqLowKill ? prev.B.eqLow : snap.deckB.eqLowDb,
        eqMid: snap.deckB.eqMidKill ? prev.B.eqMid : snap.deckB.eqMidDb,
        eqHigh: snap.deckB.eqHighKill ? prev.B.eqHigh : snap.deckB.eqHighDb,
        eqLowKilled: snap.deckB.eqLowKill,
        eqMidKilled: snap.deckB.eqMidKill,
        eqHighKilled: snap.deckB.eqHighKill,
        filter: snap.deckB.filterPosition,
        fader: snap.deckB.fader,
      },
    }));
  }, []);

  const refreshTelemetryNow = useCallback(async (): Promise<void> => {
    try {
      const snap = await client.getTelemetrySnapshot();
      telemetryRef.current = snap;
      setTelemetryUi(snap);
      syncMixerStateFromFrame(snap);
    } catch {
      // Next binary channel packet will refresh.
    }
  }, [client, syncMixerStateFromFrame]);

  const onDecksSynchronized = useCallback(
    async (trackAId: number | null, trackBId: number | null): Promise<void> => {
      const syncOne = async (deck: DeckIdDto, tid: number | null): Promise<void> => {
        if (tid === null || decksRef.current[deck].detail?.track.id === tid) {
          return;
        }
        const [detail, mir, waveform] = await Promise.all([
          client.getTrackDetail(tid),
          fetchMirCached(tid),
          client.getTrackWaveforms(tid).catch(() => null),
        ]);
        setDecks((prev) => ({
          ...prev,
          [deck]: { ...prev[deck], detail, mir, waveform, loading: false },
        }));
      };
      await Promise.all([syncOne("A", trackAId), syncOne("B", trackBId)]);
    },
    [client, fetchMirCached],
  );

  const audition = useAuditionState({
    client,
    reportError,
    setNotice,
    refreshTelemetryNow,
    syncTrackDetailEverywhere,
    onDecksSynchronized,
  });

  const togglePlayPause = useCallback(
    async (deck: DeckIdDto): Promise<void> => {
      try {
        await client.deckPlayPause(deck);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError(`Deck ${deck} play/pause failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const triggerDeckCue = useCallback(
    async (deck: DeckIdDto, pressed: boolean): Promise<void> => {
      try {
        await client.deckCue(deck, pressed);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError(`Deck ${deck} cue failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const seekDeckFrame = useCallback(
    async (deck: DeckIdDto, frame: number): Promise<void> => {
      try {
        await client.deckSeek(deck, Math.max(0, Math.round(frame)));
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError(`Deck ${deck} seek failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const setDeckPitchRate = useCallback(
    async (deck: DeckIdDto, rate: number): Promise<void> => {
      try {
        await client.deckSetPitch(deck, rate);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError(`Deck ${deck} pitch failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const setDeckPitchRange = useCallback((deck: DeckIdDto, range: PitchRangePercent): void => {
    setDecks((prev) => ({
      ...prev,
      [deck]: { ...prev[deck], pitchRange: range },
    }));
  }, []);

  const setDeckKeyLock = useCallback(
    async (deck: DeckIdDto, enabled: boolean): Promise<void> => {
      try {
        await client.deckSetKeyLock(deck, enabled);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError(`Deck ${deck} key lock failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const syncDeck = useCallback(
    async (deck: DeckIdDto): Promise<void> => {
      try {
        await client.deckSync(deck);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError(`Deck ${deck} sync failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const syncDeckPhase = useCallback(
    async (deck: DeckIdDto): Promise<void> => {
      try {
        await client.deckSyncPhase(deck);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError(`Deck ${deck} phase sync failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const beatJump = useCallback(
    async (deck: DeckIdDto, beats: number): Promise<void> => {
      try {
        await client.deckBeatJump(deck, beats);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError(`Deck ${deck} beat jump failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const triggerHotCue = useCallback(
    async (deck: DeckIdDto, slot: number): Promise<void> => {
      try {
        const loadedTrackId = decksRef.current[deck].detail?.track.id;
        await client.deckTriggerHotCue(deck, slot);
        await refreshTelemetryNow();
        if (loadedTrackId !== undefined) {
          await syncTrackDetailEverywhere(loadedTrackId);
        }
      } catch (err: unknown) {
        reportError(`Deck ${deck} hot cue trigger failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError, syncTrackDetailEverywhere],
  );

  const setHotCue = useCallback(
    async (deck: DeckIdDto, slot: number): Promise<void> => {
      try {
        const loadedTrackId = decksRef.current[deck].detail?.track.id;
        await client.deckSetHotCue(deck, slot);
        if (loadedTrackId !== undefined) {
          await syncTrackDetailEverywhere(loadedTrackId);
        }
      } catch (err: unknown) {
        reportError(`Deck ${deck} set hot cue failed`, err);
      }
    },
    [client, reportError, syncTrackDetailEverywhere],
  );

  const deleteHotCue = useCallback(
    async (deck: DeckIdDto, slot: number): Promise<void> => {
      try {
        const loadedTrackId = decksRef.current[deck].detail?.track.id;
        await client.deckDeleteHotCue(deck, slot);
        if (loadedTrackId !== undefined) {
          await syncTrackDetailEverywhere(loadedTrackId);
        }
      } catch (err: unknown) {
        reportError(`Deck ${deck} delete hot cue failed`, err);
      }
    },
    [client, reportError, syncTrackDetailEverywhere],
  );

  const setBeatLoop = useCallback(
    async (deck: DeckIdDto, numerator: number, denominator: number): Promise<void> => {
      try {
        await client.deckSetBeatLoop(deck, numerator, denominator);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError(`Deck ${deck} beat loop failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const exitLoop = useCallback(
    async (deck: DeckIdDto): Promise<void> => {
      try {
        await client.deckExitLoop(deck);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError(`Deck ${deck} exit loop failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const setQuantize = useCallback(
    async (deck: DeckIdDto, enabled: boolean, resolution: QuantizeResolutionDto): Promise<void> => {
      setDecks((prev) => ({
        ...prev,
        [deck]: { ...prev[deck], quantizeResolution: resolution },
      }));
      try {
        await client.deckSetQuantize(deck, enabled, resolution);
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError(`Deck ${deck} quantize failed`, err);
      }
    },
    [client, refreshTelemetryNow, reportError],
  );

  const pushEqToAudio = useCallback(
    async (deck: DeckIdDto, nextState: DeckUiState): Promise<void> => {
      const low = nextState.eqLowKilled ? -60 : nextState.eqLow;
      const mid = nextState.eqMidKilled ? -60 : nextState.eqMid;
      const high = nextState.eqHighKilled ? -60 : nextState.eqHigh;
      try {
        await client.mixerSetEq(deck, low, mid, high);
      } catch (err: unknown) {
        reportError(`Deck ${deck} EQ failed`, err);
      }
    },
    [client, reportError],
  );

  const setDeckEq = useCallback(
    async (deck: DeckIdDto, band: "low" | "mid" | "high", valueDb: number): Promise<void> => {
      const current = decksRef.current[deck];
      const next: DeckUiState = {
        ...current,
        eqLow: band === "low" ? valueDb : current.eqLow,
        eqMid: band === "mid" ? valueDb : current.eqMid,
        eqHigh: band === "high" ? valueDb : current.eqHigh,
        eqLowKilled: band === "low" ? valueDb <= -48 : current.eqLowKilled,
        eqMidKilled: band === "mid" ? valueDb <= -48 : current.eqMidKilled,
        eqHighKilled: band === "high" ? valueDb <= -48 : current.eqHighKilled,
      };
      setDecks((prev) => ({ ...prev, [deck]: next }));
      await pushEqToAudio(deck, next);
    },
    [pushEqToAudio],
  );

  const toggleDeckEqKill = useCallback(
    async (deck: DeckIdDto, band: "low" | "mid" | "high"): Promise<void> => {
      const current = decksRef.current[deck];
      const next: DeckUiState = {
        ...current,
        eqLowKilled: band === "low" ? !current.eqLowKilled : current.eqLowKilled,
        eqMidKilled: band === "mid" ? !current.eqMidKilled : current.eqMidKilled,
        eqHighKilled: band === "high" ? !current.eqHighKilled : current.eqHighKilled,
      };
      setDecks((prev) => ({ ...prev, [deck]: next }));
      await pushEqToAudio(deck, next);
    },
    [pushEqToAudio],
  );

  const setDeckFilter = useCallback(
    async (deck: DeckIdDto, value: number): Promise<void> => {
      setDecks((prev) => ({
        ...prev,
        [deck]: { ...prev[deck], filter: value },
      }));
      try {
        await client.mixerSetFilter(deck, value);
      } catch (err: unknown) {
        reportError(`Deck ${deck} filter failed`, err);
      }
    },
    [client, reportError],
  );

  const setDeckFader = useCallback(
    async (deck: DeckIdDto, value: number): Promise<void> => {
      setDecks((prev) => ({
        ...prev,
        [deck]: { ...prev[deck], fader: value },
      }));
      try {
        await client.mixerSetFader(deck, value);
      } catch (err: unknown) {
        reportError(`Deck ${deck} fader failed`, err);
      }
    },
    [client, reportError],
  );

  const setCrossfaderValue = useCallback(
    async (value: number): Promise<void> => {
      setCrossfader(value);
      try {
        await client.mixerSetCrossfader(value);
      } catch (err: unknown) {
        reportError("Crossfader update failed", err);
      }
    },
    [client, reportError],
  );

  const setMasterGainValue = useCallback(
    async (valueDb: number): Promise<void> => {
      setMasterGainDb(valueDb);
      try {
        await client.mixerSetMaster(valueDb);
      } catch (err: unknown) {
        reportError("Master gain update failed", err);
      }
    },
    [client, reportError],
  );

  const upsertTrackCue = useCallback(
    async (trackId: number, input: CueInputDto): Promise<void> => {
      try {
        await client.upsertCue(trackId, input);
        await syncTrackDetailEverywhere(trackId);
      } catch (err: unknown) {
        reportError("Failed to save cue", err);
      }
    },
    [client, reportError, syncTrackDetailEverywhere],
  );

  const deleteTrackCue = useCallback(
    async (trackId: number, cueId: number): Promise<void> => {
      try {
        await client.deleteCue(trackId, cueId);
        await syncTrackDetailEverywhere(trackId);
      } catch (err: unknown) {
        reportError("Failed to delete cue", err);
      }
    },
    [client, reportError, syncTrackDetailEverywhere],
  );

  const editTrackBeatGrid = useCallback(
    async (trackId: number, op: BeatGridEditOp): Promise<void> => {
      try {
        await client.updateBeatGrid(trackId, op);
        await syncTrackDetailEverywhere(trackId);
        await fetchTracks();
      } catch (err: unknown) {
        reportError("Failed to update beatgrid", err);
      }
    },
    [client, fetchTracks, reportError, syncTrackDetailEverywhere],
  );

  const reanchorTrackBarOne = useCallback(
    async (trackId: number, timeMs: number, timeUs: number): Promise<void> => {
      try {
        const res = await client.setTrackBarOne(trackId, timeMs, timeUs);
        mirCacheRef.current.set(trackId, res.mir);
        setSelectedTrackMir((prev) =>
          prev?.track_id === trackId || selectedTrackDetail?.track.id === trackId ? res.mir : prev,
        );
        setSelectedTrackDetail((prev) =>
          prev?.track.id === trackId ? { ...prev, beat_grid: res.beat_grid } : prev,
        );
        setDecks((prev) => ({
          A:
            prev.A.detail?.track.id === trackId
              ? { ...prev.A, detail: { ...prev.A.detail, beat_grid: res.beat_grid }, mir: res.mir }
              : prev.A,
          B:
            prev.B.detail?.track.id === trackId
              ? { ...prev.B, detail: { ...prev.B.detail, beat_grid: res.beat_grid }, mir: res.mir }
              : prev.B,
        }));
        setNotice(
          `Bar 1 anchored (${String(res.mir.phrases.length)} phrases · ${String(res.synced_decks)} deck synced)`,
        );
        await refreshTelemetryNow();
      } catch (err: unknown) {
        reportError("Set Bar 1 failed", err);
      }
    },
    [client, refreshTelemetryNow, reportError, selectedTrackDetail?.track.id, setNotice],
  );

  const createPlaylistNode = useCallback(
    async (parentId: number | null, name: string, isFolder: boolean): Promise<void> => {
      try {
        await client.createPlaylist(parentId, name, isFolder);
        await fetchPlaylists();
      } catch (err: unknown) {
        reportError("Failed to create playlist", err);
      }
    },
    [client, fetchPlaylists, reportError],
  );

  const deletePlaylistNode = useCallback(
    async (playlistId: number): Promise<void> => {
      try {
        await client.deletePlaylist(playlistId);
        if (selectedPlaylistId === playlistId) {
          setSelectedPlaylistId(null);
        }
        await fetchPlaylists();
      } catch (err: unknown) {
        reportError("Failed to delete playlist", err);
      }
    },
    [client, fetchPlaylists, reportError, selectedPlaylistId],
  );

  const addTrackToPlaylist = useCallback(
    async (playlistId: number, trackId: number): Promise<void> => {
      try {
        await client.addTracksToPlaylist(playlistId, [trackId]);
        await fetchPlaylists();
        if (selectedPlaylistId === playlistId) {
          await fetchTracks();
        }
      } catch (err: unknown) {
        reportError("Failed to add track to playlist", err);
      }
    },
    [client, fetchPlaylists, fetchTracks, reportError, selectedPlaylistId],
  );

  const removeTrackFromSelectedPlaylist = useCallback(
    async (trackId: number): Promise<void> => {
      if (selectedPlaylistId === null) {
        return;
      }
      try {
        await client.removeTrackFromPlaylist(selectedPlaylistId, trackId);
        await Promise.all([fetchPlaylists(), fetchTracks()]);
      } catch (err: unknown) {
        reportError("Failed to remove track from playlist", err);
      }
    },
    [client, fetchPlaylists, fetchTracks, reportError, selectedPlaylistId],
  );

  const toggleSortColumn = useCallback((col: SortSpecDto["column"], multi: boolean): void => {
    setSortSpecs((prev) => {
      const existingIdx = prev.findIndex((s) => s.column === col);
      if (!multi) {
        if (existingIdx === 0 && prev[0] !== undefined) {
          const nextDir = prev[0].direction === "asc" ? "desc" : "asc";
          return [{ column: col, direction: nextDir }];
        }
        return [{ column: col, direction: "asc" }];
      }
      if (existingIdx >= 0) {
        const next = [...prev];
        const current = next[existingIdx];
        if (current !== undefined) {
          next[existingIdx] = {
            column: col,
            direction: current.direction === "asc" ? "desc" : "asc",
          };
        }
        return next;
      }
      return [...prev, { column: col, direction: "asc" }];
    });
  }, []);

  return {
    activeDeck,
    setActiveDeck,
    decks,
    telemetryRef,
    telemetryUi,
    waveformMode,
    setWaveformMode,
    zoomScaleIdx,
    setZoomScaleIdx,
    keyNotation,
    setKeyNotation,
    crossfader,
    masterGainDb,
    playlists,
    selectedPlaylistId,
    setSelectedPlaylistId,
    tracks,
    totalTrackCount,
    libraryLoading,
    searchQuery,
    setSearchQuery,
    sortSpecs,
    toggleSortColumn,
    selectedTrackDetail,
    selectedTrackMir,
    selectTrackById,
    statusMessage,
    clearStatus,
    loadTrackToDeck,
    togglePlayPause,
    triggerDeckCue,
    seekDeckFrame,
    setDeckPitchRate,
    setDeckPitchRange,
    setDeckKeyLock,
    syncDeck,
    syncDeckPhase,
    beatJump,
    triggerHotCue,
    setHotCue,
    deleteHotCue,
    setBeatLoop,
    exitLoop,
    setQuantize,
    setDeckEq,
    toggleDeckEqKill,
    setDeckFilter,
    setDeckFader,
    setCrossfaderValue,
    setMasterGainValue,
    upsertTrackCue,
    deleteTrackCue,
    editTrackBeatGrid,
    reanchorTrackBarOne,
    createPlaylistNode,
    deletePlaylistNode,
    addTrackToPlaylist,
    removeTrackFromSelectedPlaylist,
    refreshLibrary,
    audition,
  };
}
