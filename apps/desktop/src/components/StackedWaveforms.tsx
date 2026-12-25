import { ZoomIn, ZoomOut } from "lucide-react";
import { type PointerEvent, useEffect, useRef, useState } from "react";
import type { AutomationCurveSegmentDto, DeckIdDto } from "../bindings";
import type { DeckTelemetryFrame, TelemetryFrame } from "../ipc/binary";
import type { DeckUiState } from "../state/useStudioState";
import { PHRASE_VISUAL_META, type WaveformMode } from "../utils/music";
import { OverviewRenderer } from "../webgl/OverviewRenderer";
import { WaveformRenderer } from "../webgl/WaveformRenderer";
import {
  DEFAULT_BASE_VISIBLE_COLS,
  DEFAULT_PLAYHEAD_X,
  computeVisibleColumns,
  computeZoomFactor,
  interpolateSamplePos,
  msToColumn,
  samplePosToColumn,
} from "../webgl/math";

interface StackedWaveformsProps {
  readonly decks: Record<DeckIdDto, DeckUiState>;
  readonly telemetryRef: React.RefObject<TelemetryFrame>;
  readonly waveformMode: WaveformMode;
  readonly onChangeMode: (mode: WaveformMode) => void;
  readonly zoomScaleIdx: number;
  readonly onChangeZoom: (next: number | ((prev: number) => number)) => void;
  readonly onSeek: (deck: DeckIdDto, frame: number) => void;
  readonly activeDeck: DeckIdDto;
  readonly onSelectDeck: (deck: DeckIdDto) => void;
  readonly curvesA?: readonly AutomationCurveSegmentDto[];
  readonly curvesB?: readonly AutomationCurveSegmentDto[];
}

const WAVEFORM_MODES: readonly { readonly value: WaveformMode; readonly label: string }[] = [
  { value: "three_band", label: "3-Band" },
  { value: "rgb", label: "RGB" },
  { value: "blue", label: "Blue" },
];

const PHRASE_POOL_SLOTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] as const;
const MILESTONE_POOL_SLOTS = [0, 1, 2, 3] as const;

interface DeckHudRefs {
  readonly phrases: (HTMLSpanElement | null)[];
  readonly milestones: (HTMLSpanElement | null)[];
  barOneCheck: HTMLSpanElement | null;
  countdown: HTMLSpanElement | null;
}

function createDeckHudRefs(): DeckHudRefs {
  return {
    phrases: Array.from({ length: PHRASE_POOL_SLOTS.length }, () => null),
    milestones: Array.from({ length: MILESTONE_POOL_SLOTS.length }, () => null),
    barOneCheck: null,
    countdown: null,
  };
}

function syncDeckHudOverlay(
  hud: DeckHudRefs,
  deck: DeckUiState,
  tel: DeckTelemetryFrame,
  curves: readonly AutomationCurveSegmentDto[],
  posFrames: number,
  cssWidth: number,
  zoomScaleIdx: number,
  showPhrases: boolean,
  showCurves: boolean,
): void {
  const detailedFps = deck.waveform?.detailedFps ?? 150;
  const sampleRate = tel.sampleRateHz || 44_100;
  const playheadCol = samplePosToColumn(posFrames, sampleRate, detailedFps);
  const visibleCols = computeVisibleColumns(
    DEFAULT_BASE_VISIBLE_COLS,
    zoomScaleIdx,
    tel.effectiveBpmX100 / 100,
    tel.originalBpmX100 / 100,
  );
  const colToPx = (col: number): number =>
    (DEFAULT_PLAYHEAD_X + (col - playheadCol) / visibleCols) * cssWidth;

  // 1. Pre-mounted phrase badge pool (zero React re-renders)
  let usedPhraseIdx = 0;
  const phrases = showPhrases ? (deck.mir?.phrases ?? []) : [];
  for (const phrase of phrases) {
    if (usedPhraseIdx >= hud.phrases.length) break;
    const xPx = colToPx(msToColumn(phrase.start_ms, 0, detailedFps));
    if (xPx < -40 || xPx > cssWidth + 20) continue;
    const node = hud.phrases[usedPhraseIdx];
    if (node !== null && node !== undefined) {
      const meta = PHRASE_VISUAL_META[phrase.label];
      const vocalSuffix = phrase.vocal_class !== "instrumental" ? " · VOCAL" : "";
      const text = `${meta.shortLabel} B${String(phrase.start_bar + 1)}${vocalSuffix}`;
      if (node.textContent !== text) {
        node.textContent = text;
      }
      node.style.borderColor = meta.hex;
      node.style.color = meta.hex;
      node.style.transform = `translate3d(${String(Math.round(Math.max(4, xPx)))}px, 0, 0)`;
      node.style.opacity = "1";
    }
    usedPhraseIdx += 1;
  }
  for (let i = usedPhraseIdx; i < hud.phrases.length; i += 1) {
    const node = hud.phrases[i];
    if (node !== null && node !== undefined && node.style.opacity !== "0") {
      node.style.opacity = "0";
    }
  }

  // 2. Curve milestone pills (LOW SWAP, MID SCOOP, HPF WASHOUT, LPF REVEAL, BPM GLIDE)
  let usedMileIdx = 0;
  if (showCurves) {
    const seenLabels = new Set<string>();
    for (const seg of curves) {
      if (usedMileIdx >= hud.milestones.length || seg.milestone_label === null) continue;
      const dedupeKey = `${seg.milestone_label}@${String(seg.start_ms)}`;
      if (seenLabels.has(dedupeKey)) continue;
      seenLabels.add(dedupeKey);
      const xPx = colToPx(msToColumn(seg.start_ms, 0, detailedFps));
      if (xPx < -60 || xPx > cssWidth + 20) continue;
      const node = hud.milestones[usedMileIdx];
      if (node !== null && node !== undefined) {
        if (node.textContent !== seg.milestone_label) {
          node.textContent = seg.milestone_label;
        }
        node.style.transform = `translate3d(${String(Math.round(Math.max(4, xPx)))}px, 0, 0)`;
        node.style.opacity = seg.visual_state === "preempted_manual" ? "0.35" : "1";
      }
      usedMileIdx += 1;
    }
  }
  for (let i = usedMileIdx; i < hud.milestones.length; i += 1) {
    const node = hud.milestones[i];
    if (node !== null && node !== undefined && node.style.opacity !== "0") {
      node.style.opacity = "0";
    }
  }

  // 3. CHECK BAR 1 amber badge when phrase confidence < 650 and unverified
  if (hud.barOneCheck !== null) {
    const showCheck = deck.mir?.needs_bar_one_check === true;
    const nextOpacity = showCheck ? "1" : "0";
    if (hud.barOneCheck.style.opacity !== nextOpacity) {
      hud.barOneCheck.style.opacity = nextOpacity;
    }
  }

  // 4. Beat-1 countdown chip computed directly from nextScheduledFrame - posFrames
  if (hud.countdown !== null) {
    const targetFrame = tel.nextScheduledFrame;
    const bpm = tel.effectiveBpmX100 > 0 ? tel.effectiveBpmX100 / 100 : 128;
    const framesPerBeat = (60 / Math.max(20, bpm)) * sampleRate;
    if (targetFrame !== null && targetFrame > posFrames && framesPerBeat > 0) {
      const beatsLeft = Math.ceil((targetFrame - posFrames) / framesPerBeat);
      const label =
        beatsLeft <= 4 ? `FIRE IN ${String(beatsLeft)}…` : `ARMED · ${String(beatsLeft)} BEATS`;
      if (hud.countdown.textContent !== label) {
        hud.countdown.textContent = label;
      }
      hud.countdown.style.transform = `translate3d(${String(Math.round(DEFAULT_PLAYHEAD_X * cssWidth + 8))}px, 0, 0)`;
      hud.countdown.style.opacity = "1";
    } else if (hud.countdown.style.opacity !== "0") {
      hud.countdown.style.opacity = "0";
    }
  }
}

export function StackedWaveforms({
  decks,
  telemetryRef,
  waveformMode,
  onChangeMode,
  zoomScaleIdx,
  onChangeZoom,
  onSeek,
  activeDeck,
  onSelectDeck,
  curvesA = [],
  curvesB = [],
}: StackedWaveformsProps) {
  const [showCurves, setShowCurves] = useState<boolean>(true);
  const [showPhrases, setShowPhrases] = useState<boolean>(true);
  const [showVocals, setShowVocals] = useState<boolean>(true);

  const detailCanvasARef = useRef<HTMLCanvasElement | null>(null);
  const detailCanvasBRef = useRef<HTMLCanvasElement | null>(null);
  const overviewCanvasARef = useRef<HTMLCanvasElement | null>(null);
  const overviewCanvasBRef = useRef<HTMLCanvasElement | null>(null);
  const cssWidthsRef = useRef<{ a: number; b: number }>({ a: 800, b: 800 });

  const hudARef = useRef<DeckHudRefs>(createDeckHudRefs());
  const hudBRef = useRef<DeckHudRefs>(createDeckHudRefs());

  const renderersRef = useRef<{
    detailA: WaveformRenderer | null;
    detailB: WaveformRenderer | null;
    overviewA: OverviewRenderer | null;
    overviewB: OverviewRenderer | null;
  }>({
    detailA: null,
    detailB: null,
    overviewA: null,
    overviewB: null,
  });

  // Latest React props in ref so the 120 fps rAF loop never tears down or causes React re-renders.
  const latestPropsRef = useRef({
    decks,
    waveformMode,
    zoomScaleIdx,
    curvesA,
    curvesB,
    showCurves,
    showPhrases,
    showVocals,
  });
  latestPropsRef.current = {
    decks,
    waveformMode,
    zoomScaleIdx,
    curvesA,
    curvesB,
    showCurves,
    showPhrases,
    showVocals,
  };
  const dirtyRef = useRef(true);
  dirtyRef.current = true;

  const scrubbingDeckRef = useRef<DeckIdDto | null>(null);

  // Initialize WebGL2 (or Canvas 2D fallback) renderers & ResizeObserver once on mount.
  useEffect(() => {
    const canvasDA = detailCanvasARef.current;
    const canvasDB = detailCanvasBRef.current;
    const canvasOA = overviewCanvasARef.current;
    const canvasOB = overviewCanvasBRef.current;
    if (canvasDA === null || canvasDB === null || canvasOA === null || canvasOB === null) {
      return;
    }

    const detailA = new WaveformRenderer(canvasDA);
    const detailB = new WaveformRenderer(canvasDB);
    const overviewA = new OverviewRenderer(canvasOA);
    const overviewB = new OverviewRenderer(canvasOB);
    renderersRef.current = { detailA, detailB, overviewA, overviewB };

    const syncSizes = (): void => {
      const dpr = window.devicePixelRatio || 1;
      const rDA = canvasDA.getBoundingClientRect();
      const rDB = canvasDB.getBoundingClientRect();
      const rOA = canvasOA.getBoundingClientRect();
      const rOB = canvasOB.getBoundingClientRect();
      const wA = Math.max(300, rDA.width);
      const wB = Math.max(300, rDB.width);
      cssWidthsRef.current = { a: wA, b: wB };
      detailA.resize(wA, Math.max(64, rDA.height), dpr);
      detailB.resize(wB, Math.max(64, rDB.height), dpr);
      overviewA.resize(Math.max(300, rOA.width), Math.max(24, rOA.height), dpr);
      overviewB.resize(Math.max(300, rOB.width), Math.max(24, rOB.height), dpr);
      dirtyRef.current = true;
    };
    syncSizes();

    const observer = new ResizeObserver(syncSizes);
    observer.observe(canvasDA);
    observer.observe(canvasDB);
    observer.observe(canvasOA);
    observer.observe(canvasOB);

    let lastRenderedSig = "";
    let rafId = 0;
    const tick = (nowMs: number): void => {
      const frame = telemetryRef.current;
      const {
        decks: curDecks,
        waveformMode: curMode,
        zoomScaleIdx: curZoom,
        curvesA: curCurvesA,
        curvesB: curCurvesB,
        showCurves: curShowCurves,
        showPhrases: curShowPhrases,
        showVocals: curShowVocals,
      } = latestPropsRef.current;

      const deckATel = frame.deckA;
      const deckBTel = frame.deckB;
      const isPlaying = deckATel.playing || deckBTel.playing;
      const hasGhostCurves =
        curShowCurves &&
        (curCurvesA.some((c) => c.visual_state === "ghost_pending") ||
          curCurvesB.some((c) => c.visual_state === "ghost_pending"));

      const posA = interpolateSamplePos(deckATel, frame.receivedAtMs, nowMs);
      const posB = interpolateSamplePos(deckBTel, frame.receivedAtMs, nowMs);

      const sig = `${String(posA)}|${String(posB)}|${curMode}|${String(curZoom)}|${String(deckATel.loopActive)}|${String(deckBTel.loopActive)}|${String(deckATel.effectiveBpmX100)}|${String(deckBTel.effectiveBpmX100)}|${String(curShowCurves)}|${String(curShowPhrases)}|${String(curShowVocals)}|${String(curCurvesA.length)}|${String(curCurvesB.length)}`;

      if (!isPlaying && !hasGhostCurves && !dirtyRef.current && sig === lastRenderedSig) {
        rafId = window.requestAnimationFrame(tick);
        return;
      }
      dirtyRef.current = false;
      lastRenderedSig = sig;

      const durFramesA = Math.max(1, deckATel.durationFrames);
      const durFramesB = Math.max(1, deckBTel.durationFrames);
      const durMsA =
        curDecks.A.detail?.track.duration_ms ??
        (deckATel.sampleRateHz > 0 ? (deckATel.durationFrames / deckATel.sampleRateHz) * 1000 : 0);
      const durMsB =
        curDecks.B.detail?.track.duration_ms ??
        (deckBTel.sampleRateHz > 0 ? (deckBTel.durationFrames / deckBTel.sampleRateHz) * 1000 : 0);

      detailA.render({
        samplePos: posA,
        sampleRateHz: deckATel.sampleRateHz || 44_100,
        effectiveBpm: deckATel.effectiveBpmX100 / 100,
        originalBpm: deckATel.originalBpmX100 / 100,
        zoomScaleIdx: curZoom,
        mode: curMode,
        loopActive: deckATel.loopActive,
        loopInMs: deckATel.activeLoopInMs,
        loopOutMs: deckATel.activeLoopOutMs,
        beatGrid: curDecks.A.detail?.beat_grid ?? null,
        cues: curDecks.A.detail?.cues ?? [],
        phrases: curDecks.A.mir?.phrases ?? [],
        vocalSpans: curDecks.A.mir?.vocal_spans ?? [],
        curves: curCurvesA,
        showPhrases: curShowPhrases,
        showVocals: curShowVocals,
        showCurves: curShowCurves,
        nowMs,
      });

      detailB.render({
        samplePos: posB,
        sampleRateHz: deckBTel.sampleRateHz || 44_100,
        effectiveBpm: deckBTel.effectiveBpmX100 / 100,
        originalBpm: deckBTel.originalBpmX100 / 100,
        zoomScaleIdx: curZoom,
        mode: curMode,
        loopActive: deckBTel.loopActive,
        loopInMs: deckBTel.activeLoopInMs,
        loopOutMs: deckBTel.activeLoopOutMs,
        beatGrid: curDecks.B.detail?.beat_grid ?? null,
        cues: curDecks.B.detail?.cues ?? [],
        phrases: curDecks.B.mir?.phrases ?? [],
        vocalSpans: curDecks.B.mir?.vocal_spans ?? [],
        curves: curCurvesB,
        showPhrases: curShowPhrases,
        showVocals: curShowVocals,
        showCurves: curShowCurves,
        nowMs,
      });

      overviewA.render({
        progress: deckATel.trackLoaded ? posA / durFramesA : 0,
        durationMs: durMsA,
        mode: curMode,
        loopActive: deckATel.loopActive,
        loopInMs: deckATel.activeLoopInMs,
        loopOutMs: deckATel.activeLoopOutMs,
        cues: curDecks.A.detail?.cues ?? [],
        phrases: curDecks.A.mir?.phrases ?? [],
        showPhrases: curShowPhrases,
      });

      overviewB.render({
        progress: deckBTel.trackLoaded ? posB / durFramesB : 0,
        durationMs: durMsB,
        mode: curMode,
        loopActive: deckBTel.loopActive,
        loopInMs: deckBTel.activeLoopInMs,
        loopOutMs: deckBTel.activeLoopOutMs,
        cues: curDecks.B.detail?.cues ?? [],
        phrases: curDecks.B.mir?.phrases ?? [],
        showPhrases: curShowPhrases,
      });

      syncDeckHudOverlay(
        hudARef.current,
        curDecks.A,
        deckATel,
        curCurvesA,
        posA,
        cssWidthsRef.current.a,
        curZoom,
        curShowPhrases,
        curShowCurves,
      );
      syncDeckHudOverlay(
        hudBRef.current,
        curDecks.B,
        deckBTel,
        curCurvesB,
        posB,
        cssWidthsRef.current.b,
        curZoom,
        curShowPhrases,
        curShowCurves,
      );

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);

    return () => {
      window.cancelAnimationFrame(rafId);
      observer.disconnect();
      detailA.dispose();
      detailB.dispose();
      overviewA.dispose();
      overviewB.dispose();
      renderersRef.current = {
        detailA: null,
        detailB: null,
        overviewA: null,
        overviewB: null,
      };
    };
  }, [telemetryRef]);

  // Upload Deck A & B textures whenever loaded waveform or mode changes (single texture upload per load)
  useEffect(() => {
    renderersRef.current.detailA?.setWaveform(decks.A.waveform, waveformMode);
    renderersRef.current.overviewA?.setWaveform(decks.A.waveform, waveformMode);
    dirtyRef.current = true;
  }, [decks.A.waveform, waveformMode]);

  useEffect(() => {
    renderersRef.current.detailB?.setWaveform(decks.B.waveform, waveformMode);
    renderersRef.current.overviewB?.setWaveform(decks.B.waveform, waveformMode);
    dirtyRef.current = true;
  }, [decks.B.waveform, waveformMode]);

  const scrubOverviewAt = (deck: DeckIdDto, event: PointerEvent<HTMLCanvasElement>): void => {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) {
      return;
    }
    const norm = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    const tel = deck === "A" ? telemetryRef.current.deckA : telemetryRef.current.deckB;
    if (tel.durationFrames > 0) {
      onSeek(deck, Math.round(norm * tel.durationFrames));
    }
  };

  const handleOverviewPointerDown = (
    deck: DeckIdDto,
    event: PointerEvent<HTMLCanvasElement>,
  ): void => {
    onSelectDeck(deck);
    scrubbingDeckRef.current = deck;
    if ("setPointerCapture" in event.currentTarget) {
      try {
        event.currentTarget.setPointerCapture(event.pointerId);
      } catch {
        // Ignore capture errors in synthetic test events.
      }
    }
    scrubOverviewAt(deck, event);
  };

  const handleOverviewPointerMove = (
    deck: DeckIdDto,
    event: PointerEvent<HTMLCanvasElement>,
  ): void => {
    if (scrubbingDeckRef.current === deck) {
      scrubOverviewAt(deck, event);
    }
  };

  const handleOverviewPointerUp = (deck: DeckIdDto): void => {
    if (scrubbingDeckRef.current === deck) {
      scrubbingDeckRef.current = null;
    }
  };

  const renderHudPool = (deckId: DeckIdDto, hudRef: React.RefObject<DeckHudRefs>) => (
    <div
      className="waveform-hud-overlay"
      aria-hidden="true"
      data-testid={`waveform-hud-${deckId.toLowerCase()}`}
    >
      {PHRASE_POOL_SLOTS.map((idx) => (
        <span
          key={`p-${String(idx)}`}
          className="hud-phrase-pill"
          style={{ opacity: 0 }}
          ref={(el) => {
            hudRef.current.phrases[idx] = el;
          }}
        />
      ))}
      {MILESTONE_POOL_SLOTS.map((idx) => (
        <span
          key={`m-${String(idx)}`}
          className="hud-milestone-pill"
          style={{ opacity: 0 }}
          ref={(el) => {
            hudRef.current.milestones[idx] = el;
          }}
        />
      ))}
      <span
        className="hud-bar-check-pill"
        data-testid={`hud-check-bar-one-${deckId.toLowerCase()}`}
        style={{ opacity: 0 }}
        ref={(el) => {
          hudRef.current.barOneCheck = el;
        }}
      >
        CHECK BAR 1
      </span>
      <span
        className="hud-countdown-pill"
        data-testid={`hud-countdown-${deckId.toLowerCase()}`}
        style={{ opacity: 0 }}
        ref={(el) => {
          hudRef.current.countdown = el;
        }}
      />
    </div>
  );

  const zoomPercent = Math.round((1 / computeZoomFactor(zoomScaleIdx)) * 100);

  return (
    <section className="waveforms-section" aria-label="Dual-Deck Stacked Waveforms">
      <div className="waveforms-toolbar">
        <div className="waveforms-toolbar-left">
          <span className="section-tag">STACKED WAVEFORMS · 120 FPS WEBGL2</span>
          <fieldset className="segmented-group fieldset-reset" aria-label="Waveform Color Mode">
            {WAVEFORM_MODES.map((m) => (
              <button
                key={m.value}
                type="button"
                className={`seg-btn ${waveformMode === m.value ? "active" : ""}`}
                onClick={() => {
                  onChangeMode(m.value);
                }}
              >
                {m.label}
              </button>
            ))}
          </fieldset>

          <fieldset
            className="overlay-toggle-chips fieldset-reset"
            aria-label="Waveform Overlay Layers"
          >
            <button
              type="button"
              className={`layer-chip ${showCurves ? "active-cyan" : ""}`}
              aria-pressed={showCurves}
              data-testid="toggle-layer-curves"
              onClick={() => {
                setShowCurves((v) => !v);
              }}
            >
              Curves
            </button>
            <button
              type="button"
              className={`layer-chip ${showPhrases ? "active-teal" : ""}`}
              aria-pressed={showPhrases}
              data-testid="toggle-layer-phrases"
              onClick={() => {
                setShowPhrases((v) => !v);
              }}
            >
              Phrases
            </button>
            <button
              type="button"
              className={`layer-chip ${showVocals ? "active-violet" : ""}`}
              aria-pressed={showVocals}
              data-testid="toggle-layer-vocals"
              onClick={() => {
                setShowVocals((v) => !v);
              }}
            >
              Vocals
            </button>
          </fieldset>
        </div>

        <div className="waveforms-toolbar-right">
          <button
            type="button"
            className="icon-btn"
            aria-label="Zoom out waveforms"
            onClick={() => {
              onChangeZoom((prev) => Math.max(-1500, prev - 250));
            }}
          >
            <ZoomOut size={14} />
          </button>
          <input
            type="range"
            className="zoom-slider"
            aria-label="Waveform Zoom"
            min={-1500}
            max={3500}
            step={50}
            value={zoomScaleIdx}
            onChange={(e) => {
              onChangeZoom(Number(e.target.value));
            }}
          />
          <button
            type="button"
            className="icon-btn"
            aria-label="Zoom in waveforms"
            onClick={() => {
              onChangeZoom((prev) => Math.min(3500, prev + 250));
            }}
          >
            <ZoomIn size={14} />
          </button>
          <span className="mono-chip">{String(zoomPercent)}%</span>
        </div>
      </div>

      {/* Deck A Overview + Detail */}
      <div
        className={`waveform-lane lane-a ${activeDeck === "A" ? "lane-active" : ""}`}
        onMouseDown={() => {
          onSelectDeck("A");
        }}
      >
        <div className="overview-row">
          <span className="lane-pill deck-a-pill">A</span>
          <span className="lane-track-label">
            {decks.A.detail !== null
              ? `${decks.A.detail.track.artist} — ${decks.A.detail.track.title}`
              : "Drop or Load Track into Deck A"}
          </span>
          <canvas
            ref={overviewCanvasARef}
            className="overview-canvas"
            data-testid="overview-canvas-a"
            aria-label="Deck A Overview Scrub Bar"
            onPointerDown={(e) => {
              handleOverviewPointerDown("A", e);
            }}
            onPointerMove={(e) => {
              handleOverviewPointerMove("A", e);
            }}
            onPointerUp={() => {
              handleOverviewPointerUp("A");
            }}
          />
        </div>
        <div className="detail-row">
          <canvas
            ref={detailCanvasARef}
            className="detail-canvas"
            data-testid="detail-canvas-a"
            aria-label="Deck A Scrolling Waveform"
          />
          {renderHudPool("A", hudARef)}
        </div>
      </div>

      {/* Deck B Detail + Overview */}
      <div
        className={`waveform-lane lane-b ${activeDeck === "B" ? "lane-active" : ""}`}
        onMouseDown={() => {
          onSelectDeck("B");
        }}
      >
        <div className="detail-row">
          <canvas
            ref={detailCanvasBRef}
            className="detail-canvas"
            data-testid="detail-canvas-b"
            aria-label="Deck B Scrolling Waveform"
          />
          {renderHudPool("B", hudBRef)}
        </div>
        <div className="overview-row">
          <span className="lane-pill deck-b-pill">B</span>
          <span className="lane-track-label">
            {decks.B.detail !== null
              ? `${decks.B.detail.track.artist} — ${decks.B.detail.track.title}`
              : "Drop or Load Track into Deck B"}
          </span>
          <canvas
            ref={overviewCanvasBRef}
            className="overview-canvas"
            data-testid="overview-canvas-b"
            aria-label="Deck B Overview Scrub Bar"
            onPointerDown={(e) => {
              handleOverviewPointerDown("B", e);
            }}
            onPointerMove={(e) => {
              handleOverviewPointerMove("B", e);
            }}
            onPointerUp={() => {
              handleOverviewPointerUp("B");
            }}
          />
        </div>
      </div>
    </section>
  );
}
