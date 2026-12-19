import { ZoomIn, ZoomOut } from "lucide-react";
import { type PointerEvent, useEffect, useRef } from "react";
import type { DeckIdDto } from "../bindings";
import type { TelemetryFrame } from "../ipc/binary";
import type { DeckUiState } from "../state/useStudioState";
import type { WaveformMode } from "../utils/music";
import { OverviewRenderer } from "../webgl/OverviewRenderer";
import { WaveformRenderer } from "../webgl/WaveformRenderer";
import { computeZoomFactor, interpolateSamplePos } from "../webgl/math";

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
}

const WAVEFORM_MODES: readonly { readonly value: WaveformMode; readonly label: string }[] = [
  { value: "three_band", label: "3-Band" },
  { value: "rgb", label: "RGB" },
  { value: "blue", label: "Blue" },
];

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
}: StackedWaveformsProps) {
  const detailCanvasARef = useRef<HTMLCanvasElement | null>(null);
  const detailCanvasBRef = useRef<HTMLCanvasElement | null>(null);
  const overviewCanvasARef = useRef<HTMLCanvasElement | null>(null);
  const overviewCanvasBRef = useRef<HTMLCanvasElement | null>(null);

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
  const latestPropsRef = useRef({ decks, waveformMode, zoomScaleIdx });
  latestPropsRef.current = { decks, waveformMode, zoomScaleIdx };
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
      detailA.resize(Math.max(300, rDA.width), Math.max(64, rDA.height), dpr);
      detailB.resize(Math.max(300, rDB.width), Math.max(64, rDB.height), dpr);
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
      } = latestPropsRef.current;

      const deckATel = frame.deckA;
      const deckBTel = frame.deckB;
      const isPlaying = deckATel.playing || deckBTel.playing;

      const posA = interpolateSamplePos(deckATel, frame.receivedAtMs, nowMs);
      const posB = interpolateSamplePos(deckBTel, frame.receivedAtMs, nowMs);

      const sig = `${String(posA)}|${String(posB)}|${curMode}|${String(curZoom)}|${String(deckATel.loopActive)}|${String(deckBTel.loopActive)}|${String(deckATel.effectiveBpmX100)}|${String(deckBTel.effectiveBpmX100)}`;

      if (!isPlaying && !dirtyRef.current && sig === lastRenderedSig) {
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
      });

      overviewA.render({
        progress: deckATel.trackLoaded ? posA / durFramesA : 0,
        durationMs: durMsA,
        mode: curMode,
        loopActive: deckATel.loopActive,
        loopInMs: deckATel.activeLoopInMs,
        loopOutMs: deckATel.activeLoopOutMs,
        cues: curDecks.A.detail?.cues ?? [],
      });

      overviewB.render({
        progress: deckBTel.trackLoaded ? posB / durFramesB : 0,
        durationMs: durMsB,
        mode: curMode,
        loopActive: deckBTel.loopActive,
        loopInMs: deckBTel.activeLoopInMs,
        loopOutMs: deckBTel.activeLoopOutMs,
        cues: curDecks.B.detail?.cues ?? [],
      });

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
