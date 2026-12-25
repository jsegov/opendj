import {
  Activity,
  AlertTriangle,
  BookmarkPlus,
  CheckCircle2,
  Flag,
  Repeat,
  Sliders,
  Trash2,
} from "lucide-react";
import { useRef, useState } from "react";
import type {
  BeatGridEditOp,
  CueColorDto,
  CueInputDto,
  CueRecordDto,
  DeckIdDto,
  TrackDetailDto,
  TrackMirDetailDto,
} from "../bindings";
import type { TelemetryFrame } from "../ipc/binary";
import {
  PHRASE_VISUAL_META,
  PIONEER_ACTIVE_LOOP_HEX,
  REKORDBOX_MEMORY_PALETTE,
  cueColorToCss,
  cueColorToHex,
  formatBpm,
  formatTimecodeMs,
  hexToCueColor,
  hotCueLetter,
} from "../utils/music";

type InspectorTarget = "selected" | "deckA" | "deckB";

interface CueInspectorProps {
  readonly selectedDetail: TrackDetailDto | null;
  readonly selectedMir: TrackMirDetailDto | null;
  readonly deckADetail: TrackDetailDto | null;
  readonly deckAMir: TrackMirDetailDto | null;
  readonly deckBDetail: TrackDetailDto | null;
  readonly deckBMir: TrackMirDetailDto | null;
  readonly telemetry: TelemetryFrame;
  readonly onUpsertCue: (trackId: number, input: CueInputDto) => Promise<void>;
  readonly onDeleteCue: (trackId: number, cueId: number) => Promise<void>;
  readonly onEditBeatGrid: (trackId: number, op: BeatGridEditOp) => Promise<void>;
  readonly onSetTrackBarOne: (trackId: number, timeMs: number, timeUs: number) => Promise<void>;
  readonly onSeekDeck: (deck: DeckIdDto, frame: number) => Promise<void>;
}

function CueRowEditor({
  cue,
  bpm,
  onSave,
  onDelete,
}: {
  readonly cue: CueRecordDto;
  readonly bpm: number;
  readonly onSave: (input: CueInputDto) => Promise<void>;
  readonly onDelete: () => Promise<void>;
}) {
  const [comment, setComment] = useState<string>(cue.comment);
  const [showPalette, setShowPalette] = useState<boolean>(false);

  const isMemory = cue.slot.kind === "memory";
  const badgeLabel =
    cue.slot.kind === "hot" ? hotCueLetter(cue.slot.index) : cue.is_active_loop ? "ACT" : "MEM";
  const colorCss = cue.is_active_loop
    ? PIONEER_ACTIVE_LOOP_HEX
    : cueColorToCss(cue.color, cue.slot.kind === "hot" ? cue.slot.index : 0);

  const buildInput = (overrides: Partial<CueInputDto>): CueInputDto => ({
    slot: cue.slot,
    is_active_loop: cue.is_active_loop,
    in_time_ms: cue.in_time_ms,
    in_time_us: cue.in_time_us,
    out_time_ms: cue.out_time_ms,
    out_time_us: cue.out_time_us,
    color: cue.color,
    comment,
    loop_fraction: cue.loop_fraction,
    ...overrides,
  });

  const handleToggleActiveLoop = (): void => {
    if (!isMemory) {
      return;
    }
    if (cue.is_active_loop) {
      void onSave(buildInput({ is_active_loop: false }));
    } else {
      const beatMs = Math.round(60_000 / Math.max(40, bpm));
      const outMs = cue.out_time_ms ?? cue.in_time_ms + beatMs * 8;
      const red = REKORDBOX_MEMORY_PALETTE[1];
      void onSave(
        buildInput({
          is_active_loop: true,
          out_time_ms: outMs,
          color:
            red !== undefined
              ? { color_id: red.colorId, color_table_index: null, r: red.r, g: red.g, b: red.b }
              : cue.color,
          loop_fraction: cue.loop_fraction ?? { numerator: 8, denominator: 1 },
        }),
      );
    }
  };

  const handleSelectColor = (color: CueColorDto): void => {
    void onSave(buildInput({ color }));
    setShowPalette(false);
  };

  return (
    <div
      className={`cue-item ${cue.is_active_loop ? "cue-item-active-loop" : ""}`}
      data-testid={`cue-item-${String(cue.id)}`}
    >
      <div className="cue-item-top">
        <button
          type="button"
          className={`cue-color-swatch ${cue.is_active_loop ? "swatch-pioneer-red" : ""}`}
          style={{ backgroundColor: colorCss }}
          title="Choose Cue Color"
          aria-label={`Change color for cue ${badgeLabel}`}
          onClick={() => {
            setShowPalette((p) => !p);
          }}
        >
          {badgeLabel}
        </button>

        <div className="cue-item-meta">
          <div className="cue-time-line mono">
            <span>{formatTimecodeMs(cue.in_time_ms)}</span>
            {cue.out_time_ms !== null && (
              <span className={`loop-span ${cue.is_active_loop ? "loop-span-red" : ""}`}>
                {" "}
                → {formatTimecodeMs(cue.out_time_ms)}
              </span>
            )}
          </div>
          <input
            type="text"
            className="cue-comment-input"
            aria-label={`Comment for cue ${badgeLabel}`}
            placeholder="Cue comment..."
            value={comment}
            onChange={(e) => {
              setComment(e.target.value);
            }}
            onBlur={() => {
              if (comment !== cue.comment) {
                void onSave(buildInput({ comment }));
              }
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                void onSave(buildInput({ comment }));
                e.currentTarget.blur();
              }
            }}
          />
        </div>

        <div className="cue-item-actions">
          {isMemory && (
            <button
              type="button"
              className={`mini-toggle-btn ${cue.is_active_loop ? "active-pioneer-red" : ""}`}
              aria-label={`Toggle Active Loop for cue ${String(cue.id)}`}
              aria-pressed={cue.is_active_loop}
              title="Active Loop (Pioneer Red — auto-engages on CDJ/deck)"
              onClick={handleToggleActiveLoop}
            >
              <Repeat size={11} />
            </button>
          )}
          <button
            type="button"
            className="icon-btn danger"
            aria-label={`Delete cue ${String(cue.id)}`}
            onClick={() => {
              void onDelete();
            }}
          >
            <Trash2 size={12} />
          </button>
        </div>
      </div>

      {showPalette && (
        <fieldset
          className="palette-popover fieldset-reset"
          aria-label="Rekordbox Cue Color Palette"
        >
          {REKORDBOX_MEMORY_PALETTE.map((swatch) => (
            <button
              key={swatch.colorId}
              type="button"
              className="palette-dot"
              style={{ backgroundColor: swatch.hex }}
              title={swatch.name}
              aria-label={`Set color ${swatch.name}`}
              onClick={() => {
                handleSelectColor({
                  color_id: isMemory ? swatch.colorId : 0,
                  color_table_index: isMemory ? null : swatch.colorId * 7,
                  r: swatch.r,
                  g: swatch.g,
                  b: swatch.b,
                });
              }}
            />
          ))}
          <label className="custom-color-label" title="Custom RGB Color">
            <input
              type="color"
              className="custom-color-input"
              aria-label="Custom RGB Cue Color"
              value={cueColorToHex(cue.color)}
              onChange={(e) => {
                handleSelectColor(hexToCueColor(e.target.value, isMemory ? 1 : 0));
              }}
            />
          </label>
        </fieldset>
      )}
    </div>
  );
}

export function CueInspector({
  selectedDetail,
  selectedMir,
  deckADetail,
  deckAMir,
  deckBDetail,
  deckBMir,
  telemetry,
  onUpsertCue,
  onDeleteCue,
  onEditBeatGrid,
  onSetTrackBarOne,
  onSeekDeck,
}: CueInspectorProps) {
  const [target, setTarget] = useState<InspectorTarget>("selected");
  const [bpmInput, setBpmInput] = useState<string>("");
  const tapTimesRef = useRef<number[]>([]);
  const [tappedBpm, setTappedBpm] = useState<number | null>(null);

  const detail =
    target === "deckA"
      ? deckADetail
      : target === "deckB"
        ? deckBDetail
        : (selectedDetail ?? deckADetail ?? deckBDetail);

  const mir =
    target === "deckA"
      ? deckAMir
      : target === "deckB"
        ? deckBMir
        : (selectedMir ?? deckAMir ?? deckBMir);

  const matchingDeckId: DeckIdDto | null =
    target === "deckA"
      ? "A"
      : target === "deckB"
        ? "B"
        : detail !== null && deckADetail?.track.id === detail.track.id
          ? "A"
          : detail !== null && deckBDetail?.track.id === detail.track.id
            ? "B"
            : null;

  const activeDeckTel = matchingDeckId === "B" ? telemetry.deckB : telemetry.deckA;
  const playheadMs =
    activeDeckTel.sampleRateHz > 0
      ? Math.round((activeDeckTel.samplePos / activeDeckTel.sampleRateHz) * 1000)
      : 0;

  const track = detail?.track ?? null;
  const beatGrid = detail?.beat_grid ?? null;
  const cues = detail?.cues ?? [];
  const currentBpm =
    beatGrid !== null && beatGrid.entries[0] !== undefined
      ? beatGrid.entries[0].bpm_x100 / 100
      : (track?.bpm ?? 128);

  const handleTapBpm = (): void => {
    if (track === null) {
      return;
    }
    const now = performance.now();
    const prev = tapTimesRef.current;
    const last = prev[prev.length - 1];
    if (last !== undefined && now - last > 2000) {
      tapTimesRef.current = [now];
      setTappedBpm(null);
      return;
    }
    const next = [...prev, now].slice(-8);
    tapTimesRef.current = next;
    if (next.length >= 2) {
      const first = next[0];
      const latest = next[next.length - 1];
      if (first !== undefined && latest !== undefined && latest > first) {
        const avgIntervalMs = (latest - first) / (next.length - 1);
        const computed = Math.max(40, Math.min(240, 60_000 / avgIntervalMs));
        const rounded = Number(computed.toFixed(2));
        setTappedBpm(rounded);
        if (next.length >= 4) {
          void onEditBeatGrid(track.id, { op: "set_bpm", bpm: rounded });
        }
      }
    }
  };

  const handleAddMemoryCue = (asActiveLoop: boolean): void => {
    if (track === null) {
      return;
    }
    const beatMs = Math.round(60_000 / Math.max(40, currentBpm));
    const palette = asActiveLoop ? REKORDBOX_MEMORY_PALETTE[1] : REKORDBOX_MEMORY_PALETTE[0];
    void onUpsertCue(track.id, {
      slot: { kind: "memory" },
      is_active_loop: asActiveLoop,
      in_time_ms: playheadMs,
      in_time_us: 0,
      out_time_ms: asActiveLoop ? playheadMs + beatMs * 8 : null,
      out_time_us: 0,
      color:
        palette !== undefined
          ? {
              color_id: palette.colorId,
              color_table_index: null,
              r: palette.r,
              g: palette.g,
              b: palette.b,
            }
          : null,
      comment: asActiveLoop ? "Active Loop" : "Memory Cue",
      loop_fraction: asActiveLoop ? { numerator: 8, denominator: 1 } : null,
    });
  };

  const hotCues = cues
    .filter((c) => c.slot.kind === "hot")
    .sort((a, b) =>
      a.slot.kind === "hot" && b.slot.kind === "hot" ? a.slot.index - b.slot.index : 0,
    );
  const memoryCues = cues
    .filter((c) => c.slot.kind === "memory")
    .sort((a, b) => a.in_time_ms - b.in_time_ms);
  const activeLoopCount = memoryCues.filter((c) => c.is_active_loop).length;

  const trackDurationMs = Math.max(1, track?.duration_ms ?? 1);

  return (
    <aside
      className="cue-inspector"
      aria-label="Cue and Beatgrid Inspector"
      data-testid="cue-inspector"
    >
      <div className="panel-header">
        <span className="section-tag">CUE &amp; GRID INSPECTOR</span>
        <div className="segmented-group">
          <button
            type="button"
            className={`seg-btn ${target === "selected" ? "active" : ""}`}
            onClick={() => {
              setTarget("selected");
            }}
          >
            Track
          </button>
          <button
            type="button"
            className={`seg-btn ${target === "deckA" ? "active" : ""}`}
            onClick={() => {
              setTarget("deckA");
            }}
          >
            A
          </button>
          <button
            type="button"
            className={`seg-btn ${target === "deckB" ? "active" : ""}`}
            onClick={() => {
              setTarget("deckB");
            }}
          >
            B
          </button>
        </div>
      </div>

      {track === null ? (
        <div className="inspector-empty">
          Select a track or load a deck to edit cues and beatgrid.
        </div>
      ) : (
        <div className="inspector-body">
          <div className="inspector-track-summary">
            <div className="inspector-track-title" title={track.title}>
              {track.title}
            </div>
            <div className="inspector-track-sub">{track.artist}</div>
          </div>

          {/* MIR Downbeat Anchor & Clickable Phrase Seek Strip */}
          {mir !== null && (
            <div className="inspector-section" data-testid="mir-anchor-section">
              <div className="inspector-section-head">
                <span className="micro-label">
                  <Flag size={11} /> MIR DOWNBEAT
                </span>
                {mir.needs_bar_one_check ? (
                  <span className="mir-badge mir-badge-amber" data-testid="bar-one-status-badge">
                    <AlertTriangle size={10} />
                    <span>CHECK BAR 1</span>
                  </span>
                ) : (
                  <span className="mir-badge mir-badge-green" data-testid="bar-one-status-badge">
                    <CheckCircle2 size={10} />
                    <span>{mir.bar_one_verified ? "BAR 1 VERIFIED" : "BAR 1 OK"}</span>
                  </span>
                )}
              </div>

              <div className="mir-meta-row">
                <span className="mono-tiny">
                  Conf {Math.round(mir.phrase_confidence_x1000 / 10)}% · E{String(mir.energy_1_10)}
                  /10
                  {mir.functional_role !== null
                    ? ` · ${mir.functional_role.replace("_", " ").toUpperCase()}`
                    : ""}
                </span>
                <button
                  type="button"
                  className={`micro-btn ${mir.needs_bar_one_check ? "active-amber" : ""}`}
                  data-testid="set-bar-one-btn"
                  title="Anchor Bar 1 downbeat at current playhead and re-segment phrases (zero audio re-decode)"
                  onClick={() => {
                    void onSetTrackBarOne(track.id, playheadMs, 0);
                  }}
                >
                  Set Bar 1
                </button>
              </div>

              {mir.phrases.length > 0 && (
                <fieldset
                  className="phrase-seek-strip fieldset-reset"
                  aria-label="Track Phrase Seek Strip"
                  data-testid="phrase-seek-strip"
                >
                  {mir.phrases.map((phrase) => {
                    const meta = PHRASE_VISUAL_META[phrase.label];
                    const widthPct = Math.max(
                      4,
                      ((phrase.end_ms - phrase.start_ms) / trackDurationMs) * 100,
                    );
                    const targetDeck = matchingDeckId ?? "A";
                    const sr =
                      (targetDeck === "B"
                        ? telemetry.deckB.sampleRateHz
                        : telemetry.deckA.sampleRateHz) || track.sample_rate_hz;
                    return (
                      <button
                        key={phrase.index}
                        type="button"
                        className="phrase-seek-seg"
                        style={{
                          width: `${widthPct.toFixed(2)}%`,
                          backgroundColor: `${meta.hex}33`,
                          borderTopColor: meta.hex,
                          color: meta.hex,
                        }}
                        title={`${meta.shortLabel} · Bar ${String(phrase.start_bar + 1)}–${String(phrase.end_bar)} (${formatTimecodeMs(phrase.start_ms)})`}
                        onClick={() => {
                          if (matchingDeckId !== null) {
                            void onSeekDeck(
                              matchingDeckId,
                              Math.round((phrase.start_ms / 1000) * sr),
                            );
                          }
                        }}
                      >
                        <span className="phrase-seg-text">{meta.shortLabel}</span>
                      </button>
                    );
                  })}
                </fieldset>
              )}
            </div>
          )}

          {/* Beatgrid Editor */}
          <div className="inspector-section">
            <div className="inspector-section-head">
              <span className="micro-label">
                <Sliders size={11} /> BEATGRID
              </span>
              <span className="mono-chip" data-testid="inspector-bpm">
                {formatBpm(currentBpm)} BPM · {beatGrid?.mode.toUpperCase() ?? "NONE"}
              </span>
            </div>

            <div className="grid-btn-row">
              <button
                type="button"
                className="micro-btn"
                onClick={() => {
                  void onEditBeatGrid(track.id, { op: "nudge_ms", delta_ms: -10 });
                }}
              >
                -10ms
              </button>
              <button
                type="button"
                className="micro-btn"
                onClick={() => {
                  void onEditBeatGrid(track.id, { op: "nudge_ms", delta_ms: -1 });
                }}
              >
                -1ms
              </button>
              <button
                type="button"
                className="micro-btn"
                onClick={() => {
                  void onEditBeatGrid(track.id, { op: "nudge_ms", delta_ms: 1 });
                }}
              >
                +1ms
              </button>
              <button
                type="button"
                className="micro-btn"
                onClick={() => {
                  void onEditBeatGrid(track.id, { op: "nudge_ms", delta_ms: 10 });
                }}
              >
                +10ms
              </button>
            </div>

            <div className="grid-btn-row">
              <button
                type="button"
                className="micro-btn"
                onClick={() => {
                  void onEditBeatGrid(track.id, { op: "half_bpm" });
                }}
              >
                ÷2 BPM
              </button>
              <button
                type="button"
                className="micro-btn"
                onClick={() => {
                  void onEditBeatGrid(track.id, { op: "double_bpm" });
                }}
              >
                ×2 BPM
              </button>
              <button
                type="button"
                className="micro-btn"
                title="Set Beat 1 Downbeat at current playhead"
                onClick={() => {
                  void onEditBeatGrid(track.id, {
                    op: "set_first_beat",
                    time_ms: playheadMs,
                    time_us: 0,
                  });
                }}
              >
                Beat 1
              </button>
              <button type="button" className="micro-btn tap-btn" onClick={handleTapBpm}>
                <Activity size={11} />
                <span>{tappedBpm !== null ? tappedBpm.toFixed(1) : "TAP"}</span>
              </button>
            </div>

            <div className="bpm-set-row">
              <input
                type="number"
                className="studio-input mono"
                aria-label="Set Explicit BPM"
                step="0.01"
                min="20"
                max="300"
                placeholder={formatBpm(currentBpm)}
                value={bpmInput}
                onChange={(e) => {
                  setBpmInput(e.target.value);
                }}
              />
              <button
                type="button"
                className="btn-ghost btn-xs"
                onClick={() => {
                  const parsed = Number.parseFloat(bpmInput);
                  if (Number.isFinite(parsed) && parsed >= 20 && parsed <= 300) {
                    void onEditBeatGrid(track.id, { op: "set_bpm", bpm: parsed });
                    setBpmInput("");
                  }
                }}
              >
                Set BPM
              </button>
            </div>
          </div>

          {/* Cues & Active Loops + CDJ Slot Budget */}
          <div className="inspector-section">
            <div className="inspector-section-head">
              <span className="micro-label">CUES &amp; LOOPS ({String(cues.length)})</span>
              <div className="header-actions">
                <button
                  type="button"
                  className="micro-btn"
                  title="Add Memory Cue at playhead"
                  onClick={() => {
                    handleAddMemoryCue(false);
                  }}
                >
                  <BookmarkPlus size={11} />
                  <span>+Cue</span>
                </button>
                <button
                  type="button"
                  className="micro-btn active-pioneer-red"
                  title="Add Pioneer Red Active Loop (8 beats) at playhead"
                  onClick={() => {
                    handleAddMemoryCue(true);
                  }}
                >
                  <Repeat size={11} />
                  <span>+ActLoop</span>
                </button>
              </div>
            </div>

            <div className="cdj-slot-budget mono" data-testid="cdj-slot-budget">
              <span className={hotCues.length >= 8 ? "budget-warn" : ""}>
                HOT {String(hotCues.length)}/8
              </span>
              <span>·</span>
              <span className={memoryCues.length >= 10 ? "budget-warn" : ""}>
                MEM {String(memoryCues.length)}/10
              </span>
              <span>·</span>
              <span className={activeLoopCount >= 1 ? "budget-red" : ""}>
                ACT {String(activeLoopCount)}/1
              </span>
            </div>

            <div className="cue-list">
              {hotCues.length > 0 && <div className="cue-group-label">HOT CUES (A–H)</div>}
              {hotCues.map((cue) => (
                <CueRowEditor
                  key={`${String(cue.id)}-${cue.comment}`}
                  cue={cue}
                  bpm={currentBpm}
                  onSave={(input) => onUpsertCue(track.id, input)}
                  onDelete={() => onDeleteCue(track.id, cue.id)}
                />
              ))}

              {memoryCues.length > 0 && (
                <div className="cue-group-label">MEMORY CUES &amp; LOOPS</div>
              )}
              {memoryCues.map((cue) => (
                <CueRowEditor
                  key={`${String(cue.id)}-${cue.comment}`}
                  cue={cue}
                  bpm={currentBpm}
                  onSave={(input) => onUpsertCue(track.id, input)}
                  onDelete={() => onDeleteCue(track.id, cue.id)}
                />
              ))}

              {cues.length === 0 && (
                <div className="inspector-empty-small">
                  No cues saved yet. Click a Hot Cue pad or +Cue above.
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </aside>
  );
}
