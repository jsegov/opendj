import { Lock, Pause, Play, RefreshCw, Repeat, X } from "lucide-react";
import type { CueRecordDto, DeckIdDto, QuantizeResolutionDto } from "../bindings";
import type { DeckTelemetryFrame } from "../ipc/binary";
import type { DeckUiState } from "../state/useStudioState";
import {
  BEAT_LOOP_OPTIONS,
  type KeyNotationMode,
  type PitchRangePercent,
  QUANTIZE_OPTIONS,
  cueColorToCss,
  formatBpm,
  formatMusicalKey,
  formatPitchPercent,
  formatTimecodeMs,
  getKeyAccentColor,
  hotCueLetter,
} from "../utils/music";

interface DeckPanelProps {
  readonly deckId: DeckIdDto;
  readonly isActive: boolean;
  readonly deckState: DeckUiState;
  readonly telemetry: DeckTelemetryFrame;
  readonly keyNotation: KeyNotationMode;
  readonly onFocus: () => void;
  readonly onPlayPause: () => void;
  readonly onCue: (pressed: boolean) => void;
  readonly onSync: () => void;
  readonly onToggleKeyLock: (enabled: boolean) => void;
  readonly onSetQuantize: (enabled: boolean, resolution: QuantizeResolutionDto) => void;
  readonly onSetPitchRate: (rate: number) => void;
  readonly onSetPitchRange: (range: PitchRangePercent) => void;
  readonly onBeatJump: (beats: number) => void;
  readonly onSetBeatLoop: (num: number, den: number) => void;
  readonly onExitLoop: () => void;
  readonly onTriggerHotCue: (slot: number) => void;
  readonly onDeleteHotCue: (slot: number) => void;
}

const PITCH_RANGES: readonly PitchRangePercent[] = [6, 10, 16, 100];
const BEAT_JUMP_STEPS: readonly number[] = [-16, -4, -1, 1, 4, 16];
const HOT_CUE_SLOTS = [0, 1, 2, 3, 4, 5, 6, 7] as const;

export function DeckPanel({
  deckId,
  isActive,
  deckState,
  telemetry,
  keyNotation,
  onFocus,
  onPlayPause,
  onCue,
  onSync,
  onToggleKeyLock,
  onSetQuantize,
  onSetPitchRate,
  onSetPitchRange,
  onBeatJump,
  onSetBeatLoop,
  onExitLoop,
  onTriggerHotCue,
  onDeleteHotCue,
}: DeckPanelProps) {
  const track = deckState.detail?.track ?? null;
  const cues = deckState.detail?.cues ?? [];
  const hotCueBySlot = new Map<number, CueRecordDto>();
  for (const cue of cues) {
    if (cue.slot.kind === "hot") {
      hotCueBySlot.set(cue.slot.index, cue);
    }
  }

  const effectiveBpm =
    telemetry.effectiveBpmX100 > 0 ? telemetry.effectiveBpmX100 / 100 : (track?.bpm ?? null);
  const originalBpm =
    telemetry.originalBpmX100 > 0 ? telemetry.originalBpmX100 / 100 : (track?.bpm ?? null);

  const elapsedMs =
    telemetry.sampleRateHz > 0 ? (telemetry.samplePos / telemetry.sampleRateHz) * 1000 : 0;
  const durationMs =
    track?.duration_ms ??
    (telemetry.sampleRateHz > 0 ? (telemetry.durationFrames / telemetry.sampleRateHz) * 1000 : 0);
  const remainingMs = Math.max(0, durationMs - elapsedMs);

  const keyLabel =
    track !== null ? formatMusicalKey(track.key_camelot, track.key_classic, keyNotation) : "--";
  const keyAccent = getKeyAccentColor(track?.key_camelot ?? null);

  const maxDelta = deckState.pitchRange === 100 ? 0.5 : deckState.pitchRange / 100;
  const minRate = Math.max(0.5, 1 - maxDelta);
  const maxRate = Math.min(2.0, 1 + (deckState.pitchRange === 100 ? 1.0 : maxDelta));
  const clampedRate = Math.max(minRate, Math.min(maxRate, telemetry.playbackRate || 1.0));

  const accentClass = deckId === "A" ? "deck-accent-a" : "deck-accent-b";

  return (
    <section
      className={`deck-panel ${accentClass} ${isActive ? "deck-panel-active" : ""}`}
      aria-label={`Deck ${deckId}`}
      data-testid={`deck-panel-${deckId.toLowerCase()}`}
      onMouseDown={onFocus}
    >
      {/* Deck Meta & Readout Header */}
      <div className="deck-header">
        <div className="deck-title-block">
          <div className="deck-id-row">
            <span className={`deck-badge ${deckId === "A" ? "deck-a-pill" : "deck-b-pill"}`}>
              DECK {deckId}
            </span>
            {deckState.loading && <span className="status-pill">LOADING…</span>}
            {telemetry.loopActive && <span className="status-pill loop-pill">LOOP</span>}
            <span className="key-badge" style={{ borderColor: keyAccent, color: keyAccent }}>
              {keyLabel}
            </span>
          </div>
          <div className="deck-track-title" title={track?.title ?? "No Track Loaded"}>
            {track !== null ? track.title : "No Track Loaded"}
          </div>
          <div className="deck-track-artist">
            {track !== null
              ? `${track.artist}${track.album !== null ? ` · ${track.album}` : ""}`
              : "Select a track from the library"}
          </div>
        </div>

        <div className="deck-readouts">
          <div className="bpm-readout">
            <span className="bpm-value" data-testid={`deck-${deckId.toLowerCase()}-bpm`}>
              {formatBpm(effectiveBpm)}
            </span>
            <span className="bpm-sub">
              BPM {originalBpm !== null ? `(${formatBpm(originalBpm)})` : ""}
            </span>
          </div>
          <div className="time-readout">
            <span className="time-elapsed">{formatTimecodeMs(elapsedMs)}</span>
            <span className="time-remaining">-{formatTimecodeMs(remainingMs)}</span>
          </div>
        </div>
      </div>

      {/* Transport + Sync / Key Lock / Quantize + Pitch */}
      <div className="deck-controls-grid">
        <div className="transport-column">
          <div className="transport-main-row">
            <button
              type="button"
              className={`transport-btn play-btn ${telemetry.playing ? "is-playing" : ""}`}
              aria-label={`Deck ${deckId} Play Pause`}
              data-testid={`deck-${deckId.toLowerCase()}-play`}
              onClick={onPlayPause}
            >
              {telemetry.playing ? <Pause size={16} /> : <Play size={16} />}
              <span>{telemetry.playing ? "PAUSE" : "PLAY"}</span>
            </button>

            <button
              type="button"
              className="transport-btn cue-btn"
              aria-label={`Deck ${deckId} Cue`}
              onPointerDown={() => {
                onCue(true);
              }}
              onPointerUp={() => {
                onCue(false);
              }}
              onPointerLeave={() => {
                onCue(false);
              }}
            >
              CUE
            </button>

            <button
              type="button"
              className="transport-btn sync-btn"
              aria-label={`Deck ${deckId} Sync`}
              onClick={onSync}
            >
              <RefreshCw size={13} />
              <span>SYNC</span>
            </button>
          </div>

          <div className="transport-secondary-row">
            <button
              type="button"
              className={`mini-toggle-btn ${telemetry.keyLock ? "active-cyan" : ""}`}
              aria-label={`Deck ${deckId} Key Lock`}
              aria-pressed={telemetry.keyLock}
              onClick={() => {
                onToggleKeyLock(!telemetry.keyLock);
              }}
            >
              <Lock size={12} />
              <span>MT</span>
            </button>

            <button
              type="button"
              className={`mini-toggle-btn ${telemetry.quantizeEnabled ? "active-red" : ""}`}
              aria-label={`Deck ${deckId} Quantize`}
              aria-pressed={telemetry.quantizeEnabled}
              onClick={() => {
                onSetQuantize(!telemetry.quantizeEnabled, deckState.quantizeResolution);
              }}
            >
              <span>Q</span>
            </button>

            <select
              className="mini-select"
              aria-label={`Deck ${deckId} Quantize Resolution`}
              value={deckState.quantizeResolution}
              onChange={(e) => {
                onSetQuantize(telemetry.quantizeEnabled, e.target.value as QuantizeResolutionDto);
              }}
            >
              {QUANTIZE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label} Beat
                </option>
              ))}
            </select>
          </div>

          {/* Beat Jump */}
          <div className="beat-row">
            <span className="micro-label">JUMP</span>
            <div className="micro-btn-strip">
              {BEAT_JUMP_STEPS.map((beats) => (
                <button
                  key={beats}
                  type="button"
                  className="micro-btn"
                  onClick={() => {
                    onBeatJump(beats);
                  }}
                >
                  {beats > 0 ? `+${String(beats)}` : String(beats)}
                </button>
              ))}
            </div>
          </div>

          {/* Beat Loop */}
          <div className="beat-row">
            <span className="micro-label">LOOP</span>
            <div className="micro-btn-strip loop-strip">
              {BEAT_LOOP_OPTIONS.map((opt) => (
                <button
                  key={opt.label}
                  type="button"
                  className="micro-btn"
                  onClick={() => {
                    onSetBeatLoop(opt.numerator, opt.denominator);
                  }}
                >
                  {opt.label}
                </button>
              ))}
              <button
                type="button"
                className={`micro-btn exit-loop-btn ${telemetry.loopActive ? "active-amber" : ""}`}
                onClick={onExitLoop}
                title="Exit Active Loop"
              >
                <Repeat size={11} />
                <span>EXIT</span>
              </button>
            </div>
          </div>
        </div>

        {/* Tempo / Pitch Control */}
        <div className="pitch-column">
          <div className="pitch-top">
            <span className="micro-label">TEMPO</span>
            <button
              type="button"
              className="pitch-reset-btn"
              title="Reset Tempo to 0.00%"
              onClick={() => {
                onSetPitchRate(1.0);
              }}
            >
              {formatPitchPercent(clampedRate)}
            </button>
          </div>

          <input
            type="range"
            className="pitch-slider"
            aria-label={`Deck ${deckId} Tempo Pitch`}
            min={minRate}
            max={maxRate}
            step={0.0005}
            value={clampedRate}
            onChange={(e) => {
              onSetPitchRate(Number(e.target.value));
            }}
            onDoubleClick={() => {
              onSetPitchRate(1.0);
            }}
          />

          <div className="pitch-ranges">
            {PITCH_RANGES.map((rng) => (
              <button
                key={rng}
                type="button"
                className={`range-btn ${deckState.pitchRange === rng ? "active" : ""}`}
                onClick={() => {
                  onSetPitchRange(rng);
                }}
              >
                {rng === 100 ? "WIDE" : `±${String(rng)}%`}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Hot Cue A–H Pad Grid */}
      <fieldset
        className="hot-cue-grid fieldset-reset"
        aria-label={`Deck ${deckId} Hot Cues A to H`}
      >
        {HOT_CUE_SLOTS.map((slot) => {
          const cue = hotCueBySlot.get(slot);
          const letter = hotCueLetter(slot);
          const color = cue !== undefined ? cueColorToCss(cue.color, slot) : undefined;
          return (
            <div key={slot} className="hot-cue-cell">
              <button
                type="button"
                className={`hot-cue-pad ${cue !== undefined ? "is-set" : ""}`}
                style={
                  color !== undefined
                    ? {
                        borderColor: color,
                        boxShadow: `inset 0 0 12px ${color}33`,
                      }
                    : undefined
                }
                data-testid={`deck-${deckId.toLowerCase()}-hotcue-${letter}`}
                title={
                  cue !== undefined
                    ? `Hot Cue ${letter} (${formatTimecodeMs(cue.in_time_ms)}) — Click to jump, Shift+Click to delete`
                    : `Hot Cue ${letter} — Click to set at playhead`
                }
                onClick={(e) => {
                  if (e.shiftKey && cue !== undefined) {
                    onDeleteHotCue(slot);
                  } else {
                    onTriggerHotCue(slot);
                  }
                }}
              >
                <span className="pad-letter" style={color !== undefined ? { color } : undefined}>
                  {letter}
                </span>
                <span className="pad-meta">
                  {cue !== undefined ? formatTimecodeMs(cue.in_time_ms) : "EMPTY"}
                </span>
              </button>
              {cue !== undefined && (
                <button
                  type="button"
                  className="pad-clear-btn"
                  aria-label={`Delete Deck ${deckId} Hot Cue ${letter}`}
                  onClick={() => {
                    onDeleteHotCue(slot);
                  }}
                >
                  <X size={10} />
                </button>
              )}
            </div>
          );
        })}
      </fieldset>
    </section>
  );
}
