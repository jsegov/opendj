import type { DeckIdDto } from "../bindings";
import type { TelemetryFrame } from "../ipc/binary";
import type { DeckUiState } from "../state/useStudioState";

interface MixerStripProps {
  readonly deckA: DeckUiState;
  readonly deckB: DeckUiState;
  readonly telemetry: TelemetryFrame;
  readonly crossfader: number;
  readonly masterGainDb: number;
  readonly onSetEq: (deck: DeckIdDto, band: "low" | "mid" | "high", valueDb: number) => void;
  readonly onToggleEqKill: (deck: DeckIdDto, band: "low" | "mid" | "high") => void;
  readonly onSetFader: (deck: DeckIdDto, value: number) => void;
  readonly onSetCrossfader: (value: number) => void;
  readonly onSetMasterGain: (valueDb: number) => void;
}

const VU_SEGMENTS = 12;
const VU_LEVELS = [11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0] as const;

function VuMeterColumn({
  left,
  right,
  label,
}: {
  readonly left: number;
  readonly right: number;
  readonly label: string;
}) {
  const renderBar = (level: number, ch: string) => {
    const litCount = Math.round(Math.max(0, Math.min(1, level)) * VU_SEGMENTS);
    return (
      <div className="vu-bar" aria-label={`${label} ${ch} VU`}>
        {VU_LEVELS.map((segIndex) => {
          const isLit = segIndex < litCount;
          const zone = segIndex >= 10 ? "vu-red" : segIndex >= 7 ? "vu-amber" : "vu-green";
          return <span key={segIndex} className={`vu-seg ${zone} ${isLit ? "lit" : ""}`} />;
        })}
      </div>
    );
  };

  return (
    <div className="vu-stereo">
      <div className="vu-bars">
        {renderBar(left, "Left")}
        {renderBar(right, "Right")}
      </div>
      <span className="vu-label">{label}</span>
    </div>
  );
}

function EqBank({
  deckId,
  deck,
  onSetEq,
  onToggleEqKill,
}: {
  readonly deckId: DeckIdDto;
  readonly deck: DeckUiState;
  readonly onSetEq: (deck: DeckIdDto, band: "low" | "mid" | "high", valueDb: number) => void;
  readonly onToggleEqKill: (deck: DeckIdDto, band: "low" | "mid" | "high") => void;
}) {
  const bands: readonly {
    readonly key: "high" | "mid" | "low";
    readonly label: string;
    readonly value: number;
    readonly killed: boolean;
  }[] = [
    { key: "high", label: "HI", value: deck.eqHigh, killed: deck.eqHighKilled },
    { key: "mid", label: "MID", value: deck.eqMid, killed: deck.eqMidKilled },
    { key: "low", label: "LOW", value: deck.eqLow, killed: deck.eqLowKilled },
  ];

  return (
    <div className="eq-bank">
      {bands.map((b) => (
        <div key={b.key} className="eq-row">
          <button
            type="button"
            className={`eq-kill-btn ${b.killed ? "killed" : ""}`}
            aria-label={`Deck ${deckId} ${b.label} EQ Kill`}
            aria-pressed={b.killed}
            onClick={() => {
              onToggleEqKill(deckId, b.key);
            }}
          >
            {b.label}
          </button>
          <input
            type="range"
            className="eq-slider"
            aria-label={`Deck ${deckId} ${b.label} EQ`}
            min={-26}
            max={6}
            step={0.5}
            value={b.killed ? -26 : b.value}
            onChange={(e) => {
              onSetEq(deckId, b.key, Number(e.target.value));
            }}
            onDoubleClick={() => {
              onSetEq(deckId, b.key, 0);
            }}
          />
        </div>
      ))}
    </div>
  );
}

export function MixerStrip({
  deckA,
  deckB,
  telemetry,
  crossfader,
  masterGainDb,
  onSetEq,
  onToggleEqKill,
  onSetFader,
  onSetCrossfader,
  onSetMasterGain,
}: MixerStripProps) {
  return (
    <section className="mixer-strip" aria-label="2-Channel Isolator Mixer">
      <div className="mixer-top-row">
        <span className="section-tag">MIXER</span>
        <div className="master-gain-control">
          <span className="micro-label">MST</span>
          <input
            type="range"
            className="master-slider"
            aria-label="Master Gain"
            min={-30}
            max={6}
            step={0.5}
            value={masterGainDb}
            onChange={(e) => {
              onSetMasterGain(Number(e.target.value));
            }}
            onDoubleClick={() => {
              onSetMasterGain(0);
            }}
          />
          <span className="mono-tiny">
            {masterGainDb >= 0 ? `+${masterGainDb.toFixed(1)}` : masterGainDb.toFixed(1)}dB
          </span>
        </div>
      </div>

      <div className="mixer-channels">
        {/* Channel A EQ + Fader */}
        <div className="mixer-ch">
          <EqBank deckId="A" deck={deckA} onSetEq={onSetEq} onToggleEqKill={onToggleEqKill} />
          <div className="fader-row">
            <span className="micro-label">CH A</span>
            <input
              type="range"
              className="fader-slider"
              aria-label="Deck A Channel Fader"
              min={0}
              max={1}
              step={0.01}
              value={deckA.fader}
              onChange={(e) => {
                onSetFader("A", Number(e.target.value));
              }}
            />
          </div>
        </div>

        {/* Center Live Stereo VU Meters */}
        <div className="mixer-meters">
          <VuMeterColumn left={telemetry.deckA.vuLeft} right={telemetry.deckA.vuRight} label="A" />
          <VuMeterColumn
            left={telemetry.masterVuLeft}
            right={telemetry.masterVuRight}
            label="MST"
          />
          <VuMeterColumn left={telemetry.deckB.vuLeft} right={telemetry.deckB.vuRight} label="B" />
        </div>

        {/* Channel B EQ + Fader */}
        <div className="mixer-ch">
          <EqBank deckId="B" deck={deckB} onSetEq={onSetEq} onToggleEqKill={onToggleEqKill} />
          <div className="fader-row">
            <span className="micro-label">CH B</span>
            <input
              type="range"
              className="fader-slider"
              aria-label="Deck B Channel Fader"
              min={0}
              max={1}
              step={0.01}
              value={deckB.fader}
              onChange={(e) => {
                onSetFader("B", Number(e.target.value));
              }}
            />
          </div>
        </div>
      </div>

      {/* Crossfader */}
      <div className="crossfader-row">
        <span className="xfade-end deck-a-text">A</span>
        <input
          type="range"
          className="crossfader-slider"
          aria-label="Master Crossfader"
          min={-1}
          max={1}
          step={0.01}
          value={crossfader}
          onChange={(e) => {
            onSetCrossfader(Number(e.target.value));
          }}
          onDoubleClick={() => {
            onSetCrossfader(0);
          }}
        />
        <span className="xfade-end deck-b-text">B</span>
      </div>
    </section>
  );
}
