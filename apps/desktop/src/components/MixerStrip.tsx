import { useEffect, useRef } from "react";
import type { DeckIdDto } from "../bindings";
import {
  AUTOMATED_PARAM_EQ_HIGH,
  AUTOMATED_PARAM_EQ_LOW,
  AUTOMATED_PARAM_EQ_MID,
  AUTOMATED_PARAM_FADER,
  AUTOMATED_PARAM_FILTER,
  type TelemetryFrame,
} from "../ipc/binary";
import type { DeckUiState } from "../state/useStudioState";

interface MixerStripProps {
  readonly deckA: DeckUiState;
  readonly deckB: DeckUiState;
  readonly telemetryRef: React.RefObject<TelemetryFrame>;
  readonly telemetry: TelemetryFrame;
  readonly crossfader: number;
  readonly masterGainDb: number;
  readonly onSetEq: (deck: DeckIdDto, band: "low" | "mid" | "high", valueDb: number) => void;
  readonly onToggleEqKill: (deck: DeckIdDto, band: "low" | "mid" | "high") => void;
  readonly onSetFilter: (deck: DeckIdDto, value: number) => void;
  readonly onSetFader: (deck: DeckIdDto, value: number) => void;
  readonly onSetCrossfader: (value: number) => void;
  readonly onSetMasterGain: (valueDb: number) => void;
}

type ControlKey =
  | "A:eqHigh"
  | "A:eqMid"
  | "A:eqLow"
  | "A:filter"
  | "A:fader"
  | "B:eqHigh"
  | "B:eqMid"
  | "B:eqLow"
  | "B:filter"
  | "B:fader"
  | "master:crossfader"
  | "master:gain";

type KillKey = "A:high" | "A:mid" | "A:low" | "B:high" | "B:mid" | "B:low";

interface ControlDomRefs {
  input: HTMLInputElement | null;
  container: HTMLDivElement | null;
  fill: HTMLSpanElement | null;
  lastWritten: number;
}

const VU_SEGMENTS = 12;
const VU_LEVELS = [11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0] as const;

function normEq(db: number): number {
  return Math.max(0, Math.min(1, (Math.max(-26, Math.min(6, db)) + 26) / 32));
}

function normFilter(val: number): number {
  return Math.max(0, Math.min(1, (Math.max(-1, Math.min(1, val)) + 1) * 0.5));
}

function normMaster(db: number): number {
  return Math.max(0, Math.min(1, (Math.max(-30, Math.min(6, db)) + 30) / 36));
}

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

interface ChannelControlsProps {
  readonly deckId: DeckIdDto;
  readonly deck: DeckUiState;
  readonly registerInput: (key: ControlKey, el: HTMLInputElement | null) => void;
  readonly registerContainer: (key: ControlKey, el: HTMLDivElement | null) => void;
  readonly registerFill: (key: ControlKey, el: HTMLSpanElement | null) => void;
  readonly registerKill: (key: KillKey, el: HTMLButtonElement | null) => void;
  readonly beginTakeOver: (key: ControlKey, commitCurrent: (val: number) => void) => void;
  readonly endTakeOver: (key: ControlKey) => void;
  readonly onSetEq: (deck: DeckIdDto, band: "low" | "mid" | "high", valueDb: number) => void;
  readonly onToggleEqKill: (deck: DeckIdDto, band: "low" | "mid" | "high") => void;
  readonly onSetFilter: (deck: DeckIdDto, value: number) => void;
  readonly onSetFader: (deck: DeckIdDto, value: number) => void;
}

function ChannelControls({
  deckId,
  deck,
  registerInput,
  registerContainer,
  registerFill,
  registerKill,
  beginTakeOver,
  endTakeOver,
  onSetEq,
  onToggleEqKill,
  onSetFilter,
  onSetFader,
}: ChannelControlsProps) {
  const idLower = deckId.toLowerCase();
  const bands: readonly {
    readonly key: "high" | "mid" | "low";
    readonly controlKey: ControlKey;
    readonly killKey: KillKey;
    readonly label: string;
    readonly value: number;
    readonly killed: boolean;
  }[] = [
    {
      key: "high",
      controlKey: `${deckId}:eqHigh`,
      killKey: `${deckId}:high`,
      label: "HI",
      value: deck.eqHigh,
      killed: deck.eqHighKilled,
    },
    {
      key: "mid",
      controlKey: `${deckId}:eqMid`,
      killKey: `${deckId}:mid`,
      label: "MID",
      value: deck.eqMid,
      killed: deck.eqMidKilled,
    },
    {
      key: "low",
      controlKey: `${deckId}:eqLow`,
      killKey: `${deckId}:low`,
      label: "LOW",
      value: deck.eqLow,
      killed: deck.eqLowKilled,
    },
  ];

  const filterKey: ControlKey = `${deckId}:filter`;
  const faderKey: ControlKey = `${deckId}:fader`;

  return (
    <div className="mixer-ch">
      <div className="eq-bank">
        {bands.map((b) => {
          const displayVal = b.killed ? -26 : Math.max(-26, Math.min(6, b.value));
          return (
            <div
              key={b.key}
              className="eq-row mixer-auto-wrap"
              data-testid={`mixer-wrap-${b.key}-${idLower}`}
              data-automated="false"
              ref={(el) => {
                registerContainer(b.controlKey, el);
              }}
            >
              <button
                type="button"
                className={`eq-kill-btn ${b.killed ? "killed" : ""}`}
                aria-label={`Deck ${deckId} ${b.label} EQ Kill`}
                aria-pressed={b.killed}
                data-killed={b.killed ? "true" : "false"}
                ref={(el) => {
                  registerKill(b.killKey, el);
                }}
                onPointerDown={() => {
                  beginTakeOver(b.controlKey, () => {
                    // Kill click below handles IPC command.
                  });
                }}
                onPointerUp={() => {
                  endTakeOver(b.controlKey);
                }}
                onClick={() => {
                  onToggleEqKill(deckId, b.key);
                }}
              >
                {b.label}
              </button>
              <div className="slider-track-shell">
                <span
                  className="slider-auto-fill"
                  style={{ transform: `scaleX(${String(normEq(displayVal))})` }}
                  ref={(el) => {
                    registerFill(b.controlKey, el);
                  }}
                />
                <input
                  type="range"
                  className="eq-slider"
                  aria-label={`Deck ${deckId} ${b.label} EQ`}
                  data-testid={`mixer-eq-${b.key}-${idLower}`}
                  min={-26}
                  max={6}
                  step={0.5}
                  value={displayVal}
                  ref={(el) => {
                    registerInput(b.controlKey, el);
                  }}
                  onPointerDown={() => {
                    beginTakeOver(b.controlKey, (val) => {
                      onSetEq(deckId, b.key, val);
                    });
                  }}
                  onKeyDown={() => {
                    beginTakeOver(b.controlKey, (val) => {
                      onSetEq(deckId, b.key, val);
                    });
                  }}
                  onPointerUp={() => {
                    endTakeOver(b.controlKey);
                  }}
                  onPointerCancel={() => {
                    endTakeOver(b.controlKey);
                  }}
                  onBlur={() => {
                    endTakeOver(b.controlKey);
                  }}
                  onChange={(e) => {
                    onSetEq(deckId, b.key, Number(e.target.value));
                  }}
                  onDoubleClick={() => {
                    onSetEq(deckId, b.key, 0);
                  }}
                />
              </div>
            </div>
          );
        })}

        {/* Bipolar ZDF-SVF DJ Filter (-1 LPF .. 0 bypass .. +1 HPF) */}
        <div
          className="eq-row filter-row mixer-auto-wrap"
          data-testid={`mixer-wrap-filter-${idLower}`}
          data-automated="false"
          ref={(el) => {
            registerContainer(filterKey, el);
          }}
        >
          <button
            type="button"
            className={`eq-kill-btn filter-tag ${Math.abs(deck.filter) > 0.02 ? "filter-active" : ""}`}
            title="Double-click or click to reset bipolar filter to bypass (0.0)"
            aria-label={`Reset Deck ${deckId} Filter`}
            onClick={() => {
              onSetFilter(deckId, 0);
            }}
          >
            FLT
          </button>
          <div className="slider-track-shell">
            <span
              className="slider-auto-fill filter-fill"
              style={{ transform: `scaleX(${String(normFilter(deck.filter))})` }}
              ref={(el) => {
                registerFill(filterKey, el);
              }}
            />
            <input
              type="range"
              className="eq-slider filter-slider"
              aria-label={`Deck ${deckId} Filter`}
              data-testid={`mixer-filter-${idLower}`}
              min={-1}
              max={1}
              step={0.01}
              value={deck.filter}
              ref={(el) => {
                registerInput(filterKey, el);
              }}
              onPointerDown={() => {
                beginTakeOver(filterKey, (val) => {
                  onSetFilter(deckId, val);
                });
              }}
              onKeyDown={() => {
                beginTakeOver(filterKey, (val) => {
                  onSetFilter(deckId, val);
                });
              }}
              onPointerUp={() => {
                endTakeOver(filterKey);
              }}
              onPointerCancel={() => {
                endTakeOver(filterKey);
              }}
              onBlur={() => {
                endTakeOver(filterKey);
              }}
              onChange={(e) => {
                onSetFilter(deckId, Number(e.target.value));
              }}
              onDoubleClick={() => {
                onSetFilter(deckId, 0);
              }}
            />
          </div>
        </div>
      </div>

      {/* Channel Volume Fader */}
      <div
        className="fader-row mixer-auto-wrap"
        data-testid={`mixer-wrap-fader-${idLower}`}
        data-automated="false"
        ref={(el) => {
          registerContainer(faderKey, el);
        }}
      >
        <span className="micro-label">CH {deckId}</span>
        <div className="slider-track-shell">
          <span
            className="slider-auto-fill fader-fill"
            style={{ transform: `scaleX(${String(Math.max(0, Math.min(1, deck.fader)))})` }}
            ref={(el) => {
              registerFill(faderKey, el);
            }}
          />
          <input
            type="range"
            className="fader-slider"
            aria-label={`Deck ${deckId} Channel Fader`}
            data-testid={`mixer-fader-${idLower}`}
            min={0}
            max={1}
            step={0.01}
            value={deck.fader}
            ref={(el) => {
              registerInput(faderKey, el);
            }}
            onPointerDown={() => {
              beginTakeOver(faderKey, (val) => {
                onSetFader(deckId, val);
              });
            }}
            onKeyDown={() => {
              beginTakeOver(faderKey, (val) => {
                onSetFader(deckId, val);
              });
            }}
            onPointerUp={() => {
              endTakeOver(faderKey);
            }}
            onPointerCancel={() => {
              endTakeOver(faderKey);
            }}
            onBlur={() => {
              endTakeOver(faderKey);
            }}
            onChange={(e) => {
              onSetFader(deckId, Number(e.target.value));
            }}
          />
        </div>
      </div>
    </div>
  );
}

export function MixerStrip({
  deckA,
  deckB,
  telemetryRef,
  telemetry,
  crossfader,
  masterGainDb,
  onSetEq,
  onToggleEqKill,
  onSetFilter,
  onSetFader,
  onSetCrossfader,
  onSetMasterGain,
}: MixerStripProps) {
  const controlsRef = useRef<Partial<Record<ControlKey, ControlDomRefs>>>({});
  const killsRef = useRef<Partial<Record<KillKey, HTMLButtonElement | null>>>({});
  const draggingRef = useRef<Set<ControlKey>>(new Set());

  const getOrCreateControl = (key: ControlKey): ControlDomRefs => {
    let entry = controlsRef.current[key];
    if (entry === undefined) {
      entry = { input: null, container: null, fill: null, lastWritten: Number.NaN };
      controlsRef.current[key] = entry;
    }
    return entry;
  };

  const registerInput = (key: ControlKey, el: HTMLInputElement | null): void => {
    getOrCreateControl(key).input = el;
  };

  const registerContainer = (key: ControlKey, el: HTMLDivElement | null): void => {
    getOrCreateControl(key).container = el;
  };

  const registerFill = (key: ControlKey, el: HTMLSpanElement | null): void => {
    getOrCreateControl(key).fill = el;
  };

  const registerKill = (key: KillKey, el: HTMLButtonElement | null): void => {
    killsRef.current[key] = el;
  };

  const beginTakeOver = (key: ControlKey, commitCurrent: (val: number) => void): void => {
    draggingRef.current.add(key);
    const entry = controlsRef.current[key];
    if (entry?.container !== null && entry?.container !== undefined) {
      const wasAutomated = entry.container.dataset.automated === "true";
      entry.container.dataset.automated = "false";
      if (wasAutomated && entry.input !== null) {
        const numeric = Number(entry.input.value);
        if (Number.isFinite(numeric)) {
          commitCurrent(numeric);
        }
      }
    }
  };

  const endTakeOver = (key: ControlKey): void => {
    draggingRef.current.delete(key);
  };

  // Ref-driven 60–120 fps live automation slider animation loop (0 per-frame React re-renders)
  useEffect(() => {
    let rafId = 0;
    let lastSeq = -1;

    const applyControl = (
      key: ControlKey,
      val: number,
      normVal: number,
      automated: boolean,
    ): void => {
      const entry = controlsRef.current[key];
      if (entry === undefined) {
        return;
      }
      if (draggingRef.current.has(key)) {
        if (entry.container !== null) {
          entry.container.dataset.automated = "false";
        }
        return;
      }
      if (entry.container !== null) {
        const nextAuto = automated ? "true" : "false";
        if (entry.container.dataset.automated !== nextAuto) {
          entry.container.dataset.automated = nextAuto;
        }
      }
      if (automated || Math.abs(val - entry.lastWritten) > 1e-3) {
        entry.lastWritten = val;
        if (entry.input !== null) {
          entry.input.value = String(Number(val.toFixed(3)));
        }
        if (entry.fill !== null) {
          entry.fill.style.transform = `scaleX(${String(Math.max(0, Math.min(1, normVal)))})`;
        }
      }
    };

    const applyKill = (key: KillKey, killed: boolean): void => {
      const btn = killsRef.current[key];
      if (btn === null || btn === undefined) {
        return;
      }
      const next = killed ? "true" : "false";
      if (btn.dataset.killed !== next) {
        btn.dataset.killed = next;
        btn.setAttribute("aria-pressed", next);
        btn.classList.toggle("killed", killed);
      }
    };

    const tick = (): void => {
      const frame = telemetryRef.current;
      const active =
        frame.activeAutomationGroup !== 0 ||
        frame.deckA.playing ||
        frame.deckB.playing ||
        frame.automationSequence !== lastSeq;

      if (active) {
        lastSeq = frame.automationSequence;

        const syncDeck = (id: DeckIdDto, tel: TelemetryFrame["deckA"]): void => {
          const m = tel.automatedParamMask;
          const lowVal = tel.eqLowKill ? -26 : Math.max(-26, Math.min(6, tel.eqLowDb));
          const midVal = tel.eqMidKill ? -26 : Math.max(-26, Math.min(6, tel.eqMidDb));
          const highVal = tel.eqHighKill ? -26 : Math.max(-26, Math.min(6, tel.eqHighDb));
          const filtVal = Math.max(-1, Math.min(1, tel.filterPosition));
          const faderVal = Math.max(0, Math.min(1, tel.fader));

          applyControl(`${id}:eqLow`, lowVal, normEq(lowVal), (m & AUTOMATED_PARAM_EQ_LOW) !== 0);
          applyControl(`${id}:eqMid`, midVal, normEq(midVal), (m & AUTOMATED_PARAM_EQ_MID) !== 0);
          applyControl(
            `${id}:eqHigh`,
            highVal,
            normEq(highVal),
            (m & AUTOMATED_PARAM_EQ_HIGH) !== 0,
          );
          applyControl(
            `${id}:filter`,
            filtVal,
            normFilter(filtVal),
            (m & AUTOMATED_PARAM_FILTER) !== 0,
          );
          applyControl(`${id}:fader`, faderVal, faderVal, (m & AUTOMATED_PARAM_FADER) !== 0);

          applyKill(`${id}:low`, tel.eqLowKill);
          applyKill(`${id}:mid`, tel.eqMidKill);
          applyKill(`${id}:high`, tel.eqHighKill);
        };

        syncDeck("A", frame.deckA);
        syncDeck("B", frame.deckB);
        applyControl(
          "master:crossfader",
          frame.crossfader,
          (frame.crossfader + 1) * 0.5,
          frame.crossfaderAutomated,
        );
        applyControl(
          "master:gain",
          frame.masterGainDb,
          normMaster(frame.masterGainDb),
          frame.masterGainAutomated,
        );
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [telemetryRef]);

  return (
    <section className="mixer-strip" aria-label="2-Channel Isolator Mixer">
      <div className="mixer-top-row">
        <span className="section-tag">MIXER</span>
        <div
          className="master-gain-control mixer-auto-wrap"
          data-automated="false"
          ref={(el) => {
            registerContainer("master:gain", el);
          }}
        >
          <span className="micro-label">MST</span>
          <input
            type="range"
            className="master-slider"
            aria-label="Master Gain"
            min={-30}
            max={6}
            step={0.5}
            value={masterGainDb}
            ref={(el) => {
              registerInput("master:gain", el);
            }}
            onPointerDown={() => {
              beginTakeOver("master:gain", onSetMasterGain);
            }}
            onKeyDown={() => {
              beginTakeOver("master:gain", onSetMasterGain);
            }}
            onPointerUp={() => {
              endTakeOver("master:gain");
            }}
            onBlur={() => {
              endTakeOver("master:gain");
            }}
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
          {telemetry.monitorDuckActive && (
            <span className="duck-pill" data-testid="monitor-duck-pill">
              {telemetry.masterMonitorDuckDb.toFixed(0)} dB DUCK
            </span>
          )}
        </div>
      </div>

      <div className="mixer-channels">
        <ChannelControls
          deckId="A"
          deck={deckA}
          registerInput={registerInput}
          registerContainer={registerContainer}
          registerFill={registerFill}
          registerKill={registerKill}
          beginTakeOver={beginTakeOver}
          endTakeOver={endTakeOver}
          onSetEq={onSetEq}
          onToggleEqKill={onToggleEqKill}
          onSetFilter={onSetFilter}
          onSetFader={onSetFader}
        />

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

        <ChannelControls
          deckId="B"
          deck={deckB}
          registerInput={registerInput}
          registerContainer={registerContainer}
          registerFill={registerFill}
          registerKill={registerKill}
          beginTakeOver={beginTakeOver}
          endTakeOver={endTakeOver}
          onSetEq={onSetEq}
          onToggleEqKill={onToggleEqKill}
          onSetFilter={onSetFilter}
          onSetFader={onSetFader}
        />
      </div>

      {/* Crossfader */}
      <div
        className="crossfader-row mixer-auto-wrap"
        data-automated="false"
        ref={(el) => {
          registerContainer("master:crossfader", el);
        }}
      >
        <span className="xfade-end deck-a-text">A</span>
        <input
          type="range"
          className="crossfader-slider"
          aria-label="Master Crossfader"
          min={-1}
          max={1}
          step={0.01}
          value={crossfader}
          ref={(el) => {
            registerInput("master:crossfader", el);
          }}
          onPointerDown={() => {
            beginTakeOver("master:crossfader", onSetCrossfader);
          }}
          onKeyDown={() => {
            beginTakeOver("master:crossfader", onSetCrossfader);
          }}
          onPointerUp={() => {
            endTakeOver("master:crossfader");
          }}
          onBlur={() => {
            endTakeOver("master:crossfader");
          }}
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
