import { Compass, Lock, Unlock } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { ArcActSpecDto, PlannedTransitionDto, SetSlotDto } from "../bindings";
import { getKeyAccentColor } from "../utils/music";
import { TransitionNodePill } from "./TransitionNodePill";

interface SetSlotStripProps {
  readonly slots: readonly SetSlotDto[];
  readonly transitions: readonly PlannedTransitionDto[];
  readonly acts: readonly ArcActSpecDto[];
  readonly selectedSlotIndex: number | null;
  readonly selectedTransitionIndex: number | null;
  readonly busy: boolean;
  readonly onSelectSlot: (slotIndex: number) => void;
  readonly onSelectTransition: (fromSlot: number) => void;
  readonly onTogglePin: (slotIndex: number, pinned: boolean) => void;
  readonly onAuditionTransition: (fromSlot: number) => void;
  readonly onFindBridge: (fromSlot: number) => void;
  readonly onExplorePivotForSlot: (slot: SetSlotDto) => void;
}

const SLOT_CARD_WIDTH = 208;
const TRANSITION_PILL_WIDTH = 114;
const ITEM_GAP = 8;
const ITEM_STRIDE = SLOT_CARD_WIDTH + TRANSITION_PILL_WIDTH + ITEM_GAP * 2;
const OVERSCAN = 3;

export function SetSlotStrip({
  slots,
  transitions,
  acts,
  selectedSlotIndex,
  selectedTransitionIndex,
  busy,
  onSelectSlot,
  onSelectTransition,
  onTogglePin,
  onAuditionTransition,
  onFindBridge,
  onExplorePivotForSlot,
}: SetSlotStripProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [scrollLeft, setScrollLeft] = useState<number>(0);
  const [viewportWidth, setViewportWidth] = useState<number>(1080);

  useEffect(() => {
    const el = scrollRef.current;
    if (el === null) {
      return;
    }
    const updateWidth = (): void => {
      const next = el.clientWidth;
      if (next > 0) {
        setViewportWidth(next);
      }
    };
    updateWidth();
    const observer = new ResizeObserver(updateWidth);
    observer.observe(el);
    return () => {
      observer.disconnect();
    };
  }, []);

  // Scroll selected slot smoothly into view when picked from MacroArcChart
  useEffect(() => {
    const el = scrollRef.current;
    if (el === null || selectedSlotIndex === null || slots.length === 0) {
      return;
    }
    const targetLeft = selectedSlotIndex * ITEM_STRIDE;
    const targetRight = targetLeft + SLOT_CARD_WIDTH;
    if (targetLeft < el.scrollLeft) {
      el.scrollLeft = Math.max(0, targetLeft - 24);
      setScrollLeft(el.scrollLeft);
    } else if (targetRight > el.scrollLeft + viewportWidth) {
      el.scrollLeft = Math.max(0, targetRight - viewportWidth + 24);
      setScrollLeft(el.scrollLeft);
    }
  }, [selectedSlotIndex, slots.length, viewportWidth]);

  const totalCount = slots.length;
  const effectiveViewport = Math.max(360, viewportWidth);
  const startIdx = Math.max(0, Math.floor(scrollLeft / ITEM_STRIDE) - OVERSCAN);
  const visibleSpan = Math.ceil(effectiveViewport / ITEM_STRIDE) + OVERSCAN * 2;
  const endIdx = Math.min(totalCount - 1, startIdx + visibleSpan);
  const totalCanvasWidth =
    totalCount > 0
      ? Math.max(effectiveViewport, totalCount * ITEM_STRIDE - TRANSITION_PILL_WIDTH)
      : effectiveViewport;

  const visibleSlots: SetSlotDto[] = [];
  for (let i = startIdx; i <= endIdx; i += 1) {
    const s = slots[i];
    if (s !== undefined) {
      visibleSlots.push(s);
    }
  }

  return (
    <section className="slot-strip-section" data-testid="set-slot-strip">
      <div className="slot-strip-header">
        <div className="slot-strip-title-group">
          <span className="section-tag">HORIZONTAL SET TIMELINE</span>
          <span className="mono-chip" data-testid="slot-strip-count">
            {String(totalCount)} slots
          </span>
          {totalCount > 0 && (
            <span className="mono-tiny" data-testid="slot-strip-window">
              Virtualized window #{String(startIdx + 1)}–#{String(endIdx + 1)} of{" "}
              {String(totalCount)}
            </span>
          )}
        </div>
        <span className="hint-text">
          Pin anchor tracks to lock against agent patches · Audition any transition live
        </span>
      </div>

      <div
        ref={scrollRef}
        className="slot-strip-viewport"
        data-testid="set-slot-strip-scroll"
        onScroll={(e) => {
          setScrollLeft(e.currentTarget.scrollLeft);
        }}
      >
        {totalCount === 0 ? (
          <div className="slot-strip-empty">
            No slots in this plan yet. Choose a duration (30m–8h) or track count and click{" "}
            <strong>Solve Set Arc</strong>.
          </div>
        ) : (
          <div className="slot-strip-canvas" style={{ width: `${String(totalCanvasWidth)}px` }}>
            {visibleSlots.map((slot) => {
              const isSelected = selectedSlotIndex === slot.slot_index;
              const transition = transitions[slot.slot_index] ?? null;
              const actName = acts[slot.act_index]?.name ?? `Act ${String(slot.act_index + 1)}`;
              const keyColor = getKeyAccentColor(slot.effective_camelot);
              const leftPx = slot.slot_index * ITEM_STRIDE;

              return (
                <div
                  key={slot.slot_index}
                  className="slot-strip-item-group"
                  style={{
                    transform: `translateX(${String(leftPx)}px)`,
                    width: `${String(ITEM_STRIDE)}px`,
                  }}
                >
                  <article
                    className={`set-slot-card ${isSelected ? "selected" : ""} ${
                      slot.pinned ? "pinned" : ""
                    }`}
                    data-testid={`set-slot-card-${String(slot.slot_index)}`}
                    data-pinned={slot.pinned ? "true" : "false"}
                  >
                    <div className="slot-card-top">
                      <button
                        type="button"
                        className="slot-index-badge mono"
                        onClick={() => {
                          onSelectSlot(slot.slot_index);
                        }}
                      >
                        #{String(slot.slot_index + 1)}
                      </button>
                      <span className="slot-act-tag" title={actName}>
                        A{String(slot.act_index + 1)}
                      </span>
                      <span
                        className="slot-key-pill mono"
                        style={{ color: keyColor, borderColor: keyColor }}
                      >
                        {slot.effective_camelot}
                      </span>
                      <span
                        className={`slot-kl-pill ${slot.key_lock ? "kl-on" : "kl-off"}`}
                        title={
                          slot.key_lock
                            ? "Key Lock ON (Master Tempo)"
                            : "Key Lock OFF (Semitone Repitch)"
                        }
                      >
                        {slot.key_lock ? "KL ON" : "KL OFF"}
                      </span>
                      <button
                        type="button"
                        className={`slot-pin-btn ${slot.pinned ? "is-pinned" : ""}`}
                        aria-label={
                          slot.pinned
                            ? `Unpin slot ${String(slot.slot_index + 1)}`
                            : `Pin slot ${String(slot.slot_index + 1)}`
                        }
                        aria-pressed={slot.pinned}
                        disabled={busy}
                        data-testid={`slot-pin-btn-${String(slot.slot_index)}`}
                        onClick={() => {
                          onTogglePin(slot.slot_index, !slot.pinned);
                        }}
                      >
                        {slot.pinned ? <Lock size={12} /> : <Unlock size={12} />}
                      </button>
                    </div>

                    <button
                      type="button"
                      className="slot-card-body"
                      onClick={() => {
                        onSelectSlot(slot.slot_index);
                      }}
                    >
                      <div className="slot-title" title={slot.title}>
                        {slot.title}
                      </div>
                      <div className="slot-artist" title={slot.artist}>
                        {slot.artist}
                      </div>
                    </button>

                    <div className="slot-metrics-row mono-tiny">
                      <span>{slot.target_bpm.toFixed(1)} BPM</span>
                      <span>
                        Bars {String(slot.entry_bar + 1)}–{String(slot.exit_bar + 1)}
                      </span>
                      <span className={`vocal-pill vocal-${slot.vocal_class}`}>
                        {slot.vocal_class === "lead"
                          ? "VOCAL"
                          : slot.vocal_class === "chops"
                            ? "CHOPS"
                            : "INST"}
                      </span>
                    </div>

                    <div className="slot-energy-row">
                      <span className="mono-tiny">E{String(slot.energy_overall)}</span>
                      <div className="slot-energy-track" aria-hidden="true">
                        <div
                          className="slot-energy-fill"
                          style={{ width: `${String(Math.min(100, slot.energy_overall))}%` }}
                        />
                      </div>
                      <button
                        type="button"
                        className="slot-pivot-btn"
                        title="Explore 5-lane Vibe-Pivot candidates from this slot"
                        data-testid={`slot-pivot-btn-${String(slot.slot_index)}`}
                        onClick={() => {
                          onSelectSlot(slot.slot_index);
                          onExplorePivotForSlot(slot);
                        }}
                      >
                        <Compass size={11} />
                      </button>
                    </div>
                  </article>

                  {transition !== null && (
                    <TransitionNodePill
                      transition={transition}
                      isSelected={selectedTransitionIndex === transition.from_slot}
                      busy={busy}
                      onSelect={() => {
                        onSelectTransition(transition.from_slot);
                      }}
                      onAuditionBlend={() => {
                        onAuditionTransition(transition.from_slot);
                      }}
                      onFindBridge={() => {
                        onFindBridge(transition.from_slot);
                      }}
                    />
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
