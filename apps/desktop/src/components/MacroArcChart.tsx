import type { ArcActSpecDto, PlannedTransitionDto, SetSlotDto } from "../bindings";
import { getKeyAccentColor } from "../utils/music";

interface MacroArcChartProps {
  readonly acts: readonly ArcActSpecDto[];
  readonly slots: readonly SetSlotDto[];
  readonly transitions: readonly PlannedTransitionDto[];
  readonly selectedSlotIndex: number | null;
  readonly onSelectSlot: (slotIndex: number) => void;
}

const SVG_W = 960;
const SVG_H = 196;
const PAD_L = 44;
const PAD_R = 24;
const PAD_T = 26;
const PAD_B = 26;
const PLOT_W = SVG_W - PAD_L - PAD_R;
const PLOT_H = SVG_H - PAD_T - PAD_B;

const ACT_BAND_FILLS: readonly string[] = [
  "rgba(56, 189, 248, 0.08)",
  "rgba(14, 165, 233, 0.11)",
  "rgba(236, 72, 153, 0.09)",
  "rgba(251, 146, 60, 0.09)",
  "rgba(99, 102, 241, 0.09)",
];

function energyToY(energy: number): number {
  const clamped = Math.max(0, Math.min(100, energy));
  return PAD_T + PLOT_H * (1 - clamped / 100);
}

function slotToX(index: number, count: number): number {
  if (count <= 1) {
    return PAD_L + PLOT_W * 0.5;
  }
  return PAD_L + (index / (count - 1)) * PLOT_W;
}

export function MacroArcChart({
  acts,
  slots,
  transitions,
  selectedSlotIndex,
  onSelectSlot,
}: MacroArcChartProps) {
  const totalFrac = Math.max(
    0.01,
    acts.reduce((acc, act) => acc + Math.max(0.01, act.fraction), 0),
  );

  // Build act band geometry & target energy polyline
  let fracCursor = 0;
  const actBands = acts.map((act, idx) => {
    const startNorm = fracCursor / totalFrac;
    fracCursor += Math.max(0.01, act.fraction);
    const endNorm = idx === acts.length - 1 ? 1 : fracCursor / totalFrac;
    const x1 = PAD_L + startNorm * PLOT_W;
    const x2 = PAD_L + endNorm * PLOT_W;
    return {
      idx,
      act,
      x1,
      width: Math.max(4, x2 - x1),
      yStart: energyToY(act.target_energy_start),
      yEnd: energyToY(act.target_energy_end),
      fill: ACT_BAND_FILLS[idx % ACT_BAND_FILLS.length] ?? "rgba(56, 189, 248, 0.08)",
    };
  });

  const targetEnergyPoints = actBands
    .flatMap((band) => [
      `${band.x1.toFixed(1)},${band.yStart.toFixed(1)}`,
      `${(band.x1 + band.width).toFixed(1)},${band.yEnd.toFixed(1)}`,
    ])
    .join(" ");

  // Compute BPM range for secondary dashed BPM contour
  const bpms = slots.map((s) => s.target_bpm);
  const minBpm = bpms.length > 0 ? Math.min(...bpms) - 4 : 118;
  const maxBpm = bpms.length > 0 ? Math.max(...bpms) + 4 : 136;
  const bpmSpan = Math.max(4, maxBpm - minBpm);
  const bpmToY = (bpm: number): number => {
    const norm = Math.max(0, Math.min(1, (bpm - minBpm) / bpmSpan));
    return PAD_T + PLOT_H * (1 - norm);
  };

  const slotPoints = slots.map((slot, idx) => ({
    slot,
    x: slotToX(idx, slots.length),
    yEnergy: energyToY(slot.energy_overall),
    yBpm: bpmToY(slot.target_bpm),
  }));

  const energyPolyline = slotPoints
    .map((pt) => `${pt.x.toFixed(1)},${pt.yEnergy.toFixed(1)}`)
    .join(" ");

  const bpmPolyline = slotPoints.map((pt) => `${pt.x.toFixed(1)},${pt.yBpm.toFixed(1)}`).join(" ");

  const areaPath =
    slotPoints.length >= 2
      ? [
          `M ${(slotPoints[0]?.x ?? PAD_L).toFixed(1)} ${(PAD_T + PLOT_H).toFixed(1)}`,
          ...slotPoints.map((pt) => `L ${pt.x.toFixed(1)} ${pt.yEnergy.toFixed(1)}`),
          `L ${(slotPoints[slotPoints.length - 1]?.x ?? PAD_L + PLOT_W).toFixed(1)} ${(PAD_T + PLOT_H).toFixed(1)}`,
          "Z",
        ].join(" ")
      : "";

  const selectedSlot =
    selectedSlotIndex !== null ? (slots[selectedSlotIndex] ?? null) : (slots[0] ?? null);

  return (
    <section className="macro-arc-panel" data-testid="macro-arc-panel">
      <div className="macro-arc-header">
        <div className="macro-arc-title-group">
          <span className="section-tag">MACRO SET ARC</span>
          <span className="arc-legend-item">
            <span className="legend-swatch legend-target" />
            Target Energy
          </span>
          <span className="arc-legend-item">
            <span className="legend-swatch legend-actual" />
            Slot Energy
          </span>
          <span className="arc-legend-item">
            <span className="legend-swatch legend-bpm" />
            BPM Contour
          </span>
          <span className="arc-legend-item">
            <span className="legend-swatch legend-pin" />
            Pinned
          </span>
          <span className="arc-legend-item">
            <span className="legend-swatch legend-lint" />
            Lint Alert
          </span>
        </div>
        {selectedSlot !== null && (
          <div className="arc-selected-readout mono-tiny" data-testid="arc-selected-readout">
            <span>
              #{String(selectedSlot.slot_index + 1)} {selectedSlot.artist} — {selectedSlot.title}
            </span>
            <span>·</span>
            <span>{selectedSlot.target_bpm.toFixed(1)} BPM</span>
            <span>·</span>
            <span style={{ color: getKeyAccentColor(selectedSlot.effective_camelot) }}>
              {selectedSlot.effective_camelot}
            </span>
            <span>·</span>
            <span>E{String(selectedSlot.energy_overall)}</span>
            {selectedSlot.pinned && <span className="arc-pin-tag">PINNED</span>}
          </div>
        )}
      </div>

      <div className="macro-arc-svg-wrap">
        <svg
          viewBox={`0 0 ${String(SVG_W)} ${String(SVG_H)}`}
          className="macro-arc-svg"
          role="img"
          aria-label="Macro energy and BPM arc chart across set slots"
          data-testid="macro-arc-svg"
        >
          <defs>
            <linearGradient id="opendj-arc-fill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.34" />
              <stop offset="100%" stopColor="#38bdf8" stopOpacity="0.02" />
            </linearGradient>
          </defs>

          {/* Act bands */}
          {actBands.map((band) => (
            <g
              key={`${band.act.name}-${String(band.idx)}`}
              data-testid={`arc-act-band-${String(band.idx)}`}
            >
              <rect
                x={band.x1}
                y={PAD_T}
                width={band.width}
                height={PLOT_H}
                fill={band.fill}
                stroke="rgba(54, 71, 100, 0.35)"
                strokeWidth={1}
              />
              <text
                x={band.x1 + 6}
                y={16}
                fill="#94a3b8"
                fontSize="10"
                fontWeight="700"
                className="arc-svg-label"
              >
                {band.act.name.slice(0, 26)} ({String(Math.round(band.act.target_bpm_min))}–
                {String(Math.round(band.act.target_bpm_max))})
              </text>
            </g>
          ))}

          {/* Energy Y-axis gridlines */}
          {[25, 50, 75, 100].map((tick) => {
            const y = energyToY(tick);
            return (
              <g key={tick}>
                <line
                  x1={PAD_L}
                  y1={y}
                  x2={PAD_L + PLOT_W}
                  y2={y}
                  stroke="rgba(148, 163, 184, 0.14)"
                  strokeDasharray="3 4"
                />
                <text
                  x={PAD_L - 8}
                  y={y + 3}
                  textAnchor="end"
                  fill="#64748b"
                  fontSize="9"
                  fontFamily="var(--font-mono)"
                >
                  {String(tick)}
                </text>
              </g>
            );
          })}

          {/* Target energy contour */}
          {targetEnergyPoints.length > 0 && (
            <polyline
              points={targetEnergyPoints}
              fill="none"
              stroke="rgba(148, 163, 184, 0.55)"
              strokeWidth={1.6}
              strokeDasharray="5 4"
              data-testid="arc-target-curve"
            />
          )}

          {/* Actual energy shaded area & polyline */}
          {areaPath.length > 0 && <path d={areaPath} fill="url(#opendj-arc-fill)" />}
          {energyPolyline.length > 0 && (
            <polyline
              points={energyPolyline}
              fill="none"
              stroke="#38bdf8"
              strokeWidth={2.2}
              strokeLinejoin="round"
              strokeLinecap="round"
              data-testid="arc-energy-polyline"
            />
          )}

          {/* Secondary BPM polyline */}
          {bpmPolyline.length > 0 && (
            <polyline
              points={bpmPolyline}
              fill="none"
              stroke="#fb923c"
              strokeWidth={1.4}
              strokeDasharray="3 3"
              strokeOpacity={0.85}
              data-testid="arc-bpm-polyline"
            />
          )}

          {/* Transition lint markers */}
          {transitions.map((tr) => {
            if (tr.lint_errors === 0 && tr.lint_warnings === 0) {
              return null;
            }
            const ptA = slotPoints[tr.from_slot];
            const ptB = slotPoints[tr.to_slot];
            if (ptA === undefined || ptB === undefined) {
              return null;
            }
            const mx = (ptA.x + ptB.x) * 0.5;
            const my = (ptA.yEnergy + ptB.yEnergy) * 0.5 - 12;
            const color = tr.lint_errors > 0 ? "#ef4444" : "#f59e0b";
            return (
              <g
                key={`lint-${String(tr.from_slot)}`}
                data-testid={`arc-lint-marker-${String(tr.from_slot)}`}
              >
                <polygon
                  points={`${mx.toFixed(1)},${(my - 6).toFixed(1)} ${(mx + 6).toFixed(1)},${my.toFixed(1)} ${mx.toFixed(1)},${(my + 6).toFixed(1)} ${(mx - 6).toFixed(1)},${my.toFixed(1)}`}
                  fill={color}
                  stroke="#080b10"
                  strokeWidth={1.2}
                />
              </g>
            );
          })}

          {/* Interactive slot nodes & pinned lock glyphs */}
          {slotPoints.map(({ slot, x, yEnergy }) => {
            const isSelected = selectedSlotIndex === slot.slot_index;
            const radius = isSelected ? 6.5 : slots.length > 48 ? 3.5 : 4.8;
            return (
              <a
                key={slot.slot_index}
                href={`#set-slot-${String(slot.slot_index + 1)}`}
                aria-label={`Select slot ${String(slot.slot_index + 1)} ${slot.title} by ${slot.artist}`}
                className="arc-slot-node"
                data-testid={`arc-slot-node-${String(slot.slot_index)}`}
                onClick={(e) => {
                  e.preventDefault();
                  onSelectSlot(slot.slot_index);
                }}
              >
                <title>
                  #{String(slot.slot_index + 1)} {slot.artist} — {slot.title} (
                  {slot.target_bpm.toFixed(1)} BPM · {slot.effective_camelot} · E
                  {String(slot.energy_overall)}
                  {slot.pinned ? " · PINNED" : ""})
                </title>
                {isSelected && (
                  <circle
                    cx={x}
                    cy={yEnergy}
                    r={radius + 4}
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth={1.6}
                    strokeOpacity={0.9}
                  />
                )}
                <circle
                  cx={x}
                  cy={yEnergy}
                  r={radius}
                  fill={slot.pinned ? "#f59e0b" : getKeyAccentColor(slot.effective_camelot)}
                  stroke={isSelected ? "#f8fafc" : "#080b10"}
                  strokeWidth={isSelected ? 1.8 : 1.2}
                />
                {slot.pinned && (
                  <g
                    transform={`translate(${(x - 4.5).toFixed(1)}, ${(yEnergy - 18).toFixed(1)})`}
                    data-testid={`arc-slot-pin-${String(slot.slot_index)}`}
                  >
                    <rect
                      x={0.5}
                      y={4}
                      width={8}
                      height={6}
                      rx={1.5}
                      fill="#f59e0b"
                      stroke="#080b10"
                      strokeWidth={0.8}
                    />
                    <path
                      d="M 2.3 4 V 2.3 A 2.2 2.2 0 0 1 6.7 2.3 V 4"
                      fill="none"
                      stroke="#fcd34d"
                      strokeWidth={1.3}
                    />
                  </g>
                )}
              </a>
            );
          })}

          {/* Slot index markers along bottom axis */}
          {slots.length > 0 &&
            [
              0,
              Math.floor((slots.length - 1) * 0.25),
              Math.floor((slots.length - 1) * 0.5),
              Math.floor((slots.length - 1) * 0.75),
              slots.length - 1,
            ]
              .filter((v, idx, arr) => arr.indexOf(v) === idx)
              .map((idx) => (
                <text
                  key={`x-${String(idx)}`}
                  x={slotToX(idx, slots.length)}
                  y={SVG_H - 7}
                  textAnchor="middle"
                  fill="#64748b"
                  fontSize="9"
                  fontFamily="var(--font-mono)"
                >
                  #{String(idx + 1)}
                </text>
              ))}

          {slots.length === 0 && (
            <text x={SVG_W / 2} y={SVG_H / 2} textAnchor="middle" fill="#64748b" fontSize="12">
              Click &ldquo;Solve Set Arc&rdquo; to generate an energy &amp; BPM trajectory
            </text>
          )}
        </svg>
      </div>
    </section>
  );
}
