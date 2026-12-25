import { AlertTriangle, CheckCircle2, Disc3, ShieldAlert, X } from "lucide-react";
import { useEffect, useState } from "react";
import type {
  BakeCuesPreviewDto,
  BakeCuesResultDto,
  BakeResolutionDto,
  ConfirmBakeCuesRequestDto,
  HardwareTargetProfileDto,
  ProposedCueBakeItemDto,
} from "../bindings";
import { formatTimecodeMs, hotCueLetter } from "../utils/music";

interface BakeCuesModalProps {
  readonly profile: HardwareTargetProfileDto;
  readonly preview: BakeCuesPreviewDto | null;
  readonly result: BakeCuesResultDto | null;
  readonly loading: boolean;
  readonly error: string | null;
  readonly onChangeProfile: (profile: HardwareTargetProfileDto) => void;
  readonly onConfirm: (req: ConfirmBakeCuesRequestDto) => void;
  readonly onClose: () => void;
}

const PROFILE_OPTIONS: readonly {
  readonly value: HardwareTargetProfileDto;
  readonly label: string;
  readonly caps: string;
}[] = [
  { value: "cdj3000", label: "CDJ-3000", caps: "1 Active Loop · 10 Memory · 8 Hot A–H" },
  { value: "cdj2000_nxs2", label: "CDJ-2000NXS2", caps: "1 Active Loop · 10 Memory · 8 Hot A–H" },
  {
    value: "rekordbox_desktop",
    label: "Rekordbox Desktop",
    caps: "1 Active Loop · 10 Memory · 16 Hot A–P",
  },
];

function resolutionLabel(res: BakeResolutionDto, suggestedSlot: number | null): string {
  switch (res) {
    case "apply":
      return "Apply";
    case "replace_existing":
      return "Replace Existing";
    case "relocate_to_next_free_slot":
      return suggestedSlot !== null ? `Relocate → Pad ${hotCueLetter(suggestedSlot)}` : "Relocate";
    case "downgrade_to_memory_loop":
      return "Downgrade to Memory Loop";
    case "skip":
      return "Skip";
  }
}

function describeStatus(item: ProposedCueBakeItemDto): string {
  switch (item.status.kind) {
    case "ready":
      return "Ready to write cleanly";
    case "active_loop_collision":
      return `Active Loop conflict (cap 1/1): existing "${item.status.existing_comment}" at ${formatTimecodeMs(item.status.existing_in_time_ms)}`;
    case "hot_cue_slot_overwrite":
      return `Hot Cue Pad ${hotCueLetter(item.status.slot_index)} already occupied by "${item.status.existing_comment}" at ${formatTimecodeMs(item.status.existing_in_time_ms)}`;
    case "memory_cue_time_collision":
      return `Memory Cue collision at ${formatTimecodeMs(item.status.existing_in_time_ms)} ("${item.status.existing_comment}")`;
    case "slot_cap_exceeded":
      return `${item.status.category.replace("_", " ").toUpperCase()} cap exceeded (${String(item.status.existing_count)}/${String(item.status.cap)})`;
    case "cdj_pad_out_of_range":
      return `Hot Cue Pad ${hotCueLetter(item.status.slot_index)} exceeds CDJ pad range (max ${String(item.status.max_hot_cues)})`;
  }
}

export function BakeCuesModal({
  profile,
  preview,
  result,
  loading,
  error,
  onChangeProfile,
  onConfirm,
  onClose,
}: BakeCuesModalProps) {
  const [decisions, setDecisions] = useState<Record<string, BakeResolutionDto>>({});

  useEffect(() => {
    if (preview === null) {
      return;
    }
    const defaults: Record<string, BakeResolutionDto> = {};
    for (const track of preview.tracks) {
      for (const item of track.items) {
        defaults[item.item_id] = item.default_resolution;
      }
    }
    setDecisions(defaults);
  }, [preview]);

  const handleConfirmClick = (): void => {
    if (preview === null) {
      return;
    }
    onConfirm({
      preview_id: preview.preview_id,
      resolutions: preview.tracks.map((track) => ({
        track_id: track.track_id,
        item_decisions: track.items.map((item) => ({
          item_id: item.item_id,
          resolution: decisions[item.item_id] ?? item.default_resolution,
        })),
      })),
    });
  };

  const activeProfileMeta = PROFILE_OPTIONS.find((p) => p.value === profile);

  return (
    <dialog
      open
      className="modal-backdrop"
      aria-modal="true"
      aria-label="Bake Cues for CDJ"
      data-testid="bake-cues-modal"
    >
      <div className="modal-card modal-lg">
        <div className="modal-header">
          <div className="modal-title-group">
            <Disc3 size={16} className="brand-icon" />
            <h2>Bake Transition Cues for CDJ Hardware</h2>
            {activeProfileMeta !== undefined && (
              <span className="mono-chip">{activeProfileMeta.caps}</span>
            )}
          </div>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close Bake Cues Modal"
            onClick={onClose}
          >
            <X size={15} />
          </button>
        </div>

        <div className="modal-body">
          {/* Hardware Target Selector */}
          <div className="bake-profile-row">
            <span className="field-label">Target Hardware Caps</span>
            <fieldset
              className="segmented-group fieldset-reset"
              aria-label="CDJ Hardware Target Profile"
            >
              {PROFILE_OPTIONS.map((opt) => (
                <button
                  key={opt.value}
                  type="button"
                  className={`seg-btn ${profile === opt.value ? "active" : ""}`}
                  disabled={loading}
                  onClick={() => {
                    onChangeProfile(opt.value);
                  }}
                >
                  {opt.label}
                </button>
              ))}
            </fieldset>
          </div>

          {error !== null && (
            <div className="banner banner-error" role="alert">
              <AlertTriangle size={14} />
              <span>{error}</span>
            </div>
          )}

          {result !== null && (
            <div className="banner banner-success" data-testid="bake-complete-banner">
              <CheckCircle2 size={15} />
              <div>
                <strong>
                  Baked {String(result.cues_written)} cue(s) across{" "}
                  {String(result.updated_track_ids.length)} track(s).
                </strong>
                <div className="banner-sub">
                  Replaced: {String(result.cues_replaced)} · Relocated:{" "}
                  {String(result.cues_relocated)} · Downgraded: {String(result.cues_downgraded)} ·
                  Skipped: {String(result.cues_skipped)}
                </div>
              </div>
            </div>
          )}

          {loading && preview === null && (
            <div className="inspector-empty">Evaluating CDJ cue slot budgets…</div>
          )}

          {preview !== null && (
            <>
              <div className="metric-grid">
                <div className="metric-card">
                  <span className="metric-label">Clean Additions</span>
                  <span className="metric-val val-green">{String(preview.total_adding)}</span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Slot / Active Loop Conflicts</span>
                  <span
                    className={`metric-val ${preview.total_conflicts > 0 ? "val-amber" : ""}`}
                    data-testid="bake-conflict-count"
                  >
                    {String(preview.total_conflicts)}
                  </span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Over Hardware Cap</span>
                  <span className={`metric-val ${preview.total_over_cap > 0 ? "val-amber" : ""}`}>
                    {String(preview.total_over_cap)}
                  </span>
                </div>
              </div>

              <div className="bake-track-list">
                {preview.tracks.map((track) => (
                  <div key={track.track_id} className="bake-track-card">
                    <div className="bake-track-head">
                      <div>
                        <div className="bake-track-title">
                          {track.artist} — {track.title}
                        </div>
                        {track.existing_active_loop !== null && (
                          <div className="bake-existing-loop mono-tiny">
                            Existing Active Loop: &ldquo;{track.existing_active_loop.comment}&rdquo;
                            at {formatTimecodeMs(track.existing_active_loop.in_time_ms)}
                          </div>
                        )}
                      </div>
                      <div className="cdj-slot-budget mono">
                        <span>
                          HOT {String(track.hot_used)}/{String(track.hot_cap)}
                        </span>
                        <span>·</span>
                        <span>
                          MEM {String(track.memory_used)}/{String(track.memory_cap)}
                        </span>
                        <span>·</span>
                        <span className={track.active_loop_used >= 1 ? "budget-red" : ""}>
                          ACT {String(track.active_loop_used)}/{String(track.active_loop_cap)}
                        </span>
                      </div>
                    </div>

                    <div className="bake-items-list">
                      {track.items.map((item) => {
                        const isConflict = item.status.kind !== "ready";
                        const selectedRes = decisions[item.item_id] ?? item.default_resolution;
                        const slotBadge =
                          item.cue.slot.kind === "hot"
                            ? `HOT ${hotCueLetter(item.cue.slot.index)}`
                            : item.cue.is_active_loop
                              ? "ACT LOOP"
                              : "MEM";

                        return (
                          <div
                            key={item.item_id}
                            className={`bake-item-card ${isConflict ? "bake-item-conflict" : "bake-item-ready"}`}
                            data-testid={isConflict ? "bake-conflict-card" : "bake-ready-card"}
                          >
                            <div className="bake-item-top">
                              <div className="bake-item-meta">
                                <span
                                  className={`bake-slot-chip ${
                                    item.cue.is_active_loop ? "chip-pioneer-red" : ""
                                  }`}
                                >
                                  {slotBadge}
                                </span>
                                <strong className="bake-item-comment">{item.cue.comment}</strong>
                                <span className="mono-tiny">
                                  {formatTimecodeMs(item.cue.in_time_ms)}
                                  {item.cue.out_time_ms !== null
                                    ? ` → ${formatTimecodeMs(item.cue.out_time_ms)}`
                                    : ""}
                                </span>
                              </div>
                              <span className="bake-status-line">
                                {isConflict ? (
                                  <ShieldAlert size={12} className="icon-red" />
                                ) : (
                                  <CheckCircle2 size={12} className="icon-green" />
                                )}
                                <span>{describeStatus(item)}</span>
                              </span>
                            </div>

                            <fieldset
                              className="bake-resolution-row fieldset-reset"
                              aria-label={`Resolution for ${item.cue.comment}`}
                            >
                              {item.allowed_resolutions.map((res) => (
                                <button
                                  key={res}
                                  type="button"
                                  aria-pressed={selectedRes === res}
                                  disabled={loading || result !== null}
                                  className={`micro-btn ${selectedRes === res ? "active-cyan" : ""}`}
                                  data-testid={`bake-res-${item.kind}-${res}`}
                                  onClick={() => {
                                    setDecisions((prev) => ({
                                      ...prev,
                                      [item.item_id]: res,
                                    }));
                                  }}
                                >
                                  {resolutionLabel(res, item.suggested_free_hot_slot)}
                                </button>
                              ))}
                            </fieldset>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}

          <div className="modal-footer-inline">
            <button type="button" className="btn-ghost" onClick={onClose}>
              {result !== null ? "Done" : "Cancel"}
            </button>
            {result === null && (
              <button
                type="button"
                className="btn-primary"
                disabled={loading || preview === null}
                data-testid="confirm-bake-btn"
                onClick={handleConfirmClick}
              >
                <Disc3 size={14} />
                <span>{loading ? "Baking…" : "Confirm Bake"}</span>
              </button>
            )}
          </div>
        </div>
      </div>
    </dialog>
  );
}
