import { Activity, Bot, Compass, History, Plus, Sparkles, Trash2, Wand2 } from "lucide-react";
import { useEffect, useState } from "react";
import type { SetLengthTargetDto, TrackDto } from "../bindings";
import type { SetIdeStateHandle } from "../state/useSetIdeState";
import { DURATION_PRESETS, formatLengthTarget, formatSetDurationSec } from "../utils/setIde";
import { AgentDiffDrawer } from "./AgentDiffDrawer";
import { MacroArcChart } from "./MacroArcChart";
import { SetSlotStrip } from "./SetSlotStrip";
import { TraceInspectorDrawer } from "./TraceInspectorDrawer";
import { VibePivotDrawer } from "./VibePivotDrawer";

interface SetIdeWorkspaceProps {
  readonly setIde: SetIdeStateHandle;
  readonly deckATrack: TrackDto | null;
  readonly onLoadDeckB: (trackId: number) => void;
  readonly onStageDirectAudition: (trackAId: number, trackBId: number) => void;
}

export function SetIdeWorkspace({
  setIde,
  deckATrack,
  onLoadDeckB,
  onStageDirectAudition,
}: SetIdeWorkspaceProps) {
  const { activePlan } = setIde;

  const [showNewPlanBar, setShowNewPlanBar] = useState<boolean>(false);
  const [newPlanTitle, setNewPlanTitle] = useState<string>("");
  const [newPlanPrompt, setNewPlanPrompt] = useState<string>("");

  const [styleProfileId, setStyleProfileId] = useState<string>(
    activePlan?.style_profile_id ?? "house_marathon",
  );
  const [lengthMode, setLengthMode] = useState<"duration_minutes" | "track_count">(
    activePlan?.length_target.kind ?? "duration_minutes",
  );
  const [durationMinutes, setDurationMinutes] = useState<number>(
    activePlan?.length_target.kind === "duration_minutes" ? activePlan.length_target.minutes : 120,
  );
  const [trackCount, setTrackCount] = useState<number>(
    activePlan?.length_target.kind === "track_count" ? activePlan.length_target.tracks : 24,
  );
  const [selectedRevisionNum, setSelectedRevisionNum] = useState<number>(
    activePlan?.active_revision ?? 1,
  );

  // Sync solver controls whenever the active plan or active revision changes
  useEffect(() => {
    if (activePlan === null) return;
    setStyleProfileId(activePlan.style_profile_id);
    setLengthMode(activePlan.length_target.kind);
    if (activePlan.length_target.kind === "duration_minutes") {
      setDurationMinutes(activePlan.length_target.minutes);
    } else {
      setTrackCount(activePlan.length_target.tracks);
    }
    setSelectedRevisionNum(activePlan.active_revision);
  }, [activePlan]);

  const currentLengthTarget: SetLengthTargetDto =
    lengthMode === "duration_minutes"
      ? { kind: "duration_minutes", minutes: Math.max(15, Math.min(720, durationMinutes || 60)) }
      : { kind: "track_count", tracks: Math.max(2, Math.min(240, trackCount || 16)) };

  const handleCreatePlanSubmit = async (): Promise<void> => {
    const title = newPlanTitle.trim() || `Set Plan (${formatLengthTarget(currentLengthTarget)})`;
    const prompt = newPlanPrompt.trim() || `Dynamic ${formatLengthTarget(currentLengthTarget)} set`;
    const created = await setIde.createPlan({
      title,
      prompt,
      style_profile_id: styleProfileId,
      length_target: currentLengthTarget,
      acts: null,
    });
    if (created !== null) {
      setNewPlanTitle("");
      setNewPlanPrompt("");
      setShowNewPlanBar(false);
    }
  };

  const selectedSlot =
    activePlan !== null && setIde.selectedSlotIndex !== null
      ? (activePlan.slots[setIde.selectedSlotIndex] ?? null)
      : (activePlan?.slots[0] ?? null);

  const pinnedCount = activePlan?.slots.filter((s) => s.pinned).length ?? 0;

  return (
    <div className="set-ide-workspace" data-testid="set-ide-workspace">
      {/* Top Plan & Dynamic Length Control Strip */}
      <div className="set-ide-toolbar">
        <div className="set-ide-toolbar-group">
          <select
            className="studio-select plan-select"
            aria-label="Select Set Plan"
            value={activePlan?.id ?? ""}
            disabled={setIde.loadingPlan}
            data-testid="set-plan-select"
            onChange={(e) => {
              if (e.target.value.length > 0) {
                void setIde.selectPlan(e.target.value);
              }
            }}
          >
            {setIde.plans.map((p) => (
              <option key={p.id} value={p.id}>
                {p.title} ({String(p.slot_count)} slots · Rev #{String(p.active_revision)})
              </option>
            ))}
          </select>

          <button
            type="button"
            className={`btn-ghost btn-xs ${showNewPlanBar ? "btn-active-cyan" : ""}`}
            data-testid="new-set-plan-btn"
            onClick={() => {
              setShowNewPlanBar((prev) => !prev);
            }}
          >
            <Plus size={12} />
            <span>New Plan</span>
          </button>

          {activePlan !== null && setIde.plans.length > 1 && (
            <button
              type="button"
              className="icon-btn danger"
              aria-label="Delete active set plan"
              disabled={setIde.busyPlanOp}
              onClick={() => {
                void setIde.deletePlan(activePlan.id);
              }}
            >
              <Trash2 size={13} />
            </button>
          )}
        </div>

        {/* Dynamic Length Target (Duration 30m..8h OR Exact Track Count) */}
        <div className="set-ide-toolbar-group">
          <fieldset className="segmented-group fieldset-reset" aria-label="Set Length Target Mode">
            <button
              type="button"
              className={`seg-btn ${lengthMode === "duration_minutes" ? "active" : ""}`}
              data-testid="length-mode-duration"
              onClick={() => {
                setLengthMode("duration_minutes");
              }}
            >
              Duration
            </button>
            <button
              type="button"
              className={`seg-btn ${lengthMode === "track_count" ? "active" : ""}`}
              data-testid="length-mode-tracks"
              onClick={() => {
                setLengthMode("track_count");
              }}
            >
              Tracks
            </button>
          </fieldset>

          {lengthMode === "duration_minutes" ? (
            <div className="duration-preset-strip">
              {DURATION_PRESETS.map((preset) => (
                <button
                  key={preset.minutes}
                  type="button"
                  className={`micro-btn ${durationMinutes === preset.minutes ? "active-cyan" : ""}`}
                  data-testid={`duration-preset-${String(preset.minutes)}`}
                  onClick={() => {
                    setDurationMinutes(preset.minutes);
                  }}
                >
                  {preset.label}
                </button>
              ))}
              <input
                type="number"
                min={15}
                max={720}
                step={15}
                className="studio-input compact-num-input mono"
                aria-label="Custom duration in minutes"
                value={durationMinutes}
                data-testid="custom-duration-input"
                onChange={(e) => {
                  const val = Number.parseInt(e.target.value, 10);
                  if (!Number.isNaN(val)) {
                    setDurationMinutes(val);
                  }
                }}
              />
              <span className="mono-tiny">min</span>
            </div>
          ) : (
            <div className="duration-preset-strip">
              <input
                type="number"
                min={2}
                max={240}
                step={1}
                className="studio-input compact-num-input mono"
                aria-label="Exact target track count"
                value={trackCount}
                data-testid="custom-track-count-input"
                onChange={(e) => {
                  const val = Number.parseInt(e.target.value, 10);
                  if (!Number.isNaN(val)) {
                    setTrackCount(val);
                  }
                }}
              />
              <span className="mono-tiny">tracks</span>
            </div>
          )}
        </div>

        {/* StyleProfile Selector + Solve Arc + Revisions */}
        <div className="set-ide-toolbar-group">
          <select
            className="studio-select style-select"
            aria-label="Style Profile"
            value={styleProfileId}
            data-testid="style-profile-select"
            onChange={(e) => {
              setStyleProfileId(e.target.value);
            }}
          >
            {setIde.styleProfiles.map((sp) => (
              <option key={sp.id} value={sp.id}>
                {sp.display_name} ({String(sp.bpm_min)}–{String(sp.bpm_max)} BPM)
              </option>
            ))}
          </select>

          <button
            type="button"
            className="btn-primary btn-xs"
            disabled={activePlan === null || setIde.solving}
            data-testid="solve-set-arc-btn"
            onClick={() => {
              void setIde.solveArc(styleProfileId, currentLengthTarget);
            }}
          >
            <Wand2 size={12} />
            <span>{setIde.solving ? "Solving…" : "Solve Set Arc"}</span>
          </button>

          {activePlan !== null && activePlan.revisions.length > 0 && (
            <div className="revision-controls">
              <select
                className="studio-select revision-select mono"
                aria-label="Plan Revision History"
                value={selectedRevisionNum}
                data-testid="revision-select"
                onChange={(e) => {
                  const rev = Number.parseInt(e.target.value, 10);
                  if (!Number.isNaN(rev)) {
                    setSelectedRevisionNum(rev);
                  }
                }}
              >
                {activePlan.revisions.map((rev) => (
                  <option key={rev.revision_num} value={rev.revision_num}>
                    Rev #{String(rev.revision_num)} · {rev.author} · {rev.summary.slice(0, 28)}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="btn-ghost btn-xs"
                disabled={setIde.busyPlanOp || selectedRevisionNum === activePlan.active_revision}
                data-testid="revert-revision-btn"
                onClick={() => {
                  void setIde.revertRevision(selectedRevisionNum);
                }}
              >
                <History size={12} />
                <span>Revert</span>
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Inline New Set Plan Creation Bar */}
      {showNewPlanBar && (
        <div className="new-plan-inline-bar" data-testid="new-plan-form">
          <input
            type="text"
            className="studio-input"
            placeholder="Plan title (e.g. Club Space 4h Sunrise)"
            aria-label="New set plan title"
            value={newPlanTitle}
            data-testid="new-plan-title-input"
            onChange={(e) => {
              setNewPlanTitle(e.target.value);
            }}
          />
          <input
            type="text"
            className="studio-input new-plan-prompt-input"
            placeholder="Creative prompt (optional)…"
            aria-label="New set plan prompt"
            value={newPlanPrompt}
            data-testid="new-plan-prompt-input"
            onChange={(e) => {
              setNewPlanPrompt(e.target.value);
            }}
          />
          <button
            type="button"
            className="btn-primary btn-xs"
            disabled={setIde.busyPlanOp}
            data-testid="create-plan-submit-btn"
            onClick={() => {
              void handleCreatePlanSubmit();
            }}
          >
            Create Plan
          </button>
          <button
            type="button"
            className="btn-ghost btn-xs"
            onClick={() => {
              setShowNewPlanBar(false);
            }}
          >
            Cancel
          </button>
        </div>
      )}

      {/* Main Split: Left Arc + Horizontal Strip | Right Tabbed Drawer */}
      <div className="set-ide-main-grid">
        <div className="set-ide-canvas-col">
          {/* Plan Summary KPI Strip */}
          {activePlan !== null && (
            <div className="plan-kpi-strip" data-testid="plan-kpi-strip">
              <span className="kpi-pill">
                <strong>{activePlan.title}</strong>
              </span>
              <span className="mono-chip" data-testid="plan-active-rev">
                Rev #{String(activePlan.active_revision)}
              </span>
              <span className="mono-chip" data-testid="plan-slot-count">
                {String(activePlan.slots.length)} slots
              </span>
              <span className="mono-chip" data-testid="plan-duration">
                {formatSetDurationSec(activePlan.total_duration_sec)}
              </span>
              <span className="mono-chip">
                Target: {formatLengthTarget(activePlan.length_target)}
              </span>
              <span className="mono-chip" data-testid="plan-pinned-count">
                Pinned: {String(pinnedCount)}
              </span>
              <span
                className={`badge ${activePlan.lint_errors === 0 ? "badge-green" : "badge-amber"}`}
                data-testid="plan-lint-badge"
              >
                {activePlan.lint_errors === 0
                  ? `0 Errors · ${String(activePlan.lint_warnings)} Warn`
                  : `${String(activePlan.lint_errors)} Err · ${String(activePlan.lint_warnings)} Warn`}
              </span>
            </div>
          )}

          {/* Pure-SVG Interactive Macro Arc Chart */}
          <MacroArcChart
            acts={activePlan?.acts ?? []}
            slots={activePlan?.slots ?? []}
            transitions={activePlan?.transitions ?? []}
            selectedSlotIndex={setIde.selectedSlotIndex}
            onSelectSlot={setIde.setSelectedSlotIndex}
          />

          {/* Horizontally Virtualized Slot Strip & Transition Node Pills */}
          <SetSlotStrip
            slots={activePlan?.slots ?? []}
            transitions={activePlan?.transitions ?? []}
            acts={activePlan?.acts ?? []}
            selectedSlotIndex={setIde.selectedSlotIndex}
            selectedTransitionIndex={setIde.selectedTransitionIndex}
            busy={setIde.busyPlanOp || setIde.solving}
            onSelectSlot={setIde.setSelectedSlotIndex}
            onSelectTransition={setIde.setSelectedTransitionIndex}
            onTogglePin={(slotIdx, pinned) => {
              void setIde.toggleSlotPin(slotIdx, pinned);
            }}
            onAuditionTransition={(fromSlot) => {
              void setIde.stageTransitionAudition(fromSlot);
            }}
            onFindBridge={(fromSlot) => {
              if (activePlan === null) return;
              const slotA = activePlan.slots[fromSlot];
              const slotB = activePlan.slots[fromSlot + 1];
              if (slotA !== undefined && slotB !== undefined) {
                void setIde.findBridges(
                  slotA.track_id,
                  slotA.track_uuid,
                  slotB.track_id,
                  slotB.track_uuid,
                  2,
                );
              }
            }}
            onExplorePivotForSlot={(slot) => {
              void setIde.exploreVibePivot(slot.track_id, slot.track_uuid, slot.target_bpm);
            }}
          />
        </div>

        {/* Right Tabbed Drawer: Agent Diff | Trace Inspector | Vibe-Pivot */}
        <aside className="set-ide-right-drawer" data-testid="set-ide-right-drawer">
          <div className="drawer-tabs" role="tablist" aria-label="Set IDE Inspector Tabs">
            <button
              type="button"
              role="tab"
              aria-selected={setIde.drawerTab === "agent"}
              className={`drawer-tab-btn ${setIde.drawerTab === "agent" ? "active" : ""}`}
              data-testid="drawer-tab-agent"
              onClick={() => {
                setIde.setDrawerTab("agent");
              }}
            >
              <Bot size={13} />
              <span>Agent Diff</span>
              {setIde.pendingProposal !== null && <span className="tab-dot" />}
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={setIde.drawerTab === "traces"}
              className={`drawer-tab-btn ${setIde.drawerTab === "traces" ? "active" : ""}`}
              data-testid="drawer-tab-traces"
              onClick={() => {
                setIde.setDrawerTab("traces");
                void setIde.refreshTraces();
              }}
            >
              <Activity size={13} />
              <span>Trace Inspector</span>
              <span className="mono-tiny">({String(setIde.traces.length)})</span>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={setIde.drawerTab === "pivot"}
              className={`drawer-tab-btn ${setIde.drawerTab === "pivot" ? "active" : ""}`}
              data-testid="drawer-tab-pivot"
              onClick={() => {
                setIde.setDrawerTab("pivot");
                if (setIde.pivotData === null) {
                  const anchorId = selectedSlot?.track_id ?? deckATrack?.id ?? null;
                  const anchorUuid = selectedSlot?.track_uuid ?? deckATrack?.uuid ?? null;
                  if (anchorId !== null || anchorUuid !== null) {
                    void setIde.exploreVibePivot(
                      anchorId,
                      anchorUuid,
                      selectedSlot?.target_bpm ?? deckATrack?.bpm ?? null,
                    );
                  }
                }
              }}
            >
              <Compass size={13} />
              <span>Vibe-Pivot</span>
              {setIde.bridgeData !== null && <Sparkles size={10} className="brand-icon" />}
            </button>
          </div>

          {setIde.drawerTab === "agent" && (
            <AgentDiffDrawer
              activePlan={activePlan}
              agentRunning={setIde.agentRunning}
              agentEvents={setIde.agentEvents}
              clarifyingBatch={setIde.clarifyingBatch}
              pendingProposal={setIde.pendingProposal}
              lastAssistantText={setIde.lastAssistantText}
              applyingProposal={setIde.applyingProposal}
              busyPlanOp={setIde.busyPlanOp}
              onRunTurn={(p) => {
                void setIde.runAgentTurn(p);
              }}
              onCancelTurn={() => {
                void setIde.cancelAgentTurn();
              }}
              onSubmitClarifying={(answers) => {
                void setIde.submitClarifyingAnswers(answers);
              }}
              onApplyProposal={(indices) => {
                void setIde.applyProposal(indices);
              }}
              onDiscardProposal={setIde.discardProposal}
              onRevertRevision={(rev) => {
                void setIde.revertRevision(rev);
              }}
            />
          )}

          {setIde.drawerTab === "traces" && (
            <TraceInspectorDrawer
              traces={setIde.traces}
              sourceFilter={setIde.traceSourceFilter}
              selectedTraceId={setIde.selectedTraceId}
              selectedDetail={setIde.selectedTraceDetail}
              tracesLoading={setIde.tracesLoading}
              detailLoading={setIde.traceDetailLoading}
              submittingFeedback={setIde.submittingFeedback}
              exportedEval={setIde.exportedEval}
              onChangeSourceFilter={setIde.setTraceSourceFilter}
              onRefresh={() => {
                void setIde.refreshTraces();
              }}
              onSelectTrace={(tid) => {
                void setIde.selectTrace(tid);
              }}
              onSubmitFeedback={(tid, rating, tags, note) => {
                void setIde.submitFeedback(tid, rating, tags, note);
              }}
              onExportEvalCase={(tid) => {
                void setIde.exportEvalCase(tid);
              }}
              onClearExportedEval={setIde.clearExportedEval}
            />
          )}

          {setIde.drawerTab === "pivot" && (
            <VibePivotDrawer
              anchorSlot={selectedSlot}
              deckATrack={deckATrack}
              pivotData={setIde.pivotData}
              pivotLoading={setIde.pivotLoading}
              bridgeData={setIde.bridgeData}
              bridgeLoading={setIde.bridgeLoading}
              onExploreFromAnchor={(tid, tuuid, bpm) => {
                void setIde.exploreVibePivot(tid, tuuid, bpm);
              }}
              onLoadDeckB={onLoadDeckB}
              onStageCandidateAudition={onStageDirectAudition}
              onRerunBridgeWithHops={(hops) => {
                if (setIde.bridgeData !== null) {
                  void setIde.findBridges(
                    setIde.bridgeData.from_track_id,
                    setIde.bridgeData.from_track_uuid,
                    setIde.bridgeData.to_track_id,
                    setIde.bridgeData.to_track_uuid,
                    hops,
                  );
                }
              }}
            />
          )}
        </aside>
      </div>
    </div>
  );
}
