import {
  Bot,
  Check,
  CheckCheck,
  Cpu,
  History,
  Send,
  ShieldCheck,
  Square,
  Wrench,
  X,
} from "lucide-react";
import { useEffect, useState } from "react";
import type {
  ClarifyingQuestionBatchDto,
  PendingSetProposalDto,
  SetIdeAgentEventDto,
  SetPlanDetailDto,
} from "../bindings";
import { ClarifyingInterviewCard } from "./ClarifyingInterviewCard";

interface AgentDiffDrawerProps {
  readonly activePlan: SetPlanDetailDto | null;
  readonly agentRunning: boolean;
  readonly agentEvents: readonly SetIdeAgentEventDto[];
  readonly clarifyingBatch: ClarifyingQuestionBatchDto | null;
  readonly pendingProposal: PendingSetProposalDto | null;
  readonly lastAssistantText: string | null;
  readonly applyingProposal: boolean;
  readonly busyPlanOp: boolean;
  readonly onRunTurn: (prompt: string) => void;
  readonly onCancelTurn: () => void;
  readonly onSubmitClarifying: (answers: string) => void;
  readonly onApplyProposal: (selectedOpIndices: number[] | null) => void;
  readonly onDiscardProposal: () => void;
  readonly onRevertRevision: (targetRevision: number) => void;
}

interface LiveChip {
  readonly id: string;
  readonly kind: "tool" | "subagent" | "info";
  readonly label: string;
  readonly detail: string;
  readonly status: "running" | "ok" | "error";
}

function summarizeLiveChips(events: readonly SetIdeAgentEventDto[]): LiveChip[] {
  const map = new Map<string, LiveChip>();
  for (const ev of events) {
    switch (ev.kind) {
      case "tool_call_started":
        map.set(ev.span_id, {
          id: ev.span_id,
          kind: "tool",
          label: ev.tool_name,
          detail: ev.args_summary,
          status: "running",
        });
        break;
      case "tool_call_finished":
        map.set(ev.span_id, {
          id: ev.span_id,
          kind: "tool",
          label: ev.tool_name,
          detail: `${String(ev.latency_ms)} ms · ${ev.output_preview}`,
          status: ev.ok ? "ok" : "error",
        });
        break;
      case "subagent_started":
        map.set(ev.span_id, {
          id: ev.span_id,
          kind: "subagent",
          label: ev.name,
          detail: ev.model,
          status: "running",
        });
        break;
      case "subagent_finished":
        map.set(ev.span_id, {
          id: ev.span_id,
          kind: "subagent",
          label: ev.name,
          detail: `${String(ev.latency_ms)} ms · ${ev.status}`,
          status: ev.status === "ok" ? "ok" : "error",
        });
        break;
      default:
        break;
    }
  }
  return Array.from(map.values());
}

export function AgentDiffDrawer({
  activePlan,
  agentRunning,
  agentEvents,
  clarifyingBatch,
  pendingProposal,
  lastAssistantText,
  applyingProposal,
  busyPlanOp,
  onRunTurn,
  onCancelTurn,
  onSubmitClarifying,
  onApplyProposal,
  onDiscardProposal,
  onRevertRevision,
}: AgentDiffDrawerProps) {
  const [prompt, setPrompt] = useState<string>("");
  const [selectedOps, setSelectedOps] = useState<Record<number, boolean>>({});
  const [showRawPatch, setShowRawPatch] = useState<boolean>(false);

  useEffect(() => {
    if (pendingProposal === null) {
      setSelectedOps({});
      return;
    }
    const next: Record<number, boolean> = {};
    for (let i = 0; i < pendingProposal.patch_ops_json.length; i += 1) {
      next[i] = true;
    }
    setSelectedOps(next);
  }, [pendingProposal]);

  const liveChips = summarizeLiveChips(agentEvents);

  const selectedIndices =
    pendingProposal !== null
      ? pendingProposal.patch_ops_json
          .map((_, idx) => idx)
          .filter((idx) => selectedOps[idx] === true)
      : [];

  const previousRevision =
    activePlan !== null
      ? (activePlan.revisions.find((r) => r.revision_num < activePlan.active_revision) ?? null)
      : null;

  const handleSend = (): void => {
    const trimmed = prompt.trim();
    if (trimmed.length === 0 || agentRunning) {
      return;
    }
    onRunTurn(trimmed);
    setPrompt("");
  };

  return (
    <div className="drawer-body" data-testid="agent-diff-drawer">
      {/* Prompt Composer */}
      <div className="agent-composer">
        <label htmlFor="set-ide-agent-prompt" className="field-label">
          Set IDE Coding Agent (Pin-Guarded RFC 6902 Diffs)
        </label>
        <textarea
          id="set-ide-agent-prompt"
          className="agent-textarea"
          rows={3}
          placeholder='Ask e.g. "Build a set" (Rung-0 interview) or "Swap in deeper Act 2 rollers and repair vocal clashes"'
          value={prompt}
          disabled={agentRunning}
          data-testid="agent-prompt-input"
          onChange={(e) => {
            setPrompt(e.target.value);
          }}
          onKeyDown={(e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
              e.preventDefault();
              handleSend();
            }
          }}
        />
        <div className="agent-quick-prompts">
          <button
            type="button"
            className="micro-btn"
            disabled={agentRunning}
            data-testid="quick-prompt-vague"
            onClick={() => {
              onRunTurn("build a set");
            }}
          >
            &ldquo;build a set&rdquo; (Clarify)
          </button>
          <button
            type="button"
            className="micro-btn"
            disabled={agentRunning}
            data-testid="quick-prompt-concrete"
            onClick={() => {
              onRunTurn(
                "Swap in deeper Act 2 peak rollers respecting pinned slots and repair any vocal clashes",
              );
            }}
          >
            Swap Act 2 &amp; Repair Vocals
          </button>
        </div>
        <div className="agent-composer-actions">
          {agentRunning ? (
            <button
              type="button"
              className="btn-danger btn-xs"
              data-testid="agent-cancel-btn"
              onClick={onCancelTurn}
            >
              <Square size={11} />
              <span>Stop / Cancel</span>
            </button>
          ) : (
            <button
              type="button"
              className="btn-primary btn-xs"
              disabled={prompt.trim().length === 0}
              data-testid="agent-send-btn"
              onClick={handleSend}
            >
              <Send size={12} />
              <span>Run Agent Turn</span>
            </button>
          )}
          {previousRevision !== null && (
            <button
              type="button"
              className="btn-ghost btn-xs"
              disabled={busyPlanOp || agentRunning}
              data-testid="drawer-revert-btn"
              title={`Revert to Rev #${String(previousRevision.revision_num)} (${previousRevision.summary})`}
              onClick={() => {
                onRevertRevision(previousRevision.revision_num);
              }}
            >
              <History size={12} />
              <span>Revert → Rev #{String(previousRevision.revision_num)}</span>
            </button>
          )}
        </div>
      </div>

      {/* Live Streaming Tool Calls & Parallel Fan-Out Subagent Chips */}
      {(agentRunning || liveChips.length > 0) && (
        <div className="agent-stream-box" data-testid="agent-event-stream">
          <div className="agent-stream-head">
            <span className="section-tag">
              {agentRunning ? "LIVE STREAMING EXECUTION…" : "LAST TURN EXECUTION"}
            </span>
            <span className="mono-tiny">{String(liveChips.length)} step(s)</span>
          </div>
          <div className="live-chip-list">
            {liveChips.map((chip) => (
              <div
                key={chip.id}
                className={`live-exec-chip chip-kind-${chip.kind} chip-status-${chip.status}`}
                data-testid={`agent-chip-${chip.label.replace(/[^a-zA-Z0-9_-]/g, "_")}`}
              >
                {chip.kind === "subagent" ? <Cpu size={11} /> : <Wrench size={11} />}
                <span className="live-chip-name mono">{chip.label}</span>
                <span className="live-chip-detail">{chip.detail}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Rung-0 Clarifying Interview Card */}
      {clarifyingBatch !== null && (
        <ClarifyingInterviewCard
          batch={clarifyingBatch}
          disabled={agentRunning}
          onSubmitAnswers={onSubmitClarifying}
        />
      )}

      {/* RFC 6902 Pending Set Proposal Diff Viewer with Per-Op Cherry-Pick */}
      {pendingProposal !== null && (
        <div className="proposal-card" data-testid="pending-proposal-card">
          <div className="proposal-head">
            <div className="proposal-title-row">
              <ShieldCheck size={14} className="icon-green" />
              <strong>Pending RFC 6902 Proposal</strong>
              <span className="mono-chip">{String(pendingProposal.patch_ops_json.length)} ops</span>
            </div>
            <span
              className={`badge ${
                pendingProposal.lint_errors_after === 0 ? "badge-green" : "badge-amber"
              }`}
              data-testid="proposal-lint-delta"
            >
              Lints: {String(pendingProposal.lint_errors_before)} →{" "}
              {String(pendingProposal.lint_errors_after)}
            </span>
          </div>

          <p className="proposal-summary">{pendingProposal.summary}</p>

          {pendingProposal.auto_repairs_applied.length > 0 && (
            <div className="proposal-repairs" data-testid="proposal-auto-repairs">
              {pendingProposal.auto_repairs_applied.map((note) => (
                <div key={note} className="repair-badge">
                  <Check size={11} />
                  <span>{note}</span>
                </div>
              ))}
            </div>
          )}

          <div className="proposal-ops-header">
            <span className="section-tag">CHERRY-PICK OPERATIONS</span>
            <button
              type="button"
              className="micro-btn"
              onClick={() => {
                setShowRawPatch((prev) => !prev);
              }}
            >
              {showRawPatch ? "Hide Raw JSON" : "Show RFC 6902 JSON"}
            </button>
          </div>

          <div className="proposal-ops-list">
            {pendingProposal.op_descriptions.map((desc, idx) => {
              const rawOp = pendingProposal.patch_ops_json[idx] ?? "{}";
              const checked = selectedOps[idx] === true;
              return (
                <label
                  key={`${pendingProposal.proposal_id}-${String(idx)}`}
                  className={`proposal-op-row ${checked ? "op-checked" : "op-unchecked"}`}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={applyingProposal}
                    data-testid={`proposal-op-checkbox-${String(idx)}`}
                    onChange={(e) => {
                      setSelectedOps((prev) => ({ ...prev, [idx]: e.target.checked }));
                    }}
                  />
                  <div className="proposal-op-content">
                    <div className="proposal-op-desc">{desc}</div>
                    {showRawPatch && <code className="proposal-op-json mono">{rawOp}</code>}
                  </div>
                </label>
              );
            })}
          </div>

          <div className="proposal-actions">
            <button
              type="button"
              className="btn-primary btn-xs"
              disabled={applyingProposal}
              data-testid="proposal-accept-all-btn"
              onClick={() => {
                onApplyProposal(null);
              }}
            >
              <CheckCheck size={12} />
              <span>Accept All</span>
            </button>
            <button
              type="button"
              className="btn-ghost btn-xs btn-active-cyan"
              disabled={applyingProposal || selectedIndices.length === 0}
              data-testid="proposal-apply-selected-btn"
              onClick={() => {
                onApplyProposal(selectedIndices);
              }}
            >
              <Check size={12} />
              <span>
                Apply Selected ({String(selectedIndices.length)}/
                {String(pendingProposal.patch_ops_json.length)})
              </span>
            </button>
            <button
              type="button"
              className="btn-ghost btn-xs"
              disabled={applyingProposal}
              data-testid="proposal-discard-btn"
              onClick={onDiscardProposal}
            >
              <X size={12} />
              <span>Discard</span>
            </button>
          </div>
        </div>
      )}

      {/* Assistant Output & Conversation History */}
      {lastAssistantText !== null && (
        <div className="agent-reply-card" data-testid="agent-last-reply">
          <div className="agent-reply-head">
            <Bot size={13} className="brand-icon" />
            <span className="section-tag">ASSISTANT SUMMARY</span>
          </div>
          <p className="agent-reply-text">{lastAssistantText}</p>
        </div>
      )}

      {activePlan !== null && activePlan.messages.length > 0 && (
        <div className="agent-history-section">
          <span className="section-tag">
            PLAN CONVERSATION ({String(activePlan.messages.length)})
          </span>
          <div className="agent-message-list">
            {activePlan.messages.slice(-8).map((msg) => (
              <div key={msg.id} className={`agent-msg-item role-${msg.role}`}>
                <div className="agent-msg-meta">
                  <span className="mono-tiny">{msg.role.toUpperCase()}</span>
                  {msg.has_thought_signature && (
                    <span className="thought-sig-pill" title="Gemini thoughtSignature preserved">
                      thoughtSig
                    </span>
                  )}
                </div>
                <div className="agent-msg-text">{msg.text_preview}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
