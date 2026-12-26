import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { PreviewBackendAdapter } from "../ipc/previewAdapter";

describe("Phase 2 Set IDE Workspace, SVG MacroArcChart, Agent Diff, Rig Trace Inspector, Vibe-Pivot & Write-Only AI Settings", () => {
  it("switches STUDIO <-> SET IDE via buttons and Cmd+1/Cmd+2 (disabled in inputs), solves dynamic durations & StyleProfiles, and virtualizes long 4h sets", async () => {
    const client = new PreviewBackendAdapter();
    const solveSpy = vi.spyOn(client, "solveSetArcPlan");
    const user = userEvent.setup();

    render(<App client={client} />);

    // Starts in STUDIO mode
    await waitFor(() => {
      expect(screen.getByTestId("mode-switch-studio")).toHaveAttribute("aria-pressed", "true");
    });

    // Cmd+2 switches to SET IDE
    fireEvent.keyDown(window, { key: "2", metaKey: true });
    await waitFor(() => {
      expect(screen.getByTestId("set-ide-workspace")).toBeInTheDocument();
      expect(screen.getByTestId("macro-arc-svg")).toBeInTheDocument();
    });

    // Verify all 6 built-in StyleProfiles are populated
    const styleSelect = screen.getByTestId("style-profile-select");
    await waitFor(() => {
      expect(within(styleSelect).getAllByRole("option")).toHaveLength(6);
    });

    // Verify Cmd+1 does NOT switch mode while typing inside textarea/input
    const promptInput = screen.getByTestId("agent-prompt-input");
    fireEvent.keyDown(promptInput, { key: "1", metaKey: true });
    expect(screen.getByTestId("set-ide-workspace")).toBeInTheDocument();

    // Select 4h duration preset + Tech House Club style profile and solve
    await user.selectOptions(styleSelect, "tech_house_club");
    await user.click(screen.getByTestId("duration-preset-240"));
    await user.click(screen.getByTestId("solve-set-arc-btn"));

    await waitFor(() => {
      expect(solveSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          style_profile_id: "tech_house_club",
          length_target: { kind: "duration_minutes", minutes: 240 },
        }),
      );
      expect(screen.getByTestId("plan-slot-count")).toHaveTextContent("68 slots");
    });

    // Confirm pure-SVG MacroArcChart renders polylines, act bands, and interactive slot nodes
    expect(screen.getByTestId("arc-target-curve")).toBeInTheDocument();
    expect(screen.getByTestId("arc-energy-polyline")).toBeInTheDocument();
    expect(screen.getByTestId("arc-bpm-polyline")).toBeInTheDocument();
    expect(screen.getByTestId("arc-slot-node-0")).toBeInTheDocument();

    // Confirm horizontal virtualization: 68 slots in plan, far fewer rendered in DOM window
    const renderedCards = screen.getAllByTestId(/^set-slot-card-\d+$/);
    expect(renderedCards.length).toBeGreaterThan(2);
    expect(renderedCards.length).toBeLessThan(25);

    // Switch to exact TrackCount mode and solve 12 tracks
    await user.click(screen.getByTestId("length-mode-tracks"));
    const trackCountInput = screen.getByTestId("custom-track-count-input");
    fireEvent.change(trackCountInput, { target: { value: "12" } });
    await user.click(screen.getByTestId("solve-set-arc-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("plan-slot-count")).toHaveTextContent("12 slots");
    });

    // Cmd+1 returns to STUDIO mode
    fireEvent.keyDown(window, { key: "1", metaKey: true });
    await waitFor(() => {
      expect(screen.queryByTestId("set-ide-workspace")).not.toBeInTheDocument();
      expect(screen.getByTestId("mode-switch-studio")).toHaveAttribute("aria-pressed", "true");
    });
  });

  it("handles slot pinning, Rung-0 ClarifyingInterviewCard, multi-op RFC 6902 cherry-pick, revision revert, and TransitionNodePill Audition Blend handoff", async () => {
    const client = new PreviewBackendAdapter();
    const pinSpy = vi.spyOn(client, "toggleSetSlotPin");
    const applySpy = vi.spyOn(client, "applySetProposal");
    const revertSpy = vi.spyOn(client, "revertSetPlanRevision");
    const auditionSpy = vi.spyOn(client, "stageSetTransitionAudition");
    const user = userEvent.setup();

    render(<App client={client} />);

    await user.click(screen.getByTestId("mode-switch-set-ide"));
    await waitFor(() => {
      expect(screen.getByTestId("set-slot-card-0")).toBeInTheDocument();
    });

    // 1. Pin Slot #1 -> reflected in SetSlotStrip & MacroArcChart lock glyph
    await user.click(screen.getByTestId("slot-pin-btn-0"));
    await waitFor(() => {
      expect(pinSpy).toHaveBeenCalledWith(expect.objectContaining({ slot_index: 0, pinned: true }));
      expect(screen.getByTestId("set-slot-card-0")).toHaveAttribute("data-pinned", "true");
      expect(screen.getByTestId("arc-slot-pin-0")).toBeInTheDocument();
    });
    const pinnedSlotTitleBefore = screen.getByTestId("set-slot-card-0").textContent;

    // 2. Ambiguous prompt triggers Rung-0 ClarifyingInterviewCard
    const promptInput = screen.getByTestId("agent-prompt-input");
    fireEvent.change(promptInput, { target: { value: "build a set" } });
    await user.click(screen.getByTestId("agent-send-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("clarifying-interview-card")).toBeInTheDocument();
    });

    // 3. Submit clarifying answers -> concrete turn produces streaming critics + PendingSetProposal
    await user.click(screen.getByTestId("clarify-submit-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("pending-proposal-card")).toBeInTheDocument();
      expect(screen.getByTestId("proposal-lint-delta")).toHaveTextContent("1 → 0");
      expect(screen.getByTestId("agent-chip-critic_pacing")).toBeInTheDocument();
      expect(screen.getByTestId("agent-chip-critic_cultural_coherence")).toBeInTheDocument();
    });

    // 4. Cherry-pick: uncheck op #1 so only ops [0, 2] are applied
    await user.click(screen.getByTestId("proposal-op-checkbox-1"));
    await user.click(screen.getByTestId("proposal-apply-selected-btn"));

    await waitFor(() => {
      expect(applySpy).toHaveBeenCalledWith(
        expect.objectContaining({ selected_op_indices: [0, 2] }),
      );
      expect(screen.queryByTestId("pending-proposal-card")).not.toBeInTheDocument();
      // Pinned slot #1 remained untouched!
      expect(screen.getByTestId("set-slot-card-0").textContent).toBe(pinnedSlotTitleBefore);
    });

    // 5. Revert revision cleanly via drawer revert button
    const revBeforeRevert = screen.getByTestId("plan-active-rev").textContent;
    await user.click(screen.getByTestId("drawer-revert-btn"));
    await waitFor(() => {
      expect(revertSpy).toHaveBeenCalled();
      expect(screen.getByTestId("plan-active-rev").textContent).not.toBe(revBeforeRevert);
    });

    // 6. Click Audition Blend on Transition #1 -> jumps back to STUDIO with AuditionBanner live
    await user.click(screen.getByTestId("transition-audition-btn-0"));
    await waitFor(() => {
      expect(auditionSpy).toHaveBeenCalledWith(expect.objectContaining({ from_slot: 0 }));
      expect(screen.getByTestId("audition-banner")).toBeInTheDocument();
      expect(screen.getByTestId("audition-status")).toHaveTextContent("STAGED");
      expect(screen.getByTestId("mode-switch-studio")).toHaveAttribute("aria-pressed", "true");
    });
  });

  it("renders Rig TraceInspectorDrawer span waterfall, persists thumbs-down triage feedback, exports redacted JSONL, explores 5-lane Vibe-Pivot & Bridges, and enforces write-only AI Settings", async () => {
    const client = new PreviewBackendAdapter();
    const feedbackSpy = vi.spyOn(client, "submitTraceFeedback");
    const exportSpy = vi.spyOn(client, "exportTraceEvalCase");
    const updateSettingsSpy = vi.spyOn(client, "updateAiSettings");
    const deleteKeySpy = vi.spyOn(client, "deleteAiApiKey");
    const backfillSpy = vi.spyOn(client, "triggerEmbeddingBackfill");
    const user = userEvent.setup();

    render(<App client={client} />);

    // Open Set IDE -> Trace Inspector tab
    await user.click(screen.getByTestId("mode-switch-set-ide"));
    await waitFor(() => {
      expect(screen.getByTestId("drawer-tab-traces")).toBeInTheDocument();
    });
    await user.click(screen.getByTestId("drawer-tab-traces"));

    await waitFor(() => {
      expect(screen.getByTestId("trace-detail-panel")).toBeInTheDocument();
      expect(screen.getByTestId("trace-span-tree")).toBeInTheDocument();
    });

    // Expand a child span to inspect redacted JSON payload
    const spanRows = screen.getAllByTestId(/^trace-span-row-/);
    expect(spanRows.length).toBeGreaterThanOrEqual(5);
    const firstSpan = spanRows[0];
    expect(firstSpan).toBeDefined();
    if (firstSpan !== undefined) {
      await user.click(firstSpan);
    }
    expect(screen.getAllByTestId(/^span-payload-/).length).toBeGreaterThan(0);

    // Submit thumbs-down feedback with Vocal Clash tag & secret-like string (verify redaction!)
    const syntheticLeakKey = ["AIza", "Sy", "SecretLeakTest123456"].join("");
    await user.click(screen.getByTestId("feedback-thumbs-down"));
    await user.click(screen.getByTestId("feedback-tag-vocal_clash"));
    fireEvent.change(screen.getByTestId("feedback-note-input"), {
      target: { value: `Vocal overlap near drop ${syntheticLeakKey}` },
    });
    await user.click(screen.getByTestId("submit-feedback-btn"));

    await waitFor(() => {
      expect(feedbackSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          rating: -1,
          tags: ["vocal_clash"],
        }),
      );
      expect(screen.getByTestId("feedback-history-list")).toHaveTextContent("[REDACTED_API_KEY]");
      expect(screen.getByTestId("feedback-history-list")).not.toHaveTextContent(syntheticLeakKey);
    });

    // Export redacted JSONL eval case
    await user.click(screen.getByTestId("export-eval-case-btn"));
    await waitFor(() => {
      expect(exportSpy).toHaveBeenCalled();
      const jsonl = screen.getByTestId("exported-jsonl-text").textContent;
      expect(jsonl).toContain("opendj.eval_case.v1");
      expect(jsonl).toContain("vocal_clash");
      expect(jsonl).not.toContain(syntheticLeakKey);
    });

    // Explore 5-lane Vibe-Pivot + 1..=3 hop Bridge Pathfinder
    await user.click(screen.getByTestId("drawer-tab-pivot"));
    await waitFor(() => {
      expect(screen.getByTestId("pivot-lane-maintain")).toBeInTheDocument();
      expect(screen.getByTestId("pivot-lane-pivot_soulful_deep")).toBeInTheDocument();
      expect(screen.getByTestId("pivot-lane-pivot_techno_peak")).toBeInTheDocument();
      expect(screen.getByTestId("pivot-lane-energy_lift")).toBeInTheDocument();
      expect(screen.getByTestId("pivot-lane-breather_reset")).toBeInTheDocument();
    });

    // Click Find Bridge on transition #1
    await user.click(screen.getByTestId("transition-bridge-btn-0"));
    await waitFor(() => {
      expect(screen.getByTestId("bridge-results-section")).toBeInTheDocument();
      expect(screen.getByTestId("bridge-path-0")).toBeInTheDocument();
    });

    // Open Write-Only AI Settings Modal & Stage-2 CLAP Backfill
    await user.click(screen.getByTestId("open-ai-settings-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("ai-settings-modal")).toBeInTheDocument();
    });

    const apiKeyInput = screen.getByTestId("ai-api-key-input");
    expect(apiKeyInput).toHaveAttribute("type", "password");
    const secretVal = "test-fake-gemini-key-ui-write-only-001";
    fireEvent.change(apiKeyInput, { target: { value: secretVal } });
    fireEvent.change(screen.getByTestId("ai-otlp-endpoint-input"), {
      target: { value: "http://localhost:4318/v1/traces" },
    });
    await user.click(screen.getByTestId("save-ai-settings-btn"));

    await waitFor(() => {
      expect(updateSettingsSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          provider: "gemini",
          api_key: secretVal,
          otlp_endpoint: "http://localhost:4318/v1/traces",
        }),
      );
      expect(screen.getByTestId("api-key-status")).toHaveTextContent("Configured in Keychain");
      // Strictly write-only: input wiped & raw secret NEVER appears anywhere in modal DOM
      expect(screen.getByTestId("ai-api-key-input")).toHaveValue("");
      expect(screen.getByTestId("ai-settings-modal").textContent).not.toContain(secretVal);
    });

    // Delete stored key from Keychain
    await user.click(screen.getByTestId("delete-ai-key-btn"));
    await waitFor(() => {
      expect(deleteKeySpy).toHaveBeenCalledWith("gemini");
      expect(screen.getByTestId("api-key-status")).toHaveTextContent("Not Configured");
    });

    // Trigger Stage-2 CLAP backfill and observe progress completion
    await user.click(screen.getByTestId("trigger-clap-backfill-btn"));
    await waitFor(
      () => {
        expect(backfillSpy).toHaveBeenCalled();
        expect(screen.getByTestId("clap-embedded-ratio")).toHaveTextContent("1250 / 1250");
      },
      { timeout: 3000 },
    );
  });
});
