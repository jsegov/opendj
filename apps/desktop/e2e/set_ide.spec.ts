import { expect, test } from "@playwright/test";

test.describe("Phase 2 Set IDE, SVG MacroArcChart, Agent Diff/Cherry-Pick/Revert, Rig Trace Inspector, Vibe-Pivot, Write-Only AI Settings & Audition Blend E2E", () => {
  test("exercises complete Phase 2 Set IDE workflow end-to-end with zero console or page errors", async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];

    page.on("console", (msg) => {
      if (msg.type() === "error") {
        consoleErrors.push(msg.text());
      }
    });
    page.on("pageerror", (err) => {
      pageErrors.push(err.message);
    });

    await page.goto("/");

    // 1. Switch STUDIO -> SET IDE via Cmd/Ctrl+2 shortcut (and confirm header switcher)
    await expect(page.getByTestId("mode-switch-studio")).toHaveAttribute("aria-pressed", "true");
    await page.keyboard.press("Meta+2");
    if ((await page.getByTestId("set-ide-workspace").count()) === 0) {
      await page.getByTestId("mode-switch-set-ide").click();
    }
    await expect(page.getByTestId("set-ide-workspace")).toBeVisible();
    await expect(page.getByTestId("macro-arc-svg")).toBeVisible();

    // Create a new dynamic-duration 4h Tech House Club plan & solve its set arc
    await page.getByTestId("new-set-plan-btn").click();
    await page.getByTestId("new-plan-title-input").fill("Club Space 4h Sunrise");
    await page
      .getByTestId("new-plan-prompt-input")
      .fill("4-hour rolling sunrise tech house club journey");
    await page.getByTestId("style-profile-select").selectOption("tech_house_club");
    await page.getByTestId("duration-preset-240").click();
    await page.getByTestId("create-plan-submit-btn").click();

    await page.getByTestId("solve-set-arc-btn").click();
    await expect(page.getByTestId("plan-slot-count")).toContainText("68 slots");
    await expect(page.getByTestId("arc-energy-polyline")).toBeVisible();
    await expect(page.getByTestId("arc-bpm-polyline")).toBeVisible();

    // Verify horizontal virtualization renders a bounded window for 68 slots
    const renderedSlotCards = await page.locator('[data-testid^="set-slot-card-"]').count();
    expect(renderedSlotCards).toBeGreaterThan(2);
    expect(renderedSlotCards).toBeLessThan(24);

    // 2. Pin Slot #1 in SetSlotStrip & confirm lock glyph renders in MacroArcChart
    await page.getByTestId("slot-pin-btn-0").click();
    await expect(page.getByTestId("set-slot-card-0")).toHaveAttribute("data-pinned", "true");
    await expect(page.getByTestId("arc-slot-pin-0")).toBeVisible();
    const pinnedSlotCardText = (await page.getByTestId("set-slot-card-0").textContent()) ?? "";

    // 3a. Run vague prompt ("build a set") -> Rung-0 ClarifyingInterviewCard
    await page.getByTestId("agent-prompt-input").fill("build a set");
    await page.getByTestId("agent-send-btn").click();
    await expect(page.getByTestId("clarifying-interview-card")).toBeVisible();

    // 3b. Submit clarifying interview -> concrete turn produces PendingSetProposal
    await page.getByTestId("clarify-submit-btn").click();
    await expect(page.getByTestId("pending-proposal-card")).toBeVisible();
    await expect(page.getByTestId("proposal-lint-delta")).toContainText("1 → 0");
    await expect(page.getByTestId("agent-chip-critic_pacing")).toBeVisible();
    await expect(page.getByTestId("agent-chip-critic_cultural_coherence")).toBeVisible();

    // Cherry-pick subset of ops (uncheck op #1 -> apply selected)
    await page.getByTestId("proposal-op-checkbox-1").uncheck();
    await page.getByTestId("proposal-apply-selected-btn").click();
    await expect(page.getByTestId("pending-proposal-card")).toHaveCount(0);

    // Verify pinned slot #1 stayed immutable
    await expect(page.getByTestId("set-slot-card-0")).toHaveText(pinnedSlotCardText);

    // Revert revision via topbar/drawer revert
    const activeRevAfterApply = await page.getByTestId("plan-active-rev").innerText();
    await page.getByTestId("drawer-revert-btn").click();
    await expect(page.getByTestId("plan-active-rev")).not.toHaveText(activeRevAfterApply);

    // 4. Open TraceInspectorDrawer, expand Rig parent/child span waterfall, submit thumbs-down + tag, export redacted JSONL
    await page.getByTestId("drawer-tab-traces").click();
    await expect(page.getByTestId("trace-inspector-drawer")).toBeVisible();
    await expect(page.getByTestId("trace-span-tree")).toBeVisible();

    const firstSpan = page.locator('[data-testid^="trace-span-row-"]').first();
    await firstSpan.click();
    await expect(page.locator('[data-testid^="span-payload-"]').first()).toBeVisible();

    const syntheticRedactKey = ["AIza", "Sy", "E2ERedactCheck999999"].join("");
    await page.getByTestId("feedback-thumbs-down").click();
    await page.getByTestId("feedback-tag-vocal_clash").click();
    await page
      .getByTestId("feedback-note-input")
      .fill(`Mid vocal clash check ${syntheticRedactKey}`);
    await page.getByTestId("submit-feedback-btn").click();

    await expect(page.getByTestId("feedback-history-list")).toContainText("vocal_clash");
    await expect(page.getByTestId("feedback-history-list")).toContainText("[REDACTED_API_KEY]");

    await page.getByTestId("export-eval-case-btn").click();
    await expect(page.getByTestId("exported-jsonl-preview")).toBeVisible();
    const exportedJsonl = await page.getByTestId("exported-jsonl-text").innerText();
    expect(exportedJsonl).toContain("opendj.eval_case.v1");
    expect(exportedJsonl).not.toContain(syntheticRedactKey);
    // Validate strictly valid single-line JSONL
    expect(() => JSON.parse(exportedJsonl) as unknown).not.toThrow();

    // 5. Explore 5-lane VibePivotDrawer + Bridge Pathfinder + write-only AiSettingsModal
    await page.getByTestId("drawer-tab-pivot").click();
    await expect(page.getByTestId("pivot-lane-maintain")).toBeVisible();
    await expect(page.getByTestId("pivot-lane-pivot_soulful_deep")).toBeVisible();
    await expect(page.getByTestId("pivot-lane-pivot_techno_peak")).toBeVisible();
    await expect(page.getByTestId("pivot-lane-energy_lift")).toBeVisible();
    await expect(page.getByTestId("pivot-lane-breather_reset")).toBeVisible();

    await page.getByTestId("transition-bridge-btn-0").click();
    await expect(page.getByTestId("bridge-results-section")).toBeVisible();
    await expect(page.getByTestId("bridge-path-0")).toBeVisible();

    await page.getByTestId("open-ai-settings-btn").click();
    await expect(page.getByTestId("ai-settings-modal")).toBeVisible();
    const fakeKey = "test-fake-gemini-key-playwright-write-only-001";
    await page.getByTestId("ai-api-key-input").fill(fakeKey);
    await page.getByTestId("save-ai-settings-btn").click();
    await expect(page.getByTestId("api-key-status")).toContainText("Configured in Keychain");
    await expect(page.getByTestId("ai-api-key-input")).toHaveValue("");
    await expect(page.getByTestId("ai-settings-modal")).not.toContainText(fakeKey);
    await page.getByRole("button", { name: "Close AI Settings" }).click();
    await expect(page.getByTestId("ai-settings-modal")).toHaveCount(0);

    // 6. Click Audition Blend on TransitionNodePill #1 -> transitions seamlessly back to STUDIO with AuditionBanner live!
    await page.getByTestId("transition-audition-btn-0").click();
    await expect(page.getByTestId("audition-banner")).toBeVisible();
    await expect(page.getByTestId("audition-status")).toContainText("STAGED");
    await expect(page.getByTestId("mode-switch-studio")).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByTestId("detail-canvas-a")).toBeVisible();
    await expect(page.getByTestId("detail-canvas-b")).toBeVisible();

    // 7. Zero console errors or uncaught page errors
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
