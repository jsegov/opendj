import { expect, test } from "@playwright/test";

test.describe("Phase 3 Set-Prep Voice Copilot HUD, Backquote PTT Guard, Bake Confirmation Gate & Voice Trace Filter E2E", () => {
  test("verifies 36px VoiceCopilotHud, Backquote PTT + input guard, live toggles, blend replay + cue-bake conflict modal, and Voice trace export with zero errors", async ({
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

    // 1. Compact 36px VoiceCopilotHud visible on load with no overflow or waveform clipping
    const hud = page.getByTestId("voice-copilot-hud");
    await expect(hud).toBeVisible();
    const hudBox = await hud.boundingBox();
    expect(hudBox).not.toBeNull();
    expect(hudBox?.height ?? 999).toBeLessThanOrEqual(40);
    expect(hudBox?.height ?? 0).toBeGreaterThanOrEqual(32);

    await expect(page.getByTestId("detail-canvas-a")).toBeVisible();
    await expect(page.getByTestId("detail-canvas-b")).toBeVisible();
    await expect(page.getByTestId("voice-state-pill")).toHaveText("IDLE");

    // Verify clean layout at both 1440px and 1120px width with zero horizontal overflow
    const hasOverflow1440 = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth + 1,
    );
    expect(hasOverflow1440).toBe(false);

    await page.setViewportSize({ width: 1120, height: 900 });
    const hudBox1120 = await hud.boundingBox();
    expect(hudBox1120?.height ?? 999).toBeLessThanOrEqual(40);
    const hasOverflow1120 = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth + 1,
    );
    expect(hasOverflow1120).toBe(false);
    await page.setViewportSize({ width: 1440, height: 900 });

    // 2. Backquote PTT is strictly ignored while typing inside library search <input>
    const searchInput = page.getByLabel("Search library tracks");
    await searchInput.click();
    await page.keyboard.down("Backquote");
    await expect(page.getByTestId("voice-state-pill")).toHaveText("IDLE");
    await page.keyboard.up("Backquote");
    await searchInput.fill("");
    await searchInput.blur();

    // 3. Backquote PTT hold/release outside inputs transitions IDLE -> LISTENING -> READY/SPEAKING
    await page.keyboard.down("Backquote");
    await expect(page.getByTestId("voice-state-pill")).toHaveText("LISTENING");
    await expect
      .poll(async () =>
        Number(await page.getByTestId("voice-mic-meter").getAttribute("aria-valuenow")),
      )
      .toBeGreaterThan(0);

    await page.keyboard.up("Backquote");
    await expect(page.getByTestId("voice-tool-chips")).toBeVisible();
    await expect(page.getByTestId("voice-state-pill")).toHaveText("READY", { timeout: 3000 });

    // 4. Live Spoken <-> SILENT toggle, PTT <-> Hands-Free toggle, and Duck Policy selector
    await page.getByTestId("voice-reply-silent").click();
    await expect(page.getByTestId("voice-reply-silent")).toHaveAttribute("aria-pressed", "true");
    await page.getByTestId("voice-reply-spoken").click();
    await expect(page.getByTestId("voice-reply-spoken")).toHaveAttribute("aria-pressed", "true");

    await page.getByTestId("voice-mode-hands-free").click();
    await expect(page.getByTestId("voice-mode-hands-free")).toHaveAttribute("aria-pressed", "true");
    await page.getByTestId("voice-mode-ptt").click();
    await expect(page.getByTestId("voice-mode-ptt")).toHaveAttribute("aria-pressed", "true");

    const duckSelect = page.getByTestId("voice-duck-policy-select");
    await duckSelect.selectOption("pause_decks");
    await expect(duckSelect).toHaveValue("pause_decks");
    await duckSelect.selectOption("off_headphones");
    await expect(duckSelect).toHaveValue("off_headphones");
    await duckSelect.selectOption("duck_15db");
    await expect(duckSelect).toHaveValue("duck_15db");

    // 5. Dispatch blend replay turn -> shows transcript + tool chip + AuditionBanner live
    await page.getByTestId("voice-text-turn-toggle").click();
    await page.getByTestId("voice-text-turn-input").fill("Replay audition blend 4 bars");
    await page.getByTestId("voice-text-turn-submit").click();

    await expect(page.getByTestId("voice-tool-chip-replay_audition_blend")).toBeVisible();
    await expect(page.getByTestId("voice-transcript")).toContainText(/rewound/i);
    await expect(page.getByTestId("audition-banner")).toBeVisible();

    const screenshotPath = process.env.OPENDJ_VOICE_SCREENSHOT_PATH;
    if (screenshotPath !== undefined && screenshotPath.length > 0) {
      await page.screenshot({ path: screenshotPath, fullPage: false });
    }

    // 6. Dispatch cue-bake turn with active collision -> opens BakeCuesModal via BakeConfirmationRequired
    const syntheticVoiceKey = ["AIza", "Sy", "E2EVoiceNoLeak123456"].join("");
    await page.getByTestId("voice-text-turn-toggle").click();
    await page
      .getByTestId("voice-text-turn-input")
      .fill(`Save blend and bake cues ${syntheticVoiceKey}`);
    await page.getByTestId("voice-text-turn-submit").click();

    await expect(page.getByTestId("voice-tool-chip-save_blend_and_bake_cues")).toBeVisible();
    await expect(page.getByTestId("bake-cues-modal")).toBeVisible();
    await expect(page.getByTestId("bake-conflict-card").first()).toBeVisible();

    await page.getByTestId("bake-res-outro_active_loop-downgrade_to_memory_loop").click();
    await page.getByTestId("confirm-bake-btn").click();
    await expect(page.getByTestId("bake-complete-banner")).toBeVisible();
    await page.getByRole("button", { name: "Done" }).click();
    await expect(page.getByTestId("bake-cues-modal")).toHaveCount(0);

    // 7. Switch to Set IDE -> Traces drawer -> click Voice filter -> inspect waterfall, thumbs-up, export JSONL
    await page.getByTestId("mode-switch-set-ide").click();
    await expect(page.getByTestId("set-ide-workspace")).toBeVisible();
    await page.getByTestId("drawer-tab-traces").click();
    await expect(page.getByTestId("trace-inspector-drawer")).toBeVisible();

    await page.getByTestId("trace-source-filter-voice").click();
    await expect(page.getByTestId("trace-list")).toContainText("Voice");
    await expect(page.getByTestId("trace-list")).toContainText("gemini-live-1");
    await expect(page.getByTestId("trace-span-tree")).toBeVisible();

    // Expand voice root span to verify gen_ai.* attributes and zero raw PCM
    const firstSpan = page.locator('[data-testid^="trace-span-row-"]').first();
    await firstSpan.click();
    const payload = page.locator('[data-testid^="span-payload-"]').first();
    await expect(payload).toBeVisible();
    await expect(payload).toContainText("gen_ai.request.model");

    // Submit thumbs-up feedback & export JSONL eval case
    await page.getByTestId("feedback-thumbs-up").click();
    await page.getByTestId("feedback-tag-great_transition").click();
    await page.getByTestId("feedback-note-input").fill("Clean voice bake gate!");
    await page.getByTestId("submit-feedback-btn").click();
    await expect(page.getByTestId("feedback-history-list")).toContainText("great_transition");

    await page.getByTestId("export-eval-case-btn").click();
    await expect(page.getByTestId("exported-jsonl-preview")).toBeVisible();
    const exportedJsonl = await page.getByTestId("exported-jsonl-text").innerText();
    expect(exportedJsonl).toContain('"source":"voice"');
    expect(exportedJsonl).toContain("opendj.eval_case.v1");
    expect(exportedJsonl).not.toContain(syntheticVoiceKey);
    expect(exportedJsonl).not.toContain("raw_pcm");
    expect(exportedJsonl).not.toContain("audio/pcm");
    expect(() => JSON.parse(exportedJsonl) as unknown).not.toThrow();

    // 8. Zero console errors or uncaught page errors
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
