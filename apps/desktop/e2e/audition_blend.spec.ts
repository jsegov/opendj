import { expect, test } from "@playwright/test";

test.describe("Phase 1 Acoustic Intelligence, Audition Blend, Live Mixer Take Over & CDJ Bake E2E", () => {
  test("verifies Bar-1 reanchor, Audition Blend staging & live animated MixerStrip Take Over, BakeCuesModal conflict resolution, and Exit & Restore with zero errors", async ({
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

    // 1. Wait for library & initial decks to finish loading
    await expect(page.getByTestId("library-track-count")).toContainText("1,250 tracks");
    await expect(page.getByTestId("open-audition-btn")).toBeEnabled();

    // 2. Select a Four Tet track (id % 5 === 0 -> CHECK BAR 1) and run 1-click Set Bar 1
    const searchInput = page.getByLabel("Search library tracks");
    await searchInput.fill("Four Tet");
    await expect(page.getByTestId("library-row").first()).toContainText("Four Tet");
    await page.getByTestId("library-row").first().click();

    await expect(page.getByTestId("bar-one-status-badge")).toContainText("CHECK BAR 1");
    await page.getByTestId("set-bar-one-btn").click();
    await expect(page.getByTestId("bar-one-status-badge")).toContainText("BAR 1 VERIFIED");

    // 3. Stage Audition Blend between Deck A and Deck B
    await page.getByTestId("open-audition-btn").click();
    await expect(page.getByTestId("audition-banner")).toBeVisible();
    await expect(page.getByTestId("audition-status")).toContainText("STAGED");

    // Toggle overlay chips (Curves / Phrases / Vocals) cleanly
    await expect(page.getByTestId("toggle-layer-curves")).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByTestId("toggle-layer-phrases")).toHaveAttribute("aria-pressed", "true");
    await expect(page.getByTestId("toggle-layer-vocals")).toHaveAttribute("aria-pressed", "true");

    // Open TransitionRecipePopover, verify Dual-Mode Key Lock cards & Outro Loop 8B active
    await page.getByTestId("audition-tune-btn").click();
    await expect(page.getByTestId("recipe-popover")).toBeVisible();
    await expect(page.getByTestId("recipe-keylock-on")).toBeVisible();
    await expect(page.getByTestId("recipe-keylock-off")).toBeVisible();
    await page.getByTestId("recipe-outro-loop-8").click();
    await page.getByRole("button", { name: "Close Recipe Controls" }).click();
    await expect(page.getByTestId("recipe-popover")).toHaveCount(0);

    // 4. Play Audition Blend and verify live animated MixerStrip Deck B fader + manual Take Over
    await page.getByTestId("audition-play-btn").click();
    await expect(page.getByTestId("audition-status")).toContainText("PLAYING");

    // Wait for 2-bar pre-roll (~3.8s) to cross mix-out and animate Deck B fader
    const faderWrapB = page.getByTestId("mixer-wrap-fader-b");
    await expect(faderWrapB).toHaveAttribute("data-automated", "true", { timeout: 10_000 });

    const faderB = page.getByTestId("mixer-fader-b");
    await expect
      .poll(async () => Number(await faderB.inputValue()), { timeout: 6_000 })
      .toBeGreaterThan(0.05);

    // Manual pointer Take Over on Deck B fader clears automated halo & fires Take Over event
    await faderB.dispatchEvent("pointerdown");
    await faderB.fill("0.68");
    await faderB.dispatchEvent("pointerup");
    await expect(faderWrapB).toHaveAttribute("data-automated", "false");
    await expect(page.getByTestId("status-toast")).toContainText(/Manual Take Over/i);

    // 5. Open Bake Cues for CDJ modal, verify Active Loop conflict card, resolve & confirm
    await page.getByTestId("audition-bake-btn").click();
    await expect(page.getByTestId("bake-cues-modal")).toBeVisible();
    await expect(page.getByTestId("bake-conflict-card").first()).toBeVisible();

    await page.getByTestId("bake-res-outro_active_loop-downgrade_to_memory_loop").click();
    await page.getByTestId("confirm-bake-btn").click();
    await expect(page.getByTestId("bake-complete-banner")).toBeVisible();

    await page.getByRole("button", { name: "Done" }).click();
    await expect(page.getByTestId("bake-cues-modal")).toHaveCount(0);

    // 6. Exit & Restore closes Audition Blend cleanly
    await page.getByTestId("audition-exit-btn").click();
    await expect(page.getByTestId("audition-banner")).toHaveCount(0);

    // 7. Zero console or page errors
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
