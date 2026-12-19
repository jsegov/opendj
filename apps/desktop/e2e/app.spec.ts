import { expect, test } from "@playwright/test";

test.describe("OpenDJ Desktop Studio E2E", () => {
  test("loads built Vite studio cleanly with WebGL2 canvases, virtualized library, cue inspector, and USB Sync Manager", async ({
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

    // 1. Studio shell and dual-deck canvases initialize cleanly
    await expect(page.getByText("OPENDJ")).toBeVisible();
    const detailA = page.getByTestId("detail-canvas-a");
    const detailB = page.getByTestId("detail-canvas-b");
    const overviewA = page.getByTestId("overview-canvas-a");
    const overviewB = page.getByTestId("overview-canvas-b");

    await expect(detailA).toBeVisible();
    await expect(detailB).toBeVisible();
    await expect(overviewA).toBeVisible();
    await expect(overviewB).toBeVisible();

    // Verify WebGL2 (or graceful Canvas2D fallback) initialized with non-zero GPU backing store
    const rendererInfo = await page.evaluate(() => {
      const a = document.querySelector<HTMLCanvasElement>('[data-testid="detail-canvas-a"]');
      const b = document.querySelector<HTMLCanvasElement>('[data-testid="detail-canvas-b"]');
      return {
        rendererA: a?.dataset.renderer ?? null,
        rendererB: b?.dataset.renderer ?? null,
        widthA: a?.width ?? 0,
        heightA: a?.height ?? 0,
        widthB: b?.width ?? 0,
        heightB: b?.height ?? 0,
      };
    });
    expect(rendererInfo.rendererA).toBe("webgl2");
    expect(rendererInfo.rendererB).toBe("webgl2");
    expect(rendererInfo.widthA).toBeGreaterThan(200);
    expect(rendererInfo.heightA).toBeGreaterThan(40);
    expect(rendererInfo.widthB).toBeGreaterThan(200);
    expect(rendererInfo.heightB).toBeGreaterThan(40);

    // 2. Switch waveform modes (3-Band -> RGB -> Blue -> 3-Band)
    await page.getByRole("button", { name: "RGB" }).click();
    await page.getByRole("button", { name: "Blue" }).click();
    await page.getByRole("button", { name: "3-Band" }).click();

    // 3. Virtualized library table shows 1,250 tracks with virtualized DOM row count
    await expect(page.getByTestId("library-track-count")).toContainText("1,250 tracks");
    const rowCount = await page.getByTestId("library-row").count();
    expect(rowCount).toBeGreaterThan(5);
    expect(rowCount).toBeLessThan(80);

    // 4. Deck transport Play/Pause & Cue Inspector beatgrid interaction
    await expect(page.getByTestId("deck-a-bpm")).not.toHaveText("---.--");
    await page.getByTestId("deck-a-play").click();
    await expect(page.getByTestId("deck-a-play")).toContainText("PAUSE");

    await expect(page.getByTestId("cue-inspector")).toBeVisible();
    await page.getByRole("button", { name: "+10ms" }).click();

    // 5. USB Sync Manager modal: mounted volumes, >1,000-track split warning, phased export
    await page.getByTestId("open-sync-btn").click();
    await expect(page.getByTestId("sync-manager-modal")).toBeVisible();
    await expect(page.getByTestId("volume-card-PIONEER_USB_128G")).toBeVisible();
    await expect(page.getByTestId("playlist-split-warning")).toContainText("Part 1");

    await page.getByTestId("start-usb-export-btn").click();
    await expect(page.getByTestId("usb-export-complete")).toBeVisible({ timeout: 10_000 });
    await expect(page.getByTestId("export-throughput")).toContainText("MB/s");

    await page.getByRole("button", { name: "Close USB Sync Manager" }).click();
    await expect(page.getByTestId("sync-manager-modal")).toHaveCount(0);

    // 6. Zero console errors or uncaught page errors
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
