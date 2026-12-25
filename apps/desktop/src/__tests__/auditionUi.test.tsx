import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { PreviewBackendAdapter } from "../ipc/previewAdapter";

describe("Phase 1 Audition Blend, MIR Set Bar 1, Animated Mixer Take Over & CDJ Bake UI", () => {
  it("flags low-confidence Bar 1 (id % 5 === 0) with CHECK BAR 1 and re-anchors with 1-click Set Bar 1", async () => {
    const client = new PreviewBackendAdapter();
    const reanchorSpy = vi.spyOn(client, "setTrackBarOne");
    const user = userEvent.setup();

    render(<App client={client} />);

    // Wait for initial tracks to load
    await waitFor(
      () => {
        expect(screen.getByTestId("library-track-count")).toHaveTextContent("1,250 tracks");
      },
      { timeout: 5000 },
    );

    // Search for Track #5 ("Four Tet" — "Subterranean Pulse", id = 5 -> id % 5 === 0 -> CHECK BAR 1)
    const searchInput = screen.getByLabelText("Search library tracks");
    fireEvent.change(searchInput, { target: { value: "Four Tet" } });

    await waitFor(
      () => {
        const rows = screen.getAllByTestId("library-row");
        expect(rows[0]).toHaveTextContent("Four Tet");
      },
      { timeout: 5000 },
    );

    // Click first Four Tet row (every Four Tet track has id % 5 === 0 -> CHECK BAR 1)
    const firstRow = screen.getAllByTestId("library-row")[0];
    expect(firstRow).toBeDefined();
    if (firstRow !== undefined) {
      await user.click(firstRow);
    }

    await waitFor(() => {
      expect(screen.getByTestId("bar-one-status-badge")).toHaveTextContent("CHECK BAR 1");
    });

    // Click 1-click Set Bar 1 button
    await user.click(screen.getByTestId("set-bar-one-btn"));

    await waitFor(() => {
      expect(reanchorSpy).toHaveBeenCalledWith(expect.any(Number), expect.any(Number), 0);
      const calledTrackId = reanchorSpy.mock.calls[0]?.[0] ?? -1;
      expect(calledTrackId % 5).toBe(0);
      expect(screen.getByTestId("bar-one-status-badge")).toHaveTextContent("BAR 1 VERIFIED");
    });
  });

  it("stages Audition Blend, tunes recipe with Dual-Mode Key Lock + Auto-Fix, animates MixerStrip + Manual Take Over, and resolves CDJ Bake conflicts", async () => {
    const client = new PreviewBackendAdapter();
    const faderSpy = vi.spyOn(client, "mixerSetFader");
    const abortSpy = vi.spyOn(client, "abortAutomation");
    const undoSpy = vi.spyOn(client, "undoLastAutomation");
    const confirmBakeSpy = vi.spyOn(client, "confirmBakeCues");
    const user = userEvent.setup();

    render(<App client={client} />);

    // Wait for Deck A and Deck B to bootstrap
    await waitFor(
      () => {
        expect(screen.getByTestId("open-audition-btn")).toBeEnabled();
      },
      { timeout: 5000 },
    );

    // 1. Open Audition Blend sandbox
    await user.click(screen.getByTestId("open-audition-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("audition-banner")).toBeInTheDocument();
      expect(screen.getByTestId("audition-status")).toHaveTextContent("STAGED");
    });

    // 2. Open TransitionRecipePopover and inspect Dual-Mode Key Lock comparison & bar controls
    await user.click(screen.getByTestId("audition-tune-btn"));
    expect(screen.getByTestId("recipe-popover")).toBeInTheDocument();
    expect(screen.getByTestId("recipe-keylock-on")).toBeInTheDocument();
    expect(screen.getByTestId("recipe-keylock-off")).toBeInTheDocument();

    // Switch Blend Length to 32 bars
    await user.click(screen.getByTestId("recipe-blend-bars-32"));
    await waitFor(() => {
      expect(screen.getByTestId("recipe-blend-bars-32")).toHaveClass("active-cyan");
    });

    // Disable Bass Swap -> triggers e002_sub_bass_overlap lint -> 1-click [Auto-Fix] repairs it
    const bassOffBtn = screen.getAllByRole("button", { name: "Off" })[0];
    expect(bassOffBtn).toBeDefined();
    if (bassOffBtn !== undefined) {
      await user.click(bassOffBtn);
    }
    await waitFor(() => {
      expect(screen.getByTestId("lint-autofix-e002_sub_bass_overlap")).toBeInTheDocument();
    });
    await user.click(screen.getByTestId("lint-autofix-e002_sub_bass_overlap"));
    await waitFor(() => {
      expect(screen.getByTestId("recipe-lints-clean")).toBeInTheDocument();
    });

    // Ensure Outro Loop is enabled (8 bars) so Bake Cues triggers a real Active Loop conflict card
    await user.click(screen.getByTestId("recipe-outro-loop-8"));

    // 3. Play Audition Blend, jump Deck A to mix-out so automation ramps engage, and verify manual Take Over
    await user.click(screen.getByTestId("audition-play-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("audition-status")).toHaveTextContent("PLAYING");
    });

    // Advance Deck A past pre-roll into the blend window so ramps are active immediately
    const snapBefore = await client.getTelemetrySnapshot();
    const nextFrame = snapBefore.deckA.nextScheduledFrame;
    if (nextFrame !== null) {
      await client.deckSeek("A", nextFrame + 22_050);
    }

    // Wait for live 280B telemetry ramp to animate Deck B fader
    await waitFor(
      async () => {
        const snap = await client.getTelemetrySnapshot();
        expect(snap.activeAutomationGroup).toBeGreaterThan(0);
      },
      { timeout: 2000 },
    );

    // Manual pointer Take Over on Deck B channel fader
    const faderB = screen.getByTestId("mixer-fader-b");
    fireEvent.pointerDown(faderB);
    fireEvent.change(faderB, { target: { value: "0.72" } });
    fireEvent.pointerUp(faderB);

    await waitFor(() => {
      expect(faderSpy).toHaveBeenCalledWith("B", 0.72);
      expect(screen.getByTestId("mixer-wrap-fader-b")).toHaveAttribute("data-automated", "false");
    });

    // 4. Esc aborts active automation; Cmd+Z undoes last automation
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(abortSpy).toHaveBeenCalled();
      expect(screen.getByTestId("audition-status")).toHaveTextContent("ABORTED");
    });

    fireEvent.keyDown(window, { key: "z", metaKey: true });
    await waitFor(() => {
      expect(undoSpy).toHaveBeenCalled();
    });

    // 5. Open Bake Cues for CDJ modal and resolve Active Loop conflict
    await user.click(screen.getByTestId("audition-bake-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("bake-cues-modal")).toBeInTheDocument();
      expect(screen.getAllByTestId("bake-conflict-card").length).toBeGreaterThan(0);
    });

    // Select Downgrade to Memory Loop on Active Loop collision & Confirm Bake
    await user.click(screen.getByTestId("bake-res-outro_active_loop-downgrade_to_memory_loop"));
    await user.click(screen.getByTestId("confirm-bake-btn"));

    await waitFor(() => {
      expect(confirmBakeSpy).toHaveBeenCalled();
      expect(screen.getByTestId("bake-complete-banner")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: "Done" }));
    expect(screen.queryByTestId("bake-cues-modal")).not.toBeInTheDocument();

    // 6. Exit & Restore closes audition sandbox cleanly
    await user.click(screen.getByTestId("audition-exit-btn"));
    await waitFor(() => {
      expect(screen.queryByTestId("audition-banner")).not.toBeInTheDocument();
    });
  });
});
