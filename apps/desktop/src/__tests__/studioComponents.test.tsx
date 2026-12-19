import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { PreviewBackendAdapter } from "../ipc/previewAdapter";

describe("OpenDJ Pro Desktop Studio UI", () => {
  it("virtualizes 1,250 library tracks, supports instant FTS5 search, key toggle, and loading decks", async () => {
    const client = new PreviewBackendAdapter();
    const loadSpy = vi.spyOn(client, "loadDeck");
    const user = userEvent.setup();

    render(<App client={client} />);

    // Wait for initial 1,250 tracks to load
    await waitFor(
      () => {
        expect(screen.getByTestId("library-track-count")).toHaveTextContent("1,250 tracks");
      },
      { timeout: 5000 },
    );

    // Virtualization check: DOM renders far fewer than 1,250 rows
    const renderedRows = screen.getAllByTestId("library-row");
    expect(renderedRows.length).toBeGreaterThan(5);
    expect(renderedRows.length).toBeLessThan(80);

    // Toggle Key Notation from Camelot -> OpenKey
    await user.click(screen.getByRole("button", { name: "OpenKey" }));
    expect(screen.getByRole("button", { name: "OpenKey" })).toHaveClass("active");

    // Instant debounced FTS5 search narrows the collection
    const searchInput = screen.getByLabelText("Search library tracks");
    fireEvent.change(searchInput, { target: { value: "Amelie Lens" } });

    await waitFor(
      () => {
        expect(screen.getByTestId("library-track-count")).not.toHaveTextContent("1,250 tracks");
      },
      { timeout: 5000 },
    );

    // Click Load B on first filtered row
    const loadBButtons = screen.getAllByRole("button", { name: /to Deck B$/i });
    const firstLoadB = loadBButtons[0];
    expect(firstLoadB).toBeDefined();
    if (firstLoadB !== undefined) {
      await user.click(firstLoadB);
    }

    await waitFor(
      () => {
        expect(loadSpy).toHaveBeenCalledWith("B", expect.any(Number));
      },
      { timeout: 5000 },
    );
  });

  it("drives Deck transport, Hot Cues A–H, Beat Loop, and Cue/Beatgrid Inspector edits", async () => {
    const client = new PreviewBackendAdapter();
    const playSpy = vi.spyOn(client, "deckPlayPause");
    const hotCueSpy = vi.spyOn(client, "deckTriggerHotCue");
    const beatGridSpy = vi.spyOn(client, "updateBeatGrid");
    const upsertCueSpy = vi.spyOn(client, "upsertCue");
    const user = userEvent.setup();

    render(<App client={client} />);

    await waitFor(() => {
      expect(screen.getByTestId("deck-a-bpm")).not.toHaveTextContent("---.--");
    });

    // Play/Pause on Deck A
    await user.click(screen.getByTestId("deck-a-play"));
    expect(playSpy).toHaveBeenCalledWith("A");

    // Hot Cue Pad A trigger
    await user.click(screen.getByTestId("deck-a-hotcue-A"));
    expect(hotCueSpy).toHaveBeenCalledWith("A", 0);

    // Beatgrid Inspector: Nudge +10ms and Double BPM
    await user.click(screen.getByRole("button", { name: "+10ms" }));
    expect(beatGridSpy).toHaveBeenCalledWith(expect.any(Number), {
      op: "nudge_ms",
      delta_ms: 10,
    });

    await user.click(screen.getByRole("button", { name: "×2 BPM" }));
    expect(beatGridSpy).toHaveBeenCalledWith(expect.any(Number), { op: "double_bpm" });

    // Add Active Loop via Cue Inspector
    await user.click(screen.getByRole("button", { name: "+ActLoop" }));
    await waitFor(() => {
      expect(upsertCueSpy).toHaveBeenCalledWith(
        expect.any(Number),
        expect.objectContaining({
          slot: { kind: "memory" },
          is_active_loop: true,
        }),
      );
    });

    // Keyboard shortcut: 'w' toggles Deck B Play/Pause
    fireEvent.keyDown(window, { key: "w" });
    expect(playSpy).toHaveBeenCalledWith("B");
  });

  it("displays >1,000-track playlist split warnings and streams phased USB export progress", async () => {
    const client = new PreviewBackendAdapter();
    const user = userEvent.setup();

    render(<App client={client} />);

    await waitFor(() => {
      expect(screen.getByTestId("library-track-count")).toHaveTextContent("1,250 tracks");
    });

    // Open USB Sync Manager modal
    await user.click(screen.getByTestId("open-sync-btn"));
    expect(screen.getByTestId("sync-manager-modal")).toBeInTheDocument();

    // Mounted external volume cards render with export.pdb & opendsync.manifest indicators
    await waitFor(() => {
      expect(screen.getByTestId("volume-card-PIONEER_USB_128G")).toBeInTheDocument();
      expect(screen.getByTestId("volume-card-OPENDJ_SSD_1TB")).toBeInTheDocument();
    });

    // >1,000-track playlist auto-split warning banner must appear for Festival Vault (1,250)
    await waitFor(() => {
      const warning = screen.getByTestId("playlist-split-warning");
      expect(warning).toHaveTextContent("Festival Vault (1,250)");
      expect(warning).toHaveTextContent("Part 1");
      expect(warning).toHaveTextContent("Part 2");
    });

    // Execute USB export and verify live phased progress + MB/s throughput + completion summary
    await user.click(screen.getByTestId("start-usb-export-btn"));

    await waitFor(
      () => {
        expect(screen.getByTestId("usb-export-complete")).toBeInTheDocument();
      },
      { timeout: 5000 },
    );
    expect(screen.getByTestId("export-throughput")).toHaveTextContent(/MB\/s/);
  });

  it("runs Folder Import analysis progress and rekordbox.xml migration cleanly", async () => {
    const client = new PreviewBackendAdapter();
    const user = userEvent.setup();

    render(<App client={client} />);
    await user.click(screen.getByTestId("open-import-btn"));
    expect(screen.getByTestId("import-modal")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Scan & Analyze Folder" }));
    await waitFor(
      () => {
        expect(screen.getByTestId("analysis-progress-panel")).toHaveTextContent("COMPLETED");
      },
      { timeout: 5000 },
    );

    await user.click(screen.getByRole("button", { name: "rekordbox.xml Migration" }));
    await user.click(screen.getByRole("button", { name: "Import rekordbox.xml" }));
    await waitFor(() => {
      expect(screen.getByTestId("xml-import-summary")).toHaveTextContent("48");
    });
  });

  it("handles native OS file drag-and-drop overlay, multi-path import, and rekordbox.xml drops", async () => {
    const client = new PreviewBackendAdapter();
    const importPathsSpy = vi.spyOn(client, "importPaths");
    const importXmlSpy = vi.spyOn(client, "importRekordboxXml");

    render(<App client={client} />);

    await waitFor(() => {
      expect(screen.getByTestId("library-track-count")).toHaveTextContent("1,250 tracks");
    });

    // OS drag enter reveals drop-zone overlay
    client.simulateFileDrop({ type: "enter" });
    await waitFor(() => {
      expect(screen.getByTestId("file-drop-overlay")).toBeInTheDocument();
    });

    // Dropping mixed audio files + folder + rekordbox.xml dismisses overlay and runs both importers
    client.simulateFileDrop({
      type: "drop",
      paths: ["/Music/Track_A.mp3", "/Music/Crate_Folder", "/Music/rekordbox.xml"],
    });

    await waitFor(() => {
      expect(screen.queryByTestId("file-drop-overlay")).not.toBeInTheDocument();
    });

    await waitFor(() => {
      expect(importXmlSpy).toHaveBeenCalledWith("/Music/rekordbox.xml");
      expect(importPathsSpy).toHaveBeenCalledWith(
        ["/Music/Track_A.mp3", "/Music/Crate_Folder"],
        "normal",
      );
    });

    await waitFor(
      () => {
        expect(screen.getByTestId("status-toast")).toHaveTextContent(/Analyzed 4\/4 track/);
      },
      { timeout: 5000 },
    );
  });
});
