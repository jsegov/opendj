import { clearMocks, mockIPC } from "@tauri-apps/api/mocks";
import { afterEach, describe, expect, it } from "vitest";
import { encodeOdjwFrame } from "../ipc/binary";
import { createOpenDjClient, isTauriRuntime } from "../ipc/client";

describe("Tauri v2 IPC client (@tauri-apps/api/mocks)", () => {
  afterEach(() => {
    clearMocks();
    Reflect.deleteProperty(window, "__TAURI_INTERNALS__");
  });

  it("routes typed commands and raw ArrayBuffer ODJW frames through live Tauri IPC", async () => {
    const calledCommands: string[] = [];

    mockIPC((cmd, args) => {
      calledCommands.push(cmd);
      switch (cmd) {
        case "list_tracks":
          return {
            tracks: [],
            total_count: 0,
            offset: 0,
            limit: 50,
          };
        case "get_track_waveforms":
          return encodeOdjwFrame({
            sampleRateHz: 44_100,
            durationMs: 180_000,
            pwvc: [108, 100, 95],
            pwv7: new Uint8Array([100, 80, 60, 90, 70, 50]),
          });
        case "load_deck": {
          const payload = args as { deck: "A" | "B"; trackId: number };
          return {
            deck: payload.deck,
            track_id: payload.trackId,
            track_uuid: "00000000-0000-4000-8000-000000000001",
            duration_frames: 7_938_000,
            sample_rate_hz: 44_100,
            auto_cue_frame: 0,
            original_bpm_x100: 12_800,
          };
        }
        case "deck_play_pause":
        case "deck_trigger_hot_cue":
          return null;
        case "list_mounted_volumes":
          return [
            {
              name: "CLUB_USB",
              mount_path: "/Volumes/CLUB_USB",
              total_bytes: 64_000_000_000,
              free_bytes: 32_000_000_000,
              has_export_pdb: true,
              has_opendsync_manifest: true,
              manifest_track_count: 150,
            },
          ];
        default:
          throw new Error(`Unexpected command: ${cmd}`);
      }
    });

    expect(isTauriRuntime()).toBe(true);
    const client = createOpenDjClient();
    expect(client.isNativeTauri).toBe(true);

    const page = await client.listTracks({
      offset: 0,
      limit: 50,
      search: null,
      sort: [],
      genre: null,
      min_rating: null,
      min_bpm_x100: null,
      max_bpm_x100: null,
      key: null,
      only_unanalyzed: false,
    });
    expect(page.total_count).toBe(0);

    const wf = await client.getTrackWaveforms(1);
    expect(wf.pwvc).toEqual([108, 100, 95]);
    expect(wf.detailedColumns).toBe(2);
    expect(Array.from(wf.pwv7)).toEqual([100, 80, 60, 90, 70, 50]);

    const loaded = await client.loadDeck("A", 1);
    expect(loaded.deck).toBe("A");
    expect(loaded.original_bpm_x100).toBe(12_800);

    await client.deckPlayPause("A");
    await client.deckTriggerHotCue("A", 0);

    const vols = await client.listMountedVolumes();
    expect(vols).toHaveLength(1);
    expect(vols[0]?.name).toBe("CLUB_USB");

    expect(calledCommands).toEqual([
      "list_tracks",
      "get_track_waveforms",
      "load_deck",
      "deck_play_pause",
      "deck_trigger_hot_cue",
      "list_mounted_volumes",
    ]);
  });

  it("surfaces Rust command errors cleanly as rejected Promises", async () => {
    mockIPC((cmd) => {
      if (cmd === "get_track_detail") {
        return Promise.reject(new Error("track 999 not found"));
      }
      return null;
    });

    const client = createOpenDjClient();
    await expect(client.getTrackDetail(999)).rejects.toThrow(/track 999 not found/);
  });
});
