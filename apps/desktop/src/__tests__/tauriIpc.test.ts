import { clearMocks, mockIPC } from "@tauri-apps/api/mocks";
import { afterEach, describe, expect, it } from "vitest";
import { encodeOdjwFrame } from "../ipc/binary";
import { createOpenDjClient, isTauriRuntime } from "../ipc/client";

describe("Tauri v2 IPC client (@tauri-apps/api/mocks)", () => {
  afterEach(() => {
    clearMocks();
    Reflect.deleteProperty(window, "__TAURI_INTERNALS__");
  });

  it("routes typed commands, Phase-1 MIR/Audition/Bake commands, and raw ODJW frames through live Tauri IPC", async () => {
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
        case "mixer_set_filter":
        case "deck_sync_phase":
        case "exit_audition_blend":
          return null;
        case "get_track_mir":
          return {
            track_id: 1,
            has_mir: true,
            mir_version: 1,
            energy_overall: 74,
            energy_peak: 88,
            energy_1_10: 7,
            functional_role: "roller",
            subgenre_primary: "Techno",
            key_confidence_x1000: 910,
            tonal_strength_x1000: 700,
            phrase_confidence_x1000: 520,
            bar_one_verified: false,
            needs_bar_one_check: true,
            vocal_ratio: 0.1,
            vocal_class: "chops",
            vocal_source: "onnx_svd",
            groove_swing_x1000: 500,
            breakdown_depth_db_x100: 750,
            intro_mix_start_bar: 0,
            intro_mix_bars: 16,
            intro_atonal: false,
            outro_mix_start_bar: 64,
            outro_mix_bars: 16,
            outro_atonal: true,
            has_clap_embedding: false,
            phrases: [],
            vocal_spans: [],
          };
        case "abort_automation":
          return 3;
        case "undo_last_automation":
          return { undone: true, label: "Audition bass_swap", remaining_depth: 0 };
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

    const loaded = await client.loadDeck("A", 1);
    expect(loaded.deck).toBe("A");

    await client.deckPlayPause("A");
    await client.deckTriggerHotCue("A", 0);
    await client.mixerSetFilter("A", 0.45);
    await client.deckSyncPhase("B");

    const mir = await client.getTrackMir(1);
    expect(mir.needs_bar_one_check).toBe(true);
    expect(mir.phrase_confidence_x1000).toBe(520);

    expect(await client.abortAutomation(null)).toBe(3);
    const undone = await client.undoLastAutomation();
    expect(undone.undone).toBe(true);
    await client.exitAuditionBlend(true);

    const vols = await client.listMountedVolumes();
    expect(vols).toHaveLength(1);

    expect(calledCommands).toEqual([
      "list_tracks",
      "get_track_waveforms",
      "load_deck",
      "deck_play_pause",
      "deck_trigger_hot_cue",
      "mixer_set_filter",
      "deck_sync_phase",
      "get_track_mir",
      "abort_automation",
      "undo_last_automation",
      "exit_audition_blend",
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

  it("routes all Phase-2 Set IDE, Vibe-Pivot, Bridge, AI Settings, CLAP & Rig Trace commands over live Tauri IPC", async () => {
    const called: string[] = [];

    mockIPC((cmd) => {
      called.push(cmd);
      switch (cmd) {
        case "list_style_profiles":
          return [];
        case "list_set_plans":
          return [];
        case "delete_set_plan":
        case "cancel_set_ide_turn":
          return true;
        case "get_ai_settings":
        case "update_ai_settings":
        case "delete_ai_api_key":
          return {
            provider: "gemini",
            primary_model: "gemini-4-neon",
            primary_thinking_level: "medium",
            fast_model: "gemini-helium",
            fast_thinking_level: "low",
            voice_model: "gemini-live-1",
            base_url: null,
            enable_context_cache: true,
            otlp_endpoint: null,
            configured_providers: ["gemini"],
          };
        case "get_embedding_status":
        case "trigger_embedding_backfill":
          return {
            model_id: "laion_clap_music_v1",
            models_installed: true,
            embedded_tracks: 10,
            total_tracks: 10,
            running: false,
            priority_playlist_id: null,
            last_error: null,
          };
        case "list_ai_traces":
          return [];
        case "export_trace_eval_case":
          return {
            trace_id: "t-1",
            jsonl_line: '{"trace_id":"t-1"}',
            saved_path: null,
          };
        default:
          throw new Error(`Unexpected Phase-2 command: ${cmd}`);
      }
    });

    const client = createOpenDjClient();
    expect(client.isNativeTauri).toBe(true);

    expect(await client.listStyleProfiles()).toEqual([]);
    expect(await client.listSetPlans()).toEqual([]);
    expect(await client.deleteSetPlan("p1")).toBe(true);
    expect(await client.cancelSetIdeTurn({ turn_id: null })).toBe(true);
    expect((await client.getAiSettings()).configured_providers).toEqual(["gemini"]);
    await client.updateAiSettings({
      provider: "gemini",
      primary_model: null,
      primary_thinking_level: "medium",
      fast_model: null,
      fast_thinking_level: "low",
      voice_model: null,
      base_url: null,
      clear_base_url: null,
      enable_context_cache: true,
      otlp_endpoint: null,
      clear_otlp_endpoint: null,
      api_key: null,
    });
    await client.deleteAiApiKey("gemini");
    expect((await client.getEmbeddingStatus()).models_installed).toBe(true);
    await client.triggerEmbeddingBackfill(null);
    expect(
      await client.listAiTraces({
        source: null,
        plan_id: null,
        provider: null,
        status: null,
        limit: 10,
        offset: 0,
      }),
    ).toEqual([]);
    expect(
      (await client.exportTraceEvalCase({ trace_id: "t-1", save_to_path: null })).trace_id,
    ).toBe("t-1");

    expect(called).toEqual([
      "list_style_profiles",
      "list_set_plans",
      "delete_set_plan",
      "cancel_set_ide_turn",
      "get_ai_settings",
      "update_ai_settings",
      "delete_ai_api_key",
      "get_embedding_status",
      "trigger_embedding_backfill",
      "list_ai_traces",
      "export_trace_eval_case",
    ]);
  });

  it("routes all 9 Phase-3 Voice Copilot commands cleanly over live Tauri IPC", async () => {
    const called: string[] = [];

    const mockStatus = {
      running: true,
      state: "ready",
      mode: "ptt",
      duck_policy: "duck_15db",
      reply_mode: "spoken",
      model: "gemini-live-1",
      api_key_configured: true,
      input_device_name: null,
      available_input_devices: [],
      loopback_ready: true,
      aux_monitor_ready: true,
      mic_level_rms: 0,
      stats: {
        connect_count: 1,
        go_away_reconnect_count: 0,
        idle_close_count: 0,
        audio_frames_sent: 0,
        preconnect_frames_flushed: 0,
        aux_frames_written: 0,
        silent_audio_chunks_dropped: 0,
        has_resumption_handle: true,
      },
      last_error: null,
    };

    mockIPC((cmd) => {
      called.push(cmd);
      switch (cmd) {
        case "get_voice_status":
        case "start_voice_session":
        case "stop_voice_session":
        case "set_voice_mode":
        case "set_voice_duck_policy":
        case "set_voice_reply_mode":
          return mockStatus;
        case "voice_ptt_down":
        case "voice_ptt_up":
        case "send_voice_text_turn":
          return null;
        default:
          throw new Error(`Unexpected Phase-3 command: ${cmd}`);
      }
    });

    const client = createOpenDjClient();
    expect(client.isNativeTauri).toBe(true);

    expect((await client.getVoiceStatus()).model).toBe("gemini-live-1");
    await client.startVoiceSession({
      mode: "ptt",
      duck_policy: "duck_15db",
      reply_mode: "spoken",
      model: null,
      input_device_name: null,
      plan_id: null,
    });
    await client.voicePttDown();
    await client.voicePttUp();
    await client.setVoiceMode({ mode: "hands_free" });
    await client.setVoiceDuckPolicy({ duck_policy: "off_headphones" });
    await client.setVoiceReplyMode({ reply_mode: "silent_visual" });
    await client.sendVoiceTextTurn({ text: "Replay audition blend 4 bars" });
    await client.stopVoiceSession();

    expect(called).toEqual([
      "get_voice_status",
      "start_voice_session",
      "voice_ptt_down",
      "voice_ptt_up",
      "set_voice_mode",
      "set_voice_duck_policy",
      "set_voice_reply_mode",
      "send_voice_text_turn",
      "stop_voice_session",
    ]);
  });
});
