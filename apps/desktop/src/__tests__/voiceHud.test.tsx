import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { PreviewBackendAdapter } from "../ipc/previewAdapter";

describe("Phase 3 VoiceCopilotHud, Backquote PTT Guard, Live Toggles, Bake Confirmation Gate & Voice Trace Filter", () => {
  it("handles Backquote PTT hold/release with repeat suppression, window.blur release, strict input-focus guard, and live mode/reply/duck toggles with zero reconnect", async () => {
    const client = new PreviewBackendAdapter();
    const startSpy = vi.spyOn(client, "startVoiceSession");
    const pttDownSpy = vi.spyOn(client, "voicePttDown");
    const pttUpSpy = vi.spyOn(client, "voicePttUp");
    const modeSpy = vi.spyOn(client, "setVoiceMode");
    const replySpy = vi.spyOn(client, "setVoiceReplyMode");
    const duckSpy = vi.spyOn(client, "setVoiceDuckPolicy");
    const stopSpy = vi.spyOn(client, "stopVoiceSession");
    const user = userEvent.setup();

    render(<App client={client} />);

    await waitFor(() => {
      expect(screen.getByTestId("voice-copilot-hud")).toBeInTheDocument();
      expect(screen.getByTestId("voice-state-pill")).toHaveTextContent("IDLE");
    });

    // 1. Strict input-focus guard: Backquote inside library search <input> MUST be ignored
    const searchInput = screen.getByLabelText("Search library tracks");
    fireEvent.keyDown(searchInput, { code: "Backquote", key: "`" });
    fireEvent.keyUp(searchInput, { code: "Backquote", key: "`" });
    expect(startSpy).not.toHaveBeenCalled();
    expect(pttDownSpy).not.toHaveBeenCalled();

    // Also ignored inside duck policy <select>
    const duckSelect = screen.getByTestId("voice-duck-policy-select");
    fireEvent.keyDown(duckSelect, { code: "Backquote", key: "`" });
    expect(pttDownSpy).not.toHaveBeenCalled();

    // 2. Backquote outside inputs auto-starts session and suppresses keydown repeats
    fireEvent.keyDown(window, { code: "Backquote", key: "`", repeat: false });
    fireEvent.keyDown(window, { code: "Backquote", key: "`", repeat: true });
    fireEvent.keyDown(window, { code: "Backquote", key: "`", repeat: true });

    await waitFor(() => {
      expect(startSpy).toHaveBeenCalledTimes(1);
      expect(pttDownSpy).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId("voice-state-pill")).toHaveTextContent("LISTENING");
    });

    // Live mic VU meter should animate above 0 while listening
    expect(
      Number(screen.getByTestId("voice-mic-meter").getAttribute("aria-valuenow")),
    ).toBeGreaterThan(0);

    // Releasing Backquote triggers voicePttUp -> produces transcript, tool chip, and enters SPEAKING/READY
    fireEvent.keyUp(window, { code: "Backquote", key: "`" });

    await waitFor(() => {
      expect(pttUpSpy).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId("voice-tool-chips")).toBeInTheDocument();
    });

    const statusBeforeToggle = await client.getVoiceStatus();
    const connectCountBefore = statusBeforeToggle.stats.connect_count;
    expect(connectCountBefore).toBe(1);

    // 3. Live Spoken <-> SILENT toggle emits zero WebSocket reconnect (connect_count unchanged)
    await user.click(screen.getByTestId("voice-reply-silent"));
    await waitFor(() => {
      expect(replySpy).toHaveBeenCalledWith({ reply_mode: "silent_visual" });
      expect(screen.getByTestId("voice-reply-silent")).toHaveAttribute("aria-pressed", "true");
    });
    const statusAfterSilent = await client.getVoiceStatus();
    expect(statusAfterSilent.stats.connect_count).toBe(connectCountBefore);

    await user.click(screen.getByTestId("voice-reply-spoken"));
    await waitFor(() => {
      expect(replySpy).toHaveBeenCalledWith({ reply_mode: "spoken" });
      expect(screen.getByTestId("voice-reply-spoken")).toHaveAttribute("aria-pressed", "true");
    });
    expect((await client.getVoiceStatus()).stats.connect_count).toBe(connectCountBefore);

    // 4. PTT <-> Hands-Free toggle and Duck Policy selector
    await user.click(screen.getByTestId("voice-mode-hands-free"));
    await waitFor(() => {
      expect(modeSpy).toHaveBeenCalledWith({ mode: "hands_free" });
      expect(screen.getByTestId("voice-mode-hands-free")).toHaveAttribute("aria-pressed", "true");
    });

    await user.selectOptions(duckSelect, "pause_decks");
    await waitFor(() => {
      expect(duckSpy).toHaveBeenCalledWith({ duck_policy: "pause_decks" });
    });
    await user.selectOptions(duckSelect, "off_headphones");
    await waitFor(() => {
      expect(duckSpy).toHaveBeenCalledWith({ duck_policy: "off_headphones" });
    });

    // 5. Window blur releases an active Backquote PTT hold cleanly
    fireEvent.keyDown(window, { code: "Backquote", key: "`" });
    await waitFor(() => {
      expect(screen.getByTestId("voice-state-pill")).toHaveTextContent("LISTENING");
    });
    fireEvent.blur(window);
    await waitFor(() => {
      expect(pttUpSpy).toHaveBeenCalledTimes(2);
    });

    // 6. Stop voice session via power button returns cleanly to IDLE
    await user.click(screen.getByTestId("voice-power-btn"));
    await waitFor(() => {
      expect(stopSpy).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId("voice-state-pill")).toHaveTextContent("IDLE");
    });
  });

  it("opens BakeCuesModal on BakeConfirmationRequired with zero silent overwrites, syncs replay via SessionUpdated, and exposes Voice traces in TraceInspectorDrawer", async () => {
    const client = new PreviewBackendAdapter();
    const confirmBakeSpy = vi.spyOn(client, "confirmBakeCues");
    const user = userEvent.setup();

    render(<App client={client} />);

    // Wait for decks to bootstrap
    await waitFor(
      () => {
        expect(screen.getByTestId("open-audition-btn")).toBeEnabled();
      },
      { timeout: 5000 },
    );

    // 1. Send typed voice turn for blend replay -> syncs AuditionBanner via AuditionStateEvent::SessionUpdated
    await user.click(screen.getByTestId("voice-text-turn-toggle"));
    const cmdInput = screen.getByTestId("voice-text-turn-input");
    fireEvent.change(cmdInput, { target: { value: "Replay audition blend 4 bars" } });
    await user.click(screen.getByTestId("voice-text-turn-submit"));

    await waitFor(() => {
      expect(screen.getByTestId("voice-tool-chip-replay_audition_blend")).toBeInTheDocument();
      expect(screen.getByTestId("audition-banner")).toBeInTheDocument();
    });

    // 2. Send typed voice turn to bake cues -> emits BakeConfirmationRequired and opens BakeCuesModal cleanly
    const syntheticVoiceSecret = ["AIza", "Sy", "VoiceSecretShouldRedact99"].join("");
    await user.click(screen.getByTestId("voice-text-turn-toggle"));
    const bakeInput = screen.getByTestId("voice-text-turn-input");
    fireEvent.change(bakeInput, {
      target: { value: `Save blend and bake cues ${syntheticVoiceSecret}` },
    });
    await user.click(screen.getByTestId("voice-text-turn-submit"));

    await waitFor(() => {
      expect(screen.getByTestId("voice-tool-chip-save_blend_and_bake_cues")).toBeInTheDocument();
      expect(screen.getByTestId("bake-cues-modal")).toBeInTheDocument();
      expect(screen.getAllByTestId("bake-conflict-card").length).toBeGreaterThan(0);
    });

    // Zero silent overwrite before Confirm Bake!
    expect(confirmBakeSpy).not.toHaveBeenCalled();

    // Confirm Bake uses the exact preview_id emitted by BakeConfirmationRequired
    await user.click(screen.getByTestId("bake-res-outro_active_loop-downgrade_to_memory_loop"));
    await user.click(screen.getByTestId("confirm-bake-btn"));
    await waitFor(() => {
      expect(confirmBakeSpy).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId("bake-complete-banner")).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: "Done" }));

    // 3. Switch to Set IDE -> TraceInspectorDrawer -> click Voice filter pill
    await user.click(screen.getByTestId("mode-switch-set-ide"));
    await waitFor(() => {
      expect(screen.getByTestId("drawer-tab-traces")).toBeInTheDocument();
    });
    await user.click(screen.getByTestId("drawer-tab-traces"));

    const voiceFilterBtn = screen.getByTestId("trace-source-filter-voice");
    expect(voiceFilterBtn).toBeInTheDocument();
    await user.click(voiceFilterBtn);

    await waitFor(() => {
      expect(screen.getByTestId("trace-detail-panel")).toBeInTheDocument();
      expect(screen.getByTestId("trace-list")).toHaveTextContent("Voice");
      expect(screen.getByTestId("trace-list")).toHaveTextContent("gemini-live-1");
    });

    // Submit thumbs-up feedback & export JSONL eval case (verify zero secrets & zero raw PCM)
    await user.click(screen.getByTestId("feedback-thumbs-up"));
    await user.click(screen.getByTestId("feedback-tag-great_transition"));
    await user.click(screen.getByTestId("submit-feedback-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("feedback-history-list")).toHaveTextContent("great_transition");
    });

    await user.click(screen.getByTestId("export-eval-case-btn"));
    await waitFor(() => {
      const jsonl = screen.getByTestId("exported-jsonl-text").textContent;
      expect(jsonl).toContain('"source":"voice"');
      expect(jsonl).not.toContain(syntheticVoiceSecret);
      expect(jsonl).not.toContain("raw_pcm");
      expect(jsonl).not.toContain("audio/pcm");
    });
  });

  it("shows an inline CTA to open AiSettingsModal when startVoiceSession fails due to missing Gemini API key", async () => {
    const client = new PreviewBackendAdapter();
    vi.spyOn(client, "startVoiceSession").mockRejectedValueOnce(
      new Error("missing Gemini API key in credential store"),
    );
    const user = userEvent.setup();

    render(<App client={client} />);

    await waitFor(() => {
      expect(screen.getByTestId("voice-power-btn")).toBeInTheDocument();
    });

    await user.click(screen.getByTestId("voice-power-btn"));

    await waitFor(() => {
      expect(screen.getByTestId("voice-missing-key-cta")).toBeInTheDocument();
    });

    await user.click(screen.getByTestId("voice-open-ai-settings-btn"));
    await waitFor(() => {
      expect(screen.getByTestId("ai-settings-modal")).toBeInTheDocument();
    });
  });

  it("emits barge_in when PTT is pressed while SPEAKING and executes abort/undo/suggest voice turns", async () => {
    const client = new PreviewBackendAdapter();
    const events: string[] = [];
    const unsub = await client.onVoiceHudEvent((ev) => {
      events.push(ev.kind === "state_changed" ? `state:${ev.from}->${ev.to}` : ev.kind);
    });

    await client.startVoiceSession({
      mode: "ptt",
      duck_policy: "duck_15db",
      reply_mode: "spoken",
      model: null,
      input_device_name: null,
      plan_id: null,
    });

    // Send a ramp turn in spoken mode -> enters SPEAKING state
    await client.sendVoiceTextTurn({ text: "Ramp Deck B bass EQ over 8 bars" });
    expect((await client.getVoiceStatus()).state).toBe("speaking");

    // Pressing PTT while SPEAKING immediately emits barge_in and enters LISTENING
    await client.voicePttDown();
    expect(events).toContain("barge_in");
    expect((await client.getVoiceStatus()).state).toBe("listening");

    // Cleanly stop session
    await client.voicePttUp();
    await client.sendVoiceTextTurn({ text: "Suggest next harmonic tracks" });
    await client.sendVoiceTextTurn({ text: "Abort pending automation" });
    await client.sendVoiceTextTurn({ text: "Undo last automation" });
    await client.stopVoiceSession();
    unsub();

    expect(events).toContain("state:idle->connecting");
    expect(events).toContain("state:connecting->setup_pending");
    expect(events).toContain("state:setup_pending->ready");
    expect(events).toContain("mic_level");
    expect((await client.getVoiceStatus()).state).toBe("idle");
  });
});
