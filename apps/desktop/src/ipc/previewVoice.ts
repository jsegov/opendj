import type {
  AiTraceDetailDto,
  AiTraceSpanDto,
  AuditionSessionDto,
  BakeConflictSummaryDto,
  BakeCuesPreviewDto,
  DeckIdDto,
  PttDuckPolicyDto,
  SendVoiceTextTurnRequest,
  SetVoiceDuckPolicyRequest,
  SetVoiceModeRequest,
  SetVoiceReplyModeRequest,
  StartVoiceSessionRequest,
  UndoAutomationResultDto,
  VoiceHudEventDto,
  VoiceInputDeviceDto,
  VoiceModeDto,
  VoiceReplyModeDto,
  VoiceSessionStateDto,
  VoiceSessionStatsDto,
  VoiceStatusDto,
} from "../bindings";
import { redactSensitiveText } from "./previewSetIde";

interface PreviewVoiceHost {
  getActiveAuditionSession(): AuditionSessionDto | null;
  getActiveVoiceModel(): string;
  setMonitorDuckDb(duckDb: number): void;
  pausePlayingDecksForVoice(): DeckIdDto[];
  resumeDecksFromVoice(decks: readonly DeckIdDto[]): void;
  applyVoiceMixerRamp(commandText: string): Promise<{
    readonly summary: string;
    readonly args: Record<string, unknown>;
  }>;
  replayAuditionForVoice(preRollBars: number): Promise<{
    readonly session: AuditionSessionDto;
    readonly summary: string;
  }>;
  previewBakeCuesForVoice(): Promise<{
    readonly preview: BakeCuesPreviewDto;
    readonly conflicts: BakeConflictSummaryDto[];
  }>;
  abortAutomation(groupId: number | null): Promise<number>;
  undoLastAutomation(): Promise<UndoAutomationResultDto>;
  suggestNextTracksForVoice(): {
    readonly summary: string;
    readonly suggestions: readonly string[];
  };
  getTelemetryContextSummary(): Record<string, unknown>;
  recordVoiceTrace(detail: AiTraceDetailDto): void;
}

const PREVIEW_INPUT_DEVICES: readonly VoiceInputDeviceDto[] = [
  {
    name: "MacBook Pro Microphone (Preview)",
    default_sample_rate_hz: 48_000,
    channels: 1,
    is_default: true,
  },
  {
    name: "Studio USB Audio Interface",
    default_sample_rate_hz: 48_000,
    channels: 2,
    is_default: false,
  },
];

const MIC_LEVEL_PATTERN: readonly number[] = [0.42, 0.58, 0.71, 0.49, 0.66, 0.37, 0.76, 0.54];
const SPEAKING_REPLY_MS = 380;

function parseRewindBars(text: string): number {
  const match = /\b(\d{1,2})\s*bars?\b/i.exec(text);
  if (match?.[1] !== undefined) {
    const parsed = Number.parseInt(match[1], 10);
    if (Number.isFinite(parsed)) {
      return Math.max(4, Math.min(32, parsed));
    }
  }
  return 4;
}

/**
 * Deterministic browser-preview & Playwright E2E implementation of Phase 3's
 * 8-state Gemini Live set-prep voice copilot, `NON_BLOCKING` tools, cue-bake
 * confirmation gate, live Spoken/SILENT zero-reconnect toggle, and SQLite V3
 * `source: "voice"` trace parity.
 */
export class PreviewVoiceEngine {
  private readonly host: PreviewVoiceHost;
  private readonly listeners = new Set<(event: VoiceHudEventDto) => void>();

  private running = false;
  private state: VoiceSessionStateDto = "idle";
  private mode: VoiceModeDto = "ptt";
  private duckPolicy: PttDuckPolicyDto = "duck_15db";
  private replyMode: VoiceReplyModeDto = "spoken";
  private model = "gemini-live-1";
  private inputDeviceName: string | null = null;
  private planId: string | null = null;
  private micLevelRms = 0;
  private lastError: string | null = null;

  private readonly stats: VoiceSessionStatsDto = {
    connect_count: 0,
    go_away_reconnect_count: 0,
    idle_close_count: 0,
    audio_frames_sent: 0,
    preconnect_frames_flushed: 0,
    aux_frames_written: 0,
    silent_audio_chunks_dropped: 0,
    has_resumption_handle: false,
  };

  private micTimer: ReturnType<typeof setInterval> | null = null;
  private micStep = 0;
  private speakingTimer: ReturnType<typeof setTimeout> | null = null;
  private pausedDecks: DeckIdDto[] = [];
  private activeTraceId: string | null = null;
  private nextTraceSeq = 1;
  private nextCallSeq = 1;

  constructor(host: PreviewVoiceHost) {
    this.host = host;
    const configuredModel = host.getActiveVoiceModel().trim();
    if (configuredModel.length > 0) {
      this.model = configuredModel;
    }
  }

  private emit(event: VoiceHudEventDto): void {
    for (const listener of this.listeners) {
      listener(event);
    }
  }

  private transition(to: VoiceSessionStateDto, reason: string): void {
    const from = this.state;
    if (from === to) {
      return;
    }
    this.state = to;
    this.emit({ kind: "state_changed", from, to, reason });
  }

  private clearMicTimer(): void {
    if (this.micTimer !== null) {
      clearInterval(this.micTimer);
      this.micTimer = null;
    }
    if (this.micLevelRms !== 0) {
      this.micLevelRms = 0;
      this.emit({ kind: "mic_level", rms: 0 });
    }
  }

  private clearSpeakingTimer(): void {
    if (this.speakingTimer !== null) {
      clearTimeout(this.speakingTimer);
      this.speakingTimer = null;
    }
  }

  private applyDuckingOnListen(): void {
    if (this.duckPolicy === "duck_15db") {
      this.host.setMonitorDuckDb(-15);
    } else if (this.duckPolicy === "pause_decks") {
      this.host.setMonitorDuckDb(0);
      this.pausedDecks = this.host.pausePlayingDecksForVoice();
    } else {
      this.host.setMonitorDuckDb(0);
    }
  }

  private restoreDuckingAfterListen(): void {
    this.host.setMonitorDuckDb(0);
    if (this.pausedDecks.length > 0) {
      const toResume = [...this.pausedDecks];
      this.pausedDecks = [];
      this.host.resumeDecksFromVoice(toResume);
    }
  }

  onVoiceHudEvent(handler: (event: VoiceHudEventDto) => void): () => void {
    this.listeners.add(handler);
    return () => {
      this.listeners.delete(handler);
    };
  }

  getVoiceStatus(): VoiceStatusDto {
    return {
      running: this.running,
      state: this.state,
      mode: this.mode,
      duck_policy: this.duckPolicy,
      reply_mode: this.replyMode,
      model: this.model,
      api_key_configured: true,
      input_device_name: this.inputDeviceName,
      available_input_devices: PREVIEW_INPUT_DEVICES.map((d) => ({ ...d })),
      loopback_ready: true,
      aux_monitor_ready: true,
      mic_level_rms: this.micLevelRms,
      stats: { ...this.stats },
      last_error: this.lastError,
    };
  }

  startVoiceSession(request: StartVoiceSessionRequest): Promise<VoiceStatusDto> {
    this.clearMicTimer();
    this.clearSpeakingTimer();
    this.restoreDuckingAfterListen();

    if (request.mode !== null) {
      this.mode = request.mode;
    }
    if (request.duck_policy !== null) {
      this.duckPolicy = request.duck_policy;
    }
    if (request.reply_mode !== null) {
      this.replyMode = request.reply_mode;
    }
    const candidateModel = request.model?.trim() ?? this.host.getActiveVoiceModel().trim();
    if (candidateModel.length > 0) {
      this.model = candidateModel;
    }
    if (request.input_device_name !== null) {
      const trimmed = request.input_device_name.trim();
      this.inputDeviceName = trimmed.length > 0 ? trimmed : null;
    }
    if (request.plan_id !== null) {
      const trimmed = request.plan_id.trim();
      this.planId = trimmed.length > 0 ? trimmed : null;
    }

    this.running = true;
    this.lastError = null;
    this.stats.connect_count += 1;
    this.stats.has_resumption_handle = true;

    // Exercise the canonical 8-state startup sequence deterministically:
    // idle -> connecting -> setup_pending -> ready
    this.transition("connecting", "session_start");
    this.transition("setup_pending", "ws_open");
    this.transition("ready", "setup_complete");

    return Promise.resolve(this.getVoiceStatus());
  }

  stopVoiceSession(): Promise<VoiceStatusDto> {
    this.clearMicTimer();
    this.clearSpeakingTimer();
    this.restoreDuckingAfterListen();
    this.running = false;
    this.activeTraceId = null;
    this.transition("idle", "session_stopped");
    return Promise.resolve(this.getVoiceStatus());
  }

  voicePttDown(): Promise<void> {
    if (!this.running) {
      return Promise.reject(
        new Error("voice session is not running; call start_voice_session first"),
      );
    }

    if (this.state === "speaking") {
      this.clearSpeakingTimer();
      this.emit({ kind: "barge_in", trace_id: this.activeTraceId });
      this.transition("listening", "ptt_barge_in");
    } else if (this.state !== "listening") {
      this.transition("listening", "ptt_down");
    }

    this.applyDuckingOnListen();

    // Emit immediate deterministic mic level + periodic RMS meter ticks while held
    this.micStep = 0;
    this.micLevelRms = MIC_LEVEL_PATTERN[0] ?? 0.42;
    this.stats.audio_frames_sent += 1;
    this.emit({ kind: "mic_level", rms: this.micLevelRms });

    if (this.micTimer === null) {
      this.micTimer = setInterval(() => {
        if (!this.running || this.state !== "listening") {
          this.clearMicTimer();
          return;
        }
        this.micStep = (this.micStep + 1) % MIC_LEVEL_PATTERN.length;
        this.micLevelRms = MIC_LEVEL_PATTERN[this.micStep] ?? 0.45;
        this.stats.audio_frames_sent += 1;
        this.emit({ kind: "mic_level", rms: this.micLevelRms });
      }, 65);
    }

    return Promise.resolve();
  }

  async voicePttUp(): Promise<void> {
    if (!this.running) {
      throw new Error("voice session is not running; call start_voice_session first");
    }
    this.clearMicTimer();
    this.restoreDuckingAfterListen();

    if (this.state !== "listening") {
      return;
    }

    const synthesizedPrompt =
      this.host.getActiveAuditionSession() !== null
        ? "Rewind audition blend 4 bars and replay"
        : "Ramp Deck B bass EQ in smoothly over 8 bars";

    await this.executeTurn(synthesizedPrompt, "ptt_up");
  }

  setVoiceMode(request: SetVoiceModeRequest): Promise<VoiceStatusDto> {
    this.mode = request.mode;
    this.emit({ kind: "mode_changed", mode: this.mode });
    return Promise.resolve(this.getVoiceStatus());
  }

  setVoiceDuckPolicy(request: SetVoiceDuckPolicyRequest): Promise<VoiceStatusDto> {
    this.duckPolicy = request.duck_policy;
    if (this.state === "listening") {
      this.restoreDuckingAfterListen();
      this.applyDuckingOnListen();
    }
    this.emit({ kind: "duck_policy_changed", duck_policy: this.duckPolicy });
    return Promise.resolve(this.getVoiceStatus());
  }

  setVoiceReplyMode(request: SetVoiceReplyModeRequest): Promise<VoiceStatusDto> {
    // Live Spoken <-> SILENT toggle with ZERO WebSocket reconnect (`connect_count` unchanged!)
    this.replyMode = request.reply_mode;
    this.emit({ kind: "reply_mode_changed", reply_mode: this.replyMode });
    if (this.replyMode === "silent_visual" && this.state === "speaking") {
      this.clearSpeakingTimer();
      this.transition("ready", "reply_mode_silent");
    }
    return Promise.resolve(this.getVoiceStatus());
  }

  async sendVoiceTextTurn(request: SendVoiceTextTurnRequest): Promise<void> {
    const trimmed = request.text.trim();
    if (trimmed.length === 0) {
      throw new Error("voice text turn must not be empty");
    }
    if (!this.running) {
      throw new Error("voice session is not running; call start_voice_session first");
    }
    if (this.state === "speaking") {
      this.clearSpeakingTimer();
      this.emit({ kind: "barge_in", trace_id: this.activeTraceId });
    }
    this.clearMicTimer();
    this.restoreDuckingAfterListen();

    await this.executeTurn(trimmed, "text_turn");
  }

  private async executeTurn(rawInput: string, reason: string): Promise<void> {
    const startedAt = Date.now();
    const traceId = `trace-voice-${String(this.nextTraceSeq++).padStart(4, "0")}`;
    const callId = `call-voice-${String(this.nextCallSeq++)}`;
    this.activeTraceId = traceId;

    const cleanInput = redactSensitiveText(rawInput);
    const lower = cleanInput.toLowerCase();

    this.transition("processing", reason);
    this.emit({
      kind: "input_transcript",
      trace_id: traceId,
      text: cleanInput,
      finished: true,
    });

    let toolName = "schedule_mixer_ramps";
    let toolArgs: Record<string, unknown> = {};
    let toolSummary = "";
    let replyText = "";
    let toolOk = true;

    try {
      if (/\b(abort|cancel|stop\s+automation)\b/.test(lower)) {
        toolName = "abort_pending_automation";
        toolArgs = { preserve_monitor_duck: true };
        const cancelled = await this.host.abortAutomation(null);
        toolSummary = `Aborted ${String(cancelled)} pending automation action(s); monitor duck preserved`;
        replyText =
          cancelled > 0
            ? `Aborted ${String(cancelled)} active automation ramp(s) while keeping monitor ducking intact.`
            : "No active automation ramps were running; mixer is clear.";
        this.emit({
          kind: "tool_called",
          trace_id: traceId,
          call_id: callId,
          name: toolName,
          ok: true,
          summary: toolSummary,
        });
      } else if (/\bundo\b/.test(lower)) {
        toolName = "undo_last_action";
        toolArgs = { playhead_mode: "restore_if_stopped" };
        const undone = await this.host.undoLastAutomation();
        toolSummary = undone.undone
          ? `Undid ${undone.label ?? "last automation"} (${String(undone.remaining_depth)} left)`
          : "Automation undo stack is empty";
        replyText = undone.undone
          ? `Rolled back ${undone.label ?? "the last automation group"} cleanly.`
          : "There is no prior automation action to undo.";
        this.emit({
          kind: "tool_called",
          trace_id: traceId,
          call_id: callId,
          name: toolName,
          ok: true,
          summary: toolSummary,
        });
      } else if (/\b(bake|cue|cues|save)\b/.test(lower)) {
        toolName = "save_blend_and_bake_cues";
        toolArgs = { hardware_profile: "cdj3000", overwrite_without_confirm: false };
        const { preview, conflicts } = await this.host.previewBakeCuesForVoice();
        toolSummary =
          conflicts.length > 0
            ? `Paused bake (${String(conflicts.length)} CDJ cue conflict(s)) — confirmation required`
            : `Prepared ${String(preview.total_adding)} CDJ cue(s) for confirmation`;
        replyText =
          conflicts.length > 0
            ? `Detected ${String(conflicts.length)} CDJ hardware cue collision(s). Opened Bake Cues confirmation modal with zero silent overwrites.`
            : `Ready to bake ${String(preview.total_adding)} CDJ cue(s). Review and confirm in Bake Cues modal.`;
        this.emit({
          kind: "tool_called",
          trace_id: traceId,
          call_id: callId,
          name: toolName,
          ok: true,
          summary: toolSummary,
        });
        this.emit({
          kind: "bake_confirmation_required",
          trace_id: traceId,
          preview_id: preview.preview_id,
          preview,
          conflicts,
          summary: toolSummary,
        });
      } else if (/\b(replay|rewind)\b/.test(lower)) {
        toolName = "replay_audition_blend";
        const preRollBars = parseRewindBars(cleanInput);
        toolArgs = { pre_roll_bars: preRollBars };
        const replayed = await this.host.replayAuditionForVoice(preRollBars);
        toolSummary = replayed.summary;
        replyText = `Rewound the audition blend ${String(preRollBars)} bars and re-armed ghost curves.`;
        this.emit({
          kind: "tool_called",
          trace_id: traceId,
          call_id: callId,
          name: toolName,
          ok: true,
          summary: toolSummary,
        });
      } else if (/\b(suggest|next|pivot)\b/.test(lower)) {
        toolName = "suggest_next_tracks";
        toolArgs = { lanes: ["maintain", "pivot_techno_peak"], top_n: 3 };
        const res = this.host.suggestNextTracksForVoice();
        toolSummary = res.summary;
        replyText = res.summary;
        this.emit({
          kind: "tool_called",
          trace_id: traceId,
          call_id: callId,
          name: toolName,
          ok: true,
          summary: toolSummary,
        });
      } else {
        toolName = "schedule_mixer_ramps";
        const ramped = await this.host.applyVoiceMixerRamp(cleanInput);
        toolArgs = ramped.args;
        toolSummary = ramped.summary;
        replyText = ramped.summary;
        this.emit({
          kind: "tool_called",
          trace_id: traceId,
          call_id: callId,
          name: toolName,
          ok: true,
          summary: toolSummary,
        });
      }
    } catch (err: unknown) {
      toolOk = false;
      const errMsg = redactSensitiveText(err instanceof Error ? err.message : String(err));
      toolSummary = errMsg;
      replyText = `Unable to complete voice command: ${errMsg}`;
      this.lastError = errMsg;
      this.emit({
        kind: "tool_called",
        trace_id: traceId,
        call_id: callId,
        name: toolName,
        ok: false,
        summary: errMsg,
      });
      this.emit({ kind: "error", message: errMsg });
    }

    const cleanReply = redactSensitiveText(replyText);
    const endedAt = Math.max(startedAt + 42, Date.now());
    const latencyMs = endedAt - startedAt;

    this.emit({
      kind: "output_transcript",
      trace_id: traceId,
      text: cleanReply,
      finished: true,
    });

    // Record unified SQLite V3 / OpenTelemetry GenAI (`gen_ai.*`) voice trace (ZERO raw PCM, ZERO secrets)
    const rootSpanId = `${traceId}-root`;
    const toolSpanId = `${traceId}-tool-1`;
    const telemetryCtx = this.host.getTelemetryContextSummary();
    const spans: AiTraceSpanDto[] = [
      {
        span_id: rootSpanId,
        trace_id: traceId,
        parent_span_id: null,
        span_kind: "voice_turn",
        name: "gemini_live_voice_turn",
        status: toolOk ? "ok" : "error",
        attributes_json: JSON.stringify({
          "gen_ai.system": "gemini",
          "gen_ai.operation.name": "bidi_generate_content",
          "gen_ai.request.model": this.model,
          "opendj.voice.mode": this.mode,
          "opendj.voice.duck_policy": this.duckPolicy,
          "opendj.voice.reply_mode": this.replyMode,
          "opendj.voice.audio_captured": false,
        }),
        input_json: redactSensitiveText(
          JSON.stringify({
            transcript: cleanInput,
            telemetry_context: telemetryCtx,
          }),
        ),
        output_json: redactSensitiveText(
          JSON.stringify({
            reply_transcript: cleanReply,
            reply_mode: this.replyMode,
          }),
        ),
        input_tokens: 265,
        output_tokens: 94,
        latency_ms: latencyMs,
        started_at: startedAt,
        ended_at: endedAt,
      },
      {
        span_id: toolSpanId,
        trace_id: traceId,
        parent_span_id: rootSpanId,
        span_kind: "tool_call",
        name: toolName,
        status: toolOk ? "ok" : "error",
        attributes_json: JSON.stringify({
          "gen_ai.tool.name": toolName,
          "gen_ai.tool.scheduling": "NON_BLOCKING",
          "gen_ai.tool.call.id": callId,
        }),
        input_json: redactSensitiveText(JSON.stringify(toolArgs)),
        output_json: redactSensitiveText(
          JSON.stringify({
            ok: toolOk,
            summary: toolSummary,
          }),
        ),
        input_tokens: 0,
        output_tokens: 0,
        latency_ms: Math.max(4, Math.round(latencyMs * 0.35)),
        started_at: startedAt + 8,
        ended_at: startedAt + 8 + Math.max(4, Math.round(latencyMs * 0.35)),
      },
    ];

    this.host.recordVoiceTrace({
      trace: {
        trace_id: traceId,
        source: "voice",
        plan_id: this.planId,
        turn_id: callId,
        provider: "gemini",
        model: this.model,
        status: toolOk ? "ok" : "error",
        prompt_summary: cleanInput,
        context_hash: "v3f190ac8844bc0211ef77a3c9102d45",
        input_tokens: 265,
        output_tokens: 94,
        cached_tokens: 0,
        latency_ms: latencyMs,
        lint_errors_before: 0,
        lint_errors_after: 0,
        error_message: toolOk ? null : toolSummary,
        started_at: startedAt,
        ended_at: endedAt,
        span_count: spans.length,
        feedback_count: 0,
        latest_rating: null,
      },
      spans,
      feedback: [],
    });

    this.emit({
      kind: "turn_completed",
      trace_id: traceId,
      status: toolOk ? "ok" : "error",
      latency_ms: latencyMs,
    });

    if (!this.running) {
      return;
    }

    if (this.replyMode === "spoken") {
      this.stats.aux_frames_written += 18_240;
      this.transition("speaking", "spoken_audio_reply");
      this.clearSpeakingTimer();
      this.speakingTimer = setTimeout(() => {
        this.speakingTimer = null;
        if (this.running && this.state === "speaking") {
          this.transition("ready", "reply_complete");
        }
      }, SPEAKING_REPLY_MS);
    } else {
      this.stats.silent_audio_chunks_dropped += 1;
      this.transition("ready", "silent_turn_complete");
    }
  }
}
