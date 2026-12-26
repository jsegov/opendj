//! Phase-3 set-prep Gemini Live voice copilot DTOs and typed [`VoiceHudEventDto`] Tauri events
//! annotated with `specta::Type` for zero-drift `apps/desktop/src/bindings.ts` generation.
//!
//! Every enum variant containing digits or acronyms carries an explicit `#[serde(rename = "...")]`
//! verified against generated `apps/desktop/src/bindings.ts` by `assert_serde_specta_enum_parity`.

use opendj_voice::{
    BakeConflictSummary, InputDeviceInfo, PttDuckPolicy, VoiceHudEvent, VoiceMode, VoiceReplyMode,
    VoiceSessionState, VoiceSessionStats,
};
use serde::{Deserialize, Serialize};
use specta::Type;
use tauri_specta::Event;

use crate::dto::{AiTraceStatusDto, BakeCuesPreviewDto};

// ============================================================================
// Canonical Voice Copilot Enums (Zero-Drift serde/specta parity)
// ============================================================================

/// Voice input activation mode for studio set-prep sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum VoiceModeDto {
    /// Push-To-Talk (`Backquote` default hotkey; zero conflict with DJ `Space/Q/W/1-8`).
    #[default]
    Ptt,
    /// Continuous headphones-mode listening gated by zero-ML bandpass RMS+ZCR VAD.
    HandsFree,
}

impl From<VoiceMode> for VoiceModeDto {
    fn from(value: VoiceMode) -> Self {
        match value {
            VoiceMode::Ptt => Self::Ptt,
            VoiceMode::HandsFree => Self::HandsFree,
        }
    }
}

impl From<VoiceModeDto> for VoiceMode {
    fn from(value: VoiceModeDto) -> Self {
        match value {
            VoiceModeDto::Ptt => Self::Ptt,
            VoiceModeDto::HandsFree => Self::HandsFree,
        }
    }
}

/// Studio monitor behavior applied while PTT is held down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum PttDuckPolicyDto {
    /// Smoothly attenuate master monitor output by `-15 dB` under `VOICE_DUCK_GROUP_ID`.
    #[default]
    #[serde(rename = "duck_15db")]
    Duck15db,
    /// Temporarily pause playing decks while speaking and resume them on PTT-up.
    PauseDecks,
    /// Headphones monitoring: no ducking, no pausing, and AEC3 cleanly bypassed.
    OffHeadphones,
}

impl From<PttDuckPolicy> for PttDuckPolicyDto {
    fn from(value: PttDuckPolicy) -> Self {
        match value {
            PttDuckPolicy::Duck15db => Self::Duck15db,
            PttDuckPolicy::PauseDecks => Self::PauseDecks,
            PttDuckPolicy::OffHeadphones => Self::OffHeadphones,
        }
    }
}

impl From<PttDuckPolicyDto> for PttDuckPolicy {
    fn from(value: PttDuckPolicyDto) -> Self {
        match value {
            PttDuckPolicyDto::Duck15db => Self::Duck15db,
            PttDuckPolicyDto::PauseDecks => Self::PauseDecks,
            PttDuckPolicyDto::OffHeadphones => Self::OffHeadphones,
        }
    }
}

/// Live-toggleable voice reply mode (switches immediately with ZERO WebSocket reconnect).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum VoiceReplyModeDto {
    /// Decode `24 kHz` Gemini Live audio replies into the engine's `AuxMonitorWriter`.
    #[default]
    Spoken,
    /// Send `scheduling: "SILENT"` on tool responses and drop incoming audio bytes for HUD-only feedback.
    SilentVisual,
}

impl From<VoiceReplyMode> for VoiceReplyModeDto {
    fn from(value: VoiceReplyMode) -> Self {
        match value {
            VoiceReplyMode::Spoken => Self::Spoken,
            VoiceReplyMode::SilentVisual => Self::SilentVisual,
        }
    }
}

impl From<VoiceReplyModeDto> for VoiceReplyMode {
    fn from(value: VoiceReplyModeDto) -> Self {
        match value {
            VoiceReplyModeDto::Spoken => Self::Spoken,
            VoiceReplyModeDto::SilentVisual => Self::SilentVisual,
        }
    }
}

/// Canonical 8-state lifecycle machine for a Gemini Live set-prep voice session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum VoiceSessionStateDto {
    /// Disconnected; microphone closed (macOS mic LED off). May retain a `resumption_handle`.
    #[default]
    Idle,
    /// Opening the `BidiGenerateContent` WebSocket (buffering PTT speech in the 2 s pre-connect ring).
    Connecting,
    /// WebSocket open; `BidiSetupMessage` sent and awaiting server `setupComplete`.
    SetupPending,
    /// Connected and idle; proactive `45 s` idle-close timer active.
    Ready,
    /// Streaming `20 ms` `16 kHz` PCM16LE audio to Gemini Live.
    Listening,
    /// `activityEnd` (or text turn) sent; awaiting model response or tool calls.
    Processing,
    /// Receiving Gemini Live audio reply (upsampling to `AuxMonitorWriter` in `Spoken` mode).
    Speaking,
    /// Recovering from `GoAway` or transport reset while preserving `resumption_handle`.
    Reconnecting,
}

impl From<VoiceSessionState> for VoiceSessionStateDto {
    fn from(value: VoiceSessionState) -> Self {
        match value {
            VoiceSessionState::Idle => Self::Idle,
            VoiceSessionState::Connecting => Self::Connecting,
            VoiceSessionState::SetupPending => Self::SetupPending,
            VoiceSessionState::Ready => Self::Ready,
            VoiceSessionState::Listening => Self::Listening,
            VoiceSessionState::Processing => Self::Processing,
            VoiceSessionState::Speaking => Self::Speaking,
            VoiceSessionState::Reconnecting => Self::Reconnecting,
        }
    }
}

// ============================================================================
// Device, Status, Stats & Command Request DTOs
// ============================================================================

/// Host audio input (microphone) device metadata reported in [`VoiceStatusDto`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct VoiceInputDeviceDto {
    /// Human-readable device name reported by the platform audio host.
    pub name: String,
    /// Default capture sample rate in Hz.
    pub default_sample_rate_hz: u32,
    /// Default input channel count.
    pub channels: u16,
    /// `true` if this device is the system default microphone input.
    pub is_default: bool,
}

impl From<InputDeviceInfo> for VoiceInputDeviceDto {
    fn from(info: InputDeviceInfo) -> Self {
        Self {
            name: info.name,
            default_sample_rate_hz: info.default_sample_rate_hz,
            channels: info.channels,
            is_default: info.is_default,
        }
    }
}

/// Runtime counters for the active or most recent voice copilot session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct VoiceSessionStatsDto {
    /// Total WebSocket connections established (initial + reconnects).
    pub connect_count: u64,
    /// Seamless reconnects triggered by `GoAway` or transport recovery.
    pub go_away_reconnect_count: u64,
    /// Proactive idle closes (`45 s` default) that preserved `resumption_handle`.
    pub idle_close_count: u64,
    /// Total `20 ms` `16 kHz` PCM16LE audio frames transmitted over WebSocket.
    pub audio_frames_sent: u64,
    /// Total `20 ms` frames flushed from the 2 s pre-connect ring buffer.
    pub preconnect_frames_flushed: u64,
    /// Total mono `f32` samples written to `AuxMonitorWriter` in `Spoken` mode.
    pub aux_frames_written: u64,
    /// Total incoming server audio chunks dropped in `SilentVisual` mode.
    pub silent_audio_chunks_dropped: u64,
    /// Whether a server `sessionResumptionUpdate.newHandle` is currently stored.
    pub has_resumption_handle: bool,
}

impl From<VoiceSessionStats> for VoiceSessionStatsDto {
    fn from(s: VoiceSessionStats) -> Self {
        Self {
            connect_count: s.connect_count,
            go_away_reconnect_count: s.go_away_reconnect_count,
            idle_close_count: s.idle_close_count,
            audio_frames_sent: s.audio_frames_sent,
            preconnect_frames_flushed: s.preconnect_frames_flushed,
            aux_frames_written: s.aux_frames_written,
            silent_audio_chunks_dropped: s.silent_audio_chunks_dropped,
            has_resumption_handle: s.has_resumption_handle,
        }
    }
}

/// Complete non-secret voice copilot status snapshot returned by `get_voice_status` and lifecycle
/// commands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
#[allow(clippy::struct_excessive_bools)]
pub struct VoiceStatusDto {
    /// `true` while a live voice session handle is started.
    pub running: bool,
    /// Current state in the 8-state Gemini Live lifecycle machine.
    pub state: VoiceSessionStateDto,
    /// Active voice activation mode (`ptt` or `hands_free`).
    pub mode: VoiceModeDto,
    /// Active PTT monitor duck policy (`duck_15db`, `pause_decks`, or `off_headphones`).
    pub duck_policy: PttDuckPolicyDto,
    /// Active reply mode (`spoken` or `silent_visual`).
    pub reply_mode: VoiceReplyModeDto,
    /// Configured Gemini Live model identifier (e.g., `"gemini-live-1"`).
    pub model: String,
    /// `true` if a Gemini API key is configured in `.env` or macOS Keychain (never leaks key).
    pub api_key_configured: bool,
    /// Optional pinned host microphone input device name (`null` = system default).
    pub input_device_name: Option<String>,
    /// Available host microphone input devices.
    pub available_input_devices: Vec<VoiceInputDeviceDto>,
    /// `true` when the engine's post-limiter AEC3 loopback ring is wired and ready.
    pub loopback_ready: bool,
    /// `true` when the engine's pre-limiter mono aux monitor ring is wired and ready.
    pub aux_monitor_ready: bool,
    /// Latest normalized microphone input RMS level (`[0.0, 1.0]`).
    pub mic_level_rms: f32,
    /// Runtime session counters.
    pub stats: VoiceSessionStatsDto,
    /// Latest redacted non-fatal error message, if any.
    pub last_error: Option<String>,
}

/// Request payload for `start_voice_session`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct StartVoiceSessionRequest {
    /// Optional initial voice activation mode (defaults to current coordinator preference).
    pub mode: Option<VoiceModeDto>,
    /// Optional initial PTT monitor duck policy (defaults to current coordinator preference).
    pub duck_policy: Option<PttDuckPolicyDto>,
    /// Optional initial reply mode (defaults to current coordinator preference).
    pub reply_mode: Option<VoiceReplyModeDto>,
    /// Optional Gemini Live model override (defaults to `AiRuntimeConfig::voice_model`).
    pub model: Option<String>,
    /// Optional host microphone input device name (`null` = system default).
    pub input_device_name: Option<String>,
    /// Optional owning `set_plans.id` linked into persisted SQLite `V3` `ai_traces.plan_id`.
    pub plan_id: Option<String>,
}

/// Request payload for `set_voice_mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SetVoiceModeRequest {
    /// Desired voice activation mode (`ptt` or `hands_free`).
    pub mode: VoiceModeDto,
}

/// Request payload for `set_voice_duck_policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SetVoiceDuckPolicyRequest {
    /// Desired studio monitor duck policy (`duck_15db`, `pause_decks`, or `off_headphones`).
    pub duck_policy: PttDuckPolicyDto,
}

/// Request payload for `set_voice_reply_mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SetVoiceReplyModeRequest {
    /// Desired reply mode (`spoken` or `silent_visual`).
    pub reply_mode: VoiceReplyModeDto,
}

/// Request payload for `send_voice_text_turn`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SendVoiceTextTurnRequest {
    /// User text command/prompt sent over the active Gemini Live session with telemetry snapshot.
    pub text: String,
}

/// Human-readable summary of a single cue-bake hardware collision blocking silent write.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct BakeConflictSummaryDto {
    /// Track display label or deck name (e.g., `"Deck A - Outgoing Track"`).
    pub track_label: String,
    /// Proposed cue comment or role.
    pub proposed_cue_comment: String,
    /// Conflict kind (`"active_loop_collision"`, `"hot_cue_slot_overwrite"`,
    /// `"memory_cue_time_collision"`, `"slot_cap_exceeded"`, `"cdj_pad_out_of_range"`).
    pub conflict_kind: String,
    /// Existing colliding cue timestamp in milliseconds, if applicable.
    pub existing_in_time_ms: Option<u32>,
    /// Existing colliding cue comment, if applicable.
    pub existing_comment: Option<String>,
    /// Colliding 0-based hot cue pad slot index, if applicable.
    pub slot_index: Option<u8>,
}

impl From<BakeConflictSummary> for BakeConflictSummaryDto {
    fn from(c: BakeConflictSummary) -> Self {
        Self {
            track_label: c.track_label,
            proposed_cue_comment: c.proposed_cue_comment,
            conflict_kind: c.conflict_kind,
            existing_in_time_ms: c.existing_in_time_ms,
            existing_comment: c.existing_comment,
            slot_index: c.slot_index,
        }
    }
}

// ============================================================================
// Typed Tauri Event: VoiceHudEventDto
// ============================================================================

/// Live Voice Copilot HUD event emitted over Tauri IPC (`voice-hud-event-dto`) whenever session
/// state, transcripts, `NON_BLOCKING` tools, cue-bake conflict gates, mic RMS level, or errors
/// update.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type, Event)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VoiceHudEventDto {
    /// Session transitioned between states in the 8-state machine.
    StateChanged {
        /// Previous state.
        from: VoiceSessionStateDto,
        /// New state.
        to: VoiceSessionStateDto,
        /// Concise transition reason.
        reason: String,
    },
    /// User speech input transcription fragment from Gemini Live.
    InputTranscript {
        /// Owning `ai_traces.trace_id`.
        trace_id: String,
        /// Redacted transcript fragment.
        text: String,
        /// `true` when this segment is finalized.
        finished: bool,
    },
    /// Model spoken output transcription fragment from Gemini Live.
    OutputTranscript {
        /// Owning `ai_traces.trace_id`.
        trace_id: String,
        /// Redacted transcript fragment.
        text: String,
        /// `true` when this segment is finalized.
        finished: bool,
    },
    /// A `NON_BLOCKING` voice tool call completed.
    ToolCalled {
        /// Owning `ai_traces.trace_id`.
        trace_id: String,
        /// Server-assigned tool call ID.
        call_id: String,
        /// Canonical tool name.
        name: String,
        /// Whether tool execution succeeded.
        ok: bool,
        /// Concise DJ summary.
        summary: String,
    },
    /// `save_blend_and_bake_cues` detected an Active Loop or CDJ Hot Cue collision and paused
    /// without overwriting; the UI should immediately open `BakeCuesModal` with `preview` /
    /// `preview_id`.
    BakeConfirmationRequired {
        /// Owning `ai_traces.trace_id`.
        trace_id: String,
        /// Registered `AppState` preview token ready for `confirm_bake_cues`.
        preview_id: Option<String>,
        /// Full desktop bake preview payload ready to render in `BakeCuesModal`.
        preview: Option<Box<BakeCuesPreviewDto>>,
        /// Blocking hardware collisions.
        conflicts: Vec<BakeConflictSummaryDto>,
        /// Concise DJ warning summary.
        summary: String,
    },
    /// User interrupted an active spoken reply (`FlushAuxMonitor` invoked).
    BargeIn {
        /// Interrupted turn trace ID, if any.
        trace_id: Option<String>,
    },
    /// Session closed proactively after `45 s` idle timeout while preserving `resumption_handle`.
    IdleClosed {
        /// Whether a valid `resumption_handle` was retained for next PTT-down.
        resumption_handle_saved: bool,
    },
    /// Server sent a `GoAway` drain notice; seamless reconnect initiated.
    GoAwayReceived {
        /// Optional server-reported time left before disconnect.
        time_left: Option<String>,
        /// Whether automatic reconnection has been initiated.
        reconnecting: bool,
    },
    /// WebSocket reconnected cleanly after `GoAway`, idle close, or transport reset.
    Reconnected {
        /// Whether a `resumption_handle` was sent in the new `setup` handshake.
        resumed: bool,
    },
    /// Live reply mode changed (`spoken` <-> `silent_visual`) with ZERO reconnect.
    ReplyModeChanged {
        /// Active reply mode.
        reply_mode: VoiceReplyModeDto,
    },
    /// Studio monitor duck policy updated.
    DuckPolicyChanged {
        /// Active PTT duck policy.
        duck_policy: PttDuckPolicyDto,
    },
    /// Voice activation mode updated (`ptt` <-> `hands_free`).
    ModeChanged {
        /// Active voice mode.
        mode: VoiceModeDto,
    },
    /// Voice turn settled and was persisted into SQLite `V3` (`ai_traces` + `ai_trace_spans`).
    TurnCompleted {
        /// Persisted `ai_traces.trace_id`.
        trace_id: String,
        /// Terminal trace status.
        status: AiTraceStatusDto,
        /// End-to-end turn latency in milliseconds.
        latency_ms: u64,
    },
    /// Throttled live microphone RMS input level (`[0.0, 1.0]`) for Voice HUD meter animation.
    MicLevel {
        /// Normalized RMS amplitude (`0.0` = silence, `1.0` = full scale).
        rms: f32,
    },
    /// Redacted non-fatal or transport error surfaced to the Voice HUD.
    Error {
        /// Redacted error message (never contains API keys).
        message: String,
    },
}

impl VoiceHudEventDto {
    /// Converts a crate-level [`VoiceHudEvent`] into the Tauri wire [`VoiceHudEventDto`],
    /// attaching any registered `AppState` bake preview token + DTO on `BakeConfirmationRequired`.
    #[must_use]
    pub fn from_voice_event(
        event: VoiceHudEvent,
        bake_preview: Option<(String, BakeCuesPreviewDto)>,
    ) -> Self {
        match event {
            VoiceHudEvent::StateChanged { from, to, reason } => Self::StateChanged {
                from: from.into(),
                to: to.into(),
                reason,
            },
            VoiceHudEvent::InputTranscript {
                trace_id,
                text,
                finished,
            } => Self::InputTranscript {
                trace_id,
                text,
                finished,
            },
            VoiceHudEvent::OutputTranscript {
                trace_id,
                text,
                finished,
            } => Self::OutputTranscript {
                trace_id,
                text,
                finished,
            },
            VoiceHudEvent::ToolCalled {
                trace_id,
                call_id,
                name,
                ok,
                summary,
            } => Self::ToolCalled {
                trace_id,
                call_id,
                name,
                ok,
                summary,
            },
            VoiceHudEvent::BakeConfirmationRequired {
                trace_id,
                conflicts,
                preview: _,
                summary,
            } => {
                let (preview_id, preview) = match bake_preview {
                    Some((id, dto)) => (Some(id), Some(Box::new(dto))),
                    None => (None, None),
                };
                Self::BakeConfirmationRequired {
                    trace_id,
                    preview_id,
                    preview,
                    conflicts: conflicts
                        .into_iter()
                        .map(BakeConflictSummaryDto::from)
                        .collect(),
                    summary,
                }
            }
            VoiceHudEvent::BargeIn { trace_id } => Self::BargeIn { trace_id },
            VoiceHudEvent::IdleClosed {
                resumption_handle_saved,
            } => Self::IdleClosed {
                resumption_handle_saved,
            },
            VoiceHudEvent::GoAwayReceived {
                time_left,
                reconnecting,
            } => Self::GoAwayReceived {
                time_left,
                reconnecting,
            },
            VoiceHudEvent::Reconnected { resumed } => Self::Reconnected { resumed },
            VoiceHudEvent::ReplyModeChanged { reply_mode } => Self::ReplyModeChanged {
                reply_mode: reply_mode.into(),
            },
            VoiceHudEvent::DuckPolicyChanged { duck_policy } => Self::DuckPolicyChanged {
                duck_policy: duck_policy.into(),
            },
            VoiceHudEvent::ModeChanged { mode } => Self::ModeChanged { mode: mode.into() },
            VoiceHudEvent::TurnCompleted {
                trace_id,
                status,
                latency_ms,
            } => Self::TurnCompleted {
                trace_id,
                status: status.into(),
                latency_ms,
            },
            VoiceHudEvent::Error { message } => Self::Error { message },
        }
    }
}
