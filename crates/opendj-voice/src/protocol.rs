//! Exact Gemini Live `BidiGenerateContent` v1beta WebSocket wire protocol types and builders.
//!
//! Reference wire contract:
//! - Client -> Server envelopes (`setup`, `clientContent`, `realtimeInput`, `toolResponse`)
//! - Server -> Client envelopes (`setupComplete`, `serverContent`, `toolCall`,
//!   `toolCallCancellation`, `goAway`, `sessionResumptionUpdate`, `usageMetadata`)
//! - All 10 set-prep DJ voice tools are declared with `behavior: "NON_BLOCKING"`.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::{GEMINI_INPUT_SAMPLE_RATE_HZ, VoiceConfig, VoiceReplyMode};
use crate::error::{Result, VoiceError};

/// MIME type for outbound `16_000 Hz` mono PCM16LE audio chunks sent via `realtimeInput.audio`.
pub const GEMINI_INPUT_AUDIO_MIME: &str = "audio/pcm;rate=16000";

/// MIME type prefix for inbound `24_000 Hz` mono PCM16LE audio chunks from Gemini Live.
pub const GEMINI_OUTPUT_AUDIO_MIME_PREFIX: &str = "audio/pcm";

/// Normalizes a Gemini model name into a `models/<name>` resource path without double-prefixing.
#[must_use]
pub fn normalize_model_resource(model: &str) -> String {
    let trimmed = model.trim();
    if trimmed.starts_with("models/") {
        trimmed.to_owned()
    } else {
        format!("models/{trimmed}")
    }
}

/// Top-level client-to-server Gemini Live `BidiGenerateContent` WebSocket JSON message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BidiClientMessage {
    /// Initial session configuration sent immediately after WebSocket open.
    Setup(BidiSetupMessage),
    /// Structured text/JSON context injection or explicit text user turn.
    ClientContent(BidiClientContent),
    /// Real-time streaming audio chunks and explicit manual activity markers.
    RealtimeInput(BidiRealtimeInput),
    /// Execution results for server-issued `NON_BLOCKING` function tool calls.
    ToolResponse(BidiToolResponse),
}

/// Initial `setup` configuration frame for Gemini Live `BidiGenerateContent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiSetupMessage {
    /// Model resource identifier (`"models/gemini-live-1"`).
    pub model: String,
    /// Generation configuration (`responseModalities: ["AUDIO"]`).
    pub generation_config: BidiGenerationConfig,
    /// System prompt guiding concise set-prep copilot behavior.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_instruction: Option<BidiContent>,
    /// Tool declarations exposing all 10 `NON_BLOCKING` DJ prep functions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<BidiToolDeclaration>,
    /// Disables server automatic VAD so explicit client `activityStart`/`activityEnd` govern turns.
    pub realtime_input_config: RealtimeInputConfig,
    /// Enables sliding-window context compression for long studio set-prep sessions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window_compression: Option<ContextWindowCompression>,
    /// Transparent session resumption handle preserved across 45 s idle closes and `GoAway`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_resumption: Option<SessionResumptionConfig>,
    /// Enables server-side input speech transcription for HUD and SQLite `V3` trace parity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_audio_transcription: Option<AudioTranscriptionConfig>,
    /// Enables server-side output speech transcription for HUD and SQLite `V3` trace parity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_audio_transcription: Option<AudioTranscriptionConfig>,
}

/// Model generation parameters inside `setup`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiGenerationConfig {
    /// Requested output modalities (`["AUDIO"]`).
    pub response_modalities: Vec<String>,
    /// Optional sampling temperature.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Optional speech synthesis voice configuration.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speech_config: Option<Value>,
}

/// Real-time input configuration inside `setup`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RealtimeInputConfig {
    /// Explicit activity detection override (`disabled: true` for deterministic PTT / client VAD).
    pub automatic_activity_detection: AutomaticActivityDetection,
}

/// Automatic voice activity detection settings (`disabled: true` locked by spec).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutomaticActivityDetection {
    /// `true` disables server-side automatic VAD in favor of explicit `activityStart`/`activityEnd`.
    pub disabled: bool,
}

/// Sliding-window context compression settings inside `setup`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextWindowCompression {
    /// Sliding window marker object (`{}`).
    pub sliding_window: SlidingWindow,
}

/// Sliding window marker object serialized as `{}` (or optional target token budget).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SlidingWindow {
    /// Optional target token budget after compression.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_tokens: Option<u64>,
}

/// Session resumption request config inside `setup`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionResumptionConfig {
    /// Previously received `sessionResumptionUpdate.newHandle` token, or `None` for fresh session.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub handle: Option<String>,
}

/// Empty configuration marker enabling Gemini Live audio transcription (`{}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioTranscriptionConfig {}

/// Gemini Live tool container wrapping `functionDeclarations`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiToolDeclaration {
    /// Function tool declarations exposed to Gemini Live.
    pub function_declarations: Vec<BidiFunctionDeclaration>,
}

/// Execution behavior of a Gemini Live function declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FunctionBehavior {
    /// Non-blocking async function execution (allows conversational continuity while tools run).
    #[default]
    #[serde(rename = "NON_BLOCKING")]
    NonBlocking,
    /// Blocking synchronous tool call.
    #[serde(rename = "BLOCKING")]
    Blocking,
}

/// Individual function declaration inside `tools[].functionDeclarations`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiFunctionDeclaration {
    /// Canonical tool name (e.g., `"replay_audition_blend"`).
    pub name: String,
    /// Concise DJ-domain tool description.
    pub description: String,
    /// Execution behavior (`"NON_BLOCKING"` for all 10 set-prep voice tools).
    pub behavior: FunctionBehavior,
    /// Flat OpenAPI/JSON Schema object describing parameters.
    pub parameters: Value,
}

/// Structured content container (`role` + `parts`) used in `systemInstruction`, `clientContent`,
/// and `serverContent.modelTurn`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiContent {
    /// Optional speaker role (`"user"` or `"model"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Ordered text and/or inline binary parts.
    #[serde(default)]
    pub parts: Vec<BidiPart>,
}

/// Single content part inside [`BidiContent`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiPart {
    /// Optional text payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Optional base64-encoded inline binary blob (e.g. `24 kHz` `audio/pcm`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_data: Option<InlineDataBlob>,
}

/// Inline base64 binary payload inside a [`BidiPart`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InlineDataBlob {
    /// MIME type string (e.g., `"audio/pcm;rate=24000"`).
    pub mime_type: String,
    /// Standard base64-encoded binary data.
    pub data: String,
}

/// Client `clientContent` message used for telemetry context injection and explicit text turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiClientContent {
    /// Ordered user turns appended to the active session context.
    pub turns: Vec<BidiContent>,
    /// `false` for silent context injection before PTT audio; `true` to trigger a text reply.
    pub turn_complete: bool,
}

/// Empty marker object (`{}`) for `realtimeInput.activityStart` and `activityEnd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ActivityMarker {}

/// Outbound base64 PCM audio chunk sent inside `realtimeInput.audio`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RealtimeAudioBlob {
    /// MIME type (`"audio/pcm;rate=16000"`).
    pub mime_type: String,
    /// Standard base64-encoded `20 ms` (`640 B`) PCM16LE audio frame.
    pub data: String,
}

/// Client `realtimeInput` frame carrying activity markers or a `20 ms` `16 kHz` audio chunk.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiRealtimeInput {
    /// Explicit start of user speech turn.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activity_start: Option<ActivityMarker>,
    /// Explicit end of user speech turn.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activity_end: Option<ActivityMarker>,
    /// Base64-encoded `16 kHz` mono PCM16LE audio chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<RealtimeAudioBlob>,
}

/// Response scheduling policy attached to `NON_BLOCKING` `functionResponses`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FunctionResponseScheduling {
    /// Suppresses spoken vocalization of this tool outcome (`SilentVisual` HUD-only mode).
    #[serde(rename = "SILENT")]
    Silent,
    /// Speaks the response once current speech finishes (`Spoken` mode).
    #[serde(rename = "WHEN_IDLE")]
    WhenIdle,
    /// Interrupts current speech to announce the tool response immediately.
    #[serde(rename = "INTERRUPT")]
    Interrupt,
}

/// Individual function execution result inside `toolResponse.functionResponses`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiFunctionResponse {
    /// Matching `BidiFunctionCall::id` issued by the server.
    pub id: String,
    /// Canonical tool name.
    pub name: String,
    /// Structured JSON response object returned to the model.
    pub response: Value,
    /// Optional scheduling policy (`"SILENT"` in `SilentVisual` mode).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduling: Option<FunctionResponseScheduling>,
    /// Optional continuation hint for streaming tool results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub will_continue: Option<bool>,
}

/// Client `toolResponse` frame returning one or more function results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiToolResponse {
    /// Completed function tool responses.
    pub function_responses: Vec<BidiFunctionResponse>,
}

// =============================================================================
// Server -> Client Wire Frames
// =============================================================================

/// Top-level server-to-client Gemini Live `BidiGenerateContent` WebSocket JSON message.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiServerMessage {
    /// Present when server finishes processing the client `setup` message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setup_complete: Option<Value>,
    /// Model turn payload (audio/text parts, input/output transcriptions, completion/barge-in flags).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_content: Option<BidiServerContent>,
    /// One or more `NON_BLOCKING` function tool calls requested by the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call: Option<BidiToolCall>,
    /// Cancellations for in-flight tool call IDs (e.g. after barge-in).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_cancellation: Option<BidiToolCallCancellation>,
    /// Graceful server drain notice signaling imminent disconnect; client must reconnect using
    /// the latest `resumption_handle`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub go_away: Option<BidiGoAway>,
    /// Updated session resumption token for seamless reconnects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_resumption_update: Option<BidiSessionResumptionUpdate>,
    /// Optional token usage counters reported for the turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_metadata: Option<BidiUsageMetadata>,
}

/// Server `serverContent` payload.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiServerContent {
    /// Model response parts (inline `24 kHz` PCM audio and/or text).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_turn: Option<BidiContent>,
    /// Incremental or final transcription of the user's spoken input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_transcription: Option<BidiTranscription>,
    /// Incremental or final transcription of the model's spoken reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_transcription: Option<BidiTranscription>,
    /// `true` when the server has finished the current response turn.
    #[serde(default)]
    pub turn_complete: bool,
    /// `true` when generation completed prior to audio flush.
    #[serde(default)]
    pub generation_complete: bool,
    /// `true` when the model's current turn was interrupted by client barge-in.
    #[serde(default)]
    pub interrupted: bool,
}

/// Input or output speech transcription chunk.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiTranscription {
    /// Transcribed text fragment.
    #[serde(default)]
    pub text: String,
    /// Whether this transcription segment is finalized.
    #[serde(default)]
    pub finished: bool,
}

/// Server `toolCall` envelope containing one or more function invocations.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiToolCall {
    /// Ordered function calls to dispatch.
    #[serde(default)]
    pub function_calls: Vec<BidiFunctionCall>,
}

/// Single function tool invocation requested by Gemini Live.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiFunctionCall {
    /// Unique call identifier echoed back in `BidiFunctionResponse::id`.
    pub id: String,
    /// Canonical tool name.
    pub name: String,
    /// JSON object of tool arguments.
    #[serde(default)]
    pub args: Value,
}

/// Server `toolCallCancellation` listing cancelled tool call IDs.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiToolCallCancellation {
    /// Cancelled `BidiFunctionCall::id` values.
    #[serde(default)]
    pub ids: Vec<String>,
}

/// Server `goAway` graceful disconnect notice.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiGoAway {
    /// Remaining duration string before forced disconnect (e.g., `"30s"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_left: Option<String>,
}

/// Server `sessionResumptionUpdate` carrying the latest reconnect token.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiSessionResumptionUpdate {
    /// Opaque handle passed back in `setup.sessionResumption.handle`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_handle: Option<String>,
    /// Whether the session is currently resumable at this point.
    #[serde(default)]
    pub resumable: bool,
}

/// Optional token usage counters emitted by Gemini Live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BidiUsageMetadata {
    /// Input prompt token count.
    #[serde(default)]
    pub prompt_token_count: u64,
    /// Model response token count.
    #[serde(default)]
    pub response_token_count: u64,
    /// Cached context token count.
    #[serde(default)]
    pub cached_content_token_count: u64,
    /// Total token count.
    #[serde(default)]
    pub total_token_count: u64,
}

// =============================================================================
// Builders & Helpers
// =============================================================================

/// Builds the canonical `BidiSetupMessage` for a Gemini Live set-prep voice session.
#[must_use]
pub fn build_setup_message(
    config: &VoiceConfig,
    resumption_handle: Option<String>,
) -> BidiClientMessage {
    BidiClientMessage::Setup(BidiSetupMessage {
        model: normalize_model_resource(&config.model),
        generation_config: BidiGenerationConfig {
            response_modalities: vec!["AUDIO".to_owned()],
            temperature: Some(0.3),
            speech_config: None,
        },
        system_instruction: Some(BidiContent {
            role: None,
            parts: vec![BidiPart {
                text: Some(config.effective_system_instruction().to_owned()),
                inline_data: None,
            }],
        }),
        tools: vec![BidiToolDeclaration {
            function_declarations: all_voice_tool_declarations(),
        }],
        realtime_input_config: RealtimeInputConfig {
            automatic_activity_detection: AutomaticActivityDetection { disabled: true },
        },
        context_window_compression: Some(ContextWindowCompression::default()),
        session_resumption: Some(SessionResumptionConfig {
            handle: resumption_handle,
        }),
        input_audio_transcription: Some(AudioTranscriptionConfig {}),
        output_audio_transcription: Some(AudioTranscriptionConfig {}),
    })
}

/// Builds a compact `clientContent` telemetry snapshot injection frame (`turnComplete: false`)
/// sent immediately on PTT-down before audio chunks.
#[must_use]
pub fn build_telemetry_client_content(snapshot: &Value) -> BidiClientMessage {
    let compact = serde_json::to_string(snapshot).unwrap_or_else(|_| "{}".to_owned());
    BidiClientMessage::ClientContent(BidiClientContent {
        turns: vec![BidiContent {
            role: Some("user".to_owned()),
            parts: vec![BidiPart {
                text: Some(format!("[DECK_TELEMETRY_SNAPSHOT]{compact}")),
                inline_data: None,
            }],
        }],
        turn_complete: false,
    })
}

/// Builds an explicit text turn (`turnComplete: true`) bundling the telemetry snapshot and prompt.
#[must_use]
pub fn build_text_turn_client_content(snapshot: &Value, text: &str) -> BidiClientMessage {
    let compact = serde_json::to_string(snapshot).unwrap_or_else(|_| "{}".to_owned());
    BidiClientMessage::ClientContent(BidiClientContent {
        turns: vec![BidiContent {
            role: Some("user".to_owned()),
            parts: vec![BidiPart {
                text: Some(format!("[DECK_TELEMETRY_SNAPSHOT]{compact}\n{text}")),
                inline_data: None,
            }],
        }],
        turn_complete: true,
    })
}

/// Builds a `realtimeInput.activityStart` marker frame.
#[must_use]
pub const fn build_activity_start() -> BidiClientMessage {
    BidiClientMessage::RealtimeInput(BidiRealtimeInput {
        activity_start: Some(ActivityMarker {}),
        activity_end: None,
        audio: None,
    })
}

/// Builds a `realtimeInput.activityEnd` marker frame.
#[must_use]
pub const fn build_activity_end() -> BidiClientMessage {
    BidiClientMessage::RealtimeInput(BidiRealtimeInput {
        activity_start: None,
        activity_end: Some(ActivityMarker {}),
        audio: None,
    })
}

/// Encodes raw `16_000 Hz` mono PCM16LE bytes into a `realtimeInput.audio` frame.
#[must_use]
pub fn build_audio_chunk_message(pcm16le_bytes: &[u8]) -> BidiClientMessage {
    debug_assert_eq!(GEMINI_INPUT_SAMPLE_RATE_HZ, 16_000);
    BidiClientMessage::RealtimeInput(BidiRealtimeInput {
        activity_start: None,
        activity_end: None,
        audio: Some(RealtimeAudioBlob {
            mime_type: GEMINI_INPUT_AUDIO_MIME.to_owned(),
            data: BASE64_STANDARD.encode(pcm16le_bytes),
        }),
    })
}

/// Builds a `toolResponse` frame honoring [`VoiceReplyMode`] (`SilentVisual` sets
/// `scheduling: "SILENT"`, `Spoken` sets `scheduling: "WHEN_IDLE"`).
#[must_use]
pub fn build_tool_response_message(
    call_id: String,
    name: String,
    response: Value,
    reply_mode: VoiceReplyMode,
) -> BidiClientMessage {
    let scheduling = match reply_mode {
        VoiceReplyMode::SilentVisual => Some(FunctionResponseScheduling::Silent),
        VoiceReplyMode::Spoken => Some(FunctionResponseScheduling::WhenIdle),
    };
    BidiClientMessage::ToolResponse(BidiToolResponse {
        function_responses: vec![BidiFunctionResponse {
            id: call_id,
            name,
            response,
            scheduling,
            will_continue: None,
        }],
    })
}

/// Decodes a base64 audio payload from a Gemini Live `InlineDataBlob`.
///
/// # Errors
/// Returns [`VoiceError::Protocol`] if the base64 payload is malformed.
pub fn decode_inline_audio_base64(blob: &InlineDataBlob) -> Result<Vec<u8>> {
    BASE64_STANDARD
        .decode(blob.data.as_bytes())
        .map_err(|err| VoiceError::Protocol(format!("invalid base64 server audio payload: {err}")))
}

/// Returns all 10 canonical `NON_BLOCKING` Gemini Live tool declarations for studio set-prep.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn all_voice_tool_declarations() -> Vec<BidiFunctionDeclaration> {
    vec![
        BidiFunctionDeclaration {
            name: "schedule_mixer_ramps".to_owned(),
            description: "Schedule beat- or time-quantized mixer EQ, filter, fader, trim, crossfader, or pitch ramps on Deck A/B.".to_owned(),
            behavior: FunctionBehavior::NonBlocking,
            parameters: json!({
                "type": "OBJECT",
                "properties": {
                    "ramps": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "deck": { "type": "STRING", "enum": ["a", "b"] },
                                "param": {
                                    "type": "STRING",
                                    "enum": ["eq_low", "eq_mid", "eq_high", "filter", "fader", "trim_db", "pitch_ratio", "crossfader", "master_gain_db"]
                                },
                                "start_value": { "type": "NUMBER" },
                                "target_value": { "type": "NUMBER" },
                                "when": { "type": "STRING", "enum": ["immediate", "next_beat", "next_downbeat", "after_beats"] },
                                "clock_deck": { "type": "STRING", "enum": ["a", "b"] },
                                "beats": { "type": "NUMBER" },
                                "duration_beats": { "type": "NUMBER" },
                                "duration_ms": { "type": "NUMBER" },
                                "curve": { "type": "STRING", "enum": ["linear", "ease_in", "ease_out", "s_curve", "equal_power", "exponential_db", "step_at_end"] }
                            },
                            "required": ["param", "target_value"]
                        }
                    },
                    "save_undo_snapshot": { "type": "BOOLEAN" }
                },
                "required": ["ramps"]
            }),
        },
        BidiFunctionDeclaration {
            name: "schedule_deck_loop".to_owned(),
            description: "Engage, halve, double, or exit a quantized beat loop on Deck A or Deck B.".to_owned(),
            behavior: FunctionBehavior::NonBlocking,
            parameters: json!({
                "type": "OBJECT",
                "properties": {
                    "deck": { "type": "STRING", "enum": ["a", "b"] },
                    "action": { "type": "STRING", "enum": ["engage_beat_loop", "exit_loop", "halve_loop", "double_loop"] },
                    "beats": { "type": "NUMBER" },
                    "when": { "type": "STRING", "enum": ["immediate", "next_beat", "next_downbeat", "after_beats"] }
                },
                "required": ["deck", "action"]
            }),
        },
        BidiFunctionDeclaration {
            name: "sync_and_cue_deck".to_owned(),
            description: "Sync follower deck BPM/phase to leader deck and optionally cue, seek, or play on downbeat.".to_owned(),
            behavior: FunctionBehavior::NonBlocking,
            parameters: json!({
                "type": "OBJECT",
                "properties": {
                    "follower": { "type": "STRING", "enum": ["a", "b"] },
                    "leader": { "type": "STRING", "enum": ["a", "b"] },
                    "align_downbeat": { "type": "BOOLEAN" },
                    "lock_sync": { "type": "BOOLEAN" },
                    "hot_cue_slot": { "type": "INTEGER" },
                    "seek_bar": { "type": "INTEGER" },
                    "play": { "type": "BOOLEAN" },
                    "when": { "type": "STRING", "enum": ["immediate", "next_beat", "next_downbeat", "after_beats"] }
                },
                "required": ["follower", "leader"]
            }),
        },
        BidiFunctionDeclaration {
            name: "set_key_lock_and_tempo".to_owned(),
            description: "Toggle Key Lock (Master Tempo) and/or set or glide target BPM on Deck A or B.".to_owned(),
            behavior: FunctionBehavior::NonBlocking,
            parameters: json!({
                "type": "OBJECT",
                "properties": {
                    "deck": { "type": "STRING", "enum": ["a", "b"] },
                    "key_lock": { "type": "BOOLEAN" },
                    "target_bpm": { "type": "NUMBER" },
                    "glide_beats": { "type": "NUMBER" },
                    "when": { "type": "STRING", "enum": ["immediate", "next_beat", "next_downbeat", "after_beats"] }
                },
                "required": ["deck"]
            }),
        },
        BidiFunctionDeclaration {
            name: "replay_audition_blend".to_owned(),
            description: "Rewind the studio blend audition by 4 to 32 bars and re-arm transition automation curves and ghost curves.".to_owned(),
            behavior: FunctionBehavior::NonBlocking,
            parameters: json!({
                "type": "OBJECT",
                "properties": {
                    "rewind_bars": { "type": "INTEGER", "minimum": 4, "maximum": 32 },
                    "rearm_automation": { "type": "BOOLEAN" },
                    "deck": { "type": "STRING", "enum": ["a", "b"] }
                },
                "required": ["rewind_bars"]
            }),
        },
        BidiFunctionDeclaration {
            name: "apply_transition_recipe".to_owned(),
            description: "Compile and arm a parameterized DJ transition recipe (e.g. bass swap, filter sweep, loop outro blend).".to_owned(),
            behavior: FunctionBehavior::NonBlocking,
            parameters: json!({
                "type": "OBJECT",
                "properties": {
                    "archetype": { "type": "STRING" },
                    "overlap_bars": { "type": "INTEGER" },
                    "mode": { "type": "STRING" },
                    "when": { "type": "STRING", "enum": ["immediate", "next_beat", "next_downbeat", "after_beats"] }
                },
                "required": ["archetype"]
            }),
        },
        BidiFunctionDeclaration {
            name: "save_blend_and_bake_cues".to_owned(),
            description: "Save the current blend and bake proposed mix-in/mix-out cues and Active Loops to CDJ hardware slots. Never silently overwrites colliding Active Loops or hot cue slots.".to_owned(),
            behavior: FunctionBehavior::NonBlocking,
            parameters: json!({
                "type": "OBJECT",
                "properties": {
                    "target_hardware": { "type": "STRING", "enum": ["cdj3000", "cdj2000_nxs2", "rekordbox_desktop"] },
                    "label": { "type": "STRING" },
                    "allow_overwrite": { "type": "BOOLEAN" }
                }
            }),
        },
        BidiFunctionDeclaration {
            name: "suggest_next_tracks".to_owned(),
            description: "Query the 5-lane Vibe-Pivot planner for next-track recommendations matching the active deck.".to_owned(),
            behavior: FunctionBehavior::NonBlocking,
            parameters: json!({
                "type": "OBJECT",
                "properties": {
                    "lane": { "type": "STRING", "enum": ["maintain", "pivot_soulful_deep", "pivot_techno_peak", "energy_lift", "breather_reset"] },
                    "top_n": { "type": "INTEGER" },
                    "vibe_hint": { "type": "STRING" }
                }
            }),
        },
        BidiFunctionDeclaration {
            name: "abort_pending_automation".to_owned(),
            description: "Esc equivalent: freeze and cancel pending/active DJ automation groups while preserving PTT monitor ducking.".to_owned(),
            behavior: FunctionBehavior::NonBlocking,
            parameters: json!({
                "type": "OBJECT",
                "properties": {
                    "group_id": { "type": "INTEGER" },
                    "preserve_monitor_duck": { "type": "BOOLEAN" }
                }
            }),
        },
        BidiFunctionDeclaration {
            name: "undo_last_action".to_owned(),
            description: "Cmd+Z equivalent: atomically roll back the last DJ automation group while exempting PTT monitor ducking.".to_owned(),
            behavior: FunctionBehavior::NonBlocking,
            parameters: json!({
                "type": "OBJECT",
                "properties": {
                    "restore_playhead": { "type": "BOOLEAN" }
                }
            }),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_message_encodes_all_10_non_blocking_tools_and_disabled_vad() -> Result<()> {
        let cfg = VoiceConfig::default();
        let msg = build_setup_message(&cfg, Some("resume-handle-42".to_owned()));
        let val = serde_json::to_value(&msg)?;

        assert_eq!(val["setup"]["model"], "models/gemini-live-1");
        assert_eq!(
            val["setup"]["generationConfig"]["responseModalities"][0],
            "AUDIO"
        );
        assert_eq!(
            val["setup"]["realtimeInputConfig"]["automaticActivityDetection"]["disabled"],
            true
        );
        assert_eq!(
            val["setup"]["sessionResumption"]["handle"],
            "resume-handle-42"
        );
        let decls = val["setup"]["tools"][0]["functionDeclarations"]
            .as_array()
            .ok_or_else(|| VoiceError::Protocol("missing functionDeclarations".to_owned()))?;
        assert_eq!(decls.len(), 10);
        for d in decls {
            assert_eq!(d["behavior"], "NON_BLOCKING");
        }
        Ok(())
    }

    #[test]
    fn tool_response_sets_silent_scheduling_in_silent_visual_mode() -> Result<()> {
        let silent = build_tool_response_message(
            "call-1".to_owned(),
            "replay_audition_blend".to_owned(),
            json!({ "ok": true }),
            VoiceReplyMode::SilentVisual,
        );
        let val = serde_json::to_value(&silent)?;
        assert_eq!(
            val["toolResponse"]["functionResponses"][0]["scheduling"],
            "SILENT"
        );

        let spoken = build_tool_response_message(
            "call-2".to_owned(),
            "replay_audition_blend".to_owned(),
            json!({ "ok": true }),
            VoiceReplyMode::Spoken,
        );
        let val2 = serde_json::to_value(&spoken)?;
        assert_eq!(
            val2["toolResponse"]["functionResponses"][0]["scheduling"],
            "WHEN_IDLE"
        );
        Ok(())
    }
}
