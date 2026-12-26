//! Phase 3 Set-Prep-Only Gemini Live Voice Copilot (`crates/opendj-voice`).
//!
//! Architecture & Guarantees:
//! - **100% safe Rust (`unsafe_code = "deny"`):** zero `unsafe` blocks across the entire crate.
//! - **Linux-portable `--no-default-features`:** `audio-input` (`cpal 0.18`), `aec`
//!   (`sonora-aec3 0.3`), and `tls` (`tokio-tungstenite/native-tls`) are feature-gated so Linux CI
//!   builds and executes the full mock WebSocket suite without ALSA or `CoreAudio` headers.
//! - **Privacy & Secret Hygiene:** Gemini API key is sent strictly via the `x-goog-api-key` HTTP
//!   header (never in WebSocket URL query strings), microphone streams open lazily and drop on
//!   idle so the macOS orange mic LED stays off, and raw mic PCM bytes are never persisted into
//!   SQLite `V3` `ai_traces` or JSONL eval exports by default.

pub mod capture;
pub mod config;
pub mod dsp;
pub mod error;
pub mod protocol;
pub mod session;
pub mod tools;
pub mod trace;

#[cfg(feature = "audio-input")]
pub use capture::{InputDeviceInfo, list_input_devices};
pub use capture::{MockVoiceAudioFeeder, MockVoiceAudioSource, VoiceAudioSource, VoiceInputOwner};
pub use config::{
    DEFAULT_AUX_MONITOR_CAPACITY_FRAMES, DEFAULT_DUCK_DB, DEFAULT_DUCK_DOWN_MS,
    DEFAULT_DUCK_RESTORE_MS, DEFAULT_GEMINI_LIVE_WS_ENDPOINT, DEFAULT_IDLE_CLOSE_SECS,
    DEFAULT_LOOPBACK_CAPACITY_FRAMES, DEFAULT_PRECONNECT_RING_SECS, DEFAULT_VAD_HANGOVER_MS,
    DEFAULT_VAD_PREROLL_MS, DEFAULT_VOICE_MODEL, DEFAULT_VOICE_SYSTEM_INSTRUCTION,
    GEMINI_INPUT_SAMPLE_RATE_HZ, GEMINI_OUTPUT_SAMPLE_RATE_HZ, PttDuckPolicy,
    VOICE_FRAME_BYTES_16K, VOICE_FRAME_MS, VOICE_FRAME_SAMPLES_16K, VoiceConfig, VoiceMode,
    VoiceReplyMode, VoiceSessionState, validate_ws_endpoint_no_secrets,
};
pub use dsp::{
    AntiAliasedDownsampler, BandpassEnergyZcrVad, BiquadHpf100Hz, CubicHermiteUpsampler,
    PreConnectPcmRing, VadEvent, VoiceEchoCanceller, catmull_rom, compute_erle_db, compute_rms,
    f32_frame_to_pcm16le, pcm16le_to_f32, sine_wave,
};
pub use error::{Result, VoiceError};
pub use protocol::{
    ActivityMarker, AudioTranscriptionConfig, AutomaticActivityDetection, BidiClientContent,
    BidiClientMessage, BidiContent, BidiFunctionCall, BidiFunctionDeclaration,
    BidiFunctionResponse, BidiGenerationConfig, BidiGoAway, BidiPart, BidiRealtimeInput,
    BidiServerContent, BidiServerMessage, BidiSessionResumptionUpdate, BidiSetupMessage,
    BidiToolCall, BidiToolCallCancellation, BidiToolDeclaration, BidiToolResponse,
    BidiTranscription, BidiUsageMetadata, ContextWindowCompression, FunctionBehavior,
    FunctionResponseScheduling, GEMINI_INPUT_AUDIO_MIME, GEMINI_OUTPUT_AUDIO_MIME_PREFIX,
    InlineDataBlob, RealtimeAudioBlob, RealtimeInputConfig, SessionResumptionConfig, SlidingWindow,
    all_voice_tool_declarations, build_activity_end, build_activity_start,
    build_audio_chunk_message, build_setup_message, build_telemetry_client_content,
    build_text_turn_client_content, build_tool_response_message, decode_inline_audio_base64,
    normalize_model_resource,
};
pub use session::{
    GEMINI_API_KEY_HEADER, VoiceHudEvent, VoiceSessionDeps, VoiceSessionHandle, VoiceSessionStats,
    build_ws_request,
};
pub use tools::{
    AbortPendingAutomationArgs, ApplyTransitionRecipeArgs, BakeConfirmationPayload,
    BakeConflictSummary, BakeOutcome, LoopToolAction, MAX_REPLAY_REWIND_BARS,
    MIN_REPLAY_REWIND_BARS, MockHostState, MockVoiceHostBridge, RecordedDuckCall, RecordedToolCall,
    ReplayAuditionBlendArgs, ReplayAuditionResult, SaveBlendAndBakeCuesArgs, ScheduleDeckLoopArgs,
    ScheduleMixerRampsArgs, SetKeyLockAndTempoArgs, SuggestNextTracksArgs, SuggestNextTracksResult,
    SuggestedTrackBrief, SyncAndCueDeckArgs, UndoLastActionArgs, VOICE_TOOL_NAMES,
    VoiceAuditionContext, VoiceDeck, VoiceDeckContext, VoiceHostBridge, VoiceRampSpec,
    VoiceTelemetryContext, VoiceToolDispatchResult, VoiceToolOutcome, VoiceTriggerSpec,
    build_telemetry_context_snapshot, dispatch_voice_tool,
};
pub use trace::{ActiveVoiceTurnTrace, VoiceTraceRecorder, strip_audio_blobs_from_json};
