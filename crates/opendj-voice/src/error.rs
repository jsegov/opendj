//! Structured error types for `opendj-voice`.

use thiserror::Error;

/// Unified error type for the set-prep Gemini Live voice copilot crate.
#[derive(Debug, Error)]
pub enum VoiceError {
    /// No Gemini API key was found in the configured [`opendj_ai::SecretStore`].
    #[error("missing Gemini API key in credential store")]
    MissingApiKey,

    /// Platform or mock microphone capture initialization or runtime failure.
    #[error("voice audio input error: {0}")]
    AudioInput(String),

    /// DSP pipeline, resampling, VAD, or echo cancellation error.
    #[error("voice DSP error: {0}")]
    Dsp(String),

    /// WebSocket connection, TLS handshake, or transport framing failure.
    #[error("voice WebSocket error: {0}")]
    WebSocket(String),

    /// Gemini Live `BidiGenerateContent` wire protocol or configuration violation.
    #[error("voice protocol error: {0}")]
    Protocol(String),

    /// Host audio/planner bridge failure while executing a DJ prep action or tool.
    #[error("voice host bridge error: {0}")]
    HostBridge(String),

    /// Operation or voice session was cancelled cleanly.
    #[error("voice operation cancelled")]
    Cancelled,

    /// Connection, setup, or response timed out.
    #[error("voice timeout: {0}")]
    Timeout(String),

    /// SQLite `V3` trace persistence error.
    #[error("voice trace DB error: {0}")]
    Db(#[from] opendj_db::DbError),

    /// JSON serialization or deserialization error.
    #[error("voice serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}

/// Convenience result alias for `opendj-voice`.
pub type Result<T> = std::result::Result<T, VoiceError>;

impl From<opendj_ai::AiError> for VoiceError {
    fn from(err: opendj_ai::AiError) -> Self {
        Self::HostBridge(err.to_string())
    }
}

impl From<opendj_audio::AudioError> for VoiceError {
    fn from(err: opendj_audio::AudioError) -> Self {
        Self::HostBridge(err.to_string())
    }
}
