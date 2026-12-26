//! Unified error handling for `opendj-desktop` backend services and Tauri IPC commands.

use opendj_ai::AiError;
use opendj_analyzer::AnalyzerError;
use opendj_audio::AudioError;
use opendj_core::CoreError;
use opendj_db::DbError;
use opendj_decode::DecodeError;
use opendj_export::ExportError;
use opendj_formats::FormatError;
use opendj_planner::PlannerError;
use opendj_voice::VoiceError;
use thiserror::Error;

/// Convenience result alias for desktop backend operations.
pub type Result<T> = std::result::Result<T, BackendError>;

/// Structured backend error converted cleanly into `String` across Tauri IPC boundaries.
#[derive(Debug, Error)]
pub enum BackendError {
    /// Underlying filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Core domain invariant violation.
    #[error("core error: {0}")]
    Core(#[from] CoreError),

    /// Binary/XML format codec failure.
    #[error("format error: {0}")]
    Format(#[from] FormatError),

    /// Audio decoding failure.
    #[error("decode error: {0}")]
    Decode(#[from] DecodeError),

    /// Audio analysis pipeline failure.
    #[error("analysis error: {0}")]
    Analyzer(#[from] AnalyzerError),

    /// SQLite library database failure.
    #[error("database error: {0}")]
    Db(#[from] DbError),

    /// Real-time audio engine or loader failure.
    #[error("audio engine error: {0}")]
    Audio(#[from] AudioError),

    /// USB export / incremental sync failure.
    #[error("export error: {0}")]
    Export(#[from] ExportError),

    /// Deterministic transition planner, linter, or cue-baking failure.
    #[error("planner error: {0}")]
    Planner(#[from] PlannerError),

    /// AI Set IDE orchestrator, provider, Keychain, or trace/eval failure.
    #[error("AI error: {0}")]
    Ai(#[from] AiError),

    /// Phase-3 set-prep voice copilot session, DSP, capture, or host bridge failure.
    #[error("voice copilot error: {0}")]
    Voice(#[from] VoiceError),

    /// Requested entity (track, playlist, cue, beatgrid) does not exist.
    #[error("not found: {0}")]
    NotFound(String),

    /// Invalid command argument or rejected filesystem path.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Requested operation conflicts with an active background job.
    #[error("operation in progress: {0}")]
    Conflict(String),

    /// Internal lock or channel failure.
    #[error("internal error: {0}")]
    Internal(String),
}

impl From<BackendError> for String {
    fn from(err: BackendError) -> Self {
        err.to_string()
    }
}
