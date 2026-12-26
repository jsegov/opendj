//! Structured error types for `opendj-ai`.

use opendj_core::AiProviderKind;
use thiserror::Error;

/// Structured errors across `opendj-ai` orchestration, provider clients, Keychain secret
/// management, tool execution, telemetry, and evaluation harnesses.
#[derive(Debug, Error)]
pub enum AiError {
    /// No API key was configured for the requested remote provider.
    #[error("missing API key for provider '{0}'")]
    MissingApiKey(AiProviderKind),

    /// Credential store / OS Keychain error.
    #[error("keychain error: {0}")]
    Keychain(String),

    /// LLM provider client or agent runtime error.
    #[error("provider error: {0}")]
    Provider(String),

    /// Underlying deterministic planner error.
    #[error("planner error: {0}")]
    Planner(#[from] opendj_planner::PlannerError),

    /// Underlying local SQLite database error.
    #[error("database error: {0}")]
    Db(#[from] opendj_db::DbError),

    /// Tool argument validation or execution failure.
    #[error("tool error: {0}")]
    Tool(String),

    /// Operation aborted via cooperative [`tokio_util::sync::CancellationToken`].
    #[error("AI operation cancelled")]
    Cancelled,

    /// Subagent or provider call exceeded its configured timeout budget.
    #[error("AI operation timed out: {0}")]
    Timeout(String),

    /// JSON serialization, deserialization, or RFC 6902 patch error.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// Evaluation case export, cassette replay, or grading failure.
    #[error("eval error: {0}")]
    Eval(String),

    /// Observability trace sink or OTLP exporter initialization error.
    #[error("telemetry error: {0}")]
    Telemetry(String),
}

impl From<serde_json::Error> for AiError {
    fn from(err: serde_json::Error) -> Self {
        Self::Serialization(err.to_string())
    }
}

impl From<json_patch::PatchError> for AiError {
    fn from(err: json_patch::PatchError) -> Self {
        Self::Serialization(err.to_string())
    }
}

impl From<keyring_core::Error> for AiError {
    fn from(err: keyring_core::Error) -> Self {
        Self::Keychain(err.to_string())
    }
}

impl From<rig_core::ProviderError> for AiError {
    fn from(err: rig_core::ProviderError) -> Self {
        Self::Provider(err.to_string())
    }
}

impl From<rig_agent::completion::PromptError> for AiError {
    fn from(err: rig_agent::completion::PromptError) -> Self {
        Self::Provider(err.to_string())
    }
}

/// Convenience result alias for `opendj-ai` operations.
pub type Result<T> = std::result::Result<T, AiError>;
