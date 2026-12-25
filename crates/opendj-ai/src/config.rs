//! Non-secret runtime configuration for the `OpenDJ` Set IDE AI agent and voice model settings.
//!
//! Raw API keys are strictly excluded from [`AiRuntimeConfig`] and live exclusively in
//! [`crate::secrets::SecretStore`].

use std::time::Duration;

use opendj_core::AiProviderKind;
use serde::{Deserialize, Serialize};

use crate::error::{AiError, Result};

/// Default primary reasoning model for root Set IDE agent planning (Gemini BYOK default).
pub const DEFAULT_PRIMARY_MODEL: &str = "gemini-2.5-pro";

/// Default fast model for bounded parallel subagent fan-out (recipes, rationales, critics).
pub const DEFAULT_FAST_MODEL: &str = "gemini-2.5-flash";

/// Default real-time voice copilot model (Phase 3 Gemini Live native audio).
pub const DEFAULT_VOICE_MODEL: &str = "gemini-2.5-flash-native-audio-preview-12-2025";

/// Hard upper bound on concurrent fan-out subagents (`JoinSet` + `Semaphore`).
pub const MAX_SUBAGENT_CONCURRENCY: usize = 5;

/// Default bounded fan-out concurrency permit count (`5`).
pub const DEFAULT_MAX_FANOUT_CONCURRENCY: usize = MAX_SUBAGENT_CONCURRENCY;

/// Default per-subagent timeout in seconds (`15 s`).
pub const DEFAULT_FANOUT_TIMEOUT_SECS: u64 = 15;

/// Default maximum Rig multi-turn tool iterations per root Set IDE prompt.
pub const DEFAULT_MAX_AGENT_TURNS: usize = 12;

/// Default Gemini API root URL re-exported from `rig-core`.
pub const GEMINI_API_BASE_URL: &str = rig_core::providers::gemini::BASE_URL;

/// Non-secret runtime configuration for `opendj-ai`.
///
/// Safe to serialize into desktop preferences or logs because raw API credentials are never
/// stored in this structure (only resolved transiently through [`crate::secrets::SecretStore`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiRuntimeConfig {
    /// Active LLM provider backend (defaults to [`AiProviderKind::Gemini`]).
    #[serde(default)]
    pub provider: AiProviderKind,
    /// Primary model used by the root Set IDE orchestrator loop.
    #[serde(default = "default_primary_model")]
    pub primary_model: String,
    /// Fast model used by bounded `JoinSet` parallel fan-out subagents.
    #[serde(default = "default_fast_model")]
    pub fast_model: String,
    /// Voice model identifier reserved for Phase 3 Gemini Live set-prep voice sessions.
    #[serde(default = "default_voice_model")]
    pub voice_model: String,
    /// Optional custom API base URL (e.g., local Ollama/MLX server or regional gateway).
    #[serde(default)]
    pub base_url: Option<String>,
    /// Whether Gemini explicit context caching (`cachedContents`) is enabled when supported.
    #[serde(default = "default_true")]
    pub enable_context_cache: bool,
    /// Optional OpenTelemetry OTLP/HTTP trace endpoint (e.g., Arize Phoenix / Langfuse / Jaeger).
    #[serde(default)]
    pub otlp_endpoint: Option<String>,
    /// Bounded parallel subagent concurrency (`1..=5`, defaults to `5`).
    #[serde(default = "default_max_fanout_concurrency")]
    pub max_fanout_concurrency: usize,
    /// Per-subagent timeout in seconds (defaults to `15`).
    #[serde(default = "default_fanout_timeout_secs")]
    pub fanout_timeout_secs: u64,
    /// Maximum multi-turn completion/tool cycles permitted per root turn (defaults to `12`).
    #[serde(default = "default_max_agent_turns")]
    pub max_agent_turns: usize,
    /// Opt-in content telemetry on Rig `gen_ai.*` spans (`false` by default for secret hygiene).
    #[serde(default)]
    pub record_content_telemetry: bool,
}

fn default_primary_model() -> String {
    DEFAULT_PRIMARY_MODEL.to_owned()
}

fn default_fast_model() -> String {
    DEFAULT_FAST_MODEL.to_owned()
}

fn default_voice_model() -> String {
    DEFAULT_VOICE_MODEL.to_owned()
}

const fn default_true() -> bool {
    true
}

const fn default_max_fanout_concurrency() -> usize {
    DEFAULT_MAX_FANOUT_CONCURRENCY
}

const fn default_fanout_timeout_secs() -> u64 {
    DEFAULT_FANOUT_TIMEOUT_SECS
}

const fn default_max_agent_turns() -> usize {
    DEFAULT_MAX_AGENT_TURNS
}

impl Default for AiRuntimeConfig {
    fn default() -> Self {
        Self {
            provider: AiProviderKind::Gemini,
            primary_model: default_primary_model(),
            fast_model: default_fast_model(),
            voice_model: default_voice_model(),
            base_url: None,
            enable_context_cache: true,
            otlp_endpoint: None,
            max_fanout_concurrency: DEFAULT_MAX_FANOUT_CONCURRENCY,
            fanout_timeout_secs: DEFAULT_FANOUT_TIMEOUT_SECS,
            max_agent_turns: DEFAULT_MAX_AGENT_TURNS,
            record_content_telemetry: false,
        }
    }
}

impl AiRuntimeConfig {
    /// Returns a validated mock configuration for zero-network CI tests and offline evals.
    #[must_use]
    pub fn mock() -> Self {
        Self {
            provider: AiProviderKind::Mock,
            primary_model: "mock-primary".to_owned(),
            fast_model: "mock-fast".to_owned(),
            voice_model: "mock-voice".to_owned(),
            base_url: None,
            enable_context_cache: false,
            otlp_endpoint: None,
            max_fanout_concurrency: DEFAULT_MAX_FANOUT_CONCURRENCY,
            fanout_timeout_secs: DEFAULT_FANOUT_TIMEOUT_SECS,
            max_agent_turns: DEFAULT_MAX_AGENT_TURNS,
            record_content_telemetry: false,
        }
    }

    /// Returns the effective bounded fan-out concurrency clamped to `1..=5`.
    #[must_use]
    pub fn effective_fanout_concurrency(&self) -> usize {
        self.max_fanout_concurrency
            .clamp(1, MAX_SUBAGENT_CONCURRENCY)
    }

    /// Returns the per-subagent timeout duration (clamped to at least `1 s`).
    #[must_use]
    pub fn fanout_timeout(&self) -> Duration {
        Duration::from_secs(self.fanout_timeout_secs.max(1))
    }

    /// Validates model names and URL hygiene (rejecting embedded query credentials).
    ///
    /// # Errors
    /// Returns [`AiError::Provider`] if required model names are blank or `base_url` contains
    /// unsafe credential query parameters.
    pub fn validate(&self) -> Result<()> {
        if self.primary_model.trim().is_empty() {
            return Err(AiError::Provider(
                "primary_model must not be empty".to_owned(),
            ));
        }
        if self.fast_model.trim().is_empty() {
            return Err(AiError::Provider("fast_model must not be empty".to_owned()));
        }
        if let Some(url) = &self.base_url {
            let trimmed = url.trim();
            if trimmed.is_empty() {
                return Err(AiError::Provider(
                    "base_url must not be empty when set".to_owned(),
                ));
            }
            let lower = trimmed.to_ascii_lowercase();
            if lower.contains("key=") || lower.contains("api_key=") || lower.contains("token=") {
                return Err(AiError::Provider(
                    "base_url must not embed raw API keys or query tokens".to_owned(),
                ));
            }
        }
        Ok(())
    }
}
