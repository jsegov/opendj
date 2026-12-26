//! Non-secret runtime configuration for the `OpenDJ` Set IDE AI agent and voice model settings.
//!
//! Raw API keys are strictly excluded from [`AiRuntimeConfig`] and live exclusively in
//! [`crate::secrets::SecretStore`].

use std::time::Duration;

use opendj_core::AiProviderKind;
use serde::{Deserialize, Serialize};

use crate::error::{AiError, Result};

/// Default primary reasoning model for root Set IDE agent planning (Gemini 4 Neon BYOK default).
pub const DEFAULT_PRIMARY_MODEL: &str = "gemini-4-neon";

/// Default thinking effort for the primary Set IDE agent (`medium` balances depth & speed on Neon).
pub const DEFAULT_PRIMARY_THINKING_LEVEL: AiThinkingLevel = AiThinkingLevel::Medium;

/// Default fast model for bounded parallel subagent fan-out (Gemini Helium: recipes, rationales,
/// critics).
pub const DEFAULT_FAST_MODEL: &str = "gemini-helium";

/// Default thinking effort for fast parallel fan-out subagents (`low` keeps subagents snappy).
pub const DEFAULT_FAST_THINKING_LEVEL: AiThinkingLevel = AiThinkingLevel::Low;

/// Default real-time voice copilot model (Phase 3 Gemini Live production audio model).
pub const DEFAULT_VOICE_MODEL: &str = "gemini-live-1";

/// Configurable reasoning / thinking effort tier mapped to Rig's `GenerationOptions::reasoning`
/// (e.g., Gemini `generationConfig.thinkingConfig.thinkingLevel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiThinkingLevel {
    /// Defer to the provider / model default thinking level without sending an explicit override.
    #[default]
    Default,
    /// Minimal reasoning for fastest latency (supported on `gemini-helium` / Flash-Lite, NOT Neon).
    Minimal,
    /// Low reasoning effort (fast interactive planning & parallel fan-out).
    Low,
    /// Medium reasoning effort (balanced default for `gemini-4-neon` Set IDE orchestration).
    Medium,
    /// High reasoning effort for complex multi-step sets.
    High,
    /// Extra-high reasoning effort (supported on Gemini 4 Neon / Helium).
    #[serde(rename = "xhigh")]
    XHigh,
}

impl AiThinkingLevel {
    /// All canonical variants in declaration order.
    pub const ALL: [Self; 6] = [
        Self::Default,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
    ];

    /// Converts this configured thinking level into a `rig-core` [`rig_core::completion::Effort`]
    /// override (`None` for [`Self::Default`]).
    #[must_use]
    pub const fn to_rig_effort(self) -> Option<rig_core::completion::Effort> {
        match self {
            Self::Default => None,
            Self::Minimal => Some(rig_core::completion::Effort::Minimal),
            Self::Low => Some(rig_core::completion::Effort::Low),
            Self::Medium => Some(rig_core::completion::Effort::Medium),
            Self::High => Some(rig_core::completion::Effort::High),
            Self::XHigh => Some(rig_core::completion::Effort::XHigh),
        }
    }

    /// Returns the canonical wire string (`"default"`, `"minimal"`, `"low"`, `"medium"`, `"high"`,
    /// `"xhigh"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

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
    /// Reasoning / thinking effort level for the root Set IDE agent (`medium` default on Neon).
    #[serde(default = "default_primary_thinking_level")]
    pub primary_thinking_level: AiThinkingLevel,
    /// Fast model used by bounded `JoinSet` parallel fan-out subagents.
    #[serde(default = "default_fast_model")]
    pub fast_model: String,
    /// Reasoning / thinking effort level for parallel fan-out subagents (`low` default on Helium).
    #[serde(default = "default_fast_thinking_level")]
    pub fast_thinking_level: AiThinkingLevel,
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

const fn default_primary_thinking_level() -> AiThinkingLevel {
    DEFAULT_PRIMARY_THINKING_LEVEL
}

fn default_fast_model() -> String {
    DEFAULT_FAST_MODEL.to_owned()
}

const fn default_fast_thinking_level() -> AiThinkingLevel {
    DEFAULT_FAST_THINKING_LEVEL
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
            primary_thinking_level: default_primary_thinking_level(),
            fast_model: default_fast_model(),
            fast_thinking_level: default_fast_thinking_level(),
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
            primary_thinking_level: AiThinkingLevel::Default,
            fast_model: "mock-fast".to_owned(),
            fast_thinking_level: AiThinkingLevel::Default,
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

    /// Validates model names and URL hygiene (rejecting embedded credentials on `base_url` and
    /// `otlp_endpoint`).
    ///
    /// # Errors
    /// Returns [`AiError::Provider`] if required model names are blank or `base_url` /
    /// `otlp_endpoint` are empty when set or contain unsafe embedded credentials/query tokens.
    pub fn validate(&self) -> Result<()> {
        if self.primary_model.trim().is_empty() {
            return Err(AiError::Provider(
                "primary_model must not be empty".to_owned(),
            ));
        }
        if self.fast_model.trim().is_empty() {
            return Err(AiError::Provider("fast_model must not be empty".to_owned()));
        }
        if self.provider == AiProviderKind::Gemini {
            validate_gemini_thinking_level(
                "primary_thinking_level",
                &self.primary_model,
                self.primary_thinking_level,
            )?;
            validate_gemini_thinking_level(
                "fast_thinking_level",
                &self.fast_model,
                self.fast_thinking_level,
            )?;
        }
        if let Some(url) = &self.base_url {
            validate_non_secret_endpoint("base_url", url)?;
        }
        if let Some(endpoint) = &self.otlp_endpoint {
            validate_non_secret_endpoint("otlp_endpoint", endpoint)?;
        }
        Ok(())
    }
}

fn validate_gemini_thinking_level(
    field_name: &str,
    model_name: &str,
    level: AiThinkingLevel,
) -> Result<()> {
    let lower = model_name.trim().to_ascii_lowercase();
    let disallows_minimal = lower.starts_with("gemini-4-neon")
        || lower.starts_with("gemini-4-carbon")
        || lower.starts_with("gemini-4-argon")
        || lower.starts_with("gemini-4-hydrogen");
    if disallows_minimal && level == AiThinkingLevel::Minimal {
        return Err(AiError::Provider(format!(
            "{field_name}='minimal' is not supported by '{model_name}'; choose 'low', 'medium', 'high', 'xhigh', or 'default'"
        )));
    }
    Ok(())
}

fn validate_non_secret_endpoint(field_name: &str, raw_url: &str) -> Result<()> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return Err(AiError::Provider(format!(
            "{field_name} must not be empty when set"
        )));
    }
    if url_has_embedded_credentials(trimmed) {
        return Err(AiError::Provider(format!(
            "{field_name} must not embed raw API keys, credentials, or query tokens"
        )));
    }
    Ok(())
}

fn url_has_embedded_credentials(trimmed_url: &str) -> bool {
    if let Some((_, after_scheme)) = trimmed_url.split_once("://") {
        let authority = after_scheme
            .split(['/', '?', '#'])
            .next()
            .unwrap_or(after_scheme);
        if authority.contains('@') {
            return true;
        }
    }
    let lower = trimmed_url.to_ascii_lowercase();
    lower.contains("key=")
        || lower.contains("api_key=")
        || lower.contains("apikey=")
        || lower.contains("token=")
        || lower.contains("secret=")
        || lower.contains("password=")
        || lower.contains("auth=")
        || lower.contains("authorization=")
}

#[cfg(test)]
mod tests {
    use super::{
        AiRuntimeConfig, AiThinkingLevel, DEFAULT_FAST_MODEL, DEFAULT_FAST_THINKING_LEVEL,
        DEFAULT_PRIMARY_MODEL, DEFAULT_PRIMARY_THINKING_LEVEL, DEFAULT_VOICE_MODEL,
    };

    #[test]
    fn default_config_uses_gemini4_neon_helium_and_live1() {
        let cfg = AiRuntimeConfig::default();
        assert_eq!(cfg.primary_model, DEFAULT_PRIMARY_MODEL);
        assert_eq!(cfg.primary_model, "gemini-4-neon");
        assert_eq!(cfg.primary_thinking_level, DEFAULT_PRIMARY_THINKING_LEVEL);
        assert_eq!(cfg.primary_thinking_level, AiThinkingLevel::Medium);
        assert_eq!(cfg.fast_model, DEFAULT_FAST_MODEL);
        assert_eq!(cfg.fast_model, "gemini-helium");
        assert_eq!(cfg.fast_thinking_level, DEFAULT_FAST_THINKING_LEVEL);
        assert_eq!(cfg.fast_thinking_level, AiThinkingLevel::Low);
        assert_eq!(cfg.voice_model, DEFAULT_VOICE_MODEL);
        assert_eq!(cfg.voice_model, "gemini-live-1");
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn validate_rejects_minimal_thinking_on_gemini4_neon_but_allows_on_helium() {
        let bad_neon = AiRuntimeConfig {
            primary_thinking_level: AiThinkingLevel::Minimal,
            ..AiRuntimeConfig::default()
        };
        assert!(bad_neon.validate().is_err());

        let good_helium = AiRuntimeConfig {
            primary_thinking_level: AiThinkingLevel::Low,
            fast_thinking_level: AiThinkingLevel::Minimal,
            ..AiRuntimeConfig::default()
        };
        assert!(good_helium.validate().is_ok());
    }

    #[test]
    fn validate_accepts_clean_base_url_and_otlp_endpoint() {
        let cfg = AiRuntimeConfig {
            base_url: Some("https://generativelanguage.googleapis.com".to_owned()),
            otlp_endpoint: Some("http://127.0.0.1:4318/v1/traces".to_owned()),
            ..AiRuntimeConfig::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn validate_rejects_embedded_credentials_in_otlp_endpoint_and_base_url() {
        let bad_urls = [
            "   ",
            "http://127.0.0.1:4318/v1/traces?key=test-fake-otlp-query-key-001",
            "http://127.0.0.1:4318/v1/traces?api_key=sk-secret",
            "http://127.0.0.1:4318/v1/traces?foo=1&token=bearer-secret",
            "https://otlp.example.com/v1/traces?APIKEY=secret",
            "https://otlp.example.com/v1/traces?secret=top-secret",
            "https://pk-123:sk-456@otlp.example.com/v1/traces",
        ];

        for bad in bad_urls {
            let otlp_cfg = AiRuntimeConfig {
                otlp_endpoint: Some(bad.to_owned()),
                ..AiRuntimeConfig::default()
            };
            assert!(
                otlp_cfg.validate().is_err(),
                "expected otlp_endpoint '{bad}' to be rejected"
            );

            let base_cfg = AiRuntimeConfig {
                base_url: Some(bad.to_owned()),
                ..AiRuntimeConfig::default()
            };
            assert!(
                base_cfg.validate().is_err(),
                "expected base_url '{bad}' to be rejected"
            );
        }
    }
}
