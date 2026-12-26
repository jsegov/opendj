//! Shared AI provider, observability trace, span, and eval feedback enums shared across
//! `opendj-db` (SQLite `V3` schema), `opendj-ai`, `opendj-voice`, and desktop IPC.
//!
//! Every enum uses canonical `snake_case` wire strings with explicit `#[serde(rename = "...")]`
//! attributes on acronym variants so `serde`, `specta` TypeScript bindings, SQLite `V3` `CHECK`
//! constraints, and Keychain account conventions never drift.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Configured LLM / AI provider backend identifier.
///
/// Canonical wire strings match `ai_traces.provider` and macOS Keychain account names
/// (`"api_key:<provider>"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiProviderKind {
    /// Google Gemini Developer API (BYOK default).
    #[default]
    Gemini,
    /// Anthropic Messages API.
    Anthropic,
    /// `OpenAI` Responses / Chat Completions API.
    #[serde(rename = "openai")]
    OpenAi,
    /// Local `OpenAI`-compatible server (e.g., Ollama, MLX, llama.cpp).
    #[serde(rename = "local_openai_compat")]
    LocalOpenAiCompat,
    /// Deterministic zero-network scripted mock provider for tests and offline evals.
    Mock,
}

impl AiProviderKind {
    /// All canonical [`AiProviderKind`] variants in declaration order.
    pub const ALL: [Self; 5] = [
        Self::Gemini,
        Self::Anthropic,
        Self::OpenAi,
        Self::LocalOpenAiCompat,
        Self::Mock,
    ];

    /// Returns the canonical `snake_case` wire, SQLite, and Keychain provider identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gemini => "gemini",
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
            Self::LocalOpenAiCompat => "local_openai_compat",
            Self::Mock => "mock",
        }
    }

    /// Parses a canonical wire/DB/Keychain provider string into an [`AiProviderKind`].
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidTraceEnum`] if `value` does not match a known provider.
    pub fn parse_str(value: &str) -> Result<Self, CoreError> {
        match value {
            "gemini" => Ok(Self::Gemini),
            "anthropic" => Ok(Self::Anthropic),
            "openai" => Ok(Self::OpenAi),
            "local_openai_compat" => Ok(Self::LocalOpenAiCompat),
            "mock" => Ok(Self::Mock),
            _ => Err(CoreError::InvalidTraceEnum {
                kind: "AiProviderKind",
                value: value.to_owned(),
            }),
        }
    }

    /// Returns the canonical Keychain account name (`"api_key:<provider>"`) for this provider.
    #[must_use]
    pub const fn keychain_account(self) -> &'static str {
        match self {
            Self::Gemini => "api_key:gemini",
            Self::Anthropic => "api_key:anthropic",
            Self::OpenAi => "api_key:openai",
            Self::LocalOpenAiCompat => "api_key:local_openai_compat",
            Self::Mock => "api_key:mock",
        }
    }
}

impl fmt::Display for AiProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AiProviderKind {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s)
    }
}

/// Top-level product surface that initiated an AI trace (`ai_traces.source`).
///
/// Exact parity with SQLite `V3` `CHECK (source IN ('set_ide','voice','pivot','eval'))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiTraceSource {
    /// Set IDE conversational planning agent (`"set_ide"`).
    #[default]
    #[serde(rename = "set_ide")]
    SetIde,
    /// Set-prep Gemini Live voice copilot (`"voice"`).
    Voice,
    /// Instant Maintain / Vibe-Pivot rationale generation (`"pivot"`).
    Pivot,
    /// Offline evaluation harness replay (`"eval"`).
    Eval,
}

impl AiTraceSource {
    /// All canonical [`AiTraceSource`] variants in declaration order.
    pub const ALL: [Self; 4] = [Self::SetIde, Self::Voice, Self::Pivot, Self::Eval];

    /// Returns the canonical `snake_case` SQLite `V3` and JSON wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SetIde => "set_ide",
            Self::Voice => "voice",
            Self::Pivot => "pivot",
            Self::Eval => "eval",
        }
    }

    /// Parses a canonical SQLite/JSON trace source string.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidTraceEnum`] for unrecognized values.
    pub fn parse_str(value: &str) -> Result<Self, CoreError> {
        match value {
            "set_ide" => Ok(Self::SetIde),
            "voice" => Ok(Self::Voice),
            "pivot" => Ok(Self::Pivot),
            "eval" => Ok(Self::Eval),
            _ => Err(CoreError::InvalidTraceEnum {
                kind: "AiTraceSource",
                value: value.to_owned(),
            }),
        }
    }
}

impl fmt::Display for AiTraceSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AiTraceSource {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s)
    }
}

/// Terminal outcome status of a persisted AI trace (`ai_traces.status`).
///
/// Exact parity with SQLite `V3` `CHECK (status IN ('ok','error','cancelled'))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiTraceStatus {
    /// Trace completed without terminal failure (`"ok"`).
    #[default]
    Ok,
    /// Trace ended with a provider, tool, or internal error (`"error"`).
    Error,
    /// Trace was aborted by the user or timeout cancellation (`"cancelled"`).
    Cancelled,
}

impl AiTraceStatus {
    /// All canonical [`AiTraceStatus`] variants in declaration order.
    pub const ALL: [Self; 3] = [Self::Ok, Self::Error, Self::Cancelled];

    /// Returns the canonical `snake_case` SQLite `V3` and JSON wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Error => "error",
            Self::Cancelled => "cancelled",
        }
    }

    /// Parses a canonical SQLite/JSON trace status string.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidTraceEnum`] for unrecognized values.
    pub fn parse_str(value: &str) -> Result<Self, CoreError> {
        match value {
            "ok" => Ok(Self::Ok),
            "error" => Ok(Self::Error),
            "cancelled" => Ok(Self::Cancelled),
            _ => Err(CoreError::InvalidTraceEnum {
                kind: "AiTraceStatus",
                value: value.to_owned(),
            }),
        }
    }
}

impl fmt::Display for AiTraceStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AiTraceStatus {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s)
    }
}

/// Structural span category within an AI trace (`ai_trace_spans.span_kind`).
///
/// Exact parity with SQLite `V3`
/// `CHECK (span_kind IN ('agent_turn','llm_call','tool_call','subagent','voice_turn','lint_check'))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiSpanKind {
    /// Root or multi-step orchestrator turn (`"agent_turn"`).
    AgentTurn,
    /// Individual LLM completion or streaming inference request (`"llm_call"`).
    #[serde(rename = "llm_call")]
    LlmCall,
    /// Function/tool invocation dispatched by the agent (`"tool_call"`).
    ToolCall,
    /// Bounded parallel fan-out subagent execution (`"subagent"`).
    Subagent,
    /// Voice copilot PTT / hands-free turn (`"voice_turn"`).
    VoiceTurn,
    /// Deterministic Rust `opendj-planner` lint pass (`"lint_check"`).
    LintCheck,
}

impl AiSpanKind {
    /// All canonical [`AiSpanKind`] variants in declaration order.
    pub const ALL: [Self; 6] = [
        Self::AgentTurn,
        Self::LlmCall,
        Self::ToolCall,
        Self::Subagent,
        Self::VoiceTurn,
        Self::LintCheck,
    ];

    /// Returns the canonical `snake_case` SQLite `V3` and JSON wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AgentTurn => "agent_turn",
            Self::LlmCall => "llm_call",
            Self::ToolCall => "tool_call",
            Self::Subagent => "subagent",
            Self::VoiceTurn => "voice_turn",
            Self::LintCheck => "lint_check",
        }
    }

    /// Parses a canonical SQLite/JSON span kind string.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidTraceEnum`] for unrecognized values.
    pub fn parse_str(value: &str) -> Result<Self, CoreError> {
        match value {
            "agent_turn" => Ok(Self::AgentTurn),
            "llm_call" => Ok(Self::LlmCall),
            "tool_call" => Ok(Self::ToolCall),
            "subagent" => Ok(Self::Subagent),
            "voice_turn" => Ok(Self::VoiceTurn),
            "lint_check" => Ok(Self::LintCheck),
            _ => Err(CoreError::InvalidTraceEnum {
                kind: "AiSpanKind",
                value: value.to_owned(),
            }),
        }
    }
}

impl fmt::Display for AiSpanKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AiSpanKind {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s)
    }
}

/// Terminal outcome status of an individual span (`ai_trace_spans.status`).
///
/// Exact parity with SQLite `V3` `CHECK (status IN ('ok','error','cancelled','skipped'))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiSpanStatus {
    /// Span succeeded (`"ok"`).
    #[default]
    Ok,
    /// Span failed with an error (`"error"`).
    Error,
    /// Span was cancelled prior to completion (`"cancelled"`).
    Cancelled,
    /// Span was intentionally skipped by policy or hook (`"skipped"`).
    Skipped,
}

impl AiSpanStatus {
    /// All canonical [`AiSpanStatus`] variants in declaration order.
    pub const ALL: [Self; 4] = [Self::Ok, Self::Error, Self::Cancelled, Self::Skipped];

    /// Returns the canonical `snake_case` SQLite `V3` and JSON wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Error => "error",
            Self::Cancelled => "cancelled",
            Self::Skipped => "skipped",
        }
    }

    /// Parses a canonical SQLite/JSON span status string.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidTraceEnum`] for unrecognized values.
    pub fn parse_str(value: &str) -> Result<Self, CoreError> {
        match value {
            "ok" => Ok(Self::Ok),
            "error" => Ok(Self::Error),
            "cancelled" => Ok(Self::Cancelled),
            "skipped" => Ok(Self::Skipped),
            _ => Err(CoreError::InvalidTraceEnum {
                kind: "AiSpanStatus",
                value: value.to_owned(),
            }),
        }
    }
}

impl fmt::Display for AiSpanStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AiSpanStatus {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s)
    }
}

/// Structured user triage tag stored in `ai_trace_feedback.tags_json` and exported JSONL eval cases.
///
/// Freeform human notes accompany tags in `ai_trace_feedback.note`; unknown custom tag strings can
/// map losslessly to [`AiFeedbackTag::Other`] via [`AiFeedbackTag::parse_str_lossy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AiFeedbackTag {
    /// Selected tracks or sonic direction did not match the requested vibe (`"wrong_vibe"`).
    WrongVibe,
    /// Proposed transition overlapped competing vocals (`"vocal_clash"`).
    VocalClash,
    /// Proposed bridge path sounded abrupt or unnatural (`"bad_bridge"`).
    BadBridge,
    /// Agent violated an explicit user constraint or pinned slot (`"ignored_constraint"`).
    IgnoredConstraint,
    /// Proposed transition recipe or blend point worked exceptionally well (`"great_transition"`).
    GreatTransition,
    /// Set energy arc and macro pacing felt strong (`"good_pacing"`).
    GoodPacing,
    /// Uncategorized or custom feedback accompanied by a freeform note (`"other"`).
    Other,
}

impl AiFeedbackTag {
    /// All canonical [`AiFeedbackTag`] variants in declaration order.
    pub const ALL: [Self; 7] = [
        Self::WrongVibe,
        Self::VocalClash,
        Self::BadBridge,
        Self::IgnoredConstraint,
        Self::GreatTransition,
        Self::GoodPacing,
        Self::Other,
    ];

    /// Returns the canonical `snake_case` JSON wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WrongVibe => "wrong_vibe",
            Self::VocalClash => "vocal_clash",
            Self::BadBridge => "bad_bridge",
            Self::IgnoredConstraint => "ignored_constraint",
            Self::GreatTransition => "great_transition",
            Self::GoodPacing => "good_pacing",
            Self::Other => "other",
        }
    }

    /// Parses a canonical feedback tag string strictly.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidTraceEnum`] for unrecognized values.
    pub fn parse_str(value: &str) -> Result<Self, CoreError> {
        match value {
            "wrong_vibe" => Ok(Self::WrongVibe),
            "vocal_clash" => Ok(Self::VocalClash),
            "bad_bridge" => Ok(Self::BadBridge),
            "ignored_constraint" => Ok(Self::IgnoredConstraint),
            "great_transition" => Ok(Self::GreatTransition),
            "good_pacing" => Ok(Self::GoodPacing),
            "other" => Ok(Self::Other),
            _ => Err(CoreError::InvalidTraceEnum {
                kind: "AiFeedbackTag",
                value: value.to_owned(),
            }),
        }
    }

    /// Parses a feedback tag string, mapping unrecognized custom labels to [`Self::Other`].
    #[must_use]
    pub fn parse_str_lossy(value: &str) -> Self {
        Self::parse_str(value).unwrap_or(Self::Other)
    }

    /// Returns `true` for positive-signal triage tags (`GreatTransition`, `GoodPacing`).
    #[must_use]
    pub const fn is_positive(self) -> bool {
        matches!(self, Self::GreatTransition | Self::GoodPacing)
    }
}

impl fmt::Display for AiFeedbackTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AiFeedbackTag {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_str(s)
    }
}
