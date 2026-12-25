//! Phase-2 AI observability trace waterfall, span, user `👍/👎` triage feedback, and JSONL eval
//! case export DTOs annotated with `specta::Type`.
//!
//! Every enum variant containing acronyms carries an explicit `#[serde(rename = "...")]` verified
//! against generated `apps/desktop/src/bindings.ts` by `assert_serde_specta_enum_parity`.

use opendj_core::{
    AiFeedbackTag, AiProviderKind, AiSpanKind, AiSpanStatus, AiTraceSource, AiTraceStatus,
};
use opendj_db::{
    AiTraceDetail, AiTraceFeedbackRecord, AiTraceFilter, AiTraceSpanRecord, AiTraceSummary,
};
use serde::{Deserialize, Serialize};
use specta::Type;

// ============================================================================
// Canonical AI Provider, Trace, Span & Feedback Enums
// ============================================================================

/// Configured AI/LLM provider backend identifier matching `ai_traces.provider` and macOS
/// Keychain account names (`"api_key:<provider>"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum AiProviderKindDto {
    /// Google Gemini Developer API (BYOK default).
    #[default]
    Gemini,
    /// Anthropic Messages API.
    Anthropic,
    /// `OpenAI` Responses / Chat Completions API.
    #[serde(rename = "openai")]
    OpenAi,
    /// Local `OpenAI`-compatible server (Ollama, MLX, llama.cpp).
    #[serde(rename = "local_openai_compat")]
    LocalOpenAiCompat,
    /// Deterministic zero-network scripted mock provider for tests and offline evals.
    Mock,
}

impl From<AiProviderKind> for AiProviderKindDto {
    fn from(value: AiProviderKind) -> Self {
        match value {
            AiProviderKind::Gemini => Self::Gemini,
            AiProviderKind::Anthropic => Self::Anthropic,
            AiProviderKind::OpenAi => Self::OpenAi,
            AiProviderKind::LocalOpenAiCompat => Self::LocalOpenAiCompat,
            AiProviderKind::Mock => Self::Mock,
        }
    }
}

impl From<AiProviderKindDto> for AiProviderKind {
    fn from(value: AiProviderKindDto) -> Self {
        match value {
            AiProviderKindDto::Gemini => Self::Gemini,
            AiProviderKindDto::Anthropic => Self::Anthropic,
            AiProviderKindDto::OpenAi => Self::OpenAi,
            AiProviderKindDto::LocalOpenAiCompat => Self::LocalOpenAiCompat,
            AiProviderKindDto::Mock => Self::Mock,
        }
    }
}

/// Top-level product surface that initiated an AI trace (`ai_traces.source`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum AiTraceSourceDto {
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

impl From<AiTraceSource> for AiTraceSourceDto {
    fn from(value: AiTraceSource) -> Self {
        match value {
            AiTraceSource::SetIde => Self::SetIde,
            AiTraceSource::Voice => Self::Voice,
            AiTraceSource::Pivot => Self::Pivot,
            AiTraceSource::Eval => Self::Eval,
        }
    }
}

impl From<AiTraceSourceDto> for AiTraceSource {
    fn from(value: AiTraceSourceDto) -> Self {
        match value {
            AiTraceSourceDto::SetIde => Self::SetIde,
            AiTraceSourceDto::Voice => Self::Voice,
            AiTraceSourceDto::Pivot => Self::Pivot,
            AiTraceSourceDto::Eval => Self::Eval,
        }
    }
}

/// Terminal outcome status of a persisted AI trace (`ai_traces.status`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum AiTraceStatusDto {
    /// Trace completed without terminal failure (`"ok"`).
    #[default]
    Ok,
    /// Trace ended with a provider, tool, or internal error (`"error"`).
    Error,
    /// Trace was aborted by the user or timeout cancellation (`"cancelled"`).
    Cancelled,
}

impl From<AiTraceStatus> for AiTraceStatusDto {
    fn from(value: AiTraceStatus) -> Self {
        match value {
            AiTraceStatus::Ok => Self::Ok,
            AiTraceStatus::Error => Self::Error,
            AiTraceStatus::Cancelled => Self::Cancelled,
        }
    }
}

impl From<AiTraceStatusDto> for AiTraceStatus {
    fn from(value: AiTraceStatusDto) -> Self {
        match value {
            AiTraceStatusDto::Ok => Self::Ok,
            AiTraceStatusDto::Error => Self::Error,
            AiTraceStatusDto::Cancelled => Self::Cancelled,
        }
    }
}

/// Structural span category within an AI trace (`ai_trace_spans.span_kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum AiSpanKindDto {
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

impl From<AiSpanKind> for AiSpanKindDto {
    fn from(value: AiSpanKind) -> Self {
        match value {
            AiSpanKind::AgentTurn => Self::AgentTurn,
            AiSpanKind::LlmCall => Self::LlmCall,
            AiSpanKind::ToolCall => Self::ToolCall,
            AiSpanKind::Subagent => Self::Subagent,
            AiSpanKind::VoiceTurn => Self::VoiceTurn,
            AiSpanKind::LintCheck => Self::LintCheck,
        }
    }
}

/// Terminal outcome status of an individual trace span (`ai_trace_spans.status`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum AiSpanStatusDto {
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

impl From<AiSpanStatus> for AiSpanStatusDto {
    fn from(value: AiSpanStatus) -> Self {
        match value {
            AiSpanStatus::Ok => Self::Ok,
            AiSpanStatus::Error => Self::Error,
            AiSpanStatus::Cancelled => Self::Cancelled,
            AiSpanStatus::Skipped => Self::Skipped,
        }
    }
}

/// Structured user triage tag stored in `ai_trace_feedback.tags_json` and JSONL eval cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum AiFeedbackTagDto {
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

impl From<AiFeedbackTag> for AiFeedbackTagDto {
    fn from(value: AiFeedbackTag) -> Self {
        match value {
            AiFeedbackTag::WrongVibe => Self::WrongVibe,
            AiFeedbackTag::VocalClash => Self::VocalClash,
            AiFeedbackTag::BadBridge => Self::BadBridge,
            AiFeedbackTag::IgnoredConstraint => Self::IgnoredConstraint,
            AiFeedbackTag::GreatTransition => Self::GreatTransition,
            AiFeedbackTag::GoodPacing => Self::GoodPacing,
            AiFeedbackTag::Other => Self::Other,
        }
    }
}

impl From<AiFeedbackTagDto> for AiFeedbackTag {
    fn from(value: AiFeedbackTagDto) -> Self {
        match value {
            AiFeedbackTagDto::WrongVibe => Self::WrongVibe,
            AiFeedbackTagDto::VocalClash => Self::VocalClash,
            AiFeedbackTagDto::BadBridge => Self::BadBridge,
            AiFeedbackTagDto::IgnoredConstraint => Self::IgnoredConstraint,
            AiFeedbackTagDto::GreatTransition => Self::GreatTransition,
            AiFeedbackTagDto::GoodPacing => Self::GoodPacing,
            AiFeedbackTagDto::Other => Self::Other,
        }
    }
}

// ============================================================================
// Trace Summary, Span, Feedback & Detail DTOs
// ============================================================================

/// Summary row for a persisted SQLite `V3` AI trace returned by `list_ai_traces`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct AiTraceSummaryDto {
    /// Unique trace identifier (`UUIDv4` or 128-bit `OTel` hex).
    pub trace_id: String,
    /// Product surface that originated the trace.
    pub source: AiTraceSourceDto,
    /// Optional owning `set_plans.id`.
    pub plan_id: Option<String>,
    /// Optional conversation turn identifier.
    pub turn_id: Option<String>,
    /// LLM provider backend kind.
    pub provider: AiProviderKindDto,
    /// Model identifier (e.g., `"gemini-2.5-pro"`).
    pub model: String,
    /// Terminal trace outcome status.
    pub status: AiTraceStatusDto,
    /// Redacted short prompt summary.
    pub prompt_summary: String,
    /// SHA-256 hex digest of active `StyleProfile` + library/set snapshot.
    pub context_hash: String,
    /// Total prompt/input tokens.
    pub input_tokens: u64,
    /// Total completion/output tokens.
    pub output_tokens: u64,
    /// Prompt tokens served from provider context cache.
    pub cached_tokens: u64,
    /// End-to-end wall-clock latency in milliseconds.
    pub latency_ms: u64,
    /// Blocking lint error count before the agent turn / auto-repair pass.
    pub lint_errors_before: u32,
    /// Blocking lint error count after the agent turn / auto-repair pass.
    pub lint_errors_after: u32,
    /// Optional redacted terminal error message.
    pub error_message: Option<String>,
    /// Trace start timestamp (Unix milliseconds).
    pub started_at: i64,
    /// Trace completion timestamp (Unix milliseconds).
    pub ended_at: i64,
    /// Count of persisted child spans belonging to this trace.
    pub span_count: u32,
    /// Count of user `👍/👎` feedback rows recorded against this trace.
    pub feedback_count: u32,
    /// Most recent user rating (`1` = thumbs up, `-1` = thumbs down, or `null`).
    pub latest_rating: Option<i32>,
}

impl From<AiTraceSummary> for AiTraceSummaryDto {
    fn from(t: AiTraceSummary) -> Self {
        Self {
            trace_id: t.trace_id,
            source: t.source.into(),
            plan_id: t.plan_id,
            turn_id: t.turn_id,
            provider: t.provider.into(),
            model: t.model,
            status: t.status.into(),
            prompt_summary: t.prompt_summary,
            context_hash: t.context_hash,
            input_tokens: t.input_tokens,
            output_tokens: t.output_tokens,
            cached_tokens: t.cached_tokens,
            latency_ms: t.latency_ms,
            lint_errors_before: t.lint_errors_before,
            lint_errors_after: t.lint_errors_after,
            error_message: t.error_message,
            started_at: t.started_at,
            ended_at: t.ended_at,
            span_count: t.span_count,
            feedback_count: t.feedback_count,
            latest_rating: t.latest_rating.map(i32::from),
        }
    }
}

/// Persisted child span row inside [`AiTraceDetailDto`] for waterfall inspection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct AiTraceSpanDto {
    /// Unique span identifier.
    pub span_id: String,
    /// Owning trace identifier.
    pub trace_id: String,
    /// Optional parent span identifier linking tool calls and bounded `JoinSet` fan-out subagents.
    pub parent_span_id: Option<String>,
    /// Structural span kind (`agent_turn`, `llm_call`, `tool_call`, `subagent`, `voice_turn`, `lint_check`).
    pub span_kind: AiSpanKindDto,
    /// Operation name (e.g., `"solve_set_arc"`, `"critic:pacing"`, `"gemini-2.5-pro"`).
    pub name: String,
    /// Terminal span status.
    pub status: AiSpanStatusDto,
    /// Serialized `gen_ai.*` attributes JSON object.
    pub attributes_json: String,
    /// Optional redacted input payload JSON.
    pub input_json: Option<String>,
    /// Optional redacted output payload JSON.
    pub output_json: Option<String>,
    /// Prompt/input tokens attributed to this span.
    pub input_tokens: u64,
    /// Completion/output tokens attributed to this span.
    pub output_tokens: u64,
    /// Span latency in milliseconds.
    pub latency_ms: u64,
    /// Span start timestamp (Unix milliseconds).
    pub started_at: i64,
    /// Span end timestamp (Unix milliseconds).
    pub ended_at: i64,
}

impl From<AiTraceSpanRecord> for AiTraceSpanDto {
    fn from(s: AiTraceSpanRecord) -> Self {
        Self {
            span_id: s.span_id,
            trace_id: s.trace_id,
            parent_span_id: s.parent_span_id,
            span_kind: s.span_kind.into(),
            name: s.name,
            status: s.status.into(),
            attributes_json: s.attributes_json,
            input_json: s.input_json,
            output_json: s.output_json,
            input_tokens: s.input_tokens,
            output_tokens: s.output_tokens,
            latency_ms: s.latency_ms,
            started_at: s.started_at,
            ended_at: s.ended_at,
        }
    }
}

/// Persisted user `👍/👎` triage feedback row for an AI trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct AiTraceFeedbackDto {
    /// Autoincrement SQLite row ID (`ai_trace_feedback.id`).
    pub id: i64,
    /// Owning trace identifier.
    pub trace_id: String,
    /// Binary thumbs rating (`-1` = thumbs down, `1` = thumbs up).
    pub rating: i32,
    /// Structured triage tags.
    pub tags: Vec<AiFeedbackTagDto>,
    /// Redacted freeform user note.
    pub note: String,
    /// Creation timestamp (Unix seconds).
    pub created_at: i64,
}

impl From<AiTraceFeedbackRecord> for AiTraceFeedbackDto {
    fn from(f: AiTraceFeedbackRecord) -> Self {
        Self {
            id: f.id,
            trace_id: f.trace_id,
            rating: i32::from(f.rating),
            tags: f.tags.into_iter().map(AiFeedbackTagDto::from).collect(),
            note: f.note,
            created_at: f.created_at,
        }
    }
}

/// Complete trace waterfall inspection payload returned by `get_ai_trace_detail`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct AiTraceDetailDto {
    /// Top-level trace metadata and summary counters.
    pub trace: AiTraceSummaryDto,
    /// Chronologically ordered spans (`started_at ASC, span_id ASC`).
    pub spans: Vec<AiTraceSpanDto>,
    /// User triage feedback entries ordered newest first.
    pub feedback: Vec<AiTraceFeedbackDto>,
}

impl From<AiTraceDetail> for AiTraceDetailDto {
    fn from(d: AiTraceDetail) -> Self {
        Self {
            trace: d.trace.into(),
            spans: d.spans.into_iter().map(AiTraceSpanDto::from).collect(),
            feedback: d
                .feedback
                .into_iter()
                .map(AiTraceFeedbackDto::from)
                .collect(),
        }
    }
}

// ============================================================================
// Trace Query, Feedback & Eval Export Requests / Results
// ============================================================================

/// Filter & pagination payload for `list_ai_traces`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ListAiTracesRequest {
    /// Optional product surface filter (`set_ide`, `voice`, `pivot`, `eval`).
    pub source: Option<AiTraceSourceDto>,
    /// Optional owning `set_plans.id` filter.
    pub plan_id: Option<String>,
    /// Optional LLM provider filter.
    pub provider: Option<AiProviderKindDto>,
    /// Optional terminal trace status filter.
    pub status: Option<AiTraceStatusDto>,
    /// Optional page limit (defaults to `50` when omitted).
    pub limit: Option<u32>,
    /// Optional row offset.
    pub offset: Option<u32>,
}

impl From<&ListAiTracesRequest> for AiTraceFilter {
    fn from(req: &ListAiTracesRequest) -> Self {
        Self {
            source: req.source.map(AiTraceSource::from),
            plan_id: req.plan_id.clone(),
            provider: req.provider.map(AiProviderKind::from),
            status: req.status.map(AiTraceStatus::from),
            limit: Some(req.limit.map_or(50_usize, |v| (v as usize).clamp(1, 500))),
            offset: req.offset.map(|v| v as usize),
        }
    }
}

/// Request payload for recording user `👍/👎` triage feedback via `submit_trace_feedback`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SubmitTraceFeedbackRequest {
    /// Target `ai_traces.trace_id`.
    pub trace_id: String,
    /// Binary thumbs rating (`-1` = thumbs down, `1` = thumbs up).
    pub rating: i32,
    /// Structured triage tags.
    pub tags: Vec<AiFeedbackTagDto>,
    /// Optional freeform triage note (redacted before persistence).
    pub note: String,
}

/// Request payload for 1-click JSONL eval case export via `export_trace_eval_case`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ExportTraceEvalCaseRequest {
    /// Target `ai_traces.trace_id` to export.
    pub trace_id: String,
    /// Optional local file path where the redacted JSONL line should also be saved/appended.
    pub save_to_path: Option<String>,
}

/// Result returned by `export_trace_eval_case`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ExportTraceEvalCaseResultDto {
    /// Exported trace identifier.
    pub trace_id: String,
    /// Self-contained redacted JSONL line ready for clipboard copy or `opendj_eval` replay.
    pub jsonl_line: String,
    /// Canonical filesystem path written when `save_to_path` was supplied.
    pub saved_path: Option<String>,
}
