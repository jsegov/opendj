//! Rig-native observability hook ([`OpenDjTraceHook`]), SQLite `V3` trace sink ([`DbTraceSink`]),
//! typed UI streaming events ([`AgentStreamEvent`]), and opt-in OpenTelemetry OTLP export
//! (`#[cfg(feature = "otel")]`).
//!
//! Every persisted trace, span, log line, and stream delta passes through [`SecretRedactor`] so
//! raw API credentials can never leak into `opendj.log`, `opendj.db`, JSONL eval exports, or OTLP.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use opendj_core::{AiProviderKind, AiSpanKind, AiSpanStatus, AiTraceSource, AiTraceStatus};
use opendj_db::{FinishAiTraceUpdate, LibraryDb, NewAiTrace, NewAiTraceSpan};
use opendj_planner::PendingSetProposal;
use rig_agent::agent::{
    AgentHook, CompletionCallAction, CompletionCallEvent, DispatchAction, DispatchEvent,
    HookContext, ModelTurnAction, ModelTurnFinished, ObservationAction, OutcomeAction,
    OutcomeEvent, ReasoningDelta, RunSettled, RunStart, RunStartAction, SettledOutcome, TextDelta,
    ToolCallDelta,
};
use rig_core::effect::EffectKind;
use rig_core::message::AssistantContent;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedSender;
use uuid::Uuid;

use crate::error::{AiError, Result};
use crate::secrets::SecretRedactor;

/// Single structured Rung-0 clarifying question card presented to the DJ before solving.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClarifyingQuestion {
    /// Stable question identifier (e.g., `"duration"`, `"vibe_arc"`, `"seed_tracks"`).
    pub id: String,
    /// Concise DJ-facing question prompt.
    pub prompt: String,
    /// Quick-select option chips rendered in the UI interview card.
    #[serde(default)]
    pub options: Vec<String>,
    /// Whether the DJ may enter a custom free-text response.
    #[serde(default = "default_true")]
    pub allow_custom: bool,
    /// Whether an answer is required before proceeding.
    #[serde(default)]
    pub required: bool,
}

const fn default_true() -> bool {
    true
}

/// Interactive Rung-0 clarifying interview batch emitted by `ask_clarifying_questions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClarifyingQuestionBatch {
    /// Brief framing message shown above the interview cards.
    pub intro_message: String,
    /// Structured question cards in display order.
    pub questions: Vec<ClarifyingQuestion>,
}

/// Typed live streaming events emitted by [`OpenDjTraceHook`] and
/// [`crate::orchestrator::SetIdeOrchestrator`] for desktop UI & trace waterfall rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AgentStreamEvent {
    /// Root Set IDE agent turn started.
    TurnStarted {
        /// Owning `ai_traces.trace_id`.
        trace_id: String,
        /// Conversation turn identifier (`set_plan_messages.turn_id`).
        turn_id: String,
        /// Optional bound `set_plans.id`.
        plan_id: Option<String>,
        /// Active provider kind.
        provider: AiProviderKind,
        /// Primary model name.
        model: String,
    },
    /// Streamed reasoning/thinking text fragment (redacted).
    ReasoningDelta {
        /// Owning trace ID.
        trace_id: String,
        /// One-based Rig model turn index.
        turn: usize,
        /// Redacted incremental reasoning fragment.
        delta: String,
    },
    /// Streamed assistant text fragment (redacted).
    TextDelta {
        /// Owning trace ID.
        trace_id: String,
        /// One-based Rig model turn index.
        turn: usize,
        /// Redacted incremental assistant text fragment.
        delta: String,
    },
    /// Tool execution dispatched by Rig.
    ToolCallStarted {
        /// Owning trace ID.
        trace_id: String,
        /// Unique span ID for this tool invocation.
        span_id: String,
        /// Tool name (e.g., `"solve_set_arc"`).
        tool_name: String,
        /// Redacted compact argument summary.
        args_summary: String,
    },
    /// Tool execution finished.
    ToolCallFinished {
        /// Owning trace ID.
        trace_id: String,
        /// Matching tool span ID.
        span_id: String,
        /// Tool name.
        tool_name: String,
        /// Whether the tool succeeded.
        ok: bool,
        /// Wall-clock duration in milliseconds.
        latency_ms: u64,
        /// Redacted compact output preview.
        output_preview: String,
    },
    /// Bounded parallel `JoinSet` subagent started under `parent_span_id`.
    SubagentStarted {
        /// Owning root trace ID.
        trace_id: String,
        /// Subagent span ID.
        span_id: String,
        /// Parent span ID linking this subagent into the root trace waterfall.
        parent_span_id: String,
        /// Logical subagent name (e.g., `"critic:pacing"`, `"recipe:smooth_blend"`).
        name: String,
        /// Fast model used by this subagent.
        model: String,
    },
    /// Bounded parallel `JoinSet` subagent completed, failed, or timed out.
    SubagentFinished {
        /// Owning root trace ID.
        trace_id: String,
        /// Subagent span ID.
        span_id: String,
        /// Parent span ID.
        parent_span_id: String,
        /// Logical subagent name.
        name: String,
        /// Terminal span status.
        status: AiSpanStatus,
        /// Wall-clock duration in milliseconds.
        latency_ms: u64,
    },
    /// Agent asked structured Rung-0 clarifying interview questions.
    ClarifyingQuestions {
        /// Owning trace ID.
        trace_id: String,
        /// Structured clarifying question batch.
        batch: ClarifyingQuestionBatch,
    },
    /// Agent produced a reviewable pin-guarded net diff proposal (`PendingSetProposal`).
    ProposalReady {
        /// Owning trace ID.
        trace_id: String,
        /// Boxed reviewable proposal containing RFC 6902 patch, `inverse_patch`, and lint delta.
        proposal: Box<PendingSetProposal>,
    },
    /// Root turn settled cleanly.
    TurnCompleted {
        /// Owning trace ID.
        trace_id: String,
        /// Turn ID.
        turn_id: String,
        /// Redacted final assistant message text.
        final_text: String,
        /// Total input tokens across the turn.
        input_tokens: u64,
        /// Total output tokens across the turn.
        output_tokens: u64,
        /// Total cached input tokens across the turn.
        cached_tokens: u64,
        /// End-to-end turn wall-clock latency in milliseconds.
        latency_ms: u64,
    },
    /// Root turn was cancelled via [`tokio_util::sync::CancellationToken`].
    TurnCancelled {
        /// Owning trace ID.
        trace_id: String,
        /// Turn ID.
        turn_id: String,
        /// Wall-clock elapsed milliseconds before abort.
        latency_ms: u64,
    },
    /// Root turn terminated with an error.
    TurnFailed {
        /// Owning trace ID.
        trace_id: String,
        /// Turn ID.
        turn_id: String,
        /// Redacted error description.
        error: String,
        /// Wall-clock elapsed milliseconds before failure.
        latency_ms: u64,
    },
}

/// Persistence sink for AI traces and spans (`SQLite V3` or in-memory test collector).
pub trait TraceSink: Send + Sync + fmt::Debug {
    /// Inserts a top-level `ai_traces` row for incremental streaming updates.
    ///
    /// # Errors
    /// Returns [`AiError::Db`] or [`AiError::Telemetry`] if persistence fails.
    fn insert_trace(&self, trace: NewAiTrace) -> Result<()>;

    /// Appends one or more spans into `ai_trace_spans`, returning the count written.
    ///
    /// # Errors
    /// Returns [`AiError::Db`] or [`AiError::Telemetry`] if persistence fails.
    fn append_spans(&self, spans: Vec<NewAiTraceSpan>) -> Result<usize>;

    /// Finalizes a previously inserted `ai_traces` row, returning `true` if found.
    ///
    /// # Errors
    /// Returns [`AiError::Db`] or [`AiError::Telemetry`] if persistence fails.
    fn finish_trace(&self, update: FinishAiTraceUpdate) -> Result<bool>;

    /// Atomically persists a trace header and all of its spans together.
    ///
    /// # Errors
    /// Returns [`AiError::Db`] or [`AiError::Telemetry`] if persistence fails.
    fn record_trace(&self, trace: NewAiTrace, spans: Vec<NewAiTraceSpan>) -> Result<()> {
        self.insert_trace(trace)?;
        let _ = self.append_spans(spans)?;
        Ok(())
    }
}

/// [`TraceSink`] writing directly into `opendj_db::LibraryDb` SQLite `V3` tables
/// (`ai_traces` and `ai_trace_spans`).
#[derive(Debug, Clone)]
pub struct DbTraceSink {
    db: Arc<LibraryDb>,
}

impl DbTraceSink {
    /// Wraps an open [`LibraryDb`] handle as a [`TraceSink`].
    #[must_use]
    pub fn new(db: Arc<LibraryDb>) -> Self {
        Self { db }
    }

    /// Returns a reference to the underlying [`LibraryDb`].
    #[must_use]
    pub fn db(&self) -> &Arc<LibraryDb> {
        &self.db
    }
}

impl TraceSink for DbTraceSink {
    fn insert_trace(&self, trace: NewAiTrace) -> Result<()> {
        self.db.insert_ai_trace(trace)?;
        Ok(())
    }

    fn append_spans(&self, spans: Vec<NewAiTraceSpan>) -> Result<usize> {
        Ok(self.db.append_ai_trace_spans(spans)?)
    }

    fn finish_trace(&self, update: FinishAiTraceUpdate) -> Result<bool> {
        Ok(self.db.finish_ai_trace(update)?)
    }

    fn record_trace(&self, trace: NewAiTrace, spans: Vec<NewAiTraceSpan>) -> Result<()> {
        self.db.record_ai_trace(trace, spans)?;
        Ok(())
    }
}

/// Lightweight in-memory [`TraceSink`] useful for unit tests without a SQLite database.
#[derive(Debug, Default, Clone)]
pub struct InMemoryTraceSink {
    inner: Arc<Mutex<InMemoryTraceStore>>,
}

#[derive(Debug, Default)]
struct InMemoryTraceStore {
    traces: Vec<NewAiTrace>,
    spans: Vec<NewAiTraceSpan>,
}

impl InMemoryTraceSink {
    /// Creates an empty [`InMemoryTraceSink`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a cloned snapshot of all persisted trace headers.
    #[must_use]
    pub fn traces(&self) -> Vec<NewAiTrace> {
        self.inner
            .lock()
            .map(|guard| guard.traces.clone())
            .unwrap_or_default()
    }

    /// Returns a cloned snapshot of all persisted spans.
    #[must_use]
    pub fn spans(&self) -> Vec<NewAiTraceSpan> {
        self.inner
            .lock()
            .map(|guard| guard.spans.clone())
            .unwrap_or_default()
    }
}

impl TraceSink for InMemoryTraceSink {
    fn insert_trace(&self, trace: NewAiTrace) -> Result<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| AiError::Telemetry("in-memory trace sink lock poisoned".to_owned()))?;
        guard.traces.push(trace);
        Ok(())
    }

    fn append_spans(&self, spans: Vec<NewAiTraceSpan>) -> Result<usize> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| AiError::Telemetry("in-memory trace sink lock poisoned".to_owned()))?;
        let count = spans.len();
        guard.spans.extend(spans);
        Ok(count)
    }

    fn finish_trace(&self, update: FinishAiTraceUpdate) -> Result<bool> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| AiError::Telemetry("in-memory trace sink lock poisoned".to_owned()))?;
        for trace in &mut guard.traces {
            if trace.trace_id == update.trace_id {
                trace.status = update.status;
                trace.input_tokens = update.input_tokens;
                trace.output_tokens = update.output_tokens;
                trace.cached_tokens = update.cached_tokens;
                trace.latency_ms = update.latency_ms;
                trace.lint_errors_before = update.lint_errors_before;
                trace.lint_errors_after = update.lint_errors_after;
                trace.error_message = update.error_message;
                trace.ended_at = update.ended_at;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// Construction parameters for a root [`OpenDjTraceHook`].
#[derive(Clone)]
pub struct TraceHookConfig {
    /// Unique trace identifier (`UUIDv4` or 128-bit `OTel` hex).
    pub trace_id: String,
    /// Optional parent span ID (set automatically by [`OpenDjTraceHook::child_hook`]).
    pub parent_span_id: Option<String>,
    /// Product surface originating this trace (`set_ide`, `voice`, `pivot`, `eval`).
    pub source: AiTraceSource,
    /// Optional owning `set_plans.id`.
    pub plan_id: Option<String>,
    /// Optional conversation turn identifier.
    pub turn_id: Option<String>,
    /// Provider kind (`gemini`, `anthropic`, `openai`, `local_openai_compat`, `mock`).
    pub provider: AiProviderKind,
    /// Requested model name (e.g., `"gemini-2.5-pro"`).
    pub model: String,
    /// SHA-256 hex digest of active `StyleProfile` + library/set snapshot.
    pub context_hash: String,
    /// Defense-in-depth secret redactor applied before persistence or emission.
    pub redactor: SecretRedactor,
    /// Optional live UI stream event channel.
    pub event_tx: Option<UnboundedSender<AgentStreamEvent>>,
    /// Backing trace sink (SQLite `V3` [`DbTraceSink`] or [`InMemoryTraceSink`]).
    pub sink: Arc<dyn TraceSink>,
}

impl fmt::Debug for TraceHookConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TraceHookConfig")
            .field("trace_id", &self.trace_id)
            .field("parent_span_id", &self.parent_span_id)
            .field("source", &self.source)
            .field("plan_id", &self.plan_id)
            .field("turn_id", &self.turn_id)
            .field("provider", &self.provider)
            .field("model", &self.model)
            .field("context_hash", &self.context_hash)
            .finish_non_exhaustive()
    }
}

/// Aggregated metrics and provider metadata captured by [`OpenDjTraceHook`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TraceTotals {
    /// Accumulated input tokens across all completion calls on this hook.
    pub input_tokens: u64,
    /// Accumulated output tokens across all completion calls on this hook.
    pub output_tokens: u64,
    /// Accumulated cached input tokens across all completion calls on this hook.
    pub cached_tokens: u64,
    /// Total elapsed wall-clock latency in milliseconds.
    pub latency_ms: u64,
    /// Whether any Gemini `thoughtSignature` was observed during the turn.
    pub thought_signature_present: bool,
    /// Captured `thoughtSignature` strings observed during the turn.
    pub thought_signatures: Vec<String>,
    /// Latest redacted provider metadata payload (`thoughtSignature`, native parts, origin).
    pub latest_provider_metadata: Option<Value>,
    /// Pre-turn/pre-repair lint error count.
    pub lint_errors_before: u32,
    /// Post-turn/post-repair lint error count.
    pub lint_errors_after: u32,
    /// Count of persisted spans recorded through this hook.
    pub spans_recorded: usize,
}

#[derive(Debug, Clone)]
struct InFlightEffect {
    span_id: String,
    span_kind: AiSpanKind,
    name: String,
    started_at: i64,
    started_instant: Instant,
    input_json: Option<String>,
}

#[derive(Debug)]
struct TraceHookState {
    started_at: i64,
    started_instant: Instant,
    trace_inserted: bool,
    settled: bool,
    prompt_summary: String,
    in_flight: HashMap<u64, InFlightEffect>,
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    thought_signature_present: bool,
    thought_signatures: Vec<String>,
    latest_provider_metadata: Option<Value>,
    lint_errors_before: u32,
    lint_errors_after: u32,
    spans_recorded: usize,
    last_output_summary: Option<String>,
}

/// Rig-native [`AgentHook`] implementation recording canonical `gen_ai.*` attributes,
/// parent/child span trees (root turn, LLM calls, tool calls, lint checks, and bounded `JoinSet`
/// fan-out subagents), token usage, Gemini `thoughtSignature` presence, redacted payloads, and
/// live [`AgentStreamEvent`] updates.
#[derive(Clone)]
pub struct OpenDjTraceHook {
    trace_id: String,
    parent_span_id: Option<String>,
    root_span_id: String,
    subagent_name: Option<String>,
    source: AiTraceSource,
    plan_id: Option<String>,
    turn_id: Option<String>,
    provider: AiProviderKind,
    model: String,
    context_hash: String,
    redactor: SecretRedactor,
    event_tx: Option<UnboundedSender<AgentStreamEvent>>,
    sink: Arc<dyn TraceSink>,
    state: Arc<Mutex<TraceHookState>>,
}

impl fmt::Debug for OpenDjTraceHook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenDjTraceHook")
            .field("trace_id", &self.trace_id)
            .field("root_span_id", &self.root_span_id)
            .field("parent_span_id", &self.parent_span_id)
            .field("subagent_name", &self.subagent_name)
            .field("provider", &self.provider)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl OpenDjTraceHook {
    /// Creates a new root [`OpenDjTraceHook`] from `config`.
    #[must_use]
    pub fn new(config: TraceHookConfig) -> Self {
        let now = now_unix_ms();
        Self {
            trace_id: config.trace_id,
            parent_span_id: config.parent_span_id,
            root_span_id: new_span_id(),
            subagent_name: None,
            source: config.source,
            plan_id: config.plan_id,
            turn_id: config.turn_id,
            provider: config.provider,
            model: config.model,
            context_hash: config.context_hash,
            redactor: config.redactor,
            event_tx: config.event_tx,
            sink: config.sink,
            state: Arc::new(Mutex::new(TraceHookState {
                started_at: now,
                started_instant: Instant::now(),
                trace_inserted: false,
                settled: false,
                prompt_summary: String::new(),
                in_flight: HashMap::new(),
                input_tokens: 0,
                output_tokens: 0,
                cached_tokens: 0,
                thought_signature_present: false,
                thought_signatures: Vec::new(),
                latest_provider_metadata: None,
                lint_errors_before: 0,
                lint_errors_after: 0,
                spans_recorded: 0,
                last_output_summary: None,
            })),
        }
    }

    /// Creates a child [`OpenDjTraceHook`] for a bounded `JoinSet` fan-out subagent so every span
    /// emitted by the subagent links under `parent_span_id` inside the same `trace_id` with
    /// [`AiSpanKind::Subagent`].
    #[must_use]
    pub fn child_hook(
        &self,
        parent_span_id: impl Into<String>,
        subagent_name: impl Into<String>,
        model_override: Option<String>,
    ) -> Self {
        let now = now_unix_ms();
        Self {
            trace_id: self.trace_id.clone(),
            parent_span_id: Some(parent_span_id.into()),
            root_span_id: new_span_id(),
            subagent_name: Some(subagent_name.into()),
            source: self.source,
            plan_id: self.plan_id.clone(),
            turn_id: self.turn_id.clone(),
            provider: self.provider,
            model: model_override.unwrap_or_else(|| self.model.clone()),
            context_hash: self.context_hash.clone(),
            redactor: self.redactor.clone(),
            event_tx: self.event_tx.clone(),
            sink: self.sink.clone(),
            state: Arc::new(Mutex::new(TraceHookState {
                started_at: now,
                started_instant: Instant::now(),
                trace_inserted: true, // Root trace row is owned by the parent hook.
                settled: false,
                prompt_summary: String::new(),
                in_flight: HashMap::new(),
                input_tokens: 0,
                output_tokens: 0,
                cached_tokens: 0,
                thought_signature_present: false,
                thought_signatures: Vec::new(),
                latest_provider_metadata: None,
                lint_errors_before: 0,
                lint_errors_after: 0,
                spans_recorded: 0,
                last_output_summary: None,
            })),
        }
    }

    /// Returns the shared `ai_traces.trace_id`.
    #[must_use]
    pub fn trace_id(&self) -> &str {
        &self.trace_id
    }

    /// Returns this hook's enclosing span ID (`agent_turn` for root, `subagent` for children).
    #[must_use]
    pub fn root_span_id(&self) -> &str {
        &self.root_span_id
    }

    /// Returns the optional parent span ID when this hook belongs to a child subagent.
    #[must_use]
    pub fn parent_span_id(&self) -> Option<&str> {
        self.parent_span_id.as_deref()
    }

    /// Returns `true` if this hook was spawned for a fan-out subagent.
    #[must_use]
    pub const fn is_subagent(&self) -> bool {
        self.subagent_name.is_some()
    }

    /// Returns a clone of the configured [`SecretRedactor`].
    #[must_use]
    pub fn redactor(&self) -> SecretRedactor {
        self.redactor.clone()
    }

    /// Emits a live [`AgentStreamEvent`] if a stream channel is attached.
    pub fn emit_event(&self, event: AgentStreamEvent) {
        if let Some(tx) = &self.event_tx {
            let _ = tx.send(event);
        }
    }

    /// Updates pre- and post-repair lint error counts recorded on the root trace & enclosing span.
    pub fn set_lint_metrics(&self, before: u32, after: u32) {
        if let Ok(mut guard) = self.state.lock() {
            if guard.lint_errors_before == 0 {
                guard.lint_errors_before = before;
            }
            guard.lint_errors_after = after;
        }
    }

    /// Ensures the top-level `ai_traces` row exists in the [`TraceSink`] before spans are written.
    /// Safe to call multiple times (idempotent).
    pub fn ensure_trace_started(&self, prompt: &str) {
        if self.is_subagent() {
            return;
        }
        let redacted_summary = truncate_chars(&self.redactor.redact_str(prompt), 240);
        let trace_row = {
            let Ok(mut guard) = self.state.lock() else {
                return;
            };
            if guard.trace_inserted {
                return;
            }
            guard.trace_inserted = true;
            guard.prompt_summary.clone_from(&redacted_summary);
            NewAiTrace {
                trace_id: self.trace_id.clone(),
                source: self.source,
                plan_id: self.plan_id.clone(),
                turn_id: self.turn_id.clone(),
                provider: self.provider,
                model: self.model.clone(),
                status: AiTraceStatus::Ok,
                prompt_summary: redacted_summary,
                context_hash: self.context_hash.clone(),
                input_tokens: 0,
                output_tokens: 0,
                cached_tokens: 0,
                latency_ms: 0,
                lint_errors_before: guard.lint_errors_before,
                lint_errors_after: guard.lint_errors_after,
                error_message: None,
                started_at: guard.started_at,
                ended_at: guard.started_at,
            }
        };

        if let Err(err) = self.sink.insert_trace(trace_row) {
            tracing::warn!(
                trace_id = %self.trace_id,
                error = %self.redactor.redact_str(&err.to_string()),
                "failed to insert initial ai_traces row"
            );
        }
    }

    /// Persists an explicit deterministic [`AiSpanKind::LintCheck`] span under this trace.
    pub fn record_lint_span(
        &self,
        name: &str,
        parent_span_id: Option<&str>,
        input: &Value,
        output: &Value,
        ok: bool,
        latency_ms: u64,
    ) {
        let ended_at = now_unix_ms();
        let started_at = ended_at.saturating_sub(i64::try_from(latency_ms).unwrap_or(0));
        let span = NewAiTraceSpan {
            span_id: new_span_id(),
            trace_id: self.trace_id.clone(),
            parent_span_id: Some(
                parent_span_id
                    .unwrap_or(self.root_span_id.as_str())
                    .to_owned(),
            ),
            span_kind: AiSpanKind::LintCheck,
            name: name.to_owned(),
            status: if ok {
                AiSpanStatus::Ok
            } else {
                AiSpanStatus::Error
            },
            attributes_json: json!({
                "gen_ai.provider.name": self.provider.as_str(),
                "gen_ai.request.model": self.model,
                "opendj.lint.clean": ok,
            })
            .to_string(),
            input_json: Some(self.redactor.redact_json(input).to_string()),
            output_json: Some(self.redactor.redact_json(output).to_string()),
            input_tokens: 0,
            output_tokens: 0,
            latency_ms,
            started_at,
            ended_at,
        };
        self.persist_spans(vec![span]);
    }

    /// Records a terminal subagent span directly (e.g., when a subagent timed out or failed
    /// before Rig's `on_run_settled` fired). Idempotent with [`Self::finalize_ok`].
    pub fn finalize_subagent_terminal(
        &self,
        status: AiSpanStatus,
        output_summary: Option<&str>,
        error_msg: Option<&str>,
    ) {
        if !self.is_subagent() {
            return;
        }
        self.finalize_internal(
            match status {
                AiSpanStatus::Ok => AiTraceStatus::Ok,
                AiSpanStatus::Cancelled => AiTraceStatus::Cancelled,
                AiSpanStatus::Error | AiSpanStatus::Skipped => AiTraceStatus::Error,
            },
            status,
            output_summary,
            error_msg,
        );
    }

    /// Finalizes this trace/span as [`AiTraceStatus::Ok`] (idempotent).
    pub fn finalize_ok(&self) {
        self.finalize_internal(AiTraceStatus::Ok, AiSpanStatus::Ok, None, None);
    }

    /// Finalizes this trace/span as [`AiTraceStatus::Cancelled`] and flushes any in-flight
    /// effects as [`AiSpanStatus::Cancelled`] (idempotent).
    pub fn finalize_cancelled(&self, reason: &str) {
        self.finalize_internal(
            AiTraceStatus::Cancelled,
            AiSpanStatus::Cancelled,
            None,
            Some(reason),
        );
    }

    /// Finalizes this trace/span as [`AiTraceStatus::Error`] with a redacted error message
    /// (idempotent).
    pub fn finalize_error(&self, error: &str) {
        self.finalize_internal(AiTraceStatus::Error, AiSpanStatus::Error, None, Some(error));
    }

    /// Returns a snapshot of accumulated tokens, latency, lint counts, and provider metadata.
    #[must_use]
    pub fn snapshot_totals(&self) -> TraceTotals {
        let Ok(guard) = self.state.lock() else {
            return TraceTotals::default();
        };
        TraceTotals {
            input_tokens: guard.input_tokens,
            output_tokens: guard.output_tokens,
            cached_tokens: guard.cached_tokens,
            latency_ms: elapsed_ms(guard.started_instant),
            thought_signature_present: guard.thought_signature_present,
            thought_signatures: guard.thought_signatures.clone(),
            latest_provider_metadata: guard.latest_provider_metadata.clone(),
            lint_errors_before: guard.lint_errors_before,
            lint_errors_after: guard.lint_errors_after,
            spans_recorded: guard.spans_recorded,
        }
    }

    fn persist_spans(&self, spans: Vec<NewAiTraceSpan>) {
        if spans.is_empty() {
            return;
        }
        let count = spans.len();
        match self.sink.append_spans(spans) {
            Ok(_) => {
                if let Ok(mut guard) = self.state.lock() {
                    guard.spans_recorded = guard.spans_recorded.saturating_add(count);
                }
            }
            Err(err) => {
                tracing::warn!(
                    trace_id = %self.trace_id,
                    error = %self.redactor.redact_str(&err.to_string()),
                    "failed to append ai_trace_spans"
                );
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn finalize_internal(
        &self,
        trace_status: AiTraceStatus,
        span_status: AiSpanStatus,
        output_override: Option<&str>,
        error_msg: Option<&str>,
    ) {
        let ended_at = now_unix_ms();
        let redacted_error = error_msg.map(|e| self.redactor.redact_str(e));

        let (
            started_at,
            latency_ms,
            input_tokens,
            output_tokens,
            cached_tokens,
            lint_before,
            lint_after,
            thought_sig_present,
            prompt_summary,
            output_summary,
            dangling_spans,
            need_insert_root,
        ) = {
            let Ok(mut guard) = self.state.lock() else {
                return;
            };
            if guard.settled {
                return;
            }
            guard.settled = true;

            let latency = elapsed_ms(guard.started_instant);
            let ended_monotonic = ended_at.max(guard.started_at);

            let mut dangling = Vec::new();
            for (_, effect) in guard.in_flight.drain() {
                let eff_ended = ended_monotonic.max(effect.started_at);
                let eff_latency = elapsed_ms(effect.started_instant);
                dangling.push(NewAiTraceSpan {
                    span_id: effect.span_id,
                    trace_id: self.trace_id.clone(),
                    parent_span_id: Some(self.root_span_id.clone()),
                    span_kind: effect.span_kind,
                    name: effect.name,
                    status: span_status,
                    attributes_json: json!({
                        "gen_ai.provider.name": self.provider.as_str(),
                        "gen_ai.request.model": self.model,
                        "error": redacted_error,
                    })
                    .to_string(),
                    input_json: effect.input_json,
                    output_json: redacted_error
                        .as_ref()
                        .map(|msg| json!({ "error": msg }).to_string()),
                    input_tokens: 0,
                    output_tokens: 0,
                    latency_ms: eff_latency,
                    started_at: effect.started_at,
                    ended_at: eff_ended,
                });
            }

            let out_summary = output_override
                .map(|s| self.redactor.redact_str(s))
                .or_else(|| guard.last_output_summary.clone());

            let need_insert = !self.is_subagent() && !guard.trace_inserted;
            if need_insert {
                guard.trace_inserted = true;
            }

            (
                guard.started_at,
                latency,
                guard.input_tokens,
                guard.output_tokens,
                guard.cached_tokens,
                guard.lint_errors_before,
                guard.lint_errors_after,
                guard.thought_signature_present,
                guard.prompt_summary.clone(),
                out_summary,
                dangling,
                need_insert,
            )
        };

        let ended_monotonic = ended_at.max(started_at);

        if need_insert_root {
            let _ = self.sink.insert_trace(NewAiTrace {
                trace_id: self.trace_id.clone(),
                source: self.source,
                plan_id: self.plan_id.clone(),
                turn_id: self.turn_id.clone(),
                provider: self.provider,
                model: self.model.clone(),
                status: trace_status,
                prompt_summary: prompt_summary.clone(),
                context_hash: self.context_hash.clone(),
                input_tokens,
                output_tokens,
                cached_tokens,
                latency_ms,
                lint_errors_before: lint_before,
                lint_errors_after: lint_after,
                error_message: redacted_error.clone(),
                started_at,
                ended_at: ended_monotonic,
            });
        }

        let (span_kind, span_name) = match &self.subagent_name {
            Some(name) => (AiSpanKind::Subagent, name.clone()),
            None => (AiSpanKind::AgentTurn, format!("set_ide:{}", self.model)),
        };

        let attrs = json!({
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.provider.name": self.provider.as_str(),
            "gen_ai.request.model": self.model,
            "gen_ai.usage.input_tokens": input_tokens,
            "gen_ai.usage.output_tokens": output_tokens,
            "gen_ai.usage.cache_read.input_tokens": cached_tokens,
            "thought_signature_present": thought_sig_present,
            "lint_errors_before": lint_before,
            "lint_errors_after": lint_after,
            "context_hash": self.context_hash,
        })
        .to_string();

        let enclosing_span = NewAiTraceSpan {
            span_id: self.root_span_id.clone(),
            trace_id: self.trace_id.clone(),
            parent_span_id: self.parent_span_id.clone(),
            span_kind,
            name: span_name.clone(),
            status: span_status,
            attributes_json: attrs,
            input_json: (!prompt_summary.is_empty())
                .then(|| json!({ "prompt": prompt_summary }).to_string()),
            output_json: match (&output_summary, &redacted_error) {
                (Some(text), None) => {
                    Some(json!({ "text": truncate_chars(text, 2_000) }).to_string())
                }
                (_, Some(err)) => Some(json!({ "error": err }).to_string()),
                (None, None) => None,
            },
            input_tokens,
            output_tokens,
            latency_ms,
            started_at,
            ended_at: ended_monotonic,
        };

        let mut spans_to_write = Vec::with_capacity(dangling_spans.len() + 1);
        spans_to_write.push(enclosing_span);
        spans_to_write.extend(dangling_spans);
        self.persist_spans(spans_to_write);

        if let Some(sub_name) = &self.subagent_name {
            if let Some(parent_id) = &self.parent_span_id {
                self.emit_event(AgentStreamEvent::SubagentFinished {
                    trace_id: self.trace_id.clone(),
                    span_id: self.root_span_id.clone(),
                    parent_span_id: parent_id.clone(),
                    name: sub_name.clone(),
                    status: span_status,
                    latency_ms,
                });
            }
            tracing::info!(
                trace_id = %self.trace_id,
                span_id = %self.root_span_id,
                parent_span_id = ?self.parent_span_id,
                subagent = %sub_name,
                provider = self.provider.as_str(),
                model = %self.model,
                status = span_status.as_str(),
                input_tokens,
                output_tokens,
                latency_ms,
                "completed fan-out subagent span"
            );
        } else {
            let update = FinishAiTraceUpdate {
                trace_id: self.trace_id.clone(),
                status: trace_status,
                input_tokens,
                output_tokens,
                cached_tokens,
                latency_ms,
                lint_errors_before: lint_before,
                lint_errors_after: lint_after,
                error_message: redacted_error.clone(),
                ended_at: ended_monotonic,
            };
            if let Err(err) = self.sink.finish_trace(update) {
                tracing::warn!(
                    trace_id = %self.trace_id,
                    error = %self.redactor.redact_str(&err.to_string()),
                    "failed to finalize ai_traces row"
                );
            }
            tracing::info!(
                trace_id = %self.trace_id,
                provider = self.provider.as_str(),
                model = %self.model,
                status = trace_status.as_str(),
                input_tokens,
                output_tokens,
                cached_tokens,
                lint_errors_before = lint_before,
                lint_errors_after = lint_after,
                thought_signature_present = thought_sig_present,
                latency_ms,
                "settled Set IDE agent trace"
            );
        }
    }
}

impl AgentHook for OpenDjTraceHook {
    fn name(&self) -> Option<String> {
        Some(match &self.subagent_name {
            Some(name) => format!("opendj_trace_hook:{name}"),
            None => "opendj_trace_hook:root".to_owned(),
        })
    }

    fn on_run_start(
        &self,
        ctx: &HookContext,
        event: RunStart<'_>,
    ) -> impl std::future::Future<Output = RunStartAction> + Send {
        let prompt_text = event.prompt.rag_text().unwrap_or_default();
        let redacted_prompt = truncate_chars(&self.redactor.redact_str(&prompt_text), 240);

        if let Ok(mut guard) = self.state.lock()
            && guard.prompt_summary.is_empty()
        {
            guard.prompt_summary.clone_from(&redacted_prompt);
        }

        if let Some(sub_name) = &self.subagent_name {
            if let Some(parent_id) = &self.parent_span_id {
                self.emit_event(AgentStreamEvent::SubagentStarted {
                    trace_id: self.trace_id.clone(),
                    span_id: self.root_span_id.clone(),
                    parent_span_id: parent_id.clone(),
                    name: sub_name.clone(),
                    model: self.model.clone(),
                });
            }
        } else {
            self.ensure_trace_started(&prompt_text);
        }

        tracing::debug!(
            trace_id = %self.trace_id,
            run_id = %ctx.run_id(),
            streaming = ctx.is_streaming(),
            history_len = event.history.len(),
            provider = self.provider.as_str(),
            model = %self.model,
            subagent = ?self.subagent_name,
            "agent run started"
        );

        std::future::ready(RunStartAction::Continue)
    }

    fn on_completion_call(
        &self,
        ctx: &HookContext,
        event: CompletionCallEvent<'_>,
    ) -> impl std::future::Future<Output = CompletionCallAction> + Send {
        tracing::debug!(
            trace_id = %self.trace_id,
            run_id = %ctx.run_id(),
            turn = event.turn,
            history_messages = event.history.len(),
            "gen_ai.provider.name" = self.provider.as_str(),
            "gen_ai.request.model" = %self.model,
            "dispatching completion turn"
        );
        std::future::ready(CompletionCallAction::Continue)
    }

    fn on_dispatch(
        &self,
        ctx: &HookContext,
        event: DispatchEvent<'_>,
    ) -> impl std::future::Future<Output = DispatchAction> + Send {
        let now = now_unix_ms();
        let span_id = new_span_id();
        let effect_id = event.id.as_u64();

        match event.kind {
            EffectKind::Completion { request, stream } => {
                let input_summary = json!({
                    "turn": event.turn,
                    "stream": stream,
                    "history_messages": request.chat_history.len(),
                    "tool_count": request.tools.len(),
                })
                .to_string();

                if let Ok(mut guard) = self.state.lock() {
                    guard.in_flight.insert(
                        effect_id,
                        InFlightEffect {
                            span_id,
                            span_kind: AiSpanKind::LlmCall,
                            name: self.model.clone(),
                            started_at: now,
                            started_instant: Instant::now(),
                            input_json: Some(input_summary),
                        },
                    );
                }
            }
            EffectKind::ToolCall { name, args } => {
                let redacted_args = self.redactor.redact_json_str(args);
                let args_preview = truncate_chars(&redacted_args, 240);

                if let Ok(mut guard) = self.state.lock() {
                    guard.in_flight.insert(
                        effect_id,
                        InFlightEffect {
                            span_id: span_id.clone(),
                            span_kind: AiSpanKind::ToolCall,
                            name: name.clone(),
                            started_at: now,
                            started_instant: Instant::now(),
                            input_json: Some(redacted_args),
                        },
                    );
                }

                self.emit_event(AgentStreamEvent::ToolCallStarted {
                    trace_id: self.trace_id.clone(),
                    span_id,
                    tool_name: name.clone(),
                    args_summary: args_preview,
                });

                tracing::debug!(
                    trace_id = %self.trace_id,
                    run_id = %ctx.run_id(),
                    turn = event.turn,
                    tool_name = %name,
                    "dispatching Rig tool call"
                );
            }
            _ => {}
        }

        std::future::ready(DispatchAction::Proceed)
    }

    #[allow(clippy::too_many_lines)]
    fn on_outcome(
        &self,
        _ctx: &HookContext,
        event: OutcomeEvent<'_>,
    ) -> impl std::future::Future<Output = OutcomeAction> + Send {
        let ended_at = now_unix_ms();
        let effect_id = event.id.as_u64();
        let in_flight = self
            .state
            .lock()
            .ok()
            .and_then(|mut guard| guard.in_flight.remove(&effect_id));

        let (span_id, span_kind, name, started_at, latency_ms, input_json) = match in_flight {
            Some(eff) => (
                eff.span_id,
                eff.span_kind,
                eff.name,
                eff.started_at,
                elapsed_ms(eff.started_instant),
                eff.input_json,
            ),
            None => match event.kind {
                EffectKind::Completion { .. } => (
                    new_span_id(),
                    AiSpanKind::LlmCall,
                    self.model.clone(),
                    ended_at,
                    0,
                    None,
                ),
                EffectKind::ToolCall { name, args } => (
                    new_span_id(),
                    AiSpanKind::ToolCall,
                    name.clone(),
                    ended_at,
                    0,
                    Some(self.redactor.redact_json_str(args)),
                ),
                _ => return std::future::ready(OutcomeAction::Proceed),
            },
        };

        let ended_monotonic = ended_at.max(started_at);

        if let Some(completion) = event.completion() {
            let input_tokens = completion.usage.input_tokens.unwrap_or(0);
            let output_tokens = completion.usage.output_tokens.unwrap_or(0);
            let cached_tokens = completion.usage.cached_input_tokens.unwrap_or(0);
            let reasoning_tokens = completion.usage.reasoning_tokens.unwrap_or(0);

            let sigs = collect_thought_signatures(&completion.choice, &completion.raw);
            let thought_sig_present = !sigs.is_empty();
            let redacted_text = self.redactor.redact_str(&completion.text());
            let redacted_reasoning = self.redactor.redact_str(&completion.reasoning());
            let tool_names: Vec<&str> = completion
                .tool_calls()
                .map(|c| c.function.name.as_str())
                .collect();

            if let Ok(mut guard) = self.state.lock() {
                guard.input_tokens = guard.input_tokens.saturating_add(input_tokens);
                guard.output_tokens = guard.output_tokens.saturating_add(output_tokens);
                guard.cached_tokens = guard.cached_tokens.saturating_add(cached_tokens);
                if thought_sig_present {
                    guard.thought_signature_present = true;
                    for sig in &sigs {
                        if !guard.thought_signatures.contains(sig) {
                            guard.thought_signatures.push(sig.clone());
                        }
                    }
                }
                let meta = build_provider_metadata(
                    &completion.choice,
                    &completion.raw,
                    &sigs,
                    &self.redactor,
                );
                if meta.is_some() {
                    guard.latest_provider_metadata = meta;
                }
                if !redacted_text.is_empty() {
                    guard.last_output_summary = Some(redacted_text.clone());
                }
            }

            let attrs = json!({
                "gen_ai.operation.name": "generate_content",
                "gen_ai.provider.name": self.provider.as_str(),
                "gen_ai.request.model": self.model,
                "gen_ai.response.model": completion.model(),
                "gen_ai.response.id": completion.response_id(),
                "gen_ai.usage.input_tokens": input_tokens,
                "gen_ai.usage.output_tokens": output_tokens,
                "gen_ai.usage.cache_read.input_tokens": cached_tokens,
                "gen_ai.usage.reasoning_tokens": reasoning_tokens,
                "thought_signature_present": thought_sig_present,
                "turn": event.turn,
            })
            .to_string();

            let output_json = json!({
                "text": truncate_chars(&redacted_text, 2_000),
                "reasoning_chars": redacted_reasoning.chars().count(),
                "tool_calls": tool_names,
                "thought_signature_present": thought_sig_present,
            })
            .to_string();

            self.persist_spans(vec![NewAiTraceSpan {
                span_id,
                trace_id: self.trace_id.clone(),
                parent_span_id: Some(self.root_span_id.clone()),
                span_kind,
                name,
                status: AiSpanStatus::Ok,
                attributes_json: attrs,
                input_json,
                output_json: Some(output_json),
                input_tokens,
                output_tokens,
                latency_ms,
                started_at,
                ended_at: ended_monotonic,
            }]);

            tracing::info!(
                trace_id = %self.trace_id,
                turn = event.turn,
                "gen_ai.provider.name" = self.provider.as_str(),
                "gen_ai.request.model" = %self.model,
                "gen_ai.usage.input_tokens" = input_tokens,
                "gen_ai.usage.output_tokens" = output_tokens,
                "gen_ai.usage.cache_read.input_tokens" = cached_tokens,
                thought_signature_present = thought_sig_present,
                latency_ms,
                "recorded LLM completion span"
            );
        } else if let Some(tool_result) = event.tool_result() {
            let ok = tool_result.is_success();
            let rendered = self
                .redactor
                .redact_json_str(&tool_result.output().render());
            let preview = truncate_chars(&rendered, 240);

            self.persist_spans(vec![NewAiTraceSpan {
                span_id: span_id.clone(),
                trace_id: self.trace_id.clone(),
                parent_span_id: Some(self.root_span_id.clone()),
                span_kind,
                name: name.clone(),
                status: if ok {
                    AiSpanStatus::Ok
                } else {
                    AiSpanStatus::Error
                },
                attributes_json: json!({
                    "gen_ai.tool.name": name,
                    "gen_ai.tool.ok": ok,
                    "turn": event.turn,
                })
                .to_string(),
                input_json,
                output_json: Some(rendered),
                input_tokens: 0,
                output_tokens: 0,
                latency_ms,
                started_at,
                ended_at: ended_monotonic,
            }]);

            self.emit_event(AgentStreamEvent::ToolCallFinished {
                trace_id: self.trace_id.clone(),
                span_id,
                tool_name: name.clone(),
                ok,
                latency_ms,
                output_preview: preview,
            });

            tracing::debug!(
                trace_id = %self.trace_id,
                turn = event.turn,
                tool_name = %name,
                ok,
                latency_ms,
                "recorded Rig tool span"
            );
        } else if let Err(report) = event.outcome {
            let redacted_err = self.redactor.redact_str(&report.to_string());
            let status = if matches!(report.kind, rig_core::error::ErrorKind::Cancelled) {
                AiSpanStatus::Cancelled
            } else {
                AiSpanStatus::Error
            };

            self.persist_spans(vec![NewAiTraceSpan {
                span_id: span_id.clone(),
                trace_id: self.trace_id.clone(),
                parent_span_id: Some(self.root_span_id.clone()),
                span_kind,
                name: name.clone(),
                status,
                attributes_json: json!({
                    "gen_ai.provider.name": self.provider.as_str(),
                    "gen_ai.request.model": self.model,
                    "turn": event.turn,
                    "error_kind": format!("{:?}", report.kind),
                })
                .to_string(),
                input_json,
                output_json: Some(json!({ "error": redacted_err }).to_string()),
                input_tokens: 0,
                output_tokens: 0,
                latency_ms,
                started_at,
                ended_at: ended_monotonic,
            }]);

            if span_kind == AiSpanKind::ToolCall {
                self.emit_event(AgentStreamEvent::ToolCallFinished {
                    trace_id: self.trace_id.clone(),
                    span_id,
                    tool_name: name,
                    ok: false,
                    latency_ms,
                    output_preview: truncate_chars(&redacted_err, 240),
                });
            }
        }

        std::future::ready(OutcomeAction::Proceed)
    }

    fn on_model_turn_finished(
        &self,
        _ctx: &HookContext,
        event: ModelTurnFinished<'_>,
    ) -> impl std::future::Future<Output = ModelTurnAction> + Send {
        let sigs = collect_thought_signatures(event.content, event.raw);
        if !sigs.is_empty()
            && let Ok(mut guard) = self.state.lock()
        {
            guard.thought_signature_present = true;
            for sig in &sigs {
                if !guard.thought_signatures.contains(sig) {
                    guard.thought_signatures.push(sig.clone());
                }
            }
            if let Some(meta) =
                build_provider_metadata(event.content, event.raw, &sigs, &self.redactor)
            {
                guard.latest_provider_metadata = Some(meta);
            }
        }
        tracing::debug!(
            trace_id = %self.trace_id,
            turn = event.turn,
            thought_signature_present = !sigs.is_empty(),
            finish_reason = ?event.finish_reason,
            "model turn finished"
        );
        std::future::ready(ModelTurnAction::Continue)
    }

    fn on_text_delta(
        &self,
        ctx: &HookContext,
        event: TextDelta<'_>,
    ) -> impl std::future::Future<Output = ObservationAction> + Send {
        if !self.is_subagent() && !event.delta.is_empty() {
            let redacted = self.redactor.redact_str(event.delta);
            self.emit_event(AgentStreamEvent::TextDelta {
                trace_id: self.trace_id.clone(),
                turn: ctx.turn(),
                delta: redacted,
            });
        }
        std::future::ready(ObservationAction::Continue)
    }

    fn on_reasoning_delta(
        &self,
        ctx: &HookContext,
        event: ReasoningDelta<'_>,
    ) -> impl std::future::Future<Output = ObservationAction> + Send {
        if !self.is_subagent() && !event.delta.is_empty() {
            let redacted = self.redactor.redact_str(event.delta);
            self.emit_event(AgentStreamEvent::ReasoningDelta {
                trace_id: self.trace_id.clone(),
                turn: ctx.turn(),
                delta: redacted,
            });
        }
        std::future::ready(ObservationAction::Continue)
    }

    fn on_tool_call_delta(
        &self,
        ctx: &HookContext,
        event: ToolCallDelta<'_>,
    ) -> impl std::future::Future<Output = ObservationAction> + Send {
        tracing::trace!(
            trace_id = %self.trace_id,
            turn = ctx.turn(),
            tool_name = event.tool_name,
            delta_bytes = event.delta.len(),
            "streaming tool call argument delta"
        );
        std::future::ready(ObservationAction::Continue)
    }

    fn on_run_settled(
        &self,
        _ctx: &HookContext,
        event: RunSettled<'_>,
    ) -> impl std::future::Future<Output = ()> + Send {
        match event.outcome {
            SettledOutcome::Response(resp) => {
                let text = resp.output();
                self.finalize_internal(AiTraceStatus::Ok, AiSpanStatus::Ok, Some(&text), None);
            }
            SettledOutcome::Error(err_msg) => {
                self.finalize_internal(
                    AiTraceStatus::Error,
                    AiSpanStatus::Error,
                    None,
                    Some(err_msg),
                );
            }
        }
        std::future::ready(())
    }
}

/// Generates a fresh lowercase hyphenated `UUIDv4` trace identifier.
#[must_use]
pub fn new_trace_id() -> String {
    Uuid::new_v4().to_string()
}

/// Generates a fresh 16-hex-character span identifier (64-bit random `OTel` span ID shape).
#[must_use]
pub fn new_span_id() -> String {
    let bytes = Uuid::new_v4();
    hex::encode(&bytes.as_bytes()[..8])
}

/// Returns current Unix epoch time in milliseconds.
#[must_use]
pub fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

/// Returns current Unix epoch time in seconds.
#[must_use]
pub fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_secs()).ok())
        .unwrap_or(0)
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let truncated: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{truncated}...")
    } else {
        truncated
    }
}

/// Recursively collects Gemini `thoughtSignature` values from assistant content blocks and raw JSON.
#[must_use]
pub fn collect_thought_signatures(choice: &[AssistantContent], raw: &Value) -> Vec<String> {
    let mut sigs = Vec::new();
    for block in choice {
        if let Some(native) = block.native_item() {
            find_thought_signatures_in_json(native, &mut sigs);
        }
    }
    find_thought_signatures_in_json(raw, &mut sigs);
    sigs
}

fn find_thought_signatures_in_json(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                if (k == "thoughtSignature" || k == "thought_signature")
                    && let Some(sig) = v.as_str()
                    && !sig.is_empty()
                    && !out.iter().any(|existing| existing == sig)
                {
                    out.push(sig.to_owned());
                }
                find_thought_signatures_in_json(v, out);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                find_thought_signatures_in_json(item, out);
            }
        }
        _ => {}
    }
}

fn build_provider_metadata(
    choice: &[AssistantContent],
    raw: &Value,
    sigs: &[String],
    redactor: &SecretRedactor,
) -> Option<Value> {
    let native_parts: Vec<Value> = choice
        .iter()
        .filter_map(|block| block.native_item().map(|v| redactor.redact_json(v)))
        .collect();

    if sigs.is_empty() && native_parts.is_empty() && raw.is_null() {
        return None;
    }

    let redacted_sigs: Vec<String> = sigs.iter().map(|s| redactor.redact_str(s)).collect();
    Some(json!({
        "thought_signatures": redacted_sigs,
        "native_parts": native_parts,
        "raw_present": !raw.is_null(),
    }))
}

// =============================================================================
// Opt-In OpenTelemetry OTLP Layer (`#[cfg(feature = "otel")]`)
// =============================================================================

/// Lifetime guard owning an opt-in OpenTelemetry [`opentelemetry_sdk::trace::SdkTracerProvider`].
///
/// Flushes and shuts down the OTLP batch exporter cleanly when dropped or explicitly shut down.
#[cfg(feature = "otel")]
pub struct OtelGuard {
    provider: opentelemetry_sdk::trace::SdkTracerProvider,
}

#[cfg(feature = "otel")]
impl fmt::Debug for OtelGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OtelGuard").finish_non_exhaustive()
    }
}

#[cfg(feature = "otel")]
impl OtelGuard {
    /// Flushes pending spans and shuts down the OTLP tracer provider.
    ///
    /// # Errors
    /// Returns [`AiError::Telemetry`] if shutdown reports an error.
    pub fn shutdown(self) -> Result<()> {
        self.provider
            .shutdown()
            .map_err(|err| AiError::Telemetry(format!("OTLP shutdown failed: {err}")))
    }
}

#[cfg(feature = "otel")]
impl Drop for OtelGuard {
    fn drop(&mut self) {
        let _ = self.provider.shutdown();
    }
}

/// Strips URL query/fragment components, scrubs embedded URL userinfo, and applies
/// [`SecretRedactor`] before logging an OTLP endpoint so secrets can never reach log sinks.
#[cfg(any(feature = "otel", test))]
fn sanitize_otlp_endpoint_for_log(endpoint: &str) -> String {
    let without_query_or_fragment = endpoint.split(['?', '#']).next().unwrap_or(endpoint).trim();

    let without_userinfo =
        if let Some((scheme, after_scheme)) = without_query_or_fragment.split_once("://") {
            let authority_end = after_scheme.find('/').unwrap_or(after_scheme.len());
            let (authority, rest) = after_scheme.split_at(authority_end);
            if let Some((_, host)) = authority.rsplit_once('@') {
                format!(
                    "{scheme}://{}@{host}{rest}",
                    crate::secrets::REDACTED_PLACEHOLDER
                )
            } else {
                without_query_or_fragment.to_owned()
            }
        } else {
            without_query_or_fragment.to_owned()
        };

    SecretRedactor::new().redact_str(&without_userinfo)
}

/// Initializes an opt-in OpenTelemetry OTLP/HTTP `tracing` layer streaming `rig_core::telemetry`
/// `gen_ai.*` spans directly to Arize Phoenix, Langfuse, Jaeger, or any OTLP/HTTP collector.
///
/// Zero runtime overhead when the `otel` Cargo feature is disabled or when no endpoint is set.
/// Must be called within an active Tokio runtime so the async batch span processor can run.
///
/// # Errors
/// Returns [`AiError::Telemetry`] if `endpoint`/`service_name` are invalid, no Tokio runtime is
/// active, or the OTLP HTTP exporter cannot be built.
#[cfg(feature = "otel")]
pub fn init_otlp_layer<S>(
    endpoint: &str,
    service_name: &str,
) -> Result<(
    tracing_opentelemetry::OpenTelemetryLayer<S, opentelemetry_sdk::trace::Tracer>,
    OtelGuard,
)>
where
    S: tracing::Subscriber + for<'span> tracing_subscriber::registry::LookupSpan<'span>,
{
    use opentelemetry::trace::TracerProvider as _;
    use opentelemetry_otlp::{Protocol, WithExportConfig};
    use opentelemetry_sdk::Resource;
    use opentelemetry_sdk::trace::SdkTracerProvider;

    let endpoint = endpoint.trim();
    if endpoint.is_empty() {
        return Err(AiError::Telemetry(
            "OTLP endpoint must not be empty".to_owned(),
        ));
    }
    if service_name.trim().is_empty() {
        return Err(AiError::Telemetry(
            "OTLP service_name must not be empty".to_owned(),
        ));
    }
    if tokio::runtime::Handle::try_current().is_err() {
        return Err(AiError::Telemetry(
            "init_otlp_layer requires an active Tokio runtime".to_owned(),
        ));
    }

    let redactor = SecretRedactor::new();
    let logged_endpoint = sanitize_otlp_endpoint_for_log(endpoint);

    let exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_protocol(Protocol::HttpBinary)
        .with_endpoint(endpoint)
        .build()
        .map_err(|err| {
            AiError::Telemetry(format!(
                "failed to build OTLP span exporter: {}",
                redactor.redact_str(&err.to_string())
            ))
        })?;

    let resource = Resource::builder()
        .with_service_name(service_name.to_owned())
        .build();

    let provider = SdkTracerProvider::builder()
        .with_resource(resource)
        .with_batch_exporter(exporter)
        .build();

    let tracer = provider.tracer(service_name.to_owned());
    let layer = tracing_opentelemetry::layer().with_tracer(tracer);

    tracing::info!(
        endpoint = %logged_endpoint,
        service_name,
        "initialized opt-in OTLP/HTTP tracing layer for gen_ai.* spans"
    );

    Ok((layer, OtelGuard { provider }))
}

/// Verifies that the optional `OpenTelemetry` OTLP exporter and `tracing-opentelemetry` layer types
/// are linked and ready when built with `--features otel`.
#[cfg(feature = "otel")]
#[must_use]
pub fn otel_exporter_layer_ready() -> bool {
    let builder = opentelemetry_otlp::SpanExporter::builder().with_http();
    let provider = opentelemetry_sdk::trace::SdkTracerProvider::builder().build();
    let tracer = opentelemetry::trace::TracerProvider::tracer(&provider, "opendj-ai");
    let ctx = tracing_opentelemetry::OpenTelemetrySpanExt::context(&tracing::Span::current());
    tracing::debug!(
        exporter = std::any::type_name_of_val(&builder),
        tracer = std::any::type_name_of_val(&tracer),
        context = std::any::type_name_of_val(&ctx),
        "verified opentelemetry otlp http exporter pipeline"
    );
    provider.shutdown().is_ok()
}

#[cfg(test)]
mod tests {
    use super::sanitize_otlp_endpoint_for_log;

    #[test]
    fn sanitize_otlp_endpoint_strips_queries_userinfo_and_tokens() {
        assert_eq!(
            sanitize_otlp_endpoint_for_log("http://127.0.0.1:4318/v1/traces"),
            "http://127.0.0.1:4318/v1/traces"
        );
        assert_eq!(
            sanitize_otlp_endpoint_for_log(
                "http://127.0.0.1:4318/v1/traces?key=test-fake-otlp-query-key-001&token=my-tok"
            ),
            "http://127.0.0.1:4318/v1/traces"
        );
        let scrubbed_userinfo = sanitize_otlp_endpoint_for_log(
            "https://pk-lf-123:sk-proj-secret1234567890@cloud.langfuse.com/api/public/otel?api_key=abc#frag",
        );
        assert_eq!(
            scrubbed_userinfo,
            "https://[REDACTED]@cloud.langfuse.com/api/public/otel"
        );
        assert!(!scrubbed_userinfo.contains("pk-lf-123"));
        assert!(!scrubbed_userinfo.contains("sk-proj-secret"));
        assert!(!scrubbed_userinfo.contains("api_key"));

        let synthetic_google_token = ["AIza", "Sy", "SuperSecretKey1234567890"].concat();
        let scrubbed_path = sanitize_otlp_endpoint_for_log(&format!(
            "https://otlp.example.com/v1/{synthetic_google_token}/traces"
        ));
        assert_eq!(
            scrubbed_path,
            "https://otlp.example.com/v1/[REDACTED]/traces"
        );
    }
}
