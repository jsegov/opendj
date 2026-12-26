//! SQLite `V3` AI observability trace, span, and user eval feedback DTOs, transactional writers,
//! and read queries (`ai_traces`, `ai_trace_spans`, `ai_trace_feedback`).
//!
//! All enum fields align canonically with [`opendj_core::trace`] wire strings and SQLite `V3`
//! `CHECK` constraints.

use opendj_core::trace::{
    AiFeedbackTag, AiProviderKind, AiSpanKind, AiSpanStatus, AiTraceSource, AiTraceStatus,
};
use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, Row, Transaction, params, params_from_iter};
use serde::{Deserialize, Serialize};

use crate::reader::corrupt_int;
use crate::{DbError, Result};

/// Input payload for inserting a new top-level AI trace row into `ai_traces`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewAiTrace {
    /// Unique trace identifier (`UUIDv4` or 128-bit `OTel` hex trace ID).
    pub trace_id: String,
    /// Product surface that originated the trace (`set_ide`, `voice`, `pivot`, `eval`).
    pub source: AiTraceSource,
    /// Optional owning `set_plans.id` (`ON DELETE SET NULL`).
    pub plan_id: Option<String>,
    /// Optional conversation turn identifier linking trace rows to `set_plan_messages.turn_id`.
    pub turn_id: Option<String>,
    /// LLM / AI provider backend kind (`gemini`, `anthropic`, `openai`, `local_openai_compat`, `mock`).
    pub provider: AiProviderKind,
    /// Provider model identifier (e.g., `"gemini-2.5-pro"`).
    pub model: String,
    /// Current or terminal trace status (`ok`, `error`, `cancelled`).
    pub status: AiTraceStatus,
    /// Redacted short prompt summary for Trace Inspector list display.
    pub prompt_summary: String,
    /// SHA-256 hex digest of active `StyleProfile` + library/set snapshot.
    pub context_hash: String,
    /// Total prompt/input tokens consumed.
    pub input_tokens: u64,
    /// Total completion/output tokens generated.
    pub output_tokens: u64,
    /// Prompt tokens served from provider context cache.
    pub cached_tokens: u64,
    /// End-to-end wall-clock trace latency in milliseconds.
    pub latency_ms: u64,
    /// Lint error count before the agent turn / auto-repair pass.
    pub lint_errors_before: u32,
    /// Lint error count after the agent turn / auto-repair pass.
    pub lint_errors_after: u32,
    /// Optional redacted terminal error message.
    pub error_message: Option<String>,
    /// Trace start timestamp (Unix milliseconds or seconds; must be monotonic with `ended_at`).
    pub started_at: i64,
    /// Trace completion timestamp (`>= started_at`, may equal `started_at` while streaming).
    pub ended_at: i64,
}

impl NewAiTrace {
    /// Validates required identifiers and numeric bounds before persistence.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if any invariant is violated.
    pub fn validate(&self) -> Result<()> {
        if self.trace_id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "ai_traces.trace_id must not be empty".to_owned(),
            ));
        }
        if self.model.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "ai_traces.model must not be empty".to_owned(),
            ));
        }
        if self.ended_at < self.started_at {
            return Err(DbError::InvalidArgument(format!(
                "ai_traces.ended_at ({}) must be >= started_at ({})",
                self.ended_at, self.started_at
            )));
        }
        let _ = u64_to_nonneg_i64("ai_traces.input_tokens", self.input_tokens)?;
        let _ = u64_to_nonneg_i64("ai_traces.output_tokens", self.output_tokens)?;
        let _ = u64_to_nonneg_i64("ai_traces.cached_tokens", self.cached_tokens)?;
        let _ = u64_to_nonneg_i64("ai_traces.latency_ms", self.latency_ms)?;
        Ok(())
    }
}

/// Completion update applied by [`crate::LibraryDb::finish_ai_trace`] when an incrementally
/// persisted streaming trace terminates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinishAiTraceUpdate {
    /// Target `ai_traces.trace_id` to finalize.
    pub trace_id: String,
    /// Terminal status (`ok`, `error`, `cancelled`).
    pub status: AiTraceStatus,
    /// Final total input tokens.
    pub input_tokens: u64,
    /// Final total output tokens.
    pub output_tokens: u64,
    /// Final total cached prompt tokens.
    pub cached_tokens: u64,
    /// Final end-to-end latency in milliseconds.
    pub latency_ms: u64,
    /// Pre-turn lint error count.
    pub lint_errors_before: u32,
    /// Post-turn / post-repair lint error count.
    pub lint_errors_after: u32,
    /// Optional redacted terminal error message.
    pub error_message: Option<String>,
    /// Final completion timestamp.
    pub ended_at: i64,
}

impl FinishAiTraceUpdate {
    /// Validates target trace ID and numeric bounds before persistence.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if `trace_id` is empty or numeric fields overflow `i64`.
    pub fn validate(&self) -> Result<()> {
        if self.trace_id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "finish_ai_trace trace_id must not be empty".to_owned(),
            ));
        }
        let _ = u64_to_nonneg_i64("ai_traces.input_tokens", self.input_tokens)?;
        let _ = u64_to_nonneg_i64("ai_traces.output_tokens", self.output_tokens)?;
        let _ = u64_to_nonneg_i64("ai_traces.cached_tokens", self.cached_tokens)?;
        let _ = u64_to_nonneg_i64("ai_traces.latency_ms", self.latency_ms)?;
        Ok(())
    }
}

/// Input payload for inserting a span row into `ai_trace_spans`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewAiTraceSpan {
    /// Unique span identifier (`64`-bit hex or `UUID`).
    pub span_id: String,
    /// Owning `ai_traces.trace_id` (`ON DELETE CASCADE`).
    pub trace_id: String,
    /// Optional parent `span_id` linking tool calls and bounded `JoinSet` fan-out subagents.
    pub parent_span_id: Option<String>,
    /// Structural span category (`agent_turn`, `llm_call`, `tool_call`, `subagent`, `voice_turn`, `lint_check`).
    pub span_kind: AiSpanKind,
    /// Human-readable operation name (e.g., `"solve_set_arc"`, `"critic:pacing"`, `"gemini-2.5-pro"`).
    pub name: String,
    /// Terminal span outcome (`ok`, `error`, `cancelled`, `skipped`).
    pub status: AiSpanStatus,
    /// Serialized JSON object of `gen_ai.*` attributes, `thoughtSignature` flag, and model params.
    pub attributes_json: String,
    /// Optional redacted prompt / tool args / injected telemetry JSON payload.
    pub input_json: Option<String>,
    /// Optional redacted completion / reasoning summary / tool result / diff JSON payload.
    pub output_json: Option<String>,
    /// Prompt/input tokens attributed to this span.
    pub input_tokens: u64,
    /// Completion/output tokens attributed to this span.
    pub output_tokens: u64,
    /// Wall-clock span duration in milliseconds.
    pub latency_ms: u64,
    /// Span start timestamp.
    pub started_at: i64,
    /// Span end timestamp (`>= started_at`).
    pub ended_at: i64,
}

impl NewAiTraceSpan {
    /// Validates required identifiers and numeric bounds before persistence.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if any invariant fails.
    pub fn validate(&self) -> Result<()> {
        if self.span_id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "ai_trace_spans.span_id must not be empty".to_owned(),
            ));
        }
        if self.trace_id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "ai_trace_spans.trace_id must not be empty".to_owned(),
            ));
        }
        if self.name.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "ai_trace_spans.name must not be empty".to_owned(),
            ));
        }
        if self.ended_at < self.started_at {
            return Err(DbError::InvalidArgument(format!(
                "ai_trace_spans.ended_at ({}) must be >= started_at ({})",
                self.ended_at, self.started_at
            )));
        }
        let _ = u64_to_nonneg_i64("ai_trace_spans.input_tokens", self.input_tokens)?;
        let _ = u64_to_nonneg_i64("ai_trace_spans.output_tokens", self.output_tokens)?;
        let _ = u64_to_nonneg_i64("ai_trace_spans.latency_ms", self.latency_ms)?;
        Ok(())
    }
}

/// Persisted `ai_trace_spans` row returned by [`crate::LibraryDb::get_ai_trace_detail`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiTraceSpanRecord {
    /// Unique span identifier.
    pub span_id: String,
    /// Owning trace identifier.
    pub trace_id: String,
    /// Optional parent span identifier.
    pub parent_span_id: Option<String>,
    /// Structural span kind.
    pub span_kind: AiSpanKind,
    /// Operation name.
    pub name: String,
    /// Terminal span status.
    pub status: AiSpanStatus,
    /// Serialized `gen_ai.*` attributes JSON object.
    pub attributes_json: String,
    /// Optional redacted input payload JSON.
    pub input_json: Option<String>,
    /// Optional redacted output payload JSON.
    pub output_json: Option<String>,
    /// Input tokens attributed to this span.
    pub input_tokens: u64,
    /// Output tokens attributed to this span.
    pub output_tokens: u64,
    /// Span latency in milliseconds.
    pub latency_ms: u64,
    /// Span start timestamp.
    pub started_at: i64,
    /// Span end timestamp.
    pub ended_at: i64,
}

/// Query filter for [`crate::LibraryDb::list_ai_traces`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiTraceFilter {
    /// Optional product surface filter (`set_ide`, `voice`, `pivot`, `eval`).
    pub source: Option<AiTraceSource>,
    /// Optional owning set plan ID filter.
    pub plan_id: Option<String>,
    /// Optional provider filter.
    pub provider: Option<AiProviderKind>,
    /// Optional terminal status filter.
    pub status: Option<AiTraceStatus>,
    /// Optional maximum number of rows returned.
    pub limit: Option<usize>,
    /// Optional row offset for pagination.
    pub offset: Option<usize>,
}

/// Summary row for a persisted `ai_traces` record with inline span & feedback triage rollups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiTraceSummary {
    /// Unique trace identifier.
    pub trace_id: String,
    /// Product surface that originated the trace.
    pub source: AiTraceSource,
    /// Optional owning `set_plans.id` (`None` if unbound or parent set plan was deleted).
    pub plan_id: Option<String>,
    /// Optional turn identifier.
    pub turn_id: Option<String>,
    /// Provider kind.
    pub provider: AiProviderKind,
    /// Model name.
    pub model: String,
    /// Terminal status.
    pub status: AiTraceStatus,
    /// Redacted short prompt summary.
    pub prompt_summary: String,
    /// Active context snapshot SHA-256 digest.
    pub context_hash: String,
    /// Total input tokens.
    pub input_tokens: u64,
    /// Total output tokens.
    pub output_tokens: u64,
    /// Total cached prompt tokens.
    pub cached_tokens: u64,
    /// End-to-end latency in milliseconds.
    pub latency_ms: u64,
    /// Pre-turn lint error count.
    pub lint_errors_before: u32,
    /// Post-turn / post-repair lint error count.
    pub lint_errors_after: u32,
    /// Optional redacted terminal error message.
    pub error_message: Option<String>,
    /// Trace start timestamp.
    pub started_at: i64,
    /// Trace end timestamp.
    pub ended_at: i64,
    /// Total persisted spans belonging to this trace.
    pub span_count: u32,
    /// Total user feedback entries recorded against this trace.
    pub feedback_count: u32,
    /// Most recent user rating (`Some(1)` thumbs up, `Some(-1)` thumbs down, or `None`).
    pub latest_rating: Option<i8>,
}

/// Complete trace inspection payload returned by [`crate::LibraryDb::get_ai_trace_detail`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiTraceDetail {
    /// Top-level trace metadata & summary counters.
    pub trace: AiTraceSummary,
    /// All child spans ordered chronologically (`started_at ASC, span_id ASC`).
    pub spans: Vec<AiTraceSpanRecord>,
    /// All user triage feedback entries ordered newest first (`created_at DESC, id DESC`).
    pub feedback: Vec<AiTraceFeedbackRecord>,
}

/// Input payload for recording user `👍/👎` triage feedback on a trace (`ai_trace_feedback`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewAiTraceFeedback {
    /// Target `ai_traces.trace_id` (`ON DELETE CASCADE`).
    pub trace_id: String,
    /// Binary thumbs rating: `-1` (thumbs down) or `+1` (thumbs up).
    pub rating: i8,
    /// Structured triage tags stored in `tags_json`.
    pub tags: Vec<AiFeedbackTag>,
    /// Freeform user triage note.
    pub note: String,
    /// Optional explicit creation timestamp (defaults to current Unix seconds when `None`).
    pub created_at: Option<i64>,
}

impl NewAiTraceFeedback {
    /// Validates `trace_id` and `rating in {-1, 1}` before persistence.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if `trace_id` is empty or `rating` is invalid.
    pub fn validate(&self) -> Result<()> {
        if self.trace_id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "ai_trace_feedback.trace_id must not be empty".to_owned(),
            ));
        }
        if self.rating != -1 && self.rating != 1 {
            return Err(DbError::InvalidArgument(format!(
                "ai_trace_feedback.rating must be -1 or 1, got {}",
                self.rating
            )));
        }
        Ok(())
    }
}

/// Persisted `ai_trace_feedback` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AiTraceFeedbackRecord {
    /// Autoincrement row identifier (`ai_trace_feedback.id`).
    pub id: i64,
    /// Owning trace identifier.
    pub trace_id: String,
    /// Binary thumbs rating (`-1` or `1`).
    pub rating: i8,
    /// Structured feedback triage tags decoded from `tags_json`.
    pub tags: Vec<AiFeedbackTag>,
    /// Freeform note.
    pub note: String,
    /// Creation timestamp.
    pub created_at: i64,
}

fn u64_to_nonneg_i64(col: &str, value: u64) -> Result<i64> {
    i64::try_from(value)
        .map_err(|_| DbError::InvalidArgument(format!("{col} value {value} exceeds i64::MAX")))
}

fn i64_to_u64(col: &str, value: i64) -> Result<u64> {
    u64::try_from(value).map_err(|_| corrupt_int(col, value))
}

fn i64_to_u32(col: &str, value: i64) -> Result<u32> {
    u32::try_from(value).map_err(|_| corrupt_int(col, value))
}

// -----------------------------------------------------------------------------
// Transactional writers (invoked by the dedicated writer thread)
// -----------------------------------------------------------------------------

pub(crate) fn insert_ai_trace_tx(tx: &Transaction<'_>, trace: &NewAiTrace) -> Result<()> {
    trace.validate()?;
    tx.execute(
        "INSERT INTO ai_traces ( \
             trace_id, source, plan_id, turn_id, provider, model, status, \
             prompt_summary, context_hash, input_tokens, output_tokens, cached_tokens, \
             latency_ms, lint_errors_before, lint_errors_after, error_message, \
             started_at, ended_at \
         ) VALUES ( \
             ?1, ?2, ?3, ?4, ?5, ?6, ?7, \
             ?8, ?9, ?10, ?11, ?12, \
             ?13, ?14, ?15, ?16, \
             ?17, ?18 \
         )",
        params![
            trace.trace_id,
            trace.source.as_str(),
            trace.plan_id,
            trace.turn_id,
            trace.provider.as_str(),
            trace.model,
            trace.status.as_str(),
            trace.prompt_summary,
            trace.context_hash,
            u64_to_nonneg_i64("ai_traces.input_tokens", trace.input_tokens)?,
            u64_to_nonneg_i64("ai_traces.output_tokens", trace.output_tokens)?,
            u64_to_nonneg_i64("ai_traces.cached_tokens", trace.cached_tokens)?,
            u64_to_nonneg_i64("ai_traces.latency_ms", trace.latency_ms)?,
            i64::from(trace.lint_errors_before),
            i64::from(trace.lint_errors_after),
            trace.error_message,
            trace.started_at,
            trace.ended_at,
        ],
    )?;
    Ok(())
}

pub(crate) fn append_ai_trace_spans_tx(
    tx: &Transaction<'_>,
    spans: &[NewAiTraceSpan],
) -> Result<usize> {
    if spans.is_empty() {
        return Ok(0);
    }
    for span in spans {
        span.validate()?;
    }
    let mut stmt = tx.prepare(
        "INSERT INTO ai_trace_spans ( \
             span_id, trace_id, parent_span_id, span_kind, name, status, \
             attributes_json, input_json, output_json, \
             input_tokens, output_tokens, latency_ms, started_at, ended_at \
         ) VALUES ( \
             ?1, ?2, ?3, ?4, ?5, ?6, \
             ?7, ?8, ?9, \
             ?10, ?11, ?12, ?13, ?14 \
         )",
    )?;
    for span in spans {
        let attrs = if span.attributes_json.is_empty() {
            "{}"
        } else {
            span.attributes_json.as_str()
        };
        stmt.execute(params![
            span.span_id,
            span.trace_id,
            span.parent_span_id,
            span.span_kind.as_str(),
            span.name,
            span.status.as_str(),
            attrs,
            span.input_json,
            span.output_json,
            u64_to_nonneg_i64("ai_trace_spans.input_tokens", span.input_tokens)?,
            u64_to_nonneg_i64("ai_trace_spans.output_tokens", span.output_tokens)?,
            u64_to_nonneg_i64("ai_trace_spans.latency_ms", span.latency_ms)?,
            span.started_at,
            span.ended_at,
        ])?;
    }
    Ok(spans.len())
}

pub(crate) fn record_ai_trace_tx(
    tx: &Transaction<'_>,
    trace: &NewAiTrace,
    spans: &[NewAiTraceSpan],
) -> Result<()> {
    for span in spans {
        if span.trace_id != trace.trace_id {
            return Err(DbError::InvalidArgument(format!(
                "span '{}' trace_id '{}' does not match parent trace_id '{}'",
                span.span_id, span.trace_id, trace.trace_id
            )));
        }
    }
    insert_ai_trace_tx(tx, trace)?;
    let _ = append_ai_trace_spans_tx(tx, spans)?;
    Ok(())
}

pub(crate) fn finish_ai_trace_tx(
    tx: &Transaction<'_>,
    update: &FinishAiTraceUpdate,
) -> Result<bool> {
    update.validate()?;
    let rows = tx.execute(
        "UPDATE ai_traces SET \
             status             = ?2, \
             input_tokens       = ?3, \
             output_tokens      = ?4, \
             cached_tokens      = ?5, \
             latency_ms         = ?6, \
             lint_errors_before = ?7, \
             lint_errors_after  = ?8, \
             error_message      = ?9, \
             ended_at           = ?10 \
         WHERE trace_id = ?1",
        params![
            update.trace_id,
            update.status.as_str(),
            u64_to_nonneg_i64("ai_traces.input_tokens", update.input_tokens)?,
            u64_to_nonneg_i64("ai_traces.output_tokens", update.output_tokens)?,
            u64_to_nonneg_i64("ai_traces.cached_tokens", update.cached_tokens)?,
            u64_to_nonneg_i64("ai_traces.latency_ms", update.latency_ms)?,
            i64::from(update.lint_errors_before),
            i64::from(update.lint_errors_after),
            update.error_message,
            update.ended_at,
        ],
    )?;
    Ok(rows > 0)
}

pub(crate) fn insert_ai_trace_feedback_tx(
    tx: &Transaction<'_>,
    feedback: &NewAiTraceFeedback,
    now: i64,
) -> Result<i64> {
    feedback.validate()?;
    let tags_json = serde_json::to_string(&feedback.tags)?;
    let created_at = feedback.created_at.unwrap_or(now);
    let id: i64 = tx.query_row(
        "INSERT INTO ai_trace_feedback (trace_id, rating, tags_json, note, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5) \
         RETURNING id",
        params![
            feedback.trace_id,
            i64::from(feedback.rating),
            tags_json,
            feedback.note,
            created_at,
        ],
        |row| row.get(0),
    )?;
    Ok(id)
}

// -----------------------------------------------------------------------------
// Concurrent read queries
// -----------------------------------------------------------------------------

const TRACE_SUMMARY_SELECT_COLS: &str = "\
    t.trace_id, t.source, t.plan_id, t.turn_id, t.provider, t.model, t.status, \
    t.prompt_summary, t.context_hash, t.input_tokens, t.output_tokens, t.cached_tokens, \
    t.latency_ms, t.lint_errors_before, t.lint_errors_after, t.error_message, \
    t.started_at, t.ended_at, \
    (SELECT COUNT(*) FROM ai_trace_spans s WHERE s.trace_id = t.trace_id) AS span_count, \
    (SELECT COUNT(*) FROM ai_trace_feedback f WHERE f.trace_id = t.trace_id) AS feedback_count, \
    (SELECT f.rating FROM ai_trace_feedback f WHERE f.trace_id = t.trace_id ORDER BY f.created_at DESC, f.id DESC LIMIT 1) AS latest_rating";

struct RawTraceSummaryRow {
    trace_id: String,
    source: String,
    plan_id: Option<String>,
    turn_id: Option<String>,
    provider: String,
    model: String,
    status: String,
    prompt_summary: String,
    context_hash: String,
    input_tokens: i64,
    output_tokens: i64,
    cached_tokens: i64,
    latency_ms: i64,
    lint_errors_before: i64,
    lint_errors_after: i64,
    error_message: Option<String>,
    started_at: i64,
    ended_at: i64,
    span_count: i64,
    feedback_count: i64,
    latest_rating: Option<i64>,
}

fn extract_raw_trace_summary(row: &Row<'_>) -> rusqlite::Result<RawTraceSummaryRow> {
    Ok(RawTraceSummaryRow {
        trace_id: row.get(0)?,
        source: row.get(1)?,
        plan_id: row.get(2)?,
        turn_id: row.get(3)?,
        provider: row.get(4)?,
        model: row.get(5)?,
        status: row.get(6)?,
        prompt_summary: row.get(7)?,
        context_hash: row.get(8)?,
        input_tokens: row.get(9)?,
        output_tokens: row.get(10)?,
        cached_tokens: row.get(11)?,
        latency_ms: row.get(12)?,
        lint_errors_before: row.get(13)?,
        lint_errors_after: row.get(14)?,
        error_message: row.get(15)?,
        started_at: row.get(16)?,
        ended_at: row.get(17)?,
        span_count: row.get(18)?,
        feedback_count: row.get(19)?,
        latest_rating: row.get(20)?,
    })
}

fn convert_raw_trace_summary(raw: RawTraceSummaryRow) -> Result<AiTraceSummary> {
    let latest_rating = raw
        .latest_rating
        .map(|v| {
            i8::try_from(v)
                .ok()
                .filter(|&r| r == -1 || r == 1)
                .ok_or_else(|| corrupt_int("ai_trace_feedback.rating", v))
        })
        .transpose()?;

    Ok(AiTraceSummary {
        trace_id: raw.trace_id,
        source: AiTraceSource::parse_str(&raw.source)?,
        plan_id: raw.plan_id,
        turn_id: raw.turn_id,
        provider: AiProviderKind::parse_str(&raw.provider)?,
        model: raw.model,
        status: AiTraceStatus::parse_str(&raw.status)?,
        prompt_summary: raw.prompt_summary,
        context_hash: raw.context_hash,
        input_tokens: i64_to_u64("ai_traces.input_tokens", raw.input_tokens)?,
        output_tokens: i64_to_u64("ai_traces.output_tokens", raw.output_tokens)?,
        cached_tokens: i64_to_u64("ai_traces.cached_tokens", raw.cached_tokens)?,
        latency_ms: i64_to_u64("ai_traces.latency_ms", raw.latency_ms)?,
        lint_errors_before: i64_to_u32("ai_traces.lint_errors_before", raw.lint_errors_before)?,
        lint_errors_after: i64_to_u32("ai_traces.lint_errors_after", raw.lint_errors_after)?,
        error_message: raw.error_message,
        started_at: raw.started_at,
        ended_at: raw.ended_at,
        span_count: i64_to_u32("ai_trace_spans.count", raw.span_count)?,
        feedback_count: i64_to_u32("ai_trace_feedback.count", raw.feedback_count)?,
        latest_rating,
    })
}

/// Lists persisted AI traces matching `filter`, ordered newest first (`started_at DESC, trace_id DESC`).
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn list_ai_traces(conn: &Connection, filter: &AiTraceFilter) -> Result<Vec<AiTraceSummary>> {
    let mut conditions: Vec<&'static str> = Vec::new();
    let mut params_vec: Vec<Value> = Vec::new();

    if let Some(source) = filter.source {
        conditions.push("t.source = ?");
        params_vec.push(Value::Text(source.as_str().to_owned()));
    }
    if let Some(ref plan_id) = filter.plan_id {
        conditions.push("t.plan_id = ?");
        params_vec.push(Value::Text(plan_id.clone()));
    }
    if let Some(provider) = filter.provider {
        conditions.push("t.provider = ?");
        params_vec.push(Value::Text(provider.as_str().to_owned()));
    }
    if let Some(status) = filter.status {
        conditions.push("t.status = ?");
        params_vec.push(Value::Text(status.as_str().to_owned()));
    }

    let where_clause = if conditions.is_empty() {
        String::new()
    } else {
        format!(" WHERE {}", conditions.join(" AND "))
    };

    let pagination_clause = match (filter.limit, filter.offset) {
        (Some(limit), Some(offset)) => {
            params_vec.push(Value::Integer(i64::try_from(limit).unwrap_or(i64::MAX)));
            params_vec.push(Value::Integer(i64::try_from(offset).unwrap_or(i64::MAX)));
            " LIMIT ? OFFSET ?"
        }
        (Some(limit), None) => {
            params_vec.push(Value::Integer(i64::try_from(limit).unwrap_or(i64::MAX)));
            " LIMIT ?"
        }
        (None, Some(offset)) => {
            params_vec.push(Value::Integer(i64::try_from(offset).unwrap_or(i64::MAX)));
            " LIMIT -1 OFFSET ?"
        }
        (None, None) => "",
    };

    let sql = format!(
        "SELECT {TRACE_SUMMARY_SELECT_COLS} \
         FROM ai_traces t{where_clause} \
         ORDER BY t.started_at DESC, t.trace_id DESC{pagination_clause}"
    );

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(
        params_from_iter(params_vec.iter()),
        extract_raw_trace_summary,
    )?;

    let mut out = Vec::new();
    for row_res in rows {
        out.push(convert_raw_trace_summary(row_res?)?);
    }
    Ok(out)
}

/// Fetches a single trace along with its chronologically ordered spans and newest-first feedback.
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn get_ai_trace_detail(conn: &Connection, trace_id: &str) -> Result<Option<AiTraceDetail>> {
    let sql = format!(
        "SELECT {TRACE_SUMMARY_SELECT_COLS} \
         FROM ai_traces t \
         WHERE t.trace_id = ?1"
    );
    let raw_trace = conn
        .query_row(&sql, params![trace_id], extract_raw_trace_summary)
        .optional()?;
    let Some(raw_trace) = raw_trace else {
        return Ok(None);
    };
    let trace = convert_raw_trace_summary(raw_trace)?;

    let mut span_stmt = conn.prepare(
        "SELECT span_id, trace_id, parent_span_id, span_kind, name, status, \
                attributes_json, input_json, output_json, \
                input_tokens, output_tokens, latency_ms, started_at, ended_at \
         FROM ai_trace_spans \
         WHERE trace_id = ?1 \
         ORDER BY started_at ASC, span_id ASC",
    )?;
    let span_rows = span_stmt.query_map(params![trace_id], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, Option<String>>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, String>(4)?,
            row.get::<_, String>(5)?,
            row.get::<_, String>(6)?,
            row.get::<_, Option<String>>(7)?,
            row.get::<_, Option<String>>(8)?,
            row.get::<_, i64>(9)?,
            row.get::<_, i64>(10)?,
            row.get::<_, i64>(11)?,
            row.get::<_, i64>(12)?,
            row.get::<_, i64>(13)?,
        ))
    })?;

    let mut spans = Vec::new();
    for row_res in span_rows {
        let (
            span_id,
            row_trace_id,
            parent_span_id,
            span_kind_str,
            name,
            status_str,
            attributes_json,
            input_json,
            output_json,
            input_tokens,
            output_tokens,
            latency_ms,
            started_at,
            ended_at,
        ) = row_res?;
        spans.push(AiTraceSpanRecord {
            span_id,
            trace_id: row_trace_id,
            parent_span_id,
            span_kind: AiSpanKind::parse_str(&span_kind_str)?,
            name,
            status: AiSpanStatus::parse_str(&status_str)?,
            attributes_json,
            input_json,
            output_json,
            input_tokens: i64_to_u64("ai_trace_spans.input_tokens", input_tokens)?,
            output_tokens: i64_to_u64("ai_trace_spans.output_tokens", output_tokens)?,
            latency_ms: i64_to_u64("ai_trace_spans.latency_ms", latency_ms)?,
            started_at,
            ended_at,
        });
    }

    let feedback = list_ai_trace_feedback(conn, trace_id)?;

    Ok(Some(AiTraceDetail {
        trace,
        spans,
        feedback,
    }))
}

/// Lists all feedback records for `trace_id`, ordered newest first (`created_at DESC, id DESC`).
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn list_ai_trace_feedback(
    conn: &Connection,
    trace_id: &str,
) -> Result<Vec<AiTraceFeedbackRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, trace_id, rating, tags_json, note, created_at \
         FROM ai_trace_feedback \
         WHERE trace_id = ?1 \
         ORDER BY created_at DESC, id DESC",
    )?;
    let rows = stmt.query_map(params![trace_id], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, i64>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, String>(4)?,
            row.get::<_, i64>(5)?,
        ))
    })?;

    let mut out = Vec::new();
    for row_res in rows {
        let (id, row_trace_id, rating_raw, tags_json, note, created_at) = row_res?;
        let rating = i8::try_from(rating_raw)
            .ok()
            .filter(|&r| r == -1 || r == 1)
            .ok_or_else(|| corrupt_int("ai_trace_feedback.rating", rating_raw))?;
        let raw_tags: Vec<String> = serde_json::from_str(&tags_json)?;
        let tags = raw_tags
            .into_iter()
            .map(|t| AiFeedbackTag::parse_str_lossy(&t))
            .collect();
        out.push(AiTraceFeedbackRecord {
            id,
            trace_id: row_trace_id,
            rating,
            tags,
            note,
            created_at,
        });
    }
    Ok(out)
}
