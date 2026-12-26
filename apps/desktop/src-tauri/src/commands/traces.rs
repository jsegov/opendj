//! Phase-2 AI observability trace listing, detail waterfall inspection, `👍/👎` triage feedback,
//! and 1-click redacted JSONL eval case export commands.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

use opendj_ai::{export_eval_case_jsonl, export_trace_as_eval_case};
use opendj_core::AiFeedbackTag;
use opendj_db::{AiTraceFilter, NewAiTraceFeedback};
use tauri::State;

use crate::dto::{
    AiTraceDetailDto, AiTraceFeedbackDto, AiTraceSummaryDto, ExportTraceEvalCaseRequest,
    ExportTraceEvalCaseResultDto, ListAiTracesRequest, SubmitTraceFeedbackRequest,
};
use crate::error::{BackendError, Result};
use crate::state::{AppState, validate_export_target_path};

// ============================================================================
// Pure-Rust Service Methods (directly testable without a Tauri WebView)
// ============================================================================

/// Lists persisted SQLite `V3` AI traces matching `req`, ordered newest first.
///
/// # Errors
/// Returns [`BackendError::Db`] on SQLite query failure.
pub fn list_ai_traces_service(
    state: &AppState,
    req: &ListAiTracesRequest,
) -> Result<Vec<AiTraceSummaryDto>> {
    let filter = AiTraceFilter::from(req);
    let traces = state.db().list_ai_traces(&filter)?;
    tracing::debug!(
        count = traces.len(),
        plan_id = ?req.plan_id,
        source = ?req.source,
        "listed AI traces"
    );
    Ok(traces.into_iter().map(AiTraceSummaryDto::from).collect())
}

/// Fetches a single AI trace along with its chronologically ordered child spans and newest-first
/// user `👍/👎` triage feedback.
///
/// # Errors
/// Returns [`BackendError::NotFound`] if `trace_id` does not exist, or [`BackendError::Db`] on
/// query failure.
pub fn get_ai_trace_detail_service(state: &AppState, trace_id: &str) -> Result<AiTraceDetailDto> {
    let trimmed = trace_id.trim();
    if trimmed.is_empty() {
        return Err(BackendError::InvalidArgument(
            "trace_id must not be empty".to_owned(),
        ));
    }
    let detail = state
        .db()
        .get_ai_trace_detail(trimmed)?
        .ok_or_else(|| BackendError::NotFound(format!("AI trace '{trimmed}' not found")))?;
    tracing::debug!(
        trace_id = trimmed,
        spans = detail.spans.len(),
        feedback = detail.feedback.len(),
        "loaded AI trace detail"
    );
    Ok(detail.into())
}

/// Persists user `👍/👎` triage feedback (`rating in {-1, 1}`, structured tags, and redacted
/// freeform note) against `req.trace_id`.
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if `trace_id` is empty or `rating` is not `-1 | 1`,
/// [`BackendError::NotFound`] if `trace_id` does not exist, or [`BackendError::Db`] on write error.
pub fn submit_trace_feedback_service(
    state: &AppState,
    req: &SubmitTraceFeedbackRequest,
) -> Result<AiTraceFeedbackDto> {
    let trace_id = req.trace_id.trim();
    if trace_id.is_empty() {
        return Err(BackendError::InvalidArgument(
            "trace_id must not be empty".to_owned(),
        ));
    }
    if req.rating != -1 && req.rating != 1 {
        return Err(BackendError::InvalidArgument(format!(
            "rating must be -1 or 1, got {}",
            req.rating
        )));
    }
    if state.db().get_ai_trace_detail(trace_id)?.is_none() {
        return Err(BackendError::NotFound(format!(
            "AI trace '{trace_id}' not found"
        )));
    }

    let rating_i8 = i8::try_from(req.rating)
        .map_err(|_| BackendError::InvalidArgument("rating out of range".to_owned()))?;
    let tags: Vec<AiFeedbackTag> = req.tags.iter().copied().map(AiFeedbackTag::from).collect();
    let redacted_note = state.secret_redactor().redact_str(req.note.trim());
    let created_at = now_unix_secs();

    let id = state.db().insert_ai_trace_feedback(NewAiTraceFeedback {
        trace_id: trace_id.to_owned(),
        rating: rating_i8,
        tags,
        note: redacted_note.clone(),
        created_at: Some(created_at),
    })?;

    tracing::info!(
        trace_id,
        feedback_id = id,
        rating = req.rating,
        tag_count = req.tags.len(),
        "recorded AI trace feedback"
    );

    Ok(AiTraceFeedbackDto {
        id,
        trace_id: trace_id.to_owned(),
        rating: req.rating,
        tags: req.tags.clone(),
        note: redacted_note,
        created_at,
    })
}

/// Exports a persisted AI trace, its child spans, user feedback, active `StyleProfile`, and
/// anonymized catalog subset into a single redacted JSONL eval case line (optionally appending to
/// a validated host path).
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if `trace_id` is empty or `save_to_path` fails path
/// safety validation, [`BackendError::Ai`] if `trace_id` does not exist or serialization fails, or
/// [`BackendError::Io`] if writing the output file fails.
pub fn export_trace_eval_case_service(
    state: &AppState,
    req: &ExportTraceEvalCaseRequest,
) -> Result<ExportTraceEvalCaseResultDto> {
    let trace_id = req.trace_id.trim();
    if trace_id.is_empty() {
        return Err(BackendError::InvalidArgument(
            "trace_id must not be empty".to_owned(),
        ));
    }

    let redactor = state.secret_redactor();
    let record = export_trace_as_eval_case(state.db(), trace_id, &redactor, &[])?;
    let jsonl_line = export_eval_case_jsonl(&record, &redactor)?;

    let saved_path = if let Some(raw_path) = req
        .save_to_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let resolved = validate_export_target_path(raw_path)?;
        if let Some(parent) = resolved.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&resolved)?;
        writeln!(file, "{jsonl_line}")?;
        Some(resolved.display().to_string())
    } else {
        None
    };

    tracing::info!(
        trace_id,
        jsonl_bytes = jsonl_line.len(),
        saved = saved_path.is_some(),
        "exported redacted JSONL eval case"
    );

    Ok(ExportTraceEvalCaseResultDto {
        trace_id: trace_id.to_owned(),
        jsonl_line,
        saved_path,
    })
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_secs()).ok())
        .unwrap_or(0)
}

// ============================================================================
// Tauri v2 IPC Commands (zero-drift tauri-specta)
// ============================================================================

/// Lists persisted SQLite `V3` AI traces matching optional filters, ordered newest first.
///
/// # Errors
/// Returns an error string if querying SQLite fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn list_ai_traces(
    state: State<'_, AppState>,
    request: ListAiTracesRequest,
) -> std::result::Result<Vec<AiTraceSummaryDto>, String> {
    list_ai_traces_service(&state, &request).map_err(String::from)
}

/// Fetches a full AI trace waterfall (`trace` + chronologically ordered `spans` + `feedback`).
///
/// # Errors
/// Returns an error string if `trace_id` does not exist or querying fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn get_ai_trace_detail(
    state: State<'_, AppState>,
    trace_id: String,
) -> std::result::Result<AiTraceDetailDto, String> {
    get_ai_trace_detail_service(&state, &trace_id).map_err(String::from)
}

/// Submits user `👍/👎` triage feedback (`-1` or `1`, tags, and note) for a persisted AI trace.
///
/// # Errors
/// Returns an error string if arguments are invalid, `trace_id` is missing, or persistence fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn submit_trace_feedback(
    state: State<'_, AppState>,
    request: SubmitTraceFeedbackRequest,
) -> std::result::Result<AiTraceFeedbackDto, String> {
    submit_trace_feedback_service(&state, &request).map_err(String::from)
}

/// Exports a persisted AI trace + feedback + anonymized catalog snapshot as a redacted JSONL eval
/// case line (optionally saving to disk).
///
/// # Errors
/// Returns an error string if `trace_id` is missing, `save_to_path` is unsafe, or export fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn export_trace_eval_case(
    state: State<'_, AppState>,
    request: ExportTraceEvalCaseRequest,
) -> std::result::Result<ExportTraceEvalCaseResultDto, String> {
    export_trace_eval_case_service(&state, &request).map_err(String::from)
}
