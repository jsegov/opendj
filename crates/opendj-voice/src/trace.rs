//! Unified AI trace parity (`gen_ai.*` OpenTelemetry-compatible `tracing` spans + SQLite `V3`
//! `ai_traces` / `ai_trace_spans` with `source = 'voice'`).
//!
//! Privacy & Secret Hygiene Invariants:
//! - Every persisted field, transcript, tool argument/result, and error message passes through
//!   [`opendj_ai::SecretRedactor`].
//! - Raw microphone PCM bytes and base64 audio blobs are NEVER persisted into SQLite, logs, or
//!   JSONL eval exports when `allow_debug_pcm_trace == false` (the strict default).

use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use opendj_ai::{SecretRedactor, TraceSink, new_span_id, new_trace_id, now_unix_ms, sha256_hex};
use opendj_core::{AiProviderKind, AiSpanKind, AiSpanStatus, AiTraceSource, AiTraceStatus};
use opendj_db::{NewAiTrace, NewAiTraceSpan};
use serde_json::{Map, Value, json};

use crate::config::VoiceReplyMode;

/// Placeholder replacing any accidental binary/base64 audio blob keys when debug PCM tracing is off.
const AUDIO_REDACTED_PLACEHOLDER: &str = "[AUDIO_PCM_OMITTED]";

/// Recorder persisting Gemini Live voice turns into SQLite `V3` (`ai_traces` + `ai_trace_spans`)
/// and emitting matching `gen_ai.*` `tracing::info!` records compatible with `--features otel`.
#[derive(Clone)]
pub struct VoiceTraceRecorder {
    sink: Arc<dyn TraceSink>,
    redactor: SecretRedactor,
    model: String,
    plan_id: Option<String>,
    allow_debug_pcm_trace: bool,
}

impl fmt::Debug for VoiceTraceRecorder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoiceTraceRecorder")
            .field("model", &self.model)
            .field("plan_id", &self.plan_id)
            .field("allow_debug_pcm_trace", &self.allow_debug_pcm_trace)
            .finish_non_exhaustive()
    }
}

impl VoiceTraceRecorder {
    /// Creates a new [`VoiceTraceRecorder`] backed by `sink` (e.g., `DbTraceSink` or
    /// `InMemoryTraceSink`) and `redactor`.
    #[must_use]
    pub fn new(
        sink: Arc<dyn TraceSink>,
        redactor: SecretRedactor,
        model: impl Into<String>,
        plan_id: Option<String>,
        allow_debug_pcm_trace: bool,
    ) -> Self {
        Self {
            sink,
            redactor,
            model: model.into(),
            plan_id,
            allow_debug_pcm_trace,
        }
    }

    /// Returns a clone of the configured [`SecretRedactor`].
    #[must_use]
    pub fn redactor(&self) -> SecretRedactor {
        self.redactor.clone()
    }

    /// Begins recording a new PTT / Hands-Free / text voice turn trace.
    #[must_use]
    pub fn begin_turn(
        &self,
        trigger: &str,
        telemetry_snapshot: &Value,
        reply_mode: VoiceReplyMode,
        resumed_from_idle: bool,
        resumed_from_go_away: bool,
    ) -> ActiveVoiceTurnTrace {
        let trace_id = new_trace_id();
        let root_span_id = new_span_id();
        let llm_span_id = new_span_id();
        let started_at = now_unix_ms();

        let sanitized_snapshot = self.sanitize_json(telemetry_snapshot);
        let snapshot_bytes = serde_json::to_vec(&sanitized_snapshot).unwrap_or_default();
        let context_hash = sha256_hex(&snapshot_bytes);

        ActiveVoiceTurnTrace {
            recorder: self.clone(),
            trace_id,
            turn_id: new_span_id(),
            root_span_id,
            llm_span_id,
            trigger: trigger.to_owned(),
            reply_mode,
            context_hash,
            telemetry_snapshot: sanitized_snapshot,
            input_transcript: String::new(),
            output_transcript: String::new(),
            tool_spans: Vec::new(),
            input_tokens: 0,
            output_tokens: 0,
            cached_tokens: 0,
            barge_in: false,
            resumed_from_idle,
            resumed_from_go_away,
            started_at,
            started_instant: Instant::now(),
        }
    }

    fn sanitize_str(&self, raw: &str) -> String {
        self.redactor.redact_str(raw)
    }

    fn sanitize_json(&self, value: &Value) -> Value {
        let stripped = if self.allow_debug_pcm_trace {
            value.clone()
        } else {
            strip_audio_blobs_from_json(value)
        };
        self.redactor.redact_json(&stripped)
    }
}

/// Active in-progress voice turn trace accumulating transcripts, tool spans, usage, and session
/// lifecycle flags before committing atomically to SQLite `V3`.
#[derive(Debug)]
pub struct ActiveVoiceTurnTrace {
    recorder: VoiceTraceRecorder,
    trace_id: String,
    turn_id: String,
    root_span_id: String,
    llm_span_id: String,
    trigger: String,
    reply_mode: VoiceReplyMode,
    context_hash: String,
    telemetry_snapshot: Value,
    input_transcript: String,
    output_transcript: String,
    tool_spans: Vec<NewAiTraceSpan>,
    input_tokens: u64,
    output_tokens: u64,
    cached_tokens: u64,
    barge_in: bool,
    resumed_from_idle: bool,
    resumed_from_go_away: bool,
    started_at: i64,
    started_instant: Instant,
}

impl ActiveVoiceTurnTrace {
    /// Returns the `ai_traces.trace_id` for this voice turn.
    #[must_use]
    pub fn trace_id(&self) -> &str {
        &self.trace_id
    }

    /// Updates the reply mode recorded on this turn (e.g. after a live toggle).
    pub fn set_reply_mode(&mut self, reply_mode: VoiceReplyMode) {
        self.reply_mode = reply_mode;
    }

    /// Appends an input speech transcript fragment (or explicit text prompt).
    pub fn append_input_transcript(&mut self, fragment: &str) {
        let trimmed = fragment.trim();
        if trimmed.is_empty() {
            return;
        }
        if !self.input_transcript.is_empty() {
            self.input_transcript.push(' ');
        }
        self.input_transcript
            .push_str(&self.recorder.sanitize_str(trimmed));
    }

    /// Appends an output speech transcript fragment emitted by Gemini Live.
    pub fn append_output_transcript(&mut self, fragment: &str) {
        let trimmed = fragment.trim();
        if trimmed.is_empty() {
            return;
        }
        if !self.output_transcript.is_empty() {
            self.output_transcript.push(' ');
        }
        self.output_transcript
            .push_str(&self.recorder.sanitize_str(trimmed));
    }

    /// Marks that this turn was interrupted by a user barge-in.
    pub fn mark_barge_in(&mut self) {
        self.barge_in = true;
    }

    /// Marks that this turn resumed seamlessly after a `GoAway` reconnect.
    pub fn mark_go_away_resumed(&mut self) {
        self.resumed_from_go_away = true;
    }

    /// Marks that this turn resumed transparently after a 45 s proactive idle close.
    pub fn mark_idle_resumed(&mut self) {
        self.resumed_from_idle = true;
    }

    /// Records token usage reported by Gemini Live for this turn.
    pub fn record_usage(&mut self, input_tokens: u64, output_tokens: u64, cached_tokens: u64) {
        self.input_tokens = self.input_tokens.max(input_tokens);
        self.output_tokens = self.output_tokens.max(output_tokens);
        self.cached_tokens = self.cached_tokens.max(cached_tokens);
    }

    /// Records a child `AiSpanKind::ToolCall` span executed during this voice turn.
    pub fn record_tool_call(
        &mut self,
        tool_name: &str,
        args: &Value,
        output: &Value,
        ok: bool,
        latency_ms: u64,
    ) {
        let ended_at = now_unix_ms();
        let started_at = ended_at.saturating_sub(i64::try_from(latency_ms).unwrap_or(0));
        let span_id = new_span_id();
        let redacted_args = self.recorder.sanitize_json(args);
        let redacted_output = self.recorder.sanitize_json(output);

        tracing::info!(
            "gen_ai.provider.name" = "gemini",
            "gen_ai.request.model" = %self.recorder.model,
            "gen_ai.operation.name" = "execute_tool",
            "gen_ai.tool.name" = %tool_name,
            trace_id = %self.trace_id,
            span_id = %span_id,
            ok,
            latency_ms,
            "voice copilot tool call completed"
        );

        self.tool_spans.push(NewAiTraceSpan {
            span_id,
            trace_id: self.trace_id.clone(),
            parent_span_id: Some(self.root_span_id.clone()),
            span_kind: AiSpanKind::ToolCall,
            name: tool_name.to_owned(),
            status: if ok {
                AiSpanStatus::Ok
            } else {
                AiSpanStatus::Error
            },
            attributes_json: json!({
                "gen_ai.provider.name": "gemini",
                "gen_ai.request.model": self.recorder.model,
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": tool_name,
                "opendj.voice.reply_mode": self.reply_mode.as_str(),
            })
            .to_string(),
            input_json: Some(redacted_args.to_string()),
            output_json: Some(redacted_output.to_string()),
            input_tokens: 0,
            output_tokens: 0,
            latency_ms,
            started_at,
            ended_at,
        });
    }

    /// Finalizes and atomically persists the `ai_traces` row (`source = 'voice'`) and all
    /// `ai_trace_spans` (`VoiceTurn` root + `LlmCall` + child `ToolCall`s), returning
    /// `(trace_id, latency_ms)`.
    #[allow(clippy::too_many_lines)]
    pub fn finish(self, status: AiTraceStatus, error_message: Option<&str>) -> (String, u64) {
        let ended_at = now_unix_ms().max(self.started_at);
        let latency_ms = u64::try_from(self.started_instant.elapsed().as_millis()).unwrap_or(0);
        let redacted_error = error_message.map(|e| self.recorder.sanitize_str(e));
        let prompt_summary = if self.input_transcript.is_empty() {
            format!("[voice:{}]", self.trigger)
        } else {
            truncate_chars(&self.input_transcript, 240)
        };

        let span_status = match status {
            AiTraceStatus::Ok => AiSpanStatus::Ok,
            AiTraceStatus::Error => AiSpanStatus::Error,
            AiTraceStatus::Cancelled => AiSpanStatus::Cancelled,
        };

        let root_input = json!({
            "trigger": self.trigger,
            "input_transcript": self.input_transcript,
            "telemetry_snapshot": self.telemetry_snapshot,
        });
        let root_output = json!({
            "output_transcript": self.output_transcript,
            "tool_count": self.tool_spans.len(),
            "barge_in": self.barge_in,
            "reply_mode": self.reply_mode.as_str(),
            "resumed_from_idle": self.resumed_from_idle,
            "resumed_from_go_away": self.resumed_from_go_away,
            "error": redacted_error,
        });

        let attrs_common = json!({
            "gen_ai.provider.name": "gemini",
            "gen_ai.request.model": self.recorder.model,
            "gen_ai.operation.name": "bidi_generate_content",
            "opendj.voice.trigger": self.trigger,
            "opendj.voice.reply_mode": self.reply_mode.as_str(),
            "opendj.voice.barge_in": self.barge_in,
            "opendj.voice.idle_resumed": self.resumed_from_idle,
            "opendj.voice.go_away_resumed": self.resumed_from_go_away,
            "opendj.voice.pcm_persisted": false,
        });

        let root_span = NewAiTraceSpan {
            span_id: self.root_span_id.clone(),
            trace_id: self.trace_id.clone(),
            parent_span_id: None,
            span_kind: AiSpanKind::VoiceTurn,
            name: format!("voice_turn:{}", self.trigger),
            status: span_status,
            attributes_json: attrs_common.to_string(),
            input_json: Some(self.recorder.sanitize_json(&root_input).to_string()),
            output_json: Some(self.recorder.sanitize_json(&root_output).to_string()),
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            latency_ms,
            started_at: self.started_at,
            ended_at,
        };

        let llm_span = NewAiTraceSpan {
            span_id: self.llm_span_id,
            trace_id: self.trace_id.clone(),
            parent_span_id: Some(self.root_span_id),
            span_kind: AiSpanKind::LlmCall,
            name: self.recorder.model.clone(),
            status: span_status,
            attributes_json: attrs_common.to_string(),
            input_json: Some(
                self.recorder
                    .sanitize_json(&json!({
                        "input_transcript": self.input_transcript,
                        "telemetry_snapshot": self.telemetry_snapshot,
                    }))
                    .to_string(),
            ),
            output_json: Some(
                self.recorder
                    .sanitize_json(&json!({
                        "output_transcript": self.output_transcript,
                        "barge_in": self.barge_in,
                    }))
                    .to_string(),
            ),
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            latency_ms,
            started_at: self.started_at,
            ended_at,
        };

        let mut spans = Vec::with_capacity(2 + self.tool_spans.len());
        spans.push(root_span);
        spans.push(llm_span);
        spans.extend(self.tool_spans);

        let trace = NewAiTrace {
            trace_id: self.trace_id.clone(),
            source: AiTraceSource::Voice,
            plan_id: self.recorder.plan_id.clone(),
            turn_id: Some(self.turn_id),
            provider: AiProviderKind::Gemini,
            model: self.recorder.model.clone(),
            status,
            prompt_summary,
            context_hash: self.context_hash,
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            cached_tokens: self.cached_tokens,
            latency_ms,
            lint_errors_before: 0,
            lint_errors_after: 0,
            error_message: redacted_error,
            started_at: self.started_at,
            ended_at,
        };

        tracing::info!(
            "gen_ai.provider.name" = "gemini",
            "gen_ai.request.model" = %self.recorder.model,
            "gen_ai.operation.name" = "bidi_generate_content",
            trace_id = %self.trace_id,
            status = status.as_str(),
            reply_mode = self.reply_mode.as_str(),
            barge_in = self.barge_in,
            idle_resumed = self.resumed_from_idle,
            go_away_resumed = self.resumed_from_go_away,
            input_tokens = self.input_tokens,
            output_tokens = self.output_tokens,
            latency_ms,
            "voice copilot turn trace recorded"
        );

        if let Err(err) = self.recorder.sink.record_trace(trace, spans) {
            tracing::warn!(
                trace_id = %self.trace_id,
                error = %self.recorder.sanitize_str(&err.to_string()),
                "failed to persist voice turn trace"
            );
        }

        (self.trace_id, latency_ms)
    }
}

/// Recursively strips binary/base64 PCM audio payloads from JSON values so raw mic audio never
/// enters SQLite `V3` traces, logs, or JSONL eval exports when `allow_debug_pcm_trace == false`.
#[must_use]
pub fn strip_audio_blobs_from_json(value: &Value) -> Value {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => value.clone(),
        Value::Array(items) => {
            Value::Array(items.iter().map(strip_audio_blobs_from_json).collect())
        }
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                if is_raw_audio_json_key(k) {
                    out.insert(
                        k.clone(),
                        Value::String(AUDIO_REDACTED_PLACEHOLDER.to_owned()),
                    );
                } else {
                    out.insert(k.clone(), strip_audio_blobs_from_json(v));
                }
            }
            Value::Object(out)
        }
    }
}

fn is_raw_audio_json_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "inlinedata"
            | "inline_data"
            | "raw_pcm"
            | "pcm"
            | "pcm16"
            | "pcm_bytes"
            | "audio_bytes"
            | "audio_base64"
            | "mic_pcm"
    )
}

fn truncate_chars(input: &str, max_chars: usize) -> String {
    let mut iter = input.chars();
    let prefix: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

#[cfg(test)]
mod tests {
    use opendj_ai::InMemoryTraceSink;
    use secrecy::SecretString;

    use super::*;

    #[test]
    fn voice_trace_recorder_redacts_secrets_and_strips_raw_pcm() {
        let sink = Arc::new(InMemoryTraceSink::new());
        let secret = SecretString::from("AIzaSySuperSecretVoiceTestKey999999".to_owned());
        let redactor = SecretRedactor::new().with_secret(&secret);
        let recorder = VoiceTraceRecorder::new(
            Arc::clone(&sink) as Arc<dyn TraceSink>,
            redactor,
            "gemini-live-1",
            None,
            false,
        );

        let mut turn = recorder.begin_turn(
            "ptt",
            &json!({
                "a": { "bpm": 124.0 },
                "raw_pcm": "AAAA////BBBBCCCC",
                "x-goog-api-key": "AIzaSySuperSecretVoiceTestKey999999"
            }),
            VoiceReplyMode::Spoken,
            false,
            false,
        );
        turn.append_input_transcript("Replay 8 bars using AIzaSySuperSecretVoiceTestKey999999");
        turn.record_tool_call(
            "replay_audition_blend",
            &json!({ "rewind_bars": 8, "inlineData": { "data": "RAWPCMBASE64" } }),
            &json!({ "ok": true }),
            true,
            12,
        );
        let (trace_id, _) = turn.finish(AiTraceStatus::Ok, None);

        let traces = sink.traces();
        assert_eq!(traces.len(), 1);
        assert_eq!(traces[0].trace_id, trace_id);
        assert_eq!(traces[0].source, AiTraceSource::Voice);
        assert!(!traces[0].prompt_summary.contains("AIzaSySuperSecret"));

        let spans = sink.spans();
        assert_eq!(spans.len(), 3); // VoiceTurn + LlmCall + ToolCall
        for span in &spans {
            let blob = format!(
                "{} {:?} {:?}",
                span.attributes_json, span.input_json, span.output_json
            );
            assert!(!blob.contains("AIzaSySuperSecret"));
            assert!(!blob.contains("AAAA////BBBBCCCC"));
            assert!(!blob.contains("RAWPCMBASE64"));
        }
    }
}
