//! Root Set IDE agent loop ([`SetIdeOrchestrator`]) and bounded parallel subagent fan-out
//! (`JoinSet` + `Semaphore(<=5)`, `15 s` timeout, `fast_model`).
//!
//! Coordinates SQLite `SetPlan` & `set_plan_messages` persistence (preserving Gemini
//! `thoughtSignature` via `provider_metadata_json`), SHA-256 `context_hash` snapshots,
//! Rig-native [`OpenDjTraceHook`] observability, `<50 ms` [`CancellationToken`] aborts, and
//! fault-tolerant parallel subagents for transition recipes, pivot rationales, and draft critics.

use std::fmt;
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use opendj_core::{AiSpanStatus, AiTraceSource, AiTraceStatus, energy_100_to_1_10};
use opendj_db::{AppendSetPlanMessageInput, LibraryDb, SetPlanMessageRecord, SetPlanMessageRole};
use opendj_planner::{
    CatalogTrack, PendingSetProposal, PivotProposals, PlannerCatalog, SemanticScorer, SetPlan,
    StyleProfile, TransitionArchetype, TransitionLintInput, TransitionLintReport, TransitionRecipe,
    apply_lint_repair, compile_transition_recipe, evaluate_dual_mode, lint_transition,
    resolve_style_profile,
};
use rig_agent::agent::MultiTurnStreamItem;
use rig_agent::run::response::PromptResponse;
use rig_core::message::{AssistantContent, AssistantMessage, Message, Origin, Text, UserContent};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tokio::sync::mpsc::UnboundedSender;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::backend::LlmBackend;
use crate::config::AiRuntimeConfig;
use crate::error::{AiError, Result};
use crate::secrets::{SecretRedactor, sha256_hex};
use crate::telemetry::{
    AgentStreamEvent, ClarifyingQuestionBatch, DbTraceSink, OpenDjTraceHook, TraceHookConfig,
    collect_thought_signatures, new_trace_id,
};
use crate::tools::{
    AuditionStageCallback, AuditionStagingIntent, SetIdeToolState, register_set_ide_tools,
};

/// System preamble instructing the root Set IDE Rig agent on tool usage, pin-guards, and Rung-0
/// clarifying questions.
pub const SET_IDE_SYSTEM_PREAMBLE: &str = "\
You are OpenDJ Set IDE, a precision DJ set-planning and transition engineering copilot. \
Always ground track selections in the user's real library via `search_library`, `solve_set_arc`, \
`find_bridge_tracks`, `inspect_transition_windows`, and `propose_next_tracks`. \
Never hallucinate track UUIDs or impossible BPM/key leaps. \
When the prompt leaves key parameters (set duration, style/vibe, or seed tracks) underspecified, \
call `ask_clarifying_questions` first. \
When calling `solve_set_arc`, always pass `vibe_tags` matching the requested musical room/genre \
(e.g., `[\"tech house\", \"minimal\", \"deep tech\"]` for underground Club Space sunrise rollers, \
or `[\"progressive house\", \"big room\", \"mainstage\", \"melodic house\"]` for festival anthems). \
After solving, critically inspect every slot's artist, title, and genre for cultural or vibe \
outliers (e.g., big-room EDM, trance, pop, or reggaeton leaking into an underground tech house \
terrace set) and swap out any jarring outliers using `search_library` + `apply_set_patch`. \
Always verify edits with `lint_set_plan` and apply changes via `apply_set_patch` respecting \
pinned slots (`pinned == true` slots are strictly immutable).";

/// Request payload for a single [`SetIdeOrchestrator::run_turn`] execution.
#[derive(Debug, Clone)]
pub struct SetIdeTurnRequest {
    /// Optional persisted `set_plans.id` to load active revision and message history from.
    pub plan_id: Option<String>,
    /// Turn identifier grouping user/tool/assistant messages in `set_plan_messages`.
    pub turn_id: String,
    /// User / DJ creative prompt for this turn.
    pub prompt: String,
    /// Product surface source recorded in `ai_traces.source` (defaults to [`AiTraceSource::SetIde`]).
    pub source: AiTraceSource,
    /// Optional style profile ID hint for `context_hash` computation.
    pub style_profile_id: Option<String>,
    /// Optional explicit initial [`SetPlan`] (used when no DB plan is bound or overriding draft).
    pub initial_plan: Option<SetPlan>,
    /// Optional per-turn override for maximum Rig tool-call iterations.
    pub max_turns: Option<usize>,
    /// Whether to drive Rig in streaming mode (default `true` so live deltas fire).
    pub stream: bool,
}

impl SetIdeTurnRequest {
    /// Creates a new Set IDE turn request for `prompt`.
    #[must_use]
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            plan_id: None,
            turn_id: Uuid::new_v4().to_string(),
            prompt: prompt.into(),
            source: AiTraceSource::SetIde,
            style_profile_id: None,
            initial_plan: None,
            max_turns: None,
            stream: true,
        }
    }

    /// Binds this turn to a persisted `set_plans.id`.
    #[must_use]
    pub fn with_plan_id(mut self, plan_id: impl Into<String>) -> Self {
        self.plan_id = Some(plan_id.into());
        self
    }

    /// Supplies an explicit in-memory initial [`SetPlan`].
    #[must_use]
    pub fn with_initial_plan(mut self, plan: SetPlan) -> Self {
        self.initial_plan = Some(plan);
        self
    }

    /// Overrides the trace source surface (`set_ide`, `voice`, `pivot`, `eval`).
    #[must_use]
    pub const fn with_source(mut self, source: AiTraceSource) -> Self {
        self.source = source;
        self
    }

    /// Overrides streaming vs unary mode.
    #[must_use]
    pub const fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }
}

/// Completed output returned by [`SetIdeOrchestrator::run_turn`].
#[derive(Debug, Clone)]
pub struct SetIdeTurnResult {
    /// Persisted `ai_traces.trace_id`.
    pub trace_id: String,
    /// Root `agent_turn` span ID (useful as `parent_span_id` for follow-on fan-out subagents).
    pub root_span_id: String,
    /// Turn identifier written to `set_plan_messages.turn_id`.
    pub turn_id: String,
    /// Terminal trace status.
    pub status: AiTraceStatus,
    /// Redacted final assistant response text.
    pub final_text: String,
    /// Resulting in-memory working [`SetPlan`], if any.
    pub working_plan: Option<SetPlan>,
    /// Reviewable net diff proposal emitted by `apply_set_patch` / `solve_set_arc`, if any.
    pub pending_proposal: Option<PendingSetProposal>,
    /// Structured Rung-0 clarifying interview cards emitted by `ask_clarifying_questions`, if any.
    pub clarifying_questions: Option<ClarifyingQuestionBatch>,
    /// Any audition blend intents staged during this turn.
    pub staged_auditions: Vec<AuditionStagingIntent>,
    /// Persisted provider metadata JSON (containing Gemini `thoughtSignature` if observed).
    pub provider_metadata_json: Option<String>,
    /// Total prompt/input tokens.
    pub input_tokens: u64,
    /// Total completion/output tokens.
    pub output_tokens: u64,
    /// Total cached prompt tokens.
    pub cached_tokens: u64,
    /// Wall-clock latency in milliseconds.
    pub latency_ms: u64,
}

/// Failure or timeout diagnostic for an individual bounded fan-out subagent worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentFailure {
    /// Logical subagent worker name (e.g., `"recipe:filter_eq_sculpt"`).
    pub subagent_name: String,
    /// Redacted failure or timeout reason.
    pub error: String,
    /// Whether the worker was aborted by timeout or cancellation.
    pub timed_out: bool,
}

/// Verified contrasting transition recipe returned by [`SetIdeOrchestrator::fanout_transition_recipes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedTransitionRecipe {
    /// Subagent worker label that proposed this recipe.
    pub subagent_name: String,
    /// Lint-verified (and deterministically auto-repaired if needed) [`TransitionRecipe`].
    pub recipe: TransitionRecipe,
    /// Post-verification deterministic [`TransitionLintReport`].
    pub lint_report: TransitionLintReport,
    /// Concise DJ rationale explaining the blend character.
    pub rationale: String,
    /// Whether deterministic lint auto-repair modified the subagent's initial suggestion.
    pub auto_repaired: bool,
}

/// Combined outcome of [`SetIdeOrchestrator::fanout_transition_recipes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FanoutRecipesResult {
    /// Deterministically verified, error-free contrasting recipes.
    pub recipes: Vec<VerifiedTransitionRecipe>,
    /// Count of subagent proposals discarded because unfixable blocking lint errors remained.
    pub discarded_unfixable: usize,
    /// Non-fatal worker failures/timeouts tolerated cleanly by the fan-out coordinator.
    pub failures: Vec<SubagentFailure>,
}

/// One-line DJ rationale produced for a Maintain / Vibe-Pivot candidate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PivotRationaleEntry {
    /// Pivot lane wire identifier (`maintain`, `pivot_soulful_deep`, etc.).
    pub lane: String,
    /// Candidate portable track UUID.
    pub track_uuid: opendj_core::TrackId,
    /// Crisp 1-line DJ rationale (generated by `fast_model` or deterministic tag fallback).
    pub rationale: String,
    /// Whether this rationale fell back to deterministic tags because a subagent failed.
    pub used_fallback: bool,
}

/// Structured critique produced by one independent draft critic subagent (`critic:pacing` or
/// `critic:cultural_coherence`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CriticFeedback {
    /// Critic subagent name (`"critic:pacing"` or `"critic:cultural_coherence"`).
    pub critic_name: String,
    /// Critic's `0..=100` qualitative score.
    pub score_0_100: u8,
    /// Concise overall verdict.
    pub summary: String,
    /// Actionable improvement suggestions referencing 0-based slot indices.
    pub suggestions: Vec<String>,
}

/// Combined output of [`SetIdeOrchestrator::fanout_draft_critics`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftCritiqueReport {
    /// Successful independent critic evaluations.
    pub critiques: Vec<CriticFeedback>,
    /// Non-fatal critic worker failures/timeouts tolerated cleanly.
    pub failures: Vec<SubagentFailure>,
}

/// Root Set IDE AI orchestrator coordinating Rig agent turns, SQLite persistence, Rig-native
/// [`OpenDjTraceHook`] observability, and bounded parallel subagent fan-out.
#[derive(Clone)]
pub struct SetIdeOrchestrator {
    config: AiRuntimeConfig,
    backend: Arc<dyn LlmBackend>,
    db: Arc<LibraryDb>,
    catalog: Arc<PlannerCatalog>,
    semantic_scorer: Arc<dyn SemanticScorer>,
    redactor: SecretRedactor,
    custom_profiles: Arc<Vec<StyleProfile>>,
    audition_callback: Option<Arc<dyn AuditionStageCallback>>,
}

impl fmt::Debug for SetIdeOrchestrator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SetIdeOrchestrator")
            .field("provider", &self.backend.provider())
            .field("primary_model", &self.config.primary_model)
            .field("fast_model", &self.config.fast_model)
            .field("catalog_tracks", &self.catalog.len())
            .finish_non_exhaustive()
    }
}

impl SetIdeOrchestrator {
    /// Creates a new [`SetIdeOrchestrator`].
    #[must_use]
    pub fn new(
        config: AiRuntimeConfig,
        backend: Arc<dyn LlmBackend>,
        db: Arc<LibraryDb>,
        catalog: Arc<PlannerCatalog>,
        semantic_scorer: Arc<dyn SemanticScorer>,
        redactor: SecretRedactor,
    ) -> Self {
        Self {
            config,
            backend,
            db,
            catalog,
            semantic_scorer,
            redactor,
            custom_profiles: Arc::new(Vec::new()),
            audition_callback: None,
        }
    }

    /// Registers custom [`StyleProfile`] definitions consulted alongside built-ins.
    #[must_use]
    pub fn with_custom_profiles(mut self, profiles: Vec<StyleProfile>) -> Self {
        self.custom_profiles = Arc::new(profiles);
        self
    }

    /// Attaches a host callback invoked when the agent calls `stage_audition_blend`.
    #[must_use]
    pub fn with_audition_callback(mut self, cb: Arc<dyn AuditionStageCallback>) -> Self {
        self.audition_callback = Some(cb);
        self
    }

    /// Returns the runtime configuration.
    #[must_use]
    pub const fn config(&self) -> &AiRuntimeConfig {
        &self.config
    }

    /// Returns a reference to the shared [`LibraryDb`].
    #[must_use]
    pub fn db(&self) -> &Arc<LibraryDb> {
        &self.db
    }

    /// Returns a reference to the active [`SecretRedactor`].
    #[must_use]
    pub const fn redactor(&self) -> &SecretRedactor {
        &self.redactor
    }

    /// Executes one conversational Set IDE agent turn end-to-end:
    /// 1. Loads active [`SetPlan`] and prior `set_plan_messages` (restoring Gemini
    ///    `thoughtSignature` native metadata).
    /// 2. Computes SHA-256 `context_hash` over active `StyleProfile` + catalog + plan snapshot.
    /// 3. Attaches [`OpenDjTraceHook`] backed by [`DbTraceSink`] + all 10 Rig tools.
    /// 4. Drives the Rig agent loop under cooperative `tokio::select!` cancellation (`<50 ms`
    ///    abort latency), guaranteeing `ai_traces` persistence on success, error, OR cancellation.
    /// 5. Persists user/tool/assistant messages (including `provider_metadata_json`) into SQLite.
    ///
    /// # Errors
    /// Returns [`AiError::Cancelled`] on cancellation, [`AiError::MissingApiKey`] /
    /// [`AiError::Provider`] on model failure, or [`AiError::Db`] on database errors.
    #[allow(clippy::too_many_lines)]
    pub async fn run_turn(
        &self,
        request: SetIdeTurnRequest,
        cancel: CancellationToken,
        event_tx: Option<UnboundedSender<AgentStreamEvent>>,
    ) -> Result<SetIdeTurnResult> {
        let turn_started = Instant::now();
        let trace_id = new_trace_id();
        let model = self.config.primary_model.clone();
        let provider = self.backend.provider();

        // 1. Load active SetPlan and prior chat history from SQLite when bound to a plan_id.
        let mut initial_plan = request.initial_plan.clone();
        let mut prior_messages: Vec<Message> = Vec::new();
        if let Some(ref plan_id) = request.plan_id {
            if initial_plan.is_none()
                && let Some(with_rev) = self.db.get_set_plan(plan_id)?
                && let Some(rev) = with_rev.active_revision
                && let Ok(parsed_plan) = SetPlan::from_json(&rev.plan_json)
            {
                initial_plan = Some(parsed_plan);
            }
            let persisted = self.db.list_set_plan_messages(plan_id)?;
            prior_messages = restore_rig_history(&persisted, provider.as_str(), &model);
        }

        // 2. Compute deterministic SHA-256 context_hash over style profile + catalog + active plan.
        let style_id = request
            .style_profile_id
            .as_deref()
            .or_else(|| initial_plan.as_ref().map(|p| p.style_profile_id.as_str()))
            .unwrap_or("house_marathon");
        let context_hash = compute_context_hash(
            style_id,
            &self.custom_profiles,
            &self.catalog,
            initial_plan.as_ref(),
        );

        // 3. Construct Rig-native OpenDjTraceHook backed by SQLite V3 DbTraceSink.
        let sink = Arc::new(DbTraceSink::new(self.db.clone()));
        let hook = OpenDjTraceHook::new(TraceHookConfig {
            trace_id: trace_id.clone(),
            parent_span_id: None,
            source: request.source,
            plan_id: request.plan_id.clone(),
            turn_id: Some(request.turn_id.clone()),
            provider,
            model: model.clone(),
            context_hash,
            redactor: self.redactor.clone(),
            event_tx: event_tx.clone(),
            sink,
        });
        hook.ensure_trace_started(&request.prompt);

        if let Some(ref tx) = event_tx {
            let _ = tx.send(AgentStreamEvent::TurnStarted {
                trace_id: trace_id.clone(),
                turn_id: request.turn_id.clone(),
                plan_id: request.plan_id.clone(),
                provider,
                model: model.clone(),
            });
        }

        // Fast-path immediate cancellation check before building the Rig agent.
        if cancel.is_cancelled() {
            let latency_ms = elapsed_ms(turn_started);
            hook.finalize_cancelled("cancelled before turn start");
            if let Some(ref tx) = event_tx {
                let _ = tx.send(AgentStreamEvent::TurnCancelled {
                    trace_id,
                    turn_id: request.turn_id,
                    latency_ms,
                });
            }
            return Err(AiError::Cancelled);
        }

        // 4. Register all 10 tools and build the real Rig agent with OpenDjTraceHook attached.
        let tool_state = SetIdeToolState::new(
            self.db.clone(),
            self.catalog.clone(),
            self.semantic_scorer.clone(),
            self.custom_profiles.clone(),
            initial_plan,
            self.audition_callback.clone(),
            Some(hook.clone()),
        );

        let builder = self.backend.build_agent_builder(&model, "root")?;
        let agent = register_set_ide_tools(builder, tool_state.clone())
            .preamble(SET_IDE_SYSTEM_PREAMBLE)
            .default_max_turns(request.max_turns.unwrap_or(self.config.max_agent_turns))
            .record_content_telemetry(self.config.record_content_telemetry)
            .add_hook(hook.clone())
            .build();

        let mut runner = agent
            .prompt(request.prompt.clone())
            .max_turns(request.max_turns.unwrap_or(self.config.max_agent_turns));
        if !prior_messages.is_empty() {
            runner = runner.history(prior_messages);
        }

        // 5. Drive Rig execution under biased tokio::select! for <50 ms cancellation latency.
        let drive_result: std::result::Result<PromptResponse, AiError> = if request.stream {
            let mut stream = runner.stream();
            let mut final_response: Option<PromptResponse> = None;
            loop {
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => {
                        drop(stream);
                        let latency_ms = elapsed_ms(turn_started);
                        hook.finalize_cancelled("cancelled by user");
                        if let Some(ref tx) = event_tx {
                            let _ = tx.send(AgentStreamEvent::TurnCancelled {
                                trace_id: trace_id.clone(),
                                turn_id: request.turn_id.clone(),
                                latency_ms,
                            });
                        }
                        return Err(AiError::Cancelled);
                    }
                    next_item = stream.next() => {
                        match next_item {
                            Some(Ok(MultiTurnStreamItem::FinalResponse(resp))) => {
                                final_response = Some(resp);
                            }
                            Some(Ok(_)) => {}
                            Some(Err(err)) => {
                                break Err(AiError::Provider(
                                    self.redactor.redact_str(&err.to_string()),
                                ));
                            }
                            None => {
                                break final_response.ok_or_else(|| {
                                    AiError::Provider(
                                        "agent stream terminated without a final response"
                                            .to_owned(),
                                    )
                                });
                            }
                        }
                    }
                }
            }
        } else {
            tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    let latency_ms = elapsed_ms(turn_started);
                    hook.finalize_cancelled("cancelled by user");
                    if let Some(ref tx) = event_tx {
                        let _ = tx.send(AgentStreamEvent::TurnCancelled {
                            trace_id: trace_id.clone(),
                            turn_id: request.turn_id.clone(),
                            latency_ms,
                        });
                    }
                    return Err(AiError::Cancelled);
                }
                res = runner.run() => {
                    res.map_err(|err| AiError::Provider(self.redactor.redact_str(&err.to_string())))
                }
            }
        };

        let response = match drive_result {
            Ok(resp) => resp,
            Err(err) => {
                let redacted_err = self.redactor.redact_str(&err.to_string());
                let latency_ms = elapsed_ms(turn_started);
                hook.finalize_error(&redacted_err);
                if let Some(ref tx) = event_tx {
                    let _ = tx.send(AgentStreamEvent::TurnFailed {
                        trace_id,
                        turn_id: request.turn_id,
                        error: redacted_err.clone(),
                        latency_ms,
                    });
                }
                return Err(AiError::Provider(redacted_err));
            }
        };

        hook.finalize_ok();
        let totals = hook.snapshot_totals();
        let final_text = self.redactor.redact_str(&response.output());
        let provider_metadata_json = extract_turn_provider_metadata_json(
            &response,
            totals.latest_provider_metadata.as_ref(),
            &self.redactor,
        );

        // 6. Persist committed turn messages into `set_plan_messages` when bound to a plan.
        if let Some(ref plan_id) = request.plan_id {
            self.persist_turn_messages(
                plan_id,
                &request.turn_id,
                &request.prompt,
                &response,
                provider_metadata_json.as_deref(),
            )?;
        }

        let latency_ms = elapsed_ms(turn_started);
        if let Some(ref tx) = event_tx {
            let _ = tx.send(AgentStreamEvent::TurnCompleted {
                trace_id: trace_id.clone(),
                turn_id: request.turn_id.clone(),
                final_text: final_text.clone(),
                input_tokens: totals.input_tokens,
                output_tokens: totals.output_tokens,
                cached_tokens: totals.cached_tokens,
                latency_ms,
            });
        }

        Ok(SetIdeTurnResult {
            trace_id,
            root_span_id: hook.root_span_id().to_owned(),
            turn_id: request.turn_id,
            status: AiTraceStatus::Ok,
            final_text,
            working_plan: tool_state.working_plan_snapshot(),
            pending_proposal: tool_state.pending_proposal_snapshot(),
            clarifying_questions: tool_state.clarifying_questions_snapshot(),
            staged_auditions: tool_state.staged_auditions_snapshot(),
            provider_metadata_json,
            input_tokens: totals.input_tokens,
            output_tokens: totals.output_tokens,
            cached_tokens: totals.cached_tokens,
            latency_ms,
        })
    }

    fn persist_turn_messages(
        &self,
        plan_id: &str,
        turn_id: &str,
        user_prompt: &str,
        response: &PromptResponse,
        fallback_provider_meta: Option<&str>,
    ) -> Result<()> {
        if response.messages().is_empty() {
            // Fallback when a synthetic response had no transcript slice.
            let _ = self.db.append_set_plan_message(AppendSetPlanMessageInput {
                plan_id: plan_id.to_owned(),
                turn_id: turn_id.to_owned(),
                role: SetPlanMessageRole::User,
                content_json: self
                    .redactor
                    .redact_json(&json!({ "role": "user", "content": [{ "type": "text", "text": user_prompt }] }))
                    .to_string(),
                provider_metadata_json: None,
            })?;
            let _ = self.db.append_set_plan_message(AppendSetPlanMessageInput {
                plan_id: plan_id.to_owned(),
                turn_id: turn_id.to_owned(),
                role: SetPlanMessageRole::Assistant,
                content_json: self
                    .redactor
                    .redact_json(&json!({ "role": "assistant", "content": [{ "type": "text", "text": response.output() }] }))
                    .to_string(),
                provider_metadata_json: fallback_provider_meta.map(str::to_owned),
            })?;
            return Ok(());
        }

        for msg in response.messages() {
            let (role, msg_meta) = match msg {
                Message::User { content } => {
                    let is_tool = content
                        .iter()
                        .all(|item| matches!(item, UserContent::ToolResult(_)))
                        && !content.is_empty();
                    (
                        if is_tool {
                            SetPlanMessageRole::Tool
                        } else {
                            SetPlanMessageRole::User
                        },
                        None,
                    )
                }
                Message::Assistant(asst) => {
                    let sigs = collect_thought_signatures(&asst.content, &Value::Null);
                    let native_parts: Vec<Value> = asst
                        .content
                        .iter()
                        .filter_map(|c| c.native_item().map(|v| self.redactor.redact_json(v)))
                        .collect();
                    let meta = if !sigs.is_empty() || !native_parts.is_empty() {
                        let redacted_sigs: Vec<String> =
                            sigs.iter().map(|s| self.redactor.redact_str(s)).collect();
                        Some(
                            json!({
                                "thought_signatures": redacted_sigs,
                                "native_parts": native_parts,
                                "origin": asst.origin,
                            })
                            .to_string(),
                        )
                    } else {
                        fallback_provider_meta.map(str::to_owned)
                    };
                    (SetPlanMessageRole::Assistant, meta)
                }
                Message::System { .. } => continue,
            };

            let raw_val = serde_json::to_value(msg)?;
            let redacted_json = self.redactor.redact_json(&raw_val).to_string();

            let _ = self.db.append_set_plan_message(AppendSetPlanMessageInput {
                plan_id: plan_id.to_owned(),
                turn_id: turn_id.to_owned(),
                role,
                content_json: redacted_json,
                provider_metadata_json: msg_meta,
            })?;
        }
        Ok(())
    }

    // =========================================================================
    // Bounded Parallel Subagent Fan-Out (`JoinSet` + `Semaphore(<=5)`, `15 s`)
    // =========================================================================

    /// Executes a batch of independent subagent prompts in parallel under a bounded
    /// `JoinSet` + `Semaphore(max_fanout_concurrency.min(5))` and per-worker timeout using
    /// `fast_model`, linking every subagent span to `parent_hook` via [`OpenDjTraceHook::child_hook`].
    #[allow(clippy::too_many_lines)]
    async fn run_bounded_subagents(
        &self,
        jobs: Vec<(String, String, String)>, // (subagent_name, preamble, prompt)
        parent_hook: &OpenDjTraceHook,
        cancel: &CancellationToken,
    ) -> Vec<(String, std::result::Result<String, SubagentFailure>)> {
        let concurrency = self.config.effective_fanout_concurrency();
        let timeout_dur = self.config.fanout_timeout();
        let fast_model = self.config.fast_model.clone();
        let semaphore = Arc::new(Semaphore::new(concurrency));
        let parent_span_id = parent_hook.root_span_id().to_owned();

        let mut join_set: JoinSet<(usize, String, std::result::Result<String, SubagentFailure>)> =
            JoinSet::new();

        for (order_idx, (subagent_name, preamble, prompt)) in jobs.into_iter().enumerate() {
            let sem = semaphore.clone();
            let backend = self.backend.clone();
            let redactor = self.redactor.clone();
            let child_hook = parent_hook.child_hook(
                parent_span_id.clone(),
                subagent_name.clone(),
                Some(fast_model.clone()),
            );
            let fast_model_clone = fast_model.clone();
            let cancel_clone = cancel.clone();
            let record_content = self.config.record_content_telemetry;

            join_set.spawn(async move {
                let permit = tokio::select! {
                    biased;
                    () = cancel_clone.cancelled() => {
                        child_hook.finalize_subagent_terminal(
                            AiSpanStatus::Cancelled,
                            None,
                            Some("subagent cancelled before acquiring permit"),
                        );
                        return (
                            order_idx,
                            subagent_name.clone(),
                            Err(SubagentFailure {
                                subagent_name,
                                error: "cancelled".to_owned(),
                                timed_out: true,
                            }),
                        );
                    }
                    acquired = sem.acquire_owned() => {
                        if let Ok(p) = acquired {
                            p
                        } else {
                            child_hook.finalize_subagent_terminal(
                                AiSpanStatus::Error,
                                None,
                                Some("subagent semaphore closed"),
                            );
                            return (
                                order_idx,
                                subagent_name.clone(),
                                Err(SubagentFailure {
                                    subagent_name,
                                    error: "semaphore closed".to_owned(),
                                    timed_out: false,
                                }),
                            );
                        }
                    }
                };
                let _permit = permit;

                let builder = match backend.build_agent_builder(&fast_model_clone, &subagent_name) {
                    Ok(b) => b,
                    Err(err) => {
                        let msg = redactor.redact_str(&err.to_string());
                        child_hook.finalize_subagent_terminal(
                            AiSpanStatus::Error,
                            None,
                            Some(&msg),
                        );
                        return (
                            order_idx,
                            subagent_name.clone(),
                            Err(SubagentFailure {
                                subagent_name,
                                error: msg,
                                timed_out: false,
                            }),
                        );
                    }
                };

                let agent = builder
                    .preamble(preamble)
                    .default_max_turns(2)
                    .record_content_telemetry(record_content)
                    .add_hook(child_hook.clone())
                    .build();

                let run_fut = agent.prompt(prompt).max_turns(2).run();

                let outcome = tokio::select! {
                    biased;
                    () = cancel_clone.cancelled() => {
                        child_hook.finalize_subagent_terminal(
                            AiSpanStatus::Cancelled,
                            None,
                            Some("cancelled"),
                        );
                        Err(SubagentFailure {
                            subagent_name: subagent_name.clone(),
                            error: "cancelled".to_owned(),
                            timed_out: true,
                        })
                    }
                    timed = tokio::time::timeout(timeout_dur, run_fut) => {
                        match timed {
                            Ok(Ok(resp)) => {
                                let text = redactor.redact_str(&resp.output());
                                child_hook.finalize_subagent_terminal(
                                    AiSpanStatus::Ok,
                                    Some(&text),
                                    None,
                                );
                                Ok(text)
                            }
                            Ok(Err(err)) => {
                                let msg = redactor.redact_str(&err.to_string());
                                child_hook.finalize_subagent_terminal(
                                    AiSpanStatus::Error,
                                    None,
                                    Some(&msg),
                                );
                                Err(SubagentFailure {
                                    subagent_name: subagent_name.clone(),
                                    error: msg,
                                    timed_out: false,
                                })
                            }
                            Err(_) => {
                                let msg = format!(
                                    "subagent '{subagent_name}' exceeded {}s timeout",
                                    timeout_dur.as_secs()
                                );
                                child_hook.finalize_subagent_terminal(
                                    AiSpanStatus::Error,
                                    None,
                                    Some(&msg),
                                );
                                Err(SubagentFailure {
                                    subagent_name: subagent_name.clone(),
                                    error: msg,
                                    timed_out: true,
                                })
                            }
                        }
                    }
                };

                (order_idx, subagent_name, outcome)
            });
        }

        let mut indexed_results = Vec::new();
        while let Some(joined) = join_set.join_next().await {
            match joined {
                Ok(entry) => indexed_results.push(entry),
                Err(join_err) => {
                    tracing::warn!(
                        error = %join_err,
                        "bounded fan-out subagent task panicked or aborted"
                    );
                }
            }
        }

        indexed_results.sort_by_key(|(idx, _, _)| *idx);
        indexed_results
            .into_iter()
            .map(|(_, name, res)| (name, res))
            .collect()
    }

    /// Fans out 3 contrasting transition recipe subagents (`recipe:smooth_blend`,
    /// `recipe:filter_eq_sculpt`, `recipe:loop_or_cut`) via bounded `JoinSet` + `Semaphore(<=5)`.
    ///
    /// Every subagent output is deterministically compiled (`compile_transition_recipe`) and
    /// lint-verified (`lint_transition`) in Rust — auto-repaired if fixable or discarded cleanly if
    /// blocking errors remain. Tolerates 1+ failing or timing-out workers without aborting siblings.
    ///
    /// # Errors
    /// Returns [`AiError::Planner`] if `style` fails validation.
    #[allow(clippy::too_many_lines)]
    pub async fn fanout_transition_recipes(
        &self,
        from: &CatalogTrack,
        to: &CatalogTrack,
        style: &StyleProfile,
        parent_hook: &OpenDjTraceHook,
        cancel: &CancellationToken,
    ) -> Result<FanoutRecipesResult> {
        style.validate()?;

        let active_bpm = from.bpm;
        let dual = evaluate_dual_mode(
            &from.as_compat_view(),
            active_bpm,
            from.key,
            &to.as_compat_view(),
            active_bpm,
            energy_100_to_1_10(to.energy_overall),
            &style.compatibility,
            &style.genre.allowed_modes,
        );

        let jobs = vec![
            (
                "recipe:smooth_blend".to_owned(),
                "Return strict JSON {\"archetype\":\"bass_swap\",\"overlap_bars\":16,\"rationale\":\"...\"} for a long musical blend.".to_owned(),
                format!(
                    "Design a smooth beatmatched blend from '{}' ({:.1} BPM, {}, outro bar {}, {} bars) to '{}' ({:.1} BPM, {}, intro bar {}, {} bars) under style '{}'.",
                    from.title,
                    from.bpm,
                    from.camelot().unwrap_or("?"),
                    from.outro_mix_start_bar(),
                    from.outro_mix_bars,
                    to.title,
                    to.bpm,
                    to.camelot().unwrap_or("?"),
                    to.intro_mix_start_bar(),
                    to.intro_mix_bars,
                    style.id,
                ),
            ),
            (
                "recipe:filter_eq_sculpt".to_owned(),
                "Return strict JSON {\"archetype\":\"hpf_washout\",\"overlap_bars\":16,\"rationale\":\"...\"} for an energetic filter/EQ transition.".to_owned(),
                format!(
                    "Design a sculpted filter/EQ swap from '{}' ({:.1} BPM) to '{}' ({:.1} BPM) under style '{}'.",
                    from.title, from.bpm, to.title, to.bpm, style.id,
                ),
            ),
            (
                "recipe:loop_or_cut".to_owned(),
                "Return strict JSON {\"archetype\":\"outro_active_loop\",\"overlap_bars\":16,\"rationale\":\"...\"} for a safe loop bridge or phrase cut.".to_owned(),
                format!(
                    "Design an active-loop bridge or phrase cut from '{}' (outro {} bars) to '{}' (intro {} bars) under style '{}'.",
                    from.title, from.outro_mix_bars, to.title, to.intro_mix_bars, style.id,
                ),
            ),
        ];

        let raw_results = self.run_bounded_subagents(jobs, parent_hook, cancel).await;

        let from_lint = from.as_lint_context();
        let to_lint = to.as_lint_context();

        let mut recipes = Vec::new();
        let mut discarded_unfixable = 0_usize;
        let mut failures = Vec::new();

        for (subagent_name, outcome) in raw_results {
            let text = match outcome {
                Ok(t) => t,
                Err(fail) => {
                    failures.push(fail);
                    continue;
                }
            };

            let default_arch = match subagent_name.as_str() {
                "recipe:filter_eq_sculpt" => TransitionArchetype::HpfWashout,
                "recipe:loop_or_cut" => TransitionArchetype::OutroActiveLoop,
                _ => TransitionArchetype::BassSwap,
            };

            let parsed = parse_subagent_recipe_hint(&text, default_arch, from, to);
            let mut recipe = parsed.0;
            let rationale = parsed.1;

            let Ok(compiled) = compile_transition_recipe(&recipe) else {
                discarded_unfixable += 1;
                continue;
            };

            let mut diags = lint_transition(
                &TransitionLintInput {
                    transition: &compiled,
                    from: &from_lint,
                    to: &to_lint,
                    from_eff_bpm: active_bpm,
                    from_eff_key: from.key,
                    to_target_bpm: dual.best.target_bpm,
                    to_pitch_mode: dual.best.pitch_mode,
                    to_eff_key: dual.best.effective_key,
                    is_act_boundary: false,
                },
                style,
            );
            let mut report = TransitionLintReport::from_diagnostics(diags);
            let mut auto_repaired = false;

            // Deterministically auto-repair fixable blocking errors (up to 3 passes).
            for _ in 0..3_usize {
                if report.error_count == 0 {
                    break;
                }
                let next_repair = report
                    .diagnostics
                    .iter()
                    .find(|d| d.severity == opendj_planner::LintSeverity::Error)
                    .and_then(|d| d.auto_repairs.first().cloned());
                let Some(repair) = next_repair else {
                    break;
                };
                let Some(repaired) = apply_lint_repair(&recipe, &repair) else {
                    break;
                };
                let Ok(recompiled) = compile_transition_recipe(&repaired) else {
                    break;
                };
                diags = lint_transition(
                    &TransitionLintInput {
                        transition: &recompiled,
                        from: &from_lint,
                        to: &to_lint,
                        from_eff_bpm: active_bpm,
                        from_eff_key: from.key,
                        to_target_bpm: dual.best.target_bpm,
                        to_pitch_mode: dual.best.pitch_mode,
                        to_eff_key: dual.best.effective_key,
                        is_act_boundary: false,
                    },
                    style,
                );
                let new_report = TransitionLintReport::from_diagnostics(diags);
                if new_report.error_count <= report.error_count {
                    recipe = repaired;
                    report = new_report;
                    auto_repaired = true;
                } else {
                    break;
                }
            }

            parent_hook.record_lint_span(
                &format!("{subagent_name}:verify"),
                Some(parent_hook.root_span_id()),
                &json!({ "archetype": recipe.archetype, "overlap_bars": recipe.overlap_bars }),
                &json!({
                    "errors": report.error_count,
                    "warnings": report.warning_count,
                    "auto_repaired": auto_repaired,
                }),
                report.error_count == 0,
                0,
            );

            if report.error_count == 0 {
                recipes.push(VerifiedTransitionRecipe {
                    subagent_name,
                    recipe,
                    lint_report: report,
                    rationale,
                    auto_repaired,
                });
            } else {
                discarded_unfixable += 1;
            }
        }

        Ok(FanoutRecipesResult {
            recipes,
            discarded_unfixable,
            failures,
        })
    }

    /// Fans out 1-line DJ rationales for the top Maintain / Vibe-Pivot candidates in parallel
    /// under the bounded `JoinSet` + `Semaphore(<=5)` budget, falling back gracefully to
    /// deterministic `reason_tags` if any worker fails or times out.
    ///
    /// # Errors
    /// Returns [`AiError::Cancelled`] only if `cancel` is already triggered before dispatch.
    pub async fn fanout_pivot_rationales(
        &self,
        current: &CatalogTrack,
        proposals: &PivotProposals,
        parent_hook: &OpenDjTraceHook,
        cancel: &CancellationToken,
    ) -> Result<Vec<PivotRationaleEntry>> {
        if cancel.is_cancelled() {
            return Err(AiError::Cancelled);
        }

        let mut jobs = Vec::new();
        let mut job_meta = Vec::new();

        for lane in &proposals.lanes {
            let Some(top) = lane.candidates.first() else {
                continue;
            };
            let cand_meta = self.catalog.get_by_uuid(top.track_uuid);
            let subagent_name = format!("pivot_rationale:{}", lane.lane.as_str());
            let prompt = format!(
                "Write one crisp DJ cue-sheet line (<=120 chars) explaining why '{}' by {} ({:.1} BPM, {}) fits the '{}' lane after '{}' ({:.1} BPM). Tags: {}.",
                cand_meta.map_or("track", |t| t.title.as_str()),
                cand_meta.map_or("artist", |t| t.artist.as_str()),
                cand_meta.map_or(proposals.active_bpm, |t| t.bpm),
                cand_meta.and_then(CatalogTrack::camelot).unwrap_or("?"),
                lane.label,
                current.title,
                proposals.active_bpm,
                top.reason_tags.join(", "),
            );
            jobs.push((
                subagent_name,
                "Return one concise DJ rationale line with zero markdown bullets.".to_owned(),
                prompt,
            ));
            job_meta.push((
                lane.lane.as_str().to_owned(),
                top.track_uuid,
                top.reason_tags.join(" · "),
            ));
        }

        let outcomes = self.run_bounded_subagents(jobs, parent_hook, cancel).await;
        let mut entries = Vec::with_capacity(job_meta.len());

        for ((lane, track_uuid, fallback), (_, outcome)) in job_meta.into_iter().zip(outcomes) {
            match outcome {
                Ok(text) if !text.trim().is_empty() => entries.push(PivotRationaleEntry {
                    lane,
                    track_uuid,
                    rationale: text.trim().lines().next().unwrap_or("").trim().to_owned(),
                    used_fallback: false,
                }),
                _ => entries.push(PivotRationaleEntry {
                    lane,
                    track_uuid,
                    rationale: fallback,
                    used_fallback: true,
                }),
            }
        }

        Ok(entries)
    }

    /// Fans out 2 independent draft critics (`critic:pacing` and `critic:cultural_coherence`) in
    /// parallel via `JoinSet` + `Semaphore(<=5)`, attaching `parent_hook.child_hook(...)` so both
    /// `AiSpanKind::Subagent` spans persist nested under the root trace's `parent_span_id`.
    ///
    /// # Errors
    /// Returns [`AiError::Planner`] if `style` fails validation.
    pub async fn fanout_draft_critics(
        &self,
        plan: &SetPlan,
        style: &StyleProfile,
        parent_hook: &OpenDjTraceHook,
        cancel: &CancellationToken,
    ) -> Result<DraftCritiqueReport> {
        style.validate()?;

        let slot_digest: Vec<String> = plan
            .slots
            .iter()
            .take(96)
            .map(|slot| {
                let meta = self.catalog.get_by_uuid(slot.track_uuid);
                let genre = meta
                    .and_then(|t| t.subgenre_primary.as_deref())
                    .unwrap_or("-");
                format!(
                    "#{} {} - {} [{}] ({:.1} BPM, {}, E{}, act {})",
                    slot.slot_index,
                    meta.map_or("?", |t| t.artist.as_str()),
                    meta.map_or("?", |t| t.title.as_str()),
                    genre,
                    slot.target_bpm,
                    slot.effective_camelot,
                    meta.map_or(50, |t| t.energy_overall),
                    slot.act_index,
                )
            })
            .collect();

        let digest_text = slot_digest.join("\n");
        let jobs = vec![
            (
                "critic:pacing".to_owned(),
                "You are an independent DJ pacing critic. Return JSON {\"score\":0-100,\"summary\":\"...\",\"suggestions\":[\"...\"]}.".to_owned(),
                format!(
                    "Evaluate the energy curve, BPM glide pacing, act transitions, and breather placement for '{}' (style '{}', {} slots, {} min):\n{}",
                    plan.title,
                    style.id,
                    plan.slots.len(),
                    plan.total_duration_sec / 60,
                    digest_text,
                ),
            ),
            (
                "critic:cultural_coherence".to_owned(),
                "You are an independent DJ musicality & cultural coherence critic. Return JSON {\"score\":0-100,\"summary\":\"...\",\"suggestions\":[\"...\"]}.".to_owned(),
                format!(
                    "Evaluate genre/vibe cohesion, vocal spacing, artist diversity, and thematic fidelity to prompt '{}' for '{}' ({} slots):\n{}",
                    plan.prompt,
                    plan.title,
                    plan.slots.len(),
                    digest_text,
                ),
            ),
        ];

        let raw_results = self.run_bounded_subagents(jobs, parent_hook, cancel).await;
        let mut critiques = Vec::new();
        let mut failures = Vec::new();

        for (critic_name, outcome) in raw_results {
            match outcome {
                Ok(text) => critiques.push(parse_critic_feedback(&critic_name, &text)),
                Err(fail) => failures.push(fail),
            }
        }

        Ok(DraftCritiqueReport {
            critiques,
            failures,
        })
    }
}

// =============================================================================
// Internal Helpers: History Restoration, Context Hashing, Subagent Parsing
// =============================================================================

/// Computes deterministic SHA-256 `context_hash` over active `StyleProfile`, catalog UUIDs, and
/// active [`SetPlan`] JSON.
#[must_use]
pub fn compute_context_hash(
    style_profile_id: &str,
    custom_profiles: &[StyleProfile],
    catalog: &PlannerCatalog,
    active_plan: Option<&SetPlan>,
) -> String {
    let style_json = resolve_style_profile(style_profile_id, custom_profiles)
        .ok()
        .and_then(|p| serde_json::to_string(&p).ok())
        .unwrap_or_else(|| style_profile_id.to_owned());

    let mut track_uuids: Vec<String> = catalog
        .tracks()
        .iter()
        .map(|t| t.track_uuid.to_string())
        .collect();
    track_uuids.sort();

    let plan_hash = active_plan
        .and_then(|p| serde_json::to_vec(p).ok())
        .map_or_else(String::new, |bytes| sha256_hex(&bytes));

    let fingerprint = format!(
        "style={}|tracks={}|uuids={}|plan={}",
        sha256_hex(style_json.as_bytes()),
        track_uuids.len(),
        sha256_hex(track_uuids.join(",").as_bytes()),
        plan_hash,
    );
    sha256_hex(fingerprint.as_bytes())
}

/// Reconstructs Rig [`Message`] chat history from persisted `set_plan_messages`, restoring
/// Gemini `thoughtSignature` native provider parts from `provider_metadata_json`.
#[must_use]
pub fn restore_rig_history(
    records: &[SetPlanMessageRecord],
    provider_name: &str,
    model_name: &str,
) -> Vec<Message> {
    let mut history = Vec::with_capacity(records.len());

    for record in records {
        let mut msg =
            if let Ok(parsed) = serde_json::from_str::<Message>(&record.content_json) {
                parsed
            } else {
                // Fallback for simple `{"text": "..."}` or raw string payloads.
                let text = serde_json::from_str::<Value>(&record.content_json)
                    .ok()
                    .and_then(|v| {
                        v.get("text")
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                            .or_else(|| v.as_str().map(str::to_owned))
                    })
                    .unwrap_or_else(|| record.content_json.clone());

                match record.role {
                    SetPlanMessageRole::User | SetPlanMessageRole::Tool => Message::user(text),
                    SetPlanMessageRole::Assistant => Message::Assistant(AssistantMessage::new(
                        vec![AssistantContent::Text(Text::new(text))],
                    )),
                }
            };

        // Re-attach Gemini `thoughtSignature` / native parts from `provider_metadata_json`.
        if let (Message::Assistant(asst), Some(meta_json)) =
            (&mut msg, record.provider_metadata_json.as_deref())
            && let Ok(meta_val) = serde_json::from_str::<Value>(meta_json)
        {
            if asst.origin.is_none() {
                if let Some(origin_val) = meta_val.get("origin")
                    && let Ok(origin) = serde_json::from_value::<Origin>(origin_val.clone())
                {
                    asst.origin = Some(origin);
                } else {
                    asst.origin = Some(Origin::new(
                        "gemini.generate_content",
                        provider_name,
                        model_name,
                    ));
                }
            }

            let has_native = asst.content.iter().any(|c| c.native_item().is_some());
            if !has_native {
                let native_parts = meta_val
                    .get("native_parts")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let sigs: Vec<String> = meta_val
                    .get("thought_signatures")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(str::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();

                for (idx, block) in asst.content.iter_mut().enumerate() {
                    if let Some(native_part) = native_parts.get(idx) {
                        *block = block.clone().with_native(native_part.clone());
                    } else if let Some(sig) = sigs.first() {
                        *block = block
                            .clone()
                            .with_native(json!({ "thoughtSignature": sig }));
                    }
                }
            }
        }

        history.push(msg);
    }

    history
}

fn extract_turn_provider_metadata_json(
    response: &PromptResponse,
    hook_meta: Option<&Value>,
    redactor: &SecretRedactor,
) -> Option<String> {
    let mut sigs = Vec::new();
    let mut native_parts = Vec::new();

    for call in response.completion_calls() {
        for sig in collect_thought_signatures(&[], &call.raw) {
            if !sigs.contains(&sig) {
                sigs.push(sig);
            }
        }
    }
    for msg in response.messages() {
        if let Message::Assistant(asst) = msg {
            for sig in collect_thought_signatures(&asst.content, &Value::Null) {
                if !sigs.contains(&sig) {
                    sigs.push(sig);
                }
            }
            for block in &asst.content {
                if let Some(native) = block.native_item() {
                    native_parts.push(redactor.redact_json(native));
                }
            }
        }
    }

    if !sigs.is_empty() || !native_parts.is_empty() {
        let redacted_sigs: Vec<String> = sigs.iter().map(|s| redactor.redact_str(s)).collect();
        return Some(
            json!({
                "thought_signatures": redacted_sigs,
                "native_parts": native_parts,
            })
            .to_string(),
        );
    }

    hook_meta.map(|val| redactor.redact_json(val).to_string())
}

fn parse_subagent_recipe_hint(
    text: &str,
    default_arch: TransitionArchetype,
    from: &CatalogTrack,
    to: &CatalogTrack,
) -> (TransitionRecipe, String) {
    let parsed_json = extract_json_object(text);
    let archetype = parsed_json
        .as_ref()
        .and_then(|v| v.get("archetype"))
        .and_then(Value::as_str)
        .and_then(|s| TransitionArchetype::from_str(s).ok())
        .unwrap_or(default_arch);

    let overlap_bars = parsed_json
        .as_ref()
        .and_then(|v| v.get("overlap_bars"))
        .and_then(Value::as_u64)
        .and_then(|n| u16::try_from(n).ok())
        .map_or(16, |b| b.clamp(4, 32));

    let outgoing_start_bar = parsed_json
        .as_ref()
        .and_then(|v| v.get("outgoing_start_bar"))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or_else(|| from.outro_mix_start_bar());

    let incoming_start_bar = parsed_json
        .as_ref()
        .and_then(|v| v.get("incoming_start_bar"))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or_else(|| to.intro_mix_start_bar());

    let swap_at_bar = parsed_json
        .as_ref()
        .and_then(|v| v.get("swap_at_bar"))
        .and_then(Value::as_u64)
        .and_then(|n| u16::try_from(n).ok())
        .map(|b| b.min(overlap_bars))
        .or_else(|| Some((overlap_bars / 2).max(1)));

    let mode = archetype.default_mode();

    let rationale = parsed_json
        .as_ref()
        .and_then(|v| v.get("rationale"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(
            || format!("{archetype} over {overlap_bars} bars"),
            str::to_owned,
        );

    (
        TransitionRecipe {
            archetype,
            mode,
            overlap_bars,
            outgoing_start_bar,
            incoming_start_bar,
            swap_at_bar,
            outro_loop: None,
            bpm_glide: None,
            bar_overrides: Vec::new(),
        },
        rationale,
    )
}

fn parse_critic_feedback(critic_name: &str, text: &str) -> CriticFeedback {
    if let Some(obj) = extract_json_object(text) {
        let score = obj
            .get("score")
            .or_else(|| obj.get("score_0_100"))
            .and_then(Value::as_u64)
            .and_then(|n| u8::try_from(n.min(100)).ok())
            .unwrap_or(75);
        let summary = obj
            .get("summary")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(text.trim())
            .to_owned();
        let suggestions = obj
            .get("suggestions")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        return CriticFeedback {
            critic_name: critic_name.to_owned(),
            score_0_100: score,
            summary,
            suggestions,
        };
    }

    CriticFeedback {
        critic_name: critic_name.to_owned(),
        score_0_100: 75,
        summary: text.trim().to_owned(),
        suggestions: Vec::new(),
    }
}

pub(crate) fn extract_json_object(text: &str) -> Option<Value> {
    if let Ok(val) = serde_json::from_str::<Value>(text.trim())
        && val.is_object()
    {
        return Some(val);
    }
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    if end <= start {
        return None;
    }
    serde_json::from_str::<Value>(&text[start..=end])
        .ok()
        .filter(Value::is_object)
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Creates a bounded subagent concurrency limiter sized to [`crate::config::MAX_SUBAGENT_CONCURRENCY`].
#[must_use]
pub fn new_subagent_semaphore() -> Arc<Semaphore> {
    Arc::new(Semaphore::new(crate::config::MAX_SUBAGENT_CONCURRENCY))
}

/// Resolves immediately unless `cancel` has already been triggered.
///
/// # Errors
/// Returns [`AiError::Cancelled`] when `cancel.is_cancelled()` is `true`.
pub async fn check_not_cancelled(cancel: &CancellationToken) -> Result<()> {
    if cancel.is_cancelled() {
        return Err(AiError::Cancelled);
    }
    futures::future::ready(Ok(())).await
}

/// Helper for tests or callers needing a deterministic subagent timeout duration override.
#[must_use]
pub const fn subagent_timeout_from_secs(secs: u64) -> Duration {
    Duration::from_secs(secs)
}
