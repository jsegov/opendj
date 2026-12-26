//! Phase-2 Set IDE planning, deterministic dynamic-duration set-arc solver, `rig-core` agent
//! turns with `<50 ms` cancellation and streaming events, pin-guarded RFC 6902 proposal apply /
//! cherry-pick / revision rollback, `<20 ms` 5-lane Vibe-Pivot explorer, 1..=3 hop A* + Yen
//! bridge pathfinder, set-transition Audition Blend staging, write-only Keychain AI settings, and
//! Stage-2 `LAION-CLAP` embedding backfill commands.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;
use std::thread;

use opendj_ai::{
    AgentStreamEvent, AiError, AuditionStageCallback, AuditionStagingIntent, LlmBackend,
    RigLlmBackend, SetIdeOrchestrator, SetIdeTurnRequest, load_catalog_from_db,
};
use opendj_analyzer::{
    CLAP_EMBEDDING_DIMS, CLAP_MODEL_ID, CLAP_SAMPLE_RATE_HZ, OnnxClapBackend, OnnxClapConfig,
    RobertaBpeTokenizer, Stage2Embedder,
};
use opendj_core::{
    AiProviderKind, EmbeddingQuant, EmbeddingScope, KeyNotation, TrackId, VocalClass,
};
use opendj_db::{
    CommitSetRevisionInput, CreateSetPlanInput, EmbeddingIndex, LibraryDb, SetPlanAuthor,
    SetPlanMessageRecord, SetPlanRecord, SetPlanRevisionRecord, SetPlanTrackRefInput,
    TrackEmbeddingInput, TrackRecord,
};
use opendj_decode::{DecodeOptions, FfmpegDecoder};
use opendj_planner::{
    ArcSpec, BridgeRequest, CatalogTrack, DEFAULT_BRIDGE_K, DEFAULT_PIVOT_TOP_N, MAX_BRIDGE_HOPS,
    MIN_BRIDGE_HOPS, PendingSetProposal, PinnedSlotSpec, PivotRequest, PlannerCatalog,
    PlannerError, SetLengthTarget, SetPlan, SolverConfig, StyleProfile, apply_cherry_picked_ops,
    apply_pin_guarded_patch, build_plan_patch, compile_transition_recipe, find_bridge_tracks,
    propose_next_tracks, solve_set_arc,
};
use secrecy::SecretString;
use serde_json::Value;
use tauri::{AppHandle, State};
use tauri_specta::Event;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::commands::audition::{
    lint_diag_to_dto, mode_eval_to_dto, planner_recipe_to_dto, resolve_style_profile,
    stage_audition_blend_service,
};
use crate::dto::{
    AiProviderKindDto, AiSettingsStatusDto, ApplySetProposalRequest, ArcActSpecDto,
    AuditionSessionDto, BridgeHopDto, BridgePathDto, BridgePathsDto, CancelSetIdeTurnRequest,
    ClarifyingQuestionBatchDto, CreateSetPlanRequest, EmbeddingProgressEventDto,
    EmbeddingRunStatusDto, EmbeddingStatusDto, FindBridgeRequest, PendingSetProposalDto,
    PivotCandidateDto, PivotExploreRequest, PivotLaneDto, PivotLaneResultDto, PivotProposalsDto,
    PlannedTransitionDto, RevertSetRevisionRequest, RunSetIdeTurnRequest, RunSetIdeTurnResultDto,
    SetIdeAgentEventDto, SetLengthTargetDto, SetPlanDetailDto, SetPlanMessageDto,
    SetPlanRevisionSummaryDto, SetPlanSummaryDto, SetSlotDto, SolveSetArcRequest,
    StageAuditionRequestDto, StageSetTransitionAuditionRequest, StyleProfileSummaryDto,
    ToggleSetSlotPinRequest, UpdateAiSettingsRequest, VocalClassDto, usize_to_u32,
};
use crate::error::{BackendError, Result};
use crate::state::{AppState, StoredPendingProposal};

/// Default pre-roll bars when staging a Set IDE transition onto Decks A/B.
const DEFAULT_SET_TRANSITION_PRE_ROLL_BARS: u16 = 4;

/// Batch size per query in the background Stage-2 CLAP embedding backfill worker.
const CLAP_BACKFILL_BATCH_LIMIT: usize = 256;

// ============================================================================
// Pure-Rust Service Methods (directly testable without a Tauri WebView)
// ============================================================================

/// Returns all 6 built-in `opendj-planner` [`StyleProfile`] summaries (`house_marathon`,
/// `tech_house_club`, `progressive_festival`, `open_format`, `hiphop_quickmix`, `dnb_roller`).
#[must_use]
pub fn list_style_profiles_service() -> Vec<StyleProfileSummaryDto> {
    let profiles: Vec<StyleProfileSummaryDto> = StyleProfile::all_builtins()
        .into_iter()
        .map(StyleProfileSummaryDto::from)
        .collect();
    tracing::debug!(count = profiles.len(), "listed built-in style profiles");
    profiles
}

/// Lists all persisted Set IDE plans ordered by most recently updated first.
///
/// # Errors
/// Returns [`BackendError::Db`] on query failure.
pub fn list_set_plans_service(state: &AppState) -> Result<Vec<SetPlanSummaryDto>> {
    let plans = state.db().list_set_plans()?;
    let mut out = Vec::with_capacity(plans.len());

    for rec in plans {
        let (slot_count, total_duration_sec, lint_errors, lint_warnings) = if rec.active_revision
            > 0
            && let Some(rev) = state
                .db()
                .get_set_plan_revision(&rec.id, rec.active_revision)?
        {
            if let Ok(parsed) = SetPlan::from_json(&rev.plan_json) {
                (
                    usize_to_u32(parsed.slots.len()),
                    parsed.total_duration_sec,
                    parsed.lint_errors,
                    parsed.lint_warnings,
                )
            } else {
                (0, 0, rev.lint_errors, rev.lint_warnings)
            }
        } else {
            (0, 0, 0, 0)
        };

        out.push(SetPlanSummaryDto {
            id: rec.id,
            title: rec.title,
            prompt: rec.prompt,
            style_profile_id: rec.style_profile_id,
            target_duration_sec: rec.target_duration_sec,
            target_track_count: rec.target_track_count,
            active_revision: rec.active_revision,
            slot_count,
            total_duration_sec,
            lint_errors,
            lint_warnings,
            created_at: rec.created_at,
            updated_at: rec.updated_at,
        });
    }

    tracing::debug!(count = out.len(), "listed set plans");
    Ok(out)
}

/// Loads and hydrates the full [`SetPlanDetailDto`] (slots, transitions, acts, revisions, and
/// chat messages) for `plan_id`.
///
/// # Errors
/// Returns [`BackendError::NotFound`] if `plan_id` does not exist, or [`BackendError::Db`] /
/// [`BackendError::Planner`] if loading fails.
pub fn get_set_plan_detail_service(state: &AppState, plan_id: &str) -> Result<SetPlanDetailDto> {
    let trimmed = plan_id.trim();
    if trimmed.is_empty() {
        return Err(BackendError::InvalidArgument(
            "plan_id must not be empty".to_owned(),
        ));
    }

    let with_rev = state
        .db()
        .get_set_plan(trimmed)?
        .ok_or_else(|| BackendError::NotFound(format!("set plan '{trimmed}' not found")))?;
    let revisions = state.db().list_set_plan_revisions(trimmed)?;
    let messages = state.db().list_set_plan_messages(trimmed)?;

    let plan = match with_rev.active_revision {
        Some(ref rev) => SetPlan::from_json(&rev.plan_json)?,
        None => synthesize_empty_plan(&with_rev.plan),
    };

    hydrate_set_plan_detail(state.db(), &with_rev.plan, &plan, &revisions, &messages)
}

/// Creates a new Set IDE plan header and commits initial revision 1 holding the validated
/// [`ArcSpec`] (`acts`, `length_target`, `style_profile_id`).
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if `title` or `length_target` is invalid, or
/// [`BackendError::Planner`] / [`BackendError::Db`] on validation or persistence failure.
pub fn create_set_plan_service(
    state: &AppState,
    req: &CreateSetPlanRequest,
) -> Result<SetPlanDetailDto> {
    let title = req.title.trim();
    if title.is_empty() {
        return Err(BackendError::InvalidArgument(
            "set plan title must not be empty".to_owned(),
        ));
    }

    let length_target: SetLengthTarget = req.length_target.into();
    length_target.validate()?;
    let style = resolve_style_profile(req.style_profile_id.as_deref())?;
    let prompt = req.prompt.trim().to_owned();

    let mut arc = ArcSpec::dynamic_for_style(title, &prompt, &style, length_target);
    if let Some(custom_acts) = &req.acts
        && !custom_acts.is_empty()
    {
        arc.acts = custom_acts.iter().cloned().map(Into::into).collect();
    }
    arc.validate()?;

    let plan_uuid = Uuid::new_v4();
    let plan_id = plan_uuid.to_string();

    let _ = state.db().create_set_plan(CreateSetPlanInput {
        id: plan_id.clone(),
        title: title.to_owned(),
        prompt: prompt.clone(),
        style_profile_id: style.id.clone(),
        target_duration_sec: length_target.target_duration_sec(),
        target_track_count: length_target.target_track_count(),
    })?;

    let initial_plan = SetPlan {
        id: plan_uuid,
        title: title.to_owned(),
        prompt,
        style_profile_id: style.id.clone(),
        arc,
        slots: Vec::new(),
        transitions: Vec::new(),
        total_duration_sec: 0,
        lint_errors: 0,
        lint_warnings: 0,
    };
    let plan_json = initial_plan.to_json_pretty()?;

    let _ = state
        .db()
        .commit_set_plan_revision(CommitSetRevisionInput {
            plan_id: plan_id.clone(),
            parent_revision: None,
            author: SetPlanAuthor::User,
            summary: format!("Created set plan '{title}'"),
            plan_json,
            patch_json: None,
            inverse_patch_json: None,
            lint_errors: 0,
            lint_warnings: 0,
            track_refs: Vec::new(),
        })?;

    tracing::info!(
        plan_id = %plan_id,
        title,
        style = %style.id,
        length_target = ?req.length_target,
        "created set plan"
    );

    get_set_plan_detail_service(state, &plan_id)
}

/// Deletes a Set IDE plan (cascading revisions, track refs, and chat messages) and clears any
/// cached pending agent proposals for `plan_id`.
///
/// # Errors
/// Returns [`BackendError::Db`] on SQLite deletion failure.
pub fn delete_set_plan_service(state: &AppState, plan_id: &str) -> Result<bool> {
    let trimmed = plan_id.trim();
    if trimmed.is_empty() {
        return Err(BackendError::InvalidArgument(
            "plan_id must not be empty".to_owned(),
        ));
    }
    state.remove_pending_proposals_for_plan(trimmed);
    let deleted = state.db().delete_set_plan(trimmed)?;
    tracing::info!(plan_id = trimmed, deleted, "deleted set plan");
    Ok(deleted)
}

/// Solves a dynamic-duration or exact-count DJ set arc deterministically using
/// `opendj_planner::solve_set_arc` + live Stage-2 CLAP `EmbeddingIndex`, commits a new
/// `SetPlanAuthor::Solver` revision (with forward & inverse RFC 6902 patches), and returns the
/// hydrated [`SetPlanDetailDto`].
///
/// # Errors
/// Returns [`BackendError`] if `plan_id` is missing, parameters are invalid, the catalog is
/// empty, or solving/persistence fails.
#[allow(clippy::too_many_lines)]
pub fn solve_set_arc_plan_service(
    state: &AppState,
    req: &SolveSetArcRequest,
) -> Result<SetPlanDetailDto> {
    let plan_id = req.plan_id.trim();
    let with_rev = state
        .db()
        .get_set_plan(plan_id)?
        .ok_or_else(|| BackendError::NotFound(format!("set plan '{plan_id}' not found")))?;

    let prior_plan = match &with_rev.active_revision {
        Some(rev) => Some(SetPlan::from_json(&rev.plan_json)?),
        None => None,
    };

    let effective_style_id = req
        .style_profile_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| prior_plan.as_ref().map(|p| p.style_profile_id.as_str()))
        .unwrap_or(with_rev.plan.style_profile_id.as_str());
    let style = resolve_style_profile(Some(effective_style_id))?;

    let length_target = match req.length_target {
        Some(t) => t.into(),
        None => prior_plan.as_ref().map_or_else(
            || length_target_from_record(&with_rev.plan),
            |p| p.arc.length_target,
        ),
    };
    length_target.validate()?;

    let mut arc = if let Some(ref prev) = prior_plan {
        let mut cloned = prev.arc.clone();
        cloned.length_target = length_target;
        if cloned.style_profile_id != style.id {
            let regenerated = ArcSpec::dynamic_for_style(
                &with_rev.plan.title,
                &with_rev.plan.prompt,
                &style,
                length_target,
            );
            cloned.style_profile_id.clone_from(&style.id);
            cloned.acts = regenerated.acts;
            cloned.artist_cooldown_slots = regenerated.artist_cooldown_slots;
            cloned.allow_key_lock_off = regenerated.allow_key_lock_off;
            cloned.max_bpm_drift_pct = regenerated.max_bpm_drift_pct;
        }
        cloned
    } else {
        ArcSpec::dynamic_for_style(
            &with_rev.plan.title,
            &with_rev.plan.prompt,
            &style,
            length_target,
        )
    };

    if let Some(ref custom_acts) = req.acts
        && !custom_acts.is_empty()
    {
        arc.acts = custom_acts.iter().cloned().map(Into::into).collect();
    }
    if let Some(ref raw_seeds) = req.seed_track_uuids {
        let mut parsed = Vec::with_capacity(raw_seeds.len());
        for raw in raw_seeds {
            parsed.push(parse_track_uuid(raw, "seed_track_uuids")?);
        }
        arc.seed_track_uuids = parsed;
    }
    if let Some(ref req_pins) = req.pinned_slots {
        let mut pins = Vec::with_capacity(req_pins.len());
        for pin in req_pins {
            pins.push(PinnedSlotSpec {
                slot_index: pin.slot_index,
                track_uuid: parse_track_uuid(&pin.track_uuid, "pinned_slots.track_uuid")?,
            });
        }
        arc.pinned_slots = pins;
    } else if let Some(ref prev) = prior_plan {
        arc.pinned_slots = prev
            .slots
            .iter()
            .filter(|s| s.pinned)
            .map(|s| PinnedSlotSpec {
                slot_index: s.slot_index,
                track_uuid: s.track_uuid,
            })
            .collect();
    }
    if let Some(cooldown) = req.artist_cooldown_slots {
        arc.artist_cooldown_slots = cooldown;
    }
    if let Some(allow_kl_off) = req.allow_key_lock_off {
        arc.allow_key_lock_off = allow_kl_off;
    }
    if let Some(drift) = req.max_bpm_drift_pct {
        arc.max_bpm_drift_pct = drift;
    }
    arc.validate()?;

    let catalog = load_catalog_from_db(state.db())?;
    let scorer = state.semantic_scorer();
    let mut solved = solve_set_arc(&catalog, &arc, &SolverConfig::default(), scorer.as_ref())?;
    if let Ok(plan_uuid) = Uuid::parse_str(plan_id) {
        solved.id = plan_uuid;
    }
    solved.recompute_summaries();
    solved.validate()?;

    let (patch_json, inverse_patch_json) = if let Some(ref base) = prior_plan {
        let forward = build_plan_patch(base, &solved)?;
        let base_val = serde_json::to_value(base)
            .map_err(|e| BackendError::Internal(format!("serialize base plan failed: {e}")))?;
        let solved_val = serde_json::to_value(&solved)
            .map_err(|e| BackendError::Internal(format!("serialize solved plan failed: {e}")))?;
        let inverse = json_patch::diff(&solved_val, &base_val);
        (
            Some(
                serde_json::to_string(&forward)
                    .map_err(|e| BackendError::Internal(e.to_string()))?,
            ),
            Some(
                serde_json::to_string(&inverse)
                    .map_err(|e| BackendError::Internal(e.to_string()))?,
            ),
        )
    } else {
        (None, None)
    };

    let track_refs: Vec<SetPlanTrackRefInput> = solved
        .slots
        .iter()
        .map(|s| SetPlanTrackRefInput {
            slot_index: s.slot_index,
            track_uuid: s.track_uuid,
        })
        .collect();
    let parent_revision =
        (with_rev.plan.active_revision > 0).then_some(with_rev.plan.active_revision);

    let rev = state
        .db()
        .commit_set_plan_revision(CommitSetRevisionInput {
            plan_id: plan_id.to_owned(),
            parent_revision,
            author: SetPlanAuthor::Solver,
            summary: format!(
                "Solved {} ({} tracks, {} min)",
                style.genre.display_name,
                solved.slots.len(),
                solved.total_duration_sec / 60
            ),
            plan_json: solved.to_json_pretty()?,
            patch_json,
            inverse_patch_json,
            lint_errors: solved.lint_errors,
            lint_warnings: solved.lint_warnings,
            track_refs,
        })?;

    tracing::info!(
        plan_id,
        revision_num = rev.revision_num,
        style = %style.id,
        slots = solved.slots.len(),
        total_duration_sec = solved.total_duration_sec,
        lint_errors = solved.lint_errors,
        lint_warnings = solved.lint_warnings,
        "solved and committed set arc plan"
    );

    get_set_plan_detail_service(state, plan_id)
}

/// Executes one conversational Set IDE AI agent turn (`SetIdeOrchestrator::run_turn`), streaming
/// redacted [`SetIdeAgentEventDto`] updates, persisting SQLite `V3` `ai_traces` / `ai_trace_spans`
/// and `set_plan_messages`, and caching any reviewable [`PendingSetProposal`] for
/// `apply_set_proposal`.
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if `prompt` is blank, [`BackendError::Ai`] on
/// cancellation, missing API key, or provider error, or [`BackendError::Db`] on SQLite error.
#[allow(clippy::too_many_lines)]
pub async fn run_set_ide_turn_service<F>(
    state: &AppState,
    req: &RunSetIdeTurnRequest,
    emit_event: F,
) -> Result<RunSetIdeTurnResultDto>
where
    F: Fn(SetIdeAgentEventDto) + Send + Sync + 'static,
{
    let prompt = req.prompt.trim();
    if prompt.is_empty() {
        return Err(BackendError::InvalidArgument(
            "prompt must not be empty".to_owned(),
        ));
    }

    let plan_id = req
        .plan_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let base_revision = if let Some(ref pid) = plan_id {
        let rec = state
            .db()
            .get_set_plan(pid)?
            .ok_or_else(|| BackendError::NotFound(format!("set plan '{pid}' not found")))?;
        rec.plan.active_revision
    } else {
        0
    };

    let turn_id = req
        .turn_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| Uuid::new_v4().to_string(), str::to_owned);

    let cancel = CancellationToken::new();
    state.register_agent_cancel(turn_id.clone(), cancel.clone())?;
    let _cancel_guard = AgentCancelGuard {
        state,
        turn_id: turn_id.clone(),
    };

    let config = state.ai_config()?;
    let redactor = state.secret_redactor();
    let backend: Arc<dyn LlmBackend> = match state.get_mock_llm_backend() {
        Some(mock) => mock,
        None => Arc::new(RigLlmBackend::new(
            config.clone(),
            state.secret_store_arc(),
            redactor.clone(),
        )?),
    };

    let catalog = Arc::new(load_catalog_from_db(state.db())?);
    let scorer = state.semantic_scorer();
    let orchestrator =
        SetIdeOrchestrator::new(config, backend, state.db_arc(), catalog, scorer, redactor)
            .with_audition_callback(Arc::new(NoopLogAuditionCallback));

    let mut turn_req = SetIdeTurnRequest::new(prompt);
    turn_req.turn_id.clone_from(&turn_id);
    turn_req.plan_id.clone_from(&plan_id);
    turn_req.style_profile_id.clone_from(&req.style_profile_id);
    turn_req.max_turns = req.max_turns.map(|v| (v as usize).clamp(1, 32));

    let (event_tx, mut event_rx) = mpsc::unbounded_channel::<AgentStreamEvent>();
    let db_for_events = state.db_arc();
    let plan_id_for_events = plan_id.clone();
    let forward_task = tokio::spawn(async move {
        while let Some(ev) = event_rx.recv().await {
            if let Some(dto) =
                agent_stream_event_to_dto(&db_for_events, plan_id_for_events.as_deref(), ev)
            {
                emit_event(dto);
            }
        }
    });

    tracing::info!(
        turn_id = %turn_id,
        plan_id = ?plan_id,
        prompt_len = prompt.len(),
        "starting Set IDE AI turn"
    );

    let outcome = orchestrator
        .run_turn(turn_req, cancel, Some(event_tx))
        .await;
    let _ = forward_task.await;

    let result = outcome?;

    let proposal_dto = if let Some(proposal) = result.pending_proposal {
        let hydrated = hydrate_pending_proposal(state.db(), plan_id.as_deref(), &proposal)?;
        state.store_pending_proposal(StoredPendingProposal {
            plan_id: plan_id.clone(),
            base_revision,
            proposal,
        })?;
        Some(hydrated)
    } else {
        None
    };

    let plan_dto = if let Some(ref working) = result.working_plan {
        Some(hydrate_working_plan(
            state.db(),
            plan_id.as_deref(),
            working,
        )?)
    } else if let Some(ref pid) = plan_id {
        Some(get_set_plan_detail_service(state, pid)?)
    } else {
        None
    };

    tracing::info!(
        trace_id = %result.trace_id,
        turn_id = %result.turn_id,
        status = %result.status,
        has_proposal = proposal_dto.is_some(),
        has_questions = result.clarifying_questions.is_some(),
        input_tokens = result.input_tokens,
        output_tokens = result.output_tokens,
        cached_tokens = result.cached_tokens,
        latency_ms = result.latency_ms,
        "completed Set IDE AI turn"
    );

    Ok(RunSetIdeTurnResultDto {
        trace_id: result.trace_id,
        turn_id: result.turn_id,
        status: result.status.into(),
        assistant_text: result.final_text,
        clarifying_questions: result
            .clarifying_questions
            .map(ClarifyingQuestionBatchDto::from),
        proposal: proposal_dto,
        plan: plan_dto,
        input_tokens: result.input_tokens,
        output_tokens: result.output_tokens,
        cached_tokens: result.cached_tokens,
        latency_ms: result.latency_ms,
    })
}

/// Cancels an in-flight Set IDE agent turn (or all running turns when `req.turn_id` is `None`)
/// via cooperative `CancellationToken` (`<50 ms` abort latency).
///
/// # Errors
/// Returns [`BackendError::Internal`] if the cancellation registry lock is poisoned.
pub fn cancel_set_ide_turn_service(
    state: &AppState,
    req: &CancelSetIdeTurnRequest,
) -> Result<bool> {
    let cancelled = state.cancel_agent_turns(req.turn_id.as_deref())?;
    tracing::info!(
        turn_id = ?req.turn_id,
        cancelled,
        "processed cancel_set_ide_turn request"
    );
    Ok(cancelled)
}

/// Applies either an entire [`PendingSetProposal`] (`selected_op_indices == None`) or a
/// user-cherry-picked subset of RFC 6902 operations (`selected_op_indices == Some(...)`),
/// enforcing pinned-slot immutability, computing exact `inverse_patch`, and committing a new
/// `SetPlanAuthor::Agent` revision in SQLite.
///
/// # Errors
/// Returns [`BackendError::NotFound`] if `plan_id` or `proposal_id` is missing,
/// [`BackendError::Planner`] if a pinned slot would be modified or invariants fail, or
/// [`BackendError::Db`] on SQLite error.
pub fn apply_set_proposal_service(
    state: &AppState,
    req: &ApplySetProposalRequest,
) -> Result<SetPlanDetailDto> {
    let plan_id = req.plan_id.trim();
    let proposal_id = req.proposal_id.trim();

    let stored = state.get_pending_proposal(proposal_id)?.ok_or_else(|| {
        BackendError::NotFound(format!(
            "pending set proposal '{proposal_id}' not found or already applied"
        ))
    })?;
    if let Some(ref bound_plan_id) = stored.plan_id
        && bound_plan_id != plan_id
    {
        return Err(BackendError::InvalidArgument(format!(
            "proposal '{proposal_id}' belongs to plan '{bound_plan_id}', not '{plan_id}'"
        )));
    }

    let with_rev = state
        .db()
        .get_set_plan(plan_id)?
        .ok_or_else(|| BackendError::NotFound(format!("set plan '{plan_id}' not found")))?;
    let base_plan = match &with_rev.active_revision {
        Some(rev) => SetPlan::from_json(&rev.plan_json)?,
        None => synthesize_empty_plan(&with_rev.plan),
    };

    let mut patched = match &req.selected_op_indices {
        Some(indices) => apply_cherry_picked_ops(&base_plan, &stored.proposal.patch, indices)?,
        None => apply_pin_guarded_patch(&base_plan, &stored.proposal.patch)?,
    };

    if let Ok(plan_uuid) = Uuid::parse_str(plan_id) {
        patched.plan.id = plan_uuid;
    }
    patched.plan.recompute_summaries();
    patched.plan.validate()?;

    let patch_json = serde_json::to_string(&patched.applied_patch)
        .map_err(|e| BackendError::Internal(format!("serialize applied patch failed: {e}")))?;
    let inverse_patch_json = serde_json::to_string(&patched.inverse_patch)
        .map_err(|e| BackendError::Internal(format!("serialize inverse patch failed: {e}")))?;
    let track_refs: Vec<SetPlanTrackRefInput> = patched
        .plan
        .slots
        .iter()
        .map(|s| SetPlanTrackRefInput {
            slot_index: s.slot_index,
            track_uuid: s.track_uuid,
        })
        .collect();
    let parent_revision =
        (with_rev.plan.active_revision > 0).then_some(with_rev.plan.active_revision);
    let summary = match &req.selected_op_indices {
        Some(indices) => format!(
            "{} (cherry-picked {} of {} ops)",
            stored.proposal.summary,
            indices.len(),
            stored.proposal.patch.0.len()
        ),
        None => stored.proposal.summary.clone(),
    };

    let rev = state
        .db()
        .commit_set_plan_revision(CommitSetRevisionInput {
            plan_id: plan_id.to_owned(),
            parent_revision,
            author: SetPlanAuthor::Agent,
            summary,
            plan_json: patched.plan.to_json_pretty()?,
            patch_json: Some(patch_json),
            inverse_patch_json: Some(inverse_patch_json),
            lint_errors: patched.plan.lint_errors,
            lint_warnings: patched.plan.lint_warnings,
            track_refs,
        })?;

    state.remove_pending_proposal(proposal_id);

    tracing::info!(
        plan_id,
        proposal_id,
        revision_num = rev.revision_num,
        cherry_picked = req.selected_op_indices.is_some(),
        ops_applied = patched.applied_patch.0.len(),
        "applied Set IDE agent proposal"
    );

    get_set_plan_detail_service(state, plan_id)
}

/// Reverts `req.plan_id` to an existing historical `target_revision` and returns the restored
/// hydrated [`SetPlanDetailDto`].
///
/// # Errors
/// Returns [`BackendError::NotFound`] if the plan or target revision does not exist, or
/// [`BackendError::Db`] on SQLite error.
pub fn revert_set_plan_revision_service(
    state: &AppState,
    req: &RevertSetRevisionRequest,
) -> Result<SetPlanDetailDto> {
    let plan_id = req.plan_id.trim();
    if req.target_revision == 0 {
        return Err(BackendError::InvalidArgument(
            "target_revision must be >= 1".to_owned(),
        ));
    }
    let _ = state
        .db()
        .revert_set_plan_revision(plan_id, req.target_revision)?;
    tracing::info!(
        plan_id,
        target_revision = req.target_revision,
        "reverted set plan active revision"
    );
    get_set_plan_detail_service(state, plan_id)
}

/// Pins or unpins a 0-indexed slot in `req.plan_id` and commits a new `SetPlanAuthor::User`
/// revision with forward & inverse RFC 6902 patches.
///
/// # Errors
/// Returns [`BackendError::NotFound`] if `plan_id` does not exist, [`BackendError::InvalidArgument`]
/// if `slot_index` is out of bounds, or [`BackendError::Db`] on persistence error.
pub fn toggle_set_slot_pin_service(
    state: &AppState,
    req: &ToggleSetSlotPinRequest,
) -> Result<SetPlanDetailDto> {
    let plan_id = req.plan_id.trim();
    let with_rev = state
        .db()
        .get_set_plan(plan_id)?
        .ok_or_else(|| BackendError::NotFound(format!("set plan '{plan_id}' not found")))?;
    let rev = with_rev.active_revision.ok_or_else(|| {
        BackendError::InvalidArgument(format!("set plan '{plan_id}' has no slots to pin"))
    })?;
    let base_plan = SetPlan::from_json(&rev.plan_json)?;

    let idx = req.slot_index as usize;
    if idx >= base_plan.slots.len() {
        return Err(BackendError::InvalidArgument(format!(
            "slot_index {} out of bounds (plan has {} slots)",
            req.slot_index,
            base_plan.slots.len()
        )));
    }

    let mut updated = base_plan.clone();
    updated.slots[idx].pinned = req.pinned;
    let slot_uuid = updated.slots[idx].track_uuid;
    updated
        .arc
        .pinned_slots
        .retain(|p| p.slot_index != req.slot_index && p.track_uuid != slot_uuid);
    if req.pinned {
        updated.arc.pinned_slots.push(PinnedSlotSpec {
            slot_index: req.slot_index,
            track_uuid: slot_uuid,
        });
        updated.arc.pinned_slots.sort_by_key(|p| p.slot_index);
    }
    updated.validate()?;

    let forward = build_plan_patch(&base_plan, &updated)?;
    let base_val = serde_json::to_value(&base_plan)
        .map_err(|e| BackendError::Internal(format!("serialize base plan failed: {e}")))?;
    let updated_val = serde_json::to_value(&updated)
        .map_err(|e| BackendError::Internal(format!("serialize updated plan failed: {e}")))?;
    let inverse = json_patch::diff(&updated_val, &base_val);

    let track_refs: Vec<SetPlanTrackRefInput> = updated
        .slots
        .iter()
        .map(|s| SetPlanTrackRefInput {
            slot_index: s.slot_index,
            track_uuid: s.track_uuid,
        })
        .collect();

    let committed = state
        .db()
        .commit_set_plan_revision(CommitSetRevisionInput {
            plan_id: plan_id.to_owned(),
            parent_revision: Some(with_rev.plan.active_revision),
            author: SetPlanAuthor::User,
            summary: format!(
                "{} slot {}",
                if req.pinned { "Pinned" } else { "Unpinned" },
                req.slot_index
            ),
            plan_json: updated.to_json_pretty()?,
            patch_json: Some(
                serde_json::to_string(&forward)
                    .map_err(|e| BackendError::Internal(e.to_string()))?,
            ),
            inverse_patch_json: Some(
                serde_json::to_string(&inverse)
                    .map_err(|e| BackendError::Internal(e.to_string()))?,
            ),
            lint_errors: updated.lint_errors,
            lint_warnings: updated.lint_warnings,
            track_refs,
        })?;

    tracing::info!(
        plan_id,
        slot_index = req.slot_index,
        pinned = req.pinned,
        revision_num = committed.revision_num,
        "toggled set slot pin"
    );

    get_set_plan_detail_service(state, plan_id)
}

/// Evaluates all 5 parallel Vibe-Pivot lanes (`Maintain`, `PivotSoulfulDeep`, `PivotTechnoPeak`,
/// `EnergyLift`, `BreatherReset`) in `<20 ms` using Dual-Mode BPM/Key compatibility and live
/// `MultiScopeEmbeddingIndex` `outro(A) <-> intro(B)` cosine similarity.
///
/// # Errors
/// Returns [`BackendError`] if the source track cannot be resolved or scoring fails.
pub fn propose_vibe_pivot_service(
    state: &AppState,
    req: &PivotExploreRequest,
) -> Result<PivotProposalsDto> {
    let style = resolve_style_profile(req.style_profile_id.as_deref())?;
    let catalog = load_catalog_from_db(state.db())?;
    let current = resolve_catalog_track(
        state.db(),
        &catalog,
        req.track_id,
        req.track_uuid.as_deref(),
        "track",
    )?;

    let mut played_tracks = Vec::new();
    if let Some(ref raw_uuids) = req.played_track_uuids {
        for raw in raw_uuids {
            played_tracks.push(parse_track_uuid(raw, "played_track_uuids")?);
        }
    }

    let pivot_req = PivotRequest {
        active_bpm: req.active_bpm,
        current_key_lock: req.current_key_lock.unwrap_or(true),
        played_tracks,
        recent_artist_ids: Vec::new(),
        top_n_per_lane: req
            .top_n_per_lane
            .map_or(DEFAULT_PIVOT_TOP_N, |n| (n as usize).clamp(1, 25)),
        allow_key_lock_off: req.allow_key_lock_off,
    };

    let scorer = state.semantic_scorer();
    let proposals = propose_next_tracks(&catalog, current, &pivot_req, &style, scorer.as_ref())?;
    let active_bpm_f64 = f64::from(proposals.active_bpm);

    let lanes: Vec<PivotLaneResultDto> = proposals
        .lanes
        .into_iter()
        .map(|lane_res| {
            let candidates: Vec<PivotCandidateDto> = lane_res
                .candidates
                .into_iter()
                .map(|cand| {
                    let meta = catalog.get_by_uuid(cand.track_uuid);
                    let compat_on =
                        mode_eval_to_dto(&cand.dual_mode.key_lock_on, active_bpm_f64, &style);
                    let compat_off = cand
                        .dual_mode
                        .key_lock_off
                        .as_ref()
                        .map(|ev| mode_eval_to_dto(ev, active_bpm_f64, &style));
                    let recommended_key_lock = matches!(
                        cand.dual_mode.best.pitch_mode,
                        opendj_planner::PitchMode::KeyLockOn
                    );

                    PivotCandidateDto {
                        track_id: cand.track_id.or_else(|| meta.and_then(|m| m.track_id)),
                        track_uuid: cand.track_uuid.to_string(),
                        title: meta.map_or_else(|| "Unknown Track".to_owned(), |m| m.title.clone()),
                        artist: meta
                            .map_or_else(|| "Unknown Artist".to_owned(), |m| m.artist.clone()),
                        bpm: meta.map_or(proposals.active_bpm, |m| m.bpm),
                        key_camelot: meta
                            .and_then(|m| m.key)
                            .map(|k| k.format(KeyNotation::Camelot).to_owned()),
                        energy_overall: meta.map_or(50, |m| m.energy_overall),
                        vocal_class: meta
                            .map_or(VocalClass::Instrumental, |m| m.vocal_class)
                            .into(),
                        functional_role: meta.and_then(|m| m.functional_role).map(Into::into),
                        subgenre_primary: meta.and_then(|m| m.subgenre_primary.clone()),
                        lane: PivotLaneDto::from(cand.lane),
                        total_score: cand.total_score,
                        compat_score: cand.compat_score,
                        outro_intro_similarity: cand.outro_intro_similarity,
                        lane_fit_score: cand.lane_fit_score,
                        compat_key_lock_on: compat_on,
                        compat_key_lock_off: compat_off,
                        recommended_key_lock,
                        reason_tags: cand.reason_tags,
                    }
                })
                .collect();

            PivotLaneResultDto {
                lane: lane_res.lane.into(),
                label: lane_res.label,
                candidates,
            }
        })
        .collect();

    tracing::info!(
        current_track_uuid = %current.track_uuid,
        active_bpm = proposals.active_bpm,
        style = %style.id,
        elapsed_us = proposals.elapsed_us,
        "computed 5-lane Vibe-Pivot proposals"
    );

    Ok(PivotProposalsDto {
        current_track_id: current.track_id,
        current_track_uuid: current.track_uuid.to_string(),
        active_bpm: proposals.active_bpm,
        effective_camelot: proposals.effective_camelot,
        style_profile_id: style.id,
        lanes,
        elapsed_us: proposals.elapsed_us,
    })
}

/// Finds `1..=3` hop A* + Yen's k-shortest musical bridge paths between two tracks, returning
/// honest `no_feasible_reason` when no strictly valid bridge exists under `style`.
///
/// # Errors
/// Returns [`BackendError`] if either track is missing or inputs are invalid.
#[allow(clippy::too_many_lines)]
pub fn find_set_bridges_service(
    state: &AppState,
    req: &FindBridgeRequest,
) -> Result<BridgePathsDto> {
    let style = resolve_style_profile(req.style_profile_id.as_deref())?;
    let catalog = load_catalog_from_db(state.db())?;
    let from_track = resolve_catalog_track(
        state.db(),
        &catalog,
        req.from_track_id,
        req.from_track_uuid.as_deref(),
        "from_track",
    )?;
    let to_track = resolve_catalog_track(
        state.db(),
        &catalog,
        req.to_track_id,
        req.to_track_uuid.as_deref(),
        "to_track",
    )?;

    let max_hops = req
        .max_hops
        .unwrap_or(2)
        .clamp(MIN_BRIDGE_HOPS, MAX_BRIDGE_HOPS);
    let k = req
        .k
        .map_or(DEFAULT_BRIDGE_K, |v| (v as usize).clamp(1, 10));
    let mut bridge_req =
        BridgeRequest::new(from_track.track_uuid, to_track.track_uuid, max_hops, k);
    bridge_req.from_bpm = req.from_bpm;
    bridge_req.to_bpm = req.to_bpm;
    bridge_req.allow_key_lock_off = req.allow_key_lock_off;
    if let Some(ref excluded) = req.excluded_track_uuids {
        for raw in excluded {
            bridge_req
                .excluded_tracks
                .push(parse_track_uuid(raw, "excluded_track_uuids")?);
        }
    }

    let scorer = state.semantic_scorer();
    match find_bridge_tracks(&catalog, &bridge_req, &style, scorer.as_ref()) {
        Ok(paths) => {
            let dto_paths: Vec<BridgePathDto> = paths
                .into_iter()
                .map(|path| {
                    let hops: Vec<BridgeHopDto> = path
                        .hop_tracks
                        .iter()
                        .enumerate()
                        .map(|(hop_idx, &hop_uuid)| {
                            let meta = catalog.get_by_uuid(hop_uuid);
                            let edge = path.edges.get(hop_idx);
                            let edge_compat_score =
                                edge.map_or(0.0, |e| e.dual_mode.best.total_score);
                            let edge_semantic_similarity = edge.and_then(|e| e.semantic_similarity);
                            let edge_summary_badge = edge.map_or_else(String::new, |e| {
                                let from_bpm = catalog
                                    .get_by_uuid(e.from_track)
                                    .map_or(124.0, |t| f64::from(t.bpm));
                                mode_eval_to_dto(&e.dual_mode.best, from_bpm, &style).summary_badge
                            });

                            BridgeHopDto {
                                track_id: meta.and_then(|m| m.track_id),
                                track_uuid: hop_uuid.to_string(),
                                title: meta.map_or_else(
                                    || "Unknown Track".to_owned(),
                                    |m| m.title.clone(),
                                ),
                                artist: meta.map_or_else(
                                    || "Unknown Artist".to_owned(),
                                    |m| m.artist.clone(),
                                ),
                                bpm: meta.map_or(124.0, |m| m.bpm),
                                key_camelot: meta
                                    .and_then(|m| m.key)
                                    .map(|k| k.format(KeyNotation::Camelot).to_owned()),
                                energy_overall: meta.map_or(50, |m| m.energy_overall),
                                vocal_class: meta
                                    .map_or(VocalClass::Instrumental, |m| m.vocal_class)
                                    .into(),
                                edge_compat_score,
                                edge_semantic_similarity,
                                edge_summary_badge,
                            }
                        })
                        .collect();

                    BridgePathDto {
                        hops,
                        total_cost: path.total_cost,
                        mean_compat_score: path.mean_compat_score,
                        summary: path.summary,
                    }
                })
                .collect();

            tracing::info!(
                from = %from_track.track_uuid,
                to = %to_track.track_uuid,
                style = %style.id,
                paths = dto_paths.len(),
                "found set bridge paths"
            );

            Ok(BridgePathsDto {
                from_track_id: from_track.track_id,
                from_track_uuid: from_track.track_uuid.to_string(),
                to_track_id: to_track.track_id,
                to_track_uuid: to_track.track_uuid.to_string(),
                style_profile_id: style.id,
                paths: dto_paths,
                no_feasible_reason: None,
            })
        }
        Err(PlannerError::NoFeasiblePath { reason }) => {
            tracing::info!(
                from = %from_track.track_uuid,
                to = %to_track.track_uuid,
                style = %style.id,
                reason = %reason,
                "no feasible set bridge path found"
            );
            Ok(BridgePathsDto {
                from_track_id: from_track.track_id,
                from_track_uuid: from_track.track_uuid.to_string(),
                to_track_id: to_track.track_id,
                to_track_uuid: to_track.track_uuid.to_string(),
                style_profile_id: style.id,
                paths: Vec::new(),
                no_feasible_reason: Some(reason),
            })
        }
        Err(err) => Err(BackendError::Planner(err)),
    }
}

/// Loads a planned transition (`from_slot -> from_slot + 1`) from `req.plan_id` onto Decks A & B
/// and stages the Phase-1 Audition Blend sandbox directly.
///
/// # Errors
/// Returns [`BackendError`] if the plan, transition edge, or local track rows are missing, or if
/// Phase-1 Audition Blend staging fails.
pub fn stage_set_transition_audition_service(
    state: &AppState,
    req: &StageSetTransitionAuditionRequest,
) -> Result<AuditionSessionDto> {
    let plan_id = req.plan_id.trim();
    let with_rev = state
        .db()
        .get_set_plan(plan_id)?
        .ok_or_else(|| BackendError::NotFound(format!("set plan '{plan_id}' not found")))?;
    let rev = with_rev.active_revision.ok_or_else(|| {
        BackendError::NotFound(format!("set plan '{plan_id}' has no solved transitions"))
    })?;
    let plan = SetPlan::from_json(&rev.plan_json)?;

    let transition = plan
        .transitions
        .iter()
        .find(|t| t.from_slot == req.from_slot)
        .ok_or_else(|| {
            BackendError::NotFound(format!(
                "transition starting at slot {} not found in plan '{plan_id}'",
                req.from_slot
            ))
        })?;
    let from_slot = plan
        .slots
        .get(transition.from_slot as usize)
        .ok_or_else(|| BackendError::NotFound("outgoing slot missing".to_owned()))?;
    let to_slot = plan
        .slots
        .get(transition.to_slot as usize)
        .ok_or_else(|| BackendError::NotFound("incoming slot missing".to_owned()))?;

    let id_map = state
        .db()
        .resolve_track_ids_by_uuid(&[from_slot.track_uuid, to_slot.track_uuid])?;
    let outgoing_track_id = id_map.get(&from_slot.track_uuid).copied().ok_or_else(|| {
        BackendError::NotFound(format!(
            "outgoing track {} not found in local library",
            from_slot.track_uuid
        ))
    })?;
    let incoming_track_id = id_map.get(&to_slot.track_uuid).copied().ok_or_else(|| {
        BackendError::NotFound(format!(
            "incoming track {} not found in local library",
            to_slot.track_uuid
        ))
    })?;

    let compiled = compile_transition_recipe(&transition.recipe)?;
    let recipe_dto = planner_recipe_to_dto(
        &transition.recipe,
        &compiled,
        to_slot.key_lock,
        f64::from(to_slot.target_bpm),
        Some(format!(
            "Slot {} -> {}",
            transition.from_slot + 1,
            transition.to_slot + 1
        )),
        Some(transition.rationale.clone()),
    );

    let session = stage_audition_blend_service(
        state,
        &StageAuditionRequestDto {
            track_a_id: outgoing_track_id,
            track_b_id: incoming_track_id,
            recipe: recipe_dto,
            pre_roll_bars: req
                .pre_roll_bars
                .unwrap_or(DEFAULT_SET_TRANSITION_PRE_ROLL_BARS),
            style_profile_id: Some(plan.style_profile_id),
        },
    )?;

    tracing::info!(
        plan_id,
        from_slot = req.from_slot,
        track_a_id = outgoing_track_id,
        track_b_id = incoming_track_id,
        session_id = %session.session_id,
        "staged Set IDE transition onto Audition Blend decks"
    );

    Ok(session)
}

/// Returns non-secret AI provider settings and the list of providers that currently have an API
/// key stored in Keychain / `SecretStore` (NEVER exposes raw keys).
///
/// # Errors
/// Returns [`BackendError`] on config lock or Keychain query failure.
pub fn get_ai_settings_service(state: &AppState) -> Result<AiSettingsStatusDto> {
    let cfg = state.ai_config()?;
    let mut configured_providers = Vec::new();
    for kind in AiProviderKind::ALL {
        if state.secret_store().has_api_key(kind)? {
            configured_providers.push(kind.into());
        }
    }

    Ok(AiSettingsStatusDto {
        provider: cfg.provider.into(),
        primary_model: cfg.primary_model,
        primary_thinking_level: cfg.primary_thinking_level.into(),
        fast_model: cfg.fast_model,
        fast_thinking_level: cfg.fast_thinking_level.into(),
        voice_model: cfg.voice_model,
        base_url: cfg.base_url,
        enable_context_cache: cfg.enable_context_cache,
        otlp_endpoint: cfg.otlp_endpoint,
        configured_providers,
    })
}

/// Updates non-secret AI settings in `<data_dir>/ai_settings.json` and optionally stores a
/// write-only API key exclusively in the OS Keychain / `SecretStore` (NEVER written to JSON,
/// logged, or returned over IPC).
///
/// # Errors
/// Returns [`BackendError`] if validation fails, Keychain storage fails, or disk write fails.
pub fn update_ai_settings_service(
    state: &AppState,
    req: &UpdateAiSettingsRequest,
) -> Result<AiSettingsStatusDto> {
    let mut cfg = state.ai_config()?;
    let provider: AiProviderKind = req.provider.into();
    cfg.provider = provider;

    if let Some(ref model) = req.primary_model {
        model.trim().clone_into(&mut cfg.primary_model);
    }
    if let Some(level) = req.primary_thinking_level {
        cfg.primary_thinking_level = level.into();
    }
    if let Some(ref model) = req.fast_model {
        model.trim().clone_into(&mut cfg.fast_model);
    }
    if let Some(level) = req.fast_thinking_level {
        cfg.fast_thinking_level = level.into();
    }
    if let Some(ref model) = req.voice_model {
        model.trim().clone_into(&mut cfg.voice_model);
    }
    if req.clear_base_url.unwrap_or(false) {
        cfg.base_url = None;
    } else if let Some(ref url) = req.base_url {
        let trimmed = url.trim();
        cfg.base_url = (!trimmed.is_empty()).then(|| trimmed.to_owned());
    }
    if let Some(enable_cache) = req.enable_context_cache {
        cfg.enable_context_cache = enable_cache;
    }
    if req.clear_otlp_endpoint.unwrap_or(false) {
        cfg.otlp_endpoint = None;
    } else if let Some(ref endpoint) = req.otlp_endpoint {
        let trimmed = endpoint.trim();
        cfg.otlp_endpoint = (!trimmed.is_empty()).then(|| trimmed.to_owned());
    }

    state.save_ai_config(cfg.clone())?;

    let mut api_key_updated = false;
    if let Some(raw_key) = req
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let secret = SecretString::from(raw_key.to_owned());
        state.secret_store().set_api_key(provider, &secret)?;
        state.secret_redactor().register(&secret);
        api_key_updated = true;
    }

    // Strict secret hygiene: log ONLY boolean presence, NEVER raw API key bytes!
    tracing::info!(
        provider = %provider,
        primary_model = %cfg.primary_model,
        primary_thinking_level = cfg.primary_thinking_level.as_str(),
        fast_model = %cfg.fast_model,
        fast_thinking_level = cfg.fast_thinking_level.as_str(),
        enable_context_cache = cfg.enable_context_cache,
        has_otlp_endpoint = cfg.otlp_endpoint.is_some(),
        api_key_updated,
        "updated AI runtime settings"
    );

    get_ai_settings_service(state)
}

/// Deletes the stored API key for `provider` from the OS Keychain / `SecretStore` and returns
/// updated non-secret [`AiSettingsStatusDto`].
///
/// # Errors
/// Returns [`BackendError`] if Keychain deletion or status refresh fails.
pub fn delete_ai_api_key_service(
    state: &AppState,
    provider: AiProviderKindDto,
) -> Result<AiSettingsStatusDto> {
    let kind: AiProviderKind = provider.into();
    let deleted = state.secret_store().delete_api_key(kind)?;
    tracing::info!(provider = %kind, deleted, "deleted AI provider API key");
    get_ai_settings_service(state)
}

/// Returns current Stage-2 `LAION-CLAP` model installation and embedding backfill status.
///
/// # Errors
/// Returns [`BackendError::Db`] if querying track counts fails.
pub fn get_embedding_status_service(state: &AppState) -> Result<EmbeddingStatusDto> {
    state
        .embedding_coordinator()
        .status(state.db(), state.embedding_index())
}

/// Triggers background Stage-2 `LAION-CLAP` embedding extraction prioritized by
/// `priority_playlist_id`, emitting [`EmbeddingProgressEventDto`] updates cleanly.
///
/// When `models/manifest.json` or ONNX weights are not installed on disk, degrades gracefully
/// with `models_installed: false` and `running: false` rather than returning a hard error.
///
/// # Errors
/// Returns [`BackendError`] if querying SQLite fails or spawning the worker thread fails.
#[allow(clippy::too_many_lines)]
pub fn trigger_embedding_backfill_service<F>(
    state: &AppState,
    priority_playlist_id: Option<i64>,
    emit_progress: F,
) -> Result<EmbeddingStatusDto>
where
    F: Fn(EmbeddingProgressEventDto) + Send + Sync + 'static,
{
    let coordinator = Arc::clone(state.embedding_coordinator());
    coordinator.set_priority_playlist_id(priority_playlist_id);

    let verified_paths = match coordinator.verify_installed_models() {
        Ok(Some(paths)) => {
            coordinator.set_last_error(None);
            paths
        }
        Ok(None) => {
            coordinator.set_last_error(None);
            let status = coordinator.status(state.db(), state.embedding_index())?;
            emit_progress(EmbeddingProgressEventDto {
                status: EmbeddingRunStatusDto::ModelsNotInstalled,
                model_id: CLAP_MODEL_ID.to_owned(),
                embedded_tracks: status.embedded_tracks,
                total_tracks: status.total_tracks,
                current_track_title: None,
                priority_playlist_id,
                message: Some(
                    "Stage-2 LAION-CLAP weights not installed in models/manifest.json".to_owned(),
                ),
            });
            tracing::info!(
                models_dir = %coordinator.models_dir().display(),
                "skipping Stage-2 CLAP backfill: models not installed"
            );
            return Ok(status);
        }
        Err(err) => {
            coordinator.set_last_error(Some(err.clone()));
            let status = coordinator.status(state.db(), state.embedding_index())?;
            emit_progress(EmbeddingProgressEventDto {
                status: EmbeddingRunStatusDto::Failed,
                model_id: CLAP_MODEL_ID.to_owned(),
                embedded_tracks: status.embedded_tracks,
                total_tracks: status.total_tracks,
                current_track_title: None,
                priority_playlist_id,
                message: Some(err.clone()),
            });
            tracing::warn!(%err, "Stage-2 CLAP manifest verification failed");
            return Ok(status);
        }
    };

    if !coordinator.try_start() {
        return coordinator.status(state.db(), state.embedding_index());
    }

    let db = state.db_arc();
    let embedding_index = Arc::clone(state.embedding_index());
    let coord_bg = Arc::clone(&coordinator);

    let worker = thread::Builder::new()
        .name("opendj-clap-embed".to_owned())
        .spawn(move || {
            run_background_clap_backfill(
                &db,
                &embedding_index,
                &coord_bg,
                &verified_paths,
                priority_playlist_id,
                &emit_progress,
            );
            coord_bg.finish();
        })
        .map_err(|err| {
            coordinator.finish();
            BackendError::Internal(format!("failed to spawn CLAP embedding worker: {err}"))
        })?;

    coordinator.set_worker(worker);
    coordinator.status(state.db(), state.embedding_index())
}

// ============================================================================
// Internal Helpers (Hydration, Conversion, Background CLAP Worker)
// ============================================================================

struct AgentCancelGuard<'a> {
    state: &'a AppState,
    turn_id: String,
}

impl Drop for AgentCancelGuard<'_> {
    fn drop(&mut self) {
        self.state.unregister_agent_cancel(&self.turn_id);
    }
}

#[derive(Debug)]
struct NoopLogAuditionCallback;

impl AuditionStageCallback for NoopLogAuditionCallback {
    fn stage_blend(&self, intent: &AuditionStagingIntent) -> opendj_ai::Result<String> {
        tracing::info!(
            from = %intent.from_track_uuid,
            to = %intent.to_track_uuid,
            target_bpm = intent.target_bpm,
            archetype = %intent.recipe.archetype,
            "Set IDE agent emitted stage_audition_blend intent"
        );
        Ok(intent.message.clone())
    }
}

#[allow(clippy::too_many_lines)]
fn run_background_clap_backfill<F>(
    db: &LibraryDb,
    embedding_index: &Arc<std::sync::RwLock<opendj_db::MultiScopeEmbeddingIndex>>,
    coordinator: &crate::state::EmbeddingCoordinator,
    verified_paths: &opendj_analyzer::VerifiedClapModelPaths,
    priority_playlist_id: Option<i64>,
    emit_progress: &F,
) where
    F: Fn(EmbeddingProgressEventDto),
{
    let total_tracks = u32::try_from(db.count_tracks().unwrap_or(0)).unwrap_or(u32::MAX);
    let backend =
        match OnnxClapBackend::load(OnnxClapConfig::from_verified_manifest(verified_paths)) {
            Ok(b) => Arc::new(b),
            Err(err) => {
                let msg = format!("failed to load CLAP ONNX backend: {err}");
                coordinator.set_last_error(Some(msg.clone()));
                emit_progress(EmbeddingProgressEventDto {
                    status: EmbeddingRunStatusDto::Failed,
                    model_id: CLAP_MODEL_ID.to_owned(),
                    embedded_tracks: current_embedded_count(embedding_index),
                    total_tracks,
                    current_track_title: None,
                    priority_playlist_id,
                    message: Some(msg),
                });
                return;
            }
        };

    let tokenizer = match (
        &verified_paths.tokenizer_vocab,
        &verified_paths.tokenizer_merges,
    ) {
        (Some(v), Some(m)) => RobertaBpeTokenizer::from_files(v, m)
            .unwrap_or_else(|_| RobertaBpeTokenizer::builtin_minimal()),
        _ => RobertaBpeTokenizer::builtin_minimal(),
    };
    let embedder = Stage2Embedder::new(backend, tokenizer);

    let queue = match db.list_tracks_needing_embeddings(
        CLAP_MODEL_ID,
        priority_playlist_id,
        CLAP_BACKFILL_BATCH_LIMIT,
    ) {
        Ok(q) => q,
        Err(err) => {
            let msg = format!("failed to query tracks needing embeddings: {err}");
            coordinator.set_last_error(Some(msg.clone()));
            emit_progress(EmbeddingProgressEventDto {
                status: EmbeddingRunStatusDto::Failed,
                model_id: CLAP_MODEL_ID.to_owned(),
                embedded_tracks: current_embedded_count(embedding_index),
                total_tracks,
                current_track_title: None,
                priority_playlist_id,
                message: Some(msg),
            });
            return;
        }
    };

    let mut embedded_so_far = current_embedded_count(embedding_index);
    for item in queue {
        if coordinator.is_cancel_requested() {
            return;
        }
        let path = Path::new(&item.file_path);
        if !path.is_file() {
            continue;
        }
        let title = db
            .get_track_by_id(item.track_id)
            .ok()
            .flatten()
            .map(|t| t.metadata.title);
        emit_progress(EmbeddingProgressEventDto {
            status: EmbeddingRunStatusDto::Running,
            model_id: CLAP_MODEL_ID.to_owned(),
            embedded_tracks: embedded_so_far,
            total_tracks,
            current_track_title: title,
            priority_playlist_id,
            message: None,
        });

        let mut decoder = match FfmpegDecoder::open_with_options(
            path,
            DecodeOptions {
                target_sample_rate: Some(CLAP_SAMPLE_RATE_HZ),
                compute_hash: false,
                capture_seek_index: false,
            },
        ) {
            Ok(dec) => dec,
            Err(err) => {
                tracing::debug!(track_id = item.track_id, %err, "skipping unreadable track during CLAP backfill");
                continue;
            }
        };

        let phrases = db.get_track_phrases(item.track_id).unwrap_or_default();
        let result = match embedder.embed_track_from_decoder(
            &mut decoder,
            &phrases,
            u64::from(item.duration_ms),
        ) {
            Ok(out) => out,
            Err(err) => {
                tracing::warn!(track_id = item.track_id, %err, "CLAP track embedding failed");
                continue;
            }
        };

        let dims_u32 = u32::try_from(CLAP_EMBEDDING_DIMS).unwrap_or(512);
        let db_entries: Vec<TrackEmbeddingInput> = result
            .scope_vectors_f16_le
            .iter()
            .map(|(scope, bytes)| TrackEmbeddingInput {
                scope: *scope,
                dims: dims_u32,
                quant: EmbeddingQuant::F16,
                vector: bytes.clone(),
                norm_scale: 1.0,
            })
            .collect();

        if let Err(err) = db.upsert_track_embeddings(item.track_id, CLAP_MODEL_ID, db_entries) {
            tracing::warn!(track_id = item.track_id, %err, "failed to persist CLAP embeddings");
            continue;
        }

        if let Ok(mut guard) = embedding_index.write() {
            for (scope, vec_f32) in &result.scope_vectors_f32 {
                if guard.scope(*scope).is_none() {
                    let _ = guard.insert_scope(EmbeddingIndex::empty(
                        CLAP_MODEL_ID,
                        *scope,
                        CLAP_EMBEDDING_DIMS,
                    ));
                }
                if let Some(scope_idx) = guard.scope_mut(*scope) {
                    let _ = scope_idx.upsert_vector(item.track_id, item.track_uuid, vec_f32);
                }
            }
        }
        embedded_so_far = current_embedded_count(embedding_index);
    }

    emit_progress(EmbeddingProgressEventDto {
        status: EmbeddingRunStatusDto::Completed,
        model_id: CLAP_MODEL_ID.to_owned(),
        embedded_tracks: embedded_so_far,
        total_tracks,
        current_track_title: None,
        priority_playlist_id,
        message: Some("Stage-2 CLAP embedding backfill complete".to_owned()),
    });
}

fn current_embedded_count(
    embedding_index: &std::sync::RwLock<opendj_db::MultiScopeEmbeddingIndex>,
) -> u32 {
    embedding_index
        .read()
        .ok()
        .and_then(|idx| {
            idx.scope(EmbeddingScope::Track)
                .map(|s| usize_to_u32(s.len()))
        })
        .unwrap_or(0)
}

fn parse_track_uuid(raw: &str, field: &str) -> Result<TrackId> {
    TrackId::from_str(raw.trim()).map_err(|err| {
        BackendError::InvalidArgument(format!("invalid {field} UUID '{raw}': {err}"))
    })
}

fn resolve_catalog_track<'a>(
    db: &LibraryDb,
    catalog: &'a PlannerCatalog,
    track_id: Option<i64>,
    track_uuid: Option<&str>,
    label: &str,
) -> Result<&'a CatalogTrack> {
    if let Some(raw_uuid) = track_uuid.map(str::trim).filter(|s| !s.is_empty()) {
        let uuid = parse_track_uuid(raw_uuid, &format!("{label}_uuid"))?;
        return catalog.get_by_uuid(uuid).ok_or_else(|| {
            BackendError::NotFound(format!(
                "{label} {uuid} not found in analyzed planner catalog"
            ))
        });
    }
    if let Some(id) = track_id {
        if let Some(found) = catalog.tracks().iter().find(|t| t.track_id == Some(id)) {
            return Ok(found);
        }
        if let Some(rec) = db.get_track_by_id(id)?
            && let Some(found) = catalog.get_by_uuid(rec.metadata.id)
        {
            return Ok(found);
        }
        return Err(BackendError::NotFound(format!(
            "{label} track_id {id} not found in analyzed planner catalog"
        )));
    }
    Err(BackendError::InvalidArgument(format!(
        "must specify either {label}_id or {label}_uuid"
    )))
}

fn length_target_from_record(rec: &SetPlanRecord) -> SetLengthTarget {
    if let Some(secs) = rec.target_duration_sec {
        SetLengthTarget::DurationMinutes((secs / 60).max(1))
    } else if let Some(count) = rec.target_track_count {
        SetLengthTarget::TrackCount(count.max(1))
    } else {
        SetLengthTarget::DurationMinutes(60)
    }
}

fn synthesize_empty_plan(rec: &SetPlanRecord) -> SetPlan {
    let style = resolve_style_profile(Some(&rec.style_profile_id))
        .unwrap_or_else(|_| StyleProfile::house_marathon());
    let length_target = length_target_from_record(rec);
    let arc = ArcSpec::dynamic_for_style(&rec.title, &rec.prompt, &style, length_target);
    let id = Uuid::parse_str(&rec.id).unwrap_or_else(|_| Uuid::new_v4());
    SetPlan {
        id,
        title: rec.title.clone(),
        prompt: rec.prompt.clone(),
        style_profile_id: rec.style_profile_id.clone(),
        arc,
        slots: Vec::new(),
        transitions: Vec::new(),
        total_duration_sec: 0,
        lint_errors: 0,
        lint_warnings: 0,
    }
}

#[allow(clippy::too_many_lines)]
fn hydrate_set_plan_detail(
    db: &LibraryDb,
    header: &SetPlanRecord,
    plan: &SetPlan,
    revisions: &[SetPlanRevisionRecord],
    messages: &[SetPlanMessageRecord],
) -> Result<SetPlanDetailDto> {
    let uuids: Vec<TrackId> = plan.slots.iter().map(|s| s.track_uuid).collect();
    let uuid_to_id = db.resolve_track_ids_by_uuid(&uuids)?;

    let mut track_meta: HashMap<
        TrackId,
        (i64, TrackRecord, Option<opendj_core::TrackMirFeatures>),
    > = HashMap::with_capacity(uuids.len());
    for (&uuid, &tid) in &uuid_to_id {
        if let Some(rec) = db.get_track_by_id(tid)? {
            let mir = db.get_track_mir(tid).ok().flatten();
            track_meta.insert(uuid, (tid, rec, mir));
        }
    }

    let mut slots_dto = Vec::with_capacity(plan.slots.len());
    for slot in &plan.slots {
        let meta = track_meta.get(&slot.track_uuid);
        let (
            track_id,
            title,
            artist,
            genre,
            original_bpm,
            key_camelot,
            duration_ms,
            energy_overall,
            vocal_class,
            subgenre_primary,
        ) = match meta {
            Some((tid, rec, mir_opt)) => (
                Some(*tid),
                rec.metadata.title.clone(),
                rec.metadata.artist.clone(),
                rec.metadata.genre.clone(),
                rec.metadata.bpm(),
                rec.metadata
                    .key
                    .map(|k| k.format(KeyNotation::Camelot).to_owned()),
                rec.metadata.duration_ms,
                mir_opt.as_ref().map_or(50, |m| m.energy_overall),
                mir_opt
                    .as_ref()
                    .map_or(VocalClassDto::Instrumental, |m| m.vocal_class.into()),
                mir_opt.as_ref().and_then(|m| m.subgenre_primary.clone()),
            ),
            None => (
                None,
                "Missing Track".to_owned(),
                "Unknown Artist".to_owned(),
                None,
                Some(f64::from(slot.target_bpm)),
                None,
                slot.estimated_play_sec.saturating_mul(1_000),
                50,
                VocalClassDto::Instrumental,
                None,
            ),
        };

        slots_dto.push(SetSlotDto {
            slot_index: slot.slot_index,
            track_id,
            track_uuid: slot.track_uuid.to_string(),
            title,
            artist,
            genre,
            subgenre_primary,
            original_bpm,
            key_camelot,
            energy_overall,
            vocal_class,
            duration_ms,
            act_index: slot.act_index,
            pinned: slot.pinned,
            target_bpm: slot.target_bpm,
            key_lock: slot.key_lock,
            effective_camelot: slot.effective_camelot.clone(),
            entry_bar: slot.entry_bar,
            exit_bar: slot.exit_bar,
            estimated_play_sec: slot.estimated_play_sec,
            notes: slot.notes.clone(),
        });
    }

    let mut transitions_dto = Vec::with_capacity(plan.transitions.len());
    for tr in &plan.transitions {
        let from_slot = plan.slots.get(tr.from_slot as usize);
        let to_slot = plan.slots.get(tr.to_slot as usize);
        let from_uuid = from_slot.map(|s| s.track_uuid);
        let to_uuid = to_slot.map(|s| s.track_uuid);
        let target_bpm = to_slot.map_or(124.0, |s| f64::from(s.target_bpm));
        let key_lock_b = to_slot.is_none_or(|s| s.key_lock);

        let recipe_dto = match compile_transition_recipe(&tr.recipe) {
            Ok(compiled) => planner_recipe_to_dto(
                &tr.recipe,
                &compiled,
                key_lock_b,
                target_bpm,
                None,
                Some(tr.rationale.clone()),
            ),
            Err(_) => crate::dto::TransitionRecipeDto {
                archetype: tr.recipe.archetype.into(),
                transition_mode: tr.recipe.mode.into(),
                mix_out_bar_a: tr.recipe.outgoing_start_bar,
                mix_in_bar_b: tr.recipe.incoming_start_bar,
                blend_bars: tr.recipe.overlap_bars,
                bass_swap_offset_bars: tr.recipe.swap_at_bar,
                key_lock_b,
                target_bpm,
                bpm_glide_bars: tr
                    .recipe
                    .bpm_glide
                    .as_ref()
                    .map_or(0, |g| (g.duration_beats / 4).max(1)),
                outro_loop_a_bars: tr
                    .recipe
                    .outro_loop
                    .as_ref()
                    .map(|l| (l.length_beats / 4).max(1)),
                eq_mid_scoop_b_db: 0.0,
                filter_sweep_a: 0.0,
                filter_sweep_b: 0.0,
                overrides: Vec::new(),
                label: None,
                rationale: Some(tr.rationale.clone()),
            },
        };

        let diagnostics = tr
            .lint_report
            .diagnostics
            .iter()
            .cloned()
            .map(|d| lint_diag_to_dto(d, &tr.recipe, &recipe_dto))
            .collect();

        transitions_dto.push(PlannedTransitionDto {
            from_slot: tr.from_slot,
            to_slot: tr.to_slot,
            from_track_id: from_uuid.and_then(|u| uuid_to_id.get(&u).copied()),
            from_track_uuid: from_uuid.map_or_else(String::new, |u| u.to_string()),
            to_track_id: to_uuid.and_then(|u| uuid_to_id.get(&u).copied()),
            to_track_uuid: to_uuid.map_or_else(String::new, |u| u.to_string()),
            recipe: recipe_dto,
            lint_errors: tr.lint_report.error_count,
            lint_warnings: tr.lint_report.warning_count,
            lint_infos: tr.lint_report.info_count,
            diagnostics,
            compat_score: tr.compat_score,
            rationale: tr.rationale.clone(),
        });
    }

    let revisions_dto = revisions
        .iter()
        .map(|r| SetPlanRevisionSummaryDto {
            revision_num: r.revision_num,
            parent_revision: r.parent_revision,
            author: r.author.into(),
            summary: r.summary.clone(),
            lint_errors: r.lint_errors,
            lint_warnings: r.lint_warnings,
            has_patch: r.patch_json.is_some(),
            has_inverse_patch: r.inverse_patch_json.is_some(),
            created_at: r.created_at,
        })
        .collect();

    let messages_dto = messages
        .iter()
        .map(|m| SetPlanMessageDto {
            id: m.id,
            plan_id: m.plan_id.clone(),
            turn_id: m.turn_id.clone(),
            role: m.role.into(),
            content_json: m.content_json.clone(),
            text_preview: extract_message_preview(&m.content_json),
            has_thought_signature: m.provider_metadata_json.as_deref().is_some_and(|meta| {
                meta.contains("thought_signature") || meta.contains("thoughtSignature")
            }),
            created_at: m.created_at,
        })
        .collect();

    Ok(SetPlanDetailDto {
        id: header.id.clone(),
        title: plan.title.clone(),
        prompt: plan.prompt.clone(),
        style_profile_id: plan.style_profile_id.clone(),
        length_target: SetLengthTargetDto::from(plan.arc.length_target),
        active_revision: header.active_revision,
        acts: plan
            .arc
            .acts
            .iter()
            .cloned()
            .map(ArcActSpecDto::from)
            .collect(),
        slots: slots_dto,
        transitions: transitions_dto,
        total_duration_sec: plan.total_duration_sec,
        lint_errors: plan.lint_errors,
        lint_warnings: plan.lint_warnings,
        artist_cooldown_slots: plan.arc.artist_cooldown_slots,
        allow_key_lock_off: plan.arc.allow_key_lock_off,
        max_bpm_drift_pct: plan.arc.max_bpm_drift_pct,
        revisions: revisions_dto,
        messages: messages_dto,
        created_at: header.created_at,
        updated_at: header.updated_at,
    })
}

fn hydrate_working_plan(
    db: &LibraryDb,
    plan_id: Option<&str>,
    plan: &SetPlan,
) -> Result<SetPlanDetailDto> {
    if let Some(pid) = plan_id
        && let Some(with_rev) = db.get_set_plan(pid)?
    {
        let revisions = db.list_set_plan_revisions(pid)?;
        let messages = db.list_set_plan_messages(pid)?;
        return hydrate_set_plan_detail(db, &with_rev.plan, plan, &revisions, &messages);
    }

    let synthetic_header = SetPlanRecord {
        id: plan.id.to_string(),
        title: plan.title.clone(),
        prompt: plan.prompt.clone(),
        style_profile_id: plan.style_profile_id.clone(),
        target_duration_sec: plan.arc.length_target.target_duration_sec(),
        target_track_count: plan.arc.length_target.target_track_count(),
        active_revision: 0,
        created_at: 0,
        updated_at: 0,
    };
    hydrate_set_plan_detail(db, &synthetic_header, plan, &[], &[])
}

fn hydrate_pending_proposal(
    db: &LibraryDb,
    plan_id: Option<&str>,
    proposal: &PendingSetProposal,
) -> Result<PendingSetProposalDto> {
    let mut patch_ops_json = Vec::with_capacity(proposal.patch.0.len());
    for op in &proposal.patch.0 {
        let op_str = serde_json::to_string(op)
            .map_err(|e| BackendError::Internal(format!("serialize patch op failed: {e}")))?;
        patch_ops_json.push(op_str);
    }

    let resulting_plan = hydrate_working_plan(db, plan_id, &proposal.resulting_plan)?;

    Ok(PendingSetProposalDto {
        proposal_id: proposal.proposal_id.to_string(),
        summary: proposal.summary.clone(),
        patch_ops_json,
        op_descriptions: proposal.op_descriptions.clone(),
        resulting_plan,
        lint_errors_before: proposal.lint_errors_before,
        lint_errors_after: proposal.lint_errors_after,
        auto_repairs_applied: proposal.auto_repairs_applied.clone(),
    })
}

#[allow(clippy::too_many_lines)]
fn agent_stream_event_to_dto(
    db: &LibraryDb,
    plan_id: Option<&str>,
    event: AgentStreamEvent,
) -> Option<SetIdeAgentEventDto> {
    match event {
        AgentStreamEvent::TurnStarted {
            trace_id,
            turn_id,
            plan_id: ev_plan_id,
            provider,
            model,
        } => Some(SetIdeAgentEventDto::TurnStarted {
            trace_id,
            turn_id,
            plan_id: ev_plan_id,
            provider: provider.into(),
            model,
        }),
        AgentStreamEvent::ReasoningDelta {
            trace_id,
            turn,
            delta,
        } => Some(SetIdeAgentEventDto::ReasoningDelta {
            trace_id,
            turn: usize_to_u32(turn),
            delta,
        }),
        AgentStreamEvent::TextDelta {
            trace_id,
            turn,
            delta,
        } => Some(SetIdeAgentEventDto::TextDelta {
            trace_id,
            turn: usize_to_u32(turn),
            delta,
        }),
        AgentStreamEvent::ToolCallStarted {
            trace_id,
            span_id,
            tool_name,
            args_summary,
        } => Some(SetIdeAgentEventDto::ToolCallStarted {
            trace_id,
            span_id,
            tool_name,
            args_summary,
        }),
        AgentStreamEvent::ToolCallFinished {
            trace_id,
            span_id,
            tool_name,
            ok,
            latency_ms,
            output_preview,
        } => Some(SetIdeAgentEventDto::ToolCallFinished {
            trace_id,
            span_id,
            tool_name,
            ok,
            latency_ms,
            output_preview,
        }),
        AgentStreamEvent::SubagentStarted {
            trace_id,
            span_id,
            parent_span_id,
            name,
            model,
        } => Some(SetIdeAgentEventDto::SubagentStarted {
            trace_id,
            span_id,
            parent_span_id,
            name,
            model,
        }),
        AgentStreamEvent::SubagentFinished {
            trace_id,
            span_id,
            parent_span_id,
            name,
            status,
            latency_ms,
        } => Some(SetIdeAgentEventDto::SubagentFinished {
            trace_id,
            span_id,
            parent_span_id,
            name,
            status: status.into(),
            latency_ms,
        }),
        AgentStreamEvent::ClarifyingQuestions { trace_id, batch } => {
            Some(SetIdeAgentEventDto::ClarifyingQuestions {
                trace_id,
                batch: batch.into(),
            })
        }
        AgentStreamEvent::ProposalReady { trace_id, proposal } => {
            match hydrate_pending_proposal(db, plan_id, &proposal) {
                Ok(dto) => Some(SetIdeAgentEventDto::ProposalReady {
                    trace_id,
                    proposal: Box::new(dto),
                }),
                Err(err) => {
                    tracing::warn!(%err, "failed to hydrate ProposalReady stream event");
                    None
                }
            }
        }
        AgentStreamEvent::TurnCompleted {
            trace_id,
            turn_id,
            final_text,
            input_tokens,
            output_tokens,
            cached_tokens,
            latency_ms,
        } => Some(SetIdeAgentEventDto::TurnCompleted {
            trace_id,
            turn_id,
            final_text,
            input_tokens,
            output_tokens,
            cached_tokens,
            latency_ms,
        }),
        AgentStreamEvent::TurnCancelled {
            trace_id,
            turn_id,
            latency_ms,
        } => Some(SetIdeAgentEventDto::TurnCancelled {
            trace_id,
            turn_id,
            latency_ms,
        }),
        AgentStreamEvent::TurnFailed {
            trace_id,
            turn_id,
            error,
            latency_ms,
        } => Some(SetIdeAgentEventDto::TurnFailed {
            trace_id,
            turn_id,
            error,
            latency_ms,
        }),
    }
}

fn extract_message_preview(content_json: &str) -> String {
    let Ok(val) = serde_json::from_str::<Value>(content_json) else {
        return truncate_preview(content_json, 200);
    };
    let mut parts = Vec::new();
    collect_text_fields(&val, &mut parts);
    if parts.is_empty() {
        truncate_preview(content_json, 200)
    } else {
        truncate_preview(&parts.join(" "), 240)
    }
}

fn collect_text_fields(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::Object(map) => {
            if let Some(text) = map.get("text").and_then(Value::as_str)
                && !text.trim().is_empty()
            {
                out.push(text.trim().to_owned());
            }
            for (k, v) in map {
                if k != "text" {
                    collect_text_fields(v, out);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_text_fields(item, out);
            }
        }
        _ => {}
    }
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}...")
    } else {
        collected
    }
}

// Keep unused-import-free verification of error type mapping.
const _: fn(AiError) -> BackendError = BackendError::Ai;
const _: fn(&NoopLogAuditionCallback) -> &dyn fmt::Debug = |cb| cb;

// ============================================================================
// Tauri v2 IPC Commands (zero-drift tauri-specta)
// ============================================================================

/// Returns all 6 built-in `opendj-planner` [`StyleProfileSummaryDto`] entries.
///
/// # Errors
/// Never fails in practice; returns `Result` for uniform Tauri command ergonomics.
#[tauri::command]
#[specta::specta]
pub fn list_style_profiles() -> std::result::Result<Vec<StyleProfileSummaryDto>, String> {
    Ok(list_style_profiles_service())
}

/// Lists all persisted Set IDE plans ordered by most recently updated first.
///
/// # Errors
/// Returns an error string if querying SQLite fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn list_set_plans(
    state: State<'_, AppState>,
) -> std::result::Result<Vec<SetPlanSummaryDto>, String> {
    list_set_plans_service(&state).map_err(String::from)
}

/// Loads full hydrated Set IDE plan detail (slots, transitions, revisions, and messages).
///
/// # Errors
/// Returns an error string if `plan_id` does not exist or loading fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn get_set_plan_detail(
    state: State<'_, AppState>,
    plan_id: String,
) -> std::result::Result<SetPlanDetailDto, String> {
    get_set_plan_detail_service(&state, &plan_id).map_err(String::from)
}

/// Creates a new Set IDE plan with an initial validated [`ArcSpec`] revision.
///
/// # Errors
/// Returns an error string if inputs are invalid or persistence fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn create_set_plan(
    state: State<'_, AppState>,
    request: CreateSetPlanRequest,
) -> std::result::Result<SetPlanDetailDto, String> {
    create_set_plan_service(&state, &request).map_err(String::from)
}

/// Deletes a Set IDE plan and all cascaded revisions, track references, and chat messages.
///
/// # Errors
/// Returns an error string if deletion fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn delete_set_plan(
    state: State<'_, AppState>,
    plan_id: String,
) -> std::result::Result<bool, String> {
    delete_set_plan_service(&state, &plan_id).map_err(String::from)
}

/// Runs the deterministic Rayon Beam/DP set-arc solver (`opendj_planner::solve_set_arc`) backed
/// by live Stage-2 CLAP embeddings and commits a new solver revision in SQLite.
///
/// # Errors
/// Returns an error string if the plan is missing, catalog is empty, or solving fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn solve_set_arc_plan(
    state: State<'_, AppState>,
    request: SolveSetArcRequest,
) -> std::result::Result<SetPlanDetailDto, String> {
    solve_set_arc_plan_service(&state, &request).map_err(String::from)
}

/// Runs one conversational Set IDE AI agent turn (`rig-core` + `OpenDjTraceHook` -> SQLite `V3`
/// traces), emitting live [`SetIdeAgentEventDto`] stream events and storing any reviewable diff
/// proposal for Accept / Cherry-Pick.
///
/// # Errors
/// Returns an error string if the turn is cancelled, API key is missing, or execution fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub async fn run_set_ide_turn(
    app: AppHandle,
    state: State<'_, AppState>,
    request: RunSetIdeTurnRequest,
) -> std::result::Result<RunSetIdeTurnResultDto, String> {
    let app_for_emit = app.clone();
    run_set_ide_turn_service(&state, &request, move |ev| {
        let _ = ev.emit(&app_for_emit);
    })
    .await
    .map_err(String::from)
}

/// Cancels an active Set IDE agent turn (or all running turns when `turn_id` is omitted) in
/// `<50 ms`.
///
/// # Errors
/// Returns an error string if the cancellation registry lock fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn cancel_set_ide_turn(
    state: State<'_, AppState>,
    request: CancelSetIdeTurnRequest,
) -> std::result::Result<bool, String> {
    cancel_set_ide_turn_service(&state, &request).map_err(String::from)
}

/// Accepts an entire pending Set IDE agent proposal or cherry-picks specific RFC 6902 operations,
/// enforcing pinned-slot immutability and persisting a new revision with exact `inverse_patch`.
///
/// # Errors
/// Returns an error string if the proposal is missing, touches a pinned slot, or commit fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn apply_set_proposal(
    state: State<'_, AppState>,
    request: ApplySetProposalRequest,
) -> std::result::Result<SetPlanDetailDto, String> {
    apply_set_proposal_service(&state, &request).map_err(String::from)
}

/// Reverts a Set IDE plan's active revision to a historical revision number.
///
/// # Errors
/// Returns an error string if the plan or revision does not exist.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn revert_set_plan_revision(
    state: State<'_, AppState>,
    request: RevertSetRevisionRequest,
) -> std::result::Result<SetPlanDetailDto, String> {
    revert_set_plan_revision_service(&state, &request).map_err(String::from)
}

/// Pins or unpins a 0-indexed slot in a Set IDE plan so agent patches cannot mutate pinned tracks.
///
/// # Errors
/// Returns an error string if the plan is missing or `slot_index` is out of range.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn toggle_set_slot_pin(
    state: State<'_, AppState>,
    request: ToggleSetSlotPinRequest,
) -> std::result::Result<SetPlanDetailDto, String> {
    toggle_set_slot_pin_service(&state, &request).map_err(String::from)
}

/// Runs the instant `<20 ms` 5-lane Vibe-Pivot next-track explorer backed by Dual-Mode BPM/Key
/// scoring and live `MultiScopeEmbeddingIndex` `outro(A) <-> intro(B)` cosine vectors.
///
/// # Errors
/// Returns an error string if the reference track is missing or scoring fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn propose_vibe_pivot(
    state: State<'_, AppState>,
    request: PivotExploreRequest,
) -> std::result::Result<PivotProposalsDto, String> {
    propose_vibe_pivot_service(&state, &request).map_err(String::from)
}

/// Runs the `1..=3`-hop A* + Yen's k-shortest bridge pathfinder between two library tracks.
///
/// # Errors
/// Returns an error string if either track is missing or inputs are invalid.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn find_set_bridges(
    state: State<'_, AppState>,
    request: FindBridgeRequest,
) -> std::result::Result<BridgePathsDto, String> {
    find_set_bridges_service(&state, &request).map_err(String::from)
}

/// Loads a planned set transition's outgoing and incoming tracks onto Decks A & B and stages the
/// Phase-1 Audition Blend sandbox.
///
/// # Errors
/// Returns an error string if the transition or tracks are missing or audio staging fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn stage_set_transition_audition(
    state: State<'_, AppState>,
    request: StageSetTransitionAuditionRequest,
) -> std::result::Result<AuditionSessionDto, String> {
    stage_set_transition_audition_service(&state, &request).map_err(String::from)
}

/// Returns non-secret AI settings and configured provider status (NEVER exposes raw API keys).
///
/// # Errors
/// Returns an error string if reading settings or Keychain presence fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn get_ai_settings(
    state: State<'_, AppState>,
) -> std::result::Result<AiSettingsStatusDto, String> {
    get_ai_settings_service(&state).map_err(String::from)
}

/// Persists non-secret AI settings and optionally saves a write-only API key in Keychain.
///
/// # Errors
/// Returns an error string if validation, Keychain storage, or config persistence fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn update_ai_settings(
    state: State<'_, AppState>,
    request: UpdateAiSettingsRequest,
) -> std::result::Result<AiSettingsStatusDto, String> {
    update_ai_settings_service(&state, &request).map_err(String::from)
}

/// Removes a stored provider API key from the OS Keychain / `SecretStore`.
///
/// # Errors
/// Returns an error string if Keychain deletion fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn delete_ai_api_key(
    state: State<'_, AppState>,
    provider: AiProviderKindDto,
) -> std::result::Result<AiSettingsStatusDto, String> {
    delete_ai_api_key_service(&state, provider).map_err(String::from)
}

/// Returns Stage-2 `LAION-CLAP` embedding model installation and background extraction status.
///
/// # Errors
/// Returns an error string if querying SQLite fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn get_embedding_status(
    state: State<'_, AppState>,
) -> std::result::Result<EmbeddingStatusDto, String> {
    get_embedding_status_service(&state).map_err(String::from)
}

/// Triggers background crate-prioritized Stage-2 `LAION-CLAP` embedding backfill, degrading
/// gracefully when model weights are not installed on disk.
///
/// # Errors
/// Returns an error string if querying SQLite or spawning the background worker fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn trigger_embedding_backfill(
    app: AppHandle,
    state: State<'_, AppState>,
    priority_playlist_id: Option<i64>,
) -> std::result::Result<EmbeddingStatusDto, String> {
    let app_for_emit = app.clone();
    trigger_embedding_backfill_service(&state, priority_playlist_id, move |ev| {
        let _ = ev.emit(&app_for_emit);
    })
    .map_err(String::from)
}
