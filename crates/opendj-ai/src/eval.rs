//! JSONL evaluation case exporter, deterministic Rust acoustic grader (`opendj-planner`),
//! [`MusicalityJudge`] rubric (`OfflineHeuristicJudge` + live LLM judge adapter), cassette
//! fixtures for zero-network regression replay, and versioned [`EvalScorecard`] runner.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use opendj_core::{
    AiProviderKind, AiTraceSource, FunctionalRole, MusicalKey, PhraseLabel, TrackId, TrackPhrase,
    VocalClass, energy_100_to_1_10,
};
use opendj_db::{AiTraceFeedbackRecord, AiTraceSpanRecord, AiTraceSummary, LibraryDb};
use opendj_planner::{
    ArcSpec, BakeItemStatus, CatalogTrack, CueTimingContext, HardwareTargetProfile, LintCode,
    LintSeverity, NoopSemanticScorer, PinnedSlotSpec, PlannerCatalog, SetLengthTarget, SetPlan,
    SolverConfig, StyleProfile, TrackBakeInput, TransitionLintInput, compile_transition_recipe,
    evaluate_dual_mode, lint_transition, preview_bake_cues, propose_transition_cues,
    resolve_style_profile, solve_set_arc,
};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::backend::{LlmBackend, MockScriptedTurn, MockToolCall, ScriptedMockBackend};
use crate::config::AiRuntimeConfig;
use crate::error::{AiError, Result};
use crate::orchestrator::{SetIdeOrchestrator, SetIdeTurnRequest, extract_json_object};
use crate::secrets::SecretRedactor;
use crate::telemetry::now_unix_secs;
use crate::tools::{derive_pitch_mode, load_catalog_from_db};

/// Current JSON schema version for [`EvalCaseRecord`] and [`EvalScorecard`].
pub const EVAL_SCHEMA_VERSION: u32 = 1;

/// Maximum anonymized catalog tracks embedded in a single exported JSONL eval case.
const MAX_EXPORTED_CATALOG_FIXTURE: usize = 40;

// =============================================================================
// CassetteFixture (Zero-Network Regression Replay)
// =============================================================================

/// Serializable cassette recording scripted root and subagent turns for zero-network CI replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CassetteFixture {
    /// Human-readable cassette name.
    pub name: String,
    /// Simulated provider kind.
    #[serde(default)]
    pub provider: AiProviderKind,
    /// Primary model recorded in this cassette.
    pub primary_model: String,
    /// Fast subagent model recorded in this cassette.
    pub fast_model: String,
    /// Ordered scripted turns served to the root agent.
    pub root_turns: Vec<MockScriptedTurn>,
    /// Optional per-subagent scripted turn queues (keyed by owner, e.g., `"critic:pacing"`).
    #[serde(default)]
    pub subagent_turns: HashMap<String, Vec<MockScriptedTurn>>,
}

impl CassetteFixture {
    /// Builds a live [`ScriptedMockBackend`] from this cassette fixture.
    #[must_use]
    pub fn to_mock_backend(&self) -> ScriptedMockBackend {
        let backend = ScriptedMockBackend::new(self.root_turns.clone())
            .with_provider(self.provider)
            .with_models(self.primary_model.clone(), self.fast_model.clone());
        for (owner, turns) in &self.subagent_turns {
            backend.set_owner_turns(owner.clone(), turns.clone());
        }
        backend
    }

    /// Saves this cassette to `path` as pretty-printed JSON.
    ///
    /// # Errors
    /// Returns [`AiError::Eval`] or [`AiError::Serialization`] on I/O or encode failure.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path.as_ref(), json)
            .map_err(|err| AiError::Eval(format!("failed to write cassette: {err}")))?;
        Ok(())
    }

    /// Loads a [`CassetteFixture`] from a JSON file at `path`.
    ///
    /// # Errors
    /// Returns [`AiError::Eval`] or [`AiError::Serialization`] on I/O or decode failure.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .map_err(|err| AiError::Eval(format!("failed to read cassette: {err}")))?;
        Ok(serde_json::from_str(&raw)?)
    }
}

// =============================================================================
// 1-Click Trace -> JSONL Eval Case Exporter
// =============================================================================

/// Self-contained JSONL eval case exported from a persisted SQLite `V3` AI trace, bundling
/// redacted trace metadata, spans, `👍/👎` triage feedback, anonymized catalog fixture subset,
/// active [`StyleProfile`], prompt, and optional resulting [`SetPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalCaseRecord {
    /// Schema version (`1`).
    pub schema_version: u32,
    /// Stable eval case identifier (defaults to `trace.trace_id`).
    pub case_id: String,
    /// Unix timestamp (seconds) when exported.
    pub exported_at: i64,
    /// Redacted DJ prompt.
    pub prompt: String,
    /// Active [`StyleProfile`] resolved for the trace/plan.
    pub style_profile: StyleProfile,
    /// Optional target duration in minutes.
    #[serde(default)]
    pub target_duration_min: Option<u32>,
    /// Artist cooldown slots expected during grading.
    pub artist_cooldown_slots: u32,
    /// Pinned slots expected to remain untouched.
    #[serde(default)]
    pub expected_pinned_slots: Vec<PinnedSlotSpec>,
    /// Redacted top-level trace summary.
    pub trace: AiTraceSummary,
    /// Redacted chronologically ordered child spans.
    pub spans: Vec<AiTraceSpanRecord>,
    /// Redacted user `👍/👎` feedback triage entries.
    pub feedback: Vec<AiTraceFeedbackRecord>,
    /// Anonymized [`CatalogTrack`] fixture subset (zero filesystem paths or secrets).
    pub catalog_fixture: Vec<CatalogTrack>,
    /// Optional snapshot of the active [`SetPlan`] associated with the trace.
    #[serde(default)]
    pub plan: Option<SetPlan>,
    /// Optional replay cassette fixture.
    #[serde(default)]
    pub cassette: Option<CassetteFixture>,
}

/// Exports a persisted `ai_traces` row (plus spans, `ai_trace_feedback`, active `StyleProfile`,
/// plan snapshot, and anonymized catalog subset) into a redacted [`EvalCaseRecord`].
///
/// # Errors
/// Returns [`AiError::Eval`] if `trace_id` does not exist, or [`AiError::Db`] on SQLite failure.
pub fn export_trace_as_eval_case(
    db: &LibraryDb,
    trace_id: &str,
    redactor: &SecretRedactor,
    custom_profiles: &[StyleProfile],
) -> Result<EvalCaseRecord> {
    let Some(detail) = db.get_ai_trace_detail(trace_id)? else {
        return Err(AiError::Eval(format!("AI trace '{trace_id}' not found")));
    };

    let mut plan_opt: Option<SetPlan> = None;
    let mut style_id = "house_marathon".to_owned();
    let mut target_duration_min = None;
    let mut artist_cooldown_slots = 4_u32;
    let mut expected_pinned_slots = Vec::new();
    let mut prompt = detail.trace.prompt_summary.clone();

    if let Some(ref plan_id) = detail.trace.plan_id
        && let Some(with_rev) = db.get_set_plan(plan_id)?
    {
        style_id.clone_from(&with_rev.plan.style_profile_id);
        if !with_rev.plan.prompt.trim().is_empty() {
            prompt.clone_from(&with_rev.plan.prompt);
        }
        target_duration_min = with_rev.plan.target_duration_sec.map(|s| (s / 60).max(1));
        if let Some(rev) = with_rev.active_revision
            && let Ok(parsed_plan) = SetPlan::from_json(&rev.plan_json)
        {
            artist_cooldown_slots = parsed_plan.arc.artist_cooldown_slots;
            expected_pinned_slots = parsed_plan
                .slots
                .iter()
                .filter(|s| s.pinned)
                .map(|s| PinnedSlotSpec {
                    slot_index: s.slot_index,
                    track_uuid: s.track_uuid,
                })
                .collect();
            if let SetLengthTarget::DurationMinutes(mins) = parsed_plan.arc.length_target {
                target_duration_min = Some(mins);
            }
            plan_opt = Some(parsed_plan);
        }
    }

    let style_profile = resolve_style_profile(&style_id, custom_profiles)
        .unwrap_or_else(|_| StyleProfile::house_marathon());

    // Build an anonymized catalog fixture subset prioritizing tracks referenced in the plan.
    let full_catalog = load_catalog_from_db(db)?;
    let catalog_fixture = build_anonymized_catalog_subset(
        full_catalog.tracks(),
        plan_opt.as_ref(),
        MAX_EXPORTED_CATALOG_FIXTURE,
        redactor,
    );

    let redacted_trace = redact_trace_summary(detail.trace, redactor);
    let redacted_spans: Vec<AiTraceSpanRecord> = detail
        .spans
        .into_iter()
        .map(|s| redact_trace_span(s, redactor))
        .collect();
    let redacted_feedback: Vec<AiTraceFeedbackRecord> = detail
        .feedback
        .into_iter()
        .map(|mut f| {
            f.note = redactor.redact_str(&f.note);
            f
        })
        .collect();

    Ok(EvalCaseRecord {
        schema_version: EVAL_SCHEMA_VERSION,
        case_id: redacted_trace.trace_id.clone(),
        exported_at: now_unix_secs(),
        prompt: redactor.redact_str(&prompt),
        style_profile,
        target_duration_min,
        artist_cooldown_slots,
        expected_pinned_slots,
        trace: redacted_trace,
        spans: redacted_spans,
        feedback: redacted_feedback,
        catalog_fixture,
        plan: plan_opt,
        cassette: None,
    })
}

/// Serializes an [`EvalCaseRecord`] into a single compact JSONL line (redacting any stray secret
/// patterns via `redactor` as a final safety gate).
///
/// # Errors
/// Returns [`AiError::Serialization`] if serialization fails.
pub fn export_eval_case_jsonl(
    record: &EvalCaseRecord,
    redactor: &SecretRedactor,
) -> Result<String> {
    let val = serde_json::to_value(record)?;
    let scrubbed = redactor.redact_json(&val);
    let line = serde_json::to_string(&scrubbed)?;
    Ok(line.replace(['\r', '\n'], " "))
}

/// Parses one JSONL line back into an [`EvalCaseRecord`].
///
/// # Errors
/// Returns [`AiError::Serialization`] on invalid JSON.
pub fn parse_eval_case_jsonl(line: &str) -> Result<EvalCaseRecord> {
    Ok(serde_json::from_str(line.trim())?)
}

fn redact_trace_summary(mut t: AiTraceSummary, redactor: &SecretRedactor) -> AiTraceSummary {
    t.prompt_summary = redactor.redact_str(&t.prompt_summary);
    t.error_message = t.error_message.as_deref().map(|e| redactor.redact_str(e));
    t
}

fn redact_trace_span(mut s: AiTraceSpanRecord, redactor: &SecretRedactor) -> AiTraceSpanRecord {
    s.attributes_json = redactor.redact_json_str(&s.attributes_json);
    s.input_json = s
        .input_json
        .as_deref()
        .map(|raw| redactor.redact_json_str(raw));
    s.output_json = s
        .output_json
        .as_deref()
        .map(|raw| redactor.redact_json_str(raw));
    s
}

fn build_anonymized_catalog_subset(
    tracks: &[CatalogTrack],
    plan: Option<&SetPlan>,
    limit: usize,
    redactor: &SecretRedactor,
) -> Vec<CatalogTrack> {
    let mut selected = Vec::new();
    let mut seen: HashSet<TrackId> = HashSet::new();

    if let Some(p) = plan {
        for slot in &p.slots {
            if selected.len() >= limit {
                break;
            }
            if seen.insert(slot.track_uuid)
                && let Some(track) = tracks.iter().find(|t| t.track_uuid == slot.track_uuid)
            {
                selected.push(anonymize_catalog_track(track, selected.len(), redactor));
            }
        }
    }

    for track in tracks {
        if selected.len() >= limit {
            break;
        }
        if seen.insert(track.track_uuid) {
            selected.push(anonymize_catalog_track(track, selected.len(), redactor));
        }
    }

    selected
}

fn anonymize_catalog_track(
    track: &CatalogTrack,
    ordinal: usize,
    redactor: &SecretRedactor,
) -> CatalogTrack {
    let mut copy = track.clone();
    // Strip local SQLite row IDs and scrub any accidental secret text in metadata/tags.
    copy.track_id = None;
    copy.title = format!("Track {:03}", ordinal + 1);
    copy.artist = format!("Artist {:02}", (copy.artist_id.max(1)) % 97);
    copy.tags = copy
        .tags
        .into_iter()
        .map(|t| redactor.redact_str(&t))
        .collect();
    copy.subgenre_primary = copy
        .subgenre_primary
        .as_deref()
        .map(|s| redactor.redact_str(s));
    for phrase in &mut copy.phrases {
        phrase.chroma = None;
    }
    copy
}

// =============================================================================
// Deterministic Rust Acoustic Grader (`opendj-planner`)
// =============================================================================

/// Deterministic acoustic and constraint-satisfaction metrics computed by
/// [`grade_set_plan_deterministic`] over `opendj-planner`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeterministicEvalMetrics {
    /// Count of unfixed `E001` vocal clash errors (`0` target).
    pub unfixed_vocal_clashes: u32,
    /// Total blocking lint errors (`E001`–`E005`).
    pub lint_errors: u32,
    /// Total lint warnings (`W006`–`W007`).
    pub lint_warnings: u32,
    /// Total transition edges evaluated.
    pub total_transitions: u32,
    /// Percentage (`0.0..=100.0`) of transitions passing dual-mode harmonic + tempo feasibility.
    pub harmonic_feasibility_pct: f32,
    /// Absolute wall-clock error in minutes against `target_duration_min` (`0.0` if no target).
    pub duration_error_min: f32,
    /// Number of artist-cooldown window violations across the set.
    pub artist_cooldown_violations: u32,
    /// `true` if every `expected_pinned_slots` anchor matches exact `slot_index` + `track_uuid` + `pinned`.
    pub pinned_slots_preserved: bool,
    /// `true` if proposed CDJ-3000 cues (`1 Active Loop / 10 Memory / 8 Hot A-H`) pass validation
    /// without hardware slot-cap or pad-range errors.
    pub cdj_bake_valid: bool,
    /// Composite deterministic acoustic quality score in `[0.0, 100.0]`.
    pub score_0_100: f32,
}

/// Deterministically grades a [`SetPlan`] against `catalog` using `opendj-planner` (`lint`,
/// `compat`, `bake`, artist cooldown, duration accuracy, and pinned-slot preservation).
///
/// # Errors
/// Returns [`AiError::Planner`] if `style` cannot be resolved/validated or `plan` is structurally
/// broken.
#[allow(clippy::too_many_lines)]
pub fn grade_set_plan_deterministic(
    plan: &SetPlan,
    catalog: &PlannerCatalog,
    target_duration_min: Option<u32>,
    artist_cooldown: u32,
    expected_pinned_slots: &[PinnedSlotSpec],
) -> Result<DeterministicEvalMetrics> {
    plan.validate()?;
    let style = resolve_style_profile(&plan.style_profile_id, &[])
        .unwrap_or_else(|_| StyleProfile::house_marathon());

    let mut unfixed_vocal_clashes = 0_u32;
    let mut lint_errors = 0_u32;
    let mut lint_warnings = 0_u32;
    let mut feasible_edges = 0_u32;
    let mut total_transitions = 0_u32;

    let mut proposed_by_track: HashMap<TrackId, Vec<opendj_planner::ProposedCue>> = HashMap::new();

    for tr in &plan.transitions {
        total_transitions = total_transitions.saturating_add(1);
        let (Some(from_slot), Some(to_slot)) = (
            plan.slots.get(tr.from_slot as usize),
            plan.slots.get(tr.to_slot as usize),
        ) else {
            lint_errors = lint_errors.saturating_add(1);
            continue;
        };
        let (Some(from_track), Some(to_track)) = (
            catalog.get_by_uuid(from_slot.track_uuid),
            catalog.get_by_uuid(to_slot.track_uuid),
        ) else {
            lint_errors = lint_errors.saturating_add(1);
            continue;
        };

        let dual = evaluate_dual_mode(
            &from_track.as_compat_view(),
            from_slot.target_bpm,
            from_track.key,
            &to_track.as_compat_view(),
            to_slot.target_bpm,
            energy_100_to_1_10(to_track.energy_overall),
            &style.compatibility,
            &style.genre.allowed_modes,
        );
        if dual.best.feasible && dual.best.harmonic_score >= 0.55 {
            feasible_edges = feasible_edges.saturating_add(1);
        }

        match compile_transition_recipe(&tr.recipe) {
            Ok(compiled) => {
                let from_lint = from_track.as_lint_context();
                let to_lint = to_track.as_lint_context();
                let to_pitch_mode =
                    derive_pitch_mode(to_track, to_slot.target_bpm, to_slot.key_lock);

                let diags = lint_transition(
                    &TransitionLintInput {
                        transition: &compiled,
                        from: &from_lint,
                        to: &to_lint,
                        from_eff_bpm: from_slot.target_bpm,
                        from_eff_key: from_track.key,
                        to_target_bpm: to_slot.target_bpm,
                        to_pitch_mode,
                        to_eff_key: dual.best.effective_key.or(to_track.key),
                        is_act_boundary: from_slot.act_index != to_slot.act_index,
                    },
                    &style,
                );
                for diag in &diags {
                    match diag.severity {
                        LintSeverity::Error => {
                            lint_errors = lint_errors.saturating_add(1);
                            if diag.code == LintCode::E001VocalClash {
                                unfixed_vocal_clashes = unfixed_vocal_clashes.saturating_add(1);
                            }
                        }
                        LintSeverity::Warning => {
                            lint_warnings = lint_warnings.saturating_add(1);
                        }
                        LintSeverity::Info | LintSeverity::Off => {}
                    }
                }

                let (out_cues, in_cues) = propose_transition_cues(
                    &compiled,
                    CueTimingContext {
                        bpm: from_track.bpm,
                        beat_grid: None,
                    },
                    CueTimingContext {
                        bpm: to_track.bpm,
                        beat_grid: None,
                    },
                );
                proposed_by_track
                    .entry(from_slot.track_uuid)
                    .or_default()
                    .extend(out_cues);
                proposed_by_track
                    .entry(to_slot.track_uuid)
                    .or_default()
                    .extend(in_cues);
            }
            Err(_) => {
                lint_errors = lint_errors.saturating_add(1);
            }
        }
    }

    let harmonic_feasibility_pct = if total_transitions == 0 {
        100.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        {
            (feasible_edges as f32 / total_transitions as f32) * 100.0
        }
    };

    #[allow(clippy::cast_precision_loss)]
    let actual_duration_min = plan.total_duration_sec as f32 / 60.0;
    #[allow(clippy::cast_precision_loss)]
    let duration_error_min =
        target_duration_min.map_or(0.0, |target| (actual_duration_min - target as f32).abs());

    // Artist cooldown violation check using interned catalog artist_id.
    let mut artist_cooldown_violations = 0_u32;
    let cooldown = artist_cooldown as usize;
    if cooldown > 0 {
        let mut last_seen: HashMap<u32, usize> = HashMap::new();
        for (slot_pos, slot) in plan.slots.iter().enumerate() {
            if let Some(track) = catalog.get_by_uuid(slot.track_uuid)
                && track.artist_id != 0
            {
                if let Some(&prev_pos) = last_seen.get(&track.artist_id)
                    && slot_pos.saturating_sub(prev_pos) <= cooldown
                {
                    artist_cooldown_violations = artist_cooldown_violations.saturating_add(1);
                }
                last_seen.insert(track.artist_id, slot_pos);
            }
        }
    }

    // Pinned-slot preservation check.
    let pinned_slots_preserved = expected_pinned_slots.iter().all(|pin| {
        plan.slots
            .get(pin.slot_index as usize)
            .is_some_and(|slot| slot.track_uuid == pin.track_uuid && slot.pinned)
    });

    // CDJ-3000 cue bake cap validation.
    let empty_existing: Vec<opendj_core::Cue> = Vec::new();
    let inputs: Vec<TrackBakeInput<'_>> = proposed_by_track
        .iter()
        .map(|(&track_id, proposed)| TrackBakeInput {
            track_id,
            existing_cues: empty_existing.as_slice(),
            proposed_cues: proposed.as_slice(),
        })
        .collect();
    let bake_report = preview_bake_cues(&inputs, HardwareTargetProfile::Cdj3000);
    let cdj_bake_valid = bake_report.tracks.iter().all(|track| {
        track.items.iter().all(|item| {
            !matches!(
                item.status,
                BakeItemStatus::SlotCapExceeded { .. } | BakeItemStatus::CdjPadOutOfRange { .. }
            )
        })
    });

    // Composite deterministic 0..=100 score.
    let mut score = 100.0_f32;
    #[allow(clippy::cast_precision_loss)]
    {
        score -= (unfixed_vocal_clashes as f32) * 20.0;
        score -= (lint_errors.saturating_sub(unfixed_vocal_clashes) as f32) * 10.0;
        score -= (lint_warnings as f32) * 2.5;
        score -= ((100.0 - harmonic_feasibility_pct).max(0.0)) * 0.35;
        score -= (duration_error_min - 5.0).max(0.0) * 0.8;
        score -= (artist_cooldown_violations as f32) * 8.0;
    }
    if !pinned_slots_preserved {
        score -= 25.0;
    }
    if !cdj_bake_valid {
        score -= 15.0;
    }
    let score_0_100 = (score.clamp(0.0, 100.0) * 10.0).round() / 10.0;

    Ok(DeterministicEvalMetrics {
        unfixed_vocal_clashes,
        lint_errors,
        lint_warnings,
        total_transitions,
        harmonic_feasibility_pct: (harmonic_feasibility_pct * 10.0).round() / 10.0,
        duration_error_min: (duration_error_min * 10.0).round() / 10.0,
        artist_cooldown_violations,
        pinned_slots_preserved,
        cdj_bake_valid,
        score_0_100,
    })
}

// =============================================================================
// MusicalityJudge (`OfflineHeuristicJudge` + Live LLM Judge Adapter)
// =============================================================================

/// Subjective musicality rubric scored by a [`MusicalityJudge`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MusicalityScore {
    /// Alignment with the DJ prompt's theme, genre, and vibe (`0..=100`).
    pub thematic_fidelity_0_100: f32,
    /// Quality of macro energy arc and BPM pacing progression (`0..=100`).
    pub pacing_arc_0_100: f32,
    /// Diversity and musical appropriateness of planned transition archetypes (`0..=100`).
    pub transition_creativity_0_100: f32,
    /// Weighted composite musicality score (`0..=100`).
    pub overall_0_100: f32,
    /// Concise rubric explanation.
    pub rationale: String,
}

/// Pluggable musicality rubric evaluator supporting zero-network heuristic scoring and live
/// LLM-as-a-judge evaluation.
pub trait MusicalityJudge: Send + Sync + fmt::Debug {
    /// Evaluates musicality of `plan` against `prompt` and `catalog`.
    fn judge<'a>(
        &'a self,
        prompt: &'a str,
        plan: &'a SetPlan,
        catalog: &'a PlannerCatalog,
    ) -> Pin<Box<dyn Future<Output = Result<MusicalityScore>> + Send + 'a>>;
}

/// Deterministic zero-network [`MusicalityJudge`] for fast CI regression gates and offline
/// hill-climbing baselines.
#[derive(Debug, Default, Clone, Copy)]
pub struct OfflineHeuristicJudge;

impl MusicalityJudge for OfflineHeuristicJudge {
    fn judge<'a>(
        &'a self,
        prompt: &'a str,
        plan: &'a SetPlan,
        catalog: &'a PlannerCatalog,
    ) -> Pin<Box<dyn Future<Output = Result<MusicalityScore>> + Send + 'a>> {
        let score = score_musicality_heuristic(prompt, plan, catalog);
        Box::pin(async move { Ok(score) })
    }
}

fn score_musicality_heuristic(
    prompt: &str,
    plan: &SetPlan,
    catalog: &PlannerCatalog,
) -> MusicalityScore {
    let prompt_tokens: Vec<String> = prompt
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(str::to_owned)
        .collect();

    let mut matched_slots = 0_usize;
    let mut energies = Vec::with_capacity(plan.slots.len());
    for slot in &plan.slots {
        if let Some(track) = catalog.get_by_uuid(slot.track_uuid) {
            energies.push(f32::from(track.energy_overall));
            let matches_theme = prompt_tokens.is_empty()
                || prompt_tokens.iter().any(|tok| {
                    track
                        .subgenre_primary
                        .as_deref()
                        .is_some_and(|s| s.to_ascii_lowercase().contains(tok))
                        || track
                            .tags
                            .iter()
                            .any(|t| t.to_ascii_lowercase().contains(tok))
                        || track.title.to_ascii_lowercase().contains(tok)
                });
            if matches_theme {
                matched_slots += 1;
            }
        }
    }

    #[allow(clippy::cast_precision_loss)]
    let thematic = if plan.slots.is_empty() {
        0.0
    } else {
        (55.0 + 45.0 * (matched_slots as f32 / plan.slots.len() as f32)).clamp(0.0, 100.0)
    };

    let pacing = if energies.len() < 2 {
        70.0
    } else {
        let min_e = energies.iter().copied().fold(100.0_f32, f32::min);
        let max_e = energies.iter().copied().fold(0.0_f32, f32::max);
        let dynamic_span = (max_e - min_e).clamp(0.0, 45.0) / 45.0;
        let max_jump = energies
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        let smoothness = (1.0 - ((max_jump - 18.0).max(0.0) / 40.0)).clamp(0.0, 1.0);
        (55.0 + 25.0 * dynamic_span + 20.0 * smoothness).clamp(0.0, 100.0)
    };

    let distinct_archetypes: HashSet<_> = plan
        .transitions
        .iter()
        .map(|t| t.recipe.archetype)
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let creativity = if plan.transitions.is_empty() {
        75.0
    } else {
        let variety = (distinct_archetypes.len() as f32 / 3.0).min(1.0);
        (65.0 + 35.0 * variety).clamp(0.0, 100.0)
    };

    let overall = (0.40 * thematic + 0.35 * pacing + 0.25 * creativity).clamp(0.0, 100.0);
    MusicalityScore {
        thematic_fidelity_0_100: (thematic * 10.0).round() / 10.0,
        pacing_arc_0_100: (pacing * 10.0).round() / 10.0,
        transition_creativity_0_100: (creativity * 10.0).round() / 10.0,
        overall_0_100: (overall * 10.0).round() / 10.0,
        rationale: format!(
            "Offline heuristic judge: {matched_slots}/{} slots match vibe tokens; {} distinct transition archetypes.",
            plan.slots.len(),
            distinct_archetypes.len(),
        ),
    }
}

/// Live LLM-as-a-judge [`MusicalityJudge`] adapter driven through [`LlmBackend`] (`fast_model`),
/// falling back gracefully to [`OfflineHeuristicJudge`] if JSON parsing fails.
pub struct LlmMusicalityJudge {
    backend: Arc<dyn LlmBackend>,
    redactor: SecretRedactor,
}

impl fmt::Debug for LlmMusicalityJudge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LlmMusicalityJudge")
            .field("provider", &self.backend.provider())
            .field("model", &self.backend.fast_model())
            .finish_non_exhaustive()
    }
}

impl LlmMusicalityJudge {
    /// Creates a live [`LlmMusicalityJudge`] backed by `backend`.
    #[must_use]
    pub fn new(backend: Arc<dyn LlmBackend>, redactor: SecretRedactor) -> Self {
        Self { backend, redactor }
    }
}

impl MusicalityJudge for LlmMusicalityJudge {
    fn judge<'a>(
        &'a self,
        prompt: &'a str,
        plan: &'a SetPlan,
        catalog: &'a PlannerCatalog,
    ) -> Pin<Box<dyn Future<Output = Result<MusicalityScore>> + Send + 'a>> {
        Box::pin(async move {
            let model = self.backend.fast_model().to_owned();
            let agent = self
                .backend
                .build_agent_builder(&model, "eval:musicality_judge")?
                .preamble(
                    "You are an expert DJ music director judging a planned set. Return strict JSON \
                     {\"thematic_fidelity\":0-100,\"pacing_arc\":0-100,\"transition_creativity\":0-100,\"rationale\":\"...\"}.",
                )
                .default_max_turns(1)
                .build();

            let summary = format!(
                "Prompt: '{prompt}'\nTitle: '{}'\nStyle: {}\nSlots: {}\nDuration: {} min\nLint errors: {}",
                plan.title,
                plan.style_profile_id,
                plan.slots.len(),
                plan.total_duration_sec / 60,
                plan.lint_errors,
            );
            let resp = agent.prompt(summary).max_turns(1).run().await?;
            let text = self.redactor.redact_str(&resp.output());

            if let Some(obj) = extract_json_object(&text) {
                #[allow(clippy::cast_possible_truncation)]
                let tf = obj
                    .get("thematic_fidelity")
                    .and_then(serde_json::Value::as_f64)
                    .map_or(80.0_f32, |v| (v as f32).clamp(0.0, 100.0));
                #[allow(clippy::cast_possible_truncation)]
                let pa = obj
                    .get("pacing_arc")
                    .and_then(serde_json::Value::as_f64)
                    .map_or(80.0_f32, |v| (v as f32).clamp(0.0, 100.0));
                #[allow(clippy::cast_possible_truncation)]
                let tc = obj
                    .get("transition_creativity")
                    .and_then(serde_json::Value::as_f64)
                    .map_or(80.0_f32, |v| (v as f32).clamp(0.0, 100.0));
                let overall = (0.40 * tf + 0.35 * pa + 0.25 * tc).clamp(0.0, 100.0);
                let rationale = obj
                    .get("rationale")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("LLM musicality judge evaluation")
                    .to_owned();
                return Ok(MusicalityScore {
                    thematic_fidelity_0_100: tf,
                    pacing_arc_0_100: pa,
                    transition_creativity_0_100: tc,
                    overall_0_100: overall,
                    rationale,
                });
            }

            Ok(score_musicality_heuristic(prompt, plan, catalog))
        })
    }
}

// =============================================================================
// EvalSuiteCase, EvalSuiteRunner & Versioned EvalScorecard
// =============================================================================

/// One golden test case executed by [`EvalSuiteRunner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalSuiteCase {
    /// Unique case identifier.
    pub case_id: String,
    /// Creative DJ prompt.
    pub prompt: String,
    /// Style profile identifier (e.g., `"house_marathon"`, `"progressive_festival"`).
    pub style_profile_id: String,
    /// Optional target duration in minutes.
    #[serde(default)]
    pub target_duration_min: Option<u32>,
    /// Optional exact target track count.
    #[serde(default)]
    pub target_track_count: Option<u32>,
    /// Required artist cooldown slots.
    pub artist_cooldown_slots: u32,
    /// Expected pinned slots that must remain preserved.
    #[serde(default)]
    pub expected_pinned_slots: Vec<PinnedSlotSpec>,
    /// Anonymized track catalog available to the agent/solver for this case.
    pub catalog_tracks: Vec<CatalogTrack>,
    /// Optional zero-network replay cassette (when present in mock mode, drives the full Rig
    /// [`SetIdeOrchestrator`] + `OpenDjTraceHook` + tools!).
    #[serde(default)]
    pub cassette: Option<CassetteFixture>,
}

/// Graded result for one [`EvalSuiteCase`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalCaseScore {
    /// Case identifier.
    pub case_id: String,
    /// Whether this case met all deterministic exit criteria (`unfixed_vocal_clashes == 0`,
    /// `lint_errors == 0`, `pinned_slots_preserved`, `cdj_bake_valid`, `score_0_100 >= 75.0`).
    pub passed: bool,
    /// Deterministic acoustic metrics from `opendj-planner`.
    pub deterministic: DeterministicEvalMetrics,
    /// Subjective musicality rubric score.
    pub musicality: MusicalityScore,
    /// Execution wall-clock latency in milliseconds.
    pub latency_ms: u64,
    /// Total prompt tokens consumed (`0` for direct deterministic replay).
    pub input_tokens: u64,
    /// Total output tokens generated.
    pub output_tokens: u64,
    /// Optional failure note if the run encountered an error.
    #[serde(default)]
    pub error: Option<String>,
}

/// Versioned JSON evaluation scorecard produced by [`EvalSuiteRunner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalScorecard {
    /// Scorecard schema version (`1`).
    pub schema_version: u32,
    /// Suite display name.
    pub suite_name: String,
    /// Provider evaluated (`mock`, `gemini`, etc.).
    pub provider: AiProviderKind,
    /// Model evaluated.
    pub model: String,
    /// Unix timestamp (seconds) when generated.
    pub generated_at: i64,
    /// Total cases executed.
    pub total_cases: usize,
    /// Cases passing all deterministic exit gates.
    pub passed_cases: usize,
    /// Percentage of cases passed (`0.0..=100.0`).
    pub pass_rate_pct: f32,
    /// Mean deterministic acoustic score (`0.0..=100.0`).
    pub mean_deterministic_score: f32,
    /// Mean musicality rubric score (`0.0..=100.0`).
    pub mean_musicality_score: f32,
    /// Sum of unfixed `E001` vocal clashes across all cases (`0` target).
    pub total_unfixed_vocal_clashes: u32,
    /// Median (`p50`) per-case latency in milliseconds.
    pub p50_latency_ms: u64,
    /// 95th-percentile (`p95`) per-case latency in milliseconds.
    pub p95_latency_ms: u64,
    /// Sum of input tokens across all cases.
    pub total_input_tokens: u64,
    /// Sum of output tokens across all cases.
    pub total_output_tokens: u64,
    /// Detailed per-case scorecards.
    pub cases: Vec<EvalCaseScore>,
}

/// Offline hill-climbing evaluation suite runner combining deterministic `opendj-planner`
/// acoustic graders with a pluggable [`MusicalityJudge`].
pub struct EvalSuiteRunner {
    suite_name: String,
    provider: AiProviderKind,
    model: String,
    judge: Arc<dyn MusicalityJudge>,
    redactor: SecretRedactor,
}

impl fmt::Debug for EvalSuiteRunner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EvalSuiteRunner")
            .field("suite_name", &self.suite_name)
            .field("provider", &self.provider)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl EvalSuiteRunner {
    /// Creates a new [`EvalSuiteRunner`].
    #[must_use]
    pub fn new(
        suite_name: impl Into<String>,
        provider: AiProviderKind,
        model: impl Into<String>,
        judge: Arc<dyn MusicalityJudge>,
    ) -> Self {
        Self {
            suite_name: suite_name.into(),
            provider,
            model: model.into(),
            judge,
            redactor: SecretRedactor::new(),
        }
    }

    /// Runs every [`EvalSuiteCase`] in `cases` and returns a versioned [`EvalScorecard`].
    ///
    /// # Errors
    /// Returns [`AiError::Eval`] if `cases` is empty or a fatal harness error occurs.
    #[allow(clippy::too_many_lines)]
    pub async fn run_suite(&self, cases: &[EvalSuiteCase]) -> Result<EvalScorecard> {
        if cases.is_empty() {
            return Err(AiError::Eval("eval suite contains zero cases".to_owned()));
        }

        let mut scores = Vec::with_capacity(cases.len());
        let mut latencies = Vec::with_capacity(cases.len());

        for case in cases {
            let started = Instant::now();
            let catalog = Arc::new(PlannerCatalog::new(case.catalog_tracks.clone()));
            let style = resolve_style_profile(&case.style_profile_id, &[])
                .unwrap_or_else(|_| StyleProfile::house_marathon());

            let mut input_tokens = 0_u64;
            let mut output_tokens = 0_u64;

            let plan_result: Result<SetPlan> = if let Some(cassette) = &case.cassette {
                let db = Arc::new(LibraryDb::open_in_memory()?);
                let mock_backend = Arc::new(cassette.to_mock_backend());
                let cfg = AiRuntimeConfig {
                    provider: cassette.provider,
                    primary_model: cassette.primary_model.clone(),
                    fast_model: cassette.fast_model.clone(),
                    ..AiRuntimeConfig::mock()
                };
                let orch = SetIdeOrchestrator::new(
                    cfg,
                    mock_backend,
                    db,
                    catalog.clone(),
                    Arc::new(NoopSemanticScorer),
                    self.redactor.clone(),
                );
                let req =
                    SetIdeTurnRequest::new(case.prompt.clone()).with_source(AiTraceSource::Eval);
                let turn_res = orch.run_turn(req, CancellationToken::new(), None).await?;
                input_tokens = turn_res.input_tokens;
                output_tokens = turn_res.output_tokens;
                turn_res.working_plan.ok_or_else(|| {
                    AiError::Eval(format!(
                        "cassette for case '{}' did not produce a SetPlan",
                        case.case_id
                    ))
                })
            } else {
                let length_target = match (case.target_duration_min, case.target_track_count) {
                    (Some(mins), _) => SetLengthTarget::DurationMinutes(mins.max(1)),
                    (None, Some(cnt)) => SetLengthTarget::TrackCount(cnt.max(1)),
                    (None, None) => SetLengthTarget::DurationMinutes(60),
                };
                let mut arc = ArcSpec::dynamic_for_style(
                    format!("Eval: {}", case.case_id),
                    case.prompt.clone(),
                    &style,
                    length_target,
                );
                arc.artist_cooldown_slots = case.artist_cooldown_slots;
                arc.pinned_slots.clone_from(&case.expected_pinned_slots);
                solve_set_arc(
                    &catalog,
                    &arc,
                    &SolverConfig::default(),
                    &NoopSemanticScorer,
                )
                .map_err(AiError::from)
            };

            let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            latencies.push(latency_ms);

            match plan_result {
                Ok(plan) => {
                    let deterministic = grade_set_plan_deterministic(
                        &plan,
                        &catalog,
                        case.target_duration_min,
                        case.artist_cooldown_slots,
                        &case.expected_pinned_slots,
                    )?;
                    let musicality = self.judge.judge(&case.prompt, &plan, &catalog).await?;
                    let passed = deterministic.unfixed_vocal_clashes == 0
                        && deterministic.lint_errors == 0
                        && deterministic.pinned_slots_preserved
                        && deterministic.cdj_bake_valid
                        && deterministic.score_0_100 >= 75.0;
                    scores.push(EvalCaseScore {
                        case_id: case.case_id.clone(),
                        passed,
                        deterministic,
                        musicality,
                        latency_ms,
                        input_tokens,
                        output_tokens,
                        error: None,
                    });
                }
                Err(err) => {
                    scores.push(EvalCaseScore {
                        case_id: case.case_id.clone(),
                        passed: false,
                        deterministic: DeterministicEvalMetrics {
                            unfixed_vocal_clashes: 0,
                            lint_errors: 1,
                            lint_warnings: 0,
                            total_transitions: 0,
                            harmonic_feasibility_pct: 0.0,
                            duration_error_min: 0.0,
                            artist_cooldown_violations: 0,
                            pinned_slots_preserved: false,
                            cdj_bake_valid: false,
                            score_0_100: 0.0,
                        },
                        musicality: MusicalityScore {
                            thematic_fidelity_0_100: 0.0,
                            pacing_arc_0_100: 0.0,
                            transition_creativity_0_100: 0.0,
                            overall_0_100: 0.0,
                            rationale: "Case execution failed before grading".to_owned(),
                        },
                        latency_ms,
                        input_tokens,
                        output_tokens,
                        error: Some(self.redactor.redact_str(&err.to_string())),
                    });
                }
            }
        }

        let total_cases = scores.len();
        let passed_cases = scores.iter().filter(|s| s.passed).count();
        #[allow(clippy::cast_precision_loss)]
        let pass_rate_pct = ((passed_cases as f32 / total_cases as f32) * 1000.0).round() / 10.0;
        #[allow(clippy::cast_precision_loss)]
        let mean_det = (scores
            .iter()
            .map(|s| s.deterministic.score_0_100)
            .sum::<f32>()
            / total_cases as f32
            * 10.0)
            .round()
            / 10.0;
        #[allow(clippy::cast_precision_loss)]
        let mean_mus = (scores
            .iter()
            .map(|s| s.musicality.overall_0_100)
            .sum::<f32>()
            / total_cases as f32
            * 10.0)
            .round()
            / 10.0;
        let total_unfixed_vocal_clashes: u32 = scores
            .iter()
            .map(|s| s.deterministic.unfixed_vocal_clashes)
            .sum();
        let total_input_tokens: u64 = scores.iter().map(|s| s.input_tokens).sum();
        let total_output_tokens: u64 = scores.iter().map(|s| s.output_tokens).sum();

        latencies.sort_unstable();
        let p50_latency_ms = percentile_u64(&latencies, 50);
        let p95_latency_ms = percentile_u64(&latencies, 95);

        Ok(EvalScorecard {
            schema_version: EVAL_SCHEMA_VERSION,
            suite_name: self.suite_name.clone(),
            provider: self.provider,
            model: self.model.clone(),
            generated_at: now_unix_secs(),
            total_cases,
            passed_cases,
            pass_rate_pct,
            mean_deterministic_score: mean_det,
            mean_musicality_score: mean_mus,
            total_unfixed_vocal_clashes,
            p50_latency_ms,
            p95_latency_ms,
            total_input_tokens,
            total_output_tokens,
            cases: scores,
        })
    }
}

fn percentile_u64(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let len = sorted.len();
    let idx = len
        .saturating_mul(pct)
        .div_ceil(100)
        .saturating_sub(1)
        .min(len - 1);
    sorted[idx]
}

/// Loads a golden eval suite from a JSON array file or newline-delimited JSONL file (supporting
/// both [`EvalSuiteCase`] and exported [`EvalCaseRecord`] lines!).
///
/// # Errors
/// Returns [`AiError::Eval`] or [`AiError::Serialization`] on I/O or decode failure.
pub fn load_eval_suite_from_path(path: impl AsRef<Path>) -> Result<Vec<EvalSuiteCase>> {
    let raw = std::fs::read_to_string(path.as_ref())
        .map_err(|err| AiError::Eval(format!("failed to read eval suite: {err}")))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AiError::Eval("eval suite file is empty".to_owned()));
    }

    if trimmed.starts_with('[') {
        let cases: Vec<EvalSuiteCase> = serde_json::from_str(trimmed)?;
        return Ok(cases);
    }

    let mut cases = Vec::new();
    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let Ok(suite_case) = serde_json::from_str::<EvalSuiteCase>(l) {
            cases.push(suite_case);
        } else {
            let record = parse_eval_case_jsonl(l)?;
            cases.push(EvalSuiteCase {
                case_id: record.case_id,
                prompt: record.prompt,
                style_profile_id: record.style_profile.id,
                target_duration_min: record.target_duration_min,
                target_track_count: record
                    .plan
                    .as_ref()
                    .and_then(|p| u32::try_from(p.slots.len()).ok()),
                artist_cooldown_slots: record.artist_cooldown_slots,
                expected_pinned_slots: record.expected_pinned_slots,
                catalog_tracks: record.catalog_fixture,
                cassette: record.cassette,
            });
        }
    }
    Ok(cases)
}

/// Generates the built-in zero-network canonical mock eval suite covering:
/// 1. *"4h Club Space sunrise rolling tech house"* (cassette-driven through full Rig agent loop!)
/// 2. *"Martin Garrix big-room birthday set"* (1h `progressive_festival` dynamic arc)
#[must_use]
pub fn builtin_mock_eval_suite() -> Vec<EvalSuiteCase> {
    let house_tracks = synthesize_eval_catalog("tech house", 124.0, 24, 0x1000);
    let festival_tracks = synthesize_eval_catalog("progressive house", 128.0, 24, 0x2000);

    let club_space_cassette = CassetteFixture {
        name: "club_space_sunrise_mock".to_owned(),
        provider: AiProviderKind::Mock,
        primary_model: "mock-gemini-2.5-pro".to_owned(),
        fast_model: "mock-gemini-2.5-flash".to_owned(),
        root_turns: vec![
            MockScriptedTurn::tool_calls(vec![
                MockToolCall::new(
                    "solve_set_arc",
                    serde_json::json!({
                        "title": "Club Space Sunrise",
                        "prompt": "1h Club Space sunrise rolling tech house",
                        "style_profile_id": "house_marathon",
                        "duration_minutes": 60,
                        "artist_cooldown_slots": 4
                    }),
                )
                .with_thought_signature("sig_eval_solve_01"),
            ])
            .with_reasoning("Solving a rolling deep-to-tech house sunrise journey."),
            MockScriptedTurn::tool_calls(vec![
                MockToolCall::new("lint_set_plan", serde_json::json!({}))
                    .with_thought_signature("sig_eval_lint_02"),
            ]),
            MockScriptedTurn::text("Built and verified your Club Space sunrise rolling house set.")
                .with_thought_signature("sig_eval_done_03"),
        ],
        subagent_turns: HashMap::new(),
    };

    vec![
        EvalSuiteCase {
            case_id: "club_space_sunrise_rolling_tech_house".to_owned(),
            prompt: "1h Club Space sunrise rolling tech house".to_owned(),
            style_profile_id: "house_marathon".to_owned(),
            target_duration_min: Some(60),
            target_track_count: None,
            artist_cooldown_slots: 4,
            expected_pinned_slots: Vec::new(),
            catalog_tracks: house_tracks,
            cassette: Some(club_space_cassette),
        },
        EvalSuiteCase {
            case_id: "martin_garrix_big_room_birthday_set".to_owned(),
            prompt: "Martin Garrix big-room progressive house birthday peak set".to_owned(),
            style_profile_id: "progressive_festival".to_owned(),
            target_duration_min: Some(60),
            target_track_count: None,
            artist_cooldown_slots: 3,
            expected_pinned_slots: Vec::new(),
            catalog_tracks: festival_tracks,
            cassette: None,
        },
    ]
}

#[allow(clippy::too_many_lines)]
fn synthesize_eval_catalog(
    subgenre: &str,
    base_bpm: f32,
    count: usize,
    seed_offset: u128,
) -> Vec<CatalogTrack> {
    let compatible_keys = [
        MusicalKey::Am, // 8A
        MusicalKey::Em, // 9A
        MusicalKey::Dm, // 7A
        MusicalKey::C,  // 8B
    ];

    (0..count)
        .map(|i| {
            let uuid = TrackId::from_uuid(Uuid::from_u128(
                0x0000_0000_0000_4000_8000_0000_0000_0000 | (seed_offset + i as u128 + 1),
            ));
            #[allow(clippy::cast_precision_loss)]
            let bpm = base_bpm + ((i % 5) as f32) * 0.5;
            let energy = u8::try_from(48 + (i * 2) % 42).unwrap_or(72);
            let key = compatible_keys[i % compatible_keys.len()];
            let phrases = vec![
                TrackPhrase {
                    phrase_index: 0,
                    start_bar: 0,
                    end_bar: 16,
                    start_beat: 0,
                    end_beat: 64,
                    start_ms: 0,
                    end_ms: 30_000,
                    label: PhraseLabel::Intro,
                    pssi_kind: 1,
                    energy: energy.saturating_sub(15).max(20),
                    lufs_x100: -1100,
                    bass_energy: 50,
                    mid_energy: 35,
                    high_energy: 55,
                    kick_presence: 75,
                    vocal_ratio_x1000: 0,
                    vocal_class: VocalClass::Instrumental,
                    tonal_strength_x1000: 450,
                    chroma: None,
                    is_mix_in_ok: true,
                    is_mix_out_ok: false,
                },
                TrackPhrase {
                    phrase_index: 1,
                    start_bar: 16,
                    end_bar: 96,
                    start_beat: 64,
                    end_beat: 384,
                    start_ms: 30_000,
                    end_ms: 185_000,
                    label: PhraseLabel::Drop,
                    pssi_kind: 4,
                    energy,
                    lufs_x100: -850,
                    bass_energy: 82,
                    mid_energy: 65,
                    high_energy: 78,
                    kick_presence: 90,
                    vocal_ratio_x1000: 150,
                    vocal_class: VocalClass::Instrumental,
                    tonal_strength_x1000: 780,
                    chroma: None,
                    is_mix_in_ok: false,
                    is_mix_out_ok: false,
                },
                TrackPhrase {
                    phrase_index: 2,
                    start_bar: 96,
                    end_bar: 128,
                    start_beat: 384,
                    end_beat: 512,
                    start_ms: 185_000,
                    end_ms: 248_000,
                    label: PhraseLabel::Outro,
                    pssi_kind: 5,
                    energy: energy.saturating_sub(18).max(20),
                    lufs_x100: -1150,
                    bass_energy: 45,
                    mid_energy: 30,
                    high_energy: 50,
                    kick_presence: 70,
                    vocal_ratio_x1000: 0,
                    vocal_class: VocalClass::Instrumental,
                    tonal_strength_x1000: 400,
                    chroma: None,
                    is_mix_in_ok: false,
                    is_mix_out_ok: true,
                },
            ];

            CatalogTrack {
                track_uuid: uuid,
                track_id: None,
                title: format!("{subgenre} Weapon {:02}", i + 1),
                artist: format!("Producer {:02}", i + 1),
                artist_id: 0,
                bpm,
                key: Some(key),
                duration_sec: 260,
                energy_overall: energy,
                energy_peak: energy.saturating_add(8).min(98),
                bass_density: 78,
                mid_density: 55,
                kick_strength: 85,
                perc_brightness: 64,
                groove_swing_x1000: 510,
                vocal_ratio_x1000: 80,
                vocal_class: VocalClass::Instrumental,
                intro_mix_bars: 16,
                outro_mix_bars: 16,
                intro_atonal: false,
                outro_atonal: false,
                functional_role: Some(match i % 4 {
                    0 => FunctionalRole::Opener,
                    1 | 2 => FunctionalRole::Roller,
                    _ => FunctionalRole::PeakWeapon,
                }),
                subgenre_primary: Some(subgenre.to_owned()),
                tags: vec![
                    subgenre.to_owned(),
                    "sunrise".to_owned(),
                    "club".to_owned(),
                    "big".to_owned(),
                    "room".to_owned(),
                ],
                phrases,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::percentile_u64;

    #[test]
    fn percentile_u64_uses_nearest_rank_ceiling() {
        assert_eq!(percentile_u64(&[], 50), 0);
        assert_eq!(percentile_u64(&[], 95), 0);

        assert_eq!(percentile_u64(&[42], 50), 42);
        assert_eq!(percentile_u64(&[42], 95), 42);

        // Two-sample latency vector: nearest-rank p50 = 39, p95 = 51.
        assert_eq!(percentile_u64(&[39, 51], 50), 39);
        assert_eq!(percentile_u64(&[39, 51], 95), 51);

        // Five-sample vector: ceil(2.5)=3 -> 30, ceil(4.75)=5 -> 50.
        assert_eq!(percentile_u64(&[10, 20, 30, 40, 50], 50), 30);
        assert_eq!(percentile_u64(&[10, 20, 30, 40, 50], 95), 50);

        // 100-sample vector: exact nearest-rank positions.
        let samples: Vec<u64> = (1..=100).collect();
        assert_eq!(percentile_u64(&samples, 50), 50);
        assert_eq!(percentile_u64(&samples, 95), 95);
        assert_eq!(percentile_u64(&samples, 100), 100);
        assert_eq!(percentile_u64(&samples, 0), 1);
        assert_eq!(percentile_u64(&samples, 150), 100);
    }
}
