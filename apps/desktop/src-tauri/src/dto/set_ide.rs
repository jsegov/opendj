//! Phase-2 Set IDE, dynamic set-arc solver, pin-guarded RFC 6902 proposals, Vibe-Pivot 5-lane
//! explorer, A* + Yen bridge pathfinder, write-only Keychain AI settings, Stage-2 `LAION-CLAP`
//! embedding status, and streaming agent/embedding Tauri event DTOs annotated with `specta::Type`.
//!
//! **ID Boundary Invariant:** Every hydrated track/slot/pivot/bridge DTO carries BOTH
//! `track_id: Option<i64>` (SQLite row ID for Decks/Audition) AND `track_uuid: String` (portable
//! `UUIDv4` for `SetPlan` JSON & LLM tools). All `slot_index` / `bar_index` coordinates are 0-indexed.
//!
//! Every new enum carries explicit `#[serde(rename = "...")]` on any acronym/digit variant and is
//! verified against generated `apps/desktop/src/bindings.ts` by `assert_serde_specta_enum_parity`.

use opendj_ai::{ClarifyingQuestion, ClarifyingQuestionBatch};
use opendj_db::{SetPlanAuthor, SetPlanMessageRole};
use opendj_planner::{ArcActSpec, ArcShape, PivotLane, SetLengthTarget, StyleProfile};
use serde::{Deserialize, Serialize};
use specta::Type;
use tauri_specta::Event;

use crate::dto::{
    AiProviderKindDto, AiSpanStatusDto, AiTraceStatusDto, FunctionalRoleDto, ModeCompatDto,
    TransitionArchetypeDto, TransitionLintDto, TransitionModeDto, TransitionRecipeDto,
    VocalClassDto,
};

// ============================================================================
// Canonical Set IDE, Pivot & Embedding Enums (Zero-Drift serde/specta parity)
// ============================================================================

/// Macro energy contour shape for a [`StyleProfileSummaryDto`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum ArcShapeDto {
    /// Multi-peak undulating waves with breathers (marathon club sets).
    RollingWaves,
    /// Fast climb into a sustained high-energy festival plateau.
    FrontLoadedPlateau,
    /// Gradual warm-up ascending into a late-set peak.
    SlowBuildPeak,
    /// Sustained high-energy rolling groove plateau (e.g., `DnB` / Techno).
    RollerPlateau,
    /// Multi-act tempo and genre exploration with explicit resets.
    GenreJourney,
}

impl From<ArcShape> for ArcShapeDto {
    fn from(value: ArcShape) -> Self {
        match value {
            ArcShape::RollingWaves => Self::RollingWaves,
            ArcShape::FrontLoadedPlateau => Self::FrontLoadedPlateau,
            ArcShape::SlowBuildPeak => Self::SlowBuildPeak,
            ArcShape::RollerPlateau => Self::RollerPlateau,
            ArcShape::GenreJourney => Self::GenreJourney,
        }
    }
}

/// Dynamic target length for a DJ set plan (`DurationMinutes` or exact `TrackCount`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SetLengthTargetDto {
    /// Target wall-clock duration in minutes (e.g., `30`, `60`, `120`, `240`, `480`).
    DurationMinutes {
        /// Requested set duration in minutes (`>= 1`).
        minutes: u32,
    },
    /// Exact target number of track slots (`>= 1`).
    TrackCount {
        /// Requested exact track slot count (`>= 1`).
        tracks: u32,
    },
}

impl From<SetLengthTarget> for SetLengthTargetDto {
    fn from(value: SetLengthTarget) -> Self {
        match value {
            SetLengthTarget::DurationMinutes(minutes) => Self::DurationMinutes { minutes },
            SetLengthTarget::TrackCount(tracks) => Self::TrackCount { tracks },
        }
    }
}

impl From<SetLengthTargetDto> for SetLengthTarget {
    fn from(value: SetLengthTargetDto) -> Self {
        match value {
            SetLengthTargetDto::DurationMinutes { minutes } => Self::DurationMinutes(minutes),
            SetLengthTargetDto::TrackCount { tracks } => Self::TrackCount(tracks),
        }
    }
}

/// Author provenance for a persisted `set_plan_revisions` row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum SetPlanAuthorDto {
    /// Direct manual edit by the DJ.
    User,
    /// AI Set IDE coding agent proposal accepted by the DJ.
    Agent,
    /// Deterministic Rust set-arc solver.
    Solver,
    /// Set-prep voice copilot tool action.
    Voice,
}

impl From<SetPlanAuthor> for SetPlanAuthorDto {
    fn from(value: SetPlanAuthor) -> Self {
        match value {
            SetPlanAuthor::User => Self::User,
            SetPlanAuthor::Agent => Self::Agent,
            SetPlanAuthor::Solver => Self::Solver,
            SetPlanAuthor::Voice => Self::Voice,
        }
    }
}

/// Conversation role stored in `set_plan_messages`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum SetPlanMessageRoleDto {
    /// User / DJ message.
    User,
    /// Assistant response message.
    Assistant,
    /// Tool execution output message.
    Tool,
}

impl From<SetPlanMessageRole> for SetPlanMessageRoleDto {
    fn from(value: SetPlanMessageRole) -> Self {
        match value {
            SetPlanMessageRole::User => Self::User,
            SetPlanMessageRole::Assistant => Self::Assistant,
            SetPlanMessageRole::Tool => Self::Tool,
        }
    }
}

/// Canonical 5-lane Vibe-Pivot musical direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum PivotLaneDto {
    /// Stay locked in the current vibe, subgenre, energy, and BPM groove.
    Maintain,
    /// Shift warmer, soulful, vocal-rich, or softer in percussion brightness.
    PivotSoulfulDeep,
    /// Shift darker, harder-hitting kick, denser bass, and driving percussion.
    PivotTechnoPeak,
    /// Lift floor energy by `+8..+20` into a peak weapon or high-impact drop.
    EnergyLift,
    /// Drop energy by `-10..-25` into a clean breakdown breather reset.
    BreatherReset,
}

impl From<PivotLane> for PivotLaneDto {
    fn from(value: PivotLane) -> Self {
        match value {
            PivotLane::Maintain => Self::Maintain,
            PivotLane::PivotSoulfulDeep => Self::PivotSoulfulDeep,
            PivotLane::PivotTechnoPeak => Self::PivotTechnoPeak,
            PivotLane::EnergyLift => Self::EnergyLift,
            PivotLane::BreatherReset => Self::BreatherReset,
        }
    }
}

/// Background Stage-2 `LAION-CLAP` embedding job status emitted in [`EmbeddingProgressEventDto`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingRunStatusDto {
    /// No background embedding job is running.
    #[default]
    Idle,
    /// Background Stage-2 CLAP extraction is actively running.
    Running,
    /// Background Stage-2 CLAP extraction completed cleanly.
    Completed,
    /// Required ONNX model weights (`models/manifest.json`) are not installed on disk.
    ModelsNotInstalled,
    /// Background Stage-2 CLAP extraction encountered an error.
    Failed,
}

// ============================================================================
// Style Profiles, Arc Specs, Set Plans, Revisions & Messages
// ============================================================================

/// Summary of one built-in `opendj-planner` [`StyleProfile`] returned by `list_style_profiles`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct StyleProfileSummaryDto {
    /// Canonical profile identifier (e.g., `"house_marathon"`, `"tech_house_club"`).
    pub id: String,
    /// Human-readable display name.
    pub display_name: String,
    /// Fundamental phrase hypermeter unit in 4/4 bars (`4`, `8`, or `16`).
    pub phrase_unit_bars: u8,
    /// Default transition overlap length in 4/4 bars.
    pub default_overlap_bars: u8,
    /// Typical minimum BPM for this style.
    pub bpm_min: f32,
    /// Typical maximum BPM for this style.
    pub bpm_max: f32,
    /// Target minimum tracks per hour.
    pub target_tracks_per_hour_min: f32,
    /// Target maximum tracks per hour.
    pub target_tracks_per_hour_max: f32,
    /// Default macro energy arc shape.
    pub default_arc_shape: ArcShapeDto,
    /// Default minimum slots before the same artist may reappear.
    pub artist_cooldown_slots: u16,
    /// Whether Key Lock OFF semitone-snapped repitching is enabled by default.
    pub allow_key_lock_off_snap: bool,
    /// Maximum fractional BPM stretch allowed under Key Lock ON (e.g., `0.065` = `±6.5%`).
    pub max_beatmatch_pct: f32,
    /// Mechanical transition modes allowed by this style.
    pub allowed_modes: Vec<TransitionModeDto>,
    /// Preferred transition archetypes ordered by affinity.
    pub preferred_archetypes: Vec<TransitionArchetypeDto>,
}

impl From<StyleProfile> for StyleProfileSummaryDto {
    fn from(p: StyleProfile) -> Self {
        Self {
            id: p.id,
            display_name: p.genre.display_name,
            phrase_unit_bars: p.genre.phrase_unit_bars,
            default_overlap_bars: p.genre.default_overlap_bars,
            bpm_min: p.genre.bpm_band.0,
            bpm_max: p.genre.bpm_band.1,
            target_tracks_per_hour_min: p.genre.target_tracks_per_hour.0,
            target_tracks_per_hour_max: p.genre.target_tracks_per_hour.1,
            default_arc_shape: p.default_arc_shape.into(),
            artist_cooldown_slots: p.artist_cooldown_slots,
            allow_key_lock_off_snap: p.compatibility.tempo_policy.allow_key_lock_off_snap,
            max_beatmatch_pct: p.compatibility.tempo_policy.max_beatmatch_pct,
            allowed_modes: p
                .genre
                .allowed_modes
                .into_iter()
                .map(TransitionModeDto::from)
                .collect(),
            preferred_archetypes: p
                .genre
                .preferred_archetypes
                .into_iter()
                .map(TransitionArchetypeDto::from)
                .collect(),
        }
    }
}

/// Macro specification for one act inside a set plan's [`SetPlanDetailDto`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct ArcActSpecDto {
    /// Human-readable act name (e.g., `"Act 1: Warm-Up & Deep Grooves"`).
    pub name: String,
    /// Relative share of the set assigned to this act (`> 0.0`).
    pub fraction: f32,
    /// Target energy (`1..=100`) at the start of this act.
    pub target_energy_start: u8,
    /// Target energy (`1..=100`) at the end of this act.
    pub target_energy_end: u8,
    /// Target minimum BPM contour for this act.
    pub target_bpm_min: f32,
    /// Target maximum BPM contour for this act.
    pub target_bpm_max: f32,
    /// Optional per-act `StyleProfile` override ID.
    pub style_profile_id: Option<String>,
    /// Optional vibe/subgenre tags guiding candidate affinity.
    pub vibe_tags: Vec<String>,
    /// Optional natural-language vibe prompt.
    pub vibe_prompt: Option<String>,
}

impl From<ArcActSpec> for ArcActSpecDto {
    fn from(a: ArcActSpec) -> Self {
        Self {
            name: a.name,
            fraction: a.fraction,
            target_energy_start: a.target_energy_start,
            target_energy_end: a.target_energy_end,
            target_bpm_min: a.target_bpm_min,
            target_bpm_max: a.target_bpm_max,
            style_profile_id: a.style_profile_id,
            vibe_tags: a.vibe_tags,
            vibe_prompt: a.vibe_prompt,
        }
    }
}

impl From<ArcActSpecDto> for ArcActSpec {
    fn from(a: ArcActSpecDto) -> Self {
        Self {
            name: a.name,
            fraction: a.fraction,
            target_energy_start: a.target_energy_start,
            target_energy_end: a.target_energy_end,
            target_bpm_min: a.target_bpm_min,
            target_bpm_max: a.target_bpm_max,
            style_profile_id: a.style_profile_id,
            vibe_tags: a.vibe_tags,
            vibe_prompt: a.vibe_prompt,
        }
    }
}

/// Anchor pinning a specific track UUID to an exact 0-indexed slot position.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct PinnedSlotSpecDto {
    /// Zero-based fixed slot index.
    pub slot_index: u32,
    /// Portable `UUIDv4` track identifier.
    pub track_uuid: String,
}

/// Hydrated 0-indexed slot inside a [`SetPlanDetailDto`].
///
/// Carries BOTH `track_id: Option<i64>` (SQLite row ID for Decks/Audition) AND
/// `track_uuid: String` (portable `UUIDv4` for `SetPlan` JSON & LLM tools).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct SetSlotDto {
    /// Zero-based contiguous slot position.
    pub slot_index: u32,
    /// Local SQLite `tracks.id` (for loading onto Decks / Audition Blend), if present in library.
    pub track_id: Option<i64>,
    /// Portable `UUIDv4` track identifier.
    pub track_uuid: String,
    /// Track title (hydrated from `opendj.db`).
    pub title: String,
    /// Primary artist (hydrated from `opendj.db`).
    pub artist: String,
    /// Optional genre tag.
    pub genre: Option<String>,
    /// Optional MIR primary subgenre.
    pub subgenre_primary: Option<String>,
    /// Native track BPM.
    pub original_bpm: Option<f64>,
    /// Native track key in Camelot notation (e.g., `"8A"`).
    pub key_camelot: Option<String>,
    /// Overall calibrated track energy (`1..=100`).
    pub energy_overall: u8,
    /// Track-level coarse vocal classification.
    pub vocal_class: VocalClassDto,
    /// Track duration in milliseconds.
    pub duration_ms: u32,
    /// Zero-based act index referencing `acts`.
    pub act_index: u32,
    /// When `true`, RFC 6902 patch guards hard-block agent mutations on this slot.
    pub pinned: bool,
    /// Planned playback BPM for this slot.
    pub target_bpm: f32,
    /// `true` for Key Lock ON, `false` for Key Lock OFF semitone-snapped repitch.
    pub key_lock: bool,
    /// Effective sounding key in Camelot notation (e.g., `"8A"`, `"5B"`, or `"?"`).
    pub effective_camelot: String,
    /// Zero-based mix-in starting bar inside this track.
    pub entry_bar: u32,
    /// Zero-based mix-out bar inside this track.
    pub exit_bar: u32,
    /// Estimated net wall-clock contribution of this slot in seconds.
    pub estimated_play_sec: u32,
    /// Optional DJ or AI performance note.
    pub notes: String,
}

/// Hydrated planned transition edge linking `from_slot -> to_slot` inside [`SetPlanDetailDto`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct PlannedTransitionDto {
    /// Outgoing 0-based slot index.
    pub from_slot: u32,
    /// Incoming 0-based slot index (`from_slot + 1`).
    pub to_slot: u32,
    /// Outgoing SQLite `tracks.id`, if present in library.
    pub from_track_id: Option<i64>,
    /// Outgoing portable `UUIDv4` track identifier.
    pub from_track_uuid: String,
    /// Incoming SQLite `tracks.id`, if present in library.
    pub to_track_id: Option<i64>,
    /// Incoming portable `UUIDv4` track identifier.
    pub to_track_uuid: String,
    /// Parameterized DJ transition recipe ready for Audition Blend & CDJ cue baking.
    pub recipe: TransitionRecipeDto,
    /// Count of blocking lint errors (`E001`–`E005`).
    pub lint_errors: u32,
    /// Count of lint warnings (`W006`–`W007`).
    pub lint_warnings: u32,
    /// Count of informational lint diagnostics.
    pub lint_infos: u32,
    /// Deterministic transition lint diagnostics for this edge.
    pub diagnostics: Vec<TransitionLintDto>,
    /// Dual-mode compatibility score in `[0.0, 1.0]`.
    pub compat_score: f32,
    /// Concise musical rationale explaining the blend choice.
    pub rationale: String,
}

/// Summary row for a persisted `set_plan_revisions` snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SetPlanRevisionSummaryDto {
    /// Monotonic 1-based revision number within the plan.
    pub revision_num: u32,
    /// Optional parent revision number.
    pub parent_revision: Option<u32>,
    /// Author provenance (`user`, `agent`, `solver`, `voice`).
    pub author: SetPlanAuthorDto,
    /// Human-readable revision summary.
    pub summary: String,
    /// Blocking lint error count on this revision.
    pub lint_errors: u32,
    /// Lint warning count on this revision.
    pub lint_warnings: u32,
    /// Whether a forward RFC 6902 patch was recorded on this revision.
    pub has_patch: bool,
    /// Whether an inverse RFC 6902 rollback patch was recorded on this revision.
    pub has_inverse_patch: bool,
    /// Unix timestamp (seconds) when committed.
    pub created_at: i64,
}

/// Persisted chat/tool conversation turn item stored in `set_plan_messages`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SetPlanMessageDto {
    /// Autoincrement SQLite row ID.
    pub id: i64,
    /// Owning `set_plans.id`.
    pub plan_id: String,
    /// Turn grouping identifier linking user, tool, and assistant messages.
    pub turn_id: String,
    /// Message role (`user`, `assistant`, `tool`).
    pub role: SetPlanMessageRoleDto,
    /// Redacted message content JSON payload.
    pub content_json: String,
    /// Concise plain-text preview extracted for immediate chat rendering.
    pub text_preview: String,
    /// `true` when provider metadata carries a Gemini `thoughtSignature`.
    pub has_thought_signature: bool,
    /// Unix timestamp (seconds) when appended.
    pub created_at: i64,
}

/// Lightweight set plan list item returned by `list_set_plans`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SetPlanSummaryDto {
    /// Portable `UUIDv4` plan identifier (`set_plans.id`).
    pub id: String,
    /// Display title.
    pub title: String,
    /// Initial DJ creative prompt.
    pub prompt: String,
    /// Active `StyleProfile` identifier.
    pub style_profile_id: String,
    /// Optional target duration in seconds.
    pub target_duration_sec: Option<u32>,
    /// Optional target track count.
    pub target_track_count: Option<u32>,
    /// Currently active revision number (`0` if empty/unsolved).
    pub active_revision: u32,
    /// Number of slots in the active revision (`0` if empty).
    pub slot_count: u32,
    /// Estimated wall-clock set duration in seconds.
    pub total_duration_sec: u32,
    /// Blocking lint error count in the active revision.
    pub lint_errors: u32,
    /// Lint warning count in the active revision.
    pub lint_warnings: u32,
    /// Creation timestamp (Unix seconds).
    pub created_at: i64,
    /// Last updated timestamp (Unix seconds).
    pub updated_at: i64,
}

/// Full hydrated Set IDE plan detail returned by `get_set_plan_detail`, `create_set_plan`,
/// `solve_set_arc_plan`, `apply_set_proposal`, `revert_set_plan_revision`, and
/// `toggle_set_slot_pin`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct SetPlanDetailDto {
    /// Portable `UUIDv4` plan identifier (`set_plans.id`).
    pub id: String,
    /// Display title.
    pub title: String,
    /// Creative prompt.
    pub prompt: String,
    /// Root `StyleProfile` identifier.
    pub style_profile_id: String,
    /// Dynamic length target (`duration_minutes` or `track_count`).
    pub length_target: SetLengthTargetDto,
    /// Active revision number (`>= 1` once initialized).
    pub active_revision: u32,
    /// Ordered act specifications defining the macro BPM & energy contour.
    pub acts: Vec<ArcActSpecDto>,
    /// Ordered 0-indexed hydrated slots.
    pub slots: Vec<SetSlotDto>,
    /// Ordered hydrated transition edges (`slots.len().saturating_sub(1)`).
    pub transitions: Vec<PlannedTransitionDto>,
    /// Total estimated wall-clock set duration in seconds.
    pub total_duration_sec: u32,
    /// Total blocking lint errors across all transitions.
    pub lint_errors: u32,
    /// Total lint warnings across all transitions.
    pub lint_warnings: u32,
    /// Minimum slots before the same artist may reappear.
    pub artist_cooldown_slots: u32,
    /// Whether Key Lock OFF semitone-snapped repitching is permitted.
    pub allow_key_lock_off: bool,
    /// Maximum fractional BPM stretch allowed (e.g., `0.065`).
    pub max_bpm_drift_pct: f32,
    /// Persisted revision history ordered newest first.
    pub revisions: Vec<SetPlanRevisionSummaryDto>,
    /// Persisted conversation messages ordered chronologically.
    pub messages: Vec<SetPlanMessageDto>,
    /// Creation timestamp (Unix seconds).
    pub created_at: i64,
    /// Last updated timestamp (Unix seconds).
    pub updated_at: i64,
}

// ============================================================================
// Clarifying Questions, Reviewable Proposals & Set IDE Command Requests
// ============================================================================

/// Single structured Rung-0 clarifying question card emitted by `ask_clarifying_questions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ClarifyingQuestionDto {
    /// Stable question identifier (e.g., `"duration"`, `"vibe_arc"`, `"seed_tracks"`).
    pub id: String,
    /// Concise DJ-facing prompt.
    pub prompt: String,
    /// Quick-select option chips rendered in `ClarifyingInterviewCard`.
    pub options: Vec<String>,
    /// Whether the DJ may type a custom free-text response.
    pub allow_custom: bool,
    /// Whether an answer is required before proceeding.
    pub required: bool,
}

impl From<ClarifyingQuestion> for ClarifyingQuestionDto {
    fn from(q: ClarifyingQuestion) -> Self {
        Self {
            id: q.id,
            prompt: q.prompt,
            options: q.options,
            allow_custom: q.allow_custom,
            required: q.required,
        }
    }
}

/// Batch of structured Rung-0 clarifying interview cards.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ClarifyingQuestionBatchDto {
    /// Brief framing message shown above the interview cards.
    pub intro_message: String,
    /// Ordered question cards.
    pub questions: Vec<ClarifyingQuestionDto>,
}

impl From<ClarifyingQuestionBatch> for ClarifyingQuestionBatchDto {
    fn from(b: ClarifyingQuestionBatch) -> Self {
        Self {
            intro_message: b.intro_message,
            questions: b
                .questions
                .into_iter()
                .map(ClarifyingQuestionDto::from)
                .collect(),
        }
    }
}

/// Reviewable pin-guarded RFC 6902 diff proposal emitted by the Set IDE agent for Accept All or
/// per-operation cherry-picking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct PendingSetProposalDto {
    /// Unique proposal UUID passed back to `apply_set_proposal`.
    pub proposal_id: String,
    /// Concise DJ-friendly summary of the proposed edits.
    pub summary: String,
    /// Individual RFC 6902 JSON Patch operation strings (1:1 aligned with `op_descriptions`).
    pub patch_ops_json: Vec<String>,
    /// Human-readable descriptions aligned 1:1 with `patch_ops_json`.
    pub op_descriptions: Vec<String>,
    /// Hydrated preview of the [`SetPlanDetailDto`] resulting from full acceptance.
    pub resulting_plan: SetPlanDetailDto,
    /// Blocking lint error count before applying this proposal.
    pub lint_errors_before: u32,
    /// Blocking lint error count after applying this proposal (and any auto-repairs).
    pub lint_errors_after: u32,
    /// Summaries of deterministic lint auto-repairs automatically folded into this proposal.
    pub auto_repairs_applied: Vec<String>,
}

/// Request payload for `create_set_plan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct CreateSetPlanRequest {
    /// Display title for the set plan.
    pub title: String,
    /// Initial creative prompt describing the desired set.
    pub prompt: String,
    /// Optional built-in `StyleProfile` ID (defaults to `"house_marathon"`).
    pub style_profile_id: Option<String>,
    /// Target duration in minutes or exact track count.
    pub length_target: SetLengthTargetDto,
    /// Optional custom act contour overriding the style profile's generated default acts.
    pub acts: Option<Vec<ArcActSpecDto>>,
}

/// Request payload for deterministic `solve_set_arc_plan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct SolveSetArcRequest {
    /// Target `set_plans.id` to solve and commit a new solver revision for.
    pub plan_id: String,
    /// Optional `StyleProfile` override ID.
    pub style_profile_id: Option<String>,
    /// Optional length target override (`DurationMinutes` or `TrackCount`).
    pub length_target: Option<SetLengthTargetDto>,
    /// Optional act contour override.
    pub acts: Option<Vec<ArcActSpecDto>>,
    /// Optional seed track UUIDs encouraged in the solved set.
    pub seed_track_uuids: Option<Vec<String>>,
    /// Optional explicit pinned slots (defaults to preserving currently pinned slots).
    pub pinned_slots: Option<Vec<PinnedSlotSpecDto>>,
    /// Optional artist cooldown slot override.
    pub artist_cooldown_slots: Option<u32>,
    /// Optional Key Lock OFF permission override.
    pub allow_key_lock_off: Option<bool>,
    /// Optional max fractional BPM drift override (e.g., `0.065`).
    pub max_bpm_drift_pct: Option<f32>,
}

/// Request payload for `run_set_ide_turn`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct RunSetIdeTurnRequest {
    /// Optional bound `set_plans.id` whose active revision and chat history are loaded.
    pub plan_id: Option<String>,
    /// Optional client-chosen turn ID (auto-generated `UUIDv4` when omitted, used for cancellation).
    pub turn_id: Option<String>,
    /// User / DJ creative prompt for this turn.
    pub prompt: String,
    /// Optional `StyleProfile` hint.
    pub style_profile_id: Option<String>,
    /// Optional override for maximum Rig multi-turn tool iterations.
    pub max_turns: Option<u32>,
}

/// Completed outcome returned by `run_set_ide_turn`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct RunSetIdeTurnResultDto {
    /// Persisted SQLite `V3` `ai_traces.trace_id`.
    pub trace_id: String,
    /// Turn identifier recorded in `set_plan_messages.turn_id`.
    pub turn_id: String,
    /// Terminal trace status (`ok`, `error`, `cancelled`).
    pub status: AiTraceStatusDto,
    /// Redacted final assistant response text.
    pub assistant_text: String,
    /// Optional structured Rung-0 clarifying interview cards emitted by the agent.
    pub clarifying_questions: Option<ClarifyingQuestionBatchDto>,
    /// Optional reviewable pin-guarded diff proposal stored for Accept / Cherry-Pick.
    pub proposal: Option<PendingSetProposalDto>,
    /// Optional hydrated working plan snapshot after the turn.
    pub plan: Option<SetPlanDetailDto>,
    /// Total prompt/input tokens consumed.
    pub input_tokens: u64,
    /// Total completion/output tokens generated.
    pub output_tokens: u64,
    /// Prompt tokens served from provider context cache.
    pub cached_tokens: u64,
    /// Wall-clock turn latency in milliseconds.
    pub latency_ms: u64,
}

/// Request payload for `<50 ms` cancellation via `cancel_set_ide_turn`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct CancelSetIdeTurnRequest {
    /// Optional specific `turn_id` to cancel (`null` cancels all currently running turns).
    pub turn_id: Option<String>,
}

/// Request payload for full acceptance or per-operation cherry-picking via `apply_set_proposal`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ApplySetProposalRequest {
    /// Target `set_plans.id`.
    pub plan_id: String,
    /// Proposal UUID returned in [`PendingSetProposalDto::proposal_id`].
    pub proposal_id: String,
    /// Optional 0-based indices into `patch_ops_json` to cherry-pick (`null` accepts all ops).
    pub selected_op_indices: Option<Vec<usize>>,
}

/// Request payload for 1-click revision rollback via `revert_set_plan_revision`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct RevertSetRevisionRequest {
    /// Target `set_plans.id`.
    pub plan_id: String,
    /// Existing 1-based revision number to restore as `active_revision`.
    pub target_revision: u32,
}

/// Request payload for pinning or unpinning a 0-indexed slot via `toggle_set_slot_pin`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ToggleSetSlotPinRequest {
    /// Target `set_plans.id`.
    pub plan_id: String,
    /// Zero-based slot index to toggle.
    pub slot_index: u32,
    /// Desired pin state (`true` = immutable to agent patches, `false` = editable).
    pub pinned: bool,
}

// ============================================================================
// Instant `<20 ms` 5-Lane Vibe-Pivot Explorer DTOs
// ============================================================================

/// Hydrated next-track suggestion within one [`PivotLaneResultDto`].
///
/// Carries BOTH `track_id: Option<i64>` and `track_uuid: String`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct PivotCandidateDto {
    /// Local SQLite `tracks.id` (for instant deck load / audition).
    pub track_id: Option<i64>,
    /// Portable `UUIDv4` track identifier.
    pub track_uuid: String,
    /// Track title.
    pub title: String,
    /// Primary artist.
    pub artist: String,
    /// Native track BPM.
    pub bpm: f32,
    /// Native musical key in Camelot notation (e.g., `"8A"`).
    pub key_camelot: Option<String>,
    /// Overall calibrated track energy (`1..=100`).
    pub energy_overall: u8,
    /// Coarse track-level vocal classification.
    pub vocal_class: VocalClassDto,
    /// Optional functional DJ set role.
    pub functional_role: Option<FunctionalRoleDto>,
    /// Optional primary subgenre.
    pub subgenre_primary: Option<String>,
    /// Lane this candidate was scored for.
    pub lane: PivotLaneDto,
    /// Final blended ranking score in `[0.0, 1.0]`.
    pub total_score: f32,
    /// Underlying dual-mode BPM/Key/harmonic compatibility score in `[0.0, 1.0]`.
    pub compat_score: f32,
    /// Optional asymmetric `outro(current) <-> intro(candidate)` CLAP cosine similarity.
    pub outro_intro_similarity: Option<f32>,
    /// Lane-specific MIR acoustic fit score in `[0.0, 1.0]`.
    pub lane_fit_score: f32,
    /// Key Lock ON compatibility breakdown.
    pub compat_key_lock_on: ModeCompatDto,
    /// Key Lock OFF compatibility breakdown (when enabled by style profile).
    pub compat_key_lock_off: Option<ModeCompatDto>,
    /// `true` if Key Lock ON is recommended over Key Lock OFF.
    pub recommended_key_lock: bool,
    /// Concise deterministic DJ reason tags explaining why this track fits the lane.
    pub reason_tags: Vec<String>,
}

/// Top ranked next-track candidates for one [`PivotLaneDto`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct PivotLaneResultDto {
    /// Canonical lane enum variant.
    pub lane: PivotLaneDto,
    /// Human-readable DJ lane heading.
    pub label: String,
    /// Candidates sorted descending by `total_score`.
    pub candidates: Vec<PivotCandidateDto>,
}

/// Request payload for `propose_vibe_pivot`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, Type)]
pub struct PivotExploreRequest {
    /// Outgoing track SQLite row ID (`tracks.id`) — supply either `track_id` or `track_uuid`.
    pub track_id: Option<i64>,
    /// Outgoing track portable `UUIDv4` — supply either `track_id` or `track_uuid`.
    pub track_uuid: Option<String>,
    /// Optional active playback BPM on the outgoing deck (defaults to track's native BPM).
    pub active_bpm: Option<f32>,
    /// Whether Key Lock (Master Tempo) is active on the outgoing deck (defaults to `true`).
    pub current_key_lock: Option<bool>,
    /// Optional built-in `StyleProfile` ID (defaults to `"house_marathon"`).
    pub style_profile_id: Option<String>,
    /// Track UUIDs already played in the session/set (excluded from all 5 lanes).
    pub played_track_uuids: Option<Vec<String>>,
    /// Maximum ranked candidates returned per lane (defaults to `5`).
    pub top_n_per_lane: Option<u32>,
    /// Optional override for incoming Key Lock OFF evaluation.
    pub allow_key_lock_off: Option<bool>,
}

/// Complete 5-lane Vibe-Pivot response returned by `propose_vibe_pivot`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct PivotProposalsDto {
    /// Outgoing track SQLite row ID, if resident in library.
    pub current_track_id: Option<i64>,
    /// Outgoing track portable `UUIDv4`.
    pub current_track_uuid: String,
    /// Active playback BPM used for scoring.
    pub active_bpm: f32,
    /// Effective sounding Camelot key of the outgoing deck (`"?"` if unknown).
    pub effective_camelot: String,
    /// Active `StyleProfile` identifier.
    pub style_profile_id: String,
    /// All 5 parallel lanes in canonical display order.
    pub lanes: Vec<PivotLaneResultDto>,
    /// Wall-clock planner execution latency in microseconds.
    pub elapsed_us: u64,
}

// ============================================================================
// K-Shortest Bridge Pathfinder (1..=3 Hops) & Set Transition Audition DTOs
// ============================================================================

/// Request payload for `find_set_bridges`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, Type)]
pub struct FindBridgeRequest {
    /// Starting outgoing track SQLite ID (provide `from_track_id` or `from_track_uuid`).
    pub from_track_id: Option<i64>,
    /// Starting outgoing track portable `UUIDv4`.
    pub from_track_uuid: Option<String>,
    /// Destination incoming track SQLite ID (provide `to_track_id` or `to_track_uuid`).
    pub to_track_id: Option<i64>,
    /// Destination incoming track portable `UUIDv4`.
    pub to_track_uuid: Option<String>,
    /// Optional effective starting BPM override.
    pub from_bpm: Option<f32>,
    /// Optional target ending BPM override.
    pub to_bpm: Option<f32>,
    /// Maximum intermediate bridge hops (`1..=3`, defaults to `2`).
    pub max_hops: Option<u8>,
    /// Maximum ranked bridge paths returned (`1..=5`, defaults to `5`).
    pub k: Option<u32>,
    /// Optional built-in `StyleProfile` ID (defaults to `"house_marathon"`).
    pub style_profile_id: Option<String>,
    /// Optional track UUIDs excluded from appearing as intermediate hops.
    pub excluded_track_uuids: Option<Vec<String>>,
    /// Optional Key Lock OFF override.
    pub allow_key_lock_off: Option<bool>,
}

/// Hydrated intermediate bridge track hop inside [`BridgePathDto`].
///
/// Carries BOTH `track_id: Option<i64>` and `track_uuid: String`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct BridgeHopDto {
    /// Local SQLite `tracks.id`, if present in library.
    pub track_id: Option<i64>,
    /// Portable `UUIDv4` track identifier.
    pub track_uuid: String,
    /// Track title.
    pub title: String,
    /// Primary artist.
    pub artist: String,
    /// Native track BPM.
    pub bpm: f32,
    /// Native musical key in Camelot notation.
    pub key_camelot: Option<String>,
    /// Calibrated overall energy (`1..=100`).
    pub energy_overall: u8,
    /// Coarse vocal classification.
    pub vocal_class: VocalClassDto,
    /// Incoming edge dual-mode compatibility score into this hop (`0.0..=1.0`).
    pub edge_compat_score: f32,
    /// Optional `outro(prev) <-> intro(hop)` CLAP similarity.
    pub edge_semantic_similarity: Option<f32>,
    /// Concise DJ badge for the incoming edge into this hop.
    pub edge_summary_badge: String,
}

/// Ranked `1..=3`-hop musical bridge path returned inside [`BridgePathsDto`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct BridgePathDto {
    /// Ordered intermediate bridge hops (`1..=3` tracks, excluding start & destination).
    pub hops: Vec<BridgeHopDto>,
    /// Total accumulated A* path cost (lower is smoother).
    pub total_cost: f32,
    /// Mean edge dual-mode compatibility score across all edges (`0.0..=1.0`).
    pub mean_compat_score: f32,
    /// Human-readable BPM & Camelot journey summary.
    pub summary: String,
}

/// Complete bridge pathfinder result returned by `find_set_bridges`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct BridgePathsDto {
    /// Starting track SQLite ID, if present.
    pub from_track_id: Option<i64>,
    /// Starting track portable `UUIDv4`.
    pub from_track_uuid: String,
    /// Destination track SQLite ID, if present.
    pub to_track_id: Option<i64>,
    /// Destination track portable `UUIDv4`.
    pub to_track_uuid: String,
    /// Active `StyleProfile` identifier.
    pub style_profile_id: String,
    /// Ranked bridge paths (empty when `no_feasible_reason` is set).
    pub paths: Vec<BridgePathDto>,
    /// Honest explanation when no strictly feasible `1..=3`-hop bridge exists under `style`.
    pub no_feasible_reason: Option<String>,
}

/// Request payload for `stage_set_transition_audition` (loads a planned set transition onto
/// Deck A/B and stages the Phase-1 Audition Blend sandbox).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct StageSetTransitionAuditionRequest {
    /// Target `set_plans.id`.
    pub plan_id: String,
    /// Zero-based outgoing slot index (`from_slot`; incoming slot is `from_slot + 1`).
    pub from_slot: u32,
    /// Optional pre-roll lead-in bars before `mix_out_bar_a` (defaults to `4`).
    pub pre_roll_bars: Option<u16>,
}

// ============================================================================
// Write-Only Keychain AI Settings & Stage-2 CLAP Embedding Status DTOs
// ============================================================================

/// Configurable reasoning / thinking effort tier applied via Rig `GenerationOptions::reasoning`
/// (e.g., Gemini `thinkingConfig.thinkingLevel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum AiThinkingLevelDto {
    /// Defer to the model's built-in default thinking level.
    #[default]
    Default,
    /// Minimal reasoning (fast Helium/Flash-Lite tier; not supported on Gemini 4 Neon).
    Minimal,
    /// Low reasoning effort (fast interactive turns & parallel fan-out).
    Low,
    /// Medium reasoning effort (balanced default for Gemini 4 Neon).
    Medium,
    /// High reasoning effort for deeper multi-step set engineering.
    High,
    /// Extra-high reasoning effort.
    #[serde(rename = "xhigh")]
    XHigh,
}

impl From<opendj_ai::AiThinkingLevel> for AiThinkingLevelDto {
    fn from(value: opendj_ai::AiThinkingLevel) -> Self {
        match value {
            opendj_ai::AiThinkingLevel::Default => Self::Default,
            opendj_ai::AiThinkingLevel::Minimal => Self::Minimal,
            opendj_ai::AiThinkingLevel::Low => Self::Low,
            opendj_ai::AiThinkingLevel::Medium => Self::Medium,
            opendj_ai::AiThinkingLevel::High => Self::High,
            opendj_ai::AiThinkingLevel::XHigh => Self::XHigh,
        }
    }
}

impl From<AiThinkingLevelDto> for opendj_ai::AiThinkingLevel {
    fn from(value: AiThinkingLevelDto) -> Self {
        match value {
            AiThinkingLevelDto::Default => Self::Default,
            AiThinkingLevelDto::Minimal => Self::Minimal,
            AiThinkingLevelDto::Low => Self::Low,
            AiThinkingLevelDto::Medium => Self::Medium,
            AiThinkingLevelDto::High => Self::High,
            AiThinkingLevelDto::XHigh => Self::XHigh,
        }
    }
}

/// Non-secret AI provider configuration and Keychain presence status returned by
/// `get_ai_settings`, `update_ai_settings`, and `delete_ai_api_key`.
///
/// **Security Invariant:** NEVER exposes raw API keys over IPC or in JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct AiSettingsStatusDto {
    /// Active LLM provider backend (`gemini` default).
    pub provider: AiProviderKindDto,
    /// Primary model for the root Set IDE orchestrator (e.g., `"gemini-4-neon"`).
    pub primary_model: String,
    /// Thinking effort level for the primary orchestrator (`medium` default on Gemini 4 Neon).
    pub primary_thinking_level: AiThinkingLevelDto,
    /// Fast model for bounded parallel subagent fan-out (e.g., `"gemini-helium"`).
    pub fast_model: String,
    /// Thinking effort level for fast parallel subagents (`low` default on Gemini Helium).
    pub fast_thinking_level: AiThinkingLevelDto,
    /// Voice model reserved for Phase 3 Gemini Live set-prep sessions (`"gemini-live-1"`).
    pub voice_model: String,
    /// Optional custom API base URL (e.g., local Ollama/MLX endpoint).
    pub base_url: Option<String>,
    /// Whether Gemini explicit context caching (`cachedContents`) is enabled.
    pub enable_context_cache: bool,
    /// Optional opt-in OpenTelemetry OTLP/HTTP trace endpoint.
    pub otlp_endpoint: Option<String>,
    /// Providers that currently have a non-empty API key stored in Keychain / `SecretStore`.
    pub configured_providers: Vec<AiProviderKindDto>,
}

/// Write-only AI settings update payload accepted by `update_ai_settings`.
///
/// When `api_key` is provided, it is written solely to the OS Keychain / `SecretStore` and NEVER
/// persisted to `ai_settings.json`, logged, or echoed back in [`AiSettingsStatusDto`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct UpdateAiSettingsRequest {
    /// Active LLM provider backend.
    pub provider: AiProviderKindDto,
    /// Optional updated primary model identifier.
    pub primary_model: Option<String>,
    /// Optional updated primary model thinking level.
    pub primary_thinking_level: Option<AiThinkingLevelDto>,
    /// Optional updated fast subagent model identifier.
    pub fast_model: Option<String>,
    /// Optional updated fast subagent thinking level.
    pub fast_thinking_level: Option<AiThinkingLevelDto>,
    /// Optional updated voice model identifier.
    pub voice_model: Option<String>,
    /// Optional custom base URL (trimmed; rejected if containing embedded credential params).
    pub base_url: Option<String>,
    /// When `true`, clears `base_url` back to `None`.
    pub clear_base_url: Option<bool>,
    /// Optional Gemini explicit context caching toggle.
    pub enable_context_cache: Option<bool>,
    /// Optional opt-in OpenTelemetry OTLP/HTTP endpoint.
    pub otlp_endpoint: Option<String>,
    /// When `true`, clears `otlp_endpoint` back to `None`.
    pub clear_otlp_endpoint: Option<bool>,
    /// Write-only API key stored exclusively in Keychain / `SecretStore` for `provider`.
    pub api_key: Option<String>,
}

/// Stage-2 `LAION-CLAP` embedding index and background coordinator status returned by
/// `get_embedding_status` and `trigger_embedding_backfill`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct EmbeddingStatusDto {
    /// Canonical CLAP model identifier (`"laion_clap_music_v1"`).
    pub model_id: String,
    /// `true` when `models/manifest.json` and verified ONNX weights exist on disk.
    pub models_installed: bool,
    /// Number of tracks currently indexed in RAM / SQLite for `model_id` (`Track` scope).
    pub embedded_tracks: u32,
    /// Total tracks in the library database.
    pub total_tracks: u32,
    /// `true` while background Stage-2 CLAP extraction is running.
    pub running: bool,
    /// Optional playlist ID prioritized ahead of the rest of the library.
    pub priority_playlist_id: Option<i64>,
    /// Optional last error encountered during model verification or background embedding.
    pub last_error: Option<String>,
}

// ============================================================================
// Typed Streaming Tauri Events (`SetIdeAgentEventDto`, `EmbeddingProgressEventDto`)
// ============================================================================

/// Live streaming event emitted during `run_set_ide_turn` for `AgentDiffDrawer`,
/// `ClarifyingInterviewCard`, and live tool/subagent waterfall chips.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type, Event)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SetIdeAgentEventDto {
    /// Root Set IDE agent turn started.
    TurnStarted {
        /// Owning SQLite `V3` `ai_traces.trace_id`.
        trace_id: String,
        /// Conversation turn identifier.
        turn_id: String,
        /// Optional bound `set_plans.id`.
        plan_id: Option<String>,
        /// Active provider kind.
        provider: AiProviderKindDto,
        /// Primary model identifier.
        model: String,
    },
    /// Streamed reasoning/thinking text fragment (redacted).
    ReasoningDelta {
        /// Owning trace ID.
        trace_id: String,
        /// One-based Rig model turn index.
        turn: u32,
        /// Redacted incremental reasoning fragment.
        delta: String,
    },
    /// Streamed assistant text fragment (redacted).
    TextDelta {
        /// Owning trace ID.
        trace_id: String,
        /// One-based Rig model turn index.
        turn: u32,
        /// Redacted incremental assistant text fragment.
        delta: String,
    },
    /// Tool execution dispatched by Rig.
    ToolCallStarted {
        /// Owning trace ID.
        trace_id: String,
        /// Unique span ID for this tool invocation.
        span_id: String,
        /// Registered tool name (e.g., `"solve_set_arc"`).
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
        /// Parent span ID linking this subagent into the root waterfall.
        parent_span_id: String,
        /// Logical subagent name (e.g., `"critic:pacing"`).
        name: String,
        /// Fast model used by this subagent.
        model: String,
    },
    /// Bounded parallel `JoinSet` subagent finished, failed, or timed out.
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
        status: AiSpanStatusDto,
        /// Wall-clock duration in milliseconds.
        latency_ms: u64,
    },
    /// Agent emitted Rung-0 structured clarifying interview cards.
    ClarifyingQuestions {
        /// Owning trace ID.
        trace_id: String,
        /// Structured clarifying question batch.
        batch: ClarifyingQuestionBatchDto,
    },
    /// Agent produced a reviewable pin-guarded net diff proposal.
    ProposalReady {
        /// Owning trace ID.
        trace_id: String,
        /// Hydrated reviewable proposal for Accept All / Cherry-Pick.
        proposal: Box<PendingSetProposalDto>,
    },
    /// Root turn settled cleanly.
    TurnCompleted {
        /// Owning trace ID.
        trace_id: String,
        /// Turn ID.
        turn_id: String,
        /// Redacted final assistant response text.
        final_text: String,
        /// Total input tokens across the turn.
        input_tokens: u64,
        /// Total output tokens across the turn.
        output_tokens: u64,
        /// Total cached prompt tokens across the turn.
        cached_tokens: u64,
        /// Wall-clock turn latency in milliseconds.
        latency_ms: u64,
    },
    /// Root turn was cancelled via `cancel_set_ide_turn`.
    TurnCancelled {
        /// Owning trace ID.
        trace_id: String,
        /// Turn ID.
        turn_id: String,
        /// Elapsed milliseconds before abort.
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
        /// Elapsed milliseconds before failure.
        latency_ms: u64,
    },
}

/// Live progress event emitted by background Stage-2 `LAION-CLAP` embedding backfill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type, Event)]
pub struct EmbeddingProgressEventDto {
    /// Current lifecycle status of the embedding backfill job.
    pub status: EmbeddingRunStatusDto,
    /// Canonical CLAP model identifier (`"laion_clap_music_v1"`).
    pub model_id: String,
    /// Number of embedded tracks so far.
    pub embedded_tracks: u32,
    /// Total tracks in the library.
    pub total_tracks: u32,
    /// Optional title of the track currently being embedded.
    pub current_track_title: Option<String>,
    /// Optional prioritized playlist ID.
    pub priority_playlist_id: Option<i64>,
    /// Optional human-readable status or error note.
    pub message: Option<String>,
}
