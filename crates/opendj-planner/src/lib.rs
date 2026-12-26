//! Deterministic genre-extensible DJ transition compatibility, recipe compilation, transition
//! linting, hardware cue baking, canonical set-plan IR, pin-guarded RFC 6902 patching,
//! dynamic-duration Beam/DP set-arc solving, A* + Yen bridge pathfinding, and `<20 ms`
//! Vibe-Pivot next-track exploration for `open-dj`.
//!
//! This crate contains zero `opendj-db`, SQLite, network, or LLM dependencies and builds strictly
//! on shared domain types from [`opendj_core`] plus pluggable traits ([`SemanticScorer`]).

pub mod bake;
pub mod bridge;
pub mod catalog;
pub mod compat;
pub mod error;
pub mod ir;
pub mod lint;
pub mod patch;
pub mod pivot;
pub mod profile;
pub mod recipe;
pub mod solver;

pub use bake::{
    BakeItemStatus, BakePreviewItem, BakePreviewReport, BakeResolution, CueCapCategory,
    CueTimingContext, HardwareTargetProfile, ProposedCue, ProposedCueKind, ResolvedBakePlan,
    TrackBakeInput, TrackBakePreview, preview_bake_cues, propose_transition_cues,
    resolve_bake_operations,
};
pub use bridge::{
    BridgePath, BridgeRequest, CompatibilityReport, DEFAULT_BRIDGE_K, MAX_BRIDGE_HOPS,
    MIN_BRIDGE_HOPS, find_bridge_tracks,
};
pub use catalog::{
    CatalogTrack, NoopSemanticScorer, PlannerCatalog, SemanticScorer, normalize_artist_name,
};
pub use compat::{
    CLEAN_SNAP_BONUS_CENTS, DualModeEval, HarmonicRelation, ModeEval, PitchMode, TrackCompatView,
    evaluate_dual_mode, exact_semitone_snap_bpm, normalized_weights, repitch_semitone_and_cents,
    score_camelot_pair, shift_key_semitones,
};
pub use error::{PlannerError, Result};
pub use ir::{
    ArcActSpec, ArcSpec, PendingSetProposal, PinnedSlotSpec, PlannedTransition, SetLengthTarget,
    SetPlan, SetSlot, TransitionLintReport,
};
pub use lint::{
    LintAutoRepair, LintCode, LintDiagnostic, LintTrackContext, TransitionLintInput,
    apply_lint_repair, beat_feature_u8_to_db, lint_transition,
};
pub use patch::{
    PatchedSetPlan, apply_cherry_picked_ops, apply_pin_guarded_patch, build_plan_patch,
};
pub use pivot::{
    DEFAULT_PIVOT_TOP_N, PivotCandidate, PivotLane, PivotLaneResult, PivotProposals, PivotRequest,
    propose_next_tracks,
};
pub use profile::{
    ArcShape, BeatGridPolicy, CompatibilityPolicy, EnergyCliffRule, GenreProfile,
    HarmonicClashRule, LintProfile, LintSeverity, PhraseMisalignRule, PitchOrDetuneRule,
    StyleProfile, SubBassOverlapRule, TailOverrunRule, TempoJumpPolicy, TransitionArchetype,
    TransitionMode, VocalClashRule,
};
pub use recipe::{
    BarExactOverride, BpmGlideSpec, CompiledTransition, DeckAutomationState, EqLevel, FULL_KILL_DB,
    MAX_EQ_BOOST_DB, OutroLoopSpec, OverrideSource, RankedRecipeProposal, RecipeTrackContext,
    TransitionDeck, TransitionRamp, TransitionRecipe, compile_transition_recipe,
    propose_default_recipes,
};
pub use solver::{
    DEFAULT_BEAM_WIDTH, DEFAULT_DIVERSITY_MAX_PER_PREFIX, DEFAULT_LOOKAHEAD_SLOTS,
    DEFAULT_PREFILTER_K, DEFAULT_RAYON_PARALLEL_THRESHOLD, SolverConfig, resolve_style_profile,
    solve_set_arc,
};

/// MIR feature schema version supported by `opendj-planner`.
pub const SUPPORTED_MIR_VERSION: u16 = opendj_core::CURRENT_MIR_VERSION;
