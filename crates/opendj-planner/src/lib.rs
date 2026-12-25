//! Deterministic genre-extensible DJ transition compatibility, recipe compilation, transition
//! linting, hardware cue baking, and set-arc planning engine for `open-dj`.
//!
//! This Phase-1 core crate contains zero `opendj-db`, network, or LLM dependencies and builds
//! strictly on shared domain types from [`opendj_core`].

pub mod bake;
pub mod compat;
pub mod error;
pub mod lint;
pub mod profile;
pub mod recipe;

pub use bake::{
    BakeItemStatus, BakePreviewItem, BakePreviewReport, BakeResolution, CueCapCategory,
    CueTimingContext, HardwareTargetProfile, ProposedCue, ProposedCueKind, ResolvedBakePlan,
    TrackBakeInput, TrackBakePreview, preview_bake_cues, propose_transition_cues,
    resolve_bake_operations,
};
pub use compat::{
    CLEAN_SNAP_BONUS_CENTS, DualModeEval, HarmonicRelation, ModeEval, PitchMode, TrackCompatView,
    evaluate_dual_mode, exact_semitone_snap_bpm, normalized_weights, repitch_semitone_and_cents,
    score_camelot_pair, shift_key_semitones,
};
pub use error::{PlannerError, Result};
pub use lint::{
    LintAutoRepair, LintCode, LintDiagnostic, LintTrackContext, TransitionLintInput,
    apply_lint_repair, beat_feature_u8_to_db, lint_transition,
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

/// MIR feature schema version supported by `opendj-planner`.
pub const SUPPORTED_MIR_VERSION: u16 = opendj_core::CURRENT_MIR_VERSION;
