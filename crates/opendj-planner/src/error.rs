//! Structured error types for `opendj-planner`.

use thiserror::Error;

/// Convenience result alias for `opendj-planner` operations.
pub type Result<T> = std::result::Result<T, PlannerError>;

/// Errors returned by `opendj-planner` profile validation, recipe compilation, compatibility
/// evaluation, linting, and hardware cue baking.
#[derive(Debug, Error)]
pub enum PlannerError {
    /// Requested built-in style profile identifier does not exist.
    #[error("unknown style profile: '{0}'")]
    UnknownStyleProfile(String),

    /// Style profile configuration violated a domain invariant.
    #[error("invalid style profile '{id}': {reason}")]
    InvalidStyleProfile {
        /// Identifier of the invalid profile.
        id: String,
        /// Explanation of the violated invariant.
        reason: String,
    },

    /// Provided tempo value is non-finite or non-positive.
    #[error("invalid BPM {bpm}: {reason}")]
    InvalidBpm {
        /// Offending BPM value.
        bpm: f32,
        /// Explanation of the violated invariant.
        reason: String,
    },

    /// Transition recipe parameters are structurally invalid.
    #[error("invalid transition recipe: {0}")]
    InvalidRecipe(String),

    /// Bar-exact override cannot be merged onto the compiled transition.
    #[error("invalid bar-exact override at relative beat {rel_beat}: {reason}")]
    InvalidOverride {
        /// Zero-based relative beat of the offending override.
        rel_beat: u32,
        /// Explanation of why the override failed validation.
        reason: String,
    },

    /// Requested cue bake resolution would violate a hardware or domain invariant.
    #[error("invalid cue bake request: {0}")]
    InvalidBakeRequest(String),

    /// Unrecognized planner enum wire value during string parsing.
    #[error("invalid {kind} value: '{value}'")]
    InvalidEnumValue {
        /// Rust enum type name.
        kind: &'static str,
        /// Unrecognized string value.
        value: String,
    },

    /// Underlying `opendj-core` validation error.
    #[error("core domain error: {0}")]
    Core(#[from] opendj_core::CoreError),

    /// JSON serialization or deserialization error.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}
