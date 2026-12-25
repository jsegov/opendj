//! Deterministic DJ transition compatibility, recipe compilation, transition linting, hardware
//! cue baking, and set-arc planning engine for `open-dj`.
//!
//! This crate contains zero network or LLM dependencies and builds strictly on shared domain
//! types from [`opendj_core`].

/// MIR feature schema version supported by `opendj-planner`.
pub const SUPPORTED_MIR_VERSION: u16 = opendj_core::CURRENT_MIR_VERSION;

#[cfg(test)]
mod tests {
    use super::SUPPORTED_MIR_VERSION;

    #[test]
    fn mir_version_matches_core() {
        assert_eq!(SUPPORTED_MIR_VERSION, opendj_core::CURRENT_MIR_VERSION);
    }
}
