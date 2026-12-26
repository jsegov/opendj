//! Phase 2 Set IDE AI orchestrator, multi-provider `rig-core 0.47` + `rig-agent 0.47` backend
//! (Gemini BYOK first + Anthropic/OpenAI/local OpenAI-compatible drop-ins), Keychain secret
//! management & redaction, 10 flat-schema Rig tools (`<= 4 KiB` outputs), Rig-native
//! [`OpenDjTraceHook`] observability (SQLite `V3` + opt-in OTLP), bounded parallel subagent
//! fan-out, and offline acoustic/musicality evaluation harness for `open-dj`.

pub mod backend;
pub mod config;
pub mod error;
pub mod eval;
pub mod orchestrator;
pub mod secrets;
pub mod telemetry;
pub mod tools;

use opendj_core::{AiProviderKind, AiSpanKind, AiTraceSource};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};

pub use crate::backend::{
    LlmBackend, MockScriptedTurn, MockToolCall, MockUsage, RecordedMockRequest, RigLlmBackend,
    ScriptedMockBackend,
};
pub use crate::config::{
    AiRuntimeConfig, AiThinkingLevel, DEFAULT_FANOUT_TIMEOUT_SECS, DEFAULT_FAST_MODEL,
    DEFAULT_FAST_THINKING_LEVEL, DEFAULT_MAX_AGENT_TURNS, DEFAULT_MAX_FANOUT_CONCURRENCY,
    DEFAULT_PRIMARY_MODEL, DEFAULT_PRIMARY_THINKING_LEVEL, DEFAULT_VOICE_MODEL,
    GEMINI_API_BASE_URL, MAX_SUBAGENT_CONCURRENCY,
};
pub use crate::error::{AiError, Result};
pub use crate::eval::{
    CassetteFixture, DeterministicEvalMetrics, EVAL_SCHEMA_VERSION, EvalCaseRecord, EvalCaseScore,
    EvalScorecard, EvalSuiteCase, EvalSuiteRunner, LlmMusicalityJudge, MusicalityJudge,
    MusicalityScore, OfflineHeuristicJudge, builtin_mock_eval_suite, export_eval_case_jsonl,
    export_trace_as_eval_case, grade_set_plan_deterministic, load_eval_suite_from_path,
    parse_eval_case_jsonl,
};
pub use crate::orchestrator::{
    CriticFeedback, DraftCritiqueReport, FanoutRecipesResult, PivotRationaleEntry,
    SET_IDE_SYSTEM_PREAMBLE, SetIdeOrchestrator, SetIdeTurnRequest, SetIdeTurnResult,
    SubagentFailure, VerifiedTransitionRecipe, check_not_cancelled, compute_context_hash,
    new_subagent_semaphore, restore_rig_history,
};
#[cfg(target_os = "macos")]
pub use crate::secrets::new_macos_keychain_store;
pub use crate::secrets::{
    EnvFileSecretStore, InMemorySecretStore, KEYCHAIN_SERVICE, KeychainSecretStore,
    LayeredSecretStore, REDACTED_PLACEHOLDER, SecretRedactor, SecretStore,
    new_mock_credential_store, parse_dotenv_str, provider_env_var_names, secret_fingerprint_hex,
    sha256_hex,
};
pub use crate::telemetry::{
    AgentStreamEvent, ClarifyingQuestion, ClarifyingQuestionBatch, DbTraceSink, InMemoryTraceSink,
    OpenDjTraceHook, TraceHookConfig, TraceSink, TraceTotals, collect_thought_signatures,
    new_span_id, new_trace_id, now_unix_ms, now_unix_secs,
};
#[cfg(feature = "otel")]
pub use crate::telemetry::{OtelGuard, init_otlp_layer, otel_exporter_layer_ready};
pub use crate::tools::{
    ApplySetPatchArgs, ApplySetPatchTool, AskClarifyingQuestionsArgs, AskClarifyingQuestionsTool,
    AuditionStageCallback, AuditionStagingIntent, DbSemanticScorer, FindBridgeTracksArgs,
    FindBridgeTracksTool, InspectTransitionWindowsArgs, InspectTransitionWindowsTool,
    LintSetPlanArgs, LintSetPlanTool, MAX_TOOL_OUTPUT_BYTES, PreviewBakeCuesArgs,
    PreviewBakeCuesTool, ProposeNextTracksArgs, ProposeNextTracksTool, SET_IDE_TOOL_NAMES,
    SearchLibraryArgs, SearchLibraryTool, SetIdeToolState, SolveSetArcArgs, SolveSetArcTool,
    StageAuditionBlendArgs, StageAuditionBlendTool, ToolError, ToolOutputCap,
    all_set_ide_tool_schemas, flat_tool_schema, is_flat_tool_schema, load_catalog_from_db,
    planner_summary_to_catalog_track, register_set_ide_tools,
};

/// Compile-time and runtime capability summary for `opendj-ai`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AiCrateCapabilities {
    /// Default AI provider backend (`gemini`).
    #[schemars(with = "String")]
    pub default_provider: AiProviderKind,
    /// Default trace source surface (`set_ide`).
    #[schemars(with = "String")]
    pub default_trace_source: AiTraceSource,
    /// Canonical Keychain service identifier (`"dev.opendj.desktop"`).
    pub keychain_service: String,
    /// Whether the native macOS legacy Keychain backend is compiled into this target.
    pub macos_keychain_compiled: bool,
    /// Whether the optional `otel` OTLP exporter feature is enabled.
    pub otel_enabled: bool,
    /// Supported `opendj-db` schema version at build time.
    pub db_schema_version: u32,
    /// Supported `opendj-planner` MIR feature version at build time.
    pub planner_mir_version: u16,
    /// Maximum bounded subagent concurrency permit count.
    pub max_subagent_concurrency: usize,
}

/// Returns the compile-time and runtime capabilities of this `opendj-ai` build.
#[must_use]
pub fn crate_capabilities() -> AiCrateCapabilities {
    let model_ref =
        rig_agent::ModelRef::from(rig_core::providers::gemini::completion::GEMINI_2_5_FLASH);
    let op = rig_core::telemetry::GenAiOperation::GenerateContent;
    tracing::debug!(
        model = model_ref.as_str(),
        operation = ?op,
        span_kind = AiSpanKind::AgentTurn.as_str(),
        "queried opendj-ai capabilities"
    );

    AiCrateCapabilities {
        default_provider: AiProviderKind::default(),
        default_trace_source: AiTraceSource::default(),
        keychain_service: KEYCHAIN_SERVICE.to_owned(),
        macos_keychain_compiled: cfg!(target_os = "macos"),
        otel_enabled: cfg!(feature = "otel"),
        db_schema_version: opendj_db::CURRENT_SCHEMA_VERSION,
        planner_mir_version: opendj_planner::SUPPORTED_MIR_VERSION,
        max_subagent_concurrency: MAX_SUBAGENT_CONCURRENCY,
    }
}

/// Generates a JSON Schema value for a `schemars::JsonSchema` tool argument or capability type.
///
/// # Errors
/// Returns [`AiError::Serialization`] if the generated schema cannot be converted to
/// [`serde_json::Value`].
pub fn tool_json_schema<T: JsonSchema>() -> Result<serde_json::Value> {
    let schema = schema_for!(T);
    Ok(serde_json::to_value(schema)?)
}

/// Applies an RFC 6902 JSON patch to a target JSON document in place.
///
/// # Errors
/// Returns [`AiError::Serialization`] if any patch operation fails against `doc`.
pub fn apply_json_patch(doc: &mut serde_json::Value, patch: &json_patch::Patch) -> Result<()> {
    json_patch::patch(doc, patch)?;
    Ok(())
}
