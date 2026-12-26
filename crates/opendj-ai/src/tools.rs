//! All 10 `rig_core::tool::Tool` implementations for the `OpenDJ` Set IDE agent, [`DbSemanticScorer`]
//! over `opendj_db::MultiScopeEmbeddingIndex`, flat `schemars 1.x` JSON Schema helpers, and
//! [`ToolOutputCap`] guaranteeing valid JSON `<= 4_096` bytes on every tool response.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use json_patch::Patch;
use opendj_core::{
    EmbeddingScope, FunctionalRole, MusicalKey, TrackId, VocalClass, energy_100_to_1_10,
};
use opendj_db::{LibraryDb, MultiScopeEmbeddingIndex, PlannerCandidateFilter, PlannerTrackSummary};
use opendj_planner::{
    ArcSpec, BridgeRequest, CatalogTrack, CompiledTransition, CueTimingContext,
    HardwareTargetProfile, LintSeverity, PendingSetProposal, PinnedSlotSpec, PitchMode,
    PivotRequest, PlannerCatalog, SemanticScorer, SetLengthTarget, SetPlan, SolverConfig,
    StyleProfile, TrackBakeInput, TransitionArchetype, TransitionLintInput, TransitionLintReport,
    TransitionRecipe, apply_lint_repair, apply_pin_guarded_patch, build_plan_patch,
    compile_transition_recipe, evaluate_dual_mode, find_bridge_tracks, lint_transition,
    preview_bake_cues, propose_default_recipes, propose_next_tracks, propose_transition_cues,
    resolve_style_profile, solve_set_arc,
};
use rig_agent::AgentBuilder;
use rig_core::completion::ToolAnnotations;
use rig_core::tool::{Tool, ToolContext, ToolExecutionError, ToolOutput};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::error::Result;
use crate::telemetry::{
    AgentStreamEvent, ClarifyingQuestion, ClarifyingQuestionBatch, OpenDjTraceHook,
};

/// Strict maximum serialized UTF-8 JSON byte size returned by every Set IDE tool (`4 KiB`).
pub const MAX_TOOL_OUTPUT_BYTES: usize = 4_096;

/// Canonical list of all 10 Set IDE tool names registered on the root Rig agent.
pub const SET_IDE_TOOL_NAMES: [&str; 10] = [
    SearchLibraryTool::NAME,
    SolveSetArcTool::NAME,
    FindBridgeTracksTool::NAME,
    InspectTransitionWindowsTool::NAME,
    LintSetPlanTool::NAME,
    ApplySetPatchTool::NAME,
    ProposeNextTracksTool::NAME,
    StageAuditionBlendTool::NAME,
    PreviewBakeCuesTool::NAME,
    AskClarifyingQuestionsTool::NAME,
];

// =============================================================================
// DbSemanticScorer over MultiScopeEmbeddingIndex
// =============================================================================

/// [`SemanticScorer`] implementation backed by `opendj_db::MultiScopeEmbeddingIndex` (`LAION-CLAP`
/// 512d vectors) plus an optional registry of precomputed text-query embeddings.
#[derive(Clone)]
pub struct DbSemanticScorer {
    index: Arc<MultiScopeEmbeddingIndex>,
    query_vectors: Arc<RwLock<HashMap<String, Vec<f32>>>>,
}

impl fmt::Debug for DbSemanticScorer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let query_count = self.query_vectors.read().map_or(0, |guard| guard.len());
        f.debug_struct("DbSemanticScorer")
            .field("model_id", &self.index.model_id())
            .field("registered_queries", &query_count)
            .finish()
    }
}

impl DbSemanticScorer {
    /// Creates a [`DbSemanticScorer`] wrapping `index`.
    #[must_use]
    pub fn new(index: Arc<MultiScopeEmbeddingIndex>) -> Self {
        Self {
            index,
            query_vectors: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Registers a normalized text-query embedding vector for `query_key` (case-insensitive).
    pub fn register_query_embedding(&self, query_key: impl Into<String>, vector: Vec<f32>) {
        let normalized_key = query_key.into().trim().to_ascii_lowercase();
        if normalized_key.is_empty() || vector.is_empty() {
            return;
        }
        let norm_sq: f32 = vector.iter().map(|v| v * v).sum();
        if !norm_sq.is_finite() || norm_sq <= 1e-12 {
            return;
        }
        let inv = 1.0 / norm_sq.sqrt();
        let unit: Vec<f32> = vector.into_iter().map(|v| v * inv).collect();
        if let Ok(mut guard) = self.query_vectors.write() {
            guard.insert(normalized_key, unit);
        }
    }

    /// Returns a reference to the underlying multi-scope embedding index.
    #[must_use]
    pub fn index(&self) -> &Arc<MultiScopeEmbeddingIndex> {
        &self.index
    }
}

impl SemanticScorer for DbSemanticScorer {
    fn track_similarity(&self, a: TrackId, b: TrackId) -> Option<f32> {
        self.index
            .cross_scope_similarity_by_uuid(a, EmbeddingScope::Track, b, EmbeddingScope::Track)
            .map(|cos| cos.clamp(0.0, 1.0))
    }

    fn outro_to_intro_similarity(&self, from: TrackId, to: TrackId) -> Option<f32> {
        self.index
            .cross_scope_similarity_by_uuid(from, EmbeddingScope::Outro, to, EmbeddingScope::Intro)
            .map(|cos| cos.clamp(0.0, 1.0))
    }

    fn query_similarity(&self, query_key: &str, track: TrackId) -> Option<f32> {
        let key = query_key.trim().to_ascii_lowercase();
        let q_vec = self.query_vectors.read().ok()?.get(&key)?.clone();
        let track_scope = self.index.scope(EmbeddingScope::Track)?;
        let t_vec = track_scope.vector_for_uuid(track)?;
        if q_vec.len() != t_vec.len() || t_vec.is_empty() {
            return None;
        }
        let dot: f32 = q_vec.iter().zip(t_vec.iter()).map(|(a, b)| a * b).sum();
        dot.is_finite().then(|| dot.clamp(0.0, 1.0))
    }
}

// =============================================================================
// ToolOutputCap (`<= 4_096 B` Valid JSON Guarantee) & Flat Schema Helpers
// =============================================================================

/// Enforces that every tool returns compact, syntactically valid JSON within [`MAX_TOOL_OUTPUT_BYTES`],
/// cleanly pruning candidate lists rather than slicing mid-JSON.
#[derive(Debug, Clone, Copy)]
pub struct ToolOutputCap {
    max_bytes: usize,
}

impl Default for ToolOutputCap {
    fn default() -> Self {
        Self {
            max_bytes: MAX_TOOL_OUTPUT_BYTES,
        }
    }
}

impl ToolOutputCap {
    /// Creates a [`ToolOutputCap`] with an explicit byte budget (default `4_096`).
    #[must_use]
    pub const fn new(max_bytes: usize) -> Self {
        Self { max_bytes }
    }

    /// Returns the configured byte limit.
    #[must_use]
    pub const fn max_bytes(self) -> usize {
        self.max_bytes
    }

    /// Caps `value` into valid JSON strictly `<= self.max_bytes`, shrinking candidate arrays
    /// and long text fields gracefully before falling back to a minimal valid summary object.
    ///
    /// # Errors
    /// Returns [`crate::AiError::Serialization`] only if JSON serialization fails unexpectedly.
    pub fn cap_value(self, value: &Value) -> Result<Value> {
        if serialized_len(value)? <= self.max_bytes {
            return Ok(value.clone());
        }

        let mut capped = value.clone();

        if let Value::Object(ref mut map) = capped {
            // 1. Iteratively pop from array fields (largest first) while marking `truncated: true`.
            loop {
                if serialized_len(&Value::Object(map.clone()))? <= self.max_bytes {
                    return Ok(capped);
                }

                // First check top-level arrays, then nested lane candidate arrays.
                let largest_top_key = map
                    .iter()
                    .filter_map(|(k, v)| match v {
                        Value::Array(arr) if !arr.is_empty() => Some((k.clone(), arr.len())),
                        _ => None,
                    })
                    .max_by_key(|(_, len)| *len)
                    .map(|(k, _)| k);

                if let Some(key) = largest_top_key {
                    // For lane objects (`lanes: [{ candidates: [...] }]`), trim nested candidates
                    // before dropping entire lanes so every lane remains represented.
                    let trimmed_nested = if key == "lanes" {
                        map.get_mut("lanes").is_some_and(trim_largest_nested_array)
                    } else {
                        false
                    };
                    if !trimmed_nested && let Some(Value::Array(arr)) = map.get_mut(&key) {
                        let _ = arr.pop();
                    }
                    map.insert("truncated".to_owned(), Value::Bool(true));
                    continue;
                }

                // 2. Next shrink the longest top-level string field cleanly on char boundaries.
                let longest_str_key = map
                    .iter()
                    .filter_map(|(k, v)| match v {
                        Value::String(s) if s.len() > 64 => Some((k.clone(), s.len())),
                        _ => None,
                    })
                    .max_by_key(|(_, len)| *len)
                    .map(|(k, _)| k);

                if let Some(key) = longest_str_key {
                    if let Some(Value::String(s)) = map.get_mut(&key) {
                        let new_char_len = (s.chars().count() / 2).max(32);
                        let shortened: String = s.chars().take(new_char_len).collect();
                        *s = format!("{shortened}...");
                    }
                    map.insert("truncated".to_owned(), Value::Bool(true));
                    continue;
                }

                // 3. Remove bulky optional nested objects if still over budget.
                let removable_key = map
                    .iter()
                    .filter(|(k, _)| k.as_str() != "truncated" && k.as_str() != "ok")
                    .max_by_key(|(_, v)| serde_json::to_vec(v).map_or(0, |b| b.len()))
                    .map(|(k, _)| k.clone());

                if let Some(key) = removable_key {
                    map.remove(&key);
                    map.insert("truncated".to_owned(), Value::Bool(true));
                } else {
                    break;
                }
            }
        }

        if serialized_len(&capped)? <= self.max_bytes {
            return Ok(capped);
        }

        Ok(json!({
            "truncated": true,
            "byte_cap": self.max_bytes
        }))
    }

    /// Serializes `value` as a capped [`ToolOutput`] JSON block guaranteed `<= self.max_bytes`.
    ///
    /// # Errors
    /// Returns [`crate::AiError::Serialization`] if `value` cannot be converted to JSON.
    pub fn into_tool_output(self, value: &Value) -> Result<ToolOutput> {
        let capped = self.cap_value(value)?;
        Ok(ToolOutput::json(capped))
    }
}

fn trim_largest_nested_array(lanes_val: &mut Value) -> bool {
    let Value::Array(lanes) = lanes_val else {
        return false;
    };
    let mut best_idx = None;
    let mut best_len = 0_usize;
    for (idx, lane) in lanes.iter().enumerate() {
        if let Some(Value::Array(cands)) = lane.get("candidates")
            && cands.len() > best_len
        {
            best_len = cands.len();
            best_idx = Some(idx);
        }
    }
    if best_len > 1
        && let Some(idx) = best_idx
        && let Some(Value::Array(cands)) = lanes[idx].get_mut("candidates")
    {
        let _ = cands.pop();
        return true;
    }
    false
}

fn serialized_len(value: &Value) -> Result<usize> {
    Ok(serde_json::to_vec(value)?.len())
}

/// Generates a flat, Gemini-compatible JSON Schema object (`type: "object"`, zero `$defs`, zero
/// `$ref`, zero `oneOf`/`anyOf`/`allOf` unions) from a `schemars::JsonSchema` args struct.
#[must_use]
pub fn flat_tool_schema<T: JsonSchema>() -> Value {
    let raw = serde_json::to_value(schema_for!(T)).unwrap_or_else(|_| json!({ "type": "object" }));
    flatten_schema_value(raw)
}

fn flatten_schema_value(value: Value) -> Value {
    match value {
        Value::Object(mut map) => {
            map.remove("$schema");
            map.remove("$defs");
            map.remove("definitions");
            map.remove("title");

            // Normalize schemars 1.x nullable primitive arrays `["string", "null"]` -> `"string"`.
            if let Some(Value::Array(types)) = map.get("type").cloned() {
                let non_null: Vec<Value> = types
                    .into_iter()
                    .filter(|t| t.as_str() != Some("null"))
                    .collect();
                if non_null.len() == 1
                    && let Some(single) = non_null.into_iter().next()
                {
                    map.insert("type".to_owned(), single);
                }
            }

            // Normalize `anyOf: [{type: X}, {type: "null"}]` into flat `{type: X}`.
            if let Some(Value::Array(variants)) = map.remove("anyOf") {
                let non_null: Vec<Value> = variants
                    .into_iter()
                    .filter(|v| v.get("type").and_then(Value::as_str) != Some("null"))
                    .collect();
                if non_null.len() == 1
                    && let Some(Value::Object(inner)) = non_null.into_iter().next()
                {
                    for (k, v) in inner {
                        map.entry(k).or_insert(v);
                    }
                }
            }

            // Recursively clean nested property schemas and array item schemas.
            let keys: Vec<String> = map.keys().cloned().collect();
            for k in keys {
                if let Some(v) = map.remove(&k) {
                    map.insert(k, flatten_schema_value(v));
                }
            }
            Value::Object(map)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(flatten_schema_value).collect()),
        other => other,
    }
}

/// Validates that `schema` is a flat JSON Schema object without `$ref`, `$defs`, `definitions`,
/// `oneOf`, `anyOf`, or `allOf` (required for reliable Gemini function calling).
#[must_use]
pub fn is_flat_tool_schema(schema: &Value) -> bool {
    let Some(obj) = schema.as_object() else {
        return false;
    };
    if obj.get("type").and_then(Value::as_str) != Some("object") {
        return false;
    }
    !contains_disallowed_schema_keywords(schema)
}

fn contains_disallowed_schema_keywords(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            for (k, v) in map {
                if matches!(
                    k.as_str(),
                    "$ref" | "$defs" | "definitions" | "oneOf" | "anyOf" | "allOf"
                ) {
                    return true;
                }
                if contains_disallowed_schema_keywords(v) {
                    return true;
                }
            }
            false
        }
        Value::Array(arr) => arr.iter().any(contains_disallowed_schema_keywords),
        _ => false,
    }
}

// =============================================================================
// Audition Staging Callback & Shared Set IDE Tool Runtime State
// =============================================================================

/// Structured audition blend staging intent produced by `stage_audition_blend` for desktop UI /
/// audio engine execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditionStagingIntent {
    /// Outgoing track portable UUID.
    pub from_track_uuid: TrackId,
    /// Incoming track portable UUID.
    pub to_track_uuid: TrackId,
    /// Optional 0-based set slot index (`from_slot`).
    pub slot_index: Option<u32>,
    /// Target playback BPM for the blend audition.
    pub target_bpm: f32,
    /// Whether Key Lock (Master Tempo) is enabled on the incoming deck.
    pub key_lock: bool,
    /// Pre-roll lead-in bars before transition start (default `4`).
    pub preroll_bars: u8,
    /// Parameterized transition recipe staged for auditioning.
    pub recipe: TransitionRecipe,
    /// Compiled beat-quantized transition ready for RT audio playback & WebGL2 ghost curves.
    pub compiled: CompiledTransition,
    /// Whether an attached host audio runtime acknowledged live staging.
    pub host_staged: bool,
    /// Concise DJ-facing confirmation message.
    pub message: String,
}

/// Optional host callback invoked by `stage_audition_blend` (e.g., Tauri desktop audition bridge).
pub trait AuditionStageCallback: Send + Sync + fmt::Debug {
    /// Attempts to stage `intent` on the live host audio engine, returning an optional status note.
    ///
    /// # Errors
    /// Returns [`crate::AiError::Tool`] if host staging fails.
    fn stage_blend(&self, intent: &AuditionStagingIntent) -> Result<String>;
}

/// Shared mutable session state accessed by all 10 Set IDE tools during an orchestrator turn.
#[derive(Clone)]
pub struct SetIdeToolState {
    /// Local SQLite library database handle.
    pub db: Arc<LibraryDb>,
    /// Pre-indexed planner catalog for fast deterministic planning and search.
    pub catalog: Arc<PlannerCatalog>,
    /// Pluggable semantic similarity scorer (`DbSemanticScorer` or `NoopSemanticScorer`).
    pub semantic_scorer: Arc<dyn SemanticScorer>,
    /// Optional custom style profiles consulted before built-ins.
    pub custom_profiles: Arc<Vec<StyleProfile>>,
    /// Base committed [`SetPlan`] prior to this turn (for computing one net diff proposal).
    pub base_plan: Arc<RwLock<Option<SetPlan>>>,
    /// In-memory working draft mutated by `solve_set_arc` and `apply_set_patch`.
    pub working_plan: Arc<RwLock<Option<SetPlan>>>,
    /// Latest reviewable net diff [`PendingSetProposal`] emitted by this turn.
    pub pending_proposal: Arc<RwLock<Option<PendingSetProposal>>>,
    /// Latest Rung-0 [`ClarifyingQuestionBatch`] emitted by `ask_clarifying_questions`.
    pub clarifying_questions: Arc<RwLock<Option<ClarifyingQuestionBatch>>>,
    /// Audition intents staged during this turn.
    pub staged_auditions: Arc<RwLock<Vec<AuditionStagingIntent>>>,
    /// Optional host callback invoked by `stage_audition_blend`.
    pub audition_callback: Option<Arc<dyn AuditionStageCallback>>,
    /// Active [`OpenDjTraceHook`] for emitting lint spans and structured UI stream events.
    pub trace_hook: Option<OpenDjTraceHook>,
}

impl fmt::Debug for SetIdeToolState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SetIdeToolState")
            .field("catalog_tracks", &self.catalog.len())
            .field("has_audition_callback", &self.audition_callback.is_some())
            .field("has_trace_hook", &self.trace_hook.is_some())
            .finish_non_exhaustive()
    }
}

impl SetIdeToolState {
    /// Creates a new [`SetIdeToolState`] for a single Set IDE turn.
    #[must_use]
    pub fn new(
        db: Arc<LibraryDb>,
        catalog: Arc<PlannerCatalog>,
        semantic_scorer: Arc<dyn SemanticScorer>,
        custom_profiles: Arc<Vec<StyleProfile>>,
        initial_plan: Option<SetPlan>,
        audition_callback: Option<Arc<dyn AuditionStageCallback>>,
        trace_hook: Option<OpenDjTraceHook>,
    ) -> Self {
        Self {
            db,
            catalog,
            semantic_scorer,
            custom_profiles,
            base_plan: Arc::new(RwLock::new(initial_plan.clone())),
            working_plan: Arc::new(RwLock::new(initial_plan)),
            pending_proposal: Arc::new(RwLock::new(None)),
            clarifying_questions: Arc::new(RwLock::new(None)),
            staged_auditions: Arc::new(RwLock::new(Vec::new())),
            audition_callback,
            trace_hook,
        }
    }

    /// Reads a cloned snapshot of the current in-memory working [`SetPlan`].
    #[must_use]
    pub fn working_plan_snapshot(&self) -> Option<SetPlan> {
        self.working_plan.read().ok().and_then(|g| g.clone())
    }

    /// Reads a cloned snapshot of the latest [`PendingSetProposal`].
    #[must_use]
    pub fn pending_proposal_snapshot(&self) -> Option<PendingSetProposal> {
        self.pending_proposal.read().ok().and_then(|g| g.clone())
    }

    /// Reads a cloned snapshot of any Rung-0 [`ClarifyingQuestionBatch`].
    #[must_use]
    pub fn clarifying_questions_snapshot(&self) -> Option<ClarifyingQuestionBatch> {
        self.clarifying_questions
            .read()
            .ok()
            .and_then(|g| g.clone())
    }

    /// Reads a cloned snapshot of all staged audition intents.
    #[must_use]
    pub fn staged_auditions_snapshot(&self) -> Vec<AuditionStagingIntent> {
        self.staged_auditions
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    fn resolve_style(
        &self,
        style_id: Option<&str>,
    ) -> std::result::Result<StyleProfile, ToolError> {
        let id = style_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                self.working_plan_snapshot()
                    .map(|plan| plan.style_profile_id)
            })
            .unwrap_or_else(|| "house_marathon".to_owned());
        resolve_style_profile(&id, &self.custom_profiles)
            .map_err(|err| ToolError::new(err.to_string()))
    }
}

/// Hydrates a [`PlannerCatalog`] directly from `LibraryDb` (`tracks` + `track_mir_features` +
/// `track_phrases`).
///
/// # Errors
/// Returns [`crate::AiError::Db`] if querying SQLite fails.
pub fn load_catalog_from_db(db: &LibraryDb) -> Result<PlannerCatalog> {
    let summaries = db.load_planner_candidates(&PlannerCandidateFilter::default())?;
    let mut tracks = Vec::with_capacity(summaries.len());
    for summary in summaries {
        let phrases = db.get_track_phrases(summary.track_id).unwrap_or_default();
        tracks.push(planner_summary_to_catalog_track(summary, phrases));
    }
    Ok(PlannerCatalog::new(tracks))
}

/// Converts a persisted [`PlannerTrackSummary`] + phrases into a portable [`CatalogTrack`].
#[must_use]
pub fn planner_summary_to_catalog_track(
    summary: PlannerTrackSummary,
    phrases: Vec<opendj_core::TrackPhrase>,
) -> CatalogTrack {
    let bpm = summary.bpm_x100.map_or(124.0, |v| f32::from(v) / 100.0);
    let duration_sec = (summary.duration_ms / 1_000).max(30);
    let tags = extract_tags_from_json(&summary.mir.tags_json, summary.genre.as_deref());

    let subgenre_primary = summary.mir.subgenre_primary.or_else(|| {
        summary
            .genre
            .as_deref()
            .map(str::trim)
            .filter(|g| !g.is_empty())
            .map(str::to_owned)
    });

    CatalogTrack {
        track_uuid: summary.track_uuid,
        track_id: Some(summary.track_id),
        title: summary.title,
        artist: summary.artist,
        artist_id: 0,
        bpm,
        key: summary.key,
        duration_sec,
        energy_overall: summary.mir.energy_overall.clamp(1, 100),
        energy_peak: summary.mir.energy_peak.clamp(1, 100),
        bass_density: summary.mir.bass_density,
        mid_density: summary.mir.mid_density,
        kick_strength: summary.mir.kick_strength,
        perc_brightness: summary.mir.perc_brightness,
        groove_swing_x1000: summary.mir.groove_swing_x1000,
        vocal_ratio_x1000: summary.mir.vocal_ratio_x1000,
        vocal_class: summary.mir.vocal_class,
        intro_mix_bars: summary.mir.intro_mix_bars,
        outro_mix_bars: summary.mir.outro_mix_bars,
        intro_atonal: summary.mir.intro_atonal,
        outro_atonal: summary.mir.outro_atonal,
        functional_role: summary.mir.functional_role,
        subgenre_primary,
        tags,
        phrases,
    }
}

fn extract_tags_from_json(tags_json: &str, genre: Option<&str>) -> Vec<String> {
    let mut tags = Vec::new();
    if let Some(g) = genre
        && !g.trim().is_empty()
    {
        tags.push(g.trim().to_owned());
    }
    if let Ok(val) = serde_json::from_str::<Value>(tags_json) {
        collect_json_tag_strings(&val, &mut tags);
    }
    tags.sort();
    tags.dedup();
    tags
}

fn collect_json_tag_strings(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::String(s) if !s.trim().is_empty() => out.push(s.trim().to_owned()),
        Value::Array(arr) => {
            for item in arr {
                collect_json_tag_strings(item, out);
            }
        }
        Value::Object(map) => {
            for v in map.values() {
                collect_json_tag_strings(v, out);
            }
        }
        _ => {}
    }
}

/// Registers all 10 Set IDE [`Tool`]s onto `builder` sharing `state`.
#[must_use]
pub fn register_set_ide_tools(builder: AgentBuilder, state: SetIdeToolState) -> AgentBuilder {
    builder
        .tool(SearchLibraryTool::new(state.clone()))
        .tool(SolveSetArcTool::new(state.clone()))
        .tool(FindBridgeTracksTool::new(state.clone()))
        .tool(InspectTransitionWindowsTool::new(state.clone()))
        .tool(LintSetPlanTool::new(state.clone()))
        .tool(ApplySetPatchTool::new(state.clone()))
        .tool(ProposeNextTracksTool::new(state.clone()))
        .tool(StageAuditionBlendTool::new(state.clone()))
        .tool(PreviewBakeCuesTool::new(state.clone()))
        .tool(AskClarifyingQuestionsTool::new(state))
}

/// Returns a map of all 10 Set IDE tool names to their flat JSON Schemas (for validation & docs).
#[must_use]
pub fn all_set_ide_tool_schemas() -> Vec<(&'static str, Value)> {
    vec![
        (
            SearchLibraryTool::NAME,
            flat_tool_schema::<SearchLibraryArgs>(),
        ),
        (SolveSetArcTool::NAME, flat_tool_schema::<SolveSetArcArgs>()),
        (
            FindBridgeTracksTool::NAME,
            flat_tool_schema::<FindBridgeTracksArgs>(),
        ),
        (
            InspectTransitionWindowsTool::NAME,
            flat_tool_schema::<InspectTransitionWindowsArgs>(),
        ),
        (LintSetPlanTool::NAME, flat_tool_schema::<LintSetPlanArgs>()),
        (
            ApplySetPatchTool::NAME,
            flat_tool_schema::<ApplySetPatchArgs>(),
        ),
        (
            ProposeNextTracksTool::NAME,
            flat_tool_schema::<ProposeNextTracksArgs>(),
        ),
        (
            StageAuditionBlendTool::NAME,
            flat_tool_schema::<StageAuditionBlendArgs>(),
        ),
        (
            PreviewBakeCuesTool::NAME,
            flat_tool_schema::<PreviewBakeCuesArgs>(),
        ),
        (
            AskClarifyingQuestionsTool::NAME,
            flat_tool_schema::<AskClarifyingQuestionsArgs>(),
        ),
    ]
}

// =============================================================================
// Typed Tool Error (Surfaces Clear Actionable Feedback to the Model)
// =============================================================================

/// Error returned by Set IDE tools before Rig maps it into [`ToolExecutionError`].
#[derive(Debug, Clone, thiserror::Error)]
#[error("{message}")]
pub struct ToolError {
    message: String,
    refused: bool,
}

impl ToolError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            refused: false,
        }
    }

    fn refused(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            refused: true,
        }
    }

    fn into_execution_error(self) -> ToolExecutionError {
        if self.refused {
            ToolExecutionError::refused(self.message)
        } else {
            ToolExecutionError::invalid_args(self.message)
        }
    }
}

fn cap_tool_json(value: &Value) -> std::result::Result<ToolOutput, ToolError> {
    ToolOutputCap::default()
        .into_tool_output(value)
        .map_err(|err| ToolError::new(err.to_string()))
}

fn parse_track_uuid(raw: &str, field: &str) -> std::result::Result<TrackId, ToolError> {
    TrackId::from_str(raw.trim())
        .map_err(|err| ToolError::new(format!("invalid UUID for '{field}': {err}")))
}

fn parse_vocal_class(raw: &str) -> std::result::Result<VocalClass, ToolError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "instrumental" => Ok(VocalClass::Instrumental),
        "chops" => Ok(VocalClass::Chops),
        "lead" => Ok(VocalClass::Lead),
        other => Err(ToolError::new(format!(
            "invalid vocal_class '{other}' (expected instrumental|chops|lead)"
        ))),
    }
}

fn parse_functional_role(raw: &str) -> std::result::Result<FunctionalRole, ToolError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "opener" => Ok(FunctionalRole::Opener),
        "roller" => Ok(FunctionalRole::Roller),
        "bridge" => Ok(FunctionalRole::Bridge),
        "peak_weapon" => Ok(FunctionalRole::PeakWeapon),
        "breather" => Ok(FunctionalRole::Breather),
        other => Err(ToolError::new(format!(
            "invalid functional_role '{other}' (expected opener|roller|bridge|peak_weapon|breather)"
        ))),
    }
}

// =============================================================================
// Tool 1: search_library
// =============================================================================

/// Flat arguments for [`SearchLibraryTool`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SearchLibraryArgs {
    /// Free-text search query matching title, artist, subgenre, tags, or vibe prompt.
    pub query: Option<String>,
    /// Optional minimum BPM inclusive.
    pub bpm_min: Option<f32>,
    /// Optional maximum BPM inclusive.
    pub bpm_max: Option<f32>,
    /// Optional minimum energy (`1..=100`).
    pub energy_min: Option<u8>,
    /// Optional maximum energy (`1..=100`).
    pub energy_max: Option<u8>,
    /// Optional Camelot key filter (e.g. `"8A"`, `"10B"`).
    pub camelot_key: Option<String>,
    /// Optional vocal density filter (`"instrumental"`, `"chops"`, `"lead"`).
    pub vocal_class: Option<String>,
    /// Optional functional role filter (`"opener"`, `"roller"`, `"bridge"`, `"peak_weapon"`, `"breather"`).
    pub functional_role: Option<String>,
    /// Optional case-insensitive subgenre substring filter.
    pub subgenre: Option<String>,
    /// Maximum candidate tracks to return (clamped `1..=25`, default `12`).
    pub limit: Option<u32>,
}

/// Tool 1 (`search_library`): searches the DJ's library across FTS5 metadata, MIR descriptors,
/// Camelot/BPM filters, and optional CLAP text-query embeddings.
#[derive(Debug, Clone)]
pub struct SearchLibraryTool {
    state: SetIdeToolState,
}

impl SearchLibraryTool {
    /// Creates a new [`SearchLibraryTool`].
    #[must_use]
    pub const fn new(state: SetIdeToolState) -> Self {
        Self { state }
    }
}

impl Tool for SearchLibraryTool {
    const NAME: &'static str = "search_library";
    type Args = SearchLibraryArgs;
    type Output = ToolOutput;
    type Error = ToolError;

    fn description(&self) -> String {
        "Search the DJ library by free-text vibe/title/artist query, BPM range, energy range, \
         Camelot key, vocal density, functional role, or subgenre. Returns compact track summaries \
         capped under 4 KB."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        flat_tool_schema::<Self::Args>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Search Library")
            .with_read_only(true)
            .with_open_world(false)
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        error.into_execution_error()
    }

    fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> impl std::future::Future<Output = std::result::Result<Self::Output, Self::Error>> + Send
    {
        std::future::ready(self.execute(&args))
    }
}

impl SearchLibraryTool {
    #[allow(clippy::too_many_lines)]
    fn execute(&self, args: &SearchLibraryArgs) -> std::result::Result<ToolOutput, ToolError> {
        let limit = args.limit.unwrap_or(12).clamp(1, 25) as usize;
        let vocal_filter = args
            .vocal_class
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(parse_vocal_class)
            .transpose()?;
        let role_filter = args
            .functional_role
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(parse_functional_role)
            .transpose()?;
        let key_filter = args
            .camelot_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_uppercase);
        let subgenre_filter = args
            .subgenre
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);
        let query_norm = args
            .query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);

        // Collect FTS5 rank boosts from SQLite when query text is present.
        let mut fts_ranks: HashMap<TrackId, f32> = HashMap::new();
        if let Some(q) = &query_norm
            && let Ok(page) = self.state.db.search_tracks_mir_fts(q, 0, 50)
        {
            for (rank, rec) in page.tracks.into_iter().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let boost = 1.0 - (rank as f32 * 0.015).min(0.6);
                fts_ranks.insert(rec.metadata.id, boost);
            }
        }

        let mut scored: Vec<(&CatalogTrack, f32, Option<f32>)> = Vec::new();
        for track in self.state.catalog.tracks() {
            if let Some(min_bpm) = args.bpm_min
                && track.bpm < min_bpm
            {
                continue;
            }
            if let Some(max_bpm) = args.bpm_max
                && track.bpm > max_bpm
            {
                continue;
            }
            if let Some(min_e) = args.energy_min
                && track.energy_overall < min_e
            {
                continue;
            }
            if let Some(max_e) = args.energy_max
                && track.energy_overall > max_e
            {
                continue;
            }
            if let Some(vc) = vocal_filter
                && track.vocal_class != vc
            {
                continue;
            }
            if let Some(role) = role_filter
                && track.functional_role != Some(role)
            {
                continue;
            }
            if let Some(ref key_req) = key_filter
                && track.camelot() != Some(key_req.as_str())
            {
                continue;
            }
            if let Some(ref sub_req) = subgenre_filter {
                let matches_sub = track
                    .subgenre_primary
                    .as_deref()
                    .is_some_and(|s| s.to_ascii_lowercase().contains(sub_req))
                    || track
                        .tags
                        .iter()
                        .any(|tag| tag.to_ascii_lowercase().contains(sub_req));
                if !matches_sub {
                    continue;
                }
            }

            let mut score = 0.5_f32;
            let mut sem_sim = None;

            if let Some(ref q) = query_norm {
                let mut text_hit = fts_ranks.get(&track.track_uuid).copied().unwrap_or(0.0);
                let haystack_match = track.title.to_ascii_lowercase().contains(q)
                    || track.artist.to_ascii_lowercase().contains(q)
                    || track
                        .subgenre_primary
                        .as_deref()
                        .is_some_and(|s| s.to_ascii_lowercase().contains(q))
                    || track
                        .tags
                        .iter()
                        .any(|t| t.to_ascii_lowercase().contains(q));
                if haystack_match {
                    text_hit = text_hit.max(0.85);
                } else {
                    // Token-level match across multi-word prompts.
                    let tokens: Vec<&str> = q.split_whitespace().collect();
                    if !tokens.is_empty() {
                        let matched = tokens
                            .iter()
                            .filter(|tok| {
                                track.title.to_ascii_lowercase().contains(*tok)
                                    || track.artist.to_ascii_lowercase().contains(*tok)
                                    || track
                                        .subgenre_primary
                                        .as_deref()
                                        .is_some_and(|s| s.to_ascii_lowercase().contains(*tok))
                                    || track
                                        .tags
                                        .iter()
                                        .any(|t| t.to_ascii_lowercase().contains(*tok))
                            })
                            .count();
                        if matched > 0 {
                            #[allow(clippy::cast_precision_loss)]
                            let frac = matched as f32 / tokens.len() as f32;
                            text_hit = text_hit.max(0.45 * frac + 0.25);
                        }
                    }
                }

                sem_sim = self
                    .state
                    .semantic_scorer
                    .query_similarity(q, track.track_uuid);

                if text_hit <= 0.0 && sem_sim.is_none() {
                    continue;
                }
                score = text_hit + sem_sim.unwrap_or(0.0) * 0.6;
            }

            scored.push((track, score, sem_sim));
        }

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.track_uuid.cmp(&b.0.track_uuid))
        });

        let total_matches = scored.len();
        let tracks_json: Vec<Value> = scored
            .into_iter()
            .take(limit)
            .map(|(t, score, sem_sim)| {
                json!({
                    "track_uuid": t.track_uuid.to_string(),
                    "title": t.title,
                    "artist": t.artist,
                    "bpm": (t.bpm * 10.0).round() / 10.0,
                    "camelot": t.camelot().unwrap_or("?"),
                    "energy": t.energy_overall,
                    "vocal": t.vocal_class,
                    "role": t.functional_role,
                    "subgenre": t.subgenre_primary,
                    "intro_bars": t.intro_mix_bars,
                    "outro_bars": t.outro_mix_bars,
                    "score": (score * 100.0).round() / 100.0,
                    "semantic_similarity": sem_sim.map(|s| (s * 1000.0).round() / 1000.0),
                })
            })
            .collect();

        cap_tool_json(&json!({
            "total_matches": total_matches,
            "returned": tracks_json.len(),
            "tracks": tracks_json,
        }))
    }
}

// =============================================================================
// Tool 2: solve_set_arc
// =============================================================================

/// Flat arguments for [`SolveSetArcTool`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SolveSetArcArgs {
    /// Human-readable set title (optional; defaults from prompt/style).
    pub title: Option<String>,
    /// Creative DJ prompt describing the set journey and vibe.
    pub prompt: String,
    /// Style profile identifier (e.g., `"house_marathon"`, `"tech_house_club"`, `"progressive_festival"`, `"open_format"`, `"hiphop_quickmix"`, `"dnb_roller"`).
    pub style_profile_id: Option<String>,
    /// Target duration in minutes (e.g., `60`, `120`, `240`). Mutually exclusive with `track_count`.
    pub duration_minutes: Option<u32>,
    /// Exact target track count (e.g., `8`, `16`). Used when `duration_minutes` is not specified.
    pub track_count: Option<u32>,
    /// Minimum slots before the same artist may reappear.
    pub artist_cooldown_slots: Option<u32>,
    /// Whether Key Lock OFF semitone-snap transitions are permitted.
    pub allow_key_lock_off: Option<bool>,
    /// Maximum fractional BPM stretch allowed (e.g., `0.065` for `±6.5%`).
    pub max_bpm_drift_pct: Option<f32>,
    /// Optional seed track UUID strings encouraged in the solved arc.
    pub seed_track_uuids: Option<Vec<String>>,
    /// Optional genre/vibe affinity tags (e.g., `["tech house", "minimal", "deep tech"]` or
    /// `["progressive house", "big room", "mainstage"]`) applied to steer solver selection and
    /// penalize out-of-vibe genre clashes.
    pub vibe_tags: Option<Vec<String>>,
    /// Optional JSON array string of pinned slot anchors: `[{"slot_index":0,"track_uuid":"..."}]`.
    pub pinned_slots_json: Option<String>,
}

/// Tool 2 (`solve_set_arc`): invokes `opendj_planner::solve_set_arc` Beam/DP solver over the
/// library catalog and updates the in-memory working [`SetPlan`].
#[derive(Debug, Clone)]
pub struct SolveSetArcTool {
    state: SetIdeToolState,
}

impl SolveSetArcTool {
    /// Creates a new [`SolveSetArcTool`].
    #[must_use]
    pub const fn new(state: SetIdeToolState) -> Self {
        Self { state }
    }
}

impl Tool for SolveSetArcTool {
    const NAME: &'static str = "solve_set_arc";
    type Args = SolveSetArcArgs;
    type Output = ToolOutput;
    type Error = ToolError;

    fn description(&self) -> String {
        "Solve a full DJ set arc for any requested duration (e.g. 30m, 1h, 2h, 4h) or exact track \
         count using the deterministic Rayon Beam/DP solver with harmonic, BPM, artist-cooldown, \
         and pinned-slot guarantees. Stores the solved plan in the working draft."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        flat_tool_schema::<Self::Args>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Solve Set Arc")
            .with_read_only(false)
            .with_open_world(false)
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        error.into_execution_error()
    }

    fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> impl std::future::Future<Output = std::result::Result<Self::Output, Self::Error>> + Send
    {
        std::future::ready(self.execute(args))
    }
}

impl SolveSetArcTool {
    #[allow(clippy::too_many_lines)]
    fn execute(&self, args: SolveSetArcArgs) -> std::result::Result<ToolOutput, ToolError> {
        let style = self.state.resolve_style(args.style_profile_id.as_deref())?;
        let length_target = match (args.duration_minutes, args.track_count) {
            (Some(mins), _) => SetLengthTarget::DurationMinutes(mins.max(1)),
            (None, Some(count)) => SetLengthTarget::TrackCount(count.max(1)),
            (None, None) => SetLengthTarget::DurationMinutes(60),
        };

        let prompt_lower = args.prompt.to_ascii_lowercase();
        let mut arc = if args.style_profile_id.is_none()
            && (prompt_lower.contains("club space") || prompt_lower.contains("sunrise"))
        {
            let mut preset = ArcSpec::club_space_sunrise(length_target);
            if let Some(title) = args.title.filter(|t| !t.trim().is_empty()) {
                preset.title = title;
            }
            if !args.prompt.trim().is_empty() {
                preset.prompt.clone_from(&args.prompt);
            }
            preset
        } else {
            let title = args
                .title
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_else(|| format!("{} Set", style.genre.display_name));
            ArcSpec::dynamic_for_style(title, args.prompt.clone(), &style, length_target)
        };

        if let Some(cooldown) = args.artist_cooldown_slots {
            arc.artist_cooldown_slots = cooldown;
        }
        if let Some(allow_kl_off) = args.allow_key_lock_off {
            arc.allow_key_lock_off = allow_kl_off;
        }
        if let Some(drift) = args.max_bpm_drift_pct {
            arc.max_bpm_drift_pct = drift;
        }
        if let Some(seeds) = args.seed_track_uuids {
            for raw in seeds {
                arc.seed_track_uuids
                    .push(parse_track_uuid(&raw, "seed_track_uuids")?);
            }
        }
        if let Some(vibe_tags) = args.vibe_tags {
            let cleaned: Vec<String> = vibe_tags
                .into_iter()
                .map(|t| t.trim().to_owned())
                .filter(|t| !t.is_empty())
                .collect();
            if !cleaned.is_empty() {
                for act in &mut arc.acts {
                    act.vibe_tags.clone_from(&cleaned);
                }
            }
        }
        if let Some(pinned_json) = args.pinned_slots_json.filter(|s| !s.trim().is_empty()) {
            let parsed: Vec<PinnedSlotSpec> = serde_json::from_str(&pinned_json)
                .map_err(|err| ToolError::new(format!("invalid pinned_slots_json: {err}")))?;
            arc.pinned_slots = parsed;
        }

        let solver_cfg = SolverConfig {
            custom_profiles: (*self.state.custom_profiles).clone(),
            ..SolverConfig::default()
        };

        let solved = solve_set_arc(
            &self.state.catalog,
            &arc,
            &solver_cfg,
            self.state.semantic_scorer.as_ref(),
        )
        .map_err(|err| ToolError::new(err.to_string()))?;

        // Update in-memory working plan and trace hook lint counters.
        if let Ok(mut working) = self.state.working_plan.write() {
            *working = Some(solved.clone());
        }
        if let Some(hook) = &self.state.trace_hook {
            hook.set_lint_metrics(solved.lint_errors, solved.lint_errors);
        }

        // If a committed base plan already existed, compute a reviewable net diff proposal.
        let base_opt = self.state.base_plan.read().ok().and_then(|g| g.clone());
        if let Some(base) = base_opt
            && let Ok(patch) = build_plan_patch(&base, &solved)
            && let Ok(patched) = apply_pin_guarded_patch(&base, &patch)
        {
            let proposal = PendingSetProposal {
                proposal_id: Uuid::new_v4(),
                summary: format!("Solved '{}' ({} slots)", solved.title, solved.slots.len()),
                patch: patched.applied_patch,
                inverse_patch: patched.inverse_patch,
                op_descriptions: patched.op_descriptions,
                resulting_plan: patched.plan,
                lint_errors_before: base.lint_errors,
                lint_errors_after: solved.lint_errors,
                auto_repairs_applied: Vec::new(),
            };
            if let Ok(mut pending) = self.state.pending_proposal.write() {
                *pending = Some(proposal.clone());
            }
            if let Some(hook) = &self.state.trace_hook {
                hook.emit_event(AgentStreamEvent::ProposalReady {
                    trace_id: hook.trace_id().to_owned(),
                    proposal: Box::new(proposal),
                });
            }
        }

        let slots_summary: Vec<Value> = solved
            .slots
            .iter()
            .map(|slot| {
                let meta = self.state.catalog.get_by_uuid(slot.track_uuid);
                json!({
                    "slot": slot.slot_index,
                    "track_uuid": slot.track_uuid.to_string(),
                    "title": meta.map_or("?", |t| t.title.as_str()),
                    "artist": meta.map_or("?", |t| t.artist.as_str()),
                    "genre": meta.and_then(|t| t.subgenre_primary.as_deref()),
                    "bpm": (slot.target_bpm * 10.0).round() / 10.0,
                    "key": slot.effective_camelot,
                    "key_lock": slot.key_lock,
                    "pinned": slot.pinned,
                })
            })
            .collect();

        cap_tool_json(&json!({
            "plan_id": solved.id.to_string(),
            "title": solved.title,
            "style_profile_id": solved.style_profile_id,
            "slot_count": solved.slots.len(),
            "total_duration_sec": solved.total_duration_sec,
            "lint_errors": solved.lint_errors,
            "lint_warnings": solved.lint_warnings,
            "slots": slots_summary,
        }))
    }
}

// =============================================================================
// Tool 3: find_bridge_tracks
// =============================================================================

/// Flat arguments for [`FindBridgeTracksTool`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct FindBridgeTracksArgs {
    /// Outgoing starting track UUID.
    pub from_track_uuid: String,
    /// Target destination track UUID.
    pub to_track_uuid: String,
    /// Optional effective starting BPM override.
    pub from_bpm: Option<f32>,
    /// Optional target destination BPM override.
    pub to_bpm: Option<f32>,
    /// Maximum intermediate bridge hops (`1..=3`, default `2`).
    pub max_hops: Option<u8>,
    /// Maximum ranked paths to return (`1..=5`, default `3`).
    pub k: Option<u8>,
    /// Optional style profile ID override.
    pub style_profile_id: Option<String>,
    /// Optional track UUIDs to exclude as bridge hops.
    pub excluded_track_uuids: Option<Vec<String>>,
    /// Optional Key Lock OFF override.
    pub allow_key_lock_off: Option<bool>,
}

/// Tool 3 (`find_bridge_tracks`): finds 1–3 hop A* + Yen's k-shortest musical bridge paths.
#[derive(Debug, Clone)]
pub struct FindBridgeTracksTool {
    state: SetIdeToolState,
}

impl FindBridgeTracksTool {
    /// Creates a new [`FindBridgeTracksTool`].
    #[must_use]
    pub const fn new(state: SetIdeToolState) -> Self {
        Self { state }
    }
}

impl Tool for FindBridgeTracksTool {
    const NAME: &'static str = "find_bridge_tracks";
    type Args = FindBridgeTracksArgs;
    type Output = ToolOutput;
    type Error = ToolError;

    fn description(&self) -> String {
        "Find 1 to 3 intermediate bridge tracks connecting two tracks across BPM or Camelot key \
         gaps using A* + Yen's k-shortest pathfinder. Reports infeasible leaps honestly."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        flat_tool_schema::<Self::Args>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Find Bridge Tracks")
            .with_read_only(true)
            .with_open_world(false)
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        error.into_execution_error()
    }

    fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> impl std::future::Future<Output = std::result::Result<Self::Output, Self::Error>> + Send
    {
        std::future::ready(self.execute(args))
    }
}

impl FindBridgeTracksTool {
    fn execute(&self, args: FindBridgeTracksArgs) -> std::result::Result<ToolOutput, ToolError> {
        let from_uuid = parse_track_uuid(&args.from_track_uuid, "from_track_uuid")?;
        let to_uuid = parse_track_uuid(&args.to_track_uuid, "to_track_uuid")?;
        let style = self.state.resolve_style(args.style_profile_id.as_deref())?;

        let mut excluded = Vec::new();
        if let Some(list) = args.excluded_track_uuids {
            for raw in list {
                excluded.push(parse_track_uuid(&raw, "excluded_track_uuids")?);
            }
        }

        let mut req = BridgeRequest::new(
            from_uuid,
            to_uuid,
            args.max_hops.unwrap_or(2),
            usize::from(args.k.unwrap_or(3).clamp(1, 5)),
        );
        req.from_bpm = args.from_bpm;
        req.to_bpm = args.to_bpm;
        req.excluded_tracks = excluded;
        req.allow_key_lock_off = args.allow_key_lock_off;

        match find_bridge_tracks(
            &self.state.catalog,
            &req,
            &style,
            self.state.semantic_scorer.as_ref(),
        ) {
            Ok(paths) => {
                let paths_json: Vec<Value> = paths
                    .into_iter()
                    .map(|p| {
                        let hops: Vec<Value> = p
                            .hop_tracks
                            .iter()
                            .map(|uuid| {
                                let t = self.state.catalog.get_by_uuid(*uuid);
                                json!({
                                    "track_uuid": uuid.to_string(),
                                    "title": t.map_or("?", |x| x.title.as_str()),
                                    "artist": t.map_or("?", |x| x.artist.as_str()),
                                    "bpm": t.map_or(0.0, |x| (x.bpm * 10.0).round() / 10.0),
                                    "camelot": t.and_then(CatalogTrack::camelot).unwrap_or("?"),
                                })
                            })
                            .collect();
                        json!({
                            "hops": hops,
                            "total_cost": (p.total_cost * 1000.0).round() / 1000.0,
                            "mean_compat": (p.mean_compat_score * 1000.0).round() / 1000.0,
                            "summary": p.summary,
                        })
                    })
                    .collect();

                cap_tool_json(&json!({
                    "feasible": true,
                    "path_count": paths_json.len(),
                    "paths": paths_json,
                }))
            }
            Err(opendj_planner::PlannerError::NoFeasiblePath { reason }) => cap_tool_json(&json!({
                "feasible": false,
                "reason": reason,
                "paths": [],
            })),
            Err(err) => Err(ToolError::new(err.to_string())),
        }
    }
}

// =============================================================================
// Tool 4: inspect_transition_windows
// =============================================================================

/// Flat arguments for [`InspectTransitionWindowsTool`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct InspectTransitionWindowsArgs {
    /// Outgoing track UUID.
    pub from_track_uuid: String,
    /// Incoming track UUID.
    pub to_track_uuid: String,
    /// Optional active playback BPM (defaults to outgoing track native BPM).
    pub active_bpm: Option<f32>,
    /// Optional style profile ID override.
    pub style_profile_id: Option<String>,
}

/// Tool 4 (`inspect_transition_windows`): inspects intro/outro phrase windows, vocal overlap risk,
/// dual-mode (`KeyLockOn` vs `KeyLockOff`) compatibility, and top baseline recipes for a pair.
#[derive(Debug, Clone)]
pub struct InspectTransitionWindowsTool {
    state: SetIdeToolState,
}

impl InspectTransitionWindowsTool {
    /// Creates a new [`InspectTransitionWindowsTool`].
    #[must_use]
    pub const fn new(state: SetIdeToolState) -> Self {
        Self { state }
    }
}

impl Tool for InspectTransitionWindowsTool {
    const NAME: &'static str = "inspect_transition_windows";
    type Args = InspectTransitionWindowsArgs;
    type Output = ToolOutput;
    type Error = ToolError;

    fn description(&self) -> String {
        "Inspect outgoing outro and incoming intro phrase windows, vocal presence, Dual-Mode \
         (Key Lock ON vs OFF) BPM/harmonic compatibility, semantic outro<->intro score, and \
         recommended transition recipes for a track pair."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        flat_tool_schema::<Self::Args>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Inspect Transition Windows")
            .with_read_only(true)
            .with_open_world(false)
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        error.into_execution_error()
    }

    fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> impl std::future::Future<Output = std::result::Result<Self::Output, Self::Error>> + Send
    {
        std::future::ready(self.execute(&args))
    }
}

impl InspectTransitionWindowsTool {
    #[allow(clippy::too_many_lines)]
    fn execute(
        &self,
        args: &InspectTransitionWindowsArgs,
    ) -> std::result::Result<ToolOutput, ToolError> {
        let from_uuid = parse_track_uuid(&args.from_track_uuid, "from_track_uuid")?;
        let to_uuid = parse_track_uuid(&args.to_track_uuid, "to_track_uuid")?;
        let style = self.state.resolve_style(args.style_profile_id.as_deref())?;

        let from = self
            .state
            .catalog
            .get_by_uuid(from_uuid)
            .ok_or_else(|| ToolError::new(format!("from_track {from_uuid} not found")))?;
        let to = self
            .state
            .catalog
            .get_by_uuid(to_uuid)
            .ok_or_else(|| ToolError::new(format!("to_track {to_uuid} not found")))?;

        let active_bpm = args.active_bpm.unwrap_or(from.bpm);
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

        let from_ctx =
            from.as_recipe_context(from.intro_mix_start_bar(), from.outro_mix_start_bar());
        let to_ctx = to.as_recipe_context(to.intro_mix_start_bar(), to.outro_mix_start_bar());
        let recipes =
            propose_default_recipes(&from_ctx, &to_ctx, active_bpm, &style).unwrap_or_default();
        let sem_sim = self
            .state
            .semantic_scorer
            .outro_to_intro_similarity(from_uuid, to_uuid);

        let recipe_summaries: Vec<Value> = recipes
            .into_iter()
            .take(3)
            .map(|prop| {
                json!({
                    "archetype": prop.recipe.archetype,
                    "mode": prop.recipe.mode,
                    "overlap_bars": prop.recipe.overlap_bars,
                    "outgoing_start_bar": prop.recipe.outgoing_start_bar,
                    "incoming_start_bar": prop.recipe.incoming_start_bar,
                    "score": (prop.rank_score * 1000.0).round() / 1000.0,
                    "rationale": prop.rationale,
                })
            })
            .collect();

        let from_phrases: Vec<Value> = from
            .phrases
            .iter()
            .rev()
            .take(4)
            .rev()
            .map(|p| {
                json!({
                    "label": p.label,
                    "bars": [p.start_bar, p.end_bar],
                    "vocal": p.vocal_class,
                    "mix_out_ok": p.is_mix_out_ok,
                })
            })
            .collect();

        let to_phrases: Vec<Value> = to
            .phrases
            .iter()
            .take(4)
            .map(|p| {
                json!({
                    "label": p.label,
                    "bars": [p.start_bar, p.end_bar],
                    "vocal": p.vocal_class,
                    "mix_in_ok": p.is_mix_in_ok,
                })
            })
            .collect();

        cap_tool_json(&json!({
            "from": {
                "track_uuid": from.track_uuid.to_string(),
                "title": from.title,
                "bpm": from.bpm,
                "camelot": from.camelot().unwrap_or("?"),
                "outro_start_bar": from.outro_mix_start_bar(),
                "outro_mix_bars": from.outro_mix_bars,
                "outro_atonal": from.outro_atonal,
                "vocal_class": from.vocal_class,
                "phrases": from_phrases,
            },
            "to": {
                "track_uuid": to.track_uuid.to_string(),
                "title": to.title,
                "bpm": to.bpm,
                "camelot": to.camelot().unwrap_or("?"),
                "intro_start_bar": to.intro_mix_start_bar(),
                "intro_mix_bars": to.intro_mix_bars,
                "intro_atonal": to.intro_atonal,
                "vocal_class": to.vocal_class,
                "phrases": to_phrases,
            },
            "dual_mode": {
                "feasible": dual.best.feasible,
                "total_score": (dual.best.total_score * 1000.0).round() / 1000.0,
                "harmonic_score": (dual.best.harmonic_score * 1000.0).round() / 1000.0,
                "pitch_mode": dual.best.pitch_mode,
                "effective_camelot": dual.best.effective_key.map_or("?", MusicalKey::camelot),
                "outro_intro_similarity": sem_sim.map(|s| (s * 1000.0).round() / 1000.0),
            },
            "recommended_recipes": recipe_summaries,
        }))
    }
}

// =============================================================================
// Tool 5: lint_set_plan
// =============================================================================

/// Flat arguments for [`LintSetPlanTool`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct LintSetPlanArgs {
    /// Optional style profile ID override.
    pub style_profile_id: Option<String>,
    /// Optional 0-based `from_slot` index to lint a single transition (`None` lints entire plan).
    pub slot_index: Option<u32>,
}

/// Tool 5 (`lint_set_plan`): runs deterministic Rust `E001`–`W007` transition linting across the
/// active working [`SetPlan`] and emits an [`opendj_core::AiSpanKind::LintCheck`] trace span.
#[derive(Debug, Clone)]
pub struct LintSetPlanTool {
    state: SetIdeToolState,
}

impl LintSetPlanTool {
    /// Creates a new [`LintSetPlanTool`].
    #[must_use]
    pub const fn new(state: SetIdeToolState) -> Self {
        Self { state }
    }
}

impl Tool for LintSetPlanTool {
    const NAME: &'static str = "lint_set_plan";
    type Args = LintSetPlanArgs;
    type Output = ToolOutput;
    type Error = ToolError;

    fn description(&self) -> String {
        "Run deterministic acoustic transition linting (E001 vocal clash, E002 sub-bass overlap, \
         E003 phrase align, E004 harmonic clash, E005 pitch/detune, W006 energy cliff, W007 tail \
         overrun) on the active working SetPlan."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        flat_tool_schema::<Self::Args>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Lint Set Plan")
            .with_read_only(true)
            .with_open_world(false)
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        error.into_execution_error()
    }

    fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> impl std::future::Future<Output = std::result::Result<Self::Output, Self::Error>> + Send
    {
        std::future::ready(self.execute(&args))
    }
}

impl LintSetPlanTool {
    fn execute(&self, args: &LintSetPlanArgs) -> std::result::Result<ToolOutput, ToolError> {
        let started = Instant::now();
        let style = self.state.resolve_style(args.style_profile_id.as_deref())?;
        let mut plan = self
            .state
            .working_plan_snapshot()
            .ok_or_else(|| ToolError::new("no active working SetPlan to lint"))?;

        let diag_items =
            lint_plan_in_place(&mut plan, &self.state.catalog, &style, args.slot_index)?;

        if let Ok(mut working) = self.state.working_plan.write() {
            *working = Some(plan.clone());
        }

        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let output_json = json!({
            "plan_id": plan.id.to_string(),
            "style_profile_id": style.id,
            "lint_errors": plan.lint_errors,
            "lint_warnings": plan.lint_warnings,
            "clean": plan.lint_errors == 0,
            "diagnostics": diag_items,
        });

        if let Some(hook) = &self.state.trace_hook {
            hook.set_lint_metrics(plan.lint_errors, plan.lint_errors);
            hook.record_lint_span(
                "lint_set_plan",
                None,
                &json!({ "slot_index": args.slot_index, "style": style.id }),
                &json!({ "lint_errors": plan.lint_errors, "lint_warnings": plan.lint_warnings }),
                plan.lint_errors == 0,
                latency_ms,
            );
        }

        cap_tool_json(&output_json)
    }
}

/// Re-compiles and lints transitions on `plan` in place, returning compact diagnostic summaries.
pub(crate) fn lint_plan_in_place(
    plan: &mut SetPlan,
    catalog: &PlannerCatalog,
    style: &StyleProfile,
    only_from_slot: Option<u32>,
) -> std::result::Result<Vec<Value>, ToolError> {
    let mut diag_items = Vec::new();
    for tr in &mut plan.transitions {
        if let Some(target_slot) = only_from_slot
            && tr.from_slot != target_slot
        {
            continue;
        }
        let Some(from_slot) = plan.slots.get(tr.from_slot as usize) else {
            continue;
        };
        let Some(to_slot) = plan.slots.get(tr.to_slot as usize) else {
            continue;
        };
        let (Some(from_track), Some(to_track)) = (
            catalog.get_by_uuid(from_slot.track_uuid),
            catalog.get_by_uuid(to_slot.track_uuid),
        ) else {
            continue;
        };

        let compiled = compile_transition_recipe(&tr.recipe).map_err(|err| {
            ToolError::new(format!("slot {} recipe invalid: {err}", tr.from_slot))
        })?;
        let from_lint = from_track.as_lint_context();
        let to_lint = to_track.as_lint_context();
        let to_pitch_mode = derive_pitch_mode(to_track, to_slot.target_bpm, to_slot.key_lock);
        let from_eff_key = parse_camelot_opt(&from_slot.effective_camelot).or(from_track.key);
        let to_eff_key = parse_camelot_opt(&to_slot.effective_camelot).or(to_track.key);

        let lint_input = TransitionLintInput {
            transition: &compiled,
            from: &from_lint,
            to: &to_lint,
            from_eff_bpm: from_slot.target_bpm,
            from_eff_key,
            to_target_bpm: to_slot.target_bpm,
            to_pitch_mode,
            to_eff_key,
            is_act_boundary: from_slot.act_index != to_slot.act_index,
        };
        let diagnostics = lint_transition(&lint_input, style);
        for d in &diagnostics {
            diag_items.push(json!({
                "from_slot": tr.from_slot,
                "to_slot": tr.to_slot,
                "code": d.code.as_str(),
                "severity": d.severity,
                "message": d.message,
                "auto_repairable": !d.auto_repairs.is_empty(),
            }));
        }
        tr.lint_report = TransitionLintReport::from_diagnostics(diagnostics);
    }

    plan.recompute_summaries();
    Ok(diag_items)
}

pub(crate) fn derive_pitch_mode(
    track: &CatalogTrack,
    target_bpm: f32,
    key_lock: bool,
) -> PitchMode {
    if key_lock || !track.bpm.is_finite() || track.bpm <= 0.0 {
        PitchMode::KeyLockOn
    } else {
        let ratio = f64::from(target_bpm) / f64::from(track.bpm);
        let (semitone_shift, detune_cents) = opendj_planner::repitch_semitone_and_cents(ratio);
        PitchMode::KeyLockOff {
            semitone_shift,
            detune_cents,
        }
    }
}

fn parse_camelot_opt(camelot: &str) -> Option<MusicalKey> {
    if camelot == "?" || camelot.trim().is_empty() {
        return None;
    }
    MusicalKey::ALL
        .iter()
        .copied()
        .find(|k| k.camelot().eq_ignore_ascii_case(camelot.trim()))
}

// =============================================================================
// Tool 6: apply_set_patch (Pin-Guarded + Deterministic Auto-Repair + Net Diff)
// =============================================================================

/// Flat arguments for [`ApplySetPatchTool`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ApplySetPatchArgs {
    /// Human-readable DJ summary of the edit being proposed.
    pub summary: String,
    /// RFC 6902 JSON Patch array string (e.g., `[{"op":"replace","path":"/slots/1/notes","value":"Bring in slowly"}]`).
    pub patch_json: String,
    /// Whether deterministic lint auto-repair should run after applying the patch (default `true`).
    pub auto_repair: Option<bool>,
    /// Optional style profile ID override for post-patch linting and auto-repair.
    pub style_profile_id: Option<String>,
}

/// Tool 6 (`apply_set_patch`): applies pin-guarded RFC 6902 patch ops onto the shared working
/// [`SetPlan`], runs deterministic transition linting & auto-repair, and records a single
/// reviewable [`PendingSetProposal`] with exact `inverse_patch`.
#[derive(Debug, Clone)]
pub struct ApplySetPatchTool {
    state: SetIdeToolState,
}

impl ApplySetPatchTool {
    /// Creates a new [`ApplySetPatchTool`].
    #[must_use]
    pub const fn new(state: SetIdeToolState) -> Self {
        Self { state }
    }
}

impl Tool for ApplySetPatchTool {
    const NAME: &'static str = "apply_set_patch";
    type Args = ApplySetPatchArgs;
    type Output = ToolOutput;
    type Error = ToolError;

    fn description(&self) -> String {
        "Apply pin-guarded RFC 6902 JSON Patch operations to the active working SetPlan, run \
         deterministic linting and auto-repair for fixable errors, and emit one reviewable \
         PendingSetProposal net diff with exact inverse_patch. Hard-rejects edits to pinned slots."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        flat_tool_schema::<Self::Args>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Apply Set Patch")
            .with_read_only(false)
            .with_open_world(false)
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        error.into_execution_error()
    }

    fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> impl std::future::Future<Output = std::result::Result<Self::Output, Self::Error>> + Send
    {
        std::future::ready(self.execute(&args))
    }
}

impl ApplySetPatchTool {
    #[allow(clippy::too_many_lines)]
    fn execute(&self, args: &ApplySetPatchArgs) -> std::result::Result<ToolOutput, ToolError> {
        let started = Instant::now();
        let style = self.state.resolve_style(args.style_profile_id.as_deref())?;
        let current_working = self
            .state
            .working_plan_snapshot()
            .ok_or_else(|| ToolError::new("no active working SetPlan to patch"))?;

        let patch: Patch = serde_json::from_str(&args.patch_json)
            .map_err(|err| ToolError::new(format!("invalid RFC 6902 patch_json: {err}")))?;

        let patched_step = match apply_pin_guarded_patch(&current_working, &patch) {
            Ok(p) => p,
            Err(opendj_planner::PlannerError::PinnedSlotImmutable { slot_index }) => {
                return Err(ToolError::refused(format!(
                    "pinned slot {slot_index} is immutable and cannot be modified by apply_set_patch"
                )));
            }
            Err(err) => return Err(ToolError::new(err.to_string())),
        };

        let mut working = patched_step.plan;
        let _ = lint_plan_in_place(&mut working, &self.state.catalog, &style, None)?;
        let lint_errors_before = current_working.lint_errors.max(working.lint_errors);

        let mut auto_repairs_applied = Vec::new();
        if args.auto_repair.unwrap_or(true) && working.lint_errors > 0 {
            auto_repairs_applied =
                auto_repair_plan_transitions(&mut working, &self.state.catalog, &style);
        }
        let lint_errors_after = working.lint_errors;

        // Compute ONE net diff against the turn's committed base_plan (or pre-patch working plan).
        let diff_base = self
            .state
            .base_plan
            .read()
            .ok()
            .and_then(|g| g.clone())
            .unwrap_or(current_working);

        let net_patch = build_plan_patch(&diff_base, &working)
            .map_err(|err| ToolError::new(err.to_string()))?;
        let verified_net = match apply_pin_guarded_patch(&diff_base, &net_patch) {
            Ok(p) => p,
            Err(opendj_planner::PlannerError::PinnedSlotImmutable { slot_index }) => {
                return Err(ToolError::refused(format!(
                    "net diff violates pinned slot {slot_index} immutability"
                )));
            }
            Err(err) => return Err(ToolError::new(err.to_string())),
        };

        let proposal = PendingSetProposal {
            proposal_id: Uuid::new_v4(),
            summary: if args.summary.trim().is_empty() {
                format!(
                    "Updated set plan ({} ops)",
                    verified_net.applied_patch.0.len()
                )
            } else {
                args.summary.trim().to_owned()
            },
            patch: verified_net.applied_patch,
            inverse_patch: verified_net.inverse_patch,
            op_descriptions: verified_net.op_descriptions,
            resulting_plan: verified_net.plan.clone(),
            lint_errors_before,
            lint_errors_after,
            auto_repairs_applied: auto_repairs_applied.clone(),
        };

        if let Ok(mut w) = self.state.working_plan.write() {
            *w = Some(verified_net.plan);
        }
        if let Ok(mut p) = self.state.pending_proposal.write() {
            *p = Some(proposal.clone());
        }

        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        if let Some(hook) = &self.state.trace_hook {
            hook.set_lint_metrics(lint_errors_before, lint_errors_after);
            hook.record_lint_span(
                "apply_set_patch:post_lint",
                None,
                &json!({ "ops": proposal.patch.0.len(), "auto_repair": args.auto_repair.unwrap_or(true) }),
                &json!({
                    "lint_errors_before": lint_errors_before,
                    "lint_errors_after": lint_errors_after,
                    "auto_repairs": auto_repairs_applied.len(),
                }),
                lint_errors_after == 0,
                latency_ms,
            );
            hook.emit_event(AgentStreamEvent::ProposalReady {
                trace_id: hook.trace_id().to_owned(),
                proposal: Box::new(proposal.clone()),
            });
        }

        cap_tool_json(&json!({
            "proposal_id": proposal.proposal_id.to_string(),
            "summary": proposal.summary,
            "net_patch_ops": proposal.patch.0.len(),
            "inverse_patch_ops": proposal.inverse_patch.0.len(),
            "lint_errors_before": proposal.lint_errors_before,
            "lint_errors_after": proposal.lint_errors_after,
            "auto_repairs_applied": proposal.auto_repairs_applied,
            "op_descriptions": proposal.op_descriptions,
        }))
    }
}

fn auto_repair_plan_transitions(
    plan: &mut SetPlan,
    catalog: &PlannerCatalog,
    style: &StyleProfile,
) -> Vec<String> {
    let mut repairs_log = Vec::new();
    for tr in &mut plan.transitions {
        if tr.lint_report.error_count == 0 {
            continue;
        }
        let Some(from_slot) = plan.slots.get(tr.from_slot as usize) else {
            continue;
        };
        let Some(to_slot) = plan.slots.get(tr.to_slot as usize) else {
            continue;
        };
        let (Some(from_track), Some(to_track)) = (
            catalog.get_by_uuid(from_slot.track_uuid),
            catalog.get_by_uuid(to_slot.track_uuid),
        ) else {
            continue;
        };

        let from_lint = from_track.as_lint_context();
        let to_lint = to_track.as_lint_context();
        let to_pitch_mode = derive_pitch_mode(to_track, to_slot.target_bpm, to_slot.key_lock);
        let from_eff_key = parse_camelot_opt(&from_slot.effective_camelot).or(from_track.key);
        let to_eff_key = parse_camelot_opt(&to_slot.effective_camelot).or(to_track.key);

        for _pass in 0..3_usize {
            let next_repair = tr
                .lint_report
                .diagnostics
                .iter()
                .find(|d| d.severity == LintSeverity::Error && !d.auto_repairs.is_empty())
                .and_then(|d| d.auto_repairs.first().cloned().map(|r| (d.code, r)));

            let Some((code, repair)) = next_repair else {
                break;
            };
            let Some(repaired_recipe) = apply_lint_repair(&tr.recipe, &repair) else {
                break;
            };
            let Ok(compiled) = compile_transition_recipe(&repaired_recipe) else {
                break;
            };
            let input = TransitionLintInput {
                transition: &compiled,
                from: &from_lint,
                to: &to_lint,
                from_eff_bpm: from_slot.target_bpm,
                from_eff_key,
                to_target_bpm: to_slot.target_bpm,
                to_pitch_mode,
                to_eff_key,
                is_act_boundary: from_slot.act_index != to_slot.act_index,
            };
            let new_diags = lint_transition(&input, style);
            let new_report = TransitionLintReport::from_diagnostics(new_diags);
            if new_report.error_count <= tr.lint_report.error_count {
                tr.recipe = repaired_recipe;
                tr.lint_report = new_report;
                repairs_log.push(format!(
                    "slot {}->{}: auto-repaired {} via {:?}",
                    tr.from_slot, tr.to_slot, code, repair
                ));
                if tr.lint_report.error_count == 0 {
                    break;
                }
            } else {
                break;
            }
        }
    }

    plan.recompute_summaries();
    repairs_log
}

// =============================================================================
// Tool 7: propose_next_tracks
// =============================================================================

/// Flat arguments for [`ProposeNextTracksTool`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ProposeNextTracksArgs {
    /// Currently playing track UUID.
    pub current_track_uuid: String,
    /// Optional active playback BPM override.
    pub active_bpm: Option<f32>,
    /// Whether Key Lock is enabled on the outgoing deck (default `true`).
    pub current_key_lock: Option<bool>,
    /// Optional already-played track UUIDs to exclude.
    pub played_track_uuids: Option<Vec<String>>,
    /// Candidates per lane (`1..=5`, default `3`).
    pub top_n_per_lane: Option<u8>,
    /// Optional style profile ID override.
    pub style_profile_id: Option<String>,
    /// Optional incoming Key Lock OFF override.
    pub allow_key_lock_off: Option<bool>,
}

/// Tool 7 (`propose_next_tracks`): runs `<20 ms` 5-lane Maintain / Vibe-Pivot explorer backed by
/// Dual-Mode compatibility + [`DbSemanticScorer`] `outro(A) <-> intro(B)` cosine similarity.
#[derive(Debug, Clone)]
pub struct ProposeNextTracksTool {
    state: SetIdeToolState,
}

impl ProposeNextTracksTool {
    /// Creates a new [`ProposeNextTracksTool`].
    #[must_use]
    pub const fn new(state: SetIdeToolState) -> Self {
        Self { state }
    }
}

impl Tool for ProposeNextTracksTool {
    const NAME: &'static str = "propose_next_tracks";
    type Args = ProposeNextTracksArgs;
    type Output = ToolOutput;
    type Error = ToolError;

    fn description(&self) -> String {
        "Generate instant 5-lane next-track proposals (Maintain, Pivot Soulful/Deep, Pivot \
         Techno/Peak, Energy Lift, Breather/Reset) using Dual-Mode BPM/Key compatibility and \
         outro(A)<->intro(B) semantic vectors."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        flat_tool_schema::<Self::Args>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Propose Next Tracks")
            .with_read_only(true)
            .with_open_world(false)
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        error.into_execution_error()
    }

    fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> impl std::future::Future<Output = std::result::Result<Self::Output, Self::Error>> + Send
    {
        std::future::ready(self.execute(args))
    }
}

impl ProposeNextTracksTool {
    fn execute(&self, args: ProposeNextTracksArgs) -> std::result::Result<ToolOutput, ToolError> {
        let current_uuid = parse_track_uuid(&args.current_track_uuid, "current_track_uuid")?;
        let current = self
            .state
            .catalog
            .get_by_uuid(current_uuid)
            .ok_or_else(|| ToolError::new(format!("current track {current_uuid} not found")))?;
        let style = self.state.resolve_style(args.style_profile_id.as_deref())?;

        let mut played = Vec::new();
        if let Some(list) = args.played_track_uuids {
            for raw in list {
                played.push(parse_track_uuid(&raw, "played_track_uuids")?);
            }
        }

        let req = PivotRequest {
            active_bpm: args.active_bpm,
            current_key_lock: args.current_key_lock.unwrap_or(true),
            played_tracks: played,
            recent_artist_ids: Vec::new(),
            top_n_per_lane: usize::from(args.top_n_per_lane.unwrap_or(3).clamp(1, 5)),
            allow_key_lock_off: args.allow_key_lock_off,
        };

        let proposals = propose_next_tracks(
            &self.state.catalog,
            current,
            &req,
            &style,
            self.state.semantic_scorer.as_ref(),
        )
        .map_err(|err| ToolError::new(err.to_string()))?;

        let lanes_json: Vec<Value> = proposals
            .lanes
            .into_iter()
            .map(|lane| {
                let cands: Vec<Value> = lane
                    .candidates
                    .into_iter()
                    .map(|c| {
                        let t = self.state.catalog.get_by_uuid(c.track_uuid);
                        json!({
                            "track_uuid": c.track_uuid.to_string(),
                            "title": t.map_or("?", |x| x.title.as_str()),
                            "artist": t.map_or("?", |x| x.artist.as_str()),
                            "bpm": t.map_or(0.0, |x| (x.bpm * 10.0).round() / 10.0),
                            "score": (c.total_score * 100.0).round() / 100.0,
                            "outro_intro_sim": c.outro_intro_similarity.map(|s| (s * 100.0).round() / 100.0),
                            "tags": c.reason_tags,
                        })
                    })
                    .collect();
                json!({
                    "lane": lane.lane.as_str(),
                    "label": lane.label,
                    "candidates": cands,
                })
            })
            .collect();

        cap_tool_json(&json!({
            "current_track": proposals.current_track.to_string(),
            "active_bpm": proposals.active_bpm,
            "effective_camelot": proposals.effective_camelot,
            "elapsed_us": proposals.elapsed_us,
            "lanes": lanes_json,
        }))
    }
}

// =============================================================================
// Tool 8: stage_audition_blend
// =============================================================================

/// Flat arguments for [`StageAuditionBlendTool`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct StageAuditionBlendArgs {
    /// Outgoing track UUID.
    pub from_track_uuid: String,
    /// Incoming track UUID.
    pub to_track_uuid: String,
    /// Optional 0-based `from_slot` in the active working plan whose recipe should be staged.
    pub slot_index: Option<u32>,
    /// Optional archetype override (e.g., `"smooth_eq_blend"`, `"filter_sweep_swap"`, `"outro_active_loop"`).
    pub archetype: Option<String>,
    /// Optional overlap length in bars.
    pub overlap_bars: Option<u16>,
    /// Optional 0-based outgoing start bar override.
    pub outgoing_start_bar: Option<u32>,
    /// Optional 0-based incoming start bar override.
    pub incoming_start_bar: Option<u32>,
    /// Optional target playback BPM override.
    pub target_bpm: Option<f32>,
    /// Optional Key Lock flag override (default `true`).
    pub key_lock: Option<bool>,
    /// Pre-roll bars before transition start (`0..=16`, default `4`).
    pub preroll_bars: Option<u8>,
}

/// Tool 8 (`stage_audition_blend`): compiles a transition recipe and stages it on the desktop
/// audition sandbox callback (or records a structured [`AuditionStagingIntent`] for UI dispatch).
#[derive(Debug, Clone)]
pub struct StageAuditionBlendTool {
    state: SetIdeToolState,
}

impl StageAuditionBlendTool {
    /// Creates a new [`StageAuditionBlendTool`].
    #[must_use]
    pub const fn new(state: SetIdeToolState) -> Self {
        Self { state }
    }
}

impl Tool for StageAuditionBlendTool {
    const NAME: &'static str = "stage_audition_blend";
    type Args = StageAuditionBlendArgs;
    type Output = ToolOutput;
    type Error = ToolError;

    fn description(&self) -> String {
        "Stage a beat-quantized transition blend between two tracks in the Audition Blend Sandbox \
         so the DJ can listen immediately and take over sliders live."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        flat_tool_schema::<Self::Args>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Stage Audition Blend")
            .with_read_only(false)
            .with_open_world(false)
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        error.into_execution_error()
    }

    fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> impl std::future::Future<Output = std::result::Result<Self::Output, Self::Error>> + Send
    {
        std::future::ready(self.execute(&args))
    }
}

impl StageAuditionBlendTool {
    #[allow(clippy::too_many_lines)]
    fn execute(&self, args: &StageAuditionBlendArgs) -> std::result::Result<ToolOutput, ToolError> {
        let from_uuid = parse_track_uuid(&args.from_track_uuid, "from_track_uuid")?;
        let to_uuid = parse_track_uuid(&args.to_track_uuid, "to_track_uuid")?;
        let style = self.state.resolve_style(None)?;

        let from = self
            .state
            .catalog
            .get_by_uuid(from_uuid)
            .ok_or_else(|| ToolError::new(format!("from_track {from_uuid} not found")))?;
        let to = self
            .state
            .catalog
            .get_by_uuid(to_uuid)
            .ok_or_else(|| ToolError::new(format!("to_track {to_uuid} not found")))?;

        let target_bpm = args.target_bpm.unwrap_or(from.bpm);
        let key_lock = args.key_lock.unwrap_or(true);
        let preroll_bars = args.preroll_bars.unwrap_or(4).min(16);

        let mut recipe = args
            .slot_index
            .and_then(|slot_idx| {
                self.state.working_plan_snapshot().and_then(|plan| {
                    plan.transitions
                        .into_iter()
                        .find(|t| t.from_slot == slot_idx)
                        .map(|t| t.recipe)
                })
            })
            .unwrap_or_else(|| {
                let from_ctx =
                    from.as_recipe_context(from.intro_mix_start_bar(), from.outro_mix_start_bar());
                let to_ctx =
                    to.as_recipe_context(to.intro_mix_start_bar(), to.outro_mix_start_bar());
                propose_default_recipes(&from_ctx, &to_ctx, target_bpm, &style)
                    .unwrap_or_default()
                    .into_iter()
                    .next()
                    .map_or_else(
                        || TransitionRecipe {
                            archetype: TransitionArchetype::BassSwap,
                            mode: opendj_planner::TransitionMode::BeatmatchedBlend,
                            overlap_bars: 16,
                            outgoing_start_bar: from.outro_mix_start_bar(),
                            incoming_start_bar: to.intro_mix_start_bar(),
                            swap_at_bar: Some(8),
                            outro_loop: None,
                            bpm_glide: None,
                            bar_overrides: Vec::new(),
                        },
                        |prop| prop.recipe,
                    )
            });

        if let Some(arch_str) = args.archetype.as_deref().filter(|s| !s.trim().is_empty()) {
            let parsed_arch = TransitionArchetype::from_str(arch_str.trim())
                .map_err(|err| ToolError::new(err.to_string()))?;
            recipe.archetype = parsed_arch;
        }
        if let Some(bars) = args.overlap_bars {
            recipe.overlap_bars = bars.max(1);
            recipe.swap_at_bar = Some((recipe.overlap_bars / 2).max(1));
        }
        if let Some(out_bar) = args.outgoing_start_bar {
            recipe.outgoing_start_bar = out_bar;
        }
        if let Some(in_bar) = args.incoming_start_bar {
            recipe.incoming_start_bar = in_bar;
        }

        let compiled =
            compile_transition_recipe(&recipe).map_err(|err| ToolError::new(err.to_string()))?;

        let mut intent = AuditionStagingIntent {
            from_track_uuid: from_uuid,
            to_track_uuid: to_uuid,
            slot_index: args.slot_index,
            target_bpm,
            key_lock,
            preroll_bars,
            recipe: recipe.clone(),
            compiled: compiled.clone(),
            host_staged: false,
            message: format!(
                "Staged {} ({} bars @ {:.1} BPM) from '{}' to '{}'",
                recipe.archetype, recipe.overlap_bars, target_bpm, from.title, to.title
            ),
        };

        if let Some(cb) = &self.state.audition_callback {
            let note = cb
                .stage_blend(&intent)
                .map_err(|err| ToolError::new(err.to_string()))?;
            intent.host_staged = true;
            if !note.trim().is_empty() {
                intent.message = note;
            }
        }

        if let Ok(mut staged) = self.state.staged_auditions.write() {
            staged.push(intent.clone());
        }

        cap_tool_json(&json!({
            "staged": true,
            "host_staged": intent.host_staged,
            "from_track_uuid": from_uuid.to_string(),
            "to_track_uuid": to_uuid.to_string(),
            "archetype": intent.recipe.archetype,
            "overlap_bars": intent.recipe.overlap_bars,
            "outgoing_start_bar": intent.recipe.outgoing_start_bar,
            "incoming_start_bar": intent.recipe.incoming_start_bar,
            "target_bpm": intent.target_bpm,
            "key_lock": intent.key_lock,
            "preroll_bars": intent.preroll_bars,
            "ramp_count": intent.compiled.effective_ramps.len(),
            "message": intent.message,
        }))
    }
}

// =============================================================================
// Tool 9: preview_bake_cues
// =============================================================================

/// Flat arguments for [`PreviewBakeCuesTool`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PreviewBakeCuesArgs {
    /// Hardware target profile (`"cdj3000"`, `"cdj2000_nxs2"`, or `"rekordbox_desktop"`).
    pub hardware_target: Option<String>,
    /// Optional 0-based `from_slot` index (`None` previews cues across the whole working plan).
    pub slot_index: Option<u32>,
}

/// Tool 9 (`preview_bake_cues`): validates proposed global cues against CDJ / rekordbox hardware
/// caps (`1 Active Loop / 10 Memory / 8 Hot A–H`) via `opendj_planner::bake`.
#[derive(Debug, Clone)]
pub struct PreviewBakeCuesTool {
    state: SetIdeToolState,
}

impl PreviewBakeCuesTool {
    /// Creates a new [`PreviewBakeCuesTool`].
    #[must_use]
    pub const fn new(state: SetIdeToolState) -> Self {
        Self { state }
    }
}

impl Tool for PreviewBakeCuesTool {
    const NAME: &'static str = "preview_bake_cues";
    type Args = PreviewBakeCuesArgs;
    type Output = ToolOutput;
    type Error = ToolError;

    fn description(&self) -> String {
        "Preview global cue baking for the working SetPlan against hardware caps (CDJ-3000 / \
         CDJ-2000NXS2: 1 Active Loop, 10 Memory, 8 Hot A-H; Rekordbox Desktop: 16 Hot A-P) and \
         surface any slot collisions before writing to opendj.db."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        flat_tool_schema::<Self::Args>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Preview Bake Cues")
            .with_read_only(true)
            .with_open_world(false)
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        error.into_execution_error()
    }

    fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> impl std::future::Future<Output = std::result::Result<Self::Output, Self::Error>> + Send
    {
        std::future::ready(self.execute(&args))
    }
}

impl PreviewBakeCuesTool {
    #[allow(clippy::too_many_lines)]
    fn execute(&self, args: &PreviewBakeCuesArgs) -> std::result::Result<ToolOutput, ToolError> {
        let profile = match args.hardware_target.as_deref().map(str::trim) {
            Some(raw) if !raw.is_empty() => HardwareTargetProfile::from_str(raw)
                .map_err(|err| ToolError::new(err.to_string()))?,
            _ => HardwareTargetProfile::Cdj3000,
        };
        let plan = self
            .state
            .working_plan_snapshot()
            .ok_or_else(|| ToolError::new("no active working SetPlan to preview cues for"))?;

        let mut proposed_by_track: HashMap<TrackId, Vec<opendj_planner::ProposedCue>> =
            HashMap::new();
        let mut ordered_tracks: Vec<TrackId> = Vec::new();

        for tr in &plan.transitions {
            if let Some(target_slot) = args.slot_index
                && tr.from_slot != target_slot
            {
                continue;
            }
            let (Some(from_slot), Some(to_slot)) = (
                plan.slots.get(tr.from_slot as usize),
                plan.slots.get(tr.to_slot as usize),
            ) else {
                continue;
            };
            let compiled = compile_transition_recipe(&tr.recipe)
                .map_err(|err| ToolError::new(err.to_string()))?;

            let from_bpm = self
                .state
                .catalog
                .get_by_uuid(from_slot.track_uuid)
                .map_or(from_slot.target_bpm, |t| t.bpm);
            let to_bpm = self
                .state
                .catalog
                .get_by_uuid(to_slot.track_uuid)
                .map_or(to_slot.target_bpm, |t| t.bpm);

            let (out_cues, in_cues) = propose_transition_cues(
                &compiled,
                CueTimingContext {
                    bpm: from_bpm,
                    beat_grid: None,
                },
                CueTimingContext {
                    bpm: to_bpm,
                    beat_grid: None,
                },
            );

            for (uuid, cues) in [
                (from_slot.track_uuid, out_cues),
                (to_slot.track_uuid, in_cues),
            ] {
                if !proposed_by_track.contains_key(&uuid) {
                    ordered_tracks.push(uuid);
                }
                proposed_by_track.entry(uuid).or_default().extend(cues);
            }
        }

        let resolved_ids = self
            .state
            .db
            .resolve_track_ids_by_uuid(&ordered_tracks)
            .unwrap_or_default();

        let mut existing_storage: Vec<(
            TrackId,
            Vec<opendj_core::Cue>,
            Vec<opendj_planner::ProposedCue>,
        )> = Vec::with_capacity(ordered_tracks.len());
        for uuid in ordered_tracks {
            let existing = resolved_ids
                .get(&uuid)
                .and_then(|&id| self.state.db.get_track_cues(id).ok())
                .map(|recs| recs.into_iter().map(|r| r.cue).collect())
                .unwrap_or_default();
            let proposed = proposed_by_track.remove(&uuid).unwrap_or_default();
            existing_storage.push((uuid, existing, proposed));
        }

        let inputs: Vec<TrackBakeInput<'_>> = existing_storage
            .iter()
            .map(|(uuid, existing, proposed)| TrackBakeInput {
                track_id: *uuid,
                existing_cues: existing.as_slice(),
                proposed_cues: proposed.as_slice(),
            })
            .collect();

        let report = preview_bake_cues(&inputs, profile);
        let tracks_json: Vec<Value> = report
            .tracks
            .iter()
            .map(|t| {
                json!({
                    "track_uuid": t.track_id.to_string(),
                    "proposed_count": t.items.len(),
                    "existing_active_loops": t.existing_active_loops,
                    "existing_memory_cues": t.existing_memory_cues,
                    "existing_hot_cues": t.existing_hot_cues,
                    "has_conflicts": t.has_conflicts,
                })
            })
            .collect();

        cap_tool_json(&json!({
            "profile": report.profile.as_str(),
            "total_proposed": report.total_proposed,
            "total_ready": report.total_ready,
            "total_conflicts": report.total_conflicts,
            "tracks": tracks_json,
        }))
    }
}

// =============================================================================
// Tool 10: ask_clarifying_questions (Rung-0 Interactive Interview Cards)
// =============================================================================

/// Flat arguments for [`AskClarifyingQuestionsTool`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct AskClarifyingQuestionsArgs {
    /// Short DJ-friendly intro framing why these clarifying choices help shape the set.
    pub intro_message: String,
    /// JSON array string of clarifying question cards:
    /// `[{"id":"duration","prompt":"How long is the set?","options":["1h","2h","4h"],"allow_custom":true}]`.
    pub questions_json: String,
}

/// Tool 10 (`ask_clarifying_questions`): emits structured Rung-0 interactive interview cards when
/// a DJ's prompt leaves key parameters (set length, energy arc, subgenre, or seed tracks) open.
#[derive(Debug, Clone)]
pub struct AskClarifyingQuestionsTool {
    state: SetIdeToolState,
}

impl AskClarifyingQuestionsTool {
    /// Creates a new [`AskClarifyingQuestionsTool`].
    #[must_use]
    pub const fn new(state: SetIdeToolState) -> Self {
        Self { state }
    }
}

impl Tool for AskClarifyingQuestionsTool {
    const NAME: &'static str = "ask_clarifying_questions";
    type Args = AskClarifyingQuestionsArgs;
    type Output = ToolOutput;
    type Error = ToolError;

    fn description(&self) -> String {
        "Present concise structured Rung-0 clarifying interview cards (e.g., set duration, vibe \
         profile, seed tracks, peak timing) when the DJ prompt is underspecified."
            .to_owned()
    }

    fn parameters(&self) -> Value {
        flat_tool_schema::<Self::Args>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Ask Clarifying Questions")
            .with_read_only(true)
            .with_open_world(false)
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        error.into_execution_error()
    }

    fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> impl std::future::Future<Output = std::result::Result<Self::Output, Self::Error>> + Send
    {
        std::future::ready(self.execute(&args))
    }
}

impl AskClarifyingQuestionsTool {
    fn execute(
        &self,
        args: &AskClarifyingQuestionsArgs,
    ) -> std::result::Result<ToolOutput, ToolError> {
        let questions: Vec<ClarifyingQuestion> = serde_json::from_str(&args.questions_json)
            .map_err(|err| ToolError::new(format!("invalid questions_json: {err}")))?;
        if questions.is_empty() {
            return Err(ToolError::new(
                "ask_clarifying_questions requires at least one question",
            ));
        }

        let batch = ClarifyingQuestionBatch {
            intro_message: args.intro_message.trim().to_owned(),
            questions,
        };

        if let Ok(mut slot) = self.state.clarifying_questions.write() {
            *slot = Some(batch.clone());
        }

        if let Some(hook) = &self.state.trace_hook {
            hook.emit_event(AgentStreamEvent::ClarifyingQuestions {
                trace_id: hook.trace_id().to_owned(),
                batch: batch.clone(),
            });
        }

        let ids: Vec<&str> = batch.questions.iter().map(|q| q.id.as_str()).collect();
        let mut resp = Map::new();
        resp.insert("status".to_owned(), Value::String("presented".to_owned()));
        resp.insert("question_count".to_owned(), json!(batch.questions.len()));
        resp.insert("question_ids".to_owned(), json!(ids));
        cap_tool_json(&Value::Object(resp))
    }
}
