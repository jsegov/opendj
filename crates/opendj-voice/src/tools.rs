//! All 10 `NON_BLOCKING` set-prep voice tools, [`VoiceHostBridge`] host integration trait,
//! compact `<= 250`-token telemetry context snapshot builder, and deterministic
//! [`MockVoiceHostBridge`] for zero-hardware CI tests.

use std::fmt;
use std::sync::{Arc, Mutex};

use opendj_audio::{DeckId, EngineTelemetrySnapshot, VOICE_DUCK_GROUP_ID};
use opendj_core::{AutomationGroupId, PhraseLabel, RampCurve, VocalClass};
use opendj_planner::{
    BakePreviewReport, HardwareTargetProfile, PivotLane, PivotProposals, TransitionArchetype,
    TransitionMode,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::{Result, VoiceError};

/// All 10 canonical `NON_BLOCKING` voice set-prep tool names.
pub const VOICE_TOOL_NAMES: [&str; 10] = [
    "schedule_mixer_ramps",
    "schedule_deck_loop",
    "sync_and_cue_deck",
    "set_key_lock_and_tempo",
    "replay_audition_blend",
    "apply_transition_recipe",
    "save_blend_and_bake_cues",
    "suggest_next_tracks",
    "abort_pending_automation",
    "undo_last_action",
];

/// Minimum bar count accepted by `replay_audition_blend`.
pub const MIN_REPLAY_REWIND_BARS: u8 = 4;

/// Maximum bar count accepted by `replay_audition_blend`.
pub const MAX_REPLAY_REWIND_BARS: u8 = 32;

/// Deck selector used in voice tool JSON schemas (`"a"` / `"b"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceDeck {
    /// Left deck (`Deck A`).
    A,
    /// Right deck (`Deck B`).
    B,
}

impl From<VoiceDeck> for DeckId {
    fn from(value: VoiceDeck) -> Self {
        match value {
            VoiceDeck::A => Self::A,
            VoiceDeck::B => Self::B,
        }
    }
}

impl From<DeckId> for VoiceDeck {
    fn from(value: DeckId) -> Self {
        match value {
            DeckId::A => Self::A,
            DeckId::B => Self::B,
        }
    }
}

/// Quantized trigger condition parsed from voice tool JSON arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceTriggerSpec {
    /// Execute immediately on the next RT audio sub-block.
    Immediate,
    /// Snap execution to the next beat boundary.
    NextBeat,
    /// Snap execution to the next bar downbeat (`beat 1`).
    #[default]
    NextDownbeat,
    /// Execute after `beats` beats from the clock deck's current position.
    AfterBeats,
}

/// Single continuous mixer or tempo ramp requested via `schedule_mixer_ramps`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceRampSpec {
    /// Optional target deck (`None` for master parameters such as `crossfader` / `master_gain_db`).
    #[serde(default)]
    pub deck: Option<VoiceDeck>,
    /// Target parameter identifier (`eq_low`, `eq_mid`, `eq_high`, `filter`, `fader`, `trim_db`,
    /// `pitch_ratio`, `crossfader`, `master_gain_db`).
    pub param: String,
    /// Optional explicit ramp start value (`None` captures live DSP value on trigger).
    #[serde(default)]
    pub start_value: Option<f32>,
    /// Destination value at ramp completion.
    pub target_value: f32,
    /// Trigger synchronization rule.
    #[serde(default)]
    pub when: VoiceTriggerSpec,
    /// Optional beat-clock deck for quantized triggers and beat-duration ramps.
    #[serde(default)]
    pub clock_deck: Option<VoiceDeck>,
    /// Optional beat offset when `when == AfterBeats`.
    #[serde(default)]
    pub beats: Option<f64>,
    /// Optional ramp duration in musical beats.
    #[serde(default)]
    pub duration_beats: Option<f64>,
    /// Optional ramp duration in milliseconds.
    #[serde(default)]
    pub duration_ms: Option<f32>,
    /// Optional interpolation curve (defaults to `SCurve`).
    #[serde(default)]
    pub curve: Option<RampCurve>,
}

/// Arguments for tool #1: `schedule_mixer_ramps`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScheduleMixerRampsArgs {
    /// Ordered list of mixer/tempo ramps grouped under one atomic automation group ID.
    pub ramps: Vec<VoiceRampSpec>,
    /// Whether to push an atomic `Cmd+Z` undo snapshot before arming (`true` default).
    #[serde(default = "default_true")]
    pub save_undo_snapshot: bool,
}

/// Loop operation requested via `schedule_deck_loop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopToolAction {
    /// Engage a quantized beat loop of length `beats`.
    EngageBeatLoop,
    /// Exit the currently active loop.
    ExitLoop,
    /// Halve the active loop length.
    HalveLoop,
    /// Double the active loop length.
    DoubleLoop,
}

/// Arguments for tool #2: `schedule_deck_loop`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScheduleDeckLoopArgs {
    /// Target deck.
    pub deck: VoiceDeck,
    /// Loop operation to schedule.
    pub action: LoopToolAction,
    /// Loop length in beats when `action == EngageBeatLoop` (defaults to `8.0`).
    #[serde(default)]
    pub beats: Option<f32>,
    /// Quantized trigger condition.
    #[serde(default)]
    pub when: VoiceTriggerSpec,
}

/// Arguments for tool #3: `sync_and_cue_deck`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncAndCueDeckArgs {
    /// Follower deck whose tempo/phase is synchronized.
    pub follower: VoiceDeck,
    /// Leader deck supplying the reference tempo and beatgrid.
    pub leader: VoiceDeck,
    /// Align 4-beat bar downbeat phase (`true` default).
    #[serde(default = "default_true")]
    pub align_downbeat: bool,
    /// Latch continuous micro-PLL sync tracking (`true` default).
    #[serde(default = "default_true")]
    pub lock_sync: bool,
    /// Optional Hot Cue pad index (`0..=15`) to trigger.
    #[serde(default)]
    pub hot_cue_slot: Option<u8>,
    /// Optional 0-indexed bar position to seek before playing.
    #[serde(default)]
    pub seek_bar: Option<u32>,
    /// Optional transport play/pause instruction.
    #[serde(default)]
    pub play: Option<bool>,
    /// Quantized trigger condition.
    #[serde(default)]
    pub when: VoiceTriggerSpec,
}

/// Arguments for tool #4: `set_key_lock_and_tempo`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetKeyLockAndTempoArgs {
    /// Target deck.
    pub deck: VoiceDeck,
    /// Optional Key Lock (Master Tempo) toggle.
    #[serde(default)]
    pub key_lock: Option<bool>,
    /// Optional destination BPM.
    #[serde(default)]
    pub target_bpm: Option<f32>,
    /// Optional glide length in beats (`None` jumps immediately or snaps on trigger).
    #[serde(default)]
    pub glide_beats: Option<f64>,
    /// Quantized trigger condition.
    #[serde(default)]
    pub when: VoiceTriggerSpec,
}

/// Arguments for tool #5: `replay_audition_blend`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayAuditionBlendArgs {
    /// Bars to rewind before the transition anchor (clamped to `4..=32`, default `8`).
    #[serde(default = "default_rewind_bars")]
    pub rewind_bars: u8,
    /// Whether to re-arm transition automation curves & ghost curves (`true` default).
    #[serde(default = "default_true")]
    pub rearm_automation: bool,
    /// Optional reference clock deck.
    #[serde(default)]
    pub deck: Option<VoiceDeck>,
}

/// Structured outcome returned by `replay_audition_blend`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayAuditionResult {
    /// Effective clamped bars rewound (`4..=32`).
    pub rewound_bars: u8,
    /// Resulting Deck A PCM frame after rewind.
    pub deck_a_frame: u64,
    /// Resulting Deck B PCM frame after rewind.
    pub deck_b_frame: u64,
    /// Newly armed automation group ID if curves were re-armed.
    pub rearmed_group_id: Option<AutomationGroupId>,
    /// Number of transition curves re-armed for RT playback and WebGL2 ghost-curve display.
    pub curves_rearmed: usize,
    /// Concise DJ confirmation summary.
    pub summary: String,
}

/// Arguments for tool #6: `apply_transition_recipe`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApplyTransitionRecipeArgs {
    /// Canonical DJ transition archetype (e.g., `bass_swap_long_blend`, `filter_sweep_out`).
    pub archetype: TransitionArchetype,
    /// Optional overlap length in bars (e.g., `8`, `16`, `32`).
    #[serde(default)]
    pub overlap_bars: Option<u8>,
    /// Optional transition mode override.
    #[serde(default)]
    pub mode: Option<TransitionMode>,
    /// Quantized trigger condition.
    #[serde(default)]
    pub when: VoiceTriggerSpec,
}

/// Arguments for tool #7: `save_blend_and_bake_cues`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveBlendAndBakeCuesArgs {
    /// Target Pioneer DJ / rekordbox hardware profile (defaults to `cdj3000`).
    #[serde(default)]
    pub target_hardware: HardwareTargetProfile,
    /// Optional human-readable label for the saved blend / cue comment.
    #[serde(default)]
    pub label: Option<String>,
    /// Must remain `false` for voice-initiated bakes; collisions always prompt the Bake Cues modal.
    #[serde(default)]
    pub allow_overwrite: bool,
}

/// Human-readable summary of a single cue-bake hardware collision blocking silent write.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BakeConflictSummary {
    /// Track display label or deck name (e.g., `"Deck A - Outgoing Track"`).
    pub track_label: String,
    /// Proposed cue comment or role.
    pub proposed_cue_comment: String,
    /// Conflict kind (`"active_loop_collision"`, `"hot_cue_slot_overwrite"`,
    /// `"memory_cue_time_collision"`, `"slot_cap_exceeded"`, `"cdj_pad_out_of_range"`).
    pub conflict_kind: String,
    /// Existing colliding cue timestamp in milliseconds, if applicable.
    #[serde(default)]
    pub existing_in_time_ms: Option<u32>,
    /// Existing colliding cue comment, if applicable.
    #[serde(default)]
    pub existing_comment: Option<String>,
    /// Colliding 0-based hot cue pad slot index, if applicable.
    #[serde(default)]
    pub slot_index: Option<u8>,
}

/// Outcome returned by `save_blend_and_bake_cues`.
///
/// Voice tools NEVER silently overwrite an existing Active Loop or colliding CDJ Hot Cue pad:
/// whenever any collision exists, [`BakeOutcome::ConfirmationRequired`] is returned and triggers
/// `VoiceHudEvent::BakeConfirmationRequired` so the user resolves it explicitly in `BakeCuesModal`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BakeOutcome {
    /// Zero conflicts detected; cues were baked cleanly into global track cues.
    Applied {
        /// Total cues written across outgoing/incoming tracks.
        baked_cue_count: usize,
        /// Concise confirmation summary.
        summary: String,
    },
    /// One or more Active Loop or CDJ slot collisions detected; NO cues were overwritten.
    ConfirmationRequired {
        /// Blocking conflicts requiring explicit user resolution.
        conflicts: Vec<BakeConflictSummary>,
        /// Optional full `opendj-planner` bake preview report for the modal UI.
        #[serde(default)]
        preview: Option<BakePreviewReport>,
        /// Concise DJ warning summary.
        summary: String,
    },
}

/// Arguments for tool #8: `suggest_next_tracks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuggestNextTracksArgs {
    /// Optional single Vibe-Pivot lane (`None` queries all 5 parallel lanes).
    #[serde(default)]
    pub lane: Option<PivotLane>,
    /// Optional cap per lane (defaults to `3` for concise voice readout).
    #[serde(default)]
    pub top_n: Option<usize>,
    /// Optional natural-language vibe hint from the DJ.
    #[serde(default)]
    pub vibe_hint: Option<String>,
}

/// Concise track suggestion formatted for voice readout and HUD chips.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuggestedTrackBrief {
    /// Lane this suggestion belongs to.
    pub lane: PivotLane,
    /// Track title.
    pub title: String,
    /// Artist name.
    pub artist: String,
    /// Original track BPM.
    pub bpm: f32,
    /// Effective Camelot key string (e.g., `"8A"`).
    pub camelot_key: String,
    /// Combined compatibility & lane-fit score in `[0.0, 1.0]`.
    pub score: f32,
    /// Concise DJ rationale tags.
    #[serde(default)]
    pub reason_tags: Vec<String>,
}

/// Outcome returned by `suggest_next_tracks`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuggestNextTracksResult {
    /// Ranked concise suggestions suitable for voice/HUD rendering.
    pub suggestions: Vec<SuggestedTrackBrief>,
    /// Optional full `opendj-planner` 5-lane proposal payload.
    #[serde(default)]
    pub proposals: Option<PivotProposals>,
    /// Concise DJ summary.
    pub summary: String,
}

/// Arguments for tool #9: `abort_pending_automation` (`Esc` equivalent).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbortPendingAutomationArgs {
    /// Specific automation group to cancel, or `None` to abort all DJ automation groups.
    #[serde(default)]
    pub group_id: Option<AutomationGroupId>,
    /// Always forced `true` during voice dispatch so `VOICE_DUCK_GROUP_ID` stays exempt.
    #[serde(default = "default_true")]
    pub preserve_monitor_duck: bool,
}

/// Arguments for tool #10: `undo_last_action` (`Cmd+Z` atomic undo).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct UndoLastActionArgs {
    /// Whether to restore exact saved playhead frames (`false` keeps running playheads).
    #[serde(default)]
    pub restore_playhead: bool,
}

/// Generic structured outcome returned by non-specialized DJ tools.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceToolOutcome {
    /// Whether the operation succeeded.
    pub ok: bool,
    /// Concise DJ-facing summary string.
    pub summary: String,
    /// Optional RT automation group ID created, modified, or undone.
    #[serde(default)]
    pub group_id: Option<AutomationGroupId>,
    /// Optional structured metadata returned to Gemini Live.
    #[serde(default)]
    pub details: Value,
}

const fn default_true() -> bool {
    true
}

const fn default_rewind_bars() -> u8 {
    8
}

// =============================================================================
// Compact <= 250-Token Telemetry Context Snapshot
// =============================================================================

/// Non-RT musical metadata enriching a single deck inside the voice telemetry snapshot.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VoiceDeckContext {
    /// Track title (truncated when building compact JSON).
    pub title: Option<String>,
    /// Track artist (truncated when building compact JSON).
    pub artist: Option<String>,
    /// Sounding Camelot key (e.g., `"8A"` or `"10B"`).
    pub camelot_key: Option<String>,
    /// Active musical phrase label at the playhead.
    pub current_phrase: Option<PhraseLabel>,
    /// Remaining bars in the current phrase.
    pub phrase_bars_left: Option<u16>,
    /// Vocal presence classification (`instrumental`, `chops`, `lead`).
    pub vocal_class: Option<VocalClass>,
    /// Instantaneous `PVDI` vocal density indicator (`0..=4`).
    pub pvdi_level: Option<u8>,
}

/// Active studio blend audition metadata included in the compact voice telemetry snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceAuditionContext {
    /// Whether a studio blend audition session is active.
    pub active: bool,
    /// Active transition recipe archetype name, if any.
    pub active_recipe: Option<String>,
    /// Overlap length in bars, if staged.
    pub overlap_bars: Option<u8>,
    /// Current deterministic lint warning/error count for the staged transition.
    pub lint_issue_count: u8,
    /// Pending CDJ bake conflict count, if known.
    pub bake_conflict_count: u8,
}

/// Complete telemetry + musical metadata bundle queried from [`VoiceHostBridge`] on PTT-down.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VoiceTelemetryContext {
    /// Latest torn-read-free RT audio telemetry snapshot.
    pub engine: EngineTelemetrySnapshot,
    /// Deck A MIR / phrase / `PVDI` metadata.
    pub deck_a: VoiceDeckContext,
    /// Deck B MIR / phrase / `PVDI` metadata.
    pub deck_b: VoiceDeckContext,
    /// Active blend audition state.
    pub audition: VoiceAuditionContext,
}

/// Builds a crisp, compact (`<= 250` estimated tokens) JSON telemetry + phrase + `PVDI` +
/// audition snapshot injected via `clientContent` on PTT-down before voice audio streams.
#[must_use]
pub fn build_telemetry_context_snapshot(
    telemetry: &EngineTelemetrySnapshot,
    context: &VoiceTelemetryContext,
) -> Value {
    json!({
        "a": compact_deck_json(&telemetry.deck_a, &context.deck_a),
        "b": compact_deck_json(&telemetry.deck_b, &context.deck_b),
        "xf": round2(telemetry.crossfader),
        "grp": telemetry.active_automation_group,
        "pend": telemetry.pending_action_count,
        "undo": telemetry.undo_available,
        "duck": telemetry.monitor_duck_active,
        "aud": {
            "on": context.audition.active,
            "rcp": context.audition.active_recipe.as_deref().map(|s| truncate_str(s, 24)),
            "bars": context.audition.overlap_bars,
            "lint": context.audition.lint_issue_count,
            "conf": context.audition.bake_conflict_count,
        }
    })
}

fn compact_deck_json(deck: &opendj_audio::DeckTelemetry, meta: &VoiceDeckContext) -> Value {
    let bpm = f32::from(deck.effective_bpm_x100) / 100.0;
    let bar = deck.beat_index.map(|b| b / 4);
    #[allow(clippy::cast_possible_truncation)]
    let pos_s = (deck.position_ms() / 1_000.0).round() as i64;
    #[allow(clippy::cast_possible_truncation)]
    let rem_s = ((deck.duration_ms() - deck.position_ms()).max(0.0) / 1_000.0).round() as i64;
    json!({
        "play": deck.playing,
        "bpm": round2(bpm),
        "key": meta.camelot_key,
        "kl": deck.flags.key_lock,
        "bar": bar,
        "bt": deck.beat_in_bar,
        "pos": pos_s,
        "rem": rem_s,
        "lp": deck.loop_active,
        "eq": [round1(deck.eq_low_db), round1(deck.eq_mid_db), round1(deck.eq_high_db)],
        "flt": round2(deck.filter_position),
        "fad": round2(deck.fader),
        "phr": meta.current_phrase.map(PhraseLabel::as_str),
        "pbl": meta.phrase_bars_left,
        "voc": meta.vocal_class.map(VocalClass::as_str),
        "pvdi": meta.pvdi_level,
        "trk": meta.title.as_deref().map(|s| truncate_str(s, 28)),
    })
}

fn round1(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

fn truncate_str(input: &str, max_chars: usize) -> String {
    let mut chars = input.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}...")
    } else {
        collected
    }
}

// =============================================================================
// Host Bridge Trait & Dispatcher
// =============================================================================

/// Host integration trait bridging `opendj-voice` directly into `apps/desktop/src-tauri`
/// (`AppState` + `AudioEngineHandle` + `opendj-planner`) or [`MockVoiceHostBridge`] in tests.
pub trait VoiceHostBridge: Send + Sync + fmt::Debug {
    /// Captures the latest telemetry + phrase + `PVDI` + audition context for PTT injection.
    fn telemetry_context(&self) -> VoiceTelemetryContext;

    /// Smoothly ramps studio monitor ducking (`VOICE_DUCK_GROUP_ID = u32::MAX`) to `target_db`
    /// over `duration_ms`.
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] if the audio command fails.
    fn apply_monitor_duck(&self, target_db: f32, duration_ms: u32) -> Result<()>;

    /// Pauses any currently playing decks (for `PttDuckPolicy::PauseDecks`) and returns which
    /// decks were paused so PTT-up can resume them.
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] if deck control fails.
    fn pause_playing_decks(&self) -> Result<Vec<DeckId>>;

    /// Resumes decks previously paused by [`Self::pause_playing_decks`].
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] if deck control fails.
    fn resume_decks(&self, decks: &[DeckId]) -> Result<()>;

    /// Sends `EngineCommand::FlushAuxMonitor` for clickless (`5 ms`) voice barge-in.
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] if flushing fails.
    fn flush_aux_monitor(&self) -> Result<()>;

    /// Tool #1: `schedule_mixer_ramps`.
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] on validation or engine dispatch failure.
    fn schedule_mixer_ramps(&self, args: ScheduleMixerRampsArgs) -> Result<VoiceToolOutcome>;

    /// Tool #2: `schedule_deck_loop`.
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] on validation or engine dispatch failure.
    fn schedule_deck_loop(&self, args: ScheduleDeckLoopArgs) -> Result<VoiceToolOutcome>;

    /// Tool #3: `sync_and_cue_deck`.
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] on validation or engine dispatch failure.
    fn sync_and_cue_deck(&self, args: SyncAndCueDeckArgs) -> Result<VoiceToolOutcome>;

    /// Tool #4: `set_key_lock_and_tempo`.
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] on validation or engine dispatch failure.
    fn set_key_lock_and_tempo(&self, args: SetKeyLockAndTempoArgs) -> Result<VoiceToolOutcome>;

    /// Tool #5: `replay_audition_blend` (rewind `4-32` bars + re-arm automation curves).
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] if no audition blend is active or rewind fails.
    fn replay_audition_blend(&self, args: ReplayAuditionBlendArgs) -> Result<ReplayAuditionResult>;

    /// Tool #6: `apply_transition_recipe`.
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] on recipe compilation or scheduling failure.
    fn apply_transition_recipe(&self, args: ApplyTransitionRecipeArgs) -> Result<VoiceToolOutcome>;

    /// Tool #7: `save_blend_and_bake_cues` (returns `ConfirmationRequired` on ANY collision).
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] on DB or preview failure.
    fn save_blend_and_bake_cues(&self, args: SaveBlendAndBakeCuesArgs) -> Result<BakeOutcome>;

    /// Tool #8: `suggest_next_tracks` (calls `opendj-planner` 5-lane Vibe-Pivot).
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] on planner error.
    fn suggest_next_tracks(&self, args: SuggestNextTracksArgs) -> Result<SuggestNextTracksResult>;

    /// Tool #9: `abort_pending_automation` (`Esc` equivalent, always preserving `VOICE_DUCK_GROUP_ID`).
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] on cancel failure.
    fn abort_pending_automation(
        &self,
        args: AbortPendingAutomationArgs,
    ) -> Result<VoiceToolOutcome>;

    /// Tool #10: `undo_last_action` (`Cmd+Z` atomic undo, always exempting `VOICE_DUCK_GROUP_ID`).
    ///
    /// # Errors
    /// Returns [`VoiceError::HostBridge`] if undo fails.
    fn undo_last_action(&self, args: UndoLastActionArgs) -> Result<VoiceToolOutcome>;
}

/// Payload emitted via `VoiceHudEvent::BakeConfirmationRequired` when `save_blend_and_bake_cues`
/// detects an Active Loop or CDJ Hot Cue slot collision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BakeConfirmationPayload {
    /// Blocking hardware collisions.
    pub conflicts: Vec<BakeConflictSummary>,
    /// Optional full `opendj-planner` bake preview report.
    pub preview: Option<BakePreviewReport>,
    /// Concise DJ warning summary.
    pub summary: String,
}

/// Dispatch result produced by [`dispatch_voice_tool`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceToolDispatchResult {
    /// Structured JSON payload serialized into Gemini Live `toolResponse`.
    pub response_json: Value,
    /// Whether the tool completed cleanly (note: `ConfirmationRequired` is `ok = true` as a
    /// valid safety gate, not a transport/tool crash).
    pub ok: bool,
    /// Concise human-readable summary for HUD chips and traces.
    pub summary: String,
    /// Present when `save_blend_and_bake_cues` requires user modal confirmation.
    pub bake_confirmation: Option<BakeConfirmationPayload>,
}

/// Parses arguments, enforces voice safety invariants (`rewind_bars` in `4..=32`,
/// `preserve_monitor_duck = true`, `allow_overwrite = false`), and dispatches one of the 10
/// `NON_BLOCKING` set-prep voice tools against `bridge`.
///
/// # Errors
/// Returns [`VoiceError::Protocol`] for unknown tools or malformed JSON args, or
/// [`VoiceError::HostBridge`] when the host bridge reports an error.
#[allow(clippy::too_many_lines)]
pub fn dispatch_voice_tool(
    bridge: &dyn VoiceHostBridge,
    name: &str,
    args: Value,
) -> Result<VoiceToolDispatchResult> {
    match name {
        "schedule_mixer_ramps" => {
            let parsed: ScheduleMixerRampsArgs = serde_json::from_value(args)?;
            let out = bridge.schedule_mixer_ramps(parsed)?;
            Ok(VoiceToolDispatchResult {
                summary: out.summary.clone(),
                ok: out.ok,
                response_json: serde_json::to_value(out)?,
                bake_confirmation: None,
            })
        }
        "schedule_deck_loop" => {
            let parsed: ScheduleDeckLoopArgs = serde_json::from_value(args)?;
            let out = bridge.schedule_deck_loop(parsed)?;
            Ok(VoiceToolDispatchResult {
                summary: out.summary.clone(),
                ok: out.ok,
                response_json: serde_json::to_value(out)?,
                bake_confirmation: None,
            })
        }
        "sync_and_cue_deck" => {
            let parsed: SyncAndCueDeckArgs = serde_json::from_value(args)?;
            let out = bridge.sync_and_cue_deck(parsed)?;
            Ok(VoiceToolDispatchResult {
                summary: out.summary.clone(),
                ok: out.ok,
                response_json: serde_json::to_value(out)?,
                bake_confirmation: None,
            })
        }
        "set_key_lock_and_tempo" => {
            let parsed: SetKeyLockAndTempoArgs = serde_json::from_value(args)?;
            let out = bridge.set_key_lock_and_tempo(parsed)?;
            Ok(VoiceToolDispatchResult {
                summary: out.summary.clone(),
                ok: out.ok,
                response_json: serde_json::to_value(out)?,
                bake_confirmation: None,
            })
        }
        "replay_audition_blend" => {
            let mut parsed: ReplayAuditionBlendArgs = serde_json::from_value(args)?;
            parsed.rewind_bars = parsed
                .rewind_bars
                .clamp(MIN_REPLAY_REWIND_BARS, MAX_REPLAY_REWIND_BARS);
            let out = bridge.replay_audition_blend(parsed)?;
            Ok(VoiceToolDispatchResult {
                summary: out.summary.clone(),
                ok: true,
                response_json: serde_json::to_value(out)?,
                bake_confirmation: None,
            })
        }
        "apply_transition_recipe" => {
            let parsed: ApplyTransitionRecipeArgs = serde_json::from_value(args)?;
            let out = bridge.apply_transition_recipe(parsed)?;
            Ok(VoiceToolDispatchResult {
                summary: out.summary.clone(),
                ok: out.ok,
                response_json: serde_json::to_value(out)?,
                bake_confirmation: None,
            })
        }
        "save_blend_and_bake_cues" => {
            let mut parsed: SaveBlendAndBakeCuesArgs = serde_json::from_value(args)?;
            // Voice tools NEVER silently overwrite colliding Active Loops or CDJ slots.
            parsed.allow_overwrite = false;
            let outcome = bridge.save_blend_and_bake_cues(parsed)?;
            let response_json = serde_json::to_value(&outcome)?;
            match outcome {
                BakeOutcome::Applied { summary, .. } => Ok(VoiceToolDispatchResult {
                    response_json,
                    ok: true,
                    summary,
                    bake_confirmation: None,
                }),
                BakeOutcome::ConfirmationRequired {
                    conflicts,
                    preview,
                    summary,
                } => Ok(VoiceToolDispatchResult {
                    response_json,
                    ok: true,
                    summary: summary.clone(),
                    bake_confirmation: Some(BakeConfirmationPayload {
                        conflicts,
                        preview,
                        summary,
                    }),
                }),
            }
        }
        "suggest_next_tracks" => {
            let parsed: SuggestNextTracksArgs = serde_json::from_value(args)?;
            let out = bridge.suggest_next_tracks(parsed)?;
            Ok(VoiceToolDispatchResult {
                summary: out.summary.clone(),
                ok: true,
                response_json: serde_json::to_value(out)?,
                bake_confirmation: None,
            })
        }
        "abort_pending_automation" => {
            let mut parsed: AbortPendingAutomationArgs = serde_json::from_value(args)?;
            // Invariant: Esc / voice abort ALWAYS preserves VOICE_DUCK_GROUP_ID.
            parsed.preserve_monitor_duck = true;
            if parsed.group_id == Some(VOICE_DUCK_GROUP_ID) {
                parsed.group_id = None;
            }
            let out = bridge.abort_pending_automation(parsed)?;
            Ok(VoiceToolDispatchResult {
                summary: out.summary.clone(),
                ok: out.ok,
                response_json: serde_json::to_value(out)?,
                bake_confirmation: None,
            })
        }
        "undo_last_action" => {
            let parsed: UndoLastActionArgs = serde_json::from_value(args)?;
            let out = bridge.undo_last_action(parsed)?;
            Ok(VoiceToolDispatchResult {
                summary: out.summary.clone(),
                ok: out.ok,
                response_json: serde_json::to_value(out)?,
                bake_confirmation: None,
            })
        }
        unknown => Err(VoiceError::Protocol(format!(
            "unknown voice tool '{unknown}'"
        ))),
    }
}

// =============================================================================
// Deterministic MockVoiceHostBridge (Zero-Hardware CI & Preview)
// =============================================================================

/// Recorded monitor duck command captured by [`MockVoiceHostBridge`].
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedDuckCall {
    /// Reserved voice duck group ID (`VOICE_DUCK_GROUP_ID = u32::MAX`).
    pub group_id: AutomationGroupId,
    /// Requested target duck attenuation in dB.
    pub target_db: f32,
    /// Requested ramp duration in milliseconds.
    pub duration_ms: u32,
}

/// Recorded tool invocation captured by [`MockVoiceHostBridge`].
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedToolCall {
    /// Canonical tool name.
    pub name: String,
    /// Serialized arguments received by the bridge.
    pub args: Value,
}

/// Internal inspectable state of [`MockVoiceHostBridge`].
#[derive(Debug, Clone)]
pub struct MockHostState {
    /// Telemetry context returned on PTT-down.
    pub context: VoiceTelemetryContext,
    /// Current simulated master monitor duck dB (`0.0` un-ducked, `-15.0` ducked).
    pub monitor_duck_db: f32,
    /// History of `apply_monitor_duck` calls.
    pub duck_calls: Vec<RecordedDuckCall>,
    /// History of paused deck lists during `PauseDecks`.
    pub pause_calls: Vec<Vec<DeckId>>,
    /// History of resumed deck lists after `PauseDecks`.
    pub resume_calls: Vec<Vec<DeckId>>,
    /// Number of `flush_aux_monitor` barge-in calls.
    pub flush_aux_count: usize,
    /// Active simulated DJ automation group IDs (never contains `VOICE_DUCK_GROUP_ID`).
    pub active_groups: Vec<AutomationGroupId>,
    /// Simulated RT undo stack of DJ group IDs (never contains `VOICE_DUCK_GROUP_ID`).
    pub undo_stack: Vec<AutomationGroupId>,
    /// Monotonic counter issuing new DJ automation group IDs.
    pub next_group_id: AutomationGroupId,
    /// Simulated rewinds performed by `replay_audition_blend`.
    pub replay_history: Vec<ReplayAuditionResult>,
    /// Number of cues actually baked when no collisions exist.
    pub baked_cue_writes: usize,
    /// Pre-configured collisions causing `save_blend_and_bake_cues` to return
    /// [`BakeOutcome::ConfirmationRequired`] without overwriting!
    pub configured_bake_conflicts: Vec<BakeConflictSummary>,
    /// Pre-configured suggestions returned by `suggest_next_tracks`.
    pub configured_suggestions: Vec<SuggestedTrackBrief>,
    /// Chronological log of all tool invocations.
    pub tool_calls: Vec<RecordedToolCall>,
}

impl Default for MockHostState {
    fn default() -> Self {
        let mut engine = EngineTelemetrySnapshot {
            output_sample_rate_hz: 48_000,
            ..EngineTelemetrySnapshot::default()
        };
        engine.deck_a.playing = true;
        engine.deck_a.track_loaded = true;
        engine.deck_a.sample_rate_hz = 48_000;
        engine.deck_a.sample_pos = 48_000 * 120;
        engine.deck_a.duration_frames = 48_000 * 300;
        engine.deck_a.effective_bpm_x100 = 12_400;
        engine.deck_a.original_bpm_x100 = 12_400;
        engine.deck_a.beat_index = Some(248);
        engine.deck_a.beat_in_bar = 1;
        engine.deck_a.bar_beats = 4;
        engine.deck_a.fader = 1.0;
        engine.deck_a.flags.key_lock = true;

        engine.deck_b.playing = false;
        engine.deck_b.track_loaded = true;
        engine.deck_b.sample_rate_hz = 48_000;
        engine.deck_b.sample_pos = 48_000 * 32;
        engine.deck_b.duration_frames = 48_000 * 320;
        engine.deck_b.effective_bpm_x100 = 12_400;
        engine.deck_b.original_bpm_x100 = 12_400;
        engine.deck_b.beat_index = Some(64);
        engine.deck_b.beat_in_bar = 1;
        engine.deck_b.bar_beats = 4;
        engine.deck_b.fader = 0.0;
        engine.deck_b.flags.key_lock = true;

        let context = VoiceTelemetryContext {
            engine,
            deck_a: VoiceDeckContext {
                title: Some("Angel Dust".to_owned()),
                artist: Some("PAWSA".to_owned()),
                camelot_key: Some("10B".to_owned()),
                current_phrase: Some(PhraseLabel::Outro),
                phrase_bars_left: Some(16),
                vocal_class: Some(VocalClass::Instrumental),
                pvdi_level: Some(0),
            },
            deck_b: VoiceDeckContext {
                title: Some("Midnight Roller".to_owned()),
                artist: Some("Studio Test".to_owned()),
                camelot_key: Some("10B".to_owned()),
                current_phrase: Some(PhraseLabel::Intro),
                phrase_bars_left: Some(16),
                vocal_class: Some(VocalClass::Chops),
                pvdi_level: Some(1),
            },
            audition: VoiceAuditionContext {
                active: true,
                active_recipe: Some("bass_swap_long_blend".to_owned()),
                overlap_bars: Some(16),
                lint_issue_count: 0,
                bake_conflict_count: 0,
            },
        };

        Self {
            context,
            monitor_duck_db: 0.0,
            duck_calls: Vec::new(),
            pause_calls: Vec::new(),
            resume_calls: Vec::new(),
            flush_aux_count: 0,
            active_groups: Vec::new(),
            undo_stack: Vec::new(),
            next_group_id: 1,
            replay_history: Vec::new(),
            baked_cue_writes: 0,
            configured_bake_conflicts: Vec::new(),
            configured_suggestions: vec![SuggestedTrackBrief {
                lane: PivotLane::Maintain,
                title: "Deep Groove".to_owned(),
                artist: "Club Space".to_owned(),
                bpm: 124.0,
                camelot_key: "10B".to_owned(),
                score: 0.94,
                reason_tags: vec!["exact_key".to_owned(), "16_bar_intro".to_owned()],
            }],
            tool_calls: Vec::new(),
        }
    }
}

/// Deterministic in-memory [`VoiceHostBridge`] for unit tests, integration tests `T1`-`T8`, and
/// headless simulation.
#[derive(Debug, Clone, Default)]
pub struct MockVoiceHostBridge {
    state: Arc<Mutex<MockHostState>>,
}

impl MockVoiceHostBridge {
    /// Creates a new [`MockVoiceHostBridge`] pre-loaded with realistic dual-deck studio state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures bake collisions that force `save_blend_and_bake_cues` to return
    /// [`BakeOutcome::ConfirmationRequired`] without mutating cues.
    pub fn set_bake_conflicts(&self, conflicts: Vec<BakeConflictSummary>) {
        if let Ok(mut guard) = self.state.lock() {
            guard.context.audition.bake_conflict_count =
                u8::try_from(conflicts.len()).unwrap_or(u8::MAX);
            guard.configured_bake_conflicts = conflicts;
        }
    }

    /// Mutates internal mock host state cleanly via a closure.
    pub fn with_state_mut<R>(&self, f: impl FnOnce(&mut MockHostState) -> R) -> Option<R> {
        self.state.lock().ok().map(|mut guard| f(&mut guard))
    }

    /// Returns a cloned snapshot of all recorded host state & tool calls.
    #[must_use]
    pub fn snapshot(&self) -> MockHostState {
        self.state
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }
}

impl VoiceHostBridge for MockVoiceHostBridge {
    fn telemetry_context(&self) -> VoiceTelemetryContext {
        self.state
            .lock()
            .map(|guard| guard.context.clone())
            .unwrap_or_default()
    }

    fn apply_monitor_duck(&self, target_db: f32, duration_ms: u32) -> Result<()> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        guard.monitor_duck_db = target_db.clamp(-60.0, 0.0);
        guard.context.engine.master_monitor_duck_db = guard.monitor_duck_db;
        guard.context.engine.monitor_duck_active = guard.monitor_duck_db < -0.1;
        guard.duck_calls.push(RecordedDuckCall {
            group_id: VOICE_DUCK_GROUP_ID,
            target_db,
            duration_ms,
        });
        Ok(())
    }

    fn pause_playing_decks(&self) -> Result<Vec<DeckId>> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        let mut paused = Vec::new();
        if guard.context.engine.deck_a.playing {
            guard.context.engine.deck_a.playing = false;
            paused.push(DeckId::A);
        }
        if guard.context.engine.deck_b.playing {
            guard.context.engine.deck_b.playing = false;
            paused.push(DeckId::B);
        }
        guard.pause_calls.push(paused.clone());
        Ok(paused)
    }

    fn resume_decks(&self, decks: &[DeckId]) -> Result<()> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        for &deck in decks {
            match deck {
                DeckId::A => guard.context.engine.deck_a.playing = true,
                DeckId::B => guard.context.engine.deck_b.playing = true,
            }
        }
        guard.resume_calls.push(decks.to_vec());
        Ok(())
    }

    fn flush_aux_monitor(&self) -> Result<()> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        guard.flush_aux_count = guard.flush_aux_count.saturating_add(1);
        Ok(())
    }

    fn schedule_mixer_ramps(&self, args: ScheduleMixerRampsArgs) -> Result<VoiceToolOutcome> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        let group_id = guard.next_group_id;
        guard.next_group_id = guard.next_group_id.saturating_add(1).max(1);
        guard.active_groups.push(group_id);
        if args.save_undo_snapshot {
            guard.undo_stack.push(group_id);
        }
        guard.context.engine.active_automation_group = group_id;
        guard.context.engine.undo_available = !guard.undo_stack.is_empty();
        let ramp_count = args.ramps.len();
        guard.tool_calls.push(RecordedToolCall {
            name: "schedule_mixer_ramps".to_owned(),
            args: serde_json::to_value(&args)?,
        });
        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!("Armed {ramp_count} mixer ramp(s) in group {group_id}."),
            group_id: Some(group_id),
            details: json!({ "ramp_count": ramp_count }),
        })
    }

    fn schedule_deck_loop(&self, args: ScheduleDeckLoopArgs) -> Result<VoiceToolOutcome> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        let loop_active = {
            let target_deck = match args.deck {
                VoiceDeck::A => &mut guard.context.engine.deck_a,
                VoiceDeck::B => &mut guard.context.engine.deck_b,
            };
            match args.action {
                LoopToolAction::EngageBeatLoop
                | LoopToolAction::HalveLoop
                | LoopToolAction::DoubleLoop => target_deck.loop_active = true,
                LoopToolAction::ExitLoop => target_deck.loop_active = false,
            }
            target_deck.loop_active
        };
        guard.tool_calls.push(RecordedToolCall {
            name: "schedule_deck_loop".to_owned(),
            args: serde_json::to_value(&args)?,
        });
        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!("Scheduled {:?} on deck {:?}.", args.action, args.deck),
            group_id: None,
            details: json!({ "loop_active": loop_active }),
        })
    }

    fn sync_and_cue_deck(&self, args: SyncAndCueDeckArgs) -> Result<VoiceToolOutcome> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        let target_deck = match args.follower {
            VoiceDeck::A => &mut guard.context.engine.deck_a,
            VoiceDeck::B => &mut guard.context.engine.deck_b,
        };
        target_deck.sync_locked = args.lock_sync;
        target_deck.sync_align_downbeat = args.align_downbeat;
        if let Some(play) = args.play {
            target_deck.playing = play;
        }
        guard.tool_calls.push(RecordedToolCall {
            name: "sync_and_cue_deck".to_owned(),
            args: serde_json::to_value(&args)?,
        });
        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!(
                "Synced deck {:?} to {:?} (downbeat={}).",
                args.follower, args.leader, args.align_downbeat
            ),
            group_id: None,
            details: json!({ "sync_locked": args.lock_sync }),
        })
    }

    fn set_key_lock_and_tempo(&self, args: SetKeyLockAndTempoArgs) -> Result<VoiceToolOutcome> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        let target_deck = match args.deck {
            VoiceDeck::A => &mut guard.context.engine.deck_a,
            VoiceDeck::B => &mut guard.context.engine.deck_b,
        };
        if let Some(kl) = args.key_lock {
            target_deck.flags.key_lock = kl;
        }
        if let Some(bpm) = args.target_bpm {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                target_deck.effective_bpm_x100 = (bpm.clamp(40.0, 240.0) * 100.0).round() as u16;
            }
        }
        guard.tool_calls.push(RecordedToolCall {
            name: "set_key_lock_and_tempo".to_owned(),
            args: serde_json::to_value(&args)?,
        });
        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!("Updated Key Lock/tempo on deck {:?}.", args.deck),
            group_id: None,
            details: json!({}),
        })
    }

    fn replay_audition_blend(&self, args: ReplayAuditionBlendArgs) -> Result<ReplayAuditionResult> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        let bars = args
            .rewind_bars
            .clamp(MIN_REPLAY_REWIND_BARS, MAX_REPLAY_REWIND_BARS);
        // Compute bar frames from Deck A BPM & sample rate.
        let sr = u64::from(guard.context.engine.deck_a.sample_rate_hz.max(44_100));
        let bpm = f64::from(guard.context.engine.deck_a.effective_bpm_x100.max(6_000)) / 100.0;
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let rewind_frames = ((f64::from(bars) * 4.0 * 60.0 / bpm) * (sr as f64)).round() as u64;
        guard.context.engine.deck_a.sample_pos = guard
            .context
            .engine
            .deck_a
            .sample_pos
            .saturating_sub(rewind_frames);
        guard.context.engine.deck_b.sample_pos = guard
            .context
            .engine
            .deck_b
            .sample_pos
            .saturating_sub(rewind_frames);

        let (rearmed_group_id, curves_rearmed) = if args.rearm_automation {
            let gid = guard.next_group_id;
            guard.next_group_id = guard.next_group_id.saturating_add(1).max(1);
            guard.active_groups.push(gid);
            guard.undo_stack.push(gid);
            guard.context.engine.active_automation_group = gid;
            guard.context.engine.undo_available = true;
            (Some(gid), 4_usize)
        } else {
            (None, 0_usize)
        };

        let result = ReplayAuditionResult {
            rewound_bars: bars,
            deck_a_frame: guard.context.engine.deck_a.sample_pos,
            deck_b_frame: guard.context.engine.deck_b.sample_pos,
            rearmed_group_id,
            curves_rearmed,
            summary: format!(
                "Rewound blend {bars} bars and re-armed {curves_rearmed} transition curve(s)."
            ),
        };
        guard.replay_history.push(result.clone());
        guard.tool_calls.push(RecordedToolCall {
            name: "replay_audition_blend".to_owned(),
            args: serde_json::to_value(&args)?,
        });
        Ok(result)
    }

    fn apply_transition_recipe(&self, args: ApplyTransitionRecipeArgs) -> Result<VoiceToolOutcome> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        let group_id = guard.next_group_id;
        guard.next_group_id = guard.next_group_id.saturating_add(1).max(1);
        guard.active_groups.push(group_id);
        guard.undo_stack.push(group_id);
        guard.context.audition.active = true;
        guard.context.audition.active_recipe = Some(args.archetype.as_str().to_owned());
        if let Some(bars) = args.overlap_bars {
            guard.context.audition.overlap_bars = Some(bars);
        }
        guard.context.engine.active_automation_group = group_id;
        guard.context.engine.undo_available = true;
        guard.tool_calls.push(RecordedToolCall {
            name: "apply_transition_recipe".to_owned(),
            args: serde_json::to_value(&args)?,
        });
        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!(
                "Armed '{}' transition recipe in group {group_id}.",
                args.archetype.as_str()
            ),
            group_id: Some(group_id),
            details: json!({ "archetype": args.archetype.as_str() }),
        })
    }

    fn save_blend_and_bake_cues(&self, args: SaveBlendAndBakeCuesArgs) -> Result<BakeOutcome> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        guard.tool_calls.push(RecordedToolCall {
            name: "save_blend_and_bake_cues".to_owned(),
            args: serde_json::to_value(&args)?,
        });
        if !guard.configured_bake_conflicts.is_empty() {
            let conflicts = guard.configured_bake_conflicts.clone();
            let count = conflicts.len();
            return Ok(BakeOutcome::ConfirmationRequired {
                conflicts,
                preview: None,
                summary: format!(
                    "Bake paused: {count} hardware cue/Active Loop conflict(s) require confirmation in Bake Cues modal."
                ),
            });
        }
        guard.baked_cue_writes = guard.baked_cue_writes.saturating_add(2);
        Ok(BakeOutcome::Applied {
            baked_cue_count: 2,
            summary: format!(
                "Baked 2 blend cue(s) for {}.",
                args.target_hardware.as_str()
            ),
        })
    }

    fn suggest_next_tracks(&self, args: SuggestNextTracksArgs) -> Result<SuggestNextTracksResult> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        let top_n = args.top_n.unwrap_or(3).max(1);
        let filtered: Vec<SuggestedTrackBrief> = guard
            .configured_suggestions
            .iter()
            .filter(|s| args.lane.is_none_or(|lane| s.lane == lane))
            .take(top_n)
            .cloned()
            .collect();
        guard.tool_calls.push(RecordedToolCall {
            name: "suggest_next_tracks".to_owned(),
            args: serde_json::to_value(&args)?,
        });
        let count = filtered.len();
        Ok(SuggestNextTracksResult {
            suggestions: filtered,
            proposals: None,
            summary: format!("Found {count} Vibe-Pivot track suggestion(s)."),
        })
    }

    fn abort_pending_automation(
        &self,
        args: AbortPendingAutomationArgs,
    ) -> Result<VoiceToolOutcome> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        let before = guard.active_groups.len();
        if let Some(gid) = args.group_id {
            guard.active_groups.retain(|&g| g != gid);
        } else {
            guard.active_groups.clear();
        }
        // Explicitly preserve `monitor_duck_db` (`VOICE_DUCK_GROUP_ID`)!
        guard.context.engine.active_automation_group =
            guard.active_groups.last().copied().unwrap_or(0);
        guard.tool_calls.push(RecordedToolCall {
            name: "abort_pending_automation".to_owned(),
            args: serde_json::to_value(&args)?,
        });
        let cancelled = before.saturating_sub(guard.active_groups.len());
        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!(
                "Aborted {cancelled} pending automation group(s); monitor ducking preserved."
            ),
            group_id: args.group_id,
            details: json!({
                "cancelled_groups": cancelled,
                "preserve_monitor_duck": args.preserve_monitor_duck,
                "monitor_duck_db": guard.monitor_duck_db,
            }),
        })
    }

    fn undo_last_action(&self, args: UndoLastActionArgs) -> Result<VoiceToolOutcome> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| VoiceError::HostBridge("mock host lock poisoned".to_owned()))?;
        let undone = guard.undo_stack.pop();
        if let Some(gid) = undone {
            guard.active_groups.retain(|&g| g != gid);
        }
        guard.context.engine.active_automation_group =
            guard.active_groups.last().copied().unwrap_or(0);
        guard.context.engine.undo_available = !guard.undo_stack.is_empty();
        guard.tool_calls.push(RecordedToolCall {
            name: "undo_last_action".to_owned(),
            args: serde_json::to_value(&args)?,
        });
        Ok(VoiceToolOutcome {
            ok: undone.is_some(),
            summary: match undone {
                Some(gid) => format!("Undid automation group {gid} (monitor ducking exempt)."),
                None => "Nothing to undo.".to_owned(),
            },
            group_id: undone,
            details: json!({
                "undone_group_id": undone,
                "monitor_duck_db": guard.monitor_duck_db,
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_context_snapshot_stays_within_250_token_budget() -> Result<()> {
        let bridge = MockVoiceHostBridge::new();
        let ctx = bridge.telemetry_context();
        let snap = build_telemetry_context_snapshot(&ctx.engine, &ctx);
        let serialized = serde_json::to_string(&snap)?;
        // Conservative token estimate (~3.5 chars/token for compact JSON keys & numbers).
        let est_tokens = serialized.len().div_ceil(3);
        assert!(
            est_tokens <= 250,
            "telemetry snapshot too large: {} bytes (~{} tokens): {}",
            serialized.len(),
            est_tokens,
            serialized
        );
        assert_eq!(snap["a"]["key"], "10B");
        assert_eq!(snap["aud"]["on"], true);
        Ok(())
    }

    #[test]
    fn replay_and_abort_enforce_voice_safety_invariants() -> Result<()> {
        let bridge = MockVoiceHostBridge::new();
        bridge.apply_monitor_duck(-15.0, 50)?;

        // Clamps out-of-range rewind_bars (e.g. 2 -> 4, 64 -> 32).
        let r1 = dispatch_voice_tool(
            &bridge,
            "replay_audition_blend",
            json!({ "rewind_bars": 2, "rearm_automation": true }),
        )?;
        assert_eq!(r1.response_json["rewound_bars"], 4);

        let r2 = dispatch_voice_tool(
            &bridge,
            "replay_audition_blend",
            json!({ "rewind_bars": 99, "rearm_automation": true }),
        )?;
        assert_eq!(r2.response_json["rewound_bars"], 32);

        // Even if model passes `preserve_monitor_duck: false` or `group_id: VOICE_DUCK_GROUP_ID`,
        // dispatcher enforces monitor duck exemption!
        let abort = dispatch_voice_tool(
            &bridge,
            "abort_pending_automation",
            json!({ "group_id": VOICE_DUCK_GROUP_ID, "preserve_monitor_duck": false }),
        )?;
        assert_eq!(
            abort.response_json["details"]["preserve_monitor_duck"],
            true
        );
        assert!((bridge.snapshot().monitor_duck_db - (-15.0)).abs() < 1e-4);
        Ok(())
    }
}
