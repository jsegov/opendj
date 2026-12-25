//! Deterministic 0-indexed DJ transition recipe types, archetype compilation, bar-exact
//! override merging, and ranked default recipe proposals.
//!
//! All musical bar and beat coordinates are strictly 0-indexed (`bar_index = beat_index / 4`);
//! UI layers render `bar + 1`. Parameter identifiers and ramp shapes are shared directly from
//! [`opendj_core::{DeckAutomationParam, RampCurve}`].

use opendj_core::{DeckAutomationParam, RampCurve, TrackMirFeatures, TrackPhrase, VocalClass};
use serde::{Deserialize, Serialize};
use tracing::debug;
use uuid::Uuid;

use crate::compat::{DualModeEval, TrackCompatView, evaluate_dual_mode};
use crate::error::{PlannerError, Result};
use crate::profile::{StyleProfile, TransitionArchetype, TransitionMode};

/// Minimum dB threshold treated as full isolator kill (`gain = 0.0`, aligned with `opendj-audio`).
pub const FULL_KILL_DB: f32 = -60.0;

/// Maximum DJ isolator EQ boost in dB (`+6.0 dB`, aligned with `opendj-audio`).
pub const MAX_EQ_BOOST_DB: f32 = 6.0;

/// Target deck side inside a transition plan (independent of physical Deck A / Deck B slot).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionDeck {
    /// Currently playing track being mixed out.
    Outgoing,
    /// Next track being mixed in.
    Incoming,
}

/// Isolator EQ gain specification aligned with `opendj-audio`'s LR4 full-kill isolator.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EqLevel {
    /// Continuous perceptual dB gain in `[-60.0, +6.0]`.
    Db(f32),
    /// Exact full kill (`linear gain = 0.0`, encoded at `-60.0 dB` with kill flag).
    Kill,
}

impl EqLevel {
    /// Returns the numeric dB representation (`-60.0` for [`Self::Kill`]).
    #[must_use]
    pub fn to_db(self) -> f32 {
        match self {
            Self::Db(db) => db.clamp(FULL_KILL_DB, MAX_EQ_BOOST_DB),
            Self::Kill => FULL_KILL_DB,
        }
    }

    /// Returns `true` if this level represents an isolator full kill.
    #[must_use]
    pub fn is_kill(self) -> bool {
        match self {
            Self::Kill => true,
            Self::Db(db) => !db.is_finite() || db <= FULL_KILL_DB,
        }
    }
}

/// Single beat-quantized parameter automation ramp on either the outgoing or incoming deck.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionRamp {
    /// Deck targeted by this ramp.
    pub deck: TransitionDeck,
    /// Canonical automatable parameter shared with `opendj-core` and `opendj-audio`.
    pub param: DeckAutomationParam,
    /// Zero-based starting beat relative to transition start (`0..=overlap_beats`).
    pub start_rel_beat: u32,
    /// Duration of the ramp in beats (`0` represents an instantaneous step at `start_rel_beat`).
    pub duration_beats: u16,
    /// Value at `start_rel_beat` (dB for EQ/trim, `[-1.0, +1.0]` for filter, `[0.0, 1.0]` for fader).
    pub from_value: f32,
    /// Target value at `start_rel_beat + duration_beats`.
    pub to_value: f32,
    /// Whether the isolator kill flag is asserted at the start of the ramp.
    pub kill_start: bool,
    /// Whether the isolator kill flag is asserted at the end of the ramp.
    pub kill_end: bool,
    /// Canonical interpolation curve shape from `opendj-core`.
    pub curve: RampCurve,
}

impl TransitionRamp {
    /// Exclusive ending relative beat (`start_rel_beat + duration_beats`).
    #[must_use]
    pub fn end_rel_beat(&self) -> u32 {
        self.start_rel_beat
            .saturating_add(u32::from(self.duration_beats))
    }

    /// Evaluates this ramp at 0-indexed `rel_beat`, returning `None` if `rel_beat < start_rel_beat`
    /// or `Some((value, is_killed))` if active or completed.
    #[must_use]
    pub fn eval_at_beat(&self, rel_beat: u32) -> Option<(f32, bool)> {
        if rel_beat < self.start_rel_beat {
            return None;
        }
        let dur = u32::from(self.duration_beats);
        if dur == 0 || rel_beat >= self.end_rel_beat() {
            return Some((self.to_value, self.kill_end));
        }
        #[allow(clippy::cast_precision_loss)]
        let t = (rel_beat - self.start_rel_beat) as f32 / (dur as f32);
        let w = self.curve.eval(t);
        let value = self.from_value + (self.to_value - self.from_value) * w;
        let is_eq = matches!(
            self.param,
            DeckAutomationParam::EqLow | DeckAutomationParam::EqMid | DeckAutomationParam::EqHigh
        );
        let killed = if !is_eq {
            false
        } else if w <= 0.0 {
            self.kill_start
        } else if w >= 1.0 {
            self.kill_end
        } else {
            value <= FULL_KILL_DB
        };
        Some((value, killed))
    }

    /// Validates parameter value finiteness and domain bounds.
    ///
    /// # Errors
    /// Returns [`PlannerError::InvalidRecipe`] if values are non-finite or out of range.
    pub fn validate(&self) -> Result<()> {
        if !self.from_value.is_finite() || !self.to_value.is_finite() {
            return Err(PlannerError::InvalidRecipe(format!(
                "non-finite ramp value for {} on {:?}",
                self.param, self.deck
            )));
        }
        match self.param {
            DeckAutomationParam::EqLow
            | DeckAutomationParam::EqMid
            | DeckAutomationParam::EqHigh => {
                if self.from_value < FULL_KILL_DB
                    || self.from_value > MAX_EQ_BOOST_DB
                    || self.to_value < FULL_KILL_DB
                    || self.to_value > MAX_EQ_BOOST_DB
                {
                    return Err(PlannerError::InvalidRecipe(format!(
                        "EQ ramp values ({}, {}) outside [{FULL_KILL_DB}, {MAX_EQ_BOOST_DB}] dB",
                        self.from_value, self.to_value
                    )));
                }
            }
            DeckAutomationParam::Filter => {
                if !(-1.0..=1.0).contains(&self.from_value)
                    || !(-1.0..=1.0).contains(&self.to_value)
                {
                    return Err(PlannerError::InvalidRecipe(format!(
                        "filter ramp values ({}, {}) outside [-1.0, 1.0]",
                        self.from_value, self.to_value
                    )));
                }
            }
            DeckAutomationParam::Fader => {
                if !(0.0..=1.0).contains(&self.from_value) || !(0.0..=1.0).contains(&self.to_value)
                {
                    return Err(PlannerError::InvalidRecipe(format!(
                        "fader ramp values ({}, {}) outside [0.0, 1.0]",
                        self.from_value, self.to_value
                    )));
                }
            }
            DeckAutomationParam::TrimDb => {
                if !(-24.0..=12.0).contains(&self.from_value)
                    || !(-24.0..=12.0).contains(&self.to_value)
                {
                    return Err(PlannerError::InvalidRecipe(format!(
                        "trim_db ramp values ({}, {}) outside [-24.0, 12.0] dB",
                        self.from_value, self.to_value
                    )));
                }
            }
            DeckAutomationParam::PitchRatio => {
                if !(0.25..=4.0).contains(&self.from_value)
                    || !(0.25..=4.0).contains(&self.to_value)
                {
                    return Err(PlannerError::InvalidRecipe(format!(
                        "pitch_ratio ramp values ({}, {}) outside [0.25, 4.0]",
                        self.from_value, self.to_value
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Origin of a surgical [`BarExactOverride`] applied on top of a baseline recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverrideSource {
    /// Authored directly via the desktop UI popover or mixer strip.
    UserUi,
    /// Emitted by the Set IDE coding agent.
    AgentChat,
    /// Emitted by the Phase-3 set-prep voice copilot.
    VoiceCopilot,
}

/// Surgical bar/beat-exact automation override layered over a compiled archetype baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BarExactOverride {
    /// Stable identifier for diffing and selective removal.
    pub id: Uuid,
    /// Zero-based relative beat anchor matching `ramp.start_rel_beat`.
    pub rel_beat: u32,
    /// Replacement ramp segment.
    pub ramp: TransitionRamp,
    /// Authoring source of this override.
    pub source: OverrideSource,
}

/// Specification for a phase-synced `pitch_ratio` BPM glide across a transition window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BpmGlideSpec {
    /// Zero-based relative beat where the tempo glide begins.
    pub start_rel_beat: u32,
    /// Glide duration in beats (`>= 1`).
    pub duration_beats: u16,
    /// Starting BPM at `start_rel_beat`.
    pub from_bpm: f32,
    /// Target BPM at `start_rel_beat + duration_beats`.
    pub to_bpm: f32,
    /// Interpolation curve for the glide.
    pub curve: RampCurve,
}

/// Specification for an outgoing outro beat-loop holding a clean groove bed during a blend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutroLoopSpec {
    /// Zero-based beat index inside the outgoing track where the loop begins.
    pub outgoing_start_beat: u32,
    /// Loop length in beats (typically `4`, `8`, `16`, or `32`).
    pub length_beats: u16,
    /// Zero-based relative transition beat at which the loop exits or finishes fading out.
    pub exit_at_rel_beat: u32,
    /// Whether this loop should be proposed as a Pioneer hardware Active Loop (`Kind == 4`).
    pub bake_as_active_loop: bool,
}

/// Parameterized DJ transition recipe input to [`compile_transition_recipe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionRecipe {
    /// Canonical transition archetype.
    pub archetype: TransitionArchetype,
    /// Mechanical transition mode.
    pub mode: TransitionMode,
    /// Total overlap length in 4/4 bars (`>= 1`, converted to `overlap_bars * 4` beats).
    pub overlap_bars: u16,
    /// Zero-based starting bar in the outgoing track.
    pub outgoing_start_bar: u32,
    /// Zero-based starting bar in the incoming track.
    pub incoming_start_bar: u32,
    /// Optional 0-based relative bar inside the overlap where the bass/mid swap pivots
    /// (defaults to the bar-snapped midpoint `overlap_bars / 2`).
    pub swap_at_bar: Option<u16>,
    /// Optional outro loop configuration (auto-populated for [`TransitionArchetype::OutroActiveLoop`]).
    pub outro_loop: Option<OutroLoopSpec>,
    /// Optional BPM glide configuration (auto-emits `pitch_ratio` ramps on both decks).
    pub bpm_glide: Option<BpmGlideSpec>,
    /// Surgical bar-exact overrides merged deterministically over baseline ramps.
    pub bar_overrides: Vec<BarExactOverride>,
}

impl TransitionRecipe {
    /// Serializes this recipe to pretty-printed JSON.
    ///
    /// # Errors
    /// Returns [`PlannerError::Serialization`] if serialization fails.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deserializes a [`TransitionRecipe`] from JSON.
    ///
    /// # Errors
    /// Returns [`PlannerError::Serialization`] on invalid JSON.
    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }
}

/// Sampled effective mixer/transport automation state of one deck at a specific relative beat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeckAutomationState {
    /// Effective low isolator gain in dB (`-60.0..=6.0`).
    pub eq_low_db: f32,
    /// Whether the low isolator kill switch is engaged.
    pub eq_low_kill: bool,
    /// Effective mid isolator gain in dB (`-60.0..=6.0`).
    pub eq_mid_db: f32,
    /// Whether the mid isolator kill switch is engaged.
    pub eq_mid_kill: bool,
    /// Effective high isolator gain in dB (`-60.0..=6.0`).
    pub eq_high_db: f32,
    /// Whether the high isolator kill switch is engaged.
    pub eq_high_kill: bool,
    /// Effective bipolar DJ filter position (`-1.0` LPF .. `0.0` bypass .. `+1.0` HPF).
    pub filter: f32,
    /// Effective channel volume fader (`0.0..=1.0`).
    pub fader: f32,
    /// Effective channel trim in dB.
    pub trim_db: f32,
    /// Effective playback pitch/tempo multiplier (`1.0` = nominal transition BPM).
    pub pitch_ratio: f32,
}

impl DeckAutomationState {
    /// Default pre-transition deck state (`Outgoing` full unity, `Incoming` fader down at unity EQ).
    #[must_use]
    pub const fn initial_for(deck: TransitionDeck) -> Self {
        let fader = match deck {
            TransitionDeck::Outgoing => 1.0,
            TransitionDeck::Incoming => 0.0,
        };
        Self {
            eq_low_db: 0.0,
            eq_low_kill: false,
            eq_mid_db: 0.0,
            eq_mid_kill: false,
            eq_high_db: 0.0,
            eq_high_kill: false,
            filter: 0.0,
            fader,
            trim_db: 0.0,
            pitch_ratio: 1.0,
        }
    }
}

/// Deterministic compiled output of [`compile_transition_recipe`] ready for auditioning,
/// transition linting, ghost-curve visualization, and cue baking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledTransition {
    /// Deterministic/unique identifier for this compiled transition artifact.
    pub id: Uuid,
    /// Source transition archetype.
    pub archetype: TransitionArchetype,
    /// Mechanical transition mode.
    pub mode: TransitionMode,
    /// Total transition overlap span in beats (`overlap_bars * 4`).
    pub overlap_beats: u32,
    /// Zero-based starting beat in the outgoing track (`outgoing_start_bar * 4`).
    pub outgoing_start_beat: u32,
    /// Zero-based starting beat in the incoming track (`incoming_start_bar * 4`).
    pub incoming_start_beat: u32,
    /// Bar-snapped relative pivot beat where the primary swap/cut occurs.
    pub swap_rel_beat: u32,
    /// Resolved outro loop specification, if active.
    pub outro_loop: Option<OutroLoopSpec>,
    /// Resolved BPM glide specification, if active.
    pub bpm_glide: Option<BpmGlideSpec>,
    /// Pure archetype-generated baseline ramps before applying overrides.
    pub baseline_ramps: Vec<TransitionRamp>,
    /// Validated surgical bar-exact overrides.
    pub bar_overrides: Vec<BarExactOverride>,
    /// Merged chronological automation ramps actually executed by the RT audio engine and linter.
    pub effective_ramps: Vec<TransitionRamp>,
    /// Concise human-readable description of the compiled transition.
    pub summary: String,
}

impl CompiledTransition {
    /// Samples the effective post-override mixer and pitch state for `deck` at 0-indexed `rel_beat`.
    #[must_use]
    pub fn sample_deck_state(&self, deck: TransitionDeck, rel_beat: u32) -> DeckAutomationState {
        let mut state = DeckAutomationState::initial_for(deck);
        for ramp in &self.effective_ramps {
            if ramp.deck != deck {
                continue;
            }
            if let Some((value, killed)) = ramp.eval_at_beat(rel_beat) {
                match ramp.param {
                    DeckAutomationParam::EqLow => {
                        state.eq_low_db = value;
                        state.eq_low_kill = killed;
                    }
                    DeckAutomationParam::EqMid => {
                        state.eq_mid_db = value;
                        state.eq_mid_kill = killed;
                    }
                    DeckAutomationParam::EqHigh => {
                        state.eq_high_db = value;
                        state.eq_high_kill = killed;
                    }
                    DeckAutomationParam::Filter => state.filter = value,
                    DeckAutomationParam::Fader => state.fader = value,
                    DeckAutomationParam::TrimDb => state.trim_db = value,
                    DeckAutomationParam::PitchRatio => state.pitch_ratio = value,
                }
            }
        }
        state
    }
}

/// Compiles a [`TransitionRecipe`] deterministically into bar-snapped perceptual-dB EQ,
/// bipolar filter, equal-power fader, outro loop, and `pitch_ratio` ramps, merging any
/// [`BarExactOverride`] entries over the archetype baseline.
///
/// # Errors
/// Returns [`PlannerError::InvalidRecipe`] or [`PlannerError::InvalidOverride`] if overlap bars,
/// swap bar, BPM glide bounds, or overrides violate domain invariants.
#[allow(clippy::too_many_lines)]
pub fn compile_transition_recipe(recipe: &TransitionRecipe) -> Result<CompiledTransition> {
    if recipe.overlap_bars == 0 {
        return Err(PlannerError::InvalidRecipe(
            "overlap_bars must be >= 1".to_owned(),
        ));
    }
    let overlap_beats = u32::from(recipe.overlap_bars) * 4;
    let outgoing_start_beat = recipe.outgoing_start_bar.saturating_mul(4);
    let incoming_start_beat = recipe.incoming_start_bar.saturating_mul(4);

    let swap_bar = recipe
        .swap_at_bar
        .unwrap_or((recipe.overlap_bars / 2).max(1));
    if swap_bar > recipe.overlap_bars {
        return Err(PlannerError::InvalidRecipe(format!(
            "swap_at_bar ({swap_bar}) exceeds overlap_bars ({})",
            recipe.overlap_bars
        )));
    }
    let swap_rel_beat = (u32::from(swap_bar) * 4).min(overlap_beats);

    // Validate optional BPM glide spec.
    if let Some(glide) = &recipe.bpm_glide {
        if !glide.from_bpm.is_finite()
            || glide.from_bpm <= 0.0
            || !glide.to_bpm.is_finite()
            || glide.to_bpm <= 0.0
        {
            return Err(PlannerError::InvalidRecipe(
                "bpm_glide from_bpm and to_bpm must be finite and > 0".to_owned(),
            ));
        }
        if glide.duration_beats == 0 {
            return Err(PlannerError::InvalidRecipe(
                "bpm_glide duration_beats must be >= 1".to_owned(),
            ));
        }
    }

    // Resolve outro loop spec (auto-synthesize sensible 16-beat loop for OutroActiveLoop if omitted).
    let outro_loop = match (&recipe.outro_loop, recipe.archetype) {
        (Some(spec), _) => {
            if spec.length_beats == 0 {
                return Err(PlannerError::InvalidRecipe(
                    "outro_loop length_beats must be >= 1".to_owned(),
                ));
            }
            Some(spec.clone())
        }
        (None, TransitionArchetype::OutroActiveLoop) => {
            let default_len = (overlap_beats / 2).clamp(4, 16);
            #[allow(clippy::cast_possible_truncation)]
            let length_beats = default_len as u16;
            Some(OutroLoopSpec {
                outgoing_start_beat,
                length_beats,
                exit_at_rel_beat: overlap_beats,
                bake_as_active_loop: true,
            })
        }
        (None, _) => None,
    };

    let mut baseline_ramps = build_archetype_ramps(
        recipe.archetype,
        overlap_beats,
        swap_rel_beat,
        recipe.bpm_glide.as_ref(),
    );

    // If a non-TempoGlideBlend recipe still carries an explicit bpm_glide, append synced pitch ramps.
    if recipe.archetype != TransitionArchetype::TempoGlideBlend
        && let Some(glide) = &recipe.bpm_glide
    {
        append_bpm_glide_ramps(&mut baseline_ramps, glide);
    }

    for ramp in &baseline_ramps {
        ramp.validate()?;
    }

    // Validate overrides before merging.
    for ov in &recipe.bar_overrides {
        if ov.rel_beat > overlap_beats || ov.ramp.start_rel_beat > overlap_beats {
            return Err(PlannerError::InvalidOverride {
                rel_beat: ov.rel_beat,
                reason: format!("exceeds overlap_beats ({overlap_beats})"),
            });
        }
        if ov.rel_beat != ov.ramp.start_rel_beat {
            return Err(PlannerError::InvalidOverride {
                rel_beat: ov.rel_beat,
                reason: format!(
                    "rel_beat ({}) does not match ramp.start_rel_beat ({})",
                    ov.rel_beat, ov.ramp.start_rel_beat
                ),
            });
        }
        ov.ramp
            .validate()
            .map_err(|err| PlannerError::InvalidOverride {
                rel_beat: ov.rel_beat,
                reason: err.to_string(),
            })?;
    }

    let effective_ramps = merge_overrides(&baseline_ramps, &recipe.bar_overrides);
    let summary = format!(
        "{} ({}, {} bars, pivot bar {})",
        recipe.archetype,
        recipe.mode,
        recipe.overlap_bars,
        swap_rel_beat / 4
    );

    debug!(
        archetype = %recipe.archetype,
        mode = %recipe.mode,
        overlap_beats,
        swap_rel_beat,
        baseline_ramps = baseline_ramps.len(),
        overrides = recipe.bar_overrides.len(),
        effective_ramps = effective_ramps.len(),
        "compiled transition recipe"
    );

    Ok(CompiledTransition {
        id: Uuid::new_v4(),
        archetype: recipe.archetype,
        mode: recipe.mode,
        overlap_beats,
        outgoing_start_beat,
        incoming_start_beat,
        swap_rel_beat,
        outro_loop,
        bpm_glide: recipe.bpm_glide.clone(),
        baseline_ramps,
        bar_overrides: recipe.bar_overrides.clone(),
        effective_ramps,
        summary,
    })
}

/// Lightweight per-track MIR and mix-window context required by [`propose_default_recipes`].
#[derive(Debug, Clone)]
pub struct RecipeTrackContext<'a> {
    /// Pairwise compatibility view.
    pub compat: TrackCompatView<'a>,
    /// Total length of the track in beats.
    pub total_beats: u32,
    /// Recommended 0-based mix-in starting bar.
    pub intro_mix_start_bar: u32,
    /// Recommended mix-in window length in bars.
    pub intro_mix_bars: u16,
    /// Recommended 0-based mix-out starting bar.
    pub outro_mix_start_bar: u32,
    /// Recommended mix-out window length in bars.
    pub outro_mix_bars: u16,
    /// Optional 0-indexed segmented phrases.
    pub phrases: &'a [TrackPhrase],
}

impl<'a> RecipeTrackContext<'a> {
    /// Constructs a [`RecipeTrackContext`] from core MIR descriptors and phrases.
    #[must_use]
    pub const fn from_mir(
        bpm: f32,
        key: Option<opendj_core::MusicalKey>,
        total_beats: u32,
        mir: &TrackMirFeatures,
        phrases: &'a [TrackPhrase],
    ) -> Self {
        Self {
            compat: TrackCompatView::from_mir(bpm, key, mir),
            total_beats,
            intro_mix_start_bar: mir.intro_mix_start_bar,
            intro_mix_bars: mir.intro_mix_bars,
            outro_mix_start_bar: mir.outro_mix_start_bar,
            outro_mix_bars: mir.outro_mix_bars,
            phrases,
        }
    }
}

/// Ranked default recipe candidate returned by [`propose_default_recipes`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedRecipeProposal {
    /// Proposed input recipe.
    pub recipe: TransitionRecipe,
    /// Compiled automation ramps ready for auditioning or linting.
    pub compiled: CompiledTransition,
    /// Underlying dual-mode BPM + Key Lock evaluation.
    pub compat: DualModeEval,
    /// Deterministic ranking score in `[0.0, 1.0]`.
    pub rank_score: f32,
    /// Short DJ-friendly preset label (e.g., `"Vocal Mid-Scoop Blend"`).
    pub label: String,
    /// One-sentence musical rationale explaining why this recipe fits the pair.
    pub rationale: String,
}

/// Proposes 2–3 contrasting, ranked default transition recipes for transitioning from `from` to
/// `to` at `target_bpm` under `style`.
///
/// Always returns distinct archetypes tailored to the active [`StyleProfile`]'s `allowed_modes`,
/// `preferred_archetypes`, phrase length, vocal density, outro headroom, and tempo delta.
///
/// # Errors
/// Returns [`PlannerError::InvalidBpm`] if `target_bpm` or track BPMs are non-positive/non-finite,
/// or [`PlannerError::InvalidRecipe`] if compilation fails.
#[allow(clippy::too_many_lines)]
pub fn propose_default_recipes(
    from: &RecipeTrackContext<'_>,
    to: &RecipeTrackContext<'_>,
    target_bpm: f32,
    style: &StyleProfile,
) -> Result<Vec<RankedRecipeProposal>> {
    validate_bpm(from.compat.bpm, "outgoing track BPM")?;
    validate_bpm(to.compat.bpm, "incoming track BPM")?;
    validate_bpm(target_bpm, "target BPM")?;

    let target_energy = opendj_core::energy_100_to_1_10(to.compat.energy_overall);
    let compat = evaluate_dual_mode(
        &from.compat,
        from.compat.bpm,
        from.compat.key,
        &to.compat,
        target_bpm,
        target_energy,
        &style.compatibility,
        &style.genre.allowed_modes,
    );

    let default_overlap_bars = u16::from(style.genre.default_overlap_bars).max(1);
    let phrase_unit = u32::from(style.genre.phrase_unit_bars).max(1);
    let outgoing_start_bar = snap_bar(from.outro_mix_start_bar, phrase_unit);
    let incoming_start_bar = snap_bar(to.intro_mix_start_bar, phrase_unit);

    let vocal_risk =
        from.compat.vocal_class == VocalClass::Lead || to.compat.vocal_class == VocalClass::Lead;
    let short_outro = from.outro_mix_bars > 0 && from.outro_mix_bars < default_overlap_bars;
    let needs_glide = style.compatibility.tempo_policy.allow_bpm_glide
        && (target_bpm - from.compat.bpm).abs() >= 1.5
        && style
            .genre
            .allowed_modes
            .contains(&TransitionMode::TempoGlide);
    let is_tempo_reset = style
        .compatibility
        .tempo_policy
        .is_tempo_reset_mode(compat.best.transition_mode);

    let mut chosen: Vec<ProposalCandidate> = Vec::new();

    // 1. Primary context-matched archetype
    if is_tempo_reset {
        push_unique_proposal(
            &mut chosen,
            TransitionArchetype::BreakdownCut,
            compat.best.transition_mode,
            0.12,
            "Breakdown Tempo Reset",
            format!(
                "Clean {} phrase reset bridging {:.1} → {:.1} BPM without harsh stretch.",
                compat.best.transition_mode, from.compat.bpm, to.compat.bpm
            ),
        );
    } else if style.genre.preferred_archetypes.first().copied()
        == Some(TransitionArchetype::DoubleDrop)
        && style
            .genre
            .allowed_modes
            .contains(&TransitionMode::DoubleDrop)
    {
        push_unique_proposal(
            &mut chosen,
            TransitionArchetype::DoubleDrop,
            TransitionMode::DoubleDrop,
            0.12,
            "Double-Drop Sub Switch",
            "Aligns both drops on Bar 1 with an instant low-band handoff to prevent sub clash."
                .to_owned(),
        );
    } else if style.genre.preferred_archetypes.first().copied()
        == Some(TransitionArchetype::QuickCut)
        && style
            .genre
            .allowed_modes
            .contains(&TransitionMode::QuickPhraseCut)
    {
        push_unique_proposal(
            &mut chosen,
            TransitionArchetype::QuickCut,
            TransitionMode::QuickPhraseCut,
            0.11,
            "4-Bar Quick Phrase Cut",
            "Crisp phrase-snapped quick mix tailored to tight turnarounds and vocal clarity."
                .to_owned(),
        );
    } else if vocal_risk {
        push_unique_proposal(
            &mut chosen,
            TransitionArchetype::VocalMidScoop,
            TransitionMode::BeatmatchedBlend,
            0.12,
            "Vocal Mid-Scoop Blend",
            "Carves -12 dB mid-band pocket on incoming lead vocals before the midpoint handoff."
                .to_owned(),
        );
    } else if needs_glide {
        push_unique_proposal(
            &mut chosen,
            TransitionArchetype::TempoGlideBlend,
            TransitionMode::TempoGlide,
            0.11,
            "Phase-Synced Tempo Glide",
            format!(
                "Smoothly glides BPM from {:.1} to {:.1} over the phrase overlap with a clean bass swap.",
                from.compat.bpm, target_bpm
            ),
        );
    } else {
        push_unique_proposal(
            &mut chosen,
            TransitionArchetype::BassSwap,
            TransitionMode::BeatmatchedBlend,
            0.10,
            "Classic Phrase Bass Swap",
            "Phrase-aligned equal-power blend with zero dual sub-bass overlap at the midpoint."
                .to_owned(),
        );
    }

    // 2. Second contrasting archetype (Outro Loop / Filter Washout / Tempo Glide)
    if (short_outro
        || style
            .genre
            .allowed_modes
            .contains(&TransitionMode::LoopBridge))
        && !is_tempo_reset
    {
        push_unique_proposal(
            &mut chosen,
            TransitionArchetype::OutroActiveLoop,
            TransitionMode::LoopBridge,
            if short_outro { 0.10 } else { 0.07 },
            "Outro Active Loop Bridge",
            "Locks a clean outgoing outro loop so the incoming groove can build without tail overrun."
                .to_owned(),
        );
    }

    // 3. Third contrasting archetype driven by profile preferences
    for &pref in &style.genre.preferred_archetypes {
        if chosen.len() >= 3 {
            break;
        }
        let mode = resolve_mode_for_archetype(
            pref,
            &style.genre.allowed_modes,
            compat.best.transition_mode,
        );
        let (label, why) = describe_archetype(pref);
        push_unique_proposal(&mut chosen, pref, mode, 0.05, label, why.to_owned());
    }

    // Guarantee at least 2 contrasting options even for minimal custom profiles.
    for fallback in [
        TransitionArchetype::HpfWashout,
        TransitionArchetype::LpfReveal,
        TransitionArchetype::BassSwap,
        TransitionArchetype::BreakdownCut,
    ] {
        if chosen.len() >= 3 {
            break;
        }
        let mode = resolve_mode_for_archetype(
            fallback,
            &style.genre.allowed_modes,
            compat.best.transition_mode,
        );
        let (label, why) = describe_archetype(fallback);
        push_unique_proposal(&mut chosen, fallback, mode, 0.02, label, why.to_owned());
    }

    let mut proposals = Vec::with_capacity(chosen.len());
    for (archetype, mode, bonus, label, rationale) in chosen.into_iter().take(3) {
        let overlap_bars = match archetype {
            TransitionArchetype::BreakdownCut => (default_overlap_bars / 4).clamp(1, 4),
            TransitionArchetype::QuickCut => default_overlap_bars.clamp(2, 8),
            TransitionArchetype::DropSwap => default_overlap_bars.clamp(4, 16),
            _ => default_overlap_bars,
        };
        let bpm_glide = if archetype == TransitionArchetype::TempoGlideBlend {
            let glide_beats = u16::try_from((u32::from(overlap_bars) * 4).min(u32::from(u16::MAX)))
                .unwrap_or(u16::MAX);
            Some(BpmGlideSpec {
                start_rel_beat: 0,
                duration_beats: glide_beats.max(4),
                from_bpm: from.compat.bpm,
                to_bpm: target_bpm,
                curve: RampCurve::SCurve,
            })
        } else {
            None
        };
        let outro_loop = if archetype == TransitionArchetype::OutroActiveLoop {
            let loop_beats: u16 = if from.outro_mix_bars > 0 && from.outro_mix_bars < 4 {
                from.outro_mix_bars.saturating_mul(4).max(4)
            } else {
                16
            };
            Some(OutroLoopSpec {
                outgoing_start_beat: outgoing_start_bar.saturating_mul(4),
                length_beats: loop_beats,
                exit_at_rel_beat: u32::from(overlap_bars) * 4,
                bake_as_active_loop: true,
            })
        } else {
            None
        };

        let recipe = TransitionRecipe {
            archetype,
            mode,
            overlap_bars,
            outgoing_start_bar,
            incoming_start_bar,
            swap_at_bar: None,
            outro_loop,
            bpm_glide,
            bar_overrides: Vec::new(),
        };
        let compiled = compile_transition_recipe(&recipe)?;
        let rank_score = (compat.best.total_score + bonus).clamp(0.0, 1.0);
        proposals.push(RankedRecipeProposal {
            recipe,
            compiled,
            compat: compat.clone(),
            rank_score,
            label: label.to_owned(),
            rationale,
        });
    }

    proposals.sort_by(|a, b| {
        b.rank_score
            .total_cmp(&a.rank_score)
            .then_with(|| a.recipe.archetype.as_str().cmp(b.recipe.archetype.as_str()))
    });

    debug!(
        style = %style.id,
        target_bpm,
        proposal_count = proposals.len(),
        top_archetype = ?proposals.first().map(|p| p.recipe.archetype),
        "proposed default transition recipes"
    );

    Ok(proposals)
}

type ProposalCandidate = (
    TransitionArchetype,
    TransitionMode,
    f32,
    &'static str,
    String,
);

fn push_unique_proposal(
    chosen: &mut Vec<ProposalCandidate>,
    arch: TransitionArchetype,
    mode: TransitionMode,
    bonus: f32,
    label: &'static str,
    why: String,
) {
    if !chosen.iter().any(|(a, _, _, _, _)| *a == arch) {
        chosen.push((arch, mode, bonus, label, why));
    }
}

fn validate_bpm(bpm: f32, label: &str) -> Result<()> {
    if !bpm.is_finite() || bpm <= 0.0 {
        return Err(PlannerError::InvalidBpm {
            bpm,
            reason: format!("{label} must be finite and > 0"),
        });
    }
    Ok(())
}

fn snap_bar(bar: u32, phrase_unit: u32) -> u32 {
    if phrase_unit <= 1 {
        return bar;
    }
    (bar / phrase_unit) * phrase_unit
}

fn resolve_mode_for_archetype(
    archetype: TransitionArchetype,
    allowed_modes: &[TransitionMode],
    fallback_mode: TransitionMode,
) -> TransitionMode {
    let preferred = archetype.default_mode();
    if allowed_modes.contains(&preferred) {
        preferred
    } else if allowed_modes.contains(&fallback_mode) {
        fallback_mode
    } else {
        allowed_modes.first().copied().unwrap_or(preferred)
    }
}

const fn describe_archetype(archetype: TransitionArchetype) -> (&'static str, &'static str) {
    match archetype {
        TransitionArchetype::BassSwap => (
            "Classic Phrase Bass Swap",
            "Phrase-aligned equal-power blend swapping low bands cleanly at the midpoint.",
        ),
        TransitionArchetype::VocalMidScoop => (
            "Vocal Mid-Scoop Blend",
            "Attenuates incoming mid frequencies while outgoing vocals resolve before handoff.",
        ),
        TransitionArchetype::OutroActiveLoop => (
            "Outro Active Loop Bridge",
            "Engages a 16-beat outro active loop to extend mix-out headroom.",
        ),
        TransitionArchetype::HpfWashout => (
            "HPF Filter Washout",
            "Sweeps outgoing high-pass filter upward to clear low-end energy before fading out.",
        ),
        TransitionArchetype::LpfReveal => (
            "LPF Filter Reveal",
            "Opens incoming low-pass filter smoothly into the midpoint bass swap.",
        ),
        TransitionArchetype::DropSwap => (
            "Build-to-Drop Swap",
            "Builds incoming tension with killed bass and cuts cleanly on the drop downbeat.",
        ),
        TransitionArchetype::TempoGlideBlend => (
            "Phase-Synced Tempo Glide",
            "Gradually glides tempo across the overlap while swapping lows at the midpoint.",
        ),
        TransitionArchetype::BreakdownCut => (
            "Breakdown Phrase Cut",
            "Hard-cuts on a clean phrase boundary to preserve breakdown impact or reset tempo.",
        ),
        TransitionArchetype::DoubleDrop => (
            "Double-Drop Sub Switch",
            "Aligns dual drops on Bar 1 with an instantaneous sub-bass swap.",
        ),
        TransitionArchetype::QuickCut => (
            "Quick Phrase Cut",
            "Short high-energy phrase cut minimizing overlap for fast-paced styles.",
        ),
        TransitionArchetype::Custom => (
            "Custom Automation Recipe",
            "Neutral baseline configured for user or agent bar-exact overrides.",
        ),
    }
}

#[allow(clippy::too_many_lines)]
fn build_archetype_ramps(
    archetype: TransitionArchetype,
    overlap_beats: u32,
    swap_rel_beat: u32,
    bpm_glide: Option<&BpmGlideSpec>,
) -> Vec<TransitionRamp> {
    let mut ramps = Vec::new();
    let fade_in_beats = clamp_u16((overlap_beats / 4).clamp(1, 16));
    let fade_out_start = swap_rel_beat;
    let fade_out_beats = clamp_u16(overlap_beats.saturating_sub(fade_out_start).max(1));
    let swap_dur: u16 = if overlap_beats >= 16 { 2 } else { 1 };
    let out_low_start = swap_rel_beat.saturating_sub(u32::from(swap_dur));

    match archetype {
        TransitionArchetype::BassSwap | TransitionArchetype::OutroActiveLoop => {
            // Incoming enters cleanly with Low EQ killed until swap_rel_beat.
            ramps.push(hold_eq_kill(
                TransitionDeck::Incoming,
                DeckAutomationParam::EqLow,
                0,
            ));
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::Fader,
                start_rel_beat: 0,
                duration_beats: fade_in_beats,
                from_value: 0.0,
                to_value: 1.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
            // Outgoing kills low right before swap; incoming opens low on swap_rel_beat.
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: out_low_start,
                duration_beats: swap_dur,
                from_value: 0.0,
                to_value: FULL_KILL_DB,
                kill_start: false,
                kill_end: true,
                curve: RampCurve::EaseOut,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: swap_rel_beat,
                duration_beats: swap_dur,
                from_value: FULL_KILL_DB,
                to_value: 0.0,
                kill_start: true,
                kill_end: false,
                curve: RampCurve::ExponentialDb,
            });
            // Outgoing fader smoothly exits across the second half.
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::Fader,
                start_rel_beat: fade_out_start,
                duration_beats: fade_out_beats,
                from_value: 1.0,
                to_value: 0.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
        }
        TransitionArchetype::VocalMidScoop => {
            // Start with incoming low killed and incoming mid scooped (-12 dB) to prevent vocal clash.
            ramps.push(hold_eq_kill(
                TransitionDeck::Incoming,
                DeckAutomationParam::EqLow,
                0,
            ));
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::EqMid,
                start_rel_beat: 0,
                duration_beats: 0,
                from_value: -12.0,
                to_value: -12.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::StepAtEnd,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::Fader,
                start_rel_beat: 0,
                duration_beats: fade_in_beats,
                from_value: 0.0,
                to_value: 1.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
            // Swap lows and swap mid vocal pocket simultaneously around swap_rel_beat.
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: out_low_start,
                duration_beats: swap_dur,
                from_value: 0.0,
                to_value: FULL_KILL_DB,
                kill_start: false,
                kill_end: true,
                curve: RampCurve::EaseOut,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::EqMid,
                start_rel_beat: out_low_start,
                duration_beats: swap_dur,
                from_value: 0.0,
                to_value: -12.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EaseOut,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: swap_rel_beat,
                duration_beats: swap_dur,
                from_value: FULL_KILL_DB,
                to_value: 0.0,
                kill_start: true,
                kill_end: false,
                curve: RampCurve::ExponentialDb,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::EqMid,
                start_rel_beat: swap_rel_beat,
                duration_beats: swap_dur,
                from_value: -12.0,
                to_value: 0.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::Linear,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::Fader,
                start_rel_beat: fade_out_start,
                duration_beats: fade_out_beats,
                from_value: 1.0,
                to_value: 0.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
        }
        TransitionArchetype::HpfWashout => {
            ramps.push(hold_eq_kill(
                TransitionDeck::Incoming,
                DeckAutomationParam::EqLow,
                0,
            ));
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::Fader,
                start_rel_beat: 0,
                duration_beats: fade_in_beats,
                from_value: 0.0,
                to_value: 1.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
            // Outgoing HPF sweeps smoothly up to +0.65 clearing sub-bass by swap_rel_beat.
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::Filter,
                start_rel_beat: 0,
                duration_beats: clamp_u16(swap_rel_beat.max(1)),
                from_value: 0.0,
                to_value: 0.65,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::SCurve,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: out_low_start,
                duration_beats: swap_dur,
                from_value: 0.0,
                to_value: FULL_KILL_DB,
                kill_start: false,
                kill_end: true,
                curve: RampCurve::EaseOut,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: swap_rel_beat,
                duration_beats: swap_dur,
                from_value: FULL_KILL_DB,
                to_value: 0.0,
                kill_start: true,
                kill_end: false,
                curve: RampCurve::ExponentialDb,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::Fader,
                start_rel_beat: fade_out_start,
                duration_beats: fade_out_beats,
                from_value: 1.0,
                to_value: 0.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
        }
        TransitionArchetype::LpfReveal => {
            ramps.push(hold_eq_kill(
                TransitionDeck::Incoming,
                DeckAutomationParam::EqLow,
                0,
            ));
            // Incoming enters dark (-0.75 LPF) and opens cleanly to 0.0 bypass at swap_rel_beat.
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::Filter,
                start_rel_beat: 0,
                duration_beats: clamp_u16(swap_rel_beat.max(1)),
                from_value: -0.75,
                to_value: 0.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::SCurve,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::Fader,
                start_rel_beat: 0,
                duration_beats: fade_in_beats,
                from_value: 0.0,
                to_value: 1.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: out_low_start,
                duration_beats: swap_dur,
                from_value: 0.0,
                to_value: FULL_KILL_DB,
                kill_start: false,
                kill_end: true,
                curve: RampCurve::EaseOut,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: swap_rel_beat,
                duration_beats: swap_dur,
                from_value: FULL_KILL_DB,
                to_value: 0.0,
                kill_start: true,
                kill_end: false,
                curve: RampCurve::ExponentialDb,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::Fader,
                start_rel_beat: fade_out_start,
                duration_beats: fade_out_beats,
                from_value: 1.0,
                to_value: 0.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
        }
        TransitionArchetype::DropSwap => {
            ramps.push(hold_eq_kill(
                TransitionDeck::Incoming,
                DeckAutomationParam::EqLow,
                0,
            ));
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::Fader,
                start_rel_beat: 0,
                duration_beats: clamp_u16(swap_rel_beat.max(1)),
                from_value: 0.0,
                to_value: 1.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EaseIn,
            });
            // Atomic drop-bar cut: outgoing drops to 0.0 and kills low while incoming restores low.
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: swap_rel_beat,
                duration_beats: 0,
                from_value: 0.0,
                to_value: FULL_KILL_DB,
                kill_start: false,
                kill_end: true,
                curve: RampCurve::StepAtEnd,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::Fader,
                start_rel_beat: swap_rel_beat,
                duration_beats: 0,
                from_value: 1.0,
                to_value: 0.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::StepAtEnd,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: swap_rel_beat,
                duration_beats: 0,
                from_value: FULL_KILL_DB,
                to_value: 0.0,
                kill_start: true,
                kill_end: false,
                curve: RampCurve::StepAtEnd,
            });
        }
        TransitionArchetype::TempoGlideBlend => {
            // Bass swap backbone plus phase-synced pitch_ratio ramps across both decks.
            ramps.extend(build_archetype_ramps(
                TransitionArchetype::BassSwap,
                overlap_beats,
                swap_rel_beat,
                None,
            ));
            if let Some(glide) = bpm_glide {
                append_bpm_glide_ramps(&mut ramps, glide);
            } else {
                let default_glide = BpmGlideSpec {
                    start_rel_beat: 0,
                    duration_beats: clamp_u16(overlap_beats),
                    from_bpm: 124.0,
                    to_bpm: 126.0,
                    curve: RampCurve::SCurve,
                };
                append_bpm_glide_ramps(&mut ramps, &default_glide);
            }
        }
        TransitionArchetype::BreakdownCut | TransitionArchetype::QuickCut => {
            // Instantaneous phrase-boundary cut with zero dual bass or vocal overlap.
            let cut_beat = if archetype == TransitionArchetype::BreakdownCut {
                swap_rel_beat
            } else {
                swap_rel_beat.min(overlap_beats)
            };
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: cut_beat,
                duration_beats: 0,
                from_value: 0.0,
                to_value: FULL_KILL_DB,
                kill_start: false,
                kill_end: true,
                curve: RampCurve::StepAtEnd,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::Fader,
                start_rel_beat: cut_beat,
                duration_beats: 0,
                from_value: 1.0,
                to_value: 0.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::StepAtEnd,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::Fader,
                start_rel_beat: cut_beat,
                duration_beats: 0,
                from_value: 0.0,
                to_value: 1.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::StepAtEnd,
            });
        }
        TransitionArchetype::DoubleDrop => {
            // Dual-drop build: incoming enters full fader with low killed, then instantaneous
            // sub-bass switch on swap_rel_beat (0 beats of dual sub-bass), outgoing tails out late.
            ramps.push(hold_eq_kill(
                TransitionDeck::Incoming,
                DeckAutomationParam::EqLow,
                0,
            ));
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::Fader,
                start_rel_beat: 0,
                duration_beats: fade_in_beats,
                from_value: 0.0,
                to_value: 1.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: swap_rel_beat,
                duration_beats: 0,
                from_value: 0.0,
                to_value: FULL_KILL_DB,
                kill_start: false,
                kill_end: true,
                curve: RampCurve::StepAtEnd,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::EqLow,
                start_rel_beat: swap_rel_beat,
                duration_beats: 0,
                from_value: FULL_KILL_DB,
                to_value: 0.0,
                kill_start: true,
                kill_end: false,
                curve: RampCurve::StepAtEnd,
            });
            let tail_start =
                swap_rel_beat.saturating_add(overlap_beats.saturating_sub(swap_rel_beat) / 2);
            let tail_dur = clamp_u16(overlap_beats.saturating_sub(tail_start).max(1));
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::Fader,
                start_rel_beat: tail_start,
                duration_beats: tail_dur,
                from_value: 1.0,
                to_value: 0.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
        }
        TransitionArchetype::Custom => {
            // Minimal neutral fader crossfade leaving EQ/filter untouched for explicit overrides.
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::Fader,
                start_rel_beat: 0,
                duration_beats: clamp_u16(overlap_beats),
                from_value: 0.0,
                to_value: 1.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
            ramps.push(TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::Fader,
                start_rel_beat: 0,
                duration_beats: clamp_u16(overlap_beats),
                from_value: 1.0,
                to_value: 0.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EqualPower,
            });
        }
    }

    sort_ramps(&mut ramps);
    ramps
}

fn hold_eq_kill(
    deck: TransitionDeck,
    param: DeckAutomationParam,
    start_rel_beat: u32,
) -> TransitionRamp {
    TransitionRamp {
        deck,
        param,
        start_rel_beat,
        duration_beats: 0,
        from_value: FULL_KILL_DB,
        to_value: FULL_KILL_DB,
        kill_start: true,
        kill_end: true,
        curve: RampCurve::StepAtEnd,
    }
}

fn append_bpm_glide_ramps(ramps: &mut Vec<TransitionRamp>, glide: &BpmGlideSpec) {
    let ratio = (glide.to_bpm / glide.from_bpm).clamp(0.25, 4.0);
    for deck in [TransitionDeck::Outgoing, TransitionDeck::Incoming] {
        ramps.push(TransitionRamp {
            deck,
            param: DeckAutomationParam::PitchRatio,
            start_rel_beat: glide.start_rel_beat,
            duration_beats: glide.duration_beats,
            from_value: 1.0,
            to_value: ratio,
            kill_start: false,
            kill_end: false,
            curve: glide.curve,
        });
    }
}

fn merge_overrides(
    baseline: &[TransitionRamp],
    overrides: &[BarExactOverride],
) -> Vec<TransitionRamp> {
    if overrides.is_empty() {
        return baseline.to_vec();
    }

    let mut merged = Vec::with_capacity(baseline.len() + overrides.len());
    for base in baseline {
        let mut suppressed = false;
        let mut trimmed = base.clone();

        for ov in overrides {
            if ov.ramp.deck != trimmed.deck || ov.ramp.param != trimmed.param {
                continue;
            }
            let ov_start = ov.ramp.start_rel_beat;
            let ov_end = ov.ramp.end_rel_beat();
            let base_start = trimmed.start_rel_beat;
            let base_end = trimmed.end_rel_beat();

            // Override fully covers or starts at/before this baseline ramp's start within its span.
            if ov_start <= base_start && (ov_end >= base_end || ov_start == base_start) {
                suppressed = true;
                break;
            }

            // Override begins inside the baseline ramp: truncate baseline cleanly at ov_start.
            if ov_start > base_start
                && ov_start < base_end
                && let Some((mid_val, mid_kill)) = trimmed.eval_at_beat(ov_start)
            {
                trimmed.duration_beats = clamp_u16(ov_start - base_start);
                trimmed.to_value = mid_val;
                trimmed.kill_end = mid_kill;
            }
        }

        if !suppressed {
            merged.push(trimmed);
        }
    }

    for ov in overrides {
        merged.push(ov.ramp.clone());
    }

    sort_ramps(&mut merged);
    merged
}

fn sort_ramps(ramps: &mut [TransitionRamp]) {
    ramps.sort_by(|a, b| {
        a.start_rel_beat
            .cmp(&b.start_rel_beat)
            .then_with(|| a.deck.cmp(&b.deck))
            .then_with(|| a.param.as_str().cmp(b.param.as_str()))
            .then_with(|| a.duration_beats.cmp(&b.duration_beats))
    });
}

fn clamp_u16(v: u32) -> u16 {
    u16::try_from(v).unwrap_or(u16::MAX)
}
