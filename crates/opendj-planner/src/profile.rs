//! Genre-extensible [`StyleProfile`], [`TransitionMode`], [`TransitionArchetype`],
//! [`CompatibilityPolicy`], and [`LintProfile`] configuration contracts.
//!
//! All genre behavior (House, Tech House, Progressive, Open-Format, Hip-Hop, Drum & Bass, and
//! future custom styles) is expressed purely as data so zero genre-specific branches exist inside
//! compatibility scoring, recipe compilation, or transition linting.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{PlannerError, Result};

/// High-level mechanical transition strategy supported by the planner.
///
/// Phase 1 actively compiles and lints [`Self::BeatmatchedBlend`], [`Self::TempoGlide`],
/// [`Self::LoopBridge`], and [`Self::BreakdownHardCut`]. Phase 2+ modes are modeled directly
/// here so non-House profiles and future solvers plug in without breaking schema contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionMode {
    /// Multi-bar locked-BPM beatmatched phrase overlap (Phase 1 active).
    BeatmatchedBlend,
    /// Beatmatched overlap paired with a phase-synced `pitch_ratio` BPM glide ramp (Phase 1 active).
    TempoGlide,
    /// Active loop on the outgoing outro holding a groove bed under the incoming intro (Phase 1 active).
    LoopBridge,
    /// Phrase-boundary cut or drop swap with optional tempo reset (Phase 1 active).
    BreakdownHardCut,
    /// 2:1 or 1:2 tempo grid alignment keeping platter speed near `1.0x` (Phase 2+ pluggable).
    HalfDoubleTime,
    /// Simultaneous dual-drop alignment on Beat 1 (Phase 2+ pluggable, e.g., `DnB` / Bass).
    DoubleDrop,
    /// FX tail-out tempo or genre reset (Phase 2+ pluggable, e.g., Open-Format / Hip-Hop).
    EchoOutCut,
    /// Vinyl spinback tempo or genre reset (Phase 2+ pluggable).
    BackspinCut,
    /// Short 4–8 bar quick-mix phrase cut-in (Phase 2+ pluggable).
    QuickPhraseCut,
    /// Tempo-decoupled vocal or acapella wordplay hook cut (Phase 2+ pluggable).
    WordplayBridge,
}

impl TransitionMode {
    /// All canonical transition modes in declaration order.
    pub const ALL: [Self; 10] = [
        Self::BeatmatchedBlend,
        Self::TempoGlide,
        Self::LoopBridge,
        Self::BreakdownHardCut,
        Self::HalfDoubleTime,
        Self::DoubleDrop,
        Self::EchoOutCut,
        Self::BackspinCut,
        Self::QuickPhraseCut,
        Self::WordplayBridge,
    ];

    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BeatmatchedBlend => "beatmatched_blend",
            Self::TempoGlide => "tempo_glide",
            Self::LoopBridge => "loop_bridge",
            Self::BreakdownHardCut => "breakdown_hard_cut",
            Self::HalfDoubleTime => "half_double_time",
            Self::DoubleDrop => "double_drop",
            Self::EchoOutCut => "echo_out_cut",
            Self::BackspinCut => "backspin_cut",
            Self::QuickPhraseCut => "quick_phrase_cut",
            Self::WordplayBridge => "wordplay_bridge",
        }
    }

    /// Returns `true` if this mode is one of the four Phase-1 active modes.
    #[must_use]
    pub const fn is_phase1_active(self) -> bool {
        matches!(
            self,
            Self::BeatmatchedBlend | Self::TempoGlide | Self::LoopBridge | Self::BreakdownHardCut
        )
    }

    /// Returns `true` if this mode requires beatmatched grid overlap between outgoing and incoming decks.
    #[must_use]
    pub const fn requires_beatmatch(self) -> bool {
        matches!(
            self,
            Self::BeatmatchedBlend
                | Self::TempoGlide
                | Self::LoopBridge
                | Self::HalfDoubleTime
                | Self::DoubleDrop
                | Self::QuickPhraseCut
        )
    }
}

impl fmt::Display for TransitionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TransitionMode {
    type Err = PlannerError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "beatmatched_blend" => Ok(Self::BeatmatchedBlend),
            "tempo_glide" => Ok(Self::TempoGlide),
            "loop_bridge" => Ok(Self::LoopBridge),
            "breakdown_hard_cut" => Ok(Self::BreakdownHardCut),
            "half_double_time" => Ok(Self::HalfDoubleTime),
            "double_drop" => Ok(Self::DoubleDrop),
            "echo_out_cut" => Ok(Self::EchoOutCut),
            "backspin_cut" => Ok(Self::BackspinCut),
            "quick_phrase_cut" => Ok(Self::QuickPhraseCut),
            "wordplay_bridge" => Ok(Self::WordplayBridge),
            _ => Err(PlannerError::InvalidEnumValue {
                kind: "TransitionMode",
                value: s.to_owned(),
            }),
        }
    }
}

/// Canonical 11-variant DJ transition recipe archetype shared across planner, desktop UI, and voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionArchetype {
    /// Classic phrase-aligned low-band isolator swap with equal-power channel faders.
    BassSwap,
    /// Mid-band scoop on the incoming or outgoing channel to prevent vocal masking.
    VocalMidScoop,
    /// Active loop on the outgoing outro supporting a longer incoming mix-in.
    OutroActiveLoop,
    /// High-pass filter washout clearing outgoing low/mid energy before cut-out.
    #[serde(rename = "hpf_washout")]
    HpfWashout,
    /// Low-pass filter reveal opening the incoming track into the drop/midpoint.
    #[serde(rename = "lpf_reveal")]
    LpfReveal,
    /// Tight build-to-drop atomic cut into the incoming track's drop downbeat.
    DropSwap,
    /// Beatmatched overlap combined with a smooth phase-synced BPM glide ramp.
    TempoGlideBlend,
    /// Clean phrase-boundary hard cut on a breakdown or beatless reset.
    BreakdownCut,
    /// Simultaneous dual-drop alignment with strict sub-bass handoff.
    DoubleDrop,
    /// Crisp short-window (4-bar) quick-mix phrase cut.
    QuickCut,
    /// User-authored or override-driven custom automation recipe.
    Custom,
}

impl TransitionArchetype {
    /// All 11 canonical transition archetypes in declaration order.
    pub const ALL: [Self; 11] = [
        Self::BassSwap,
        Self::VocalMidScoop,
        Self::OutroActiveLoop,
        Self::HpfWashout,
        Self::LpfReveal,
        Self::DropSwap,
        Self::TempoGlideBlend,
        Self::BreakdownCut,
        Self::DoubleDrop,
        Self::QuickCut,
        Self::Custom,
    ];

    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BassSwap => "bass_swap",
            Self::VocalMidScoop => "vocal_mid_scoop",
            Self::OutroActiveLoop => "outro_active_loop",
            Self::HpfWashout => "hpf_washout",
            Self::LpfReveal => "lpf_reveal",
            Self::DropSwap => "drop_swap",
            Self::TempoGlideBlend => "tempo_glide_blend",
            Self::BreakdownCut => "breakdown_cut",
            Self::DoubleDrop => "double_drop",
            Self::QuickCut => "quick_cut",
            Self::Custom => "custom",
        }
    }

    /// Returns the default [`TransitionMode`] associated with this archetype.
    #[must_use]
    pub const fn default_mode(self) -> TransitionMode {
        match self {
            Self::BassSwap
            | Self::VocalMidScoop
            | Self::HpfWashout
            | Self::LpfReveal
            | Self::Custom => TransitionMode::BeatmatchedBlend,
            Self::OutroActiveLoop => TransitionMode::LoopBridge,
            Self::DropSwap | Self::BreakdownCut => TransitionMode::BreakdownHardCut,
            Self::TempoGlideBlend => TransitionMode::TempoGlide,
            Self::DoubleDrop => TransitionMode::DoubleDrop,
            Self::QuickCut => TransitionMode::QuickPhraseCut,
        }
    }
}

impl fmt::Display for TransitionArchetype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TransitionArchetype {
    type Err = PlannerError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "bass_swap" => Ok(Self::BassSwap),
            "vocal_mid_scoop" => Ok(Self::VocalMidScoop),
            "outro_active_loop" => Ok(Self::OutroActiveLoop),
            "hpf_washout" => Ok(Self::HpfWashout),
            "lpf_reveal" => Ok(Self::LpfReveal),
            "drop_swap" => Ok(Self::DropSwap),
            "tempo_glide_blend" => Ok(Self::TempoGlideBlend),
            "breakdown_cut" => Ok(Self::BreakdownCut),
            "double_drop" => Ok(Self::DoubleDrop),
            "quick_cut" => Ok(Self::QuickCut),
            "custom" => Ok(Self::Custom),
            _ => Err(PlannerError::InvalidEnumValue {
                kind: "TransitionArchetype",
                value: s.to_owned(),
            }),
        }
    }
}

/// Macro energy contour shape for a full DJ set arc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArcShape {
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

impl ArcShape {
    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RollingWaves => "rolling_waves",
            Self::FrontLoadedPlateau => "front_loaded_plateau",
            Self::SlowBuildPeak => "slow_build_peak",
            Self::RollerPlateau => "roller_plateau",
            Self::GenreJourney => "genre_journey",
        }
    }
}

impl fmt::Display for ArcShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Beatgrid stability policy governing whether dynamic/drifting tempos are acceptable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BeatGridPolicy {
    /// Require a constant-BPM beatgrid (quantized electronic music).
    RequireConstantGrid,
    /// Allow dynamic beatgrids whose drift stays within `max_drift_bpm`.
    AllowDynamicGrid {
        /// Maximum acceptable tempo drift across a track in BPM.
        max_drift_bpm: f32,
    },
    /// Do not enforce beatgrid stability constraints (ambient / beatless / acapella cuts).
    IgnoreGrid,
}

/// Tempo matching, Key Lock OFF repitch snapping, half/double-time, and reset rules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TempoJumpPolicy {
    /// Maximum relative tempo stretch allowed under Key Lock ON (e.g., `0.065` for `±6.5%`).
    pub max_beatmatch_pct: f32,
    /// Whether Key Lock OFF semitone-snapped repitching is evaluated alongside Key Lock ON.
    pub allow_key_lock_off_snap: bool,
    /// Maximum relative tempo delta allowed under Key Lock OFF (e.g., `0.075` for `±1` semitone).
    pub max_key_lock_off_pct: f32,
    /// Maximum integer semitone shift permitted under Key Lock OFF (default `1`, `2` instrumental-only).
    pub max_key_lock_off_semitones: u8,
    /// Maximum residual detune in cents from an equal-temperament semitone (`<= 25.0¢` in-tune).
    pub max_cents_off_semitone: f32,
    /// Enables `0.5x` and `2.0x` tempo grid alignment (`B_ref = B_0 * m`).
    pub allow_half_double_time: bool,
    /// Enables beatmatched `pitch_ratio` BPM glide transitions.
    pub allow_bpm_glide: bool,
    /// Maximum BPM change allowed over a 16-bar glide window.
    pub max_glide_bpm_per_16_bars: f32,
    /// Non-beatmatched modes allowed to reset BPM arbitrarily across transitions.
    pub tempo_reset_modes: Vec<TransitionMode>,
}

impl TempoJumpPolicy {
    /// Returns `true` if `mode` is permitted to perform an arbitrary BPM reset.
    #[must_use]
    pub fn is_tempo_reset_mode(&self, mode: TransitionMode) -> bool {
        self.tempo_reset_modes.contains(&mode)
    }
}

/// Weighting and constraints for pairwise dual-mode transition compatibility scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompatibilityPolicy {
    /// Weight for tempo stretch / detune cleanliness.
    pub w_tempo: f32,
    /// Weight for harmonic Camelot compatibility.
    pub w_harmonic: f32,
    /// Weight for Stage-2 asymmetric outro→intro CLAP vibe similarity (auto-renormalized when absent).
    pub w_vibe_embedding: f32,
    /// Weight for target energy contour alignment.
    pub w_energy_match: f32,
    /// Weight for vocal collision safety.
    pub w_vocal_safety: f32,
    /// Weight for groove swing compatibility.
    pub w_groove_swing: f32,
    /// Weight for functional role progression flow.
    pub w_role_flow: f32,
    /// Strictness factor (`0.0..=1.0`) scaling harmonic clash penalties.
    pub harmonic_strictness: f32,
    /// Whether percussion-only/atonal mix windows (`tonal_strength_x1000 < 300`) are exempt from key clashes.
    pub allow_atonal_cross_key: bool,
    /// Bonus applied to clean Key Lock OFF snaps (`|detune_cents| <= 15¢`) to reward zero-smear audio.
    pub key_lock_off_clean_bonus: f32,
    /// Maximum acceptable groove swing delta (e.g., `0.07` between straight `0.50` and swung `0.57`).
    pub max_swing_delta: f32,
    /// Whether overlapping lead vocals are tolerated with a penalty (`true`) or scored zero (`false`).
    pub allow_vocal_overlap: bool,
    /// Nested tempo and pitch-mode policy.
    pub tempo_policy: TempoJumpPolicy,
}

/// Severity level emitted by a transition lint rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LintSeverity {
    /// Rule disabled for this profile.
    Off,
    /// Informational note (does not fail linting).
    Info,
    /// Non-blocking warning.
    Warning,
    /// Blocking transition error.
    Error,
}

impl LintSeverity {
    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

impl fmt::Display for LintSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Configuration for rule `E001` (`e001_vocal_clash`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocalClashRule {
    /// Diagnostic severity when triggered.
    pub severity: LintSeverity,
    /// Maximum tolerated overlapping vocal clash beats before emitting a diagnostic.
    pub max_overlap_beats: u16,
    /// Minimum `PVDI` vocal level (`1..=4`) treated as an active vocal.
    pub pvdi_min_level: u8,
    /// Minimum Pass-1 128-Mel mid-vocal energy (`300–3,500 Hz`) in dB (`[-48.0, 0.0]`) treated as active.
    pub mel_mid_db: f32,
    /// Minimum per-beat `BeatFeatureFrame.vocal_prob` (`0..=255`) required alongside `mel_mid_db`.
    pub min_vocal_prob: u8,
}

/// Configuration for rule `E002` (`e002_sub_bass_overlap`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubBassOverlapRule {
    /// Diagnostic severity when triggered.
    pub severity: LintSeverity,
    /// Maximum tolerated simultaneous unkilled sub-bass beats.
    pub max_dual_beats: u16,
    /// Low-EQ dB threshold below which a deck's sub-bass is considered sufficiently attenuated.
    pub low_eq_kill_threshold_db: f32,
}

/// Configuration for rule `E003` (`e003_phrase_misalign`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhraseMisalignRule {
    /// Diagnostic severity when triggered.
    pub severity: LintSeverity,
    /// Expected phrase grid unit in bars (e.g., `16` for House/DnB, `8` for Progressive, `4` for Hip-Hop).
    pub phrase_unit_bars: u8,
    /// Allowed bar offsets modulo `phrase_unit_bars` (typically `[0]`).
    pub allowed_offset_bars: Vec<u8>,
    /// Modes for which phrase alignment checks are waived.
    pub waived_modes: Vec<TransitionMode>,
}

/// Configuration for rule `E004` (`e004_harmonic_clash`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarmonicClashRule {
    /// Diagnostic severity when triggered.
    pub severity: LintSeverity,
    /// Minimum post-`PitchMode` Camelot compatibility score (`0.0..=1.0`) required to pass.
    pub min_harmonic_score: f32,
    /// Exempt transitions whose overlapping outro or intro window is atonal/percussion-only.
    pub exempt_atonal: bool,
    /// Non-beatmatched or reset modes for which harmonic checks are waived.
    pub waived_modes: Vec<TransitionMode>,
}

/// Configuration for rule `E005` (`e005_pitch_or_detune_limit`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PitchOrDetuneRule {
    /// Diagnostic severity when triggered.
    pub severity: LintSeverity,
    /// Maximum relative tempo stretch allowed under Key Lock ON (e.g., `0.065` for `6.5%`).
    pub max_key_lock_on_pct: f32,
    /// Maximum residual cents detune allowed under Key Lock OFF (e.g., `25.0¢`).
    pub max_detune_cents: f32,
    /// Maximum integer semitone shift allowed under Key Lock OFF.
    pub max_semitones: u8,
    /// Modes for which tempo/detune checks are waived (e.g., tempo reset modes).
    pub waived_modes: Vec<TransitionMode>,
}

/// Configuration for rule `W006` (`w006_energy_cliff`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyCliffRule {
    /// Diagnostic severity when triggered.
    pub severity: LintSeverity,
    /// Maximum adjacent energy jump on the `1.0..=10.0` DJ scale before warning.
    pub max_energy_delta_1_10: f32,
}

/// Configuration for rule `W007` (`w007_tail_overrun`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TailOverrunRule {
    /// Diagnostic severity when triggered.
    pub severity: LintSeverity,
    /// Minimum safety buffer beats remaining after the blend out-point when no outro loop is active.
    pub min_post_out_buffer_beats: u16,
}

/// Complete configurable transition linter rule set for a [`StyleProfile`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LintProfile {
    /// Rule `E001`: vocal clash detection using 128-Mel `mid_vocal` + `vocal_prob` + `PVDI`.
    pub e001_vocal_clash: VocalClashRule,
    /// Rule `E002`: simultaneous unkilled sub-bass overlap.
    pub e002_sub_bass_overlap: SubBassOverlapRule,
    /// Rule `E003`: beat-1 / hypermeter phrase boundary misalignment.
    pub e003_phrase_misalign: PhraseMisalignRule,
    /// Rule `E004`: post-`PitchMode` harmonic clash with optional atonal exemption.
    pub e004_harmonic_clash: HarmonicClashRule,
    /// Rule `E005`: Key Lock ON stretch limit or Key Lock OFF quarter-tone detune / semitone guard.
    pub e005_pitch_or_detune_limit: PitchOrDetuneRule,
    /// Rule `W006`: abrupt energy cliff on non-act-boundary / non-breather transitions.
    pub w006_energy_cliff: EnergyCliffRule,
    /// Rule `W007`: outgoing tail overrun without an active outro loop or incoming truncation.
    pub w007_tail_overrun: TailOverrunRule,
}

/// Structural genre pacing, BPM band, beatgrid, and mode preferences.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenreProfile {
    /// Stable machine identifier (e.g., `"house_marathon"`, `"dnb_roller"`).
    pub id: String,
    /// Human-readable display label.
    pub display_name: String,
    /// Canonical hypermeter phrase unit in bars (`4`, `8`, or `16`).
    pub phrase_unit_bars: u8,
    /// Default transition overlap length in bars (`4`, `8`, `16`, or `32`).
    pub default_overlap_bars: u8,
    /// Target track turnover pace `(min_tracks_per_hour, max_tracks_per_hour)`.
    pub target_tracks_per_hour: (f32, f32),
    /// Typical BPM band `(min_bpm, max_bpm)`.
    pub bpm_band: (f32, f32),
    /// Beatgrid stability policy.
    pub beatgrid_policy: BeatGridPolicy,
    /// Allowed transition modes for this style.
    pub allowed_modes: Vec<TransitionMode>,
    /// Ordered preference list of transition archetypes.
    pub preferred_archetypes: Vec<TransitionArchetype>,
}

/// Top-level pluggable DJ style profile governing compatibility scoring, recipe generation,
/// transition linting, and set-arc pacing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StyleProfile {
    /// Stable profile identifier (e.g., `"house_marathon"`).
    pub id: String,
    /// Profile schema version (`1`).
    pub version: u32,
    /// Structural genre pacing and allowed transition modes.
    pub genre: GenreProfile,
    /// Pairwise dual-mode compatibility policy and weights.
    pub compatibility: CompatibilityPolicy,
    /// Configurable transition linter thresholds and mode waivers.
    #[serde(alias = "lint")]
    pub lint_profile: LintProfile,
    /// Default set-level energy arc shape.
    pub default_arc_shape: ArcShape,
    /// Minimum slots before repeating the same primary artist.
    pub artist_cooldown_slots: u16,
    /// Minimum slots between consecutive peak-weapon tracks.
    pub peak_weapon_cooldown_slots: u16,
}

impl StyleProfile {
    /// All built-in profile identifiers in deterministic registry order.
    pub const BUILTIN_IDS: [&'static str; 6] = [
        "house_marathon",
        "tech_house_club",
        "progressive_festival",
        "open_format",
        "hiphop_quickmix",
        "dnb_roller",
    ];

    /// Looks up a built-in [`StyleProfile`] by its canonical identifier.
    #[must_use]
    pub fn builtin_by_id(id: &str) -> Option<Self> {
        match id {
            "house_marathon" => Some(Self::house_marathon()),
            "tech_house_club" => Some(Self::tech_house_club()),
            "progressive_festival" => Some(Self::progressive_festival()),
            "open_format" => Some(Self::open_format()),
            "hiphop_quickmix" => Some(Self::hiphop_quickmix()),
            "dnb_roller" => Some(Self::dnb_roller()),
            _ => None,
        }
    }

    /// Returns all 6 built-in profiles (3 House-adjacent starters + 3 anti-overfitting proof profiles).
    #[must_use]
    pub fn all_builtins() -> Vec<Self> {
        vec![
            Self::house_marathon(),
            Self::tech_house_club(),
            Self::progressive_festival(),
            Self::open_format(),
            Self::hiphop_quickmix(),
            Self::dnb_roller(),
        ]
    }

    /// Serializes this profile as pretty-printed JSON.
    ///
    /// # Errors
    /// Returns [`PlannerError::Serialization`] if serialization fails.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deserializes and validates a [`StyleProfile`] from JSON.
    ///
    /// # Errors
    /// Returns [`PlannerError::Serialization`] on invalid JSON or [`PlannerError::InvalidStyleProfile`]
    /// if validation fails.
    pub fn from_json(json: &str) -> Result<Self> {
        let profile: Self = serde_json::from_str(json)?;
        profile.validate()?;
        Ok(profile)
    }

    /// Validates all numeric bounds and structural invariants of this profile.
    ///
    /// # Errors
    /// Returns [`PlannerError::InvalidStyleProfile`] if any invariant is violated.
    pub fn validate(&self) -> Result<()> {
        let invalid = |reason: String| PlannerError::InvalidStyleProfile {
            id: self.id.clone(),
            reason,
        };

        if self.id.trim().is_empty() {
            return Err(invalid("profile id must not be empty".to_owned()));
        }
        if self.genre.phrase_unit_bars == 0 {
            return Err(invalid("phrase_unit_bars must be > 0".to_owned()));
        }
        if self.genre.default_overlap_bars == 0 {
            return Err(invalid("default_overlap_bars must be > 0".to_owned()));
        }
        if self.genre.allowed_modes.is_empty() {
            return Err(invalid("allowed_modes must not be empty".to_owned()));
        }
        let (min_bpm, max_bpm) = self.genre.bpm_band;
        if !min_bpm.is_finite() || !max_bpm.is_finite() || min_bpm <= 0.0 || min_bpm >= max_bpm {
            return Err(invalid(format!(
                "bpm_band ({min_bpm}, {max_bpm}) must be finite with 0 < min < max"
            )));
        }

        let c = &self.compatibility;
        let weights = [
            c.w_tempo,
            c.w_harmonic,
            c.w_vibe_embedding,
            c.w_energy_match,
            c.w_vocal_safety,
            c.w_groove_swing,
            c.w_role_flow,
        ];
        if !weights.iter().all(|w| w.is_finite() && *w >= 0.0) {
            return Err(invalid(
                "compatibility weights must be finite and non-negative".to_owned(),
            ));
        }
        let non_vibe_sum = c.w_tempo
            + c.w_harmonic
            + c.w_energy_match
            + c.w_vocal_safety
            + c.w_groove_swing
            + c.w_role_flow;
        if non_vibe_sum <= f32::EPSILON {
            return Err(invalid(
                "sum of non-vibe compatibility weights must be positive".to_owned(),
            ));
        }
        if !c.harmonic_strictness.is_finite() || !(0.0..=1.0).contains(&c.harmonic_strictness) {
            return Err(invalid(
                "harmonic_strictness must be in 0.0..=1.0".to_owned(),
            ));
        }
        if !c.max_swing_delta.is_finite() || c.max_swing_delta <= 0.0 {
            return Err(invalid("max_swing_delta must be finite and > 0".to_owned()));
        }
        let tp = &c.tempo_policy;
        if !tp.max_beatmatch_pct.is_finite() || tp.max_beatmatch_pct <= 0.0 {
            return Err(invalid(
                "max_beatmatch_pct must be finite and > 0".to_owned(),
            ));
        }
        if !tp.max_cents_off_semitone.is_finite() || tp.max_cents_off_semitone <= 0.0 {
            return Err(invalid(
                "max_cents_off_semitone must be finite and > 0".to_owned(),
            ));
        }
        if self.lint_profile.e003_phrase_misalign.phrase_unit_bars == 0 {
            return Err(invalid(
                "e003_phrase_misalign.phrase_unit_bars must be > 0".to_owned(),
            ));
        }
        Ok(())
    }

    /// Starter profile 1: House / Deep / Minimal Marathon (`120–130 BPM`, 16-bar phrases, 32-bar blends).
    #[must_use]
    pub fn house_marathon() -> Self {
        Self {
            id: "house_marathon".to_owned(),
            version: 1,
            genre: GenreProfile {
                id: "house_marathon".to_owned(),
                display_name: "House Marathon".to_owned(),
                phrase_unit_bars: 16,
                default_overlap_bars: 32,
                target_tracks_per_hour: (12.0, 16.0),
                bpm_band: (120.0, 130.0),
                beatgrid_policy: BeatGridPolicy::RequireConstantGrid,
                allowed_modes: vec![
                    TransitionMode::BeatmatchedBlend,
                    TransitionMode::LoopBridge,
                    TransitionMode::TempoGlide,
                ],
                preferred_archetypes: vec![
                    TransitionArchetype::BassSwap,
                    TransitionArchetype::OutroActiveLoop,
                    TransitionArchetype::VocalMidScoop,
                    TransitionArchetype::HpfWashout,
                    TransitionArchetype::TempoGlideBlend,
                ],
            },
            compatibility: CompatibilityPolicy {
                w_tempo: 0.22,
                w_harmonic: 0.24,
                w_vibe_embedding: 0.16,
                w_energy_match: 0.12,
                w_vocal_safety: 0.10,
                w_groove_swing: 0.10,
                w_role_flow: 0.06,
                harmonic_strictness: 0.85,
                allow_atonal_cross_key: true,
                key_lock_off_clean_bonus: 0.03,
                max_swing_delta: 0.07,
                allow_vocal_overlap: false,
                tempo_policy: TempoJumpPolicy {
                    max_beatmatch_pct: 0.065,
                    allow_key_lock_off_snap: true,
                    max_key_lock_off_pct: 0.075,
                    max_key_lock_off_semitones: 1,
                    max_cents_off_semitone: 25.0,
                    allow_half_double_time: false,
                    allow_bpm_glide: true,
                    max_glide_bpm_per_16_bars: 2.0,
                    tempo_reset_modes: Vec::new(),
                },
            },
            lint_profile: LintProfile {
                e001_vocal_clash: VocalClashRule {
                    severity: LintSeverity::Error,
                    max_overlap_beats: 4,
                    pvdi_min_level: 2,
                    mel_mid_db: -18.0,
                    min_vocal_prob: 120,
                },
                e002_sub_bass_overlap: SubBassOverlapRule {
                    severity: LintSeverity::Error,
                    max_dual_beats: 2,
                    low_eq_kill_threshold_db: -12.0,
                },
                e003_phrase_misalign: PhraseMisalignRule {
                    severity: LintSeverity::Error,
                    phrase_unit_bars: 16,
                    allowed_offset_bars: vec![0],
                    waived_modes: Vec::new(),
                },
                e004_harmonic_clash: HarmonicClashRule {
                    severity: LintSeverity::Error,
                    min_harmonic_score: 0.55,
                    exempt_atonal: true,
                    waived_modes: Vec::new(),
                },
                e005_pitch_or_detune_limit: PitchOrDetuneRule {
                    severity: LintSeverity::Error,
                    max_key_lock_on_pct: 0.065,
                    max_detune_cents: 25.0,
                    max_semitones: 1,
                    waived_modes: Vec::new(),
                },
                w006_energy_cliff: EnergyCliffRule {
                    severity: LintSeverity::Warning,
                    max_energy_delta_1_10: 2.5,
                },
                w007_tail_overrun: TailOverrunRule {
                    severity: LintSeverity::Warning,
                    min_post_out_buffer_beats: 16,
                },
            },
            default_arc_shape: ArcShape::RollingWaves,
            artist_cooldown_slots: 6,
            peak_weapon_cooldown_slots: 4,
        }
    }

    /// Starter profile 2: Tech House Club (`124–130 BPM`, tight swing delta, 16-bar default blends).
    #[must_use]
    pub fn tech_house_club() -> Self {
        Self {
            id: "tech_house_club".to_owned(),
            version: 1,
            genre: GenreProfile {
                id: "tech_house_club".to_owned(),
                display_name: "Tech House Club".to_owned(),
                phrase_unit_bars: 16,
                default_overlap_bars: 16,
                target_tracks_per_hour: (16.0, 22.0),
                bpm_band: (124.0, 130.0),
                beatgrid_policy: BeatGridPolicy::RequireConstantGrid,
                allowed_modes: vec![
                    TransitionMode::BeatmatchedBlend,
                    TransitionMode::LoopBridge,
                    TransitionMode::TempoGlide,
                ],
                preferred_archetypes: vec![
                    TransitionArchetype::BassSwap,
                    TransitionArchetype::OutroActiveLoop,
                    TransitionArchetype::HpfWashout,
                    TransitionArchetype::VocalMidScoop,
                    TransitionArchetype::TempoGlideBlend,
                ],
            },
            compatibility: CompatibilityPolicy {
                w_tempo: 0.22,
                w_harmonic: 0.20,
                w_vibe_embedding: 0.15,
                w_energy_match: 0.12,
                w_vocal_safety: 0.10,
                w_groove_swing: 0.15,
                w_role_flow: 0.06,
                harmonic_strictness: 0.80,
                allow_atonal_cross_key: true,
                key_lock_off_clean_bonus: 0.03,
                max_swing_delta: 0.06,
                allow_vocal_overlap: false,
                tempo_policy: TempoJumpPolicy {
                    max_beatmatch_pct: 0.065,
                    allow_key_lock_off_snap: true,
                    max_key_lock_off_pct: 0.075,
                    max_key_lock_off_semitones: 1,
                    max_cents_off_semitone: 25.0,
                    allow_half_double_time: false,
                    allow_bpm_glide: true,
                    max_glide_bpm_per_16_bars: 2.0,
                    tempo_reset_modes: Vec::new(),
                },
            },
            lint_profile: LintProfile {
                e001_vocal_clash: VocalClashRule {
                    severity: LintSeverity::Error,
                    max_overlap_beats: 4,
                    pvdi_min_level: 2,
                    mel_mid_db: -18.0,
                    min_vocal_prob: 120,
                },
                e002_sub_bass_overlap: SubBassOverlapRule {
                    severity: LintSeverity::Error,
                    max_dual_beats: 2,
                    low_eq_kill_threshold_db: -12.0,
                },
                e003_phrase_misalign: PhraseMisalignRule {
                    severity: LintSeverity::Error,
                    phrase_unit_bars: 16,
                    allowed_offset_bars: vec![0],
                    waived_modes: Vec::new(),
                },
                e004_harmonic_clash: HarmonicClashRule {
                    severity: LintSeverity::Error,
                    min_harmonic_score: 0.55,
                    exempt_atonal: true,
                    waived_modes: Vec::new(),
                },
                e005_pitch_or_detune_limit: PitchOrDetuneRule {
                    severity: LintSeverity::Error,
                    max_key_lock_on_pct: 0.065,
                    max_detune_cents: 25.0,
                    max_semitones: 1,
                    waived_modes: Vec::new(),
                },
                w006_energy_cliff: EnergyCliffRule {
                    severity: LintSeverity::Warning,
                    max_energy_delta_1_10: 2.5,
                },
                w007_tail_overrun: TailOverrunRule {
                    severity: LintSeverity::Warning,
                    min_post_out_buffer_beats: 16,
                },
            },
            default_arc_shape: ArcShape::SlowBuildPeak,
            artist_cooldown_slots: 5,
            peak_weapon_cooldown_slots: 3,
        }
    }

    /// Starter profile 3: Progressive / Mainstage Festival (`126–130 BPM`, high harmonic strictness, drop swaps).
    #[must_use]
    pub fn progressive_festival() -> Self {
        Self {
            id: "progressive_festival".to_owned(),
            version: 1,
            genre: GenreProfile {
                id: "progressive_festival".to_owned(),
                display_name: "Progressive Festival".to_owned(),
                phrase_unit_bars: 8,
                default_overlap_bars: 16,
                target_tracks_per_hour: (25.0, 35.0),
                bpm_band: (126.0, 130.0),
                beatgrid_policy: BeatGridPolicy::RequireConstantGrid,
                allowed_modes: vec![
                    TransitionMode::BeatmatchedBlend,
                    TransitionMode::BreakdownHardCut,
                    TransitionMode::LoopBridge,
                ],
                preferred_archetypes: vec![
                    TransitionArchetype::DropSwap,
                    TransitionArchetype::BassSwap,
                    TransitionArchetype::HpfWashout,
                    TransitionArchetype::LpfReveal,
                    TransitionArchetype::BreakdownCut,
                ],
            },
            compatibility: CompatibilityPolicy {
                w_tempo: 0.20,
                w_harmonic: 0.30,
                w_vibe_embedding: 0.14,
                w_energy_match: 0.14,
                w_vocal_safety: 0.10,
                w_groove_swing: 0.06,
                w_role_flow: 0.06,
                harmonic_strictness: 0.95,
                allow_atonal_cross_key: true,
                key_lock_off_clean_bonus: 0.03,
                max_swing_delta: 0.08,
                allow_vocal_overlap: false,
                tempo_policy: TempoJumpPolicy {
                    max_beatmatch_pct: 0.055,
                    allow_key_lock_off_snap: true,
                    max_key_lock_off_pct: 0.075,
                    max_key_lock_off_semitones: 1,
                    max_cents_off_semitone: 25.0,
                    allow_half_double_time: false,
                    allow_bpm_glide: false,
                    max_glide_bpm_per_16_bars: 1.5,
                    tempo_reset_modes: vec![TransitionMode::BreakdownHardCut],
                },
            },
            lint_profile: LintProfile {
                e001_vocal_clash: VocalClashRule {
                    severity: LintSeverity::Error,
                    max_overlap_beats: 4,
                    pvdi_min_level: 2,
                    mel_mid_db: -18.0,
                    min_vocal_prob: 120,
                },
                e002_sub_bass_overlap: SubBassOverlapRule {
                    severity: LintSeverity::Error,
                    max_dual_beats: 2,
                    low_eq_kill_threshold_db: -12.0,
                },
                e003_phrase_misalign: PhraseMisalignRule {
                    severity: LintSeverity::Error,
                    phrase_unit_bars: 8,
                    allowed_offset_bars: vec![0],
                    waived_modes: Vec::new(),
                },
                e004_harmonic_clash: HarmonicClashRule {
                    severity: LintSeverity::Error,
                    min_harmonic_score: 0.70,
                    exempt_atonal: true,
                    waived_modes: vec![TransitionMode::BreakdownHardCut],
                },
                e005_pitch_or_detune_limit: PitchOrDetuneRule {
                    severity: LintSeverity::Error,
                    max_key_lock_on_pct: 0.055,
                    max_detune_cents: 25.0,
                    max_semitones: 1,
                    waived_modes: vec![TransitionMode::BreakdownHardCut],
                },
                w006_energy_cliff: EnergyCliffRule {
                    severity: LintSeverity::Warning,
                    max_energy_delta_1_10: 3.0,
                },
                w007_tail_overrun: TailOverrunRule {
                    severity: LintSeverity::Warning,
                    min_post_out_buffer_beats: 8,
                },
            },
            default_arc_shape: ArcShape::FrontLoadedPlateau,
            artist_cooldown_slots: 4,
            peak_weapon_cooldown_slots: 1,
        }
    }

    /// Anti-overfitting proof profile 4: Open-Format (`70–140 BPM`, dynamic grid, tempo reset modes).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn open_format() -> Self {
        let reset_modes = vec![
            TransitionMode::EchoOutCut,
            TransitionMode::BackspinCut,
            TransitionMode::WordplayBridge,
            TransitionMode::BreakdownHardCut,
        ];
        Self {
            id: "open_format".to_owned(),
            version: 1,
            genre: GenreProfile {
                id: "open_format".to_owned(),
                display_name: "Open-Format".to_owned(),
                phrase_unit_bars: 4,
                default_overlap_bars: 4,
                target_tracks_per_hour: (32.0, 48.0),
                bpm_band: (70.0, 140.0),
                beatgrid_policy: BeatGridPolicy::AllowDynamicGrid { max_drift_bpm: 3.0 },
                allowed_modes: vec![
                    TransitionMode::QuickPhraseCut,
                    TransitionMode::EchoOutCut,
                    TransitionMode::HalfDoubleTime,
                    TransitionMode::BackspinCut,
                    TransitionMode::WordplayBridge,
                    TransitionMode::BeatmatchedBlend,
                    TransitionMode::BreakdownHardCut,
                ],
                preferred_archetypes: vec![
                    TransitionArchetype::QuickCut,
                    TransitionArchetype::BreakdownCut,
                    TransitionArchetype::DropSwap,
                    TransitionArchetype::BassSwap,
                ],
            },
            compatibility: CompatibilityPolicy {
                w_tempo: 0.24,
                w_harmonic: 0.14,
                w_vibe_embedding: 0.20,
                w_energy_match: 0.16,
                w_vocal_safety: 0.14,
                w_groove_swing: 0.06,
                w_role_flow: 0.06,
                harmonic_strictness: 0.45,
                allow_atonal_cross_key: true,
                key_lock_off_clean_bonus: 0.02,
                max_swing_delta: 0.12,
                allow_vocal_overlap: false,
                tempo_policy: TempoJumpPolicy {
                    max_beatmatch_pct: 0.08,
                    allow_key_lock_off_snap: true,
                    max_key_lock_off_pct: 0.08,
                    max_key_lock_off_semitones: 1,
                    max_cents_off_semitone: 25.0,
                    allow_half_double_time: true,
                    allow_bpm_glide: true,
                    max_glide_bpm_per_16_bars: 4.0,
                    tempo_reset_modes: reset_modes.clone(),
                },
            },
            lint_profile: LintProfile {
                e001_vocal_clash: VocalClashRule {
                    severity: LintSeverity::Error,
                    max_overlap_beats: 2,
                    pvdi_min_level: 2,
                    mel_mid_db: -18.0,
                    min_vocal_prob: 120,
                },
                e002_sub_bass_overlap: SubBassOverlapRule {
                    severity: LintSeverity::Error,
                    max_dual_beats: 2,
                    low_eq_kill_threshold_db: -12.0,
                },
                e003_phrase_misalign: PhraseMisalignRule {
                    severity: LintSeverity::Warning,
                    phrase_unit_bars: 4,
                    allowed_offset_bars: vec![0],
                    waived_modes: vec![
                        TransitionMode::EchoOutCut,
                        TransitionMode::BackspinCut,
                        TransitionMode::WordplayBridge,
                    ],
                },
                e004_harmonic_clash: HarmonicClashRule {
                    severity: LintSeverity::Warning,
                    min_harmonic_score: 0.50,
                    exempt_atonal: true,
                    waived_modes: reset_modes.clone(),
                },
                e005_pitch_or_detune_limit: PitchOrDetuneRule {
                    severity: LintSeverity::Error,
                    max_key_lock_on_pct: 0.08,
                    max_detune_cents: 25.0,
                    max_semitones: 1,
                    waived_modes: reset_modes,
                },
                w006_energy_cliff: EnergyCliffRule {
                    severity: LintSeverity::Warning,
                    max_energy_delta_1_10: 4.0,
                },
                w007_tail_overrun: TailOverrunRule {
                    severity: LintSeverity::Info,
                    min_post_out_buffer_beats: 4,
                },
            },
            default_arc_shape: ArcShape::GenreJourney,
            artist_cooldown_slots: 3,
            peak_weapon_cooldown_slots: 1,
        }
    }

    /// Anti-overfitting proof profile 5: Hip-Hop Quick-Mix (`82–105 BPM`, strict vocal protection, `E004 = Info`).
    #[must_use]
    pub fn hiphop_quickmix() -> Self {
        let reset_modes = vec![TransitionMode::EchoOutCut, TransitionMode::BreakdownHardCut];
        Self {
            id: "hiphop_quickmix".to_owned(),
            version: 1,
            genre: GenreProfile {
                id: "hiphop_quickmix".to_owned(),
                display_name: "Hip-Hop Quick-Mix".to_owned(),
                phrase_unit_bars: 4,
                default_overlap_bars: 4,
                target_tracks_per_hour: (35.0, 50.0),
                bpm_band: (82.0, 105.0),
                beatgrid_policy: BeatGridPolicy::AllowDynamicGrid { max_drift_bpm: 2.0 },
                allowed_modes: vec![
                    TransitionMode::QuickPhraseCut,
                    TransitionMode::EchoOutCut,
                    TransitionMode::LoopBridge,
                    TransitionMode::HalfDoubleTime,
                    TransitionMode::BreakdownHardCut,
                ],
                preferred_archetypes: vec![
                    TransitionArchetype::QuickCut,
                    TransitionArchetype::OutroActiveLoop,
                    TransitionArchetype::BreakdownCut,
                    TransitionArchetype::BassSwap,
                ],
            },
            compatibility: CompatibilityPolicy {
                w_tempo: 0.25,
                w_harmonic: 0.08,
                w_vibe_embedding: 0.22,
                w_energy_match: 0.14,
                w_vocal_safety: 0.20,
                w_groove_swing: 0.06,
                w_role_flow: 0.05,
                harmonic_strictness: 0.25,
                allow_atonal_cross_key: true,
                key_lock_off_clean_bonus: 0.02,
                max_swing_delta: 0.10,
                allow_vocal_overlap: false,
                tempo_policy: TempoJumpPolicy {
                    max_beatmatch_pct: 0.065,
                    allow_key_lock_off_snap: true,
                    max_key_lock_off_pct: 0.075,
                    max_key_lock_off_semitones: 1,
                    max_cents_off_semitone: 25.0,
                    allow_half_double_time: true,
                    allow_bpm_glide: false,
                    max_glide_bpm_per_16_bars: 2.0,
                    tempo_reset_modes: reset_modes.clone(),
                },
            },
            lint_profile: LintProfile {
                e001_vocal_clash: VocalClashRule {
                    severity: LintSeverity::Error,
                    max_overlap_beats: 2,
                    pvdi_min_level: 1,
                    mel_mid_db: -20.0,
                    min_vocal_prob: 100,
                },
                e002_sub_bass_overlap: SubBassOverlapRule {
                    severity: LintSeverity::Error,
                    max_dual_beats: 2,
                    low_eq_kill_threshold_db: -12.0,
                },
                e003_phrase_misalign: PhraseMisalignRule {
                    severity: LintSeverity::Warning,
                    phrase_unit_bars: 4,
                    allowed_offset_bars: vec![0],
                    waived_modes: vec![TransitionMode::EchoOutCut],
                },
                e004_harmonic_clash: HarmonicClashRule {
                    severity: LintSeverity::Info,
                    min_harmonic_score: 0.45,
                    exempt_atonal: true,
                    waived_modes: reset_modes.clone(),
                },
                e005_pitch_or_detune_limit: PitchOrDetuneRule {
                    severity: LintSeverity::Error,
                    max_key_lock_on_pct: 0.065,
                    max_detune_cents: 25.0,
                    max_semitones: 1,
                    waived_modes: reset_modes,
                },
                w006_energy_cliff: EnergyCliffRule {
                    severity: LintSeverity::Warning,
                    max_energy_delta_1_10: 3.5,
                },
                w007_tail_overrun: TailOverrunRule {
                    severity: LintSeverity::Warning,
                    min_post_out_buffer_beats: 4,
                },
            },
            default_arc_shape: ArcShape::RollingWaves,
            artist_cooldown_slots: 3,
            peak_weapon_cooldown_slots: 2,
        }
    }

    /// Anti-overfitting proof profile 6: Drum & Bass Roller (`170–178 BPM`, double drops, strict sub-bass kill).
    #[must_use]
    pub fn dnb_roller() -> Self {
        Self {
            id: "dnb_roller".to_owned(),
            version: 1,
            genre: GenreProfile {
                id: "dnb_roller".to_owned(),
                display_name: "Drum & Bass Roller".to_owned(),
                phrase_unit_bars: 16,
                default_overlap_bars: 32,
                target_tracks_per_hour: (24.0, 36.0),
                bpm_band: (170.0, 178.0),
                beatgrid_policy: BeatGridPolicy::RequireConstantGrid,
                allowed_modes: vec![
                    TransitionMode::DoubleDrop,
                    TransitionMode::BeatmatchedBlend,
                    TransitionMode::LoopBridge,
                    TransitionMode::HalfDoubleTime,
                ],
                preferred_archetypes: vec![
                    TransitionArchetype::DoubleDrop,
                    TransitionArchetype::BassSwap,
                    TransitionArchetype::DropSwap,
                    TransitionArchetype::OutroActiveLoop,
                ],
            },
            compatibility: CompatibilityPolicy {
                w_tempo: 0.20,
                w_harmonic: 0.22,
                w_vibe_embedding: 0.16,
                w_energy_match: 0.14,
                w_vocal_safety: 0.10,
                w_groove_swing: 0.10,
                w_role_flow: 0.08,
                harmonic_strictness: 0.75,
                allow_atonal_cross_key: true,
                key_lock_off_clean_bonus: 0.03,
                max_swing_delta: 0.08,
                allow_vocal_overlap: false,
                tempo_policy: TempoJumpPolicy {
                    max_beatmatch_pct: 0.055,
                    allow_key_lock_off_snap: true,
                    max_key_lock_off_pct: 0.075,
                    max_key_lock_off_semitones: 1,
                    max_cents_off_semitone: 25.0,
                    allow_half_double_time: true,
                    allow_bpm_glide: false,
                    max_glide_bpm_per_16_bars: 2.0,
                    tempo_reset_modes: Vec::new(),
                },
            },
            lint_profile: LintProfile {
                e001_vocal_clash: VocalClashRule {
                    severity: LintSeverity::Error,
                    max_overlap_beats: 4,
                    pvdi_min_level: 2,
                    mel_mid_db: -18.0,
                    min_vocal_prob: 120,
                },
                e002_sub_bass_overlap: SubBassOverlapRule {
                    severity: LintSeverity::Error,
                    max_dual_beats: 1,
                    low_eq_kill_threshold_db: -14.0,
                },
                e003_phrase_misalign: PhraseMisalignRule {
                    severity: LintSeverity::Error,
                    phrase_unit_bars: 16,
                    allowed_offset_bars: vec![0],
                    waived_modes: Vec::new(),
                },
                e004_harmonic_clash: HarmonicClashRule {
                    severity: LintSeverity::Error,
                    min_harmonic_score: 0.55,
                    exempt_atonal: true,
                    waived_modes: Vec::new(),
                },
                e005_pitch_or_detune_limit: PitchOrDetuneRule {
                    severity: LintSeverity::Error,
                    max_key_lock_on_pct: 0.055,
                    max_detune_cents: 25.0,
                    max_semitones: 1,
                    waived_modes: Vec::new(),
                },
                w006_energy_cliff: EnergyCliffRule {
                    severity: LintSeverity::Warning,
                    max_energy_delta_1_10: 3.5,
                },
                w007_tail_overrun: TailOverrunRule {
                    severity: LintSeverity::Warning,
                    min_post_out_buffer_beats: 16,
                },
            },
            default_arc_shape: ArcShape::RollerPlateau,
            artist_cooldown_slots: 4,
            peak_weapon_cooldown_slots: 2,
        }
    }
}
