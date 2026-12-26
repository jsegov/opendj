//! Canonical Phase-2 [`SetPlan`] intermediate representation (IR), dynamic [`ArcSpec`]
//! specifications, [`TransitionLintReport`] summaries, and reviewable [`PendingSetProposal`]
//! payloads.
//!
//! All slot indices, act indices, and musical bar coordinates are strictly 0-indexed.
//! Tracks are referenced portably by [`TrackId`] (`UUIDv4`) so plans serialize cleanly across
//! library databases, agent tools, and RFC 6902 patch diffs.

use std::collections::HashSet;

use opendj_core::TrackId;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{PlannerError, Result};
use crate::lint::LintDiagnostic;
use crate::profile::{ArcShape, LintSeverity, StyleProfile};
use crate::recipe::TransitionRecipe;

/// Dynamic target length for a DJ set plan — supports arbitrary durations (`30m`, `1h`, `2h`,
/// `4h`, `8h+`) or an exact track count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum SetLengthTarget {
    /// Target wall-clock duration in minutes (must be `>= 1`).
    DurationMinutes(u32),
    /// Exact target number of track slots (must be `>= 1`).
    TrackCount(u32),
}

impl SetLengthTarget {
    /// Returns the requested duration in seconds when targeting [`Self::DurationMinutes`].
    #[must_use]
    pub const fn target_duration_sec(self) -> Option<u32> {
        match self {
            Self::DurationMinutes(mins) => Some(mins.saturating_mul(60)),
            Self::TrackCount(_) => None,
        }
    }

    /// Returns the requested exact slot count when targeting [`Self::TrackCount`].
    #[must_use]
    pub const fn target_track_count(self) -> Option<u32> {
        match self {
            Self::DurationMinutes(_) => None,
            Self::TrackCount(count) => Some(count),
        }
    }

    /// Validates that the requested length target is strictly positive.
    ///
    /// # Errors
    /// Returns [`PlannerError::InvalidArcSpec`] if the value is `0`.
    pub fn validate(self) -> Result<()> {
        match self {
            Self::DurationMinutes(0) => Err(PlannerError::InvalidArcSpec(
                "duration_minutes must be >= 1".to_owned(),
            )),
            Self::TrackCount(0) => Err(PlannerError::InvalidArcSpec(
                "track_count must be >= 1".to_owned(),
            )),
            Self::DurationMinutes(_) | Self::TrackCount(_) => Ok(()),
        }
    }
}

/// Macro specification for a single act within an [`ArcSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArcActSpec {
    /// Human-readable act name (e.g. `"Warm-Up & Deep Grooves"`).
    pub name: String,
    /// Relative share of the set assigned to this act (positive; normalized across all acts).
    pub fraction: f32,
    /// Target energy (`1..=100`) at the beginning of this act.
    pub target_energy_start: u8,
    /// Target energy (`1..=100`) at the end of this act.
    pub target_energy_end: u8,
    /// Lower bound of the target BPM contour for this act.
    pub target_bpm_min: f32,
    /// Upper bound of the target BPM contour for this act.
    pub target_bpm_max: f32,
    /// Optional per-act [`StyleProfile`] identifier overriding [`ArcSpec::style_profile_id`].
    #[serde(default)]
    pub style_profile_id: Option<String>,
    /// Optional vibe/subgenre tags guiding candidate affinity in this act.
    #[serde(default)]
    pub vibe_tags: Vec<String>,
    /// Optional natural-language vibe prompt queried via `SemanticScorer::query_similarity`.
    #[serde(default)]
    pub vibe_prompt: Option<String>,
}

impl ArcActSpec {
    /// Validates numeric bounds and structural invariants for this act specification.
    ///
    /// # Errors
    /// Returns [`PlannerError::InvalidArcSpec`] if any field is out of range or invalid.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(PlannerError::InvalidArcSpec(
                "act name must not be empty".to_owned(),
            ));
        }
        if !self.fraction.is_finite() || self.fraction <= 0.0 {
            return Err(PlannerError::InvalidArcSpec(format!(
                "act '{}' fraction ({}) must be finite and > 0",
                self.name, self.fraction
            )));
        }
        if !(1..=100).contains(&self.target_energy_start)
            || !(1..=100).contains(&self.target_energy_end)
        {
            return Err(PlannerError::InvalidArcSpec(format!(
                "act '{}' target energy ({}..={}) must be within 1..=100",
                self.name, self.target_energy_start, self.target_energy_end
            )));
        }
        if !self.target_bpm_min.is_finite()
            || !self.target_bpm_max.is_finite()
            || self.target_bpm_min <= 0.0
            || self.target_bpm_min > self.target_bpm_max
        {
            return Err(PlannerError::InvalidArcSpec(format!(
                "act '{}' target BPM range ({}..={}) must be finite with 0 < min <= max",
                self.name, self.target_bpm_min, self.target_bpm_max
            )));
        }
        Ok(())
    }

    /// Linearly interpolates target energy (`1..=100`) at normalized intra-act progress `t ∈ [0, 1]`.
    #[must_use]
    pub fn energy_at(&self, t: f32) -> u8 {
        let clamped = t.clamp(0.0, 1.0);
        let start = f32::from(self.target_energy_start);
        let end = f32::from(self.target_energy_end);
        let val = (start + (end - start) * clamped).round().clamp(1.0, 100.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            val as u8
        }
    }

    /// Linearly interpolates target BPM at normalized intra-act progress `t ∈ [0, 1]`.
    #[must_use]
    pub fn bpm_at(&self, t: f32) -> f32 {
        let clamped = t.clamp(0.0, 1.0);
        self.target_bpm_min + (self.target_bpm_max - self.target_bpm_min) * clamped
    }
}

/// Anchor pinning a specific track to a fixed 0-indexed slot position in the set plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PinnedSlotSpec {
    /// Zero-based fixed slot position.
    pub slot_index: u32,
    /// Track UUID anchored at `slot_index`.
    pub track_uuid: TrackId,
}

/// Dynamic set-arc specification driving [`crate::solver::solve_set_arc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArcSpec {
    /// Human-readable set title.
    pub title: String,
    /// Original user or DJ creative prompt.
    pub prompt: String,
    /// Target duration in minutes or exact track count.
    pub length_target: SetLengthTarget,
    /// Default [`StyleProfile`] identifier for acts that do not specify an override.
    pub style_profile_id: String,
    /// Ordered act specifications defining the macro energy, BPM, and vibe journey.
    pub acts: Vec<ArcActSpec>,
    /// Optional seed tracks encouraged (not forced at a specific slot) in the solved set.
    #[serde(default)]
    pub seed_track_uuids: Vec<TrackId>,
    /// Tracks pinned to exact 0-indexed slot positions (protected from agent mutation).
    #[serde(default)]
    pub pinned_slots: Vec<PinnedSlotSpec>,
    /// Minimum slots before the same interned artist may reappear.
    pub artist_cooldown_slots: u32,
    /// Whether Key Lock OFF semitone-snapped repitching may be used by the solver.
    pub allow_key_lock_off: bool,
    /// Maximum fractional BPM stretch/drift allowed (e.g. `0.065` for `±6.5%`), aligned with
    /// [`crate::profile::TempoJumpPolicy::max_beatmatch_pct`].
    pub max_bpm_drift_pct: f32,
}

impl ArcSpec {
    /// Validates structural and numeric invariants of this arc specification.
    ///
    /// # Errors
    /// Returns [`PlannerError::InvalidArcSpec`] if validation fails.
    pub fn validate(&self) -> Result<()> {
        if self.title.trim().is_empty() {
            return Err(PlannerError::InvalidArcSpec(
                "arc title must not be empty".to_owned(),
            ));
        }
        self.length_target.validate()?;
        if self.style_profile_id.trim().is_empty() {
            return Err(PlannerError::InvalidArcSpec(
                "style_profile_id must not be empty".to_owned(),
            ));
        }
        if self.acts.is_empty() {
            return Err(PlannerError::InvalidArcSpec(
                "acts must contain at least one act".to_owned(),
            ));
        }
        for act in &self.acts {
            act.validate()?;
        }
        if !self.max_bpm_drift_pct.is_finite()
            || self.max_bpm_drift_pct <= 0.0
            || self.max_bpm_drift_pct > 1.0
        {
            return Err(PlannerError::InvalidArcSpec(format!(
                "max_bpm_drift_pct ({}) must be finite and in (0.0, 1.0]",
                self.max_bpm_drift_pct
            )));
        }

        let mut seen_slots = HashSet::with_capacity(self.pinned_slots.len());
        let mut seen_tracks = HashSet::with_capacity(self.pinned_slots.len());
        for pin in &self.pinned_slots {
            if !seen_slots.insert(pin.slot_index) {
                return Err(PlannerError::InvalidArcSpec(format!(
                    "duplicate pinned slot_index {}",
                    pin.slot_index
                )));
            }
            if !seen_tracks.insert(pin.track_uuid) {
                return Err(PlannerError::InvalidArcSpec(format!(
                    "duplicate pinned track_uuid {}",
                    pin.track_uuid
                )));
            }
            if let SetLengthTarget::TrackCount(count) = self.length_target
                && pin.slot_index >= count
            {
                return Err(PlannerError::InvalidArcSpec(format!(
                    "pinned slot_index {} exceeds track_count {count}",
                    pin.slot_index
                )));
            }
        }
        Ok(())
    }

    /// Canonical 3-act Club Space sunrise marathon preset (warm-up deep rollers → peak terrace
    /// tech-house → golden sunrise euphoria) scaling cleanly to any [`SetLengthTarget`].
    #[must_use]
    pub fn club_space_sunrise(length_target: SetLengthTarget) -> Self {
        Self {
            title: "Club Space Sunrise Marathon".to_owned(),
            prompt: "Rolling deep-to-tech house sunrise journey on the terrace".to_owned(),
            length_target,
            style_profile_id: "house_marathon".to_owned(),
            acts: vec![
                ArcActSpec {
                    name: "Act 1: Warm-Up & Deep Grooves".to_owned(),
                    fraction: 0.30,
                    target_energy_start: 42,
                    target_energy_end: 64,
                    target_bpm_min: 122.0,
                    target_bpm_max: 125.0,
                    style_profile_id: Some("house_marathon".to_owned()),
                    vibe_tags: vec!["deep house".to_owned(), "minimal".to_owned()],
                    vibe_prompt: Some("warm rolling deep house terrace groove".to_owned()),
                },
                ArcActSpec {
                    name: "Act 2: Peak Terrace Rollers".to_owned(),
                    fraction: 0.45,
                    target_energy_start: 66,
                    target_energy_end: 88,
                    target_bpm_min: 125.0,
                    target_bpm_max: 128.5,
                    style_profile_id: Some("tech_house_club".to_owned()),
                    vibe_tags: vec!["tech house".to_owned(), "club".to_owned()],
                    vibe_prompt: Some("driving peak hour rolling tech house weapons".to_owned()),
                },
                ArcActSpec {
                    name: "Act 3: Sunrise Euphoria & Landing".to_owned(),
                    fraction: 0.25,
                    target_energy_start: 84,
                    target_energy_end: 62,
                    target_bpm_min: 124.0,
                    target_bpm_max: 127.0,
                    style_profile_id: Some("house_marathon".to_owned()),
                    vibe_tags: vec!["soulful house".to_owned(), "melodic".to_owned()],
                    vibe_prompt: Some("uplifting warm sunrise vocal house closing".to_owned()),
                },
            ],
            seed_track_uuids: Vec::new(),
            pinned_slots: Vec::new(),
            artist_cooldown_slots: 6,
            allow_key_lock_off: true,
            max_bpm_drift_pct: 0.065,
        }
    }

    /// Generates a dynamic multi-act [`ArcSpec`] tailored automatically to any [`StyleProfile`]
    /// (all 6 built-ins plus custom styles) and any [`SetLengthTarget`] (`30m`, `1h`, `2h`, `4h`,
    /// `8h+`, or exact track counts).
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn dynamic_for_style(
        title: impl Into<String>,
        prompt: impl Into<String>,
        style: &StyleProfile,
        length_target: SetLengthTarget,
    ) -> Self {
        let (bpm_lo, bpm_hi) = style.genre.bpm_band;
        let bpm_span = (bpm_hi - bpm_lo).max(1.0);
        let bpm_at = |frac: f32| bpm_lo + bpm_span * frac.clamp(0.0, 1.0);

        let default_tags = default_vibe_tags_for_style(&style.id);

        let mut acts = match style.default_arc_shape {
            ArcShape::RollingWaves => vec![
                ArcActSpec {
                    name: "Opening Groove".to_owned(),
                    fraction: 0.28,
                    target_energy_start: 45,
                    target_energy_end: 68,
                    target_bpm_min: bpm_at(0.10),
                    target_bpm_max: bpm_at(0.45),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
                ArcActSpec {
                    name: "First Wave & Breather".to_owned(),
                    fraction: 0.42,
                    target_energy_start: 70,
                    target_energy_end: 86,
                    target_bpm_min: bpm_at(0.40),
                    target_bpm_max: bpm_at(0.85),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
                ArcActSpec {
                    name: "Late Peak & Cool Down".to_owned(),
                    fraction: 0.30,
                    target_energy_start: 84,
                    target_energy_end: 60,
                    target_bpm_min: bpm_at(0.35),
                    target_bpm_max: bpm_at(0.75),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
            ],
            ArcShape::FrontLoadedPlateau => vec![
                ArcActSpec {
                    name: "High-Impact Opener".to_owned(),
                    fraction: 0.20,
                    target_energy_start: 68,
                    target_energy_end: 86,
                    target_bpm_min: bpm_at(0.25),
                    target_bpm_max: bpm_at(0.65),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
                ArcActSpec {
                    name: "Mainstage Peak Plateau".to_owned(),
                    fraction: 0.60,
                    target_energy_start: 84,
                    target_energy_end: 94,
                    target_bpm_min: bpm_at(0.45),
                    target_bpm_max: bpm_at(0.95),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
                ArcActSpec {
                    name: "Anthem Finale".to_owned(),
                    fraction: 0.20,
                    target_energy_start: 92,
                    target_energy_end: 80,
                    target_bpm_min: bpm_at(0.35),
                    target_bpm_max: bpm_at(0.85),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
            ],
            ArcShape::SlowBuildPeak => vec![
                ArcActSpec {
                    name: "Deep Foundation".to_owned(),
                    fraction: 0.35,
                    target_energy_start: 48,
                    target_energy_end: 68,
                    target_bpm_min: bpm_at(0.10),
                    target_bpm_max: bpm_at(0.50),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
                ArcActSpec {
                    name: "Pressure Build".to_owned(),
                    fraction: 0.35,
                    target_energy_start: 68,
                    target_energy_end: 86,
                    target_bpm_min: bpm_at(0.45),
                    target_bpm_max: bpm_at(0.85),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
                ArcActSpec {
                    name: "Peak Hour Payoff".to_owned(),
                    fraction: 0.30,
                    target_energy_start: 86,
                    target_energy_end: 92,
                    target_bpm_min: bpm_at(0.60),
                    target_bpm_max: bpm_at(1.00),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
            ],
            ArcShape::RollerPlateau => vec![
                ArcActSpec {
                    name: "Rolling Entry".to_owned(),
                    fraction: 0.25,
                    target_energy_start: 70,
                    target_energy_end: 82,
                    target_bpm_min: bpm_at(0.15),
                    target_bpm_max: bpm_at(0.65),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
                ArcActSpec {
                    name: "Sustained Roller Plateau".to_owned(),
                    fraction: 0.55,
                    target_energy_start: 82,
                    target_energy_end: 92,
                    target_bpm_min: bpm_at(0.30),
                    target_bpm_max: bpm_at(0.90),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
                ArcActSpec {
                    name: "Liquid / Atmospheric Outro".to_owned(),
                    fraction: 0.20,
                    target_energy_start: 86,
                    target_energy_end: 72,
                    target_bpm_min: bpm_at(0.20),
                    target_bpm_max: bpm_at(0.70),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
            ],
            ArcShape::GenreJourney => vec![
                ArcActSpec {
                    name: "Act 1: Warm-Up & Groove".to_owned(),
                    fraction: 0.30,
                    target_energy_start: 52,
                    target_energy_end: 70,
                    target_bpm_min: bpm_at(0.15),
                    target_bpm_max: bpm_at(0.45),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
                ArcActSpec {
                    name: "Act 2: Tempo Shift & Peak".to_owned(),
                    fraction: 0.45,
                    target_energy_start: 72,
                    target_energy_end: 90,
                    target_bpm_min: bpm_at(0.45),
                    target_bpm_max: bpm_at(0.85),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
                ArcActSpec {
                    name: "Act 3: Singalong & Finale".to_owned(),
                    fraction: 0.25,
                    target_energy_start: 88,
                    target_energy_end: 74,
                    target_bpm_min: bpm_at(0.30),
                    target_bpm_max: bpm_at(0.75),
                    style_profile_id: None,
                    vibe_tags: Vec::new(),
                    vibe_prompt: None,
                },
            ],
        };

        if !default_tags.is_empty() {
            for act in &mut acts {
                if act.vibe_tags.is_empty() {
                    act.vibe_tags.clone_from(&default_tags);
                }
            }
        }

        Self {
            title: title.into(),
            prompt: prompt.into(),
            length_target,
            style_profile_id: style.id.clone(),
            acts,
            seed_track_uuids: Vec::new(),
            pinned_slots: Vec::new(),
            artist_cooldown_slots: u32::from(style.artist_cooldown_slots),
            allow_key_lock_off: style.compatibility.tempo_policy.allow_key_lock_off_snap,
            max_bpm_drift_pct: style.compatibility.tempo_policy.max_beatmatch_pct,
        }
    }

    /// Convenience 1-hour dynamic arc builder for `style`.
    #[must_use]
    pub fn one_hour(style: &StyleProfile) -> Self {
        Self::dynamic_for_style(
            format!("{} (1h)", style.genre.display_name),
            format!("1-hour {} set", style.genre.display_name),
            style,
            SetLengthTarget::DurationMinutes(60),
        )
    }
}

fn default_vibe_tags_for_style(style_id: &str) -> Vec<String> {
    let raw: &[&str] = match style_id {
        "tech_house_club" => &["tech house", "minimal", "deep tech", "house"],
        "house_marathon" => &[
            "house",
            "deep house",
            "tech house",
            "minimal",
            "afro house",
            "soulful",
        ],
        "progressive_festival" => &[
            "progressive house",
            "big room",
            "mainstage",
            "melodic house",
            "electro",
        ],
        "dnb_roller" => &["drum & bass", "dnb", "jungle", "liquid"],
        "hiphop_quickmix" => &["hip hop", "hip-hop", "rap", "r&b"],
        _ => &[],
    };
    raw.iter().map(|s| (*s).to_owned()).collect()
}

impl ArcSpec {
    /// Convenience 2-hour dynamic arc builder for `style`.
    #[must_use]
    pub fn two_hour(style: &StyleProfile) -> Self {
        Self::dynamic_for_style(
            format!("{} (2h)", style.genre.display_name),
            format!("2-hour {} set", style.genre.display_name),
            style,
            SetLengthTarget::DurationMinutes(120),
        )
    }

    /// Convenience 4-hour dynamic arc builder for `style`.
    #[must_use]
    pub fn four_hour(style: &StyleProfile) -> Self {
        Self::dynamic_for_style(
            format!("{} (4h)", style.genre.display_name),
            format!("4-hour {} marathon set", style.genre.display_name),
            style,
            SetLengthTarget::DurationMinutes(240),
        )
    }
}

/// Aggregated lint verdict attached to a [`PlannedTransition`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TransitionLintReport {
    /// All diagnostics emitted by [`crate::lint::lint_transition`] for this transition edge.
    pub diagnostics: Vec<LintDiagnostic>,
    /// Number of diagnostics with [`LintSeverity::Error`].
    pub error_count: u32,
    /// Number of diagnostics with [`LintSeverity::Warning`].
    pub warning_count: u32,
    /// Number of diagnostics with [`LintSeverity::Info`].
    pub info_count: u32,
}

impl TransitionLintReport {
    /// Builds a [`TransitionLintReport`] by counting severities across `diagnostics`.
    #[must_use]
    pub fn from_diagnostics(diagnostics: Vec<LintDiagnostic>) -> Self {
        let mut error_count = 0_u32;
        let mut warning_count = 0_u32;
        let mut info_count = 0_u32;
        for diag in &diagnostics {
            match diag.severity {
                LintSeverity::Error => error_count = error_count.saturating_add(1),
                LintSeverity::Warning => warning_count = warning_count.saturating_add(1),
                LintSeverity::Info => info_count = info_count.saturating_add(1),
                LintSeverity::Off => {}
            }
        }
        Self {
            diagnostics,
            error_count,
            warning_count,
            info_count,
        }
    }

    /// Returns `true` when zero blocking [`LintSeverity::Error`] diagnostics exist.
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.error_count == 0
    }
}

/// Single 0-indexed track placement inside a [`SetPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetSlot {
    /// Zero-based contiguous slot position.
    pub slot_index: u32,
    /// Portable `UUIDv4` track identifier.
    pub track_uuid: TrackId,
    /// Zero-based act index referencing [`ArcSpec::acts`].
    pub act_index: u32,
    /// When `true`, RFC 6902 patch guards reject any mutation to this slot.
    pub pinned: bool,
    /// Planned playback BPM for this slot.
    pub target_bpm: f32,
    /// `true` for Key Lock ON (Master Tempo), `false` for Key Lock OFF repitch snap.
    pub key_lock: bool,
    /// Effective sounding key in Camelot notation (e.g. `"8A"`, `"5B"`, or `"?"` if unknown).
    pub effective_camelot: String,
    /// Zero-based mix-in starting bar inside this track.
    pub entry_bar: u32,
    /// Zero-based mix-out bar inside this track.
    pub exit_bar: u32,
    /// Estimated net wall-clock contribution of this slot in seconds.
    pub estimated_play_sec: u32,
    /// Optional DJ or AI agent performance note for this slot.
    #[serde(default)]
    pub notes: String,
}

/// Planned transition edge connecting consecutive slots `from_slot -> to_slot`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedTransition {
    /// Outgoing 0-based slot index.
    pub from_slot: u32,
    /// Incoming 0-based slot index (`from_slot + 1`).
    pub to_slot: u32,
    /// Parameterized DJ transition recipe ready for audition compilation and cue baking.
    pub recipe: TransitionRecipe,
    /// Deterministic transition linter report for this edge.
    pub lint_report: TransitionLintReport,
    /// Dual-mode compatibility score in `[0.0, 1.0]`.
    pub compat_score: f32,
    /// Concise musical rationale explaining the blend choice.
    pub rationale: String,
}

/// Canonical portable DJ set plan IR persisted in `set_plan_revisions.plan_json` and manipulated
/// via pin-guarded RFC 6902 patches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetPlan {
    /// Stable `UUIDv4` plan identifier.
    pub id: Uuid,
    /// Human-readable set title.
    pub title: String,
    /// Original creative prompt.
    pub prompt: String,
    /// Root [`StyleProfile`] identifier.
    pub style_profile_id: String,
    /// Dynamic arc specification used to generate/guide this set.
    pub arc: ArcSpec,
    /// Ordered 0-indexed track slots.
    pub slots: Vec<SetSlot>,
    /// Ordered transition edges (`slots.len().saturating_sub(1)` entries).
    pub transitions: Vec<PlannedTransition>,
    /// Total estimated wall-clock duration of the set in seconds.
    pub total_duration_sec: u32,
    /// Total blocking lint errors across all transitions.
    pub lint_errors: u32,
    /// Total lint warnings across all transitions.
    pub lint_warnings: u32,
}

impl SetPlan {
    /// Recomputes `total_duration_sec`, `lint_errors`, and `lint_warnings` from `slots` and
    /// `transitions`.
    pub fn recompute_summaries(&mut self) {
        self.total_duration_sec = self
            .slots
            .iter()
            .fold(0_u32, |acc, s| acc.saturating_add(s.estimated_play_sec));
        self.lint_errors = self.transitions.iter().fold(0_u32, |acc, t| {
            acc.saturating_add(t.lint_report.error_count)
        });
        self.lint_warnings = self.transitions.iter().fold(0_u32, |acc, t| {
            acc.saturating_add(t.lint_report.warning_count)
        });
    }

    /// Returns the sorted list of 0-based indices of all pinned slots in this plan.
    #[must_use]
    pub fn pinned_slot_indices(&self) -> Vec<u32> {
        self.slots
            .iter()
            .filter(|s| s.pinned)
            .map(|s| s.slot_index)
            .collect()
    }

    /// Validates all structural invariants of this [`SetPlan`]:
    /// - Contiguous 0-indexed `slot_index` (`slots[i].slot_index == i`).
    /// - Finite positive `target_bpm` and `exit_bar >= entry_bar` on every slot.
    /// - `transitions.len() == slots.len().saturating_sub(1)`.
    /// - Contiguous edge links (`transitions[i].from_slot == i`, `to_slot == i + 1`).
    ///
    /// # Errors
    /// Returns [`PlannerError::InvalidSetPlan`] if any invariant is violated.
    pub fn validate(&self) -> Result<()> {
        for (idx, slot) in self.slots.iter().enumerate() {
            let expected_idx = u32::try_from(idx)
                .map_err(|_| PlannerError::InvalidSetPlan("slot index overflow".to_owned()))?;
            if slot.slot_index != expected_idx {
                return Err(PlannerError::InvalidSetPlan(format!(
                    "non-contiguous slot_index at position {idx}: expected {expected_idx}, got {}",
                    slot.slot_index
                )));
            }
            if !slot.target_bpm.is_finite() || slot.target_bpm <= 0.0 {
                return Err(PlannerError::InvalidSetPlan(format!(
                    "slot {expected_idx} has invalid target_bpm {}",
                    slot.target_bpm
                )));
            }
            if slot.exit_bar < slot.entry_bar {
                return Err(PlannerError::InvalidSetPlan(format!(
                    "slot {expected_idx} has exit_bar ({}) < entry_bar ({})",
                    slot.exit_bar, slot.entry_bar
                )));
            }
            if !self.arc.acts.is_empty() && (slot.act_index as usize) >= self.arc.acts.len() {
                return Err(PlannerError::InvalidSetPlan(format!(
                    "slot {expected_idx} act_index {} out of bounds (acts len {})",
                    slot.act_index,
                    self.arc.acts.len()
                )));
            }
        }

        let expected_transitions = self.slots.len().saturating_sub(1);
        if self.transitions.len() != expected_transitions {
            return Err(PlannerError::InvalidSetPlan(format!(
                "transition count mismatch: expected {expected_transitions} for {} slots, got {}",
                self.slots.len(),
                self.transitions.len()
            )));
        }

        for (idx, tr) in self.transitions.iter().enumerate() {
            let from_expected = u32::try_from(idx).map_err(|_| {
                PlannerError::InvalidSetPlan("transition index overflow".to_owned())
            })?;
            let to_expected = from_expected.saturating_add(1);
            if tr.from_slot != from_expected || tr.to_slot != to_expected {
                return Err(PlannerError::InvalidSetPlan(format!(
                    "transition {idx} has endpoints ({} -> {}), expected ({from_expected} -> {to_expected})",
                    tr.from_slot, tr.to_slot
                )));
            }
            if !tr.compat_score.is_finite() {
                return Err(PlannerError::InvalidSetPlan(format!(
                    "transition {idx} has non-finite compat_score"
                )));
            }
        }

        Ok(())
    }

    /// Serializes this set plan as pretty-printed JSON.
    ///
    /// # Errors
    /// Returns [`PlannerError::Serialization`] if serialization fails.
    pub fn to_json_pretty(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deserializes and validates a [`SetPlan`] from JSON.
    ///
    /// # Errors
    /// Returns [`PlannerError::Serialization`] or [`PlannerError::InvalidSetPlan`].
    pub fn from_json(json: &str) -> Result<Self> {
        let plan: Self = serde_json::from_str(json)?;
        plan.validate()?;
        Ok(plan)
    }
}

/// Reviewable agent diff proposal bundling an RFC 6902 patch, exact inverse patch for 1-click
/// revert, human-readable per-op descriptions, and pre/post lint telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingSetProposal {
    /// Stable identifier for this reviewable proposal.
    pub proposal_id: Uuid,
    /// Concise DJ-friendly summary of the proposed edits.
    pub summary: String,
    /// Minimal RFC 6902 JSON Patch transforming the base plan into `resulting_plan`.
    pub patch: json_patch::Patch,
    /// Exact RFC 6902 inverse patch restoring the base plan bit-for-bit.
    pub inverse_patch: json_patch::Patch,
    /// Human-readable description for each operation in `patch` (1:1 aligned by index).
    pub op_descriptions: Vec<String>,
    /// Validated [`SetPlan`] produced by applying `patch`.
    pub resulting_plan: SetPlan,
    /// Blocking lint error count before applying `patch`.
    pub lint_errors_before: u32,
    /// Blocking lint error count after applying `patch` (and any auto-repairs).
    pub lint_errors_after: u32,
    /// Human-readable summaries of deterministic auto-repairs applied while building this proposal.
    #[serde(default)]
    pub auto_repairs_applied: Vec<String>,
}
