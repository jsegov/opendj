//! Deterministic sub-5 ms configurable DJ transition linter (`E001`–`W007`) and typed
//! [`LintAutoRepair`] engine.
//!
//! Evaluates effective post-override mixer automation beat-by-beat using Pass-1 128-Mel
//! [`BeatFeatureFrame`]s (`mid_vocal` `300–3,500 Hz` + `vocal_prob` + `sub_bass`) alongside
//! [`TrackPhrase`] boundaries and `PVDI` [`VocalPresence`] — explicitly never `PWV7` Mid —
//! while honoring [`StyleProfile::lint_profile`] thresholds and non-beatmatched mode waivers.

use std::fmt;
use std::str::FromStr;

use opendj_core::{
    ATONAL_TONAL_STRENGTH_THRESHOLD_X1000, BeatFeatureFrame, BeatGrid, DeckAutomationParam,
    FunctionalRole, MusicalKey, RampCurve, TrackPhrase, VocalClass, VocalPresence,
    energy_100_to_1_10,
};
use serde::{Deserialize, Serialize};
use tracing::debug;
use uuid::Uuid;

use crate::compat::{
    PitchMode, exact_semitone_snap_bpm, repitch_semitone_and_cents, score_camelot_pair,
    shift_key_semitones,
};
use crate::error::{PlannerError, Result};
use crate::profile::{LintSeverity, StyleProfile, TransitionMode};
use crate::recipe::{
    BarExactOverride, BpmGlideSpec, CompiledTransition, FULL_KILL_DB, OutroLoopSpec,
    OverrideSource, TransitionDeck, TransitionRamp, TransitionRecipe,
};

/// Canonical 7-variant transition lint rule identifier with explicit `#[serde(rename = "...")]`
/// on every digit-prefixed variant for zero-drift `serde`/`specta` TS binding parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LintCode {
    /// Simultaneous overlapping vocals detected via 128-Mel `mid_vocal` + `vocal_prob` or `PVDI`.
    #[serde(rename = "e001_vocal_clash")]
    E001VocalClash,
    /// Simultaneous unkilled sub-bass energy on both outgoing and incoming decks.
    #[serde(rename = "e002_sub_bass_overlap")]
    E002SubBassOverlap,
    /// Outgoing or incoming anchor is off downbeat (`beat_num != 1`) or phrase grid boundary.
    #[serde(rename = "e003_phrase_misalign")]
    E003PhraseMisalign,
    /// Post-`PitchMode` effective keys clash harmonically outside an atonal drum-tail exemption.
    #[serde(rename = "e004_harmonic_clash")]
    E004HarmonicClash,
    /// Key Lock ON exceeds stretch cap, or Key Lock OFF falls in the quarter-tone dead zone / exceeds semitone cap.
    #[serde(rename = "e005_pitch_or_detune_limit")]
    E005PitchOrDetuneLimit,
    /// Adjacent energy jump exceeds profile threshold on a non-act-boundary, non-breather transition.
    #[serde(rename = "w006_energy_cliff")]
    W006EnergyCliff,
    /// Outgoing transition overruns track tail without an outro loop, or incoming window overruns track end.
    #[serde(rename = "w007_tail_overrun")]
    W007TailOverrun,
}

impl LintCode {
    /// All 7 canonical lint codes in rule order.
    pub const ALL: [Self; 7] = [
        Self::E001VocalClash,
        Self::E002SubBassOverlap,
        Self::E003PhraseMisalign,
        Self::E004HarmonicClash,
        Self::E005PitchOrDetuneLimit,
        Self::W006EnergyCliff,
        Self::W007TailOverrun,
    ];

    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::E001VocalClash => "e001_vocal_clash",
            Self::E002SubBassOverlap => "e002_sub_bass_overlap",
            Self::E003PhraseMisalign => "e003_phrase_misalign",
            Self::E004HarmonicClash => "e004_harmonic_clash",
            Self::E005PitchOrDetuneLimit => "e005_pitch_or_detune_limit",
            Self::W006EnergyCliff => "w006_energy_cliff",
            Self::W007TailOverrun => "w007_tail_overrun",
        }
    }
}

impl fmt::Display for LintCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LintCode {
    type Err = PlannerError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "e001_vocal_clash" => Ok(Self::E001VocalClash),
            "e002_sub_bass_overlap" => Ok(Self::E002SubBassOverlap),
            "e003_phrase_misalign" => Ok(Self::E003PhraseMisalign),
            "e004_harmonic_clash" => Ok(Self::E004HarmonicClash),
            "e005_pitch_or_detune_limit" => Ok(Self::E005PitchOrDetuneLimit),
            "w006_energy_cliff" => Ok(Self::W006EnergyCliff),
            "w007_tail_overrun" => Ok(Self::W007TailOverrun),
            _ => Err(PlannerError::InvalidEnumValue {
                kind: "LintCode",
                value: s.to_owned(),
            }),
        }
    }
}

/// Actionable deterministic auto-repair suggestion attached to a [`LintDiagnostic`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LintAutoRepair {
    /// Move the transition anchor on `deck` to a vocal-free phrase starting at `target_bar`.
    ShiftAnchorToVocalFreePhrase {
        /// Deck whose anchor should shift.
        deck: TransitionDeck,
        /// Zero-based destination bar index.
        target_bar: u32,
    },
    /// Insert a surgical mid-band EQ scoop covering `[0, until_rel_beat)` to clear a vocal clash.
    ApplyVocalMidScoop {
        /// Deck whose mid band should be scooped.
        deck: TransitionDeck,
        /// Target mid-EQ attenuation in dB (e.g., `-12.0`).
        db: f32,
        /// Relative beat at which the mid band may restore to `0.0 dB`.
        until_rel_beat: u32,
    },
    /// Engage an instrumental outro loop to hold a clean drum bed under incoming vocals.
    EngageOutroLoopOnInstrumental {
        /// Zero-based outgoing beat where the instrumental loop begins.
        outgoing_start_beat: u32,
        /// Loop length in beats.
        length_beats: u16,
    },
    /// Insert a clean low-band isolator swap at `swap_rel_beat`.
    InsertBassSwap {
        /// Zero-based relative beat for the bass swap.
        swap_rel_beat: u32,
        /// Whether to kill the incoming low band from beat `0` until `swap_rel_beat`.
        kill_incoming_low_before: bool,
    },
    /// Sweep the outgoing high-pass filter above sub-bass clearance threshold.
    SweepOutgoingHpf {
        /// Target positive HPF filter value (`>= 0.25`).
        to_filter: f32,
    },
    /// Snap outgoing and incoming start anchors to valid downbeat phrase boundaries.
    SnapAnchorsToPhraseBoundary {
        /// Snapped 0-based outgoing beat index.
        outgoing_beat: u32,
        /// Snapped 0-based incoming beat index.
        incoming_beat: u32,
    },
    /// Toggle Key Lock OFF to snap to a harmonically compatible effective key.
    ToggleKeyLockOffSnap {
        /// Target BPM producing the clean snap.
        target_bpm: f32,
        /// Resulting snapped musical key.
        new_key: Option<MusicalKey>,
    },
    /// Insert a BPM glide reaching a clean harmonic snap tempo.
    InsertBpmGlideToSnap {
        /// Destination BPM.
        to_bpm: f32,
    },
    /// Request a 1-hop bridge track via the Phase-2 pathfinder.
    FindOneHopBridge,
    /// Trim overlap duration to fit inside an atonal percussion outro window.
    TrimOverlapToAtonalOutro {
        /// Recommended trimmed overlap length in beats.
        new_overlap_beats: u32,
    },
    /// Switch between Key Lock ON and Key Lock OFF to escape a stretch limit or dead zone.
    SwitchPitchMode {
        /// `true` to switch to Key Lock OFF, `false` to switch to Key Lock ON.
        use_key_lock_off: bool,
    },
    /// Nudge transition BPM onto the nearest exact `0¢` semitone snap tempo.
    NudgeBpmToCleanSnap {
        /// Exact clean-snap BPM.
        snap_bpm: f32,
    },
    /// Convert the transition to a smooth beatmatched BPM glide.
    ConvertToTempoGlide {
        /// Starting glide BPM.
        from_bpm: f32,
        /// Destination glide BPM.
        to_bpm: f32,
    },
    /// Insert an intermediate energy bridge track between abrupt intensity levels.
    InsertEnergyBridgeTrack,
    /// Mark this transition as an intentional act break (waives `W006`).
    MarkIntentionalActBreak,
    /// Enable an outgoing Active Loop to prevent tail overrun (`W007`).
    EnableOutroActiveLoop {
        /// Zero-based outgoing loop start beat.
        start_beat: u32,
        /// Loop length in beats.
        length_beats: u16,
    },
    /// Shift the outgoing start point earlier by `delta_beats` to recover tail headroom.
    ShiftOutgoingStartEarlier {
        /// Number of beats to shift earlier.
        delta_beats: u32,
    },
}

/// Single diagnostic emitted by [`lint_transition`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LintDiagnostic {
    /// Canonical rule code (`E001`–`W007`).
    pub code: LintCode,
    /// Effective severity configured by [`StyleProfile::lint_profile`].
    pub severity: LintSeverity,
    /// Concise DJ-actionable explanation of the violation.
    pub message: String,
    /// First 0-based relative beat where the clash occurred, if beat-localized.
    pub start_rel_beat: Option<u32>,
    /// Inclusive last 0-based relative beat where the clash occurred, if beat-localized.
    pub end_rel_beat: Option<u32>,
    /// Count of offending beats (`0` for non-beat-counted checks).
    pub offending_beats: u32,
    /// Ordered list of deterministic repair actions that resolve this diagnostic.
    pub auto_repairs: Vec<LintAutoRepair>,
}

/// Zero-copy per-track acoustic & structural context supplied to [`lint_transition`].
#[derive(Debug, Clone)]
pub struct LintTrackContext<'a> {
    /// Native track tempo in BPM.
    pub bpm: f32,
    /// Native musical key, if known.
    pub key: Option<MusicalKey>,
    /// Track-level tonal strength (`0..=1000`).
    pub tonal_strength_x1000: u16,
    /// Calibrated overall energy (`1..=100`).
    pub energy_overall: u8,
    /// Optional functional set role.
    pub functional_role: Option<FunctionalRole>,
    /// Track-level vocal class.
    pub vocal_class: VocalClass,
    /// Whether the intro window is marked atonal.
    pub intro_atonal: bool,
    /// Whether the outro window is marked atonal.
    pub outro_atonal: bool,
    /// Total length of the track in beats.
    pub total_beats: u32,
    /// Optional beatgrid for exact downbeat (`beat_num == 1`) and millisecond lookups.
    pub beat_grid: Option<&'a BeatGrid>,
    /// Segmented 0-indexed musical phrases.
    pub phrases: &'a [TrackPhrase],
    /// Per-beat packed 128-Mel acoustic frames (`BeatFeatureFrame`s).
    pub beat_features: &'a [BeatFeatureFrame],
    /// Optional per-frame `PVDI` vocal presence curve (`0..=4`).
    pub vocal_presence: Option<&'a VocalPresence>,
}

/// Full input bundle to [`lint_transition`].
#[derive(Debug, Clone)]
pub struct TransitionLintInput<'a> {
    /// Compiled transition (with effective merged automation ramps).
    pub transition: &'a CompiledTransition,
    /// Outgoing track acoustic context.
    pub from: &'a LintTrackContext<'a>,
    /// Incoming track acoustic context.
    pub to: &'a LintTrackContext<'a>,
    /// Effective BPM at which the outgoing track enters the transition.
    pub from_eff_bpm: f32,
    /// Effective sounding key of the outgoing track.
    pub from_eff_key: Option<MusicalKey>,
    /// Target BPM for the incoming track during the transition.
    pub to_target_bpm: f32,
    /// Pitch mode applied to the incoming track.
    pub to_pitch_mode: PitchMode,
    /// Effective sounding key of the incoming track after `to_pitch_mode`.
    pub to_eff_key: Option<MusicalKey>,
    /// Whether this transition intentionally separates two set acts (waives `W006`).
    pub is_act_boundary: bool,
}

/// Converts a normalized `0..=255` [`BeatFeatureFrame`] band level into dB in `[-60.0, 0.0]`
/// (`0 -> -60.0 dB`, `1..=255 -> -48.0..=0.0 dB`).
#[must_use]
pub fn beat_feature_u8_to_db(level: u8) -> f32 {
    if level == 0 {
        FULL_KILL_DB
    } else {
        -48.0 + (f32::from(level) / 255.0) * 48.0
    }
}

/// Runs all 7 configurable lint rules (`E001`–`W007`) deterministically against a compiled
/// transition under `style.lint_profile`.
#[must_use]
pub fn lint_transition(
    input: &TransitionLintInput<'_>,
    style: &StyleProfile,
) -> Vec<LintDiagnostic> {
    let mut diagnostics = Vec::new();
    let rules = &style.lint_profile;

    if rules.e001_vocal_clash.severity != LintSeverity::Off
        && let Some(diag) = check_e001_vocal_clash(input, style)
    {
        diagnostics.push(diag);
    }

    if rules.e002_sub_bass_overlap.severity != LintSeverity::Off
        && let Some(diag) = check_e002_sub_bass_overlap(input, style)
    {
        diagnostics.push(diag);
    }

    if rules.e003_phrase_misalign.severity != LintSeverity::Off
        && !rules
            .e003_phrase_misalign
            .waived_modes
            .contains(&input.transition.mode)
        && let Some(diag) = check_e003_phrase_misalign(input, style)
    {
        diagnostics.push(diag);
    }

    if rules.e004_harmonic_clash.severity != LintSeverity::Off
        && !rules
            .e004_harmonic_clash
            .waived_modes
            .contains(&input.transition.mode)
        && let Some(diag) = check_e004_harmonic_clash(input, style)
    {
        diagnostics.push(diag);
    }

    if rules.e005_pitch_or_detune_limit.severity != LintSeverity::Off
        && !rules
            .e005_pitch_or_detune_limit
            .waived_modes
            .contains(&input.transition.mode)
        && let Some(diag) = check_e005_pitch_or_detune_limit(input, style)
    {
        diagnostics.push(diag);
    }

    if rules.w006_energy_cliff.severity != LintSeverity::Off
        && let Some(diag) = check_w006_energy_cliff(input, style)
    {
        diagnostics.push(diag);
    }

    if rules.w007_tail_overrun.severity != LintSeverity::Off
        && let Some(diag) = check_w007_tail_overrun(input, style)
    {
        diagnostics.push(diag);
    }

    let error_count = diagnostics
        .iter()
        .filter(|d| d.severity == LintSeverity::Error)
        .count();
    let warning_count = diagnostics
        .iter()
        .filter(|d| d.severity == LintSeverity::Warning)
        .count();
    let codes: Vec<&'static str> = diagnostics.iter().map(|d| d.code.as_str()).collect();

    debug!(
        style = %style.id,
        archetype = %input.transition.archetype,
        mode = %input.transition.mode,
        errors = error_count,
        warnings = warning_count,
        ?codes,
        "completed transition lint"
    );

    diagnostics
}

/// Applies a recipe-level [`LintAutoRepair`] onto a cloned [`TransitionRecipe`], returning `None`
/// for macro-set repairs (such as inserting a bridge track) that operate above single-recipe scope.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn apply_lint_repair(
    recipe: &TransitionRecipe,
    repair: &LintAutoRepair,
) -> Option<TransitionRecipe> {
    let mut updated = recipe.clone();
    let overlap_beats = u32::from(recipe.overlap_bars) * 4;

    match repair {
        LintAutoRepair::ApplyVocalMidScoop {
            deck,
            db,
            until_rel_beat,
        } => {
            let scoop_db = db.clamp(FULL_KILL_DB, 0.0);
            let until = (*until_rel_beat).min(overlap_beats);
            let restore_dur =
                u16::try_from(overlap_beats.saturating_sub(until).clamp(0, 2)).unwrap_or(2);
            updated.bar_overrides.push(BarExactOverride {
                id: Uuid::new_v4(),
                rel_beat: 0,
                ramp: TransitionRamp {
                    deck: *deck,
                    param: DeckAutomationParam::EqMid,
                    start_rel_beat: 0,
                    duration_beats: 0,
                    from_value: scoop_db,
                    to_value: scoop_db,
                    kill_start: false,
                    kill_end: false,
                    curve: RampCurve::StepAtEnd,
                },
                source: OverrideSource::AgentChat,
            });
            if until < overlap_beats {
                updated.bar_overrides.push(BarExactOverride {
                    id: Uuid::new_v4(),
                    rel_beat: until,
                    ramp: TransitionRamp {
                        deck: *deck,
                        param: DeckAutomationParam::EqMid,
                        start_rel_beat: until,
                        duration_beats: restore_dur,
                        from_value: scoop_db,
                        to_value: 0.0,
                        kill_start: false,
                        kill_end: false,
                        curve: RampCurve::Linear,
                    },
                    source: OverrideSource::AgentChat,
                });
            }
            Some(updated)
        }
        LintAutoRepair::ShiftAnchorToVocalFreePhrase { deck, target_bar } => {
            match deck {
                TransitionDeck::Outgoing => updated.outgoing_start_bar = *target_bar,
                TransitionDeck::Incoming => updated.incoming_start_bar = *target_bar,
            }
            Some(updated)
        }
        LintAutoRepair::EngageOutroLoopOnInstrumental {
            outgoing_start_beat,
            length_beats,
        } => {
            updated.outgoing_start_bar = outgoing_start_beat / 4;
            updated.outro_loop = Some(OutroLoopSpec {
                outgoing_start_beat: *outgoing_start_beat,
                length_beats: *length_beats,
                exit_at_rel_beat: overlap_beats,
                bake_as_active_loop: true,
            });
            Some(updated)
        }
        LintAutoRepair::EnableOutroActiveLoop {
            start_beat,
            length_beats,
        } => {
            updated.outro_loop = Some(OutroLoopSpec {
                outgoing_start_beat: *start_beat,
                length_beats: *length_beats,
                exit_at_rel_beat: overlap_beats,
                bake_as_active_loop: true,
            });
            Some(updated)
        }
        LintAutoRepair::InsertBassSwap {
            swap_rel_beat,
            kill_incoming_low_before,
        } => {
            let swap = (*swap_rel_beat).min(overlap_beats);
            if *kill_incoming_low_before {
                updated.bar_overrides.push(BarExactOverride {
                    id: Uuid::new_v4(),
                    rel_beat: 0,
                    ramp: TransitionRamp {
                        deck: TransitionDeck::Incoming,
                        param: DeckAutomationParam::EqLow,
                        start_rel_beat: 0,
                        duration_beats: 0,
                        from_value: FULL_KILL_DB,
                        to_value: FULL_KILL_DB,
                        kill_start: true,
                        kill_end: true,
                        curve: RampCurve::StepAtEnd,
                    },
                    source: OverrideSource::AgentChat,
                });
            }
            updated.bar_overrides.push(BarExactOverride {
                id: Uuid::new_v4(),
                rel_beat: swap,
                ramp: TransitionRamp {
                    deck: TransitionDeck::Outgoing,
                    param: DeckAutomationParam::EqLow,
                    start_rel_beat: swap,
                    duration_beats: 0,
                    from_value: 0.0,
                    to_value: FULL_KILL_DB,
                    kill_start: false,
                    kill_end: true,
                    curve: RampCurve::StepAtEnd,
                },
                source: OverrideSource::AgentChat,
            });
            updated.bar_overrides.push(BarExactOverride {
                id: Uuid::new_v4(),
                rel_beat: swap,
                ramp: TransitionRamp {
                    deck: TransitionDeck::Incoming,
                    param: DeckAutomationParam::EqLow,
                    start_rel_beat: swap,
                    duration_beats: 0,
                    from_value: FULL_KILL_DB,
                    to_value: 0.0,
                    kill_start: true,
                    kill_end: false,
                    curve: RampCurve::StepAtEnd,
                },
                source: OverrideSource::AgentChat,
            });
            Some(updated)
        }
        LintAutoRepair::SweepOutgoingHpf { to_filter } => {
            let target = to_filter.clamp(0.25, 1.0);
            updated.bar_overrides.push(BarExactOverride {
                id: Uuid::new_v4(),
                rel_beat: 0,
                ramp: TransitionRamp {
                    deck: TransitionDeck::Outgoing,
                    param: DeckAutomationParam::Filter,
                    start_rel_beat: 0,
                    duration_beats: 0,
                    from_value: target,
                    to_value: target,
                    kill_start: false,
                    kill_end: false,
                    curve: RampCurve::StepAtEnd,
                },
                source: OverrideSource::AgentChat,
            });
            Some(updated)
        }
        LintAutoRepair::SnapAnchorsToPhraseBoundary {
            outgoing_beat,
            incoming_beat,
        } => {
            updated.outgoing_start_bar = outgoing_beat / 4;
            updated.incoming_start_bar = incoming_beat / 4;
            Some(updated)
        }
        LintAutoRepair::TrimOverlapToAtonalOutro { new_overlap_beats } => {
            let bars = u16::try_from((*new_overlap_beats / 4).max(1)).unwrap_or(1);
            updated.overlap_bars = bars;
            Some(updated)
        }
        LintAutoRepair::ConvertToTempoGlide { from_bpm, to_bpm } => {
            updated.mode = TransitionMode::TempoGlide;
            updated.bpm_glide = Some(BpmGlideSpec {
                start_rel_beat: 0,
                duration_beats: u16::try_from(overlap_beats).unwrap_or(u16::MAX).max(4),
                from_bpm: *from_bpm,
                to_bpm: *to_bpm,
                curve: RampCurve::SCurve,
            });
            Some(updated)
        }
        LintAutoRepair::ShiftOutgoingStartEarlier { delta_beats } => {
            let delta_bars = delta_beats.div_ceil(4);
            updated.outgoing_start_bar = updated.outgoing_start_bar.saturating_sub(delta_bars);
            Some(updated)
        }
        LintAutoRepair::ToggleKeyLockOffSnap { .. }
        | LintAutoRepair::InsertBpmGlideToSnap { .. }
        | LintAutoRepair::FindOneHopBridge
        | LintAutoRepair::SwitchPitchMode { .. }
        | LintAutoRepair::NudgeBpmToCleanSnap { .. }
        | LintAutoRepair::InsertEnergyBridgeTrack
        | LintAutoRepair::MarkIntentionalActBreak => None,
    }
}

fn check_e001_vocal_clash(
    input: &TransitionLintInput<'_>,
    style: &StyleProfile,
) -> Option<LintDiagnostic> {
    let rule = &style.lint_profile.e001_vocal_clash;
    let tr = input.transition;

    let mut clash_beats = 0_u32;
    let mut first_beat: Option<u32> = None;
    let mut last_beat: Option<u32> = None;

    for rel_beat in 0..tr.overlap_beats {
        let out_beat = outgoing_beat_at(tr, rel_beat);
        let in_beat = tr.incoming_start_beat.saturating_add(rel_beat);

        let out_state = tr.sample_deck_state(TransitionDeck::Outgoing, rel_beat);
        let in_state = tr.sample_deck_state(TransitionDeck::Incoming, rel_beat);

        let out_unmasked =
            out_state.fader > 0.25 && !out_state.eq_mid_kill && out_state.eq_mid_db > -9.0;
        let in_unmasked =
            in_state.fader > 0.25 && !in_state.eq_mid_kill && in_state.eq_mid_db > -9.0;

        if out_unmasked
            && in_unmasked
            && is_vocal_active_at_beat(input.from, out_beat, rule)
            && is_vocal_active_at_beat(input.to, in_beat, rule)
        {
            clash_beats += 1;
            if first_beat.is_none() {
                first_beat = Some(rel_beat);
            }
            last_beat = Some(rel_beat);
        }
    }

    if clash_beats <= u32::from(rule.max_overlap_beats) {
        return None;
    }

    let until_rel_beat = last_beat.map_or(tr.overlap_beats, |b| (b + 1).min(tr.overlap_beats));
    let mut repairs = vec![LintAutoRepair::ApplyVocalMidScoop {
        deck: TransitionDeck::Incoming,
        db: -12.0,
        until_rel_beat,
    }];

    if let Some(clean_phrase) = input
        .from
        .phrases
        .iter()
        .find(|p| p.is_mix_out_ok && p.vocal_class == VocalClass::Instrumental)
    {
        repairs.push(LintAutoRepair::ShiftAnchorToVocalFreePhrase {
            deck: TransitionDeck::Outgoing,
            target_bar: clean_phrase.start_bar,
        });
        repairs.push(LintAutoRepair::EngageOutroLoopOnInstrumental {
            outgoing_start_beat: clean_phrase.start_beat,
            length_beats: 16,
        });
    } else if let Some(clean_phrase) = input
        .to
        .phrases
        .iter()
        .find(|p| p.is_mix_in_ok && p.vocal_class == VocalClass::Instrumental)
    {
        repairs.push(LintAutoRepair::ShiftAnchorToVocalFreePhrase {
            deck: TransitionDeck::Incoming,
            target_bar: clean_phrase.start_bar,
        });
    }

    Some(LintDiagnostic {
        code: LintCode::E001VocalClash,
        severity: rule.severity,
        message: format!(
            "Vocal clash across {clash_beats} beats (max allowed: {}) via 300–3,500 Hz mid-vocal/PVDI analysis.",
            rule.max_overlap_beats
        ),
        start_rel_beat: first_beat,
        end_rel_beat: last_beat,
        offending_beats: clash_beats,
        auto_repairs: repairs,
    })
}

fn check_e002_sub_bass_overlap(
    input: &TransitionLintInput<'_>,
    style: &StyleProfile,
) -> Option<LintDiagnostic> {
    let rule = &style.lint_profile.e002_sub_bass_overlap;
    let tr = input.transition;

    let mut dual_beats = 0_u32;
    let mut first_beat: Option<u32> = None;
    let mut last_beat: Option<u32> = None;

    for rel_beat in 0..tr.overlap_beats {
        let out_beat = outgoing_beat_at(tr, rel_beat);
        let in_beat = tr.incoming_start_beat.saturating_add(rel_beat);

        let out_state = tr.sample_deck_state(TransitionDeck::Outgoing, rel_beat);
        let in_state = tr.sample_deck_state(TransitionDeck::Incoming, rel_beat);

        let out_unmasked = !out_state.eq_low_kill
            && out_state.eq_low_db > rule.low_eq_kill_threshold_db
            && out_state.filter < 0.25
            && out_state.fader > 0.35;
        let in_unmasked = !in_state.eq_low_kill
            && in_state.eq_low_db > rule.low_eq_kill_threshold_db
            && in_state.filter < 0.25
            && in_state.fader > 0.35;

        if out_unmasked
            && in_unmasked
            && is_sub_bass_active_at_beat(input.from, out_beat)
            && is_sub_bass_active_at_beat(input.to, in_beat)
        {
            dual_beats += 1;
            if first_beat.is_none() {
                first_beat = Some(rel_beat);
            }
            last_beat = Some(rel_beat);
        }
    }

    if dual_beats <= u32::from(rule.max_dual_beats) {
        return None;
    }

    let swap_rel_beat = ((tr.overlap_beats / 2) / 4) * 4;
    Some(LintDiagnostic {
        code: LintCode::E002SubBassOverlap,
        severity: rule.severity,
        message: format!(
            "Dual unkilled sub-bass overlap across {dual_beats} beats (max allowed: {}).",
            rule.max_dual_beats
        ),
        start_rel_beat: first_beat,
        end_rel_beat: last_beat,
        offending_beats: dual_beats,
        auto_repairs: vec![
            LintAutoRepair::InsertBassSwap {
                swap_rel_beat,
                kill_incoming_low_before: true,
            },
            LintAutoRepair::SweepOutgoingHpf { to_filter: 0.35 },
        ],
    })
}

fn check_e003_phrase_misalign(
    input: &TransitionLintInput<'_>,
    style: &StyleProfile,
) -> Option<LintDiagnostic> {
    let rule = &style.lint_profile.e003_phrase_misalign;
    let tr = input.transition;
    let unit_bars = u32::from(rule.phrase_unit_bars).max(1);

    let (out_ok, snapped_out) = check_anchor_phrase_alignment(
        input.from,
        tr.outgoing_start_beat,
        unit_bars,
        &rule.allowed_offset_bars,
    );
    let (in_ok, snapped_in) = check_anchor_phrase_alignment(
        input.to,
        tr.incoming_start_beat,
        unit_bars,
        &rule.allowed_offset_bars,
    );

    if out_ok && in_ok {
        return None;
    }

    Some(LintDiagnostic {
        code: LintCode::E003PhraseMisalign,
        severity: rule.severity,
        message: format!(
            "Phrase misalignment: outgoing beat {} / incoming beat {} do not align to {unit_bars}-bar downbeat boundaries.",
            tr.outgoing_start_beat, tr.incoming_start_beat
        ),
        start_rel_beat: Some(0),
        end_rel_beat: Some(0),
        offending_beats: 1,
        auto_repairs: vec![LintAutoRepair::SnapAnchorsToPhraseBoundary {
            outgoing_beat: snapped_out,
            incoming_beat: snapped_in,
        }],
    })
}

fn check_e004_harmonic_clash(
    input: &TransitionLintInput<'_>,
    style: &StyleProfile,
) -> Option<LintDiagnostic> {
    let rule = &style.lint_profile.e004_harmonic_clash;
    let (Some(ka), Some(kb)) = (input.from_eff_key, input.to_eff_key) else {
        return None;
    };

    if rule.exempt_atonal
        && (is_window_atonal(input.from, input.transition, TransitionDeck::Outgoing)
            || is_window_atonal(input.to, input.transition, TransitionDeck::Incoming))
    {
        return None;
    }

    let (relation, score) = score_camelot_pair(ka, kb);
    if score >= rule.min_harmonic_score {
        return None;
    }

    let mut repairs = Vec::new();
    // Check whether Key Lock OFF ±1 semitone snap unlocks a compatible key.
    if let Some(native_to_key) = input.to.key
        && style.compatibility.tempo_policy.allow_key_lock_off_snap
    {
        let ratio = f64::from(input.to_target_bpm) / f64::from(input.to.bpm.max(1.0));
        let (k, cents) = repitch_semitone_and_cents(ratio);
        let snapped_key = shift_key_semitones(native_to_key, k);
        let (_, snapped_score) = score_camelot_pair(ka, snapped_key);
        if cents.abs() <= style.compatibility.tempo_policy.max_cents_off_semitone
            && snapped_score >= rule.min_harmonic_score
        {
            repairs.push(LintAutoRepair::ToggleKeyLockOffSnap {
                target_bpm: input.to_target_bpm,
                new_key: Some(snapped_key),
            });
        } else {
            for semitone in [-1_i8, 1_i8] {
                let candidate_key = shift_key_semitones(native_to_key, semitone);
                let (_, cand_score) = score_camelot_pair(ka, candidate_key);
                if cand_score >= rule.min_harmonic_score {
                    let snap_bpm = exact_semitone_snap_bpm(input.to.bpm, 1.0, semitone);
                    repairs.push(LintAutoRepair::InsertBpmGlideToSnap { to_bpm: snap_bpm });
                    break;
                }
            }
        }
    }
    repairs.push(LintAutoRepair::FindOneHopBridge);

    if input.from.outro_atonal {
        repairs.push(LintAutoRepair::TrimOverlapToAtonalOutro {
            new_overlap_beats: (input.transition.overlap_beats / 2).max(16),
        });
    }

    Some(LintDiagnostic {
        code: LintCode::E004HarmonicClash,
        severity: rule.severity,
        message: format!(
            "Harmonic clash ({relation}): {} -> {} scored {score:.2} < minimum {:.2}.",
            ka.camelot(),
            kb.camelot(),
            rule.min_harmonic_score
        ),
        start_rel_beat: Some(0),
        end_rel_beat: Some(input.transition.overlap_beats.saturating_sub(1)),
        offending_beats: input.transition.overlap_beats,
        auto_repairs: repairs,
    })
}

fn check_e005_pitch_or_detune_limit(
    input: &TransitionLintInput<'_>,
    style: &StyleProfile,
) -> Option<LintDiagnostic> {
    let rule = &style.lint_profile.e005_pitch_or_detune_limit;
    if !input.to.bpm.is_finite()
        || input.to.bpm <= 0.0
        || !input.to_target_bpm.is_finite()
        || input.to_target_bpm <= 0.0
    {
        return None;
    }

    let multipliers: &[f32] = if style.compatibility.tempo_policy.allow_half_double_time
        || input.transition.mode == TransitionMode::HalfDoubleTime
    {
        &[1.0, 0.5, 2.0]
    } else {
        &[1.0]
    };

    // Choose multiplier minimizing relative stretch.
    let (best_mult, best_delta) = multipliers
        .iter()
        .copied()
        .map(|m| (m, ((input.to_target_bpm / (input.to.bpm * m)) - 1.0).abs()))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((1.0, 0.0));

    match input.to_pitch_mode {
        PitchMode::KeyLockOn => {
            if best_delta <= rule.max_key_lock_on_pct {
                return None;
            }
            let mut repairs = vec![LintAutoRepair::ConvertToTempoGlide {
                from_bpm: input.from_eff_bpm,
                to_bpm: input.to.bpm * best_mult,
            }];
            if style.compatibility.tempo_policy.allow_key_lock_off_snap {
                repairs.push(LintAutoRepair::SwitchPitchMode {
                    use_key_lock_off: true,
                });
            }
            repairs.push(LintAutoRepair::FindOneHopBridge);

            Some(LintDiagnostic {
                code: LintCode::E005PitchOrDetuneLimit,
                severity: rule.severity,
                message: format!(
                    "Key Lock ON tempo stretch {:.2}% exceeds limit {:.2}%.",
                    best_delta * 100.0,
                    rule.max_key_lock_on_pct * 100.0
                ),
                start_rel_beat: Some(0),
                end_rel_beat: Some(input.transition.overlap_beats.saturating_sub(1)),
                offending_beats: input.transition.overlap_beats,
                auto_repairs: repairs,
            })
        }
        PitchMode::KeyLockOff {
            semitone_shift,
            detune_cents,
        } => {
            let abs_st = semitone_shift.unsigned_abs();
            let detune_violation = detune_cents.abs() > rule.max_detune_cents;
            let semitone_violation = abs_st > rule.max_semitones
                || (input.to.vocal_class == VocalClass::Lead && abs_st >= 2);

            if !detune_violation && !semitone_violation {
                return None;
            }

            let snap_bpm = exact_semitone_snap_bpm(
                input.to.bpm,
                best_mult,
                semitone_shift.clamp(
                    -i8::try_from(rule.max_semitones).unwrap_or(1),
                    i8::try_from(rule.max_semitones).unwrap_or(1),
                ),
            );
            let mut repairs = vec![
                LintAutoRepair::SwitchPitchMode {
                    use_key_lock_off: false,
                },
                LintAutoRepair::NudgeBpmToCleanSnap { snap_bpm },
            ];
            if semitone_violation {
                repairs.push(LintAutoRepair::FindOneHopBridge);
            }

            let reason = if detune_violation {
                format!(
                    "Key Lock OFF falls in quarter-tone dead zone ({detune_cents:+.1}¢, max ±{:.1}¢).",
                    rule.max_detune_cents
                )
            } else {
                format!(
                    "Key Lock OFF shift {semitone_shift:+} st exceeds limit ±{} st (or lead vocal guard).",
                    rule.max_semitones
                )
            };

            Some(LintDiagnostic {
                code: LintCode::E005PitchOrDetuneLimit,
                severity: rule.severity,
                message: reason,
                start_rel_beat: Some(0),
                end_rel_beat: Some(input.transition.overlap_beats.saturating_sub(1)),
                offending_beats: input.transition.overlap_beats,
                auto_repairs: repairs,
            })
        }
    }
}

fn check_w006_energy_cliff(
    input: &TransitionLintInput<'_>,
    style: &StyleProfile,
) -> Option<LintDiagnostic> {
    if input.is_act_boundary || input.to.functional_role == Some(FunctionalRole::Breather) {
        return None;
    }
    let rule = &style.lint_profile.w006_energy_cliff;
    let e_a = energy_100_to_1_10(input.from.energy_overall);
    let e_b = energy_100_to_1_10(input.to.energy_overall);
    let delta = (e_b - e_a).abs();
    if delta <= rule.max_energy_delta_1_10 {
        return None;
    }

    Some(LintDiagnostic {
        code: LintCode::W006EnergyCliff,
        severity: rule.severity,
        message: format!(
            "Abrupt energy cliff: {e_a:.1} -> {e_b:.1} (delta {delta:.1} > max {:.1}).",
            rule.max_energy_delta_1_10
        ),
        start_rel_beat: None,
        end_rel_beat: None,
        offending_beats: 0,
        auto_repairs: vec![
            LintAutoRepair::InsertEnergyBridgeTrack,
            LintAutoRepair::MarkIntentionalActBreak,
        ],
    })
}

fn check_w007_tail_overrun(
    input: &TransitionLintInput<'_>,
    style: &StyleProfile,
) -> Option<LintDiagnostic> {
    let rule = &style.lint_profile.w007_tail_overrun;
    let tr = input.transition;
    let out_needed = tr
        .outgoing_start_beat
        .saturating_add(tr.overlap_beats)
        .saturating_add(u32::from(rule.min_post_out_buffer_beats));
    let out_overrun = tr.outro_loop.is_none() && out_needed > input.from.total_beats;

    let in_needed = tr.incoming_start_beat.saturating_add(tr.overlap_beats);
    let in_overrun = in_needed > input.to.total_beats;

    if !out_overrun && !in_overrun {
        return None;
    }

    let mut repairs = Vec::new();
    if out_overrun {
        let deficit = out_needed.saturating_sub(input.from.total_beats);
        let loop_start = tr
            .outgoing_start_beat
            .min(input.from.total_beats.saturating_sub(16));
        repairs.push(LintAutoRepair::EnableOutroActiveLoop {
            start_beat: (loop_start / 4) * 4,
            length_beats: 16,
        });
        repairs.push(LintAutoRepair::ShiftOutgoingStartEarlier {
            delta_beats: deficit.div_ceil(4) * 4,
        });
    }

    Some(LintDiagnostic {
        code: LintCode::W007TailOverrun,
        severity: rule.severity,
        message: match (out_overrun, in_overrun) {
            (true, true) => {
                "Both outgoing tail headroom and incoming track duration overrun transition length."
                    .to_owned()
            }
            (true, false) => format!(
                "Outgoing tail overrun: needs beat {out_needed} (incl. {} buffer) but track ends at beat {} without an outro loop.",
                rule.min_post_out_buffer_beats, input.from.total_beats
            ),
            (false, true) => format!(
                "Incoming track overrun: overlap ends at beat {in_needed} past track length {}.",
                input.to.total_beats
            ),
            (false, false) => String::new(),
        },
        start_rel_beat: Some(tr.overlap_beats.saturating_sub(1)),
        end_rel_beat: Some(tr.overlap_beats.saturating_sub(1)),
        offending_beats: 1,
        auto_repairs: repairs,
    })
}

fn outgoing_beat_at(tr: &CompiledTransition, rel_beat: u32) -> u32 {
    if let Some(loop_spec) = &tr.outro_loop {
        let len = u32::from(loop_spec.length_beats).max(1);
        let abs_beat = tr.outgoing_start_beat.saturating_add(rel_beat);
        if abs_beat >= loop_spec.outgoing_start_beat && rel_beat < loop_spec.exit_at_rel_beat {
            let offset = (abs_beat - loop_spec.outgoing_start_beat) % len;
            return loop_spec.outgoing_start_beat.saturating_add(offset);
        }
    }
    tr.outgoing_start_beat.saturating_add(rel_beat)
}

fn is_vocal_active_at_beat(
    track: &LintTrackContext<'_>,
    beat_index: u32,
    rule: &crate::profile::VocalClashRule,
) -> bool {
    if let Some(pvdi) = track.vocal_presence
        && pvdi_peak_level_at_beat(track, pvdi, beat_index) >= rule.pvdi_min_level
    {
        return true;
    }

    if let Some(frame) = track.beat_features.get(beat_index as usize) {
        let mid_db = beat_feature_u8_to_db(frame.mid_vocal);
        if mid_db >= rule.mel_mid_db && frame.vocal_prob >= rule.min_vocal_prob {
            return true;
        }
        return false;
    }

    // Fallback when neither PVDI nor per-beat 128-Mel features are present.
    track
        .phrases
        .iter()
        .find(|p| beat_index >= p.start_beat && beat_index < p.end_beat)
        .is_some_and(|p| p.vocal_class == VocalClass::Lead)
}

fn is_sub_bass_active_at_beat(track: &LintTrackContext<'_>, beat_index: u32) -> bool {
    if let Some(frame) = track.beat_features.get(beat_index as usize) {
        return beat_feature_u8_to_db(frame.sub_bass) > -18.0;
    }
    track
        .phrases
        .iter()
        .find(|p| beat_index >= p.start_beat && beat_index < p.end_beat)
        .is_some_and(|p| {
            let bass_db = -48.0 + (f32::from(p.bass_energy) / 100.0) * 48.0;
            bass_db > -18.0
        })
}

fn pvdi_peak_level_at_beat(
    track: &LintTrackContext<'_>,
    pvdi: &VocalPresence,
    beat_index: u32,
) -> u8 {
    if pvdi.levels.is_empty() || pvdi.hop_samples == 0 || pvdi.sample_rate_hz == 0 {
        return 0;
    }
    let (start_ms, end_ms) = beat_time_span_ms(track, beat_index);
    let sr = u64::from(pvdi.sample_rate_hz);
    let hop = u64::from(pvdi.hop_samples);
    let start_idx =
        usize::try_from((u64::from(start_ms) * sr) / (hop * 1_000)).unwrap_or(usize::MAX);
    let end_idx = usize::try_from((u64::from(end_ms) * sr) / (hop * 1_000))
        .unwrap_or(usize::MAX)
        .max(start_idx.saturating_add(1))
        .min(pvdi.levels.len());
    if start_idx >= pvdi.levels.len() {
        return 0;
    }
    pvdi.levels[start_idx..end_idx]
        .iter()
        .copied()
        .max()
        .unwrap_or(0)
}

fn beat_time_span_ms(track: &LintTrackContext<'_>, beat_index: u32) -> (u32, u32) {
    let idx = beat_index as usize;
    if let Some(grid) = track.beat_grid
        && let Some(entry) = grid.entries.get(idx)
    {
        let start = entry.time_ms;
        let end = grid.entries.get(idx + 1).map_or_else(
            || {
                let beat_ms = if entry.bpm_x100 > 0 {
                    6_000_000 / u32::from(entry.bpm_x100)
                } else {
                    500
                };
                start.saturating_add(beat_ms)
            },
            |next| next.time_ms.max(start + 1),
        );
        return (start, end);
    }

    let beat_ms = if track.bpm.is_finite() && track.bpm > 0.0 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (60_000.0 / track.bpm).round() as u32
        }
    } else {
        500
    };
    let start = beat_index.saturating_mul(beat_ms);
    (start, start.saturating_add(beat_ms))
}

fn check_anchor_phrase_alignment(
    track: &LintTrackContext<'_>,
    start_beat: u32,
    unit_bars: u32,
    allowed_offset_bars: &[u8],
) -> (bool, u32) {
    let is_downbeat = track
        .beat_grid
        .and_then(|grid| grid.entries.get(start_beat as usize))
        .copied()
        .map_or_else(
            || start_beat.is_multiple_of(4),
            opendj_core::BeatEntry::is_downbeat,
        );

    let unit_beats = unit_bars.saturating_mul(4).max(4);
    let nearest_boundary = if track.phrases.is_empty() {
        ((start_beat + unit_beats / 2) / unit_beats) * unit_beats
    } else if track.beat_grid.is_some() {
        // When a BeatGrid is explicitly supplied, match exact phrase beat indices if aligned,
        // otherwise snap to bar-aligned `start_bar * 4` so bar-indexed `TransitionRecipe`
        // repairs (`outgoing_beat / 4`) converge in a single step.
        track
            .phrases
            .iter()
            .map(|p| {
                if p.start_beat == start_beat {
                    p.start_beat
                } else {
                    p.start_bar.saturating_mul(4)
                }
            })
            .min_by_key(|&b| b.abs_diff(start_beat))
            .unwrap_or(0)
    } else {
        // Bar-space linting (`TransitionRecipe` compiles anchors as `start_bar * 4`): align
        // against `phrase.start_bar * 4` so real rekordbox tracks with pickup beats
        // (`phrase.start_beat % 4 != 0`) don't trigger false misalignment repair loops.
        track
            .phrases
            .iter()
            .map(|p| p.start_bar.saturating_mul(4))
            .min_by_key(|&b| b.abs_diff(start_beat))
            .unwrap_or(0)
    };

    if !is_downbeat {
        return (false, nearest_boundary);
    }

    let diff_beats = start_beat.abs_diff(nearest_boundary);
    if !diff_beats.is_multiple_of(4) {
        return (false, nearest_boundary);
    }
    let rem_bars = (diff_beats / 4) % unit_bars;
    let allowed = if allowed_offset_bars.is_empty() {
        rem_bars == 0
    } else {
        allowed_offset_bars
            .iter()
            .any(|&off| u32::from(off) == rem_bars)
    };

    (allowed, nearest_boundary)
}

fn is_window_atonal(
    track: &LintTrackContext<'_>,
    tr: &CompiledTransition,
    deck: TransitionDeck,
) -> bool {
    let flagged_atonal = match deck {
        TransitionDeck::Outgoing => track.outro_atonal,
        TransitionDeck::Incoming => track.intro_atonal,
    };
    if flagged_atonal {
        return true;
    }

    if !track.beat_features.is_empty() && tr.overlap_beats > 0 {
        let mut sum_tonal = 0_u64;
        let mut count = 0_u64;
        for rel_beat in 0..tr.overlap_beats {
            let beat = match deck {
                TransitionDeck::Outgoing => outgoing_beat_at(tr, rel_beat),
                TransitionDeck::Incoming => tr.incoming_start_beat.saturating_add(rel_beat),
            };
            if let Some(frame) = track.beat_features.get(beat as usize) {
                sum_tonal += u64::from(frame.tonal_strength);
                count += 1;
            }
        }
        if count > 0 {
            let mean_x1000 = (sum_tonal * 1_000) / (count * 255);
            return mean_x1000 < u64::from(ATONAL_TONAL_STRENGTH_THRESHOLD_X1000);
        }
    }

    track.tonal_strength_x1000 < ATONAL_TONAL_STRENGTH_THRESHOLD_X1000
}
