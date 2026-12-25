//! Physics-exact dual-mode BPM + Key Lock ON/OFF transition compatibility evaluator.
//!
//! Models real DJ hardware acoustics:
//! - Exact equal-temperament repitch pitch shift `delta_s = 12 * log2(r)` and residual detune
//!   `eps_cents = 1200 * log2(r) - 100 * k`.
//! - Exact `+7k mod 12` Camelot wheel rotation over [`opendj_core::MusicalKey`] preserving A/B mode.
//! - Quarter-tone dead-zone rejection (`|eps_cents| > max_cents_off_semitone`, default `25¢`).
//! - Half/double-time grid normalization (`B_ref = B_0 * m`, `m ∈ {0.5, 1.0, 2.0}`).
//! - Vocal formant guard (`|k| >= 2` rejected on [`VocalClass::Lead`], `-0.20 * |k|` penalty at `±1`).
//! - Atonal drum-tail exemption (`tonal_strength_x1000 < ATONAL_TONAL_STRENGTH_THRESHOLD_X1000` or
//!   explicit `outro_atonal` / `intro_atonal` flags).
//! - Optional asymmetric outro→intro embedding similarity with automatic weight renormalization
//!   when Stage-2 CLAP embeddings are absent (`vibe_score == None`).

use std::fmt;

use opendj_core::{
    ATONAL_TONAL_STRENGTH_THRESHOLD_X1000, FunctionalRole, MusicalKey, TrackMirFeatures,
    VocalClass, energy_100_to_1_10,
};
use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::profile::{CompatibilityPolicy, TransitionMode};

/// Threshold in cents within which a Key Lock OFF snap earns [`CompatibilityPolicy::key_lock_off_clean_bonus`].
pub const CLEAN_SNAP_BONUS_CENTS: f32 = 15.0;

/// Pitch/time-stretching strategy evaluated for the incoming deck.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum PitchMode {
    /// Master Tempo / Key Lock ON: pitch stays fixed at the native key while time-stretching.
    #[serde(rename = "key_lock_on")]
    KeyLockOn,
    /// Key Lock OFF (turntable repitch): platter speed shifts pitch cleanly by `semitone_shift`
    /// with residual `detune_cents` in `[-50.0, +50.0]`.
    #[serde(rename = "key_lock_off")]
    KeyLockOff {
        /// Nearest equal-temperament integer semitone shift `k = round(12 * log2(r))`.
        semitone_shift: i8,
        /// Residual detune from the snapped semitone in cents (`[-50.0, +50.0]`).
        detune_cents: f32,
    },
}

/// Harmonic relationship between two effective keys on the Camelot wheel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarmonicRelation {
    /// Identical key (`d = 0`, same A/B ring).
    SameKey,
    /// Relative major/minor (`d = 0`, opposite A/B ring).
    Relative,
    /// Adjacent Camelot hour (`±1`, same A/B ring).
    Adjacent,
    /// +2 hours clockwise energy boost (whole-tone lift, same A/B ring).
    #[serde(rename = "energy_boost_plus2")]
    EnergyBoostPlus2,
    /// +7 hours clockwise semitone lift (same A/B ring).
    #[serde(rename = "semitone_lift_plus7")]
    SemitoneLiftPlus7,
    /// Diagonal modal shift (`±1` hour, opposite A/B ring, 6/7 shared scale tones).
    DiagonalMoodShift,
    /// -2 hours energy drop (`+10` mod 12, same A/B ring).
    #[serde(rename = "energy_drop_minus2")]
    EnergyDropMinus2,
    /// Parallel major/minor (`+3` A→B or `-3` B→A, same tonic).
    ParallelMode,
    /// Exempt from key matching because the outgoing outro or incoming intro is percussion-only/atonal.
    AtonalExempt,
    /// One or both keys are unknown (`None`).
    Unknown,
    /// Harmonically incompatible keys.
    Clash,
}

impl HarmonicRelation {
    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SameKey => "same_key",
            Self::Relative => "relative",
            Self::Adjacent => "adjacent",
            Self::EnergyBoostPlus2 => "energy_boost_plus2",
            Self::SemitoneLiftPlus7 => "semitone_lift_plus7",
            Self::DiagonalMoodShift => "diagonal_mood_shift",
            Self::EnergyDropMinus2 => "energy_drop_minus2",
            Self::ParallelMode => "parallel_mode",
            Self::AtonalExempt => "atonal_exempt",
            Self::Unknown => "unknown",
            Self::Clash => "clash",
        }
    }
}

impl fmt::Display for HarmonicRelation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Zero-copy acoustic/metadata view of a track required for compatibility scoring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackCompatView<'a> {
    /// Native track tempo in BPM (must be finite and `> 0.0`).
    pub bpm: f32,
    /// Native musical key, if known.
    pub key: Option<MusicalKey>,
    /// Optional key-detection confidence (`0..=1000`).
    pub key_confidence_x1000: Option<u16>,
    /// Track-level tonal strength (`0..=1000`; `< 300` is treated as atonal percussion).
    pub tonal_strength_x1000: u16,
    /// Calibrated overall track energy (`1..=100`).
    pub energy_overall: u8,
    /// Track vocal density class.
    pub vocal_class: VocalClass,
    /// Groove swing ratio scaled by `1000` (`500` = straight, `580+` = swung).
    pub groove_swing_x1000: u16,
    /// Whether the intro mix-in window is percussion-only / atonal.
    pub intro_atonal: bool,
    /// Whether the outro mix-out window is percussion-only / atonal.
    pub outro_atonal: bool,
    /// Optional functional set role.
    pub functional_role: Option<FunctionalRole>,
    /// Optional L2-normalized Stage-2 CLAP intro embedding (`None` in Phase 1).
    pub intro_embedding: Option<&'a [f32]>,
    /// Optional L2-normalized Stage-2 CLAP outro embedding (`None` in Phase 1).
    pub outro_embedding: Option<&'a [f32]>,
}

impl TrackCompatView<'_> {
    /// Constructs a [`TrackCompatView`] directly from BPM, optional key, and [`TrackMirFeatures`].
    #[must_use]
    pub const fn from_mir(bpm: f32, key: Option<MusicalKey>, mir: &TrackMirFeatures) -> Self {
        Self {
            bpm,
            key,
            key_confidence_x1000: mir.key_confidence_x1000,
            tonal_strength_x1000: mir.tonal_strength_x1000,
            energy_overall: mir.energy_overall,
            vocal_class: mir.vocal_class,
            groove_swing_x1000: mir.groove_swing_x1000,
            intro_atonal: mir.intro_atonal,
            outro_atonal: mir.outro_atonal,
            functional_role: mir.functional_role,
            intro_embedding: None,
            outro_embedding: None,
        }
    }

    /// Returns `true` if the outgoing mix-out window is atonal/percussion-only.
    #[must_use]
    pub const fn is_outro_atonal(&self) -> bool {
        self.outro_atonal || self.tonal_strength_x1000 < ATONAL_TONAL_STRENGTH_THRESHOLD_X1000
    }

    /// Returns `true` if the incoming mix-in window is atonal/percussion-only.
    #[must_use]
    pub const fn is_intro_atonal(&self) -> bool {
        self.intro_atonal || self.tonal_strength_x1000 < ATONAL_TONAL_STRENGTH_THRESHOLD_X1000
    }

    /// Returns the swing ratio as a normalized float (`0.50` = straight).
    #[must_use]
    pub fn swing_ratio(&self) -> f32 {
        f32::from(self.groove_swing_x1000) / 1_000.0
    }

    /// Returns key detection confidence in `[0.0, 1.0]` (defaults to `1.0` when unset).
    #[must_use]
    pub fn key_confidence(&self) -> f32 {
        self.key_confidence_x1000
            .map_or(1.0, |c| f32::from(c.min(1_000)) / 1_000.0)
    }
}

/// Evaluation breakdown for a single pitch mode (`KeyLockOn` or `KeyLockOff`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeEval {
    /// Pitch/time-stretch mode used for this evaluation.
    pub pitch_mode: PitchMode,
    /// Selected mechanical transition mode.
    pub transition_mode: TransitionMode,
    /// Half/double-time multiplier (`0.5`, `1.0`, or `2.0`) applied to incoming native BPM.
    pub half_double_multiplier: f32,
    /// Effective target BPM evaluated for the incoming track.
    pub target_bpm: f32,
    /// Platter speed delta percentage `(r - 1.0) * 100.0`.
    pub tempo_delta_pct: f32,
    /// Effective sounding key after applying `pitch_mode`.
    pub effective_key: Option<MusicalKey>,
    /// Harmonic relationship against `from_eff_key`.
    pub harmonic_relation: HarmonicRelation,
    /// Whether this mode satisfies all policy feasibility constraints.
    pub feasible: bool,
    /// Weighted total compatibility score in `[0.0, 1.0]`.
    pub total_score: f32,
    /// Tempo cleanliness component in `[0.0, 1.0]`.
    pub tempo_score: f32,
    /// Harmonic compatibility component in `[0.0, 1.0]`.
    pub harmonic_score: f32,
    /// Optional Stage-2 asymmetric outro→intro CLAP vibe score in `[0.0, 1.0]`.
    pub vibe_score: Option<f32>,
    /// Energy contour alignment component in `[0.0, 1.0]`.
    pub energy_score: f32,
    /// Vocal safety component in `[0.0, 1.0]`.
    pub vocal_score: f32,
    /// Groove swing match component in `[0.0, 1.0]`.
    pub groove_score: f32,
    /// Functional role progression component in `[0.0, 1.0]`.
    pub role_score: f32,
    /// `true` if a Key Lock OFF quarter-tone detune was waived strictly for an atonal drum tail.
    pub atonal_tail_only_waiver: bool,
}

/// Complete dual-mode (`KeyLockOn` vs. `KeyLockOff`) compatibility verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DualModeEval {
    /// Winning evaluation (preferring feasible modes, then highest `total_score`).
    pub best: ModeEval,
    /// Key Lock ON evaluation (always computed).
    pub key_lock_on: ModeEval,
    /// Key Lock OFF repitch-snap evaluation (`None` when disabled by policy).
    pub key_lock_off: Option<ModeEval>,
    /// Human-readable DJ HUD badge (e.g., `"130.0 BPM • Key Lock OFF → 5B (-4¢)"`).
    pub summary_badge: String,
}

/// Rotates a [`MusicalKey`] by `semitones` equal-temperament half-steps using the exact
/// `+7k mod 12` Camelot circle-of-fifths bijection while preserving minor (`A`) vs. major (`B`).
///
/// For example, shifting `D` (`10B`) by `+1` semitone yields `Eb` (`5B`).
#[must_use]
pub const fn shift_key_semitones(key: MusicalKey, semitones: i8) -> MusicalKey {
    let hour = (key.index() / 2) as i32;
    let mode = key.index() & 1;
    let shifted_hour = (hour + 7 * (semitones as i32)).rem_euclid(12);
    // `rem_euclid(12)` is always in `0..=11`, so `shifted_hour * 2 + mode` is always in `0..=23`.
    #[allow(clippy::cast_sign_loss)]
    let next_index = (shifted_hour as usize) * 2 + (mode as usize);
    MusicalKey::ALL[next_index]
}

/// Scores a pair of effective musical keys on the Camelot wheel, returning both the symbolic
/// [`HarmonicRelation`] and a deterministic compatibility score in `[0.0, 1.0]`.
#[must_use]
pub const fn score_camelot_pair(a: MusicalKey, b: MusicalKey) -> (HarmonicRelation, f32) {
    let h_a = (a.index() / 2) as i32;
    let m_a = a.index() & 1;
    let h_b = (b.index() / 2) as i32;
    let m_b = b.index() & 1;

    let clockwise = (h_b - h_a).rem_euclid(12);
    let counterclockwise = 12 - clockwise;
    let dist = if clockwise < counterclockwise {
        clockwise
    } else {
        counterclockwise
    };

    if dist == 0 && m_a == m_b {
        (HarmonicRelation::SameKey, 1.00)
    } else if dist == 0 {
        (HarmonicRelation::Relative, 0.94)
    } else if dist == 1 && m_a == m_b {
        (HarmonicRelation::Adjacent, 0.92)
    } else if clockwise == 2 && m_a == m_b {
        (HarmonicRelation::EnergyBoostPlus2, 0.80)
    } else if clockwise == 7 && m_a == m_b {
        (HarmonicRelation::SemitoneLiftPlus7, 0.78)
    } else if dist == 1 {
        (HarmonicRelation::DiagonalMoodShift, 0.76)
    } else if clockwise == 10 && m_a == m_b {
        (HarmonicRelation::EnergyDropMinus2, 0.62)
    } else if (clockwise == 3 && m_a == 0 && m_b == 1) || (clockwise == 9 && m_a == 1 && m_b == 0) {
        (HarmonicRelation::ParallelMode, 0.58)
    } else {
        (HarmonicRelation::Clash, 0.15)
    }
}

/// Computes the exact turntable repitch semitone shift and residual detune in cents for a
/// platter speed ratio `ratio = target_bpm / (native_bpm * multiplier)`.
///
/// Returns `(semitone_shift, detune_cents)` where `detune_cents` lies in `[-50.0, +50.0]`.
#[must_use]
pub fn repitch_semitone_and_cents(ratio: f64) -> (i8, f32) {
    if !ratio.is_finite() || ratio <= 0.0 {
        return (0, 0.0);
    }
    let delta_semitones = 12.0 * ratio.log2();
    let delta_cents = 1_200.0 * ratio.log2();
    let rounded = delta_semitones.round().clamp(-127.0, 127.0);
    #[allow(clippy::cast_possible_truncation)]
    let k = rounded as i8;
    let residual_cents = delta_cents - 100.0 * f64::from(k);
    #[allow(clippy::cast_possible_truncation)]
    let detune_cents = residual_cents as f32;
    (k, detune_cents)
}

/// Computes the exact BPM that places `native_bpm * multiplier` at an exact integer semitone
/// shift (`0.0¢` detune).
#[must_use]
pub fn exact_semitone_snap_bpm(native_bpm: f32, multiplier: f32, semitones: i8) -> f32 {
    let base = f64::from(native_bpm) * f64::from(multiplier);
    let ratio = 2.0_f64.powf(f64::from(semitones) / 12.0);
    #[allow(clippy::cast_possible_truncation)]
    let bpm = (base * ratio) as f32;
    bpm
}

/// Evaluates both Key Lock ON and Key Lock OFF compatibility between an outgoing track (`from`)
/// playing at `from_eff_bpm` / `from_eff_key` and a candidate incoming track (`to`) at
/// `target_bpm` and `target_energy` (`1.0..=10.0`).
#[must_use]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn evaluate_dual_mode(
    from: &TrackCompatView<'_>,
    from_eff_bpm: f32,
    from_eff_key: Option<MusicalKey>,
    to: &TrackCompatView<'_>,
    target_bpm: f32,
    target_energy: f32,
    policy: &CompatibilityPolicy,
    allowed_modes: &[TransitionMode],
) -> DualModeEval {
    let multipliers: &[f32] = if policy.tempo_policy.allow_half_double_time {
        &[1.0, 0.5, 2.0]
    } else {
        &[1.0]
    };

    let vibe_score = compute_vibe_score(from.outro_embedding, to.intro_embedding);
    let vocal_score = score_vocal_safety(from.vocal_class, to.vocal_class, policy);
    let groove_score = score_groove_swing(from.swing_ratio(), to.swing_ratio(), policy);
    let energy_score = score_energy_match(to.energy_overall, target_energy);
    let role_score = score_role_flow(from.functional_role, to.functional_role);
    let atonal_window =
        policy.allow_atonal_cross_key && (from.is_outro_atonal() || to.is_intro_atonal());

    let shared = SharedSubScores {
        vibe_score,
        energy_score,
        vocal_score,
        groove_score,
        role_score,
        atonal_window,
    };

    let mut best_kl_on: Option<ModeEval> = None;
    for &m in multipliers {
        let candidate = eval_key_lock_on(
            from,
            from_eff_bpm,
            from_eff_key,
            to,
            target_bpm,
            m,
            policy,
            allowed_modes,
            shared,
        );
        if is_better_mode_eval(&candidate, best_kl_on.as_ref()) {
            best_kl_on = Some(candidate);
        }
    }

    // Fallback check: if beatmatched Key Lock ON is infeasible across all multipliers,
    // allow a configured tempo-reset mode (e.g., EchoOutCut / BackspinCut / BreakdownHardCut).
    let mut key_lock_on = best_kl_on.unwrap_or_else(|| {
        eval_key_lock_on(
            from,
            from_eff_bpm,
            from_eff_key,
            to,
            target_bpm,
            1.0,
            policy,
            allowed_modes,
            shared,
        )
    });

    if !key_lock_on.feasible
        && let Some(reset_mode) = first_allowed_reset_mode(policy, allowed_modes)
    {
        let reset_eval = eval_tempo_reset(from, from_eff_key, to, reset_mode, policy, shared);
        if is_better_mode_eval(&reset_eval, Some(&key_lock_on)) {
            key_lock_on = reset_eval;
        }
    }

    let key_lock_off = if policy.tempo_policy.allow_key_lock_off_snap {
        let mut best_off: Option<ModeEval> = None;
        for &m in multipliers {
            let candidate = eval_key_lock_off(
                from,
                from_eff_bpm,
                from_eff_key,
                to,
                target_bpm,
                m,
                policy,
                allowed_modes,
                shared,
            );
            if is_better_mode_eval(&candidate, best_off.as_ref()) {
                best_off = Some(candidate);
            }
        }
        best_off
    } else {
        None
    };

    let best = match &key_lock_off {
        Some(off) if is_better_mode_eval(off, Some(&key_lock_on)) => off.clone(),
        _ => key_lock_on.clone(),
    };

    let summary_badge = format_summary_badge(&best, policy);

    debug!(
        pitch_mode = ?best.pitch_mode,
        transition_mode = %best.transition_mode,
        target_bpm = best.target_bpm,
        effective_key = ?best.effective_key.map(MusicalKey::camelot),
        harmonic_relation = %best.harmonic_relation,
        feasible = best.feasible,
        total_score = best.total_score,
        badge = %summary_badge,
        "evaluated dual-mode transition compatibility"
    );

    DualModeEval {
        best,
        key_lock_on,
        key_lock_off,
        summary_badge,
    }
}

#[derive(Debug, Clone, Copy)]
struct SharedSubScores {
    vibe_score: Option<f32>,
    energy_score: f32,
    vocal_score: f32,
    groove_score: f32,
    role_score: f32,
    atonal_window: bool,
}

#[allow(clippy::too_many_arguments)]
fn eval_key_lock_on(
    from: &TrackCompatView<'_>,
    from_eff_bpm: f32,
    from_eff_key: Option<MusicalKey>,
    to: &TrackCompatView<'_>,
    target_bpm: f32,
    multiplier: f32,
    policy: &CompatibilityPolicy,
    allowed_modes: &[TransitionMode],
    shared: SharedSubScores,
) -> ModeEval {
    let valid_bpms =
        to.bpm.is_finite() && to.bpm > 0.0 && target_bpm.is_finite() && target_bpm > 0.0;
    let b_ref = f64::from(to.bpm) * f64::from(multiplier);
    let ratio = if valid_bpms && b_ref > 0.0 {
        f64::from(target_bpm) / b_ref
    } else {
        0.0
    };
    #[allow(clippy::cast_possible_truncation)]
    let delta = (ratio - 1.0) as f32;
    let max_pct = policy.tempo_policy.max_beatmatch_pct;
    let feasible = valid_bpms && delta.abs() <= max_pct;

    let tempo_score = if feasible {
        let norm = delta / max_pct;
        (1.0 - 0.35 * norm * norm).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let effective_key = to.key;
    let (harmonic_relation, harmonic_score) = compute_harmonic_score(
        from,
        from_eff_key,
        to,
        effective_key,
        policy,
        shared.atonal_window,
    );

    let transition_mode =
        select_beatmatched_mode(from_eff_bpm, target_bpm, multiplier, policy, allowed_modes);

    let total_score = combine_weighted_score(policy, tempo_score, harmonic_score, shared, 0.0);

    ModeEval {
        pitch_mode: PitchMode::KeyLockOn,
        transition_mode,
        half_double_multiplier: multiplier,
        target_bpm,
        tempo_delta_pct: delta * 100.0,
        effective_key,
        harmonic_relation,
        feasible,
        total_score,
        tempo_score,
        harmonic_score,
        vibe_score: shared.vibe_score,
        energy_score: shared.energy_score,
        vocal_score: shared.vocal_score,
        groove_score: shared.groove_score,
        role_score: shared.role_score,
        atonal_tail_only_waiver: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_key_lock_off(
    from: &TrackCompatView<'_>,
    from_eff_bpm: f32,
    from_eff_key: Option<MusicalKey>,
    to: &TrackCompatView<'_>,
    target_bpm: f32,
    multiplier: f32,
    policy: &CompatibilityPolicy,
    allowed_modes: &[TransitionMode],
    shared: SharedSubScores,
) -> ModeEval {
    let valid_bpms =
        to.bpm.is_finite() && to.bpm > 0.0 && target_bpm.is_finite() && target_bpm > 0.0;
    let b_ref = f64::from(to.bpm) * f64::from(multiplier);
    let ratio = if valid_bpms && b_ref > 0.0 {
        f64::from(target_bpm) / b_ref
    } else {
        0.0
    };
    #[allow(clippy::cast_possible_truncation)]
    let delta = (ratio - 1.0) as f32;
    let (semitone_shift, detune_cents) = repitch_semitone_and_cents(ratio);
    let abs_k = semitone_shift.unsigned_abs();
    let tp = &policy.tempo_policy;

    let in_tune = detune_cents.abs() <= tp.max_cents_off_semitone;
    let within_pct = delta.abs() <= tp.max_key_lock_off_pct;
    let within_semitones = abs_k <= tp.max_key_lock_off_semitones;
    let vocal_formant_blocked = to.vocal_class == VocalClass::Lead && abs_k >= 2;
    let atonal_tail_only_waiver = !in_tune && shared.atonal_window;

    let feasible = valid_bpms
        && within_pct
        && within_semitones
        && !vocal_formant_blocked
        && (in_tune || atonal_tail_only_waiver);

    let mut tempo_score = if !feasible {
        0.0
    } else if atonal_tail_only_waiver {
        // Drum-tail waiver keeps score bounded and below clean in-tune snaps.
        0.65 * (1.0 - 0.12 * f32::from(abs_k))
    } else {
        let cents_norm = detune_cents / tp.max_cents_off_semitone;
        (1.0 - 0.60 * cents_norm * cents_norm) * (1.0 - 0.12 * f32::from(abs_k))
    };

    if feasible && to.vocal_class == VocalClass::Lead && abs_k == 1 {
        tempo_score = (tempo_score - 0.20 * f32::from(abs_k)).max(0.0);
    }
    tempo_score = tempo_score.clamp(0.0, 1.0);

    let effective_key = to.key.map(|k| shift_key_semitones(k, semitone_shift));
    let (harmonic_relation, harmonic_score) = compute_harmonic_score(
        from,
        from_eff_key,
        to,
        effective_key,
        policy,
        shared.atonal_window,
    );

    let transition_mode =
        select_beatmatched_mode(from_eff_bpm, target_bpm, multiplier, policy, allowed_modes);

    let clean_bonus =
        if feasible && !atonal_tail_only_waiver && detune_cents.abs() <= CLEAN_SNAP_BONUS_CENTS {
            policy.key_lock_off_clean_bonus
        } else {
            0.0
        };

    let total_score =
        combine_weighted_score(policy, tempo_score, harmonic_score, shared, clean_bonus);

    ModeEval {
        pitch_mode: PitchMode::KeyLockOff {
            semitone_shift,
            detune_cents,
        },
        transition_mode,
        half_double_multiplier: multiplier,
        target_bpm,
        tempo_delta_pct: delta * 100.0,
        effective_key,
        harmonic_relation,
        feasible,
        total_score,
        tempo_score,
        harmonic_score,
        vibe_score: shared.vibe_score,
        energy_score: shared.energy_score,
        vocal_score: shared.vocal_score,
        groove_score: shared.groove_score,
        role_score: shared.role_score,
        atonal_tail_only_waiver,
    }
}

fn eval_tempo_reset(
    from: &TrackCompatView<'_>,
    from_eff_key: Option<MusicalKey>,
    to: &TrackCompatView<'_>,
    reset_mode: TransitionMode,
    policy: &CompatibilityPolicy,
    shared: SharedSubScores,
) -> ModeEval {
    let valid_bpm = to.bpm.is_finite() && to.bpm > 0.0;
    let effective_key = to.key;
    let (harmonic_relation, raw_harmonic) = compute_harmonic_score(
        from,
        from_eff_key,
        to,
        effective_key,
        policy,
        shared.atonal_window,
    );
    // Tempo-reset transitions decouple harmonic overlap, lifting severe key clash floor.
    let harmonic_score = raw_harmonic.max(0.70);
    let tempo_score = if valid_bpm { 0.80 } else { 0.0 };

    let total_score = combine_weighted_score(policy, tempo_score, harmonic_score, shared, 0.0);

    ModeEval {
        pitch_mode: PitchMode::KeyLockOn,
        transition_mode: reset_mode,
        half_double_multiplier: 1.0,
        target_bpm: to.bpm,
        tempo_delta_pct: 0.0,
        effective_key,
        harmonic_relation,
        feasible: valid_bpm,
        total_score,
        tempo_score,
        harmonic_score,
        vibe_score: shared.vibe_score,
        energy_score: shared.energy_score,
        vocal_score: shared.vocal_score,
        groove_score: shared.groove_score,
        role_score: shared.role_score,
        atonal_tail_only_waiver: false,
    }
}

fn first_allowed_reset_mode(
    policy: &CompatibilityPolicy,
    allowed_modes: &[TransitionMode],
) -> Option<TransitionMode> {
    allowed_modes
        .iter()
        .copied()
        .find(|mode| policy.tempo_policy.is_tempo_reset_mode(*mode))
}

fn select_beatmatched_mode(
    from_eff_bpm: f32,
    target_bpm: f32,
    multiplier: f32,
    policy: &CompatibilityPolicy,
    allowed_modes: &[TransitionMode],
) -> TransitionMode {
    if (multiplier - 1.0).abs() > f32::EPSILON
        && allowed_modes.contains(&TransitionMode::HalfDoubleTime)
    {
        return TransitionMode::HalfDoubleTime;
    }
    if policy.tempo_policy.allow_bpm_glide
        && (target_bpm - from_eff_bpm).abs() >= 1.5
        && allowed_modes.contains(&TransitionMode::TempoGlide)
    {
        return TransitionMode::TempoGlide;
    }
    for &preferred in &[
        TransitionMode::DoubleDrop,
        TransitionMode::BeatmatchedBlend,
        TransitionMode::LoopBridge,
        TransitionMode::QuickPhraseCut,
        TransitionMode::TempoGlide,
    ] {
        if allowed_modes.contains(&preferred) {
            return preferred;
        }
    }
    allowed_modes
        .first()
        .copied()
        .unwrap_or(TransitionMode::BeatmatchedBlend)
}

fn is_better_mode_eval(candidate: &ModeEval, current: Option<&ModeEval>) -> bool {
    let Some(existing) = current else {
        return true;
    };
    if candidate.feasible != existing.feasible {
        return candidate.feasible;
    }
    if (candidate.total_score - existing.total_score).abs() > 1e-6 {
        return candidate.total_score > existing.total_score;
    }
    // Prefer native 1.0x multiplier over half/double-time on exact ties.
    let cand_native = (candidate.half_double_multiplier - 1.0).abs() < f32::EPSILON;
    let exist_native = (existing.half_double_multiplier - 1.0).abs() < f32::EPSILON;
    cand_native && !exist_native
}

fn compute_harmonic_score(
    from: &TrackCompatView<'_>,
    from_eff_key: Option<MusicalKey>,
    to: &TrackCompatView<'_>,
    to_eff_key: Option<MusicalKey>,
    policy: &CompatibilityPolicy,
    atonal_window: bool,
) -> (HarmonicRelation, f32) {
    let (mut relation, mut score) = match (from_eff_key, to_eff_key) {
        (Some(ka), Some(kb)) => {
            let (rel, raw) = score_camelot_pair(ka, kb);
            let conf = from.key_confidence().min(to.key_confidence());
            let blended = if conf < 0.5 {
                lerp(0.65, raw, conf / 0.5)
            } else {
                raw
            };
            (rel, blended)
        }
        _ => (HarmonicRelation::Unknown, 0.65),
    };

    if atonal_window && score < 0.85 {
        relation = HarmonicRelation::AtonalExempt;
        score = 0.85;
    }

    // Lower harmonic_strictness softens clash penalties without penalizing harmonic matches.
    let strictness = policy.harmonic_strictness.clamp(0.0, 1.0);
    if score < 0.75 {
        score = lerp(0.75, score, strictness);
    }

    (relation, score.clamp(0.0, 1.0))
}

fn compute_vibe_score(outro_emb: Option<&[f32]>, intro_emb: Option<&[f32]>) -> Option<f32> {
    let (a, b) = (outro_emb?, intro_emb?);
    if a.is_empty() || a.len() != b.len() {
        return None;
    }
    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom <= f32::EPSILON {
        return None;
    }
    let cos = (dot / denom).clamp(-1.0, 1.0);
    Some(f32::midpoint(1.0, cos))
}

fn score_vocal_safety(
    from_vocal: VocalClass,
    to_vocal: VocalClass,
    policy: &CompatibilityPolicy,
) -> f32 {
    match (from_vocal, to_vocal) {
        (VocalClass::Lead, VocalClass::Lead) => {
            if policy.allow_vocal_overlap {
                0.10
            } else {
                0.0
            }
        }
        (VocalClass::Lead, VocalClass::Chops) | (VocalClass::Chops, VocalClass::Lead) => 0.55,
        (VocalClass::Chops, VocalClass::Chops) => 0.75,
        _ => 1.00,
    }
}

fn score_groove_swing(from_swing: f32, to_swing: f32, policy: &CompatibilityPolicy) -> f32 {
    let delta = (from_swing - to_swing).abs();
    if policy.max_swing_delta <= f32::EPSILON {
        return if delta <= f32::EPSILON { 1.0 } else { 0.0 };
    }
    let norm = delta / policy.max_swing_delta;
    (1.0 - norm * norm).clamp(0.0, 1.0)
}

fn score_energy_match(to_energy_overall: u8, target_energy_1_10: f32) -> f32 {
    let actual = energy_100_to_1_10(to_energy_overall);
    let target = if target_energy_1_10.is_finite() {
        target_energy_1_10.clamp(1.0, 10.0)
    } else {
        actual
    };
    let diff = (actual - target).abs();
    let norm = diff / 4.5;
    (1.0 - norm * norm).clamp(0.0, 1.0)
}

fn score_role_flow(from_role: Option<FunctionalRole>, to_role: Option<FunctionalRole>) -> f32 {
    match (from_role, to_role) {
        (Some(FunctionalRole::Opener), Some(FunctionalRole::Roller | FunctionalRole::Bridge))
        | (
            Some(FunctionalRole::Roller),
            Some(FunctionalRole::Roller | FunctionalRole::PeakWeapon | FunctionalRole::Bridge),
        )
        | (
            Some(FunctionalRole::PeakWeapon),
            Some(FunctionalRole::Breather | FunctionalRole::Roller | FunctionalRole::Bridge),
        )
        | (
            Some(FunctionalRole::Breather),
            Some(FunctionalRole::Roller | FunctionalRole::Opener | FunctionalRole::Bridge),
        )
        | (Some(FunctionalRole::Bridge), Some(_)) => 0.95,
        (Some(FunctionalRole::Opener), Some(FunctionalRole::Opener)) => 0.85,
        (Some(FunctionalRole::Breather), Some(FunctionalRole::PeakWeapon)) => 0.65,
        (Some(FunctionalRole::PeakWeapon), Some(FunctionalRole::PeakWeapon)) => 0.60,
        (Some(FunctionalRole::Opener), Some(FunctionalRole::PeakWeapon)) => 0.55,
        (Some(FunctionalRole::PeakWeapon), Some(FunctionalRole::Opener)) => 0.50,
        _ => 0.75,
    }
}

/// Computes normalized active compatibility weights summing to `1.0`, automatically excluding
/// `w_vibe_embedding` when `has_vibe == false`.
#[must_use]
pub fn normalized_weights(policy: &CompatibilityPolicy, has_vibe: bool) -> [f32; 7] {
    let raw = [
        policy.w_tempo.max(0.0),
        policy.w_harmonic.max(0.0),
        if has_vibe {
            policy.w_vibe_embedding.max(0.0)
        } else {
            0.0
        },
        policy.w_energy_match.max(0.0),
        policy.w_vocal_safety.max(0.0),
        policy.w_groove_swing.max(0.0),
        policy.w_role_flow.max(0.0),
    ];
    let sum: f32 = raw.iter().sum();
    if sum <= f32::EPSILON {
        let active_count = if has_vibe { 7.0 } else { 6.0 };
        let w = 1.0 / active_count;
        return [w, w, if has_vibe { w } else { 0.0 }, w, w, w, w];
    }
    [
        raw[0] / sum,
        raw[1] / sum,
        raw[2] / sum,
        raw[3] / sum,
        raw[4] / sum,
        raw[5] / sum,
        raw[6] / sum,
    ]
}

fn combine_weighted_score(
    policy: &CompatibilityPolicy,
    tempo_score: f32,
    harmonic_score: f32,
    shared: SharedSubScores,
    bonus: f32,
) -> f32 {
    let w = normalized_weights(policy, shared.vibe_score.is_some());
    let vibe = shared.vibe_score.unwrap_or(0.0);
    let weighted = w[0] * tempo_score
        + w[1] * harmonic_score
        + w[2] * vibe
        + w[3] * shared.energy_score
        + w[4] * shared.vocal_score
        + w[5] * shared.groove_score
        + w[6] * shared.role_score;
    (weighted + bonus).clamp(0.0, 1.0)
}

fn format_summary_badge(eval: &ModeEval, policy: &CompatibilityPolicy) -> String {
    let mult_suffix = if (eval.half_double_multiplier - 2.0).abs() < 0.01 {
        " (2×)"
    } else if (eval.half_double_multiplier - 0.5).abs() < 0.01 {
        " (½×)"
    } else {
        ""
    };

    if policy
        .tempo_policy
        .is_tempo_reset_mode(eval.transition_mode)
    {
        return match eval.effective_key {
            Some(key) => format!(
                "{:.1} BPM • Tempo Reset ({}) → {}",
                eval.target_bpm,
                eval.transition_mode,
                key.camelot()
            ),
            None => format!(
                "{:.1} BPM • Tempo Reset ({})",
                eval.target_bpm, eval.transition_mode
            ),
        };
    }

    match eval.pitch_mode {
        PitchMode::KeyLockOn => match eval.effective_key {
            Some(key) => format!(
                "{:.1} BPM{mult_suffix} • Key Lock ON → {}",
                eval.target_bpm,
                key.camelot()
            ),
            None => format!("{:.1} BPM{mult_suffix} • Key Lock ON", eval.target_bpm),
        },
        PitchMode::KeyLockOff { detune_cents, .. } => {
            #[allow(clippy::cast_possible_truncation)]
            let rounded = detune_cents.round() as i32;
            let cents_str = if rounded == 0 {
                "0¢".to_owned()
            } else {
                format!("{rounded:+}¢")
            };
            let tail_note = if eval.atonal_tail_only_waiver {
                " [drum tail]"
            } else {
                ""
            };
            match eval.effective_key {
                Some(key) => format!(
                    "{:.1} BPM{mult_suffix} • Key Lock OFF → {} ({cents_str}){tail_note}",
                    eval.target_bpm,
                    key.camelot()
                ),
                None => format!(
                    "{:.1} BPM{mult_suffix} • Key Lock OFF ({cents_str}){tail_note}",
                    eval.target_bpm
                ),
            }
        }
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{
        exact_semitone_snap_bpm, normalized_weights, repitch_semitone_and_cents,
        shift_key_semitones,
    };
    use crate::profile::StyleProfile;
    use opendj_core::MusicalKey;

    proptest! {
        #[test]
        fn camelot_rotation_is_bijection_and_invertible(
            key_idx in 0_u8..24_u8,
            semitones in -12_i8..=12_i8,
        ) {
            let key = MusicalKey::ALL[usize::from(key_idx)];
            let shifted = shift_key_semitones(key, semitones);
            let round_trip = shift_key_semitones(shifted, -semitones);
            prop_assert_eq!(round_trip, key);
            prop_assert_eq!(shifted.is_minor(), key.is_minor());
            // Adding 12 semitones (one octave) must be the identity rotation.
            let octave_shifted = shift_key_semitones(key, 12);
            prop_assert_eq!(octave_shifted, key);
        }

        #[test]
        fn repitch_cents_always_bounded_and_exact_snap_zero_detune(
            native_bpm in 60.0_f32..190.0_f32,
            semitones in -2_i8..=2_i8,
        ) {
            let snap_bpm = exact_semitone_snap_bpm(native_bpm, 1.0, semitones);
            let ratio = f64::from(snap_bpm) / f64::from(native_bpm);
            let (k, cents) = repitch_semitone_and_cents(ratio);
            prop_assert_eq!(k, semitones);
            prop_assert!(cents.abs() < 0.05, "expected near-0 cents detune, got {cents}");
        }

        #[test]
        fn normalized_weights_always_sum_to_one(
            w_tempo in 0.0_f32..10.0_f32,
            w_harmonic in 0.0_f32..10.0_f32,
            w_vibe in 0.0_f32..10.0_f32,
            w_energy in 0.0_f32..10.0_f32,
            w_vocal in 0.0_f32..10.0_f32,
            w_groove in 0.0_f32..10.0_f32,
            w_role in 0.0_f32..10.0_f32,
            has_vibe in any::<bool>(),
        ) {
            let mut policy = StyleProfile::house_marathon().compatibility;
            policy.w_tempo = w_tempo;
            policy.w_harmonic = w_harmonic;
            policy.w_vibe_embedding = w_vibe;
            policy.w_energy_match = w_energy;
            policy.w_vocal_safety = w_vocal;
            policy.w_groove_swing = w_groove;
            policy.w_role_flow = w_role;

            let weights = normalized_weights(&policy, has_vibe);
            let sum: f32 = weights.iter().sum();
            prop_assert!((sum - 1.0).abs() < 1e-4, "weights must sum to 1.0, got {sum}");
            if !has_vibe {
                prop_assert_eq!(weights[2].to_bits(), 0.0_f32.to_bits());
            }
            for w in weights {
                prop_assert!((0.0..=1.0001).contains(&w));
            }
        }
    }
}
