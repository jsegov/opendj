use std::collections::HashSet;
use std::error::Error;
use std::fmt::Display;
use std::str::FromStr;

use opendj_core::{
    ATONAL_TONAL_STRENGTH_THRESHOLD_X1000, BeatAnalysisMode, BeatEntry, BeatFeatureFrame, BeatGrid,
    Cue, CueColor, CueSlot, DeckAutomationParam, FunctionalRole, LoopFraction, MemoryCueColor,
    MusicalKey, PhraseLabel, RampCurve, TrackId, TrackMirFeatures, TrackPhrase, VocalClass,
    VocalPresence,
};
use opendj_planner::{
    BakeItemStatus, BakeResolution, BarExactOverride, BpmGlideSpec, CueCapCategory,
    CueTimingContext, EqLevel, FULL_KILL_DB, HardwareTargetProfile, HarmonicRelation,
    LintAutoRepair, LintCode, LintSeverity, LintTrackContext, OutroLoopSpec, OverrideSource,
    PitchMode, PlannerError, ProposedCue, ProposedCueKind, RecipeTrackContext, StyleProfile,
    TrackBakeInput, TrackCompatView, TransitionArchetype, TransitionDeck, TransitionLintInput,
    TransitionMode, TransitionRamp, TransitionRecipe, apply_lint_repair, compile_transition_recipe,
    evaluate_dual_mode, lint_transition, normalized_weights, preview_bake_cues,
    propose_default_recipes, propose_transition_cues, repitch_semitone_and_cents,
    resolve_bake_operations, score_camelot_pair, shift_key_semitones,
};
use proptest::prelude::*;
use serde::Serialize;
use serde::de::DeserializeOwned;
use uuid::Uuid;

type TestResult = Result<(), Box<dyn Error>>;

fn assert_wire_enum<T>(cases: &[(T, &str)]) -> TestResult
where
    T: Copy
        + PartialEq
        + std::fmt::Debug
        + Display
        + FromStr<Err = PlannerError>
        + Serialize
        + DeserializeOwned,
{
    for &(variant, expected) in cases {
        let json = serde_json::to_string(&variant)?;
        assert_eq!(json, format!("\"{expected}\""));
        let decoded: T = serde_json::from_str(&json)?;
        assert_eq!(decoded, variant);
        assert_eq!(variant.to_string(), expected);
        assert_eq!(T::from_str(expected)?, variant);
    }
    assert!(matches!(
        T::from_str("not_a_canonical_variant"),
        Err(PlannerError::InvalidEnumValue { .. })
    ));
    Ok(())
}

fn default_compat_view(bpm: f32, key: Option<MusicalKey>) -> TrackCompatView<'static> {
    TrackCompatView {
        bpm,
        key,
        key_confidence_x1000: Some(950),
        tonal_strength_x1000: 750,
        energy_overall: 65,
        vocal_class: VocalClass::Instrumental,
        groove_swing_x1000: 500,
        intro_atonal: false,
        outro_atonal: false,
        functional_role: Some(FunctionalRole::Roller),
        intro_embedding: None,
        outro_embedding: None,
    }
}

fn make_beat_grid(total_beats: u32, bpm_x100: u16) -> Result<BeatGrid, Box<dyn Error>> {
    let beat_ms = 6_000_000_u64 / u64::from(bpm_x100);
    let mut entries = Vec::with_capacity(total_beats as usize);
    for idx in 0..total_beats {
        let beat_num = u16::try_from((idx % 4) + 1)?;
        let time_ms = u32::try_from(u64::from(idx) * beat_ms)?;
        entries.push(BeatEntry::new(beat_num, bpm_x100, time_ms, 0)?);
    }
    Ok(BeatGrid::new(BeatAnalysisMode::Normal, entries)?)
}

fn make_phrase(
    phrase_index: u16,
    start_bar: u32,
    end_bar: u32,
    label: PhraseLabel,
    vocal_class: VocalClass,
) -> TrackPhrase {
    TrackPhrase {
        phrase_index,
        start_bar,
        end_bar,
        start_beat: start_bar * 4,
        end_beat: end_bar * 4,
        start_ms: start_bar * 2_000,
        end_ms: end_bar * 2_000,
        label,
        pssi_kind: 1,
        energy: 65,
        lufs_x100: -850,
        bass_energy: 80,
        mid_energy: 60,
        high_energy: 55,
        kick_presence: 85,
        vocal_ratio_x1000: match vocal_class {
            VocalClass::Instrumental => 0,
            VocalClass::Chops => 200,
            VocalClass::Lead => 800,
        },
        vocal_class,
        tonal_strength_x1000: 750,
        chroma: None,
        is_mix_in_ok: label == PhraseLabel::Intro,
        is_mix_out_ok: label == PhraseLabel::Outro,
    }
}

fn make_core_cue(
    slot: CueSlot,
    is_active_loop: bool,
    in_time_ms: u32,
    out_time_ms: Option<u32>,
    comment: &str,
) -> Result<Cue, Box<dyn Error>> {
    let cue = Cue {
        slot,
        is_active_loop,
        in_time_ms,
        in_time_us: 0,
        out_time_ms,
        out_time_us: 0,
        color: Some(match slot {
            CueSlot::Memory => CueColor::from_memory(MemoryCueColor::Red),
            CueSlot::Hot(idx) => CueColor::default_for_hot_cue(idx, out_time_ms.is_some()),
        }),
        comment: comment.to_owned(),
        loop_fraction: out_time_ms.map(|_| LoopFraction::SIXTEEN),
        in_seek_info: None,
        out_seek_info: None,
        mpeg_info: None,
    };
    cue.validate()?;
    Ok(cue)
}

#[test]
fn canonical_serde_wire_contracts_zero_drift() -> TestResult {
    assert_wire_enum(&[
        (TransitionArchetype::BassSwap, "bass_swap"),
        (TransitionArchetype::VocalMidScoop, "vocal_mid_scoop"),
        (TransitionArchetype::OutroActiveLoop, "outro_active_loop"),
        (TransitionArchetype::HpfWashout, "hpf_washout"),
        (TransitionArchetype::LpfReveal, "lpf_reveal"),
        (TransitionArchetype::DropSwap, "drop_swap"),
        (TransitionArchetype::TempoGlideBlend, "tempo_glide_blend"),
        (TransitionArchetype::BreakdownCut, "breakdown_cut"),
        (TransitionArchetype::DoubleDrop, "double_drop"),
        (TransitionArchetype::QuickCut, "quick_cut"),
        (TransitionArchetype::Custom, "custom"),
    ])?;

    assert_wire_enum(&[
        (LintCode::E001VocalClash, "e001_vocal_clash"),
        (LintCode::E002SubBassOverlap, "e002_sub_bass_overlap"),
        (LintCode::E003PhraseMisalign, "e003_phrase_misalign"),
        (LintCode::E004HarmonicClash, "e004_harmonic_clash"),
        (
            LintCode::E005PitchOrDetuneLimit,
            "e005_pitch_or_detune_limit",
        ),
        (LintCode::W006EnergyCliff, "w006_energy_cliff"),
        (LintCode::W007TailOverrun, "w007_tail_overrun"),
    ])?;

    assert_wire_enum(&[
        (HardwareTargetProfile::Cdj3000, "cdj3000"),
        (HardwareTargetProfile::Cdj2000Nxs2, "cdj2000_nxs2"),
        (HardwareTargetProfile::RekordboxDesktop, "rekordbox_desktop"),
    ])?;

    for &(res, expected) in &[
        (BakeResolution::Apply, "apply"),
        (BakeResolution::ReplaceExisting, "replace_existing"),
        (
            BakeResolution::RelocateToNextFreeSlot,
            "relocate_to_next_free_slot",
        ),
        (
            BakeResolution::DowngradeToMemoryLoop,
            "downgrade_to_memory_loop",
        ),
        (BakeResolution::Skip, "skip"),
    ] {
        assert_eq!(serde_json::to_string(&res)?, format!("\"{expected}\""));
        assert_eq!(res.to_string(), expected);
    }

    assert_eq!(
        serde_json::to_string(&HarmonicRelation::EnergyBoostPlus2)?,
        "\"energy_boost_plus2\""
    );
    assert_eq!(
        serde_json::to_string(&HarmonicRelation::SemitoneLiftPlus7)?,
        "\"semitone_lift_plus7\""
    );
    assert_eq!(
        serde_json::to_string(&HarmonicRelation::EnergyDropMinus2)?,
        "\"energy_drop_minus2\""
    );
    assert_eq!(
        serde_json::to_string(&PitchMode::KeyLockOn)?,
        "{\"mode\":\"key_lock_on\"}"
    );
    Ok(())
}

#[test]
fn pawsa_angel_dust_physics_128_vs_130_bpm() -> TestResult {
    let style = StyleProfile::house_marathon();
    let angel_dust = default_compat_view(123.0, Some(MusicalKey::D)); // 10B

    // Case 1: Target 128.0 BPM -> -31.02¢ quarter-tone dead zone -> KL-OFF infeasible, KL-ON 10B wins.
    let from_10b = default_compat_view(128.0, Some(MusicalKey::D));
    let eval_128 = evaluate_dual_mode(
        &from_10b,
        128.0,
        Some(MusicalKey::D),
        &angel_dust,
        128.0,
        6.5,
        &style.compatibility,
        &style.genre.allowed_modes,
    );

    let kl_off_128 = eval_128
        .key_lock_off
        .as_ref()
        .ok_or("expected key_lock_off eval")?;
    assert!(!kl_off_128.feasible, "128 BPM must be in dead zone");
    match kl_off_128.pitch_mode {
        PitchMode::KeyLockOff {
            semitone_shift,
            detune_cents,
        } => {
            assert_eq!(semitone_shift, 1);
            assert!(
                (detune_cents - (-31.02)).abs() < 0.05,
                "expected ~-31.02¢, got {detune_cents}"
            );
        }
        PitchMode::KeyLockOn => return Err("expected KeyLockOff variant".into()),
    }
    assert!(eval_128.key_lock_on.feasible);
    assert_eq!(eval_128.best.pitch_mode, PitchMode::KeyLockOn);
    assert_eq!(eval_128.best.effective_key, Some(MusicalKey::D));
    assert_eq!(eval_128.summary_badge, "128.0 BPM • Key Lock ON → 10B");

    // Case 2: Target 130.0 BPM -> -4.18¢ clean snap to Eb (5B) -> KL-OFF 5B wins!
    let from_5b = default_compat_view(130.0, Some(MusicalKey::Eb));
    let eval_130 = evaluate_dual_mode(
        &from_5b,
        130.0,
        Some(MusicalKey::Eb),
        &angel_dust,
        130.0,
        6.5,
        &style.compatibility,
        &style.genre.allowed_modes,
    );

    let kl_off_130 = eval_130
        .key_lock_off
        .as_ref()
        .ok_or("expected key_lock_off eval")?;
    assert!(kl_off_130.feasible);
    assert_eq!(kl_off_130.effective_key, Some(MusicalKey::Eb));
    assert_eq!(kl_off_130.harmonic_relation, HarmonicRelation::SameKey);
    match kl_off_130.pitch_mode {
        PitchMode::KeyLockOff {
            semitone_shift,
            detune_cents,
        } => {
            assert_eq!(semitone_shift, 1);
            assert!(
                (detune_cents - (-4.18)).abs() < 0.05,
                "expected ~-4.18¢, got {detune_cents}"
            );
        }
        PitchMode::KeyLockOn => return Err("expected KeyLockOff variant".into()),
    }
    assert!(matches!(
        eval_130.best.pitch_mode,
        PitchMode::KeyLockOff {
            semitone_shift: 1,
            ..
        }
    ));
    assert_eq!(eval_130.best.effective_key, Some(MusicalKey::Eb));
    assert_eq!(
        eval_130.summary_badge,
        "130.0 BPM • Key Lock OFF → 5B (-4¢)"
    );

    // Even standalone (unknown outgoing key), KL-OFF beats KL-ON at 130 BPM due to clean-snap bonus & zero timestretch smear.
    let eval_130_unknown = evaluate_dual_mode(
        &from_5b,
        130.0,
        None,
        &angel_dust,
        130.0,
        6.5,
        &style.compatibility,
        &style.genre.allowed_modes,
    );
    assert!(matches!(
        eval_130_unknown.best.pitch_mode,
        PitchMode::KeyLockOff {
            semitone_shift: 1,
            ..
        }
    ));
    Ok(())
}

#[test]
fn vocal_formant_guard_and_atonal_exemption_and_vibe_renormalization() -> TestResult {
    let mut style = StyleProfile::house_marathon();
    // Allow up to ±2 semitones in policy to test that Lead vocal still blocks |k| >= 2.
    style.compatibility.tempo_policy.max_key_lock_off_semitones = 2;
    style.compatibility.tempo_policy.max_key_lock_off_pct = 0.14;

    let from = default_compat_view(120.0, Some(MusicalKey::Am));
    let mut to_lead = default_compat_view(120.0, Some(MusicalKey::Gm));
    to_lead.vocal_class = VocalClass::Lead;
    // +2 semitones exact ratio = 2^(2/12) ≈ 1.12246 -> 134.695 BPM
    let bpm_plus_2st = 120.0 * 2.0_f32.powf(2.0 / 12.0);
    let eval_lead = evaluate_dual_mode(
        &from,
        120.0,
        Some(MusicalKey::Am),
        &to_lead,
        bpm_plus_2st,
        6.5,
        &style.compatibility,
        &style.genre.allowed_modes,
    );
    assert!(
        !eval_lead
            .key_lock_off
            .as_ref()
            .ok_or("missing kl_off")?
            .feasible,
        "Lead vocal must block |k| >= 2 under Key Lock OFF"
    );

    let mut to_inst = to_lead;
    to_inst.vocal_class = VocalClass::Instrumental;
    let eval_inst = evaluate_dual_mode(
        &from,
        120.0,
        Some(MusicalKey::Am),
        &to_inst,
        bpm_plus_2st,
        6.5,
        &style.compatibility,
        &style.genre.allowed_modes,
    );
    assert!(
        eval_inst
            .key_lock_off
            .as_ref()
            .ok_or("missing kl_off")?
            .feasible,
        "Instrumental track allows +2 semitone clean snap when policy permits"
    );

    // Atonal drum-tail exemption: clashing keys (1A vs 7A) pass with harmonic_score >= 0.85
    // when tonal_strength_x1000 < ATONAL_TONAL_STRENGTH_THRESHOLD_X1000 (300).
    let mut atonal_from = default_compat_view(126.0, Some(MusicalKey::Abm)); // 1A
    atonal_from.tonal_strength_x1000 = ATONAL_TONAL_STRENGTH_THRESHOLD_X1000 - 1;
    let tonal_to = default_compat_view(126.0, Some(MusicalKey::Dm)); // 7A (tritone clash!)
    let (raw_rel, raw_score) = score_camelot_pair(MusicalKey::Abm, MusicalKey::Dm);
    assert_eq!(raw_rel, HarmonicRelation::Clash);
    assert!(raw_score < 0.20);

    let eval_atonal = evaluate_dual_mode(
        &atonal_from,
        126.0,
        Some(MusicalKey::Abm),
        &tonal_to,
        126.0,
        6.5,
        &style.compatibility,
        &style.genre.allowed_modes,
    );
    assert_eq!(
        eval_atonal.best.harmonic_relation,
        HarmonicRelation::AtonalExempt
    );
    assert!(eval_atonal.best.harmonic_score >= 0.85);

    // Optional asymmetric vibe embedding scoring & weight renormalization when None.
    let emb_out = [1.0_f32, 0.0, 0.0, 0.0];
    let emb_in_same = [1.0_f32, 0.0, 0.0, 0.0];
    let emb_in_opp = [-1.0_f32, 0.0, 0.0, 0.0];
    let mut from_emb = default_compat_view(126.0, Some(MusicalKey::Am));
    from_emb.outro_embedding = Some(&emb_out);
    let mut to_same_vibe = default_compat_view(126.0, Some(MusicalKey::Am));
    to_same_vibe.intro_embedding = Some(&emb_in_same);
    let mut to_opp_vibe = default_compat_view(126.0, Some(MusicalKey::Am));
    to_opp_vibe.intro_embedding = Some(&emb_in_opp);

    let e_same = evaluate_dual_mode(
        &from_emb,
        126.0,
        Some(MusicalKey::Am),
        &to_same_vibe,
        126.0,
        6.5,
        &style.compatibility,
        &style.genre.allowed_modes,
    );
    let e_opp = evaluate_dual_mode(
        &from_emb,
        126.0,
        Some(MusicalKey::Am),
        &to_opp_vibe,
        126.0,
        6.5,
        &style.compatibility,
        &style.genre.allowed_modes,
    );
    assert_eq!(e_same.best.vibe_score, Some(1.0));
    assert_eq!(e_opp.best.vibe_score, Some(0.0));
    assert!(e_same.best.total_score > e_opp.best.total_score);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn anti_overfitting_proof_across_all_six_profiles() -> TestResult {
    let builtins = StyleProfile::all_builtins();
    assert_eq!(builtins.len(), 6);
    for profile in &builtins {
        profile.validate()?;
        let round_trip = StyleProfile::from_json(&profile.to_json_pretty()?)?;
        assert_eq!(&round_trip, profile);
        let looked_up = StyleProfile::builtin_by_id(&profile.id)
            .ok_or_else(|| format!("missing builtin {}", profile.id))?;
        assert_eq!(&looked_up, profile);
    }

    let house = StyleProfile::house_marathon();
    let tech = StyleProfile::tech_house_club();
    let prog = StyleProfile::progressive_festival();
    let open = StyleProfile::open_format();
    let hiphop = StyleProfile::hiphop_quickmix();
    let dnb = StyleProfile::dnb_roller();

    // 1. Open-Format tempo reset (95 BPM Hip-Hop -> 128 BPM House): infeasible in House, feasible in Open-Format!
    let track_95 = default_compat_view(95.0, Some(MusicalKey::Am));
    let track_128 = default_compat_view(128.0, Some(MusicalKey::Ebm)); // clashing key too
    let eval_house_jump = evaluate_dual_mode(
        &track_95,
        95.0,
        Some(MusicalKey::Am),
        &track_128,
        95.0,
        6.5,
        &house.compatibility,
        &house.genre.allowed_modes,
    );
    assert!(!eval_house_jump.best.feasible);

    let eval_open_jump = evaluate_dual_mode(
        &track_95,
        95.0,
        Some(MusicalKey::Am),
        &track_128,
        95.0,
        6.5,
        &open.compatibility,
        &open.genre.allowed_modes,
    );
    assert!(eval_open_jump.best.feasible);
    assert!(
        open.compatibility
            .tempo_policy
            .is_tempo_reset_mode(eval_open_jump.best.transition_mode)
    );

    // Linting an EchoOutCut transition under open_format waives E004 (harmonic clash) and E005 (tempo)!
    let reset_recipe = TransitionRecipe {
        archetype: TransitionArchetype::BreakdownCut,
        mode: TransitionMode::EchoOutCut,
        overlap_bars: 4,
        outgoing_start_bar: 16,
        incoming_start_bar: 0,
        swap_at_bar: None,
        outro_loop: None,
        bpm_glide: None,
        bar_overrides: Vec::new(),
    };
    let compiled_reset = compile_transition_recipe(&reset_recipe)?;
    let ctx_95 = LintTrackContext {
        bpm: 95.0,
        key: Some(MusicalKey::Am),
        tonal_strength_x1000: 800,
        energy_overall: 55,
        functional_role: Some(FunctionalRole::Roller),
        vocal_class: VocalClass::Instrumental,
        intro_atonal: false,
        outro_atonal: false,
        total_beats: 256,
        beat_grid: None,
        phrases: &[],
        beat_features: &[],
        vocal_presence: None,
    };
    let ctx_128 = LintTrackContext {
        bpm: 128.0,
        key: Some(MusicalKey::Ebm),
        tonal_strength_x1000: 800,
        energy_overall: 70,
        functional_role: Some(FunctionalRole::Roller),
        vocal_class: VocalClass::Instrumental,
        intro_atonal: false,
        outro_atonal: false,
        total_beats: 256,
        beat_grid: None,
        phrases: &[],
        beat_features: &[],
        vocal_presence: None,
    };
    let open_diags = lint_transition(
        &TransitionLintInput {
            transition: &compiled_reset,
            from: &ctx_95,
            to: &ctx_128,
            from_eff_bpm: 95.0,
            from_eff_key: Some(MusicalKey::Am),
            to_target_bpm: 95.0,
            to_pitch_mode: PitchMode::KeyLockOn,
            to_eff_key: Some(MusicalKey::Ebm),
            is_act_boundary: false,
        },
        &open,
    );
    assert!(
        !open_diags.iter().any(|d| matches!(
            d.code,
            LintCode::E004HarmonicClash | LintCode::E005PitchOrDetuneLimit
        )),
        "open_format must waive E004 & E005 on EchoOutCut: {open_diags:?}"
    );

    // 2. Half/Double-Time: 87 BPM -> 174 BPM DnB locks at 2x with 0% platter stretch!
    let track_87 = default_compat_view(87.0, Some(MusicalKey::Fm));
    let track_174 = default_compat_view(174.0, Some(MusicalKey::Fm));
    let eval_dnb_hd = evaluate_dual_mode(
        &track_174,
        174.0,
        Some(MusicalKey::Fm),
        &track_87,
        174.0,
        7.0,
        &dnb.compatibility,
        &dnb.genre.allowed_modes,
    );
    assert!(eval_dnb_hd.best.feasible);
    assert!((eval_dnb_hd.best.half_double_multiplier - 2.0).abs() < 1e-5);
    assert!(eval_dnb_hd.best.tempo_delta_pct.abs() < 1e-4);
    assert_eq!(
        eval_dnb_hd.best.transition_mode,
        TransitionMode::HalfDoubleTime
    );

    // 3. Hip-Hop Quick-Mix: harmonic clash is Info (not Error), 4-bar phrase grid accepted.
    let hiphop_recipe = TransitionRecipe {
        archetype: TransitionArchetype::QuickCut,
        mode: TransitionMode::QuickPhraseCut,
        overlap_bars: 4,
        outgoing_start_bar: 12, // 4-bar multiple (NOT 16-bar!)
        incoming_start_bar: 4,
        swap_at_bar: None,
        outro_loop: None,
        bpm_glide: None,
        bar_overrides: Vec::new(),
    };
    let compiled_hh = compile_transition_recipe(&hiphop_recipe)?;
    let hh_diags = lint_transition(
        &TransitionLintInput {
            transition: &compiled_hh,
            from: &ctx_95,
            to: &LintTrackContext {
                bpm: 96.0,
                ..ctx_128.clone()
            },
            from_eff_bpm: 95.0,
            from_eff_key: Some(MusicalKey::Am),
            to_target_bpm: 95.0,
            to_pitch_mode: PitchMode::KeyLockOn,
            to_eff_key: Some(MusicalKey::Ebm),
            is_act_boundary: false,
        },
        &hiphop,
    );
    assert!(
        !hh_diags
            .iter()
            .any(|d| d.code == LintCode::E003PhraseMisalign),
        "4-bar phrase anchor must pass hiphop_quickmix E003"
    );
    let hh_e004 = hh_diags
        .iter()
        .find(|d| d.code == LintCode::E004HarmonicClash)
        .ok_or("expected E004 Info diagnostic in hiphop_quickmix")?;
    assert_eq!(hh_e004.severity, LintSeverity::Info);

    // 4. Tech House tighter swing delta vs Open-Format.
    let straight = default_compat_view(126.0, Some(MusicalKey::Am));
    let mut swung = default_compat_view(126.0, Some(MusicalKey::Am));
    swung.groove_swing_x1000 = 565; // +0.065 swing delta (> 0.06 tech_house cap)
    let eval_tech_swing = evaluate_dual_mode(
        &straight,
        126.0,
        Some(MusicalKey::Am),
        &swung,
        126.0,
        6.5,
        &tech.compatibility,
        &tech.genre.allowed_modes,
    );
    let eval_open_swing = evaluate_dual_mode(
        &straight,
        126.0,
        Some(MusicalKey::Am),
        &swung,
        126.0,
        6.5,
        &open.compatibility,
        &open.genre.allowed_modes,
    );
    assert!(eval_tech_swing.best.groove_score < eval_open_swing.best.groove_score);
    assert_eq!(
        eval_tech_swing.best.groove_score.to_bits(),
        0.0_f32.to_bits()
    );

    // 5. Progressive Festival harmonic strictness catches EnergyDropMinus2 (0.62 < 0.70) while House passes (>= 0.55).
    let prog_recipe = TransitionRecipe {
        archetype: TransitionArchetype::DropSwap,
        mode: TransitionMode::BeatmatchedBlend,
        overlap_bars: 8,
        outgoing_start_bar: 32,
        incoming_start_bar: 0,
        swap_at_bar: None,
        outro_loop: None,
        bpm_glide: None,
        bar_overrides: Vec::new(),
    };
    let compiled_prog = compile_transition_recipe(&prog_recipe)?;
    let prog_ctx = LintTrackContext {
        bpm: 128.0,
        key: Some(MusicalKey::Am), // 8A
        ..ctx_95.clone()
    };
    let prog_ctx_b = LintTrackContext {
        bpm: 128.0,
        key: Some(MusicalKey::Gm), // 6A (-2 drop = 0.62)
        ..ctx_128.clone()
    };
    let prog_diags = lint_transition(
        &TransitionLintInput {
            transition: &compiled_prog,
            from: &prog_ctx,
            to: &prog_ctx_b,
            from_eff_bpm: 128.0,
            from_eff_key: Some(MusicalKey::Am),
            to_target_bpm: 128.0,
            to_pitch_mode: PitchMode::KeyLockOn,
            to_eff_key: Some(MusicalKey::Gm),
            is_act_boundary: false,
        },
        &prog,
    );
    assert!(
        prog_diags
            .iter()
            .any(|d| d.code == LintCode::E004HarmonicClash)
    );

    let house_diags = lint_transition(
        &TransitionLintInput {
            transition: &compiled_prog,
            from: &prog_ctx,
            to: &prog_ctx_b,
            from_eff_bpm: 128.0,
            from_eff_key: Some(MusicalKey::Am),
            to_target_bpm: 128.0,
            to_pitch_mode: PitchMode::KeyLockOn,
            to_eff_key: Some(MusicalKey::Gm),
            is_act_boundary: false,
        },
        &house,
    );
    assert!(
        !house_diags
            .iter()
            .any(|d| d.code == LintCode::E004HarmonicClash)
    );

    // 6. Propose 2-3 contrasting ranked default recipes across ALL 6 profiles!
    for profile in &builtins {
        let mid_bpm = f32::midpoint(profile.genre.bpm_band.0, profile.genre.bpm_band.1);
        let mir_a = TrackMirFeatures {
            energy_overall: 65,
            outro_mix_start_bar: 48,
            outro_mix_bars: 16,
            ..TrackMirFeatures::default()
        };
        let mir_b = TrackMirFeatures {
            energy_overall: 70,
            intro_mix_start_bar: 0,
            intro_mix_bars: 16,
            ..TrackMirFeatures::default()
        };
        let from_ctx =
            RecipeTrackContext::from_mir(mid_bpm, Some(MusicalKey::Am), 384, &mir_a, &[]);
        let to_ctx = RecipeTrackContext::from_mir(mid_bpm, Some(MusicalKey::Am), 384, &mir_b, &[]);
        let proposals = propose_default_recipes(&from_ctx, &to_ctx, mid_bpm, profile)?;
        assert!(
            (2..=3).contains(&proposals.len()),
            "profile {} must propose 2-3 contrasting recipes, got {}",
            profile.id,
            proposals.len()
        );
        let unique_archetypes: HashSet<TransitionArchetype> =
            proposals.iter().map(|p| p.recipe.archetype).collect();
        assert_eq!(
            unique_archetypes.len(),
            proposals.len(),
            "proposed recipes for {} must be distinct archetypes",
            profile.id
        );
    }

    Ok(())
}

#[test]
fn all_archetypes_compile_cleanly_and_merge_bar_exact_overrides() -> TestResult {
    let archetypes = [
        TransitionArchetype::BassSwap,
        TransitionArchetype::VocalMidScoop,
        TransitionArchetype::OutroActiveLoop,
        TransitionArchetype::HpfWashout,
        TransitionArchetype::LpfReveal,
        TransitionArchetype::DropSwap,
        TransitionArchetype::TempoGlideBlend,
        TransitionArchetype::BreakdownCut,
        TransitionArchetype::DoubleDrop,
        TransitionArchetype::QuickCut,
        TransitionArchetype::Custom,
    ];

    for archetype in archetypes {
        let recipe = TransitionRecipe {
            archetype,
            mode: archetype.default_mode(),
            overlap_bars: 16,
            outgoing_start_bar: 32,
            incoming_start_bar: 0,
            swap_at_bar: None,
            outro_loop: None,
            bpm_glide: if archetype == TransitionArchetype::TempoGlideBlend {
                Some(BpmGlideSpec {
                    start_rel_beat: 0,
                    duration_beats: 64,
                    from_bpm: 124.0,
                    to_bpm: 127.0,
                    curve: RampCurve::SCurve,
                })
            } else {
                None
            },
            bar_overrides: Vec::new(),
        };
        let json = recipe.to_json_pretty()?;
        let round_trip = TransitionRecipe::from_json(&json)?;
        assert_eq!(round_trip, recipe);

        let compiled = compile_transition_recipe(&recipe)?;
        assert_eq!(compiled.overlap_beats, 64);
        assert_eq!(compiled.outgoing_start_beat, 128);
        assert_eq!(compiled.incoming_start_beat, 0);
        assert_ne!(compiled.effective_ramps.len(), 0);

        if archetype == TransitionArchetype::OutroActiveLoop {
            assert!(compiled.outro_loop.is_some());
        }
        if archetype == TransitionArchetype::TempoGlideBlend {
            let end_state = compiled.sample_deck_state(TransitionDeck::Outgoing, 64);
            assert!((end_state.pitch_ratio - (127.0 / 124.0)).abs() < 1e-4);
        }
    }

    // Verify BarExactOverride merges cleanly over BassSwap baseline.
    let override_ramp = TransitionRamp {
        deck: TransitionDeck::Incoming,
        param: DeckAutomationParam::EqMid,
        start_rel_beat: 16,
        duration_beats: 8,
        from_value: -10.0,
        to_value: 0.0,
        kill_start: false,
        kill_end: false,
        curve: RampCurve::Linear,
    };
    let recipe_with_override = TransitionRecipe {
        archetype: TransitionArchetype::BassSwap,
        mode: TransitionMode::BeatmatchedBlend,
        overlap_bars: 16,
        outgoing_start_bar: 32,
        incoming_start_bar: 0,
        swap_at_bar: Some(8),
        outro_loop: None,
        bpm_glide: None,
        bar_overrides: vec![BarExactOverride {
            id: Uuid::new_v4(),
            rel_beat: 16,
            ramp: override_ramp,
            source: OverrideSource::UserUi,
        }],
    };
    let compiled = compile_transition_recipe(&recipe_with_override)?;
    let mid_at_20 = compiled.sample_deck_state(TransitionDeck::Incoming, 20);
    assert!((mid_at_20.eq_mid_db - (-5.0)).abs() < 1e-4);
    assert_eq!(EqLevel::Kill.to_db().to_bits(), FULL_KILL_DB.to_bits());
    assert!(EqLevel::Kill.is_kill());
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn linter_e001_catches_1_8khz_vocal_clash_via_beat_feature_frame_and_auto_repair_resolves()
-> TestResult {
    let style = StyleProfile::house_marathon();
    let recipe = TransitionRecipe {
        archetype: TransitionArchetype::BassSwap,
        mode: TransitionMode::BeatmatchedBlend,
        overlap_bars: 16,
        outgoing_start_bar: 32,
        incoming_start_bar: 0,
        swap_at_bar: Some(8),
        outro_loop: None,
        bpm_glide: None,
        bar_overrides: Vec::new(),
    };
    let compiled = compile_transition_recipe(&recipe)?;

    // Synthesize a 1.8 kHz vocal clash present in BeatFeatureFrame.mid_vocal + vocal_prob,
    // with NO PVDI (`vocal_presence: None`), proving E001 catches vocal energy in the 300-3500 Hz
    // band that PWV7 Mid misses!
    let frames_from = vec![
        BeatFeatureFrame {
            sub_bass: 210,
            mid_vocal: 220, // ~-6.6 dB (1.8 kHz vocal peak)
            vocal_prob: 215,
            tonal_strength: 200,
            ..BeatFeatureFrame::default()
        };
        256
    ];
    let frames_to = vec![
        BeatFeatureFrame {
            sub_bass: 210,
            mid_vocal: 215, // ~-7.5 dB (1.8 kHz vocal peak)
            vocal_prob: 210,
            tonal_strength: 200,
            ..BeatFeatureFrame::default()
        };
        256
    ];
    let grid = make_beat_grid(256, 12600)?;

    let ctx_from = LintTrackContext {
        bpm: 126.0,
        key: Some(MusicalKey::Am),
        tonal_strength_x1000: 780,
        energy_overall: 65,
        functional_role: Some(FunctionalRole::Roller),
        vocal_class: VocalClass::Lead,
        intro_atonal: false,
        outro_atonal: false,
        total_beats: 256,
        beat_grid: Some(&grid),
        phrases: &[make_phrase(0, 32, 48, PhraseLabel::Outro, VocalClass::Lead)],
        beat_features: &frames_from,
        vocal_presence: None, // Explicitly None to verify 128-Mel mid_vocal + vocal_prob detection!
    };
    let ctx_to = LintTrackContext {
        bpm: 126.0,
        key: Some(MusicalKey::Am),
        tonal_strength_x1000: 780,
        energy_overall: 68,
        functional_role: Some(FunctionalRole::Roller),
        vocal_class: VocalClass::Lead,
        intro_atonal: false,
        outro_atonal: false,
        total_beats: 256,
        beat_grid: Some(&grid),
        phrases: &[make_phrase(0, 0, 16, PhraseLabel::Intro, VocalClass::Lead)],
        beat_features: &frames_to,
        vocal_presence: None,
    };

    let diags = lint_transition(
        &TransitionLintInput {
            transition: &compiled,
            from: &ctx_from,
            to: &ctx_to,
            from_eff_bpm: 126.0,
            from_eff_key: Some(MusicalKey::Am),
            to_target_bpm: 126.0,
            to_pitch_mode: PitchMode::KeyLockOn,
            to_eff_key: Some(MusicalKey::Am),
            is_act_boundary: false,
        },
        &style,
    );

    let e001 = diags
        .iter()
        .find(|d| d.code == LintCode::E001VocalClash)
        .ok_or("expected E001 vocal clash diagnostic")?;
    assert_eq!(e001.severity, LintSeverity::Error);
    assert!(e001.offending_beats > 4);
    assert!(
        !diags.iter().any(|d| d.code == LintCode::E002SubBassOverlap),
        "BassSwap baseline must have zero sub-bass overlap"
    );

    // Apply the suggested LintAutoRepair::ApplyVocalMidScoop, recompile, and verify E001 is resolved!
    let scoop_repair = e001
        .auto_repairs
        .iter()
        .find(|r| matches!(r, LintAutoRepair::ApplyVocalMidScoop { .. }))
        .ok_or("expected ApplyVocalMidScoop repair")?;
    let repaired_recipe =
        apply_lint_repair(&recipe, scoop_repair).ok_or("repair should apply to recipe")?;
    let repaired_compiled = compile_transition_recipe(&repaired_recipe)?;
    let repaired_diags = lint_transition(
        &TransitionLintInput {
            transition: &repaired_compiled,
            from: &ctx_from,
            to: &ctx_to,
            from_eff_bpm: 126.0,
            from_eff_key: Some(MusicalKey::Am),
            to_target_bpm: 126.0,
            to_pitch_mode: PitchMode::KeyLockOn,
            to_eff_key: Some(MusicalKey::Am),
            is_act_boundary: false,
        },
        &style,
    );
    assert!(
        !repaired_diags
            .iter()
            .any(|d| d.code == LintCode::E001VocalClash),
        "ApplyVocalMidScoop repair must resolve E001: {repaired_diags:?}"
    );

    // Non-vocal bright synth (high mid_vocal, low vocal_prob, no PVDI) must NOT false-positive E001!
    let mut synth_frames = frames_from.clone();
    for f in &mut synth_frames {
        f.vocal_prob = 15;
    }
    let ctx_from_synth = LintTrackContext {
        beat_features: &synth_frames,
        ..ctx_from
    };
    let synth_diags = lint_transition(
        &TransitionLintInput {
            transition: &compiled,
            from: &ctx_from_synth,
            to: &ctx_to,
            from_eff_bpm: 126.0,
            from_eff_key: Some(MusicalKey::Am),
            to_target_bpm: 126.0,
            to_pitch_mode: PitchMode::KeyLockOn,
            to_eff_key: Some(MusicalKey::Am),
            is_act_boundary: false,
        },
        &style,
    );
    assert!(
        !synth_diags
            .iter()
            .any(|d| d.code == LintCode::E001VocalClash)
    );

    // Also verify PVDI vocal detection works directly even if beat_features is empty!
    let pvdi = VocalPresence {
        hop_samples: 1_024,
        sample_rate_hz: 22_050,
        levels: vec![3; 6_000],
    };
    let ctx_pvdi_a = LintTrackContext {
        beat_features: &[],
        vocal_presence: Some(&pvdi),
        ..ctx_from_synth
    };
    let ctx_pvdi_b = LintTrackContext {
        beat_features: &[],
        vocal_presence: Some(&pvdi),
        ..ctx_to
    };
    let pvdi_diags = lint_transition(
        &TransitionLintInput {
            transition: &compiled,
            from: &ctx_pvdi_a,
            to: &ctx_pvdi_b,
            from_eff_bpm: 126.0,
            from_eff_key: Some(MusicalKey::Am),
            to_target_bpm: 126.0,
            to_pitch_mode: PitchMode::KeyLockOn,
            to_eff_key: Some(MusicalKey::Am),
            is_act_boundary: false,
        },
        &style,
    );
    assert!(
        pvdi_diags
            .iter()
            .any(|d| d.code == LintCode::E001VocalClash)
    );
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn linter_covers_e002_through_w007_and_repairs() -> TestResult {
    let style = StyleProfile::house_marathon();
    let grid = make_beat_grid(256, 12600)?;
    let bass_frames = vec![
        BeatFeatureFrame {
            sub_bass: 220,
            tonal_strength: 210,
            ..BeatFeatureFrame::default()
        };
        256
    ];

    // Custom recipe with NO low-EQ cut, misaligned bar (bar 35 instead of 32), tail overrun,
    // harmonic clash (1A -> 7A), dead-zone Key Lock OFF (-31¢), and energy cliff (30 -> 95)!
    let bad_recipe = TransitionRecipe {
        archetype: TransitionArchetype::Custom,
        mode: TransitionMode::BeatmatchedBlend,
        overlap_bars: 16,
        outgoing_start_bar: 51, // beat 204 + 64 + 16 > 256 -> W007 overrun AND off-16-bar -> E003!
        incoming_start_bar: 3,  // off-16-bar -> E003!
        swap_at_bar: None,
        outro_loop: None,
        bpm_glide: None,
        bar_overrides: Vec::new(),
    };
    let bad_compiled = compile_transition_recipe(&bad_recipe)?;
    let phrases_a = [make_phrase(
        0,
        48,
        64,
        PhraseLabel::Outro,
        VocalClass::Instrumental,
    )];
    let phrases_b = [make_phrase(
        0,
        0,
        16,
        PhraseLabel::Intro,
        VocalClass::Instrumental,
    )];

    let ctx_a = LintTrackContext {
        bpm: 123.0,
        key: Some(MusicalKey::Abm), // 1A
        tonal_strength_x1000: 800,
        energy_overall: 25, // ~3.2 on 1..10
        functional_role: Some(FunctionalRole::Opener),
        vocal_class: VocalClass::Instrumental,
        intro_atonal: false,
        outro_atonal: false,
        total_beats: 256,
        beat_grid: Some(&grid),
        phrases: &phrases_a,
        beat_features: &bass_frames,
        vocal_presence: None,
    };
    let ctx_b = LintTrackContext {
        bpm: 123.0,
        key: Some(MusicalKey::Dm), // 7A (tritone clash with 1A!)
        tonal_strength_x1000: 800,
        energy_overall: 95, // ~9.5 on 1..10 -> delta > 2.5 -> W006!
        functional_role: Some(FunctionalRole::PeakWeapon),
        vocal_class: VocalClass::Instrumental,
        intro_atonal: false,
        outro_atonal: false,
        total_beats: 256,
        beat_grid: Some(&grid),
        phrases: &phrases_b,
        beat_features: &bass_frames,
        vocal_presence: None,
    };

    let (k, cents) = repitch_semitone_and_cents(128.0 / 123.0);
    let diags = lint_transition(
        &TransitionLintInput {
            transition: &bad_compiled,
            from: &ctx_a,
            to: &ctx_b,
            from_eff_bpm: 128.0,
            from_eff_key: Some(MusicalKey::Abm),
            to_target_bpm: 128.0,
            to_pitch_mode: PitchMode::KeyLockOff {
                semitone_shift: k,
                detune_cents: cents,
            },
            to_eff_key: Some(MusicalKey::Dm),
            is_act_boundary: false,
        },
        &style,
    );

    let codes: HashSet<LintCode> = diags.iter().map(|d| d.code).collect();
    assert!(codes.contains(&LintCode::E002SubBassOverlap));
    assert!(codes.contains(&LintCode::E003PhraseMisalign));
    assert!(codes.contains(&LintCode::E004HarmonicClash));
    assert!(codes.contains(&LintCode::E005PitchOrDetuneLimit));
    assert!(codes.contains(&LintCode::W006EnergyCliff));
    assert!(codes.contains(&LintCode::W007TailOverrun));

    // Apply E002 + E003 + W007 repairs and verify those three diagnostics clear!
    let mut fixed = bad_recipe;
    for diag in &diags {
        if matches!(
            diag.code,
            LintCode::E002SubBassOverlap | LintCode::E003PhraseMisalign | LintCode::W007TailOverrun
        ) && let Some(first_repair) = diag.auto_repairs.first()
            && let Some(next) = apply_lint_repair(&fixed, first_repair)
        {
            fixed = next;
        }
    }
    let fixed_compiled = compile_transition_recipe(&fixed)?;
    let fixed_diags = lint_transition(
        &TransitionLintInput {
            transition: &fixed_compiled,
            from: &ctx_a,
            to: &ctx_b,
            from_eff_bpm: 128.0,
            from_eff_key: Some(MusicalKey::Abm),
            to_target_bpm: 128.0,
            to_pitch_mode: PitchMode::KeyLockOn,
            to_eff_key: Some(MusicalKey::Abm),
            is_act_boundary: true, // Act boundary waives W006!
        },
        &style,
    );
    assert!(
        fixed_diags.is_empty(),
        "repaired transition should have zero lint diagnostics, got: {fixed_diags:?}"
    );
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn bake_validator_enforces_cdj_caps_and_all_five_resolutions() -> TestResult {
    // 1. Propose transition cues for OutroActiveLoop + DropSwap.
    let loop_recipe = TransitionRecipe {
        archetype: TransitionArchetype::OutroActiveLoop,
        mode: TransitionMode::LoopBridge,
        overlap_bars: 16,
        outgoing_start_bar: 48,
        incoming_start_bar: 0,
        swap_at_bar: None,
        outro_loop: Some(OutroLoopSpec {
            outgoing_start_beat: 192,
            length_beats: 16,
            exit_at_rel_beat: 64,
            bake_as_active_loop: true,
        }),
        bpm_glide: None,
        bar_overrides: Vec::new(),
    };
    let compiled = compile_transition_recipe(&loop_recipe)?;
    let timing = CueTimingContext {
        bpm: 126.0,
        beat_grid: None,
    };
    let (out_proposed, in_proposed) = propose_transition_cues(&compiled, timing, timing);
    assert!(out_proposed.iter().any(|c| c.is_active_loop));
    assert!(
        in_proposed
            .iter()
            .any(|c| c.kind == ProposedCueKind::MixInMemory)
    );

    // 2. Test ALL 5 BakeResolution variants on CDJ-3000 (`1 Active Loop / 10 Memory / 8 Hot A-H`):
    let track_id = TrackId::new();
    let existing = vec![
        // Existing Active Loop -> triggers ActiveLoopCollision
        make_core_cue(
            CueSlot::Memory,
            true,
            10_000,
            Some(18_000),
            "Existing Active Loop",
        )?,
        // Existing Memory Cue at 30_000 ms -> triggers MemoryCueTimeCollision
        make_core_cue(CueSlot::Memory, false, 30_000, None, "Existing Mem")?,
        // Existing Hot Cue A (slot 0) -> triggers HotCueSlotOverwrite
        make_core_cue(CueSlot::Hot(0), false, 40_000, None, "Existing Pad A")?,
    ];

    let p_ready = ProposedCue {
        id: Uuid::new_v4(),
        kind: ProposedCueKind::MixInMemory,
        slot: CueSlot::Memory,
        is_active_loop: false,
        beat_index: 0,
        in_time_ms: 0,
        out_time_ms: None,
        loop_beats: None,
        color: CueColor::from_memory(MemoryCueColor::Green),
        comment: "Clean Mix In".to_owned(),
    };
    let p_active_downgrade = ProposedCue {
        id: Uuid::new_v4(),
        kind: ProposedCueKind::OutroActiveLoop,
        slot: CueSlot::Memory,
        is_active_loop: true,
        beat_index: 192,
        in_time_ms: 91_429,
        out_time_ms: Some(99_048),
        loop_beats: Some(16),
        color: CueColor::from_memory(MemoryCueColor::Red),
        comment: "Proposed Active Loop".to_owned(),
    };
    let p_mem_replace = ProposedCue {
        id: Uuid::new_v4(),
        kind: ProposedCueKind::MixOutMemory,
        slot: CueSlot::Memory,
        is_active_loop: false,
        beat_index: 64,
        in_time_ms: 30_002, // within ±5 ms of 30_000 -> MemoryCueTimeCollision
        out_time_ms: None,
        loop_beats: None,
        color: CueColor::from_memory(MemoryCueColor::Orange),
        comment: "Replace Mem".to_owned(),
    };
    let p_hot_relocate = ProposedCue {
        id: Uuid::new_v4(),
        kind: ProposedCueKind::SwapHotCue,
        slot: CueSlot::Hot(0), // Pad A occupied -> HotCueSlotOverwrite
        is_active_loop: false,
        beat_index: 32,
        in_time_ms: 15_238,
        out_time_ms: None,
        loop_beats: None,
        color: CueColor::default_for_hot_cue(0, false),
        comment: "Relocated Hot Cue".to_owned(),
    };
    let p_hot_pad_i_skip = ProposedCue {
        id: Uuid::new_v4(),
        kind: ProposedCueKind::DropHotCue,
        slot: CueSlot::Hot(8), // Pad I out of range on CDJ-3000 & CDJ-2000NXS2!
        is_active_loop: false,
        beat_index: 64,
        in_time_ms: 30_476,
        out_time_ms: None,
        loop_beats: None,
        color: CueColor::default_for_hot_cue(8, false),
        comment: "Pad I Drop".to_owned(),
    };

    let proposed_all = vec![
        p_ready.clone(),
        p_active_downgrade.clone(),
        p_mem_replace.clone(),
        p_hot_relocate.clone(),
        p_hot_pad_i_skip.clone(),
    ];

    let report_cdj = preview_bake_cues(
        &[TrackBakeInput {
            track_id,
            existing_cues: &existing,
            proposed_cues: &proposed_all,
        }],
        HardwareTargetProfile::Cdj3000,
    );
    assert_eq!(report_cdj.total_proposed, 5);
    assert_eq!(report_cdj.total_ready, 1);
    assert_eq!(report_cdj.total_conflicts, 4);

    let track_preview = &report_cdj.tracks[0];
    assert!(matches!(
        track_preview.items[0].status,
        BakeItemStatus::Ready
    ));
    assert!(matches!(
        track_preview.items[1].status,
        BakeItemStatus::ActiveLoopCollision { .. }
    ));
    assert!(matches!(
        track_preview.items[2].status,
        BakeItemStatus::MemoryCueTimeCollision { .. }
    ));
    assert!(matches!(
        track_preview.items[3].status,
        BakeItemStatus::HotCueSlotOverwrite { slot_index: 0, .. }
    ));
    assert!(matches!(
        track_preview.items[4].status,
        BakeItemStatus::CdjPadOutOfRange {
            slot_index: 8,
            max_hot_cues: 8
        }
    ));

    // Confirm Pad I IS Ready on RekordboxDesktop (`max_hot_cues = 16`)!
    let report_rb = preview_bake_cues(
        &[TrackBakeInput {
            track_id,
            existing_cues: &existing,
            proposed_cues: std::slice::from_ref(&p_hot_pad_i_skip),
        }],
        HardwareTargetProfile::RekordboxDesktop,
    );
    assert_eq!(report_rb.total_ready, 1);
    assert_eq!(report_rb.total_conflicts, 0);

    // Resolve using ALL 5 canonical BakeResolution variants!
    let resolved = resolve_bake_operations(
        &existing,
        track_preview,
        &[
            (p_ready.id, BakeResolution::Apply),
            (p_active_downgrade.id, BakeResolution::DowngradeToMemoryLoop),
            (p_mem_replace.id, BakeResolution::ReplaceExisting),
            (p_hot_relocate.id, BakeResolution::RelocateToNextFreeSlot),
            (p_hot_pad_i_skip.id, BakeResolution::Skip),
        ],
    )?;

    assert_eq!(resolved.applied_count, 1);
    assert_eq!(resolved.downgraded_count, 1);
    assert_eq!(resolved.replaced_count, 1);
    assert_eq!(resolved.relocated_count, 1);
    assert_eq!(resolved.skipped_count, 1);

    // Verify hardware invariants on resulting cues:
    assert_eq!(
        resolved
            .resulting_cues
            .iter()
            .filter(|c| c.is_active_loop)
            .count(),
        1,
        "must preserve exactly 1 Active Loop"
    );
    assert!(
        resolved
            .resulting_cues
            .iter()
            .any(|c| c.slot == CueSlot::Hot(1) && c.comment == "Relocated Hot Cue"),
        "hot cue must relocate to Pad B (index 1)"
    );
    assert!(
        resolved
            .resulting_cues
            .iter()
            .any(|c| c.slot == CueSlot::Memory && !c.is_active_loop && c.out_time_ms.is_some()),
        "downgraded active loop must become a non-active memory loop"
    );
    for cue in &resolved.resulting_cues {
        cue.validate()?;
    }

    // 3. Test 10 Memory Cue cap + 8 Hot Cue A-H cap enforcement!
    let mut ten_mem_and_eight_hot = Vec::new();
    for i in 0_u32..10 {
        ten_mem_and_eight_hot.push(make_core_cue(
            CueSlot::Memory,
            false,
            (i + 1) * 5_000,
            None,
            &format!("Mem {i}"),
        )?);
    }
    for pad in 0_u8..8 {
        ten_mem_and_eight_hot.push(make_core_cue(
            CueSlot::Hot(pad),
            false,
            (u32::from(pad) + 1) * 10_000,
            None,
            &format!("Pad {pad}"),
        )?);
    }

    let overflow_mem = ProposedCue {
        id: Uuid::new_v4(),
        kind: ProposedCueKind::MixInMemory,
        slot: CueSlot::Memory,
        is_active_loop: false,
        beat_index: 200,
        in_time_ms: 99_000,
        out_time_ms: None,
        loop_beats: None,
        color: CueColor::from_memory(MemoryCueColor::Green),
        comment: "11th Memory Cue".to_owned(),
    };
    let overflow_hot = ProposedCue {
        id: Uuid::new_v4(),
        kind: ProposedCueKind::SwapHotCue,
        slot: CueSlot::Hot(0),
        is_active_loop: false,
        beat_index: 16,
        in_time_ms: 8_000,
        out_time_ms: None,
        loop_beats: None,
        color: CueColor::default_for_hot_cue(0, false),
        comment: "9th Hot Cue".to_owned(),
    };

    let cap_report = preview_bake_cues(
        &[TrackBakeInput {
            track_id,
            existing_cues: &ten_mem_and_eight_hot,
            proposed_cues: &[overflow_mem.clone(), overflow_hot.clone()],
        }],
        HardwareTargetProfile::Cdj2000Nxs2,
    );
    let cap_preview = &cap_report.tracks[0];
    assert!(matches!(
        cap_preview.items[0].status,
        BakeItemStatus::SlotCapExceeded {
            category: CueCapCategory::MemoryCue,
            cap: 10,
            ..
        }
    ));
    assert_eq!(cap_preview.items[1].suggested_free_hot_slot, None);

    // Attempting Apply on a cap-exceeded memory cue OR Relocate when 8/8 hot pads are full MUST error!
    assert!(matches!(
        resolve_bake_operations(
            &ten_mem_and_eight_hot,
            cap_preview,
            &[(overflow_mem.id, BakeResolution::Apply)],
        ),
        Err(PlannerError::InvalidBakeRequest(_))
    ));
    assert!(matches!(
        resolve_bake_operations(
            &ten_mem_and_eight_hot,
            cap_preview,
            &[
                (overflow_mem.id, BakeResolution::Skip),
                (overflow_hot.id, BakeResolution::RelocateToNextFreeSlot),
            ],
        ),
        Err(PlannerError::InvalidBakeRequest(_))
    ));
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn linter_atonal_exemption_breather_waiver_and_sub_5ms_budget() -> TestResult {
    let style = StyleProfile::house_marathon();
    let recipe = TransitionRecipe {
        archetype: TransitionArchetype::BassSwap,
        mode: TransitionMode::BeatmatchedBlend,
        overlap_bars: 32, // 128 beats
        outgoing_start_bar: 32,
        incoming_start_bar: 0,
        swap_at_bar: Some(16),
        outro_loop: None,
        bpm_glide: None,
        bar_overrides: Vec::new(),
    };
    let compiled = compile_transition_recipe(&recipe)?;
    let grid = make_beat_grid(384, 12600)?;
    let atonal_frames = vec![
        BeatFeatureFrame {
            sub_bass: 200,
            mid_vocal: 60,
            vocal_prob: 10,
            tonal_strength: 40, // < 300/1000 atonal drum tail
            ..BeatFeatureFrame::default()
        };
        384
    ];
    let pvdi = VocalPresence {
        hop_samples: 1_024,
        sample_rate_hz: 22_050,
        levels: vec![0; 8_000],
    };

    let ctx_from = LintTrackContext {
        bpm: 126.0,
        key: Some(MusicalKey::Abm), // 1A
        tonal_strength_x1000: 250,
        energy_overall: 92, // ~9.3
        functional_role: Some(FunctionalRole::PeakWeapon),
        vocal_class: VocalClass::Instrumental,
        intro_atonal: false,
        outro_atonal: true,
        total_beats: 384,
        beat_grid: Some(&grid),
        phrases: &[],
        beat_features: &atonal_frames,
        vocal_presence: Some(&pvdi),
    };
    let ctx_to = LintTrackContext {
        bpm: 126.0,
        key: Some(MusicalKey::Dm), // 7A (tritone clash -> exempted by atonal outro!)
        tonal_strength_x1000: 800,
        energy_overall: 30, // ~3.6 -> large drop waived by Breather role!
        functional_role: Some(FunctionalRole::Breather),
        vocal_class: VocalClass::Instrumental,
        intro_atonal: false,
        outro_atonal: false,
        total_beats: 384,
        beat_grid: Some(&grid),
        phrases: &[],
        beat_features: &atonal_frames,
        vocal_presence: Some(&pvdi),
    };

    let started = std::time::Instant::now();
    let diags = lint_transition(
        &TransitionLintInput {
            transition: &compiled,
            from: &ctx_from,
            to: &ctx_to,
            from_eff_bpm: 126.0,
            from_eff_key: Some(MusicalKey::Abm),
            to_target_bpm: 126.0,
            to_pitch_mode: PitchMode::KeyLockOn,
            to_eff_key: Some(MusicalKey::Dm),
            is_act_boundary: false,
        },
        &style,
    );
    let elapsed = started.elapsed();

    assert!(
        diags.is_empty(),
        "atonal drum tail must exempt E004 and Breather role must exempt W006: {diags:?}"
    );
    assert!(
        elapsed < std::time::Duration::from_millis(5),
        "deterministic linter exceeded 5 ms budget: {elapsed:?}"
    );

    // Key Lock ON exceeding 6.5% stretch triggers E005.
    let stretch_diags = lint_transition(
        &TransitionLintInput {
            transition: &compiled,
            from: &ctx_from,
            to: &ctx_to,
            from_eff_bpm: 126.0,
            from_eff_key: Some(MusicalKey::Abm),
            to_target_bpm: 136.0, // +7.9% > 6.5%
            to_pitch_mode: PitchMode::KeyLockOn,
            to_eff_key: Some(MusicalKey::Dm),
            is_act_boundary: false,
        },
        &style,
    );
    assert!(
        stretch_diags
            .iter()
            .any(|d| d.code == LintCode::E005PitchOrDetuneLimit)
    );
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: None,
        ..ProptestConfig::default()
    })]

    #[test]
    fn proptest_camelot_rotation_full_24_keys_x_minus12_to_12(
        key_idx in 0_u8..24_u8,
        k in -12_i8..=12_i8,
    ) {
        let key = MusicalKey::ALL[usize::from(key_idx)];
        let shifted = shift_key_semitones(key, k);
        prop_assert_eq!(shift_key_semitones(shifted, -k), key);
        prop_assert_eq!(shifted.is_minor(), key.is_minor());

        // Check that all 12 semitone shifts 0..12 visit all 12 distinct keys in the same A/B ring.
        let mut ring = HashSet::new();
        for step in 0_i8..12_i8 {
            ring.insert(shift_key_semitones(key, step));
        }
        prop_assert_eq!(ring.len(), 12);
    }

    #[test]
    fn proptest_half_double_time_invariance(
        base_bpm in 65.0_f32..95.0_f32,
        key_idx in 0_u8..24_u8,
    ) {
        let style = StyleProfile::dnb_roller();
        let key = MusicalKey::ALL[usize::from(key_idx)];
        let half_track = default_compat_view(base_bpm, Some(key));
        let double_bpm = base_bpm * 2.0;
        let double_track = default_compat_view(double_bpm, Some(key));

        // 1x against 2x target must match with 0% platter speed delta via 2.0x multiplier!
        let eval_up = evaluate_dual_mode(
            &double_track,
            double_bpm,
            Some(key),
            &half_track,
            double_bpm,
            7.0,
            &style.compatibility,
            &style.genre.allowed_modes,
        );
        prop_assert!(eval_up.best.feasible);
        prop_assert!((eval_up.best.half_double_multiplier - 2.0).abs() < 1e-5);
        prop_assert!(eval_up.best.tempo_delta_pct.abs() < 1e-3);
        prop_assert_eq!(eval_up.best.effective_key, Some(key));

        // 2x against 1x target must match with 0% platter speed delta via 0.5x multiplier!
        let eval_down = evaluate_dual_mode(
            &half_track,
            base_bpm,
            Some(key),
            &double_track,
            base_bpm,
            7.0,
            &style.compatibility,
            &style.genre.allowed_modes,
        );
        prop_assert!(eval_down.best.feasible);
        prop_assert!((eval_down.best.half_double_multiplier - 0.5).abs() < 1e-5);
        prop_assert!(eval_down.best.tempo_delta_pct.abs() < 1e-3);
        prop_assert_eq!(eval_down.best.effective_key, Some(key));
    }

    #[test]
    fn proptest_weight_renormalization_without_vibe(
        w0 in 0.01_f32..5.0_f32,
        w1 in 0.01_f32..5.0_f32,
        w_vibe in 0.0_f32..5.0_f32,
        w3 in 0.01_f32..5.0_f32,
        w4 in 0.01_f32..5.0_f32,
        w5 in 0.01_f32..5.0_f32,
        w6 in 0.01_f32..5.0_f32,
    ) {
        let mut policy = StyleProfile::house_marathon().compatibility;
        policy.w_tempo = w0;
        policy.w_harmonic = w1;
        policy.w_vibe_embedding = w_vibe;
        policy.w_energy_match = w3;
        policy.w_vocal_safety = w4;
        policy.w_groove_swing = w5;
        policy.w_role_flow = w6;

        let without_vibe = normalized_weights(&policy, false);
        let with_vibe = normalized_weights(&policy, true);
        let sum_no_vibe: f32 = without_vibe.iter().sum();
        let sum_vibe: f32 = with_vibe.iter().sum();
        prop_assert!((sum_no_vibe - 1.0).abs() < 1e-4);
        prop_assert!((sum_vibe - 1.0).abs() < 1e-4);
        prop_assert_eq!(without_vibe[2].to_bits(), 0.0_f32.to_bits());
    }
}
