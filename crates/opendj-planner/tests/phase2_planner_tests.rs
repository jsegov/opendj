use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::str::FromStr;
use std::time::Instant;

use json_patch::{
    CopyOperation, MoveOperation, Patch, PatchOperation, RemoveOperation, ReplaceOperation,
};
use opendj_core::{FunctionalRole, MusicalKey, PhraseLabel, TrackId, TrackPhrase, VocalClass};
use opendj_planner::{
    ArcActSpec, ArcSpec, BridgeRequest, CatalogTrack, NoopSemanticScorer, PendingSetProposal,
    PinnedSlotSpec, PitchMode, PivotLane, PivotRequest, PlannerCatalog, PlannerError,
    SemanticScorer, SetLengthTarget, SetPlan, SolverConfig, StyleProfile, apply_cherry_picked_ops,
    apply_pin_guarded_patch, build_plan_patch, find_bridge_tracks, propose_next_tracks,
    resolve_style_profile, solve_set_arc,
};
use serde_json::json;
use uuid::Uuid;

type TestResult = Result<(), Box<dyn Error>>;

/// Simple deterministic PRNG (xorshift64*) for reproducible synthetic 50,000-track catalogs.
struct DeterministicRng(u64);

impl DeterministicRng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) / ((1_u32 << 24) as f32)
    }

    fn range_u8(&mut self, lo: u8, hi: u8) -> u8 {
        if hi <= lo {
            return lo;
        }
        let span = u64::from(hi - lo) + 1;
        let offset = u8::try_from(self.next_u64() % span).unwrap_or(0);
        lo.saturating_add(offset)
    }

    fn range_u32(&mut self, lo: u32, hi: u32) -> u32 {
        if hi <= lo {
            return lo;
        }
        let span = u64::from(hi - lo) + 1;
        let offset = u32::try_from(self.next_u64() % span).unwrap_or(0);
        lo.saturating_add(offset)
    }
}

fn make_standard_phrases(bpm: f32, duration_sec: u32, vocal: VocalClass) -> Vec<TrackPhrase> {
    let beats_f = (f64::from(duration_sec) * f64::from(bpm) / 60.0).round();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let total_bars = ((beats_f as u32) / 4).max(64);
    let intro_end = 16_u32.min(total_bars / 4).max(4);
    let outro_start = ((total_bars.saturating_sub(32)) / 16) * 16;
    let outro_start = outro_start.max(intro_end + 16).min(total_bars - 4);
    let bar_ms = {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            ((4.0 * 60_000.0) / f64::from(bpm.max(60.0))).round() as u32
        }
    };

    vec![
        TrackPhrase {
            phrase_index: 0,
            start_bar: 0,
            end_bar: intro_end,
            start_beat: 0,
            end_beat: intro_end * 4,
            start_ms: 0,
            end_ms: intro_end * bar_ms,
            label: PhraseLabel::Intro,
            pssi_kind: 1,
            energy: 50,
            lufs_x100: -1000,
            bass_energy: 55,
            mid_energy: 35,
            high_energy: 50,
            kick_presence: 75,
            vocal_ratio_x1000: 0,
            vocal_class: VocalClass::Instrumental,
            tonal_strength_x1000: 700,
            chroma: None,
            is_mix_in_ok: true,
            is_mix_out_ok: false,
        },
        TrackPhrase {
            phrase_index: 1,
            start_bar: intro_end,
            end_bar: outro_start,
            start_beat: intro_end * 4,
            end_beat: outro_start * 4,
            start_ms: intro_end * bar_ms,
            end_ms: outro_start * bar_ms,
            label: PhraseLabel::Groove,
            pssi_kind: 2,
            energy: 75,
            lufs_x100: -850,
            bass_energy: 82,
            mid_energy: 65,
            high_energy: 70,
            kick_presence: 88,
            vocal_ratio_x1000: match vocal {
                VocalClass::Instrumental => 0,
                VocalClass::Chops => 250,
                VocalClass::Lead => 800,
            },
            vocal_class: vocal,
            tonal_strength_x1000: 780,
            chroma: None,
            is_mix_in_ok: false,
            is_mix_out_ok: false,
        },
        TrackPhrase {
            phrase_index: 2,
            start_bar: outro_start,
            end_bar: total_bars,
            start_beat: outro_start * 4,
            end_beat: total_bars * 4,
            start_ms: outro_start * bar_ms,
            end_ms: total_bars * bar_ms,
            label: PhraseLabel::Outro,
            pssi_kind: 5,
            energy: 55,
            lufs_x100: -980,
            bass_energy: 60,
            mid_energy: 35,
            high_energy: 55,
            kick_presence: 78,
            vocal_ratio_x1000: 0,
            vocal_class: VocalClass::Instrumental,
            tonal_strength_x1000: 680,
            chroma: None,
            is_mix_in_ok: false,
            is_mix_out_ok: true,
        },
    ]
}

#[allow(clippy::too_many_arguments)]
fn make_track(
    id_num: u64,
    title: impl Into<String>,
    artist: impl Into<String>,
    bpm: f32,
    key: Option<MusicalKey>,
    duration_sec: u32,
    energy: u8,
    vocal_class: VocalClass,
    role: Option<FunctionalRole>,
    subgenre: Option<&str>,
) -> CatalogTrack {
    CatalogTrack {
        track_uuid: TrackId::from_u64(id_num),
        track_id: i64::try_from(id_num).ok(),
        title: title.into(),
        artist: artist.into(),
        artist_id: 0,
        bpm,
        key,
        duration_sec,
        energy_overall: energy,
        energy_peak: energy.saturating_add(8).min(100),
        bass_density: 72,
        mid_density: 55,
        kick_strength: 78,
        perc_brightness: 60,
        groove_swing_x1000: 510,
        vocal_ratio_x1000: match vocal_class {
            VocalClass::Instrumental => 0,
            VocalClass::Chops => 220,
            VocalClass::Lead => 780,
        },
        vocal_class,
        intro_mix_bars: 16,
        outro_mix_bars: 32,
        intro_atonal: false,
        outro_atonal: false,
        functional_role: role,
        subgenre_primary: subgenre.map(str::to_owned),
        tags: Vec::new(),
        phrases: make_standard_phrases(bpm, duration_sec, vocal_class),
    }
}

fn generate_synthetic_catalog(
    count: usize,
    bpm_lo: f32,
    bpm_hi: f32,
    duration_lo: u32,
    duration_hi: u32,
    seed: u64,
    with_phrases: bool,
) -> PlannerCatalog {
    let mut rng = DeterministicRng::new(seed);
    let roles = [
        FunctionalRole::Opener,
        FunctionalRole::Roller,
        FunctionalRole::Bridge,
        FunctionalRole::PeakWeapon,
        FunctionalRole::Breather,
    ];
    let subgenres = [
        "deep house",
        "tech house",
        "minimal house",
        "soulful house",
        "progressive house",
        "techno",
    ];
    let artist_pool = (count / 8).clamp(40, 2_500);

    let mut tracks = Vec::with_capacity(count);
    for i in 0..count {
        let id_num = (i as u64) + 1;
        let bpm = bpm_lo + rng.next_f32() * (bpm_hi - bpm_lo);
        let bpm = (bpm * 2.0).round() / 2.0; // realistic 0.5 BPM increments
        let key_idx = usize::try_from(rng.next_u64() % 24).unwrap_or(0);
        let key = Some(MusicalKey::ALL[key_idx]);
        let duration_sec = rng.range_u32(duration_lo, duration_hi);
        let energy = rng.range_u8(35, 95);
        let vocal_roll = rng.next_u64() % 10;
        let vocal_class = if vocal_roll < 6 {
            VocalClass::Instrumental
        } else if vocal_roll < 9 {
            VocalClass::Chops
        } else {
            VocalClass::Lead
        };
        let role = Some(roles[usize::try_from(rng.next_u64() % 5).unwrap_or(1)]);
        let sub = subgenres[usize::try_from(rng.next_u64() % 6).unwrap_or(0)];
        let artist_num = (i % artist_pool) + 1;

        let mut track = CatalogTrack {
            track_uuid: TrackId::from_u64(id_num),
            track_id: i64::try_from(id_num).ok(),
            title: format!("Synthetic Track #{id_num}"),
            artist: format!("Artist {artist_num}"),
            artist_id: 0,
            bpm,
            key,
            duration_sec,
            energy_overall: energy,
            energy_peak: energy.saturating_add(7).min(100),
            bass_density: rng.range_u8(45, 95),
            mid_density: rng.range_u8(35, 85),
            kick_strength: rng.range_u8(45, 96),
            perc_brightness: rng.range_u8(30, 95),
            groove_swing_x1000: u16::from(rng.range_u8(0, 30)) + 500,
            vocal_ratio_x1000: match vocal_class {
                VocalClass::Instrumental => 0,
                VocalClass::Chops => 220,
                VocalClass::Lead => 760,
            },
            vocal_class,
            intro_mix_bars: 16,
            outro_mix_bars: 32,
            intro_atonal: false,
            outro_atonal: false,
            functional_role: role,
            subgenre_primary: Some(sub.to_owned()),
            tags: vec![sub.to_owned()],
            phrases: if with_phrases {
                make_standard_phrases(bpm, duration_sec, vocal_class)
            } else {
                Vec::new()
            },
        };
        if i % 11 == 0 {
            track.outro_atonal = true;
        }
        tracks.push(track);
    }

    PlannerCatalog::new(tracks)
}

#[derive(Default)]
struct MockSemanticScorer {
    outro_intro: HashMap<(TrackId, TrackId), f32>,
    track_sim: HashMap<(TrackId, TrackId), f32>,
    query_sim: HashMap<(String, TrackId), f32>,
}

impl SemanticScorer for MockSemanticScorer {
    fn track_similarity(&self, a: TrackId, b: TrackId) -> Option<f32> {
        self.track_sim
            .get(&(a, b))
            .or_else(|| self.track_sim.get(&(b, a)))
            .copied()
    }

    fn outro_to_intro_similarity(&self, from: TrackId, to: TrackId) -> Option<f32> {
        self.outro_intro.get(&(from, to)).copied()
    }

    fn query_similarity(&self, query_key: &str, track: TrackId) -> Option<f32> {
        self.query_sim.get(&(query_key.to_owned(), track)).copied()
    }
}

#[allow(clippy::print_stdout)]
fn report_benchmark(label: &str, detail: &str) {
    println!("[BENCH] {label}: {detail}");
}

fn assert_plan_invariants(plan: &SetPlan, catalog: &PlannerCatalog, cooldown: u32) {
    assert!(plan.validate().is_ok());
    let mut seen_uuids = HashSet::with_capacity(plan.slots.len());
    for slot in &plan.slots {
        assert!(
            seen_uuids.insert(slot.track_uuid),
            "duplicate track_uuid {} in set plan",
            slot.track_uuid
        );
    }

    if cooldown > 0 && catalog.distinct_artist_count() > (cooldown as usize) + 2 {
        let mut last_artist_pos: HashMap<u32, usize> = HashMap::new();
        for (idx, slot) in plan.slots.iter().enumerate() {
            if let Some(track) = catalog.get_by_uuid(slot.track_uuid)
                && track.artist_id != 0
            {
                if let Some(&prev) = last_artist_pos.get(&track.artist_id) {
                    assert!(
                        idx - prev > cooldown as usize,
                        "artist_id {} repeated at slots {prev} and {idx} violating cooldown {cooldown}",
                        track.artist_id
                    );
                }
                last_artist_pos.insert(track.artist_id, idx);
            }
        }
    }
}

#[test]
fn wire_format_phase2_enums_and_ir_roundtrip() -> TestResult {
    // PivotLane canonical snake_case wire format
    for (lane, expected) in [
        (PivotLane::Maintain, "maintain"),
        (PivotLane::PivotSoulfulDeep, "pivot_soulful_deep"),
        (PivotLane::PivotTechnoPeak, "pivot_techno_peak"),
        (PivotLane::EnergyLift, "energy_lift"),
        (PivotLane::BreatherReset, "breather_reset"),
    ] {
        let encoded = serde_json::to_string(&lane)?;
        assert_eq!(encoded, format!("\"{expected}\""));
        let decoded: PivotLane = serde_json::from_str(&encoded)?;
        assert_eq!(decoded, lane);
        assert_eq!(lane.to_string(), expected);
        assert_eq!(PivotLane::from_str(expected)?, lane);
    }
    assert!(matches!(
        PivotLane::from_str("unknown_lane"),
        Err(PlannerError::InvalidEnumValue { .. })
    ));

    // SetLengthTarget serde roundtrip
    let dur = SetLengthTarget::DurationMinutes(240);
    let dur_json = serde_json::to_string(&dur)?;
    assert!(dur_json.contains("duration_minutes"));
    assert_eq!(serde_json::from_str::<SetLengthTarget>(&dur_json)?, dur);

    let cnt = SetLengthTarget::TrackCount(12);
    let cnt_json = serde_json::to_string(&cnt)?;
    assert!(cnt_json.contains("track_count"));
    assert_eq!(serde_json::from_str::<SetLengthTarget>(&cnt_json)?, cnt);

    // Solve a small set and verify SetPlan & PendingSetProposal JSON round-trip
    let catalog = generate_synthetic_catalog(120, 122.0, 128.0, 320, 420, 77, true);
    let arc = ArcSpec::club_space_sunrise(SetLengthTarget::TrackCount(6));
    let plan = solve_set_arc(
        &catalog,
        &arc,
        &SolverConfig::default(),
        &NoopSemanticScorer,
    )?;
    let json_str = plan.to_json_pretty()?;
    let decoded = SetPlan::from_json(&json_str)?;
    assert_eq!(decoded, plan);

    let proposal = PendingSetProposal {
        proposal_id: Uuid::new_v4(),
        summary: "Test proposal".to_owned(),
        patch: Patch::default(),
        inverse_patch: Patch::default(),
        op_descriptions: Vec::new(),
        resulting_plan: plan.clone(),
        lint_errors_before: plan.lint_errors,
        lint_errors_after: plan.lint_errors,
        auto_repairs_applied: Vec::new(),
    };
    let prop_json = serde_json::to_string(&proposal)?;
    let prop_back: PendingSetProposal = serde_json::from_str(&prop_json)?;
    assert_eq!(prop_back, proposal);
    Ok(())
}

#[test]
fn solve_4h_set_over_50k_tracks_under_400ms_release() -> TestResult {
    let build_started = Instant::now();
    let catalog = generate_synthetic_catalog(50_000, 120.0, 130.0, 320, 420, 42_4242, false);
    let catalog_build_ms = build_started.elapsed().as_secs_f64() * 1_000.0;

    let arc = ArcSpec::club_space_sunrise(SetLengthTarget::DurationMinutes(240));
    let config = SolverConfig::default();

    let solve_started = Instant::now();
    let plan = solve_set_arc(&catalog, &arc, &config, &NoopSemanticScorer)?;
    let solve_ms = solve_started.elapsed().as_secs_f64() * 1_000.0;

    report_benchmark(
        "4h_50k_solve",
        &format!(
            "solve={solve_ms:.2} ms (catalog_build={catalog_build_ms:.2} ms), slots={}, duration={}s ({:.1} min), lint_errors={}, lint_warnings={}",
            plan.slots.len(),
            plan.total_duration_sec,
            f64::from(plan.total_duration_sec) / 60.0,
            plan.lint_errors,
            plan.lint_warnings
        ),
    );

    assert_plan_invariants(&plan, &catalog, arc.artist_cooldown_slots);
    assert!(
        (55..=75).contains(&plan.slots.len()),
        "expected ~60-70 slots for 4h Club Space marathon, got {}",
        plan.slots.len()
    );
    let target_sec = 240_u32 * 60;
    let err_pct =
        (f64::from(plan.total_duration_sec) - f64::from(target_sec)).abs() / f64::from(target_sec);
    assert!(
        err_pct <= 0.05,
        "4h duration {}s exceeded ±5% tolerance around {target_sec}s (err={:.2}%)",
        plan.total_duration_sec,
        err_pct * 100.0
    );
    assert_eq!(plan.lint_errors, 0, "expected zero blocking lint errors");

    if !cfg!(debug_assertions) {
        assert!(
            solve_ms < 400.0,
            "4h / 50k track release solve took {solve_ms:.2} ms, exceeding 400 ms P95 budget"
        );
    }

    Ok(())
}

#[test]
fn dynamic_durations_60m_120m_240m_and_exact_track_count_12() -> TestResult {
    let catalog = generate_synthetic_catalog(600, 121.0, 129.0, 320, 420, 9001, true);
    let style = StyleProfile::house_marathon();
    let config = SolverConfig::default();

    for mins in [60_u32, 120_u32, 240_u32] {
        let arc = ArcSpec::dynamic_for_style(
            format!("Dynamic {mins}m House Set"),
            format!("{mins} minute deep/tech house flow"),
            &style,
            SetLengthTarget::DurationMinutes(mins),
        );
        let plan = solve_set_arc(&catalog, &arc, &config, &NoopSemanticScorer)?;
        assert_plan_invariants(&plan, &catalog, arc.artist_cooldown_slots);

        let target_sec = mins * 60;
        let err_pct = (f64::from(plan.total_duration_sec) - f64::from(target_sec)).abs()
            / f64::from(target_sec);
        assert!(
            err_pct <= 0.05,
            "{mins}m set duration {}s outside ±5% of {target_sec}s (err={:.2}%)",
            plan.total_duration_sec,
            err_pct * 100.0
        );
        assert_eq!(plan.transitions.len(), plan.slots.len() - 1);
    }

    let exact_arc = ArcSpec::dynamic_for_style(
        "Exact 12-Track Set",
        "12 tight tracks",
        &style,
        SetLengthTarget::TrackCount(12),
    );
    let exact_plan = solve_set_arc(&catalog, &exact_arc, &config, &NoopSemanticScorer)?;
    assert_plan_invariants(&exact_plan, &catalog, exact_arc.artist_cooldown_slots);
    assert_eq!(exact_plan.slots.len(), 12);
    assert_eq!(exact_plan.transitions.len(), 11);

    Ok(())
}

#[test]
fn anti_overfitting_all_six_style_profiles_and_custom_profile() -> TestResult {
    let config = SolverConfig::default();

    for profile_id in StyleProfile::BUILTIN_IDS {
        let style = resolve_style_profile(profile_id, &[])?;
        let (bpm_lo, bpm_hi) = style.genre.bpm_band;
        let catalog = generate_synthetic_catalog(240, bpm_lo, bpm_hi, 240, 360, 1337, true);
        let arc = ArcSpec::dynamic_for_style(
            format!("Anti-Overfit {profile_id}"),
            format!("Verify {profile_id} style profile"),
            &style,
            SetLengthTarget::TrackCount(10),
        );
        let plan = solve_set_arc(&catalog, &arc, &config, &NoopSemanticScorer)?;
        assert_plan_invariants(&plan, &catalog, arc.artist_cooldown_slots);
        assert_eq!(plan.style_profile_id, profile_id);
        assert_eq!(plan.slots.len(), 10);
        assert_eq!(plan.transitions.len(), 9);
        assert_eq!(
            plan.lint_errors, 0,
            "expected zero blocking lint errors for profile {profile_id}, got {}",
            plan.lint_errors
        );
        for tr in &plan.transitions {
            assert!(
                style.genre.allowed_modes.contains(&tr.recipe.mode),
                "profile {profile_id} produced disallowed transition mode {}",
                tr.recipe.mode
            );
        }
    }

    // Custom StyleProfile registry + per-act override verification
    let mut custom = StyleProfile::house_marathon();
    custom.id = "custom_afro_sunset".to_owned();
    custom.genre.id = "custom_afro_sunset".to_owned();
    custom.genre.display_name = "Afro Sunset".to_owned();
    custom.genre.bpm_band = (116.0, 122.0);
    let resolved = resolve_style_profile("custom_afro_sunset", std::slice::from_ref(&custom))?;
    assert_eq!(resolved.id, "custom_afro_sunset");
    assert!(matches!(
        resolve_style_profile("does_not_exist", &[]),
        Err(PlannerError::UnknownStyleProfile(_))
    ));

    let catalog = generate_synthetic_catalog(200, 116.0, 128.0, 300, 380, 555, true);
    let mut arc = ArcSpec::dynamic_for_style(
        "Hybrid Afro -> Tech House",
        "Per-act style profile override test",
        &custom,
        SetLengthTarget::TrackCount(9),
    );
    arc.acts[0].style_profile_id = Some("custom_afro_sunset".to_owned());
    arc.acts[1].style_profile_id = Some("tech_house_club".to_owned());
    arc.acts[1].target_bpm_min = 124.0;
    arc.acts[1].target_bpm_max = 127.0;
    arc.acts[2].style_profile_id = Some("house_marathon".to_owned());

    let custom_cfg = SolverConfig {
        custom_profiles: vec![custom],
        ..SolverConfig::default()
    };
    let hybrid_plan = solve_set_arc(&catalog, &arc, &custom_cfg, &NoopSemanticScorer)?;
    assert_plan_invariants(&hybrid_plan, &catalog, arc.artist_cooldown_slots);
    assert_eq!(hybrid_plan.slots.len(), 9);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn pinned_slot_lookahead_steering_and_immutability_patch_guards() -> TestResult {
    // Construct a catalog spanning 122..130 BPM across keys 8A -> 9A -> 10A -> 11A
    let mut tracks = Vec::new();
    let keys = [
        MusicalKey::Am,  // 8A
        MusicalKey::Em,  // 9A
        MusicalKey::Bm,  // 10A
        MusicalKey::Fsm, // 11A
        MusicalKey::A,   // 11B
    ];
    let mut next_id = 1_u64;
    for step in 0_u8..9_u8 {
        let bpm = 122.0 + f32::from(step);
        let energy = 48_u8 + step.saturating_mul(5);
        for (k_i, &key) in keys.iter().enumerate() {
            for variant in 0..3 {
                tracks.push(make_track(
                    next_id,
                    format!("Track {bpm:.0} {key} v{variant}"),
                    format!("Artist {next_id}"),
                    bpm,
                    Some(key),
                    360,
                    energy.min(95),
                    VocalClass::Instrumental,
                    Some(FunctionalRole::Roller),
                    Some("house"),
                ));
                next_id += 1;
                let _ = k_i;
            }
        }
    }

    // Dedicated high-energy 129 BPM 11A weapon pinned at slot 6
    let pinned_weapon = make_track(
        99_999,
        "Terrace Peak Anchor",
        "Headliner Anchor",
        129.0,
        Some(MusicalKey::Fsm), // 11A
        360,
        88,
        VocalClass::Instrumental,
        Some(FunctionalRole::PeakWeapon),
        Some("tech house"),
    );
    let pinned_uuid = pinned_weapon.track_uuid;
    tracks.push(pinned_weapon);

    let catalog = PlannerCatalog::new(tracks);
    let mut arc = ArcSpec::dynamic_for_style(
        "Pinned Steering Test",
        "Steer smoothly into slot 6 anchor",
        &StyleProfile::house_marathon(),
        SetLengthTarget::TrackCount(9),
    );
    arc.acts = vec![ArcActSpec {
        name: "Steady Build".to_owned(),
        fraction: 1.0,
        target_energy_start: 48,
        target_energy_end: 65,
        target_bpm_min: 122.0,
        target_bpm_max: 124.0,
        style_profile_id: None,
        vibe_tags: Vec::new(),
        vibe_prompt: None,
    }];
    arc.pinned_slots = vec![PinnedSlotSpec {
        slot_index: 6,
        track_uuid: pinned_uuid,
    }];

    let base_plan = solve_set_arc(
        &catalog,
        &arc,
        &SolverConfig::default(),
        &NoopSemanticScorer,
    )?;
    assert_plan_invariants(&base_plan, &catalog, arc.artist_cooldown_slots);

    // Verify slot 6 is pinned to the exact anchor
    assert!(base_plan.slots[6].pinned);
    assert_eq!(base_plan.slots[6].track_uuid, pinned_uuid);

    // Verify 3-slot lookahead steering pulled slot 5 into clean range of 129 BPM / 11A
    let slot5_track = catalog
        .get_by_uuid(base_plan.slots[5].track_uuid)
        .ok_or("missing slot 5 track")?;
    assert!(
        slot5_track.bpm >= 125.0,
        "expected lookahead steering to elevate slot 5 BPM toward 129.0, got {}",
        slot5_track.bpm
    );
    assert!(
        base_plan.transitions[5].compat_score >= 0.70,
        "expected strong compatibility entering pinned slot 6, got {}",
        base_plan.transitions[5].compat_score
    );

    // --- Pin-guarded RFC 6902 patch hard-block tests ---
    let blocked_patches: Vec<(&str, Patch)> = vec![
        (
            "replace pinned slot track_uuid",
            Patch(vec![PatchOperation::Replace(ReplaceOperation {
                path: "/slots/6/track_uuid".parse()?,
                value: json!(TrackId::from_u64(1)),
            })]),
        ),
        (
            "attempt to unpin pinned slot",
            Patch(vec![PatchOperation::Replace(ReplaceOperation {
                path: "/slots/6/pinned".parse()?,
                value: json!(false),
            })]),
        ),
        (
            "remove pinned slot directly",
            Patch(vec![PatchOperation::Remove(RemoveOperation {
                path: "/slots/6".parse()?,
            })]),
        ),
        (
            "remove entire /slots array",
            Patch(vec![PatchOperation::Remove(RemoveOperation {
                path: "/slots".parse()?,
            })]),
        ),
        (
            "replace entire /slots array deleting pinned slot",
            Patch(vec![PatchOperation::Replace(ReplaceOperation {
                path: "/slots".parse()?,
                value: json!([]),
            })]),
        ),
        (
            "move FROM pinned slot",
            Patch(vec![PatchOperation::Move(MoveOperation {
                from: "/slots/6".parse()?,
                path: "/slots/2".parse()?,
            })]),
        ),
        (
            "move TO pinned slot",
            Patch(vec![PatchOperation::Move(MoveOperation {
                from: "/slots/2".parse()?,
                path: "/slots/6".parse()?,
            })]),
        ),
        (
            "copy FROM pinned slot",
            Patch(vec![PatchOperation::Copy(CopyOperation {
                from: "/slots/6".parse()?,
                path: "/slots/2".parse()?,
            })]),
        ),
        (
            "copy TO pinned slot",
            Patch(vec![PatchOperation::Copy(CopyOperation {
                from: "/slots/2".parse()?,
                path: "/slots/6".parse()?,
            })]),
        ),
        (
            "remove earlier unpinned slot shifting pinned slot 6",
            Patch(vec![PatchOperation::Remove(RemoveOperation {
                path: "/slots/1".parse()?,
            })]),
        ),
    ];

    for (label, bad_patch) in blocked_patches {
        let res = apply_pin_guarded_patch(&base_plan, &bad_patch);
        assert!(
            matches!(
                res,
                Err(PlannerError::PinnedSlotImmutable { slot_index: 6 })
            ),
            "expected PinnedSlotImmutable {{ slot_index: 6 }} for '{label}', got {res:?}"
        );
    }

    // --- Valid unpinned edits + exact bit-for-bit inverse-patch rollback + cherry-picking ---
    let mut edited = base_plan.clone();
    edited.title = "Updated Sunrise Edition".to_owned();
    edited.slots[1].notes = "Bring in high-pass filter gently".to_owned();
    edited.slots[3].notes = "Hold 16-beat loop before drop".to_owned();

    let full_diff = build_plan_patch(&base_plan, &edited)?;
    assert_eq!(full_diff.0.len(), 3, "expected 3 minimal diff operations");

    let patched = apply_pin_guarded_patch(&base_plan, &full_diff)?;
    assert_eq!(patched.plan, edited);
    assert_eq!(patched.op_descriptions.len(), 3);

    // Apply exact inverse_patch -> bit-for-bit restoration of base_plan
    let reverted = apply_pin_guarded_patch(&patched.plan, &patched.inverse_patch)?;
    assert_eq!(
        serde_json::to_value(&reverted.plan)?,
        serde_json::to_value(&base_plan)?,
        "inverse patch must restore base plan bit-for-bit"
    );

    // Cherry-pick only ops [0, 2], skipping op 1
    let cherry = apply_cherry_picked_ops(&base_plan, &full_diff, &[2, 0, 0])?;
    assert_eq!(cherry.applied_patch.0.len(), 2);
    assert_eq!(cherry.op_descriptions.len(), 2);
    // Verify exactly 2 of the 3 mutations landed and the skipped one stayed at base value
    let mut changed_count = 0_u32;
    if cherry.plan.title == edited.title {
        changed_count += 1;
    }
    if cherry.plan.slots[1].notes == edited.slots[1].notes {
        changed_count += 1;
    }
    if cherry.plan.slots[3].notes == edited.slots[3].notes {
        changed_count += 1;
    }
    assert_eq!(changed_count, 2);

    // Cherry-picked inverse patch also rolls back bit-for-bit
    let cherry_reverted = apply_pin_guarded_patch(&cherry.plan, &cherry.inverse_patch)?;
    assert_eq!(cherry_reverted.plan, base_plan);

    // Out-of-bounds cherry-pick index rejected cleanly
    assert!(matches!(
        apply_cherry_picked_ops(&base_plan, &full_diff, &[99]),
        Err(PlannerError::InvalidPatch(_))
    ));

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn bridge_astar_yen_1_to_3_hops_and_unreachable_island() -> TestResult {
    let from = make_track(
        1,
        "Deep Warmup 122",
        "Deep Artist",
        122.0,
        Some(MusicalKey::Am), // 8A
        360,
        55,
        VocalClass::Instrumental,
        Some(FunctionalRole::Opener),
        Some("deep house"),
    );
    let to = make_track(
        2,
        "Tech Weapon 130",
        "Tech Artist",
        130.0,
        Some(MusicalKey::Bm), // 10A
        360,
        82,
        VocalClass::Instrumental,
        Some(FunctionalRole::PeakWeapon),
        Some("tech house"),
    );

    // 3 competing 1-hop bridges at 126 BPM in 9A (Em)
    let bridge_a = make_track(
        10,
        "Bridge Alpha 126",
        "Bridge A",
        126.0,
        Some(MusicalKey::Em), // 9A
        360,
        68,
        VocalClass::Instrumental,
        Some(FunctionalRole::Bridge),
        Some("house"),
    );
    let bridge_b = make_track(
        11,
        "Bridge Beta 126",
        "Bridge B",
        126.0,
        Some(MusicalKey::Em), // 9A
        360,
        68,
        VocalClass::Instrumental,
        Some(FunctionalRole::Bridge),
        Some("house"),
    );
    let bridge_c = make_track(
        12,
        "Bridge Gamma 125.5",
        "Bridge C",
        125.5,
        Some(MusicalKey::Em), // 9A
        360,
        66,
        VocalClass::Instrumental,
        Some(FunctionalRole::Roller),
        Some("house"),
    );

    // Multi-hop (2-hop) chain: 116 BPM (6A) -> 122.5 (7A) -> 129.0 (8A) -> 136.0 (9A)
    let start_slow = make_track(
        100,
        "Slow Groove 116",
        "Slow A",
        116.0,
        Some(MusicalKey::Gm), // 6A
        360,
        50,
        VocalClass::Instrumental,
        Some(FunctionalRole::Opener),
        Some("deep house"),
    );
    let hop_1 = make_track(
        101,
        "Step One 122.5",
        "Step 1",
        122.5,
        Some(MusicalKey::Dm), // 7A
        360,
        60,
        VocalClass::Instrumental,
        Some(FunctionalRole::Bridge),
        Some("house"),
    );
    let hop_2 = make_track(
        102,
        "Step Two 129",
        "Step 2",
        129.0,
        Some(MusicalKey::Am), // 8A
        360,
        72,
        VocalClass::Instrumental,
        Some(FunctionalRole::Bridge),
        Some("tech house"),
    );
    let end_fast = make_track(
        103,
        "Fast Peak 136",
        "Fast B",
        136.0,
        Some(MusicalKey::Em), // 9A
        360,
        85,
        VocalClass::Instrumental,
        Some(FunctionalRole::PeakWeapon),
        Some("techno"),
    );

    // Unreachable DnB island at 174 BPM under house_marathon (no half/double-time, no tempo reset)
    let island_dnb = make_track(
        999,
        "Dnb Island 174",
        "DnB Artist",
        174.0,
        Some(MusicalKey::Am),
        300,
        90,
        VocalClass::Instrumental,
        Some(FunctionalRole::PeakWeapon),
        Some("dnb"),
    );

    let catalog = PlannerCatalog::new(vec![
        from.clone(),
        to.clone(),
        bridge_a.clone(),
        bridge_b.clone(),
        bridge_c.clone(),
        start_slow.clone(),
        hop_1.clone(),
        hop_2.clone(),
        end_fast.clone(),
        island_dnb.clone(),
    ]);

    let style = StyleProfile::house_marathon();

    // Give bridge_b a strong semantic similarity boost so it should rank #1 over identical bridge_a
    let mut scorer = MockSemanticScorer::default();
    scorer
        .outro_intro
        .insert((from.track_uuid, bridge_b.track_uuid), 0.98);
    scorer
        .outro_intro
        .insert((bridge_b.track_uuid, to.track_uuid), 0.96);
    scorer
        .outro_intro
        .insert((from.track_uuid, bridge_a.track_uuid), 0.30);
    scorer
        .outro_intro
        .insert((bridge_a.track_uuid, to.track_uuid), 0.30);

    // 1-hop ranked k=3 bridges
    let req = BridgeRequest::new(from.track_uuid, to.track_uuid, 2, 3);
    let paths = find_bridge_tracks(&catalog, &req, &style, &scorer)?;
    assert_eq!(paths.len(), 3, "expected 3 ranked bridge alternatives");
    assert_eq!(
        paths[0].hop_tracks,
        vec![bridge_b.track_uuid],
        "expected semantically boosted bridge_b to rank #1"
    );
    for w in paths.windows(2) {
        assert!(w[0].total_cost <= w[1].total_cost + 1e-6);
    }
    for path in &paths {
        assert!((1..=2).contains(&path.hop_tracks.len()));
        assert_eq!(path.edges.len(), path.hop_tracks.len() + 1);
        assert!(path.edges.iter().all(|e| e.dual_mode.best.feasible));
        assert!(path.summary.contains("hop bridge"));
    }

    // Excluded track must not appear in returned hops
    let mut excl_req = BridgeRequest::new(from.track_uuid, to.track_uuid, 2, 3);
    excl_req.excluded_tracks = vec![bridge_b.track_uuid];
    let excl_paths = find_bridge_tracks(&catalog, &excl_req, &style, &scorer)?;
    assert!(
        excl_paths
            .iter()
            .all(|p| !p.hop_tracks.contains(&bridge_b.track_uuid))
    );

    // 2-hop bridge (116 -> 122.5 -> 129 -> 136): 1 hop is impossible, 2 hops succeeds!
    let req_1hop_impossible = BridgeRequest::new(start_slow.track_uuid, end_fast.track_uuid, 1, 3);
    assert!(matches!(
        find_bridge_tracks(&catalog, &req_1hop_impossible, &style, &NoopSemanticScorer),
        Err(PlannerError::NoFeasiblePath { .. })
    ));

    let req_2hop = BridgeRequest::new(start_slow.track_uuid, end_fast.track_uuid, 3, 3);
    let paths_2hop = find_bridge_tracks(&catalog, &req_2hop, &style, &NoopSemanticScorer)?;
    assert_ne!(paths_2hop.len(), 0);
    assert_eq!(
        paths_2hop[0].hop_tracks,
        vec![hop_1.track_uuid, hop_2.track_uuid]
    );
    assert_eq!(paths_2hop[0].edges.len(), 3);

    // Unreachable 174 BPM island under house_marathon -> explicit NoFeasiblePath
    let req_island = BridgeRequest::new(from.track_uuid, island_dnb.track_uuid, 3, 5);
    let island_res = find_bridge_tracks(&catalog, &req_island, &style, &NoopSemanticScorer);
    assert!(
        matches!(island_res, Err(PlannerError::NoFeasiblePath { .. })),
        "expected explicit NoFeasiblePath on unreachable island, got {island_res:?}"
    );

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn vibe_pivot_5_lanes_under_20ms_with_semantic_and_dual_mode() -> TestResult {
    // Build a 10,000+ track realistic background catalog + 5 targeted lane champions + KL-OFF snap candidate
    let mut bg = generate_synthetic_catalog(10_000, 118.0, 134.0, 300, 420, 2026, false)
        .tracks()
        .to_vec();

    let current = CatalogTrack {
        track_uuid: TrackId::from_u64(500_001),
        track_id: Some(500_001),
        title: "Current Roller 126".to_owned(),
        artist: "Current DJ".to_owned(),
        artist_id: 0,
        bpm: 126.0,
        key: Some(MusicalKey::Am), // 8A
        duration_sec: 360,
        energy_overall: 68,
        energy_peak: 76,
        bass_density: 72,
        mid_density: 55,
        kick_strength: 75,
        perc_brightness: 60,
        groove_swing_x1000: 515,
        vocal_ratio_x1000: 0,
        vocal_class: VocalClass::Instrumental,
        intro_mix_bars: 16,
        outro_mix_bars: 32,
        intro_atonal: false,
        outro_atonal: false,
        functional_role: Some(FunctionalRole::Roller),
        subgenre_primary: Some("tech house".to_owned()),
        tags: vec!["tech house".to_owned(), "groove".to_owned()],
        phrases: Vec::new(),
    };

    let maintain_champ = CatalogTrack {
        track_uuid: TrackId::from_u64(500_002),
        track_id: Some(500_002),
        title: "Groove Twin 126".to_owned(),
        artist: "Groove Twin Artist".to_owned(),
        artist_id: 0,
        bpm: 126.0,
        key: Some(MusicalKey::Am), // 8A same key
        duration_sec: 360,
        energy_overall: 68,
        energy_peak: 76,
        bass_density: 72,
        mid_density: 55,
        kick_strength: 75,
        perc_brightness: 60,
        groove_swing_x1000: 515,
        vocal_ratio_x1000: 0,
        vocal_class: VocalClass::Instrumental,
        intro_mix_bars: 16,
        outro_mix_bars: 32,
        intro_atonal: false,
        outro_atonal: false,
        functional_role: Some(FunctionalRole::Roller),
        subgenre_primary: Some("tech house".to_owned()),
        tags: vec!["tech house".to_owned()],
        phrases: Vec::new(),
    };

    let soulful_champ = CatalogTrack {
        track_uuid: TrackId::from_u64(500_003),
        track_id: Some(500_003),
        title: "Warm Soulful Terrace".to_owned(),
        artist: "Soulful Artist".to_owned(),
        artist_id: 0,
        bpm: 125.5,
        key: Some(MusicalKey::C), // 8B relative major
        duration_sec: 380,
        energy_overall: 64,
        energy_peak: 72,
        bass_density: 62,
        mid_density: 88,
        kick_strength: 52,
        perc_brightness: 15,
        groove_swing_x1000: 520,
        vocal_ratio_x1000: 650,
        vocal_class: VocalClass::Chops,
        intro_mix_bars: 16,
        outro_mix_bars: 32,
        intro_atonal: false,
        outro_atonal: false,
        functional_role: Some(FunctionalRole::Roller),
        subgenre_primary: Some("soulful deep house".to_owned()),
        tags: vec!["soulful".to_owned(), "deep".to_owned(), "warm".to_owned()],
        phrases: Vec::new(),
    };

    let techno_champ = CatalogTrack {
        track_uuid: TrackId::from_u64(500_004),
        track_id: Some(500_004),
        title: "Warehouse Acid Hammer".to_owned(),
        artist: "Dark Techno Artist".to_owned(),
        artist_id: 0,
        bpm: 127.0,
        key: Some(MusicalKey::Em), // 9A adjacent
        duration_sec: 360,
        energy_overall: 78,
        energy_peak: 88,
        bass_density: 98,
        mid_density: 45,
        kick_strength: 99,
        perc_brightness: 96,
        groove_swing_x1000: 505,
        vocal_ratio_x1000: 0,
        vocal_class: VocalClass::Instrumental,
        intro_mix_bars: 16,
        outro_mix_bars: 32,
        intro_atonal: false,
        outro_atonal: false,
        functional_role: Some(FunctionalRole::PeakWeapon),
        subgenre_primary: Some("dark peak techno".to_owned()),
        tags: vec!["techno".to_owned(), "dark".to_owned(), "driving".to_owned()],
        phrases: Vec::new(),
    };

    let lift_champ = CatalogTrack {
        track_uuid: TrackId::from_u64(500_005),
        track_id: Some(500_005),
        title: "Peak Anthem Lift".to_owned(),
        artist: "Peak Artist".to_owned(),
        artist_id: 0,
        bpm: 126.5,
        key: Some(MusicalKey::Am), // 8A
        duration_sec: 340,
        energy_overall: 82, // +14 energy lift
        energy_peak: 99,
        bass_density: 88,
        mid_density: 65,
        kick_strength: 95,
        perc_brightness: 80,
        groove_swing_x1000: 510,
        vocal_ratio_x1000: 0,
        vocal_class: VocalClass::Instrumental,
        intro_mix_bars: 16,
        outro_mix_bars: 32,
        intro_atonal: false,
        outro_atonal: false,
        functional_role: Some(FunctionalRole::PeakWeapon),
        subgenre_primary: Some("tech house".to_owned()),
        tags: vec!["peak".to_owned()],
        phrases: Vec::new(),
    };

    let breather_champ = CatalogTrack {
        track_uuid: TrackId::from_u64(500_006),
        track_id: Some(500_006),
        title: "Sunrise Breakdown Breather".to_owned(),
        artist: "Breather Artist".to_owned(),
        artist_id: 0,
        bpm: 125.5,
        key: Some(MusicalKey::Am), // 8A
        duration_sec: 400,
        energy_overall: 52, // -16 breather drop
        energy_peak: 60,
        bass_density: 45,
        mid_density: 60,
        kick_strength: 25,
        perc_brightness: 20,
        groove_swing_x1000: 515,
        vocal_ratio_x1000: 0,
        vocal_class: VocalClass::Instrumental,
        intro_mix_bars: 32,
        outro_mix_bars: 32,
        intro_atonal: false,
        outro_atonal: false,
        functional_role: Some(FunctionalRole::Breather),
        subgenre_primary: Some("deep house".to_owned()),
        tags: vec!["breather".to_owned(), "deep".to_owned()],
        phrases: Vec::new(),
    };

    // Played track that must be excluded even with perfect scores
    let already_played = CatalogTrack {
        track_uuid: TrackId::from_u64(500_007),
        title: "Already Played Twin".to_owned(),
        ..maintain_champ.clone()
    };

    bg.push(current.clone());
    bg.push(maintain_champ.clone());
    bg.push(soulful_champ.clone());
    bg.push(techno_champ.clone());
    bg.push(lift_champ.clone());
    bg.push(breather_champ.clone());
    bg.push(already_played.clone());

    let catalog = PlannerCatalog::new(bg);

    let mut scorer = MockSemanticScorer::default();
    for champ in [
        &maintain_champ,
        &soulful_champ,
        &techno_champ,
        &lift_champ,
        &breather_champ,
        &already_played,
    ] {
        scorer
            .outro_intro
            .insert((current.track_uuid, champ.track_uuid), 0.97);
    }

    let req = PivotRequest {
        active_bpm: Some(126.0),
        current_key_lock: true,
        played_tracks: vec![already_played.track_uuid],
        recent_artist_ids: Vec::new(),
        top_n_per_lane: 5,
        allow_key_lock_off: Some(true),
    };

    let style = StyleProfile::house_marathon();
    let started = Instant::now();
    let proposals = propose_next_tracks(&catalog, &current, &req, &style, &scorer)?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;

    report_benchmark(
        "pivot_10k_5lanes",
        &format!(
            "elapsed={elapsed_ms:.2} ms (internal={} us), catalog={}",
            proposals.elapsed_us,
            catalog.len()
        ),
    );

    assert_eq!(proposals.lanes.len(), 5);
    assert_eq!(proposals.effective_camelot, "8A");

    // Verify all 5 lanes populated with top-5 unique, unplayed candidates and reason tags
    for lane in PivotLane::ALL {
        let lr = proposals.lane(lane).ok_or("missing pivot lane")?;
        assert_eq!(lr.candidates.len(), 5, "expected 5 candidates in {lane:?}");
        for c in &lr.candidates {
            assert_ne!(c.track_uuid, current.track_uuid);
            assert_ne!(c.track_uuid, already_played.track_uuid);
            assert_ne!(c.reason_tags.len(), 0);
        }
        for w in lr.candidates.windows(2) {
            assert!(w[0].total_score >= w[1].total_score - 1e-6);
        }
    }

    // Verify each lane selected its acoustically targeted champion at #1 with outro<->intro sim
    assert_eq!(
        proposals
            .lane(PivotLane::Maintain)
            .ok_or("missing Maintain")?
            .candidates[0]
            .track_uuid,
        maintain_champ.track_uuid
    );
    assert_eq!(
        proposals
            .lane(PivotLane::PivotSoulfulDeep)
            .ok_or("missing PivotSoulfulDeep")?
            .candidates[0]
            .track_uuid,
        soulful_champ.track_uuid
    );
    assert_eq!(
        proposals
            .lane(PivotLane::PivotTechnoPeak)
            .ok_or("missing PivotTechnoPeak")?
            .candidates[0]
            .track_uuid,
        techno_champ.track_uuid
    );
    assert_eq!(
        proposals
            .lane(PivotLane::EnergyLift)
            .ok_or("missing EnergyLift")?
            .candidates[0]
            .track_uuid,
        lift_champ.track_uuid
    );
    assert_eq!(
        proposals
            .lane(PivotLane::BreatherReset)
            .ok_or("missing BreatherReset")?
            .candidates[0]
            .track_uuid,
        breather_champ.track_uuid
    );

    let maintain_top = &proposals
        .lane(PivotLane::Maintain)
        .ok_or("missing Maintain")?
        .candidates[0];
    assert_eq!(maintain_top.outro_intro_similarity, Some(0.97));
    assert!(
        maintain_top
            .reason_tags
            .iter()
            .any(|t| t.contains("Outro<->Intro 0.97"))
    );

    // Also verify Dual-Mode Key Lock OFF snap inside Vibe-Pivot (130 BPM 5B deck -> 123 BPM 10B track snaps +1 st to 5B -4.2¢!)
    let deck_5b = make_track(
        700_001,
        "Club Deck 5B 130",
        "Club DJ",
        130.0,
        Some(MusicalKey::Eb), // 5B
        360,
        75,
        VocalClass::Instrumental,
        Some(FunctionalRole::Roller),
        Some("tech house"),
    );
    let pawsa_kl_off = make_track(
        700_002,
        "Angel Dust KL-OFF Snap",
        "PAWSA",
        123.0,
        Some(MusicalKey::D), // 10B -> +1 st = 5B (-4.2¢) at 130 BPM!
        360,
        75,
        VocalClass::Instrumental,
        Some(FunctionalRole::Roller),
        Some("tech house"),
    );
    let small_cat = PlannerCatalog::new(vec![deck_5b.clone(), pawsa_kl_off.clone()]);
    let kl_off_props = propose_next_tracks(
        &small_cat,
        &deck_5b,
        &PivotRequest {
            active_bpm: Some(130.0),
            current_key_lock: true,
            allow_key_lock_off: Some(true),
            top_n_per_lane: 3,
            ..PivotRequest::default()
        },
        &style,
        &NoopSemanticScorer,
    )?;
    let snap_cand = &kl_off_props
        .lane(PivotLane::Maintain)
        .ok_or("missing Maintain")?
        .candidates[0];
    assert_eq!(snap_cand.track_uuid, pawsa_kl_off.track_uuid);
    assert!(
        matches!(
            snap_cand.dual_mode.best.pitch_mode,
            PitchMode::KeyLockOff {
                semitone_shift: 1,
                ..
            }
        ),
        "expected KeyLockOff +1 semitone snap to 5B, got {:?}",
        snap_cand.dual_mode.best.pitch_mode
    );
    assert_eq!(snap_cand.dual_mode.best.effective_key, Some(MusicalKey::Eb));

    if !cfg!(debug_assertions) {
        assert!(
            elapsed_ms < 20.0,
            "10k Vibe-Pivot took {elapsed_ms:.2} ms, exceeding 20 ms budget"
        );
    }

    Ok(())
}

#[test]
fn dynamic_8h_marathon_and_semantic_query_steering_and_determinism() -> TestResult {
    // 8-hour marathon duration check (480 min = 28,800 s)
    let catalog = generate_synthetic_catalog(800, 120.0, 130.0, 320, 420, 8888, false);
    let arc_8h = ArcSpec::club_space_sunrise(SetLengthTarget::DurationMinutes(480));
    let plan_8h = solve_set_arc(
        &catalog,
        &arc_8h,
        &SolverConfig::default(),
        &NoopSemanticScorer,
    )?;
    assert_plan_invariants(&plan_8h, &catalog, arc_8h.artist_cooldown_slots);
    let target_8h_sec = 480_u32 * 60;
    let err_pct = (f64::from(plan_8h.total_duration_sec) - f64::from(target_8h_sec)).abs()
        / f64::from(target_8h_sec);
    assert!(
        err_pct <= 0.05,
        "8h duration {}s outside ±5% of {target_8h_sec}s (err={:.2}%)",
        plan_8h.total_duration_sec,
        err_pct * 100.0
    );

    // Determinism across repeated parallel Rayon solves
    let arc_det = ArcSpec::club_space_sunrise(SetLengthTarget::TrackCount(14));
    let run_a = solve_set_arc(
        &catalog,
        &arc_det,
        &SolverConfig::default(),
        &NoopSemanticScorer,
    )?;
    let run_b = solve_set_arc(
        &catalog,
        &arc_det,
        &SolverConfig::default(),
        &NoopSemanticScorer,
    )?;
    let uuids_a: Vec<TrackId> = run_a.slots.iter().map(|s| s.track_uuid).collect();
    let uuids_b: Vec<TrackId> = run_b.slots.iter().map(|s| s.track_uuid).collect();
    assert_eq!(
        uuids_a, uuids_b,
        "parallel Rayon solve must be deterministic"
    );

    // Semantic query_similarity + seed_track_uuids steering check
    let favored_uuid = catalog.tracks()[42].track_uuid;
    let mut scorer = MockSemanticScorer::default();
    scorer.query_sim.insert(
        (
            "warm rolling deep house terrace groove".to_owned(),
            favored_uuid,
        ),
        1.0,
    );
    let mut arc_sem = ArcSpec::club_space_sunrise(SetLengthTarget::TrackCount(10));
    arc_sem.seed_track_uuids.push(favored_uuid);
    let sem_plan = solve_set_arc(&catalog, &arc_sem, &SolverConfig::default(), &scorer)?;
    assert!(
        sem_plan.slots.iter().any(|s| s.track_uuid == favored_uuid),
        "expected seeded + query-boosted track to be selected in solved plan"
    );

    Ok(())
}

#[test]
fn bridge_exact_3_hop_chain() -> TestResult {
    // 3-hop chain: 112 -> 118 -> 124 -> 130 -> 136 BPM (requires 4 edges = 3 intermediate hops)
    let chain = [
        (1001_u64, 112.0_f32, MusicalKey::Cm), // 5A
        (1002_u64, 118.0_f32, MusicalKey::Gm), // 6A
        (1003_u64, 124.0_f32, MusicalKey::Dm), // 7A
        (1004_u64, 130.0_f32, MusicalKey::Am), // 8A
        (1005_u64, 136.0_f32, MusicalKey::Em), // 9A
    ];
    let tracks: Vec<CatalogTrack> = chain
        .iter()
        .map(|&(id, bpm, key)| {
            make_track(
                id,
                format!("Chain {bpm:.0}"),
                format!("Chain Artist {id}"),
                bpm,
                Some(key),
                360,
                65,
                VocalClass::Instrumental,
                Some(FunctionalRole::Bridge),
                Some("house"),
            )
        })
        .collect();
    let catalog = PlannerCatalog::new(tracks);
    let style = StyleProfile::house_marathon();

    // Key Lock OFF disabled => max_beatmatch_pct = 0.065 => 1.065^3 = 1.2079 < 136/112 = 1.2143!
    let mut req_2hop = BridgeRequest::new(TrackId::from_u64(1001), TrackId::from_u64(1005), 2, 3);
    req_2hop.allow_key_lock_off = Some(false);
    assert!(matches!(
        find_bridge_tracks(&catalog, &req_2hop, &style, &NoopSemanticScorer),
        Err(PlannerError::NoFeasiblePath { .. })
    ));

    let mut req_3hop = BridgeRequest::new(TrackId::from_u64(1001), TrackId::from_u64(1005), 3, 3);
    req_3hop.allow_key_lock_off = Some(false);
    let paths = find_bridge_tracks(&catalog, &req_3hop, &style, &NoopSemanticScorer)?;
    assert_eq!(paths.len(), 1);
    assert_eq!(
        paths[0].hop_tracks,
        vec![
            TrackId::from_u64(1002),
            TrackId::from_u64(1003),
            TrackId::from_u64(1004),
        ]
    );
    assert_eq!(paths[0].edges.len(), 4);
    Ok(())
}

#[test]
fn pivot_key_lock_off_outgoing_and_artist_cooldown() -> TestResult {
    let style = StyleProfile::house_marathon();
    let outgoing = make_track(
        2001,
        "Outgoing KL-OFF 123",
        "Deck Artist",
        123.0,
        Some(MusicalKey::D), // 10B; at 130 BPM KL-OFF -> 5B (Eb)
        360,
        70,
        VocalClass::Instrumental,
        Some(FunctionalRole::Roller),
        Some("tech house"),
    );
    let fresh_match = make_track(
        2002,
        "Fresh 5B Match",
        "Fresh Artist",
        130.0,
        Some(MusicalKey::Eb), // 5B exact match to shifted outgoing key!
        360,
        70,
        VocalClass::Instrumental,
        Some(FunctionalRole::Roller),
        Some("tech house"),
    );
    let cooled_match = make_track(
        2003,
        "Cooled 5B Match",
        "Recent Artist",
        130.0,
        Some(MusicalKey::Eb), // Identical acoustics, but artist is on cooldown
        360,
        70,
        VocalClass::Instrumental,
        Some(FunctionalRole::Roller),
        Some("tech house"),
    );
    let piv_cat = PlannerCatalog::new(vec![outgoing.clone(), fresh_match.clone(), cooled_match]);
    let cooled_aid = piv_cat
        .artist_id_for("Recent Artist")
        .ok_or("missing interned artist id")?;

    let proposals = propose_next_tracks(
        &piv_cat,
        &outgoing,
        &PivotRequest {
            active_bpm: Some(130.0),
            current_key_lock: false,
            recent_artist_ids: vec![cooled_aid],
            top_n_per_lane: 2,
            ..PivotRequest::default()
        },
        &style,
        &NoopSemanticScorer,
    )?;
    assert_eq!(proposals.effective_camelot, "5B");
    let maintain = proposals.lane(PivotLane::Maintain).ok_or("missing lane")?;
    assert_eq!(maintain.candidates[0].track_uuid, fresh_match.track_uuid);
    assert!(maintain.candidates[0].total_score > maintain.candidates[1].total_score);

    Ok(())
}

fn make_pickup_phrase(
    phrase_index: u16,
    start_bar: u32,
    end_bar: u32,
    label: opendj_core::PhraseLabel,
    pssi_kind: u16,
) -> opendj_core::TrackPhrase {
    opendj_core::TrackPhrase {
        phrase_index,
        start_bar,
        end_bar,
        start_beat: start_bar * 4 + 1, // Real rekordbox pickup-beat offset (`start_beat % 4 != 0`)
        end_beat: end_bar * 4 + 1,
        start_ms: start_bar * 1_900 + 500,
        end_ms: end_bar * 1_900 + 500,
        label,
        pssi_kind,
        energy: 55,
        lufs_x100: -880,
        bass_energy: 55,
        mid_energy: 35,
        high_energy: 55,
        kick_presence: 85,
        vocal_ratio_x1000: 0,
        vocal_class: VocalClass::Instrumental,
        tonal_strength_x1000: 550,
        chroma: None,
        is_mix_in_ok: phrase_index == 0,
        is_mix_out_ok: phrase_index > 0,
    }
}

#[test]
fn pickup_beat_phrases_and_genre_affinity_prevent_lint_loops_and_genre_clashes()
-> Result<(), Box<dyn std::error::Error>> {
    use opendj_core::PhraseLabel;

    let mut tech_tracks = Vec::new();
    for i in 0_u8..8 {
        let mut t = make_track(
            7000 + u64::from(i),
            format!("Terrace Roller {i}"),
            format!("Tech Artist {i}"),
            126.0 + f32::from(i % 3) * 0.5,
            Some(MusicalKey::Am),
            360,
            58 + i * 3,
            VocalClass::Instrumental,
            Some(FunctionalRole::Roller),
            Some("Tech House"),
        );
        t.phrases = vec![
            make_pickup_phrase(0, 0, 16, PhraseLabel::Intro, 1),
            make_pickup_phrase(1, 96, 128, PhraseLabel::Outro, 10),
        ];
        tech_tracks.push(t);
    }

    for i in 0_u8..6 {
        tech_tracks.push(make_track(
            7100 + u64::from(i),
            format!("Big Room Outlier {i}"),
            format!("EDM Artist {i}"),
            126.5,
            Some(MusicalKey::Am),
            360,
            65,
            VocalClass::Instrumental,
            Some(FunctionalRole::Roller),
            Some("Big Room"),
        ));
    }

    let catalog = PlannerCatalog::new(tech_tracks);
    let style = StyleProfile::tech_house_club();
    let arc = ArcSpec::dynamic_for_style(
        "Pickup Beat & Genre Coherence Test",
        "Rolling tech house",
        &style,
        SetLengthTarget::TrackCount(6),
    );
    let plan = solve_set_arc(
        &catalog,
        &arc,
        &SolverConfig::default(),
        &NoopSemanticScorer,
    )?;

    assert_eq!(plan.slots.len(), 6);
    assert_eq!(
        plan.lint_errors, 0,
        "real pickup-beat phrases must not cause unfixable e003_phrase_misalign loops"
    );
    for slot in &plan.slots {
        let meta = catalog
            .get_by_uuid(slot.track_uuid)
            .ok_or("missing slot track")?;
        assert_eq!(
            meta.subgenre_primary.as_deref(),
            Some("Tech House"),
            "solver selected genre outlier '{}' ({:?})",
            meta.title,
            meta.subgenre_primary
        );
    }
    Ok(())
}
