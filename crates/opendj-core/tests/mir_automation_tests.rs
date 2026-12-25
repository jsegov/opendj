use std::error::Error;
use std::f32::consts::FRAC_1_SQRT_2;
use std::fmt::Display;
use std::str::FromStr;

use opendj_core::{
    ATONAL_TONAL_STRENGTH_THRESHOLD_X1000, AnalysisBundle, AutomationGroupId,
    BAR_ONE_CHECK_CONFIDENCE_THRESHOLD, BEAT_FEATURE_BYTES_V1, BEAT_FEATURES_BLOB_VERSION_V1,
    BEAT_FEATURES_HEADER_BYTES, BeatFeatureFrame, CHROMA_BINS, CHROMA_BLOB_BYTES,
    CURRENT_MIR_VERSION, CoreError, DeckAutomationParam, EmbeddingQuant, EmbeddingScope, EqBand,
    FunctionalRole, MirPhraseSummaryPatch, PhraseLabel, RampCurve, TrackMirFeatures, TrackPhrase,
    VOICE_DUCK_GROUP_ID, VocalClass, VocalSource, energy_100_to_1_10, pack_beat_features,
    pack_chroma, unpack_beat_features, unpack_chroma,
};
use serde::Serialize;
use serde::de::DeserializeOwned;

type TestResult = Result<(), Box<dyn Error>>;

fn assert_enum_wire_contract<T>(cases: &[(T, &str)]) -> TestResult
where
    T: Copy
        + PartialEq
        + std::fmt::Debug
        + Display
        + FromStr<Err = CoreError>
        + Serialize
        + DeserializeOwned,
{
    for &(variant, expected_wire) in cases {
        let json = serde_json::to_string(&variant)?;
        let expected_json = format!("\"{expected_wire}\"");
        assert_eq!(json, expected_json);

        let decoded: T = serde_json::from_str(&json)?;
        assert_eq!(decoded, variant);

        assert_eq!(variant.to_string(), expected_wire);
        let parsed = T::from_str(expected_wire)?;
        assert_eq!(parsed, variant);
    }
    assert!(matches!(
        T::from_str("not_a_valid_variant"),
        Err(CoreError::InvalidMirEnum { .. })
    ));
    Ok(())
}

#[test]
fn canonical_constants_and_energy_scale() {
    assert_eq!(CURRENT_MIR_VERSION, 1);
    assert_eq!(BEAT_FEATURE_BYTES_V1, 12);
    assert_eq!(BEAT_FEATURES_BLOB_VERSION_V1, 1);
    assert_eq!(BEAT_FEATURES_HEADER_BYTES, 4);
    assert_eq!(BAR_ONE_CHECK_CONFIDENCE_THRESHOLD, 650);
    assert_eq!(ATONAL_TONAL_STRENGTH_THRESHOLD_X1000, 300);

    let duck_id: AutomationGroupId = VOICE_DUCK_GROUP_ID;
    assert_eq!(duck_id, u32::MAX);

    assert_eq!(energy_100_to_1_10(0).to_bits(), 1.0_f32.to_bits());
    assert_eq!(energy_100_to_1_10(1).to_bits(), 1.0_f32.to_bits());
    assert!((energy_100_to_1_10(12) - 2.0).abs() < 1e-6);
    assert!((energy_100_to_1_10(56) - 6.0).abs() < 1e-6);
    assert_eq!(energy_100_to_1_10(100).to_bits(), 10.0_f32.to_bits());
    assert_eq!(energy_100_to_1_10(255).to_bits(), 10.0_f32.to_bits());

    let mut prev = energy_100_to_1_10(1);
    for e in 2..=100_u8 {
        let curr = energy_100_to_1_10(e);
        assert!(
            curr > prev,
            "energy_100_to_1_10 must be strictly increasing at {e}"
        );
        assert!((1.0..=10.0).contains(&curr));
        prev = curr;
    }
}

#[test]
fn mir_and_automation_enums_serde_and_from_str_wire_contracts() -> TestResult {
    assert_enum_wire_contract(&[
        (VocalClass::Instrumental, "instrumental"),
        (VocalClass::Chops, "chops"),
        (VocalClass::Lead, "lead"),
    ])?;
    assert_eq!(VocalClass::default(), VocalClass::Instrumental);
    assert_eq!(VocalClass::from_u8(0)?, VocalClass::Instrumental);
    assert_eq!(VocalClass::from_u8(1)?, VocalClass::Chops);
    assert_eq!(VocalClass::from_u8(2)?, VocalClass::Lead);
    assert_eq!(VocalClass::Lead.as_u8(), 2);
    assert_eq!(u8::from(VocalClass::Chops), 1);
    assert_eq!(VocalClass::try_from(2)?, VocalClass::Lead);
    assert_eq!(VocalClass::from_u8(3), Err(CoreError::InvalidVocalClass(3)));

    assert_enum_wire_contract(&[
        (VocalSource::None, "none"),
        (VocalSource::DspFallback, "dsp_fallback"),
        (VocalSource::OnnxYamnet, "onnx_yamnet"),
        (VocalSource::OnnxSvd, "onnx_svd"),
        (VocalSource::ImportedPvdi, "imported_pvdi"),
    ])?;
    assert_eq!(VocalSource::default(), VocalSource::None);

    assert_enum_wire_contract(&[
        (PhraseLabel::Intro, "intro"),
        (PhraseLabel::Groove, "groove"),
        (PhraseLabel::Verse, "verse"),
        (PhraseLabel::Breakdown, "breakdown"),
        (PhraseLabel::Buildup, "buildup"),
        (PhraseLabel::Drop, "drop"),
        (PhraseLabel::Outro, "outro"),
    ])?;

    assert_enum_wire_contract(&[
        (FunctionalRole::Opener, "opener"),
        (FunctionalRole::Roller, "roller"),
        (FunctionalRole::Bridge, "bridge"),
        (FunctionalRole::PeakWeapon, "peak_weapon"),
        (FunctionalRole::Breather, "breather"),
    ])?;

    assert_enum_wire_contract(&[
        (EmbeddingScope::Track, "track"),
        (EmbeddingScope::Intro, "intro"),
        (EmbeddingScope::Body, "body"),
        (EmbeddingScope::Breakdown, "breakdown"),
        (EmbeddingScope::Outro, "outro"),
    ])?;

    assert_enum_wire_contract(&[
        (EmbeddingQuant::F16, "f16"),
        (EmbeddingQuant::I8, "i8"),
        (EmbeddingQuant::F32, "f32"),
    ])?;

    assert_enum_wire_contract(&[
        (RampCurve::Linear, "linear"),
        (RampCurve::EaseIn, "ease_in"),
        (RampCurve::EaseOut, "ease_out"),
        (RampCurve::SCurve, "s_curve"),
        (RampCurve::EqualPower, "equal_power"),
        (RampCurve::ExponentialDb, "exponential_db"),
        (RampCurve::StepAtEnd, "step_at_end"),
    ])?;
    assert_eq!(RampCurve::default(), RampCurve::Linear);

    assert_enum_wire_contract(&[
        (EqBand::Low, "low"),
        (EqBand::Mid, "mid"),
        (EqBand::High, "high"),
    ])?;

    let deck_params = [
        (DeckAutomationParam::EqLow, "eq_low", 1_u32 << 0),
        (DeckAutomationParam::EqMid, "eq_mid", 1_u32 << 1),
        (DeckAutomationParam::EqHigh, "eq_high", 1_u32 << 2),
        (DeckAutomationParam::Filter, "filter", 1_u32 << 3),
        (DeckAutomationParam::Fader, "fader", 1_u32 << 4),
        (DeckAutomationParam::TrimDb, "trim_db", 1_u32 << 5),
        (DeckAutomationParam::PitchRatio, "pitch_ratio", 1_u32 << 6),
    ];
    let wire_pairs: Vec<(DeckAutomationParam, &str)> =
        deck_params.iter().map(|&(p, s, _)| (p, s)).collect();
    assert_enum_wire_contract(&wire_pairs)?;
    for (param, _, bit) in deck_params {
        assert_eq!(param.telemetry_mask_bit(), bit);
    }

    Ok(())
}

#[test]
fn beat_feature_frame_pack_unpack_roundtrip_and_validation() -> TestResult {
    let f0 = BeatFeatureFrame {
        sub_bass: 210,
        upper_bass: 185,
        mid_vocal: 140,
        high_perc: 95,
        lufs_rel_u8: 200,
        kick_strength: 245,
        vocal_prob: 12,
        tonal_strength: 180,
        spectral_flux: 164,
        centroid_norm: 77,
        dom_pitch_class: 9,
        chroma_conc: 221,
    };
    let f1 = BeatFeatureFrame {
        sub_bass: 15,
        upper_bass: 20,
        mid_vocal: 230,
        high_perc: 180,
        lufs_rel_u8: 110,
        kick_strength: 10,
        vocal_prob: 240,
        tonal_strength: 248,
        spectral_flux: 42,
        centroid_norm: 190,
        dom_pitch_class: 255,
        chroma_conc: 33,
    };

    let raw = f0.to_bytes();
    assert_eq!(raw.len(), BEAT_FEATURE_BYTES_V1);
    assert_eq!(BeatFeatureFrame::from_bytes(raw), f0);
    assert_eq!(BeatFeatureFrame::from(<[u8; 12]>::from(f1)), f1);

    let empty_blob = pack_beat_features(&[]);
    assert_eq!(empty_blob, vec![1, 12, 0, 0]);
    assert_eq!(unpack_beat_features(&empty_blob)?, Vec::new());

    let packed = pack_beat_features(&[f0, f1]);
    assert_eq!(
        packed.len(),
        BEAT_FEATURES_HEADER_BYTES + 2 * BEAT_FEATURE_BYTES_V1
    );
    assert_eq!(&packed[..4], &[1, 12, 0, 0]);
    assert_eq!(unpack_beat_features(&packed)?, vec![f0, f1]);

    // Truncated header
    assert!(matches!(
        unpack_beat_features(&[]),
        Err(CoreError::InvalidBeatFeaturesBlob(_))
    ));
    assert!(matches!(
        unpack_beat_features(&[1, 12, 0]),
        Err(CoreError::InvalidBeatFeaturesBlob(_))
    ));
    // Unsupported version
    assert!(matches!(
        unpack_beat_features(&[2, 12, 0, 0]),
        Err(CoreError::InvalidBeatFeaturesBlob(_))
    ));
    // Unsupported stride
    assert!(matches!(
        unpack_beat_features(&[1, 16, 0, 0]),
        Err(CoreError::InvalidBeatFeaturesBlob(_))
    ));
    // Non-zero reserved field
    assert!(matches!(
        unpack_beat_features(&[1, 12, 1, 0]),
        Err(CoreError::InvalidBeatFeaturesBlob(_))
    ));
    // Misaligned payload length
    let mut truncated_payload = packed.clone();
    truncated_payload.pop();
    assert!(matches!(
        unpack_beat_features(&truncated_payload),
        Err(CoreError::InvalidBeatFeaturesBlob(_))
    ));

    Ok(())
}

#[test]
fn chroma_pack_unpack_and_validation() -> TestResult {
    let chroma = [
        0.10_f32, 0.05, 0.08, 0.02, 0.15, 0.07, 0.03, 0.12, 0.04, 0.20, 0.06, 0.08,
    ];
    let bytes = pack_chroma(&chroma);
    assert_eq!(bytes.len(), CHROMA_BLOB_BYTES);
    let unpacked = unpack_chroma(&bytes)?;
    assert_eq!(unpacked, chroma);

    assert_eq!(
        unpack_chroma(&bytes[..CHROMA_BLOB_BYTES - 4]),
        Err(CoreError::InvalidChromaBlob {
            expected: CHROMA_BLOB_BYTES,
            actual: CHROMA_BLOB_BYTES - 4,
        })
    );

    let mut bad_chroma = chroma;
    bad_chroma[3] = f32::NAN;
    let bad_bytes = pack_chroma(&bad_chroma);
    assert!(matches!(
        unpack_chroma(&bad_bytes),
        Err(CoreError::InvalidMirRange {
            field: "chroma",
            ..
        })
    ));

    Ok(())
}

#[test]
fn ramp_curve_eval_bounds_monotonicity_and_shapes() {
    let all_curves = [
        RampCurve::Linear,
        RampCurve::EaseIn,
        RampCurve::EaseOut,
        RampCurve::SCurve,
        RampCurve::EqualPower,
        RampCurve::ExponentialDb,
        RampCurve::StepAtEnd,
    ];

    for curve in all_curves {
        assert_eq!(curve.eval(f32::NAN).to_bits(), 0.0_f32.to_bits());
        assert_eq!(curve.eval(f32::NEG_INFINITY).to_bits(), 0.0_f32.to_bits());
        assert_eq!(curve.eval(-1.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(curve.eval(0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(curve.eval(1.0).to_bits(), 1.0_f32.to_bits());
        assert_eq!(curve.eval(2.5).to_bits(), 1.0_f32.to_bits());
        assert_eq!(curve.eval(f32::INFINITY).to_bits(), 1.0_f32.to_bits());

        let mut prev = 0.0_f32;
        for step in 0..=1_000_u16 {
            let t = f32::from(step) / 1_000.0;
            let y = curve.eval(t);
            assert!(
                y.is_finite(),
                "{curve:?} produced non-finite value at t={t}"
            );
            assert!(
                (0.0..=1.0).contains(&y),
                "{curve:?} out of [0,1] at t={t}: {y}"
            );
            assert!(
                y + 1e-6 >= prev,
                "{curve:?} was non-monotonic at t={t}: {y} < {prev}"
            );
            prev = y;
        }
    }

    assert!((RampCurve::Linear.eval(0.5) - 0.5).abs() < 1e-6);
    assert!((RampCurve::EaseIn.eval(0.5) - 0.25).abs() < 1e-6);
    assert!((RampCurve::EaseOut.eval(0.5) - 0.75).abs() < 1e-6);
    assert!((RampCurve::SCurve.eval(0.5) - 0.5).abs() < 1e-6);
    assert!((RampCurve::EqualPower.eval(0.5) - FRAC_1_SQRT_2).abs() < 1e-6);

    for step in 0..=100_u16 {
        let t = f32::from(step) / 100.0;
        let fade_in = RampCurve::EqualPower.eval(t);
        let fade_out = RampCurve::EqualPower.eval(1.0 - t);
        let power = fade_in * fade_in + fade_out * fade_out;
        assert!(
            (power - 1.0).abs() < 1e-5,
            "equal-power identity failed at t={t}: {power}"
        );
    }

    let exp_mid = RampCurve::ExponentialDb.eval(0.5);
    assert!(
        exp_mid > 0.0 && exp_mid < 0.1,
        "unexpected ExponentialDb(0.5)={exp_mid}"
    );
    assert_eq!(
        RampCurve::StepAtEnd.eval(0.9999).to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(RampCurve::StepAtEnd.eval(1.0).to_bits(), 1.0_f32.to_bits());
}

fn sample_mir_features() -> TrackMirFeatures {
    TrackMirFeatures {
        mir_version: CURRENT_MIR_VERSION,
        lra_x100: Some(480),
        key_confidence_x1000: Some(870),
        tonal_strength_x1000: 620,
        chroma: Some([1.0 / 12.0; CHROMA_BINS]),
        energy_overall: 74,
        energy_peak: 92,
        bass_density: 68,
        mid_density: 44,
        kick_strength: 86,
        offbeat_bass_ratio: 59,
        perc_brightness: 51,
        groove_swing_x1000: 540,
        breakdown_depth_db_x100: 650,
        vocal_ratio_x1000: 180,
        vocal_class: VocalClass::Chops,
        vocal_source: VocalSource::OnnxSvd,
        intro_mix_start_bar: 0,
        intro_mix_bars: 16,
        intro_atonal: true,
        outro_mix_start_bar: 112,
        outro_mix_bars: 16,
        outro_atonal: true,
        phrase_confidence_x1000: 590,
        bar_one_verified: false,
        segmenter_id: "four_on_the_floor_dp_v1".to_owned(),
        functional_role: Some(FunctionalRole::Roller),
        subgenre_primary: Some("tech house".to_owned()),
        tags_json: r#"{"subgenres":["tech house"],"moods":["hypnotic"],"elements":["chops"]}"#
            .to_owned(),
        beat_features_blob: Some(pack_beat_features(&[BeatFeatureFrame::default(); 4])),
    }
}

fn sample_phrase() -> TrackPhrase {
    TrackPhrase {
        phrase_index: 0,
        start_bar: 0,
        end_bar: 16,
        start_beat: 0,
        end_beat: 64,
        start_ms: 0,
        end_ms: 30_000,
        label: PhraseLabel::Intro,
        pssi_kind: 1,
        energy: 42,
        lufs_x100: -1_020,
        bass_energy: 35,
        mid_energy: 28,
        high_energy: 48,
        kick_presence: 80,
        vocal_ratio_x1000: 0,
        vocal_class: VocalClass::Instrumental,
        tonal_strength_x1000: 210,
        chroma: Some([1.0 / 12.0; CHROMA_BINS]),
        is_mix_in_ok: true,
        is_mix_out_ok: false,
    }
}

#[test]
fn track_mir_features_phrases_and_patch_roundtrip() -> TestResult {
    let mut mir = sample_mir_features();
    mir.validate()?;

    let patch = MirPhraseSummaryPatch {
        intro_mix_start_bar: 4,
        intro_mix_bars: 16,
        intro_atonal: false,
        outro_mix_start_bar: 116,
        outro_mix_bars: 16,
        outro_atonal: true,
        breakdown_depth_db_x100: 710,
        phrase_confidence_x1000: 940,
        bar_one_verified: true,
        segmenter_id: "four_on_the_floor_dp_v1".to_owned(),
    };
    patch.validate()?;
    let patch_json = serde_json::to_string(&patch)?;
    let decoded_patch: MirPhraseSummaryPatch = serde_json::from_str(&patch_json)?;
    assert_eq!(decoded_patch, patch);

    patch.apply_to(&mut mir);
    assert_eq!(mir.intro_mix_start_bar, 4);
    assert!(!mir.intro_atonal);
    assert_eq!(mir.outro_mix_start_bar, 116);
    assert_eq!(mir.breakdown_depth_db_x100, 710);
    assert_eq!(mir.phrase_confidence_x1000, 940);
    assert!(mir.bar_one_verified);

    let phrase = sample_phrase();
    phrase.validate()?;

    let bundle = AnalysisBundle {
        audio_path: "?/test.flac".to_owned(),
        sample_rate_hz: 44_100,
        mir_features: Some(mir),
        phrases: vec![phrase],
        ..AnalysisBundle::default()
    };
    bundle.validate()?;

    let bundle_json = serde_json::to_string(&bundle)?;
    let decoded: AnalysisBundle = serde_json::from_str(&bundle_json)?;
    assert_eq!(decoded, bundle);

    // Backwards-compatible deserialization when mir_features / phrases are omitted.
    let mut legacy_val = serde_json::to_value(&bundle)?;
    if let Some(obj) = legacy_val.as_object_mut() {
        obj.remove("mir_features");
        obj.remove("phrases");
    }
    let legacy_bundle: AnalysisBundle = serde_json::from_value(legacy_val)?;
    assert_eq!(legacy_bundle.mir_features, None);
    assert_eq!(legacy_bundle.phrases, Vec::new());

    Ok(())
}

#[test]
fn mir_phrase_and_patch_validation_errors() {
    let bad_mir = TrackMirFeatures {
        energy_overall: 0,
        ..TrackMirFeatures::default()
    };
    assert!(matches!(
        bad_mir.validate(),
        Err(CoreError::InvalidMirRange {
            field: "energy_overall",
            ..
        })
    ));

    let bad_swing = TrackMirFeatures {
        groove_swing_x1000: 800,
        ..TrackMirFeatures::default()
    };
    assert!(matches!(
        bad_swing.validate(),
        Err(CoreError::InvalidMirRange {
            field: "groove_swing_x1000",
            ..
        })
    ));

    let bad_blob = TrackMirFeatures {
        beat_features_blob: Some(vec![1, 12, 0]),
        ..TrackMirFeatures::default()
    };
    assert!(matches!(
        bad_blob.validate(),
        Err(CoreError::InvalidBeatFeaturesBlob(_))
    ));

    let bad_patch = MirPhraseSummaryPatch {
        breakdown_depth_db_x100: -1,
        ..MirPhraseSummaryPatch::default()
    };
    assert!(matches!(
        bad_patch.validate(),
        Err(CoreError::InvalidMirRange {
            field: "breakdown_depth_db_x100",
            ..
        })
    ));

    let mut bad_phrase = sample_phrase();
    bad_phrase.end_bar = bad_phrase.start_bar;
    let bundle = AnalysisBundle {
        phrases: vec![bad_phrase],
        ..AnalysisBundle::default()
    };
    assert!(matches!(
        bundle.validate(),
        Err(CoreError::InvalidMirRange {
            field: "end_bar",
            ..
        })
    ));

    let mut bad_pssi = sample_phrase();
    bad_pssi.pssi_kind = 0;
    assert!(matches!(
        bad_pssi.validate(),
        Err(CoreError::InvalidMirRange {
            field: "pssi_kind",
            ..
        })
    ));
}
