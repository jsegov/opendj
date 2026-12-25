//! Integration tests for [`FourOnTheFloorSegmenter`], ANLZ `PSSI` round-trips (unscrambled &
//! USB-scrambled), zero-redecode 1-click **"Set Bar 1"** (`reanchor_track_bar_one`), and
//! `<2.0 ms` Pass-1 MIR + DP phrase overhead on a 5-minute synthetic House track.

#![allow(unused_crate_dependencies)]

use std::error::Error;
use std::time::Instant;

use opendj_analyzer::{
    FourOnTheFloorSegmenter, LoudnessCurves, MirExtractionInput, PhraseSegmentationInput,
    PhraseSegmenter, PhraseSegmenterConfig, StftExtras, VocalDetectionOutput,
    build_vocal_detection_output, encode_lufs_rel_u8, extract_mir_and_phrases,
    reanchor_track_bar_one,
};
use opendj_core::{
    AnalysisBundle, BeatAnalysisMode, BeatEntry, BeatFeatureFrame, BeatGrid, Cue, CueSlot,
    LoudnessInfo, PWAV_COLUMNS, PWV2_COLUMNS, PWV4_COLUMNS, PWV6_COLUMNS, PhraseLabel, TrackId,
    VocalSource, WaveformSet, pack_beat_features,
};
use opendj_formats::anlz::{
    AnlzFile, AnlzFileKind, AnlzMirPatch, extract_triplet, patch_anlz_for_usb_export,
    patch_anlz_mir_sections,
};

type TestResult = Result<(), Box<dyn Error>>;

#[derive(Clone, Copy)]
enum SectionSpec {
    Intro,
    Drop,
    Breakdown,
    Buildup,
    Outro,
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn make_house_grid_and_frames(
    bpm: f64,
    sections: &[(usize, SectionSpec)],
    leading_pickup_beats: usize,
) -> Result<(BeatGrid, Vec<BeatFeatureFrame>), Box<dyn Error>> {
    let total_section_bars: usize = sections.iter().map(|(b, _)| *b).sum();
    let total_beats = leading_pickup_beats + total_section_bars * 4;
    let bpm_x100 = (bpm * 100.0).round() as u16;
    let period_us = 60_000_000.0 / bpm;

    let mut entries = Vec::with_capacity(total_beats);
    for i in 0..total_beats {
        let ts_us = ((i as f64) * period_us).round() as u64;
        // Intentionally start beat_num=1 at index 0 even if leading_pickup_beats > 0 (wrong initial Bar 1!).
        let beat_num = ((i % 4) + 1) as u16;
        entries.push(BeatEntry::from_timestamp_us(beat_num, bpm_x100, ts_us)?);
    }
    let grid = BeatGrid::new(BeatAnalysisMode::Normal, entries)?;

    let mut frames = Vec::with_capacity(total_beats);
    for _ in 0..leading_pickup_beats {
        frames.push(frame_for_section(SectionSpec::Intro, 0.0));
    }
    for &(bars, kind) in sections {
        let n_b = bars * 4;
        for b in 0..n_b {
            let progress = (b as f32) / (n_b.max(1) as f32);
            frames.push(frame_for_section(kind, progress));
        }
    }

    Ok((grid, frames))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn frame_for_section(kind: SectionSpec, progress: f32) -> BeatFeatureFrame {
    match kind {
        SectionSpec::Intro => BeatFeatureFrame {
            sub_bass: 85,
            upper_bass: 75,
            mid_vocal: 45,
            high_perc: 130,
            lufs_rel_u8: encode_lufs_rel_u8(-4.5),
            kick_strength: 120,
            vocal_prob: 0,
            tonal_strength: 45,
            spectral_flux: 90,
            centroid_norm: 85,
            dom_pitch_class: 255,
            chroma_conc: 25,
        },
        SectionSpec::Drop => BeatFeatureFrame {
            sub_bass: 235,
            upper_bass: 220,
            mid_vocal: 170,
            high_perc: 210,
            lufs_rel_u8: encode_lufs_rel_u8(1.5),
            kick_strength: 235,
            vocal_prob: 15,
            tonal_strength: 195,
            spectral_flux: 205,
            centroid_norm: 135,
            dom_pitch_class: 9,
            chroma_conc: 185,
        },
        SectionSpec::Breakdown => BeatFeatureFrame {
            sub_bass: 25,
            upper_bass: 35,
            mid_vocal: 130,
            high_perc: 55,
            lufs_rel_u8: encode_lufs_rel_u8(-7.0),
            kick_strength: 15,
            vocal_prob: 20,
            tonal_strength: 215,
            spectral_flux: 40,
            centroid_norm: 70,
            dom_pitch_class: 9,
            chroma_conc: 210,
        },
        SectionSpec::Buildup => {
            // Rising energy, spectral flux, and centroid sweep into the drop.
            let rise = progress.clamp(0.0, 1.0);
            BeatFeatureFrame {
                sub_bass: 55,
                upper_bass: 80,
                mid_vocal: 145,
                high_perc: (120.0 + 115.0 * rise) as u8,
                lufs_rel_u8: encode_lufs_rel_u8(-4.5 + 3.5 * rise),
                kick_strength: 65,
                vocal_prob: 10,
                tonal_strength: 165,
                spectral_flux: (110.0 + 135.0 * rise) as u8,
                centroid_norm: (105.0 + 125.0 * rise) as u8,
                dom_pitch_class: 9,
                chroma_conc: 160,
            }
        }
        SectionSpec::Outro => BeatFeatureFrame {
            sub_bass: 90,
            upper_bass: 75,
            mid_vocal: 40,
            high_perc: 120,
            lufs_rel_u8: encode_lufs_rel_u8(-4.2),
            kick_strength: 115,
            vocal_prob: 0,
            tonal_strength: 40,
            spectral_flux: 80,
            centroid_norm: 80,
            dom_pitch_class: 255,
            chroma_conc: 20,
        },
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn house_160_bar_dp_segmentation_exact_boundaries_and_pssi_roundtrip() -> TestResult {
    // 160-bar House arrangement:
    // 16B intro -> 32B drop -> 16B breakdown -> 8B buildup -> 32B drop -> 16B breakdown -> 8B buildup -> 16B drop -> 16B outro
    let sections = [
        (16, SectionSpec::Intro),
        (32, SectionSpec::Drop),
        (16, SectionSpec::Breakdown),
        (8, SectionSpec::Buildup),
        (32, SectionSpec::Drop),
        (16, SectionSpec::Breakdown),
        (8, SectionSpec::Buildup),
        (16, SectionSpec::Drop),
        (16, SectionSpec::Outro),
    ];
    let (grid, frames) = make_house_grid_and_frames(128.0, &sections, 0)?;
    assert_eq!(grid.entries.len(), 160 * 4);

    let cfg = PhraseSegmenterConfig::default();
    let started = Instant::now();
    let out = FourOnTheFloorSegmenter.segment(&PhraseSegmentationInput {
        beat_grid: &grid,
        beat_features: &frames,
        mel: None,
        vocal_presence: None,
        chroma_10fps: None,
        integrated_lufs: -9.0,
        anchor_beat_idx: None,
        config: &cfg,
    })?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    eprintln!("[opendj-analyzer] 160-bar DP phrase segmentation: {elapsed_ms:.3} ms");
    let dp_budget_ms = if cfg!(debug_assertions) { 15.0 } else { 2.0 };
    assert!(
        elapsed_ms < dp_budget_ms,
        "160-bar DP phrase segmentation took {elapsed_ms:.3} ms (budget < {dp_budget_ms:.1} ms)"
    );

    let actual_bounds: Vec<(u32, u32, PhraseLabel)> = out
        .phrases
        .iter()
        .map(|p| (p.start_bar, p.end_bar, p.label))
        .collect();
    let expected = vec![
        (0, 16, PhraseLabel::Intro),
        (16, 48, PhraseLabel::Drop),
        (48, 64, PhraseLabel::Breakdown),
        (64, 72, PhraseLabel::Buildup),
        (72, 104, PhraseLabel::Drop),
        (104, 120, PhraseLabel::Breakdown),
        (120, 128, PhraseLabel::Buildup),
        (128, 144, PhraseLabel::Drop),
        (144, 160, PhraseLabel::Outro),
    ];
    assert_eq!(actual_bounds, expected, "expected exact ±0 bar boundaries");
    assert_eq!(out.intro_mix_start_bar, 0);
    assert_eq!(out.intro_mix_bars, 16);
    assert!(out.intro_atonal);
    assert_eq!(out.outro_mix_start_bar, 144);
    assert_eq!(out.outro_mix_bars, 16);
    assert!(out.outro_atonal);
    assert!(
        (out.breakdown_depth_db_x100 - 850).abs() <= 100,
        "expected ~850 breakdown depth, got {}",
        out.breakdown_depth_db_x100
    );
    assert!(
        out.phrase_confidence_x1000 >= 750,
        "clean hypermeter track should have high phrase confidence, got {}",
        out.phrase_confidence_x1000
    );

    // PSSI round-trip through AnlzFile::build_ext (local unscrambled) & patch_anlz_for_usb_export (USB scrambled).
    let bundle = AnalysisBundle {
        track_id: TrackId::new(),
        audio_hash: None,
        audio_path: "?/house_160.flac".to_owned(),
        total_samples: 44_100 * 300,
        sample_rate_hz: 44_100,
        beat_grid: Some(grid.clone()),
        key: None,
        loudness: None,
        waveforms: WaveformSet {
            pwav: vec![0x42; PWAV_COLUMNS],
            pwv2: vec![0x05; PWV2_COLUMNS],
            pwv3: vec![0x44; 200],
            pwv4: vec![[1, -1, 1, 1, 1, 1]; PWV4_COLUMNS],
            pwv5: vec![0x9240; 200],
            pwv6: vec![[10, 20, 30]; PWV6_COLUMNS],
            pwv7: vec![[10, 20, 30]; 200],
            pwvc: [100, 100, 100],
        },
        cues: vec![Cue {
            slot: CueSlot::hot(0)?,
            is_active_loop: false,
            in_time_ms: 1_000,
            in_time_us: 0,
            out_time_ms: None,
            out_time_us: 0,
            color: None,
            comment: "Drop".to_owned(),
            loop_fraction: None,
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        }],
        seek_table: None,
        song_structure: Some(out.song_structure.clone()),
        vocal_presence: None,
        mir_features: None,
        phrases: out.phrases.clone(),
    };

    let ext_local_bytes = AnlzFile::build_ext(&bundle, false)?.to_bytes()?;
    let parsed_local = AnlzFile::parse(&ext_local_bytes)?;
    let pssi_local = parsed_local.pssi().ok_or("missing local PSSI")?;
    assert!(!pssi_local.scrambled);
    assert_eq!(pssi_local.to_song_structure(), out.song_structure);

    let ext_usb_bytes = patch_anlz_for_usb_export(
        &ext_local_bytes,
        AnlzFileKind::Ext,
        Some("/Contents/House/160.flac"),
        &bundle.cues,
    )?;
    let parsed_usb = AnlzFile::parse(&ext_usb_bytes)?;
    let pssi_usb = parsed_usb.pssi().ok_or("missing USB PSSI")?;
    assert!(pssi_usb.scrambled);
    assert_eq!(pssi_usb.to_song_structure(), out.song_structure);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn set_bar_one_reanchor_handles_2beat_and_4bar_offsets_zero_redecode_under_2ms() -> TestResult {
    let sections = [
        (16, SectionSpec::Intro),
        (32, SectionSpec::Drop),
        (16, SectionSpec::Breakdown),
        (8, SectionSpec::Buildup),
        (32, SectionSpec::Drop),
        (16, SectionSpec::Outro),
    ];
    let cfg = PhraseSegmenterConfig::default();

    // Case A: Intentional 2-beat wrong initial downbeat -> reanchor to beat index 2.
    {
        let (bad_grid, frames) = make_house_grid_and_frames(128.0, &sections, 2)?;
        let blob = pack_beat_features(&frames);

        let started = Instant::now();
        let reanchored = reanchor_track_bar_one(
            &bad_grid,
            2,
            Some(&blob),
            None,
            -9.0,
            &FourOnTheFloorSegmenter,
            &cfg,
        )?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
        eprintln!("[opendj-analyzer] reanchor_track_bar_one (120 bars): {elapsed_ms:.3} ms");
        let reanchor_budget_ms = if cfg!(debug_assertions) { 10.0 } else { 1.0 };
        assert!(
            elapsed_ms < reanchor_budget_ms,
            "reanchor_track_bar_one took {elapsed_ms:.3} ms (budget < {reanchor_budget_ms:.1} ms)"
        );

        assert_eq!(reanchored.beat_grid.beat_num_offset, 2);
        assert_eq!(reanchored.beat_grid.entries[2].beat_num, 1);
        assert_eq!(reanchored.beat_grid.entries[0].beat_num, 3);
        assert_eq!(reanchored.beat_grid.entries[1].beat_num, 4);
        assert!(reanchored.updated_mir_fields.bar_one_verified);

        // Every phrase aligns cleanly with the shifted 2-beat origin!
        let bounds: Vec<(u32, u32, u32, PhraseLabel)> = reanchored
            .segmentation
            .phrases
            .iter()
            .map(|p| (p.start_bar, p.end_bar, p.start_beat, p.label))
            .collect();
        assert_eq!(
            bounds,
            vec![
                (0, 16, 2, PhraseLabel::Intro),
                (16, 48, 66, PhraseLabel::Drop),
                (48, 64, 194, PhraseLabel::Breakdown),
                (64, 72, 258, PhraseLabel::Buildup),
                (72, 104, 290, PhraseLabel::Drop),
                (104, 120, 418, PhraseLabel::Outro),
            ]
        );

        // Verify PQTZ + PQT2 checksum & patching via patch_anlz_mir_sections preserves waveforms & cues!
        let orig_bundle = AnalysisBundle {
            track_id: TrackId::new(),
            audio_hash: None,
            audio_path: "?/shift2.flac".to_owned(),
            total_samples: 44_100 * 240,
            sample_rate_hz: 44_100,
            beat_grid: Some(bad_grid),
            key: None,
            loudness: None,
            waveforms: WaveformSet {
                pwav: vec![0x33; PWAV_COLUMNS],
                pwv2: vec![0x07; PWV2_COLUMNS],
                pwv3: vec![0x44; 100],
                pwv4: vec![[2, -2, 2, 2, 2, 2]; PWV4_COLUMNS],
                pwv5: vec![0x4920; 100],
                pwv6: vec![[11, 22, 33]; PWV6_COLUMNS],
                pwv7: vec![[11, 22, 33]; 100],
                pwvc: [100, 100, 100],
            },
            cues: vec![Cue {
                slot: CueSlot::hot(2)?,
                is_active_loop: false,
                in_time_ms: 5_000,
                in_time_us: 0,
                out_time_ms: None,
                out_time_us: 0,
                color: None,
                comment: "Cue C".to_owned(),
                loop_fraction: None,
                in_seek_info: None,
                out_seek_info: None,
                mpeg_info: None,
            }],
            seek_table: None,
            song_structure: None,
            vocal_presence: None,
            mir_features: None,
            phrases: Vec::new(),
        };
        let dat_bytes = AnlzFile::build_dat(&orig_bundle)?.to_bytes()?;
        let ext_bytes = AnlzFile::build_ext(&orig_bundle, false)?.to_bytes()?;
        let bands3_bytes = AnlzFile::build_ex2(&orig_bundle)?.to_bytes()?;

        let patch = AnlzMirPatch {
            beat_grid: Some(&reanchored.beat_grid),
            song_structure: Some(&reanchored.segmentation.song_structure),
            scramble_pssi: false,
            vocal_presence: None,
        };
        let patched_dat = patch_anlz_mir_sections(&dat_bytes, AnlzFileKind::Dat, &patch)?;
        let patched_ext = patch_anlz_mir_sections(&ext_bytes, AnlzFileKind::Ext, &patch)?;

        let p_dat = AnlzFile::parse(&patched_dat)?;
        let p_ext = AnlzFile::parse(&patched_ext)?;
        let parsed_bands3 = AnlzFile::parse(&bands3_bytes)?;
        let std_grid = p_dat.pqtz().ok_or("missing patched PQTZ")?;
        let ext_grid = p_ext.pqt2().ok_or("missing patched PQT2")?;
        ext_grid.verify_against_pqtz(std_grid)?;
        assert_eq!(ext_grid.pqtz_checksum, reanchored.beat_grid.pqtz_checksum());
        assert_eq!(ext_grid.beat_num_offset, 2);

        let triplet = extract_triplet(&p_dat, Some(&p_ext), Some(&parsed_bands3))?;
        assert_eq!(triplet.waveforms, orig_bundle.waveforms);
        assert_eq!(triplet.cues, orig_bundle.cues);
        assert_eq!(
            triplet.song_structure.as_ref(),
            Some(&reanchored.segmentation.song_structure)
        );

        // Also exercise legacy fallback path (beat_features_blob = None, fallback_anlz = Some(&triplet)).
        let fallback_reanchor = reanchor_track_bar_one(
            &reanchored.beat_grid,
            2,
            None,
            Some(&triplet),
            -9.0,
            &FourOnTheFloorSegmenter,
            &cfg,
        )?;
        assert!(fallback_reanchor.updated_mir_fields.bar_one_verified);
        assert_ne!(fallback_reanchor.segmentation.phrases.as_slice(), []);
    }

    // Case B: Intentional 4-bar (16-beat) pickup offset -> reanchor to beat index 16 (anchor_bar = 4).
    {
        let (pickup_grid, frames) = make_house_grid_and_frames(128.0, &sections, 16)?;
        let blob = pack_beat_features(&frames);

        let reanchored = reanchor_track_bar_one(
            &pickup_grid,
            16,
            Some(&blob),
            None,
            -9.0,
            &FourOnTheFloorSegmenter,
            &cfg,
        )?;
        assert_eq!(reanchored.beat_grid.beat_num_offset, 16);
        assert_eq!(reanchored.beat_grid.entries[16].beat_num, 1);
        assert!(reanchored.updated_mir_fields.bar_one_verified);
        // Must place a clean phrase boundary right at bar 4 (the user's Bar 1!).
        assert!(
            reanchored
                .segmentation
                .phrases
                .iter()
                .any(|p| p.start_bar == 4 && p.start_beat == 16),
            "expected phrase boundary right at anchor_bar=4 (beat 16), got {:?}",
            reanchored
                .segmentation
                .phrases
                .iter()
                .map(|p| (p.start_bar, p.end_bar, p.label))
                .collect::<Vec<_>>()
        );
    }

    Ok(())
}

#[test]
fn five_minute_pass1_mir_plus_dp_phrases_overhead_stays_under_2ms() -> TestResult {
    // 5-minute 128 BPM track: 300 s -> 30,000 STFT frames @ 100 fps, 640 beats (160 bars).
    let sections = [
        (16, SectionSpec::Intro),
        (32, SectionSpec::Drop),
        (16, SectionSpec::Breakdown),
        (8, SectionSpec::Buildup),
        (32, SectionSpec::Drop),
        (16, SectionSpec::Breakdown),
        (8, SectionSpec::Buildup),
        (16, SectionSpec::Drop),
        (16, SectionSpec::Outro),
    ];
    let (grid, _) = make_house_grid_and_frames(128.0, &sections, 0)?;

    let n_frames = 30_000_usize;
    let band_frames: Vec<opendj_analyzer::FrameBandEnergy> = (0..n_frames)
        .map(|i| {
            let phase = f32::from(u16::try_from(i % 47).unwrap_or(0)) / 47.0;
            let kick = if phase < 0.12 { 0.04 } else { 0.002 };
            opendj_analyzer::FrameBandEnergy {
                sub: kick,
                upper_bass: 0.008,
                mid_vocal: 0.006,
                high_perc: 0.004,
                centroid_hz: 1_450.0,
            }
        })
        .collect();
    let stft_extras = StftExtras {
        band_frames,
        chroma_10fps: vec![[1.0 / 12.0; 12]; 3_000],
        tonal_10fps: vec![0.6; 3_000],
        extras_fps: 10.0,
        yamnet_mel_64: None,
    };
    let mel = opendj_analyzer::MelSpectrogram {
        data: Vec::new(),
        frames: n_frames,
        n_mels: 128,
        frame_rate_hz: 100.0,
        sample_rate_hz: 44_100,
        total_samples: 44_100 * 300,
    };
    let loudness = LoudnessInfo {
        integrated_lufs: -8.5,
        true_peak_dbtp: -0.2,
        auto_gain_db: -5.5,
        loudness_range_lu: Some(4.8),
    };
    let curves = LoudnessCurves {
        blocks_400ms_lufs: vec![-8.5; 2_997],
        blocks_3s_lufs: vec![-8.5; 2_971],
        hop_sec: 0.1,
    };
    let vocal: VocalDetectionOutput =
        build_vocal_detection_output(VocalSource::DspFallback, &vec![0.05; 6_460], 300.0);
    let cfg = PhraseSegmenterConfig::default();

    // Warm up once, then measure median of 5 iterations.
    let input = MirExtractionInput {
        beat_grid: &grid,
        mel: &mel,
        key_estimate: None,
        loudness: &loudness,
        loudness_curves: &curves,
        stft_extras: &stft_extras,
        vocal: &vocal,
        segmenter: &FourOnTheFloorSegmenter,
        phrase_config: &cfg,
    };
    let _warm = extract_mir_and_phrases(&input)?;

    let mut timings_ms = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        let res = extract_mir_and_phrases(&input)?;
        assert_ne!(res.phrases.as_slice(), []);
        timings_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }
    timings_ms.sort_by(f64::total_cmp);
    let median_ms = timings_ms[2];
    eprintln!("[opendj-analyzer] 5-min MIR + DP phrases median overhead: {median_ms:.3} ms");

    // Strict < 2.0 ms budget in release; generous 25 ms ceiling in unoptimized debug builds
    // under parallel nextest CPU load.
    let budget_ms = if cfg!(debug_assertions) { 25.0 } else { 2.0 };
    assert!(
        median_ms < budget_ms,
        "5-min MIR + DP phrases took {median_ms:.3} ms (budget < {budget_ms:.1} ms)"
    );
    Ok(())
}
