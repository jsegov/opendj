//! Comprehensive integration tests for `opendj-analyzer` using deterministic `MemoryPcmDecoder`
//! synthetic signals and full `.DAT`/`.EXT`/`.2EX` round-trips via `opendj-formats`.

#![allow(unused_crate_dependencies)]

#[cfg(feature = "ffmpeg")]
use std::collections::BTreeMap;
use std::error::Error;
use std::f64::consts::PI;
use std::fs;
#[cfg(feature = "ffmpeg")]
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use opendj_analyzer::{
    AnalysisConfig, AnalyzerError, BatchAnalyzer, BatchBeatModel, BatchJob, BeatActivations,
    BpmRange, DEFAULT_TARGET_LUFS, DspBeatTracker, MelSpectrogram, OnnxBeatBatcher, OnnxBeatConfig,
    OnnxBeatEngine, analyze_decoder, write_anlz_cache,
};
use opendj_core::{
    BeatAnalysisMode, MusicalKey, PWAV_COLUMNS, PWV2_COLUMNS, PWV4_COLUMNS, PWV6_COLUMNS, TrackId,
    WaveformSet,
};
#[cfg(feature = "ffmpeg")]
use opendj_decode::FfmpegDecoder;
use opendj_decode::{AudioDecoder, MemoryPcmDecoder};
use opendj_formats::anlz::{
    AnlzFile, Pqt2Section, PqtzSection, extract_triplet, unpack_mono_bar, unpack_pwv5,
};
use tempfile::tempdir;

type TestResult = std::result::Result<(), Box<dyn Error>>;

/// Synthesizes a 4-on-the-floor kick + snare (beats 2 & 4) + bar-1 accent + harmonic pad.
fn synth_house_track(sr: u32, bpm: f64, duration_sec: f64, chord_hz: &[f64]) -> Vec<f32> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (f64::from(sr) * duration_sec).round() as usize;
    let beat_period = 60.0 / bpm;
    let mut out = vec![0.0_f32; n];

    // Gentle sustained harmonic pad so key detection + beat detection both engage simultaneously.
    if !chord_hz.is_empty() {
        for (i, sample) in out.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f64 / f64::from(sr);
            let mut pad = 0.0_f64;
            for &f in chord_hz {
                pad += (2.0 * PI * f * t).sin() + 0.25 * (2.0 * PI * 2.0 * f * t).sin();
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            {
                *sample = (0.14 * pad / (chord_hz.len() as f64)) as f32;
            }
        }
    }

    let mut beat_idx = 0_usize;
    loop {
        #[allow(clippy::cast_precision_loss)]
        let onset_sec = 0.06 + (beat_idx as f64) * beat_period;
        if onset_sec >= duration_sec {
            break;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let start = (onset_sec * f64::from(sr)).round() as usize;
        let hit_len = (sr as usize / 8).min(n.saturating_sub(start));
        let in_bar = beat_idx % 4;

        for k in 0..hit_len {
            #[allow(clippy::cast_precision_loss)]
            let t = k as f64 / f64::from(sr);
            let kick_env = (-t * 28.0).exp();
            let kick_freq = 50.0 + 125.0 * (-t * 48.0).exp();
            let mut s = 0.65 * kick_env * (2.0 * PI * kick_freq * t).sin();

            if in_bar == 1 || in_bar == 3 {
                let snare_env = (-t * 38.0).exp();
                s += 0.22 * snare_env * (2.0 * PI * 220.0 * t).sin();
            }
            if in_bar == 0 {
                let accent_env = (-t * 14.0).exp();
                s += 0.35
                    * accent_env
                    * ((2.0 * PI * 440.0 * t).sin()
                        + (2.0 * PI * 880.0 * t).sin()
                        + (2.0 * PI * 3_520.0 * t).sin())
                    / 3.0;
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                out[start + k] = (out[start + k] + s as f32).clamp(-1.0, 1.0);
            }
        }
        beat_idx += 1;
    }

    out
}

fn synth_tone(sr: u32, freq_hz: f64, amplitude: f64, duration_sec: f64) -> Vec<f32> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (f64::from(sr) * duration_sec).round() as usize;
    (0..n)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f64 / f64::from(sr);
            #[allow(clippy::cast_possible_truncation)]
            let s = (amplitude * (2.0 * PI * freq_hz * t).sin()) as f32;
            s
        })
        .collect()
}

fn synth_chord(sr: u32, freqs_hz: &[f64], duration_sec: f64) -> Vec<f32> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (f64::from(sr) * duration_sec).round() as usize;
    (0..n)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f64 / f64::from(sr);
            let mut sum = 0.0_f64;
            for &f in freqs_hz {
                sum += (2.0 * PI * f * t).sin() + 0.30 * (2.0 * PI * 2.0 * f * t).sin();
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            let s = (0.55 * sum / (freqs_hz.len() as f64)) as f32;
            s
        })
        .collect()
}

#[test]
fn synthetic_128_bpm_four_on_the_floor_accuracy_and_pqt2_checksum() -> TestResult {
    let sr = 44_100_u32;
    let pcm = synth_house_track(sr, 128.0, 16.0, &[]);
    let mut decoder = MemoryPcmDecoder::new(sr, pcm.clone(), pcm)?;
    let cfg = AnalysisConfig {
        beat_mode: BeatAnalysisMode::Normal,
        min_bpm: 68,
        max_bpm: 135,
        ..AnalysisConfig::default()
    };

    let bundle = analyze_decoder(&mut decoder, &cfg)?;
    let grid = bundle.beat_grid.as_ref().ok_or("missing beat_grid")?;
    assert_eq!(grid.mode, BeatAnalysisMode::Normal);
    assert!(grid.len() >= 30, "expected >= 30 beats, got {}", grid.len());

    let avg_bpm = f64::from(grid.average_bpm_x100().ok_or("missing avg bpm")?) / 100.0;
    assert!(
        (avg_bpm - 128.0).abs() <= 0.1,
        "expected 128.00 +/- 0.1 BPM, got {avg_bpm:.2}"
    );

    // Every beat must have beat_num in 1..=4, time_us in 0..=999, and cycle 1->2->3->4->1.
    for pair in grid.entries.windows(2) {
        let expected_next = (pair[0].beat_num % 4) + 1;
        assert_eq!(pair[1].beat_num, expected_next);
        assert!(pair[0].time_us <= 999);
    }

    // Verify PQTZ + PQT2 exact checksum and anchor verification.
    let std_grid = PqtzSection::from_beat_grid(grid);
    let ext_grid = Pqt2Section::from_beat_grid(grid)?;
    ext_grid.verify_against_pqtz(&std_grid)?;
    assert_eq!(ext_grid.pqtz_checksum, grid.pqtz_checksum());

    Ok(())
}

#[test]
fn synthetic_a_minor_and_c_major_key_detection() -> TestResult {
    let sr = 44_100_u32;
    let cfg = AnalysisConfig::default();

    // A minor triad: A3 (220.0 Hz), C4 (261.63 Hz), E4 (329.63 Hz) -> 8A / Am / 1m
    let am_pcm = synth_chord(sr, &[220.0, 261.625_6, 329.627_6], 3.0);
    let mut am_dec = MemoryPcmDecoder::new(sr, am_pcm.clone(), am_pcm)?;
    let am_bundle = analyze_decoder(&mut am_dec, &cfg)?;
    let am_key = am_bundle.key.ok_or("expected A minor key")?;
    assert_eq!(am_key, MusicalKey::Am);
    assert_eq!(am_key.camelot(), "8A");
    assert_eq!(am_key.classic(), "Am");
    assert_eq!(am_key.open_key(), "1m");

    // C major triad: C4 (261.63 Hz), E4 (329.63 Hz), G4 (392.00 Hz) -> 8B / C / 1d
    let c_pcm = synth_chord(sr, &[261.625_6, 329.627_6, 391.995_4], 3.0);
    let mut c_dec = MemoryPcmDecoder::new(sr, c_pcm.clone(), c_pcm)?;
    let c_bundle = analyze_decoder(&mut c_dec, &cfg)?;
    let c_key = c_bundle.key.ok_or("expected C major key")?;
    assert_eq!(c_key, MusicalKey::C);
    assert_eq!(c_key.camelot(), "8B");
    assert_eq!(c_key.classic(), "C");
    assert_eq!(c_key.open_key(), "1d");

    Ok(())
}

#[test]
fn synthetic_minus_18_dbfs_1khz_stereo_sine_bs1770_lufs() -> TestResult {
    let amp = 10.0_f64.powf(-18.0 / 20.0);
    for sr in [44_100_u32, 48_000_u32] {
        let pcm = synth_tone(sr, 1_000.0, amp, 3.0);
        let mut dec = MemoryPcmDecoder::new(sr, pcm.clone(), pcm)?;
        let bundle = analyze_decoder(&mut dec, &AnalysisConfig::default())?;
        let loudness = bundle.loudness.ok_or("missing loudness")?;
        assert!(
            (loudness.integrated_lufs - (-18.0)).abs() <= 0.5,
            "sr={sr}: expected -18.0 +/- 0.5 LUFS, got {}",
            loudness.integrated_lufs
        );
        assert!(
            (loudness.auto_gain_db - (DEFAULT_TARGET_LUFS - loudness.integrated_lufs)).abs() < 1e-3
        );
    }
    Ok(())
}

#[test]
fn tone_waveform_channel_isolation_rgb_pwvc_and_preview_dimensions() -> TestResult {
    let sr = 44_100_u32;
    let cfg = AnalysisConfig::default();

    let low_pcm = synth_tone(sr, 80.0, 0.75, 2.0);
    let mid_pcm = synth_tone(sr, 700.0, 0.75, 2.0);
    let high_pcm = synth_tone(sr, 5_000.0, 0.75, 2.0);

    let mut d_low = MemoryPcmDecoder::new(sr, low_pcm.clone(), low_pcm)?;
    let mut d_mid = MemoryPcmDecoder::new(sr, mid_pcm.clone(), mid_pcm)?;
    let mut d_high = MemoryPcmDecoder::new(sr, high_pcm.clone(), high_pcm)?;

    let b_low = analyze_decoder(&mut d_low, &cfg)?;
    let b_mid = analyze_decoder(&mut d_mid, &cfg)?;
    let b_high = analyze_decoder(&mut d_high, &cfg)?;

    let expected_n = WaveformSet::expected_detailed_columns(b_low.total_samples, sr);
    let mid_col = expected_n / 2;

    for b in [&b_low, &b_mid, &b_high] {
        let wf = &b.waveforms;
        wf.validate()?;
        assert_eq!(wf.pwav.len(), PWAV_COLUMNS);
        assert_eq!(wf.pwv2.len(), PWV2_COLUMNS);
        assert_eq!(wf.pwv4.len(), PWV4_COLUMNS);
        assert_eq!(wf.pwv6.len(), PWV6_COLUMNS);
        assert_eq!(wf.pwv3.len(), expected_n);
        assert_eq!(wf.pwv5.len(), expected_n);
        assert_eq!(wf.pwv7.len(), expected_n);
        assert!((80..=300).contains(&wf.pwvc[0]));
        assert!((80..=300).contains(&wf.pwvc[1]));
        assert!((80..=500).contains(&wf.pwvc[2]));
        for &entry in &wf.pwav {
            let (_, h) = unpack_mono_bar(entry);
            assert!((2..=25).contains(&h));
        }
        for &entry in &wf.pwv2 {
            assert!((1..=15).contains(&entry));
        }
    }

    // PWV7 3-band channel isolation (both displayed byte dominance and pre-PWVC stopband ratio).
    let c_low = b_low.waveforms.pwv7[mid_col];
    let c_mid = b_mid.waveforms.pwv7[mid_col];
    let c_high = b_high.waveforms.pwv7[mid_col];
    assert!(
        c_low[0] > c_low[1] * 2 && c_low[0] > c_low[2] * 2,
        "{c_low:?}"
    );
    assert!(c_mid[1] > c_mid[0] && c_mid[1] > c_mid[2] * 5, "{c_mid:?}");
    let mid_unscaled_ratio = (f32::from(c_mid[1]) / f32::from(b_mid.waveforms.pwvc[1]))
        / (f32::from(c_mid[0]).max(1.0) / f32::from(b_mid.waveforms.pwvc[0]));
    assert!(
        mid_unscaled_ratio > 3.5,
        "expected >3.5x Mid-over-Low filter isolation at 700 Hz, got {mid_unscaled_ratio:.2}"
    );
    assert!(
        c_high[2] > c_high[0] * 2 && c_high[2] > c_high[1] * 2,
        "{c_high:?}"
    );

    // PWV5 RGB differentiation.
    let (rl, gl, bl, _) = unpack_pwv5(b_low.waveforms.pwv5[mid_col]);
    let (rm, gm, bm, _) = unpack_pwv5(b_mid.waveforms.pwv5[mid_col]);
    let (rh, gh, bh, _) = unpack_pwv5(b_high.waveforms.pwv5[mid_col]);
    assert!(rl > gl && rl > bl);
    assert!(gm > rm && gm > bm);
    assert!(bh > rh && bh > gh);

    Ok(())
}

#[test]
fn full_analyze_write_anlz_cache_and_reparse_round_trip() -> TestResult {
    let sr = 44_100_u32;
    let pcm = synth_house_track(sr, 128.0, 10.0, &[220.0, 261.625_6, 329.627_6]);
    let track_id = TrackId::new();
    let audio_path = "?/synthetic_128bpm_am.wav".to_owned();

    let mut decoder = MemoryPcmDecoder::new(sr, pcm.clone(), pcm)?;
    let cfg = AnalysisConfig {
        beat_mode: BeatAnalysisMode::Normal,
        track_id: Some(track_id),
        audio_path: Some(audio_path.clone()),
        ..AnalysisConfig::default()
    };

    let bundle = analyze_decoder(&mut decoder, &cfg)?;
    assert_eq!(bundle.track_id, track_id);
    assert_eq!(bundle.audio_path, audio_path);
    assert!(bundle.audio_hash.is_some());
    assert_eq!(bundle.key, Some(MusicalKey::Am));

    let tmp = tempdir()?;
    let paths = write_anlz_cache(tmp.path(), track_id, &bundle)?;
    assert!(paths.dat.exists());
    assert!(paths.ext.exists());
    assert!(paths.ex2.exists());

    // Confirm zero leftover temporary files in the sharded directory.
    let entries: Vec<_> = fs::read_dir(&paths.dir)?.collect::<std::io::Result<_>>()?;
    assert_eq!(entries.len(), 3);

    // Re-parse all three containers via opendj-formats and validate full semantic round-trip.
    let dat = AnlzFile::parse(&fs::read(&paths.dat)?)?;
    let ext = AnlzFile::parse(&fs::read(&paths.ext)?)?;
    let ex2 = AnlzFile::parse(&fs::read(&paths.ex2)?)?;

    let triplet = extract_triplet(&dat, Some(&ext), Some(&ex2))?;
    assert_eq!(triplet.audio_path.as_deref(), Some(audio_path.as_str()));
    assert_eq!(triplet.beat_grid, bundle.beat_grid);
    assert_eq!(triplet.waveforms, bundle.waveforms);

    Ok(())
}

#[test]
fn dynamic_mode_round_trips_through_anlz_pqt2() -> TestResult {
    let sr = 44_100_u32;
    let pcm = synth_house_track(sr, 124.0, 10.0, &[]);
    let track_id = TrackId::new();
    let mut decoder = MemoryPcmDecoder::new(sr, pcm.clone(), pcm)?;
    let cfg = AnalysisConfig {
        beat_mode: BeatAnalysisMode::Dynamic,
        track_id: Some(track_id),
        audio_path: Some("?/dynamic_test.wav".to_owned()),
        ..AnalysisConfig::default()
    };

    let bundle = analyze_decoder(&mut decoder, &cfg)?;
    let grid = bundle.beat_grid.as_ref().ok_or("missing dynamic grid")?;
    assert_eq!(grid.mode, BeatAnalysisMode::Dynamic);
    assert!(grid.len() >= 15);

    let tmp = tempdir()?;
    let paths = write_anlz_cache(tmp.path(), track_id, &bundle)?;
    let dat = AnlzFile::parse(&fs::read(&paths.dat)?)?;
    let ext = AnlzFile::parse(&fs::read(&paths.ext)?)?;
    let pqt2 = ext.pqt2().ok_or("missing PQT2")?;
    assert_eq!(pqt2.beat_analysis_type, 0x02);
    let triplet = extract_triplet(&dat, Some(&ext), None)?;
    assert_eq!(triplet.beat_grid, bundle.beat_grid);

    Ok(())
}

struct CountingBatchModel {
    batches: Arc<AtomicUsize>,
}

impl BatchBeatModel for CountingBatchModel {
    fn infer_batch(
        &mut self,
        batch: &[&MelSpectrogram],
    ) -> opendj_analyzer::Result<Vec<BeatActivations>> {
        self.batches.fetch_add(1, Ordering::Relaxed);
        Ok(batch
            .iter()
            .map(|mel| DspBeatTracker::extract_activations(mel))
            .collect())
    }
}

#[test]
fn batch_analyzer_runs_bounded_workers_with_progress_and_shared_ml_batcher() -> TestResult {
    let sr = 44_100_u32;
    let pcm_a = Arc::new(synth_house_track(
        sr,
        128.0,
        6.0,
        &[220.0, 261.625_6, 329.627_6],
    ));
    let pcm_b = Arc::new(synth_house_track(
        sr,
        120.0,
        6.0,
        &[261.625_6, 329.627_6, 391.995_4],
    ));

    let batches_run = Arc::new(AtomicUsize::new(0));
    let batcher = OnnxBeatBatcher::spawn(
        CountingBatchModel {
            batches: Arc::clone(&batches_run),
        },
        8,
        20,
    )?;

    let cfg = AnalysisConfig {
        dsp_workers: 4,
        ..AnalysisConfig::default()
    };
    let analyzer = BatchAnalyzer::with_tracker(cfg, Arc::new(batcher))?;
    assert_eq!(analyzer.worker_count(), 4);

    let mut jobs = Vec::new();
    let mut expected_ids = Vec::new();
    for idx in 0..8_usize {
        let id = TrackId::new();
        expected_ids.push(id);
        let pcm = if idx % 2 == 0 {
            Arc::clone(&pcm_a)
        } else {
            Arc::clone(&pcm_b)
        };
        jobs.push(BatchJob::new(id, format!("?/track_{idx}.wav"), move || {
            let dec = MemoryPcmDecoder::new(sr, (*pcm).clone(), (*pcm).clone())?;
            Ok(Box::new(dec) as Box<dyn AudioDecoder>)
        }));
    }

    let progress_calls = Arc::new(AtomicUsize::new(0));
    let progress_ref = Arc::clone(&progress_calls);
    let results = analyzer.analyze_batch(jobs, move |p| {
        assert_eq!(p.total, 8);
        assert!(p.succeeded);
        progress_ref.fetch_add(1, Ordering::Relaxed);
    });

    assert_eq!(progress_calls.load(Ordering::Relaxed), 8);
    assert_eq!(results.len(), 8);
    assert!(batches_run.load(Ordering::Relaxed) >= 1);

    for (idx, res) in results.into_iter().enumerate() {
        let bundle = res?;
        assert_eq!(bundle.track_id, expected_ids[idx]);
        let expected_key = if idx % 2 == 0 {
            MusicalKey::Am
        } else {
            MusicalKey::C
        };
        assert_eq!(bundle.key, Some(expected_key));
    }

    Ok(())
}

#[test]
fn error_paths_and_edge_cases_handled_without_panics() -> TestResult {
    // 1. Zero-length stream fails cleanly with InvalidInput.
    let mut empty_dec = MemoryPcmDecoder::new(44_100, Vec::new(), Vec::new())?;
    let err = analyze_decoder(&mut empty_dec, &AnalysisConfig::default());
    assert!(matches!(err, Err(AnalyzerError::InvalidInput(_))));

    // 2. Invalid BPM range rejected cleanly.
    assert!(BpmRange::new(20, 120).is_err());
    assert!(BpmRange::new(140, 120).is_err());

    // 3. Missing ONNX model path returns MlRuntime error cleanly.
    let missing_cfg = OnnxBeatConfig::new("/nonexistent/opendj_missing_beat_model.onnx");
    let ml_err = OnnxBeatEngine::load(missing_cfg);
    assert!(matches!(ml_err, Err(AnalyzerError::MlRuntime(_))));

    // 4. Silent stream analyzes cleanly without NaN and round-trips through ANLZ.
    let zeros = vec![0.0_f32; 44_100];
    let mut silent_dec = MemoryPcmDecoder::new(44_100, zeros.clone(), zeros)?;
    let silent_bundle = analyze_decoder(&mut silent_dec, &AnalysisConfig::default())?;
    assert!(silent_bundle.key.is_none());
    let loud = silent_bundle.loudness.ok_or("missing loudness")?;
    assert!(loud.integrated_lufs.is_finite());
    assert!(loud.true_peak_dbtp.is_finite());

    let tmp = tempdir()?;
    let paths = write_anlz_cache(tmp.path(), silent_bundle.track_id, &silent_bundle)?;
    let dat = AnlzFile::parse(&fs::read(&paths.dat)?)?;
    let ext = AnlzFile::parse(&fs::read(&paths.ext)?)?;
    let ex2 = AnlzFile::parse(&fs::read(&paths.ex2)?)?;
    let _triplet = extract_triplet(&dat, Some(&ext), Some(&ex2))?;

    Ok(())
}

#[test]
fn multi_sample_rate_waveforms_short_loudness_lra_and_stft_upsampling() -> TestResult {
    // 1. Exercise 96 kHz (biquad_decim=4), 22.05 kHz (biquad_decim=1), and empty waveforms.
    for sr in [22_050_u32, 96_000_u32] {
        let pcm = synth_tone(sr, 440.0, 0.7, 1.0);
        let wf = opendj_analyzer::compute_waveforms_stereo(sr, &pcm, &pcm);
        wf.validate()?;
        assert_eq!(
            wf.pwv7.len(),
            WaveformSet::expected_detailed_columns(pcm.len() as u64, sr)
        );
    }
    let empty_wf = opendj_analyzer::WaveformEngine::new(44_100, None).finish();
    assert_eq!(empty_wf.pwv7, Vec::<[u8; 3]>::new());

    // 2. Exercise calc_zoom_wave_colour edge cases (zero silence, mud suppression, dominant boost).
    assert_eq!(
        opendj_analyzer::calc_zoom_wave_colour(0.0, 0.0, 0.0),
        (7, 7, 7)
    );
    let mud = opendj_analyzer::calc_zoom_wave_colour(1.0, 0.9, 0.05);
    assert!(mud.0 >= mud.2);
    let pure_hi = opendj_analyzer::calc_zoom_wave_colour(0.0, 0.0, 1.0);
    assert_eq!(pure_hi.2, 7);

    // 3. Exercise short (<400 ms) loudness fallback & EBU R128 LRA (>3 s dynamic quiet+loud track).
    let short_tone = synth_tone(48_000, 1_000.0, 0.25, 0.15);
    let short_info =
        opendj_analyzer::measure_loudness_stereo(48_000, &short_tone, &short_tone, -14.0);
    assert!(short_info.integrated_lufs.is_finite() && short_info.integrated_lufs > -30.0);
    assert!(short_info.loudness_range_lu.is_none());

    let quiet = synth_tone(48_000, 1_000.0, 0.05, 4.0);
    let loud = synth_tone(48_000, 1_000.0, 0.50, 4.0);
    let mut dynamic_pcm = Vec::with_capacity(quiet.len() + loud.len());
    dynamic_pcm.extend_from_slice(&quiet);
    dynamic_pcm.extend_from_slice(&loud);
    let dyn_info =
        opendj_analyzer::measure_loudness_stereo(48_000, &dynamic_pcm, &dynamic_pcm, -14.0);
    let lra = dyn_info.loudness_range_lu.ok_or("expected Some(LRA)")?;
    assert!(lra > 10.0, "expected >10 LU dynamic range, got {lra}");

    // 4. Exercise STFT upsampling (50 fps -> 100 fps) & frame bounds.
    let tone = synth_tone(44_100, 440.0, 0.5, 1.0);
    let mut stft =
        opendj_analyzer::StreamingStft::with_defaults(44_100, 50, Some(tone.len() as u64));
    for chunk in tone.chunks(opendj_decode::DECODED_CHUNK_FRAMES) {
        stft.process_chunk(chunk, chunk);
    }
    let (mel_50, _) = stft.finish();
    assert!(mel_50.frame(0).is_some());
    assert!(mel_50.frame(mel_50.frames + 1).is_none());
    let mel_100 = mel_50.resample_time(100.0);
    assert!(mel_100.frames >= mel_50.frames);

    Ok(())
}

struct FailingBatchModel;
impl BatchBeatModel for FailingBatchModel {
    fn infer_batch(
        &mut self,
        _batch: &[&MelSpectrogram],
    ) -> opendj_analyzer::Result<Vec<BeatActivations>> {
        Err(AnalyzerError::MlRuntime(
            "simulated backend failure".to_owned(),
        ))
    }
}

struct MismatchBatchModel;
impl BatchBeatModel for MismatchBatchModel {
    fn infer_batch(
        &mut self,
        _batch: &[&MelSpectrogram],
    ) -> opendj_analyzer::Result<Vec<BeatActivations>> {
        Ok(Vec::new())
    }
}

#[test]
fn batcher_error_propagation_and_batch_analyzer_default_dsp_paths() -> TestResult {
    // 1. Batcher propagates model errors & output-count mismatches cleanly without panicking.
    let mel = MelSpectrogram {
        data: vec![0.0; 128 * 10],
        frames: 10,
        n_mels: 128,
        frame_rate_hz: 50.0,
        sample_rate_hz: 44_100,
        total_samples: 8_820,
    };
    let fail_batcher = OnnxBeatBatcher::spawn(FailingBatchModel, 4, 2)?;
    assert_eq!(fail_batcher.batch_size(), 4);
    assert!(matches!(
        fail_batcher.submit(mel.clone(), BeatAnalysisMode::Normal, BpmRange::default()),
        Err(AnalyzerError::MlRuntime(_))
    ));

    let mismatch_batcher = OnnxBeatBatcher::spawn(MismatchBatchModel, 4, 2)?;
    assert!(matches!(
        mismatch_batcher.submit(mel, BeatAnalysisMode::Dynamic, BpmRange::default()),
        Err(AnalyzerError::MlRuntime(_))
    ));

    // 2. BatchAnalyzer::new (default DSP tracker), empty batch, and mixed ok/err job handling.
    let analyzer = BatchAnalyzer::new(AnalysisConfig {
        dsp_workers: 2,
        ..AnalysisConfig::default()
    })?;
    assert!(analyzer.analyze_batch(Vec::new(), |_| {}).is_empty());

    let pcm = synth_tone(44_100, 440.0, 0.5, 1.0);
    let ok_id = TrackId::new();
    let err_id = TrackId::new();
    let jobs = vec![
        BatchJob::new(ok_id, "?/ok.wav", move || {
            Ok(Box::new(MemoryPcmDecoder::new(44_100, pcm.clone(), pcm)?) as Box<dyn AudioDecoder>)
        }),
        BatchJob::new(err_id, "?/empty.wav", || {
            Ok(
                Box::new(MemoryPcmDecoder::new(44_100, Vec::new(), Vec::new())?)
                    as Box<dyn AudioDecoder>,
            )
        }),
    ];

    let failures = Arc::new(AtomicUsize::new(0));
    let failures_ref = Arc::clone(&failures);
    let outcomes = analyzer.analyze_batch(jobs, move |p| {
        if !p.succeeded {
            failures_ref.fetch_add(1, Ordering::Relaxed);
        }
    });
    assert_eq!(outcomes.len(), 2);
    assert!(outcomes[0].is_ok());
    assert!(outcomes[1].is_err());
    assert_eq!(failures.load(Ordering::Relaxed), 1);

    // 3. Empty/silent beat activations return empty validated BeatGrids in both modes.
    let empty_act = BeatActivations {
        beat: vec![0.0; 200],
        downbeat: vec![0.0; 200],
        frame_rate_hz: 100.0,
        duration_sec: 2.0,
    };
    let g_norm = opendj_analyzer::postprocess_normal(&empty_act, BpmRange::default())?;
    let g_dyn = opendj_analyzer::postprocess_dynamic(&empty_act, BpmRange::default())?;
    assert!(g_norm.is_empty());
    assert!(g_dyn.is_empty());

    Ok(())
}

#[cfg(feature = "ffmpeg")]
struct GroundTruthTrack {
    track_id: TrackId,
    audio_path: PathBuf,
    ppth: String,
    ground_truth_bpm: f64,
}

#[cfg(feature = "ffmpeg")]
fn collect_paths_read_only(
    dir: &Path,
    predicate: &impl Fn(&Path) -> bool,
    out: &mut Vec<PathBuf>,
) -> std::io::Result<()> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            collect_paths_read_only(&path, predicate, out)?;
        } else if meta.is_file() && predicate(&path) {
            out.push(path);
        }
    }
    Ok(())
}

#[cfg(feature = "ffmpeg")]
fn discover_local_ground_truth_tracks(
    usbanlz_dir: &Path,
    music_dir: &Path,
    max_tracks: usize,
) -> std::io::Result<Vec<GroundTruthTrack>> {
    const MIN_DURATION_MS: u32 = 60_000;

    let mut audio_files = Vec::new();
    collect_paths_read_only(
        music_dir,
        &|p| {
            p.extension().and_then(|e| e.to_str()).is_some_and(|ext| {
                matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "mp3" | "flac" | "aiff" | "aif" | "wav" | "m4a"
                )
            })
        },
        &mut audio_files,
    )?;
    audio_files.sort();

    let mut music_by_name: BTreeMap<String, PathBuf> = BTreeMap::new();
    for path in audio_files {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            music_by_name.entry(name.to_owned()).or_insert(path);
        }
    }
    if music_by_name.is_empty() {
        return Ok(Vec::new());
    }

    let mut dat_files = Vec::new();
    collect_paths_read_only(
        usbanlz_dir,
        &|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("ANLZ0000.DAT"))
        },
        &mut dat_files,
    )?;
    dat_files.sort();

    let mut matched = Vec::new();
    for dat_path in dat_files {
        if matched.len() >= max_tracks {
            break;
        }
        let Ok(bytes) = fs::read(&dat_path) else {
            continue;
        };
        let Ok(dat) = AnlzFile::parse(&bytes) else {
            continue;
        };
        let (Some(ppth), Some(pqtz)) = (dat.ppth(), dat.pqtz()) else {
            continue;
        };
        let Some(last_beat) = pqtz.beats.last() else {
            continue;
        };
        if last_beat.time_ms < MIN_DURATION_MS || pqtz.beats.len() < 64 {
            continue;
        }
        let Some(basename) = ppth.path.rsplit('/').next() else {
            continue;
        };
        let Some(audio_path) = music_by_name.get(basename) else {
            continue;
        };

        let mut bpm_sum = 0_u64;
        let mut bpm_min = u16::MAX;
        let mut bpm_max = 0_u16;
        for beat in &pqtz.beats {
            bpm_sum += u64::from(beat.bpm_x100);
            bpm_min = bpm_min.min(beat.bpm_x100);
            bpm_max = bpm_max.max(beat.bpm_x100);
        }
        if bpm_max.saturating_sub(bpm_min) > 100 {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let gt_bpm = (bpm_sum as f64) / (pqtz.beats.len() as f64) / 100.0;
        if !(68.0..=135.0).contains(&gt_bpm) {
            continue;
        }

        matched.push(GroundTruthTrack {
            track_id: TrackId::new(),
            audio_path: audio_path.clone(),
            ppth: ppth.path.clone(),
            ground_truth_bpm: gt_bpm,
        });
    }

    Ok(matched)
}

#[cfg(feature = "ffmpeg")]
#[test]
fn real_local_corpus_tracks_match_rekordbox_pqtz_ground_truth() -> TestResult {
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return Ok(());
    };
    let usbanlz_dir = home.join("Library/Pioneer/rekordbox/share/PIONEER/USBANLZ");
    let music_dir = home.join("Music");
    if !usbanlz_dir.is_dir() || !music_dir.is_dir() {
        // Gracefully skip on machines without local Pioneer corpus (e.g. CI runners).
        return Ok(());
    }

    let matched = discover_local_ground_truth_tracks(&usbanlz_dir, &music_dir, 4)?;
    if matched.is_empty() {
        return Ok(());
    }

    // Analyze matched real full-length tracks in parallel via BatchAnalyzer + FfmpegDecoder.
    let analyzer = BatchAnalyzer::new(AnalysisConfig {
        beat_mode: BeatAnalysisMode::Normal,
        min_bpm: 68,
        max_bpm: 135,
        ..AnalysisConfig::default()
    })?;

    let jobs: Vec<BatchJob> = matched
        .iter()
        .map(|gt| {
            let path = gt.audio_path.clone();
            BatchJob::new(gt.track_id, gt.ppth.clone(), move || {
                let dec = FfmpegDecoder::open(&path)?;
                Ok(Box::new(dec) as Box<dyn AudioDecoder>)
            })
        })
        .collect();

    let results = analyzer.analyze_batch(jobs, |_| {});
    assert_eq!(results.len(), matched.len());

    for (gt, outcome) in matched.iter().zip(results) {
        let bundle = outcome?;
        bundle.validate()?;

        let grid = bundle
            .beat_grid
            .as_ref()
            .ok_or("missing detected beat_grid")?;
        assert!(
            grid.len() >= 64,
            "track {} produced too few beats: {}",
            gt.audio_path.display(),
            grid.len()
        );
        let detected_bpm =
            f64::from(grid.average_bpm_x100().ok_or("missing detected bpm")?) / 100.0;
        let bpm_err = (detected_bpm - gt.ground_truth_bpm).abs();
        assert!(
            bpm_err <= 0.25,
            "track {} BPM mismatch: detected={detected_bpm:.2}, ground_truth={:.2}, err={bpm_err:.2}",
            gt.audio_path.display(),
            gt.ground_truth_bpm
        );

        // Verify PQT2 checksum + anchors match PQTZ.
        let std_grid = PqtzSection::from_beat_grid(grid);
        let ext_grid = Pqt2Section::from_beat_grid(grid)?;
        ext_grid.verify_against_pqtz(&std_grid)?;
        assert_eq!(ext_grid.pqtz_checksum, grid.pqtz_checksum());

        // Verify complete waveforms & finite BS.1770-4 loudness.
        bundle.waveforms.validate()?;
        assert_eq!(bundle.waveforms.pwav.len(), PWAV_COLUMNS);
        assert_eq!(bundle.waveforms.pwv2.len(), PWV2_COLUMNS);
        assert_eq!(bundle.waveforms.pwv4.len(), PWV4_COLUMNS);
        assert_eq!(bundle.waveforms.pwv6.len(), PWV6_COLUMNS);
        let expected_detailed =
            WaveformSet::expected_detailed_columns(bundle.total_samples, bundle.sample_rate_hz);
        assert_eq!(bundle.waveforms.pwv3.len(), expected_detailed);
        assert_eq!(bundle.waveforms.pwv5.len(), expected_detailed);
        assert_eq!(bundle.waveforms.pwv7.len(), expected_detailed);

        let loudness = bundle.loudness.ok_or("missing loudness")?;
        assert!(loudness.integrated_lufs.is_finite());
        assert!(
            (-45.0..=0.0).contains(&loudness.integrated_lufs),
            "unexpected loudness {} LUFS for {}",
            loudness.integrated_lufs,
            gt.audio_path.display()
        );
        assert!(loudness.true_peak_dbtp.is_finite());
    }

    Ok(())
}
