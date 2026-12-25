//! Synthetic acoustic verification tests for Pass-1 MIR descriptors (`opendj-analyzer/src/mir.rs`).
//!
//! Verifies:
//! 1. `1.8 kHz` formant vocal-band detection via Pass-1 128-Mel (`mid_density > 40` &
//!    `BeatFeatureFrame.mid_vocal`) specifically inside `PWV7`'s `1.2–3.0 kHz` blind spot!
//! 2. Straight (`500`) vs. 62%-swung (`620`) hi-hat grooves (`±20` accuracy) for both 8th & 16th swing.
//! 3. 4-on-the-floor kick strength and offbeat rolling bassline ratio (`offbeat_bass_ratio`).
//! 4. Broadband noise drum intro (`intro_atonal == true`) vs. sustained chord intro (`false`).
//! 5. 16-bar `-8 dB` breakdown (`breakdown_depth_db_x100` within `±150` of `800`).

#![allow(unused_crate_dependencies)]

use std::error::Error;
use std::f64::consts::PI;

use opendj_analyzer::{
    AnalysisConfig, DspVocalFallback, FourOnTheFloorSegmenter, LoudnessAnalyzer,
    MirExtractionInput, PhraseSegmenterConfig, StreamingStft, VocalDetector, VocalInferenceInput,
    analyze_decoder, extract_mir_and_phrases,
};
use opendj_core::{
    ATONAL_TONAL_STRENGTH_THRESHOLD_X1000, BeatAnalysisMode, BeatEntry, BeatGrid,
    unpack_beat_features,
};
use opendj_decode::MemoryPcmDecoder;

type TestResult = Result<(), Box<dyn Error>>;

const SR: u32 = 44_100;

/// Deterministic LCG PRNG for reproducible white-noise percussion fixtures (zero external rng).
struct Lcg(u64);

impl Lcg {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let top = (self.0 >> 33) as f64;
        (top / ((1_u64 << 31) as f64)) * 2.0 - 1.0
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn make_exact_grid(
    bpm: f64,
    total_beats: usize,
    offset_sec: f64,
) -> Result<BeatGrid, Box<dyn Error>> {
    let bpm_x100 = (bpm * 100.0).round() as u16;
    let period_us = 60_000_000.0 / bpm;
    let offset_us = offset_sec * 1_000_000.0;
    let mut entries = Vec::with_capacity(total_beats);
    for i in 0..total_beats {
        let ts_us = (offset_us + (i as f64) * period_us).round() as u64;
        let beat_num = ((i % 4) + 1) as u16;
        entries.push(BeatEntry::from_timestamp_us(beat_num, bpm_x100, ts_us)?);
    }
    Ok(BeatGrid::new(BeatAnalysisMode::Normal, entries)?)
}

fn add_kick(buf: &mut [f32], start: usize, amp: f64) {
    let hit_len = (SR as usize / 8).min(buf.len().saturating_sub(start));
    for k in 0..hit_len {
        #[allow(clippy::cast_precision_loss)]
        let t = (k as f64) / f64::from(SR);
        let env = (-t * 28.0).exp();
        let freq = 48.0 + 115.0 * (-t * 48.0).exp();
        #[allow(clippy::cast_possible_truncation)]
        {
            buf[start + k] = (buf[start + k] + (amp * env * (2.0 * PI * freq * t).sin()) as f32)
                .clamp(-1.0, 1.0);
        }
    }
}

fn add_hihat(buf: &mut [f32], start: usize, amp: f64, rng: &mut Lcg) {
    let hit_len = (SR as usize / 30).min(buf.len().saturating_sub(start));
    let mut prev = 0.0_f64;
    for k in 0..hit_len {
        #[allow(clippy::cast_precision_loss)]
        let t = (k as f64) / f64::from(SR);
        let env = (-t * 95.0).exp();
        // Simple 1st-order high-pass noise emphasizes 3.5..11 kHz hi-hat energy cleanly.
        let white = rng.next_f64();
        let hp = white - 0.85 * prev;
        prev = white;
        #[allow(clippy::cast_possible_truncation)]
        {
            buf[start + k] = (buf[start + k] + (amp * env * hp) as f32).clamp(-1.0, 1.0);
        }
    }
}

fn run_mir_with_exact_grid(
    pcm: &[f32],
    grid: &BeatGrid,
) -> Result<opendj_analyzer::MirAndPhraseOutput, Box<dyn Error>> {
    let mut loud = LoudnessAnalyzer::new(SR, -14.0, Some(pcm.len() as u64));
    let mut stft = StreamingStft::with_defaults(SR, 100, Some(pcm.len() as u64));
    for chunk in pcm.chunks(opendj_decode::DECODED_CHUNK_FRAMES) {
        loud.process_chunk(chunk, chunk);
        stft.process_chunk(chunk, chunk);
    }
    let (loudness, curves) = loud.finish_with_curves();
    let (mel, key_estimate, extras) = stft.finish_with_extras();
    #[allow(clippy::cast_precision_loss)]
    let duration_sec = (pcm.len() as f64) / f64::from(SR);
    let vocal = DspVocalFallback.detect_vocals(&VocalInferenceInput {
        mel_128: &mel,
        yamnet_mel_64: None,
        band_frames: &extras.band_frames,
        tonal_10fps: &extras.tonal_10fps,
        extras_fps: extras.extras_fps,
        duration_sec,
    })?;
    let out = extract_mir_and_phrases(&MirExtractionInput {
        beat_grid: grid,
        mel: &mel,
        key_estimate: key_estimate.as_ref(),
        loudness: &loudness,
        loudness_curves: &curves,
        stft_extras: &extras,
        vocal: &vocal,
        segmenter: &FourOnTheFloorSegmenter,
        phrase_config: &PhraseSegmenterConfig::default(),
    })?;
    Ok(out)
}

#[test]
fn formant_1800hz_detected_by_mel_mid_density_despite_pwv7_blind_spot() -> TestResult {
    // 1.8 kHz sits squarely inside PWV7's blind spot (PWV7 Mid = 250..1200 Hz, High = 3000..9000 Hz)
    // while Pass-1 128-Mel mid_density covers 300..3500 Hz!
    let duration_sec = 8.0;
    let beat_period = 60.0 / 128.0;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (f64::from(SR) * duration_sec).round() as usize;
    let mut pcm = vec![0.0_f32; n];
    for (i, sample) in pcm.iter_mut().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let t = (i as f64) / f64::from(SR);
        #[allow(clippy::cast_possible_truncation)]
        {
            *sample = (0.38 * (2.0 * PI * 1_800.0 * t).sin()) as f32;
        }
    }
    // Layer a realistic 128 BPM 4-on-the-floor kick underneath so PWV7 Low is strong while PWV7
    // Mid stays near-zero at 1.8 kHz!
    let mut beat_idx = 0_usize;
    loop {
        #[allow(clippy::cast_precision_loss)]
        let t_b = 0.05 + (beat_idx as f64) * beat_period;
        if t_b >= duration_sec {
            break;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let start = (t_b * f64::from(SR)).round() as usize;
        add_kick(&mut pcm, start, 0.55);
        beat_idx += 1;
    }

    let mut dec = MemoryPcmDecoder::new(SR, pcm.clone(), pcm)?;
    let bundle = analyze_decoder(&mut dec, &AnalysisConfig::default())?;

    // Check PWV7 Mid is heavily attenuated in its 1.2-3.0 kHz blind spot while PWV7 Low is active.
    let pwv7 = &bundle.waveforms.pwv7;
    assert_ne!(*pwv7, Vec::<[u8; 3]>::new());
    let mid_slice = &pwv7[pwv7.len() / 4..(3 * pwv7.len()) / 4];
    #[allow(clippy::cast_precision_loss)]
    let mean_pwv7_mid: f64 =
        mid_slice.iter().map(|c| f64::from(c[1])).sum::<f64>() / (mid_slice.len().max(1) as f64);
    assert!(
        mean_pwv7_mid <= 25.0,
        "expected PWV7 Mid to be heavily blind at 1.8 kHz, got mean={mean_pwv7_mid:.2}"
    );

    // Check Pass-1 128-Mel mid_density and BeatFeatureFrame.mid_vocal catch it loudly (> 40)!
    let mir = bundle.mir_features.as_ref().ok_or("missing mir_features")?;
    assert!(
        mir.mid_density > 40,
        "expected mid_density > 40 for 1.8 kHz formant vocal band, got {}",
        mir.mid_density
    );
    let blob = mir
        .beat_features_blob
        .as_deref()
        .ok_or("missing beat_features_blob")?;
    let frames = unpack_beat_features(blob)?;
    assert_ne!(frames.as_slice(), []);
    #[allow(clippy::cast_precision_loss)]
    let mean_mid_vocal: f64 =
        frames.iter().map(|f| f64::from(f.mid_vocal)).sum::<f64>() / (frames.len() as f64);
    assert!(
        mean_mid_vocal > 120.0,
        "expected BeatFeatureFrame.mid_vocal > 120 for 1.8 kHz formant, got {mean_mid_vocal:.1}"
    );
    Ok(())
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn straight_vs_swung_hihats_and_kick_offbeat_bass() -> TestResult {
    let bpm = 128.0_f64;
    let beat_period = 60.0 / bpm;
    let total_beats = 64_usize;
    let duration_sec = (total_beats as f64) * beat_period + 0.5;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (f64::from(SR) * duration_sec).round() as usize;
    let grid = make_exact_grid(bpm, total_beats, 0.05)?;

    let build_groove = |swing_ratio: f64,
                        with_offbeat_bass: bool,
                        sixteenth_mode: bool|
     -> Vec<f32> {
        let mut pcm = vec![0.0_f32; n];
        let mut rng = Lcg::new(0x1234_5678_9ABC_DEF0);
        for b in 0..total_beats {
            let t_beat = 0.05 + (b as f64) * beat_period;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let start = (t_beat * f64::from(SR)).round() as usize;
            add_kick(&mut pcm, start, 0.60);

            if sixteenth_mode {
                let phases = [0.0, 0.5 * swing_ratio, 0.5, 0.5 + 0.5 * swing_ratio];
                for &ph in &phases {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let h_start = ((t_beat + ph * beat_period) * f64::from(SR)).round() as usize;
                    add_hihat(&mut pcm, h_start, 0.35, &mut rng);
                }
            } else {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let h_start =
                    ((t_beat + swing_ratio * beat_period) * f64::from(SR)).round() as usize;
                add_hihat(&mut pcm, h_start, 0.40, &mut rng);
            }

            if with_offbeat_bass {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let off_start = ((t_beat + 0.50 * beat_period) * f64::from(SR)).round() as usize;
                let bass_len = ((0.30 * beat_period) * f64::from(SR)).round() as usize;
                let end = (off_start + bass_len).min(pcm.len());
                for k in 0..(end.saturating_sub(off_start)) {
                    #[allow(clippy::cast_precision_loss)]
                    let t = (k as f64) / f64::from(SR);
                    let env = (-t * 10.0).exp();
                    let s = 0.55 * env * (2.0 * PI * 92.5 * t).sin();
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        pcm[off_start + k] = (pcm[off_start + k] + s as f32).clamp(-1.0, 1.0);
                    }
                }
            }
        }
        pcm
    };

    // 1. Straight 8th hi-hats (no offbeat bass) vs 62%-swung 8th hi-hats (+ offbeat bass).
    let straight_8 = build_groove(0.50, false, false);
    let swung_8 = build_groove(0.62, true, false);
    let straight_16 = build_groove(0.50, false, true);
    let swung_16 = build_groove(0.62, false, true);

    let straight_8_out = run_mir_with_exact_grid(&straight_8, &grid)?;
    let swung_8_out = run_mir_with_exact_grid(&swung_8, &grid)?;
    let straight_16_out = run_mir_with_exact_grid(&straight_16, &grid)?;
    let swung_16_out = run_mir_with_exact_grid(&swung_16, &grid)?;

    assert!(
        straight_8_out.mir_features.groove_swing_x1000.abs_diff(500) <= 20,
        "straight 8th swing expected 500 ± 20, got {}",
        straight_8_out.mir_features.groove_swing_x1000
    );
    assert!(
        swung_8_out.mir_features.groove_swing_x1000.abs_diff(620) <= 20,
        "swung 8th swing expected 620 ± 20, got {}",
        swung_8_out.mir_features.groove_swing_x1000
    );
    assert!(
        straight_16_out
            .mir_features
            .groove_swing_x1000
            .abs_diff(500)
            <= 20,
        "straight 16th swing expected 500 ± 20, got {}",
        straight_16_out.mir_features.groove_swing_x1000
    );
    assert!(
        swung_16_out.mir_features.groove_swing_x1000.abs_diff(620) <= 20,
        "swung 16th swing expected 620 ± 20, got {}",
        swung_16_out.mir_features.groove_swing_x1000
    );

    // Punchy 4-on-the-floor kick & offbeat bassline separation.
    assert!(
        straight_8_out.mir_features.kick_strength >= 60,
        "expected strong 4-on-the-floor kick_strength >= 60, got {}",
        straight_8_out.mir_features.kick_strength
    );
    assert!(
        swung_8_out.mir_features.offbeat_bass_ratio
            > straight_8_out.mir_features.offbeat_bass_ratio + 20,
        "expected offbeat bass ratio to jump cleanly (with={}, without={})",
        swung_8_out.mir_features.offbeat_bass_ratio,
        straight_8_out.mir_features.offbeat_bass_ratio
    );
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn atonal_noise_drum_intro_vs_tonal_chord_intro_and_breakdown_depth() -> TestResult {
    let bpm = 128.0_f64;
    let beat_period = 60.0 / bpm;
    // 64-bar track: 16B intro -> 16B drop -> 16B -8dB breakdown -> 16B drop.
    let total_bars = 64_usize;
    let total_beats = total_bars * 4;
    let duration_sec = (total_beats as f64) * beat_period + 0.2;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (f64::from(SR) * duration_sec).round() as usize;
    let grid = make_exact_grid(bpm, total_beats, 0.02)?;

    let build_track = |tonal_intro: bool| -> Vec<f32> {
        let mut pcm = vec![0.0_f32; n];
        let mut rng = Lcg::new(0xCAFE_BABE_1234_5678);
        let amp_bd = 10.0_f64.powf(-8.0 / 20.0); // exactly -8 dB below drop!

        for bar in 0..total_bars {
            let is_intro = bar < 16;
            let is_breakdown = (32..48).contains(&bar);
            let is_drop = (16..32).contains(&bar) || (48..64).contains(&bar);

            let bar_start_sec = 0.02 + ((bar * 4) as f64) * beat_period;
            let bar_end_sec = 0.02 + (((bar + 1) * 4) as f64) * beat_period;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let s0 = (bar_start_sec * f64::from(SR)).round() as usize;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let s1 = ((bar_end_sec * f64::from(SR)).round() as usize).min(n);

            for (i, sample) in pcm[s0..s1].iter_mut().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let t = ((s0 + i) as f64) / f64::from(SR);
                let val = if is_intro {
                    if tonal_intro {
                        // Sustained A minor triad chord pad (A3, C4, E4 + 2nd harmonic)
                        0.16 * ((2.0 * PI * 220.0 * t).sin()
                            + (2.0 * PI * 261.625_6 * t).sin()
                            + (2.0 * PI * 329.627_6 * t).sin()
                            + 0.35 * (2.0 * PI * 440.0 * t).sin())
                    } else {
                        // Broadband white-noise shaker / atonal drum bed
                        0.18 * rng.next_f64()
                    }
                } else if is_drop {
                    // Full-energy drop chord + sub bass
                    0.26 * ((2.0 * PI * 55.0 * t).sin()
                        + (2.0 * PI * 220.0 * t).sin()
                        + (2.0 * PI * 261.625_6 * t).sin()
                        + (2.0 * PI * 329.627_6 * t).sin())
                } else if is_breakdown {
                    // -8 dB quiet ambient pad with no sub/kick
                    0.26 * amp_bd
                        * 1.15
                        * ((2.0 * PI * 220.0 * t).sin()
                            + (2.0 * PI * 261.625_6 * t).sin()
                            + (2.0 * PI * 329.627_6 * t).sin())
                } else {
                    0.0
                };
                #[allow(clippy::cast_possible_truncation)]
                {
                    *sample = val.clamp(-0.98, 0.98) as f32;
                }
            }

            if is_drop {
                for beat_in_bar in 0..4 {
                    let t_b = bar_start_sec + f64::from(beat_in_bar) * beat_period;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let b_start = (t_b * f64::from(SR)).round() as usize;
                    add_kick(&mut pcm, b_start, 0.45);
                }
            } else if is_intro && !tonal_intro {
                // Sparse percussive hats on atonal drum intro
                for beat_in_bar in 0..4 {
                    let t_b = bar_start_sec + (f64::from(beat_in_bar) + 0.5) * beat_period;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let h_start = (t_b * f64::from(SR)).round() as usize;
                    add_hihat(&mut pcm, h_start, 0.30, &mut rng);
                }
            }
        }
        pcm
    };

    let atonal_pcm = build_track(false);
    let tonal_pcm = build_track(true);

    let drum_intro_out = run_mir_with_exact_grid(&atonal_pcm, &grid)?;
    let chord_intro_out = run_mir_with_exact_grid(&tonal_pcm, &grid)?;

    assert!(
        drum_intro_out.mir_features.intro_mix_bars >= 8,
        "expected mix-in intro bars >= 8 on atonal drum intro, got {}",
        drum_intro_out.mir_features.intro_mix_bars
    );
    assert!(
        drum_intro_out.mir_features.intro_atonal,
        "expected broadband noise drum intro to have intro_atonal == true (phrase0 tonal={})",
        drum_intro_out.phrases[0].tonal_strength_x1000
    );
    assert!(
        drum_intro_out.phrases[0].tonal_strength_x1000 < ATONAL_TONAL_STRENGTH_THRESHOLD_X1000,
        "expected phrase0 tonal < {ATONAL_TONAL_STRENGTH_THRESHOLD_X1000}, got {}",
        drum_intro_out.phrases[0].tonal_strength_x1000
    );

    assert!(
        chord_intro_out.mir_features.intro_mix_bars >= 8,
        "expected mix-in intro bars >= 8 on tonal chord intro, got {}",
        chord_intro_out.mir_features.intro_mix_bars
    );
    assert!(
        !chord_intro_out.mir_features.intro_atonal,
        "expected sustained chord intro to have intro_atonal == false (phrase0 tonal={})",
        chord_intro_out.phrases[0].tonal_strength_x1000
    );

    // Verify 16-bar -8 dB breakdown depth within ±150 of 800 (8.00 dB).
    let depth = chord_intro_out.mir_features.breakdown_depth_db_x100;
    assert!(
        (depth - 800).abs() <= 150,
        "expected breakdown_depth_db_x100 within 800 ± 150, got {depth}"
    );
    Ok(())
}
