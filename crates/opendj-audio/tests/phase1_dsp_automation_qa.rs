//! Objective Phase 1 QA suite for `crates/opendj-audio`:
//! 1. `PhaseVocoderTimeStretcher`: WOLA unity COLA, sine & chord pitch accuracy (`< 0.5 Hz`,
//!    SNR `> 40 dB`, forward/reverse, 44.1/48 kHz), 909-kick transient alignment (`<= 32 samples`),
//!    pre-ringing (`< -20 dB`), crest factor strictly better than `WsolaTimeStretcher`, hot-cue
//!    zero-bleed priming, stereo coherence (`r_LR > 0.9999`, crosstalk `< -80 dB`, 90° IPD `< 2°`),
//!    and dual-deck CPU budget (`< 1.5 ms` CI guard / Apple Silicon µs report).
//! 2. `BipolarDjFilter`: ZDF-SVF LPF/HPF response, bit-exact bypass, clickless `-1 -> +1` sweeps,
//!    Q resonance, denormal flush, channel strip ordering, and `MasterMonitorDuckDb`.
//! 3. Quantized Automation Engine: `resolve_trigger_frame` (`30 ms` default), perceptual-dB EQ
//!    kill/fade-in, `EqualPower` paired fader crossfades, `SyncPhaseAndBpm` + `bpm_glide` micro-PLL
//!    (`< 0.5 ms` phase lock), `HalveLoop`/`DoubleLoop` actions, manual per-param Take Over,
//!    32-slot RT undo stack, 2 RT named bookmarks, and `VOICE_DUCK_GROUP_ID` exemption.
//! 4. Canonical `280 B` `ODJT` V2 telemetry byte-offset round-trip (plus `152 B` V1 compatibility)
//!    and `MasterLoopbackReader` + `AuxMonitorWriter` + `FlushAuxMonitor` (5 ms fade-in/out).

use std::error::Error;
use std::f32::consts::TAU as TAU_F32;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;
use std::time::Instant;

use opendj_audio::{
    AutoCueMode, AutomatableParam, BipolarDjFilter, DEFAULT_FILTER_RESONANCE_Q,
    DEFAULT_TRIGGER_MIN_LEAD_MS, DENORMAL_FLUSH, DeckChannelStrip, DeckId, DeckTrackData,
    DeckTrackOptions, EngineConfig, MasterMixer, ODJT_VERSION, PV_FFT_SIZE_HIGH_SR,
    PV_FFT_SIZE_STANDARD, PV_HOP_SIZE_HIGH_SR, PV_HOP_SIZE_STANDARD, PhaseVocoderTimeStretcher,
    RampCurve, RampDuration, ScheduledAction, TELEMETRY_BINARY_FRAME_BYTES,
    TELEMETRY_BINARY_FRAME_V2_BYTES, TELEMETRY_FRAME_BYTES, TELEMETRY_MAGIC,
    TELEMETRY_V1_FRAME_BYTES, TELEMETRY_V2_DECK_BYTES, TELEMETRY_V2_HEADER_BYTES,
    TELEMETRY_VERSION_V2, TriggerWhen, UNDO_STACK_CAPACITY, UndoPlayheadMode, VOICE_DUCK_GROUP_ID,
    WsolaTimeStretcher, create_engine, flush_denormal, perceptual_eq_db_to_linear,
    resolve_trigger_frame,
};
use opendj_core::{BeatAnalysisMode, BeatEntry, BeatGrid, LoopFraction, TrackId};
use opendj_decode::{DecodedTrackPcm, MemoryPcmDecoder, decode_all_from_decoder};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

fn build_pcm(
    sr: u32,
    left: Vec<f32>,
    right: Vec<f32>,
) -> Result<Arc<DecodedTrackPcm>, Box<dyn Error>> {
    let mut dec = MemoryPcmDecoder::new(sr, left, right)?;
    Ok(Arc::new(decode_all_from_decoder(&mut dec)?))
}

fn make_const_beatgrid(
    bpm_x100: u16,
    first_ms: u32,
    count: usize,
) -> Result<BeatGrid, Box<dyn Error>> {
    let bpm = f64::from(bpm_x100) / 100.0;
    let beat_us = 60_000_000.0 / bpm;
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let ts_us = (f64::from(first_ms) * 1_000.0 + (i as f64) * beat_us).round() as u64;
        let beat_num = u16::try_from((i % 4) + 1).unwrap_or(1);
        entries.push(BeatEntry::from_timestamp_us(beat_num, bpm_x100, ts_us)?);
    }
    Ok(BeatGrid::new(BeatAnalysisMode::Normal, entries)?)
}

fn make_track_with_grid(
    sr: u32,
    frames: usize,
    freq_hz: f64,
    bpm_x100: u16,
    beats: usize,
) -> Result<Arc<DeckTrackData>, Box<dyn Error>> {
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    let sr_f = f64::from(sr);
    for i in 0..frames {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let s = (TAU * freq_hz * (i as f64) / sr_f).sin() as f32 * 0.4;
        left.push(s);
        right.push(s);
    }
    let pcm = build_pcm(sr, left, right)?;
    let grid = make_const_beatgrid(bpm_x100, 0, beats)?;
    Ok(Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm,
        DeckTrackOptions {
            beat_grid: Some(grid),
            original_bpm_x100: Some(bpm_x100),
            auto_cue_mode: AutoCueMode::Off,
            ..DeckTrackOptions::default()
        },
    )))
}

/// Computes Hann-windowed FFT power spectrum and evaluates exact parabolic-interpolated peak
/// frequencies and harmonic SNR (in dB) around `expected_freqs`.
fn analyze_tones_fft(signal: &[f32], sr: u32, expected_freqs: &[f64]) -> (Vec<f64>, f64) {
    let n = 16_384_usize
        .min(signal.len().next_power_of_two() / 2)
        .max(2_048);
    let offset = signal.len().saturating_sub(n) / 2;
    let slice = &signal[offset..offset + n];

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    let mut buf: Vec<Complex<f64>> = Vec::with_capacity(n);
    #[allow(clippy::cast_precision_loss)]
    let n_f = n as f64;
    for (k, &s) in slice.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let w = 0.5 * (1.0 - (TAU * (k as f64) / n_f).cos());
        buf.push(Complex::new(f64::from(s) * w, 0.0));
    }
    fft.process(&mut buf);

    let bins = n / 2 + 1;
    let mag_sq: Vec<f64> = buf[..bins].iter().map(Complex::norm_sqr).collect();
    let hz_per_bin = f64::from(sr) / n_f;

    let mut is_signal_bin = vec![false; bins];
    let mut measured_freqs = Vec::with_capacity(expected_freqs.len());

    for &target_hz in expected_freqs {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let center_bin = (target_hz / hz_per_bin).round() as usize;
        let lo = center_bin.saturating_sub(6).max(1);
        let hi = (center_bin + 6).min(bins - 2);

        let mut peak_bin = lo;
        let mut peak_val = -1.0_f64;
        for (b, &p) in mag_sq.iter().enumerate().take(hi + 1).skip(lo) {
            if p > peak_val {
                peak_val = p;
                peak_bin = b;
            }
        }

        // Parabolic log-magnitude interpolation for sub-0.05 Hz frequency estimation.
        let alpha = mag_sq[peak_bin - 1].max(1e-30).ln();
        let beta = mag_sq[peak_bin].max(1e-30).ln();
        let gamma = mag_sq[peak_bin + 1].max(1e-30).ln();
        let denom = alpha - 2.0 * beta + gamma;
        let delta = if denom.abs() > 1e-12 {
            (0.5 * (alpha - gamma) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        #[allow(clippy::cast_precision_loss)]
        let est_hz = ((peak_bin as f64) + delta) * hz_per_bin;
        measured_freqs.push(est_hz);

        // Hann main-lobe spans ±4 bins around the true spectral peak.
        let mask_lo = peak_bin.saturating_sub(4).max(1);
        let mask_hi = (peak_bin + 4).min(bins - 1);
        for flag in &mut is_signal_bin[mask_lo..=mask_hi] {
            *flag = true;
        }
    }

    let mut sig_power = 0.0_f64;
    let mut noise_power = 0.0_f64;
    for (b, &p) in mag_sq.iter().enumerate().skip(1) {
        if is_signal_bin[b] {
            sig_power += p;
        } else {
            noise_power += p;
        }
    }
    let snr_db = 10.0 * (sig_power.max(1e-30) / noise_power.max(1e-30)).log10();
    (measured_freqs, snr_db)
}

/// Synthesizes a 128 BPM 909 kick (150 -> 48 Hz exponential sweep + 2 ms 3 kHz click) plus
/// offbeat hi-hat bursts, returning `(left, right, kick_onset_frames)`.
fn synthesize_909_kick_and_hat(sr: u32, duration_sec: f64) -> (Vec<f32>, Vec<f32>, Vec<usize>) {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let total = (f64::from(sr) * duration_sec).round() as usize;
    let mut left = vec![0.0_f32; total];
    let mut right = vec![0.0_f32; total];
    let sr_f = f64::from(sr);
    let beat_frames = (60.0 / 128.0) * sr_f;

    let mut onsets = Vec::new();
    let mut beat_idx = 0_usize;
    loop {
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let onset = (0.15 * sr_f + (beat_idx as f64) * beat_frames).round() as usize;
        if onset + (sr as usize / 3) >= total {
            break;
        }
        onsets.push(onset);

        // 909 kick body (220 ms): instantaneous frequency sweeps 150 Hz -> 48 Hz + 2 ms 3 kHz click.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let kick_len = (0.22 * sr_f) as usize;
        let mut phase = 0.0_f64;
        for n in 0..kick_len {
            #[allow(clippy::cast_precision_loss)]
            let t = (n as f64) / sr_f;
            let f_inst = 48.0 + (150.0 - 48.0) * (-t / 0.028).exp();
            phase += TAU * f_inst / sr_f;
            let body_env = (-t / 0.085).exp();
            let click = if t < 0.002 {
                (TAU * 3_000.0 * t).sin() * (1.0 - t / 0.002) * 0.45
            } else {
                0.0
            };
            #[allow(clippy::cast_possible_truncation)]
            let sample = ((phase.sin() * body_env * 0.85) + click) as f32;
            left[onset + n] += sample;
            right[onset + n] += sample;
        }

        // Offbeat hi-hat (+0.5 beat, 25 ms metallic multi-partial burst).
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let hat_onset = onset + (beat_frames * 0.5).round() as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let hat_len = (0.025 * sr_f) as usize;
        if hat_onset + hat_len < total {
            for n in 0..hat_len {
                #[allow(clippy::cast_precision_loss)]
                let t = (n as f64) / sr_f;
                let env = (-t / 0.006).exp();
                let metal = (TAU * 6_350.0 * t).sin()
                    + (TAU * 7_820.0 * t).sin()
                    + (TAU * 9_410.0 * t).sin()
                    + (TAU * 11_200.0 * t).sin();
                #[allow(clippy::cast_possible_truncation)]
                let hat = (metal * 0.08 * env) as f32;
                left[hat_onset + n] += hat;
                right[hat_onset + n] += hat;
            }
        }
        beat_idx += 1;
    }

    (left, right, onsets)
}

#[test]
fn phase_vocoder_wola_exact_unity_cola_and_sr_sizing() {
    let pv_std = PhaseVocoderTimeStretcher::new(44_100);
    assert_eq!(pv_std.fft_size(), PV_FFT_SIZE_STANDARD);
    assert_eq!(pv_std.hop_size(), PV_HOP_SIZE_STANDARD);

    let pv_hi = PhaseVocoderTimeStretcher::new(96_000);
    assert_eq!(pv_hi.fft_size(), PV_FFT_SIZE_HIGH_SR);
    assert_eq!(pv_hi.hop_size(), PV_HOP_SIZE_HIGH_SR);

    assert!(format!("{pv_std:?}").contains("PhaseVocoderTimeStretcher"));

    for pv in [&pv_std, &pv_hi] {
        let n = pv.fft_size();
        let hop = pv.hop_size();
        let wa = pv.analysis_window();
        let ws = pv.synthesis_window();
        #[allow(clippy::cast_precision_loss)]
        let n_f = n as f32;
        for k in 0..hop {
            let mut cola = 0.0_f32;
            for m in 0..4 {
                let idx = k + m * hop;
                cola += wa[idx] * ws[idx] * n_f;
            }
            assert!(
                (cola - 1.0).abs() < 1e-6,
                "WOLA COLA error at k={k}, N={n}: {cola}"
            );
        }
    }
}

#[test]
fn phase_vocoder_sine_and_chord_pitch_accuracy_and_snr() {
    let ratios = [0.75_f64, 0.94, 1.00, 1.06, 1.16, 1.50];
    let cases: &[(&str, &[f64])] = &[
        ("sine_110", &[110.0]),
        ("sine_440", &[440.0]),
        ("chord_220_330_440", &[220.0, 330.0, 440.0]),
    ];

    for &sr in &[44_100_u32, 48_000_u32] {
        let sr_f = f64::from(sr);
        let len = (sr as usize) * 4;
        let render_frames = (sr as usize) * 3 / 4; // 0.75 s

        for &(label, freqs) in cases {
            let mut pcm = Vec::with_capacity(len);
            #[allow(clippy::cast_precision_loss)]
            let amp = 0.7 / (freqs.len() as f64);
            for i in 0..len {
                #[allow(clippy::cast_precision_loss)]
                let t = (i as f64) / sr_f;
                let mut sum = 0.0_f64;
                for &f in freqs {
                    sum += (TAU * f * t).sin() * amp;
                }
                #[allow(clippy::cast_possible_truncation)]
                pcm.push(sum as f32);
            }

            for &ratio in &ratios {
                for &reverse in &[false, true] {
                    // Skip redundant reverse sweep on 48 kHz chord to keep debug runtime snappy
                    // while covering forward+reverse across all ratios on sines and 44.1 kHz chord.
                    if sr == 48_000 && reverse && freqs.len() > 1 {
                        continue;
                    }
                    let mut pv = PhaseVocoderTimeStretcher::new(sr);
                    #[allow(clippy::cast_precision_loss)]
                    let mut pos = if reverse {
                        (len - 4_096) as f64
                    } else {
                        4_096.0
                    };
                    let step = if reverse { -ratio } else { ratio };
                    let mut out = Vec::with_capacity(render_frames);
                    for _ in 0..render_frames {
                        let (l, _r) = pv.next_frame(&pcm, &pcm, pos, 1.0, ratio, reverse, None);
                        out.push(l);
                        pos += step;
                    }

                    // Measure middle steady region after initial 4-frame priming settle.
                    let steady = &out[4_096..];
                    let (measured, snr_db) = analyze_tones_fft(steady, sr, freqs);
                    for (&expected, &got) in freqs.iter().zip(measured.iter()) {
                        let err_hz = (got - expected).abs();
                        assert!(
                            err_hz < 0.5,
                            "{label} @ sr={sr}, ratio={ratio}, rev={reverse}: expected {expected} Hz, got {got:.3} Hz (err={err_hz:.3} Hz)"
                        );
                    }
                    assert!(
                        snr_db > 40.0,
                        "{label} @ sr={sr}, ratio={ratio}, rev={reverse}: SNR={snr_db:.2} dB (expected > 40 dB)"
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
#[test]
fn phase_vocoder_909_kick_transient_alignment_and_crest_factor_vs_wsola() {
    let sr = 44_100_u32;
    let (left, right, onsets) = synthesize_909_kick_and_hat(sr, 8.5);
    assert!(onsets.len() >= 16);

    for &ratio in &[1.06_f64, 0.94_f64] {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let render_frames = ((7.8 * f64::from(sr)) / ratio) as usize;

        let mut pv = PhaseVocoderTimeStretcher::new(sr);
        let mut wsola = WsolaTimeStretcher::new();
        let mut pv_out = Vec::with_capacity(render_frames);
        let mut wsola_out = Vec::with_capacity(render_frames);

        let mut pos = 0.0_f64;
        for _ in 0..render_frames {
            let (pl, _) = pv.next_frame(&left, &right, pos, 1.0, ratio, false, None);
            let (wl, _) = wsola.next_frame(&left, &right, pos, 1.0, false, None);
            pv_out.push(pl);
            wsola_out.push(wl);
            pos += ratio;
        }

        let mut max_pv_lag = 0_usize;
        let mut max_wsola_lag = 0_usize;
        let mut orig_crest_sum = 0.0_f64;
        let mut pv_crest_sum = 0.0_f64;
        let mut min_pv_crest = f64::INFINITY;
        let mut min_wsola_crest = f64::INFINITY;
        let mut wsola_crest_sum = 0.0_f64;
        let mut max_prering_db = f64::NEG_INFINITY;
        let mut measured_kicks = 0_usize;

        for &onset in &onsets[1..onsets.len() - 1] {
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let expected_out = ((onset as f64) / ratio).round() as usize;
            let crest_half_win = (sr as usize * 15) / 1_000;
            let prering_win = (sr as usize * 10) / 1_000;
            let guard_1ms = (sr as usize) / 1_000;
            if expected_out < crest_half_win + prering_win
                || expected_out + crest_half_win >= render_frames
            {
                continue;
            }

            let detect_onset = |buf: &[f32]| -> usize {
                let local = &buf[expected_out - prering_win..expected_out + prering_win];
                let local_peak = local.iter().fold(0.0_f32, |acc, &x| acc.max(x.abs()));
                let thresh = local_peak * 0.25;
                let rel = local
                    .iter()
                    .position(|&x| x.abs() >= thresh)
                    .unwrap_or(prering_win);
                expected_out - prering_win + rel
            };
            let pv_det = detect_onset(&pv_out);
            let wsola_det = detect_onset(&wsola_out);
            max_pv_lag = max_pv_lag.max(pv_det.abs_diff(expected_out));
            max_wsola_lag = max_wsola_lag.max(wsola_det.abs_diff(expected_out));

            let pre_energy: f64 = pv_out[expected_out - prering_win..expected_out - guard_1ms]
                .iter()
                .map(|&s| f64::from(s) * f64::from(s))
                .sum();
            let post_energy: f64 = pv_out[expected_out..expected_out + prering_win]
                .iter()
                .map(|&s| f64::from(s) * f64::from(s))
                .sum();
            let prering_db = 10.0 * (pre_energy.max(1e-20) / post_energy.max(1e-20)).log10();
            max_prering_db = max_prering_db.max(prering_db);

            let crest = |buf: &[f32], center: usize| -> f64 {
                let seg = &buf[center - crest_half_win..center + crest_half_win];
                let pk = seg
                    .iter()
                    .fold(0.0_f64, |acc, &x| acc.max(f64::from(x.abs())));
                #[allow(clippy::cast_precision_loss)]
                let rms = (seg
                    .iter()
                    .map(|&x| f64::from(x) * f64::from(x))
                    .sum::<f64>()
                    / (seg.len() as f64))
                    .sqrt();
                if rms > 1e-9 { pk / rms } else { 0.0 }
            };
            let oc = crest(&left, onset);
            let pc = crest(&pv_out, pv_det);
            let wc = crest(&wsola_out, wsola_det);
            orig_crest_sum += oc;
            pv_crest_sum += pc;
            wsola_crest_sum += wc;
            min_pv_crest = min_pv_crest.min(pc);
            min_wsola_crest = min_wsola_crest.min(wc);
            measured_kicks += 1;
        }

        assert!(measured_kicks >= 12);
        #[allow(clippy::cast_precision_loss)]
        let orig_crest_avg = orig_crest_sum / (measured_kicks as f64);
        #[allow(clippy::cast_precision_loss)]
        let pv_crest_avg = pv_crest_sum / (measured_kicks as f64);
        #[allow(clippy::cast_precision_loss)]
        let wsola_crest_avg = wsola_crest_sum / (measured_kicks as f64);

        eprintln!(
            "[909 QA @ {ratio}x] iso: pv_lag={max_pv_lag} vs wsola_lag={max_wsola_lag}, prering={max_prering_db:.1} dB, pv_crest={pv_crest_avg:.3} (min={min_pv_crest:.3}) vs wsola={wsola_crest_avg:.3} (min={min_wsola_crest:.3}), orig={orig_crest_avg:.3}"
        );

        assert!(
            max_pv_lag <= 32,
            "909 kick beat-alignment lag at {ratio}x was {max_pv_lag} samples (expected <= 32)"
        );
        assert!(
            max_pv_lag < max_wsola_lag,
            "expected PhaseVocoder alignment lag ({max_pv_lag}) < WSOLA ({max_wsola_lag}) at {ratio}x"
        );
        assert!(
            max_prering_db < -20.0,
            "909 kick pre-ringing at {ratio}x was {max_prering_db:.1} dB (expected < -20 dB)"
        );
        assert!(
            pv_crest_avg > wsola_crest_avg,
            "expected PhaseVocoder mean 909-kick crest factor ({pv_crest_avg:.3}) > WSOLA ({wsola_crest_avg:.3}) at {ratio}x"
        );
        assert!(
            min_pv_crest > min_wsola_crest,
            "expected PhaseVocoder worst-case 909-kick crest factor ({min_pv_crest:.3}) > WSOLA ({min_wsola_crest:.3}) at {ratio}x (no double-hit ghost peaks)"
        );
    }

    // Hot-cue zero-pre-bleed priming check: loud noise before cue frame 22_050, silence after.
    let cue_frame = 22_050_usize;
    let mut pre_noise = vec![0.0_f32; 44_100];
    for (i, dst) in pre_noise.iter_mut().enumerate().take(cue_frame) {
        #[allow(clippy::cast_precision_loss)]
        {
            *dst = (TAU_F32 * 1_000.0 * (i as f32) / 44_100.0).sin() * 0.9;
        }
    }
    let mut pv = PhaseVocoderTimeStretcher::new(sr);
    #[allow(clippy::cast_precision_loss)]
    let mut pos = cue_frame as f64;
    let mut max_bleed = 0.0_f32;
    for _ in 0..2_048 {
        let (l, r) = pv.next_frame(&pre_noise, &pre_noise, pos, 1.0, 0.85, false, None);
        max_bleed = max_bleed.max(l.abs()).max(r.abs());
        pos += 0.85;
    }
    assert!(
        max_bleed < 1e-4,
        "hot-cue startup priming leaked pre-cue audio: peak={max_bleed}"
    );
}

#[allow(clippy::too_many_lines)]
#[test]
fn phase_vocoder_stereo_coherence_crosstalk_and_quadrature_ipd() {
    let sr = 44_100_u32;
    let sr_f = f64::from(sr);
    let len = (sr as usize) * 3;
    let render_frames = sr as usize;

    // 1. Center 60 Hz sub + 909 kick (L == R): Pearson r > 0.9999 and max |L - R| < 1e-5.
    let (mut sub_l, mut sub_r, _) = synthesize_909_kick_and_hat(sr, 3.0);
    for i in 0..sub_l.len() {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let sub = (TAU * 60.0 * (i as f64) / sr_f).sin() as f32 * 0.4;
        sub_l[i] = (sub_l[i] + sub).clamp(-1.0, 1.0);
        sub_r[i] = (sub_r[i] + sub).clamp(-1.0, 1.0);
    }

    for &ratio in &[1.06_f64, 0.94_f64] {
        let mut pv = PhaseVocoderTimeStretcher::new(sr);
        let mut pos = 4_096.0_f64;
        let mut cross_energy = 0.0_f64;
        let mut left_sq_sum = 0.0_f64;
        let mut right_sq_sum = 0.0_f64;
        let mut max_diff = 0.0_f32;
        for _ in 0..render_frames {
            let (l, r) = pv.next_frame(&sub_l, &sub_r, pos, 1.0, ratio, false, None);
            cross_energy += f64::from(l) * f64::from(r);
            left_sq_sum += f64::from(l) * f64::from(l);
            right_sq_sum += f64::from(r) * f64::from(r);
            max_diff = max_diff.max((l - r).abs());
            pos += ratio;
        }
        let r_lr = cross_energy / (left_sq_sum * right_sq_sum).sqrt();
        assert!(
            r_lr > 0.9999,
            "center sub+kick stereo correlation r_LR={r_lr:.8} at {ratio}x (expected > 0.9999)"
        );
        assert!(
            max_diff < 1e-5,
            "center sub+kick max |L-R|={max_diff:.2e} at {ratio}x (expected < 1e-5)"
        );
    }

    // 2. Hard-panned Left hat (R == 0): Right crosstalk < -80 dB.
    let (hat_l, _, _) = synthesize_909_kick_and_hat(sr, 3.0);
    let zeros = vec![0.0_f32; hat_l.len()];
    let mut pv = PhaseVocoderTimeStretcher::new(sr);
    let mut pos = 0.0_f64;
    let mut l_energy = 0.0_f64;
    let mut r_energy = 0.0_f64;
    for _ in 0..render_frames {
        let (l, r) = pv.next_frame(&hat_l, &zeros, pos, 1.0, 1.06, false, None);
        l_energy += f64::from(l) * f64::from(l);
        r_energy += f64::from(r) * f64::from(r);
        pos += 1.06;
    }
    let crosstalk_db = 10.0 * (r_energy.max(1e-30) / l_energy.max(1e-30)).log10();
    assert!(
        crosstalk_db < -80.0,
        "hard-panned L crosstalk into R was {crosstalk_db:.1} dB (expected < -80 dB)"
    );

    // 3. 90-degree quadrature stereo pad (L = cos(wt), R = sin(wt)): IPD error < 2 deg.
    let freq = 440.0_f64;
    let mut quad_l = Vec::with_capacity(len);
    let mut quad_r = Vec::with_capacity(len);
    for i in 0..len {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let phi = TAU * freq * (i as f64) / sr_f;
        #[allow(clippy::cast_possible_truncation)]
        quad_l.push(phi.cos() as f32 * 0.5);
        #[allow(clippy::cast_possible_truncation)]
        quad_r.push(phi.sin() as f32 * 0.5);
    }
    let mut pv = PhaseVocoderTimeStretcher::new(sr);
    let mut pos = 4_096.0_f64;
    let mut out_l = Vec::with_capacity(render_frames);
    let mut out_r = Vec::with_capacity(render_frames);
    for _ in 0..render_frames {
        let (l, r) = pv.next_frame(&quad_l, &quad_r, pos, 1.0, 1.06, false, None);
        out_l.push(l);
        out_r.push(r);
        pos += 1.06;
    }
    // Measure cross-spectrum phase at 440 Hz via DFT dot product in steady state.
    let n = 16_384_usize;
    let start = 8_192_usize;
    let mut re_l = 0.0_f64;
    let mut im_l = 0.0_f64;
    let mut re_r = 0.0_f64;
    let mut im_r = 0.0_f64;
    #[allow(clippy::cast_precision_loss)]
    let n_f = n as f64;
    for k in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let w = 0.5 * (1.0 - (TAU * (k as f64) / n_f).cos());
        #[allow(clippy::cast_precision_loss)]
        let theta = TAU * freq * (k as f64) / sr_f;
        let c = theta.cos() * w;
        let s = -theta.sin() * w;
        let xl = f64::from(out_l[start + k]);
        let xr = f64::from(out_r[start + k]);
        re_l += xl * c;
        im_l += xl * s;
        re_r += xr * c;
        im_r += xr * s;
    }
    let phi_l = im_l.atan2(re_l);
    let phi_r = im_r.atan2(re_r);
    // For L = cos(wt) = Re(e^{iwt}) and R = sin(wt) = Re(-i e^{iwt}), positive-freq phase(R) - phase(L) = -pi/2.
    let ipd = (phi_r - phi_l + PI).rem_euclid(TAU) - PI;
    let err_deg = (ipd + FRAC_PI_2).abs().to_degrees();
    assert!(
        err_deg < 2.0,
        "quadrature 90 deg IPD error was {err_deg:.3} deg (expected < 2.0 deg)"
    );
}

#[test]
fn dual_deck_full_dsp_cpu_budget_per_256_frame_block() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let track_a = make_track_with_grid(sr, sr as usize * 12, 440.0, 12_400, 32)?;
    let track_b = make_track_with_grid(sr, sr as usize * 12, 330.0, 12_800, 32)?;

    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        max_block_frames: 256,
        ..EngineConfig::default()
    })?;
    handle.load_deck(DeckId::A, track_a)?;
    handle.load_deck(DeckId::B, track_b)?;
    handle.set_key_lock(DeckId::A, true)?;
    handle.set_key_lock(DeckId::B, true)?;
    handle.set_pitch_normalized(DeckId::A, 0.6)?;
    handle.sync_deck_phase(DeckId::B, DeckId::A, true, true)?;
    handle.set_deck_eq(DeckId::A, -6.0, 1.5, 2.0)?;
    handle.set_deck_filter(DeckId::A, -0.35)?;
    handle.set_deck_filter(DeckId::B, 0.25)?;
    handle.play(DeckId::A)?;
    handle.play(DeckId::B)?;
    handle.schedule_ramp(
        1,
        AutomatableParam::DeckPitchRatio(DeckId::A),
        None,
        1.08,
        TriggerWhen::Immediate,
        RampDuration::Millis(2_000.0),
        RampCurve::Linear,
    )?;

    let mut buf = vec![0.0_f32; 256 * 2];
    // Warm up caches and startup priming.
    for _ in 0..32 {
        renderer.render_block(&mut buf);
    }

    let iterations = 400_u32;
    let start = Instant::now();
    for _ in 0..iterations {
        renderer.render_block(&mut buf);
    }
    let elapsed = start.elapsed();
    let avg_us = elapsed.as_secs_f64() * 1_000_000.0 / f64::from(iterations);

    eprintln!(
        "[CPU QA] dual-deck KeyLock+LR4+ZDF-SVF+Automation 256-frame block: {avg_us:.1} us (release={})",
        !cfg!(debug_assertions)
    );
    tracing::info!(
        avg_us,
        iterations,
        release = !cfg!(debug_assertions),
        "dual-deck KeyLock+LR4+ZDF-SVF+Automation 256-frame block time"
    );

    if !cfg!(debug_assertions) {
        assert!(
            avg_us < 1_500.0,
            "release 256-frame dual-deck block exceeded 1.5 ms CI budget: {avg_us:.1} us"
        );
    }
    assert!(buf.iter().all(|s| s.is_finite()));

    Ok(())
}

#[allow(clippy::too_many_lines)]
#[test]
fn bipolar_dj_filter_response_clickless_sweep_and_strip_ordering() {
    let sr = 44_100_u32;
    let mut filt = BipolarDjFilter::new(sr);
    assert!((filt.resonance_q() - DEFAULT_FILTER_RESONANCE_Q).abs() < 1e-6);

    // 1. Exact bypass at 0.0.
    for i in 0..256 {
        #[allow(clippy::cast_precision_loss)]
        let s = (TAU_F32 * 1_000.0 * (i as f32) / 44_100.0).sin() * 0.6;
        let (l, r) = filt.process_stereo(s, -s);
        assert!((l - s).abs() < 1e-7);
        assert!((r + s).abs() < 1e-7);
    }

    // 2. LPF at -1.0 (~40 Hz) strongly attenuates 1 kHz; HPF at +1.0 (~16 kHz) strongly attenuates 1 kHz.
    let measure_1k = |pos: f32| -> f32 {
        let mut f = BipolarDjFilter::new(sr);
        f.set_position(pos);
        f.snap();
        let mut sq = 0.0_f64;
        let total = 16_384_usize;
        let settle = 4_096_usize;
        for i in 0..total {
            #[allow(clippy::cast_precision_loss)]
            let s = (TAU_F32 * 1_000.0 * (i as f32) / 44_100.0).sin();
            let (o, _) = f.process_stereo(s, s);
            if i >= settle {
                sq += f64::from(o) * f64::from(o);
            }
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        {
            (sq / ((total - settle) as f64)).sqrt() as f32
        }
    };
    let rms_bypass = measure_1k(0.0);
    let lowpass_rms = measure_1k(-1.0);
    let highpass_rms = measure_1k(1.0);
    let lpf_atten_db = 20.0 * (lowpass_rms / rms_bypass).log10();
    let hpf_atten_db = 20.0 * (highpass_rms / rms_bypass).log10();
    assert!(lpf_atten_db < -35.0, "LPF -1.0 atten={lpf_atten_db:.1} dB");
    assert!(hpf_atten_db < -35.0, "HPF +1.0 atten={hpf_atten_db:.1} dB");

    // 3. Clickless instantaneous -1.0 -> +1.0 -> -1.0 flip on a continuous 440 Hz sine.
    let mut sweep = BipolarDjFilter::new(sr);
    sweep.set_position(-1.0);
    sweep.snap();
    let mut prev_out = 0.0_f32;
    let mut max_step_delta = 0.0_f32;
    let mut crossed_bypass = false;
    for i in 0..8_192_usize {
        if i == 1_024 {
            sweep.set_position(1.0);
        } else if i == 4_096 {
            sweep.set_position(-1.0);
        }
        #[allow(clippy::cast_precision_loss)]
        let s = (TAU_F32 * 440.0 * (i as f32) / 44_100.0).sin() * 0.5;
        let (out, _) = sweep.process_stereo(s, s);
        assert!(out.is_finite());
        if i > 1_024 && i < 4_096 && sweep.smooth_position().abs() <= 0.002 {
            crossed_bypass = true;
        }
        if i > 64 {
            max_step_delta = max_step_delta.max((out - prev_out).abs());
        }
        prev_out = out;
    }
    assert!(
        crossed_bypass,
        "slew limiter must pass cleanly through [-0.002, +0.002] deadband"
    );
    // Max derivative of 0.5 * sin(2*pi*440*t) is ~0.031/sample; clickless sweep stays well below 0.12.
    assert!(
        max_step_delta < 0.12,
        "detected click during -1 -> +1 ZDF-SVF jump: max_step_delta={max_step_delta:.4}"
    );

    // 4. Denormal flush check.
    assert_eq!(flush_denormal(DENORMAL_FLUSH * 0.5), 0.0);
    assert_eq!(flush_denormal(f32::NAN), 0.0);
    assert!((flush_denormal(1e-10) - 1e-10).abs() < 1e-16);

    // 5. Strip ordering: Trim+AutoGain -> LR4 Isolator -> BipolarDjFilter -> Fader -> VU.
    let mut strip = DeckChannelStrip::new(sr);
    strip.filter.set_position(-0.4);
    strip.filter.snap();
    strip.set_fader(0.0);
    // Let 4 ms fader smoother settle completely, then reset VU peaks and verify silence.
    for _ in 0..2_048 {
        let _ = strip.process_stereo(0.0, 0.0);
    }
    strip.reset_dsp();
    for i in 0..2_048 {
        #[allow(clippy::cast_precision_loss)]
        let s = (TAU_F32 * 440.0 * (i as f32) / 44_100.0).sin() * 0.5;
        let _ = strip.process_stereo(s, s);
    }
    let (vu_l, vu_r) = strip.vu_peaks();
    assert!(
        vu_l < 1e-4 && vu_r < 1e-4,
        "fader=0.0 must silence post-fader VU: ({vu_l}, {vu_r})"
    );

    // 6. Perceptual EQ curve checks: -48 dB -> exact 0.0, 0 dB -> exact 1.0, +6 dB -> ~1.995.
    assert_eq!(perceptual_eq_db_to_linear(-48.0), 0.0);
    assert_eq!(perceptual_eq_db_to_linear(-60.0), 0.0);
    assert!((perceptual_eq_db_to_linear(0.0) - 1.0).abs() < 1e-6);
    assert!((perceptual_eq_db_to_linear(6.0) - 1.995_262_3).abs() < 1e-4);

    // 7. MasterMixer monitor duck attenuates deck mix pre-limiter while passing aux post-duck.
    let mut mixer = MasterMixer::new(sr);
    mixer.set_crossfader(-1.0);
    mixer.set_master_monitor_duck_db(-60.0);
    let mut last_out = (0.0_f32, 0.0_f32);
    for _ in 0..2_048 {
        last_out = mixer.mix_stereo_with_aux((0.5, 0.5), (0.0, 0.0), 0.25);
    }
    assert!(
        (last_out.0 - 0.25).abs() < 1e-3 && (last_out.1 - 0.25).abs() < 1e-3,
        "aux monitor must bypass monitor ducking: {last_out:?}"
    );
}

#[allow(clippy::too_many_lines)]
#[test]
fn quantized_automation_bpm_glide_sync_takeover_undo_bookmarks_and_voice_duck()
-> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    // 40-second tracks at 120 BPM (A) and 126 BPM (B) for 16+ bar phase-synced bpm_glide.
    let track_a = make_track_with_grid(sr, sr as usize * 40, 440.0, 12_000, 96)?;
    let track_b = make_track_with_grid(sr, sr as usize * 40, 330.0, 12_600, 96)?;

    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        max_block_frames: 512,
        command_queue_capacity: 512,
        retire_queue_capacity: 64,
        ..EngineConfig::default()
    })?;
    handle.load_deck(DeckId::A, Arc::clone(&track_a))?;
    handle.load_deck(DeckId::B, Arc::clone(&track_b))?;
    handle.set_key_lock(DeckId::A, true)?;
    handle.set_key_lock(DeckId::B, true)?;
    handle.play(DeckId::A)?;

    let mut buf = vec![0.0_f32; 256 * 2];
    renderer.render_block(&mut buf);

    // 1. Control-thread `resolve_trigger_frame` with canonical 30 ms default lead -> exact AtDeckFrame.
    let snap0 = handle.telemetry();
    let resolved_db = resolve_trigger_frame(
        &snap0.deck_a,
        &track_a,
        TriggerWhen::NextDownbeat {
            clock_deck: DeckId::A,
        },
        DEFAULT_TRIGGER_MIN_LEAD_MS,
    );
    // 120 BPM => 1 beat = 22,050 frames, 1 bar (beat 4 = index 4 = beat_num 1) = 88,200 frames.
    assert_eq!(resolved_db.trigger_frame, 88_200);
    assert_eq!(resolved_db.beat_index, Some(4));

    // Save Named Bookmark slot 0 (pre-audition entry state).
    handle.set_deck_eq(DeckId::A, 0.0, 0.0, 0.0)?;
    handle.set_deck_filter(DeckId::A, 0.0)?;
    renderer.render_block(&mut buf);
    handle.save_named_bookmark(0)?;

    // Schedule Deck B play + SyncPhaseAndBpm + EQ Low fade-in from kill + EqualPower fader swap at exact resolved frame.
    handle.set_deck_eq_kill(DeckId::B, true, false, false)?;
    handle.set_deck_fader(DeckId::A, 1.0)?;
    handle.set_deck_fader(DeckId::B, 0.0)?;
    handle.seek_frame(DeckId::B, 11_025)?; // intentionally half-beat out of phase
    renderer.render_block(&mut buf);

    handle.begin_automation_group(10, true)?;
    handle.schedule_action(
        10,
        ScheduledAction::Play { deck: DeckId::B },
        TriggerWhen::AtDeckFrame {
            deck: DeckId::A,
            frame: resolved_db.trigger_frame,
        },
    )?;
    handle.schedule_action(
        10,
        ScheduledAction::SyncPhaseAndBpm {
            follower: DeckId::B,
            leader: DeckId::A,
            align_downbeat: true,
            lock_sync: true,
        },
        TriggerWhen::AtDeckFrame {
            deck: DeckId::A,
            frame: resolved_db.trigger_frame,
        },
    )?;
    handle.schedule_ramp(
        10,
        AutomatableParam::DeckEqLowDb(DeckId::B),
        None,
        0.0,
        TriggerWhen::AtDeckFrame {
            deck: DeckId::A,
            frame: resolved_db.trigger_frame,
        },
        RampDuration::Beats {
            clock_deck: DeckId::A,
            beats: 4.0,
        },
        RampCurve::Linear,
    )?;
    handle.schedule_ramp(
        10,
        AutomatableParam::DeckFader(DeckId::A),
        None,
        0.0,
        TriggerWhen::AtDeckFrame {
            deck: DeckId::A,
            frame: resolved_db.trigger_frame,
        },
        RampDuration::Beats {
            clock_deck: DeckId::A,
            beats: 4.0,
        },
        RampCurve::EqualPower,
    )?;
    handle.schedule_ramp(
        10,
        AutomatableParam::DeckFader(DeckId::B),
        None,
        1.0,
        TriggerWhen::AtDeckFrame {
            deck: DeckId::A,
            frame: resolved_db.trigger_frame,
        },
        RampDuration::Beats {
            clock_deck: DeckId::A,
            beats: 4.0,
        },
        RampCurve::EqualPower,
    )?;

    // Verify telemetry reports armed next_scheduled_frame before trigger!
    renderer.render_block(&mut buf);
    let armed_snap = handle.telemetry();
    assert_eq!(
        armed_snap.deck_a.next_scheduled_frame,
        Some(resolved_db.trigger_frame)
    );
    assert_eq!(armed_snap.active_automation_group, 10);
    assert!(armed_snap.undo_available);

    // Advance past resolved_db.trigger_frame (~2.0 s) into the middle of the 4-beat ramp (~3.0 s).
    while handle.telemetry().deck_a.sample_pos < resolved_db.trigger_frame + 44_100 {
        renderer.render_block(&mut buf);
    }
    let mid_snap = handle.telemetry();
    assert!(mid_snap.deck_b.playing);
    assert!(mid_snap.deck_b.sync_locked);
    assert!(mid_snap.deck_b.sync_align_downbeat);
    assert!(
        !mid_snap.deck_b.eq_low_kill,
        "EQ fade-in must auto-clear kill"
    );
    assert!(
        mid_snap.deck_b.eq_low_db > -30.0 && mid_snap.deck_b.eq_low_db < -10.0,
        "mid-ramp perceptual EQ Low dB = {}",
        mid_snap.deck_b.eq_low_db
    );
    // EqualPower paired fader invariant: fader_a^2 + fader_b^2 == 1.0!
    let power_sum = mid_snap.deck_a.fader * mid_snap.deck_a.fader
        + mid_snap.deck_b.fader * mid_snap.deck_b.fader;
    assert!(
        (power_sum - 1.0).abs() < 0.02,
        "EqualPower fader swap power sum={power_sum:.4} (a={}, b={})",
        mid_snap.deck_a.fader,
        mid_snap.deck_b.fader
    );

    // 2. Manual Slider Take Over on Deck A Fader only -> Deck B Fader & EQ continue undisturbed!
    let seq_before_takeover = mid_snap.automation_sequence;
    handle.set_deck_fader(DeckId::A, 0.77)?;
    renderer.render_block(&mut buf);
    let after_to = handle.telemetry();
    assert!(after_to.automation_sequence > seq_before_takeover);
    assert_eq!(after_to.deck_a.automated_param_mask & (1 << 4), 0);
    assert_ne!(after_to.deck_b.automated_param_mask & (1 << 4), 0);
    assert!((after_to.deck_a.fader - 0.77).abs() < 1e-5);

    // Finish the 4-beat ramp and verify Deck B reached fader=1.0 and eq_low_db=0.0 while Deck A stayed 0.77.
    while handle.telemetry().deck_a.sample_pos < resolved_db.trigger_frame + 92_000 {
        renderer.render_block(&mut buf);
    }
    let done_snap = handle.telemetry();
    assert!((done_snap.deck_a.fader - 0.77).abs() < 1e-5);
    assert!((done_snap.deck_b.fader - 1.0).abs() < 1e-4);
    assert!(done_snap.deck_b.eq_low_db.abs() < 1e-3);

    // 3. Phase-synced `bpm_glide`: glide Deck A from 120 -> 128 BPM (1.0 -> 1.06667) over 16 beats
    //    while Deck B stays phase-locked via 32-sample micro-PLL (< 0.5 ms error)!
    handle.begin_automation_group(11, true)?;
    handle.schedule_ramp(
        11,
        AutomatableParam::DeckPitchRatio(DeckId::A),
        None,
        128.0 / 120.0,
        TriggerWhen::Immediate,
        RampDuration::Beats {
            clock_deck: DeckId::A,
            beats: 16.0,
        },
        RampCurve::Linear,
    )?;
    let mut max_phase_err_ms = 0.0_f64;
    for _ in 0..1_500 {
        renderer.render_block(&mut buf);
        let s = handle.telemetry();
        let l_bar =
            f64::from(s.deck_a.beat_in_bar.saturating_sub(1)) + f64::from(s.deck_a.beat_phase);
        let f_bar =
            f64::from(s.deck_b.beat_in_bar.saturating_sub(1)) + f64::from(s.deck_b.beat_phase);
        let err_beats = ((l_bar - f_bar + 2.0).rem_euclid(4.0) - 2.0).abs();
        let eff_bpm = f64::from(s.deck_a.effective_bpm_x100.max(1)) / 100.0;
        let err_ms = err_beats * (60_000.0 / eff_bpm);
        max_phase_err_ms = max_phase_err_ms.max(err_ms);
    }
    let glide_snap = handle.telemetry();
    assert_eq!(glide_snap.deck_a.effective_bpm_x100, 12_800);
    assert_eq!(glide_snap.deck_b.effective_bpm_x100, 12_800);
    assert!(
        max_phase_err_ms < 0.5,
        "phase-synced bpm_glide max phase error={max_phase_err_ms:.3} ms (expected < 0.5 ms)"
    );

    // 4. Scheduled HalveLoop / DoubleLoop actions.
    handle.trigger_beat_loop(DeckId::A, LoopFraction::FOUR)?;
    renderer.render_block(&mut buf);
    let orig_loop_ms = handle
        .telemetry()
        .deck_a
        .active_loop_out_ms
        .zip(handle.telemetry().deck_a.active_loop_in_ms)
        .map(|(o, i)| o - i)
        .ok_or("expected loop")?;
    handle.schedule_action(
        12,
        ScheduledAction::HalveLoop { deck: DeckId::A },
        TriggerWhen::Immediate,
    )?;
    renderer.render_block(&mut buf);
    let halved_ms = handle
        .telemetry()
        .deck_a
        .active_loop_out_ms
        .zip(handle.telemetry().deck_a.active_loop_in_ms)
        .map(|(o, i)| o - i)
        .ok_or("expected halved loop")?;
    assert!(halved_ms.abs_diff(orig_loop_ms / 2) <= 2);
    handle.schedule_action(
        12,
        ScheduledAction::DoubleLoop { deck: DeckId::A },
        TriggerWhen::Immediate,
    )?;
    renderer.render_block(&mut buf);
    let doubled_ms = handle
        .telemetry()
        .deck_a
        .active_loop_out_ms
        .zip(handle.telemetry().deck_a.active_loop_in_ms)
        .map(|(o, i)| o - i)
        .ok_or("expected doubled loop")?;
    assert!(doubled_ms.abs_diff(orig_loop_ms) <= 2);

    // 5. VOICE_DUCK_GROUP_ID exemption: never populates active_automation_group, never pushes undo,
    //    and survives Esc CancelAutomationGroup(preserve_monitor_duck: true) & Undo & Bookmark restore!
    handle.begin_automation_group(VOICE_DUCK_GROUP_ID, true)?;
    handle.schedule_ramp(
        VOICE_DUCK_GROUP_ID,
        AutomatableParam::MasterMonitorDuckDb,
        None,
        -15.0,
        TriggerWhen::Immediate,
        RampDuration::Millis(50.0),
        RampCurve::SCurve,
    )?;
    handle.schedule_ramp(
        20,
        AutomatableParam::DeckFilter(DeckId::A),
        None,
        0.75,
        TriggerWhen::Immediate,
        RampDuration::Millis(500.0),
        RampCurve::Linear,
    )?;
    renderer.render_block(&mut buf);
    // Cancel all automation with preserve_monitor_duck = true (Esc abort).
    handle.cancel_automation_group(None, true)?;
    for _ in 0..15 {
        renderer.render_block(&mut buf);
    }
    let duck_snap = handle.telemetry();
    assert_eq!(
        duck_snap.active_automation_group, 0,
        "VOICE_DUCK_GROUP_ID must never appear in active_automation_group"
    );
    assert!(duck_snap.monitor_duck_active);
    assert!(
        (duck_snap.master_monitor_duck_db - (-15.0)).abs() < 0.1,
        "monitor duck must finish despite Esc cancel: {}",
        duck_snap.master_monitor_duck_db
    );
    // Filter ramp (group 20) was frozen cleanly far short of 0.75.
    assert!(duck_snap.deck_a.filter_position < 0.2);

    // 6. 32-slot Undo Ring capacity & exact rollback + Named Bookmark restore!
    let undo_cap_u32 = u32::try_from(UNDO_STACK_CAPACITY)?;
    for offset in 0_u32..(undo_cap_u32 + 3) {
        let g = 100_u32 + offset;
        #[allow(clippy::cast_precision_loss)]
        handle.set_deck_trim_db(DeckId::A, (offset as f32) * 0.2)?;
        renderer.render_block(&mut buf);
        handle.begin_automation_group(g, true)?;
    }
    renderer.render_block(&mut buf);
    // Undo all 32 entries; verify monitor duck stays -15.0 dB throughout!
    for _ in 0..UNDO_STACK_CAPACITY {
        assert!(handle.telemetry().undo_available);
        handle.undo_last_automation_group(UndoPlayheadMode::KeepRunningPlayhead)?;
        renderer.render_block(&mut buf);
    }
    let after_all_undos = handle.telemetry();
    assert!(!after_all_undos.undo_available);
    assert!((after_all_undos.master_monitor_duck_db - (-15.0)).abs() < 0.1);

    // Named Bookmark slot 0 restores pre-audition entry state (Deck B paused, Deck A filter 0.0).
    handle.restore_named_bookmark(0, true, UndoPlayheadMode::RestoreExactFrames)?;
    renderer.render_block(&mut buf);
    let restored = handle.telemetry();
    assert!(!restored.deck_b.playing);
    assert!(!restored.deck_b.sync_locked);
    assert!(restored.deck_a.filter_position.abs() < 1e-5);
    assert!((restored.master_monitor_duck_db - (-15.0)).abs() < 0.1);

    Ok(())
}

#[allow(clippy::too_many_lines, clippy::similar_names)]
#[test]
fn odjt_v2_280_byte_layout_exact_offsets_and_loopback_aux_flush() -> Result<(), Box<dyn Error>> {
    // Verify canonical #105 constants.
    assert_eq!(TELEMETRY_MAGIC, *b"ODJT");
    assert_eq!(TELEMETRY_VERSION_V2, 2);
    assert_eq!(ODJT_VERSION, 2);
    assert_eq!(TELEMETRY_BINARY_FRAME_BYTES, 152);
    assert_eq!(TELEMETRY_V1_FRAME_BYTES, 152);
    assert_eq!(TELEMETRY_BINARY_FRAME_V2_BYTES, 280);
    assert_eq!(TELEMETRY_FRAME_BYTES, 280);
    assert_eq!(TELEMETRY_V2_HEADER_BYTES, 56);
    assert_eq!(TELEMETRY_V2_DECK_BYTES, 112);

    // Verify default config disables loopback & aux cleanly.
    let (mut def_handle, _def_renderer) = create_engine(EngineConfig::default())?;
    assert!(def_handle.take_loopback_reader().is_none());
    assert!(def_handle.take_aux_monitor_writer().is_none());

    // Create engine with loopback + aux monitor enabled.
    let sr = 44_100_u32;
    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        max_block_frames: 256,
        loopback_capacity_frames: 512,
        aux_monitor_capacity_frames: 4_096,
        ..EngineConfig::default()
    })?;
    let mut loopback = handle
        .take_loopback_reader()
        .ok_or("missing loopback reader")?;
    let mut aux_writer = handle
        .take_aux_monitor_writer()
        .ok_or("missing aux writer")?;
    assert!(handle.take_loopback_reader().is_none());
    assert!(handle.take_aux_monitor_writer().is_none());
    assert_eq!(loopback.sample_rate_hz(), sr);
    assert_eq!(aux_writer.sample_rate_hz(), sr);
    assert_eq!(aux_writer.capacity_frames(), 4_096);

    let track_a = make_track_with_grid(sr, sr as usize * 8, 440.0, 12_800, 32)?;
    let track_b = make_track_with_grid(sr, sr as usize * 8, 330.0, 12_000, 32)?;
    handle.load_deck(DeckId::A, track_a)?;
    handle.load_deck(DeckId::B, track_b)?;
    handle.set_key_lock(DeckId::A, true)?;
    handle.set_deck_eq(DeckId::A, -3.5, 1.25, 2.5)?;
    handle.set_deck_eq_kill(DeckId::A, true, false, true)?;
    handle.set_deck_filter_resonance(DeckId::A, 2.5)?;
    handle.set_deck_filter(DeckId::A, -0.45)?;
    handle.set_deck_fader(DeckId::A, 0.8)?;
    handle.set_deck_trim_db(DeckId::A, 1.5)?;
    handle.set_crossfader(-0.3)?;
    handle.set_master_gain_db(-2.0)?;
    handle.set_master_monitor_duck_db(-15.0)?;
    handle.play(DeckId::A)?;
    handle.sync_deck_phase(DeckId::B, DeckId::A, true, true)?;
    handle.begin_automation_group(42, true)?;
    handle.schedule_ramp(
        42,
        AutomatableParam::DeckFilter(DeckId::B),
        None,
        0.5,
        TriggerWhen::AtDeckFrame {
            deck: DeckId::A,
            frame: 88_200,
        },
        RampDuration::Millis(200.0),
        RampCurve::Linear,
    )?;
    handle.schedule_ramp(
        42,
        AutomatableParam::Crossfader,
        None,
        0.3,
        TriggerWhen::AtDeckFrame {
            deck: DeckId::A,
            frame: 88_200,
        },
        RampDuration::Millis(200.0),
        RampCurve::Linear,
    )?;

    let mut stereo = vec![0.0_f32; 256 * 2];
    renderer.render_block_with_timestamp(&mut stereo, 123_456_789);
    let reader = handle.telemetry_reader();
    let snap = reader.snapshot();
    let v1 = reader.binary_frame();
    let v2 = reader.binary_frame_v2();
    assert_eq!(v1.len(), 152);
    assert_eq!(v2.len(), 280);

    // Exhaustive byte-offset verification against #105 §1!
    let read_u16 = |o: usize| u16::from_le_bytes([v2[o], v2[o + 1]]);
    let read_u32 = |o: usize| u32::from_le_bytes([v2[o], v2[o + 1], v2[o + 2], v2[o + 3]]);
    let read_u64 = |o: usize| {
        u64::from_le_bytes([
            v2[o],
            v2[o + 1],
            v2[o + 2],
            v2[o + 3],
            v2[o + 4],
            v2[o + 5],
            v2[o + 6],
            v2[o + 7],
        ])
    };
    let read_f32 = |o: usize| f32::from_le_bytes([v2[o], v2[o + 1], v2[o + 2], v2[o + 3]]);
    let read_f64 = |o: usize| {
        f64::from_le_bytes([
            v2[o],
            v2[o + 1],
            v2[o + 2],
            v2[o + 3],
            v2[o + 4],
            v2[o + 5],
            v2[o + 6],
            v2[o + 7],
        ])
    };

    // Global Header (0..56)
    assert_eq!(&v2[0..4], b"ODJT");
    assert_eq!(read_u16(4), 2);
    assert_eq!(read_u16(6), 280);
    assert_eq!(read_u64(8), 123_456_789);
    assert_eq!(read_u32(16), sr);
    assert!((read_f32(20) - (-0.3)).abs() < 1e-6);
    assert!((read_f32(24) - snap.master_vu_left).abs() < 1e-6);
    assert!((read_f32(28) - snap.master_vu_right).abs() < 1e-6);
    assert!((read_f32(32) - (-2.0)).abs() < 1e-6);
    assert!((read_f32(36) - (-15.0)).abs() < 1e-6);
    assert_eq!(read_u32(40), 42);
    let mfc = read_u32(44);
    assert_eq!(mfc & 0xFF, 2); // active_ramp_count = 2
    assert_eq!((mfc >> 8) & 0xFF, 0); // pending_action_count = 0
    assert_ne!(mfc & (1 << 16), 0); // xfader_auto
    assert_eq!(mfc & (1 << 17), 0); // master_gain_auto
    assert_ne!(mfc & (1 << 18), 0); // monitor_duck_active
    assert_ne!(mfc & (1 << 19), 0); // undo_available
    assert_eq!(read_u32(48), snap.automation_sequence);
    let layout_meta = read_u32(52);
    assert_eq!(layout_meta & 0xFFFF, 56);
    assert_eq!(layout_meta >> 16, 112);

    // Deck A (56..168)
    let da = 56_usize;
    assert_eq!(read_u64(da), snap.deck_a.sample_pos);
    assert_eq!(read_u64(da + 8), snap.deck_a.duration_frames);
    assert!((read_f64(da + 16) - snap.deck_a.playback_rate).abs() < 1e-9);
    assert_eq!(read_u64(da + 24), snap.deck_a.cue_point_frame);
    assert_eq!(read_u32(da + 32), sr);
    assert_eq!(read_u32(da + 36) >> 16, 12_800);
    assert_eq!(read_u32(da + 40), u32::MAX);
    assert_eq!(read_u32(da + 44), u32::MAX);
    let flags_a = read_u32(da + 56);
    assert_ne!(flags_a & (1 << 0), 0); // PLAYING
    assert_ne!(flags_a & (1 << 2), 0); // TRACK_LOADED
    assert_ne!(flags_a & (1 << 3), 0); // KEY_LOCK
    assert_ne!(flags_a & (1 << 6), 0); // EQ_LOW_KILL
    assert_eq!(flags_a & (1 << 7), 0); // EQ_MID_KILL
    assert_ne!(flags_a & (1 << 8), 0); // EQ_HIGH_KILL
    assert_ne!(flags_a & (1 << 11), 0); // AUTO_GAIN_ENABLED
    assert!((read_f32(da + 64) - (-3.5)).abs() < 1e-6);
    assert!((read_f32(da + 68) - 1.25).abs() < 1e-6);
    assert!((read_f32(da + 72) - 2.5).abs() < 1e-6);
    assert!((read_f32(da + 76) - (-0.45)).abs() < 1e-6);
    assert!((read_f32(da + 80) - 0.8).abs() < 1e-6);
    assert!((read_f32(da + 84) - 1.5).abs() < 1e-6);
    assert!((0.0..1.0).contains(&read_f32(da + 88)));
    assert_eq!(read_u32(da + 92), 0); // beat_index
    let bfp_a = read_u32(da + 96);
    assert_eq!(bfp_a & 0x0F, 1); // beat_in_bar = 1
    assert_eq!((bfp_a >> 4) & 0x0F, 4); // bar_beats = 4
    assert_eq!(bfp_a >> 16, 250); // filter_q_x100 = 250
    assert_eq!(read_u64(da + 104), 88_200); // next_scheduled_frame at abs offset 160!

    // Deck B (168..280)
    let db = 168_usize;
    let flags_b = read_u32(db + 56);
    assert_ne!(flags_b & (1 << 9), 0); // SYNC_LOCKED
    assert_ne!(flags_b & (1 << 10), 0); // SYNC_ALIGN_DOWNBEAT
    assert_eq!(read_u32(db + 60), 1 << 3); // automated_param_mask: DeckFilter bit 3
    assert_eq!(read_u32(db + 100), 42); // active_automation_group = 42
    assert_eq!(read_u64(db + 104), u64::MAX); // none at abs offset 272!

    // Verify MasterLoopbackReader + AuxMonitorWriter + FlushAuxMonitor (5 ms fade-in/out).
    handle.pause(DeckId::A)?;
    handle.set_master_monitor_duck_db(-60.0)?;
    renderer.render_block(&mut stereo);

    loopback.set_enabled(true);
    let aux_in = vec![0.4_f32; 2_000];
    assert_eq!(aux_writer.push_mono(&aux_in), 2_000);

    // Render 256 frames (~5.8 ms): aux fades in smoothly over 5 ms (~220 frames) and feeds loopback!
    renderer.render_block(&mut stereo);
    assert!(stereo[0].abs() < 0.02, "5 ms aux fade-in must start near 0");
    assert!(
        (stereo[250 * 2] - 0.4).abs() < 0.02,
        "aux must reach full amplitude post-duck after 5 ms"
    );
    assert_eq!(loopback.available_frames(), 256);
    let mut lb_mono = vec![0.0_f32; 256];
    assert_eq!(loopback.read_mono_into(&mut lb_mono), 256);
    assert!((lb_mono[250] - 0.4).abs() < 0.02);

    // FlushAuxMonitor -> 5 ms clickless fade-out + drains remaining ~1,744 frames cleanly!
    handle.flush_aux_monitor()?;
    let mut flush_out = vec![0.0_f32; 512 * 2];
    renderer.render_block(&mut flush_out);
    // First sample continues smoothly from ~0.4 (no click!), and by frame 300 (~6.8 ms) it's 0.0!
    assert!(flush_out[0] > 0.35);
    assert!(flush_out[300 * 2].abs() < 1e-6);
    assert_eq!(aux_writer.occupied_frames(), 0);

    // Overflow loopback (> 512 frames) tracks dropped_frames cleanly while keeping stereo alignment.
    loopback.flush();
    for _ in 0..4 {
        renderer.render_block(&mut stereo);
    }
    assert!(loopback.dropped_frames() >= 512);
    assert_eq!(loopback.available_frames(), 512);

    Ok(())
}
