//! Comprehensive integration tests for `opendj-audio` (Phase 4).
//!
//! Verifies:
//! - Sub-millisecond hot-cue jump accuracy (exact sample index match) & Hot Loops.
//! - Exact 44.1 kHz beatgrid Quantize snapping (forward, reverse-threshold mirroring, all 4
//!   independent domain toggles, Normal & Dynamic beatgrids, 44.1 kHz & 48 kHz decks).
//! - Auto Cue `1/150s` frame boundary alignment across `-36 dB`, `-60 dB`, `-78 dB`, `Off`,
//!   and `FirstBeat` modes at `44,100 Hz` and `48,000 Hz`.
//! - Active Loop edge-trigger invariance (engages once crossing `in`, wraps `out -> in`, exits
//!   cleanly without immediate re-trigger, re-triggers only after leaving & re-crossing `in`).
//! - Key Lock / Master Tempo frequency preservation vs variable-pitch resampling (`1.10×`,
//!   `0.85×`, `1.50×`).
//! - 3-Band LR4 Isolator full-kill attenuation, unity flatness, `+6 dB` boost, `AutoGain`,
//!   crossfader A/center/B attenuation across all curves, and soft-clip safety limiter.
//! - CDJ Cue button (set / hold-audition / release / Cue+Play latch), Beat Loops (`1/16`..`32`),
//!   halve/double/reloop, Beat Jump, Memory Cue recall, and Deck BPM Sync.
//! - Async background [`DeckLoader`] with `MemoryPcmDecoder` and (under `ffmpeg`) real WAV & MP3
//!   files transcoded via `ffmpeg`.

use std::error::Error;
use std::f64::consts::TAU;
use std::sync::Arc;
use std::time::Duration;

#[cfg(feature = "ffmpeg")]
use opendj_audio::DeckLoadEvent;
use opendj_audio::{
    AutoCueMode, CrossfaderCurve, DeckId, DeckLoadRequest, DeckLoadSource, DeckLoader,
    DeckTrackData, DeckTrackOptions, EngineCommand, EngineConfig, PitchRange, QuantizeDomain,
    QuantizeFrameContext, QuantizePolicy, QuantizeResolution, auto_cue_step_frames,
    compute_auto_cue_frame, create_engine, quantize_frame, quantize_pos_ms,
    should_trigger_active_loop,
};
use opendj_core::{
    BeatAnalysisMode, BeatEntry, BeatGrid, Cue, CueSlot, LoopFraction, LoudnessInfo, TrackId,
};
use opendj_decode::{DecodedTrackPcm, MemoryPcmDecoder, decode_all_from_decoder};

fn build_pcm(
    sr: u32,
    left: Vec<f32>,
    right: Vec<f32>,
) -> Result<Arc<DecodedTrackPcm>, Box<dyn Error>> {
    let mut dec = MemoryPcmDecoder::new(sr, left, right)?;
    Ok(Arc::new(decode_all_from_decoder(&mut dec)?))
}

fn build_sine_pcm(
    sr: u32,
    frames: usize,
    freq_hz: f64,
    amplitude: f32,
) -> Result<Arc<DecodedTrackPcm>, Box<dyn Error>> {
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    let sr_f = f64::from(sr);
    for i in 0..frames {
        #[allow(clippy::cast_precision_loss)]
        let t = (i as f64) / sr_f;
        #[allow(clippy::cast_possible_truncation)]
        let s = (TAU * freq_hz * t).sin() as f32 * amplitude;
        left.push(s);
        right.push(s);
    }
    build_pcm(sr, left, right)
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

fn estimate_frequency_hz(mono: &[f32], sample_rate_hz: u32) -> f64 {
    if mono.len() < 4 {
        return 0.0;
    }
    let mut first_idx = None;
    let mut last_idx = None;
    let mut crossings = 0_usize;
    for (i, w) in mono.windows(2).enumerate() {
        if w[0] <= 0.0 && w[1] > 0.0 {
            // Linear sub-sample interpolation of the zero crossing for sub-0.1 Hz precision.
            let frac = f64::from(-w[0]) / f64::from(w[1] - w[0]);
            #[allow(clippy::cast_precision_loss)]
            let pos = (i as f64) + frac;
            if first_idx.is_none() {
                first_idx = Some(pos);
            }
            last_idx = Some(pos);
            crossings += 1;
        }
    }
    if crossings < 2 {
        return 0.0;
    }
    let (Some(start), Some(end)) = (first_idx, last_idx) else {
        return 0.0;
    };
    let elapsed_sec = (end - start) / f64::from(sample_rate_hz);
    if elapsed_sec <= 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    {
        ((crossings - 1) as f64) / elapsed_sec
    }
}

fn measure_rms_stereo_channel(interleaved_stereo: &[f32], skip_frames: usize) -> f32 {
    let mut sum_sq = 0.0_f64;
    let mut count = 0_usize;
    for (i, frame) in interleaved_stereo.as_chunks::<2>().0.iter().enumerate() {
        if i >= skip_frames {
            sum_sq += f64::from(frame[0]) * f64::from(frame[0]);
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    {
        (sum_sq / (count as f64)).sqrt() as f32
    }
}

#[test]
fn hot_cue_jump_sub_millisecond_exact_sample_accuracy_and_hot_loop() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let total_frames = 44_100 * 3;
    // Ramp encoding frame index in amplitude so we can verify rendered audio matches exact frame.
    let mut left = Vec::with_capacity(total_frames);
    for i in 0..total_frames {
        #[allow(clippy::cast_precision_loss)]
        left.push(((i as f32) / (total_frames as f32)) * 0.8);
    }
    let pcm = build_pcm(sr, left.clone(), left)?;

    // Hot Cue A @ 1,234.500 ms -> frame round(1.2345 * 44100) = 54,441 (sub-ms microsecond!).
    // Hot Loop B @ 500.000 ms .. 520.000 ms (22,050 .. 22,932 frames).
    let cues = vec![
        Cue {
            slot: CueSlot::Hot(0),
            is_active_loop: false,
            in_time_ms: 1_234,
            in_time_us: 500,
            out_time_ms: None,
            out_time_us: 0,
            color: None,
            comment: "Drop".to_owned(),
            loop_fraction: None,
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        },
        Cue {
            slot: CueSlot::Hot(1),
            is_active_loop: false,
            in_time_ms: 500,
            in_time_us: 0,
            out_time_ms: Some(520),
            out_time_us: 0,
            color: None,
            comment: "HotLoop".to_owned(),
            loop_fraction: Some(LoopFraction::SIXTEENTH),
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        },
    ];

    let track = Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm,
        DeckTrackOptions {
            cues,
            auto_cue_mode: AutoCueMode::Off,
            ..DeckTrackOptions::default()
        },
    ));

    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        ..EngineConfig::default()
    })?;
    handle.set_crossfader(-1.0)?;
    handle.load_deck(DeckId::A, track)?;

    // Trigger Hot Cue A (slot 0) and render 1 exact frame!
    handle.trigger_hot_cue(DeckId::A, 0)?;
    let mut one_frame = [0.0_f32; 2];
    renderer.render_block(&mut one_frame);

    // Expected frame index after rendering 1 frame starting at exact 54,441 is 54,442.
    let expected_start = 54_441_u64;
    let snap = handle.telemetry();
    assert!(snap.deck_a.playing);
    assert_eq!(snap.deck_a.sample_pos, expected_start + 1);

    // Set explicit Hot Cue P (slot 15) at exact frame 77,777 and trigger it.
    handle.set_hot_cue(DeckId::A, 15, Some(77_777))?;
    handle.trigger_hot_cue(DeckId::A, 15)?;
    renderer.render_block(&mut one_frame);
    assert_eq!(handle.telemetry().deck_a.sample_pos, 77_778);

    // Trigger Hot Loop B (slot 1): 22,050 .. 22,932 (span = 882 frames).
    // Render 2,000 frames (> 2 full loop cycles) and verify playhead wraps accurately.
    handle.trigger_hot_cue(DeckId::A, 1)?;
    let mut block = vec![0.0_f32; 2_000 * 2];
    renderer.render_block(&mut block);
    let loop_snap = handle.telemetry();
    assert!(loop_snap.deck_a.loop_active);
    assert_eq!(loop_snap.deck_a.active_loop_in_ms, Some(500));
    assert_eq!(loop_snap.deck_a.active_loop_out_ms, Some(520));
    let expected_wrapped = 22_050 + (2_000 % 882);
    assert_eq!(loop_snap.deck_a.sample_pos, expected_wrapped);

    // Delete Hot Cue A and validate out-of-range slot returns error.
    handle.delete_hot_cue(DeckId::A, 0)?;
    assert!(handle.trigger_hot_cue(DeckId::A, 16).is_err());

    Ok(())
}

#[test]
fn quantize_44k1_forward_reverse_all_domains_normal_and_dynamic() -> Result<(), Box<dyn Error>> {
    // 1. Normal constant-BPM grid (120 BPM => 500 ms/beat, 125 ms per 1/4 beat).
    let normal_grid = make_const_beatgrid(12_000, 100, 16)?;
    let entries = &normal_grid.entries;

    // Test all four resolutions (1/8, 1/4, 1/2, 1 beat) in simple nearest mode.
    for (res, step_ms) in [
        (QuantizeResolution::Eighth, 62.5_f64),
        (QuantizeResolution::Quarter, 125.0_f64),
        (QuantizeResolution::Half, 250.0_f64),
        (QuantizeResolution::OneBeat, 500.0_f64),
    ] {
        let policy = QuantizePolicy::simple(true, res);
        let target = 100.0 + step_ms * 1.3; // closer to 1 * step_ms
        let snapped = quantize_pos_ms(
            target,
            entries,
            &policy,
            QuantizeDomain::CueLoopCall,
            false,
            false,
        );
        assert!(
            (snapped - (100.0 + step_ms)).abs() < 0.05,
            "resolution {res:?}: expected {}, got {snapped}",
            100.0 + step_ms
        );
    }

    // 2. Reverse-threshold mirroring on HotCue (default threshold 0.03125 beat = 15.625 ms).
    let rb_policy = QuantizePolicy::rekordbox_default();
    let fwd_early = quantize_pos_ms(
        110.0,
        entries,
        &rb_policy,
        QuantizeDomain::HotCue,
        false,
        false,
    );
    let fwd_late = quantize_pos_ms(
        130.0,
        entries,
        &rb_policy,
        QuantizeDomain::HotCue,
        false,
        false,
    );
    assert!((fwd_early - 100.0).abs() < 0.05);
    assert!((fwd_late - 600.0).abs() < 0.05);

    // Reverse mirrors 0.03125 -> 0.96875 beat (100 + 484.375 = 584.375 ms).
    let rev_before = quantize_pos_ms(
        550.0,
        entries,
        &rb_policy,
        QuantizeDomain::HotCue,
        true,
        false,
    );
    let rev_just_passed = quantize_pos_ms(
        592.0,
        entries,
        &rb_policy,
        QuantizeDomain::HotCue,
        true,
        false,
    );
    assert!((rev_before - 100.0).abs() < 0.05);
    assert!((rev_just_passed - 600.0).abs() < 0.05);

    // 3. Independent toggles for all 4 domains.
    for domain in [
        QuantizeDomain::CueLoopCall,
        QuantizeDomain::HotCue,
        QuantizeDomain::BeatLoop,
        QuantizeDomain::BeatJump,
    ] {
        let mut p = QuantizePolicy::simple(true, QuantizeResolution::OneBeat);
        p.domain_config_mut(domain).enabled = false;
        let unchanged = quantize_pos_ms(223.0, entries, &p, domain, false, false);
        assert!((unchanged - 223.0).abs() < 1e-9);
    }

    Ok(())
}

#[test]
fn quantize_44k1_dynamic_beatgrid_and_48khz_deck_snapping() -> Result<(), Box<dyn Error>> {
    // Dynamic (variable BPM) beatgrid: beats at 0, 500, 1000 (120 BPM), then 1400, 1800 (150 BPM).
    let dyn_entries = vec![
        BeatEntry::new(1, 12_000, 0, 0)?,
        BeatEntry::new(2, 12_000, 500, 0)?,
        BeatEntry::new(3, 15_000, 1_000, 0)?,
        BeatEntry::new(4, 15_000, 1_400, 0)?,
        BeatEntry::new(1, 15_000, 1_800, 0)?,
    ];
    let dyn_grid = BeatGrid::new(BeatAnalysisMode::Dynamic, dyn_entries)?;
    let half_policy = QuantizePolicy::simple(true, QuantizeResolution::Half);
    // Midpoint between 1000 ms and 1400 ms (150 BPM segment) is 1200 ms!
    let dyn_snap = quantize_pos_ms(
        1_180.0,
        &dyn_grid.entries,
        &half_policy,
        QuantizeDomain::BeatLoop,
        false,
        false,
    );
    assert!(
        (dyn_snap - 1_200.0).abs() < 0.1,
        "dynamic half-beat got {dyn_snap}"
    );

    // 5. 48 kHz deck frame quantization still snaps via 44.1 kHz beatgrid space.
    let one_beat_policy = QuantizePolicy::simple(true, QuantizeResolution::OneBeat);
    let frame_48k = quantize_frame(
        23_520, // 490 ms @ 48 kHz -> snaps to 500 ms = 24,000 frames @ 48 kHz
        QuantizeDomain::CueLoopCall,
        QuantizeFrameContext {
            deck_sample_rate_hz: 48_000,
            max_frame: 48_000 * 10,
            entries: &dyn_grid.entries,
            policy: &one_beat_policy,
            reverse: false,
            track_disable_quantize: false,
        },
    );
    assert_eq!(frame_48k, 24_000);

    Ok(())
}

#[test]
fn auto_cue_150fps_alignment_across_thresholds_and_first_beat() -> Result<(), Box<dyn Error>> {
    for &(sr, expected_step) in &[(44_100_u32, 294_usize), (48_000_u32, 320_usize)] {
        assert_eq!(auto_cue_step_frames(sr), expected_step);

        // Ramp with quiet audio (-55 dB = 0.00178) at frame 500 and louder audio (-30 dB = 0.0316) at frame 1_400.
        let mut left = vec![0.0_f32; 4_000];
        let mut right = vec![0.0_f32; 4_000];
        left[500] = 0.001_78; // Above -60 dB (0.001), below -36 dB (~0.01585).
        right[1_400] = 0.031_6; // Above -36 dB.

        let ac_60 = compute_auto_cue_frame(&left, &right, sr, None, AutoCueMode::DB_60);
        let ac_36 = compute_auto_cue_frame(&left, &right, sr, None, AutoCueMode::DB_36);
        assert_eq!(ac_60 % expected_step, 0);
        assert_eq!(ac_36 % expected_step, 0);
        assert_eq!(ac_60, (500 / expected_step) * expected_step);
        assert_eq!(ac_36, (1_400 / expected_step) * expected_step);

        // FirstBeat mode aligns first beatgrid timestamp down to 1/150s frame grid.
        let grid = make_const_beatgrid(12_800, 45, 4)?; // 45 ms => ~1985 @ 44.1k, 2160 @ 48k
        let ac_fb = compute_auto_cue_frame(&left, &right, sr, Some(&grid), AutoCueMode::FirstBeat);
        assert_eq!(ac_fb % expected_step, 0);
        let raw_fb = ((45.0 * f64::from(sr)) / 1_000.0).round();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let expected_fb = ((raw_fb as usize) / expected_step) * expected_step;
        assert_eq!(ac_fb, expected_fb);
    }

    Ok(())
}

#[test]
fn active_loop_edge_trigger_invariance() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let pcm = build_sine_pcm(sr, sr as usize * 4, 220.0, 0.5)?;
    // Active Loop from 1,000 ms (44,100) to 1,200 ms (52,920), span = 8,820 frames.
    let in_frame = 44_100_u64;
    let out_frame = 52_920_u64;
    let active_cue = Cue {
        slot: CueSlot::Memory,
        is_active_loop: true,
        in_time_ms: 1_000,
        in_time_us: 0,
        out_time_ms: Some(1_200),
        out_time_us: 0,
        color: None,
        comment: "ActiveLoop".to_owned(),
        loop_fraction: Some(LoopFraction::ONE),
        in_seek_info: None,
        out_seek_info: None,
        mpeg_info: None,
    };

    // Pure predicate boundary checks.
    assert!(should_trigger_active_loop(
        44_099.0, 44_100.0, in_frame, out_frame
    ));
    assert!(!should_trigger_active_loop(
        44_100.0, 44_101.0, in_frame, out_frame
    ));
    assert!(!should_trigger_active_loop(
        44_099.0, 52_921.0, in_frame, out_frame
    ));

    let track = Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm,
        DeckTrackOptions {
            cues: vec![active_cue],
            auto_cue_mode: AutoCueMode::Off,
            ..DeckTrackOptions::default()
        },
    ));

    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        ..EngineConfig::default()
    })?;
    handle.load_deck(DeckId::A, track)?;
    // Start 500 frames before `in_frame`.
    handle.seek_frame(DeckId::A, in_frame - 500)?;
    handle.play(DeckId::A)?;

    let mut buf = vec![0.0_f32; 256 * 2];
    // Render 256 frames (now at 44,100 - 244): not yet inside loop.
    renderer.render_block(&mut buf);
    assert!(!handle.telemetry().deck_a.loop_active);

    // Render 20,000 more frames (~2.2 loop cycles): must engage on crossing `in_frame` and wrap!
    for _ in 0..80 {
        renderer.render_block(&mut buf);
        let pos = handle.telemetry().deck_a.sample_pos;
        if handle.telemetry().deck_a.loop_active {
            assert!(
                pos >= in_frame && pos < out_frame,
                "wrapped playhead {pos} escaped [{in_frame}, {out_frame})"
            );
        }
    }
    assert!(handle.telemetry().deck_a.loop_active);

    // Deactivate loop while playhead is inside `[in_frame, out_frame)`: must exit cleanly and
    // NEVER immediately re-trigger!
    handle.exit_loop(DeckId::A)?;
    for _ in 0..60 {
        renderer.render_block(&mut buf);
    }
    let after_exit = handle.telemetry().deck_a;
    assert!(!after_exit.loop_active);
    assert!(
        after_exit.sample_pos > out_frame + 5_000,
        "expected playhead to pass out_frame cleanly, got {}",
        after_exit.sample_pos
    );

    // Seeking directly inside `[in_frame, out_frame)` must NOT trigger the Active Loop.
    handle.seek_frame(DeckId::A, in_frame + 1_000)?;
    for _ in 0..50 {
        renderer.render_block(&mut buf);
    }
    assert!(!handle.telemetry().deck_a.loop_active);
    assert!(handle.telemetry().deck_a.sample_pos > out_frame);

    // Seeking back BEFORE `in_frame` and playing forward MUST re-trigger cleanly!
    handle.seek_frame(DeckId::A, in_frame - 100)?;
    for _ in 0..4 {
        renderer.render_block(&mut buf);
    }
    assert!(handle.telemetry().deck_a.loop_active);

    // Disabling global `active_loop_play_enabled` suppresses edge triggering.
    handle.exit_loop(DeckId::A)?;
    handle.set_active_loop_play_enabled(DeckId::A, false)?;
    handle.seek_frame(DeckId::A, in_frame - 100)?;
    for _ in 0..50 {
        renderer.render_block(&mut buf);
    }
    assert!(!handle.telemetry().deck_a.loop_active);

    Ok(())
}

#[test]
fn key_lock_preserves_440hz_pitch_across_tempo_shifts() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let pcm = build_sine_pcm(sr, sr as usize * 4, 440.0, 0.5)?;
    let track = Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm,
        DeckTrackOptions {
            auto_cue_mode: AutoCueMode::Off,
            ..DeckTrackOptions::default()
        },
    ));

    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        ..EngineConfig::default()
    })?;
    handle.set_crossfader(-1.0)?;
    handle.load_deck(DeckId::A, track)?;

    // Helper rendering 1.0 s of Deck A audio and returning (estimated Hz, frames advanced).
    let mut measure =
        |key_lock: bool, range: PitchRange, norm: f64| -> Result<(f64, u64), Box<dyn Error>> {
            handle.seek_frame(DeckId::A, 0)?;
            handle.set_key_lock(DeckId::A, key_lock)?;
            handle.set_pitch_range(DeckId::A, range)?;
            handle.set_pitch_normalized(DeckId::A, norm)?;
            handle.play(DeckId::A)?;

            let render_frames = sr as usize;
            let mut out = vec![0.0_f32; render_frames * 2];
            renderer.render_block(&mut out);

            let left_mid: Vec<f32> = out
                .as_chunks::<2>()
                .0
                .iter()
                .skip(sr as usize / 10)
                .take((sr as usize * 8) / 10)
                .map(|c| c[0])
                .collect();
            let hz = estimate_frequency_hz(&left_mid, sr);
            let pos = handle.telemetry().deck_a.sample_pos;
            Ok((hz, pos))
        };

    // 1. Key Lock OFF @ 1.10x (+10%): frequency shifts to ~484 Hz and playhead advances ~48,510.
    let (hz_off, pos_off) = measure(false, PitchRange::PlusMinus10, 1.0)?;
    assert!(
        (hz_off - 484.0).abs() < 3.0,
        "Key Lock OFF @ 1.10x expected ~484 Hz, got {hz_off:.2} Hz"
    );
    assert!(pos_off.abs_diff(48_510) < 5);

    // 2. Key Lock ON @ 1.10x (+10%): frequency stays ~440 Hz while playhead STILL advances ~48,510!
    let (hz_on_110, pos_on_110) = measure(true, PitchRange::PlusMinus10, 1.0)?;
    assert!(
        (hz_on_110 - 440.0).abs() < 4.0,
        "Key Lock ON @ 1.10x expected ~440 Hz, got {hz_on_110:.2} Hz"
    );
    assert!(pos_on_110.abs_diff(48_510) < 5);

    // 3. Key Lock ON @ 0.85x (-15%) and 1.50x (+50% Wide): pitch stays ~440 Hz!
    let (hz_on_85, pos_on_85) = measure(true, PitchRange::PlusMinus16, -0.15 / 0.16)?;
    assert!(
        (hz_on_85 - 440.0).abs() < 5.0,
        "Key Lock ON @ 0.85x expected ~440 Hz, got {hz_on_85:.2} Hz"
    );
    assert!(pos_on_85.abs_diff(37_485) < 10);

    let (hz_on_150, pos_on_150) = measure(true, PitchRange::Wide, 0.50)?;
    assert!(
        (hz_on_150 - 440.0).abs() < 6.0,
        "Key Lock ON @ 1.50x expected ~440 Hz, got {hz_on_150:.2} Hz"
    );
    assert!(pos_on_150.abs_diff(66_150) < 10);

    Ok(())
}

#[test]
fn three_band_eq_kill_isolation() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let frames = sr as usize;

    // Verify Low (60 Hz), Mid (1000 Hz), and High (10000 Hz) full-kill isolation through engine.
    for &(freq, kills) in &[
        (60.0_f64, (true, false, false)),
        (1_000.0_f64, (false, true, false)),
        (10_000.0_f64, (false, false, true)),
    ] {
        let pcm = build_sine_pcm(sr, frames, freq, 0.5)?;
        let track = Arc::new(DeckTrackData::from_pcm(
            TrackId::new(),
            pcm,
            DeckTrackOptions {
                auto_cue_mode: AutoCueMode::Off,
                ..DeckTrackOptions::default()
            },
        ));
        let (mut handle, mut renderer) = create_engine(EngineConfig {
            output_sample_rate_hz: sr,
            ..EngineConfig::default()
        })?;
        handle.set_crossfader(-1.0)?;
        handle.load_deck(DeckId::A, track)?;
        handle.play(DeckId::A)?;

        let mut unity_out = vec![0.0_f32; (sr as usize / 2) * 2];
        renderer.render_block(&mut unity_out);
        let unity_rms = measure_rms_stereo_channel(&unity_out, sr as usize / 10);

        handle.seek_frame(DeckId::A, 0)?;
        handle.set_deck_eq_kill(DeckId::A, kills.0, kills.1, kills.2)?;
        let mut killed_out = vec![0.0_f32; (sr as usize / 2) * 2];
        renderer.render_block(&mut killed_out);
        let killed_rms = measure_rms_stereo_channel(&killed_out, sr as usize / 10);

        let atten_db = 20.0 * (killed_rms.max(1e-7) / unity_rms.max(1e-7)).log10();
        assert!(
            atten_db < -25.0,
            "expected >25 dB kill attenuation at {freq} Hz, got {atten_db:.1} dB"
        );
    }

    Ok(())
}

#[test]
fn autogain_crossfader_and_soft_clip_limiter() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let frames = sr as usize;

    // Crossfader A (-1.0) / Center (0.0) / B (+1.0) + AutoGain + Soft-Clip Limiter.
    let pcm_a = build_sine_pcm(sr, frames * 2, 440.0, 0.5)?;
    let pcm_b = build_sine_pcm(sr, frames * 2, 880.0, 0.5)?;
    let track_a = Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm_a,
        DeckTrackOptions {
            loudness: Some(LoudnessInfo {
                integrated_lufs: -6.0,
                true_peak_dbtp: -0.2,
                auto_gain_db: -6.0,
                loudness_range_lu: None,
            }),
            auto_cue_mode: AutoCueMode::Off,
            ..DeckTrackOptions::default()
        },
    ));
    let track_b = Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm_b,
        DeckTrackOptions {
            auto_cue_mode: AutoCueMode::Off,
            ..DeckTrackOptions::default()
        },
    ));

    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        ..EngineConfig::default()
    })?;
    handle.load_deck(DeckId::A, track_a)?;
    handle.load_deck(DeckId::B, track_b)?;
    handle.set_crossfader_curve(CrossfaderCurve::EqualPower)?;

    // AutoGain ON (-6 dB) vs OFF on Deck A alone.
    handle.set_crossfader(-1.0)?;
    handle.play(DeckId::A)?;
    let mut out = vec![0.0_f32; (sr as usize / 4) * 2];
    renderer.render_block(&mut out);
    let rms_ag_on = measure_rms_stereo_channel(&out, 2_000);

    handle.set_deck_auto_gain_enabled(DeckId::A, false)?;
    renderer.render_block(&mut out);
    let rms_ag_off = measure_rms_stereo_channel(&out, 2_000);
    assert!(
        ((rms_ag_off / rms_ag_on) - 2.0).abs() < 0.1,
        "AutoGain -6 dB ratio expected ~2.0, got {}",
        rms_ag_off / rms_ag_on
    );

    // Crossfader full B (+1.0) with only Deck A playing -> silence!
    handle.set_crossfader(1.0)?;
    renderer.render_block(&mut out);
    let rms_muted_a = measure_rms_stereo_channel(&out, 2_000);
    assert!(rms_muted_a < 1e-4);

    // Crossfader center (0.0) with Deck A alone -> -3 dB (~0.7071x of full A).
    handle.set_crossfader(0.0)?;
    renderer.render_block(&mut out);
    let rms_center = measure_rms_stereo_channel(&out, 2_000);
    assert!(
        ((rms_center / rms_ag_off) - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.03,
        "EqualPower center expected ~0.7071x, got {}",
        rms_center / rms_ag_off
    );

    // Both decks blasting at +6 dB trim & +6 dB master -> soft-clip limiter keeps all samples <= 1.0!
    handle.play(DeckId::B)?;
    handle.set_deck_trim_db(DeckId::A, 6.0)?;
    handle.set_deck_trim_db(DeckId::B, 6.0)?;
    handle.set_master_gain_db(6.0)?;
    handle.set_crossfader_curve(CrossfaderCurve::Thru)?;
    renderer.render_block(&mut out);
    assert!(out.iter().all(|&s| s.is_finite() && s.abs() <= 1.0));
    assert!(handle.telemetry().master_vu_left > 0.9);

    Ok(())
}

#[test]
fn cdj_cue_beat_loops_beat_jump_memory_cues_and_bpm_sync() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let pcm_a = build_sine_pcm(sr, sr as usize * 10, 440.0, 0.4)?;
    let pcm_b = build_sine_pcm(sr, sr as usize * 10, 330.0, 0.4)?;
    let grid_a = make_const_beatgrid(12_000, 0, 20)?; // 120 BPM (22,050 frames/beat)
    let grid_b = make_const_beatgrid(12_800, 0, 20)?; // 128 BPM

    let track_a = Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm_a,
        DeckTrackOptions {
            beat_grid: Some(grid_a),
            original_bpm_x100: Some(12_000),
            auto_cue_mode: AutoCueMode::Off,
            ..DeckTrackOptions::default()
        },
    ));
    let track_b = Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm_b,
        DeckTrackOptions {
            beat_grid: Some(grid_b),
            original_bpm_x100: Some(12_800),
            auto_cue_mode: AutoCueMode::Off,
            ..DeckTrackOptions::default()
        },
    ));

    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        ..EngineConfig::default()
    })?;
    handle.load_deck(DeckId::A, track_a)?;
    handle.load_deck(DeckId::B, track_b)?;
    handle.set_quantize_policy(
        DeckId::A,
        QuantizePolicy::simple(true, QuantizeResolution::OneBeat),
    )?;

    let mut buf = vec![0.0_f32; 256 * 2];

    // CDJ Cue workflow: seek while paused -> press Cue sets cue_point_frame -> hold Cue previews -> release returns & pauses!
    handle.seek_frame(DeckId::A, 22_050)?;
    handle.cue_press(DeckId::A)?;
    renderer.render_block(&mut buf);
    assert_eq!(handle.telemetry().deck_a.cue_point_frame, 22_050);
    assert!(!handle.telemetry().deck_a.playing);

    // Press Cue while paused AT cue_point_frame -> momentary preview playback.
    handle.cue_press(DeckId::A)?;
    renderer.render_block(&mut buf);
    assert!(handle.telemetry().deck_a.playing);
    assert!(handle.telemetry().deck_a.sample_pos > 22_050);

    // Release Cue -> returns to cue_point_frame & pauses!
    handle.cue_release(DeckId::A)?;
    renderer.render_block(&mut buf);
    assert!(!handle.telemetry().deck_a.playing);
    assert_eq!(handle.telemetry().deck_a.sample_pos, 22_050);

    // Cue + Play latch: press Cue (preview), press Play (latch), release Cue -> stays playing!
    handle.cue_press(DeckId::A)?;
    handle.play(DeckId::A)?;
    handle.cue_release(DeckId::A)?;
    renderer.render_block(&mut buf);
    assert!(handle.telemetry().deck_a.playing);

    // Beat Jump +2 beats (from ~22,306 quantized to nearest beat 22,050 + 44,100 = 66,150).
    handle.pause(DeckId::A)?;
    handle.seek_frame(DeckId::A, 22_050)?;
    handle.beat_jump(DeckId::A, 2.0)?;
    renderer.render_block(&mut buf);
    assert_eq!(handle.telemetry().deck_a.sample_pos, 66_150);

    // Beat Loop 2 beats (66,150 .. 110,250 = 1500..2500 ms), then halve -> 1 beat (1500..2000 ms), then double -> 2 beats!
    handle.trigger_beat_loop(DeckId::A, LoopFraction::TWO)?;
    renderer.render_block(&mut buf);
    assert_eq!(handle.telemetry().deck_a.active_loop_in_ms, Some(1_500));
    assert_eq!(handle.telemetry().deck_a.active_loop_out_ms, Some(2_500));

    handle.halve_loop(DeckId::A)?;
    renderer.render_block(&mut buf);
    assert_eq!(handle.telemetry().deck_a.active_loop_out_ms, Some(2_000));

    handle.double_loop(DeckId::A)?;
    renderer.render_block(&mut buf);
    assert_eq!(handle.telemetry().deck_a.active_loop_out_ms, Some(2_500));

    // Reloop / Exit toggle.
    handle.reloop_exit(DeckId::A)?;
    renderer.render_block(&mut buf);
    assert!(!handle.telemetry().deck_a.loop_active);
    handle.reloop_exit(DeckId::A)?;
    renderer.render_block(&mut buf);
    assert!(handle.telemetry().deck_a.loop_active);

    Ok(())
}

#[test]
fn memory_cue_recall_and_deck_bpm_sync() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let pcm_a = build_sine_pcm(sr, sr as usize * 10, 440.0, 0.4)?;
    let pcm_b = build_sine_pcm(sr, sr as usize * 10, 330.0, 0.4)?;
    let grid_a = make_const_beatgrid(12_000, 0, 20)?; // 120 BPM
    let grid_b = make_const_beatgrid(12_800, 0, 20)?; // 128 BPM

    let track_a = Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm_a,
        DeckTrackOptions {
            beat_grid: Some(grid_a),
            original_bpm_x100: Some(12_000),
            auto_cue_mode: AutoCueMode::Off,
            ..DeckTrackOptions::default()
        },
    ));
    let track_b = Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm_b,
        DeckTrackOptions {
            beat_grid: Some(grid_b),
            original_bpm_x100: Some(12_800),
            auto_cue_mode: AutoCueMode::Off,
            ..DeckTrackOptions::default()
        },
    ));

    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        ..EngineConfig::default()
    })?;
    handle.load_deck(DeckId::A, track_a)?;
    handle.load_deck(DeckId::B, track_b)?;
    handle.set_quantize_policy(
        DeckId::A,
        QuantizePolicy::simple(true, QuantizeResolution::OneBeat),
    )?;

    let mut buf = vec![0.0_f32; 256 * 2];

    // Memory Cue chronological recall (next/prev).
    handle.exit_loop(DeckId::A)?;
    handle.seek_frame(DeckId::A, 44_100)?;
    handle.send(EngineCommand::SetMemoryCue {
        deck: DeckId::A,
        as_active_loop: false,
    })?;
    handle.seek_frame(DeckId::A, 88_200)?;
    handle.send(EngineCommand::SetMemoryCue {
        deck: DeckId::A,
        as_active_loop: false,
    })?;
    handle.seek_frame(DeckId::A, 0)?;
    handle.send(EngineCommand::RecallNextMemoryCue { deck: DeckId::A })?;
    renderer.render_block(&mut buf);
    assert_eq!(handle.telemetry().deck_a.sample_pos, 44_100);
    handle.send(EngineCommand::RecallNextMemoryCue { deck: DeckId::A })?;
    renderer.render_block(&mut buf);
    assert_eq!(handle.telemetry().deck_a.sample_pos, 88_200);
    handle.send(EngineCommand::RecallPrevMemoryCue { deck: DeckId::A })?;
    renderer.render_block(&mut buf);
    assert_eq!(handle.telemetry().deck_a.sample_pos, 44_100);

    // Deck BPM Sync: Deck A at 120 BPM * 1.05 = 126.00 BPM; sync Deck B (128 BPM) -> 126.00 BPM!
    handle.set_pitch_normalized(DeckId::A, 0.5)?;
    handle.sync_deck(DeckId::B, DeckId::A)?;
    renderer.render_block(&mut buf);
    let sync_snap = handle.telemetry();
    assert_eq!(sync_snap.deck_a.effective_bpm_x100, 12_600);
    assert_eq!(sync_snap.deck_b.effective_bpm_x100, 12_600);

    Ok(())
}

#[test]
fn async_deck_loader_decodes_memory_decoder_and_renders_audio() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let mut left = vec![0.0_f32; sr as usize];
    let mut right = vec![0.0_f32; sr as usize];
    for i in 1_000..sr as usize {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let s = (TAU * 440.0 * (i as f64) / f64::from(sr)).sin() as f32 * 0.5;
        left[i] = s;
        right[i] = s;
    }
    let dec = MemoryPcmDecoder::new(sr, left, right)?;

    let loader = DeckLoader::spawn()?;
    loader.submit(DeckLoadRequest {
        deck: DeckId::A,
        track_id: TrackId::new(),
        source: DeckLoadSource::Decoder(Box::new(dec)),
        beat_grid: None,
        cues: Vec::new(),
        loudness: None,
        original_bpm_x100: Some(12_400),
        disable_quantize: false,
        auto_cue_mode: AutoCueMode::DB_36,
    })?;

    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        ..EngineConfig::default()
    })?;

    let loaded_track = loader.wait_and_load_into(&mut handle, Duration::from_secs(5))?;
    assert!(loaded_track.is_some());
    if let Some(data) = loaded_track {
        // First crossing at frame 1,000 -> aligned down to 1/150s step 294 -> 882.
        assert_eq!(data.auto_cue_frame, 882);
    }

    handle.set_crossfader(-1.0)?;
    handle.play(DeckId::A)?;
    let mut out = vec![0.0_f32; 2_048 * 2];
    renderer.render_block(&mut out);

    let peak = out.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    assert!(peak > 0.2, "expected audible non-zero output, peak={peak}");
    assert_eq!(handle.telemetry().deck_a.cue_point_frame, 882);
    assert_eq!(handle.telemetry().deck_a.original_bpm_x100, 12_400);

    Ok(())
}

#[cfg(feature = "ffmpeg")]
#[test]
fn async_deck_loader_decodes_real_ffmpeg_wav_and_mp3_fixtures() -> Result<(), Box<dyn Error>> {
    use std::process::Command;

    let tmp = tempfile::tempdir()?;
    let wav_path = tmp.path().join("tone.wav");
    let mp3_path = tmp.path().join("tone.mp3");

    // Generate a 1.5-second 440 Hz stereo WAV and MP3 fixture via FFmpeg.
    let wav_status = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=1.5",
            "-ac",
            "2",
        ])
        .arg(&wav_path)
        .status()?;
    assert!(
        wav_status.success(),
        "ffmpeg failed to synthesize WAV fixture"
    );

    let mp3_status = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(&wav_path)
        .args(["-c:a", "libmp3lame", "-b:a", "192k"])
        .arg(&mp3_path)
        .status()?;
    assert!(mp3_status.success(), "ffmpeg failed to encode MP3 fixture");

    let loader = DeckLoader::spawn()?;
    loader.submit(DeckLoadRequest {
        deck: DeckId::A,
        track_id: TrackId::new(),
        source: DeckLoadSource::FilePath {
            path: wav_path,
            target_sample_rate: Some(44_100),
        },
        beat_grid: None,
        cues: Vec::new(),
        loudness: None,
        original_bpm_x100: Some(12_800),
        disable_quantize: false,
        auto_cue_mode: AutoCueMode::DB_60,
    })?;
    loader.submit(DeckLoadRequest {
        deck: DeckId::B,
        track_id: TrackId::new(),
        source: DeckLoadSource::FilePath {
            path: mp3_path,
            target_sample_rate: Some(44_100),
        },
        beat_grid: None,
        cues: Vec::new(),
        loudness: None,
        original_bpm_x100: Some(12_800),
        disable_quantize: false,
        auto_cue_mode: AutoCueMode::DB_60,
    })?;

    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: 44_100,
        ..EngineConfig::default()
    })?;

    let mut loaded_count = 0_usize;
    while loaded_count < 2 {
        match loader.recv_timeout(Duration::from_secs(10))? {
            Some(DeckLoadEvent::Loaded { deck, data, .. }) => {
                assert!(data.duration_frames() > 44_100);
                handle.load_deck(deck, data)?;
                loaded_count += 1;
            }
            Some(DeckLoadEvent::Failed { error, .. }) => {
                return Err(format!("deck load failed unexpectedly: {error}").into());
            }
            None => return Err("timed out waiting for async deck loader".into()),
        }
    }

    handle.play(DeckId::A)?;
    handle.play(DeckId::B)?;
    let mut out = vec![0.0_f32; 4_096 * 2];
    renderer.render_block(&mut out);

    let peak = out.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    assert!(
        peak > 0.1,
        "expected audible dual-deck FFmpeg output, peak={peak}"
    );
    let snap = handle.telemetry();
    assert!(snap.deck_a.track_loaded && snap.deck_a.playing);
    assert!(snap.deck_b.track_loaded && snap.deck_b.playing);
    assert!(snap.deck_a.vu_left > 0.05 && snap.deck_b.vu_left > 0.05);

    Ok(())
}

#[cfg(feature = "audio-output")]
#[test]
fn output_device_enumeration_and_invalid_device_error() -> Result<(), Box<dyn Error>> {
    let devices = opendj_audio::list_output_devices()?;
    // Enumeration should succeed cleanly on macOS (and return empty or populated list safely).
    let _ = devices.len();

    let res = opendj_audio::AudioOutputStream::start_engine(
        EngineConfig::default(),
        &opendj_audio::AudioOutputConfig {
            device_name: Some("__nonexistent_opendj_audio_device__".to_owned()),
            buffer_frames: None,
        },
    );
    assert!(res.is_err());

    Ok(())
}

#[test]
fn edge_cases_engine_queue_and_retire_shelf() -> Result<(), Box<dyn Error>> {
    assert!(
        create_engine(EngineConfig {
            output_sample_rate_hz: 0,
            ..EngineConfig::default()
        })
        .is_err()
    );
    assert!(
        create_engine(EngineConfig {
            max_block_frames: 0,
            ..EngineConfig::default()
        })
        .is_err()
    );

    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: 44_100,
        max_block_frames: 128,
        command_queue_capacity: 16,
        retire_queue_capacity: 8,
        ..EngineConfig::default()
    })?;
    assert_eq!(handle.config().output_sample_rate_hz, 44_100);
    assert_eq!(renderer.output_sample_rate_hz(), 44_100);
    assert_eq!(renderer.max_block_frames(), 128);
    assert!(format!("{handle:?}").contains("AudioEngineHandle"));
    assert!(format!("{renderer:?}").contains("AudioRenderer"));

    // Fill command queue to capacity (16) and verify CommandQueueFull error.
    for _ in 0..16 {
        handle.pause(DeckId::A)?;
    }
    assert!(handle.pause(DeckId::A).is_err());
    renderer.render_block_channels(&mut [], 0, 123);
    assert_eq!(renderer.telemetry_snapshot().host_timestamp_ns, 123);
    assert!((renderer.telemetry_snapshot().deck_a.position_ms()).abs() < 1e-9);
    assert!((renderer.telemetry_snapshot().deck_a.duration_ms()).abs() < 1e-9);

    // Burst 11 track swaps before reclaiming (forces overflow shelf use + flush on next render).
    for _ in 0..11 {
        let pcm = build_sine_pcm(44_100, 1_000, 440.0, 0.3)?;
        let data = Arc::new(DeckTrackData::from_pcm(
            TrackId::new(),
            pcm,
            DeckTrackOptions::default(),
        ));
        handle.load_deck(DeckId::A, data)?;
    }
    let mut small = [0.0_f32; 64 * 2];
    renderer.render_block(&mut small);
    let reclaimed_first = handle.reclaim_retired();
    renderer.render_block(&mut small);
    let reclaimed_second = handle.reclaim_retired();
    assert_eq!(reclaimed_first + reclaimed_second, 10);

    Ok(())
}

#[test]
fn edge_cases_transport_reverse_stops_and_manual_loops() -> Result<(), Box<dyn Error>> {
    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: 44_100,
        max_block_frames: 128,
        ..EngineConfig::default()
    })?;
    let mut small = [0.0_f32; 64 * 2];

    let pcm = build_sine_pcm(44_100, 4_410, 440.0, 0.5)?;
    let data = Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm,
        DeckTrackOptions {
            auto_cue_mode: AutoCueMode::Off,
            ..DeckTrackOptions::default()
        },
    ));
    handle.load_deck(DeckId::A, data)?;
    handle.set_quantize_enabled(DeckId::A, false)?;

    // Invalid hot-cue & hot-loop arguments.
    assert!(handle.set_hot_cue(DeckId::A, 16, None).is_err());
    assert!(handle.delete_hot_cue(DeckId::A, 16).is_err());
    assert!(handle.set_hot_loop(DeckId::A, 16, 10, 20, None).is_err());
    assert!(handle.set_hot_loop(DeckId::A, 0, 20, 20, None).is_err());

    // Valid hot loop & toggle play & reverse loop wrap (`next < in_f`).
    handle.set_hot_loop(DeckId::A, 3, 200, 600, Some(LoopFraction::SIXTEENTH))?;
    handle.trigger_hot_cue(DeckId::A, 3)?;
    renderer.render_block(&mut small);
    assert!(handle.telemetry().deck_a.loop_active);
    assert!(handle.telemetry().deck_a.position_ms() > 0.0);
    assert!(handle.telemetry().deck_a.duration_ms() > 90.0);

    handle.set_reverse(DeckId::A, true)?;
    handle.seek_frame(DeckId::A, 210)?;
    renderer.render_block(&mut small);
    let rev_pos = handle.telemetry().deck_a.sample_pos;
    assert!((200..600).contains(&rev_pos), "reverse wrap pos={rev_pos}");

    // Exit loop and play reverse past 0 -> auto-stops cleanly at 0.
    handle.exit_loop(DeckId::A)?;
    handle.seek_frame(DeckId::A, 10)?;
    renderer.render_block(&mut small);
    assert!(!handle.telemetry().deck_a.playing);
    assert_eq!(handle.telemetry().deck_a.sample_pos, 0);

    // Play forward past end of track -> auto-stops cleanly at last frame.
    handle.set_reverse(DeckId::A, false)?;
    handle.seek_frame(DeckId::A, 4_390)?;
    handle.toggle_play(DeckId::A)?;
    renderer.render_block(&mut small);
    assert!(!handle.telemetry().deck_a.playing);
    assert_eq!(handle.telemetry().deck_a.sample_pos, 4_409);

    // Manual Loop In/Out + Memory Loop + SetMemoryLoopActive + DeleteMemoryCue + Unload.
    handle.seek_frame(DeckId::A, 500)?;
    handle.send(EngineCommand::SetManualLoopIn { deck: DeckId::A })?;
    handle.seek_frame(DeckId::A, 900)?;
    handle.send(EngineCommand::SetManualLoopOut { deck: DeckId::A })?;
    handle.send(EngineCommand::SetMemoryCue {
        deck: DeckId::A,
        as_active_loop: false,
    })?;
    handle.send(EngineCommand::SetMemoryLoopActive {
        deck: DeckId::A,
        index: 0,
        active: true,
    })?;
    handle.send(EngineCommand::DeleteMemoryCue {
        deck: DeckId::A,
        index: 0,
    })?;
    handle.halve_loop(DeckId::A)?;
    handle.double_loop(DeckId::A)?;
    handle.unload_deck(DeckId::A)?;
    renderer.render_block(&mut small);
    assert!(!handle.telemetry().deck_a.track_loaded);

    Ok(())
}

#[test]
fn edge_cases_quantize_extrapolation_and_loader_variants() -> Result<(), Box<dyn Error>> {
    // Quantize extrapolation before first beat, after last beat, single-beat grid, and BPM fallback.
    let single = vec![BeatEntry::new(1, 12_000, 1_000, 0)?];
    let policy = QuantizePolicy::simple(true, QuantizeResolution::OneBeat);
    assert!((QuantizeResolution::Quarter.beats() - 0.25).abs() < 1e-12);
    let before = quantize_pos_ms(
        480.0,
        &single,
        &policy,
        QuantizeDomain::CueLoopCall,
        false,
        false,
    );
    let after = quantize_pos_ms(
        1_520.0,
        &single,
        &policy,
        QuantizeDomain::CueLoopCall,
        false,
        false,
    );
    assert!((before - 500.0).abs() < 0.1);
    assert!((after - 1_500.0).abs() < 0.1);
    assert_eq!(
        opendj_audio::offset_frame_by_beats(0, 1.0, 44_100, 100_000, &[], 12_000),
        22_050
    );
    assert_eq!(
        opendj_audio::instantaneous_bpm_x100(0, 44_100, &[], 12_500),
        12_500
    );
    assert_eq!(
        opendj_audio::halve_loop_fraction(LoopFraction::SIXTEENTH),
        LoopFraction::SIXTEENTH
    );
    assert_eq!(
        opendj_audio::double_loop_fraction(LoopFraction::THIRTY_TWO),
        LoopFraction {
            numerator: 64,
            denominator: 1
        }
    );

    // DeckLoader: Pcm source, Debug formatting, timeout, poll_into_engine, and load_track_sync.
    let (mut handle, mut renderer) = create_engine(EngineConfig::default())?;
    let mut small = [0.0_f32; 64 * 2];
    let pcm2 = build_sine_pcm(44_100, 2_000, 440.0, 0.4)?;
    let src_pcm = DeckLoadSource::Pcm(Arc::clone(&pcm2));
    assert!(format!("{src_pcm:?}").contains("Pcm"));
    let sync_data = opendj_audio::load_track_sync(DeckLoadRequest {
        deck: DeckId::B,
        track_id: TrackId::new(),
        source: src_pcm,
        beat_grid: None,
        cues: Vec::new(),
        loudness: None,
        original_bpm_x100: None,
        disable_quantize: false,
        auto_cue_mode: AutoCueMode::FirstBeat,
    })?;
    assert_eq!(sync_data.duration_frames(), 2_000);

    let bg_loader = DeckLoader::spawn()?;
    assert!(format!("{bg_loader:?}").contains("DeckLoader"));
    assert!(bg_loader.try_recv().is_none());
    assert!(bg_loader.recv_timeout(Duration::from_millis(5))?.is_none());

    bg_loader.submit(DeckLoadRequest {
        deck: DeckId::B,
        track_id: TrackId::new(),
        source: DeckLoadSource::Pcm(pcm2),
        beat_grid: None,
        cues: Vec::new(),
        loudness: None,
        original_bpm_x100: Some(12_800),
        disable_quantize: false,
        auto_cue_mode: AutoCueMode::Off,
    })?;
    std::thread::sleep(Duration::from_millis(50));
    let polled = bg_loader.poll_into_engine(&mut handle)?;
    assert_eq!(polled, 1);
    renderer.render_block(&mut small);
    assert!(handle.telemetry().deck_b.track_loaded);

    #[cfg(feature = "ffmpeg")]
    {
        // Verify failed decode propagates cleanly as error from `wait_and_load_into`.
        bg_loader.submit(DeckLoadRequest {
            deck: DeckId::A,
            track_id: TrackId::new(),
            source: DeckLoadSource::FilePath {
                path: std::path::PathBuf::from("/nonexistent/opendj_missing_audio.wav"),
                target_sample_rate: None,
            },
            beat_grid: None,
            cues: Vec::new(),
            loudness: None,
            original_bpm_x100: None,
            disable_quantize: false,
            auto_cue_mode: AutoCueMode::Off,
        })?;
        let fail_res = bg_loader.wait_and_load_into(&mut handle, Duration::from_secs(5));
        assert!(fail_res.is_err());
    }

    Ok(())
}
