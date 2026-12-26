//! Strict real-time zero-allocation & zero-deallocation verification harness (`assert_no_alloc`).
//!
//! This standalone integration test binary installs [`assert_no_alloc::AllocDisabler`] as the
//! global allocator (with `default-features = false` so enforcement remains active in release
//! builds as well as debug builds). Any heap allocation OR deallocation inside
//! [`AudioRenderer::render_block*`] immediately aborts the test process.

use std::error::Error;
use std::f32::consts::TAU;
use std::sync::Arc;

use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use opendj_audio::{
    AutoCueMode, AutomatableParam, CrossfaderCurve, DeckId, DeckTrackData, DeckTrackOptions,
    EngineCommand, EngineConfig, EqBand, PitchRange, QuantizePolicy, QuantizeResolution, RampCurve,
    RampDuration, ScheduledAction, TriggerWhen, UndoPlayheadMode, VOICE_DUCK_GROUP_ID,
    create_engine,
};
use opendj_core::{
    BeatAnalysisMode, BeatEntry, BeatGrid, Cue, CueSlot, LoopFraction, LoudnessInfo, TrackId,
};
use opendj_decode::{MemoryPcmDecoder, decode_all_from_decoder};

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

fn make_sine_track(
    sr: u32,
    frames: usize,
    freq_hz: f32,
    bpm_x100: u16,
    cues: Vec<Cue>,
) -> Result<Arc<DeckTrackData>, Box<dyn Error>> {
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    #[allow(clippy::cast_precision_loss)]
    let sr_f = sr as f32;
    for i in 0..frames {
        #[allow(clippy::cast_precision_loss)]
        let s = (TAU * freq_hz * (i as f32) / sr_f).sin() * 0.5;
        left.push(s);
        right.push(s);
    }
    let mut dec = MemoryPcmDecoder::new(sr, left, right)?;
    let pcm = Arc::new(decode_all_from_decoder(&mut dec)?);

    let bpm = f64::from(bpm_x100) / 100.0;
    let beat_us = (60_000_000.0 / bpm).round();
    let mut entries = Vec::new();
    for i in 0_usize..32 {
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let ts_us = ((i as f64) * beat_us).round() as u64;
        let beat_num = u16::try_from((i % 4) + 1).unwrap_or(1);
        entries.push(BeatEntry::from_timestamp_us(beat_num, bpm_x100, ts_us)?);
    }
    let beat_grid = BeatGrid::new(BeatAnalysisMode::Normal, entries)?;

    Ok(Arc::new(DeckTrackData::from_pcm(
        TrackId::new(),
        pcm,
        DeckTrackOptions {
            beat_grid: Some(beat_grid),
            cues,
            loudness: Some(LoudnessInfo {
                integrated_lufs: -9.0,
                true_peak_dbtp: -0.5,
                auto_gain_db: -1.5,
                loudness_range_lu: Some(4.0),
            }),
            original_bpm_x100: Some(bpm_x100),
            disable_quantize: false,
            auto_cue_mode: AutoCueMode::Off,
        },
    )))
}

fn make_cue(slot: CueSlot, in_ms: u32, out_ms: Option<u32>, active_loop: bool) -> Cue {
    Cue {
        slot,
        is_active_loop: active_loop,
        in_time_ms: in_ms,
        in_time_us: 0,
        out_time_ms: out_ms,
        out_time_us: 0,
        color: None,
        comment: String::new(),
        loop_fraction: out_ms.map(|_| LoopFraction::ONE),
        in_seek_info: None,
        out_seek_info: None,
        mpeg_info: None,
    }
}

#[allow(clippy::too_many_lines)]
#[test]
fn rt_render_block_zero_alloc_across_all_dual_deck_operations() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        max_block_frames: 512,
        command_queue_capacity: 256,
        retire_queue_capacity: 64,
        loopback_capacity_frames: 8_192,
        aux_monitor_capacity_frames: 16_384,
    })?;
    let telemetry_reader = handle.telemetry_reader();
    let mut loopback = handle
        .take_loopback_reader()
        .ok_or("expected loopback reader")?;
    loopback.set_enabled(true);
    let mut aux_writer = handle
        .take_aux_monitor_writer()
        .ok_or("expected aux monitor writer")?;
    let aux_tone = vec![0.1_f32; 4_096];
    let _ = aux_writer.push_mono(&aux_tone);

    let cues_a = vec![
        make_cue(CueSlot::Hot(0), 500, None, false),
        make_cue(CueSlot::Hot(1), 1_000, Some(1_500), false),
        make_cue(CueSlot::Memory, 200, Some(400), true), // Active Loop @ 200..400 ms
        make_cue(CueSlot::Memory, 2_000, None, false),
    ];
    let primary_track = make_sine_track(sr, 44_100 * 4, 440.0, 12_000, cues_a)?;
    let secondary_track = make_sine_track(sr, 44_100 * 4, 330.0, 12_800, Vec::new())?;

    handle.load_deck(DeckId::A, primary_track)?;
    handle.load_deck(DeckId::B, secondary_track)?;
    handle.play(DeckId::A)?;
    handle.play(DeckId::B)?;

    // Pre-allocate render buffers outside the real-time region.
    let mut stereo_buf = vec![0.0_f32; 512 * 2];
    let mut big_buf = vec![0.0_f32; 1_024 * 2]; // > max_block_frames to exercise chunking
    let mut quad_buf = vec![0.0_f32; 256 * 4];
    let mut mono_buf = vec![0.0_f32; 256];
    let mut loopback_buf = vec![0.0_f32; 512 * 2];

    // 1. Dual-deck playback with Key Lock OFF + Active Loop edge-trigger & wrap + V1/V2 telemetry.
    for block_idx in 0_u64..45 {
        assert_no_alloc(|| {
            renderer.render_block(&mut stereo_buf);
            let _snap = telemetry_reader.snapshot();
            let _bin_v1 = telemetry_reader.binary_frame();
            let _bin_v2 = telemetry_reader.binary_frame_v2();
        });
        let _ = loopback.read_interleaved(&mut loopback_buf);
        if block_idx == 25 {
            assert!(handle.telemetry().deck_a.loop_active);
        }
    }

    // 2. Phase Vocoder Key Lock ON, ZDF-SVF filter sweeps, phase sync, automation, bpm_glide,
    //    named bookmarks, VOICE_DUCK_GROUP_ID, Take Over, undo, and FlushAuxMonitor.
    handle.exit_loop(DeckId::A)?;
    handle.set_key_lock(DeckId::A, true)?;
    handle.set_key_lock(DeckId::B, true)?;
    handle.set_pitch_range(DeckId::A, PitchRange::PlusMinus16)?;
    handle.set_pitch_normalized(DeckId::A, 0.75)?;
    handle.set_pitch_bend(DeckId::A, 0.03)?;
    handle.sync_deck_phase(DeckId::B, DeckId::A, true, true)?;
    handle.set_deck_trim_db(DeckId::A, 2.0)?;
    handle.set_deck_auto_gain_enabled(DeckId::A, false)?;
    handle.set_deck_eq(DeckId::A, -12.0, 3.0, 6.0)?;
    handle.set_deck_eq_kill(DeckId::B, true, false, false)?;
    handle.set_deck_filter_resonance(DeckId::A, 2.2)?;
    handle.set_deck_filter(DeckId::A, -0.6)?;
    handle.set_deck_fader(DeckId::A, 0.85)?;
    handle.set_crossfader_curve(CrossfaderCurve::SharpScratch)?;
    handle.set_crossfader(0.35)?;
    handle.set_master_gain_db(2.5)?;

    handle.save_named_bookmark(0)?;
    handle.begin_automation_group(1, true)?;
    handle.schedule_ramp(
        1,
        AutomatableParam::DeckFilter(DeckId::A),
        Some(-0.8),
        0.8,
        TriggerWhen::Immediate,
        RampDuration::Millis(80.0),
        RampCurve::SCurve,
    )?;
    handle.schedule_ramp(
        1,
        AutomatableParam::DeckPitchRatio(DeckId::A),
        None,
        1.08,
        TriggerWhen::Immediate,
        RampDuration::Beats {
            clock_deck: DeckId::A,
            beats: 2.0,
        },
        RampCurve::Linear,
    )?;
    handle.schedule_ramp(
        1,
        AutomatableParam::DeckEqLowDb(DeckId::B),
        None,
        0.0,
        TriggerWhen::Immediate,
        RampDuration::Millis(60.0),
        RampCurve::ExponentialDb,
    )?;
    handle.schedule_action(
        1,
        ScheduledAction::HalveLoop { deck: DeckId::A },
        TriggerWhen::NextBeat {
            clock_deck: DeckId::A,
        },
    )?;
    handle.schedule_ramp(
        VOICE_DUCK_GROUP_ID,
        AutomatableParam::MasterMonitorDuckDb,
        None,
        -15.0,
        TriggerWhen::Immediate,
        RampDuration::Millis(50.0),
        RampCurve::SCurve,
    )?;

    for step in 0..20 {
        if step == 5 {
            // Manual Take Over on Deck A filter + aux flush while other ramps continue.
            handle.set_deck_filter(DeckId::A, 0.25)?;
            handle.flush_aux_monitor()?;
        }
        if step == 10 {
            handle.cancel_automation_group(Some(1), true)?;
        }
        if step == 14 {
            handle.undo_last_automation_group(UndoPlayheadMode::KeepRunningPlayhead)?;
        }
        if step == 17 {
            handle.restore_named_bookmark(0, true, UndoPlayheadMode::RestoreExactFrames)?;
        }
        assert_no_alloc(|| {
            renderer.render_block(&mut stereo_buf);
            let _bin_v2 = telemetry_reader.binary_frame_v2();
        });
        let _ = loopback.read_interleaved(&mut loopback_buf);
    }

    // 3. Hot cues, quantized triggers, beat loops, halve/double/reloop, beat jump, CDJ cue, reverse.
    handle.set_quantize_policy(
        DeckId::A,
        QuantizePolicy::simple(true, QuantizeResolution::Quarter),
    )?;
    handle.set_deck_eq_band(DeckId::A, EqBand::Low, -6.0)?;
    handle.trigger_hot_cue(DeckId::A, 0)?;
    handle.set_hot_cue(DeckId::A, 2, None)?;
    handle.trigger_hot_cue(DeckId::A, 1)?; // Hot Loop
    handle.halve_loop(DeckId::A)?;
    handle.double_loop(DeckId::A)?;
    handle.reloop_exit(DeckId::A)?;
    handle.trigger_beat_loop(DeckId::B, LoopFraction::HALF)?;
    handle.beat_jump(DeckId::A, 2.0)?;
    handle.send(EngineCommand::SetMemoryCue {
        deck: DeckId::A,
        as_active_loop: false,
    })?;
    handle.send(EngineCommand::RecallNextMemoryCue { deck: DeckId::A })?;
    handle.send(EngineCommand::RecallPrevMemoryCue { deck: DeckId::A })?;
    handle.cue_press(DeckId::B)?;
    handle.cue_press(DeckId::B)?;
    handle.cue_release(DeckId::B)?;
    handle.set_reverse(DeckId::A, true)?;
    handle.play(DeckId::A)?;
    handle.set_crossfader_curve(CrossfaderCurve::Linear)?;
    handle.set_crossfader(-0.2)?;

    assert_no_alloc(|| {
        renderer.render_block(&mut stereo_buf);
        renderer.render_block(&mut big_buf);
        renderer.render_block_channels(&mut quad_buf, 4, 1_000_000);
        renderer.render_block_channels(&mut mono_buf, 1, 2_000_000);
    });

    // Verify finite non-NaN audio output across all buffers.
    assert!(stereo_buf.iter().all(|s| s.is_finite()));
    assert!(big_buf.iter().all(|s| s.is_finite()));
    assert!(quad_buf.iter().all(|s| s.is_finite()));
    assert!(mono_buf.iter().all(|s| s.is_finite()));

    // Extra channels (2 and 3) in 4-channel output must stay zeroed.
    for frame in quad_buf.as_chunks::<4>().0 {
        assert!((frame[2]).abs() < 1e-9);
        assert!((frame[3]).abs() < 1e-9);
    }

    Ok(())
}

#[test]
fn rt_track_hot_swap_and_unload_never_deallocate_on_audio_thread() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        max_block_frames: 256,
        command_queue_capacity: 64,
        retire_queue_capacity: 16,
        ..EngineConfig::default()
    })?;
    let mut out = vec![0.0_f32; 256 * 2];

    let t1 = make_sine_track(sr, 44_100, 440.0, 12_000, Vec::new())?;
    let t2 = make_sine_track(sr, 44_100, 550.0, 12_400, Vec::new())?;
    let t3 = make_sine_track(sr, 44_100, 660.0, 12_800, Vec::new())?;
    let t4 = make_sine_track(sr, 44_100, 770.0, 13_000, Vec::new())?;

    handle.load_deck(DeckId::A, t1)?;
    handle.play(DeckId::A)?;
    assert_no_alloc(|| renderer.render_block(&mut out));
    assert_eq!(handle.reclaim_retired(), 0);

    // Hot-swap Track 1 -> Track 2 on Deck A: Track 1 must be retired via `retire_tx`, NOT freed!
    handle.load_deck(DeckId::A, t2)?;
    assert_no_alloc(|| renderer.render_block(&mut out));
    assert_eq!(handle.reclaim_retired(), 1);

    // Live cue/metadata update Track 2 -> Track 3 without dropping Track 2 on audio thread.
    handle.update_track_data(DeckId::A, t3)?;
    assert_no_alloc(|| renderer.render_block(&mut out));
    assert_eq!(handle.reclaim_retired(), 1);

    // Burst multiple swaps before reclaiming (exercises both ring buffer and shelf safety).
    handle.load_deck(DeckId::A, t4)?;
    handle.unload_deck(DeckId::A)?;
    assert_no_alloc(|| renderer.render_block(&mut out));
    assert_eq!(handle.reclaim_retired(), 2);

    Ok(())
}

#[test]
fn rt_voice_loopback_and_aux_monitor_streaming_zero_alloc() -> Result<(), Box<dyn Error>> {
    let sr = 48_000_u32;
    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        max_block_frames: 512,
        command_queue_capacity: 256,
        retire_queue_capacity: 64,
        loopback_capacity_frames: 16_384,
        aux_monitor_capacity_frames: 192_000,
    })?;
    let telemetry_reader = handle.telemetry_reader();
    let mut loopback = handle
        .take_loopback_reader()
        .ok_or("expected loopback reader when loopback_capacity_frames = 16_384")?;
    loopback.set_enabled(true);
    let mut aux_writer = handle
        .take_aux_monitor_writer()
        .ok_or("expected aux monitor writer when aux_monitor_capacity_frames = 192_000")?;
    assert_eq!(aux_writer.capacity_frames(), 192_000);

    let track_a = make_sine_track(sr, 48_000 * 4, 220.0, 12_400, Vec::new())?;
    let track_b = make_sine_track(sr, 48_000 * 4, 330.0, 12_400, Vec::new())?;
    handle.load_deck(DeckId::A, track_a)?;
    handle.load_deck(DeckId::B, track_b)?;
    handle.play(DeckId::A)?;
    handle.play(DeckId::B)?;

    // Pre-allocate all control-thread & render buffers outside `assert_no_alloc`.
    let mut render_buf = vec![0.0_f32; 512 * 2];
    let mut loopback_mono = vec![0.0_f32; 1_024];
    let mut aux_chunk = vec![0.0_f32; 960];
    #[allow(clippy::cast_precision_loss)]
    for (i, sample) in aux_chunk.iter_mut().enumerate() {
        *sample = (TAU * 880.0 * (i as f32) / (sr as f32)).sin() * 0.25;
    }

    // Engage PTT monitor ducking (-15 dB over 50 ms) under VOICE_DUCK_GROUP_ID while pumping
    // spoken voice replies into the 192,000-frame aux monitor ring and draining the 16,384-frame
    // stereo master loopback ring for AEC3 reference capture.
    handle.schedule_ramp(
        VOICE_DUCK_GROUP_ID,
        AutomatableParam::MasterMonitorDuckDb,
        None,
        -15.0,
        TriggerWhen::Immediate,
        RampDuration::Millis(50.0),
        RampCurve::SCurve,
    )?;

    let mut total_loopback_frames = 0_usize;
    let mut saw_aux_energy = false;
    for block_idx in 0_usize..64 {
        if !(30..40).contains(&block_idx) {
            let _ = aux_writer.push_mono(&aux_chunk);
        }
        if block_idx == 30 {
            // Simulate voice barge-in clickless aux monitor flush.
            handle.flush_aux_monitor()?;
        }
        if block_idx == 45 {
            // Smoothly restore monitor ducking (200 ms) after PTT-up.
            handle.schedule_ramp(
                VOICE_DUCK_GROUP_ID,
                AutomatableParam::MasterMonitorDuckDb,
                None,
                0.0,
                TriggerWhen::Immediate,
                RampDuration::Millis(200.0),
                RampCurve::SCurve,
            )?;
        }

        assert_no_alloc(|| {
            renderer.render_block(&mut render_buf);
            let _bin_v2 = telemetry_reader.binary_frame_v2();
        });

        let drained = loopback.read_mono_into(&mut loopback_mono);
        total_loopback_frames += drained;
        if render_buf.iter().any(|s| s.abs() > 1e-4) {
            saw_aux_energy = true;
        }
        assert!(render_buf.iter().all(|s| s.is_finite()));
    }

    assert!(saw_aux_energy, "expected non-zero rendered output");
    assert!(
        total_loopback_frames >= 32 * 512,
        "expected loopback ring to stream audio frames, got {total_loopback_frames}"
    );
    assert_eq!(loopback.dropped_frames(), 0);

    Ok(())
}
