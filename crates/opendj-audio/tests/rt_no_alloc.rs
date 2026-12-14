//! Strict real-time zero-allocation & zero-deallocation verification harness (`assert_no_alloc`).
//!
//! This standalone integration test binary installs [`assert_no_alloc::AllocDisabler`] as the
//! global allocator (with `default-features = false` so enforcement remains active in release
//! builds as well as debug builds). Any heap allocation OR deallocation inside
//! [`AudioRenderer::render_block`] immediately aborts the test process.

use std::error::Error;
use std::f32::consts::TAU;
use std::sync::Arc;

use assert_no_alloc::{AllocDisabler, assert_no_alloc};
use opendj_audio::{
    AutoCueMode, CrossfaderCurve, DeckId, DeckTrackData, DeckTrackOptions, EngineCommand,
    EngineConfig, PitchRange, QuantizePolicy, QuantizeResolution, create_engine,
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

#[test]
fn rt_render_block_zero_alloc_across_all_dual_deck_operations() -> Result<(), Box<dyn Error>> {
    let sr = 44_100_u32;
    let (mut handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: sr,
        max_block_frames: 512,
        command_queue_capacity: 256,
        retire_queue_capacity: 64,
    })?;
    let telemetry_reader = handle.telemetry_reader();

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

    // 1. Dual-deck playback with Key Lock OFF + Active Loop edge-trigger & wrap.
    for block_idx in 0_u64..45 {
        assert_no_alloc(|| {
            renderer.render_block(&mut stereo_buf);
            let _snap = telemetry_reader.snapshot();
            let _bin = telemetry_reader.binary_frame();
        });
        if block_idx == 25 {
            // Ensure Active Loop engaged during real-time render without allocations.
            assert!(handle.telemetry().deck_a.loop_active);
        }
    }

    // 2. Exit loop, engage Key Lock ON, sweep pitch, EQ, crossfader, beat loops, hot cues, sync.
    handle.exit_loop(DeckId::A)?;
    handle.set_key_lock(DeckId::A, true)?;
    handle.set_key_lock(DeckId::B, true)?;
    handle.set_pitch_range(DeckId::A, PitchRange::PlusMinus16)?;
    handle.set_pitch_normalized(DeckId::A, 0.75)?;
    handle.set_pitch_bend(DeckId::A, 0.03)?;
    handle.sync_deck(DeckId::B, DeckId::A)?;
    handle.set_deck_trim_db(DeckId::A, 2.0)?;
    handle.set_deck_auto_gain_enabled(DeckId::A, false)?;
    handle.set_deck_eq(DeckId::A, -12.0, 3.0, 6.0)?;
    handle.set_deck_eq_kill(DeckId::B, true, false, false)?;
    handle.set_deck_fader(DeckId::A, 0.85)?;
    handle.set_crossfader_curve(CrossfaderCurve::SharpScratch)?;
    handle.set_crossfader(0.35)?;
    handle.set_master_gain_db(2.5)?;

    for _ in 0..20 {
        assert_no_alloc(|| {
            renderer.render_block(&mut stereo_buf);
        });
    }

    // 3. Hot cues, quantized triggers, beat loops, halve/double/reloop, beat jump, CDJ cue, reverse.
    handle.set_quantize_policy(
        DeckId::A,
        QuantizePolicy::simple(true, QuantizeResolution::Quarter),
    )?;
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
    })?;
    let mut out = vec![0.0_f32; 256 * 2];

    // Load initial tracks and move our sole Arc references into the engine so the audio thread
    // becomes the ONLY strong owner (`strong_count == 1`). If the audio thread ever dropped them
    // directly, `AllocDisallowed` would abort immediately!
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
