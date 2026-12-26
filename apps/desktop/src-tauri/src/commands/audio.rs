//! Dual-deck audio transport, hot cues, loops, quantize, 3-band mixer EQ/filter/faders, phase
//! sync, and 120 fps `280 B` `ODJT` V2 binary telemetry channel commands.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use opendj_audio::{
    AutoCueMode, DeckId, DeckLoadRequest, DeckLoadSource, EngineTelemetrySnapshot, PitchRange,
    QuantizePolicy, QuantizeResolution, load_track_sync,
};
use opendj_core::{Cue, CueColor, CueSlot, LoopFraction};
use tauri::ipc::Channel;
use tauri::{AppHandle, State};
use tauri_specta::Event;

use crate::binary::BinaryResponse;
use crate::dto::{
    DeckAutomationParamDto, DeckIdDto, LoadedDeckInfoDto, QuantizeResolutionDto,
    TelemetrySnapshotDto,
};
use crate::error::{BackendError, Result};
use crate::state::{
    AppState, DesktopCoreHandles, LoadedDeckEntry, collect_audition_events_for_tick,
};

/// Default playhead binary telemetry push interval (`8 ms` ≈ `125 Hz`).
const PLAYHEAD_STREAM_INTERVAL: Duration = Duration::from_millis(8);

// ============================================================================
// Pure-Rust Service Methods
// ============================================================================

/// Loads `track_id` from `opendj.db`, decodes full stereo `f32` PCM into RAM via `FFmpeg`,
/// dispatches `EngineCommand::LoadDeck` to the lock-free audio thread, and caches the deck entry.
///
/// # Errors
/// Returns [`BackendError::NotFound`] if `track_id` is missing, [`BackendError::Audio`] on decode
/// or command queue failure, or [`BackendError::InvalidArgument`] if the source file is missing.
pub fn load_deck_service(
    state: &AppState,
    deck: DeckIdDto,
    track_id: i64,
) -> Result<LoadedDeckInfoDto> {
    load_deck_with_handles(&state.core_handles(), deck, track_id)
}

/// Core shared deck loader used by both [`load_deck_service`] and `DesktopVoiceHostBridge`.
pub(crate) fn load_deck_with_handles(
    core: &DesktopCoreHandles,
    deck: DeckIdDto,
    track_id: i64,
) -> Result<LoadedDeckInfoDto> {
    let detail = core
        .db()
        .get_track_detail(track_id)?
        .ok_or_else(|| BackendError::NotFound(format!("track {track_id} not found")))?;

    let audio_path = PathBuf::from(&detail.track.metadata.file_path);
    if !audio_path.is_file() {
        return Err(BackendError::InvalidArgument(format!(
            "audio file does not exist on disk: '{}'",
            audio_path.display()
        )));
    }

    let deck_id: DeckId = deck.into();
    let track_uuid = detail.track.metadata.id;
    let cues = detail.cues.into_iter().map(|c| c.cue).collect();
    let loudness = detail.track.loudness_info();

    let data = load_track_sync(DeckLoadRequest {
        deck: deck_id,
        track_id: track_uuid,
        source: DeckLoadSource::FilePath {
            path: audio_path,
            target_sample_rate: None,
        },
        beat_grid: detail.beat_grid,
        cues,
        loudness,
        original_bpm_x100: detail.track.metadata.bpm_x100,
        disable_quantize: detail.track.metadata.disable_quantize,
        auto_cue_mode: AutoCueMode::default(),
    })?;

    core.with_audio_handle(|handle| {
        handle.load_deck(deck_id, Arc::clone(&data))?;
        Ok(())
    })?;

    core.set_loaded_deck(
        deck_id,
        Some(LoadedDeckEntry {
            db_track_id: track_id,
            track_uuid,
            track_data: Arc::clone(&data),
        }),
    )?;

    tracing::info!(
        deck = ?deck,
        track_id,
        title = %detail.track.metadata.title,
        duration_frames = data.duration_frames(),
        sample_rate_hz = data.sample_rate_hz(),
        "loaded track onto deck"
    );

    Ok(LoadedDeckInfoDto {
        deck,
        track_id,
        track_uuid: track_uuid.to_string(),
        duration_frames: data.duration_frames(),
        sample_rate_hz: data.sample_rate_hz(),
        auto_cue_frame: data.auto_cue_frame as u64,
        original_bpm_x100: data.original_bpm_x100,
    })
}

/// Toggles play/pause on `deck`.
///
/// # Errors
/// Returns [`BackendError`] if the audio command queue is full.
pub fn deck_play_pause_service(state: &AppState, deck: DeckIdDto) -> Result<()> {
    state.with_audio_handle(|h| {
        h.toggle_play(deck.into())?;
        Ok(())
    })
}

/// Handles CDJ Cue button press (`pressed = true`) or release (`pressed = false`) on `deck`.
///
/// # Errors
/// Returns [`BackendError`] if the audio command queue is full.
pub fn deck_cue_service(state: &AppState, deck: DeckIdDto, pressed: bool) -> Result<()> {
    let deck_id: DeckId = deck.into();
    state.with_audio_handle(|h| {
        if pressed {
            h.cue_press(deck_id)?;
        } else {
            h.cue_release(deck_id)?;
        }
        Ok(())
    })
}

/// Seeks `deck` to an exact zero-based PCM `frame`.
///
/// # Errors
/// Returns [`BackendError`] if the audio command queue is full.
pub fn deck_seek_service(state: &AppState, deck: DeckIdDto, frame: u64) -> Result<()> {
    state.with_audio_handle(|h| {
        h.seek_frame(deck.into(), frame)?;
        Ok(())
    })
}

/// Sets deck playback tempo multiplier `rate` (`1.0` = 0% pitch; valid range `0.5..=2.0`),
/// automatically selecting the tightest [`PitchRange`] covering the requested deviation.
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if `rate` is non-finite or outside `0.5..=2.0`.
pub fn deck_set_pitch_service(state: &AppState, deck: DeckIdDto, rate: f64) -> Result<()> {
    if !rate.is_finite() || !(0.5..=2.0).contains(&rate) {
        return Err(BackendError::InvalidArgument(format!(
            "pitch rate {rate} out of range (expected finite value in 0.5..=2.0)"
        )));
    }
    let delta = rate - 1.0;
    let abs_delta = delta.abs();
    let range = if abs_delta <= PitchRange::PlusMinus6.max_fraction() {
        PitchRange::PlusMinus6
    } else if abs_delta <= PitchRange::PlusMinus10.max_fraction() {
        PitchRange::PlusMinus10
    } else if abs_delta <= PitchRange::PlusMinus16.max_fraction() {
        PitchRange::PlusMinus16
    } else {
        PitchRange::Wide
    };
    let normalized = (delta / range.max_fraction()).clamp(-1.0, 1.0);
    let snap = state.telemetry_reader().snapshot();
    let deck_id: DeckId = deck.into();
    state.with_audio_handle(|h| {
        h.set_pitch_range(deck_id, range)?;
        h.set_pitch_normalized(deck_id, normalized)?;
        Ok(())
    })?;
    state.record_manual_take_over(deck, DeckAutomationParamDto::PitchRatio, &snap);
    Ok(())
}

/// Enables or disables zero-alloc Phase Vocoder Key Lock (Master Tempo) on `deck`.
///
/// # Errors
/// Returns [`BackendError`] if the audio command queue is full.
pub fn deck_set_key_lock_service(state: &AppState, deck: DeckIdDto, enabled: bool) -> Result<()> {
    state.with_audio_handle(|h| {
        h.set_key_lock(deck.into(), enabled)?;
        Ok(())
    })
}

/// Syncs `deck`'s tempo to the opposite deck's current effective BPM.
///
/// # Errors
/// Returns [`BackendError`] if the audio command queue is full.
pub fn deck_sync_service(state: &AppState, deck: DeckIdDto) -> Result<()> {
    let follower: DeckId = deck.into();
    let leader: DeckId = deck.opposite().into();
    state.with_audio_handle(|h| {
        h.sync_deck(follower, leader)?;
        Ok(())
    })
}

/// Aligns `deck`'s BPM, beat phase, and Bar-1 downbeat phase to the opposite deck with continuous
/// micro-PLL lock.
///
/// # Errors
/// Returns [`BackendError`] if the audio command queue is full.
pub fn deck_sync_phase_service(state: &AppState, deck: DeckIdDto) -> Result<()> {
    let follower: DeckId = deck.into();
    let leader: DeckId = deck.opposite().into();
    state.with_audio_handle(|h| {
        h.sync_deck_phase(follower, leader, true, true)?;
        Ok(())
    })?;
    tracing::info!(
        follower = ?deck,
        leader = ?deck.opposite(),
        "phase-synced deck with Bar-1 downbeat lock"
    );
    Ok(())
}

/// Jumps `deck` forward or backward by signed `beats`.
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if `beats` is non-finite.
pub fn deck_beat_jump_service(state: &AppState, deck: DeckIdDto, beats: f64) -> Result<()> {
    if !beats.is_finite() {
        return Err(BackendError::InvalidArgument(
            "beat jump value must be finite".to_owned(),
        ));
    }
    state.with_audio_handle(|h| {
        h.beat_jump(deck.into(), beats)?;
        Ok(())
    })
}

/// Triggers Hot Cue pad `slot` (`0..=15` for A–P) on `deck`.
///
/// Mirrors CDJ/rekordbox behavior: if the pad is empty on the currently loaded track, sets and
/// persists the hot cue at the current playhead via [`deck_set_hot_cue_service`]; if occupied,
/// jumps and plays from the stored cue without overwriting its persisted timestamp.
///
/// # Errors
/// Returns [`BackendError`] if `slot > 15`, DB access fails, or the command queue is full.
pub fn deck_trigger_hot_cue_service(state: &AppState, deck: DeckIdDto, slot: u8) -> Result<()> {
    let deck_id: DeckId = deck.into();
    let cue_slot = CueSlot::hot(slot)?;

    if let Some(loaded) = state.get_loaded_deck(deck_id)? {
        let cues = state.db().get_track_cues(loaded.db_track_id)?;
        if !cues.iter().any(|c| c.cue.slot == cue_slot) {
            return deck_set_hot_cue_service(state, deck, slot);
        }
    }

    state.with_audio_handle(|h| {
        h.trigger_hot_cue(deck_id, slot)?;
        Ok(())
    })
}

/// Sets Hot Cue pad `slot` (`0..=15` for A–P) on `deck` at the current playhead (quantized on the
/// audio thread) and persists it to `opendj.db` if a track is loaded.
///
/// # Errors
/// Returns [`BackendError`] if `slot > 15`, DB persistence fails, or the command queue is full.
pub fn deck_set_hot_cue_service(state: &AppState, deck: DeckIdDto, slot: u8) -> Result<()> {
    let deck_id: DeckId = deck.into();
    let cue_slot = CueSlot::hot(slot)?;

    state.with_audio_handle(|h| {
        h.set_hot_cue(deck_id, slot, None)?;
        Ok(())
    })?;

    // Persist to SQLite so hot cues set during performance survive reloads & USB exports.
    if let Some(loaded) = state.get_loaded_deck(deck_id)? {
        let snap = state.telemetry_reader().snapshot();
        let deck_tel = match deck_id {
            DeckId::A => snap.deck_a,
            DeckId::B => snap.deck_b,
        };
        let sr = deck_tel
            .sample_rate_hz
            .max(loaded.track_data.sample_rate_hz());
        let (cue_millis, cue_micros) = frame_to_ms_and_us(deck_tel.sample_pos, sr);
        let cue = Cue {
            slot: cue_slot,
            is_active_loop: false,
            in_time_ms: cue_millis,
            in_time_us: cue_micros,
            out_time_ms: None,
            out_time_us: 0,
            color: Some(CueColor::default_for_hot_cue(slot, false)),
            comment: String::new(),
            loop_fraction: None,
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        };
        let _ = state.db().upsert_cue(loaded.db_track_id, cue)?;
    }

    Ok(())
}

/// Clears Hot Cue pad `slot` (`0..=15` for A–P) on `deck` and deletes it from `opendj.db` if a
/// track is loaded.
///
/// # Errors
/// Returns [`BackendError`] if `slot > 15`, DB deletion fails, or the command queue is full.
pub fn deck_delete_hot_cue_service(state: &AppState, deck: DeckIdDto, slot: u8) -> Result<()> {
    let deck_id: DeckId = deck.into();
    let cue_slot = CueSlot::hot(slot)?;

    state.with_audio_handle(|h| {
        h.delete_hot_cue(deck_id, slot)?;
        Ok(())
    })?;

    if let Some(loaded) = state.get_loaded_deck(deck_id)? {
        let _ = state.db().delete_hot_cue(loaded.db_track_id, cue_slot)?;
    }

    Ok(())
}

/// Engages a rational Beat Loop (`numerator / denominator` beats, e.g. `4/1`, `1/4`) on `deck`.
///
/// # Errors
/// Returns [`BackendError::Core`] if `denominator == 0`, or [`BackendError::Audio`] on queue full.
pub fn deck_set_beat_loop_service(
    state: &AppState,
    deck: DeckIdDto,
    numerator: u16,
    denominator: u16,
) -> Result<()> {
    let fraction = LoopFraction::new(numerator, denominator)?;
    state.with_audio_handle(|h| {
        h.trigger_beat_loop(deck.into(), fraction)?;
        Ok(())
    })
}

/// Exits any currently active loop on `deck`.
///
/// # Errors
/// Returns [`BackendError`] if the audio command queue is full.
pub fn deck_exit_loop_service(state: &AppState, deck: DeckIdDto) -> Result<()> {
    state.with_audio_handle(|h| {
        h.exit_loop(deck.into())?;
        Ok(())
    })
}

/// Configures master quantize enable and grid resolution (`1/8`, `1/4`, `1/2`, `1` beat) on `deck`.
///
/// # Errors
/// Returns [`BackendError`] if the audio command queue is full.
pub fn deck_set_quantize_service(
    state: &AppState,
    deck: DeckIdDto,
    enabled: bool,
    resolution: QuantizeResolutionDto,
) -> Result<()> {
    let res: QuantizeResolution = resolution.into();
    let policy = QuantizePolicy::simple(enabled, res);
    state.with_audio_handle(|h| {
        h.set_quantize_policy(deck.into(), policy)?;
        Ok(())
    })
}

/// Sets per-deck 3-band LR4 Isolator EQ gains in dB (`<= -48.0` = full kill, `0.0` = flat,
/// `+6.0` = max boost), preempting automation only on bands whose value actually changed.
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if any gain is `NaN`.
pub fn mixer_set_eq_service(
    state: &AppState,
    deck: DeckIdDto,
    low: f32,
    mid: f32,
    high: f32,
) -> Result<()> {
    if low.is_nan() || mid.is_nan() || high.is_nan() {
        return Err(BackendError::InvalidArgument(
            "EQ gains must not be NaN".to_owned(),
        ));
    }
    let snap = state.telemetry_reader().snapshot();
    let deck_tel = match deck {
        DeckIdDto::A => snap.deck_a,
        DeckIdDto::B => snap.deck_b,
    };
    state.with_audio_handle(|h| {
        h.set_deck_eq(deck.into(), low, mid, high)?;
        Ok(())
    })?;
    if (low - deck_tel.eq_low_db).abs() > 1e-3 {
        state.record_manual_take_over(deck, DeckAutomationParamDto::EqLow, &snap);
    }
    if (mid - deck_tel.eq_mid_db).abs() > 1e-3 {
        state.record_manual_take_over(deck, DeckAutomationParamDto::EqMid, &snap);
    }
    if (high - deck_tel.eq_high_db).abs() > 1e-3 {
        state.record_manual_take_over(deck, DeckAutomationParamDto::EqHigh, &snap);
    }
    Ok(())
}

/// Sets per-deck resonant bipolar ZDF-SVF DJ filter position (`-1.0` = 40 Hz LPF, `0.0` = bypass,
/// `+1.0` = 16 kHz HPF), performing per-parameter manual Take Over.
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if `value` is not finite.
pub fn mixer_set_filter_service(state: &AppState, deck: DeckIdDto, value: f32) -> Result<()> {
    if !value.is_finite() {
        return Err(BackendError::InvalidArgument(
            "filter value must be finite".to_owned(),
        ));
    }
    let clamped = value.clamp(-1.0, 1.0);
    let snap = state.telemetry_reader().snapshot();
    state.with_audio_handle(|h| {
        h.set_deck_filter(deck.into(), clamped)?;
        Ok(())
    })?;
    state.record_manual_take_over(deck, DeckAutomationParamDto::Filter, &snap);
    Ok(())
}

/// Sets per-deck channel fader level (`0.0` = mute .. `1.0` = unity), performing per-parameter
/// manual Take Over.
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if `value` is not finite.
pub fn mixer_set_fader_service(state: &AppState, deck: DeckIdDto, value: f32) -> Result<()> {
    if !value.is_finite() {
        return Err(BackendError::InvalidArgument(
            "fader value must be finite".to_owned(),
        ));
    }
    let clamped = value.clamp(0.0, 1.0);
    let snap = state.telemetry_reader().snapshot();
    state.with_audio_handle(|h| {
        h.set_deck_fader(deck.into(), clamped)?;
        Ok(())
    })?;
    state.record_manual_take_over(deck, DeckAutomationParamDto::Fader, &snap);
    Ok(())
}

/// Sets master crossfader position (`-1.0` = Deck A, `0.0` = center, `+1.0` = Deck B).
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if `value` is not finite.
pub fn mixer_set_crossfader_service(state: &AppState, value: f32) -> Result<()> {
    if !value.is_finite() {
        return Err(BackendError::InvalidArgument(
            "crossfader value must be finite".to_owned(),
        ));
    }
    state.with_audio_handle(|h| {
        h.set_crossfader(value.clamp(-1.0, 1.0))?;
        Ok(())
    })
}

/// Sets master output gain in dB (`<= -60.0` = mute, `0.0` = unity, `+6.0` = max boost).
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if `value` is `NaN`.
pub fn mixer_set_master_service(state: &AppState, value: f32) -> Result<()> {
    if value.is_nan() {
        return Err(BackendError::InvalidArgument(
            "master gain must not be NaN".to_owned(),
        ));
    }
    state.with_audio_handle(|h| {
        h.set_master_gain_db(value)?;
        Ok(())
    })
}

/// Reads the latest lock-free dual-deck + master telemetry snapshot.
#[must_use]
pub fn get_telemetry_snapshot_service(state: &AppState) -> TelemetrySnapshotDto {
    state.telemetry_reader().snapshot().into()
}

fn frame_to_ms_and_us(frame: u64, sample_rate_hz: u32) -> (u32, u16) {
    if sample_rate_hz == 0 {
        return (0, 0);
    }
    let total_us = u128::from(frame)
        .saturating_mul(1_000_000)
        .saturating_add(u128::from(sample_rate_hz) / 2)
        / u128::from(sample_rate_hz);
    let ms = u32::try_from(total_us / 1_000).unwrap_or(u32::MAX);
    let us = u16::try_from(total_us % 1_000).unwrap_or(0);
    (ms, us)
}

// ============================================================================
// Tauri v2 IPC Commands (zero-drift tauri-specta)
// ============================================================================

/// Decodes `track_id` into RAM PCM on a worker thread and loads it into `deck` (`A` or `B`).
///
/// # Errors
/// Returns an error string if the track is missing, decoding fails, or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn load_deck(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    track_id: i64,
) -> std::result::Result<LoadedDeckInfoDto, String> {
    load_deck_service(&state, deck, track_id).map_err(String::from)
}

/// Toggles Play / Pause on `deck`.
///
/// # Errors
/// Returns an error string if the audio command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_play_pause(
    state: State<'_, AppState>,
    deck: DeckIdDto,
) -> std::result::Result<(), String> {
    deck_play_pause_service(&state, deck).map_err(String::from)
}

/// Sends CDJ Cue press (`pressed = true`) or release (`pressed = false`) to `deck`.
///
/// # Errors
/// Returns an error string if the audio command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_cue(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    pressed: bool,
) -> std::result::Result<(), String> {
    deck_cue_service(&state, deck, pressed).map_err(String::from)
}

/// Seeks `deck` to an exact zero-based PCM sample `frame`.
///
/// # Errors
/// Returns an error string if the audio command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_seek(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    frame: u64,
) -> std::result::Result<(), String> {
    deck_seek_service(&state, deck, frame).map_err(String::from)
}

/// Sets playback tempo multiplier `rate` (`1.0` = 0%, valid range `0.5..=2.0`) on `deck`.
///
/// # Errors
/// Returns an error string if `rate` is out of range or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_set_pitch(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    rate: f64,
) -> std::result::Result<(), String> {
    deck_set_pitch_service(&state, deck, rate).map_err(String::from)
}

/// Enables or disables zero-alloc WSOLA Key Lock (Master Tempo) on `deck`.
///
/// # Errors
/// Returns an error string if the audio command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_set_key_lock(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    enabled: bool,
) -> std::result::Result<(), String> {
    deck_set_key_lock_service(&state, deck, enabled).map_err(String::from)
}

/// Syncs `deck` BPM to the opposite deck's current effective BPM.
///
/// # Errors
/// Returns an error string if the audio command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_sync(state: State<'_, AppState>, deck: DeckIdDto) -> std::result::Result<(), String> {
    deck_sync_service(&state, deck).map_err(String::from)
}

/// Aligns `deck`'s BPM, beat phase, and Bar-1 downbeat lock to the opposite deck.
///
/// # Errors
/// Returns an error string if the audio command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_sync_phase(
    state: State<'_, AppState>,
    deck: DeckIdDto,
) -> std::result::Result<(), String> {
    deck_sync_phase_service(&state, deck).map_err(String::from)
}

/// Performs a Beat Jump by signed `beats` on `deck`.
///
/// # Errors
/// Returns an error string if `beats` is non-finite or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_beat_jump(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    beats: f64,
) -> std::result::Result<(), String> {
    deck_beat_jump_service(&state, deck, beats).map_err(String::from)
}

/// Triggers Hot Cue pad `slot` (`0..=15` for pads A–P) on `deck`.
///
/// # Errors
/// Returns an error string if `slot > 15` or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_trigger_hot_cue(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    slot: u8,
) -> std::result::Result<(), String> {
    deck_trigger_hot_cue_service(&state, deck, slot).map_err(String::from)
}

/// Sets Hot Cue pad `slot` (`0..=15`) on `deck` and persists it to `opendj.db`.
///
/// # Errors
/// Returns an error string if `slot > 15`, persistence fails, or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_set_hot_cue(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    slot: u8,
) -> std::result::Result<(), String> {
    deck_set_hot_cue_service(&state, deck, slot).map_err(String::from)
}

/// Deletes Hot Cue pad `slot` (`0..=15`) on `deck` and removes it from `opendj.db`.
///
/// # Errors
/// Returns an error string if `slot > 15`, DB removal fails, or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_delete_hot_cue(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    slot: u8,
) -> std::result::Result<(), String> {
    deck_delete_hot_cue_service(&state, deck, slot).map_err(String::from)
}

/// Engages a rational Beat Loop (`numerator / denominator` beats) on `deck`.
///
/// # Errors
/// Returns an error string if `denominator == 0` or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_set_beat_loop(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    numerator: u16,
    denominator: u16,
) -> std::result::Result<(), String> {
    deck_set_beat_loop_service(&state, deck, numerator, denominator).map_err(String::from)
}

/// Exits any currently active loop on `deck`.
///
/// # Errors
/// Returns an error string if the audio command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_exit_loop(
    state: State<'_, AppState>,
    deck: DeckIdDto,
) -> std::result::Result<(), String> {
    deck_exit_loop_service(&state, deck).map_err(String::from)
}

/// Sets quantize master enable and beatgrid snap `resolution` on `deck`.
///
/// # Errors
/// Returns an error string if the audio command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn deck_set_quantize(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    enabled: bool,
    resolution: QuantizeResolutionDto,
) -> std::result::Result<(), String> {
    deck_set_quantize_service(&state, deck, enabled, resolution).map_err(String::from)
}

/// Sets per-deck 3-band Isolator EQ gains in dB (`<= -48.0` = full kill, `0.0` = flat, `+6.0` max).
///
/// # Errors
/// Returns an error string if any gain is `NaN` or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn mixer_set_eq(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    low: f32,
    mid: f32,
    high: f32,
) -> std::result::Result<(), String> {
    mixer_set_eq_service(&state, deck, low, mid, high).map_err(String::from)
}

/// Sets per-deck resonant bipolar ZDF-SVF DJ filter (`-1.0` = 40 Hz LPF, `0.0` = bypass, `+1.0` =
/// 16 kHz HPF), preempting any active automated filter ramp on `deck`.
///
/// # Errors
/// Returns an error string if `value` is non-finite or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn mixer_set_filter(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    value: f32,
) -> std::result::Result<(), String> {
    mixer_set_filter_service(&state, deck, value).map_err(String::from)
}

/// Sets per-deck channel fader level (`0.0` = mute .. `1.0` = unity).
///
/// # Errors
/// Returns an error string if `value` is non-finite or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn mixer_set_fader(
    state: State<'_, AppState>,
    deck: DeckIdDto,
    value: f32,
) -> std::result::Result<(), String> {
    mixer_set_fader_service(&state, deck, value).map_err(String::from)
}

/// Sets master crossfader position (`-1.0` = Deck A, `0.0` = center, `+1.0` = Deck B).
///
/// # Errors
/// Returns an error string if `value` is non-finite or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn mixer_set_crossfader(
    state: State<'_, AppState>,
    value: f32,
) -> std::result::Result<(), String> {
    mixer_set_crossfader_service(&state, value).map_err(String::from)
}

/// Sets master output gain in dB (`<= -60.0` = mute, `0.0` = unity, `+6.0` max).
///
/// # Errors
/// Returns an error string if `value` is `NaN` or the command queue is full.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn mixer_set_master(state: State<'_, AppState>, value: f32) -> std::result::Result<(), String> {
    mixer_set_master_service(&state, value).map_err(String::from)
}

/// Reads a consistent lock-free telemetry snapshot for Deck A, Deck B, and Master VU meters.
///
/// # Errors
/// Never returns an error in normal operation.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn get_telemetry_snapshot(
    state: State<'_, AppState>,
) -> std::result::Result<TelemetrySnapshotDto, String> {
    Ok(get_telemetry_snapshot_service(&state))
}

/// Subscribes to the ~120 fps wait-free `280`-byte `ODJT` V2 binary playhead/telemetry stream
/// (`ArrayBuffer`) and emits [`crate::dto::AuditionStateEvent`] whenever automation state changes.
///
/// Any previously active subscription is cleanly replaced so hot reloads never leak threads.
///
/// # Errors
/// Returns an error string if spawning the telemetry streaming thread fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn subscribe_playhead(
    app: AppHandle,
    state: State<'_, AppState>,
    channel: Channel<BinaryResponse>,
) -> std::result::Result<(), String> {
    let reader = state.telemetry_reader();
    let gen_counter = Arc::clone(state.playhead_sub_gen());
    let audition_lock = state.audition_arc();
    let pending_events_lock = state.pending_audition_events_arc();
    let my_gen = gen_counter.fetch_add(1, Ordering::AcqRel).wrapping_add(1);

    thread::Builder::new()
        .name("opendj-playhead-ipc".to_owned())
        .spawn(move || {
            let mut prev_snap: Option<EngineTelemetrySnapshot> = None;
            while gen_counter.load(Ordering::Acquire) == my_gen {
                let snap = reader.snapshot();
                let frame = snap.to_binary_frame_v2();
                if channel
                    .send(BinaryResponse::from_bytes(frame.to_vec()))
                    .is_err()
                {
                    break;
                }

                let events = collect_audition_events_for_tick(
                    &audition_lock,
                    &pending_events_lock,
                    prev_snap.as_ref(),
                    &snap,
                );
                for ev in events {
                    if let Err(err) = ev.emit(&app) {
                        tracing::debug!(%err, "failed to emit AuditionStateEvent");
                    }
                }

                prev_snap = Some(snap);
                thread::sleep(PLAYHEAD_STREAM_INTERVAL);
            }
        })
        .map_err(|err| format!("failed to start playhead telemetry stream: {err}"))?;

    Ok(())
}
