//! Cue, loop, and beatgrid editing commands that persist atomically to `opendj.db` AND hot-swap
//! any deck currently loaded with that track via `EngineCommand::UpdateTrackData`.

use opendj_core::{BeatAnalysisMode, BeatEntry, BeatGrid, Cue};
use opendj_db::{TrackAnalysisUpdate, TrackSelector};
use tauri::State;

use crate::dto::{BeatGridDto, BeatGridEditOp, CueInputDto, CueRecordDto};
use crate::error::{BackendError, Result};
use crate::state::AppState;

const MIN_EDITABLE_BPM: f64 = 20.0;
const MAX_EDITABLE_BPM: f64 = 400.0;
const DEFAULT_FALLBACK_DURATION_MS: u32 = 180_000;

// ============================================================================
// Pure-Rust Service Methods
// ============================================================================

/// Creates or updates a cue or loop on `track_id`, persists to `opendj.db`, and live-updates any
/// deck currently playing `track_id`.
///
/// # Errors
/// Returns [`BackendError`] if `track_id` does not exist, cue invariants fail, or DB/engine fails.
pub fn upsert_cue_service(
    state: &AppState,
    track_id: i64,
    input: CueInputDto,
) -> Result<CueRecordDto> {
    if state.db().get_track_by_id(track_id)?.is_none() {
        return Err(BackendError::NotFound(format!(
            "track {track_id} not found"
        )));
    }
    let cue = Cue::try_from(input)?;
    let cue_id = state.db().upsert_cue(track_id, cue)?;
    let _ = state.sync_loaded_decks_for_track(track_id)?;

    let cues = state.db().get_track_cues(track_id)?;
    let saved = cues
        .into_iter()
        .find(|c| c.id == cue_id)
        .ok_or_else(|| BackendError::Internal(format!("saved cue {cue_id} not found")))?;
    Ok(saved.into())
}

/// Deletes cue `cue_id` on `track_id`, persists to `opendj.db`, and live-updates any deck
/// currently playing `track_id`.
///
/// # Errors
/// Returns [`BackendError`] on DB or live-deck sync failure.
pub fn delete_cue_service(state: &AppState, track_id: i64, cue_id: i64) -> Result<bool> {
    let deleted = state.db().delete_cue(cue_id)?;
    if deleted {
        let _ = state.sync_loaded_decks_for_track(track_id)?;
    }
    Ok(deleted)
}

/// Applies a [`BeatGridEditOp`] (`nudge_ms`, `half_bpm`, `double_bpm`, `set_first_beat`, or
/// `set_bpm`) to `track_id`, persists the updated beatgrid + track BPM to `opendj.db`, and
/// live-updates any deck currently playing `track_id`.
///
/// # Errors
/// Returns [`BackendError`] if `track_id` does not exist, the edit parameters are invalid, or
/// persistence fails.
pub fn update_beat_grid_service(
    state: &AppState,
    track_id: i64,
    op: BeatGridEditOp,
) -> Result<BeatGridDto> {
    let detail = state
        .db()
        .get_track_detail(track_id)?
        .ok_or_else(|| BackendError::NotFound(format!("track {track_id} not found")))?;

    let duration_ms = if detail.track.metadata.duration_ms > 0 {
        detail.track.metadata.duration_ms
    } else {
        DEFAULT_FALLBACK_DURATION_MS
    };
    let fallback_bpm = detail.track.metadata.bpm().unwrap_or(120.0);

    let updated = apply_beat_grid_edit(detail.beat_grid, duration_ms, fallback_bpm, op)?;
    updated.validate()?;

    let avg_bpm_x100 = updated.average_bpm_x100();
    state
        .db()
        .replace_beat_grid(track_id, Some(updated.clone()))?;

    if let Some(bpm_x100) = avg_bpm_x100 {
        state.db().writer().update_analysis(TrackAnalysisUpdate {
            target: TrackSelector::Id(track_id),
            audio_hash: None,
            duration_ms: None,
            sample_rate_hz: None,
            channels: None,
            bitrate_kbps: None,
            bpm_x100: Some(bpm_x100),
            key: None,
            lufs_x100: None,
            true_peak_x100: None,
            auto_gain_x100: None,
            anlz_dir: None,
            anlz_version: None,
            analyzed_at: None,
            beat_grid: None,
            mir_features: None,
            phrases: None,
        })?;
        state.db().flush()?;
    }

    let _ = state.sync_loaded_decks_for_track(track_id)?;
    Ok(updated.into())
}

#[allow(clippy::too_many_lines)]
fn apply_beat_grid_edit(
    existing: Option<BeatGrid>,
    duration_ms: u32,
    fallback_bpm: f64,
    op: BeatGridEditOp,
) -> Result<BeatGrid> {
    let base_grid = existing.unwrap_or_default();
    let current_bpm = base_grid
        .average_bpm_x100()
        .map_or(fallback_bpm, |v| f64::from(v) / 100.0)
        .clamp(MIN_EDITABLE_BPM, MAX_EDITABLE_BPM);

    match op {
        BeatGridEditOp::NudgeMs { delta_ms } => {
            if !delta_ms.is_finite() {
                return Err(BackendError::InvalidArgument(
                    "nudge delta_ms must be finite".to_owned(),
                ));
            }
            if base_grid.entries.is_empty() {
                return Err(BackendError::InvalidArgument(
                    "cannot nudge an empty beatgrid; set BPM or first beat first".to_owned(),
                ));
            }
            #[allow(clippy::cast_possible_truncation)]
            let delta_us = (delta_ms * 1_000.0).round() as i64;
            let mut entries = Vec::with_capacity(base_grid.entries.len());
            let mut prev_us = 0_u64;
            for entry in &base_grid.entries {
                let raw = i128::from(entry.timestamp_us()) + i128::from(delta_us);
                let clamped = u64::try_from(raw.max(0)).unwrap_or(0).max(prev_us);
                prev_us = clamped;
                entries.push(BeatEntry::from_timestamp_us(
                    entry.beat_num,
                    entry.bpm_x100,
                    clamped,
                )?);
            }
            Ok(BeatGrid {
                mode: base_grid.mode,
                beat_adjust_offset: base_grid.beat_adjust_offset,
                beat_num_offset: base_grid.beat_num_offset,
                entries,
            })
        }
        BeatGridEditOp::HalfBpm => {
            let target_bpm = (current_bpm * 0.5).clamp(MIN_EDITABLE_BPM, MAX_EDITABLE_BPM);
            if base_grid.mode == BeatAnalysisMode::Dynamic && base_grid.entries.len() >= 2 {
                let first_downbeat = base_grid
                    .entries
                    .iter()
                    .position(|e| e.beat_num == 1)
                    .unwrap_or(0);
                let start = first_downbeat % 2;
                let mut entries = Vec::with_capacity(base_grid.entries.len().div_ceil(2));
                for (out_idx, entry) in base_grid.entries.iter().skip(start).step_by(2).enumerate()
                {
                    let bpm_x100 =
                        bpm_to_x100((entry.bpm() * 0.5).clamp(MIN_EDITABLE_BPM, MAX_EDITABLE_BPM));
                    let beat_num = u16::try_from((out_idx % 4) + 1).unwrap_or(1);
                    entries.push(BeatEntry::new(
                        beat_num,
                        bpm_x100,
                        entry.time_ms,
                        entry.time_us,
                    )?);
                }
                return BeatGrid::new(BeatAnalysisMode::Dynamic, entries)
                    .map_err(BackendError::from);
            }
            let anchor_us = first_downbeat_us(&base_grid).unwrap_or(0);
            build_constant_grid(anchor_us, target_bpm, duration_ms)
        }
        BeatGridEditOp::DoubleBpm => {
            let target_bpm = (current_bpm * 2.0).clamp(MIN_EDITABLE_BPM, MAX_EDITABLE_BPM);
            if base_grid.mode == BeatAnalysisMode::Dynamic && base_grid.entries.len() >= 2 {
                let mut raw_entries = Vec::with_capacity(base_grid.entries.len() * 2);
                for (i, entry) in base_grid.entries.iter().enumerate() {
                    let bpm_x100 =
                        bpm_to_x100((entry.bpm() * 2.0).clamp(MIN_EDITABLE_BPM, MAX_EDITABLE_BPM));
                    raw_entries.push((entry.timestamp_us(), bpm_x100));
                    if let Some(next) = base_grid.entries.get(i + 1) {
                        let mid = entry.timestamp_us().midpoint(next.timestamp_us());
                        raw_entries.push((mid, bpm_x100));
                    }
                }
                let mut entries = Vec::with_capacity(raw_entries.len());
                for (out_idx, (ts_us, bpm_x100)) in raw_entries.into_iter().enumerate() {
                    let beat_num = u16::try_from((out_idx % 4) + 1).unwrap_or(1);
                    entries.push(BeatEntry::from_timestamp_us(beat_num, bpm_x100, ts_us)?);
                }
                return BeatGrid::new(BeatAnalysisMode::Dynamic, entries)
                    .map_err(BackendError::from);
            }
            let anchor_us = first_downbeat_us(&base_grid).unwrap_or(0);
            build_constant_grid(anchor_us, target_bpm, duration_ms)
        }
        BeatGridEditOp::SetFirstBeat { time_ms, time_us } => {
            if time_us > 999 {
                return Err(BackendError::InvalidArgument(format!(
                    "time_us must be in 0..=999, got {time_us}"
                )));
            }
            let anchor_us = u64::from(time_ms) * 1_000 + u64::from(time_us);
            build_constant_grid(anchor_us, current_bpm, duration_ms)
        }
        BeatGridEditOp::SetBpm { bpm } => {
            if !bpm.is_finite() || !(MIN_EDITABLE_BPM..=MAX_EDITABLE_BPM).contains(&bpm) {
                return Err(BackendError::InvalidArgument(format!(
                    "BPM {bpm} out of valid range ({MIN_EDITABLE_BPM}..={MAX_EDITABLE_BPM})"
                )));
            }
            let anchor_us = first_downbeat_us(&base_grid).unwrap_or(0);
            build_constant_grid(anchor_us, bpm, duration_ms)
        }
    }
}

fn first_downbeat_us(grid: &BeatGrid) -> Option<u64> {
    grid.entries
        .iter()
        .find(|e| e.beat_num == 1)
        .or_else(|| grid.entries.first())
        .map(|e| e.timestamp_us())
}

fn bpm_to_x100(bpm: f64) -> u16 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let scaled = (bpm * 100.0).round().clamp(1.0, f64::from(u16::MAX)) as u16;
    scaled.max(1)
}

fn build_constant_grid(anchor_downbeat_us: u64, bpm: f64, track_dur_ms: u32) -> Result<BeatGrid> {
    let bpm_x100 = bpm_to_x100(bpm);
    let step_us = 60_000_000.0 / bpm;
    let total_dur_us = u64::from(track_dur_ms).saturating_mul(1_000);
    let end_us = total_dur_us.max(anchor_downbeat_us);

    #[allow(clippy::cast_precision_loss)]
    let anchor_f = anchor_downbeat_us as f64;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let beats_before = (anchor_f / step_us).floor().max(0.0) as i64;
    #[allow(clippy::cast_precision_loss)]
    let span_after = (end_us.saturating_sub(anchor_downbeat_us)) as f64;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let beats_after = (span_after / step_us).floor().max(0.0) as i64;

    let count = usize::try_from((beats_before + beats_after + 1).max(1)).unwrap_or(1);
    let mut entries = Vec::with_capacity(count);
    let mut prev_us = 0_u64;

    for offset in -beats_before..=beats_after {
        #[allow(clippy::cast_precision_loss)]
        let ts_f = anchor_f + (offset as f64) * step_us;
        if ts_f < 0.0 {
            continue;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ts_us = (ts_f.round() as u64).max(prev_us);
        if ts_us > end_us && !entries.is_empty() {
            break;
        }
        prev_us = ts_us;
        let beat_idx = offset.rem_euclid(4);
        let beat_num = u16::try_from(beat_idx + 1).unwrap_or(1);
        entries.push(BeatEntry::from_timestamp_us(beat_num, bpm_x100, ts_us)?);
    }

    BeatGrid::new(BeatAnalysisMode::Normal, entries).map_err(BackendError::from)
}

// ============================================================================
// Tauri v2 IPC Commands (zero-drift tauri-specta)
// ============================================================================

/// Creates or updates a cue or loop on `track_id` and immediately updates any live deck playing
/// that track.
///
/// # Errors
/// Returns an error string if the track is missing, cue invariants fail, or persistence fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn upsert_cue(
    state: State<'_, AppState>,
    track_id: i64,
    cue: CueInputDto,
) -> std::result::Result<CueRecordDto, String> {
    upsert_cue_service(&state, track_id, cue).map_err(String::from)
}

/// Deletes cue `cue_id` on `track_id` and immediately updates any live deck playing that track.
///
/// # Errors
/// Returns an error string if deletion or live deck synchronization fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn delete_cue(
    state: State<'_, AppState>,
    track_id: i64,
    cue_id: i64,
) -> std::result::Result<bool, String> {
    delete_cue_service(&state, track_id, cue_id).map_err(String::from)
}

/// Applies a beatgrid edit (`nudge_ms`, `half_bpm`, `double_bpm`, `set_first_beat`, `set_bpm`),
/// persists it to `opendj.db`, and live-updates any deck currently playing `track_id`.
///
/// # Errors
/// Returns an error string if the track is missing, edit parameters are invalid, or persistence fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn update_beat_grid(
    state: State<'_, AppState>,
    track_id: i64,
    op: BeatGridEditOp,
) -> std::result::Result<BeatGridDto, String> {
    update_beat_grid_service(&state, track_id, op).map_err(String::from)
}
