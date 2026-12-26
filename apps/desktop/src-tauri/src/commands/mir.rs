//! Phase-1 MIR acoustic detail (`get_track_mir`), run-length compressed `PVDI` vocal span
//! extraction, and zero-redecode 1-click **"Set Bar 1"** re-anchoring (`set_track_bar_one`).

use std::fs;
use std::path::Path;

use opendj_analyzer::{
    FourOnTheFloorSegmenter, PhraseSegmenterConfig, patch_anlz_cache_mir, read_anlz_cache_triplet,
    reanchor_track_bar_one,
};
use opendj_core::VocalPresence;
use opendj_formats::anlz::{AnlzFile, AnlzMirPatch, AnlzSection};
use tauri::State;

use crate::dto::{
    BarOneReanchorResultDto, TrackMirDetailDto, VocalClassDto, VocalSpanDto, usize_to_u32,
};
use crate::error::{BackendError, Result};
use crate::state::AppState;

/// Maximum brief silent-frame gap merged inside one contiguous RLE vocal span (`~140 ms` @ 21.53 fps).
const PVDI_BRIDGE_GAP_FRAMES: usize = 3;

/// Hard upper bound on run-length compressed `PVDI` spans returned over IPC so payload JSON stays
/// strictly `< 4 KB` per track even on multi-hour mixes.
pub const MAX_COMPRESSED_VOCAL_SPANS: usize = 64;

// ============================================================================
// Pure-Rust Service Methods
// ============================================================================

/// Fetches Phase-1 MIR descriptors, 0-indexed phrases, and run-length compressed `PVDI` vocal
/// spans (from local `.2EX` if present) for `track_id`.
///
/// Un-analyzed tracks without a `track_mir_features` row return a graceful default
/// [`TrackMirDetailDto`] (`has_mir = false`, empty phrases & vocal spans) rather than failing.
///
/// # Errors
/// Returns [`BackendError::NotFound`] if `track_id` does not exist in `opendj.db`, or
/// [`BackendError::Db`] on query failure.
pub fn get_track_mir_service(state: &AppState, track_id: i64) -> Result<TrackMirDetailDto> {
    let track = state
        .db()
        .get_track_by_id(track_id)?
        .ok_or_else(|| BackendError::NotFound(format!("track {track_id} not found")))?;

    let anlz_dir = state.resolve_track_anlz_dir(&track);
    let vocal_spans = read_local_pvdi(&anlz_dir)
        .map(|pvdi| compress_pvdi_vocal_spans(&pvdi))
        .unwrap_or_default();

    let has_clap_embedding = state.has_clap_embedding_for_track(track_id);
    let Some(bundle) = state.db().get_track_mir_and_phrases(track_id)? else {
        let mut dto = TrackMirDetailDto::unanalyzed(track_id);
        dto.vocal_spans = vocal_spans;
        dto.has_clap_embedding = has_clap_embedding;
        tracing::debug!(
            track_id,
            has_mir = false,
            has_clap_embedding,
            vocal_spans = dto.vocal_spans.len(),
            "loaded unanalyzed track MIR placeholder"
        );
        return Ok(dto);
    };

    let mut dto =
        TrackMirDetailDto::from_persisted(track_id, bundle.mir, bundle.phrases, vocal_spans);
    dto.has_clap_embedding = has_clap_embedding;
    tracing::debug!(
        track_id,
        has_mir = true,
        mir_version = dto.mir_version,
        energy_overall = dto.energy_overall,
        energy_1_10 = dto.energy_1_10,
        phrase_confidence_x1000 = dto.phrase_confidence_x1000,
        bar_one_verified = dto.bar_one_verified,
        phrases = dto.phrases.len(),
        vocal_spans = dto.vocal_spans.len(),
        "loaded track MIR detail"
    );
    Ok(dto)
}

/// Performs 1-click **"Set Bar 1"** zero-redecode re-anchoring at `(time_ms, time_us)`:
/// 1. Snaps `(time_ms, time_us)` to the nearest beat entry in `track_id`'s beatgrid.
/// 2. Runs [`opendj_analyzer::reanchor_track_bar_one`] using cached `beat_features_blob` (or
///    local ANLZ fallback for legacy tracks).
/// 3. Atomically updates `beat_grids`, `track_phrases`, and `track_mir_features` (`bar_one_verified
///    = true`) via [`opendj_db::LibraryDb::apply_bar_one_reanchor`].
/// 4. Patches local `.DAT` (`PQTZ`) and `.EXT` (`PQT2` + `PSSI`) when present on disk.
/// 5. Hot-swaps any live deck currently loaded with `track_id` without re-decoding PCM.
///
/// # Errors
/// Returns [`BackendError`] if `time_us > 999`, the track or beatgrid is missing, beat features
/// cannot be obtained, or DB/ANLZ/audio sync fails.
#[allow(clippy::similar_names)]
pub fn set_track_bar_one_service(
    state: &AppState,
    track_id: i64,
    time_ms: u32,
    time_us: u16,
) -> Result<BarOneReanchorResultDto> {
    if time_us > 999 {
        return Err(BackendError::InvalidArgument(format!(
            "time_us must be in 0..=999, got {time_us}"
        )));
    }

    let detail = state
        .db()
        .get_track_detail(track_id)?
        .ok_or_else(|| BackendError::NotFound(format!("track {track_id} not found")))?;

    let grid = detail.beat_grid.ok_or_else(|| {
        BackendError::InvalidArgument(format!("track {track_id} has no beatgrid to re-anchor"))
    })?;
    if grid.entries.is_empty() {
        return Err(BackendError::InvalidArgument(format!(
            "track {track_id} beatgrid has zero beat entries"
        )));
    }

    let target_us = u64::from(time_ms)
        .saturating_mul(1_000)
        .saturating_add(u64::from(time_us));
    let anchor_beat_idx = grid
        .entries
        .iter()
        .enumerate()
        .min_by_key(|(_, entry)| entry.timestamp_us().abs_diff(target_us))
        .map(|(idx, _)| idx)
        .ok_or_else(|| BackendError::InvalidArgument("beatgrid has no entries".to_owned()))?;

    let mir_opt = state.db().get_track_mir(track_id)?;
    let beat_features_blob = mir_opt
        .as_ref()
        .and_then(|mir| mir.beat_features_blob.as_deref());

    let anlz_dir = state.resolve_track_anlz_dir(&detail.track);
    let fallback_anlz = if beat_features_blob.is_none() && anlz_dir.join("ANLZ0000.DAT").is_file() {
        Some(read_anlz_cache_triplet(&anlz_dir)?)
    } else {
        None
    };

    let integrated_lufs = detail
        .track
        .loudness_info()
        .map_or(-9.0, |l| l.integrated_lufs);

    let reanchored = reanchor_track_bar_one(
        &grid,
        anchor_beat_idx,
        beat_features_blob,
        fallback_anlz.as_ref(),
        integrated_lufs,
        &FourOnTheFloorSegmenter,
        &PhraseSegmenterConfig::default(),
    )?;

    state.db().apply_bar_one_reanchor(
        track_id,
        reanchored.beat_grid.clone(),
        reanchored.segmentation.phrases.clone(),
        reanchored.updated_mir_fields.clone(),
    )?;

    let anlz_patched =
        if anlz_dir.join("ANLZ0000.DAT").is_file() || anlz_dir.join("ANLZ0000.EXT").is_file() {
            let song_structure = (!reanchored.segmentation.song_structure.phrases.is_empty())
                .then_some(&reanchored.segmentation.song_structure);
            let patch = AnlzMirPatch {
                beat_grid: Some(&reanchored.beat_grid),
                song_structure,
                scramble_pssi: false,
                vocal_presence: None,
            };
            patch_anlz_cache_mir(&anlz_dir, &patch)?;
            true
        } else {
            false
        };

    let synced_decks = state.sync_loaded_decks_for_track(track_id)?;
    let mir = get_track_mir_service(state, track_id)?;

    tracing::info!(
        track_id,
        time_ms,
        time_us,
        anchor_beat_idx,
        beat_num_offset = reanchored.beat_grid.beat_num_offset,
        phrases = mir.phrases.len(),
        phrase_confidence_x1000 = mir.phrase_confidence_x1000,
        synced_decks,
        anlz_patched,
        "applied Set Bar 1 reanchor and live deck hot-swap"
    );

    Ok(BarOneReanchorResultDto {
        beat_grid: reanchored.beat_grid.into(),
        mir,
        synced_decks: usize_to_u32(synced_decks),
        anlz_patched,
    })
}

/// Reads an optional `PVDI` [`VocalPresence`] section from `<anlz_dir>/ANLZ0000.2EX`.
pub(crate) fn read_local_pvdi(anlz_dir: &Path) -> Option<VocalPresence> {
    let ex2_path = anlz_dir.join("ANLZ0000.2EX");
    if !ex2_path.is_file() {
        return None;
    }
    let raw = fs::read(&ex2_path).ok()?;
    let parsed = AnlzFile::parse(&raw).ok()?;
    for section in parsed.sections {
        if let AnlzSection::Pvdi(pvdi) = section {
            return Some(VocalPresence {
                hop_samples: pvdi.hop_samples,
                sample_rate_hz: pvdi.sample_rate_hz,
                levels: pvdi.levels,
            });
        }
    }
    None
}

/// Run-length compresses quantized `PVDI` (`0..=4`) frames into compact [`VocalSpanDto`] intervals
/// capped at [`MAX_COMPRESSED_VOCAL_SPANS`] so IPC payloads stay strictly `< 4 KB`.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn compress_pvdi_vocal_spans(pvdi: &VocalPresence) -> Vec<VocalSpanDto> {
    if pvdi.levels.is_empty() || pvdi.sample_rate_hz == 0 || pvdi.hop_samples == 0 {
        return Vec::new();
    }

    let fps = f64::from(pvdi.sample_rate_hz) / f64::from(pvdi.hop_samples);
    let mut raw_runs: Vec<(usize, usize, u8)> = Vec::new();
    let mut active_start: Option<usize> = None;
    let mut active_end = 0_usize;
    let mut peak = 0_u8;

    for (idx, &level) in pvdi.levels.iter().enumerate() {
        if level >= 1 {
            match active_start {
                None => {
                    active_start = Some(idx);
                    active_end = idx + 1;
                    peak = level.min(4);
                }
                Some(_) => {
                    if idx.saturating_sub(active_end) <= PVDI_BRIDGE_GAP_FRAMES {
                        active_end = idx + 1;
                        peak = peak.max(level.min(4));
                    } else {
                        if let Some(start) = active_start {
                            raw_runs.push((start, active_end, peak));
                        }
                        active_start = Some(idx);
                        active_end = idx + 1;
                        peak = level.min(4);
                    }
                }
            }
        }
    }
    if let Some(start) = active_start {
        raw_runs.push((start, active_end, peak));
    }

    // Coalesce shortest gaps if an unusually dense long recording exceeds MAX_COMPRESSED_VOCAL_SPANS.
    while raw_runs.len() > MAX_COMPRESSED_VOCAL_SPANS {
        let mut best_idx = 0_usize;
        let mut best_gap = usize::MAX;
        for i in 0..raw_runs.len().saturating_sub(1) {
            let gap = raw_runs[i + 1].0.saturating_sub(raw_runs[i].1);
            if gap < best_gap {
                best_gap = gap;
                best_idx = i;
            }
        }
        let next = raw_runs.remove(best_idx + 1);
        let cur = &mut raw_runs[best_idx];
        cur.1 = next.1;
        cur.2 = cur.2.max(next.2);
    }

    raw_runs
        .into_iter()
        .map(|(start_idx, end_idx, peak_level)| {
            let start_ms = ((start_idx as f64 / fps) * 1_000.0).round() as u32;
            let end_ms = ((end_idx as f64 / fps) * 1_000.0)
                .round()
                .max(f64::from(start_ms) + 1.0) as u32;
            let dur_ms = end_ms.saturating_sub(start_ms);
            let vocal_class = if peak_level >= 3 && dur_ms >= 600 {
                VocalClassDto::Lead
            } else {
                VocalClassDto::Chops
            };
            VocalSpanDto {
                start_ms,
                end_ms,
                peak_level,
                vocal_class,
            }
        })
        .collect()
}

// ============================================================================
// Tauri v2 IPC Commands (zero-drift tauri-specta)
// ============================================================================

/// Returns Phase-1 MIR acoustic features, 0-indexed musical phrases, and run-length compressed
/// `PVDI` vocal spans (`< 4 KB`) for `track_id`.
///
/// # Errors
/// Returns an error string if `track_id` does not exist or database access fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn get_track_mir(
    state: State<'_, AppState>,
    track_id: i64,
) -> std::result::Result<TrackMirDetailDto, String> {
    get_track_mir_service(&state, track_id).map_err(String::from)
}

/// Anchors Bar 1 (downbeat) at `(time_ms, time_us)` with zero audio re-decode, re-segments
/// phrases, persists atomically, patches local `.DAT`/`.EXT` ANLZ files, and live-updates any
/// deck currently playing `track_id`.
///
/// # Errors
/// Returns an error string if `time_us > 999`, the track or beatgrid is missing, or re-anchoring
/// fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value, clippy::similar_names)]
pub fn set_track_bar_one(
    state: State<'_, AppState>,
    track_id: i64,
    time_ms: u32,
    time_us: u16,
) -> std::result::Result<BarOneReanchorResultDto, String> {
    set_track_bar_one_service(&state, track_id, time_ms, time_us).map_err(String::from)
}
