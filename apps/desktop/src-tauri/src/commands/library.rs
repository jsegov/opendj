//! Library queries, playlist management, `rekordbox.xml` import, and background folder analysis.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use opendj_analyzer::{
    AnalysisConfig, AnalyzerError, BatchAnalyzer, BatchJob, LOCAL_ANLZ_VERSION, write_anlz_cache,
};
use opendj_core::{AnalysisBundle, BeatAnalysisMode, MusicalKey, TrackId, TrackMetadata};
use opendj_db::{
    ArtworkInput, DbWriterHandle, FileStatEntry, FolderScanResult, LibraryDb, ScannedFile,
    TrackAnalysisUpdate, TrackSelector, TrackUpsert, detect_audio_format, f32_to_x100,
};
use opendj_decode::{AudioDecoder, DecodeOptions, FfmpegDecoder, StreamMetadata, compute_xxhash64};
use opendj_export::cache_artwork_thumbnail;
use tauri::{AppHandle, State};
use tauri_specta::Event;

use crate::dto::{
    AnalysisProgressEvent, BeatAnalysisModeDto, FolderImportStartDto, ImportSummaryDto,
    PlaylistDto, PlaylistTrackDto, TrackDetailDto, TrackPageDto, TrackQueryDto, usize_to_u32,
};
use crate::error::{BackendError, Result};
use crate::state::{AppState, validate_existing_path};

// ============================================================================
// Pure-Rust Service Methods (directly testable without a Tauri Webview)
// ============================================================================

/// Queries paginated tracks with optional FTS5 full-text search, filters, and multi-column sort.
///
/// # Errors
/// Returns [`BackendError`] if query validation or SQLite execution fails.
pub fn list_tracks_service(state: &AppState, query: &TrackQueryDto) -> Result<TrackPageDto> {
    let limit = query.limit.max(1);
    if let Some(search) = query
        .search
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let page = state.db().search_tracks(search, query.offset, limit)?;
        return Ok(page.into());
    }
    let db_query = query.to_db_query()?;
    let page = state.db().list_tracks(&db_query)?;
    Ok(page.into())
}

/// Fetches complete track detail (metadata + beatgrid + cues) by `track_id`.
///
/// # Errors
/// Returns [`BackendError::NotFound`] if `track_id` does not exist.
pub fn get_track_detail_service(state: &AppState, track_id: i64) -> Result<TrackDetailDto> {
    let detail = state
        .db()
        .get_track_detail(track_id)?
        .ok_or_else(|| BackendError::NotFound(format!("track {track_id} not found")))?;
    Ok(detail.into())
}

/// Returns the full recursive folder/playlist tree with aggregated track counts.
///
/// # Errors
/// Returns [`BackendError::Db`] on query failure.
pub fn list_playlists_service(state: &AppState) -> Result<Vec<PlaylistDto>> {
    let tree = state.db().playlist_tree()?;
    Ok(tree.into_iter().map(PlaylistDto::from).collect())
}

/// Returns the ordered tracks inside a leaf playlist.
///
/// # Errors
/// Returns [`BackendError::Db`] on query failure.
pub fn get_playlist_tracks_service(
    state: &AppState,
    playlist_id: i64,
) -> Result<Vec<PlaylistTrackDto>> {
    let entries = state.db().playlist_tracks(playlist_id)?;
    Ok(entries.into_iter().map(PlaylistTrackDto::from).collect())
}

/// Creates a new folder (`is_folder = true`) or leaf playlist (`is_folder = false`).
///
/// # Errors
/// Returns [`BackendError`] on invalid name/parent or database error.
pub fn create_playlist_service(
    state: &AppState,
    parent_id: Option<i64>,
    name: &str,
    is_folder: bool,
) -> Result<i64> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(BackendError::InvalidArgument(
            "playlist name must not be empty".to_owned(),
        ));
    }
    Ok(state
        .db()
        .create_playlist(parent_id, trimmed, is_folder, None)?)
}

/// Deletes a playlist or folder (cascading descendants and links).
///
/// # Errors
/// Returns [`BackendError::Db`] on database error.
pub fn delete_playlist_service(state: &AppState, playlist_id: i64) -> Result<bool> {
    Ok(state.db().delete_playlist(playlist_id)?)
}

/// Appends tracks to a leaf playlist and returns the number of rows linked.
///
/// # Errors
/// Returns [`BackendError::Db`] if the playlist is missing, is a folder, or a track is missing.
pub fn add_tracks_to_playlist_service(
    state: &AppState,
    playlist_id: i64,
    track_ids: Vec<i64>,
) -> Result<u32> {
    let added = state.db().add_tracks_to_playlist(playlist_id, track_ids)?;
    Ok(usize_to_u32(added))
}

/// Removes all occurrences of `track_id` from `playlist_id` and returns removed count.
///
/// # Errors
/// Returns [`BackendError::Db`] on database error.
pub fn remove_track_from_playlist_service(
    state: &AppState,
    playlist_id: i64,
    track_id: i64,
) -> Result<u32> {
    let removed = state
        .db()
        .remove_track_from_playlist(playlist_id, track_id)?;
    Ok(usize_to_u32(removed))
}

/// Imports a `rekordbox.xml` file in one fast batched transaction.
///
/// # Errors
/// Returns [`BackendError`] if the path is invalid, unreadable, or fails XML parsing/DB import.
pub fn import_rekordbox_xml_service(state: &AppState, path: &str) -> Result<ImportSummaryDto> {
    let canonical = validate_existing_path(path)?;
    if !canonical.is_file() {
        return Err(BackendError::InvalidArgument(format!(
            "rekordbox.xml path is not a file: '{}'",
            canonical.display()
        )));
    }
    let summary = state.db().import_rekordbox_xml(&canonical)?;
    Ok(summary.into())
}

/// Scans one or more audio files and/or folders (e.g., from OS drag-and-drop or multi-file
/// selection), spawns a single background `BatchAnalyzer` worker persisting local ANLZ caches
/// and batched `opendj.db` rows, and invokes `emit_progress` for every update.
///
/// Mixed drops containing unrelated non-audio files (such as `.DS_Store` or artwork images)
/// silently tally them in `ignored_files` while analyzing all valid audio files. If no path
/// contains a supported audio file (and no directory was provided), returns
/// [`BackendError::InvalidArgument`].
///
/// # Errors
/// Returns [`BackendError::Conflict`] if an import/analysis job is already running, or
/// [`BackendError::InvalidArgument`] if `paths` is empty or contains invalid paths.
pub fn import_paths_service<F>(
    state: &AppState,
    paths: &[String],
    mode: BeatAnalysisModeDto,
    emit_progress: F,
) -> Result<FolderImportStartDto>
where
    F: Fn(AnalysisProgressEvent) + Send + Sync + 'static,
{
    let canonical_targets = canonicalize_unique_targets(paths)?;

    let coordinator = Arc::clone(state.analysis());
    if coordinator
        .running
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err(BackendError::Conflict(
            "a folder import/analysis job is already running".to_owned(),
        ));
    }
    coordinator.cancel_requested.store(false, Ordering::Release);

    let existing_stats = match state.db().file_stats_map() {
        Ok(file_stats) => file_stats,
        Err(err) => {
            coordinator.running.store(false, Ordering::Release);
            return Err(err.into());
        }
    };

    let allow_ignored_files = canonical_targets.len() > 1;
    let scan = match scan_multiple_targets(
        state.db(),
        &canonical_targets,
        &existing_stats,
        allow_ignored_files,
    ) {
        Ok(s) => s,
        Err(err) => {
            coordinator.running.store(false, Ordering::Release);
            return Err(err);
        }
    };

    let queued_new = usize_to_u32(scan.new_files.len());
    let queued_modified = usize_to_u32(scan.modified_files.len());
    let skipped_unchanged = usize_to_u32(scan.unchanged_count);
    let ignored_files = usize_to_u32(scan.ignored_count);

    let mut work = Vec::with_capacity(scan.new_files.len() + scan.modified_files.len());
    work.extend(scan.new_files);
    work.extend(scan.modified_files);

    let label = if let [only] = canonical_targets.as_slice() {
        only.display().to_string()
    } else {
        format!("{} items", canonical_targets.len())
    };

    let start_dto = FolderImportStartDto {
        path: label,
        queued_new,
        queued_modified,
        skipped_unchanged,
        ignored_files,
    };

    if work.is_empty() {
        coordinator.running.store(false, Ordering::Release);
        emit_progress(AnalysisProgressEvent {
            status: "completed".to_owned(),
            completed: 0,
            total: 0,
            succeeded: 0,
            failed: 0,
            current_file: None,
            message: Some("All files up to date".to_owned()),
        });
        return Ok(start_dto);
    }

    let db = state.db_arc();
    let cache_dir = state.anlz_cache_dir().to_path_buf();
    let artwork_cache_dir = state.artwork_cache_dir().to_path_buf();
    let beat_mode: BeatAnalysisMode = mode.into();
    let coord_bg = Arc::clone(&coordinator);

    tracing::info!(
        target = %start_dto.path,
        queued_new,
        queued_modified,
        skipped_unchanged,
        ignored_files,
        "starting background music import and analysis"
    );

    let worker = thread::Builder::new()
        .name("opendj-folder-import".to_owned())
        .spawn(move || {
            run_background_analysis(
                &db,
                &cache_dir,
                &artwork_cache_dir,
                &work,
                &existing_stats,
                beat_mode,
                &coord_bg,
                &emit_progress,
            );
            coord_bg.running.store(false, Ordering::Release);
        })
        .map_err(|err| {
            coordinator.running.store(false, Ordering::Release);
            BackendError::Internal(format!("failed to spawn import worker: {err}"))
        })?;

    coordinator.set_worker(worker);
    Ok(start_dto)
}

/// Scans an audio folder or single file, spawns a background `BatchAnalyzer` worker persisting
/// local ANLZ caches and batched `opendj.db` rows, and invokes `emit_progress` for every update.
///
/// # Errors
/// Returns [`BackendError::Conflict`] if an import/analysis job is already running, or
/// [`BackendError::InvalidArgument`] if `path` is invalid.
pub fn import_folder_service<F>(
    state: &AppState,
    path: &str,
    mode: BeatAnalysisModeDto,
    emit_progress: F,
) -> Result<FolderImportStartDto>
where
    F: Fn(AnalysisProgressEvent) + Send + Sync + 'static,
{
    import_paths_service(state, &[path.to_owned()], mode, emit_progress)
}

// ============================================================================
// Tauri v2 IPC Commands (zero-drift tauri-specta)
// ============================================================================

/// Lists paginated library tracks with optional FTS5 full-text search, filters, and sorting.
///
/// # Errors
/// Returns an error string if filter validation or SQLite querying fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn list_tracks(
    state: State<'_, AppState>,
    query: TrackQueryDto,
) -> std::result::Result<TrackPageDto, String> {
    list_tracks_service(&state, &query).map_err(String::from)
}

/// Fetches full track metadata, beatgrid, and cues/loops by `track_id`.
///
/// # Errors
/// Returns an error string if `track_id` does not exist or querying fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn get_track_detail(
    state: State<'_, AppState>,
    track_id: i64,
) -> std::result::Result<TrackDetailDto, String> {
    get_track_detail_service(&state, track_id).map_err(String::from)
}

/// Returns the recursive playlist and folder hierarchy with aggregated track counts.
///
/// # Errors
/// Returns an error string if querying playlists fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn list_playlists(state: State<'_, AppState>) -> std::result::Result<Vec<PlaylistDto>, String> {
    list_playlists_service(&state).map_err(String::from)
}

/// Returns the ordered track list for a leaf playlist.
///
/// # Errors
/// Returns an error string if querying playlist tracks fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn get_playlist_tracks(
    state: State<'_, AppState>,
    playlist_id: i64,
) -> std::result::Result<Vec<PlaylistTrackDto>, String> {
    get_playlist_tracks_service(&state, playlist_id).map_err(String::from)
}

/// Creates a new folder (`is_folder = true`) or leaf playlist (`is_folder = false`).
///
/// # Errors
/// Returns an error string if the name/parent is invalid or insertion fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn create_playlist(
    state: State<'_, AppState>,
    parent_id: Option<i64>,
    name: String,
    is_folder: bool,
) -> std::result::Result<i64, String> {
    create_playlist_service(&state, parent_id, &name, is_folder).map_err(String::from)
}

/// Deletes a playlist or folder (cascading descendants and track links).
///
/// # Errors
/// Returns an error string if deletion fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn delete_playlist(
    state: State<'_, AppState>,
    playlist_id: i64,
) -> std::result::Result<bool, String> {
    delete_playlist_service(&state, playlist_id).map_err(String::from)
}

/// Appends tracks to a leaf playlist and returns the number of track entries added.
///
/// # Errors
/// Returns an error string if the playlist is missing, is a folder, or references missing tracks.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn add_tracks_to_playlist(
    state: State<'_, AppState>,
    playlist_id: i64,
    track_ids: Vec<i64>,
) -> std::result::Result<u32, String> {
    add_tracks_to_playlist_service(&state, playlist_id, track_ids).map_err(String::from)
}

/// Removes all occurrences of `track_id` from `playlist_id` and returns removed count.
///
/// # Errors
/// Returns an error string if removal fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn remove_track_from_playlist(
    state: State<'_, AppState>,
    playlist_id: i64,
    track_id: i64,
) -> std::result::Result<u32, String> {
    remove_track_from_playlist_service(&state, playlist_id, track_id).map_err(String::from)
}

/// Scans one or more audio files and/or folders (such as an OS drag-and-drop selection) and runs
/// background single-pass analysis, emitting typed `AnalysisProgressEvent` updates.
///
/// # Errors
/// Returns an error string if another analysis job is active or the paths are invalid.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn import_paths(
    app: AppHandle,
    state: State<'_, AppState>,
    paths: Vec<String>,
    mode: BeatAnalysisModeDto,
) -> std::result::Result<FolderImportStartDto, String> {
    import_paths_service(&state, &paths, mode, move |ev| {
        if let Err(err) = ev.emit(&app) {
            tracing::debug!(%err, "failed to emit AnalysisProgressEvent");
        }
    })
    .map_err(String::from)
}

/// Scans an audio folder or single file and runs background single-pass analysis, emitting typed
/// `AnalysisProgressEvent` updates.
///
/// # Errors
/// Returns an error string if another analysis job is active or the path is invalid.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn import_folder(
    app: AppHandle,
    state: State<'_, AppState>,
    path: String,
    mode: BeatAnalysisModeDto,
) -> std::result::Result<FolderImportStartDto, String> {
    import_folder_service(&state, &path, mode, move |ev| {
        if let Err(err) = ev.emit(&app) {
            tracing::debug!(%err, "failed to emit AnalysisProgressEvent");
        }
    })
    .map_err(String::from)
}

/// Requests cooperative cancellation of any currently running folder analysis job.
///
/// # Errors
/// Never returns an error in normal operation.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn cancel_analysis(state: State<'_, AppState>) -> std::result::Result<bool, String> {
    Ok(state.analysis().request_cancel())
}

/// Imports a `rekordbox.xml` file in one fast batched transaction.
///
/// # Errors
/// Returns an error string if the path is invalid or XML parsing/DB import fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn import_rekordbox_xml(
    state: State<'_, AppState>,
    path: String,
) -> std::result::Result<ImportSummaryDto, String> {
    import_rekordbox_xml_service(&state, &path).map_err(String::from)
}

// ============================================================================
// Background Batch Analysis Helpers
// ============================================================================

struct PendingTrackJob {
    scanned: ScannedFile,
    track_id: TrackId,
    probed_meta: Arc<Mutex<Option<StreamMetadata>>>,
}

fn scan_multiple_targets(
    db: &LibraryDb,
    targets: &[PathBuf],
    existing: &HashMap<String, FileStatEntry>,
    allow_ignored_files: bool,
) -> Result<FolderScanResult> {
    let mut combined = FolderScanResult::default();
    let mut seen_audio: HashSet<String> = HashSet::new();
    let mut saw_directory = false;
    let mut saw_audio_file = false;

    for target in targets {
        let meta = fs::metadata(target)?;
        if meta.is_dir() {
            saw_directory = true;
            let partial = db.scan_audio_folder(target)?;
            for f in partial.new_files {
                if seen_audio.insert(f.file_path.clone()) {
                    saw_audio_file = true;
                    combined.new_files.push(f);
                }
            }
            for f in partial.modified_files {
                if seen_audio.insert(f.file_path.clone()) {
                    saw_audio_file = true;
                    combined.modified_files.push(f);
                }
            }
            combined.unchanged_count = combined
                .unchanged_count
                .saturating_add(partial.unchanged_count);
            combined.ignored_count = combined.ignored_count.saturating_add(partial.ignored_count);
            continue;
        }

        let Some(format) = detect_audio_format(target) else {
            if allow_ignored_files {
                combined.ignored_count = combined.ignored_count.saturating_add(1);
                continue;
            }
            return Err(BackendError::InvalidArgument(format!(
                "'{}' does not have a supported audio file extension",
                target.display()
            )));
        };

        saw_audio_file = true;
        let file_path = target.to_string_lossy().into_owned();
        if !seen_audio.insert(file_path.clone()) {
            continue;
        }
        let file_size = meta.len();
        let mtime_ns = metadata_mtime_ns(&meta);
        match existing.get(&file_path) {
            None => combined.new_files.push(ScannedFile {
                path: target.clone(),
                file_path,
                format,
                file_size,
                mtime_ns,
            }),
            Some(stat) if stat.file_size == file_size && stat.mtime_ns == mtime_ns => {
                combined.unchanged_count = combined.unchanged_count.saturating_add(1);
            }
            Some(_) => combined.modified_files.push(ScannedFile {
                path: target.clone(),
                file_path,
                format,
                file_size,
                mtime_ns,
            }),
        }
    }

    if !saw_directory && !saw_audio_file {
        return Err(BackendError::InvalidArgument(
            "none of the dropped files have a supported audio extension (mp3, flac, wav, aiff, m4a, ogg, opus)".to_owned(),
        ));
    }

    Ok(combined)
}

fn canonicalize_unique_targets(paths: &[String]) -> Result<Vec<PathBuf>> {
    if paths.is_empty() {
        return Err(BackendError::InvalidArgument(
            "at least one file or folder path is required".to_owned(),
        ));
    }
    let mut canonical_targets = Vec::with_capacity(paths.len());
    let mut seen_targets = HashSet::with_capacity(paths.len());
    for raw in paths {
        let canonical = validate_existing_path(raw)?;
        if seen_targets.insert(canonical.clone()) {
            canonical_targets.push(canonical);
        }
    }
    Ok(canonical_targets)
}

#[allow(clippy::too_many_arguments)]
fn run_background_analysis<F>(
    db: &LibraryDb,
    cache_dir: &Path,
    artwork_cache_dir: &Path,
    work: &[ScannedFile],
    existing_stats: &HashMap<String, FileStatEntry>,
    beat_mode: BeatAnalysisMode,
    coordinator: &crate::state::AnalysisCoordinator,
    emit_progress: &F,
) where
    F: Fn(AnalysisProgressEvent) + Send + Sync,
{
    let total = usize_to_u32(work.len());
    emit_progress(progress_event("analyzing", 0, total, 0, 0, None, None));

    let cfg = AnalysisConfig {
        beat_mode,
        ..AnalysisConfig::default()
    };
    let batch_analyzer = match BatchAnalyzer::new(cfg) {
        Ok(b) => b,
        Err(err) => {
            emit_progress(progress_event(
                "failed",
                0,
                total,
                0,
                total,
                None,
                Some(err.to_string()),
            ));
            return;
        }
    };

    let writer = db.writer();
    let chunk_size = (batch_analyzer.worker_count().saturating_mul(2)).max(8);
    let mut completed = 0_u32;
    let mut succeeded = 0_u32;
    let mut failed = 0_u32;
    let mut cancelled = false;

    for slice in work.chunks(chunk_size) {
        if coordinator.cancel_requested.load(Ordering::Acquire) {
            cancelled = true;
            break;
        }

        let (pending, jobs) = prepare_batch_jobs(slice, existing_stats);
        let results = batch_analyzer.analyze_batch(jobs, |_| {});

        for (job_info, outcome) in pending.into_iter().zip(results) {
            completed = completed.saturating_add(1);
            let current_file = Some(job_info.scanned.file_path.clone());
            match outcome {
                Ok(bundle) => {
                    if let Err(err) = persist_analyzed_track(
                        db,
                        &writer,
                        cache_dir,
                        artwork_cache_dir,
                        &job_info,
                        bundle,
                    ) {
                        tracing::warn!(%err, file = %job_info.scanned.file_path, "failed to persist analyzed track");
                        failed = failed.saturating_add(1);
                    } else {
                        succeeded = succeeded.saturating_add(1);
                    }
                }
                Err(err) => {
                    tracing::warn!(%err, file = %job_info.scanned.file_path, "track analysis failed");
                    failed = failed.saturating_add(1);
                }
            }
            emit_progress(progress_event(
                "analyzing",
                completed,
                total,
                succeeded,
                failed,
                current_file,
                None,
            ));
        }
    }

    let flush_msg = db.flush().err().map(|e| e.to_string());
    let final_status = if flush_msg.is_some() {
        "failed"
    } else if cancelled {
        "cancelled"
    } else {
        "completed"
    };

    tracing::info!(
        status = final_status,
        completed,
        total,
        succeeded,
        failed,
        flush_error = ?flush_msg,
        "background music analysis finished"
    );

    emit_progress(progress_event(
        final_status,
        completed,
        total,
        succeeded,
        failed,
        None,
        flush_msg,
    ));
}

fn progress_event(
    status: &str,
    completed: u32,
    total: u32,
    succeeded: u32,
    failed: u32,
    current_file: Option<String>,
    message: Option<String>,
) -> AnalysisProgressEvent {
    AnalysisProgressEvent {
        status: status.to_owned(),
        completed,
        total,
        succeeded,
        failed,
        current_file,
        message,
    }
}

fn prepare_batch_jobs(
    files: &[ScannedFile],
    existing: &HashMap<String, FileStatEntry>,
) -> (Vec<PendingTrackJob>, Vec<BatchJob>) {
    let mut pending = Vec::with_capacity(files.len());
    let mut jobs = Vec::with_capacity(files.len());

    for scanned in files {
        let track_id = existing
            .get(&scanned.file_path)
            .map_or_else(TrackId::new, |stat| stat.uuid);
        let file_name = scanned
            .path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("track");
        let ppth = format!("?/{file_name}");
        let probed_meta: Arc<Mutex<Option<StreamMetadata>>> = Arc::new(Mutex::new(None));
        let probed_slot = Arc::clone(&probed_meta);
        let path_clone = scanned.path.clone();

        let job = BatchJob::new(track_id, ppth, move || {
            let decoder = FfmpegDecoder::open_with_options(
                &path_clone,
                DecodeOptions {
                    target_sample_rate: Some(44_100),
                    compute_hash: true,
                    capture_seek_index: true,
                },
            )
            .map_err(AnalyzerError::from)?;
            if let Ok(mut guard) = probed_slot.lock() {
                *guard = Some(decoder.metadata().clone());
            }
            let boxed: Box<dyn AudioDecoder> = Box::new(decoder);
            Ok(boxed)
        });

        pending.push(PendingTrackJob {
            scanned: scanned.clone(),
            track_id,
            probed_meta,
        });
        jobs.push(job);
    }

    (pending, jobs)
}

fn persist_analyzed_track(
    db: &LibraryDb,
    writer: &DbWriterHandle,
    cache_dir: &Path,
    artwork_cache_dir: &Path,
    job: &PendingTrackJob,
    bundle: AnalysisBundle,
) -> Result<()> {
    let anlz_paths = write_anlz_cache(cache_dir, job.track_id, &bundle)?;
    let anlz_dir = anlz_paths.dir.to_string_lossy().into_owned();
    let probed = job.probed_meta.lock().ok().and_then(|mut g| g.take());

    let artwork_id = if let Some(art) = probed.as_ref().and_then(|m| m.tags.artwork.as_ref()) {
        let art_hash = compute_xxhash64(&art.data).to_hex();
        match cache_artwork_thumbnail(artwork_cache_dir, &art_hash, &art.data, &art.mime_type) {
            Ok(cached) => {
                let id = db.upsert_artwork(ArtworkInput {
                    hash: cached.hash,
                    mime_type: cached.mime_type,
                    bytes: None,
                    local_path: Some(cached.local_path.to_string_lossy().into_owned()),
                    width: cached.width,
                    height: cached.height,
                })?;
                Some(id)
            }
            Err(err) => {
                tracing::warn!(
                    %err,
                    file = %job.scanned.file_path,
                    "failed to cache external artwork thumbnail; skipping cover art"
                );
                None
            }
        }
    } else {
        None
    };

    let now_secs = now_unix_secs();
    let detected_bpm_x100 = bundle
        .beat_grid
        .as_ref()
        .and_then(opendj_core::BeatGrid::average_bpm_x100);
    let detected_key = bundle.key;

    let metadata = build_track_metadata(
        job,
        probed.as_ref(),
        &bundle,
        &anlz_dir,
        detected_bpm_x100,
        detected_key,
    );

    let mut upsert = TrackUpsert::from_metadata(metadata);
    upsert.mtime_ns = job.scanned.mtime_ns;
    upsert.artwork_id = artwork_id;
    upsert.anlz_dir = Some(anlz_dir.clone());
    upsert.anlz_version = Some(LOCAL_ANLZ_VERSION);
    upsert.analyzed_at = Some(now_secs);
    if let Some(loudness) = bundle.loudness {
        upsert = upsert.with_loudness(loudness);
    }

    let duration_ms = upsert.metadata.duration_ms;
    let sample_rate_hz = upsert.metadata.sample_rate_hz;
    let channels = upsert.metadata.channels;
    let bitrate_kbps = upsert.metadata.bitrate_kbps;
    let lufs_x100 = bundle.loudness.and_then(|l| f32_to_x100(l.integrated_lufs));
    let true_peak_x100 = bundle.loudness.and_then(|l| f32_to_x100(l.true_peak_dbtp));
    let auto_gain_x100 = bundle.loudness.and_then(|l| f32_to_x100(l.auto_gain_db));

    let phrases = (!bundle.phrases.is_empty()).then_some(bundle.phrases);
    writer.upsert_track(upsert)?;
    writer.update_analysis(TrackAnalysisUpdate {
        target: TrackSelector::FilePath(job.scanned.file_path.clone()),
        audio_hash: bundle.audio_hash,
        duration_ms: Some(duration_ms),
        sample_rate_hz: Some(sample_rate_hz),
        channels: Some(channels),
        bitrate_kbps,
        bpm_x100: detected_bpm_x100,
        key: detected_key,
        lufs_x100,
        true_peak_x100,
        auto_gain_x100,
        anlz_dir: Some(anlz_dir),
        anlz_version: Some(LOCAL_ANLZ_VERSION),
        analyzed_at: Some(now_secs),
        beat_grid: bundle.beat_grid,
        mir_features: bundle.mir_features,
        phrases,
    })?;

    Ok(())
}

fn build_track_metadata(
    job: &PendingTrackJob,
    probed: Option<&StreamMetadata>,
    bundle: &AnalysisBundle,
    anlz_dir: &str,
    detected_bpm_x100: Option<u16>,
    detected_key: Option<MusicalKey>,
) -> TrackMetadata {
    let fallback_title = job
        .scanned
        .path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Untitled")
        .to_owned();

    let tags = probed.map(|m| &m.tags);
    let title = tags
        .and_then(|t| t.title.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(fallback_title);
    let artist = tags
        .and_then(|t| t.artist.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "Unknown Artist".to_owned());

    let computed_duration_ms = u32::try_from(
        bundle
            .total_samples
            .saturating_mul(1_000)
            .checked_div(u64::from(bundle.sample_rate_hz))
            .unwrap_or(0),
    )
    .unwrap_or(u32::MAX);

    let key = detected_key.or_else(|| {
        tags.and_then(|t| t.initial_key.as_deref())
            .and_then(|s| MusicalKey::parse(s).ok())
    });

    TrackMetadata {
        id: job.track_id,
        numeric_id: None,
        audio_hash: bundle.audio_hash,
        file_path: job.scanned.file_path.clone(),
        file_format: probed.map_or(job.scanned.format, |m| m.format),
        file_size_bytes: job.scanned.file_size,
        title,
        artist,
        album: tags.and_then(|t| t.album.clone()),
        album_artist: tags.and_then(|t| t.album_artist.clone()),
        remixer: tags.and_then(|t| t.remixer.clone()),
        composer: tags.and_then(|t| t.composer.clone()),
        genre: tags.and_then(|t| t.genre.clone()),
        label: tags.and_then(|t| t.label.clone()),
        comment: tags.and_then(|t| t.comment.clone()),
        isrc: tags.and_then(|t| t.isrc.clone()),
        track_number: tags.and_then(|t| t.track_number),
        disc_number: tags.and_then(|t| t.disc_number),
        year: tags.and_then(|t| t.year),
        duration_ms: probed
            .and_then(|m| m.duration_ms)
            .unwrap_or(computed_duration_ms),
        sample_rate_hz: probed.map_or(bundle.sample_rate_hz, |m| m.sample_rate_hz),
        channels: probed.map_or(2, |m| m.channels),
        bitrate_kbps: probed.and_then(|m| m.bitrate_kbps),
        bpm_x100: detected_bpm_x100.or_else(|| tags.and_then(|t| t.bpm_x100)),
        key,
        rating: 0,
        color_id: None,
        play_count: 0,
        date_added: None,
        artwork_id: None,
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: Some(anlz_dir.to_owned()),
    }
}

fn metadata_mtime_ns(meta: &fs::Metadata) -> i64 {
    let Ok(modified) = meta.modified() else {
        return 0;
    };
    match modified.duration_since(UNIX_EPOCH) {
        Ok(dur) => i64::try_from(dur.as_nanos()).unwrap_or(i64::MAX),
        Err(err) => {
            let neg = i64::try_from(err.duration().as_nanos()).unwrap_or(i64::MAX);
            neg.saturating_neg()
        }
    }
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_secs()).ok())
        .unwrap_or(0)
}
