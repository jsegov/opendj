//! USB Sync Manager commands: mounted volume discovery (`statvfs` capacity/free space + existing
//! Pioneer `export.pdb` / `opendsync.manifest` inspection), non-destructive manifest diff preview
//! (including >1,000-track playlist split warnings), and streaming USB export execution.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use opendj_core::{PlaylistNode, TrackId};
use opendj_export::{
    EXPORT_PDB_DRIVE_PATH, ExportConfig, MANIFEST_DRIVE_PATH, ReconcilePolicy, SyncManifest,
    TargetSyncState, build_export_plan, compute_playlist_tree_digest, diff_manifest,
    drive_rel_to_host_path, export_from_db, inspect_target, load_selection_from_db,
    query_available_space, reconstruct_foreign_plan, split_oversized_playlists,
};
use tauri::State;
use tauri::ipc::Channel;

use crate::dto::{
    ExportPreviewDto, ExportProgressEvent, ExportRequestDto, ExportSummaryDto, ExportWarningDto,
    VolumeInfoDto, usize_to_u32,
};
use crate::error::{BackendError, Result};
use crate::state::{AppState, validate_export_target_path};

// ============================================================================
// Mounted Volume Discovery
// ============================================================================

/// Inspects a single directory/mount point for total/free bytes and existing Pioneer USB export
/// databases (`export.pdb`, `opendsync.manifest`).
#[must_use]
pub fn inspect_volume_dir(mount_path: &Path) -> Option<VolumeInfoDto> {
    if !mount_path.is_dir() {
        return None;
    }
    let name = mount_path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| mount_path.display().to_string());

    let (total_bytes, free_bytes) = query_volume_space(mount_path).unwrap_or((0, 0));

    let pdb_path = drive_rel_to_host_path(mount_path, EXPORT_PDB_DRIVE_PATH).ok();
    let manifest_path = drive_rel_to_host_path(mount_path, MANIFEST_DRIVE_PATH).ok();

    let has_export_pdb = pdb_path.as_ref().is_some_and(|p| p.is_file());
    let has_opendsync_manifest = manifest_path.as_ref().is_some_and(|p| p.is_file());
    let manifest_track_count = manifest_path
        .as_ref()
        .filter(|p| p.is_file())
        .and_then(|p| fs::read(p).ok())
        .and_then(|bytes| SyncManifest::from_bytes(&bytes).ok())
        .map(|m| usize_to_u32(m.tracks.len()));

    Some(VolumeInfoDto {
        name,
        mount_path: mount_path.display().to_string(),
        total_bytes,
        free_bytes,
        has_export_pdb,
        has_opendsync_manifest,
        manifest_track_count,
    })
}

/// Scans mounted external volumes (`/Volumes/*` on macOS; `/media/*` & `/mnt/*` on Linux),
/// skipping the OS root filesystem symlink.
///
/// # Errors
/// Returns [`BackendError::Io`] only if enumerating a present mount root fails unexpectedly.
pub fn list_mounted_volumes_service() -> Result<Vec<VolumeInfoDto>> {
    let mut volumes = Vec::new();
    let roots: &[&str] = if cfg!(target_os = "macos") {
        &["/Volumes"]
    } else {
        &["/media", "/mnt"]
    };

    for root_str in roots {
        let root = Path::new(root_str);
        if !root.is_dir() {
            continue;
        }
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            // Skip macOS root volume symlink (`/Volumes/Macintosh HD` -> `/`).
            if let Ok(canon) = fs::canonicalize(&path)
                && canon == Path::new("/")
            {
                continue;
            }
            if let Some(info) = inspect_volume_dir(&path) {
                volumes.push(info);
            }
        }
    }

    volumes.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(volumes)
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn query_volume_space(path: &Path) -> Option<(u64, u64)> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let existing = path.ancestors().find(|p| p.exists())?;
    let c_path = CString::new(existing.as_os_str().as_bytes()).ok()?;

    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
    // SAFETY: `c_path` is a valid NUL-terminated path string and `stat.as_mut_ptr()` points to
    // properly aligned, writable stack storage for `libc::statvfs`.
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), stat.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: `libc::statvfs` returned `0`, guaranteeing that `stat` was fully initialized by the OS.
    let stat = unsafe { stat.assume_init() };

    #[allow(clippy::useless_conversion)]
    let block_size = if stat.f_frsize != 0 {
        u64::try_from(stat.f_frsize).unwrap_or(0)
    } else {
        u64::try_from(stat.f_bsize).unwrap_or(0)
    };
    #[allow(clippy::useless_conversion)]
    let total_blocks = u64::from(stat.f_blocks);
    #[allow(clippy::useless_conversion)]
    let avail_blocks = u64::from(stat.f_bavail);

    Some((
        total_blocks.saturating_mul(block_size),
        avail_blocks.saturating_mul(block_size),
    ))
}

#[cfg(not(unix))]
fn query_volume_space(_path: &Path) -> Option<(u64, u64)> {
    None
}

// ============================================================================
// Preview & Export Service Methods
// ============================================================================

/// Builds an [`ExportConfig`] from an [`ExportRequestDto`] after validating `target_root`.
fn build_export_config(state: &AppState, request: &ExportRequestDto) -> Result<ExportConfig> {
    let target_root = validate_export_target_path(&request.target_root)?;
    let mut cfg = ExportConfig::new(target_root, state.anlz_cache_dir().to_path_buf());
    cfg.playlist_names.clone_from(&request.playlist_names);
    cfg.playlist_limit_policy = request.playlist_limit_policy.into();
    cfg.reconcile_policy = request.reconcile_policy.into();
    cfg.flash_profile = request.flash_profile.into();
    if let Some(name) = request
        .device_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        name.clone_into(&mut cfg.device_name);
    }
    if let Some(user) = request
        .dj_username
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        user.clone_into(&mut cfg.dj_username);
    }
    Ok(cfg)
}

/// Computes a fast, strictly non-destructive manifest diff preview and >1,000-track playlist split
/// warning report for `request`.
///
/// # Errors
/// Returns [`BackendError`] if path validation, DB query, target inspection, or planning fails.
pub fn preview_usb_export_service(
    state: &AppState,
    request: &ExportRequestDto,
) -> Result<ExportPreviewDto> {
    let cfg = build_export_config(state, request)?;
    let selection = load_selection_from_db(state.db(), &cfg.playlist_names)?;

    let target_state = inspect_target(&cfg.target_root, cfg.reconcile_policy)?;
    let (target_state_label, prev_manifest, reconcile_plan) = match target_state {
        TargetSyncState::FreshDrive => ("fresh", None, None),
        TargetSyncState::Managed(m) => {
            let foreign =
                reconstruct_foreign_plan(&cfg.target_root, &m, cfg.reconcile_policy)?.map(Box::new);
            ("managed", Some(m), foreign)
        }
        TargetSyncState::NeedsReconcile(plan) => ("needs_reconcile", None, Some(plan)),
    };

    let split_result = split_oversized_playlists(
        &selection.playlists,
        cfg.playlist_limit_policy,
        cfg.max_tracks_per_playlist,
    )?;
    let mut warnings = split_result.warnings;
    let export_playlists = split_result.nodes;
    let playlist_digest = compute_playlist_tree_digest(&export_playlists);

    let mut plan = build_export_plan(
        &selection,
        &cfg.anlz_cache_dir,
        prev_manifest.as_ref(),
        reconcile_plan.as_deref(),
    )?;
    warnings.append(&mut plan.warnings);

    let diff_started = Instant::now();
    let desired_entries: Vec<_> = plan
        .tracks
        .iter()
        .map(|p| p.manifest_entry.clone())
        .collect();
    let mut diff = diff_manifest(prev_manifest.as_ref(), &desired_entries, playlist_digest);

    if let Some(rec) = reconcile_plan.as_deref()
        && rec.policy == ReconcilePolicy::CleanSync
    {
        let desired_audio: HashSet<&str> = plan
            .tracks
            .iter()
            .map(|p| p.exported_audio_path.as_str())
            .collect();
        let mut desired_anlz: HashSet<String> = HashSet::with_capacity(plan.tracks.len() * 3);
        let mut desired_art: HashSet<u32> = HashSet::with_capacity(plan.artworks.len());
        for p in &plan.tracks {
            desired_anlz.extend(p.manifest_entry.anlz_file_paths());
            if p.artwork_id != 0 {
                desired_art.insert(p.artwork_id);
            }
        }
        diff.files_to_delete.extend(rec.stale_files_for_clean_sync(
            &desired_audio,
            &desired_anlz,
            &desired_art,
        ));
        diff.files_to_delete.sort_unstable();
        diff.files_to_delete.dedup();
        diff.pdb_needs_rebuild = true;
    }

    let diff_elapsed_ms = u64::try_from(diff_started.elapsed().as_millis()).unwrap_or(u64::MAX);

    let planned_by_uuid: HashMap<TrackId, usize> = plan
        .tracks
        .iter()
        .enumerate()
        .map(|(i, p)| (p.track_uuid, i))
        .collect();

    let mut estimated_bytes = 0_u64;
    for uuid in &diff.audio_to_copy {
        if let Some(&idx) = planned_by_uuid.get(uuid) {
            estimated_bytes = estimated_bytes.saturating_add(plan.tracks[idx].source_audio_size);
        }
    }
    estimated_bytes = estimated_bytes
        .saturating_add((diff.anlz_to_write.len() as u64).saturating_mul(256 * 1024))
        .saturating_add((diff.artwork_to_write.len() as u64).saturating_mul(32 * 1024));
    if diff.pdb_needs_rebuild {
        estimated_bytes = estimated_bytes.saturating_add(512 * 1024);
    }

    let existing_pdb_tracks = reconcile_plan
        .as_deref()
        .map_or(0, |r| usize_to_u32(r.existing_tracks.len()));

    Ok(ExportPreviewDto {
        target_root: cfg.target_root.display().to_string(),
        target_state: target_state_label.to_owned(),
        total_tracks: usize_to_u32(plan.tracks.len()),
        exported_playlists: usize_to_u32(count_leaf_playlists(&export_playlists)),
        unchanged_tracks: usize_to_u32(diff.unchanged_count),
        audio_to_copy: usize_to_u32(diff.audio_to_copy.len()),
        anlz_to_write: usize_to_u32(diff.anlz_to_write.len()),
        artwork_to_write: usize_to_u32(diff.artwork_to_write.len()),
        files_to_delete: usize_to_u32(diff.files_to_delete.len()),
        estimated_bytes_to_write: estimated_bytes,
        available_bytes: query_available_space(&cfg.target_root),
        existing_pdb_tracks,
        pdb_needs_rebuild: diff.pdb_needs_rebuild,
        diff_elapsed_ms,
        warnings: warnings.into_iter().map(ExportWarningDto::from).collect(),
    })
}

struct ResetExportFlag(Arc<std::sync::atomic::AtomicBool>);

impl Drop for ResetExportFlag {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Runs the full 10x USB export pipeline synchronously, emitting live [`ExportProgressEvent`]s to
/// `on_progress`.
///
/// # Errors
/// Returns [`BackendError::Conflict`] if another export is already in progress, or any
/// [`BackendError::Export`] failure.
pub fn run_usb_export_service<F>(
    state: &AppState,
    request: &ExportRequestDto,
    mut on_progress: F,
) -> Result<ExportSummaryDto>
where
    F: FnMut(ExportProgressEvent),
{
    let guard_flag = Arc::clone(state.export_running());
    if guard_flag
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err(BackendError::Conflict(
            "a USB export job is already running".to_owned(),
        ));
    }

    let _reset = ResetExportFlag(guard_flag);

    let cfg = build_export_config(state, request)?;
    let report = export_from_db(state.db(), &cfg, |prog| {
        on_progress(prog.into());
    })?;
    Ok(report.into())
}

fn count_leaf_playlists(nodes: &[PlaylistNode]) -> usize {
    let mut count = 0_usize;
    for node in nodes {
        match node {
            PlaylistNode::Playlist { .. } => count += 1,
            PlaylistNode::Folder { children, .. } => count += count_leaf_playlists(children),
        }
    }
    count
}

// ============================================================================
// Tauri v2 IPC Commands (zero-drift tauri-specta)
// ============================================================================

/// Scans mounted external volumes (`/Volumes/*` on macOS) with `statvfs` capacity/free space
/// and existing `export.pdb` / `opendsync.manifest` indicators.
///
/// # Errors
/// Returns an error string if enumerating mount points fails.
#[tauri::command]
#[specta::specta]
pub fn list_mounted_volumes() -> std::result::Result<Vec<VolumeInfoDto>, String> {
    list_mounted_volumes_service().map_err(String::from)
}

/// Computes a fast, non-destructive manifest diff preview and >1,000-track playlist split warnings
/// before writing to USB.
///
/// # Errors
/// Returns an error string if target path validation, DB lookup, or planning fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn preview_usb_export(
    state: State<'_, AppState>,
    request: ExportRequestDto,
) -> std::result::Result<ExportPreviewDto, String> {
    preview_usb_export_service(&state, &request).map_err(String::from)
}

/// Runs the 10x USB export pipeline on a background blocking thread, streaming live phase progress
/// and MB/s throughput over `on_progress`.
///
/// # Errors
/// Returns an error string if another export is running, target validation fails, or export fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub async fn run_usb_export(
    state: State<'_, AppState>,
    request: ExportRequestDto,
    on_progress: Channel<ExportProgressEvent>,
) -> std::result::Result<ExportSummaryDto, String> {
    let guard_flag = Arc::clone(state.export_running());
    if guard_flag
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err(
            BackendError::Conflict("a USB export job is already running".to_owned()).to_string(),
        );
    }

    let cfg = match build_export_config(&state, &request) {
        Ok(c) => c,
        Err(err) => {
            guard_flag.store(false, Ordering::Release);
            return Err(err.to_string());
        }
    };
    let db = state.db_arc();

    let join = tauri::async_runtime::spawn_blocking(move || {
        let _reset = ResetExportFlag(guard_flag);

        let report = export_from_db(&db, &cfg, |prog| {
            let _ = on_progress.send(prog.into());
        })?;
        Ok::<ExportSummaryDto, BackendError>(report.into())
    })
    .await
    .map_err(|err| format!("USB export worker panicked or cancelled: {err}"))?;

    join.map_err(String::from)
}

/// Helper kept public for verifying canonical path resolution with `PathBuf` in tests.
#[must_use]
pub fn resolve_volume_manifest_path(mount_root: &Path) -> Option<PathBuf> {
    drive_rel_to_host_path(mount_root, MANIFEST_DRIVE_PATH).ok()
}
