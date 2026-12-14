//! High-level 10x USB export & incremental sync engine uniting reconciliation, playlist
//! splitting, O(1) manifest diffing, bounded parallel CPU prep, in-RAM `DeviceSQL` database
//! assembly, and directory-sorted sequential USB streaming.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crossbeam_channel as channel;
use opendj_core::{PlaylistNode, TrackId};
use opendj_db::{ArtworkRecord, LibraryDb, TrackQuery};
use opendj_formats::paths::artwork_bucket;

use crate::artwork::PreparedArtwork;
use crate::error::{
    ExportConfig, ExportError, ExportPhase, ExportProgress, ExportReport, ExportWarning,
    ReconcilePolicy, Result,
};
use crate::manifest::{
    MANIFEST_DRIVE_PATH, SyncManifest, compute_playlist_tree_digest, diff_manifest,
};
use crate::pdb_builder::{
    PdbBuildInput, SerializedSettingsBundle, build_device_databases, collect_pdb_track_inputs,
};
use crate::playlist_split::split_oversized_playlists;
use crate::prep::{
    AnlzPrepJob, ExportSelection, ExportTrackInput, PlannedTrack, PreparedAnlzPayload,
    build_export_plan, build_prep_pool, prepare_anlz_batch_parallel,
    prepare_artwork_batch_parallel,
};
use crate::reconcile::{
    EXPORT_EXT_PDB_DRIVE_PATH, EXPORT_PDB_DRIVE_PATH, TargetSyncState, inspect_target,
    reconstruct_foreign_plan,
};
use crate::writer::{
    DirCache, copy_file_sequential, delete_orphans_and_prune, drive_rel_to_host_path,
    final_volume_sync, query_available_space, write_bytes_atomic, write_bytes_no_fsync,
};

const PREP_CHUNK_SIZE: usize = 64;
const PREFLIGHT_SAFETY_MARGIN_BYTES: u64 = 1024 * 1024;

/// Loads the requested tracks, cues, beatgrids, artworks, and playlist tree from `db`.
///
/// When `playlist_names` is empty, selects the entire library and full playlist hierarchy.
/// When `playlist_names` is non-empty, filters the playlist tree to matching playlist/folder names
/// (case-insensitive exact match) and loads only the tracks referenced by those playlists.
///
/// # Errors
/// Returns [`ExportError::InvalidConfig`] if a named playlist does not exist in `db`, or
/// [`ExportError::Db`] on database query errors.
pub fn load_selection_from_db(
    db: &LibraryDb,
    playlist_names: &[String],
) -> Result<ExportSelection> {
    let full_tree = db.playlist_tree_core()?;
    let mut artwork_cache: HashMap<i64, Option<ArtworkRecord>> = HashMap::new();

    if playlist_names.is_empty() {
        let page = db.list_tracks(&TrackQuery {
            offset: 0,
            limit: u64::MAX,
            ..TrackQuery::default()
        })?;
        let mut tracks = Vec::with_capacity(page.tracks.len());
        for track in page.tracks {
            let input = hydrate_track_input(db, track, &mut artwork_cache)?;
            tracks.push(input);
        }
        return Ok(ExportSelection {
            tracks,
            playlists: full_tree,
        });
    }

    let mut matched_names: HashSet<String> = HashSet::new();
    let requested_lower: HashSet<String> = playlist_names
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let filtered_tree = filter_playlist_tree(&full_tree, &requested_lower, &mut matched_names);
    for raw_name in playlist_names {
        let norm = raw_name.trim().to_ascii_lowercase();
        if !norm.is_empty() && !matched_names.contains(&norm) {
            return Err(ExportError::InvalidConfig(format!(
                "requested playlist or folder '{raw_name}' was not found in database"
            )));
        }
    }

    let mut ordered_uuids = Vec::new();
    let mut seen_uuids = HashSet::new();
    collect_playlist_track_uuids(&filtered_tree, &mut seen_uuids, &mut ordered_uuids);

    let mut tracks = Vec::with_capacity(ordered_uuids.len());
    for uuid in ordered_uuids {
        if let Some(track) = db.get_track_by_uuid(uuid)? {
            let input = hydrate_track_input(db, track, &mut artwork_cache)?;
            tracks.push(input);
        }
    }

    Ok(ExportSelection {
        tracks,
        playlists: filtered_tree,
    })
}

/// Exports the library (or selected playlists) from `db` to `config.target_root`.
///
/// # Errors
/// Returns [`ExportError`] on DB query failure, missing source audio, insufficient volume space,
/// blocked oversized playlists, format encoding errors, or filesystem I/O errors.
pub fn export_from_db<F>(
    db: &LibraryDb,
    config: &ExportConfig,
    on_progress: F,
) -> Result<ExportReport>
where
    F: FnMut(ExportProgress),
{
    let selection = load_selection_from_db(db, &config.playlist_names)?;
    export_selection(&selection, config, on_progress)
}

/// Exports an explicit [`ExportSelection`] to `config.target_root` using the 10x hardware-grounded
/// pipeline (O(1) manifest diff -> 1× `statvfs` check -> Phase A orphan delete -> Phase B
/// directory-sorted buffered audio copy -> Phase C overlapped parallel ANLZ cue/PSSI prep &
/// `(P0XX, YYYYYYYY)` write -> Phase D overlapped parallel 80×80/240×240 artwork resize & `%05d`
/// write -> Phase E in-RAM PDB + settings + manifest sequential atomic write -> Phase F single
/// final volume sync).
///
/// # Errors
/// Returns [`ExportError`] if validation, reconciliation, pre-flight free-space check, prep, or
/// USB I/O fails.
#[allow(clippy::too_many_lines)]
pub fn export_selection<F>(
    selection: &ExportSelection,
    config: &ExportConfig,
    mut on_progress: F,
) -> Result<ExportReport>
where
    F: FnMut(ExportProgress),
{
    let total_started = Instant::now();
    emit_progress(
        &mut on_progress,
        ExportPhase::ScanningAndDiffing,
        0,
        0,
        0,
        0,
        total_started,
    );

    // 1. Inspect target drive: existing manifest vs foreign rekordbox export.pdb vs fresh drive.
    //    When a managed manifest carries `has_foreign_state` from an earlier `MergeExisting` run,
    //    reconstruct the untouched foreign baseline so Run 2+ continues preserving foreign rows
    //    (under `MergeExisting`) or cleans them up cleanly (under `CleanSync`).
    let target_state = inspect_target(&config.target_root, config.reconcile_policy)?;
    let (prev_manifest, reconcile_plan) = match target_state {
        TargetSyncState::FreshDrive => (None, None),
        TargetSyncState::Managed(m) => {
            let foreign =
                reconstruct_foreign_plan(&config.target_root, &m, config.reconcile_policy)?
                    .map(Box::new);
            (Some(m), foreign)
        }
        TargetSyncState::NeedsReconcile(plan) => (None, Some(plan)),
    };

    // 2. Validate / auto-split playlists exceeding legacy DeviceSQL's 1,000-track cap.
    let split_result = split_oversized_playlists(
        &selection.playlists,
        config.playlist_limit_policy,
        config.max_tracks_per_playlist,
    )?;
    let mut warnings = split_result.warnings;
    let export_playlists = split_result.nodes;
    let playlist_digest = compute_playlist_tree_digest(&export_playlists);

    // 3. Deterministic path/ID allocation + O(1) manifest diff.
    let mut plan = build_export_plan(
        selection,
        &config.anlz_cache_dir,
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

    let diff_elapsed_ms = elapsed_ms_u64(diff_started);

    // Fast no-op exit when 0 files changed and `export.pdb` is still intact on disk.
    let pdb_host_path = drive_rel_to_host_path(&config.target_root, EXPORT_PDB_DRIVE_PATH)?;
    if diff.is_noop() && pdb_host_path.is_file() {
        let total_elapsed_ms = elapsed_ms_u64(total_started);
        emit_progress(
            &mut on_progress,
            ExportPhase::Completed,
            0,
            0,
            0,
            0,
            total_started,
        );
        return Ok(ExportReport {
            target_root: config.target_root.clone(),
            total_tracks: plan.tracks.len(),
            exported_playlists: count_leaf_playlists(&export_playlists),
            audio_copied: 0,
            anlz_written: 0,
            artwork_written: 0,
            files_deleted: 0,
            unchanged_tracks: diff.unchanged_count,
            bytes_written: 0,
            databases_written: false,
            diff_elapsed_ms,
            pdb_build_elapsed_ms: 0,
            total_elapsed_ms,
            throughput_mb_per_sec: 0.0,
            reconcile_summary: None,
            warnings,
        });
    }

    // Index planned tracks by UUID for O(1) lookup across Phases B, C, D.
    let planned_idx_by_uuid: HashMap<TrackId, usize> = plan
        .tracks
        .iter()
        .enumerate()
        .map(|(i, p)| (p.track_uuid, i))
        .collect();

    // 4. Pre-flight: exactly 1× `statvfs()` free-space check before mutating the target drive.
    let estimated_bytes_total = estimate_delta_bytes(
        &plan,
        &planned_idx_by_uuid,
        &diff.audio_to_copy,
        &diff.anlz_to_write,
        &diff.artwork_to_write,
    );
    if !config.skip_free_space_check {
        let reclaimable = estimate_reclaimable_bytes(&config.target_root, &diff.files_to_delete);
        let required_bytes = estimated_bytes_total
            .saturating_add(PREFLIGHT_SAFETY_MARGIN_BYTES)
            .saturating_sub(reclaimable);
        if let Some(available_bytes) = query_available_space(&config.target_root)
            && available_bytes < required_bytes
        {
            return Err(ExportError::InsufficientSpace {
                required_bytes,
                available_bytes,
                target: config.target_root.clone(),
            });
        }
    }

    fs::create_dir_all(&config.target_root)?;
    let mut dir_cache = DirCache::new();
    let mut bytes_written = 0_u64;

    // 5. Phase A: Delete orphaned files and prune stale empty directories.
    let files_deleted = if diff.files_to_delete.is_empty() {
        0
    } else {
        emit_progress(
            &mut on_progress,
            ExportPhase::DeletingOrphans,
            0,
            diff.files_to_delete.len(),
            bytes_written,
            estimated_bytes_total,
            total_started,
        );
        let deleted = delete_orphans_and_prune(&config.target_root, &diff.files_to_delete)?;
        emit_progress(
            &mut on_progress,
            ExportPhase::DeletingOrphans,
            deleted,
            diff.files_to_delete.len(),
            bytes_written,
            estimated_bytes_total,
            total_started,
        );
        deleted
    };

    // 6. Phase B: Copy changed/new audio sorted by `(Artist, Album, File)` with 2–4 MiB buffers.
    let audio_copied = run_phase_b_audio(
        config,
        &plan,
        &planned_idx_by_uuid,
        &diff.audio_to_copy,
        &mut dir_cache,
        &mut bytes_written,
        estimated_bytes_total,
        total_started,
        &mut on_progress,
    )?;

    // Build shared bounded rayon prep pool (<= 8 workers) only if Phase C or D has work.
    let prep_pool = if !diff.anlz_to_write.is_empty() || !diff.artwork_to_write.is_empty() {
        Some(build_prep_pool(config.effective_prep_workers())?)
    } else {
        None
    };

    // 7. Phase C: Parallel CPU ANLZ cue/PSSI prep overlapped with `(P0XX, YYYYYYYY)`-sorted writes.
    let anlz_written = if let Some(pool) = &prep_pool
        && !diff.anlz_to_write.is_empty()
    {
        run_phase_c_anlz(
            pool,
            config,
            selection,
            &plan,
            &planned_idx_by_uuid,
            &diff.anlz_to_write,
            &mut dir_cache,
            &mut bytes_written,
            estimated_bytes_total,
            total_started,
            &mut on_progress,
        )?
    } else {
        0
    };

    // 8. Phase D: Parallel 80×80 & 240×240 artwork resize overlapped with `%05d`-sorted writes.
    let mut failed_artwork_ids: HashSet<u32> = HashSet::new();
    let artwork_written = if let Some(pool) = &prep_pool
        && !diff.artwork_to_write.is_empty()
    {
        run_phase_d_artwork(
            pool,
            config,
            &plan,
            &diff.artwork_to_write,
            &mut dir_cache,
            &mut bytes_written,
            estimated_bytes_total,
            total_started,
            &mut failed_artwork_ids,
            &mut warnings,
            &mut on_progress,
        )?
    } else {
        0
    };

    // If any artwork failed to decode, clear its `artwork_id` on planned tracks so `export.pdb`
    // and the manifest never point at a missing JPEG file.
    if !failed_artwork_ids.is_empty() {
        for p in &mut plan.tracks {
            if failed_artwork_ids.contains(&p.artwork_id) {
                p.artwork_id = 0;
                p.manifest_entry.artwork_id = 0;
                p.manifest_entry.art_hash = 0;
            }
        }
    }

    // 9. Phase E: In-RAM `export.pdb` + `exportExt.pdb` assembly + settings + manifest sequential write.
    let next_sequence = prev_manifest
        .as_ref()
        .map(|m| m.pdb_sequence)
        .or_else(|| reconcile_plan.as_deref().map(|r| r.existing_sequence))
        .unwrap_or(0)
        .saturating_add(1);
    let date_created = current_iso_date();

    let (merge_base, merge_ext_base) = match reconcile_plan.as_deref() {
        Some(rec) if rec.policy == ReconcilePolicy::MergeExisting => {
            (Some(&rec.existing_pdb), rec.existing_ext_pdb.as_ref())
        }
        _ => (None, None),
    };

    emit_progress(
        &mut on_progress,
        ExportPhase::WritingDatabases,
        0,
        9,
        bytes_written,
        estimated_bytes_total,
        total_started,
    );

    let pdb_started = Instant::now();
    let pdb_track_inputs = collect_pdb_track_inputs(&plan.tracks, &selection.tracks);
    let built_dbs = build_device_databases(&PdbBuildInput {
        tracks: &pdb_track_inputs,
        playlists: &export_playlists,
        sequence: next_sequence,
        device_name: &config.device_name,
        date_created: &date_created,
        key_notation: config.key_notation,
        merge_base,
        merge_ext_base,
    })?;
    let pdb_build_elapsed_ms = elapsed_ms_u64(pdb_started);

    let settings_bundle = SerializedSettingsBundle::from_config(config)?;
    let final_manifest_entries: Vec<_> = plan
        .tracks
        .iter()
        .map(|p| p.manifest_entry.clone())
        .collect();
    let mut new_manifest = SyncManifest::new(
        next_sequence,
        now_unix_secs(),
        playlist_digest,
        final_manifest_entries,
    );
    if let Some(rec) = reconcile_plan.as_deref()
        && rec.policy == ReconcilePolicy::MergeExisting
        && rec.has_foreign_content()
    {
        new_manifest = new_manifest.with_foreign_state(rec.foreign_max_playlist_id);
    }
    let manifest_bytes = new_manifest.to_bytes()?;

    let phase_e_files: [(&str, &[u8]); 9] = [
        (EXPORT_PDB_DRIVE_PATH, &built_dbs.export_pdb_bytes),
        (EXPORT_EXT_PDB_DRIVE_PATH, &built_dbs.export_ext_pdb_bytes),
        ("/PIONEER/rekordbox/RBFLTR.DAT", &settings_bundle.rb_fltr),
        ("/PIONEER/DEVSETTING.DAT", &settings_bundle.dev_setting),
        ("/PIONEER/MYSETTING.DAT", &settings_bundle.my_setting),
        ("/PIONEER/MYSETTING2.DAT", &settings_bundle.my_setting2),
        ("/PIONEER/DJMMYSETTING.DAT", &settings_bundle.djm_setting),
        ("/PIONEER/djprofile.nxs", &settings_bundle.dj_profile),
        // Write opendsync.manifest LAST so an interrupted export never marks incomplete state clean.
        (MANIFEST_DRIVE_PATH, &manifest_bytes),
    ];

    let mut critical_sync_files = Vec::with_capacity(3);
    for (idx, &(drive_rel, payload)) in phase_e_files.iter().enumerate() {
        let host = drive_rel_to_host_path(&config.target_root, drive_rel)?;
        dir_cache.ensure_parent(&host)?;
        bytes_written = bytes_written.saturating_add(write_bytes_atomic(&host, payload)?);
        if matches!(
            drive_rel,
            EXPORT_PDB_DRIVE_PATH | EXPORT_EXT_PDB_DRIVE_PATH | MANIFEST_DRIVE_PATH
        ) {
            critical_sync_files.push(host);
        }
        emit_progress(
            &mut on_progress,
            ExportPhase::WritingDatabases,
            idx + 1,
            phase_e_files.len(),
            bytes_written,
            estimated_bytes_total.max(bytes_written),
            total_started,
        );
    }

    // 10. Phase F: Single final volume/directory durability sync.
    emit_progress(
        &mut on_progress,
        ExportPhase::FinalSync,
        0,
        1,
        bytes_written,
        estimated_bytes_total.max(bytes_written),
        total_started,
    );
    final_volume_sync(&config.target_root, &critical_sync_files)?;
    emit_progress(
        &mut on_progress,
        ExportPhase::FinalSync,
        1,
        1,
        bytes_written,
        estimated_bytes_total.max(bytes_written),
        total_started,
    );

    let reconcile_summary = if let Some(rec) = reconcile_plan.as_deref() {
        let preserved = built_dbs.preserved_existing_tracks;
        warnings.push(ExportWarning::ExistingPdbReconciled {
            existing_tracks: rec.existing_tracks.len(),
            preserved_tracks: preserved,
            policy: rec.policy,
        });
        Some(rec.summary(preserved))
    } else {
        None
    };

    let total_elapsed_secs = total_started.elapsed().as_secs_f64();
    let total_elapsed_ms = elapsed_ms_u64(total_started);
    let throughput_mb_per_sec = compute_mb_per_sec(bytes_written, total_elapsed_secs);

    emit_progress(
        &mut on_progress,
        ExportPhase::Completed,
        plan.tracks.len(),
        plan.tracks.len(),
        bytes_written,
        bytes_written,
        total_started,
    );

    Ok(ExportReport {
        target_root: config.target_root.clone(),
        total_tracks: plan.tracks.len(),
        exported_playlists: built_dbs.total_leaf_playlists,
        audio_copied,
        anlz_written,
        artwork_written,
        files_deleted,
        unchanged_tracks: diff.unchanged_count,
        bytes_written,
        databases_written: true,
        diff_elapsed_ms,
        pdb_build_elapsed_ms,
        total_elapsed_ms,
        throughput_mb_per_sec,
        reconcile_summary,
        warnings,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_phase_b_audio<F>(
    config: &ExportConfig,
    plan: &crate::prep::ExportPlan,
    planned_idx_by_uuid: &HashMap<TrackId, usize>,
    audio_to_copy: &[TrackId],
    dir_cache: &mut DirCache,
    bytes_written: &mut u64,
    bytes_total: u64,
    started: Instant,
    on_progress: &mut F,
) -> Result<usize>
where
    F: FnMut(ExportProgress),
{
    if audio_to_copy.is_empty() {
        return Ok(0);
    }

    let mut jobs: Vec<&PlannedTrack> = audio_to_copy
        .iter()
        .filter_map(|uuid| planned_idx_by_uuid.get(uuid).map(|&idx| &plan.tracks[idx]))
        .collect();
    // Directory-sorted by `(Artist, Album, File)` to minimize FAT32 directory thrash.
    jobs.sort_unstable_by(|a, b| a.exported_audio_path.cmp(&b.exported_audio_path));

    let total = jobs.len();
    emit_progress(
        on_progress,
        ExportPhase::CopyingAudio,
        0,
        total,
        *bytes_written,
        bytes_total,
        started,
    );

    // Pre-create all destination directories sequentially once via DirCache.
    let mut resolved_pairs: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(total);
    for job in &jobs {
        let dst = drive_rel_to_host_path(&config.target_root, &job.exported_audio_path)?;
        dir_cache.ensure_parent(&dst)?;
        resolved_pairs.push((job.source_audio_path.clone(), dst));
    }

    let buf_size = config.effective_copy_buffer_bytes();
    let queue_depth = config.flash_profile.audio_queue_depth().min(total).max(1);

    if queue_depth == 1 {
        let mut copy_buf = vec![0_u8; buf_size];
        for (i, (src, dst)) in resolved_pairs.iter().enumerate() {
            let copied = copy_file_sequential(src, dst, &mut copy_buf)?;
            *bytes_written = bytes_written.saturating_add(copied);
            emit_progress(
                on_progress,
                ExportPhase::CopyingAudio,
                i + 1,
                total,
                *bytes_written,
                bytes_total.max(*bytes_written),
                started,
            );
        }
        return Ok(total);
    }

    // High-speed SSD profile: `Q` bounded workers each holding one reusable sequential buffer.
    let (job_tx, job_rx) = channel::bounded::<(PathBuf, PathBuf)>(queue_depth * 2);
    let (res_tx, res_rx) = channel::bounded::<std::io::Result<u64>>(queue_depth * 2);

    let mut first_err: Option<ExportError> = None;
    let mut done = 0_usize;

    thread::scope(|scope| {
        for _ in 0..queue_depth {
            let rx = job_rx.clone();
            let tx = res_tx.clone();
            scope.spawn(move || {
                let mut copy_buf = vec![0_u8; buf_size];
                while let Ok((src, dst)) = rx.recv() {
                    let res = copy_file_sequential(&src, &dst, &mut copy_buf);
                    if tx.send(res).is_err() {
                        break;
                    }
                }
            });
        }
        drop(job_rx);
        drop(res_tx);

        scope.spawn(move || {
            for pair in resolved_pairs {
                if job_tx.send(pair).is_err() {
                    break;
                }
            }
        });

        for outcome in res_rx {
            match outcome {
                Ok(copied) => {
                    done += 1;
                    *bytes_written = bytes_written.saturating_add(copied);
                    emit_progress(
                        on_progress,
                        ExportPhase::CopyingAudio,
                        done,
                        total,
                        *bytes_written,
                        bytes_total.max(*bytes_written),
                        started,
                    );
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(ExportError::Io(err));
                    }
                }
            }
        }
    });

    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(done)
}

#[allow(clippy::too_many_arguments)]
fn run_phase_c_anlz<F>(
    pool: &rayon::ThreadPool,
    config: &ExportConfig,
    selection: &ExportSelection,
    plan: &crate::prep::ExportPlan,
    planned_idx_by_uuid: &HashMap<TrackId, usize>,
    anlz_to_write: &[TrackId],
    dir_cache: &mut DirCache,
    bytes_written: &mut u64,
    bytes_total: u64,
    started: Instant,
    on_progress: &mut F,
) -> Result<usize>
where
    F: FnMut(ExportProgress),
{
    let mut jobs: Vec<AnlzPrepJob<'_>> = anlz_to_write
        .iter()
        .filter_map(|uuid| {
            planned_idx_by_uuid.get(uuid).map(|&idx| {
                let planned = &plan.tracks[idx];
                AnlzPrepJob {
                    planned,
                    input: &selection.tracks[planned.input_idx],
                }
            })
        })
        .collect();
    // Sort strictly by `(P0XX, YYYYYYYY, slot_index)` for FAT32 sequential locality.
    jobs.sort_unstable_by_key(AnlzPrepJob::sort_key);

    let total = jobs.len();
    emit_progress(
        on_progress,
        ExportPhase::WritingAnlz,
        0,
        total,
        *bytes_written,
        bytes_total,
        started,
    );

    // Overlap chunked parallel CPU prep (rayon <= 8 workers) with sequential USB streaming via
    // bounded channel (depth 2 -> bounded RAM + full CPU/USB overlap).
    let (tx, rx) = channel::bounded::<Vec<Result<PreparedAnlzPayload>>>(2);
    let mut written_tracks = 0_usize;
    let mut write_err: Option<ExportError> = None;

    thread::scope(|scope| {
        let jobs_ref = &jobs;
        scope.spawn(move || {
            for chunk in jobs_ref.chunks(PREP_CHUNK_SIZE) {
                let batch = prepare_anlz_batch_parallel(pool, chunk);
                if tx.send(batch).is_err() {
                    break;
                }
            }
        });

        for batch in rx {
            for item in batch {
                if write_err.is_some() {
                    continue;
                }
                match item {
                    Ok(payload) => {
                        match write_prepared_anlz(&config.target_root, dir_cache, &payload) {
                            Ok(n) => {
                                *bytes_written = bytes_written.saturating_add(n);
                                written_tracks += 1;
                                emit_progress(
                                    on_progress,
                                    ExportPhase::WritingAnlz,
                                    written_tracks,
                                    total,
                                    *bytes_written,
                                    bytes_total.max(*bytes_written),
                                    started,
                                );
                            }
                            Err(err) => write_err = Some(err),
                        }
                    }
                    Err(err) => write_err = Some(err),
                }
            }
        }
    });

    if let Some(err) = write_err {
        return Err(err);
    }
    Ok(written_tracks)
}

fn write_prepared_anlz(
    target_root: &std::path::Path,
    dir_cache: &mut DirCache,
    payload: &PreparedAnlzPayload,
) -> Result<u64> {
    let mut total = 0_u64;
    if let Some(dat) = &payload.dat {
        let host = drive_rel_to_host_path(target_root, &payload.triplet.dat)?;
        dir_cache.ensure_parent(&host)?;
        total = total.saturating_add(write_bytes_no_fsync(&host, dat)?);
    }
    if let Some(ext) = &payload.ext {
        let host = drive_rel_to_host_path(target_root, &payload.triplet.ext)?;
        dir_cache.ensure_parent(&host)?;
        total = total.saturating_add(write_bytes_no_fsync(&host, ext)?);
    }
    if let Some(ex2) = &payload.ex2 {
        let host = drive_rel_to_host_path(target_root, &payload.triplet.ex2)?;
        dir_cache.ensure_parent(&host)?;
        total = total.saturating_add(write_bytes_no_fsync(&host, ex2)?);
    }
    Ok(total)
}

#[allow(clippy::too_many_arguments)]
fn run_phase_d_artwork<F>(
    pool: &rayon::ThreadPool,
    config: &ExportConfig,
    plan: &crate::prep::ExportPlan,
    artwork_to_write: &[u32],
    dir_cache: &mut DirCache,
    bytes_written: &mut u64,
    bytes_total: u64,
    started: Instant,
    failed_artwork_ids: &mut HashSet<u32>,
    warnings: &mut Vec<ExportWarning>,
    on_progress: &mut F,
) -> Result<usize>
where
    F: FnMut(ExportProgress),
{
    let mut jobs: Vec<(u32, &ArtworkRecord)> = artwork_to_write
        .iter()
        .filter_map(|&art_id| plan.artworks.get(&art_id).map(|rec| (art_id, rec)))
        .collect();
    // Sort by `%05d` bucket then ID for sequential FAT32 bucket writes.
    jobs.sort_unstable_by_key(|&(art_id, _)| (artwork_bucket(art_id), art_id));

    let total = jobs.len();
    if total == 0 {
        return Ok(0);
    }

    emit_progress(
        on_progress,
        ExportPhase::WritingArtwork,
        0,
        total,
        *bytes_written,
        bytes_total,
        started,
    );

    // Map artwork_id -> representative TrackId for structured warnings on decode failure.
    let rep_track_by_art: HashMap<u32, TrackId> = plan
        .tracks
        .iter()
        .filter(|p| p.artwork_id != 0)
        .map(|p| (p.artwork_id, p.track_uuid))
        .collect();

    let (tx, rx) = channel::bounded::<Vec<(u32, Result<PreparedArtwork>)>>(2);
    let mut written = 0_usize;
    let mut io_err: Option<ExportError> = None;

    thread::scope(|scope| {
        let jobs_ref = &jobs;
        scope.spawn(move || {
            for chunk in jobs_ref.chunks(PREP_CHUNK_SIZE) {
                let ids: Vec<u32> = chunk.iter().map(|&(id, _)| id).collect();
                let res = prepare_artwork_batch_parallel(pool, chunk);
                let paired: Vec<(u32, Result<PreparedArtwork>)> =
                    ids.into_iter().zip(res).collect();
                if tx.send(paired).is_err() {
                    break;
                }
            }
        });

        for batch in rx {
            for (art_id, item) in batch {
                if io_err.is_some() {
                    continue;
                }
                match item {
                    Ok(art) => match write_prepared_artwork(&config.target_root, dir_cache, &art) {
                        Ok(n) => {
                            *bytes_written = bytes_written.saturating_add(n);
                            written += 1;
                            emit_progress(
                                on_progress,
                                ExportPhase::WritingArtwork,
                                written,
                                total,
                                *bytes_written,
                                bytes_total.max(*bytes_written),
                                started,
                            );
                        }
                        Err(err) => io_err = Some(err),
                    },
                    Err(err) => {
                        failed_artwork_ids.insert(art_id);
                        let track_id = rep_track_by_art
                            .get(&art_id)
                            .copied()
                            .unwrap_or_else(|| TrackId::from_u64(0));
                        warnings.push(ExportWarning::ArtworkDecodeFailed {
                            track_id,
                            detail: err.to_string(),
                        });
                    }
                }
            }
        }
    });

    if let Some(err) = io_err {
        return Err(err);
    }
    Ok(written)
}

fn write_prepared_artwork(
    target_root: &std::path::Path,
    dir_cache: &mut DirCache,
    art: &PreparedArtwork,
) -> Result<u64> {
    let small_host = drive_rel_to_host_path(target_root, &art.small_path)?;
    dir_cache.ensure_parent(&small_host)?;
    let n1 = write_bytes_no_fsync(&small_host, &art.small_jpeg)?;

    let med_host = drive_rel_to_host_path(target_root, &art.medium_path)?;
    dir_cache.ensure_parent(&med_host)?;
    let n2 = write_bytes_no_fsync(&med_host, &art.medium_jpeg)?;

    Ok(n1.saturating_add(n2))
}

fn hydrate_track_input(
    db: &LibraryDb,
    track: opendj_db::TrackRecord,
    artwork_cache: &mut HashMap<i64, Option<ArtworkRecord>>,
) -> Result<ExportTrackInput> {
    let cue_records = db.get_track_cues(track.id)?;
    let cues = cue_records.into_iter().map(|c| c.cue).collect();
    let beat_grid = db.get_beat_grid(track.id)?;
    let artwork = if let Some(art_id) = track.artwork_id {
        if let Some(cached) = artwork_cache.get(&art_id) {
            cached.clone()
        } else {
            let loaded = db.get_artwork(art_id)?;
            artwork_cache.insert(art_id, loaded.clone());
            loaded
        }
    } else {
        None
    };

    Ok(ExportTrackInput {
        track,
        cues,
        beat_grid,
        artwork,
    })
}

fn filter_playlist_tree(
    nodes: &[PlaylistNode],
    requested_lower: &HashSet<String>,
    matched: &mut HashSet<String>,
) -> Vec<PlaylistNode> {
    let mut out = Vec::new();
    for node in nodes {
        let lower = node.name().trim().to_ascii_lowercase();
        if requested_lower.contains(&lower) {
            matched.insert(lower);
            out.push(node.clone());
            continue;
        }
        if let PlaylistNode::Folder { id, name, children } = node {
            let kept = filter_playlist_tree(children, requested_lower, matched);
            if !kept.is_empty() {
                out.push(PlaylistNode::Folder {
                    id: *id,
                    name: name.clone(),
                    children: kept,
                });
            }
        }
    }
    out
}

fn collect_playlist_track_uuids(
    nodes: &[PlaylistNode],
    seen: &mut HashSet<TrackId>,
    out: &mut Vec<TrackId>,
) {
    for node in nodes {
        match node {
            PlaylistNode::Folder { children, .. } => {
                collect_playlist_track_uuids(children, seen, out);
            }
            PlaylistNode::Playlist { track_ids, .. } => {
                for &tid in track_ids {
                    if seen.insert(tid) {
                        out.push(tid);
                    }
                }
            }
        }
    }
}

fn count_leaf_playlists(nodes: &[PlaylistNode]) -> usize {
    let mut count = 0_usize;
    for node in nodes {
        match node {
            PlaylistNode::Folder { children, .. } => count += count_leaf_playlists(children),
            PlaylistNode::Playlist { .. } => count += 1,
        }
    }
    count
}

fn estimate_delta_bytes(
    plan: &crate::prep::ExportPlan,
    idx_by_uuid: &HashMap<TrackId, usize>,
    audio_to_copy: &[TrackId],
    anlz_to_write: &[TrackId],
    artwork_to_write: &[u32],
) -> u64 {
    let audio_bytes: u64 = audio_to_copy
        .iter()
        .filter_map(|u| {
            idx_by_uuid
                .get(u)
                .map(|&i| plan.tracks[i].source_audio_size)
        })
        .sum();
    let anlz_bytes: u64 = anlz_to_write
        .iter()
        .filter_map(|u| idx_by_uuid.get(u).map(|&i| &plan.tracks[i]))
        .map(|p| {
            let local_sum: u64 = p.local_anlz.file_stats.iter().map(|&(len, _)| len).sum();
            local_sum.max(8_192).saturating_add(4_096)
        })
        .sum();
    let artwork_bytes = (artwork_to_write.len() as u64).saturating_mul(40_960);
    let db_overhead = (plan.tracks.len() as u64)
        .saturating_mul(1_536)
        .saturating_add(262_144);
    audio_bytes
        .saturating_add(anlz_bytes)
        .saturating_add(artwork_bytes)
        .saturating_add(db_overhead)
}

fn estimate_reclaimable_bytes(target_root: &std::path::Path, files_to_delete: &[String]) -> u64 {
    files_to_delete
        .iter()
        .filter_map(|rel| drive_rel_to_host_path(target_root, rel).ok())
        .filter_map(|p| fs::metadata(p).ok())
        .map(|m| m.len())
        .sum()
}

fn emit_progress<F>(
    on_progress: &mut F,
    phase: ExportPhase,
    files_done: usize,
    files_total: usize,
    bytes_written: u64,
    bytes_total: u64,
    started: Instant,
) where
    F: FnMut(ExportProgress),
{
    let throughput_mb_per_sec = compute_mb_per_sec(bytes_written, started.elapsed().as_secs_f64());
    on_progress(ExportProgress {
        phase,
        files_done,
        files_total,
        bytes_written,
        bytes_total,
        throughput_mb_per_sec,
    });
}

#[allow(clippy::cast_precision_loss)]
fn compute_mb_per_sec(bytes_written: u64, elapsed_secs: f64) -> f64 {
    if elapsed_secs > 1e-6 && bytes_written > 0 {
        (bytes_written as f64) / 1_000_000.0 / elapsed_secs
    } else {
        0.0
    }
}

fn elapsed_ms_u64(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .map_or(0, |d| d.as_secs())
}

/// Formats the current UTC date as `YYYY-MM-DD` using Howard Hinnant's civil-from-days algorithm
/// with zero external date/time dependencies.
fn current_iso_date() -> String {
    let days = i64::try_from(now_unix_secs() / 86_400).unwrap_or(0);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}
