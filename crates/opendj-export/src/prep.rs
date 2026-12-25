//! Deterministic USB path/ID planning and bounded (`<= 8` workers) parallel `rayon` CPU prep
//! pool for ANLZ cue injection, `PSSI` scrambling, and JPEG artwork resizing.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use opendj_core::{AnalysisBundle, BeatGrid, Cue, PlaylistNode, TrackId, WaveformSet};
use opendj_db::{ArtworkRecord, TrackRecord};
use opendj_formats::anlz::{AnlzFile, AnlzFileKind, patch_anlz_for_usb_export};
use opendj_formats::paths::{
    UsbAnlzHash, UsbAnlzTriplet, build_contents_path, disambiguate_contents_path,
    resolve_usbanlz_triplet, usbanlz_triplet,
};
use rayon::prelude::*;
use xxhash_rust::xxh64::Xxh64;

use crate::artwork::{PreparedArtwork, prepare_artwork};
use crate::error::{ExportError, ExportWarning, MAX_PREP_WORKERS, Result};
use crate::manifest::{
    ANLZ_FLAG_DAT, ANLZ_FLAG_EX2, ANLZ_FLAG_EXT, ManifestTrackEntry, SyncManifest,
    compute_anlz_hash, compute_art_hash, compute_cue_hash, compute_meta_hash,
};
use crate::reconcile::ReconcilePlan;

/// Complete track input bundle supplied to the export engine.
#[derive(Debug, Clone)]
pub struct ExportTrackInput {
    /// Persisted track metadata and filesystem/analysis state.
    pub track: TrackRecord,
    /// Track cues and loops (Hot Cues A–P, Memory Cues, Active Loop `Kind == 4`).
    pub cues: Vec<Cue>,
    /// Optional beatgrid used for ANLZ hash anchoring and minimal fallback synthesis.
    pub beat_grid: Option<BeatGrid>,
    /// Optional deduplicated artwork source record.
    pub artwork: Option<ArtworkRecord>,
}

/// Complete desired export selection (ordered tracks + hierarchical playlist tree).
#[derive(Debug, Clone, Default)]
pub struct ExportSelection {
    /// Unique tracks to export to the drive.
    pub tracks: Vec<ExportTrackInput>,
    /// Hierarchical playlist folder and leaf playlist tree referencing `tracks`.
    pub playlists: Vec<PlaylistNode>,
}

/// Resolved local ANLZ cache files discovered for one track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalAnlzFiles {
    /// Directory where local `ANLZ0000.{DAT,EXT,2EX}` files are located (or expected).
    pub dir: PathBuf,
    /// Path to local `ANLZ0000.DAT`, if present on disk.
    pub dat: Option<PathBuf>,
    /// Path to local `ANLZ0000.EXT`, if present on disk.
    pub ext: Option<PathBuf>,
    /// Path to local `ANLZ0000.2EX`, if present on disk.
    pub ex2: Option<PathBuf>,
    /// `(file_len, mtime_ns)` tuples used for fast O(1) `anlz_hash` computation.
    pub file_stats: Vec<(u64, i64)>,
}

impl LocalAnlzFiles {
    /// Discovers local `ANLZ0000.{DAT,EXT,2EX}` files for `track`, checking `track.anlz_dir`
    /// first and falling back to `<cache_root>/<uuid[0..3]>/<uuid[3..]>/`.
    #[must_use]
    pub fn discover(cache_root: &Path, track: &TrackRecord) -> Self {
        let default_dir = {
            let (prefix, rest) = track.metadata.id.local_anlz_shard();
            cache_root.join(prefix).join(rest)
        };
        let dir = track
            .anlz_dir
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .filter(|p| p.join("ANLZ0000.DAT").is_file())
            .unwrap_or(default_dir);

        let mut file_stats = Vec::with_capacity(3);
        let dat = probe_anlz_file(&dir, "ANLZ0000.DAT", &mut file_stats);
        let ext = probe_anlz_file(&dir, "ANLZ0000.EXT", &mut file_stats);
        let ex2 = probe_anlz_file(&dir, "ANLZ0000.2EX", &mut file_stats);

        Self {
            dir,
            dat,
            ext,
            ex2,
            file_stats,
        }
    }

    /// Returns `true` if at least `ANLZ0000.DAT` exists in the local cache.
    #[must_use]
    pub const fn has_dat(&self) -> bool {
        self.dat.is_some()
    }
}

/// Deterministically planned USB layout and manifest state for one track.
#[derive(Debug, Clone)]
pub struct PlannedTrack {
    /// Index into [`ExportSelection::tracks`].
    pub input_idx: usize,
    /// Stable track UUID.
    pub track_uuid: TrackId,
    /// Assigned 1-based `DJDBCONTENT.id`.
    pub pdb_track_id: u32,
    /// Source audio path on the local host filesystem.
    pub source_audio_path: PathBuf,
    /// Source audio file size in bytes.
    pub source_audio_size: u64,
    /// Sanitized drive-relative audio path (`"/Contents/<Artist>/<Album>/<File>"`).
    pub exported_audio_path: String,
    /// Sanitized `<= 48`-char basename stored in `DJDBCONTENT.filename`.
    pub exported_filename: String,
    /// Resolved `USBANLZ` triplet (`P0XX/YYYYYYYY/ANLZ%04X.{DAT,EXT,2EX}`).
    pub anlz_triplet: UsbAnlzTriplet,
    /// Bitmask of ANLZ files that will be exported (`ANLZ_FLAG_*`).
    pub anlz_flags: u8,
    /// Assigned 1-based `DJDBIMAGE.id` (`0` = no artwork).
    pub artwork_id: u32,
    /// Local ANLZ cache file locations.
    pub local_anlz: LocalAnlzFiles,
    /// Ready-to-diff desired manifest entry.
    pub manifest_entry: ManifestTrackEntry,
}

/// Complete deterministic layout plan across all selected tracks and unique artworks.
#[derive(Debug, Clone)]
pub struct ExportPlan {
    /// Planned tracks in deterministic input order.
    pub tracks: Vec<PlannedTrack>,
    /// Deduplicated map of `artwork_id -> ArtworkRecord` for artworks referenced by `tracks`.
    pub artworks: HashMap<u32, ArtworkRecord>,
    /// Non-fatal warnings encountered during discovery/planning.
    pub warnings: Vec<ExportWarning>,
}

/// Deterministically assigns sanitized `/Contents/` paths, `USBANLZ` triplets, stable
/// `pdb_track_id`s, and deduplicated `artwork_id`s while preserving existing allocations across
/// incremental syncs and avoiding collisions with reconciled rekordbox drives.
///
/// # Errors
/// Returns [`ExportError::MissingSourceFile`] if a track's source audio file does not exist or
/// cannot be stat'd, or [`ExportError::InvalidConfig`] if a `USBANLZ` bucket overflows.
#[allow(clippy::too_many_lines)]
pub fn build_export_plan(
    selection: &ExportSelection,
    cache_root: &Path,
    prev_manifest: Option<&SyncManifest>,
    reconcile: Option<&ReconcilePlan>,
) -> Result<ExportPlan> {
    let mut warnings = Vec::new();

    let mut prev_by_uuid: HashMap<TrackId, &ManifestTrackEntry> = HashMap::new();
    let mut prev_art_by_hash: HashMap<u64, u32> = HashMap::new();
    let mut max_track_id = reconcile.map_or(0, |r| r.next_track_id.saturating_sub(1));
    let mut max_art_id = reconcile.map_or(0, |r| r.next_artwork_id.saturating_sub(1));

    if let Some(m) = prev_manifest {
        prev_by_uuid.reserve(m.tracks.len());
        for entry in &m.tracks {
            prev_by_uuid.insert(entry.track_uuid, entry);
            max_track_id = max_track_id.max(entry.pdb_track_id);
            if entry.artwork_id != 0 {
                max_art_id = max_art_id.max(entry.artwork_id);
                prev_art_by_hash
                    .entry(entry.art_hash)
                    .or_insert(entry.artwork_id);
            }
        }
    }

    let mut occupied_audio_paths: HashSet<String> = HashSet::with_capacity(selection.tracks.len());
    let mut occupied_anlz_dats: HashSet<String> = HashSet::with_capacity(selection.tracks.len());
    let mut used_track_ids: HashSet<u32> = HashSet::with_capacity(selection.tracks.len());
    let mut used_art_ids: HashSet<u32> = HashSet::new();

    if let Some(rec) = reconcile
        && rec.policy == crate::error::ReconcilePolicy::MergeExisting
    {
        occupied_audio_paths.extend(rec.occupied_audio_paths.iter().cloned());
        occupied_anlz_dats.extend(rec.occupied_anlz_paths.iter().cloned());
        for t in &rec.existing_tracks {
            used_track_ids.insert(t.id);
        }
        for &art_id in rec.existing_artwork_paths.keys() {
            used_art_ids.insert(art_id);
        }
    }

    // Pass 1: Reserve stable IDs & paths for tracks already present in the previous manifest
    // whose artist/album/filename base folder still matches.
    let mut reserved_audio: HashMap<TrackId, String> = HashMap::new();
    let mut reserved_anlz: HashMap<TrackId, UsbAnlzTriplet> = HashMap::new();
    let mut reserved_pdb_id: HashMap<TrackId, u32> = HashMap::new();

    for input in &selection.tracks {
        let uuid = input.track.metadata.id;
        if let Some(&prev) = prev_by_uuid.get(&uuid) {
            if prev.pdb_track_id != 0 && used_track_ids.insert(prev.pdb_track_id) {
                reserved_pdb_id.insert(uuid, prev.pdb_track_id);
            }
            let base_candidate = candidate_contents_path(&input.track);
            if same_contents_parent(&prev.exported_audio_path, &base_candidate)
                && same_filename_family(&prev.exported_audio_path, &base_candidate)
                && !occupied_audio_paths.contains(&prev.exported_audio_path)
            {
                let triplet = usbanlz_triplet(&prev.exported_audio_path, prev.anlz_slot_index);
                if !occupied_anlz_dats.contains(&triplet.dat) {
                    occupied_audio_paths.insert(prev.exported_audio_path.clone());
                    occupied_anlz_dats.insert(triplet.dat.clone());
                    reserved_audio.insert(uuid, prev.exported_audio_path.clone());
                    reserved_anlz.insert(uuid, triplet);
                }
            }
        }
    }

    // Pass 2: Allocate remaining track IDs, paths, ANLZ triplets, artwork IDs, and hashes.
    let mut next_track_id = max_track_id.saturating_add(1).max(1);
    let mut next_art_id = max_art_id.saturating_add(1).max(1);
    let mut assigned_art_by_hash: HashMap<u64, u32> = HashMap::new();
    let mut artworks: HashMap<u32, ArtworkRecord> = HashMap::new();
    let mut planned_tracks = Vec::with_capacity(selection.tracks.len());

    for (input_idx, input) in selection.tracks.iter().enumerate() {
        let meta = &input.track.metadata;
        let uuid = meta.id;
        let source_audio_path = PathBuf::from(&meta.file_path);
        let source_meta =
            fs::metadata(&source_audio_path).map_err(|_| ExportError::MissingSourceFile {
                track_id: uuid,
                path: source_audio_path.clone(),
            })?;
        let source_audio_size = source_meta.len();
        let source_mtime_ns = metadata_mtime_ns(&source_meta);

        let pdb_track_id = if let Some(&id) = reserved_pdb_id.get(&uuid) {
            id
        } else {
            while used_track_ids.contains(&next_track_id) || next_track_id == 0 {
                next_track_id = next_track_id.saturating_add(1);
            }
            let id = next_track_id;
            used_track_ids.insert(id);
            next_track_id = next_track_id.saturating_add(1);
            id
        };

        let (exported_audio_path, anlz_triplet) = if let (Some(audio), Some(triplet)) =
            (reserved_audio.remove(&uuid), reserved_anlz.remove(&uuid))
        {
            (audio, triplet)
        } else {
            let orig_filename = Path::new(&meta.file_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("track.mp3");
            let audio_path = disambiguate_contents_path(
                Some(meta.artist.as_str()),
                meta.album.as_deref(),
                orig_filename,
                |cand| occupied_audio_paths.contains(cand),
            );
            occupied_audio_paths.insert(audio_path.clone());

            let triplet = resolve_usbanlz_triplet(&audio_path, |cand_dat| {
                occupied_anlz_dats.contains(cand_dat)
            })
            .ok_or_else(|| {
                ExportError::InvalidConfig(format!("USBANLZ bucket exhausted for '{audio_path}'"))
            })?;
            occupied_anlz_dats.insert(triplet.dat.clone());
            (audio_path, triplet)
        };

        let exported_filename = exported_audio_path
            .rsplit('/')
            .next()
            .unwrap_or("")
            .to_owned();

        let local_anlz = LocalAnlzFiles::discover(cache_root, &input.track);
        let anlz_flags = if local_anlz.has_dat() {
            let mut flags = ANLZ_FLAG_DAT;
            if local_anlz.ext.is_some() {
                flags |= ANLZ_FLAG_EXT;
            }
            if local_anlz.ex2.is_some() {
                flags |= ANLZ_FLAG_EX2;
            }
            flags
        } else {
            warnings.push(ExportWarning::MissingAnlzCache {
                track_id: uuid,
                title: meta.title.clone(),
                expected_dir: local_anlz.dir.clone(),
            });
            if input.beat_grid.is_some() || !input.cues.is_empty() {
                ANLZ_FLAG_DAT | ANLZ_FLAG_EXT
            } else {
                0
            }
        };

        let (artwork_id, art_hash) = if let Some(art_rec) = &input.artwork {
            let hash = compute_art_hash(art_rec);
            let id = if let Some(&already) = assigned_art_by_hash.get(&hash) {
                already
            } else if let Some(&prev_id) = prev_art_by_hash.get(&hash)
                && prev_id != 0
                && !used_art_ids.contains(&prev_id)
            {
                used_art_ids.insert(prev_id);
                assigned_art_by_hash.insert(hash, prev_id);
                artworks.insert(prev_id, art_rec.clone());
                prev_id
            } else {
                while used_art_ids.contains(&next_art_id) || next_art_id == 0 {
                    next_art_id = next_art_id.saturating_add(1);
                }
                let id = next_art_id;
                used_art_ids.insert(id);
                next_art_id = next_art_id.saturating_add(1);
                assigned_art_by_hash.insert(hash, id);
                artworks.insert(id, art_rec.clone());
                id
            };
            (id, hash)
        } else {
            (0, 0)
        };

        let audio_xxhash64 = meta.audio_hash.map_or_else(
            || fallback_audio_fingerprint(source_audio_size, source_mtime_ns),
            opendj_core::AudioHash::as_u64,
        );
        let meta_hash = compute_meta_hash(meta);
        let cue_hash = compute_cue_hash(&input.cues);
        let anlz_hash = compute_anlz_hash(
            input.track.anlz_version,
            input.track.analyzed_at,
            &local_anlz.file_stats,
            input.beat_grid.as_ref(),
        );

        let manifest_entry = ManifestTrackEntry {
            track_uuid: uuid,
            audio_xxhash64,
            meta_hash,
            cue_hash,
            anlz_hash,
            art_hash,
            exported_audio_path: exported_audio_path.clone(),
            exported_anlz_dir: anlz_triplet.hash.folder_path(),
            artwork_id,
            pdb_track_id,
            anlz_slot_index: anlz_triplet.index,
            anlz_flags,
        };

        planned_tracks.push(PlannedTrack {
            input_idx,
            track_uuid: uuid,
            pdb_track_id,
            source_audio_path,
            source_audio_size,
            exported_audio_path,
            exported_filename,
            anlz_triplet,
            anlz_flags,
            artwork_id,
            local_anlz,
            manifest_entry,
        });
    }

    Ok(ExportPlan {
        tracks: planned_tracks,
        artworks,
        warnings,
    })
}

/// Ready-to-write ANLZ byte buffers produced by the parallel CPU prep pool for one track.
#[derive(Debug, Clone)]
pub struct PreparedAnlzPayload {
    /// Stable track UUID.
    pub track_uuid: TrackId,
    /// Target `USBANLZ` triplet (`.DAT`/`.EXT`/`.2EX` paths + sort keys).
    pub triplet: UsbAnlzTriplet,
    /// Patched `.DAT` bytes ready for single `write_all`.
    pub dat: Option<Vec<u8>>,
    /// Patched `.EXT` bytes (cues injected, `PSSI` XOR-scrambled) ready for single `write_all`.
    pub ext: Option<Vec<u8>>,
    /// Patched `.2EX` bytes ready for single `write_all`.
    pub ex2: Option<Vec<u8>>,
}

impl PreparedAnlzPayload {
    /// Total serialized ANLZ bytes across `.DAT`, `.EXT`, and `.2EX`.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        let dat_len = self.dat.as_ref().map_or(0, Vec::len);
        let ext_len = self.ext.as_ref().map_or(0, Vec::len);
        let bands3_len = self.ex2.as_ref().map_or(0, Vec::len);
        u64::try_from(dat_len + ext_len + bands3_len).unwrap_or(u64::MAX)
    }
}

/// Borrowed job descriptor for parallel ANLZ cue injection & `PSSI` scrambling.
#[derive(Debug, Clone, Copy)]
pub struct AnlzPrepJob<'a> {
    /// Planned track metadata and target `USBANLZ` triplet.
    pub planned: &'a PlannedTrack,
    /// Original track input containing fresh cues and optional beatgrid.
    pub input: &'a ExportTrackInput,
}

impl AnlzPrepJob<'_> {
    /// Directory sort key `(p1, h2, slot_index)` for FAT32 `(P0XX, YYYYYYYY)` sequential streaming.
    #[must_use]
    pub const fn sort_key(&self) -> (u8, u32, u16) {
        let UsbAnlzHash { p1, h2 } = self.planned.anlz_triplet.hash;
        (p1, h2, self.planned.anlz_triplet.index)
    }
}

/// Builds a dedicated bounded `rayon` thread pool capped strictly at `1..=8` workers for parallel
/// CPU prep (keeping USB I/O decoupled and peak memory bounded).
///
/// # Errors
/// Returns [`ExportError::InvalidConfig`] if the OS refuses to build the thread pool.
pub fn build_prep_pool(workers: usize) -> Result<rayon::ThreadPool> {
    let clamped = workers.clamp(1, MAX_PREP_WORKERS);
    rayon::ThreadPoolBuilder::new()
        .num_threads(clamped)
        .thread_name(|idx| format!("opendj-export-prep-{idx}"))
        .build()
        .map_err(|err| ExportError::InvalidConfig(format!("failed to create prep pool: {err}")))
}

/// Prepares a batch of ANLZ payloads in parallel across `pool`, preserving the input `(P0XX, YYYYYYYY)`
/// sort order.
#[must_use]
pub fn prepare_anlz_batch_parallel(
    pool: &rayon::ThreadPool,
    jobs: &[AnlzPrepJob<'_>],
) -> Vec<Result<PreparedAnlzPayload>> {
    pool.install(|| jobs.par_iter().map(prepare_single_anlz).collect())
}

/// Prepares a single track's `.DAT`/`.EXT`/`.2EX` byte buffers in RAM via
/// [`patch_anlz_for_usb_export`].
///
/// # Errors
/// Returns [`ExportError`] if reading local ANLZ files or patching/serializing sections fails.
pub fn prepare_single_anlz(job: &AnlzPrepJob<'_>) -> Result<PreparedAnlzPayload> {
    let planned = job.planned;
    let cues = &job.input.cues;
    let usb_path = planned.exported_audio_path.as_str();

    if planned.local_anlz.has_dat() {
        let dat = match &planned.local_anlz.dat {
            Some(path) => {
                let raw = fs::read(path)?;
                Some(patch_anlz_for_usb_export(
                    &raw,
                    AnlzFileKind::Dat,
                    Some(usb_path),
                    cues,
                )?)
            }
            None => None,
        };
        let ext = match &planned.local_anlz.ext {
            Some(path) => {
                let raw = fs::read(path)?;
                Some(patch_anlz_for_usb_export(
                    &raw,
                    AnlzFileKind::Ext,
                    Some(usb_path),
                    cues,
                )?)
            }
            None => None,
        };
        let ex2 = match &planned.local_anlz.ex2 {
            Some(path) => {
                let raw = fs::read(path)?;
                Some(patch_anlz_for_usb_export(
                    &raw,
                    AnlzFileKind::Ex2,
                    Some(usb_path),
                    cues,
                )?)
            }
            None => None,
        };
        return Ok(PreparedAnlzPayload {
            track_uuid: planned.track_uuid,
            triplet: planned.anlz_triplet.clone(),
            dat,
            ext,
            ex2,
        });
    }

    // Fallback: track has cues or beatgrid in SQLite but no local ANLZ cache yet.
    if planned.anlz_flags == 0 {
        return Ok(PreparedAnlzPayload {
            track_uuid: planned.track_uuid,
            triplet: planned.anlz_triplet.clone(),
            dat: None,
            ext: None,
            ex2: None,
        });
    }

    let meta = &job.input.track.metadata;
    let sr = meta.sample_rate_hz.max(44_100);
    let total_samples = u64::from(meta.duration_ms)
        .saturating_mul(u64::from(sr))
        .saturating_div(1_000);
    let bundle = AnalysisBundle {
        track_id: planned.track_uuid,
        audio_hash: meta.audio_hash,
        audio_path: usb_path.to_owned(),
        total_samples,
        sample_rate_hz: sr,
        beat_grid: job.input.beat_grid.clone(),
        key: meta.key,
        loudness: job.input.track.loudness_info(),
        waveforms: WaveformSet::default(),
        cues: cues.clone(),
        seek_table: None,
        song_structure: None,
        vocal_presence: None,
        mir_features: None,
        phrases: Vec::new(),
    };

    let raw_dat = AnlzFile::build_dat(&bundle)?.to_bytes()?;
    let raw_ext = AnlzFile::build_ext(&bundle, true)?.to_bytes()?;
    let dat = patch_anlz_for_usb_export(&raw_dat, AnlzFileKind::Dat, Some(usb_path), cues)?;
    let ext = patch_anlz_for_usb_export(&raw_ext, AnlzFileKind::Ext, Some(usb_path), cues)?;

    Ok(PreparedAnlzPayload {
        track_uuid: planned.track_uuid,
        triplet: planned.anlz_triplet.clone(),
        dat: Some(dat),
        ext: Some(ext),
        ex2: None,
    })
}

/// Resizes a batch of deduplicated artworks into `80×80` and `240×240` JPEGs in parallel across
/// `pool`, preserving input bucket-sorted order.
#[must_use]
pub fn prepare_artwork_batch_parallel(
    pool: &rayon::ThreadPool,
    jobs: &[(u32, &ArtworkRecord)],
) -> Vec<Result<PreparedArtwork>> {
    pool.install(|| {
        jobs.par_iter()
            .map(|&(art_id, rec)| prepare_artwork(art_id, rec))
            .collect()
    })
}

fn candidate_contents_path(track: &TrackRecord) -> String {
    let orig_filename = Path::new(&track.metadata.file_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("track.mp3");
    build_contents_path(
        Some(track.metadata.artist.as_str()),
        track.metadata.album.as_deref(),
        orig_filename,
    )
}

fn same_contents_parent(a: &str, b: &str) -> bool {
    match (a.rsplit_once('/'), b.rsplit_once('/')) {
        (Some((pa, _)), Some((pb, _))) => pa == pb,
        _ => false,
    }
}

fn same_filename_family(existing: &str, base: &str) -> bool {
    let Some((_, existing_file)) = existing.rsplit_once('/') else {
        return false;
    };
    let Some((_, base_file)) = base.rsplit_once('/') else {
        return false;
    };
    if existing_file == base_file {
        return true;
    }
    // Also recognize disambiguated forms `<prefix>_<digits>.<ext>` sharing the same extension.
    let (e_stem, e_ext) = existing_file
        .rsplit_once('.')
        .unwrap_or((existing_file, ""));
    let (b_stem, b_ext) = base_file.rsplit_once('.').unwrap_or((base_file, ""));
    if e_ext != b_ext {
        return false;
    }
    if let Some((prefix, suffix)) = e_stem.rsplit_once('_')
        && !suffix.is_empty()
        && suffix.bytes().all(|b| b.is_ascii_digit())
    {
        return b_stem.starts_with(prefix);
    }
    false
}

fn probe_anlz_file(dir: &Path, name: &str, stats: &mut Vec<(u64, i64)>) -> Option<PathBuf> {
    let path = dir.join(name);
    let meta = fs::metadata(&path).ok()?;
    if !meta.is_file() {
        return None;
    }
    stats.push((meta.len(), metadata_mtime_ns(&meta)));
    Some(path)
}

fn metadata_mtime_ns(meta: &fs::Metadata) -> i64 {
    let Ok(modified) = meta.modified() else {
        return 0;
    };
    match modified.duration_since(UNIX_EPOCH) {
        Ok(dur) => i64::try_from(dur.as_nanos()).unwrap_or(i64::MAX),
        Err(err) => i64::try_from(err.duration().as_nanos())
            .unwrap_or(i64::MAX)
            .saturating_neg(),
    }
}

fn fallback_audio_fingerprint(file_size: u64, mtime_ns: i64) -> u64 {
    let mut h = Xxh64::new(0x4155_4449);
    h.update(&file_size.to_le_bytes());
    h.update(&mtime_ns.to_le_bytes());
    h.digest()
}
