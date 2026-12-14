//! Safe reconciliation for USB drives containing an existing `PIONEER/rekordbox/export.pdb`
//! without an `opendsync.manifest` (e.g. a drive previously exported by Pioneer rekordbox).
//!
//! Never silently wipes a DJ's existing rekordbox USB drive: inspects the existing `export.pdb`
//! via `opendj-formats` and produces a [`ReconcilePlan`] supporting [`ReconcilePolicy::MergeExisting`]
//! (safe default) or explicit [`ReconcilePolicy::CleanSync`].

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use opendj_formats::paths::{legacy_artwork_medium_path, legacy_artwork_path};
use opendj_formats::pdb::{ExportExtPdb, ExportPdb};

use crate::error::{ReconcilePolicy, ReconcileSummary, Result};
use crate::manifest::{MANIFEST_DRIVE_PATH, SyncManifest};
use crate::writer::drive_rel_to_host_path;

/// Drive-relative path to legacy `DeviceSQL` `export.pdb`.
pub const EXPORT_PDB_DRIVE_PATH: &str = "/PIONEER/rekordbox/export.pdb";

/// Drive-relative path to extended `DeviceSQL` `exportExt.pdb`.
pub const EXPORT_EXT_PDB_DRIVE_PATH: &str = "/PIONEER/rekordbox/exportExt.pdb";

/// Summary of an existing track discovered in a pre-existing `export.pdb`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReconciledTrack {
    /// Existing `DJDBCONTENT.id`.
    pub id: u32,
    /// Track title.
    pub title: String,
    /// Resolved artist name from `DJDBARTIST`, if linked.
    pub artist: String,
    /// Resolved album name from `DJDBALBUM`, if linked.
    pub album: String,
    /// Existing drive-relative audio path (`"/Contents/..."`).
    pub file_path: String,
    /// Existing drive-relative ANLZ `.DAT` path (`"/PIONEER/USBANLZ/..."`).
    pub analyze_path: String,
    /// Existing `DJDBIMAGE.id` (`0` if none).
    pub artwork_id: u32,
}

/// Complete reconciliation plan built when a target drive has `export.pdb` but no
/// `opendsync.manifest`.
#[derive(Debug, Clone)]
pub struct ReconcilePlan {
    /// Policy to apply during export (`MergeExisting` vs `CleanSync`).
    pub policy: ReconcilePolicy,
    /// Parsed existing `export.pdb` retained for merging or stale-file accounting.
    pub existing_pdb: ExportPdb,
    /// Optional parsed existing `exportExt.pdb` (preserving `MyTag` / extended options).
    pub existing_ext_pdb: Option<ExportExtPdb>,
    /// Existing track summaries extracted from `export.pdb`.
    pub existing_tracks: Vec<ReconciledTrack>,
    /// Map of existing `DJDBIMAGE.id -> drive-relative path`.
    pub existing_artwork_paths: HashMap<u32, String>,
    /// Count of existing leaf playlists in `export.pdb`.
    pub existing_playlist_count: usize,
    /// Set of already-occupied `/Contents/...` audio paths on the drive.
    pub occupied_audio_paths: HashSet<String>,
    /// Set of already-occupied `/PIONEER/USBANLZ/.../ANLZxxxx.DAT` paths on the drive.
    pub occupied_anlz_paths: HashSet<String>,
    /// Lowest unused 1-based `DJDBCONTENT.id` strictly above all existing tracks.
    pub next_track_id: u32,
    /// Lowest unused 1-based `DJDBIMAGE.id` strictly above all existing artwork rows.
    pub next_artwork_id: u32,
    /// Lowest unused 1-based `DJDBPLAYLIST.id` strictly above all existing playlist rows.
    pub next_playlist_id: u32,
    /// Highest `DJDBPLAYLIST.id` among preserved foreign playlist rows (`0` if none).
    pub foreign_max_playlist_id: u32,
    /// Previous `export.pdb` sequence counter.
    pub existing_sequence: u32,
}

impl ReconcilePlan {
    /// Parses `pdb_bytes` (and optional `ext_pdb_bytes`) into a [`ReconcilePlan`].
    ///
    /// # Errors
    /// Returns [`crate::ExportError::Format`] if `pdb_bytes` cannot be decoded as a valid
    /// `DeviceSQL` `export.pdb`.
    pub fn from_pdb_bytes(
        pdb_bytes: &[u8],
        ext_pdb_bytes: Option<&[u8]>,
        policy: ReconcilePolicy,
    ) -> Result<Self> {
        let existing_pdb = ExportPdb::from_bytes(pdb_bytes)?;
        let existing_ext_pdb = ext_pdb_bytes.and_then(|b| ExportExtPdb::from_bytes(b).ok());
        Ok(Self::from_parsed(existing_pdb, existing_ext_pdb, policy))
    }

    /// Builds a [`ReconcilePlan`] from an already-parsed [`ExportPdb`] and optional [`ExportExtPdb`].
    #[must_use]
    pub fn from_parsed(
        existing_pdb: ExportPdb,
        existing_ext_pdb: Option<ExportExtPdb>,
        policy: ReconcilePolicy,
    ) -> Self {
        let artist_by_id: HashMap<u32, &str> = existing_pdb
            .artists
            .iter()
            .map(|a| (a.id, a.name.as_str()))
            .collect();
        let album_by_id: HashMap<u32, &str> = existing_pdb
            .albums
            .iter()
            .map(|a| (a.id, a.name.as_str()))
            .collect();

        let mut existing_tracks = Vec::with_capacity(existing_pdb.tracks.len());
        let mut occupied_audio_paths = HashSet::with_capacity(existing_pdb.tracks.len());
        let mut occupied_anlz_paths = HashSet::with_capacity(existing_pdb.tracks.len());
        let mut max_track_id = 0_u32;

        for t in &existing_pdb.tracks {
            max_track_id = max_track_id.max(t.id);
            if !t.file_path.is_empty() {
                occupied_audio_paths.insert(t.file_path.clone());
            }
            if !t.analyze_path.is_empty() {
                occupied_anlz_paths.insert(t.analyze_path.clone());
            }
            existing_tracks.push(ReconciledTrack {
                id: t.id,
                title: t.title.clone(),
                artist: artist_by_id
                    .get(&t.artist_id)
                    .copied()
                    .unwrap_or("")
                    .to_owned(),
                album: album_by_id
                    .get(&t.album_id)
                    .copied()
                    .unwrap_or("")
                    .to_owned(),
                file_path: t.file_path.clone(),
                analyze_path: t.analyze_path.clone(),
                artwork_id: t.artwork_id,
            });
        }

        let mut existing_artwork_paths = HashMap::with_capacity(existing_pdb.artwork.len());
        let mut max_artwork_id = 0_u32;
        for art in &existing_pdb.artwork {
            max_artwork_id = max_artwork_id.max(art.id);
            existing_artwork_paths.insert(art.id, art.path.clone());
        }

        let mut max_playlist_id = 0_u32;
        let mut existing_playlist_count = 0_usize;
        for node in &existing_pdb.playlist_tree {
            max_playlist_id = max_playlist_id.max(node.id);
            if !node.is_folder {
                existing_playlist_count += 1;
            }
        }

        let existing_sequence = existing_pdb.sequence;

        Self {
            policy,
            existing_pdb,
            existing_ext_pdb,
            existing_tracks,
            existing_artwork_paths,
            existing_playlist_count,
            occupied_audio_paths,
            occupied_anlz_paths,
            next_track_id: max_track_id.saturating_add(1).max(1),
            next_artwork_id: max_artwork_id.saturating_add(1).max(1),
            next_playlist_id: max_playlist_id.saturating_add(1).max(1),
            foreign_max_playlist_id: max_playlist_id,
            existing_sequence,
        }
    }

    /// Returns `true` if the foreign baseline contains any tracks, playlists, history, or
    /// `exportExt.pdb` `MyTag` data worth preserving across incremental `MergeExisting` syncs.
    #[must_use]
    pub fn has_foreign_content(&self) -> bool {
        !self.existing_pdb.tracks.is_empty()
            || !self.existing_pdb.playlist_tree.is_empty()
            || !self.existing_pdb.history_playlists.is_empty()
            || !self.existing_pdb.hot_cue_banklists.is_empty()
            || self
                .existing_ext_pdb
                .as_ref()
                .is_some_and(|e| !e.my_tags.is_empty() || !e.histories.is_empty())
    }

    /// Computes a [`ReconcileSummary`] given the count of existing tracks that will be preserved.
    #[must_use]
    pub fn summary(&self, preserved_tracks: usize) -> ReconcileSummary {
        ReconcileSummary {
            policy: self.policy,
            existing_tracks: self.existing_tracks.len(),
            preserved_tracks,
            existing_playlists: self.existing_playlist_count,
        }
    }

    /// Returns drive-relative paths from the pre-existing `export.pdb` that should be deleted
    /// when [`ReconcilePolicy::CleanSync`] is explicitly selected, skipping any paths still
    /// referenced by the new export selection and restricting deletions strictly to Pioneer export
    /// folders (`/Contents/`, `/PIONEER/USBANLZ/`, `/PIONEER/Artwork/`).
    #[must_use]
    pub fn stale_files_for_clean_sync(
        &self,
        desired_audio_paths: &HashSet<&str>,
        desired_anlz_paths: &HashSet<String>,
        desired_artwork_ids: &HashSet<u32>,
    ) -> Vec<String> {
        let mut out = Vec::new();
        for track in &self.existing_tracks {
            if track.file_path.starts_with("/Contents/")
                && !desired_audio_paths.contains(track.file_path.as_str())
            {
                out.push(track.file_path.clone());
            }
            if track.analyze_path.starts_with("/PIONEER/USBANLZ/") {
                for companion in anlz_companion_paths(&track.analyze_path) {
                    if !desired_anlz_paths.contains(&companion) {
                        out.push(companion);
                    }
                }
            }
        }
        for &art_id in self.existing_artwork_paths.keys() {
            if !desired_artwork_ids.contains(&art_id) {
                let small = legacy_artwork_path(art_id);
                let med = legacy_artwork_medium_path(art_id);
                if small.starts_with("/PIONEER/Artwork/") {
                    out.push(small);
                }
                if med.starts_with("/PIONEER/Artwork/") {
                    out.push(med);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Discovered sync state of a target USB drive before planning the export delta.
#[derive(Debug)]
pub enum TargetSyncState {
    /// Clean drive or directory with neither `opendsync.manifest` nor `export.pdb`.
    FreshDrive,
    /// Drive previously synced by `open-dj` containing a valid `opendsync.manifest`.
    Managed(SyncManifest),
    /// Drive contains an existing `export.pdb` (e.g. from rekordbox) without `opendsync.manifest`.
    NeedsReconcile(Box<ReconcilePlan>),
}

/// Inspects `target_root` to detect an existing `opendsync.manifest` or a foreign rekordbox
/// `export.pdb` requiring reconciliation.
///
/// # Errors
/// Returns [`crate::ExportError`] if an existing manifest or `export.pdb` cannot be read or parsed.
pub fn inspect_target(target_root: &Path, policy: ReconcilePolicy) -> Result<TargetSyncState> {
    let manifest_path = drive_rel_to_host_path(target_root, MANIFEST_DRIVE_PATH)?;
    if manifest_path.is_file() {
        let bytes = fs::read(&manifest_path)?;
        let manifest = SyncManifest::from_bytes(&bytes)?;
        return Ok(TargetSyncState::Managed(manifest));
    }

    let pdb_path = drive_rel_to_host_path(target_root, EXPORT_PDB_DRIVE_PATH)?;
    if pdb_path.is_file() {
        let pdb_bytes = fs::read(&pdb_path)?;
        let ext_path = drive_rel_to_host_path(target_root, EXPORT_EXT_PDB_DRIVE_PATH)?;
        let ext_bytes = if ext_path.is_file() {
            fs::read(&ext_path).ok()
        } else {
            None
        };
        let plan = ReconcilePlan::from_pdb_bytes(&pdb_bytes, ext_bytes.as_deref(), policy)?;
        return Ok(TargetSyncState::NeedsReconcile(Box::new(plan)));
    }

    Ok(TargetSyncState::FreshDrive)
}

/// Extracts the untouched foreign (e.g. rekordbox) baseline from a previously merged `export.pdb`
/// and optional `exportExt.pdb` by excluding rows managed by `prev_manifest`.
///
/// Preserves all foreign tracks, referenced lookup rows, foreign playlists (`id <= foreign_max_playlist_id`),
/// playback history, hot cue banklists, and `exportExt.pdb` `MyTag` / extended rows without
/// accumulating orphaned managed lookup rows across repeated incremental syncs.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn extract_foreign_baseline(
    merged_pdb: &ExportPdb,
    merged_ext_pdb: Option<ExportExtPdb>,
    prev_manifest: &SyncManifest,
    policy: ReconcilePolicy,
) -> ReconcilePlan {
    let managed_track_ids: HashSet<u32> = prev_manifest
        .tracks
        .iter()
        .map(|t| t.pdb_track_id)
        .collect();
    let managed_art_ids: HashSet<u32> = prev_manifest
        .tracks
        .iter()
        .filter_map(|t| (t.artwork_id != 0).then_some(t.artwork_id))
        .collect();

    let foreign_tracks: Vec<_> = merged_pdb
        .tracks
        .iter()
        .filter(|t| !managed_track_ids.contains(&t.id))
        .cloned()
        .collect();

    let mut used_genres = HashSet::new();
    let mut used_artists = HashSet::new();
    let mut used_albums = HashSet::new();
    let mut used_labels = HashSet::new();
    let mut used_keys = HashSet::new();
    let mut foreign_art_ids = HashSet::new();

    for t in &foreign_tracks {
        if t.genre_id != 0 {
            used_genres.insert(t.genre_id);
        }
        for aid in [
            t.artist_id,
            t.remixer_id,
            t.composer_id,
            t.original_artist_id,
        ] {
            if aid != 0 {
                used_artists.insert(aid);
            }
        }
        if t.album_id != 0 {
            used_albums.insert(t.album_id);
        }
        if t.label_id != 0 {
            used_labels.insert(t.label_id);
        }
        if t.key_id != 0 {
            used_keys.insert(t.key_id);
        }
        if t.artwork_id != 0 {
            foreign_art_ids.insert(t.artwork_id);
        }
    }

    let foreign_albums: Vec<_> = merged_pdb
        .albums
        .iter()
        .filter(|al| used_albums.contains(&al.id))
        .cloned()
        .collect();
    for al in &foreign_albums {
        if al.artist_id != 0 {
            used_artists.insert(al.artist_id);
        }
    }

    let foreign_playlist_tree: Vec<_> = merged_pdb
        .playlist_tree
        .iter()
        .filter(|pl| pl.id <= prev_manifest.foreign_max_playlist_id)
        .cloned()
        .collect();
    let foreign_pl_ids: HashSet<u32> = foreign_playlist_tree.iter().map(|pl| pl.id).collect();
    let foreign_playlist_entries: Vec<_> = merged_pdb
        .playlist_entries
        .iter()
        .filter(|pe| foreign_pl_ids.contains(&pe.playlist_id))
        .cloned()
        .collect();

    let foreign_pdb = ExportPdb {
        sequence: merged_pdb.sequence,
        tracks: foreign_tracks,
        genres: merged_pdb
            .genres
            .iter()
            .filter(|g| used_genres.contains(&g.id))
            .cloned()
            .collect(),
        artists: merged_pdb
            .artists
            .iter()
            .filter(|a| used_artists.contains(&a.id))
            .cloned()
            .collect(),
        albums: foreign_albums,
        labels: merged_pdb
            .labels
            .iter()
            .filter(|l| used_labels.contains(&l.id))
            .cloned()
            .collect(),
        keys: merged_pdb
            .keys
            .iter()
            .filter(|k| used_keys.contains(&k.id))
            .cloned()
            .collect(),
        colors: merged_pdb.colors.clone(),
        playlist_tree: foreign_playlist_tree,
        playlist_entries: foreign_playlist_entries,
        hot_cue_banklists: merged_pdb.hot_cue_banklists.clone(),
        hot_cue_banklist_entries: merged_pdb.hot_cue_banklist_entries.clone(),
        history_playlists: merged_pdb.history_playlists.clone(),
        history_entries: merged_pdb.history_entries.clone(),
        artwork: merged_pdb
            .artwork
            .iter()
            .filter(|a| foreign_art_ids.contains(&a.id) || !managed_art_ids.contains(&a.id))
            .cloned()
            .collect(),
        mixer_params: merged_pdb.mixer_params.clone(),
        hot_cue_bank_points: merged_pdb.hot_cue_bank_points.clone(),
        columns: merged_pdb.columns.clone(),
        categories: merged_pdb.categories.clone(),
        sorts: merged_pdb.sorts.clone(),
        properties: merged_pdb.properties.clone(),
    };

    let mut plan = ReconcilePlan::from_parsed(foreign_pdb, merged_ext_pdb, policy);
    plan.foreign_max_playlist_id = plan
        .foreign_max_playlist_id
        .max(prev_manifest.foreign_max_playlist_id);
    plan
}

/// Reconstructs the preserved foreign [`ReconcilePlan`] from disk when `prev_manifest.has_foreign_state`
/// is `true`. Returns `Ok(None)` immediately (with zero disk I/O) on normal 100%-managed drives.
///
/// # Errors
/// Returns [`crate::ExportError`] if `export.pdb` exists but cannot be read or parsed.
pub fn reconstruct_foreign_plan(
    target_root: &Path,
    prev_manifest: &SyncManifest,
    policy: ReconcilePolicy,
) -> Result<Option<ReconcilePlan>> {
    if !prev_manifest.has_foreign_state {
        return Ok(None);
    }
    let pdb_path = drive_rel_to_host_path(target_root, EXPORT_PDB_DRIVE_PATH)?;
    if !pdb_path.is_file() {
        return Ok(None);
    }
    let pdb_bytes = fs::read(&pdb_path)?;
    let merged_pdb = ExportPdb::from_bytes(&pdb_bytes)?;
    let ext_path = drive_rel_to_host_path(target_root, EXPORT_EXT_PDB_DRIVE_PATH)?;
    let merged_ext = if ext_path.is_file() {
        fs::read(&ext_path)
            .ok()
            .and_then(|b| ExportExtPdb::from_bytes(&b).ok())
    } else {
        None
    };

    Ok(Some(extract_foreign_baseline(
        &merged_pdb,
        merged_ext,
        prev_manifest,
        policy,
    )))
}

fn anlz_companion_paths(dat_path: &str) -> Vec<String> {
    let mut paths = vec![dat_path.to_owned()];
    if let Some(stem) = dat_path.strip_suffix(".DAT") {
        paths.push(format!("{stem}.EXT"));
        paths.push(format!("{stem}.2EX"));
    } else if let Some(stem) = dat_path.strip_suffix(".dat") {
        paths.push(format!("{stem}.EXT"));
        paths.push(format!("{stem}.2EX"));
    }
    paths
}

#[cfg(test)]
mod tests {
    use opendj_formats::pdb::{
        AlbumRow, ArtistRow, ArtworkRow, PlaylistTreeRow, PropertyRow, TrackRow,
    };
    use tempfile::tempdir;

    use super::*;

    fn sample_rekordbox_pdb() -> ExportPdb {
        ExportPdb {
            sequence: 77,
            artists: vec![ArtistRow {
                id: 1,
                name: "Existing DJ".to_owned(),
            }],
            albums: vec![AlbumRow {
                id: 1,
                artist_id: 1,
                unknown1: 0,
                unknown2: 0,
                name: "Classic Vinyl".to_owned(),
            }],
            artwork: vec![ArtworkRow {
                id: 3,
                path: legacy_artwork_path(3),
            }],
            tracks: vec![TrackRow {
                id: 5,
                artist_id: 1,
                album_id: 1,
                artwork_id: 3,
                title: "Old Track".to_owned(),
                filename: "old_track.mp3".to_owned(),
                file_path: "/Contents/Existing DJ/Classic Vinyl/old_track.mp3".to_owned(),
                analyze_path: "/PIONEER/USBANLZ/P010/00001234/ANLZ0000.DAT".to_owned(),
                ..TrackRow::default()
            }],
            playlist_tree: vec![PlaylistTreeRow {
                parent_id: 0,
                unknown: 0,
                sort_order: 0,
                id: 4,
                is_folder: false,
                name: "Rekordbox Set".to_owned(),
            }],
            properties: vec![PropertyRow {
                number_of_contents: 1,
                ..PropertyRow::default()
            }],
            ..ExportPdb::default()
        }
    }

    #[test]
    fn inspect_target_detects_rekordbox_pdb_without_manifest() {
        let dir = tempdir();
        assert!(dir.is_ok());
        if let Ok(tmp) = dir {
            let pdb_dir = tmp.path().join("PIONEER").join("rekordbox");
            assert!(fs::create_dir_all(&pdb_dir).is_ok());
            let pdb = sample_rekordbox_pdb();
            let bytes = pdb.to_bytes();
            assert!(bytes.is_ok());
            if let Ok(raw) = bytes {
                assert!(fs::write(pdb_dir.join("export.pdb"), raw).is_ok());
            }

            let state = inspect_target(tmp.path(), ReconcilePolicy::MergeExisting);
            assert!(state.is_ok());
            if let Ok(TargetSyncState::NeedsReconcile(plan)) = state {
                assert_eq!(plan.existing_tracks.len(), 1);
                assert_eq!(plan.existing_tracks[0].artist, "Existing DJ");
                assert_eq!(plan.existing_tracks[0].album, "Classic Vinyl");
                assert_eq!(plan.next_track_id, 6);
                assert_eq!(plan.next_artwork_id, 4);
                assert_eq!(plan.next_playlist_id, 5);
                assert_eq!(plan.existing_sequence, 77);
                assert!(
                    plan.occupied_audio_paths
                        .contains("/Contents/Existing DJ/Classic Vinyl/old_track.mp3")
                );

                let orphaned = plan.stale_files_for_clean_sync(
                    &HashSet::new(),
                    &HashSet::new(),
                    &HashSet::new(),
                );
                assert!(
                    orphaned
                        .contains(&"/Contents/Existing DJ/Classic Vinyl/old_track.mp3".to_owned())
                );
                assert!(
                    orphaned.contains(&"/PIONEER/USBANLZ/P010/00001234/ANLZ0000.DAT".to_owned())
                );
                assert!(
                    orphaned.contains(&"/PIONEER/USBANLZ/P010/00001234/ANLZ0000.EXT".to_owned())
                );
                assert!(
                    orphaned.contains(&"/PIONEER/USBANLZ/P010/00001234/ANLZ0000.2EX".to_owned())
                );
                assert!(orphaned.contains(&"/PIONEER/Artwork/00001/a3.jpg".to_owned()));
                assert!(orphaned.contains(&"/PIONEER/Artwork/00001/a3_m.jpg".to_owned()));
            } else {
                unreachable!("expected NeedsReconcile");
            }
        }
    }
}
