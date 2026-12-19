//! 10x hardware-grounded external drive / USB export and incremental sync engine for `open-dj`.
//!
//! Architecture (ADR / Phase 3):
//! - [`manifest`]: Compact binary `PIONEER/rekordbox/opendsync.manifest` with O(1)-per-track
//!   in-RAM diffing (<35 ms for 10,000 tracks) and shared-artwork reference counting.
//! - [`reconcile`]: Safe reconciliation for USB drives with an existing `export.pdb` and no
//!   `opendsync.manifest` (`MergeExisting` default vs explicit `CleanSync`).
//! - [`playlist_split`]: Legacy `DeviceSQL` >1,000-track playlist warning & auto-splitter.
//! - [`artwork`] & [`prep`]: Bounded (`<= 8` workers) parallel `rayon` CPU prep pool for
//!   `/Contents/` NFC/48-char path sanitization, `USBANLZ` UTF-16LE hashing, in-RAM `PCOB`/`PCO2`
//!   cue injection & `PSSI` XOR scrambling, and 80×80 / 240×240 JPEG resizing.
//! - [`pdb_builder`]: 100% in-RAM `DeviceSQL` `export.pdb` (20 `DJDB*` tables) + `exportExt.pdb`
//!   (9 `DJED*` tables) + CRC-16-XMODEM `*SETTING*.DAT` + `RBFLTR.DAT` + `djprofile.nxs` builder
//!   (<150 ms for 10,000 tracks).
//! - [`writer`] & [`engine`]: 1× `statvfs()` pre-flight free-space check, phased directory-sorted
//!   sequential streaming (2–4 MiB reusable buffers, zero per-file `_fsync()`, one final volume
//!   sync), and structured [`ExportProgress`] callbacks.

pub mod artwork;
pub mod engine;
pub mod error;
pub mod manifest;
pub mod pdb_builder;
pub mod playlist_split;
pub mod prep;
pub mod reconcile;
pub mod writer;

pub use artwork::{
    ARTWORK_CACHE_DIR_NAME, ARTWORK_CACHE_MAX_DIM, ARTWORK_JPEG_QUALITY, ARTWORK_MEDIUM_DIM,
    ARTWORK_SMALL_DIM, CachedArtwork, PreparedArtwork, artwork_cache_dir_for_anlz,
    cache_artwork_thumbnail, load_artwork_bytes, prepare_artwork, resize_artwork_pair,
};
pub use engine::{export_from_db, export_selection, load_selection_from_db};
pub use error::{
    DEFAULT_COPY_BUFFER_BYTES, ExportConfig, ExportError, ExportPhase, ExportProgress,
    ExportReport, ExportWarning, FlashProfile, MAX_COPY_BUFFER_BYTES, MAX_PREP_WORKERS,
    MIN_COPY_BUFFER_BYTES, PlaylistLimitPolicy, ReconcilePolicy, ReconcileSummary, Result,
};
pub use manifest::{
    ANLZ_FLAG_DAT, ANLZ_FLAG_EX2, ANLZ_FLAG_EXT, MANIFEST_DRIVE_PATH,
    MANIFEST_FLAG_HAS_FOREIGN_STATE, MANIFEST_MAGIC, MANIFEST_VERSION, ManifestDiff,
    ManifestTrackEntry, SyncManifest, compute_anlz_hash, compute_art_hash, compute_cue_hash,
    compute_meta_hash, compute_playlist_tree_digest, diff_manifest,
};
pub use pdb_builder::{
    BuiltDeviceDatabases, PdbBuildInput, PdbTrackInput, SerializedSettingsBundle,
    build_device_databases, collect_pdb_track_inputs, default_browse_categories,
    default_browse_columns, default_browse_sorts,
};
pub use playlist_split::{
    SplitPlaylistResult, split_for_legacy_devicesql, split_oversized_playlists,
};
pub use prep::{
    AnlzPrepJob, ExportPlan, ExportSelection, ExportTrackInput, LocalAnlzFiles, PlannedTrack,
    PreparedAnlzPayload, build_export_plan, build_prep_pool, prepare_anlz_batch_parallel,
    prepare_artwork_batch_parallel, prepare_single_anlz,
};
pub use reconcile::{
    EXPORT_EXT_PDB_DRIVE_PATH, EXPORT_PDB_DRIVE_PATH, ReconcilePlan, ReconciledTrack,
    TargetSyncState, extract_foreign_baseline, inspect_target, reconstruct_foreign_plan,
};
pub use writer::{
    DirCache, copy_file_sequential, delete_orphans_and_prune, drive_rel_to_host_path,
    final_volume_sync, query_available_space, write_bytes_atomic, write_bytes_no_fsync,
};
