//! Core configuration, error, warning, and progress types for `opendj-export`.

use std::path::PathBuf;

use opendj_core::{CoreError, KeyNotation, LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS, TrackId};
use opendj_db::DbError;
use opendj_formats::FormatError;
use opendj_formats::settings::{DevSetting, DjmMySetting, MySetting, MySetting2, RbFltr};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Convenience result alias for `opendj-export` operations.
pub type Result<T> = std::result::Result<T, ExportError>;

/// Default sequential audio copy buffer size (`4 MiB`).
pub const DEFAULT_COPY_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Minimum allowed copy buffer size (`64 KiB`).
pub const MIN_COPY_BUFFER_BYTES: usize = 64 * 1024;

/// Maximum allowed copy buffer size (`16 MiB`).
pub const MAX_COPY_BUFFER_BYTES: usize = 16 * 1024 * 1024;

/// Maximum parallel CPU prep workers (`<= 8` to keep USB I/O decoupled and memory bounded).
pub const MAX_PREP_WORKERS: usize = 8;

/// Structured errors returned by the USB export and incremental sync engine.
#[derive(Debug, Error)]
pub enum ExportError {
    /// Underlying filesystem or volume I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Binary format codec failure (`ANLZ`, `export.pdb`, `*SETTING*.DAT`).
    #[error("format error: {0}")]
    Format(#[from] FormatError),

    /// Core domain invariant violation.
    #[error("core domain error: {0}")]
    Core(#[from] CoreError),

    /// Local SQLite library query error.
    #[error("database error: {0}")]
    Db(#[from] DbError),

    /// Artwork image decode or JPEG encode error.
    #[error("artwork processing error: {0}")]
    Image(String),

    /// Target volume does not have enough free bytes to complete the export delta.
    #[error(
        "insufficient space on '{}': required {required_bytes} bytes, available {available_bytes} bytes",
        target.display()
    )]
    InsufficientSpace {
        /// Estimated bytes needed for the delta plus safety margin.
        required_bytes: u64,
        /// Available bytes reported by `statvfs`.
        available_bytes: u64,
        /// Target volume or directory path.
        target: PathBuf,
    },

    /// A playlist exceeded legacy `DeviceSQL`'s 1,000-track hardware limit under
    /// [`PlaylistLimitPolicy::Block`].
    #[error(
        "playlist '{playlist_name}' has {track_count} tracks, exceeding legacy DeviceSQL limit of {limit}"
    )]
    PlaylistLimitExceeded {
        /// Display name of the oversized playlist.
        playlist_name: String,
        /// Actual track count in the playlist.
        track_count: usize,
        /// Hardware limit that was exceeded.
        limit: usize,
    },

    /// Corrupted or incompatible `opendsync.manifest` binary payload.
    #[error("invalid sync manifest: {0}")]
    InvalidManifest(String),

    /// Invalid export configuration or missing requested playlist name.
    #[error("invalid export configuration: {0}")]
    InvalidConfig(String),

    /// Referenced source audio file does not exist on disk.
    #[error("missing source audio file for track {track_id}: '{}'", path.display())]
    MissingSourceFile {
        /// Track identifier.
        track_id: TrackId,
        /// Expected local audio file path.
        path: PathBuf,
    },

    /// Unsafe drive-relative path (e.g. path traversal) rejected before filesystem access.
    #[error("unsafe target path rejected: '{0}'")]
    UnsafePath(String),
}

/// Policy for handling playlists that exceed legacy `DeviceSQL`'s 1,000-track hardware limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PlaylistLimitPolicy {
    /// Automatically split oversized playlists into `"<Name> (Part 1)"`, `"<Name> (Part 2)"`, ...
    /// and emit [`ExportWarning::PlaylistSplit`] (default).
    #[default]
    AutoSplit,
    /// Abort export with [`ExportError::PlaylistLimitExceeded`] if any playlist exceeds the limit.
    Block,
}

/// Policy for reconciling an existing `PIONEER/rekordbox/export.pdb` when no
/// `opendsync.manifest` is present on the target drive (e.g., a drive previously exported by
/// rekordbox).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ReconcilePolicy {
    /// Preserve existing tracks, artwork, playlists, and history from `export.pdb` and merge new
    /// exports alongside them without deleting existing files (safe default).
    #[default]
    MergeExisting,
    /// Replace the drive's `export.pdb` with the new selection and delete unreferenced files from
    /// the prior export under `/Contents/`, `/PIONEER/USBANLZ/`, and `/PIONEER/Artwork/`.
    CleanSync,
}

/// Target flash storage profile controlling writer queue depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FlashProfile {
    /// USB 3.0 FAT32 thumb drive (`Q = 1` strictly sequential streaming to prevent FTL collapse).
    #[default]
    Usb3Fat32,
    /// High-speed USB 3.2 Gen 2 / `NVMe` portable SSD (`Q = 4` concurrent sequential writers).
    HighSpeedSsd,
}

impl FlashProfile {
    /// Effective concurrent writer queue depth for Phase B audio streaming.
    #[must_use]
    pub const fn audio_queue_depth(self) -> usize {
        match self {
            Self::Usb3Fat32 => 1,
            Self::HighSpeedSsd => 4,
        }
    }
}

/// Non-fatal warnings surfaced during export for CLI summaries and Sync Manager UI display.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportWarning {
    /// A playlist exceeded the legacy 1,000-track `DeviceSQL` limit and was auto-split.
    PlaylistSplit {
        /// Original playlist name before splitting.
        original_name: String,
        /// Original track count before splitting.
        track_count: usize,
        /// Generated part playlist names in order.
        parts: Vec<String>,
    },
    /// Existing `export.pdb` without `opendsync.manifest` was reconciled according to policy.
    ExistingPdbReconciled {
        /// Number of tracks discovered in the pre-existing `export.pdb`.
        existing_tracks: usize,
        /// Number of pre-existing tracks preserved in the resulting `export.pdb`.
        preserved_tracks: usize,
        /// Policy applied during reconciliation.
        policy: ReconcilePolicy,
    },
    /// Local ANLZ cache files were absent for a track (fallback minimal ANLZ synthesized if possible).
    MissingAnlzCache {
        /// Track identifier.
        track_id: TrackId,
        /// Track title.
        title: String,
        /// Expected local ANLZ cache directory.
        expected_dir: PathBuf,
    },
    /// Artwork bytes could not be decoded or resized; track exported without artwork.
    ArtworkDecodeFailed {
        /// Track identifier.
        track_id: TrackId,
        /// Diagnostic error detail.
        detail: String,
    },
}

/// High-level execution phase emitted in [`ExportProgress`] callbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportPhase {
    /// Loading selection, reconciling existing PDB, and running O(1) manifest diff.
    ScanningAndDiffing,
    /// Phase A: Deleting orphaned audio, ANLZ, and artwork files and pruning empty directories.
    DeletingOrphans,
    /// Phase B: Streaming new/changed audio sorted by `(Artist, Album, File)`.
    CopyingAudio,
    /// Phase C: Parallel CPU cue/PSSI patching overlapped with `(P0XX, YYYYYYYY)`-sorted ANLZ writes.
    WritingAnlz,
    /// Phase D: Parallel JPEG 80x80/240x240 resizing overlapped with `%05d`-sorted artwork writes.
    WritingArtwork,
    /// Phase E: Building `export.pdb` + `exportExt.pdb` in RAM and streaming DBs, settings & manifest.
    WritingDatabases,
    /// Phase F: Executing one final volume/directory durability sync.
    FinalSync,
    /// Export finished cleanly.
    Completed,
}

impl ExportPhase {
    /// Short human-readable phase label suitable for CLI progress bars and UI status indicators.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ScanningAndDiffing => "Scanning & diffing",
            Self::DeletingOrphans => "Cleaning orphans",
            Self::CopyingAudio => "Copying audio",
            Self::WritingAnlz => "Writing ANLZ",
            Self::WritingArtwork => "Writing artwork",
            Self::WritingDatabases => "Writing databases",
            Self::FinalSync => "Syncing volume",
            Self::Completed => "Completed",
        }
    }
}

/// Structured live progress snapshot emitted during USB export (ready for CLI & Tauri Sync UI).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportProgress {
    /// Active export phase.
    pub phase: ExportPhase,
    /// Completed file operations in the current phase.
    pub files_done: usize,
    /// Total file operations planned for the current phase.
    pub files_total: usize,
    /// Cumulative payload bytes written to the target drive so far.
    pub bytes_written: u64,
    /// Estimated total payload bytes to write across the entire export delta.
    pub bytes_total: u64,
    /// Rolling overall write throughput in MB/s (`bytes / 1_000_000 / elapsed_secs`).
    pub throughput_mb_per_sec: f64,
}

/// Compact summary of existing-USB reconciliation included in [`ExportReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconcileSummary {
    /// Policy that was applied.
    pub policy: ReconcilePolicy,
    /// Track rows discovered in the pre-existing `export.pdb`.
    pub existing_tracks: usize,
    /// Existing tracks preserved in the merged `export.pdb`.
    pub preserved_tracks: usize,
    /// Existing playlists discovered in the pre-existing `export.pdb`.
    pub existing_playlists: usize,
}

/// Configuration for running an external drive / USB export.
#[derive(Debug, Clone)]
pub struct ExportConfig {
    /// Target USB mount point or directory root (will contain `Contents/` and `PIONEER/`).
    pub target_root: PathBuf,
    /// Local ANLZ cache directory (`<anlz_cache_dir>/<uuid[0..3]>/<uuid[3..]>/ANLZ0000.*`).
    pub anlz_cache_dir: PathBuf,
    /// Optional playlist/folder names to export (empty = export entire library & playlist tree).
    pub playlist_names: Vec<String>,
    /// Policy for playlists exceeding [`Self::max_tracks_per_playlist`].
    pub playlist_limit_policy: PlaylistLimitPolicy,
    /// Maximum tracks per legacy `DeviceSQL` playlist (default: `1,000`).
    pub max_tracks_per_playlist: usize,
    /// Policy when an existing `export.pdb` is found without `opendsync.manifest`.
    pub reconcile_policy: ReconcilePolicy,
    /// Musical key notation written to `DJDBKEY` (`Camelot`, `Classic`, `OpenKey`, etc.).
    pub key_notation: KeyNotation,
    /// USB device label recorded in `DJDBPROPERTY.device_name`.
    pub device_name: String,
    /// DJ profile username written to `PIONEER/djprofile.nxs`.
    pub dj_username: String,
    /// Parallel CPU prep pool worker count (`0` = auto `available_parallelism().min(8)`, hard-capped at `8`).
    pub prep_workers: usize,
    /// Reusable sequential I/O buffer size in bytes (default `4 MiB`, clamped `64 KiB..=16 MiB`).
    pub copy_buffer_bytes: usize,
    /// Flash storage concurrency profile (`Usb3Fat32` default vs `HighSpeedSsd`).
    pub flash_profile: FlashProfile,
    /// Skip the pre-flight `statvfs()` free-space check (for specialized synthetic tests).
    pub skip_free_space_check: bool,
    /// Hardware display settings written to `PIONEER/DEVSETTING.DAT`.
    pub dev_setting: DevSetting,
    /// Hardware My Settings written to `PIONEER/MYSETTING.DAT`.
    pub my_setting: MySetting,
    /// Hardware CDJ-3000/NXS2+ settings written to `PIONEER/MYSETTING2.DAT`.
    pub my_setting2: MySetting2,
    /// Mixer settings written to `PIONEER/DJMMYSETTING.DAT`.
    pub djm_setting: DjmMySetting,
    /// Hardware track filter settings written to `PIONEER/rekordbox/RBFLTR.DAT`.
    pub rb_fltr: RbFltr,
}

impl ExportConfig {
    /// Creates an [`ExportConfig`] with hardware-grounded defaults targeting `target_root` and
    /// reading local ANLZ caches from `anlz_cache_dir`.
    #[must_use]
    pub fn new(target_root: impl Into<PathBuf>, anlz_cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            target_root: target_root.into(),
            anlz_cache_dir: anlz_cache_dir.into(),
            playlist_names: Vec::new(),
            playlist_limit_policy: PlaylistLimitPolicy::AutoSplit,
            max_tracks_per_playlist: LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS,
            reconcile_policy: ReconcilePolicy::MergeExisting,
            key_notation: KeyNotation::Classic,
            device_name: "OPENDJ".to_owned(),
            dj_username: "OpenDJ".to_owned(),
            prep_workers: 0,
            copy_buffer_bytes: DEFAULT_COPY_BUFFER_BYTES,
            flash_profile: FlashProfile::Usb3Fat32,
            skip_free_space_check: false,
            dev_setting: DevSetting::default(),
            my_setting: MySetting::default(),
            my_setting2: MySetting2::default(),
            djm_setting: DjmMySetting::default(),
            rb_fltr: RbFltr::default(),
        }
    }

    /// Returns the effective bounded CPU prep worker count (`1..=8`).
    #[must_use]
    pub fn effective_prep_workers(&self) -> usize {
        if self.prep_workers == 0 {
            let avail = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
            avail.clamp(1, MAX_PREP_WORKERS)
        } else {
            self.prep_workers.clamp(1, MAX_PREP_WORKERS)
        }
    }

    /// Returns the effective clamped sequential copy buffer size in bytes (`64 KiB..=16 MiB`).
    #[must_use]
    pub fn effective_copy_buffer_bytes(&self) -> usize {
        self.copy_buffer_bytes
            .clamp(MIN_COPY_BUFFER_BYTES, MAX_COPY_BUFFER_BYTES)
    }
}

/// Complete telemetry summary returned when an export finishes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportReport {
    /// Target USB mount point or directory root.
    pub target_root: PathBuf,
    /// Total exported tracks managed by this export run.
    pub total_tracks: usize,
    /// Total leaf playlists present in the exported `export.pdb`.
    pub exported_playlists: usize,
    /// Number of audio files copied in Phase B.
    pub audio_copied: usize,
    /// Number of tracks whose ANLZ triplet files were written in Phase C.
    pub anlz_written: usize,
    /// Number of unique artwork pairs (`a<id>.jpg` + `a<id>_m.jpg`) written in Phase D.
    pub artwork_written: usize,
    /// Number of orphaned files deleted in Phase A.
    pub files_deleted: usize,
    /// Number of tracks skipped with zero file writes because manifest hashes matched.
    pub unchanged_tracks: usize,
    /// Total payload bytes written to the target drive across all phases.
    pub bytes_written: u64,
    /// Whether `export.pdb` / `exportExt.pdb` were rebuilt and streamed in Phase E.
    pub databases_written: bool,
    /// Elapsed milliseconds for manifest loading and O(1) diff computation.
    pub diff_elapsed_ms: u64,
    /// Elapsed milliseconds for full in-RAM `export.pdb` + `exportExt.pdb` assembly.
    pub pdb_build_elapsed_ms: u64,
    /// Total wall-clock elapsed milliseconds for the entire export.
    pub total_elapsed_ms: u64,
    /// Average write throughput in MB/s (`bytes / 1_000_000 / total_elapsed_secs`).
    pub throughput_mb_per_sec: f64,
    /// Optional summary if an existing rekordbox `export.pdb` was reconciled.
    pub reconcile_summary: Option<ReconcileSummary>,
    /// Non-fatal warnings (e.g., auto-split >1,000-track playlists, missing local ANLZ caches).
    pub warnings: Vec<ExportWarning>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_phase_labels_and_config_clamping_work() {
        for phase in [
            ExportPhase::ScanningAndDiffing,
            ExportPhase::DeletingOrphans,
            ExportPhase::CopyingAudio,
            ExportPhase::WritingAnlz,
            ExportPhase::WritingArtwork,
            ExportPhase::WritingDatabases,
            ExportPhase::FinalSync,
            ExportPhase::Completed,
        ] {
            assert_ne!(phase.label(), "");
        }

        let mut cfg = ExportConfig::new("/tmp/usb", "/tmp/cache");
        assert!((1..=MAX_PREP_WORKERS).contains(&cfg.effective_prep_workers()));
        cfg.prep_workers = 64;
        assert_eq!(cfg.effective_prep_workers(), MAX_PREP_WORKERS);
        cfg.copy_buffer_bytes = 128;
        assert_eq!(cfg.effective_copy_buffer_bytes(), MIN_COPY_BUFFER_BYTES);
        cfg.copy_buffer_bytes = 128 * 1024 * 1024;
        assert_eq!(cfg.effective_copy_buffer_bytes(), MAX_COPY_BUFFER_BYTES);
        assert_eq!(FlashProfile::Usb3Fat32.audio_queue_depth(), 1);
        assert_eq!(FlashProfile::HighSpeedSsd.audio_queue_depth(), 4);
    }
}
