//! `opendj export` — 10x hardware-grounded external drive / USB export and incremental sync CLI.

use std::fmt::Write as _;
use std::path::PathBuf;

use indicatif::{ProgressBar, ProgressStyle};
use opendj_db::LibraryDb;
use opendj_export::{
    ExportConfig, ExportPhase, ExportProgress, ExportReport, ExportWarning, FlashProfile,
    PlaylistLimitPolicy, ReconcilePolicy, export_from_db,
};

use crate::CliError;

/// Parsed CLI options for `opendj export`.
#[derive(Debug, Clone)]
pub struct ExportArgs {
    pub db_path: PathBuf,
    pub cache_dir: PathBuf,
    pub target: PathBuf,
    pub playlists: Vec<String>,
    pub limit_policy: PlaylistLimitPolicy,
    pub clean: bool,
    pub device_name: String,
    pub dj_username: String,
    pub workers: usize,
    pub ssd: bool,
    pub quiet: bool,
}

/// Runs an incremental or cold USB export from `args.db_path` to `args.target` with live phase
/// progress reporting.
///
/// # Errors
/// Returns [`CliError`] if opening the database or exporting fails.
pub fn run_export(args: &ExportArgs) -> Result<ExportReport, CliError> {
    let db = LibraryDb::open(&args.db_path)?;

    let mut config = ExportConfig::new(&args.target, &args.cache_dir);
    config.playlist_names.clone_from(&args.playlists);
    config.playlist_limit_policy = args.limit_policy;
    config.reconcile_policy = if args.clean {
        ReconcilePolicy::CleanSync
    } else {
        ReconcilePolicy::MergeExisting
    };
    config.device_name.clone_from(&args.device_name);
    config.dj_username.clone_from(&args.dj_username);
    config.prep_workers = args.workers;
    config.flash_profile = if args.ssd {
        FlashProfile::HighSpeedSsd
    } else {
        FlashProfile::Usb3Fat32
    };

    let pb = build_export_progress_bar(args.quiet);
    let mut last_phase: Option<ExportPhase> = None;

    let report = export_from_db(&db, &config, |progress: ExportProgress| {
        if args.quiet {
            return;
        }
        if last_phase != Some(progress.phase) {
            last_phase = Some(progress.phase);
            let len = u64::try_from(progress.files_total.max(1)).unwrap_or(u64::MAX);
            pb.set_length(len);
        }
        pb.set_position(u64::try_from(progress.files_done).unwrap_or(u64::MAX));
        pb.set_message(format!(
            "{} ({:.1} MB/s)",
            progress.phase.label(),
            progress.throughput_mb_per_sec
        ));
    })?;

    pb.finish_and_clear();
    Ok(report)
}

/// Formats an [`ExportReport`] into a concise human-readable terminal summary.
#[must_use]
pub fn format_export_human(report: &ExportReport) -> String {
    let mut out = String::new();
    #[allow(clippy::cast_precision_loss)]
    let mb_written = (report.bytes_written as f64) / 1_000_000.0;
    let _ = writeln!(
        out,
        "Exported {} track(s) across {} playlist(s) to '{}' in {} ms ({:.2} MB @ {:.1} MB/s)",
        report.total_tracks,
        report.exported_playlists,
        report.target_root.display(),
        report.total_elapsed_ms,
        mb_written,
        report.throughput_mb_per_sec,
    );
    let _ = writeln!(
        out,
        "  delta: {} audio copied, {} ANLZ written, {} artwork pairs written, {} orphans deleted, {} unchanged",
        report.audio_copied,
        report.anlz_written,
        report.artwork_written,
        report.files_deleted,
        report.unchanged_tracks,
    );
    let _ = writeln!(
        out,
        "  timings: manifest_diff={} ms, pdb_build={} ms, databases_written={}",
        report.diff_elapsed_ms, report.pdb_build_elapsed_ms, report.databases_written,
    );

    if let Some(rec) = &report.reconcile_summary {
        let _ = writeln!(
            out,
            "  reconciled existing export.pdb ({:?}): {} existing tracks ({} preserved), {} existing playlists",
            rec.policy, rec.existing_tracks, rec.preserved_tracks, rec.existing_playlists,
        );
    }

    for warning in &report.warnings {
        match warning {
            ExportWarning::PlaylistSplit {
                original_name,
                track_count,
                parts,
            } => {
                let _ = writeln!(
                    out,
                    "  warning: playlist '{original_name}' ({track_count} tracks) exceeded 1,000-track legacy PDB cap -> split into {} parts ({})",
                    parts.len(),
                    parts.join(", "),
                );
            }
            ExportWarning::ExistingPdbReconciled {
                existing_tracks,
                preserved_tracks,
                policy,
            } => {
                let _ = writeln!(
                    out,
                    "  warning: existing export.pdb without manifest reconciled via {policy:?} ({preserved_tracks}/{existing_tracks} existing tracks preserved)",
                );
            }
            ExportWarning::MissingAnlzCache {
                title,
                expected_dir,
                ..
            } => {
                let _ = writeln!(
                    out,
                    "  warning: missing local ANLZ cache for '{title}' at '{}'",
                    expected_dir.display(),
                );
            }
            ExportWarning::ArtworkDecodeFailed { track_id, detail } => {
                let _ = writeln!(
                    out,
                    "  warning: skipped unreadable artwork for track {track_id}: {detail}",
                );
            }
        }
    }

    out
}

fn build_export_progress_bar(quiet: bool) -> ProgressBar {
    if quiet {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new(1);
    if let Ok(style) = ProgressStyle::with_template(
        "[{elapsed_precise}] [{wide_bar:.green/blue}] {pos}/{len} {msg}",
    ) {
        pb.set_style(style.progress_chars("#>-"));
    }
    pb
}
