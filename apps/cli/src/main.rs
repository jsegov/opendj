//! Headless `opendj` CLI uniting `opendj-decode`, `opendj-analyzer`, `opendj-db`, and
//! `opendj-formats` for format inspection, `rekordbox.xml` import, single-pass audio analysis,
//! and multi-core throughput benchmarking.

mod analyze;
mod bench;
mod export;
mod inspect;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use opendj_analyzer::AnalyzerError;
use opendj_core::BeatAnalysisMode;
use opendj_db::{DbError, ImportSummary, LibraryDb};
use opendj_decode::DecodeError;
use opendj_export::{ExportError, PlaylistLimitPolicy};
use opendj_formats::FormatError;
use serde::Serialize;
use thiserror::Error;
use tracing_subscriber::EnvFilter;

use crate::analyze::{AnalyzeArgs, run_analyze};
use crate::bench::{BenchArgs, run_bench};
use crate::export::{ExportArgs, format_export_human, run_export};
use crate::inspect::{format_human, inspect_file};

/// Unified error type returned by `opendj` CLI subcommands.
#[derive(Debug, Error)]
pub enum CliError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("format error: {0}")]
    Format(#[from] FormatError),

    #[error("decode error: {0}")]
    Decode(#[from] DecodeError),

    #[error("analysis error: {0}")]
    Analyzer(#[from] AnalyzerError),

    #[error("database error: {0}")]
    Db(#[from] DbError),

    #[error("export error: {0}")]
    Export(#[from] ExportError),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("unsupported file: {0}")]
    UnsupportedFile(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

/// Beatgrid analysis mode CLI argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliBeatMode {
    Normal,
    Dynamic,
}

impl From<CliBeatMode> for BeatAnalysisMode {
    fn from(value: CliBeatMode) -> Self {
        match value {
            CliBeatMode::Normal => Self::Normal,
            CliBeatMode::Dynamic => Self::Dynamic,
        }
    }
}

/// Open-source DJ library manager, single-pass audio analyzer, and Pioneer format toolkit.
#[derive(Debug, Parser)]
#[command(name = "opendj", version, about)]
struct Cli {
    /// Path to the local `SQLite` library database (`opendj.db`).
    #[arg(long, global = true, default_value = "opendj.db")]
    db: PathBuf,

    /// Emit machine-readable JSON output to stdout.
    #[arg(long, global = true, default_value_t = false)]
    json: bool,

    /// Subcommand to execute.
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect an ANLZ (`.DAT`/`.EXT`/`.2EX`), `export.pdb`, `exportExt.pdb`, `*SETTING*.DAT`,
    /// `RBFLTR.DAT`, `djprofile.nxs`, or `rekordbox.xml` file.
    Inspect {
        /// Target Pioneer/rekordbox binary or XML file path.
        file: PathBuf,
    },

    /// Import a `rekordbox.xml` library into `opendj.db` in one batched transaction.
    ImportXml {
        /// Path to `rekordbox.xml`.
        xml: PathBuf,
    },

    /// Scan and analyze audio tracks in a single streaming pass, writing ANLZ cache & WAL DB.
    Analyze {
        /// Target audio folder or single audio file to analyze.
        path: PathBuf,

        /// Local ANLZ cache root directory (`<cache-dir>/<uuid[0..3]>/<uuid[3..]>/ANLZ0000.*`).
        #[arg(long, default_value = "anlz_cache")]
        cache_dir: PathBuf,

        /// Beatgrid analysis mode (`normal` constant BPM vs `dynamic` variable BPM).
        #[arg(long, value_enum, default_value_t = CliBeatMode::Normal)]
        mode: CliBeatMode,

        /// Optional FP16 ONNX beat/downbeat model path (falls back to offline DSP tracker when omitted).
        #[arg(long)]
        model: Option<PathBuf>,

        /// Bounded CPU worker thread count (`0` = auto-detect available parallelism).
        #[arg(long, default_value_t = 0)]
        workers: usize,

        /// Suppress interactive progress bars (automatically enabled with `--json`).
        #[arg(short, long, default_value_t = false)]
        quiet: bool,
    },

    /// Run a headless synthetic multi-core analysis + ANLZ + WAL DB throughput benchmark.
    Bench {
        /// Number of synthetic stereo tracks to analyze.
        #[arg(long, default_value_t = 16)]
        tracks: usize,

        /// Duration of each synthetic track in seconds.
        #[arg(long, default_value_t = 30.0)]
        duration_secs: f64,

        /// Bounded CPU worker thread count (`0` = auto-detect available parallelism).
        #[arg(long, default_value_t = 0)]
        workers: usize,

        /// Beatgrid analysis mode (`normal` or `dynamic`).
        #[arg(long, value_enum, default_value_t = CliBeatMode::Normal)]
        mode: CliBeatMode,
    },

    /// Export tracks, cues, waveforms, artwork, and playlists to a Pioneer CDJ/XDJ USB drive or directory.
    Export {
        /// Local ANLZ cache root directory (`<cache-dir>/<uuid[0..3]>/<uuid[3..]>/ANLZ0000.*`).
        #[arg(long, default_value = "anlz_cache")]
        cache_dir: PathBuf,

        /// Target USB mount point or output directory.
        #[arg(long)]
        target: PathBuf,

        /// Playlist or folder name to export (repeatable; omit to export the entire library).
        #[arg(long = "playlist")]
        playlists: Vec<String>,

        /// Automatically split playlists exceeding 1,000 tracks into "(Part N)" chunks (default).
        #[arg(long, default_value_t = false)]
        split_large_playlists: bool,

        /// Abort export instead of auto-splitting playlists exceeding 1,000 tracks.
        #[arg(
            long,
            default_value_t = false,
            conflicts_with = "split_large_playlists"
        )]
        block_large_playlists: bool,

        /// Replace an existing rekordbox `export.pdb` (clean sync) instead of safely merging.
        #[arg(long, default_value_t = false)]
        clean: bool,

        /// USB device name stored in `DJDBPROPERTY`.
        #[arg(long, default_value = "OPENDJ")]
        device_name: String,

        /// DJ profile username written to `PIONEER/djprofile.nxs`.
        #[arg(long, default_value = "OpenDJ")]
        dj_username: String,

        /// Parallel CPU prep worker count (`0` = auto, capped at `<= 8`).
        #[arg(long, default_value_t = 0)]
        workers: usize,

        /// Use high-speed USB 3.2 Gen 2 / SSD writer queue depth (`Q = 4`) instead of FAT32 `Q = 1`.
        #[arg(long, default_value_t = false)]
        ssd: bool,

        /// Suppress interactive progress bars (automatically enabled with `--json`).
        #[arg(short, long, default_value_t = false)]
        quiet: bool,
    },
}

#[derive(Debug, Serialize)]
struct ImportXmlReport {
    db_path: String,
    xml_path: String,
    summary: ImportSummary,
    elapsed_ms: u64,
}

fn write_stdout(text: &str) -> Result<(), CliError> {
    let mut out = std::io::stdout().lock();
    out.write_all(text.as_bytes())?;
    out.flush()?;
    Ok(())
}

fn write_json<T: Serialize>(value: &T) -> Result<(), CliError> {
    let mut serialized = serde_json::to_string_pretty(value)?;
    serialized.push('\n');
    write_stdout(&serialized)
}

fn run_import_xml(db_path: &Path, xml: &Path, json: bool) -> Result<(), CliError> {
    let started = Instant::now();
    let db = LibraryDb::open(db_path)?;
    let summary = db.import_rekordbox_xml(xml)?;
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

    let report = ImportXmlReport {
        db_path: db_path.display().to_string(),
        xml_path: xml.display().to_string(),
        summary,
        elapsed_ms,
    };
    if json {
        write_json(&report)
    } else {
        let text = format!(
            "Imported '{}' into '{}' in {} ms\n  tracks: {} new, {} updated\n  beatgrids: {}, cues: {}\n  playlists: {} folders, {} playlists, {} track links ({} skipped)\n",
            report.xml_path,
            report.db_path,
            report.elapsed_ms,
            summary.tracks_imported,
            summary.tracks_updated,
            summary.beat_grids_imported,
            summary.cues_imported,
            summary.folders_created,
            summary.playlists_created,
            summary.playlist_entries_linked,
            summary.skipped_playlist_refs,
        );
        write_stdout(&text)
    }
}

#[allow(clippy::too_many_lines)]
fn run(cli: Cli) -> Result<(), CliError> {
    match cli.command {
        Commands::Inspect { file } => {
            let report = inspect_file(&file)?;
            if cli.json {
                write_json(&report)?;
            } else {
                write_stdout(&format_human(&report))?;
            }
        }
        Commands::ImportXml { xml } => {
            run_import_xml(&cli.db, &xml, cli.json)?;
        }
        Commands::Analyze {
            path,
            cache_dir,
            mode,
            model,
            workers,
            quiet,
        } => {
            let summary = run_analyze(&AnalyzeArgs {
                db_path: cli.db,
                cache_dir,
                target: path,
                beat_mode: mode.into(),
                model_path: model,
                workers,
                quiet: quiet || cli.json,
            })?;
            if cli.json {
                write_json(&summary)?;
            } else {
                let mut text = format!(
                    "Analyzed {} track(s) in {} ms ({:.2} tracks/sec, workers={}, skipped={}, failed={}, db_batches={})\n",
                    summary.analyzed,
                    summary.elapsed_ms,
                    summary.tracks_per_sec,
                    summary.workers,
                    summary.skipped_unchanged,
                    summary.failed,
                    summary.db_batches_committed,
                );
                for err in &summary.errors {
                    text.push_str("  error: ");
                    text.push_str(err);
                    text.push('\n');
                }
                write_stdout(&text)?;
            }
        }
        Commands::Bench {
            tracks,
            duration_secs,
            workers,
            mode,
        } => {
            let report = run_bench(BenchArgs {
                tracks,
                duration_secs,
                workers,
                beat_mode: mode.into(),
            })?;
            if cli.json {
                write_json(&report)?;
            } else {
                let text = format!(
                    "OpenDJ Synthetic Benchmark ({} tracks x {:.1}s @ {} Hz, {} workers)\n  DSP wall:     {} ms\n  Persist wall: {} ms ({} ANLZ bytes, {} WAL batches)\n  Total wall:   {} ms ({:.2} ms/track, {:.2} tracks/sec, {:.1}x realtime)\n  10k-track est: {:.2} min\n",
                    report.tracks,
                    report.duration_secs,
                    report.sample_rate_hz,
                    report.workers,
                    report.dsp_elapsed_ms,
                    report.persist_elapsed_ms,
                    report.anlz_bytes_written,
                    report.db_batches_committed,
                    report.total_elapsed_ms,
                    report.ms_per_track,
                    report.tracks_per_sec,
                    report.realtime_factor,
                    report.projected_10k_minutes,
                );
                write_stdout(&text)?;
            }
        }
        Commands::Export {
            cache_dir,
            target,
            playlists,
            split_large_playlists: _,
            block_large_playlists,
            clean,
            device_name,
            dj_username,
            workers,
            ssd,
            quiet,
        } => {
            let args = ExportArgs {
                db_path: cli.db,
                cache_dir,
                target,
                playlists,
                limit_policy: if block_large_playlists {
                    PlaylistLimitPolicy::Block
                } else {
                    PlaylistLimitPolicy::AutoSplit
                },
                clean,
                device_name,
                dj_username,
                workers,
                ssd,
                quiet: quiet || cli.json,
            };
            handle_export_command(&args, cli.json)?;
        }
    }
    Ok(())
}

fn handle_export_command(args: &ExportArgs, json: bool) -> Result<(), CliError> {
    let report = run_export(args)?;
    if json {
        write_json(&report)
    } else {
        write_stdout(&format_export_human(&report))
    }
}

fn main() -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();

    let cli = Cli::parse();
    tracing::debug!(db = %cli.db.display(), json = cli.json, "invoking opendj CLI");

    if let Err(err) = run(cli) {
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::Cli;

    #[test]
    fn cli_definition_is_valid() {
        Cli::command().debug_assert();
    }
}
