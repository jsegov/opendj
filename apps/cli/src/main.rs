//! Headless `opendj` CLI for library scanning, single-pass analysis, `rekordbox.xml` import,
//! and Pioneer USB export.
//!
//! Scaffold binary pre-wired for Phase 2 `db-cli-dev`.

#![allow(unused_crate_dependencies)]

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use indicatif::ProgressBar;
use opendj_analyzer::AnalysisConfig;
use opendj_db::LibraryDb;
use tracing_subscriber::EnvFilter;

/// Open-source DJ library manager, audio analyzer, and Pioneer USB exporter.
#[derive(Debug, Parser)]
#[command(name = "opendj", version, about)]
struct Cli {
    /// Path to the local `SQLite` library database (`opendj.db`).
    #[arg(long, default_value = "opendj.db")]
    db: PathBuf,

    /// Subcommand to execute.
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Scan a music folder and register audio files in `opendj.db`.
    Scan {
        /// Directory to scan recursively.
        path: PathBuf,
    },
    /// Analyze unanalyzed tracks (waveforms, beatgrid, key, loudness, phrases, vocals).
    Analyze {
        /// Optional path to a specific track or directory.
        path: Option<PathBuf>,
    },
    /// Import a `rekordbox.xml` library into `opendj.db`.
    ImportXml {
        /// Path to `rekordbox.xml`.
        xml: PathBuf,
    },
    /// Export playlists and analyzed tracks to a Pioneer-compatible USB drive directory.
    ExportUsb {
        /// Target mounted USB drive root path.
        target: PathBuf,
    },
}

fn main() -> ExitCode {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();

    let cli = Cli::parse();
    let cfg = AnalysisConfig::default();
    let progress = ProgressBar::hidden();
    tracing::info!(
        db = %cli.db.display(),
        command = ?cli.command,
        workers = cfg.effective_workers(),
        "opendj CLI scaffold invoked"
    );
    if let Err(err) = LibraryDb::open(&cli.db) {
        tracing::error!(%err, "failed to open library database");
        progress.finish_and_clear();
        return ExitCode::FAILURE;
    }
    progress.finish_and_clear();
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
