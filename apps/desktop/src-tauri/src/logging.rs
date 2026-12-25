//! Built-in rolling log file (`opendj.log`) teeing `tracing` output to both `stderr` and disk.
//!
//! On startup, if `<app_data_dir>/opendj.log` reaches [`MAX_LOG_FILE_BYTES`] (`10 MiB`), it is
//! atomically rotated to `opendj.log.1` so disk usage stays bounded at ~20 MiB while keeping full
//! diagnostic history accessible even when launched outside a terminal.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use tracing_subscriber::EnvFilter;
use tracing_subscriber::fmt::MakeWriter;

/// Primary log filename inside the application data directory.
pub const LOG_FILE_NAME: &str = "opendj.log";

/// Single rotated backup filename kept alongside [`LOG_FILE_NAME`].
pub const LOG_BACKUP_FILE_NAME: &str = "opendj.log.1";

/// Rotation threshold in bytes (`10 MiB`).
pub const MAX_LOG_FILE_BYTES: u64 = 10 * 1024 * 1024;

/// Ensures `data_dir` exists, rotates `opendj.log` to `opendj.log.1` if it meets or exceeds
/// `max_bytes`, and opens `opendj.log` for appending.
///
/// # Errors
/// Returns an [`io::Error`] if `data_dir` cannot be created or the log file cannot be opened.
pub fn prepare_log_file(data_dir: &Path, max_bytes: u64) -> io::Result<(PathBuf, File)> {
    fs::create_dir_all(data_dir)?;
    let log_path = data_dir.join(LOG_FILE_NAME);
    let backup_path = data_dir.join(LOG_BACKUP_FILE_NAME);

    if let Ok(meta) = fs::metadata(&log_path)
        && meta.len() >= max_bytes
    {
        let _ = fs::remove_file(&backup_path);
        let _ = fs::rename(&log_path, &backup_path);
    }

    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)?;

    Ok((log_path, file))
}

/// `tracing_subscriber` writer factory that tees every formatted event to both `stderr` and a
/// shared append-only file handle.
#[derive(Debug, Clone)]
pub struct TeeMakeWriter {
    file: Arc<Mutex<File>>,
}

impl TeeMakeWriter {
    /// Creates a new tee writer backed by `file`.
    #[must_use]
    pub fn new(file: File) -> Self {
        Self {
            file: Arc::new(Mutex::new(file)),
        }
    }
}

/// Per-event writer created by [`TeeMakeWriter`].
#[derive(Debug)]
pub struct TeeWriter {
    file: Arc<Mutex<File>>,
}

impl Write for TeeWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let _ = io::stderr().write_all(buf);
        if let Ok(mut guard) = self.file.lock() {
            let _ = guard.write_all(buf);
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        let _ = io::stderr().flush();
        if let Ok(mut guard) = self.file.lock() {
            let _ = guard.flush();
        }
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for TeeMakeWriter {
    type Writer = TeeWriter;

    fn make_writer(&'a self) -> Self::Writer {
        TeeWriter {
            file: Arc::clone(&self.file),
        }
    }
}

/// Initializes global `tracing` logging teeing to both `stderr` and `<data_dir>/opendj.log`.
///
/// Falls back cleanly to `stderr`-only logging if the log file cannot be opened. Returns the log
/// file path when file logging is active.
#[must_use]
pub fn init_desktop_logging(data_dir: &Path) -> Option<PathBuf> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    let log_path = if let Ok((log_path, file)) = prepare_log_file(data_dir, MAX_LOG_FILE_BYTES) {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_ansi(false)
            .with_writer(TeeMakeWriter::new(file))
            .try_init();
        Some(log_path)
    } else {
        let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
        None
    };

    #[cfg(feature = "otel")]
    {
        let otel_ready = opendj_ai::otel_exporter_layer_ready();
        tracing::debug!(
            otel_ready,
            "OpenDJ desktop built with opt-in OpenTelemetry OTLP exporter feature"
        );
    }

    log_path
}
