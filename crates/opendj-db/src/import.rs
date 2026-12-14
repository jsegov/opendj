//! `rekordbox.xml` batch importer and O(1) incremental recursive audio folder scanner.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use opendj_core::TrackFileFormat;
use opendj_formats::xml::parse_rekordbox_xml_bytes;

use crate::types::{FolderScanResult, ImportSummary, ScannedFile};
use crate::{DbError, LibraryDb, Result};

/// Supported audio file extensions discovered by [`scan_audio_folder`].
pub const SUPPORTED_AUDIO_EXTENSIONS: &[&str] =
    &["mp3", "flac", "wav", "aif", "aiff", "m4a", "ogg", "opus"];

/// Input source accepted by [`import_rekordbox_xml`]: either raw XML bytes or a file path.
#[derive(Debug, Clone, Copy)]
pub enum XmlInput<'a> {
    /// Raw UTF-8 `rekordbox.xml` bytes.
    Bytes(&'a [u8]),
    /// Path to a `rekordbox.xml` file on disk.
    Path(&'a Path),
}

impl<'a> From<&'a [u8]> for XmlInput<'a> {
    fn from(bytes: &'a [u8]) -> Self {
        Self::Bytes(bytes)
    }
}

impl<'a> From<&'a Vec<u8>> for XmlInput<'a> {
    fn from(bytes: &'a Vec<u8>) -> Self {
        Self::Bytes(bytes.as_slice())
    }
}

impl<'a> From<&'a Path> for XmlInput<'a> {
    fn from(path: &'a Path) -> Self {
        Self::Path(path)
    }
}

impl<'a> From<&'a PathBuf> for XmlInput<'a> {
    fn from(path: &'a PathBuf) -> Self {
        Self::Path(path.as_path())
    }
}

/// Parses a `rekordbox.xml` file or byte buffer via [`opendj_formats::xml`] and persists all
/// tracks, `<TEMPO>` beatgrids, `<POSITION_MARK>` hot/memory cues & loops, colors, comments,
/// and recursive folder/playlist trees in ONE fast batched `SQLite` transaction.
///
/// # Errors
/// Returns [`DbError::Io`] if reading a file path fails, [`DbError::Format`] if XML parsing
/// fails, or [`DbError::Sqlite`] if the batched import transaction fails.
pub fn import_rekordbox_xml<'a>(
    db: &LibraryDb,
    source: impl Into<XmlInput<'a>>,
) -> Result<ImportSummary> {
    match source.into() {
        XmlInput::Bytes(bytes) => import_rekordbox_xml_bytes(db, bytes),
        XmlInput::Path(path) => import_rekordbox_xml_file(db, path),
    }
}

/// Parses raw `rekordbox.xml` bytes and imports the collection and playlist tree in ONE transaction.
///
/// # Errors
/// Returns [`DbError::Format`] or [`DbError::Sqlite`] if parsing or persistence fails.
pub fn import_rekordbox_xml_bytes(db: &LibraryDb, bytes: &[u8]) -> Result<ImportSummary> {
    let doc = parse_rekordbox_xml_bytes(bytes)?;
    tracing::info!(
        tracks = doc.tracks.len(),
        root_playlists = doc.root_playlists().len(),
        "importing parsed rekordbox.xml into SQLite WAL database"
    );
    db.writer().import_rekordbox_doc(doc)
}

/// Parses a `rekordbox.xml` UTF-8 string slice and imports it in ONE transaction.
///
/// # Errors
/// Returns [`DbError::Format`] or [`DbError::Sqlite`] if parsing or persistence fails.
pub fn import_rekordbox_xml_str(db: &LibraryDb, xml: &str) -> Result<ImportSummary> {
    import_rekordbox_xml_bytes(db, xml.as_bytes())
}

/// Reads a `rekordbox.xml` file from disk and imports it in ONE transaction.
///
/// # Errors
/// Returns [`DbError::Io`], [`DbError::Format`], or [`DbError::Sqlite`] on failure.
pub fn import_rekordbox_xml_file(db: &LibraryDb, path: impl AsRef<Path>) -> Result<ImportSummary> {
    let bytes = fs::read(path.as_ref())?;
    import_rekordbox_xml_bytes(db, &bytes)
}

/// Maps a file path's extension to [`TrackFileFormat`] across all supported audio extensions
/// (`mp3`, `flac`, `wav`, `aif`, `aiff`, `m4a`, `ogg`, `opus`, case-insensitive).
#[must_use]
pub fn detect_audio_format(path: &Path) -> Option<TrackFileFormat> {
    let ext = path.extension()?.to_str()?;
    if ext.eq_ignore_ascii_case("opus") {
        return Some(TrackFileFormat::Ogg);
    }
    if ext.eq_ignore_ascii_case("mp4") || ext.eq_ignore_ascii_case("fla") {
        // Keep strictly within the supported scanner extension set.
        return None;
    }
    TrackFileFormat::from_extension(ext)
}

/// Recursively discovers supported audio files (`mp3`, `flac`, `wav`, `aif`, `aiff`, `m4a`, `ogg`,
/// `opus`) under `dir` and diffs `(file_path, file_size, mtime_ns)` in O(1) against `opendj.db`
/// so unchanged tracks are never re-analyzed.
///
/// # Errors
/// Returns [`DbError::Io`] or [`DbError::InvalidArgument`] if `dir` cannot be read or is not a
/// directory, or [`DbError::Sqlite`] if loading the DB stat map fails.
pub fn scan_audio_folder(db: &LibraryDb, dir: impl AsRef<Path>) -> Result<FolderScanResult> {
    let root = dir.as_ref();
    let root_meta = fs::metadata(root)?;
    if !root_meta.is_dir() {
        return Err(DbError::InvalidArgument(format!(
            "scan target '{}' is not a directory",
            root.display()
        )));
    }

    let existing = db.file_stats_map()?;
    let mut result = FolderScanResult::default();
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];

    while let Some(current_dir) = stack.pop() {
        let entries = fs::read_dir(&current_dir)?;
        for entry_res in entries {
            let entry = entry_res?;
            let path = entry.path();
            let file_type = entry.file_type()?;

            if file_type.is_dir() {
                stack.push(path);
                continue;
            }

            // Skip directory symlinks to avoid cycles, while allowing symlinks to regular files.
            let is_regular = if file_type.is_file() {
                true
            } else if file_type.is_symlink() {
                fs::metadata(&path).is_ok_and(|m| m.is_file())
            } else {
                false
            };
            if !is_regular {
                continue;
            }

            // Ignore macOS AppleDouble resource fork sidecars (e.g. `._track.mp3`).
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.starts_with("._"))
            {
                result.ignored_count += 1;
                continue;
            }

            let Some(format) = detect_audio_format(&path) else {
                result.ignored_count += 1;
                continue;
            };

            let meta = fs::metadata(&path)?;
            let file_size = meta.len();
            let mtime_ns = metadata_mtime_ns(&meta);
            let file_path = path.to_string_lossy().into_owned();

            match existing.get(&file_path) {
                None => result.new_files.push(ScannedFile {
                    path,
                    file_path,
                    format,
                    file_size,
                    mtime_ns,
                }),
                Some(stat) if stat.file_size == file_size && stat.mtime_ns == mtime_ns => {
                    result.unchanged_count += 1;
                }
                Some(_) => result.modified_files.push(ScannedFile {
                    path,
                    file_path,
                    format,
                    file_size,
                    mtime_ns,
                }),
            }
        }
    }

    result
        .new_files
        .sort_by(|a, b| a.file_path.cmp(&b.file_path));
    result
        .modified_files
        .sort_by(|a, b| a.file_path.cmp(&b.file_path));

    Ok(result)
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
