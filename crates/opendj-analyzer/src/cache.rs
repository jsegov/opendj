//! Atomic zero-`_fsync` local ANLZ cache persistence, triplet loading, and in-place MIR/beatgrid
//! section patching (ADR 0004).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use opendj_core::{AnalysisBundle, TrackId};
use opendj_formats::anlz::{
    AnlzFile, AnlzFileKind, AnlzMirPatch, ParsedAnlzTriplet, extract_triplet,
    patch_anlz_mir_sections,
};

use crate::Result;

/// Current local ANLZ cache format version written by `opendj-analyzer` (`2` includes `.EXT`
/// `PSSI` phrases and optional neural `.2EX` `PVDI`).
pub const LOCAL_ANLZ_VERSION: u32 = 2;

static TMP_FILE_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Filesystem paths written by [`write_anlz_cache`] for one analyzed track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnlzCachePaths {
    /// Sharded track ANLZ directory (`<cache_root>/<uuid[0..3]>/<uuid[3..]>`).
    pub dir: PathBuf,
    /// Path to `ANLZ0000.DAT`.
    pub dat: PathBuf,
    /// Path to `ANLZ0000.EXT`.
    pub ext: PathBuf,
    /// Path to `ANLZ0000.2EX`.
    pub ex2: PathBuf,
}

impl AnlzCachePaths {
    /// Constructs canonical `ANLZ0000.{DAT,EXT,2EX}` file paths under an existing `anlz_dir`.
    #[must_use]
    pub fn from_dir(dir: PathBuf) -> Self {
        let dat = dir.join("ANLZ0000.DAT");
        let ext = dir.join("ANLZ0000.EXT");
        let ex2 = dir.join("ANLZ0000.2EX");
        Self { dir, dat, ext, ex2 }
    }
}

/// Serializes complete `.DAT`, `.EXT`, and `.2EX` ANLZ containers in RAM via `opendj-formats`
/// and writes each file **once** atomically under
/// `<cache_root>/<uuid[0..3]>/<uuid[3..]>/ANLZ0000.{DAT,EXT,2EX}` with zero per-file `_fsync()`.
///
/// Writes unscrambled `PSSI` in `.EXT` (when `bundle.song_structure` is `Some`) and `PVDI` in
/// `.2EX` (only when `bundle.vocal_presence` is `Some`, never for `DspFallback`).
///
/// # Errors
/// Returns [`crate::AnalyzerError::Format`] if ANLZ serialization fails or
/// [`crate::AnalyzerError::Io`] on filesystem errors.
pub fn write_anlz_cache(
    cache_root: &Path,
    track_uuid: TrackId,
    bundle: &AnalysisBundle,
) -> Result<AnlzCachePaths> {
    let dat_bytes = AnlzFile::build_dat(bundle)?.to_bytes()?;
    let ext_bytes = AnlzFile::build_ext(bundle, false)?.to_bytes()?;
    let bands3_bytes = AnlzFile::build_ex2(bundle)?.to_bytes()?;

    let (prefix, rest) = track_uuid.local_anlz_shard();
    let dir = cache_root.join(prefix).join(rest);
    fs::create_dir_all(&dir)?;

    let paths = AnlzCachePaths::from_dir(dir);
    write_atomic_no_fsync(&paths.dat, &dat_bytes)?;
    write_atomic_no_fsync(&paths.ext, &ext_bytes)?;
    write_atomic_no_fsync(&paths.ex2, &bands3_bytes)?;

    Ok(paths)
}

/// Reads and extracts an existing local `ANLZ0000.{DAT,EXT,2EX}` triplet from `anlz_dir`.
///
/// # Errors
/// Returns [`crate::AnalyzerError::Io`] if `ANLZ0000.DAT` cannot be read or
/// [`crate::AnalyzerError::Format`] if parsing or validation fails.
pub fn read_anlz_cache_triplet(anlz_dir: &Path) -> Result<ParsedAnlzTriplet> {
    let paths = AnlzCachePaths::from_dir(anlz_dir.to_path_buf());
    let dat = AnlzFile::parse(&fs::read(&paths.dat)?)?;
    let ext = if paths.ext.exists() {
        Some(AnlzFile::parse(&fs::read(&paths.ext)?)?)
    } else {
        None
    };
    let ex2 = if paths.ex2.exists() {
        Some(AnlzFile::parse(&fs::read(&paths.ex2)?)?)
    } else {
        None
    };
    Ok(extract_triplet(&dat, ext.as_ref(), ex2.as_ref())?)
}

/// Safely patches `PQTZ` (`.DAT`), `PQT2`/`PSSI` (`.EXT`), and/or `PVDI` (`.2EX`) on disk inside
/// an existing local ANLZ cache directory while preserving all existing waveforms, cues, and
/// unknown sections byte-for-byte.
///
/// Files that do not exist in `anlz_dir` are skipped cleanly.
///
/// # Errors
/// Returns [`crate::AnalyzerError::Io`] or [`crate::AnalyzerError::Format`] if reading, patching,
/// or atomically replacing any targeted ANLZ file fails.
pub fn patch_anlz_cache_mir(anlz_dir: &Path, patch: &AnlzMirPatch<'_>) -> Result<()> {
    let paths = AnlzCachePaths::from_dir(anlz_dir.to_path_buf());

    if patch.beat_grid.is_some() && paths.dat.exists() {
        let raw = fs::read(&paths.dat)?;
        let patched = patch_anlz_mir_sections(&raw, AnlzFileKind::Dat, patch)?;
        write_atomic_no_fsync(&paths.dat, &patched)?;
    }
    if (patch.beat_grid.is_some() || patch.song_structure.is_some()) && paths.ext.exists() {
        let raw = fs::read(&paths.ext)?;
        let patched = patch_anlz_mir_sections(&raw, AnlzFileKind::Ext, patch)?;
        write_atomic_no_fsync(&paths.ext, &patched)?;
    }
    if patch.vocal_presence.is_some() && paths.ex2.exists() {
        let raw = fs::read(&paths.ex2)?;
        let patched = patch_anlz_mir_sections(&raw, AnlzFileKind::Ex2, patch)?;
        write_atomic_no_fsync(&paths.ex2, &patched)?;
    }

    Ok(())
}

/// Atomically writes `bytes` to `target` via a same-directory temporary file + `rename` with
/// **zero** per-file `_fsync()` (matching ADR 0004 zero write-amplification local persistence).
pub(crate) fn write_atomic_no_fsync(target: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ANLZ0000");
    let tmp_name = format!(".{file_name}.tmp.{pid}.{seq}");
    let tmp_path = target.with_file_name(tmp_name);

    {
        let mut file = fs::File::create(&tmp_path)?;
        file.write_all(bytes)?;
    }

    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}
