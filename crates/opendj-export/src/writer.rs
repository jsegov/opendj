//! Directory-sorted, flash-adaptive sequential USB writer with 1× `statvfs()` pre-flight free-space
//! check, reusable 2–4 MiB sequential copy buffers, zero per-file `_fsync()`, and one final volume
//! durability sync.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{ExportError, Result};

static ATOMIC_TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

/// Queries available free bytes for unprivileged writes on the volume containing `path` using a
/// single `statvfs(2)` syscall on Unix (never called per-track).
///
/// Walks upward to the nearest existing ancestor directory so pre-flight checks succeed even when
/// `path` is a not-yet-created export directory. Returns `None` on non-Unix platforms.
#[must_use]
pub fn query_available_space(path: &Path) -> Option<u64> {
    #[cfg(unix)]
    {
        unix_statvfs_available_bytes(path)
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn unix_statvfs_available_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let existing = path.ancestors().find(|p| p.exists())?;
    let c_path = CString::new(existing.as_os_str().as_bytes()).ok()?;

    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::zeroed();
    // SAFETY: `c_path` is a valid NUL-terminated path string and `stat.as_mut_ptr()` points to
    // properly aligned, writable stack storage for `libc::statvfs`.
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), stat.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: `libc::statvfs` returned `0`, guaranteeing that `stat` was fully initialized by the OS.
    let stat = unsafe { stat.assume_init() };
    // `f_frsize` (or fallback `f_bsize` if `f_frsize == 0`) multiplied by `f_bavail`.
    #[allow(clippy::useless_conversion)]
    let block_size = if stat.f_frsize != 0 {
        u64::try_from(stat.f_frsize).unwrap_or(0)
    } else {
        u64::try_from(stat.f_bsize).unwrap_or(0)
    };
    #[allow(clippy::useless_conversion)]
    let avail_blocks = u64::from(stat.f_bavail);
    Some(avail_blocks.saturating_mul(block_size))
}

/// Converts a drive-relative Pioneer path (e.g. `"/Contents/Artist/Album/Track.mp3"`) into a
/// safe host filesystem path under `target_root`, rejecting any path-traversal (`..`) components.
///
/// # Errors
/// Returns [`ExportError::UnsafePath`] if `drive_rel` contains parent-directory (`..`) components
/// or is empty.
pub fn drive_rel_to_host_path(target_root: &Path, drive_rel: &str) -> Result<PathBuf> {
    let trimmed = drive_rel.trim_start_matches('/');
    if trimmed.is_empty() {
        return Err(ExportError::UnsafePath(drive_rel.to_owned()));
    }
    let rel = Path::new(trimmed);
    let mut out = target_root.to_path_buf();
    let mut pushed = false;
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                out.push(seg);
                pushed = true;
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ExportError::UnsafePath(drive_rel.to_owned()));
            }
        }
    }
    if !pushed {
        return Err(ExportError::UnsafePath(drive_rel.to_owned()));
    }
    Ok(out)
}

/// In-memory directory creation cache preventing redundant `stat`/`mkdir` syscalls when writing
/// thousands of directory-sorted files into shared folders.
#[derive(Debug, Default)]
pub struct DirCache {
    created: HashSet<PathBuf>,
}

impl DirCache {
    /// Creates a new empty [`DirCache`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            created: HashSet::with_capacity(256),
        }
    }

    /// Ensures the parent directory of `file_path` exists on disk, caching hits in memory.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if `create_dir_all` fails.
    pub fn ensure_parent(&mut self, file_path: &Path) -> io::Result<()> {
        if let Some(parent) = file_path.parent() {
            self.ensure_dir(parent)?;
        }
        Ok(())
    }

    /// Ensures `dir` exists on disk, skipping syscalls if already created in this export run.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if `create_dir_all` fails.
    pub fn ensure_dir(&mut self, dir: &Path) -> io::Result<()> {
        if self.created.contains(dir) {
            return Ok(());
        }
        fs::create_dir_all(dir)?;
        self.created.insert(dir.to_path_buf());
        Ok(())
    }
}

/// Copies `src` to `dst` using a caller-owned reusable 2–4 MiB sequential I/O buffer with
/// **zero** per-file `_fsync()` calls and zero per-file buffer allocations.
///
/// # Errors
/// Returns [`std::io::Error`] on read or write failure.
pub fn copy_file_sequential(src: &Path, dst: &Path, buf: &mut [u8]) -> io::Result<u64> {
    let mut reader = File::open(src)?;
    let mut writer = File::create(dst)?;
    let mut total = 0_u64;
    loop {
        let n = reader.read(buf)?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n])?;
        total = total.saturating_add(u64::try_from(n).unwrap_or(0));
    }
    Ok(total)
}

/// Writes an entire pre-built RAM buffer (`ANLZ`, artwork JPEG) in one contiguous `write_all`
/// call with **zero** per-file `_fsync()`.
///
/// # Errors
/// Returns [`std::io::Error`] if file creation or writing fails.
pub fn write_bytes_no_fsync(dst: &Path, bytes: &[u8]) -> io::Result<u64> {
    let mut file = File::create(dst)?;
    file.write_all(bytes)?;
    Ok(u64::try_from(bytes.len()).unwrap_or(u64::MAX))
}

/// Writes critical metadata/database files (`export.pdb`, `exportExt.pdb`, `*SETTING*.DAT`,
/// `opendsync.manifest`) using a same-directory temporary file + rename for crash atomicity,
/// falling back cleanly on filesystems that reject rename-over-existing.
///
/// # Errors
/// Returns [`std::io::Error`] on write or rename failure.
pub fn write_bytes_atomic(dst: &Path, bytes: &[u8]) -> io::Result<u64> {
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    // Use an ASCII 8.3-friendly temp filename so FAT32 volumes never choke on long/dot names.
    let tmp_name = format!("ODJ{:04X}.TMP", (pid as usize).wrapping_add(seq) & 0xFFFF);
    let tmp_path = dst.with_file_name(tmp_name);

    {
        let mut file = File::create(&tmp_path)?;
        file.write_all(bytes)?;
    }

    if let Err(first_err) = fs::rename(&tmp_path, dst) {
        // Some FAT32/FUSE drivers reject rename over an existing target without unlinking first.
        if dst.exists() {
            let _ = fs::remove_file(dst);
            if let Err(second_err) = fs::rename(&tmp_path, dst) {
                let _ = fs::remove_file(&tmp_path);
                return Err(second_err);
            }
        } else {
            let _ = fs::remove_file(&tmp_path);
            return Err(first_err);
        }
    }

    Ok(u64::try_from(bytes.len()).unwrap_or(u64::MAX))
}

/// Deletes orphaned drive-relative files (Phase A) and prunes newly empty leaf directories under
/// `/Contents/`, `/PIONEER/USBANLZ/`, and `/PIONEER/Artwork/`.
///
/// # Errors
/// Returns [`ExportError`] if a path fails traversal checks or an unexpected I/O error occurs.
pub fn delete_orphans_and_prune(target_root: &Path, rel_paths: &[String]) -> Result<usize> {
    let mut deleted = 0_usize;
    let mut dirs_to_prune: Vec<PathBuf> = Vec::new();

    for rel in rel_paths {
        let host = drive_rel_to_host_path(target_root, rel)?;
        match fs::remove_file(&host) {
            Ok(()) => {
                deleted += 1;
                if let Some(parent) = host.parent() {
                    dirs_to_prune.push(parent.to_path_buf());
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(ExportError::Io(err)),
        }
    }

    // Deduplicate and sort deepest paths first so parent dirs become empty cleanly.
    dirs_to_prune.sort_by_key(|a| std::cmp::Reverse(a.as_os_str().len()));
    dirs_to_prune.dedup();

    let protected = [
        target_root.to_path_buf(),
        target_root.join("Contents"),
        target_root.join("PIONEER"),
        target_root.join("PIONEER").join("USBANLZ"),
        target_root.join("PIONEER").join("Artwork"),
        target_root.join("PIONEER").join("rekordbox"),
    ];

    for dir in dirs_to_prune {
        let mut cur = dir;
        while cur.starts_with(target_root) && !protected.iter().any(|p| p == &cur) {
            if fs::remove_dir(&cur).is_ok()
                && let Some(parent) = cur.parent()
            {
                cur = parent.to_path_buf();
                continue;
            }
            break;
        }
    }

    Ok(deleted)
}

/// Executes **one final durability sync** at the end of Phase E (replacing tens of thousands of
/// per-file `_fsync()` calls).
///
/// Syncs the critical database/manifest files (`export.pdb`, `exportExt.pdb`, `opendsync.manifest`)
/// and issues a single volume/directory sync on Unix (`syncfs` on Linux; directory `fsync` on
/// macOS/BSD where supported by the target filesystem).
///
/// # Errors
/// Returns [`std::io::Error`] if opening or syncing a critical file fails.
pub fn final_volume_sync(target_root: &Path, critical_files: &[PathBuf]) -> io::Result<()> {
    for path in critical_files {
        if path.is_file() {
            let file = File::open(path)?;
            file.sync_all()?;
        }
    }

    #[cfg(target_os = "linux")]
    {
        linux_syncfs(target_root);
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    {
        for dir in [
            target_root.join("PIONEER").join("rekordbox"),
            target_root.join("PIONEER"),
            target_root.to_path_buf(),
        ] {
            if let Ok(handle) = File::open(&dir) {
                // Note: macOS `msdosfs` (FAT32) can return `EINVAL` for directory `fsync` even
                // though file-level `sync_all()` above already flushed data & directory entries.
                let _ = handle.sync_all();
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = target_root;
    }

    Ok(())
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn linux_syncfs(target_root: &Path) {
    use std::os::unix::io::AsRawFd;

    if let Ok(dir) = File::open(target_root) {
        let fd = dir.as_raw_fd();
        // SAFETY: `fd` is an open file descriptor owned by `dir` for the duration of this call;
        // `syncfs` flushes only the filesystem mounted at `target_root`.
        let _ = unsafe { libc::syncfs(fd) };
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn statvfs_reports_nonzero_space_on_unix() {
        let tmp = tempdir();
        assert!(tmp.is_ok());
        if let Ok(dir) = tmp {
            let avail = query_available_space(dir.path());
            #[cfg(unix)]
            assert!(avail.is_some_and(|b| b > 0));
            #[cfg(not(unix))]
            let _ = avail;

            // Also works for a nested not-yet-created path via ancestor walk.
            let nested = dir.path().join("does_not_exist").join("yet");
            let avail_nested = query_available_space(&nested);
            #[cfg(unix)]
            assert!(avail_nested.is_some_and(|b| b > 0));
            #[cfg(not(unix))]
            let _ = avail_nested;
        }
    }

    #[test]
    fn drive_rel_to_host_path_blocks_traversal() {
        let root = Path::new("/Volumes/OPENDJ");
        let ok = drive_rel_to_host_path(root, "/Contents/Artist/Album/Track.mp3");
        assert!(ok.is_ok());
        assert_eq!(
            ok.ok(),
            Some(PathBuf::from(
                "/Volumes/OPENDJ/Contents/Artist/Album/Track.mp3"
            ))
        );

        assert!(matches!(
            drive_rel_to_host_path(root, "/Contents/../../etc/passwd"),
            Err(ExportError::UnsafePath(_))
        ));
        assert!(matches!(
            drive_rel_to_host_path(root, ""),
            Err(ExportError::UnsafePath(_))
        ));
    }

    #[test]
    fn copy_atomic_and_orphan_pruning_work_cleanly() {
        let tmp = tempdir();
        assert!(tmp.is_ok());
        if let Ok(dir) = tmp {
            let src = dir.path().join("src.bin");
            let payload: Vec<u8> = (0_u32..131_072)
                .map(|i| u8::try_from(i % 251).unwrap_or(0))
                .collect();
            assert!(fs::write(&src, &payload).is_ok());

            let dst = dir
                .path()
                .join("Contents")
                .join("Artist")
                .join("Album")
                .join("track.mp3");
            let mut cache = DirCache::new();
            assert!(cache.ensure_parent(&dst).is_ok());

            let mut buf = vec![0_u8; 65_536];
            let copied = copy_file_sequential(&src, &dst, &mut buf);
            assert_eq!(copied.ok(), Some(payload.len() as u64));
            assert_eq!(fs::read(&dst).ok(), Some(payload.clone()));

            // Atomic overwrite + sync
            let db_file = dir
                .path()
                .join("PIONEER")
                .join("rekordbox")
                .join("export.pdb");
            assert!(cache.ensure_parent(&db_file).is_ok());
            assert_eq!(write_bytes_atomic(&db_file, b"v1").ok(), Some(2));
            assert_eq!(write_bytes_atomic(&db_file, b"version2").ok(), Some(8));
            assert_eq!(fs::read(&db_file).ok(), Some(b"version2".to_vec()));
            assert!(final_volume_sync(dir.path(), &[db_file]).is_ok());

            // Orphan deletion prunes empty Artist/Album dirs but keeps Contents/
            let deleted = delete_orphans_and_prune(
                dir.path(),
                &["/Contents/Artist/Album/track.mp3".to_owned()],
            );
            assert_eq!(deleted.ok(), Some(1));
            assert!(!dst.exists());
            assert!(!dir.path().join("Contents").join("Artist").exists());
            assert!(dir.path().join("Contents").exists());
        }
    }
}
