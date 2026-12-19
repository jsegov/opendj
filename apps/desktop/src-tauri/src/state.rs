//! Shared desktop backend state (`AppState`) unifying `LibraryDb`, local ANLZ cache, lock-free
//! dual-deck `opendj-audio` engine (with graceful headless fallback), `DeckLoader`, background
//! folder analysis tracking, and USB sync coordination.

use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

use opendj_audio::{
    AudioEngineHandle, AudioOutputConfig, AudioOutputStream, AudioRenderer, AutoCueMode, DeckId,
    DeckLoader, DeckTrackData, DeckTrackOptions, EngineConfig, TelemetryReader, create_engine,
};
use opendj_core::TrackId;
use opendj_db::LibraryDb;
use opendj_decode::DecodedTrackPcm;
use opendj_export::{ARTWORK_CACHE_DIR_NAME, cache_artwork_thumbnail};

use crate::error::{BackendError, Result};

/// Keeps a platform `cpal` [`AudioOutputStream`] alive on a dedicated owner thread so [`AppState`]
/// remains strictly `Send + Sync + 'static` across macOS, Linux, and Windows.
struct AudioOutputOwner {
    stop_tx: Option<mpsc::Sender<()>>,
    thread: Option<JoinHandle<()>>,
    device_name: String,
    sample_rate_hz: u32,
}

impl fmt::Debug for AudioOutputOwner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioOutputOwner")
            .field("device_name", &self.device_name)
            .field("sample_rate_hz", &self.sample_rate_hz)
            .finish_non_exhaustive()
    }
}

impl AudioOutputOwner {
    fn try_start() -> Option<(AudioEngineHandle, Self)> {
        let (ready_tx, ready_rx) =
            mpsc::sync_channel::<std::result::Result<(AudioEngineHandle, String, u32), String>>(1);
        let (stop_tx, stop_rx) = mpsc::channel::<()>();

        let thread = thread::Builder::new()
            .name("opendj-audio-host".to_owned())
            .spawn(move || {
                match AudioOutputStream::start_engine(
                    EngineConfig::default(),
                    &AudioOutputConfig::default(),
                ) {
                    Ok((handle, stream)) => {
                        let name = stream.device_name().to_owned();
                        let sr = stream.sample_rate_hz();
                        if ready_tx.send(Ok((handle, name, sr))).is_err() {
                            return;
                        }
                        // Park until `AppState` drops `stop_tx`.
                        let _ = stop_rx.recv();
                        drop(stream);
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err.to_string()));
                    }
                }
            })
            .ok()?;

        match ready_rx.recv() {
            Ok(Ok((handle, device_name, sample_rate_hz))) => Some((
                handle,
                Self {
                    stop_tx: Some(stop_tx),
                    thread: Some(thread),
                    device_name,
                    sample_rate_hz,
                },
            )),
            Ok(Err(err)) => {
                tracing::warn!(%err, "no live audio output device available; falling back to headless renderer");
                let _ = thread.join();
                None
            }
            Err(_) => {
                let _ = thread.join();
                None
            }
        }
    }
}

impl Drop for AudioOutputOwner {
    fn drop(&mut self) {
        drop(self.stop_tx.take());
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Snapshot of the track currently loaded onto Deck A or Deck B for zero-redecode live cue and
/// beatgrid synchronization.
#[derive(Debug, Clone)]
pub struct LoadedDeckEntry {
    /// SQLite row identifier (`tracks.id`).
    pub db_track_id: i64,
    /// Stable core track UUID.
    pub track_uuid: TrackId,
    /// Immutable track PCM + beatgrid + cue payload currently active on the deck.
    pub track_data: Arc<DeckTrackData>,
}

/// Coordination state for background folder scanning & analysis (`import_folder`).
#[derive(Debug)]
pub struct AnalysisCoordinator {
    /// `true` while a background folder analysis job is running.
    pub running: AtomicBool,
    /// Cooperative cancellation flag checked between track batches.
    pub cancel_requested: AtomicBool,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Default for AnalysisCoordinator {
    fn default() -> Self {
        Self {
            running: AtomicBool::new(false),
            cancel_requested: AtomicBool::new(false),
            worker: Mutex::new(None),
        }
    }
}

impl AnalysisCoordinator {
    /// Stores the latest background worker thread handle, joining any already-finished handle.
    pub fn set_worker(&self, handle: JoinHandle<()>) {
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(prev) = guard.take()
                && prev.is_finished()
            {
                let _ = prev.join();
            }
            *guard = Some(handle);
        }
    }

    /// Requests cancellation of any in-flight folder analysis job.
    pub fn request_cancel(&self) -> bool {
        if self.running.load(Ordering::Acquire) {
            self.cancel_requested.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Waits for any active background analysis worker thread to exit cleanly.
    pub fn join_worker(&self) {
        if let Ok(mut guard) = self.worker.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

/// Shared application state managed by Tauri (`app.manage(AppState)`).
pub struct AppState {
    db: Arc<LibraryDb>,
    data_dir: PathBuf,
    anlz_cache_dir: PathBuf,
    artwork_cache_dir: PathBuf,
    audio_handle: Arc<Mutex<AudioEngineHandle>>,
    telemetry_reader: TelemetryReader,
    deck_loader: Mutex<DeckLoader>,
    loaded_decks: Arc<Mutex<[Option<LoadedDeckEntry>; 2]>>,
    playhead_sub_gen: Arc<AtomicU64>,
    analysis: Arc<AnalysisCoordinator>,
    export_running: Arc<AtomicBool>,
    audio_output: Option<AudioOutputOwner>,
    headless_renderer: Option<Arc<Mutex<AudioRenderer>>>,
    headless_clock_ns: AtomicU64,
}

impl fmt::Debug for AppState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppState")
            .field("data_dir", &self.data_dir)
            .field("anlz_cache_dir", &self.anlz_cache_dir)
            .field("artwork_cache_dir", &self.artwork_cache_dir)
            .field("live_audio", &self.audio_output.is_some())
            .finish_non_exhaustive()
    }
}

impl Drop for AppState {
    fn drop(&mut self) {
        // Stop any active playhead streaming loop and background analysis worker cleanly.
        self.playhead_sub_gen.fetch_add(1, Ordering::AcqRel);
        self.analysis.request_cancel();
        self.analysis.join_worker();
    }
}

impl AppState {
    /// Initializes desktop backend state rooted at `data_dir` (`opendj.db` + `anlz_cache/`),
    /// attaching to the default host audio output device via `cpal` when available and gracefully
    /// degrading to a headless [`AudioRenderer`] when no audio hardware exists.
    ///
    /// # Errors
    /// Returns [`BackendError`] if creating directories, opening `opendj.db`, or initializing the
    /// audio engine / loader fails.
    pub fn new(data_dir: impl Into<PathBuf>) -> Result<Self> {
        Self::init(data_dir.into(), true)
    }

    /// Initializes deterministic headless backend state rooted at `data_dir` (no `cpal` audio
    /// device opened; tests can pump audio blocks deterministically via
    /// [`Self::render_headless_block`]).
    ///
    /// # Errors
    /// Returns [`BackendError`] if creating directories, opening `opendj.db`, or creating the
    /// audio engine / loader fails.
    pub fn new_headless(data_dir: impl Into<PathBuf>) -> Result<Self> {
        Self::init(data_dir.into(), false)
    }

    fn init(data_dir: PathBuf, try_live_audio: bool) -> Result<Self> {
        fs::create_dir_all(&data_dir)?;
        let anlz_cache_dir = data_dir.join("anlz_cache");
        fs::create_dir_all(&anlz_cache_dir)?;
        let artwork_cache_dir = data_dir.join(ARTWORK_CACHE_DIR_NAME);
        fs::create_dir_all(&artwork_cache_dir)?;

        let db_path = data_dir.join("opendj.db");
        let db = Arc::new(LibraryDb::open(&db_path)?);
        migrate_inline_artwork_if_needed(&db, &db_path, &artwork_cache_dir);
        let deck_loader = Mutex::new(DeckLoader::spawn()?);

        let (handle, audio_output, headless_renderer) = if try_live_audio {
            if let Some((h, owner)) = AudioOutputOwner::try_start() {
                tracing::info!(
                    device = %owner.device_name,
                    sample_rate_hz = owner.sample_rate_hz,
                    "audio output stream started"
                );
                (h, Some(owner), None)
            } else {
                let (h, renderer) = create_engine(EngineConfig::default())?;
                (h, None, Some(Arc::new(Mutex::new(renderer))))
            }
        } else {
            let (h, renderer) = create_engine(EngineConfig::default())?;
            (h, None, Some(Arc::new(Mutex::new(renderer))))
        };

        let telemetry_reader = handle.telemetry_reader();

        Ok(Self {
            db,
            data_dir,
            anlz_cache_dir,
            artwork_cache_dir,
            audio_handle: Arc::new(Mutex::new(handle)),
            telemetry_reader,
            deck_loader,
            loaded_decks: Arc::new(Mutex::new([None, None])),
            playhead_sub_gen: Arc::new(AtomicU64::new(0)),
            analysis: Arc::new(AnalysisCoordinator::default()),
            export_running: Arc::new(AtomicBool::new(false)),
            audio_output,
            headless_renderer,
            headless_clock_ns: AtomicU64::new(0),
        })
    }

    /// Returns a reference to the local `SQLite` 3 WAL library database.
    #[must_use]
    pub fn db(&self) -> &LibraryDb {
        &self.db
    }

    /// Returns an `Arc` clone of the local library database handle for background workers.
    #[must_use]
    pub fn db_arc(&self) -> Arc<LibraryDb> {
        Arc::clone(&self.db)
    }

    /// Returns the application data root directory.
    #[must_use]
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Returns the local ANLZ cache root directory (`<data_dir>/anlz_cache`).
    #[must_use]
    pub fn anlz_cache_dir(&self) -> &Path {
        &self.anlz_cache_dir
    }

    /// Returns the local external artwork thumbnail cache directory (`<data_dir>/artwork_cache`).
    #[must_use]
    pub fn artwork_cache_dir(&self) -> &Path {
        &self.artwork_cache_dir
    }

    /// Returns the wait-free-writer / lock-free-reader [`TelemetryReader`].
    #[must_use]
    pub fn telemetry_reader(&self) -> TelemetryReader {
        self.telemetry_reader.clone()
    }

    /// Executes a closure holding the shared background [`DeckLoader`].
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the loader mutex is poisoned, or the closure's error.
    pub fn with_deck_loader<T>(&self, f: impl FnOnce(&DeckLoader) -> Result<T>) -> Result<T> {
        let guard = self
            .deck_loader
            .lock()
            .map_err(|_| BackendError::Internal("deck loader mutex poisoned".to_owned()))?;
        f(&guard)
    }

    /// Returns the shared [`AnalysisCoordinator`].
    #[must_use]
    pub fn analysis(&self) -> &Arc<AnalysisCoordinator> {
        &self.analysis
    }

    /// Returns the export concurrency guard flag.
    #[must_use]
    pub fn export_running(&self) -> &Arc<AtomicBool> {
        &self.export_running
    }

    /// Returns the generation counter controlling active playhead telemetry stream subscriptions.
    #[must_use]
    pub fn playhead_sub_gen(&self) -> &Arc<AtomicU64> {
        &self.playhead_sub_gen
    }

    /// Returns `true` if a live `cpal` host audio output stream is active.
    #[must_use]
    pub const fn has_live_audio_output(&self) -> bool {
        self.audio_output.is_some()
    }

    /// Executes a closure holding the lock-free audio engine's control-thread handle.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the handle mutex is poisoned, or the closure's error.
    pub fn with_audio_handle<T>(
        &self,
        f: impl FnOnce(&mut AudioEngineHandle) -> Result<T>,
    ) -> Result<T> {
        let mut guard = self
            .audio_handle
            .lock()
            .map_err(|_| BackendError::Internal("audio engine handle mutex poisoned".to_owned()))?;
        f(&mut guard)
    }

    /// Records the loaded track snapshot for `deck`.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the loaded-deck cache mutex is poisoned.
    pub fn set_loaded_deck(&self, deck: DeckId, entry: Option<LoadedDeckEntry>) -> Result<()> {
        let mut guard = self
            .loaded_decks
            .lock()
            .map_err(|_| BackendError::Internal("loaded decks mutex poisoned".to_owned()))?;
        guard[deck.index()] = entry;
        Ok(())
    }

    /// Returns a cloned snapshot of the track currently loaded on `deck`, if any.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the loaded-deck cache mutex is poisoned.
    pub fn get_loaded_deck(&self, deck: DeckId) -> Result<Option<LoadedDeckEntry>> {
        let guard = self
            .loaded_decks
            .lock()
            .map_err(|_| BackendError::Internal("loaded decks mutex poisoned".to_owned()))?;
        Ok(guard[deck.index()].clone())
    }

    /// Hot-loads an already-decoded [`DecodedTrackPcm`] buffer onto `deck` for a track stored in
    /// `opendj.db` (useful for deterministic headless testing without external audio files).
    ///
    /// # Errors
    /// Returns [`BackendError::NotFound`] if `track_id` does not exist, or [`BackendError::Audio`]
    /// if the engine command queue is full.
    pub fn load_deck_with_pcm(
        &self,
        deck: DeckId,
        track_id: i64,
        pcm: Arc<DecodedTrackPcm>,
    ) -> Result<Arc<DeckTrackData>> {
        let detail = self
            .db
            .get_track_detail(track_id)?
            .ok_or_else(|| BackendError::NotFound(format!("track {track_id} not found")))?;

        let cues = detail.cues.into_iter().map(|c| c.cue).collect();
        let loudness = detail.track.loudness_info();
        let data = Arc::new(DeckTrackData::from_pcm(
            detail.track.metadata.id,
            pcm,
            DeckTrackOptions {
                beat_grid: detail.beat_grid,
                cues,
                loudness,
                original_bpm_x100: detail.track.metadata.bpm_x100,
                disable_quantize: detail.track.metadata.disable_quantize,
                auto_cue_mode: AutoCueMode::default(),
            },
        ));

        self.with_audio_handle(|handle| {
            handle.load_deck(deck, Arc::clone(&data))?;
            Ok(())
        })?;
        self.set_loaded_deck(
            deck,
            Some(LoadedDeckEntry {
                db_track_id: track_id,
                track_uuid: detail.track.metadata.id,
                track_data: Arc::clone(&data),
            }),
        )?;

        Ok(data)
    }

    /// Reloads cues and beatgrid from `opendj.db` for `track_id` and hot-swaps any deck currently
    /// playing `track_id` via `EngineCommand::UpdateTrackData` with zero PCM re-decoding.
    ///
    /// Returns the number of live decks updated (`0`, `1`, or `2`).
    ///
    /// # Errors
    /// Returns [`BackendError`] on DB query, mutex, or audio command queue failure.
    pub fn sync_loaded_decks_for_track(&self, track_id: i64) -> Result<usize> {
        let matching: Vec<(DeckId, LoadedDeckEntry)> = {
            let guard = self
                .loaded_decks
                .lock()
                .map_err(|_| BackendError::Internal("loaded decks mutex poisoned".to_owned()))?;
            [DeckId::A, DeckId::B]
                .into_iter()
                .filter_map(|deck| {
                    guard[deck.index()]
                        .as_ref()
                        .filter(|entry| entry.db_track_id == track_id)
                        .map(|entry| (deck, entry.clone()))
                })
                .collect()
        };

        if matching.is_empty() {
            return Ok(0);
        }

        let Some(detail) = self.db.get_track_detail(track_id)? else {
            return Ok(0);
        };

        let cues: Vec<_> = detail.cues.into_iter().map(|c| c.cue).collect();
        let loudness = detail.track.loudness_info();
        let mut updated = 0_usize;

        for (deck, prev) in matching {
            let refreshed = Arc::new(DeckTrackData::from_pcm(
                prev.track_uuid,
                Arc::clone(&prev.track_data.pcm),
                DeckTrackOptions {
                    beat_grid: detail.beat_grid.clone(),
                    cues: cues.clone(),
                    loudness,
                    original_bpm_x100: detail.track.metadata.bpm_x100,
                    disable_quantize: detail.track.metadata.disable_quantize,
                    auto_cue_mode: AutoCueMode::default(),
                },
            ));

            self.with_audio_handle(|handle| {
                handle.update_track_data(deck, Arc::clone(&refreshed))?;
                Ok(())
            })?;
            self.set_loaded_deck(
                deck,
                Some(LoadedDeckEntry {
                    db_track_id: track_id,
                    track_uuid: prev.track_uuid,
                    track_data: refreshed,
                }),
            )?;
            updated += 1;
        }

        Ok(updated)
    }

    /// Renders `frames` stereo samples on the headless fallback [`AudioRenderer`] and publishes
    /// updated lock-free telemetry (returns interleaved stereo `f32` samples).
    ///
    /// No-op returning an empty `Vec` when a live `cpal` audio stream owns the renderer.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the renderer mutex is poisoned.
    pub fn render_headless_block(&self, frames: usize) -> Result<Vec<f32>> {
        let Some(renderer) = &self.headless_renderer else {
            return Ok(Vec::new());
        };
        let mut guard = renderer
            .lock()
            .map_err(|_| BackendError::Internal("headless renderer mutex poisoned".to_owned()))?;
        let sr = u64::from(guard.output_sample_rate_hz().max(1));
        let delta_ns = (frames as u64).saturating_mul(1_000_000_000) / sr;
        let ts_ns = self
            .headless_clock_ns
            .fetch_add(delta_ns.max(1), Ordering::Relaxed)
            .saturating_add(delta_ns.max(1));
        let mut out = vec![0.0_f32; frames.saturating_mul(2)];
        guard.render_block_with_timestamp(&mut out, ts_ns);
        Ok(out)
    }
}

/// Validates and canonicalizes an existing host filesystem path supplied over IPC, rejecting
/// empty paths, NUL bytes, and parent-directory traversal (`..`).
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if the path is malformed, contains `..`, or cannot
/// be canonicalized.
pub fn validate_existing_path(raw: &str) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(BackendError::InvalidArgument(
            "path must not be empty or contain NUL bytes".to_owned(),
        ));
    }
    let path = Path::new(trimmed);
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(BackendError::InvalidArgument(format!(
            "path traversal ('..') is not allowed: '{trimmed}'"
        )));
    }
    fs::canonicalize(path).map_err(|err| {
        BackendError::InvalidArgument(format!("invalid path '{}': {err}", path.display()))
    })
}

/// Validates a target USB export directory path, rejecting empty paths, NUL bytes, `..` traversal,
/// and dangerous OS root/system locations (`/` or `/System`).
///
/// Allows creating a non-existent leaf subdirectory inside an existing canonical parent directory.
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if the path fails safety validation.
pub fn validate_export_target_path(raw: &str) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(BackendError::InvalidArgument(
            "export target path must not be empty".to_owned(),
        ));
    }
    let path = Path::new(trimmed);
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(BackendError::InvalidArgument(format!(
            "export target path must not contain '..': '{trimmed}'"
        )));
    }

    let resolved = if path.exists() {
        fs::canonicalize(path).map_err(|err| {
            BackendError::InvalidArgument(format!(
                "cannot canonicalize export target '{}': {err}",
                path.display()
            ))
        })?
    } else {
        let mut tail = Vec::new();
        let mut cursor = path;
        while !cursor.exists() {
            let Some(name) = cursor.file_name() else {
                return Err(BackendError::InvalidArgument(format!(
                    "export target '{}' has no existing ancestor directory",
                    path.display()
                )));
            };
            tail.push(name.to_os_string());
            let Some(parent) = cursor.parent() else {
                return Err(BackendError::InvalidArgument(format!(
                    "export target '{}' has no existing parent directory",
                    path.display()
                )));
            };
            cursor = parent;
        }
        let mut base = fs::canonicalize(cursor).map_err(|err| {
            BackendError::InvalidArgument(format!(
                "cannot canonicalize export ancestor '{}': {err}",
                cursor.display()
            ))
        })?;
        for seg in tail.into_iter().rev() {
            base.push(seg);
        }
        base
    };

    if resolved == Path::new("/") || resolved == Path::new("/System") {
        return Err(BackendError::InvalidArgument(format!(
            "refusing unsafe system export target '{}'",
            resolved.display()
        )));
    }
    Ok(resolved)
}

/// One-time automatic migration that moves any legacy inline `artwork.bytes` BLOBs out of
/// `opendj.db` into `artwork_cache/` as resized <=480px JPEGs, then runs `VACUUM` + WAL
/// checkpoint so existing bloated libraries shrink on next launch without re-analyzing tracks.
fn migrate_inline_artwork_if_needed(db: &LibraryDb, db_path: &Path, artwork_cache_dir: &Path) {
    let inline_rows = match db.list_inline_artwork() {
        Ok(rows) => rows,
        Err(err) => {
            tracing::warn!(%err, "failed to inspect inline artwork rows during startup");
            return;
        }
    };
    if inline_rows.is_empty() {
        return;
    }

    let db_size_before = fs::metadata(db_path).map_or(0, |m| m.len());
    let mut migrated = 0_usize;
    let mut raw_bytes_total = 0_u64;
    let mut cached_bytes_total = 0_u64;

    for row in inline_rows {
        let Some(raw_bytes) = row.bytes else {
            continue;
        };
        raw_bytes_total =
            raw_bytes_total.saturating_add(u64::try_from(raw_bytes.len()).unwrap_or(0));

        match cache_artwork_thumbnail(artwork_cache_dir, &row.hash, &raw_bytes, &row.mime_type) {
            Ok(cached) => {
                let local_path = cached.local_path.to_string_lossy().into_owned();
                match db.externalize_artwork(
                    row.id,
                    local_path,
                    cached.mime_type,
                    cached.width,
                    cached.height,
                ) {
                    Ok(_) => {
                        migrated = migrated.saturating_add(1);
                        cached_bytes_total = cached_bytes_total.saturating_add(cached.file_bytes);
                    }
                    Err(err) => {
                        tracing::warn!(
                            %err,
                            artwork_id = row.id,
                            hash = %row.hash,
                            "failed to update artwork row after caching thumbnail"
                        );
                    }
                }
            }
            Err(err) => {
                tracing::warn!(
                    %err,
                    artwork_id = row.id,
                    hash = %row.hash,
                    "failed to externalize inline artwork blob"
                );
            }
        }
    }

    if migrated > 0 {
        if let Err(err) = db.vacuum() {
            tracing::warn!(%err, "VACUUM failed after externalizing inline artwork");
        }
        let db_size_after = fs::metadata(db_path).map_or(0, |m| m.len());
        tracing::info!(
            migrated,
            raw_bytes_total,
            cached_bytes_total,
            db_size_before,
            db_size_after,
            "externalized legacy inline artwork blobs to artwork_cache and compacted opendj.db"
        );
    }
}
