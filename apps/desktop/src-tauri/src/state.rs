//! Shared desktop backend state (`AppState`) unifying `LibraryDb`, local ANLZ cache, lock-free
//! dual-deck `opendj-audio` engine (with graceful headless fallback), `DeckLoader`, background
//! folder analysis tracking, and USB sync coordination.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, mpsc};
use std::thread::{self, JoinHandle};

use opendj_ai::{
    AiRuntimeConfig, EnvFileSecretStore, InMemorySecretStore, KeychainSecretStore,
    LayeredSecretStore, LlmBackend, SecretRedactor, SecretStore,
};
use opendj_analyzer::{
    AnalysisConfig, CLAP_MANIFEST_FILENAME, CLAP_MODEL_ID, ClapModelManifest, DspBeatTracker,
    DspVocalFallback, FourOnTheFloorSegmenter, VerifiedClapModelPaths,
    analyze_decoder_for_mir_backfill,
};
use opendj_audio::{
    AudioEngineHandle, AudioOutputConfig, AudioOutputStream, AudioRenderer, AutoCueMode,
    AutomationGroupId, DeckId, DeckLoader, DeckTrackData, DeckTrackOptions, EngineConfig,
    EngineTelemetrySnapshot, TelemetryReader, UNDO_STACK_CAPACITY, UndoPlayheadMode,
    VOICE_DUCK_GROUP_ID, create_engine,
};
use opendj_core::{CURRENT_MIR_VERSION, EmbeddingScope, TrackId};
use opendj_db::{
    AudioBackfillPayload, LibraryDb, MirBackfillSummary, MultiScopeEmbeddingIndex, TrackRecord,
    backfill_library_mir_with, bootstrap_library_mir_from_anlz,
};
use opendj_decode::{DecodeOptions, DecodedTrackPcm, FfmpegDecoder};
use opendj_export::{ARTWORK_CACHE_DIR_NAME, cache_artwork_thumbnail};
use opendj_planner::{HardwareTargetProfile, PendingSetProposal, SemanticScorer, TrackBakePreview};
use opendj_voice::{DEFAULT_AUX_MONITOR_CAPACITY_FRAMES, DEFAULT_LOOPBACK_CAPACITY_FRAMES};
use tokio_util::sync::CancellationToken;

use crate::dto::{
    AuditionSessionDto, AuditionStateEvent, AuditionStatusDto, AutomationCurveSegmentDto,
    CurveVisualStateDto, DeckAutomationParamDto, DeckIdDto, EmbeddingStatusDto, ModeCompatDto,
    TransitionLintDto, TransitionRecipeDto, usize_to_u32,
};
use crate::error::{BackendError, Result};
use crate::voice::VoiceCoordinator;

/// Maximum UI metadata entries retained in `AppState.automation_undo_stack` (matches
/// `opendj-audio`'s 32-slot RT inline undo ring 1:1).
pub const AUTOMATION_UNDO_UI_CAP: usize = UNDO_STACK_CAPACITY;

/// Non-secret AI provider runtime settings filename stored in `<data_dir>/ai_settings.json`.
///
/// Raw API keys are strictly forbidden in this file and live solely in [`SecretStore`].
pub const AI_SETTINGS_FILE_NAME: &str = "ai_settings.json";

/// Maximum pending CDJ cue-bake previews retained in memory for `confirm_bake_cues`.
const MAX_PENDING_BAKE_PREVIEWS: usize = 8;

/// Maximum pending Set IDE agent proposals retained in memory for `apply_set_proposal`.
const MAX_PENDING_SET_PROPOSALS: usize = 16;

/// Maximum pending `AuditionStateEvent` messages buffered for telemetry stream delivery.
const MAX_PENDING_AUDITION_EVENTS: usize = 64;

/// Canonical desktop [`EngineConfig`] enabling Phase-3 AEC3 loopback (`16_384` frames) and
/// spoken aux monitor bus (`192_000` frames = `4.0 s @ 48 kHz`) for both live and headless builds.
#[must_use]
pub fn desktop_engine_config() -> EngineConfig {
    EngineConfig {
        loopback_capacity_frames: DEFAULT_LOOPBACK_CAPACITY_FRAMES,
        aux_monitor_capacity_frames: DEFAULT_AUX_MONITOR_CAPACITY_FRAMES,
        ..EngineConfig::default()
    }
}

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
                    desktop_engine_config(),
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

/// Pre-audition deck snapshots preserved on first Audition Blend entry so `[Exit & Restore]`
/// returns both decks without audio re-decoding alongside RT Bookmark slot `0`.
#[derive(Debug, Clone, Default)]
pub struct PreAuditionDeckSnapshot {
    /// Track previously loaded on Deck A (`None` if Deck A was unloaded).
    pub deck_a: Option<LoadedDeckEntry>,
    /// Track previously loaded on Deck B (`None` if Deck B was unloaded).
    pub deck_b: Option<LoadedDeckEntry>,
}

/// Active Phase-1 Audition Blend sandbox session stored inside [`AppState`].
#[derive(Debug, Clone)]
pub struct AuditionSessionState {
    /// Unique session UUID string.
    pub session_id: String,
    /// Active automation group ID (`0` while staged before firing).
    pub automation_group_id: AutomationGroupId,
    /// Current lifecycle status.
    pub status: AuditionStatusDto,
    /// Outgoing Track A row ID (`tracks.id`).
    pub track_a_id: i64,
    /// Incoming Track B row ID (`tracks.id`).
    pub track_b_id: i64,
    /// Pre-roll length in 4/4 bars before `mix_out_bar_a`.
    pub pre_roll_bars: u16,
    /// Built-in style profile identifier.
    pub style_profile_id: String,
    /// Deck A staged pre-roll PCM frame.
    pub deck_a_pre_roll_frame: u64,
    /// Deck A exact mix-out trigger PCM frame.
    pub deck_a_mix_out_frame: u64,
    /// Deck B exact mix-in cue PCM frame.
    pub deck_b_mix_in_frame: u64,
    /// Active transition recipe.
    pub recipe: TransitionRecipeDto,
    /// Key Lock ON compatibility summary.
    pub compat_key_lock_on: ModeCompatDto,
    /// Key Lock OFF compatibility summary.
    pub compat_key_lock_off: ModeCompatDto,
    /// Resolved sample-accurate Deck A automation curve segments.
    pub curves_a: Vec<AutomationCurveSegmentDto>,
    /// Resolved sample-accurate Deck B automation curve segments.
    pub curves_b: Vec<AutomationCurveSegmentDto>,
    /// Lint diagnostics for the active recipe.
    pub diagnostics: Vec<TransitionLintDto>,
    /// Pre-audition Deck A/B tracks restored when exiting with `restore_decks = true`.
    pub pre_audition_decks: PreAuditionDeckSnapshot,
}

impl AuditionSessionState {
    /// Converts this internal session state into the wire [`AuditionSessionDto`].
    #[must_use]
    pub fn to_dto(&self) -> AuditionSessionDto {
        AuditionSessionDto {
            session_id: self.session_id.clone(),
            automation_group_id: self.automation_group_id,
            status: self.status,
            track_a_id: self.track_a_id,
            track_b_id: self.track_b_id,
            pre_roll_bars: self.pre_roll_bars,
            style_profile_id: self.style_profile_id.clone(),
            deck_a_pre_roll_frame: self.deck_a_pre_roll_frame,
            deck_a_mix_out_frame: self.deck_a_mix_out_frame,
            deck_b_mix_in_frame: self.deck_b_mix_in_frame,
            recipe: self.recipe.clone(),
            compat_key_lock_on: self.compat_key_lock_on.clone(),
            compat_key_lock_off: self.compat_key_lock_off.clone(),
            curves_a: self.curves_a.clone(),
            curves_b: self.curves_b.clone(),
            diagnostics: self.diagnostics.clone(),
            can_restore_previous: true,
        }
    }
}

/// UI-side undo metadata entry paired 1:1 with `opendj-audio`'s 32-slot RT undo ring.
///
/// DSP/transport state lives solely on the RT audio thread (single source of truth).
#[derive(Debug, Clone)]
pub struct AutomationUndoUiEntry {
    /// Automation group ID pushed to the RT undo ring.
    pub group_id: AutomationGroupId,
    /// Human-readable label returned to the UI on `Cmd+Z`.
    pub label: String,
    /// Audition session snapshot active immediately prior to firing `group_id`.
    pub prev_audition_session: Option<AuditionSessionState>,
    /// Playhead restoration policy forwarded to `UndoLastAutomationGroup`.
    pub playhead_mode: UndoPlayheadMode,
}

/// Cached CDJ cue-bake preview awaiting user confirmation via `confirm_bake_cues`.
#[derive(Debug, Clone)]
pub struct PendingBakePreview {
    /// Unique preview token.
    pub preview_id: String,
    /// Hardware profile evaluated during preview.
    pub hardware_profile: HardwareTargetProfile,
    /// Ordered `(track_id, TrackBakePreview)` pairs matching `preview_bake_cues`.
    pub tracks: Vec<(i64, TrackBakePreview)>,
}

/// Cached Set IDE agent proposal awaiting Accept All or per-op cherry-pick via
/// `apply_set_proposal`.
#[derive(Debug, Clone)]
pub struct StoredPendingProposal {
    /// Owning `set_plans.id` when bound to a persisted set plan.
    pub plan_id: Option<String>,
    /// Revision number the proposal's net RFC 6902 diff was computed against.
    pub base_revision: u32,
    /// Validated `opendj-planner` proposal payload containing forward & inverse RFC 6902 patches.
    pub proposal: PendingSetProposal,
}

/// Live [`SemanticScorer`] reading directly from [`AppState`]'s shared
/// `Arc<RwLock<MultiScopeEmbeddingIndex>>` with zero full-matrix cloning.
#[derive(Debug, Clone)]
pub struct SharedEmbeddingScorer {
    index: Arc<RwLock<MultiScopeEmbeddingIndex>>,
}

impl SharedEmbeddingScorer {
    /// Wraps `index` as a pluggable [`SemanticScorer`].
    #[must_use]
    pub const fn new(index: Arc<RwLock<MultiScopeEmbeddingIndex>>) -> Self {
        Self { index }
    }
}

impl SemanticScorer for SharedEmbeddingScorer {
    fn track_similarity(&self, a: TrackId, b: TrackId) -> Option<f32> {
        let guard = self.index.read().ok()?;
        guard
            .cross_scope_similarity_by_uuid(a, EmbeddingScope::Track, b, EmbeddingScope::Track)
            .map(|cos| cos.clamp(0.0, 1.0))
    }

    fn outro_to_intro_similarity(&self, from: TrackId, to: TrackId) -> Option<f32> {
        let guard = self.index.read().ok()?;
        guard
            .cross_scope_similarity_by_uuid(from, EmbeddingScope::Outro, to, EmbeddingScope::Intro)
            .map(|cos| cos.clamp(0.0, 1.0))
    }

    fn query_similarity(&self, _query_key: &str, _track: TrackId) -> Option<f32> {
        None
    }
}

/// Background Stage-2 `LAION-CLAP` embedding coordinator managing model manifest checks,
/// crate-prioritized extraction status, cooperative cancellation, and worker thread lifecycle.
#[derive(Debug)]
pub struct EmbeddingCoordinator {
    models_dir: PathBuf,
    running: AtomicBool,
    cancel_requested: AtomicBool,
    priority_playlist_id: Mutex<Option<i64>>,
    last_error: Mutex<Option<String>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl EmbeddingCoordinator {
    /// Creates an idle [`EmbeddingCoordinator`] inspecting weights under `models_dir`.
    #[must_use]
    pub fn new(models_dir: PathBuf) -> Self {
        Self {
            models_dir,
            running: AtomicBool::new(false),
            cancel_requested: AtomicBool::new(false),
            priority_playlist_id: Mutex::new(None),
            last_error: Mutex::new(None),
            worker: Mutex::new(None),
        }
    }

    /// Returns the local CLAP models root directory (`<data_dir>/models`).
    #[must_use]
    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// Verifies `<models_dir>/manifest.json` and all listed ONNX model artifacts.
    ///
    /// Returns `Ok(Some(paths))` when weights are installed and verified, or `Ok(None)` cleanly
    /// when no manifest or weights exist on disk.
    ///
    /// # Errors
    /// Returns a diagnostic string if `manifest.json` exists on disk but fails schema validation
    /// or SHA-256 verification.
    pub fn verify_installed_models(
        &self,
    ) -> std::result::Result<Option<VerifiedClapModelPaths>, String> {
        let manifest_path = self.models_dir.join(CLAP_MANIFEST_FILENAME);
        if !manifest_path.is_file() {
            return Ok(None);
        }
        let manifest = ClapModelManifest::load_from_file(&manifest_path)
            .map_err(|err| format!("invalid CLAP manifest: {err}"))?;
        match manifest.verify_directory(&self.models_dir) {
            Ok(paths) => Ok(Some(paths)),
            Err(opendj_analyzer::ClapError::ModelsNotInstalled { .. }) => Ok(None),
            Err(err) => Err(err.to_string()),
        }
    }

    /// Returns `true` while background Stage-2 CLAP extraction is running.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// Attempts to acquire the exclusive running flag for a new background embedding job.
    #[must_use]
    pub fn try_start(&self) -> bool {
        if self
            .running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.cancel_requested.store(false, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Marks the active background embedding job as finished.
    pub fn finish(&self) {
        self.running.store(false, Ordering::Release);
    }

    /// Returns `true` if cooperative cancellation has been requested.
    #[must_use]
    pub fn is_cancel_requested(&self) -> bool {
        self.cancel_requested.load(Ordering::Acquire)
    }

    /// Updates the currently prioritized playlist ID.
    pub fn set_priority_playlist_id(&self, playlist_id: Option<i64>) {
        if let Ok(mut guard) = self.priority_playlist_id.lock() {
            *guard = playlist_id;
        }
    }

    /// Updates the last recorded error message (or clears it when `None`).
    pub fn set_last_error(&self, err: Option<String>) {
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = err;
        }
    }

    /// Stores the latest background embedding worker thread handle, joining any completed prior one.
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

    /// Builds a live [`EmbeddingStatusDto`] snapshot against `db` and `embedding_index`.
    ///
    /// # Errors
    /// Returns [`BackendError::Db`] if counting library tracks fails.
    pub fn status(
        &self,
        db: &LibraryDb,
        embedding_index: &RwLock<MultiScopeEmbeddingIndex>,
    ) -> Result<EmbeddingStatusDto> {
        let total_tracks = u32::try_from(db.count_tracks()?).unwrap_or(u32::MAX);
        let embedded_tracks = embedding_index
            .read()
            .ok()
            .and_then(|idx| {
                idx.scope(EmbeddingScope::Track)
                    .map(|s| usize_to_u32(s.len()))
            })
            .unwrap_or(0);
        let (models_installed, verify_err) = match self.verify_installed_models() {
            Ok(Some(_)) => (true, None),
            Ok(None) => (false, None),
            Err(err) => (false, Some(err)),
        };
        let priority_playlist_id = self.priority_playlist_id.lock().ok().and_then(|g| *g);
        let last_error = self
            .last_error
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .or(verify_err);

        Ok(EmbeddingStatusDto {
            model_id: CLAP_MODEL_ID.to_owned(),
            models_installed,
            embedded_tracks,
            total_tracks,
            running: self.is_running(),
            priority_playlist_id,
            last_error,
        })
    }

    /// Signals cooperative cancellation and joins any active background CLAP worker cleanly.
    pub fn cancel_and_join(&self) {
        self.cancel_requested.store(true, Ordering::Release);
        if let Ok(mut guard) = self.worker.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

/// Lightweight background coordinator for startup MIR bootstrap & audio-pass backfill.
#[derive(Debug, Default)]
pub struct MirBackfillCoordinator {
    cancel_requested: AtomicBool,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl MirBackfillCoordinator {
    fn set_worker(&self, handle: JoinHandle<()>) {
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(prev) = guard.take()
                && prev.is_finished()
            {
                let _ = prev.join();
            }
            *guard = Some(handle);
        }
    }

    /// Signals cooperative cancellation and waits for the background MIR backfill thread to exit.
    pub fn cancel_and_join(&self) {
        self.cancel_requested.store(true, Ordering::Release);
        if let Ok(mut guard) = self.worker.lock()
            && let Some(handle) = guard.take()
        {
            let _ = handle.join();
        }
    }
}

/// Cloneable, zero-cycle bundle of shared `Arc` desktop backend handles used identically by
/// `AppState` IPC commands and `DesktopVoiceHostBridge` (guaranteeing zero duplicated DSP or
/// planner logic and zero `Arc` reference cycles).
#[derive(Clone)]
pub(crate) struct DesktopCoreHandles {
    pub(crate) db: Arc<LibraryDb>,
    pub(crate) anlz_cache_dir: PathBuf,
    pub(crate) audio_handle: Arc<Mutex<AudioEngineHandle>>,
    pub(crate) telemetry_reader: TelemetryReader,
    pub(crate) loaded_decks: Arc<Mutex<[Option<LoadedDeckEntry>; 2]>>,
    pub(crate) embedding_index: Arc<RwLock<MultiScopeEmbeddingIndex>>,
    pub(crate) audition: Arc<Mutex<Option<AuditionSessionState>>>,
    pub(crate) automation_undo_stack: Arc<Mutex<VecDeque<AutomationUndoUiEntry>>>,
    pub(crate) next_automation_group: Arc<AtomicU32>,
    pub(crate) pending_audition_events: Arc<Mutex<VecDeque<AuditionStateEvent>>>,
    pub(crate) pending_bake_previews: Arc<Mutex<VecDeque<PendingBakePreview>>>,
}

impl fmt::Debug for DesktopCoreHandles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DesktopCoreHandles")
            .field("anlz_cache_dir", &self.anlz_cache_dir)
            .finish_non_exhaustive()
    }
}

impl DesktopCoreHandles {
    #[must_use]
    pub(crate) fn db(&self) -> &LibraryDb {
        &self.db
    }

    #[must_use]
    pub(crate) fn telemetry_reader(&self) -> TelemetryReader {
        self.telemetry_reader.clone()
    }

    #[must_use]
    pub(crate) fn semantic_scorer(&self) -> Arc<dyn SemanticScorer> {
        Arc::new(SharedEmbeddingScorer::new(Arc::clone(
            &self.embedding_index,
        )))
    }

    #[must_use]
    pub(crate) fn allocate_automation_group_id(&self) -> AutomationGroupId {
        loop {
            let id = self.next_automation_group.fetch_add(1, Ordering::AcqRel);
            if id != 0 && id != VOICE_DUCK_GROUP_ID {
                return id;
            }
        }
    }

    pub(crate) fn get_audition_session(&self) -> Result<Option<AuditionSessionState>> {
        let guard = self
            .audition
            .lock()
            .map_err(|_| BackendError::Internal("audition session mutex poisoned".to_owned()))?;
        Ok(guard.clone())
    }

    pub(crate) fn set_audition_session(&self, session: Option<AuditionSessionState>) -> Result<()> {
        let mut guard = self
            .audition
            .lock()
            .map_err(|_| BackendError::Internal("audition session mutex poisoned".to_owned()))?;
        *guard = session;
        Ok(())
    }

    pub(crate) fn take_audition_session(&self) -> Result<Option<AuditionSessionState>> {
        let mut guard = self
            .audition
            .lock()
            .map_err(|_| BackendError::Internal("audition session mutex poisoned".to_owned()))?;
        Ok(guard.take())
    }

    pub(crate) fn push_automation_undo_entry(&self, entry: AutomationUndoUiEntry) -> Result<usize> {
        let mut guard = self.automation_undo_stack.lock().map_err(|_| {
            BackendError::Internal("automation undo stack mutex poisoned".to_owned())
        })?;
        if guard.len() >= AUTOMATION_UNDO_UI_CAP {
            let _ = guard.pop_front();
        }
        guard.push_back(entry);
        Ok(guard.len())
    }

    pub(crate) fn pop_automation_undo_entry(
        &self,
    ) -> Result<(Option<AutomationUndoUiEntry>, usize)> {
        let mut guard = self.automation_undo_stack.lock().map_err(|_| {
            BackendError::Internal("automation undo stack mutex poisoned".to_owned())
        })?;
        let popped = guard.pop_back();
        Ok((popped, guard.len()))
    }

    pub(crate) fn push_audition_event(&self, event: AuditionStateEvent) {
        if let Ok(mut guard) = self.pending_audition_events.lock() {
            if guard.len() >= MAX_PENDING_AUDITION_EVENTS {
                let _ = guard.pop_front();
            }
            guard.push_back(event);
        }
    }

    pub(crate) fn store_bake_preview(&self, preview: PendingBakePreview) -> Result<()> {
        let mut guard = self
            .pending_bake_previews
            .lock()
            .map_err(|_| BackendError::Internal("bake preview cache mutex poisoned".to_owned()))?;
        if guard.len() >= MAX_PENDING_BAKE_PREVIEWS {
            let _ = guard.pop_front();
        }
        guard.push_back(preview);
        Ok(())
    }

    pub(crate) fn get_bake_preview(&self, preview_id: &str) -> Result<Option<PendingBakePreview>> {
        let guard = self
            .pending_bake_previews
            .lock()
            .map_err(|_| BackendError::Internal("bake preview cache mutex poisoned".to_owned()))?;
        Ok(guard.iter().find(|p| p.preview_id == preview_id).cloned())
    }

    pub(crate) fn remove_bake_preview(&self, preview_id: &str) {
        if let Ok(mut guard) = self.pending_bake_previews.lock() {
            guard.retain(|p| p.preview_id != preview_id);
        }
    }

    #[must_use]
    pub(crate) fn resolve_track_anlz_dir(&self, track: &TrackRecord) -> PathBuf {
        let (prefix, rest) = track.metadata.id.local_anlz_shard();
        let default_dir = self.anlz_cache_dir.join(prefix).join(rest);
        track
            .anlz_dir
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .filter(|p| {
                p.join("ANLZ0000.DAT").is_file()
                    || p.join("ANLZ0000.EXT").is_file()
                    || p.join("ANLZ0000.2EX").is_file()
            })
            .unwrap_or(default_dir)
    }

    pub(crate) fn with_audio_handle<T>(
        &self,
        f: impl FnOnce(&mut AudioEngineHandle) -> Result<T>,
    ) -> Result<T> {
        let mut guard = self
            .audio_handle
            .lock()
            .map_err(|_| BackendError::Internal("audio engine handle mutex poisoned".to_owned()))?;
        f(&mut guard)
    }

    pub(crate) fn set_loaded_deck(
        &self,
        deck: DeckId,
        entry: Option<LoadedDeckEntry>,
    ) -> Result<()> {
        let mut guard = self
            .loaded_decks
            .lock()
            .map_err(|_| BackendError::Internal("loaded decks mutex poisoned".to_owned()))?;
        guard[deck.index()] = entry;
        Ok(())
    }

    pub(crate) fn get_loaded_deck(&self, deck: DeckId) -> Result<Option<LoadedDeckEntry>> {
        let guard = self
            .loaded_decks
            .lock()
            .map_err(|_| BackendError::Internal("loaded decks mutex poisoned".to_owned()))?;
        Ok(guard[deck.index()].clone())
    }

    pub(crate) fn sync_loaded_decks_for_track(&self, track_id: i64) -> Result<usize> {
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
    mir_backfill: Arc<MirBackfillCoordinator>,
    embedding_index: Arc<RwLock<MultiScopeEmbeddingIndex>>,
    embedding: Arc<EmbeddingCoordinator>,
    ai_config: Arc<RwLock<AiRuntimeConfig>>,
    secret_store: Arc<dyn SecretStore>,
    secret_redactor: SecretRedactor,
    pending_proposals: Mutex<VecDeque<StoredPendingProposal>>,
    active_agent_cancels: Mutex<HashMap<String, CancellationToken>>,
    mock_llm_backend: RwLock<Option<Arc<dyn LlmBackend>>>,
    export_running: Arc<AtomicBool>,
    audition: Arc<Mutex<Option<AuditionSessionState>>>,
    automation_undo_stack: Arc<Mutex<VecDeque<AutomationUndoUiEntry>>>,
    next_automation_group: Arc<AtomicU32>,
    pending_audition_events: Arc<Mutex<VecDeque<AuditionStateEvent>>>,
    pending_bake_previews: Arc<Mutex<VecDeque<PendingBakePreview>>>,
    voice: Arc<VoiceCoordinator>,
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
        // Stop any active playhead streaming loop, voice session, AI turns, embedding backfill,
        // MIR backfill, and background folder analysis cleanly.
        self.playhead_sub_gen.fetch_add(1, Ordering::AcqRel);
        self.voice.cancel_active_on_drop();
        let _ = self.cancel_agent_turns(None);
        self.embedding.cancel_and_join();
        self.mir_backfill.cancel_and_join();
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

    #[allow(clippy::too_many_lines)]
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

        let (mut handle, audio_output, headless_renderer) = if try_live_audio {
            if let Some((h, owner)) = AudioOutputOwner::try_start() {
                tracing::info!(
                    device = %owner.device_name,
                    sample_rate_hz = owner.sample_rate_hz,
                    "audio output stream started"
                );
                (h, Some(owner), None)
            } else {
                let (h, renderer) = create_engine(desktop_engine_config())?;
                (h, None, Some(Arc::new(Mutex::new(renderer))))
            }
        } else {
            let (h, renderer) = create_engine(desktop_engine_config())?;
            (h, None, Some(Arc::new(Mutex::new(renderer))))
        };

        let engine_cfg = handle.config();
        let loopback_reader = handle.take_loopback_reader();
        let aux_monitor_writer = handle.take_aux_monitor_writer();

        let telemetry_reader = handle.telemetry_reader();
        let mir_backfill = Arc::new(MirBackfillCoordinator::default());

        // Hydrate Stage-2 multi-scope CLAP vector index from SQLite into RAM (`<50 ms` for 50k).
        let hydrated_index = match MultiScopeEmbeddingIndex::hydrate_all_from_db(&db, CLAP_MODEL_ID)
        {
            Ok(idx) => idx,
            Err(err) => {
                tracing::warn!(%err, "failed to hydrate Stage-2 CLAP embedding index at startup; starting empty");
                MultiScopeEmbeddingIndex::new(CLAP_MODEL_ID)
            }
        };
        let embedding_index = Arc::new(RwLock::new(hydrated_index));
        let embedding = Arc::new(EmbeddingCoordinator::new(data_dir.join("models")));

        // Load non-secret AI runtime preferences (`ai_settings.json`, zero raw API keys).
        let loaded_ai_config = load_ai_settings_file(&data_dir);
        let voice = Arc::new(VoiceCoordinator::new(
            loopback_reader,
            aux_monitor_writer,
            engine_cfg.loopback_capacity_frames,
            engine_cfg.aux_monitor_capacity_frames,
            loaded_ai_config.voice_model.clone(),
        ));
        let ai_config = Arc::new(RwLock::new(loaded_ai_config));

        // Desktop app checks process env & `.env` files first (`EnvFileSecretStore`) and falls
        // back to OS Keychain (`KeychainSecretStore`) so local `.env` keys work without macOS
        // Keychain ACL prompts on unsigned dev builds. Headless tests use isolated
        // `InMemorySecretStore` so tests never read user credentials or Keychain.
        let secret_store: Arc<dyn SecretStore> = if try_live_audio {
            let env_store = Arc::new(EnvFileSecretStore::for_app_data_dir(&data_dir));
            match KeychainSecretStore::new_system() {
                Ok(keychain) => Arc::new(LayeredSecretStore::new(env_store, Arc::new(keychain))),
                Err(err) => {
                    tracing::warn!(%err, "system Keychain store unavailable; using .env secret store");
                    env_store
                }
            }
        } else {
            Arc::new(InMemorySecretStore::new())
        };
        let secret_redactor = SecretRedactor::new();

        let state = Self {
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
            mir_backfill,
            embedding_index,
            embedding,
            ai_config,
            secret_store,
            secret_redactor,
            pending_proposals: Mutex::new(VecDeque::with_capacity(MAX_PENDING_SET_PROPOSALS)),
            active_agent_cancels: Mutex::new(HashMap::new()),
            mock_llm_backend: RwLock::new(None),
            export_running: Arc::new(AtomicBool::new(false)),
            audition: Arc::new(Mutex::new(None)),
            automation_undo_stack: Arc::new(Mutex::new(VecDeque::with_capacity(
                AUTOMATION_UNDO_UI_CAP,
            ))),
            next_automation_group: Arc::new(AtomicU32::new(1)),
            pending_audition_events: Arc::new(Mutex::new(VecDeque::new())),
            pending_bake_previews: Arc::new(Mutex::new(VecDeque::with_capacity(
                MAX_PENDING_BAKE_PREVIEWS,
            ))),
            voice,
            audio_output,
            headless_renderer,
            headless_clock_ns: AtomicU64::new(0),
        };

        // Keep desktop startup instant (<50 ms): spawn lightweight async MIR bootstrap/backfill
        // only in live desktop launches (headless tests invoke `run_startup_mir_backfill_once`
        // deterministically).
        if try_live_audio {
            state.spawn_startup_mir_backfill();
        }

        Ok(state)
    }

    /// Returns the shared Phase-3 set-prep [`VoiceCoordinator`].
    #[must_use]
    pub fn voice(&self) -> &Arc<VoiceCoordinator> {
        &self.voice
    }

    /// Returns the active [`EngineConfig`] of the underlying real-time audio engine.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the audio handle mutex is poisoned.
    pub fn audio_engine_config(&self) -> Result<EngineConfig> {
        self.with_audio_handle(|h| Ok(h.config()))
    }

    /// Clones a non-cyclic [`DesktopCoreHandles`] bundle sharing `AppState`'s DB, audio handle,
    /// loaded decks, CLAP embedding index, audition session, undo stack, and bake preview cache.
    #[must_use]
    pub(crate) fn core_handles(&self) -> DesktopCoreHandles {
        DesktopCoreHandles {
            db: Arc::clone(&self.db),
            anlz_cache_dir: self.anlz_cache_dir.clone(),
            audio_handle: Arc::clone(&self.audio_handle),
            telemetry_reader: self.telemetry_reader.clone(),
            loaded_decks: Arc::clone(&self.loaded_decks),
            embedding_index: Arc::clone(&self.embedding_index),
            audition: Arc::clone(&self.audition),
            automation_undo_stack: Arc::clone(&self.automation_undo_stack),
            next_automation_group: Arc::clone(&self.next_automation_group),
            pending_audition_events: Arc::clone(&self.pending_audition_events),
            pending_bake_previews: Arc::clone(&self.pending_bake_previews),
        }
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

    /// Returns the shared in-RAM Stage-2 `LAION-CLAP` multi-scope embedding index.
    #[must_use]
    pub fn embedding_index(&self) -> &Arc<RwLock<MultiScopeEmbeddingIndex>> {
        &self.embedding_index
    }

    /// Re-hydrates [`Self::embedding_index`] from `opendj.db` and returns the indexed track count.
    ///
    /// # Errors
    /// Returns [`BackendError::Db`] on SQLite failure or [`BackendError::Internal`] if the lock
    /// is poisoned.
    pub fn refresh_embedding_index(&self) -> Result<usize> {
        let hydrated = MultiScopeEmbeddingIndex::hydrate_all_from_db(&self.db, CLAP_MODEL_ID)?;
        let count = hydrated
            .scope(EmbeddingScope::Track)
            .map_or(0, opendj_db::EmbeddingIndex::len);
        let mut guard = self
            .embedding_index
            .write()
            .map_err(|_| BackendError::Internal("embedding index lock poisoned".to_owned()))?;
        *guard = hydrated;
        Ok(count)
    }

    /// Returns `true` if `track_id` currently has a `Track`-scope Stage-2 CLAP embedding indexed.
    #[must_use]
    pub fn has_clap_embedding_for_track(&self, track_id: i64) -> bool {
        self.embedding_index
            .read()
            .ok()
            .and_then(|idx| {
                idx.scope(EmbeddingScope::Track)
                    .map(|s| s.vector_for_track(track_id).is_some())
            })
            .unwrap_or(false)
    }

    /// Constructs a live [`SharedEmbeddingScorer`] backed by [`Self::embedding_index`].
    #[must_use]
    pub fn semantic_scorer(&self) -> Arc<dyn SemanticScorer> {
        Arc::new(SharedEmbeddingScorer::new(Arc::clone(
            &self.embedding_index,
        )))
    }

    /// Returns the shared Stage-2 CLAP [`EmbeddingCoordinator`].
    #[must_use]
    pub fn embedding_coordinator(&self) -> &Arc<EmbeddingCoordinator> {
        &self.embedding
    }

    /// Returns the current non-secret [`AiRuntimeConfig`] snapshot.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the AI config lock is poisoned.
    pub fn ai_config(&self) -> Result<AiRuntimeConfig> {
        let guard = self
            .ai_config
            .read()
            .map_err(|_| BackendError::Internal("AI config lock poisoned".to_owned()))?;
        Ok(guard.clone())
    }

    /// Validates, updates, and persists non-secret [`AiRuntimeConfig`] to
    /// `<data_dir>/ai_settings.json` (zero raw API keys are ever stored in this file).
    ///
    /// # Errors
    /// Returns [`BackendError::Ai`] if validation fails, [`BackendError::Io`] on disk write error,
    /// or [`BackendError::Internal`] if the config lock is poisoned.
    pub fn save_ai_config(&self, config: AiRuntimeConfig) -> Result<()> {
        config.validate()?;
        save_ai_settings_file(&self.data_dir, &config)?;
        let mut guard = self
            .ai_config
            .write()
            .map_err(|_| BackendError::Internal("AI config lock poisoned".to_owned()))?;
        *guard = config;
        Ok(())
    }

    /// Returns a reference to the OS Keychain (or headless in-memory) [`SecretStore`].
    #[must_use]
    pub fn secret_store(&self) -> &dyn SecretStore {
        self.secret_store.as_ref()
    }

    /// Returns a cloned `Arc` handle to the active [`SecretStore`].
    #[must_use]
    pub fn secret_store_arc(&self) -> Arc<dyn SecretStore> {
        Arc::clone(&self.secret_store)
    }

    /// Returns a cloned handle to the shared defense-in-depth [`SecretRedactor`].
    #[must_use]
    pub fn secret_redactor(&self) -> SecretRedactor {
        self.secret_redactor.clone()
    }

    /// Installs an optional deterministic [`LlmBackend`] override (for zero-network headless tests).
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the mock backend lock is poisoned.
    pub fn set_mock_llm_backend(&self, backend: Option<Arc<dyn LlmBackend>>) -> Result<()> {
        let mut guard = self
            .mock_llm_backend
            .write()
            .map_err(|_| BackendError::Internal("mock LLM backend lock poisoned".to_owned()))?;
        *guard = backend;
        Ok(())
    }

    /// Returns the currently installed mock [`LlmBackend`] override, if any.
    #[must_use]
    pub fn get_mock_llm_backend(&self) -> Option<Arc<dyn LlmBackend>> {
        self.mock_llm_backend
            .read()
            .ok()
            .and_then(|guard| guard.clone())
    }

    /// Stores a pending reviewable Set IDE agent proposal for `apply_set_proposal`.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the proposal cache mutex is poisoned.
    pub fn store_pending_proposal(&self, stored: StoredPendingProposal) -> Result<()> {
        let mut guard = self
            .pending_proposals
            .lock()
            .map_err(|_| BackendError::Internal("pending proposals mutex poisoned".to_owned()))?;
        let pid = stored.proposal.proposal_id;
        guard.retain(|entry| entry.proposal.proposal_id != pid);
        if guard.len() >= MAX_PENDING_SET_PROPOSALS {
            let _ = guard.pop_front();
        }
        guard.push_back(stored);
        Ok(())
    }

    /// Looks up a pending Set IDE proposal by `proposal_id` string without removing it.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the proposal cache mutex is poisoned.
    pub fn get_pending_proposal(&self, proposal_id: &str) -> Result<Option<StoredPendingProposal>> {
        let guard = self
            .pending_proposals
            .lock()
            .map_err(|_| BackendError::Internal("pending proposals mutex poisoned".to_owned()))?;
        Ok(guard
            .iter()
            .find(|entry| entry.proposal.proposal_id.to_string() == proposal_id)
            .cloned())
    }

    /// Removes a committed or discarded Set IDE proposal by `proposal_id` string.
    pub fn remove_pending_proposal(&self, proposal_id: &str) {
        if let Ok(mut guard) = self.pending_proposals.lock() {
            guard.retain(|entry| entry.proposal.proposal_id.to_string() != proposal_id);
        }
    }

    /// Removes all cached Set IDE proposals associated with `plan_id`.
    pub fn remove_pending_proposals_for_plan(&self, plan_id: &str) {
        if let Ok(mut guard) = self.pending_proposals.lock() {
            guard.retain(|entry| entry.plan_id.as_deref() != Some(plan_id));
        }
    }

    /// Registers a cooperative [`CancellationToken`] for an in-flight Set IDE agent turn.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the cancel-token map mutex is poisoned.
    pub fn register_agent_cancel(&self, turn_id: String, token: CancellationToken) -> Result<()> {
        let mut guard = self
            .active_agent_cancels
            .lock()
            .map_err(|_| BackendError::Internal("agent cancels mutex poisoned".to_owned()))?;
        guard.insert(turn_id, token);
        Ok(())
    }

    /// Unregisters a completed/cancelled Set IDE agent turn token.
    pub fn unregister_agent_cancel(&self, turn_id: &str) {
        if let Ok(mut guard) = self.active_agent_cancels.lock() {
            let _ = guard.remove(turn_id);
        }
    }

    /// Cancels either a specific `turn_id` or all currently running Set IDE turns (`None`),
    /// returning `true` if at least one active turn token was cancelled.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the cancel-token map mutex is poisoned.
    pub fn cancel_agent_turns(&self, turn_id: Option<&str>) -> Result<bool> {
        let mut guard = self
            .active_agent_cancels
            .lock()
            .map_err(|_| BackendError::Internal("agent cancels mutex poisoned".to_owned()))?;
        if let Some(id) = turn_id.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(tok) = guard.get(id) {
                tok.cancel();
                Ok(true)
            } else {
                Ok(false)
            }
        } else {
            let had_any = !guard.is_empty();
            for tok in guard.values() {
                tok.cancel();
            }
            guard.clear();
            Ok(had_any)
        }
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

    /// Returns a cloned handle to the shared Phase-1 Audition session mutex for telemetry watchers.
    #[must_use]
    pub fn audition_arc(&self) -> Arc<Mutex<Option<AuditionSessionState>>> {
        Arc::clone(&self.audition)
    }

    /// Returns a cloned handle to the pending [`AuditionStateEvent`] queue for telemetry watchers.
    #[must_use]
    pub fn pending_audition_events_arc(&self) -> Arc<Mutex<VecDeque<AuditionStateEvent>>> {
        Arc::clone(&self.pending_audition_events)
    }

    /// Allocates the next non-zero [`AutomationGroupId`] (`1..=u32::MAX - 1`), skipping `0` and
    /// [`VOICE_DUCK_GROUP_ID`] cleanly on wraparound.
    #[must_use]
    pub fn allocate_automation_group_id(&self) -> AutomationGroupId {
        loop {
            let id = self.next_automation_group.fetch_add(1, Ordering::AcqRel);
            if id != 0 && id != VOICE_DUCK_GROUP_ID {
                return id;
            }
        }
    }

    /// Returns a clone of the current Phase-1 Audition session, if active.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the audition mutex is poisoned.
    pub fn get_audition_session(&self) -> Result<Option<AuditionSessionState>> {
        let guard = self
            .audition
            .lock()
            .map_err(|_| BackendError::Internal("audition session mutex poisoned".to_owned()))?;
        Ok(guard.clone())
    }

    /// Replaces the active Phase-1 Audition session state.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the audition mutex is poisoned.
    pub fn set_audition_session(&self, session: Option<AuditionSessionState>) -> Result<()> {
        let mut guard = self
            .audition
            .lock()
            .map_err(|_| BackendError::Internal("audition session mutex poisoned".to_owned()))?;
        *guard = session;
        Ok(())
    }

    /// Takes and clears the active Phase-1 Audition session state.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the audition mutex is poisoned.
    pub fn take_audition_session(&self) -> Result<Option<AuditionSessionState>> {
        let mut guard = self
            .audition
            .lock()
            .map_err(|_| BackendError::Internal("audition session mutex poisoned".to_owned()))?;
        Ok(guard.take())
    }

    /// Pushes a UI undo metadata entry onto the bounded 32-slot `automation_undo_stack`.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the undo stack mutex is poisoned.
    pub fn push_automation_undo_entry(&self, entry: AutomationUndoUiEntry) -> Result<usize> {
        let mut guard = self.automation_undo_stack.lock().map_err(|_| {
            BackendError::Internal("automation undo stack mutex poisoned".to_owned())
        })?;
        if guard.len() >= AUTOMATION_UNDO_UI_CAP {
            let _ = guard.pop_front();
        }
        guard.push_back(entry);
        Ok(guard.len())
    }

    /// Pops the most recent UI undo metadata entry and returns `(entry, remaining_depth)`.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the undo stack mutex is poisoned.
    pub fn pop_automation_undo_entry(&self) -> Result<(Option<AutomationUndoUiEntry>, usize)> {
        let mut guard = self.automation_undo_stack.lock().map_err(|_| {
            BackendError::Internal("automation undo stack mutex poisoned".to_owned())
        })?;
        let popped = guard.pop_back();
        Ok((popped, guard.len()))
    }

    /// Queues an [`AuditionStateEvent`] for delivery on the playhead telemetry stream (and direct
    /// inspection in headless tests).
    pub fn push_audition_event(&self, event: AuditionStateEvent) {
        if let Ok(mut guard) = self.pending_audition_events.lock() {
            if guard.len() >= MAX_PENDING_AUDITION_EVENTS {
                let _ = guard.pop_front();
            }
            guard.push_back(event);
        }
    }

    /// Drains all currently queued [`AuditionStateEvent`]s in FIFO order.
    #[must_use]
    pub fn drain_audition_events(&self) -> Vec<AuditionStateEvent> {
        self.pending_audition_events
            .lock()
            .map_or_else(|_| Vec::new(), |mut guard| guard.drain(..).collect())
    }

    /// Records a manual slider/knob Take Over on `(deck, param)` when an audition group is
    /// actively driving that parameter, dimming matching curves and queuing
    /// [`AuditionStateEvent::ParamTakenOver`].
    pub fn record_manual_take_over(
        &self,
        deck: DeckIdDto,
        param: DeckAutomationParamDto,
        snapshot: &EngineTelemetrySnapshot,
    ) {
        let deck_tel = match deck {
            DeckIdDto::A => snapshot.deck_a,
            DeckIdDto::B => snapshot.deck_b,
        };
        let core_param: opendj_core::DeckAutomationParam = param.into();
        let bit = core_param.telemetry_mask_bit();
        let group_id = if deck_tel.active_automation_group != 0 {
            deck_tel.active_automation_group
        } else {
            snapshot.active_automation_group
        };
        let rt_automated = group_id != 0 && (deck_tel.automated_param_mask & bit) != 0;

        let mut session_group = 0_u32;
        if let Ok(mut guard) = self.audition.lock()
            && let Some(session) = guard.as_mut()
            && session.status == AuditionStatusDto::Playing
        {
            let curves = match deck {
                DeckIdDto::A => &mut session.curves_a,
                DeckIdDto::B => &mut session.curves_b,
            };
            let mut matched = false;
            for seg in curves.iter_mut() {
                if seg.param == param
                    && matches!(
                        seg.visual_state,
                        CurveVisualStateDto::Active | CurveVisualStateDto::GhostPending
                    )
                {
                    seg.visual_state = CurveVisualStateDto::PreemptedManual;
                    matched = true;
                }
            }
            if matched {
                session_group = session.automation_group_id;
            }
        }

        let effective_group = if group_id != 0 {
            group_id
        } else {
            session_group
        };
        if (rt_automated || session_group != 0) && effective_group != 0 {
            tracing::info!(
                automation_group_id = effective_group,
                ?deck,
                ?param,
                "manual Take Over preempted automated parameter"
            );
            self.push_audition_event(AuditionStateEvent::ParamTakenOver {
                automation_group_id: effective_group,
                deck,
                param,
            });
        }
    }

    /// Stores a pending CDJ cue-bake preview for subsequent `confirm_bake_cues`.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the preview cache mutex is poisoned.
    pub fn store_bake_preview(&self, preview: PendingBakePreview) -> Result<()> {
        let mut guard = self
            .pending_bake_previews
            .lock()
            .map_err(|_| BackendError::Internal("bake preview cache mutex poisoned".to_owned()))?;
        if guard.len() >= MAX_PENDING_BAKE_PREVIEWS {
            let _ = guard.pop_front();
        }
        guard.push_back(preview);
        Ok(())
    }

    /// Looks up a pending CDJ cue-bake preview by `preview_id` without removing it.
    ///
    /// # Errors
    /// Returns [`BackendError::Internal`] if the preview cache mutex is poisoned.
    pub fn get_bake_preview(&self, preview_id: &str) -> Result<Option<PendingBakePreview>> {
        let guard = self
            .pending_bake_previews
            .lock()
            .map_err(|_| BackendError::Internal("bake preview cache mutex poisoned".to_owned()))?;
        Ok(guard.iter().find(|p| p.preview_id == preview_id).cloned())
    }

    /// Removes a committed CDJ cue-bake preview by `preview_id`.
    pub fn remove_bake_preview(&self, preview_id: &str) {
        if let Ok(mut guard) = self.pending_bake_previews.lock() {
            guard.retain(|p| p.preview_id != preview_id);
        }
    }

    /// Resolves the canonical local ANLZ cache directory for `track`, preferring `track.anlz_dir`
    /// when it contains an ANLZ file and falling back to `<anlz_cache_dir>/<uuid shard>`.
    #[must_use]
    pub fn resolve_track_anlz_dir(&self, track: &TrackRecord) -> PathBuf {
        let (prefix, rest) = track.metadata.id.local_anlz_shard();
        let default_dir = self.anlz_cache_dir.join(prefix).join(rest);
        track
            .anlz_dir
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .filter(|p| {
                p.join("ANLZ0000.DAT").is_file()
                    || p.join("ANLZ0000.EXT").is_file()
                    || p.join("ANLZ0000.2EX").is_file()
            })
            .unwrap_or(default_dir)
    }

    /// Runs a single bounded startup MIR backfill pass (Path B offline ANLZ bootstrap +
    /// cooperative Path A audio-pass backfill for mounted files, strictly preserving existing
    /// user beatgrids).
    ///
    /// # Errors
    /// Returns [`BackendError::Db`] if querying the backfill queue fails.
    pub fn run_startup_mir_backfill_once(
        &self,
    ) -> Result<(MirBackfillSummary, MirBackfillSummary)> {
        run_startup_mir_backfill_pass(&self.db, &self.mir_backfill.cancel_requested)
    }

    /// Spawns the lightweight background startup MIR bootstrap/backfill worker thread so app
    /// startup stays instant (`<50 ms`).
    pub fn spawn_startup_mir_backfill(&self) {
        let db = Arc::clone(&self.db);
        let coordinator = Arc::clone(&self.mir_backfill);
        let cancel = Arc::clone(&self.mir_backfill);
        if let Ok(handle) = thread::Builder::new()
            .name("opendj-mir-backfill".to_owned())
            .spawn(
                move || match run_startup_mir_backfill_pass(&db, &cancel.cancel_requested) {
                    Ok((boot, audio)) => {
                        if boot.updated > 0 || audio.updated > 0 {
                            tracing::info!(
                                anlz_bootstrapped = boot.updated,
                                audio_backfilled = audio.updated,
                                audio_patched = audio.anlz_patched,
                                "background startup MIR backfill finished"
                            );
                        }
                    }
                    Err(err) => {
                        tracing::warn!(%err, "background startup MIR backfill failed");
                    }
                },
            )
        {
            coordinator.set_worker(handle);
        }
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

/// Loads non-secret [`AiRuntimeConfig`] from `<data_dir>/ai_settings.json`, falling back cleanly
/// to [`AiRuntimeConfig::default`] when absent or unreadable.
fn load_ai_settings_file(data_dir: &Path) -> AiRuntimeConfig {
    let path = data_dir.join(AI_SETTINGS_FILE_NAME);
    let Ok(raw) = fs::read_to_string(&path) else {
        return AiRuntimeConfig::default();
    };
    match serde_json::from_str::<AiRuntimeConfig>(&raw) {
        Ok(cfg) if cfg.validate().is_ok() => cfg,
        Ok(cfg) => {
            tracing::warn!(
                path = %path.display(),
                provider = %cfg.provider,
                "invalid ai_settings.json values; resetting to defaults"
            );
            AiRuntimeConfig::default()
        }
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                %err,
                "failed to parse ai_settings.json; falling back to defaults"
            );
            AiRuntimeConfig::default()
        }
    }
}

/// Persists non-secret [`AiRuntimeConfig`] atomically to `<data_dir>/ai_settings.json`.
fn save_ai_settings_file(data_dir: &Path, config: &AiRuntimeConfig) -> Result<()> {
    fs::create_dir_all(data_dir)?;
    let path = data_dir.join(AI_SETTINGS_FILE_NAME);
    let tmp_path = data_dir.join(format!("{AI_SETTINGS_FILE_NAME}.tmp"));
    let json = serde_json::to_string_pretty(config)
        .map_err(|err| BackendError::Internal(format!("failed to serialize ai_settings: {err}")))?;
    fs::write(&tmp_path, json)?;
    fs::rename(&tmp_path, &path)?;
    Ok(())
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

/// Inspects consecutive lock-free telemetry snapshots for `automation_sequence` deltas, updating
/// [`AuditionSessionState`] on natural RT end-of-blend completion and draining all queued
/// [`AuditionStateEvent`] notifications.
#[must_use]
pub fn collect_audition_events_for_tick(
    audition_lock: &Mutex<Option<AuditionSessionState>>,
    pending_events_lock: &Mutex<VecDeque<AuditionStateEvent>>,
    prev: Option<&EngineTelemetrySnapshot>,
    curr: &EngineTelemetrySnapshot,
) -> Vec<AuditionStateEvent> {
    let mut out = pending_events_lock
        .lock()
        .map_or_else(|_| Vec::new(), |mut q| q.drain(..).collect());

    if let Some(prev_snap) = prev
        && curr.automation_sequence != prev_snap.automation_sequence
        && prev_snap.active_automation_group != 0
        && curr.active_automation_group == 0
        && let Ok(mut guard) = audition_lock.lock()
        && let Some(session) = guard.as_mut()
        && session.status == AuditionStatusDto::Playing
        && session.automation_group_id == prev_snap.active_automation_group
    {
        session.status = AuditionStatusDto::Completed;
        for seg in session
            .curves_a
            .iter_mut()
            .chain(session.curves_b.iter_mut())
        {
            if matches!(
                seg.visual_state,
                CurveVisualStateDto::Active | CurveVisualStateDto::GhostPending
            ) {
                seg.visual_state = CurveVisualStateDto::Completed;
            }
        }
        tracing::info!(
            session_id = %session.session_id,
            automation_group_id = prev_snap.active_automation_group,
            "audition blend completed on RT audio engine"
        );
        out.push(AuditionStateEvent::BlendCompleted {
            session_id: session.session_id.clone(),
            automation_group_id: prev_snap.active_automation_group,
        });
    }

    out
}

/// Runs Path B offline ANLZ-only bootstrap (`mir_version = 0`) followed by cooperative Path A
/// audio-pass MIR backfill on mounted audio files (strictly preserving existing user beatgrids).
fn run_startup_mir_backfill_pass(
    db: &LibraryDb,
    cancel_requested: &AtomicBool,
) -> Result<(MirBackfillSummary, MirBackfillSummary)> {
    if cancel_requested.load(Ordering::Acquire) {
        return Ok((MirBackfillSummary::default(), MirBackfillSummary::default()));
    }

    let bootstrap_summary = bootstrap_library_mir_from_anlz(db, 500)?;
    if cancel_requested.load(Ordering::Acquire) {
        return Ok((bootstrap_summary, MirBackfillSummary::default()));
    }

    let cfg = AnalysisConfig::default();
    let beat_tracker = DspBeatTracker;
    let vocal_detector = DspVocalFallback;
    let segmenter = FourOnTheFloorSegmenter;

    let audio_summary =
        backfill_library_mir_with(db, CURRENT_MIR_VERSION, 64, |track_ref, existing_grid| {
            if cancel_requested.load(Ordering::Acquire) {
                return Ok(None);
            }
            let audio_path = Path::new(&track_ref.file_path);
            if !audio_path.is_file() {
                // Skip unmounted drives cleanly without failing.
                return Ok(None);
            }
            let mut decoder = match FfmpegDecoder::open_with_options(
                audio_path,
                DecodeOptions {
                    target_sample_rate: Some(44_100),
                    compute_hash: false,
                    capture_seek_index: false,
                },
            ) {
                Ok(d) => d,
                Err(err) => {
                    tracing::debug!(
                        track_id = track_ref.track_id,
                        path = %audio_path.display(),
                        %err,
                        "skipping audio MIR backfill for unreadable track"
                    );
                    return Ok(None);
                }
            };

            let out = analyze_decoder_for_mir_backfill(
                &mut decoder,
                &cfg,
                existing_grid,
                &beat_tracker,
                &vocal_detector,
                &segmenter,
            )
            .map_err(|err| opendj_db::DbError::InvalidArgument(err.to_string()))?;

            Ok(Some(AudioBackfillPayload {
                mir_features: out.mir_features,
                phrases: out.phrases,
                song_structure: out.song_structure,
                vocal_presence: out.vocal_presence,
            }))
        })?;

    Ok((bootstrap_summary, audio_summary))
}
