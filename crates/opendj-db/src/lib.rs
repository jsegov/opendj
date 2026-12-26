//! Unencrypted `SQLite` 3 WAL local library database (`opendj.db`) with versioned migrations,
//! external-content FTS5 full-text search, dedicated 50–100-track batched writer thread,
//! concurrent WAL reader pool, `rekordbox.xml` batch import, and O(1) incremental folder scanning.

pub mod backfill;
pub mod import;
pub mod migrations;
mod mir_reader;
mod mir_writer;
pub mod reader;
pub mod schema;
pub mod traces;
pub mod types;
pub mod vector;
pub mod writer;

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use opendj_core::{
    BeatGrid, CoreError, Cue, CueSlot, MirPhraseSummaryPatch, PlaylistNode, TrackId,
    TrackMirFeatures, TrackPhrase,
};
use opendj_formats::FormatError;
use rusqlite::Connection;
use thiserror::Error;

pub use crate::backfill::{
    AudioBackfillPayload, MirBackfillSummary, OFFLINE_ANLZ_BOOTSTRAP_SEGMENTER_ID,
    backfill_library_mir_with, bootstrap_library_mir_from_anlz, bootstrap_track_mir_from_anlz_dir,
    synthesize_provisional_mir_from_triplet,
};
pub use crate::import::{
    SUPPORTED_AUDIO_EXTENSIONS, XmlInput, detect_audio_format, import_rekordbox_xml,
    import_rekordbox_xml_bytes, import_rekordbox_xml_file, import_rekordbox_xml_str,
    scan_audio_folder,
};
pub use crate::migrations::{
    AppliedMigration, MIGRATIONS, Migration, applied_migrations, current_schema_version,
    run_migrations,
};
pub use crate::reader::{DbReader, build_safe_fts5_query};
pub use crate::schema::{
    CONNECTION_PRAGMAS_SQL, CURRENT_SCHEMA_VERSION, PragmaStatus, V1_INITIAL_SCHEMA,
    V2_MIR_AND_SET_PLANS_SCHEMA, V3_AI_TRACES_SCHEMA, configure_connection, read_pragma_status,
};
pub use crate::traces::{
    AiTraceDetail, AiTraceFeedbackRecord, AiTraceFilter, AiTraceSpanRecord, AiTraceSummary,
    FinishAiTraceUpdate, NewAiTrace, NewAiTraceFeedback, NewAiTraceSpan,
};
pub use crate::types::{
    AppendSetPlanMessageInput, ArtworkInput, ArtworkRecord, BackfillTrackRef,
    CommitSetRevisionInput, CreateSetPlanInput, CueRecord, DEFAULT_WRITER_BATCH_SIZE,
    DEFAULT_WRITER_CHANNEL_CAPACITY, DEFAULT_WRITER_FLUSH_INTERVAL, DbConfig, EmbeddingBackfillRef,
    FileStatEntry, FolderScanResult, ImportSummary, PlannerCandidateFilter, PlannerTrackSummary,
    PlaylistRecord, PlaylistTrackEntry, PlaylistTreeNode, ScannedFile, SetPlanAuthor,
    SetPlanMessageRecord, SetPlanMessageRole, SetPlanRecord, SetPlanRevisionRecord,
    SetPlanTrackRefInput, SetPlanWithRevision, SortDirection, SortSpec, TrackAnalysisUpdate,
    TrackDetail, TrackEmbeddingInput, TrackEmbeddingRecord, TrackMirBundle, TrackPage, TrackQuery,
    TrackRecord, TrackSelector, TrackSortColumn, TrackUpsert, WriterConfig, WriterMetrics,
    f32_to_x100, x100_to_f32,
};
pub use crate::vector::{
    EmbeddingIndex, EmbeddingRowInput, MultiScopeEmbeddingIndex, SimilarityHit,
    decode_embedding_bytes_into, decode_f16_le, decode_f16_le_into, encode_f16_le, encode_f32_le,
    encode_i8, f16_to_f32, f16_to_f32_lut, f32_to_f16,
};
pub use crate::writer::DbWriterHandle;

use crate::reader::{DbTarget, ReaderPool};

/// Convenience result alias for library database operations.
pub type Result<T> = std::result::Result<T, DbError>;

/// Errors returned while opening, migrating, querying, or writing `opendj.db`.
#[derive(Debug, Error)]
pub enum DbError {
    /// Underlying `SQLite` error from `rusqlite`.
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// JSON serialization error for metadata payloads.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Domain invariant violation.
    #[error("core domain error: {0}")]
    Core(#[from] CoreError),

    /// Binary/XML format codec error.
    #[error("format error: {0}")]
    Format(#[from] FormatError),

    /// Underlying filesystem error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Database schema version is newer than this binary supports.
    #[error("database schema version {found} is newer than supported version {supported}")]
    SchemaVersionTooNew {
        /// Version recorded in `schema_migrations`.
        found: u32,
        /// Highest version supported by this crate.
        supported: u32,
    },

    /// Unexpected or out-of-range persisted column data.
    #[error("corrupted database value: {0}")]
    DataCorruption(String),

    /// Requested database entity was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// Caller supplied an invalid argument or violated a tree/domain constraint.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Dedicated writer thread or synchronization primitive is unavailable.
    #[error("database writer unavailable: {0}")]
    WriterUnavailable(String),

    /// Deferred failure recorded while committing a coalesced write batch.
    #[error("batched write commit failed: {0}")]
    BatchCommitFailed(String),
}

static IN_MEMORY_DB_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Thread-safe (`Send + Sync`) handle to the local `SQLite` 3 WAL music library database.
///
/// Combines:
/// - A pool of concurrent WAL reader connections for non-blocking paginated queries and FTS5 search
/// - A single dedicated writer thread ([`DbWriterHandle`]) that coalesces 50–100 track upserts
///   and analysis updates per `SQLite` transaction while serializing interactive cue, beatgrid,
///   playlist, and `rekordbox.xml` mutations without write-lock contention.
#[derive(Debug)]
pub struct LibraryDb {
    readers: ReaderPool,
    writer: DbWriterHandle,
}

impl LibraryDb {
    /// Opens (or creates) a `SQLite` 3 WAL library database at `path`, applies all required
    /// PRAGMAs, runs pending schema migrations, and starts the dedicated batched writer thread.
    ///
    /// # Errors
    /// Returns [`DbError`] if opening, configuring, migrating, or starting the writer fails.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_config(path, DbConfig::default())
    }

    /// Opens (or creates) a `SQLite` 3 WAL library database at `path` with custom [`DbConfig`].
    ///
    /// # Errors
    /// Returns [`DbError`] if opening, configuring, migrating, or starting the writer fails.
    pub fn open_with_config(path: impl AsRef<Path>, config: DbConfig) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        tracing::debug!(path = %path_buf.display(), "opening SQLite WAL library database");
        Self::open_target(DbTarget::File(path_buf), config)
    }

    /// Opens an isolated named shared-cache in-memory `SQLite` 3 database for testing.
    ///
    /// # Errors
    /// Returns [`DbError`] if initialization or migrations fail.
    pub fn open_in_memory() -> Result<Self> {
        Self::open_in_memory_with_config(DbConfig::default())
    }

    /// Opens an isolated in-memory `SQLite` 3 database with custom [`DbConfig`].
    ///
    /// # Errors
    /// Returns [`DbError`] if initialization or migrations fail.
    pub fn open_in_memory_with_config(config: DbConfig) -> Result<Self> {
        let id = IN_MEMORY_DB_COUNTER.fetch_add(1, Ordering::Relaxed);
        let uri = format!("file:opendj_mem_{id}?mode=memory&cache=shared");
        Self::open_target(DbTarget::InMemory(uri), config)
    }

    fn open_target(target: DbTarget, config: DbConfig) -> Result<Self> {
        let mut writer_conn = target.open_connection()?;
        let _ = run_migrations(&mut writer_conn)?;
        let writer = DbWriterHandle::spawn(writer_conn, config.writer)?;
        let readers = ReaderPool::new(target, config.max_idle_readers);
        Ok(Self { readers, writer })
    }

    /// Returns a cloneable handle to the dedicated single writer thread for batched ingestion.
    #[must_use]
    pub fn writer(&self) -> DbWriterHandle {
        self.writer.clone()
    }

    /// Awaits durability of all writes previously enqueued through [`DbWriterHandle`].
    ///
    /// # Errors
    /// Returns any deferred batch commit error or [`DbError::WriterUnavailable`].
    pub fn flush(&self) -> Result<()> {
        self.writer.flush()
    }

    /// Returns committed batch and synchronous transaction telemetry counters.
    #[must_use]
    pub fn writer_metrics(&self) -> WriterMetrics {
        self.writer.metrics()
    }

    /// Opens a standalone pre-configured read connection.
    ///
    /// # Errors
    /// Returns [`DbError::Sqlite`] if opening or configuring the connection fails.
    pub fn open_reader(&self) -> Result<DbReader> {
        Ok(DbReader::new(self.readers.open_standalone()?))
    }

    /// Runs a read closure against a pooled, WAL-configured `rusqlite::Connection`.
    ///
    /// # Errors
    /// Returns [`DbError`] if checking out a connection or running `f` fails.
    pub fn with_reader<T>(&self, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        self.readers.with_conn(f)
    }

    /// Queries active PRAGMA settings from a pooled connection.
    ///
    /// # Errors
    /// Returns [`DbError::Sqlite`] if querying any PRAGMA fails.
    pub fn pragma_status(&self) -> Result<PragmaStatus> {
        self.readers.with_conn(read_pragma_status)
    }

    /// Returns the highest applied schema version from `schema_migrations`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query failure.
    pub fn schema_version(&self) -> Result<u32> {
        self.readers.with_conn(current_schema_version)
    }

    /// Returns all applied schema migrations in ascending version order.
    ///
    /// # Errors
    /// Returns [`DbError`] on query failure.
    pub fn applied_migrations(&self) -> Result<Vec<AppliedMigration>> {
        self.readers.with_conn(applied_migrations)
    }

    // -------------------------------------------------------------------------
    // Concurrent read queries
    // -------------------------------------------------------------------------

    /// Counts all tracks currently stored in `tracks`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query failure.
    pub fn count_tracks(&self) -> Result<u64> {
        self.readers.with_conn(reader::count_tracks)
    }

    /// Lists tracks with pagination, filters, and allowlisted multi-column sorting.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_tracks(&self, query: &TrackQuery) -> Result<TrackPage> {
        self.readers.with_conn(|c| reader::list_tracks(c, query))
    }

    /// Executes an instant FTS5 full-text search across title, artist, album, genre, label, and
    /// comment with safe prefix-token sanitization.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn search_tracks(&self, query: &str, offset: u64, limit: u64) -> Result<TrackPage> {
        self.readers
            .with_conn(|c| reader::search_tracks(c, query, offset, limit))
    }

    /// Executes a raw FTS5 `MATCH` query (e.g. `"artist:Victor"`), ranked by `bm25`.
    ///
    /// # Errors
    /// Returns [`DbError::Sqlite`] if the FTS5 expression is malformed or fails.
    pub fn search_tracks_fts_raw(
        &self,
        fts_expr: &str,
        offset: u64,
        limit: u64,
    ) -> Result<TrackPage> {
        self.readers
            .with_conn(|c| reader::search_tracks_fts_raw(c, fts_expr, offset, limit))
    }

    /// Fetches a track by `tracks.id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_by_id(&self, track_id: i64) -> Result<Option<TrackRecord>> {
        self.readers
            .with_conn(|c| reader::get_track_by_id(c, track_id))
    }

    /// Fetches a track by `tracks.uuid`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_by_uuid(&self, uuid: TrackId) -> Result<Option<TrackRecord>> {
        self.readers
            .with_conn(|c| reader::get_track_by_uuid(c, uuid))
    }

    /// Fetches a track by exact `tracks.file_path`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_by_path(&self, file_path: &str) -> Result<Option<TrackRecord>> {
        self.readers
            .with_conn(|c| reader::get_track_by_path(c, file_path))
    }

    /// Fetches full track detail (metadata + beatgrid + cues) by `tracks.id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_detail(&self, track_id: i64) -> Result<Option<TrackDetail>> {
        self.readers
            .with_conn(|c| reader::get_track_detail(c, track_id))
    }

    /// Fetches full track detail (metadata + beatgrid + cues) by `tracks.uuid`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_detail_by_uuid(&self, uuid: TrackId) -> Result<Option<TrackDetail>> {
        self.readers
            .with_conn(|c| reader::get_track_detail_by_uuid(c, uuid))
    }

    /// Fetches a track's beatgrid, if stored.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_beat_grid(&self, track_id: i64) -> Result<Option<BeatGrid>> {
        self.readers
            .with_conn(|c| reader::get_beat_grid(c, track_id))
    }

    /// Fetches the persisted `PQTZ` checksum from `beat_grids` for `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query failure.
    pub fn get_beat_grid_checksum(&self, track_id: i64) -> Result<Option<u32>> {
        self.readers
            .with_conn(|c| reader::get_beat_grid_checksum(c, track_id))
    }

    /// Fetches all cues and loops for `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_cues(&self, track_id: i64) -> Result<Vec<CueRecord>> {
        self.readers
            .with_conn(|c| reader::get_track_cues(c, track_id))
    }

    /// Fetches an artwork record by `artwork.id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_artwork(&self, artwork_id: i64) -> Result<Option<ArtworkRecord>> {
        self.readers
            .with_conn(|c| reader::get_artwork(c, artwork_id))
    }

    /// Fetches an artwork record by deduplication `hash`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_artwork_by_hash(&self, hash: &str) -> Result<Option<ArtworkRecord>> {
        self.readers
            .with_conn(|c| reader::get_artwork_by_hash(c, hash))
    }

    /// Lists all artwork records that still contain inline `BLOB` bytes (`bytes IS NOT NULL`).
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_inline_artwork(&self) -> Result<Vec<ArtworkRecord>> {
        self.readers.with_conn(reader::list_inline_artwork)
    }

    /// Fetches a single playlist or folder record by `playlists.id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query failure.
    pub fn get_playlist(&self, playlist_id: i64) -> Result<Option<PlaylistRecord>> {
        self.readers
            .with_conn(|c| reader::get_playlist(c, playlist_id))
    }

    /// Returns the complete recursive folder/playlist tree with aggregated track counts.
    ///
    /// # Errors
    /// Returns [`DbError`] on query failure.
    pub fn playlist_tree(&self) -> Result<Vec<PlaylistTreeNode>> {
        self.readers.with_conn(reader::playlist_tree)
    }

    /// Returns the playlist hierarchy as [`opendj_core::PlaylistNode`]s for export pipelines.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or conversion failure.
    pub fn playlist_tree_core(&self) -> Result<Vec<PlaylistNode>> {
        self.readers.with_conn(reader::playlist_tree_core)
    }

    /// Returns the ordered track list for a leaf playlist.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn playlist_tracks(&self, playlist_id: i64) -> Result<Vec<PlaylistTrackEntry>> {
        self.readers
            .with_conn(|c| reader::playlist_tracks(c, playlist_id))
    }

    /// Returns a map `file_path -> FileStatEntry` across all tracks for O(1) incremental scanning.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn file_stats_map(&self) -> Result<HashMap<String, FileStatEntry>> {
        self.readers.with_conn(reader::file_stats_map)
    }

    // -------------------------------------------------------------------------
    // V2 MIR, Phrases, Embeddings, UUID Resolvers, Planner, and Set Plans Reads
    // -------------------------------------------------------------------------

    /// Fetches a track's MIR acoustic features (`track_mir_features`), including
    /// `beat_features_blob`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_mir(&self, track_id: i64) -> Result<Option<TrackMirFeatures>> {
        self.readers
            .with_conn(|c| reader::get_track_mir(c, track_id))
    }

    /// Fetches all ordered 0-indexed phrases (`track_phrases`) for `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_phrases(&self, track_id: i64) -> Result<Vec<TrackPhrase>> {
        self.readers
            .with_conn(|c| reader::get_track_phrases(c, track_id))
    }

    /// Fetches combined MIR features and ordered phrases for `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_mir_and_phrases(&self, track_id: i64) -> Result<Option<TrackMirBundle>> {
        self.readers
            .with_conn(|c| reader::get_track_mir_and_phrases(c, track_id))
    }

    /// Fetches all stored embedding scopes for `(track_id, model_id)`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_embeddings(
        &self,
        track_id: i64,
        model_id: &str,
    ) -> Result<Vec<TrackEmbeddingRecord>> {
        self.readers
            .with_conn(|c| reader::get_track_embeddings(c, track_id, model_id))
    }

    /// Resolves portable [`TrackId`] UUIDs into local `SQLite` `tracks.id` row IDs.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn resolve_track_ids_by_uuid(&self, uuids: &[TrackId]) -> Result<HashMap<TrackId, i64>> {
        self.readers
            .with_conn(|c| reader::resolve_track_ids_by_uuid(c, uuids))
    }

    /// Resolves local `SQLite` `tracks.id` row IDs into portable [`TrackId`] UUIDs.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn resolve_track_uuids_by_id(&self, track_ids: &[i64]) -> Result<HashMap<i64, TrackId>> {
        self.readers
            .with_conn(|c| reader::resolve_track_uuids_by_id(c, track_ids))
    }

    /// Bulk-loads joined `tracks + track_mir_features` planner candidates matching `filter`,
    /// omitting `beat_features_blob` for sub-15 ms full-library hydration.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn load_planner_candidates(
        &self,
        filter: &PlannerCandidateFilter,
    ) -> Result<Vec<PlannerTrackSummary>> {
        self.readers
            .with_conn(|c| reader::load_planner_candidates(c, filter))
    }

    /// Executes a unified FTS5 search across `tracks_fts` and `track_mir_fts` (`subgenre_primary`,
    /// `functional_role`, `tags_json`), ranked by `bm25`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn search_tracks_mir_fts(&self, query: &str, offset: u64, limit: u64) -> Result<TrackPage> {
        self.readers
            .with_conn(|c| reader::search_tracks_mir_fts(c, query, offset, limit))
    }

    /// Lists already-analyzed tracks missing MIR features or below `target_mir_version`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_tracks_needing_mir_backfill(
        &self,
        target_mir_version: u16,
        limit: usize,
    ) -> Result<Vec<BackfillTrackRef>> {
        self.readers
            .with_conn(|c| reader::list_tracks_needing_mir_backfill(c, target_mir_version, limit))
    }

    /// Lists analyzed tracks lacking `'track'` scope embeddings for `model_id`, prioritizing
    /// `priority_playlist_id` first when provided.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_tracks_needing_embeddings(
        &self,
        model_id: &str,
        priority_playlist_id: Option<i64>,
        limit: usize,
    ) -> Result<Vec<EmbeddingBackfillRef>> {
        self.readers.with_conn(|c| {
            reader::list_tracks_needing_embeddings(c, model_id, priority_playlist_id, limit)
        })
    }

    /// Lists persisted `set_plans` ordered by most recently updated first.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_set_plans(&self) -> Result<Vec<SetPlanRecord>> {
        self.readers.with_conn(reader::list_set_plans)
    }

    /// Fetches a single set plan along with its currently active revision snapshot (if any).
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_set_plan(&self, plan_id: &str) -> Result<Option<SetPlanWithRevision>> {
        self.readers.with_conn(|c| reader::get_set_plan(c, plan_id))
    }

    /// Fetches a specific revision number for `plan_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_set_plan_revision(
        &self,
        plan_id: &str,
        revision_num: u32,
    ) -> Result<Option<SetPlanRevisionRecord>> {
        self.readers
            .with_conn(|c| reader::get_set_plan_revision(c, plan_id, revision_num))
    }

    /// Lists all revisions for `plan_id` in descending `revision_num` order.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_set_plan_revisions(&self, plan_id: &str) -> Result<Vec<SetPlanRevisionRecord>> {
        self.readers
            .with_conn(|c| reader::list_set_plan_revisions(c, plan_id))
    }

    /// Returns ordered `(slot_index, track_id, track_uuid)` rows from `set_plan_track_refs`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_set_plan_track_refs(&self, plan_id: &str) -> Result<Vec<(u32, i64, TrackId)>> {
        self.readers
            .with_conn(|c| reader::get_set_plan_track_refs(c, plan_id))
    }

    /// Lists all persisted chat/tool messages for `plan_id` in chronological ascending `id` order.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_set_plan_messages(&self, plan_id: &str) -> Result<Vec<SetPlanMessageRecord>> {
        self.readers
            .with_conn(|c| reader::list_set_plan_messages(c, plan_id))
    }

    // -------------------------------------------------------------------------
    // V3 AI Traces, Spans, and Eval Feedback Reads
    // -------------------------------------------------------------------------

    /// Lists persisted AI traces matching `filter`, ordered newest first.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_ai_traces(&self, filter: &AiTraceFilter) -> Result<Vec<AiTraceSummary>> {
        self.readers
            .with_conn(|c| reader::list_ai_traces(c, filter))
    }

    /// Fetches a single AI trace along with its chronologically ordered spans and newest-first
    /// feedback list.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_ai_trace_detail(&self, trace_id: &str) -> Result<Option<AiTraceDetail>> {
        self.readers
            .with_conn(|c| reader::get_ai_trace_detail(c, trace_id))
    }

    /// Lists all user triage feedback rows recorded against `trace_id`, newest first.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_ai_trace_feedback(&self, trace_id: &str) -> Result<Vec<AiTraceFeedbackRecord>> {
        self.readers
            .with_conn(|c| reader::list_ai_trace_feedback(c, trace_id))
    }

    // -------------------------------------------------------------------------
    // Serialized write mutations (delegated to dedicated writer thread)
    // -------------------------------------------------------------------------

    /// Synchronously upserts a single track and returns its `tracks.id`.
    ///
    /// For bulk ingestion, prefer [`Self::writer`] + [`DbWriterHandle::upsert_track`] +
    /// [`DbWriterHandle::flush`].
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or database error.
    pub fn upsert_track(&self, track: TrackUpsert) -> Result<i64> {
        self.writer.upsert_track_sync(track)
    }

    /// Deletes a track by `tracks.id` (cascading cues, beatgrid, playlist entries, and FTS5).
    ///
    /// # Errors
    /// Returns [`DbError`] on database error.
    pub fn delete_track(&self, track_id: i64) -> Result<bool> {
        self.writer.delete_track(track_id)
    }

    /// Inserts or deduplicates an artwork record by `hash` and returns `artwork.id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or database error.
    pub fn upsert_artwork(&self, artwork: ArtworkInput) -> Result<i64> {
        self.writer.upsert_artwork(artwork)
    }

    /// Clears inline `artwork.bytes` (`NULL`) and points `artwork_id` at an externalized file on
    /// disk.
    ///
    /// # Errors
    /// Returns [`DbError`] on invalid arguments or database error.
    pub fn externalize_artwork(
        &self,
        artwork_id: i64,
        local_path: impl Into<String>,
        mime_type: impl Into<String>,
        width: u32,
        height: u32,
    ) -> Result<bool> {
        self.writer
            .externalize_artwork(artwork_id, local_path, mime_type, width, height)
    }

    /// Runs `VACUUM` + `PRAGMA wal_checkpoint(TRUNCATE)` on the writer connection to reclaim freed
    /// database pages on disk.
    ///
    /// # Errors
    /// Returns [`DbError`] if compaction fails.
    pub fn vacuum(&self) -> Result<()> {
        self.writer.vacuum()
    }

    /// Inserts or updates a cue/loop on `track_id` and returns `cues.id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on cue invariant violation or database error.
    pub fn upsert_cue(&self, track_id: i64, cue: Cue) -> Result<i64> {
        self.writer.upsert_cue(track_id, cue)
    }

    /// Deletes a single cue by `cues.id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on database error.
    pub fn delete_cue(&self, cue_id: i64) -> Result<bool> {
        self.writer.delete_cue(cue_id)
    }

    /// Deletes a hot cue pad (`CueSlot::Hot(0..=15)`) or all memory cues on `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on invalid slot or database error.
    pub fn delete_hot_cue(&self, track_id: i64, slot: CueSlot) -> Result<bool> {
        self.writer.delete_hot_cue(track_id, slot)
    }

    /// Atomically replaces all cues and loops on `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on cue invariant violation or database error.
    pub fn replace_track_cues(&self, track_id: i64, cues: Vec<Cue>) -> Result<Vec<i64>> {
        self.writer.replace_track_cues(track_id, cues)
    }

    /// Atomically replaces (or deletes when `None`) the beatgrid on `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on beatgrid validation or database error.
    pub fn replace_beat_grid(&self, track_id: i64, grid: Option<BeatGrid>) -> Result<()> {
        self.writer.replace_beat_grid(track_id, grid)
    }

    /// Creates a new folder (`is_folder = true`) or leaf playlist (`is_folder = false`).
    ///
    /// # Errors
    /// Returns [`DbError`] on invalid parent/name or database error.
    pub fn create_playlist(
        &self,
        parent_id: Option<i64>,
        name: impl Into<String>,
        is_folder: bool,
        sort_order: Option<i32>,
    ) -> Result<i64> {
        self.writer
            .create_playlist(parent_id, name, is_folder, sort_order)
    }

    /// Renames a playlist or folder.
    ///
    /// # Errors
    /// Returns [`DbError`] on invalid name or database error.
    pub fn rename_playlist(&self, playlist_id: i64, name: impl Into<String>) -> Result<bool> {
        self.writer.rename_playlist(playlist_id, name)
    }

    /// Moves a playlist or folder under `new_parent_id` with `sort_order`.
    ///
    /// # Errors
    /// Returns [`DbError`] if `new_parent_id` is invalid or would form a cycle.
    pub fn move_playlist(
        &self,
        playlist_id: i64,
        new_parent_id: Option<i64>,
        sort_order: i32,
    ) -> Result<bool> {
        self.writer
            .move_playlist(playlist_id, new_parent_id, sort_order)
    }

    /// Appends ordered tracks to a leaf playlist.
    ///
    /// # Errors
    /// Returns [`DbError`] if `playlist_id` is missing, is a folder, or references missing tracks.
    pub fn add_tracks_to_playlist(&self, playlist_id: i64, track_ids: Vec<i64>) -> Result<usize> {
        self.writer.add_tracks_to_playlist(playlist_id, track_ids)
    }

    /// Removes all occurrences of `track_id` from `playlist_id` and compacts positions.
    ///
    /// # Errors
    /// Returns [`DbError`] on database error.
    pub fn remove_track_from_playlist(&self, playlist_id: i64, track_id: i64) -> Result<usize> {
        self.writer
            .remove_track_from_playlist(playlist_id, track_id)
    }

    /// Removes the track entry at zero-based `position` in `playlist_id` and compacts positions.
    ///
    /// # Errors
    /// Returns [`DbError`] on database error.
    pub fn remove_playlist_position(&self, playlist_id: i64, position: u32) -> Result<bool> {
        self.writer.remove_playlist_position(playlist_id, position)
    }

    /// Deletes a playlist or folder (cascading descendants and track links).
    ///
    /// # Errors
    /// Returns [`DbError`] on database error.
    pub fn delete_playlist(&self, playlist_id: i64) -> Result<bool> {
        self.writer.delete_playlist(playlist_id)
    }

    /// Imports a `rekordbox.xml` byte slice or file path in ONE fast batched transaction.
    ///
    /// # Errors
    /// Returns [`DbError`] on I/O, XML parsing, or transaction failure.
    pub fn import_rekordbox_xml<'a>(
        &self,
        source: impl Into<XmlInput<'a>>,
    ) -> Result<ImportSummary> {
        import_rekordbox_xml(self, source)
    }

    /// Recursively scans `dir` for supported audio files and diffs against persisted file stats.
    ///
    /// # Errors
    /// Returns [`DbError`] on filesystem or database query error.
    pub fn scan_audio_folder(&self, dir: impl AsRef<Path>) -> Result<FolderScanResult> {
        scan_audio_folder(self, dir)
    }

    // -------------------------------------------------------------------------
    // V2 MIR, Bar-1 Re-Anchor, Embeddings, and Set Plans Write Mutations
    // -------------------------------------------------------------------------

    /// Atomically upserts `track_mir_features` and replaces `track_phrases` for `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or database error.
    pub fn upsert_track_mir(
        &self,
        track_id: i64,
        mir: TrackMirFeatures,
        phrases: Vec<TrackPhrase>,
    ) -> Result<()> {
        self.writer.upsert_track_mir(track_id, mir, phrases)
    }

    /// Atomically applies a 1-click **"Set Bar 1"** re-anchor in one `Immediate` transaction,
    /// updating `beat_grids`/`beat_entries`, replacing `track_phrases`, and patching
    /// `track_mir_features` with `bar_one_verified` + summary fields.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation, missing track, or database error.
    pub fn apply_bar_one_reanchor(
        &self,
        track_id: i64,
        grid: BeatGrid,
        phrases: Vec<TrackPhrase>,
        patch: MirPhraseSummaryPatch,
    ) -> Result<()> {
        self.writer
            .apply_bar_one_reanchor(track_id, grid, phrases, patch)
    }

    /// Upserts quantized scope embeddings for `(track_id, model_id)`.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or database error.
    pub fn upsert_track_embeddings(
        &self,
        track_id: i64,
        model_id: impl Into<String>,
        entries: Vec<TrackEmbeddingInput>,
    ) -> Result<()> {
        self.writer
            .upsert_track_embeddings(track_id, model_id, entries)
    }

    /// Creates a new `set_plans` header row (`active_revision = 0`).
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or database error.
    pub fn create_set_plan(&self, input: CreateSetPlanInput) -> Result<SetPlanRecord> {
        self.writer.create_set_plan(input)
    }

    /// Commits a new monotonic revision into `set_plan_revisions`, advances
    /// `set_plans.active_revision`, and refreshes `set_plan_track_refs`.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation, missing plan, or database error.
    pub fn commit_set_plan_revision(
        &self,
        input: CommitSetRevisionInput,
    ) -> Result<SetPlanRevisionRecord> {
        self.writer.commit_set_plan_revision(input)
    }

    /// Reverts `set_plans.active_revision` to an existing `target_revision`.
    ///
    /// # Errors
    /// Returns [`DbError::NotFound`] if the plan or revision does not exist.
    pub fn revert_set_plan_revision(
        &self,
        plan_id: impl Into<String>,
        target_revision: u32,
    ) -> Result<SetPlanRecord> {
        self.writer
            .revert_set_plan_revision(plan_id, target_revision)
    }

    /// Deletes a set plan (cascading revisions, track refs, and chat messages).
    ///
    /// # Errors
    /// Returns [`DbError`] on database error.
    pub fn delete_set_plan(&self, plan_id: impl Into<String>) -> Result<bool> {
        self.writer.delete_set_plan(plan_id)
    }

    /// Appends a conversation/tool message into `set_plan_messages`.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or database error.
    pub fn append_set_plan_message(
        &self,
        input: AppendSetPlanMessageInput,
    ) -> Result<SetPlanMessageRecord> {
        self.writer.append_set_plan_message(input)
    }

    /// Deletes all chat/tool messages for `plan_id`, returning the count deleted.
    ///
    /// # Errors
    /// Returns [`DbError`] on database error.
    pub fn delete_set_plan_messages(&self, plan_id: impl Into<String>) -> Result<usize> {
        self.writer.delete_set_plan_messages(plan_id)
    }

    // -------------------------------------------------------------------------
    // V3 AI Traces, Spans, and Eval Feedback Write Mutations
    // -------------------------------------------------------------------------

    /// Atomically persists an AI trace header and all of its spans in a single `SQLite`
    /// transaction.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or database error.
    pub fn record_ai_trace(&self, trace: NewAiTrace, spans: Vec<NewAiTraceSpan>) -> Result<()> {
        self.writer.record_ai_trace(trace, spans)
    }

    /// Inserts a top-level `ai_traces` row for incremental streaming persistence.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or database error.
    pub fn insert_ai_trace(&self, trace: NewAiTrace) -> Result<()> {
        self.writer.insert_ai_trace(trace)
    }

    /// Appends one or more spans into `ai_trace_spans` atomically, returning the count inserted.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or foreign-key/database error.
    pub fn append_ai_trace_spans(&self, spans: Vec<NewAiTraceSpan>) -> Result<usize> {
        self.writer.append_ai_trace_spans(spans)
    }

    /// Finalizes a streaming `ai_traces` row with terminal status, token counts, lint counts,
    /// latency, and `ended_at`, returning `true` if the row existed.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or database error.
    pub fn finish_ai_trace(&self, update: FinishAiTraceUpdate) -> Result<bool> {
        self.writer.finish_ai_trace(update)
    }

    /// Deletes an AI trace by `trace_id` (cascading spans and feedback rows).
    ///
    /// # Errors
    /// Returns [`DbError`] on database error.
    pub fn delete_ai_trace(&self, trace_id: impl Into<String>) -> Result<bool> {
        self.writer.delete_ai_trace(trace_id)
    }

    /// Records a user `👍/👎` triage feedback entry (`rating in {-1, 1}`) and returns its row ID.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or foreign-key/database error.
    pub fn insert_ai_trace_feedback(&self, feedback: NewAiTraceFeedback) -> Result<i64> {
        self.writer.insert_ai_trace_feedback(feedback)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use tempfile::tempdir;

    use super::*;

    type TestResult = std::result::Result<(), Box<dyn Error>>;

    #[test]
    fn open_file_db_sets_required_pragmas_and_runs_v1_migration() -> TestResult {
        let dir = tempdir()?;
        let db_path = dir.path().join("opendj.db");
        let db = LibraryDb::open(&db_path)?;

        let status = db.pragma_status()?;
        assert_eq!(status.journal_mode, "wal");
        assert_eq!(status.synchronous, 1);
        assert_eq!(status.cache_size, -65_536);
        assert_eq!(status.temp_store, 2);
        assert_eq!(status.foreign_keys, 1);
        assert_eq!(status.busy_timeout, 5_000);

        assert_eq!(db.schema_version()?, CURRENT_SCHEMA_VERSION);
        let migrations = db.applied_migrations()?;
        assert_eq!(migrations.len(), 3);
        assert_eq!(migrations[0].version, 1);
        assert_eq!(migrations[0].name, "initial_schema");
        assert_eq!(migrations[1].version, 2);
        assert_eq!(migrations[1].name, "mir_phrases_embeddings_set_plans");
        assert_eq!(migrations[2].version, 3);
        assert_eq!(migrations[2].name, "ai_traces_and_feedback");
        Ok(())
    }

    #[test]
    fn externalize_inline_artwork_and_vacuum_reclaims_file_size() -> TestResult {
        let dir = tempdir()?;
        let db_path = dir.path().join("opendj.db");
        let db = LibraryDb::open(&db_path)?;

        // Insert a 2 MiB inline blob simulating raw embedded Beatport/AIFF cover artwork.
        let blob = vec![0xA5_u8; 2 * 1024 * 1024];
        let art_id = db.upsert_artwork(ArtworkInput {
            hash: "0123456789abcdef".to_owned(),
            mime_type: "image/jpeg".to_owned(),
            bytes: Some(blob),
            local_path: None,
            width: 1400,
            height: 1400,
        })?;
        // Flush WAL into the main DB file so on-disk size reflects the inline blob.
        db.vacuum()?;
        let size_before = std::fs::metadata(&db_path)?.len();
        assert!(
            size_before >= 1_500_000,
            "expected bloated DB >= 1.5 MiB, got {size_before}"
        );

        let inline = db.list_inline_artwork()?;
        assert_eq!(inline.len(), 1);
        assert_eq!(inline[0].id, art_id);
        assert!(inline[0].bytes.is_some());

        let updated = db.externalize_artwork(
            art_id,
            "/tmp/artwork_cache/01/0123456789abcdef.jpg",
            "image/jpeg",
            480,
            480,
        )?;
        assert!(updated);
        assert_eq!(db.list_inline_artwork()?.len(), 0);

        let fetched = db.get_artwork(art_id)?;
        assert!(fetched.is_some());
        if let Some(rec) = fetched {
            assert!(rec.bytes.is_none());
            assert_eq!(
                rec.local_path.as_deref(),
                Some("/tmp/artwork_cache/01/0123456789abcdef.jpg")
            );
            assert_eq!(rec.width, 480);
            assert_eq!(rec.height, 480);
        }

        db.vacuum()?;
        let size_after = std::fs::metadata(&db_path)?.len();
        assert!(
            size_after < 512_000,
            "expected compacted DB < 512 KiB after VACUUM, got {size_after} (was {size_before})"
        );
        Ok(())
    }
}
