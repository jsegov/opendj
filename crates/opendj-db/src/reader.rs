//! Concurrent `SQLite` WAL reader pool and read-only query layer for `opendj.db`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Mutex;

use opendj_core::{
    AudioHash, BeatAnalysisMode, BeatEntry, BeatGrid, Cue, CueColor, CueMpegInfo, CueSeekInfo,
    CueSlot, LoopFraction, MusicalKey, PlaylistNode, TrackId, TrackMetadata,
};
use rusqlite::types::Value;
use rusqlite::{Connection, OpenFlags, OptionalExtension, Row, params, params_from_iter};

use crate::schema::{PragmaStatus, configure_connection, read_pragma_status};
use crate::types::{
    ArtworkRecord, BackfillTrackRef, CueRecord, EmbeddingBackfillRef, FileStatEntry,
    PlannerCandidateFilter, PlannerTrackSummary, PlaylistRecord, PlaylistTrackEntry,
    PlaylistTreeNode, SetPlanMessageRecord, SetPlanRecord, SetPlanRevisionRecord,
    SetPlanWithRevision, SortSpec, TrackDetail, TrackEmbeddingRecord, TrackMirBundle, TrackPage,
    TrackQuery, TrackRecord, TrackSortColumn, format_from_db_str,
};
use crate::{DbError, Result};

pub use crate::mir_reader::{
    get_set_plan, get_set_plan_revision, get_set_plan_track_refs, get_track_embeddings,
    get_track_mir, get_track_mir_and_phrases, get_track_phrases, list_set_plan_messages,
    list_set_plan_revisions, list_set_plans, list_tracks_needing_embeddings,
    list_tracks_needing_mir_backfill, load_planner_candidates, resolve_track_ids_by_uuid,
    resolve_track_uuids_by_id, search_tracks_mir_fts,
};
pub use crate::traces::{get_ai_trace_detail, list_ai_trace_feedback, list_ai_traces};

/// Storage target for opening `SQLite` connections (file-backed or named shared-cache in-memory).
#[derive(Debug, Clone)]
pub(crate) enum DbTarget {
    File(PathBuf),
    InMemory(String),
}

impl DbTarget {
    /// Opens and configures a new `SQLite` connection pointing at this target.
    pub(crate) fn open_connection(&self) -> Result<Connection> {
        let conn = match self {
            Self::File(path) => Connection::open_with_flags(
                path,
                OpenFlags::SQLITE_OPEN_READ_WRITE
                    | OpenFlags::SQLITE_OPEN_CREATE
                    | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?,
            Self::InMemory(uri) => Connection::open_with_flags(
                uri,
                OpenFlags::SQLITE_OPEN_READ_WRITE
                    | OpenFlags::SQLITE_OPEN_CREATE
                    | OpenFlags::SQLITE_OPEN_URI
                    | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?,
        };
        configure_connection(&conn)?;
        Ok(conn)
    }
}

/// Thread-safe pool of pre-configured concurrent `SQLite` WAL reader connections.
#[derive(Debug)]
pub(crate) struct ReaderPool {
    target: DbTarget,
    max_idle: usize,
    idle: Mutex<Vec<Connection>>,
}

impl ReaderPool {
    pub(crate) fn new(target: DbTarget, max_idle: usize) -> Self {
        Self {
            target,
            max_idle,
            idle: Mutex::new(Vec::with_capacity(max_idle.min(8))),
        }
    }

    pub(crate) fn open_standalone(&self) -> Result<Connection> {
        self.target.open_connection()
    }

    pub(crate) fn with_conn<T>(&self, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        let conn = self.checkout()?;
        let res = f(&conn);
        self.checkin(conn);
        res
    }

    fn checkout(&self) -> Result<Connection> {
        let maybe_conn = {
            let mut guard = self
                .idle
                .lock()
                .map_err(|_| DbError::WriterUnavailable("reader pool mutex poisoned".to_owned()))?;
            guard.pop()
        };
        match maybe_conn {
            Some(conn) => Ok(conn),
            None => self.target.open_connection(),
        }
    }

    fn checkin(&self, conn: Connection) {
        if self.max_idle == 0 {
            return;
        }
        if let Ok(mut guard) = self.idle.lock()
            && guard.len() < self.max_idle
        {
            guard.push(conn);
        }
    }
}

/// Standalone pre-configured read connection for callers that want dedicated thread-local reads.
#[derive(Debug)]
pub struct DbReader {
    conn: Connection,
}

impl DbReader {
    pub(crate) const fn new(conn: Connection) -> Self {
        Self { conn }
    }

    /// Borrows the underlying `rusqlite::Connection`.
    #[must_use]
    pub const fn connection(&self) -> &Connection {
        &self.conn
    }

    /// Queries the active `SQLite` PRAGMA configuration on this reader connection.
    ///
    /// # Errors
    /// Returns [`DbError::Sqlite`] if querying any PRAGMA fails.
    pub fn pragma_status(&self) -> Result<PragmaStatus> {
        read_pragma_status(&self.conn)
    }

    /// Returns total track count in `tracks`.
    ///
    /// # Errors
    /// Returns [`DbError::Sqlite`] or [`DbError::DataCorruption`] on query failure.
    pub fn count_tracks(&self) -> Result<u64> {
        count_tracks(&self.conn)
    }

    /// Executes a paginated, filterable, multi-column sorted track listing.
    ///
    /// # Errors
    /// Returns [`DbError`] if executing or decoding the query fails.
    pub fn list_tracks(&self, query: &TrackQuery) -> Result<TrackPage> {
        list_tracks(&self.conn, query)
    }

    /// Executes an instant FTS5 full-text search across title, artist, album, genre, label, and
    /// comment.
    ///
    /// # Errors
    /// Returns [`DbError`] if executing or decoding the query fails.
    pub fn search_tracks(&self, query: &str, offset: u64, limit: u64) -> Result<TrackPage> {
        search_tracks(&self.conn, query, offset, limit)
    }

    /// Loads a full track detail payload (metadata, beatgrid, and cues) by `tracks.id`.
    ///
    /// # Errors
    /// Returns [`DbError`] if reading or decoding fails.
    pub fn get_track_detail(&self, track_id: i64) -> Result<Option<TrackDetail>> {
        get_track_detail(&self.conn, track_id)
    }

    /// Fetches a track's MIR descriptors (`track_mir_features`).
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_mir(&self, track_id: i64) -> Result<Option<opendj_core::TrackMirFeatures>> {
        get_track_mir(&self.conn, track_id)
    }

    /// Fetches a track's ordered musical phrases (`track_phrases`).
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_phrases(&self, track_id: i64) -> Result<Vec<opendj_core::TrackPhrase>> {
        get_track_phrases(&self.conn, track_id)
    }

    /// Fetches combined MIR features and phrases for `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_mir_and_phrases(&self, track_id: i64) -> Result<Option<TrackMirBundle>> {
        get_track_mir_and_phrases(&self.conn, track_id)
    }

    /// Fetches all stored embeddings for `(track_id, model_id)`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_track_embeddings(
        &self,
        track_id: i64,
        model_id: &str,
    ) -> Result<Vec<TrackEmbeddingRecord>> {
        get_track_embeddings(&self.conn, track_id, model_id)
    }

    /// Resolves portable UUIDs to local `tracks.id` row IDs.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn resolve_track_ids_by_uuid(&self, uuids: &[TrackId]) -> Result<HashMap<TrackId, i64>> {
        resolve_track_ids_by_uuid(&self.conn, uuids)
    }

    /// Resolves local `tracks.id` row IDs to portable UUIDs.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn resolve_track_uuids_by_id(&self, track_ids: &[i64]) -> Result<HashMap<i64, TrackId>> {
        resolve_track_uuids_by_id(&self.conn, track_ids)
    }

    /// Loads joined `tracks + track_mir_features` planner candidates (omitting `beat_features_blob`).
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn load_planner_candidates(
        &self,
        filter: &PlannerCandidateFilter,
    ) -> Result<Vec<PlannerTrackSummary>> {
        load_planner_candidates(&self.conn, filter)
    }

    /// Searches across both `tracks_fts` and `track_mir_fts` ranked by `bm25`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn search_tracks_mir_fts(&self, query: &str, offset: u64, limit: u64) -> Result<TrackPage> {
        search_tracks_mir_fts(&self.conn, query, offset, limit)
    }

    /// Lists analyzed tracks needing MIR backfill below `target_mir_version`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_tracks_needing_mir_backfill(
        &self,
        target_mir_version: u16,
        limit: usize,
    ) -> Result<Vec<BackfillTrackRef>> {
        list_tracks_needing_mir_backfill(&self.conn, target_mir_version, limit)
    }

    /// Lists analyzed tracks lacking `'track'` scope embeddings for `model_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_tracks_needing_embeddings(
        &self,
        model_id: &str,
        priority_playlist_id: Option<i64>,
        limit: usize,
    ) -> Result<Vec<EmbeddingBackfillRef>> {
        list_tracks_needing_embeddings(&self.conn, model_id, priority_playlist_id, limit)
    }

    /// Lists persisted set plans ordered by most recently updated first.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_set_plans(&self) -> Result<Vec<SetPlanRecord>> {
        list_set_plans(&self.conn)
    }

    /// Fetches a set plan and its active revision snapshot.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_set_plan(&self, plan_id: &str) -> Result<Option<SetPlanWithRevision>> {
        get_set_plan(&self.conn, plan_id)
    }

    /// Lists all revisions for `plan_id` in descending revision order.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_set_plan_revisions(&self, plan_id: &str) -> Result<Vec<SetPlanRevisionRecord>> {
        list_set_plan_revisions(&self.conn, plan_id)
    }

    /// Lists persisted chat/tool messages for `plan_id` in chronological order.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_set_plan_messages(&self, plan_id: &str) -> Result<Vec<SetPlanMessageRecord>> {
        list_set_plan_messages(&self.conn, plan_id)
    }

    /// Lists persisted AI traces matching `filter`, ordered newest first.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_ai_traces(
        &self,
        filter: &crate::traces::AiTraceFilter,
    ) -> Result<Vec<crate::traces::AiTraceSummary>> {
        list_ai_traces(&self.conn, filter)
    }

    /// Fetches a single AI trace with its chronologically ordered spans and newest-first feedback.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn get_ai_trace_detail(
        &self,
        trace_id: &str,
    ) -> Result<Option<crate::traces::AiTraceDetail>> {
        get_ai_trace_detail(&self.conn, trace_id)
    }

    /// Lists all user triage feedback rows recorded for `trace_id`, newest first.
    ///
    /// # Errors
    /// Returns [`DbError`] on query or decode failure.
    pub fn list_ai_trace_feedback(
        &self,
        trace_id: &str,
    ) -> Result<Vec<crate::traces::AiTraceFeedbackRecord>> {
        list_ai_trace_feedback(&self.conn, trace_id)
    }
}

pub(crate) const TRACK_SELECT_COLS: &str = "\
    t.id, t.uuid, t.numeric_id, t.file_path, t.file_size, t.mtime_ns, t.audio_hash, t.format, \
    t.title, t.artist, t.album, t.album_artist, t.remixer, t.composer, t.genre, t.label, \
    t.comment, t.isrc, t.year, t.track_number, t.disc_number, t.duration_ms, t.sample_rate_hz, \
    t.channels, t.bitrate_kbps, t.bpm_x100, t.musical_key_id, t.lufs_x100, t.true_peak_x100, \
    t.auto_gain_x100, t.rating, t.color_id, t.play_count, t.date_added, t.artwork_id, \
    t.disable_quantize, t.hot_cue_auto_load, t.anlz_dir, t.anlz_version, t.analyzed_at, \
    t.created_at, t.updated_at";

pub(crate) struct RawTrackRow {
    id: i64,
    uuid: String,
    numeric_id: Option<i64>,
    file_path: String,
    file_size: i64,
    mtime_ns: i64,
    audio_hash: Option<String>,
    format: String,
    title: String,
    artist: String,
    album: Option<String>,
    album_artist: Option<String>,
    remixer: Option<String>,
    composer: Option<String>,
    genre: Option<String>,
    label: Option<String>,
    comment: Option<String>,
    isrc: Option<String>,
    year: Option<i64>,
    track_number: Option<i64>,
    disc_number: Option<i64>,
    duration_ms: i64,
    sample_rate_hz: i64,
    channels: i64,
    bitrate_kbps: Option<i64>,
    bpm_x100: Option<i64>,
    musical_key_id: Option<i64>,
    lufs_x100: Option<i64>,
    true_peak_x100: Option<i64>,
    auto_gain_x100: Option<i64>,
    rating: i64,
    color_id: Option<i64>,
    play_count: i64,
    date_added: Option<String>,
    artwork_id: Option<i64>,
    disable_quantize: i64,
    hot_cue_auto_load: i64,
    anlz_dir: Option<String>,
    anlz_version: Option<i64>,
    analyzed_at: Option<i64>,
    created_at: i64,
    updated_at: i64,
}

pub(crate) fn extract_raw_track_row(row: &Row<'_>) -> rusqlite::Result<RawTrackRow> {
    Ok(RawTrackRow {
        id: row.get(0)?,
        uuid: row.get(1)?,
        numeric_id: row.get(2)?,
        file_path: row.get(3)?,
        file_size: row.get(4)?,
        mtime_ns: row.get(5)?,
        audio_hash: row.get(6)?,
        format: row.get(7)?,
        title: row.get(8)?,
        artist: row.get(9)?,
        album: row.get(10)?,
        album_artist: row.get(11)?,
        remixer: row.get(12)?,
        composer: row.get(13)?,
        genre: row.get(14)?,
        label: row.get(15)?,
        comment: row.get(16)?,
        isrc: row.get(17)?,
        year: row.get(18)?,
        track_number: row.get(19)?,
        disc_number: row.get(20)?,
        duration_ms: row.get(21)?,
        sample_rate_hz: row.get(22)?,
        channels: row.get(23)?,
        bitrate_kbps: row.get(24)?,
        bpm_x100: row.get(25)?,
        musical_key_id: row.get(26)?,
        lufs_x100: row.get(27)?,
        true_peak_x100: row.get(28)?,
        auto_gain_x100: row.get(29)?,
        rating: row.get(30)?,
        color_id: row.get(31)?,
        play_count: row.get(32)?,
        date_added: row.get(33)?,
        artwork_id: row.get(34)?,
        disable_quantize: row.get(35)?,
        hot_cue_auto_load: row.get(36)?,
        anlz_dir: row.get(37)?,
        anlz_version: row.get(38)?,
        analyzed_at: row.get(39)?,
        created_at: row.get(40)?,
        updated_at: row.get(41)?,
    })
}

pub(crate) fn convert_raw_track_row(raw: RawTrackRow) -> Result<TrackRecord> {
    let track_uuid = TrackId::from_str(&raw.uuid).map_err(|err| {
        DbError::DataCorruption(format!("invalid track UUID '{}': {err}", raw.uuid))
    })?;
    let numeric_id = raw
        .numeric_id
        .map(|v| u64::try_from(v).map_err(|_| corrupt_int("numeric_id", v)))
        .transpose()?;
    let file_size_bytes =
        u64::try_from(raw.file_size).map_err(|_| corrupt_int("file_size", raw.file_size))?;
    let audio_hash = raw
        .audio_hash
        .as_deref()
        .map(AudioHash::from_hex)
        .transpose()?;
    let file_format = format_from_db_str(&raw.format)?;
    let year = opt_i64_to_u16("year", raw.year)?;
    let track_number = opt_i64_to_u16("track_number", raw.track_number)?;
    let disc_number = opt_i64_to_u16("disc_number", raw.disc_number)?;
    let duration_ms =
        u32::try_from(raw.duration_ms).map_err(|_| corrupt_int("duration_ms", raw.duration_ms))?;
    let sample_rate_hz = u32::try_from(raw.sample_rate_hz)
        .map_err(|_| corrupt_int("sample_rate_hz", raw.sample_rate_hz))?;
    let channels = u8::try_from(raw.channels).map_err(|_| corrupt_int("channels", raw.channels))?;
    let bitrate_kbps = opt_i64_to_u32("bitrate_kbps", raw.bitrate_kbps)?;
    let bpm_x100 = opt_i64_to_u16("bpm_x100", raw.bpm_x100)?;
    let key = raw
        .musical_key_id
        .map(|v| {
            let idx = u8::try_from(v).map_err(|_| corrupt_int("musical_key_id", v))?;
            MusicalKey::from_index(idx).map_err(DbError::from)
        })
        .transpose()?;
    let lufs_x100 = opt_i64_to_i32("lufs_x100", raw.lufs_x100)?;
    let true_peak_x100 = opt_i64_to_i32("true_peak_x100", raw.true_peak_x100)?;
    let auto_gain_x100 = opt_i64_to_i32("auto_gain_x100", raw.auto_gain_x100)?;
    let rating = u8::try_from(raw.rating).map_err(|_| corrupt_int("rating", raw.rating))?;
    let color_id = raw
        .color_id
        .map(|v| u8::try_from(v).map_err(|_| corrupt_int("color_id", v)))
        .transpose()?;
    let play_count =
        u32::try_from(raw.play_count).map_err(|_| corrupt_int("play_count", raw.play_count))?;
    let anlz_version = opt_i64_to_u32("anlz_version", raw.anlz_version)?;
    let artwork_id_u32 = raw.artwork_id.and_then(|v| u32::try_from(v).ok());

    let metadata = TrackMetadata {
        id: track_uuid,
        numeric_id,
        audio_hash,
        file_path: raw.file_path,
        file_format,
        file_size_bytes,
        title: raw.title,
        artist: raw.artist,
        album: raw.album,
        album_artist: raw.album_artist,
        remixer: raw.remixer,
        composer: raw.composer,
        genre: raw.genre,
        label: raw.label,
        comment: raw.comment,
        isrc: raw.isrc,
        track_number,
        disc_number,
        year,
        duration_ms,
        sample_rate_hz,
        channels,
        bitrate_kbps,
        bpm_x100,
        key,
        rating,
        color_id,
        play_count,
        date_added: raw.date_added,
        artwork_id: artwork_id_u32,
        disable_quantize: raw.disable_quantize != 0,
        hot_cue_auto_load: raw.hot_cue_auto_load != 0,
        analysis_data_path: raw.anlz_dir.clone(),
    };

    Ok(TrackRecord {
        id: raw.id,
        metadata,
        mtime_ns: raw.mtime_ns,
        lufs_x100,
        true_peak_x100,
        auto_gain_x100,
        artwork_id: raw.artwork_id,
        anlz_dir: raw.anlz_dir,
        anlz_version,
        analyzed_at: raw.analyzed_at,
        created_at: raw.created_at,
        updated_at: raw.updated_at,
    })
}

/// Counts total rows in `tracks`.
///
/// # Errors
/// Returns [`DbError::Sqlite`] or [`DbError::DataCorruption`] on failure.
pub fn count_tracks(conn: &Connection) -> Result<u64> {
    let raw: i64 = conn.query_row("SELECT COUNT(*) FROM tracks", [], |row| row.get(0))?;
    u64::try_from(raw).map_err(|_| corrupt_int("track_count", raw))
}

/// Lists tracks with pagination, filters, and allowlisted multi-column sorting.
///
/// # Errors
/// Returns [`DbError`] if executing or decoding the query fails.
pub fn list_tracks(conn: &Connection, query: &TrackQuery) -> Result<TrackPage> {
    let mut conditions: Vec<&'static str> = Vec::new();
    let mut filter_params: Vec<Value> = Vec::new();

    if let Some(genre) = &query.genre {
        conditions.push("LOWER(t.genre) = LOWER(?)");
        filter_params.push(Value::Text(genre.clone()));
    }
    if let Some(min_rating) = query.min_rating {
        conditions.push("t.rating >= ?");
        filter_params.push(Value::Integer(i64::from(min_rating)));
    }
    if let Some((min_bpm, max_bpm)) = query.bpm_range_x100 {
        conditions.push("t.bpm_x100 >= ? AND t.bpm_x100 <= ?");
        filter_params.push(Value::Integer(i64::from(min_bpm)));
        filter_params.push(Value::Integer(i64::from(max_bpm)));
    }
    if let Some(key) = query.key {
        conditions.push("t.musical_key_id = ?");
        filter_params.push(Value::Integer(i64::from(key.index())));
    }
    if query.only_unanalyzed {
        conditions.push("t.analyzed_at IS NULL");
    }

    let where_clause = if conditions.is_empty() {
        String::new()
    } else {
        format!(" WHERE {}", conditions.join(" AND "))
    };

    let count_sql = format!("SELECT COUNT(*) FROM tracks t{where_clause}");
    let total_raw: i64 =
        conn.query_row(&count_sql, params_from_iter(filter_params.iter()), |row| {
            row.get(0)
        })?;
    let total_count =
        u64::try_from(total_raw).map_err(|_| corrupt_int("total_count", total_raw))?;

    let order_clause = build_order_by(&query.sort);
    let select_sql = format!(
        "SELECT {TRACK_SELECT_COLS} FROM tracks t{where_clause} ORDER BY {order_clause} LIMIT ? OFFSET ?"
    );

    let limit_i64 = i64::try_from(query.limit).unwrap_or(i64::MAX);
    let offset_i64 = i64::try_from(query.offset).unwrap_or(i64::MAX);

    let mut page_params = filter_params;
    page_params.push(Value::Integer(limit_i64));
    page_params.push(Value::Integer(offset_i64));

    let mut stmt = conn.prepare(&select_sql)?;
    let raw_rows = stmt.query_map(params_from_iter(page_params.iter()), extract_raw_track_row)?;

    let mut tracks = Vec::new();
    for row_res in raw_rows {
        tracks.push(convert_raw_track_row(row_res?)?);
    }

    Ok(TrackPage {
        tracks,
        total_count,
        offset: query.offset,
        limit: query.limit,
    })
}

fn build_order_by(sort: &[SortSpec]) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(sort.len() + 1);
    let mut has_id = false;
    if sort.is_empty() {
        parts.push("t.artist COLLATE NOCASE ASC".to_owned());
        parts.push("t.title COLLATE NOCASE ASC".to_owned());
    } else {
        for spec in sort {
            if spec.column == TrackSortColumn::Id {
                has_id = true;
            }
            parts.push(format!(
                "t.{} {}",
                spec.column.sql_expr(),
                spec.direction.sql_keyword()
            ));
        }
    }
    if !has_id {
        parts.push("t.id ASC".to_owned());
    }
    parts.join(", ")
}

/// Converts arbitrary user search text into a safe `SQLite` FTS5 prefix-matching query expression.
///
/// Returns `None` when the input contains no searchable alphanumeric tokens.
#[must_use]
pub fn build_safe_fts5_query(input: &str) -> Option<String> {
    let mut tokens = Vec::new();
    for part in input.split_whitespace() {
        if !part.chars().any(char::is_alphanumeric) {
            continue;
        }
        let escaped = part.replace('"', "\"\"");
        tokens.push(format!("\"{escaped}\"*"));
    }
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" "))
    }
}

/// Executes an instant FTS5 full-text search with safe prefix-token sanitization.
///
/// # Errors
/// Returns [`DbError`] if executing or decoding the search query fails.
pub fn search_tracks(conn: &Connection, query: &str, offset: u64, limit: u64) -> Result<TrackPage> {
    let Some(fts_expr) = build_safe_fts5_query(query) else {
        return Ok(TrackPage {
            tracks: Vec::new(),
            total_count: 0,
            offset,
            limit,
        });
    };
    search_tracks_fts_raw(conn, &fts_expr, offset, limit)
}

/// Executes a raw `SQLite` FTS5 `MATCH` expression against `tracks_fts`, ranked by `bm25`.
///
/// # Errors
/// Returns [`DbError::Sqlite`] if `fts_expr` has invalid FTS5 syntax or execution fails.
pub fn search_tracks_fts_raw(
    conn: &Connection,
    fts_expr: &str,
    offset: u64,
    limit: u64,
) -> Result<TrackPage> {
    let trimmed = fts_expr.trim();
    if trimmed.is_empty() {
        return Ok(TrackPage {
            tracks: Vec::new(),
            total_count: 0,
            offset,
            limit,
        });
    }

    let total_raw: i64 = conn.query_row(
        "SELECT COUNT(*) FROM tracks_fts WHERE tracks_fts MATCH ?1",
        params![trimmed],
        |row| row.get(0),
    )?;
    let total_count = u64::try_from(total_raw).map_err(|_| corrupt_int("fts_count", total_raw))?;

    let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
    let offset_i64 = i64::try_from(offset).unwrap_or(i64::MAX);

    let sql = format!(
        "SELECT {TRACK_SELECT_COLS} \
         FROM tracks_fts \
         JOIN tracks t ON t.id = tracks_fts.rowid \
         WHERE tracks_fts MATCH ?1 \
         ORDER BY bm25(tracks_fts), t.id ASC \
         LIMIT ?2 OFFSET ?3"
    );
    let mut stmt = conn.prepare(&sql)?;
    let raw_rows = stmt.query_map(
        params![trimmed, limit_i64, offset_i64],
        extract_raw_track_row,
    )?;

    let mut tracks = Vec::new();
    for row_res in raw_rows {
        tracks.push(convert_raw_track_row(row_res?)?);
    }

    Ok(TrackPage {
        tracks,
        total_count,
        offset,
        limit,
    })
}

/// Fetches a single track by `tracks.id`.
///
/// # Errors
/// Returns [`DbError`] if querying or decoding fails.
pub fn get_track_by_id(conn: &Connection, track_id: i64) -> Result<Option<TrackRecord>> {
    let sql = format!("SELECT {TRACK_SELECT_COLS} FROM tracks t WHERE t.id = ?1");
    let raw = conn
        .query_row(&sql, params![track_id], extract_raw_track_row)
        .optional()?;
    raw.map(convert_raw_track_row).transpose()
}

/// Fetches a single track by `tracks.uuid`.
///
/// # Errors
/// Returns [`DbError`] if querying or decoding fails.
pub fn get_track_by_uuid(conn: &Connection, uuid: TrackId) -> Result<Option<TrackRecord>> {
    let uuid_str = uuid.to_string();
    let sql = format!("SELECT {TRACK_SELECT_COLS} FROM tracks t WHERE t.uuid = ?1");
    let raw = conn
        .query_row(&sql, params![uuid_str], extract_raw_track_row)
        .optional()?;
    raw.map(convert_raw_track_row).transpose()
}

/// Fetches a single track by exact `tracks.file_path`.
///
/// # Errors
/// Returns [`DbError`] if querying or decoding fails.
pub fn get_track_by_path(conn: &Connection, file_path: &str) -> Result<Option<TrackRecord>> {
    let sql = format!("SELECT {TRACK_SELECT_COLS} FROM tracks t WHERE t.file_path = ?1");
    let raw = conn
        .query_row(&sql, params![file_path], extract_raw_track_row)
        .optional()?;
    raw.map(convert_raw_track_row).transpose()
}

/// Fetches the complete track detail (metadata + beatgrid + all cues) by `tracks.id`.
///
/// # Errors
/// Returns [`DbError`] if reading any related rows fails.
pub fn get_track_detail(conn: &Connection, track_id: i64) -> Result<Option<TrackDetail>> {
    let Some(track) = get_track_by_id(conn, track_id)? else {
        return Ok(None);
    };
    let beat_grid = get_beat_grid(conn, track.id)?;
    let cues = get_track_cues(conn, track.id)?;
    Ok(Some(TrackDetail {
        track,
        beat_grid,
        cues,
    }))
}

/// Fetches the complete track detail by `tracks.uuid`.
///
/// # Errors
/// Returns [`DbError`] if reading any related rows fails.
pub fn get_track_detail_by_uuid(conn: &Connection, uuid: TrackId) -> Result<Option<TrackDetail>> {
    let Some(track) = get_track_by_uuid(conn, uuid)? else {
        return Ok(None);
    };
    let beat_grid = get_beat_grid(conn, track.id)?;
    let cues = get_track_cues(conn, track.id)?;
    Ok(Some(TrackDetail {
        track,
        beat_grid,
        cues,
    }))
}

/// Fetches a track's beatgrid (`beat_grids` + ordered `beat_entries`), if present.
///
/// # Errors
/// Returns [`DbError`] if reading or validating beatgrid entries fails.
pub fn get_beat_grid(conn: &Connection, track_id: i64) -> Result<Option<BeatGrid>> {
    let header: Option<(i64, i64, i64)> = conn
        .query_row(
            "SELECT mode, beat_adjust_offset, beat_num_offset FROM beat_grids WHERE track_id = ?1",
            params![track_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()?;

    let Some((mode_raw, adjust_raw, num_offset_raw)) = header else {
        return Ok(None);
    };

    let mode_byte = u8::try_from(mode_raw).map_err(|_| corrupt_int("beat_grids.mode", mode_raw))?;
    let mode = BeatAnalysisMode::from_pqt2_byte(mode_byte);
    let beat_adjust_offset = i16::try_from(adjust_raw)
        .map_err(|_| corrupt_int("beat_grids.beat_adjust_offset", adjust_raw))?;
    let beat_num_offset = u32::try_from(num_offset_raw)
        .map_err(|_| corrupt_int("beat_grids.beat_num_offset", num_offset_raw))?;

    let mut stmt = conn.prepare(
        "SELECT beat_num, bpm_x100, time_ms, time_us \
         FROM beat_entries \
         WHERE track_id = ?1 \
         ORDER BY beat_index ASC",
    )?;
    let rows = stmt.query_map(params![track_id], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, i64>(1)?,
            row.get::<_, i64>(2)?,
            row.get::<_, i64>(3)?,
        ))
    })?;

    let mut entries = Vec::new();
    for row_res in rows {
        let (bn, bpm, ms, us) = row_res?;
        let beat_num = u16::try_from(bn).map_err(|_| corrupt_int("beat_entries.beat_num", bn))?;
        let bpm_x100 = u16::try_from(bpm).map_err(|_| corrupt_int("beat_entries.bpm_x100", bpm))?;
        let time_ms = u32::try_from(ms).map_err(|_| corrupt_int("beat_entries.time_ms", ms))?;
        let time_micros = u16::try_from(us).map_err(|_| corrupt_int("beat_entries.time_us", us))?;
        entries.push(BeatEntry::new(beat_num, bpm_x100, time_ms, time_micros)?);
    }

    let grid = BeatGrid {
        mode,
        beat_adjust_offset,
        beat_num_offset,
        entries,
    };
    grid.validate()?;
    Ok(Some(grid))
}

/// Fetches the persisted `pqtz_checksum` stored in `beat_grids` for `track_id`, if present.
///
/// # Errors
/// Returns [`DbError`] on query or conversion failure.
pub fn get_beat_grid_checksum(conn: &Connection, track_id: i64) -> Result<Option<u32>> {
    let raw: Option<i64> = conn
        .query_row(
            "SELECT pqtz_checksum FROM beat_grids WHERE track_id = ?1",
            params![track_id],
            |row| row.get(0),
        )
        .optional()?;
    raw.map(|v| u32::try_from(v).map_err(|_| corrupt_int("beat_grids.pqtz_checksum", v)))
        .transpose()
}

struct RawCueRow {
    id: i64,
    track_id: i64,
    slot: i64,
    is_active_loop: i64,
    in_ms: i64,
    in_us: i64,
    out_ms: Option<i64>,
    out_us: i64,
    loop_numerator: Option<i64>,
    loop_denominator: Option<i64>,
    has_color: i64,
    color_id: Option<i64>,
    color_table_index: Option<i64>,
    r: Option<i64>,
    g: Option<i64>,
    b: Option<i64>,
    comment: String,
    in_seek_info: Option<String>,
    out_seek_info: Option<String>,
    in_mpeg_frame: Option<i64>,
    out_mpeg_frame: Option<i64>,
    in_mpeg_abs: Option<i64>,
    out_mpeg_abs: Option<i64>,
    created_at: i64,
    updated_at: i64,
}

fn extract_raw_cue_row(row: &Row<'_>) -> rusqlite::Result<RawCueRow> {
    Ok(RawCueRow {
        id: row.get(0)?,
        track_id: row.get(1)?,
        slot: row.get(2)?,
        is_active_loop: row.get(3)?,
        in_ms: row.get(4)?,
        in_us: row.get(5)?,
        out_ms: row.get(6)?,
        out_us: row.get(7)?,
        loop_numerator: row.get(8)?,
        loop_denominator: row.get(9)?,
        has_color: row.get(10)?,
        color_id: row.get(11)?,
        color_table_index: row.get(12)?,
        r: row.get(13)?,
        g: row.get(14)?,
        b: row.get(15)?,
        comment: row.get(16)?,
        in_seek_info: row.get(17)?,
        out_seek_info: row.get(18)?,
        in_mpeg_frame: row.get(19)?,
        out_mpeg_frame: row.get(20)?,
        in_mpeg_abs: row.get(21)?,
        out_mpeg_abs: row.get(22)?,
        created_at: row.get(23)?,
        updated_at: row.get(24)?,
    })
}

fn convert_raw_cue_row(raw: RawCueRow) -> Result<CueRecord> {
    let slot = if raw.slot < 0 {
        CueSlot::Memory
    } else {
        let idx = u8::try_from(raw.slot).map_err(|_| corrupt_int("cues.slot", raw.slot))?;
        CueSlot::hot(idx)?
    };
    let in_time_ms = u32::try_from(raw.in_ms).map_err(|_| corrupt_int("cues.in_ms", raw.in_ms))?;
    let in_time_micros =
        u16::try_from(raw.in_us).map_err(|_| corrupt_int("cues.in_us", raw.in_us))?;
    let out_time_ms = opt_i64_to_u32("cues.out_ms", raw.out_ms)?;
    let out_time_micros =
        u16::try_from(raw.out_us).map_err(|_| corrupt_int("cues.out_us", raw.out_us))?;

    let loop_fraction = match (raw.loop_numerator, raw.loop_denominator) {
        (Some(num), Some(den)) => {
            let n = u16::try_from(num).map_err(|_| corrupt_int("cues.loop_numerator", num))?;
            let d = u16::try_from(den).map_err(|_| corrupt_int("cues.loop_denominator", den))?;
            Some(LoopFraction::new(n, d)?)
        }
        (None, None) => None,
        _ => {
            return Err(DbError::DataCorruption(
                "partial loop_numerator / loop_denominator in cues row".to_owned(),
            ));
        }
    };

    let color = decode_raw_cue_color(&raw)?;
    let in_seek_info = raw
        .in_seek_info
        .as_deref()
        .map(CueSeekInfo::from_csv)
        .transpose()?;
    let out_seek_info = raw
        .out_seek_info
        .as_deref()
        .map(CueSeekInfo::from_csv)
        .transpose()?;
    let mpeg_info = decode_raw_cue_mpeg(&raw)?;

    let cue = Cue {
        slot,
        is_active_loop: raw.is_active_loop != 0,
        in_time_ms,
        in_time_us: in_time_micros,
        out_time_ms,
        out_time_us: out_time_micros,
        color,
        comment: raw.comment,
        loop_fraction,
        in_seek_info,
        out_seek_info,
        mpeg_info,
    };
    cue.validate()?;

    Ok(CueRecord {
        id: raw.id,
        track_id: raw.track_id,
        cue,
        created_at: raw.created_at,
        updated_at: raw.updated_at,
    })
}

fn decode_raw_cue_color(raw: &RawCueRow) -> Result<Option<CueColor>> {
    if raw.has_color == 0 {
        return Ok(None);
    }
    let cid = raw
        .color_id
        .map(|v| u8::try_from(v).map_err(|_| corrupt_int("cues.color_id", v)))
        .transpose()?
        .unwrap_or(0);
    let cti = raw
        .color_table_index
        .map(|v| u8::try_from(v).map_err(|_| corrupt_int("cues.color_table_index", v)))
        .transpose()?;
    let r = raw
        .r
        .map(|v| u8::try_from(v).map_err(|_| corrupt_int("cues.r", v)))
        .transpose()?
        .unwrap_or(0);
    let g = raw
        .g
        .map(|v| u8::try_from(v).map_err(|_| corrupt_int("cues.g", v)))
        .transpose()?
        .unwrap_or(0);
    let b = raw
        .b
        .map(|v| u8::try_from(v).map_err(|_| corrupt_int("cues.b", v)))
        .transpose()?
        .unwrap_or(0);
    Ok(Some(CueColor {
        color_id: cid,
        color_table_index: cti,
        r,
        g,
        b,
    }))
}

fn decode_raw_cue_mpeg(raw: &RawCueRow) -> Result<Option<CueMpegInfo>> {
    match (
        raw.in_mpeg_frame,
        raw.out_mpeg_frame,
        raw.in_mpeg_abs,
        raw.out_mpeg_abs,
    ) {
        (Some(ifrm), Some(ofrm), Some(iabs), Some(oabs)) => Ok(Some(CueMpegInfo {
            in_mpeg_frame: u32::try_from(ifrm)
                .map_err(|_| corrupt_int("cues.in_mpeg_frame", ifrm))?,
            out_mpeg_frame: u32::try_from(ofrm)
                .map_err(|_| corrupt_int("cues.out_mpeg_frame", ofrm))?,
            in_mpeg_abs: u32::try_from(iabs).map_err(|_| corrupt_int("cues.in_mpeg_abs", iabs))?,
            out_mpeg_abs: u32::try_from(oabs)
                .map_err(|_| corrupt_int("cues.out_mpeg_abs", oabs))?,
        })),
        (None, None, None, None) => Ok(None),
        _ => Err(DbError::DataCorruption(
            "partial MPEG seek fields in cues row".to_owned(),
        )),
    }
}

/// Fetches all cues and loops belonging to `track_id`, ordered with memory cues chronologically
/// first followed by hot cues A–P in pad order.
///
/// # Errors
/// Returns [`DbError`] if querying or decoding cues fails.
pub fn get_track_cues(conn: &Connection, track_id: i64) -> Result<Vec<CueRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, track_id, slot, is_active_loop, in_ms, in_us, out_ms, out_us, \
                loop_numerator, loop_denominator, has_color, color_id, color_table_index, \
                r, g, b, comment, in_seek_info, out_seek_info, in_mpeg_frame, out_mpeg_frame, \
                in_mpeg_abs, out_mpeg_abs, created_at, updated_at \
         FROM cues \
         WHERE track_id = ?1 \
         ORDER BY CASE WHEN slot < 0 THEN 0 ELSE 1 END ASC, slot ASC, in_ms ASC, in_us ASC, id ASC",
    )?;
    let rows = stmt.query_map(params![track_id], extract_raw_cue_row)?;
    let mut cues = Vec::new();
    for row_res in rows {
        cues.push(convert_raw_cue_row(row_res?)?);
    }
    Ok(cues)
}

struct RawArtworkRow {
    id: i64,
    hash: String,
    mime_type: String,
    bytes: Option<Vec<u8>>,
    local_path: Option<String>,
    width: i64,
    height: i64,
    created_at: i64,
}

fn extract_raw_artwork_row(row: &Row<'_>) -> rusqlite::Result<RawArtworkRow> {
    Ok(RawArtworkRow {
        id: row.get(0)?,
        hash: row.get(1)?,
        mime_type: row.get(2)?,
        bytes: row.get(3)?,
        local_path: row.get(4)?,
        width: row.get(5)?,
        height: row.get(6)?,
        created_at: row.get(7)?,
    })
}

fn convert_raw_artwork_row(raw: RawArtworkRow) -> Result<ArtworkRecord> {
    let width = u32::try_from(raw.width).map_err(|_| corrupt_int("artwork.width", raw.width))?;
    let height =
        u32::try_from(raw.height).map_err(|_| corrupt_int("artwork.height", raw.height))?;
    Ok(ArtworkRecord {
        id: raw.id,
        hash: raw.hash,
        mime_type: raw.mime_type,
        bytes: raw.bytes,
        local_path: raw.local_path,
        width,
        height,
        created_at: raw.created_at,
    })
}

/// Fetches an artwork row by `artwork.id`.
///
/// # Errors
/// Returns [`DbError`] if querying or decoding fails.
pub fn get_artwork(conn: &Connection, artwork_id: i64) -> Result<Option<ArtworkRecord>> {
    let raw = conn
        .query_row(
            "SELECT id, hash, mime_type, bytes, local_path, width, height, created_at \
             FROM artwork WHERE id = ?1",
            params![artwork_id],
            extract_raw_artwork_row,
        )
        .optional()?;
    raw.map(convert_raw_artwork_row).transpose()
}

/// Fetches an artwork row by its unique deduplication `hash`.
///
/// # Errors
/// Returns [`DbError`] if querying or decoding fails.
pub fn get_artwork_by_hash(conn: &Connection, hash: &str) -> Result<Option<ArtworkRecord>> {
    let raw = conn
        .query_row(
            "SELECT id, hash, mime_type, bytes, local_path, width, height, created_at \
             FROM artwork WHERE hash = ?1",
            params![hash],
            extract_raw_artwork_row,
        )
        .optional()?;
    raw.map(convert_raw_artwork_row).transpose()
}

/// Lists all artwork rows that still store inline `BLOB` payloads (`bytes IS NOT NULL`).
///
/// Used on startup to migrate legacy inline blobs into the external `artwork_cache/` directory and
/// compact `opendj.db`.
///
/// # Errors
/// Returns [`DbError`] if querying or decoding fails.
pub fn list_inline_artwork(conn: &Connection) -> Result<Vec<ArtworkRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, hash, mime_type, bytes, local_path, width, height, created_at \
         FROM artwork WHERE bytes IS NOT NULL ORDER BY id ASC",
    )?;
    let rows = stmt.query_map([], extract_raw_artwork_row)?;
    let mut out = Vec::new();
    for row_res in rows {
        out.push(convert_raw_artwork_row(row_res?)?);
    }
    Ok(out)
}

struct RawPlaylistRow {
    id: i64,
    parent_id: Option<i64>,
    name: String,
    is_folder: i64,
    sort_order: i64,
    created_at: i64,
    updated_at: i64,
}

fn extract_raw_playlist_row(row: &Row<'_>) -> rusqlite::Result<RawPlaylistRow> {
    Ok(RawPlaylistRow {
        id: row.get(0)?,
        parent_id: row.get(1)?,
        name: row.get(2)?,
        is_folder: row.get(3)?,
        sort_order: row.get(4)?,
        created_at: row.get(5)?,
        updated_at: row.get(6)?,
    })
}

fn convert_raw_playlist_row(raw: RawPlaylistRow) -> Result<PlaylistRecord> {
    let sort_order = i32::try_from(raw.sort_order)
        .map_err(|_| corrupt_int("playlists.sort_order", raw.sort_order))?;
    Ok(PlaylistRecord {
        id: raw.id,
        parent_id: raw.parent_id,
        name: raw.name,
        is_folder: raw.is_folder != 0,
        sort_order,
        created_at: raw.created_at,
        updated_at: raw.updated_at,
    })
}

/// Fetches a single playlist or folder record by `playlists.id`.
///
/// # Errors
/// Returns [`DbError`] on query or conversion failure.
pub fn get_playlist(conn: &Connection, playlist_id: i64) -> Result<Option<PlaylistRecord>> {
    let raw = conn
        .query_row(
            "SELECT id, parent_id, name, is_folder, sort_order, created_at, updated_at \
             FROM playlists WHERE id = ?1",
            params![playlist_id],
            extract_raw_playlist_row,
        )
        .optional()?;
    raw.map(convert_raw_playlist_row).transpose()
}

/// Returns the complete recursive folder/playlist tree ordered by `(sort_order, id)`.
///
/// # Errors
/// Returns [`DbError`] if reading playlists or track counts fails.
pub fn playlist_tree(conn: &Connection) -> Result<Vec<PlaylistTreeNode>> {
    let all = load_all_playlists(conn)?;
    let counts = load_playlist_track_counts(conn)?;

    let mut by_parent: HashMap<Option<i64>, Vec<PlaylistRecord>> = HashMap::new();
    for pl in all {
        by_parent.entry(pl.parent_id).or_default().push(pl);
    }

    let mut visited = HashSet::new();
    Ok(build_tree_nodes(None, &by_parent, &counts, &mut visited))
}

fn build_tree_nodes(
    parent_id: Option<i64>,
    by_parent: &HashMap<Option<i64>, Vec<PlaylistRecord>>,
    counts: &HashMap<i64, u64>,
    visited: &mut HashSet<i64>,
) -> Vec<PlaylistTreeNode> {
    let Some(siblings) = by_parent.get(&parent_id) else {
        return Vec::new();
    };
    let mut nodes = Vec::with_capacity(siblings.len());
    for pl in siblings {
        if !visited.insert(pl.id) {
            continue;
        }
        let children = if pl.is_folder {
            build_tree_nodes(Some(pl.id), by_parent, counts, visited)
        } else {
            Vec::new()
        };
        let track_count = if pl.is_folder {
            children.iter().map(|c| c.track_count).sum()
        } else {
            counts.get(&pl.id).copied().unwrap_or(0)
        };
        nodes.push(PlaylistTreeNode {
            playlist: pl.clone(),
            track_count,
            children,
        });
    }
    nodes
}

/// Returns the playlist hierarchy directly as [`opendj_core::PlaylistNode`]s (for USB/XML export).
///
/// # Errors
/// Returns [`DbError`] if querying playlists or membership fails.
pub fn playlist_tree_core(conn: &Connection) -> Result<Vec<PlaylistNode>> {
    let all = load_all_playlists(conn)?;
    let mut tracks_by_playlist: HashMap<i64, Vec<TrackId>> = HashMap::new();
    {
        let mut stmt = conn.prepare(
            "SELECT pt.playlist_id, t.uuid \
             FROM playlist_tracks pt \
             JOIN tracks t ON t.id = pt.track_id \
             ORDER BY pt.playlist_id ASC, pt.position ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
        })?;
        for row_res in rows {
            let (pl_id, uuid_str) = row_res?;
            let tid = TrackId::from_str(&uuid_str).map_err(|err| {
                DbError::DataCorruption(format!("invalid track UUID '{uuid_str}': {err}"))
            })?;
            tracks_by_playlist.entry(pl_id).or_default().push(tid);
        }
    }

    let mut by_parent: HashMap<Option<i64>, Vec<PlaylistRecord>> = HashMap::new();
    for pl in all {
        by_parent.entry(pl.parent_id).or_default().push(pl);
    }

    let mut visited = HashSet::new();
    build_core_nodes(None, &by_parent, &tracks_by_playlist, &mut visited)
}

fn build_core_nodes(
    parent_id: Option<i64>,
    by_parent: &HashMap<Option<i64>, Vec<PlaylistRecord>>,
    tracks_by_playlist: &HashMap<i64, Vec<TrackId>>,
    visited: &mut HashSet<i64>,
) -> Result<Vec<PlaylistNode>> {
    let Some(siblings) = by_parent.get(&parent_id) else {
        return Ok(Vec::new());
    };
    let mut nodes = Vec::with_capacity(siblings.len());
    for pl in siblings {
        if !visited.insert(pl.id) {
            continue;
        }
        let id_u32 = u32::try_from(pl.id).map_err(|_| corrupt_int("playlists.id", pl.id))?;
        if pl.is_folder {
            let children = build_core_nodes(Some(pl.id), by_parent, tracks_by_playlist, visited)?;
            nodes.push(PlaylistNode::Folder {
                id: id_u32,
                name: pl.name.clone(),
                children,
            });
        } else {
            let track_ids = tracks_by_playlist.get(&pl.id).cloned().unwrap_or_default();
            nodes.push(PlaylistNode::Playlist {
                id: id_u32,
                name: pl.name.clone(),
                track_ids,
            });
        }
    }
    Ok(nodes)
}

/// Fetches all tracks belonging to `playlist_id` in ascending `position` order.
///
/// # Errors
/// Returns [`DbError`] if querying or decoding fails.
pub fn playlist_tracks(conn: &Connection, playlist_id: i64) -> Result<Vec<PlaylistTrackEntry>> {
    let sql = format!(
        "SELECT {TRACK_SELECT_COLS}, pt.position, pt.added_at \
         FROM playlist_tracks pt \
         JOIN tracks t ON t.id = pt.track_id \
         WHERE pt.playlist_id = ?1 \
         ORDER BY pt.position ASC"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![playlist_id], |row| {
        let raw_track = extract_raw_track_row(row)?;
        let position: i64 = row.get(42)?;
        let added_at: i64 = row.get(43)?;
        Ok((raw_track, position, added_at))
    })?;

    let mut entries = Vec::new();
    for row_res in rows {
        let (raw_track, pos_raw, added_at) = row_res?;
        let track = convert_raw_track_row(raw_track)?;
        let position =
            u32::try_from(pos_raw).map_err(|_| corrupt_int("playlist_tracks.position", pos_raw))?;
        entries.push(PlaylistTrackEntry {
            position,
            track,
            added_at,
        });
    }
    Ok(entries)
}

/// Loads `(file_path -> FileStatEntry)` across all tracks in one sequential scan for O(1)
/// incremental folder scanning.
///
/// # Errors
/// Returns [`DbError`] if querying or decoding stored stat columns fails.
pub fn file_stats_map(conn: &Connection) -> Result<HashMap<String, FileStatEntry>> {
    let mut stmt =
        conn.prepare("SELECT id, uuid, file_path, file_size, mtime_ns, audio_hash FROM tracks")?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, i64>(3)?,
            row.get::<_, i64>(4)?,
            row.get::<_, Option<String>>(5)?,
        ))
    })?;

    let mut map = HashMap::new();
    for row_res in rows {
        let (track_id, uuid_str, file_path, size_raw, mtime_ns, hash_opt) = row_res?;
        let uuid = TrackId::from_str(&uuid_str).map_err(|err| {
            DbError::DataCorruption(format!("invalid track UUID '{uuid_str}': {err}"))
        })?;
        let file_size =
            u64::try_from(size_raw).map_err(|_| corrupt_int("tracks.file_size", size_raw))?;
        let audio_hash = hash_opt.as_deref().map(AudioHash::from_hex).transpose()?;
        map.insert(
            file_path,
            FileStatEntry {
                track_id,
                uuid,
                file_size,
                mtime_ns,
                audio_hash,
            },
        );
    }
    Ok(map)
}

fn load_all_playlists(conn: &Connection) -> Result<Vec<PlaylistRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, parent_id, name, is_folder, sort_order, created_at, updated_at \
         FROM playlists \
         ORDER BY sort_order ASC, id ASC",
    )?;
    let rows = stmt.query_map([], extract_raw_playlist_row)?;
    let mut out = Vec::new();
    for row_res in rows {
        out.push(convert_raw_playlist_row(row_res?)?);
    }
    Ok(out)
}

fn load_playlist_track_counts(conn: &Connection) -> Result<HashMap<i64, u64>> {
    let mut stmt =
        conn.prepare("SELECT playlist_id, COUNT(*) FROM playlist_tracks GROUP BY playlist_id")?;
    let rows = stmt.query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)))?;
    let mut counts = HashMap::new();
    for row_res in rows {
        let (playlist_id, count_raw) = row_res?;
        let count =
            u64::try_from(count_raw).map_err(|_| corrupt_int("playlist_track_count", count_raw))?;
        counts.insert(playlist_id, count);
    }
    Ok(counts)
}

pub(crate) fn corrupt_int(column: &str, value: i64) -> DbError {
    DbError::DataCorruption(format!("integer out of range for {column}: {value}"))
}

pub(crate) fn opt_i64_to_u16(column: &str, value: Option<i64>) -> Result<Option<u16>> {
    value
        .map(|v| u16::try_from(v).map_err(|_| corrupt_int(column, v)))
        .transpose()
}

fn opt_i64_to_u32(column: &str, value: Option<i64>) -> Result<Option<u32>> {
    value
        .map(|v| u32::try_from(v).map_err(|_| corrupt_int(column, v)))
        .transpose()
}

pub(crate) fn opt_i64_to_i32(column: &str, value: Option<i64>) -> Result<Option<i32>> {
    value
        .map(|v| i32::try_from(v).map_err(|_| corrupt_int(column, v)))
        .transpose()
}
