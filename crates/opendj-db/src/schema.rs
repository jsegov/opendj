//! `SQLite` 3 WAL connection PRAGMA configuration and DDL schema definitions for `opendj.db`.

use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use crate::Result;

/// Latest schema migration version implemented by this crate.
pub const CURRENT_SCHEMA_VERSION: u32 = 3;

/// Connection PRAGMAs applied to every `opendj.db` connection.
///
/// `busy_timeout` is configured first so concurrent connections waiting on a brief WAL
/// initialization or checkpoint retry cleanly instead of immediately failing with `SQLITE_BUSY`.
/// `mmap_size = 268435456` (256 MiB) accelerates sequential vector hydration across 4 KB pages
/// with zero schema bloat.
pub const CONNECTION_PRAGMAS_SQL: &str = "\
PRAGMA busy_timeout = 5000;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA cache_size = -65536;
PRAGMA temp_store = MEMORY;
PRAGMA mmap_size = 268435456;
PRAGMA foreign_keys = ON;
";

/// Snapshot of the active `SQLite` PRAGMA settings observed on a connection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PragmaStatus {
    /// Active journal mode (lowercase, e.g. `"wal"` for file-backed DBs or `"memory"`).
    pub journal_mode: String,
    /// `PRAGMA synchronous` numeric code (`1` = `NORMAL`).
    pub synchronous: i64,
    /// `PRAGMA cache_size` value (`-65536` = 64 MiB page cache).
    pub cache_size: i64,
    /// `PRAGMA temp_store` numeric code (`2` = `MEMORY`).
    pub temp_store: i64,
    /// `PRAGMA foreign_keys` toggle (`1` = `ON`).
    pub foreign_keys: i64,
    /// `PRAGMA busy_timeout` duration in milliseconds (`5000`).
    pub busy_timeout: i64,
}

/// Applies the required WAL, cache, temp-store, foreign-key, and busy-timeout PRAGMAs to `conn`.
///
/// # Errors
/// Returns [`crate::DbError::Sqlite`] if any PRAGMA statement fails.
pub fn configure_connection(conn: &Connection) -> Result<()> {
    conn.execute_batch(CONNECTION_PRAGMAS_SQL)?;
    Ok(())
}

/// Queries the effective PRAGMA values configured on `conn`.
///
/// # Errors
/// Returns [`crate::DbError::Sqlite`] if querying any PRAGMA fails.
pub fn read_pragma_status(conn: &Connection) -> Result<PragmaStatus> {
    let journal_mode: String = conn.pragma_query_value(None, "journal_mode", |row| row.get(0))?;
    let synchronous: i64 = conn.pragma_query_value(None, "synchronous", |row| row.get(0))?;
    let cache_size: i64 = conn.pragma_query_value(None, "cache_size", |row| row.get(0))?;
    let temp_store: i64 = conn.pragma_query_value(None, "temp_store", |row| row.get(0))?;
    let foreign_keys: i64 = conn.pragma_query_value(None, "foreign_keys", |row| row.get(0))?;
    let busy_timeout: i64 = conn.pragma_query_value(None, "busy_timeout", |row| row.get(0))?;

    Ok(PragmaStatus {
        journal_mode: journal_mode.to_ascii_lowercase(),
        synchronous,
        cache_size,
        temp_store,
        foreign_keys,
        busy_timeout,
    })
}

/// Initial schema migration (`v1`): `artwork`, `tracks`, `tracks_fts` + triggers, `beat_grids`,
/// `beat_entries`, `cues`, `playlists`, and `playlist_tracks`.
pub const V1_INITIAL_SCHEMA: &str = r"
CREATE TABLE artwork (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    hash        TEXT    NOT NULL UNIQUE,
    mime_type   TEXT    NOT NULL,
    bytes       BLOB,
    local_path  TEXT,
    width       INTEGER NOT NULL DEFAULT 0 CHECK (width >= 0),
    height      INTEGER NOT NULL DEFAULT 0 CHECK (height >= 0),
    created_at  INTEGER NOT NULL,
    CHECK (bytes IS NOT NULL OR local_path IS NOT NULL)
);

CREATE TABLE tracks (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid              TEXT    NOT NULL UNIQUE,
    numeric_id        INTEGER,
    file_path         TEXT    NOT NULL UNIQUE,
    file_size         INTEGER NOT NULL DEFAULT 0 CHECK (file_size >= 0),
    mtime_ns          INTEGER NOT NULL DEFAULT 0,
    audio_hash        TEXT,
    format            TEXT    NOT NULL,
    title             TEXT    NOT NULL DEFAULT '',
    artist            TEXT    NOT NULL DEFAULT '',
    album             TEXT,
    album_artist      TEXT,
    remixer           TEXT,
    composer          TEXT,
    genre             TEXT,
    label             TEXT,
    comment           TEXT,
    isrc              TEXT,
    year              INTEGER CHECK (year IS NULL OR year >= 0),
    track_number      INTEGER CHECK (track_number IS NULL OR track_number >= 0),
    disc_number       INTEGER CHECK (disc_number IS NULL OR disc_number >= 0),
    duration_ms       INTEGER NOT NULL DEFAULT 0 CHECK (duration_ms >= 0),
    sample_rate_hz    INTEGER NOT NULL DEFAULT 0 CHECK (sample_rate_hz >= 0),
    channels          INTEGER NOT NULL DEFAULT 2 CHECK (channels >= 0),
    bitrate_kbps      INTEGER CHECK (bitrate_kbps IS NULL OR bitrate_kbps >= 0),
    bpm_x100          INTEGER CHECK (bpm_x100 IS NULL OR bpm_x100 >= 0),
    musical_key_id    INTEGER CHECK (musical_key_id IS NULL OR (musical_key_id >= 0 AND musical_key_id <= 23)),
    lufs_x100         INTEGER,
    true_peak_x100    INTEGER,
    auto_gain_x100    INTEGER,
    rating            INTEGER NOT NULL DEFAULT 0 CHECK (rating >= 0 AND rating <= 5),
    color_id          INTEGER CHECK (color_id IS NULL OR (color_id >= 0 AND color_id <= 8)),
    play_count        INTEGER NOT NULL DEFAULT 0 CHECK (play_count >= 0),
    date_added        TEXT,
    artwork_id        INTEGER REFERENCES artwork(id) ON DELETE SET NULL,
    disable_quantize  INTEGER NOT NULL DEFAULT 0 CHECK (disable_quantize IN (0, 1)),
    hot_cue_auto_load INTEGER NOT NULL DEFAULT 1 CHECK (hot_cue_auto_load IN (0, 1)),
    anlz_dir          TEXT,
    anlz_version      INTEGER CHECK (anlz_version IS NULL OR anlz_version >= 0),
    analyzed_at       INTEGER,
    created_at        INTEGER NOT NULL,
    updated_at        INTEGER NOT NULL
);

CREATE INDEX idx_tracks_artist_title ON tracks(artist COLLATE NOCASE, title COLLATE NOCASE);
CREATE INDEX idx_tracks_title        ON tracks(title COLLATE NOCASE);
CREATE INDEX idx_tracks_album        ON tracks(album COLLATE NOCASE);
CREATE INDEX idx_tracks_genre        ON tracks(genre COLLATE NOCASE);
CREATE INDEX idx_tracks_bpm          ON tracks(bpm_x100);
CREATE INDEX idx_tracks_key          ON tracks(musical_key_id);
CREATE INDEX idx_tracks_rating       ON tracks(rating);
CREATE INDEX idx_tracks_created_at   ON tracks(created_at);
CREATE INDEX idx_tracks_audio_hash   ON tracks(audio_hash);
CREATE INDEX idx_tracks_artwork_id   ON tracks(artwork_id);
CREATE INDEX idx_tracks_numeric_id   ON tracks(numeric_id);

CREATE VIRTUAL TABLE tracks_fts USING fts5(
    title,
    artist,
    album,
    genre,
    label,
    comment,
    content='tracks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER tracks_ai AFTER INSERT ON tracks BEGIN
    INSERT INTO tracks_fts(rowid, title, artist, album, genre, label, comment)
    VALUES (new.id, new.title, new.artist, new.album, new.genre, new.label, new.comment);
END;

CREATE TRIGGER tracks_ad AFTER DELETE ON tracks BEGIN
    INSERT INTO tracks_fts(tracks_fts, rowid, title, artist, album, genre, label, comment)
    VALUES ('delete', old.id, old.title, old.artist, old.album, old.genre, old.label, old.comment);
END;

CREATE TRIGGER tracks_au AFTER UPDATE OF title, artist, album, genre, label, comment ON tracks BEGIN
    INSERT INTO tracks_fts(tracks_fts, rowid, title, artist, album, genre, label, comment)
    VALUES ('delete', old.id, old.title, old.artist, old.album, old.genre, old.label, old.comment);
    INSERT INTO tracks_fts(rowid, title, artist, album, genre, label, comment)
    VALUES (new.id, new.title, new.artist, new.album, new.genre, new.label, new.comment);
END;

CREATE TABLE beat_grids (
    track_id            INTEGER PRIMARY KEY NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    mode                INTEGER NOT NULL DEFAULT 1 CHECK (mode IN (1, 2)),
    beat_adjust_offset  INTEGER NOT NULL DEFAULT 0,
    beat_num_offset     INTEGER NOT NULL DEFAULT 0 CHECK (beat_num_offset >= 0),
    pqtz_checksum       INTEGER NOT NULL DEFAULT 0 CHECK (pqtz_checksum >= 0),
    updated_at          INTEGER NOT NULL
);

CREATE TABLE beat_entries (
    track_id    INTEGER NOT NULL REFERENCES beat_grids(track_id) ON DELETE CASCADE,
    beat_index  INTEGER NOT NULL CHECK (beat_index >= 0),
    beat_num    INTEGER NOT NULL CHECK (beat_num >= 1 AND beat_num <= 4),
    bpm_x100    INTEGER NOT NULL CHECK (bpm_x100 >= 0),
    time_ms     INTEGER NOT NULL CHECK (time_ms >= 0),
    time_us     INTEGER NOT NULL DEFAULT 0 CHECK (time_us >= 0 AND time_us <= 999),
    PRIMARY KEY (track_id, beat_index)
) WITHOUT ROWID;

CREATE TABLE cues (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id            INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    slot                INTEGER NOT NULL CHECK (slot >= -1 AND slot <= 15),
    is_active_loop      INTEGER NOT NULL DEFAULT 0 CHECK (is_active_loop IN (0, 1)),
    in_ms               INTEGER NOT NULL CHECK (in_ms >= 0),
    in_us               INTEGER NOT NULL DEFAULT 0 CHECK (in_us >= 0 AND in_us <= 999),
    out_ms              INTEGER CHECK (out_ms IS NULL OR out_ms >= 0),
    out_us              INTEGER NOT NULL DEFAULT 0 CHECK (out_us >= 0 AND out_us <= 999),
    loop_numerator      INTEGER CHECK (loop_numerator IS NULL OR loop_numerator >= 0),
    loop_denominator    INTEGER CHECK (loop_denominator IS NULL OR loop_denominator >= 1),
    has_color           INTEGER NOT NULL DEFAULT 0 CHECK (has_color IN (0, 1)),
    color_id            INTEGER CHECK (color_id IS NULL OR (color_id >= 0 AND color_id <= 8)),
    color_table_index   INTEGER CHECK (color_table_index IS NULL OR (color_table_index >= 1 AND color_table_index <= 64)),
    r                   INTEGER CHECK (r IS NULL OR (r >= 0 AND r <= 255)),
    g                   INTEGER CHECK (g IS NULL OR (g >= 0 AND g <= 255)),
    b                   INTEGER CHECK (b IS NULL OR (b >= 0 AND b <= 255)),
    comment             TEXT    NOT NULL DEFAULT '',
    in_seek_info        TEXT,
    out_seek_info       TEXT,
    in_mpeg_frame       INTEGER CHECK (in_mpeg_frame IS NULL OR in_mpeg_frame >= 0),
    out_mpeg_frame      INTEGER CHECK (out_mpeg_frame IS NULL OR out_mpeg_frame >= 0),
    in_mpeg_abs         INTEGER CHECK (in_mpeg_abs IS NULL OR in_mpeg_abs >= 0),
    out_mpeg_abs        INTEGER CHECK (out_mpeg_abs IS NULL OR out_mpeg_abs >= 0),
    created_at          INTEGER NOT NULL,
    updated_at          INTEGER NOT NULL,
    CHECK (out_ms IS NULL OR out_ms > in_ms OR (out_ms = in_ms AND out_us >= in_us)),
    CHECK (is_active_loop = 0 OR (slot = -1 AND out_ms IS NOT NULL)),
    CHECK (
        (loop_numerator IS NULL AND loop_denominator IS NULL)
        OR (loop_numerator IS NOT NULL AND loop_denominator IS NOT NULL)
    )
);

CREATE INDEX idx_cues_track_order ON cues(track_id, slot, in_ms, in_us);
CREATE UNIQUE INDEX idx_cues_track_hot_slot ON cues(track_id, slot) WHERE slot >= 0;
CREATE UNIQUE INDEX idx_cues_track_memory_time ON cues(track_id, in_ms, in_us) WHERE slot = -1;
CREATE UNIQUE INDEX idx_cues_track_active_loop ON cues(track_id) WHERE is_active_loop = 1;

CREATE TABLE playlists (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    parent_id   INTEGER REFERENCES playlists(id) ON DELETE CASCADE,
    name        TEXT    NOT NULL,
    is_folder   INTEGER NOT NULL DEFAULT 0 CHECK (is_folder IN (0, 1)),
    sort_order  INTEGER NOT NULL DEFAULT 0,
    created_at  INTEGER NOT NULL,
    updated_at  INTEGER NOT NULL
);

CREATE INDEX idx_playlists_parent_sort ON playlists(parent_id, sort_order, id);

CREATE TABLE playlist_tracks (
    playlist_id INTEGER NOT NULL REFERENCES playlists(id) ON DELETE CASCADE,
    track_id    INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    position    INTEGER NOT NULL CHECK (position >= 0),
    added_at    INTEGER NOT NULL,
    PRIMARY KEY (playlist_id, position)
) WITHOUT ROWID;

CREATE INDEX idx_playlist_tracks_track_id ON playlist_tracks(track_id);
";

/// Schema migration (`v2`): purely additive MIR descriptors (`track_mir_features` +
/// `track_mir_fts` external-content FTS5 + triggers), segmented musical phrases (`track_phrases`),
/// multi-scope audio embeddings (`track_embeddings`), and versioned AI Set IDE plans
/// (`set_plans`, `set_plan_revisions`, `set_plan_track_refs`, `set_plan_messages`).
pub const V2_MIR_AND_SET_PLANS_SCHEMA: &str = r"
CREATE TABLE track_mir_features (
    track_id                INTEGER PRIMARY KEY NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    mir_version             INTEGER NOT NULL DEFAULT 1 CHECK (mir_version >= 0),
    lra_x100                INTEGER,
    key_confidence_x1000    INTEGER CHECK (key_confidence_x1000 IS NULL OR (key_confidence_x1000 BETWEEN 0 AND 1000)),
    tonal_strength_x1000    INTEGER NOT NULL DEFAULT 500 CHECK (tonal_strength_x1000 BETWEEN 0 AND 1000),
    chroma_blob             BLOB CHECK (chroma_blob IS NULL OR length(chroma_blob) = 48),
    energy_overall          INTEGER NOT NULL CHECK (energy_overall BETWEEN 1 AND 100),
    energy_peak             INTEGER NOT NULL CHECK (energy_peak BETWEEN 1 AND 100),
    bass_density            INTEGER NOT NULL CHECK (bass_density BETWEEN 0 AND 100),
    mid_density             INTEGER NOT NULL CHECK (mid_density BETWEEN 0 AND 100),
    kick_strength           INTEGER NOT NULL CHECK (kick_strength BETWEEN 0 AND 100),
    offbeat_bass_ratio      INTEGER NOT NULL CHECK (offbeat_bass_ratio BETWEEN 0 AND 100),
    perc_brightness         INTEGER NOT NULL CHECK (perc_brightness BETWEEN 0 AND 100),
    groove_swing_x1000      INTEGER NOT NULL DEFAULT 500 CHECK (groove_swing_x1000 BETWEEN 400 AND 750),
    breakdown_depth_db_x100 INTEGER NOT NULL DEFAULT 0 CHECK (breakdown_depth_db_x100 >= 0),
    vocal_ratio_x1000       INTEGER NOT NULL DEFAULT 0 CHECK (vocal_ratio_x1000 BETWEEN 0 AND 1000),
    vocal_class             INTEGER NOT NULL DEFAULT 0 CHECK (vocal_class IN (0, 1, 2)),
    vocal_source            TEXT    NOT NULL DEFAULT 'none' CHECK (vocal_source IN ('none','dsp_fallback','onnx_yamnet','onnx_svd','imported_pvdi')),
    intro_mix_start_bar     INTEGER NOT NULL DEFAULT 0 CHECK (intro_mix_start_bar >= 0),
    intro_mix_bars          INTEGER NOT NULL DEFAULT 0 CHECK (intro_mix_bars >= 0),
    intro_atonal            INTEGER NOT NULL DEFAULT 0 CHECK (intro_atonal IN (0, 1)),
    outro_mix_start_bar     INTEGER NOT NULL DEFAULT 0 CHECK (outro_mix_start_bar >= 0),
    outro_mix_bars          INTEGER NOT NULL DEFAULT 0 CHECK (outro_mix_bars >= 0),
    outro_atonal            INTEGER NOT NULL DEFAULT 0 CHECK (outro_atonal IN (0, 1)),
    phrase_confidence_x1000 INTEGER NOT NULL DEFAULT 0 CHECK (phrase_confidence_x1000 BETWEEN 0 AND 1000),
    bar_one_verified        INTEGER NOT NULL DEFAULT 0 CHECK (bar_one_verified IN (0, 1)),
    segmenter_id            TEXT    NOT NULL DEFAULT '',
    functional_role         TEXT    CHECK (functional_role IS NULL OR functional_role IN ('opener','roller','bridge','peak_weapon','breather')),
    subgenre_primary        TEXT,
    tags_json               TEXT    NOT NULL DEFAULT '{}',
    beat_features_blob      BLOB,
    updated_at              INTEGER NOT NULL
);

CREATE INDEX idx_mir_energy_vocal ON track_mir_features(energy_overall, vocal_class, intro_mix_bars, outro_mix_bars);
CREATE INDEX idx_mir_subgenre     ON track_mir_features(subgenre_primary COLLATE NOCASE);
CREATE INDEX idx_mir_role         ON track_mir_features(functional_role);
CREATE INDEX idx_mir_version      ON track_mir_features(mir_version);

CREATE VIRTUAL TABLE track_mir_fts USING fts5(
    subgenre_primary,
    functional_role,
    tags_json,
    content='track_mir_features',
    content_rowid='track_id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER track_mir_ai AFTER INSERT ON track_mir_features BEGIN
    INSERT INTO track_mir_fts(rowid, subgenre_primary, functional_role, tags_json)
    VALUES (new.track_id, new.subgenre_primary, new.functional_role, new.tags_json);
END;

CREATE TRIGGER track_mir_ad AFTER DELETE ON track_mir_features BEGIN
    INSERT INTO track_mir_fts(track_mir_fts, rowid, subgenre_primary, functional_role, tags_json)
    VALUES ('delete', old.track_id, old.subgenre_primary, old.functional_role, old.tags_json);
END;

CREATE TRIGGER track_mir_au AFTER UPDATE OF subgenre_primary, functional_role, tags_json ON track_mir_features BEGIN
    INSERT INTO track_mir_fts(track_mir_fts, rowid, subgenre_primary, functional_role, tags_json)
    VALUES ('delete', old.track_id, old.subgenre_primary, old.functional_role, old.tags_json);
    INSERT INTO track_mir_fts(rowid, subgenre_primary, functional_role, tags_json)
    VALUES (new.track_id, new.subgenre_primary, new.functional_role, new.tags_json);
END;

CREATE TABLE track_phrases (
    track_id             INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    phrase_index         INTEGER NOT NULL CHECK (phrase_index >= 0),
    start_bar            INTEGER NOT NULL CHECK (start_bar >= 0),
    end_bar              INTEGER NOT NULL CHECK (end_bar > start_bar),
    start_beat           INTEGER NOT NULL CHECK (start_beat >= 0),
    end_beat             INTEGER NOT NULL CHECK (end_beat > start_beat),
    start_ms             INTEGER NOT NULL CHECK (start_ms >= 0),
    end_ms               INTEGER NOT NULL CHECK (end_ms > start_ms),
    label                TEXT    NOT NULL CHECK (label IN ('intro','groove','verse','breakdown','buildup','drop','outro')),
    pssi_kind            INTEGER NOT NULL CHECK (pssi_kind >= 1),
    energy               INTEGER NOT NULL CHECK (energy BETWEEN 1 AND 100),
    lufs_x100            INTEGER NOT NULL,
    bass_energy          INTEGER NOT NULL CHECK (bass_energy BETWEEN 0 AND 100),
    mid_energy           INTEGER NOT NULL CHECK (mid_energy BETWEEN 0 AND 100),
    high_energy          INTEGER NOT NULL CHECK (high_energy BETWEEN 0 AND 100),
    kick_presence        INTEGER NOT NULL CHECK (kick_presence BETWEEN 0 AND 100),
    vocal_ratio_x1000    INTEGER NOT NULL CHECK (vocal_ratio_x1000 BETWEEN 0 AND 1000),
    vocal_class          INTEGER NOT NULL CHECK (vocal_class IN (0, 1, 2)),
    tonal_strength_x1000 INTEGER NOT NULL DEFAULT 500 CHECK (tonal_strength_x1000 BETWEEN 0 AND 1000),
    chroma_blob          BLOB    CHECK (chroma_blob IS NULL OR length(chroma_blob) = 48),
    is_mix_in_ok         INTEGER NOT NULL DEFAULT 0 CHECK (is_mix_in_ok IN (0, 1)),
    is_mix_out_ok        INTEGER NOT NULL DEFAULT 0 CHECK (is_mix_out_ok IN (0, 1)),
    PRIMARY KEY (track_id, phrase_index)
) WITHOUT ROWID;

CREATE INDEX idx_track_phrases_label ON track_phrases(track_id, label);

CREATE TABLE track_embeddings (
    track_id    INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    model_id    TEXT    NOT NULL,
    scope       TEXT    NOT NULL CHECK (scope IN ('track','intro','body','breakdown','outro')),
    dims        INTEGER NOT NULL CHECK (dims > 0),
    quant       TEXT    NOT NULL CHECK (quant IN ('f16','i8','f32')),
    vector      BLOB    NOT NULL,
    norm_scale  REAL    NOT NULL DEFAULT 1.0,
    updated_at  INTEGER NOT NULL,
    PRIMARY KEY (track_id, model_id, scope)
) WITHOUT ROWID;

CREATE INDEX idx_track_embeddings_hydrate ON track_embeddings(model_id, scope, quant, track_id);

CREATE TABLE set_plans (
    id                  TEXT    PRIMARY KEY NOT NULL,
    title               TEXT    NOT NULL,
    prompt              TEXT    NOT NULL DEFAULT '',
    style_profile_id    TEXT    NOT NULL DEFAULT 'house_marathon',
    target_duration_sec INTEGER CHECK (target_duration_sec IS NULL OR target_duration_sec > 0),
    target_track_count  INTEGER CHECK (target_track_count IS NULL OR target_track_count > 0),
    active_revision     INTEGER NOT NULL DEFAULT 0 CHECK (active_revision >= 0),
    created_at          INTEGER NOT NULL,
    updated_at          INTEGER NOT NULL
);

CREATE INDEX idx_set_plans_updated ON set_plans(updated_at DESC);

CREATE TABLE set_plan_revisions (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id            TEXT    NOT NULL REFERENCES set_plans(id) ON DELETE CASCADE,
    revision_num       INTEGER NOT NULL CHECK (revision_num >= 1),
    parent_revision    INTEGER CHECK (parent_revision IS NULL OR parent_revision >= 1),
    author             TEXT    NOT NULL CHECK (author IN ('user','agent','solver','voice')),
    summary            TEXT    NOT NULL DEFAULT '',
    plan_json          TEXT    NOT NULL,
    patch_json         TEXT,
    inverse_patch_json TEXT,
    lint_errors        INTEGER NOT NULL DEFAULT 0 CHECK (lint_errors >= 0),
    lint_warnings      INTEGER NOT NULL DEFAULT 0 CHECK (lint_warnings >= 0),
    created_at         INTEGER NOT NULL,
    UNIQUE (plan_id, revision_num)
);

CREATE INDEX idx_set_plan_revisions_plan ON set_plan_revisions(plan_id, revision_num DESC);

CREATE TABLE set_plan_track_refs (
    plan_id     TEXT    NOT NULL REFERENCES set_plans(id) ON DELETE CASCADE,
    slot_index  INTEGER NOT NULL CHECK (slot_index >= 0),
    track_id    INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    track_uuid  TEXT    NOT NULL,
    PRIMARY KEY (plan_id, slot_index)
) WITHOUT ROWID;

CREATE INDEX idx_set_plan_track_refs_track ON set_plan_track_refs(track_id);

CREATE TABLE set_plan_messages (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id                TEXT    NOT NULL REFERENCES set_plans(id) ON DELETE CASCADE,
    turn_id                TEXT    NOT NULL,
    role                   TEXT    NOT NULL CHECK (role IN ('user','assistant','tool')),
    content_json           TEXT    NOT NULL,
    provider_metadata_json TEXT,
    created_at             INTEGER NOT NULL
);

CREATE INDEX idx_set_plan_messages_plan ON set_plan_messages(plan_id, id ASC);
";

/// Schema migration (`v3`): purely additive Rig-native AI observability traces (`ai_traces`),
/// hierarchical agent/LLM/tool/subagent/voice/lint spans (`ai_trace_spans`), and user triage
/// feedback (`ai_trace_feedback`) for in-app Trace Inspector & JSONL eval case export.
pub const V3_AI_TRACES_SCHEMA: &str = r"
CREATE TABLE ai_traces (
    trace_id            TEXT    PRIMARY KEY NOT NULL,
    source              TEXT    NOT NULL CHECK (source IN ('set_ide','voice','pivot','eval')),
    plan_id             TEXT    REFERENCES set_plans(id) ON DELETE SET NULL,
    turn_id             TEXT,
    provider            TEXT    NOT NULL,
    model               TEXT    NOT NULL,
    status              TEXT    NOT NULL CHECK (status IN ('ok','error','cancelled')),
    prompt_summary      TEXT    NOT NULL DEFAULT '',
    context_hash        TEXT    NOT NULL DEFAULT '',
    input_tokens        INTEGER NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
    output_tokens       INTEGER NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    cached_tokens       INTEGER NOT NULL DEFAULT 0 CHECK (cached_tokens >= 0),
    latency_ms          INTEGER NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
    lint_errors_before  INTEGER NOT NULL DEFAULT 0 CHECK (lint_errors_before >= 0),
    lint_errors_after   INTEGER NOT NULL DEFAULT 0 CHECK (lint_errors_after >= 0),
    error_message       TEXT,
    started_at          INTEGER NOT NULL,
    ended_at            INTEGER NOT NULL
);

CREATE INDEX idx_ai_traces_plan_time ON ai_traces(plan_id, started_at DESC);
CREATE INDEX idx_ai_traces_source    ON ai_traces(source, started_at DESC);

CREATE TABLE ai_trace_spans (
    span_id             TEXT    PRIMARY KEY NOT NULL,
    trace_id            TEXT    NOT NULL REFERENCES ai_traces(trace_id) ON DELETE CASCADE,
    parent_span_id      TEXT,
    span_kind           TEXT    NOT NULL CHECK (span_kind IN ('agent_turn','llm_call','tool_call','subagent','voice_turn','lint_check')),
    name                TEXT    NOT NULL,
    status              TEXT    NOT NULL CHECK (status IN ('ok','error','cancelled','skipped')),
    attributes_json     TEXT    NOT NULL DEFAULT '{}',
    input_json          TEXT,
    output_json         TEXT,
    input_tokens        INTEGER NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
    output_tokens       INTEGER NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    latency_ms          INTEGER NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
    started_at          INTEGER NOT NULL,
    ended_at            INTEGER NOT NULL
);

CREATE INDEX idx_ai_trace_spans_trace ON ai_trace_spans(trace_id, started_at ASC);

CREATE TABLE ai_trace_feedback (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id            TEXT    NOT NULL REFERENCES ai_traces(trace_id) ON DELETE CASCADE,
    rating              INTEGER NOT NULL CHECK (rating IN (-1, 1)),
    tags_json           TEXT    NOT NULL DEFAULT '[]',
    note                TEXT    NOT NULL DEFAULT '',
    created_at          INTEGER NOT NULL
);

CREATE INDEX idx_ai_trace_feedback_trace ON ai_trace_feedback(trace_id, created_at DESC);
";
