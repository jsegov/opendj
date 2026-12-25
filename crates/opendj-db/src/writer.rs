//! Dedicated single-writer `SQLite` WAL persistence thread with 50–100-track batch coalescing.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use opendj_core::{
    BeatGrid, Cue, CueSlot, MirPhraseSummaryPatch, PlaylistNode, TrackId, TrackMirFeatures,
    TrackPhrase,
};
use opendj_formats::xml::RekordboxXml;
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};

use crate::mir_writer::{
    append_set_plan_message_tx, apply_bar_one_reanchor_tx, commit_set_plan_revision_tx,
    create_set_plan_tx, replace_track_phrases_tx, revert_set_plan_revision_tx,
    upsert_track_embeddings_tx, upsert_track_mir_tx,
};
use crate::traces::{
    FinishAiTraceUpdate, NewAiTrace, NewAiTraceFeedback, NewAiTraceSpan, append_ai_trace_spans_tx,
    finish_ai_trace_tx, insert_ai_trace_feedback_tx, insert_ai_trace_tx, record_ai_trace_tx,
};
use crate::types::{
    AppendSetPlanMessageInput, ArtworkInput, CommitSetRevisionInput, CreateSetPlanInput,
    ImportSummary, SetPlanMessageRecord, SetPlanRecord, SetPlanRevisionRecord, TrackAnalysisUpdate,
    TrackEmbeddingInput, TrackSelector, TrackUpsert, WriterConfig, WriterMetrics, format_to_db_str,
    now_unix_secs,
};
use crate::{DbError, Result};

const UPSERT_TRACK_SQL: &str = r"
INSERT INTO tracks (
    uuid, numeric_id, file_path, file_size, mtime_ns, audio_hash, format,
    title, artist, album, album_artist, remixer, composer, genre, label,
    comment, isrc, year, track_number, disc_number, duration_ms,
    sample_rate_hz, channels, bitrate_kbps, bpm_x100, musical_key_id,
    lufs_x100, true_peak_x100, auto_gain_x100, rating, color_id,
    play_count, date_added, artwork_id, disable_quantize, hot_cue_auto_load,
    anlz_dir, anlz_version, analyzed_at, created_at, updated_at
) VALUES (
    ?1, ?2, ?3, ?4, ?5, ?6, ?7,
    ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15,
    ?16, ?17, ?18, ?19, ?20, ?21,
    ?22, ?23, ?24, ?25, ?26,
    ?27, ?28, ?29, ?30, ?31,
    ?32, ?33, ?34, ?35, ?36,
    ?37, ?38, ?39, ?40, ?41
)
ON CONFLICT(file_path) DO UPDATE SET
    numeric_id        = COALESCE(excluded.numeric_id, tracks.numeric_id),
    file_size         = excluded.file_size,
    mtime_ns          = excluded.mtime_ns,
    audio_hash        = COALESCE(excluded.audio_hash, tracks.audio_hash),
    format            = excluded.format,
    title             = excluded.title,
    artist            = excluded.artist,
    album             = excluded.album,
    album_artist      = excluded.album_artist,
    remixer           = excluded.remixer,
    composer          = excluded.composer,
    genre             = excluded.genre,
    label             = excluded.label,
    comment           = excluded.comment,
    isrc              = excluded.isrc,
    year              = excluded.year,
    track_number      = excluded.track_number,
    disc_number       = excluded.disc_number,
    duration_ms       = excluded.duration_ms,
    sample_rate_hz    = excluded.sample_rate_hz,
    channels          = excluded.channels,
    bitrate_kbps      = excluded.bitrate_kbps,
    bpm_x100          = excluded.bpm_x100,
    musical_key_id    = excluded.musical_key_id,
    lufs_x100         = COALESCE(excluded.lufs_x100, tracks.lufs_x100),
    true_peak_x100    = COALESCE(excluded.true_peak_x100, tracks.true_peak_x100),
    auto_gain_x100    = COALESCE(excluded.auto_gain_x100, tracks.auto_gain_x100),
    rating            = excluded.rating,
    color_id          = excluded.color_id,
    play_count        = excluded.play_count,
    date_added        = excluded.date_added,
    artwork_id        = COALESCE(excluded.artwork_id, tracks.artwork_id),
    disable_quantize  = excluded.disable_quantize,
    hot_cue_auto_load = excluded.hot_cue_auto_load,
    anlz_dir          = COALESCE(excluded.anlz_dir, tracks.anlz_dir),
    anlz_version      = COALESCE(excluded.anlz_version, tracks.anlz_version),
    analyzed_at       = COALESCE(excluded.analyzed_at, tracks.analyzed_at),
    updated_at        = excluded.updated_at
RETURNING id
";

const UPSERT_HOT_CUE_SQL: &str = r"
INSERT INTO cues (
    track_id, slot, is_active_loop, in_ms, in_us, out_ms, out_us,
    loop_numerator, loop_denominator, has_color, color_id, color_table_index,
    r, g, b, comment, in_seek_info, out_seek_info, in_mpeg_frame,
    out_mpeg_frame, in_mpeg_abs, out_mpeg_abs, created_at, updated_at
) VALUES (
    ?1, ?2, ?3, ?4, ?5, ?6, ?7,
    ?8, ?9, ?10, ?11, ?12,
    ?13, ?14, ?15, ?16, ?17, ?18, ?19,
    ?20, ?21, ?22, ?23, ?24
)
ON CONFLICT(track_id, slot) WHERE slot >= 0 DO UPDATE SET
    is_active_loop    = excluded.is_active_loop,
    in_ms             = excluded.in_ms,
    in_us             = excluded.in_us,
    out_ms            = excluded.out_ms,
    out_us            = excluded.out_us,
    loop_numerator    = excluded.loop_numerator,
    loop_denominator  = excluded.loop_denominator,
    has_color         = excluded.has_color,
    color_id          = excluded.color_id,
    color_table_index = excluded.color_table_index,
    r                 = excluded.r,
    g                 = excluded.g,
    b                 = excluded.b,
    comment           = excluded.comment,
    in_seek_info      = excluded.in_seek_info,
    out_seek_info     = excluded.out_seek_info,
    in_mpeg_frame     = excluded.in_mpeg_frame,
    out_mpeg_frame    = excluded.out_mpeg_frame,
    in_mpeg_abs       = excluded.in_mpeg_abs,
    out_mpeg_abs      = excluded.out_mpeg_abs,
    updated_at        = excluded.updated_at
RETURNING id
";

const UPSERT_MEMORY_CUE_SQL: &str = r"
INSERT INTO cues (
    track_id, slot, is_active_loop, in_ms, in_us, out_ms, out_us,
    loop_numerator, loop_denominator, has_color, color_id, color_table_index,
    r, g, b, comment, in_seek_info, out_seek_info, in_mpeg_frame,
    out_mpeg_frame, in_mpeg_abs, out_mpeg_abs, created_at, updated_at
) VALUES (
    ?1, ?2, ?3, ?4, ?5, ?6, ?7,
    ?8, ?9, ?10, ?11, ?12,
    ?13, ?14, ?15, ?16, ?17, ?18, ?19,
    ?20, ?21, ?22, ?23, ?24
)
ON CONFLICT(track_id, in_ms, in_us) WHERE slot = -1 DO UPDATE SET
    is_active_loop    = excluded.is_active_loop,
    out_ms            = excluded.out_ms,
    out_us            = excluded.out_us,
    loop_numerator    = excluded.loop_numerator,
    loop_denominator  = excluded.loop_denominator,
    has_color         = excluded.has_color,
    color_id          = excluded.color_id,
    color_table_index = excluded.color_table_index,
    r                 = excluded.r,
    g                 = excluded.g,
    b                 = excluded.b,
    comment           = excluded.comment,
    in_seek_info      = excluded.in_seek_info,
    out_seek_info     = excluded.out_seek_info,
    in_mpeg_frame     = excluded.in_mpeg_frame,
    out_mpeg_frame    = excluded.out_mpeg_frame,
    in_mpeg_abs       = excluded.in_mpeg_abs,
    out_mpeg_abs      = excluded.out_mpeg_abs,
    updated_at        = excluded.updated_at
RETURNING id
";

enum BatchOp {
    UpsertTrack(Box<TrackUpsert>),
    UpdateAnalysis(Box<TrackAnalysisUpdate>),
    UpsertTrackEmbeddings {
        track_id: i64,
        model_id: String,
        entries: Vec<TrackEmbeddingInput>,
    },
}

enum WriteCommand {
    Batch(BatchOp),
    Flush {
        reply: SyncSender<Result<()>>,
    },
    UpsertTrackSync {
        track: Box<TrackUpsert>,
        reply: SyncSender<Result<i64>>,
    },
    DeleteTrack {
        track_id: i64,
        reply: SyncSender<Result<bool>>,
    },
    UpsertArtwork {
        artwork: Box<ArtworkInput>,
        reply: SyncSender<Result<i64>>,
    },
    ExternalizeArtwork {
        artwork_id: i64,
        local_path: String,
        mime_type: String,
        width: u32,
        height: u32,
        reply: SyncSender<Result<bool>>,
    },
    Vacuum {
        reply: SyncSender<Result<()>>,
    },
    UpsertCue {
        track_id: i64,
        cue: Box<Cue>,
        reply: SyncSender<Result<i64>>,
    },
    DeleteCue {
        cue_id: i64,
        reply: SyncSender<Result<bool>>,
    },
    DeleteHotCue {
        track_id: i64,
        slot: CueSlot,
        reply: SyncSender<Result<bool>>,
    },
    ReplaceTrackCues {
        track_id: i64,
        cues: Vec<Cue>,
        reply: SyncSender<Result<Vec<i64>>>,
    },
    ReplaceBeatGrid {
        track_id: i64,
        grid: Option<BeatGrid>,
        reply: SyncSender<Result<()>>,
    },
    CreatePlaylist {
        parent_id: Option<i64>,
        name: String,
        is_folder: bool,
        sort_order: Option<i32>,
        reply: SyncSender<Result<i64>>,
    },
    RenamePlaylist {
        playlist_id: i64,
        name: String,
        reply: SyncSender<Result<bool>>,
    },
    MovePlaylist {
        playlist_id: i64,
        new_parent_id: Option<i64>,
        sort_order: i32,
        reply: SyncSender<Result<bool>>,
    },
    AddTracksToPlaylist {
        playlist_id: i64,
        track_ids: Vec<i64>,
        reply: SyncSender<Result<usize>>,
    },
    RemoveTrackFromPlaylist {
        playlist_id: i64,
        track_id: i64,
        reply: SyncSender<Result<usize>>,
    },
    RemovePlaylistPosition {
        playlist_id: i64,
        position: u32,
        reply: SyncSender<Result<bool>>,
    },
    DeletePlaylist {
        playlist_id: i64,
        reply: SyncSender<Result<bool>>,
    },
    ImportRekordboxDoc {
        doc: Box<RekordboxXml>,
        reply: SyncSender<Result<ImportSummary>>,
    },
    UpsertTrackMir {
        track_id: i64,
        mir: Box<TrackMirFeatures>,
        phrases: Vec<TrackPhrase>,
        reply: SyncSender<Result<()>>,
    },
    ApplyBarOneReanchor {
        track_id: i64,
        grid: Box<BeatGrid>,
        phrases: Vec<TrackPhrase>,
        patch: Box<MirPhraseSummaryPatch>,
        reply: SyncSender<Result<()>>,
    },
    UpsertTrackEmbeddingsSync {
        track_id: i64,
        model_id: String,
        entries: Vec<TrackEmbeddingInput>,
        reply: SyncSender<Result<()>>,
    },
    CreateSetPlan {
        input: Box<CreateSetPlanInput>,
        reply: SyncSender<Result<SetPlanRecord>>,
    },
    CommitSetPlanRevision {
        input: Box<CommitSetRevisionInput>,
        reply: SyncSender<Result<SetPlanRevisionRecord>>,
    },
    RevertSetPlanRevision {
        plan_id: String,
        target_revision: u32,
        reply: SyncSender<Result<SetPlanRecord>>,
    },
    DeleteSetPlan {
        plan_id: String,
        reply: SyncSender<Result<bool>>,
    },
    AppendSetPlanMessage {
        input: Box<AppendSetPlanMessageInput>,
        reply: SyncSender<Result<SetPlanMessageRecord>>,
    },
    DeleteSetPlanMessages {
        plan_id: String,
        reply: SyncSender<Result<usize>>,
    },
    RecordAiTrace {
        trace: Box<NewAiTrace>,
        spans: Vec<NewAiTraceSpan>,
        reply: SyncSender<Result<()>>,
    },
    InsertAiTrace {
        trace: Box<NewAiTrace>,
        reply: SyncSender<Result<()>>,
    },
    AppendAiTraceSpans {
        spans: Vec<NewAiTraceSpan>,
        reply: SyncSender<Result<usize>>,
    },
    FinishAiTrace {
        update: Box<FinishAiTraceUpdate>,
        reply: SyncSender<Result<bool>>,
    },
    DeleteAiTrace {
        trace_id: String,
        reply: SyncSender<Result<bool>>,
    },
    InsertAiTraceFeedback {
        feedback: Box<NewAiTraceFeedback>,
        reply: SyncSender<Result<i64>>,
    },
}

#[derive(Debug, Default)]
struct WriterMetricsInner {
    batches: AtomicU64,
    batched_ops: AtomicU64,
    sync_ops: AtomicU64,
}

struct WriterGuard {
    tx: Mutex<Option<SyncSender<WriteCommand>>>,
    thread: Mutex<Option<JoinHandle<()>>>,
    metrics: Arc<WriterMetricsInner>,
    config: WriterConfig,
}

impl fmt::Debug for WriterGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WriterGuard")
            .field("config", &self.config)
            .field(
                "batches_committed",
                &self.metrics.batches.load(Ordering::Relaxed),
            )
            .field(
                "batched_ops_committed",
                &self.metrics.batched_ops.load(Ordering::Relaxed),
            )
            .field(
                "sync_ops_committed",
                &self.metrics.sync_ops.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl Drop for WriterGuard {
    fn drop(&mut self) {
        if let Ok(mut tx_guard) = self.tx.lock() {
            drop(tx_guard.take());
        }
        if let Ok(mut handle_guard) = self.thread.lock()
            && let Some(handle) = handle_guard.take()
        {
            let _ = handle.join();
        }
    }
}

/// Cloneable handle to the dedicated single `SQLite` WAL writer thread.
///
/// Batched calls ([`Self::upsert_track`], [`Self::update_analysis`]) are sent over a bounded
/// channel and coalesced into 50–100-operation `SQLite` WAL transactions. Call [`Self::flush`]
/// to await durability of all previously enqueued writes.
#[derive(Debug, Clone)]
pub struct DbWriterHandle {
    guard: Arc<WriterGuard>,
}

impl DbWriterHandle {
    pub(crate) fn spawn(conn: Connection, config: WriterConfig) -> Result<Self> {
        let capacity = config.channel_capacity.max(1);
        let batch_size = config.batch_size.max(1);
        let normalized_cfg = WriterConfig {
            channel_capacity: capacity,
            batch_size,
            flush_interval: config.flush_interval,
        };
        let (tx, rx) = mpsc::sync_channel::<WriteCommand>(capacity);
        let metrics = Arc::new(WriterMetricsInner::default());
        let metrics_bg = Arc::clone(&metrics);

        let thread = thread::Builder::new()
            .name("opendj-db-writer".to_owned())
            .spawn(move || {
                writer_thread_loop(conn, &rx, normalized_cfg, &metrics_bg);
            })?;

        Ok(Self {
            guard: Arc::new(WriterGuard {
                tx: Mutex::new(Some(tx)),
                thread: Mutex::new(Some(thread)),
                metrics,
                config: normalized_cfg,
            }),
        })
    }

    /// Returns a snapshot of committed batch and synchronous operation counters.
    #[must_use]
    pub fn metrics(&self) -> WriterMetrics {
        WriterMetrics {
            batches_committed: self.guard.metrics.batches.load(Ordering::Relaxed),
            batched_ops_committed: self.guard.metrics.batched_ops.load(Ordering::Relaxed),
            sync_ops_committed: self.guard.metrics.sync_ops.load(Ordering::Relaxed),
        }
    }

    /// Returns the effective [`WriterConfig`] used by this writer thread.
    #[must_use]
    pub fn config(&self) -> WriterConfig {
        self.guard.config
    }

    /// Enqueues a track upsert for batched WAL commit (coalesced up to `batch_size` per tx).
    ///
    /// # Errors
    /// Returns [`DbError::Core`] or [`DbError::InvalidArgument`] if metadata validation fails, or
    /// [`DbError::WriterUnavailable`] if the writer thread is shut down.
    pub fn upsert_track(&self, track: TrackUpsert) -> Result<()> {
        track.validate()?;
        self.send_cmd(WriteCommand::Batch(BatchOp::UpsertTrack(Box::new(track))))
    }

    /// Enqueues multiple track upserts for batched WAL commit.
    ///
    /// # Errors
    /// Returns an error on the first invalid track or if the writer thread is unavailable.
    pub fn upsert_tracks(&self, tracks: impl IntoIterator<Item = TrackUpsert>) -> Result<()> {
        for track in tracks {
            self.upsert_track(track)?;
        }
        Ok(())
    }

    /// Enqueues a post-analysis update (BPM, key, loudness, ANLZ dir, optional beatgrid) for
    /// batched WAL commit.
    ///
    /// # Errors
    /// Returns [`DbError::Core`] if the attached beatgrid is invalid, or
    /// [`DbError::WriterUnavailable`] if the writer thread is shut down.
    pub fn update_analysis(&self, update: TrackAnalysisUpdate) -> Result<()> {
        update.validate()?;
        self.send_cmd(WriteCommand::Batch(BatchOp::UpdateAnalysis(Box::new(
            update,
        ))))
    }

    /// Durability barrier: forces the writer thread to commit all previously enqueued operations
    /// and waits until the `SQLite` transaction finishes.
    ///
    /// # Errors
    /// Returns any deferred batch commit error or [`DbError::WriterUnavailable`].
    pub fn flush(&self) -> Result<()> {
        self.call_sync(|reply| WriteCommand::Flush { reply })
    }

    /// Synchronously upserts a single track and returns its `tracks.id`.
    ///
    /// # Errors
    /// Returns [`DbError`] if validation or persistence fails.
    pub fn upsert_track_sync(&self, track: TrackUpsert) -> Result<i64> {
        track.validate()?;
        self.call_sync(|reply| WriteCommand::UpsertTrackSync {
            track: Box::new(track),
            reply,
        })
    }

    /// Deletes a track by `tracks.id` (cascading beatgrid, cues, playlist entries, and FTS5 sync).
    ///
    /// # Errors
    /// Returns [`DbError`] on database failure.
    pub fn delete_track(&self, track_id: i64) -> Result<bool> {
        self.call_sync(|reply| WriteCommand::DeleteTrack { track_id, reply })
    }

    /// Inserts or deduplicates an artwork record by `hash` and returns `artwork.id`.
    ///
    /// # Errors
    /// Returns [`DbError`] if validation or persistence fails.
    pub fn upsert_artwork(&self, artwork: ArtworkInput) -> Result<i64> {
        artwork.validate()?;
        self.call_sync(|reply| WriteCommand::UpsertArtwork {
            artwork: Box::new(artwork),
            reply,
        })
    }

    /// Replaces inline `artwork.bytes` with `NULL` and updates `local_path`, `mime_type`, `width`,
    /// and `height` for `artwork_id`.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if `local_path` or `mime_type` is blank, or [`DbError`]
    /// on database failure.
    pub fn externalize_artwork(
        &self,
        artwork_id: i64,
        local_path: impl Into<String>,
        mime_type: impl Into<String>,
        width: u32,
        height: u32,
    ) -> Result<bool> {
        let local_path = local_path.into();
        let mime_type = mime_type.into();
        if local_path.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "externalized artwork local_path must not be empty".to_owned(),
            ));
        }
        if mime_type.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "externalized artwork mime_type must not be empty".to_owned(),
            ));
        }
        self.call_sync(|reply| WriteCommand::ExternalizeArtwork {
            artwork_id,
            local_path,
            mime_type,
            width,
            height,
            reply,
        })
    }

    /// Runs `VACUUM` followed by a truncating WAL checkpoint on the writer connection to reclaim
    /// freed `SQLite` pages immediately on disk.
    ///
    /// # Errors
    /// Returns [`DbError`] if compaction fails or the writer thread is unavailable.
    pub fn vacuum(&self) -> Result<()> {
        self.call_sync(|reply| WriteCommand::Vacuum { reply })
    }

    /// Inserts or updates a cue/loop on `track_id` and returns `cues.id`.
    ///
    /// # Errors
    /// Returns [`DbError::Core`] if cue invariants fail, or [`DbError::Sqlite`] on DB error.
    pub fn upsert_cue(&self, track_id: i64, cue: Cue) -> Result<i64> {
        cue.validate()?;
        self.call_sync(|reply| WriteCommand::UpsertCue {
            track_id,
            cue: Box::new(cue),
            reply,
        })
    }

    /// Deletes a single cue row by `cues.id`, returning `true` if a row existed.
    ///
    /// # Errors
    /// Returns [`DbError`] on DB failure.
    pub fn delete_cue(&self, cue_id: i64) -> Result<bool> {
        self.call_sync(|reply| WriteCommand::DeleteCue { cue_id, reply })
    }

    /// Deletes a hot cue pad (`CueSlot::Hot(0..=15)`) or all memory cues (`CueSlot::Memory`) on
    /// `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] on invalid slot or DB failure.
    pub fn delete_hot_cue(&self, track_id: i64, slot: CueSlot) -> Result<bool> {
        slot.validate()?;
        self.call_sync(|reply| WriteCommand::DeleteHotCue {
            track_id,
            slot,
            reply,
        })
    }

    /// Atomically replaces all cues and loops for `track_id`, returning the new `cues.id` values.
    ///
    /// # Errors
    /// Returns [`DbError`] if any cue is invalid, multiple active loops are passed, or DB fails.
    pub fn replace_track_cues(&self, track_id: i64, cues: Vec<Cue>) -> Result<Vec<i64>> {
        validate_cue_set(&cues)?;
        self.call_sync(|reply| WriteCommand::ReplaceTrackCues {
            track_id,
            cues,
            reply,
        })
    }

    /// Atomically replaces (or removes when `None`) the beatgrid for `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] if beatgrid validation or persistence fails.
    pub fn replace_beat_grid(&self, track_id: i64, grid: Option<BeatGrid>) -> Result<()> {
        if let Some(ref g) = grid {
            g.validate()?;
        }
        self.call_sync(|reply| WriteCommand::ReplaceBeatGrid {
            track_id,
            grid,
            reply,
        })
    }

    /// Creates a new folder (`is_folder = true`) or leaf playlist (`is_folder = false`).
    ///
    /// # Errors
    /// Returns [`DbError`] if `name` is empty, `parent_id` is missing/not a folder, or DB fails.
    pub fn create_playlist(
        &self,
        parent_id: Option<i64>,
        name: impl Into<String>,
        is_folder: bool,
        sort_order: Option<i32>,
    ) -> Result<i64> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "playlist name must not be empty".to_owned(),
            ));
        }
        self.call_sync(|reply| WriteCommand::CreatePlaylist {
            parent_id,
            name,
            is_folder,
            sort_order,
            reply,
        })
    }

    /// Renames an existing playlist or folder, returning `true` if the node existed.
    ///
    /// # Errors
    /// Returns [`DbError`] if `name` is empty or DB fails.
    pub fn rename_playlist(&self, playlist_id: i64, name: impl Into<String>) -> Result<bool> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "playlist name must not be empty".to_owned(),
            ));
        }
        self.call_sync(|reply| WriteCommand::RenamePlaylist {
            playlist_id,
            name,
            reply,
        })
    }

    /// Moves a playlist or folder under `new_parent_id` with `sort_order`, rejecting cycles.
    ///
    /// # Errors
    /// Returns [`DbError`] if `new_parent_id` is invalid, not a folder, or would create a cycle.
    pub fn move_playlist(
        &self,
        playlist_id: i64,
        new_parent_id: Option<i64>,
        sort_order: i32,
    ) -> Result<bool> {
        self.call_sync(|reply| WriteCommand::MovePlaylist {
            playlist_id,
            new_parent_id,
            sort_order,
            reply,
        })
    }

    /// Appends `track_ids` in order to leaf playlist `playlist_id`, returning the count inserted.
    ///
    /// # Errors
    /// Returns [`DbError`] if `playlist_id` is missing, is a folder, or references missing tracks.
    pub fn add_tracks_to_playlist(&self, playlist_id: i64, track_ids: Vec<i64>) -> Result<usize> {
        self.call_sync(|reply| WriteCommand::AddTracksToPlaylist {
            playlist_id,
            track_ids,
            reply,
        })
    }

    /// Removes all occurrences of `track_id` from `playlist_id` and compacts remaining positions.
    ///
    /// # Errors
    /// Returns [`DbError`] on DB failure.
    pub fn remove_track_from_playlist(&self, playlist_id: i64, track_id: i64) -> Result<usize> {
        self.call_sync(|reply| WriteCommand::RemoveTrackFromPlaylist {
            playlist_id,
            track_id,
            reply,
        })
    }

    /// Removes the single entry at zero-based `position` in `playlist_id` and compacts positions.
    ///
    /// # Errors
    /// Returns [`DbError`] on DB failure.
    pub fn remove_playlist_position(&self, playlist_id: i64, position: u32) -> Result<bool> {
        self.call_sync(|reply| WriteCommand::RemovePlaylistPosition {
            playlist_id,
            position,
            reply,
        })
    }

    /// Deletes a playlist or folder (cascading all nested children and membership rows).
    ///
    /// # Errors
    /// Returns [`DbError`] on DB failure.
    pub fn delete_playlist(&self, playlist_id: i64) -> Result<bool> {
        self.call_sync(|reply| WriteCommand::DeletePlaylist { playlist_id, reply })
    }

    /// Persists a parsed [`RekordboxXml`] document in ONE batched `SQLite` transaction.
    ///
    /// # Errors
    /// Returns [`DbError`] if the import transaction fails.
    pub(crate) fn import_rekordbox_doc(&self, doc: RekordboxXml) -> Result<ImportSummary> {
        self.call_sync(|reply| WriteCommand::ImportRekordboxDoc {
            doc: Box::new(doc),
            reply,
        })
    }

    /// Atomically upserts `track_mir_features` and replaces `track_phrases` for `track_id`.
    ///
    /// # Errors
    /// Returns [`DbError`] if domain validation or persistence fails.
    pub fn upsert_track_mir(
        &self,
        track_id: i64,
        mir: TrackMirFeatures,
        phrases: Vec<TrackPhrase>,
    ) -> Result<()> {
        mir.validate()?;
        for phrase in &phrases {
            phrase.validate()?;
        }
        self.call_sync(|reply| WriteCommand::UpsertTrackMir {
            track_id,
            mir: Box::new(mir),
            phrases,
            reply,
        })
    }

    /// Atomically applies a 1-click **"Set Bar 1"** re-anchor in a single `Immediate` transaction,
    /// updating `beat_grids` + `beat_entries` (`beat_num`, `beat_num_offset`, `pqtz_checksum`),
    /// replacing `track_phrases`, and patching `track_mir_features` (`bar_one_verified` + summary).
    ///
    /// # Errors
    /// Returns [`DbError`] if validation fails, `track_id` does not exist, or the transaction fails.
    pub fn apply_bar_one_reanchor(
        &self,
        track_id: i64,
        grid: BeatGrid,
        phrases: Vec<TrackPhrase>,
        patch: MirPhraseSummaryPatch,
    ) -> Result<()> {
        grid.validate()?;
        patch.validate()?;
        for phrase in &phrases {
            phrase.validate()?;
        }
        self.call_sync(|reply| WriteCommand::ApplyBarOneReanchor {
            track_id,
            grid: Box::new(grid),
            phrases,
            patch: Box::new(patch),
            reply,
        })
    }

    /// Synchronously upserts one or more scope embeddings for `(track_id, model_id)`.
    ///
    /// # Errors
    /// Returns [`DbError`] if validation or persistence fails.
    pub fn upsert_track_embeddings(
        &self,
        track_id: i64,
        model_id: impl Into<String>,
        entries: Vec<TrackEmbeddingInput>,
    ) -> Result<()> {
        let model_id = model_id.into();
        if model_id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "embedding model_id must not be empty".to_owned(),
            ));
        }
        for entry in &entries {
            entry.validate()?;
        }
        self.call_sync(|reply| WriteCommand::UpsertTrackEmbeddingsSync {
            track_id,
            model_id,
            entries,
            reply,
        })
    }

    /// Enqueues track embedding upserts for coalesced WAL batch commit (Stage-2 throughput path).
    ///
    /// # Errors
    /// Returns [`DbError`] if validation fails or the writer thread is unavailable.
    pub fn enqueue_track_embeddings(
        &self,
        track_id: i64,
        model_id: impl Into<String>,
        entries: Vec<TrackEmbeddingInput>,
    ) -> Result<()> {
        let model_id = model_id.into();
        if model_id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "embedding model_id must not be empty".to_owned(),
            ));
        }
        for entry in &entries {
            entry.validate()?;
        }
        self.send_cmd(WriteCommand::Batch(BatchOp::UpsertTrackEmbeddings {
            track_id,
            model_id,
            entries,
        }))
    }

    /// Creates a new `set_plans` header row (`active_revision = 0`).
    ///
    /// # Errors
    /// Returns [`DbError`] if validation fails or insertion fails.
    pub fn create_set_plan(&self, input: CreateSetPlanInput) -> Result<SetPlanRecord> {
        input.validate()?;
        self.call_sync(|reply| WriteCommand::CreateSetPlan {
            input: Box::new(input),
            reply,
        })
    }

    /// Commits a new monotonic revision to `set_plan_revisions`, advances
    /// `set_plans.active_revision`, and refreshes `set_plan_track_refs` from resolved track UUIDs.
    ///
    /// # Errors
    /// Returns [`DbError`] if validation fails, the plan does not exist, or persistence fails.
    pub fn commit_set_plan_revision(
        &self,
        input: CommitSetRevisionInput,
    ) -> Result<SetPlanRevisionRecord> {
        input.validate()?;
        self.call_sync(|reply| WriteCommand::CommitSetPlanRevision {
            input: Box::new(input),
            reply,
        })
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
        let plan_id = plan_id.into();
        self.call_sync(|reply| WriteCommand::RevertSetPlanRevision {
            plan_id,
            target_revision,
            reply,
        })
    }

    /// Deletes a set plan (cascading all revisions, track refs, and chat messages).
    ///
    /// # Errors
    /// Returns [`DbError`] on database error.
    pub fn delete_set_plan(&self, plan_id: impl Into<String>) -> Result<bool> {
        let plan_id = plan_id.into();
        self.call_sync(|reply| WriteCommand::DeleteSetPlan { plan_id, reply })
    }

    /// Appends a user/assistant/tool message (with optional Gemini `thoughtSignature` metadata)
    /// into `set_plan_messages`.
    ///
    /// # Errors
    /// Returns [`DbError`] on validation or database error.
    pub fn append_set_plan_message(
        &self,
        input: AppendSetPlanMessageInput,
    ) -> Result<SetPlanMessageRecord> {
        input.validate()?;
        self.call_sync(|reply| WriteCommand::AppendSetPlanMessage {
            input: Box::new(input),
            reply,
        })
    }

    /// Deletes all chat/tool messages for `plan_id`, returning the count deleted.
    ///
    /// # Errors
    /// Returns [`DbError`] on database error.
    pub fn delete_set_plan_messages(&self, plan_id: impl Into<String>) -> Result<usize> {
        let plan_id = plan_id.into();
        self.call_sync(|reply| WriteCommand::DeleteSetPlanMessages { plan_id, reply })
    }

    /// Atomically persists an AI trace header and all of its spans in a single `Immediate`
    /// `SQLite` transaction.
    ///
    /// # Errors
    /// Returns [`DbError`] if validation fails, any span's `trace_id` mismatches `trace.trace_id`,
    /// or `SQLite` persistence fails.
    pub fn record_ai_trace(&self, trace: NewAiTrace, spans: Vec<NewAiTraceSpan>) -> Result<()> {
        trace.validate()?;
        for span in &spans {
            span.validate()?;
            if span.trace_id != trace.trace_id {
                return Err(DbError::InvalidArgument(format!(
                    "span '{}' trace_id '{}' does not match parent trace_id '{}'",
                    span.span_id, span.trace_id, trace.trace_id
                )));
            }
        }
        self.call_sync(|reply| WriteCommand::RecordAiTrace {
            trace: Box::new(trace),
            spans,
            reply,
        })
    }

    /// Inserts a new top-level `ai_traces` row for incremental streaming persistence.
    ///
    /// # Errors
    /// Returns [`DbError`] if validation or persistence fails.
    pub fn insert_ai_trace(&self, trace: NewAiTrace) -> Result<()> {
        trace.validate()?;
        self.call_sync(|reply| WriteCommand::InsertAiTrace {
            trace: Box::new(trace),
            reply,
        })
    }

    /// Appends one or more spans into `ai_trace_spans` inside a single `Immediate` transaction,
    /// returning the number of spans inserted.
    ///
    /// # Errors
    /// Returns [`DbError`] if validation or foreign-key/persistence checks fail.
    pub fn append_ai_trace_spans(&self, spans: Vec<NewAiTraceSpan>) -> Result<usize> {
        for span in &spans {
            span.validate()?;
        }
        self.call_sync(|reply| WriteCommand::AppendAiTraceSpans { spans, reply })
    }

    /// Updates terminal status, token counts, lint counts, latency, and `ended_at` on an existing
    /// `ai_traces` row, returning `true` if the row existed.
    ///
    /// # Errors
    /// Returns [`DbError`] if validation or persistence fails.
    pub fn finish_ai_trace(&self, update: FinishAiTraceUpdate) -> Result<bool> {
        update.validate()?;
        self.call_sync(|reply| WriteCommand::FinishAiTrace {
            update: Box::new(update),
            reply,
        })
    }

    /// Deletes an AI trace by `trace_id` (cascading `ai_trace_spans` and `ai_trace_feedback`).
    ///
    /// # Errors
    /// Returns [`DbError`] on database error.
    pub fn delete_ai_trace(&self, trace_id: impl Into<String>) -> Result<bool> {
        let trace_id = trace_id.into();
        self.call_sync(|reply| WriteCommand::DeleteAiTrace { trace_id, reply })
    }

    /// Inserts a user `👍/👎` triage feedback entry into `ai_trace_feedback` and returns its row ID.
    ///
    /// # Errors
    /// Returns [`DbError`] if validation (`rating in {-1, 1}`) or foreign-key checks fail.
    pub fn insert_ai_trace_feedback(&self, feedback: NewAiTraceFeedback) -> Result<i64> {
        feedback.validate()?;
        self.call_sync(|reply| WriteCommand::InsertAiTraceFeedback {
            feedback: Box::new(feedback),
            reply,
        })
    }

    fn clone_sender(&self) -> Result<SyncSender<WriteCommand>> {
        let guard =
            self.guard.tx.lock().map_err(|_| {
                DbError::WriterUnavailable("writer sender mutex poisoned".to_owned())
            })?;
        guard
            .as_ref()
            .cloned()
            .ok_or_else(|| DbError::WriterUnavailable("writer thread has shut down".to_owned()))
    }

    fn send_cmd(&self, cmd: WriteCommand) -> Result<()> {
        let tx = self.clone_sender()?;
        tx.send(cmd)
            .map_err(|_| DbError::WriterUnavailable("writer channel disconnected".to_owned()))
    }

    fn call_sync<T>(&self, build: impl FnOnce(SyncSender<Result<T>>) -> WriteCommand) -> Result<T> {
        let (reply_tx, reply_rx) = mpsc::sync_channel::<Result<T>>(1);
        self.send_cmd(build(reply_tx))?;
        reply_rx
            .recv()
            .map_err(|_| DbError::WriterUnavailable("writer reply channel closed".to_owned()))?
    }
}

fn writer_thread_loop(
    mut conn: Connection,
    rx: &Receiver<WriteCommand>,
    config: WriterConfig,
    metrics: &WriterMetricsInner,
) {
    let mut pending: Vec<BatchOp> = Vec::with_capacity(config.batch_size);
    let mut deferred_err: Option<String> = None;

    loop {
        if pending.is_empty() {
            match rx.recv() {
                Ok(WriteCommand::Batch(op)) => {
                    pending.push(op);
                }
                Ok(sync_cmd) => {
                    execute_sync_cmd(&mut conn, sync_cmd, &mut deferred_err, metrics);
                    continue;
                }
                Err(_) => break,
            }
        }

        let batch_started = Instant::now();
        let mut follow_up_sync: Option<WriteCommand> = None;
        let mut disconnected = false;

        while pending.len() < config.batch_size {
            match rx.try_recv() {
                Ok(WriteCommand::Batch(op)) => pending.push(op),
                Ok(sync_cmd) => {
                    follow_up_sync = Some(sync_cmd);
                    break;
                }
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
                Err(TryRecvError::Empty) => {
                    let remaining = config
                        .flush_interval
                        .saturating_sub(batch_started.elapsed());
                    if remaining.is_zero() {
                        break;
                    }
                    match rx.recv_timeout(remaining) {
                        Ok(WriteCommand::Batch(op)) => pending.push(op),
                        Ok(sync_cmd) => {
                            follow_up_sync = Some(sync_cmd);
                            break;
                        }
                        Err(RecvTimeoutError::Timeout) => break,
                        Err(RecvTimeoutError::Disconnected) => {
                            disconnected = true;
                            break;
                        }
                    }
                }
            }
        }

        if !pending.is_empty() {
            let count = pending.len();
            if let Err(err) = commit_batch(&mut conn, &mut pending) {
                tracing::error!(%err, batch_len = count, "batched SQLite commit failed");
                if deferred_err.is_none() {
                    deferred_err = Some(err.to_string());
                }
            } else {
                metrics.batches.fetch_add(1, Ordering::Relaxed);
                metrics
                    .batched_ops
                    .fetch_add(count as u64, Ordering::Relaxed);
            }
        }

        if let Some(sync_cmd) = follow_up_sync {
            execute_sync_cmd(&mut conn, sync_cmd, &mut deferred_err, metrics);
        }

        if disconnected {
            break;
        }
    }
}

fn commit_batch(conn: &mut Connection, ops: &mut Vec<BatchOp>) -> Result<()> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let now = now_unix_secs();
    {
        let mut upsert_stmt = tx.prepare(UPSERT_TRACK_SQL)?;
        for op in ops.drain(..) {
            match op {
                BatchOp::UpsertTrack(track) => {
                    let _ = execute_upsert_track_stmt(&mut upsert_stmt, &track, now)?;
                }
                BatchOp::UpdateAnalysis(update) => {
                    apply_analysis_update_tx(&tx, &update, now)?;
                }
                BatchOp::UpsertTrackEmbeddings {
                    track_id,
                    model_id,
                    entries,
                } => {
                    upsert_track_embeddings_tx(&tx, track_id, &model_id, &entries, now)?;
                }
            }
        }
    }
    tx.commit()?;
    Ok(())
}

fn execute_sync_cmd(
    conn: &mut Connection,
    cmd: WriteCommand,
    deferred_err: &mut Option<String>,
    metrics: &WriterMetricsInner,
) {
    match cmd {
        WriteCommand::Batch(_) => {}
        WriteCommand::Flush { reply } => {
            let res = match deferred_err.take() {
                Some(msg) => Err(DbError::BatchCommitFailed(msg)),
                None => Ok(()),
            };
            let _ = reply.send(res);
        }
        WriteCommand::UpsertTrackSync { track, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                let mut stmt = tx.prepare(UPSERT_TRACK_SQL)?;
                execute_upsert_track_stmt(&mut stmt, &track, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::DeleteTrack { track_id, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| {
                let rows = tx.execute("DELETE FROM tracks WHERE id = ?1", params![track_id])?;
                Ok(rows > 0)
            });
            let _ = reply.send(res);
        }
        cmd @ (WriteCommand::UpsertArtwork { .. }
        | WriteCommand::ExternalizeArtwork { .. }
        | WriteCommand::Vacuum { .. }) => {
            execute_artwork_maintenance_cmd(conn, cmd, metrics);
        }
        WriteCommand::UpsertCue {
            track_id,
            cue,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                upsert_cue_tx(tx, track_id, &cue, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::DeleteCue { cue_id, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| {
                let rows = tx.execute("DELETE FROM cues WHERE id = ?1", params![cue_id])?;
                Ok(rows > 0)
            });
            let _ = reply.send(res);
        }
        WriteCommand::DeleteHotCue {
            track_id,
            slot,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| {
                let slot_i64 = cue_slot_to_i64(slot);
                let rows = tx.execute(
                    "DELETE FROM cues WHERE track_id = ?1 AND slot = ?2",
                    params![track_id, slot_i64],
                )?;
                Ok(rows > 0)
            });
            let _ = reply.send(res);
        }
        WriteCommand::ReplaceTrackCues {
            track_id,
            cues,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                replace_track_cues_tx(tx, track_id, &cues, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::ReplaceBeatGrid {
            track_id,
            grid,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                write_beat_grid_tx(tx, track_id, grid.as_ref(), now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::ImportRekordboxDoc { doc, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                import_rekordbox_doc_tx(tx, &doc, now)
            });
            let _ = reply.send(res);
        }
        other => execute_domain_sync_cmd(conn, other, metrics),
    }
}

fn execute_domain_sync_cmd(conn: &mut Connection, cmd: WriteCommand, metrics: &WriterMetricsInner) {
    match cmd {
        cmd @ (WriteCommand::UpsertTrackMir { .. }
        | WriteCommand::ApplyBarOneReanchor { .. }
        | WriteCommand::UpsertTrackEmbeddingsSync { .. }
        | WriteCommand::CreateSetPlan { .. }
        | WriteCommand::CommitSetPlanRevision { .. }
        | WriteCommand::RevertSetPlanRevision { .. }
        | WriteCommand::DeleteSetPlan { .. }
        | WriteCommand::AppendSetPlanMessage { .. }
        | WriteCommand::DeleteSetPlanMessages { .. }) => {
            execute_mir_and_set_plan_cmd(conn, cmd, metrics);
        }
        cmd @ (WriteCommand::RecordAiTrace { .. }
        | WriteCommand::InsertAiTrace { .. }
        | WriteCommand::AppendAiTraceSpans { .. }
        | WriteCommand::FinishAiTrace { .. }
        | WriteCommand::DeleteAiTrace { .. }
        | WriteCommand::InsertAiTraceFeedback { .. }) => {
            execute_ai_trace_sync_cmd(conn, cmd, metrics);
        }
        playlist_cmd => execute_playlist_sync_cmd(conn, playlist_cmd, metrics),
    }
}

fn execute_mir_and_set_plan_cmd(
    conn: &mut Connection,
    cmd: WriteCommand,
    metrics: &WriterMetricsInner,
) {
    match cmd {
        WriteCommand::UpsertTrackMir {
            track_id,
            mir,
            phrases,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                upsert_track_mir_tx(tx, track_id, &mir, now)?;
                replace_track_phrases_tx(tx, track_id, &phrases)
            });
            let _ = reply.send(res);
        }
        WriteCommand::ApplyBarOneReanchor {
            track_id,
            grid,
            phrases,
            patch,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                apply_bar_one_reanchor_tx(tx, track_id, &grid, &phrases, &patch, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::UpsertTrackEmbeddingsSync {
            track_id,
            model_id,
            entries,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                upsert_track_embeddings_tx(tx, track_id, &model_id, &entries, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::CreateSetPlan { input, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, now| create_set_plan_tx(tx, &input, now));
            let _ = reply.send(res);
        }
        WriteCommand::CommitSetPlanRevision { input, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                commit_set_plan_revision_tx(tx, &input, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::RevertSetPlanRevision {
            plan_id,
            target_revision,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                revert_set_plan_revision_tx(tx, &plan_id, target_revision, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::DeleteSetPlan { plan_id, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| {
                let rows = tx.execute("DELETE FROM set_plans WHERE id = ?1", params![plan_id])?;
                Ok(rows > 0)
            });
            let _ = reply.send(res);
        }
        WriteCommand::AppendSetPlanMessage { input, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                append_set_plan_message_tx(tx, &input, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::DeleteSetPlanMessages { plan_id, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| {
                let rows = tx.execute(
                    "DELETE FROM set_plan_messages WHERE plan_id = ?1",
                    params![plan_id],
                )?;
                Ok(rows)
            });
            let _ = reply.send(res);
        }
        _ => {}
    }
}

fn execute_ai_trace_sync_cmd(
    conn: &mut Connection,
    cmd: WriteCommand,
    metrics: &WriterMetricsInner,
) {
    match cmd {
        WriteCommand::RecordAiTrace {
            trace,
            spans,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| {
                record_ai_trace_tx(tx, &trace, &spans)
            });
            let _ = reply.send(res);
        }
        WriteCommand::InsertAiTrace { trace, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| insert_ai_trace_tx(tx, &trace));
            let _ = reply.send(res);
        }
        WriteCommand::AppendAiTraceSpans { spans, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| {
                append_ai_trace_spans_tx(tx, &spans)
            });
            let _ = reply.send(res);
        }
        WriteCommand::FinishAiTrace { update, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| finish_ai_trace_tx(tx, &update));
            let _ = reply.send(res);
        }
        WriteCommand::DeleteAiTrace { trace_id, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| {
                let rows = tx.execute(
                    "DELETE FROM ai_traces WHERE trace_id = ?1",
                    params![trace_id],
                )?;
                Ok(rows > 0)
            });
            let _ = reply.send(res);
        }
        WriteCommand::InsertAiTraceFeedback { feedback, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                insert_ai_trace_feedback_tx(tx, &feedback, now)
            });
            let _ = reply.send(res);
        }
        _ => {}
    }
}

fn execute_artwork_maintenance_cmd(
    conn: &mut Connection,
    cmd: WriteCommand,
    metrics: &WriterMetricsInner,
) {
    match cmd {
        WriteCommand::UpsertArtwork { artwork, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                upsert_artwork_tx(tx, &artwork, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::ExternalizeArtwork {
            artwork_id,
            local_path,
            mime_type,
            width,
            height,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| {
                externalize_artwork_tx(tx, artwork_id, &local_path, &mime_type, width, height)
            });
            let _ = reply.send(res);
        }
        WriteCommand::Vacuum { reply } => {
            let res = conn
                .execute_batch("VACUUM; PRAGMA wal_checkpoint(TRUNCATE);")
                .map_err(DbError::from);
            if res.is_ok() {
                metrics.sync_ops.fetch_add(1, Ordering::Relaxed);
            }
            let _ = reply.send(res);
        }
        _ => {}
    }
}

fn execute_playlist_sync_cmd(
    conn: &mut Connection,
    cmd: WriteCommand,
    metrics: &WriterMetricsInner,
) {
    match cmd {
        WriteCommand::CreatePlaylist {
            parent_id,
            name,
            is_folder,
            sort_order,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                create_playlist_tx(tx, parent_id, &name, is_folder, sort_order, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::RenamePlaylist {
            playlist_id,
            name,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                let rows = tx.execute(
                    "UPDATE playlists SET name = ?2, updated_at = ?3 WHERE id = ?1",
                    params![playlist_id, name, now],
                )?;
                Ok(rows > 0)
            });
            let _ = reply.send(res);
        }
        WriteCommand::MovePlaylist {
            playlist_id,
            new_parent_id,
            sort_order,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                move_playlist_tx(tx, playlist_id, new_parent_id, sort_order, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::AddTracksToPlaylist {
            playlist_id,
            track_ids,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                add_tracks_to_playlist_tx(tx, playlist_id, &track_ids, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::RemoveTrackFromPlaylist {
            playlist_id,
            track_id,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                remove_track_from_playlist_tx(tx, playlist_id, track_id, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::RemovePlaylistPosition {
            playlist_id,
            position,
            reply,
        } => {
            let res = run_sync_tx(conn, metrics, |tx, now| {
                remove_playlist_position_tx(tx, playlist_id, position, now)
            });
            let _ = reply.send(res);
        }
        WriteCommand::DeletePlaylist { playlist_id, reply } => {
            let res = run_sync_tx(conn, metrics, |tx, _now| {
                let rows =
                    tx.execute("DELETE FROM playlists WHERE id = ?1", params![playlist_id])?;
                Ok(rows > 0)
            });
            let _ = reply.send(res);
        }
        _ => {}
    }
}

fn run_sync_tx<T>(
    conn: &mut Connection,
    metrics: &WriterMetricsInner,
    f: impl FnOnce(&Transaction<'_>, i64) -> Result<T>,
) -> Result<T> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let now = now_unix_secs();
    let out = f(&tx, now)?;
    tx.commit()?;
    metrics.sync_ops.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}

fn execute_upsert_track_stmt(
    stmt: &mut rusqlite::Statement<'_>,
    track: &TrackUpsert,
    now: i64,
) -> Result<i64> {
    let meta = &track.metadata;
    let uuid_str = meta.id.to_string();
    let numeric_id = meta
        .numeric_id
        .map(|v| {
            i64::try_from(v)
                .map_err(|_| DbError::InvalidArgument(format!("numeric_id overflows i64: {v}")))
        })
        .transpose()?;
    let file_size = i64::try_from(meta.file_size_bytes).map_err(|_| {
        DbError::InvalidArgument(format!("file_size overflows i64: {}", meta.file_size_bytes))
    })?;
    let audio_hash = meta.audio_hash.map(opendj_core::AudioHash::to_hex);
    let format_str = format_to_db_str(meta.file_format);
    let year = meta.year.map(i64::from);
    let track_number = meta.track_number.map(i64::from);
    let disc_number = meta.disc_number.map(i64::from);
    let duration_ms = i64::from(meta.duration_ms);
    let sample_rate_hz = i64::from(meta.sample_rate_hz);
    let channels = i64::from(meta.channels);
    let bitrate_kbps = meta.bitrate_kbps.map(i64::from);
    let bpm_x100 = meta.bpm_x100.map(i64::from);
    let musical_key_id = meta.key.map(|k| i64::from(k.index()));
    let lufs_x100 = track.lufs_x100.map(i64::from);
    let true_peak_x100 = track.true_peak_x100.map(i64::from);
    let auto_gain_x100 = track.auto_gain_x100.map(i64::from);
    let rating = i64::from(meta.rating);
    let color_id = meta.color_id.map(i64::from);
    let play_count = i64::from(meta.play_count);
    let disable_quantize = i64::from(meta.disable_quantize);
    let hot_cue_auto_load = i64::from(meta.hot_cue_auto_load);
    let anlz_dir = track
        .anlz_dir
        .as_deref()
        .or(meta.analysis_data_path.as_deref());
    let anlz_version = track.anlz_version.map(i64::from);

    let id: i64 = stmt.query_row(
        params![
            uuid_str,
            numeric_id,
            meta.file_path,
            file_size,
            track.mtime_ns,
            audio_hash,
            format_str,
            meta.title,
            meta.artist,
            meta.album,
            meta.album_artist,
            meta.remixer,
            meta.composer,
            meta.genre,
            meta.label,
            meta.comment,
            meta.isrc,
            year,
            track_number,
            disc_number,
            duration_ms,
            sample_rate_hz,
            channels,
            bitrate_kbps,
            bpm_x100,
            musical_key_id,
            lufs_x100,
            true_peak_x100,
            auto_gain_x100,
            rating,
            color_id,
            play_count,
            meta.date_added,
            track.artwork_id,
            disable_quantize,
            hot_cue_auto_load,
            anlz_dir,
            anlz_version,
            track.analyzed_at,
            now,
            now,
        ],
        |row| row.get(0),
    )?;
    Ok(id)
}

fn apply_analysis_update_tx(
    tx: &Transaction<'_>,
    update: &TrackAnalysisUpdate,
    now: i64,
) -> Result<()> {
    let track_id = resolve_track_selector_tx(tx, &update.target)?;
    let audio_hash = update.audio_hash.map(opendj_core::AudioHash::to_hex);
    let duration_ms = update.duration_ms.map(i64::from);
    let sample_rate_hz = update.sample_rate_hz.map(i64::from);
    let channels = update.channels.map(i64::from);
    let bitrate_kbps = update.bitrate_kbps.map(i64::from);
    let bpm_x100 = update.bpm_x100.map(i64::from);
    let musical_key_id = update.key.map(|k| i64::from(k.index()));
    let lufs_x100 = update.lufs_x100.map(i64::from);
    let true_peak_x100 = update.true_peak_x100.map(i64::from);
    let auto_gain_x100 = update.auto_gain_x100.map(i64::from);
    let anlz_version = update.anlz_version.map(i64::from);
    let analyzed_at = update.analyzed_at.unwrap_or(now);

    tx.execute(
        "UPDATE tracks SET \
            audio_hash     = COALESCE(?2, audio_hash), \
            duration_ms    = COALESCE(?3, duration_ms), \
            sample_rate_hz = COALESCE(?4, sample_rate_hz), \
            channels       = COALESCE(?5, channels), \
            bitrate_kbps   = COALESCE(?6, bitrate_kbps), \
            bpm_x100       = COALESCE(?7, bpm_x100), \
            musical_key_id = COALESCE(?8, musical_key_id), \
            lufs_x100      = COALESCE(?9, lufs_x100), \
            true_peak_x100 = COALESCE(?10, true_peak_x100), \
            auto_gain_x100 = COALESCE(?11, auto_gain_x100), \
            anlz_dir       = COALESCE(?12, anlz_dir), \
            anlz_version   = COALESCE(?13, anlz_version), \
            analyzed_at    = ?14, \
            updated_at     = ?15 \
         WHERE id = ?1",
        params![
            track_id,
            audio_hash,
            duration_ms,
            sample_rate_hz,
            channels,
            bitrate_kbps,
            bpm_x100,
            musical_key_id,
            lufs_x100,
            true_peak_x100,
            auto_gain_x100,
            update.anlz_dir,
            anlz_version,
            analyzed_at,
            now,
        ],
    )?;

    if let Some(grid) = &update.beat_grid {
        write_beat_grid_tx(tx, track_id, Some(grid), now)?;
    }
    if let Some(mir) = &update.mir_features {
        upsert_track_mir_tx(tx, track_id, mir, now)?;
    }
    if let Some(phrases) = &update.phrases {
        replace_track_phrases_tx(tx, track_id, phrases)?;
    }
    Ok(())
}

fn resolve_track_selector_tx(tx: &Transaction<'_>, selector: &TrackSelector) -> Result<i64> {
    let found: Option<i64> = match selector {
        TrackSelector::Id(id) => tx
            .query_row("SELECT id FROM tracks WHERE id = ?1", params![id], |r| {
                r.get(0)
            })
            .optional()?,
        TrackSelector::Uuid(uuid) => {
            let uuid_str = uuid.to_string();
            tx.query_row(
                "SELECT id FROM tracks WHERE uuid = ?1",
                params![uuid_str],
                |r| r.get(0),
            )
            .optional()?
        }
        TrackSelector::FilePath(path) => tx
            .query_row(
                "SELECT id FROM tracks WHERE file_path = ?1",
                params![path],
                |r| r.get(0),
            )
            .optional()?,
    };
    found.ok_or_else(|| DbError::NotFound(format!("track not found for selector {selector:?}")))
}

fn upsert_artwork_tx(tx: &Transaction<'_>, artwork: &ArtworkInput, now: i64) -> Result<i64> {
    let id: i64 = tx.query_row(
        "INSERT INTO artwork (hash, mime_type, bytes, local_path, width, height, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) \
         ON CONFLICT(hash) DO UPDATE SET \
             mime_type  = excluded.mime_type, \
             bytes      = COALESCE(excluded.bytes, artwork.bytes), \
             local_path = COALESCE(excluded.local_path, artwork.local_path), \
             width      = CASE WHEN excluded.width > 0 THEN excluded.width ELSE artwork.width END, \
             height     = CASE WHEN excluded.height > 0 THEN excluded.height ELSE artwork.height END \
         RETURNING id",
        params![
            artwork.hash,
            artwork.mime_type,
            artwork.bytes,
            artwork.local_path,
            i64::from(artwork.width),
            i64::from(artwork.height),
            now,
        ],
        |row| row.get(0),
    )?;
    Ok(id)
}

fn externalize_artwork_tx(
    tx: &Transaction<'_>,
    artwork_id: i64,
    local_path: &str,
    mime_type: &str,
    width: u32,
    height: u32,
) -> Result<bool> {
    let rows = tx.execute(
        "UPDATE artwork \
         SET bytes = NULL, local_path = ?2, mime_type = ?3, width = ?4, height = ?5 \
         WHERE id = ?1",
        params![
            artwork_id,
            local_path,
            mime_type,
            i64::from(width),
            i64::from(height),
        ],
    )?;
    Ok(rows > 0)
}

pub(crate) fn write_beat_grid_tx(
    tx: &Transaction<'_>,
    track_id: i64,
    grid: Option<&BeatGrid>,
    now: i64,
) -> Result<()> {
    let Some(grid) = grid else {
        tx.execute(
            "DELETE FROM beat_grids WHERE track_id = ?1",
            params![track_id],
        )?;
        return Ok(());
    };
    grid.validate()?;

    let mode = i64::from(grid.mode.to_pqt2_byte());
    let adjust = i64::from(grid.beat_adjust_offset);
    let num_offset = i64::from(grid.beat_num_offset);
    let checksum = i64::from(grid.pqtz_checksum());

    tx.execute(
        "INSERT INTO beat_grids (track_id, mode, beat_adjust_offset, beat_num_offset, pqtz_checksum, updated_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
         ON CONFLICT(track_id) DO UPDATE SET \
             mode               = excluded.mode, \
             beat_adjust_offset = excluded.beat_adjust_offset, \
             beat_num_offset    = excluded.beat_num_offset, \
             pqtz_checksum      = excluded.pqtz_checksum, \
             updated_at         = excluded.updated_at",
        params![track_id, mode, adjust, num_offset, checksum, now],
    )?;

    tx.execute(
        "DELETE FROM beat_entries WHERE track_id = ?1",
        params![track_id],
    )?;

    let mut stmt = tx.prepare(
        "INSERT INTO beat_entries (track_id, beat_index, beat_num, bpm_x100, time_ms, time_us) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
    )?;
    for (idx, entry) in grid.entries.iter().enumerate() {
        let idx_i64 = i64::try_from(idx)
            .map_err(|_| DbError::InvalidArgument(format!("beat_index overflows i64: {idx}")))?;
        stmt.execute(params![
            track_id,
            idx_i64,
            i64::from(entry.beat_num),
            i64::from(entry.bpm_x100),
            i64::from(entry.time_ms),
            i64::from(entry.time_us),
        ])?;
    }
    Ok(())
}

fn cue_slot_to_i64(slot: CueSlot) -> i64 {
    match slot {
        CueSlot::Memory => -1,
        CueSlot::Hot(idx) => i64::from(idx),
    }
}

fn validate_cue_set(cues: &[Cue]) -> Result<()> {
    let mut active_loops: usize = 0;
    for cue in cues {
        cue.validate()?;
        if cue.is_active_loop {
            active_loops += 1;
        }
    }
    if active_loops > 1 {
        return Err(DbError::InvalidArgument(
            "at most one active loop is allowed per track".to_owned(),
        ));
    }
    Ok(())
}

fn upsert_cue_tx(tx: &Transaction<'_>, track_id: i64, cue: &Cue, now: i64) -> Result<i64> {
    cue.validate()?;

    if cue.is_active_loop {
        tx.execute(
            "UPDATE cues SET is_active_loop = 0, updated_at = ?2 \
             WHERE track_id = ?1 AND is_active_loop = 1",
            params![track_id, now],
        )?;
    }

    let slot_i64 = cue_slot_to_i64(cue.slot);
    let is_active_loop = i64::from(cue.is_active_loop);
    let in_ms = i64::from(cue.in_time_ms);
    let in_micros = i64::from(cue.in_time_us);
    let out_ms = cue.out_time_ms.map(i64::from);
    let out_micros = i64::from(cue.out_time_us);
    let (loop_num, loop_den) = match cue.loop_fraction {
        Some(f) => (Some(i64::from(f.numerator)), Some(i64::from(f.denominator))),
        None => (None, None),
    };
    let (has_color, color_id, color_table_index, r, g, b) = match cue.color {
        Some(c) => (
            1_i64,
            Some(i64::from(c.color_id)),
            c.color_table_index.map(i64::from),
            Some(i64::from(c.r)),
            Some(i64::from(c.g)),
            Some(i64::from(c.b)),
        ),
        None => (0_i64, None, None, None, None, None),
    };
    let in_seek = cue.in_seek_info.map(opendj_core::CueSeekInfo::to_csv);
    let out_seek = cue.out_seek_info.map(opendj_core::CueSeekInfo::to_csv);
    let (in_mpeg_frame, out_mpeg_frame, in_mpeg_abs, out_mpeg_abs) = match cue.mpeg_info {
        Some(m) => (
            Some(i64::from(m.in_mpeg_frame)),
            Some(i64::from(m.out_mpeg_frame)),
            Some(i64::from(m.in_mpeg_abs)),
            Some(i64::from(m.out_mpeg_abs)),
        ),
        None => (None, None, None, None),
    };

    let sql = match cue.slot {
        CueSlot::Hot(_) => UPSERT_HOT_CUE_SQL,
        CueSlot::Memory => UPSERT_MEMORY_CUE_SQL,
    };

    let id: i64 = tx.query_row(
        sql,
        params![
            track_id,
            slot_i64,
            is_active_loop,
            in_ms,
            in_micros,
            out_ms,
            out_micros,
            loop_num,
            loop_den,
            has_color,
            color_id,
            color_table_index,
            r,
            g,
            b,
            cue.comment,
            in_seek,
            out_seek,
            in_mpeg_frame,
            out_mpeg_frame,
            in_mpeg_abs,
            out_mpeg_abs,
            now,
            now,
        ],
        |row| row.get(0),
    )?;
    Ok(id)
}

fn replace_track_cues_tx(
    tx: &Transaction<'_>,
    track_id: i64,
    cues: &[Cue],
    now: i64,
) -> Result<Vec<i64>> {
    validate_cue_set(cues)?;
    tx.execute("DELETE FROM cues WHERE track_id = ?1", params![track_id])?;
    let mut ids = Vec::with_capacity(cues.len());
    for cue in cues {
        ids.push(upsert_cue_tx(tx, track_id, cue, now)?);
    }
    Ok(ids)
}

fn create_playlist_tx(
    tx: &Transaction<'_>,
    parent_id: Option<i64>,
    name: &str,
    is_folder: bool,
    sort_order: Option<i32>,
    now: i64,
) -> Result<i64> {
    if let Some(pid) = parent_id {
        ensure_folder_exists_tx(tx, pid)?;
    }

    let order = match sort_order {
        Some(v) => i64::from(v),
        None => tx.query_row(
            "SELECT COALESCE(MAX(sort_order) + 1, 0) FROM playlists WHERE parent_id IS ?1",
            params![parent_id],
            |row| row.get::<_, i64>(0),
        )?,
    };

    let id: i64 = tx.query_row(
        "INSERT INTO playlists (parent_id, name, is_folder, sort_order, created_at, updated_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
         RETURNING id",
        params![parent_id, name, i64::from(is_folder), order, now, now],
        |row| row.get(0),
    )?;
    Ok(id)
}

fn ensure_folder_exists_tx(tx: &Transaction<'_>, folder_id: i64) -> Result<()> {
    let is_folder: Option<i64> = tx
        .query_row(
            "SELECT is_folder FROM playlists WHERE id = ?1",
            params![folder_id],
            |row| row.get(0),
        )
        .optional()?;
    match is_folder {
        Some(1) => Ok(()),
        Some(_) => Err(DbError::InvalidArgument(format!(
            "playlist {folder_id} is not a folder"
        ))),
        None => Err(DbError::NotFound(format!(
            "parent folder {folder_id} does not exist"
        ))),
    }
}

fn move_playlist_tx(
    tx: &Transaction<'_>,
    playlist_id: i64,
    new_parent_id: Option<i64>,
    sort_order: i32,
    now: i64,
) -> Result<bool> {
    if let Some(pid) = new_parent_id {
        ensure_folder_exists_tx(tx, pid)?;
        let mut cursor = Some(pid);
        while let Some(ancestor_id) = cursor {
            if ancestor_id == playlist_id {
                return Err(DbError::InvalidArgument(format!(
                    "cannot move folder {playlist_id} into its own subtree {pid}"
                )));
            }
            cursor = tx
                .query_row(
                    "SELECT parent_id FROM playlists WHERE id = ?1",
                    params![ancestor_id],
                    |row| row.get::<_, Option<i64>>(0),
                )
                .optional()?
                .flatten();
        }
    }

    let rows = tx.execute(
        "UPDATE playlists SET parent_id = ?2, sort_order = ?3, updated_at = ?4 WHERE id = ?1",
        params![playlist_id, new_parent_id, i64::from(sort_order), now],
    )?;
    Ok(rows > 0)
}

fn add_tracks_to_playlist_tx(
    tx: &Transaction<'_>,
    playlist_id: i64,
    track_ids: &[i64],
    now: i64,
) -> Result<usize> {
    let is_folder: Option<i64> = tx
        .query_row(
            "SELECT is_folder FROM playlists WHERE id = ?1",
            params![playlist_id],
            |row| row.get(0),
        )
        .optional()?;
    match is_folder {
        Some(0) => {}
        Some(_) => {
            return Err(DbError::InvalidArgument(format!(
                "cannot add tracks directly to folder {playlist_id}"
            )));
        }
        None => {
            return Err(DbError::NotFound(format!(
                "playlist {playlist_id} does not exist"
            )));
        }
    }

    if track_ids.is_empty() {
        return Ok(0);
    }

    let start_pos: i64 = tx.query_row(
        "SELECT COALESCE(MAX(position) + 1, 0) FROM playlist_tracks WHERE playlist_id = ?1",
        params![playlist_id],
        |row| row.get(0),
    )?;

    let mut stmt = tx.prepare(
        "INSERT INTO playlist_tracks (playlist_id, track_id, position, added_at) \
         VALUES (?1, ?2, ?3, ?4)",
    )?;
    for (offset, &track_id) in track_ids.iter().enumerate() {
        let offset_i64 = i64::try_from(offset).map_err(|_| {
            DbError::InvalidArgument(format!("playlist position overflows i64: {offset}"))
        })?;
        stmt.execute(params![playlist_id, track_id, start_pos + offset_i64, now])?;
    }

    tx.execute(
        "UPDATE playlists SET updated_at = ?2 WHERE id = ?1",
        params![playlist_id, now],
    )?;
    Ok(track_ids.len())
}

fn remove_track_from_playlist_tx(
    tx: &Transaction<'_>,
    playlist_id: i64,
    track_id: i64,
    now: i64,
) -> Result<usize> {
    let removed = tx.execute(
        "DELETE FROM playlist_tracks WHERE playlist_id = ?1 AND track_id = ?2",
        params![playlist_id, track_id],
    )?;
    if removed > 0 {
        compact_playlist_positions_tx(tx, playlist_id)?;
        tx.execute(
            "UPDATE playlists SET updated_at = ?2 WHERE id = ?1",
            params![playlist_id, now],
        )?;
    }
    Ok(removed)
}

fn remove_playlist_position_tx(
    tx: &Transaction<'_>,
    playlist_id: i64,
    position: u32,
    now: i64,
) -> Result<bool> {
    let removed = tx.execute(
        "DELETE FROM playlist_tracks WHERE playlist_id = ?1 AND position = ?2",
        params![playlist_id, i64::from(position)],
    )?;
    if removed > 0 {
        compact_playlist_positions_tx(tx, playlist_id)?;
        tx.execute(
            "UPDATE playlists SET updated_at = ?2 WHERE id = ?1",
            params![playlist_id, now],
        )?;
        Ok(true)
    } else {
        Ok(false)
    }
}

fn compact_playlist_positions_tx(tx: &Transaction<'_>, playlist_id: i64) -> Result<()> {
    let remaining: Vec<(i64, i64)> = {
        let mut stmt = tx.prepare(
            "SELECT track_id, added_at FROM playlist_tracks \
             WHERE playlist_id = ?1 ORDER BY position ASC",
        )?;
        let rows = stmt.query_map(params![playlist_id], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?))
        })?;
        let mut items = Vec::new();
        for row_res in rows {
            items.push(row_res?);
        }
        items
    };

    tx.execute(
        "DELETE FROM playlist_tracks WHERE playlist_id = ?1",
        params![playlist_id],
    )?;

    let mut insert_stmt = tx.prepare(
        "INSERT INTO playlist_tracks (playlist_id, track_id, position, added_at) \
         VALUES (?1, ?2, ?3, ?4)",
    )?;
    for (idx, (track_id, added_at)) in remaining.into_iter().enumerate() {
        let pos = i64::try_from(idx).map_err(|_| {
            DbError::InvalidArgument(format!("playlist position overflows i64: {idx}"))
        })?;
        insert_stmt.execute(params![playlist_id, track_id, pos, added_at])?;
    }
    Ok(())
}

fn import_rekordbox_doc_tx(
    tx: &Transaction<'_>,
    doc: &RekordboxXml,
    now: i64,
) -> Result<ImportSummary> {
    let mut summary = ImportSummary::default();
    let mut existing_paths: HashMap<String, i64> = {
        let mut stmt = tx.prepare("SELECT file_path, id FROM tracks")?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })?;
        let mut map = HashMap::new();
        for row_res in rows {
            let (path, id) = row_res?;
            map.insert(path, id);
        }
        map
    };

    let mut xml_id_to_db_id: HashMap<TrackId, i64> = HashMap::with_capacity(doc.tracks.len());

    {
        let mut upsert_stmt = tx.prepare(UPSERT_TRACK_SQL)?;
        for xml_track in &doc.tracks {
            let mut metadata = xml_track.metadata.clone();
            if metadata.file_path.is_empty() {
                metadata.file_path = format!("rekordbox-track://{}", metadata.id);
            }
            let upsert = TrackUpsert::from_metadata(metadata);
            upsert.validate()?;

            let existed = existing_paths.contains_key(&upsert.metadata.file_path);
            let db_id = execute_upsert_track_stmt(&mut upsert_stmt, &upsert, now)?;
            existing_paths.insert(upsert.metadata.file_path.clone(), db_id);
            xml_id_to_db_id.insert(xml_track.metadata.id, db_id);

            if existed {
                summary.tracks_updated += 1;
            } else {
                summary.tracks_imported += 1;
            }

            if let Some(grid) = &xml_track.beat_grid {
                write_beat_grid_tx(tx, db_id, Some(grid), now)?;
                summary.beat_grids_imported += 1;
            }

            if !xml_track.cues.is_empty() {
                let ids = replace_track_cues_tx(tx, db_id, &xml_track.cues, now)?;
                summary.cues_imported += ids.len();
            }
        }
    }

    for (idx, node) in doc.root_playlists().iter().enumerate() {
        let sort_order = i32::try_from(idx).unwrap_or(i32::MAX);
        import_playlist_node_tx(
            tx,
            None,
            sort_order,
            node,
            &xml_id_to_db_id,
            &mut summary,
            now,
        )?;
    }

    Ok(summary)
}

fn import_playlist_node_tx(
    tx: &Transaction<'_>,
    parent_id: Option<i64>,
    sort_order: i32,
    node: &PlaylistNode,
    xml_id_to_db_id: &HashMap<TrackId, i64>,
    summary: &mut ImportSummary,
    now: i64,
) -> Result<()> {
    match node {
        PlaylistNode::Folder { name, children, .. } => {
            let display_name = if name.trim().is_empty() {
                "Untitled Folder"
            } else {
                name.as_str()
            };
            let folder_id =
                create_playlist_tx(tx, parent_id, display_name, true, Some(sort_order), now)?;
            summary.folders_created += 1;
            for (idx, child) in children.iter().enumerate() {
                let child_order = i32::try_from(idx).unwrap_or(i32::MAX);
                import_playlist_node_tx(
                    tx,
                    Some(folder_id),
                    child_order,
                    child,
                    xml_id_to_db_id,
                    summary,
                    now,
                )?;
            }
        }
        PlaylistNode::Playlist {
            name, track_ids, ..
        } => {
            let display_name = if name.trim().is_empty() {
                "Untitled Playlist"
            } else {
                name.as_str()
            };
            let playlist_id =
                create_playlist_tx(tx, parent_id, display_name, false, Some(sort_order), now)?;
            summary.playlists_created += 1;

            let mut resolved = Vec::with_capacity(track_ids.len());
            for &tid in track_ids {
                if let Some(&db_id) = xml_id_to_db_id.get(&tid) {
                    resolved.push(db_id);
                } else if let Some(db_id) = lookup_track_id_fallback_tx(tx, tid)? {
                    resolved.push(db_id);
                } else {
                    summary.skipped_playlist_refs += 1;
                }
            }
            if !resolved.is_empty() {
                summary.playlist_entries_linked +=
                    add_tracks_to_playlist_tx(tx, playlist_id, &resolved, now)?;
            }
        }
    }
    Ok(())
}

fn lookup_track_id_fallback_tx(tx: &Transaction<'_>, tid: TrackId) -> Result<Option<i64>> {
    let uuid_str = tid.to_string();
    if let Some(id) = tx
        .query_row(
            "SELECT id FROM tracks WHERE uuid = ?1",
            params![uuid_str],
            |r| r.get::<_, i64>(0),
        )
        .optional()?
    {
        return Ok(Some(id));
    }
    if let Some(num) = tid.as_u64()
        && let Ok(num_i64) = i64::try_from(num)
    {
        return Ok(tx
            .query_row(
                "SELECT id FROM tracks WHERE numeric_id = ?1",
                params![num_i64],
                |r| r.get::<_, i64>(0),
            )
            .optional()?);
    }
    Ok(None)
}
