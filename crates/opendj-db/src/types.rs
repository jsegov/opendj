//! Domain-aligned DTOs, query/sort specifications, and conversion helpers for `opendj-db`.

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use opendj_core::{
    AudioHash, BeatGrid, Cue, EmbeddingQuant, EmbeddingScope, FunctionalRole, LoudnessInfo,
    MusicalKey, TrackFileFormat, TrackId, TrackMetadata, TrackMirFeatures, TrackPhrase, VocalClass,
};
use serde::{Deserialize, Serialize};

use crate::{DbError, Result};

pub use crate::traces::{
    AiTraceDetail, AiTraceFeedbackRecord, AiTraceFilter, AiTraceSpanRecord, AiTraceSummary,
    FinishAiTraceUpdate, NewAiTrace, NewAiTraceFeedback, NewAiTraceSpan,
};

/// Default bounded channel capacity for the dedicated writer thread.
pub const DEFAULT_WRITER_CHANNEL_CAPACITY: usize = 4_096;

/// Default maximum operations coalesced per `SQLite` WAL batch transaction (target: 50–100).
pub const DEFAULT_WRITER_BATCH_SIZE: usize = 64;

/// Default maximum wait before flushing a partial batch when no `flush()` barrier is pending.
pub const DEFAULT_WRITER_FLUSH_INTERVAL: Duration = Duration::from_millis(15);

/// Configuration for the dedicated single-writer batched persistence thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriterConfig {
    /// Bounded MPSC queue capacity providing natural backpressure to analysis workers.
    pub channel_capacity: usize,
    /// Number of batched track/analysis operations coalesced per `SQLite` transaction.
    pub batch_size: usize,
    /// Maximum coalescing delay before committing a partially filled batch.
    pub flush_interval: Duration,
}

impl Default for WriterConfig {
    fn default() -> Self {
        Self {
            channel_capacity: DEFAULT_WRITER_CHANNEL_CAPACITY,
            batch_size: DEFAULT_WRITER_BATCH_SIZE,
            flush_interval: DEFAULT_WRITER_FLUSH_INTERVAL,
        }
    }
}

/// Configuration for opening [`crate::LibraryDb`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DbConfig {
    /// Dedicated writer thread batching & queue configuration.
    pub writer: WriterConfig,
    /// Maximum idle concurrent reader connections kept warm in the reader pool.
    pub max_idle_readers: usize,
}

impl Default for DbConfig {
    fn default() -> Self {
        Self {
            writer: WriterConfig::default(),
            max_idle_readers: 16,
        }
    }
}

/// Runtime telemetry counters for the dedicated batched writer thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WriterMetrics {
    /// Total batched transactions committed by the writer thread.
    pub batches_committed: u64,
    /// Total individual batched operations (track upserts & analysis updates) committed.
    pub batched_ops_committed: u64,
    /// Total synchronous mutation transactions committed (cues, beatgrids, playlists, imports).
    pub sync_ops_committed: u64,
}

/// Persisted track row combining [`TrackMetadata`] with filesystem stats, loudness, and analysis state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackRecord {
    /// Internal `SQLite` row identifier (`tracks.id`).
    pub id: i64,
    /// Core domain metadata (`uuid`, `file_path`, tags, BPM, key, rating, flags).
    pub metadata: TrackMetadata,
    /// Last-modified filesystem timestamp in nanoseconds since the Unix epoch.
    pub mtime_ns: i64,
    /// Integrated loudness stored as `LUFS * 100` (e.g. `-850` for `-8.50` LUFS).
    pub lufs_x100: Option<i32>,
    /// True peak stored as `dBTP * 100` (e.g. `-30` for `-0.30` dBTP).
    pub true_peak_x100: Option<i32>,
    /// Auto-gain adjustment stored as `dB * 100`.
    pub auto_gain_x100: Option<i32>,
    /// Foreign key to `artwork.id`, if linked.
    pub artwork_id: Option<i64>,
    /// Relative or absolute local ANLZ cache directory path.
    pub anlz_dir: Option<String>,
    /// Monotonic local ANLZ format/schema version written for this track.
    pub anlz_version: Option<u32>,
    /// Unix timestamp (seconds) when analysis last completed.
    pub analyzed_at: Option<i64>,
    /// Unix timestamp (seconds) when this track row was inserted.
    pub created_at: i64,
    /// Unix timestamp (seconds) when this track row was last updated.
    pub updated_at: i64,
}

impl TrackRecord {
    /// Reconstructs [`LoudnessInfo`] when `lufs_x100`, `true_peak_x100`, and `auto_gain_x100`
    /// are all populated.
    #[must_use]
    pub fn loudness_info(&self) -> Option<LoudnessInfo> {
        Some(LoudnessInfo {
            integrated_lufs: x100_to_f32(self.lufs_x100?),
            true_peak_dbtp: x100_to_f32(self.true_peak_x100?),
            auto_gain_db: x100_to_f32(self.auto_gain_x100?),
            loudness_range_lu: None,
        })
    }
}

/// Input payload for inserting or updating a track row (by `file_path`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackUpsert {
    /// Core track metadata (validated before persistence).
    pub metadata: TrackMetadata,
    /// Filesystem modification time in nanoseconds since Unix epoch.
    pub mtime_ns: i64,
    /// Optional integrated loudness (`LUFS * 100`).
    pub lufs_x100: Option<i32>,
    /// Optional true peak (`dBTP * 100`).
    pub true_peak_x100: Option<i32>,
    /// Optional `AutoGain` (`dB * 100`).
    pub auto_gain_x100: Option<i32>,
    /// Optional `artwork.id` foreign key.
    pub artwork_id: Option<i64>,
    /// Optional local ANLZ directory path.
    pub anlz_dir: Option<String>,
    /// Optional local ANLZ writer version.
    pub anlz_version: Option<u32>,
    /// Optional Unix timestamp (seconds) when analysis completed.
    pub analyzed_at: Option<i64>,
}

impl TrackUpsert {
    /// Builds a [`TrackUpsert`] from [`TrackMetadata`] with default filesystem/analysis fields.
    #[must_use]
    pub fn from_metadata(metadata: TrackMetadata) -> Self {
        let anlz_dir = metadata.analysis_data_path.clone();
        Self {
            metadata,
            mtime_ns: 0,
            lufs_x100: None,
            true_peak_x100: None,
            auto_gain_x100: None,
            artwork_id: None,
            anlz_dir,
            anlz_version: None,
            analyzed_at: None,
        }
    }

    /// Populates `lufs_x100`, `true_peak_x100`, and `auto_gain_x100` from [`LoudnessInfo`].
    #[must_use]
    pub fn with_loudness(mut self, loudness: LoudnessInfo) -> Self {
        self.lufs_x100 = f32_to_x100(loudness.integrated_lufs);
        self.true_peak_x100 = f32_to_x100(loudness.true_peak_dbtp);
        self.auto_gain_x100 = f32_to_x100(loudness.auto_gain_db);
        self
    }

    /// Validates domain invariants before sending to the writer thread.
    ///
    /// # Errors
    /// Returns [`DbError::Core`] or [`DbError::InvalidArgument`] if metadata invariants fail.
    pub fn validate(&self) -> Result<()> {
        self.metadata.validate()?;
        if self.metadata.file_path.is_empty() {
            return Err(DbError::InvalidArgument(
                "track file_path must not be empty".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Identifies a target track for partial updates such as [`TrackAnalysisUpdate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackSelector {
    /// Match by `tracks.id`.
    Id(i64),
    /// Match by `tracks.uuid`.
    Uuid(TrackId),
    /// Match by `tracks.file_path`.
    FilePath(String),
}

/// Batched post-analysis update for an existing track (optionally replacing its beatgrid, MIR
/// descriptors, and segmented phrases atomically inside the same WAL transaction).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackAnalysisUpdate {
    /// Target track selector.
    pub target: TrackSelector,
    /// Updated `xxHash64` digest of the audio stream.
    pub audio_hash: Option<AudioHash>,
    /// Optional refined track duration in milliseconds.
    pub duration_ms: Option<u32>,
    /// Optional decoded sample rate in Hz.
    pub sample_rate_hz: Option<u32>,
    /// Optional channel count.
    pub channels: Option<u8>,
    /// Optional bitrate in kbps.
    pub bitrate_kbps: Option<u32>,
    /// Detected BPM (`BPM * 100`).
    pub bpm_x100: Option<u16>,
    /// Detected musical key.
    pub key: Option<MusicalKey>,
    /// Integrated loudness (`LUFS * 100`).
    pub lufs_x100: Option<i32>,
    /// True peak (`dBTP * 100`).
    pub true_peak_x100: Option<i32>,
    /// Computed `AutoGain` (`dB * 100`).
    pub auto_gain_x100: Option<i32>,
    /// Local ANLZ directory where `ANLZ0000.{DAT,EXT,2EX}` were written.
    pub anlz_dir: Option<String>,
    /// Local ANLZ schema version.
    pub anlz_version: Option<u32>,
    /// Analysis completion timestamp (Unix seconds; defaults to `now` when `None`).
    pub analyzed_at: Option<i64>,
    /// Optional replacement beatgrid written atomically inside the same batch transaction.
    pub beat_grid: Option<BeatGrid>,
    /// Optional Pass-1 MIR descriptors written into `track_mir_features` inside the same batch tx.
    #[serde(default)]
    pub mir_features: Option<TrackMirFeatures>,
    /// Optional segmented musical phrases written into `track_phrases` inside the same batch tx.
    #[serde(default)]
    pub phrases: Option<Vec<TrackPhrase>>,
}

impl TrackAnalysisUpdate {
    /// Validates any attached beatgrid, MIR descriptors, and phrases before enqueueing.
    ///
    /// # Errors
    /// Returns [`DbError::Core`] if any attached domain structure violates invariants.
    pub fn validate(&self) -> Result<()> {
        if let Some(grid) = &self.beat_grid {
            grid.validate()?;
        }
        if let Some(mir) = &self.mir_features {
            mir.validate()?;
        }
        if let Some(phrases) = &self.phrases {
            for phrase in phrases {
                phrase.validate()?;
            }
        }
        Ok(())
    }
}

/// Combined track MIR descriptors and ordered musical phrases (`track_mir_features` +
/// `track_phrases`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackMirBundle {
    /// Persisted track-level MIR acoustic features.
    pub mir: TrackMirFeatures,
    /// Ordered 0-indexed segmented musical phrases.
    pub phrases: Vec<TrackPhrase>,
}

/// Input entry for persisting a quantized embedding vector into `track_embeddings`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackEmbeddingInput {
    /// Structural scope (`track`, `intro`, `body`, `breakdown`, `outro`).
    pub scope: EmbeddingScope,
    /// Embedding dimensionality (`> 0`, e.g. `512`).
    pub dims: u32,
    /// Quantization format (`f16`, `i8`, `f32`).
    pub quant: EmbeddingQuant,
    /// Raw little-endian quantized vector bytes.
    pub vector: Vec<u8>,
    /// Optional dequantization norm scale (default `1.0`).
    pub norm_scale: f32,
}

impl TrackEmbeddingInput {
    /// Validates dimensionality, quantization byte width, and finite `norm_scale`.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if invariants are violated.
    pub fn validate(&self) -> Result<()> {
        if self.dims == 0 {
            return Err(DbError::InvalidArgument(
                "embedding dims must be > 0".to_owned(),
            ));
        }
        let elem_bytes = match self.quant {
            EmbeddingQuant::I8 => 1_usize,
            EmbeddingQuant::F16 => 2_usize,
            EmbeddingQuant::F32 => 4_usize,
        };
        let expected_len = (self.dims as usize).saturating_mul(elem_bytes);
        if self.vector.len() != expected_len {
            return Err(DbError::InvalidArgument(format!(
                "embedding byte length mismatch: expected {expected_len} for {}x{}, got {}",
                self.dims,
                self.quant,
                self.vector.len()
            )));
        }
        if !self.norm_scale.is_finite() || self.norm_scale <= 0.0 {
            return Err(DbError::InvalidArgument(
                "embedding norm_scale must be finite and positive".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Persisted embedding row from `track_embeddings`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackEmbeddingRecord {
    /// Owning `tracks.id`.
    pub track_id: i64,
    /// Model identifier (e.g. `"laion_clap_music_v1"`).
    pub model_id: String,
    /// Structural scope.
    pub scope: EmbeddingScope,
    /// Vector dimensionality.
    pub dims: u32,
    /// Vector quantization format.
    pub quant: EmbeddingQuant,
    /// Raw little-endian vector bytes.
    pub vector: Vec<u8>,
    /// Normalization scale factor.
    pub norm_scale: f32,
    /// Unix timestamp (seconds) when updated.
    pub updated_at: i64,
}

/// Filter specification for fast bulk planner candidate loading ([`crate::LibraryDb::load_planner_candidates`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannerCandidateFilter {
    /// Optional inclusive BPM range (`(min_bpm_x100, max_bpm_x100)`).
    pub bpm_range_x100: Option<(u16, u16)>,
    /// Optional inclusive overall energy range (`1..=100`).
    pub energy_range: Option<(u8, u8)>,
    /// Optional upper bound on track vocal class (`Instrumental <= Chops <= Lead`).
    pub max_vocal_class: Option<VocalClass>,
    /// Optional minimum mix-in window length in bars.
    pub min_intro_mix_bars: Option<u16>,
    /// Optional minimum mix-out window length in bars.
    pub min_outro_mix_bars: Option<u16>,
    /// Optional exact functional role filter.
    pub functional_role: Option<FunctionalRole>,
    /// Optional case-insensitive primary subgenre filter.
    pub subgenre_primary: Option<String>,
    /// Optional playlist scope filter (`playlist_tracks.playlist_id`).
    pub playlist_id: Option<i64>,
    /// Optional maximum rows returned.
    pub limit: Option<usize>,
}

/// Lightweight joined `tracks + track_mir_features` summary returned for planner/solver ingestion
/// (`beat_features_blob` is intentionally omitted for `<15 ms` full-library hydration).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannerTrackSummary {
    /// Relational `tracks.id`.
    pub track_id: i64,
    /// Portable `tracks.uuid`.
    pub track_uuid: TrackId,
    /// Track title.
    pub title: String,
    /// Track artist.
    pub artist: String,
    /// Optional genre tag.
    pub genre: Option<String>,
    /// Track duration in milliseconds.
    pub duration_ms: u32,
    /// Track BPM (`BPM * 100`).
    pub bpm_x100: Option<u16>,
    /// Track musical key.
    pub key: Option<MusicalKey>,
    /// Integrated loudness (`LUFS * 100`).
    pub lufs_x100: Option<i32>,
    /// User star rating (`0..=5`).
    pub rating: u8,
    /// MIR descriptors (`beat_features_blob` always `None` here).
    pub mir: TrackMirFeatures,
}

/// Track reference queued for Pass-1 MIR backfill (`list_tracks_needing_mir_backfill`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackfillTrackRef {
    /// Relational `tracks.id`.
    pub track_id: i64,
    /// Portable `tracks.uuid`.
    pub track_uuid: TrackId,
    /// Audio file path on disk.
    pub file_path: String,
    /// Optional existing local ANLZ cache directory.
    pub anlz_dir: Option<String>,
    /// Current `track_mir_features.mir_version`, or `None` if no MIR row exists yet.
    pub current_mir_version: Option<u16>,
}

/// Track reference queued for Stage-2 embedding extraction (`list_tracks_needing_embeddings`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingBackfillRef {
    /// Relational `tracks.id`.
    pub track_id: i64,
    /// Portable `tracks.uuid`.
    pub track_uuid: TrackId,
    /// Audio file path on disk.
    pub file_path: String,
    /// Track duration in milliseconds.
    pub duration_ms: u32,
    /// Optional local ANLZ cache directory.
    pub anlz_dir: Option<String>,
}

/// Author provenance for a `set_plan_revisions` row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SetPlanAuthor {
    /// Direct manual edit by the DJ.
    User,
    /// AI Set IDE coding agent proposal accepted by the DJ.
    Agent,
    /// Deterministic Rust set-arc solver.
    Solver,
    /// Set-prep voice copilot tool action.
    Voice,
}

impl SetPlanAuthor {
    /// Returns the canonical `SQLite` CHECK constraint string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Agent => "agent",
            Self::Solver => "solver",
            Self::Voice => "voice",
        }
    }
}

impl fmt::Display for SetPlanAuthor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SetPlanAuthor {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "user" => Ok(Self::User),
            "agent" => Ok(Self::Agent),
            "solver" => Ok(Self::Solver),
            "voice" => Ok(Self::Voice),
            other => Err(DbError::DataCorruption(format!(
                "invalid set_plan_revisions.author '{other}'"
            ))),
        }
    }
}

/// Conversation message role stored in `set_plan_messages.role`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SetPlanMessageRole {
    /// User prompt or follow-up turn.
    User,
    /// Assistant response or tool-call message.
    Assistant,
    /// Tool execution output message.
    Tool,
}

impl SetPlanMessageRole {
    /// Returns the canonical `SQLite` CHECK constraint string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

impl fmt::Display for SetPlanMessageRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SetPlanMessageRole {
    type Err = DbError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            other => Err(DbError::DataCorruption(format!(
                "invalid set_plan_messages.role '{other}'"
            ))),
        }
    }
}

/// Input payload for creating a new `set_plans` header row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateSetPlanInput {
    /// Portable `UUIDv4` plan identifier (`set_plans.id`).
    pub id: String,
    /// Display title.
    pub title: String,
    /// Initial DJ prompt.
    pub prompt: String,
    /// Style profile identifier (e.g. `"house_marathon"`).
    pub style_profile_id: String,
    /// Optional target duration in seconds (`> 0`).
    pub target_duration_sec: Option<u32>,
    /// Optional explicit target track count (`> 0`).
    pub target_track_count: Option<u32>,
}

impl CreateSetPlanInput {
    /// Validates non-empty ID/title and positive optional target bounds.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if invariants fail.
    pub fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "set plan id must not be empty".to_owned(),
            ));
        }
        if self.title.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "set plan title must not be empty".to_owned(),
            ));
        }
        if self.style_profile_id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "style_profile_id must not be empty".to_owned(),
            ));
        }
        if self.target_duration_sec == Some(0) {
            return Err(DbError::InvalidArgument(
                "target_duration_sec must be > 0 when set".to_owned(),
            ));
        }
        if self.target_track_count == Some(0) {
            return Err(DbError::InvalidArgument(
                "target_track_count must be > 0 when set".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Persisted `set_plans` header row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetPlanRecord {
    /// Portable `UUIDv4` identifier.
    pub id: String,
    /// Display title.
    pub title: String,
    /// Initial prompt.
    pub prompt: String,
    /// Active `StyleProfile` ID.
    pub style_profile_id: String,
    /// Optional target duration in seconds.
    pub target_duration_sec: Option<u32>,
    /// Optional explicit target track count.
    pub target_track_count: Option<u32>,
    /// Currently active revision number (`0` before first revision is committed).
    pub active_revision: u32,
    /// Unix timestamp (seconds) when created.
    pub created_at: i64,
    /// Unix timestamp (seconds) when last updated.
    pub updated_at: i64,
}

/// Slot-to-track reference indexed into `set_plan_track_refs` on revision commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetPlanTrackRefInput {
    /// Zero-based slot index in the set plan.
    pub slot_index: u32,
    /// Portable track UUID resolved against `tracks.uuid -> tracks.id`.
    pub track_uuid: TrackId,
}

/// Input payload for committing a new monotonic `set_plan_revisions` snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitSetRevisionInput {
    /// Owning `set_plans.id`.
    pub plan_id: String,
    /// Optional parent revision number (`>= 1`).
    pub parent_revision: Option<u32>,
    /// Revision author (`user`, `agent`, `solver`, `voice`).
    pub author: SetPlanAuthor,
    /// Human-readable commit summary.
    pub summary: String,
    /// Serialized canonical `SetPlan` JSON snapshot.
    pub plan_json: String,
    /// Optional forward RFC 6902 JSON patch applied to produce this revision.
    pub patch_json: Option<String>,
    /// Optional inverse RFC 6902 JSON patch enabling 1-click rollback.
    pub inverse_patch_json: Option<String>,
    /// Count of transition lint errors on this revision.
    pub lint_errors: u32,
    /// Count of transition lint warnings on this revision.
    pub lint_warnings: u32,
    /// Track UUIDs referenced by slots in this revision (synced into `set_plan_track_refs`).
    pub track_refs: Vec<SetPlanTrackRefInput>,
}

impl CommitSetRevisionInput {
    /// Validates revision inputs before sending to the writer thread.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if required fields are empty or invalid.
    pub fn validate(&self) -> Result<()> {
        if self.plan_id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "plan_id must not be empty".to_owned(),
            ));
        }
        if self.plan_json.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "plan_json must not be empty".to_owned(),
            ));
        }
        if self.parent_revision == Some(0) {
            return Err(DbError::InvalidArgument(
                "parent_revision must be >= 1 when set".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Persisted `set_plan_revisions` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetPlanRevisionRecord {
    /// Internal autoincrement row ID (`set_plan_revisions.id`).
    pub id: i64,
    /// Owning `set_plans.id`.
    pub plan_id: String,
    /// Monotonic 1-based revision number within `plan_id`.
    pub revision_num: u32,
    /// Optional parent revision number.
    pub parent_revision: Option<u32>,
    /// Author of this revision.
    pub author: SetPlanAuthor,
    /// Short summary of changes.
    pub summary: String,
    /// Serialized `SetPlan` JSON snapshot.
    pub plan_json: String,
    /// Optional forward RFC 6902 patch JSON.
    pub patch_json: Option<String>,
    /// Optional inverse RFC 6902 patch JSON.
    pub inverse_patch_json: Option<String>,
    /// Lint error count.
    pub lint_errors: u32,
    /// Lint warning count.
    pub lint_warnings: u32,
    /// Unix timestamp (seconds) when committed.
    pub created_at: i64,
}

/// Set plan header bundled with its currently active revision snapshot (if any).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetPlanWithRevision {
    /// Set plan metadata header.
    pub plan: SetPlanRecord,
    /// Active revision snapshot (`None` when `active_revision == 0`).
    pub active_revision: Option<SetPlanRevisionRecord>,
}

/// Input payload for appending a chat/tool turn into `set_plan_messages`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppendSetPlanMessageInput {
    /// Owning `set_plans.id`.
    pub plan_id: String,
    /// Turn grouping identifier linking user, tool, and assistant messages.
    pub turn_id: String,
    /// Message role (`user`, `assistant`, `tool`).
    pub role: SetPlanMessageRole,
    /// Serialized message content payload JSON.
    pub content_json: String,
    /// Optional opaque provider metadata JSON (e.g., Gemini `thoughtSignature`).
    pub provider_metadata_json: Option<String>,
}

impl AppendSetPlanMessageInput {
    /// Validates required message fields before persistence.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if any required field is empty.
    pub fn validate(&self) -> Result<()> {
        if self.plan_id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "message plan_id must not be empty".to_owned(),
            ));
        }
        if self.turn_id.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "message turn_id must not be empty".to_owned(),
            ));
        }
        if self.content_json.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "message content_json must not be empty".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Persisted chat/tool history row from `set_plan_messages`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetPlanMessageRecord {
    /// Internal autoincrement row ID.
    pub id: i64,
    /// Owning `set_plans.id`.
    pub plan_id: String,
    /// Turn grouping identifier.
    pub turn_id: String,
    /// Message role (`user`, `assistant`, `tool`).
    pub role: SetPlanMessageRole,
    /// Serialized message content JSON.
    pub content_json: String,
    /// Optional provider metadata JSON (preserves Gemini `thoughtSignature` across turns).
    pub provider_metadata_json: Option<String>,
    /// Unix timestamp (seconds) when appended.
    pub created_at: i64,
}

/// Persisted cue or loop row wrapping [`opendj_core::Cue`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CueRecord {
    /// Internal `SQLite` row identifier (`cues.id`).
    pub id: i64,
    /// Owning track row identifier (`cues.track_id`).
    pub track_id: i64,
    /// Full domain cue/loop representation.
    pub cue: Cue,
    /// Unix timestamp (seconds) when created.
    pub created_at: i64,
    /// Unix timestamp (seconds) when last updated.
    pub updated_at: i64,
}

/// Complete track detail combining metadata, beatgrid, and all cues/loops.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackDetail {
    /// Persisted track metadata and analysis summary.
    pub track: TrackRecord,
    /// Optional beatgrid (`PQTZ` + `PQT2` entries).
    pub beat_grid: Option<BeatGrid>,
    /// All cues and loops belonging to this track.
    pub cues: Vec<CueRecord>,
}

/// Input payload for inserting or deduplicating an artwork record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtworkInput {
    /// Content hash used to deduplicate identical artwork across tracks.
    pub hash: String,
    /// MIME type (e.g. `"image/jpeg"`, `"image/png"`).
    pub mime_type: String,
    /// Optional raw image bytes stored inline in `SQLite`.
    pub bytes: Option<Vec<u8>>,
    /// Optional path to locally cached artwork on disk.
    pub local_path: Option<String>,
    /// Pixel width.
    pub width: u32,
    /// Pixel height.
    pub height: u32,
}

impl ArtworkInput {
    /// Validates that `hash`, `mime_type`, and at least one storage payload are non-empty.
    ///
    /// # Errors
    /// Returns [`DbError::InvalidArgument`] if invariants are violated.
    pub fn validate(&self) -> Result<()> {
        if self.hash.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "artwork hash must not be empty".to_owned(),
            ));
        }
        if self.mime_type.trim().is_empty() {
            return Err(DbError::InvalidArgument(
                "artwork mime_type must not be empty".to_owned(),
            ));
        }
        if self.bytes.is_none() && self.local_path.is_none() {
            return Err(DbError::InvalidArgument(
                "artwork must provide either inline bytes or a local_path".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Persisted artwork record from the `artwork` table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtworkRecord {
    /// Internal `SQLite` row identifier (`artwork.id`).
    pub id: i64,
    /// Deduplication content hash.
    pub hash: String,
    /// MIME type.
    pub mime_type: String,
    /// Optional inline image bytes.
    pub bytes: Option<Vec<u8>>,
    /// Optional local artwork file path.
    pub local_path: Option<String>,
    /// Pixel width.
    pub width: u32,
    /// Pixel height.
    pub height: u32,
    /// Unix timestamp (seconds) when created.
    pub created_at: i64,
}

/// Allowlisted sort columns for paginated track listing queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrackSortColumn {
    /// Sort by `tracks.id`.
    Id,
    /// Sort by `tracks.title` (case-insensitive).
    Title,
    /// Sort by `tracks.artist` (case-insensitive).
    Artist,
    /// Sort by `tracks.album` (case-insensitive).
    Album,
    /// Sort by `tracks.genre` (case-insensitive).
    Genre,
    /// Sort by `tracks.label` (case-insensitive).
    Label,
    /// Sort by `tracks.bpm_x100`.
    Bpm,
    /// Sort by `tracks.musical_key_id`.
    Key,
    /// Sort by `tracks.duration_ms`.
    Duration,
    /// Sort by `tracks.rating`.
    Rating,
    /// Sort by `tracks.play_count`.
    PlayCount,
    /// Sort by `tracks.year`.
    Year,
    /// Sort by `tracks.date_added`.
    DateAdded,
    /// Sort by `tracks.created_at`.
    CreatedAt,
    /// Sort by `tracks.updated_at`.
    UpdatedAt,
    /// Sort by `tracks.file_path`.
    FilePath,
}

impl TrackSortColumn {
    /// Returns the safe static SQL expression for `ORDER BY` clauses.
    #[must_use]
    pub const fn sql_expr(self) -> &'static str {
        match self {
            Self::Id => "id",
            Self::Title => "title COLLATE NOCASE",
            Self::Artist => "artist COLLATE NOCASE",
            Self::Album => "album COLLATE NOCASE",
            Self::Genre => "genre COLLATE NOCASE",
            Self::Label => "label COLLATE NOCASE",
            Self::Bpm => "bpm_x100",
            Self::Key => "musical_key_id",
            Self::Duration => "duration_ms",
            Self::Rating => "rating",
            Self::PlayCount => "play_count",
            Self::Year => "year",
            Self::DateAdded => "date_added",
            Self::CreatedAt => "created_at",
            Self::UpdatedAt => "updated_at",
            Self::FilePath => "file_path",
        }
    }
}

/// Sort order direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SortDirection {
    /// Ascending order (`ASC`).
    #[default]
    Asc,
    /// Descending order (`DESC`).
    Desc,
}

impl SortDirection {
    /// Returns the SQL keyword (`"ASC"` or `"DESC"`).
    #[must_use]
    pub const fn sql_keyword(self) -> &'static str {
        match self {
            Self::Asc => "ASC",
            Self::Desc => "DESC",
        }
    }
}

/// Single sort key pairing a [`TrackSortColumn`] with a [`SortDirection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SortSpec {
    /// Target column.
    pub column: TrackSortColumn,
    /// Sort direction.
    pub direction: SortDirection,
}

impl SortSpec {
    /// Creates an ascending sort specification for `column`.
    #[must_use]
    pub const fn asc(column: TrackSortColumn) -> Self {
        Self {
            column,
            direction: SortDirection::Asc,
        }
    }

    /// Creates a descending sort specification for `column`.
    #[must_use]
    pub const fn desc(column: TrackSortColumn) -> Self {
        Self {
            column,
            direction: SortDirection::Desc,
        }
    }
}

/// Paginated, filterable, multi-column sorted query over `tracks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackQuery {
    /// Zero-based row offset.
    pub offset: u64,
    /// Maximum number of rows to return.
    pub limit: u64,
    /// Ordered list of sort keys (empty defaults to `artist ASC, title ASC, id ASC`).
    pub sort: Vec<SortSpec>,
    /// Optional case-insensitive genre filter.
    pub genre: Option<String>,
    /// Optional minimum star rating (`0..=5`).
    pub min_rating: Option<u8>,
    /// Optional inclusive BPM range (`(min_bpm_x100, max_bpm_x100)`).
    pub bpm_range_x100: Option<(u16, u16)>,
    /// Optional exact musical key filter.
    pub key: Option<MusicalKey>,
    /// If `true`, return only tracks with `analyzed_at IS NULL`.
    pub only_unanalyzed: bool,
}

impl Default for TrackQuery {
    fn default() -> Self {
        Self {
            offset: 0,
            limit: 100,
            sort: vec![
                SortSpec::asc(TrackSortColumn::Artist),
                SortSpec::asc(TrackSortColumn::Title),
            ],
            genre: None,
            min_rating: None,
            bpm_range_x100: None,
            key: None,
            only_unanalyzed: false,
        }
    }
}

/// Paginated response slice returned by track list and FTS5 search queries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackPage {
    /// Tracks within the requested `[offset, offset + limit)` window.
    pub tracks: Vec<TrackRecord>,
    /// Total matching tracks across all pages.
    pub total_count: u64,
    /// Echoed zero-based offset.
    pub offset: u64,
    /// Echoed page limit.
    pub limit: u64,
}

/// Lightweight per-file stat tuple used for O(1) incremental folder scan diffing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileStatEntry {
    /// Track row ID (`tracks.id`).
    pub track_id: i64,
    /// Stable track UUID (`tracks.uuid`).
    pub uuid: TrackId,
    /// Stored file size in bytes.
    pub file_size: u64,
    /// Stored filesystem mtime in nanoseconds.
    pub mtime_ns: i64,
    /// Stored `xxHash64` digest, if analyzed.
    pub audio_hash: Option<AudioHash>,
}

/// Flat persisted row from the `playlists` table (representing either a folder or a playlist).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaylistRecord {
    /// Internal `SQLite` row identifier (`playlists.id`).
    pub id: i64,
    /// Optional parent folder ID (`None` for top-level entries).
    pub parent_id: Option<i64>,
    /// Display name.
    pub name: String,
    /// `true` for folder nodes, `false` for leaf playlists.
    pub is_folder: bool,
    /// Relative sibling sort order.
    pub sort_order: i32,
    /// Unix timestamp (seconds) when created.
    pub created_at: i64,
    /// Unix timestamp (seconds) when last updated.
    pub updated_at: i64,
}

/// Recursive folder/playlist tree node returned by [`crate::LibraryDb::playlist_tree`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaylistTreeNode {
    /// Underlying playlist or folder record.
    pub playlist: PlaylistRecord,
    /// Direct track count (for playlists) or recursive subtree track count (for folders).
    pub track_count: u64,
    /// Ordered child folders and playlists (empty for leaf playlists).
    pub children: Vec<Self>,
}

/// Ordered track membership row returned by [`crate::LibraryDb::playlist_tracks`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaylistTrackEntry {
    /// Zero-based position inside the playlist.
    pub position: u32,
    /// Persisted track record.
    pub track: TrackRecord,
    /// Unix timestamp (seconds) when the track was added to this playlist.
    pub added_at: i64,
}

/// Summary metrics returned by `rekordbox.xml` import.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ImportSummary {
    /// Count of newly inserted tracks.
    pub tracks_imported: usize,
    /// Count of existing tracks updated by matching `file_path`.
    pub tracks_updated: usize,
    /// Count of tracks whose `<TEMPO>` beatgrid was persisted.
    pub beat_grids_imported: usize,
    /// Total hot/memory cues and loops persisted across imported tracks.
    pub cues_imported: usize,
    /// Count of playlist folders created.
    pub folders_created: usize,
    /// Count of leaf playlists created.
    pub playlists_created: usize,
    /// Total playlist track references linked into `playlist_tracks`.
    pub playlist_entries_linked: usize,
    /// Playlist track references whose target track did not exist in the collection or DB.
    pub skipped_playlist_refs: usize,
}

/// Metadata for an audio file discovered during recursive folder scanning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScannedFile {
    /// Filesystem path to the audio file.
    pub path: PathBuf,
    /// Canonical UTF-8 string form used as `tracks.file_path`.
    pub file_path: String,
    /// Detected audio format from file extension.
    pub format: TrackFileFormat,
    /// File size in bytes.
    pub file_size: u64,
    /// Last-modified timestamp in nanoseconds since the Unix epoch.
    pub mtime_ns: i64,
}

/// Result of diffing a scanned audio directory against persisted `(file_path, file_size, mtime_ns)`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FolderScanResult {
    /// Supported audio files not yet present in `opendj.db`.
    pub new_files: Vec<ScannedFile>,
    /// Audio files present in `opendj.db` whose `file_size` or `mtime_ns` changed.
    pub modified_files: Vec<ScannedFile>,
    /// Audio files matching both `file_size` and `mtime_ns` (skipped without re-analysis).
    pub unchanged_count: usize,
    /// Non-audio files (or `AppleDouble` `._*` sidecars) ignored during scanning.
    pub ignored_count: usize,
}

/// Returns the current wall-clock Unix timestamp in seconds.
#[must_use]
pub(crate) fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_secs()).ok())
        .unwrap_or(0)
}

/// Serializes [`TrackFileFormat`] to a canonical lossless database tag string.
#[must_use]
pub(crate) const fn format_to_db_str(format: TrackFileFormat) -> &'static str {
    match format {
        TrackFileFormat::Mp3 => "mp3",
        TrackFileFormat::Flac => "flac",
        TrackFileFormat::Wav => "wav",
        TrackFileFormat::Aiff => "aiff",
        TrackFileFormat::M4aAac => "m4a_aac",
        TrackFileFormat::M4aAlac => "m4a_alac",
        TrackFileFormat::Ogg => "ogg",
    }
}

/// Parses a persisted `tracks.format` string back into [`TrackFileFormat`].
///
/// # Errors
/// Returns [`DbError::DataCorruption`] if the stored format string is unrecognized.
pub(crate) fn format_from_db_str(raw: &str) -> Result<TrackFileFormat> {
    match raw {
        "mp3" => Ok(TrackFileFormat::Mp3),
        "flac" => Ok(TrackFileFormat::Flac),
        "wav" => Ok(TrackFileFormat::Wav),
        "aiff" | "aif" => Ok(TrackFileFormat::Aiff),
        "m4a_aac" | "m4a" | "aac" => Ok(TrackFileFormat::M4aAac),
        "m4a_alac" | "alac" => Ok(TrackFileFormat::M4aAlac),
        "ogg" | "opus" => Ok(TrackFileFormat::Ogg),
        other => Err(DbError::DataCorruption(format!(
            "unrecognized track format '{other}'"
        ))),
    }
}

/// Converts a finite floating-point loudness/gain value to scaled `x100` integer hundredths.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn f32_to_x100(value: f32) -> Option<i32> {
    if !value.is_finite() {
        return None;
    }
    let scaled = (f64::from(value) * 100.0).round();
    if scaled < f64::from(i32::MIN) || scaled > f64::from(i32::MAX) {
        return None;
    }
    Some(scaled as i32)
}

/// Converts scaled `x100` integer hundredths back to `f32`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn x100_to_f32(value: i32) -> f32 {
    (f64::from(value) / 100.0) as f32
}
