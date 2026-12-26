//! Typed IPC Data Transfer Objects (DTOs) and Tauri events annotated with `specta::Type` for
//! zero-drift TypeScript binding generation (`apps/desktop/src/bindings.ts`).

pub mod audition;
pub mod mir;
pub mod set_ide;
pub mod traces;
pub mod voice;

pub use audition::*;
pub use mir::*;
pub use set_ide::*;
pub use traces::*;
pub use voice::*;

use opendj_audio::{
    DeckId, DeckPlaybackFlags, DeckTelemetry, EngineTelemetrySnapshot, QuantizeResolution,
};
use opendj_core::{
    BeatAnalysisMode, BeatEntry, BeatGrid, Cue, CueColor, CueSlot, KeyNotation, LoopFraction,
    MusicalKey, TrackFileFormat,
};
use opendj_db::{
    CueRecord, ImportSummary, PlaylistTrackEntry, PlaylistTreeNode, SortDirection, SortSpec,
    TrackDetail, TrackPage, TrackQuery, TrackRecord, TrackSortColumn,
};
use opendj_export::{
    ExportPhase, ExportProgress, ExportReport, ExportWarning, FlashProfile, PlaylistLimitPolicy,
    ReconcilePolicy, ReconcileSummary,
};
use serde::{Deserialize, Serialize};
use specta::Type;
use tauri_specta::Event;

use crate::error::{BackendError, Result};

// ============================================================================
// Shared Enums
// ============================================================================

/// Dual-deck selector (`"A"` or `"B"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
pub enum DeckIdDto {
    /// Left deck (Deck A).
    A,
    /// Right deck (Deck B).
    B,
}

impl From<DeckIdDto> for DeckId {
    fn from(value: DeckIdDto) -> Self {
        match value {
            DeckIdDto::A => Self::A,
            DeckIdDto::B => Self::B,
        }
    }
}

impl From<DeckId> for DeckIdDto {
    fn from(value: DeckId) -> Self {
        match value {
            DeckId::A => Self::A,
            DeckId::B => Self::B,
        }
    }
}

impl DeckIdDto {
    /// Returns the opposite deck (`A <-> B`).
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::A => Self::B,
            Self::B => Self::A,
        }
    }
}

/// Beatgrid analysis mode (`"normal"` constant BPM vs `"dynamic"` variable BPM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum BeatAnalysisModeDto {
    /// Constant-tempo grid (`PQT2` Normal mode).
    #[default]
    Normal,
    /// Variable-tempo grid (`PQT2` Dynamic mode).
    Dynamic,
}

impl From<BeatAnalysisModeDto> for BeatAnalysisMode {
    fn from(value: BeatAnalysisModeDto) -> Self {
        match value {
            BeatAnalysisModeDto::Normal => Self::Normal,
            BeatAnalysisModeDto::Dynamic => Self::Dynamic,
        }
    }
}

impl From<BeatAnalysisMode> for BeatAnalysisModeDto {
    fn from(value: BeatAnalysisMode) -> Self {
        match value {
            BeatAnalysisMode::Normal => Self::Normal,
            BeatAnalysisMode::Dynamic => Self::Dynamic,
        }
    }
}

/// Quantize snap grid resolution (`"eighth"`, `"quarter"`, `"half"`, `"one_beat"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum QuantizeResolutionDto {
    /// `1/8` beat snap grid.
    Eighth,
    /// `1/4` beat snap grid.
    Quarter,
    /// `1/2` beat snap grid.
    Half,
    /// `1` full beat snap grid.
    #[default]
    OneBeat,
}

impl From<QuantizeResolutionDto> for QuantizeResolution {
    fn from(value: QuantizeResolutionDto) -> Self {
        match value {
            QuantizeResolutionDto::Eighth => Self::Eighth,
            QuantizeResolutionDto::Quarter => Self::Quarter,
            QuantizeResolutionDto::Half => Self::Half,
            QuantizeResolutionDto::OneBeat => Self::OneBeat,
        }
    }
}

/// Supported audio container/codec formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum TrackFileFormatDto {
    /// MP3 audio.
    #[serde(rename = "mp3")]
    Mp3,
    /// FLAC lossless audio.
    Flac,
    /// RIFF WAV PCM audio.
    Wav,
    /// AIFF PCM audio.
    Aiff,
    /// M4A AAC audio.
    #[serde(rename = "m4a_aac")]
    M4aAac,
    /// M4A Apple Lossless audio.
    #[serde(rename = "m4a_alac")]
    M4aAlac,
    /// Ogg Vorbis/Opus audio.
    Ogg,
}

impl From<TrackFileFormat> for TrackFileFormatDto {
    fn from(value: TrackFileFormat) -> Self {
        match value {
            TrackFileFormat::Mp3 => Self::Mp3,
            TrackFileFormat::Flac => Self::Flac,
            TrackFileFormat::Wav => Self::Wav,
            TrackFileFormat::Aiff => Self::Aiff,
            TrackFileFormat::M4aAac => Self::M4aAac,
            TrackFileFormat::M4aAlac => Self::M4aAlac,
            TrackFileFormat::Ogg => Self::Ogg,
        }
    }
}

/// Sortable columns for paginated library queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum TrackSortColumnDto {
    /// Internal track row ID.
    Id,
    /// Track title.
    Title,
    /// Primary artist.
    Artist,
    /// Album title.
    Album,
    /// Genre.
    Genre,
    /// Record label.
    Label,
    /// Tempo (`bpm_x100`).
    Bpm,
    /// Musical key ID.
    Key,
    /// Duration in milliseconds.
    Duration,
    /// Star rating (`0..=5`).
    Rating,
    /// Play count.
    PlayCount,
    /// Release year.
    Year,
    /// Date added (`YYYY-MM-DD`).
    DateAdded,
    /// Row created timestamp.
    CreatedAt,
    /// Row updated timestamp.
    UpdatedAt,
    /// File path.
    FilePath,
}

impl From<TrackSortColumnDto> for TrackSortColumn {
    fn from(value: TrackSortColumnDto) -> Self {
        match value {
            TrackSortColumnDto::Id => Self::Id,
            TrackSortColumnDto::Title => Self::Title,
            TrackSortColumnDto::Artist => Self::Artist,
            TrackSortColumnDto::Album => Self::Album,
            TrackSortColumnDto::Genre => Self::Genre,
            TrackSortColumnDto::Label => Self::Label,
            TrackSortColumnDto::Bpm => Self::Bpm,
            TrackSortColumnDto::Key => Self::Key,
            TrackSortColumnDto::Duration => Self::Duration,
            TrackSortColumnDto::Rating => Self::Rating,
            TrackSortColumnDto::PlayCount => Self::PlayCount,
            TrackSortColumnDto::Year => Self::Year,
            TrackSortColumnDto::DateAdded => Self::DateAdded,
            TrackSortColumnDto::CreatedAt => Self::CreatedAt,
            TrackSortColumnDto::UpdatedAt => Self::UpdatedAt,
            TrackSortColumnDto::FilePath => Self::FilePath,
        }
    }
}

/// Sort direction (`"asc"` or `"desc"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum SortDirectionDto {
    /// Ascending sort order.
    #[default]
    Asc,
    /// Descending sort order.
    Desc,
}

impl From<SortDirectionDto> for SortDirection {
    fn from(value: SortDirectionDto) -> Self {
        match value {
            SortDirectionDto::Asc => Self::Asc,
            SortDirectionDto::Desc => Self::Desc,
        }
    }
}

/// Single sort key (`column` + `direction`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct SortSpecDto {
    /// Target column.
    pub column: TrackSortColumnDto,
    /// Sort order direction.
    pub direction: SortDirectionDto,
}

impl From<SortSpecDto> for SortSpec {
    fn from(value: SortSpecDto) -> Self {
        Self {
            column: value.column.into(),
            direction: value.direction.into(),
        }
    }
}

// ============================================================================
// Library, Track, Beatgrid & Cue DTOs
// ============================================================================

/// Paginated, filterable, multi-column sorted library query (with optional FTS5 `search`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct TrackQueryDto {
    /// Zero-based row offset.
    pub offset: u64,
    /// Maximum rows to return (clamped to `>= 1`).
    pub limit: u64,
    /// Optional instant FTS5 full-text search string across title, artist, album, genre, label, comment.
    pub search: Option<String>,
    /// Multi-column sort keys (empty defaults to `artist ASC, title ASC`).
    pub sort: Vec<SortSpecDto>,
    /// Optional case-insensitive genre filter.
    pub genre: Option<String>,
    /// Optional minimum star rating (`0..=5`).
    pub min_rating: Option<u8>,
    /// Optional minimum BPM (`BPM * 100`).
    pub min_bpm_x100: Option<u16>,
    /// Optional maximum BPM (`BPM * 100`).
    pub max_bpm_x100: Option<u16>,
    /// Optional musical key filter (Camelot `"8A"`, Classic `"Am"`, or `OpenKey` `"1m"`).
    pub key: Option<String>,
    /// If `true`, return only tracks not yet analyzed.
    pub only_unanalyzed: bool,
}

impl TrackQueryDto {
    /// Converts into [`opendj_db::TrackQuery`], validating any optional musical key filter.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgument`] if `key` is set but cannot be parsed.
    pub fn to_db_query(&self) -> Result<TrackQuery> {
        let key = match self.key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => Some(MusicalKey::parse(raw).map_err(|err| {
                BackendError::InvalidArgument(format!("invalid musical key '{raw}': {err}"))
            })?),
            None => None,
        };
        let bpm_range_x100 = match (self.min_bpm_x100, self.max_bpm_x100) {
            (Some(lo), Some(hi)) => Some((lo.min(hi), lo.max(hi))),
            (Some(lo), None) => Some((lo, u16::MAX)),
            (None, Some(hi)) => Some((0, hi)),
            (None, None) => None,
        };

        Ok(TrackQuery {
            offset: self.offset,
            limit: self.limit.max(1),
            sort: self.sort.iter().copied().map(SortSpec::from).collect(),
            genre: self.genre.clone(),
            min_rating: self.min_rating,
            bpm_range_x100,
            key,
            only_unanalyzed: self.only_unanalyzed,
        })
    }
}

/// Summary row for one track in the library table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct TrackDto {
    /// SQLite row ID (`tracks.id`).
    pub id: i64,
    /// Stable track UUID string.
    pub uuid: String,
    /// Local filesystem path to the audio file.
    pub file_path: String,
    /// Detected audio format.
    pub file_format: TrackFileFormatDto,
    /// File size in bytes.
    pub file_size_bytes: u64,
    /// Track title.
    pub title: String,
    /// Primary artist.
    pub artist: String,
    /// Optional album name.
    pub album: Option<String>,
    /// Optional genre.
    pub genre: Option<String>,
    /// Optional record label.
    pub label: Option<String>,
    /// Optional freeform comment.
    pub comment: Option<String>,
    /// Optional release year.
    pub year: Option<u16>,
    /// Duration in milliseconds.
    pub duration_ms: u32,
    /// Sample rate in Hz.
    pub sample_rate_hz: u32,
    /// Channel count.
    pub channels: u8,
    /// Optional bitrate in kbps.
    pub bitrate_kbps: Option<u32>,
    /// Optional tempo in BPM (e.g. `128.0`).
    pub bpm: Option<f64>,
    /// Optional tempo as `BPM * 100`.
    pub bpm_x100: Option<u16>,
    /// Optional Camelot musical key (`"8A"`..`"12B"`).
    pub key_camelot: Option<String>,
    /// Optional Classic musical key (`"Am"`, `"C"`, etc.).
    pub key_classic: Option<String>,
    /// Star rating (`0..=5`).
    pub rating: u8,
    /// Optional color tag ID (`0..=8`).
    pub color_id: Option<u8>,
    /// Play count.
    pub play_count: u32,
    /// Optional ISO-8601 date added (`YYYY-MM-DD`).
    pub date_added: Option<String>,
    /// Optional integrated loudness in LUFS.
    pub lufs: Option<f32>,
    /// Optional `AutoGain` adjustment in dB.
    pub auto_gain_db: Option<f32>,
    /// Optional linked `artwork.id`.
    pub artwork_id: Option<i64>,
    /// Whether local ANLZ waveforms/analysis exist for this track.
    pub analyzed: bool,
    /// Per-track quantize override.
    pub disable_quantize: bool,
}

impl From<TrackRecord> for TrackDto {
    fn from(rec: TrackRecord) -> Self {
        let loudness = rec.loudness_info();
        let meta = rec.metadata;
        let bpm = meta.bpm();
        let key_camelot = meta.key.map(|k| k.format(KeyNotation::Camelot).to_owned());
        let key_classic = meta.key.map(|k| k.format(KeyNotation::Classic).to_owned());
        Self {
            id: rec.id,
            uuid: meta.id.to_string(),
            file_path: meta.file_path,
            file_format: meta.file_format.into(),
            file_size_bytes: meta.file_size_bytes,
            title: meta.title,
            artist: meta.artist,
            album: meta.album,
            genre: meta.genre,
            label: meta.label,
            comment: meta.comment,
            year: meta.year,
            duration_ms: meta.duration_ms,
            sample_rate_hz: meta.sample_rate_hz,
            channels: meta.channels,
            bitrate_kbps: meta.bitrate_kbps,
            bpm,
            bpm_x100: meta.bpm_x100,
            key_camelot,
            key_classic,
            rating: meta.rating,
            color_id: meta.color_id,
            play_count: meta.play_count,
            date_added: meta.date_added,
            lufs: loudness.map(|l| l.integrated_lufs),
            auto_gain_db: loudness.map(|l| l.auto_gain_db),
            artwork_id: rec.artwork_id,
            analyzed: rec.analyzed_at.is_some() || rec.anlz_dir.is_some(),
            disable_quantize: meta.disable_quantize,
        }
    }
}

/// Paginated track list response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct TrackPageDto {
    /// Tracks within `[offset, offset + limit)`.
    pub tracks: Vec<TrackDto>,
    /// Total matching tracks across all pages.
    pub total_count: u64,
    /// Echoed zero-based offset.
    pub offset: u64,
    /// Echoed page limit.
    pub limit: u64,
}

impl From<TrackPage> for TrackPageDto {
    fn from(page: TrackPage) -> Self {
        Self {
            tracks: page.tracks.into_iter().map(TrackDto::from).collect(),
            total_count: page.total_count,
            offset: page.offset,
            limit: page.limit,
        }
    }
}

/// Single beat marker inside [`BeatGridDto`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct BeatEntryDto {
    /// Beat position within a 4/4 bar (`1..=4`, `1` = downbeat).
    pub beat_num: u16,
    /// Instantaneous tempo (`BPM * 100`).
    pub bpm_x100: u16,
    /// Millisecond timestamp (`PQTZ`).
    pub time_ms: u32,
    /// Sub-millisecond microsecond offset (`0..=999`, `PQT2`).
    pub time_us: u16,
}

impl From<BeatEntry> for BeatEntryDto {
    fn from(e: BeatEntry) -> Self {
        Self {
            beat_num: e.beat_num,
            bpm_x100: e.bpm_x100,
            time_ms: e.time_ms,
            time_us: e.time_us,
        }
    }
}

/// Complete track beatgrid (`PQTZ` + `PQT2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct BeatGridDto {
    /// Normal vs Dynamic mode.
    pub mode: BeatAnalysisModeDto,
    /// Fine beat-adjust offset (`PQT2 +0x14`).
    pub beat_adjust_offset: i16,
    /// Beat number offset (`PQT2 +0x30`).
    pub beat_num_offset: u32,
    /// Chronologically ordered beat entries.
    pub entries: Vec<BeatEntryDto>,
}

impl From<BeatGrid> for BeatGridDto {
    fn from(grid: BeatGrid) -> Self {
        Self {
            mode: grid.mode.into(),
            beat_adjust_offset: grid.beat_adjust_offset,
            beat_num_offset: grid.beat_num_offset,
            entries: grid.entries.into_iter().map(BeatEntryDto::from).collect(),
        }
    }
}

/// Cue slot identity (`"memory"` or hot cue pad `0..=15` for A–P).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CueSlotDto {
    /// Memory cue or memory loop.
    Memory,
    /// Hot cue pad index `0..=15` (`0` = A, `1` = B, ..., `15` = P).
    Hot {
        /// Zero-based hot cue pad index (`0..=15`).
        index: u8,
    },
}

impl TryFrom<CueSlotDto> for CueSlot {
    type Error = BackendError;

    fn try_from(value: CueSlotDto) -> Result<Self> {
        match value {
            CueSlotDto::Memory => Ok(Self::Memory),
            CueSlotDto::Hot { index } => Self::hot(index).map_err(BackendError::from),
        }
    }
}

impl From<CueSlot> for CueSlotDto {
    fn from(value: CueSlot) -> Self {
        match value {
            CueSlot::Memory => Self::Memory,
            CueSlot::Hot(index) => Self::Hot { index },
        }
    }
}

/// RGB + palette cue color metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct CueColorDto {
    /// Memory cue color ID (`0` = none, `1..=8` = Pink..Purple).
    pub color_id: u8,
    /// Optional hot cue color table index (`1..=64`).
    pub color_table_index: Option<u8>,
    /// Red (`0..=255`).
    pub r: u8,
    /// Green (`0..=255`).
    pub g: u8,
    /// Blue (`0..=255`).
    pub b: u8,
}

impl From<CueColor> for CueColorDto {
    fn from(c: CueColor) -> Self {
        Self {
            color_id: c.color_id,
            color_table_index: c.color_table_index,
            r: c.r,
            g: c.g,
            b: c.b,
        }
    }
}

impl TryFrom<CueColorDto> for CueColor {
    type Error = BackendError;

    fn try_from(c: CueColorDto) -> Result<Self> {
        let color = Self {
            color_id: c.color_id,
            color_table_index: c.color_table_index,
            r: c.r,
            g: c.g,
            b: c.b,
        };
        color.validate()?;
        Ok(color)
    }
}

/// Rational beat-loop fraction (`numerator / denominator` beats).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct LoopFractionDto {
    /// Numerator in beats (e.g. `1`, `4`, `8`).
    pub numerator: u16,
    /// Denominator in beats (e.g. `1`, `2`, `4`, `16`; must be `>= 1`).
    pub denominator: u16,
}

impl From<LoopFraction> for LoopFractionDto {
    fn from(f: LoopFraction) -> Self {
        Self {
            numerator: f.numerator,
            denominator: f.denominator,
        }
    }
}

impl TryFrom<LoopFractionDto> for LoopFraction {
    type Error = BackendError;

    fn try_from(f: LoopFractionDto) -> Result<Self> {
        Self::new(f.numerator, f.denominator).map_err(BackendError::from)
    }
}

/// Input payload for creating or updating a cue or loop via `upsert_cue`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct CueInputDto {
    /// Cue slot (`memory` or `hot { index }`).
    pub slot: CueSlotDto,
    /// Whether this memory loop is an Active Loop (`Kind == 4`).
    pub is_active_loop: bool,
    /// Cue/loop in-point in milliseconds.
    pub in_time_ms: u32,
    /// Sub-millisecond microsecond offset (`0..=999`).
    pub in_time_us: u16,
    /// Optional loop out-point in milliseconds (`null` for cue point).
    pub out_time_ms: Option<u32>,
    /// Sub-millisecond microsecond offset for out-point (`0..=999`).
    pub out_time_us: u16,
    /// Optional cue color metadata.
    pub color: Option<CueColorDto>,
    /// Freeform UTF-8 comment.
    pub comment: String,
    /// Optional rational beat-loop length.
    pub loop_fraction: Option<LoopFractionDto>,
}

impl TryFrom<CueInputDto> for Cue {
    type Error = BackendError;

    fn try_from(input: CueInputDto) -> Result<Self> {
        let slot = CueSlot::try_from(input.slot)?;
        let color = input.color.map(CueColor::try_from).transpose()?;
        let loop_fraction = input
            .loop_fraction
            .map(LoopFraction::try_from)
            .transpose()?;
        let cue = Self {
            slot,
            is_active_loop: input.is_active_loop,
            in_time_ms: input.in_time_ms,
            in_time_us: input.in_time_us,
            out_time_ms: input.out_time_ms,
            out_time_us: input.out_time_us,
            color,
            comment: input.comment,
            loop_fraction,
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        };
        cue.validate()?;
        Ok(cue)
    }
}

/// Persisted cue or loop returned by `get_track_detail` and `upsert_cue`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct CueRecordDto {
    /// SQLite row ID (`cues.id`).
    pub id: i64,
    /// Owning track row ID (`cues.track_id`).
    pub track_id: i64,
    /// Cue slot (`memory` or `hot { index }`).
    pub slot: CueSlotDto,
    /// Whether this memory loop is an Active Loop (`Kind == 4`).
    pub is_active_loop: bool,
    /// Cue/loop in-point in milliseconds.
    pub in_time_ms: u32,
    /// Sub-millisecond microsecond offset (`0..=999`).
    pub in_time_us: u16,
    /// Optional loop out-point in milliseconds.
    pub out_time_ms: Option<u32>,
    /// Sub-millisecond microsecond offset for out-point (`0..=999`).
    pub out_time_us: u16,
    /// Optional color metadata.
    pub color: Option<CueColorDto>,
    /// Freeform UTF-8 comment.
    pub comment: String,
    /// Optional rational beat-loop length.
    pub loop_fraction: Option<LoopFractionDto>,
}

impl From<CueRecord> for CueRecordDto {
    fn from(rec: CueRecord) -> Self {
        Self {
            id: rec.id,
            track_id: rec.track_id,
            slot: rec.cue.slot.into(),
            is_active_loop: rec.cue.is_active_loop,
            in_time_ms: rec.cue.in_time_ms,
            in_time_us: rec.cue.in_time_us,
            out_time_ms: rec.cue.out_time_ms,
            out_time_us: rec.cue.out_time_us,
            color: rec.cue.color.map(CueColorDto::from),
            comment: rec.cue.comment,
            loop_fraction: rec.cue.loop_fraction.map(LoopFractionDto::from),
        }
    }
}

/// Full track detail combining metadata, beatgrid, and all cues/loops.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct TrackDetailDto {
    /// Core track metadata and loudness summary.
    pub track: TrackDto,
    /// Optional beatgrid.
    pub beat_grid: Option<BeatGridDto>,
    /// All persisted cues and loops.
    pub cues: Vec<CueRecordDto>,
}

impl From<TrackDetail> for TrackDetailDto {
    fn from(detail: TrackDetail) -> Self {
        Self {
            track: detail.track.into(),
            beat_grid: detail.beat_grid.map(BeatGridDto::from),
            cues: detail.cues.into_iter().map(CueRecordDto::from).collect(),
        }
    }
}

/// Recursive folder or playlist tree node returned by `list_playlists`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct PlaylistDto {
    /// SQLite row ID (`playlists.id`).
    pub id: i64,
    /// Optional parent folder ID (`null` for top-level).
    pub parent_id: Option<i64>,
    /// Display name.
    pub name: String,
    /// `true` for folder nodes, `false` for leaf playlists.
    pub is_folder: bool,
    /// Relative sibling sort order.
    pub sort_order: i32,
    /// Direct track count (leaf) or recursive subtree track count (folder).
    pub track_count: u64,
    /// Ordered child folders and playlists.
    pub children: Vec<Self>,
}

impl From<PlaylistTreeNode> for PlaylistDto {
    fn from(node: PlaylistTreeNode) -> Self {
        Self {
            id: node.playlist.id,
            parent_id: node.playlist.parent_id,
            name: node.playlist.name,
            is_folder: node.playlist.is_folder,
            sort_order: node.playlist.sort_order,
            track_count: node.track_count,
            children: node.children.into_iter().map(Self::from).collect(),
        }
    }
}

/// Ordered playlist membership row returned by `get_playlist_tracks`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct PlaylistTrackDto {
    /// Zero-based position inside the playlist.
    pub position: u32,
    /// Persisted track metadata.
    pub track: TrackDto,
    /// Unix timestamp (seconds) when added to this playlist.
    pub added_at: i64,
}

impl From<PlaylistTrackEntry> for PlaylistTrackDto {
    fn from(entry: PlaylistTrackEntry) -> Self {
        Self {
            position: entry.position,
            track: entry.track.into(),
            added_at: entry.added_at,
        }
    }
}

/// Result returned when starting a background folder import/analysis job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct FolderImportStartDto {
    /// Canonical path being scanned and analyzed.
    pub path: String,
    /// Number of newly discovered audio files queued for analysis.
    pub queued_new: u32,
    /// Number of modified audio files queued for re-analysis.
    pub queued_modified: u32,
    /// Number of unchanged audio files skipped in O(1).
    pub skipped_unchanged: u32,
    /// Number of non-audio files ignored.
    pub ignored_files: u32,
}

/// Typed background analysis progress event emitted while `import_folder` runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type, Event)]
pub struct AnalysisProgressEvent {
    /// Lifecycle phase (`"scanning"`, `"analyzing"`, `"completed"`, `"cancelled"`, `"failed"`).
    pub status: String,
    /// Number of tracks completed so far.
    pub completed: u32,
    /// Total tracks queued in this batch.
    pub total: u32,
    /// Number of tracks successfully analyzed and persisted.
    pub succeeded: u32,
    /// Number of tracks that failed to decode or analyze.
    pub failed: u32,
    /// Optional filename or path currently processed.
    pub current_file: Option<String>,
    /// Optional diagnostic message on completion/failure.
    pub message: Option<String>,
}

/// Summary returned by `import_rekordbox_xml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ImportSummaryDto {
    /// Newly inserted tracks.
    pub tracks_imported: u32,
    /// Existing tracks updated by `file_path`.
    pub tracks_updated: u32,
    /// Tracks whose `<TEMPO>` beatgrid was persisted.
    pub beat_grids_imported: u32,
    /// Total cues and loops persisted.
    pub cues_imported: u32,
    /// Playlist folders created.
    pub folders_created: u32,
    /// Leaf playlists created.
    pub playlists_created: u32,
    /// Playlist track references linked.
    pub playlist_entries_linked: u32,
    /// Playlist references skipped due to missing tracks.
    pub skipped_playlist_refs: u32,
}

impl From<ImportSummary> for ImportSummaryDto {
    fn from(s: ImportSummary) -> Self {
        Self {
            tracks_imported: usize_to_u32(s.tracks_imported),
            tracks_updated: usize_to_u32(s.tracks_updated),
            beat_grids_imported: usize_to_u32(s.beat_grids_imported),
            cues_imported: usize_to_u32(s.cues_imported),
            folders_created: usize_to_u32(s.folders_created),
            playlists_created: usize_to_u32(s.playlists_created),
            playlist_entries_linked: usize_to_u32(s.playlist_entries_linked),
            skipped_playlist_refs: usize_to_u32(s.skipped_playlist_refs),
        }
    }
}

// ============================================================================
// Audio Engine & Telemetry DTOs
// ============================================================================

/// Summary returned by `load_deck` once the track PCM is decoded into RAM and handed to the audio thread.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct LoadedDeckInfoDto {
    /// Target deck (`A` or `B`).
    pub deck: DeckIdDto,
    /// SQLite track row ID.
    pub track_id: i64,
    /// Track UUID string.
    pub track_uuid: String,
    /// Total decoded stereo PCM frame count.
    pub duration_frames: u64,
    /// Decoded PCM sample rate in Hz.
    pub sample_rate_hz: u32,
    /// Pre-computed `1/150s`-aligned Auto Cue frame index.
    pub auto_cue_frame: u64,
    /// Nominal original tempo (`BPM * 100`).
    pub original_bpm_x100: u16,
}

/// Secondary deck playback mode flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct DeckPlaybackFlagsDto {
    /// Key Lock (Master Tempo) enabled.
    pub key_lock: bool,
    /// Reverse playback enabled.
    pub reverse: bool,
    /// Master deck quantize enabled.
    pub quantize_enabled: bool,
}

impl From<DeckPlaybackFlags> for DeckPlaybackFlagsDto {
    fn from(f: DeckPlaybackFlags) -> Self {
        Self {
            key_lock: f.key_lock,
            reverse: f.reverse,
            quantize_enabled: f.quantize_enabled,
        }
    }
}

/// Real-time per-deck telemetry snapshot (`ODJT` V2 fields included alongside V1 prefix).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Type)]
#[allow(clippy::struct_excessive_bools)]
pub struct DeckTelemetryDto {
    /// Current playhead sample frame index.
    pub sample_pos: u64,
    /// Total stereo PCM frames (`0` when unloaded).
    pub duration_frames: u64,
    /// Track PCM sample rate in Hz (`0` when unloaded).
    pub sample_rate_hz: u32,
    /// Effective tempo (`BPM * 100`).
    pub effective_bpm_x100: u16,
    /// Original tempo (`BPM * 100`).
    pub original_bpm_x100: u16,
    /// Tempo playback rate multiplier (`1.0` = 0% pitch).
    pub playback_rate: f64,
    /// Whether the deck is actively playing.
    pub playing: bool,
    /// Active loop start timestamp in ms, if engaged.
    pub active_loop_in_ms: Option<u32>,
    /// Active loop end timestamp in ms, if engaged.
    pub active_loop_out_ms: Option<u32>,
    /// Whether a loop is currently engaged.
    pub loop_active: bool,
    /// Current CDJ Cue point frame index.
    pub cue_point_frame: u64,
    /// Post-fader left-channel peak VU (`0.0..=1.0+`).
    pub vu_left: f32,
    /// Post-fader right-channel peak VU (`0.0..=1.0+`).
    pub vu_right: f32,
    /// Whether a track is currently loaded.
    pub track_loaded: bool,
    /// Secondary playback mode flags.
    pub flags: DeckPlaybackFlagsDto,
    /// Monotonic host/audio output timestamp in nanoseconds.
    pub host_timestamp_ns: u64,
    /// Low EQ band kill switch active (`ODJT` V2 `flags` bit 6).
    pub eq_low_kill: bool,
    /// Mid EQ band kill switch active (`ODJT` V2 `flags` bit 7).
    pub eq_mid_kill: bool,
    /// High EQ band kill switch active (`ODJT` V2 `flags` bit 8).
    pub eq_high_kill: bool,
    /// Continuous BPM/phase sync locked to the opposite deck (`ODJT` V2 `flags` bit 9).
    pub sync_locked: bool,
    /// Continuous sync aligns 4-beat downbeat phase (`ODJT` V2 `flags` bit 10).
    pub sync_align_downbeat: bool,
    /// Per-deck `AutoGain` enabled (`ODJT` V2 `flags` bit 11).
    pub auto_gain_enabled: bool,
    /// Bitmask of currently automated deck parameters (`b0..6`: `eq_low..pitch_ratio`).
    pub automated_param_mask: u32,
    /// Live post-automation Low isolator EQ gain in dB.
    pub eq_low_db: f32,
    /// Live post-automation Mid isolator EQ gain in dB.
    pub eq_mid_db: f32,
    /// Live post-automation High isolator EQ gain in dB.
    pub eq_high_db: f32,
    /// Live post-automation bipolar ZDF-SVF filter position (`[-1.0, +1.0]`).
    pub filter_position: f32,
    /// Live filter resonance `Q * 100` (e.g. `141` for `sqrt(2)`).
    pub filter_q_x100: u16,
    /// Live post-automation channel fader (`[0.0, 1.0]`).
    pub fader: f32,
    /// Live post-automation input trim in dB (`[-24.0, +12.0]`).
    pub trim_db: f32,
    /// Fractional beat phase in `[0.0, 1.0)`.
    pub beat_phase: f32,
    /// Zero-based beatgrid index (`null` if no beatgrid).
    pub beat_index: Option<u32>,
    /// 1-based beat within the bar (`1..=4`, `0` if no beatgrid).
    pub beat_in_bar: u8,
    /// Beats per bar (`4` when beatgrid present, `0` if none).
    pub bar_beats: u8,
    /// Number of armed pending actions/ramps on this deck (`0..=64`).
    pub pending_action_count: u8,
    /// Active DJ automation group driving this deck (`0` = none).
    pub active_automation_group: u32,
    /// Earliest armed `AtDeckFrame` on this deck (`null` if none).
    pub next_scheduled_frame: Option<u64>,
}

impl From<DeckTelemetry> for DeckTelemetryDto {
    fn from(t: DeckTelemetry) -> Self {
        Self {
            sample_pos: t.sample_pos,
            duration_frames: t.duration_frames,
            sample_rate_hz: t.sample_rate_hz,
            effective_bpm_x100: t.effective_bpm_x100,
            original_bpm_x100: t.original_bpm_x100,
            playback_rate: t.playback_rate,
            playing: t.playing,
            active_loop_in_ms: t.active_loop_in_ms,
            active_loop_out_ms: t.active_loop_out_ms,
            loop_active: t.loop_active,
            cue_point_frame: t.cue_point_frame,
            vu_left: t.vu_left,
            vu_right: t.vu_right,
            track_loaded: t.track_loaded,
            flags: t.flags.into(),
            host_timestamp_ns: t.host_timestamp_ns,
            eq_low_kill: t.eq_low_kill,
            eq_mid_kill: t.eq_mid_kill,
            eq_high_kill: t.eq_high_kill,
            sync_locked: t.sync_locked,
            sync_align_downbeat: t.sync_align_downbeat,
            auto_gain_enabled: t.auto_gain_enabled,
            automated_param_mask: t.automated_param_mask,
            eq_low_db: t.eq_low_db,
            eq_mid_db: t.eq_mid_db,
            eq_high_db: t.eq_high_db,
            filter_position: t.filter_position,
            filter_q_x100: t.filter_q_x100,
            fader: t.fader,
            trim_db: t.trim_db,
            beat_phase: t.beat_phase,
            beat_index: t.beat_index,
            beat_in_bar: t.beat_in_bar,
            bar_beats: t.bar_beats,
            pending_action_count: t.pending_action_count,
            active_automation_group: t.active_automation_group,
            next_scheduled_frame: t.next_scheduled_frame,
        }
    }
}

/// Complete dual-deck + master telemetry snapshot returned by `get_telemetry_snapshot`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Type)]
#[allow(clippy::struct_excessive_bools)]
pub struct TelemetrySnapshotDto {
    /// Deck A telemetry.
    pub deck_a: DeckTelemetryDto,
    /// Deck B telemetry.
    pub deck_b: DeckTelemetryDto,
    /// Master left peak VU (`0.0..=1.0`).
    pub master_vu_left: f32,
    /// Master right peak VU (`0.0..=1.0`).
    pub master_vu_right: f32,
    /// Current crossfader position (`-1.0` = A, `0.0` = center, `+1.0` = B).
    pub crossfader: f32,
    /// Audio engine output sample rate in Hz.
    pub output_sample_rate_hz: u32,
    /// Monotonic host/audio output timestamp in nanoseconds.
    pub host_timestamp_ns: u64,
    /// Monotonic publish sequence counter.
    pub sequence: u64,
    /// Master output gain in dB (`[-60.0, +6.0]`).
    pub master_gain_db: f32,
    /// Monitor ducking attenuation in dB (`[-60.0, 0.0]`).
    pub master_monitor_duck_db: f32,
    /// Active DJ automation group (`0` = none; excludes `VOICE_DUCK_GROUP_ID`).
    pub active_automation_group: u32,
    /// Count of active/armed non-voice ramps (`0..=32`).
    pub active_ramp_count: u8,
    /// Count of pending scheduled actions (`0..=32`).
    pub pending_action_count: u8,
    /// Whether the crossfader is currently driven by automation.
    pub crossfader_automated: bool,
    /// Whether master gain is currently driven by automation.
    pub master_gain_automated: bool,
    /// Whether monitor ducking is currently active.
    pub monitor_duck_active: bool,
    /// Whether at least one undo snapshot is available in the 32-slot RT undo ring.
    pub undo_available: bool,
    /// Monotonic automation state-change counter (trigger/complete/cancel/take-over/undo).
    pub automation_sequence: u32,
}

impl From<EngineTelemetrySnapshot> for TelemetrySnapshotDto {
    fn from(s: EngineTelemetrySnapshot) -> Self {
        Self {
            deck_a: s.deck_a.into(),
            deck_b: s.deck_b.into(),
            master_vu_left: s.master_vu_left,
            master_vu_right: s.master_vu_right,
            crossfader: s.crossfader,
            output_sample_rate_hz: s.output_sample_rate_hz,
            host_timestamp_ns: s.host_timestamp_ns,
            sequence: s.sequence,
            master_gain_db: s.master_gain_db,
            master_monitor_duck_db: s.master_monitor_duck_db,
            active_automation_group: s.active_automation_group,
            active_ramp_count: s.active_ramp_count,
            pending_action_count: s.pending_action_count,
            crossfader_automated: s.crossfader_automated,
            master_gain_automated: s.master_gain_automated,
            monitor_duck_active: s.monitor_duck_active,
            undo_available: s.undo_available,
            automation_sequence: s.automation_sequence,
        }
    }
}

// ============================================================================
// Beatgrid Editing DTOs
// ============================================================================

/// Beatgrid edit operation applied by `update_beat_grid`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Type)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BeatGridEditOp {
    /// Shift every beat entry by `delta_ms` (positive or negative, fractional ms supported).
    NudgeMs {
        /// Millisecond offset to apply (e.g. `+2.5` or `-1.0`).
        delta_ms: f64,
    },
    /// Halve the track BPM and rebuild beat spacing while preserving the downbeat anchor.
    HalfBpm,
    /// Double the track BPM and subdivide intervals while preserving the downbeat anchor.
    DoubleBpm,
    /// Anchor Beat 1 (downbeat) at the given millisecond + microsecond timestamp.
    SetFirstBeat {
        /// Target downbeat timestamp in milliseconds.
        time_ms: u32,
        /// Target sub-millisecond offset (`0..=999`).
        time_us: u16,
    },
    /// Set an explicit constant BPM (`20.0..=300.0`) anchored at the current first beat.
    SetBpm {
        /// Target tempo in BPM.
        bpm: f64,
    },
}

// ============================================================================
// USB Sync Manager DTOs
// ============================================================================

/// Mounted external drive / volume metadata returned by `list_mounted_volumes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct VolumeInfoDto {
    /// Display volume name (e.g. `"PIONEER_USB"`).
    pub name: String,
    /// Canonical host mount path (e.g. `"/Volumes/PIONEER_USB"`).
    pub mount_path: String,
    /// Total volume capacity in bytes.
    pub total_bytes: u64,
    /// Available unprivileged free space in bytes.
    pub free_bytes: u64,
    /// Whether `PIONEER/rekordbox/export.pdb` already exists on this volume.
    pub has_export_pdb: bool,
    /// Whether `PIONEER/rekordbox/opendsync.manifest` already exists on this volume.
    pub has_opendsync_manifest: bool,
    /// Number of tracks recorded in `opendsync.manifest`, if present and readable.
    pub manifest_track_count: Option<u32>,
}

/// Policy for handling playlists exceeding legacy `DeviceSQL`'s 1,000-track hardware cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum PlaylistLimitPolicyDto {
    /// Auto-split into `"<Name> (Part 1)"`, `"<Name> (Part 2)"`, ... with a warning.
    #[default]
    AutoSplit,
    /// Abort export if any playlist exceeds 1,000 tracks.
    Block,
}

impl From<PlaylistLimitPolicyDto> for PlaylistLimitPolicy {
    fn from(v: PlaylistLimitPolicyDto) -> Self {
        match v {
            PlaylistLimitPolicyDto::AutoSplit => Self::AutoSplit,
            PlaylistLimitPolicyDto::Block => Self::Block,
        }
    }
}

/// Policy for reconciling an existing rekordbox `export.pdb` when no `opendsync.manifest` exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum ReconcilePolicyDto {
    /// Preserve pre-existing tracks/playlists/history and merge new exports alongside them.
    #[default]
    MergeExisting,
    /// Replace `export.pdb` with the new selection and delete stale prior export files.
    CleanSync,
}

impl From<ReconcilePolicyDto> for ReconcilePolicy {
    fn from(v: ReconcilePolicyDto) -> Self {
        match v {
            ReconcilePolicyDto::MergeExisting => Self::MergeExisting,
            ReconcilePolicyDto::CleanSync => Self::CleanSync,
        }
    }
}

impl From<ReconcilePolicy> for ReconcilePolicyDto {
    fn from(v: ReconcilePolicy) -> Self {
        match v {
            ReconcilePolicy::MergeExisting => Self::MergeExisting,
            ReconcilePolicy::CleanSync => Self::CleanSync,
        }
    }
}

/// Target flash storage write concurrency profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum FlashProfileDto {
    /// USB 3.0 FAT32 thumb drive (`Q = 1` strictly sequential streaming).
    #[default]
    #[serde(rename = "usb3_fat32")]
    Usb3Fat32,
    /// High-speed USB 3.2 Gen 2 / `NVMe` portable SSD (`Q = 4` concurrent writers).
    #[serde(rename = "high_speed_ssd")]
    HighSpeedSsd,
}

impl From<FlashProfileDto> for FlashProfile {
    fn from(v: FlashProfileDto) -> Self {
        match v {
            FlashProfileDto::Usb3Fat32 => Self::Usb3Fat32,
            FlashProfileDto::HighSpeedSsd => Self::HighSpeedSsd,
        }
    }
}

/// Request payload for `preview_usb_export` and `run_usb_export`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ExportRequestDto {
    /// Target USB mount root or destination directory path.
    pub target_root: String,
    /// Playlist/folder names to export (empty = export entire library & playlist tree).
    pub playlist_names: Vec<String>,
    /// Policy for playlists exceeding 1,000 tracks.
    pub playlist_limit_policy: PlaylistLimitPolicyDto,
    /// Policy for pre-existing rekordbox `export.pdb` reconciliation.
    pub reconcile_policy: ReconcilePolicyDto,
    /// Flash write profile (`usb3_fat32` vs `high_speed_ssd`).
    pub flash_profile: FlashProfileDto,
    /// Optional USB device label (defaults to `"OPENDJ"`).
    pub device_name: Option<String>,
    /// Optional DJ profile username (defaults to `"OpenDJ"`).
    pub dj_username: Option<String>,
}

/// Non-fatal USB export warning displayed in Sync Manager preview and completion summaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportWarningDto {
    /// A playlist exceeded 1,000 tracks and was split into sequential parts.
    PlaylistSplit {
        /// Original playlist display name.
        original_name: String,
        /// Original track count before splitting.
        track_count: u32,
        /// Generated part names in order.
        parts: Vec<String>,
    },
    /// Existing `export.pdb` without `opendsync.manifest` was reconciled.
    ExistingPdbReconciled {
        /// Tracks discovered in the existing `export.pdb`.
        existing_tracks: u32,
        /// Existing tracks preserved.
        preserved_tracks: u32,
        /// Policy applied.
        policy: ReconcilePolicyDto,
    },
    /// Local ANLZ cache files were missing for a track.
    MissingAnlzCache {
        /// Track UUID string.
        track_id: String,
        /// Track title.
        title: String,
        /// Expected local ANLZ cache path.
        expected_dir: String,
    },
    /// Artwork decode/resize failed; track exported without artwork.
    ArtworkDecodeFailed {
        /// Track UUID string.
        track_id: String,
        /// Diagnostic error detail.
        detail: String,
    },
}

impl From<ExportWarning> for ExportWarningDto {
    fn from(w: ExportWarning) -> Self {
        match w {
            ExportWarning::PlaylistSplit {
                original_name,
                track_count,
                parts,
            } => Self::PlaylistSplit {
                original_name,
                track_count: usize_to_u32(track_count),
                parts,
            },
            ExportWarning::ExistingPdbReconciled {
                existing_tracks,
                preserved_tracks,
                policy,
            } => Self::ExistingPdbReconciled {
                existing_tracks: usize_to_u32(existing_tracks),
                preserved_tracks: usize_to_u32(preserved_tracks),
                policy: policy.into(),
            },
            ExportWarning::MissingAnlzCache {
                track_id,
                title,
                expected_dir,
            } => Self::MissingAnlzCache {
                track_id: track_id.to_string(),
                title,
                expected_dir: expected_dir.display().to_string(),
            },
            ExportWarning::ArtworkDecodeFailed { track_id, detail } => Self::ArtworkDecodeFailed {
                track_id: track_id.to_string(),
                detail,
            },
        }
    }
}

/// Fast non-destructive manifest diff preview returned by `preview_usb_export`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ExportPreviewDto {
    /// Canonicalized target path.
    pub target_root: String,
    /// Discovered drive sync state (`"fresh"`, `"managed"`, `"needs_reconcile"`).
    pub target_state: String,
    /// Total tracks in the export selection.
    pub total_tracks: u32,
    /// Total leaf playlists after any >1,000-track splits.
    pub exported_playlists: u32,
    /// Tracks unchanged relative to `opendsync.manifest` (0 bytes copied).
    pub unchanged_tracks: u32,
    /// Audio files that need copying.
    pub audio_to_copy: u32,
    /// Tracks whose ANLZ triplet needs writing.
    pub anlz_to_write: u32,
    /// Unique artwork pairs that need writing.
    pub artwork_to_write: u32,
    /// Orphaned files that will be deleted.
    pub files_to_delete: u32,
    /// Estimated total delta payload bytes to write.
    pub estimated_bytes_to_write: u64,
    /// Available space reported by `statvfs`, if available.
    pub available_bytes: Option<u64>,
    /// Existing foreign `export.pdb` track count, if reconciliation is required.
    pub existing_pdb_tracks: u32,
    /// Whether `export.pdb` / `exportExt.pdb` require rebuilding.
    pub pdb_needs_rebuild: bool,
    /// Diff computation latency in milliseconds.
    pub diff_elapsed_ms: u64,
    /// Warnings (including >1,000-track playlist split warnings).
    pub warnings: Vec<ExportWarningDto>,
}

/// Export pipeline phase reported over `ExportProgressEvent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum ExportPhaseDto {
    /// Scanning selection and diffing `opendsync.manifest`.
    ScanningAndDiffing,
    /// Deleting orphaned files on target drive.
    DeletingOrphans,
    /// Streaming audio files sequentially.
    CopyingAudio,
    /// Patching and writing ANLZ triplets.
    WritingAnlz,
    /// Resizing and writing artwork JPEGs.
    WritingArtwork,
    /// Assembling in-RAM PDBs and writing databases/settings/manifest.
    WritingDatabases,
    /// Executing final volume sync.
    FinalSync,
    /// Export finished cleanly.
    Completed,
}

impl From<ExportPhase> for ExportPhaseDto {
    fn from(p: ExportPhase) -> Self {
        match p {
            ExportPhase::ScanningAndDiffing => Self::ScanningAndDiffing,
            ExportPhase::DeletingOrphans => Self::DeletingOrphans,
            ExportPhase::CopyingAudio => Self::CopyingAudio,
            ExportPhase::WritingAnlz => Self::WritingAnlz,
            ExportPhase::WritingArtwork => Self::WritingArtwork,
            ExportPhase::WritingDatabases => Self::WritingDatabases,
            ExportPhase::FinalSync => Self::FinalSync,
            ExportPhase::Completed => Self::Completed,
        }
    }
}

/// Live USB export progress message streamed over `tauri::ipc::Channel<ExportProgressEvent>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct ExportProgressEvent {
    /// Active pipeline phase.
    pub phase: ExportPhaseDto,
    /// Human-readable phase label.
    pub phase_label: String,
    /// Completed file operations in the active phase.
    pub files_done: u32,
    /// Total file operations planned for the active phase.
    pub files_total: u32,
    /// Cumulative bytes written so far.
    pub bytes_written: u64,
    /// Estimated total delta bytes.
    pub bytes_total: u64,
    /// Rolling throughput in MB/s.
    pub throughput_mb_per_sec: f64,
}

impl From<ExportProgress> for ExportProgressEvent {
    fn from(p: ExportProgress) -> Self {
        Self {
            phase: p.phase.into(),
            phase_label: p.phase.label().to_owned(),
            files_done: usize_to_u32(p.files_done),
            files_total: usize_to_u32(p.files_total),
            bytes_written: p.bytes_written,
            bytes_total: p.bytes_total,
            throughput_mb_per_sec: p.throughput_mb_per_sec,
        }
    }
}

/// Reconciliation summary embedded in [`ExportSummaryDto`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ReconcileSummaryDto {
    /// Policy applied.
    pub policy: ReconcilePolicyDto,
    /// Existing tracks discovered in `export.pdb`.
    pub existing_tracks: u32,
    /// Existing tracks preserved.
    pub preserved_tracks: u32,
    /// Existing playlists discovered.
    pub existing_playlists: u32,
}

impl From<ReconcileSummary> for ReconcileSummaryDto {
    fn from(r: ReconcileSummary) -> Self {
        Self {
            policy: r.policy.into(),
            existing_tracks: usize_to_u32(r.existing_tracks),
            preserved_tracks: usize_to_u32(r.preserved_tracks),
            existing_playlists: usize_to_u32(r.existing_playlists),
        }
    }
}

/// Completion telemetry returned by `run_usb_export`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct ExportSummaryDto {
    /// Target USB root path.
    pub target_root: String,
    /// Total exported tracks managed by this run.
    pub total_tracks: u32,
    /// Total leaf playlists exported.
    pub exported_playlists: u32,
    /// Audio files copied.
    pub audio_copied: u32,
    /// Tracks whose ANLZ triplets were written.
    pub anlz_written: u32,
    /// Unique artwork pairs written.
    pub artwork_written: u32,
    /// Orphaned files deleted.
    pub files_deleted: u32,
    /// Tracks skipped as unchanged.
    pub unchanged_tracks: u32,
    /// Total payload bytes written.
    pub bytes_written: u64,
    /// Whether `export.pdb` / `exportExt.pdb` were rebuilt.
    pub databases_written: bool,
    /// Manifest diff duration in ms.
    pub diff_elapsed_ms: u64,
    /// In-RAM PDB assembly duration in ms.
    pub pdb_build_elapsed_ms: u64,
    /// Total export duration in ms.
    pub total_elapsed_ms: u64,
    /// Average write throughput in MB/s.
    pub throughput_mb_per_sec: f64,
    /// Optional reconciliation summary if pre-existing `export.pdb` was merged/cleaned.
    pub reconcile_summary: Option<ReconcileSummaryDto>,
    /// Non-fatal warnings surfaced during export.
    pub warnings: Vec<ExportWarningDto>,
}

impl From<ExportReport> for ExportSummaryDto {
    fn from(r: ExportReport) -> Self {
        Self {
            target_root: r.target_root.display().to_string(),
            total_tracks: usize_to_u32(r.total_tracks),
            exported_playlists: usize_to_u32(r.exported_playlists),
            audio_copied: usize_to_u32(r.audio_copied),
            anlz_written: usize_to_u32(r.anlz_written),
            artwork_written: usize_to_u32(r.artwork_written),
            files_deleted: usize_to_u32(r.files_deleted),
            unchanged_tracks: usize_to_u32(r.unchanged_tracks),
            bytes_written: r.bytes_written,
            databases_written: r.databases_written,
            diff_elapsed_ms: r.diff_elapsed_ms,
            pdb_build_elapsed_ms: r.pdb_build_elapsed_ms,
            total_elapsed_ms: r.total_elapsed_ms,
            throughput_mb_per_sec: r.throughput_mb_per_sec,
            reconcile_summary: r.reconcile_summary.map(ReconcileSummaryDto::from),
            warnings: r.warnings.into_iter().map(ExportWarningDto::from).collect(),
        }
    }
}

pub(crate) fn usize_to_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}
