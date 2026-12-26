//! Core domain types, invariants, and structured errors for `open-dj`.
//!
//! All types in this crate are platform-independent, `serde`-serializable, and designed to mirror
//! exact rekordbox 7 / `DeviceSQL` wire contracts without leaking binary parsing concerns.

pub mod analysis;
pub mod automation;
pub mod beatgrid;
pub mod cue;
pub mod error;
pub mod id;
pub mod key;
pub mod mir;
pub mod playlist;
pub mod trace;
pub mod track;
pub mod waveform;

pub use analysis::{
    AnalysisBundle, LoudnessInfo, PhraseEntry, PhraseMood, SongStructure, VocalPresence,
};
pub use automation::{
    AutomationGroupId, DeckAutomationParam, EqBand, RampCurve, VOICE_DUCK_GROUP_ID,
};
pub use beatgrid::{BeatAnalysisMode, BeatEntry, BeatGrid};
pub use cue::{
    Cue, CueColor, CueKind, CueMpegInfo, CueSeekInfo, CueSlot, HOT_CUE_DEFAULT_COLOR_INDEX,
    HOT_CUE_EXTENDED_DEFAULT_COLOR_INDEX, LOOP_DEFAULT_COLOR_INDEX, LoopFraction,
    MAX_HOT_CUE_INDEX, MemoryCueColor, REKORDBOX_KIND_UNSET,
};
pub use error::CoreError;
pub use id::{AudioHash, TrackId};
pub use key::{KeyNotation, MusicalKey};
pub use mir::{
    ATONAL_TONAL_STRENGTH_THRESHOLD_X1000, BAR_ONE_CHECK_CONFIDENCE_THRESHOLD,
    BEAT_FEATURE_BYTES_V1, BEAT_FEATURES_BLOB_VERSION_V1, BEAT_FEATURES_HEADER_BYTES,
    BeatFeatureFrame, CHROMA_BINS, CHROMA_BLOB_BYTES, CURRENT_MIR_VERSION, EmbeddingQuant,
    EmbeddingScope, FunctionalRole, MirPhraseSummaryPatch, PhraseLabel, TrackMirFeatures,
    TrackPhrase, VocalClass, VocalSource, energy_100_to_1_10, pack_beat_features, pack_chroma,
    unpack_beat_features, unpack_chroma, validate_beat_features_blob,
};
pub use playlist::{LEGACY_DEVICESQL_MAX_PLAYLIST_TRACKS, PlaylistNode};
pub use trace::{
    AiFeedbackTag, AiProviderKind, AiSpanKind, AiSpanStatus, AiTraceSource, AiTraceStatus,
};
pub use track::{TrackFileFormat, TrackMetadata};
pub use waveform::{
    DEFAULT_PWVC, DETAILED_WAVEFORM_FPS, FlacSeekPoint, PVBR_ENTRY_COUNT, PWAV_COLUMNS,
    PWV2_COLUMNS, PWV4_COLUMNS, PWV6_COLUMNS, SeekTable, WaveformSet,
};
