//! Song structure (`PSSI`), loudness (`BS.1770-4`), vocal presence (`PVDI`), and complete
//! [`AnalysisBundle`] per-track payload.

use serde::{Deserialize, Serialize};

use crate::{
    AudioHash, BeatGrid, CoreError, Cue, MusicalKey, SeekTable, TrackId, TrackMirFeatures,
    TrackPhrase, WaveformSet,
};

/// Song structure mood classification (`PSSI +0x12`) selecting the phrase label vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[repr(u16)]
pub enum PhraseMood {
    /// Mood 1 (`G1` / High energy): `INTRO 1..OUTRO 2` (10 labels).
    #[default]
    High = 1,
    /// Mood 2 (`G2` / Mid energy): `INTRO`, `VERSE1..6`, `BRIDGE`, `CHORUS`, `OUTRO` (10 labels).
    Mid = 2,
    /// Mood 3 (`G3` / Low energy): `INTRO`, `VERSE 1`, `VERSE 2`, `CHORUS`, `BRIDGE`, `OUTRO` (6 labels).
    Low = 3,
}

impl PhraseMood {
    /// High-energy (`G1`) phrase labels from `djplay::SongStructInformation::G1_PHRASE_NAME`.
    pub const HIGH_LABELS: [&'static str; 10] = [
        "INTRO 1", "INTRO 2", "UP 1", "UP 2", "UP 3", "CHORUS 1", "CHORUS 2", "DOWN", "OUTRO 1",
        "OUTRO 2",
    ];

    /// Mid-energy (`G2`) phrase labels from `djplay::SongStructInformation::G2_PHRASE_NAME`.
    pub const MID_LABELS: [&'static str; 10] = [
        "INTRO", "VERSE1", "VERSE2", "VERSE3", "VERSE4", "VERSE5", "VERSE6", "BRIDGE", "CHORUS",
        "OUTRO",
    ];

    /// Low-energy (`G3`) phrase labels from `djplay::SongStructInformation::G3_PHRASE_NAME`.
    pub const LOW_LABELS: [&'static str; 6] =
        ["INTRO", "VERSE 1", "VERSE 2", "CHORUS", "BRIDGE", "OUTRO"];

    /// Parses a `PSSI` `mood` integer (`1`, `2`, or `3`).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidPhraseMood`] for values outside `1..=3`.
    pub const fn from_u16(value: u16) -> Result<Self, CoreError> {
        match value {
            1 => Ok(Self::High),
            2 => Ok(Self::Mid),
            3 => Ok(Self::Low),
            _ => Err(CoreError::InvalidPhraseMood(value)),
        }
    }

    /// Returns the `PSSI` wire value (`1`, `2`, or `3`).
    #[must_use]
    pub const fn to_u16(self) -> u16 {
        self as u16
    }

    /// Returns the phrase label table for this mood.
    #[must_use]
    pub const fn labels(self) -> &'static [&'static str] {
        match self {
            Self::High => &Self::HIGH_LABELS,
            Self::Mid => &Self::MID_LABELS,
            Self::Low => &Self::LOW_LABELS,
        }
    }
}

/// Single 24-byte phrase entry inside ANLZ `PSSI`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct PhraseEntry {
    /// One-based phrase sequence index.
    pub index: u16,
    /// Starting beat number of this phrase.
    pub beat: u16,
    /// Phrase kind ID within the track's [`PhraseMood`].
    pub kind: u16,
    /// Sub-phrase marker / lighting flag `k1`.
    pub k1: u16,
    /// Sub-phrase marker / lighting flag `k2`.
    pub k2: u16,
    /// Sub-phrase marker / lighting flag `k3`.
    pub k3: u16,
    /// Auxiliary flag word `b` between `k2` and `k3`.
    pub b_flag: u16,
    /// Whether a fill-in occurs before the next phrase (`0` or `1`).
    pub fill_in_flag: u16,
    /// Beat number where the fill-in starts (when `fill_in_flag != 0`).
    pub fill_in_beat: u16,
}

/// Complete song structure (`PSSI` tag in `.EXT`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SongStructure {
    /// Track energy mood (`1` = High, `2` = Mid, `3` = Low).
    pub mood: PhraseMood,
    /// Final beat number of the last phrase (`PSSI +0x1a`).
    pub end_beat: u16,
    /// Lighting/styling bank identifier (`PSSI +0x1c..+0x1d`).
    pub bank: u16,
    /// Ordered list of phrase markers.
    pub phrases: Vec<PhraseEntry>,
}

/// Track loudness measurements (ITU-R BS.1770-4) and computed DJ `AutoGain`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoudnessInfo {
    /// Integrated loudness in LUFS (e.g. `-8.5`).
    pub integrated_lufs: f32,
    /// Maximum true peak in dBTP (e.g. `-0.3`).
    pub true_peak_dbtp: f32,
    /// Computed `AutoGain` adjustment in dB to reach target playback reference loudness.
    pub auto_gain_db: f32,
    /// Optional EBU R128 loudness range (LRA) in LU.
    pub loudness_range_lu: Option<f32>,
}

/// Per-frame vocal presence levels (`PVDI` tag in `.2EX`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocalPresence {
    /// Analysis hop size in samples (rekordbox default: `1024`).
    pub hop_samples: u16,
    /// Analysis sample rate in Hz (rekordbox default: `22_050`).
    pub sample_rate_hz: u16,
    /// Per-frame vocal presence level in `0..=4`.
    pub levels: Vec<u8>,
}

impl Default for VocalPresence {
    fn default() -> Self {
        Self {
            hop_samples: 1_024,
            sample_rate_hz: 22_050,
            levels: Vec::new(),
        }
    }
}

impl VocalPresence {
    /// Validates that all vocal level entries are within `0..=4`.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidVocalLevel`] if any level exceeds `4`.
    pub fn validate(&self) -> Result<(), CoreError> {
        for &level in &self.levels {
            if level > 4 {
                return Err(CoreError::InvalidVocalLevel(level));
            }
        }
        Ok(())
    }
}

/// Complete per-track analysis payload uniting beatgrid, key, loudness, waveforms, cues,
/// seek tables, song structure, vocal presence, MIR features, and segmented phrases.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct AnalysisBundle {
    /// Stable track identifier.
    pub track_id: TrackId,
    /// Optional `xxHash64` digest of the analyzed audio file.
    pub audio_hash: Option<AudioHash>,
    /// Audio file path encoded in ANLZ `PPTH` (local `"?/<filename>"` or USB `"/Contents/..."`).
    pub audio_path: String,
    /// Total decoded PCM frame count.
    pub total_samples: u64,
    /// Track sample rate in Hz.
    pub sample_rate_hz: u32,
    /// Optional beatgrid (`PQTZ` + `PQT2`).
    pub beat_grid: Option<BeatGrid>,
    /// Optional detected musical key.
    pub key: Option<MusicalKey>,
    /// Optional ITU-R BS.1770-4 loudness and `AutoGain` metrics.
    pub loudness: Option<LoudnessInfo>,
    /// Multi-resolution waveform buffers (`PWAV`..`PWV7` + `PWVC`).
    pub waveforms: WaveformSet,
    /// Memory cues, hot cues (A–P), and loops (`PCOB`/`PCO2`).
    pub cues: Vec<Cue>,
    /// Optional format-specific seek table (`PVBR` for MP3 VBR, `PVB2` for FLAC).
    pub seek_table: Option<SeekTable>,
    /// Optional song structure phrases (`PSSI`).
    pub song_structure: Option<SongStructure>,
    /// Optional per-frame vocal presence (`PVDI`).
    pub vocal_presence: Option<VocalPresence>,
    /// Optional Pass-1 MIR descriptors and beat-feature cache (`track_mir_features`).
    #[serde(default)]
    pub mir_features: Option<TrackMirFeatures>,
    /// Optional segmented 0-indexed musical phrases (`track_phrases`).
    #[serde(default)]
    pub phrases: Vec<TrackPhrase>,
}

impl AnalysisBundle {
    /// Validates all nested domain invariants in this bundle.
    ///
    /// # Errors
    /// Returns the first [`CoreError`] encountered across beatgrid, waveforms, cues, vocal data,
    /// MIR features, or phrases.
    pub fn validate(&self) -> Result<(), CoreError> {
        if let Some(grid) = &self.beat_grid {
            grid.validate()?;
        }
        self.waveforms.validate()?;
        for cue in &self.cues {
            cue.validate()?;
        }
        if let Some(vocal) = &self.vocal_presence {
            vocal.validate()?;
        }
        if let Some(mir) = &self.mir_features {
            mir.validate()?;
        }
        for phrase in &self.phrases {
            phrase.validate()?;
        }
        Ok(())
    }
}
