//! Audio file format enum and track metadata model.

use serde::{Deserialize, Serialize};

use crate::{AudioHash, CoreError, MusicalKey, TrackId};

/// Supported audio container/codec formats across analysis, playback, and USB export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrackFileFormat {
    /// MPEG-1/2 Audio Layer III (`.mp3`).
    Mp3,
    /// Free Lossless Audio Codec (`.flac` / `.fla`).
    Flac,
    /// RIFF WAVE uncompressed PCM (`.wav`).
    Wav,
    /// Audio Interchange File Format (`.aif` / `.aiff`).
    Aiff,
    /// MPEG-4 Audio carrying AAC (`.m4a` / `.mp4`).
    M4aAac,
    /// MPEG-4 Audio carrying Apple Lossless (`.m4a`).
    M4aAlac,
    /// Ogg Vorbis/Opus container (`.ogg`).
    Ogg,
}

impl TrackFileFormat {
    /// Canonical lowercase file extension (without leading dot).
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Mp3 => "mp3",
            Self::Flac => "flac",
            Self::Wav => "wav",
            Self::Aiff => "aiff",
            Self::M4aAac | Self::M4aAlac => "m4a",
            Self::Ogg => "ogg",
        }
    }

    /// Infers a [`TrackFileFormat`] from a file extension (case-insensitive, optional leading dot).
    ///
    /// Note: `.m4a`/`.mp4` defaults to [`Self::M4aAac`] until container probing distinguishes ALAC.
    #[must_use]
    pub fn from_extension(ext: &str) -> Option<Self> {
        let cleaned = ext.trim().trim_start_matches('.');
        if cleaned.eq_ignore_ascii_case("mp3") {
            Some(Self::Mp3)
        } else if cleaned.eq_ignore_ascii_case("flac") || cleaned.eq_ignore_ascii_case("fla") {
            Some(Self::Flac)
        } else if cleaned.eq_ignore_ascii_case("wav") {
            Some(Self::Wav)
        } else if cleaned.eq_ignore_ascii_case("aif") || cleaned.eq_ignore_ascii_case("aiff") {
            Some(Self::Aiff)
        } else if cleaned.eq_ignore_ascii_case("m4a") || cleaned.eq_ignore_ascii_case("mp4") {
            Some(Self::M4aAac)
        } else if cleaned.eq_ignore_ascii_case("ogg") {
            Some(Self::Ogg)
        } else {
            None
        }
    }

    /// Maps to the legacy `DeviceSQL` `DJDBCONTENT.file_type` integer code.
    ///
    /// Matches rekordbox values: `1` = MP3, `4` = M4A, `5` = FLAC, `11` = WAV, `12` = AIFF, `0` = unsupported.
    #[must_use]
    pub const fn devicesql_file_type(self) -> u16 {
        match self {
            Self::Mp3 => 1,
            Self::M4aAac | Self::M4aAlac => 4,
            Self::Flac => 5,
            Self::Wav => 11,
            Self::Aiff => 12,
            Self::Ogg => 0,
        }
    }

    /// Decodes a `DeviceSQL` `DJDBCONTENT.file_type` integer code (`1`, `3`, `4`, `5`, `11`, `12`).
    #[must_use]
    pub const fn from_devicesql_file_type(code: u16) -> Option<Self> {
        match code {
            1 => Some(Self::Mp3),
            3 | 4 => Some(Self::M4aAac),
            5 => Some(Self::Flac),
            11 => Some(Self::Wav),
            12 => Some(Self::Aiff),
            _ => None,
        }
    }
}

/// Core metadata for an audio track in the local library, XML import, or USB export pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackMetadata {
    /// Stable local track identifier.
    pub id: TrackId,
    /// Optional external numeric ID (e.g. `rekordbox.xml` `TrackID` or `DeviceSQL` `content_id`).
    pub numeric_id: Option<u64>,
    /// Optional `xxHash64` content digest of the audio file.
    pub audio_hash: Option<AudioHash>,
    /// Canonical UTF-8 path to the audio file on disk (or `/Contents/...` on USB).
    pub file_path: String,
    /// Detected audio format/codec.
    pub file_format: TrackFileFormat,
    /// File size in bytes.
    pub file_size_bytes: u64,
    /// Track title.
    pub title: String,
    /// Primary artist name.
    pub artist: String,
    /// Optional album name.
    pub album: Option<String>,
    /// Optional album artist name.
    pub album_artist: Option<String>,
    /// Optional remixer credit.
    pub remixer: Option<String>,
    /// Optional composer credit.
    pub composer: Option<String>,
    /// Optional genre label.
    pub genre: Option<String>,
    /// Optional record label name.
    pub label: Option<String>,
    /// Optional freeform comment.
    pub comment: Option<String>,
    /// Optional International Standard Recording Code (ASCII, encoded with `0x90 0x03` quirk in `export.pdb`).
    pub isrc: Option<String>,
    /// Optional track number within album.
    pub track_number: Option<u16>,
    /// Optional disc number.
    pub disc_number: Option<u16>,
    /// Optional release year.
    pub year: Option<u16>,
    /// Track duration in milliseconds.
    pub duration_ms: u32,
    /// Sample rate in Hz (e.g. `44_100`, `48_000`, `96_000`).
    pub sample_rate_hz: u32,
    /// Channel count (typically `2` for stereo).
    pub channels: u8,
    /// Optional nominal bitrate in kbps.
    pub bitrate_kbps: Option<u32>,
    /// Optional tempo stored as `BPM * 100` (e.g. `12800` for `128.00` BPM).
    pub bpm_x100: Option<u16>,
    /// Optional detected or tagged musical key.
    pub key: Option<MusicalKey>,
    /// Star rating (`0..=5`).
    pub rating: u8,
    /// Optional track color tag ID (`0..=8`).
    pub color_id: Option<u8>,
    /// Cumulative play count.
    pub play_count: u32,
    /// Optional ISO-8601 date added (`YYYY-MM-DD`).
    pub date_added: Option<String>,
    /// Optional artwork identifier for `/PIONEER/Artwork/%05d/a<id>.jpg`.
    pub artwork_id: Option<u32>,
    /// Per-track quantize override (`djmdContent.DisableQuantize`).
    pub disable_quantize: bool,
    /// Per-track hot cue auto-load flag (`djmdContent.HotCueAutoLoad`).
    pub hot_cue_auto_load: bool,
    /// Optional relative analysis path (e.g. `/PIONEER/USBANLZ/P0XX/YYYYYYYY/ANLZ0000.DAT`).
    pub analysis_data_path: Option<String>,
}

impl TrackMetadata {
    /// Returns the track tempo in BPM as `f64`, if [`Self::bpm_x100`] is set.
    #[must_use]
    pub fn bpm(&self) -> Option<f64> {
        self.bpm_x100.map(|v| f64::from(v) / 100.0)
    }

    /// Validates metadata invariants (rating range `0..=5`, color ID range `0..=8`).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidRating`] or [`CoreError::InvalidMemoryColorId`] on invalid values.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.rating > 5 {
            return Err(CoreError::InvalidRating(self.rating));
        }
        if let Some(color) = self.color_id
            && color > 8
        {
            return Err(CoreError::InvalidMemoryColorId(color));
        }
        Ok(())
    }
}
