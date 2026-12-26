//! Structured domain errors for `opendj-core`.

use thiserror::Error;

/// Errors returned when constructing or validating `open-dj` domain types.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CoreError {
    /// Musical key index outside the 24-key rekordbox range (`0..=23`).
    #[error("invalid musical key index {0}: expected 0..=23")]
    InvalidKeyIndex(u8),

    /// Unrecognized musical key string (Camelot, Classic, or `OpenKey`).
    #[error("unknown musical key: '{0}'")]
    UnknownMusicalKey(String),

    /// Beat number within a bar outside `1..=4`.
    #[error("invalid beat number {0}: expected 1..=4")]
    InvalidBeatNumber(u16),

    /// Sub-millisecond microsecond offset outside `0..=999`.
    #[error("invalid microsecond offset {0}: expected 0..=999")]
    InvalidMicrosecond(u16),

    /// Hot cue slot index outside `0..=15` (Hot Cues A through P).
    #[error("invalid hot cue slot index {0}: expected 0..=15 (A..P)")]
    InvalidHotCueSlot(u8),

    /// Hot cue letter outside `'A'..='P'`.
    #[error("invalid hot cue letter '{0}': expected 'A'..='P'")]
    InvalidHotCueLetter(char),

    /// Unrecognized ANLZ `hot_cue` wire slot number (expected `0..=16`).
    #[error("invalid ANLZ hot cue number {0}: expected 0..=16")]
    InvalidAnlzHotCueNumber(u32),

    /// Unrecognized rekordbox `Kind` enum value (note `Kind == 4` is Active Loop, `5..=17` are D..P).
    #[error("invalid rekordbox cue kind {0}")]
    InvalidCueKind(i32),

    /// Memory cue color ID outside `0..=8` (`0` = none, `1..=8` = Pink..Purple).
    #[error("invalid memory cue color ID {0}: expected 0..=8")]
    InvalidMemoryColorId(u8),

    /// Hot cue `ColorTableIndex` outside `1..=64`.
    #[error("invalid hot cue color table index {0}: expected 1..=64")]
    InvalidColorTableIndex(u8),

    /// Beat-loop rational fraction with zero denominator.
    #[error("invalid loop fraction {numerator}/{denominator}: denominator must be non-zero")]
    InvalidLoopFraction {
        /// Loop numerator (e.g., `1` or `4`).
        numerator: u16,
        /// Loop denominator (must be `>= 1`).
        denominator: u16,
    },

    /// Loop out-point precedes loop in-point.
    #[error("invalid loop bounds: out timestamp {out_us} us precedes in timestamp {in_us} us")]
    InvalidLoopBounds {
        /// Loop start timestamp in microseconds.
        in_us: u64,
        /// Loop end timestamp in microseconds.
        out_us: u64,
    },

    /// Active loop flag set on a cue that has no loop out-point or is a hot cue.
    #[error("active loop requires a memory cue with a loop out-point")]
    InvalidActiveLoop,

    /// Beatgrid entries are not strictly/monotonically ordered in time.
    #[error("beatgrid out of order at index {index}: {next_us} us < previous {prev_us} us")]
    BeatGridOutOfOrder {
        /// Zero-based index of the out-of-order beat entry.
        index: usize,
        /// Previous beat timestamp in microseconds.
        prev_us: u64,
        /// Current beat timestamp in microseconds.
        next_us: u64,
    },

    /// Fixed-length preview waveform array does not match the ANLZ specification.
    #[error("invalid {tag} waveform length: expected {expected} columns, got {actual}")]
    InvalidWaveformLength {
        /// ANLZ tag name (e.g., `"PWAV"`, `"PWV2"`, `"PWV4"`, `"PWV6"`).
        tag: &'static str,
        /// Expected column count.
        expected: usize,
        /// Observed column count.
        actual: usize,
    },

    /// Detailed 150 fps waveform streams disagree on column count.
    #[error("detailed waveform column count mismatch: PWV3={pwv3}, PWV5={pwv5}, PWV7={pwv7}")]
    WaveformCountMismatch {
        /// `PWV3` column count.
        pwv3: usize,
        /// `PWV5` column count.
        pwv5: usize,
        /// `PWV7` column count.
        pwv7: usize,
    },

    /// Invalid 16-character hexadecimal `xxHash64` digest string.
    #[error("invalid audio hash hex string '{0}': expected 16 hex characters")]
    InvalidAudioHashHex(String),

    /// Invalid `CueSeekInfo` CSV string (expected `"u64,u64,u32"`).
    #[error(
        "invalid cue seek info CSV '{0}': expected 'decoding_start_frame,file_offset_in_block,samples_in_block'"
    )]
    InvalidCueSeekInfoCsv(String),

    /// Unrecognized `PSSI` phrase mood value (expected `1`, `2`, or `3`).
    #[error("invalid phrase mood {0}: expected 1 (High), 2 (Mid), or 3 (Low)")]
    InvalidPhraseMood(u16),

    /// Vocal presence level outside `0..=4`.
    #[error("invalid vocal presence level {0}: expected 0..=4")]
    InvalidVocalLevel(u8),

    /// Track star rating outside `0..=5`.
    #[error("invalid track rating {0}: expected 0..=5")]
    InvalidRating(u8),

    /// Vocal class integer outside `0..=2`.
    #[error("invalid vocal class {0}: expected 0 (instrumental), 1 (chops), or 2 (lead)")]
    InvalidVocalClass(u8),

    /// Unrecognized MIR or automation enum wire string.
    #[error("invalid {kind} value: '{value}'")]
    InvalidMirEnum {
        /// Rust enum type name (e.g., `"PhraseLabel"`, `"RampCurve"`).
        kind: &'static str,
        /// Unrecognized string input.
        value: String,
    },

    /// Unrecognized AI provider, trace, span, or feedback enum wire string.
    #[error("invalid {kind} value: '{value}'")]
    InvalidTraceEnum {
        /// Rust enum type name (e.g., `"AiProviderKind"`, `"AiSpanKind"`).
        kind: &'static str,
        /// Unrecognized string input.
        value: String,
    },

    /// Malformed, truncated, or unsupported version of a packed `beat_features_blob`.
    #[error("invalid beat features blob: {0}")]
    InvalidBeatFeaturesBlob(String),

    /// Chroma BLOB does not have the expected 48-byte (`12 * f32`) length.
    #[error("invalid chroma blob length: expected {expected} bytes, got {actual}")]
    InvalidChromaBlob {
        /// Expected byte length (`48`).
        expected: usize,
        /// Observed byte length.
        actual: usize,
    },

    /// MIR or phrase field outside its canonical domain / SQLite `V2` `CHECK` bounds.
    #[error("invalid MIR field '{field}': {detail}")]
    InvalidMirRange {
        /// Name of the offending field.
        field: &'static str,
        /// Human-readable constraint violation details.
        detail: String,
    },
}
