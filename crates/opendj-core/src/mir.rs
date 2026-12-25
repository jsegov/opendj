//! Shared Music Information Retrieval (MIR) domain types, enums, packed per-beat acoustic
//! frames, phrase structures, and summary patches shared across analysis, storage, planning,
//! and desktop IPC.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Current schema/algorithm version for [`TrackMirFeatures`] records (`track_mir_features.mir_version`).
pub const CURRENT_MIR_VERSION: u16 = 1;

/// Packed byte width of a single V1 [`BeatFeatureFrame`].
pub const BEAT_FEATURE_BYTES_V1: usize = 12;

/// Binary blob format version byte written at offset `0` of `track_mir_features.beat_features_blob`.
pub const BEAT_FEATURES_BLOB_VERSION_V1: u8 = 1;

/// Fixed binary header size (`[version: u8, stride: u8, reserved: u16]`) preceding packed frames.
pub const BEAT_FEATURES_HEADER_BYTES: usize = 4;

/// Number of pitch-class bins in a normalized 12-TET chroma vector.
pub const CHROMA_BINS: usize = 12;

/// Byte size of a little-endian serialized 12-bin `f32` chroma BLOB (`12 * 4 = 48` bytes).
pub const CHROMA_BLOB_BYTES: usize = CHROMA_BINS * size_of::<f32>();

/// Phrase-confidence threshold (`0..=1000`) below which UI surfaces a 1-click "Set Bar 1" hint.
pub const BAR_ONE_CHECK_CONFIDENCE_THRESHOLD: u16 = 650;

/// Tonal-strength threshold (`0..=1000`) below which an intro or outro window is treated as atonal
/// (drum/percussion-only, eligible for cross-key blending).
pub const ATONAL_TONAL_STRENGTH_THRESHOLD_X1000: u16 = 300;

/// Maps an internal `1..=100` calibrated energy score linearly to a DJ-friendly `1.0..=10.0` scale.
///
/// Out-of-range inputs are clamped into `1..=100` so outputs always lie within `1.0..=10.0` with
/// exact endpoints (`1 -> 1.0`, `100 -> 10.0`).
#[must_use]
pub fn energy_100_to_1_10(energy: u8) -> f32 {
    let clamped = energy.clamp(1, 100);
    1.0 + f32::from(clamped - 1) / 11.0
}

/// Coarse vocal presence classification for a track or musical phrase.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum VocalClass {
    /// Instrumental / percussion-only (no salient vocals).
    #[default]
    Instrumental = 0,
    /// Sparse vocal chops, stabs, or background hooks.
    Chops = 1,
    /// Sustained or prominent lead vocal.
    Lead = 2,
}

impl VocalClass {
    /// Parses a numeric SQLite/wire vocal class code (`0`, `1`, or `2`).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidVocalClass`] for values outside `0..=2`.
    pub const fn from_u8(value: u8) -> Result<Self, CoreError> {
        match value {
            0 => Ok(Self::Instrumental),
            1 => Ok(Self::Chops),
            2 => Ok(Self::Lead),
            _ => Err(CoreError::InvalidVocalClass(value)),
        }
    }

    /// Returns the numeric SQLite/wire code (`0`, `1`, or `2`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Returns the canonical `snake_case` string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Instrumental => "instrumental",
            Self::Chops => "chops",
            Self::Lead => "lead",
        }
    }
}

impl TryFrom<u8> for VocalClass {
    type Error = CoreError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::from_u8(value)
    }
}

impl From<VocalClass> for u8 {
    fn from(value: VocalClass) -> Self {
        value.as_u8()
    }
}

impl fmt::Display for VocalClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VocalClass {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "instrumental" => Ok(Self::Instrumental),
            "chops" => Ok(Self::Chops),
            "lead" => Ok(Self::Lead),
            _ => Err(CoreError::InvalidMirEnum {
                kind: "VocalClass",
                value: s.to_owned(),
            }),
        }
    }
}

/// Provenance of vocal-presence detection stored in `track_mir_features.vocal_source`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalSource {
    /// Vocal detection has not run.
    #[default]
    None,
    /// Pure-Rust DSP fallback estimator (never written to hardware `PVDI` `.2EX`).
    DspFallback,
    /// Apache-2.0 `YAMNet` backbone ONNX inference.
    OnnxYamnet,
    /// MIT Singing Voice Detection CRNN ONNX inference.
    OnnxSvd,
    /// Imported directly from an existing rekordbox ANLZ `PVDI` section.
    ImportedPvdi,
}

impl VocalSource {
    /// Returns the canonical `snake_case` SQLite and JSON wire representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::DspFallback => "dsp_fallback",
            Self::OnnxYamnet => "onnx_yamnet",
            Self::OnnxSvd => "onnx_svd",
            Self::ImportedPvdi => "imported_pvdi",
        }
    }
}

impl fmt::Display for VocalSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VocalSource {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "none" => Ok(Self::None),
            "dsp_fallback" => Ok(Self::DspFallback),
            "onnx_yamnet" => Ok(Self::OnnxYamnet),
            "onnx_svd" => Ok(Self::OnnxSvd),
            "imported_pvdi" => Ok(Self::ImportedPvdi),
            _ => Err(CoreError::InvalidMirEnum {
                kind: "VocalSource",
                value: s.to_owned(),
            }),
        }
    }
}

/// Canonical structural phrase label used across `track_phrases`, planner transitions, and UI overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhraseLabel {
    /// Opening mix-in or ambient intro section.
    Intro,
    /// Steady rhythmic groove / main body section.
    Groove,
    /// Vocal-forward verse section.
    Verse,
    /// Low-sub / beatless or reduced-energy breakdown.
    Breakdown,
    /// Rising-tension buildup preceding a drop.
    Buildup,
    /// Peak-energy drop / chorus section.
    Drop,
    /// Closing mix-out or stripped-down outro section.
    Outro,
}

impl PhraseLabel {
    /// Returns the canonical `snake_case` SQLite and JSON wire representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Intro => "intro",
            Self::Groove => "groove",
            Self::Verse => "verse",
            Self::Breakdown => "breakdown",
            Self::Buildup => "buildup",
            Self::Drop => "drop",
            Self::Outro => "outro",
        }
    }
}

impl fmt::Display for PhraseLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PhraseLabel {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "intro" => Ok(Self::Intro),
            "groove" => Ok(Self::Groove),
            "verse" => Ok(Self::Verse),
            "breakdown" => Ok(Self::Breakdown),
            "buildup" => Ok(Self::Buildup),
            "drop" => Ok(Self::Drop),
            "outro" => Ok(Self::Outro),
            _ => Err(CoreError::InvalidMirEnum {
                kind: "PhraseLabel",
                value: s.to_owned(),
            }),
        }
    }
}

/// Functional DJ set role classification for a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FunctionalRole {
    /// Warm-up or set-opening track.
    Opener,
    /// Steady-groove rhythmic roller / DJ tool track.
    Roller,
    /// Transitional bridge track linking vibes, keys, or tempos.
    Bridge,
    /// High-impact peak-hour weapon.
    PeakWeapon,
    /// Energy-reset / tension-release breather track.
    Breather,
}

impl FunctionalRole {
    /// Returns the canonical `snake_case` SQLite and JSON wire representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Opener => "opener",
            Self::Roller => "roller",
            Self::Bridge => "bridge",
            Self::PeakWeapon => "peak_weapon",
            Self::Breather => "breather",
        }
    }
}

impl fmt::Display for FunctionalRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for FunctionalRole {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "opener" => Ok(Self::Opener),
            "roller" => Ok(Self::Roller),
            "bridge" => Ok(Self::Bridge),
            "peak_weapon" => Ok(Self::PeakWeapon),
            "breather" => Ok(Self::Breather),
            _ => Err(CoreError::InvalidMirEnum {
                kind: "FunctionalRole",
                value: s.to_owned(),
            }),
        }
    }
}

/// Structural window scope of a track audio embedding stored in `track_embeddings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingScope {
    /// Whole-track weighted pooled embedding.
    Track,
    /// Leading intro / mix-in window embedding.
    Intro,
    /// Main peak/groove body window embedding.
    Body,
    /// Breakdown window embedding.
    Breakdown,
    /// Trailing outro / mix-out window embedding.
    Outro,
}

impl EmbeddingScope {
    /// Returns the canonical `snake_case` SQLite and JSON wire representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Track => "track",
            Self::Intro => "intro",
            Self::Body => "body",
            Self::Breakdown => "breakdown",
            Self::Outro => "outro",
        }
    }
}

impl fmt::Display for EmbeddingScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EmbeddingScope {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "track" => Ok(Self::Track),
            "intro" => Ok(Self::Intro),
            "body" => Ok(Self::Body),
            "breakdown" => Ok(Self::Breakdown),
            "outro" => Ok(Self::Outro),
            _ => Err(CoreError::InvalidMirEnum {
                kind: "EmbeddingScope",
                value: s.to_owned(),
            }),
        }
    }
}

/// Vector quantization format stored in `track_embeddings.quant`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingQuant {
    /// IEEE-754 binary16 little-endian floats (`2` bytes/dim).
    #[serde(rename = "f16")]
    F16,
    /// Symmetric signed 8-bit quantized integers (`1` byte/dim + `norm_scale`).
    #[serde(rename = "i8")]
    I8,
    /// Full IEEE-754 binary32 little-endian floats (`4` bytes/dim).
    #[serde(rename = "f32")]
    F32,
}

impl EmbeddingQuant {
    /// Returns the canonical SQLite and JSON wire representation (`"f16"`, `"i8"`, or `"f32"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::I8 => "i8",
            Self::F32 => "f32",
        }
    }
}

impl fmt::Display for EmbeddingQuant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EmbeddingQuant {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "f16" => Ok(Self::F16),
            "i8" => Ok(Self::I8),
            "f32" => Ok(Self::F32),
            _ => Err(CoreError::InvalidMirEnum {
                kind: "EmbeddingQuant",
                value: s.to_owned(),
            }),
        }
    }
}

/// Compact 12-byte per-beat acoustic summary frame cached in `track_mir_features.beat_features_blob`.
///
/// Enables sub-millisecond zero-redecode phrase and mix-window recalculation on 1-click "Set Bar 1".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct BeatFeatureFrame {
    /// Normalized `30..120 Hz` sub-bass energy (`0..=255`).
    pub sub_bass: u8,
    /// Normalized `120..300 Hz` upper-bass energy (`0..=255`).
    pub upper_bass: u8,
    /// Normalized `300..3,500 Hz` vocal/lead mid-band energy from Pass-1 128-Mel (`0..=255`).
    pub mid_vocal: u8,
    /// Normalized `3,500..11,000 Hz` high-percussion energy (`0..=255`).
    pub high_perc: u8,
    /// Relative loudness vs. integrated LUFS mapped from `[-36.0, +6.0]` dB (`0..=255`).
    pub lufs_rel_u8: u8,
    /// Beat-aligned sub-bass transient impulse score (`0..=255`).
    pub kick_strength: u8,
    /// Mean vocal probability over the beat span (`0..=255`).
    pub vocal_prob: u8,
    /// Pitch-peak to broadband tonal ratio (`0` = atonal percussion, `255` = tonal).
    pub tonal_strength: u8,
    /// Normalized positive Mel spectral flux (`0..=255`).
    pub spectral_flux: u8,
    /// Normalized spectral centroid mapped across `[0..11 kHz]` (`0..=255`).
    pub centroid_norm: u8,
    /// Dominant pitch-class chroma bin (`0..=11`), or `255` when silent/atonal.
    pub dom_pitch_class: u8,
    /// Chroma pitch concentration (`1 - normalized entropy`, `0..=255`).
    pub chroma_conc: u8,
}

impl BeatFeatureFrame {
    /// Losslessly packs this frame into its canonical 12-byte wire layout.
    #[must_use]
    pub const fn to_bytes(&self) -> [u8; BEAT_FEATURE_BYTES_V1] {
        [
            self.sub_bass,
            self.upper_bass,
            self.mid_vocal,
            self.high_perc,
            self.lufs_rel_u8,
            self.kick_strength,
            self.vocal_prob,
            self.tonal_strength,
            self.spectral_flux,
            self.centroid_norm,
            self.dom_pitch_class,
            self.chroma_conc,
        ]
    }

    /// Losslessly unpacks a canonical 12-byte frame.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; BEAT_FEATURE_BYTES_V1]) -> Self {
        Self {
            sub_bass: bytes[0],
            upper_bass: bytes[1],
            mid_vocal: bytes[2],
            high_perc: bytes[3],
            lufs_rel_u8: bytes[4],
            kick_strength: bytes[5],
            vocal_prob: bytes[6],
            tonal_strength: bytes[7],
            spectral_flux: bytes[8],
            centroid_norm: bytes[9],
            dom_pitch_class: bytes[10],
            chroma_conc: bytes[11],
        }
    }
}

impl From<BeatFeatureFrame> for [u8; BEAT_FEATURE_BYTES_V1] {
    fn from(frame: BeatFeatureFrame) -> Self {
        frame.to_bytes()
    }
}

impl From<[u8; BEAT_FEATURE_BYTES_V1]> for BeatFeatureFrame {
    fn from(bytes: [u8; BEAT_FEATURE_BYTES_V1]) -> Self {
        Self::from_bytes(bytes)
    }
}

/// Packs a slice of [`BeatFeatureFrame`]s into the versioned `beat_features_blob` binary format:
/// `[version: u8 = 1, stride: u8 = 12, reserved: u16 = 0] + N * 12` bytes.
#[must_use]
pub fn pack_beat_features(frames: &[BeatFeatureFrame]) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        BEAT_FEATURES_HEADER_BYTES + frames.len().saturating_mul(BEAT_FEATURE_BYTES_V1),
    );
    out.push(BEAT_FEATURES_BLOB_VERSION_V1);
    out.push(12_u8);
    out.extend_from_slice(&0_u16.to_le_bytes());
    for frame in frames {
        out.extend_from_slice(&frame.to_bytes());
    }
    out
}

/// Validates a `beat_features_blob` header and frame alignment without allocating.
///
/// # Errors
/// Returns [`CoreError::InvalidBeatFeaturesBlob`] if the header is truncated, uses an unknown
/// version/stride, has non-zero reserved bytes, or has trailing bytes that are not a multiple of
/// [`BEAT_FEATURE_BYTES_V1`].
pub fn validate_beat_features_blob(blob: &[u8]) -> Result<(), CoreError> {
    if blob.len() < BEAT_FEATURES_HEADER_BYTES {
        return Err(CoreError::InvalidBeatFeaturesBlob(format!(
            "truncated header: expected at least {BEAT_FEATURES_HEADER_BYTES} bytes, got {}",
            blob.len()
        )));
    }
    let version = blob[0];
    if version != BEAT_FEATURES_BLOB_VERSION_V1 {
        return Err(CoreError::InvalidBeatFeaturesBlob(format!(
            "unsupported version {version}: expected {BEAT_FEATURES_BLOB_VERSION_V1}"
        )));
    }
    let stride = usize::from(blob[1]);
    if stride != BEAT_FEATURE_BYTES_V1 {
        return Err(CoreError::InvalidBeatFeaturesBlob(format!(
            "unsupported stride {stride}: expected {BEAT_FEATURE_BYTES_V1}"
        )));
    }
    let reserved = u16::from_le_bytes([blob[2], blob[3]]);
    if reserved != 0 {
        return Err(CoreError::InvalidBeatFeaturesBlob(format!(
            "non-zero reserved header field {reserved:#06x}"
        )));
    }
    let payload_len = blob.len() - BEAT_FEATURES_HEADER_BYTES;
    if !payload_len.is_multiple_of(BEAT_FEATURE_BYTES_V1) {
        return Err(CoreError::InvalidBeatFeaturesBlob(format!(
            "payload length {payload_len} is not a multiple of {BEAT_FEATURE_BYTES_V1}"
        )));
    }
    Ok(())
}

/// Unpacks a versioned `beat_features_blob` into [`BeatFeatureFrame`]s with header and length validation.
///
/// # Errors
/// Returns [`CoreError::InvalidBeatFeaturesBlob`] if validation fails.
pub fn unpack_beat_features(blob: &[u8]) -> Result<Vec<BeatFeatureFrame>, CoreError> {
    validate_beat_features_blob(blob)?;
    let payload = &blob[BEAT_FEATURES_HEADER_BYTES..];
    let (chunks, remainder) = payload.as_chunks::<BEAT_FEATURE_BYTES_V1>();
    if !remainder.is_empty() {
        return Err(CoreError::InvalidBeatFeaturesBlob(format!(
            "payload length {} is not a multiple of {BEAT_FEATURE_BYTES_V1}",
            payload.len()
        )));
    }
    let mut frames = Vec::with_capacity(chunks.len());
    for &chunk in chunks {
        frames.push(BeatFeatureFrame::from_bytes(chunk));
    }
    Ok(frames)
}

/// Serializes a 12-bin chroma vector into its 48-byte little-endian SQLite BLOB format.
#[must_use]
pub fn pack_chroma(chroma: &[f32; CHROMA_BINS]) -> [u8; CHROMA_BLOB_BYTES] {
    let mut out = [0_u8; CHROMA_BLOB_BYTES];
    for (i, &val) in chroma.iter().enumerate() {
        let start = i * 4;
        out[start..start + 4].copy_from_slice(&val.to_le_bytes());
    }
    out
}

/// Deserializes a 48-byte little-endian chroma BLOB into a 12-bin `f32` array.
///
/// # Errors
/// Returns [`CoreError::InvalidChromaBlob`] if `blob.len() != 48` or [`CoreError::InvalidMirRange`]
/// if any decoded float is non-finite.
pub fn unpack_chroma(blob: &[u8]) -> Result<[f32; CHROMA_BINS], CoreError> {
    if blob.len() != CHROMA_BLOB_BYTES {
        return Err(CoreError::InvalidChromaBlob {
            expected: CHROMA_BLOB_BYTES,
            actual: blob.len(),
        });
    }
    let mut out = [0.0_f32; CHROMA_BINS];
    let (chunks, _) = blob.as_chunks::<4>();
    for (dst, &src) in out.iter_mut().zip(chunks) {
        let v = f32::from_le_bytes(src);
        if !v.is_finite() {
            return Err(CoreError::InvalidMirRange {
                field: "chroma",
                detail: "contains non-finite float value".to_owned(),
            });
        }
        *dst = v;
    }
    Ok(out)
}

/// Single segmented musical phrase for a track (`track_phrases` row).
///
/// All bar and beat indices are canonical 0-indexed coordinates (UI displays `bar + 1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackPhrase {
    /// Zero-based contiguous phrase index.
    pub phrase_index: u16,
    /// Zero-based inclusive starting musical bar.
    pub start_bar: u32,
    /// Zero-based exclusive ending musical bar (`> start_bar`).
    pub end_bar: u32,
    /// Zero-based inclusive starting beat index into `BeatGrid.entries`.
    pub start_beat: u32,
    /// Zero-based exclusive ending beat index (`> start_beat`).
    pub end_beat: u32,
    /// Phrase start timestamp in milliseconds.
    pub start_ms: u32,
    /// Phrase end timestamp in milliseconds (`> start_ms`).
    pub end_ms: u32,
    /// Canonical structural phrase label.
    pub label: PhraseLabel,
    /// Pioneer ANLZ `PSSI` wire phrase kind (`>= 1`).
    pub pssi_kind: u16,
    /// Calibrated phrase energy (`1..=100`).
    pub energy: u8,
    /// Phrase loudness in hundredths of LUFS (e.g. `-850` for `-8.50` LUFS).
    pub lufs_x100: i32,
    /// Sub + upper-bass energy (`< 300 Hz`, `0..=100`).
    pub bass_energy: u8,
    /// Vocal/lead mid-band energy (`300..3,500 Hz` from 128-Mel, `0..=100`).
    pub mid_energy: u8,
    /// High-frequency/percussion energy (`3,500..11,000 Hz`, `0..=100`).
    pub high_energy: u8,
    /// Kick-drum presence score (`0..=100`).
    pub kick_presence: u8,
    /// Fraction of phrase frames with vocal presence (`0..=1000`).
    pub vocal_ratio_x1000: u16,
    /// Coarse vocal classification for this phrase.
    pub vocal_class: VocalClass,
    /// Phrase tonal-strength score (`0..=1000`).
    pub tonal_strength_x1000: u16,
    /// Optional L1-normalized 12-bin pitch-class chroma vector.
    pub chroma: Option<[f32; CHROMA_BINS]>,
    /// Whether this phrase is safe for mixing in.
    pub is_mix_in_ok: bool,
    /// Whether this phrase is safe for mixing out.
    pub is_mix_out_ok: bool,
}

impl TrackPhrase {
    /// Validates all domain and SQLite `V2` `CHECK` invariants for this phrase.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidMirRange`] if any interval or range invariant is violated.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.end_bar <= self.start_bar {
            return Err(CoreError::InvalidMirRange {
                field: "end_bar",
                detail: format!(
                    "must be > start_bar ({} <= {})",
                    self.end_bar, self.start_bar
                ),
            });
        }
        if self.end_beat <= self.start_beat {
            return Err(CoreError::InvalidMirRange {
                field: "end_beat",
                detail: format!(
                    "must be > start_beat ({} <= {})",
                    self.end_beat, self.start_beat
                ),
            });
        }
        if self.end_ms <= self.start_ms {
            return Err(CoreError::InvalidMirRange {
                field: "end_ms",
                detail: format!("must be > start_ms ({} <= {})", self.end_ms, self.start_ms),
            });
        }
        if self.pssi_kind < 1 {
            return Err(CoreError::InvalidMirRange {
                field: "pssi_kind",
                detail: "must be >= 1".to_owned(),
            });
        }
        validate_range_u8("energy", self.energy, 1, 100)?;
        validate_range_u8("bass_energy", self.bass_energy, 0, 100)?;
        validate_range_u8("mid_energy", self.mid_energy, 0, 100)?;
        validate_range_u8("high_energy", self.high_energy, 0, 100)?;
        validate_range_u8("kick_presence", self.kick_presence, 0, 100)?;
        validate_range_u16("vocal_ratio_x1000", self.vocal_ratio_x1000, 0, 1_000)?;
        validate_range_u16("tonal_strength_x1000", self.tonal_strength_x1000, 0, 1_000)?;
        validate_optional_chroma(self.chroma.as_ref())?;
        Ok(())
    }
}

/// Track-level MIR acoustic descriptors, mix-window summaries, and optional per-beat feature cache
/// mirroring SQLite `V2` `track_mir_features`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackMirFeatures {
    /// MIR algorithm/schema version (`0` = offline ANLZ bootstrap, `>= 1` = audio-pass MIR).
    pub mir_version: u16,
    /// Optional EBU R128 loudness range in hundredths of LU.
    pub lra_x100: Option<i32>,
    /// Optional key-detection confidence scaled to `0..=1000`.
    pub key_confidence_x1000: Option<u16>,
    /// Overall tonal-strength score (`0..=1000`).
    pub tonal_strength_x1000: u16,
    /// Optional track-level L1-normalized 12-bin pitch-class chroma vector.
    pub chroma: Option<[f32; CHROMA_BINS]>,
    /// Calibrated overall energy (`1..=100`).
    pub energy_overall: u8,
    /// Calibrated peak energy (`1..=100`).
    pub energy_peak: u8,
    /// Active-track bass density (`30..300 Hz`, `0..=100`).
    pub bass_density: u8,
    /// Active-track vocal/lead mid-band density (`300..3,500 Hz` from 128-Mel, `0..=100`).
    pub mid_density: u8,
    /// Beat-aligned kick-drum strength (`0..=100`).
    pub kick_strength: u8,
    /// Offbeat vs. on-beat bass energy ratio (`0..=100`).
    pub offbeat_bass_ratio: u8,
    /// High-frequency percussion brightness (`0..=100`).
    pub perc_brightness: u8,
    /// Swing ratio scaled by 1000 (`400..=750`, where `500` is straight).
    pub groove_swing_x1000: u16,
    /// Loudness drop from peak drop to deepest breakdown in hundredths of dB (`>= 0`).
    pub breakdown_depth_db_x100: i32,
    /// Fraction of track frames containing vocals (`0..=1000`).
    pub vocal_ratio_x1000: u16,
    /// Coarse track-level vocal classification.
    pub vocal_class: VocalClass,
    /// Provenance of the vocal classification.
    pub vocal_source: VocalSource,
    /// Zero-based starting bar of the recommended mix-in window.
    pub intro_mix_start_bar: u32,
    /// Length in bars of the recommended mix-in window.
    pub intro_mix_bars: u16,
    /// Whether the intro mix-in window is percussion-only / atonal (safe for cross-key blends).
    pub intro_atonal: bool,
    /// Zero-based starting bar of the recommended mix-out window.
    pub outro_mix_start_bar: u32,
    /// Length in bars of the recommended mix-out window.
    pub outro_mix_bars: u16,
    /// Whether the outro mix-out window is percussion-only / atonal (safe for cross-key blends).
    pub outro_atonal: bool,
    /// Phrase segmentation & downbeat confidence (`0..=1000`).
    pub phrase_confidence_x1000: u16,
    /// Whether the user has explicitly confirmed/anchored Bar 1.
    pub bar_one_verified: bool,
    /// Identifier of the `PhraseSegmenter` implementation that generated the phrases.
    pub segmenter_id: String,
    /// Optional DJ set functional role classification.
    pub functional_role: Option<FunctionalRole>,
    /// Optional primary subgenre label.
    pub subgenre_primary: Option<String>,
    /// Canonical JSON object string of secondary tags (default `"{}"`).
    pub tags_json: String,
    /// Optional versioned packed [`BeatFeatureFrame`] BLOB for zero-redecode "Set Bar 1".
    pub beat_features_blob: Option<Vec<u8>>,
}

impl Default for TrackMirFeatures {
    fn default() -> Self {
        Self {
            mir_version: CURRENT_MIR_VERSION,
            lra_x100: None,
            key_confidence_x1000: None,
            tonal_strength_x1000: 500,
            chroma: None,
            energy_overall: 50,
            energy_peak: 50,
            bass_density: 0,
            mid_density: 0,
            kick_strength: 0,
            offbeat_bass_ratio: 0,
            perc_brightness: 0,
            groove_swing_x1000: 500,
            breakdown_depth_db_x100: 0,
            vocal_ratio_x1000: 0,
            vocal_class: VocalClass::Instrumental,
            vocal_source: VocalSource::None,
            intro_mix_start_bar: 0,
            intro_mix_bars: 0,
            intro_atonal: false,
            outro_mix_start_bar: 0,
            outro_mix_bars: 0,
            outro_atonal: false,
            phrase_confidence_x1000: 0,
            bar_one_verified: false,
            segmenter_id: String::new(),
            functional_role: None,
            subgenre_primary: None,
            tags_json: "{}".to_owned(),
            beat_features_blob: None,
        }
    }
}

impl TrackMirFeatures {
    /// Validates all domain and SQLite `V2` `CHECK` invariants for these MIR features.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidMirRange`] or [`CoreError::InvalidBeatFeaturesBlob`] on invalid
    /// field bounds or corrupt packed beat features.
    pub fn validate(&self) -> Result<(), CoreError> {
        if let Some(kc) = self.key_confidence_x1000 {
            validate_range_u16("key_confidence_x1000", kc, 0, 1_000)?;
        }
        validate_range_u16("tonal_strength_x1000", self.tonal_strength_x1000, 0, 1_000)?;
        validate_optional_chroma(self.chroma.as_ref())?;
        validate_range_u8("energy_overall", self.energy_overall, 1, 100)?;
        validate_range_u8("energy_peak", self.energy_peak, 1, 100)?;
        validate_range_u8("bass_density", self.bass_density, 0, 100)?;
        validate_range_u8("mid_density", self.mid_density, 0, 100)?;
        validate_range_u8("kick_strength", self.kick_strength, 0, 100)?;
        validate_range_u8("offbeat_bass_ratio", self.offbeat_bass_ratio, 0, 100)?;
        validate_range_u8("perc_brightness", self.perc_brightness, 0, 100)?;
        validate_range_u16("groove_swing_x1000", self.groove_swing_x1000, 400, 750)?;
        if self.breakdown_depth_db_x100 < 0 {
            return Err(CoreError::InvalidMirRange {
                field: "breakdown_depth_db_x100",
                detail: format!("must be >= 0, got {}", self.breakdown_depth_db_x100),
            });
        }
        validate_range_u16("vocal_ratio_x1000", self.vocal_ratio_x1000, 0, 1_000)?;
        validate_range_u16(
            "phrase_confidence_x1000",
            self.phrase_confidence_x1000,
            0,
            1_000,
        )?;
        if let Some(blob) = &self.beat_features_blob {
            validate_beat_features_blob(blob)?;
        }
        Ok(())
    }
}

/// Phrase-derived summary subset of [`TrackMirFeatures`] patched atomically on 1-click "Set Bar 1".
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MirPhraseSummaryPatch {
    /// Updated 0-based starting bar of the mix-in window.
    pub intro_mix_start_bar: u32,
    /// Updated mix-in window length in bars.
    pub intro_mix_bars: u16,
    /// Updated atonal flag for the intro mix-in window.
    pub intro_atonal: bool,
    /// Updated 0-based starting bar of the mix-out window.
    pub outro_mix_start_bar: u32,
    /// Updated mix-out window length in bars.
    pub outro_mix_bars: u16,
    /// Updated atonal flag for the outro mix-out window.
    pub outro_atonal: bool,
    /// Updated breakdown depth in hundredths of dB (`>= 0`).
    pub breakdown_depth_db_x100: i32,
    /// Updated phrase confidence (`0..=1000`).
    pub phrase_confidence_x1000: u16,
    /// Whether Bar 1 is now verified by the user.
    pub bar_one_verified: bool,
    /// Identifier of the segmenter that produced the patched summary.
    pub segmenter_id: String,
}

impl MirPhraseSummaryPatch {
    /// Validates range invariants on this patch.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidMirRange`] if `breakdown_depth_db_x100 < 0` or
    /// `phrase_confidence_x1000 > 1000`.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.breakdown_depth_db_x100 < 0 {
            return Err(CoreError::InvalidMirRange {
                field: "breakdown_depth_db_x100",
                detail: format!("must be >= 0, got {}", self.breakdown_depth_db_x100),
            });
        }
        validate_range_u16(
            "phrase_confidence_x1000",
            self.phrase_confidence_x1000,
            0,
            1_000,
        )?;
        Ok(())
    }

    /// Applies all phrase-derived summary fields from this patch onto `target`.
    pub fn apply_to(&self, target: &mut TrackMirFeatures) {
        target.intro_mix_start_bar = self.intro_mix_start_bar;
        target.intro_mix_bars = self.intro_mix_bars;
        target.intro_atonal = self.intro_atonal;
        target.outro_mix_start_bar = self.outro_mix_start_bar;
        target.outro_mix_bars = self.outro_mix_bars;
        target.outro_atonal = self.outro_atonal;
        target.breakdown_depth_db_x100 = self.breakdown_depth_db_x100;
        target.phrase_confidence_x1000 = self.phrase_confidence_x1000;
        target.bar_one_verified = self.bar_one_verified;
        target.segmenter_id.clone_from(&self.segmenter_id);
    }
}

fn validate_range_u8(field: &'static str, value: u8, min: u8, max: u8) -> Result<(), CoreError> {
    if value < min || value > max {
        return Err(CoreError::InvalidMirRange {
            field,
            detail: format!("expected {min}..={max}, got {value}"),
        });
    }
    Ok(())
}

fn validate_range_u16(
    field: &'static str,
    value: u16,
    min: u16,
    max: u16,
) -> Result<(), CoreError> {
    if value < min || value > max {
        return Err(CoreError::InvalidMirRange {
            field,
            detail: format!("expected {min}..={max}, got {value}"),
        });
    }
    Ok(())
}

fn validate_optional_chroma(chroma: Option<&[f32; CHROMA_BINS]>) -> Result<(), CoreError> {
    if let Some(bins) = chroma
        && !bins.iter().all(|v| v.is_finite())
    {
        return Err(CoreError::InvalidMirRange {
            field: "chroma",
            detail: "contains non-finite float value".to_owned(),
        });
    }
    Ok(())
}
