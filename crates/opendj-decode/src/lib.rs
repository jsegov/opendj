//! Audio-only `FFmpeg` decoding behind the format-agnostic [`AudioDecoder`] trait.
//!
//! Per ADR 0002 & ADR 0004:
//! - Emits L1D-resident planar `f32` stereo chunks ([`DECODED_CHUNK_FRAMES`] = `4,096` frames =
//!   32 KB stereo) into caller-owned [`DecodedChunk`] buffers with zero per-chunk heap allocations.
//! - Accumulates inline single-pass telemetry ([`InlineSeekIndex`]: `xxHash64` audio digest,
//!   MP3 `PVBR` byte offsets, and FLAC `PVB2` seek points) without re-opening or re-decoding.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use opendj_core::{AudioHash, FlacSeekPoint, PVBR_ENTRY_COUNT, SeekTable, TrackFileFormat};
use thiserror::Error;
use xxhash_rust::xxh64::Xxh64;

#[cfg(feature = "ffmpeg")]
pub mod ffmpeg;

#[cfg(feature = "ffmpeg")]
pub use ffmpeg::{FfmpegDecoder, decode_all_stereo_f32};

/// Default planar `f32` frame count per decoded chunk (4,096 stereo frames = 32 KB, L1D-resident).
pub const DECODED_CHUNK_FRAMES: usize = 4_096;

/// Maximum number of sampled entries emitted for a `PVB2` FLAC seek table (matching rekordbox).
pub const PVB2_MAX_SAMPLED_ENTRIES: usize = 400;

/// Number of interval offset entries in a `PVBR` MP3 VBR seek table (followed by total byte size at `[400]`).
pub const PVBR_INTERVAL_COUNT: usize = PVBR_ENTRY_COUNT - 1;

/// Convenience result alias for audio decoding operations.
pub type Result<T> = std::result::Result<T, DecodeError>;

/// Errors returned while opening, probing, decoding, or seeking an audio stream.
#[derive(Debug, Error)]
pub enum DecodeError {
    /// Underlying filesystem or stream I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Audio container or codec is unsupported.
    #[error("unsupported audio format: {0}")]
    UnsupportedFormat(String),

    /// Failed to open or probe an input audio file.
    #[error("failed to open '{path}': {detail}")]
    OpenFailed {
        /// Target file path.
        path: PathBuf,
        /// Backend diagnostic message.
        detail: String,
    },

    /// Decoder backend error encountered during packet demuxing, decoding, or resampling.
    #[error("decoder backend error: {0}")]
    Backend(String),

    /// Seeking to a target decoded frame failed.
    #[error("seek to frame {target_frame} failed: {detail}")]
    SeekFailed {
        /// Requested zero-based output frame index.
        target_frame: u64,
        /// Backend diagnostic message.
        detail: String,
    },

    /// Invalid caller argument or internal decoder state.
    #[error("invalid decoder state: {0}")]
    InvalidState(&'static str),
}

/// Configuration options controlling resampling and single-pass inline telemetry capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Optional target output sample rate in Hz (e.g. `Some(44_100)` for analyzer parity,
    /// `None` for native playback sample rate).
    pub target_sample_rate: Option<u32>,
    /// Whether to compute inline `xxHash64` over source file bytes during the single decode pass.
    pub compute_hash: bool,
    /// Whether to capture inline `PVBR` (MP3) / `PVB2` (FLAC) seek tables during decoding.
    pub capture_seek_index: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            target_sample_rate: None,
            compute_hash: true,
            capture_seek_index: true,
        }
    }
}

/// Embedded artwork bytes extracted from audio container tags (ID3 `APIC`, FLAC `PICTURE`, MP4 `covr`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddedArtwork {
    /// MIME type if available (e.g. `"image/jpeg"`, `"image/png"`).
    pub mime_type: String,
    /// Raw encoded image payload bytes.
    pub data: Vec<u8>,
}

/// Container metadata tags probed in the same pass as opening the audio stream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamTags {
    /// Track title.
    pub title: Option<String>,
    /// Primary artist.
    pub artist: Option<String>,
    /// Album title.
    pub album: Option<String>,
    /// Album artist credit.
    pub album_artist: Option<String>,
    /// Remixer credit.
    pub remixer: Option<String>,
    /// Composer credit.
    pub composer: Option<String>,
    /// Genre tag.
    pub genre: Option<String>,
    /// Record label / publisher tag.
    pub label: Option<String>,
    /// Comment tag.
    pub comment: Option<String>,
    /// ISRC tag (ASCII).
    pub isrc: Option<String>,
    /// Track number within album.
    pub track_number: Option<u16>,
    /// Disc number.
    pub disc_number: Option<u16>,
    /// Release year.
    pub year: Option<u16>,
    /// Tagged tempo as `BPM * 100`.
    pub bpm_x100: Option<u16>,
    /// Tagged musical key string (e.g. `"8A"`, `"Am"`).
    pub initial_key: Option<String>,
    /// Optional embedded cover art.
    pub artwork: Option<EmbeddedArtwork>,
}

/// Static stream properties probed upon opening an audio file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamMetadata {
    /// Detected audio container/codec format.
    pub format: TrackFileFormat,
    /// Native output sample rate in Hz (e.g. `44_100`, `48_000`, `96_000`).
    pub sample_rate_hz: u32,
    /// Source channel count (mono inputs are upmixed to stereo planes on output).
    pub channels: u8,
    /// Optional bit depth per sample (`16`, `24`, `32`) for lossless formats.
    pub sample_depth: Option<u16>,
    /// Optional nominal bitrate in kbps.
    pub bitrate_kbps: Option<u32>,
    /// Estimated or exact duration in milliseconds.
    pub duration_ms: Option<u32>,
    /// Estimated or exact total decoded output frames.
    pub total_frames: Option<u64>,
    /// Source file size in bytes (`0` for synthetic/in-memory streams).
    pub file_size_bytes: u64,
    /// Gapless priming samples trimmed at stream start (LAME/Xing or `iTunSMPB`).
    pub encoder_delay_frames: u32,
    /// Trailing gapless padding samples trimmed at stream end.
    pub encoder_padding_frames: u32,
    /// Embedded container metadata tags.
    pub tags: StreamTags,
}

/// Reusable planar stereo `f32` audio buffer (`4,096` frames by default, 32 KB L1D-resident).
///
/// Downstream DSP and playback loops should allocate one [`DecodedChunk`] per worker thread and
/// reuse it across calls to [`AudioDecoder::read_chunk`].
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedChunk {
    /// Left channel samples (`len == frames`, `capacity >= max_frames`).
    pub left: Vec<f32>,
    /// Right channel samples (`len == frames`, `capacity >= max_frames`).
    pub right: Vec<f32>,
    /// Maximum frames per read cycle.
    max_frames: usize,
    /// Zero-based output frame index of `left[0]` / `right[0]`.
    pub start_frame: u64,
    /// Sample rate in Hz for the samples currently held in this chunk.
    pub sample_rate_hz: u32,
}

impl DecodedChunk {
    /// Creates a pre-allocated stereo planar chunk capable of holding `max_frames` frames.
    #[must_use]
    pub fn with_capacity(max_frames: usize) -> Self {
        let cap = max_frames.max(1);
        Self {
            left: Vec::with_capacity(cap),
            right: Vec::with_capacity(cap),
            max_frames: cap,
            start_frame: 0,
            sample_rate_hz: 0,
        }
    }

    /// Creates a pre-allocated chunk sized to [`DECODED_CHUNK_FRAMES`] (`4,096` frames).
    #[must_use]
    pub fn new_default() -> Self {
        Self::with_capacity(DECODED_CHUNK_FRAMES)
    }

    /// Maximum number of stereo frames this chunk buffer accepts per [`AudioDecoder::read_chunk`].
    #[must_use]
    pub const fn max_frames(&self) -> usize {
        self.max_frames
    }

    /// Number of valid decoded stereo frames currently held in this chunk.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.left.len().min(self.right.len())
    }

    /// Returns `true` if this chunk currently holds zero frames.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames() == 0
    }

    /// Clears sample data while retaining pre-allocated channel capacities.
    pub fn clear(&mut self) {
        self.left.clear();
        self.right.clear();
    }

    /// Returns `(left, right)` slices of equal length `self.frames()`.
    #[must_use]
    pub fn stereo_planes(&self) -> (&[f32], &[f32]) {
        let n = self.frames();
        (&self.left[..n], &self.right[..n])
    }

    /// Writes the mono sum `0.5 * (L + R)` into `out` (resizing `out` to `self.frames()`).
    pub fn copy_mono_mix(&self, out: &mut Vec<f32>) {
        let (l, r) = self.stereo_planes();
        out.clear();
        out.reserve(l.len());
        for (&ls, &rs) in l.iter().zip(r.iter()) {
            out.push(f32::midpoint(ls, rs));
        }
    }
}

impl Default for DecodedChunk {
    fn default() -> Self {
        Self::new_default()
    }
}

/// Full-track planar `f32` stereo PCM buffer decoded in a single pass (used by the Phase 4 RAM deck
/// PCM cache and whole-track utilities).
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedTrackPcm {
    /// Probed stream metadata (with `sample_rate_hz` reflecting effective output sample rate).
    pub metadata: StreamMetadata,
    /// Inline single-pass telemetry (`PVBR`/`PVB2` seek table, `xxHash64`, frame/byte totals).
    pub seek_index: InlineSeekIndex,
    /// Left channel samples (`left.len() == right.len()`).
    pub left: Vec<f32>,
    /// Right channel samples (`left.len() == right.len()`).
    pub right: Vec<f32>,
}

impl DecodedTrackPcm {
    /// Returns the total decoded stereo frame count.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.left.len().min(self.right.len())
    }

    /// Returns the effective output sample rate in Hz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.metadata.sample_rate_hz
    }
}

/// Inline single-pass telemetry accumulated during sequential audio decoding.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InlineSeekIndex {
    /// Finalized ANLZ seek table (`Some(SeekTable::Mp3Vbr(..))` for `PVBR`, `Some(SeekTable::Flac(..))` for `PVB2`, or `None`).
    pub seek_table: Option<SeekTable>,
    /// Inline `xxHash64` digest computed over raw compressed source bytes during decode.
    pub audio_hash: Option<AudioHash>,
    /// Total decoded output frames emitted so far.
    pub total_decoded_frames: u64,
    /// Total raw compressed source bytes read from the stream.
    pub total_bytes_read: u64,
    /// Raw FLAC frame seek points collected during demuxing (if FLAC).
    pub flac_seek_points: Vec<FlacSeekPoint>,
}

/// Format-agnostic streaming audio decoder contract shared by `opendj-decode`, `opendj-analyzer`,
/// and `opendj-audio`.
pub trait AudioDecoder: Send {
    /// Returns static stream properties and embedded tags probed at open time.
    fn metadata(&self) -> &StreamMetadata;

    /// Decodes up to `chunk.max_frames()` planar `f32` stereo frames into `chunk`.
    ///
    /// Returns `Ok(0)` at clean end-of-stream. Implementations MUST reuse `chunk`'s existing
    /// channel allocations to keep the hot loop allocation-free.
    ///
    /// # Errors
    /// Returns [`DecodeError`] on stream I/O or codec failure.
    fn read_chunk(&mut self, chunk: &mut DecodedChunk) -> Result<usize>;

    /// Seeks to `target_frame` (zero-based decoded output frame index) and returns the actual
    /// landed frame position.
    ///
    /// # Errors
    /// Returns [`DecodeError::SeekFailed`] if the stream cannot seek to `target_frame`.
    fn seek_frame(&mut self, target_frame: u64) -> Result<u64>;

    /// Returns single-pass inline telemetry (`PVBR`/`PVB2` seek table and `xxHash64` digest)
    /// captured while reading the stream.
    fn inline_seek_index(&self) -> InlineSeekIndex;
}

/// Decodes an entire [`AudioDecoder`] stream from its current position to EOF into a planar stereo
/// `f32` [`DecodedTrackPcm`] buffer using a single reusable [`DecodedChunk`].
///
/// # Errors
/// Returns [`DecodeError`] if decoding any chunk fails.
pub fn decode_all_from_decoder(decoder: &mut dyn AudioDecoder) -> Result<DecodedTrackPcm> {
    let initial_meta = decoder.metadata().clone();
    let reserve_frames = initial_meta
        .total_frames
        .and_then(|f| usize::try_from(f).ok())
        .map_or(0, |f| f.min(64 * 1024 * 1024));

    let mut left = Vec::with_capacity(reserve_frames);
    let mut right = Vec::with_capacity(reserve_frames);
    let mut chunk = DecodedChunk::new_default();

    loop {
        let n = decoder.read_chunk(&mut chunk)?;
        if n == 0 {
            break;
        }
        let (l, r) = chunk.stereo_planes();
        left.extend_from_slice(l);
        right.extend_from_slice(r);
    }

    let metadata = decoder.metadata().clone();
    let seek_index = decoder.inline_seek_index();
    Ok(DecodedTrackPcm {
        metadata,
        seek_index,
        left,
        right,
    })
}

/// Computes an `xxHash64` [`AudioHash`] over a raw byte slice (seed `0`).
#[must_use]
pub fn compute_xxhash64(bytes: &[u8]) -> AudioHash {
    let mut hasher = Xxh64::new(0);
    hasher.update(bytes);
    AudioHash::new(hasher.digest())
}

/// Streams a file in 256 KB blocks and computes its `xxHash64` [`AudioHash`] (seed `0`).
///
/// # Errors
/// Returns [`DecodeError::Io`] if opening or reading `path` fails.
pub fn compute_file_xxhash64(path: impl AsRef<Path>) -> Result<AudioHash> {
    let mut file = File::open(path)?;
    let mut hasher = Xxh64::new(0);
    let mut buf = vec![0_u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(AudioHash::new(hasher.digest()))
}

/// Pure, safe inline seek-table builders and container metadata tag parsers shared across backends.
#[cfg_attr(not(feature = "ffmpeg"), allow(dead_code))]
pub(crate) mod telemetry {
    use opendj_core::{FlacSeekPoint, PVBR_ENTRY_COUNT, SeekTable};

    use crate::{PVB2_MAX_SAMPLED_ENTRIES, PVBR_INTERVAL_COUNT, StreamTags};

    /// Single MP3 demuxed packet record used to synthesize a 401-entry ANLZ `PVBR` table.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct Mp3PacketOffset {
        /// Cumulative sample index at packet start (in source stream samples).
        pub start_sample: u64,
        /// Duration of this packet in source stream samples.
        pub duration_samples: u64,
        /// Byte offset of the packet from the start of the file (`AVPacket.pos`).
        pub byte_offset: u64,
    }

    /// Synthesizes a 401-entry ANLZ `PVBR` seek table (`[0..400]` monotonically non-decreasing byte
    /// offsets at 1/400th track intervals + `[400]` total MP3 file byte size).
    #[must_use]
    pub(crate) fn build_mp3_pvbr(
        packets: &[Mp3PacketOffset],
        file_size_bytes: u64,
    ) -> Option<SeekTable> {
        if packets.is_empty() {
            return None;
        }

        let total_samples: u64 = packets
            .last()
            .map_or(0, |p| p.start_sample.saturating_add(p.duration_samples));

        let mut entries = Vec::with_capacity(PVBR_ENTRY_COUNT);
        let mut cursor = 0_usize;
        let mut prev_offset = 0_u64;

        for i in 0..PVBR_INTERVAL_COUNT {
            let byte_offset = if total_samples > 0 {
                let target_u128 = (u128::try_from(i).unwrap_or(0) * u128::from(total_samples))
                    / u128::try_from(PVBR_INTERVAL_COUNT).unwrap_or(400);
                let target = u64::try_from(target_u128).unwrap_or(u64::MAX);
                while cursor + 1 < packets.len() && packets[cursor + 1].start_sample <= target {
                    cursor += 1;
                }
                packets[cursor].byte_offset
            } else {
                let idx = (i.saturating_mul(packets.len())) / PVBR_INTERVAL_COUNT;
                packets[idx.min(packets.len() - 1)].byte_offset
            };

            let mono_offset = byte_offset.max(prev_offset);
            prev_offset = mono_offset;
            entries.push(u32::try_from(mono_offset).unwrap_or(u32::MAX));
        }

        let final_size = file_size_bytes.max(prev_offset);
        entries.push(u32::try_from(final_size).unwrap_or(u32::MAX));
        Some(SeekTable::Mp3Vbr(entries))
    }

    /// Synthesizes an ANLZ `PVB2` FLAC seek table from demuxed frame seek points, capping to
    /// [`PVB2_MAX_SAMPLED_ENTRIES`] evenly-spaced points when a stream has more than 400 frames.
    #[must_use]
    pub(crate) fn build_flac_pvb2(raw_points: &[FlacSeekPoint]) -> Option<SeekTable> {
        if raw_points.is_empty() {
            return None;
        }
        if raw_points.len() <= PVB2_MAX_SAMPLED_ENTRIES {
            return Some(SeekTable::Flac(raw_points.to_vec()));
        }

        let mut sampled = Vec::with_capacity(PVB2_MAX_SAMPLED_ENTRIES);
        let mut last_idx = usize::MAX;
        for i in 0..PVB2_MAX_SAMPLED_ENTRIES {
            let idx = (i.saturating_mul(raw_points.len())) / PVB2_MAX_SAMPLED_ENTRIES;
            let clamped = idx.min(raw_points.len() - 1);
            if clamped != last_idx {
                sampled.push(raw_points[clamped]);
                last_idx = clamped;
            }
        }
        Some(SeekTable::Flac(sampled))
    }

    /// Parses `"3"` or `"3/12"` track/disc number strings into `Some(3)`.
    #[must_use]
    pub(crate) fn parse_track_or_disc(raw: &str) -> Option<u16> {
        let head = raw.split('/').next()?.trim();
        let val = head.parse::<u16>().ok()?;
        (val > 0).then_some(val)
    }

    /// Parses `"2024"` or `"2024-05-12"` date/year tags into `Some(2024)`.
    #[must_use]
    pub(crate) fn parse_year(raw: &str) -> Option<u16> {
        let trimmed = raw.trim();
        let bytes = trimmed.as_bytes();
        if bytes.len() < 4 || !bytes[..4].iter().all(u8::is_ascii_digit) {
            return None;
        }
        let year = trimmed.get(..4)?.parse::<u16>().ok()?;
        (1000..=9999).contains(&year).then_some(year)
    }

    /// Parses BPM tag values (e.g. `"128"`, `"128.5"`, `"128,25"`) into `BPM * 100`.
    #[must_use]
    pub(crate) fn parse_bpm_x100(raw: &str) -> Option<u16> {
        let cleaned = raw.trim().replace(',', ".");
        let bpm = cleaned.parse::<f64>().ok()?;
        if !bpm.is_finite() || bpm <= 0.0 || bpm > 655.35 {
            return None;
        }
        let scaled = (bpm * 100.0).round();
        if !(1.0..=f64::from(u16::MAX)).contains(&scaled) {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let rounded = scaled as u16;
        (rounded > 0).then_some(rounded)
    }

    /// Parses Apple `iTunSMPB` gapless metadata tag into `(encoder_delay, encoder_padding)`.
    ///
    /// Format: `" 00000000 <delay_hex> <padding_hex> <sample_count_hex> ..."`.
    #[must_use]
    pub(crate) fn parse_itunsmpb(raw: &str) -> Option<(u32, u32)> {
        let mut tokens = raw.split_ascii_whitespace();
        let _header = tokens.next()?;
        let delay_hex = tokens.next()?;
        let padding_hex = tokens.next()?;
        let delay = u32::from_str_radix(delay_hex, 16).ok()?;
        let padding = u32::from_str_radix(padding_hex, 16).ok()?;
        Some((delay, padding))
    }

    /// Applies a single `(key, value)` container/stream metadata tag into [`StreamTags`], also
    /// returning optional `(delay, padding)` if an `iTunSMPB` tag is encountered.
    #[cfg_attr(not(feature = "ffmpeg"), allow(dead_code))]
    pub(crate) fn apply_tag(tags: &mut StreamTags, key: &str, value: &str) -> Option<(u32, u32)> {
        let val = value.trim();
        if val.is_empty() {
            return None;
        }
        let k = key.trim().to_ascii_lowercase();
        match k.as_str() {
            "title" | "tit2" => set_if_empty(&mut tags.title, val),
            "artist" | "tpe1" => set_if_empty(&mut tags.artist, val),
            "album" | "talb" => set_if_empty(&mut tags.album, val),
            "album_artist" | "albumartist" | "tpe2" | "aart" => {
                set_if_empty(&mut tags.album_artist, val);
            }
            "remixer" | "tpe4" | "mixartist" => set_if_empty(&mut tags.remixer, val),
            "composer" | "tcom" | "wrt" => set_if_empty(&mut tags.composer, val),
            "genre" | "tcon" => set_if_empty(&mut tags.genre, val),
            "publisher" | "label" | "tpub" | "organization" => set_if_empty(&mut tags.label, val),
            "comment" | "comm" | "description" => set_if_empty(&mut tags.comment, val),
            "isrc" | "tsrc" => set_if_empty(&mut tags.isrc, val),
            "track" | "tracknumber" | "trck" => {
                if tags.track_number.is_none() {
                    tags.track_number = parse_track_or_disc(val);
                }
            }
            "disc" | "discnumber" | "tpos" => {
                if tags.disc_number.is_none() {
                    tags.disc_number = parse_track_or_disc(val);
                }
            }
            "date" | "year" | "tyer" | "tdrc" => {
                if tags.year.is_none() {
                    tags.year = parse_year(val);
                }
            }
            "bpm" | "tbpm" | "tmpo" => {
                if tags.bpm_x100.is_none() {
                    tags.bpm_x100 = parse_bpm_x100(val);
                }
            }
            "initial_key" | "initialkey" | "tkey" | "key" => {
                set_if_empty(&mut tags.initial_key, val);
            }
            "itunsmpb" => {
                return parse_itunsmpb(val);
            }
            other if other.starts_with("comment-") => set_if_empty(&mut tags.comment, val),
            _ => {}
        }
        None
    }

    fn set_if_empty(slot: &mut Option<String>, val: &str) {
        if slot.is_none() {
            *slot = Some(val.to_owned());
        }
    }
}

/// Deterministic in-memory planar `f32` stereo [`AudioDecoder`] for unit testing and synthetic
/// DSP/analysis fixtures without disk I/O.
#[derive(Debug, Clone)]
pub struct MemoryPcmDecoder {
    metadata: StreamMetadata,
    left: Vec<f32>,
    right: Vec<f32>,
    cursor: usize,
    audio_hash: AudioHash,
}

impl MemoryPcmDecoder {
    /// Constructs an in-memory stereo decoder from equal-length planar `f32` slices.
    ///
    /// # Errors
    /// Returns [`DecodeError::InvalidState`] if `sample_rate_hz == 0` or channel lengths differ.
    pub fn new(sample_rate_hz: u32, left: Vec<f32>, right: Vec<f32>) -> Result<Self> {
        if sample_rate_hz == 0 {
            return Err(DecodeError::InvalidState("sample_rate_hz must be non-zero"));
        }
        if left.len() != right.len() {
            return Err(DecodeError::InvalidState(
                "left and right channel buffers must have equal frame length",
            ));
        }

        let frames = left.len() as u64;
        let duration_ms = u32::try_from(
            frames
                .saturating_mul(1_000)
                .checked_div(u64::from(sample_rate_hz))
                .unwrap_or(0),
        )
        .ok();
        let mut hasher = Xxh64::new(0);
        for &s in &left {
            hasher.update(&s.to_le_bytes());
        }
        for &s in &right {
            hasher.update(&s.to_le_bytes());
        }
        let audio_hash = AudioHash::new(hasher.digest());

        let metadata = StreamMetadata {
            format: TrackFileFormat::Wav,
            sample_rate_hz,
            channels: 2,
            sample_depth: Some(32),
            bitrate_kbps: None,
            duration_ms,
            total_frames: Some(frames),
            file_size_bytes: frames.saturating_mul(8),
            encoder_delay_frames: 0,
            encoder_padding_frames: 0,
            tags: StreamTags::default(),
        };

        tracing::trace!(sample_rate_hz, frames, "initialized MemoryPcmDecoder");
        Ok(Self {
            metadata,
            left,
            right,
            cursor: 0,
            audio_hash,
        })
    }
}

impl AudioDecoder for MemoryPcmDecoder {
    fn metadata(&self) -> &StreamMetadata {
        &self.metadata
    }

    fn read_chunk(&mut self, chunk: &mut DecodedChunk) -> Result<usize> {
        chunk.clear();
        chunk.start_frame = self.cursor as u64;
        chunk.sample_rate_hz = self.metadata.sample_rate_hz;

        let remaining = self.left.len().saturating_sub(self.cursor);
        let to_read = remaining.min(chunk.max_frames());
        if to_read == 0 {
            return Ok(0);
        }

        let end = self.cursor + to_read;
        chunk.left.extend_from_slice(&self.left[self.cursor..end]);
        chunk.right.extend_from_slice(&self.right[self.cursor..end]);
        self.cursor = end;
        Ok(to_read)
    }

    fn seek_frame(&mut self, target_frame: u64) -> Result<u64> {
        let clamped = usize::try_from(target_frame)
            .unwrap_or(self.left.len())
            .min(self.left.len());
        self.cursor = clamped;
        Ok(clamped as u64)
    }

    fn inline_seek_index(&self) -> InlineSeekIndex {
        InlineSeekIndex {
            seek_table: None,
            audio_hash: Some(self.audio_hash),
            total_decoded_frames: self.cursor as u64,
            total_bytes_read: (self.cursor as u64).saturating_mul(8),
            flac_seek_points: Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_pcm_decoder_streams_4096_frame_chunks_and_seeks() {
        let total = DECODED_CHUNK_FRAMES * 2 + 123;
        let left: Vec<f32> = (0..total)
            .map(|i| f32::from(u16::try_from(i % 100).unwrap_or(0)) * 0.01)
            .collect();
        let right = left.clone();

        let decoder = MemoryPcmDecoder::new(44_100, left, right);
        assert!(decoder.is_ok());
        if let Ok(mut dec) = decoder {
            let mut chunk = DecodedChunk::new_default();
            let mut read_total = 0_usize;
            while let Ok(n) = dec.read_chunk(&mut chunk) {
                if n == 0 {
                    break;
                }
                assert_eq!(chunk.frames(), n);
                assert_eq!(chunk.sample_rate_hz, 44_100);
                read_total += n;
            }
            assert_eq!(read_total, total);
            assert_eq!(dec.inline_seek_index().total_decoded_frames, total as u64);

            assert_eq!(dec.seek_frame(1_000).ok(), Some(1_000));
            assert_eq!(dec.read_chunk(&mut chunk).ok(), Some(DECODED_CHUNK_FRAMES));
            assert_eq!(chunk.start_frame, 1_000);

            assert_eq!(dec.seek_frame(0).ok(), Some(0));
            let all = decode_all_from_decoder(&mut dec);
            assert!(all.is_ok());
            if let Ok(pcm) = all {
                assert_eq!(pcm.frames(), total);
                assert_eq!(pcm.sample_rate_hz(), 44_100);
            }
        }

        // Validation errors and copy_mono_mix
        assert!(matches!(
            MemoryPcmDecoder::new(0, vec![0.0], vec![0.0]),
            Err(DecodeError::InvalidState(_))
        ));
        assert!(matches!(
            MemoryPcmDecoder::new(44_100, vec![0.0, 1.0], vec![0.0]),
            Err(DecodeError::InvalidState(_))
        ));
        let mut mono_chunk = DecodedChunk::with_capacity(4);
        mono_chunk.left.extend_from_slice(&[0.2, 0.4, -0.6]);
        mono_chunk.right.extend_from_slice(&[0.6, 0.8, 0.2]);
        let mut mono = Vec::new();
        mono_chunk.copy_mono_mix(&mut mono);
        assert_eq!(mono.len(), 3);
        assert!((mono[0] - 0.4).abs() < 1e-6);
        assert!((mono[1] - 0.6).abs() < 1e-6);
        assert!((mono[2] - (-0.2)).abs() < 1e-6);
    }

    #[test]
    fn xxhash64_slice_and_file_helpers_match() {
        let payload = b"open-dj deterministic audio hash verification payload";
        let h1 = compute_xxhash64(payload);
        let h2 = compute_xxhash64(payload);
        assert_eq!(h1, h2);
        assert_ne!(h1, compute_xxhash64(b"other"));

        let dir = tempfile::tempdir();
        assert!(dir.is_ok());
        if let Ok(tmp) = dir {
            let file_path = tmp.path().join("sample.bin");
            assert!(std::fs::write(&file_path, payload).is_ok());
            assert_eq!(compute_file_xxhash64(&file_path).ok(), Some(h1));
        }
    }

    #[test]
    fn telemetry_pvbr_pvb2_and_tag_parsers_are_consistent() {
        let packets: Vec<telemetry::Mp3PacketOffset> = (0..1_000_u64)
            .map(|i| telemetry::Mp3PacketOffset {
                start_sample: i * 1_152,
                duration_samples: 1_152,
                byte_offset: 1_024 + i * 417,
            })
            .collect();
        let file_size = 1_024 + 1_000 * 417 + 128;
        let pvbr = telemetry::build_mp3_pvbr(&packets, file_size);
        assert!(matches!(pvbr, Some(SeekTable::Mp3Vbr(_))));
        if let Some(SeekTable::Mp3Vbr(entries)) = pvbr {
            assert_eq!(entries.len(), PVBR_ENTRY_COUNT);
            assert_eq!(entries[0], 1_024);
            assert_eq!(entries[400], u32::try_from(file_size).unwrap_or(u32::MAX));
            assert!(entries.windows(2).all(|w| w[0] <= w[1]));
        }

        let flac_pts: Vec<FlacSeekPoint> = (0..600_u64)
            .map(|i| FlacSeekPoint {
                sample_number: i * 4_608,
                stream_offset: i * 2_048,
                frame_samples: 4_608,
            })
            .collect();
        let flac_seek = telemetry::build_flac_pvb2(&flac_pts);
        assert!(matches!(flac_seek, Some(SeekTable::Flac(_))));
        if let Some(SeekTable::Flac(sampled)) = flac_seek {
            assert_eq!(sampled.len(), PVB2_MAX_SAMPLED_ENTRIES);
            assert_eq!(sampled[0].sample_number, 0);
            assert_eq!(sampled[0].stream_offset, 0);
            assert!(
                sampled
                    .windows(2)
                    .all(|w| w[0].sample_number < w[1].sample_number
                        && w[0].stream_offset < w[1].stream_offset)
            );
        }

        let mut tags = StreamTags::default();
        assert_eq!(telemetry::apply_tag(&mut tags, "TITLE", "Strobe"), None);
        assert_eq!(telemetry::apply_tag(&mut tags, "TPE1", "deadmau5"), None);
        assert_eq!(telemetry::apply_tag(&mut tags, "TRCK", "04/12"), None);
        assert_eq!(telemetry::apply_tag(&mut tags, "DATE", "2009-10-06"), None);
        assert_eq!(telemetry::apply_tag(&mut tags, "TBPM", "128.00"), None);
        assert_eq!(telemetry::apply_tag(&mut tags, "TKEY", "10A"), None);
        assert_eq!(
            telemetry::apply_tag(&mut tags, "TSRC", "USUS10900123"),
            None
        );
        assert_eq!(
            telemetry::apply_tag(
                &mut tags,
                "iTunSMPB",
                " 00000000 00000840 000001C0 0000000000123456"
            ),
            Some((0x840, 0x1C0))
        );
        assert_eq!(tags.title.as_deref(), Some("Strobe"));
        assert_eq!(tags.artist.as_deref(), Some("deadmau5"));
        assert_eq!(tags.track_number, Some(4));
        assert_eq!(tags.year, Some(2009));
        assert_eq!(tags.bpm_x100, Some(12_800));
        assert_eq!(tags.initial_key.as_deref(), Some("10A"));
        assert_eq!(tags.isrc.as_deref(), Some("USUS10900123"));
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn linked_ffmpeg_libraries_report_nonzero_versions() {
        let versions = ffmpeg::linked_ffmpeg_versions();
        assert_ne!(versions.avformat, 0);
        assert_ne!(versions.avcodec, 0);
        assert_ne!(versions.swresample, 0);
        assert_ne!(versions.avutil, 0);
        let (fmt_major, _, _) = ffmpeg::FfmpegVersions::unpack(versions.avformat);
        assert!(fmt_major >= 58);
    }
}
