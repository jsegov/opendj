//! Audio-only `FFmpeg` decoding behind the format-agnostic [`AudioDecoder`] trait.
//!
//! Per ADR 0002 & ADR 0004:
//! - Emits L1D-resident planar `f32` stereo chunks ([`DECODED_CHUNK_FRAMES`] = `4,096` frames =
//!   32 KB stereo) into caller-owned [`DecodedChunk`] buffers with zero per-chunk heap allocations.
//! - Accumulates inline single-pass telemetry ([`InlineSeekIndex`]: `xxHash64` audio digest,
//!   MP3 `PVBR` byte offsets, and FLAC `PVB2` seek points) without re-opening or re-decoding.

// Phase 2 scaffold: `tracing` is pre-wired for `decoder-dev` FFmpeg implementation.
#![allow(unused_crate_dependencies)]

use std::path::PathBuf;

use opendj_core::{AudioHash, FlacSeekPoint, SeekTable, TrackFileFormat};
use thiserror::Error;
use xxhash_rust::xxh64::Xxh64;

#[cfg(feature = "ffmpeg")]
pub mod ffmpeg;

/// Default planar `f32` frame count per decoded chunk (4,096 stereo frames = 32 KB, L1D-resident).
pub const DECODED_CHUNK_FRAMES: usize = 4_096;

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

/// Computes an `xxHash64` [`AudioHash`] over a raw byte slice (seed `0`).
#[must_use]
pub fn compute_xxhash64(bytes: &[u8]) -> AudioHash {
    let mut hasher = Xxh64::new(0);
    hasher.update(bytes);
    AudioHash::new(hasher.digest())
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
        }
    }

    #[test]
    fn xxhash64_helper_is_deterministic() {
        let h1 = compute_xxhash64(b"open-dj");
        let h2 = compute_xxhash64(b"open-dj");
        assert_eq!(h1, h2);
        assert_ne!(h1, compute_xxhash64(b"other"));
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
