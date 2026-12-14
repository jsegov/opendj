//! Quarantined audio-only `FFmpeg` FFI adapter (`libavformat`, `libavcodec`, `libswresample`,
//! `libavutil`).
//!
//! Per ADR 0002, all `unsafe` FFI calls for audio decoding remain strictly isolated inside this
//! module and backed by documented `// SAFETY:` invariants.

#![allow(unsafe_code)]

use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Once;

use opendj_core::{AudioHash, FlacSeekPoint, TrackFileFormat};
use xxhash_rust::xxh64::Xxh64;

pub use crate::DecodeOptions;
use crate::telemetry::{self, Mp3PacketOffset};
use crate::{
    AudioDecoder, DecodeError, DecodedChunk, DecodedTrackPcm, EmbeddedArtwork, InlineSeekIndex,
    Result, StreamMetadata, StreamTags,
};

/// Buffered I/O block size for the custom `AVIOContext` reader (256 KB).
const IO_BUFFER_SIZE: usize = 256 * 1024;

/// Size of diagnostic C error message buffers passed into `ffmpeg_shim.c`.
const ERR_BUF_LEN: usize = 512;

/// `OpenDjStreamInfo::format_code` values matching `csrc/ffmpeg_shim.c`.
const FMT_MP3: u32 = 1;
const FMT_FLAC: u32 = 2;
const FMT_WAV: u32 = 3;
const FMT_AIFF: u32 = 4;
const FMT_M4A_AAC: u32 = 5;
const FMT_M4A_ALAC: u32 = 6;
const FMT_OGG: u32 = 7;

/// `csrc/ffmpeg_shim.c` error return codes.
const ERR_UNSUPPORTED: i32 = -2;

/// `csrc/ffmpeg_shim.c` normalized seek whence constants.
const SEEK_WHEN_SET: i32 = 0;
const SEEK_WHEN_CUR: i32 = 1;
const SEEK_WHEN_END: i32 = 2;
const SEEK_WHEN_SIZE: i32 = 3;

static FFMPEG_LOG_INIT: Once = Once::new();

/// Linked runtime versions of the four audio-only `FFmpeg` libraries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct FfmpegVersions {
    /// `libavformat` packed version (`(major << 16) | (minor << 8) | micro`).
    pub avformat: u32,
    /// `libavcodec` packed version.
    pub avcodec: u32,
    /// `libswresample` packed version.
    pub swresample: u32,
    /// `libavutil` packed version.
    pub avutil: u32,
}

impl FfmpegVersions {
    /// Unpacks a packed `FFmpeg` library version into `(major, minor, micro)`.
    #[must_use]
    pub const fn unpack(packed: u32) -> (u8, u8, u8) {
        #[allow(clippy::cast_possible_truncation)]
        let major = ((packed >> 16) & 0xFF) as u8;
        #[allow(clippy::cast_possible_truncation)]
        let minor = ((packed >> 8) & 0xFF) as u8;
        #[allow(clippy::cast_possible_truncation)]
        let micro = (packed & 0xFF) as u8;
        (major, minor, micro)
    }
}

/// Opaque handle to `OpenDjDecoder` allocated and freed by `csrc/ffmpeg_shim.c`.
#[repr(C)]
struct RawOpenDjDecoder {
    _private: [u8; 0],
}

/// Plain-old-data stream metadata summary returned by `opendj_decoder_open`.
#[repr(C)]
struct RawStreamInfo {
    format_code: u32,
    src_sample_rate_hz: u32,
    out_sample_rate_hz: u32,
    channels: u32,
    sample_depth: u32,
    bitrate_kbps: u32,
    duration_ms: u32,
    has_duration: u8,
    total_frames: u64,
    encoder_delay_frames: u32,
    encoder_padding_frames: u32,
    codec_id: u32,
    artwork_data: *const u8,
    artwork_size: u32,
    artwork_mime: [c_char; 64],
    format_name: [c_char; 64],
}

impl Default for RawStreamInfo {
    fn default() -> Self {
        Self {
            format_code: 0,
            src_sample_rate_hz: 0,
            out_sample_rate_hz: 0,
            channels: 0,
            sample_depth: 0,
            bitrate_kbps: 0,
            duration_ms: 0,
            has_duration: 0,
            total_frames: 0,
            encoder_delay_frames: 0,
            encoder_padding_frames: 0,
            codec_id: 0,
            artwork_data: std::ptr::null(),
            artwork_size: 0,
            artwork_mime: [0; 64],
            format_name: [0; 64],
        }
    }
}

type ReadCb = unsafe extern "C" fn(*mut c_void, *mut u8, i32) -> i32;
type SeekCb = unsafe extern "C" fn(*mut c_void, i64, i32) -> i64;
type PacketCb = unsafe extern "C" fn(*mut c_void, i64, i64, i64, u32, u32);
type TagCb = unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char);

// SAFETY: These C symbols are compiled directly from `csrc/ffmpeg_shim.c` in `build.rs` and linked
// into this crate as `opendj_ffmpeg_shim`, with matching `#[repr(C)]` signatures and ABI.
unsafe extern "C" {
    fn opendj_ffmpeg_versions() -> FfmpegVersions;
    fn opendj_ffmpeg_init_logging();

    fn opendj_decoder_open(
        io_opaque: *mut c_void,
        read_cb: ReadCb,
        seek_cb: SeekCb,
        io_buffer_size: i32,
        url_hint: *const c_char,
        target_sample_rate_hz: u32,
        out_dec: *mut *mut RawOpenDjDecoder,
        out_info: *mut RawStreamInfo,
        tag_opaque: *mut c_void,
        tag_cb: TagCb,
        err_buf: *mut c_char,
        err_buf_len: i32,
    ) -> i32;

    fn opendj_decoder_read_chunk(
        dec: *mut RawOpenDjDecoder,
        out_left: *mut f32,
        out_right: *mut f32,
        max_frames: i32,
        pkt_opaque: *mut c_void,
        pkt_cb: Option<PacketCb>,
        err_buf: *mut c_char,
        err_buf_len: i32,
    ) -> i32;

    fn opendj_decoder_seek_frame(
        dec: *mut RawOpenDjDecoder,
        target_frame: u64,
        out_landed_frame: *mut u64,
        err_buf: *mut c_char,
        err_buf_len: i32,
    ) -> i32;

    fn opendj_decoder_close(dec: *mut RawOpenDjDecoder);
}

/// Queries the dynamically linked audio-only `FFmpeg` library versions.
#[must_use]
pub fn linked_ffmpeg_versions() -> FfmpegVersions {
    // SAFETY: `opendj_ffmpeg_versions` is a pure C function compiled from `csrc/ffmpeg_shim.c`
    // that only calls thread-safe constant version getters in libav* and returns a plain
    // `#[repr(C)]` struct by value.
    unsafe { opendj_ffmpeg_versions() }
}

fn init_ffmpeg_logging_once() {
    FFMPEG_LOG_INIT.call_once(|| {
        // SAFETY: `opendj_ffmpeg_init_logging` sets libavutil's global log level once via `Once`.
        unsafe { opendj_ffmpeg_init_logging() };
    });
}

/// Buffered single-handle file reader powering our custom `AVIOContext` with inline `xxHash64`.
///
/// Opens the underlying file strictly once and feeds bytes `[0 .. file_size]` in exact sequential
/// order into `xxHash64` while serving `libavformat` reads and probes.
struct AvioState {
    file: File,
    file_size: u64,
    /// Current logical cursor seen by `AVIOContext`.
    pos: u64,
    /// Current OS file descriptor offset to avoid redundant `lseek` syscalls during sequential reads.
    file_cursor: u64,
    /// Cached first 256 KB read at offset `0` so open-time probes (MP3 `ID3v1`, MP4 `moov`) that
    /// seek back to audio start never re-read the header from disk.
    head_cache: Vec<u8>,
    /// Reusable 256 KB read buffer.
    buf: Vec<u8>,
    buf_start: u64,
    buf_len: usize,
    /// Optional inline `xxHash64` state (seed `0`).
    hasher: Option<Xxh64>,
    /// Monotonic byte frontier: exact file bytes `[0 .. hashed_until]` have been fed to `hasher`.
    hashed_until: u64,
    /// Total raw bytes read from `self.file`.
    total_bytes_read: u64,
    /// `true` while `avformat_open_input` / `avformat_find_stream_info` is probing headers.
    in_open: bool,
    /// Disabled after caller invokes `seek_frame` so interactive seeking does not trigger catch-up I/O.
    allow_gap_catchup: bool,
}

impl AvioState {
    fn new(file: File, file_size: u64, compute_hash: bool) -> Self {
        Self {
            file,
            file_size,
            pos: 0,
            file_cursor: 0,
            head_cache: Vec::new(),
            buf: vec![0_u8; IO_BUFFER_SIZE],
            buf_start: 0,
            buf_len: 0,
            hasher: compute_hash.then(|| Xxh64::new(0)),
            hashed_until: 0,
            total_bytes_read: 0,
            in_open: true,
            allow_gap_catchup: compute_hash,
        }
    }

    fn seek_file_to(&mut self, offset: u64) -> std::io::Result<()> {
        if self.file_cursor != offset {
            let landed = self.file.seek(SeekFrom::Start(offset))?;
            self.file_cursor = landed;
        }
        Ok(())
    }

    fn read_full_into_buf(&mut self, max_bytes: usize) -> std::io::Result<usize> {
        let target = max_bytes.min(self.buf.len());
        let mut filled = 0_usize;
        while filled < target {
            match self.file.read(&mut self.buf[filled..target]) {
                Ok(0) => break,
                Ok(n) => {
                    filled += n;
                    self.file_cursor = self.file_cursor.saturating_add(n as u64);
                    self.total_bytes_read = self.total_bytes_read.saturating_add(n as u64);
                }
                Err(err) if err.kind() == ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
        Ok(filled)
    }

    /// Reads any skipped byte range `[self.hashed_until .. target_end]` through the already-open
    /// file descriptor into `self.hasher` so the sequential digest remains exact.
    fn catch_up_hash_to(&mut self, target_end: u64) -> std::io::Result<()> {
        let clamped_end = target_end.min(self.file_size);
        if self.hasher.is_none() || self.hashed_until >= clamped_end {
            return Ok(());
        }

        self.buf_len = 0;
        while self.hashed_until < clamped_end {
            let start = self.hashed_until;
            let remaining = clamped_end - start;
            let to_read =
                usize::try_from(remaining).map_or(self.buf.len(), |r| r.min(self.buf.len()));

            self.seek_file_to(start)?;
            let n = self.read_full_into_buf(to_read)?;
            if n == 0 {
                break;
            }
            if let Some(ref mut hasher) = self.hasher {
                hasher.update(&self.buf[..n]);
            }
            self.hashed_until = self.hashed_until.saturating_add(n as u64);
        }
        Ok(())
    }

    fn read_into(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        if dst.is_empty() || self.pos >= self.file_size {
            return Ok(0);
        }

        // Fast hit in cached initial 256 KB header block.
        if !self.head_cache.is_empty() && self.pos < self.head_cache.len() as u64 {
            let offset = usize::try_from(self.pos).unwrap_or(0);
            let avail = self.head_cache.len() - offset;
            let n = avail.min(dst.len());
            dst[..n].copy_from_slice(&self.head_cache[offset..offset + n]);
            self.pos = self.pos.saturating_add(n as u64);
            return Ok(n);
        }

        // Fast hit in active 256 KB sliding buffer.
        let buf_end = self.buf_start.saturating_add(self.buf_len as u64);
        if self.buf_len > 0 && self.pos >= self.buf_start && self.pos < buf_end {
            let offset = usize::try_from(self.pos - self.buf_start).unwrap_or(0);
            let avail = self.buf_len - offset;
            let n = avail.min(dst.len());
            dst[..n].copy_from_slice(&self.buf[offset..offset + n]);
            self.pos = self.pos.saturating_add(n as u64);
            return Ok(n);
        }

        // If sequential decoding jumped over an unread gap (e.g. skipped container padding),
        // fold that gap into the inline hasher before reading at `self.pos`.
        if !self.in_open
            && self.allow_gap_catchup
            && self.hasher.is_some()
            && self.pos > self.hashed_until
        {
            self.catch_up_hash_to(self.pos)?;
        }

        let read_start = self.pos;
        self.seek_file_to(read_start)?;
        let n_filled = self.read_full_into_buf(IO_BUFFER_SIZE)?;
        self.buf_start = read_start;
        self.buf_len = n_filled;
        if n_filled == 0 {
            return Ok(0);
        }

        if let Some(ref mut hasher) = self.hasher {
            let filled_end = self.buf_start.saturating_add(self.buf_len as u64);
            if self.buf_start <= self.hashed_until && filled_end > self.hashed_until {
                let start_idx = usize::try_from(self.hashed_until - self.buf_start).unwrap_or(0);
                hasher.update(&self.buf[start_idx..self.buf_len]);
                self.hashed_until = filled_end;
            }
        }

        if self.buf_start == 0 && self.head_cache.is_empty() {
            self.head_cache.extend_from_slice(&self.buf[..self.buf_len]);
        }

        let n = self.buf_len.min(dst.len());
        dst[..n].copy_from_slice(&self.buf[..n]);
        self.pos = self.pos.saturating_add(n as u64);
        Ok(n)
    }

    fn seek_logical(&mut self, offset: i64, whence: i32) -> i64 {
        let base: i128 = match whence {
            SEEK_WHEN_SET => 0,
            SEEK_WHEN_CUR => i128::from(self.pos),
            SEEK_WHEN_END => i128::from(self.file_size),
            SEEK_WHEN_SIZE => return i64::try_from(self.file_size).unwrap_or(-1),
            _ => return -1,
        };
        let next = base + i128::from(offset);
        if next < 0 {
            return -1;
        }
        let Ok(next_u64) = u64::try_from(next) else {
            return -1;
        };
        let clamped = next_u64.min(self.file_size);
        self.pos = clamped;
        i64::try_from(clamped).unwrap_or(-1)
    }

    fn finish_hash_tail(&mut self) -> std::io::Result<()> {
        if self.allow_gap_catchup && self.hasher.is_some() && self.hashed_until < self.file_size {
            self.catch_up_hash_to(self.file_size)?;
        }
        Ok(())
    }

    fn audio_hash(&self) -> Option<AudioHash> {
        let hasher = self.hasher.as_ref()?;
        (self.hashed_until == self.file_size).then(|| AudioHash::new(hasher.digest()))
    }
}

/// Custom `AVIOContext` read trampoline invoked from `csrc/ffmpeg_shim.c`.
///
/// # Safety
/// `opaque` must be a valid pointer to a live `AvioState` owned by the caller for the duration of
/// the enclosing FFI call, and `buf` must be writable for `buf_size` bytes when `buf_size > 0`.
unsafe extern "C" fn avio_read_callback(opaque: *mut c_void, buf: *mut u8, buf_size: i32) -> i32 {
    if opaque.is_null() || buf.is_null() || buf_size <= 0 {
        return -1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller (`opendj_decoder_*`) guarantees exclusive mutable access to `AvioState`
        // for the synchronous duration of the FFmpeg call, and `buf` is valid for `buf_size` bytes.
        let state = unsafe { &mut *opaque.cast::<AvioState>() };
        let len = usize::try_from(buf_size).unwrap_or(0);
        // SAFETY: `buf` is non-null and valid for `len` writable bytes per FFmpeg `read_packet` ABI.
        let slice = unsafe { std::slice::from_raw_parts_mut(buf, len) };
        match state.read_into(slice) {
            Ok(n) => i32::try_from(n).unwrap_or(-1),
            Err(_) => -1,
        }
    }));
    result.unwrap_or(-1)
}

/// Custom `AVIOContext` seek trampoline invoked from `csrc/ffmpeg_shim.c`.
///
/// # Safety
/// `opaque` must be a valid pointer to a live `AvioState` owned by the caller for the duration of
/// the enclosing FFI call.
unsafe extern "C" fn avio_seek_callback(opaque: *mut c_void, offset: i64, whence: i32) -> i64 {
    if opaque.is_null() {
        return -1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller (`opendj_decoder_*`) guarantees exclusive mutable access to `AvioState`
        // for the synchronous duration of the FFmpeg call.
        let state = unsafe { &mut *opaque.cast::<AvioState>() };
        state.seek_logical(offset, whence)
    }));
    result.unwrap_or(-1)
}

struct TagCollector {
    tags: StreamTags,
    itunsmpb_delay: u32,
    itunsmpb_padding: u32,
}

/// Container/stream tag callback invoked synchronously during `opendj_decoder_open`.
///
/// # Safety
/// `opaque` must point to a valid `TagCollector`, and `key`/`value` must be valid NUL-terminated C
/// strings when non-null.
unsafe extern "C" fn tag_callback(opaque: *mut c_void, key: *const c_char, value: *const c_char) {
    if opaque.is_null() || key.is_null() || value.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `opaque` points to a stack-pinned `TagCollector` for the duration of
        // `opendj_decoder_open`; `key` and `value` are NUL-terminated `AVDictionaryEntry` strings.
        let collector = unsafe { &mut *opaque.cast::<TagCollector>() };
        // SAFETY: `key` is verified non-null and NUL-terminated by `libavutil`.
        let key_str = unsafe { CStr::from_ptr(key) }.to_string_lossy();
        // SAFETY: `value` is verified non-null and NUL-terminated by `libavutil`.
        let val_str = unsafe { CStr::from_ptr(value) }.to_string_lossy();
        if let Some((delay, padding)) =
            telemetry::apply_tag(&mut collector.tags, &key_str, &val_str)
        {
            collector.itunsmpb_delay = collector.itunsmpb_delay.max(delay);
            collector.itunsmpb_padding = collector.itunsmpb_padding.max(padding);
        }
    }));
}

struct PacketTelemetryCollector<'a> {
    format: TrackFileFormat,
    capture_seek_index: bool,
    mp3_packets: &'a mut Vec<Mp3PacketOffset>,
    mp3_running_samples: &'a mut u64,
    flac_seek_points: &'a mut Vec<FlacSeekPoint>,
    flac_first_frame_pos: &'a mut Option<u64>,
    flac_running_samples: &'a mut u64,
    observed_delay: &'a mut u32,
    observed_padding: &'a mut u32,
}

/// Inline packet telemetry callback invoked synchronously during `opendj_decoder_read_chunk`.
///
/// # Safety
/// `opaque` must point to a valid stack-pinned `PacketTelemetryCollector` for the duration of
/// `opendj_decoder_read_chunk`.
unsafe extern "C" fn packet_callback(
    opaque: *mut c_void,
    file_pos: i64,
    pts_samples: i64,
    duration_samples: i64,
    skip_start: u32,
    skip_end: u32,
) {
    if opaque.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `opaque` points to a stack-pinned `PacketTelemetryCollector` exclusively
        // borrowed for the synchronous duration of `opendj_decoder_read_chunk`.
        let col = unsafe { &mut *opaque.cast::<PacketTelemetryCollector<'_>>() };

        if skip_start > *col.observed_delay {
            *col.observed_delay = skip_start;
        }
        if skip_end > *col.observed_padding {
            *col.observed_padding = skip_end;
        }

        if !col.capture_seek_index || file_pos < 0 {
            return;
        }
        let pos_u64 = u64::try_from(file_pos).unwrap_or(0);
        let dur_u64 = u64::try_from(duration_samples).unwrap_or(0);

        match col.format {
            TrackFileFormat::Mp3 => {
                let start_sample = *col.mp3_running_samples;
                let effective_dur = if dur_u64 > 0 { dur_u64 } else { 1_152 };
                col.mp3_packets.push(Mp3PacketOffset {
                    start_sample,
                    duration_samples: effective_dur,
                    byte_offset: pos_u64,
                });
                *col.mp3_running_samples = start_sample.saturating_add(effective_dur);
            }
            TrackFileFormat::Flac => {
                let first_pos = *col.flac_first_frame_pos.get_or_insert(pos_u64);
                let stream_offset = pos_u64.saturating_sub(first_pos);
                let sample_number = if pts_samples >= 0 && pts_samples != i64::MIN {
                    u64::try_from(pts_samples).unwrap_or(*col.flac_running_samples)
                } else {
                    *col.flac_running_samples
                };
                let frame_samples = u32::try_from(dur_u64).unwrap_or(u32::MAX);
                col.flac_seek_points.push(FlacSeekPoint {
                    sample_number,
                    stream_offset,
                    frame_samples,
                });
                *col.flac_running_samples = sample_number.saturating_add(dur_u64);
            }
            _ => {}
        }
    }));
}

fn c_buf_to_string(buf: &[c_char]) -> String {
    let nul_pos = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    // SAFETY: `c_char` and `u8` have identical size and alignment; we only inspect `..nul_pos`.
    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), nul_pos) };
    String::from_utf8_lossy(bytes).into_owned()
}

fn map_format_code(code: u32, path: &Path) -> Option<TrackFileFormat> {
    match code {
        FMT_MP3 => Some(TrackFileFormat::Mp3),
        FMT_FLAC => Some(TrackFileFormat::Flac),
        FMT_WAV => Some(TrackFileFormat::Wav),
        FMT_AIFF => Some(TrackFileFormat::Aiff),
        FMT_M4A_AAC => Some(TrackFileFormat::M4aAac),
        FMT_M4A_ALAC => Some(TrackFileFormat::M4aAlac),
        FMT_OGG => Some(TrackFileFormat::Ogg),
        _ => path
            .extension()
            .and_then(|ext| ext.to_str())
            .and_then(TrackFileFormat::from_extension),
    }
}

/// Single-pass streaming audio-only `FFmpeg` decoder implementing [`AudioDecoder`].
///
/// Features:
/// - Single open file descriptor via a custom 256 KB buffered `AVIOContext` computing `xxHash64`
///   inline (zero second file open).
/// - Direct `libswresample` conversion to planar stereo `f32` (`AV_SAMPLE_FMT_FLTP`) into the
///   caller's reusable [`DecodedChunk`] with zero per-chunk heap allocations.
/// - Sample-accurate gapless priming/padding alignment (`AV_PKT_DATA_SKIP_SAMPLES`,
///   `codecpar->initial_padding`, `iTunSMPB`).
/// - Inline MP3 `PVBR` and FLAC `PVB2` seek table capture during sequential decoding.
pub struct FfmpegDecoder {
    raw: NonNull<RawOpenDjDecoder>,
    /// Heap-allocated `AvioState` whose raw pointer is held by `OpenDjDecoder`'s `AVIOContext`.
    /// Stored as `NonNull` (created via `Box::into_raw`) so moving `FfmpegDecoder` never
    /// invalidates the pointer held by C. Freed in `Drop` strictly AFTER `opendj_decoder_close`.
    io_ptr: NonNull<AvioState>,
    metadata: StreamMetadata,
    source_sample_rate_hz: u32,
    capture_seek_index: bool,
    seeked: bool,
    cursor_frame: u64,
    total_decoded_frames: u64,
    mp3_packets: Vec<Mp3PacketOffset>,
    mp3_running_samples: u64,
    flac_seek_points: Vec<FlacSeekPoint>,
    flac_first_frame_pos: Option<u64>,
    flac_running_samples: u64,
}

// SAFETY: `FfmpegDecoder` has exclusive ownership of its `RawOpenDjDecoder` (single-threaded
// `AVFormatContext` / `AVCodecContext` / `SwrContext` with no shared global mutable state) and
// its owned `AvioState` (`File` + buffers + `Xxh64`), so moving it between threads is sound.
unsafe impl Send for FfmpegDecoder {}

impl fmt::Debug for FfmpegDecoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FfmpegDecoder")
            .field("metadata", &self.metadata)
            .field("source_sample_rate_hz", &self.source_sample_rate_hz)
            .field("cursor_frame", &self.cursor_frame)
            .field("total_decoded_frames", &self.total_decoded_frames)
            .field("seeked", &self.seeked)
            .finish_non_exhaustive()
    }
}

impl Drop for FfmpegDecoder {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is a live `OpenDjDecoder` owned solely by `self`. Closing it first
        // tears down `AVFormatContext` and `AVIOContext` before freeing `self.io_ptr`, so C can
        // never dereference a freed `AvioState`.
        unsafe {
            opendj_decoder_close(self.raw.as_ptr());
        }
        // SAFETY: `self.io_ptr` was created via `Box::into_raw` in `open_with_options`, and C no
        // longer holds any reference to it after `opendj_decoder_close` returned.
        unsafe {
            drop(Box::from_raw(self.io_ptr.as_ptr()));
        }
    }
}

impl FfmpegDecoder {
    /// Opens an audio file at its native sample rate with inline `xxHash64` and `PVBR`/`PVB2`
    /// seek indexing enabled.
    ///
    /// # Errors
    /// Returns [`DecodeError`] if the file cannot be opened, probed, or lacks a supported audio
    /// stream.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(path, DecodeOptions::default())
    }

    /// Opens an audio file with explicit resampling and inline telemetry [`DecodeOptions`].
    ///
    /// # Errors
    /// Returns [`DecodeError`] if `target_sample_rate == Some(0)`, the file cannot be opened or
    /// probed, or the container/codec is unsupported.
    #[allow(clippy::too_many_lines)]
    pub fn open_with_options(path: impl AsRef<Path>, options: DecodeOptions) -> Result<Self> {
        if options.target_sample_rate == Some(0) {
            return Err(DecodeError::InvalidState(
                "target_sample_rate must be non-zero",
            ));
        }
        init_ffmpeg_logging_once();

        let path_ref = path.as_ref();
        let file = File::open(path_ref)?;
        let file_size_bytes = file.metadata()?.len();

        let url_hint = path_ref
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|s| CString::new(s).ok());
        let url_hint_ptr = url_hint.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());

        let io_ptr = Box::into_raw(Box::new(AvioState::new(
            file,
            file_size_bytes,
            options.compute_hash,
        )));

        let mut raw_dec: *mut RawOpenDjDecoder = std::ptr::null_mut();
        let mut raw_info = RawStreamInfo::default();
        let mut tag_collector = TagCollector {
            tags: StreamTags::default(),
            itunsmpb_delay: 0,
            itunsmpb_padding: 0,
        };
        let mut err_buf = [0 as c_char; ERR_BUF_LEN];

        let target_sr = options.target_sample_rate.unwrap_or(0);
        let io_buf_sz = i32::try_from(IO_BUFFER_SIZE).unwrap_or(262_144);

        // SAFETY: `io_ptr` points to a live heap-allocated `AvioState`, `url_hint_ptr` is either
        // NULL or a valid NUL-terminated `CString`, `tag_collector` is stack-pinned for the
        // synchronous call, and `opendj_decoder_open` cleans up all partial FFmpeg allocations on
        // failure before returning.
        let rc = unsafe {
            opendj_decoder_open(
                io_ptr.cast::<c_void>(),
                avio_read_callback,
                avio_seek_callback,
                io_buf_sz,
                url_hint_ptr,
                target_sr,
                &raw mut raw_dec,
                &raw mut raw_info,
                (&raw mut tag_collector).cast::<c_void>(),
                tag_callback,
                err_buf.as_mut_ptr(),
                i32::try_from(ERR_BUF_LEN).unwrap_or(512),
            )
        };

        if rc != 0 || raw_dec.is_null() {
            // SAFETY: On error `opendj_decoder_open` has already freed `AVFormatContext` and
            // `AVIOContext`, so we reclaim `io_ptr` cleanly with no leaks.
            unsafe {
                drop(Box::from_raw(io_ptr));
            }
            let detail = c_buf_to_string(&err_buf);
            if rc == ERR_UNSUPPORTED {
                return Err(DecodeError::UnsupportedFormat(if detail.is_empty() {
                    format!("no supported audio stream in '{}'", path_ref.display())
                } else {
                    detail
                }));
            }
            return Err(DecodeError::OpenFailed {
                path: path_ref.to_path_buf(),
                detail: if detail.is_empty() {
                    format!("FFmpeg open failed with code {rc}")
                } else {
                    detail
                },
            });
        }

        let Some(raw) = NonNull::new(raw_dec) else {
            // SAFETY: Unreachable due to `raw_dec.is_null()` check above, kept panic-free.
            unsafe {
                drop(Box::from_raw(io_ptr));
            }
            return Err(DecodeError::InvalidState("null decoder handle returned"));
        };
        let Some(io_non_null) = NonNull::new(io_ptr) else {
            // SAFETY: `raw` is live and must be closed before returning.
            unsafe {
                opendj_decoder_close(raw.as_ptr());
            }
            return Err(DecodeError::InvalidState("null AVIO state pointer"));
        };

        // Copy embedded artwork bytes before returning (valid while `raw` is open).
        if !raw_info.artwork_data.is_null() && raw_info.artwork_size > 0 {
            let art_len = usize::try_from(raw_info.artwork_size).unwrap_or(0);
            // SAFETY: `raw_info.artwork_data` points into `AVStream.attached_pic.data` inside the
            // open `raw` decoder and is valid for `art_len` bytes until `opendj_decoder_close`.
            let art_slice = unsafe { std::slice::from_raw_parts(raw_info.artwork_data, art_len) };
            let mime = c_buf_to_string(&raw_info.artwork_mime);
            tag_collector.tags.artwork = Some(EmbeddedArtwork {
                mime_type: if mime.is_empty() {
                    "application/octet-stream".to_owned()
                } else {
                    mime
                },
                data: art_slice.to_vec(),
            });
        }

        let Some(format) = map_format_code(raw_info.format_code, path_ref) else {
            let fmt_name = c_buf_to_string(&raw_info.format_name);
            // SAFETY: Tear down `raw` then `io_non_null` before returning `UnsupportedFormat`.
            unsafe {
                opendj_decoder_close(raw.as_ptr());
                drop(Box::from_raw(io_non_null.as_ptr()));
            }
            return Err(DecodeError::UnsupportedFormat(format!(
                "unsupported container/codec '{fmt_name}' (codec_id={})",
                raw_info.codec_id
            )));
        };

        // Mark open-phase complete so subsequent sequential reads enable inline gap catch-up.
        // SAFETY: No FFI call is currently active on `raw`; we have exclusive access to `AvioState`.
        unsafe {
            (*io_non_null.as_ptr()).in_open = false;
        }

        let channels = u8::try_from(raw_info.channels).unwrap_or(u8::MAX);
        let sample_depth = (raw_info.sample_depth > 0)
            .then(|| u16::try_from(raw_info.sample_depth).unwrap_or(u16::MAX));
        let bitrate_kbps = (raw_info.bitrate_kbps > 0).then_some(raw_info.bitrate_kbps);
        let duration_ms = (raw_info.has_duration != 0).then_some(raw_info.duration_ms);
        let total_frames = (raw_info.has_duration != 0).then_some(raw_info.total_frames);
        let encoder_delay_frames = raw_info
            .encoder_delay_frames
            .max(tag_collector.itunsmpb_delay);
        let encoder_padding_frames = raw_info
            .encoder_padding_frames
            .max(tag_collector.itunsmpb_padding);

        let metadata = StreamMetadata {
            format,
            sample_rate_hz: raw_info.out_sample_rate_hz,
            channels,
            sample_depth,
            bitrate_kbps,
            duration_ms,
            total_frames,
            file_size_bytes,
            encoder_delay_frames,
            encoder_padding_frames,
            tags: tag_collector.tags,
        };

        tracing::debug!(
            path = %path_ref.display(),
            format = ?metadata.format,
            src_sr = raw_info.src_sample_rate_hz,
            out_sr = metadata.sample_rate_hz,
            channels = metadata.channels,
            delay = metadata.encoder_delay_frames,
            padding = metadata.encoder_padding_frames,
            "opened FfmpegDecoder"
        );

        Ok(Self {
            raw,
            io_ptr: io_non_null,
            metadata,
            source_sample_rate_hz: raw_info.src_sample_rate_hz,
            capture_seek_index: options.capture_seek_index,
            seeked: false,
            cursor_frame: 0,
            total_decoded_frames: 0,
            mp3_packets: Vec::new(),
            mp3_running_samples: 0,
            flac_seek_points: Vec::new(),
            flac_first_frame_pos: None,
            flac_running_samples: 0,
        })
    }

    /// Returns the native sample rate of the underlying audio stream prior to any resampling.
    #[must_use]
    pub const fn source_sample_rate_hz(&self) -> u32 {
        self.source_sample_rate_hz
    }
}

impl AudioDecoder for FfmpegDecoder {
    fn metadata(&self) -> &StreamMetadata {
        &self.metadata
    }

    fn read_chunk(&mut self, chunk: &mut DecodedChunk) -> Result<usize> {
        chunk.clear();
        chunk.start_frame = self.cursor_frame;
        chunk.sample_rate_hz = self.metadata.sample_rate_hz;

        let max_frames = chunk.max_frames();
        if chunk.left.capacity() < max_frames {
            chunk.left.reserve(max_frames);
        }
        if chunk.right.capacity() < max_frames {
            chunk.right.reserve(max_frames);
        }

        let max_frames_i32 = i32::try_from(max_frames).unwrap_or(i32::MAX);
        let left_ptr = chunk.left.spare_capacity_mut().as_mut_ptr().cast::<f32>();
        let right_ptr = chunk.right.spare_capacity_mut().as_mut_ptr().cast::<f32>();

        let mut observed_delay = self.metadata.encoder_delay_frames;
        let mut observed_padding = self.metadata.encoder_padding_frames;
        let mut pkt_collector = PacketTelemetryCollector {
            format: self.metadata.format,
            capture_seek_index: self.capture_seek_index && !self.seeked,
            mp3_packets: &mut self.mp3_packets,
            mp3_running_samples: &mut self.mp3_running_samples,
            flac_seek_points: &mut self.flac_seek_points,
            flac_first_frame_pos: &mut self.flac_first_frame_pos,
            flac_running_samples: &mut self.flac_running_samples,
            observed_delay: &mut observed_delay,
            observed_padding: &mut observed_padding,
        };
        let mut err_buf = [0 as c_char; ERR_BUF_LEN];

        // SAFETY: `self.raw` is a live `OpenDjDecoder`, `left_ptr`/`right_ptr` each point to at
        // least `max_frames_i32` writable `f32` slots in `chunk`'s spare capacity, and
        // `pkt_collector` lives for the entire synchronous C call.
        let rc = unsafe {
            opendj_decoder_read_chunk(
                self.raw.as_ptr(),
                left_ptr,
                right_ptr,
                max_frames_i32,
                (&raw mut pkt_collector).cast::<c_void>(),
                Some(packet_callback),
                err_buf.as_mut_ptr(),
                i32::try_from(ERR_BUF_LEN).unwrap_or(512),
            )
        };

        self.metadata.encoder_delay_frames = observed_delay;
        self.metadata.encoder_padding_frames = observed_padding;

        if rc < 0 {
            let detail = c_buf_to_string(&err_buf);
            return Err(DecodeError::Backend(if detail.is_empty() {
                format!("FFmpeg decode failed with code {rc}")
            } else {
                detail
            }));
        }

        let frames = usize::try_from(rc).unwrap_or(0);
        if frames > max_frames {
            return Err(DecodeError::InvalidState(
                "FFmpeg shim wrote more frames than chunk capacity",
            ));
        }

        // SAFETY: `opendj_decoder_read_chunk` initialized exactly `frames` (`<= max_frames <=
        // capacity`) contiguous `f32` elements at the start of both `chunk.left` and `chunk.right`.
        unsafe {
            chunk.left.set_len(frames);
            chunk.right.set_len(frames);
        }

        if frames == 0 {
            // Finalize any unread container trailer bytes (e.g. MP3 ID3v1 or trailing MP4 `moov`)
            // into the inline xxHash64 using the already-open file handle.
            // SAFETY: No FFI call is active; we have exclusive mutable access to `AvioState`.
            let finish_res = unsafe { (*self.io_ptr.as_ptr()).finish_hash_tail() };
            finish_res?;
            return Ok(0);
        }

        self.cursor_frame = self.cursor_frame.saturating_add(frames as u64);
        self.total_decoded_frames = self.total_decoded_frames.saturating_add(frames as u64);
        Ok(frames)
    }

    fn seek_frame(&mut self, target_frame: u64) -> Result<u64> {
        self.seeked = true;
        // Disable forward gap-hashing catch-up once interactive seeking occurs so large jumps stay fast.
        // SAFETY: No FFI call is active; we have exclusive mutable access to `AvioState`.
        unsafe {
            (*self.io_ptr.as_ptr()).allow_gap_catchup = false;
        }

        let mut landed = 0_u64;
        let mut err_buf = [0 as c_char; ERR_BUF_LEN];

        // SAFETY: `self.raw` is a live `OpenDjDecoder` and `landed` / `err_buf` are valid stack
        // pointers for the synchronous call.
        let rc = unsafe {
            opendj_decoder_seek_frame(
                self.raw.as_ptr(),
                target_frame,
                &raw mut landed,
                err_buf.as_mut_ptr(),
                i32::try_from(ERR_BUF_LEN).unwrap_or(512),
            )
        };

        if rc < 0 {
            let detail = c_buf_to_string(&err_buf);
            return Err(DecodeError::SeekFailed {
                target_frame,
                detail: if detail.is_empty() {
                    format!("FFmpeg seek failed with code {rc}")
                } else {
                    detail
                },
            });
        }

        self.cursor_frame = landed;
        Ok(landed)
    }

    fn inline_seek_index(&self) -> InlineSeekIndex {
        // SAFETY: No FFI call is active while `&self` is borrowed; reading `AvioState` fields is safe.
        let (audio_hash, total_bytes_read) = unsafe {
            let io = &*self.io_ptr.as_ptr();
            (io.audio_hash(), io.total_bytes_read)
        };

        let seek_table = if self.capture_seek_index {
            match self.metadata.format {
                TrackFileFormat::Mp3 => {
                    telemetry::build_mp3_pvbr(&self.mp3_packets, self.metadata.file_size_bytes)
                }
                TrackFileFormat::Flac => telemetry::build_flac_pvb2(&self.flac_seek_points),
                _ => None,
            }
        } else {
            None
        };

        InlineSeekIndex {
            seek_table,
            audio_hash,
            total_decoded_frames: self.total_decoded_frames,
            total_bytes_read,
            flac_seek_points: self.flac_seek_points.clone(),
        }
    }
}

/// Decodes an entire audio file into contiguous planar stereo `f32` PCM buffers in a single pass
/// (used by Phase 4's RAM deck PCM cache).
///
/// Pass `target_sample_rate = None` to keep the file's native sample rate, or `Some(sr)` (e.g.
/// `Some(44_100)`) to resample via `libswresample` during decode.
///
/// # Errors
/// Returns [`DecodeError`] if opening or decoding the audio file fails.
pub fn decode_all_stereo_f32(
    path: impl AsRef<Path>,
    target_sample_rate: Option<u32>,
) -> Result<DecodedTrackPcm> {
    let mut decoder = FfmpegDecoder::open_with_options(
        path,
        DecodeOptions {
            target_sample_rate,
            compute_hash: true,
            capture_seek_index: true,
        },
    )?;
    crate::decode_all_from_decoder(&mut decoder)
}
