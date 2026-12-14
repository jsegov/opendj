//! Quarantined audio-only `FFmpeg` FFI adapter (`libavformat`, `libavcodec`, `libswresample`,
//! `libavutil`).
//!
//! Per ADR 0002, all `unsafe` FFI calls for audio decoding remain strictly isolated inside this
//! module and backed by documented `// SAFETY:` invariants.

#![allow(unsafe_code)]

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

unsafe extern "C" {
    fn opendj_ffmpeg_versions() -> FfmpegVersions;
}

/// Queries the dynamically linked audio-only `FFmpeg` library versions.
#[must_use]
pub fn linked_ffmpeg_versions() -> FfmpegVersions {
    // SAFETY: `opendj_ffmpeg_versions` is a pure C function compiled from `csrc/ffmpeg_shim.c`
    // that only calls thread-safe constant version getters in libav* and returns a plain `#[repr(C)]` struct by value.
    unsafe { opendj_ffmpeg_versions() }
}
