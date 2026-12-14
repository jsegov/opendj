//! Structured error types for the `opendj-audio` real-time dual-deck engine.

use thiserror::Error;

/// Convenience result alias for `opendj-audio` operations.
pub type Result<T> = std::result::Result<T, AudioError>;

/// Errors returned while configuring, controlling, decoding for, or running the audio engine.
#[derive(Debug, Error)]
pub enum AudioError {
    /// Invalid sample rate (must be non-zero).
    #[error("invalid sample rate: {0} Hz")]
    InvalidSampleRate(u32),

    /// Invalid block or buffer frame size (must be non-zero).
    #[error("invalid audio block frame count: {0}")]
    InvalidBlockSize(usize),

    /// Lock-free command ring buffer is full; the audio thread has not yet drained queued commands.
    #[error("audio engine command queue is full")]
    CommandQueueFull,

    /// Requested hot-cue slot is outside `0..=15` (pads A–P).
    #[error("invalid hot cue slot index: {0} (expected 0..=15)")]
    InvalidHotCueSlot(u8),

    /// Loop bounds are invalid (`out_frame <= in_frame`).
    #[error("invalid loop bounds: in_frame={in_frame}, out_frame={out_frame}")]
    InvalidLoopBounds {
        /// Loop start frame.
        in_frame: u64,
        /// Loop end frame.
        out_frame: u64,
    },

    /// Core domain validation error.
    #[error("core domain error: {0}")]
    Core(#[from] opendj_core::CoreError),

    /// Audio decode error while loading a track into deck RAM.
    #[error("audio decode error: {0}")]
    Decode(#[from] opendj_decode::DecodeError),

    /// No audio output device is available on the host.
    #[error("no audio output device available")]
    NoOutputDevice,

    /// Platform audio output stream initialization or playback failed.
    #[error("audio output stream error: {0}")]
    OutputStream(String),

    /// Background deck loader worker channel closed unexpectedly.
    #[error("background deck loader worker is closed")]
    LoaderClosed,
}
