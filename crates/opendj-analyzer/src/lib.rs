//! Single-pass L1-resident SIMD DSP analysis (`PWAV`–`PWV7` + `PWVC`, ITU-R BS.1770-4 loudness,
//! 24-key chromagram detection) and persistent `CoreML`/ONNX Runtime beat/downbeat analysis
//! (ADR 0004).

#![allow(unused_crate_dependencies)]

pub mod beat;
pub mod key;
pub mod loudness;
pub mod pipeline;
pub mod stft;
pub mod waveforms;

use std::num::NonZeroUsize;
use std::sync::Arc;

use opendj_core::{BeatAnalysisMode, CoreError, TrackId};
use opendj_decode::DecodeError;
use opendj_formats::FormatError;
use rustfft::{Fft, FftPlanner};
use thiserror::Error;
use wide::f32x4;

pub use beat::{
    BatchBeatModel, BeatActivations, BeatTracker, BpmRange, DspBeatTracker, OnnxBeatBatcher,
    OnnxBeatConfig, OnnxBeatEngine, postprocess_activations, postprocess_dynamic,
    postprocess_normal,
};
pub use key::{KeyDetector, KeyEstimate, classify_chroma};
pub use loudness::{DEFAULT_TARGET_LUFS, LoudnessAnalyzer, measure_loudness_stereo};
pub use pipeline::{
    AnlzCachePaths, BatchAnalyzer, BatchJob, BatchProgress, analyze_decoder,
    analyze_decoder_with_tracker, write_anlz_cache,
};
pub use stft::{DEFAULT_FFT_SIZE, DEFAULT_N_MELS, DEFAULT_STFT_FPS, MelSpectrogram, StreamingStft};
pub use waveforms::{WaveformEngine, calc_zoom_wave_colour, compute_waveforms_stereo};

/// Convenience result alias for analysis pipeline operations.
pub type Result<T> = std::result::Result<T, AnalyzerError>;

/// Errors returned during track audio analysis, DSP, ML inference, or ANLZ cache writing.
#[derive(Debug, Error)]
pub enum AnalyzerError {
    /// Audio decoding failed.
    #[error("decode error: {0}")]
    Decode(#[from] DecodeError),

    /// Domain invariant validation failed.
    #[error("core error: {0}")]
    Core(#[from] CoreError),

    /// ANLZ serialization or format error.
    #[error("format error: {0}")]
    Format(#[from] FormatError),

    /// Filesystem I/O error while persisting ANLZ cache files.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// ONNX Runtime / `CoreML` execution provider error.
    #[error("ML runtime error: {0}")]
    MlRuntime(String),

    /// Analysis configuration or input audio is invalid (e.g. zero-length stream).
    #[error("invalid analysis input: {0}")]
    InvalidInput(&'static str),
}

/// Configuration for single-pass offline track analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct AnalysisConfig {
    /// Beatgrid analysis mode (`Normal` constant BPM vs `Dynamic` variable BPM).
    pub beat_mode: BeatAnalysisMode,
    /// Number of single-threaded CPU DSP worker threads (`0` = auto-detect `available_parallelism`).
    pub dsp_workers: usize,
    /// Minimum BPM bound for beat tracking (`58`–`98`).
    pub min_bpm: u16,
    /// Maximum BPM bound for beat tracking (`115`–`195`).
    pub max_bpm: u16,
    /// Target playback reference loudness in LUFS for DJ `AutoGain` (default `-14.0 LUFS`).
    pub target_lufs: f32,
    /// Shared STFT frame rate in frames/second (`50` or `100`, default `100`).
    pub stft_fps: u16,
    /// Optional explicit track identifier for single-track [`analyze_decoder`] calls.
    pub track_id: Option<TrackId>,
    /// Optional ANLZ `PPTH` audio path for single-track [`analyze_decoder`] calls.
    pub audio_path: Option<String>,
    /// Optional persistent `CoreML`/ONNX beat/downbeat model configuration.
    /// When `None`, `opendj-analyzer` uses its 100% offline [`DspBeatTracker`].
    pub onnx_beat: Option<OnnxBeatConfig>,
}

/// Alias for [`AnalysisConfig`].
pub type AnalyzeConfig = AnalysisConfig;

impl Default for AnalysisConfig {
    fn default() -> Self {
        Self {
            beat_mode: BeatAnalysisMode::Normal,
            dsp_workers: 0,
            min_bpm: 68,
            max_bpm: 135,
            target_lufs: DEFAULT_TARGET_LUFS,
            stft_fps: DEFAULT_STFT_FPS,
            track_id: None,
            audio_path: None,
            onnx_beat: None,
        }
    }
}

impl AnalysisConfig {
    /// Resolves the effective bounded CPU worker count (`dsp_workers` when non-zero, otherwise
    /// `std::thread::available_parallelism()`, falling back to `rayon::current_num_threads()`).
    #[must_use]
    pub fn effective_workers(&self) -> usize {
        if self.dsp_workers > 0 {
            self.dsp_workers
        } else {
            std::thread::available_parallelism()
                .map_or_else(|_| rayon::current_num_threads().max(1), NonZeroUsize::get)
        }
    }
}

/// Returns the preferred ONNX Runtime execution provider name for this target platform.
#[must_use]
pub const fn preferred_ml_provider() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "CoreML"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "CPU"
    }
}

/// Constructs a bounded work-queue channel for the single-pass DSP-to-ML batch pipeline.
#[must_use]
pub fn bounded_pipeline_channel<T>(
    capacity: usize,
) -> (crossbeam_channel::Sender<T>, crossbeam_channel::Receiver<T>) {
    crossbeam_channel::bounded(capacity.max(1))
}

/// Returns `true` when `ort` `CoreML` execution provider support is compiled into this binary.
#[must_use]
pub fn ml_provider_compiled() -> bool {
    #[cfg(target_os = "macos")]
    {
        let _ep = ort::ep::CoreML::default();
        true
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ep = ort::ep::CPU::default();
        false
    }
}

/// Plans a forward `f32` FFT of length `len` using `rustfft`.
#[must_use]
pub fn plan_fft_forward(len: usize) -> Arc<dyn Fft<f32>> {
    let mut planner = FftPlanner::<f32>::new();
    planner.plan_fft_forward(len.max(1))
}

/// Computes the sum of squared samples using portable 4-lane SIMD (`wide::f32x4`).
#[must_use]
pub fn sum_of_squares_simd(samples: &[f32]) -> f32 {
    let (chunks, rem) = samples.as_chunks::<4>();
    let mut acc = f32x4::ZERO;
    for &lane in chunks {
        let v = f32x4::from(lane);
        acc += v * v;
    }
    let simd_sum: f32 = acc.to_array().into_iter().sum();
    let tail_sum: f32 = rem.iter().map(|&x| x * x).sum();
    simd_sum + tail_sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analysis_config_and_simd_fft_ort_deps_work() {
        let cfg = AnalysisConfig::default();
        assert_eq!(cfg.beat_mode, BeatAnalysisMode::Normal);
        assert!(cfg.effective_workers() >= 1);

        let (tx, rx) = bounded_pipeline_channel::<u32>(4);
        assert!(tx.send(42).is_ok());
        assert_eq!(rx.recv().ok(), Some(42));

        let _compiled = ml_provider_compiled();
        assert_ne!(preferred_ml_provider(), "");

        assert!((sum_of_squares_simd(&[1.0, 2.0, 3.0, 4.0, 5.0]) - 55.0).abs() < 1e-6);
        assert_eq!(plan_fft_forward(64).len(), 64);
    }
}
