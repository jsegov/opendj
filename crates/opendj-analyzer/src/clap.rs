//! Stage-2 background `LAION-CLAP` (`laion/larger_clap_music`, Apache-2.0) multi-scope audio
//! embedding extraction, `64`-bin Slaney log-Mel spectrogram frontend (`48 kHz`, `n_fft = 1024`,
//! `hop = 480`, `50–14,000 Hz`, `repeatpad`), causal Stage-1 phrase-window selection, SHA-256
//! `models/manifest.json` verification, pure-Rust `RoBERTa` byte-level BPE tokenizer, lazy-loaded
//! idle-evicting text encoder, and deterministic [`MockClapBackend`] for zero-network CI testing.
//!
//! **Peak Worker RAM Invariant (`<8 MB/worker`):** [`Stage2Embedder`] seeks directly to the 3–4
//! selected 10-second phrase windows (`Intro`, `Body`, optional `Breakdown`, `Outro`) using a
//! single reusable `480,000`-sample (`~1.92 MB`) mono buffer and `32 KB` decode chunk, never
//! decoding full tracks into RAM.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use opendj_core::{EmbeddingScope, PhraseLabel, TrackPhrase};
use opendj_decode::{AudioDecoder, DecodeError, DecodedChunk};
#[cfg(feature = "ffmpeg")]
use opendj_decode::{DecodeOptions, FfmpegDecoder};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Canonical Stage-2 `LAION-CLAP` music model identifier persisted in `track_embeddings.model_id`.
pub const CLAP_MODEL_ID: &str = "laion_clap_music_v1";

/// Required audio sample rate in Hz for `laion/larger_clap_music` (`48 kHz`).
pub const CLAP_SAMPLE_RATE_HZ: u32 = 48_000;

/// Exact 10.0-second analysis window length in samples at `48 kHz` (`480,000` samples).
pub const CLAP_WINDOW_SAMPLES: usize = 480_000;

/// Output embedding dimensionality for `laion/larger_clap_music` (`512` floats).
pub const CLAP_EMBEDDING_DIMS: usize = 512;

/// Idle eviction timeout in seconds for the lazy-loaded CLAP text encoder session (`120 s`).
pub const CLAP_TEXT_IDLE_EVICT_SECS: u64 = 120;

/// Number of Mel frequency bins for `laion/larger_clap_music` (`64`).
pub const CLAP_N_MELS: usize = 64;

/// STFT FFT size in samples for `laion/larger_clap_music` (`1024`).
pub const CLAP_N_FFT: usize = 1_024;

/// STFT hop length in samples (`480` = `10.0 ms` at `48 kHz`).
pub const CLAP_HOP_LENGTH: usize = 480;

/// Minimum Mel filterbank frequency in Hz (`50 Hz`).
pub const CLAP_FMIN_HZ: f64 = 50.0;

/// Maximum Mel filterbank frequency in Hz (`14,000 Hz`).
pub const CLAP_FMAX_HZ: f64 = 14_000.0;

/// Exact centered STFT frame count produced for a `480,000`-sample window (`480_000 / 480 + 1`).
pub const CLAP_MEL_FRAMES: usize = 1_001;

/// Maximum `RoBERTa` text token sequence length (including BOS/EOS) for `LAION-CLAP` (`77`).
pub const CLAP_MAX_TEXT_TOKENS: usize = 77;

/// Canonical ONNX audio encoder filename referenced by `models/manifest.json`.
pub const CLAP_AUDIO_MODEL_FILENAME: &str = "clap_music_audio_fp16.onnx";

/// Canonical ONNX text encoder filename referenced by `models/manifest.json`.
pub const CLAP_TEXT_MODEL_FILENAME: &str = "clap_music_text_fp16.onnx";

/// Canonical manifest filename inside the local CLAP models directory.
pub const CLAP_MANIFEST_FILENAME: &str = "manifest.json";

/// Target phrase window duration in milliseconds (`10,000 ms` = `10.0 s`).
const CLAP_WINDOW_MS: u64 = 10_000;

/// Convenience result alias for Stage-2 CLAP operations.
pub type ClapResult<T> = std::result::Result<T, ClapError>;

/// Errors returned during Stage-2 CLAP model verification, feature extraction, tokenization, or
/// ONNX/CoreML inference.
#[derive(Debug, Error)]
pub enum ClapError {
    /// One or more required CLAP ONNX model weights are not installed on disk.
    #[error("CLAP model weights not installed (missing: {})", format_missing_paths(.missing))]
    ModelsNotInstalled {
        /// Absolute or relative paths of missing model artifact files.
        missing: Vec<PathBuf>,
    },

    /// `models/manifest.json` is malformed or fails schema validation.
    #[error("invalid CLAP model manifest: {0}")]
    ManifestInvalid(String),

    /// SHA-256 checksum of an installed CLAP model artifact did not match `manifest.json`.
    #[error("SHA-256 checksum mismatch for '{file}': expected {expected}, got {actual}")]
    ChecksumMismatch {
        /// Artifact filename or path.
        file: String,
        /// Expected lowercase hex SHA-256 digest from manifest.
        expected: String,
        /// Observed lowercase hex SHA-256 digest computed from disk.
        actual: String,
    },

    /// `RoBERTa` BPE vocabulary/merges parsing or tokenization failed.
    #[error("CLAP tokenizer error: {0}")]
    TokenizerError(String),

    /// ONNX Runtime / `CoreML` session creation or inference failed.
    #[error("CLAP inference error: {0}")]
    InferenceError(String),

    /// Caller supplied invalid audio, sample rate, window, or tensor dimensions.
    #[error("invalid CLAP input: {0}")]
    InvalidInput(String),

    /// Underlying audio decoder error while seeking or reading phrase windows.
    #[error("audio decode error: {0}")]
    Decode(#[from] DecodeError),

    /// Filesystem I/O error while reading model files or manifests.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON parse error while loading manifests or `vocab.json`.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

fn format_missing_paths(paths: &[PathBuf]) -> String {
    paths
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

// =============================================================================
// 1. Exact `laion/larger_clap_music` 64-bin Mel Spectrogram + `repeatpad`
// =============================================================================

/// Contiguous row-major `[frames, n_mels]` (`1001 × 64`) log-Mel spectrogram tensor ready for
/// `laion/larger_clap_music` audio encoding.
#[derive(Debug, Clone, PartialEq)]
pub struct ClapMelTensor {
    /// Row-major `f32` log-Mel values (`10 * log10(max(power, 1e-10))`), length `frames * n_mels`.
    pub data: Vec<f32>,
    /// Number of time frames (`1001` for a standard 10 s window at `48 kHz` / `hop = 480`).
    pub frames: usize,
    /// Number of Mel bins (`64`).
    pub n_mels: usize,
    /// Audio sample rate in Hz (`48_000`).
    pub sample_rate_hz: u32,
}

impl ClapMelTensor {
    /// Returns the `n_mels`-element slice for time frame `frame_idx`.
    #[must_use]
    pub fn frame(&self, frame_idx: usize) -> Option<&[f32]> {
        if frame_idx >= self.frames || self.n_mels == 0 {
            return None;
        }
        let start = frame_idx * self.n_mels;
        self.data.get(start..start + self.n_mels)
    }
}

/// Applies exact `LAION-CLAP` `repeatpad` window sizing to `samples`:
/// - If `samples.len() >= target_len`, truncates cleanly to `&samples[..target_len]`.
/// - If `0 < samples.len() < target_len`, repeats whole copies of `samples` (`target_len / len`
///   times) and right-pads the remaining tail with `0.0` up to `target_len`.
/// - If `samples.is_empty()`, returns `target_len` zeros.
#[must_use]
pub fn repeatpad_window(samples: &[f32], target_len: usize) -> Vec<f32> {
    if target_len == 0 {
        return Vec::new();
    }
    if samples.is_empty() {
        return vec![0.0_f32; target_len];
    }
    if samples.len() >= target_len {
        return samples[..target_len].to_vec();
    }

    let n_repeats = target_len / samples.len();
    let mut out = Vec::with_capacity(target_len);
    for _ in 0..n_repeats {
        out.extend_from_slice(samples);
    }
    out.resize(target_len, 0.0_f32);
    out
}

/// Sparse triangular Slaney Mel filter band covering `start_bin..start_bin + weights.len()`.
#[derive(Debug, Clone)]
struct SlaneyMelBand {
    start_bin: usize,
    weights: Vec<f32>,
}

/// Zero-`unsafe` exact `laion/larger_clap_music` 64-bin Mel spectrogram extractor
/// (`48 kHz`, `n_fft = 1024`, `hop = 480`, `50–14,000 Hz`, periodic Hann window, `repeatpad`).
pub struct ClapMelExtractor {
    half_fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    twiddles: Vec<Complex<f32>>,
    mel_bands: Vec<SlaneyMelBand>,
}

impl std::fmt::Debug for ClapMelExtractor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClapMelExtractor")
            .field("sample_rate_hz", &CLAP_SAMPLE_RATE_HZ)
            .field("n_fft", &CLAP_N_FFT)
            .field("hop_length", &CLAP_HOP_LENGTH)
            .field("n_mels", &self.mel_bands.len())
            .finish_non_exhaustive()
    }
}

impl Default for ClapMelExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl ClapMelExtractor {
    /// Precomputes the `1024`-pt real-FFT plan (`512`-pt half-complex packing), periodic Hann
    /// window, twiddle factors, and `64`-bin Slaney area-normalized Mel filterbank (`50–14,000 Hz`).
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn new() -> Self {
        let n_fft = CLAP_N_FFT;
        let half_n = n_fft / 2;

        let mut planner = FftPlanner::<f32>::new();
        let half_fft = planner.plan_fft_forward(half_n);

        // Periodic Hann window: 0.5 * (1 - cos(2*pi*i / N)).
        let mut window = Vec::with_capacity(n_fft);
        for i in 0..n_fft {
            let phase = (2.0 * PI * (i as f64)) / (n_fft as f64);
            window.push((0.5 * (1.0 - phase.cos())) as f32);
        }

        // Twiddle factors W_N^k = exp(-j * 2*pi*k / N) for real-FFT unpack.
        let mut twiddles = Vec::with_capacity(half_n);
        for k in 0..half_n {
            let angle = -2.0 * PI * (k as f64) / (n_fft as f64);
            let (s, c) = angle.sin_cos();
            twiddles.push(Complex::new(c as f32, s as f32));
        }

        let mel_bands = build_slaney_mel_filterbank(
            n_fft,
            CLAP_SAMPLE_RATE_HZ,
            CLAP_N_MELS,
            CLAP_FMIN_HZ,
            CLAP_FMAX_HZ,
        );

        Self {
            half_fft,
            window,
            twiddles,
            mel_bands,
        }
    }

    /// Extracts a `[1001, 64]` log-Mel spectrogram from mono `48 kHz` `f32` audio samples,
    /// applying `repeatpad` up to `480,000` samples (`10.0 s`) and centered reflection padding.
    ///
    /// # Errors
    /// Returns [`ClapError::InvalidInput`] if `mono_48k` is empty.
    pub fn extract(&self, mono_48k: &[f32]) -> ClapResult<ClapMelTensor> {
        if mono_48k.is_empty() {
            return Err(ClapError::InvalidInput(
                "cannot extract CLAP Mel spectrogram from empty PCM slice".to_owned(),
            ));
        }

        let sized = repeatpad_window(mono_48k, CLAP_WINDOW_SAMPLES);
        let pad = CLAP_N_FFT / 2;
        let padded_len = sized.len() + 2 * pad;
        let mut padded = Vec::with_capacity(padded_len);

        // Center reflect padding (matching `librosa.stft(..., center=True, pad_mode="reflect")`).
        for i in (1..=pad).rev() {
            let src_idx = i.min(sized.len() - 1);
            padded.push(sized[src_idx]);
        }
        padded.extend_from_slice(&sized);
        for i in 1..=pad {
            let src_idx = sized.len().saturating_sub(1 + i);
            padded.push(sized[src_idx]);
        }

        let n_frames = (padded.len() - CLAP_N_FFT) / CLAP_HOP_LENGTH + 1;
        let half_n = CLAP_N_FFT / 2;
        let scratch_len = self.half_fft.get_inplace_scratch_len();
        let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); half_n];
        let mut fft_scratch = vec![Complex::new(0.0_f32, 0.0_f32); scratch_len];
        let mut power_spec = vec![0.0_f32; half_n + 1];
        let mut out = Vec::with_capacity(n_frames * CLAP_N_MELS);

        for frame_idx in 0..n_frames {
            let offset = frame_idx * CLAP_HOP_LENGTH;
            let frame = &padded[offset..offset + CLAP_N_FFT];

            // Pack real samples into half-size complex FFT buffer.
            for i in 0..half_n {
                let re = frame[2 * i] * self.window[2 * i];
                let im = frame[2 * i + 1] * self.window[2 * i + 1];
                fft_buf[i] = Complex::new(re, im);
            }

            self.half_fft
                .process_with_scratch(&mut fft_buf, &mut fft_scratch);

            // Unpack N/2 + 1 power spectrum bins |X[k]|^2.
            let z0 = fft_buf[0];
            let dc = z0.re + z0.im;
            let nyq = z0.re - z0.im;
            power_spec[0] = dc * dc;
            power_spec[half_n] = nyq * nyq;

            for k in 1..half_n {
                let z_pos = fft_buf[k];
                let z_neg_conj = fft_buf[half_n - k].conj();
                let even_part = (z_pos + z_neg_conj) * 0.5;
                let diff_part = (z_pos - z_neg_conj) * 0.5;
                let odd_part = Complex::new(diff_part.im, -diff_part.re);
                let xk = even_part + self.twiddles[k] * odd_part;
                power_spec[k] = xk.norm_sqr();
            }

            // Apply sparse 64-bin Slaney Mel filterbank -> 10 * log10(max(energy, 1e-10)).
            for band in &self.mel_bands {
                let mut energy = 0.0_f32;
                let slice = &power_spec[band.start_bin..band.start_bin + band.weights.len()];
                for (&p, &w) in slice.iter().zip(&band.weights) {
                    energy = p.mul_add(w, energy);
                }
                let log_db = 10.0_f32 * energy.max(1e-10_f32).log10();
                out.push(log_db);
            }
        }

        Ok(ClapMelTensor {
            data: out,
            frames: n_frames,
            n_mels: CLAP_N_MELS,
            sample_rate_hz: CLAP_SAMPLE_RATE_HZ,
        })
    }

    /// Returns the center frequencies (Hz) of the 64 Slaney Mel bands (`50..14,000 Hz`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mel_center_frequencies_hz() -> Vec<f64> {
        let min_mel = hz_to_mel_slaney(CLAP_FMIN_HZ);
        let max_mel = hz_to_mel_slaney(CLAP_FMAX_HZ);
        let step = (max_mel - min_mel) / ((CLAP_N_MELS + 1) as f64);
        (1..=CLAP_N_MELS)
            .map(|i| mel_to_hz_slaney(min_mel + step * (i as f64)))
            .collect()
    }
}

/// Slaney Mel scale (matching `librosa.hz_to_mel(..., htk=False)`): linear below `1,000 Hz`,
/// logarithmic above `1,000 Hz`.
fn hz_to_mel_slaney(hz: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    const LOGSTEP: f64 = 0.068_751_777_420_949_12; // ln(6.4) / 27.0

    if hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / LOGSTEP
    } else {
        hz / F_SP
    }
}

/// Inverse Slaney Mel scale (matching `librosa.mel_to_hz(..., htk=False)`).
fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1_000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    const LOGSTEP: f64 = 0.068_751_777_420_949_12;

    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (LOGSTEP * (mel - MIN_LOG_MEL)).exp()
    } else {
        mel * F_SP
    }
}

/// Builds a sparse area-normalized (`norm="slaney"`) triangular Mel filterbank matching
/// `librosa.filters.mel(sr=48000, n_fft=1024, n_mels=64, fmin=50, fmax=14000, htk=False)`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn build_slaney_mel_filterbank(
    n_fft: usize,
    sample_rate_hz: u32,
    n_mels: usize,
    fmin_hz: f64,
    fmax_hz: f64,
) -> Vec<SlaneyMelBand> {
    let n_bins = n_fft / 2 + 1;
    let sr = f64::from(sample_rate_hz);
    let nyquist = sr * 0.5;
    let clamped_fmax = fmax_hz.min(nyquist);

    let min_mel = hz_to_mel_slaney(fmin_hz);
    let max_mel = hz_to_mel_slaney(clamped_fmax);
    let mut mel_hz = Vec::with_capacity(n_mels + 2);
    for i in 0..=(n_mels + 1) {
        let frac = (i as f64) / ((n_mels + 1) as f64);
        mel_hz.push(mel_to_hz_slaney(min_mel + frac * (max_mel - min_mel)));
    }

    let fft_freqs: Vec<f64> = (0..n_bins)
        .map(|k| (k as f64) * sr / (n_fft as f64))
        .collect();

    let mut bands = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let f_left = mel_hz[m];
        let f_center = mel_hz[m + 1];
        let f_right = mel_hz[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-9);

        let mut start_bin = None;
        let mut weights = Vec::new();

        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - f_left) / (f_center - f_left).max(1e-9);
            let upper = (f_right - freq) / (f_right - f_center).max(1e-9);
            let w = lower.min(upper).max(0.0) * enorm;
            if w > 0.0 {
                if start_bin.is_none() {
                    start_bin = Some(k);
                }
                weights.push(w as f32);
            } else if start_bin.is_some() {
                break;
            }
        }

        if let Some(sb) = start_bin {
            bands.push(SlaneyMelBand {
                start_bin: sb,
                weights,
            });
        } else {
            // Fallback nearest single FFT bin for narrow low-frequency triangles.
            let nearest = ((f_center * (n_fft as f64) / sr).round() as usize).min(n_bins - 1);
            bands.push(SlaneyMelBand {
                start_bin: nearest,
                weights: vec![enorm as f32],
            });
        }
    }
    bands
}

// =============================================================================
// 2. Causal Stage-1 Phrase Window Selection (3–4 × 10 s Windows)
// =============================================================================

/// Selected 10-second seek window derived from Stage-1 `track_phrases` (or duration fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClapPhraseWindow {
    /// Target embedding scope (`Intro`, `Body`, `Breakdown`, or `Outro`).
    pub scope: EmbeddingScope,
    /// Window start timestamp in milliseconds.
    pub start_ms: u64,
    /// Window end timestamp in milliseconds (`<= start_ms + 10_000`).
    pub end_ms: u64,
    /// Zero-based seek frame at `48,000 Hz`.
    pub start_frame_48k: u64,
    /// Target frames to decode at `48,000 Hz` (`<= CLAP_WINDOW_SAMPLES`).
    pub length_frames_48k: usize,
}

impl ClapPhraseWindow {
    /// Constructs a [`ClapPhraseWindow`] clamped to `[0, duration_ms]` and `<= 10.0 s`.
    #[must_use]
    pub fn from_ms(scope: EmbeddingScope, start_ms: u64, end_ms: u64) -> Self {
        let clamped_end = end_ms.min(start_ms.saturating_add(CLAP_WINDOW_MS));
        let span_ms = clamped_end.saturating_sub(start_ms);
        let start_frame_48k = start_ms.saturating_mul(u64::from(CLAP_SAMPLE_RATE_HZ)) / 1_000;
        let frames_u64 = span_ms.saturating_mul(u64::from(CLAP_SAMPLE_RATE_HZ)) / 1_000;
        let length_frames_48k = usize::try_from(frames_u64)
            .unwrap_or(CLAP_WINDOW_SAMPLES)
            .min(CLAP_WINDOW_SAMPLES);
        Self {
            scope,
            start_ms,
            end_ms: clamped_end,
            start_frame_48k,
            length_frames_48k,
        }
    }
}

/// Picks a `<= 10 s` window inside `[p_start, p_end]` according to alignment (`0` = early intro
/// bias, `1` = centered body/breakdown, `2` = trailing outro bias).
fn window_inside_phrase(
    scope: EmbeddingScope,
    p_start: u64,
    p_end: u64,
    duration_ms: u64,
    align: u8,
) -> ClapPhraseWindow {
    let eff_end = if duration_ms > 0 {
        p_end.min(duration_ms)
    } else {
        p_end
    };
    let eff_start = p_start.min(eff_end);
    let span = eff_end.saturating_sub(eff_start);

    if span <= CLAP_WINDOW_MS {
        return ClapPhraseWindow::from_ms(scope, eff_start, eff_end);
    }

    let excess = span - CLAP_WINDOW_MS;
    let start_ms = match align {
        0 => eff_start + (excess / 4),
        2 => eff_end.saturating_sub(CLAP_WINDOW_MS),
        _ => eff_start + (excess / 2),
    };
    ClapPhraseWindow::from_ms(scope, start_ms, start_ms + CLAP_WINDOW_MS)
}

/// Causally selects 3–4 × 10-second windows (`Intro`, `Body`, optional `Breakdown`, `Outro`) from
/// Stage-1 `track_phrases` so audio decode seeks only those windows (`<8 MB/worker` RAM).
///
/// Gracefully falls back to proportional track-duration windows (`0%`, `50%`, `end - 10s`) when
/// `phrases` is empty.
#[must_use]
pub fn select_clap_phrase_windows(
    phrases: &[TrackPhrase],
    duration_ms: u64,
) -> Vec<ClapPhraseWindow> {
    if phrases.is_empty() {
        if duration_ms == 0 {
            return Vec::new();
        }
        let intro_end = duration_ms.min(CLAP_WINDOW_MS);
        let body_start = duration_ms.saturating_sub(CLAP_WINDOW_MS) / 2;
        let body_end = body_start.saturating_add(CLAP_WINDOW_MS).min(duration_ms);
        let outro_start = duration_ms.saturating_sub(CLAP_WINDOW_MS);
        return vec![
            ClapPhraseWindow::from_ms(EmbeddingScope::Intro, 0, intro_end),
            ClapPhraseWindow::from_ms(EmbeddingScope::Body, body_start, body_end),
            ClapPhraseWindow::from_ms(EmbeddingScope::Outro, outro_start, duration_ms),
        ];
    }

    let eff_duration = duration_ms.max(
        phrases
            .iter()
            .map(|p| u64::from(p.end_ms))
            .max()
            .unwrap_or(0),
    );

    // 1. Intro: earliest `Intro` phrase, else first phrase.
    let intro_phrase = phrases
        .iter()
        .find(|p| p.label == PhraseLabel::Intro)
        .unwrap_or(&phrases[0]);
    let intro_win = window_inside_phrase(
        EmbeddingScope::Intro,
        u64::from(intro_phrase.start_ms),
        u64::from(intro_phrase.end_ms),
        eff_duration,
        0,
    );

    // 2. Body: highest-energy main-section phrase (`Drop`/`Groove`/`Verse`/`Buildup`), else max energy overall.
    let body_phrase = phrases
        .iter()
        .filter(|p| {
            matches!(
                p.label,
                PhraseLabel::Drop | PhraseLabel::Groove | PhraseLabel::Verse | PhraseLabel::Buildup
            )
        })
        .max_by_key(|p| {
            let priority = match p.label {
                PhraseLabel::Drop => 2_u8,
                PhraseLabel::Groove => 1_u8,
                _ => 0_u8,
            };
            (p.energy, priority, p.end_ms.saturating_sub(p.start_ms))
        })
        .or_else(|| {
            phrases
                .iter()
                .max_by_key(|p| (p.energy, p.end_ms.saturating_sub(p.start_ms)))
        })
        .unwrap_or(&phrases[0]);
    let body_win = window_inside_phrase(
        EmbeddingScope::Body,
        u64::from(body_phrase.start_ms),
        u64::from(body_phrase.end_ms),
        eff_duration,
        1,
    );

    // 3. Optional Breakdown: longest / lowest-energy `Breakdown` phrase if present.
    let breakdown_win = phrases
        .iter()
        .filter(|p| p.label == PhraseLabel::Breakdown)
        .max_by_key(|p| {
            (
                p.end_ms.saturating_sub(p.start_ms),
                100_u8.saturating_sub(p.energy),
            )
        })
        .map(|bp| {
            window_inside_phrase(
                EmbeddingScope::Breakdown,
                u64::from(bp.start_ms),
                u64::from(bp.end_ms),
                eff_duration,
                1,
            )
        });

    // 4. Outro: last `Outro` phrase, else final phrase.
    let outro_phrase = phrases
        .iter()
        .rev()
        .find(|p| p.label == PhraseLabel::Outro)
        .unwrap_or(&phrases[phrases.len() - 1]);
    let outro_win = window_inside_phrase(
        EmbeddingScope::Outro,
        u64::from(outro_phrase.start_ms),
        u64::from(outro_phrase.end_ms),
        eff_duration,
        2,
    );

    let mut windows = Vec::with_capacity(4);
    windows.push(intro_win);
    windows.push(body_win);
    if let Some(bd) = breakdown_win {
        windows.push(bd);
    }
    windows.push(outro_win);
    windows
}

// =============================================================================
// 3. `models/manifest.json` & SHA-256 Artifact Verification
// =============================================================================

/// Single versioned model artifact entry in `models/manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClapModelArtifact {
    /// Filename relative to the models directory (e.g. `"clap_music_audio_fp16.onnx"`).
    pub filename: String,
    /// Expected 64-character hex SHA-256 digest.
    pub sha256: String,
    /// Optional expected file size in bytes.
    #[serde(default)]
    pub size_bytes: Option<u64>,
    /// Optional download mirror URL.
    #[serde(default)]
    pub url: Option<String>,
}

/// Verified on-disk paths resolved from [`ClapModelManifest::verify_directory`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedClapModelPaths {
    /// Verified path to `clap_music_audio_fp16.onnx`.
    pub audio_model: PathBuf,
    /// Verified path to `clap_music_text_fp16.onnx`.
    pub text_model: PathBuf,
    /// Optional verified path to `RoBERTa` `vocab.json`.
    pub tokenizer_vocab: Option<PathBuf>,
    /// Optional verified path to `RoBERTa` `merges.txt`.
    pub tokenizer_merges: Option<PathBuf>,
}

/// Canonical `models/manifest.json` schema describing installed Apache-2.0 `LAION-CLAP` weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClapModelManifest {
    /// Manifest format version (currently `1`).
    pub schema_version: u32,
    /// Canonical model ID (`"laion_clap_music_v1"`).
    pub model_id: String,
    /// SPDX license expression (`"Apache-2.0"`).
    pub license: String,
    /// Embedding dimensionality (`512`).
    pub embedding_dims: usize,
    /// Audio encoder ONNX artifact (`clap_music_audio_fp16.onnx`).
    pub audio_encoder: ClapModelArtifact,
    /// Lazy-loaded text encoder ONNX artifact (`clap_music_text_fp16.onnx`).
    pub text_encoder: ClapModelArtifact,
    /// Optional `RoBERTa` tokenizer `vocab.json` artifact.
    #[serde(default)]
    pub tokenizer_vocab: Option<ClapModelArtifact>,
    /// Optional `RoBERTa` tokenizer `merges.txt` artifact.
    #[serde(default)]
    pub tokenizer_merges: Option<ClapModelArtifact>,
}

impl ClapModelManifest {
    /// Loads and validates a [`ClapModelManifest`] from disk (`models/manifest.json`).
    ///
    /// # Errors
    /// Returns [`ClapError::ModelsNotInstalled`] if `path` does not exist, or
    /// [`ClapError::Json`] / [`ClapError::ManifestInvalid`] if malformed.
    pub fn load_from_file(path: impl AsRef<Path>) -> ClapResult<Self> {
        let path_ref = path.as_ref();
        if !path_ref.exists() {
            return Err(ClapError::ModelsNotInstalled {
                missing: vec![path_ref.to_path_buf()],
            });
        }
        let raw = std::fs::read_to_string(path_ref)?;
        Self::from_json_str(&raw)
    }

    /// Parses and validates a [`ClapModelManifest`] from JSON text.
    ///
    /// # Errors
    /// Returns [`ClapError::Json`] or [`ClapError::ManifestInvalid`] on schema violations.
    pub fn from_json_str(json: &str) -> ClapResult<Self> {
        let manifest: Self = serde_json::from_str(json)?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Serializes this manifest to pretty-printed JSON.
    ///
    /// # Errors
    /// Returns [`ClapError::Json`] if serialization fails.
    pub fn to_json_pretty(&self) -> ClapResult<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Validates manifest invariants (schema version, model ID, dims, SHA-256 hex syntax, and
    /// path-traversal hygiene).
    ///
    /// # Errors
    /// Returns [`ClapError::ManifestInvalid`] if any field is invalid.
    pub fn validate(&self) -> ClapResult<()> {
        if self.schema_version != 1 {
            return Err(ClapError::ManifestInvalid(format!(
                "unsupported manifest schema_version {}",
                self.schema_version
            )));
        }
        if self.model_id.trim().is_empty() {
            return Err(ClapError::ManifestInvalid(
                "model_id must not be empty".to_owned(),
            ));
        }
        if self.embedding_dims != CLAP_EMBEDDING_DIMS {
            return Err(ClapError::ManifestInvalid(format!(
                "expected embedding_dims == {CLAP_EMBEDDING_DIMS}, got {}",
                self.embedding_dims
            )));
        }
        validate_artifact_meta(&self.audio_encoder)?;
        validate_artifact_meta(&self.text_encoder)?;
        if let Some(ref v) = self.tokenizer_vocab {
            validate_artifact_meta(v)?;
        }
        if let Some(ref m) = self.tokenizer_merges {
            validate_artifact_meta(m)?;
        }
        Ok(())
    }

    /// Verifies presence and exact SHA-256 digests of all artifacts inside `models_dir`.
    ///
    /// # Errors
    /// - Returns [`ClapError::ModelsNotInstalled`] if any required artifact file is missing.
    /// - Returns [`ClapError::ChecksumMismatch`] if any file's SHA-256 differs from the manifest.
    pub fn verify_directory(
        &self,
        models_dir: impl AsRef<Path>,
    ) -> ClapResult<VerifiedClapModelPaths> {
        self.validate()?;
        let dir = models_dir.as_ref();

        let audio_path = dir.join(&self.audio_encoder.filename);
        let text_path = dir.join(&self.text_encoder.filename);
        let vocab_path = self.tokenizer_vocab.as_ref().map(|a| dir.join(&a.filename));
        let merges_path = self
            .tokenizer_merges
            .as_ref()
            .map(|a| dir.join(&a.filename));

        let mut missing = Vec::new();
        if !audio_path.exists() {
            missing.push(audio_path.clone());
        }
        if !text_path.exists() {
            missing.push(text_path.clone());
        }
        if let Some(ref p) = vocab_path
            && !p.exists()
        {
            missing.push(p.clone());
        }
        if let Some(ref p) = merges_path
            && !p.exists()
        {
            missing.push(p.clone());
        }
        if !missing.is_empty() {
            return Err(ClapError::ModelsNotInstalled { missing });
        }

        verify_model_file(&audio_path, &self.audio_encoder.sha256)?;
        verify_model_file(&text_path, &self.text_encoder.sha256)?;
        if let (Some(art), Some(path)) = (&self.tokenizer_vocab, &vocab_path) {
            verify_model_file(path, &art.sha256)?;
        }
        if let (Some(art), Some(path)) = (&self.tokenizer_merges, &merges_path) {
            verify_model_file(path, &art.sha256)?;
        }

        Ok(VerifiedClapModelPaths {
            audio_model: audio_path,
            text_model: text_path,
            tokenizer_vocab: vocab_path,
            tokenizer_merges: merges_path,
        })
    }
}

fn validate_artifact_meta(art: &ClapModelArtifact) -> ClapResult<()> {
    if art.filename.trim().is_empty()
        || art.filename.contains("..")
        || art.filename.contains('/')
        || art.filename.contains('\\')
    {
        return Err(ClapError::ManifestInvalid(format!(
            "invalid artifact filename '{}'",
            art.filename
        )));
    }
    if !is_valid_sha256_hex(&art.sha256) {
        return Err(ClapError::ManifestInvalid(format!(
            "artifact '{}' sha256 must be 64 hex characters",
            art.filename
        )));
    }
    Ok(())
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Streams a file in 64 KB chunks and returns its lowercase hexadecimal SHA-256 digest.
///
/// # Errors
/// Returns [`ClapError::Io`] if opening or reading `path` fails.
pub fn compute_file_sha256_hex(path: impl AsRef<Path>) -> ClapResult<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Verifies that `path` exists and its streaming SHA-256 digest matches `expected_sha256`
/// (case-insensitive 64-char hex).
///
/// # Errors
/// - Returns [`ClapError::ManifestInvalid`] if `expected_sha256` is not 64 hex digits.
/// - Returns [`ClapError::ModelsNotInstalled`] if `path` does not exist.
/// - Returns [`ClapError::ChecksumMismatch`] if the computed digest differs.
pub fn verify_model_file(path: impl AsRef<Path>, expected_sha256: &str) -> ClapResult<()> {
    let path_ref = path.as_ref();
    if !is_valid_sha256_hex(expected_sha256) {
        return Err(ClapError::ManifestInvalid(format!(
            "expected SHA-256 must be 64 hex characters, got '{expected_sha256}'"
        )));
    }
    if !path_ref.exists() {
        return Err(ClapError::ModelsNotInstalled {
            missing: vec![path_ref.to_path_buf()],
        });
    }
    let expected = expected_sha256.to_ascii_lowercase();
    let actual = compute_file_sha256_hex(path_ref)?;
    if actual != expected {
        return Err(ClapError::ChecksumMismatch {
            file: path_ref.display().to_string(),
            expected,
            actual,
        });
    }
    Ok(())
}

// =============================================================================
// 4. Pure-Rust `RoBERTa` Byte-Level BPE Tokenizer (`max_len = 77`)
// =============================================================================

/// Standard `RoBERTa` special token IDs (`<s>`, `<pad>`, `</s>`, `<unk>`).
pub const ROBERTA_BOS_TOKEN_ID: i64 = 0;
/// `RoBERTa` `<pad>` token ID.
pub const ROBERTA_PAD_TOKEN_ID: i64 = 1;
/// `RoBERTa` `</s>` end-of-sequence token ID.
pub const ROBERTA_EOS_TOKEN_ID: i64 = 2;
/// `RoBERTa` `<unk>` unknown token ID.
pub const ROBERTA_UNK_TOKEN_ID: i64 = 3;

/// Encoded fixed-length `RoBERTa` token sequence ready for CLAP text ONNX inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizedText {
    /// Fixed-length token IDs (`len == max_len`), framed with BOS/EOS and right-padded with PAD.
    pub input_ids: Vec<i64>,
    /// Binary attention mask (`1` for active tokens incl. BOS/EOS, `0` for PAD), `len == max_len`.
    pub attention_mask: Vec<i64>,
    /// Count of non-padding tokens (including BOS and EOS).
    pub token_count: usize,
}

/// Pure-Rust byte-level `RoBERTa` BPE tokenizer supporting standard `HuggingFace` `vocab.json` +
/// `merges.txt` as well as a built-in minimal music vocabulary for offline unit tests.
#[derive(Debug, Clone)]
pub struct RobertaBpeTokenizer {
    vocab: HashMap<String, i64>,
    merges: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    bos_token_id: i64,
    pad_token_id: i64,
    eos_token_id: i64,
    unk_token_id: i64,
    max_len: usize,
}

impl RobertaBpeTokenizer {
    /// Loads a `RoBERTa` BPE tokenizer from `vocab.json` and `merges.txt` on disk.
    ///
    /// # Errors
    /// Returns [`ClapError::Io`], [`ClapError::Json`], or [`ClapError::TokenizerError`].
    pub fn from_files(
        vocab_path: impl AsRef<Path>,
        merges_path: impl AsRef<Path>,
    ) -> ClapResult<Self> {
        let vocab_json = std::fs::read_to_string(vocab_path)?;
        let merges_txt = std::fs::read_to_string(merges_path)?;
        Self::from_vocab_and_merges(&vocab_json, &merges_txt)
    }

    /// Parses a `RoBERTa` BPE tokenizer from `vocab.json` and `merges.txt` strings.
    ///
    /// # Errors
    /// Returns [`ClapError::Json`] or [`ClapError::TokenizerError`] if `vocab_json` is empty or a
    /// merge line is malformed.
    pub fn from_vocab_and_merges(vocab_json: &str, merges_txt: &str) -> ClapResult<Self> {
        let vocab: HashMap<String, i64> = serde_json::from_str(vocab_json)?;
        if vocab.is_empty() {
            return Err(ClapError::TokenizerError(
                "vocab.json must contain at least one token".to_owned(),
            ));
        }

        let mut merges = HashMap::new();
        for (line_idx, raw_line) in merges_txt.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            let mut parts = line.split_whitespace();
            let (Some(left), Some(right), None) = (parts.next(), parts.next(), parts.next()) else {
                return Err(ClapError::TokenizerError(format!(
                    "malformed BPE merge on line {}: '{line}'",
                    line_idx + 1
                )));
            };
            let rank = merges.len();
            merges.insert((left.to_owned(), right.to_owned()), rank);
        }

        let bos_token_id = vocab.get("<s>").copied().unwrap_or(ROBERTA_BOS_TOKEN_ID);
        let pad_token_id = vocab.get("<pad>").copied().unwrap_or(ROBERTA_PAD_TOKEN_ID);
        let eos_token_id = vocab.get("</s>").copied().unwrap_or(ROBERTA_EOS_TOKEN_ID);
        let unk_token_id = vocab.get("<unk>").copied().unwrap_or(ROBERTA_UNK_TOKEN_ID);

        Ok(Self {
            vocab,
            merges,
            byte_encoder: build_gpt2_byte_encoder(),
            bos_token_id,
            pad_token_id,
            eos_token_id,
            unk_token_id,
            max_len: CLAP_MAX_TEXT_TOKENS,
        })
    }

    /// Constructs a deterministic built-in byte-level `RoBERTa` vocabulary (all 256 byte tokens +
    /// special tokens + common DJ/music BPE merges) for offline tests and fallback operation.
    #[must_use]
    pub fn builtin_minimal() -> Self {
        let byte_encoder = build_gpt2_byte_encoder();
        let mut vocab = HashMap::with_capacity(512);
        vocab.insert("<s>".to_owned(), ROBERTA_BOS_TOKEN_ID);
        vocab.insert("<pad>".to_owned(), ROBERTA_PAD_TOKEN_ID);
        vocab.insert("</s>".to_owned(), ROBERTA_EOS_TOKEN_ID);
        vocab.insert("<unk>".to_owned(), ROBERTA_UNK_TOKEN_ID);

        let mut next_id = 4_i64;
        for ch in byte_encoder {
            vocab.insert(ch.to_string(), next_id);
            next_id += 1;
        }

        // Seed common DJ/music word merges so byte-level BPE genuinely merges multi-char tokens.
        let mut merges = HashMap::new();
        let seed_words = [
            "house",
            "techno",
            "deep",
            "tech",
            "minimal",
            "groove",
            "vocal",
            "bass",
            "acid",
            "sunrise",
            "melodic",
            "piano",
            "afro",
            "disco",
            "break",
            "drop",
            "intro",
            "outro",
            "rolling",
            "warm",
            "dark",
            "hypnotic",
            "drums",
            "percussion",
            "synth",
        ];
        // Register space-prefixed words first so `Ġ` + first letter merges ahead of bare word
        // stems (matching standard RoBERTa BPE merge rank priority for whole words).
        for word in seed_words {
            for prefixed in [true, false] {
                let encoded = encode_bytes_to_bpe_chars(
                    if prefixed {
                        format!(" {word}")
                    } else {
                        word.to_owned()
                    }
                    .as_bytes(),
                    &byte_encoder,
                );
                let chars: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
                if chars.len() >= 2 {
                    let mut acc = chars[0].clone();
                    for next_ch in &chars[1..] {
                        let pair = (acc.clone(), next_ch.clone());
                        let rank = merges.len();
                        merges.entry(pair).or_insert(rank);
                        acc.push_str(next_ch);
                        vocab.entry(acc.clone()).or_insert_with(|| {
                            let id = next_id;
                            next_id += 1;
                            id
                        });
                    }
                }
            }
        }

        Self {
            vocab,
            merges,
            byte_encoder,
            bos_token_id: ROBERTA_BOS_TOKEN_ID,
            pad_token_id: ROBERTA_PAD_TOKEN_ID,
            eos_token_id: ROBERTA_EOS_TOKEN_ID,
            unk_token_id: ROBERTA_UNK_TOKEN_ID,
            max_len: CLAP_MAX_TEXT_TOKENS,
        }
    }

    /// Returns the default maximum token sequence length (`77`).
    #[must_use]
    pub const fn max_len(&self) -> usize {
        self.max_len
    }

    /// Returns the number of entries in the vocabulary table.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Encodes `text` into fixed-length `max_len` (`77`) `RoBERTa` `input_ids` and `attention_mask`.
    #[must_use]
    pub fn encode(&self, text: &str) -> TokenizedText {
        self.encode_with_max_len(text, self.max_len)
    }

    /// Encodes `text` into fixed-length `max_len` `RoBERTa` `input_ids` and `attention_mask`,
    /// framing content with `<s>` (`0`) and `</s>` (`2`) and padding trailing slots with `<pad>` (`1`).
    #[must_use]
    pub fn encode_with_max_len(&self, text: &str, max_len: usize) -> TokenizedText {
        let cap = max_len.max(2);
        let max_content = cap - 2;
        let mut ids = Vec::with_capacity(cap);
        ids.push(self.bos_token_id);

        for piece in pretokenize_gpt2_pieces(text) {
            if ids.len() > max_content {
                break;
            }
            let encoded = encode_bytes_to_bpe_chars(piece.as_bytes(), &self.byte_encoder);
            for bpe_tok in self.apply_bpe(&encoded) {
                if ids.len() > max_content {
                    break;
                }
                let id = self
                    .vocab
                    .get(&bpe_tok)
                    .copied()
                    .unwrap_or(self.unk_token_id);
                ids.push(id);
            }
        }

        ids.push(self.eos_token_id);
        let token_count = ids.len();
        let mut attention_mask = vec![1_i64; token_count];
        ids.resize(cap, self.pad_token_id);
        attention_mask.resize(cap, 0_i64);

        TokenizedText {
            input_ids: ids,
            attention_mask,
            token_count,
        }
    }

    fn apply_bpe(&self, token: &str) -> Vec<String> {
        let mut symbols: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if symbols.len() <= 1 || self.merges.is_empty() {
            return symbols;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;

            for i in 0..symbols.len().saturating_sub(1) {
                let key = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_pair = Some(key);
                }
            }

            let Some((first, second)) = best_pair else {
                break;
            };

            let mut merged = Vec::with_capacity(symbols.len());
            let mut i = 0_usize;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == first && symbols[i + 1] == second {
                    let mut combined = String::with_capacity(first.len() + second.len());
                    combined.push_str(&first);
                    combined.push_str(&second);
                    merged.push(combined);
                    i += 2;
                } else {
                    merged.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = merged;
            if symbols.len() <= 1 {
                break;
            }
        }

        symbols
    }
}

/// Canonical GPT-2 / `RoBERTa` bijective 256-byte -> Unicode scalar table (`0x20 -> 'Ġ'`).
fn build_gpt2_byte_encoder() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[usize::from(b)] = true;
    }
    for b in 0xA1_u8..=0xAC_u8 {
        is_direct[usize::from(b)] = true;
    }
    for b in 0xAE_u8..=0xFF_u8 {
        is_direct[usize::from(b)] = true;
    }

    let mut table = ['\0'; 256];
    let mut extra_cp = 256_u32;
    for b in 0..=255_u8 {
        let ch = if is_direct[usize::from(b)] {
            char::from(b)
        } else {
            let mapped = char::from_u32(extra_cp).unwrap_or('?');
            extra_cp += 1;
            mapped
        };
        table[usize::from(b)] = ch;
    }
    table
}

fn encode_bytes_to_bpe_chars(bytes: &[u8], table: &[char; 256]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(table[usize::from(b)]);
    }
    out
}

/// Regex-free GPT-2 / `RoBERTa` word pre-tokenizer preserving leading spaces on words/numbers/punct
/// (e.g. `"deep house, 126bpm"` -> `["deep", " house", ",", " 126", "bpm"]`).
fn pretokenize_gpt2_pieces(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0_usize;

    while i < len {
        // Common English contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`).
        if let Some(contraction_len) = match_contraction(&text[i..]) {
            pieces.push(&text[i..i + contraction_len]);
            i += contraction_len;
            continue;
        }

        let start = i;
        let has_leading_space = bytes[i] == b' ';
        let mut cursor = if has_leading_space { i + 1 } else { i };

        if cursor >= len {
            pieces.push(&text[start..len]);
            break;
        }

        let Some(first_ch) = text[cursor..].chars().next() else {
            break;
        };

        if first_ch.is_alphabetic() {
            while let Some(ch) = text[cursor..].chars().next() {
                if ch.is_alphabetic() {
                    cursor += ch.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..cursor]);
            i = cursor;
        } else if first_ch.is_numeric() {
            while let Some(ch) = text[cursor..].chars().next() {
                if ch.is_numeric() {
                    cursor += ch.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..cursor]);
            i = cursor;
        } else if first_ch.is_whitespace() {
            cursor = start;
            while let Some(ch) = text[cursor..].chars().next() {
                if ch.is_whitespace() {
                    cursor += ch.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..cursor]);
            i = cursor;
        } else {
            // Non-alphanumeric, non-whitespace punctuation run.
            while let Some(ch) = text[cursor..].chars().next() {
                if !ch.is_alphabetic() && !ch.is_numeric() && !ch.is_whitespace() {
                    cursor += ch.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..cursor]);
            i = cursor;
        }
    }

    pieces
}

fn match_contraction(s: &str) -> Option<usize> {
    if !s.starts_with('\'') {
        return None;
    }
    let rest = &s[1..];
    for suffix in ["re", "ve", "ll", "RE", "VE", "LL"] {
        if rest.starts_with(suffix) {
            return Some(1 + suffix.len());
        }
    }
    for suffix in ["s", "t", "m", "d", "S", "T", "M", "D"] {
        if rest.starts_with(suffix) {
            return Some(1 + suffix.len());
        }
    }
    None
}

// =============================================================================
// 5. Inference Backend Trait, Lazy Idle-Evicting Text Slot, ONNX & Mock Backends
// =============================================================================

/// Pluggable CLAP audio + text encoder contract implemented by [`OnnxClapBackend`] and
/// [`MockClapBackend`].
pub trait ClapInferenceBackend: Send + Sync {
    /// Returns the model identifier (default [`CLAP_MODEL_ID`]).
    fn model_id(&self) -> &str {
        CLAP_MODEL_ID
    }

    /// Encodes a `[1001, 64]` log-Mel spectrogram into an L2-normalized `512`-d audio embedding.
    ///
    /// # Errors
    /// Returns [`ClapError`] on shape mismatch or inference failure.
    fn encode_audio_mel(&self, mel: &ClapMelTensor) -> ClapResult<[f32; CLAP_EMBEDDING_DIMS]>;

    /// Encodes fixed-length `RoBERTa` `(input_ids, attention_mask)` into an L2-normalized `512`-d
    /// text embedding aligned with the CLAP audio embedding space.
    ///
    /// # Errors
    /// Returns [`ClapError`] on length mismatch, missing weights, or inference failure.
    fn encode_text_tokens(
        &self,
        input_ids: &[i64],
        attention_mask: &[i64],
    ) -> ClapResult<[f32; CLAP_EMBEDDING_DIMS]>;
}

/// Shared lazy-loaded, idle-evicting resource slot used by both [`OnnxClapBackend`] and
/// [`MockClapBackend`] so idle-eviction semantics (`120 s`) are verified identically in CI.
#[derive(Debug)]
struct LazyIdleSlot<T> {
    value: Option<T>,
    last_used: Option<Instant>,
    load_count: usize,
    idle_timeout: Duration,
}

impl<T> LazyIdleSlot<T> {
    fn new(idle_timeout: Duration) -> Self {
        Self {
            value: None,
            last_used: None,
            load_count: 0,
            idle_timeout,
        }
    }

    fn is_loaded(&self) -> bool {
        self.value.is_some()
    }

    fn load_count(&self) -> usize {
        self.load_count
    }

    fn get_or_load_at<F>(&mut self, now: Instant, loader: F) -> ClapResult<&mut T>
    where
        F: FnOnce() -> ClapResult<T>,
    {
        if self.value.is_none() {
            let instance = loader()?;
            self.value = Some(instance);
            self.load_count += 1;
        }
        self.last_used = Some(now);
        self.value.as_mut().ok_or_else(|| {
            ClapError::InferenceError("lazy text session failed to initialize".to_owned())
        })
    }

    fn evict_if_idle(&mut self, now: Instant) -> bool {
        if let (Some(_), Some(last)) = (&self.value, self.last_used)
            && now.saturating_duration_since(last) >= self.idle_timeout
        {
            self.value = None;
            self.last_used = None;
            return true;
        }
        false
    }
}

/// Configuration for [`OnnxClapBackend`] (`CoreML` EP on macOS, CPU EP elsewhere).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxClapConfig {
    /// Path to `clap_music_audio_fp16.onnx`.
    pub audio_model_path: PathBuf,
    /// Path to lazy-loaded `clap_music_text_fp16.onnx`.
    pub text_model_path: PathBuf,
    /// Optional explicit path to `libonnxruntime` dynamic library.
    pub ort_dylib_path: Option<PathBuf>,
    /// Optional `CoreML` compiled model cache directory on macOS.
    pub coreml_cache_dir: Option<PathBuf>,
    /// Intra-op CPU threads (`1` default to keep UI/audio responsive during background backfill).
    pub intra_threads: usize,
    /// Inter-op CPU threads (`1` default).
    pub inter_threads: usize,
    /// Idle eviction timeout for the lazy-loaded text encoder session (`120 s` default).
    pub text_idle_evict: Duration,
}

impl OnnxClapConfig {
    /// Constructs a default config pointing to canonical filenames inside `models_dir`.
    #[must_use]
    pub fn from_models_dir(models_dir: impl AsRef<Path>) -> Self {
        let dir = models_dir.as_ref();
        Self {
            audio_model_path: dir.join(CLAP_AUDIO_MODEL_FILENAME),
            text_model_path: dir.join(CLAP_TEXT_MODEL_FILENAME),
            ort_dylib_path: None,
            coreml_cache_dir: None,
            intra_threads: 1,
            inter_threads: 1,
            text_idle_evict: Duration::from_secs(CLAP_TEXT_IDLE_EVICT_SECS),
        }
    }

    /// Constructs a config directly from SHA-256 verified [`VerifiedClapModelPaths`].
    #[must_use]
    pub fn from_verified_manifest(paths: &VerifiedClapModelPaths) -> Self {
        Self {
            audio_model_path: paths.audio_model.clone(),
            text_model_path: paths.text_model.clone(),
            ort_dylib_path: None,
            coreml_cache_dir: None,
            intra_threads: 1,
            inter_threads: 1,
            text_idle_evict: Duration::from_secs(CLAP_TEXT_IDLE_EVICT_SECS),
        }
    }
}

/// Persistent `CoreML`/ONNX `LAION-CLAP` inference backend with eager audio session and lazy,
/// 120-second idle-evicting text encoder session.
pub struct OnnxClapBackend {
    audio_session: Mutex<Session>,
    text_session: Mutex<LazyIdleSlot<Session>>,
    config: OnnxClapConfig,
}

impl std::fmt::Debug for OnnxClapBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxClapBackend")
            .field("config", &self.config)
            .field("text_session_loaded", &self.is_text_session_loaded())
            .finish_non_exhaustive()
    }
}

impl OnnxClapBackend {
    /// Loads the CLAP audio ONNX session (`CoreML` EP on macOS, CPU EP elsewhere) and leaves the
    /// text encoder unloaded until first text query.
    ///
    /// # Errors
    /// - Returns [`ClapError::ModelsNotInstalled`] cleanly when audio or text weights are absent.
    /// - Returns [`ClapError::InferenceError`] if ONNX Runtime session creation fails.
    pub fn load(config: OnnxClapConfig) -> ClapResult<Self> {
        let mut missing = Vec::new();
        if !config.audio_model_path.exists() {
            missing.push(config.audio_model_path.clone());
        }
        if !config.text_model_path.exists() {
            missing.push(config.text_model_path.clone());
        }
        if !missing.is_empty() {
            return Err(ClapError::ModelsNotInstalled { missing });
        }

        let audio_session = build_clap_ort_session(&config, &config.audio_model_path)?;
        tracing::info!(
            audio_model = %config.audio_model_path.display(),
            provider = crate::preferred_ml_provider(),
            text_idle_evict_secs = config.text_idle_evict.as_secs(),
            "loaded Stage-2 LAION-CLAP ONNX audio encoder (text encoder lazy)"
        );

        Ok(Self {
            audio_session: Mutex::new(audio_session),
            text_session: Mutex::new(LazyIdleSlot::new(config.text_idle_evict)),
            config,
        })
    }

    /// Returns the active [`OnnxClapConfig`].
    #[must_use]
    pub const fn config(&self) -> &OnnxClapConfig {
        &self.config
    }

    /// Returns `true` if the lazy text encoder session is currently resident in memory.
    #[must_use]
    pub fn is_text_session_loaded(&self) -> bool {
        self.text_session
            .lock()
            .is_ok_and(|guard| guard.is_loaded())
    }

    /// Evicts the lazy-loaded text encoder ONNX session if it has been idle for at least
    /// `config.text_idle_evict` (`120 s`), returning `true` when memory was freed.
    pub fn evict_text_if_idle(&self, now: Instant) -> bool {
        let Ok(mut slot) = self.text_session.lock() else {
            return false;
        };
        let evicted = slot.evict_if_idle(now);
        if evicted {
            tracing::info!(
                idle_timeout_secs = self.config.text_idle_evict.as_secs(),
                "evicted idle LAION-CLAP text encoder ONNX session"
            );
        }
        evicted
    }
}

fn build_clap_ort_session(config: &OnnxClapConfig, model_path: &Path) -> ClapResult<Session> {
    if !model_path.exists() {
        return Err(ClapError::ModelsNotInstalled {
            missing: vec![model_path.to_path_buf()],
        });
    }

    if let Some(dylib_path) = &config.ort_dylib_path {
        let env_builder = ort::init_from(dylib_path)
            .map_err(|e| ClapError::InferenceError(format!("failed to load ort dylib: {e}")))?;
        let _ = env_builder.with_name("opendj-clap").commit();
    }

    let mut builder = Session::builder()
        .map_err(|e| ClapError::InferenceError(format!("session builder failed: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| ClapError::InferenceError(format!("opt level failed: {e}")))?
        .with_intra_threads(config.intra_threads.max(1))
        .map_err(|e| ClapError::InferenceError(format!("intra_threads failed: {e}")))?
        .with_inter_threads(config.inter_threads.max(1))
        .map_err(|e| ClapError::InferenceError(format!("inter_threads failed: {e}")))?;

    #[cfg(target_os = "macos")]
    {
        let mut coreml = ort::ep::CoreML::default()
            .with_compute_units(ort::ep::coreml::ComputeUnits::All)
            .with_model_format(ort::ep::coreml::ModelFormat::MLProgram)
            .with_specialization_strategy(ort::ep::coreml::SpecializationStrategy::FastPrediction)
            .with_low_precision_accumulation_on_gpu(true);
        if let Some(cache_dir) = &config.coreml_cache_dir {
            let cache_str = cache_dir.to_string_lossy();
            coreml = coreml.with_model_cache_dir(cache_str.as_ref());
        }
        builder = builder
            .with_execution_providers([coreml.build(), ort::ep::CPU::default().build()])
            .map_err(|e| {
                ClapError::InferenceError(format!("CoreML/CPU EP registration failed: {e}"))
            })?;
    }

    #[cfg(not(target_os = "macos"))]
    {
        builder = builder
            .with_execution_providers([ort::ep::CPU::default().build()])
            .map_err(|e| ClapError::InferenceError(format!("CPU EP registration failed: {e}")))?;
    }

    builder.commit_from_file(model_path).map_err(|e| {
        ClapError::InferenceError(format!(
            "failed to load CLAP ONNX model '{}': {e}",
            model_path.display()
        ))
    })
}

impl ClapInferenceBackend for OnnxClapBackend {
    fn encode_audio_mel(&self, mel: &ClapMelTensor) -> ClapResult<[f32; CLAP_EMBEDDING_DIMS]> {
        if mel.frames == 0 || mel.n_mels != CLAP_N_MELS {
            return Err(ClapError::InvalidInput(format!(
                "CLAP audio Mel tensor shape [{}, {}] is invalid (expected [>0, {CLAP_N_MELS}])",
                mel.frames, mel.n_mels
            )));
        }
        let input_tensor =
            Tensor::from_array(([1_usize, 1, mel.frames, mel.n_mels], mel.data.clone())).map_err(
                |e| ClapError::InferenceError(format!("CLAP audio tensor creation failed: {e}")),
            )?;

        let mut session = self.audio_session.lock().map_err(|_| {
            ClapError::InferenceError("CLAP audio session mutex poisoned".to_owned())
        })?;
        let outputs = session
            .run(ort::inputs![input_tensor])
            .map_err(|e| ClapError::InferenceError(format!("CLAP audio inference failed: {e}")))?;
        extract_512_normalized_output(&outputs)
    }

    fn encode_text_tokens(
        &self,
        input_ids: &[i64],
        attention_mask: &[i64],
    ) -> ClapResult<[f32; CLAP_EMBEDDING_DIMS]> {
        if input_ids.is_empty() || input_ids.len() != attention_mask.len() {
            return Err(ClapError::InvalidInput(format!(
                "invalid CLAP text token lengths: input_ids={}, attention_mask={}",
                input_ids.len(),
                attention_mask.len()
            )));
        }

        let seq_len = input_ids.len();
        let ids_tensor = Tensor::from_array(([1_usize, seq_len], input_ids.to_vec()))
            .map_err(|e| ClapError::InferenceError(format!("CLAP ids tensor failed: {e}")))?;
        let mask_tensor = Tensor::from_array(([1_usize, seq_len], attention_mask.to_vec()))
            .map_err(|e| ClapError::InferenceError(format!("CLAP mask tensor failed: {e}")))?;

        let mut slot = self.text_session.lock().map_err(|_| {
            ClapError::InferenceError("CLAP text session mutex poisoned".to_owned())
        })?;
        let session = slot.get_or_load_at(Instant::now(), || {
            tracing::info!(
                text_model = %self.config.text_model_path.display(),
                "lazy-loading Stage-2 LAION-CLAP text encoder ONNX session"
            );
            build_clap_ort_session(&self.config, &self.config.text_model_path)
        })?;
        let outputs = session
            .run(ort::inputs![ids_tensor, mask_tensor])
            .map_err(|e| ClapError::InferenceError(format!("CLAP text inference failed: {e}")))?;
        extract_512_normalized_output(&outputs)
    }
}

fn extract_512_normalized_output(
    outputs: &ort::session::SessionOutputs<'_>,
) -> ClapResult<[f32; CLAP_EMBEDDING_DIMS]> {
    if outputs.len() == 0 {
        return Err(ClapError::InferenceError(
            "CLAP ONNX model produced zero output tensors".to_owned(),
        ));
    }
    let (_, slice) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| ClapError::InferenceError(format!("CLAP f32 output extract failed: {e}")))?;
    if slice.len() < CLAP_EMBEDDING_DIMS {
        return Err(ClapError::InferenceError(format!(
            "CLAP output tensor too short: expected >= {CLAP_EMBEDDING_DIMS} floats, got {}",
            slice.len()
        )));
    }
    let mut vec = [0.0_f32; CLAP_EMBEDDING_DIMS];
    vec.copy_from_slice(&slice[..CLAP_EMBEDDING_DIMS]);
    l2_normalize_512(&mut vec);
    Ok(vec)
}

/// Deterministic zero-network CLAP inference backend for cross-crate unit, integration, and CI
/// testing.
///
/// Produces reproducible L2-normalized `512`-d vectors directly from Mel spectral statistics and
/// `RoBERTa` token features, and shares the exact same lazy-loading + `120 s` idle-eviction state
/// machine as [`OnnxClapBackend`].
#[derive(Debug)]
pub struct MockClapBackend {
    text_slot: Mutex<LazyIdleSlot<()>>,
}

impl Default for MockClapBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl MockClapBackend {
    /// Creates a [`MockClapBackend`] with the canonical `120 s` text-session idle timeout.
    #[must_use]
    pub fn new() -> Self {
        Self::with_idle_evict(Duration::from_secs(CLAP_TEXT_IDLE_EVICT_SECS))
    }

    /// Creates a [`MockClapBackend`] with an explicit idle eviction duration for deterministic tests.
    #[must_use]
    pub fn with_idle_evict(idle_timeout: Duration) -> Self {
        Self {
            text_slot: Mutex::new(LazyIdleSlot::new(idle_timeout)),
        }
    }

    /// Returns `true` if the mock lazy text encoder is currently loaded.
    #[must_use]
    pub fn is_text_session_loaded(&self) -> bool {
        self.text_slot.lock().is_ok_and(|g| g.is_loaded())
    }

    /// Returns how many times the lazy text encoder has been loaded (initial load + reloads after
    /// eviction).
    #[must_use]
    pub fn text_load_count(&self) -> usize {
        self.text_slot.lock().map_or(0, |g| g.load_count())
    }

    /// Encodes text tokens at an explicit monotonic timestamp `now` (for deterministic idle tests).
    ///
    /// # Errors
    /// Returns [`ClapError::InvalidInput`] on empty or mismatched slices.
    pub fn encode_text_tokens_at(
        &self,
        input_ids: &[i64],
        attention_mask: &[i64],
        now: Instant,
    ) -> ClapResult<[f32; CLAP_EMBEDDING_DIMS]> {
        if input_ids.is_empty() || input_ids.len() != attention_mask.len() {
            return Err(ClapError::InvalidInput(format!(
                "invalid mock CLAP token lengths: input_ids={}, attention_mask={}",
                input_ids.len(),
                attention_mask.len()
            )));
        }
        {
            let mut slot = self.text_slot.lock().map_err(|_| {
                ClapError::InferenceError("mock CLAP text slot mutex poisoned".to_owned())
            })?;
            let () = *slot.get_or_load_at(now, || Ok(()))?;
        }
        Ok(mock_embed_from_tokens(input_ids, attention_mask))
    }

    /// Evicts the lazy mock text session if idle for at least `idle_timeout` at timestamp `now`.
    pub fn evict_text_if_idle(&self, now: Instant) -> bool {
        self.text_slot
            .lock()
            .is_ok_and(|mut slot| slot.evict_if_idle(now))
    }
}

impl ClapInferenceBackend for MockClapBackend {
    #[allow(clippy::cast_precision_loss)]
    fn encode_audio_mel(&self, mel: &ClapMelTensor) -> ClapResult<[f32; CLAP_EMBEDDING_DIMS]> {
        if mel.frames == 0 || mel.n_mels != CLAP_N_MELS {
            return Err(ClapError::InvalidInput(format!(
                "invalid mock Mel shape [{}, {}]",
                mel.frames, mel.n_mels
            )));
        }

        // Partition frames into 8 equal temporal segments × 64 Mel bins = 512 deterministic dims!
        // Acoustically similar audio produces high cosine similarity; distinct bands diverge cleanly.
        let mut out = [0.0_f32; CLAP_EMBEDDING_DIMS];
        let segs = CLAP_EMBEDDING_DIMS / CLAP_N_MELS; // 8
        for s in 0..segs {
            let f_start = (s * mel.frames) / segs;
            let f_end = (((s + 1) * mel.frames) / segs)
                .max(f_start + 1)
                .min(mel.frames);
            let count = (f_end - f_start) as f32;
            let inv = 1.0 / count;
            for f in f_start..f_end {
                if let Some(frame) = mel.frame(f) {
                    for (m, &val) in frame.iter().enumerate() {
                        // Shift log-Mel dB roughly around 0 for rich directional cosine spread.
                        out[s * CLAP_N_MELS + m] += (val + 50.0) * 0.02 * inv;
                    }
                }
            }
        }
        l2_normalize_512(&mut out);
        Ok(out)
    }

    fn encode_text_tokens(
        &self,
        input_ids: &[i64],
        attention_mask: &[i64],
    ) -> ClapResult<[f32; CLAP_EMBEDDING_DIMS]> {
        self.encode_text_tokens_at(input_ids, attention_mask, Instant::now())
    }
}

fn mock_embed_from_tokens(input_ids: &[i64], attention_mask: &[i64]) -> [f32; CLAP_EMBEDDING_DIMS] {
    let mut out = [0.0_f32; CLAP_EMBEDDING_DIMS];
    for (&tok, &mask) in input_ids.iter().zip(attention_mask) {
        if mask == 0 {
            continue;
        }
        // Deterministic signed projection of each active token ID onto 8 sparse basis coordinates.
        let mut h = tok.cast_unsigned().wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for _ in 0..8 {
            h ^= h >> 30;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 27;
            let idx = usize::try_from(h % (CLAP_EMBEDDING_DIMS as u64)).unwrap_or(0);
            let sign = if (h & 0x0100_0000) == 0 {
                1.0_f32
            } else {
                -1.0_f32
            };
            out[idx] += sign;
        }
    }
    l2_normalize_512(&mut out);
    out
}

// =============================================================================
// 6. Stage-2 Multi-Scope Embedder (`Intro` / `Body` / `Breakdown` / `Outro` + `Track`)
// =============================================================================

/// Complete multi-scope Stage-2 CLAP embedding output for a single track.
#[derive(Debug, Clone, PartialEq)]
pub struct Stage2TrackEmbeddings {
    /// Model identifier (`"laion_clap_music_v1"`).
    pub model_id: String,
    /// Phrase windows selected and encoded for this track (`3–4` × `10 s`).
    pub windows: Vec<ClapPhraseWindow>,
    /// L2-normalized `512`-d `f32` vectors for each phrase scope plus mean-pooled `Track`.
    pub scope_vectors_f32: Vec<(EmbeddingScope, [f32; CLAP_EMBEDDING_DIMS])>,
    /// Little-endian IEEE-754 `f16` (`1024`-byte) encoded vectors ready for `track_embeddings`.
    pub scope_vectors_f16_le: Vec<(EmbeddingScope, Vec<u8>)>,
}

impl Stage2TrackEmbeddings {
    /// Returns the `f32` embedding vector for `scope`, if present.
    #[must_use]
    pub fn vector_f32(&self, scope: EmbeddingScope) -> Option<&[f32; CLAP_EMBEDDING_DIMS]> {
        self.scope_vectors_f32
            .iter()
            .find_map(|(s, v)| (*s == scope).then_some(v))
    }

    /// Returns the `f16` little-endian bytes (`1024 B`) for `scope`, if present.
    #[must_use]
    pub fn vector_f16_le(&self, scope: EmbeddingScope) -> Option<&[u8]> {
        self.scope_vectors_f16_le
            .iter()
            .find_map(|(s, bytes)| (*s == scope).then_some(bytes.as_slice()))
    }
}

/// Stage-2 causal phrase-seeking `LAION-CLAP` embedder producing multi-scope (`Intro`, `Body`,
/// optional `Breakdown`, `Outro`, and mean-pooled renormalized `Track`) `512`-d `f16` embeddings.
pub struct Stage2Embedder {
    backend: Arc<dyn ClapInferenceBackend>,
    mel_extractor: ClapMelExtractor,
    tokenizer: RobertaBpeTokenizer,
}

impl std::fmt::Debug for Stage2Embedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stage2Embedder")
            .field("model_id", &self.backend.model_id())
            .field("mel_extractor", &self.mel_extractor)
            .field("tokenizer_vocab_size", &self.tokenizer.vocab_size())
            .finish_non_exhaustive()
    }
}

impl Stage2Embedder {
    /// Constructs a [`Stage2Embedder`] using `backend` and a caller-supplied [`RobertaBpeTokenizer`].
    #[must_use]
    pub fn new(backend: Arc<dyn ClapInferenceBackend>, tokenizer: RobertaBpeTokenizer) -> Self {
        Self {
            backend,
            mel_extractor: ClapMelExtractor::new(),
            tokenizer,
        }
    }

    /// Constructs a [`Stage2Embedder`] using `backend` and [`RobertaBpeTokenizer::builtin_minimal`].
    #[must_use]
    pub fn with_builtin_tokenizer(backend: Arc<dyn ClapInferenceBackend>) -> Self {
        Self::new(backend, RobertaBpeTokenizer::builtin_minimal())
    }

    /// Borrows the underlying [`ClapMelExtractor`].
    #[must_use]
    pub const fn mel_extractor(&self) -> &ClapMelExtractor {
        &self.mel_extractor
    }

    /// Borrows the underlying [`RobertaBpeTokenizer`].
    #[must_use]
    pub const fn tokenizer(&self) -> &RobertaBpeTokenizer {
        &self.tokenizer
    }

    /// Tokenizes `query` with `RoBERTa` BPE (`max_len = 77`) and returns an L2-normalized `512`-d
    /// CLAP text embedding.
    ///
    /// # Errors
    /// Returns [`ClapError`] if the backend text encoder fails or weights are missing.
    pub fn embed_text_query(&self, query: &str) -> ClapResult<[f32; CLAP_EMBEDDING_DIMS]> {
        let tok = self.tokenizer.encode(query);
        let mut emb = self
            .backend
            .encode_text_tokens(&tok.input_ids, &tok.attention_mask)?;
        l2_normalize_512(&mut emb);
        Ok(emb)
    }

    /// Embeds pre-sliced `48 kHz` mono PCM windows (primary entry point for deterministic unit/CI
    /// tests), producing L2-normalized `f16` embeddings for each window scope plus a mean-pooled
    /// renormalized `EmbeddingScope::Track` embedding.
    ///
    /// # Errors
    /// Returns [`ClapError::InvalidInput`] if `windows` is empty or any PCM slice is empty, or
    /// propagates backend inference errors.
    pub fn embed_track_pcm_windows(
        &self,
        windows: &[(ClapPhraseWindow, &[f32])],
    ) -> ClapResult<Stage2TrackEmbeddings> {
        if windows.is_empty() {
            return Err(ClapError::InvalidInput(
                "embed_track_pcm_windows requires at least one phrase window".to_owned(),
            ));
        }

        let started = Instant::now();
        let mut selected_windows = Vec::with_capacity(windows.len());
        let mut scope_vectors_f32 = Vec::with_capacity(windows.len() + 1);

        for (win, pcm) in windows {
            let mel = self.mel_extractor.extract(pcm)?;
            let mut emb = self.backend.encode_audio_mel(&mel)?;
            l2_normalize_512(&mut emb);
            selected_windows.push(*win);
            scope_vectors_f32.push((win.scope, emb));
        }

        let track_emb = mean_pool_and_normalize(&scope_vectors_f32);
        scope_vectors_f32.push((EmbeddingScope::Track, track_emb));

        let scope_vectors_f16_le: Vec<(EmbeddingScope, Vec<u8>)> = scope_vectors_f32
            .iter()
            .map(|(scope, vec)| (*scope, encode_f16_le_slice(vec)))
            .collect();

        let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
        tracing::info!(
            model_id = self.backend.model_id(),
            windows = selected_windows.len(),
            scopes = scope_vectors_f32.len(),
            elapsed_ms = format_args!("{elapsed_ms:.2}"),
            "computed Stage-2 LAION-CLAP multi-scope track embeddings"
        );

        Ok(Stage2TrackEmbeddings {
            model_id: self.backend.model_id().to_owned(),
            windows: selected_windows,
            scope_vectors_f32,
            scope_vectors_f16_le,
        })
    }

    /// Seeks an already-opened `48,000 Hz` [`AudioDecoder`] strictly to the 3–4 causal phrase
    /// windows selected from `phrases`, reusing a single `~1.92 MB` mono buffer (`<8 MB/worker`
    /// peak RAM).
    ///
    /// # Errors
    /// Returns [`ClapError::InvalidInput`] if decoder sample rate is not `48_000 Hz` or no windows
    /// can be selected, or propagates decode/inference errors.
    pub fn embed_track_from_decoder(
        &self,
        decoder: &mut dyn AudioDecoder,
        phrases: &[TrackPhrase],
        duration_ms: u64,
    ) -> ClapResult<Stage2TrackEmbeddings> {
        let meta = decoder.metadata();
        if meta.sample_rate_hz != CLAP_SAMPLE_RATE_HZ {
            return Err(ClapError::InvalidInput(format!(
                "Stage2Embedder requires {CLAP_SAMPLE_RATE_HZ} Hz decoder output, got {} Hz",
                meta.sample_rate_hz
            )));
        }

        let eff_duration_ms = if duration_ms > 0 {
            duration_ms
        } else {
            u64::from(meta.duration_ms.unwrap_or(0))
        };
        let windows = select_clap_phrase_windows(phrases, eff_duration_ms);
        if windows.is_empty() {
            return Err(ClapError::InvalidInput(
                "cannot select CLAP phrase windows for zero-duration track".to_owned(),
            ));
        }

        let started = Instant::now();
        // Sort seek order by ascending frame index for sequential forward disk I/O while keeping
        // output scopes in canonical window order.
        let mut order: Vec<usize> = (0..windows.len()).collect();
        order.sort_by_key(|&idx| windows[idx].start_frame_48k);

        let mut chunk = DecodedChunk::new_default();
        let mut mono_buf: Vec<f32> = Vec::with_capacity(CLAP_WINDOW_SAMPLES);
        let mut encoded_by_idx: Vec<Option<[f32; CLAP_EMBEDDING_DIMS]>> = vec![None; windows.len()];

        for idx in order {
            let win = windows[idx];
            let target_frames = win.length_frames_48k.clamp(1, CLAP_WINDOW_SAMPLES);
            let _ = decoder.seek_frame(win.start_frame_48k)?;
            mono_buf.clear();

            while mono_buf.len() < target_frames {
                let n = decoder.read_chunk(&mut chunk)?;
                if n == 0 {
                    break;
                }
                let remaining = target_frames - mono_buf.len();
                let take = n.min(remaining);
                let (l, r) = chunk.stereo_planes();
                for (&ls, &rs) in l[..take].iter().zip(&r[..take]) {
                    mono_buf.push(f32::midpoint(ls, rs));
                }
            }

            if mono_buf.is_empty() {
                // Guard against seeking past trailing container padding: seek to 0 and read once.
                let _ = decoder.seek_frame(0)?;
                let n = decoder.read_chunk(&mut chunk)?;
                if n == 0 {
                    return Err(ClapError::InvalidInput(
                        "decoder yielded zero audio frames for CLAP window".to_owned(),
                    ));
                }
                let (l, r) = chunk.stereo_planes();
                for (&ls, &rs) in l.iter().zip(r) {
                    mono_buf.push(f32::midpoint(ls, rs));
                }
            }

            let mel = self.mel_extractor.extract(&mono_buf)?;
            let mut emb = self.backend.encode_audio_mel(&mel)?;
            l2_normalize_512(&mut emb);
            encoded_by_idx[idx] = Some(emb);
        }

        let mut scope_vectors_f32 = Vec::with_capacity(windows.len() + 1);
        for (win, emb_opt) in windows.iter().zip(encoded_by_idx) {
            if let Some(emb) = emb_opt {
                scope_vectors_f32.push((win.scope, emb));
            }
        }
        let track_emb = mean_pool_and_normalize(&scope_vectors_f32);
        scope_vectors_f32.push((EmbeddingScope::Track, track_emb));

        let scope_vectors_f16_le: Vec<(EmbeddingScope, Vec<u8>)> = scope_vectors_f32
            .iter()
            .map(|(scope, vec)| (*scope, encode_f16_le_slice(vec)))
            .collect();

        let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
        tracing::info!(
            model_id = self.backend.model_id(),
            windows = windows.len(),
            scopes = scope_vectors_f32.len(),
            elapsed_ms = format_args!("{elapsed_ms:.2}"),
            "extracted Stage-2 LAION-CLAP embeddings via phrase-seeking decode"
        );

        Ok(Stage2TrackEmbeddings {
            model_id: self.backend.model_id().to_owned(),
            windows,
            scope_vectors_f32,
            scope_vectors_f16_le,
        })
    }

    /// Opens `audio_path` via [`FfmpegDecoder`] resampled directly to `48,000 Hz` (disabling
    /// full-file hash & seek-table capture) and seeks only the 3–4 selected Stage-1 phrase windows.
    ///
    /// # Errors
    /// Returns [`ClapError`] on `FFmpeg` open/seek/decode error or inference error.
    #[cfg(feature = "ffmpeg")]
    pub fn embed_track_file(
        &self,
        audio_path: impl AsRef<Path>,
        phrases: &[TrackPhrase],
        duration_ms: u64,
    ) -> ClapResult<Stage2TrackEmbeddings> {
        let mut decoder = FfmpegDecoder::open_with_options(
            audio_path,
            DecodeOptions {
                target_sample_rate: Some(CLAP_SAMPLE_RATE_HZ),
                compute_hash: false,
                capture_seek_index: false,
            },
        )?;
        self.embed_track_from_decoder(&mut decoder, phrases, duration_ms)
    }
}

/// L2-normalizes a `512`-d vector in-place (sanitizing any non-finite lanes to `0.0`).
pub fn l2_normalize_512(vec: &mut [f32; CLAP_EMBEDDING_DIMS]) {
    let mut sum_sq = 0.0_f64;
    for v in vec.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
        sum_sq += f64::from(*v) * f64::from(*v);
    }
    if sum_sq <= 1e-24 {
        return;
    }
    #[allow(clippy::cast_possible_truncation)]
    let inv = (1.0 / sum_sq.sqrt()) as f32;
    for v in vec.iter_mut() {
        *v *= inv;
    }
}

fn mean_pool_and_normalize(
    scopes: &[(EmbeddingScope, [f32; CLAP_EMBEDDING_DIMS])],
) -> [f32; CLAP_EMBEDDING_DIMS] {
    let mut acc = [0.0_f64; CLAP_EMBEDDING_DIMS];
    if scopes.is_empty() {
        return [0.0_f32; CLAP_EMBEDDING_DIMS];
    }
    #[allow(clippy::cast_precision_loss)]
    let inv_n = 1.0 / (scopes.len() as f64);
    for (_, vec) in scopes {
        for (a, &v) in acc.iter_mut().zip(vec.iter()) {
            *a += f64::from(v) * inv_n;
        }
    }
    let mut out = [0.0_f32; CLAP_EMBEDDING_DIMS];
    for (o, &a) in out.iter_mut().zip(&acc) {
        #[allow(clippy::cast_possible_truncation)]
        {
            *o = a as f32;
        }
    }
    l2_normalize_512(&mut out);
    out
}

/// Encodes `f32` values into little-endian IEEE-754 binary16 bytes (`round-to-nearest-even`),
/// avoiding any dependency edge from `opendj-analyzer` onto `opendj-db`.
#[must_use]
pub fn encode_f16_le_slice(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len().saturating_mul(2));
    for &v in values {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0x00FF).cast_signed();
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }
    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - half_exp).cast_unsigned();
        let half_mant = full_mant >> shift;
        let remainder = full_mant & ((1_u32 << shift) - 1);
        let halfway = 1_u32 << (shift - 1);
        let rounded = if remainder > halfway || (remainder == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    let half_mant = mant >> 13;
    let remainder = mant & 0x1FFF;
    let rounded_mant = if remainder > 0x1000 || (remainder == 0x1000 && (half_mant & 1) != 0) {
        half_mant + 1
    } else {
        half_mant
    };
    if rounded_mant >= 0x0400 {
        let next_exp = (half_exp + 1).cast_unsigned() as u16;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | (next_exp << 10);
    }
    sign | ((half_exp.cast_unsigned() as u16) << 10) | (rounded_mant as u16)
}
