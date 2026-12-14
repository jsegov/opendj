//! Shared single-pass streaming FP32 STFT engine feeding BOTH the 12-bin chromagram
//! [`KeyDetector`] and the log-Mel spectrogram ([`MelSpectrogram`]) for neural/DSP beat tracking.
//!
//! Uses a half-size `N/2` complex `rustfft` real-FFT packing (`fft_size = 2048` computed via a
//! `1024`-point complex FFT + precomputed twiddle unpack) for ~2× throughput with zero `unsafe`
//! and zero per-chunk heap allocations.

use std::f64::consts::PI;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::key::{KeyDetector, KeyEstimate};

/// Default STFT window size in samples (`2048` ≈ `46.4 ms` at `44.1 kHz`).
pub const DEFAULT_FFT_SIZE: usize = 2_048;

/// Default log-Mel band count (`128` bins covering `30 Hz .. 11 kHz`).
pub const DEFAULT_N_MELS: usize = 128;

/// Default STFT frame rate in frames per second (`100` fps = `10 ms` hop).
pub const DEFAULT_STFT_FPS: u16 = 100;

/// Minimum Mel filterbank frequency in Hz.
const MEL_MIN_HZ: f64 = 30.0;

/// Maximum Mel filterbank frequency in Hz (clamped below Nyquist).
const MEL_MAX_HZ: f64 = 11_000.0;

/// Log compression factor `ln(1 + LOG_MEL_SCALE * energy)`.
const LOG_MEL_SCALE: f32 = 1_000.0;

/// Contiguous row-major `[frames, n_mels]` log-Mel spectrogram emitted by [`StreamingStft`].
#[derive(Debug, Clone, PartialEq)]
pub struct MelSpectrogram {
    /// Row-major `f32` data of length `frames * n_mels`.
    pub data: Vec<f32>,
    /// Number of time frames (`T`).
    pub frames: usize,
    /// Number of Mel frequency bands per frame (`M`, typically `128`).
    pub n_mels: usize,
    /// Exact frame rate in Hz (`sample_rate_hz / hop_size`).
    pub frame_rate_hz: f32,
    /// Source audio sample rate in Hz.
    pub sample_rate_hz: u32,
    /// Total source audio samples processed.
    pub total_samples: u64,
}

impl MelSpectrogram {
    /// Returns the `n_mels`-element Mel frame slice at `frame_idx`, or `None` if out of bounds.
    #[must_use]
    pub fn frame(&self, frame_idx: usize) -> Option<&[f32]> {
        if frame_idx >= self.frames || self.n_mels == 0 {
            return None;
        }
        let start = frame_idx * self.n_mels;
        self.data.get(start..start + self.n_mels)
    }

    /// Returns track duration in seconds derived from `total_samples` and `sample_rate_hz`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn duration_sec(&self) -> f64 {
        if self.sample_rate_hz == 0 {
            0.0
        } else {
            (self.total_samples as f64) / f64::from(self.sample_rate_hz)
        }
    }

    /// Resamples the time axis of this spectrogram to `target_fps` (e.g., `100 fps -> 50 fps`
    /// for 50 fps neural beat models) using linear/box interpolation.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn resample_time(&self, target_fps: f32) -> Self {
        if self.frames == 0
            || self.n_mels == 0
            || target_fps <= 0.0
            || (self.frame_rate_hz - target_fps).abs() < 0.25
        {
            return self.clone();
        }

        let ratio = f64::from(self.frame_rate_hz) / f64::from(target_fps);
        let out_frames = (((self.frames as f64) / ratio).round() as usize).max(1);
        let m = self.n_mels;
        let mut out = vec![0.0_f32; out_frames * m];

        if ratio >= 1.5 {
            // Downsampling (e.g., 100 fps -> 50 fps): box-average contributing source frames.
            for t_out in 0..out_frames {
                let src_start = ((t_out as f64) * ratio).floor() as usize;
                let src_end = ((((t_out + 1) as f64) * ratio).floor() as usize)
                    .max(src_start + 1)
                    .min(self.frames);
                let count = (src_end - src_start).max(1) as f32;
                let inv = 1.0 / count;
                let dst = &mut out[t_out * m..(t_out + 1) * m];
                for t_in in src_start..src_end {
                    let src = &self.data[t_in * m..(t_in + 1) * m];
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d += s * inv;
                    }
                }
            }
        } else {
            // Linear interpolation for mild rate adjustments or upsampling.
            let max_src = self.frames - 1;
            for t_out in 0..out_frames {
                let pos = (t_out as f64) * ratio;
                let i0 = (pos.floor() as usize).min(max_src);
                let i1 = (i0 + 1).min(max_src);
                let alpha = (pos - (i0 as f64)) as f32;
                let one_minus = 1.0 - alpha;
                let s0 = &self.data[i0 * m..(i0 + 1) * m];
                let s1 = &self.data[i1 * m..(i1 + 1) * m];
                let dst = &mut out[t_out * m..(t_out + 1) * m];
                for k in 0..m {
                    dst[k] = s0[k].mul_add(one_minus, s1[k] * alpha);
                }
            }
        }

        Self {
            data: out,
            frames: out_frames,
            n_mels: m,
            frame_rate_hz: target_fps,
            sample_rate_hz: self.sample_rate_hz,
            total_samples: self.total_samples,
        }
    }
}

/// Sparse triangular Mel filter band.
#[derive(Debug, Clone)]
struct MelBand {
    start_bin: usize,
    weights: Vec<f32>,
}

/// Shared single-pass streaming FP32 STFT computing both [`MelSpectrogram`] and [`KeyDetector`].
pub struct StreamingStft {
    fft_size: usize,
    hop_size: usize,
    n_mels: usize,
    sample_rate_hz: u32,
    frame_rate_hz: f32,

    // Half-size complex FFT for 2× faster real-to-complex transform.
    half_fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    twiddles: Vec<Complex<f32>>,
    fft_buf: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    magnitudes: Vec<f32>,

    // Reusable sliding mono sample buffer (zero per-chunk heap allocation).
    ring_mono: Vec<f32>,
    total_samples: u64,

    // Sparse Mel filterbank & output accumulator.
    mel_bands: Vec<MelBand>,
    mel_data: Vec<f32>,
    mel_frames: usize,

    // Inline 12-bin chromagram key detector sharing every STFT frame.
    key_detector: KeyDetector,
}

impl std::fmt::Debug for StreamingStft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingStft")
            .field("fft_size", &self.fft_size)
            .field("hop_size", &self.hop_size)
            .field("n_mels", &self.n_mels)
            .field("sample_rate_hz", &self.sample_rate_hz)
            .field("frame_rate_hz", &self.frame_rate_hz)
            .field("mel_frames", &self.mel_frames)
            .field("total_samples", &self.total_samples)
            .finish_non_exhaustive()
    }
}

impl StreamingStft {
    /// Creates a streaming FP32 STFT engine pre-allocated for `4,096`-frame streaming chunks.
    ///
    /// - `fft_size` is rounded up to an even size `>= 64` (default [`DEFAULT_FFT_SIZE`] = `2048`).
    /// - `target_fps` sets the hop rate (e.g. `100` or `50` fps).
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn new(
        sample_rate_hz: u32,
        fft_size: usize,
        target_fps: u16,
        n_mels: usize,
        estimated_total_frames: Option<u64>,
    ) -> Self {
        let sr = sample_rate_hz.max(1);
        let n_fft = (fft_size.max(64) + 1) & !1;
        let half_n = n_fft / 2;
        let fps = u32::from(target_fps.max(1));
        let hop_size = ((f64::from(sr) / f64::from(fps)).round() as usize).max(1);
        let frame_rate_hz = (f64::from(sr) / (hop_size as f64)) as f32;

        let mut planner = FftPlanner::<f32>::new();
        let half_fft = planner.plan_fft_forward(half_n);
        let scratch_len = half_fft.get_inplace_scratch_len();

        // Periodic Hann window normalized for consistent magnitude scaling.
        let mut window = Vec::with_capacity(n_fft);
        for i in 0..n_fft {
            let phase = (2.0 * PI * (i as f64)) / (n_fft as f64);
            window.push((0.5 * (1.0 - phase.cos())) as f32);
        }

        // Precompute W_N^k = exp(-j * 2 * pi * k / N) for k = 0..half_n.
        let mut twiddles = Vec::with_capacity(half_n);
        for k in 0..half_n {
            let angle = -2.0 * PI * (k as f64) / (n_fft as f64);
            let (s, c) = angle.sin_cos();
            twiddles.push(Complex::new(c as f32, s as f32));
        }

        let mel_bands = build_mel_filterbank(n_fft, sr, n_mels.max(1));
        let est_mel_frames = estimated_total_frames.map_or(0, |frames| {
            usize::try_from(frames / (hop_size as u64)).unwrap_or(0) + 2
        });

        // Pre-pad ring buffer with fft_size / 2 zeros so frame 0 is centered at t = 0.0 s!
        let mut ring_mono =
            Vec::with_capacity(n_fft + opendj_decode::DECODED_CHUNK_FRAMES + hop_size);
        ring_mono.resize(half_n, 0.0);

        Self {
            fft_size: n_fft,
            hop_size,
            n_mels: mel_bands.len(),
            sample_rate_hz: sr,
            frame_rate_hz,
            half_fft,
            window,
            twiddles,
            fft_buf: vec![Complex::new(0.0, 0.0); half_n],
            fft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            magnitudes: vec![0.0; half_n + 1],
            ring_mono,
            total_samples: 0,
            mel_bands,
            mel_data: Vec::with_capacity(est_mel_frames.saturating_mul(n_mels.max(1))),
            mel_frames: 0,
            key_detector: KeyDetector::new(n_fft, sr),
        }
    }

    /// Creates a [`StreamingStft`] with default parameters (`2048`-pt FFT, `128` Mel bins).
    #[must_use]
    pub fn with_defaults(
        sample_rate_hz: u32,
        target_fps: u16,
        estimated_total_frames: Option<u64>,
    ) -> Self {
        Self::new(
            sample_rate_hz,
            DEFAULT_FFT_SIZE,
            target_fps,
            DEFAULT_N_MELS,
            estimated_total_frames,
        )
    }

    /// Streams a planar stereo `f32` chunk into the shared STFT, updating both Mel spectrogram
    /// and chromagram [`KeyDetector`] inline.
    pub fn process_chunk(&mut self, left: &[f32], right: &[f32]) {
        let n = left.len().min(right.len());
        if n == 0 {
            return;
        }
        self.total_samples = self.total_samples.saturating_add(n as u64);

        // Append mono mix into reusable sliding ring buffer (zero reallocation for <= 4096 chunks).
        let base_len = self.ring_mono.len();
        self.ring_mono.reserve(n);
        for (&l, &r) in left[..n].iter().zip(&right[..n]) {
            self.ring_mono.push(f32::midpoint(l, r));
        }
        debug_assert_eq!(self.ring_mono.len(), base_len + n);

        let mut consumed = 0_usize;
        while consumed + self.fft_size <= self.ring_mono.len() {
            self.process_frame_at(consumed);
            consumed += self.hop_size;
        }

        if consumed > 0 {
            let remaining = self.ring_mono.len() - consumed;
            self.ring_mono.copy_within(consumed.., 0);
            self.ring_mono.truncate(remaining);
        }
    }

    /// Processes a single windowed frame at `self.ring_mono[offset..offset + fft_size]`.
    #[allow(clippy::cast_precision_loss)]
    fn process_frame_at(&mut self, offset: usize) {
        let half_n = self.fft_size / 2;
        let inv_n = 1.0_f32 / (self.fft_size as f32);
        let frame = &self.ring_mono[offset..offset + self.fft_size];

        // Pack even/odd real samples into half-size complex FFT buffer.
        for i in 0..half_n {
            let re = frame[2 * i] * self.window[2 * i];
            let im = frame[2 * i + 1] * self.window[2 * i + 1];
            self.fft_buf[i] = Complex::new(re, im);
        }

        self.half_fft
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        // Unpack half-size complex FFT into exact N/2 + 1 real-FFT magnitudes.
        let z0 = self.fft_buf[0];
        self.magnitudes[0] = (z0.re + z0.im).abs() * inv_n;
        self.magnitudes[half_n] = (z0.re - z0.im).abs() * inv_n;

        for k in 1..half_n {
            let z_pos = self.fft_buf[k];
            let z_neg_conj = self.fft_buf[half_n - k].conj();

            let even_part = (z_pos + z_neg_conj) * 0.5;
            let diff_part = (z_pos - z_neg_conj) * 0.5;
            // O[k] = -j * diff_part = (diff_part.im, -diff_part.re)
            let odd_part = Complex::new(diff_part.im, -diff_part.re);
            let xk = even_part + self.twiddles[k] * odd_part;
            self.magnitudes[k] = xk.norm() * inv_n;
        }

        // 1. Feed shared magnitudes to chromagram key detector.
        self.key_detector.accumulate_magnitudes(&self.magnitudes);

        // 2. Project sparse Mel filterbank and apply log(1 + 1000 * mel_energy).
        for band in &self.mel_bands {
            let mut acc = 0.0_f32;
            let mags = &self.magnitudes[band.start_bin..band.start_bin + band.weights.len()];
            for (&m, &w) in mags.iter().zip(&band.weights) {
                acc = m.mul_add(w, acc);
            }
            self.mel_data.push((acc * LOG_MEL_SCALE).ln_1p());
        }
        self.mel_frames += 1;
    }

    /// Flushes trailing half-window padding and returns the completed [`MelSpectrogram`] and
    /// optional [`KeyEstimate`].
    #[must_use]
    pub fn finish(mut self) -> (MelSpectrogram, Option<KeyEstimate>) {
        if self.total_samples > 0 {
            let half_n = self.fft_size / 2;
            self.ring_mono.resize(self.ring_mono.len() + half_n, 0.0);
            let mut consumed = 0_usize;
            while consumed + self.fft_size <= self.ring_mono.len() {
                self.process_frame_at(consumed);
                consumed += self.hop_size;
            }
        }

        let key = self.key_detector.finish();
        let mel = MelSpectrogram {
            data: self.mel_data,
            frames: self.mel_frames,
            n_mels: self.n_mels,
            frame_rate_hz: self.frame_rate_hz,
            sample_rate_hz: self.sample_rate_hz,
            total_samples: self.total_samples,
        };
        (mel, key)
    }
}

#[inline]
fn hz_to_mel(hz: f64) -> f64 {
    2_595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2_595.0) - 1.0)
}

/// Builds a sparse area-normalized triangular Mel filterbank for `(fft_size, sample_rate_hz)`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn build_mel_filterbank(fft_size: usize, sample_rate_hz: u32, n_mels: usize) -> Vec<MelBand> {
    let fs = f64::from(sample_rate_hz.max(1));
    let nyquist = 0.5 * fs;
    let f_min = MEL_MIN_HZ.min(0.4 * nyquist);
    let f_max = MEL_MAX_HZ.min(0.98 * nyquist).max(f_min + 10.0);

    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let n_bins = fft_size / 2 + 1;

    let mut hz_points = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let frac = (i as f64) / ((n_mels + 1) as f64);
        hz_points.push(mel_to_hz(mel_min + frac * (mel_max - mel_min)));
    }

    let bin_hz = fs / (fft_size as f64);
    let mut bands = Vec::with_capacity(n_mels);

    for m in 0..n_mels {
        let f_left = hz_points[m];
        let f_center = hz_points[m + 1];
        let f_right = hz_points[m + 2];

        let mut start_bin = ((f_left / bin_hz).floor() as usize).min(n_bins - 1);
        let mut end_bin = ((f_right / bin_hz).ceil() as usize).min(n_bins - 1);
        if end_bin < start_bin {
            end_bin = start_bin;
        }

        let mut weights = Vec::with_capacity(end_bin - start_bin + 1);
        let mut sum = 0.0_f64;
        for bin in start_bin..=end_bin {
            let f = (bin as f64) * bin_hz;
            let w = if f <= f_left || f >= f_right {
                0.0
            } else if f <= f_center {
                let denom = (f_center - f_left).max(1e-9);
                (f - f_left) / denom
            } else {
                let denom = (f_right - f_center).max(1e-9);
                (f_right - f) / denom
            };
            weights.push(w as f32);
            sum += w;
        }

        // If the narrow lowest Mel band fell between FFT bins, anchor to the nearest bin.
        if sum <= 1e-9 {
            let center_bin = ((f_center / bin_hz).round() as usize).min(n_bins - 1);
            start_bin = center_bin;
            weights.clear();
            weights.push(1.0);
        } else {
            let norm = (1.0 / sum) as f32;
            for w in &mut weights {
                *w *= norm;
            }
        }

        bands.push(MelBand { start_bin, weights });
    }

    bands
}

#[cfg(test)]
mod tests {
    use super::*;
    use opendj_core::MusicalKey;

    #[test]
    fn half_size_real_fft_unpack_matches_full_complex_fft() {
        let n_fft = 2_048_usize;
        let sr = 44_100_u32;
        let mut stft = StreamingStft::new(sr, n_fft, 100, 32, Some(n_fft as u64));

        let signal: Vec<f32> = (0..n_fft)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f64 / f64::from(sr);
                #[allow(clippy::cast_possible_truncation)]
                let s = (0.6 * (2.0 * PI * 440.0 * t).sin()
                    + 0.3 * (2.0 * PI * 1_320.0 * t).cos()
                    + 0.1 * (2.0 * PI * 6_000.0 * t).sin()) as f32;
                s
            })
            .collect();

        // Place signal directly at offset 0 of ring_mono and run process_frame_at(0).
        stft.ring_mono.clear();
        stft.ring_mono.extend_from_slice(&signal);
        stft.process_frame_at(0);

        // Reference full N-point complex FFT.
        let mut planner = FftPlanner::<f32>::new();
        let full_fft = planner.plan_fft_forward(n_fft);
        let mut ref_buf: Vec<Complex<f32>> = signal
            .iter()
            .zip(&stft.window)
            .map(|(&s, &w)| Complex::new(s * w, 0.0))
            .collect();
        full_fft.process(&mut ref_buf);

        #[allow(clippy::cast_precision_loss)]
        let inv_n = 1.0 / (n_fft as f32);
        let mut max_err = 0.0_f32;
        for k in 0..=(n_fft / 2) {
            let expected = ref_buf[k].norm() * inv_n;
            let actual = stft.magnitudes[k];
            max_err = max_err.max((expected - actual).abs());
        }
        assert!(
            max_err < 1e-5,
            "packed real FFT diverged from full complex FFT: max_err={max_err}"
        );
    }

    #[test]
    fn stft_detects_a_minor_and_c_major_harmonic_tracks() {
        let sr = 44_100_u32;
        let n = sr as usize * 3;

        let synth_chord = |freqs: &[f64]| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let t = i as f64 / f64::from(sr);
                    let mut sum = 0.0_f64;
                    for &f in freqs {
                        // Fundamental + soft 2nd harmonic for realistic musical timbre.
                        sum += (2.0 * PI * f * t).sin() + 0.35 * (2.0 * PI * 2.0 * f * t).sin();
                    }
                    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                    let v = (sum / (freqs.len() as f64 * 1.5)) as f32;
                    v
                })
                .collect()
        };

        // A minor: A3 (220.0), C4 (261.63), E4 (329.63)
        let am_pcm = synth_chord(&[220.0, 261.625_6, 329.627_6]);
        let mut stft_am = StreamingStft::with_defaults(sr, 100, Some(n as u64));
        for chunk in am_pcm.chunks(opendj_decode::DECODED_CHUNK_FRAMES) {
            stft_am.process_chunk(chunk, chunk);
        }
        let (mel_am, key_am) = stft_am.finish();
        assert!(mel_am.frames >= 280);
        assert_eq!(mel_am.n_mels, DEFAULT_N_MELS);
        assert_eq!(key_am.map(|k| k.key), Some(MusicalKey::Am));

        // C major: C4 (261.63), E4 (329.63), G4 (392.00)
        let c_pcm = synth_chord(&[261.625_6, 329.627_6, 391.995_4]);
        let mut stft_c = StreamingStft::with_defaults(sr, 100, Some(n as u64));
        for chunk in c_pcm.chunks(opendj_decode::DECODED_CHUNK_FRAMES) {
            stft_c.process_chunk(chunk, chunk);
        }
        let (mel_c, key_c) = stft_c.finish();
        assert_eq!(key_c.map(|k| k.key), Some(MusicalKey::C));

        // Verify resampling 100 fps -> 50 fps preserves shape & finite values.
        let mel_50 = mel_c.resample_time(50.0);
        assert!((mel_50.frame_rate_hz - 50.0).abs() < 0.1);
        assert!(mel_50.frames >= 140 && mel_50.frames <= 165);
        assert!(mel_50.data.iter().all(|v| v.is_finite()));
    }
}
