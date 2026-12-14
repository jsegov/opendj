//! Pre-allocated, zero-allocation pure-Rust real-time WSOLA (Waveform Similarity Overlap-Add)
//! time-stretcher for Key Lock / Master Tempo.
//!
//! Architecture:
//! - Uses a 50%-overlap Hann window (`N = 2048`, synthesis hop `H_s = 1024`) satisfying exact
//!   constant-overlap-add (`w[k] + w[k + N/2] == 1.0`).
//! - Reads grains directly from the in-RAM decoded stereo PCM at constant musical pitch
//!   (`pitch_step = track_sr / output_sr`), while advancing the analysis position at the deck's
//!   tempo ratio (`H_a = H_s * tempo_ratio * pitch_step`).
//! - Cross-correlates candidate grain splice offsets (`±512` samples, coarse-to-fine exact search)
//!   against the previous grain's natural continuation template so consecutive grains overlap in
//!   phase, preserving pitch across `±16%` and `±50%` tempo shifts.
//! - All scratch buffers are pre-allocated once in [`WsolaTimeStretcher::new`]; zero heap
//!   allocations occur during playback or seek resets.

use std::f32::consts::PI;

use crate::pitch::resample_stereo_cubic;

/// WSOLA synthesis grain window size in output samples (~46.4 ms @ 44.1 kHz).
pub const WSOLA_WINDOW_SIZE: usize = 2_048;

/// Synthesis hop size (`50%` overlap for exact Hann COLA = `1.0`).
pub const WSOLA_HOP_SIZE: usize = WSOLA_WINDOW_SIZE / 2;

/// Maximum splice alignment search offset in samples (`±512` samples ≈ ±11.6 ms @ 44.1 kHz).
pub const WSOLA_SEARCH_TOLERANCE: usize = 512;

/// Number of mono samples compared during cross-correlation splice alignment.
pub const WSOLA_CORR_LEN: usize = 512;

/// Coarse search stride before fine `±WSOLA_COARSE_STEP` refinement.
const WSOLA_COARSE_STEP: usize = 4;

/// Short anti-click ramp on first grain after seek/reset (keeps hot-cue attack instantaneous).
const STARTUP_FADE_SAMPLES: usize = 32;

/// Real-time stereo WSOLA time-stretcher with zero runtime allocations.
#[derive(Debug, Clone)]
pub struct WsolaTimeStretcher {
    /// Pre-computed periodic Hann window of length [`WSOLA_WINDOW_SIZE`].
    hann: Vec<f32>,
    /// Left-channel overlap-add buffer (`len == WSOLA_WINDOW_SIZE`).
    ola_left: Vec<f32>,
    /// Right-channel overlap-add buffer (`len == WSOLA_WINDOW_SIZE`).
    ola_right: Vec<f32>,
    /// Ready left-channel output samples (`len == WSOLA_HOP_SIZE`).
    out_left: Vec<f32>,
    /// Ready right-channel output samples (`len == WSOLA_HOP_SIZE`).
    out_right: Vec<f32>,
    /// Mono natural continuation template from the previous grain (`len == WSOLA_CORR_LEN`).
    template: Vec<f32>,
    /// Mono candidate search strip (`len == WSOLA_CORR_LEN + 2 * WSOLA_SEARCH_TOLERANCE`).
    search_buf: Vec<f32>,
    /// Next output sample index in `out_left` / `out_right`.
    out_read_idx: usize,
    /// Number of valid output samples currently buffered (`0` or `WSOLA_HOP_SIZE`).
    out_avail: usize,
    /// Whether at least one grain has been synthesized since the last [`Self::reset`].
    initialized: bool,
    /// Track frame start coordinate of the previously placed grain.
    prev_grain_start: f64,
}

impl Default for WsolaTimeStretcher {
    fn default() -> Self {
        Self::new()
    }
}

impl WsolaTimeStretcher {
    /// Allocates all internal Hann, overlap-add, output, and cross-correlation buffers once.
    #[must_use]
    pub fn new() -> Self {
        let mut hann = Vec::with_capacity(WSOLA_WINDOW_SIZE);
        #[allow(clippy::cast_precision_loss)]
        let inv_n = 1.0 / (WSOLA_WINDOW_SIZE as f32);
        for k in 0..WSOLA_WINDOW_SIZE {
            #[allow(clippy::cast_precision_loss)]
            let phase = 2.0 * PI * (k as f32) * inv_n;
            hann.push(0.5 * (1.0 - phase.cos()));
        }

        Self {
            hann,
            ola_left: vec![0.0_f32; WSOLA_WINDOW_SIZE],
            ola_right: vec![0.0_f32; WSOLA_WINDOW_SIZE],
            out_left: vec![0.0_f32; WSOLA_HOP_SIZE],
            out_right: vec![0.0_f32; WSOLA_HOP_SIZE],
            template: vec![0.0_f32; WSOLA_CORR_LEN],
            search_buf: vec![0.0_f32; WSOLA_CORR_LEN + 2 * WSOLA_SEARCH_TOLERANCE],
            out_read_idx: 0,
            out_avail: 0,
            initialized: false,
            prev_grain_start: 0.0,
        }
    }

    /// Resets overlap-add and buffered state without freeing or reallocating any memory.
    ///
    /// Call on track load, seek, hot-cue jump, or Key Lock toggle.
    pub fn reset(&mut self) {
        self.ola_left.fill(0.0);
        self.ola_right.fill(0.0);
        self.out_left.fill(0.0);
        self.out_right.fill(0.0);
        self.out_read_idx = 0;
        self.out_avail = 0;
        self.initialized = false;
        self.prev_grain_start = 0.0;
    }

    /// Produces the next stereo output frame with constant musical pitch while following the
    /// deck's playhead `nominal_pos` (which advances externally at the desired tempo).
    ///
    /// - `pitch_step` is `track_sample_rate_hz / output_sample_rate_hz` (`1.0` when rates match).
    /// - `loop_bounds` wraps grain reads seamlessly across `[loop_in, loop_out)` when looping.
    /// - Zero heap allocations.
    #[must_use]
    pub fn next_frame(
        &mut self,
        left: &[f32],
        right: &[f32],
        nominal_pos: f64,
        pitch_step: f64,
        reverse: bool,
        loop_bounds: Option<(usize, usize)>,
    ) -> (f32, f32) {
        let frames = left.len().min(right.len());
        if frames == 0 || !nominal_pos.is_finite() || pitch_step <= 0.0 {
            return (0.0, 0.0);
        }

        if self.out_read_idx >= self.out_avail {
            self.synthesize_hop(
                &left[..frames],
                &right[..frames],
                nominal_pos,
                pitch_step,
                reverse,
                loop_bounds,
            );
        }

        let idx = self.out_read_idx;
        self.out_read_idx = (idx + 1).min(self.out_avail);
        (self.out_left[idx], self.out_right[idx])
    }

    #[inline]
    fn wrap_pos(pos: f64, frames: usize, loop_bounds: Option<(usize, usize)>) -> f64 {
        if let Some((loop_in, loop_out)) = loop_bounds
            && loop_out > loop_in
            && loop_out <= frames
        {
            #[allow(clippy::cast_precision_loss)]
            let in_f = loop_in as f64;
            #[allow(clippy::cast_precision_loss)]
            let span_f = (loop_out - loop_in) as f64;
            if pos >= in_f - span_f && pos <= in_f + 2.0 * span_f {
                let rel = (pos - in_f).rem_euclid(span_f);
                return in_f + rel;
            }
        }
        pos
    }

    fn synthesize_hop(
        &mut self,
        left: &[f32],
        right: &[f32],
        nominal_pos: f64,
        pitch_step: f64,
        reverse: bool,
        loop_bounds: Option<(usize, usize)>,
    ) {
        let frames = left.len();
        let read_step = if reverse { -pitch_step } else { pitch_step };

        if !self.initialized {
            // First grain after seek/reset: preserve immediate transient attack on [0..H_s]
            // (with tiny anti-click ramp) and apply Hann fade-out on [H_s..N].
            let grain_start = Self::wrap_pos(nominal_pos, frames, loop_bounds);
            for k in 0..WSOLA_HOP_SIZE {
                #[allow(clippy::cast_precision_loss)]
                let pos = Self::wrap_pos(grain_start + (k as f64) * read_step, frames, loop_bounds);
                let (l, r) = resample_stereo_cubic(left, right, pos, loop_bounds);
                let gain = if k < STARTUP_FADE_SAMPLES {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        (k as f32) / (STARTUP_FADE_SAMPLES as f32)
                    }
                } else {
                    1.0
                };
                self.out_left[k] = l * gain;
                self.out_right[k] = r * gain;
            }
            for k in 0..WSOLA_HOP_SIZE {
                let win_idx = WSOLA_HOP_SIZE + k;
                #[allow(clippy::cast_precision_loss)]
                let pos = Self::wrap_pos(
                    grain_start + (win_idx as f64) * read_step,
                    frames,
                    loop_bounds,
                );
                let (l, r) = resample_stereo_cubic(left, right, pos, loop_bounds);
                let w = self.hann[win_idx];
                self.ola_left[k] = l * w;
                self.ola_right[k] = r * w;
            }
            self.prev_grain_start = grain_start;
            self.initialized = true;
            self.out_read_idx = 0;
            self.out_avail = WSOLA_HOP_SIZE;
            return;
        }

        // Natural continuation position where the fading-out tail of the previous grain begins.
        #[allow(clippy::cast_precision_loss)]
        let hop_delta = (WSOLA_HOP_SIZE as f64) * read_step;
        let natural_pos = Self::wrap_pos(self.prev_grain_start + hop_delta, frames, loop_bounds);

        // Fill mono template from the natural continuation of the previous grain.
        let mut template_energy = 0.0_f32;
        for (k, dst) in self.template.iter_mut().enumerate().take(WSOLA_CORR_LEN) {
            #[allow(clippy::cast_precision_loss)]
            let pos = Self::wrap_pos(natural_pos + (k as f64) * read_step, frames, loop_bounds);
            let (l, r) = resample_stereo_cubic(left, right, pos, loop_bounds);
            let mono = f32::midpoint(l, r);
            *dst = mono;
            template_energy += mono * mono;
        }

        // Fill candidate search strip centered at `nominal_pos`.
        #[allow(clippy::cast_precision_loss)]
        let search_origin = nominal_pos - (WSOLA_SEARCH_TOLERANCE as f64) * read_step;
        for (i, dst) in self.search_buf.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let pos = Self::wrap_pos(search_origin + (i as f64) * read_step, frames, loop_bounds);
            let (l, r) = resample_stereo_cubic(left, right, pos, loop_bounds);
            *dst = f32::midpoint(l, r);
        }

        let best_offset = self.find_best_splice_offset(template_energy);
        #[allow(clippy::cast_precision_loss)]
        let chosen_start = Self::wrap_pos(
            nominal_pos + (best_offset as f64) * read_step,
            frames,
            loop_bounds,
        );

        // Overlap-add incoming grain's first half [0..H_s] with previous grain's fading-out tail
        // currently stored in `ola_*[0..H_s]`, producing ready output `out_*[0..H_s]`.
        for k in 0..WSOLA_HOP_SIZE {
            #[allow(clippy::cast_precision_loss)]
            let pos = Self::wrap_pos(chosen_start + (k as f64) * read_step, frames, loop_bounds);
            let (l, r) = resample_stereo_cubic(left, right, pos, loop_bounds);
            let w = self.hann[k];
            self.out_left[k] = self.ola_left[k] + l * w;
            self.out_right[k] = self.ola_right[k] + r * w;
        }

        // Store incoming grain's fading-out tail [H_s..N] into `ola_*[0..H_s]` for the next hop.
        for k in 0..WSOLA_HOP_SIZE {
            let win_idx = WSOLA_HOP_SIZE + k;
            #[allow(clippy::cast_precision_loss)]
            let pos = Self::wrap_pos(
                chosen_start + (win_idx as f64) * read_step,
                frames,
                loop_bounds,
            );
            let (l, r) = resample_stereo_cubic(left, right, pos, loop_bounds);
            let w = self.hann[win_idx];
            self.ola_left[k] = l * w;
            self.ola_right[k] = r * w;
        }

        self.prev_grain_start = chosen_start;
        self.out_read_idx = 0;
        self.out_avail = WSOLA_HOP_SIZE;
    }

    fn find_best_splice_offset(&self, template_energy: f32) -> isize {
        if template_energy <= 1e-12 {
            return 0;
        }
        let max_shift = 2 * WSOLA_SEARCH_TOLERANCE;
        let center = WSOLA_SEARCH_TOLERANCE;

        // Coarse pass (stride = WSOLA_COARSE_STEP).
        let mut best_idx = center;
        let mut best_score = f32::NEG_INFINITY;
        let mut idx = 0;
        while idx <= max_shift {
            let score = self.normalized_corr(idx, template_energy);
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
            idx += WSOLA_COARSE_STEP;
        }

        // Fine refinement around `best_idx`.
        let lo = best_idx.saturating_sub(WSOLA_COARSE_STEP);
        let hi = (best_idx + WSOLA_COARSE_STEP).min(max_shift);
        for candidate in lo..=hi {
            let score = self.normalized_corr(candidate, template_energy);
            if score > best_score {
                best_score = score;
                best_idx = candidate;
            }
        }

        #[allow(clippy::cast_possible_wrap)]
        {
            (best_idx as isize) - (center as isize)
        }
    }

    #[inline]
    fn normalized_corr(&self, strip_offset: usize, template_energy: f32) -> f32 {
        let cand = &self.search_buf[strip_offset..strip_offset + WSOLA_CORR_LEN];
        let mut dot = 0.0_f32;
        let mut cand_energy = 0.0_f32;
        for (&t, &c) in self.template.iter().zip(cand.iter()) {
            dot += t * c;
            cand_energy += c * c;
        }
        let denom = (template_energy * cand_energy).sqrt();
        if denom <= 1e-12 { 0.0 } else { dot / denom }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hann_window_satisfies_exact_cola() {
        let wsola = WsolaTimeStretcher::new();
        for k in 0..WSOLA_HOP_SIZE {
            let sum = wsola.hann[k] + wsola.hann[k + WSOLA_HOP_SIZE];
            assert!((sum - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn wsola_preserves_440hz_sine_frequency_at_110_percent_tempo() {
        let sr = 44_100_usize;
        let len = sr * 2;
        let freq = 440.0_f64;
        let pcm: Vec<f32> = (0..len)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = (i as f64) / (sr as f64);
                #[allow(clippy::cast_possible_truncation)]
                let s = (2.0 * std::f64::consts::PI * freq * t).sin() as f32;
                s
            })
            .collect();

        let mut wsola = WsolaTimeStretcher::new();
        let mut pos = 0.0_f64;
        let tempo = 1.10_f64;
        let render_frames = sr; // 1 second of output
        let mut out = Vec::with_capacity(render_frames);
        for _ in 0..render_frames {
            let (l, _) = wsola.next_frame(&pcm, &pcm, pos, 1.0, false, None);
            out.push(l);
            pos += tempo;
        }

        // Count rising zero-crossings over steady middle region [0.1s .. 0.9s].
        let start = sr / 10;
        let end = (sr * 9) / 10;
        let mut crossings = 0_usize;
        for w in out[start..end].windows(2) {
            if w[0] <= 0.0 && w[1] > 0.0 {
                crossings += 1;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let est_hz = (crossings as f64) / 0.8;
        assert!(
            (est_hz - 440.0).abs() < 4.0,
            "expected ~440 Hz with Key Lock ON at 1.10x tempo, got {est_hz:.2} Hz"
        );
    }
}
