//! Single-pass ITU-R BS.1770-4 / EBU R128 loudness, true peak, LRA, and DJ `AutoGain` analyzer.
//!
//! Processes 100% of every track's stereo PCM stream (never skipping chunks) in L1-resident
//! chunks with zero per-chunk heap allocations and zero `unsafe` code:
//! - Exact BS.1770-4 K-weighting (Stage 1 high-shelf + Stage 2 RLB high-pass) vectorized over
//!   stereo `[L, R]` via `wide::f64x2`.
//! - 400 ms sliding gating blocks (75% overlap / 100 ms step) with `-70.0 LUFS` absolute and
//!   `-10.0 LU` relative gating.
//! - 3.0 s short-term sliding blocks for EBU R128 loudness range (LRA = `P95 - P10`).
//! - 4× oversampled polyphase windowed-sinc true peak (`dBTP`) with exact peak-gated skip.

use std::f64::consts::PI;

use opendj_core::LoudnessInfo;
use wide::f64x2;

/// Default target playback reference loudness in LUFS for DJ `AutoGain`.
pub const DEFAULT_TARGET_LUFS: f32 = -14.0;

/// Hop spacing in seconds for sliding 400 ms momentary and 3.0 s short-term loudness curves.
pub const LOUDNESS_CURVE_HOP_SEC: f32 = 0.1;

/// Retained time-series loudness curves captured during Pass-1 BS.1770-4 measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct LoudnessCurves {
    /// Sliding 400 ms momentary loudness values in LUFS at `hop_sec` spacing.
    pub blocks_400ms_lufs: Vec<f32>,
    /// Sliding 3.0 s short-term loudness values in LUFS at `hop_sec` spacing.
    pub blocks_3s_lufs: Vec<f32>,
    /// Hop spacing in seconds between consecutive curve points (`0.1` s = 10 Hz).
    pub hop_sec: f32,
}

/// Absolute gating threshold in LUFS per ITU-R BS.1770-4.
const ABS_GATE_LUFS: f64 = -70.0;

/// Relative gating offset in LU per ITU-R BS.1770-4.
const REL_GATE_LU: f64 = -10.0;

/// Relative gating offset in LU for EBU R128 Loudness Range (LRA).
const LRA_REL_GATE_LU: f64 = -20.0;

/// BS.1770-4 loudness offset constant (`-0.691`).
const BS1770_OFFSET_DB: f64 = -0.691;

/// Floor loudness reported for completely silent streams.
const SILENCE_LUFS: f32 = -120.0;

/// Stereo (`[L, R]`) double-precision TDF-II biquad filter (`wide::f64x2`).
#[derive(Debug, Clone, Copy)]
struct StereoBiquadF64 {
    b0: f64x2,
    b1: f64x2,
    b2: f64x2,
    a1: f64x2,
    a2: f64x2,
    z1: f64x2,
    z2: f64x2,
}

impl StereoBiquadF64 {
    fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0: f64x2::splat(b0),
            b1: f64x2::splat(b1),
            b2: f64x2::splat(b2),
            a1: f64x2::splat(a1),
            a2: f64x2::splat(a2),
            z1: f64x2::ZERO,
            z2: f64x2::ZERO,
        }
    }

    #[inline]
    fn step(&mut self, x: f64x2) -> f64x2 {
        let y = x.mul_add(self.b0, self.z1);
        let next_z1 = y.mul_neg_add(self.a1, x.mul_add(self.b1, self.z2));
        let next_z2 = y.mul_neg_add(self.a2, x * self.b2);
        self.z1 = next_z1;
        self.z2 = next_z2;
        y
    }
}

/// Computes exact BS.1770-4 K-weighting Stage 1 (pre-filter high-shelf) & Stage 2 (RLB high-pass)
/// coefficients for any sample rate (`48 kHz` uses exact standard table constants; arbitrary rates
/// use the exact Brecht De Man bilinear-transformed analog prototype).
fn k_weighting_stages(sample_rate_hz: u32) -> (StereoBiquadF64, StereoBiquadF64) {
    if sample_rate_hz == 48_000 {
        let stage1 = StereoBiquadF64::new(
            1.535_124_859_586_97,
            -2.691_696_189_406_38,
            1.198_392_810_852_85,
            -1.690_659_293_182_41,
            0.732_480_774_215_85,
        );
        let stage2 =
            StereoBiquadF64::new(1.0, -2.0, 1.0, -1.990_047_454_833_98, 0.990_072_250_366_21);
        return (stage1, stage2);
    }

    let fs = f64::from(sample_rate_hz.max(8_000));

    // Stage 1: high-shelf pre-filter (+4 dB acoustic head model).
    let f0_1 = 1_681.974_450_955_533_f64.min(0.45 * fs);
    let g_db = 3.999_843_853_973_347_f64;
    let q_1 = 0.707_175_236_955_419_6_f64;
    let k_1 = (PI * f0_1 / fs).tan();
    let vh = 10.0_f64.powf(g_db / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0_1 = 1.0 + k_1 / q_1 + k_1 * k_1;
    let stage1 = StereoBiquadF64::new(
        (vh + vb * k_1 / q_1 + k_1 * k_1) / a0_1,
        2.0 * (k_1 * k_1 - vh) / a0_1,
        (vh - vb * k_1 / q_1 + k_1 * k_1) / a0_1,
        2.0 * (k_1 * k_1 - 1.0) / a0_1,
        (1.0 - k_1 / q_1 + k_1 * k_1) / a0_1,
    );

    // Stage 2: RLB high-pass filter.
    let f0_2 = 38.135_470_876_024_44_f64.min(0.45 * fs);
    let q_2 = 0.500_327_037_323_877_3_f64;
    let k_2 = (PI * f0_2 / fs).tan();
    let a0_2 = 1.0 + k_2 / q_2 + k_2 * k_2;
    let stage2 = StereoBiquadF64::new(
        1.0,
        -2.0,
        1.0,
        2.0 * (k_2 * k_2 - 1.0) / a0_2,
        (1.0 - k_2 / q_2 + k_2 * k_2) / a0_2,
    );

    (stage1, stage2)
}

/// Builds 3 normalized 8-tap Lanczos-windowed sinc kernels for 4× true-peak oversampling
/// (`phase = 0.25, 0.50, 0.75`).
fn build_true_peak_kernels() -> [[f32; 8]; 3] {
    let mut kernels = [[0.0_f32; 8]; 3];
    let phases = [0.25_f64, 0.50_f64, 0.75_f64];
    for (p_idx, &frac) in phases.iter().enumerate() {
        let mut weights = [0.0_f64; 8];
        let mut sum = 0.0_f64;
        for (tap, w) in weights.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let x = (tap as f64 - 3.0) - frac;
            let val = if x.abs() < 1e-12 {
                1.0
            } else if x.abs() >= 4.0 {
                0.0
            } else {
                let px = PI * x;
                let sinc = px.sin() / px;
                let win = (px / 4.0).sin() / (px / 4.0);
                sinc * win
            };
            *w = val;
            sum += val;
        }
        let inv = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
        for (tap, &w) in weights.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                kernels[p_idx][tap] = (w * inv) as f32;
            }
        }
    }
    kernels
}

/// Streaming single-pass ITU-R BS.1770-4 loudness & true-peak analyzer.
#[derive(Debug, Clone)]
pub struct LoudnessAnalyzer {
    sample_rate_hz: u32,
    target_lufs: f32,

    stage1: StereoBiquadF64,
    stage2: StereoBiquadF64,

    // 100 ms sub-block accumulator (75% overlap for 400 ms blocks & 3.0 s LRA blocks).
    hop_samples: usize,
    hop_pos: usize,
    hop_energy_sum: f64,

    // 4-slot ring for 400 ms gating blocks.
    ring_400ms: [f64; 4],
    ring_400ms_idx: usize,
    completed_hops: usize,

    // 30-slot ring for 3.0 s short-term LRA blocks.
    ring_3s: [f64; 30],
    ring_3s_idx: usize,

    // Completed block mean-square powers (10 elements/sec -> 24 KB for 5-min track).
    blocks_400ms: Vec<f64>,
    blocks_3s: Vec<f64>,

    // Fallback whole-track accumulators for clips shorter than 400 ms.
    total_samples: u64,
    total_energy_sum: f64,

    // 4× true-peak oversampling state (zero heap allocation).
    tp_kernels: [[f32; 8]; 3],
    tp_ring_l: [f32; 8],
    tp_ring_r: [f32; 8],
    tp_pos: usize,
    tp_hot_countdown: u8,
    max_sample_peak: f32,
    max_true_peak: f32,
}

impl LoudnessAnalyzer {
    /// Creates a new streaming BS.1770-4 loudness analyzer for `sample_rate_hz`.
    ///
    /// Pass `estimated_total_frames` when known to pre-size the 100 ms block buffers once up front.
    #[must_use]
    pub fn new(sample_rate_hz: u32, target_lufs: f32, estimated_total_frames: Option<u64>) -> Self {
        let sr = sample_rate_hz.max(1);
        let (stage1, stage2) = k_weighting_stages(sr);

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let hop_samples = ((f64::from(sr) * 0.1).round() as usize).max(1);

        let est_blocks = estimated_total_frames.map_or(0, |frames| {
            let hops = usize::try_from(frames / (hop_samples as u64)).unwrap_or(0);
            hops.saturating_add(4)
        });

        Self {
            sample_rate_hz: sr,
            target_lufs,
            stage1,
            stage2,
            hop_samples,
            hop_pos: 0,
            hop_energy_sum: 0.0,
            ring_400ms: [0.0; 4],
            ring_400ms_idx: 0,
            completed_hops: 0,
            ring_3s: [0.0; 30],
            ring_3s_idx: 0,
            blocks_400ms: Vec::with_capacity(est_blocks),
            blocks_3s: Vec::with_capacity(est_blocks),
            total_samples: 0,
            total_energy_sum: 0.0,
            tp_kernels: build_true_peak_kernels(),
            tp_ring_l: [0.0; 8],
            tp_ring_r: [0.0; 8],
            tp_pos: 0,
            tp_hot_countdown: 0,
            max_sample_peak: 0.0,
            max_true_peak: 0.0,
        }
    }

    /// Processes a planar stereo `f32` chunk (`left.len() == right.len()`) with 100% coverage and
    /// zero per-chunk heap allocations.
    pub fn process_chunk(&mut self, left: &[f32], right: &[f32]) {
        let n = left.len().min(right.len());
        if n == 0 {
            return;
        }

        let mut s1 = self.stage1;
        let mut s2 = self.stage2;
        let mut peak_sample = self.max_sample_peak;
        let mut peak_true = self.max_true_peak;
        let mut hot = self.tp_hot_countdown;
        let mut tp_pos = self.tp_pos;

        for (&l_raw, &r_raw) in left[..n].iter().zip(&right[..n]) {
            let l_abs = l_raw.abs();
            let r_abs = r_raw.abs();
            let pair_peak = l_abs.max(r_abs);
            if pair_peak > peak_sample {
                peak_sample = pair_peak;
                if peak_sample > peak_true {
                    peak_true = peak_sample;
                }
            }

            // Update 8-sample stereo ring buffer for exact 4× true-peak oversampling.
            self.tp_ring_l[tp_pos] = l_raw;
            self.tp_ring_r[tp_pos] = r_raw;
            tp_pos = (tp_pos + 1) & 7;

            if pair_peak > peak_true * 0.5 && pair_peak > 1e-6 {
                hot = 8;
            }
            if hot > 0 {
                hot -= 1;
                peak_true = peak_true.max(eval_true_peak_4x(
                    &self.tp_ring_l,
                    &self.tp_ring_r,
                    tp_pos,
                    &self.tp_kernels,
                ));
            }

            // BS.1770-4 stereo K-weighting (vectorized [L, R] f64x2).
            let x = f64x2::from([f64::from(l_raw), f64::from(r_raw)]);
            let y1 = s1.step(x);
            let y2 = s2.step(y1);
            let sq = y2 * y2;
            let sq_arr = sq.to_array();
            let energy = sq_arr[0] + sq_arr[1];

            self.hop_energy_sum += energy;
            self.total_energy_sum += energy;
            self.hop_pos += 1;

            if self.hop_pos >= self.hop_samples {
                self.push_completed_hop();
            }
        }

        self.stage1 = s1;
        self.stage2 = s2;
        self.max_sample_peak = peak_sample;
        self.max_true_peak = peak_true;
        self.tp_hot_countdown = hot;
        self.tp_pos = tp_pos;
        self.total_samples = self.total_samples.saturating_add(n as u64);
    }

    #[inline]
    fn push_completed_hop(&mut self) {
        #[allow(clippy::cast_precision_loss)]
        let hop_mean_sq = self.hop_energy_sum / (self.hop_samples as f64);
        self.hop_energy_sum = 0.0;
        self.hop_pos = 0;

        self.ring_400ms[self.ring_400ms_idx] = hop_mean_sq;
        self.ring_400ms_idx = (self.ring_400ms_idx + 1) % 4;

        self.ring_3s[self.ring_3s_idx] = hop_mean_sq;
        self.ring_3s_idx = (self.ring_3s_idx + 1) % 30;

        self.completed_hops += 1;

        if self.completed_hops >= 4 {
            let block_power = 0.25
                * (self.ring_400ms[0]
                    + self.ring_400ms[1]
                    + self.ring_400ms[2]
                    + self.ring_400ms[3]);
            self.blocks_400ms.push(block_power);
        }

        if self.completed_hops >= 30 {
            let sum_3s: f64 = self.ring_3s.iter().sum();
            self.blocks_3s.push(sum_3s / 30.0);
        }
    }

    /// Returns the measured sample peak in linear amplitude `[0.0, ...)`.
    #[must_use]
    pub const fn max_sample_peak(&self) -> f32 {
        self.max_sample_peak
    }

    /// Returns the measured 4× oversampled true peak in linear amplitude `[0.0, ...)`.
    #[must_use]
    pub const fn max_true_peak(&self) -> f32 {
        self.max_true_peak
    }

    /// Returns the sample rate configured for this analyzer.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Finalizes gating and returns both [`LoudnessInfo`] and the retained 400 ms / 3.0 s LUFS
    /// curves for downstream Pass-1 MIR feature and breakdown extraction.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn finish_with_curves(&self) -> (LoudnessInfo, LoudnessCurves) {
        let info = self.finish();
        let blocks_400ms_lufs = self
            .blocks_400ms
            .iter()
            .map(|&p| power_to_lufs(p).max(f64::from(SILENCE_LUFS)) as f32)
            .collect();
        let blocks_3s_lufs = self
            .blocks_3s
            .iter()
            .map(|&p| power_to_lufs(p).max(f64::from(SILENCE_LUFS)) as f32)
            .collect();
        let curves = LoudnessCurves {
            blocks_400ms_lufs,
            blocks_3s_lufs,
            hop_sec: LOUDNESS_CURVE_HOP_SEC,
        };
        (info, curves)
    }

    /// Finalizes gating, computes integrated LUFS, true peak (dBTP), LRA (LU), and DJ `AutoGain`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn finish(&self) -> LoudnessInfo {
        let true_peak_dbtp = if self.max_true_peak > 1e-6 {
            (20.0 * self.max_true_peak.log10()).max(SILENCE_LUFS)
        } else {
            SILENCE_LUFS
        };

        let integrated_lufs = self.compute_integrated_lufs();
        let loudness_range_lu = self.compute_lra_lu();

        let auto_gain_db = if integrated_lufs <= SILENCE_LUFS + 1.0 {
            0.0
        } else {
            (self.target_lufs - integrated_lufs).clamp(-24.0, 24.0)
        };

        LoudnessInfo {
            integrated_lufs,
            true_peak_dbtp,
            auto_gain_db,
            loudness_range_lu,
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn compute_integrated_lufs(&self) -> f32 {
        if self.blocks_400ms.is_empty() {
            // Short clip (< 400 ms): fall back to whole-stream ungated power.
            if self.total_samples == 0 {
                return SILENCE_LUFS;
            }
            let mean_sq = self.total_energy_sum / (self.total_samples as f64);
            return power_to_lufs(mean_sq).max(f64::from(SILENCE_LUFS)) as f32;
        }

        let abs_power_thresh = lufs_to_power(ABS_GATE_LUFS);

        // Stage 1: absolute gate (> -70.0 LUFS).
        let mut abs_sum = 0.0_f64;
        let mut abs_count = 0_usize;
        for &p in &self.blocks_400ms {
            if p > abs_power_thresh {
                abs_sum += p;
                abs_count += 1;
            }
        }
        if abs_count == 0 {
            return SILENCE_LUFS;
        }

        let mean_abs = abs_sum / (abs_count as f64);
        let rel_thresh_lufs = power_to_lufs(mean_abs) + REL_GATE_LU;
        let rel_power_thresh = lufs_to_power(rel_thresh_lufs);

        // Stage 2: relative gate (> Gamma_r = ungated - 10 LU).
        let mut rel_sum = 0.0_f64;
        let mut rel_count = 0_usize;
        for &p in &self.blocks_400ms {
            if p > abs_power_thresh && p > rel_power_thresh {
                rel_sum += p;
                rel_count += 1;
            }
        }
        if rel_count == 0 {
            return SILENCE_LUFS;
        }

        let mean_rel = rel_sum / (rel_count as f64);
        power_to_lufs(mean_rel).max(f64::from(SILENCE_LUFS)) as f32
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn compute_lra_lu(&self) -> Option<f32> {
        if self.blocks_3s.len() < 2 {
            return None;
        }
        let abs_power_thresh = lufs_to_power(ABS_GATE_LUFS);
        let mut abs_sum = 0.0_f64;
        let mut abs_count = 0_usize;
        for &p in &self.blocks_3s {
            if p > abs_power_thresh {
                abs_sum += p;
                abs_count += 1;
            }
        }
        if abs_count < 2 {
            return None;
        }

        let rel_thresh =
            lufs_to_power(power_to_lufs(abs_sum / (abs_count as f64)) + LRA_REL_GATE_LU);
        let mut gated: Vec<f64> = self
            .blocks_3s
            .iter()
            .copied()
            .filter(|&p| p > abs_power_thresh && p > rel_thresh)
            .map(power_to_lufs)
            .collect();
        if gated.len() < 2 {
            return None;
        }

        gated.sort_by(f64::total_cmp);
        let p10 = percentile_sorted(&gated, 0.10);
        let p95 = percentile_sorted(&gated, 0.95);
        Some((p95 - p10).max(0.0) as f32)
    }
}

/// Evaluates the 3 fractional phases (`+0.25, +0.50, +0.75`) of the 8-tap polyphase Lanczos
/// kernel over stereo ring buffers and returns the maximum interpolated peak.
#[inline]
fn eval_true_peak_4x(
    ring_l: &[f32; 8],
    ring_r: &[f32; 8],
    oldest_pos: usize,
    kernels: &[[f32; 8]; 3],
) -> f32 {
    let mut peak = 0.0_f32;
    for kernel in kernels {
        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;
        for (tap, &w) in kernel.iter().enumerate() {
            let idx = (oldest_pos + tap) & 7;
            acc_l = ring_l[idx].mul_add(w, acc_l);
            acc_r = ring_r[idx].mul_add(w, acc_r);
        }
        peak = peak.max(acc_l.abs()).max(acc_r.abs());
    }
    peak
}

#[inline]
fn power_to_lufs(power: f64) -> f64 {
    if power <= 1e-20 {
        f64::from(SILENCE_LUFS)
    } else {
        BS1770_OFFSET_DB + 10.0 * power.log10()
    }
}

#[inline]
fn lufs_to_power(lufs: f64) -> f64 {
    10.0_f64.powf((lufs - BS1770_OFFSET_DB) / 10.0)
}

#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn percentile_sorted(sorted: &[f64], quantile: f64) -> f64 {
    let last = sorted.len() - 1;
    let pos = (quantile.clamp(0.0, 1.0)) * (last as f64);
    let lo = (pos.floor() as usize).min(last);
    let hi = (lo + 1).min(last);
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Convenience helper measuring ITU-R BS.1770-4 loudness over complete stereo `f32` slices.
#[must_use]
pub fn measure_loudness_stereo(
    sample_rate_hz: u32,
    left: &[f32],
    right: &[f32],
    target_lufs: f32,
) -> LoudnessInfo {
    let n = left.len().min(right.len());
    let mut analyzer = LoudnessAnalyzer::new(sample_rate_hz, target_lufs, Some(n as u64));
    let chunk_size = opendj_decode::DECODED_CHUNK_FRAMES;
    let mut offset = 0_usize;
    while offset < n {
        let end = (offset + chunk_size).min(n);
        analyzer.process_chunk(&left[offset..end], &right[offset..end]);
        offset = end;
    }
    analyzer.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minus_18_dbfs_1khz_stereo_sine_matches_bs1770_within_half_lu() {
        for sample_rate in [44_100_u32, 48_000_u32] {
            let amp = 10.0_f64.powf(-18.0 / 20.0);
            let n = sample_rate as usize * 3;
            let sine: Vec<f32> = (0..n)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let t = i as f64 / f64::from(sample_rate);
                    #[allow(clippy::cast_possible_truncation)]
                    let s = (amp * (2.0 * PI * 1_000.0 * t).sin()) as f32;
                    s
                })
                .collect();

            let info = measure_loudness_stereo(sample_rate, &sine, &sine, DEFAULT_TARGET_LUFS);
            // A stereo 1 kHz sine wave with -18 dBFS peak has power A^2 (sum of L+R),
            // and K-weighting at 1 kHz adds ~+0.691 dB canceling the -0.691 offset => -18.0 LUFS.
            assert!(
                (info.integrated_lufs - (-18.0)).abs() <= 0.5,
                "sr={sample_rate}: expected ~-18.0 LUFS, got {}",
                info.integrated_lufs
            );
            assert!(
                (info.true_peak_dbtp - (-18.0)).abs() <= 0.25,
                "sr={sample_rate}: expected ~-18.0 dBTP, got {}",
                info.true_peak_dbtp
            );
            assert!(
                (info.auto_gain_db - (DEFAULT_TARGET_LUFS - info.integrated_lufs)).abs() <= 1e-4
            );
        }
    }

    #[test]
    fn relative_gating_ignores_quiet_intro_silence() {
        let sr = 48_000_u32;
        let amp = 10.0_f64.powf(-18.0 / 20.0);
        let mut samples = vec![0.0_f32; sr as usize * 2]; // 2 s silence
        for i in 0..(sr as usize * 2) {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f64 / f64::from(sr);
            #[allow(clippy::cast_possible_truncation)]
            samples.push((amp * (2.0 * PI * 1_000.0 * t).sin()) as f32);
        }
        let info = measure_loudness_stereo(sr, &samples, &samples, DEFAULT_TARGET_LUFS);
        assert!(
            (info.integrated_lufs - (-18.0)).abs() <= 0.5,
            "gating should exclude silence, got {}",
            info.integrated_lufs
        );
    }

    #[test]
    fn silent_stream_returns_floor_and_zero_autogain() {
        let zeros = vec![0.0_f32; 44_100];
        let info = measure_loudness_stereo(44_100, &zeros, &zeros, DEFAULT_TARGET_LUFS);
        assert!(info.integrated_lufs <= -119.0);
        assert!((info.auto_gain_db - 0.0).abs() <= f32::EPSILON);
    }

    #[test]
    fn true_peak_detects_intersample_overshoot() {
        // Nyquist/2 alternating square-like pattern [..., -0.9, +0.9, +0.9, -0.9, ...] has
        // true inter-sample peak > 0.9 (~1.05 -> > 0 dBTP!).
        let sr = 44_100_u32;
        let mut signal = Vec::with_capacity(sr as usize);
        let pattern = [0.9_f32, 0.9, -0.9, -0.9];
        for i in 0..(sr as usize) {
            signal.push(pattern[i & 3]);
        }
        let info = measure_loudness_stereo(sr, &signal, &signal, DEFAULT_TARGET_LUFS);
        let sample_peak_db = 20.0 * 0.9_f32.log10();
        assert!(
            info.true_peak_dbtp > sample_peak_db + 1.0,
            "expected intersample overshoot above {sample_peak_db} dBFS, got {} dBTP",
            info.true_peak_dbtp
        );
    }
}
