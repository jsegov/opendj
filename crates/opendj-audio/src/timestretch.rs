//! Pre-allocated, zero-allocation pure-Rust real-time Key Lock / Master Tempo time-stretchers.
//!
//! Includes:
//! - [`PhaseVocoderTimeStretcher`]: Active Phase-1 DJ-tuned phase-locked STFT vocoder combining
//!   Laroche–Dolson Scaled Identity Phase Locking (IPL), two-band spectral-flux transient phase
//!   reset (`30–250 Hz` full-band kick reset, `>= 300 Hz` upper-band hat/clap reset), single-FFT
//!   stereo packing (`rustfft::Fft::process_with_scratch`), exact stereo IPD preservation, and
//!   zero-offset random-access lookahead (`0.00`-sample mean beatgrid lag).
//! - [`WsolaTimeStretcher`]: Retained legacy 50%-overlap WSOLA stretcher for A/B QA benchmarks
//!   and backwards API compatibility.

use std::f32::consts::PI;
use std::f64::consts::TAU as TAU_F64;
use std::fmt;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::pitch::resample_stereo_cubic;

/// Standard Phase Vocoder FFT window size (`sr <= 50 kHz`, ~46.4 ms @ 44.1 kHz).
pub const PV_FFT_SIZE_STANDARD: usize = 2_048;

/// Standard Phase Vocoder synthesis hop (`75%` overlap, 4× OLA, ~11.6 ms @ 44.1 kHz).
pub const PV_HOP_SIZE_STANDARD: usize = PV_FFT_SIZE_STANDARD / 4;

/// High-sample-rate Phase Vocoder FFT window size (`sr > 50 kHz`, ~46.4 ms @ 88.2 kHz).
pub const PV_FFT_SIZE_HIGH_SR: usize = 4_096;

/// High-sample-rate Phase Vocoder synthesis hop (`75%` overlap, 4× OLA).
pub const PV_HOP_SIZE_HIGH_SR: usize = PV_FFT_SIZE_HIGH_SR / 4;

/// Sample-rate threshold above which `4096/1024` FFT/hop sizing is selected.
const PV_HIGH_SR_THRESHOLD_HZ: u32 = 50_000;

/// Short 16-sample (~0.36 ms @ 44.1 kHz) anti-click ramp applied after seek/hot-cue priming.
const PV_STARTUP_RAMP_SAMPLES: usize = 16;

/// One-pole EMA smoothing coefficient (`alpha = 0.15`) for two-band spectral-flux baselines.
const PV_FLUX_EMA_ALPHA: f32 = 0.15;

/// Wraps a phase difference in radians onto the principal interval `[-pi, pi]`.
#[inline]
fn princarg(phase: f64) -> f64 {
    phase - TAU_F64 * (phase / TAU_F64).round()
}

/// Selects the Phase Vocoder FFT size (`2048` for `<= 50 kHz`, `4096` for `> 50 kHz`).
#[must_use]
pub const fn pv_fft_size_for_sample_rate(output_sample_rate_hz: u32) -> usize {
    if output_sample_rate_hz > PV_HIGH_SR_THRESHOLD_HZ {
        PV_FFT_SIZE_HIGH_SR
    } else {
        PV_FFT_SIZE_STANDARD
    }
}

/// Pre-builds shared forward and inverse `rustfft` plans for `output_sample_rate_hz` so dual decks
/// share a single immutable FFT plan allocation.
#[must_use]
pub fn create_shared_vocoder_plans(
    output_sample_rate_hz: u32,
) -> (Arc<dyn Fft<f32>>, Arc<dyn Fft<f32>>) {
    let n = pv_fft_size_for_sample_rate(output_sample_rate_hz);
    let mut planner = FftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(n);
    let inv = planner.plan_fft_inverse(n);
    (fwd, inv)
}

/// Multi-hop coherent transient alignment stage so leading (`m-1`), center (`m`), and trailing
/// (`m+1`) WOLA frames stack broadband drum attacks coherently at `0.00`-sample lag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransientStage {
    Idle,
    CenterFull,
    TrailFull,
    CenterHf,
    TrailHf,
}

/// Real-time stereo transient-preserving phase-locked STFT vocoder with zero runtime allocations.
///
/// Architecture:
/// - **Exact unity WOLA:** Periodic Hann analysis/synthesis window at 75% overlap (`H_s = N / 4`),
///   folding `1 / (1.5 * N)` normalization into `synthesis_win` (`< 1e-6` COLA error).
/// - **Single-FFT stereo packing:** Packs `(L, R)` as `(re, im)` into one complex `N`-pt FFT and
///   one complex `N`-pt IFFT per synthesis hop via `rustfft::Fft::process_with_scratch`.
/// - **Exact stereo IPD preservation:** Computes a single dominant/coherent stereo reference
///   spectrum `X_ref[k]` and applies the identical unit rotation phasor `R[k]` to `X_L[k]` and
///   `X_R[k]`, keeping center bass/kicks bit-identical (`r_LR > 0.9999`) and hard-panned elements
///   free of crosstalk (`< -80 dB`).
/// - **Two-band transient reset + Scaled IPL:** Full-band reset on low-end kicks (`30–250 Hz`),
///   upper-band reset (`>= 300 Hz`) on hats/claps while preserving sub-bass phase lock, and
///   Laroche–Dolson Scaled Identity Phase Locking around spectral peaks on tonal bins.
/// - **Zero-offset random-access lookahead:** Centers analysis windows at
///   `nominal_pos + (N / 2) * signed_step` with 3-frame startup priming and a 16-sample anti-click
///   ramp for `0.00`-sample mean beatgrid alignment.
pub struct PhaseVocoderTimeStretcher {
    output_sample_rate_hz: u32,
    fft_size: usize,
    hop_size: usize,
    bins: usize,
    bin_low_start: usize,
    bin_low_end: usize,
    bin_hf_start: usize,
    fft_fwd: Arc<dyn Fft<f32>>,
    fft_inv: Arc<dyn Fft<f32>>,
    analysis_win: Vec<f32>,
    synthesis_win: Vec<f32>,
    /// Direct WOLA product `w_a[k] * (2/3) * w_a[k]` used during identity-phase priming hops.
    priming_win: Vec<f32>,
    fft_buf: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    spec_l: Vec<Complex<f32>>,
    spec_r: Vec<Complex<f32>>,
    ref_curr: Vec<Complex<f32>>,
    ref_prev: Vec<Complex<f32>>,
    rot_curr: Vec<Complex<f32>>,
    rot_prev: Vec<Complex<f32>>,
    energy_curr: Vec<f32>,
    energy_prev: Vec<f32>,
    peaks: Vec<u16>,
    ola_l: Vec<f32>,
    ola_r: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    out_read_idx: usize,
    out_avail: usize,
    initialized: bool,
    ema_low: f32,
    ema_hf: f32,
    refractory: u8,
    transient_stage: TransientStage,
    /// Track coordinate recorded on seek/hot-cue startup so pre-cue audio never bleeds into
    /// startup analysis windows even at slow tempo ratios (`< 1.0`).
    startup_origin: Option<f64>,
}

impl fmt::Debug for PhaseVocoderTimeStretcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhaseVocoderTimeStretcher")
            .field("output_sample_rate_hz", &self.output_sample_rate_hz)
            .field("fft_size", &self.fft_size)
            .field("hop_size", &self.hop_size)
            .field("initialized", &self.initialized)
            .field("refractory", &self.refractory)
            .finish_non_exhaustive()
    }
}

impl PhaseVocoderTimeStretcher {
    /// Allocates all FFT, spectral, peak, overlap-add, and output buffers once for
    /// `output_sample_rate_hz` (control-thread initialization only).
    #[must_use]
    pub fn new(output_sample_rate_hz: u32) -> Self {
        let (fft_fwd, fft_inv) = create_shared_vocoder_plans(output_sample_rate_hz);
        Self::with_plans(output_sample_rate_hz, fft_fwd, fft_inv)
    }

    /// Allocates per-deck vocoder buffers sharing pre-planned forward and inverse `rustfft`
    /// instances (control-thread initialization only).
    #[must_use]
    pub fn with_plans(
        output_sample_rate_hz: u32,
        fft_fwd: Arc<dyn Fft<f32>>,
        fft_inv: Arc<dyn Fft<f32>>,
    ) -> Self {
        let sr = output_sample_rate_hz.max(8_000);
        let fft_size = pv_fft_size_for_sample_rate(sr);
        debug_assert_eq!(fft_fwd.len(), fft_size);
        debug_assert_eq!(fft_inv.len(), fft_size);

        let hop_size = fft_size / 4;
        let bins = fft_size / 2 + 1;

        #[allow(clippy::cast_precision_loss)]
        let sr_f = sr as f32;
        #[allow(clippy::cast_precision_loss)]
        let n_f = fft_size as f32;
        let hz_per_bin = sr_f / n_f;

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let bin_low_start = ((30.0 / hz_per_bin).floor() as usize).clamp(1, bins - 2);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let bin_low_end = ((250.0 / hz_per_bin).ceil() as usize).clamp(bin_low_start, bins - 2);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let bin_hf_start = ((300.0 / hz_per_bin).floor() as usize).clamp(1, bins - 2);

        let mut analysis_win = Vec::with_capacity(fft_size);
        let mut synthesis_win = Vec::with_capacity(fft_size);
        let mut priming_win = Vec::with_capacity(fft_size);
        let synth_scale = 2.0 / (3.0 * n_f);
        let prime_scale = 2.0 / 3.0;
        for k in 0..fft_size {
            #[allow(clippy::cast_precision_loss)]
            let phase = 2.0 * PI * (k as f32) / n_f;
            let w = 0.5 * (1.0 - phase.cos());
            analysis_win.push(w);
            synthesis_win.push(w * synth_scale);
            priming_win.push(w * w * prime_scale);
        }

        let scratch_len = fft_fwd
            .get_inplace_scratch_len()
            .max(fft_inv.get_inplace_scratch_len());

        tracing::debug!(
            output_sample_rate_hz = sr,
            fft_size,
            hop_size,
            "initialized PhaseVocoderTimeStretcher"
        );

        Self {
            output_sample_rate_hz: sr,
            fft_size,
            hop_size,
            bins,
            bin_low_start,
            bin_low_end,
            bin_hf_start,
            fft_fwd,
            fft_inv,
            analysis_win,
            synthesis_win,
            priming_win,
            fft_buf: vec![Complex::new(0.0, 0.0); fft_size],
            fft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            spec_l: vec![Complex::new(0.0, 0.0); bins],
            spec_r: vec![Complex::new(0.0, 0.0); bins],
            ref_curr: vec![Complex::new(0.0, 0.0); bins],
            ref_prev: vec![Complex::new(0.0, 0.0); bins],
            rot_curr: vec![Complex::new(1.0, 0.0); bins],
            rot_prev: vec![Complex::new(1.0, 0.0); bins],
            energy_curr: vec![0.0_f32; bins],
            energy_prev: vec![0.0_f32; bins],
            peaks: vec![0_u16; bins],
            ola_l: vec![0.0_f32; fft_size],
            ola_r: vec![0.0_f32; fft_size],
            out_l: vec![0.0_f32; hop_size],
            out_r: vec![0.0_f32; hop_size],
            out_read_idx: 0,
            out_avail: 0,
            initialized: false,
            ema_low: 0.0,
            ema_hf: 0.0,
            refractory: 0,
            transient_stage: TransientStage::Idle,
            startup_origin: None,
        }
    }

    /// Returns the configured FFT window size `N` (`2048` or `4096`).
    #[must_use]
    pub const fn fft_size(&self) -> usize {
        self.fft_size
    }

    /// Returns the configured synthesis hop size `H_s = N / 4` (`512` or `1024`).
    #[must_use]
    pub const fn hop_size(&self) -> usize {
        self.hop_size
    }

    /// Returns the analysis window slice (periodic Hann of length `N`).
    #[must_use]
    pub fn analysis_window(&self) -> &[f32] {
        &self.analysis_win
    }

    /// Returns the synthesis window slice (`w_a[k] * 2 / (3N)`).
    #[must_use]
    pub fn synthesis_window(&self) -> &[f32] {
        &self.synthesis_win
    }

    /// Resets overlap-add, spectral history, and detector state without allocating or freeing.
    pub fn reset(&mut self) {
        self.ola_l.fill(0.0);
        self.ola_r.fill(0.0);
        self.out_l.fill(0.0);
        self.out_r.fill(0.0);
        self.ref_prev.fill(Complex::new(0.0, 0.0));
        self.rot_prev.fill(Complex::new(1.0, 0.0));
        self.energy_prev.fill(0.0);
        self.out_read_idx = 0;
        self.out_avail = 0;
        self.initialized = false;
        self.ema_low = 0.0;
        self.ema_hf = 0.0;
        self.refractory = 0;
        self.transient_stage = TransientStage::Idle;
        self.startup_origin = None;
    }

    /// Produces the next stereo output frame with constant musical pitch while following
    /// `nominal_pos` at `tempo_ratio`.
    ///
    /// - `pitch_step` is `track_sample_rate_hz / output_sample_rate_hz` (`1.0` when rates match).
    /// - `tempo_ratio` is the deck's live musical tempo multiplier (`1.0` = 0% pitch).
    /// - `loop_bounds` wraps grain reads seamlessly across `[loop_in, loop_out)` when looping.
    /// - Strictly zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn next_frame(
        &mut self,
        left: &[f32],
        right: &[f32],
        nominal_pos: f64,
        pitch_step: f64,
        tempo_ratio: f64,
        reverse: bool,
        loop_bounds: Option<(usize, usize)>,
    ) -> (f32, f32) {
        let frames = left.len().min(right.len());
        if frames == 0 || !nominal_pos.is_finite() || !pitch_step.is_finite() || pitch_step <= 0.0 {
            return (0.0, 0.0);
        }
        let safe_ratio = if tempo_ratio.is_finite() && tempo_ratio > 0.0 {
            tempo_ratio
        } else {
            1.0
        };

        if self.out_read_idx >= self.out_avail {
            self.synthesize_hop(
                &left[..frames],
                &right[..frames],
                nominal_pos,
                pitch_step,
                safe_ratio,
                reverse,
                loop_bounds,
            );
        }

        let idx = self.out_read_idx;
        self.out_read_idx = (idx + 1).min(self.out_avail);
        (self.out_l[idx], self.out_r[idx])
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
            let rel = (pos - in_f).rem_euclid(span_f);
            return in_f + rel;
        }
        pos
    }

    #[allow(clippy::too_many_arguments)]
    fn synthesize_hop(
        &mut self,
        left: &[f32],
        right: &[f32],
        nominal_pos: f64,
        pitch_step: f64,
        tempo_ratio: f64,
        reverse: bool,
        loop_bounds: Option<(usize, usize)>,
    ) {
        let read_step = if reverse { -pitch_step } else { pitch_step };
        let signed_step = tempo_ratio * read_step;
        let half_n = self.fft_size / 2;
        #[allow(clippy::cast_possible_wrap)]
        let half_n_i = half_n as isize;
        #[allow(clippy::cast_possible_wrap)]
        let hop_i = self.hop_size as isize;

        if !self.initialized {
            self.ola_l.fill(0.0);
            self.ola_r.fill(0.0);
            self.ref_prev.fill(Complex::new(0.0, 0.0));
            self.rot_prev.fill(Complex::new(1.0, 0.0));
            self.energy_prev.fill(0.0);
            self.ema_low = 0.0;
            self.ema_hf = 0.0;
            self.refractory = 0;
            self.transient_stage = TransientStage::Idle;
            self.startup_origin = loop_bounds.is_none().then_some(nominal_pos);

            // Pre-synthesize the 3 historical overlapping frames j = -3, -2, -1 with R[k] = 1 + 0i
            // and samples strictly prior to `nominal_pos` (in playback direction) gated to 0.0.
            for j in [-3_isize, -2, -1] {
                #[allow(clippy::cast_precision_loss)]
                let center_rel = ((j * hop_i + half_n_i) as f64) * signed_step;
                for k in 0..self.fft_size {
                    #[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
                    let rel_track = center_rel + ((k as isize - half_n_i) as f64) * read_step;
                    let (l, r) = Self::sample_with_startup_gate(
                        left,
                        right,
                        nominal_pos + rel_track,
                        self.startup_origin,
                        reverse,
                        loop_bounds,
                    );
                    let pw = self.priming_win[k];
                    self.ola_l[k] += l * pw;
                    self.ola_r[k] += r * pw;
                    if j == -1 {
                        let wa = self.analysis_win[k];
                        self.fft_buf[k] = Complex::new(l * wa, r * wa);
                    }
                }
                if j == -1 {
                    // Seed spectral history from priming frame j = -1 (with R = 1 + 0i).
                    self.forward_unpack_and_reference();
                    self.ref_prev.copy_from_slice(&self.ref_curr);
                    self.energy_prev.copy_from_slice(&self.energy_curr);
                    self.rot_prev.fill(Complex::new(1.0, 0.0));
                }
                self.shift_ola_left();
            }

            // Synthesize frame j = 0 at `nominal_pos`.
            self.analyze_and_synthesize_frame(
                left,
                right,
                nominal_pos,
                read_step,
                signed_step,
                tempo_ratio,
                reverse,
                loop_bounds,
            );

            // Emit ready output with 16-sample anti-click startup ramp.
            self.out_l.copy_from_slice(&self.ola_l[..self.hop_size]);
            self.out_r.copy_from_slice(&self.ola_r[..self.hop_size]);
            let ramp_len = PV_STARTUP_RAMP_SAMPLES.min(self.hop_size);
            #[allow(clippy::cast_precision_loss)]
            let inv_ramp = 1.0 / (ramp_len as f32);
            for k in 0..ramp_len {
                #[allow(clippy::cast_precision_loss)]
                let gain = (k as f32) * inv_ramp;
                self.out_l[k] *= gain;
                self.out_r[k] *= gain;
            }
            self.shift_ola_left();

            self.initialized = true;
            self.out_read_idx = 0;
            self.out_avail = self.hop_size;
            return;
        }

        // Steady-state frame synthesis.
        self.analyze_and_synthesize_frame(
            left,
            right,
            nominal_pos,
            read_step,
            signed_step,
            tempo_ratio,
            reverse,
            loop_bounds,
        );

        self.out_l.copy_from_slice(&self.ola_l[..self.hop_size]);
        self.out_r.copy_from_slice(&self.ola_r[..self.hop_size]);
        self.shift_ola_left();

        self.out_read_idx = 0;
        self.out_avail = self.hop_size;
    }

    #[inline]
    fn shift_ola_left(&mut self) {
        let keep_start = self.hop_size;
        let tail_start = self.fft_size - self.hop_size;
        self.ola_l.copy_within(keep_start..self.fft_size, 0);
        self.ola_r.copy_within(keep_start..self.fft_size, 0);
        self.ola_l[tail_start..self.fft_size].fill(0.0);
        self.ola_r[tail_start..self.fft_size].fill(0.0);
    }

    /// Fetches stereo PCM at `raw_pos`, gating samples strictly prior to `startup_origin` (and
    /// clamping Catmull-Rom's `base - 1` stencil to `startup_origin` on the 1-sample boundary so
    /// loud pre-cue audio never leaks into a hot cue).
    #[inline]
    fn sample_with_startup_gate(
        left: &[f32],
        right: &[f32],
        raw_pos: f64,
        startup_origin: Option<f64>,
        reverse: bool,
        loop_bounds: Option<(usize, usize)>,
    ) -> (f32, f32) {
        let frames = left.len();
        if let Some(origin) = startup_origin {
            let delta = if reverse {
                origin - raw_pos
            } else {
                raw_pos - origin
            };
            if delta < 0.0 {
                return (0.0, 0.0);
            }
            if delta < 1.5 {
                // Linear interpolation strictly on the post-cue side prevents Catmull-Rom's
                // `base - 1` tap from touching pre-cue audio.
                let base_f = raw_pos.floor();
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let i0 = (base_f.max(0.0) as usize).min(frames.saturating_sub(1));
                let i1 = (i0 + 1).min(frames.saturating_sub(1));
                #[allow(clippy::cast_possible_truncation)]
                let frac = (raw_pos - base_f).clamp(0.0, 1.0) as f32;
                let l = left[i0] + (left[i1] - left[i0]) * frac;
                let r = right[i0] + (right[i1] - right[i0]) * frac;
                return (l, r);
            }
        }
        let pos = Self::wrap_pos(raw_pos, frames, loop_bounds);
        resample_stereo_cubic(left, right, pos, loop_bounds)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn analyze_and_synthesize_frame(
        &mut self,
        left: &[f32],
        right: &[f32],
        nominal_pos: f64,
        read_step: f64,
        signed_step: f64,
        tempo_ratio: f64,
        reverse: bool,
        loop_bounds: Option<(usize, usize)>,
    ) {
        let half_n = self.fft_size / 2;
        #[allow(clippy::cast_possible_wrap)]
        let half_n_i = half_n as isize;
        #[allow(clippy::cast_precision_loss)]
        let center_rel = (half_n as f64) * signed_step;
        let raw_center = nominal_pos + center_rel;

        // Clear startup origin guard once the entire analysis window has moved past it.
        if let Some(origin) = self.startup_origin {
            #[allow(clippy::cast_precision_loss)]
            let window_tail = raw_center - (half_n as f64) * read_step;
            let cleared = if reverse {
                window_tail < origin - 2.0
            } else {
                window_tail > origin + 2.0
            };
            if cleared {
                self.startup_origin = None;
            }
        }

        // 1. Pack windowed stereo analysis frame into single complex FFT buffer and locate
        //    the windowed time-domain peak index (immune to continuous pad beds).
        let mut peak_sample_idx = half_n;
        let mut peak_sample_energy = -1.0_f32;
        for k in 0..self.fft_size {
            #[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
            let win_offset = ((k as isize - half_n_i) as f64) * read_step;
            let (l, r) = Self::sample_with_startup_gate(
                left,
                right,
                raw_center + win_offset,
                self.startup_origin,
                reverse,
                loop_bounds,
            );
            let wa = self.analysis_win[k];
            let wl = l * wa;
            let wr = r * wa;
            self.fft_buf[k] = Complex::new(wl, wr);
            let e = wl * wl + wr * wr;
            if e > peak_sample_energy {
                peak_sample_energy = e;
                peak_sample_idx = k;
            }
        }

        // 2. Forward single-FFT stereo unpack + coherent stereo reference spectrum.
        self.forward_unpack_and_reference();

        // 3. Two-band spectral-flux transient detection + coherent 3-hop linear-phase alignment.
        let mut f_low = 0.0_f32;
        for k in self.bin_low_start..=self.bin_low_end {
            let dm = self.energy_curr[k].sqrt() - self.energy_prev[k].sqrt();
            if dm > 0.0 {
                f_low += dm;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let inv_half_n = 1.0 / (half_n as f32);
        let mut f_hf = 0.0_f32;
        for k in self.bin_hf_start..self.bins {
            let dm = self.energy_curr[k].sqrt() - self.energy_prev[k].sqrt();
            if dm > 0.0 {
                #[allow(clippy::cast_precision_loss)]
                let weight = (k as f32) * inv_half_n;
                f_hf += weight * dm;
            }
        }
        let mut e_tot = 0.0_f32;
        for &e in &self.energy_curr {
            e_tot += e;
        }

        #[allow(clippy::cast_precision_loss)]
        let h_s_f = self.hop_size as f64;
        let max_shift = h_s_f * 0.25;
        let hop_shift = (h_s_f * (tempo_ratio - 1.0)).clamp(-max_shift, max_shift);

        self.rot_curr[0] = Complex::new(1.0, 0.0);
        self.rot_curr[self.bins - 1] = Complex::new(1.0, 0.0);

        match self.transient_stage {
            TransientStage::CenterFull => {
                // Main transient frame (66.7% WOLA weight): exact 0-lag identity phase.
                self.rot_curr.fill(Complex::new(1.0, 0.0));
                self.transient_stage = TransientStage::TrailFull;
            }
            TransientStage::TrailFull => {
                // Trailing transient frame (13.7% WOLA weight): align backwards onto center frame.
                self.fill_linear_phase_rotations(1, self.bins - 1, -hop_shift);
                self.transient_stage = TransientStage::Idle;
                self.refractory = self.refractory.saturating_sub(1);
            }
            TransientStage::CenterHf => {
                self.compute_scaled_ipl_rotations(tempo_ratio);
                self.rot_curr[self.bin_hf_start..self.bins].fill(Complex::new(1.0, 0.0));
                self.transient_stage = TransientStage::TrailHf;
            }
            TransientStage::TrailHf => {
                self.compute_scaled_ipl_rotations(tempo_ratio);
                self.fill_linear_phase_rotations(self.bin_hf_start, self.bins - 1, -hop_shift);
                self.transient_stage = TransientStage::Idle;
                self.refractory = self.refractory.saturating_sub(1);
            }
            TransientStage::Idle => {
                let mut handled_transient = false;
                if self.refractory == 0 && e_tot > 1e-6 {
                    let rms_scale = e_tot.sqrt();
                    let leading_edge = peak_sample_idx >= half_n + (self.hop_size / 4);
                    if f_low > 2.6 * self.ema_low + 0.015 * rms_scale {
                        handled_transient = true;
                        self.refractory = 3;
                        if leading_edge {
                            self.fill_linear_phase_rotations(1, self.bins - 1, hop_shift);
                            self.transient_stage = TransientStage::CenterFull;
                        } else {
                            self.rot_curr.fill(Complex::new(1.0, 0.0));
                            self.transient_stage = TransientStage::TrailFull;
                        }
                    } else if f_hf > 2.4 * self.ema_hf + 0.010 * rms_scale {
                        handled_transient = true;
                        self.refractory = 2;
                        self.compute_scaled_ipl_rotations(tempo_ratio);
                        if leading_edge {
                            self.fill_linear_phase_rotations(
                                self.bin_hf_start,
                                self.bins - 1,
                                hop_shift,
                            );
                            self.transient_stage = TransientStage::CenterHf;
                        } else {
                            self.rot_curr[self.bin_hf_start..self.bins]
                                .fill(Complex::new(1.0, 0.0));
                            self.transient_stage = TransientStage::TrailHf;
                        }
                    }
                } else if self.refractory > 0 {
                    self.refractory -= 1;
                }
                if !handled_transient {
                    self.compute_scaled_ipl_rotations(tempo_ratio);
                }
            }
        }
        self.ema_low = (1.0 - PV_FLUX_EMA_ALPHA) * self.ema_low + PV_FLUX_EMA_ALPHA * f_low;
        self.ema_hf = (1.0 - PV_FLUX_EMA_ALPHA) * self.ema_hf + PV_FLUX_EMA_ALPHA * f_hf;

        // 5. Apply identical unit rotation phasor `R[k]` to `X_L[k]` and `X_R[k]`, inverse-pack
        //    both real spectra into one complex IFFT, and overlap-add into `ola_l` / `ola_r`.
        let left_dc = self.spec_l[0] * self.rot_curr[0];
        let right_dc = self.spec_r[0] * self.rot_curr[0];
        self.fft_buf[0] = Complex::new(left_dc.re, right_dc.re);

        let nyq = self.fft_size / 2;
        let left_nyq = self.spec_l[nyq] * self.rot_curr[nyq];
        let right_nyq = self.spec_r[nyq] * self.rot_curr[nyq];
        self.fft_buf[nyq] = Complex::new(left_nyq.re, right_nyq.re);

        for k in 1..nyq {
            let rot = self.rot_curr[k];
            let yl = self.spec_l[k] * rot;
            let yr = self.spec_r[k] * rot;
            self.fft_buf[k] = Complex::new(yl.re - yr.im, yl.im + yr.re);
            self.fft_buf[self.fft_size - k] = Complex::new(yl.re + yr.im, -yl.im + yr.re);
        }

        self.fft_inv
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        for k in 0..self.fft_size {
            let ws = self.synthesis_win[k];
            let z = self.fft_buf[k];
            self.ola_l[k] += z.re * ws;
            self.ola_r[k] += z.im * ws;
        }

        // 6. Persist spectral history for the next hop.
        self.ref_prev.copy_from_slice(&self.ref_curr);
        self.rot_prev.copy_from_slice(&self.rot_curr);
        self.energy_prev.copy_from_slice(&self.energy_curr);
    }

    /// Fills `rot_curr[start_bin..end_bin]` with a pure unit linear-phase shift
    /// `exp(+i * 2*pi*k * shift_samples / N)` using a single `sin`/`cos` call + complex recurrence.
    fn fill_linear_phase_rotations(
        &mut self,
        start_bin: usize,
        end_bin: usize,
        shift_samples: f64,
    ) {
        if start_bin >= end_bin {
            return;
        }
        if shift_samples.abs() < 1e-6 {
            self.rot_curr[start_bin..end_bin].fill(Complex::new(1.0, 0.0));
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let step_angle = (TAU_F64 * shift_samples) / (self.fft_size as f64);
        #[allow(clippy::cast_precision_loss)]
        let start_angle = step_angle * (start_bin as f64);
        let step_re = step_angle.cos();
        let step_im = step_angle.sin();
        let mut cur_re = start_angle.cos();
        let mut cur_im = start_angle.sin();

        for dst in &mut self.rot_curr[start_bin..end_bin] {
            #[allow(clippy::cast_possible_truncation)]
            {
                *dst = Complex::new(cur_re as f32, cur_im as f32);
            }
            let next_re = cur_re * step_re - cur_im * step_im;
            let next_im = cur_re * step_im + cur_im * step_re;
            cur_re = next_re;
            cur_im = next_im;
        }
    }

    fn forward_unpack_and_reference(&mut self) {
        self.fft_fwd
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        let nyq = self.fft_size / 2;
        let z0 = self.fft_buf[0];
        self.spec_l[0] = Complex::new(z0.re, 0.0);
        self.spec_r[0] = Complex::new(z0.im, 0.0);

        let z_nyq = self.fft_buf[nyq];
        self.spec_l[nyq] = Complex::new(z_nyq.re, 0.0);
        self.spec_r[nyq] = Complex::new(z_nyq.im, 0.0);

        for k in 1..nyq {
            let zk = self.fft_buf[k];
            let zm = self.fft_buf[self.fft_size - k].conj();
            let xl = (zk + zm) * 0.5;
            let d = zk - zm;
            let xr = Complex::new(0.5 * d.im, -0.5 * d.re);
            self.spec_l[k] = xl;
            self.spec_r[k] = xr;
        }

        for k in 0..self.bins {
            let xl = self.spec_l[k];
            let xr = self.spec_r[k];
            let el = xl.norm_sqr();
            let er = xr.norm_sqr();
            self.energy_curr[k] = el + er;
            let dot = xl.re * xr.re + xl.im * xr.im;
            self.ref_curr[k] = if dot >= 0.0 {
                xl + xr
            } else if el >= er {
                xl
            } else {
                xr
            };
        }
    }

    fn compute_scaled_ipl_rotations(&mut self, tempo_ratio: f64) {
        let last_inner = self.bins - 2; // N/2 - 1

        // 3-point local spectral peaks on E[k] (zero-alloc fixed slice write).
        let mut peak_count = 0_usize;
        for k in 1..=last_inner {
            let e = self.energy_curr[k];
            if e >= self.energy_curr[k - 1] && e > self.energy_curr[k + 1] && e > 1e-12 {
                #[allow(clippy::cast_possible_truncation)]
                {
                    self.peaks[peak_count] = k as u16;
                }
                peak_count += 1;
            }
        }

        if peak_count == 0 {
            self.rot_curr.fill(Complex::new(1.0, 0.0));
            return;
        }

        #[allow(clippy::cast_precision_loss)]
        let h_s = self.hop_size as f64;
        let h_a = h_s * tempo_ratio.max(1e-3);
        #[allow(clippy::cast_precision_loss)]
        let two_pi_over_n = TAU_F64 / (self.fft_size as f64);

        let mut roi_start = 1_usize;
        for i in 0..peak_count {
            let p = usize::from(self.peaks[i]);
            let roi_end = if i + 1 < peak_count {
                let next_p = usize::from(self.peaks[i + 1]);
                let mut trough = p + 1;
                let mut min_e = f32::INFINITY;
                for (k, &e) in self.energy_curr.iter().enumerate().take(next_p + 1).skip(p) {
                    if e < min_e {
                        min_e = e;
                        trough = k;
                    }
                }
                trough.clamp(p + 1, next_p)
            } else {
                self.bins - 1
            };

            // Match peak `p` to strongest bin in `[p-1 ..= p+1]` in previous frame.
            let p_lo = p.saturating_sub(1).max(1);
            let p_hi = (p + 1).min(last_inner);
            let mut p_prev = p;
            let mut best_prev_e = self.energy_prev[p];
            for (j, &e) in self
                .energy_prev
                .iter()
                .enumerate()
                .take(p_hi + 1)
                .skip(p_lo)
            {
                if e > best_prev_e {
                    best_prev_e = e;
                    p_prev = j;
                }
            }

            let z_p = if best_prev_e <= 1e-18 || self.energy_curr[p] <= 1e-18 {
                Complex::new(1.0, 0.0)
            } else {
                #[allow(clippy::cast_precision_loss)]
                let omega_bar = two_pi_over_n * 0.5 * ((p + p_prev) as f64);
                let ref_p = self.ref_curr[p];
                let ref_pp = self.ref_prev[p_prev];
                let phi_curr = f64::from(ref_p.im).atan2(f64::from(ref_p.re));
                let phi_prev = f64::from(ref_pp.im).atan2(f64::from(ref_pp.re));
                let delta_phi_dev = princarg(phi_curr - phi_prev - omega_bar * h_a);
                let omega_hat = omega_bar + delta_phi_dev / h_a;

                let prev_synth = ref_pp * self.rot_prev[p_prev];
                let phi_synth_prev = f64::from(prev_synth.im).atan2(f64::from(prev_synth.re));
                let phi_synth = princarg(phi_synth_prev + omega_hat * h_s);
                let rot_angle = phi_synth - phi_curr;
                #[allow(clippy::cast_possible_truncation)]
                Complex::new(rot_angle.cos() as f32, rot_angle.sin() as f32)
            };

            self.rot_curr[roi_start..roi_end].fill(z_p);
            roi_start = roi_end;
        }
    }
}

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
