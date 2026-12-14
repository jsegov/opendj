//! Lane-packed SIMD (`wide::f32x4`) single-pass waveform engine generating all 8 rekordbox ANLZ
//! waveform structures (`PWAV`, `PWV2`, `PWV3`, `PWV4`, `PWV5`, `PWV6`, `PWV7`, `PWVC`).
//!
//! Architecture (ADR 0004):
//! - Processes L1D-resident `4,096`-frame planar `f32` stereo chunks with zero per-chunk heap
//!   allocations and zero `unsafe` code.
//! - Organizes all 10 RBJ 2nd-order Butterworth (`Q = 1/sqrt(2)`) TDF-II biquads by stage into
//!   three 4-lane SIMD banks with 4-sample algebraic lookahead (`s[n+3] = A^4 s[n-1] + u`):
//!   - **Bank 1 (Single-stage)**: `[PWV5 Low 100 Hz, PWV5 High 1500 Hz, PWV4 Env 400 Hz, PWV7 Low 300 Hz]`
//!   - **Bank 2 (BPF Stage 1)**: `[PWV5 Mid HPF 300 Hz, PWV7 Mid HPF 250 Hz, PWV7 High HPF 3000 Hz, 0]`
//!   - **Bank 3 (BPF Stage 2)**: `[PWV5 Mid LPF 3000 Hz, PWV7 Mid LPF 1200 Hz, PWV7 High LPF 9000 Hz, 0]`
//!     consuming Bank 2's `f32x4` outputs directly in NEON/SSE registers with **zero lane shuffling**.
//! - Implements exact rekordbox `calcZoomWaveColour`, quadratic 5-bit `PWV5` height compression,
//!   exact 300/200/100 ms (`0.99`/`0.98`/`0.97` per ms) `PWV7` decay envelopes, High raised-cosine
//!   transfer curve, `PWVC` normalization (`[80..=300, 80..=300, 80..=500]`), and $O(N)$ preview
//!   pooling (`PWAV`=400, `PWV2`=100, `PWV4`=1,200, `PWV6`=1,200) in < 0.15 ms.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use opendj_core::{
    DEFAULT_PWVC, DETAILED_WAVEFORM_FPS, PWAV_COLUMNS, PWV2_COLUMNS, PWV4_COLUMNS, PWV6_COLUMNS,
    WaveformSet,
};
use opendj_formats::anlz::{pack_mono_bar, pack_pwv5};
use wide::f32x4;

/// Maximum samples processed per L1D-resident frame micro-tile (covers up to 192 kHz / 150 fps).
const TILE_CAP: usize = 512;

/// Exact 13-threshold 2.0 dB ladder from rekordbox `CBeatAnalyzeThread::notifyDots` for `PWV2`.
const PWV2_THRESHOLDS_I16: [f32; 13] = [
    1_303.0, 1_641.0, 2_066.0, 2_601.0, 3_275.0, 4_124.0, 5_192.0, 6_537.0, 8_229.0, 10_361.0,
    13_044.0, 16_421.0, 20_674.0,
];

/// Exact 150 fps equivalent of rekordbox's 1 ms `PWV7` decay factors (`decay^(1000 / 150)`):
/// Low `0.99` (300 ms), Mid `0.98` (200 ms), High `0.97` (100 ms).
const PWV7_DECAY_150FPS_LOW: f32 = 0.935_185_8;
const PWV7_DECAY_150FPS_MID: f32 = 0.873_967_5;
const PWV7_DECAY_150FPS_HIGH: f32 = 0.816_204_1;

/// Scalar RBJ 2nd-order Butterworth biquad coefficients (`Q = 1/sqrt(2)`).
#[derive(Debug, Clone, Copy)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadCoeffs {
    const ZERO: Self = Self {
        b0: 0.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    /// Constructs a 2nd-order RBJ Butterworth low-pass filter (`Q = 1/sqrt(2)`).
    fn butterworth_lpf(cutoff_hz: f64, sample_rate_hz: f64) -> Self {
        let fc = cutoff_hz.clamp(1.0, 0.49 * sample_rate_hz);
        let w0 = 2.0 * PI * fc / sample_rate_hz;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 * FRAC_1_SQRT_2;
        let a0 = 1.0 + alpha;
        let one_minus_cos = 1.0 - cos_w0;
        Self {
            b0: (0.5 * one_minus_cos) / a0,
            b1: one_minus_cos / a0,
            b2: (0.5 * one_minus_cos) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    /// Constructs a 2nd-order RBJ Butterworth high-pass filter (`Q = 1/sqrt(2)`).
    fn butterworth_hpf(cutoff_hz: f64, sample_rate_hz: f64) -> Self {
        let fc = cutoff_hz.clamp(1.0, 0.49 * sample_rate_hz);
        let w0 = 2.0 * PI * fc / sample_rate_hz;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 * FRAC_1_SQRT_2;
        let a0 = 1.0 + alpha;
        let one_plus_cos = 1.0 + cos_w0;
        Self {
            b0: (0.5 * one_plus_cos) / a0,
            b1: -one_plus_cos / a0,
            b2: (0.5 * one_plus_cos) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }
}

/// Immutable read-only coefficients for a 4-lane parallel TDF-II biquad bank with exact
/// 4-sample algebraic lookahead (`s[n+3] = A^4 s[n-1] + u`).
#[derive(Debug, Clone, Copy)]
struct BiquadCoeffs4 {
    b0: f32x4,
    b1: f32x4,
    b2: f32x4,
    a1: f32x4,
    a2: f32x4,
    h1: f32x4,
    h2: f32x4,
    h3: f32x4,
    m1_00: f32x4,
    m2_00: f32x4,
    m2_01: f32x4,
    m3_00: f32x4,
    m3_01: f32x4,
    m4_00: f32x4,
    m4_01: f32x4,
    m4_10: f32x4,
    m4_11: f32x4,
    v3_0: f32x4,
    v0_1: f32x4,
    v1_1: f32x4,
    v2_1: f32x4,
    v3_1: f32x4,
}

/// Mutable 32-byte register-resident TDF-II state for a 4-lane biquad bank.
#[derive(Debug, Clone, Copy, Default)]
struct BiquadState4 {
    z1: f32x4,
    z2: f32x4,
}

impl BiquadState4 {
    #[inline]
    fn flush_denormals(&mut self) {
        let fix = |v: f32x4| -> f32x4 {
            let mut arr = v.to_array();
            for lane in &mut arr {
                if lane.abs() < 1e-24 || !lane.is_finite() {
                    *lane = 0.0;
                }
            }
            f32x4::from(arr)
        };
        self.z1 = fix(self.z1);
        self.z2 = fix(self.z2);
    }
}

impl BiquadCoeffs4 {
    #[allow(clippy::cast_possible_truncation)]
    fn new(lanes: [BiquadCoeffs; 4]) -> Self {
        let pack = |f: fn(&BiquadCoeffs) -> f64| -> f32x4 {
            f32x4::from([
                f(&lanes[0]) as f32,
                f(&lanes[1]) as f32,
                f(&lanes[2]) as f32,
                f(&lanes[3]) as f32,
            ])
        };

        let mut h1 = [0.0_f32; 4];
        let mut h2 = [0.0_f32; 4];
        let mut h3 = [0.0_f32; 4];
        let mut m1_00 = [0.0_f32; 4];
        let mut m2_00 = [0.0_f32; 4];
        let mut m2_01 = [0.0_f32; 4];
        let mut m3_00 = [0.0_f32; 4];
        let mut m3_01 = [0.0_f32; 4];
        let mut m4_00 = [0.0_f32; 4];
        let mut m4_01 = [0.0_f32; 4];
        let mut m4_10 = [0.0_f32; 4];
        let mut m4_11 = [0.0_f32; 4];
        let mut v3_0 = [0.0_f32; 4];
        let mut v0_1 = [0.0_f32; 4];
        let mut v1_1 = [0.0_f32; 4];
        let mut v2_1 = [0.0_f32; 4];
        let mut v3_1 = [0.0_f32; 4];

        for (i, c) in lanes.iter().enumerate() {
            let a = [[-c.a1, 1.0], [-c.a2, 0.0]];
            let v0 = [c.b1 - c.a1 * c.b0, c.b2 - c.a2 * c.b0];

            let mul_mat = |p: [[f64; 2]; 2], q: [[f64; 2]; 2]| -> [[f64; 2]; 2] {
                [
                    [
                        p[0][0] * q[0][0] + p[0][1] * q[1][0],
                        p[0][0] * q[0][1] + p[0][1] * q[1][1],
                    ],
                    [
                        p[1][0] * q[0][0] + p[1][1] * q[1][0],
                        p[1][0] * q[0][1] + p[1][1] * q[1][1],
                    ],
                ]
            };
            let mul_vec = |m: [[f64; 2]; 2], v: [f64; 2]| -> [f64; 2] {
                [
                    m[0][0] * v[0] + m[0][1] * v[1],
                    m[1][0] * v[0] + m[1][1] * v[1],
                ]
            };

            let m1 = a;
            let m2 = mul_mat(a, m1);
            let m3 = mul_mat(a, m2);
            let m4 = mul_mat(a, m3);

            let v1 = mul_vec(a, v0);
            let v2 = mul_vec(a, v1);
            let v3 = mul_vec(a, v2);

            h1[i] = v0[0] as f32;
            h2[i] = v1[0] as f32;
            h3[i] = v2[0] as f32;
            v3_0[i] = v3[0] as f32;

            v0_1[i] = v0[1] as f32;
            v1_1[i] = v1[1] as f32;
            v2_1[i] = v2[1] as f32;
            v3_1[i] = v3[1] as f32;

            m1_00[i] = m1[0][0] as f32;
            m2_00[i] = m2[0][0] as f32;
            m2_01[i] = m2[0][1] as f32;
            m3_00[i] = m3[0][0] as f32;
            m3_01[i] = m3[0][1] as f32;

            m4_00[i] = m4[0][0] as f32;
            m4_01[i] = m4[0][1] as f32;
            m4_10[i] = m4[1][0] as f32;
            m4_11[i] = m4[1][1] as f32;
        }

        Self {
            b0: pack(|c| c.b0),
            b1: pack(|c| c.b1),
            b2: pack(|c| c.b2),
            a1: pack(|c| c.a1),
            a2: pack(|c| c.a2),
            h1: f32x4::from(h1),
            h2: f32x4::from(h2),
            h3: f32x4::from(h3),
            m1_00: f32x4::from(m1_00),
            m2_00: f32x4::from(m2_00),
            m2_01: f32x4::from(m2_01),
            m3_00: f32x4::from(m3_00),
            m3_01: f32x4::from(m3_01),
            m4_00: f32x4::from(m4_00),
            m4_01: f32x4::from(m4_01),
            m4_10: f32x4::from(m4_10),
            m4_11: f32x4::from(m4_11),
            v3_0: f32x4::from(v3_0),
            v0_1: f32x4::from(v0_1),
            v1_1: f32x4::from(v1_1),
            v2_1: f32x4::from(v2_1),
            v3_1: f32x4::from(v3_1),
        }
    }

    /// Evaluates one sample across all 4 lanes via TDF-II.
    #[inline]
    fn step_1(&self, st: &mut BiquadState4, x: f32x4) -> f32x4 {
        let y = x.mul_add(self.b0, st.z1);
        let next_z1 = y.mul_neg_add(self.a1, x.mul_add(self.b1, st.z2));
        let next_z2 = y.mul_neg_add(self.a2, x * self.b2);
        st.z1 = next_z1;
        st.z2 = next_z2;
        y
    }

    /// Evaluates 4 consecutive samples across all 4 lanes using exact 4-sample lookahead.
    #[inline]
    fn step_4(
        &self,
        st: &mut BiquadState4,
        x0: f32x4,
        x1: f32x4,
        x2: f32x4,
        x3: f32x4,
    ) -> [f32x4; 4] {
        let b0 = self.b0;
        let h1 = self.h1;
        let h2 = self.h2;
        let h3 = self.h3;

        let u0 = b0 * x0;
        let u1 = h1.mul_add(x0, b0 * x1);
        let u2 = h2.mul_add(x0, h1.mul_add(x1, b0 * x2));
        let u3 = h3.mul_add(x0, h2.mul_add(x1, h1.mul_add(x2, b0 * x3)));

        let p1 = self
            .v3_0
            .mul_add(x0, h3.mul_add(x1, h2.mul_add(x2, h1 * x3)));
        let p2 = self.v3_1.mul_add(
            x0,
            self.v2_1.mul_add(x1, self.v1_1.mul_add(x2, self.v0_1 * x3)),
        );

        let z1 = st.z1;
        let z2 = st.z2;

        let y0 = u0 + z1;
        let y1 = self.m1_00.mul_add(z1, u1 + z2);
        let y2 = self.m2_00.mul_add(z1, self.m2_01.mul_add(z2, u2));
        let y3 = self.m3_00.mul_add(z1, self.m3_01.mul_add(z2, u3));

        st.z1 = self.m4_00.mul_add(z1, self.m4_01.mul_add(z2, p1));
        st.z2 = self.m4_10.mul_add(z1, self.m4_11.mul_add(z2, p2));

        [y0, y1, y2, y3]
    }
}

/// Compact per-frame accumulator stored at 150 fps (`N = ceil(samples * 150 / sample_rate)`).
#[derive(Debug, Clone, Copy, Default)]
struct Frame150 {
    pos_peak: f32,
    neg_trough: f32,
    abs_peak: f32,
    lpf400_peak: f32,
    pwv5_low: f32,
    pwv5_mid: f32,
    pwv5_high: f32,
    pwv7_raw_low: f32,
    pwv7_raw_mid: f32,
    pwv7_raw_high: f32,
    pwv7_env_low: f32,
    pwv7_env_mid: f32,
    pwv7_env_high: f32,
}

/// Streaming single-pass SIMD waveform generator (`PWAV`, `PWV2`–`PWV7`, `PWVC`).
///
/// Pre-allocates reusable L1D scratch buffers on construction and processes arbitrary-length
/// stereo `f32` chunks with zero per-chunk heap allocations.
#[derive(Debug, Clone)]
pub struct WaveformEngine {
    sample_rate_hz: u32,
    total_samples: u64,
    /// Power-of-two biquad decimation factor (`2` for >= 40 kHz, `4` for >= 80 kHz, `1` otherwise).
    /// All 10 waveform filters operate strictly below 9 kHz (well below 22.05 kHz Nyquist = 11.025 kHz),
    /// while raw PCM peaks/troughs still scan 100% of full-rate stereo samples.
    biquad_decim: usize,

    // Read-only lane-aligned SIMD filter coefficients:
    // Bank 1 (Single-stage): [PWV5 Low 100, PWV5 High 1500, PWV4 Env 400, PWV7 Low 300]
    coeffs_single: BiquadCoeffs4,
    // Bank 2 (BPF Stage 1):  [PWV5 Mid HPF 300, PWV7 Mid HPF 250, PWV7 High HPF 3000, 0]
    coeffs_bpf_s1: BiquadCoeffs4,
    // Bank 3 (BPF Stage 2):  [PWV5 Mid LPF 3000, PWV7 Mid LPF 1200, PWV7 High LPF 9000, 0]
    coeffs_bpf_s2: BiquadCoeffs4,

    // 32-byte mutable states per bank.
    state_single: BiquadState4,
    state_bpf_s1: BiquadState4,
    state_bpf_s2: BiquadState4,

    // L1D-resident decimated mono & intermediate BPF scratch buffers (zero heap allocation).
    tile_decim: [f32; TILE_CAP],
    tile_bpf: [f32x4; TILE_CAP],

    // Exact 150 fps frame accumulator (integer Bresenham accumulator -> zero float drift).
    frame_accum: u64,
    cur_pos_peak: f32,
    cur_neg_trough: f32,
    cur_max_single: f32x4,
    cur_max_bpf: f32x4,
    cur_has_samples: bool,

    // Streaming PWV7 decay envelopes (exact 300/200/100 ms time constants).
    env_low: f32,
    env_mid: f32,
    env_high: f32,

    // Accumulated 150 fps frames & track-wide global PCM peak.
    frames: Vec<Frame150>,
    global_abs_peak: f32,
}

impl WaveformEngine {
    /// Creates a streaming SIMD waveform engine for `sample_rate_hz`.
    ///
    /// Pass `estimated_total_frames` when known to pre-allocate the 150 fps frame vector once up
    /// front so streaming chunks perform zero heap reallocations.
    #[must_use]
    pub fn new(sample_rate_hz: u32, estimated_total_frames: Option<u64>) -> Self {
        let sr = sample_rate_hz.max(1);
        let biquad_decim = if sr >= 80_000 {
            4
        } else if sr >= 40_000 {
            2
        } else {
            1
        };
        #[allow(clippy::cast_precision_loss)]
        let filter_fs = f64::from(sr) / (biquad_decim as f64);

        let coeffs_single = BiquadCoeffs4::new([
            BiquadCoeffs::butterworth_lpf(100.0, filter_fs),
            BiquadCoeffs::butterworth_hpf(1_500.0, filter_fs),
            BiquadCoeffs::butterworth_lpf(400.0, filter_fs),
            BiquadCoeffs::butterworth_lpf(300.0, filter_fs),
        ]);

        let coeffs_bpf_s1 = BiquadCoeffs4::new([
            BiquadCoeffs::butterworth_hpf(300.0, filter_fs),
            BiquadCoeffs::butterworth_hpf(250.0, filter_fs),
            BiquadCoeffs::butterworth_hpf(3_000.0, filter_fs),
            BiquadCoeffs::ZERO,
        ]);

        let coeffs_bpf_s2 = BiquadCoeffs4::new([
            BiquadCoeffs::butterworth_lpf(3_000.0, filter_fs),
            BiquadCoeffs::butterworth_lpf(1_200.0, filter_fs),
            BiquadCoeffs::butterworth_lpf(9_000.0, filter_fs),
            BiquadCoeffs::ZERO,
        ]);

        let initial_cap =
            estimated_total_frames.map_or(0, |n| WaveformSet::expected_detailed_columns(n, sr));

        Self {
            sample_rate_hz: sr,
            total_samples: 0,
            biquad_decim,
            coeffs_single,
            coeffs_bpf_s1,
            coeffs_bpf_s2,
            state_single: BiquadState4::default(),
            state_bpf_s1: BiquadState4::default(),
            state_bpf_s2: BiquadState4::default(),
            tile_decim: [0.0; TILE_CAP],
            tile_bpf: [f32x4::ZERO; TILE_CAP],
            frame_accum: 0,
            cur_pos_peak: 0.0,
            cur_neg_trough: 0.0,
            cur_max_single: f32x4::ZERO,
            cur_max_bpf: f32x4::ZERO,
            cur_has_samples: false,
            env_low: 0.0,
            env_mid: 0.0,
            env_high: 0.0,
            frames: Vec::with_capacity(initial_cap),
            global_abs_peak: 0.0,
        }
    }

    /// Returns the total stereo frames processed so far.
    #[must_use]
    pub const fn total_samples(&self) -> u64 {
        self.total_samples
    }

    /// Processes a planar stereo `f32` chunk (`left.len() == right.len()`) in L1D-resident
    /// 150 fps frame tiles with zero heap allocations.
    pub fn process_chunk(&mut self, left: &[f32], right: &[f32]) {
        let n = left.len().min(right.len());
        if n == 0 {
            return;
        }

        let sr = u64::from(self.sample_rate_hz);
        let fps = u64::from(DETAILED_WAVEFORM_FPS);
        let max_tile_in = TILE_CAP.saturating_mul(self.biquad_decim);
        let mut offset = 0_usize;

        while offset < n {
            let rem_accum = sr.saturating_sub(self.frame_accum);
            let samples_to_frame = usize::try_from(rem_accum.div_ceil(fps))
                .unwrap_or(max_tile_in)
                .max(1);
            let tile_len = (n - offset).min(samples_to_frame).min(max_tile_in);

            self.process_tile(
                &left[offset..offset + tile_len],
                &right[offset..offset + tile_len],
            );

            offset += tile_len;
            self.total_samples = self.total_samples.saturating_add(tile_len as u64);
            self.frame_accum = self
                .frame_accum
                .saturating_add((tile_len as u64).saturating_mul(fps));

            if self.frame_accum >= sr {
                self.frame_accum -= sr;
                self.commit_frame_150();
            }
        }

        self.state_single.flush_denormals();
        self.state_bpf_s1.flush_denormals();
        self.state_bpf_s2.flush_denormals();
    }

    /// Processes one L1D-resident tile through full-rate SIMD raw peak/trough + box-decimated
    /// mono mix + zero-shuffle 4-lane SIMD biquad banks.
    #[inline]
    #[allow(clippy::too_many_lines)]
    fn process_tile(&mut self, left: &[f32], right: &[f32]) {
        let len = left.len();
        let half = f32x4::splat(0.5);
        let mut pos_v = f32x4::splat(self.cur_pos_peak);
        let mut neg_v = f32x4::splat(self.cur_neg_trough);

        // Pass 0: Full-rate SIMD stereo->mono mix + exact raw peak/trough + box anti-aliased
        // decimation into L1D scratch buffer `tile_decim[..decim_len]` using zero-bounds-check
        // `as_chunks::<4>()` slices.
        let decim_len = match self.biquad_decim {
            2 => {
                let (l_chunks, l_rem) = left.as_chunks::<4>();
                let (r_chunks, r_rem) = right.as_chunks::<4>();
                let mut out_idx = 0_usize;
                for (&lc, &rc) in l_chunks.iter().zip(r_chunks) {
                    let mv = (f32x4::from(lc) + f32x4::from(rc)) * half;
                    pos_v = pos_v.fast_max(mv);
                    neg_v = neg_v.fast_min(mv);
                    let arr = mv.to_array();
                    self.tile_decim[out_idx] = arr[0].mul_add(0.5, arr[1] * 0.5);
                    self.tile_decim[out_idx + 1] = arr[2].mul_add(0.5, arr[3] * 0.5);
                    out_idx += 2;
                }
                let mut i = 0_usize;
                while i + 1 < l_rem.len() {
                    let m0 = l_rem[i].mul_add(0.5, r_rem[i] * 0.5);
                    let m1 = l_rem[i + 1].mul_add(0.5, r_rem[i + 1] * 0.5);
                    self.cur_pos_peak = self.cur_pos_peak.max(m0).max(m1);
                    self.cur_neg_trough = self.cur_neg_trough.min(m0).min(m1);
                    self.tile_decim[out_idx] = m0.mul_add(0.5, m1 * 0.5);
                    out_idx += 1;
                    i += 2;
                }
                if i < l_rem.len() {
                    let m0 = l_rem[i].mul_add(0.5, r_rem[i] * 0.5);
                    self.cur_pos_peak = self.cur_pos_peak.max(m0);
                    self.cur_neg_trough = self.cur_neg_trough.min(m0);
                    if out_idx < TILE_CAP {
                        self.tile_decim[out_idx] = m0;
                        out_idx += 1;
                    }
                }
                out_idx
            }
            4 => {
                let (l_chunks, l_rem) = left.as_chunks::<4>();
                let (r_chunks, r_rem) = right.as_chunks::<4>();
                let mut out_idx = 0_usize;
                for (&lc, &rc) in l_chunks.iter().zip(r_chunks) {
                    let mv = (f32x4::from(lc) + f32x4::from(rc)) * half;
                    pos_v = pos_v.fast_max(mv);
                    neg_v = neg_v.fast_min(mv);
                    self.tile_decim[out_idx] = mv.reduce_add() * 0.25;
                    out_idx += 1;
                }
                if !l_rem.is_empty() {
                    let mut sum = 0.0_f32;
                    for (&l_val, &r_val) in l_rem.iter().zip(r_rem) {
                        let m = l_val.mul_add(0.5, r_val * 0.5);
                        self.cur_pos_peak = self.cur_pos_peak.max(m);
                        self.cur_neg_trough = self.cur_neg_trough.min(m);
                        sum += m;
                    }
                    if out_idx < TILE_CAP {
                        #[allow(clippy::cast_precision_loss)]
                        {
                            self.tile_decim[out_idx] = sum / (l_rem.len() as f32);
                        }
                        out_idx += 1;
                    }
                }
                out_idx
            }
            _ => {
                let (l_chunks, l_rem) = left.as_chunks::<4>();
                let (r_chunks, r_rem) = right.as_chunks::<4>();
                let mut out_idx = 0_usize;
                for (&lc, &rc) in l_chunks.iter().zip(r_chunks) {
                    let mv = (f32x4::from(lc) + f32x4::from(rc)) * half;
                    pos_v = pos_v.fast_max(mv);
                    neg_v = neg_v.fast_min(mv);
                    let arr = mv.to_array();
                    self.tile_decim[out_idx..out_idx + 4].copy_from_slice(&arr);
                    out_idx += 4;
                }
                for (&l_val, &r_val) in l_rem.iter().zip(r_rem) {
                    let m = l_val.mul_add(0.5, r_val * 0.5);
                    self.cur_pos_peak = self.cur_pos_peak.max(m);
                    self.cur_neg_trough = self.cur_neg_trough.min(m);
                    self.tile_decim[out_idx] = m;
                    out_idx += 1;
                }
                len
            }
        };

        self.cur_pos_peak = pos_v
            .to_array()
            .into_iter()
            .fold(self.cur_pos_peak, f32::max);
        self.cur_neg_trough = neg_v
            .to_array()
            .into_iter()
            .fold(self.cur_neg_trough, f32::min);
        self.cur_has_samples = true;

        // Pass 1: Bank 1 (single-stage) + Bank 2 (BPF Stage 1) overlapped over zero-bounds-check
        // 4-sample chunks so both independent recurrences execute concurrently on NEON pipelines.
        let (mono_chunks, mono_rem) = self.tile_decim[..decim_len].as_chunks::<4>();
        let (bpf_chunks, bpf_rem) = self.tile_bpf[..decim_len].as_chunks_mut::<4>();

        let mut st_single = self.state_single;
        let mut max_single = self.cur_max_single;
        let mut st_s1 = self.state_bpf_s1;

        for (&m4, dst4) in mono_chunks.iter().zip(bpf_chunks.iter_mut()) {
            let x0 = f32x4::splat(m4[0]);
            let x1 = f32x4::splat(m4[1]);
            let x2 = f32x4::splat(m4[2]);
            let x3 = f32x4::splat(m4[3]);

            let y = self.coeffs_single.step_4(&mut st_single, x0, x1, x2, x3);
            max_single = max_single
                .fast_max(y[0].abs())
                .fast_max(y[1].abs())
                .fast_max(y[2].abs())
                .fast_max(y[3].abs());

            *dst4 = self.coeffs_bpf_s1.step_4(&mut st_s1, x0, x1, x2, x3);
        }
        for (&m_val, dst) in mono_rem.iter().zip(bpf_rem.iter_mut()) {
            let x = f32x4::splat(m_val);
            let y = self.coeffs_single.step_1(&mut st_single, x);
            max_single = max_single.fast_max(y.abs());
            *dst = self.coeffs_bpf_s1.step_1(&mut st_s1, x);
        }
        self.state_single = st_single;
        self.cur_max_single = max_single;
        self.state_bpf_s1 = st_s1;

        // Pass 2: Bank 3 (BPF Stage 2) over zero-bounds-check `as_chunks::<4>()` slices.
        let (bpf_in_chunks, bpf_in_rem) = self.tile_bpf[..decim_len].as_chunks::<4>();
        let mut st_s2 = self.state_bpf_s2;
        let mut max_bpf = self.cur_max_bpf;
        for &b4 in bpf_in_chunks {
            let out_y = self
                .coeffs_bpf_s2
                .step_4(&mut st_s2, b4[0], b4[1], b4[2], b4[3]);
            max_bpf = max_bpf
                .fast_max(out_y[0].abs())
                .fast_max(out_y[1].abs())
                .fast_max(out_y[2].abs())
                .fast_max(out_y[3].abs());
        }
        for &b1 in bpf_in_rem {
            let out_y = self.coeffs_bpf_s2.step_1(&mut st_s2, b1);
            max_bpf = max_bpf.fast_max(out_y.abs());
        }
        self.state_bpf_s2 = st_s2;
        self.cur_max_bpf = max_bpf;
    }

    /// Commits one completed 150 fps frame, updating `PWV7` decay envelopes and global peak.
    #[inline]
    fn commit_frame_150(&mut self) {
        if !self.cur_has_samples {
            return;
        }

        let single = self.cur_max_single.to_array();
        let bpf = self.cur_max_bpf.to_array();

        let pwv5_low = single[0];
        let pwv5_high = single[1];
        let lpf400_peak = single[2];
        let pwv7_raw_low = single[3];

        let pwv5_mid = bpf[0];
        let pwv7_raw_mid = bpf[1];
        let pwv7_raw_high = bpf[2];

        // Exact 300 ms / 200 ms / 100 ms asymmetric peak-hold + exponential decay at 150 fps.
        self.env_low = decay_envelope(self.env_low, pwv7_raw_low, PWV7_DECAY_150FPS_LOW);
        self.env_mid = decay_envelope(self.env_mid, pwv7_raw_mid, PWV7_DECAY_150FPS_MID);
        self.env_high = decay_envelope(self.env_high, pwv7_raw_high, PWV7_DECAY_150FPS_HIGH);

        let abs_peak = self.cur_pos_peak.abs().max(self.cur_neg_trough.abs());
        self.global_abs_peak = self.global_abs_peak.max(abs_peak);

        self.frames.push(Frame150 {
            pos_peak: self.cur_pos_peak,
            neg_trough: self.cur_neg_trough,
            abs_peak,
            lpf400_peak,
            pwv5_low,
            pwv5_mid,
            pwv5_high,
            pwv7_raw_low,
            pwv7_raw_mid,
            pwv7_raw_high,
            pwv7_env_low: self.env_low,
            pwv7_env_mid: self.env_mid,
            pwv7_env_high: self.env_high,
        });

        self.cur_pos_peak = 0.0;
        self.cur_neg_trough = 0.0;
        self.cur_max_single = f32x4::ZERO;
        self.cur_max_bpf = f32x4::ZERO;
        self.cur_has_samples = false;
    }

    /// Finalizes streaming state and builds the complete [`WaveformSet`] (`PWAV`..`PWV7` + `PWVC`).
    ///
    /// Guarantees exact rekordbox 150 fps column count
    /// `pwv3.len() == pwv5.len() == pwv7.len() == ceil(total_samples * 150 / sample_rate_hz)`
    /// and fixed preview lengths (`PWAV`=400, `PWV2`=100, `PWV4`=1200, `PWV6`=1200).
    #[must_use]
    pub fn finish(mut self) -> WaveformSet {
        if self.total_samples == 0 {
            return WaveformSet::default();
        }

        if self.cur_has_samples {
            self.commit_frame_150();
        }

        let expected_cols =
            WaveformSet::expected_detailed_columns(self.total_samples, self.sample_rate_hz);
        if self.frames.len() < expected_cols {
            let pad = self.frames.last().copied().unwrap_or_default();
            self.frames.resize(expected_cols, pad);
        } else if self.frames.len() > expected_cols {
            self.frames.truncate(expected_cols);
        }

        build_waveform_set(&self.frames, self.global_abs_peak)
    }
}

/// Exact rekordbox asymmetric peak-hold + exponential decay update.
#[inline]
fn decay_envelope(env: f32, sample: f32, decay: f32) -> f32 {
    if sample > env {
        sample
    } else {
        sample + (env - sample) * decay
    }
}

/// Exact `analyzer::WaveCreator::calcZoomWaveColour` RGB color mapping (`0..=7` per channel).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn calc_zoom_wave_colour(low: f32, mid: f32, high: f32) -> (u8, u8, u8) {
    let low_pos = low.max(0.0);
    let mid_pos = mid.max(0.0);
    let high_pos = high.max(0.0);
    let max_val = low_pos.max(mid_pos).max(high_pos);
    if max_val <= 1e-12 {
        return (7, 7, 7);
    }

    let inv_max = 255.0 / max_val;
    let mut red = low_pos * inv_max;
    let mut green = mid_pos * inv_max;
    let mut blue = (high_pos * inv_max).clamp(0.0, 255.0);

    // Low-blue mud suppression (k2 = 0x3aab5602 ≈ 0.0013071897).
    if blue < 64.0 {
        let delta = (1.0 - blue / 64.0) * (red * green * 0.001_307_189_7_f32);
        red -= delta;
        green -= delta;
    }

    // Green attenuation when Red or Blue is strong, plus Blue boost.
    let rb_cap = red.max(blue).min(128.0);
    green *= 1.0 - 0.002_343_75_f32 * rb_cap;
    blue *= 1.3;

    let r_clamped = red.clamp(0.0, 255.0);
    let g_clamped = green.clamp(0.0, 255.0);
    let b_clamped = blue.clamp(0.0, 255.0);

    let mut r3 = (r_clamped as u8) >> 5;
    let mut g3 = (g_clamped as u8) >> 5;
    let mut b3 = (b_clamped as u8) >> 5;

    // Dominant-channel rounding boost when max(r, g, b) <= 31 (avoids pitch-black bars).
    if r_clamped.max(g_clamped).max(b_clamped) <= 31.0 {
        if r_clamped >= g_clamped && r_clamped >= b_clamped {
            r3 = 1;
        } else if g_clamped >= b_clamped {
            g3 = 1;
        } else {
            b3 = 1;
        }
    }

    (r3.min(7), g3.min(7), b3.min(7))
}

/// Quantizes a normalized amplitude in `[0.0, 1.0]` into `PWV5`'s quadratic 5-bit height (`0..=31`).
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn quantize_pwv5_height(peak: f32, max_peak: f32) -> u8 {
    if max_peak <= 1e-12 || peak <= 0.0 {
        return 0;
    }
    let ratio = f64::from((peak / max_peak).clamp(0.0, 1.0));
    let h_norm = (32_767.0 * ratio).trunc();
    let h5 = (h_norm * h_norm * 2.932_745_123_3e-8_f64).clamp(0.0, 31.0);
    h5 as u8
}

/// Quantizes a normalized amplitude in `[0.0, 1.0]` into `PWAV` height (`2..=25`).
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn quantize_pwav_height(norm_peak: f32) -> u8 {
    let clamped = norm_peak.clamp(0.0, 1.0);
    if clamped <= 1e-6 {
        return 2;
    }
    let level = (2.0 + clamped.powf(0.75) * 23.0).round().clamp(2.0, 25.0);
    level as u8
}

/// Quantizes a raw linear peak `[0.0, 1.0]` into `PWV2`'s exact 2.0 dB ladder (`1..=15`).
#[inline]
fn quantize_pwv2_height(peak: f32) -> u8 {
    let x = (peak.clamp(0.0, 1.0)) * 32_767.0;
    if x <= 0.5 {
        return 1;
    }
    let mut height = 2_u8;
    for &thresh in &PWV2_THRESHOLDS_I16 {
        if x > thresh {
            height += 1;
        } else {
            break;
        }
    }
    height.min(15)
}

/// Computes whiteness index (`0..=max_level`) from 3-band spectral balance.
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn compute_whiteness(low: f32, mid: f32, high: f32, max_level: u8) -> u8 {
    let total = low + mid + high;
    if total <= 1e-12 {
        return 0;
    }
    let brightness = ((high * 1.6 + mid * 0.45) / total).clamp(0.0, 1.0);
    let scaled = (brightness * f32::from(max_level)).round();
    (scaled as u8).min(max_level)
}

/// Computes `PWVC` normalization gain percentages `[Low, Mid, High]` and `PWV6` preview 3-band
/// columns from the 150 fps raw 3-band stream, matching `WaveCreator::create3BandsWholeWaveData`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn compute_pwvc_and_pwv6(frames: &[Frame150]) -> ([u16; 3], Vec<[u8; 3]>) {
    let n = frames.len();
    if n == 0 {
        return (DEFAULT_PWVC, Vec::new());
    }

    let mut cols_f64 = vec![[0.0_f64; 3]; PWV6_COLUMNS];
    let mut max_l = 0.0_f64;
    let mut max_m = 0.0_f64;
    let mut max_h = 0.0_f64;
    let mut sum_l = 0.0_f64;
    let mut sum_m = 0.0_f64;
    let mut sum_h = 0.0_f64;

    for (col, slot) in cols_f64.iter_mut().enumerate() {
        let (start, end) = pool_range(col, PWV6_COLUMNS, n);
        let mut l_acc = 0.0_f64;
        let mut m_acc = 0.0_f64;
        let mut h_acc = 0.0_f64;

        for f in &frames[start..end] {
            l_acc += f64::from(f.pwv7_raw_low);
            m_acc += f64::from(f.pwv7_raw_mid);
            h_acc += f64::from(f.pwv7_raw_high);
        }

        let count = end - start;
        if count > 0 {
            #[allow(clippy::cast_precision_loss)]
            let scale = 32_768.0 / (count as f64);
            let l = (l_acc * scale).clamp(0.0, 32_768.0);
            let m = (m_acc * scale).clamp(0.0, 32_768.0);
            let h = (h_acc * scale).clamp(0.0, 32_768.0);
            *slot = [l, m, h];
            max_l = max_l.max(l);
            max_m = max_m.max(m);
            max_h = max_h.max(h);
            sum_l += l;
            sum_m += m;
            sum_h += h;
        }
    }

    let pair_low_mid = sum_l * sum_m;
    let pair_low_high = sum_l * sum_h;
    let pair_mid_high = sum_m * sum_h;
    let mu = pair_low_mid.min(pair_low_high).min(pair_mid_high);

    let (mut g_l, mut g_m, mut g_h) = if mu > 1e-6 {
        let w_l = pair_mid_high / mu;
        let w_m = pair_low_high / mu;
        let w_h = pair_low_mid / mu;
        let max_weighted = cols_f64
            .iter()
            .map(|c| w_l * c[0] + w_m * c[1] + w_h * c[2])
            .fold(0.0_f64, f64::max);
        let scale = if max_weighted > 1e-6 {
            32_768.0 / max_weighted
        } else {
            1.0
        };
        (w_l * scale, w_m * scale, w_h * scale)
    } else {
        let gl = if max_l > 1e-6 { 32_768.0 / max_l } else { 1.0 };
        let gm = if max_m > 1e-6 { 32_768.0 / max_m } else { 1.0 };
        let gh = if max_h > 1e-6 { 32_768.0 / max_h } else { 1.0 };
        (gl, gm, gh)
    };

    if max_l > 1e-6 {
        g_l = g_l.min(32_768.0 / max_l);
    }
    if max_m > 1e-6 {
        g_m = g_m.min(32_768.0 / max_m);
    }
    if max_h > 1e-6 {
        let h_rc = 16_384.0 * (1.0 - (max_h.min(32_768.0) * PI / 32_768.0).cos());
        if h_rc > 1e-6 {
            g_h = g_h.min(32_768.0 / h_rc);
        }
    }

    let low_gain_clamped = g_l.clamp(0.8, 3.0);
    let mid_gain_clamped = g_m.clamp(0.8, 3.0);
    let high_gain_clamped = g_h.clamp(0.8, 5.0);

    let norm_coefs = [
        (low_gain_clamped * 100.0).round().clamp(80.0, 300.0) as u16,
        (mid_gain_clamped * 100.0).round().clamp(80.0, 300.0) as u16,
        (high_gain_clamped * 100.0).round().clamp(80.0, 500.0) as u16,
    ];

    let low_scale = f64::from(norm_coefs[0]) * 0.01 / 256.0;
    let mid_scale = f64::from(norm_coefs[1]) * 0.01 / 256.0;
    let high_scale = f64::from(norm_coefs[2]) * 0.01 / 256.0;

    let mut preview_3band = Vec::with_capacity(PWV6_COLUMNS);
    for c in &cols_f64 {
        preview_3band.push([
            (c[0] * low_scale).clamp(0.0, 127.0) as u8,
            (c[1] * mid_scale).clamp(0.0, 127.0) as u8,
            (c[2] * high_scale).clamp(0.0, 127.0) as u8,
        ]);
    }

    (norm_coefs, preview_3band)
}

/// Maps preview column `col` in `0..target_cols` to a non-empty `[start, end)` slice in `0..n`.
#[inline]
fn pool_range(col: usize, target_cols: usize, n: usize) -> (usize, usize) {
    debug_assert!(n > 0 && target_cols > 0);
    let start = (col.saturating_mul(n)) / target_cols;
    let next = ((col + 1).saturating_mul(n)) / target_cols;
    let clamped_start = start.min(n - 1);
    let clamped_end = next.max(clamped_start + 1).min(n);
    (clamped_start, clamped_end)
}

/// Assembles all 8 waveform buffers from the finalized 150 fps frame stream in $O(N)$ time.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
fn build_waveform_set(frames: &[Frame150], global_abs_peak: f32) -> WaveformSet {
    let n = frames.len();
    let (norm_coefs, preview_3band) = compute_pwvc_and_pwv6(frames);

    // 1. Detailed 150 fps streams: PWV3, PWV5, PWV7.
    let mut detailed_mono = Vec::with_capacity(n);
    let mut detailed_rgb = Vec::with_capacity(n);
    let mut detailed_3band = Vec::with_capacity(n);

    let gain_low = f64::from(norm_coefs[0]) * 0.01;
    let gain_mid = f64::from(norm_coefs[1]) * 0.01;
    let gain_high = f64::from(norm_coefs[2]) * 0.01;

    let inv_peak = if global_abs_peak > 1e-12 {
        1.0 / global_abs_peak
    } else {
        0.0
    };

    for f in frames {
        let h3 = ((f.abs_peak * inv_peak).clamp(0.0, 1.0) * 31.0).round() as u8;
        let w3 = compute_whiteness(f.pwv5_low, f.pwv5_mid, f.pwv5_high, 7);
        detailed_mono.push(pack_mono_bar(w3, h3.min(31)));

        let (r3, g3, b3) = calc_zoom_wave_colour(f.pwv5_low, f.pwv5_mid, f.pwv5_high);
        let h5 = quantize_pwv5_height(f.abs_peak, global_abs_peak);
        detailed_rgb.push(pack_pwv5(r3, g3, b3, h5));

        let low_env_scaled = f64::from(f.pwv7_env_low.clamp(0.0, 1.0)) * 32_768.0;
        let mid_env_scaled = f64::from(f.pwv7_env_mid.clamp(0.0, 1.0)) * 32_768.0;
        let high_env_scaled = f64::from(f.pwv7_env_high.clamp(0.0, 1.0)) * 32_768.0;

        let l7 = (low_env_scaled * gain_low / 256.0).clamp(0.0, 127.0) as u8;
        let m7 = (mid_env_scaled * gain_mid / 256.0).clamp(0.0, 127.0) as u8;
        let h7 = (64.0 * (1.0 - (high_env_scaled * PI / 32_768.0).cos()) * gain_high)
            .clamp(0.0, 127.0) as u8;
        detailed_3band.push([l7, m7, h7]);
    }

    // 2. O(N) Preview Pooling: PWAV (400), PWV2 (100), PWV4 (1,200).
    let mut preview_mono = Vec::with_capacity(PWAV_COLUMNS);
    for col in 0..PWAV_COLUMNS {
        let (start, end) = pool_range(col, PWAV_COLUMNS, n);
        let mut peak = 0.0_f32;
        let mut l_sum = 0.0_f32;
        let mut m_sum = 0.0_f32;
        let mut h_sum = 0.0_f32;
        for f in &frames[start..end] {
            peak = peak.max(f.abs_peak);
            l_sum += f.pwv5_low;
            m_sum += f.pwv5_mid;
            h_sum += f.pwv5_high;
        }
        let h = quantize_pwav_height(peak * inv_peak);
        let w = compute_whiteness(l_sum, m_sum, h_sum, 5);
        preview_mono.push(pack_mono_bar(w, h));
    }

    let mut preview_tiny = Vec::with_capacity(PWV2_COLUMNS);
    for col in 0..PWV2_COLUMNS {
        let (start, end) = pool_range(col, PWV2_COLUMNS, n);
        let peak = frames[start..end]
            .iter()
            .fold(0.0_f32, |acc, f| acc.max(f.abs_peak));
        preview_tiny.push(quantize_pwv2_height(peak));
    }

    let mut max_env400 = 0.0_f32;
    let mut max_low4 = 0.0_f32;
    let mut max_mid4 = 0.0_f32;
    let mut max_high4 = 0.0_f32;
    for f in frames {
        max_env400 = max_env400.max(f.lpf400_peak);
        max_low4 = max_low4.max(f.pwv5_low.max(f.pwv7_env_low));
        max_mid4 = max_mid4.max(f.pwv5_mid);
        max_high4 = max_high4.max(f.pwv5_high);
    }
    let pwv4_scale = global_abs_peak
        .max(max_env400)
        .max(max_low4)
        .max(max_mid4)
        .max(max_high4);
    let inv_pwv4 = if pwv4_scale > 1e-12 {
        127.0 / pwv4_scale
    } else {
        0.0
    };

    let mut preview_rgb = Vec::with_capacity(PWV4_COLUMNS);
    for col in 0..PWV4_COLUMNS {
        let (start, end) = pool_range(col, PWV4_COLUMNS, n);
        let mut pos = 0.0_f32;
        let mut neg = 0.0_f32;
        let mut env400 = 0.0_f32;
        let mut mid = 0.0_f32;
        let mut high = 0.0_f32;
        for f in &frames[start..end] {
            pos = pos.max(f.pos_peak);
            neg = neg.min(f.neg_trough);
            env400 = env400.max(f.lpf400_peak);
            mid = mid.max(f.pwv5_mid);
            high = high.max(f.pwv5_high);
        }
        let low_start = start.saturating_sub(2);
        let low_end = (end + 2).min(n);
        let mut low = 0.0_f32;
        for f in &frames[low_start..low_end] {
            low = low.max(f.pwv5_low);
        }

        preview_rgb.push([
            (pos * inv_pwv4).round().clamp(-128.0, 127.0) as i8,
            (neg * inv_pwv4).round().clamp(-128.0, 127.0) as i8,
            (env400 * inv_pwv4).round().clamp(0.0, 127.0) as i8,
            (low * inv_pwv4).round().clamp(0.0, 127.0) as i8,
            (mid * inv_pwv4).round().clamp(0.0, 127.0) as i8,
            (high * inv_pwv4).round().clamp(0.0, 127.0) as i8,
        ]);
    }

    WaveformSet {
        pwav: preview_mono,
        pwv2: preview_tiny,
        pwv3: detailed_mono,
        pwv4: preview_rgb,
        pwv5: detailed_rgb,
        pwv6: preview_3band,
        pwv7: detailed_3band,
        pwvc: norm_coefs,
    }
}

/// Convenience helper computing a complete [`WaveformSet`] in one pass over planar stereo `f32`
/// buffers in `4,096`-frame L1D chunks.
#[must_use]
pub fn compute_waveforms_stereo(sample_rate_hz: u32, left: &[f32], right: &[f32]) -> WaveformSet {
    let n = left.len().min(right.len());
    let mut engine = WaveformEngine::new(sample_rate_hz, Some(n as u64));
    let chunk_size = opendj_decode::DECODED_CHUNK_FRAMES;
    let mut offset = 0_usize;
    while offset < n {
        let end = (offset + chunk_size).min(n);
        engine.process_chunk(&left[offset..end], &right[offset..end]);
        offset = end;
    }
    engine.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use opendj_formats::anlz::{unpack_mono_bar, unpack_pwv5};

    #[test]
    fn biquad_bank_4_lookahead_matches_scalar_tdf2_reference() {
        let fs = 44_100.0;
        let coeffs = [
            BiquadCoeffs::butterworth_lpf(100.0, fs),
            BiquadCoeffs::butterworth_hpf(300.0, fs),
            BiquadCoeffs::butterworth_hpf(1_500.0, fs),
            BiquadCoeffs::butterworth_lpf(9_000.0, fs),
        ];

        let simd_coeffs = BiquadCoeffs4::new(coeffs);
        let mut simd_state = BiquadState4::default();
        let mut z1_ref = [0.0_f64; 4];
        let mut z2_ref = [0.0_f64; 4];

        let total = 4_096_usize;
        let mut input = Vec::with_capacity(total);
        for i in 0..total {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f64 / fs;
            let s = 0.4 * (2.0 * PI * 80.0 * t).sin()
                + 0.3 * (2.0 * PI * 700.0 * t).sin()
                + 0.3 * (2.0 * PI * 5_000.0 * t).sin();
            #[allow(clippy::cast_possible_truncation)]
            input.push(s as f32);
        }

        let mut max_err = 0.0_f64;
        let (chunks, _) = input.as_chunks::<4>();
        for chunk in chunks {
            let ys = simd_coeffs.step_4(
                &mut simd_state,
                f32x4::splat(chunk[0]),
                f32x4::splat(chunk[1]),
                f32x4::splat(chunk[2]),
                f32x4::splat(chunk[3]),
            );
            for (k, &x_f32) in chunk.iter().enumerate() {
                let x = f64::from(x_f32);
                let got = ys[k].to_array();
                for lane in 0..4 {
                    let c = coeffs[lane];
                    let y = c.b0 * x + z1_ref[lane];
                    let nz1 = c.b1 * x - c.a1 * y + z2_ref[lane];
                    let nz2 = c.b2 * x - c.a2 * y;
                    z1_ref[lane] = nz1;
                    z2_ref[lane] = nz2;
                    let err = (f64::from(got[lane]) - y).abs();
                    max_err = max_err.max(err);
                }
            }
        }
        assert!(
            max_err < 1e-4,
            "4-sample lookahead drifted from f64 reference: max_err={max_err}"
        );
    }

    #[test]
    fn tone_isolation_pwv7_pwv5_pwvc_and_preview_dimensions() {
        let sr = 44_100_u32;
        let duration_sec = 2_usize;
        let n = sr as usize * duration_sec;

        let make_tone = |freq_hz: f64| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let t = i as f64 / f64::from(sr);
                    #[allow(clippy::cast_possible_truncation)]
                    let s = (0.8 * (2.0 * PI * freq_hz * t).sin()) as f32;
                    s
                })
                .collect()
        };

        let low_tone = make_tone(80.0);
        let mid_tone = make_tone(700.0);
        let high_tone = make_tone(5_000.0);

        let wf_low = compute_waveforms_stereo(sr, &low_tone, &low_tone);
        let wf_mid = compute_waveforms_stereo(sr, &mid_tone, &mid_tone);
        let wf_high = compute_waveforms_stereo(sr, &high_tone, &high_tone);

        let expected_detailed = WaveformSet::expected_detailed_columns(n as u64, sr);
        for wf in [&wf_low, &wf_mid, &wf_high] {
            assert!(wf.validate().is_ok());
            assert_eq!(wf.pwav.len(), PWAV_COLUMNS);
            assert_eq!(wf.pwv2.len(), PWV2_COLUMNS);
            assert_eq!(wf.pwv4.len(), PWV4_COLUMNS);
            assert_eq!(wf.pwv6.len(), PWV6_COLUMNS);
            assert_eq!(wf.pwv3.len(), expected_detailed);
            assert_eq!(wf.pwv5.len(), expected_detailed);
            assert_eq!(wf.pwv7.len(), expected_detailed);
            assert!((80..=300).contains(&wf.pwvc[0]));
            assert!((80..=300).contains(&wf.pwvc[1]));
            assert!((80..=500).contains(&wf.pwvc[2]));
            for &b in &wf.pwav {
                let (_, h) = unpack_mono_bar(b);
                assert!((2..=25).contains(&h), "PWAV height out of 2..=25: {h}");
            }
            for &b in &wf.pwv2 {
                assert!((1..=15).contains(&b), "PWV2 byte out of 1..=15: {b}");
            }
            for &w in &wf.pwv5 {
                assert_eq!(w & 0x03, 0, "PWV5 low 2 bits must be zero");
            }
        }

        let mid_idx = expected_detailed / 2;

        // PWV7 3-band channel isolation.
        let low_col = wf_low.pwv7[mid_idx];
        assert!(
            low_col[0] > low_col[1] * 2 && low_col[0] > low_col[2] * 2,
            "80 Hz should isolate PWV7 Low: {low_col:?}"
        );
        let mid_col = wf_mid.pwv7[mid_idx];
        assert!(
            mid_col[1] > mid_col[0] && mid_col[1] > mid_col[2] * 5,
            "700 Hz should isolate PWV7 Mid: {mid_col:?}"
        );
        let high_col = wf_high.pwv7[mid_idx];
        assert!(
            high_col[2] > high_col[0] * 2 && high_col[2] > high_col[1] * 2,
            "5000 Hz should isolate PWV7 High: {high_col:?}"
        );

        // PWV5 RGB color differentiation.
        let (r_low, g_low, b_low, h_low) = unpack_pwv5(wf_low.pwv5[mid_idx]);
        let (r_mid, g_mid, b_mid, h_mid) = unpack_pwv5(wf_mid.pwv5[mid_idx]);
        let (r_hi, g_hi, b_hi, h_hi) = unpack_pwv5(wf_high.pwv5[mid_idx]);
        assert!(r_low > g_low && r_low > b_low && h_low > 20);
        assert!(g_mid > r_mid && g_mid > b_mid && h_mid > 20);
        assert!(b_hi > r_hi && b_hi > g_hi && h_hi > 20);

        // PWV4 signed positive peak and negative trough (span >= 1 full 12.5 ms cycle of 80 Hz).
        let center_slice = &wf_low.pwv4[PWV4_COLUMNS / 2 - 8..PWV4_COLUMNS / 2 + 8];
        let max_pos = center_slice.iter().map(|c| c[0]).max().unwrap_or(0);
        let min_neg = center_slice.iter().map(|c| c[1]).min().unwrap_or(0);
        assert!(max_pos > 50, "PWV4 pos peak expected positive: {max_pos}");
        assert!(
            min_neg < -50,
            "PWV4 neg trough expected negative: {min_neg}"
        );
    }

    #[test]
    fn pwv7_decay_envelope_decays_monotonically_after_burst() {
        let sr = 44_100_u32;
        let total = sr as usize * 2;
        let mut pcm = vec![0.0_f32; total];
        // 100 ms 80 Hz burst followed by 1.9 s silence.
        for (i, s) in pcm.iter_mut().take(sr as usize / 10).enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f64 / f64::from(sr);
            #[allow(clippy::cast_possible_truncation)]
            {
                *s = (0.9 * (2.0 * PI * 80.0 * t).sin()) as f32;
            }
        }
        let wf = compute_waveforms_stereo(sr, &pcm, &pcm);
        // Frame 12 is peak of burst (~80 ms); frame 30 (~200 ms) is decaying; frame 90 (~600 ms) is near zero.
        let peak_l = wf.pwv7[12][0];
        let decay_l = wf.pwv7[30][0];
        let tail_l = wf.pwv7[90][0];
        assert!(
            peak_l > decay_l && decay_l > tail_l && decay_l > 5,
            "expected smooth PWV7 decay envelope: peak={peak_l}, decay={decay_l}, tail={tail_l}"
        );
    }
}
