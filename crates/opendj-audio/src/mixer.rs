//! 3-Band DJ Isolator/EQ (LR4 full-kill crossover), Trim + `AutoGain`, Crossfader curves,
//! Master soft-clip safety limiter, and peak VU metering — 100% safe & zero-allocation.
//!
//! Filter topology:
//! - Uses 4th-order Linkwitz-Riley (LR4) crossovers at `284 Hz` (Low/Mid) and `4,649 Hz`
//!   (Mid/High, matching rekordbox's `ThreeBandSeparate` crossovers) plus a phase-compensating
//!   2nd-order all-pass on the Low band at `4,649 Hz`.
//! - At unity `(0 dB, 0 dB, 0 dB)`, the three bands sum to an exact all-pass (`0.00 dB` ripple
//!   across the entire audible spectrum).
//! - Each band supports full kill (`-inf` / `gain == 0.0`) up to `+6 dB`.

use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};

use serde::{Deserialize, Serialize};

/// Low/Mid isolator crossover frequency in Hz (matching rekordbox `ThreeBandSeparate`).
pub const ISOLATOR_LOW_CROSSOVER_HZ: f32 = 284.0;

/// Mid/High isolator crossover frequency in Hz (matching rekordbox `ThreeBandSeparate`).
pub const ISOLATOR_HIGH_CROSSOVER_HZ: f32 = 4_649.0;

/// Minimum dB threshold treated as full kill (`gain = 0.0`).
pub const FULL_KILL_DB_THRESHOLD: f32 = -60.0;

/// Maximum DJ EQ boost in dB (`+6.0 dB`).
pub const MAX_EQ_BOOST_DB: f32 = 6.0;

/// Soft-clip limiter knee threshold (transparent below `0.90`, smooth `tanh` ceiling at `1.0`).
const LIMITER_THRESHOLD: f32 = 0.90;

/// Crossfader response curve presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CrossfaderCurve {
    /// Constant-power cosine/sine curve (`-3 dB` each at center, smooth club transitions).
    #[default]
    EqualPower,
    /// Linear DJM-style curve (`1.0` at center for both decks, linear fade toward opposite end).
    Linear,
    /// Sharp scratch cut curve (fast cut-in near edges for turntablism).
    SharpScratch,
    /// Crossfader bypassed (`1.0` gain on both decks regardless of position).
    Thru,
}

impl CrossfaderCurve {
    /// Evaluates `(gain_a, gain_b)` for a crossfader position in `[-1.0, 1.0]`
    /// (`-1.0` = full Deck A, `0.0` = center, `+1.0` = full Deck B).
    #[must_use]
    pub fn evaluate(self, position: f32) -> (f32, f32) {
        let pos = if position.is_finite() {
            position.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let t = f32::midpoint(pos, 1.0); // 0.0 = A, 0.5 = center, 1.0 = B

        match self {
            Self::EqualPower => {
                if pos <= -1.0 {
                    (1.0, 0.0)
                } else if pos >= 1.0 {
                    (0.0, 1.0)
                } else {
                    let angle = t * FRAC_PI_2;
                    (angle.cos(), angle.sin())
                }
            }
            Self::Linear => {
                let gain_a = ((1.0 - t) * 2.0).clamp(0.0, 1.0);
                let gain_b = (t * 2.0).clamp(0.0, 1.0);
                (gain_a, gain_b)
            }
            Self::SharpScratch => {
                // Cuts in sharply within the outer 10% of travel.
                const CUT_WIDTH: f32 = 0.10;
                let gain_a = if t <= 1.0 - CUT_WIDTH {
                    1.0
                } else {
                    ((1.0 - t) / CUT_WIDTH).clamp(0.0, 1.0)
                };
                let gain_b = if t >= CUT_WIDTH {
                    1.0
                } else {
                    (t / CUT_WIDTH).clamp(0.0, 1.0)
                };
                (gain_a, gain_b)
            }
            Self::Thru => (1.0, 1.0),
        }
    }
}

/// Converts decibels to linear amplitude, mapping `<= FULL_KILL_DB_THRESHOLD` or non-finite values
/// to exact `0.0`.
#[inline]
#[must_use]
pub fn db_to_linear_with_kill(db: f32) -> f32 {
    if !db.is_finite() || db <= FULL_KILL_DB_THRESHOLD {
        0.0
    } else {
        10.0_f32.powf(db * 0.05)
    }
}

/// Converts decibels to linear gain (clamping non-finite values to `1.0`).
#[inline]
#[must_use]
pub fn db_to_linear(db: f32) -> f32 {
    if db.is_finite() {
        10.0_f32.powf(db * 0.05)
    } else {
        1.0
    }
}

/// Direct Form II Transposed (`TDF-II`) 2nd-order biquad filter (stereo pair).
#[derive(Debug, Clone, Copy, Default)]
struct StereoBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1_l: f32,
    z2_l: f32,
    z1_r: f32,
    z2_r: f32,
}

impl StereoBiquad {
    /// Computes normalized 2nd-order Butterworth low-pass coefficients (`Q = 1/sqrt(2)`).
    #[must_use]
    fn butterworth_lpf(cutoff_hz: f32, sample_rate_hz: f32) -> Self {
        let fc = cutoff_hz.clamp(10.0, sample_rate_hz * 0.45);
        let w0 = 2.0 * PI * fc / sample_rate_hz;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 - cos_w0) * 0.5) / a0;
        let b1 = (1.0 - cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            ..Self::default()
        }
    }

    /// Computes normalized 2nd-order Butterworth high-pass coefficients (`Q = 1/sqrt(2)`).
    #[must_use]
    fn butterworth_hpf(cutoff_hz: f32, sample_rate_hz: f32) -> Self {
        let fc = cutoff_hz.clamp(10.0, sample_rate_hz * 0.45);
        let w0 = 2.0 * PI * fc / sample_rate_hz;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        let b0 = f32::midpoint(1.0, cos_w0) / a0;
        let b1 = -(1.0 + cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            ..Self::default()
        }
    }

    /// Computes a 2nd-order all-pass filter (`Q = 1/sqrt(2)`) matching the phase response of an
    /// LR4 sum at `cutoff_hz`.
    #[must_use]
    fn allpass_lr4_match(cutoff_hz: f32, sample_rate_hz: f32) -> Self {
        let fc = cutoff_hz.clamp(10.0, sample_rate_hz * 0.45);
        let w0 = 2.0 * PI * fc / sample_rate_hz;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        let b0 = (1.0 - alpha) / a0;
        let b1 = (-2.0 * cos_w0) / a0;
        let b2 = (1.0 + alpha) / a0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            ..Self::default()
        }
    }

    fn reset(&mut self) {
        self.z1_l = 0.0;
        self.z2_l = 0.0;
        self.z1_r = 0.0;
        self.z2_r = 0.0;
    }

    #[inline]
    fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let out_l = self.b0 * in_l + self.z1_l;
        self.z1_l = self.b1 * in_l - self.a1 * out_l + self.z2_l;
        self.z2_l = self.b2 * in_l - self.a2 * out_l;

        let out_r = self.b0 * in_r + self.z1_r;
        self.z1_r = self.b1 * in_r - self.a1 * out_r + self.z2_r;
        self.z2_r = self.b2 * in_r - self.a2 * out_r;

        (out_l, out_r)
    }
}

/// Stereo 3-band DJ Isolator / EQ (Low `< 284 Hz`, Mid `284–4649 Hz`, High `> 4649 Hz`) using
/// phase-aligned 4th-order Linkwitz-Riley crossovers with full-kill (`0.0`) to `+6 dB` gains.
#[derive(Debug, Clone, Copy)]
pub struct ThreeBandIsolator {
    lp_low_1: StereoBiquad,
    lp_low_2: StereoBiquad,
    hp_low_1: StereoBiquad,
    hp_low_2: StereoBiquad,
    ap_low_phase: StereoBiquad,
    lp_high_1: StereoBiquad,
    lp_high_2: StereoBiquad,
    hp_high_1: StereoBiquad,
    hp_high_2: StereoBiquad,
    target_low_gain: f32,
    target_mid_gain: f32,
    target_high_gain: f32,
    smooth_low_gain: f32,
    smooth_mid_gain: f32,
    smooth_high_gain: f32,
    low_kill: bool,
    mid_kill: bool,
    high_kill: bool,
    smooth_coeff: f32,
}

impl ThreeBandIsolator {
    /// Builds a 3-band LR4 DJ isolator tuned for `sample_rate_hz`.
    #[must_use]
    pub fn new(sample_rate_hz: u32) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let sr = (sample_rate_hz.max(8_000)) as f32;
        // ~4 ms 1-pole gain smoother to avoid zipper noise while staying snappy on kill toggles.
        let smooth_coeff = 1.0 - (-1.0 / (0.004 * sr)).exp();

        Self {
            lp_low_1: StereoBiquad::butterworth_lpf(ISOLATOR_LOW_CROSSOVER_HZ, sr),
            lp_low_2: StereoBiquad::butterworth_lpf(ISOLATOR_LOW_CROSSOVER_HZ, sr),
            hp_low_1: StereoBiquad::butterworth_hpf(ISOLATOR_LOW_CROSSOVER_HZ, sr),
            hp_low_2: StereoBiquad::butterworth_hpf(ISOLATOR_LOW_CROSSOVER_HZ, sr),
            ap_low_phase: StereoBiquad::allpass_lr4_match(ISOLATOR_HIGH_CROSSOVER_HZ, sr),
            lp_high_1: StereoBiquad::butterworth_lpf(ISOLATOR_HIGH_CROSSOVER_HZ, sr),
            lp_high_2: StereoBiquad::butterworth_lpf(ISOLATOR_HIGH_CROSSOVER_HZ, sr),
            hp_high_1: StereoBiquad::butterworth_hpf(ISOLATOR_HIGH_CROSSOVER_HZ, sr),
            hp_high_2: StereoBiquad::butterworth_hpf(ISOLATOR_HIGH_CROSSOVER_HZ, sr),
            target_low_gain: 1.0,
            target_mid_gain: 1.0,
            target_high_gain: 1.0,
            smooth_low_gain: 1.0,
            smooth_mid_gain: 1.0,
            smooth_high_gain: 1.0,
            low_kill: false,
            mid_kill: false,
            high_kill: false,
            smooth_coeff,
        }
    }

    /// Resets internal filter delay lines to zero.
    pub fn reset(&mut self) {
        self.lp_low_1.reset();
        self.lp_low_2.reset();
        self.hp_low_1.reset();
        self.hp_low_2.reset();
        self.ap_low_phase.reset();
        self.lp_high_1.reset();
        self.lp_high_2.reset();
        self.hp_high_1.reset();
        self.hp_high_2.reset();
    }

    /// Sets Low/Mid/High EQ gains in dB (`<= -60 dB` or `-inf` = full kill; max `+6 dB`).
    pub fn set_gains_db(&mut self, low_db: f32, mid_db: f32, high_db: f32) {
        self.target_low_gain = db_to_linear_with_kill(low_db.min(MAX_EQ_BOOST_DB));
        self.target_mid_gain = db_to_linear_with_kill(mid_db.min(MAX_EQ_BOOST_DB));
        self.target_high_gain = db_to_linear_with_kill(high_db.min(MAX_EQ_BOOST_DB));
    }

    /// Sets independent per-band kill switches.
    #[allow(clippy::fn_params_excessive_bools)]
    pub fn set_kills(&mut self, low_kill: bool, mid_kill: bool, high_kill: bool) {
        self.low_kill = low_kill;
        self.mid_kill = mid_kill;
        self.high_kill = high_kill;
    }

    /// Immediately snaps smoothed gains to their current targets (useful for initial setup/tests).
    pub fn snap_gains(&mut self) {
        self.smooth_low_gain = if self.low_kill {
            0.0
        } else {
            self.target_low_gain
        };
        self.smooth_mid_gain = if self.mid_kill {
            0.0
        } else {
            self.target_mid_gain
        };
        self.smooth_high_gain = if self.high_kill {
            0.0
        } else {
            self.target_high_gain
        };
    }

    /// Processes a single stereo sample through the 3-band isolator with smooth gain ramping.
    #[inline]
    pub fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let eff_low = if self.low_kill {
            0.0
        } else {
            self.target_low_gain
        };
        let eff_mid = if self.mid_kill {
            0.0
        } else {
            self.target_mid_gain
        };
        let eff_high = if self.high_kill {
            0.0
        } else {
            self.target_high_gain
        };

        self.smooth_low_gain += self.smooth_coeff * (eff_low - self.smooth_low_gain);
        self.smooth_mid_gain += self.smooth_coeff * (eff_mid - self.smooth_mid_gain);
        self.smooth_high_gain += self.smooth_coeff * (eff_high - self.smooth_high_gain);

        // Low band: LR4 LPF @ 284 Hz + AP2 phase alignment @ 4649 Hz.
        let (low_stage1_l, low_stage1_r) = self.lp_low_1.process_stereo(in_l, in_r);
        let (low_stage2_l, low_stage2_r) = self.lp_low_2.process_stereo(low_stage1_l, low_stage1_r);
        let (low_l, low_r) = self.ap_low_phase.process_stereo(low_stage2_l, low_stage2_r);

        // Mid + High complement: LR4 HPF @ 284 Hz.
        let (upper_stage1_l, upper_stage1_r) = self.hp_low_1.process_stereo(in_l, in_r);
        let (upper_l, upper_r) = self.hp_low_2.process_stereo(upper_stage1_l, upper_stage1_r);

        // Mid band: LR4 LPF @ 4649 Hz applied to Mid+High.
        let (mid_stage1_l, mid_stage1_r) = self.lp_high_1.process_stereo(upper_l, upper_r);
        let (mid_l, mid_r) = self.lp_high_2.process_stereo(mid_stage1_l, mid_stage1_r);

        // High band: LR4 HPF @ 4649 Hz applied to Mid+High.
        let (high_stage1_l, high_stage1_r) = self.hp_high_1.process_stereo(upper_l, upper_r);
        let (high_l, high_r) = self.hp_high_2.process_stereo(high_stage1_l, high_stage1_r);

        let out_l = low_l * self.smooth_low_gain
            + mid_l * self.smooth_mid_gain
            + high_l * self.smooth_high_gain;
        let out_r = low_r * self.smooth_low_gain
            + mid_r * self.smooth_mid_gain
            + high_r * self.smooth_high_gain;
        (out_l, out_r)
    }
}

/// Per-deck mixer channel strip (Trim + `AutoGain`, 3-band EQ isolator, channel fader, peak VU).
#[derive(Debug, Clone, Copy)]
pub struct DeckChannelStrip {
    /// Trim gain in dB (`-24.0..=+12.0`).
    pub trim_db: f32,
    /// Track `AutoGain` offset in dB (from `LoudnessInfo.auto_gain_db`).
    pub auto_gain_db: f32,
    /// Whether `AutoGain` is applied.
    pub auto_gain_enabled: bool,
    /// Channel fader level in `[0.0, 1.0]`.
    pub fader: f32,
    /// 3-band DJ Isolator/EQ.
    pub isolator: ThreeBandIsolator,
    smooth_input_gain: f32,
    smooth_fader: f32,
    smooth_coeff: f32,
    vu_left: f32,
    vu_right: f32,
    vu_decay: f32,
}

impl DeckChannelStrip {
    /// Creates a unity-gain channel strip configured for `sample_rate_hz`.
    #[must_use]
    pub fn new(sample_rate_hz: u32) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let sr = (sample_rate_hz.max(8_000)) as f32;
        let smooth_coeff = 1.0 - (-1.0 / (0.004 * sr)).exp();
        // ~150 ms peak meter decay time constant.
        let vu_decay = (-1.0 / (0.150 * sr)).exp();

        Self {
            trim_db: 0.0,
            auto_gain_db: 0.0,
            auto_gain_enabled: true,
            fader: 1.0,
            isolator: ThreeBandIsolator::new(sample_rate_hz),
            smooth_input_gain: 1.0,
            smooth_fader: 1.0,
            smooth_coeff,
            vu_left: 0.0,
            vu_right: 0.0,
            vu_decay,
        }
    }

    /// Resets filter states and VU meters.
    pub fn reset_dsp(&mut self) {
        self.isolator.reset();
        self.vu_left = 0.0;
        self.vu_right = 0.0;
    }

    /// Sets trim in dB (clamped to `[-24.0, 12.0]`).
    pub fn set_trim_db(&mut self, db: f32) {
        if db.is_finite() {
            self.trim_db = db.clamp(-24.0, 12.0);
        }
    }

    /// Sets track `AutoGain` in dB (clamped to `[-24.0, 24.0]`).
    pub fn set_auto_gain_db(&mut self, db: f32) {
        if db.is_finite() {
            self.auto_gain_db = db.clamp(-24.0, 24.0);
        }
    }

    /// Sets channel fader level in `[0.0, 1.0]`.
    pub fn set_fader(&mut self, level: f32) {
        if level.is_finite() {
            self.fader = level.clamp(0.0, 1.0);
        }
    }

    /// Returns the combined linear input gain (`trim_db + effective auto_gain_db`).
    #[must_use]
    pub fn target_input_gain(&self) -> f32 {
        let total_db = self.trim_db
            + if self.auto_gain_enabled {
                self.auto_gain_db
            } else {
                0.0
            };
        db_to_linear(total_db)
    }

    /// Processes a stereo deck sample through Trim/AutoGain, 3-band EQ, channel fader, and peak VU.
    #[inline]
    pub fn process_stereo(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let target_in = self.target_input_gain();
        self.smooth_input_gain += self.smooth_coeff * (target_in - self.smooth_input_gain);
        self.smooth_fader += self.smooth_coeff * (self.fader - self.smooth_fader);

        let trimmed_l = in_l * self.smooth_input_gain;
        let trimmed_r = in_r * self.smooth_input_gain;

        let (eq_l, eq_r) = self.isolator.process_stereo(trimmed_l, trimmed_r);
        let out_l = eq_l * self.smooth_fader;
        let out_r = eq_r * self.smooth_fader;

        self.vu_left = (self.vu_left * self.vu_decay).max(out_l.abs());
        self.vu_right = (self.vu_right * self.vu_decay).max(out_r.abs());

        (out_l, out_r)
    }

    /// Returns current stereo peak VU readings `(left, right)`.
    #[must_use]
    pub const fn vu_peaks(&self) -> (f32, f32) {
        (self.vu_left, self.vu_right)
    }
}

/// Master DJ mixer combining Deck A and Deck B via crossfader, master gain, soft-clip limiter,
/// and master peak VU metering.
#[derive(Debug, Clone, Copy)]
pub struct MasterMixer {
    /// Crossfader position in `[-1.0, 1.0]`.
    pub crossfader: f32,
    /// Crossfader attenuation curve.
    pub crossfader_curve: CrossfaderCurve,
    /// Master output gain in dB (`-inf..=+6.0`).
    pub master_gain_db: f32,
    smooth_xf_a: f32,
    smooth_xf_b: f32,
    smooth_master_gain: f32,
    smooth_coeff: f32,
    vu_left: f32,
    vu_right: f32,
    vu_decay: f32,
}

impl MasterMixer {
    /// Constructs a master mixer centered at `0.0` with `EqualPower` curve and `0 dB` master gain.
    #[must_use]
    pub fn new(sample_rate_hz: u32) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let sr = (sample_rate_hz.max(8_000)) as f32;
        let smooth_coeff = 1.0 - (-1.0 / (0.004 * sr)).exp();
        let vu_decay = (-1.0 / (0.150 * sr)).exp();
        let (xf_a, xf_b) = CrossfaderCurve::EqualPower.evaluate(0.0);

        Self {
            crossfader: 0.0,
            crossfader_curve: CrossfaderCurve::EqualPower,
            master_gain_db: 0.0,
            smooth_xf_a: xf_a,
            smooth_xf_b: xf_b,
            smooth_master_gain: 1.0,
            smooth_coeff,
            vu_left: 0.0,
            vu_right: 0.0,
            vu_decay,
        }
    }

    /// Sets crossfader position in `[-1.0, 1.0]`.
    pub fn set_crossfader(&mut self, position: f32) {
        if position.is_finite() {
            self.crossfader = position.clamp(-1.0, 1.0);
        }
    }

    /// Sets master gain in dB (capped at `+6.0 dB`; `<= -60 dB` mutes).
    pub fn set_master_gain_db(&mut self, db: f32) {
        if db.is_finite() {
            self.master_gain_db = db.min(MAX_EQ_BOOST_DB);
        } else if db.is_sign_negative() {
            self.master_gain_db = f32::NEG_INFINITY;
        }
    }

    /// Sums stereo samples from Deck A and Deck B through the smoothed crossfader, master gain,
    /// soft-clip safety limiter, and master peak VU meters.
    #[inline]
    pub fn mix_stereo(&mut self, a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
        let (target_a, target_b) = self.crossfader_curve.evaluate(self.crossfader);
        let target_master = db_to_linear_with_kill(self.master_gain_db);

        self.smooth_xf_a += self.smooth_coeff * (target_a - self.smooth_xf_a);
        self.smooth_xf_b += self.smooth_coeff * (target_b - self.smooth_xf_b);
        self.smooth_master_gain += self.smooth_coeff * (target_master - self.smooth_master_gain);

        let sum_l = (a.0 * self.smooth_xf_a + b.0 * self.smooth_xf_b) * self.smooth_master_gain;
        let sum_r = (a.1 * self.smooth_xf_a + b.1 * self.smooth_xf_b) * self.smooth_master_gain;

        let lim_l = soft_clip_limit(sum_l);
        let lim_r = soft_clip_limit(sum_r);

        self.vu_left = (self.vu_left * self.vu_decay).max(lim_l.abs());
        self.vu_right = (self.vu_right * self.vu_decay).max(lim_r.abs());

        (lim_l, lim_r)
    }

    /// Returns current master stereo peak VU readings `(left, right)`.
    #[must_use]
    pub const fn vu_peaks(&self) -> (f32, f32) {
        (self.vu_left, self.vu_right)
    }
}

/// C1-continuous soft-clip safety limiter: exact unity for `|x| <= 0.90`, smoothly compressed
/// via `tanh` asymptotically bounded inside `(-1.0, 1.0)`.
#[inline]
#[must_use]
pub fn soft_clip_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let abs_x = x.abs();
    if abs_x <= LIMITER_THRESHOLD {
        x
    } else {
        let headroom = 1.0 - LIMITER_THRESHOLD;
        let compressed =
            LIMITER_THRESHOLD + headroom * ((abs_x - LIMITER_THRESHOLD) / headroom).tanh();
        compressed.copysign(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measure_sine_rms(isolator: &mut ThreeBandIsolator, freq_hz: f32, sr: usize) -> f32 {
        isolator.reset();
        isolator.snap_gains();
        let total = sr / 2; // 0.5 s
        let settle = sr / 10; // skip transient
        let mut sq_sum = 0.0_f64;
        let mut count = 0_usize;
        for i in 0..total {
            #[allow(clippy::cast_precision_loss)]
            let s = (2.0 * PI * freq_hz * (i as f32) / (sr as f32)).sin();
            let (out_l, _) = isolator.process_stereo(s, s);
            if i >= settle {
                sq_sum += f64::from(out_l) * f64::from(out_l);
                count += 1;
            }
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        {
            (sq_sum / (count.max(1) as f64)).sqrt() as f32
        }
    }

    #[test]
    fn lr4_isolator_is_flat_at_unity_and_kills_isolated_bands() {
        let sr = 44_100_usize;
        let mut iso = ThreeBandIsolator::new(44_100);
        let expected_rms = FRAC_1_SQRT_2;

        // Unity response across Low (80 Hz), Mid (1000 Hz), High (10000 Hz).
        for &freq in &[80.0_f32, 1_000.0, 10_000.0] {
            let rms = measure_sine_rms(&mut iso, freq, sr);
            assert!(
                (rms - expected_rms).abs() < 0.02,
                "unity rms at {freq} Hz was {rms}, expected ~{expected_rms}"
            );
        }

        // Low kill attenuates 60 Hz by > 40 dB while preserving 1 kHz.
        iso.set_kills(true, false, false);
        let low_killed = measure_sine_rms(&mut iso, 60.0, sr);
        let mid_preserved = measure_sine_rms(&mut iso, 1_000.0, sr);
        assert!(
            low_killed < 0.01,
            "expected 60 Hz killed, got rms={low_killed}"
        );
        assert!((mid_preserved - expected_rms).abs() < 0.03);

        // Full 3-band kill produces exact silence.
        iso.set_kills(true, true, true);
        let all_killed = measure_sine_rms(&mut iso, 1_000.0, sr);
        assert!(all_killed < 1e-6);
    }

    #[test]
    fn crossfader_and_limiter_invariants() {
        let (a_left, b_left) = CrossfaderCurve::EqualPower.evaluate(-1.0);
        assert!((a_left - 1.0).abs() < 1e-6 && b_left.abs() < 1e-6);

        let (a_mid, b_mid) = CrossfaderCurve::EqualPower.evaluate(0.0);
        assert!((a_mid * a_mid + b_mid * b_mid - 1.0).abs() < 1e-6);

        let (a_right, b_right) = CrossfaderCurve::EqualPower.evaluate(1.0);
        assert!(a_right.abs() < 1e-6 && (b_right - 1.0).abs() < 1e-6);

        assert!((soft_clip_limit(0.5) - 0.5).abs() < 1e-6);
        assert!(soft_clip_limit(10.0) <= 1.0 && soft_clip_limit(10.0) > 0.99);
        assert!(soft_clip_limit(-10.0) >= -1.0 && soft_clip_limit(-10.0) < -0.99);
    }
}
