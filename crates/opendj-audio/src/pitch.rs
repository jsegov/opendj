//! Pitch slider ranges, momentary pitch bend, BPM Sync math, and zero-allocation 4-point
//! Catmull-Rom cubic Hermite fractional resampling (used when Key Lock is OFF).

use serde::{Deserialize, Serialize};

/// Selectable DJ tempo fader range (`±6%`, `±10%`, `±16%`, or `Wide`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PitchRange {
    /// `±6%` pitch range (`0.94..=1.06`).
    PlusMinus6,
    /// `±10%` pitch range (`0.90..=1.10`, CDJ/rekordbox default).
    #[default]
    PlusMinus10,
    /// `±16%` pitch range (`0.84..=1.16`).
    PlusMinus16,
    /// Wide range (`-100%..=+100%`, i.e. `0.0..=2.0` playback rate).
    Wide,
}

impl PitchRange {
    /// Maximum fractional tempo deviation (`0.06`, `0.10`, `0.16`, or `1.00`).
    #[must_use]
    pub const fn max_fraction(self) -> f64 {
        match self {
            Self::PlusMinus6 => 0.06,
            Self::PlusMinus10 => 0.10,
            Self::PlusMinus16 => 0.16,
            Self::Wide => 1.00,
        }
    }
}

/// Real-time deck pitch/tempo controller state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PitchState {
    /// Active pitch fader range.
    pub range: PitchRange,
    /// Normalized pitch fader position in `[-1.0, 1.0]` (`0.0` = 0% tempo change).
    pub fader_normalized: f64,
    /// Momentary jog/button pitch bend ratio offset (clamped to `[-0.25, 0.25]`).
    pub bend_ratio: f64,
    /// Whether Key Lock (Master Tempo) is enabled.
    pub key_lock: bool,
    /// Whether reverse playback is engaged.
    pub reverse: bool,
}

impl Default for PitchState {
    fn default() -> Self {
        Self {
            range: PitchRange::default(),
            fader_normalized: 0.0,
            bend_ratio: 0.0,
            key_lock: false,
            reverse: false,
        }
    }
}

impl PitchState {
    /// Sets the normalized pitch fader value (clamped to `[-1.0, 1.0]`).
    pub fn set_fader_normalized(&mut self, value: f64) {
        if value.is_finite() {
            self.fader_normalized = value.clamp(-1.0, 1.0);
        }
    }

    /// Sets the momentary pitch bend offset (clamped to `[-0.25, 0.25]`).
    pub fn set_bend_ratio(&mut self, bend_ratio: f64) {
        if bend_ratio.is_finite() {
            self.bend_ratio = bend_ratio.clamp(-0.25, 0.25);
        }
    }

    /// Adjusts `fader_normalized` (widening [`PitchRange`] if necessary) so `original_bpm`
    /// matches `target_bpm`, clearing any active pitch bend.
    pub fn sync_to_bpm(&mut self, original_bpm: f64, target_bpm: f64) {
        self.sync_to_bpm_preserve_bend(original_bpm, target_bpm);
        self.bend_ratio = 0.0;
    }

    /// Adjusts `fader_normalized` (widening [`PitchRange`] if necessary) so `original_bpm`
    /// matches `target_bpm`, preserving `bend_ratio` for micro-PLL phase tracking.
    pub fn sync_to_bpm_preserve_bend(&mut self, original_bpm: f64, target_bpm: f64) {
        if !original_bpm.is_finite()
            || !target_bpm.is_finite()
            || original_bpm <= 0.0
            || target_bpm <= 0.0
        {
            return;
        }
        let ratio = (target_bpm / original_bpm).clamp(0.0, 2.0);
        self.set_tempo_ratio_preserve_bend(ratio);
    }

    /// Sets the deck tempo ratio directly (`[0.0, 2.0]`), widening [`PitchRange`] as needed and
    /// clearing any momentary pitch bend. Used by `bpm_glide` automation (`[0.5, 2.0]`).
    pub fn set_tempo_ratio(&mut self, ratio: f64) {
        self.set_tempo_ratio_preserve_bend(ratio);
        self.bend_ratio = 0.0;
    }

    /// Sets the base tempo ratio directly (`[0.0, 2.0]`), widening [`PitchRange`] as needed while
    /// preserving `bend_ratio`.
    pub fn set_tempo_ratio_preserve_bend(&mut self, ratio: f64) {
        if !ratio.is_finite() {
            return;
        }
        let clamped = ratio.clamp(0.0, 2.0);
        let delta = clamped - 1.0;
        let abs_delta = delta.abs();
        if abs_delta > self.range.max_fraction() {
            self.range = if abs_delta <= PitchRange::PlusMinus10.max_fraction() {
                PitchRange::PlusMinus10
            } else if abs_delta <= PitchRange::PlusMinus16.max_fraction() {
                PitchRange::PlusMinus16
            } else {
                PitchRange::Wide
            };
        }
        self.fader_normalized = (delta / self.range.max_fraction()).clamp(-1.0, 1.0);
    }

    /// Returns the base tempo ratio from pitch fader and range (excluding momentary pitch bend).
    #[must_use]
    pub fn base_tempo_ratio(&self) -> f64 {
        (1.0 + self.fader_normalized * self.range.max_fraction()).clamp(0.0, 2.0)
    }

    /// Returns the base musical tempo multiplier (`1.0` = original tempo, `1.10` = `+10%`, etc.)
    /// combining pitch fader and momentary pitch bend.
    #[must_use]
    pub fn tempo_ratio(&self) -> f64 {
        let base = 1.0 + self.fader_normalized * self.range.max_fraction();
        (base * (1.0 + self.bend_ratio)).clamp(0.0, 2.5)
    }

    /// Returns the track-frames-per-output-sample playback increment magnitude, accounting for
    /// sample-rate conversion (`track_sample_rate_hz / output_sample_rate_hz`).
    #[must_use]
    pub fn frame_step(&self, track_sample_rate_hz: u32, output_sample_rate_hz: u32) -> f64 {
        if track_sample_rate_hz == 0 || output_sample_rate_hz == 0 {
            return 0.0;
        }
        self.tempo_ratio() * (f64::from(track_sample_rate_hz) / f64::from(output_sample_rate_hz))
    }

    /// Returns the signed playback increment (`negative` during reverse playback).
    #[must_use]
    pub fn signed_frame_step(&self, track_sample_rate_hz: u32, output_sample_rate_hz: u32) -> f64 {
        let step = self.frame_step(track_sample_rate_hz, output_sample_rate_hz);
        if self.reverse { -step } else { step }
    }

    /// Computes effective `bpm_x100` given `original_bpm_x100`.
    #[must_use]
    pub fn effective_bpm_x100(&self, original_bpm_x100: u16) -> u16 {
        if original_bpm_x100 == 0 {
            return 0;
        }
        let scaled = (f64::from(original_bpm_x100) * self.tempo_ratio())
            .round()
            .clamp(0.0, f64::from(u16::MAX));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            scaled as u16
        }
    }
}

/// Evaluates a 4-point Catmull-Rom cubic Hermite interpolation polynomial for `t in [0, 1)`.
///
/// Exact at integer sample positions (`t == 0.0` returns `y1`).
#[inline]
#[must_use]
pub fn catmull_rom(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
    let a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let a2 = -0.5 * y0 + 0.5 * y2;
    let a3 = y1;
    ((a0 * t + a1) * t + a2) * t + a3
}

/// Fetches a sample from `samples` at signed index `idx`, optionally wrapping across an active
/// loop region `[loop_in, loop_out)` to prevent interpolation clicks at loop boundaries.
#[inline]
#[must_use]
pub fn fetch_sample_loop_aware(
    samples: &[f32],
    idx: isize,
    loop_bounds: Option<(usize, usize)>,
) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    if let Some((loop_in, loop_out)) = loop_bounds
        && loop_out > loop_in
        && loop_out <= samples.len()
    {
        let span = loop_out - loop_in;
        if let (Ok(in_i), Ok(span_i)) = (isize::try_from(loop_in), isize::try_from(span))
            && idx >= in_i - 2
            && idx <= in_i + span_i + 1
        {
            let rel = (idx - in_i).rem_euclid(span_i);
            if let Ok(rel_u) = usize::try_from(rel) {
                return samples[loop_in + rel_u];
            }
        }
    }

    if idx < 0 {
        return 0.0;
    }
    let Ok(u) = usize::try_from(idx) else {
        return 0.0;
    };
    samples.get(u).copied().unwrap_or(0.0)
}

/// Samples stereo planar PCM `(left, right)` at fractional frame position `pos` using 4-point
/// Catmull-Rom cubic Hermite interpolation with zero heap allocation.
#[inline]
#[must_use]
pub fn resample_stereo_cubic(
    left: &[f32],
    right: &[f32],
    pos: f64,
    loop_bounds: Option<(usize, usize)>,
) -> (f32, f32) {
    let frames = left.len().min(right.len());
    if frames == 0 || !pos.is_finite() || pos < 0.0 {
        return (0.0, 0.0);
    }

    let base_f = pos.floor();
    #[allow(clippy::cast_possible_truncation)]
    let base = base_f as isize;
    #[allow(clippy::cast_possible_truncation)]
    let frac = (pos - base_f) as f32;

    let l0 = fetch_sample_loop_aware(&left[..frames], base - 1, loop_bounds);
    let l1 = fetch_sample_loop_aware(&left[..frames], base, loop_bounds);
    let l2 = fetch_sample_loop_aware(&left[..frames], base + 1, loop_bounds);
    let l3 = fetch_sample_loop_aware(&left[..frames], base + 2, loop_bounds);

    let r0 = fetch_sample_loop_aware(&right[..frames], base - 1, loop_bounds);
    let r1 = fetch_sample_loop_aware(&right[..frames], base, loop_bounds);
    let r2 = fetch_sample_loop_aware(&right[..frames], base + 1, loop_bounds);
    let r3 = fetch_sample_loop_aware(&right[..frames], base + 2, loop_bounds);

    (
        catmull_rom(l0, l1, l2, l3, frac),
        catmull_rom(r0, r1, r2, r3, frac),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_sync_and_ranges_work() {
        let mut pitch = PitchState::default();
        assert!((pitch.tempo_ratio() - 1.0).abs() < 1e-12);
        assert_eq!(pitch.effective_bpm_x100(12_800), 12_800);

        pitch.set_fader_normalized(0.5);
        assert!((pitch.tempo_ratio() - 1.05).abs() < 1e-12);

        // Sync 120 BPM track to 138 BPM (+15%) -> widens range to +/-16%.
        pitch.sync_to_bpm(120.0, 138.0);
        assert_eq!(pitch.range, PitchRange::PlusMinus16);
        assert!((pitch.tempo_ratio() - 1.15).abs() < 1e-9);
        assert_eq!(pitch.effective_bpm_x100(12_000), 13_800);

        // Sync 100 BPM track to 130 BPM (+30%) -> widens range to Wide.
        pitch.sync_to_bpm(100.0, 130.0);
        assert_eq!(pitch.range, PitchRange::Wide);
        assert!((pitch.tempo_ratio() - 1.30).abs() < 1e-9);
    }

    #[test]
    fn catmull_rom_exact_at_integer_positions() {
        let left = vec![0.1_f32, 0.25, -0.5, 0.75, -0.2];
        let right = vec![-0.1_f32, 0.5, 0.25, -0.75, 0.4];
        for i in 0..left.len() {
            #[allow(clippy::cast_precision_loss)]
            let (l, r) = resample_stereo_cubic(&left, &right, i as f64, None);
            assert!((l - left[i]).abs() < 1e-6);
            assert!((r - right[i]).abs() < 1e-6);
        }
    }
}
