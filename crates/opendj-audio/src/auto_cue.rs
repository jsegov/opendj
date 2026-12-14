//! Auto Cue detection matching rekordbox `AutoCueBehavior` (`1/150s` frame alignment).
//!
//! Reference (`rekordbox_re_report.md` §4.2, `cues_notes.md` §1.4):
//! - Linear amplitude threshold: `10^(dB / 20)` (`-36 dB` .. `-78 dB`).
//! - Frame alignment step: `step = floor(sample_rate_hz / 150.0)` samples (294 @ 44.1 kHz,
//!   320 @ 48 kHz), matching the 150 fps detailed waveform (`PWV3`/`PWV5`/`PWV7`) frame grid.
//! - Scans stereo PCM forward from frame 0, computes per-frame peak `max(|L|, |R|)`, and rounds
//!   the first crossing **down** to an integer multiple of `step`: `(frame / step) * step`.
//! - Also supports `FirstBeat` mode (aligning the first beatgrid marker down to the `1/150s` grid).

use opendj_core::{BeatGrid, DETAILED_WAVEFORM_FPS};
use serde::{Deserialize, Serialize};

/// Auto Cue level preset or mode applied on deck track load.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AutoCueMode {
    /// Auto Cue disabled — cues at frame `0`.
    Off,
    /// Threshold in dBFS (rekordbox presets: `-36`, `-42`, `-48`, `-54`, `-60`, `-66`, `-72`, `-78` dB).
    ThresholdDb(f32),
    /// Aligns to the track's first beatgrid marker (falling back to `-60 dB` if no beatgrid exists).
    FirstBeat,
}

impl Default for AutoCueMode {
    fn default() -> Self {
        Self::DB_60
    }
}

impl AutoCueMode {
    /// `-36 dB` Auto Cue threshold preset.
    pub const DB_36: Self = Self::ThresholdDb(-36.0);
    /// `-42 dB` Auto Cue threshold preset.
    pub const DB_42: Self = Self::ThresholdDb(-42.0);
    /// `-48 dB` Auto Cue threshold preset.
    pub const DB_48: Self = Self::ThresholdDb(-48.0);
    /// `-54 dB` Auto Cue threshold preset.
    pub const DB_54: Self = Self::ThresholdDb(-54.0);
    /// `-60 dB` Auto Cue threshold preset (default).
    pub const DB_60: Self = Self::ThresholdDb(-60.0);
    /// `-66 dB` Auto Cue threshold preset.
    pub const DB_66: Self = Self::ThresholdDb(-66.0);
    /// `-72 dB` Auto Cue threshold preset.
    pub const DB_72: Self = Self::ThresholdDb(-72.0);
    /// `-78 dB` Auto Cue threshold preset.
    pub const DB_78: Self = Self::ThresholdDb(-78.0);
}

/// Converts a threshold in dBFS to a linear peak amplitude `10^(dB / 20)`.
#[must_use]
pub fn db_to_linear_threshold(db: f32) -> f32 {
    if !db.is_finite() {
        return 0.0;
    }
    10.0_f32.powf(db * 0.05)
}

/// Computes the `1/150s` alignment step in PCM frames (`int(sample_rate_hz / 150.0)`, min `1`).
///
/// Equals `294` samples at `44,100` Hz and `320` samples at `48,000` Hz.
#[must_use]
pub fn auto_cue_step_frames(sample_rate_hz: u32) -> usize {
    if sample_rate_hz == 0 {
        return 1;
    }
    let step = (f64::from(sample_rate_hz) / f64::from(DETAILED_WAVEFORM_FPS)).floor();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let step_usize = step as usize;
    step_usize.max(1)
}

/// Rounds `frame` down to the nearest `1/150s` boundary for `sample_rate_hz`.
#[must_use]
pub fn align_down_to_150fps(frame: usize, sample_rate_hz: u32) -> usize {
    let step = auto_cue_step_frames(sample_rate_hz);
    (frame / step) * step
}

/// Scans decoded stereo PCM (`left`, `right`) for the Auto Cue frame index aligned down to `1/150s`.
#[must_use]
pub fn compute_auto_cue_frame(
    left: &[f32],
    right: &[f32],
    sample_rate_hz: u32,
    beat_grid: Option<&BeatGrid>,
    mode: AutoCueMode,
) -> usize {
    let frames = left.len().min(right.len());
    if frames == 0 || sample_rate_hz == 0 {
        return 0;
    }

    match mode {
        AutoCueMode::Off => 0,
        AutoCueMode::FirstBeat => {
            if let Some(first) = beat_grid.and_then(BeatGrid::first_beat) {
                #[allow(clippy::cast_precision_loss)]
                let raw_frame =
                    (first.timestamp_us() as f64) * f64::from(sample_rate_hz) / 1_000_000.0;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let clamped = (raw_frame.round().max(0.0) as usize).min(frames.saturating_sub(1));
                align_down_to_150fps(clamped, sample_rate_hz)
            } else {
                scan_threshold_aligned(left, right, frames, sample_rate_hz, -60.0)
            }
        }
        AutoCueMode::ThresholdDb(db) => {
            scan_threshold_aligned(left, right, frames, sample_rate_hz, db)
        }
    }
}

fn scan_threshold_aligned(
    left: &[f32],
    right: &[f32],
    frames: usize,
    sample_rate_hz: u32,
    db: f32,
) -> usize {
    let threshold = db_to_linear_threshold(db);
    for i in 0..frames {
        let peak = left[i].abs().max(right[i].abs());
        if peak >= threshold {
            return align_down_to_150fps(i, sample_rate_hz);
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_sizes_match_rekordbox_150fps() {
        assert_eq!(auto_cue_step_frames(44_100), 294);
        assert_eq!(auto_cue_step_frames(48_000), 320);
        assert_eq!(auto_cue_step_frames(96_000), 640);
        assert_eq!(auto_cue_step_frames(0), 1);
    }

    #[test]
    fn threshold_conversion_and_alignment() {
        assert!((db_to_linear_threshold(-60.0) - 0.001).abs() < 1e-6);
        assert!((db_to_linear_threshold(-36.0) - 0.015_848_932).abs() < 1e-6);

        let mut left = vec![0.0_f32; 2_000];
        let right = vec![0.0_f32; 2_000];
        left[1_000] = 0.02; // Above -36 dB (~0.01585), index 1000 -> floor(1000/294)*294 = 882.
        assert_eq!(
            compute_auto_cue_frame(&left, &right, 44_100, None, AutoCueMode::DB_36),
            882
        );
        assert_eq!(
            compute_auto_cue_frame(&left, &right, 44_100, None, AutoCueMode::Off),
            0
        );
    }
}
