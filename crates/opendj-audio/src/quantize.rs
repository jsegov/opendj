//! Exact 44.1 kHz beatgrid Quantize snapping mirroring rekordbox `QuantizedCueBehavior`.
//!
//! Reference (`rekordbox_re_report.md` §4.2, `cues_notes.md` §1.3):
//! - Target timestamps in milliseconds are converted into internal 44.1 kHz beatgrid sample space
//!   via `floor(pos_ms * 44.1)` (preserving sub-millisecond `PQT2` beat anchors).
//! - Snapping evaluates four independent policy domains (`CueLoopCall`, `HotCue`, `BeatLoop`,
//!   `BeatJump`) with configurable rational beat units (`1/8`, `1/4`, `1/2`, `1` beat) and snap
//!   thresholds in beats (`0.5` default for Cue/Loop Call & Beat Jump; `0.03125` for Hot Cue &
//!   Beat Loop in precision mode, or `0.5` in simple mode).
//! - During reverse playback, the snap threshold is mirrored as `unit - threshold` (or
//!   `1.0 - threshold` if denominator is `0`).
//! - Snapped 44.1 kHz samples convert back to milliseconds via `snapped * (1.0 / 44.1)`.
//! - All routines operate strictly on borrowed `&[BeatEntry]` slices with **zero heap allocation**,
//!   making them safe to call directly from the real-time audio callback.

use opendj_core::{BeatEntry, LoopFraction};
use serde::{Deserialize, Serialize};

/// Internal beatgrid quantize sample rate in Hz (`44,100` Hz, `44.1` samples/ms).
pub const QUANTIZE_SAMPLE_RATE_HZ: f64 = 44_100.0;

/// Internal samples per millisecond (`44.1`).
pub const QUANTIZE_SAMPLES_PER_MS: f64 = 44.1;

/// Milliseconds per internal quantize sample (`1.0 / 44.1`).
pub const QUANTIZE_MS_PER_SAMPLE: f64 = 1.0 / 44.1;

/// Default quantize threshold for Cue/Loop Call and Beat Jump (`0.5` beats = nearest snap).
pub const DEFAULT_INPUT_QUANTIZE_THRESHOLD_BEATS: f64 = 0.5;

/// Default quantize threshold for Hot Cue and Beat Loop in rekordbox precision mode (`1/32` beat).
pub const DEFAULT_HOT_CUE_QUANTIZE_THRESHOLD_BEATS: f64 = 0.03125;

/// Independent quantize policy domains matching `rbxfrm::DjPlayerQuantizePolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QuantizeDomain {
    /// Setting / recalling Cue & Loop points (`InputQuantize`).
    CueLoopCall,
    /// Triggering / setting Hot Cues (`HotCueQuantize`).
    HotCue,
    /// Engaging Beat Loops (`LoopQuantize`).
    BeatLoop,
    /// Beat Jump / Reverse Jump (`ReverseQuantize`).
    BeatJump,
}

/// Standard rekordbox quantize grid resolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum QuantizeResolution {
    /// 1/8 beat (`LoopFraction::EIGHTH`).
    Eighth,
    /// 1/4 beat (`LoopFraction::QUARTER`).
    Quarter,
    /// 1/2 beat (`LoopFraction::HALF`).
    Half,
    /// 1 full beat (`LoopFraction::ONE`).
    #[default]
    OneBeat,
}

impl QuantizeResolution {
    /// Converts this resolution into its rational [`LoopFraction`].
    #[must_use]
    pub const fn to_fraction(self) -> LoopFraction {
        match self {
            Self::Eighth => LoopFraction::EIGHTH,
            Self::Quarter => LoopFraction::QUARTER,
            Self::Half => LoopFraction::HALF,
            Self::OneBeat => LoopFraction::ONE,
        }
    }

    /// Returns the resolution length in beats.
    #[must_use]
    pub fn beats(self) -> f64 {
        self.to_fraction().beats()
    }
}

/// Per-domain quantize toggle, rational beat unit, and snap threshold.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QuantizeDomainConfig {
    /// Whether quantize snapping is enabled for this domain.
    pub enabled: bool,
    /// Rational snap grid unit in beats (e.g. `1/8`, `1/4`, `1/2`, `1` beat).
    pub unit: LoopFraction,
    /// Forward snap threshold in beats within `[0.0, unit.beats()]`.
    ///
    /// When the offset from the previous grid line is `< threshold`, snapping selects the previous
    /// grid line; otherwise it selects the next grid line. During reverse playback, this threshold
    /// is mirrored to `unit.beats() - threshold`.
    pub threshold_beats: f64,
}

impl QuantizeDomainConfig {
    /// Creates a domain configuration with explicit unit and threshold.
    #[must_use]
    pub const fn new(enabled: bool, unit: LoopFraction, threshold_beats: f64) -> Self {
        Self {
            enabled,
            unit,
            threshold_beats,
        }
    }

    /// Creates a domain configuration using a [`QuantizeResolution`] and nearest-line (`unit / 2`)
    /// threshold.
    #[must_use]
    pub fn nearest(enabled: bool, resolution: QuantizeResolution) -> Self {
        let unit = resolution.to_fraction();
        Self {
            enabled,
            unit,
            threshold_beats: unit.beats() * 0.5,
        }
    }
}

/// Complete per-deck quantize policy covering master toggle and all four independent domains.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QuantizePolicy {
    /// Master per-deck quantize enable (`Player1..4_Quantize`).
    pub enabled: bool,
    /// When `true` (`DeckQuantizeMode == 0`), overrides per-domain thresholds with `unit / 2`
    /// (capped at `0.5` beats) for symmetric nearest-grid snapping.
    pub simple_mode: bool,
    /// Cue/Loop Call quantize settings (`InputQuantize`).
    pub cue_loop_call: QuantizeDomainConfig,
    /// Hot Cue quantize settings (`HotCueQuantize`).
    pub hot_cue: QuantizeDomainConfig,
    /// Beat Loop quantize settings (`LoopQuantize`).
    pub beat_loop: QuantizeDomainConfig,
    /// Beat Jump / Reverse quantize settings (`ReverseQuantize`).
    pub beat_jump: QuantizeDomainConfig,
}

impl Default for QuantizePolicy {
    fn default() -> Self {
        Self::rekordbox_default()
    }
}

impl QuantizePolicy {
    /// Returns the default rekordbox quantize policy (enabled, 1-beat unit, `0.5` beat threshold
    /// for Cue/Loop Call & Beat Jump, `0.03125` beat precision threshold for Hot Cue & Beat Loop).
    #[must_use]
    pub const fn rekordbox_default() -> Self {
        Self {
            enabled: true,
            simple_mode: false,
            cue_loop_call: QuantizeDomainConfig::new(
                true,
                LoopFraction::ONE,
                DEFAULT_INPUT_QUANTIZE_THRESHOLD_BEATS,
            ),
            hot_cue: QuantizeDomainConfig::new(
                true,
                LoopFraction::ONE,
                DEFAULT_HOT_CUE_QUANTIZE_THRESHOLD_BEATS,
            ),
            beat_loop: QuantizeDomainConfig::new(
                true,
                LoopFraction::ONE,
                DEFAULT_HOT_CUE_QUANTIZE_THRESHOLD_BEATS,
            ),
            beat_jump: QuantizeDomainConfig::new(
                true,
                LoopFraction::ONE,
                DEFAULT_INPUT_QUANTIZE_THRESHOLD_BEATS,
            ),
        }
    }

    /// Returns a symmetric nearest-grid quantize policy for the chosen [`QuantizeResolution`].
    #[must_use]
    pub fn simple(enabled: bool, resolution: QuantizeResolution) -> Self {
        let cfg = QuantizeDomainConfig::nearest(true, resolution);
        Self {
            enabled,
            simple_mode: true,
            cue_loop_call: cfg,
            hot_cue: cfg,
            beat_loop: cfg,
            beat_jump: cfg,
        }
    }

    /// Returns a reference to the configuration for `domain`.
    #[must_use]
    pub const fn domain_config(&self, domain: QuantizeDomain) -> &QuantizeDomainConfig {
        match domain {
            QuantizeDomain::CueLoopCall => &self.cue_loop_call,
            QuantizeDomain::HotCue => &self.hot_cue,
            QuantizeDomain::BeatLoop => &self.beat_loop,
            QuantizeDomain::BeatJump => &self.beat_jump,
        }
    }

    /// Returns a mutable reference to the configuration for `domain`.
    pub const fn domain_config_mut(&mut self, domain: QuantizeDomain) -> &mut QuantizeDomainConfig {
        match domain {
            QuantizeDomain::CueLoopCall => &mut self.cue_loop_call,
            QuantizeDomain::HotCue => &mut self.hot_cue,
            QuantizeDomain::BeatLoop => &mut self.beat_loop,
            QuantizeDomain::BeatJump => &mut self.beat_jump,
        }
    }

    /// Returns `true` if quantize snapping is active for `domain` given `track_disable_quantize`.
    #[must_use]
    pub const fn is_active(&self, domain: QuantizeDomain, track_disable_quantize: bool) -> bool {
        self.enabled && !track_disable_quantize && self.domain_config(domain).enabled
    }
}

/// Converts a beat entry's sub-millisecond timestamp into 44.1 kHz beatgrid sample coordinates.
#[must_use]
pub fn beat_entry_to_44k1_sample(entry: &BeatEntry) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let time_us = entry.timestamp_us() as f64;
    (time_us * (QUANTIZE_SAMPLE_RATE_HZ / 1_000_000.0)).floor()
}

/// Computes the duration of one beat in 44.1 kHz samples from a `bpm_x100` integer.
#[must_use]
fn beat_samples_44k1_from_bpm(bpm_x100: u16) -> f64 {
    let bpm = if bpm_x100 > 0 {
        f64::from(bpm_x100) / 100.0
    } else {
        120.0
    };
    (60.0 / bpm) * QUANTIZE_SAMPLE_RATE_HZ
}

/// Maps a 44.1 kHz sample coordinate to continuous beat index relative to `entries[0]`.
#[must_use]
pub fn sample_44k1_to_beat_coord(entries: &[BeatEntry], sample_44k1: f64) -> Option<f64> {
    if entries.is_empty() {
        return None;
    }

    let first_sample = beat_entry_to_44k1_sample(&entries[0]);
    if sample_44k1 < first_sample {
        let step = if entries.len() >= 2 {
            let s1 = beat_entry_to_44k1_sample(&entries[1]);
            if s1 > first_sample {
                s1 - first_sample
            } else {
                beat_samples_44k1_from_bpm(entries[0].bpm_x100)
            }
        } else {
            beat_samples_44k1_from_bpm(entries[0].bpm_x100)
        };
        return Some((sample_44k1 - first_sample) / step.max(1.0));
    }

    let last_idx = entries.len() - 1;
    let last_sample = beat_entry_to_44k1_sample(&entries[last_idx]);
    if sample_44k1 >= last_sample {
        let step = if entries.len() >= 2 {
            let prev = beat_entry_to_44k1_sample(&entries[last_idx - 1]);
            if last_sample > prev {
                last_sample - prev
            } else {
                beat_samples_44k1_from_bpm(entries[last_idx].bpm_x100)
            }
        } else {
            beat_samples_44k1_from_bpm(entries[last_idx].bpm_x100)
        };
        #[allow(clippy::cast_precision_loss)]
        let base = last_idx as f64;
        return Some(base + (sample_44k1 - last_sample) / step.max(1.0));
    }

    // Binary search for the first beat strictly after `sample_44k1`.
    let right_idx = entries.partition_point(|e| beat_entry_to_44k1_sample(e) <= sample_44k1);
    let left_idx = right_idx.saturating_sub(1);
    let s_left = beat_entry_to_44k1_sample(&entries[left_idx]);
    let s_right = beat_entry_to_44k1_sample(&entries[right_idx]);
    let span = (s_right - s_left).max(1.0);
    #[allow(clippy::cast_precision_loss)]
    let base = left_idx as f64;
    Some(base + ((sample_44k1 - s_left) / span).clamp(0.0, 1.0))
}

/// Maps a continuous beat index relative to `entries[0]` back into 44.1 kHz sample coordinates.
#[must_use]
pub fn beat_coord_to_sample_44k1(entries: &[BeatEntry], beat_coord: f64) -> Option<f64> {
    if entries.is_empty() || !beat_coord.is_finite() {
        return None;
    }

    let first_sample = beat_entry_to_44k1_sample(&entries[0]);
    if beat_coord <= 0.0 {
        let step = if entries.len() >= 2 {
            let s1 = beat_entry_to_44k1_sample(&entries[1]);
            if s1 > first_sample {
                s1 - first_sample
            } else {
                beat_samples_44k1_from_bpm(entries[0].bpm_x100)
            }
        } else {
            beat_samples_44k1_from_bpm(entries[0].bpm_x100)
        };
        return Some((first_sample + beat_coord * step).max(0.0));
    }

    let last_idx = entries.len() - 1;
    #[allow(clippy::cast_precision_loss)]
    let last_f = last_idx as f64;
    if beat_coord >= last_f {
        let last_sample = beat_entry_to_44k1_sample(&entries[last_idx]);
        let step = if entries.len() >= 2 {
            let prev = beat_entry_to_44k1_sample(&entries[last_idx - 1]);
            if last_sample > prev {
                last_sample - prev
            } else {
                beat_samples_44k1_from_bpm(entries[last_idx].bpm_x100)
            }
        } else {
            beat_samples_44k1_from_bpm(entries[last_idx].bpm_x100)
        };
        return Some((last_sample + (beat_coord - last_f) * step).max(0.0));
    }

    let idx_f = beat_coord.floor();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = (idx_f as usize).min(last_idx.saturating_sub(1));
    let frac = (beat_coord - idx_f).clamp(0.0, 1.0);
    let s0 = beat_entry_to_44k1_sample(&entries[idx]);
    let s1 = beat_entry_to_44k1_sample(&entries[idx + 1]);
    Some((s0 + frac * (s1 - s0)).max(0.0))
}

/// Snaps `pos_ms` to the beatgrid in internal 44.1 kHz sample space, matching rekordbox
/// `QuantizedCueBehavior::getQuantizedPosMs`.
///
/// Steps (verified against `rekordbox` `0x102461b14`):
/// 1. If quantize is disabled (master, per-domain, or `track_disable_quantize`) or `entries` is
///    empty, returns `pos_ms` unchanged.
/// 2. Computes unit length `u = num / den` (fallback `1.0` if `den == 0`) and effective threshold
///    (mirrored as `u - threshold` when `reverse == true`).
/// 3. Converts `pos_ms` to internal 44.1 kHz sample `floor(pos_ms * 44.1)`.
/// 4. Snaps to the nearest grid line according to `unit` and `threshold`, handling both constant
///    (`Normal`) and variable-tempo (`Dynamic`) beatgrids.
/// 5. Converts the snapped integer 44.1 kHz sample back to milliseconds via `sample * (1.0 / 44.1)`.
#[must_use]
pub fn quantize_pos_ms(
    pos_ms: f64,
    entries: &[BeatEntry],
    policy: &QuantizePolicy,
    domain: QuantizeDomain,
    reverse: bool,
    track_disable_quantize: bool,
) -> f64 {
    const EPS: f64 = 1e-9;

    if !pos_ms.is_finite()
        || pos_ms < 0.0
        || entries.is_empty()
        || !policy.is_active(domain, track_disable_quantize)
    {
        return pos_ms;
    }

    let cfg = policy.domain_config(domain);
    let unit_beats = if cfg.unit.denominator == 0 {
        1.0
    } else {
        let b = cfg.unit.beats();
        if b > 0.0 && b.is_finite() { b } else { 1.0 }
    };

    let base_threshold = if policy.simple_mode {
        (unit_beats * 0.5).min(DEFAULT_INPUT_QUANTIZE_THRESHOLD_BEATS)
    } else {
        cfg.threshold_beats.clamp(0.0, unit_beats)
    };

    // Exact rekordbox reverse-threshold mirroring: `unit - threshold` (or `1.0 - threshold`).
    let effective_threshold = if reverse {
        (unit_beats - base_threshold).clamp(0.0, unit_beats)
    } else {
        base_threshold
    };

    // Step 5 in rekordbox: convert pos_ms to 44.1 kHz sample space via floor(pos_ms * 44.1).
    let sample_44k1 = (pos_ms * QUANTIZE_SAMPLES_PER_MS).floor();

    let Some(beat_coord) = sample_44k1_to_beat_coord(entries, sample_44k1) else {
        return pos_ms;
    };

    let grid_index = (beat_coord / unit_beats).floor();
    let grid_prev = grid_index * unit_beats;
    let offset_beats = beat_coord - grid_prev;

    // Tiny epsilon protects exact-on-grid positions from floating-point rounding jitter.
    let snapped_beat = if offset_beats <= EPS
        || offset_beats + EPS < effective_threshold
        || (reverse && (offset_beats - effective_threshold).abs() <= EPS)
    {
        grid_prev
    } else {
        grid_prev + unit_beats
    };

    let Some(snapped_44k1) = beat_coord_to_sample_44k1(entries, snapped_beat) else {
        return pos_ms;
    };

    let snapped_sample = snapped_44k1.round().max(0.0);
    snapped_sample * QUANTIZE_MS_PER_SAMPLE
}

/// Deck context passed to [`quantize_frame`] to keep the real-time snapping signature concise.
#[derive(Debug, Clone, Copy)]
pub struct QuantizeFrameContext<'a> {
    /// Loaded track PCM sample rate in Hz.
    pub deck_sample_rate_hz: u32,
    /// Maximum valid PCM frame index (`duration_frames - 1`).
    pub max_frame: u64,
    /// Borrowed beatgrid entries slice.
    pub entries: &'a [BeatEntry],
    /// Per-deck quantize policy.
    pub policy: &'a QuantizePolicy,
    /// Whether deck reverse playback is currently active.
    pub reverse: bool,
    /// Per-track quantize override (`djmdContent.DisableQuantize`).
    pub track_disable_quantize: bool,
}

/// Snaps a deck PCM frame index (`frame` at `ctx.deck_sample_rate_hz`) using [`quantize_pos_ms`],
/// clamped to `0..=ctx.max_frame`.
#[must_use]
pub fn quantize_frame(frame: u64, domain: QuantizeDomain, ctx: QuantizeFrameContext<'_>) -> u64 {
    if ctx.deck_sample_rate_hz == 0
        || ctx.entries.is_empty()
        || !ctx.policy.is_active(domain, ctx.track_disable_quantize)
    {
        return frame.min(ctx.max_frame);
    }

    let sr = f64::from(ctx.deck_sample_rate_hz);
    #[allow(clippy::cast_precision_loss)]
    let pos_ms = (frame as f64) * 1_000.0 / sr;
    let snapped_ms = quantize_pos_ms(
        pos_ms,
        ctx.entries,
        ctx.policy,
        domain,
        ctx.reverse,
        ctx.track_disable_quantize,
    );
    let snapped_frames = (snapped_ms * sr / 1_000.0).round().max(0.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let snapped_u64 = snapped_frames as u64;
    snapped_u64.min(ctx.max_frame)
}

/// Advances a frame position by `delta_beats` (positive or negative) along the beatgrid
/// (falling back to constant `fallback_bpm_x100` when no beatgrid entries exist).
#[must_use]
pub fn offset_frame_by_beats(
    start_frame: u64,
    delta_beats: f64,
    deck_sample_rate_hz: u32,
    max_frame: u64,
    entries: &[BeatEntry],
    fallback_bpm_x100: u16,
) -> u64 {
    if deck_sample_rate_hz == 0 || !delta_beats.is_finite() {
        return start_frame.min(max_frame);
    }

    let sr = f64::from(deck_sample_rate_hz);
    if entries.is_empty() {
        let bpm = if fallback_bpm_x100 > 0 {
            f64::from(fallback_bpm_x100) / 100.0
        } else {
            120.0
        };
        let frames_per_beat = (60.0 / bpm) * sr;
        #[allow(clippy::cast_precision_loss)]
        let target = (start_frame as f64 + delta_beats * frames_per_beat)
            .round()
            .max(0.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        return (target as u64).min(max_frame);
    }

    #[allow(clippy::cast_precision_loss)]
    let start_44k1 = (start_frame as f64) * (QUANTIZE_SAMPLE_RATE_HZ / sr);
    let Some(start_beat) = sample_44k1_to_beat_coord(entries, start_44k1) else {
        return start_frame.min(max_frame);
    };
    let target_beat = start_beat + delta_beats;
    let Some(target_44k1) = beat_coord_to_sample_44k1(entries, target_beat) else {
        return start_frame.min(max_frame);
    };

    let target_deck_frames = (target_44k1 * (sr / QUANTIZE_SAMPLE_RATE_HZ))
        .round()
        .max(0.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let target_u64 = target_deck_frames as u64;
    target_u64.min(max_frame)
}

/// Returns the instantaneous BPM (`bpm_x100`) at `frame` from the beatgrid, or `fallback_bpm_x100`.
#[must_use]
pub fn instantaneous_bpm_x100(
    frame: u64,
    deck_sample_rate_hz: u32,
    entries: &[BeatEntry],
    fallback_bpm_x100: u16,
) -> u16 {
    if entries.is_empty() || deck_sample_rate_hz == 0 {
        return fallback_bpm_x100;
    }
    let time_us = frame
        .saturating_mul(1_000_000)
        .checked_div(u64::from(deck_sample_rate_hz))
        .unwrap_or(0);
    let idx = entries.partition_point(|e| e.timestamp_us() <= time_us);
    let entry_idx = idx.saturating_sub(1).min(entries.len() - 1);
    let bpm = entries[entry_idx].bpm_x100;
    if bpm > 0 { bpm } else { fallback_bpm_x100 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_const_grid(bpm_x100: u16, first_ms: u32, count: usize) -> Vec<BeatEntry> {
        let bpm = f64::from(bpm_x100) / 100.0;
        let beat_us = (60_000_000.0 / bpm).round();
        let mut entries = Vec::with_capacity(count);
        for i in 0..count {
            #[allow(clippy::cast_precision_loss)]
            let ts_f = f64::from(first_ms) * 1_000.0 + (i as f64) * beat_us;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let ts_us = ts_f.round() as u64;
            let beat_num = u16::try_from((i % 4) + 1).unwrap_or(1);
            if let Ok(entry) = BeatEntry::from_timestamp_us(beat_num, bpm_x100, ts_us) {
                entries.push(entry);
            }
        }
        entries
    }

    #[test]
    fn quantize_snaps_44k1_forward_and_reverse_mirror() {
        // 120 BPM => 500 ms per beat (22,050 samples @ 44.1 kHz).
        let grid = make_const_grid(12_000, 0, 16);
        let policy = QuantizePolicy::rekordbox_default();

        // CueLoopCall threshold = 0.5 beat (250 ms):
        // 200 ms -> snaps back to 0 ms; 300 ms -> snaps forward to 500 ms.
        let q_back = quantize_pos_ms(
            200.0,
            &grid,
            &policy,
            QuantizeDomain::CueLoopCall,
            false,
            false,
        );
        let q_fwd = quantize_pos_ms(
            300.0,
            &grid,
            &policy,
            QuantizeDomain::CueLoopCall,
            false,
            false,
        );
        assert!(q_back.abs() < 0.05);
        assert!((q_fwd - 500.0).abs() < 0.05);

        // HotCue threshold = 0.03125 beat = 15.625 ms:
        // Forward at 10 ms (< 15.625 ms) -> snaps to 0 ms.
        // Forward at 40 ms (>= 15.625 ms) -> snaps to 500 ms.
        let hc_early = quantize_pos_ms(10.0, &grid, &policy, QuantizeDomain::HotCue, false, false);
        let hc_after = quantize_pos_ms(40.0, &grid, &policy, QuantizeDomain::HotCue, false, false);
        assert!(hc_early.abs() < 0.05);
        assert!((hc_after - 500.0).abs() < 0.05);

        // Reverse mirrors threshold to 1.0 - 0.03125 = 0.96875 beat (484.375 ms):
        // At 450 ms (< 484.375 ms) -> snaps to 0 ms (upcoming in reverse).
        // At 492 ms (> 484.375 ms) -> snaps to 500 ms (just passed in reverse).
        let rev_upcoming =
            quantize_pos_ms(450.0, &grid, &policy, QuantizeDomain::HotCue, true, false);
        let rev_passed =
            quantize_pos_ms(492.0, &grid, &policy, QuantizeDomain::HotCue, true, false);
        assert!(rev_upcoming.abs() < 0.05);
        assert!((rev_passed - 500.0).abs() < 0.05);
    }

    #[test]
    fn quantize_respects_domain_and_track_toggles() {
        let grid = make_const_grid(12_000, 0, 8);
        let mut policy = QuantizePolicy::rekordbox_default();
        policy.hot_cue.enabled = false;

        // HotCue disabled -> returns original pos_ms unchanged.
        let unquantized =
            quantize_pos_ms(123.4, &grid, &policy, QuantizeDomain::HotCue, false, false);
        assert!((unquantized - 123.4).abs() < 1e-9);

        // Track-level disable_quantize -> returns original pos_ms unchanged even for enabled domain.
        let track_disabled = quantize_pos_ms(
            123.4,
            &grid,
            &policy,
            QuantizeDomain::CueLoopCall,
            false,
            true,
        );
        assert!((track_disabled - 123.4).abs() < 1e-9);
    }
}
