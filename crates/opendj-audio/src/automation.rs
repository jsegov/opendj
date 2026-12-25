//! Beat/frame-quantized real-time automation engine, phase-synced `bpm_glide` micro-PLL,
//! 32-slot atomic undo stack, 2 inline RT named bookmarks, manual Take Over preemption,
//! and control-thread trigger resolution.
//!
//! Real-time invariants:
//! - 100% safe Rust (`unsafe_code = "deny"`).
//! - Fixed-capacity inline `Copy` arrays (`MAX_ACTIVE_RAMPS = 32`, `MAX_SCHEDULED_ACTIONS = 32`,
//!   `UNDO_STACK_CAPACITY = 32`, `NAMED_BOOKMARK_SLOTS = 2`) — strictly zero heap allocations
//!   and zero deallocations on the audio thread.
//! - `VOICE_DUCK_GROUP_ID` (`u32::MAX`) is exempt from `Esc` cancel (`preserve_monitor_duck`),
//!   `Cmd+Z` undo snapshots, and telemetry `active_automation_group` reporting.

use opendj_core::LoopFraction;
pub use opendj_core::{
    AutomationGroupId, DeckAutomationParam, EqBand, RampCurve, VOICE_DUCK_GROUP_ID,
};
use serde::{Deserialize, Serialize};

pub use crate::mixer::EQ_RAMP_FLOOR_DB;
use crate::mixer::{CrossfaderCurve, FULL_KILL_DB_THRESHOLD, MAX_EQ_BOOST_DB, MasterMixer};
use crate::pitch::PitchState;
use crate::quantize::{beat_position_at_frame, offset_frame_by_beats};
use crate::telemetry::DeckTelemetry;
use crate::transport::{DeckId, DeckState, DeckTrackData, LoopRegion, us_to_frame};

/// Maximum concurrent active or armed automation ramps held inline on the RT thread.
pub const MAX_ACTIVE_RAMPS: usize = 32;

/// Maximum concurrent armed discrete transport/mixer actions held inline on the RT thread.
pub const MAX_SCHEDULED_ACTIONS: usize = 32;

/// Sub-block frame quantum (`32` frames ≈ `0.725 ms` @ 44.1 kHz) for automation evaluation and
/// phase-synced `bpm_glide` micro-PLL tracking.
pub const AUTOMATION_SUB_BLOCK_FRAMES: usize = 32;

/// Inline RT undo ring-buffer capacity (`32` snapshots, ~15.4 KiB inline `Copy`, zero-alloc).
pub const UNDO_STACK_CAPACITY: usize = 32;

/// Number of inline RT named bookmark slots (`0` = pre-audition entry state, `1` = auxiliary).
pub const NAMED_BOOKMARK_SLOTS: usize = 2;

/// Default minimum lookahead lead time in milliseconds used by [`resolve_trigger_frame`].
pub const DEFAULT_TRIGGER_MIN_LEAD_MS: f64 = 30.0;

/// Late-arrival grace window (`250 ms`) for newly armed `AtDeckFrame` triggers that arrived just
/// after IPC/buffer jitter crossed the exact frame.
const LATE_GRACE_WINDOW_SEC: f64 = 0.250;

/// Proportional micro-PLL gain (beats error -> bend ratio) during phase-locked `bpm_glide`.
const MICRO_PLL_GAIN: f64 = 0.08;

/// Maximum clickless micro-PLL momentary bend (`±0.5%`).
const MICRO_PLL_MAX_BEND: f64 = 0.005;

/// Minimum allowed `DeckPitchRatio` target for `bpm_glide` automation (`-50%`).
const MIN_AUTOMATED_PITCH_RATIO: f32 = 0.5;

/// Maximum allowed `DeckPitchRatio` target for `bpm_glide` automation (`+100%`).
const MAX_AUTOMATED_PITCH_RATIO: f32 = 2.0;

/// Scheduling condition determining when an armed ramp or discrete action fires.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum TriggerWhen {
    /// Fire immediately on the next sub-block tick.
    Immediate,
    /// Fire on the next beat boundary of `clock_deck`.
    NextBeat {
        /// Deck providing the beat clock.
        clock_deck: DeckId,
    },
    /// Fire on the next bar downbeat (`beat_num == 1`) of `clock_deck`.
    NextDownbeat {
        /// Deck providing the beat clock.
        clock_deck: DeckId,
    },
    /// Fire after `beats` beats from the current position of `clock_deck`.
    AfterBeats {
        /// Deck providing the beat clock.
        clock_deck: DeckId,
        /// Beat offset (`>= 0.0`).
        beats: f64,
    },
    /// Fire when `deck` reaches or crosses exact PCM `frame`.
    AtDeckFrame {
        /// Target clock deck.
        deck: DeckId,
        /// Exact zero-based PCM frame index.
        frame: u64,
    },
    /// Fire when the engine's monotonic rendered output frame clock reaches `output_frame`.
    AtOutputFrame {
        /// Target monotonic output frame count.
        output_frame: u64,
    },
}

/// Duration specification for an automated parameter ramp.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RampDuration {
    /// Jump immediately to the target value on trigger.
    Instant,
    /// Wall-clock milliseconds measured in engine output frames.
    Millis(f32),
    /// Musical beats tracked live against `clock_deck`'s playhead and instantaneous tempo.
    Beats {
        /// Deck providing the beat clock.
        clock_deck: DeckId,
        /// Ramp span in beats (`>= 0.0`).
        beats: f64,
    },
    /// Exact number of PCM frames advanced on `clock_deck`.
    DeckFrames {
        /// Deck providing the frame clock.
        clock_deck: DeckId,
        /// Ramp span in track PCM frames.
        frames: u64,
    },
}

/// Flat `Copy` target identifier for every continuous mixer or transport parameter that can be
/// automated by the RT engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AutomatableParam {
    /// Per-deck Low isolator EQ gain in perceptual dB (`[-60.0..=+6.0]`; `<= -48.0` -> `0.0`).
    DeckEqLowDb(DeckId),
    /// Per-deck Mid isolator EQ gain in perceptual dB (`[-60.0..=+6.0]`; `<= -48.0` -> `0.0`).
    DeckEqMidDb(DeckId),
    /// Per-deck High isolator EQ gain in perceptual dB (`[-60.0..=+6.0]`; `<= -48.0` -> `0.0`).
    DeckEqHighDb(DeckId),
    /// Per-deck resonant bipolar ZDF-SVF filter position (`[-1.0..=+1.0]`).
    DeckFilter(DeckId),
    /// Per-deck channel volume fader (`[0.0..=1.0]`).
    DeckFader(DeckId),
    /// Per-deck input trim in dB (`[-24.0..=+12.0]`).
    DeckTrimDb(DeckId),
    /// Per-deck playback tempo ratio (`[0.5..=2.0]`) for `bpm_glide` (auto-widens `PitchRange`).
    DeckPitchRatio(DeckId),
    /// Master crossfader position (`[-1.0..=+1.0]`).
    Crossfader,
    /// Master output gain in dB (`[-60.0..=+6.0]`).
    MasterGainDb,
    /// Master monitor ducking attenuation in dB (`[-60.0..=0.0]`, Phase 3 PTT ducking).
    MasterMonitorDuckDb,
}

impl AutomatableParam {
    /// Builds a per-deck [`AutomatableParam`] from a shared [`DeckAutomationParam`].
    #[must_use]
    pub const fn from_deck_param(deck: DeckId, param: DeckAutomationParam) -> Self {
        match param {
            DeckAutomationParam::EqLow => Self::DeckEqLowDb(deck),
            DeckAutomationParam::EqMid => Self::DeckEqMidDb(deck),
            DeckAutomationParam::EqHigh => Self::DeckEqHighDb(deck),
            DeckAutomationParam::Filter => Self::DeckFilter(deck),
            DeckAutomationParam::Fader => Self::DeckFader(deck),
            DeckAutomationParam::TrimDb => Self::DeckTrimDb(deck),
            DeckAutomationParam::PitchRatio => Self::DeckPitchRatio(deck),
        }
    }

    /// Builds a per-deck EQ [`AutomatableParam`] for `band`.
    #[must_use]
    pub const fn eq_band(deck: DeckId, band: EqBand) -> Self {
        match band {
            EqBand::Low => Self::DeckEqLowDb(deck),
            EqBand::Mid => Self::DeckEqMidDb(deck),
            EqBand::High => Self::DeckEqHighDb(deck),
        }
    }

    /// Returns the targeted [`DeckId`], or `None` for master parameters.
    #[must_use]
    pub const fn deck(self) -> Option<DeckId> {
        match self {
            Self::DeckEqLowDb(d)
            | Self::DeckEqMidDb(d)
            | Self::DeckEqHighDb(d)
            | Self::DeckFilter(d)
            | Self::DeckFader(d)
            | Self::DeckTrimDb(d)
            | Self::DeckPitchRatio(d) => Some(d),
            Self::Crossfader | Self::MasterGainDb | Self::MasterMonitorDuckDb => None,
        }
    }

    /// Returns the shared [`DeckAutomationParam`] if this is a per-deck parameter.
    #[must_use]
    pub const fn deck_param(self) -> Option<DeckAutomationParam> {
        match self {
            Self::DeckEqLowDb(_) => Some(DeckAutomationParam::EqLow),
            Self::DeckEqMidDb(_) => Some(DeckAutomationParam::EqMid),
            Self::DeckEqHighDb(_) => Some(DeckAutomationParam::EqHigh),
            Self::DeckFilter(_) => Some(DeckAutomationParam::Filter),
            Self::DeckFader(_) => Some(DeckAutomationParam::Fader),
            Self::DeckTrimDb(_) => Some(DeckAutomationParam::TrimDb),
            Self::DeckPitchRatio(_) => Some(DeckAutomationParam::PitchRatio),
            Self::Crossfader | Self::MasterGainDb | Self::MasterMonitorDuckDb => None,
        }
    }

    /// Returns the `ODJT` V2 per-deck `automated_param_mask` bit (`0` for master params).
    #[must_use]
    pub const fn telemetry_mask_bit(self) -> u32 {
        match self.deck_param() {
            Some(dp) => dp.telemetry_mask_bit(),
            None => 0,
        }
    }

    /// Returns the isolator [`EqBand`] if this targets a deck EQ band.
    #[must_use]
    pub const fn as_eq_band(self) -> Option<(DeckId, EqBand)> {
        match self {
            Self::DeckEqLowDb(d) => Some((d, EqBand::Low)),
            Self::DeckEqMidDb(d) => Some((d, EqBand::Mid)),
            Self::DeckEqHighDb(d) => Some((d, EqBand::High)),
            _ => None,
        }
    }
}

/// Discrete transport, loop, cue, EQ kill, Key Lock, or phase-sync action scheduled on the RT thread.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ScheduledAction {
    /// Start or resume playback on `deck`.
    Play {
        /// Target deck.
        deck: DeckId,
    },
    /// Pause playback on `deck`.
    Pause {
        /// Target deck.
        deck: DeckId,
    },
    /// Seek `deck` to exact PCM `frame`.
    SeekFrame {
        /// Target deck.
        deck: DeckId,
        /// Exact zero-based PCM frame index.
        frame: u64,
    },
    /// Exit the currently active loop on `deck`.
    ExitLoop {
        /// Target deck.
        deck: DeckId,
    },
    /// Engage a rational Beat Loop (`1/16`..`32` beats) on `deck`.
    TriggerBeatLoop {
        /// Target deck.
        deck: DeckId,
        /// Rational beat length.
        fraction: LoopFraction,
    },
    /// Engage an explicit sample-accurate loop region `[in_frame, out_frame)` on `deck`.
    EngageLoopRegion {
        /// Target deck.
        deck: DeckId,
        /// Loop start frame (inclusive).
        in_frame: u64,
        /// Loop end frame (exclusive).
        out_frame: u64,
        /// Optional rational beat fraction metadata.
        fraction: Option<LoopFraction>,
    },
    /// Halve the currently active loop length on `deck`.
    HalveLoop {
        /// Target deck.
        deck: DeckId,
    },
    /// Double the currently active loop length on `deck`.
    DoubleLoop {
        /// Target deck.
        deck: DeckId,
    },
    /// Set all three isolator EQ kill switches atomically on `deck`.
    SetEqKills {
        /// Target deck.
        deck: DeckId,
        /// Kill Low band.
        low_kill: bool,
        /// Kill Mid band.
        mid_kill: bool,
        /// Kill High band.
        high_kill: bool,
    },
    /// Trigger Hot Cue pad `slot` (`0..=15`) on `deck`.
    TriggerHotCue {
        /// Target deck.
        deck: DeckId,
        /// Pad slot index (`0..=15`).
        slot: u8,
    },
    /// Enable or disable Key Lock (Master Tempo) on `deck`.
    SetKeyLock {
        /// Target deck.
        deck: DeckId,
        /// Desired Key Lock state.
        enabled: bool,
    },
    /// Align `follower` beat/downbeat phase and tempo to `leader`, optionally locking continuous
    /// 32-sample micro-PLL sync across `bpm_glide`.
    SyncPhaseAndBpm {
        /// Follower deck adjusted to match `leader`.
        follower: DeckId,
        /// Reference leader deck.
        leader: DeckId,
        /// `true` aligns 4-beat bar/downbeat phase (`[-2, +2)` beats); `false` aligns beat phase (`[-0.5, +0.5)`).
        align_downbeat: bool,
        /// `true` latches continuous sub-block BPM + micro-PLL phase tracking.
        lock_sync: bool,
    },
    /// Disengage continuous sync tracking on `deck`.
    UnsyncDeck {
        /// Target deck.
        deck: DeckId,
    },
}

impl ScheduledAction {
    /// Returns the primary target [`DeckId`] affected by this action.
    #[must_use]
    pub const fn target_deck(self) -> DeckId {
        match self {
            Self::Play { deck }
            | Self::Pause { deck }
            | Self::SeekFrame { deck, .. }
            | Self::ExitLoop { deck }
            | Self::TriggerBeatLoop { deck, .. }
            | Self::EngageLoopRegion { deck, .. }
            | Self::HalveLoop { deck }
            | Self::DoubleLoop { deck }
            | Self::SetEqKills { deck, .. }
            | Self::TriggerHotCue { deck, .. }
            | Self::SetKeyLock { deck, .. }
            | Self::UnsyncDeck { deck } => deck,
            Self::SyncPhaseAndBpm { follower, .. } => follower,
        }
    }
}

/// Active continuous beat/bar phase-sync link from a follower deck to a leader deck.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncLink {
    /// Leader deck whose live BPM and beatgrid phase are tracked.
    pub leader: DeckId,
    /// Whether 4-beat downbeat alignment is locked (vs single-beat phase).
    pub align_downbeat: bool,
}

/// Complete inline `Copy` transport and mixer snapshot for a single deck.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeckTransportAndMixerSnapshot {
    /// Integer playhead sample frame at snapshot time.
    pub sample_pos: u64,
    /// Currently engaged loop region, if any.
    pub active_loop: Option<LoopRegion>,
    /// Most recent remembered loop region for Reloop.
    pub last_loop: Option<LoopRegion>,
    /// Full pitch fader, range, bend, Key Lock, and reverse state.
    pub pitch: PitchState,
    /// Continuous sync link, if locked to the opposite deck.
    pub sync_leader: Option<SyncLink>,
    /// Input trim in dB.
    pub trim_db: f32,
    /// Low isolator gain in dB.
    pub eq_low_db: f32,
    /// Mid isolator gain in dB.
    pub eq_mid_db: f32,
    /// High isolator gain in dB.
    pub eq_high_db: f32,
    /// Bipolar ZDF-SVF filter position (`[-1.0, +1.0]`).
    pub filter_position: f32,
    /// Bipolar ZDF-SVF resonance `Q` (`[0.5, 4.0]`).
    pub filter_resonance_q: f32,
    /// Channel volume fader (`[0.0, 1.0]`).
    pub fader: f32,
    /// Whether deck playback was running.
    pub playing: bool,
    /// Whether `AutoGain` was enabled.
    pub auto_gain_enabled: bool,
    /// Low EQ kill switch.
    pub eq_low_kill: bool,
    /// Mid EQ kill switch.
    pub eq_mid_kill: bool,
    /// High EQ kill switch.
    pub eq_high_kill: bool,
}

/// Complete inline `Copy` dual-deck + master snapshot for atomic RT undo and named bookmarks.
///
/// Intentionally omits `master_monitor_duck_db` so `Cmd+Z` undo and Audition exits never disrupt
/// active PTT voice monitor ducking.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransportAndMixerSnapshot {
    /// Deck A state.
    pub deck_a: DeckTransportAndMixerSnapshot,
    /// Deck B state.
    pub deck_b: DeckTransportAndMixerSnapshot,
    /// Master crossfader position (`[-1.0, +1.0]`).
    pub crossfader: f32,
    /// Master crossfader curve preset.
    pub crossfader_curve: CrossfaderCurve,
    /// Master output gain in dB.
    pub master_gain_db: f32,
}

/// Playhead policy when restoring a [`TransportAndMixerSnapshot`] via Undo or Named Bookmark.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UndoPlayheadMode {
    /// Keep decks playing forward uninterrupted while restoring mixer, pitch, loops, and sync.
    KeepRunningPlayhead,
    /// Restore exact saved `sample_pos` frame indices on both decks alongside mixer and transport.
    RestoreExactFrames,
}

/// Control-thread trigger resolution output shared identically between RT `AtDeckFrame` commands
/// and 120 fps WebGL2 ghost-curve overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedSchedule {
    /// Exact resolved zero-based PCM frame on the clock deck.
    pub trigger_frame: u64,
    /// Frame lead distance from current playhead to `trigger_frame` (loop-wrap aware).
    pub duration_frames: u64,
    /// Zero-based beatgrid index corresponding to `trigger_frame`, if a beatgrid exists.
    pub beat_index: Option<u32>,
}

/// Resolves a symbolic [`TriggerWhen`] (`NextBeat`, `NextDownbeat`, `AfterBeats`, etc.) into an
/// exact `AtDeckFrame` coordinate on the control thread so the RT engine and WebGL2 ghost curves
/// share **0-sample drift**.
///
/// `min_lead_ms` defaults to [`DEFAULT_TRIGGER_MIN_LEAD_MS`] (`30.0 ms`) when negative or
/// non-finite.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn resolve_trigger_frame(
    deck_telemetry: &DeckTelemetry,
    track: &DeckTrackData,
    when: TriggerWhen,
    min_lead_ms: f64,
) -> ResolvedSchedule {
    let track_sr = track.sample_rate_hz().max(1);
    let total_frames = track.duration_frames();
    let max_frame = total_frames.saturating_sub(1);
    if total_frames == 0 {
        return ResolvedSchedule {
            trigger_frame: 0,
            duration_frames: 0,
            beat_index: None,
        };
    }

    let lead_ms = if min_lead_ms.is_finite() && min_lead_ms >= 0.0 {
        min_lead_ms
    } else {
        DEFAULT_TRIGGER_MIN_LEAD_MS
    };
    let rate = if deck_telemetry.playback_rate.is_finite() && deck_telemetry.playback_rate > 0.0 {
        deck_telemetry.playback_rate
    } else {
        1.0
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lead_frames = ((lead_ms / 1_000.0) * f64::from(track_sr) * rate).ceil() as u64;

    let loop_bounds = if deck_telemetry.loop_active {
        match (
            deck_telemetry.active_loop_in_ms,
            deck_telemetry.active_loop_out_ms,
        ) {
            (Some(in_ms), Some(out_ms)) if out_ms > in_ms => {
                let lin = us_to_frame(u64::from(in_ms) * 1_000, track_sr).min(max_frame);
                let lout = us_to_frame(u64::from(out_ms) * 1_000, track_sr).min(total_frames);
                (lout > lin).then_some((lin, lout))
            }
            _ => None,
        }
    } else {
        None
    };

    let now_pos = deck_telemetry.sample_pos.min(max_frame);
    let raw_effective = now_pos.saturating_add(lead_frames);
    let effective_now = if let Some((lin, lout)) = loop_bounds
        && now_pos >= lin
        && now_pos < lout
        && raw_effective >= lout
    {
        lin + (raw_effective - lin) % (lout - lin)
    } else {
        raw_effective.min(max_frame)
    };

    let entries = track.beat_entries();
    let (trigger_frame, exact_beat_idx) = match when {
        TriggerWhen::Immediate | TriggerWhen::AtOutputFrame { .. } => (effective_now, None),
        TriggerWhen::AtDeckFrame { frame, .. } => (frame.min(max_frame), None),
        TriggerWhen::NextBeat { .. } => find_next_beat_or_downbeat_frame(
            effective_now,
            track_sr,
            max_frame,
            entries,
            track.original_bpm_x100,
            loop_bounds,
            false,
        ),
        TriggerWhen::NextDownbeat { .. } => find_next_beat_or_downbeat_frame(
            effective_now,
            track_sr,
            max_frame,
            entries,
            track.original_bpm_x100,
            loop_bounds,
            true,
        ),
        TriggerWhen::AfterBeats { beats, .. } => {
            let delta = if beats.is_finite() {
                beats.max(0.0)
            } else {
                0.0
            };
            let target = offset_frame_by_beats(
                effective_now,
                delta,
                track_sr,
                max_frame,
                entries,
                track.original_bpm_x100,
            );
            let wrapped = if let Some((lin, lout)) = loop_bounds
                && effective_now >= lin
                && effective_now < lout
                && target >= lout
            {
                lin + (target - lin) % (lout - lin)
            } else {
                target
            };
            (wrapped, None)
        }
    };

    let beat_index = exact_beat_idx.or_else(|| {
        #[allow(clippy::cast_precision_loss)]
        let info = beat_position_at_frame(trigger_frame as f64, track_sr, entries);
        if info.beat_phase > 0.999 {
            info.beat_index.map(|i| i.saturating_add(1))
        } else {
            info.beat_index
        }
    });

    let duration_frames = if trigger_frame >= now_pos {
        trigger_frame - now_pos
    } else if let Some((lin, lout)) = loop_bounds
        && now_pos >= lin
        && now_pos < lout
        && trigger_frame >= lin
        && trigger_frame < lout
    {
        (lout - now_pos).saturating_add(trigger_frame - lin)
    } else {
        0
    };

    ResolvedSchedule {
        trigger_frame,
        duration_frames,
        beat_index,
    }
}

/// Resolves a [`RampDuration`] into an approximate deck-frame count on the control thread
/// (useful for plotting ghost curves alongside [`resolve_trigger_frame`]).
#[must_use]
pub fn resolve_ramp_duration_frames(
    track: &DeckTrackData,
    start_frame: u64,
    duration: RampDuration,
    playback_rate: f64,
) -> u64 {
    let track_sr = track.sample_rate_hz().max(1);
    let max_frame = track.duration_frames().saturating_sub(1);
    let rate = if playback_rate.is_finite() && playback_rate > 0.0 {
        playback_rate
    } else {
        1.0
    };
    match duration {
        RampDuration::Instant => 0,
        RampDuration::Millis(ms) => {
            if !ms.is_finite() || ms <= 0.0 {
                return 0;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                ((f64::from(ms) / 1_000.0) * f64::from(track_sr) * rate).round() as u64
            }
        }
        RampDuration::Beats { beats, .. } => {
            if !beats.is_finite() || beats <= 0.0 {
                return 0;
            }
            let end = offset_frame_by_beats(
                start_frame,
                beats,
                track_sr,
                u64::MAX / 2,
                track.beat_entries(),
                track.original_bpm_x100,
            );
            end.saturating_sub(start_frame.min(max_frame))
        }
        RampDuration::DeckFrames { frames, .. } => frames,
    }
}

fn find_next_beat_or_downbeat_frame(
    effective_now: u64,
    track_sr: u32,
    max_frame: u64,
    entries: &[opendj_core::BeatEntry],
    fallback_bpm_x100: u16,
    loop_bounds: Option<(u64, u64)>,
    downbeat_only: bool,
) -> (u64, Option<u32>) {
    if !entries.is_empty() {
        let search_end = loop_bounds.map_or(u64::MAX, |(_, lout)| lout);
        let start_idx =
            entries.partition_point(|e| us_to_frame(e.timestamp_us(), track_sr) < effective_now);
        for (i, entry) in entries.iter().enumerate().skip(start_idx) {
            let f = us_to_frame(entry.timestamp_us(), track_sr);
            if f >= search_end {
                break;
            }
            if !downbeat_only || entry.is_downbeat() {
                return (f.min(max_frame), u32::try_from(i).ok());
            }
        }

        // Loop wrap: scan from loop_in up to search_end for the earliest matching beat/downbeat.
        if let Some((lin, lout)) = loop_bounds {
            let loop_start_idx =
                entries.partition_point(|e| us_to_frame(e.timestamp_us(), track_sr) < lin);
            for (i, entry) in entries.iter().enumerate().skip(loop_start_idx) {
                let f = us_to_frame(entry.timestamp_us(), track_sr);
                if f >= lout {
                    break;
                }
                if !downbeat_only || entry.is_downbeat() {
                    return (f.min(max_frame), u32::try_from(i).ok());
                }
            }
            return (lin.min(max_frame), None);
        }
    }

    // Fallback extrapolation when beatgrid is absent or past the final annotated beat.
    let bpm = if fallback_bpm_x100 > 0 {
        f64::from(fallback_bpm_x100) / 100.0
    } else {
        120.0
    };
    let beat_frames = (60.0 / bpm) * f64::from(track_sr);
    let step_frames = if downbeat_only {
        beat_frames * 4.0
    } else {
        beat_frames
    };
    if step_frames <= 1.0 {
        return (effective_now.min(max_frame), None);
    }
    #[allow(clippy::cast_precision_loss)]
    let next_idx = ((effective_now as f64) / step_frames).ceil().max(0.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut target = (next_idx * step_frames).round() as u64;
    if let Some((lin, lout)) = loop_bounds
        && target >= lout
    {
        target = lin;
    }
    (target.min(max_frame), None)
}

#[derive(Debug, Clone, Copy)]
enum ArmedTrigger {
    Immediate,
    DeckFrame {
        deck: DeckId,
        target_frame: u64,
        just_armed: bool,
    },
    OutputFrame {
        target_output_frame: u64,
    },
}

#[derive(Debug, Clone, Copy)]
enum RampState {
    Armed(ArmedTrigger),
    Running {
        start_value: f32,
        effective_target: f32,
        elapsed: f64,
        total: f64,
    },
}

#[derive(Debug, Clone, Copy)]
struct RampSlot {
    group_id: AutomationGroupId,
    param: AutomatableParam,
    explicit_start: Option<f32>,
    target_value: f32,
    duration: RampDuration,
    curve: RampCurve,
    state: RampState,
}

#[derive(Debug, Clone, Copy)]
struct ActionSlot {
    group_id: AutomationGroupId,
    action: ScheduledAction,
    trigger: ArmedTrigger,
}

#[derive(Debug, Clone, Copy)]
struct UndoEntry {
    #[allow(dead_code)]
    group_id: AutomationGroupId,
    snapshot: TransportAndMixerSnapshot,
}

/// Per-deck automation telemetry summary computed in `O(MAX_ACTIVE_RAMPS + MAX_SCHEDULED_ACTIONS)`
/// with zero heap allocation.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DeckAutomationTelemetry {
    pub automated_param_mask: u32,
    pub pending_action_count: u8,
    pub active_automation_group: AutomationGroupId,
    pub next_scheduled_frame: Option<u64>,
}

/// Global automation telemetry summary for `ODJT` V2 header packing.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GlobalAutomationTelemetry {
    pub active_automation_group: AutomationGroupId,
    pub active_ramp_count: u8,
    pub pending_action_count: u8,
    pub crossfader_automated: bool,
    pub master_gain_automated: bool,
    pub monitor_duck_active: bool,
    pub undo_available: bool,
    pub automation_sequence: u32,
    pub deck_a: DeckAutomationTelemetry,
    pub deck_b: DeckAutomationTelemetry,
}

/// Real-time zero-allocation beat/frame-quantized automation engine, 32-slot undo ring, and
/// 2-slot named bookmark store.
#[derive(Debug)]
pub(crate) struct AutomationEngine {
    ramps: [Option<RampSlot>; MAX_ACTIVE_RAMPS],
    actions: [Option<ActionSlot>; MAX_SCHEDULED_ACTIONS],
    undo_ring: [Option<UndoEntry>; UNDO_STACK_CAPACITY],
    undo_next_write: usize,
    undo_len: usize,
    bookmarks: [Option<TransportAndMixerSnapshot>; NAMED_BOOKMARK_SLOTS],
    automation_sequence: u32,
    output_sample_rate_hz: u32,
}

impl AutomationEngine {
    #[must_use]
    pub const fn new(output_sample_rate_hz: u32) -> Self {
        Self {
            ramps: [None; MAX_ACTIVE_RAMPS],
            actions: [None; MAX_SCHEDULED_ACTIONS],
            undo_ring: [None; UNDO_STACK_CAPACITY],
            undo_next_write: 0,
            undo_len: 0,
            bookmarks: [None; NAMED_BOOKMARK_SLOTS],
            automation_sequence: 0,
            output_sample_rate_hz,
        }
    }

    /// Captures a complete inline `Copy` snapshot of both decks and master mixer (excluding
    /// `master_monitor_duck_db`).
    #[must_use]
    pub fn capture_snapshot(
        decks: &[DeckState; 2],
        mixer: &MasterMixer,
    ) -> TransportAndMixerSnapshot {
        TransportAndMixerSnapshot {
            deck_a: decks[0].snapshot_transport_and_mixer(),
            deck_b: decks[1].snapshot_transport_and_mixer(),
            crossfader: mixer.crossfader,
            crossfader_curve: mixer.crossfader_curve,
            master_gain_db: mixer.master_gain_db,
        }
    }

    /// Begins an automation group, optionally pushing an atomic undo snapshot onto the 32-slot
    /// inline ring buffer (`VOICE_DUCK_GROUP_ID` never pushes undo entries).
    pub fn begin_group(
        &mut self,
        group_id: AutomationGroupId,
        save_undo_snapshot: bool,
        decks: &[DeckState; 2],
        mixer: &MasterMixer,
    ) {
        if save_undo_snapshot && group_id != VOICE_DUCK_GROUP_ID {
            let snapshot = Self::capture_snapshot(decks, mixer);
            self.undo_ring[self.undo_next_write] = Some(UndoEntry { group_id, snapshot });
            self.undo_next_write = (self.undo_next_write + 1) % UNDO_STACK_CAPACITY;
            self.undo_len = (self.undo_len + 1).min(UNDO_STACK_CAPACITY);
        }
    }

    /// Saves a named RT bookmark in `slot` (`0..NAMED_BOOKMARK_SLOTS`).
    pub fn save_bookmark(&mut self, slot: u8, decks: &[DeckState; 2], mixer: &MasterMixer) {
        let idx = usize::from(slot);
        if idx < NAMED_BOOKMARK_SLOTS {
            self.bookmarks[idx] = Some(Self::capture_snapshot(decks, mixer));
        }
    }

    /// Restores a previously saved named RT bookmark from `slot`.
    pub fn restore_bookmark(
        &mut self,
        slot: u8,
        cancel_all_automation: bool,
        playhead_mode: UndoPlayheadMode,
        decks: &mut [DeckState; 2],
        mixer: &mut MasterMixer,
    ) {
        let idx = usize::from(slot);
        if let Some(snapshot) = self.bookmarks.get(idx).copied().flatten() {
            self.restore_snapshot(
                &snapshot,
                cancel_all_automation,
                playhead_mode,
                decks,
                mixer,
            );
        }
    }

    /// Pops and restores the most recent undo snapshot from the 32-slot inline ring buffer,
    /// cancelling non-voice-duck automation while preserving active PTT monitor ducking.
    pub fn undo_last_group(
        &mut self,
        playhead_mode: UndoPlayheadMode,
        decks: &mut [DeckState; 2],
        mixer: &mut MasterMixer,
    ) {
        if self.undo_len == 0 {
            return;
        }
        let pop_idx = (self.undo_next_write + UNDO_STACK_CAPACITY - 1) % UNDO_STACK_CAPACITY;
        self.undo_next_write = pop_idx;
        self.undo_len -= 1;
        if let Some(entry) = self.undo_ring[pop_idx].take() {
            self.restore_snapshot(&entry.snapshot, true, playhead_mode, decks, mixer);
        }
    }

    /// Restores an explicit [`TransportAndMixerSnapshot`] atomically on the RT thread.
    pub fn restore_snapshot(
        &mut self,
        snapshot: &TransportAndMixerSnapshot,
        cancel_all_automation: bool,
        playhead_mode: UndoPlayheadMode,
        decks: &mut [DeckState; 2],
        mixer: &mut MasterMixer,
    ) {
        if cancel_all_automation {
            self.cancel_group_inner(None, true);
        }
        let restore_playhead = matches!(playhead_mode, UndoPlayheadMode::RestoreExactFrames);
        decks[0].restore_transport_and_mixer(&snapshot.deck_a, restore_playhead);
        decks[1].restore_transport_and_mixer(&snapshot.deck_b, restore_playhead);
        mixer.set_crossfader(snapshot.crossfader);
        mixer.crossfader_curve = snapshot.crossfader_curve;
        mixer.set_master_gain_db(snapshot.master_gain_db);
        self.bump_sequence();
    }

    /// Schedules a new continuous parameter ramp into the inline `MAX_ACTIVE_RAMPS` table.
    #[allow(clippy::too_many_arguments)]
    pub fn schedule_ramp(
        &mut self,
        group_id: AutomationGroupId,
        param: AutomatableParam,
        start_value: Option<f32>,
        target_value: f32,
        when: TriggerWhen,
        duration: RampDuration,
        curve: RampCurve,
        decks: &[DeckState; 2],
    ) {
        if !target_value.is_finite() {
            return;
        }
        let trigger = Self::resolve_armed_trigger(when, decks);
        let slot_val = RampSlot {
            group_id,
            param,
            explicit_start: start_value.filter(|v| v.is_finite()),
            target_value,
            duration,
            curve,
            state: RampState::Armed(trigger),
        };
        for slot in &mut self.ramps {
            if slot.is_none() {
                *slot = Some(slot_val);
                return;
            }
        }
    }

    /// Schedules a new discrete transport/mixer action into the inline `MAX_SCHEDULED_ACTIONS` table.
    pub fn schedule_action(
        &mut self,
        group_id: AutomationGroupId,
        action: ScheduledAction,
        when: TriggerWhen,
        decks: &[DeckState; 2],
    ) {
        let trigger = Self::resolve_armed_trigger(when, decks);
        let slot_val = ActionSlot {
            group_id,
            action,
            trigger,
        };
        for slot in &mut self.actions {
            if slot.is_none() {
                *slot = Some(slot_val);
                return;
            }
        }
    }

    /// Cancels all ramps and actions matching `group_id` (or all groups if `None`), preserving
    /// `VOICE_DUCK_GROUP_ID` and `MasterMonitorDuckDb` when `preserve_monitor_duck` is `true`.
    pub fn cancel_group(
        &mut self,
        group_id: Option<AutomationGroupId>,
        preserve_monitor_duck: bool,
    ) {
        if self.cancel_group_inner(group_id, preserve_monitor_duck) {
            self.bump_sequence();
        }
    }

    fn cancel_group_inner(
        &mut self,
        group_id: Option<AutomationGroupId>,
        preserve_monitor_duck: bool,
    ) -> bool {
        let mut removed_any = false;
        for slot in &mut self.ramps {
            if let Some(r) = *slot {
                if preserve_monitor_duck
                    && (r.group_id == VOICE_DUCK_GROUP_ID
                        || r.param == AutomatableParam::MasterMonitorDuckDb)
                {
                    continue;
                }
                if group_id.is_none() || group_id == Some(r.group_id) {
                    *slot = None;
                    removed_any = true;
                }
            }
        }
        for slot in &mut self.actions {
            if let Some(a) = *slot {
                if preserve_monitor_duck && a.group_id == VOICE_DUCK_GROUP_ID {
                    continue;
                }
                if group_id.is_none() || group_id == Some(a.group_id) {
                    *slot = None;
                    removed_any = true;
                }
            }
        }
        removed_any
    }

    /// Manual slider Take Over: cancels every running and armed ramp targeting `param` without
    /// touching any other parameter's automation.
    pub fn cancel_param(&mut self, param: AutomatableParam) {
        let mut removed_any = false;
        for slot in &mut self.ramps {
            if let Some(r) = *slot
                && r.param == param
            {
                *slot = None;
                removed_any = true;
            }
        }
        if removed_any {
            self.bump_sequence();
        }
    }

    /// Evaluates armed triggers, running ramps (pre-render), and continuous micro-PLL sync at the
    /// start of a 32-frame sub-block.
    pub fn pre_sub_block(
        &mut self,
        prev_deck_pos: [u64; 2],
        output_frames_now: u64,
        decks: &mut [DeckState; 2],
        mixer: &mut MasterMixer,
    ) {
        self.evaluate_armed_actions(prev_deck_pos, output_frames_now, decks);
        self.trigger_armed_ramps(prev_deck_pos, output_frames_now, decks, mixer);
        self.apply_running_ramps(decks, mixer);
        Self::update_micro_pll_sync(decks);
    }

    /// Advances running ramp clocks and checks newly crossed `AtDeckFrame` triggers after
    /// rendering `sub_frames` frames.
    pub fn post_sub_block(
        &mut self,
        prev_deck_pos: [u64; 2],
        sub_frames: usize,
        deck_advanced: [f64; 2],
        output_frames_now: u64,
        decks: &mut [DeckState; 2],
        mixer: &mut MasterMixer,
    ) {
        // Advance elapsed time of all currently running ramps and finalize completed ones.
        let mut completed_any = false;
        for slot in &mut self.ramps {
            let Some(mut ramp) = *slot else {
                continue;
            };
            let RampState::Running {
                start_value,
                effective_target,
                mut elapsed,
                total,
            } = ramp.state
            else {
                continue;
            };

            let delta = match ramp.duration {
                RampDuration::Instant => total,
                RampDuration::Millis(_) => {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        sub_frames as f64
                    }
                }
                RampDuration::DeckFrames { clock_deck, .. } => deck_advanced[clock_deck.index()],
                RampDuration::Beats { clock_deck, .. } => {
                    let cd = &decks[clock_deck.index()];
                    let sr = cd.track_sample_rate_hz();
                    let bpm = cd.original_bpm_f64();
                    if sr > 0 && bpm > 0.0 {
                        (deck_advanced[clock_deck.index()] / f64::from(sr)) * (bpm / 60.0)
                    } else {
                        0.0
                    }
                }
            };
            elapsed += delta.max(0.0);

            if total <= 0.0 || elapsed >= total {
                Self::apply_param_final(ramp.param, ramp.target_value, decks, mixer);
                *slot = None;
                completed_any = true;
            } else {
                ramp.state = RampState::Running {
                    start_value,
                    effective_target,
                    elapsed,
                    total,
                };
                *slot = Some(ramp);
            }
        }
        if completed_any {
            self.bump_sequence();
        }

        // Check if rendering this sub-block crossed any armed triggers so they fire on exact
        // sub-block boundaries without waiting an extra sub-block.
        self.evaluate_armed_actions(prev_deck_pos, output_frames_now, decks);
        self.trigger_armed_ramps(prev_deck_pos, output_frames_now, decks, mixer);
        self.apply_running_ramps(decks, mixer);
        Self::update_micro_pll_sync(decks);
    }

    /// Executes `SyncPhaseAndBpm` (used both by immediate `EngineCommand::SyncDeckPhase` and
    /// quantized `ScheduledAction::SyncPhaseAndBpm`).
    pub fn execute_sync_phase_and_bpm(
        follower: DeckId,
        leader: DeckId,
        align_downbeat: bool,
        lock_sync: bool,
        decks: &mut [DeckState; 2],
    ) {
        if follower == leader {
            return;
        }
        let l_idx = leader.index();
        let f_idx = follower.index();

        let leader_orig_bpm = decks[l_idx].original_bpm_f64();
        let leader_eff_bpm = leader_orig_bpm * decks[l_idx].pitch.tempo_ratio();
        let follower_orig_bpm = decks[f_idx].original_bpm_f64();
        if leader_eff_bpm <= 0.0 || follower_orig_bpm <= 0.0 {
            return;
        }

        // Match BPM with full f64 beatgrid tempo precision.
        decks[f_idx]
            .pitch
            .sync_to_bpm(follower_orig_bpm, leader_eff_bpm);

        // Compute beat or 4-beat downbeat phase error and align follower playhead cleanly.
        let leader_info = decks[l_idx].beat_position();
        let follower_info = decks[f_idx].beat_position();
        if leader_info.beat_coord.is_some() && follower_info.beat_coord.is_some() {
            let err_beats = if align_downbeat {
                let l_bar = f64::from(leader_info.beat_in_bar.saturating_sub(1))
                    + f64::from(leader_info.beat_phase);
                let f_bar = f64::from(follower_info.beat_in_bar.saturating_sub(1))
                    + f64::from(follower_info.beat_phase);
                wrap_signed(l_bar - f_bar, 4.0)
            } else {
                wrap_signed(
                    f64::from(leader_info.beat_phase) - f64::from(follower_info.beat_phase),
                    1.0,
                )
            };
            if err_beats.abs() > 1e-6 {
                decks[f_idx].shift_playhead_by_beats_f64(err_beats);
            }
        }

        decks[f_idx].sync_leader = lock_sync.then_some(SyncLink {
            leader,
            align_downbeat,
        });
        // Prevent cyclic leader <-> follower links.
        if decks[l_idx]
            .sync_leader
            .is_some_and(|link| link.leader == follower)
        {
            decks[l_idx].sync_leader = None;
        }
    }

    /// Builds a lock-free telemetry summary of active ramps, pending actions, undo availability,
    /// per-deck parameter masks, and earliest armed `AtDeckFrame`s.
    #[allow(clippy::too_many_lines)]
    #[must_use]
    pub fn telemetry_summary(&self, mixer: &MasterMixer) -> GlobalAutomationTelemetry {
        let mut out = GlobalAutomationTelemetry {
            undo_available: self.undo_len > 0,
            automation_sequence: self.automation_sequence,
            monitor_duck_active: mixer.master_monitor_duck_db < -0.01,
            ..GlobalAutomationTelemetry::default()
        };

        let mut global_running_group: AutomationGroupId = 0;
        let mut global_armed_group: AutomationGroupId = 0;
        let mut deck_running_group = [0_u32; 2];
        let mut deck_armed_group = [0_u32; 2];
        let mut deck_pending = [0_u8; 2];
        let mut deck_next_frame: [Option<u64>; 2] = [None, None];
        let mut deck_masks = [0_u32; 2];

        for ramp in self.ramps.iter().flatten() {
            let is_voice_duck = ramp.group_id == VOICE_DUCK_GROUP_ID;
            if ramp.param == AutomatableParam::MasterMonitorDuckDb
                && (ramp.target_value < -0.01 || matches!(ramp.state, RampState::Running { .. }))
            {
                out.monitor_duck_active = true;
            }

            if !is_voice_duck {
                out.active_ramp_count = out.active_ramp_count.saturating_add(1);
                match ramp.state {
                    RampState::Running { .. } => {
                        if ramp.group_id != 0 {
                            global_running_group = ramp.group_id;
                        }
                    }
                    RampState::Armed(trigger) => {
                        if ramp.group_id != 0 {
                            global_armed_group = ramp.group_id;
                        }
                        if let ArmedTrigger::DeckFrame {
                            deck, target_frame, ..
                        } = trigger
                        {
                            let di = deck.index();
                            deck_next_frame[di] = Some(
                                deck_next_frame[di]
                                    .map_or(target_frame, |cur| cur.min(target_frame)),
                            );
                        }
                    }
                }
            }

            match ramp.param {
                AutomatableParam::Crossfader => out.crossfader_automated = true,
                AutomatableParam::MasterGainDb => out.master_gain_automated = true,
                AutomatableParam::MasterMonitorDuckDb => {}
                other => {
                    if let Some(deck) = other.deck() {
                        let di = deck.index();
                        deck_masks[di] |= other.telemetry_mask_bit();
                        if !is_voice_duck {
                            match ramp.state {
                                RampState::Running { .. } => {
                                    if ramp.group_id != 0 {
                                        deck_running_group[di] = ramp.group_id;
                                    }
                                }
                                RampState::Armed(_) => {
                                    deck_pending[di] = deck_pending[di].saturating_add(1).min(64);
                                    if ramp.group_id != 0 {
                                        deck_armed_group[di] = ramp.group_id;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        for action in self.actions.iter().flatten() {
            let is_voice_duck = action.group_id == VOICE_DUCK_GROUP_ID;
            if !is_voice_duck {
                out.pending_action_count = out.pending_action_count.saturating_add(1);
                if action.group_id != 0 {
                    global_armed_group = action.group_id;
                }
                let target_idx = action.action.target_deck().index();
                deck_pending[target_idx] = deck_pending[target_idx].saturating_add(1).min(64);
                if action.group_id != 0 {
                    deck_armed_group[target_idx] = action.group_id;
                }
            }
            if let ArmedTrigger::DeckFrame {
                deck, target_frame, ..
            } = action.trigger
            {
                let di = deck.index();
                deck_next_frame[di] =
                    Some(deck_next_frame[di].map_or(target_frame, |cur| cur.min(target_frame)));
            }
        }

        out.active_automation_group = if global_running_group != 0 {
            global_running_group
        } else {
            global_armed_group
        };
        out.deck_a = DeckAutomationTelemetry {
            automated_param_mask: deck_masks[0],
            pending_action_count: deck_pending[0],
            active_automation_group: if deck_running_group[0] != 0 {
                deck_running_group[0]
            } else {
                deck_armed_group[0]
            },
            next_scheduled_frame: deck_next_frame[0],
        };
        out.deck_b = DeckAutomationTelemetry {
            automated_param_mask: deck_masks[1],
            pending_action_count: deck_pending[1],
            active_automation_group: if deck_running_group[1] != 0 {
                deck_running_group[1]
            } else {
                deck_armed_group[1]
            },
            next_scheduled_frame: deck_next_frame[1],
        };

        out
    }

    fn bump_sequence(&mut self) {
        self.automation_sequence = self.automation_sequence.wrapping_add(1);
    }

    fn resolve_armed_trigger(when: TriggerWhen, decks: &[DeckState; 2]) -> ArmedTrigger {
        match when {
            TriggerWhen::Immediate => ArmedTrigger::Immediate,
            TriggerWhen::AtOutputFrame { output_frame } => ArmedTrigger::OutputFrame {
                target_output_frame: output_frame,
            },
            TriggerWhen::AtDeckFrame { deck, frame } => ArmedTrigger::DeckFrame {
                deck,
                target_frame: frame,
                just_armed: true,
            },
            TriggerWhen::NextBeat { clock_deck } => {
                let d = &decks[clock_deck.index()];
                let Some(track) = d.track() else {
                    return ArmedTrigger::Immediate;
                };
                let sr = track.sample_rate_hz().max(1);
                let max_frame = track.duration_frames().saturating_sub(1);
                let loop_bounds = d.active_loop().map(|r| (r.in_frame, r.out_frame));
                let now = d.sample_pos().saturating_add(1);
                let (frame, _) = find_next_beat_or_downbeat_frame(
                    now,
                    sr,
                    max_frame,
                    track.beat_entries(),
                    track.original_bpm_x100,
                    loop_bounds,
                    false,
                );
                ArmedTrigger::DeckFrame {
                    deck: clock_deck,
                    target_frame: frame,
                    just_armed: false,
                }
            }
            TriggerWhen::NextDownbeat { clock_deck } => {
                let d = &decks[clock_deck.index()];
                let Some(track) = d.track() else {
                    return ArmedTrigger::Immediate;
                };
                let sr = track.sample_rate_hz().max(1);
                let max_frame = track.duration_frames().saturating_sub(1);
                let loop_bounds = d.active_loop().map(|r| (r.in_frame, r.out_frame));
                let now = d.sample_pos().saturating_add(1);
                let (frame, _) = find_next_beat_or_downbeat_frame(
                    now,
                    sr,
                    max_frame,
                    track.beat_entries(),
                    track.original_bpm_x100,
                    loop_bounds,
                    true,
                );
                ArmedTrigger::DeckFrame {
                    deck: clock_deck,
                    target_frame: frame,
                    just_armed: false,
                }
            }
            TriggerWhen::AfterBeats { clock_deck, beats } => {
                let d = &decks[clock_deck.index()];
                let Some(track) = d.track() else {
                    return ArmedTrigger::Immediate;
                };
                if !beats.is_finite() || beats <= 0.0 {
                    return ArmedTrigger::Immediate;
                }
                let sr = track.sample_rate_hz().max(1);
                let max_frame = track.duration_frames().saturating_sub(1);
                let raw = offset_frame_by_beats(
                    d.sample_pos(),
                    beats,
                    sr,
                    max_frame,
                    track.beat_entries(),
                    track.original_bpm_x100,
                );
                let frame = if let Some(region) = d.active_loop()
                    && d.sample_pos() >= region.in_frame
                    && d.sample_pos() < region.out_frame
                    && raw >= region.out_frame
                {
                    let span = region.len_frames().max(1);
                    region.in_frame + (raw - region.in_frame) % span
                } else {
                    raw
                };
                ArmedTrigger::DeckFrame {
                    deck: clock_deck,
                    target_frame: frame,
                    just_armed: false,
                }
            }
        }
    }

    fn trigger_should_fire(
        trigger: &mut ArmedTrigger,
        prev_deck_pos: [u64; 2],
        output_frames_now: u64,
        decks: &[DeckState; 2],
    ) -> bool {
        match trigger {
            ArmedTrigger::Immediate => true,
            ArmedTrigger::OutputFrame {
                target_output_frame,
            } => output_frames_now >= *target_output_frame,
            ArmedTrigger::DeckFrame {
                deck,
                target_frame,
                just_armed,
            } => {
                let di = deck.index();
                let d = &decks[di];
                let prev = prev_deck_pos[di];
                let curr = d.sample_pos();
                let target = *target_frame;

                if curr == target {
                    *just_armed = false;
                    return true;
                }

                // 250 ms late-grace window for freshly armed AtDeckFrame commands.
                if *just_armed {
                    *just_armed = false;
                    let sr = d.track_sample_rate_hz();
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let grace = (f64::from(sr) * LATE_GRACE_WINDOW_SEC).round() as u64;
                    let loop_too_short = d
                        .active_loop()
                        .is_some_and(|r| r.len_frames() <= grace.saturating_mul(2));
                    if !loop_too_short
                        && d.is_playing()
                        && !d.pitch.reverse
                        && curr > target
                        && curr.saturating_sub(target) <= grace
                    {
                        return true;
                    }
                }

                if !d.pitch.reverse {
                    if curr >= prev {
                        prev < target && target <= curr
                    } else if let Some(region) = d.active_loop() {
                        // Forward loop wrap (`out -> in`).
                        (target > prev && target <= region.out_frame)
                            || (target >= region.in_frame && target <= curr)
                    } else {
                        false
                    }
                } else if curr <= prev {
                    prev > target && target >= curr
                } else if let Some(region) = d.active_loop() {
                    // Reverse loop wrap (`in -> out`).
                    (target < prev && target >= region.in_frame)
                        || (target <= region.out_frame && target >= curr)
                } else {
                    false
                }
            }
        }
    }

    fn evaluate_armed_actions(
        &mut self,
        prev_deck_pos: [u64; 2],
        output_frames_now: u64,
        decks: &mut [DeckState; 2],
    ) {
        let mut fired_any = false;
        for slot_ref in &mut self.actions {
            let Some(mut slot) = *slot_ref else {
                continue;
            };
            if Self::trigger_should_fire(&mut slot.trigger, prev_deck_pos, output_frames_now, decks)
            {
                *slot_ref = None;
                Self::execute_action(slot.action, decks);
                fired_any = true;
            } else {
                *slot_ref = Some(slot);
            }
        }
        if fired_any {
            self.bump_sequence();
        }
    }

    fn execute_action(action: ScheduledAction, decks: &mut [DeckState; 2]) {
        match action {
            ScheduledAction::Play { deck } => decks[deck.index()].play(),
            ScheduledAction::Pause { deck } => decks[deck.index()].pause(),
            ScheduledAction::SeekFrame { deck, frame } => decks[deck.index()].seek_frame(frame),
            ScheduledAction::ExitLoop { deck } => decks[deck.index()].exit_loop(),
            ScheduledAction::TriggerBeatLoop { deck, fraction } => {
                decks[deck.index()].trigger_beat_loop(fraction);
            }
            ScheduledAction::EngageLoopRegion {
                deck,
                in_frame,
                out_frame,
                fraction,
            } => {
                decks[deck.index()].engage_loop_region(in_frame, out_frame, fraction);
            }
            ScheduledAction::HalveLoop { deck } => decks[deck.index()].halve_loop(),
            ScheduledAction::DoubleLoop { deck } => decks[deck.index()].double_loop(),
            ScheduledAction::SetEqKills {
                deck,
                low_kill,
                mid_kill,
                high_kill,
            } => {
                decks[deck.index()]
                    .strip
                    .isolator
                    .set_kills(low_kill, mid_kill, high_kill);
            }
            ScheduledAction::TriggerHotCue { deck, slot } => {
                decks[deck.index()].trigger_hot_cue(slot);
            }
            ScheduledAction::SetKeyLock { deck, enabled } => {
                decks[deck.index()].set_key_lock(enabled);
            }
            ScheduledAction::SyncPhaseAndBpm {
                follower,
                leader,
                align_downbeat,
                lock_sync,
            } => {
                Self::execute_sync_phase_and_bpm(
                    follower,
                    leader,
                    align_downbeat,
                    lock_sync,
                    decks,
                );
            }
            ScheduledAction::UnsyncDeck { deck } => {
                decks[deck.index()].sync_leader = None;
                decks[deck.index()].pitch.set_bend_ratio(0.0);
            }
        }
    }

    fn trigger_armed_ramps(
        &mut self,
        prev_deck_pos: [u64; 2],
        output_frames_now: u64,
        decks: &mut [DeckState; 2],
        mixer: &mut MasterMixer,
    ) {
        let mut changed_any = false;
        for idx in 0..MAX_ACTIVE_RAMPS {
            let Some(mut ramp) = self.ramps[idx] else {
                continue;
            };
            let RampState::Armed(mut trigger) = ramp.state else {
                continue;
            };
            if !Self::trigger_should_fire(&mut trigger, prev_deck_pos, output_frames_now, decks) {
                ramp.state = RampState::Armed(trigger);
                self.ramps[idx] = Some(ramp);
                continue;
            }

            // Cancel any older RUNNING ramp targeting the exact same parameter (keeping future
            // armed ramps on the same parameter alive for multi-segment recipes).
            for (other_idx, other_slot) in self.ramps.iter_mut().enumerate() {
                if other_idx != idx
                    && let Some(other) = *other_slot
                    && other.param == ramp.param
                    && matches!(other.state, RampState::Running { .. })
                {
                    *other_slot = None;
                }
            }

            let live = Self::read_param(ramp.param, decks, mixer);
            let mut start_value = ramp.explicit_start.unwrap_or(live);
            let mut effective_target = ramp.target_value;

            // Perceptual-dB EQ kill-to-unity & unity-to-kill semantics.
            if let Some((deck, band)) = ramp.param.as_eq_band() {
                let iso = &mut decks[deck.index()].strip.isolator;
                let was_killed = iso.band_kill(band) || live <= FULL_KILL_DB_THRESHOLD;
                if (was_killed || start_value <= FULL_KILL_DB_THRESHOLD)
                    && ramp.target_value > FULL_KILL_DB_THRESHOLD
                {
                    start_value = EQ_RAMP_FLOOR_DB;
                    iso.set_band_kill(band, false);
                }
                if ramp.target_value <= FULL_KILL_DB_THRESHOLD {
                    effective_target = EQ_RAMP_FLOOR_DB;
                } else {
                    effective_target = ramp.target_value.clamp(EQ_RAMP_FLOOR_DB, MAX_EQ_BOOST_DB);
                }
            }

            let total = match ramp.duration {
                RampDuration::Instant => 0.0,
                RampDuration::Millis(ms) => {
                    if ms.is_finite() && ms > 0.0 {
                        (f64::from(ms) / 1_000.0) * f64::from(self.output_sample_rate_hz)
                    } else {
                        0.0
                    }
                }
                RampDuration::Beats { beats, .. } => {
                    if beats.is_finite() && beats > 0.0 {
                        beats
                    } else {
                        0.0
                    }
                }
                RampDuration::DeckFrames { frames, .. } => {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        frames as f64
                    }
                }
            };

            if total <= 0.0 {
                Self::apply_param_final(ramp.param, ramp.target_value, decks, mixer);
                self.ramps[idx] = None;
            } else {
                ramp.state = RampState::Running {
                    start_value,
                    effective_target,
                    elapsed: 0.0,
                    total,
                };
                self.ramps[idx] = Some(ramp);
            }
            changed_any = true;
        }
        if changed_any {
            self.bump_sequence();
        }
    }

    fn apply_running_ramps(&self, decks: &mut [DeckState; 2], mixer: &mut MasterMixer) {
        for ramp in self.ramps.iter().flatten() {
            let RampState::Running {
                start_value,
                effective_target,
                elapsed,
                total,
            } = ramp.state
            else {
                continue;
            };
            #[allow(clippy::cast_possible_truncation)]
            let t = if total > 0.0 {
                (elapsed / total).clamp(0.0, 1.0) as f32
            } else {
                1.0
            };
            let val = interpolate_ramp(start_value, effective_target, t, ramp.curve);
            Self::apply_param_live(ramp.param, val, decks, mixer);
        }
    }

    fn update_micro_pll_sync(decks: &mut [DeckState; 2]) {
        for f_idx in 0..2 {
            let Some(link) = decks[f_idx].sync_leader else {
                continue;
            };
            let l_idx = link.leader.index();
            if l_idx == f_idx {
                decks[f_idx].sync_leader = None;
                continue;
            }
            let leader_orig_bpm = decks[l_idx].original_bpm_f64();
            let leader_eff_bpm = leader_orig_bpm * decks[l_idx].pitch.tempo_ratio();
            let follower_orig_bpm = decks[f_idx].original_bpm_f64();
            if leader_eff_bpm <= 0.0 || follower_orig_bpm <= 0.0 {
                continue;
            }

            decks[f_idx]
                .pitch
                .sync_to_bpm_preserve_bend(follower_orig_bpm, leader_eff_bpm);

            if decks[l_idx].is_playing() && decks[f_idx].is_playing() {
                let leader_info = decks[l_idx].beat_position();
                let follower_info = decks[f_idx].beat_position();
                if leader_info.beat_coord.is_some() && follower_info.beat_coord.is_some() {
                    let phase_err_beats = if link.align_downbeat {
                        let l_bar = f64::from(leader_info.beat_in_bar.saturating_sub(1))
                            + f64::from(leader_info.beat_phase);
                        let f_bar = f64::from(follower_info.beat_in_bar.saturating_sub(1))
                            + f64::from(follower_info.beat_phase);
                        wrap_signed(l_bar - f_bar, 4.0)
                    } else {
                        wrap_signed(
                            f64::from(leader_info.beat_phase) - f64::from(follower_info.beat_phase),
                            1.0,
                        )
                    };
                    let pll_bend = (phase_err_beats * MICRO_PLL_GAIN)
                        .clamp(-MICRO_PLL_MAX_BEND, MICRO_PLL_MAX_BEND);
                    decks[f_idx].pitch.set_bend_ratio(pll_bend);
                } else {
                    decks[f_idx].pitch.set_bend_ratio(0.0);
                }
            } else {
                decks[f_idx].pitch.set_bend_ratio(0.0);
            }
        }
    }

    fn read_param(param: AutomatableParam, decks: &[DeckState; 2], mixer: &MasterMixer) -> f32 {
        match param {
            AutomatableParam::DeckEqLowDb(d) => {
                decks[d.index()].strip.isolator.band_db(EqBand::Low)
            }
            AutomatableParam::DeckEqMidDb(d) => {
                decks[d.index()].strip.isolator.band_db(EqBand::Mid)
            }
            AutomatableParam::DeckEqHighDb(d) => {
                decks[d.index()].strip.isolator.band_db(EqBand::High)
            }
            AutomatableParam::DeckFilter(d) => decks[d.index()].strip.filter.position(),
            AutomatableParam::DeckFader(d) => decks[d.index()].strip.fader,
            AutomatableParam::DeckTrimDb(d) => decks[d.index()].strip.trim_db,
            AutomatableParam::DeckPitchRatio(d) => {
                #[allow(clippy::cast_possible_truncation)]
                {
                    decks[d.index()].pitch.base_tempo_ratio() as f32
                }
            }
            AutomatableParam::Crossfader => mixer.crossfader,
            AutomatableParam::MasterGainDb => mixer.master_gain_db,
            AutomatableParam::MasterMonitorDuckDb => mixer.master_monitor_duck_db,
        }
    }

    fn apply_param_live(
        param: AutomatableParam,
        value: f32,
        decks: &mut [DeckState; 2],
        mixer: &mut MasterMixer,
    ) {
        match param {
            AutomatableParam::DeckEqLowDb(d) => {
                decks[d.index()]
                    .strip
                    .isolator
                    .set_band_db(EqBand::Low, value);
            }
            AutomatableParam::DeckEqMidDb(d) => {
                decks[d.index()]
                    .strip
                    .isolator
                    .set_band_db(EqBand::Mid, value);
            }
            AutomatableParam::DeckEqHighDb(d) => {
                decks[d.index()]
                    .strip
                    .isolator
                    .set_band_db(EqBand::High, value);
            }
            AutomatableParam::DeckFilter(d) => {
                decks[d.index()].strip.filter.set_position(value);
            }
            AutomatableParam::DeckFader(d) => {
                decks[d.index()].strip.set_fader(value);
            }
            AutomatableParam::DeckTrimDb(d) => {
                decks[d.index()].strip.set_trim_db(value);
            }
            AutomatableParam::DeckPitchRatio(d) => {
                let ratio =
                    f64::from(value.clamp(MIN_AUTOMATED_PITCH_RATIO, MAX_AUTOMATED_PITCH_RATIO));
                decks[d.index()].pitch.set_tempo_ratio(ratio);
            }
            AutomatableParam::Crossfader => mixer.set_crossfader(value),
            AutomatableParam::MasterGainDb => mixer.set_master_gain_db(value),
            AutomatableParam::MasterMonitorDuckDb => mixer.set_master_monitor_duck_db(value),
        }
    }

    fn apply_param_final(
        param: AutomatableParam,
        target_value: f32,
        decks: &mut [DeckState; 2],
        mixer: &mut MasterMixer,
    ) {
        if let Some((deck, band)) = param.as_eq_band() {
            let iso = &mut decks[deck.index()].strip.isolator;
            if target_value <= FULL_KILL_DB_THRESHOLD {
                iso.set_band_db(band, FULL_KILL_DB_THRESHOLD);
            } else {
                iso.set_band_kill(band, false);
                iso.set_band_db(band, target_value);
            }
            return;
        }
        Self::apply_param_live(param, target_value, decks, mixer);
    }
}

#[inline]
fn interpolate_ramp(start: f32, target: f32, t: f32, curve: RampCurve) -> f32 {
    if t <= 0.0 {
        return start;
    }
    if t >= 1.0 {
        return target;
    }
    match curve {
        // Pair equal-power fade-in `sin(t*pi/2)` with fade-out `sin((1-t)*pi/2) = cos(t*pi/2)`
        // so dual-deck fader swaps satisfy `in^2 + out^2 == 1.0` everywhere.
        RampCurve::EqualPower if target < start => {
            target + (start - target) * RampCurve::EqualPower.eval(1.0 - t)
        }
        RampCurve::ExponentialDb if target < start => {
            target + (start - target) * RampCurve::ExponentialDb.eval(1.0 - t)
        }
        other => start + (target - start) * other.eval(t),
    }
}

#[inline]
fn wrap_signed(err: f64, period: f64) -> f64 {
    let half = period * 0.5;
    (err + half).rem_euclid(period) - half
}
