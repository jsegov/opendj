//! Lock-free dual-deck audio engine (`AudioEngineHandle`, `AudioRenderer`, `EngineCommand`,
//! `RetiredResource`, `MasterLoopbackReader`, `AuxMonitorWriter`).
//!
//! Real-time audio thread contract:
//! - Commands flow control -> audio over a bounded lock-free SPSC [`ringbuf::HeapRb`].
//! - Swapped-out `Arc<DeckTrackData>` payloads are **never dropped on the audio thread**; they
//!   are pushed onto a bounded lock-free SPSC `retire_tx` ring buffer (with an inline overflow
//!   shelf) and safely dropped on the control thread via [`AudioEngineHandle::reclaim_retired`].
//! - Automation evaluates in `32`-frame sub-blocks with fixed inline `Copy` arrays and micro-PLL
//!   `bpm_glide` sync tracking.
//! - Telemetry snapshots are published wait-freely into [`AtomicTelemetrySlot`] on every block.
//! - Zero `unsafe`, zero locks, zero allocations, zero deallocations, and zero `tracing` calls
//!   inside [`AudioRenderer::render_block`] and [`AudioRenderer::render_block_channels`].

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use opendj_core::{AutomationGroupId, EqBand, LoopFraction, RampCurve};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};

use crate::automation::{
    AUTOMATION_SUB_BLOCK_FRAMES, AutomatableParam, AutomationEngine, DeckAutomationTelemetry,
    RampDuration, ScheduledAction, TransportAndMixerSnapshot, TriggerWhen, UndoPlayheadMode,
};
use crate::error::{AudioError, Result};
use crate::mixer::{CrossfaderCurve, MasterMixer};
use crate::pitch::PitchRange;
use crate::quantize::QuantizePolicy;
use crate::telemetry::{
    AtomicTelemetrySlot, DeckPlaybackFlags, DeckTelemetry, EngineTelemetrySnapshot, TelemetryReader,
};
use crate::timestretch::create_shared_vocoder_plans;
use crate::transport::{DeckId, DeckState, DeckTrackData, frame_to_ms};

/// Default engine output sample rate in Hz.
pub const DEFAULT_OUTPUT_SAMPLE_RATE_HZ: u32 = 44_100;

/// Default maximum stereo frames processed per internal chunk (`4,096` frames).
pub const DEFAULT_MAX_BLOCK_FRAMES: usize = 4_096;

/// Default capacity of the lock-free control -> audio command queue.
pub const DEFAULT_COMMAND_QUEUE_CAPACITY: usize = 256;

/// Default capacity of the lock-free audio -> control retired resource queue.
pub const DEFAULT_RETIRE_QUEUE_CAPACITY: usize = 64;

/// Inline overflow shelf size in [`AudioRenderer`] so retired `Arc`s are never dropped on the
/// audio thread even if the control thread lags behind draining `retire_rx`.
const RETIRE_SHELF_CAPACITY: usize = 8;

/// Aux monitor clickless fade-in / fade-out duration in seconds (`5 ms`).
const AUX_MONITOR_FADE_SEC: f32 = 0.005;

/// Construction parameters for [`create_engine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineConfig {
    /// Output audio stream sample rate in Hz (e.g. `44_100` or `48_000`).
    pub output_sample_rate_hz: u32,
    /// Pre-allocated internal scratch frame capacity (`render_block` chunks larger buffers cleanly).
    pub max_block_frames: usize,
    /// Capacity of the lock-free control -> audio command ring buffer.
    pub command_queue_capacity: usize,
    /// Capacity of the lock-free audio -> control retired-buffer ring buffer.
    pub retire_queue_capacity: usize,
    /// Optional SPSC post-limiter stereo master loopback ring capacity in frames
    /// (`0` = disabled, zero allocation and zero RT overhead).
    pub loopback_capacity_frames: usize,
    /// Optional SPSC pre-limiter mono aux monitor input ring capacity in frames
    /// (`0` = disabled, zero allocation and zero RT overhead).
    pub aux_monitor_capacity_frames: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            output_sample_rate_hz: DEFAULT_OUTPUT_SAMPLE_RATE_HZ,
            max_block_frames: DEFAULT_MAX_BLOCK_FRAMES,
            command_queue_capacity: DEFAULT_COMMAND_QUEUE_CAPACITY,
            retire_queue_capacity: DEFAULT_RETIRE_QUEUE_CAPACITY,
            loopback_capacity_frames: 0,
            aux_monitor_capacity_frames: 0,
        }
    }
}

/// Lock-free consumer reading post-limiter, post-duck stereo master output frames (used for
/// Phase 3 AEC3 reference capture when `EngineConfig::loopback_capacity_frames > 0`).
pub struct MasterLoopbackReader {
    cons: HeapCons<f32>,
    enabled: Arc<AtomicBool>,
    dropped_frames: Arc<AtomicU64>,
    sample_rate_hz: u32,
}

impl fmt::Debug for MasterLoopbackReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MasterLoopbackReader")
            .field("sample_rate_hz", &self.sample_rate_hz)
            .field("enabled", &self.is_enabled())
            .field("available_frames", &self.available_frames())
            .field("dropped_frames", &self.dropped_frames())
            .finish_non_exhaustive()
    }
}

impl MasterLoopbackReader {
    /// Returns the output sample rate in Hz of the tapped master signal.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Enables or disables real-time pushing into the loopback ring buffer.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    /// Returns whether the real-time loopback tap is currently enabled.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Drains all currently buffered whole stereo frames while preserving exact L/R alignment.
    pub fn flush(&mut self) {
        let pairs = self.cons.occupied_len() / 2;
        if pairs > 0 {
            let _ = self.cons.skip(pairs * 2);
        }
    }

    /// Reads whole interleaved stereo frames (`L, R, L, R, ...`) into `dst`, returning the number
    /// of stereo **frames** written (`<= dst.len() / 2`).
    pub fn read_interleaved(&mut self, dst: &mut [f32]) -> usize {
        let max_frames = dst.len() / 2;
        let avail_frames = self.cons.occupied_len() / 2;
        let to_read = max_frames.min(avail_frames);
        if to_read == 0 {
            return 0;
        }
        let samples = self.cons.pop_slice(&mut dst[..to_read * 2]);
        samples / 2
    }

    /// Reads stereo frames and writes mono downmix (`0.5 * (L + R)`) into `dst`, returning the
    /// number of mono **frames** written.
    pub fn read_mono_into(&mut self, dst: &mut [f32]) -> usize {
        let avail_frames = self.cons.occupied_len() / 2;
        let to_read = dst.len().min(avail_frames);
        let mut read = 0_usize;
        for out in dst.iter_mut().take(to_read) {
            if let (Some(l), Some(r)) = (self.cons.try_pop(), self.cons.try_pop()) {
                *out = f32::midpoint(l, r);
                read += 1;
            } else {
                break;
            }
        }
        read
    }

    /// Returns the number of complete stereo frames currently queued in the ring buffer.
    #[must_use]
    pub fn available_frames(&self) -> usize {
        self.cons.occupied_len() / 2
    }

    /// Returns the cumulative number of stereo frames dropped due to ring overflow.
    #[must_use]
    pub fn dropped_frames(&self) -> u64 {
        self.dropped_frames.load(Ordering::Relaxed)
    }
}

struct MasterLoopbackTap {
    prod: HeapProd<f32>,
    enabled: Arc<AtomicBool>,
    dropped_frames: Arc<AtomicU64>,
}

impl MasterLoopbackTap {
    #[inline]
    fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    #[inline]
    fn push_stereo_frames(&mut self, interleaved_stereo: &[f32], frames: usize) {
        if frames == 0 || !self.is_enabled() {
            return;
        }
        // Always push an exact even sample count (`frames * 2`) so L/R alignment can never slip.
        let vacant_frames = self.prod.vacant_len() / 2;
        let to_push = frames.min(vacant_frames);
        if to_push > 0 {
            let _ = self.prod.push_slice(&interleaved_stereo[..to_push * 2]);
        }
        let overflow = frames.saturating_sub(to_push);
        if overflow > 0 {
            self.dropped_frames
                .fetch_add(overflow as u64, Ordering::Relaxed);
        }
    }
}

/// Lock-free producer pushing mono `f32` audio into the engine's post-duck, pre-limiter aux
/// monitor bus (used in Phase 3 for spoken voice replies so they avoid opening a second output
/// stream, bypass PTT monitor ducking, get soft-limited cleanly, and feed the AEC3 loopback tap).
pub struct AuxMonitorWriter {
    prod: HeapProd<f32>,
    sample_rate_hz: u32,
    capacity_frames: usize,
}

impl fmt::Debug for AuxMonitorWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuxMonitorWriter")
            .field("sample_rate_hz", &self.sample_rate_hz)
            .field("capacity_frames", &self.capacity_frames)
            .field("occupied_frames", &self.occupied_frames())
            .finish_non_exhaustive()
    }
}

impl AuxMonitorWriter {
    /// Returns the engine output sample rate in Hz expected by this aux monitor bus.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Pushes mono `f32` samples into the lock-free aux ring, returning the number of frames pushed.
    pub fn push_mono(&mut self, samples: &[f32]) -> usize {
        self.prod.push_slice(samples)
    }

    /// Returns available free space in mono frames.
    #[must_use]
    pub fn vacant_frames(&self) -> usize {
        self.prod.vacant_len()
    }

    /// Returns currently queued mono frames waiting to be rendered.
    #[must_use]
    pub fn occupied_frames(&self) -> usize {
        self.prod.occupied_len()
    }

    /// Returns total ring capacity in mono frames.
    #[must_use]
    pub const fn capacity_frames(&self) -> usize {
        self.capacity_frames
    }
}

struct AuxMonitorBus {
    cons: HeapCons<f32>,
    gain: f32,
    fade_step: f32,
    flushing: bool,
    last_sample: f32,
}

impl AuxMonitorBus {
    fn new(cons: HeapCons<f32>, output_sample_rate_hz: u32) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let fade_samples =
            (AUX_MONITOR_FADE_SEC * (output_sample_rate_hz.max(8_000) as f32)).max(1.0);
        Self {
            cons,
            gain: 0.0,
            fade_step: 1.0 / fade_samples,
            flushing: false,
            last_sample: 0.0,
        }
    }

    fn trigger_flush(&mut self) {
        if self.gain <= 0.0 {
            self.cons.clear();
            self.flushing = false;
            self.last_sample = 0.0;
        } else {
            self.flushing = true;
        }
    }

    #[inline]
    fn next_sample(&mut self) -> f32 {
        if self.flushing {
            self.gain = (self.gain - self.fade_step).max(0.0);
            let raw = self.cons.try_pop().unwrap_or(self.last_sample);
            self.last_sample = raw;
            let out = raw * self.gain;
            if self.gain <= 0.0 {
                self.cons.clear();
                self.flushing = false;
                self.last_sample = 0.0;
            }
            return out;
        }

        if let Some(sample) = self.cons.try_pop() {
            self.gain = (self.gain + self.fade_step).min(1.0);
            self.last_sample = sample;
            sample * self.gain
        } else if self.gain > 0.0 {
            self.gain = (self.gain - self.fade_step).max(0.0);
            let out = self.last_sample * self.gain;
            if self.gain <= 0.0 {
                self.last_sample = 0.0;
            }
            out
        } else {
            0.0
        }
    }
}

/// Heap-owning resource retired by the audio thread for safe deallocation on the control thread.
#[derive(Debug)]
pub enum RetiredResource {
    /// Previously loaded track PCM, beatgrid, and cues swapped out of a deck.
    TrackData(Arc<DeckTrackData>),
}

/// Fixed-size lock-free command sent from the control/UI thread to the real-time audio renderer.
///
/// Inline `Copy` payloads (including [`TransportAndMixerSnapshot`]) are intentionally unboxed so
/// the real-time audio thread never allocates or deallocates heap memory while draining commands.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum EngineCommand {
    /// Loads a decoded track snapshot into `deck` (previous track is retired off-thread).
    LoadDeck {
        /// Target deck.
        deck: DeckId,
        /// Pre-decoded track PCM, beatgrid, cues, loudness, and Auto Cue frame.
        data: Arc<DeckTrackData>,
    },
    /// Unloads the current track from `deck` (retired off-thread).
    UnloadDeck {
        /// Target deck.
        deck: DeckId,
    },
    /// Hot-swaps cue/beatgrid/loudness metadata on `deck` without interrupting playback.
    UpdateTrackData {
        /// Target deck.
        deck: DeckId,
        /// Updated immutable track snapshot.
        data: Arc<DeckTrackData>,
    },
    /// Starts or resumes playback on `deck`.
    Play {
        /// Target deck.
        deck: DeckId,
    },
    /// Pauses playback on `deck`.
    Pause {
        /// Target deck.
        deck: DeckId,
    },
    /// Toggles play/pause on `deck`.
    TogglePlay {
        /// Target deck.
        deck: DeckId,
    },
    /// Presses the CDJ-style Cue button on `deck`.
    CuePress {
        /// Target deck.
        deck: DeckId,
    },
    /// Releases the CDJ-style Cue button on `deck`.
    CueRelease {
        /// Target deck.
        deck: DeckId,
    },
    /// Seeks `deck` to an exact PCM frame index.
    SeekFrame {
        /// Target deck.
        deck: DeckId,
        /// Zero-based destination sample frame index.
        frame: u64,
    },
    /// Sets normalized pitch fader position (`-1.0..=1.0`) on `deck` (manual Take Over).
    SetPitchNormalized {
        /// Target deck.
        deck: DeckId,
        /// Normalized pitch fader value (`0.0` = 0%).
        value: f64,
    },
    /// Selects tempo slider range (`±6%`, `±10%`, `±16%`, `Wide`) on `deck` (manual Take Over).
    SetPitchRange {
        /// Target deck.
        deck: DeckId,
        /// Desired pitch range.
        range: PitchRange,
    },
    /// Sets momentary pitch bend delta (`-0.25..=0.25`) on `deck`.
    SetPitchBend {
        /// Target deck.
        deck: DeckId,
        /// Momentary bend ratio (`0.0` = release).
        bend_ratio: f64,
    },
    /// Enables or disables Key Lock (Master Tempo) on `deck`.
    SetKeyLock {
        /// Target deck.
        deck: DeckId,
        /// `true` engages zero-alloc Phase Vocoder Master Tempo.
        enabled: bool,
    },
    /// Enables or disables reverse playback on `deck`.
    SetReverse {
        /// Target deck.
        deck: DeckId,
        /// `true` plays backward.
        enabled: bool,
    },
    /// Syncs `follower` deck BPM to `leader` deck's current effective BPM.
    SyncDeck {
        /// Deck whose pitch fader is adjusted.
        follower: DeckId,
        /// Reference deck providing the target BPM.
        leader: DeckId,
    },
    /// Aligns `follower` beat/downbeat phase and BPM to `leader`, optionally latching continuous
    /// 32-sample micro-PLL sync tracking across `bpm_glide`.
    SyncDeckPhase {
        /// Follower deck to synchronize.
        follower: DeckId,
        /// Leader deck providing beatgrid phase and live tempo.
        leader: DeckId,
        /// `true` aligns 4-beat downbeat phase; `false` aligns single-beat phase.
        align_downbeat: bool,
        /// `true` latches continuous sub-block sync tracking.
        lock_sync: bool,
    },
    /// Disengages continuous BPM/phase sync on `deck`.
    UnsyncDeck {
        /// Target deck.
        deck: DeckId,
    },
    /// Replaces the full 44.1 kHz quantize policy on `deck`.
    SetQuantizePolicy {
        /// Target deck.
        deck: DeckId,
        /// New quantize policy.
        policy: QuantizePolicy,
    },
    /// Toggles the master quantize enable flag on `deck`.
    SetQuantizeEnabled {
        /// Target deck.
        deck: DeckId,
        /// Master quantize enable.
        enabled: bool,
    },
    /// Toggles automatic Active Loop engagement on `deck`.
    SetActiveLoopPlayEnabled {
        /// Target deck.
        deck: DeckId,
        /// `true` engages Active Loops on forward edge crossing.
        enabled: bool,
    },
    /// Triggers Hot Cue pad `slot` (`0..=15`, pads A–P) on `deck`.
    TriggerHotCue {
        /// Target deck.
        deck: DeckId,
        /// Zero-based pad slot (`0..=15`).
        slot: u8,
    },
    /// Sets Hot Cue pad `slot` (`0..=15`) at `frame` or current quantized playhead.
    SetHotCue {
        /// Target deck.
        deck: DeckId,
        /// Zero-based pad slot (`0..=15`).
        slot: u8,
        /// Optional explicit target frame (`None` uses quantized current playhead).
        frame: Option<u64>,
    },
    /// Sets a Hot Loop in pad `slot` (`0..=15`).
    SetHotLoop {
        /// Target deck.
        deck: DeckId,
        /// Zero-based pad slot (`0..=15`).
        slot: u8,
        /// Loop start frame.
        in_frame: u64,
        /// Loop end frame.
        out_frame: u64,
        /// Optional rational beat-loop length.
        fraction: Option<LoopFraction>,
    },
    /// Clears Hot Cue pad `slot` (`0..=15`).
    DeleteHotCue {
        /// Target deck.
        deck: DeckId,
        /// Zero-based pad slot (`0..=15`).
        slot: u8,
    },
    /// Saves a Memory Cue (or Memory Loop if looping) on `deck`.
    SetMemoryCue {
        /// Target deck.
        deck: DeckId,
        /// If looping, marks the stored Memory Loop as an Active Loop.
        as_active_loop: bool,
    },
    /// Deletes a Memory Cue by chronological index on `deck`.
    DeleteMemoryCue {
        /// Target deck.
        deck: DeckId,
        /// Zero-based index in the sorted memory-cue table.
        index: usize,
    },
    /// Toggles the Active Loop flag on a Memory Loop at `index`.
    SetMemoryLoopActive {
        /// Target deck.
        deck: DeckId,
        /// Zero-based index in the sorted memory-cue table.
        index: usize,
        /// Whether edge-trigger Active Loop is enabled for this memory loop.
        active: bool,
    },
    /// Recalls the next chronological Memory Cue on `deck`.
    RecallNextMemoryCue {
        /// Target deck.
        deck: DeckId,
    },
    /// Recalls the previous chronological Memory Cue on `deck`.
    RecallPrevMemoryCue {
        /// Target deck.
        deck: DeckId,
    },
    /// Engages a Beat Loop (`1/16`..`32` beats) on `deck`.
    TriggerBeatLoop {
        /// Target deck.
        deck: DeckId,
        /// Loop length as a rational beat fraction.
        fraction: LoopFraction,
    },
    /// Marks manual Loop In on `deck`.
    SetManualLoopIn {
        /// Target deck.
        deck: DeckId,
    },
    /// Marks manual Loop Out and engages the manual loop on `deck`.
    SetManualLoopOut {
        /// Target deck.
        deck: DeckId,
    },
    /// Halves the currently active loop length on `deck`.
    HalveLoop {
        /// Target deck.
        deck: DeckId,
    },
    /// Doubles the currently active loop length on `deck`.
    DoubleLoop {
        /// Target deck.
        deck: DeckId,
    },
    /// Exits the currently active loop on `deck`.
    ExitLoop {
        /// Target deck.
        deck: DeckId,
    },
    /// Toggles Reloop / Exit Loop on `deck`.
    ReloopExit {
        /// Target deck.
        deck: DeckId,
    },
    /// Performs a Beat Jump (`±1/4`..`±32` beats) on `deck`.
    BeatJump {
        /// Target deck.
        deck: DeckId,
        /// Signed number of beats to jump.
        beats: f64,
    },
    /// Sets per-deck Trim gain in dB (`-24.0..=+12.0`, triggers per-param Take Over).
    SetDeckTrimDb {
        /// Target deck.
        deck: DeckId,
        /// Trim gain in dB.
        db: f32,
    },
    /// Enables or disables per-deck `AutoGain`.
    SetDeckAutoGainEnabled {
        /// Target deck.
        deck: DeckId,
        /// `true` applies `LoudnessInfo.auto_gain_db`.
        enabled: bool,
    },
    /// Sets per-deck 3-band EQ gains in dB (`<= -48.0` = full kill; max `+6.0 dB`, per-band Take Over).
    SetDeckEq {
        /// Target deck.
        deck: DeckId,
        /// Low band gain in dB.
        low_db: f32,
        /// Mid band gain in dB.
        mid_db: f32,
        /// High band gain in dB.
        high_db: f32,
    },
    /// Sets a single per-deck isolator EQ band in dB (granular per-band Take Over).
    SetDeckEqBand {
        /// Target deck.
        deck: DeckId,
        /// Target isolator band (`Low`, `Mid`, or `High`).
        band: EqBand,
        /// Gain in perceptual dB (`[-60.0..=+6.0]`).
        db: f32,
    },
    /// Sets per-deck 3-band EQ kill switches (per-changed-band Take Over).
    SetDeckEqKill {
        /// Target deck.
        deck: DeckId,
        /// Kill Low band.
        low_kill: bool,
        /// Kill Mid band.
        mid_kill: bool,
        /// Kill High band.
        high_kill: bool,
    },
    /// Sets per-deck resonant bipolar ZDF-SVF DJ filter position (`-1.0..=+1.0`, triggers Take Over).
    SetDeckFilter {
        /// Target deck.
        deck: DeckId,
        /// Bipolar filter position (`-1.0` = 40 Hz LPF, `0.0` = bypass, `+1.0` = 16 kHz HPF).
        position: f32,
    },
    /// Sets per-deck resonant bipolar DJ filter `Q` (`[0.5, 4.0]`, default `sqrt(2)`).
    SetDeckFilterResonance {
        /// Target deck.
        deck: DeckId,
        /// Resonance Q factor.
        q: f32,
    },
    /// Sets per-deck channel fader level (`0.0..=1.0`, triggers Take Over).
    SetDeckFader {
        /// Target deck.
        deck: DeckId,
        /// Fader level (`0.0` = mute, `1.0` = unity).
        level: f32,
    },
    /// Sets master crossfader position (`-1.0` = Deck A, `0.0` = center, `+1.0` = Deck B, Take Over).
    SetCrossfader {
        /// Crossfader position in `[-1.0, 1.0]`.
        position: f32,
    },
    /// Selects crossfader attenuation curve.
    SetCrossfaderCurve {
        /// Crossfader response curve.
        curve: CrossfaderCurve,
    },
    /// Sets master output gain in dB (`-60.0..=+6.0`, triggers Take Over).
    SetMasterGainDb {
        /// Master gain in dB.
        db: f32,
    },
    /// Sets master monitor ducking attenuation in dB (`[-60.0, 0.0]`, pre-limiter & pre-loopback).
    SetMasterMonitorDuckDb {
        /// Attenuation in dB (`0.0` = un-ducked, `-15.0` = PTT duck).
        db: f32,
    },
    /// Begins a new automation group, optionally pushing an atomic RT undo snapshot onto the
    /// 32-slot ring (`VOICE_DUCK_GROUP_ID` never pushes undo snapshots).
    BeginAutomationGroup {
        /// Monotonic group ID (`1..=u32::MAX - 1`, or `VOICE_DUCK_GROUP_ID`).
        group_id: AutomationGroupId,
        /// Whether to record an atomic undo entry before scheduled ramps/actions execute.
        save_undo_snapshot: bool,
    },
    /// Schedules a quantized parameter ramp on the RT thread.
    ScheduleRamp {
        /// Group ID owning this ramp.
        group_id: AutomationGroupId,
        /// Target parameter.
        param: AutomatableParam,
        /// Optional explicit start value (`None` captures the live DSP value on trigger).
        start_value: Option<f32>,
        /// Target parameter value at `t = 1.0`.
        target_value: f32,
        /// Trigger condition (`Immediate`, `AtDeckFrame`, `NextDownbeat`, etc.).
        when: TriggerWhen,
        /// Ramp span (`Instant`, `Millis`, `Beats`, `DeckFrames`).
        duration: RampDuration,
        /// Interpolation shape.
        curve: RampCurve,
    },
    /// Schedules a quantized discrete transport/mixer/sync action on the RT thread.
    ScheduleAction {
        /// Group ID owning this action.
        group_id: AutomationGroupId,
        /// Action to execute on trigger.
        action: ScheduledAction,
        /// Trigger condition.
        when: TriggerWhen,
    },
    /// Cancels active and armed automation for `group_id` (or all groups if `None`), freezing
    /// running parameters clicklessly at their live values.
    CancelAutomationGroup {
        /// Specific group to cancel, or `None` to cancel all groups.
        group_id: Option<AutomationGroupId>,
        /// When `true`, exempts `VOICE_DUCK_GROUP_ID` and `MasterMonitorDuckDb` ramps.
        preserve_monitor_duck: bool,
    },
    /// Atomically pops and restores the most recent snapshot from the 32-slot RT undo stack.
    UndoLastAutomationGroup {
        /// Whether to keep running playheads or restore exact saved frame indices.
        playhead_mode: UndoPlayheadMode,
    },
    /// Saves the current dual-deck transport and mixer state into inline RT bookmark `slot` (`0..2`).
    SaveNamedBookmark {
        /// Bookmark slot index (`0` = pre-audition entry state, `1` = auxiliary).
        slot: u8,
    },
    /// Restores a previously saved inline RT bookmark from `slot` (`0..2`).
    RestoreNamedBookmark {
        /// Bookmark slot index (`0..2`).
        slot: u8,
        /// Whether to cancel all non-voice-duck automation before restoring.
        cancel_all_automation: bool,
        /// Playhead restoration policy.
        playhead_mode: UndoPlayheadMode,
    },
    /// Restores an explicit inline `Copy` [`TransportAndMixerSnapshot`] on the RT thread.
    RestoreTransportAndMixerSnapshot {
        /// Snapshot to restore.
        snapshot: TransportAndMixerSnapshot,
        /// Whether to cancel all non-voice-duck automation before restoring.
        cancel_all_automation: bool,
        /// Playhead restoration policy.
        playhead_mode: UndoPlayheadMode,
    },
    /// Clicklessly fades out (`5 ms`) and drains the mono aux monitor bus (e.g. on voice barge-in).
    FlushAuxMonitor,
}

/// Control-thread handle to the lock-free dual-deck audio engine.
pub struct AudioEngineHandle {
    cmd_tx: HeapProd<EngineCommand>,
    retire_rx: HeapCons<RetiredResource>,
    telemetry: Arc<AtomicTelemetrySlot>,
    config: EngineConfig,
    loopback_reader: Option<MasterLoopbackReader>,
    aux_monitor_writer: Option<AuxMonitorWriter>,
}

impl fmt::Debug for AudioEngineHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioEngineHandle")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl AudioEngineHandle {
    /// Returns the engine configuration this handle was created with.
    #[must_use]
    pub const fn config(&self) -> EngineConfig {
        self.config
    }

    /// Takes ownership of the optional post-limiter [`MasterLoopbackReader`] (available once when
    /// `EngineConfig::loopback_capacity_frames > 0`).
    pub fn take_loopback_reader(&mut self) -> Option<MasterLoopbackReader> {
        self.loopback_reader.take()
    }

    /// Takes ownership of the optional pre-limiter [`AuxMonitorWriter`] (available once when
    /// `EngineConfig::aux_monitor_capacity_frames > 0`).
    pub fn take_aux_monitor_writer(&mut self) -> Option<AuxMonitorWriter> {
        self.aux_monitor_writer.take()
    }

    /// Drains and safely drops any resources retired by the audio thread (off the real-time
    /// thread). Returns the number of reclaimed resources.
    pub fn reclaim_retired(&mut self) -> usize {
        let mut count = 0_usize;
        while let Some(retired) = self.retire_rx.try_pop() {
            drop(retired);
            count += 1;
        }
        count
    }

    /// Reclaims any retired buffers and pushes `cmd` onto the lock-free SPSC command ring buffer.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command ring buffer is full.
    pub fn send(&mut self, cmd: EngineCommand) -> Result<()> {
        let _ = self.reclaim_retired();
        self.cmd_tx
            .try_push(cmd)
            .map_err(|_| AudioError::CommandQueueFull)
    }

    /// Reads the latest torn-read-free telemetry snapshot.
    #[must_use]
    pub fn telemetry(&self) -> EngineTelemetrySnapshot {
        self.telemetry.read()
    }

    /// Creates a clonable `Send + Sync` [`TelemetryReader`] for independent 120 fps UI polling.
    #[must_use]
    pub fn telemetry_reader(&self) -> TelemetryReader {
        TelemetryReader::new(Arc::clone(&self.telemetry))
    }

    /// Loads a decoded track snapshot into `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn load_deck(&mut self, deck: DeckId, data: Arc<DeckTrackData>) -> Result<()> {
        self.send(EngineCommand::LoadDeck { deck, data })
    }

    /// Unloads the current track from `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn unload_deck(&mut self, deck: DeckId) -> Result<()> {
        self.send(EngineCommand::UnloadDeck { deck })
    }

    /// Hot-swaps track metadata/cues/beatgrid on `deck` without interrupting playback.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn update_track_data(&mut self, deck: DeckId, data: Arc<DeckTrackData>) -> Result<()> {
        self.send(EngineCommand::UpdateTrackData { deck, data })
    }

    /// Starts playback on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn play(&mut self, deck: DeckId) -> Result<()> {
        self.send(EngineCommand::Play { deck })
    }

    /// Pauses playback on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn pause(&mut self, deck: DeckId) -> Result<()> {
        self.send(EngineCommand::Pause { deck })
    }

    /// Toggles playback on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn toggle_play(&mut self, deck: DeckId) -> Result<()> {
        self.send(EngineCommand::TogglePlay { deck })
    }

    /// Presses the CDJ-style Cue button on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn cue_press(&mut self, deck: DeckId) -> Result<()> {
        self.send(EngineCommand::CuePress { deck })
    }

    /// Releases the CDJ-style Cue button on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn cue_release(&mut self, deck: DeckId) -> Result<()> {
        self.send(EngineCommand::CueRelease { deck })
    }

    /// Seeks `deck` to an exact sample frame index.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn seek_frame(&mut self, deck: DeckId, frame: u64) -> Result<()> {
        self.send(EngineCommand::SeekFrame { deck, frame })
    }

    /// Sets normalized pitch fader (`-1.0..=1.0`) on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_pitch_normalized(&mut self, deck: DeckId, value: f64) -> Result<()> {
        self.send(EngineCommand::SetPitchNormalized { deck, value })
    }

    /// Sets pitch range (`±6%`, `±10%`, `±16%`, `Wide`) on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_pitch_range(&mut self, deck: DeckId, range: PitchRange) -> Result<()> {
        self.send(EngineCommand::SetPitchRange { deck, range })
    }

    /// Sets momentary pitch bend ratio on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_pitch_bend(&mut self, deck: DeckId, bend_ratio: f64) -> Result<()> {
        self.send(EngineCommand::SetPitchBend { deck, bend_ratio })
    }

    /// Enables or disables Key Lock (Master Tempo) on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_key_lock(&mut self, deck: DeckId, enabled: bool) -> Result<()> {
        self.send(EngineCommand::SetKeyLock { deck, enabled })
    }

    /// Enables or disables reverse playback on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_reverse(&mut self, deck: DeckId, enabled: bool) -> Result<()> {
        self.send(EngineCommand::SetReverse { deck, enabled })
    }

    /// Syncs `follower` deck tempo to `leader` deck's current effective BPM.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn sync_deck(&mut self, follower: DeckId, leader: DeckId) -> Result<()> {
        self.send(EngineCommand::SyncDeck { follower, leader })
    }

    /// Aligns `follower` beat/downbeat phase and BPM to `leader`, optionally latching continuous
    /// 32-sample micro-PLL sync across `bpm_glide`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn sync_deck_phase(
        &mut self,
        follower: DeckId,
        leader: DeckId,
        align_downbeat: bool,
        lock_sync: bool,
    ) -> Result<()> {
        tracing::info!(
            ?follower,
            ?leader,
            align_downbeat,
            lock_sync,
            "syncing deck phase and BPM"
        );
        self.send(EngineCommand::SyncDeckPhase {
            follower,
            leader,
            align_downbeat,
            lock_sync,
        })
    }

    /// Disengages continuous BPM/phase sync on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn unsync_deck(&mut self, deck: DeckId) -> Result<()> {
        tracing::debug!(?deck, "disengaging deck phase sync");
        self.send(EngineCommand::UnsyncDeck { deck })
    }

    /// Sets the 44.1 kHz quantize policy for `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_quantize_policy(&mut self, deck: DeckId, policy: QuantizePolicy) -> Result<()> {
        self.send(EngineCommand::SetQuantizePolicy { deck, policy })
    }

    /// Toggles master quantize enable on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_quantize_enabled(&mut self, deck: DeckId, enabled: bool) -> Result<()> {
        self.send(EngineCommand::SetQuantizeEnabled { deck, enabled })
    }

    /// Toggles automatic Active Loop engagement on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_active_loop_play_enabled(&mut self, deck: DeckId, enabled: bool) -> Result<()> {
        self.send(EngineCommand::SetActiveLoopPlayEnabled { deck, enabled })
    }

    /// Triggers Hot Cue pad `slot` (`0..=15`) on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidHotCueSlot`] or [`AudioError::CommandQueueFull`].
    pub fn trigger_hot_cue(&mut self, deck: DeckId, slot: u8) -> Result<()> {
        if slot > 15 {
            return Err(AudioError::InvalidHotCueSlot(slot));
        }
        self.send(EngineCommand::TriggerHotCue { deck, slot })
    }

    /// Sets Hot Cue pad `slot` (`0..=15`) on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidHotCueSlot`] or [`AudioError::CommandQueueFull`].
    pub fn set_hot_cue(&mut self, deck: DeckId, slot: u8, frame: Option<u64>) -> Result<()> {
        if slot > 15 {
            return Err(AudioError::InvalidHotCueSlot(slot));
        }
        self.send(EngineCommand::SetHotCue { deck, slot, frame })
    }

    /// Sets a Hot Loop on pad `slot` (`0..=15`) on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidHotCueSlot`], [`AudioError::InvalidLoopBounds`], or
    /// [`AudioError::CommandQueueFull`].
    pub fn set_hot_loop(
        &mut self,
        deck: DeckId,
        slot: u8,
        in_frame: u64,
        out_frame: u64,
        fraction: Option<LoopFraction>,
    ) -> Result<()> {
        if slot > 15 {
            return Err(AudioError::InvalidHotCueSlot(slot));
        }
        if out_frame <= in_frame {
            return Err(AudioError::InvalidLoopBounds {
                in_frame,
                out_frame,
            });
        }
        self.send(EngineCommand::SetHotLoop {
            deck,
            slot,
            in_frame,
            out_frame,
            fraction,
        })
    }

    /// Deletes Hot Cue pad `slot` (`0..=15`) on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidHotCueSlot`] or [`AudioError::CommandQueueFull`].
    pub fn delete_hot_cue(&mut self, deck: DeckId, slot: u8) -> Result<()> {
        if slot > 15 {
            return Err(AudioError::InvalidHotCueSlot(slot));
        }
        self.send(EngineCommand::DeleteHotCue { deck, slot })
    }

    /// Engages a Beat Loop (`1/16`..`32` beats) on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn trigger_beat_loop(&mut self, deck: DeckId, fraction: LoopFraction) -> Result<()> {
        self.send(EngineCommand::TriggerBeatLoop { deck, fraction })
    }

    /// Halves the active loop length on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn halve_loop(&mut self, deck: DeckId) -> Result<()> {
        self.send(EngineCommand::HalveLoop { deck })
    }

    /// Doubles the active loop length on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn double_loop(&mut self, deck: DeckId) -> Result<()> {
        self.send(EngineCommand::DoubleLoop { deck })
    }

    /// Exits the active loop on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn exit_loop(&mut self, deck: DeckId) -> Result<()> {
        self.send(EngineCommand::ExitLoop { deck })
    }

    /// Toggles Reloop / Exit Loop on `deck`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn reloop_exit(&mut self, deck: DeckId) -> Result<()> {
        self.send(EngineCommand::ReloopExit { deck })
    }

    /// Jumps `deck` by `beats` (positive or negative).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn beat_jump(&mut self, deck: DeckId, beats: f64) -> Result<()> {
        self.send(EngineCommand::BeatJump { deck, beats })
    }

    /// Sets per-deck Trim gain in dB.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_deck_trim_db(&mut self, deck: DeckId, db: f32) -> Result<()> {
        self.send(EngineCommand::SetDeckTrimDb { deck, db })
    }

    /// Enables or disables per-deck `AutoGain`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_deck_auto_gain_enabled(&mut self, deck: DeckId, enabled: bool) -> Result<()> {
        self.send(EngineCommand::SetDeckAutoGainEnabled { deck, enabled })
    }

    /// Sets per-deck 3-band EQ gains in dB (`<= -48.0` = full kill).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_deck_eq(
        &mut self,
        deck: DeckId,
        low_db: f32,
        mid_db: f32,
        high_db: f32,
    ) -> Result<()> {
        self.send(EngineCommand::SetDeckEq {
            deck,
            low_db,
            mid_db,
            high_db,
        })
    }

    /// Sets a single per-deck isolator EQ band in dB (preempts only that band's automation).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_deck_eq_band(&mut self, deck: DeckId, band: EqBand, db: f32) -> Result<()> {
        self.send(EngineCommand::SetDeckEqBand { deck, band, db })
    }

    /// Sets per-deck 3-band EQ kill switches.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    #[allow(clippy::fn_params_excessive_bools)]
    pub fn set_deck_eq_kill(
        &mut self,
        deck: DeckId,
        low_kill: bool,
        mid_kill: bool,
        high_kill: bool,
    ) -> Result<()> {
        self.send(EngineCommand::SetDeckEqKill {
            deck,
            low_kill,
            mid_kill,
            high_kill,
        })
    }

    /// Sets per-deck resonant bipolar DJ filter position (`-1.0..=+1.0`).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_deck_filter(&mut self, deck: DeckId, position: f32) -> Result<()> {
        tracing::debug!(?deck, position, "setting deck bipolar DJ filter");
        self.send(EngineCommand::SetDeckFilter { deck, position })
    }

    /// Sets per-deck resonant bipolar DJ filter Q (`[0.5, 4.0]`).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_deck_filter_resonance(&mut self, deck: DeckId, q: f32) -> Result<()> {
        tracing::debug!(?deck, q, "setting deck filter resonance");
        self.send(EngineCommand::SetDeckFilterResonance { deck, q })
    }

    /// Sets per-deck channel fader level (`0.0..=1.0`).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_deck_fader(&mut self, deck: DeckId, level: f32) -> Result<()> {
        self.send(EngineCommand::SetDeckFader { deck, level })
    }

    /// Sets master crossfader position (`-1.0` = Deck A, `0.0` = center, `+1.0` = Deck B).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_crossfader(&mut self, position: f32) -> Result<()> {
        self.send(EngineCommand::SetCrossfader { position })
    }

    /// Selects master crossfader curve.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_crossfader_curve(&mut self, curve: CrossfaderCurve) -> Result<()> {
        self.send(EngineCommand::SetCrossfaderCurve { curve })
    }

    /// Sets master output gain in dB.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_master_gain_db(&mut self, db: f32) -> Result<()> {
        self.send(EngineCommand::SetMasterGainDb { db })
    }

    /// Sets master monitor ducking attenuation in dB (`[-60.0, 0.0]`).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn set_master_monitor_duck_db(&mut self, db: f32) -> Result<()> {
        tracing::debug!(db, "setting master monitor duck");
        self.send(EngineCommand::SetMasterMonitorDuckDb { db })
    }

    /// Begins a new automation group, optionally saving an atomic RT undo snapshot.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn begin_automation_group(
        &mut self,
        group_id: AutomationGroupId,
        save_undo_snapshot: bool,
    ) -> Result<()> {
        tracing::info!(group_id, save_undo_snapshot, "begin automation group");
        self.send(EngineCommand::BeginAutomationGroup {
            group_id,
            save_undo_snapshot,
        })
    }

    /// Schedules a beat/frame-quantized parameter ramp on the RT thread.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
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
    ) -> Result<()> {
        tracing::debug!(
            group_id,
            ?param,
            ?start_value,
            target_value,
            ?when,
            ?duration,
            ?curve,
            "schedule automation ramp"
        );
        self.send(EngineCommand::ScheduleRamp {
            group_id,
            param,
            start_value,
            target_value,
            when,
            duration,
            curve,
        })
    }

    /// Schedules a beat/frame-quantized discrete transport/mixer action on the RT thread.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn schedule_action(
        &mut self,
        group_id: AutomationGroupId,
        action: ScheduledAction,
        when: TriggerWhen,
    ) -> Result<()> {
        tracing::debug!(group_id, ?action, ?when, "schedule automation action");
        self.send(EngineCommand::ScheduleAction {
            group_id,
            action,
            when,
        })
    }

    /// Cancels active/armed automation matching `group_id` (or all if `None`).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn cancel_automation_group(
        &mut self,
        group_id: Option<AutomationGroupId>,
        preserve_monitor_duck: bool,
    ) -> Result<()> {
        tracing::info!(?group_id, preserve_monitor_duck, "cancel automation group");
        self.send(EngineCommand::CancelAutomationGroup {
            group_id,
            preserve_monitor_duck,
        })
    }

    /// Pops and restores the most recent snapshot from the 32-slot RT undo stack.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn undo_last_automation_group(&mut self, playhead_mode: UndoPlayheadMode) -> Result<()> {
        tracing::info!(?playhead_mode, "undo last automation group");
        self.send(EngineCommand::UndoLastAutomationGroup { playhead_mode })
    }

    /// Saves the current RT dual-deck + mixer state into named bookmark `slot` (`0..2`).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn save_named_bookmark(&mut self, slot: u8) -> Result<()> {
        tracing::debug!(slot, "save named RT bookmark");
        self.send(EngineCommand::SaveNamedBookmark { slot })
    }

    /// Restores a previously saved inline RT named bookmark from `slot` (`0..2`).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn restore_named_bookmark(
        &mut self,
        slot: u8,
        cancel_all_automation: bool,
        playhead_mode: UndoPlayheadMode,
    ) -> Result<()> {
        tracing::info!(
            slot,
            cancel_all_automation,
            ?playhead_mode,
            "restore named RT bookmark"
        );
        self.send(EngineCommand::RestoreNamedBookmark {
            slot,
            cancel_all_automation,
            playhead_mode,
        })
    }

    /// Restores an explicit [`TransportAndMixerSnapshot`] atomically on the RT thread.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn restore_transport_and_mixer_snapshot(
        &mut self,
        snapshot: TransportAndMixerSnapshot,
        cancel_all_automation: bool,
        playhead_mode: UndoPlayheadMode,
    ) -> Result<()> {
        tracing::info!(
            cancel_all_automation,
            ?playhead_mode,
            "restore transport and mixer snapshot"
        );
        self.send(EngineCommand::RestoreTransportAndMixerSnapshot {
            snapshot,
            cancel_all_automation,
            playhead_mode,
        })
    }

    /// Triggers a clickless 5 ms fade-out and drain of the aux monitor ring buffer.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueFull`] if the command queue is full.
    pub fn flush_aux_monitor(&mut self) -> Result<()> {
        tracing::debug!("flush aux monitor bus");
        self.send(EngineCommand::FlushAuxMonitor)
    }
}

/// Real-time lock-free dual-deck audio renderer executed inside the platform audio callback or
/// deterministically in tests.
///
/// **Zero allocation, zero deallocation, zero locks, zero logging** inside all render methods.
pub struct AudioRenderer {
    cmd_rx: HeapCons<EngineCommand>,
    retire_tx: HeapProd<RetiredResource>,
    retire_shelf: [Option<RetiredResource>; RETIRE_SHELF_CAPACITY],
    telemetry: Arc<AtomicTelemetrySlot>,
    output_sample_rate_hz: u32,
    max_block_frames: usize,
    decks: [DeckState; 2],
    mixer: MasterMixer,
    automation: AutomationEngine,
    loopback_tap: Option<MasterLoopbackTap>,
    aux_monitor: Option<AuxMonitorBus>,
    /// Pre-allocated per-deck scratch mix buffers (`len == max_block_frames`).
    scratch_a_l: Vec<f32>,
    scratch_a_r: Vec<f32>,
    scratch_b_l: Vec<f32>,
    scratch_b_r: Vec<f32>,
    /// Inline stereo scratch buffer for pushing exact even-length sub-blocks to loopback tap.
    loopback_sub_buf: [f32; AUTOMATION_SUB_BLOCK_FRAMES * 2],
    rendered_frames_total: u64,
    telemetry_sequence: u64,
}

impl fmt::Debug for AudioRenderer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AudioRenderer")
            .field("output_sample_rate_hz", &self.output_sample_rate_hz)
            .field("max_block_frames", &self.max_block_frames)
            .field("rendered_frames_total", &self.rendered_frames_total)
            .finish_non_exhaustive()
    }
}

impl AudioRenderer {
    /// Returns the configured output sample rate in Hz.
    #[must_use]
    pub const fn output_sample_rate_hz(&self) -> u32 {
        self.output_sample_rate_hz
    }

    /// Returns the pre-allocated per-chunk scratch frame capacity.
    #[must_use]
    pub const fn max_block_frames(&self) -> usize {
        self.max_block_frames
    }

    /// Returns the latest published telemetry snapshot.
    #[must_use]
    pub fn telemetry_snapshot(&self) -> EngineTelemetrySnapshot {
        self.telemetry.read()
    }

    /// Renders an interleaved stereo (`L, R, L, R, ...`) block of `f32` audio samples with zero
    /// allocations, synthesizing a deterministic host timestamp from rendered frame count.
    pub fn render_block(&mut self, interleaved_stereo_out: &mut [f32]) {
        let frames = interleaved_stereo_out.len() / 2;
        let synthetic_ns = self
            .rendered_frames_total
            .saturating_add(frames as u64)
            .saturating_mul(1_000_000_000)
            / u64::from(self.output_sample_rate_hz.max(1));
        self.render_block_with_timestamp(interleaved_stereo_out, synthetic_ns);
    }

    /// Renders an interleaved stereo (`L, R, L, R, ...`) block of `f32` audio samples and publishes
    /// telemetry stamped with `host_timestamp_ns`.
    pub fn render_block_with_timestamp(
        &mut self,
        interleaved_stereo_out: &mut [f32],
        host_timestamp_ns: u64,
    ) {
        self.render_block_channels(interleaved_stereo_out, 2, host_timestamp_ns);
    }

    /// Renders an interleaved multi-channel output buffer (`channels >= 1`; maps stereo L/R to
    /// channels `0..2`, mono sum to channel `0` if `channels == 1`, and zeroes extra channels)
    /// in 32-frame automation sub-blocks with strictly **zero heap allocations and zero deallocations**.
    pub fn render_block_channels(
        &mut self,
        interleaved_out: &mut [f32],
        channels: usize,
        host_timestamp_ns: u64,
    ) {
        self.flush_retire_shelf();
        self.drain_commands();

        if channels == 0 || interleaved_out.is_empty() {
            self.publish_telemetry(host_timestamp_ns);
            return;
        }

        let total_frames = interleaved_out.len() / channels;
        let sr = self.output_sample_rate_hz;
        let chunk_cap = self.max_block_frames.max(1);

        let mut frame_offset = 0_usize;
        while frame_offset < total_frames {
            let chunk_frames = (total_frames - frame_offset).min(chunk_cap);
            let mut sub_offset = 0_usize;

            while sub_offset < chunk_frames {
                let sub_frames = (chunk_frames - sub_offset).min(AUTOMATION_SUB_BLOCK_FRAMES);
                let prev_pos = [self.decks[0].sample_pos(), self.decks[1].sample_pos()];

                // 1. Pre-sub-block automation evaluation (armed triggers, running ramps, micro-PLL).
                self.automation.pre_sub_block(
                    prev_pos,
                    self.rendered_frames_total,
                    &mut self.decks,
                    &mut self.mixer,
                );

                // 2. Render Deck A and Deck B into pre-allocated scratch buffers.
                for i in 0..sub_frames {
                    let (al, ar) = self.decks[0].render_sample(sr);
                    self.scratch_a_l[i] = al;
                    self.scratch_a_r[i] = ar;

                    let (bl, br) = self.decks[1].render_sample(sr);
                    self.scratch_b_l[i] = bl;
                    self.scratch_b_r[i] = br;
                }

                // 3. Mix through crossfader, master gain + monitor duck, optional pre-limiter aux
                //    monitor bus, soft-clip safety limiter, and optional post-limiter loopback tap.
                let capture_loopback = self
                    .loopback_tap
                    .as_ref()
                    .is_some_and(MasterLoopbackTap::is_enabled);
                for i in 0..sub_frames {
                    let aux_mono = self
                        .aux_monitor
                        .as_mut()
                        .map_or(0.0, AuxMonitorBus::next_sample);
                    let (out_l, out_r) = self.mixer.mix_stereo_with_aux(
                        (self.scratch_a_l[i], self.scratch_a_r[i]),
                        (self.scratch_b_l[i], self.scratch_b_r[i]),
                        aux_mono,
                    );
                    if capture_loopback {
                        self.loopback_sub_buf[i * 2] = out_l;
                        self.loopback_sub_buf[i * 2 + 1] = out_r;
                    }
                    let base = (frame_offset + sub_offset + i) * channels;
                    if channels == 1 {
                        interleaved_out[base] = f32::midpoint(out_l, out_r);
                    } else {
                        interleaved_out[base] = out_l;
                        interleaved_out[base + 1] = out_r;
                        for extra in 2..channels {
                            interleaved_out[base + extra] = 0.0;
                        }
                    }
                }

                if capture_loopback && let Some(tap) = &mut self.loopback_tap {
                    tap.push_stereo_frames(&self.loopback_sub_buf, sub_frames);
                }

                // 4. Advance monotonic output frame clock and post-tick automation ramps/triggers.
                self.rendered_frames_total =
                    self.rendered_frames_total.saturating_add(sub_frames as u64);
                let deck_advanced = [
                    self.decks[0].take_sub_block_advanced_frames(),
                    self.decks[1].take_sub_block_advanced_frames(),
                ];
                self.automation.post_sub_block(
                    prev_pos,
                    sub_frames,
                    deck_advanced,
                    self.rendered_frames_total,
                    &mut self.decks,
                    &mut self.mixer,
                );

                sub_offset += sub_frames;
            }

            frame_offset += chunk_frames;
        }

        self.publish_telemetry(host_timestamp_ns);
    }

    fn retire_track_data(&mut self, old: Option<Arc<DeckTrackData>>) {
        let Some(data) = old else {
            return;
        };
        let resource = RetiredResource::TrackData(data);
        match self.retire_tx.try_push(resource) {
            Ok(()) => {}
            Err(rejected) => {
                // Push into inline overflow shelf so `Arc` is never dropped on the audio thread.
                for slot in &mut self.retire_shelf {
                    if slot.is_none() {
                        *slot = Some(rejected);
                        return;
                    }
                }
                // Extreme fallback if both queue and shelf are completely full: should not happen
                // in normal operation because `AudioEngineHandle::send` drains on every command.
                drop(rejected);
            }
        }
    }

    fn flush_retire_shelf(&mut self) {
        for slot in &mut self.retire_shelf {
            if let Some(item) = slot.take()
                && let Err(still_full) = self.retire_tx.try_push(item)
            {
                *slot = Some(still_full);
                break;
            }
        }
    }

    fn drain_commands(&mut self) {
        while let Some(cmd) = self.cmd_rx.try_pop() {
            self.apply_command(cmd);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn apply_command(&mut self, cmd: EngineCommand) {
        match cmd {
            EngineCommand::LoadDeck { deck, data } => {
                let old = self.decks[deck.index()].load_track(data);
                self.retire_track_data(old);
            }
            EngineCommand::UnloadDeck { deck } => {
                let old = self.decks[deck.index()].unload_track();
                self.retire_track_data(old);
            }
            EngineCommand::UpdateTrackData { deck, data } => {
                let old = self.decks[deck.index()].update_track_data(data);
                self.retire_track_data(old);
            }
            EngineCommand::Play { deck } => self.decks[deck.index()].play(),
            EngineCommand::Pause { deck } => self.decks[deck.index()].pause(),
            EngineCommand::TogglePlay { deck } => self.decks[deck.index()].toggle_play(),
            EngineCommand::CuePress { deck } => self.decks[deck.index()].cue_press(),
            EngineCommand::CueRelease { deck } => self.decks[deck.index()].cue_release(),
            EngineCommand::SeekFrame { deck, frame } => self.decks[deck.index()].seek_frame(frame),
            EngineCommand::SetPitchNormalized { deck, value } => {
                self.automation
                    .cancel_param(AutomatableParam::DeckPitchRatio(deck));
                let d = &mut self.decks[deck.index()];
                if d.sync_leader.take().is_some() {
                    d.pitch.set_bend_ratio(0.0);
                }
                d.pitch.set_fader_normalized(value);
            }
            EngineCommand::SetPitchRange { deck, range } => {
                self.automation
                    .cancel_param(AutomatableParam::DeckPitchRatio(deck));
                let d = &mut self.decks[deck.index()];
                if d.sync_leader.take().is_some() {
                    d.pitch.set_bend_ratio(0.0);
                }
                d.pitch.range = range;
            }
            EngineCommand::SetPitchBend { deck, bend_ratio } => {
                self.decks[deck.index()].pitch.set_bend_ratio(bend_ratio);
            }
            EngineCommand::SetKeyLock { deck, enabled } => {
                self.decks[deck.index()].set_key_lock(enabled);
            }
            EngineCommand::SetReverse { deck, enabled } => {
                self.decks[deck.index()].set_reverse(enabled);
            }
            EngineCommand::SyncDeck { follower, leader } => {
                if follower != leader {
                    let leader_bpm = self.decks[leader.index()].original_bpm_f64()
                        * self.decks[leader.index()].pitch.tempo_ratio();
                    let follower_orig = self.decks[follower.index()].original_bpm_f64();
                    if leader_bpm > 0.0 && follower_orig > 0.0 {
                        self.decks[follower.index()]
                            .pitch
                            .sync_to_bpm(follower_orig, leader_bpm);
                    }
                }
            }
            EngineCommand::SyncDeckPhase {
                follower,
                leader,
                align_downbeat,
                lock_sync,
            } => {
                AutomationEngine::execute_sync_phase_and_bpm(
                    follower,
                    leader,
                    align_downbeat,
                    lock_sync,
                    &mut self.decks,
                );
            }
            EngineCommand::UnsyncDeck { deck } => {
                let d = &mut self.decks[deck.index()];
                d.sync_leader = None;
                d.pitch.set_bend_ratio(0.0);
            }
            EngineCommand::SetQuantizePolicy { deck, policy } => {
                self.decks[deck.index()].quantize_policy = policy;
            }
            EngineCommand::SetQuantizeEnabled { deck, enabled } => {
                self.decks[deck.index()].quantize_policy.enabled = enabled;
            }
            EngineCommand::SetActiveLoopPlayEnabled { deck, enabled } => {
                self.decks[deck.index()].active_loop_play_enabled = enabled;
            }
            EngineCommand::TriggerHotCue { deck, slot } => {
                self.decks[deck.index()].trigger_hot_cue(slot);
            }
            EngineCommand::SetHotCue { deck, slot, frame } => {
                self.decks[deck.index()].set_hot_cue(slot, frame);
            }
            EngineCommand::SetHotLoop {
                deck,
                slot,
                in_frame,
                out_frame,
                fraction,
            } => {
                self.decks[deck.index()].set_hot_loop(slot, in_frame, out_frame, fraction);
            }
            EngineCommand::DeleteHotCue { deck, slot } => {
                self.decks[deck.index()].delete_hot_cue(slot);
            }
            EngineCommand::SetMemoryCue {
                deck,
                as_active_loop,
            } => {
                self.decks[deck.index()].set_memory_cue(as_active_loop);
            }
            EngineCommand::DeleteMemoryCue { deck, index } => {
                self.decks[deck.index()].delete_memory_cue(index);
            }
            EngineCommand::SetMemoryLoopActive {
                deck,
                index,
                active,
            } => {
                self.decks[deck.index()].set_memory_loop_active(index, active);
            }
            EngineCommand::RecallNextMemoryCue { deck } => {
                self.decks[deck.index()].recall_next_memory_cue();
            }
            EngineCommand::RecallPrevMemoryCue { deck } => {
                self.decks[deck.index()].recall_prev_memory_cue();
            }
            EngineCommand::TriggerBeatLoop { deck, fraction } => {
                self.decks[deck.index()].trigger_beat_loop(fraction);
            }
            EngineCommand::SetManualLoopIn { deck } => {
                self.decks[deck.index()].set_manual_loop_in();
            }
            EngineCommand::SetManualLoopOut { deck } => {
                self.decks[deck.index()].set_manual_loop_out();
            }
            EngineCommand::HalveLoop { deck } => self.decks[deck.index()].halve_loop(),
            EngineCommand::DoubleLoop { deck } => self.decks[deck.index()].double_loop(),
            EngineCommand::ExitLoop { deck } => self.decks[deck.index()].exit_loop(),
            EngineCommand::ReloopExit { deck } => self.decks[deck.index()].reloop_exit(),
            EngineCommand::BeatJump { deck, beats } => self.decks[deck.index()].beat_jump(beats),
            EngineCommand::SetDeckTrimDb { deck, db } => {
                self.automation
                    .cancel_param(AutomatableParam::DeckTrimDb(deck));
                self.decks[deck.index()].strip.set_trim_db(db);
            }
            EngineCommand::SetDeckAutoGainEnabled { deck, enabled } => {
                self.decks[deck.index()].strip.auto_gain_enabled = enabled;
            }
            EngineCommand::SetDeckEq {
                deck,
                low_db,
                mid_db,
                high_db,
            } => {
                let (cur_low, cur_mid, cur_high) =
                    self.decks[deck.index()].strip.isolator.gains_db();
                if (low_db - cur_low).abs() > 1e-3 {
                    self.automation
                        .cancel_param(AutomatableParam::DeckEqLowDb(deck));
                }
                if (mid_db - cur_mid).abs() > 1e-3 {
                    self.automation
                        .cancel_param(AutomatableParam::DeckEqMidDb(deck));
                }
                if (high_db - cur_high).abs() > 1e-3 {
                    self.automation
                        .cancel_param(AutomatableParam::DeckEqHighDb(deck));
                }
                self.decks[deck.index()]
                    .strip
                    .isolator
                    .set_gains_db(low_db, mid_db, high_db);
            }
            EngineCommand::SetDeckEqBand { deck, band, db } => {
                self.automation
                    .cancel_param(AutomatableParam::eq_band(deck, band));
                self.decks[deck.index()]
                    .strip
                    .isolator
                    .set_band_db(band, db);
            }
            EngineCommand::SetDeckEqKill {
                deck,
                low_kill,
                mid_kill,
                high_kill,
            } => {
                let (cur_low, cur_mid, cur_high) = self.decks[deck.index()].strip.isolator.kills();
                if low_kill != cur_low {
                    self.automation
                        .cancel_param(AutomatableParam::DeckEqLowDb(deck));
                }
                if mid_kill != cur_mid {
                    self.automation
                        .cancel_param(AutomatableParam::DeckEqMidDb(deck));
                }
                if high_kill != cur_high {
                    self.automation
                        .cancel_param(AutomatableParam::DeckEqHighDb(deck));
                }
                self.decks[deck.index()]
                    .strip
                    .isolator
                    .set_kills(low_kill, mid_kill, high_kill);
            }
            EngineCommand::SetDeckFilter { deck, position } => {
                self.automation
                    .cancel_param(AutomatableParam::DeckFilter(deck));
                self.decks[deck.index()].strip.filter.set_position(position);
            }
            EngineCommand::SetDeckFilterResonance { deck, q } => {
                self.decks[deck.index()].strip.filter.set_resonance_q(q);
            }
            EngineCommand::SetDeckFader { deck, level } => {
                self.automation
                    .cancel_param(AutomatableParam::DeckFader(deck));
                self.decks[deck.index()].strip.set_fader(level);
            }
            EngineCommand::SetCrossfader { position } => {
                self.automation.cancel_param(AutomatableParam::Crossfader);
                self.mixer.set_crossfader(position);
            }
            EngineCommand::SetCrossfaderCurve { curve } => {
                self.mixer.crossfader_curve = curve;
            }
            EngineCommand::SetMasterGainDb { db } => {
                self.automation.cancel_param(AutomatableParam::MasterGainDb);
                self.mixer.set_master_gain_db(db);
            }
            EngineCommand::SetMasterMonitorDuckDb { db } => {
                self.automation
                    .cancel_param(AutomatableParam::MasterMonitorDuckDb);
                self.mixer.set_master_monitor_duck_db(db);
            }
            EngineCommand::BeginAutomationGroup {
                group_id,
                save_undo_snapshot,
            } => {
                self.automation
                    .begin_group(group_id, save_undo_snapshot, &self.decks, &self.mixer);
            }
            EngineCommand::ScheduleRamp {
                group_id,
                param,
                start_value,
                target_value,
                when,
                duration,
                curve,
            } => {
                self.automation.schedule_ramp(
                    group_id,
                    param,
                    start_value,
                    target_value,
                    when,
                    duration,
                    curve,
                    &self.decks,
                );
            }
            EngineCommand::ScheduleAction {
                group_id,
                action,
                when,
            } => {
                self.automation
                    .schedule_action(group_id, action, when, &self.decks);
            }
            EngineCommand::CancelAutomationGroup {
                group_id,
                preserve_monitor_duck,
            } => {
                self.automation
                    .cancel_group(group_id, preserve_monitor_duck);
            }
            EngineCommand::UndoLastAutomationGroup { playhead_mode } => {
                self.automation
                    .undo_last_group(playhead_mode, &mut self.decks, &mut self.mixer);
            }
            EngineCommand::SaveNamedBookmark { slot } => {
                self.automation
                    .save_bookmark(slot, &self.decks, &self.mixer);
            }
            EngineCommand::RestoreNamedBookmark {
                slot,
                cancel_all_automation,
                playhead_mode,
            } => {
                self.automation.restore_bookmark(
                    slot,
                    cancel_all_automation,
                    playhead_mode,
                    &mut self.decks,
                    &mut self.mixer,
                );
            }
            EngineCommand::RestoreTransportAndMixerSnapshot {
                snapshot,
                cancel_all_automation,
                playhead_mode,
            } => {
                self.automation.restore_snapshot(
                    &snapshot,
                    cancel_all_automation,
                    playhead_mode,
                    &mut self.decks,
                    &mut self.mixer,
                );
            }
            EngineCommand::FlushAuxMonitor => {
                if let Some(aux) = &mut self.aux_monitor {
                    aux.trigger_flush();
                }
            }
        }
    }

    fn build_deck_telemetry(
        &self,
        idx: usize,
        host_timestamp_ns: u64,
        auto: DeckAutomationTelemetry,
    ) -> DeckTelemetry {
        let deck = &self.decks[idx];
        let sr = deck.track_sample_rate_hz();
        let (vu_left, vu_right) = deck.strip.vu_peaks();
        let (active_loop_in_ms, active_loop_out_ms, loop_active) = match deck.active_loop() {
            Some(region) => (
                Some(frame_to_ms(region.in_frame, sr)),
                Some(frame_to_ms(region.out_frame, sr)),
                true,
            ),
            None => (None, None, false),
        };
        let (eq_low_db, eq_mid_db, eq_high_db) = deck.strip.isolator.gains_db();
        let (eq_low_kill, eq_mid_kill, eq_high_kill) = deck.strip.isolator.kills();
        let beat_info = deck.beat_position();

        DeckTelemetry {
            sample_pos: deck.sample_pos(),
            duration_frames: deck.duration_frames(),
            sample_rate_hz: sr,
            effective_bpm_x100: deck.effective_bpm_x100(),
            original_bpm_x100: deck.original_bpm_x100(),
            playback_rate: deck.pitch.tempo_ratio(),
            playing: deck.is_playing(),
            active_loop_in_ms,
            active_loop_out_ms,
            loop_active,
            cue_point_frame: deck.cue_point_frame(),
            vu_left,
            vu_right,
            track_loaded: deck.is_loaded(),
            flags: DeckPlaybackFlags {
                key_lock: deck.pitch.key_lock,
                reverse: deck.pitch.reverse,
                quantize_enabled: deck.quantize_policy.enabled,
            },
            host_timestamp_ns,
            eq_low_kill,
            eq_mid_kill,
            eq_high_kill,
            sync_locked: deck.sync_leader.is_some(),
            sync_align_downbeat: deck.sync_leader.is_some_and(|link| link.align_downbeat),
            auto_gain_enabled: deck.strip.auto_gain_enabled,
            automated_param_mask: auto.automated_param_mask,
            eq_low_db,
            eq_mid_db,
            eq_high_db,
            filter_position: deck.strip.filter.position(),
            filter_q_x100: deck.strip.filter.resonance_q_x100(),
            fader: deck.strip.fader,
            trim_db: deck.strip.trim_db,
            beat_phase: beat_info.beat_phase,
            beat_index: beat_info.beat_index,
            beat_in_bar: beat_info.beat_in_bar,
            bar_beats: beat_info.bar_beats,
            pending_action_count: auto.pending_action_count,
            active_automation_group: auto.active_automation_group,
            next_scheduled_frame: auto.next_scheduled_frame,
        }
    }

    fn publish_telemetry(&mut self, host_timestamp_ns: u64) {
        self.telemetry_sequence = self.telemetry_sequence.wrapping_add(1);
        let (master_vu_left, master_vu_right) = self.mixer.vu_peaks();
        let auto = self.automation.telemetry_summary(&self.mixer);
        let snap = EngineTelemetrySnapshot {
            deck_a: self.build_deck_telemetry(0, host_timestamp_ns, auto.deck_a),
            deck_b: self.build_deck_telemetry(1, host_timestamp_ns, auto.deck_b),
            master_vu_left,
            master_vu_right,
            crossfader: self.mixer.crossfader,
            output_sample_rate_hz: self.output_sample_rate_hz,
            host_timestamp_ns,
            sequence: self.telemetry_sequence,
            master_gain_db: self.mixer.master_gain_db,
            master_monitor_duck_db: self.mixer.master_monitor_duck_db,
            active_automation_group: auto.active_automation_group,
            active_ramp_count: auto.active_ramp_count,
            pending_action_count: auto.pending_action_count,
            crossfader_automated: auto.crossfader_automated,
            master_gain_automated: auto.master_gain_automated,
            monitor_duck_active: auto.monitor_duck_active,
            undo_available: auto.undo_available,
            automation_sequence: auto.automation_sequence,
        };
        self.telemetry.publish(&snap);
    }
}

/// Creates a connected lock-free `(AudioEngineHandle, AudioRenderer)` pair with all scratch,
/// resampler, Phase Vocoder FFT plans, ZDF-SVF filter, EQ, automation, optional loopback/aux,
/// and ring-buffer memory pre-allocated up front.
///
/// # Errors
/// Returns [`AudioError::InvalidSampleRate`] if `output_sample_rate_hz == 0` or
/// [`AudioError::InvalidBlockSize`] if `max_block_frames == 0`.
pub fn create_engine(config: EngineConfig) -> Result<(AudioEngineHandle, AudioRenderer)> {
    if config.output_sample_rate_hz == 0 {
        return Err(AudioError::InvalidSampleRate(0));
    }
    if config.max_block_frames == 0 {
        return Err(AudioError::InvalidBlockSize(0));
    }

    let sr = config.output_sample_rate_hz;
    let cmd_cap = config.command_queue_capacity.max(16);
    let retire_cap = config.retire_queue_capacity.max(8);

    let (cmd_tx, cmd_rx) = HeapRb::<EngineCommand>::new(cmd_cap).split();
    let (retire_tx, retire_rx) = HeapRb::<RetiredResource>::new(retire_cap).split();
    let telemetry = Arc::new(AtomicTelemetrySlot::new());

    let (loopback_tap, loopback_reader) = if config.loopback_capacity_frames > 0 {
        let cap_samples = config.loopback_capacity_frames.saturating_mul(2);
        let (prod, cons) = HeapRb::<f32>::new(cap_samples).split();
        let enabled = Arc::new(AtomicBool::new(false));
        let dropped_frames = Arc::new(AtomicU64::new(0));
        (
            Some(MasterLoopbackTap {
                prod,
                enabled: Arc::clone(&enabled),
                dropped_frames: Arc::clone(&dropped_frames),
            }),
            Some(MasterLoopbackReader {
                cons,
                enabled,
                dropped_frames,
                sample_rate_hz: sr,
            }),
        )
    } else {
        (None, None)
    };

    let (aux_monitor, aux_monitor_writer) = if config.aux_monitor_capacity_frames > 0 {
        let cap = config.aux_monitor_capacity_frames;
        let (prod, cons) = HeapRb::<f32>::new(cap).split();
        (
            Some(AuxMonitorBus::new(cons, sr)),
            Some(AuxMonitorWriter {
                prod,
                sample_rate_hz: sr,
                capacity_frames: cap,
            }),
        )
    } else {
        (None, None)
    };

    let (fft_fwd, fft_inv) = create_shared_vocoder_plans(sr);

    let handle = AudioEngineHandle {
        cmd_tx,
        retire_rx,
        telemetry: Arc::clone(&telemetry),
        config,
        loopback_reader,
        aux_monitor_writer,
    };

    let max_frames = config.max_block_frames;
    let renderer = AudioRenderer {
        cmd_rx,
        retire_tx,
        retire_shelf: [const { None }; RETIRE_SHELF_CAPACITY],
        telemetry,
        output_sample_rate_hz: sr,
        max_block_frames: max_frames,
        decks: [
            DeckState::with_vocoder_plans(sr, Arc::clone(&fft_fwd), Arc::clone(&fft_inv)),
            DeckState::with_vocoder_plans(sr, fft_fwd, fft_inv),
        ],
        mixer: MasterMixer::new(sr),
        automation: AutomationEngine::new(sr),
        loopback_tap,
        aux_monitor,
        scratch_a_l: vec![0.0_f32; max_frames],
        scratch_a_r: vec![0.0_f32; max_frames],
        scratch_b_l: vec![0.0_f32; max_frames],
        scratch_b_r: vec![0.0_f32; max_frames],
        loopback_sub_buf: [0.0_f32; AUTOMATION_SUB_BLOCK_FRAMES * 2],
        rendered_frames_total: 0,
        telemetry_sequence: 0,
    };

    Ok((handle, renderer))
}
