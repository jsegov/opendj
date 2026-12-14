//! Lock-free dual-deck audio engine (`AudioEngineHandle`, `AudioRenderer`, `EngineCommand`,
//! `RetiredResource`).
//!
//! Real-time audio thread contract:
//! - Commands flow control -> audio over a bounded lock-free SPSC [`ringbuf::HeapRb`].
//! - Swapped-out `Arc<DeckTrackData>` payloads are **never dropped on the audio thread**; they
//!   are pushed onto a bounded lock-free SPSC `retire_tx` ring buffer (with an inline overflow
//!   shelf) and safely dropped on the control thread via [`AudioEngineHandle::reclaim_retired`].
//! - Telemetry snapshots are published wait-freely into [`AtomicTelemetrySlot`] on every block.
//! - Zero `unsafe`, zero locks, zero allocations, and zero deallocations inside
//!   [`AudioRenderer::render_block`].

use std::fmt;
use std::sync::Arc;

use opendj_core::LoopFraction;
use ringbuf::traits::{Consumer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};

use crate::error::{AudioError, Result};
use crate::mixer::{CrossfaderCurve, MasterMixer};
use crate::pitch::PitchRange;
use crate::quantize::QuantizePolicy;
use crate::telemetry::{
    AtomicTelemetrySlot, DeckPlaybackFlags, DeckTelemetry, EngineTelemetrySnapshot, TelemetryReader,
};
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
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            output_sample_rate_hz: DEFAULT_OUTPUT_SAMPLE_RATE_HZ,
            max_block_frames: DEFAULT_MAX_BLOCK_FRAMES,
            command_queue_capacity: DEFAULT_COMMAND_QUEUE_CAPACITY,
            retire_queue_capacity: DEFAULT_RETIRE_QUEUE_CAPACITY,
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
    /// Sets normalized pitch fader position (`-1.0..=1.0`) on `deck`.
    SetPitchNormalized {
        /// Target deck.
        deck: DeckId,
        /// Normalized pitch fader value (`0.0` = 0%).
        value: f64,
    },
    /// Selects tempo slider range (`±6%`, `±10%`, `±16%`, `Wide`) on `deck`.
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
        /// `true` engages zero-alloc WSOLA Master Tempo.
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
    /// Sets per-deck Trim gain in dB (`-24.0..=+12.0`).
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
    /// Sets per-deck 3-band EQ gains in dB (`<= -60.0` or `-inf` = full kill; max `+6.0 dB`).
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
    /// Sets per-deck 3-band EQ kill switches.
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
    /// Sets per-deck channel fader level (`0.0..=1.0`).
    SetDeckFader {
        /// Target deck.
        deck: DeckId,
        /// Fader level (`0.0` = mute, `1.0` = unity).
        level: f32,
    },
    /// Sets master crossfader position (`-1.0` = Deck A, `0.0` = center, `+1.0` = Deck B).
    SetCrossfader {
        /// Crossfader position in `[-1.0, 1.0]`.
        position: f32,
    },
    /// Selects crossfader attenuation curve.
    SetCrossfaderCurve {
        /// Crossfader response curve.
        curve: CrossfaderCurve,
    },
    /// Sets master output gain in dB (`-inf..=+6.0`).
    SetMasterGainDb {
        /// Master gain in dB.
        db: f32,
    },
}

/// Control-thread handle to the lock-free dual-deck audio engine.
pub struct AudioEngineHandle {
    cmd_tx: HeapProd<EngineCommand>,
    retire_rx: HeapCons<RetiredResource>,
    telemetry: Arc<AtomicTelemetrySlot>,
    config: EngineConfig,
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

    /// Sets per-deck 3-band EQ gains in dB (`<= -60.0` or `-inf` = full kill).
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
}

/// Real-time lock-free dual-deck audio renderer executed inside the platform audio callback or
/// deterministically in tests.
///
/// **Zero allocation, zero deallocation, zero locks** inside all render methods.
pub struct AudioRenderer {
    cmd_rx: HeapCons<EngineCommand>,
    retire_tx: HeapProd<RetiredResource>,
    retire_shelf: [Option<RetiredResource>; RETIRE_SHELF_CAPACITY],
    telemetry: Arc<AtomicTelemetrySlot>,
    output_sample_rate_hz: u32,
    max_block_frames: usize,
    decks: [DeckState; 2],
    mixer: MasterMixer,
    /// Pre-allocated per-deck scratch mix buffers (`len == max_block_frames`).
    scratch_a_l: Vec<f32>,
    scratch_a_r: Vec<f32>,
    scratch_b_l: Vec<f32>,
    scratch_b_r: Vec<f32>,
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
    /// with strictly **zero heap allocations and zero deallocations**.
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

            // Render Deck A and Deck B into pre-allocated scratch buffers.
            for i in 0..chunk_frames {
                let (al, ar) = self.decks[0].render_sample(sr);
                self.scratch_a_l[i] = al;
                self.scratch_a_r[i] = ar;

                let (bl, br) = self.decks[1].render_sample(sr);
                self.scratch_b_l[i] = bl;
                self.scratch_b_r[i] = br;
            }

            // Mix through crossfader, master gain, and soft-clip safety limiter.
            for i in 0..chunk_frames {
                let (out_l, out_r) = self.mixer.mix_stereo(
                    (self.scratch_a_l[i], self.scratch_a_r[i]),
                    (self.scratch_b_l[i], self.scratch_b_r[i]),
                );
                let base = (frame_offset + i) * channels;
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

            frame_offset += chunk_frames;
        }

        self.rendered_frames_total = self
            .rendered_frames_total
            .saturating_add(total_frames as u64);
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
                self.decks[deck.index()].pitch.set_fader_normalized(value);
            }
            EngineCommand::SetPitchRange { deck, range } => {
                self.decks[deck.index()].pitch.range = range;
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
                    let leader_bpm =
                        f64::from(self.decks[leader.index()].effective_bpm_x100()) / 100.0;
                    let follower_orig =
                        f64::from(self.decks[follower.index()].original_bpm_x100()) / 100.0;
                    if leader_bpm > 0.0 && follower_orig > 0.0 {
                        self.decks[follower.index()]
                            .pitch
                            .sync_to_bpm(follower_orig, leader_bpm);
                    }
                }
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
                self.decks[deck.index()]
                    .strip
                    .isolator
                    .set_gains_db(low_db, mid_db, high_db);
            }
            EngineCommand::SetDeckEqKill {
                deck,
                low_kill,
                mid_kill,
                high_kill,
            } => {
                self.decks[deck.index()]
                    .strip
                    .isolator
                    .set_kills(low_kill, mid_kill, high_kill);
            }
            EngineCommand::SetDeckFader { deck, level } => {
                self.decks[deck.index()].strip.set_fader(level);
            }
            EngineCommand::SetCrossfader { position } => {
                self.mixer.set_crossfader(position);
            }
            EngineCommand::SetCrossfaderCurve { curve } => {
                self.mixer.crossfader_curve = curve;
            }
            EngineCommand::SetMasterGainDb { db } => {
                self.mixer.set_master_gain_db(db);
            }
        }
    }

    fn build_deck_telemetry(&self, idx: usize, host_timestamp_ns: u64) -> DeckTelemetry {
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
        }
    }

    fn publish_telemetry(&mut self, host_timestamp_ns: u64) {
        self.telemetry_sequence = self.telemetry_sequence.wrapping_add(1);
        let (master_vu_left, master_vu_right) = self.mixer.vu_peaks();
        let snap = EngineTelemetrySnapshot {
            deck_a: self.build_deck_telemetry(0, host_timestamp_ns),
            deck_b: self.build_deck_telemetry(1, host_timestamp_ns),
            master_vu_left,
            master_vu_right,
            crossfader: self.mixer.crossfader,
            output_sample_rate_hz: self.output_sample_rate_hz,
            host_timestamp_ns,
            sequence: self.telemetry_sequence,
        };
        self.telemetry.publish(&snap);
    }
}

/// Creates a connected lock-free `(AudioEngineHandle, AudioRenderer)` pair with all scratch,
/// resampler, WSOLA, EQ, and ring-buffer memory pre-allocated up front.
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

    let cmd_cap = config.command_queue_capacity.max(16);
    let retire_cap = config.retire_queue_capacity.max(8);

    let (cmd_tx, cmd_rx) = HeapRb::<EngineCommand>::new(cmd_cap).split();
    let (retire_tx, retire_rx) = HeapRb::<RetiredResource>::new(retire_cap).split();
    let telemetry = Arc::new(AtomicTelemetrySlot::new());

    let handle = AudioEngineHandle {
        cmd_tx,
        retire_rx,
        telemetry: Arc::clone(&telemetry),
        config,
    };

    let sr = config.output_sample_rate_hz;
    let max_frames = config.max_block_frames;
    let renderer = AudioRenderer {
        cmd_rx,
        retire_tx,
        retire_shelf: [const { None }; RETIRE_SHELF_CAPACITY],
        telemetry,
        output_sample_rate_hz: sr,
        max_block_frames: max_frames,
        decks: [DeckState::new(sr), DeckState::new(sr)],
        mixer: MasterMixer::new(sr),
        scratch_a_l: vec![0.0_f32; max_frames],
        scratch_a_r: vec![0.0_f32; max_frames],
        scratch_b_l: vec![0.0_f32; max_frames],
        scratch_b_r: vec![0.0_f32; max_frames],
        rendered_frames_total: 0,
        telemetry_sequence: 0,
    };

    Ok((handle, renderer))
}
