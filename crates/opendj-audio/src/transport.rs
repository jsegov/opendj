//! Real-time DJ deck transport: Play/Pause, CDJ Cue, Hot Cues A–P, Memory Cues/Loops,
//! Beat Loops (`1/16`..`32` beats), Beat Jump, and exact edge-triggered Active Loop.
//!
//! All runtime cue tables are fixed-size `Copy` arrays so triggering, setting, deleting, and
//! wrapping loops execute on the audio thread with **zero heap allocation and zero deallocation**.

use std::sync::Arc;

use opendj_core::{
    BeatEntry, BeatGrid, Cue, CueSlot, LoopFraction, LoudnessInfo, MAX_HOT_CUE_INDEX, TrackId,
};
use opendj_decode::DecodedTrackPcm;
use serde::{Deserialize, Serialize};

use crate::auto_cue::{AutoCueMode, compute_auto_cue_frame};
use crate::mixer::DeckChannelStrip;
use crate::pitch::{PitchState, resample_stereo_cubic};
use crate::quantize::{
    QuantizeDomain, QuantizeFrameContext, QuantizePolicy, instantaneous_bpm_x100,
    offset_frame_by_beats, quantize_frame,
};
use crate::timestretch::WsolaTimeStretcher;

/// Maximum number of hot cue pads (`A..=P`, `0..=15`).
pub const MAX_HOT_CUES: usize = (MAX_HOT_CUE_INDEX as usize) + 1;

/// Maximum number of runtime memory cues/loops cached inline per deck (zero-alloc table).
pub const MAX_RUNTIME_MEMORY_CUES: usize = 64;

/// Dual-deck identifier (`A` or `B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeckId {
    /// Left / Deck A.
    A,
    /// Right / Deck B.
    B,
}

impl DeckId {
    /// Returns the zero-based array index (`0` for A, `1` for B).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::A => 0,
            Self::B => 1,
        }
    }
}

/// Immutable decoded track snapshot swapped atomically into a deck and reclaimed off-thread.
#[derive(Debug, Clone)]
pub struct DeckTrackData {
    /// Library track identifier.
    pub track_id: TrackId,
    /// Full decoded stereo `f32` PCM buffer held in RAM.
    pub pcm: Arc<DecodedTrackPcm>,
    /// Optional chronologically sorted beatgrid (`PQTZ`/`PQT2`).
    pub beat_grid: Option<BeatGrid>,
    /// Track cues (memory cues, hot cues A–P, active loops).
    pub cues: Vec<Cue>,
    /// Optional loudness & `AutoGain` measurements.
    pub loudness: Option<LoudnessInfo>,
    /// Nominal track tempo as `BPM * 100` (e.g. `12800` for `128.00` BPM).
    pub original_bpm_x100: u16,
    /// Per-track quantize override (`djmdContent.DisableQuantize`).
    pub disable_quantize: bool,
    /// Pre-computed `1/150s`-aligned Auto Cue frame index.
    pub auto_cue_frame: usize,
}

/// Metadata and analysis options bundled when constructing a [`DeckTrackData`] snapshot.
#[derive(Debug, Clone, Default)]
pub struct DeckTrackOptions {
    /// Optional chronologically sorted beatgrid (`PQTZ`/`PQT2`).
    pub beat_grid: Option<BeatGrid>,
    /// Track cues (memory cues, hot cues A–P, active loops).
    pub cues: Vec<Cue>,
    /// Optional loudness & `AutoGain` measurements.
    pub loudness: Option<LoudnessInfo>,
    /// Optional nominal track tempo as `BPM * 100`.
    pub original_bpm_x100: Option<u16>,
    /// Per-track quantize override (`djmdContent.DisableQuantize`).
    pub disable_quantize: bool,
    /// Auto Cue mode evaluated on the decoded PCM.
    pub auto_cue_mode: AutoCueMode,
}

impl DeckTrackData {
    /// Builds an immutable [`DeckTrackData`] snapshot off the audio thread, computing Auto Cue
    /// alignment and resolving default BPM from the beatgrid if unspecified.
    #[must_use]
    pub fn from_pcm(
        track_id: TrackId,
        pcm: Arc<DecodedTrackPcm>,
        options: DeckTrackOptions,
    ) -> Self {
        let resolved_bpm = options
            .original_bpm_x100
            .filter(|&b| b > 0)
            .or_else(|| {
                options
                    .beat_grid
                    .as_ref()
                    .and_then(BeatGrid::average_bpm_x100)
            })
            .or(pcm.metadata.tags.bpm_x100)
            .unwrap_or(12_000);

        let auto_cue_frame = compute_auto_cue_frame(
            &pcm.left,
            &pcm.right,
            pcm.sample_rate_hz(),
            options.beat_grid.as_ref(),
            options.auto_cue_mode,
        );

        Self {
            track_id,
            pcm,
            beat_grid: options.beat_grid,
            cues: options.cues,
            loudness: options.loudness,
            original_bpm_x100: resolved_bpm,
            disable_quantize: options.disable_quantize,
            auto_cue_frame,
        }
    }

    /// Returns the total stereo frame count in the loaded PCM buffer.
    #[must_use]
    pub fn duration_frames(&self) -> u64 {
        self.pcm.frames() as u64
    }

    /// Returns the loaded PCM sample rate in Hz.
    #[must_use]
    pub fn sample_rate_hz(&self) -> u32 {
        self.pcm.sample_rate_hz()
    }

    /// Returns the beatgrid entries slice (empty if no beatgrid is loaded).
    #[must_use]
    pub fn beat_entries(&self) -> &[BeatEntry] {
        self.beat_grid
            .as_ref()
            .map_or(&[], |grid| grid.entries.as_slice())
    }
}

/// Fixed-size `Copy` cue/loop representation stored inline on the audio thread (zero allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeCue {
    /// Cue or loop-in sample frame index.
    pub in_frame: u64,
    /// Optional loop-out sample frame index (`None` for point cues).
    pub out_frame: Option<u64>,
    /// Whether this memory loop auto-engages on forward edge crossing (`Kind == 4`).
    pub is_active_loop: bool,
    /// Optional rational beat-loop length (`1/16`..`32` beats).
    pub loop_fraction: Option<LoopFraction>,
}

impl RuntimeCue {
    /// Creates a single-point [`RuntimeCue`].
    #[must_use]
    pub const fn point(in_frame: u64) -> Self {
        Self {
            in_frame,
            out_frame: None,
            is_active_loop: false,
            loop_fraction: None,
        }
    }

    /// Creates a loop [`RuntimeCue`].
    #[must_use]
    pub const fn loop_cue(
        in_frame: u64,
        out_frame: u64,
        is_active_loop: bool,
        loop_fraction: Option<LoopFraction>,
    ) -> Self {
        Self {
            in_frame,
            out_frame: Some(out_frame),
            is_active_loop,
            loop_fraction,
        }
    }

    /// Converts a core [`Cue`] timestamp into frame coordinates for `sample_rate_hz`.
    #[must_use]
    pub fn from_core_cue(cue: &Cue, sample_rate_hz: u32, max_frame: u64) -> Self {
        let in_frame = us_to_frame(cue.in_timestamp_us(), sample_rate_hz).min(max_frame);
        let out_frame = cue
            .out_timestamp_us()
            .map(|us| us_to_frame(us, sample_rate_hz).min(max_frame))
            .filter(|&out| out > in_frame);
        Self {
            in_frame,
            out_frame,
            is_active_loop: cue.is_active_loop && out_frame.is_some(),
            loop_fraction: cue.loop_fraction,
        }
    }
}

/// Active or remembered loop bounds on a deck.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopRegion {
    /// Loop start frame (inclusive).
    pub in_frame: u64,
    /// Loop end frame (exclusive wrap boundary, strictly `> in_frame`).
    pub out_frame: u64,
    /// Optional rational beat-loop length.
    pub fraction: Option<LoopFraction>,
}

impl LoopRegion {
    /// Returns the loop length in PCM frames.
    #[must_use]
    pub const fn len_frames(self) -> u64 {
        self.out_frame.saturating_sub(self.in_frame)
    }

    /// Converts `(in_frame, out_frame)` into `usize` bounds for sample-accurate loop interpolation.
    #[must_use]
    pub fn as_usize_bounds(self) -> Option<(usize, usize)> {
        let i = usize::try_from(self.in_frame).ok()?;
        let o = usize::try_from(self.out_frame).ok()?;
        (o > i).then_some((i, o))
    }
}

/// Converts a microsecond timestamp to an integer frame index at `sample_rate_hz`.
#[inline]
#[must_use]
pub fn us_to_frame(time_us: u64, sample_rate_hz: u32) -> u64 {
    if sample_rate_hz == 0 {
        return 0;
    }
    let sr = u128::from(sample_rate_hz);
    let num = u128::from(time_us).saturating_mul(sr) + 500_000;
    let frames = num / 1_000_000;
    u64::try_from(frames).unwrap_or(u64::MAX)
}

/// Converts a frame index at `sample_rate_hz` to milliseconds (`u32`, saturating).
#[inline]
#[must_use]
pub fn frame_to_ms(frame: u64, sample_rate_hz: u32) -> u32 {
    if sample_rate_hz == 0 {
        return 0;
    }
    let ms = frame
        .saturating_mul(1_000)
        .saturating_add(u64::from(sample_rate_hz) / 2)
        / u64::from(sample_rate_hz);
    u32::try_from(ms).unwrap_or(u32::MAX)
}

/// Exact rekordbox `ActiveLoopBehavior::doActiveLoopIfNeeded` edge-trigger predicate:
/// returns `true` iff `prev_pos < in_frame && in_frame <= curr_pos && curr_pos <= out_frame`.
#[inline]
#[must_use]
pub fn should_trigger_active_loop(
    prev_pos: f64,
    curr_pos: f64,
    in_frame: u64,
    out_frame: u64,
) -> bool {
    if out_frame <= in_frame || !prev_pos.is_finite() || !curr_pos.is_finite() {
        return false;
    }
    #[allow(clippy::cast_precision_loss)]
    let in_f = in_frame as f64;
    #[allow(clippy::cast_precision_loss)]
    let out_f = out_frame as f64;
    prev_pos < in_f && in_f <= curr_pos && curr_pos <= out_f
}

/// Halves a [`LoopFraction`] down to a minimum of `1/16` beat.
#[must_use]
pub const fn halve_loop_fraction(frac: LoopFraction) -> LoopFraction {
    if frac.numerator >= 2 && frac.numerator.is_multiple_of(2) {
        LoopFraction {
            numerator: frac.numerator / 2,
            denominator: frac.denominator,
        }
    } else if frac.denominator < 16 {
        LoopFraction {
            numerator: frac.numerator,
            denominator: frac.denominator * 2,
        }
    } else {
        LoopFraction::SIXTEENTH
    }
}

/// Doubles a [`LoopFraction`] up to a maximum of `64` beats.
#[must_use]
pub const fn double_loop_fraction(frac: LoopFraction) -> LoopFraction {
    if frac.denominator >= 2 && frac.denominator.is_multiple_of(2) {
        LoopFraction {
            numerator: frac.numerator,
            denominator: frac.denominator / 2,
        }
    } else if frac.numerator < 64 {
        let next = frac.numerator.saturating_mul(2);
        LoopFraction {
            numerator: if next > 64 { 64 } else { next },
            denominator: frac.denominator,
        }
    } else {
        LoopFraction {
            numerator: 64,
            denominator: 1,
        }
    }
}

/// Full real-time state of a single DJ deck (transport, cues, loops, pitch, Key Lock, EQ strip).
#[derive(Debug)]
pub struct DeckState {
    track: Option<Arc<DeckTrackData>>,
    playhead: f64,
    prev_playhead: f64,
    playing: bool,
    cue_previewing: bool,
    cue_point_frame: u64,
    /// Pitch, tempo range, momentary bend, reverse, and Key Lock state.
    pub pitch: PitchState,
    /// Per-deck 44.1 kHz beatgrid quantize policy.
    pub quantize_policy: QuantizePolicy,
    /// Global toggle enabling automatic engagement of Active Loops on edge crossing.
    pub active_loop_play_enabled: bool,
    active_loop: Option<LoopRegion>,
    last_loop: Option<LoopRegion>,
    manual_loop_in: Option<u64>,
    hot_cues: [Option<RuntimeCue>; MAX_HOT_CUES],
    memory_cues: [Option<RuntimeCue>; MAX_RUNTIME_MEMORY_CUES],
    memory_cue_count: usize,
    wsola: WsolaTimeStretcher,
    /// Per-deck Trim + `AutoGain` + 3-Band Isolator + Fader + VU strip.
    pub strip: DeckChannelStrip,
}

impl DeckState {
    /// Pre-allocates all deck DSP and WSOLA buffers once for `output_sample_rate_hz`.
    #[must_use]
    pub fn new(output_sample_rate_hz: u32) -> Self {
        Self {
            track: None,
            playhead: 0.0,
            prev_playhead: 0.0,
            playing: false,
            cue_previewing: false,
            cue_point_frame: 0,
            pitch: PitchState::default(),
            quantize_policy: QuantizePolicy::default(),
            active_loop_play_enabled: true,
            active_loop: None,
            last_loop: None,
            manual_loop_in: None,
            hot_cues: [None; MAX_HOT_CUES],
            memory_cues: [None; MAX_RUNTIME_MEMORY_CUES],
            memory_cue_count: 0,
            wsola: WsolaTimeStretcher::new(),
            strip: DeckChannelStrip::new(output_sample_rate_hz),
        }
    }

    /// Loads a new track into this deck, returning any previously loaded `Arc<DeckTrackData>` so
    /// the caller can send it to the control thread for off-thread deallocation.
    pub fn load_track(&mut self, data: Arc<DeckTrackData>) -> Option<Arc<DeckTrackData>> {
        let auto_cue = data.auto_cue_frame as u64;
        let max_frame = data.duration_frames();
        let auto_gain_db = data.loudness.map_or(0.0, |l| l.auto_gain_db);
        self.strip.set_auto_gain_db(auto_gain_db);
        self.strip.reset_dsp();
        self.wsola.reset();

        self.populate_runtime_cues(&data);

        let clamped_cue = auto_cue.min(max_frame.saturating_sub(1));
        #[allow(clippy::cast_precision_loss)]
        let cue_f = clamped_cue as f64;
        self.playhead = cue_f;
        self.prev_playhead = cue_f;
        self.cue_point_frame = clamped_cue;
        self.playing = false;
        self.cue_previewing = false;
        self.active_loop = None;
        self.last_loop = None;
        self.manual_loop_in = None;

        self.track.replace(data)
    }

    /// Unloads the current track without dropping it on the audio thread.
    pub fn unload_track(&mut self) -> Option<Arc<DeckTrackData>> {
        self.playing = false;
        self.cue_previewing = false;
        self.playhead = 0.0;
        self.prev_playhead = 0.0;
        self.cue_point_frame = 0;
        self.active_loop = None;
        self.last_loop = None;
        self.manual_loop_in = None;
        self.hot_cues = [None; MAX_HOT_CUES];
        self.memory_cues = [None; MAX_RUNTIME_MEMORY_CUES];
        self.memory_cue_count = 0;
        self.wsola.reset();
        self.strip.reset_dsp();
        self.track.take()
    }

    /// Hot-swaps track metadata/cues/beatgrid while preserving current playhead and playback state.
    /// Returns the previous `Arc<DeckTrackData>` for off-thread retirement.
    pub fn update_track_data(&mut self, data: Arc<DeckTrackData>) -> Option<Arc<DeckTrackData>> {
        let max_frame = data.duration_frames();
        if let Some(loudness) = data.loudness {
            self.strip.set_auto_gain_db(loudness.auto_gain_db);
        }
        self.populate_runtime_cues(&data);
        #[allow(clippy::cast_precision_loss)]
        let max_f = max_frame.saturating_sub(1) as f64;
        self.playhead = self.playhead.clamp(0.0, max_f);
        self.prev_playhead = self.playhead;
        self.track.replace(data)
    }

    /// Populates fixed-size inline hot-cue and memory-cue arrays with zero heap allocations.
    fn populate_runtime_cues(&mut self, data: &DeckTrackData) {
        self.hot_cues = [None; MAX_HOT_CUES];
        self.memory_cues = [None; MAX_RUNTIME_MEMORY_CUES];
        self.memory_cue_count = 0;

        let sr = data.sample_rate_hz();
        let max_frame = data.duration_frames();
        for cue in &data.cues {
            let rc = RuntimeCue::from_core_cue(cue, sr, max_frame);
            match cue.slot {
                CueSlot::Hot(idx) => {
                    let slot = usize::from(idx);
                    if slot < MAX_HOT_CUES {
                        self.hot_cues[slot] = Some(rc);
                    }
                }
                CueSlot::Memory => {
                    self.insert_memory_cue_sorted(rc);
                }
            }
        }
    }

    fn insert_memory_cue_sorted(&mut self, cue: RuntimeCue) {
        if self.memory_cue_count >= MAX_RUNTIME_MEMORY_CUES {
            return;
        }
        let mut insert_at = self.memory_cue_count;
        for (i, slot) in self
            .memory_cues
            .iter()
            .enumerate()
            .take(self.memory_cue_count)
        {
            if let Some(existing) = *slot
                && cue.in_frame < existing.in_frame
            {
                insert_at = i;
                break;
            }
        }
        for i in (insert_at..self.memory_cue_count).rev() {
            self.memory_cues[i + 1] = self.memory_cues[i];
        }
        self.memory_cues[insert_at] = Some(cue);
        self.memory_cue_count += 1;
    }

    /// Returns `true` if a track is currently loaded on this deck.
    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        self.track.is_some()
    }

    /// Returns `true` if the deck is currently playing.
    #[must_use]
    pub const fn is_playing(&self) -> bool {
        self.playing
    }

    /// Returns the current integer sample frame position.
    #[must_use]
    pub fn sample_pos(&self) -> u64 {
        if !self.playhead.is_finite() || self.playhead < 0.0 {
            return 0;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            self.playhead.floor() as u64
        }
    }

    /// Returns the total frame count of the loaded track (`0` if empty).
    #[must_use]
    pub fn duration_frames(&self) -> u64 {
        self.track.as_ref().map_or(0, |t| t.duration_frames())
    }

    /// Returns the loaded track sample rate (`0` if empty).
    #[must_use]
    pub fn track_sample_rate_hz(&self) -> u32 {
        self.track.as_ref().map_or(0, |t| t.sample_rate_hz())
    }

    /// Returns the loaded track's original BPM (`bpm_x100`) at the current position.
    #[must_use]
    pub fn original_bpm_x100(&self) -> u16 {
        let Some(track) = &self.track else {
            return 0;
        };
        instantaneous_bpm_x100(
            self.sample_pos(),
            track.sample_rate_hz(),
            track.beat_entries(),
            track.original_bpm_x100,
        )
    }

    /// Returns the deck's effective tempo (`original_bpm_x100 * tempo_ratio`).
    #[must_use]
    pub fn effective_bpm_x100(&self) -> u16 {
        self.pitch.effective_bpm_x100(self.original_bpm_x100())
    }

    /// Returns the current CDJ Cue point frame index.
    #[must_use]
    pub const fn cue_point_frame(&self) -> u64 {
        self.cue_point_frame
    }

    /// Returns the currently active loop region, if any.
    #[must_use]
    pub const fn active_loop(&self) -> Option<LoopRegion> {
        self.active_loop
    }

    /// Returns the populated hot cue in `slot` (`0..=15`), if any.
    #[must_use]
    pub fn hot_cue(&self, slot: u8) -> Option<RuntimeCue> {
        self.hot_cues.get(usize::from(slot)).copied().flatten()
    }

    /// Starts or resumes playback (latching out of momentary CDJ Cue preview if held).
    pub fn play(&mut self) {
        if self.track.is_some() {
            self.playing = true;
            self.cue_previewing = false;
        }
    }

    /// Pauses playback.
    pub fn pause(&mut self) {
        self.playing = false;
        self.cue_previewing = false;
    }

    /// Toggles Play/Pause.
    pub fn toggle_play(&mut self) {
        if self.playing {
            self.pause();
        } else {
            self.play();
        }
    }

    /// Handles CDJ-style Cue button press:
    /// - While playing: jumps immediately to `cue_point_frame` and pauses.
    /// - While paused at `cue_point_frame`: starts momentary audition playback while held.
    /// - While paused elsewhere: sets `cue_point_frame` to the (quantized) current position.
    pub fn cue_press(&mut self) {
        if self.track.is_none() {
            return;
        }
        if self.playing {
            self.jump_to_frame(self.cue_point_frame);
            self.playing = false;
            self.cue_previewing = false;
        } else {
            let curr = self.sample_pos();
            if curr == self.cue_point_frame {
                self.playing = true;
                self.cue_previewing = true;
            } else {
                let snapped = self.quantize_for_domain(curr, QuantizeDomain::CueLoopCall);
                self.cue_point_frame = snapped;
                self.jump_to_frame(snapped);
            }
        }
    }

    /// Handles CDJ-style Cue button release: if momentary previewing (and not latched with Play),
    /// returns to `cue_point_frame` and pauses.
    pub fn cue_release(&mut self) {
        if self.cue_previewing {
            self.jump_to_frame(self.cue_point_frame);
            self.playing = false;
            self.cue_previewing = false;
        }
    }

    /// Seeks immediately to `frame` (clamped to track bounds), resetting WSOLA cleanly.
    pub fn seek_frame(&mut self, frame: u64) {
        let clamped = frame.min(self.duration_frames().saturating_sub(1));
        self.jump_to_frame(clamped);
    }

    /// Enables or disables Key Lock (Master Tempo), resetting WSOLA on transition.
    pub fn set_key_lock(&mut self, enabled: bool) {
        if self.pitch.key_lock != enabled {
            self.pitch.key_lock = enabled;
            self.wsola.reset();
        }
    }

    /// Enables or disables reverse playback, resetting WSOLA cleanly.
    pub fn set_reverse(&mut self, enabled: bool) {
        if self.pitch.reverse != enabled {
            self.pitch.reverse = enabled;
            self.wsola.reset();
        }
    }

    /// Triggers Hot Cue pad `slot` (`0..=15`, pads A–P):
    /// - If populated: jumps to exact `in_frame` (and engages loop if it is a Hot Loop) and plays.
    /// - If empty: stores a new Hot Cue at the current position (quantized via `HotCue` domain).
    pub fn trigger_hot_cue(&mut self, slot: u8) {
        let idx = usize::from(slot);
        if idx >= MAX_HOT_CUES || self.track.is_none() {
            return;
        }
        if let Some(cue) = self.hot_cues[idx] {
            self.jump_to_frame(cue.in_frame);
            if let Some(out_frame) = cue.out_frame
                && out_frame > cue.in_frame
            {
                let region = LoopRegion {
                    in_frame: cue.in_frame,
                    out_frame,
                    fraction: cue.loop_fraction,
                };
                self.active_loop = Some(region);
                self.last_loop = Some(region);
            } else {
                self.active_loop = None;
            }
            self.playing = true;
            self.cue_previewing = false;
        } else {
            let target = self.quantize_for_domain(self.sample_pos(), QuantizeDomain::HotCue);
            self.hot_cues[idx] = Some(RuntimeCue::point(target));
        }
    }

    /// Sets Hot Cue pad `slot` (`0..=15`) at `frame_override` or the current quantized playhead.
    pub fn set_hot_cue(&mut self, slot: u8, frame_override: Option<u64>) {
        let idx = usize::from(slot);
        if idx >= MAX_HOT_CUES || self.track.is_none() {
            return;
        }
        let max_frame = self.duration_frames().saturating_sub(1);
        let target = match frame_override {
            Some(f) => f.min(max_frame),
            None => self.quantize_for_domain(self.sample_pos(), QuantizeDomain::HotCue),
        };
        self.hot_cues[idx] = Some(RuntimeCue::point(target));
    }

    /// Sets a Hot Loop in pad `slot` (`0..=15`).
    pub fn set_hot_loop(
        &mut self,
        slot: u8,
        in_frame: u64,
        out_frame: u64,
        fraction: Option<LoopFraction>,
    ) {
        let idx = usize::from(slot);
        let max_frame = self.duration_frames();
        if idx >= MAX_HOT_CUES || max_frame == 0 {
            return;
        }
        let clamped_in = in_frame.min(max_frame.saturating_sub(1));
        let clamped_out = out_frame.min(max_frame);
        if clamped_out > clamped_in {
            self.hot_cues[idx] = Some(RuntimeCue::loop_cue(
                clamped_in,
                clamped_out,
                false,
                fraction,
            ));
        }
    }

    /// Deletes Hot Cue pad `slot` (`0..=15`).
    pub fn delete_hot_cue(&mut self, slot: u8) {
        let idx = usize::from(slot);
        if idx < MAX_HOT_CUES {
            self.hot_cues[idx] = None;
        }
    }

    /// Stores a Memory Cue (or Memory Loop if a loop is currently active) at the current position.
    pub fn set_memory_cue(&mut self, as_active_loop: bool) {
        if self.track.is_none() {
            return;
        }
        let cue = if let Some(region) = self.active_loop {
            RuntimeCue::loop_cue(
                region.in_frame,
                region.out_frame,
                as_active_loop,
                region.fraction,
            )
        } else {
            let pos = self.quantize_for_domain(self.sample_pos(), QuantizeDomain::CueLoopCall);
            RuntimeCue::point(pos)
        };
        self.insert_memory_cue_sorted(cue);
    }

    /// Deletes a Memory Cue by sorted index.
    pub fn delete_memory_cue(&mut self, index: usize) {
        if index >= self.memory_cue_count {
            return;
        }
        for i in index..self.memory_cue_count.saturating_sub(1) {
            self.memory_cues[i] = self.memory_cues[i + 1];
        }
        self.memory_cue_count = self.memory_cue_count.saturating_sub(1);
        self.memory_cues[self.memory_cue_count] = None;
    }

    /// Toggles whether memory cue at `index` is an edge-triggered Active Loop (requires a loop cue).
    pub fn set_memory_loop_active(&mut self, index: usize, active: bool) {
        if index < self.memory_cue_count
            && let Some(cue) = &mut self.memory_cues[index]
            && cue.out_frame.is_some()
        {
            cue.is_active_loop = active;
        }
    }

    /// Jumps to the next chronological Memory Cue after the current playhead.
    pub fn recall_next_memory_cue(&mut self) {
        let curr = self.sample_pos();
        for i in 0..self.memory_cue_count {
            if let Some(cue) = self.memory_cues[i]
                && cue.in_frame > curr
            {
                self.jump_to_frame(cue.in_frame);
                self.cue_point_frame = cue.in_frame;
                return;
            }
        }
    }

    /// Jumps to the previous chronological Memory Cue before the current playhead.
    pub fn recall_prev_memory_cue(&mut self) {
        let curr = self.sample_pos();
        for i in (0..self.memory_cue_count).rev() {
            if let Some(cue) = self.memory_cues[i]
                && cue.in_frame < curr
            {
                self.jump_to_frame(cue.in_frame);
                self.cue_point_frame = cue.in_frame;
                return;
            }
        }
    }

    /// Engages a Beat Loop (`1/16`..`32` beats via [`LoopFraction`]) starting from the current
    /// playhead (quantized with `QuantizeDomain::BeatLoop`).
    pub fn trigger_beat_loop(&mut self, fraction: LoopFraction) {
        let Some(track) = &self.track else {
            return;
        };
        if fraction.denominator == 0 || fraction.numerator == 0 {
            return;
        }
        let max_frame = track.duration_frames();
        if max_frame < 2 {
            return;
        }
        let in_frame = self.quantize_for_domain(self.sample_pos(), QuantizeDomain::BeatLoop);
        let out_frame = offset_frame_by_beats(
            in_frame,
            fraction.beats(),
            track.sample_rate_hz(),
            max_frame,
            track.beat_entries(),
            track.original_bpm_x100,
        );
        if out_frame > in_frame {
            let region = LoopRegion {
                in_frame,
                out_frame,
                fraction: Some(fraction),
            };
            self.active_loop = Some(region);
            self.last_loop = Some(region);
        }
    }

    /// Marks the manual Loop In point at the current playhead (quantized with `BeatLoop`).
    pub fn set_manual_loop_in(&mut self) {
        if self.track.is_none() {
            return;
        }
        let pos = self.quantize_for_domain(self.sample_pos(), QuantizeDomain::BeatLoop);
        self.manual_loop_in = Some(pos);
    }

    /// Closes a manual loop at the current playhead (quantized with `BeatLoop`) and engages it.
    pub fn set_manual_loop_out(&mut self) {
        let Some(in_frame) = self.manual_loop_in else {
            return;
        };
        if self.track.is_none() {
            return;
        }
        let out_frame = self.quantize_for_domain(self.sample_pos(), QuantizeDomain::BeatLoop);
        if out_frame > in_frame {
            let region = LoopRegion {
                in_frame,
                out_frame,
                fraction: None,
            };
            self.active_loop = Some(region);
            self.last_loop = Some(region);
        }
    }

    /// Halves the currently active loop length (minimum 16 frames / `1/16` beat).
    pub fn halve_loop(&mut self) {
        let Some(mut region) = self.active_loop else {
            return;
        };
        let half_len = (region.len_frames() / 2).max(16);
        region.out_frame = region.in_frame.saturating_add(half_len);
        region.fraction = region.fraction.map(halve_loop_fraction);
        if self.sample_pos() >= region.out_frame {
            self.jump_to_frame(region.in_frame);
        }
        self.active_loop = Some(region);
        self.last_loop = Some(region);
    }

    /// Doubles the currently active loop length (clamped to track duration / `64` beats).
    pub fn double_loop(&mut self) {
        let Some(mut region) = self.active_loop else {
            return;
        };
        let max_frame = self.duration_frames();
        let doubled = region
            .in_frame
            .saturating_add(region.len_frames().saturating_mul(2))
            .min(max_frame);
        if doubled > region.in_frame {
            region.out_frame = doubled;
            region.fraction = region.fraction.map(double_loop_fraction);
            self.active_loop = Some(region);
            self.last_loop = Some(region);
        }
    }

    /// Deactivates the currently active loop without re-triggering until playhead re-crosses `in`.
    pub fn exit_loop(&mut self) {
        if let Some(region) = self.active_loop.take() {
            self.last_loop = Some(region);
        }
    }

    /// Toggles Reloop / Exit Loop: exits if looping, or re-engages `last_loop` if inactive.
    pub fn reloop_exit(&mut self) {
        if self.active_loop.is_some() {
            self.exit_loop();
        } else if let Some(region) = self.last_loop {
            self.active_loop = Some(region);
            if self.sample_pos() >= region.out_frame || self.sample_pos() < region.in_frame {
                self.jump_to_frame(region.in_frame);
            }
        }
    }

    /// Jumps the playhead forward or backward by `beats` (e.g. `±0.25`..`±32.0`), quantized
    /// against `QuantizeDomain::BeatJump` if enabled.
    pub fn beat_jump(&mut self, beats: f64) {
        let Some(track) = &self.track else {
            return;
        };
        if !beats.is_finite() || beats == 0.0 {
            return;
        }
        let max_frame = track.duration_frames().saturating_sub(1);
        let raw_target = offset_frame_by_beats(
            self.sample_pos(),
            beats,
            track.sample_rate_hz(),
            max_frame,
            track.beat_entries(),
            track.original_bpm_x100,
        );
        let snapped = self.quantize_for_domain(raw_target, QuantizeDomain::BeatJump);
        self.jump_to_frame(snapped);
    }

    /// Renders a single stereo output frame for this deck (transport + active loop + resampler or
    /// WSOLA Key Lock + Trim/AutoGain + 3-Band EQ + channel fader + VU metering).
    ///
    /// **Strict real-time invariant:** zero heap allocation and zero deallocation.
    #[inline]
    pub fn render_sample(&mut self, output_sample_rate_hz: u32) -> (f32, f32) {
        let (raw_l, raw_r) = self.render_raw_deck_sample(output_sample_rate_hz);
        self.strip.process_stereo(raw_l, raw_r)
    }

    #[inline]
    fn render_raw_deck_sample(&mut self, output_sample_rate_hz: u32) -> (f32, f32) {
        if !self.playing {
            return (0.0, 0.0);
        }
        let Some(track) = &self.track else {
            return (0.0, 0.0);
        };
        let frames = track.pcm.frames();
        if frames == 0 {
            self.playing = false;
            return (0.0, 0.0);
        }

        let track_sr = track.sample_rate_hz();
        let loop_bounds = self.active_loop.and_then(LoopRegion::as_usize_bounds);
        let left = &track.pcm.left[..frames];
        let right = &track.pcm.right[..frames];

        let (sample_l, sample_r) = if self.pitch.key_lock {
            let pitch_step = if output_sample_rate_hz > 0 {
                f64::from(track_sr) / f64::from(output_sample_rate_hz)
            } else {
                1.0
            };
            self.wsola.next_frame(
                left,
                right,
                self.playhead,
                pitch_step,
                self.pitch.reverse,
                loop_bounds,
            )
        } else {
            resample_stereo_cubic(left, right, self.playhead, loop_bounds)
        };

        // Advance playhead and evaluate sample-accurate Active Loop edge-trigger + loop wrap.
        let step = self
            .pitch
            .signed_frame_step(track_sr, output_sample_rate_hz);
        let prev = self.playhead;
        let mut next = prev + step;

        // Exact edge-triggered Active Loop check (`prev < in && in <= curr && curr <= out`).
        if self.active_loop.is_none() && self.active_loop_play_enabled && step > 0.0 {
            for i in 0..self.memory_cue_count {
                if let Some(cue) = self.memory_cues[i]
                    && cue.is_active_loop
                    && let Some(out_frame) = cue.out_frame
                    && should_trigger_active_loop(prev, next, cue.in_frame, out_frame)
                {
                    let region = LoopRegion {
                        in_frame: cue.in_frame,
                        out_frame,
                        fraction: cue.loop_fraction,
                    };
                    self.active_loop = Some(region);
                    self.last_loop = Some(region);
                    break;
                }
            }
        }

        // Loop boundary wrap.
        if let Some(region) = self.active_loop {
            #[allow(clippy::cast_precision_loss)]
            let in_f = region.in_frame as f64;
            #[allow(clippy::cast_precision_loss)]
            let out_f = region.out_frame as f64;
            let span = out_f - in_f;
            if span > 0.0 {
                if !self.pitch.reverse && next >= out_f {
                    next = in_f + (next - out_f).rem_euclid(span);
                    self.prev_playhead = next;
                    self.playhead = next;
                    return (sample_l, sample_r);
                } else if self.pitch.reverse && next < in_f {
                    next = in_f + (next - in_f).rem_euclid(span);
                    self.prev_playhead = next;
                    self.playhead = next;
                    return (sample_l, sample_r);
                }
            }
        }

        // End-of-track / start-of-track clamp & auto-stop.
        #[allow(clippy::cast_precision_loss)]
        let max_pos = frames as f64;
        if next >= max_pos {
            #[allow(clippy::cast_precision_loss)]
            let end_f = frames.saturating_sub(1) as f64;
            self.prev_playhead = end_f;
            self.playhead = end_f;
            self.playing = false;
            self.cue_previewing = false;
        } else if next < 0.0 {
            self.prev_playhead = 0.0;
            self.playhead = 0.0;
            self.playing = false;
            self.cue_previewing = false;
        } else {
            self.prev_playhead = prev;
            self.playhead = next;
        }

        (sample_l, sample_r)
    }

    fn jump_to_frame(&mut self, target_frame: u64) {
        let clamped = target_frame.min(self.duration_frames().saturating_sub(1));
        #[allow(clippy::cast_precision_loss)]
        let pos = clamped as f64;
        self.playhead = pos;
        self.prev_playhead = pos;
        self.wsola.reset();
    }

    fn quantize_for_domain(&self, frame: u64, domain: QuantizeDomain) -> u64 {
        let Some(track) = &self.track else {
            return frame;
        };
        quantize_frame(
            frame,
            domain,
            QuantizeFrameContext {
                deck_sample_rate_hz: track.sample_rate_hz(),
                max_frame: track.duration_frames().saturating_sub(1),
                entries: track.beat_entries(),
                policy: &self.quantize_policy,
                reverse: self.pitch.reverse,
                track_disable_quantize: track.disable_quantize,
            },
        )
    }
}
