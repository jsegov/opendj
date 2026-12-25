//! Lock-free 120 fps playhead, loop, BPM, mixer, beat-phase, automation, and VU telemetry.
//!
//! Architecture:
//! - Implemented as a **100% safe, zero-allocation atomic seqlock** (`AtomicTelemetrySlot`):
//!   - Every field is stored in dedicated `AtomicU64` / `AtomicU32` registers guarded by an
//!     Acquire/Release monotonic `version: AtomicU64`.
//!   - The real-time audio thread is strictly **wait-free** (never blocks, never spins, never
//!     allocates).
//!   - Readers (UI / Tauri 120 fps binary playhead channel / voice snapshot builder) obtain
//!     torn-read-free consistent [`EngineTelemetrySnapshot`]s without mutexes or `unsafe` code.
//! - Encodes both the canonical **`280`-byte `ODJT` V2** little-endian wire frame
//!   ([`EngineTelemetrySnapshot::to_binary_frame_v2`] / [`TelemetryReader::binary_frame_v2`]) and
//!   the legacy **`152`-byte V1** frame ([`EngineTelemetrySnapshot::to_binary_frame`] /
//!   [`TelemetryReader::binary_frame`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

use opendj_core::AutomationGroupId;
use serde::{Deserialize, Serialize};

/// Four-byte magic prefix for versioned `ODJT` binary telemetry frames (`*b"ODJT"`).
pub const TELEMETRY_MAGIC: [u8; 4] = *b"ODJT";

/// Canonical `ODJT` V2 wire version (`2`).
pub const TELEMETRY_VERSION_V2: u16 = 2;

/// Alias for [`TELEMETRY_VERSION_V2`] matching frontend `ODJT_VERSION`.
pub const ODJT_VERSION: u16 = TELEMETRY_VERSION_V2;

/// Fixed byte size of the legacy V1 little-endian binary telemetry frame (`24 + 64 + 64 = 152 B`).
pub const TELEMETRY_BINARY_FRAME_BYTES: usize = 152;

/// Alias for [`TELEMETRY_BINARY_FRAME_BYTES`] (`152` bytes).
pub const TELEMETRY_V1_FRAME_BYTES: usize = TELEMETRY_BINARY_FRAME_BYTES;

/// Canonical `ODJT` V2 binary telemetry frame size (`56 B` header + `112 B × 2` decks = `280 B`).
pub const TELEMETRY_BINARY_FRAME_V2_BYTES: usize = 280;

/// Alias for [`TELEMETRY_BINARY_FRAME_V2_BYTES`] (`280` bytes).
pub const TELEMETRY_FRAME_BYTES: usize = TELEMETRY_BINARY_FRAME_V2_BYTES;

/// Byte size of the `ODJT` V2 global header (`56 B`, 8-byte aligned).
pub const TELEMETRY_V2_HEADER_BYTES: u16 = 56;

/// Byte size of each `ODJT` V2 per-deck block (`112 B`, 8-byte aligned).
pub const TELEMETRY_V2_DECK_BYTES: u16 = 112;

/// Sentinel value encoding `Option::<u32>::None` inside atomic/binary loop and beat-index fields.
const U32_NONE: u32 = u32::MAX;

/// Sentinel value encoding `Option::<u64>::None` inside atomic/binary scheduled-frame fields.
const U64_NONE: u64 = u64::MAX;

/// Per-deck telemetry flag bits (`+56..60`).
const FLAG_PLAYING: u32 = 1 << 0;
const FLAG_LOOP_ACTIVE: u32 = 1 << 1;
const FLAG_TRACK_LOADED: u32 = 1 << 2;
const FLAG_KEY_LOCK: u32 = 1 << 3;
const FLAG_REVERSE: u32 = 1 << 4;
const FLAG_QUANTIZE_ENABLED: u32 = 1 << 5;
const FLAG_EQ_LOW_KILL: u32 = 1 << 6;
const FLAG_EQ_MID_KILL: u32 = 1 << 7;
const FLAG_EQ_HIGH_KILL: u32 = 1 << 8;
const FLAG_SYNC_LOCKED: u32 = 1 << 9;
const FLAG_SYNC_ALIGN_DOWNBEAT: u32 = 1 << 10;
const FLAG_AUTO_GAIN_ENABLED: u32 = 1 << 11;

/// Master telemetry flag bits (`44..48` upper half).
const MASTER_FLAG_XFADER_AUTO: u32 = 1 << 16;
const MASTER_FLAG_MASTER_GAIN_AUTO: u32 = 1 << 17;
const MASTER_FLAG_MONITOR_DUCK_ACTIVE: u32 = 1 << 18;
const MASTER_FLAG_UNDO_AVAILABLE: u32 = 1 << 19;

/// Secondary deck telemetry flags (Key Lock, reverse playback, quantize enabled).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeckPlaybackFlags {
    /// Whether Key Lock (Master Tempo) is active.
    pub key_lock: bool,
    /// Whether reverse playback is active.
    pub reverse: bool,
    /// Whether master deck quantize is enabled.
    pub quantize_enabled: bool,
}

/// Real-time per-deck telemetry snapshot published by the audio callback.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DeckTelemetry {
    /// Current playhead sample frame index within the loaded track PCM.
    pub sample_pos: u64,
    /// Total stereo PCM frame count of the loaded track (`0` when unloaded).
    pub duration_frames: u64,
    /// Loaded track PCM sample rate in Hz (`0` when unloaded).
    pub sample_rate_hz: u32,
    /// Current effective tempo as `BPM * 100` (`original_bpm_x100 * playback_rate`).
    pub effective_bpm_x100: u16,
    /// Original track tempo at the current beatgrid position as `BPM * 100`.
    pub original_bpm_x100: u16,
    /// Current tempo multiplier (`1.0` = 0% pitch).
    pub playback_rate: f64,
    /// Whether this deck is actively playing.
    pub playing: bool,
    /// Active loop start time in milliseconds, if a loop is engaged.
    pub active_loop_in_ms: Option<u32>,
    /// Active loop end time in milliseconds, if a loop is engaged.
    pub active_loop_out_ms: Option<u32>,
    /// Whether a loop is currently engaged on this deck.
    pub loop_active: bool,
    /// Current CDJ Cue point frame index.
    pub cue_point_frame: u64,
    /// Post-fader left-channel peak VU level (`0.0..=1.0+`).
    pub vu_left: f32,
    /// Post-fader right-channel peak VU level (`0.0..=1.0+`).
    pub vu_right: f32,
    /// Whether a track is loaded on this deck.
    pub track_loaded: bool,
    /// Secondary playback mode flags (`key_lock`, `reverse`, `quantize_enabled`).
    pub flags: DeckPlaybackFlags,
    /// Hardware/host monotonic output timestamp in nanoseconds.
    pub host_timestamp_ns: u64,
    /// Low EQ band kill switch active (`V2` `flags` bit 6).
    pub eq_low_kill: bool,
    /// Mid EQ band kill switch active (`V2` `flags` bit 7).
    pub eq_mid_kill: bool,
    /// High EQ band kill switch active (`V2` `flags` bit 8).
    pub eq_high_kill: bool,
    /// Continuous BPM/phase sync locked to the opposite deck (`V2` `flags` bit 9).
    pub sync_locked: bool,
    /// Continuous sync aligns 4-beat bar/downbeat phase (`V2` `flags` bit 10).
    pub sync_align_downbeat: bool,
    /// Per-deck `AutoGain` enabled (`V2` `flags` bit 11).
    pub auto_gain_enabled: bool,
    /// Bitmask of currently automated deck parameters (`b0..6`: `eq_low..pitch_ratio`).
    pub automated_param_mask: u32,
    /// Live post-automation Low isolator EQ gain in dB.
    pub eq_low_db: f32,
    /// Live post-automation Mid isolator EQ gain in dB.
    pub eq_mid_db: f32,
    /// Live post-automation High isolator EQ gain in dB.
    pub eq_high_db: f32,
    /// Live post-automation bipolar ZDF-SVF filter position (`[-1.0, +1.0]`).
    pub filter_position: f32,
    /// Live filter resonance `Q * 100` (e.g. `141` for `Q = sqrt(2)`).
    pub filter_q_x100: u16,
    /// Live post-automation channel fader (`[0.0, 1.0]`).
    pub fader: f32,
    /// Live post-automation input trim in dB (`[-24.0, +12.0]`).
    pub trim_db: f32,
    /// Fractional beat phase in `[0.0, 1.0)`.
    pub beat_phase: f32,
    /// Zero-based beatgrid index (`None` if no beatgrid).
    pub beat_index: Option<u32>,
    /// 1-based beat within the bar (`1..=4`, `0` if no beatgrid).
    pub beat_in_bar: u8,
    /// Beats per bar (`4` when beatgrid present, `0` if none).
    pub bar_beats: u8,
    /// Number of armed pending actions/ramps on this deck (capped at `64`).
    pub pending_action_count: u8,
    /// Active DJ automation group driving this deck (`0` = none; excludes `VOICE_DUCK_GROUP_ID`).
    pub active_automation_group: AutomationGroupId,
    /// Earliest armed `AtDeckFrame` on this deck (`None` -> `u64::MAX` in V2 wire frame).
    pub next_scheduled_frame: Option<u64>,
}

impl DeckTelemetry {
    /// Returns current playhead position in milliseconds (`0.0` if unloaded).
    #[must_use]
    pub fn position_ms(&self) -> f64 {
        if self.sample_rate_hz == 0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        {
            (self.sample_pos as f64) * 1_000.0 / f64::from(self.sample_rate_hz)
        }
    }

    /// Returns total track duration in milliseconds (`0.0` if unloaded).
    #[must_use]
    pub fn duration_ms(&self) -> f64 {
        if self.sample_rate_hz == 0 {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        {
            (self.duration_frames as f64) * 1_000.0 / f64::from(self.sample_rate_hz)
        }
    }

    const fn pack_flags_v1(&self) -> u32 {
        let mut bits = 0_u32;
        if self.playing {
            bits |= FLAG_PLAYING;
        }
        if self.loop_active {
            bits |= FLAG_LOOP_ACTIVE;
        }
        if self.track_loaded {
            bits |= FLAG_TRACK_LOADED;
        }
        if self.flags.key_lock {
            bits |= FLAG_KEY_LOCK;
        }
        if self.flags.reverse {
            bits |= FLAG_REVERSE;
        }
        if self.flags.quantize_enabled {
            bits |= FLAG_QUANTIZE_ENABLED;
        }
        bits
    }

    const fn pack_flags_v2(&self) -> u32 {
        let mut bits = self.pack_flags_v1();
        if self.eq_low_kill {
            bits |= FLAG_EQ_LOW_KILL;
        }
        if self.eq_mid_kill {
            bits |= FLAG_EQ_MID_KILL;
        }
        if self.eq_high_kill {
            bits |= FLAG_EQ_HIGH_KILL;
        }
        if self.sync_locked {
            bits |= FLAG_SYNC_LOCKED;
        }
        if self.sync_align_downbeat {
            bits |= FLAG_SYNC_ALIGN_DOWNBEAT;
        }
        if self.auto_gain_enabled {
            bits |= FLAG_AUTO_GAIN_ENABLED;
        }
        bits
    }

    const fn pack_bpms(&self) -> u32 {
        (self.effective_bpm_x100 as u32) | ((self.original_bpm_x100 as u32) << 16)
    }

    /// Packs `byte0 = ((bar_beats & 0x0F) << 4) | (beat_in_bar & 0x0F)`, `byte1 = pending_action_count`,
    /// `bytes2..4 = filter_q_x100`.
    const fn pack_beat_and_filter(&self) -> u32 {
        let byte0 = (((self.bar_beats & 0x0F) << 4) | (self.beat_in_bar & 0x0F)) as u32;
        let byte1 = (self.pending_action_count as u32) << 8;
        let hi16 = (self.filter_q_x100 as u32) << 16;
        byte0 | byte1 | hi16
    }

    fn write_binary_v1_64(&self, dst: &mut [u8]) {
        dst[0..8].copy_from_slice(&self.sample_pos.to_le_bytes());
        dst[8..16].copy_from_slice(&self.duration_frames.to_le_bytes());
        dst[16..24].copy_from_slice(&self.playback_rate.to_le_bytes());
        dst[24..32].copy_from_slice(&self.cue_point_frame.to_le_bytes());
        dst[32..36].copy_from_slice(&self.sample_rate_hz.to_le_bytes());
        dst[36..40].copy_from_slice(&self.pack_bpms().to_le_bytes());
        dst[40..44].copy_from_slice(&self.active_loop_in_ms.unwrap_or(U32_NONE).to_le_bytes());
        dst[44..48].copy_from_slice(&self.active_loop_out_ms.unwrap_or(U32_NONE).to_le_bytes());
        dst[48..52].copy_from_slice(&self.vu_left.to_le_bytes());
        dst[52..56].copy_from_slice(&self.vu_right.to_le_bytes());
        dst[56..60].copy_from_slice(&self.pack_flags_v1().to_le_bytes());
        dst[60..64].copy_from_slice(&0_u32.to_le_bytes());
    }

    fn write_binary_v2_112(&self, dst: &mut [u8]) {
        // Exact V1 prefix `+0..+60`.
        dst[0..8].copy_from_slice(&self.sample_pos.to_le_bytes());
        dst[8..16].copy_from_slice(&self.duration_frames.to_le_bytes());
        dst[16..24].copy_from_slice(&self.playback_rate.to_le_bytes());
        dst[24..32].copy_from_slice(&self.cue_point_frame.to_le_bytes());
        dst[32..36].copy_from_slice(&self.sample_rate_hz.to_le_bytes());
        dst[36..40].copy_from_slice(&self.pack_bpms().to_le_bytes());
        dst[40..44].copy_from_slice(&self.active_loop_in_ms.unwrap_or(U32_NONE).to_le_bytes());
        dst[44..48].copy_from_slice(&self.active_loop_out_ms.unwrap_or(U32_NONE).to_le_bytes());
        dst[48..52].copy_from_slice(&self.vu_left.to_le_bytes());
        dst[52..56].copy_from_slice(&self.vu_right.to_le_bytes());
        dst[56..60].copy_from_slice(&self.pack_flags_v2().to_le_bytes());
        // V2 extensions `+60..+112`.
        dst[60..64].copy_from_slice(&self.automated_param_mask.to_le_bytes());
        dst[64..68].copy_from_slice(&self.eq_low_db.to_le_bytes());
        dst[68..72].copy_from_slice(&self.eq_mid_db.to_le_bytes());
        dst[72..76].copy_from_slice(&self.eq_high_db.to_le_bytes());
        dst[76..80].copy_from_slice(&self.filter_position.to_le_bytes());
        dst[80..84].copy_from_slice(&self.fader.to_le_bytes());
        dst[84..88].copy_from_slice(&self.trim_db.to_le_bytes());
        dst[88..92].copy_from_slice(&self.beat_phase.to_le_bytes());
        dst[92..96].copy_from_slice(&self.beat_index.unwrap_or(U32_NONE).to_le_bytes());
        dst[96..100].copy_from_slice(&self.pack_beat_and_filter().to_le_bytes());
        dst[100..104].copy_from_slice(&self.active_automation_group.to_le_bytes());
        dst[104..112].copy_from_slice(&self.next_scheduled_frame.unwrap_or(U64_NONE).to_le_bytes());
    }
}

/// Complete dual-deck + master telemetry snapshot published on every audio render block.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct EngineTelemetrySnapshot {
    /// Deck A playhead, BPM, loop, cue, mixer, beat-phase, automation, and VU state.
    pub deck_a: DeckTelemetry,
    /// Deck B playhead, BPM, loop, cue, mixer, beat-phase, automation, and VU state.
    pub deck_b: DeckTelemetry,
    /// Master output left-channel peak VU level (`0.0..=1.0`).
    pub master_vu_left: f32,
    /// Master output right-channel peak VU level (`0.0..=1.0`).
    pub master_vu_right: f32,
    /// Current crossfader position in `[-1.0, 1.0]`.
    pub crossfader: f32,
    /// Audio engine output sample rate in Hz.
    pub output_sample_rate_hz: u32,
    /// Monotonic hardware/host output timestamp in nanoseconds.
    pub host_timestamp_ns: u64,
    /// Monotonic publish sequence counter.
    pub sequence: u64,
    /// Master output gain in dB (`[-60.0, +6.0]`).
    pub master_gain_db: f32,
    /// Monitor ducking attenuation in dB (`[-60.0, 0.0]`, Phase 3 PTT ducking).
    pub master_monitor_duck_db: f32,
    /// Active DJ automation group (`0` = none; excludes `VOICE_DUCK_GROUP_ID`).
    pub active_automation_group: AutomationGroupId,
    /// Count of active/armed non-voice ramps (`0..=32`).
    pub active_ramp_count: u8,
    /// Count of pending scheduled actions (`0..=32`).
    pub pending_action_count: u8,
    /// Whether the crossfader is currently driven by automation.
    pub crossfader_automated: bool,
    /// Whether master gain is currently driven by automation.
    pub master_gain_automated: bool,
    /// Whether monitor ducking is currently active.
    pub monitor_duck_active: bool,
    /// Whether at least one undo snapshot is available in the 32-slot RT undo ring.
    pub undo_available: bool,
    /// Monotonic automation state-change counter (trigger/complete/cancel/take-over/undo).
    pub automation_sequence: u32,
}

impl EngineTelemetrySnapshot {
    const fn pack_master_flags_and_counts(&self) -> u32 {
        let mut bits = (self.active_ramp_count as u32) | ((self.pending_action_count as u32) << 8);
        if self.crossfader_automated {
            bits |= MASTER_FLAG_XFADER_AUTO;
        }
        if self.master_gain_automated {
            bits |= MASTER_FLAG_MASTER_GAIN_AUTO;
        }
        if self.monitor_duck_active {
            bits |= MASTER_FLAG_MONITOR_DUCK_ACTIVE;
        }
        if self.undo_available {
            bits |= MASTER_FLAG_UNDO_AVAILABLE;
        }
        bits
    }

    /// Serializes this snapshot into the legacy `152`-byte little-endian V1 binary frame
    /// (zero heap allocation).
    #[must_use]
    pub fn to_binary_frame(&self) -> [u8; TELEMETRY_BINARY_FRAME_BYTES] {
        let mut out = [0_u8; TELEMETRY_BINARY_FRAME_BYTES];
        out[0..8].copy_from_slice(&self.host_timestamp_ns.to_le_bytes());
        out[8..12].copy_from_slice(&self.output_sample_rate_hz.to_le_bytes());
        out[12..16].copy_from_slice(&self.crossfader.to_le_bytes());
        out[16..20].copy_from_slice(&self.master_vu_left.to_le_bytes());
        out[20..24].copy_from_slice(&self.master_vu_right.to_le_bytes());
        self.deck_a.write_binary_v1_64(&mut out[24..88]);
        self.deck_b.write_binary_v1_64(&mut out[88..152]);
        out
    }

    /// Serializes this snapshot into the canonical **`280`-byte `ODJT` V2** little-endian binary
    /// frame (`56 B` header + `112 B` Deck A + `112 B` Deck B, 100% 8-byte aligned, zero alloc).
    #[must_use]
    pub fn to_binary_frame_v2(&self) -> [u8; TELEMETRY_BINARY_FRAME_V2_BYTES] {
        let mut out = [0_u8; TELEMETRY_BINARY_FRAME_V2_BYTES];
        let layout_meta =
            u32::from(TELEMETRY_V2_HEADER_BYTES) | (u32::from(TELEMETRY_V2_DECK_BYTES) << 16);

        out[0..4].copy_from_slice(&TELEMETRY_MAGIC);
        out[4..6].copy_from_slice(&TELEMETRY_VERSION_V2.to_le_bytes());
        #[allow(clippy::cast_possible_truncation)]
        out[6..8].copy_from_slice(&(TELEMETRY_BINARY_FRAME_V2_BYTES as u16).to_le_bytes());
        out[8..16].copy_from_slice(&self.host_timestamp_ns.to_le_bytes());
        out[16..20].copy_from_slice(&self.output_sample_rate_hz.to_le_bytes());
        out[20..24].copy_from_slice(&self.crossfader.to_le_bytes());
        out[24..28].copy_from_slice(&self.master_vu_left.to_le_bytes());
        out[28..32].copy_from_slice(&self.master_vu_right.to_le_bytes());
        out[32..36].copy_from_slice(&self.master_gain_db.to_le_bytes());
        out[36..40].copy_from_slice(&self.master_monitor_duck_db.to_le_bytes());
        out[40..44].copy_from_slice(&self.active_automation_group.to_le_bytes());
        out[44..48].copy_from_slice(&self.pack_master_flags_and_counts().to_le_bytes());
        out[48..52].copy_from_slice(&self.automation_sequence.to_le_bytes());
        out[52..56].copy_from_slice(&layout_meta.to_le_bytes());

        self.deck_a.write_binary_v2_112(&mut out[56..168]);
        self.deck_b.write_binary_v2_112(&mut out[168..280]);
        out
    }
}

#[derive(Debug, Default)]
struct AtomicDeckSlot {
    sample_pos: AtomicU64,
    duration_frames: AtomicU64,
    sample_rate_hz: AtomicU32,
    bpms_packed: AtomicU32,
    playback_rate_bits: AtomicU64,
    loop_in_ms: AtomicU32,
    loop_out_ms: AtomicU32,
    cue_point_frame: AtomicU64,
    vu_left_bits: AtomicU32,
    vu_right_bits: AtomicU32,
    flags: AtomicU32,
    automated_param_mask: AtomicU32,
    eq_low_db_bits: AtomicU32,
    eq_mid_db_bits: AtomicU32,
    eq_high_db_bits: AtomicU32,
    filter_position_bits: AtomicU32,
    fader_bits: AtomicU32,
    trim_db_bits: AtomicU32,
    beat_phase_bits: AtomicU32,
    beat_index: AtomicU32,
    beat_and_filter_packed: AtomicU32,
    active_automation_group: AtomicU32,
    next_scheduled_frame: AtomicU64,
}

impl AtomicDeckSlot {
    fn store_relaxed(&self, d: &DeckTelemetry) {
        self.sample_pos.store(d.sample_pos, Ordering::Relaxed);
        self.duration_frames
            .store(d.duration_frames, Ordering::Relaxed);
        self.sample_rate_hz
            .store(d.sample_rate_hz, Ordering::Relaxed);
        self.bpms_packed.store(d.pack_bpms(), Ordering::Relaxed);
        self.playback_rate_bits
            .store(d.playback_rate.to_bits(), Ordering::Relaxed);
        self.loop_in_ms
            .store(d.active_loop_in_ms.unwrap_or(U32_NONE), Ordering::Relaxed);
        self.loop_out_ms
            .store(d.active_loop_out_ms.unwrap_or(U32_NONE), Ordering::Relaxed);
        self.cue_point_frame
            .store(d.cue_point_frame, Ordering::Relaxed);
        self.vu_left_bits
            .store(d.vu_left.to_bits(), Ordering::Relaxed);
        self.vu_right_bits
            .store(d.vu_right.to_bits(), Ordering::Relaxed);
        self.flags.store(d.pack_flags_v2(), Ordering::Relaxed);
        self.automated_param_mask
            .store(d.automated_param_mask, Ordering::Relaxed);
        self.eq_low_db_bits
            .store(d.eq_low_db.to_bits(), Ordering::Relaxed);
        self.eq_mid_db_bits
            .store(d.eq_mid_db.to_bits(), Ordering::Relaxed);
        self.eq_high_db_bits
            .store(d.eq_high_db.to_bits(), Ordering::Relaxed);
        self.filter_position_bits
            .store(d.filter_position.to_bits(), Ordering::Relaxed);
        self.fader_bits.store(d.fader.to_bits(), Ordering::Relaxed);
        self.trim_db_bits
            .store(d.trim_db.to_bits(), Ordering::Relaxed);
        self.beat_phase_bits
            .store(d.beat_phase.to_bits(), Ordering::Relaxed);
        self.beat_index
            .store(d.beat_index.unwrap_or(U32_NONE), Ordering::Relaxed);
        self.beat_and_filter_packed
            .store(d.pack_beat_and_filter(), Ordering::Relaxed);
        self.active_automation_group
            .store(d.active_automation_group, Ordering::Relaxed);
        self.next_scheduled_frame.store(
            d.next_scheduled_frame.unwrap_or(U64_NONE),
            Ordering::Relaxed,
        );
    }

    fn load_relaxed(&self, host_timestamp_ns: u64) -> DeckTelemetry {
        let bpms = self.bpms_packed.load(Ordering::Relaxed);
        #[allow(clippy::cast_possible_truncation)]
        let effective_bpm_x100 = (bpms & 0xFFFF) as u16;
        #[allow(clippy::cast_possible_truncation)]
        let original_bpm_x100 = (bpms >> 16) as u16;

        let loop_in_raw = self.loop_in_ms.load(Ordering::Relaxed);
        let loop_out_raw = self.loop_out_ms.load(Ordering::Relaxed);
        let flags = self.flags.load(Ordering::Relaxed);
        let beat_idx_raw = self.beat_index.load(Ordering::Relaxed);
        let packed_bf = self.beat_and_filter_packed.load(Ordering::Relaxed);
        #[allow(clippy::cast_possible_truncation)]
        let byte0 = (packed_bf & 0xFF) as u8;
        let beat_in_bar = byte0 & 0x0F;
        let bar_beats = (byte0 >> 4) & 0x0F;
        #[allow(clippy::cast_possible_truncation)]
        let pending_action_count = ((packed_bf >> 8) & 0xFF) as u8;
        #[allow(clippy::cast_possible_truncation)]
        let filter_q_x100 = (packed_bf >> 16) as u16;
        let next_frame_raw = self.next_scheduled_frame.load(Ordering::Relaxed);

        DeckTelemetry {
            sample_pos: self.sample_pos.load(Ordering::Relaxed),
            duration_frames: self.duration_frames.load(Ordering::Relaxed),
            sample_rate_hz: self.sample_rate_hz.load(Ordering::Relaxed),
            effective_bpm_x100,
            original_bpm_x100,
            playback_rate: f64::from_bits(self.playback_rate_bits.load(Ordering::Relaxed)),
            playing: (flags & FLAG_PLAYING) != 0,
            active_loop_in_ms: (loop_in_raw != U32_NONE).then_some(loop_in_raw),
            active_loop_out_ms: (loop_out_raw != U32_NONE).then_some(loop_out_raw),
            loop_active: (flags & FLAG_LOOP_ACTIVE) != 0,
            cue_point_frame: self.cue_point_frame.load(Ordering::Relaxed),
            vu_left: f32::from_bits(self.vu_left_bits.load(Ordering::Relaxed)),
            vu_right: f32::from_bits(self.vu_right_bits.load(Ordering::Relaxed)),
            track_loaded: (flags & FLAG_TRACK_LOADED) != 0,
            flags: DeckPlaybackFlags {
                key_lock: (flags & FLAG_KEY_LOCK) != 0,
                reverse: (flags & FLAG_REVERSE) != 0,
                quantize_enabled: (flags & FLAG_QUANTIZE_ENABLED) != 0,
            },
            host_timestamp_ns,
            eq_low_kill: (flags & FLAG_EQ_LOW_KILL) != 0,
            eq_mid_kill: (flags & FLAG_EQ_MID_KILL) != 0,
            eq_high_kill: (flags & FLAG_EQ_HIGH_KILL) != 0,
            sync_locked: (flags & FLAG_SYNC_LOCKED) != 0,
            sync_align_downbeat: (flags & FLAG_SYNC_ALIGN_DOWNBEAT) != 0,
            auto_gain_enabled: (flags & FLAG_AUTO_GAIN_ENABLED) != 0,
            automated_param_mask: self.automated_param_mask.load(Ordering::Relaxed),
            eq_low_db: f32::from_bits(self.eq_low_db_bits.load(Ordering::Relaxed)),
            eq_mid_db: f32::from_bits(self.eq_mid_db_bits.load(Ordering::Relaxed)),
            eq_high_db: f32::from_bits(self.eq_high_db_bits.load(Ordering::Relaxed)),
            filter_position: f32::from_bits(self.filter_position_bits.load(Ordering::Relaxed)),
            filter_q_x100,
            fader: f32::from_bits(self.fader_bits.load(Ordering::Relaxed)),
            trim_db: f32::from_bits(self.trim_db_bits.load(Ordering::Relaxed)),
            beat_phase: f32::from_bits(self.beat_phase_bits.load(Ordering::Relaxed)),
            beat_index: (beat_idx_raw != U32_NONE).then_some(beat_idx_raw),
            beat_in_bar,
            bar_beats,
            pending_action_count,
            active_automation_group: self.active_automation_group.load(Ordering::Relaxed),
            next_scheduled_frame: (next_frame_raw != U64_NONE).then_some(next_frame_raw),
        }
    }
}

/// Pure-safe wait-free-writer, lock-free-reader atomic telemetry slot shared between the audio
/// thread and any number of UI / telemetry consumers.
#[derive(Debug, Default)]
pub struct AtomicTelemetrySlot {
    /// Even = consistent snapshot; odd = write in progress.
    version: AtomicU64,
    host_timestamp_ns: AtomicU64,
    sequence: AtomicU64,
    output_sample_rate_hz: AtomicU32,
    crossfader_bits: AtomicU32,
    master_vu_left_bits: AtomicU32,
    master_vu_right_bits: AtomicU32,
    master_gain_db_bits: AtomicU32,
    master_monitor_duck_db_bits: AtomicU32,
    active_automation_group: AtomicU32,
    master_flags_and_counts: AtomicU32,
    automation_sequence: AtomicU32,
    deck_a: AtomicDeckSlot,
    deck_b: AtomicDeckSlot,
}

impl AtomicTelemetrySlot {
    /// Creates an empty telemetry slot initialized to zero.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Publishes a new snapshot wait-freely from the single real-time audio writer thread.
    ///
    /// Zero allocation, zero locks, zero spin loops.
    pub fn publish(&self, snap: &EngineTelemetrySnapshot) {
        let prev = self.version.load(Ordering::Relaxed);
        // Mark write in progress (odd).
        self.version.store(prev.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);

        self.host_timestamp_ns
            .store(snap.host_timestamp_ns, Ordering::Relaxed);
        self.sequence.store(snap.sequence, Ordering::Relaxed);
        self.output_sample_rate_hz
            .store(snap.output_sample_rate_hz, Ordering::Relaxed);
        self.crossfader_bits
            .store(snap.crossfader.to_bits(), Ordering::Relaxed);
        self.master_vu_left_bits
            .store(snap.master_vu_left.to_bits(), Ordering::Relaxed);
        self.master_vu_right_bits
            .store(snap.master_vu_right.to_bits(), Ordering::Relaxed);
        self.master_gain_db_bits
            .store(snap.master_gain_db.to_bits(), Ordering::Relaxed);
        self.master_monitor_duck_db_bits
            .store(snap.master_monitor_duck_db.to_bits(), Ordering::Relaxed);
        self.active_automation_group
            .store(snap.active_automation_group, Ordering::Relaxed);
        self.master_flags_and_counts
            .store(snap.pack_master_flags_and_counts(), Ordering::Relaxed);
        self.automation_sequence
            .store(snap.automation_sequence, Ordering::Relaxed);
        self.deck_a.store_relaxed(&snap.deck_a);
        self.deck_b.store_relaxed(&snap.deck_b);

        fence(Ordering::Release);
        // Mark consistent snapshot ready (even).
        self.version.store(prev.wrapping_add(2), Ordering::Release);
    }

    /// Reads a torn-read-free consistent [`EngineTelemetrySnapshot`] without blocking the audio
    /// thread.
    #[must_use]
    pub fn read(&self) -> EngineTelemetrySnapshot {
        loop {
            let v1 = self.version.load(Ordering::Acquire);
            if (v1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            fence(Ordering::Acquire);

            let host_timestamp_ns = self.host_timestamp_ns.load(Ordering::Relaxed);
            let master_fc = self.master_flags_and_counts.load(Ordering::Relaxed);
            #[allow(clippy::cast_possible_truncation)]
            let active_ramp_count = (master_fc & 0xFF) as u8;
            #[allow(clippy::cast_possible_truncation)]
            let pending_action_count = ((master_fc >> 8) & 0xFF) as u8;

            let snap = EngineTelemetrySnapshot {
                deck_a: self.deck_a.load_relaxed(host_timestamp_ns),
                deck_b: self.deck_b.load_relaxed(host_timestamp_ns),
                master_vu_left: f32::from_bits(self.master_vu_left_bits.load(Ordering::Relaxed)),
                master_vu_right: f32::from_bits(self.master_vu_right_bits.load(Ordering::Relaxed)),
                crossfader: f32::from_bits(self.crossfader_bits.load(Ordering::Relaxed)),
                output_sample_rate_hz: self.output_sample_rate_hz.load(Ordering::Relaxed),
                host_timestamp_ns,
                sequence: self.sequence.load(Ordering::Relaxed),
                master_gain_db: f32::from_bits(self.master_gain_db_bits.load(Ordering::Relaxed)),
                master_monitor_duck_db: f32::from_bits(
                    self.master_monitor_duck_db_bits.load(Ordering::Relaxed),
                ),
                active_automation_group: self.active_automation_group.load(Ordering::Relaxed),
                active_ramp_count,
                pending_action_count,
                crossfader_automated: (master_fc & MASTER_FLAG_XFADER_AUTO) != 0,
                master_gain_automated: (master_fc & MASTER_FLAG_MASTER_GAIN_AUTO) != 0,
                monitor_duck_active: (master_fc & MASTER_FLAG_MONITOR_DUCK_ACTIVE) != 0,
                undo_available: (master_fc & MASTER_FLAG_UNDO_AVAILABLE) != 0,
                automation_sequence: self.automation_sequence.load(Ordering::Relaxed),
            };

            fence(Ordering::Acquire);
            let v2 = self.version.load(Ordering::Acquire);
            if v1 == v2 {
                return snap;
            }
            std::hint::spin_loop();
        }
    }
}

/// Clonable `Send + Sync` handle for reading 120 fps audio telemetry from UI/IPC threads.
#[derive(Debug, Clone)]
pub struct TelemetryReader {
    slot: Arc<AtomicTelemetrySlot>,
}

impl TelemetryReader {
    /// Wraps a shared [`AtomicTelemetrySlot`].
    #[must_use]
    pub const fn new(slot: Arc<AtomicTelemetrySlot>) -> Self {
        Self { slot }
    }

    /// Reads the latest consistent [`EngineTelemetrySnapshot`].
    #[must_use]
    pub fn snapshot(&self) -> EngineTelemetrySnapshot {
        self.slot.read()
    }

    /// Reads the latest snapshot and encodes it into the legacy `152`-byte V1 playhead frame.
    #[must_use]
    pub fn binary_frame(&self) -> [u8; TELEMETRY_BINARY_FRAME_BYTES] {
        self.slot.read().to_binary_frame()
    }

    /// Reads the latest snapshot and encodes it into the canonical `280`-byte `ODJT` V2 frame.
    #[must_use]
    pub fn binary_frame_v2(&self) -> [u8; TELEMETRY_BINARY_FRAME_V2_BYTES] {
        self.slot.read().to_binary_frame_v2()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_telemetry_round_trips_all_fields_and_v1_v2_binary_frames() {
        let slot = Arc::new(AtomicTelemetrySlot::new());
        let reader = TelemetryReader::new(Arc::clone(&slot));

        let mut snap = EngineTelemetrySnapshot {
            output_sample_rate_hz: 48_000,
            crossfader: -0.25,
            master_vu_left: 0.75,
            master_vu_right: 0.65,
            host_timestamp_ns: 987_654_321,
            sequence: 42,
            master_gain_db: -1.5,
            master_monitor_duck_db: -15.0,
            active_automation_group: 7,
            active_ramp_count: 3,
            pending_action_count: 2,
            crossfader_automated: true,
            master_gain_automated: false,
            monitor_duck_active: true,
            undo_available: true,
            automation_sequence: 19,
            ..EngineTelemetrySnapshot::default()
        };
        snap.deck_a = DeckTelemetry {
            sample_pos: 123_456,
            duration_frames: 1_000_000,
            sample_rate_hz: 44_100,
            effective_bpm_x100: 13_440,
            original_bpm_x100: 12_800,
            playback_rate: 1.05,
            playing: true,
            active_loop_in_ms: Some(10_000),
            active_loop_out_ms: Some(12_000),
            loop_active: true,
            cue_point_frame: 44_100,
            vu_left: 0.5,
            vu_right: 0.6,
            track_loaded: true,
            flags: DeckPlaybackFlags {
                key_lock: true,
                reverse: false,
                quantize_enabled: true,
            },
            host_timestamp_ns: 987_654_321,
            eq_low_kill: true,
            eq_mid_kill: false,
            eq_high_kill: false,
            sync_locked: true,
            sync_align_downbeat: true,
            auto_gain_enabled: true,
            automated_param_mask: (1 << 0) | (1 << 3) | (1 << 6),
            eq_low_db: -24.0,
            eq_mid_db: -1.5,
            eq_high_db: 2.0,
            filter_position: -0.35,
            filter_q_x100: 141,
            fader: 0.85,
            trim_db: 1.25,
            beat_phase: 0.375,
            beat_index: Some(64),
            beat_in_bar: 2,
            bar_beats: 4,
            pending_action_count: 5,
            active_automation_group: 7,
            next_scheduled_frame: Some(264_600),
        };
        snap.deck_b.host_timestamp_ns = 987_654_321;

        slot.publish(&snap);
        let read_back = reader.snapshot();
        assert_eq!(read_back, snap);

        let v1 = reader.binary_frame();
        assert_eq!(v1.len(), TELEMETRY_BINARY_FRAME_BYTES);
        assert_eq!(
            u64::from_le_bytes([v1[0], v1[1], v1[2], v1[3], v1[4], v1[5], v1[6], v1[7]]),
            987_654_321
        );

        let v2 = reader.binary_frame_v2();
        assert_eq!(v2.len(), TELEMETRY_BINARY_FRAME_V2_BYTES);
        assert_eq!(&v2[0..4], b"ODJT");
        assert_eq!(u16::from_le_bytes([v2[4], v2[5]]), 2);
        assert_eq!(u16::from_le_bytes([v2[6], v2[7]]), 280);
    }
}
