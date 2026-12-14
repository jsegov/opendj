//! Lock-free 120 fps playhead, loop, BPM, and VU telemetry for UI / WebGL2 sync.
//!
//! Architecture:
//! - Implemented as a **100% safe, zero-allocation atomic seqlock** (`AtomicTelemetrySlot`):
//!   - Every field is stored in dedicated `AtomicU64` / `AtomicU32` registers guarded by an
//!     Acquire/Release monotonic `version: AtomicU64`.
//!   - The real-time audio thread is strictly **wait-free** (never blocks, never spins, never
//!     allocates).
//!   - Readers (UI / Phase 5 Tauri 120 fps binary playhead channel) obtain torn-read-free
//!     consistent [`EngineTelemetrySnapshot`]s without mutexes or `unsafe` code.
//! - Also provides a fixed-size little-endian binary frame encoder (`to_binary_frame`) ready for
//!   zero-overhead Phase 5 binary IPC transfer.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};

use serde::{Deserialize, Serialize};

/// Fixed byte size of the little-endian binary telemetry frame emitted for Phase 5 Tauri IPC.
///
/// Layout: `header (24B)` + `deck_a (64B)` + `deck_b (64B)` = `152` bytes.
pub const TELEMETRY_BINARY_FRAME_BYTES: usize = 152;

/// Sentinel value encoding `Option::<u32>::None` inside atomic/binary loop timestamp fields.
const LOOP_MS_NONE: u32 = u32::MAX;

/// Bitmask flags inside [`DeckTelemetryFlags`].
const FLAG_PLAYING: u32 = 1 << 0;
const FLAG_LOOP_ACTIVE: u32 = 1 << 1;
const FLAG_TRACK_LOADED: u32 = 1 << 2;
const FLAG_KEY_LOCK: u32 = 1 << 3;
const FLAG_REVERSE: u32 = 1 << 4;
const FLAG_QUANTIZE_ENABLED: u32 = 1 << 5;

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

    const fn pack_flags(&self) -> u32 {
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

    const fn pack_bpms(&self) -> u32 {
        (self.effective_bpm_x100 as u32) | ((self.original_bpm_x100 as u32) << 16)
    }

    fn write_binary_64(&self, dst: &mut [u8]) {
        dst[0..8].copy_from_slice(&self.sample_pos.to_le_bytes());
        dst[8..16].copy_from_slice(&self.duration_frames.to_le_bytes());
        dst[16..24].copy_from_slice(&self.playback_rate.to_le_bytes());
        dst[24..32].copy_from_slice(&self.cue_point_frame.to_le_bytes());
        dst[32..36].copy_from_slice(&self.sample_rate_hz.to_le_bytes());
        dst[36..40].copy_from_slice(&self.pack_bpms().to_le_bytes());
        dst[40..44].copy_from_slice(&self.active_loop_in_ms.unwrap_or(LOOP_MS_NONE).to_le_bytes());
        dst[44..48].copy_from_slice(
            &self
                .active_loop_out_ms
                .unwrap_or(LOOP_MS_NONE)
                .to_le_bytes(),
        );
        dst[48..52].copy_from_slice(&self.vu_left.to_le_bytes());
        dst[52..56].copy_from_slice(&self.vu_right.to_le_bytes());
        dst[56..60].copy_from_slice(&self.pack_flags().to_le_bytes());
        dst[60..64].copy_from_slice(&0_u32.to_le_bytes());
    }
}

/// Complete dual-deck + master telemetry snapshot published on every audio render block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct EngineTelemetrySnapshot {
    /// Deck A playhead, BPM, loop, cue, and VU state.
    pub deck_a: DeckTelemetry,
    /// Deck B playhead, BPM, loop, cue, and VU state.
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
}

impl EngineTelemetrySnapshot {
    /// Serializes this snapshot into a fixed-size `152`-byte little-endian binary frame ready for
    /// Phase 5's Tauri binary playhead channel (zero heap allocation).
    #[must_use]
    pub fn to_binary_frame(&self) -> [u8; TELEMETRY_BINARY_FRAME_BYTES] {
        let mut out = [0_u8; TELEMETRY_BINARY_FRAME_BYTES];
        out[0..8].copy_from_slice(&self.host_timestamp_ns.to_le_bytes());
        out[8..12].copy_from_slice(&self.output_sample_rate_hz.to_le_bytes());
        out[12..16].copy_from_slice(&self.crossfader.to_le_bytes());
        out[16..20].copy_from_slice(&self.master_vu_left.to_le_bytes());
        out[20..24].copy_from_slice(&self.master_vu_right.to_le_bytes());
        self.deck_a.write_binary_64(&mut out[24..88]);
        self.deck_b.write_binary_64(&mut out[88..152]);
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
        self.loop_in_ms.store(
            d.active_loop_in_ms.unwrap_or(LOOP_MS_NONE),
            Ordering::Relaxed,
        );
        self.loop_out_ms.store(
            d.active_loop_out_ms.unwrap_or(LOOP_MS_NONE),
            Ordering::Relaxed,
        );
        self.cue_point_frame
            .store(d.cue_point_frame, Ordering::Relaxed);
        self.vu_left_bits
            .store(d.vu_left.to_bits(), Ordering::Relaxed);
        self.vu_right_bits
            .store(d.vu_right.to_bits(), Ordering::Relaxed);
        self.flags.store(d.pack_flags(), Ordering::Relaxed);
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

        DeckTelemetry {
            sample_pos: self.sample_pos.load(Ordering::Relaxed),
            duration_frames: self.duration_frames.load(Ordering::Relaxed),
            sample_rate_hz: self.sample_rate_hz.load(Ordering::Relaxed),
            effective_bpm_x100,
            original_bpm_x100,
            playback_rate: f64::from_bits(self.playback_rate_bits.load(Ordering::Relaxed)),
            playing: (flags & FLAG_PLAYING) != 0,
            active_loop_in_ms: (loop_in_raw != LOOP_MS_NONE).then_some(loop_in_raw),
            active_loop_out_ms: (loop_out_raw != LOOP_MS_NONE).then_some(loop_out_raw),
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
            let snap = EngineTelemetrySnapshot {
                deck_a: self.deck_a.load_relaxed(host_timestamp_ns),
                deck_b: self.deck_b.load_relaxed(host_timestamp_ns),
                master_vu_left: f32::from_bits(self.master_vu_left_bits.load(Ordering::Relaxed)),
                master_vu_right: f32::from_bits(self.master_vu_right_bits.load(Ordering::Relaxed)),
                crossfader: f32::from_bits(self.crossfader_bits.load(Ordering::Relaxed)),
                output_sample_rate_hz: self.output_sample_rate_hz.load(Ordering::Relaxed),
                host_timestamp_ns,
                sequence: self.sequence.load(Ordering::Relaxed),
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

    /// Reads the latest snapshot and encodes it into the `152`-byte binary playhead frame.
    #[must_use]
    pub fn binary_frame(&self) -> [u8; TELEMETRY_BINARY_FRAME_BYTES] {
        self.slot.read().to_binary_frame()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_telemetry_round_trips_all_fields_and_binary_frame() {
        let slot = Arc::new(AtomicTelemetrySlot::new());
        let reader = TelemetryReader::new(Arc::clone(&slot));

        let mut snap = EngineTelemetrySnapshot {
            output_sample_rate_hz: 48_000,
            crossfader: -0.25,
            master_vu_left: 0.75,
            master_vu_right: 0.65,
            host_timestamp_ns: 987_654_321,
            sequence: 42,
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
        };
        snap.deck_b.host_timestamp_ns = 987_654_321;

        slot.publish(&snap);
        let read_back = reader.snapshot();
        assert_eq!(read_back, snap);

        let frame = reader.binary_frame();
        assert_eq!(frame.len(), TELEMETRY_BINARY_FRAME_BYTES);
        assert_eq!(
            u64::from_le_bytes([
                frame[0], frame[1], frame[2], frame[3], frame[4], frame[5], frame[6], frame[7]
            ]),
            987_654_321
        );
    }
}
