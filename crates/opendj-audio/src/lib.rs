//! Lock-free real-time dual-deck DJ audio engine for `open-dj` (Phase 4 / ADR 0003).
//!
//! Architecture & Guarantees:
//! - **100% safe Rust (`unsafe_code = "deny"`):** zero `unsafe` blocks across the entire crate.
//! - **Strict real-time safety (enforced in CI via `assert_no_alloc`):**
//!   - Control -> audio commands use bounded lock-free SPSC [`ringbuf::HeapRb`].
//!   - Swapped-out `Arc<DeckTrackData>` payloads are **never** dropped on the audio thread — they
//!     are pushed onto a bounded lock-free `retire_tx` queue and reclaimed on the control thread.
//!   - All resampler, WSOLA Key Lock, 3-band LR4 Isolator, and mix scratch buffers are
//!     pre-allocated at engine construction time.
//! - **rekordbox-parity DJ features:**
//!   - [`quantize`]: Exact 44.1 kHz beatgrid Quantize snapping (`QuantizedCueBehavior`) with
//!     independent per-domain toggles (`CueLoopCall`, `HotCue`, `BeatLoop`, `BeatJump`) and
//!     reverse-threshold mirroring.
//!   - [`auto_cue`]: `10^(dB/20)` Auto Cue threshold scanner aligned down to `1/150s` waveform
//!     frame boundaries (`AutoCueBehavior`), plus `FirstBeat` mode.
//!   - [`transport`]: CDJ Cue button, Hot Cues A–P (point & Hot Loop), Memory Cues/Loops,
//!     rational Beat Loops (`1/16`..`32` beats, halve/double/reloop), Beat Jump, and exact
//!     sample-accurate edge-triggered Active Loop (`prev < in && in <= curr && curr <= out`).
//!   - [`pitch`] & [`timestretch`]: Pitch ranges (`±6%`, `±10%`, `±16%`, `Wide`), pitch bend,
//!     Deck BPM Sync, 4-point Catmull-Rom cubic resampler, and zero-alloc real-time WSOLA
//!     Key Lock / Master Tempo.
//!   - [`mixer`]: Trim + `AutoGain`, phase-aligned 4th-order Linkwitz-Riley 3-band DJ Isolator
//!     (full kill to `+6 dB`), channel faders, crossfader curves, soft-clip limiter, and peak VU.
//!   - [`telemetry`]: Wait-free-writer / lock-free-reader 120 fps telemetry + `152`-byte binary
//!     playhead frame serializer ready for Phase 5's Tauri WebGL2 channel.
//!   - [`loader`]: Asynchronous background RAM PCM track loader.
//!   - [`output`] (feature `audio-output`): `cpal` `CoreAudio` / portable real-time audio stream.

pub mod auto_cue;
pub mod engine;
pub mod error;
pub mod loader;
pub mod mixer;
#[cfg(feature = "audio-output")]
pub mod output;
pub mod pitch;
pub mod quantize;
pub mod telemetry;
pub mod timestretch;
pub mod transport;

pub use auto_cue::{
    AutoCueMode, align_down_to_150fps, auto_cue_step_frames, compute_auto_cue_frame,
    db_to_linear_threshold,
};
pub use engine::{
    AudioEngineHandle, AudioRenderer, DEFAULT_COMMAND_QUEUE_CAPACITY, DEFAULT_MAX_BLOCK_FRAMES,
    DEFAULT_OUTPUT_SAMPLE_RATE_HZ, DEFAULT_RETIRE_QUEUE_CAPACITY, EngineCommand, EngineConfig,
    RetiredResource, create_engine,
};
pub use error::{AudioError, Result};
pub use loader::{DeckLoadEvent, DeckLoadRequest, DeckLoadSource, DeckLoader, load_track_sync};
pub use mixer::{
    CrossfaderCurve, DeckChannelStrip, FULL_KILL_DB_THRESHOLD, ISOLATOR_HIGH_CROSSOVER_HZ,
    ISOLATOR_LOW_CROSSOVER_HZ, MAX_EQ_BOOST_DB, MasterMixer, ThreeBandIsolator, db_to_linear,
    db_to_linear_with_kill, soft_clip_limit,
};
#[cfg(feature = "audio-output")]
pub use output::{AudioOutputConfig, AudioOutputStream, OutputDeviceInfo, list_output_devices};
pub use pitch::{PitchRange, PitchState, catmull_rom, resample_stereo_cubic};
pub use quantize::{
    DEFAULT_HOT_CUE_QUANTIZE_THRESHOLD_BEATS, DEFAULT_INPUT_QUANTIZE_THRESHOLD_BEATS,
    QUANTIZE_MS_PER_SAMPLE, QUANTIZE_SAMPLE_RATE_HZ, QUANTIZE_SAMPLES_PER_MS, QuantizeDomain,
    QuantizeDomainConfig, QuantizeFrameContext, QuantizePolicy, QuantizeResolution,
    beat_coord_to_sample_44k1, beat_entry_to_44k1_sample, instantaneous_bpm_x100,
    offset_frame_by_beats, quantize_frame, quantize_pos_ms, sample_44k1_to_beat_coord,
};
pub use telemetry::{
    AtomicTelemetrySlot, DeckPlaybackFlags, DeckTelemetry, EngineTelemetrySnapshot,
    TELEMETRY_BINARY_FRAME_BYTES, TelemetryReader,
};
pub use timestretch::{
    WSOLA_CORR_LEN, WSOLA_HOP_SIZE, WSOLA_SEARCH_TOLERANCE, WSOLA_WINDOW_SIZE, WsolaTimeStretcher,
};
pub use transport::{
    DeckId, DeckState, DeckTrackData, DeckTrackOptions, LoopRegion, MAX_HOT_CUES,
    MAX_RUNTIME_MEMORY_CUES, RuntimeCue, double_loop_fraction, frame_to_ms, halve_loop_fraction,
    should_trigger_active_loop, us_to_frame,
};
