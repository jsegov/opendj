//! Lock-free real-time dual-deck DJ audio engine for `open-dj`.
//!
//! Architecture & Guarantees:
//! - **100% safe Rust (`unsafe_code = "deny"`):** zero `unsafe` blocks across the entire crate.
//! - **Strict real-time safety (enforced in CI via `assert_no_alloc` in debug and release):**
//!   - Control -> audio commands use bounded lock-free SPSC [`ringbuf::HeapRb`].
//!   - Swapped-out `Arc<DeckTrackData>` payloads are **never** dropped on the audio thread — they
//!     are pushed onto a bounded lock-free `retire_tx` queue and reclaimed on the control thread.
//!   - All resampler, Phase Vocoder FFT, ZDF-SVF filter, 3-band LR4 Isolator, automation, and mix
//!     scratch buffers are pre-allocated at engine construction time.
//! - **Club-grade DJ DSP & automation features:**
//!   - [`timestretch`]: Phase-locked transient-preserving STFT vocoder ([`PhaseVocoderTimeStretcher`])
//!     with single-FFT stereo packing, exact stereo IPD preservation, two-band spectral-flux
//!     transient reset, Laroche–Dolson Scaled IPL, and zero-offset random-access lookahead
//!     (retaining [`WsolaTimeStretcher`] for A/B QA benchmarks).
//!   - [`mixer`]: Trim + `AutoGain`, phase-aligned 4th-order Linkwitz-Riley 3-band DJ Isolator
//!     (perceptual `-48 dB` floor to `+6 dB`), Cytomic/Simper ZDF-SVF [`BipolarDjFilter`],
//!     channel faders, crossfader curves, master monitor ducking, soft-clip limiter, and peak VU.
//!   - [`automation`]: Beat/frame-quantized zero-alloc automation engine (`32`-sample sub-blocks),
//!     phase-synced `bpm_glide` micro-PLL, 32-slot atomic RT undo ring, 2 inline RT named
//!     bookmarks, per-parameter manual Take Over, and control-thread [`resolve_trigger_frame`].
//!   - [`quantize`]: Exact 44.1 kHz beatgrid Quantize snapping (`QuantizedCueBehavior`) + zero-alloc
//!     beat-phase and `f64` instantaneous BPM helpers.
//!   - [`auto_cue`]: `10^(dB/20)` Auto Cue threshold scanner aligned down to `1/150s` frames.
//!   - [`transport`]: CDJ Cue button, Hot Cues A–P (point & Hot Loop), Memory Cues/Loops,
//!     rational Beat Loops (`1/16`..`32` beats, halve/double/reloop), Beat Jump, and exact
//!     sample-accurate edge-triggered Active Loop (`prev < in && in <= curr && curr <= out`).
//!   - [`telemetry`]: Wait-free-writer / lock-free-reader 120 fps telemetry + canonical `280`-byte
//!     `ODJT` V2 binary frame encoder (retaining legacy `152`-byte V1).
//!   - [`loader`]: Asynchronous background RAM PCM track loader.
//!   - [`output`] (feature `audio-output`): `cpal` `CoreAudio` / portable real-time audio stream.

pub mod auto_cue;
pub mod automation;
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
pub use automation::{
    AUTOMATION_SUB_BLOCK_FRAMES, AutomatableParam, AutomationGroupId, DEFAULT_TRIGGER_MIN_LEAD_MS,
    DeckAutomationParam, DeckTransportAndMixerSnapshot, EQ_RAMP_FLOOR_DB, EqBand, MAX_ACTIVE_RAMPS,
    MAX_SCHEDULED_ACTIONS, NAMED_BOOKMARK_SLOTS, RampCurve, RampDuration, ResolvedSchedule,
    ScheduledAction, SyncLink, TransportAndMixerSnapshot, TriggerWhen, UNDO_STACK_CAPACITY,
    UndoPlayheadMode, VOICE_DUCK_GROUP_ID, resolve_ramp_duration_frames, resolve_trigger_frame,
};
pub use engine::{
    AudioEngineHandle, AudioRenderer, AuxMonitorWriter, DEFAULT_COMMAND_QUEUE_CAPACITY,
    DEFAULT_MAX_BLOCK_FRAMES, DEFAULT_OUTPUT_SAMPLE_RATE_HZ, DEFAULT_RETIRE_QUEUE_CAPACITY,
    EngineCommand, EngineConfig, MasterLoopbackReader, RetiredResource, create_engine,
};
pub use error::{AudioError, Result};
pub use loader::{DeckLoadEvent, DeckLoadRequest, DeckLoadSource, DeckLoader, load_track_sync};
pub use mixer::{
    BipolarDjFilter, CrossfaderCurve, DEFAULT_FILTER_RESONANCE_Q, DENORMAL_FLUSH, DeckChannelStrip,
    FULL_KILL_DB_THRESHOLD, ISOLATOR_HIGH_CROSSOVER_HZ, ISOLATOR_LOW_CROSSOVER_HZ, MAX_EQ_BOOST_DB,
    MAX_FILTER_RESONANCE_Q, MIN_FILTER_RESONANCE_Q, MasterMixer, ThreeBandIsolator, db_to_linear,
    db_to_linear_with_kill, flush_denormal, perceptual_eq_db_to_linear, soft_clip_limit,
};
#[cfg(feature = "audio-output")]
pub use output::{AudioOutputConfig, AudioOutputStream, OutputDeviceInfo, list_output_devices};
pub use pitch::{PitchRange, PitchState, catmull_rom, resample_stereo_cubic};
pub use quantize::{
    BeatPositionInfo, DEFAULT_HOT_CUE_QUANTIZE_THRESHOLD_BEATS,
    DEFAULT_INPUT_QUANTIZE_THRESHOLD_BEATS, QUANTIZE_MS_PER_SAMPLE, QUANTIZE_SAMPLE_RATE_HZ,
    QUANTIZE_SAMPLES_PER_MS, QuantizeDomain, QuantizeDomainConfig, QuantizeFrameContext,
    QuantizePolicy, QuantizeResolution, beat_coord_to_sample_44k1, beat_entry_to_44k1_sample,
    beat_position_at_frame, instantaneous_bpm_f64, instantaneous_bpm_x100, offset_frame_by_beats,
    offset_frame_f64_by_beats, quantize_frame, quantize_pos_ms, sample_44k1_to_beat_coord,
};
pub use telemetry::{
    AtomicTelemetrySlot, DeckPlaybackFlags, DeckTelemetry, EngineTelemetrySnapshot, ODJT_VERSION,
    TELEMETRY_BINARY_FRAME_BYTES, TELEMETRY_BINARY_FRAME_V2_BYTES, TELEMETRY_FRAME_BYTES,
    TELEMETRY_MAGIC, TELEMETRY_V1_FRAME_BYTES, TELEMETRY_V2_DECK_BYTES, TELEMETRY_V2_HEADER_BYTES,
    TELEMETRY_VERSION_V2, TelemetryReader,
};
pub use timestretch::{
    PV_FFT_SIZE_HIGH_SR, PV_FFT_SIZE_STANDARD, PV_HOP_SIZE_HIGH_SR, PV_HOP_SIZE_STANDARD,
    PhaseVocoderTimeStretcher, WSOLA_CORR_LEN, WSOLA_HOP_SIZE, WSOLA_SEARCH_TOLERANCE,
    WSOLA_WINDOW_SIZE, WsolaTimeStretcher, create_shared_vocoder_plans,
    pv_fft_size_for_sample_rate,
};
pub use transport::{
    DeckId, DeckState, DeckTrackData, DeckTrackOptions, LoopRegion, MAX_HOT_CUES,
    MAX_RUNTIME_MEMORY_CUES, RuntimeCue, double_loop_fraction, frame_to_ms, halve_loop_fraction,
    should_trigger_active_loop, us_to_frame,
};
