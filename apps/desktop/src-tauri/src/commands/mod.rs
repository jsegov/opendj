//! Tauri v2 IPC commands partitioned by domain:
//! - [`library`]: Track listing/FTS5 search, track detail, playlists, folder & `rekordbox.xml` import
//! - [`waveforms`]: Raw binary `ODJW` waveform `ArrayBuffer` transfer
//! - [`audio`]: Dual-deck playback, hot cues, loops, quantize, mixer EQ/filter/faders, phase sync,
//!   and 120 fps `280 B` `ODJT` V2 binary telemetry
//! - [`cues`]: Cue/loop persistence and beatgrid editing synchronized live to active decks
//! - [`export`]: Mounted USB volume discovery, manifest diff preview, and streaming USB export
//! - [`mir`]: Phase-1 MIR acoustic detail, compressed `PVDI` vocal spans, and 1-click "Set Bar 1"
//! - [`audition`]: Dual-mode transition preview, Audition Blend sandbox, CDJ cue bake, and
//!   automation abort/undo

pub mod audio;
pub mod audition;
pub mod cues;
pub mod export;
pub mod library;
pub mod mir;
pub mod waveforms;
