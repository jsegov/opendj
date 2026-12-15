//! Tauri v2 IPC commands partitioned by domain:
//! - [`library`]: Track listing/FTS5 search, track detail, playlists, folder & `rekordbox.xml` import
//! - [`waveforms`]: Raw binary `ODJW` waveform `ArrayBuffer` transfer
//! - [`audio`]: Dual-deck playback, hot cues, loops, quantize, mixer EQ/faders, 120 fps telemetry
//! - [`cues`]: Cue/loop persistence and beatgrid editing synchronized live to active decks
//! - [`export`]: Mounted USB volume discovery, manifest diff preview, and streaming USB export

pub mod audio;
pub mod cues;
pub mod export;
pub mod library;
pub mod waveforms;
