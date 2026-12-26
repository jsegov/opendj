//! Tauri v2 desktop backend for `open-dj`.
//!
//! Provides:
//! - Zero-drift `tauri-specta` typed IPC commands & events (`apps/desktop/src/bindings.ts`)
//! - Raw binary `ArrayBuffer` waveform (`ODJW`) and 280-byte `ODJT` V2 120 fps playhead telemetry
//! - Phase-1 MIR / Bar-1 re-anchoring, dual-mode transition preview/linting, Audition Blend
//!   sandbox, and direct global CDJ hardware cue baking
//! - Least-privilege Tauri v2 capabilities (`capabilities/main.json`) and strict CSP
//! - Offline `naga` GLSL ES 3.00 shader validation gate (`tests/shader_validation.rs`)

#[cfg(feature = "desktop")]
pub mod binary;
#[cfg(feature = "desktop")]
pub mod bindings;
#[cfg(feature = "desktop")]
pub mod commands;
#[cfg(feature = "desktop")]
pub mod dto;
#[cfg(feature = "desktop")]
pub mod error;
#[cfg(feature = "desktop")]
pub mod logging;
#[cfg(feature = "desktop")]
pub mod state;
#[cfg(feature = "desktop")]
pub mod voice;

#[cfg(feature = "desktop")]
use std::path::PathBuf;
#[cfg(feature = "desktop")]
use tauri::Manager;

#[cfg(feature = "desktop")]
pub use crate::binary::{
    BinaryResponse, DecodedWaveformFrame, ODJW_FLAG_PWAV, ODJW_FLAG_PWV3, ODJW_FLAG_PWV4,
    ODJW_FLAG_PWV5, ODJW_FLAG_PWV6, ODJW_FLAG_PWV7, ODJW_HEADER_BYTES, ODJW_MAGIC, ODJW_VERSION,
    decode_odjw_frame, encode_odjw_frame,
};
#[cfg(feature = "desktop")]
pub use crate::bindings::{build_specta_builder, export_typescript_bindings};
#[cfg(feature = "desktop")]
pub use crate::error::{BackendError, Result};
#[cfg(feature = "desktop")]
pub use crate::state::AppState;

/// Launches the `OpenDJ` Tauri v2 desktop application.
///
/// # Errors
/// Returns an error if Tauri runtime initialization or application data setup fails.
#[cfg(feature = "desktop")]
pub fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let builder = build_specta_builder();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(builder.invoke_handler())
        .setup(move |app| {
            builder.mount_events(app);

            let data_dir: PathBuf = app
                .path()
                .app_data_dir()
                .unwrap_or_else(|_| PathBuf::from(".opendj"));
            let log_path = logging::init_desktop_logging(&data_dir);
            tracing::info!(
                data_dir = %data_dir.display(),
                log_file = ?log_path.as_ref().map(|p| p.display().to_string()),
                "OpenDJ desktop starting"
            );

            let app_state = AppState::new(data_dir)?;
            app.manage(app_state);
            Ok(())
        })
        .run(tauri::generate_context!())?;

    Ok(())
}
