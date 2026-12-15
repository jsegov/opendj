//! Deterministically exports `apps/desktop/src/bindings.ts` from Rust `tauri-specta` definitions.

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let output_path = std::env::args_os().nth(1).map_or_else(
        || {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("src")
                .join("bindings.ts")
        },
        PathBuf::from,
    );

    match opendj_desktop::export_typescript_bindings(&output_path) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!(
                "failed to export TypeScript bindings to '{}': {err}",
                output_path.display()
            );
            ExitCode::FAILURE
        }
    }
}
