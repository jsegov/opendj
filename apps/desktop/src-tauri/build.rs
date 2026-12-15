//! Build script for `opendj-desktop`.
//!
//! Ensures `../dist/index.html` exists before `tauri::generate_context!()` runs so Rust builds
//! and tests succeed cleanly even before the frontend bundle has been built via `pnpm build`.

#[cfg(feature = "desktop")]
fn ensure_frontend_dist_stub() {
    use std::fs;
    use std::path::Path;

    let dist_dir = Path::new("../dist");
    let index_html = dist_dir.join("index.html");
    if !index_html.exists() {
        let _ = fs::create_dir_all(dist_dir);
        let stub = "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\" /><title>OpenDJ</title></head><body><div id=\"root\"></div></body></html>\n";
        let _ = fs::write(&index_html, stub);
    }
}

fn main() {
    #[cfg(feature = "desktop")]
    {
        ensure_frontend_dist_stub();
        tauri_build::build();
    }
}
