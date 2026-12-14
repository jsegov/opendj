//! Build script for `opendj-decode`: discovers audio-only `FFmpeg` libraries
//! (`libavformat`, `libavcodec`, `libswresample`, `libavutil`) via `pkg-config` and compiles
//! `csrc/ffmpeg_shim.c`.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "cargo:rerun-if-changed=csrc/ffmpeg_shim.c");
    let _ = writeln!(out, "cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    drop(out);

    if std::env::var_os("CARGO_FEATURE_FFMPEG").is_none() {
        return ExitCode::SUCCESS;
    }

    let libs = ["libavformat", "libavcodec", "libswresample", "libavutil"];
    let mut include_paths: BTreeSet<PathBuf> = BTreeSet::new();

    for lib_name in libs {
        let probe = pkg_config::Config::new()
            .cargo_metadata(true)
            .probe(lib_name);
        match probe {
            Ok(library) => {
                for path in library.include_paths {
                    include_paths.insert(path);
                }
            }
            Err(err) => {
                let mut stderr = std::io::stderr().lock();
                let _ = writeln!(
                    stderr,
                    "error: failed to locate audio-only FFmpeg library `{lib_name}` via pkg-config: {err}. \
                     Install FFmpeg dev libraries (e.g. `brew install ffmpeg`) or disable the `ffmpeg` feature."
                );
                return ExitCode::FAILURE;
            }
        }
    }

    let mut build = cc::Build::new();
    build.file("csrc/ffmpeg_shim.c").warnings(true);
    for inc in &include_paths {
        build.include(inc);
    }
    build.compile("opendj_ffmpeg_shim");
    ExitCode::SUCCESS
}
