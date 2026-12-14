# ADR 0001: Rust Workspace, Tauri v2, and WebGL2 Desktop Stack

- **Status:** Accepted
- **Date:** 2026-12-14

## Context

`open-dj` targets macOS Apple Silicon first while keeping all core parsing, analysis, database, and USB export logic portable to Linux and Windows. Commercial DJ preparation tools suffer from heavy C++/JUCE UI coupling, slow multi-hour analysis/export loops, and opaque binary formats. We need a memory-safe, zero-cost native core paired with a fast, maintainable desktop UI capable of 120 fps waveform rendering.

## Decision

1. **Rust Cargo Workspace (`edition = "2024"`, `resolver = "3"`):** All domain logic lives in focused library crates under `crates/` (`opendj-core`, `opendj-formats`, `opendj-decode`, `opendj-analyzer`, `opendj-db`, `opendj-audio`, `opendj-export`), shared by both a headless CLI (`apps/cli`) and the desktop app (`apps/desktop`).
2. **Tauri v2 Desktop Shell (`apps/desktop`):** A thin Rust IPC bridge (`src-tauri`) connects the Rust workspace to a strict TypeScript + React frontend. All command/event contracts are exported with `tauri-specta` (`bindings.ts`) and drift-checked in CI.
3. **WebGL2 (GLSL ES 3.00) Waveform Rendering:** Waveforms, beatgrids, and cue/loop overlays render via WebGL2 using binary `ArrayBuffer` texture uploads and timestamp-interpolated playhead channels, with shaders statically validated via `naga` in CI.
4. **Day-1 Quality Gates:** Centralized `[workspace.lints]` (`unsafe_code = "deny"`, `clippy::pedantic`, runtime-safety panics/unwraps denied), `cargo-nextest`, `cargo-deny`, `proptest`, `taplo`, `just`, and `lefthook` enforce parity across local machines and GitHub Actions (`macos-latest` + `ubuntu-latest`).

## Consequences

- Core crates stay completely decoupled from GUI and OS windowing, enabling fast headless tests, fuzzing, and Linux portability verification on every commit.
- High-throughput binary data (waveform arrays, playhead ticks) crosses the Tauri boundary as binary buffers/channels rather than JSON to sustain 120 fps without GC jitter.
- Narrow `#[allow(unsafe_code)]` exceptions are isolated to dedicated FFI/SIMD adapter modules and guarded by `clippy::undocumented_unsafe_blocks = "deny"`.
