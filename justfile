set shell := ["zsh", "-cu"]

export PATH := env_var("HOME") + "/.cargo/bin:/opt/homebrew/bin:" + env_var("PATH")

# List available recipes
default:
    @just --list

# Format Rust and TOML sources in-place
fmt:
    cargo fmt --all
    taplo fmt

# Verify Rust and TOML formatting without modifying files
fmt-check:
    cargo fmt --all -- --check
    taplo fmt --check

# Run strict workspace clippy lints (warnings denied)
lint:
    cargo clippy --workspace --all-targets --all-features -- -D warnings

# Run workspace unit and integration tests via cargo-nextest
test:
    cargo nextest run --workspace --all-features

# Run supply-chain, advisory, and license checks via cargo-deny
audit:
    cargo deny check

# Measure line coverage via cargo-llvm-cov
cov:
    cargo llvm-cov nextest --workspace --lcov --output-path lcov.info

# Compile-check workspace benchmarks
bench-check:
    cargo check --workspace --benches --all-features

# Compile-check fuzz targets
fuzz-check:
    cargo check --manifest-path fuzz/Cargo.toml --bins

# Export deterministic TypeScript IPC bindings (`apps/desktop/src/bindings.ts`)
bindings:
    cargo run -p opendj-desktop --bin export_bindings

# Verify `apps/desktop/src/bindings.ts` has zero drift from Rust `tauri-specta` definitions
bindings-check:
    cargo run -p opendj-desktop --bin export_bindings
    git diff --exit-code -- apps/desktop/src/bindings.ts

# Full local CI parity gate
ci: fmt-check lint test audit fuzz-check bindings-check
