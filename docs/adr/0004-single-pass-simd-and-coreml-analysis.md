# ADR 0004: Single-Pass L1-Resident SIMD DSP and Persistent CoreML/ANE Analysis

- **Status:** Accepted
- **Date:** 2026-12-14

## Context

Static disassembly of rekordbox 7 revealed why 10,000-track analysis takes 3–5.5 hours: CPU-only ML (`cpu_only = true`), per-track TensorFlow model reloading with $O(N^2)$ nested thread oversubscription, 5–7× audio re-decodes with ~78k `sched_yield` traps/track, 18 aliasing scalar `f64` biquad passes over L1-busting buffers, and 10–14 full ANLZ rewrites per track each calling `_fsync()`.

## Decision

1. **Single-Pass L1-Resident Streaming (`opendj-analyzer`):**
   - `P` single-threaded CPU DSP workers (`P = num_p_cores`, zero nested thread pools) decode each track once in `4,096`-frame planar `f32` chunks (32 KB stereo, fitting comfortably inside 128 KB Apple Silicon P-core L1D cache).
   - No `int16` round-trips, no `sched_yield`, and no per-chunk heap allocations.
2. **Fused SIMD DSP & Exact Waveform Parity:**
   - Waveform filter banks (`PWV4` preview RGB, `PWV5` detailed RGB, `PWV6`/`PWV7` + `PWVC` 3-band) execute via lane-packed SIMD `f32` TDF-II biquads with exact rekordbox cutoff frequencies, 300/200/100 ms decay envelopes, and raised-cosine High curve.
   - Preview streams (`PWAV` 400, `PWV2` 100, `PWV4` 1,200, `PWV6` 1,200) derive in $O(N)$ from the 150 fps detailed streams.
   - ITU-R BS.1770-4 loudness + true peak + AutoGain (100% track coverage) and DSP chromagram 24-key detection run in the same pass.
3. **Persistent Hardware-Accelerated ML Batching:**
   - Open-weight FP16 ONNX beat/downbeat models (`models/` fetch + SHA-256 verified) load **once** at startup on 1–2 dedicated persistent `ort` + CoreML/ANE batcher threads (batch size 16–32 across in-flight tracks), feeding Normal (RANSAC + transient snap) and Dynamic (Viterbi/DBN) beatgrid generators.
4. **Zero Write Amplification Persistence:**
   - `.DAT`, `.EXT`, and `.2EX` payloads assemble fully in RAM and write once without per-file `_fsync()`.
   - Local metadata persists to an unencrypted SQLite 3 WAL database (`opendj.db`) via a dedicated writer thread committing in 50–100-track batches.

## Consequences

- Eliminates $O(N^2)$ thread thrashing, redundant decodes, scalar `f64` cache misses, and `_fsync()` storms, targeting 30–45× faster cold library analysis (~4.5–8.0 min for 10k tracks on Apple Silicon) while maintaining byte-level ANLZ interoperability.
- Core DSP algorithms remain portable (`vDSP` on macOS, `rustfft`/portable SIMD elsewhere).
