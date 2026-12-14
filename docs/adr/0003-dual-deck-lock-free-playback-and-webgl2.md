# ADR 0003: Lock-Free Dual-Deck Playback Engine and 120 fps WebGL2 Sync

- **Status:** Accepted
- **Date:** 2026-12-14

## Context

DJ cueing, looping, tempo adjustment, and visual beatgrid alignment demand glitch-free audio under low buffer latencies alongside rock-solid 120 fps scrolling waveforms. Locking mutexes, allocating memory, or reading files on the audio render thread causes dropouts; polling playback state over JSON IPC causes frame jitter.

## Decision

1. **Lock-Free Dual-Deck Engine (`opendj-audio`):**
   - Audio output uses `cpal` (CoreAudio on macOS, portable backends elsewhere) fed by lock-free `ringbuf` SPSC command and telemetry queues.
   - Loaded decks decode full PCM asynchronously into RAM on a background thread so hot-cue jumps, loops, and reverse playback execute with sub-millisecond latency and zero disk I/O.
   - The real-time audio callback runs variable-pitch resampling, Key Lock / Master Tempo time-stretching, 3-band EQ, crossfader, AutoGain, 44.1 kHz beatgrid Quantize snapping, 1/150s-aligned Auto Cue, and edge-triggered Active Loop logic.
   - CI enforces zero heap allocations in the audio tick via `assert_no_alloc`.
2. **Binary Waveform Transfer & Timestamp-Interpolated WebGL2 Playhead:**
   - On deck load, raw `PWV3`/`PWV5`/`PWV7` + `PWVC` normalization coefficients, beatgrid entries, and cues transfer to WebGL2 as binary `ArrayBuffer`s uploaded directly into 2D data textures.
   - Playhead state streams at 60–120 Hz over a binary Tauri Channel carrying hardware output timestamps; `requestAnimationFrame` interpolates playhead position smoothly with rekordbox-parity `1.5^(1 - scaleIdx/1000)` zoom and `max(effectiveBpm / originalBpm, 0.1)` beatgrid alignment scaling.

## Consequences

- Real-time safety is mechanically verified on every commit rather than left to code review.
- Dual-deck visual waveforms remain tightly locked to audio output across variable tempos and 120 Hz ProMotion displays without starving the UI thread.
