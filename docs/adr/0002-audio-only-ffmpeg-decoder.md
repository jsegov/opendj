# ADR 0002: Audio-Only FFmpeg Decoder Behind `AudioDecoder` Trait

- **Status:** Accepted
- **Date:** 2026-12-14

## Context

rekordbox 7 dispatches across five separate native decoders (`libmpg123`, `libFLAC`, Apple ALAC, `AudioToolbox`, and JUCE fallback) and re-opens/re-decodes each audio file 5–7 times per track to compute waveforms, beatgrids, phrases, vocal detections, MD5 hashes, and `PVBR`/`PVB2` seek tables. We require fast, single-pass decoding across MP3, FLAC, WAV, AIFF, M4A (AAC/ALAC), and OGG with exact gapless encoder-delay parity (LAME/Xing and `iTunSMPB`).

## Decision

1. **Clean `AudioDecoder` Trait (`opendj-decode`):** Downstream crates (`opendj-analyzer`, `opendj-audio`) depend only on a format-agnostic `AudioDecoder` trait emitting planar `f32` chunks (`4,096` frames/chunk, L1D-resident) plus inline stream metadata.
2. **Audio-Only FFmpeg Backend:** The primary implementation binds to audio-only `libavformat` / `libavcodec` / `libswresample` (dynamically linked LGPL-2.1-or-later libraries), leveraging mature NEON/AVX2 codec optimizations and accurate LAME/`iTunSMPB` gapless priming/padding handling.
3. **Single-Pass Inline Telemetry:** While demuxing compressed packets in a single sequential read, the decoder simultaneously captures:
   - MP3 VBR packet byte offsets for ANLZ `PVBR` (400-interval table + total byte length),
   - FLAC frame seek points for ANLZ `PVB2`, and
   - Inline `xxHash64` file digests for incremental analysis and USB sync diffing.

## Consequences

- Every track is opened and decoded once during analysis, eliminating 5–7× redundant disk/codec I/O and separate seek-table passes.
- Dynamic LGPL-2.1-or-later FFmpeg linking keeps license compliance explicit in `deny.toml` while allowing alternative pure-Rust decoders (e.g., Symphonia) to implement `AudioDecoder` later without touching analysis or playback code.
- Unsafe FFI calls remain strictly quarantined inside `opendj-decode`'s FFmpeg adapter module.
