# ADR 0005: 100% In-RAM DeviceSQL USB Export and O(1) Incremental Sync Manifest

- **Status:** Accepted
- **Date:** 2026-12-14

## Context

Legacy Pioneer/AlphaTheta CDJ/XDJ hardware reads unencrypted DeviceSQL databases (`export.pdb` with 20 `DJDB*` tables and `exportExt.pdb` with 9 `DJED*` tables), USB-hashed `ANLZ0000.{DAT,EXT,2EX}` files (with injected cues and XOR-scrambled `PSSI`), artwork JPEGs, and CRC-16-XMODEM `*SETTING*.DAT` files. rekordbox 7 opens `export.pdb` directly on slow FAT32 flash media, performs ~6 random 4 KB commits and 3 ANLZ `_fsync()` calls per track in a single-threaded loop, and re-stats every file on incremental sync—turning a 10k-track export into a multi-hour job.

## Decision

1. **100% In-RAM DeviceSQL Assembly (`opendj-formats` + `opendj-export`):**
   - Build the entire 4,096-byte page graph for `export.pdb` (20 `DJDB*` tables) and `exportExt.pdb` (9 `DJED*` tables) in contiguous RAM (~12 MB for 10k tracks; target <150 ms) and write each database sequentially once.
   - Enforce exact wire quirks: Track `slot[0]` ISRC `0x90 0x03` ASCII encoding, UTF-16LE `USBANLZ/P0XX/YYYYYYYY` (`23497`/`37813`/`%200003`) hash, NFC + 10 inhibited characters + 48-char `/Contents/` component truncation, `(id // 20) + 1` artwork buckets (80×80 & 240×240 `a<id>{,_m}.jpg`), and CRC-16-XMODEM `*SETTING*.DAT`.
   - Enforce legacy DeviceSQL safety: warn and auto-split playlists exceeding 1,000 tracks.
2. **Parallel CPU Prep + Directory-Sorted Sequential USB Streaming:**
   - Up to 8 CPU workers sanitize paths, inject `PCOB`/`PCO2` cues, scramble `PSSI` (`"Kanzen-niRikaishita"`), and resize artwork in RAM.
   - A flash-adaptive writer (`Q = 1–2` for FAT32/USB 3.0, `Q = 4–6` for USB 3.2 Gen 2) streams files in directory-sorted phases (Audio 2–4 MB buffers → `P0XX`-sorted ANLZ → `%05d`-sorted Artwork → DBs + settings + manifest) with zero per-file `_fsync()` and one final volume sync.
3. **O(1) Incremental Sync (`opendsync.manifest`) + Safe Reconciliation:**
   - Store a compact binary manifest (`PIONEER/rekordbox/opendsync.manifest`) keyed by `(track_uuid, audio_xxhash64, meta_hash, cue_hash, anlz_hash, art_hash)` for <35 ms RAM diffs and single `statvfs()` pre-flight checks.
   - When syncing to an existing USB stick without `opendsync.manifest`, parse and safely reconcile existing `export.pdb` contents before applying deltas.

## Consequences

- Eliminates ~60k+ random USB DB commits and ~30k ANLZ `_fsync()` flushes, reaching ~85% of sequential flash ceilings on USB 3.0 and delivering 10–16× faster cold exports (and 40–100× faster incremental/cue syncs) on USB 3.2 Gen 2.
- Targets unencrypted legacy DeviceSQL rather than encrypted SQLCipher `exportLibrary.db`, preserving full open-source interoperability with Pioneer/AlphaTheta hardware.
