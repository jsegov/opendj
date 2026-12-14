//! Non-waveform ANLZ sections: `PPTH`, `PVBR`, `PVB2`, `PQTZ`, `PQT2`, `PSSI`, and `PVDI`.

use opendj_core::{
    BeatAnalysisMode, BeatEntry, BeatGrid, CoreError, FlacSeekPoint, PVBR_ENTRY_COUNT, PhraseEntry,
    PhraseMood, SongStructure, VocalPresence,
};

use super::wire::{
    checked_u32_len, decode_utf16be_nul, encode_utf16be_nul, parse_section_prefix, read_i16_be,
    read_u8, read_u16_be, read_u32_be, read_u64_be, write_section_prefix,
};
use crate::{FormatError, Result};

/// 19-byte ASCII XOR key used by rekordbox (`ConvUSB_ScrambleSongStruct`) to scramble USB `PSSI` payloads.
pub const PSSI_SCRAMBLE_KEY: &[u8; 19] = b"Kanzen-niRikaishita";

/// Default `PQTZ +0x10` entry-size header word (`0x0008_0000`, high `u16` = 8 bytes/entry).
pub const PQTZ_DEFAULT_ENTRY_HEADER: u32 = 0x0008_0000;

/// Byte offset inside a `PSSI` section where the USB XOR scrambling boundary begins.
pub const PSSI_SCRAMBLE_OFFSET: usize = 0x12;

/// Applies (or reverses, since XOR is involutive) the rekordbox USB `PSSI` XOR mask to `payload`,
/// which corresponds to bytes `0x12..len_tag` of a `PSSI` section.
///
/// Exact algorithm verified 448/448 against `DeviceLibBackup` and `ConvUSB_ScrambleSongStruct`:
/// ```text
/// mask[i] = ((key[i] + (len_entries & 0xFF)) & 0xFF) ^ 0x80
/// payload[j] ^= mask[((seed % 19) + j) % 19]
/// ```
pub fn xor_pssi_payload(payload: &mut [u8], seed: u16, len_entries: u16) {
    let entries_low = len_entries.to_le_bytes()[0];
    let start = usize::from(seed % 19);
    for (idx, byte) in payload.iter_mut().enumerate() {
        let key_byte = PSSI_SCRAMBLE_KEY[(start + idx) % 19];
        let mask = key_byte.wrapping_add(entries_low) ^ 0x80;
        *byte ^= mask;
    }
}

/// Returns `true` if `payload_from_0x12` (bytes `0x12..len_tag` of a `PSSI` section) matches
/// an unscrambled `PSSI` header (`mood` in `1..=3`, 6 zero bytes at `+0x14..+0x1a`, 2 zero bytes at `+0x1e..+0x20`).
#[must_use]
pub fn is_pssi_unscrambled_payload(payload_from_0x12: &[u8]) -> bool {
    if payload_from_0x12.len() < 14 {
        return false;
    }
    let mood = u16::from_be_bytes([payload_from_0x12[0], payload_from_0x12[1]]);
    matches!(mood, 1..=3)
        && payload_from_0x12[2..8] == [0; 6]
        && payload_from_0x12[12..14] == [0; 2]
}

/// `PPTH` (`.DAT` / `.EXT` / `.2EX`) — NUL-terminated `UTF-16BE` audio file path (`len_header = 16`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PpthSection {
    /// Decoded audio file path (e.g., `"?/track.aiff"` locally or `"/Contents/..."` on USB).
    pub path: String,
}

impl PpthSection {
    /// `FourCC` magic `"PPTH"`.
    pub const TAG: [u8; 4] = *b"PPTH";
    /// Standard header size in bytes (`0x10`).
    pub const HEADER_LEN: u32 = 16;

    /// Creates a new `PPTH` section for `path`.
    #[must_use]
    pub fn new(path: impl Into<String>) -> Self {
        Self { path: path.into() }
    }

    /// Parses a `PPTH` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] on invalid header, out-of-bounds `len_path`, or malformed `UTF-16BE`.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PPTH", Self::TAG, 16)?;
        let len_path_u32 = read_u32_be(buf, 12, "PPTH")?;
        let len_path = usize::try_from(len_path_u32).map_err(|_| FormatError::InvalidLength {
            tag: "PPTH",
            length: len_path_u32,
        })?;
        let body = &buf[len_header..len_tag];
        if len_path != body.len() {
            return Err(FormatError::InvalidLength {
                tag: "PPTH",
                length: len_path_u32,
            });
        }
        let path = decode_utf16be_nul(body, "PPTH")?;
        Ok(Self { path })
    }

    /// Appends the wire encoding of this `PPTH` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if the encoded path exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let encoded = encode_utf16be_nul(&self.path);
        let len_path = checked_u32_len(encoded.len(), "PPTH")?;
        let len_tag = Self::HEADER_LEN
            .checked_add(len_path)
            .ok_or(FormatError::InvalidLength {
                tag: "PPTH",
                length: u32::MAX,
            })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&len_path.to_be_bytes());
        out.extend_from_slice(&encoded);
        Ok(())
    }
}

/// `PVBR` (`.DAT`) — MP3 VBR 401-entry seek table (`len_header = 16`, `len_tag = 1620`).
///
/// Contains 400 byte offsets at 1/400th track intervals followed by the total MP3 byte size at `[400]`
/// (all zeroes for non-MP3 audio files).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PvbrSection {
    /// Reserved word at `+0x0c` (always `0`).
    pub reserved: u32,
    /// 401 big-endian `u32` seek table values (`[0..400]` interval offsets + `[400]` byte length).
    pub entries: Vec<u32>,
}

impl Default for PvbrSection {
    fn default() -> Self {
        Self {
            reserved: 0,
            entries: vec![0; PVBR_ENTRY_COUNT],
        }
    }
}

impl PvbrSection {
    /// `FourCC` magic `"PVBR"`.
    pub const TAG: [u8; 4] = *b"PVBR";
    /// Standard header size in bytes (`0x10`).
    pub const HEADER_LEN: u32 = 16;
    /// Standard total section size in bytes (`16 + 401 * 4 = 1620`).
    pub const STANDARD_LEN: u32 = 1_620;

    /// Constructs a `PVBR` section from 401 entries (zero-padded or validated to [`PVBR_ENTRY_COUNT`]).
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if `entries.len() != 401`.
    pub fn new(entries: Vec<u32>) -> Result<Self> {
        if entries.len() != PVBR_ENTRY_COUNT {
            return Err(FormatError::InvalidLength {
                tag: "PVBR",
                length: checked_u32_len(entries.len(), "PVBR")?,
            });
        }
        Ok(Self {
            reserved: 0,
            entries,
        })
    }

    /// Parses a `PVBR` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the header is invalid or the body is not `401 × 4` bytes.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PVBR", Self::TAG, 16)?;
        let reserved = read_u32_be(buf, 12, "PVBR")?;
        let body = &buf[len_header..len_tag];
        if body.len() != PVBR_ENTRY_COUNT * 4 {
            return Err(FormatError::InvalidLength {
                tag: "PVBR",
                length: checked_u32_len(len_tag, "PVBR")?,
            });
        }
        let (chunks, _) = body.as_chunks::<4>();
        let entries = chunks.iter().map(|&c| u32::from_be_bytes(c)).collect();
        Ok(Self { reserved, entries })
    }

    /// Appends the wire encoding of this `PVBR` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if `entries.len() != 401`.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        if self.entries.len() != PVBR_ENTRY_COUNT {
            return Err(FormatError::InvalidLength {
                tag: "PVBR",
                length: checked_u32_len(self.entries.len(), "PVBR")?,
            });
        }
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, Self::STANDARD_LEN);
        out.extend_from_slice(&self.reserved.to_be_bytes());
        out.reserve(PVBR_ENTRY_COUNT * 4);
        for &val in &self.entries {
            out.extend_from_slice(&val.to_be_bytes());
        }
        Ok(())
    }
}

/// `PVB2` (`.EXT`) — FLAC seek table (`len_header = 32`, `20`-byte `FLAC__StreamMetadata_SeekPoint` entries).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pvb2Section {
    /// Header version/flags at `+0x0c` (must be `0` in rekordbox `read_pmai_ext_seek_table`).
    pub version: u16,
    /// Reserved word at `+0x0e` (typically `0`).
    pub reserved: u16,
    /// Total decoded PCM samples in the FLAC stream (`+0x10`).
    pub total_samples: u64,
    /// Sequence of 20-byte [`FlacSeekPoint`] records.
    pub seek_points: Vec<FlacSeekPoint>,
}

impl Pvb2Section {
    /// `FourCC` magic `"PVB2"`.
    pub const TAG: [u8; 4] = *b"PVB2";
    /// Standard header size in bytes (`0x20`).
    pub const HEADER_LEN: u32 = 32;
    /// Standard entry size in bytes (`20`).
    pub const ENTRY_SIZE: u32 = 20;

    /// Creates a new `PVB2` FLAC seek table section.
    #[must_use]
    pub const fn new(total_samples: u64, seek_points: Vec<FlacSeekPoint>) -> Self {
        Self {
            version: 0,
            reserved: 0,
            total_samples,
            seek_points,
        }
    }

    /// Parses a `PVB2` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the header, version (`0`), entry size (`20`), or body size is invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PVB2", Self::TAG, 32)?;
        let version = read_u16_be(buf, 12, "PVB2")?;
        if version != 0 {
            return Err(FormatError::InvalidField {
                context: "PVB2",
                detail: format!("unsupported PVB2 version {version} (expected 0)"),
            });
        }
        let reserved = read_u16_be(buf, 14, "PVB2")?;
        let total_samples = read_u64_be(buf, 16, "PVB2")?;
        let num_entries_u32 = read_u32_be(buf, 24, "PVB2")?;
        let entry_size = read_u32_be(buf, 28, "PVB2")?;
        if entry_size != Self::ENTRY_SIZE {
            return Err(FormatError::InvalidField {
                context: "PVB2",
                detail: format!("expected entry_size 20, got {entry_size}"),
            });
        }
        let num_entries =
            usize::try_from(num_entries_u32).map_err(|_| FormatError::InvalidLength {
                tag: "PVB2",
                length: num_entries_u32,
            })?;
        let expected_bytes = num_entries
            .checked_mul(20)
            .ok_or(FormatError::InvalidLength {
                tag: "PVB2",
                length: num_entries_u32,
            })?;
        let body = &buf[len_header..len_tag];
        if body.len() != expected_bytes {
            return Err(FormatError::InvalidLength {
                tag: "PVB2",
                length: num_entries_u32,
            });
        }
        let (chunks, _) = body.as_chunks::<20>();
        let seek_points = chunks
            .iter()
            .map(|c| FlacSeekPoint {
                sample_number: u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
                stream_offset: u64::from_be_bytes([
                    c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15],
                ]),
                frame_samples: u32::from_be_bytes([c[16], c[17], c[18], c[19]]),
            })
            .collect();
        Ok(Self {
            version,
            reserved,
            total_samples,
            seek_points,
        })
    }

    /// Appends the wire encoding of this `PVB2` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let num_entries = checked_u32_len(self.seek_points.len(), "PVB2")?;
        let body_len =
            num_entries
                .checked_mul(Self::ENTRY_SIZE)
                .ok_or(FormatError::InvalidLength {
                    tag: "PVB2",
                    length: u32::MAX,
                })?;
        let len_tag = Self::HEADER_LEN
            .checked_add(body_len)
            .ok_or(FormatError::InvalidLength {
                tag: "PVB2",
                length: u32::MAX,
            })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&self.version.to_be_bytes());
        out.extend_from_slice(&self.reserved.to_be_bytes());
        out.extend_from_slice(&self.total_samples.to_be_bytes());
        out.extend_from_slice(&num_entries.to_be_bytes());
        out.extend_from_slice(&Self::ENTRY_SIZE.to_be_bytes());
        out.reserve(self.seek_points.len().saturating_mul(20));
        for sp in &self.seek_points {
            out.extend_from_slice(&sp.sample_number.to_be_bytes());
            out.extend_from_slice(&sp.stream_offset.to_be_bytes());
            out.extend_from_slice(&sp.frame_samples.to_be_bytes());
        }
        Ok(())
    }
}

/// Single 8-byte millisecond beat entry shared by `PQTZ` and `PQT2` first/last beat anchors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PqtzBeat {
    /// Beat position within a 4/4 bar (`1..=4`, where `1` is the downbeat).
    pub beat_num: u16,
    /// Instantaneous tempo as `BPM * 100`.
    pub bpm_x100: u16,
    /// Beat timestamp in integer milliseconds.
    pub time_ms: u32,
}

impl PqtzBeat {
    /// Parses an 8-byte big-endian `PQTZ` beat record at `offset`.
    pub(crate) fn parse_at(buf: &[u8], offset: usize, context: &'static str) -> Result<Self> {
        Ok(Self {
            beat_num: read_u16_be(buf, offset, context)?,
            bpm_x100: read_u16_be(buf, offset + 2, context)?,
            time_ms: read_u32_be(buf, offset + 4, context)?,
        })
    }

    /// Appends the 8-byte big-endian wire encoding to `out`.
    pub(crate) fn write_to(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.beat_num.to_be_bytes());
        out.extend_from_slice(&self.bpm_x100.to_be_bytes());
        out.extend_from_slice(&self.time_ms.to_be_bytes());
    }
}

impl From<&BeatEntry> for PqtzBeat {
    fn from(entry: &BeatEntry) -> Self {
        Self {
            beat_num: entry.beat_num,
            bpm_x100: entry.bpm_x100,
            time_ms: entry.time_ms,
        }
    }
}

/// `PQTZ` (`.DAT`) — standard millisecond-precision beatgrid (`len_header = 24`, `8` bytes/beat).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PqtzSection {
    /// Header flags / reserved field at `+0x0c` (observed `0x0000_0000`).
    pub flags: u32,
    /// Entry-size header word at `+0x10` (observed `0x0008_0000`).
    pub entry_header: u32,
    /// Ordered 8-byte beat records.
    pub beats: Vec<PqtzBeat>,
}

impl PqtzSection {
    /// `FourCC` magic `"PQTZ"`.
    pub const TAG: [u8; 4] = *b"PQTZ";
    /// Standard header size in bytes (`0x18`).
    pub const HEADER_LEN: u32 = 24;
    /// Bytes per beat entry (`8`).
    pub const ENTRY_SIZE: usize = 8;

    /// Builds a `PQTZ` section from a [`BeatGrid`].
    #[must_use]
    pub fn from_beat_grid(grid: &BeatGrid) -> Self {
        Self {
            flags: 0,
            entry_header: PQTZ_DEFAULT_ENTRY_HEADER,
            beats: grid.entries.iter().map(PqtzBeat::from).collect(),
        }
    }

    /// Computes the exact 32-bit `PQTZ` checksum stored at `PQT2 +0x2c`:
    /// `sum(beat_num + bpm_x100 + time_ms) mod 2^32`.
    #[must_use]
    pub fn checksum(&self) -> u32 {
        self.beats.iter().fold(0_u32, |acc, b| {
            acc.wrapping_add(u32::from(b.beat_num))
                .wrapping_add(u32::from(b.bpm_x100))
                .wrapping_add(b.time_ms)
        })
    }

    /// Parses a `PQTZ` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if header fields or entry count disagree with the section size.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PQTZ", Self::TAG, 24)?;
        let flags = read_u32_be(buf, 12, "PQTZ")?;
        let entry_header = read_u32_be(buf, 16, "PQTZ")?;
        let num_beats_u32 = read_u32_be(buf, 20, "PQTZ")?;
        let num_beats = usize::try_from(num_beats_u32).map_err(|_| FormatError::InvalidLength {
            tag: "PQTZ",
            length: num_beats_u32,
        })?;
        let expected_bytes =
            num_beats
                .checked_mul(Self::ENTRY_SIZE)
                .ok_or(FormatError::InvalidLength {
                    tag: "PQTZ",
                    length: num_beats_u32,
                })?;
        let body = &buf[len_header..len_tag];
        if body.len() != expected_bytes {
            return Err(FormatError::InvalidLength {
                tag: "PQTZ",
                length: num_beats_u32,
            });
        }
        let mut beats = Vec::with_capacity(num_beats);
        let (chunks, _) = body.as_chunks::<8>();
        for chunk in chunks {
            beats.push(PqtzBeat {
                beat_num: u16::from_be_bytes([chunk[0], chunk[1]]),
                bpm_x100: u16::from_be_bytes([chunk[2], chunk[3]]),
                time_ms: u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            });
        }
        Ok(Self {
            flags,
            entry_header,
            beats,
        })
    }

    /// Appends the wire encoding of this `PQTZ` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let num_beats = checked_u32_len(self.beats.len(), "PQTZ")?;
        let body_len = num_beats.checked_mul(8).ok_or(FormatError::InvalidLength {
            tag: "PQTZ",
            length: u32::MAX,
        })?;
        let len_tag = Self::HEADER_LEN
            .checked_add(body_len)
            .ok_or(FormatError::InvalidLength {
                tag: "PQTZ",
                length: u32::MAX,
            })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&self.flags.to_be_bytes());
        out.extend_from_slice(&self.entry_header.to_be_bytes());
        out.extend_from_slice(&num_beats.to_be_bytes());
        out.reserve(self.beats.len().saturating_mul(Self::ENTRY_SIZE));
        for &beat in &self.beats {
            beat.write_to(out);
        }
        Ok(())
    }
}

/// `PQT2` (`.EXT`) — extended sub-millisecond beatgrid (`len_header = 56` or legacy `48`, `2` bytes/beat).
///
/// Stores first/last `PQTZ` beat anchors (`+0x18`, `+0x20`), the 32-bit `PQTZ` checksum (`+0x2c`),
/// and per-beat microsecond fractions `0..=999`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pqt2Section {
    /// Whether to serialize the modern 56-byte (`0x38`) header (`true`) or legacy 48-byte (`0x30`) header.
    pub has_extended_header: bool,
    /// Reserved word at `+0x0c` (typically `0`).
    pub reserved0: u32,
    /// Analysis mode byte at `+0x10` (`0x01` = Normal, `0x02` = Dynamic).
    pub beat_analysis_type: u8,
    /// Reserved byte at `+0x11` (typically `0`).
    pub reserved1: u8,
    /// Fine beat-adjust offset at `+0x14`.
    pub beat_adjust_offset: i16,
    /// Reserved word at `+0x16` (typically `0`).
    pub reserved2: u16,
    /// Exact copy of `PQTZ.beats[0]` at `+0x18` (zeroed when empty).
    pub first_beat: PqtzBeat,
    /// Exact copy of `PQTZ.beats[num_beats - 1]` at `+0x20` (zeroed when empty).
    pub last_beat: PqtzBeat,
    /// 32-bit `PQTZ` checksum at `+0x2c`: `sum(beat_num + bpm_x100 + time_ms) & 0xFFFF_FFFF`.
    pub pqtz_checksum: u32,
    /// Beat number offset at `+0x30` (present when `len_header == 56`).
    pub beat_num_offset: u32,
    /// Reserved word at `+0x34` (present when `len_header == 56`).
    pub reserved3: u32,
    /// Sub-millisecond microsecond fraction (`0..=999`) for each beat.
    pub time_us: Vec<u16>,
}

impl Pqt2Section {
    /// `FourCC` magic `"PQT2"`.
    pub const TAG: [u8; 4] = *b"PQT2";
    /// Legacy header size in bytes (`0x30`).
    pub const LEGACY_HEADER_LEN: u32 = 48;
    /// Standard rekordbox 6/7 header size in bytes (`0x38`).
    pub const HEADER_LEN: u32 = 56;
    /// Bytes per microsecond entry (`2`).
    pub const ENTRY_SIZE: u16 = 2;

    /// Builds a validated `PQT2` section (56-byte header) from a [`BeatGrid`], automatically
    /// computing exact first/last beat anchors and the 32-bit `PQTZ` checksum.
    ///
    /// # Errors
    /// Returns [`FormatError::Core`] if any beat entry has `time_us > 999`.
    pub fn from_beat_grid(grid: &BeatGrid) -> Result<Self> {
        let mut time_us = Vec::with_capacity(grid.entries.len());
        for entry in &grid.entries {
            if entry.time_us > 999 {
                return Err(FormatError::Core(CoreError::InvalidMicrosecond(
                    entry.time_us,
                )));
            }
            time_us.push(entry.time_us);
        }
        let first_beat = grid.first_beat().map(PqtzBeat::from).unwrap_or_default();
        let last_beat = grid.last_beat().map(PqtzBeat::from).unwrap_or_default();
        Ok(Self {
            has_extended_header: true,
            reserved0: 0,
            beat_analysis_type: grid.mode.to_pqt2_byte(),
            reserved1: 0,
            beat_adjust_offset: grid.beat_adjust_offset,
            reserved2: 0,
            first_beat,
            last_beat,
            pqtz_checksum: grid.pqtz_checksum(),
            beat_num_offset: grid.beat_num_offset,
            reserved3: 0,
            time_us,
        })
    }

    /// Verifies that this `PQT2` section's beat count, first/last beat anchors, and 32-bit
    /// checksum match `pqtz` exactly.
    ///
    /// # Errors
    /// Returns [`FormatError::ChecksumMismatch`] or [`FormatError::InvalidField`] if out of sync.
    pub fn verify_against_pqtz(&self, pqtz: &PqtzSection) -> Result<()> {
        if self.time_us.len() != pqtz.beats.len() {
            return Err(FormatError::InvalidField {
                context: "PQT2",
                detail: format!(
                    "beat count mismatch: PQT2 has {}, PQTZ has {}",
                    self.time_us.len(),
                    pqtz.beats.len()
                ),
            });
        }
        let computed = pqtz.checksum();
        if self.pqtz_checksum != computed {
            return Err(FormatError::ChecksumMismatch {
                context: "PQT2",
                expected: self.pqtz_checksum,
                actual: computed,
            });
        }
        if let (Some(&first), Some(&last)) = (pqtz.beats.first(), pqtz.beats.last()) {
            if self.first_beat != first {
                return Err(FormatError::InvalidField {
                    context: "PQT2",
                    detail: format!(
                        "first_beat anchor mismatch: PQT2={:?}, PQTZ={first:?}",
                        self.first_beat
                    ),
                });
            }
            if self.last_beat != last {
                return Err(FormatError::InvalidField {
                    context: "PQT2",
                    detail: format!(
                        "last_beat anchor mismatch: PQT2={:?}, PQTZ={last:?}",
                        self.last_beat
                    ),
                });
            }
        }
        Ok(())
    }

    /// Parses a `PQT2` section from its complete raw bytes (supports both 56-byte and legacy 48-byte headers).
    ///
    /// # Errors
    /// Returns [`FormatError`] if header fields, entry size (`2`), body length, or `time_us` (`0..=999`) are invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PQT2", Self::TAG, 48)?;
        if len_header != 48 && len_header != 56 {
            return Err(FormatError::InvalidLength {
                tag: "PQT2",
                length: checked_u32_len(len_header, "PQT2")?,
            });
        }
        let reserved0 = read_u32_be(buf, 12, "PQT2")?;
        let beat_analysis_type = read_u8(buf, 16, "PQT2")?;
        let reserved1 = read_u8(buf, 17, "PQT2")?;
        let entry_size = read_u16_be(buf, 18, "PQT2")?;
        if entry_size != Self::ENTRY_SIZE {
            return Err(FormatError::InvalidField {
                context: "PQT2",
                detail: format!("expected entry_size 2, got {entry_size}"),
            });
        }
        let beat_adjust_offset = read_i16_be(buf, 20, "PQT2")?;
        let reserved2 = read_u16_be(buf, 22, "PQT2")?;
        let first_beat = PqtzBeat::parse_at(buf, 24, "PQT2")?;
        let last_beat = PqtzBeat::parse_at(buf, 32, "PQT2")?;
        let num_beats_u32 = read_u32_be(buf, 40, "PQT2")?;
        let pqtz_checksum = read_u32_be(buf, 44, "PQT2")?;

        let (has_extended_header, beat_num_offset, reserved3) = if len_header == 56 {
            (
                true,
                read_u32_be(buf, 48, "PQT2")?,
                read_u32_be(buf, 52, "PQT2")?,
            )
        } else {
            (false, 0, 0)
        };

        let num_beats = usize::try_from(num_beats_u32).map_err(|_| FormatError::InvalidLength {
            tag: "PQT2",
            length: num_beats_u32,
        })?;
        let expected_bytes = num_beats.checked_mul(2).ok_or(FormatError::InvalidLength {
            tag: "PQT2",
            length: num_beats_u32,
        })?;
        let body = &buf[len_header..len_tag];
        if body.len() != expected_bytes {
            return Err(FormatError::InvalidLength {
                tag: "PQT2",
                length: num_beats_u32,
            });
        }

        let mut time_us = Vec::with_capacity(num_beats);
        let (chunks, _) = body.as_chunks::<2>();
        for &chunk in chunks {
            let us = u16::from_be_bytes(chunk);
            if us > 999 {
                return Err(FormatError::Core(CoreError::InvalidMicrosecond(us)));
            }
            time_us.push(us);
        }

        Ok(Self {
            has_extended_header,
            reserved0,
            beat_analysis_type,
            reserved1,
            beat_adjust_offset,
            reserved2,
            first_beat,
            last_beat,
            pqtz_checksum,
            beat_num_offset,
            reserved3,
            time_us,
        })
    }

    /// Appends the wire encoding of this `PQT2` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if any `time_us > 999` or the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        for &us in &self.time_us {
            if us > 999 {
                return Err(FormatError::Core(CoreError::InvalidMicrosecond(us)));
            }
        }
        let header_len = if self.has_extended_header {
            Self::HEADER_LEN
        } else {
            Self::LEGACY_HEADER_LEN
        };
        let num_beats = checked_u32_len(self.time_us.len(), "PQT2")?;
        let body_len = num_beats.checked_mul(2).ok_or(FormatError::InvalidLength {
            tag: "PQT2",
            length: u32::MAX,
        })?;
        let len_tag = header_len
            .checked_add(body_len)
            .ok_or(FormatError::InvalidLength {
                tag: "PQT2",
                length: u32::MAX,
            })?;
        write_section_prefix(out, Self::TAG, header_len, len_tag);
        out.extend_from_slice(&self.reserved0.to_be_bytes());
        out.push(self.beat_analysis_type);
        out.push(self.reserved1);
        out.extend_from_slice(&Self::ENTRY_SIZE.to_be_bytes());
        out.extend_from_slice(&self.beat_adjust_offset.to_be_bytes());
        out.extend_from_slice(&self.reserved2.to_be_bytes());
        self.first_beat.write_to(out);
        self.last_beat.write_to(out);
        out.extend_from_slice(&num_beats.to_be_bytes());
        out.extend_from_slice(&self.pqtz_checksum.to_be_bytes());
        if self.has_extended_header {
            out.extend_from_slice(&self.beat_num_offset.to_be_bytes());
            out.extend_from_slice(&self.reserved3.to_be_bytes());
        }
        out.reserve(self.time_us.len().saturating_mul(2));
        for &us in &self.time_us {
            out.extend_from_slice(&us.to_be_bytes());
        }
        Ok(())
    }
}

/// Combines a `.DAT` [`PqtzSection`] and optional `.EXT` [`Pqt2Section`] into a validated
/// [`opendj_core::BeatGrid`].
///
/// When `pqt2` is present, verifies exact anchor and 32-bit `PQTZ` checksum agreement first.
///
/// # Errors
/// Returns [`FormatError`] if `PQT2` disagrees with `PQTZ` or any beat violates domain invariants.
pub fn combine_beat_grid(
    standard: &PqtzSection,
    extended: Option<&Pqt2Section>,
) -> Result<BeatGrid> {
    if let Some(ext) = extended {
        ext.verify_against_pqtz(standard)?;
    }
    let mut entries = Vec::with_capacity(standard.beats.len());
    for (idx, beat) in standard.beats.iter().enumerate() {
        let us = extended
            .and_then(|e| e.time_us.get(idx).copied())
            .unwrap_or(0);
        entries.push(BeatEntry::new(
            beat.beat_num,
            beat.bpm_x100,
            beat.time_ms,
            us,
        )?);
    }
    let (mode, beat_adjust_offset, beat_num_offset) = match extended {
        Some(ext) => (
            BeatAnalysisMode::from_pqt2_byte(ext.beat_analysis_type),
            ext.beat_adjust_offset,
            ext.beat_num_offset,
        ),
        None => (BeatAnalysisMode::Normal, 0, 0),
    };
    let grid = BeatGrid {
        mode,
        beat_adjust_offset,
        beat_num_offset,
        entries,
    };
    grid.validate()?;
    Ok(grid)
}

/// Wire-exact 24-byte (`12 × u16 BE`) phrase entry inside ANLZ `PSSI`.
///
/// Preserves all 12 big-endian words (including sub-phrase beat markers `beat2`/`beat3`/`beat4`)
/// for 100% lossless round-trips, while converting cleanly to/from [`opendj_core::PhraseEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PssiEntry {
    /// `+0x00`: 1-based phrase sequence index.
    pub index: u16,
    /// `+0x02`: 1-based beat number where the phrase starts.
    pub beat: u16,
    /// `+0x04`: phrase kind ID within the track's [`PhraseMood`].
    pub kind: u16,
    /// `+0x06`: sub-variant / lighting flag `k1`.
    pub k1: u16,
    /// `+0x08`: sub-variant / lighting flag `k2`.
    pub k2: u16,
    /// `+0x0a`: auxiliary flag `b` indicating whether `beat2..beat4` are populated.
    pub b_flag: u16,
    /// `+0x0c`: optional sub-phrase beat marker 2.
    pub beat2: u16,
    /// `+0x0e`: optional sub-phrase beat marker 3.
    pub beat3: u16,
    /// `+0x10`: optional sub-phrase beat marker 4.
    pub beat4: u16,
    /// `+0x12`: sub-variant / lighting flag `k3`.
    pub k3: u16,
    /// `+0x14`: fill-in presence flag (`0` or `1`).
    pub fill_in_flag: u16,
    /// `+0x16`: beat number where the fill-in starts when `fill_in_flag != 0`.
    pub fill_in_beat: u16,
}

impl From<PssiEntry> for PhraseEntry {
    fn from(entry: PssiEntry) -> Self {
        Self {
            index: entry.index,
            beat: entry.beat,
            kind: entry.kind,
            k1: entry.k1,
            k2: entry.k2,
            k3: entry.k3,
            b_flag: entry.b_flag,
            fill_in_flag: entry.fill_in_flag,
            fill_in_beat: entry.fill_in_beat,
        }
    }
}

impl From<PhraseEntry> for PssiEntry {
    fn from(entry: PhraseEntry) -> Self {
        Self {
            index: entry.index,
            beat: entry.beat,
            kind: entry.kind,
            k1: entry.k1,
            k2: entry.k2,
            b_flag: entry.b_flag,
            beat2: 0,
            beat3: 0,
            beat4: 0,
            k3: entry.k3,
            fill_in_flag: entry.fill_in_flag,
            fill_in_beat: entry.fill_in_beat,
        }
    }
}

/// `PSSI` (`.EXT`) — song structure / phrase analysis (`len_header = 32`, `24` bytes/phrase).
///
/// Supports both local macOS unscrambled `PSSI` and USB-exported XOR-scrambled `PSSI`
/// (`"Kanzen-niRikaishita"` mask from offset `0x12`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PssiSection {
    /// Unscrambled seed word at `+0x0c` (also `seed % 19` starting offset for USB XOR mask).
    pub seed: u16,
    /// Track energy mood at `+0x12` (`1` = High, `2` = Mid, `3` = Low).
    pub mood: PhraseMood,
    /// Final beat number of the last phrase at `+0x1a`.
    pub end_beat: u16,
    /// Styling / lighting bank bytes at `+0x1c..+0x1d` packed big-endian.
    pub bank: u16,
    /// Ordered 24-byte phrase entries.
    pub phrases: Vec<PssiEntry>,
    /// Whether this section was XOR-scrambled on wire (`false` locally, `true` on USB export).
    pub scrambled: bool,
}

impl PssiSection {
    /// `FourCC` magic `"PSSI"`.
    pub const TAG: [u8; 4] = *b"PSSI";
    /// Standard header size in bytes (`0x20`).
    pub const HEADER_LEN: u32 = 32;
    /// Standard entry size in bytes (`24` / `0x18`).
    pub const ENTRY_SIZE: u16 = 24;

    /// Builds a `PSSI` section from an [`opendj_core::SongStructure`].
    #[must_use]
    pub fn from_song_structure(structure: &SongStructure, scrambled: bool) -> Self {
        Self {
            seed: 0,
            mood: structure.mood,
            end_beat: structure.end_beat,
            bank: structure.bank,
            phrases: structure
                .phrases
                .iter()
                .copied()
                .map(PssiEntry::from)
                .collect(),
            scrambled,
        }
    }

    /// Converts this section into an [`opendj_core::SongStructure`].
    #[must_use]
    pub fn to_song_structure(&self) -> SongStructure {
        SongStructure {
            mood: self.mood,
            end_beat: self.end_beat,
            bank: self.bank,
            phrases: self
                .phrases
                .iter()
                .copied()
                .map(PhraseEntry::from)
                .collect(),
        }
    }

    /// Parses a `PSSI` section from its complete raw bytes, auto-detecting local unscrambled vs
    /// USB XOR-scrambled encoding.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the header, entry size (`24`), length, or mood is invalid even
    /// after attempting USB XOR descrambling.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PSSI", Self::TAG, 32)?;
        if len_header != 32 {
            return Err(FormatError::InvalidLength {
                tag: "PSSI",
                length: checked_u32_len(len_header, "PSSI")?,
            });
        }
        let seed = read_u16_be(buf, 12, "PSSI")?;
        let entry_size = read_u16_be(buf, 14, "PSSI")?;
        if entry_size != Self::ENTRY_SIZE {
            return Err(FormatError::InvalidField {
                context: "PSSI",
                detail: format!("expected len_entry_bytes 24, got {entry_size}"),
            });
        }
        let len_entries = read_u16_be(buf, 16, "PSSI")?;
        let expected_tag = 32_usize.checked_add(usize::from(len_entries) * 24).ok_or(
            FormatError::InvalidLength {
                tag: "PSSI",
                length: u32::from(len_entries),
            },
        )?;
        if len_tag != expected_tag {
            return Err(FormatError::InvalidLength {
                tag: "PSSI",
                length: checked_u32_len(len_tag, "PSSI")?,
            });
        }

        let raw_payload = &buf[PSSI_SCRAMBLE_OFFSET..len_tag];
        let (scrambled, owned_buf);
        let clear_payload: &[u8] = if is_pssi_unscrambled_payload(raw_payload) {
            scrambled = false;
            raw_payload
        } else {
            let mut descrambled = raw_payload.to_vec();
            xor_pssi_payload(&mut descrambled, seed, len_entries);
            if !is_pssi_unscrambled_payload(&descrambled) {
                return Err(FormatError::InvalidField {
                    context: "PSSI",
                    detail:
                        "PSSI payload failed both unscrambled and USB-descrambled header validation"
                            .to_owned(),
                });
            }
            scrambled = true;
            owned_buf = descrambled;
            &owned_buf
        };

        let mood_raw = u16::from_be_bytes([clear_payload[0], clear_payload[1]]);
        let mood = PhraseMood::from_u16(mood_raw)?;
        let end_beat = u16::from_be_bytes([clear_payload[8], clear_payload[9]]);
        let bank = u16::from_be_bytes([clear_payload[10], clear_payload[11]]);

        let entries_bytes = &clear_payload[14..];
        let mut phrases = Vec::with_capacity(usize::from(len_entries));
        let (chunks, _) = entries_bytes.as_chunks::<24>();
        for chunk in chunks {
            phrases.push(PssiEntry {
                index: u16::from_be_bytes([chunk[0], chunk[1]]),
                beat: u16::from_be_bytes([chunk[2], chunk[3]]),
                kind: u16::from_be_bytes([chunk[4], chunk[5]]),
                k1: u16::from_be_bytes([chunk[6], chunk[7]]),
                k2: u16::from_be_bytes([chunk[8], chunk[9]]),
                b_flag: u16::from_be_bytes([chunk[10], chunk[11]]),
                beat2: u16::from_be_bytes([chunk[12], chunk[13]]),
                beat3: u16::from_be_bytes([chunk[14], chunk[15]]),
                beat4: u16::from_be_bytes([chunk[16], chunk[17]]),
                k3: u16::from_be_bytes([chunk[18], chunk[19]]),
                fill_in_flag: u16::from_be_bytes([chunk[20], chunk[21]]),
                fill_in_beat: u16::from_be_bytes([chunk[22], chunk[23]]),
            });
        }

        Ok(Self {
            seed,
            mood,
            end_beat,
            bank,
            phrases,
            scrambled,
        })
    }

    /// Appends the wire encoding of this `PSSI` section to `out` using [`Self::scrambled`].
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if `phrases.len()` exceeds `u16::MAX`.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        self.write_to_with_scramble(out, self.scrambled)
    }

    /// Appends the wire encoding of this `PSSI` section to `out` with explicit `scramble` control
    /// (`false` = local unscrambled, `true` = USB XOR-scrambled).
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if `phrases.len()` exceeds `u16::MAX`.
    pub fn write_to_with_scramble(&self, out: &mut Vec<u8>, scramble: bool) -> Result<()> {
        let len_entries =
            u16::try_from(self.phrases.len()).map_err(|_| FormatError::InvalidLength {
                tag: "PSSI",
                length: u32::MAX,
            })?;
        let len_tag = Self::HEADER_LEN + u32::from(len_entries) * u32::from(Self::ENTRY_SIZE);
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&self.seed.to_be_bytes());
        out.extend_from_slice(&Self::ENTRY_SIZE.to_be_bytes());
        out.extend_from_slice(&len_entries.to_be_bytes());

        let scramble_start = out.len();
        out.extend_from_slice(&self.mood.to_u16().to_be_bytes());
        out.extend_from_slice(&[0_u8; 6]);
        out.extend_from_slice(&self.end_beat.to_be_bytes());
        out.extend_from_slice(&self.bank.to_be_bytes());
        out.extend_from_slice(&[0_u8; 2]);

        out.reserve(self.phrases.len().saturating_mul(24));
        for entry in &self.phrases {
            for word in [
                entry.index,
                entry.beat,
                entry.kind,
                entry.k1,
                entry.k2,
                entry.b_flag,
                entry.beat2,
                entry.beat3,
                entry.beat4,
                entry.k3,
                entry.fill_in_flag,
                entry.fill_in_beat,
            ] {
                out.extend_from_slice(&word.to_be_bytes());
            }
        }

        if scramble {
            xor_pssi_payload(&mut out[scramble_start..], self.seed, len_entries);
        }
        Ok(())
    }
}

/// `PVDI` (`.2EX`) — per-frame vocal detection info (`len_header = 24`, `1` byte/frame in `0..=4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PvdiSection {
    /// Reserved word at `+0x0c` (typically `0`).
    pub reserved: u16,
    /// Analysis hop size in samples at `+0x0e` (rekordbox default: `1024`).
    pub hop_samples: u16,
    /// Analysis sample rate in Hz at `+0x10` (rekordbox default: `22_050`).
    pub sample_rate_hz: u16,
    /// Per-frame vocal presence levels (`0..=4`).
    pub levels: Vec<u8>,
}

impl PvdiSection {
    /// `FourCC` magic `"PVDI"`.
    pub const TAG: [u8; 4] = *b"PVDI";
    /// Standard header size in bytes (`0x18`).
    pub const HEADER_LEN: u32 = 24;
    /// Bytes per frame (`1`).
    pub const ENTRY_SIZE: u16 = 1;

    /// Constructs a `PVDI` section from an [`opendj_core::VocalPresence`].
    ///
    /// # Errors
    /// Returns [`FormatError::Core`] if any level exceeds `4`.
    pub fn from_vocal_presence(vocal: &VocalPresence) -> Result<Self> {
        vocal.validate()?;
        Ok(Self {
            reserved: 0,
            hop_samples: vocal.hop_samples,
            sample_rate_hz: vocal.sample_rate_hz,
            levels: vocal.levels.clone(),
        })
    }

    /// Converts this section into an [`opendj_core::VocalPresence`].
    #[must_use]
    pub fn to_vocal_presence(&self) -> VocalPresence {
        VocalPresence {
            hop_samples: self.hop_samples,
            sample_rate_hz: self.sample_rate_hz,
            levels: self.levels.clone(),
        }
    }

    /// Parses a `PVDI` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the header, entry size (`1`), length, or vocal levels (`0..=4`) are invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PVDI", Self::TAG, 24)?;
        let reserved = read_u16_be(buf, 12, "PVDI")?;
        let hop_samples = read_u16_be(buf, 14, "PVDI")?;
        let sample_rate_hz = read_u16_be(buf, 16, "PVDI")?;
        let entry_size = read_u16_be(buf, 18, "PVDI")?;
        if entry_size != Self::ENTRY_SIZE {
            return Err(FormatError::InvalidField {
                context: "PVDI",
                detail: format!("expected entry_size 1, got {entry_size}"),
            });
        }
        let len_entries_u32 = read_u32_be(buf, 20, "PVDI")?;
        let len_entries =
            usize::try_from(len_entries_u32).map_err(|_| FormatError::InvalidLength {
                tag: "PVDI",
                length: len_entries_u32,
            })?;
        let body = &buf[len_header..len_tag];
        if body.len() != len_entries {
            return Err(FormatError::InvalidLength {
                tag: "PVDI",
                length: len_entries_u32,
            });
        }
        for &level in body {
            if level > 4 {
                return Err(FormatError::Core(CoreError::InvalidVocalLevel(level)));
            }
        }
        Ok(Self {
            reserved,
            hop_samples,
            sample_rate_hz,
            levels: body.to_vec(),
        })
    }

    /// Appends the wire encoding of this `PVDI` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if any level exceeds `4` or the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        for &level in &self.levels {
            if level > 4 {
                return Err(FormatError::Core(CoreError::InvalidVocalLevel(level)));
            }
        }
        let len_entries = checked_u32_len(self.levels.len(), "PVDI")?;
        let len_tag =
            Self::HEADER_LEN
                .checked_add(len_entries)
                .ok_or(FormatError::InvalidLength {
                    tag: "PVDI",
                    length: u32::MAX,
                })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&self.reserved.to_be_bytes());
        out.extend_from_slice(&self.hop_samples.to_be_bytes());
        out.extend_from_slice(&self.sample_rate_hz.to_be_bytes());
        out.extend_from_slice(&Self::ENTRY_SIZE.to_be_bytes());
        out.extend_from_slice(&len_entries.to_be_bytes());
        out.extend_from_slice(&self.levels);
        Ok(())
    }
}
