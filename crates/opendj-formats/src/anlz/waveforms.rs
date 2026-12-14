//! All 8 rekordbox ANLZ waveform sections (`PWAV`, `PWV2`–`PWV7`, `PWVC`).
//!
//! **Critical naming invariant** verified against rekordbox 7.2.14 (`CMusicAnalyzeFile`) and
//! 688 real `.2EX` files:
//! - [`Pwv6Section`] (`PWV6`) is the fixed **1,200-column Preview (Whole)** 3-band waveform.
//! - [`Pwv7Section`] (`PWV7`) is the **150 fps Detailed (Scroll)** 3-band waveform.
//! - [`Pwv4Section`] (`PWV4`) stores **signed `i8`** 6-byte entries (`byte[1]` is the negative trough).

use opendj_core::DEFAULT_PWVC;

use super::wire::{
    checked_u32_len, parse_section_prefix, read_u8, read_u16_be, read_u32_be, write_section_prefix,
};
use crate::{FormatError, Result};

/// Default `PWAV` / `PWV2` header flags word (`0x0001_0000`).
pub const PWAV_DEFAULT_FLAGS: u32 = 0x0001_0000;

/// Default detailed scroll waveform frame rate (`150` Hz / `0x0096`).
pub const WAVEFORM_DETAILED_FPS: u16 = 150;

/// Default `PWV5` color bit-depth per RGB channel (`3` bits).
pub const PWV5_RGB_BITS: u8 = 3;

/// Default `PWV5` height bit-depth (`5` bits).
pub const PWV5_HEIGHT_BITS: u8 = 5;

/// Unpacks a monochrome/blue waveform bar byte (`PWAV` or `PWV3`) into `(whiteness, height)`.
///
/// - `whiteness`: bits `7..5` (`0..=7`)
/// - `height`: bits `4..0` (`0..=31`)
#[must_use]
pub const fn unpack_mono_bar(byte: u8) -> (u8, u8) {
    ((byte >> 5) & 0x07, byte & 0x1F)
}

/// Packs `(whiteness, height)` into a monochrome/blue waveform bar byte (`PWAV` or `PWV3`).
///
/// Values are masked to 3 bits for `whiteness` and 5 bits for `height`.
#[must_use]
pub const fn pack_mono_bar(whiteness: u8, height: u8) -> u8 {
    ((whiteness & 0x07) << 5) | (height & 0x1F)
}

/// Unpacks a big-endian `PWV5` entry (`RRRGGGBBBHHHHH00`) into `(r, g, b, height)`.
///
/// - `r`, `g`, `b`: 3-bit channels (`0..=7`)
/// - `height`: 5-bit bar height (`0..=31`)
#[must_use]
pub const fn unpack_pwv5(word: u16) -> (u8, u8, u8, u8) {
    let r = ((word >> 13) & 0x07) as u8;
    let g = ((word >> 10) & 0x07) as u8;
    let b = ((word >> 7) & 0x07) as u8;
    let height = ((word >> 2) & 0x1F) as u8;
    (r, g, b, height)
}

/// Packs `(r, g, b, height)` into a `PWV5` `u16` (`RRRGGGBBBHHHHH00`, low 2 bits always `0`).
#[must_use]
pub const fn pack_pwv5(r: u8, g: u8, b: u8, height: u8) -> u16 {
    (((r & 0x07) as u16) << 13)
        | (((g & 0x07) as u16) << 10)
        | (((b & 0x07) as u16) << 7)
        | (((height & 0x1F) as u16) << 2)
}

/// `PWAV` (`.DAT`) — 400-column preview monochrome/blue waveform (`len_header = 20`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PwavSection {
    /// Header flags at `+0x10` (rekordbox constant `0x0001_0000`).
    pub flags: u32,
    /// Per-column bytes (`bits 7..5` whiteness, `bits 4..0` height; 400 bytes in standard `.DAT`).
    pub entries: Vec<u8>,
}

impl PwavSection {
    /// `FourCC` magic `"PWAV"`.
    pub const TAG: [u8; 4] = *b"PWAV";
    /// Standard header size in bytes (`0x14`).
    pub const HEADER_LEN: u32 = 20;

    /// Creates a `PWAV` section with standard rekordbox flags (`0x0001_0000`).
    #[must_use]
    pub const fn new(entries: Vec<u8>) -> Self {
        Self {
            flags: PWAV_DEFAULT_FLAGS,
            entries,
        }
    }

    /// Parses a `PWAV` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the magic, header length, or entry count is invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PWAV", Self::TAG, 20)?;
        let len_entries_u32 = read_u32_be(buf, 12, "PWAV")?;
        let flags = read_u32_be(buf, 16, "PWAV")?;
        let len_entries =
            usize::try_from(len_entries_u32).map_err(|_| FormatError::InvalidLength {
                tag: "PWAV",
                length: len_entries_u32,
            })?;
        let body = &buf[len_header..len_tag];
        if body.len() != len_entries {
            return Err(FormatError::InvalidLength {
                tag: "PWAV",
                length: len_entries_u32,
            });
        }
        Ok(Self {
            flags,
            entries: body.to_vec(),
        })
    }

    /// Appends the wire encoding of this `PWAV` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let len_entries = checked_u32_len(self.entries.len(), "PWAV")?;
        let len_tag =
            Self::HEADER_LEN
                .checked_add(len_entries)
                .ok_or(FormatError::InvalidLength {
                    tag: "PWAV",
                    length: u32::MAX,
                })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&len_entries.to_be_bytes());
        out.extend_from_slice(&self.flags.to_be_bytes());
        out.extend_from_slice(&self.entries);
        Ok(())
    }
}

/// `PWV2` (`.DAT`) — 100-column tiny preview monochrome waveform (`len_header = 20`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pwv2Section {
    /// Header flags at `+0x10` (rekordbox constant `0x0001_0000`).
    pub flags: u32,
    /// Per-column bytes (`bits 3..0` height `1..=15`; 100 bytes in standard `.DAT`).
    pub entries: Vec<u8>,
}

impl Pwv2Section {
    /// `FourCC` magic `"PWV2"`.
    pub const TAG: [u8; 4] = *b"PWV2";
    /// Standard header size in bytes (`0x14`).
    pub const HEADER_LEN: u32 = 20;

    /// Creates a `PWV2` section with standard rekordbox flags (`0x0001_0000`).
    #[must_use]
    pub const fn new(entries: Vec<u8>) -> Self {
        Self {
            flags: PWAV_DEFAULT_FLAGS,
            entries,
        }
    }

    /// Parses a `PWV2` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the magic, header length, or entry count is invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PWV2", Self::TAG, 20)?;
        let len_entries_u32 = read_u32_be(buf, 12, "PWV2")?;
        let flags = read_u32_be(buf, 16, "PWV2")?;
        let len_entries =
            usize::try_from(len_entries_u32).map_err(|_| FormatError::InvalidLength {
                tag: "PWV2",
                length: len_entries_u32,
            })?;
        let body = &buf[len_header..len_tag];
        if body.len() != len_entries {
            return Err(FormatError::InvalidLength {
                tag: "PWV2",
                length: len_entries_u32,
            });
        }
        Ok(Self {
            flags,
            entries: body.to_vec(),
        })
    }

    /// Appends the wire encoding of this `PWV2` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let len_entries = checked_u32_len(self.entries.len(), "PWV2")?;
        let len_tag =
            Self::HEADER_LEN
                .checked_add(len_entries)
                .ok_or(FormatError::InvalidLength {
                    tag: "PWV2",
                    length: u32::MAX,
                })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&len_entries.to_be_bytes());
        out.extend_from_slice(&self.flags.to_be_bytes());
        out.extend_from_slice(&self.entries);
        Ok(())
    }
}

/// `PWV3` (`.EXT`) — 150 fps detailed monochrome/blue scroll waveform (`len_header = 24`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pwv3Section {
    /// Reserved word at `+0x0c` (typically `0`).
    pub reserved0: u16,
    /// Frame rate in Hz at `+0x14` (rekordbox standard: `150`).
    pub fps: u16,
    /// Reserved word at `+0x16` (typically `0`).
    pub reserved1: u16,
    /// Detailed monochrome entries (`bits 7..5` whiteness, `bits 4..0` height).
    pub entries: Vec<u8>,
}

impl Pwv3Section {
    /// `FourCC` magic `"PWV3"`.
    pub const TAG: [u8; 4] = *b"PWV3";
    /// Standard header size in bytes (`0x18`).
    pub const HEADER_LEN: u32 = 24;
    /// Bytes per entry (`1`).
    pub const ENTRY_SIZE: u16 = 1;

    /// Creates a standard 150 fps `PWV3` section.
    #[must_use]
    pub const fn new(entries: Vec<u8>) -> Self {
        Self {
            reserved0: 0,
            fps: WAVEFORM_DETAILED_FPS,
            reserved1: 0,
            entries,
        }
    }

    /// Parses a `PWV3` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if header fields, entry size, or payload length are invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PWV3", Self::TAG, 24)?;
        let reserved0 = read_u16_be(buf, 12, "PWV3")?;
        let entry_size = read_u16_be(buf, 14, "PWV3")?;
        if entry_size != Self::ENTRY_SIZE {
            return Err(FormatError::InvalidField {
                context: "PWV3",
                detail: format!("expected entry_size 1, got {entry_size}"),
            });
        }
        let len_entries_u32 = read_u32_be(buf, 16, "PWV3")?;
        let fps = read_u16_be(buf, 20, "PWV3")?;
        let reserved1 = read_u16_be(buf, 22, "PWV3")?;
        let len_entries =
            usize::try_from(len_entries_u32).map_err(|_| FormatError::InvalidLength {
                tag: "PWV3",
                length: len_entries_u32,
            })?;
        let body = &buf[len_header..len_tag];
        if body.len() != len_entries {
            return Err(FormatError::InvalidLength {
                tag: "PWV3",
                length: len_entries_u32,
            });
        }
        Ok(Self {
            reserved0,
            fps,
            reserved1,
            entries: body.to_vec(),
        })
    }

    /// Appends the wire encoding of this `PWV3` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let len_entries = checked_u32_len(self.entries.len(), "PWV3")?;
        let len_tag =
            Self::HEADER_LEN
                .checked_add(len_entries)
                .ok_or(FormatError::InvalidLength {
                    tag: "PWV3",
                    length: u32::MAX,
                })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&self.reserved0.to_be_bytes());
        out.extend_from_slice(&Self::ENTRY_SIZE.to_be_bytes());
        out.extend_from_slice(&len_entries.to_be_bytes());
        out.extend_from_slice(&self.fps.to_be_bytes());
        out.extend_from_slice(&self.reserved1.to_be_bytes());
        out.extend_from_slice(&self.entries);
        Ok(())
    }
}

/// `PWV4` (`.EXT`) — 1,200-column preview RGB color waveform (`6 × signed i8` per entry, `len_header = 24`).
///
/// Each 6-byte column holds `[+peak, -trough, LPF_400Hz_env, Low(<200Hz), Mid(200-2k), High(>2k)]`
/// as signed `i8` values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pwv4Section {
    /// Reserved word at `+0x0c` (typically `0`).
    pub reserved0: u16,
    /// Reserved trailing header word at `+0x14` (typically `0`).
    pub reserved1: u32,
    /// Signed 6-byte color preview columns (1,200 entries = 7,200 bytes in standard `.EXT`).
    pub entries: Vec<[i8; 6]>,
}

impl Pwv4Section {
    /// `FourCC` magic `"PWV4"`.
    pub const TAG: [u8; 4] = *b"PWV4";
    /// Standard header size in bytes (`0x18`).
    pub const HEADER_LEN: u32 = 24;
    /// Bytes per entry (`6`).
    pub const ENTRY_SIZE: u16 = 6;

    /// Creates a `PWV4` section with zeroed reserved header fields.
    #[must_use]
    pub const fn new(entries: Vec<[i8; 6]>) -> Self {
        Self {
            reserved0: 0,
            reserved1: 0,
            entries,
        }
    }

    /// Parses a `PWV4` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if header fields, entry size, or payload length are invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PWV4", Self::TAG, 24)?;
        let reserved0 = read_u16_be(buf, 12, "PWV4")?;
        let entry_size = read_u16_be(buf, 14, "PWV4")?;
        if entry_size != Self::ENTRY_SIZE {
            return Err(FormatError::InvalidField {
                context: "PWV4",
                detail: format!("expected entry_size 6, got {entry_size}"),
            });
        }
        let len_entries_u32 = read_u32_be(buf, 16, "PWV4")?;
        let reserved1 = read_u32_be(buf, 20, "PWV4")?;
        let len_entries =
            usize::try_from(len_entries_u32).map_err(|_| FormatError::InvalidLength {
                tag: "PWV4",
                length: len_entries_u32,
            })?;
        let expected_bytes = len_entries
            .checked_mul(usize::from(Self::ENTRY_SIZE))
            .ok_or(FormatError::InvalidLength {
                tag: "PWV4",
                length: len_entries_u32,
            })?;
        let body = &buf[len_header..len_tag];
        if body.len() != expected_bytes {
            return Err(FormatError::InvalidLength {
                tag: "PWV4",
                length: len_entries_u32,
            });
        }
        let (chunks, _) = body.as_chunks::<6>();
        let entries = chunks
            .iter()
            .map(|c| {
                [
                    c[0].cast_signed(),
                    c[1].cast_signed(),
                    c[2].cast_signed(),
                    c[3].cast_signed(),
                    c[4].cast_signed(),
                    c[5].cast_signed(),
                ]
            })
            .collect();
        Ok(Self {
            reserved0,
            reserved1,
            entries,
        })
    }

    /// Appends the wire encoding of this `PWV4` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let len_entries = checked_u32_len(self.entries.len(), "PWV4")?;
        let body_len = len_entries.checked_mul(u32::from(Self::ENTRY_SIZE)).ok_or(
            FormatError::InvalidLength {
                tag: "PWV4",
                length: u32::MAX,
            },
        )?;
        let len_tag = Self::HEADER_LEN
            .checked_add(body_len)
            .ok_or(FormatError::InvalidLength {
                tag: "PWV4",
                length: u32::MAX,
            })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&self.reserved0.to_be_bytes());
        out.extend_from_slice(&Self::ENTRY_SIZE.to_be_bytes());
        out.extend_from_slice(&len_entries.to_be_bytes());
        out.extend_from_slice(&self.reserved1.to_be_bytes());
        out.reserve(self.entries.len().saturating_mul(6));
        for col in &self.entries {
            out.extend_from_slice(&[
                col[0].cast_unsigned(),
                col[1].cast_unsigned(),
                col[2].cast_unsigned(),
                col[3].cast_unsigned(),
                col[4].cast_unsigned(),
                col[5].cast_unsigned(),
            ]);
        }
        Ok(())
    }
}

/// `PWV5` (`.EXT`) — 150 fps detailed RGB color scroll waveform (`2` bytes/entry, `0x0096_0305` hdr).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pwv5Section {
    /// Reserved word at `+0x0c` (typically `0`).
    pub reserved0: u16,
    /// Frame rate in Hz at `+0x14` (rekordbox standard: `150` / `0x0096`).
    pub fps: u16,
    /// Bits per RGB channel at `+0x16` (rekordbox standard: `3`).
    pub rgb_bits: u8,
    /// Height bits at `+0x17` (rekordbox standard: `5`).
    pub height_bits: u8,
    /// Big-endian packed `u16` entries (`RRRGGGBBBHHHHH00`).
    pub entries: Vec<u16>,
}

impl Pwv5Section {
    /// `FourCC` magic `"PWV5"`.
    pub const TAG: [u8; 4] = *b"PWV5";
    /// Standard header size in bytes (`0x18`).
    pub const HEADER_LEN: u32 = 24;
    /// Bytes per entry (`2`).
    pub const ENTRY_SIZE: u16 = 2;

    /// Creates a standard 150 fps `PWV5` section (`0x0096_0305` header word).
    #[must_use]
    pub const fn new(entries: Vec<u16>) -> Self {
        Self {
            reserved0: 0,
            fps: WAVEFORM_DETAILED_FPS,
            rgb_bits: PWV5_RGB_BITS,
            height_bits: PWV5_HEIGHT_BITS,
            entries,
        }
    }

    /// Parses a `PWV5` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if header fields, entry size, or payload length are invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PWV5", Self::TAG, 24)?;
        let reserved0 = read_u16_be(buf, 12, "PWV5")?;
        let entry_size = read_u16_be(buf, 14, "PWV5")?;
        if entry_size != Self::ENTRY_SIZE {
            return Err(FormatError::InvalidField {
                context: "PWV5",
                detail: format!("expected entry_size 2, got {entry_size}"),
            });
        }
        let len_entries_u32 = read_u32_be(buf, 16, "PWV5")?;
        let fps = read_u16_be(buf, 20, "PWV5")?;
        let rgb_bits = read_u8(buf, 22, "PWV5")?;
        let height_bits = read_u8(buf, 23, "PWV5")?;
        let len_entries =
            usize::try_from(len_entries_u32).map_err(|_| FormatError::InvalidLength {
                tag: "PWV5",
                length: len_entries_u32,
            })?;
        let expected_bytes = len_entries
            .checked_mul(usize::from(Self::ENTRY_SIZE))
            .ok_or(FormatError::InvalidLength {
                tag: "PWV5",
                length: len_entries_u32,
            })?;
        let body = &buf[len_header..len_tag];
        if body.len() != expected_bytes {
            return Err(FormatError::InvalidLength {
                tag: "PWV5",
                length: len_entries_u32,
            });
        }
        let (chunks, _) = body.as_chunks::<2>();
        let entries = chunks.iter().map(|&c| u16::from_be_bytes(c)).collect();
        Ok(Self {
            reserved0,
            fps,
            rgb_bits,
            height_bits,
            entries,
        })
    }

    /// Appends the wire encoding of this `PWV5` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let len_entries = checked_u32_len(self.entries.len(), "PWV5")?;
        let body_len = len_entries.checked_mul(u32::from(Self::ENTRY_SIZE)).ok_or(
            FormatError::InvalidLength {
                tag: "PWV5",
                length: u32::MAX,
            },
        )?;
        let len_tag = Self::HEADER_LEN
            .checked_add(body_len)
            .ok_or(FormatError::InvalidLength {
                tag: "PWV5",
                length: u32::MAX,
            })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&self.reserved0.to_be_bytes());
        out.extend_from_slice(&Self::ENTRY_SIZE.to_be_bytes());
        out.extend_from_slice(&len_entries.to_be_bytes());
        out.extend_from_slice(&self.fps.to_be_bytes());
        out.push(self.rgb_bits);
        out.push(self.height_bits);
        out.reserve(self.entries.len().saturating_mul(2));
        for &word in &self.entries {
            out.extend_from_slice(&word.to_be_bytes());
        }
        Ok(())
    }
}

/// `PWV6` (`.2EX`) — fixed 1,200-column **Preview (Whole)** 3-band waveform (`len_header = 20`).
///
/// Each 3-byte entry holds `[Low (<300Hz), Mid (250-1200Hz), High (3000-9000Hz)]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pwv6Section {
    /// Reserved word at `+0x0c` (typically `0`).
    pub reserved0: u16,
    /// Preview 3-band entries (1,200 × `[Low, Mid, High]` = 3,600 bytes in standard `.2EX`).
    pub entries: Vec<[u8; 3]>,
}

impl Pwv6Section {
    /// `FourCC` magic `"PWV6"`.
    pub const TAG: [u8; 4] = *b"PWV6";
    /// Standard header size in bytes (`0x14`).
    pub const HEADER_LEN: u32 = 20;
    /// Bytes per entry (`3`).
    pub const ENTRY_SIZE: u16 = 3;

    /// Creates a `PWV6` preview 3-band waveform section.
    #[must_use]
    pub const fn new(entries: Vec<[u8; 3]>) -> Self {
        Self {
            reserved0: 0,
            entries,
        }
    }

    /// Parses a `PWV6` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if header fields, entry size, or payload length are invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PWV6", Self::TAG, 20)?;
        let reserved0 = read_u16_be(buf, 12, "PWV6")?;
        let entry_size = read_u16_be(buf, 14, "PWV6")?;
        if entry_size != Self::ENTRY_SIZE {
            return Err(FormatError::InvalidField {
                context: "PWV6",
                detail: format!("expected entry_size 3, got {entry_size}"),
            });
        }
        let len_entries_u32 = read_u32_be(buf, 16, "PWV6")?;
        let len_entries =
            usize::try_from(len_entries_u32).map_err(|_| FormatError::InvalidLength {
                tag: "PWV6",
                length: len_entries_u32,
            })?;
        let expected_bytes = len_entries
            .checked_mul(usize::from(Self::ENTRY_SIZE))
            .ok_or(FormatError::InvalidLength {
                tag: "PWV6",
                length: len_entries_u32,
            })?;
        let body = &buf[len_header..len_tag];
        if body.len() != expected_bytes {
            return Err(FormatError::InvalidLength {
                tag: "PWV6",
                length: len_entries_u32,
            });
        }
        let (chunks, _) = body.as_chunks::<3>();
        let entries = chunks.to_vec();
        Ok(Self { reserved0, entries })
    }

    /// Appends the wire encoding of this `PWV6` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let len_entries = checked_u32_len(self.entries.len(), "PWV6")?;
        let body_len = len_entries.checked_mul(u32::from(Self::ENTRY_SIZE)).ok_or(
            FormatError::InvalidLength {
                tag: "PWV6",
                length: u32::MAX,
            },
        )?;
        let len_tag = Self::HEADER_LEN
            .checked_add(body_len)
            .ok_or(FormatError::InvalidLength {
                tag: "PWV6",
                length: u32::MAX,
            })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&self.reserved0.to_be_bytes());
        out.extend_from_slice(&Self::ENTRY_SIZE.to_be_bytes());
        out.extend_from_slice(&len_entries.to_be_bytes());
        out.reserve(self.entries.len().saturating_mul(3));
        for col in &self.entries {
            out.extend_from_slice(col);
        }
        Ok(())
    }
}

/// `PWV7` (`.2EX`) — 150 fps **Detailed (Scroll)** 3-band waveform (`len_header = 24`).
///
/// Each 3-byte entry holds `[Low, Mid, High]` (`0..=127`), scaled by [`PwvcSection`] gains.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pwv7Section {
    /// Reserved word at `+0x0c` (typically `0`).
    pub reserved0: u16,
    /// Frame rate in Hz at `+0x14` (rekordbox standard: `150`).
    pub fps: u16,
    /// Reserved word at `+0x16` (typically `0`).
    pub reserved1: u16,
    /// Detailed 3-band entries (`N × [Low, Mid, High]`).
    pub entries: Vec<[u8; 3]>,
}

impl Pwv7Section {
    /// `FourCC` magic `"PWV7"`.
    pub const TAG: [u8; 4] = *b"PWV7";
    /// Standard header size in bytes (`0x18`).
    pub const HEADER_LEN: u32 = 24;
    /// Bytes per entry (`3`).
    pub const ENTRY_SIZE: u16 = 3;

    /// Creates a standard 150 fps `PWV7` detailed 3-band waveform section.
    #[must_use]
    pub const fn new(entries: Vec<[u8; 3]>) -> Self {
        Self {
            reserved0: 0,
            fps: WAVEFORM_DETAILED_FPS,
            reserved1: 0,
            entries,
        }
    }

    /// Parses a `PWV7` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if header fields, entry size, or payload length are invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PWV7", Self::TAG, 24)?;
        let reserved0 = read_u16_be(buf, 12, "PWV7")?;
        let entry_size = read_u16_be(buf, 14, "PWV7")?;
        if entry_size != Self::ENTRY_SIZE {
            return Err(FormatError::InvalidField {
                context: "PWV7",
                detail: format!("expected entry_size 3, got {entry_size}"),
            });
        }
        let len_entries_u32 = read_u32_be(buf, 16, "PWV7")?;
        let fps = read_u16_be(buf, 20, "PWV7")?;
        let reserved1 = read_u16_be(buf, 22, "PWV7")?;
        let len_entries =
            usize::try_from(len_entries_u32).map_err(|_| FormatError::InvalidLength {
                tag: "PWV7",
                length: len_entries_u32,
            })?;
        let expected_bytes = len_entries
            .checked_mul(usize::from(Self::ENTRY_SIZE))
            .ok_or(FormatError::InvalidLength {
                tag: "PWV7",
                length: len_entries_u32,
            })?;
        let body = &buf[len_header..len_tag];
        if body.len() != expected_bytes {
            return Err(FormatError::InvalidLength {
                tag: "PWV7",
                length: len_entries_u32,
            });
        }
        let (chunks, _) = body.as_chunks::<3>();
        let entries = chunks.to_vec();
        Ok(Self {
            reserved0,
            fps,
            reserved1,
            entries,
        })
    }

    /// Appends the wire encoding of this `PWV7` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let len_entries = checked_u32_len(self.entries.len(), "PWV7")?;
        let body_len = len_entries.checked_mul(u32::from(Self::ENTRY_SIZE)).ok_or(
            FormatError::InvalidLength {
                tag: "PWV7",
                length: u32::MAX,
            },
        )?;
        let len_tag = Self::HEADER_LEN
            .checked_add(body_len)
            .ok_or(FormatError::InvalidLength {
                tag: "PWV7",
                length: u32::MAX,
            })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&self.reserved0.to_be_bytes());
        out.extend_from_slice(&Self::ENTRY_SIZE.to_be_bytes());
        out.extend_from_slice(&len_entries.to_be_bytes());
        out.extend_from_slice(&self.fps.to_be_bytes());
        out.extend_from_slice(&self.reserved1.to_be_bytes());
        out.reserve(self.entries.len().saturating_mul(3));
        for col in &self.entries {
            out.extend_from_slice(col);
        }
        Ok(())
    }
}

/// `PWVC` (`.2EX`) — 3-band waveform normalization gain coefficients (`len_header = 14`, `len_tag = 20`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PwvcSection {
    /// Reserved word at `+0x0c` (typically `0`).
    pub reserved: u16,
    /// Low-band normalization gain percentage (rekordbox range `80..=300`, default `100`).
    pub low_coef: u16,
    /// Mid-band normalization gain percentage (rekordbox range `80..=300`, default `100`).
    pub mid_coef: u16,
    /// High-band normalization gain percentage (rekordbox range `80..=500`, default `100`).
    pub high_coef: u16,
}

impl Default for PwvcSection {
    fn default() -> Self {
        Self::from_array(DEFAULT_PWVC)
    }
}

impl PwvcSection {
    /// `FourCC` magic `"PWVC"`.
    pub const TAG: [u8; 4] = *b"PWVC";
    /// Standard header size in bytes (`0x0e`).
    pub const HEADER_LEN: u32 = 14;
    /// Standard total section size in bytes (`0x14`).
    pub const TOTAL_LEN: u32 = 20;

    /// Constructs a `PWVC` section from `[low_coef, mid_coef, high_coef]`.
    #[must_use]
    pub const fn from_array(coefs: [u16; 3]) -> Self {
        Self {
            reserved: 0,
            low_coef: coefs[0],
            mid_coef: coefs[1],
            high_coef: coefs[2],
        }
    }

    /// Returns `[low_coef, mid_coef, high_coef]`.
    #[must_use]
    pub const fn as_array(self) -> [u16; 3] {
        [self.low_coef, self.mid_coef, self.high_coef]
    }

    /// Parses a `PWVC` section from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the magic, header length, or body size (`6` bytes) is invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PWVC", Self::TAG, 14)?;
        let reserved = read_u16_be(buf, 12, "PWVC")?;
        if len_tag - len_header != 6 {
            return Err(FormatError::InvalidLength {
                tag: "PWVC",
                length: checked_u32_len(len_tag, "PWVC")?,
            });
        }
        let low_coef = read_u16_be(buf, len_header, "PWVC")?;
        let mid_coef = read_u16_be(buf, len_header + 2, "PWVC")?;
        let high_coef = read_u16_be(buf, len_header + 4, "PWVC")?;
        Ok(Self {
            reserved,
            low_coef,
            mid_coef,
            high_coef,
        })
    }

    /// Appends the wire encoding of this `PWVC` section to `out`.
    pub fn write_to(&self, out: &mut Vec<u8>) {
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, Self::TOTAL_LEN);
        out.extend_from_slice(&self.reserved.to_be_bytes());
        out.extend_from_slice(&self.low_coef.to_be_bytes());
        out.extend_from_slice(&self.mid_coef.to_be_bytes());
        out.extend_from_slice(&self.high_coef.to_be_bytes());
    }
}
