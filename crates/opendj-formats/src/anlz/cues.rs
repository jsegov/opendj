//! Cue sections for ANLZ `.DAT` and `.EXT`: `PCOB`/`PCPT` and `PCO2`/`PCP2`.
//!
//! Faithfully implements rekordbox 7 wire contracts verified from `CMusicAnalyzeFile` and
//! `DatabaseMediator`:
//! - `Kind == 4` Active Loop -> `PCPT.hot_cue = 0, status = 4`; Hot Cue D -> `hot_cue = 4` (`Kind == 5`)
//! - `PCPT` trailing 16 bytes (`+0x28..+0x37`): `[InMpegFrame, OutMpegFrame, InMpegAbs, OutMpegAbs]`
//! - `PCP2` sub-millisecond `in_microsec`/`out_microsec` (`+0x1e/+0x20`, `0..=999`), `color_id` (`0..=8`),
//!   `loop_numerator`/`loop_denominator`, `UTF-16BE` comments, 0/4/44-byte `addlData` (interleaved
//!   `In`/`Out` seek 3-tuples), and forward-compatible opaque tail bytes.

use opendj_core::{
    CoreError, Cue, CueColor, CueKind, CueMpegInfo, CueSeekInfo, CueSlot, LoopFraction,
    MemoryCueColor,
};

use super::wire::{
    checked_u32_len, decode_utf16be_nul, encode_utf16be_nul, parse_section_prefix, read_fourcc,
    read_slice, read_u8, read_u16_be, read_u32_be, read_u64_be, write_section_prefix,
};
use crate::{FormatError, Result};

/// Sentinel value stored in `PCPT`/`PCP2.loop_time` when a cue is a single point (`type == 1`).
pub const NO_LOOP_TIME_SENTINEL: u32 = 0xFFFF_FFFF;

/// Sentinel value stored in `PCOB.memory_count` when unused or empty.
pub const PCOB_MEMORY_COUNT_EMPTY: u32 = 0xFFFF_FFFF;

/// Constant `order_const` word at `PCPT +0x14` (`0x0001_0000`).
pub const PCPT_ORDER_CONST: u32 = 0x0001_0000;

/// Sentinel `order_prev` / `order_next` value (`0xFFFF`) for hot cues or memory-list endpoints.
pub const PCPT_ORDER_NONE: u16 = 0xFFFF;

/// Standard `time_scale` ticks per second (`1000` = milliseconds).
pub const CUE_DEFAULT_TIME_SCALE: u16 = 1_000;

/// Maximum `PCP2` comment byte length including the 2-byte `UTF-16BE` NUL terminator (`2048`).
pub const PCP2_MAX_COMMENT_BYTES: usize = 2_048;

/// `PCOB` / `PCO2` cue list category (`+0x0c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CueListType {
    /// Memory cues and memory loops (`0`).
    Memory = 0,
    /// Hot cues A–C (`.DAT` `PCOB`), D–P (`.EXT` `PCOB`), or A–P (`.EXT` `PCO2`) (`1`).
    Hot = 1,
}

impl CueListType {
    /// Parses a wire `list_type` integer (`0` or `1`).
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidField`] for values outside `{0, 1}`.
    pub fn from_u32(value: u32, context: &'static str) -> Result<Self> {
        match value {
            0 => Ok(Self::Memory),
            1 => Ok(Self::Hot),
            _ => Err(FormatError::InvalidField {
                context,
                detail: format!("invalid cue list_type {value} (expected 0 or 1)"),
            }),
        }
    }

    /// Returns the wire integer (`0` or `1`).
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        self as u32
    }
}

/// Converts a raw tick value to milliseconds using `time_scale` (matches `is_same_pmai_cue`).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn scale_ticks_to_ms(ticks: u32, time_scale: u16) -> u32 {
    if time_scale == 0 || time_scale == CUE_DEFAULT_TIME_SCALE {
        ticks
    } else {
        let scaled = (f64::from(ticks) * 1_000.0 / f64::from(time_scale)).round();
        if scaled.is_finite() && scaled >= 0.0 && scaled <= f64::from(u32::MAX) {
            scaled as u32
        } else {
            ticks
        }
    }
}

/// Fixed 56-byte (`0x38`) legacy `PCPT` cue entry inside `PCOB`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcptEntry {
    /// `+0x0c`: `0` = Memory; `1..=3` = Hot Cues A–C (`.DAT`); `4..=16` = Hot Cues D–P (`.EXT`).
    pub hot_cue: u32,
    /// `+0x10`: `0` = normal, `4` = Active Loop (`Kind == 4`).
    pub status: u32,
    /// `+0x14`: constant `0x0001_0000`.
    pub order_const: u32,
    /// `+0x18`: `0xFFFF` for hot cues or first memory cue; else previous memory cue index.
    pub order_prev: u16,
    /// `+0x1a`: `0xFFFF` for hot cues or last memory cue; else next memory cue index.
    pub order_next: u16,
    /// `+0x1c`: `1` = cue point, `2` = loop.
    pub cue_type: u8,
    /// `+0x1d`: reserved byte (`0`).
    pub reserved: u8,
    /// `+0x1e`: ticks per second (`1000` = milliseconds).
    pub time_scale: u16,
    /// `+0x20`: cue / loop in-point (`InMsec`).
    pub time_ms: u32,
    /// `+0x24`: loop out-point (`OutMsec`), or `0xFFFF_FFFF` when `cue_type == 1`.
    pub loop_time_ms: u32,
    /// `+0x28..+0x37`: `[InMpegFrame, OutMpegFrame, InMpegAbs, OutMpegAbs]`.
    pub mpeg_info: CueMpegInfo,
}

impl PcptEntry {
    /// `FourCC` magic `"PCPT"`.
    pub const TAG: [u8; 4] = *b"PCPT";
    /// Standard header size (`0x1c` = 28 bytes).
    pub const HEADER_LEN: u32 = 28;
    /// Standard total entry size (`0x38` = 56 bytes).
    pub const TOTAL_LEN: u32 = 56;

    /// Parses a single 56-byte `PCPT` entry.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the magic, header/entry lengths, `hot_cue` (`0..=16`), or
    /// `cue_type` (`1` or `2`) are invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PCPT", Self::TAG, 28)?;
        if len_header != 28 || len_tag != 56 {
            return Err(FormatError::InvalidLength {
                tag: "PCPT",
                length: checked_u32_len(len_tag, "PCPT")?,
            });
        }
        let hot_cue = read_u32_be(buf, 12, "PCPT")?;
        if hot_cue > 16 {
            return Err(FormatError::Core(CoreError::InvalidAnlzHotCueNumber(
                hot_cue,
            )));
        }
        let status = read_u32_be(buf, 16, "PCPT")?;
        let order_const = read_u32_be(buf, 20, "PCPT")?;
        let order_prev = read_u16_be(buf, 24, "PCPT")?;
        let order_next = read_u16_be(buf, 26, "PCPT")?;
        let cue_type = read_u8(buf, 28, "PCPT")?;
        if cue_type != 1 && cue_type != 2 {
            return Err(FormatError::InvalidField {
                context: "PCPT",
                detail: format!("invalid cue type {cue_type} (expected 1 or 2)"),
            });
        }
        let reserved = read_u8(buf, 29, "PCPT")?;
        let time_scale = read_u16_be(buf, 30, "PCPT")?;
        let time_ms = read_u32_be(buf, 32, "PCPT")?;
        let loop_time_ms = read_u32_be(buf, 36, "PCPT")?;
        let mpeg_info = CueMpegInfo {
            in_mpeg_frame: read_u32_be(buf, 40, "PCPT")?,
            out_mpeg_frame: read_u32_be(buf, 44, "PCPT")?,
            in_mpeg_abs: read_u32_be(buf, 48, "PCPT")?,
            out_mpeg_abs: read_u32_be(buf, 52, "PCPT")?,
        };
        Ok(Self {
            hot_cue,
            status,
            order_const,
            order_prev,
            order_next,
            cue_type,
            reserved,
            time_scale,
            time_ms,
            loop_time_ms,
            mpeg_info,
        })
    }

    /// Appends the 56-byte big-endian wire encoding of this `PCPT` entry to `out`.
    pub fn write_to(&self, out: &mut Vec<u8>) {
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, Self::TOTAL_LEN);
        out.extend_from_slice(&self.hot_cue.to_be_bytes());
        out.extend_from_slice(&self.status.to_be_bytes());
        out.extend_from_slice(&self.order_const.to_be_bytes());
        out.extend_from_slice(&self.order_prev.to_be_bytes());
        out.extend_from_slice(&self.order_next.to_be_bytes());
        out.push(self.cue_type);
        out.push(self.reserved);
        out.extend_from_slice(&self.time_scale.to_be_bytes());
        out.extend_from_slice(&self.time_ms.to_be_bytes());
        out.extend_from_slice(&self.loop_time_ms.to_be_bytes());
        out.extend_from_slice(&self.mpeg_info.in_mpeg_frame.to_be_bytes());
        out.extend_from_slice(&self.mpeg_info.out_mpeg_frame.to_be_bytes());
        out.extend_from_slice(&self.mpeg_info.in_mpeg_abs.to_be_bytes());
        out.extend_from_slice(&self.mpeg_info.out_mpeg_abs.to_be_bytes());
    }

    /// Converts this `PCPT` entry into a baseline [`opendj_core::Cue`].
    ///
    /// # Errors
    /// Returns [`FormatError::Core`] if `hot_cue` is outside `0..=16`.
    pub fn to_cue(&self) -> Result<Cue> {
        let kind = CueKind::from_pcpt(self.hot_cue, self.status)?;
        let in_time_ms = scale_ticks_to_ms(self.time_ms, self.time_scale);
        let out_time_ms = if self.cue_type == 2 && self.loop_time_ms != NO_LOOP_TIME_SENTINEL {
            Some(scale_ticks_to_ms(self.loop_time_ms, self.time_scale))
        } else {
            None
        };
        let mpeg_info = if self.mpeg_info == CueMpegInfo::default() {
            None
        } else {
            Some(self.mpeg_info)
        };
        Ok(Cue {
            slot: kind.slot(),
            is_active_loop: kind.is_active_loop() && out_time_ms.is_some(),
            in_time_ms,
            in_time_us: 0,
            out_time_ms,
            out_time_us: 0,
            color: None,
            comment: String::new(),
            loop_fraction: None,
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info,
        })
    }
}

/// `PCOB` (`.DAT` and `.EXT`) — legacy cue list header (`len_header = 24`) + `56`-byte `PCPT` entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcobSection {
    /// List type (`Memory = 0`, `Hot = 1`).
    pub list_type: CueListType,
    /// Memory cue count word at `+0x14` (`0xFFFF_FFFF` when empty/unused).
    pub memory_count: u32,
    /// Ordered 56-byte `PCPT` entries.
    pub entries: Vec<PcptEntry>,
}

impl PcobSection {
    /// `FourCC` magic `"PCOB"`.
    pub const TAG: [u8; 4] = *b"PCOB";
    /// Standard header size (`0x18` = 24 bytes).
    pub const HEADER_LEN: u32 = 24;

    /// Creates an empty `PCOB` section matching rekordbox's empty wire header (`memory_count = 0xFFFF_FFFF`).
    #[must_use]
    pub const fn empty(list_type: CueListType) -> Self {
        Self {
            list_type,
            memory_count: PCOB_MEMORY_COUNT_EMPTY,
            entries: Vec::new(),
        }
    }

    /// Parses a `PCOB` section and all nested `PCPT` entries from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the header, `list_type`, entry count, or any nested `PCPT` is invalid.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PCOB", Self::TAG, 24)?;
        if len_header != 24 {
            return Err(FormatError::InvalidLength {
                tag: "PCOB",
                length: checked_u32_len(len_header, "PCOB")?,
            });
        }
        let list_type = CueListType::from_u32(read_u32_be(buf, 12, "PCOB")?, "PCOB")?;
        let cue_count_u32 = read_u32_be(buf, 16, "PCOB")?;
        let memory_count = read_u32_be(buf, 20, "PCOB")?;
        let cue_count = usize::try_from(cue_count_u32).map_err(|_| FormatError::InvalidLength {
            tag: "PCOB",
            length: cue_count_u32,
        })?;
        let expected_body = cue_count
            .checked_mul(56)
            .ok_or(FormatError::InvalidLength {
                tag: "PCOB",
                length: cue_count_u32,
            })?;
        let body = &buf[len_header..len_tag];
        if body.len() != expected_body {
            return Err(FormatError::InvalidLength {
                tag: "PCOB",
                length: cue_count_u32,
            });
        }
        let mut entries = Vec::with_capacity(cue_count);
        let (chunks, _) = body.as_chunks::<56>();
        for chunk in chunks {
            entries.push(PcptEntry::parse(chunk)?);
        }
        Ok(Self {
            list_type,
            memory_count,
            entries,
        })
    }

    /// Appends the wire encoding of this `PCOB` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if the section exceeds `u32::MAX` bytes.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let cue_count = checked_u32_len(self.entries.len(), "PCOB")?;
        let body_len =
            cue_count
                .checked_mul(PcptEntry::TOTAL_LEN)
                .ok_or(FormatError::InvalidLength {
                    tag: "PCOB",
                    length: u32::MAX,
                })?;
        let len_tag = Self::HEADER_LEN
            .checked_add(body_len)
            .ok_or(FormatError::InvalidLength {
                tag: "PCOB",
                length: u32::MAX,
            })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&self.list_type.to_u32().to_be_bytes());
        out.extend_from_slice(&cue_count.to_be_bytes());
        out.extend_from_slice(&self.memory_count.to_be_bytes());
        out.reserve(self.entries.len().saturating_mul(56));
        for entry in &self.entries {
            entry.write_to(out);
        }
        Ok(())
    }
}

/// Optional `addlData` block appended after `comment_utf16be` in `PCP2` (`0`, `4`, or `44` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pcp2AddlData {
    /// Legacy entry with no `addlData` (`0` bytes).
    #[default]
    None,
    /// 4-byte hot cue color block (`color_code`, `r`, `g`, `b`).
    ColorOnly {
        /// Hot cue `ColorTableIndex` (`0` = default, `1..=64` = palette entry).
        color_code: u8,
        /// Device pad RGB red (`0..=255`).
        r: u8,
        /// Device pad RGB green (`0..=255`).
        g: u8,
        /// Device pad RGB blue (`0..=255`).
        b: u8,
    },
    /// 44-byte (`0x2c`) rekordbox 6/7 color + interleaved hardware-seek block.
    Full {
        /// Hot cue `ColorTableIndex` (`0` = default, `1..=64` = palette entry).
        color_code: u8,
        /// Device pad RGB red (`0..=255`).
        r: u8,
        /// Device pad RGB green (`0..=255`).
        g: u8,
        /// Device pad RGB blue (`0..=255`).
        b: u8,
        /// In-point hardware seek 3-tuple (`InPointSeekInfo`).
        in_seek: CueSeekInfo,
        /// Out-point hardware seek 3-tuple (`OutPointSeekInfo`).
        out_seek: CueSeekInfo,
    },
}

impl Pcp2AddlData {
    /// Wire byte length of this `addlData` block (`0`, `4`, or `44`).
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::ColorOnly { .. } => 4,
            Self::Full { .. } => 44,
        }
    }
}

/// Variable-length (`>= 44` bytes) extended `PCP2` cue entry inside `PCO2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pcp2Entry {
    /// `+0x0c`: `0` = Memory Cue; `1..=16` = Hot Cues A–P.
    pub hot_cue: u32,
    /// `+0x10`: `1` = cue point, `2` = loop.
    pub cue_type: u8,
    /// `+0x11`: reserved byte (`0`).
    pub reserved0: u8,
    /// `+0x12`: ticks per second (`1000` = milliseconds).
    pub time_scale: u16,
    /// `+0x14`: cue / loop in-point (`InMsec`).
    pub time_ms: u32,
    /// `+0x18`: loop out-point (`OutMsec`), or `0xFFFF_FFFF` when `cue_type == 1`.
    pub loop_time_ms: u32,
    /// `+0x1c`: Memory Cue color ID (`0` = none, `1..=8` = Pink..Purple).
    pub color_id: u8,
    /// `+0x1d`: microsecond enable flag (`1` in rekordbox 6/7).
    pub microsec_flag: u8,
    /// `+0x1e`: sub-millisecond cue-in microseconds (`0..=999`).
    pub in_microsec: u16,
    /// `+0x20`: sub-millisecond loop-out microseconds (`0..=999`).
    pub out_microsec: u16,
    /// `+0x22`: reserved word (`0`).
    pub reserved1: u16,
    /// `+0x24`: quantized beat-loop length numerator (`0` if unset).
    pub loop_numerator: u16,
    /// `+0x26`: quantized beat-loop length denominator (`0` if unset).
    pub loop_denominator: u16,
    /// `+0x28`: reserved word (`0`).
    pub reserved2: u16,
    /// Decoded cue comment (serialized as `UTF-16BE` + NUL when non-empty).
    pub comment: String,
    /// Optional 4-byte or 44-byte `addlData` block (hot cue RGB + hardware seek tuples).
    pub addl_data: Pcp2AddlData,
    /// Forward-compatible trailing bytes preserved untouched across read/write.
    pub unknown_tail: Vec<u8>,
}

impl Pcp2Entry {
    /// `FourCC` magic `"PCP2"`.
    pub const TAG: [u8; 4] = *b"PCP2";
    /// Standard header size (`0x10` = 16 bytes; required by `read_pmai_ext_cue_ext_fixed_data`).
    pub const HEADER_LEN: u32 = 16;
    /// Fixed block size in bytes (`0x2c` = 44 bytes).
    pub const FIXED_LEN: usize = 44;

    /// Parses a single `PCP2` entry from `buf`, returning `(entry, bytes_consumed)`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the header, `hot_cue`, `cue_type`, `color_id`, microseconds,
    /// comment length, or `UTF-16BE` encoding is invalid.
    pub fn parse_from_slice(buf: &[u8]) -> Result<(Self, usize)> {
        let entry_buf = read_pcp2_frame(buf)?;
        let entry_len = entry_buf.len();

        let hot_cue = read_u32_be(entry_buf, 12, "PCP2")?;
        if hot_cue > 16 {
            return Err(FormatError::Core(CoreError::InvalidAnlzHotCueNumber(
                hot_cue,
            )));
        }
        let cue_type = read_u8(entry_buf, 16, "PCP2")?;
        if cue_type != 1 && cue_type != 2 {
            return Err(FormatError::InvalidField {
                context: "PCP2",
                detail: format!("invalid cue type {cue_type} (expected 1 or 2)"),
            });
        }
        let color_id = read_u8(entry_buf, 28, "PCP2")?;
        if color_id > 8 {
            return Err(FormatError::Core(CoreError::InvalidMemoryColorId(color_id)));
        }
        let in_microsec = read_u16_be(entry_buf, 30, "PCP2")?;
        let out_microsec = read_u16_be(entry_buf, 32, "PCP2")?;
        if in_microsec > 999 {
            return Err(FormatError::Core(CoreError::InvalidMicrosecond(
                in_microsec,
            )));
        }
        if out_microsec > 999 {
            return Err(FormatError::Core(CoreError::InvalidMicrosecond(
                out_microsec,
            )));
        }
        let (comment, comment_end) = parse_pcp2_comment(entry_buf)?;
        let (addl_data, unknown_tail) = parse_pcp2_addl_data(&entry_buf[comment_end..])?;

        Ok((
            Self {
                hot_cue,
                cue_type,
                reserved0: read_u8(entry_buf, 17, "PCP2")?,
                time_scale: read_u16_be(entry_buf, 18, "PCP2")?,
                time_ms: read_u32_be(entry_buf, 20, "PCP2")?,
                loop_time_ms: read_u32_be(entry_buf, 24, "PCP2")?,
                color_id,
                microsec_flag: read_u8(entry_buf, 29, "PCP2")?,
                in_microsec,
                out_microsec,
                reserved1: read_u16_be(entry_buf, 34, "PCP2")?,
                loop_numerator: read_u16_be(entry_buf, 36, "PCP2")?,
                loop_denominator: read_u16_be(entry_buf, 38, "PCP2")?,
                reserved2: read_u16_be(entry_buf, 40, "PCP2")?,
                comment,
                addl_data,
                unknown_tail,
            },
            entry_len,
        ))
    }

    /// Appends the wire encoding of this `PCP2` entry to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if comment length exceeds `2048` bytes, microseconds exceed `999`,
    /// or total entry length overflows `u32`.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        if self.in_microsec > 999 {
            return Err(FormatError::Core(CoreError::InvalidMicrosecond(
                self.in_microsec,
            )));
        }
        if self.out_microsec > 999 {
            return Err(FormatError::Core(CoreError::InvalidMicrosecond(
                self.out_microsec,
            )));
        }
        let comment_bytes = if self.comment.is_empty() {
            Vec::new()
        } else {
            encode_utf16be_nul(&self.comment)
        };
        if comment_bytes.len() > PCP2_MAX_COMMENT_BYTES {
            return Err(FormatError::InvalidLength {
                tag: "PCP2",
                length: checked_u32_len(comment_bytes.len(), "PCP2")?,
            });
        }
        let comment_len_u16 =
            u16::try_from(comment_bytes.len()).map_err(|_| FormatError::InvalidLength {
                tag: "PCP2",
                length: u32::MAX,
            })?;
        let total_len_usize = Self::FIXED_LEN
            .checked_add(comment_bytes.len())
            .and_then(|v| v.checked_add(self.addl_data.byte_len()))
            .and_then(|v| v.checked_add(self.unknown_tail.len()))
            .ok_or(FormatError::InvalidLength {
                tag: "PCP2",
                length: u32::MAX,
            })?;
        let entry_len = checked_u32_len(total_len_usize, "PCP2")?;

        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, entry_len);
        out.extend_from_slice(&self.hot_cue.to_be_bytes());
        out.push(self.cue_type);
        out.push(self.reserved0);
        out.extend_from_slice(&self.time_scale.to_be_bytes());
        out.extend_from_slice(&self.time_ms.to_be_bytes());
        out.extend_from_slice(&self.loop_time_ms.to_be_bytes());
        out.push(self.color_id);
        out.push(self.microsec_flag);
        out.extend_from_slice(&self.in_microsec.to_be_bytes());
        out.extend_from_slice(&self.out_microsec.to_be_bytes());
        out.extend_from_slice(&self.reserved1.to_be_bytes());
        out.extend_from_slice(&self.loop_numerator.to_be_bytes());
        out.extend_from_slice(&self.loop_denominator.to_be_bytes());
        out.extend_from_slice(&self.reserved2.to_be_bytes());
        out.extend_from_slice(&comment_len_u16.to_be_bytes());
        out.extend_from_slice(&comment_bytes);

        match self.addl_data {
            Pcp2AddlData::None => {}
            Pcp2AddlData::ColorOnly {
                color_code,
                r,
                g,
                b,
            } => {
                out.extend_from_slice(&[color_code, r, g, b]);
            }
            Pcp2AddlData::Full {
                color_code,
                r,
                g,
                b,
                in_seek,
                out_seek,
            } => {
                out.extend_from_slice(&[color_code, r, g, b]);
                out.extend_from_slice(&in_seek.decoding_start_frame.to_be_bytes());
                out.extend_from_slice(&out_seek.decoding_start_frame.to_be_bytes());
                out.extend_from_slice(&in_seek.file_offset_in_block.to_be_bytes());
                out.extend_from_slice(&out_seek.file_offset_in_block.to_be_bytes());
                out.extend_from_slice(&in_seek.samples_in_block.to_be_bytes());
                out.extend_from_slice(&out_seek.samples_in_block.to_be_bytes());
            }
        }
        out.extend_from_slice(&self.unknown_tail);
        Ok(())
    }

    /// Builds a `PCP2` entry from an [`opendj_core::Cue`].
    ///
    /// # Errors
    /// Returns [`FormatError::Core`] if `cue` fails domain validation.
    pub fn from_cue(cue: &Cue) -> Result<Self> {
        cue.validate()?;
        let (loop_numerator, loop_denominator) = match cue.loop_fraction {
            Some(frac) if frac.numerator > 0 && frac.denominator > 0 => {
                (frac.numerator, frac.denominator)
            }
            _ => (0, 0),
        };
        let color_id = cue.color.map_or(0, |c| c.color_id);
        let (color_code, r, g, b) = match cue.color {
            Some(c) => (c.color_table_index.unwrap_or(0), c.r, c.g, c.b),
            None => (0, 0, 0, 0),
        };
        let has_seek = cue.in_seek_info.is_some() || cue.out_seek_info.is_some();
        let has_rgb_or_code = cue
            .color
            .is_some_and(|c| c.color_table_index.is_some() || c.r != 0 || c.g != 0 || c.b != 0);
        let addl_data = if has_seek {
            Pcp2AddlData::Full {
                color_code,
                r,
                g,
                b,
                in_seek: cue.in_seek_info.unwrap_or_default(),
                out_seek: cue.out_seek_info.unwrap_or_default(),
            }
        } else if has_rgb_or_code {
            Pcp2AddlData::ColorOnly {
                color_code,
                r,
                g,
                b,
            }
        } else {
            Pcp2AddlData::None
        };

        Ok(Self {
            hot_cue: cue.slot.anlz_hot_cue_number(),
            cue_type: cue.anlz_type(),
            reserved0: 0,
            time_scale: CUE_DEFAULT_TIME_SCALE,
            time_ms: cue.in_time_ms,
            loop_time_ms: cue.out_time_ms.unwrap_or(NO_LOOP_TIME_SENTINEL),
            color_id,
            microsec_flag: 1,
            in_microsec: cue.in_time_us,
            out_microsec: cue.out_time_us,
            reserved1: 0,
            loop_numerator,
            loop_denominator,
            reserved2: 0,
            comment: cue.comment.clone(),
            addl_data,
            unknown_tail: Vec::new(),
        })
    }

    /// Converts this `PCP2` entry into an [`opendj_core::Cue`].
    ///
    /// Note that `PCP2` does not encode `ActiveLoop` (`status == 4`) or `CueMpegInfo`; use
    /// [`merge_anlz_cues`] to combine `PCOB` and `PCO2` sections into complete [`Cue`] records.
    ///
    /// # Errors
    /// Returns [`FormatError::Core`] if `hot_cue` or color indices violate domain bounds.
    pub fn to_cue(&self) -> Result<Cue> {
        let slot = CueSlot::from_anlz_hot_cue_number(self.hot_cue)?;
        let in_time_ms = scale_ticks_to_ms(self.time_ms, self.time_scale);
        let out_time_ms = if self.cue_type == 2 && self.loop_time_ms != NO_LOOP_TIME_SENTINEL {
            Some(scale_ticks_to_ms(self.loop_time_ms, self.time_scale))
        } else {
            None
        };
        let (in_micros, out_micros) = if self.microsec_flag != 0 {
            (self.in_microsec, self.out_microsec)
        } else {
            (0, 0)
        };
        let loop_fraction = if self.loop_numerator > 0 && self.loop_denominator > 0 {
            Some(LoopFraction::new(
                self.loop_numerator,
                self.loop_denominator,
            )?)
        } else {
            None
        };

        let (color, in_seek_info, out_seek_info) = match self.addl_data {
            Pcp2AddlData::None => {
                let color = if self.color_id > 0 {
                    Some(MemoryCueColor::from_color_id(self.color_id)?.to_cue_color())
                } else {
                    None
                };
                (color, None, None)
            }
            Pcp2AddlData::ColorOnly {
                color_code,
                r,
                g,
                b,
            } => {
                let color = decode_pcp2_color(self.color_id, color_code, r, g, b)?;
                (color, None, None)
            }
            Pcp2AddlData::Full {
                color_code,
                r,
                g,
                b,
                in_seek,
                out_seek,
            } => {
                let color = decode_pcp2_color(self.color_id, color_code, r, g, b)?;
                let in_s = Some(in_seek);
                let out_s = if out_time_ms.is_some() || out_seek != CueSeekInfo::default() {
                    Some(out_seek)
                } else {
                    None
                };
                (color, in_s, out_s)
            }
        };

        Ok(Cue {
            slot,
            is_active_loop: false,
            in_time_ms,
            in_time_us: in_micros,
            out_time_ms,
            out_time_us: out_micros,
            color,
            comment: self.comment.clone(),
            loop_fraction,
            in_seek_info,
            out_seek_info,
            mpeg_info: None,
        })
    }
}

fn read_pcp2_frame(buf: &[u8]) -> Result<&[u8]> {
    let fourcc = read_fourcc(buf, 0, "PCP2")?;
    if fourcc != Pcp2Entry::TAG {
        return Err(FormatError::InvalidMagic {
            expected: "PCP2",
            actual: fourcc,
        });
    }
    let header_len = read_u32_be(buf, 4, "PCP2")?;
    if header_len != Pcp2Entry::HEADER_LEN {
        return Err(FormatError::InvalidLength {
            tag: "PCP2",
            length: header_len,
        });
    }
    let entry_len_u32 = read_u32_be(buf, 8, "PCP2")?;
    let entry_len = usize::try_from(entry_len_u32).map_err(|_| FormatError::InvalidLength {
        tag: "PCP2",
        length: entry_len_u32,
    })?;
    if entry_len < Pcp2Entry::FIXED_LEN {
        return Err(FormatError::InvalidLength {
            tag: "PCP2",
            length: entry_len_u32,
        });
    }
    read_slice(buf, 0, entry_len, "PCP2")
}

fn parse_pcp2_comment(entry_buf: &[u8]) -> Result<(String, usize)> {
    let comment_len = usize::from(read_u16_be(entry_buf, 42, "PCP2")?);
    if comment_len > PCP2_MAX_COMMENT_BYTES {
        return Err(FormatError::InvalidLength {
            tag: "PCP2",
            length: checked_u32_len(comment_len, "PCP2")?,
        });
    }
    let comment_end =
        Pcp2Entry::FIXED_LEN
            .checked_add(comment_len)
            .ok_or(FormatError::InvalidLength {
                tag: "PCP2",
                length: checked_u32_len(entry_buf.len(), "PCP2")?,
            })?;
    if comment_end > entry_buf.len() {
        return Err(FormatError::InvalidLength {
            tag: "PCP2",
            length: checked_u32_len(entry_buf.len(), "PCP2")?,
        });
    }
    let comment = if comment_len == 0 {
        String::new()
    } else {
        decode_utf16be_nul(&entry_buf[Pcp2Entry::FIXED_LEN..comment_end], "PCP2")?
    };
    Ok((comment, comment_end))
}

fn parse_pcp2_addl_data(tail: &[u8]) -> Result<(Pcp2AddlData, Vec<u8>)> {
    if tail.len() >= 44 {
        let color_code = tail[0];
        let r = tail[1];
        let g = tail[2];
        let b = tail[3];
        let in_decoding_start_frame = read_u64_be(tail, 4, "PCP2")?;
        let out_decoding_start_frame = read_u64_be(tail, 12, "PCP2")?;
        let in_file_offset_in_block = read_u64_be(tail, 20, "PCP2")?;
        let out_file_offset_in_block = read_u64_be(tail, 28, "PCP2")?;
        let in_samples_in_block = read_u32_be(tail, 36, "PCP2")?;
        let out_samples_in_block = read_u32_be(tail, 40, "PCP2")?;
        Ok((
            Pcp2AddlData::Full {
                color_code,
                r,
                g,
                b,
                in_seek: CueSeekInfo {
                    decoding_start_frame: in_decoding_start_frame,
                    file_offset_in_block: in_file_offset_in_block,
                    samples_in_block: in_samples_in_block,
                },
                out_seek: CueSeekInfo {
                    decoding_start_frame: out_decoding_start_frame,
                    file_offset_in_block: out_file_offset_in_block,
                    samples_in_block: out_samples_in_block,
                },
            },
            tail[44..].to_vec(),
        ))
    } else if tail.len() >= 4 {
        Ok((
            Pcp2AddlData::ColorOnly {
                color_code: tail[0],
                r: tail[1],
                g: tail[2],
                b: tail[3],
            },
            tail[4..].to_vec(),
        ))
    } else {
        Ok((Pcp2AddlData::None, tail.to_vec()))
    }
}

fn decode_pcp2_color(
    color_id: u8,
    color_code: u8,
    r: u8,
    g: u8,
    b: u8,
) -> Result<Option<CueColor>> {
    let color_table_index = if color_code == 0 {
        None
    } else if color_code <= 64 {
        Some(color_code)
    } else {
        return Err(FormatError::Core(CoreError::InvalidColorTableIndex(
            color_code,
        )));
    };
    if color_id == 0 && color_table_index.is_none() && r == 0 && g == 0 && b == 0 {
        Ok(None)
    } else {
        let color = CueColor {
            color_id,
            color_table_index,
            r,
            g,
            b,
        };
        color.validate()?;
        Ok(Some(color))
    }
}

/// `PCO2` (`.EXT` only) — extended cue list header (`len_header = 20`) + variable `PCP2` entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pco2Section {
    /// List type (`Memory = 0`, `Hot = 1` covering all Hot Cues A–P).
    pub list_type: CueListType,
    /// Reserved word at `+0x12` (`0`).
    pub reserved: u16,
    /// Variable-length `PCP2` entries.
    pub entries: Vec<Pcp2Entry>,
}

impl Pco2Section {
    /// `FourCC` magic `"PCO2"`.
    pub const TAG: [u8; 4] = *b"PCO2";
    /// Standard header size (`0x14` = 20 bytes).
    pub const HEADER_LEN: u32 = 20;

    /// Creates an empty `PCO2` section matching rekordbox's 20-byte empty wire header.
    #[must_use]
    pub const fn empty(list_type: CueListType) -> Self {
        Self {
            list_type,
            reserved: 0,
            entries: Vec::new(),
        }
    }

    /// Parses a `PCO2` section and all nested `PCP2` entries from its complete raw bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if the header, `cue_count`, or any nested `PCP2` is malformed.
    pub fn parse(buf: &[u8]) -> Result<Self> {
        let (len_header, len_tag) = parse_section_prefix(buf, "PCO2", Self::TAG, 20)?;
        if len_header != 20 {
            return Err(FormatError::InvalidLength {
                tag: "PCO2",
                length: checked_u32_len(len_header, "PCO2")?,
            });
        }
        let list_type = CueListType::from_u32(read_u32_be(buf, 12, "PCO2")?, "PCO2")?;
        let cue_count = usize::from(read_u16_be(buf, 16, "PCO2")?);
        let reserved = read_u16_be(buf, 18, "PCO2")?;

        let mut offset = len_header;
        let mut entries = Vec::with_capacity(cue_count);
        for _ in 0..cue_count {
            let (entry, consumed) = Pcp2Entry::parse_from_slice(&buf[offset..len_tag])?;
            offset = offset
                .checked_add(consumed)
                .ok_or(FormatError::InvalidLength {
                    tag: "PCO2",
                    length: checked_u32_len(len_tag, "PCO2")?,
                })?;
            entries.push(entry);
        }
        if offset != len_tag {
            return Err(FormatError::InvalidLength {
                tag: "PCO2",
                length: checked_u32_len(len_tag, "PCO2")?,
            });
        }
        Ok(Self {
            list_type,
            reserved,
            entries,
        })
    }

    /// Appends the wire encoding of this `PCO2` section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if `entries.len()` exceeds `u16::MAX` or any `PCP2` entry fails to encode.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let cue_count =
            u16::try_from(self.entries.len()).map_err(|_| FormatError::InvalidLength {
                tag: "PCO2",
                length: u32::MAX,
            })?;
        let mut body = Vec::new();
        for entry in &self.entries {
            entry.write_to(&mut body)?;
        }
        let body_len = checked_u32_len(body.len(), "PCO2")?;
        let len_tag = Self::HEADER_LEN
            .checked_add(body_len)
            .ok_or(FormatError::InvalidLength {
                tag: "PCO2",
                length: u32::MAX,
            })?;
        write_section_prefix(out, Self::TAG, Self::HEADER_LEN, len_tag);
        out.extend_from_slice(&self.list_type.to_u32().to_be_bytes());
        out.extend_from_slice(&cue_count.to_be_bytes());
        out.extend_from_slice(&self.reserved.to_be_bytes());
        out.extend_from_slice(&body);
        Ok(())
    }
}

/// Builds the `.DAT` `PCOB` pair `(Hot Cues A–C, Memory Cues)` from domain [`Cue`] records.
///
/// Preserves `Kind == 4` Active Loop (`status = 4`), `order_prev`/`order_next` memory-cue chaining,
/// and `CueMpegInfo` offsets (`+0x28..+0x37`).
///
/// # Errors
/// Returns [`FormatError::Core`] if any cue violates domain invariants.
pub fn cues_to_dat_pcob(cues: &[Cue]) -> Result<(PcobSection, PcobSection)> {
    let mut hot_entries = Vec::new();
    let mut mem_cues = Vec::new();
    for cue in cues {
        cue.validate()?;
        match cue.slot {
            CueSlot::Hot(idx) if idx <= 2 => hot_entries.push(cue_to_pcpt(cue, None)),
            CueSlot::Memory => mem_cues.push(cue),
            CueSlot::Hot(_) => {}
        }
    }
    let hot_section = PcobSection {
        list_type: CueListType::Hot,
        memory_count: PCOB_MEMORY_COUNT_EMPTY,
        entries: hot_entries,
    };
    let mem_section = build_memory_pcob(&mem_cues)?;
    Ok((hot_section, mem_section))
}

/// Builds the `.EXT` `PCOB` pair `(Hot Cues D–P, Memory Cues)` from domain [`Cue`] records.
///
/// Note the `Kind == 4` Active Loop gap: Hot Cue D (`CueSlot::Hot(3)`) encodes `hot_cue = 4`.
///
/// # Errors
/// Returns [`FormatError::Core`] if any cue violates domain invariants.
pub fn cues_to_ext_pcob(cues: &[Cue]) -> Result<(PcobSection, PcobSection)> {
    let mut hot_entries = Vec::new();
    let mut mem_cues = Vec::new();
    for cue in cues {
        cue.validate()?;
        match cue.slot {
            CueSlot::Hot(idx) if idx >= 3 => hot_entries.push(cue_to_pcpt(cue, None)),
            CueSlot::Memory => mem_cues.push(cue),
            CueSlot::Hot(_) => {}
        }
    }
    let hot_section = PcobSection {
        list_type: CueListType::Hot,
        memory_count: PCOB_MEMORY_COUNT_EMPTY,
        entries: hot_entries,
    };
    let mem_section = build_memory_pcob(&mem_cues)?;
    Ok((hot_section, mem_section))
}

/// Builds the `.EXT` `PCO2` pair `(All Hot Cues A–P, All Memory Cues)` from domain [`Cue`] records.
///
/// # Errors
/// Returns [`FormatError`] if any cue violates domain invariants.
pub fn cues_to_ext_pco2(cues: &[Cue]) -> Result<(Pco2Section, Pco2Section)> {
    let mut hot_entries = Vec::new();
    let mut mem_entries = Vec::new();
    for cue in cues {
        cue.validate()?;
        let entry = Pcp2Entry::from_cue(cue)?;
        match cue.slot {
            CueSlot::Hot(_) => hot_entries.push(entry),
            CueSlot::Memory => mem_entries.push(entry),
        }
    }
    Ok((
        Pco2Section {
            list_type: CueListType::Hot,
            reserved: 0,
            entries: hot_entries,
        },
        Pco2Section {
            list_type: CueListType::Memory,
            reserved: 0,
            entries: mem_entries,
        },
    ))
}

/// Merges `PCOB` (`PCPT`) and `PCO2` (`PCP2`) cue sections from `.DAT` and `.EXT` into a unified,
/// deduplicated list of [`opendj_core::Cue`] values.
///
/// Rich metadata (comments, colors, microseconds, loop fractions, 44-byte seek tuples) comes from
/// `PCO2`, while `is_active_loop` (`status == 4`) and `mpeg_info` (`+0x28..+0x37`) are overlaid
/// from matching `PCOB` entries. Any `PCOB` cue without a `PCO2` counterpart is preserved as-is.
///
/// # Errors
/// Returns [`FormatError`] if any cue entry fails conversion.
pub fn merge_anlz_cues(
    legacy_lists: &[&PcobSection],
    extended_lists: &[&Pco2Section],
) -> Result<Vec<Cue>> {
    let mut cues: Vec<Cue> = Vec::new();
    for ext_list in extended_lists {
        for entry in &ext_list.entries {
            cues.push(entry.to_cue()?);
        }
    }
    for legacy_list in legacy_lists {
        for entry in &legacy_list.entries {
            let legacy = entry.to_cue()?;
            if let Some(existing) = cues.iter_mut().find(|c| {
                c.slot == legacy.slot
                    && c.in_time_ms == legacy.in_time_ms
                    && c.out_time_ms == legacy.out_time_ms
            }) {
                if legacy.is_active_loop {
                    existing.is_active_loop = true;
                }
                if existing.mpeg_info.is_none() && legacy.mpeg_info.is_some() {
                    existing.mpeg_info = legacy.mpeg_info;
                }
            } else {
                cues.push(legacy);
            }
        }
    }
    Ok(cues)
}

fn build_memory_pcob(mem_cues: &[&Cue]) -> Result<PcobSection> {
    let mut sorted: Vec<&Cue> = mem_cues.to_vec();
    sorted.sort_by_key(|c| (c.in_time_ms, c.in_time_us));
    let count = sorted.len();
    let mut entries = Vec::with_capacity(count);
    for (idx, &cue) in sorted.iter().enumerate() {
        let prev = if idx == 0 {
            PCPT_ORDER_NONE
        } else {
            u16::try_from(idx - 1).unwrap_or(PCPT_ORDER_NONE)
        };
        let next = if idx + 1 >= count {
            PCPT_ORDER_NONE
        } else {
            u16::try_from(idx + 1).unwrap_or(PCPT_ORDER_NONE)
        };
        entries.push(cue_to_pcpt(cue, Some((prev, next))));
    }
    let memory_count = if entries.is_empty() {
        PCOB_MEMORY_COUNT_EMPTY
    } else {
        checked_u32_len(entries.len(), "PCOB")?
    };
    Ok(PcobSection {
        list_type: CueListType::Memory,
        memory_count,
        entries,
    })
}

fn cue_to_pcpt(cue: &Cue, order_links: Option<(u16, u16)>) -> PcptEntry {
    let kind = cue.kind();
    let (order_prev, order_next) = order_links.unwrap_or((PCPT_ORDER_NONE, PCPT_ORDER_NONE));
    PcptEntry {
        hot_cue: kind.anlz_hot_cue_number(),
        status: kind.pcpt_status(),
        order_const: PCPT_ORDER_CONST,
        order_prev,
        order_next,
        cue_type: cue.anlz_type(),
        reserved: 0,
        time_scale: CUE_DEFAULT_TIME_SCALE,
        time_ms: cue.in_time_ms,
        loop_time_ms: cue.out_time_ms.unwrap_or(NO_LOOP_TIME_SENTINEL),
        mpeg_info: cue.mpeg_info.unwrap_or_default(),
    }
}
