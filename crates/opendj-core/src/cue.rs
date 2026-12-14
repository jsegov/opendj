//! Cue, loop, color palette, and seek-info domain types matching ANLZ `PCOB`/`PCO2` and `djmdCue`.

use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Sentinel value rekordbox uses for an unset cue `Kind` (`0x65`).
pub const REKORDBOX_KIND_UNSET: i32 = 101;

/// Maximum zero-based hot cue index (`0..=15` corresponding to Hot Cues A through P).
pub const MAX_HOT_CUE_INDEX: u8 = 15;

/// Default hot cue `ColorTableIndex` for pads A–H in rekordbox's default scheme.
pub const HOT_CUE_DEFAULT_COLOR_INDEX: u8 = 22;

/// Default hot cue `ColorTableIndex` for extended pads I–P in rekordbox's default scheme.
pub const HOT_CUE_EXTENDED_DEFAULT_COLOR_INDEX: u8 = 26;

/// Default `ColorTableIndex` for loop cues in rekordbox's pad color table.
pub const LOOP_DEFAULT_COLOR_INDEX: u8 = 36;

const fn hot_cue_index_from_anlz(num: u32) -> Option<u8> {
    match num {
        1 => Some(0),
        2 => Some(1),
        3 => Some(2),
        4 => Some(3),
        5 => Some(4),
        6 => Some(5),
        7 => Some(6),
        8 => Some(7),
        9 => Some(8),
        10 => Some(9),
        11 => Some(10),
        12 => Some(11),
        13 => Some(12),
        14 => Some(13),
        15 => Some(14),
        16 => Some(15),
        _ => None,
    }
}

/// Cue slot identity: either a Memory Cue or Hot Cue A–P (`0..=15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CueSlot {
    /// Memory cue / memory loop (`hot_cue == 0` in ANLZ `PCPT`/`PCP2`).
    Memory,
    /// Hot cue pad index `0..=15` (`0` = A, `1` = B, ..., `15` = P).
    Hot(u8),
}

impl CueSlot {
    /// Creates a validated hot cue slot from a zero-based index (`0..=15` for A–P).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidHotCueSlot`] if `index > 15`.
    pub const fn hot(index: u8) -> Result<Self, CoreError> {
        if index > MAX_HOT_CUE_INDEX {
            return Err(CoreError::InvalidHotCueSlot(index));
        }
        Ok(Self::Hot(index))
    }

    /// Creates a hot cue slot from a pad letter (`'A'..='P'`, case-insensitive).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidHotCueLetter`] if `letter` is outside `'A'..='P'`.
    pub const fn from_letter(letter: char) -> Result<Self, CoreError> {
        let upper = letter.to_ascii_uppercase();
        if upper >= 'A' && upper <= 'P' {
            Ok(Self::Hot((upper as u8) - b'A'))
        } else {
            Err(CoreError::InvalidHotCueLetter(letter))
        }
    }

    /// Returns the pad letter (`'A'..='P'`) for hot cues, or `None` for memory cues.
    #[must_use]
    pub const fn letter(self) -> Option<char> {
        match self {
            Self::Hot(idx) if idx <= MAX_HOT_CUE_INDEX => Some((b'A' + idx) as char),
            Self::Memory | Self::Hot(_) => None,
        }
    }

    /// Converts to the ANLZ `PCPT`/`PCP2` `hot_cue` wire number (`0` = Memory, `1..=16` = A..P).
    #[must_use]
    pub const fn anlz_hot_cue_number(self) -> u32 {
        match self {
            Self::Memory => 0,
            Self::Hot(idx) => (idx as u32) + 1,
        }
    }

    /// Parses an ANLZ `PCPT`/`PCP2` `hot_cue` wire number (`0` = Memory, `1..=16` = A..P).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidAnlzHotCueNumber`] if `num > 16`.
    pub const fn from_anlz_hot_cue_number(num: u32) -> Result<Self, CoreError> {
        if num == 0 {
            return Ok(Self::Memory);
        }
        match hot_cue_index_from_anlz(num) {
            Some(idx) => Ok(Self::Hot(idx)),
            None => Err(CoreError::InvalidAnlzHotCueNumber(num)),
        }
    }

    /// Validates that a `Hot(idx)` slot is within `0..=15`.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidHotCueSlot`] if `idx > 15`.
    pub const fn validate(self) -> Result<(), CoreError> {
        match self {
            Self::Memory => Ok(()),
            Self::Hot(idx) if idx <= MAX_HOT_CUE_INDEX => Ok(()),
            Self::Hot(idx) => Err(CoreError::InvalidHotCueSlot(idx)),
        }
    }
}

/// Exact mapping of rekordbox's `djmdCue.Kind` / `analyzer::Cue::Kind` enumeration.
///
/// Crucially preserves the rekordbox `Kind == 4` Active Loop gap:
/// - `Kind == 0` (and legacy `-1`): Memory Cue (`hot_cue = 0, status = 0`)
/// - `Kind == 1..=3`: Hot Cues A, B, C (`hot_cue = 1..=3`)
/// - `Kind == 4`: Memory Active Loop (`hot_cue = 0, status = 4`)
/// - `Kind == 5..=17`: Hot Cues D..P (`hot_cue = Kind - 1 = 4..=16`)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CueKind {
    /// Standard Memory Cue or non-active Memory Loop (`Kind = 0`, `hot_cue = 0`, `status = 0`).
    MemoryCue,
    /// Memory Active Loop (`Kind = 4`, `hot_cue = 0`, `status = 4`).
    MemoryActiveLoop,
    /// Hot Cue A–P (`0..=15`, mapped to `Kind = 1..=3` for A–C and `Kind = 5..=17` for D–P).
    HotCue(u8),
}

impl CueKind {
    /// Creates a validated [`CueKind::HotCue`] for pad index `0..=15` (A–P).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidHotCueSlot`] if `index > 15`.
    pub const fn hot_cue(index: u8) -> Result<Self, CoreError> {
        if index > MAX_HOT_CUE_INDEX {
            return Err(CoreError::InvalidHotCueSlot(index));
        }
        Ok(Self::HotCue(index))
    }

    /// Decodes a rekordbox `Kind` integer into a [`CueKind`].
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidCueKind`] for unrecognized values (including sentinel `101`).
    pub const fn from_rekordbox_kind(kind: i32) -> Result<Self, CoreError> {
        match kind {
            -1 | 0 => Ok(Self::MemoryCue),
            1 => Ok(Self::HotCue(0)),
            2 => Ok(Self::HotCue(1)),
            3 => Ok(Self::HotCue(2)),
            4 => Ok(Self::MemoryActiveLoop),
            5 => Ok(Self::HotCue(3)),
            6 => Ok(Self::HotCue(4)),
            7 => Ok(Self::HotCue(5)),
            8 => Ok(Self::HotCue(6)),
            9 => Ok(Self::HotCue(7)),
            10 => Ok(Self::HotCue(8)),
            11 => Ok(Self::HotCue(9)),
            12 => Ok(Self::HotCue(10)),
            13 => Ok(Self::HotCue(11)),
            14 => Ok(Self::HotCue(12)),
            15 => Ok(Self::HotCue(13)),
            16 => Ok(Self::HotCue(14)),
            17 => Ok(Self::HotCue(15)),
            _ => Err(CoreError::InvalidCueKind(kind)),
        }
    }

    /// Encodes this [`CueKind`] to rekordbox's `Kind` integer (preserving the `Kind == 4` gap).
    #[must_use]
    pub const fn to_rekordbox_kind(self) -> i32 {
        match self {
            Self::MemoryCue => 0,
            Self::MemoryActiveLoop => 4,
            Self::HotCue(idx) if idx <= 2 => (idx as i32) + 1,
            Self::HotCue(idx) => (idx as i32) + 2,
        }
    }

    /// Decodes a [`CueKind`] from ANLZ `PCPT` `(hot_cue, status)` fields.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidAnlzHotCueNumber`] if `hot_cue > 16`.
    pub const fn from_pcpt(hot_cue: u32, status: u32) -> Result<Self, CoreError> {
        match (hot_cue, status) {
            (0, 4) => Ok(Self::MemoryActiveLoop),
            (0, _) => Ok(Self::MemoryCue),
            (n, _) => match hot_cue_index_from_anlz(n) {
                Some(idx) => Ok(Self::HotCue(idx)),
                None => Err(CoreError::InvalidAnlzHotCueNumber(hot_cue)),
            },
        }
    }

    /// Returns the ANLZ `PCPT`/`PCP2` `hot_cue` wire number (`0` = Memory, `1..=16` = A..P).
    #[must_use]
    pub const fn anlz_hot_cue_number(self) -> u32 {
        match self {
            Self::MemoryCue | Self::MemoryActiveLoop => 0,
            Self::HotCue(idx) => (idx as u32) + 1,
        }
    }

    /// Returns the ANLZ `PCPT` `status` field (`4` for Active Loop, `0` otherwise).
    #[must_use]
    pub const fn pcpt_status(self) -> u32 {
        match self {
            Self::MemoryActiveLoop => 4,
            Self::MemoryCue | Self::HotCue(_) => 0,
        }
    }

    /// Returns the corresponding [`CueSlot`].
    #[must_use]
    pub const fn slot(self) -> CueSlot {
        match self {
            Self::MemoryCue | Self::MemoryActiveLoop => CueSlot::Memory,
            Self::HotCue(idx) => CueSlot::Hot(idx),
        }
    }

    /// Returns `true` if this cue kind represents an Active Loop (`Kind == 4`).
    #[must_use]
    pub const fn is_active_loop(self) -> bool {
        matches!(self, Self::MemoryActiveLoop)
    }

    /// Returns `true` if this hot cue belongs in legacy `.DAT` `PCOB` (Hot Cues A–C).
    ///
    /// Hot Cues D–P (`3..=15`) belong in `.EXT` `PCOB` (and all A–P appear in `.EXT` `PCO2`).
    #[must_use]
    pub const fn is_dat_hot_cue(self) -> bool {
        matches!(self, Self::HotCue(0..=2))
    }
}

/// The 8 rekordbox Memory Cue colors (`MemoryCueComp::COLOR_NAME`), stored as `1..=8` in `PCP2.color_id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MemoryCueColor {
    /// `color_id = 1`: Pink
    Pink = 1,
    /// `color_id = 2`: Red
    Red = 2,
    /// `color_id = 3`: Orange
    Orange = 3,
    /// `color_id = 4`: Yellow
    Yellow = 4,
    /// `color_id = 5`: Green
    Green = 5,
    /// `color_id = 6`: Aqua
    Aqua = 6,
    /// `color_id = 7`: Blue
    Blue = 7,
    /// `color_id = 8`: Purple
    Purple = 8,
}

impl MemoryCueColor {
    /// All 8 rekordbox memory cue colors in `PCP2.color_id` order (`1..=8`).
    pub const ALL: [Self; 8] = [
        Self::Pink,
        Self::Red,
        Self::Orange,
        Self::Yellow,
        Self::Green,
        Self::Aqua,
        Self::Blue,
        Self::Purple,
    ];

    /// Looks up a [`MemoryCueColor`] from its `PCP2.color_id` (`1..=8`).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidMemoryColorId`] if `color_id` is not in `1..=8`.
    pub const fn from_color_id(color_id: u8) -> Result<Self, CoreError> {
        match color_id {
            1 => Ok(Self::Pink),
            2 => Ok(Self::Red),
            3 => Ok(Self::Orange),
            4 => Ok(Self::Yellow),
            5 => Ok(Self::Green),
            6 => Ok(Self::Aqua),
            7 => Ok(Self::Blue),
            8 => Ok(Self::Purple),
            _ => Err(CoreError::InvalidMemoryColorId(color_id)),
        }
    }

    /// Returns the `PCP2.color_id` byte (`1..=8`).
    #[must_use]
    pub const fn color_id(self) -> u8 {
        self as u8
    }

    /// Returns the human-readable rekordbox memory cue color name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pink => "Pink",
            Self::Red => "Red",
            Self::Orange => "Orange",
            Self::Yellow => "Yellow",
            Self::Green => "Green",
            Self::Aqua => "Aqua",
            Self::Blue => "Blue",
            Self::Purple => "Purple",
        }
    }

    /// Returns the canonical RGB triplet `(r, g, b)` for this memory cue color.
    #[must_use]
    pub const fn rgb(self) -> (u8, u8, u8) {
        match self {
            Self::Pink => (0xFF, 0x12, 0x7B),
            Self::Red => (0xE6, 0x28, 0x28),
            Self::Orange => (0xFF, 0x8C, 0x00),
            Self::Yellow => (0xE6, 0xD2, 0x00),
            Self::Green => (0x28, 0xE2, 0x14),
            Self::Aqua => (0x00, 0xD2, 0xE6),
            Self::Blue => (0x00, 0x5A, 0xFF),
            Self::Purple => (0xAA, 0x28, 0xFF),
        }
    }

    /// Converts this memory color into a [`CueColor`].
    #[must_use]
    pub const fn to_cue_color(self) -> CueColor {
        let (r, g, b) = self.rgb();
        CueColor {
            color_id: self.color_id(),
            color_table_index: None,
            r,
            g,
            b,
        }
    }
}

/// Cue color representation supporting both Memory Cue `color_id` (`0..=8`) and Hot Cue
/// `ColorTableIndex` (`1..=64`) + explicit `(r, g, b)` bytes from `PCP2` `addlData`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct CueColor {
    /// Memory cue color ID (`0` = none, `1..=8` = Pink..Purple in `PCP2.color_id`).
    pub color_id: u8,
    /// Optional hot cue `ColorTableIndex` (`1..=64` in `PCP2 addlData[0]`).
    pub color_table_index: Option<u8>,
    /// Red channel (`0..=255`).
    pub r: u8,
    /// Green channel (`0..=255`).
    pub g: u8,
    /// Blue channel (`0..=255`).
    pub b: u8,
}

impl CueColor {
    /// Canonical 8-entry rekordbox memory cue palette (`color_id` `1..=8`).
    pub const MEMORY_PALETTE: [Self; 8] = [
        MemoryCueColor::Pink.to_cue_color(),
        MemoryCueColor::Red.to_cue_color(),
        MemoryCueColor::Orange.to_cue_color(),
        MemoryCueColor::Yellow.to_cue_color(),
        MemoryCueColor::Green.to_cue_color(),
        MemoryCueColor::Aqua.to_cue_color(),
        MemoryCueColor::Blue.to_cue_color(),
        MemoryCueColor::Purple.to_cue_color(),
    ];

    /// Standard 16-entry colorful hot cue pad palette (matching rekordbox pad hues A–P).
    pub const HOT_CUE_PALETTE: [(u8, u8, u8, u8); 16] = [
        (22, 0x28, 0xE2, 0x14), // Green (default A–H)
        (1, 0xE6, 0x28, 0x28),  // Red
        (45, 0xFF, 0x8C, 0x00), // Orange
        (36, 0xFF, 0xA6, 0x00), // Amber / Loop default
        (30, 0xE6, 0xD2, 0x00), // Yellow
        (18, 0x00, 0xD2, 0xE6), // Aqua
        (26, 0x00, 0x5A, 0xFF), // Blue (default I–P)
        (56, 0xAA, 0x28, 0xFF), // Purple
        (60, 0xFF, 0x12, 0x7B), // Pink
        (9, 0xFF, 0x55, 0x55),  // Coral
        (14, 0x00, 0xE6, 0x96), // Mint
        (20, 0x00, 0xB4, 0xFF), // Sky
        (32, 0x96, 0xE6, 0x00), // Lime
        (41, 0xFF, 0x64, 0x00), // Tangerine
        (52, 0x78, 0x3C, 0xFF), // Indigo
        (62, 0xFF, 0x5A, 0xB4), // Rose
    ];

    /// Creates a [`CueColor`] from a [`MemoryCueColor`].
    #[must_use]
    pub const fn from_memory(color: MemoryCueColor) -> Self {
        color.to_cue_color()
    }

    /// Creates a hot cue [`CueColor`] with explicit `ColorTableIndex` (`1..=64`) and RGB triplet.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidColorTableIndex`] if `color_table_index` is not in `1..=64`.
    pub const fn from_hot_cue(
        color_table_index: u8,
        r: u8,
        g: u8,
        b: u8,
    ) -> Result<Self, CoreError> {
        if color_table_index == 0 || color_table_index > 64 {
            return Err(CoreError::InvalidColorTableIndex(color_table_index));
        }
        Ok(Self {
            color_id: 0,
            color_table_index: Some(color_table_index),
            r,
            g,
            b,
        })
    }

    /// Returns the default rekordbox hot cue color for pad index `0..=15` (or loop color if `is_loop`).
    #[must_use]
    pub const fn default_for_hot_cue(index: u8, is_loop: bool) -> Self {
        if is_loop {
            return Self {
                color_id: 0,
                color_table_index: Some(LOOP_DEFAULT_COLOR_INDEX),
                r: 0xFF,
                g: 0xA6,
                b: 0x00,
            };
        }
        if index < 8 {
            Self {
                color_id: 0,
                color_table_index: Some(HOT_CUE_DEFAULT_COLOR_INDEX),
                r: 0x28,
                g: 0xE2,
                b: 0x14,
            }
        } else {
            Self {
                color_id: 0,
                color_table_index: Some(HOT_CUE_EXTENDED_DEFAULT_COLOR_INDEX),
                r: 0x00,
                g: 0x5A,
                b: 0xFF,
            }
        }
    }

    /// Validates `color_id` (`0..=8`) and optional `color_table_index` (`1..=64`).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidMemoryColorId`] or [`CoreError::InvalidColorTableIndex`].
    pub const fn validate(self) -> Result<(), CoreError> {
        if self.color_id > 8 {
            return Err(CoreError::InvalidMemoryColorId(self.color_id));
        }
        if let Some(idx) = self.color_table_index
            && (idx == 0 || idx > 64)
        {
            return Err(CoreError::InvalidColorTableIndex(idx));
        }
        Ok(())
    }
}

/// Rational beat-loop length (`loop_numerator / loop_denominator` in `PCP2` and `djmdCue.BeatLoopSize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LoopFraction {
    /// Numerator in beats (e.g., `1`, `4`, `8`, `16`).
    pub numerator: u16,
    /// Denominator in beats (e.g., `1`, `2`, `4`, `16`; must be `>= 1`).
    pub denominator: u16,
}

impl LoopFraction {
    /// 1/16 beat loop.
    pub const SIXTEENTH: Self = Self {
        numerator: 1,
        denominator: 16,
    };
    /// 1/8 beat loop.
    pub const EIGHTH: Self = Self {
        numerator: 1,
        denominator: 8,
    };
    /// 1/4 beat loop.
    pub const QUARTER: Self = Self {
        numerator: 1,
        denominator: 4,
    };
    /// 1/2 beat loop.
    pub const HALF: Self = Self {
        numerator: 1,
        denominator: 2,
    };
    /// 1 beat loop.
    pub const ONE: Self = Self {
        numerator: 1,
        denominator: 1,
    };
    /// 2 beat loop.
    pub const TWO: Self = Self {
        numerator: 2,
        denominator: 1,
    };
    /// 4 beat loop.
    pub const FOUR: Self = Self {
        numerator: 4,
        denominator: 1,
    };
    /// 8 beat loop.
    pub const EIGHT: Self = Self {
        numerator: 8,
        denominator: 1,
    };
    /// 16 beat loop.
    pub const SIXTEEN: Self = Self {
        numerator: 16,
        denominator: 1,
    };
    /// 32 beat loop.
    pub const THIRTY_TWO: Self = Self {
        numerator: 32,
        denominator: 1,
    };

    /// Creates a validated [`LoopFraction`].
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidLoopFraction`] if `denominator == 0`.
    pub const fn new(numerator: u16, denominator: u16) -> Result<Self, CoreError> {
        if denominator == 0 {
            return Err(CoreError::InvalidLoopFraction {
                numerator,
                denominator,
            });
        }
        Ok(Self {
            numerator,
            denominator,
        })
    }

    /// Validates that `denominator != 0`.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidLoopFraction`] if `denominator == 0`.
    pub const fn validate(self) -> Result<(), CoreError> {
        if self.denominator == 0 {
            return Err(CoreError::InvalidLoopFraction {
                numerator: self.numerator,
                denominator: self.denominator,
            });
        }
        Ok(())
    }

    /// Returns the loop length in beats as `f64`.
    #[must_use]
    pub fn beats(self) -> f64 {
        f64::from(self.numerator) / f64::from(self.denominator)
    }
}

/// Hardware seek 3-tuple stored in `PCP2` 44-byte `addlData` and `djmdCue.{In,Out}PointSeekInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct CueSeekInfo {
    /// Starting audio frame/sample index for hardware decoder priming (`inDecodingStartFramePosition`).
    pub decoding_start_frame: u64,
    /// Byte offset inside the compressed container block (`inFileOffsetInBlock`).
    pub file_offset_in_block: u64,
    /// Number of decoded samples within the target block (`inNumberOfSampleInBlock`).
    pub samples_in_block: u32,
}

impl CueSeekInfo {
    /// Formats as rekordbox's `"u64,u64,u32"` CSV representation (`InPointSeekInfo`).
    #[must_use]
    pub fn to_csv(self) -> String {
        format!(
            "{},{},{}",
            self.decoding_start_frame, self.file_offset_in_block, self.samples_in_block
        )
    }

    /// Parses rekordbox's `"u64,u64,u32"` CSV representation.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidCueSeekInfoCsv`] if the CSV does not have exactly 3 valid integers.
    pub fn from_csv(csv: &str) -> Result<Self, CoreError> {
        let mut parts = csv.trim().split(',');
        let parse_err = || CoreError::InvalidCueSeekInfoCsv(csv.to_owned());
        let decoding_start_frame = parts
            .next()
            .ok_or_else(parse_err)?
            .trim()
            .parse::<u64>()
            .map_err(|_| parse_err())?;
        let file_offset_in_block = parts
            .next()
            .ok_or_else(parse_err)?
            .trim()
            .parse::<u64>()
            .map_err(|_| parse_err())?;
        let samples_in_block = parts
            .next()
            .ok_or_else(parse_err)?
            .trim()
            .parse::<u32>()
            .map_err(|_| parse_err())?;
        if parts.next().is_some() {
            return Err(parse_err());
        }
        Ok(Self {
            decoding_start_frame,
            file_offset_in_block,
            samples_in_block,
        })
    }
}

/// Optional MPEG frame seek metadata serialized in the trailing 16 bytes of `PCPT` (`+0x28..+0x37`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct CueMpegInfo {
    /// `InMpegFrame` (`PCPT +0x28`).
    pub in_mpeg_frame: u32,
    /// `OutMpegFrame` (`PCPT +0x2c`).
    pub out_mpeg_frame: u32,
    /// `InMpegAbs` (`PCPT +0x30`).
    pub in_mpeg_abs: u32,
    /// `OutMpegAbs` (`PCPT +0x34`).
    pub out_mpeg_abs: u32,
}

/// Complete cue point or loop matching ANLZ `PCOB`/`PCO2`, `rekordbox.xml`, and `djmdCue`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cue {
    /// Cue slot (`Memory` or `Hot(0..=15)` for A–P).
    pub slot: CueSlot,
    /// Whether this memory loop automatically engages when the playhead crosses `in_time` (`Kind == 4`).
    pub is_active_loop: bool,
    /// Cue or loop in-point timestamp in milliseconds.
    pub in_time_ms: u32,
    /// Sub-millisecond microsecond offset for in-point (`0..=999`, `PCP2.in_microsec`).
    pub in_time_us: u16,
    /// Optional loop out-point timestamp in milliseconds (`None` = cue point, `Some` = loop).
    pub out_time_ms: Option<u32>,
    /// Sub-millisecond microsecond offset for out-point (`0..=999`, `PCP2.out_microsec`).
    pub out_time_us: u16,
    /// Optional cue color (`color_id`, `color_table_index`, RGB).
    pub color: Option<CueColor>,
    /// Optional UTF-8 cue comment (serialized as UTF-16BE + NUL in `PCP2`).
    pub comment: String,
    /// Optional rational beat-loop length (`PCP2` `loop_numerator`/`loop_denominator`).
    pub loop_fraction: Option<LoopFraction>,
    /// Optional hardware decoder seek tuple for the cue/loop in-point.
    pub in_seek_info: Option<CueSeekInfo>,
    /// Optional hardware decoder seek tuple for the loop out-point.
    pub out_seek_info: Option<CueSeekInfo>,
    /// Optional legacy MPEG frame coordinates (`PCPT +0x28..+0x37`).
    pub mpeg_info: Option<CueMpegInfo>,
}

impl Cue {
    /// Returns the rekordbox [`CueKind`] derived from [`Self::slot`] and [`Self::is_active_loop`].
    #[must_use]
    pub const fn kind(&self) -> CueKind {
        match self.slot {
            CueSlot::Memory if self.is_active_loop => CueKind::MemoryActiveLoop,
            CueSlot::Memory => CueKind::MemoryCue,
            CueSlot::Hot(idx) => CueKind::HotCue(idx),
        }
    }

    /// Returns `true` if this cue is a loop (`out_time_ms.is_some()`, ANLZ `type == 2`).
    #[must_use]
    pub const fn is_loop(&self) -> bool {
        self.out_time_ms.is_some()
    }

    /// Returns the ANLZ `type` byte (`1` = point, `2` = loop).
    #[must_use]
    pub const fn anlz_type(&self) -> u8 {
        if self.is_loop() { 2 } else { 1 }
    }

    /// Returns the full in-point timestamp in microseconds.
    #[must_use]
    pub const fn in_timestamp_us(&self) -> u64 {
        (self.in_time_ms as u64) * 1_000 + (self.in_time_us as u64)
    }

    /// Returns the full out-point timestamp in microseconds if this cue is a loop.
    #[must_use]
    pub const fn out_timestamp_us(&self) -> Option<u64> {
        match self.out_time_ms {
            Some(ms) => Some((ms as u64) * 1_000 + (self.out_time_us as u64)),
            None => None,
        }
    }

    /// Validates all cue invariants (slot range, microseconds `0..=999`, loop bounds, active loop,
    /// color ranges, and loop fraction).
    ///
    /// # Errors
    /// Returns a [`CoreError`] describing the violated invariant.
    pub fn validate(&self) -> Result<(), CoreError> {
        self.slot.validate()?;
        if self.in_time_us > 999 {
            return Err(CoreError::InvalidMicrosecond(self.in_time_us));
        }
        if self.out_time_us > 999 {
            return Err(CoreError::InvalidMicrosecond(self.out_time_us));
        }
        if let Some(out_us) = self.out_timestamp_us() {
            let in_us = self.in_timestamp_us();
            if out_us < in_us {
                return Err(CoreError::InvalidLoopBounds { in_us, out_us });
            }
        } else if self.is_active_loop {
            return Err(CoreError::InvalidActiveLoop);
        }
        if self.is_active_loop && !matches!(self.slot, CueSlot::Memory) {
            return Err(CoreError::InvalidActiveLoop);
        }
        if let Some(color) = self.color {
            color.validate()?;
        }
        if let Some(fraction) = self.loop_fraction {
            fraction.validate()?;
        }
        Ok(())
    }
}
