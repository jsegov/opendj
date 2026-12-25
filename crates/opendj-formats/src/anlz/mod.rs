//! ANLZ `.DAT`, `.EXT`, and `.2EX` (`PMAI`) binary reader, writer, and fast USB-export patcher.
//!
//! Every `.DAT`, `.EXT`, and `.2EX` file begins with a 28-byte big-endian `PMAI` header followed
//! by concatenated tagged sections (`[4B FourCC][4B len_header][4B len_tag][payload...]`).
//! Unrecognized section tags are preserved verbatim as [`AnlzSection::Unknown`] so forward-compat
//! rekordbox tags survive round-trips losslessly.

pub mod cues;
pub mod patch;
pub mod sections;
pub mod waveforms;
mod wire;

pub use cues::{
    CUE_DEFAULT_TIME_SCALE, CueListType, NO_LOOP_TIME_SENTINEL, PCOB_MEMORY_COUNT_EMPTY,
    PCP2_MAX_COMMENT_BYTES, PCPT_ORDER_CONST, PCPT_ORDER_NONE, Pco2Section, PcobSection,
    Pcp2AddlData, Pcp2Entry, PcptEntry, cues_to_dat_pcob, cues_to_ext_pco2, cues_to_ext_pcob,
    merge_anlz_cues,
};
pub use patch::{AnlzFileKind, AnlzMirPatch, patch_anlz_for_usb_export, patch_anlz_mir_sections};
pub use sections::{
    PQTZ_DEFAULT_ENTRY_HEADER, PSSI_SCRAMBLE_KEY, PSSI_SCRAMBLE_OFFSET, PpthSection, Pqt2Section,
    PqtzBeat, PqtzSection, PssiEntry, PssiSection, Pvb2Section, PvbrSection, PvdiSection,
    combine_beat_grid, is_pssi_unscrambled_payload, xor_pssi_payload,
};
pub use waveforms::{
    PWAV_DEFAULT_FLAGS, PWV5_HEIGHT_BITS, PWV5_RGB_BITS, PwavSection, Pwv2Section, Pwv3Section,
    Pwv4Section, Pwv5Section, Pwv6Section, Pwv7Section, PwvcSection, WAVEFORM_DETAILED_FPS,
    pack_mono_bar, pack_pwv5, unpack_mono_bar, unpack_pwv5,
};

use opendj_core::{
    AnalysisBundle, BeatGrid, Cue, SeekTable, SongStructure, VocalPresence, WaveformSet,
};

use self::wire::{
    SECTION_PREFIX_LEN, checked_u32_len, read_fourcc, read_u32_be, write_section_prefix,
};
use crate::{FormatError, Result};

/// `FourCC` magic `"PMAI"` at offset `0x00` of every `.DAT`, `.EXT`, and `.2EX` file.
pub const PMAI_TAG: [u8; 4] = *b"PMAI";

/// Standard `PMAI` container header length (`28` / `0x1c` bytes).
pub const PMAI_HEADER_LEN: u32 = 28;

/// Standard 16-byte `PMAI` header tail (`+0x0c..+0x1b`) observed across all 2,066 local and
/// 1,344 USB ANLZ files (`00000001 00010000 00010000 00000000`).
pub const DEFAULT_PMAI_HEADER_TAIL: [u8; 16] = [
    0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Preserved opaque section for unknown or forward-compatibility ANLZ `FourCC` tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnknownSection {
    /// 4-byte ASCII `FourCC` tag (e.g., `*b"PKEY"`).
    pub tag: [u8; 4],
    /// Declared `len_header` field (`>= 12`).
    pub len_header: u32,
    /// Raw section bytes following the 12-byte common prefix (`offset 0x0c..len_tag`).
    pub payload: Vec<u8>,
}

impl UnknownSection {
    /// Appends the verbatim wire encoding of this unknown section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError::InvalidLength`] if `12 + payload.len()` overflows `u32` or is smaller
    /// than `len_header`.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        let total = SECTION_PREFIX_LEN.checked_add(self.payload.len()).ok_or(
            FormatError::InvalidLength {
                tag: "UNKNOWN",
                length: u32::MAX,
            },
        )?;
        let len_tag = checked_u32_len(total, "UNKNOWN")?;
        if self.len_header < 12 || self.len_header > len_tag {
            return Err(FormatError::InvalidLength {
                tag: "UNKNOWN",
                length: self.len_header,
            });
        }
        write_section_prefix(out, self.tag, self.len_header, len_tag);
        out.extend_from_slice(&self.payload);
        Ok(())
    }
}

/// Tagged section inside an ANLZ `PMAI` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnlzSection {
    /// `PPTH`: `UTF-16BE` NUL-terminated audio file path.
    Ppth(PpthSection),
    /// `PVBR`: MP3 VBR 401-entry seek index (`.DAT`).
    Pvbr(PvbrSection),
    /// `PVB2`: FLAC 20-byte `FLAC__StreamMetadata_SeekPoint` table (`.EXT`).
    Pvb2(Pvb2Section),
    /// `PQTZ`: standard millisecond beatgrid (`.DAT`).
    Pqtz(PqtzSection),
    /// `PQT2`: extended sub-millisecond beatgrid + anchors + checksum (`.EXT`).
    Pqt2(Pqt2Section),
    /// `PWAV`: 400-column preview monochrome waveform (`.DAT`).
    Pwav(PwavSection),
    /// `PWV2`: 100-column tiny preview monochrome waveform (`.DAT`).
    Pwv2(Pwv2Section),
    /// `PWV3`: 150 fps detailed monochrome scroll waveform (`.EXT`).
    Pwv3(Pwv3Section),
    /// `PWV4`: 1,200-column signed `i8` preview RGB color waveform (`.EXT`).
    Pwv4(Pwv4Section),
    /// `PWV5`: 150 fps detailed RGB scroll waveform (`0x0096_0305` header, `.EXT`).
    Pwv5(Pwv5Section),
    /// `PWV6`: 1,200-column **Preview (Whole)** 3-band waveform (`.2EX`).
    Pwv6(Pwv6Section),
    /// `PWV7`: 150 fps **Detailed (Scroll)** 3-band waveform (`.2EX`).
    Pwv7(Pwv7Section),
    /// `PWVC`: 3-band normalization gain percentages `[Low, Mid, High]` (`.2EX`).
    Pwvc(PwvcSection),
    /// `PCOB`: legacy cue list (`PCPT` entries, `.DAT` and `.EXT`).
    Pcob(PcobSection),
    /// `PCO2`: extended cue list (`PCP2` entries, `.EXT`).
    Pco2(Pco2Section),
    /// `PSSI`: song structure / phrase analysis (unscrambled local or XOR-scrambled USB, `.EXT`).
    Pssi(PssiSection),
    /// `PVDI`: per-frame vocal detection presence (`{0..4}`, `.2EX`).
    Pvdi(PvdiSection),
    /// Unknown or forward-compatibility section preserved verbatim across round-trips.
    Unknown(UnknownSection),
}

impl AnlzSection {
    /// Returns the 4-byte ASCII `FourCC` tag of this section.
    #[must_use]
    pub const fn tag(&self) -> [u8; 4] {
        match self {
            Self::Ppth(_) => PpthSection::TAG,
            Self::Pvbr(_) => PvbrSection::TAG,
            Self::Pvb2(_) => Pvb2Section::TAG,
            Self::Pqtz(_) => PqtzSection::TAG,
            Self::Pqt2(_) => Pqt2Section::TAG,
            Self::Pwav(_) => PwavSection::TAG,
            Self::Pwv2(_) => Pwv2Section::TAG,
            Self::Pwv3(_) => Pwv3Section::TAG,
            Self::Pwv4(_) => Pwv4Section::TAG,
            Self::Pwv5(_) => Pwv5Section::TAG,
            Self::Pwv6(_) => Pwv6Section::TAG,
            Self::Pwv7(_) => Pwv7Section::TAG,
            Self::Pwvc(_) => PwvcSection::TAG,
            Self::Pcob(_) => PcobSection::TAG,
            Self::Pco2(_) => Pco2Section::TAG,
            Self::Pssi(_) => PssiSection::TAG,
            Self::Pvdi(_) => PvdiSection::TAG,
            Self::Unknown(raw) => raw.tag,
        }
    }

    /// Parses one complete section slice starting with `[4B FourCC][4B len_header][4B len_tag]`.
    fn parse(buf: &[u8]) -> Result<Self> {
        let tag = read_fourcc(buf, 0, "ANLZ")?;
        match tag {
            PpthSection::TAG => Ok(Self::Ppth(PpthSection::parse(buf)?)),
            PvbrSection::TAG => Ok(Self::Pvbr(PvbrSection::parse(buf)?)),
            Pvb2Section::TAG => Ok(Self::Pvb2(Pvb2Section::parse(buf)?)),
            PqtzSection::TAG => Ok(Self::Pqtz(PqtzSection::parse(buf)?)),
            Pqt2Section::TAG => Ok(Self::Pqt2(Pqt2Section::parse(buf)?)),
            PwavSection::TAG => Ok(Self::Pwav(PwavSection::parse(buf)?)),
            Pwv2Section::TAG => Ok(Self::Pwv2(Pwv2Section::parse(buf)?)),
            Pwv3Section::TAG => Ok(Self::Pwv3(Pwv3Section::parse(buf)?)),
            Pwv4Section::TAG => Ok(Self::Pwv4(Pwv4Section::parse(buf)?)),
            Pwv5Section::TAG => Ok(Self::Pwv5(Pwv5Section::parse(buf)?)),
            Pwv6Section::TAG => Ok(Self::Pwv6(Pwv6Section::parse(buf)?)),
            Pwv7Section::TAG => Ok(Self::Pwv7(Pwv7Section::parse(buf)?)),
            PwvcSection::TAG => Ok(Self::Pwvc(PwvcSection::parse(buf)?)),
            PcobSection::TAG => Ok(Self::Pcob(PcobSection::parse(buf)?)),
            Pco2Section::TAG => Ok(Self::Pco2(Pco2Section::parse(buf)?)),
            PssiSection::TAG => Ok(Self::Pssi(PssiSection::parse(buf)?)),
            PvdiSection::TAG => Ok(Self::Pvdi(PvdiSection::parse(buf)?)),
            other => {
                let len_header = read_u32_be(buf, 4, "UNKNOWN")?;
                let len_tag_u32 = read_u32_be(buf, 8, "UNKNOWN")?;
                let len_tag =
                    usize::try_from(len_tag_u32).map_err(|_| FormatError::InvalidLength {
                        tag: "UNKNOWN",
                        length: len_tag_u32,
                    })?;
                if usize::try_from(len_header).unwrap_or(usize::MAX) < SECTION_PREFIX_LEN
                    || len_tag != buf.len()
                    || usize::try_from(len_header).unwrap_or(usize::MAX) > len_tag
                {
                    return Err(FormatError::InvalidLength {
                        tag: "UNKNOWN",
                        length: len_header,
                    });
                }
                Ok(Self::Unknown(UnknownSection {
                    tag: other,
                    len_header,
                    payload: buf[SECTION_PREFIX_LEN..].to_vec(),
                }))
            }
        }
    }

    /// Appends the wire encoding of this section to `out`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if section validation or length encoding fails.
    pub fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::Ppth(s) => s.write_to(out),
            Self::Pvbr(s) => s.write_to(out),
            Self::Pvb2(s) => s.write_to(out),
            Self::Pqtz(s) => s.write_to(out),
            Self::Pqt2(s) => s.write_to(out),
            Self::Pwav(s) => s.write_to(out),
            Self::Pwv2(s) => s.write_to(out),
            Self::Pwv3(s) => s.write_to(out),
            Self::Pwv4(s) => s.write_to(out),
            Self::Pwv5(s) => s.write_to(out),
            Self::Pwv6(s) => s.write_to(out),
            Self::Pwv7(s) => s.write_to(out),
            Self::Pwvc(s) => {
                s.write_to(out);
                Ok(())
            }
            Self::Pcob(s) => s.write_to(out),
            Self::Pco2(s) => s.write_to(out),
            Self::Pssi(s) => s.write_to(out),
            Self::Pvdi(s) => s.write_to(out),
            Self::Unknown(s) => s.write_to(out),
        }
    }
}

/// Complete parsed `PMAI` ANLZ file (`.DAT`, `.EXT`, or `.2EX`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnlzFile {
    /// Bytes `0x0c..len_header` of the `PMAI` header (default 16-byte [`DEFAULT_PMAI_HEADER_TAIL`]).
    pub header_tail: Vec<u8>,
    /// Ordered sections contained inside this `PMAI` file.
    pub sections: Vec<AnlzSection>,
}

impl Default for AnlzFile {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl AnlzFile {
    /// Creates a new `PMAI` container with the standard 28-byte header and given sections.
    #[must_use]
    pub fn new(sections: Vec<AnlzSection>) -> Self {
        Self {
            header_tail: DEFAULT_PMAI_HEADER_TAIL.to_vec(),
            sections,
        }
    }

    /// Parses a complete `.DAT`, `.EXT`, or `.2EX` `PMAI` byte buffer.
    ///
    /// Note: `.3EX` files are raw `MessagePack` embeddings (not `PMAI`) and will return
    /// [`FormatError::InvalidMagic`].
    ///
    /// # Errors
    /// Returns [`FormatError`] if the `PMAI` header or any contained section is truncated or invalid.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let fourcc = read_fourcc(bytes, 0, "PMAI")?;
        if fourcc != PMAI_TAG {
            return Err(FormatError::InvalidMagic {
                expected: "PMAI",
                actual: fourcc,
            });
        }
        let len_header_u32 = read_u32_be(bytes, 4, "PMAI")?;
        let len_file_u32 = read_u32_be(bytes, 8, "PMAI")?;
        let len_header =
            usize::try_from(len_header_u32).map_err(|_| FormatError::InvalidLength {
                tag: "PMAI",
                length: len_header_u32,
            })?;
        let len_file = usize::try_from(len_file_u32).map_err(|_| FormatError::InvalidLength {
            tag: "PMAI",
            length: len_file_u32,
        })?;
        if len_header < SECTION_PREFIX_LEN || len_header > len_file {
            return Err(FormatError::InvalidLength {
                tag: "PMAI",
                length: len_header_u32,
            });
        }
        if len_file > bytes.len() {
            return Err(FormatError::UnexpectedEof {
                context: "PMAI",
                expected: len_file,
                actual: bytes.len(),
            });
        }
        if len_file != bytes.len() {
            return Err(FormatError::InvalidLength {
                tag: "PMAI",
                length: len_file_u32,
            });
        }

        let header_tail = bytes[SECTION_PREFIX_LEN..len_header].to_vec();
        let mut sections = Vec::new();
        let mut offset = len_header;

        while offset < len_file {
            let sec_hdr_u32 = read_u32_be(bytes, offset + 4, "ANLZ")?;
            let sec_len_u32 = read_u32_be(bytes, offset + 8, "ANLZ")?;
            let sec_hdr = usize::try_from(sec_hdr_u32).map_err(|_| FormatError::InvalidLength {
                tag: "ANLZ",
                length: sec_hdr_u32,
            })?;
            let sec_len = usize::try_from(sec_len_u32).map_err(|_| FormatError::InvalidLength {
                tag: "ANLZ",
                length: sec_len_u32,
            })?;
            if sec_hdr < SECTION_PREFIX_LEN || sec_len < sec_hdr {
                return Err(FormatError::InvalidLength {
                    tag: "ANLZ",
                    length: sec_len_u32,
                });
            }
            let sec_end = offset
                .checked_add(sec_len)
                .ok_or(FormatError::InvalidLength {
                    tag: "ANLZ",
                    length: sec_len_u32,
                })?;
            if sec_end > len_file {
                return Err(FormatError::UnexpectedEof {
                    context: "ANLZ",
                    expected: sec_end,
                    actual: len_file,
                });
            }
            sections.push(AnlzSection::parse(&bytes[offset..sec_end])?);
            offset = sec_end;
        }

        Ok(Self {
            header_tail,
            sections,
        })
    }

    /// Serializes this `PMAI` container and all of its sections to big-endian wire bytes.
    ///
    /// # Errors
    /// Returns [`FormatError`] if any section fails validation or the file exceeds `u32::MAX` bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let len_header_usize = SECTION_PREFIX_LEN
            .checked_add(self.header_tail.len())
            .ok_or(FormatError::InvalidLength {
                tag: "PMAI",
                length: u32::MAX,
            })?;
        let len_header = checked_u32_len(len_header_usize, "PMAI")?;
        let mut out = Vec::with_capacity(len_header_usize + 128);
        write_section_prefix(&mut out, PMAI_TAG, len_header, 0);
        out.extend_from_slice(&self.header_tail);
        for section in &self.sections {
            section.write_to(&mut out)?;
        }
        let len_file = checked_u32_len(out.len(), "PMAI")?;
        out[8..12].copy_from_slice(&len_file.to_be_bytes());
        Ok(out)
    }

    /// Returns the first `PPTH` audio path in this container, if present.
    #[must_use]
    pub fn ppth(&self) -> Option<&PpthSection> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Ppth(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PVBR` MP3 VBR seek table, if present.
    #[must_use]
    pub fn pvbr(&self) -> Option<&PvbrSection> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pvbr(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PVB2` FLAC seek table, if present.
    #[must_use]
    pub fn pvb2(&self) -> Option<&Pvb2Section> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pvb2(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PQTZ` standard beatgrid section, if present.
    #[must_use]
    pub fn pqtz(&self) -> Option<&PqtzSection> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pqtz(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PQT2` extended beatgrid section, if present.
    #[must_use]
    pub fn pqt2(&self) -> Option<&Pqt2Section> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pqt2(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PWAV` preview mono waveform section, if present.
    #[must_use]
    pub fn pwav(&self) -> Option<&PwavSection> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pwav(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PWV2` tiny preview waveform section, if present.
    #[must_use]
    pub fn pwv2(&self) -> Option<&Pwv2Section> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pwv2(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PWV3` 150 fps detailed monochrome waveform section, if present.
    #[must_use]
    pub fn pwv3(&self) -> Option<&Pwv3Section> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pwv3(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PWV4` signed preview RGB waveform section, if present.
    #[must_use]
    pub fn pwv4(&self) -> Option<&Pwv4Section> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pwv4(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PWV5` 150 fps detailed RGB waveform section, if present.
    #[must_use]
    pub fn pwv5(&self) -> Option<&Pwv5Section> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pwv5(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PWV6` 1,200-column **Preview (Whole)** 3-band waveform section, if present.
    #[must_use]
    pub fn pwv6(&self) -> Option<&Pwv6Section> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pwv6(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PWV7` 150 fps **Detailed (Scroll)** 3-band waveform section, if present.
    #[must_use]
    pub fn pwv7(&self) -> Option<&Pwv7Section> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pwv7(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PWVC` 3-band normalization coefficient section, if present.
    #[must_use]
    pub fn pwvc(&self) -> Option<&PwvcSection> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pwvc(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PSSI` song structure section, if present.
    #[must_use]
    pub fn pssi(&self) -> Option<&PssiSection> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pssi(v) => Some(v),
            _ => None,
        })
    }

    /// Returns the `PVDI` vocal detection section, if present.
    #[must_use]
    pub fn pvdi(&self) -> Option<&PvdiSection> {
        self.sections.iter().find_map(|s| match s {
            AnlzSection::Pvdi(v) => Some(v),
            _ => None,
        })
    }

    /// Returns an iterator over all `PCOB` sections in this container.
    pub fn pcobs(&self) -> impl Iterator<Item = &PcobSection> {
        self.sections.iter().filter_map(|s| match s {
            AnlzSection::Pcob(v) => Some(v),
            _ => None,
        })
    }

    /// Returns an iterator over all `PCO2` sections in this container.
    pub fn pco2s(&self) -> impl Iterator<Item = &Pco2Section> {
        self.sections.iter().filter_map(|s| match s {
            AnlzSection::Pco2(v) => Some(v),
            _ => None,
        })
    }

    /// Builds a rekordbox-compatible `ANLZ0000.DAT` container from an [`AnalysisBundle`].
    ///
    /// Section order matches rekordbox 7: `PPTH`, `PVBR`, `PQTZ`, `PWAV`, `PWV2`, `PCOB(Hot A–C)`,
    /// `PCOB(Memory)`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if `bundle` fails validation or cue/seek encoding fails.
    pub fn build_dat(bundle: &AnalysisBundle) -> Result<Self> {
        bundle.validate()?;
        let mut sections = Vec::with_capacity(7);
        sections.push(AnlzSection::Ppth(PpthSection::new(&bundle.audio_path)));

        let pvbr = match &bundle.seek_table {
            Some(SeekTable::Mp3Vbr(entries)) => PvbrSection::new(entries.clone())?,
            _ => PvbrSection::default(),
        };
        sections.push(AnlzSection::Pvbr(pvbr));

        if let Some(grid) = &bundle.beat_grid {
            sections.push(AnlzSection::Pqtz(PqtzSection::from_beat_grid(grid)));
        }
        if !bundle.waveforms.pwav.is_empty() {
            sections.push(AnlzSection::Pwav(PwavSection::new(
                bundle.waveforms.pwav.clone(),
            )));
        }
        if !bundle.waveforms.pwv2.is_empty() {
            sections.push(AnlzSection::Pwv2(Pwv2Section::new(
                bundle.waveforms.pwv2.clone(),
            )));
        }

        let (pcob_hot, pcob_mem) = cues_to_dat_pcob(&bundle.cues)?;
        sections.push(AnlzSection::Pcob(pcob_hot));
        sections.push(AnlzSection::Pcob(pcob_mem));

        Ok(Self::new(sections))
    }

    /// Builds a rekordbox-compatible `ANLZ0000.EXT` container from an [`AnalysisBundle`].
    ///
    /// Set `scramble_pssi = false` for local macOS `USBANLZ` storage or `true` for USB export.
    /// Section order matches rekordbox 7: `PPTH`, `PWV3`, `PCOB(Hot D–P)`, `PCOB(Memory)`,
    /// `PCO2(Hot A–P)`, `PCO2(Memory)`, `PQT2`, `PWV5`, `PWV4`, `[PVB2]`, `[PSSI]`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if `bundle` fails validation or section encoding fails.
    pub fn build_ext(bundle: &AnalysisBundle, scramble_pssi: bool) -> Result<Self> {
        bundle.validate()?;
        let mut sections = Vec::with_capacity(11);
        sections.push(AnlzSection::Ppth(PpthSection::new(&bundle.audio_path)));

        if !bundle.waveforms.pwv3.is_empty() {
            sections.push(AnlzSection::Pwv3(Pwv3Section::new(
                bundle.waveforms.pwv3.clone(),
            )));
        }

        let (legacy_hot, legacy_mem) = cues_to_ext_pcob(&bundle.cues)?;
        let (ext_hot, ext_mem) = cues_to_ext_pco2(&bundle.cues)?;
        sections.push(AnlzSection::Pcob(legacy_hot));
        sections.push(AnlzSection::Pcob(legacy_mem));
        sections.push(AnlzSection::Pco2(ext_hot));
        sections.push(AnlzSection::Pco2(ext_mem));

        if let Some(grid) = &bundle.beat_grid {
            sections.push(AnlzSection::Pqt2(Pqt2Section::from_beat_grid(grid)?));
        }
        if !bundle.waveforms.pwv5.is_empty() {
            sections.push(AnlzSection::Pwv5(Pwv5Section::new(
                bundle.waveforms.pwv5.clone(),
            )));
        }
        if !bundle.waveforms.pwv4.is_empty() {
            sections.push(AnlzSection::Pwv4(Pwv4Section::new(
                bundle.waveforms.pwv4.clone(),
            )));
        }
        if let Some(SeekTable::Flac(points)) = &bundle.seek_table {
            sections.push(AnlzSection::Pvb2(Pvb2Section::new(
                bundle.total_samples,
                points.clone(),
            )));
        }
        if let Some(structure) = &bundle.song_structure {
            sections.push(AnlzSection::Pssi(PssiSection::from_song_structure(
                structure,
                scramble_pssi,
            )));
        }

        Ok(Self::new(sections))
    }

    /// Builds a rekordbox-compatible `ANLZ0000.2EX` container from an [`AnalysisBundle`].
    ///
    /// Section order matches rekordbox 7: `PPTH`, `PWV7` (Detailed 3-band), `PWV6` (Preview
    /// 3-band), `PWVC`, `[PVDI]`.
    ///
    /// # Errors
    /// Returns [`FormatError`] if `bundle` fails validation.
    pub fn build_ex2(bundle: &AnalysisBundle) -> Result<Self> {
        bundle.validate()?;
        let mut sections = Vec::with_capacity(5);
        sections.push(AnlzSection::Ppth(PpthSection::new(&bundle.audio_path)));

        if !bundle.waveforms.pwv7.is_empty() {
            sections.push(AnlzSection::Pwv7(Pwv7Section::new(
                bundle.waveforms.pwv7.clone(),
            )));
        }
        if !bundle.waveforms.pwv6.is_empty() {
            sections.push(AnlzSection::Pwv6(Pwv6Section::new(
                bundle.waveforms.pwv6.clone(),
            )));
        }
        sections.push(AnlzSection::Pwvc(PwvcSection::from_array(
            bundle.waveforms.pwvc,
        )));

        if let Some(vocal) = &bundle.vocal_presence {
            sections.push(AnlzSection::Pvdi(PvdiSection::from_vocal_presence(vocal)?));
        }

        Ok(Self::new(sections))
    }
}

/// Extracted domain-level analysis artifacts combined from a `.DAT`, `.EXT`, and `.2EX` triplet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedAnlzTriplet {
    /// Audio file path from `PPTH`.
    pub audio_path: Option<String>,
    /// Combined `PQTZ` + verified `PQT2` beatgrid.
    pub beat_grid: Option<BeatGrid>,
    /// Combined multi-resolution waveform set across `.DAT`, `.EXT`, and `.2EX`.
    pub waveforms: WaveformSet,
    /// Merged cues from `PCOB` (Active Loop + MPEG offsets) and `PCO2` (comments, colors, µs, seek).
    pub cues: Vec<Cue>,
    /// Seek table (`PVB2` preferred for FLAC, else non-zero `PVBR` for MP3 VBR).
    pub seek_table: Option<SeekTable>,
    /// Song structure from `PSSI`.
    pub song_structure: Option<SongStructure>,
    /// Per-frame vocal presence from `PVDI`.
    pub vocal_presence: Option<VocalPresence>,
}

/// Combines parsed `.DAT`, optional `.EXT`, and optional `.2EX` [`AnlzFile`] containers into
/// validated `opendj-core` domain structures.
///
/// # Errors
/// Returns [`FormatError`] if `PQT2` disagrees with `PQTZ`, detailed waveform column counts
/// (`PWV3`/`PWV5`/`PWV7`) disagree, or any cue/vocal/beat invariant is violated.
pub fn extract_triplet(
    dat: &AnlzFile,
    ext: Option<&AnlzFile>,
    ex2: Option<&AnlzFile>,
) -> Result<ParsedAnlzTriplet> {
    let audio_path = dat
        .ppth()
        .or_else(|| ext.and_then(AnlzFile::ppth))
        .or_else(|| ex2.and_then(AnlzFile::ppth))
        .map(|p| p.path.clone());

    let beat_grid = match (dat.pqtz(), ext.and_then(AnlzFile::pqt2)) {
        (Some(standard_grid), extended_grid) => {
            Some(combine_beat_grid(standard_grid, extended_grid)?)
        }
        (None, _) => None,
    };

    let mut waveforms = WaveformSet::default();
    if let Some(s) = dat.pwav() {
        waveforms.pwav.clone_from(&s.entries);
    }
    if let Some(s) = dat.pwv2() {
        waveforms.pwv2.clone_from(&s.entries);
    }
    if let Some(ext_file) = ext {
        if let Some(s) = ext_file.pwv3() {
            waveforms.pwv3.clone_from(&s.entries);
        }
        if let Some(s) = ext_file.pwv4() {
            waveforms.pwv4.clone_from(&s.entries);
        }
        if let Some(s) = ext_file.pwv5() {
            waveforms.pwv5.clone_from(&s.entries);
        }
    }
    if let Some(ex2_file) = ex2 {
        if let Some(s) = ex2_file.pwv6() {
            waveforms.pwv6.clone_from(&s.entries);
        }
        if let Some(s) = ex2_file.pwv7() {
            waveforms.pwv7.clone_from(&s.entries);
        }
        if let Some(s) = ex2_file.pwvc() {
            waveforms.pwvc = s.as_array();
        }
    }
    waveforms.validate()?;

    let mut legacy_cues: Vec<&PcobSection> = dat.pcobs().collect();
    let mut ext_cues: Vec<&Pco2Section> = Vec::new();
    if let Some(ext_file) = ext {
        legacy_cues.extend(ext_file.pcobs());
        ext_cues.extend(ext_file.pco2s());
    }
    let cues = merge_anlz_cues(&legacy_cues, &ext_cues)?;

    let seek_table = if let Some(pvb2) = ext.and_then(AnlzFile::pvb2) {
        Some(SeekTable::Flac(pvb2.seek_points.clone()))
    } else if let Some(pvbr) = dat.pvbr()
        && pvbr.entries.iter().any(|&v| v != 0)
    {
        Some(SeekTable::Mp3Vbr(pvbr.entries.clone()))
    } else {
        None
    };

    let song_structure = ext
        .and_then(AnlzFile::pssi)
        .map(PssiSection::to_song_structure);
    let vocal_presence = ex2
        .and_then(AnlzFile::pvdi)
        .map(PvdiSection::to_vocal_presence);

    Ok(ParsedAnlzTriplet {
        audio_path,
        beat_grid,
        waveforms,
        cues,
        seek_table,
        song_structure,
        vocal_presence,
    })
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use opendj_core::{
        AnalysisBundle, BeatAnalysisMode, BeatEntry, BeatGrid, Cue, CueColor, CueMpegInfo,
        CueSeekInfo, CueSlot, FlacSeekPoint, LoopFraction, MemoryCueColor, PhraseEntry, PhraseMood,
        SeekTable, SongStructure, TrackId, VocalPresence, WaveformSet,
    };

    use super::*;

    type TestResult = std::result::Result<(), Box<dyn Error>>;

    fn sample_beat_grid() -> Result<BeatGrid> {
        let entries = vec![
            BeatEntry::new(1, 13_000, 77, 29)?,
            BeatEntry::new(2, 13_000, 538, 548)?,
            BeatEntry::new(3, 13_000, 1_000, 90)?,
            BeatEntry::new(4, 13_000, 1_461, 632)?,
            BeatEntry::new(1, 13_000, 1_923, 174)?,
        ];
        Ok(BeatGrid::new(BeatAnalysisMode::Normal, entries)?)
    }

    fn sample_cues() -> Result<Vec<Cue>> {
        Ok(vec![
            // Hot Cue A (DAT PCOB + EXT PCO2)
            Cue {
                slot: CueSlot::hot(0)?,
                is_active_loop: false,
                in_time_ms: 1_000,
                in_time_us: 90,
                out_time_ms: None,
                out_time_us: 0,
                color: Some(CueColor::from_hot_cue(22, 0x28, 0xE2, 0x14)?),
                comment: "Drop A".to_owned(),
                loop_fraction: None,
                in_seek_info: Some(CueSeekInfo {
                    decoding_start_frame: 44_100,
                    file_offset_in_block: 12_345,
                    samples_in_block: 1_152,
                }),
                out_seek_info: None,
                mpeg_info: Some(CueMpegInfo {
                    in_mpeg_frame: 38,
                    out_mpeg_frame: 0,
                    in_mpeg_abs: 15_872,
                    out_mpeg_abs: 0,
                }),
            },
            // Hot Cue D (Kind == 5 -> hot_cue = 4; EXT PCOB + EXT PCO2, NOT DAT PCOB!)
            Cue {
                slot: CueSlot::hot(3)?,
                is_active_loop: false,
                in_time_ms: 32_000,
                in_time_us: 500,
                out_time_ms: Some(39_384),
                out_time_us: 615,
                color: Some(CueColor::from_hot_cue(36, 0xFF, 0xA6, 0x00)?),
                comment: "Loop D 🔥".to_owned(),
                loop_fraction: Some(LoopFraction::FOUR),
                in_seek_info: Some(CueSeekInfo {
                    decoding_start_frame: 1_411_200,
                    file_offset_in_block: 987_654,
                    samples_in_block: 4_096,
                }),
                out_seek_info: Some(CueSeekInfo {
                    decoding_start_frame: 1_736_861,
                    file_offset_in_block: 1_234_567,
                    samples_in_block: 4_096,
                }),
                mpeg_info: Some(CueMpegInfo {
                    in_mpeg_frame: 1_225,
                    out_mpeg_frame: 1_508,
                    in_mpeg_abs: 512_000,
                    out_mpeg_abs: 630_000,
                }),
            },
            // Memory Active Loop (Kind == 4 -> hot_cue = 0, status = 4!)
            Cue {
                slot: CueSlot::Memory,
                is_active_loop: true,
                in_time_ms: 120_000,
                in_time_us: 250,
                out_time_ms: Some(127_384),
                out_time_us: 865,
                color: Some(CueColor::from_memory(MemoryCueColor::Orange)),
                comment: "Outro Active".to_owned(),
                loop_fraction: Some(LoopFraction::EIGHT),
                in_seek_info: None,
                out_seek_info: None,
                mpeg_info: None,
            },
            // Standard Memory Cue point
            Cue {
                slot: CueSlot::Memory,
                is_active_loop: false,
                in_time_ms: 500,
                in_time_us: 12,
                out_time_ms: None,
                out_time_us: 0,
                color: Some(CueColor::from_memory(MemoryCueColor::Pink)),
                comment: "Intro".to_owned(),
                loop_fraction: None,
                in_seek_info: None,
                out_seek_info: None,
                mpeg_info: None,
            },
        ])
    }

    fn sample_bundle() -> Result<AnalysisBundle> {
        let mut waveforms = WaveformSet {
            pwav: vec![pack_mono_bar(3, 18); 400],
            pwv2: vec![9; 100],
            pwv3: vec![pack_mono_bar(6, 29); 150],
            pwv4: vec![[120, -118, 64, 50, 40, 30]; 1_200],
            pwv5: vec![pack_pwv5(7, 4, 2, 27); 150],
            pwv6: vec![[40, 55, 60]; 1_200],
            pwv7: vec![[90, 100, 110]; 150],
            pwvc: [95, 115, 180],
        };
        waveforms.pwv4[0] = [127, -128, 0, 127, 64, 1];

        Ok(AnalysisBundle {
            track_id: TrackId::from_u64(42),
            audio_hash: None,
            audio_path: "?/Track_Café_130.flac".to_owned(),
            total_samples: 44_100,
            sample_rate_hz: 44_100,
            beat_grid: Some(sample_beat_grid()?),
            key: None,
            loudness: None,
            waveforms,
            cues: sample_cues()?,
            seek_table: Some(SeekTable::Flac(vec![FlacSeekPoint {
                sample_number: 0,
                stream_offset: 4_096,
                frame_samples: 4_096,
            }])),
            song_structure: Some(SongStructure {
                mood: PhraseMood::High,
                end_beat: 64,
                bank: 0x0101,
                phrases: vec![
                    PhraseEntry {
                        index: 1,
                        beat: 1,
                        kind: 1,
                        k1: 1,
                        k2: 0,
                        k3: 0,
                        b_flag: 0,
                        fill_in_flag: 0,
                        fill_in_beat: 0,
                    },
                    PhraseEntry {
                        index: 2,
                        beat: 33,
                        kind: 5,
                        k1: 0,
                        k2: 1,
                        k3: 1,
                        b_flag: 1,
                        fill_in_flag: 1,
                        fill_in_beat: 61,
                    },
                ],
            }),
            vocal_presence: Some(VocalPresence {
                hop_samples: 1_024,
                sample_rate_hz: 22_050,
                levels: vec![0, 1, 2, 3, 4, 2, 0],
            }),
            mir_features: None,
            phrases: Vec::new(),
        })
    }

    #[test]
    fn full_triplet_roundtrip_and_unknown_tag_passthrough() -> TestResult {
        let bundle = sample_bundle()?;

        let mut dat = AnlzFile::build_dat(&bundle)?;
        dat.sections.push(AnlzSection::Unknown(UnknownSection {
            tag: *b"PKEY",
            len_header: 16,
            payload: vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04],
        }));
        let ext = AnlzFile::build_ext(&bundle, false)?;
        let three_band = AnlzFile::build_ex2(&bundle)?;

        let dat_bytes = dat.to_bytes()?;
        let ext_bytes = ext.to_bytes()?;
        let three_band_bytes = three_band.to_bytes()?;

        let dat_parsed = AnlzFile::parse(&dat_bytes)?;
        let ext_parsed = AnlzFile::parse(&ext_bytes)?;
        let three_band_parsed = AnlzFile::parse(&three_band_bytes)?;

        assert_eq!(dat_parsed, dat);
        assert_eq!(ext_parsed, ext);
        assert_eq!(three_band_parsed, three_band);
        assert_eq!(dat_parsed.to_bytes()?, dat_bytes);
        assert_eq!(ext_parsed.to_bytes()?, ext_bytes);
        assert_eq!(three_band_parsed.to_bytes()?, three_band_bytes);

        let dat_hot: Vec<&PcobSection> = dat_parsed
            .pcobs()
            .filter(|p| p.list_type == CueListType::Hot)
            .collect();
        assert_eq!(dat_hot.len(), 1);
        assert_eq!(dat_hot[0].entries.len(), 1);
        assert_eq!(dat_hot[0].entries[0].hot_cue, 1);

        let ext_hot: Vec<&PcobSection> = ext_parsed
            .pcobs()
            .filter(|p| p.list_type == CueListType::Hot)
            .collect();
        assert_eq!(ext_hot.len(), 1);
        assert_eq!(ext_hot[0].entries.len(), 1);
        assert_eq!(ext_hot[0].entries[0].hot_cue, 4);

        let dat_mem: Vec<&PcobSection> = dat_parsed
            .pcobs()
            .filter(|p| p.list_type == CueListType::Memory)
            .collect();
        assert_eq!(dat_mem[0].entries.len(), 2);
        assert_eq!(dat_mem[0].entries[0].status, 0);
        assert_eq!(dat_mem[0].entries[0].order_prev, PCPT_ORDER_NONE);
        assert_eq!(dat_mem[0].entries[0].order_next, 1);
        assert_eq!(dat_mem[0].entries[1].status, 4);
        assert_eq!(dat_mem[0].entries[1].order_prev, 0);
        assert_eq!(dat_mem[0].entries[1].order_next, PCPT_ORDER_NONE);

        let triplet = extract_triplet(&dat_parsed, Some(&ext_parsed), Some(&three_band_parsed))?;
        assert_eq!(triplet.audio_path.as_deref(), Some("?/Track_Café_130.flac"));
        assert_eq!(triplet.beat_grid, bundle.beat_grid);
        assert_eq!(triplet.waveforms, bundle.waveforms);
        assert_eq!(triplet.song_structure, bundle.song_structure);
        assert_eq!(triplet.vocal_presence, bundle.vocal_presence);
        assert_eq!(triplet.cues.len(), 4);
        assert!(
            triplet.cues.iter().any(|c| c.slot == CueSlot::Memory
                && c.is_active_loop
                && c.comment == "Outro Active")
        );
        assert!(
            triplet
                .cues
                .iter()
                .any(|c| c.slot == CueSlot::Hot(3) && c.comment == "Loop D 🔥")
        );
        Ok(())
    }

    #[test]
    fn fast_usb_patcher_injects_cues_scrambles_pssi_and_preserves_waveforms_verbatim() -> TestResult
    {
        let mut bundle = AnalysisBundle {
            track_id: TrackId::from_u64(7),
            audio_hash: None,
            audio_path: "?/local.mp3".to_owned(),
            total_samples: 44_100,
            sample_rate_hz: 44_100,
            beat_grid: Some(sample_beat_grid()?),
            key: None,
            loudness: None,
            waveforms: WaveformSet {
                pwav: vec![pack_mono_bar(2, 14); 400],
                pwv2: vec![7; 100],
                pwv3: (0..150_u8).collect(),
                pwv4: vec![[50, -60, 20, 10, 20, 30]; 1_200],
                pwv5: (0..150_u8).map(|i| pack_pwv5(i, 3, 5, 19)).collect(),
                pwv6: vec![[10, 20, 30]; 1_200],
                pwv7: vec![[40, 50, 60]; 150],
                pwvc: [100, 120, 140],
            },
            cues: Vec::new(), // Local ANLZ starts with empty cues!
            seek_table: None,
            song_structure: Some(SongStructure {
                mood: PhraseMood::Mid,
                end_beat: 32,
                bank: 0x0001,
                phrases: vec![PhraseEntry {
                    index: 1,
                    beat: 1,
                    kind: 1,
                    k1: 0,
                    k2: 0,
                    k3: 0,
                    b_flag: 0,
                    fill_in_flag: 0,
                    fill_in_beat: 0,
                }],
            }),
            vocal_presence: None,
            mir_features: None,
            phrases: Vec::new(),
        };

        let local_dat = AnlzFile::build_dat(&bundle)?.to_bytes()?;
        let local_ext = AnlzFile::build_ext(&bundle, false)?.to_bytes()?;
        let local_three_band = AnlzFile::build_ex2(&bundle)?.to_bytes()?;

        let cues = sample_cues()?;
        let usb_path = "/Contents/Artist/Album/Track.mp3";

        let usb_dat =
            patch_anlz_for_usb_export(&local_dat, AnlzFileKind::Dat, Some(usb_path), &cues)?;
        let usb_ext =
            patch_anlz_for_usb_export(&local_ext, AnlzFileKind::Ext, Some(usb_path), &cues)?;
        let usb_three_band =
            patch_anlz_for_usb_export(&local_three_band, AnlzFileKind::Ex2, Some(usb_path), &cues)?;

        // Re-running patcher on already-scrambled USB EXT must be idempotent!
        let usb_ext_again =
            patch_anlz_for_usb_export(&usb_ext, AnlzFileKind::Ext, Some(usb_path), &cues)?;
        assert_eq!(usb_ext_again, usb_ext);

        let parsed_dat = AnlzFile::parse(&usb_dat)?;
        let parsed_ext = AnlzFile::parse(&usb_ext)?;
        let parsed_three_band = AnlzFile::parse(&usb_three_band)?;

        assert_eq!(parsed_dat.ppth().map(|p| p.path.as_str()), Some(usb_path));
        assert_eq!(parsed_ext.ppth().map(|p| p.path.as_str()), Some(usb_path));
        assert_eq!(
            parsed_three_band.ppth().map(|p| p.path.as_str()),
            Some(usb_path)
        );

        // Verify PSSI is now USB-scrambled on wire and decodes back cleanly
        let pssi = parsed_ext.pssi().ok_or("missing PSSI")?;
        assert!(pssi.scrambled);
        assert_eq!(pssi.mood, PhraseMood::Mid);
        assert_eq!(pssi.end_beat, 32);

        // Verify waveforms survived verbatim & cues were injected properly
        bundle.cues = cues;
        let triplet = extract_triplet(&parsed_dat, Some(&parsed_ext), Some(&parsed_three_band))?;
        assert_eq!(triplet.waveforms, bundle.waveforms);
        assert_eq!(triplet.cues.len(), 4);
        assert!(
            triplet
                .cues
                .iter()
                .any(|c| c.slot == CueSlot::Memory && c.is_active_loop)
        );
        Ok(())
    }

    #[test]
    fn pqt2_checksum_mismatch_is_rejected() -> TestResult {
        let grid = sample_beat_grid()?;
        let standard = PqtzSection::from_beat_grid(&grid);
        let mut extended = Pqt2Section::from_beat_grid(&grid)?;
        assert!(extended.verify_against_pqtz(&standard).is_ok());

        extended.pqtz_checksum = extended.pqtz_checksum.wrapping_add(1);
        let err = extended
            .verify_against_pqtz(&standard)
            .err()
            .ok_or("expected checksum error")?;
        assert!(matches!(
            err,
            FormatError::ChecksumMismatch {
                context: "PQT2",
                ..
            }
        ));
        Ok(())
    }
}
