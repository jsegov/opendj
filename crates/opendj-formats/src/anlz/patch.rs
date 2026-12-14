//! Fast in-RAM ANLZ USB-export patcher (`patch_anlz_for_usb_export`).
//!
//! Injects fresh `PCOB`/`PCO2` cues, optionally rewrites `PPTH`, and XOR-scrambles `PSSI` in-place
//! directly on an existing `.DAT`/`.EXT`/`.2EX` byte buffer while copying all waveform, beatgrid,
//! seek-table, and unknown sections byte-for-byte without decoding or re-encoding waveforms.

use opendj_core::Cue;

use super::PMAI_TAG;
use super::cues::{
    CueListType, Pco2Section, PcobSection, cues_to_dat_pcob, cues_to_ext_pco2, cues_to_ext_pcob,
};
use super::sections::{
    PSSI_SCRAMBLE_OFFSET, PpthSection, PssiSection, is_pssi_unscrambled_payload, xor_pssi_payload,
};
use super::wire::{SECTION_PREFIX_LEN, checked_u32_len, read_fourcc, read_u16_be, read_u32_be};
use crate::{FormatError, Result};

/// Target ANLZ file extension determining how cue sections are patched during USB export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnlzFileKind {
    /// `ANLZ0000.DAT`: patches `PPTH` and `PCOB` (Hot Cues A–C & Memory Cues).
    Dat,
    /// `ANLZ0000.EXT`: patches `PPTH`, `PCOB` (Hot Cues D–P & Memory Cues), `PCO2` (Hot Cues A–P &
    /// Memory Cues), and XOR-scrambles `PSSI` for USB hardware.
    Ext,
    /// `ANLZ0000.2EX`: patches `PPTH` only; preserves `PWV6`/`PWV7`/`PWVC`/`PVDI` untouched.
    Ex2,
}

/// Fast in-RAM helper that prepares an existing local `.DAT`, `.EXT`, or `.2EX` buffer for USB
/// export without decoding or re-encoding waveforms.
///
/// Operations performed in a single linear pass over raw section frames:
/// - Copies all waveform (`PWAV`–`PWV7`, `PWVC`), beatgrid (`PQTZ`, `PQT2`), seek (`PVBR`, `PVB2`),
///   vocal (`PVDI`), and unknown forward-compat sections verbatim via `memcpy`.
/// - Replaces `PPTH` when `usb_audio_path` is `Some(...)` (e.g. `"/Contents/Artist/Album/Track.mp3"`).
/// - Replaces `PCOB` (and `PCO2` for [`AnlzFileKind::Ext`]) with fresh sections encoded from `cues`
///   (appending missing cue sections if `cues` is non-empty).
/// - XOR-scrambles `PSSI` payloads in-place using `"Kanzen-niRikaishita"` (idempotent if already
///   USB-scrambled).
/// - Patches `PMAI.len_file` to the exact resulting byte length.
///
/// # Errors
/// Returns [`FormatError`] if `bytes` is not a valid `PMAI` container, any section header is
/// malformed, `PSSI` fails validation, or any cue in `cues` violates domain invariants.
pub fn patch_anlz_for_usb_export(
    bytes: &[u8],
    kind: AnlzFileKind,
    usb_audio_path: Option<&str>,
    cues: &[Cue],
) -> Result<Vec<u8>> {
    let (len_header, len_file) = validate_pmai_header(bytes)?;
    let prepared = PreparedCueSections::build(kind, cues)?;

    let mut out = Vec::with_capacity(bytes.len().saturating_add(512));
    out.extend_from_slice(&bytes[..len_header]);

    let mut state = PatchState {
        kind,
        usb_audio_path,
        prepared: &prepared,
        seen_mask: 0,
    };
    let mut offset = len_header;
    while offset < len_file {
        let (sec_tag, sec_hdr, sec_end) = read_section_bounds(bytes, offset, len_file)?;
        let sec = &bytes[offset..sec_end];
        state.emit_section(sec_tag, sec_hdr, sec, &mut out)?;
        offset = sec_end;
    }

    if !cues.is_empty() {
        state.append_missing(&mut out)?;
    }

    let final_len = checked_u32_len(out.len(), "PMAI")?;
    out[8..12].copy_from_slice(&final_len.to_be_bytes());
    Ok(out)
}

const SEEN_LEGACY_HOT: u8 = 1 << 0;
const SEEN_LEGACY_MEM: u8 = 1 << 1;
const SEEN_EXT_HOT: u8 = 1 << 2;
const SEEN_EXT_MEM: u8 = 1 << 3;

struct PatchState<'a> {
    kind: AnlzFileKind,
    usb_audio_path: Option<&'a str>,
    prepared: &'a PreparedCueSections,
    seen_mask: u8,
}

impl PatchState<'_> {
    fn emit_section(
        &mut self,
        sec_tag: [u8; 4],
        sec_hdr: usize,
        sec: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<()> {
        match sec_tag {
            PpthSection::TAG if self.usb_audio_path.is_some() => {
                if let Some(path) = self.usb_audio_path {
                    PpthSection::new(path).write_to(out)?;
                }
            }
            PcobSection::TAG if matches!(self.kind, AnlzFileKind::Dat | AnlzFileKind::Ext) => {
                let list_type = CueListType::from_u32(read_u32_be(sec, 12, "PCOB")?, "PCOB")?;
                match list_type {
                    CueListType::Hot => {
                        if let Some(ref sec_hot) = self.prepared.legacy_hot {
                            sec_hot.write_to(out)?;
                        }
                        self.seen_mask |= SEEN_LEGACY_HOT;
                    }
                    CueListType::Memory => {
                        if let Some(ref sec_mem) = self.prepared.legacy_mem {
                            sec_mem.write_to(out)?;
                        }
                        self.seen_mask |= SEEN_LEGACY_MEM;
                    }
                }
            }
            Pco2Section::TAG if self.kind == AnlzFileKind::Ext => {
                let list_type = CueListType::from_u32(read_u32_be(sec, 12, "PCO2")?, "PCO2")?;
                match list_type {
                    CueListType::Hot => {
                        if let Some(ref sec_hot) = self.prepared.ext_hot {
                            sec_hot.write_to(out)?;
                        }
                        self.seen_mask |= SEEN_EXT_HOT;
                    }
                    CueListType::Memory => {
                        if let Some(ref sec_mem) = self.prepared.ext_mem {
                            sec_mem.write_to(out)?;
                        }
                        self.seen_mask |= SEEN_EXT_MEM;
                    }
                }
            }
            PssiSection::TAG => {
                patch_pssi_section_in_place(sec, sec_hdr, out)?;
            }
            _ => {
                out.extend_from_slice(sec);
            }
        }
        Ok(())
    }

    fn append_missing(&self, out: &mut Vec<u8>) -> Result<()> {
        if self.seen_mask & SEEN_LEGACY_HOT == 0
            && let Some(ref sec_hot) = self.prepared.legacy_hot
        {
            sec_hot.write_to(out)?;
        }
        if self.seen_mask & SEEN_LEGACY_MEM == 0
            && let Some(ref sec_mem) = self.prepared.legacy_mem
        {
            sec_mem.write_to(out)?;
        }
        if self.seen_mask & SEEN_EXT_HOT == 0
            && let Some(ref sec_hot) = self.prepared.ext_hot
        {
            sec_hot.write_to(out)?;
        }
        if self.seen_mask & SEEN_EXT_MEM == 0
            && let Some(ref sec_mem) = self.prepared.ext_mem
        {
            sec_mem.write_to(out)?;
        }
        Ok(())
    }
}

struct PreparedCueSections {
    legacy_hot: Option<PcobSection>,
    legacy_mem: Option<PcobSection>,
    ext_hot: Option<Pco2Section>,
    ext_mem: Option<Pco2Section>,
}

impl PreparedCueSections {
    fn build(kind: AnlzFileKind, cues: &[Cue]) -> Result<Self> {
        match kind {
            AnlzFileKind::Dat => {
                let (legacy_hot, legacy_mem) = cues_to_dat_pcob(cues)?;
                Ok(Self {
                    legacy_hot: Some(legacy_hot),
                    legacy_mem: Some(legacy_mem),
                    ext_hot: None,
                    ext_mem: None,
                })
            }
            AnlzFileKind::Ext => {
                let (legacy_hot, legacy_mem) = cues_to_ext_pcob(cues)?;
                let (ext_hot, ext_mem) = cues_to_ext_pco2(cues)?;
                Ok(Self {
                    legacy_hot: Some(legacy_hot),
                    legacy_mem: Some(legacy_mem),
                    ext_hot: Some(ext_hot),
                    ext_mem: Some(ext_mem),
                })
            }
            AnlzFileKind::Ex2 => Ok(Self {
                legacy_hot: None,
                legacy_mem: None,
                ext_hot: None,
                ext_mem: None,
            }),
        }
    }
}

fn validate_pmai_header(bytes: &[u8]) -> Result<(usize, usize)> {
    let fourcc = read_fourcc(bytes, 0, "PMAI")?;
    if fourcc != PMAI_TAG {
        return Err(FormatError::InvalidMagic {
            expected: "PMAI",
            actual: fourcc,
        });
    }
    let len_header_u32 = read_u32_be(bytes, 4, "PMAI")?;
    let len_file_u32 = read_u32_be(bytes, 8, "PMAI")?;
    let len_header = usize::try_from(len_header_u32).map_err(|_| FormatError::InvalidLength {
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
    Ok((len_header, len_file))
}

fn read_section_bounds(
    bytes: &[u8],
    offset: usize,
    len_file: usize,
) -> Result<([u8; 4], usize, usize)> {
    let sec_tag = read_fourcc(bytes, offset, "ANLZ")?;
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
    Ok((sec_tag, sec_hdr, sec_end))
}

fn patch_pssi_section_in_place(sec: &[u8], sec_hdr: usize, out: &mut Vec<u8>) -> Result<()> {
    if sec_hdr != 32 || sec.len() < 32 {
        return Err(FormatError::InvalidLength {
            tag: "PSSI",
            length: checked_u32_len(sec.len(), "PSSI")?,
        });
    }
    let seed = read_u16_be(sec, 12, "PSSI")?;
    let entry_size = read_u16_be(sec, 14, "PSSI")?;
    if entry_size != PssiSection::ENTRY_SIZE {
        return Err(FormatError::InvalidField {
            context: "PSSI",
            detail: format!("expected len_entry_bytes 24, got {entry_size}"),
        });
    }
    let len_entries = read_u16_be(sec, 16, "PSSI")?;
    let expected_len =
        32_usize
            .checked_add(usize::from(len_entries) * 24)
            .ok_or(FormatError::InvalidLength {
                tag: "PSSI",
                length: u32::from(len_entries),
            })?;
    if sec.len() != expected_len {
        return Err(FormatError::InvalidLength {
            tag: "PSSI",
            length: checked_u32_len(sec.len(), "PSSI")?,
        });
    }

    let out_start = out.len();
    out.extend_from_slice(sec);
    let payload = &mut out[out_start + PSSI_SCRAMBLE_OFFSET..];
    if is_pssi_unscrambled_payload(payload) {
        xor_pssi_payload(payload, seed, len_entries);
        return Ok(());
    }

    // Already scrambled: verify header validity on a 14-byte stack probe without re-scrambling.
    let mut probe = [0_u8; 14];
    probe.copy_from_slice(&payload[..14]);
    xor_pssi_payload(&mut probe, seed, len_entries);
    if !is_pssi_unscrambled_payload(&probe) {
        return Err(FormatError::InvalidField {
            context: "PSSI",
            detail: "PSSI section is neither valid unscrambled nor valid USB-scrambled".to_owned(),
        });
    }
    Ok(())
}
