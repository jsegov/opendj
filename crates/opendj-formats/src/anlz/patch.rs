//! Fast in-RAM ANLZ USB-export (`patch_anlz_for_usb_export`) and MIR/beatgrid
//! (`patch_anlz_mir_sections`) patchers.
//!
//! Operates directly on existing `.DAT`/`.EXT`/`.2EX` `PMAI` byte buffers in a single linear pass,
//! copying all untouched waveform, cue, seek-table, and unknown forward-compatibility sections
//! byte-for-byte without decoding or re-encoding waveforms.

use opendj_core::{BeatGrid, Cue, SongStructure, VocalPresence};

use super::PMAI_TAG;
use super::cues::{
    CueListType, Pco2Section, PcobSection, cues_to_dat_pcob, cues_to_ext_pco2, cues_to_ext_pcob,
};
use super::sections::{
    PSSI_SCRAMBLE_OFFSET, PpthSection, Pqt2Section, PqtzSection, PssiSection, PvdiSection,
    is_pssi_unscrambled_payload, xor_pssi_payload,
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

/// Optional beatgrid, song-structure, and vocal-presence section replacements for
/// [`patch_anlz_mir_sections`].
///
/// Any field set to `None` leaves the corresponding existing section in the `PMAI` container
/// completely untouched byte-for-byte.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AnlzMirPatch<'a> {
    /// Replacement beatgrid (`PQTZ` in `.DAT`, `PQT2` in `.EXT`).
    pub beat_grid: Option<&'a BeatGrid>,
    /// Replacement song structure (`PSSI` in `.EXT`).
    pub song_structure: Option<&'a SongStructure>,
    /// Whether to XOR-scramble a patched `PSSI` section (`false` for local cache, `true` for USB).
    pub scramble_pssi: bool,
    /// Replacement per-frame vocal presence (`PVDI` in `.2EX`).
    pub vocal_presence: Option<&'a VocalPresence>,
}

/// Fast in-RAM helper that safely patches `PQTZ` (`.DAT`), `PQT2`/`PSSI` (`.EXT`), and/or `PVDI`
/// (`.2EX`) inside an existing `PMAI` ANLZ byte buffer while preserving all existing waveforms,
/// cues (`PCOB`/`PCO2`), seek tables (`PVBR`/`PVB2`), `PPTH`, and unknown sections byte-for-byte.
///
/// When a targeted section is requested in `patch` and does not yet exist in `bytes`, the new
/// section is appended cleanly before updating `PMAI.len_file`.
///
/// # Errors
/// Returns [`FormatError`] if `bytes` is not a valid `PMAI` container, any section header is
/// malformed, or any provided `beat_grid` / `vocal_presence` fails domain validation.
pub fn patch_anlz_mir_sections(
    bytes: &[u8],
    kind: AnlzFileKind,
    patch: &AnlzMirPatch<'_>,
) -> Result<Vec<u8>> {
    let (len_header, len_file) = validate_pmai_header(bytes)?;
    let prepared = PreparedMirSections::build(kind, patch)?;

    let mut out = Vec::with_capacity(bytes.len().saturating_add(512));
    out.extend_from_slice(&bytes[..len_header]);

    let mut seen_std_grid = false;
    let mut seen_ext_grid = false;
    let mut seen_pssi = false;
    let mut seen_pvdi = false;

    let mut offset = len_header;
    while offset < len_file {
        let (sec_tag, _sec_hdr, sec_end) = read_section_bounds(bytes, offset, len_file)?;
        let sec = &bytes[offset..sec_end];
        match sec_tag {
            PqtzSection::TAG if prepared.pqtz.is_some() => {
                if let Some(ref pqtz) = prepared.pqtz {
                    pqtz.write_to(&mut out)?;
                }
                seen_std_grid = true;
            }
            Pqt2Section::TAG if prepared.pqt2.is_some() => {
                if let Some(ref pqt2) = prepared.pqt2 {
                    pqt2.write_to(&mut out)?;
                }
                seen_ext_grid = true;
            }
            PssiSection::TAG if prepared.pssi.is_some() => {
                if let Some(ref pssi) = prepared.pssi {
                    pssi.write_to(&mut out)?;
                }
                seen_pssi = true;
            }
            PvdiSection::TAG if prepared.pvdi.is_some() => {
                if let Some(ref pvdi) = prepared.pvdi {
                    pvdi.write_to(&mut out)?;
                }
                seen_pvdi = true;
            }
            _ => {
                out.extend_from_slice(sec);
            }
        }
        offset = sec_end;
    }

    if !seen_std_grid && let Some(ref pqtz) = prepared.pqtz {
        pqtz.write_to(&mut out)?;
    }
    if !seen_ext_grid && let Some(ref pqt2) = prepared.pqt2 {
        pqt2.write_to(&mut out)?;
    }
    if !seen_pssi && let Some(ref pssi) = prepared.pssi {
        pssi.write_to(&mut out)?;
    }
    if !seen_pvdi && let Some(ref pvdi) = prepared.pvdi {
        pvdi.write_to(&mut out)?;
    }

    let final_len = checked_u32_len(out.len(), "PMAI")?;
    out[8..12].copy_from_slice(&final_len.to_be_bytes());
    Ok(out)
}

struct PreparedMirSections {
    pqtz: Option<PqtzSection>,
    pqt2: Option<Pqt2Section>,
    pssi: Option<PssiSection>,
    pvdi: Option<PvdiSection>,
}

impl PreparedMirSections {
    fn build(kind: AnlzFileKind, patch: &AnlzMirPatch<'_>) -> Result<Self> {
        let mut out = Self {
            pqtz: None,
            pqt2: None,
            pssi: None,
            pvdi: None,
        };
        match kind {
            AnlzFileKind::Dat => {
                if let Some(grid) = patch.beat_grid {
                    grid.validate()?;
                    out.pqtz = Some(PqtzSection::from_beat_grid(grid));
                }
            }
            AnlzFileKind::Ext => {
                if let Some(grid) = patch.beat_grid {
                    grid.validate()?;
                    out.pqt2 = Some(Pqt2Section::from_beat_grid(grid)?);
                }
                if let Some(structure) = patch.song_structure {
                    out.pssi = Some(PssiSection::from_song_structure(
                        structure,
                        patch.scramble_pssi,
                    ));
                }
            }
            AnlzFileKind::Ex2 => {
                if let Some(vocal) = patch.vocal_presence {
                    out.pvdi = Some(PvdiSection::from_vocal_presence(vocal)?);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use opendj_core::{
        AnalysisBundle, BeatAnalysisMode, BeatEntry, BeatGrid, Cue, CueColor, CueSlot,
        PWAV_COLUMNS, PWV2_COLUMNS, PWV4_COLUMNS, PWV6_COLUMNS, PhraseEntry, PhraseMood,
        SongStructure, TrackId, VocalPresence, WaveformSet,
    };

    use super::*;
    use crate::anlz::{AnlzFile, AnlzSection, UnknownSection, extract_triplet};

    type TestResult = std::result::Result<(), Box<dyn Error>>;

    fn sample_bundle() -> Result<AnalysisBundle> {
        let grid = BeatGrid::new(
            BeatAnalysisMode::Normal,
            vec![
                BeatEntry::new(1, 12_800, 100, 125)?,
                BeatEntry::new(2, 12_800, 568, 875)?,
                BeatEntry::new(3, 12_800, 1_037, 625)?,
                BeatEntry::new(4, 12_800, 1_506, 375)?,
            ],
        )?;
        let cue = Cue {
            slot: CueSlot::hot(0)?,
            is_active_loop: false,
            in_time_ms: 1_037,
            in_time_us: 625,
            out_time_ms: None,
            out_time_us: 0,
            color: Some(CueColor::from_hot_cue(22, 0x28, 0xE2, 0x14)?),
            comment: "Drop".to_owned(),
            loop_fraction: None,
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        };
        let waveforms = WaveformSet {
            pwav: vec![0x7A; PWAV_COLUMNS],
            pwv2: vec![0x0C; PWV2_COLUMNS],
            pwv3: vec![0x55; 120],
            pwv4: vec![[10, -10, 5, 20, 30, 40]; PWV4_COLUMNS],
            pwv5: vec![0x9240; 120],
            pwv6: vec![[30, 60, 90]; PWV6_COLUMNS],
            pwv7: vec![[40, 50, 60]; 120],
            pwvc: [110, 120, 130],
        };
        Ok(AnalysisBundle {
            track_id: TrackId::new(),
            audio_hash: None,
            audio_path: "?/club_track.flac".to_owned(),
            total_samples: 44_100 * 10,
            sample_rate_hz: 44_100,
            beat_grid: Some(grid),
            key: None,
            loudness: None,
            waveforms,
            cues: vec![cue],
            seek_table: None,
            song_structure: None,
            vocal_presence: None,
            mir_features: None,
            phrases: Vec::new(),
        })
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn patch_mir_sections_updates_beatgrid_pssi_and_pvdi_preserving_waveforms_cues_and_unknown()
    -> TestResult {
        let bundle = sample_bundle()?;
        let mut dat = AnlzFile::build_dat(&bundle)?;
        let mut ext = AnlzFile::build_ext(&bundle, false)?;
        let mut bands3 = AnlzFile::build_ex2(&bundle)?;

        // Inject opaque unknown forward-compat sections to verify byte-for-byte preservation.
        let unknown = AnlzSection::Unknown(UnknownSection {
            tag: *b"PXYZ",
            len_header: 16,
            payload: vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04],
        });
        dat.sections.push(unknown.clone());
        ext.sections.push(unknown.clone());
        bands3.sections.push(unknown.clone());

        let dat_bytes = dat.to_bytes()?;
        let ext_bytes = ext.to_bytes()?;
        let bands3_bytes = bands3.to_bytes()?;

        // No-op patch preserves buffers byte-for-byte.
        let noop = AnlzMirPatch::default();
        assert_eq!(
            patch_anlz_mir_sections(&dat_bytes, AnlzFileKind::Dat, &noop)?,
            dat_bytes
        );
        assert_eq!(
            patch_anlz_mir_sections(&ext_bytes, AnlzFileKind::Ext, &noop)?,
            ext_bytes
        );
        assert_eq!(
            patch_anlz_mir_sections(&bands3_bytes, AnlzFileKind::Ex2, &noop)?,
            bands3_bytes
        );

        // Rotate Bar 1 to beat index 2, add PSSI & PVDI.
        let reanchored_grid = BeatGrid {
            mode: BeatAnalysisMode::Normal,
            beat_adjust_offset: 0,
            beat_num_offset: 2,
            entries: vec![
                BeatEntry::new(3, 12_800, 100, 125)?,
                BeatEntry::new(4, 12_800, 568, 875)?,
                BeatEntry::new(1, 12_800, 1_037, 625)?,
                BeatEntry::new(2, 12_800, 1_506, 375)?,
            ],
        };
        let structure = SongStructure {
            mood: PhraseMood::High,
            end_beat: 4,
            bank: 0x0100,
            phrases: vec![
                PhraseEntry {
                    index: 1,
                    beat: 1,
                    kind: 1,
                    ..PhraseEntry::default()
                },
                PhraseEntry {
                    index: 2,
                    beat: 3,
                    kind: 5,
                    ..PhraseEntry::default()
                },
            ],
        };
        let vocal = VocalPresence {
            hop_samples: 1_024,
            sample_rate_hz: 22_050,
            levels: vec![0, 1, 2, 3, 4, 3, 2, 0],
        };

        let patch = AnlzMirPatch {
            beat_grid: Some(&reanchored_grid),
            song_structure: Some(&structure),
            scramble_pssi: false,
            vocal_presence: Some(&vocal),
        };

        let patched_dat = patch_anlz_mir_sections(&dat_bytes, AnlzFileKind::Dat, &patch)?;
        let patched_ext = patch_anlz_mir_sections(&ext_bytes, AnlzFileKind::Ext, &patch)?;
        let patched_bands3 = patch_anlz_mir_sections(&bands3_bytes, AnlzFileKind::Ex2, &patch)?;

        let p_dat = AnlzFile::parse(&patched_dat)?;
        let p_ext = AnlzFile::parse(&patched_ext)?;
        let p_bands3 = AnlzFile::parse(&patched_bands3)?;

        let triplet = extract_triplet(&p_dat, Some(&p_ext), Some(&p_bands3))?;
        assert_eq!(triplet.beat_grid.as_ref(), Some(&reanchored_grid));
        assert_eq!(triplet.song_structure.as_ref(), Some(&structure));
        assert_eq!(triplet.vocal_presence.as_ref(), Some(&vocal));
        assert_eq!(triplet.waveforms, bundle.waveforms);
        assert_eq!(triplet.cues, bundle.cues);
        assert!(p_dat.sections.contains(&unknown));
        assert!(p_ext.sections.contains(&unknown));
        assert!(p_bands3.sections.contains(&unknown));

        // Replacing an already-existing PSSI + PVDI overwrites in place (no duplicate sections).
        let vocal2 = VocalPresence {
            hop_samples: 1_024,
            sample_rate_hz: 22_050,
            levels: vec![4, 4, 0, 0],
        };
        let structure2 = SongStructure {
            mood: PhraseMood::High,
            end_beat: 4,
            bank: 0x0100,
            phrases: vec![PhraseEntry {
                index: 1,
                beat: 1,
                kind: 5,
                ..PhraseEntry::default()
            }],
        };
        let patch2 = AnlzMirPatch {
            beat_grid: None,
            song_structure: Some(&structure2),
            scramble_pssi: true,
            vocal_presence: Some(&vocal2),
        };
        let patched_ext2 = patch_anlz_mir_sections(&patched_ext, AnlzFileKind::Ext, &patch2)?;
        let patched_bands3_2 =
            patch_anlz_mir_sections(&patched_bands3, AnlzFileKind::Ex2, &patch2)?;

        let p_ext2 = AnlzFile::parse(&patched_ext2)?;
        let p_bands3_2 = AnlzFile::parse(&patched_bands3_2)?;
        assert_eq!(
            p_ext2
                .sections
                .iter()
                .filter(|s| s.tag() == PssiSection::TAG)
                .count(),
            1
        );
        assert!(p_ext2.pssi().is_some_and(|p| p.scrambled));
        assert_eq!(
            p_ext2.pssi().map(PssiSection::to_song_structure),
            Some(structure2)
        );
        assert_eq!(
            p_bands3_2
                .sections
                .iter()
                .filter(|s| s.tag() == PvdiSection::TAG)
                .count(),
            1
        );
        assert_eq!(
            p_bands3_2.pvdi().map(PvdiSection::to_vocal_presence),
            Some(vocal2)
        );
        Ok(())
    }
}
