//! Conformance, edge-case, property-based (`proptest`), and real-corpus verification tests for
//! ANLZ (`.DAT` / `.EXT` / `.2EX`) and `rekordbox.xml` codecs.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use opendj_core::{
    BeatAnalysisMode, BeatEntry, BeatGrid, Cue, CueColor, CueMpegInfo, CueSeekInfo, CueSlot,
    FlacSeekPoint, LoopFraction, MemoryCueColor, MusicalKey, PVBR_ENTRY_COUNT, PWAV_COLUMNS,
    PWV2_COLUMNS, PWV4_COLUMNS, PWV6_COLUMNS, PhraseMood, PlaylistNode, TrackFileFormat, TrackId,
    TrackMetadata,
};
use opendj_formats::FormatError;
use opendj_formats::anlz::{
    AnlzFile, AnlzFileKind, AnlzSection, CUE_DEFAULT_TIME_SCALE, CueListType,
    NO_LOOP_TIME_SENTINEL, PCOB_MEMORY_COUNT_EMPTY, PCPT_ORDER_CONST, PCPT_ORDER_NONE, Pco2Section,
    PcobSection, Pcp2AddlData, Pcp2Entry, PcptEntry, PpthSection, Pqt2Section, PqtzSection,
    PssiEntry, PssiSection, Pvb2Section, PvbrSection, PvdiSection, PwavSection, Pwv2Section,
    Pwv3Section, Pwv4Section, Pwv5Section, Pwv6Section, Pwv7Section, PwvcSection, UnknownSection,
    combine_beat_grid, extract_triplet, pack_mono_bar, pack_pwv5, patch_anlz_for_usb_export,
    unpack_mono_bar, unpack_pwv5, xor_pssi_payload,
};
use opendj_formats::xml::{
    RekordboxXml, XmlPositionMark, XmlPositionMarkType, XmlProduct, XmlTempo, XmlTrack,
    decode_rekordbox_location, encode_rekordbox_location, parse_rekordbox_xml,
    parse_rekordbox_xml_bytes, write_rekordbox_xml,
};
use proptest::prelude::*;

type TestResult = Result<(), Box<dyn Error>>;

const LOCAL_USBANLZ_DIR: &str = "/Users/segov/Library/Pioneer/rekordbox/share/PIONEER/USBANLZ";
const DEVICE_LIB_BACKUP_ZIP: &str = "/Users/segov/Library/Application Support/Pioneer/rekordbox6/DeviceLibBackup/rbDevLibBa_1050402807_c155e218f5564ce6acb6a400590e071a.zip";

#[test]
fn waveform_bit_packing_roundtrips_all_valid_ranges() {
    for w in 0..=7_u8 {
        for h in 0..=31_u8 {
            let packed = pack_mono_bar(w, h);
            assert_eq!(unpack_mono_bar(packed), (w, h));
        }
    }
    for r in 0..=7_u8 {
        for g in 0..=7_u8 {
            for b in 0..=7_u8 {
                for h in [0_u8, 1, 15, 31] {
                    let word = pack_pwv5(r, g, b, h);
                    assert_eq!(word & 0x0003, 0);
                    assert_eq!(unpack_pwv5(word), (r, g, b, h));
                }
            }
        }
    }
}

#[test]
fn pqt2_supports_both_legacy_48b_and_modern_56b_headers() -> TestResult {
    let entries = vec![
        BeatEntry::new(1, 12_800, 100, 125)?,
        BeatEntry::new(2, 12_800, 568, 875)?,
        BeatEntry::new(3, 12_800, 1_037, 625)?,
        BeatEntry::new(4, 12_800, 1_506, 375)?,
    ];
    let grid = BeatGrid::new(BeatAnalysisMode::Dynamic, entries)?;
    let pqtz = PqtzSection::from_beat_grid(&grid);

    let mut pqt2_56 = Pqt2Section::from_beat_grid(&grid)?;
    pqt2_56.beat_adjust_offset = -12;
    pqt2_56.beat_num_offset = 4;
    let file_56 = AnlzFile::new(vec![AnlzSection::Pqt2(pqt2_56.clone())]);
    let bytes_56 = file_56.to_bytes()?;
    let parsed_56 = AnlzFile::parse(&bytes_56)?;
    let parsed_pqt2_56 = parsed_56.pqt2().ok_or("missing PQT2 56B")?;
    assert!(parsed_pqt2_56.has_extended_header);
    assert_eq!(parsed_pqt2_56, &pqt2_56);
    parsed_pqt2_56.verify_against_pqtz(&pqtz)?;
    let combined = combine_beat_grid(&pqtz, Some(parsed_pqt2_56))?;
    assert_eq!(combined.mode, BeatAnalysisMode::Dynamic);
    assert_eq!(combined.beat_adjust_offset, -12);
    assert_eq!(combined.beat_num_offset, 4);

    // Legacy 48-byte PQT2 header (omits beat_num_offset & reserved3)
    let mut pqt2_48 = Pqt2Section::from_beat_grid(&grid)?;
    pqt2_48.has_extended_header = false;
    let file_48 = AnlzFile::new(vec![AnlzSection::Pqt2(pqt2_48.clone())]);
    let bytes_48 = file_48.to_bytes()?;
    let parsed_48 = AnlzFile::parse(&bytes_48)?;
    let parsed_pqt2_48 = parsed_48.pqt2().ok_or("missing PQT2 48B")?;
    assert!(!parsed_pqt2_48.has_extended_header);
    assert_eq!(parsed_pqt2_48, &pqt2_48);
    assert_eq!(parsed_48.to_bytes()?, bytes_48);
    parsed_pqt2_48.verify_against_pqtz(&pqtz)?;

    // Corrupt first_beat anchor -> rejected
    let mut bad_anchor = pqt2_56.clone();
    bad_anchor.first_beat.time_ms += 1;
    assert!(matches!(
        bad_anchor.verify_against_pqtz(&pqtz),
        Err(FormatError::InvalidField {
            context: "PQT2",
            ..
        })
    ));

    // Corrupt last_beat anchor -> rejected
    let mut bad_last = pqt2_56;
    bad_last.last_beat.beat_num = 2;
    assert!(matches!(
        bad_last.verify_against_pqtz(&pqtz),
        Err(FormatError::InvalidField {
            context: "PQT2",
            ..
        })
    ));
    Ok(())
}

fn sample_pcp2_entries() -> Vec<Pcp2Entry> {
    vec![
        // 0-byte addlData (legacy comment + color_id only)
        Pcp2Entry {
            hot_cue: 0,
            cue_type: 1,
            reserved0: 0,
            time_scale: CUE_DEFAULT_TIME_SCALE,
            time_ms: 1_234,
            loop_time_ms: NO_LOOP_TIME_SENTINEL,
            color_id: 2, // Red
            microsec_flag: 1,
            in_microsec: 567,
            out_microsec: 0,
            reserved1: 0,
            loop_numerator: 0,
            loop_denominator: 0,
            reserved2: 0,
            comment: "Memory Red".to_owned(),
            addl_data: Pcp2AddlData::None,
            unknown_tail: Vec::new(),
        },
        // 4-byte addlData (ColorOnly)
        Pcp2Entry {
            hot_cue: 4, // Hot Cue D (Kind == 5)
            cue_type: 1,
            reserved0: 0,
            time_scale: CUE_DEFAULT_TIME_SCALE,
            time_ms: 45_000,
            loop_time_ms: NO_LOOP_TIME_SENTINEL,
            color_id: 0,
            microsec_flag: 1,
            in_microsec: 999,
            out_microsec: 0,
            reserved1: 0,
            loop_numerator: 0,
            loop_denominator: 0,
            reserved2: 0,
            comment: String::new(),
            addl_data: Pcp2AddlData::ColorOnly {
                color_code: 22,
                r: 0x28,
                g: 0xE2,
                b: 0x14,
            },
            unknown_tail: Vec::new(),
        },
        // 44-byte addlData (Full rekordbox 6/7 seek tuple) + forward-compat unknown tail
        Pcp2Entry {
            hot_cue: 16, // Hot Cue P (Kind == 17)
            cue_type: 2,
            reserved0: 0,
            time_scale: CUE_DEFAULT_TIME_SCALE,
            time_ms: 80_000,
            loop_time_ms: 88_000,
            color_id: 0,
            microsec_flag: 1,
            in_microsec: 111,
            out_microsec: 222,
            reserved1: 0,
            loop_numerator: 4,
            loop_denominator: 1,
            reserved2: 0,
            comment: "日本語 Cue 🎧".to_owned(),
            addl_data: Pcp2AddlData::Full {
                color_code: 36,
                r: 0xFF,
                g: 0xA6,
                b: 0x00,
                in_seek: CueSeekInfo {
                    decoding_start_frame: 0x0102_0304_0506_0708,
                    file_offset_in_block: 0x1122_3344_5566_7788,
                    samples_in_block: 0x99AA_BBCC,
                },
                out_seek: CueSeekInfo {
                    decoding_start_frame: 0x1020_3040_5060_7080,
                    file_offset_in_block: 0xAABB_CCDD_EEFF_0011,
                    samples_in_block: 0x2233_4455,
                },
            },
            unknown_tail: vec![0xCA, 0xFE, 0xBA, 0xBE],
        },
    ]
}

#[test]
fn pcp2_supports_zero_four_and_44_byte_addl_data_plus_unknown_tail() -> TestResult {
    let entries = sample_pcp2_entries();

    let section = Pco2Section {
        list_type: CueListType::Hot,
        reserved: 0,
        entries: entries.clone(),
    };
    let file = AnlzFile::new(vec![AnlzSection::Pco2(section)]);
    let bytes = file.to_bytes()?;
    let parsed = AnlzFile::parse(&bytes)?;
    let parsed_pco2 = parsed.pco2s().next().ok_or("missing PCO2")?;
    assert_eq!(parsed_pco2.entries, entries);
    assert_eq!(parsed.to_bytes()?, bytes);

    // Check cue conversion on each variant
    let cue0 = parsed_pco2.entries[0].to_cue()?;
    assert_eq!(cue0.slot, CueSlot::Memory);
    assert_eq!(cue0.in_time_us, 567);
    assert_eq!(cue0.color, Some(CueColor::from_memory(MemoryCueColor::Red)));

    let cue1 = parsed_pco2.entries[1].to_cue()?;
    assert_eq!(cue1.slot, CueSlot::Hot(3)); // D
    assert_eq!(cue1.in_seek_info, None);

    let cue2 = parsed_pco2.entries[2].to_cue()?;
    assert_eq!(cue2.slot, CueSlot::Hot(15)); // P
    assert_eq!(cue2.comment, "日本語 Cue 🎧");
    assert_eq!(cue2.loop_fraction, Some(LoopFraction::FOUR));
    assert_eq!(
        cue2.in_seek_info,
        Some(CueSeekInfo {
            decoding_start_frame: 0x0102_0304_0506_0708,
            file_offset_in_block: 0x1122_3344_5566_7788,
            samples_in_block: 0x99AA_BBCC,
        })
    );
    assert_eq!(
        cue2.out_seek_info,
        Some(CueSeekInfo {
            decoding_start_frame: 0x1020_3040_5060_7080,
            file_offset_in_block: 0xAABB_CCDD_EEFF_0011,
            samples_in_block: 0x2233_4455,
        })
    );
    Ok(())
}

#[test]
fn pssi_scrambling_is_involutive_for_all_seeds_and_counts() -> TestResult {
    for seed in [0_u16, 1, 7, 18, 19, 37, 12_345, u16::MAX] {
        for num_phrases in [0_usize, 1, 3, 19, 25] {
            let phrases: Vec<PssiEntry> = (0..num_phrases)
                .map(|i| {
                    let idx = u16::try_from(i + 1).unwrap_or(1);
                    PssiEntry {
                        index: idx,
                        beat: idx.saturating_mul(16),
                        kind: (idx % 6) + 1,
                        k1: idx % 2,
                        k2: (idx + 1) % 2,
                        b_flag: 1,
                        beat2: idx.saturating_mul(16) + 4,
                        beat3: idx.saturating_mul(16) + 8,
                        beat4: idx.saturating_mul(16) + 12,
                        k3: idx % 2,
                        fill_in_flag: usize::from(i + 1 == num_phrases).try_into().unwrap_or(0),
                        fill_in_beat: idx.saturating_mul(16) + 15,
                    }
                })
                .collect();

            let local_pssi = PssiSection {
                seed,
                mood: PhraseMood::High,
                end_beat: 512,
                bank: 0x0100,
                phrases: phrases.clone(),
                scrambled: false,
            };
            let usb_pssi = PssiSection {
                scrambled: true,
                ..local_pssi.clone()
            };

            let local_bytes =
                AnlzFile::new(vec![AnlzSection::Pssi(local_pssi.clone())]).to_bytes()?;
            let usb_bytes = AnlzFile::new(vec![AnlzSection::Pssi(usb_pssi.clone())]).to_bytes()?;
            assert_ne!(local_bytes, usb_bytes);

            let parsed_local = AnlzFile::parse(&local_bytes)?;
            let parsed_usb = AnlzFile::parse(&usb_bytes)?;
            assert_eq!(parsed_local.pssi(), Some(&local_pssi));
            assert_eq!(parsed_usb.pssi(), Some(&usb_pssi));
            assert_eq!(parsed_local.to_bytes()?, local_bytes);
            assert_eq!(parsed_usb.to_bytes()?, usb_bytes);

            // Fast patcher must turn local PSSI into byte-identical USB PSSI
            let patched = patch_anlz_for_usb_export(&local_bytes, AnlzFileKind::Ext, None, &[])?;
            assert_eq!(patched, usb_bytes);
        }
    }

    // Direct XOR involutive check
    let original = b"Direct XOR test payload across multiple 19-byte key cycles!".to_vec();
    let mut buf = original.clone();
    xor_pssi_payload(&mut buf, 13, 42);
    assert_ne!(buf, original);
    xor_pssi_payload(&mut buf, 13, 42);
    assert_eq!(buf, original);
    Ok(())
}

#[test]
fn xml_location_and_edge_cases() -> TestResult {
    // macOS / Linux path with UTF-8 + spaces
    let mac_path = "/Users/segov/Music/Café & Bass (Mix #1).flac";
    let encoded = encode_rekordbox_location(mac_path);
    assert_eq!(decode_rekordbox_location(&encoded)?, mac_path);

    // Windows drive URI
    assert_eq!(
        decode_rekordbox_location("file://localhost/D:/DJ%20Library/Track%2001.mp3")?,
        "D:/DJ Library/Track 01.mp3"
    );

    // Empty root missing <DJ_PLAYLISTS> -> error
    assert!(parse_rekordbox_xml("<OTHER/>").is_err());

    // Self-closing TRACK and empty NODEs
    let minimal = r#"<DJ_PLAYLISTS Version="1.0.0">
        <COLLECTION Entries="1">
            <TRACK TrackID="1" Name="Solo" Artist="DJ" Kind="Apple Lossless audio file" Location="file://localhost/track.m4a"/>
        </COLLECTION>
        <PLAYLISTS>
            <NODE Type="0" Name="ROOT" Count="1">
                <NODE Type="1" Name="Empty" KeyType="0" Entries="0"/>
            </NODE>
        </PLAYLISTS>
    </DJ_PLAYLISTS>"#;
    let parsed = parse_rekordbox_xml(minimal)?;
    assert_eq!(parsed.tracks.len(), 1);
    assert_eq!(
        parsed.tracks[0].metadata.file_format,
        TrackFileFormat::M4aAlac
    );
    assert_eq!(parsed.root_playlists().len(), 1);
    assert_eq!(parsed.root_playlists()[0].track_count(), 0);
    Ok(())
}

fn wrap_pmai_section(section: &[u8]) -> Vec<u8> {
    let total = u32::try_from(28 + section.len()).unwrap_or(28);
    let mut out = Vec::with_capacity(28 + section.len());
    out.extend_from_slice(b"PMAI");
    out.extend_from_slice(&28_u32.to_be_bytes());
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(&[0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
    out.extend_from_slice(section);
    out
}

#[test]
fn anlz_header_seek_and_waveform_error_paths() -> TestResult {
    assert!(matches!(
        AnlzFile::parse(b"NOPE"),
        Err(FormatError::InvalidMagic { .. })
    ));
    assert!(matches!(
        AnlzFile::parse(b"PMAI\x00\x00"),
        Err(FormatError::UnexpectedEof { .. })
    ));
    assert!(AnlzFile::parse(&[b'P', b'M', b'A', b'I', 0, 0, 0, 8, 0, 0, 0, 12]).is_err());
    assert!(AnlzFile::parse(&[b'P', b'M', b'A', b'I', 0, 0, 0, 28, 0, 0, 0, 99]).is_err());

    let bad_ppth_odd = [
        b'P', b'P', b'T', b'H', 0, 0, 0, 16, 0, 0, 0, 19, 0, 0, 0, 3, 0, b'a', 0,
    ];
    assert!(matches!(
        PpthSection::parse(&bad_ppth_odd),
        Err(FormatError::InvalidUtf16 { context: "PPTH" })
    ));
    let bad_ppth_len = [
        b'P', b'P', b'T', b'H', 0, 0, 0, 16, 0, 0, 0, 18, 0, 0, 0, 4, 0, 0,
    ];
    assert!(PpthSection::parse(&bad_ppth_len).is_err());

    assert!(PvbrSection::new(vec![0; 10]).is_err());
    assert!(
        PvbrSection {
            reserved: 0,
            entries: vec![0; 5],
        }
        .write_to(&mut Vec::new())
        .is_err()
    );
    let short_pvbr = [
        b'P', b'V', b'B', b'R', 0, 0, 0, 16, 0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 1,
    ];
    assert!(PvbrSection::parse(&short_pvbr).is_err());

    let mut pvb2_raw = Vec::new();
    Pvb2Section::new(1_000, vec![FlacSeekPoint::default()]).write_to(&mut pvb2_raw)?;
    let mut pvb2_bad_ver = pvb2_raw.clone();
    pvb2_bad_ver[13] = 1;
    assert!(Pvb2Section::parse(&pvb2_bad_ver).is_err());
    pvb2_raw[31] = 16;
    assert!(Pvb2Section::parse(&pvb2_raw).is_err());

    let mut pwv3_raw = Vec::new();
    Pwv3Section::new(vec![1, 2]).write_to(&mut pwv3_raw)?;
    pwv3_raw[15] = 2;
    assert!(Pwv3Section::parse(&pwv3_raw).is_err());

    let mut pwv4_raw = Vec::new();
    Pwv4Section::new(vec![[0; 6]]).write_to(&mut pwv4_raw)?;
    pwv4_raw[15] = 4;
    assert!(Pwv4Section::parse(&pwv4_raw).is_err());

    let mut pwv5_raw = Vec::new();
    Pwv5Section::new(vec![0]).write_to(&mut pwv5_raw)?;
    pwv5_raw[15] = 4;
    assert!(Pwv5Section::parse(&pwv5_raw).is_err());

    let mut pwv6_raw = Vec::new();
    Pwv6Section::new(vec![[1, 2, 3]]).write_to(&mut pwv6_raw)?;
    pwv6_raw[15] = 2;
    assert!(Pwv6Section::parse(&pwv6_raw).is_err());

    let mut pwv7_raw = Vec::new();
    Pwv7Section::new(vec![[1, 2, 3]]).write_to(&mut pwv7_raw)?;
    pwv7_raw[15] = 2;
    assert!(Pwv7Section::parse(&pwv7_raw).is_err());

    let bad_pwvc = [
        b'P', b'W', b'V', b'C', 0, 0, 0, 14, 0, 0, 0, 18, 0, 0, 0, 1, 0, 2,
    ];
    assert!(PwvcSection::parse(&bad_pwvc).is_err());
    Ok(())
}

#[test]
fn anlz_cue_pssi_and_pvdi_error_paths() -> TestResult {
    let bad_pvdi = PvdiSection {
        reserved: 0,
        hop_samples: 1_024,
        sample_rate_hz: 22_050,
        levels: vec![0, 5],
    };
    assert!(bad_pvdi.write_to(&mut Vec::new()).is_err());
    let mut pvdi_raw = Vec::new();
    PvdiSection {
        reserved: 0,
        hop_samples: 1_024,
        sample_rate_hz: 22_050,
        levels: vec![1, 2],
    }
    .write_to(&mut pvdi_raw)?;
    pvdi_raw[24] = 9;
    assert!(PvdiSection::parse(&pvdi_raw).is_err());

    let mut pssi_raw = Vec::new();
    PssiSection {
        seed: 0,
        mood: PhraseMood::Low,
        end_beat: 16,
        bank: 0,
        phrases: Vec::new(),
        scrambled: false,
    }
    .write_to(&mut pssi_raw)?;
    let mut pssi_corrupt = pssi_raw.clone();
    pssi_corrupt[19] = 99;
    assert!(PssiSection::parse(&pssi_corrupt).is_err());
    pssi_raw[15] = 12;
    assert!(PssiSection::parse(&pssi_raw).is_err());

    let scaled_pcpt = PcptEntry {
        hot_cue: 0,
        status: 0,
        order_const: PCPT_ORDER_CONST,
        order_prev: PCPT_ORDER_NONE,
        order_next: PCPT_ORDER_NONE,
        cue_type: 1,
        reserved: 0,
        time_scale: 150,
        time_ms: 150,
        loop_time_ms: NO_LOOP_TIME_SENTINEL,
        mpeg_info: CueMpegInfo::default(),
    };
    assert_eq!(scaled_pcpt.to_cue()?.in_time_ms, 1_000);

    let mut pcpt_raw = Vec::new();
    scaled_pcpt.write_to(&mut pcpt_raw);
    let mut pcpt_bad_slot = pcpt_raw.clone();
    pcpt_bad_slot[15] = 17;
    assert!(PcptEntry::parse(&pcpt_bad_slot).is_err());
    pcpt_raw[28] = 9;
    assert!(PcptEntry::parse(&pcpt_raw).is_err());
    assert!(CueListType::from_u32(2, "PCOB").is_err());

    let mut short_tail_pcp2 = Pcp2Entry {
        hot_cue: 1,
        cue_type: 1,
        reserved0: 0,
        time_scale: CUE_DEFAULT_TIME_SCALE,
        time_ms: 500,
        loop_time_ms: NO_LOOP_TIME_SENTINEL,
        color_id: 0,
        microsec_flag: 0,
        in_microsec: 0,
        out_microsec: 0,
        reserved1: 0,
        loop_numerator: 0,
        loop_denominator: 0,
        reserved2: 0,
        comment: String::new(),
        addl_data: Pcp2AddlData::None,
        unknown_tail: vec![0xAB, 0xCD],
    };
    let mut pcp2_buf = Vec::new();
    short_tail_pcp2.write_to(&mut pcp2_buf)?;
    let (reparsed_pcp2, consumed) = Pcp2Entry::parse_from_slice(&pcp2_buf)?;
    assert_eq!(consumed, pcp2_buf.len());
    assert_eq!(reparsed_pcp2.unknown_tail, vec![0xAB, 0xCD]);
    assert_eq!(reparsed_pcp2.to_cue()?.in_time_us, 0);
    short_tail_pcp2.in_microsec = 1_000;
    assert!(short_tail_pcp2.write_to(&mut Vec::new()).is_err());
    Ok(())
}

#[test]
fn anlz_patcher_missing_sections_and_error_paths() -> TestResult {
    let bad_unknown = UnknownSection {
        tag: *b"PTST",
        len_header: 8,
        payload: vec![1, 2, 3, 4],
    };
    assert!(bad_unknown.write_to(&mut Vec::new()).is_err());
    assert_eq!(AnlzSection::Unknown(bad_unknown).tag(), *b"PTST");

    let empty_pqtz = PqtzSection {
        flags: 0,
        entry_header: 0x0008_0000,
        beats: Vec::new(),
    };
    let one_beat = BeatGrid::new(
        BeatAnalysisMode::Normal,
        vec![BeatEntry::new(1, 12_000, 100, 50)?],
    )?;
    assert!(
        Pqt2Section::from_beat_grid(&one_beat)?
            .verify_against_pqtz(&empty_pqtz)
            .is_err()
    );

    let bare_ppth = {
        let mut s = Vec::new();
        PpthSection::new("?/bare.mp3").write_to(&mut s)?;
        wrap_pmai_section(&s)
    };
    let cues = sample_usb_patch_cues()?;
    let patched_dat = patch_anlz_for_usb_export(&bare_ppth, AnlzFileKind::Dat, None, &cues)?;
    let patched_ext = patch_anlz_for_usb_export(&bare_ppth, AnlzFileKind::Ext, None, &cues)?;
    assert_eq!(AnlzFile::parse(&patched_dat)?.pcobs().count(), 2);
    assert_eq!(AnlzFile::parse(&patched_ext)?.pcobs().count(), 2);
    assert_eq!(AnlzFile::parse(&patched_ext)?.pco2s().count(), 2);

    // Patcher header & section validation errors
    assert!(patch_anlz_for_usb_export(b"BAD!", AnlzFileKind::Dat, None, &[]).is_err());
    assert!(
        patch_anlz_for_usb_export(
            &[b'P', b'M', b'A', b'I', 0, 0, 0, 8, 0, 0, 0, 12],
            AnlzFileKind::Dat,
            None,
            &[],
        )
        .is_err()
    );
    assert!(
        patch_anlz_for_usb_export(
            &[b'P', b'M', b'A', b'I', 0, 0, 0, 28, 0, 0, 0, 99],
            AnlzFileKind::Dat,
            None,
            &[],
        )
        .is_err()
    );
    let mut pssi_corrupt = Vec::new();
    PssiSection {
        seed: 0,
        mood: PhraseMood::Low,
        end_beat: 16,
        bank: 0,
        phrases: Vec::new(),
        scrambled: false,
    }
    .write_to(&mut pssi_corrupt)?;
    pssi_corrupt[19] = 99;
    assert!(
        patch_anlz_for_usb_export(
            &wrap_pmai_section(&pssi_corrupt),
            AnlzFileKind::Ext,
            None,
            &[]
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn xml_error_paths_formats_and_writer_cue_fallback() -> TestResult {
    let xml = r##"<DJ_PLAYLISTS Version="1.0.0">
      <COLLECTION Entries="6">
        <TRACK TrackID="1" Name="M" Artist="A" Kind="MP3 File" Rating="0" Colour="0xFF127B" Location="file://localhost/a.mp3"/>
        <TRACK TrackID="2" Name="W" Artist="A" Kind="WAV File" Rating="51" Colour="#E62828" Location="file://localhost/a.wav"/>
        <TRACK TrackID="3" Name="O" Artist="A" Kind="OGG File" Rating="102" Location="file://localhost/a.ogg"/>
        <TRACK TrackID="4" Name="C" Artist="A" Kind="AAC File" Rating="204" Location="file://localhost/a.m4a"/>
        <TRACK TrackID="5" Name="X" Artist="A" Kind="" Rating="4" Location="file://localhost/a.flac"/>
        <TRACK TrackID="6" Name="U" Artist="A" Kind="" Rating="255" Location="file://localhost/a.unknown"/>
      </COLLECTION>
      <PLAYLISTS>
        <NODE Type="0" Name="ROOT" Count="2">
          <NODE Type="0" Name="EmptyFolder" Count="0"/>
          <NODE Type="1" Name="DecodedLoc" KeyType="1" Entries="1">
            <TRACK Key="/a.wav"/>
          </NODE>
        </NODE>
      </PLAYLISTS>
    </DJ_PLAYLISTS>"##;

    let mut doc = parse_rekordbox_xml(xml)?;
    assert_eq!(doc.tracks[0].metadata.file_format, TrackFileFormat::Mp3);
    assert_eq!(doc.tracks[0].metadata.color_id, Some(1));
    assert_eq!(doc.tracks[1].metadata.file_format, TrackFileFormat::Wav);
    assert_eq!(doc.tracks[1].metadata.rating, 1);
    assert_eq!(doc.tracks[1].metadata.color_id, Some(2));
    assert_eq!(doc.tracks[2].metadata.file_format, TrackFileFormat::Ogg);
    assert_eq!(doc.tracks[2].metadata.rating, 2);
    assert_eq!(doc.tracks[3].metadata.file_format, TrackFileFormat::M4aAac);
    assert_eq!(doc.tracks[3].metadata.rating, 4);
    assert_eq!(doc.tracks[4].metadata.file_format, TrackFileFormat::Flac);
    assert_eq!(doc.tracks[4].metadata.rating, 4);
    assert_eq!(doc.tracks[5].metadata.file_format, TrackFileFormat::Mp3);
    assert_eq!(doc.tracks[5].metadata.rating, 5);

    doc.tracks[0].cues = sample_usb_patch_cues()?;
    let serialized = write_rekordbox_xml(&doc)?;
    let reparsed = parse_rekordbox_xml(&serialized)?;
    assert_eq!(reparsed.tracks[0].cues.len(), 3);

    let bad_mark_type = r#"<DJ_PLAYLISTS Version="1.0.0"><COLLECTION><TRACK TrackID="1"><POSITION_MARK Type="9" Start="0" Num="0"/></TRACK></COLLECTION></DJ_PLAYLISTS>"#;
    assert!(parse_rekordbox_xml(bad_mark_type).is_err());
    let bad_loop_bounds = r#"<DJ_PLAYLISTS Version="1.0.0"><COLLECTION><TRACK TrackID="1"><POSITION_MARK Type="4" Start="10.0" End="5.0" Num="0"/></TRACK></COLLECTION></DJ_PLAYLISTS>"#;
    assert!(parse_rekordbox_xml(bad_loop_bounds).is_err());
    let bad_node_type = r#"<DJ_PLAYLISTS Version="1.0.0"><PLAYLISTS><NODE Type="7" Name="Bad"/></PLAYLISTS></DJ_PLAYLISTS>"#;
    assert!(parse_rekordbox_xml(bad_node_type).is_err());

    let mut deep = String::from(r#"<DJ_PLAYLISTS Version="1.0.0"><PLAYLISTS>"#);
    for _ in 0..260 {
        deep.push_str(r#"<NODE Type="0" Name="D">"#);
    }
    for _ in 0..260 {
        deep.push_str("</NODE>");
    }
    deep.push_str("</PLAYLISTS></DJ_PLAYLISTS>");
    assert!(parse_rekordbox_xml(&deep).is_err());
    Ok(())
}

// ---------------------------------------------------------------------------
// Property-Based Fuzzing (`proptest`)
// ---------------------------------------------------------------------------

fn arb_pqtz_and_pqt2() -> impl Strategy<Value = (PqtzSection, Pqt2Section)> {
    proptest::collection::vec(
        (1_u16..=4, 6_000_u16..=20_000, 1_u32..=2_000, 0_u16..=999),
        0..=32,
    )
    .prop_map(|raw| {
        let mut time_ms: u32 = 0;
        let mut entries = Vec::with_capacity(raw.len());
        for (beat_num, bpm_x100, delta_ms, time_us) in raw {
            time_ms = time_ms.saturating_add(delta_ms);
            entries.push(BeatEntry {
                beat_num,
                bpm_x100,
                time_ms,
                time_us,
            });
        }
        let grid = BeatGrid {
            mode: BeatAnalysisMode::Normal,
            beat_adjust_offset: 0,
            beat_num_offset: 0,
            entries,
        };
        let standard = PqtzSection::from_beat_grid(&grid);
        let extended = Pqt2Section {
            has_extended_header: true,
            reserved0: 0,
            beat_analysis_type: 1,
            reserved1: 0,
            beat_adjust_offset: 0,
            reserved2: 0,
            first_beat: standard.beats.first().copied().unwrap_or_default(),
            last_beat: standard.beats.last().copied().unwrap_or_default(),
            pqtz_checksum: standard.checksum(),
            beat_num_offset: 0,
            reserved3: 0,
            time_us: grid.entries.iter().map(|e| e.time_us).collect(),
        };
        (standard, extended)
    })
}

fn arb_pssi() -> impl Strategy<Value = PssiSection> {
    (
        any::<u16>(),
        prop_oneof![
            Just(PhraseMood::High),
            Just(PhraseMood::Mid),
            Just(PhraseMood::Low),
        ],
        any::<u16>(),
        any::<u16>(),
        any::<bool>(),
        proptest::collection::vec(
            (
                any::<u16>(),
                any::<u16>(),
                any::<u16>(),
                any::<u16>(),
                any::<u16>(),
                any::<u16>(),
                any::<u16>(),
                any::<u16>(),
                any::<u16>(),
                any::<u16>(),
                any::<u16>(),
                any::<u16>(),
            ),
            0..=16,
        ),
    )
        .prop_map(|(seed, mood, end_beat, bank, scrambled, raw_entries)| {
            let phrases = raw_entries
                .into_iter()
                .map(
                    |(
                        index,
                        beat,
                        kind,
                        k1,
                        k2,
                        b_flag,
                        beat2,
                        beat3,
                        beat4,
                        k3,
                        fill_in_flag,
                        fill_in_beat,
                    )| {
                        PssiEntry {
                            index,
                            beat,
                            kind,
                            k1,
                            k2,
                            b_flag,
                            beat2,
                            beat3,
                            beat4,
                            k3,
                            fill_in_flag,
                            fill_in_beat,
                        }
                    },
                )
                .collect();
            PssiSection {
                seed,
                mood,
                end_beat,
                bank,
                phrases,
                scrambled,
            }
        })
}

fn arb_pcp2() -> impl Strategy<Value = Pcp2Entry> {
    let addl_strat = prop_oneof![
        Just(Pcp2AddlData::None),
        (0_u8..=64, any::<u8>(), any::<u8>(), any::<u8>()).prop_map(|(color_code, r, g, b)| {
            Pcp2AddlData::ColorOnly {
                color_code,
                r,
                g,
                b,
            }
        }),
        (
            0_u8..=64,
            any::<u8>(),
            any::<u8>(),
            any::<u8>(),
            any::<u64>(),
            any::<u64>(),
            any::<u32>(),
            any::<u64>(),
            any::<u64>(),
            any::<u32>(),
        )
            .prop_map(|(color_code, r, g, b, in0, in1, in2, out0, out1, out2)| {
                Pcp2AddlData::Full {
                    color_code,
                    r,
                    g,
                    b,
                    in_seek: CueSeekInfo {
                        decoding_start_frame: in0,
                        file_offset_in_block: in1,
                        samples_in_block: in2,
                    },
                    out_seek: CueSeekInfo {
                        decoding_start_frame: out0,
                        file_offset_in_block: out1,
                        samples_in_block: out2,
                    },
                }
            }),
    ];

    (
        0_u32..=16,
        prop_oneof![Just(1_u8), Just(2_u8)],
        any::<u32>(),
        any::<u32>(),
        0_u8..=8,
        0_u16..=999,
        0_u16..=999,
        any::<u16>(),
        any::<u16>(),
        "[a-zA-Z0-9 _é🎧]{0,24}",
        addl_strat,
    )
        .prop_map(
            |(
                hot_cue,
                cue_type,
                time_ms,
                loop_time_ms,
                color_id,
                in_microsec,
                out_microsec,
                loop_numerator,
                loop_denominator,
                comment,
                addl_data,
            )| Pcp2Entry {
                hot_cue,
                cue_type,
                reserved0: 0,
                time_scale: CUE_DEFAULT_TIME_SCALE,
                time_ms,
                loop_time_ms,
                color_id,
                microsec_flag: 1,
                in_microsec,
                out_microsec,
                reserved1: 0,
                loop_numerator,
                loop_denominator,
                reserved2: 0,
                comment,
                addl_data,
                unknown_tail: Vec::new(),
            },
        )
}

proptest! {
    #[test]
    fn prop_anlz_parse_and_patch_never_panic_on_arbitrary_bytes(data in proptest::collection::vec(any::<u8>(), 0..=2048)) {
        let _ = AnlzFile::parse(&data);
        let _ = patch_anlz_for_usb_export(&data, AnlzFileKind::Dat, Some("/Contents/a/b/c.mp3"), &[]);
        let _ = patch_anlz_for_usb_export(&data, AnlzFileKind::Ext, Some("/Contents/a/b/c.mp3"), &[]);
        let _ = patch_anlz_for_usb_export(&data, AnlzFileKind::Ex2, None, &[]);
    }

    #[test]
    fn prop_xml_parse_never_panics_on_arbitrary_bytes(data in proptest::collection::vec(any::<u8>(), 0..=2048)) {
        let _ = parse_rekordbox_xml_bytes(&data);
    }

    #[test]
    fn prop_anlz_container_roundtrips_all_sections_losslessly(
        path in "[a-zA-Z0-9/_.-]{1,40}",
        (pqtz, pqt2) in arb_pqtz_and_pqt2(),
        pssi in arb_pssi(),
        pcp2_entries in proptest::collection::vec(arb_pcp2(), 0..=4),
        pwv3 in proptest::collection::vec(any::<u8>(), 0..=32),
        pwv5 in proptest::collection::vec(any::<u16>(), 0..=32),
        pwv7 in proptest::collection::vec(any::<[u8; 3]>(), 0..=32),
        pwvc in any::<[u16; 3]>(),
        pvdi_levels in proptest::collection::vec(0_u8..=4, 0..=32),
        unknown_payload in proptest::collection::vec(any::<u8>(), 4..=24),
    ) {
        let pcob = PcobSection {
            list_type: CueListType::Memory,
            memory_count: PCOB_MEMORY_COUNT_EMPTY,
            entries: vec![PcptEntry {
                hot_cue: 0,
                status: 4,
                order_const: PCPT_ORDER_CONST,
                order_prev: PCPT_ORDER_NONE,
                order_next: PCPT_ORDER_NONE,
                cue_type: 2,
                reserved: 0,
                time_scale: CUE_DEFAULT_TIME_SCALE,
                time_ms: 10_000,
                loop_time_ms: 18_000,
                mpeg_info: CueMpegInfo {
                    in_mpeg_frame: 100,
                    out_mpeg_frame: 180,
                    in_mpeg_abs: 40_960,
                    out_mpeg_abs: 73_728,
                },
            }],
        };
        let pco2 = Pco2Section {
            list_type: CueListType::Hot,
            reserved: 0,
            entries: pcp2_entries,
        };
        let pvb2 = Pvb2Section::new(
            44_100,
            vec![FlacSeekPoint {
                sample_number: 0,
                stream_offset: 128,
                frame_samples: 4_096,
            }],
        );
        let file = AnlzFile::new(vec![
            AnlzSection::Ppth(PpthSection::new(path)),
            AnlzSection::Pvbr(PvbrSection::default()),
            AnlzSection::Pqtz(pqtz),
            AnlzSection::Pqt2(pqt2),
            AnlzSection::Pwav(PwavSection::new(vec![0x42; 16])),
            AnlzSection::Pwv2(Pwv2Section::new(vec![0x07; 8])),
            AnlzSection::Pwv3(Pwv3Section::new(pwv3)),
            AnlzSection::Pwv4(Pwv4Section::new(vec![[127, -128, 64, 32, 16, 8]; 4])),
            AnlzSection::Pwv5(Pwv5Section::new(pwv5)),
            AnlzSection::Pwv6(Pwv6Section::new(vec![[10, 20, 30]; 4])),
            AnlzSection::Pwv7(Pwv7Section::new(pwv7)),
            AnlzSection::Pwvc(PwvcSection::from_array(pwvc)),
            AnlzSection::Pcob(pcob),
            AnlzSection::Pco2(pco2),
            AnlzSection::Pvb2(pvb2),
            AnlzSection::Pssi(pssi),
            AnlzSection::Pvdi(PvdiSection {
                reserved: 0,
                hop_samples: 1_024,
                sample_rate_hz: 22_050,
                levels: pvdi_levels,
            }),
            AnlzSection::Unknown(UnknownSection {
                tag: *b"PXYZ",
                len_header: 16,
                payload: unknown_payload,
            }),
        ]);

        let bytes = file.to_bytes().map_err(|e| TestCaseError::fail(e.to_string()))?;
        let parsed = AnlzFile::parse(&bytes).map_err(|e| TestCaseError::fail(e.to_string()))?;
        prop_assert_eq!(&parsed, &file);
        let reencoded = parsed.to_bytes().map_err(|e| TestCaseError::fail(e.to_string()))?;
        prop_assert_eq!(reencoded, bytes);
    }

    #[test]
    fn prop_rekordbox_xml_roundtrips_tracks_cues_and_playlists(
        track_id in 1_u64..=100_000,
        title in "[a-zA-Z0-9 _-]{1,24}",
        artist in "[a-zA-Z0-9 _-]{1,24}",
        bpm_x100 in 6_000_u16..=20_000,
        rating in 0_u8..=5,
        key_idx in 0_u8..24,
        cue_slot in -1_i32..=7,
        cue_start_ms in 0_u32..=180_000,
        folder_name in "[a-zA-Z0-9 _-]{1,16}",
        playlist_name in "[a-zA-Z0-9 _-]{1,16}",
    ) {
        let key = MusicalKey::from_index(key_idx).map_err(|e| TestCaseError::fail(e.to_string()))?;
        let file_path = format!("/Users/dj/Music/{title}.flac");
        let raw_location = encode_rekordbox_location(&file_path);
        let tid = TrackId::from_u64(track_id);
        let bpm_f64 = f64::from(bpm_x100) / 100.0;

        let doc = RekordboxXml {
            version: "1.0.0".to_owned(),
            product: Some(XmlProduct {
                name: "open-dj".to_owned(),
                version: "0.1.0".to_owned(),
                company: "open-dj".to_owned(),
            }),
            tracks: vec![XmlTrack {
                metadata: TrackMetadata {
                    id: tid,
                    numeric_id: Some(track_id),
                    audio_hash: None,
                    file_path,
                    file_format: TrackFileFormat::Flac,
                    file_size_bytes: 12_345_678,
                    title: title.clone(),
                    artist: artist.clone(),
                    album: None,
                    album_artist: None,
                    remixer: None,
                    composer: None,
                    genre: Some("Techno".to_owned()),
                    label: None,
                    comment: None,
                    isrc: None,
                    track_number: None,
                    disc_number: None,
                    year: Some(2025),
                    duration_ms: 180_000,
                    sample_rate_hz: 44_100,
                    channels: 2,
                    bitrate_kbps: Some(1_000),
                    bpm_x100: Some(bpm_x100),
                    key: Some(key),
                    rating,
                    color_id: None,
                    play_count: 3,
                    date_added: Some("2025-01-01".to_owned()),
                    artwork_id: None,
                    disable_quantize: false,
                    hot_cue_auto_load: true,
                    analysis_data_path: None,
                },
                raw_location,
                tempos: vec![XmlTempo {
                    inizio_sec: 0.05,
                    bpm: bpm_f64,
                    metro_numerator: 4,
                    metro_denominator: 4,
                    battito: 1,
                }],
                beat_grid: None,
                cues: Vec::new(),
                position_marks: vec![XmlPositionMark {
                    name: "Marker".to_owned(),
                    mark_type: XmlPositionMarkType::Cue,
                    start_sec: f64::from(cue_start_ms) / 1_000.0,
                    end_sec: None,
                    num: cue_slot,
                    rgb: Some((0x28, 0xE2, 0x14)),
                }],
            }],
            playlists: vec![PlaylistNode::Folder {
                id: 0,
                name: "ROOT".to_owned(),
                children: vec![PlaylistNode::Folder {
                    id: 1,
                    name: folder_name,
                    children: vec![PlaylistNode::Playlist {
                        id: 2,
                        name: playlist_name,
                        track_ids: vec![tid],
                    }],
                }],
            }],
        };

        let xml_str = write_rekordbox_xml(&doc).map_err(|e| TestCaseError::fail(e.to_string()))?;
        let reparsed = parse_rekordbox_xml(&xml_str).map_err(|e| TestCaseError::fail(e.to_string()))?;
        prop_assert_eq!(reparsed.tracks.len(), 1);
        prop_assert_eq!(&reparsed.tracks[0].metadata, &doc.tracks[0].metadata);
        prop_assert_eq!(reparsed.tracks[0].cues.len(), 1);
        prop_assert_eq!(reparsed.tracks[0].cues[0].in_time_ms, cue_start_ms);
        prop_assert!(reparsed.tracks[0].beat_grid.is_some());
        prop_assert_eq!(&reparsed.playlists, &doc.playlists);
    }
}

// ---------------------------------------------------------------------------
// Real-Corpus Conformance Tests (STRICTLY READ-ONLY; gracefully skipped if absent)
// ---------------------------------------------------------------------------

fn collect_files_recursively(root: &Path, out: &mut Vec<PathBuf>) -> Result<(), std::io::Error> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_files_recursively(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

#[derive(Default)]
struct LocalCorpusStats {
    pqtz_ok: usize,
    pqt2_verified: usize,
    pssi_unscrambled_ok: usize,
    pvb2_ok: usize,
    pvdi_ok: usize,
    pwv4_has_negative_trough: usize,
    detailed_frame_mismatches: usize,
    roundtrip_exact_matches: usize,
    usb_patch_verified: usize,
}

fn sample_usb_patch_cues() -> Result<Vec<Cue>, Box<dyn Error>> {
    Ok(vec![
        Cue {
            slot: CueSlot::hot(0)?,
            is_active_loop: false,
            in_time_ms: 4_000,
            in_time_us: 123,
            out_time_ms: None,
            out_time_us: 0,
            color: Some(CueColor::from_hot_cue(22, 0x28, 0xE2, 0x14)?),
            comment: "Hot A".to_owned(),
            loop_fraction: None,
            in_seek_info: Some(CueSeekInfo {
                decoding_start_frame: 176_400,
                file_offset_in_block: 65_536,
                samples_in_block: 1_152,
            }),
            out_seek_info: None,
            mpeg_info: None,
        },
        Cue {
            slot: CueSlot::hot(3)?,
            is_active_loop: false,
            in_time_ms: 16_000,
            in_time_us: 456,
            out_time_ms: Some(24_000),
            out_time_us: 789,
            color: Some(CueColor::from_hot_cue(36, 0xFF, 0xA6, 0x00)?),
            comment: "Hot D Loop".to_owned(),
            loop_fraction: Some(LoopFraction::FOUR),
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        },
        Cue {
            slot: CueSlot::Memory,
            is_active_loop: true,
            in_time_ms: 60_000,
            in_time_us: 0,
            out_time_ms: Some(68_000),
            out_time_us: 0,
            color: Some(CueColor::from_memory(MemoryCueColor::Orange)),
            comment: "Active Outro".to_owned(),
            loop_fraction: Some(LoopFraction::EIGHT),
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        },
    ])
}

fn verify_local_track_dir(
    files: &[PathBuf],
    patch_cues: &[Cue],
    stats: &mut LocalCorpusStats,
) -> TestResult {
    let mut dat_parsed: Option<(AnlzFile, Vec<u8>)> = None;
    let mut ext_parsed: Option<(AnlzFile, Vec<u8>)> = None;
    let mut three_band_parsed: Option<(AnlzFile, Vec<u8>)> = None;

    for path in files {
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
        let raw = fs::read(path)?;
        if ext == "3EX" {
            assert!(matches!(
                AnlzFile::parse(&raw),
                Err(FormatError::InvalidMagic {
                    expected: "PMAI",
                    ..
                })
            ));
            continue;
        }

        let parsed = AnlzFile::parse(&raw)?;
        let reencoded = parsed.to_bytes()?;
        assert_eq!(reencoded, raw, "round-trip mismatch for {}", path.display());
        stats.roundtrip_exact_matches += 1;

        match ext {
            "DAT" => dat_parsed = Some((parsed, raw)),
            "EXT" => ext_parsed = Some((parsed, raw)),
            "2EX" => three_band_parsed = Some((parsed, raw)),
            _ => {}
        }
    }

    let Some((ref dat, ref dat_raw)) = dat_parsed else {
        return Ok(());
    };
    let pvbr = dat.pvbr().ok_or("missing PVBR in DAT")?;
    assert_eq!(pvbr.entries.len(), PVBR_ENTRY_COUNT);
    assert_eq!(
        dat.pwav().ok_or("missing PWAV in DAT")?.entries.len(),
        PWAV_COLUMNS
    );
    assert_eq!(
        dat.pwv2().ok_or("missing PWV2 in DAT")?.entries.len(),
        PWV2_COLUMNS
    );
    let pqtz = dat.pqtz().ok_or("missing PQTZ in DAT")?;
    stats.pqtz_ok += 1;

    let ext_file = ext_parsed.as_ref().map(|(f, _)| f);
    let three_band_file = three_band_parsed.as_ref().map(|(f, _)| f);

    if let Some(ext) = ext_file {
        if let Some(pqt2) = ext.pqt2() {
            pqt2.verify_against_pqtz(pqtz)?;
            stats.pqt2_verified += 1;
        }
        if let Some(pssi) = ext.pssi() {
            assert!(!pssi.scrambled, "local PSSI must be unscrambled");
            stats.pssi_unscrambled_ok += 1;
        }
        if let Some(pvb2) = ext.pvb2() {
            assert_ne!(pvb2.seek_points.len(), 0);
            stats.pvb2_ok += 1;
        }
        let pwv4 = ext.pwv4().ok_or("missing PWV4 in EXT")?;
        assert_eq!(pwv4.entries.len(), PWV4_COLUMNS);
        if pwv4.entries.iter().any(|col| col[1] < 0) {
            stats.pwv4_has_negative_trough += 1;
        }
    }

    if let Some(three_band) = three_band_file {
        assert_eq!(
            three_band
                .pwv6()
                .ok_or("missing PWV6 in 2EX")?
                .entries
                .len(),
            PWV6_COLUMNS
        );
        assert!(three_band.pwvc().is_some());
        if let Some(pvdi) = three_band.pvdi() {
            assert_eq!(pvdi.hop_samples, 1_024);
            assert_eq!(pvdi.sample_rate_hz, 22_050);
            stats.pvdi_ok += 1;
        }
    }

    if let (Some(ext), Some(three_band)) = (ext_file, three_band_file) {
        let n3 = ext.pwv3().map_or(0, |s| s.entries.len());
        let n5 = ext.pwv5().map_or(0, |s| s.entries.len());
        let n7 = three_band.pwv7().map_or(0, |s| s.entries.len());
        if n3 != n5 || n5 != n7 {
            stats.detailed_frame_mismatches += 1;
        }
    }

    let _triplet = extract_triplet(dat, ext_file, three_band_file)?;

    if stats.usb_patch_verified < 10
        && let Some((ref ext, ref ext_raw)) = ext_parsed
        && ext.pssi().is_some()
    {
        verify_usb_patch_on_real_triplet(dat_raw, ext_raw, ext, three_band_file, patch_cues)?;
        stats.usb_patch_verified += 1;
    }
    Ok(())
}

fn verify_usb_patch_on_real_triplet(
    dat_raw: &[u8],
    ext_raw: &[u8],
    ext: &AnlzFile,
    three_band_file: Option<&AnlzFile>,
    patch_cues: &[Cue],
) -> TestResult {
    let usb_path = "/Contents/TestArtist/TestAlbum/TestTrack.aiff";
    let patched_dat =
        patch_anlz_for_usb_export(dat_raw, AnlzFileKind::Dat, Some(usb_path), patch_cues)?;
    let patched_ext =
        patch_anlz_for_usb_export(ext_raw, AnlzFileKind::Ext, Some(usb_path), patch_cues)?;
    let p_dat = AnlzFile::parse(&patched_dat)?;
    let p_ext = AnlzFile::parse(&patched_ext)?;
    assert_eq!(p_dat.ppth().map(|p| p.path.as_str()), Some(usb_path));
    assert_eq!(p_ext.ppth().map(|p| p.path.as_str()), Some(usb_path));
    assert_eq!(p_ext.pwv3(), ext.pwv3());
    assert_eq!(p_ext.pwv4(), ext.pwv4());
    assert_eq!(p_ext.pwv5(), ext.pwv5());
    assert_eq!(p_ext.pqt2(), ext.pqt2());
    let p_pssi = p_ext.pssi().ok_or("missing patched PSSI")?;
    assert!(p_pssi.scrambled);
    assert_eq!(
        p_pssi.to_song_structure(),
        ext.pssi().ok_or("missing local PSSI")?.to_song_structure()
    );
    let merged = extract_triplet(&p_dat, Some(&p_ext), three_band_file)?;
    assert_eq!(merged.cues.len(), 3);
    assert!(merged.cues.iter().any(|c| c.is_active_loop));
    Ok(())
}

#[test]
fn real_local_anlz_corpus_conformance_and_roundtrip_parity() -> TestResult {
    let base = Path::new(LOCAL_USBANLZ_DIR);
    if !base.is_dir() {
        // Gracefully skip on machines without local Pioneer corpus (e.g. Linux CI).
        return Ok(());
    }

    let mut all_files = Vec::new();
    collect_files_recursively(base, &mut all_files)?;
    all_files.sort();

    let mut track_dirs: BTreeMap<PathBuf, Vec<PathBuf>> = BTreeMap::new();
    let mut total_anlz_files: usize = 0;
    let mut dat_files: usize = 0;
    let mut ext_files: usize = 0;
    let mut three_band_files: usize = 0;
    let mut embedding_files: usize = 0;

    for path in all_files {
        let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
            continue;
        };
        match ext {
            "DAT" => dat_files += 1,
            "EXT" => ext_files += 1,
            "2EX" => three_band_files += 1,
            "3EX" => embedding_files += 1,
            _ => continue,
        }
        total_anlz_files += 1;
        if let Some(parent) = path.parent() {
            track_dirs
                .entry(parent.to_path_buf())
                .or_default()
                .push(path);
        }
    }

    assert_eq!(total_anlz_files, 2_297);
    assert_eq!(dat_files, 690);
    assert_eq!(ext_files, 688);
    assert_eq!(three_band_files, 688);
    assert_eq!(embedding_files, 231);

    let patch_cues = sample_usb_patch_cues()?;
    let mut stats = LocalCorpusStats::default();
    for files in track_dirs.values() {
        verify_local_track_dir(files, &patch_cues, &mut stats)?;
    }

    assert_eq!(stats.roundtrip_exact_matches, 2_066);
    assert_eq!(stats.pqtz_ok, 690);
    assert_eq!(stats.pqt2_verified, 662);
    assert_eq!(stats.pssi_unscrambled_ok, 662);
    assert_eq!(stats.pvb2_ok, 2);
    assert_eq!(stats.pvdi_ok, 116);
    assert_eq!(stats.detailed_frame_mismatches, 0);
    assert_eq!(stats.pwv4_has_negative_trough, 688);
    assert_eq!(stats.usb_patch_verified, 10);
    Ok(())
}

#[test]
fn real_usb_device_lib_backup_scrambled_pssi_conformance() -> TestResult {
    let zip_path = Path::new(DEVICE_LIB_BACKUP_ZIP);
    if !zip_path.is_file() {
        // Gracefully skip on machines without local Pioneer backup ZIP (e.g. Linux CI).
        return Ok(());
    }

    let list_out = Command::new("unzip").arg("-Z1").arg(zip_path).output()?;
    if !list_out.status.success() {
        return Err("unzip -Z1 failed".into());
    }
    let listing = String::from_utf8(list_out.stdout)?;
    let ext_entries: Vec<&str> = listing
        .lines()
        .filter(|line| {
            line.contains("USBANLZ/")
                && Path::new(line)
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("EXT"))
        })
        .collect();

    assert!(ext_entries.len() >= 50);

    // Verify 100 real USB-exported .EXT files (fast ~0.4s, well above the 50+ target)
    let sample_limit = ext_entries.len().min(100);
    let mut verified_scrambled_pssi: usize = 0;

    for &entry in &ext_entries[..sample_limit] {
        let out = Command::new("unzip")
            .arg("-p")
            .arg(zip_path)
            .arg(entry)
            .output()?;
        if !out.status.success() {
            return Err(format!("unzip -p failed for {entry}").into());
        }
        let raw = out.stdout;
        let parsed = AnlzFile::parse(&raw)?;
        let pssi = parsed.pssi().ok_or("USB .EXT missing PSSI")?;
        assert!(
            pssi.scrambled,
            "USB .EXT PSSI must be detected as scrambled: {entry}"
        );
        assert_ne!(pssi.phrases.len(), 0);

        // Byte-exact round-trip parity (must re-scramble identically!)
        assert_eq!(
            parsed.to_bytes()?,
            raw,
            "USB .EXT round-trip mismatch for {entry}"
        );

        // Idempotent USB patcher on already-scrambled USB .EXT
        let patched = patch_anlz_for_usb_export(&raw, AnlzFileKind::Ext, None, &[])?;
        assert_eq!(
            patched, raw,
            "patcher should be no-op on identical USB .EXT: {entry}"
        );

        verified_scrambled_pssi += 1;
    }

    assert_eq!(verified_scrambled_pssi, sample_limit);
    Ok(())
}
