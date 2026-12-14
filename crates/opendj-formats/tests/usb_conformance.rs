//! Integration, property-based (`proptest`), and real-corpus USB conformance tests for
//! `DeviceSQL` (`export.pdb` / `exportExt.pdb`), `*SETTING*.DAT`, `RBFLTR.DAT`, `djprofile.nxs`,
//! `USBANLZ` UTF-16LE path hashing, artwork bucketing, and `/Contents/` FAT32 path sanitization.

use std::path::Path;
use std::process::Command;

use opendj_formats::paths::{
    MAX_COMPONENT_CHARS, UNKNOWN_ALBUM, UNKNOWN_ARTIST, artwork_bucket, build_contents_path,
    is_inhibited_char, legacy_artwork_path, normalize_nfc, sanitize_dir_component,
    sanitize_filename, usbanlz_dat_path, usbanlz_hash,
};
use opendj_formats::pdb::{
    AlbumRow, ArtistRow, ArtworkRow, EXPORT_EXT_PDB_TABLE_COUNT, EXPORT_PDB_TABLE_COUNT,
    ExportExtPdb, ExportPdb, GenreRow, KeyRow, LabelRow, MyTagRow, PDB_PAGE_HEADER_SIZE,
    PDB_PAGE_SIZE, PlaylistEntryRow, PlaylistTreeRow, PropertyRow, SongMyTagRow, TrackRow,
    decode_devicesql_string, decode_isrc_string, encode_devicesql_string, encode_isrc_string,
    footer_byte_len, parse_file_header, parse_page_header,
};
use opendj_formats::settings::{
    DEVSETTING_FILE_LEN, DJMMYSETTING_FILE_LEN, DJPROFILE_FILE_LEN, DevSetting, DjProfile,
    DjmMySetting, MYSETTING_FILE_LEN, MYSETTING2_FILE_LEN, MySetting, MySetting2, RbFltr,
    SettingHeader, crc16_xmodem,
};
use proptest::prelude::*;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const REAL_BACKUP_ZIP: &str = "/Users/segov/Library/Application Support/Pioneer/rekordbox6/DeviceLibBackup/rbDevLibBa_1050402807_c155e218f5564ce6acb6a400590e071a.zip";

fn read_zip_entry(zip_path: &Path, entry: &str) -> Result<Vec<u8>, String> {
    let output = Command::new("unzip")
        .args(["-p", &zip_path.to_string_lossy(), entry])
        .output()
        .map_err(|e| format!("failed to invoke unzip for {entry}: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "unzip failed for {entry} (status {:?}): {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(output.stdout)
}

#[test]
fn real_corpus_export_pdb_and_448_usbanlz_hashes() -> TestResult {
    let zip_path = Path::new(REAL_BACKUP_ZIP);
    if !zip_path.is_file() {
        // Gracefully skip when local Pioneer backup archive is absent (e.g., Linux CI).
        return Ok(());
    }

    let raw_pdb = read_zip_entry(zip_path, "rekordbox/export.pdb")?;
    let header = parse_file_header(&raw_pdb)?;
    assert_eq!(header.len_page as usize, PDB_PAGE_SIZE);
    assert_eq!(header.num_tables, EXPORT_PDB_TABLE_COUNT);

    let pdb = ExportPdb::from_bytes(&raw_pdb)?;
    assert_eq!(pdb.tracks.len(), 448);
    assert_eq!(pdb.genres.len(), 29);
    assert_eq!(pdb.artists.len(), 330);
    assert_eq!(pdb.albums.len(), 263);
    assert_eq!(pdb.labels.len(), 134);
    assert_eq!(pdb.keys.len(), 43);
    assert_eq!(pdb.colors.len(), 8);
    assert_eq!(pdb.playlist_tree.len(), 7);
    assert_eq!(pdb.playlist_entries.len(), 392);
    assert_eq!(pdb.artwork.len(), 339);
    assert_eq!(pdb.columns.len(), 27);
    assert_eq!(pdb.categories.len(), 22);
    assert_eq!(pdb.sorts.len(), 17);
    assert_eq!(pdb.properties.len(), 1);
    assert_eq!(pdb.properties[0].db_version, "1000");
    assert_eq!(pdb.properties[0].number_of_contents, 448);

    // Verify 448/448 (100%) USBANLZ UTF-16LE hash match + ISRC quirk + 48-char path components.
    let mut hash_matches = 0_usize;
    let mut non_empty_isrc = 0_usize;
    for track in &pdb.tracks {
        let computed = usbanlz_dat_path(&track.file_path);
        assert_eq!(
            computed, track.analyze_path,
            "USBANLZ hash mismatch for track {} ({})",
            track.id, track.file_path
        );
        hash_matches += 1;

        if !track.isrc.is_empty() {
            non_empty_isrc += 1;
            assert!(
                track.isrc.is_ascii(),
                "ISRC should be clean ASCII (not garbled UTF-16): {:?}",
                track.isrc
            );
            assert!(
                !track.isrc.starts_with('\x03'),
                "ISRC quirk 0x03 prefix was not stripped: {:?}",
                track.isrc
            );
        }

        let parts: Vec<&str> = track.file_path.split('/').collect();
        if parts.len() == 5 && parts[1] == "Contents" {
            for comp in &parts[2..5] {
                assert!(
                    comp.chars().count() <= MAX_COMPONENT_CHARS,
                    "component exceeded 48 chars: {comp:?}"
                );
            }
        }
    }
    assert_eq!(hash_matches, 448);
    assert_eq!(non_empty_isrc, 311);

    // Verify all 339 artwork paths match our `(id / 20) + 1` bucketing formula.
    for art in &pdb.artwork {
        assert_eq!(art.path, legacy_artwork_path(art.id));
    }

    // Round-trip serialize the entire 448-track library in RAM and re-parse with 100% field parity!
    let rebuilt_bytes = pdb.to_bytes()?;
    assert_eq!(rebuilt_bytes.len() % PDB_PAGE_SIZE, 0);
    let rebuilt_hdr = parse_file_header(&rebuilt_bytes)?;
    assert_eq!(rebuilt_hdr.num_tables, EXPORT_PDB_TABLE_COUNT);
    let reparsed = ExportPdb::from_bytes(&rebuilt_bytes)?;
    assert_eq!(reparsed, pdb);

    Ok(())
}

#[test]
fn real_corpus_export_ext_pdb_roundtrip() -> TestResult {
    let zip_path = Path::new(REAL_BACKUP_ZIP);
    if !zip_path.is_file() {
        return Ok(());
    }

    let raw_ext = read_zip_entry(zip_path, "rekordbox/exportExt.pdb")?;
    let header = parse_file_header(&raw_ext)?;
    assert_eq!(header.num_tables, EXPORT_EXT_PDB_TABLE_COUNT);

    let ext = ExportExtPdb::from_bytes(&raw_ext)?;
    assert_eq!(ext.my_tags.len(), 28);
    assert_eq!(ext.my_tags.iter().filter(|t| t.is_category()).count(), 4);
    assert!(
        ext.my_tags
            .iter()
            .any(|t| t.name == "Genre" && t.is_category())
    );
    assert!(
        ext.my_tags
            .iter()
            .any(|t| t.name == "Acid House" && !t.is_category())
    );
    assert!(ext.my_tags.iter().any(|t| t.name == "Lounge"));
    assert_eq!(ext.db_property_options.len(), 1);
    assert_eq!(ext.db_property_options[0].my_tag_master_db_id, 0xf01a_e54e);

    let rebuilt = ext.to_bytes()?;
    assert_eq!(rebuilt.len() % PDB_PAGE_SIZE, 0);
    let reparsed = ExportExtPdb::from_bytes(&rebuilt)?;
    assert_eq!(reparsed, ext);

    Ok(())
}

#[test]
fn real_corpus_settings_rbfltr_and_djprofile_byte_exact_roundtrip() -> TestResult {
    let zip_path = Path::new(REAL_BACKUP_ZIP);
    if !zip_path.is_file() {
        return Ok(());
    }

    // 1. DEVSETTING.DAT (140 B, CRC 0xd016 over [0x68..0x88])
    let raw_dev = read_zip_entry(zip_path, "DEVSETTING.DAT")?;
    assert_eq!(raw_dev.len(), DEVSETTING_FILE_LEN);
    assert_eq!(crc16_xmodem(&raw_dev[0x68..0x88]), 0xd016);
    let dev = DevSetting::from_bytes(&raw_dev)?;
    assert_eq!(dev.header.brand, "PIONEER DJ");
    assert_eq!(dev.header.software, "rekordbox");
    assert_eq!(dev.version, 1);
    assert_eq!(dev.to_bytes()?, raw_dev);

    // 2. MYSETTING.DAT (148 B, CRC 0x7a48 over [0x68..0x90])
    let raw_my = read_zip_entry(zip_path, "MYSETTING.DAT")?;
    assert_eq!(raw_my.len(), MYSETTING_FILE_LEN);
    assert_eq!(crc16_xmodem(&raw_my[0x68..0x90]), 0x7a48);
    let my = MySetting::from_bytes(&raw_my)?;
    assert_eq!(my.header.brand, "PIONEER");
    assert_eq!(my.version, 2);
    assert_eq!(my.to_bytes()?, raw_my);

    // 3. MYSETTING2.DAT (148 B, CRC 0x9c7a over [0x68..0x90])
    let raw_my2 = read_zip_entry(zip_path, "MYSETTING2.DAT")?;
    assert_eq!(raw_my2.len(), MYSETTING2_FILE_LEN);
    assert_eq!(crc16_xmodem(&raw_my2[0x68..0x90]), 0x9c7a);
    let my2 = MySetting2::from_bytes(&raw_my2)?;
    assert_eq!(my2.header.brand, "PIONEER");
    assert_eq!(my2.to_bytes()?, raw_my2);

    // 4. DJMMYSETTING.DAT (160 B, CRC 0x07b0 over FULL prefix [0x00..0x9c])
    let raw_djm = read_zip_entry(zip_path, "DJMMYSETTING.DAT")?;
    assert_eq!(raw_djm.len(), DJMMYSETTING_FILE_LEN);
    assert_eq!(crc16_xmodem(&raw_djm[0x00..0x9c]), 0x07b0);
    let djm = DjmMySetting::from_bytes(&raw_djm)?;
    assert_eq!(djm.header.brand, "PioneerDJ");
    assert_eq!(djm.version, 1);
    assert_eq!(djm.inner_len, 0x20);
    assert_eq!(djm.to_bytes()?, raw_djm);

    // 5. RBFLTR.DAT (232 B, FMAI + 4 FCND)
    let raw_fltr = read_zip_entry(zip_path, "rekordbox/RBFLTR.DAT")?;
    assert_eq!(raw_fltr.len(), 232);
    let fltr = RbFltr::from_bytes(&raw_fltr)?;
    assert_eq!(fltr.brand, "PIONNER DJ");
    assert_eq!(fltr.device, "XDJ-RX2");
    assert_eq!(fltr.version, "--.--");
    assert_eq!(fltr.conditions.len(), 4);
    assert_eq!(fltr.conditions[0].values, vec![11_280, 12_720]);
    assert_eq!(fltr.to_bytes()?, raw_fltr);

    // 6. djprofile.nxs (160 B)
    let raw_prof = read_zip_entry(zip_path, "djprofile.nxs")?;
    assert_eq!(raw_prof.len(), DJPROFILE_FILE_LEN);
    let prof = DjProfile::from_bytes(&raw_prof)?;
    assert_ne!(prof.username, "");
    assert_eq!(prof.to_bytes()?, raw_prof);

    Ok(())
}

fn build_multipage_stress_pdb(track_count: u32) -> ExportPdb {
    let mut db = ExportPdb {
        sequence: 99,
        colors: ExportPdb::default_colors(),
        genres: vec![GenreRow {
            id: 1,
            name: "Techno".to_owned(),
        }],
        labels: vec![LabelRow {
            id: 1,
            name: "OpenDJ".to_owned(),
        }],
        keys: vec![KeyRow {
            id: 1,
            id2: 1,
            name: "8A".to_owned(),
        }],
        playlist_tree: vec![PlaylistTreeRow {
            parent_id: 0,
            unknown: 0,
            sort_order: 0,
            id: 1,
            is_folder: false,
            name: "Stress Set".to_owned(),
        }],
        ..ExportPdb::default()
    };

    for id in 1_u32..=track_count {
        let artist = format!("Artist {id:04}");
        let album = format!("Album {id:04}");
        let filename = format!("track_{id:04}.flac");
        let file_path = build_contents_path(Some(&artist), Some(&album), &filename);
        let analyze_path = usbanlz_dat_path(&file_path);

        if id <= 250 {
            db.artists.push(ArtistRow {
                id,
                name: artist.clone(),
            });
            db.albums.push(AlbumRow {
                id,
                artist_id: id,
                unknown1: 0,
                unknown2: 0,
                name: album.clone(),
            });
            db.artwork.push(ArtworkRow {
                id,
                path: legacy_artwork_path(id),
            });
        }
        db.tracks.push(TrackRow {
            id,
            artist_id: ((id - 1) % 250) + 1,
            album_id: ((id - 1) % 250) + 1,
            genre_id: 1,
            label_id: 1,
            key_id: 1,
            artwork_id: ((id - 1) % 250) + 1,
            tempo: 13_000,
            duration: 320,
            file_type: 5,
            isrc: if id % 2 == 0 {
                format!("GBOPD26{id:05}")
            } else {
                String::new()
            },
            title: if id % 25 == 0 {
                format!("Caf\u{00e9} del Mar #{id}")
            } else {
                format!("Track {id:04}")
            },
            analyze_path,
            filename,
            file_path,
            ..TrackRow::default()
        });
        if id <= 1_000 {
            db.playlist_entries.push(PlaylistEntryRow {
                entry_index: id,
                track_id: id,
                playlist_id: 1,
            });
        }
    }
    db.properties.push(PropertyRow {
        number_of_contents: track_count,
        background_color: 0,
        date_created: "2026-04-28".to_owned(),
        db_version: "1000".to_owned(),
        device_name: "STRESS".to_owned(),
    });
    db
}

#[test]
fn multipage_pdb_1500_tracks_page_accounting_and_roundtrip() -> TestResult {
    let db = build_multipage_stress_pdb(1_500);

    let bytes = db.to_bytes()?;
    let page_count = bytes.len() / PDB_PAGE_SIZE;
    assert!(page_count > 150);

    // Verify exact 4,096-byte page accounting invariant on every data page.
    for p in 1..page_count {
        let page = &bytes[p * PDB_PAGE_SIZE..(p + 1) * PDB_PAGE_SIZE];
        let hdr = parse_page_header(page)?;
        assert_eq!(hdr.page_index as usize, p);
        if hdr.is_data_page() {
            let n = hdr.num_row_slots();
            let total = PDB_PAGE_HEADER_SIZE
                + usize::from(hdr.used_size)
                + usize::from(hdr.free_size)
                + footer_byte_len(n);
            assert_eq!(total, PDB_PAGE_SIZE, "page {p} accounting mismatch");
        }
    }

    let reparsed = ExportPdb::from_bytes(&bytes)?;
    assert_eq!(reparsed, db);
    Ok(())
}

proptest! {
    #[test]
    fn prop_arbitrary_bytes_never_panic_pdb_or_settings(data in proptest::collection::vec(any::<u8>(), 0..16_384)) {
        let _ = ExportPdb::from_bytes(&data);
        let _ = ExportExtPdb::from_bytes(&data);
        let _ = DevSetting::from_bytes(&data);
        let _ = MySetting::from_bytes(&data);
        let _ = MySetting2::from_bytes(&data);
        let _ = DjmMySetting::from_bytes(&data);
        let _ = RbFltr::from_bytes(&data);
        let _ = DjProfile::from_bytes(&data);
    }

    #[test]
    fn prop_devicesql_string_roundtrip(s in "\\PC{0,300}") {
        let mut buf = Vec::new();
        let ofs = encode_devicesql_string(&mut buf, 0, &s);
        prop_assert!(ofs.is_ok());
        if let Ok(o) = ofs {
            let decoded = decode_devicesql_string(&buf, o);
            prop_assert!(decoded.is_ok());
            if let Ok((text, consumed)) = decoded {
                prop_assert_eq!(text, s);
                prop_assert_eq!(o + consumed, buf.len());
            }
        }
    }

    #[test]
    fn prop_devicesql_isrc_roundtrip(isrc in "[A-Z0-9]{0,24}") {
        let mut buf = Vec::new();
        let ofs = encode_isrc_string(&mut buf, 0, &isrc);
        prop_assert!(ofs.is_ok());
        if let Ok(o) = ofs {
            let decoded = decode_isrc_string(&buf, o);
            prop_assert!(decoded.is_ok());
            if let Ok((text, _)) = decoded {
                prop_assert_eq!(text, isrc);
            }
        }
    }

    #[test]
    fn prop_path_sanitizer_and_hash_invariants(
        artist in "\\PC{0,96}",
        album in "\\PC{0,96}",
        filename in "\\PC{0,96}",
        artwork_id in 0_u32..100_000,
    ) {
        let a_dir = sanitize_dir_component(&artist, UNKNOWN_ARTIST);
        let b_dir = sanitize_dir_component(&album, UNKNOWN_ALBUM);
        let f_name = sanitize_filename(&filename);

        for comp in [&a_dir, &b_dir, &f_name] {
            prop_assert!(!comp.is_empty());
            prop_assert!(comp.chars().count() <= MAX_COMPONENT_CHARS);
            prop_assert!(!comp.chars().any(is_inhibited_char));
            let nfc = normalize_nfc(comp);
            prop_assert_eq!(comp.as_str(), nfc.as_str());
        }
        prop_assert!(!a_dir.ends_with('.'));
        prop_assert!(!b_dir.ends_with('.'));

        let full = build_contents_path(Some(&artist), Some(&album), &filename);
        let hash = usbanlz_hash(&full);
        prop_assert!(hash.p1 <= 0x7F);
        prop_assert!(hash.h2 < 200_003);

        let bucket = artwork_bucket(artwork_id);
        prop_assert_eq!(bucket, (artwork_id / 20) + 1);
    }

    #[test]
    fn prop_settings_roundtrip_arbitrary_fields(
        brand in "[A-Za-z0-9 .-]{0,32}",
        software in "[A-Za-z0-9 .-]{0,32}",
        version in "[A-Za-z0-9 .-]{0,32}",
        raw_dev in proptest::array::uniform24(any::<u8>()),
        raw_djm in proptest::collection::vec(any::<u8>(), 40..=40),
        username in "[A-Za-z0-9 _.-]{0,128}",
    ) {
        let hdr = SettingHeader::new(brand, software, version);
        let dev = DevSetting {
            header: hdr.clone(),
            version: 1,
            unknown_08: raw_dev[0],
            wave_disp_style: raw_dev[1],
            wave_form_color: raw_dev[2],
            unknown_0b: raw_dev[3],
            key_category_disp_style_normal: raw_dev[4],
            wave_current_pos: raw_dev[5],
            wave_form_divisions: raw_dev[6],
            image_on_jog_display: raw_dev[7],
            disp_usrname_on_screen: raw_dev[8],
            reserved: [
                raw_dev[9], raw_dev[10], raw_dev[11], raw_dev[12], raw_dev[13],
                raw_dev[14], raw_dev[15], raw_dev[16], raw_dev[17], raw_dev[18],
                raw_dev[19], raw_dev[20], raw_dev[21], raw_dev[22], raw_dev[23],
            ],
        };
        let encoded_dev = dev.to_bytes();
        prop_assert!(encoded_dev.is_ok());
        if let Ok(b) = encoded_dev {
            prop_assert_eq!(b.len(), DEVSETTING_FILE_LEN);
            prop_assert_eq!(DevSetting::from_bytes(&b).ok(), Some(dev));
        }

        let mut djm_data = [0_u8; 40];
        djm_data.copy_from_slice(&raw_djm);
        let djm = DjmMySetting {
            header: hdr,
            version: 1,
            inner_len: 0x20,
            data: djm_data,
        };
        let encoded_djm = djm.to_bytes();
        prop_assert!(encoded_djm.is_ok());
        if let Ok(b) = encoded_djm {
            prop_assert_eq!(b.len(), DJMMYSETTING_FILE_LEN);
            prop_assert_eq!(DjmMySetting::from_bytes(&b).ok(), Some(djm));
        }

        let prof = DjProfile {
            prefix: [0x5A; 32],
            username,
        };
        let encoded_prof = prof.to_bytes();
        prop_assert!(encoded_prof.is_ok());
        if let Ok(b) = encoded_prof {
            prop_assert_eq!(b.len(), DJPROFILE_FILE_LEN);
            prop_assert_eq!(DjProfile::from_bytes(&b).ok(), Some(prof));
        }
    }

    #[test]
    fn prop_ext_pdb_mytag_roundtrip(
        tag_name in "\\PC{0,80}",
        tag_id in any::<u32>(),
        parent_id in 0_u32..16,
        is_cat in any::<bool>(),
        master_id in any::<u32>(),
    ) {
        let ext = ExportExtPdb {
            sequence: 7,
            my_tags: vec![MyTagRow {
                unknown1: 0,
                unknown2: 0,
                parent_id,
                sort_order: 1,
                id: tag_id,
                attribute: if is_cat { 0x0100_0000 } else { 0 },
                name: tag_name,
                extra: String::new(),
            }],
            song_my_tags: vec![SongMyTagRow {
                track_id: 1,
                tag_id,
                unknown: 0,
            }],
            db_property_options: vec![opendj_formats::pdb::DbPropertyOptionRow {
                my_tag_master_db_id: master_id,
                ..Default::default()
            }],
            ..ExportExtPdb::default()
        };
        let encoded = ext.to_bytes();
        prop_assert!(encoded.is_ok());
        if let Ok(b) = encoded {
            prop_assert_eq!(ExportExtPdb::from_bytes(&b).ok(), Some(ext));
        }
    }
}
