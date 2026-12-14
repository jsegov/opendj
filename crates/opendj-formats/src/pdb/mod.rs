//! Legacy `DeviceSQL` `export.pdb` (20 `DJDB*` tables) and `exportExt.pdb` (9 `DJED*` tables)
//! in-RAM page builder and reader.
//!
//! Architecture:
//! - [`string`]: `DeviceSQL` short ASCII, `0x40` long ASCII, `0x90` UTF-16LE, and Track `slot[0]`
//!   ISRC `0x90 0x03 <ASCII> 0x00` quirk codecs.
//! - [`page`]: 4,096-byte page framing, Page 0 file header/table directory, cycle-safe linked
//!   page-chain reader, and zero-per-row-allocation contiguous [`PdbPageBuilder`].
//! - [`types`]: All 20 `DJDB*` (`PdbTableType`) and 9 `DJED*` (`ExtPdbTableType`) table schemas.

pub mod page;
mod reader;
pub mod string;
pub mod types;
mod writer;

pub use page::{
    PDB_FILE_HEADER_SIZE, PDB_MAX_SINGLE_ROW_BYTES, PDB_PAGE_FLAG_INDEX, PDB_PAGE_FLAGS_DATA,
    PDB_PAGE_FLAGS_INDEX, PDB_PAGE_HEADER_SIZE, PDB_PAGE_SIZE, PDB_ROW_GROUP_SIZE,
    PDB_ROWS_PER_GROUP, PDB_TABLE_DIR_ENTRY_SIZE, PageRowRef, PdbFileHeader, PdbPageBuilder,
    PdbPageHeader, PdbTablePointer, footer_byte_len, parse_file_header, parse_page_header,
    visit_table_rows,
};
pub use string::{
    DEVICESQL_EMPTY_STRING, DEVICESQL_LONG_ASCII_TAG, DEVICESQL_LONG_UTF16LE_TAG,
    DEVICESQL_MAX_SHORT_ASCII_LEN, decode_devicesql_string, decode_isrc_string,
    encode_devicesql_string, encode_isrc_string, encode_utf16le_string,
};
pub use types::{
    AlbumRow, ArtistRow, ArtworkRow, CategoryRow, ColorRow, ColumnRow, DbPropertyOptionRow,
    EXPORT_EXT_PDB_TABLE_COUNT, EXPORT_PDB_TABLE_COUNT, ExportExtPdb, ExportPdb, ExtPdbTableType,
    GenreRow, HistoryEntryRow, HistoryPlaylistRow, KeyRow, LabelRow, MyTagRow, PdbTableType,
    PlaylistEntryRow, PlaylistTreeRow, PropertyRow, RawRow, SongMyTagRow, SortRow, TrackRow,
};

#[cfg(test)]
mod tests {
    use crate::FormatError;

    use super::*;

    #[test]
    fn empty_export_pdb_and_ext_pdb_roundtrip() {
        let pdb = ExportPdb::default();
        let bytes = pdb.to_bytes();
        assert!(bytes.is_ok());
        if let Ok(buf) = bytes {
            assert_eq!(buf.len() % PDB_PAGE_SIZE, 0);
            let hdr = parse_file_header(&buf);
            assert!(hdr.is_ok());
            if let Ok(h) = hdr {
                assert_eq!(h.num_tables, EXPORT_PDB_TABLE_COUNT);
                assert_eq!(h.len_page as usize, PDB_PAGE_SIZE);
            }
            assert_eq!(ExportPdb::from_bytes(&buf).ok(), Some(pdb));
        }

        let ext = ExportExtPdb::default();
        let ebytes = ext.to_bytes();
        assert!(ebytes.is_ok());
        if let Ok(buf) = ebytes {
            assert_eq!(buf.len() % PDB_PAGE_SIZE, 0);
            let hdr = parse_file_header(&buf);
            assert!(hdr.is_ok());
            if let Ok(h) = hdr {
                assert_eq!(h.num_tables, EXPORT_EXT_PDB_TABLE_COUNT);
            }
            assert_eq!(ExportExtPdb::from_bytes(&buf).ok(), Some(ext));
        }
    }

    fn sample_tracks() -> Vec<TrackRow> {
        vec![
            TrackRow {
                id: 1,
                artist_id: 1,
                album_id: 1,
                genre_id: 1,
                label_id: 1,
                key_id: 1,
                artwork_id: 1,
                tempo: 12_800,
                duration: 360,
                bitrate: 320,
                sample_rate: 44_100,
                file_size: 14_400_000,
                rating: 5,
                color_id: 2,
                isrc: "DEEC33501382".to_owned(),
                title: "Sudam\u{00e9}rica (Extended Mix)".to_owned(),
                comment: "Peak time weapon".to_owned(),
                date_added: "2026-04-28".to_owned(),
                release_date: "2026-03-15".to_owned(),
                analyze_date: "2026-04-28".to_owned(),
                analyze_path: "/PIONEER/USBANLZ/P017/0002975D/ANLZ0000.DAT".to_owned(),
                filename: "Sudam\u{00e9}rica_Victor_Alc_120.aiff".to_owned(),
                file_path: format!(
                    "/Contents/Artist/{}/{}",
                    "LongAlbumName".repeat(5),
                    "LongTrackFileName".repeat(5)
                ),
                ..TrackRow::default()
            },
            TrackRow {
                id: 2,
                isrc: String::new(),
                title: "Plain ASCII Track".to_owned(),
                filename: "plain.mp3".to_owned(),
                file_path: "/Contents/Artist/Album/plain.mp3".to_owned(),
                ..TrackRow::default()
            },
        ]
    }

    fn sample_export_pdb() -> ExportPdb {
        ExportPdb {
            sequence: 42,
            tracks: sample_tracks(),
            genres: vec![GenreRow {
                id: 1,
                name: "Melodic House & Techno".to_owned(),
            }],
            artists: vec![
                ArtistRow {
                    id: 1,
                    name: "Victor Alc".to_owned(),
                },
                ArtistRow {
                    id: 2,
                    name: "Jos\u{00e9} Padilla".to_owned(),
                },
            ],
            albums: vec![AlbumRow {
                id: 1,
                artist_id: 1,
                unknown1: 0,
                unknown2: 0,
                name: "Sudam\u{00e9}rica".to_owned(),
            }],
            labels: vec![LabelRow {
                id: 1,
                name: "Keinemusik".to_owned(),
            }],
            keys: vec![KeyRow {
                id: 1,
                id2: 1,
                name: "F#m".to_owned(),
            }],
            colors: ExportPdb::default_colors(),
            playlist_tree: vec![
                PlaylistTreeRow {
                    parent_id: 0,
                    unknown: 0,
                    sort_order: 0,
                    id: 1,
                    is_folder: true,
                    name: "Club Sets".to_owned(),
                },
                PlaylistTreeRow {
                    parent_id: 1,
                    unknown: 0,
                    sort_order: 0,
                    id: 2,
                    is_folder: false,
                    name: "Mainstage".to_owned(),
                },
            ],
            playlist_entries: vec![PlaylistEntryRow {
                entry_index: 1,
                track_id: 1,
                playlist_id: 2,
            }],
            history_playlists: vec![HistoryPlaylistRow {
                id: 1,
                name: "HISTORY 001".to_owned(),
            }],
            history_entries: vec![HistoryEntryRow {
                track_id: 1,
                playlist_id: 1,
                entry_index: 1,
            }],
            artwork: vec![ArtworkRow {
                id: 1,
                path: "/PIONEER/Artwork/00001/a1.jpg".to_owned(),
            }],
            columns: vec![ColumnRow {
                id: 1,
                sort_key: 0x0080,
                name: "\u{FFFA}GENRE\u{FFFB}".to_owned(),
            }],
            categories: vec![CategoryRow {
                menu_item_id: 1,
                seq: 1,
                flags: 0x0163,
                unknown: 0,
            }],
            sorts: vec![SortRow {
                menu_item_id: 1,
                seq: 6,
                enabled: 1,
                unknown: 0,
            }],
            properties: vec![PropertyRow {
                number_of_contents: 2,
                background_color: 0,
                date_created: "2026-04-28".to_owned(),
                db_version: "1000".to_owned(),
                device_name: "OPENDJ-USB".to_owned(),
            }],
            ..ExportPdb::default()
        }
    }

    #[test]
    fn populated_export_pdb_all_tables_roundtrip() {
        let db = sample_export_pdb();
        let bytes = db.to_bytes();
        assert!(bytes.is_ok());
        if let Ok(buf) = bytes {
            let parsed = ExportPdb::from_bytes(&buf);
            assert!(parsed.is_ok());
            assert_eq!(parsed.ok(), Some(db));
        }
    }

    #[test]
    fn populated_export_ext_pdb_roundtrip() {
        let ext = ExportExtPdb {
            sequence: 21,
            my_tags: vec![
                MyTagRow {
                    unknown1: 0,
                    unknown2: 0,
                    parent_id: 0,
                    sort_order: 0,
                    id: 1,
                    attribute: 0x0100_0000,
                    name: "Genre".to_owned(),
                    extra: String::new(),
                },
                MyTagRow {
                    unknown1: 0,
                    unknown2: 0,
                    parent_id: 1,
                    sort_order: 0,
                    id: 0x3f2c_8f9c,
                    attribute: 0,
                    name: "Acid House".to_owned(),
                    extra: String::new(),
                },
            ],
            song_my_tags: vec![SongMyTagRow {
                track_id: 1,
                tag_id: 0x3f2c_8f9c,
                unknown: 0,
            }],
            db_property_options: vec![DbPropertyOptionRow {
                unknown: [0; 5],
                my_tag_master_db_id: 0xf01a_e54e,
                options: [
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                ],
            }],
            ..ExportExtPdb::default()
        };
        let ext_bytes = ext.to_bytes();
        assert!(ext_bytes.is_ok());
        if let Ok(buf) = ext_bytes {
            assert_eq!(ExportExtPdb::from_bytes(&buf).ok(), Some(ext));
        }
    }

    #[test]
    fn page_chain_cycle_returns_error_without_hanging() {
        let mut db = ExportPdb::default();
        db.genres.push(GenreRow {
            id: 1,
            name: "Techno".to_owned(),
        });
        let encoded = db.to_bytes();
        assert!(encoded.is_ok());
        if let Ok(mut buf) = encoded {
            let hdr = parse_file_header(&buf);
            assert!(hdr.is_ok());
            if let Ok(h) = hdr {
                let g_dir = h.tables[1];
                // Point the data page (`last_page`) back to `first_page` and change `last_page` so it loops!
                let data_ofs = (g_dir.last_page as usize) * PDB_PAGE_SIZE;
                buf[data_ofs + 0x0c..data_ofs + 0x10]
                    .copy_from_slice(&g_dir.first_page.to_le_bytes());
                // Set `last_page` in directory to a nonexistent page so walker tries to follow `next_page`.
                let dir_entry_ofs = PDB_FILE_HEADER_SIZE + PDB_TABLE_DIR_ENTRY_SIZE;
                buf[dir_entry_ofs + 12..dir_entry_ofs + 16].copy_from_slice(&999_u32.to_le_bytes());

                let res = ExportPdb::from_bytes(&buf);
                assert!(matches!(res, Err(FormatError::InvalidField { .. })));
            }
        }
    }
}
