//! Readers for `export.pdb` (20 `DJDB*` tables) and `exportExt.pdb` (9 `DJED*` tables).

use crate::{FormatError, Result};

use super::page::{PageRowRef, parse_file_header, read_u16_le, read_u32_le, visit_table_rows};
use super::string::{decode_devicesql_string, decode_isrc_string};
use super::types::{
    AlbumRow, ArtistRow, ArtworkRow, CategoryRow, ColorRow, ColumnRow, DbPropertyOptionRow,
    ExportExtPdb, ExportPdb, ExtPdbTableType, GenreRow, HistoryEntryRow, HistoryPlaylistRow,
    KeyRow, LabelRow, MyTagRow, PdbTableType, PlaylistEntryRow, PlaylistTreeRow, PropertyRow,
    RawRow, SongMyTagRow, SortRow, TrackRow,
};

impl ExportPdb {
    /// Parses a complete Pioneer `DeviceSQL` `export.pdb` byte buffer (all 20 `DJDB*` tables).
    ///
    /// # Errors
    /// Returns [`FormatError`] on malformed headers, out-of-bounds offsets, page cycles, or
    /// invalid `DeviceSQL` string encodings.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let header = parse_file_header(data)?;
        let mut db = Self {
            sequence: header.sequence,
            ..Self::default()
        };

        for &table in &header.tables {
            let Some(kind) = PdbTableType::from_u32(table.table_type) else {
                continue;
            };
            visit_table_rows(data, table, |row| dispatch_pdb_row(&mut db, kind, row))?;
        }

        Ok(db)
    }
}

fn dispatch_pdb_row(db: &mut ExportPdb, kind: PdbTableType, row: PageRowRef<'_>) -> Result<()> {
    match kind {
        PdbTableType::Tracks => db.tracks.push(parse_track_row(row)?),
        PdbTableType::Genres => db.genres.push(parse_genre_row(row)?),
        PdbTableType::Artists => db.artists.push(parse_artist_row(row)?),
        PdbTableType::Albums => db.albums.push(parse_album_row(row)?),
        PdbTableType::Labels => db.labels.push(parse_label_row(row)?),
        PdbTableType::Keys => db.keys.push(parse_key_row(row)?),
        PdbTableType::Colors => db.colors.push(parse_color_row(row)?),
        PdbTableType::PlaylistTree => db.playlist_tree.push(parse_playlist_tree_row(row)?),
        PdbTableType::PlaylistEntries => db.playlist_entries.push(parse_playlist_entry_row(row)?),
        PdbTableType::HotCueBanklist => db.hot_cue_banklists.push(RawRow {
            bytes: row.slice().to_vec(),
        }),
        PdbTableType::HotCueBanklistEntries => db.hot_cue_banklist_entries.push(RawRow {
            bytes: row.slice().to_vec(),
        }),
        PdbTableType::HistoryPlaylists => {
            db.history_playlists.push(parse_history_playlist_row(row)?);
        }
        PdbTableType::HistoryEntries => db.history_entries.push(parse_history_entry_row(row)?),
        PdbTableType::Artwork => db.artwork.push(parse_artwork_row(row)?),
        PdbTableType::MixerParams => db.mixer_params.push(RawRow {
            bytes: row.slice().to_vec(),
        }),
        PdbTableType::HotCueBankPoints => db.hot_cue_bank_points.push(RawRow {
            bytes: row.slice().to_vec(),
        }),
        PdbTableType::Columns => db.columns.push(parse_column_row(row)?),
        PdbTableType::Categories => db.categories.push(parse_category_row(row)?),
        PdbTableType::Sorts => db.sorts.push(parse_sort_row(row)?),
        PdbTableType::Properties => db.properties.push(parse_property_row(row)?),
    }
    Ok(())
}

impl ExportExtPdb {
    /// Parses a complete Pioneer `DeviceSQL` `exportExt.pdb` byte buffer (all 9 `DJED*` tables).
    ///
    /// # Errors
    /// Returns [`FormatError`] on malformed headers, out-of-bounds offsets, page cycles, or
    /// invalid `DeviceSQL` string encodings.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let header = parse_file_header(data)?;
        let mut db = Self {
            sequence: header.sequence,
            ..Self::default()
        };

        for &table in &header.tables {
            let Some(kind) = ExtPdbTableType::from_u32(table.table_type) else {
                continue;
            };
            visit_table_rows(data, table, |row| match kind {
                ExtPdbTableType::ContentOption => {
                    db.content_options.push(RawRow {
                        bytes: row.slice().to_vec(),
                    });
                    Ok(())
                }
                ExtPdbTableType::CueOption => {
                    db.cue_options.push(RawRow {
                        bytes: row.slice().to_vec(),
                    });
                    Ok(())
                }
                ExtPdbTableType::GeneralOption => {
                    db.general_options.push(RawRow {
                        bytes: row.slice().to_vec(),
                    });
                    Ok(())
                }
                ExtPdbTableType::MyTag => {
                    db.my_tags.push(parse_my_tag_row(row)?);
                    Ok(())
                }
                ExtPdbTableType::SongMyTag => {
                    db.song_my_tags.push(parse_song_my_tag_row(row)?);
                    Ok(())
                }
                ExtPdbTableType::History => {
                    db.histories.push(RawRow {
                        bytes: row.slice().to_vec(),
                    });
                    Ok(())
                }
                ExtPdbTableType::SongHistory => {
                    db.song_histories.push(RawRow {
                        bytes: row.slice().to_vec(),
                    });
                    Ok(())
                }
                ExtPdbTableType::DbPropertyOption => {
                    db.db_property_options
                        .push(parse_db_property_option_row(row)?);
                    Ok(())
                }
                ExtPdbTableType::RecommendLike => {
                    db.recommend_likes.push(RawRow {
                        bytes: row.slice().to_vec(),
                    });
                    Ok(())
                }
            })?;
        }

        Ok(db)
    }
}

fn parse_track_strings(page: &[u8], base: usize) -> Result<[String; 21]> {
    const CTX: &str = "DJDBCONTENT";
    let mut strings: [String; 21] = Default::default();
    for (i, dest) in strings.iter_mut().enumerate() {
        let rel = usize::from(read_u16_le(page, base + 0x5e + i * 2, CTX)?);
        let abs = base.checked_add(rel).ok_or(FormatError::InvalidLength {
            tag: CTX,
            length: u32::try_from(rel).unwrap_or(u32::MAX),
        })?;
        let (s, _) = if i == 0 {
            decode_isrc_string(page, abs)?
        } else {
            decode_devicesql_string(page, abs)?
        };
        *dest = s;
    }
    Ok(strings)
}

fn parse_track_row(row: PageRowRef<'_>) -> Result<TrackRow> {
    const CTX: &str = "DJDBCONTENT";
    let base = row.start;
    let p = row.page;
    let min_end = base.saturating_add(0x88);
    if min_end > p.len() {
        return Err(FormatError::UnexpectedEof {
            context: CTX,
            expected: min_end,
            actual: p.len(),
        });
    }

    let mut it = parse_track_strings(p, base)?.into_iter();
    let mut next_str = || it.next().unwrap_or_default();

    Ok(TrackRow {
        subtype: read_u16_le(p, base, CTX)?,
        bitmask: read_u32_le(p, base + 0x04, CTX)?,
        sample_rate: read_u32_le(p, base + 0x08, CTX)?,
        composer_id: read_u32_le(p, base + 0x0c, CTX)?,
        file_size: read_u32_le(p, base + 0x10, CTX)?,
        unknown_u2: read_u32_le(p, base + 0x14, CTX)?,
        unknown_u3: read_u16_le(p, base + 0x18, CTX)?,
        unknown_u4: read_u16_le(p, base + 0x1a, CTX)?,
        artwork_id: read_u32_le(p, base + 0x1c, CTX)?,
        key_id: read_u32_le(p, base + 0x20, CTX)?,
        original_artist_id: read_u32_le(p, base + 0x24, CTX)?,
        label_id: read_u32_le(p, base + 0x28, CTX)?,
        remixer_id: read_u32_le(p, base + 0x2c, CTX)?,
        bitrate: read_u32_le(p, base + 0x30, CTX)?,
        track_number: read_u32_le(p, base + 0x34, CTX)?,
        tempo: read_u32_le(p, base + 0x38, CTX)?,
        genre_id: read_u32_le(p, base + 0x3c, CTX)?,
        album_id: read_u32_le(p, base + 0x40, CTX)?,
        artist_id: read_u32_le(p, base + 0x44, CTX)?,
        id: read_u32_le(p, base + 0x48, CTX)?,
        disc_number: read_u16_le(p, base + 0x4c, CTX)?,
        play_count: read_u16_le(p, base + 0x4e, CTX)?,
        year: read_u16_le(p, base + 0x50, CTX)?,
        sample_depth: read_u16_le(p, base + 0x52, CTX)?,
        duration: read_u16_le(p, base + 0x54, CTX)?,
        unknown_u5: read_u16_le(p, base + 0x56, CTX)?,
        color_id: p[base + 0x58],
        rating: p[base + 0x59],
        file_type: read_u16_le(p, base + 0x5a, CTX)?,
        unknown_u6: read_u16_le(p, base + 0x5c, CTX)?,
        isrc: next_str(),
        lyricist: next_str(),
        unknown_string_2: next_str(),
        unknown_string_3: next_str(),
        unknown_string_4: next_str(),
        message: next_str(),
        kuvo_public: next_str(),
        autoload_hotcues: next_str(),
        unknown_string_8: next_str(),
        unknown_string_9: next_str(),
        date_added: next_str(),
        release_date: next_str(),
        mix_name: next_str(),
        unknown_string_13: next_str(),
        analyze_path: next_str(),
        analyze_date: next_str(),
        comment: next_str(),
        title: next_str(),
        unknown_string_18: next_str(),
        filename: next_str(),
        file_path: next_str(),
    })
}

fn parse_genre_row(row: PageRowRef<'_>) -> Result<GenreRow> {
    const CTX: &str = "DJDBGENRE";
    let id = read_u32_le(row.page, row.start, CTX)?;
    let (name, _) = decode_devicesql_string(row.page, row.start + 4)?;
    Ok(GenreRow { id, name })
}

fn parse_artist_row(row: PageRowRef<'_>) -> Result<ArtistRow> {
    const CTX: &str = "DJDBARTIST";
    let base = row.start;
    let p = row.page;
    let subtype = read_u16_le(p, base, CTX)?;
    let id = read_u32_le(p, base + 4, CTX)?;
    let name_ofs = if (subtype & 0x04) != 0 {
        usize::from(read_u16_le(p, base + 0x0a, CTX)?)
    } else {
        usize::from(read_u8(p, base + 0x09, CTX)?)
    };
    let abs = base
        .checked_add(name_ofs)
        .ok_or(FormatError::InvalidLength {
            tag: CTX,
            length: u32::try_from(name_ofs).unwrap_or(u32::MAX),
        })?;
    let (name, _) = decode_devicesql_string(p, abs)?;
    Ok(ArtistRow { id, name })
}

fn parse_album_row(row: PageRowRef<'_>) -> Result<AlbumRow> {
    const CTX: &str = "DJDBALBUM";
    let base = row.start;
    let p = row.page;
    let subtype = read_u16_le(p, base, CTX)?;
    let unknown1 = read_u32_le(p, base + 0x04, CTX)?;
    let artist_id = read_u32_le(p, base + 0x08, CTX)?;
    let id = read_u32_le(p, base + 0x0c, CTX)?;
    let unknown2 = read_u32_le(p, base + 0x10, CTX)?;
    let name_ofs = if (subtype & 0x04) != 0 {
        usize::from(read_u16_le(p, base + 0x16, CTX)?)
    } else {
        usize::from(read_u8(p, base + 0x15, CTX)?)
    };
    let abs = base
        .checked_add(name_ofs)
        .ok_or(FormatError::InvalidLength {
            tag: CTX,
            length: u32::try_from(name_ofs).unwrap_or(u32::MAX),
        })?;
    let (name, _) = decode_devicesql_string(p, abs)?;
    Ok(AlbumRow {
        id,
        artist_id,
        unknown1,
        unknown2,
        name,
    })
}

fn parse_label_row(row: PageRowRef<'_>) -> Result<LabelRow> {
    const CTX: &str = "DJDBLABEL";
    let id = read_u32_le(row.page, row.start, CTX)?;
    let (name, _) = decode_devicesql_string(row.page, row.start + 4)?;
    Ok(LabelRow { id, name })
}

fn parse_key_row(row: PageRowRef<'_>) -> Result<KeyRow> {
    const CTX: &str = "DJDBKEY";
    let id = read_u32_le(row.page, row.start, CTX)?;
    let id2 = read_u32_le(row.page, row.start + 4, CTX)?;
    let (name, _) = decode_devicesql_string(row.page, row.start + 8)?;
    Ok(KeyRow { id, id2, name })
}

fn parse_color_row(row: PageRowRef<'_>) -> Result<ColorRow> {
    const CTX: &str = "DJDBCOLOR";
    let base = row.start;
    let p = row.page;
    let unknown1 = read_u32_le(p, base, CTX)?;
    let unknown2 = read_u8(p, base + 4, CTX)?;
    let id = read_u16_le(p, base + 5, CTX)?;
    let unknown3 = read_u8(p, base + 7, CTX)?;
    let (name, _) = decode_devicesql_string(p, base + 8)?;
    Ok(ColorRow {
        id,
        unknown1,
        unknown2,
        unknown3,
        name,
    })
}

fn parse_playlist_tree_row(row: PageRowRef<'_>) -> Result<PlaylistTreeRow> {
    const CTX: &str = "DJDBPLAYLIST";
    let base = row.start;
    let p = row.page;
    let parent_id = read_u32_le(p, base, CTX)?;
    let unknown = read_u32_le(p, base + 0x04, CTX)?;
    let sort_order = read_u32_le(p, base + 0x08, CTX)?;
    let id = read_u32_le(p, base + 0x0c, CTX)?;
    let raw_is_folder = read_u32_le(p, base + 0x10, CTX)?;
    let (name, _) = decode_devicesql_string(p, base + 0x14)?;
    Ok(PlaylistTreeRow {
        parent_id,
        unknown,
        sort_order,
        id,
        is_folder: raw_is_folder != 0,
        name,
    })
}

fn parse_playlist_entry_row(row: PageRowRef<'_>) -> Result<PlaylistEntryRow> {
    const CTX: &str = "DJDBSONGPLAYLIST";
    let base = row.start;
    let p = row.page;
    Ok(PlaylistEntryRow {
        entry_index: read_u32_le(p, base, CTX)?,
        track_id: read_u32_le(p, base + 4, CTX)?,
        playlist_id: read_u32_le(p, base + 8, CTX)?,
    })
}

fn parse_history_playlist_row(row: PageRowRef<'_>) -> Result<HistoryPlaylistRow> {
    const CTX: &str = "DJDBHISTORY";
    let id = read_u32_le(row.page, row.start, CTX)?;
    let (name, _) = decode_devicesql_string(row.page, row.start + 4)?;
    Ok(HistoryPlaylistRow { id, name })
}

fn parse_history_entry_row(row: PageRowRef<'_>) -> Result<HistoryEntryRow> {
    const CTX: &str = "DJDBSONGHISTORY";
    let base = row.start;
    let p = row.page;
    Ok(HistoryEntryRow {
        track_id: read_u32_le(p, base, CTX)?,
        playlist_id: read_u32_le(p, base + 4, CTX)?,
        entry_index: read_u32_le(p, base + 8, CTX)?,
    })
}

fn parse_artwork_row(row: PageRowRef<'_>) -> Result<ArtworkRow> {
    const CTX: &str = "DJDBIMAGE";
    let id = read_u32_le(row.page, row.start, CTX)?;
    let (path, _) = decode_devicesql_string(row.page, row.start + 4)?;
    Ok(ArtworkRow { id, path })
}

fn parse_column_row(row: PageRowRef<'_>) -> Result<ColumnRow> {
    const CTX: &str = "DJDBMENUITEMS";
    let base = row.start;
    let p = row.page;
    let id = read_u16_le(p, base, CTX)?;
    let sort_key = read_u16_le(p, base + 2, CTX)?;
    let (name, _) = decode_devicesql_string(p, base + 4)?;
    Ok(ColumnRow { id, sort_key, name })
}

fn parse_category_row(row: PageRowRef<'_>) -> Result<CategoryRow> {
    const CTX: &str = "DJDBCATEGORY";
    let base = row.start;
    let p = row.page;
    Ok(CategoryRow {
        menu_item_id: read_u16_le(p, base, CTX)?,
        seq: read_u16_le(p, base + 2, CTX)?,
        flags: read_u16_le(p, base + 4, CTX)?,
        unknown: read_u16_le(p, base + 6, CTX)?,
    })
}

fn parse_sort_row(row: PageRowRef<'_>) -> Result<SortRow> {
    const CTX: &str = "DJDBSORT";
    let base = row.start;
    let p = row.page;
    Ok(SortRow {
        menu_item_id: read_u16_le(p, base, CTX)?,
        seq: read_u16_le(p, base + 2, CTX)?,
        enabled: read_u16_le(p, base + 4, CTX)?,
        unknown: read_u16_le(p, base + 6, CTX)?,
    })
}

fn parse_property_row(row: PageRowRef<'_>) -> Result<PropertyRow> {
    const CTX: &str = "DJDBPROPERTY";
    let base = row.start;
    let p = row.page;
    let subtype = read_u16_le(p, base, CTX)?;
    let number_of_contents = read_u32_le(p, base + 0x04, CTX)?;
    let background_color = read_u32_le(p, base + 0x08, CTX)?;
    let (date_created, consumed) = decode_devicesql_string(p, base + 0x0c)?;
    let ofs_pos = base + 0x0c + consumed;

    let (ver_ofs, name_ofs) = if (subtype & 0x04) != 0 {
        let aligned = ofs_pos + ((ofs_pos - base) & 1);
        (
            usize::from(read_u16_le(p, aligned, CTX)?),
            usize::from(read_u16_le(p, aligned + 2, CTX)?),
        )
    } else {
        (
            usize::from(read_u8(p, ofs_pos, CTX)?),
            usize::from(read_u8(p, ofs_pos + 1, CTX)?),
        )
    };

    let (db_version, _) = decode_devicesql_string(
        p,
        base.checked_add(ver_ofs)
            .ok_or(FormatError::InvalidLength {
                tag: CTX,
                length: u32::try_from(ver_ofs).unwrap_or(u32::MAX),
            })?,
    )?;
    let (device_name, _) = decode_devicesql_string(
        p,
        base.checked_add(name_ofs)
            .ok_or(FormatError::InvalidLength {
                tag: CTX,
                length: u32::try_from(name_ofs).unwrap_or(u32::MAX),
            })?,
    )?;

    Ok(PropertyRow {
        number_of_contents,
        background_color,
        date_created,
        db_version,
        device_name,
    })
}

fn parse_my_tag_row(row: PageRowRef<'_>) -> Result<MyTagRow> {
    const CTX: &str = "DJEDMYTAG";
    let base = row.start;
    let p = row.page;
    let subtype = read_u16_le(p, base, CTX)?;
    let unknown1 = read_u32_le(p, base + 0x04, CTX)?;
    let unknown2 = read_u32_le(p, base + 0x08, CTX)?;
    let parent_id = read_u32_le(p, base + 0x0c, CTX)?;
    let sort_order = read_u32_le(p, base + 0x10, CTX)?;
    let id = read_u32_le(p, base + 0x14, CTX)?;
    let attribute = read_u32_le(p, base + 0x18, CTX)?;

    let (name_ofs, extra_ofs) = if (subtype & 0x04) != 0 {
        (
            usize::from(read_u16_le(p, base + 0x1e, CTX)?),
            usize::from(read_u16_le(p, base + 0x20, CTX)?),
        )
    } else {
        (
            usize::from(read_u8(p, base + 0x1d, CTX)?),
            usize::from(read_u8(p, base + 0x1e, CTX)?),
        )
    };

    let (name, _) = decode_devicesql_string(
        p,
        base.checked_add(name_ofs)
            .ok_or(FormatError::InvalidLength {
                tag: CTX,
                length: u32::try_from(name_ofs).unwrap_or(u32::MAX),
            })?,
    )?;
    let (extra, _) = decode_devicesql_string(
        p,
        base.checked_add(extra_ofs)
            .ok_or(FormatError::InvalidLength {
                tag: CTX,
                length: u32::try_from(extra_ofs).unwrap_or(u32::MAX),
            })?,
    )?;

    Ok(MyTagRow {
        unknown1,
        unknown2,
        parent_id,
        sort_order,
        id,
        attribute,
        name,
        extra,
    })
}

fn parse_song_my_tag_row(row: PageRowRef<'_>) -> Result<SongMyTagRow> {
    const CTX: &str = "DJEDSONGMYTAG";
    let base = row.start;
    let p = row.page;
    Ok(SongMyTagRow {
        track_id: read_u32_le(p, base, CTX)?,
        tag_id: read_u32_le(p, base + 4, CTX)?,
        unknown: read_u32_le(p, base + 8, CTX)?,
    })
}

fn parse_db_property_option_row(row: PageRowRef<'_>) -> Result<DbPropertyOptionRow> {
    const CTX: &str = "DJEDDBPROPERTYOPTION";
    let base = row.start;
    let p = row.page;
    let subtype = read_u16_le(p, base, CTX)?;
    let mut unknown = [0_u32; 5];
    for (i, slot) in unknown.iter_mut().enumerate() {
        *slot = read_u32_le(p, base + 0x04 + i * 4, CTX)?;
    }
    let my_tag_master_db_id = read_u32_le(p, base + 0x18, CTX)?;

    let mut offsets = [0_usize; 5];
    if (subtype & 0x04) != 0 {
        for (i, ofs) in offsets.iter_mut().enumerate() {
            *ofs = usize::from(read_u16_le(p, base + 0x1e + i * 2, CTX)?);
        }
    } else {
        for (i, ofs) in offsets.iter_mut().enumerate() {
            *ofs = usize::from(read_u8(p, base + 0x1d + i, CTX)?);
        }
    }

    let mut options: [String; 5] = Default::default();
    for (i, opt) in options.iter_mut().enumerate() {
        let abs = base
            .checked_add(offsets[i])
            .ok_or(FormatError::InvalidLength {
                tag: CTX,
                length: u32::try_from(offsets[i]).unwrap_or(u32::MAX),
            })?;
        let (s, _) = decode_devicesql_string(p, abs)?;
        *opt = s;
    }

    Ok(DbPropertyOptionRow {
        unknown,
        my_tag_master_db_id,
        options,
    })
}

#[inline]
fn read_u8(buf: &[u8], offset: usize, context: &'static str) -> Result<u8> {
    buf.get(offset).copied().ok_or(FormatError::UnexpectedEof {
        context,
        expected: offset.saturating_add(1),
        actual: buf.len(),
    })
}
