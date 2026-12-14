//! High-speed in-RAM page writers for `export.pdb` (20 `DJDB*` tables) and `exportExt.pdb`
//! (9 `DJED*` tables).

use crate::{FormatError, Result};

use super::page::PdbPageBuilder;
use super::string::{encode_devicesql_string, encode_isrc_string, encode_utf16le_string};
use super::types::{
    AlbumRow, ArtistRow, ArtworkRow, CategoryRow, ColorRow, ColumnRow, DbPropertyOptionRow,
    EXPORT_EXT_PDB_TABLE_COUNT, EXPORT_PDB_TABLE_COUNT, ExportExtPdb, ExportPdb, ExtPdbTableType,
    GenreRow, HistoryEntryRow, HistoryPlaylistRow, KeyRow, LabelRow, MyTagRow, PdbTableType,
    PlaylistEntryRow, PlaylistTreeRow, PropertyRow, RawRow, SongMyTagRow, SortRow, TrackRow,
};

impl ExportPdb {
    /// Assembles this `ExportPdb` into a complete contiguous 4,096-byte-framed `DeviceSQL`
    /// `export.pdb` byte buffer in RAM (all 20 `DJDB*` tables).
    ///
    /// # Errors
    /// Returns [`FormatError`] if any row or string exceeds `DeviceSQL` page or `u16` offset limits.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let est_data_pages = self.tracks.len() / 7
            + self.artists.len() / 64
            + self.albums.len() / 56
            + self.artwork.len() / 96
            + self.playlist_entries.len() / 240
            + self.labels.len() / 80
            + 24;

        let mut b =
            PdbPageBuilder::with_capacity(EXPORT_PDB_TABLE_COUNT, self.sequence, est_data_pages);

        self.write_primary_tables(&mut b)?;
        self.write_secondary_tables(&mut b)?;
        Ok(b.finish())
    }

    fn write_primary_tables(&self, b: &mut PdbPageBuilder) -> Result<()> {
        b.write_table(
            PdbTableType::Tracks as u32,
            true,
            &self.tracks,
            encode_track_row,
        )?;
        b.write_table(
            PdbTableType::Genres as u32,
            false,
            &self.genres,
            encode_genre_row,
        )?;
        b.write_table(
            PdbTableType::Artists as u32,
            true,
            &self.artists,
            encode_artist_row,
        )?;
        b.write_table(
            PdbTableType::Albums as u32,
            true,
            &self.albums,
            encode_album_row,
        )?;
        b.write_table(
            PdbTableType::Labels as u32,
            false,
            &self.labels,
            encode_label_row,
        )?;
        b.write_table(PdbTableType::Keys as u32, false, &self.keys, encode_key_row)?;
        b.write_table(
            PdbTableType::Colors as u32,
            false,
            &self.colors,
            encode_color_row,
        )?;
        b.write_table(
            PdbTableType::PlaylistTree as u32,
            false,
            &self.playlist_tree,
            encode_playlist_tree_row,
        )?;
        b.write_table(
            PdbTableType::PlaylistEntries as u32,
            false,
            &self.playlist_entries,
            |r, out| {
                encode_playlist_entry_row(r, out);
                Ok(())
            },
        )?;
        b.write_table(
            PdbTableType::HotCueBanklist as u32,
            false,
            &self.hot_cue_banklists,
            |r, out| {
                encode_raw_row(r, out);
                Ok(())
            },
        )?;
        Ok(())
    }

    fn write_secondary_tables(&self, b: &mut PdbPageBuilder) -> Result<()> {
        b.write_table(
            PdbTableType::HotCueBanklistEntries as u32,
            false,
            &self.hot_cue_banklist_entries,
            |r, out| {
                encode_raw_row(r, out);
                Ok(())
            },
        )?;
        b.write_table(
            PdbTableType::HistoryPlaylists as u32,
            false,
            &self.history_playlists,
            encode_history_playlist_row,
        )?;
        b.write_table(
            PdbTableType::HistoryEntries as u32,
            false,
            &self.history_entries,
            |r, out| {
                encode_history_entry_row(r, out);
                Ok(())
            },
        )?;
        b.write_table(
            PdbTableType::Artwork as u32,
            false,
            &self.artwork,
            encode_artwork_row,
        )?;
        b.write_table(
            PdbTableType::MixerParams as u32,
            false,
            &self.mixer_params,
            |r, out| {
                encode_raw_row(r, out);
                Ok(())
            },
        )?;
        b.write_table(
            PdbTableType::HotCueBankPoints as u32,
            false,
            &self.hot_cue_bank_points,
            |r, out| {
                encode_raw_row(r, out);
                Ok(())
            },
        )?;
        b.write_table(
            PdbTableType::Columns as u32,
            false,
            &self.columns,
            encode_column_row,
        )?;
        b.write_table(
            PdbTableType::Categories as u32,
            false,
            &self.categories,
            |r, out| {
                encode_category_row(r, out);
                Ok(())
            },
        )?;
        b.write_table(PdbTableType::Sorts as u32, false, &self.sorts, |r, out| {
            encode_sort_row(r, out);
            Ok(())
        })?;
        b.write_table(
            PdbTableType::Properties as u32,
            true,
            &self.properties,
            encode_property_row,
        )?;
        Ok(())
    }
}

impl ExportExtPdb {
    /// Assembles this `ExportExtPdb` into a complete contiguous 4,096-byte-framed `DeviceSQL`
    /// `exportExt.pdb` byte buffer in RAM (all 9 `DJED*` tables).
    ///
    /// # Errors
    /// Returns [`FormatError`] if any row or string exceeds `DeviceSQL` page or `u16` offset limits.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let est_data_pages = self.my_tags.len() / 48 + self.song_my_tags.len() / 240 + 8;
        let mut builder = PdbPageBuilder::with_capacity(
            EXPORT_EXT_PDB_TABLE_COUNT,
            self.sequence,
            est_data_pages,
        );

        builder.write_table(
            ExtPdbTableType::ContentOption as u32,
            false,
            &self.content_options,
            |r, out| {
                encode_raw_row(r, out);
                Ok(())
            },
        )?;
        builder.write_table(
            ExtPdbTableType::CueOption as u32,
            false,
            &self.cue_options,
            |r, out| {
                encode_raw_row(r, out);
                Ok(())
            },
        )?;
        builder.write_table(
            ExtPdbTableType::GeneralOption as u32,
            false,
            &self.general_options,
            |r, out| {
                encode_raw_row(r, out);
                Ok(())
            },
        )?;
        builder.write_table(
            ExtPdbTableType::MyTag as u32,
            true,
            &self.my_tags,
            encode_my_tag_row,
        )?;
        builder.write_table(
            ExtPdbTableType::SongMyTag as u32,
            false,
            &self.song_my_tags,
            |r, out| {
                encode_song_my_tag_row(r, out);
                Ok(())
            },
        )?;
        builder.write_table(
            ExtPdbTableType::History as u32,
            false,
            &self.histories,
            |r, out| {
                encode_raw_row(r, out);
                Ok(())
            },
        )?;
        builder.write_table(
            ExtPdbTableType::SongHistory as u32,
            false,
            &self.song_histories,
            |r, out| {
                encode_raw_row(r, out);
                Ok(())
            },
        )?;
        builder.write_table(
            ExtPdbTableType::DbPropertyOption as u32,
            true,
            &self.db_property_options,
            encode_db_property_option_row,
        )?;
        builder.write_table(
            ExtPdbTableType::RecommendLike as u32,
            false,
            &self.recommend_likes,
            |r, out| {
                encode_raw_row(r, out);
                Ok(())
            },
        )?;

        Ok(builder.finish())
    }
}

fn encode_raw_row(row: &RawRow, out: &mut Vec<u8>) {
    out.extend_from_slice(&row.bytes);
}

fn encode_track_row(row: &TrackRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    // 94-byte fixed header (`0x00..0x5e`)
    out.extend_from_slice(&row.subtype.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes()); // index_shift patched by PdbPageBuilder
    out.extend_from_slice(&row.bitmask.to_le_bytes());
    out.extend_from_slice(&row.sample_rate.to_le_bytes());
    out.extend_from_slice(&row.composer_id.to_le_bytes());
    out.extend_from_slice(&row.file_size.to_le_bytes());
    out.extend_from_slice(&row.unknown_u2.to_le_bytes());
    out.extend_from_slice(&row.unknown_u3.to_le_bytes());
    out.extend_from_slice(&row.unknown_u4.to_le_bytes());
    out.extend_from_slice(&row.artwork_id.to_le_bytes());
    out.extend_from_slice(&row.key_id.to_le_bytes());
    out.extend_from_slice(&row.original_artist_id.to_le_bytes());
    out.extend_from_slice(&row.label_id.to_le_bytes());
    out.extend_from_slice(&row.remixer_id.to_le_bytes());
    out.extend_from_slice(&row.bitrate.to_le_bytes());
    out.extend_from_slice(&row.track_number.to_le_bytes());
    out.extend_from_slice(&row.tempo.to_le_bytes());
    out.extend_from_slice(&row.genre_id.to_le_bytes());
    out.extend_from_slice(&row.album_id.to_le_bytes());
    out.extend_from_slice(&row.artist_id.to_le_bytes());
    out.extend_from_slice(&row.id.to_le_bytes());
    out.extend_from_slice(&row.disc_number.to_le_bytes());
    out.extend_from_slice(&row.play_count.to_le_bytes());
    out.extend_from_slice(&row.year.to_le_bytes());
    out.extend_from_slice(&row.sample_depth.to_le_bytes());
    out.extend_from_slice(&row.duration.to_le_bytes());
    out.extend_from_slice(&row.unknown_u5.to_le_bytes());
    out.push(row.color_id);
    out.push(row.rating);
    out.extend_from_slice(&row.file_type.to_le_bytes());
    out.extend_from_slice(&row.unknown_u6.to_le_bytes());

    // Reserve 21 `u16` string offset slots (`0x5e..0x88`).
    let slots_start = out.len();
    out.resize(slots_start + 42, 0);

    let slot_values: [&str; 21] = [
        &row.isrc,
        &row.lyricist,
        &row.unknown_string_2,
        &row.unknown_string_3,
        &row.unknown_string_4,
        &row.message,
        &row.kuvo_public,
        &row.autoload_hotcues,
        &row.unknown_string_8,
        &row.unknown_string_9,
        &row.date_added,
        &row.release_date,
        &row.mix_name,
        &row.unknown_string_13,
        &row.analyze_path,
        &row.analyze_date,
        &row.comment,
        &row.title,
        &row.unknown_string_18,
        &row.filename,
        &row.file_path,
    ];

    for (i, &text) in slot_values.iter().enumerate() {
        let rel_ofs = if i == 0 {
            encode_isrc_string(out, base, text)?
        } else {
            encode_devicesql_string(out, base, text)?
        };
        let ofs_u16 = u16::try_from(rel_ofs).map_err(|_| FormatError::InvalidLength {
            tag: "DJDBCONTENT string offset",
            length: u32::try_from(rel_ofs).unwrap_or(u32::MAX),
        })?;
        let slot_pos = slots_start + i * 2;
        out[slot_pos..slot_pos + 2].copy_from_slice(&ofs_u16.to_le_bytes());
    }

    Ok(())
}

fn encode_genre_row(row: &GenreRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&row.id.to_le_bytes());
    encode_devicesql_string(out, base, &row.name)?;
    Ok(())
}

fn encode_artist_row(row: &ArtistRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&0x0060_u16.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes()); // index_shift patched
    out.extend_from_slice(&row.id.to_le_bytes());
    out.push(0x03);
    out.push(0x0a); // name_ofs patched below (0x0a for short ASCII, 0x0c for 4B-aligned long)
    let rel_ofs = encode_devicesql_string(out, base, &row.name)?;
    let ofs_u8 = u8::try_from(rel_ofs).map_err(|_| FormatError::InvalidLength {
        tag: "DJDBARTIST name offset",
        length: u32::try_from(rel_ofs).unwrap_or(u32::MAX),
    })?;
    out[base + 0x09] = ofs_u8;
    Ok(())
}

fn encode_album_row(row: &AlbumRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&0x0080_u16.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes()); // index_shift patched
    out.extend_from_slice(&row.unknown1.to_le_bytes());
    out.extend_from_slice(&row.artist_id.to_le_bytes());
    out.extend_from_slice(&row.id.to_le_bytes());
    out.extend_from_slice(&row.unknown2.to_le_bytes());
    out.push(0x03);
    out.push(0x16); // name_ofs patched below (0x16 for short ASCII, 0x18 for 4B-aligned long)
    let rel_ofs = encode_devicesql_string(out, base, &row.name)?;
    let ofs_u8 = u8::try_from(rel_ofs).map_err(|_| FormatError::InvalidLength {
        tag: "DJDBALBUM name offset",
        length: u32::try_from(rel_ofs).unwrap_or(u32::MAX),
    })?;
    out[base + 0x15] = ofs_u8;
    Ok(())
}

fn encode_label_row(row: &LabelRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&row.id.to_le_bytes());
    encode_devicesql_string(out, base, &row.name)?;
    Ok(())
}

fn encode_key_row(row: &KeyRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&row.id.to_le_bytes());
    out.extend_from_slice(&row.id2.to_le_bytes());
    encode_devicesql_string(out, base, &row.name)?;
    Ok(())
}

fn encode_color_row(row: &ColorRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&row.unknown1.to_le_bytes());
    out.push(row.unknown2);
    out.extend_from_slice(&row.id.to_le_bytes());
    out.push(row.unknown3);
    encode_devicesql_string(out, base, &row.name)?;
    Ok(())
}

fn encode_playlist_tree_row(row: &PlaylistTreeRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&row.parent_id.to_le_bytes());
    out.extend_from_slice(&row.unknown.to_le_bytes());
    out.extend_from_slice(&row.sort_order.to_le_bytes());
    out.extend_from_slice(&row.id.to_le_bytes());
    let is_folder_u32: u32 = u32::from(row.is_folder);
    out.extend_from_slice(&is_folder_u32.to_le_bytes());
    encode_devicesql_string(out, base, &row.name)?;
    Ok(())
}

fn encode_playlist_entry_row(row: &PlaylistEntryRow, out: &mut Vec<u8>) {
    out.extend_from_slice(&row.entry_index.to_le_bytes());
    out.extend_from_slice(&row.track_id.to_le_bytes());
    out.extend_from_slice(&row.playlist_id.to_le_bytes());
}

fn encode_history_playlist_row(row: &HistoryPlaylistRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&row.id.to_le_bytes());
    encode_devicesql_string(out, base, &row.name)?;
    Ok(())
}

fn encode_history_entry_row(row: &HistoryEntryRow, out: &mut Vec<u8>) {
    out.extend_from_slice(&row.track_id.to_le_bytes());
    out.extend_from_slice(&row.playlist_id.to_le_bytes());
    out.extend_from_slice(&row.entry_index.to_le_bytes());
}

fn encode_artwork_row(row: &ArtworkRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&row.id.to_le_bytes());
    encode_devicesql_string(out, base, &row.path)?;
    Ok(())
}

fn encode_column_row(row: &ColumnRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&row.id.to_le_bytes());
    out.extend_from_slice(&row.sort_key.to_le_bytes());
    // DJDBMENUITEMS always uses UTF-16LE `0x90` encoding (matching rekordbox).
    encode_utf16le_string(out, base, &row.name)?;
    Ok(())
}

fn encode_category_row(row: &CategoryRow, out: &mut Vec<u8>) {
    out.extend_from_slice(&row.menu_item_id.to_le_bytes());
    out.extend_from_slice(&row.seq.to_le_bytes());
    out.extend_from_slice(&row.flags.to_le_bytes());
    out.extend_from_slice(&row.unknown.to_le_bytes());
}

fn encode_sort_row(row: &SortRow, out: &mut Vec<u8>) {
    out.extend_from_slice(&row.menu_item_id.to_le_bytes());
    out.extend_from_slice(&row.seq.to_le_bytes());
    out.extend_from_slice(&row.enabled.to_le_bytes());
    out.extend_from_slice(&row.unknown.to_le_bytes());
}

fn encode_property_row(row: &PropertyRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    // Try compact `0x0280` (8-bit offsets) first.
    out.extend_from_slice(&0x0280_u16.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes()); // index_shift patched
    out.extend_from_slice(&row.number_of_contents.to_le_bytes());
    out.extend_from_slice(&row.background_color.to_le_bytes());
    encode_devicesql_string(out, base, &row.date_created)?;
    let ofs_pos = out.len();
    out.push(0);
    out.push(0);
    let ver_ofs = encode_devicesql_string(out, base, &row.db_version)?;
    let name_ofs = encode_devicesql_string(out, base, &row.device_name)?;

    if let (Ok(v8), Ok(n8)) = (u8::try_from(ver_ofs), u8::try_from(name_ofs)) {
        out[ofs_pos] = v8;
        out[ofs_pos + 1] = n8;
        return Ok(());
    }

    // Fallback to `0x0284` (16-bit offsets) for unusually long strings.
    out.truncate(base);
    out.extend_from_slice(&0x0284_u16.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&row.number_of_contents.to_le_bytes());
    out.extend_from_slice(&row.background_color.to_le_bytes());
    encode_devicesql_string(out, base, &row.date_created)?;
    if ((out.len() - base) & 1) != 0 {
        out.push(0);
    }
    let ofs16_pos = out.len();
    out.extend_from_slice(&[0; 4]);
    let ver_ofs = encode_devicesql_string(out, base, &row.db_version)?;
    let name_ofs = encode_devicesql_string(out, base, &row.device_name)?;
    let v16 = u16::try_from(ver_ofs).map_err(|_| FormatError::InvalidLength {
        tag: "DJDBPROPERTY offset",
        length: u32::try_from(ver_ofs).unwrap_or(u32::MAX),
    })?;
    let n16 = u16::try_from(name_ofs).map_err(|_| FormatError::InvalidLength {
        tag: "DJDBPROPERTY offset",
        length: u32::try_from(name_ofs).unwrap_or(u32::MAX),
    })?;
    out[ofs16_pos..ofs16_pos + 2].copy_from_slice(&v16.to_le_bytes());
    out[ofs16_pos + 2..ofs16_pos + 4].copy_from_slice(&n16.to_le_bytes());
    Ok(())
}

fn encode_my_tag_row(row: &MyTagRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&0x0680_u16.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&row.unknown1.to_le_bytes());
    out.extend_from_slice(&row.unknown2.to_le_bytes());
    out.extend_from_slice(&row.parent_id.to_le_bytes());
    out.extend_from_slice(&row.sort_order.to_le_bytes());
    out.extend_from_slice(&row.id.to_le_bytes());
    out.extend_from_slice(&row.attribute.to_le_bytes());
    out.push(0x03);
    out.push(0);
    out.push(0);
    let name_ofs = encode_devicesql_string(out, base, &row.name)?;
    let extra_ofs = encode_devicesql_string(out, base, &row.extra)?;

    if let (Ok(n8), Ok(e8)) = (u8::try_from(name_ofs), u8::try_from(extra_ofs)) {
        out[base + 0x1d] = n8;
        out[base + 0x1e] = e8;
        return Ok(());
    }

    // Fallback to `0x0684` (16-bit offsets).
    out.truncate(base);
    out.extend_from_slice(&0x0684_u16.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&row.unknown1.to_le_bytes());
    out.extend_from_slice(&row.unknown2.to_le_bytes());
    out.extend_from_slice(&row.parent_id.to_le_bytes());
    out.extend_from_slice(&row.sort_order.to_le_bytes());
    out.extend_from_slice(&row.id.to_le_bytes());
    out.extend_from_slice(&row.attribute.to_le_bytes());
    out.push(0x03);
    out.push(0x00);
    out.extend_from_slice(&[0; 4]);
    let name_ofs = encode_devicesql_string(out, base, &row.name)?;
    let extra_ofs = encode_devicesql_string(out, base, &row.extra)?;
    let n16 = u16::try_from(name_ofs).map_err(|_| FormatError::InvalidLength {
        tag: "DJEDMYTAG offset",
        length: u32::try_from(name_ofs).unwrap_or(u32::MAX),
    })?;
    let e16 = u16::try_from(extra_ofs).map_err(|_| FormatError::InvalidLength {
        tag: "DJEDMYTAG offset",
        length: u32::try_from(extra_ofs).unwrap_or(u32::MAX),
    })?;
    out[base + 0x1e..base + 0x20].copy_from_slice(&n16.to_le_bytes());
    out[base + 0x20..base + 0x22].copy_from_slice(&e16.to_le_bytes());
    Ok(())
}

fn encode_song_my_tag_row(row: &SongMyTagRow, out: &mut Vec<u8>) {
    out.extend_from_slice(&row.track_id.to_le_bytes());
    out.extend_from_slice(&row.tag_id.to_le_bytes());
    out.extend_from_slice(&row.unknown.to_le_bytes());
}

fn encode_db_property_option_row(row: &DbPropertyOptionRow, out: &mut Vec<u8>) -> Result<()> {
    let base = out.len();
    out.extend_from_slice(&0x0700_u16.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    for &u in &row.unknown {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out.extend_from_slice(&row.my_tag_master_db_id.to_le_bytes());
    out.push(0x03);
    out.extend_from_slice(&[0; 5]);

    let mut offsets = [0_usize; 5];
    for (i, opt) in row.options.iter().enumerate() {
        offsets[i] = encode_devicesql_string(out, base, opt)?;
    }
    if offsets.iter().all(|&o| u8::try_from(o).is_ok()) {
        for (i, &o) in offsets.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            {
                out[base + 0x1d + i] = o as u8;
            }
        }
        return Ok(());
    }

    // Fallback to `0x0704` (16-bit offsets).
    out.truncate(base);
    out.extend_from_slice(&0x0704_u16.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    for &u in &row.unknown {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out.extend_from_slice(&row.my_tag_master_db_id.to_le_bytes());
    out.push(0x03);
    out.push(0x00);
    out.extend_from_slice(&[0; 10]);
    for (i, opt) in row.options.iter().enumerate() {
        let rel = encode_devicesql_string(out, base, opt)?;
        let o16 = u16::try_from(rel).map_err(|_| FormatError::InvalidLength {
            tag: "DJEDDBPROPERTYOPTION offset",
            length: u32::try_from(rel).unwrap_or(u32::MAX),
        })?;
        let pos = base + 0x1e + i * 2;
        out[pos..pos + 2].copy_from_slice(&o16.to_le_bytes());
    }
    Ok(())
}
