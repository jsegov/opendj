//! 100% in-RAM `DeviceSQL` (`export.pdb` + `exportExt.pdb`) and settings builder.
//!
//! Assembles all 20 `DJDB*` tables in `export.pdb`, all 9 `DJED*` tables in `exportExt.pdb`,
//! and hardware settings files (`*SETTING*.DAT`, `RBFLTR.DAT`, `djprofile.nxs`) entirely in
//! memory with zero random USB I/O (<150 ms for 10,000 tracks).

use std::collections::{HashMap, HashSet};

use opendj_core::{KeyNotation, PlaylistNode, TrackId, TrackMetadata};
use opendj_formats::paths::legacy_artwork_path;
use opendj_formats::pdb::{
    AlbumRow, ArtistRow, ArtworkRow, CategoryRow, ColumnRow, DbPropertyOptionRow, ExportExtPdb,
    ExportPdb, GenreRow, KeyRow, LabelRow, PlaylistEntryRow, PlaylistTreeRow, PropertyRow, SortRow,
    TrackRow,
};
use opendj_formats::settings::DjProfile;

use crate::error::{ExportConfig, Result};
use crate::manifest::ANLZ_FLAG_DAT;

/// Lightweight borrowed view of one track for zero-copy in-RAM `export.pdb` assembly.
#[derive(Debug, Clone, Copy)]
pub struct PdbTrackInput<'a> {
    /// Stable local track UUID (used to map playlist entries to `pdb_track_id`).
    pub track_uuid: TrackId,
    /// Assigned 1-based `DJDBCONTENT.id`.
    pub pdb_track_id: u32,
    /// Core track metadata (title, artist, album, genre, label, key, BPM, ISRC, etc.).
    pub metadata: &'a TrackMetadata,
    /// Sanitized `<= 48`-char exported audio filename.
    pub exported_filename: &'a str,
    /// Sanitized drive-relative audio path (`"/Contents/<Artist>/<Album>/<File>"`).
    pub exported_audio_path: &'a str,
    /// Drive-relative `ANLZxxxx.DAT` path (empty if no `.DAT` was exported).
    pub analyze_dat_path: &'a str,
    /// Assigned 1-based `DJDBIMAGE.id` (`0` = no artwork).
    pub artwork_id: u32,
    /// Actual exported audio file size in bytes.
    pub file_size_bytes: u64,
}

/// Complete input parameters for [`build_device_databases`].
#[derive(Debug, Clone, Copy)]
pub struct PdbBuildInput<'a> {
    /// Tracks to write into `DJDBCONTENT`.
    pub tracks: &'a [PdbTrackInput<'a>],
    /// Already-split playlist hierarchy (`<= 1,000` tracks per leaf playlist).
    pub playlists: &'a [PlaylistNode],
    /// Monotonic `DeviceSQL` sequence counter stored in Page 0.
    pub sequence: u32,
    /// Device label stored in `DJDBPROPERTY.device_name`.
    pub device_name: &'a str,
    /// ISO-8601 `YYYY-MM-DD` date string stored in `DJDBPROPERTY.date_created` & `analyze_date`.
    pub date_created: &'a str,
    /// Musical key notation for `DJDBKEY` rows.
    pub key_notation: KeyNotation,
    /// Optional pre-existing `export.pdb` to merge into under `ReconcilePolicy::MergeExisting`.
    pub merge_base: Option<&'a ExportPdb>,
    /// Optional pre-existing `exportExt.pdb` to preserve under `ReconcilePolicy::MergeExisting`.
    pub merge_ext_base: Option<&'a ExportExtPdb>,
}

/// Complete in-RAM serialized `export.pdb` and `exportExt.pdb` output.
#[derive(Debug, Clone)]
pub struct BuiltDeviceDatabases {
    /// Structured `export.pdb` (20 `DJDB*` tables).
    pub export_pdb: ExportPdb,
    /// Structured `exportExt.pdb` (9 `DJED*` tables).
    pub export_ext_pdb: ExportExtPdb,
    /// Complete contiguous 4,096-byte-framed `export.pdb` byte buffer ready to stream once.
    pub export_pdb_bytes: Vec<u8>,
    /// Complete contiguous 4,096-byte-framed `exportExt.pdb` byte buffer ready to stream once.
    pub export_ext_pdb_bytes: Vec<u8>,
    /// Number of existing tracks preserved from `merge_base` (if any).
    pub preserved_existing_tracks: usize,
    /// Total leaf playlists present in `export_pdb.playlist_tree`.
    pub total_leaf_playlists: usize,
}

/// Complete in-RAM serialized hardware settings files written alongside `export.pdb`.
#[derive(Debug, Clone)]
pub struct SerializedSettingsBundle {
    /// `PIONEER/DEVSETTING.DAT` (140 B, CRC-16-XMODEM).
    pub dev_setting: Vec<u8>,
    /// `PIONEER/MYSETTING.DAT` (148 B, CRC-16-XMODEM).
    pub my_setting: Vec<u8>,
    /// `PIONEER/MYSETTING2.DAT` (148 B, CRC-16-XMODEM).
    pub my_setting2: Vec<u8>,
    /// `PIONEER/DJMMYSETTING.DAT` (160 B, full-prefix CRC-16-XMODEM).
    pub djm_setting: Vec<u8>,
    /// `PIONEER/rekordbox/RBFLTR.DAT` (big-endian `FMAI`/`FCND`).
    pub rb_fltr: Vec<u8>,
    /// `PIONEER/djprofile.nxs` (160 B).
    pub dj_profile: Vec<u8>,
}

impl SerializedSettingsBundle {
    /// Serializes all Pioneer device settings, track filter, and DJ profile files in RAM.
    ///
    /// # Errors
    /// Returns [`crate::ExportError::Format`] if any settings header or username exceeds wire bounds.
    pub fn from_config(config: &ExportConfig) -> Result<Self> {
        let profile = DjProfile {
            prefix: [0; 32],
            username: config.dj_username.clone(),
        };
        Ok(Self {
            dev_setting: config.dev_setting.to_bytes()?,
            my_setting: config.my_setting.to_bytes()?,
            my_setting2: config.my_setting2.to_bytes()?,
            djm_setting: config.djm_setting.to_bytes()?,
            rb_fltr: config.rb_fltr.to_bytes()?,
            dj_profile: profile.to_bytes()?,
        })
    }

    /// Total serialized byte length across all 6 settings files.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        let sum = self.dev_setting.len()
            + self.my_setting.len()
            + self.my_setting2.len()
            + self.djm_setting.len()
            + self.rb_fltr.len()
            + self.dj_profile.len();
        u64::try_from(sum).unwrap_or(u64::MAX)
    }
}

/// Returns the standard 27 Pioneer CDJ/XDJ browse menu columns (`DJDBMENUITEMS`, Table 16).
#[must_use]
pub fn default_browse_columns() -> Vec<ColumnRow> {
    const SPECS: [(u16, u16, &str); 27] = [
        (1, 0x0080, "\u{FFFA}GENRE\u{FFFB}"),
        (2, 0x0081, "\u{FFFA}ARTIST\u{FFFB}"),
        (3, 0x0082, "\u{FFFA}ALBUM\u{FFFB}"),
        (4, 0x0083, "\u{FFFA}TRACK\u{FFFB}"),
        (5, 0x0085, "\u{FFFA}BPM\u{FFFB}"),
        (6, 0x0086, "\u{FFFA}RATING\u{FFFB}"),
        (7, 0x0087, "\u{FFFA}YEAR\u{FFFB}"),
        (8, 0x0088, "\u{FFFA}REMIXER\u{FFFB}"),
        (9, 0x0089, "\u{FFFA}LABEL\u{FFFB}"),
        (10, 0x008a, "\u{FFFA}ORIGINAL ARTIST\u{FFFB}"),
        (11, 0x008b, "\u{FFFA}KEY\u{FFFB}"),
        (12, 0x008d, "\u{FFFA}CUE\u{FFFB}"),
        (13, 0x008e, "\u{FFFA}COLOR\u{FFFB}"),
        (14, 0x0092, "\u{FFFA}TIME\u{FFFB}"),
        (15, 0x0093, "\u{FFFA}BITRATE\u{FFFB}"),
        (16, 0x0094, "\u{FFFA}FILE NAME\u{FFFB}"),
        (17, 0x0084, "\u{FFFA}PLAYLIST\u{FFFB}"),
        (18, 0x0098, "\u{FFFA}HOT CUE BANK\u{FFFB}"),
        (19, 0x0095, "\u{FFFA}HISTORY\u{FFFB}"),
        (20, 0x0091, "\u{FFFA}SEARCH\u{FFFB}"),
        (21, 0x0096, "\u{FFFA}COMMENTS\u{FFFB}"),
        (22, 0x008c, "\u{FFFA}DATE ADDED\u{FFFB}"),
        (23, 0x0097, "\u{FFFA}DJ PLAY COUNT\u{FFFB}"),
        (24, 0x0090, "\u{FFFA}FOLDER\u{FFFB}"),
        (25, 0x00a1, "\u{FFFA}DEFAULT\u{FFFB}"),
        (26, 0x00a2, "\u{FFFA}ALPHABET\u{FFFB}"),
        (27, 0x00aa, "\u{FFFA}MATCHING\u{FFFB}"),
    ];
    SPECS
        .iter()
        .map(|&(id, sort_key, name)| ColumnRow {
            id,
            sort_key,
            name: name.to_owned(),
        })
        .collect()
}

/// Returns the standard 22 Pioneer CDJ/XDJ browse categories (`DJDBCATEGORY`, Table 17).
#[must_use]
pub fn default_browse_categories() -> Vec<CategoryRow> {
    const SPECS: [(u16, u16, u16, u16); 22] = [
        (1, 1, 0x0163, 0),
        (5, 6, 0x0105, 0),
        (6, 7, 0x0163, 0),
        (7, 8, 0x0163, 0),
        (8, 9, 0x0163, 0),
        (9, 10, 0x0163, 0),
        (10, 11, 0x0163, 0),
        (13, 15, 0x0163, 0),
        (14, 19, 0x0104, 0),
        (15, 20, 0x0106, 0),
        (16, 21, 0x0163, 0),
        (18, 23, 0x0163, 0),
        (2, 2, 0x0002, 1),
        (3, 3, 0x0003, 2),
        (4, 4, 0x0001, 3),
        (11, 12, 0x0063, 4),
        (17, 5, 0x0063, 5),
        (19, 22, 0x0063, 6),
        (20, 18, 0x0063, 7),
        (27, 26, 0x0263, 8),
        (24, 17, 0x0063, 9),
        (22, 27, 0x0063, 10),
    ];
    SPECS
        .iter()
        .map(|&(menu_item_id, seq, flags, unknown)| CategoryRow {
            menu_item_id,
            seq,
            flags,
            unknown,
        })
        .collect()
}

/// Returns the standard 17 Pioneer CDJ/XDJ browse sort criteria (`DJDBSORT`, Table 18).
#[must_use]
pub fn default_browse_sorts() -> Vec<SortRow> {
    const SPECS: [(u16, u16, u16, u16); 17] = [
        (1, 6, 1, 0),
        (21, 7, 1, 0),
        (14, 8, 1, 0),
        (8, 9, 1, 0),
        (9, 10, 1, 0),
        (10, 11, 1, 0),
        (15, 13, 1, 0),
        (13, 15, 1, 0),
        (23, 16, 1, 0),
        (22, 17, 1, 0),
        (25, 0, 256, 0),
        (26, 1, 512, 0),
        (2, 2, 768, 0),
        (3, 3, 1024, 0),
        (5, 4, 1280, 0),
        (6, 5, 1536, 0),
        (11, 12, 1792, 0),
    ];
    SPECS
        .iter()
        .map(|&(menu_item_id, seq, enabled, unknown)| SortRow {
            menu_item_id,
            seq,
            enabled,
            unknown,
        })
        .collect()
}

/// Assembles and serializes `export.pdb` (20 `DJDB*` tables) and `exportExt.pdb` (9 `DJED*`
/// tables) **100% in RAM**.
///
/// # Errors
/// Returns [`crate::ExportError::Format`] if any row or string exceeds `DeviceSQL` page bounds.
#[allow(clippy::too_many_lines)]
pub fn build_device_databases(input: &PdbBuildInput<'_>) -> Result<BuiltDeviceDatabases> {
    let track_cap = input.tracks.len() + input.merge_base.map_or(0, |b| b.tracks.len());
    let mut pdb = ExportPdb {
        sequence: input.sequence.max(1),
        tracks: Vec::with_capacity(track_cap),
        genres: Vec::with_capacity(64),
        artists: Vec::with_capacity((track_cap / 2).max(16)),
        albums: Vec::with_capacity((track_cap / 2).max(16)),
        labels: Vec::with_capacity((track_cap / 4).max(16)),
        keys: Vec::with_capacity(24),
        colors: ExportPdb::default_colors(),
        artwork: Vec::with_capacity((track_cap / 2).max(16)),
        columns: default_browse_columns(),
        categories: default_browse_categories(),
        sorts: default_browse_sorts(),
        ..ExportPdb::default()
    };

    let mut genre_ids: HashMap<String, u32> = HashMap::with_capacity(64);
    let mut artist_ids: HashMap<String, u32> = HashMap::with_capacity((track_cap / 2).max(16));
    let mut album_ids: HashMap<(u32, String), u32> =
        HashMap::with_capacity((track_cap / 2).max(16));
    let mut label_ids: HashMap<String, u32> = HashMap::with_capacity((track_cap / 4).max(16));
    let mut key_ids: HashMap<String, u32> = HashMap::with_capacity(32);
    let mut artwork_seen: HashSet<u32> = HashSet::with_capacity((track_cap / 2).max(16));

    let mut next_genre_id = 1_u32;
    let mut next_artist_id = 1_u32;
    let mut next_album_id = 1_u32;
    let mut next_label_id = 1_u32;
    let mut next_key_id = 1_u32;
    let mut next_playlist_id = 1_u32;
    let mut preserved_existing_tracks = 0_usize;

    // If reconciling an existing rekordbox drive (`MergeExisting`), pre-seed all existing lookup
    // tables, un-overwritten tracks, playlists, history, and browse tables cleanly.
    if let Some(base) = input.merge_base {
        let new_paths: HashSet<&str> = input.tracks.iter().map(|t| t.exported_audio_path).collect();

        for g in &base.genres {
            genre_ids.entry(g.name.clone()).or_insert(g.id);
            next_genre_id = next_genre_id.max(g.id.saturating_add(1));
            pdb.genres.push(g.clone());
        }
        for a in &base.artists {
            artist_ids.entry(a.name.clone()).or_insert(a.id);
            next_artist_id = next_artist_id.max(a.id.saturating_add(1));
            pdb.artists.push(a.clone());
        }
        for al in &base.albums {
            album_ids
                .entry((al.artist_id, al.name.clone()))
                .or_insert(al.id);
            next_album_id = next_album_id.max(al.id.saturating_add(1));
            pdb.albums.push(al.clone());
        }
        for l in &base.labels {
            label_ids.entry(l.name.clone()).or_insert(l.id);
            next_label_id = next_label_id.max(l.id.saturating_add(1));
            pdb.labels.push(l.clone());
        }
        for k in &base.keys {
            key_ids.entry(k.name.clone()).or_insert(k.id);
            next_key_id = next_key_id.max(k.id.saturating_add(1));
            pdb.keys.push(k.clone());
        }
        for art in &base.artwork {
            if artwork_seen.insert(art.id) {
                pdb.artwork.push(art.clone());
            }
        }
        if !base.colors.is_empty() {
            pdb.colors.clone_from(&base.colors);
        }
        if !base.columns.is_empty() {
            pdb.columns.clone_from(&base.columns);
        }
        if !base.categories.is_empty() {
            pdb.categories.clone_from(&base.categories);
        }
        if !base.sorts.is_empty() {
            pdb.sorts.clone_from(&base.sorts);
        }
        pdb.hot_cue_banklists.clone_from(&base.hot_cue_banklists);
        pdb.hot_cue_banklist_entries
            .clone_from(&base.hot_cue_banklist_entries);
        pdb.history_playlists.clone_from(&base.history_playlists);
        pdb.history_entries.clone_from(&base.history_entries);
        pdb.mixer_params.clone_from(&base.mixer_params);
        pdb.hot_cue_bank_points
            .clone_from(&base.hot_cue_bank_points);

        for existing_track in &base.tracks {
            if !new_paths.contains(existing_track.file_path.as_str()) {
                pdb.tracks.push(existing_track.clone());
                preserved_existing_tracks += 1;
            }
        }
        for pl in &base.playlist_tree {
            next_playlist_id = next_playlist_id.max(pl.id.saturating_add(1));
            pdb.playlist_tree.push(pl.clone());
        }
        pdb.playlist_entries.clone_from(&base.playlist_entries);
    }

    let mut uuid_to_pdb_id: HashMap<TrackId, u32> = HashMap::with_capacity(input.tracks.len());

    // Build all exported track rows + deduplicated lookup rows in one linear pass.
    for track in input.tracks {
        uuid_to_pdb_id.insert(track.track_uuid, track.pdb_track_id);
        let meta = track.metadata;

        let genre_id = intern_genre(
            meta.genre.as_deref(),
            &mut genre_ids,
            &mut next_genre_id,
            &mut pdb.genres,
        );
        let artist_id = intern_artist(
            Some(meta.artist.as_str()),
            &mut artist_ids,
            &mut next_artist_id,
            &mut pdb.artists,
        );
        let remixer_id = intern_artist(
            meta.remixer.as_deref(),
            &mut artist_ids,
            &mut next_artist_id,
            &mut pdb.artists,
        );
        let composer_id = intern_artist(
            meta.composer.as_deref(),
            &mut artist_ids,
            &mut next_artist_id,
            &mut pdb.artists,
        );
        let original_artist_id = intern_artist(
            meta.album_artist.as_deref(),
            &mut artist_ids,
            &mut next_artist_id,
            &mut pdb.artists,
        );
        let album_id = intern_album(
            meta.album.as_deref(),
            artist_id,
            &mut album_ids,
            &mut next_album_id,
            &mut pdb.albums,
        );
        let label_id = intern_label(
            meta.label.as_deref(),
            &mut label_ids,
            &mut next_label_id,
            &mut pdb.labels,
        );
        let key_id = intern_key(
            meta.key.map(|k| k.format(input.key_notation)),
            &mut key_ids,
            &mut next_key_id,
            &mut pdb.keys,
        );

        if track.artwork_id != 0 && artwork_seen.insert(track.artwork_id) {
            pdb.artwork.push(ArtworkRow {
                id: track.artwork_id,
                path: legacy_artwork_path(track.artwork_id),
            });
        }

        let duration_secs = u16::try_from(meta.duration_ms / 1_000).unwrap_or(u16::MAX);
        let file_size = u32::try_from(track.file_size_bytes).unwrap_or(u32::MAX);
        let play_count = u16::try_from(meta.play_count).unwrap_or(u16::MAX);
        let sample_rate = if meta.sample_rate_hz == 0 {
            44_100
        } else {
            meta.sample_rate_hz
        };

        pdb.tracks.push(TrackRow {
            id: track.pdb_track_id,
            sample_rate,
            composer_id,
            file_size,
            artwork_id: track.artwork_id,
            key_id,
            original_artist_id,
            label_id,
            remixer_id,
            bitrate: meta.bitrate_kbps.unwrap_or(0),
            track_number: u32::from(meta.track_number.unwrap_or(0)),
            tempo: u32::from(meta.bpm_x100.unwrap_or(0)),
            genre_id,
            album_id,
            artist_id,
            disc_number: meta.disc_number.unwrap_or(0),
            play_count,
            year: meta.year.unwrap_or(0),
            duration: duration_secs,
            color_id: meta.color_id.unwrap_or(0),
            rating: meta.rating.min(5),
            file_type: meta.file_format.devicesql_file_type(),
            isrc: meta.isrc.clone().unwrap_or_default(),
            autoload_hotcues: if meta.hot_cue_auto_load {
                "ON".to_owned()
            } else {
                String::new()
            },
            date_added: meta
                .date_added
                .clone()
                .unwrap_or_else(|| input.date_created.to_owned()),
            analyze_date: input.date_created.to_owned(),
            analyze_path: track.analyze_dat_path.to_owned(),
            comment: meta.comment.clone().unwrap_or_default(),
            title: meta.title.clone(),
            filename: track.exported_filename.to_owned(),
            file_path: track.exported_audio_path.to_owned(),
            ..TrackRow::default()
        });
    }

    // Sort artwork table by ID for deterministic binary output.
    pdb.artwork.sort_unstable_by_key(|a| a.id);

    // Emit recursive PlaylistTree + PlaylistEntries (1-based `entry_index`).
    let root_sort_offset = u32::try_from(
        pdb.playlist_tree
            .iter()
            .filter(|n| n.parent_id == 0)
            .count(),
    )
    .unwrap_or(0);
    emit_playlist_nodes(
        input.playlists,
        0,
        root_sort_offset,
        &mut next_playlist_id,
        &uuid_to_pdb_id,
        &mut pdb.playlist_tree,
        &mut pdb.playlist_entries,
    );

    let total_leaf_playlists = pdb.playlist_tree.iter().filter(|n| !n.is_folder).count();
    let number_of_contents = u32::try_from(pdb.tracks.len()).unwrap_or(u32::MAX);
    pdb.properties.push(PropertyRow {
        number_of_contents,
        background_color: 0,
        date_created: input.date_created.to_owned(),
        db_version: "1000".to_owned(),
        device_name: input.device_name.to_owned(),
    });

    let mut ext_pdb = input.merge_ext_base.cloned().unwrap_or_default();
    ext_pdb.sequence = pdb.sequence;
    if ext_pdb.db_property_options.is_empty() {
        ext_pdb
            .db_property_options
            .push(DbPropertyOptionRow::default());
    }

    let export_pdb_bytes = pdb.to_bytes()?;
    let export_ext_pdb_bytes = ext_pdb.to_bytes()?;

    Ok(BuiltDeviceDatabases {
        export_pdb: pdb,
        export_ext_pdb: ext_pdb,
        export_pdb_bytes,
        export_ext_pdb_bytes,
        preserved_existing_tracks,
        total_leaf_playlists,
    })
}

/// Builds a [`PdbTrackInput`] slice from planned tracks and original inputs.
#[must_use]
pub fn collect_pdb_track_inputs<'a>(
    planned: &'a [crate::prep::PlannedTrack],
    inputs: &'a [crate::prep::ExportTrackInput],
) -> Vec<PdbTrackInput<'a>> {
    planned
        .iter()
        .map(|p| {
            let analyze_dat_path = if (p.anlz_flags & ANLZ_FLAG_DAT) != 0 {
                p.anlz_triplet.dat.as_str()
            } else {
                ""
            };
            PdbTrackInput {
                track_uuid: p.track_uuid,
                pdb_track_id: p.pdb_track_id,
                metadata: &inputs[p.input_idx].track.metadata,
                exported_filename: p.exported_filename.as_str(),
                exported_audio_path: p.exported_audio_path.as_str(),
                analyze_dat_path,
                artwork_id: p.artwork_id,
                file_size_bytes: p.source_audio_size,
            }
        })
        .collect()
}

fn emit_playlist_nodes(
    nodes: &[PlaylistNode],
    parent_id: u32,
    sort_offset: u32,
    next_id: &mut u32,
    uuid_to_pdb_id: &HashMap<TrackId, u32>,
    tree_rows: &mut Vec<PlaylistTreeRow>,
    entry_rows: &mut Vec<PlaylistEntryRow>,
) {
    for (idx, node) in nodes.iter().enumerate() {
        let sort_order = sort_offset.saturating_add(u32::try_from(idx).unwrap_or(0));
        let assigned_id = *next_id;
        *next_id = next_id.saturating_add(1);

        match node {
            PlaylistNode::Folder { name, children, .. } => {
                tree_rows.push(PlaylistTreeRow {
                    parent_id,
                    unknown: 0,
                    sort_order,
                    id: assigned_id,
                    is_folder: true,
                    name: name.clone(),
                });
                emit_playlist_nodes(
                    children,
                    assigned_id,
                    0,
                    next_id,
                    uuid_to_pdb_id,
                    tree_rows,
                    entry_rows,
                );
            }
            PlaylistNode::Playlist {
                name, track_ids, ..
            } => {
                tree_rows.push(PlaylistTreeRow {
                    parent_id,
                    unknown: 0,
                    sort_order,
                    id: assigned_id,
                    is_folder: false,
                    name: name.clone(),
                });
                let mut entry_index = 1_u32;
                for tid in track_ids {
                    if let Some(&pdb_track_id) = uuid_to_pdb_id.get(tid) {
                        entry_rows.push(PlaylistEntryRow {
                            entry_index,
                            track_id: pdb_track_id,
                            playlist_id: assigned_id,
                        });
                        entry_index = entry_index.saturating_add(1);
                    }
                }
            }
        }
    }
}

fn intern_genre(
    raw: Option<&str>,
    map: &mut HashMap<String, u32>,
    next_id: &mut u32,
    rows: &mut Vec<GenreRow>,
) -> u32 {
    let Some(name) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    if let Some(&id) = map.get(name) {
        return id;
    }
    let id = *next_id;
    *next_id = next_id.saturating_add(1);
    map.insert(name.to_owned(), id);
    rows.push(GenreRow {
        id,
        name: name.to_owned(),
    });
    id
}

fn intern_artist(
    raw: Option<&str>,
    map: &mut HashMap<String, u32>,
    next_id: &mut u32,
    rows: &mut Vec<ArtistRow>,
) -> u32 {
    let Some(name) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    if let Some(&id) = map.get(name) {
        return id;
    }
    let id = *next_id;
    *next_id = next_id.saturating_add(1);
    map.insert(name.to_owned(), id);
    rows.push(ArtistRow {
        id,
        name: name.to_owned(),
    });
    id
}

fn intern_album(
    raw: Option<&str>,
    artist_id: u32,
    map: &mut HashMap<(u32, String), u32>,
    next_id: &mut u32,
    rows: &mut Vec<AlbumRow>,
) -> u32 {
    let Some(name) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    let key = (artist_id, name.to_owned());
    if let Some(&id) = map.get(&key) {
        return id;
    }
    let id = *next_id;
    *next_id = next_id.saturating_add(1);
    map.insert(key, id);
    rows.push(AlbumRow {
        id,
        artist_id,
        unknown1: 0,
        unknown2: 0,
        name: name.to_owned(),
    });
    id
}

fn intern_label(
    raw: Option<&str>,
    map: &mut HashMap<String, u32>,
    next_id: &mut u32,
    rows: &mut Vec<LabelRow>,
) -> u32 {
    let Some(name) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    if let Some(&id) = map.get(name) {
        return id;
    }
    let id = *next_id;
    *next_id = next_id.saturating_add(1);
    map.insert(name.to_owned(), id);
    rows.push(LabelRow {
        id,
        name: name.to_owned(),
    });
    id
}

fn intern_key(
    raw: Option<&str>,
    map: &mut HashMap<String, u32>,
    next_id: &mut u32,
    rows: &mut Vec<KeyRow>,
) -> u32 {
    let Some(name) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    if let Some(&id) = map.get(name) {
        return id;
    }
    let id = *next_id;
    *next_id = next_id.saturating_add(1);
    map.insert(name.to_owned(), id);
    rows.push(KeyRow {
        id,
        id2: id,
        name: name.to_owned(),
    });
    id
}

#[cfg(test)]
mod tests {
    use opendj_core::{MusicalKey, TrackFileFormat};
    use opendj_formats::pdb::{
        EXPORT_EXT_PDB_TABLE_COUNT, EXPORT_PDB_TABLE_COUNT, parse_file_header,
    };

    use super::*;

    fn sample_meta(id: u64, title: &str, artist: &str, album: &str) -> TrackMetadata {
        TrackMetadata {
            id: TrackId::from_u64(id),
            numeric_id: Some(id),
            audio_hash: None,
            file_path: format!("/music/track_{id}.mp3"),
            file_format: TrackFileFormat::Mp3,
            file_size_bytes: 10_000_000,
            title: title.to_owned(),
            artist: artist.to_owned(),
            album: Some(album.to_owned()),
            album_artist: None,
            remixer: Some("Remixer X".to_owned()),
            composer: None,
            genre: Some("Melodic Techno".to_owned()),
            label: Some("OpenDJ Records".to_owned()),
            comment: Some("Club weapon".to_owned()),
            isrc: Some("GBOPD2600001".to_owned()),
            track_number: Some(1),
            disc_number: Some(1),
            year: Some(2026),
            duration_ms: 345_000,
            sample_rate_hz: 44_100,
            channels: 2,
            bitrate_kbps: Some(320),
            bpm_x100: Some(12_800),
            key: Some(MusicalKey::Fsm),
            rating: 5,
            color_id: Some(2),
            play_count: 3,
            date_added: Some("2026-04-01".to_owned()),
            artwork_id: Some(1),
            disable_quantize: false,
            hot_cue_auto_load: true,
            analysis_data_path: None,
        }
    }

    #[test]
    fn build_device_databases_deduplicates_lookups_and_roundtrips() {
        let m1 = sample_meta(1, "Track One", "Artist A", "Album One");
        let m2 = sample_meta(2, "Track Two", "Artist A", "Album One");

        let inputs = vec![
            PdbTrackInput {
                track_uuid: m1.id,
                pdb_track_id: 1,
                metadata: &m1,
                exported_filename: "track_1.mp3",
                exported_audio_path: "/Contents/Artist A/Album One/track_1.mp3",
                analyze_dat_path: "/PIONEER/USBANLZ/P001/00000001/ANLZ0000.DAT",
                artwork_id: 1,
                file_size_bytes: 10_000_000,
            },
            PdbTrackInput {
                track_uuid: m2.id,
                pdb_track_id: 2,
                metadata: &m2,
                exported_filename: "track_2.mp3",
                exported_audio_path: "/Contents/Artist A/Album One/track_2.mp3",
                analyze_dat_path: "/PIONEER/USBANLZ/P002/00000002/ANLZ0000.DAT",
                artwork_id: 1,
                file_size_bytes: 10_000_000,
            },
        ];

        let playlists = vec![PlaylistNode::Folder {
            id: 1,
            name: "Club".to_owned(),
            children: vec![PlaylistNode::Playlist {
                id: 2,
                name: "Peak".to_owned(),
                track_ids: vec![m1.id, m2.id],
            }],
        }];

        let built = build_device_databases(&PdbBuildInput {
            tracks: &inputs,
            playlists: &playlists,
            sequence: 3,
            device_name: "OPENDJ",
            date_created: "2026-04-28",
            key_notation: KeyNotation::Classic,
            merge_base: None,
            merge_ext_base: None,
        });
        assert!(built.is_ok());
        if let Ok(dbs) = built {
            let hdr = parse_file_header(&dbs.export_pdb_bytes);
            assert!(hdr.is_ok());
            if let Ok(h) = hdr {
                assert_eq!(h.num_tables, EXPORT_PDB_TABLE_COUNT);
            }
            let ext_hdr = parse_file_header(&dbs.export_ext_pdb_bytes);
            assert!(ext_hdr.is_ok());
            if let Ok(eh) = ext_hdr {
                assert_eq!(eh.num_tables, EXPORT_EXT_PDB_TABLE_COUNT);
            }

            let reparsed = ExportPdb::from_bytes(&dbs.export_pdb_bytes);
            assert!(reparsed.is_ok());
            if let Ok(parsed) = reparsed {
                assert_eq!(parsed.tracks.len(), 2);
                // Deduplicated: 1 primary artist + 1 remixer = 2 artists, 1 album, 1 genre, 1 label, 1 key, 1 artwork!
                assert_eq!(parsed.artists.len(), 2);
                assert_eq!(parsed.albums.len(), 1);
                assert_eq!(parsed.genres.len(), 1);
                assert_eq!(parsed.labels.len(), 1);
                assert_eq!(parsed.keys.len(), 1);
                assert_eq!(parsed.keys[0].name, "F#m");
                assert_eq!(parsed.artwork.len(), 1);
                assert_eq!(parsed.colors.len(), 8);
                assert_eq!(parsed.columns.len(), 27);
                assert_eq!(parsed.categories.len(), 22);
                assert_eq!(parsed.sorts.len(), 17);
                assert_eq!(parsed.playlist_tree.len(), 2);
                assert_eq!(parsed.playlist_entries.len(), 2);
                assert_eq!(parsed.tracks[0].isrc, "GBOPD2600001");
                assert_eq!(parsed.properties[0].db_version, "1000");
                assert_eq!(parsed.properties[0].number_of_contents, 2);
            }
        }
    }
}
