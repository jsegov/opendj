//! Strongly typed table enums and row definitions for all 20 `DJDB*` tables in `export.pdb`
//! and all 9 `DJED*` tables in `exportExt.pdb`.

/// Number of tables in a standard legacy `DeviceSQL` `export.pdb` database (`0..=19`).
pub const EXPORT_PDB_TABLE_COUNT: u32 = 20;

/// Number of tables in a standard `DeviceSQL` `exportExt.pdb` database (`0..=8`).
pub const EXPORT_EXT_PDB_TABLE_COUNT: u32 = 9;

/// All 20 `DJDB*` table types in Pioneer `export.pdb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum PdbTableType {
    /// `0x00` — `DJDBCONTENT` (tracks).
    Tracks = 0,
    /// `0x01` — `DJDBGENRE` (genres).
    Genres = 1,
    /// `0x02` — `DJDBARTIST` (artists).
    Artists = 2,
    /// `0x03` — `DJDBALBUM` (albums).
    Albums = 3,
    /// `0x04` — `DJDBLABEL` (record labels).
    Labels = 4,
    /// `0x05` — `DJDBKEY` (musical keys).
    Keys = 5,
    /// `0x06` — `DJDBCOLOR` (track color tags).
    Colors = 6,
    /// `0x07` — `DJDBPLAYLIST` (playlist folders & playlists).
    PlaylistTree = 7,
    /// `0x08` — `DJDBSONGPLAYLIST` (playlist track entries).
    PlaylistEntries = 8,
    /// `0x09` — `DJDBHOTCUEBANKLIST` (hot cue bank list tree).
    HotCueBanklist = 9,
    /// `0x0a` — `DJDBSONGHOTCUEBANKLIST` (hot cue bank list entries).
    HotCueBanklistEntries = 10,
    /// `0x0b` — `DJDBHISTORY` (playback history sessions).
    HistoryPlaylists = 11,
    /// `0x0c` — `DJDBSONGHISTORY` (playback history track entries).
    HistoryEntries = 12,
    /// `0x0d` — `DJDBIMAGE` (artwork paths).
    Artwork = 13,
    /// `0x0e` — `DJDBMIXERPARAM` (mixer parameters).
    MixerParams = 14,
    /// `0x0f` — `DJDBHOTCUEBANKPOINT` (hot cue bank points).
    HotCueBankPoints = 15,
    /// `0x10` — `DJDBMENUITEMS` (browse columns / menu items).
    Columns = 16,
    /// `0x11` — `DJDBCATEGORY` (browse categories).
    Categories = 17,
    /// `0x12` — `DJDBSORT` (browse sort criteria).
    Sorts = 18,
    /// `0x13` — `DJDBPROPERTY` (database metadata & version).
    Properties = 19,
}

impl PdbTableType {
    /// All 20 table types in canonical `0..=19` order.
    pub const ALL: [Self; 20] = [
        Self::Tracks,
        Self::Genres,
        Self::Artists,
        Self::Albums,
        Self::Labels,
        Self::Keys,
        Self::Colors,
        Self::PlaylistTree,
        Self::PlaylistEntries,
        Self::HotCueBanklist,
        Self::HotCueBanklistEntries,
        Self::HistoryPlaylists,
        Self::HistoryEntries,
        Self::Artwork,
        Self::MixerParams,
        Self::HotCueBankPoints,
        Self::Columns,
        Self::Categories,
        Self::Sorts,
        Self::Properties,
    ];

    /// Converts a raw `u32` table ID (`0..=19`) into [`PdbTableType`].
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Tracks),
            1 => Some(Self::Genres),
            2 => Some(Self::Artists),
            3 => Some(Self::Albums),
            4 => Some(Self::Labels),
            5 => Some(Self::Keys),
            6 => Some(Self::Colors),
            7 => Some(Self::PlaylistTree),
            8 => Some(Self::PlaylistEntries),
            9 => Some(Self::HotCueBanklist),
            10 => Some(Self::HotCueBanklistEntries),
            11 => Some(Self::HistoryPlaylists),
            12 => Some(Self::HistoryEntries),
            13 => Some(Self::Artwork),
            14 => Some(Self::MixerParams),
            15 => Some(Self::HotCueBankPoints),
            16 => Some(Self::Columns),
            17 => Some(Self::Categories),
            18 => Some(Self::Sorts),
            19 => Some(Self::Properties),
            _ => None,
        }
    }

    /// Pioneer internal EPL table name (`DJDB*`).
    #[must_use]
    pub const fn epl_name(self) -> &'static str {
        match self {
            Self::Tracks => "DJDBCONTENT",
            Self::Genres => "DJDBGENRE",
            Self::Artists => "DJDBARTIST",
            Self::Albums => "DJDBALBUM",
            Self::Labels => "DJDBLABEL",
            Self::Keys => "DJDBKEY",
            Self::Colors => "DJDBCOLOR",
            Self::PlaylistTree => "DJDBPLAYLIST",
            Self::PlaylistEntries => "DJDBSONGPLAYLIST",
            Self::HotCueBanklist => "DJDBHOTCUEBANKLIST",
            Self::HotCueBanklistEntries => "DJDBSONGHOTCUEBANKLIST",
            Self::HistoryPlaylists => "DJDBHISTORY",
            Self::HistoryEntries => "DJDBSONGHISTORY",
            Self::Artwork => "DJDBIMAGE",
            Self::MixerParams => "DJDBMIXERPARAM",
            Self::HotCueBankPoints => "DJDBHOTCUEBANKPOINT",
            Self::Columns => "DJDBMENUITEMS",
            Self::Categories => "DJDBCATEGORY",
            Self::Sorts => "DJDBSORT",
            Self::Properties => "DJDBPROPERTY",
        }
    }
}

/// All 9 `DJED*` table types in Pioneer `exportExt.pdb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ExtPdbTableType {
    /// `0x00` — `DJEDCONTENTOPTION`.
    ContentOption = 0,
    /// `0x01` — `DJEDCUEOPTION`.
    CueOption = 1,
    /// `0x02` — `DJEDGENERALOPTION`.
    GeneralOption = 2,
    /// `0x03` — `DJEDMYTAG` (verified populated on real drives).
    MyTag = 3,
    /// `0x04` — `DJEDSONGMYTAG` (track-to-MyTag join table).
    SongMyTag = 4,
    /// `0x05` — `DJEDHISTORY`.
    History = 5,
    /// `0x06` — `DJEDSONGHISTORY`.
    SongHistory = 6,
    /// `0x07` — `DJEDDBPROPERTYOPTION` (verified populated on real drives).
    DbPropertyOption = 7,
    /// `0x08` — `DJEDRECOMMENDLIKE`.
    RecommendLike = 8,
}

impl ExtPdbTableType {
    /// All 9 extended table types in canonical `0..=8` order.
    pub const ALL: [Self; 9] = [
        Self::ContentOption,
        Self::CueOption,
        Self::GeneralOption,
        Self::MyTag,
        Self::SongMyTag,
        Self::History,
        Self::SongHistory,
        Self::DbPropertyOption,
        Self::RecommendLike,
    ];

    /// Converts a raw `u32` table ID (`0..=8`) into [`ExtPdbTableType`].
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::ContentOption),
            1 => Some(Self::CueOption),
            2 => Some(Self::GeneralOption),
            3 => Some(Self::MyTag),
            4 => Some(Self::SongMyTag),
            5 => Some(Self::History),
            6 => Some(Self::SongHistory),
            7 => Some(Self::DbPropertyOption),
            8 => Some(Self::RecommendLike),
            _ => None,
        }
    }

    /// Pioneer internal EPL table name (`DJED*`).
    #[must_use]
    pub const fn epl_name(self) -> &'static str {
        match self {
            Self::ContentOption => "DJEDCONTENTOPTION",
            Self::CueOption => "DJEDCUEOPTION",
            Self::GeneralOption => "DJEDGENERALOPTION",
            Self::MyTag => "DJEDMYTAG",
            Self::SongMyTag => "DJEDSONGMYTAG",
            Self::History => "DJEDHISTORY",
            Self::SongHistory => "DJEDSONGHISTORY",
            Self::DbPropertyOption => "DJEDDBPROPERTYOPTION",
            Self::RecommendLike => "DJEDRECOMMENDLIKE",
        }
    }
}

/// Opaque lossless row container for unpopulated / forward-compatible tables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawRow {
    /// Raw row bytes (without trailing page alignment padding beyond the bounded slice).
    pub bytes: Vec<u8>,
}

/// Table 0 (`DJDBCONTENT`): Track metadata row (94B fixed header + 21 string offset slots).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackRow {
    /// Row subtype at `0x00` (standard `0x0024`).
    pub subtype: u16,
    /// Track bitmask at `0x04` (observed `0x000c_0700`).
    pub bitmask: u32,
    /// Sample rate in Hz at `0x08` (e.g. `44_100`).
    pub sample_rate: u32,
    /// Composer foreign key (`DJDBARTIST.id`) at `0x0c`.
    pub composer_id: u32,
    /// Audio file size in bytes at `0x10`.
    pub file_size: u32,
    /// Internal track hash / content identifier `u2` at `0x14`.
    pub unknown_u2: u32,
    /// Observed constant `u3` at `0x18` (`0xdff7`).
    pub unknown_u3: u16,
    /// Observed constant `u4` at `0x1a` (`0x3e9b`).
    pub unknown_u4: u16,
    /// Artwork foreign key (`DJDBIMAGE.id`) at `0x1c`.
    pub artwork_id: u32,
    /// Key foreign key (`DJDBKEY.id`) at `0x20`.
    pub key_id: u32,
    /// Original artist foreign key (`DJDBARTIST.id`) at `0x24`.
    pub original_artist_id: u32,
    /// Record label foreign key (`DJDBLABEL.id`) at `0x28`.
    pub label_id: u32,
    /// Remixer foreign key (`DJDBARTIST.id`) at `0x2c`.
    pub remixer_id: u32,
    /// Audio bitrate in kbps at `0x30`.
    pub bitrate: u32,
    /// Album track number at `0x34`.
    pub track_number: u32,
    /// Track tempo as `BPM * 100` at `0x38` (e.g. `12800` = `128.00` BPM).
    pub tempo: u32,
    /// Genre foreign key (`DJDBGENRE.id`) at `0x3c`.
    pub genre_id: u32,
    /// Album foreign key (`DJDBALBUM.id`) at `0x40`.
    pub album_id: u32,
    /// Primary artist foreign key (`DJDBARTIST.id`) at `0x44`.
    pub artist_id: u32,
    /// Primary key (`DJDBCONTENT.id`) at `0x48`.
    pub id: u32,
    /// Disc number at `0x4c`.
    pub disc_number: u16,
    /// Cumulative play count at `0x4e`.
    pub play_count: u16,
    /// Release year at `0x50`.
    pub year: u16,
    /// Sample bit depth at `0x52` (e.g. `16`, `24`).
    pub sample_depth: u16,
    /// Track duration in whole seconds at `0x54`.
    pub duration: u16,
    /// Observed constant `u5` at `0x56` (`0x0029`).
    pub unknown_u5: u16,
    /// Track color ID (`0..=8`) at `0x58`.
    pub color_id: u8,
    /// Star rating (`0..=5`) at `0x59`.
    pub rating: u8,
    /// `DeviceSQL` file type enum at `0x5a` (`1`=MP3, `3`=MP4, `4`=M4A, `5`=FLAC, `11`=WAV, `12`=AIFF).
    pub file_type: u16,
    /// Observed constant `u6` at `0x5c` (`0x0003`).
    pub unknown_u6: u16,

    // 21 string slots (`0x5e..0x88`):
    /// `slot[0]`: ISRC code (encoded with `0x90 0x03 <ASCII> 0x00` quirk when non-empty).
    pub isrc: String,
    /// `slot[1]`: Lyricist / texter.
    pub lyricist: String,
    /// `slot[2]`: Update counter string (e.g. `"5"`).
    pub unknown_string_2: String,
    /// `slot[3]`: Update counter string (e.g. `"4"`).
    pub unknown_string_3: String,
    /// `slot[4]`: Reserved / unknown string slot 4.
    pub unknown_string_4: String,
    /// `slot[5]`: Track message / kuvo comment.
    pub message: String,
    /// `slot[6]`: Kuvo public flag (`"ON"` or `""`).
    pub kuvo_public: String,
    /// `slot[7]`: Hot cue auto-load flag (`"ON"` or `""`).
    pub autoload_hotcues: String,
    /// `slot[8]`: Reserved / unknown string slot 8.
    pub unknown_string_8: String,
    /// `slot[9]`: Reserved / unknown string slot 9.
    pub unknown_string_9: String,
    /// `slot[10]`: Date added (`YYYY-MM-DD`).
    pub date_added: String,
    /// `slot[11]`: Release date (`YYYY-MM-DD`).
    pub release_date: String,
    /// `slot[12]`: Mix name.
    pub mix_name: String,
    /// `slot[13]`: Reserved / unknown string slot 13.
    pub unknown_string_13: String,
    /// `slot[14]`: Drive-relative ANLZ `.DAT` path (`"/PIONEER/USBANLZ/..."`).
    pub analyze_path: String,
    /// `slot[15]`: Analysis date (`YYYY-MM-DD`).
    pub analyze_date: String,
    /// `slot[16]`: DJ comment.
    pub comment: String,
    /// `slot[17]`: Track title.
    pub title: String,
    /// `slot[18]`: Reserved / unknown string slot 18.
    pub unknown_string_18: String,
    /// `slot[19]`: Exported filename (`<= 48` chars).
    pub filename: String,
    /// `slot[20]`: Exported drive-relative audio path (`"/Contents/<Artist>/<Album>/<File>"`).
    pub file_path: String,
}

impl Default for TrackRow {
    fn default() -> Self {
        Self {
            subtype: 0x0024,
            bitmask: 0x000c_0700,
            sample_rate: 44_100,
            composer_id: 0,
            file_size: 0,
            unknown_u2: 0,
            unknown_u3: 0xdff7,
            unknown_u4: 0x3e9b,
            artwork_id: 0,
            key_id: 0,
            original_artist_id: 0,
            label_id: 0,
            remixer_id: 0,
            bitrate: 0,
            track_number: 0,
            tempo: 0,
            genre_id: 0,
            album_id: 0,
            artist_id: 0,
            id: 0,
            disc_number: 0,
            play_count: 0,
            year: 0,
            sample_depth: 16,
            duration: 0,
            unknown_u5: 0x0029,
            color_id: 0,
            rating: 0,
            file_type: 1,
            unknown_u6: 0x0003,
            isrc: String::new(),
            lyricist: String::new(),
            unknown_string_2: String::new(),
            unknown_string_3: String::new(),
            unknown_string_4: String::new(),
            message: String::new(),
            kuvo_public: "ON".to_owned(),
            autoload_hotcues: "ON".to_owned(),
            unknown_string_8: String::new(),
            unknown_string_9: String::new(),
            date_added: String::new(),
            release_date: String::new(),
            mix_name: String::new(),
            unknown_string_13: String::new(),
            analyze_path: String::new(),
            analyze_date: String::new(),
            comment: String::new(),
            title: String::new(),
            unknown_string_18: String::new(),
            filename: String::new(),
            file_path: String::new(),
        }
    }
}

/// Table 1 (`DJDBGENRE`): Genre lookup row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenreRow {
    /// Primary key.
    pub id: u32,
    /// Genre name.
    pub name: String,
}

/// Table 2 (`DJDBARTIST`): Artist lookup row (`0x60` / `0x64` subtype).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtistRow {
    /// Primary key.
    pub id: u32,
    /// Artist name.
    pub name: String,
}

/// Table 3 (`DJDBALBUM`): Album lookup row (`0x80` / `0x84` subtype).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlbumRow {
    /// Primary key.
    pub id: u32,
    /// Optional owning artist ID.
    pub artist_id: u32,
    /// Reserved / unknown field at `0x04`.
    pub unknown1: u32,
    /// Reserved / unknown field at `0x10`.
    pub unknown2: u32,
    /// Album title.
    pub name: String,
}

/// Table 4 (`DJDBLABEL`): Record label lookup row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelRow {
    /// Primary key.
    pub id: u32,
    /// Record label name.
    pub name: String,
}

/// Table 5 (`DJDBKEY`): Musical key lookup row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyRow {
    /// Primary key.
    pub id: u32,
    /// Secondary key ID (mirrors `id` in rekordbox exports).
    pub id2: u32,
    /// Key display string (e.g. `"F#m"`, `"8A"`).
    pub name: String,
}

/// Table 6 (`DJDBCOLOR`): Track color tag lookup row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColorRow {
    /// Color ID (`1..=8`: Pink, Red, Orange, Yellow, Green, Aqua, Blue, Purple).
    pub id: u16,
    /// Reserved `u32` at `0x00` (observed `0`).
    pub unknown1: u32,
    /// Color index byte at `0x04` (observed equal to `id`).
    pub unknown2: u8,
    /// Reserved byte at `0x07` (observed `0`).
    pub unknown3: u8,
    /// Color label name.
    pub name: String,
}

/// Table 7 (`DJDBPLAYLIST`): Playlist folder / leaf playlist node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaylistTreeRow {
    /// Parent folder ID (`0` for root-level entries).
    pub parent_id: u32,
    /// Reserved `u32` at `0x04` (observed `0`).
    pub unknown: u32,
    /// Zero-based sibling sort order within parent.
    pub sort_order: u32,
    /// Node primary key.
    pub id: u32,
    /// `true` for folder (`node_is_folder != 0`), `false` for playlist (`0`).
    pub is_folder: bool,
    /// Display name.
    pub name: String,
}

/// Table 8 (`DJDBSONGPLAYLIST`): Ordered track membership in a playlist (12B fixed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaylistEntryRow {
    /// 1-based position within the playlist (`entry_index`).
    pub entry_index: u32,
    /// Referenced track ID (`DJDBCONTENT.id`).
    pub track_id: u32,
    /// Owning playlist ID (`DJDBPLAYLIST.id`).
    pub playlist_id: u32,
}

/// Table 11 (`DJDBHISTORY`): Playback history session playlist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryPlaylistRow {
    /// Session primary key.
    pub id: u32,
    /// Session display name (e.g. `"HISTORY 001"`).
    pub name: String,
}

/// Table 12 (`DJDBSONGHISTORY`): Track entry in a playback history session (12B fixed).
///
/// Note the wire field order (`track_id`, `playlist_id`, `entry_index`) differs from
/// [`PlaylistEntryRow`] (`entry_index`, `track_id`, `playlist_id`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryEntryRow {
    /// Referenced track ID (`DJDBCONTENT.id`).
    pub track_id: u32,
    /// Owning history session ID (`DJDBHISTORY.id`).
    pub playlist_id: u32,
    /// 1-based entry index within the history session.
    pub entry_index: u32,
}

/// Table 13 (`DJDBIMAGE`): Artwork path lookup row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtworkRow {
    /// Artwork primary key.
    pub id: u32,
    /// Drive-relative artwork path (e.g. `"/PIONEER/Artwork/00001/a1.jpg"`).
    pub path: String,
}

/// Table 16 (`DJDBMENUITEMS`): Hardware browse column / menu item definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnRow {
    /// Menu item ID (`1..=27`).
    pub id: u16,
    /// Hardware sort/display key (e.g. `0x0080..=0x00aa`).
    pub sort_key: u16,
    /// UTF-16LE column title (rekordbox wraps built-ins in `\u{FFFA}...\u{FFFB}`).
    pub name: String,
}

/// Table 17 (`DJDBCATEGORY`): Hardware browse category entry (8B fixed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CategoryRow {
    /// Referenced `DJDBMENUITEMS.id`.
    pub menu_item_id: u16,
    /// Display sequence order.
    pub seq: u16,
    /// Visibility/device flags (e.g. `0x0163`, `0x0105`).
    pub flags: u16,
    /// Reserved `u16` (observed `0`).
    pub unknown: u16,
}

/// Table 18 (`DJDBSORT`): Hardware browse sort criterion entry (8B fixed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SortRow {
    /// Referenced `DJDBMENUITEMS.id`.
    pub menu_item_id: u16,
    /// Display sequence order.
    pub seq: u16,
    /// Enabled flag (`1` = visible/enabled).
    pub enabled: u16,
    /// Reserved `u16` (observed `0`).
    pub unknown: u16,
}

/// Table 19 (`DJDBPROPERTY`): Database-level properties (`dbVersion = "1000"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropertyRow {
    /// Total exported track count (`DJDBCONTENT` count).
    pub number_of_contents: u32,
    /// Hardware background color type (`0` = default).
    pub background_color: u32,
    /// Creation date string (`YYYY-MM-DD`).
    pub date_created: String,
    /// Database schema version string (`"1000"` for legacy `export.pdb`).
    pub db_version: String,
    /// Optional USB device display name.
    pub device_name: String,
}

impl Default for PropertyRow {
    fn default() -> Self {
        Self {
            number_of_contents: 0,
            background_color: 0,
            date_created: "2026-01-01".to_owned(),
            db_version: "1000".to_owned(),
            device_name: String::new(),
        }
    }
}

/// `exportExt.pdb` Table 3 (`DJEDMYTAG`): `MyTag` category or tag item row (`0x0680` subtype).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MyTagRow {
    /// Reserved `u32` at `0x04`.
    pub unknown1: u32,
    /// Reserved `u32` at `0x08`.
    pub unknown2: u32,
    /// Parent category ID (`0` for top-level categories).
    pub parent_id: u32,
    /// Sort sequence within parent.
    pub sort_order: u32,
    /// 32-bit `MyTag` ID.
    pub id: u32,
    /// Attribute field (`0x0100_0000` for category headers, `0` for tag items).
    pub attribute: u32,
    /// Primary tag or category name.
    pub name: String,
    /// Secondary string slot (empty in observed drives).
    pub extra: String,
}

impl MyTagRow {
    /// Returns `true` if this row is a `MyTag` category header (`attribute != 0`).
    #[must_use]
    pub const fn is_category(&self) -> bool {
        self.attribute != 0
    }
}

/// `exportExt.pdb` Table 4 (`DJEDSONGMYTAG`): Track-to-`MyTag` association row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SongMyTagRow {
    /// Track ID (`DJDBCONTENT.id`).
    pub track_id: u32,
    /// `MyTag` ID (`DJEDMYTAG.id`).
    pub tag_id: u32,
    /// Trailing / auxiliary `u32` field.
    pub unknown: u32,
}

/// `exportExt.pdb` Table 7 (`DJEDDBPROPERTYOPTION`): Extended database property row (`0x0700` subtype).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DbPropertyOptionRow {
    /// Reserved `5 × u32` fields at `0x04..0x18`.
    pub unknown: [u32; 5],
    /// Master DB identifier for `MyTag` synchronization (`myTagMasterDBID` at `0x18`).
    pub my_tag_master_db_id: u32,
    /// Five option string slots (`0x1d..0x22`).
    pub options: [String; 5],
}

/// Complete in-memory representation of a Pioneer `DeviceSQL` `export.pdb` (all 20 `DJDB*` tables).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPdb {
    /// Database update sequence counter stored in Page 0 (`0x14`).
    pub sequence: u32,
    /// Table 0 (`DJDBCONTENT`): tracks.
    pub tracks: Vec<TrackRow>,
    /// Table 1 (`DJDBGENRE`): genres.
    pub genres: Vec<GenreRow>,
    /// Table 2 (`DJDBARTIST`): artists.
    pub artists: Vec<ArtistRow>,
    /// Table 3 (`DJDBALBUM`): albums.
    pub albums: Vec<AlbumRow>,
    /// Table 4 (`DJDBLABEL`): record labels.
    pub labels: Vec<LabelRow>,
    /// Table 5 (`DJDBKEY`): musical keys.
    pub keys: Vec<KeyRow>,
    /// Table 6 (`DJDBCOLOR`): track color tags.
    pub colors: Vec<ColorRow>,
    /// Table 7 (`DJDBPLAYLIST`): playlist folders and playlists.
    pub playlist_tree: Vec<PlaylistTreeRow>,
    /// Table 8 (`DJDBSONGPLAYLIST`): playlist track entries.
    pub playlist_entries: Vec<PlaylistEntryRow>,
    /// Table 9 (`DJDBHOTCUEBANKLIST`): hot cue bank lists (lossless raw rows).
    pub hot_cue_banklists: Vec<RawRow>,
    /// Table 10 (`DJDBSONGHOTCUEBANKLIST`): hot cue bank list entries (lossless raw rows).
    pub hot_cue_banklist_entries: Vec<RawRow>,
    /// Table 11 (`DJDBHISTORY`): playback history sessions.
    pub history_playlists: Vec<HistoryPlaylistRow>,
    /// Table 12 (`DJDBSONGHISTORY`): playback history track entries.
    pub history_entries: Vec<HistoryEntryRow>,
    /// Table 13 (`DJDBIMAGE`): artwork paths.
    pub artwork: Vec<ArtworkRow>,
    /// Table 14 (`DJDBMIXERPARAM`): mixer parameters (lossless raw rows).
    pub mixer_params: Vec<RawRow>,
    /// Table 15 (`DJDBHOTCUEBANKPOINT`): hot cue bank cue points (lossless raw rows).
    pub hot_cue_bank_points: Vec<RawRow>,
    /// Table 16 (`DJDBMENUITEMS`): browse menu columns.
    pub columns: Vec<ColumnRow>,
    /// Table 17 (`DJDBCATEGORY`): browse categories.
    pub categories: Vec<CategoryRow>,
    /// Table 18 (`DJDBSORT`): browse sort criteria.
    pub sorts: Vec<SortRow>,
    /// Table 19 (`DJDBPROPERTY`): database properties.
    pub properties: Vec<PropertyRow>,
}

impl Default for ExportPdb {
    fn default() -> Self {
        Self {
            sequence: 1,
            tracks: Vec::new(),
            genres: Vec::new(),
            artists: Vec::new(),
            albums: Vec::new(),
            labels: Vec::new(),
            keys: Vec::new(),
            colors: Vec::new(),
            playlist_tree: Vec::new(),
            playlist_entries: Vec::new(),
            hot_cue_banklists: Vec::new(),
            hot_cue_banklist_entries: Vec::new(),
            history_playlists: Vec::new(),
            history_entries: Vec::new(),
            artwork: Vec::new(),
            mixer_params: Vec::new(),
            hot_cue_bank_points: Vec::new(),
            columns: Vec::new(),
            categories: Vec::new(),
            sorts: Vec::new(),
            properties: Vec::new(),
        }
    }
}

impl ExportPdb {
    /// Returns the standard 8 Pioneer track colors (`1..=8`: Pink through Purple).
    #[must_use]
    pub fn default_colors() -> Vec<ColorRow> {
        const NAMES: [&str; 8] = [
            "Pink", "Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple",
        ];
        NAMES
            .iter()
            .enumerate()
            .map(|(i, &name)| {
                #[allow(clippy::cast_possible_truncation)]
                let id_u8 = (i + 1) as u8;
                ColorRow {
                    id: u16::from(id_u8),
                    unknown1: 0,
                    unknown2: id_u8,
                    unknown3: 0,
                    name: name.to_owned(),
                }
            })
            .collect()
    }
}

/// Complete in-memory representation of a Pioneer `DeviceSQL` `exportExt.pdb` (all 9 `DJED*` tables).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportExtPdb {
    /// Database update sequence counter stored in Page 0 (`0x14`).
    pub sequence: u32,
    /// Table 0 (`DJEDCONTENTOPTION`): extended content options.
    pub content_options: Vec<RawRow>,
    /// Table 1 (`DJEDCUEOPTION`): extended cue options.
    pub cue_options: Vec<RawRow>,
    /// Table 2 (`DJEDGENERALOPTION`): general options.
    pub general_options: Vec<RawRow>,
    /// Table 3 (`DJEDMYTAG`): `MyTag` categories and tag items.
    pub my_tags: Vec<MyTagRow>,
    /// Table 4 (`DJEDSONGMYTAG`): track-to-`MyTag` assignments.
    pub song_my_tags: Vec<SongMyTagRow>,
    /// Table 5 (`DJEDHISTORY`): extended history sessions.
    pub histories: Vec<RawRow>,
    /// Table 6 (`DJEDSONGHISTORY`): extended history entries.
    pub song_histories: Vec<RawRow>,
    /// Table 7 (`DJEDDBPROPERTYOPTION`): extended DB property options (`myTagMasterDBID`).
    pub db_property_options: Vec<DbPropertyOptionRow>,
    /// Table 8 (`DJEDRECOMMENDLIKE`): matching / recommended track pairs.
    pub recommend_likes: Vec<RawRow>,
}

impl Default for ExportExtPdb {
    fn default() -> Self {
        Self {
            sequence: 1,
            content_options: Vec::new(),
            cue_options: Vec::new(),
            general_options: Vec::new(),
            my_tags: Vec::new(),
            song_my_tags: Vec::new(),
            histories: Vec::new(),
            song_histories: Vec::new(),
            db_property_options: Vec::new(),
            recommend_likes: Vec::new(),
        }
    }
}
