//! `rekordbox.xml` (`DJ_PLAYLISTS`) collection, beatgrid, cue, and playlist parser and writer.
//!
//! Parses Pioneer / `AlphaTheta` `rekordbox.xml` files (`Version="1.0.0"`) into [`opendj_core`]
//! domain types:
//! - `<COLLECTION>` -> [`TrackMetadata`], `<TEMPO>` beatgrids ([`BeatGrid`]), and
//!   `<POSITION_MARK>` hot cues (A–H / A–P), memory cues, loops, RGB colors, and comments ([`Cue`])
//! - `<PLAYLISTS>` -> recursive [`PlaylistNode`] folder/playlist tree supporting both
//!   `KeyType="0"` (`TrackID`) and `KeyType="1"` (`Location`) references.

use std::collections::HashMap;
use std::io::Cursor;

use opendj_core::{
    BeatAnalysisMode, BeatEntry, BeatGrid, Cue, CueColor, CueSlot, MemoryCueColor, MusicalKey,
    PlaylistNode, TrackFileFormat, TrackId, TrackMetadata,
};
use quick_xml::events::{BytesDecl, BytesEnd, BytesStart, Event};
use quick_xml::{Reader, Writer, XmlVersion};

use crate::{FormatError, Result};

/// Maximum nesting depth allowed for `<PLAYLISTS>` `<NODE>` trees to prevent pathological recursion.
const MAX_PLAYLIST_DEPTH: usize = 256;

/// Safety cap on beatgrid entries expanded from `<TEMPO>` markers per track (~8.5 hrs @ 130 BPM).
const MAX_EXPANDED_BEATS: usize = 65_536;

/// `<PRODUCT>` header metadata in `rekordbox.xml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlProduct {
    /// Product name (e.g., `"rekordbox"` or `"open-dj"`).
    pub name: String,
    /// Product version string (e.g., `"7.2.14"`).
    pub version: String,
    /// Vendor/company name (e.g., `"AlphaTheta"` or `"Pioneer DJ"`).
    pub company: String,
}

/// Raw `<TEMPO>` beatgrid anchor inside `<TRACK>`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XmlTempo {
    /// Anchor start position in seconds (`Inizio`).
    pub inizio_sec: f64,
    /// Tempo in beats per minute (`Bpm`).
    pub bpm: f64,
    /// Time signature numerator from `Metro` (e.g., `4` in `"4/4"`).
    pub metro_numerator: u8,
    /// Time signature denominator from `Metro` (e.g., `4` in `"4/4"`).
    pub metro_denominator: u8,
    /// Starting beat number within the bar (`Battito`, `1..=4`).
    pub battito: u16,
}

/// `<POSITION_MARK>` type code in `rekordbox.xml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum XmlPositionMarkType {
    /// Standard cue point (`Type="0"`).
    Cue = 0,
    /// Fade-in marker (`Type="1"`).
    FadeIn = 1,
    /// Fade-out marker (`Type="2"`).
    FadeOut = 2,
    /// Load marker (`Type="3"`).
    Load = 3,
    /// Loop marker (`Type="4"`).
    Loop = 4,
}

impl XmlPositionMarkType {
    fn from_str(s: &str) -> Result<Self> {
        match s.trim() {
            "0" => Ok(Self::Cue),
            "1" => Ok(Self::FadeIn),
            "2" => Ok(Self::FadeOut),
            "3" => Ok(Self::Load),
            "4" => Ok(Self::Loop),
            other => Err(FormatError::InvalidField {
                context: "POSITION_MARK",
                detail: format!("unknown Type '{other}'"),
            }),
        }
    }

    /// Returns the wire integer code (`0..=4`).
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

/// Raw `<POSITION_MARK>` record preserved from `rekordbox.xml`.
#[derive(Debug, Clone, PartialEq)]
pub struct XmlPositionMark {
    /// Comment / label (`Name`).
    pub name: String,
    /// Marker kind (`Type`: Cue, `FadeIn`, `FadeOut`, Load, Loop).
    pub mark_type: XmlPositionMarkType,
    /// Start position in seconds (`Start`).
    pub start_sec: f64,
    /// Optional loop end position in seconds (`End`).
    pub end_sec: Option<f64>,
    /// Slot number (`-1` = Memory, `0..=15` = Hot Cue A–P).
    pub num: i32,
    /// Optional RGB color triplet `(Red, Green, Blue)`.
    pub rgb: Option<(u8, u8, u8)>,
}

/// Parsed `<TRACK>` record uniting [`TrackMetadata`], beatgrid, cues, and raw XML anchors.
#[derive(Debug, Clone, PartialEq)]
pub struct XmlTrack {
    /// Core domain track metadata.
    pub metadata: TrackMetadata,
    /// Raw `Location` URI attribute from `<TRACK>`.
    pub raw_location: String,
    /// Raw `<TEMPO>` beatgrid anchors.
    pub tempos: Vec<XmlTempo>,
    /// Beatgrid expanded from [`Self::tempos`] (if any valid `<TEMPO>` elements exist).
    pub beat_grid: Option<BeatGrid>,
    /// Converted domain cues (`Type="0"` cue points and `Type="4"` loops).
    pub cues: Vec<Cue>,
    /// All `<POSITION_MARK>` records (including FadeIn/FadeOut/Load).
    pub position_marks: Vec<XmlPositionMark>,
}

/// Complete parsed `rekordbox.xml` library (`DJ_PLAYLISTS`).
#[derive(Debug, Clone, PartialEq)]
pub struct RekordboxXml {
    /// `DJ_PLAYLISTS` `Version` attribute (typically `"1.0.0"`).
    pub version: String,
    /// Optional `<PRODUCT>` metadata.
    pub product: Option<XmlProduct>,
    /// Collection tracks parsed from `<COLLECTION>`.
    pub tracks: Vec<XmlTrack>,
    /// Top-level `<NODE>` entries parsed from `<PLAYLISTS>` (typically a single `"ROOT"` folder).
    pub playlists: Vec<PlaylistNode>,
}

impl RekordboxXml {
    /// Returns the immediate child playlists/folders under the `"ROOT"` folder if `<PLAYLISTS>`
    /// contains a single `"ROOT"` folder node, or all top-level nodes otherwise.
    #[must_use]
    pub fn root_playlists(&self) -> &[PlaylistNode] {
        if let [PlaylistNode::Folder { name, children, .. }] = self.playlists.as_slice()
            && name.eq_ignore_ascii_case("ROOT")
        {
            return children;
        }
        &self.playlists
    }
}

/// Parses a `rekordbox.xml` document from a UTF-8 string slice.
///
/// # Errors
/// Returns [`FormatError`] if the XML is malformed, lacks `<DJ_PLAYLISTS>`, or contains invalid
/// attributes.
pub fn parse_rekordbox_xml(xml: &str) -> Result<RekordboxXml> {
    parse_rekordbox_xml_bytes(xml.as_bytes())
}

/// Parses a `rekordbox.xml` document from raw bytes.
///
/// # Errors
/// Returns [`FormatError`] if the input is not valid XML/UTF-8 or violates `rekordbox.xml` schema
/// invariants.
pub fn parse_rekordbox_xml_bytes(bytes: &[u8]) -> Result<RekordboxXml> {
    let mut reader = Reader::from_reader(bytes);
    reader.config_mut().trim_text(true);

    let mut state = XmlParserState::default();
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match reader.read_event_into(&mut buf)? {
            Event::Start(ref e) => state.handle_start(e)?,
            Event::Empty(ref e) => state.handle_empty(e)?,
            Event::End(ref e) => state.handle_end(e)?,
            Event::Eof => break,
            _ => {}
        }
    }

    state.finish()
}

#[derive(Default)]
struct XmlParserState {
    seen_root: bool,
    in_collection: bool,
    in_playlists: bool,
    version: String,
    product: Option<XmlProduct>,
    tracks: Vec<XmlTrack>,
    location_to_id: HashMap<String, TrackId>,
    playlists: Vec<PlaylistNode>,
    current_track: Option<TrackBuilder>,
    node_stack: Vec<NodeBuilder>,
    next_node_id: u32,
}

impl XmlParserState {
    fn handle_start(&mut self, e: &BytesStart<'_>) -> Result<()> {
        match e.name().as_ref() {
            "DJ_PLAYLISTS" => {
                self.seen_root = true;
                self.version = parse_version_attr(e)?;
            }
            "PRODUCT" => self.product = Some(parse_product(e)?),
            "COLLECTION" => self.in_collection = true,
            "PLAYLISTS" => self.in_playlists = true,
            "TRACK" if self.in_collection && self.current_track.is_none() => {
                self.current_track = Some(parse_track_start(e)?);
            }
            "TRACK" if self.in_playlists => {
                if let Some(top) = self.node_stack.last_mut() {
                    parse_playlist_track_ref(e, top, &self.location_to_id)?;
                }
            }
            "TEMPO" => {
                if let Some(track) = self.current_track.as_mut() {
                    track.tempos.push(parse_tempo(e)?);
                }
            }
            "POSITION_MARK" => {
                if let Some(track) = self.current_track.as_mut() {
                    track.marks.push(parse_position_mark(e)?);
                }
            }
            "NODE" if self.in_playlists => {
                if self.node_stack.len() >= MAX_PLAYLIST_DEPTH {
                    return Err(FormatError::InvalidField {
                        context: "PLAYLISTS",
                        detail: format!(
                            "playlist folder nesting exceeds maximum depth {MAX_PLAYLIST_DEPTH}"
                        ),
                    });
                }
                let node = parse_node_start(e, self.next_node_id)?;
                self.next_node_id = self.next_node_id.saturating_add(1);
                self.node_stack.push(node);
            }
            _ => {}
        }
        Ok(())
    }

    fn handle_empty(&mut self, e: &BytesStart<'_>) -> Result<()> {
        match e.name().as_ref() {
            "DJ_PLAYLISTS" => {
                self.seen_root = true;
                self.version = parse_version_attr(e)?;
            }
            "PRODUCT" => self.product = Some(parse_product(e)?),
            "TRACK" if self.in_collection && self.current_track.is_none() => {
                let built = parse_track_start(e)?.finish()?;
                register_track_locations(&built, &mut self.location_to_id);
                self.tracks.push(built);
            }
            "TRACK" if self.in_playlists => {
                if let Some(top) = self.node_stack.last_mut() {
                    parse_playlist_track_ref(e, top, &self.location_to_id)?;
                }
            }
            "TEMPO" => {
                if let Some(track) = self.current_track.as_mut() {
                    track.tempos.push(parse_tempo(e)?);
                }
            }
            "POSITION_MARK" => {
                if let Some(track) = self.current_track.as_mut() {
                    track.marks.push(parse_position_mark(e)?);
                }
            }
            "NODE" if self.in_playlists => {
                let node = parse_node_start(e, self.next_node_id)?.finish();
                self.next_node_id = self.next_node_id.saturating_add(1);
                push_finished_node(node, &mut self.node_stack, &mut self.playlists);
            }
            _ => {}
        }
        Ok(())
    }

    fn handle_end(&mut self, e: &BytesEnd<'_>) -> Result<()> {
        match e.name().as_ref() {
            "COLLECTION" => self.in_collection = false,
            "PLAYLISTS" => self.in_playlists = false,
            "TRACK" if self.in_collection => {
                if let Some(builder) = self.current_track.take() {
                    let built = builder.finish()?;
                    register_track_locations(&built, &mut self.location_to_id);
                    self.tracks.push(built);
                }
            }
            "NODE" if self.in_playlists => {
                if let Some(builder) = self.node_stack.pop() {
                    let finished = builder.finish();
                    push_finished_node(finished, &mut self.node_stack, &mut self.playlists);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn finish(self) -> Result<RekordboxXml> {
        if !self.seen_root {
            return Err(FormatError::InvalidField {
                context: "rekordbox.xml",
                detail: "missing <DJ_PLAYLISTS> root element".to_owned(),
            });
        }
        Ok(RekordboxXml {
            version: self.version,
            product: self.product,
            tracks: self.tracks,
            playlists: self.playlists,
        })
    }
}

/// Serializes a [`RekordboxXml`] library into Pioneer `rekordbox.xml` (`Version="1.0.0"`) format.
///
/// # Errors
/// Returns [`FormatError`] if XML serialization fails.
pub fn write_rekordbox_xml(doc: &RekordboxXml) -> Result<String> {
    let mut writer = Writer::new_with_indent(Cursor::new(Vec::new()), b' ', 2);
    writer.write_event(Event::Decl(BytesDecl::new("1.0", Some("UTF-8"), None)))?;

    let version = if doc.version.is_empty() {
        "1.0.0"
    } else {
        doc.version.as_str()
    };
    let mut root = BytesStart::new("DJ_PLAYLISTS");
    root.push_attribute(("Version", version));
    writer.write_event(Event::Start(root))?;

    if let Some(prod) = &doc.product {
        let mut elem = BytesStart::new("PRODUCT");
        elem.push_attribute(("Name", prod.name.as_str()));
        elem.push_attribute(("Version", prod.version.as_str()));
        elem.push_attribute(("Company", prod.company.as_str()));
        writer.write_event(Event::Empty(elem))?;
    }

    let entries_str = doc.tracks.len().to_string();
    let mut col = BytesStart::new("COLLECTION");
    col.push_attribute(("Entries", entries_str.as_str()));
    writer.write_event(Event::Start(col))?;

    for track in &doc.tracks {
        write_xml_track(&mut writer, track)?;
    }

    writer.write_event(Event::End(BytesEnd::new("COLLECTION")))?;

    writer.write_event(Event::Start(BytesStart::new("PLAYLISTS")))?;
    for node in &doc.playlists {
        write_xml_playlist_node(&mut writer, node)?;
    }
    writer.write_event(Event::End(BytesEnd::new("PLAYLISTS")))?;

    writer.write_event(Event::End(BytesEnd::new("DJ_PLAYLISTS")))?;

    let bytes = writer.into_inner().into_inner();
    String::from_utf8(bytes).map_err(|e| FormatError::InvalidField {
        context: "rekordbox.xml",
        detail: format!("non-UTF-8 output: {e}"),
    })
}

fn write_xml_track(writer: &mut Writer<Cursor<Vec<u8>>>, track: &XmlTrack) -> Result<()> {
    let meta = &track.metadata;
    let track_id_str = meta
        .numeric_id
        .or_else(|| meta.id.as_u64())
        .unwrap_or(0)
        .to_string();
    let size_str = meta.file_size_bytes.to_string();
    let total_time_str = (u64::from(meta.duration_ms).saturating_add(500) / 1_000).to_string();
    let sample_rate_str = meta.sample_rate_hz.to_string();
    let play_count_str = meta.play_count.to_string();
    let rating_str = (u16::from(meta.rating.min(5)) * 51).to_string();
    let disc_str = meta.disc_number.unwrap_or(0).to_string();
    let track_num_str = meta.track_number.unwrap_or(0).to_string();
    let year_str = meta.year.unwrap_or(0).to_string();
    let bitrate_str = meta.bitrate_kbps.unwrap_or(0).to_string();
    let avg_bpm_str = meta
        .bpm()
        .map_or_else(|| "0.00".to_owned(), |b| format!("{b:.2}"));
    let kind_str = format_to_xml_kind(meta.file_format);
    let location = if track.raw_location.is_empty() {
        encode_rekordbox_location(&meta.file_path)
    } else {
        track.raw_location.clone()
    };

    let mut elem = BytesStart::new("TRACK");
    elem.push_attribute(("TrackID", track_id_str.as_str()));
    elem.push_attribute(("Name", meta.title.as_str()));
    elem.push_attribute(("Artist", meta.artist.as_str()));
    push_optional_track_attrs(&mut elem, meta);
    elem.push_attribute(("Kind", kind_str));
    elem.push_attribute(("Size", size_str.as_str()));
    elem.push_attribute(("TotalTime", total_time_str.as_str()));
    elem.push_attribute(("DiscNumber", disc_str.as_str()));
    elem.push_attribute(("TrackNumber", track_num_str.as_str()));
    elem.push_attribute(("Year", year_str.as_str()));
    elem.push_attribute(("AverageBpm", avg_bpm_str.as_str()));
    elem.push_attribute(("BitRate", bitrate_str.as_str()));
    elem.push_attribute(("SampleRate", sample_rate_str.as_str()));
    elem.push_attribute(("PlayCount", play_count_str.as_str()));
    elem.push_attribute(("Rating", rating_str.as_str()));
    elem.push_attribute(("Location", location.as_str()));

    let has_children =
        !track.tempos.is_empty() || !track.position_marks.is_empty() || !track.cues.is_empty();
    if !has_children {
        writer.write_event(Event::Empty(elem))?;
        return Ok(());
    }

    writer.write_event(Event::Start(elem))?;
    write_track_children(writer, track)?;
    writer.write_event(Event::End(BytesEnd::new("TRACK")))?;
    Ok(())
}

fn push_optional_track_attrs<'a>(elem: &mut BytesStart<'a>, meta: &'a TrackMetadata) {
    if let Some(composer) = &meta.composer {
        elem.push_attribute(("Composer", composer.as_str()));
    }
    if let Some(album) = &meta.album {
        elem.push_attribute(("Album", album.as_str()));
    }
    if let Some(album_artist) = &meta.album_artist {
        elem.push_attribute(("AlbumArtist", album_artist.as_str()));
    }
    if let Some(genre) = &meta.genre {
        elem.push_attribute(("Genre", genre.as_str()));
    }
    if let Some(date_added) = &meta.date_added {
        elem.push_attribute(("DateAdded", date_added.as_str()));
    }
    if let Some(comment) = &meta.comment {
        elem.push_attribute(("Comments", comment.as_str()));
    }
    if let Some(remixer) = &meta.remixer {
        elem.push_attribute(("Remixer", remixer.as_str()));
    }
    if let Some(key) = meta.key {
        elem.push_attribute(("Tonality", key.camelot()));
    }
    if let Some(label) = &meta.label {
        elem.push_attribute(("Label", label.as_str()));
    }
    if let Some(isrc) = &meta.isrc {
        elem.push_attribute(("ISRC", isrc.as_str()));
    }
}

fn write_track_children(writer: &mut Writer<Cursor<Vec<u8>>>, track: &XmlTrack) -> Result<()> {
    for tempo in &track.tempos {
        let inizio = format!("{:.6}", tempo.inizio_sec);
        let bpm = format!("{:.2}", tempo.bpm);
        let metro = format!("{}/{}", tempo.metro_numerator, tempo.metro_denominator);
        let battito = tempo.battito.to_string();
        let mut t = BytesStart::new("TEMPO");
        t.push_attribute(("Inizio", inizio.as_str()));
        t.push_attribute(("Bpm", bpm.as_str()));
        t.push_attribute(("Metro", metro.as_str()));
        t.push_attribute(("Battito", battito.as_str()));
        writer.write_event(Event::Empty(t))?;
    }

    if track.position_marks.is_empty() {
        for cue in &track.cues {
            write_cue_as_position_mark(writer, cue)?;
        }
    } else {
        for mark in &track.position_marks {
            write_position_mark(writer, mark)?;
        }
    }
    Ok(())
}

fn write_cue_as_position_mark(writer: &mut Writer<Cursor<Vec<u8>>>, cue: &Cue) -> Result<()> {
    let mark = XmlPositionMark {
        name: cue.comment.clone(),
        mark_type: if cue.is_loop() {
            XmlPositionMarkType::Loop
        } else {
            XmlPositionMarkType::Cue
        },
        start_sec: f64::from(cue.in_time_ms) / 1_000.0 + f64::from(cue.in_time_us) / 1_000_000.0,
        end_sec: cue
            .out_time_ms
            .map(|ms| f64::from(ms) / 1_000.0 + f64::from(cue.out_time_us) / 1_000_000.0),
        num: match cue.slot {
            CueSlot::Memory => -1,
            CueSlot::Hot(idx) => i32::from(idx),
        },
        rgb: cue.color.map(|c| (c.r, c.g, c.b)),
    };
    write_position_mark(writer, &mark)
}

fn write_position_mark(writer: &mut Writer<Cursor<Vec<u8>>>, mark: &XmlPositionMark) -> Result<()> {
    let type_str = mark.mark_type.code().to_string();
    let start_str = format!("{:.6}", mark.start_sec);
    let end_str = mark.end_sec.map(|e| format!("{e:.6}"));
    let num_str = mark.num.to_string();
    let rgb_strs = mark
        .rgb
        .map(|(r, g, b)| (r.to_string(), g.to_string(), b.to_string()));

    let mut elem = BytesStart::new("POSITION_MARK");
    elem.push_attribute(("Name", mark.name.as_str()));
    elem.push_attribute(("Type", type_str.as_str()));
    elem.push_attribute(("Start", start_str.as_str()));
    if let Some(ref end) = end_str {
        elem.push_attribute(("End", end.as_str()));
    }
    elem.push_attribute(("Num", num_str.as_str()));
    if let Some((ref r, ref g, ref b)) = rgb_strs {
        elem.push_attribute(("Red", r.as_str()));
        elem.push_attribute(("Green", g.as_str()));
        elem.push_attribute(("Blue", b.as_str()));
    }
    writer.write_event(Event::Empty(elem))?;
    Ok(())
}

fn write_xml_playlist_node(
    writer: &mut Writer<Cursor<Vec<u8>>>,
    node: &PlaylistNode,
) -> Result<()> {
    match node {
        PlaylistNode::Folder { name, children, .. } => {
            let count_str = children.len().to_string();
            let mut elem = BytesStart::new("NODE");
            elem.push_attribute(("Type", "0"));
            elem.push_attribute(("Name", name.as_str()));
            elem.push_attribute(("Count", count_str.as_str()));
            if children.is_empty() {
                writer.write_event(Event::Empty(elem))?;
            } else {
                writer.write_event(Event::Start(elem))?;
                for child in children {
                    write_xml_playlist_node(writer, child)?;
                }
                writer.write_event(Event::End(BytesEnd::new("NODE")))?;
            }
        }
        PlaylistNode::Playlist {
            name, track_ids, ..
        } => {
            let entries_str = track_ids.len().to_string();
            let mut elem = BytesStart::new("NODE");
            elem.push_attribute(("Name", name.as_str()));
            elem.push_attribute(("Type", "1"));
            elem.push_attribute(("KeyType", "0"));
            elem.push_attribute(("Entries", entries_str.as_str()));
            if track_ids.is_empty() {
                writer.write_event(Event::Empty(elem))?;
            } else {
                writer.write_event(Event::Start(elem))?;
                for id in track_ids {
                    let key_str = id.as_u64().unwrap_or(0).to_string();
                    let mut track_ref = BytesStart::new("TRACK");
                    track_ref.push_attribute(("Key", key_str.as_str()));
                    writer.write_event(Event::Empty(track_ref))?;
                }
                writer.write_event(Event::End(BytesEnd::new("NODE")))?;
            }
        }
    }
    Ok(())
}

/// Decodes a `rekordbox.xml` `Location` URI (e.g. `file://localhost/Users/dj/My%20Track.mp3`)
/// into a canonical UTF-8 filesystem path.
///
/// # Errors
/// Returns [`FormatError::Utf8`] if percent-decoded bytes are not valid UTF-8.
pub fn decode_rekordbox_location(uri: &str) -> Result<String> {
    let trimmed = uri.trim();
    let stripped = trimmed
        .strip_prefix("file://localhost")
        .or_else(|| trimmed.strip_prefix("file://"))
        .unwrap_or(trimmed);

    let raw = stripped.as_bytes();
    let mut decoded = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%'
            && i + 2 < raw.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(raw[i + 1]), hex_nibble(raw[i + 2]))
        {
            decoded.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        decoded.push(raw[i]);
        i += 1;
    }

    let path = std::str::from_utf8(&decoded)?;
    // Normalize Windows URI path `/C:/Music/foo.mp3` -> `C:/Music/foo.mp3` while keeping `/Users/...` intact.
    let bytes = path.as_bytes();
    if bytes.len() >= 4
        && bytes[0] == b'/'
        && bytes[1].is_ascii_alphabetic()
        && bytes[2] == b':'
        && bytes[3] == b'/'
    {
        Ok(path[1..].to_owned())
    } else {
        Ok(path.to_owned())
    }
}

/// Encodes a UTF-8 filesystem path into a `rekordbox.xml` `file://localhost/...` URI.
#[must_use]
pub fn encode_rekordbox_location(path: &str) -> String {
    let mut out = String::with_capacity(path.len() + 20);
    out.push_str("file://localhost");
    if !path.starts_with('/') {
        out.push('/');
    }
    for &byte in path.as_bytes() {
        let keep =
            byte.is_ascii_alphanumeric() || matches!(byte, b'/' | b'-' | b'_' | b'.' | b'~' | b':');
        if keep {
            out.push(char::from(byte));
        } else {
            out.push('%');
            out.push(upper_hex_char(byte >> 4));
            out.push(upper_hex_char(byte & 0x0F));
        }
    }
    out
}

const fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

const fn upper_hex_char(nibble: u8) -> char {
    match nibble {
        0..=9 => (b'0' + nibble) as char,
        10..=15 => (b'A' + (nibble - 10)) as char,
        _ => '0',
    }
}

struct TrackBuilder {
    metadata: TrackMetadata,
    raw_location: String,
    tempos: Vec<XmlTempo>,
    marks: Vec<XmlPositionMark>,
}

impl TrackBuilder {
    fn finish(self) -> Result<XmlTrack> {
        let beat_grid = expand_tempos_to_beat_grid(&self.tempos, self.metadata.duration_ms)?;
        let mut cues = Vec::new();
        for mark in &self.marks {
            if let Some(cue) = position_mark_to_cue(mark)? {
                cues.push(cue);
            }
        }
        Ok(XmlTrack {
            metadata: self.metadata,
            raw_location: self.raw_location,
            tempos: self.tempos,
            beat_grid,
            cues,
            position_marks: self.marks,
        })
    }
}

struct NodeBuilder {
    id: u32,
    name: String,
    is_folder: bool,
    key_type: u8,
    children: Vec<PlaylistNode>,
    track_ids: Vec<TrackId>,
}

impl NodeBuilder {
    fn finish(self) -> PlaylistNode {
        if self.is_folder {
            PlaylistNode::Folder {
                id: self.id,
                name: self.name,
                children: self.children,
            }
        } else {
            PlaylistNode::Playlist {
                id: self.id,
                name: self.name,
                track_ids: self.track_ids,
            }
        }
    }
}

fn push_finished_node(
    node: PlaylistNode,
    stack: &mut [NodeBuilder],
    roots: &mut Vec<PlaylistNode>,
) {
    if let Some(parent) = stack.last_mut() {
        parent.children.push(node);
    } else {
        roots.push(node);
    }
}

fn register_track_locations(track: &XmlTrack, map: &mut HashMap<String, TrackId>) {
    if !track.raw_location.is_empty() {
        map.insert(track.raw_location.clone(), track.metadata.id);
    }
    if !track.metadata.file_path.is_empty() {
        map.insert(track.metadata.file_path.clone(), track.metadata.id);
    }
}

fn attr_value(attr: &quick_xml::events::attributes::Attribute<'_>) -> Result<String> {
    let val = attr
        .normalized_value(XmlVersion::Implicit1_0)
        .map_err(FormatError::Xml)?;
    Ok(val.into_owned())
}

fn parse_version_attr(elem: &BytesStart<'_>) -> Result<String> {
    for attr_res in elem.attributes() {
        let attr = attr_res.map_err(|e| FormatError::Xml(quick_xml::Error::InvalidAttr(e)))?;
        if attr.key.as_ref() == "Version" {
            return attr_value(&attr);
        }
    }
    Ok(String::new())
}

fn parse_product(elem: &BytesStart<'_>) -> Result<XmlProduct> {
    let mut name = String::new();
    let mut version = String::new();
    let mut company = String::new();
    for attr_res in elem.attributes() {
        let attr = attr_res.map_err(|e| FormatError::Xml(quick_xml::Error::InvalidAttr(e)))?;
        let val = attr_value(&attr)?;
        match attr.key.as_ref() {
            "Name" => name = val,
            "Version" => version = val,
            "Company" => company = val,
            _ => {}
        }
    }
    Ok(XmlProduct {
        name,
        version,
        company,
    })
}

fn non_empty(s: String) -> Option<String> {
    if s.is_empty() { None } else { Some(s) }
}

#[derive(Default)]
struct TrackAttrs {
    track_id_num: Option<u64>,
    title: String,
    artist: String,
    album: Option<String>,
    album_artist: Option<String>,
    remixer: Option<String>,
    composer: Option<String>,
    genre: Option<String>,
    label: Option<String>,
    comment: Option<String>,
    isrc: Option<String>,
    kind_str: String,
    raw_location: String,
    file_size_bytes: u64,
    duration_ms: u32,
    disc_number: Option<u16>,
    track_number: Option<u16>,
    year: Option<u16>,
    bpm_x100: Option<u16>,
    date_added: Option<String>,
    bitrate_kbps: Option<u32>,
    sample_rate_hz: u32,
    play_count: u32,
    rating: u8,
    key: Option<MusicalKey>,
    color_id: Option<u8>,
}

impl TrackAttrs {
    fn apply(&mut self, key: &str, val: String) -> Result<()> {
        match key {
            "TrackID" if !val.trim().is_empty() => {
                self.track_id_num =
                    Some(
                        val.trim()
                            .parse::<u64>()
                            .map_err(|_| FormatError::InvalidField {
                                context: "TRACK",
                                detail: format!("invalid TrackID '{val}'"),
                            })?,
                    );
            }
            "Name" => self.title = val,
            "Artist" => self.artist = val,
            "Album" => self.album = non_empty(val),
            "AlbumArtist" => self.album_artist = non_empty(val),
            "Remixer" => self.remixer = non_empty(val),
            "Composer" => self.composer = non_empty(val),
            "Genre" => self.genre = non_empty(val),
            "Label" => self.label = non_empty(val),
            "Comments" => self.comment = non_empty(val),
            "ISRC" => self.isrc = non_empty(val),
            "Kind" => self.kind_str = val,
            "Location" => self.raw_location = val,
            "Size" => self.file_size_bytes = val.trim().parse::<u64>().unwrap_or(0),
            "TotalTime" => self.duration_ms = parse_total_time_ms(&val),
            "DiscNumber" => self.disc_number = val.trim().parse::<u16>().ok().filter(|&v| v > 0),
            "TrackNumber" => self.track_number = val.trim().parse::<u16>().ok().filter(|&v| v > 0),
            "Year" => self.year = val.trim().parse::<u16>().ok().filter(|&v| v > 0),
            "AverageBpm" => self.bpm_x100 = parse_bpm_x100(&val),
            "DateAdded" => self.date_added = non_empty(val),
            "BitRate" => self.bitrate_kbps = val.trim().parse::<u32>().ok().filter(|&v| v > 0),
            "SampleRate" => self.sample_rate_hz = val.trim().parse::<u32>().unwrap_or(0),
            "PlayCount" => self.play_count = val.trim().parse::<u32>().unwrap_or(0),
            "Rating" => self.rating = parse_rekordbox_rating(&val),
            "Tonality" => self.key = MusicalKey::parse(&val).ok(),
            "Colour" => self.color_id = parse_track_colour_id(&val),
            _ => {}
        }
        Ok(())
    }
}

fn parse_track_start(elem: &BytesStart<'_>) -> Result<TrackBuilder> {
    let mut attrs = TrackAttrs::default();
    for attr_res in elem.attributes() {
        let attr = attr_res.map_err(|e| FormatError::Xml(quick_xml::Error::InvalidAttr(e)))?;
        let val = attr_value(&attr)?;
        attrs.apply(attr.key.as_ref(), val)?;
    }

    let file_path = if attrs.raw_location.is_empty() {
        String::new()
    } else {
        decode_rekordbox_location(&attrs.raw_location)?
    };
    let file_format = infer_track_format(&attrs.kind_str, &file_path);
    let id = attrs
        .track_id_num
        .map_or_else(TrackId::new, TrackId::from_u64);

    let metadata = TrackMetadata {
        id,
        numeric_id: attrs.track_id_num,
        audio_hash: None,
        file_path,
        file_format,
        file_size_bytes: attrs.file_size_bytes,
        title: attrs.title,
        artist: attrs.artist,
        album: attrs.album,
        album_artist: attrs.album_artist,
        remixer: attrs.remixer,
        composer: attrs.composer,
        genre: attrs.genre,
        label: attrs.label,
        comment: attrs.comment,
        isrc: attrs.isrc,
        track_number: attrs.track_number,
        disc_number: attrs.disc_number,
        year: attrs.year,
        duration_ms: attrs.duration_ms,
        sample_rate_hz: attrs.sample_rate_hz,
        channels: 2,
        bitrate_kbps: attrs.bitrate_kbps,
        bpm_x100: attrs.bpm_x100,
        key: attrs.key,
        rating: attrs.rating,
        color_id: attrs.color_id,
        play_count: attrs.play_count,
        date_added: attrs.date_added,
        artwork_id: None,
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: None,
    };

    Ok(TrackBuilder {
        metadata,
        raw_location: attrs.raw_location,
        tempos: Vec::new(),
        marks: Vec::new(),
    })
}

fn parse_tempo(elem: &BytesStart<'_>) -> Result<XmlTempo> {
    let mut inizio_sec: f64 = 0.0;
    let mut bpm: f64 = 0.0;
    let mut metro_numerator: u8 = 4;
    let mut metro_denominator: u8 = 4;
    let mut battito: u16 = 1;

    for attr_res in elem.attributes() {
        let attr = attr_res.map_err(|e| FormatError::Xml(quick_xml::Error::InvalidAttr(e)))?;
        let val = attr_value(&attr)?;
        match attr.key.as_ref() {
            "Inizio" => {
                inizio_sec = parse_non_negative_f64(&val, "TEMPO", "Inizio")?;
            }
            "Bpm" => {
                bpm = parse_non_negative_f64(&val, "TEMPO", "Bpm")?;
            }
            "Metro" => {
                if let Some((num_s, den_s)) = val.trim().split_once('/')
                    && let (Ok(num), Ok(den)) = (num_s.parse::<u8>(), den_s.parse::<u8>())
                    && num > 0
                    && den > 0
                {
                    metro_numerator = num;
                    metro_denominator = den;
                }
            }
            "Battito" => {
                battito = val.trim().parse::<u16>().unwrap_or(1);
            }
            _ => {}
        }
    }

    Ok(XmlTempo {
        inizio_sec,
        bpm,
        metro_numerator,
        metro_denominator,
        battito,
    })
}

fn parse_position_mark(elem: &BytesStart<'_>) -> Result<XmlPositionMark> {
    let mut name = String::new();
    let mut mark_type = XmlPositionMarkType::Cue;
    let mut start_sec: f64 = 0.0;
    let mut end_sec: Option<f64> = None;
    let mut num: i32 = -1;
    let mut red: Option<u8> = None;
    let mut green: Option<u8> = None;
    let mut blue: Option<u8> = None;

    for attr_res in elem.attributes() {
        let attr = attr_res.map_err(|e| FormatError::Xml(quick_xml::Error::InvalidAttr(e)))?;
        let val = attr_value(&attr)?;
        match attr.key.as_ref() {
            "Name" => name = val,
            "Type" => mark_type = XmlPositionMarkType::from_str(&val)?,
            "Start" => start_sec = parse_non_negative_f64(&val, "POSITION_MARK", "Start")?,
            "End" => {
                if !val.trim().is_empty() {
                    end_sec = Some(parse_non_negative_f64(&val, "POSITION_MARK", "End")?);
                }
            }
            "Num" => {
                num = val
                    .trim()
                    .parse::<i32>()
                    .map_err(|_| FormatError::InvalidField {
                        context: "POSITION_MARK",
                        detail: format!("invalid Num '{val}'"),
                    })?;
            }
            "Red" => red = val.trim().parse::<u8>().ok(),
            "Green" => green = val.trim().parse::<u8>().ok(),
            "Blue" => blue = val.trim().parse::<u8>().ok(),
            _ => {}
        }
    }

    let rgb = match (red, green, blue) {
        (Some(r), Some(g), Some(b)) => Some((r, g, b)),
        _ => None,
    };

    Ok(XmlPositionMark {
        name,
        mark_type,
        start_sec,
        end_sec,
        num,
        rgb,
    })
}

fn parse_node_start(elem: &BytesStart<'_>, id: u32) -> Result<NodeBuilder> {
    let mut name = String::new();
    let mut is_folder = true;
    let mut key_type: u8 = 0;

    for attr_res in elem.attributes() {
        let attr = attr_res.map_err(|e| FormatError::Xml(quick_xml::Error::InvalidAttr(e)))?;
        let val = attr_value(&attr)?;
        match attr.key.as_ref() {
            "Name" => name = val,
            "Type" => match val.trim() {
                "0" => is_folder = true,
                "1" => is_folder = false,
                other => {
                    return Err(FormatError::InvalidField {
                        context: "NODE",
                        detail: format!("invalid NODE Type '{other}' (expected 0 or 1)"),
                    });
                }
            },
            "KeyType" => {
                key_type = val.trim().parse::<u8>().unwrap_or(0);
            }
            _ => {}
        }
    }

    Ok(NodeBuilder {
        id,
        name,
        is_folder,
        key_type,
        children: Vec::new(),
        track_ids: Vec::new(),
    })
}

fn parse_playlist_track_ref(
    elem: &BytesStart<'_>,
    playlist: &mut NodeBuilder,
    location_to_id: &HashMap<String, TrackId>,
) -> Result<()> {
    if playlist.is_folder {
        return Ok(());
    }
    for attr_res in elem.attributes() {
        let attr = attr_res.map_err(|e| FormatError::Xml(quick_xml::Error::InvalidAttr(e)))?;
        if attr.key.as_ref() == "Key" {
            let key = attr_value(&attr)?;
            if playlist.key_type == 1 {
                if let Some(&tid) = location_to_id.get(&key) {
                    playlist.track_ids.push(tid);
                } else if let Ok(decoded) = decode_rekordbox_location(&key)
                    && let Some(&tid) = location_to_id.get(&decoded)
                {
                    playlist.track_ids.push(tid);
                }
            } else if let Ok(num) = key.trim().parse::<u64>() {
                playlist.track_ids.push(TrackId::from_u64(num));
            }
            break;
        }
    }
    Ok(())
}

fn parse_non_negative_f64(val: &str, context: &'static str, field: &str) -> Result<f64> {
    let parsed = val
        .trim()
        .parse::<f64>()
        .map_err(|_| FormatError::InvalidField {
            context,
            detail: format!("invalid float for {field}: '{val}'"),
        })?;
    if !parsed.is_finite() || parsed < 0.0 {
        return Err(FormatError::InvalidField {
            context,
            detail: format!("{field} must be finite and non-negative, got {parsed}"),
        });
    }
    Ok(parsed)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn seconds_to_ms_us(sec: f64, context: &'static str) -> Result<(u32, u16)> {
    if !sec.is_finite() || sec < 0.0 {
        return Err(FormatError::InvalidField {
            context,
            detail: format!("timestamp must be finite and non-negative, got {sec}"),
        });
    }
    let total_us_f = (sec * 1_000_000.0).round();
    let max_us = f64::from(u32::MAX) * 1_000.0 + 999.0;
    if !total_us_f.is_finite() || total_us_f < 0.0 || total_us_f > max_us {
        return Err(FormatError::InvalidField {
            context,
            detail: format!("timestamp {sec} s out of range"),
        });
    }
    let total_us = total_us_f as u64;
    let ms = u32::try_from(total_us / 1_000).map_err(|_| FormatError::InvalidField {
        context,
        detail: format!("timestamp {sec} s overflows u32 ms"),
    })?;
    let us = u16::try_from(total_us % 1_000).map_err(|_| FormatError::InvalidField {
        context,
        detail: "microsecond remainder overflow".to_owned(),
    })?;
    Ok((ms, us))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn parse_total_time_ms(val: &str) -> u32 {
    let Ok(secs) = val.trim().parse::<f64>() else {
        return 0;
    };
    if !secs.is_finite() || secs <= 0.0 {
        return 0;
    }
    let ms = (secs * 1_000.0).round();
    if ms >= f64::from(u32::MAX) {
        u32::MAX
    } else {
        ms as u32
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn parse_bpm_x100(val: &str) -> Option<u16> {
    let bpm = val.trim().parse::<f64>().ok()?;
    if !bpm.is_finite() || bpm <= 0.0 {
        return None;
    }
    let scaled = (bpm * 100.0).round();
    if scaled >= 1.0 && scaled <= f64::from(u16::MAX) {
        Some(scaled as u16)
    } else {
        None
    }
}

fn parse_rekordbox_rating(val: &str) -> u8 {
    match val.trim().parse::<u16>().unwrap_or(0) {
        0 => 0,
        1..=5 => val.trim().parse::<u8>().unwrap_or(0),
        6..=51 => 1,
        52..=102 => 2,
        103..=153 => 3,
        154..=204 => 4,
        _ => 5,
    }
}

fn parse_track_colour_id(val: &str) -> Option<u8> {
    let hex = val
        .trim()
        .strip_prefix("0x")
        .or_else(|| val.trim().strip_prefix("0X"))
        .or_else(|| val.trim().strip_prefix('#'))?;
    let rgb = u32::from_str_radix(hex, 16).ok()?;
    let [_, r, g, b] = rgb.to_be_bytes();
    match_memory_color_rgb(r, g, b).map(MemoryCueColor::color_id)
}

fn match_memory_color_rgb(r: u8, g: u8, b: u8) -> Option<MemoryCueColor> {
    MemoryCueColor::ALL
        .into_iter()
        .find(|color| color.rgb() == (r, g, b))
}

fn infer_track_format(kind: &str, file_path: &str) -> TrackFileFormat {
    let lower = kind.to_ascii_lowercase();
    if lower.contains("alac") || lower.contains("apple lossless") {
        return TrackFileFormat::M4aAlac;
    }
    if lower.contains("flac") {
        return TrackFileFormat::Flac;
    }
    if lower.contains("wav") {
        return TrackFileFormat::Wav;
    }
    if lower.contains("aiff") || lower.contains("aif") {
        return TrackFileFormat::Aiff;
    }
    if lower.contains("ogg") {
        return TrackFileFormat::Ogg;
    }
    if lower.contains("m4a") || lower.contains("aac") || lower.contains("mp4") {
        return TrackFileFormat::M4aAac;
    }
    if lower.contains("mp3") || lower.contains("mpeg") {
        return TrackFileFormat::Mp3;
    }

    if let Some((_, ext)) = file_path.rsplit_once('.')
        && let Some(fmt) = TrackFileFormat::from_extension(ext)
    {
        return fmt;
    }
    TrackFileFormat::Mp3
}

const fn format_to_xml_kind(format: TrackFileFormat) -> &'static str {
    match format {
        TrackFileFormat::Mp3 => "MP3 File",
        TrackFileFormat::Flac => "FLAC File",
        TrackFileFormat::Wav => "WAV File",
        TrackFileFormat::Aiff => "AIFF File",
        TrackFileFormat::M4aAac => "M4A File",
        TrackFileFormat::M4aAlac => "ALAC File",
        TrackFileFormat::Ogg => "OGG File",
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn expand_tempos_to_beat_grid(tempos: &[XmlTempo], duration_ms: u32) -> Result<Option<BeatGrid>> {
    let mut valid: Vec<XmlTempo> = tempos
        .iter()
        .copied()
        .filter(|t| t.bpm.is_finite() && t.bpm >= 1.0 && t.bpm <= 655.35)
        .collect();
    if valid.is_empty() {
        return Ok(None);
    }
    valid.sort_by(|a, b| a.inizio_sec.total_cmp(&b.inizio_sec));

    let mode = if valid.len() > 1 {
        BeatAnalysisMode::Dynamic
    } else {
        BeatAnalysisMode::Normal
    };
    let duration_sec = f64::from(duration_ms) / 1_000.0;

    let mut entries: Vec<BeatEntry> = Vec::new();
    let mut last_ts_us: Option<u64> = None;

    for (idx, tempo) in valid.iter().enumerate() {
        let bpm_x100 = (tempo.bpm * 100.0).round() as u16;
        let beat_interval = 60.0 / tempo.bpm;
        let beats_per_bar = u16::from(tempo.metro_numerator.clamp(1, 4));
        let start_beat = if tempo.battito >= 1 && tempo.battito <= beats_per_bar {
            tempo.battito
        } else {
            1
        };

        let seg_end = if let Some(next) = valid.get(idx + 1) {
            next.inizio_sec - (beat_interval * 0.25)
        } else if duration_sec > tempo.inizio_sec {
            duration_sec
        } else {
            tempo.inizio_sec
        };

        let mut step: u32 = 0;
        loop {
            if entries.len() >= MAX_EXPANDED_BEATS {
                break;
            }
            let t_sec = tempo.inizio_sec + f64::from(step) * beat_interval;
            if step > 0 && t_sec > seg_end {
                break;
            }
            let Ok((ms, us)) = seconds_to_ms_us(t_sec, "TEMPO") else {
                break;
            };
            let beat_offset = u16::try_from(
                u32::from(start_beat - 1).wrapping_add(step) % u32::from(beats_per_bar),
            )
            .unwrap_or(0);
            let beat_num = beat_offset + 1;
            let entry = BeatEntry::new(beat_num, bpm_x100, ms, us)?;
            let ts_us = entry.timestamp_us();
            if last_ts_us.is_none_or(|prev| ts_us > prev) {
                entries.push(entry);
                last_ts_us = Some(ts_us);
            }
            step = step.saturating_add(1);
            if step == u32::MAX {
                break;
            }
        }
    }

    if entries.is_empty() {
        Ok(None)
    } else {
        Ok(Some(BeatGrid::new(mode, entries)?))
    }
}

fn position_mark_to_cue(mark: &XmlPositionMark) -> Result<Option<Cue>> {
    if !matches!(
        mark.mark_type,
        XmlPositionMarkType::Cue | XmlPositionMarkType::Loop
    ) {
        return Ok(None);
    }

    let slot = if mark.num < 0 {
        CueSlot::Memory
    } else {
        let idx = u8::try_from(mark.num).map_err(|_| FormatError::InvalidField {
            context: "POSITION_MARK",
            detail: format!("hot cue slot Num={} out of range 0..=15", mark.num),
        })?;
        CueSlot::hot(idx)?
    };

    let (start_ms, start_micros) = seconds_to_ms_us(mark.start_sec, "POSITION_MARK")?;
    let (end_ms, end_micros) = if mark.mark_type == XmlPositionMarkType::Loop {
        match mark.end_sec {
            Some(end) => {
                let (ms, micros) = seconds_to_ms_us(end, "POSITION_MARK")?;
                let start_total_us = u64::from(start_ms) * 1_000 + u64::from(start_micros);
                let end_total_us = u64::from(ms) * 1_000 + u64::from(micros);
                if end_total_us < start_total_us {
                    return Err(FormatError::InvalidField {
                        context: "POSITION_MARK",
                        detail: format!("loop End ({end}) precedes Start ({})", mark.start_sec),
                    });
                }
                (Some(ms), micros)
            }
            None => (None, 0),
        }
    } else {
        (None, 0)
    };

    let color = mark.rgb.map(|(r, g, b)| match slot {
        CueSlot::Memory => {
            let color_id = match_memory_color_rgb(r, g, b).map_or(0, MemoryCueColor::color_id);
            CueColor {
                color_id,
                color_table_index: None,
                r,
                g,
                b,
            }
        }
        CueSlot::Hot(_) => {
            let color_table_index = CueColor::HOT_CUE_PALETTE
                .iter()
                .find(|&&(_, pr, pg, pb)| pr == r && pg == g && pb == b)
                .map(|&(idx, _, _, _)| idx);
            CueColor {
                color_id: 0,
                color_table_index,
                r,
                g,
                b,
            }
        }
    });

    let cue = Cue {
        slot,
        is_active_loop: false,
        in_time_ms: start_ms,
        in_time_us: start_micros,
        out_time_ms: end_ms,
        out_time_us: end_micros,
        color,
        comment: mark.name.clone(),
        loop_fraction: None,
        in_seek_info: None,
        out_seek_info: None,
        mpeg_info: None,
    };
    cue.validate()?;
    Ok(Some(cue))
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    type TestResult = std::result::Result<(), Box<dyn Error>>;

    const SAMPLE_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<DJ_PLAYLISTS Version="1.0.0">
  <PRODUCT Name="rekordbox" Version="7.2.14" Company="AlphaTheta"/>
  <COLLECTION Entries="2">
    <TRACK TrackID="101" Name="Cuerpo &amp; Soul" Artist="Kuff &amp; J.V.O" Composer="J.V.O"
           Album="Summer EP" AlbumArtist="Various" Genre="Tech House" Kind="AIFF File"
           Size="53272480" TotalTime="302" DiscNumber="1" TrackNumber="2" Year="2024"
           AverageBpm="130.00" DateAdded="2024-05-01" BitRate="1411" SampleRate="44100"
           Comments="Peak hour weapon" PlayCount="12" Rating="255"
           Location="file://localhost/Users/dj/Music/Caf%C3%A9%20Mix%20130.aiff"
           Remixer="Club Dub" Tonality="5A" Label="Defected" ISRC="USRC17607839">
      <TEMPO Inizio="0.077029" Bpm="130.00" Metro="4/4" Battito="1"/>
      <POSITION_MARK Name="Intro Mem" Type="0" Start="0.077029" Num="-1" Red="255" Green="18" Blue="123"/>
      <POSITION_MARK Name="Hot A" Type="0" Start="32.000500" Num="0" Red="40" Green="226" Blue="20"/>
      <POSITION_MARK Name="Hot D Loop" Type="4" Start="64.000000" End="71.384615" Num="3" Red="255" Green="166" Blue="0"/>
      <POSITION_MARK Name="Hot H" Type="0" Start="128.500000" Num="7" Red="170" Green="40" Blue="255"/>
      <POSITION_MARK Name="Load" Type="3" Start="0.077029" Num="-1"/>
    </TRACK>
    <TRACK TrackID="102" Name="Dynamic Groove" Artist="Artist B" Kind="FLAC File"
           Size="30000000" TotalTime="10" AverageBpm="124.00" SampleRate="48000"
           Rating="153" Location="file://localhost/C:/Music/Track%20B.flac" Tonality="G#m">
      <TEMPO Inizio="0.000" Bpm="120.00" Metro="4/4" Battito="1"/>
      <TEMPO Inizio="4.000" Bpm="128.00" Metro="4/4" Battito="1"/>
    </TRACK>
  </COLLECTION>
  <PLAYLISTS>
    <NODE Type="0" Name="ROOT" Count="2">
      <NODE Type="0" Name="Club Sets" Count="1">
        <NODE Name="Warmup" Type="1" KeyType="0" Entries="2">
          <TRACK Key="101"/>
          <TRACK Key="102"/>
        </NODE>
      </NODE>
      <NODE Name="By Location" Type="1" KeyType="1" Entries="1">
        <TRACK Key="file://localhost/Users/dj/Music/Caf%C3%A9%20Mix%20130.aiff"/>
      </NODE>
    </NODE>
  </PLAYLISTS>
</DJ_PLAYLISTS>
"#;

    #[test]
    fn parses_rekordbox_xml_collection_beatgrids_cues_and_recursive_playlists() -> TestResult {
        let doc = parse_rekordbox_xml(SAMPLE_XML)?;
        assert_eq!(doc.version, "1.0.0");
        let prod = doc.product.as_ref().ok_or("missing PRODUCT")?;
        assert_eq!(prod.name, "rekordbox");
        assert_eq!(prod.version, "7.2.14");
        assert_eq!(prod.company, "AlphaTheta");

        assert_eq!(doc.tracks.len(), 2);

        // Track 101
        let t1 = &doc.tracks[0];
        assert_eq!(t1.metadata.id, TrackId::from_u64(101));
        assert_eq!(t1.metadata.title, "Cuerpo & Soul");
        assert_eq!(t1.metadata.artist, "Kuff & J.V.O");
        assert_eq!(t1.metadata.file_path, "/Users/dj/Music/Café Mix 130.aiff");
        assert_eq!(t1.metadata.file_format, TrackFileFormat::Aiff);
        assert_eq!(t1.metadata.duration_ms, 302_000);
        assert_eq!(t1.metadata.bpm_x100, Some(13_000));
        assert_eq!(t1.metadata.key, Some(MusicalKey::Cm));
        assert_eq!(t1.metadata.rating, 5);
        assert_eq!(t1.metadata.isrc.as_deref(), Some("USRC17607839"));

        let grid1 = t1.beat_grid.as_ref().ok_or("missing track 101 beatgrid")?;
        assert_eq!(grid1.mode, BeatAnalysisMode::Normal);
        assert_eq!(grid1.entries[0].beat_num, 1);
        assert_eq!(grid1.entries[0].time_ms, 77);
        assert_eq!(grid1.entries[0].time_us, 29);
        assert!(grid1.len() > 600);

        // 4 cues (Memory, Hot A, Hot D Loop, Hot H); Load mark preserved in position_marks
        assert_eq!(t1.position_marks.len(), 5);
        assert_eq!(t1.cues.len(), 4);
        assert_eq!(t1.cues[0].slot, CueSlot::Memory);
        assert_eq!(t1.cues[0].comment, "Intro Mem");
        assert_eq!(t1.cues[0].color.map(|c| c.color_id), Some(1)); // Pink
        assert_eq!(t1.cues[1].slot, CueSlot::Hot(0)); // A
        assert_eq!(t1.cues[1].in_time_ms, 32_000);
        assert_eq!(t1.cues[1].in_time_us, 500);
        assert_eq!(t1.cues[1].color.and_then(|c| c.color_table_index), Some(22));
        assert_eq!(t1.cues[2].slot, CueSlot::Hot(3)); // D
        assert!(t1.cues[2].is_loop());
        assert_eq!(t1.cues[2].out_time_ms, Some(71_384));
        assert_eq!(t1.cues[2].out_time_us, 615);
        assert_eq!(t1.cues[3].slot, CueSlot::Hot(7)); // H

        // Track 102 (Dynamic beatgrid, Windows path, G#m -> Abm, 3 stars)
        let t2 = &doc.tracks[1];
        assert_eq!(t2.metadata.file_path, "C:/Music/Track B.flac");
        assert_eq!(t2.metadata.file_format, TrackFileFormat::Flac);
        assert_eq!(t2.metadata.key, Some(MusicalKey::Abm));
        assert_eq!(t2.metadata.rating, 3);
        let grid2 = t2.beat_grid.as_ref().ok_or("missing track 102 beatgrid")?;
        assert_eq!(grid2.mode, BeatAnalysisMode::Dynamic);
        assert!(grid2.entries.iter().any(|b| b.bpm_x100 == 12_000));
        assert!(grid2.entries.iter().any(|b| b.bpm_x100 == 12_800));

        // Recursive playlists (both KeyType="0" TrackID and KeyType="1" Location)
        let root_children = doc.root_playlists();
        assert_eq!(root_children.len(), 2);
        match &root_children[0] {
            PlaylistNode::Folder { name, children, .. } => {
                assert_eq!(name, "Club Sets");
                assert_eq!(children.len(), 1);
                match &children[0] {
                    PlaylistNode::Playlist {
                        name, track_ids, ..
                    } => {
                        assert_eq!(name, "Warmup");
                        assert_eq!(
                            track_ids,
                            &vec![TrackId::from_u64(101), TrackId::from_u64(102)]
                        );
                    }
                    PlaylistNode::Folder { .. } => return Err("expected Warmup playlist".into()),
                }
            }
            PlaylistNode::Playlist { .. } => return Err("expected Club Sets folder".into()),
        }
        match &root_children[1] {
            PlaylistNode::Playlist {
                name, track_ids, ..
            } => {
                assert_eq!(name, "By Location");
                assert_eq!(track_ids, &vec![TrackId::from_u64(101)]);
            }
            PlaylistNode::Folder { .. } => return Err("expected By Location playlist".into()),
        }

        // Round-trip serialize -> re-parse
        let serialized = write_rekordbox_xml(&doc)?;
        let reparsed = parse_rekordbox_xml(&serialized)?;
        assert_eq!(reparsed.version, doc.version);
        assert_eq!(reparsed.product, doc.product);
        assert_eq!(reparsed.tracks.len(), doc.tracks.len());
        assert_eq!(reparsed.tracks[0].metadata, doc.tracks[0].metadata);
        assert_eq!(reparsed.tracks[0].cues, doc.tracks[0].cues);
        assert_eq!(reparsed.playlists, doc.playlists);
        Ok(())
    }
}
