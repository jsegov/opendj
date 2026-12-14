//! `opendj inspect <file>` — inspects ANLZ `.DAT`/`.EXT`/`.2EX`, `export.pdb`, `exportExt.pdb`,
//! `*SETTING*.DAT`, `RBFLTR.DAT`, `djprofile.nxs`, and `rekordbox.xml` files.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use opendj_core::PlaylistNode;
use opendj_formats::anlz::{AnlzFile, AnlzSection, CueListType, PMAI_TAG};
use opendj_formats::pdb::{
    EXPORT_EXT_PDB_TABLE_COUNT, EXPORT_PDB_TABLE_COUNT, ExportExtPdb, ExportPdb, PDB_PAGE_SIZE,
    parse_file_header,
};
use opendj_formats::settings::{
    DEVSETTING_FILE_LEN, DJMMYSETTING_FILE_LEN, DJPROFILE_FILE_LEN, DevSetting, DjProfile,
    DjmMySetting, MYSETTING_FILE_LEN, MySetting, MySetting2, RbFltr, SETTING_HEADER_BODY_LEN,
};
use opendj_formats::xml::{RekordboxXml, parse_rekordbox_xml_bytes};
use serde::Serialize;

use crate::CliError;

/// Structured inspection output serialized for `--json` or formatted cleanly for humans.
#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InspectReport {
    Anlz {
        path: String,
        file_size_bytes: usize,
        section_count: usize,
        sections: Vec<AnlzSectionSummary>,
    },
    ExportPdb {
        path: String,
        file_size_bytes: usize,
        page_size: u32,
        table_count: u32,
        sequence: u32,
        tracks: usize,
        artists: usize,
        albums: usize,
        genres: usize,
        labels: usize,
        keys: usize,
        playlists: usize,
        playlist_entries: usize,
        artwork: usize,
        sample_tracks: Vec<String>,
    },
    ExportExtPdb {
        path: String,
        file_size_bytes: usize,
        page_size: u32,
        table_count: u32,
        sequence: u32,
        my_tags: usize,
        song_my_tags: usize,
        content_options: usize,
        cue_options: usize,
        histories: usize,
        recommend_likes: usize,
    },
    Setting {
        path: String,
        file_size_bytes: usize,
        setting_kind: &'static str,
        brand: String,
        software: String,
        version: String,
        crc_verified: bool,
        detail: String,
    },
    RbFltr {
        path: String,
        file_size_bytes: usize,
        brand: String,
        device: String,
        version: String,
        condition_count: usize,
    },
    DjProfile {
        path: String,
        file_size_bytes: usize,
        username: String,
    },
    RekordboxXml {
        path: String,
        file_size_bytes: usize,
        xml_version: String,
        product: Option<String>,
        tracks: usize,
        tracks_with_beatgrid: usize,
        total_cues: usize,
        folders: usize,
        playlists: usize,
    },
}

/// Summary of a single ANLZ section inside a `PMAI` container.
#[derive(Debug, Serialize)]
pub struct AnlzSectionSummary {
    pub tag: String,
    pub detail: String,
}

/// Parses and inspects `path`, returning a structured [`InspectReport`].
///
/// # Errors
/// Returns [`CliError`] if reading or recognizing/parsing the file fails.
pub fn inspect_file(path: &Path) -> Result<InspectReport, CliError> {
    let bytes = fs::read(path)?;
    let path_str = path.display().to_string();
    let size = bytes.len();

    if bytes.starts_with(&PMAI_TAG) {
        return inspect_anlz(path_str, &bytes);
    }

    if bytes.starts_with(b"FMAI") {
        let fltr = RbFltr::from_bytes(&bytes)?;
        return Ok(InspectReport::RbFltr {
            path: path_str,
            file_size_bytes: size,
            brand: fltr.brand,
            device: fltr.device,
            version: fltr.version,
            condition_count: fltr.conditions.len(),
        });
    }

    if looks_like_xml(path, &bytes) {
        let doc = parse_rekordbox_xml_bytes(&bytes)?;
        return Ok(summarize_xml(path_str, size, &doc));
    }

    if looks_like_pdb(&bytes) {
        return inspect_pdb(path_str, &bytes);
    }

    if let Some(report) = try_inspect_setting(path, &path_str, &bytes)? {
        return Ok(report);
    }

    Err(CliError::UnsupportedFile(format!(
        "unrecognized Pioneer/rekordbox file format: '{path_str}' ({size} bytes)"
    )))
}

/// Formats an [`InspectReport`] into clean human-readable lines.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn format_human(report: &InspectReport) -> String {
    let mut out = String::new();
    match report {
        InspectReport::Anlz {
            path,
            file_size_bytes,
            section_count,
            sections,
        } => {
            let _ = writeln!(
                out,
                "Format: ANLZ (PMAI)\nPath: {path}\nSize: {file_size_bytes} bytes\nSections ({section_count}):"
            );
            for sec in sections {
                let _ = writeln!(out, "  - {}: {}", sec.tag, sec.detail);
            }
        }
        InspectReport::ExportPdb {
            path,
            file_size_bytes,
            page_size,
            table_count,
            sequence,
            tracks,
            artists,
            albums,
            genres,
            labels,
            keys,
            playlists,
            playlist_entries,
            artwork,
            sample_tracks,
        } => {
            let _ = writeln!(
                out,
                "Format: DeviceSQL export.pdb\nPath: {path}\nSize: {file_size_bytes} bytes (page={page_size}, tables={table_count}, seq={sequence})"
            );
            let _ = writeln!(
                out,
                "Rows: tracks={tracks}, artists={artists}, albums={albums}, genres={genres}, labels={labels}, keys={keys}, playlists={playlists} ({playlist_entries} links), artwork={artwork}"
            );
            if !sample_tracks.is_empty() {
                let _ = writeln!(out, "Sample tracks:");
                for t in sample_tracks {
                    let _ = writeln!(out, "  - {t}");
                }
            }
        }
        InspectReport::ExportExtPdb {
            path,
            file_size_bytes,
            page_size,
            table_count,
            sequence,
            my_tags,
            song_my_tags,
            content_options,
            cue_options,
            histories,
            recommend_likes,
        } => {
            let _ = writeln!(
                out,
                "Format: DeviceSQL exportExt.pdb\nPath: {path}\nSize: {file_size_bytes} bytes (page={page_size}, tables={table_count}, seq={sequence})"
            );
            let _ = writeln!(
                out,
                "Rows: my_tags={my_tags}, song_my_tags={song_my_tags}, content_options={content_options}, cue_options={cue_options}, histories={histories}, recommend_likes={recommend_likes}"
            );
        }
        InspectReport::Setting {
            path,
            file_size_bytes,
            setting_kind,
            brand,
            software,
            version,
            crc_verified,
            detail,
        } => {
            let _ = writeln!(
                out,
                "Format: {setting_kind}\nPath: {path}\nSize: {file_size_bytes} bytes\nHeader: brand='{brand}', software='{software}', version='{version}'\nCRC-16-XMODEM: {}\nDetail: {detail}",
                if *crc_verified { "valid" } else { "invalid" }
            );
        }
        InspectReport::RbFltr {
            path,
            file_size_bytes,
            brand,
            device,
            version,
            condition_count,
        } => {
            let _ = writeln!(
                out,
                "Format: RBFLTR.DAT (FMAI)\nPath: {path}\nSize: {file_size_bytes} bytes\nDevice: brand='{brand}', model='{device}', version='{version}'\nConditions: {condition_count}"
            );
        }
        InspectReport::DjProfile {
            path,
            file_size_bytes,
            username,
        } => {
            let _ = writeln!(
                out,
                "Format: djprofile.nxs\nPath: {path}\nSize: {file_size_bytes} bytes\nUsername: {username}"
            );
        }
        InspectReport::RekordboxXml {
            path,
            file_size_bytes,
            xml_version,
            product,
            tracks,
            tracks_with_beatgrid,
            total_cues,
            folders,
            playlists,
        } => {
            let prod = product.as_deref().unwrap_or("(unspecified)");
            let _ = writeln!(
                out,
                "Format: rekordbox.xml (DJ_PLAYLISTS v{xml_version})\nPath: {path}\nSize: {file_size_bytes} bytes\nProduct: {prod}\nCollection: tracks={tracks} ({tracks_with_beatgrid} with beatgrid, {total_cues} cues)\nPlaylists: folders={folders}, playlists={playlists}"
            );
        }
    }
    out
}

fn inspect_anlz(path: String, bytes: &[u8]) -> Result<InspectReport, CliError> {
    let anlz = AnlzFile::parse(bytes)?;
    let sections = anlz.sections.iter().map(summarize_anlz_section).collect();
    Ok(InspectReport::Anlz {
        path,
        file_size_bytes: bytes.len(),
        section_count: anlz.sections.len(),
        sections,
    })
}

fn summarize_anlz_section(section: &AnlzSection) -> AnlzSectionSummary {
    let tag = String::from_utf8_lossy(&section.tag()).into_owned();
    let detail = match section {
        AnlzSection::Ppth(s) => format!("path='{}'", s.path),
        AnlzSection::Pvbr(s) => {
            let non_zero = s.entries.iter().take(400).filter(|&&v| v > 0).count();
            let total = s.entries.get(400).copied().unwrap_or(0);
            format!(
                "{} entries ({non_zero} non-zero offsets, total_bytes={total})",
                s.entries.len()
            )
        }
        AnlzSection::Pvb2(s) => format!(
            "{} seek points (total_samples={})",
            s.seek_points.len(),
            s.total_samples
        ),
        AnlzSection::Pqtz(s) => {
            let first_bpm = s
                .beats
                .first()
                .map_or(0.0, |b| f64::from(b.bpm_x100) / 100.0);
            format!("{} beats (first_bpm={first_bpm:.2})", s.beats.len())
        }
        AnlzSection::Pqt2(s) => format!(
            "{} sub-ms offsets (checksum=0x{:08x}, mode={})",
            s.time_us.len(),
            s.pqtz_checksum,
            s.beat_analysis_type
        ),
        AnlzSection::Pwav(s) => format!("{} preview mono columns", s.entries.len()),
        AnlzSection::Pwv2(s) => format!("{} tiny preview columns", s.entries.len()),
        AnlzSection::Pwv3(s) => {
            format!("{} detailed mono columns @ {} fps", s.entries.len(), s.fps)
        }
        AnlzSection::Pwv4(s) => format!("{} preview RGB columns (6x i8)", s.entries.len()),
        AnlzSection::Pwv5(s) => format!("{} detailed RGB columns @ {} fps", s.entries.len(), s.fps),
        AnlzSection::Pwv6(s) => format!("{} preview 3-band columns", s.entries.len()),
        AnlzSection::Pwv7(s) => {
            format!(
                "{} detailed 3-band columns @ {} fps",
                s.entries.len(),
                s.fps
            )
        }
        AnlzSection::Pwvc(s) => format!(
            "gains=[low={}%, mid={}%, high={}%]",
            s.low_coef, s.mid_coef, s.high_coef
        ),
        AnlzSection::Pcob(s) => format!(
            "{} list: {} legacy cues",
            cue_list_label(s.list_type),
            s.entries.len()
        ),
        AnlzSection::Pco2(s) => format!(
            "{} list: {} extended cues",
            cue_list_label(s.list_type),
            s.entries.len()
        ),
        AnlzSection::Pssi(s) => format!(
            "{} phrases (mood={:?}, scrambled={})",
            s.phrases.len(),
            s.mood,
            s.scrambled
        ),
        AnlzSection::Pvdi(s) => format!(
            "{} vocal frames (sr={} Hz, hop={})",
            s.levels.len(),
            s.sample_rate_hz,
            s.hop_samples
        ),
        AnlzSection::Unknown(u) => format!(
            "opaque section ({} payload bytes, len_header={})",
            u.payload.len(),
            u.len_header
        ),
    };
    AnlzSectionSummary { tag, detail }
}

const fn cue_list_label(list_type: CueListType) -> &'static str {
    match list_type {
        CueListType::Memory => "memory",
        CueListType::Hot => "hot",
    }
}

fn looks_like_pdb(bytes: &[u8]) -> bool {
    let Ok(hdr) = parse_file_header(bytes) else {
        return false;
    };
    (hdr.len_page as usize == PDB_PAGE_SIZE)
        && (hdr.num_tables == EXPORT_PDB_TABLE_COUNT
            || hdr.num_tables == EXPORT_EXT_PDB_TABLE_COUNT)
}

fn inspect_pdb(path: String, bytes: &[u8]) -> Result<InspectReport, CliError> {
    let hdr = parse_file_header(bytes)?;
    if hdr.num_tables == EXPORT_PDB_TABLE_COUNT {
        let pdb = ExportPdb::from_bytes(bytes)?;
        let sample_tracks = pdb
            .tracks
            .iter()
            .take(5)
            .map(|t| {
                format!(
                    "#{} '{}' ({:.2} BPM)",
                    t.id,
                    t.title,
                    f64::from(t.tempo) / 100.0
                )
            })
            .collect();
        return Ok(InspectReport::ExportPdb {
            path,
            file_size_bytes: bytes.len(),
            page_size: hdr.len_page,
            table_count: hdr.num_tables,
            sequence: pdb.sequence,
            tracks: pdb.tracks.len(),
            artists: pdb.artists.len(),
            albums: pdb.albums.len(),
            genres: pdb.genres.len(),
            labels: pdb.labels.len(),
            keys: pdb.keys.len(),
            playlists: pdb.playlist_tree.len(),
            playlist_entries: pdb.playlist_entries.len(),
            artwork: pdb.artwork.len(),
            sample_tracks,
        });
    }

    let ext = ExportExtPdb::from_bytes(bytes)?;
    Ok(InspectReport::ExportExtPdb {
        path,
        file_size_bytes: bytes.len(),
        page_size: hdr.len_page,
        table_count: hdr.num_tables,
        sequence: ext.sequence,
        my_tags: ext.my_tags.len(),
        song_my_tags: ext.song_my_tags.len(),
        content_options: ext.content_options.len(),
        cue_options: ext.cue_options.len(),
        histories: ext.histories.len(),
        recommend_likes: ext.recommend_likes.len(),
    })
}

fn looks_like_xml(path: &Path, bytes: &[u8]) -> bool {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("xml"))
    {
        return true;
    }
    let trimmed = bytes
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(&bytes[..0], |i| &bytes[i..]);
    trimmed.starts_with(b"<?xml") || trimmed.starts_with(b"<DJ_PLAYLISTS")
}

fn summarize_xml(path: String, file_size_bytes: usize, doc: &RekordboxXml) -> InspectReport {
    let tracks_with_beatgrid = doc.tracks.iter().filter(|t| t.beat_grid.is_some()).count();
    let total_cues: usize = doc.tracks.iter().map(|t| t.cues.len()).sum();
    let (folders, playlists) = count_playlist_nodes(doc.root_playlists());
    let product = doc
        .product
        .as_ref()
        .map(|p| format!("{} {} ({})", p.name, p.version, p.company));

    InspectReport::RekordboxXml {
        path,
        file_size_bytes,
        xml_version: doc.version.clone(),
        product,
        tracks: doc.tracks.len(),
        tracks_with_beatgrid,
        total_cues,
        folders,
        playlists,
    }
}

fn count_playlist_nodes(nodes: &[PlaylistNode]) -> (usize, usize) {
    let mut folders = 0_usize;
    let mut playlists = 0_usize;
    for node in nodes {
        match node {
            PlaylistNode::Folder { children, .. } => {
                folders += 1;
                let (cf, cp) = count_playlist_nodes(children);
                folders += cf;
                playlists += cp;
            }
            PlaylistNode::Playlist { .. } => {
                playlists += 1;
            }
        }
    }
    (folders, playlists)
}

fn try_inspect_setting(
    path: &Path,
    path_str: &str,
    bytes: &[u8],
) -> Result<Option<InspectReport>, CliError> {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_uppercase();

    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("nxs"))
        && bytes.len() == DJPROFILE_FILE_LEN
    {
        let profile = DjProfile::from_bytes(bytes)?;
        return Ok(Some(InspectReport::DjProfile {
            path: path_str.to_owned(),
            file_size_bytes: bytes.len(),
            username: profile.username,
        }));
    }

    let has_setting_hdr = bytes.len() >= 4
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == SETTING_HEADER_BODY_LEN;
    if !has_setting_hdr {
        return Ok(None);
    }

    if bytes.len() == DEVSETTING_FILE_LEN {
        let s = DevSetting::from_bytes(bytes)?;
        return Ok(Some(InspectReport::Setting {
            path: path_str.to_owned(),
            file_size_bytes: bytes.len(),
            setting_kind: "DEVSETTING.DAT",
            brand: s.header.brand,
            software: s.header.software,
            version: s.header.version,
            crc_verified: true,
            detail: format!(
                "version={}, wave_disp_style={}",
                s.version, s.wave_disp_style
            ),
        }));
    }

    if bytes.len() == DJMMYSETTING_FILE_LEN {
        let s = DjmMySetting::from_bytes(bytes)?;
        return Ok(Some(InspectReport::Setting {
            path: path_str.to_owned(),
            file_size_bytes: bytes.len(),
            setting_kind: "DJMMYSETTING.DAT",
            brand: s.header.brand,
            software: s.header.software,
            version: s.header.version,
            crc_verified: true,
            detail: format!("version={}, inner_len={}", s.version, s.inner_len),
        }));
    }

    if bytes.len() == MYSETTING_FILE_LEN {
        if file_name.contains("MYSETTING2") {
            let s = MySetting2::from_bytes(bytes)?;
            return Ok(Some(InspectReport::Setting {
                path: path_str.to_owned(),
                file_size_bytes: bytes.len(),
                setting_kind: "MYSETTING2.DAT",
                brand: s.header.brand,
                software: s.header.software,
                version: s.header.version,
                crc_verified: true,
                detail: format!(
                    "vinyl_speed_adjust={}, jog_display_mode={}, pad_brightness={}",
                    s.vinyl_speed_adjust, s.jog_display_mode, s.pad_button_brightness
                ),
            }));
        }
        if let Ok(s) = MySetting::from_bytes(bytes) {
            return Ok(Some(InspectReport::Setting {
                path: path_str.to_owned(),
                file_size_bytes: bytes.len(),
                setting_kind: "MYSETTING.DAT",
                brand: s.header.brand,
                software: s.header.software,
                version: s.header.version,
                crc_verified: true,
                detail: format!(
                    "version={}, on_air={}, lcd_brightness={}",
                    s.version, s.on_air_function, s.lcd_brightness
                ),
            }));
        }
        let s = MySetting2::from_bytes(bytes)?;
        return Ok(Some(InspectReport::Setting {
            path: path_str.to_owned(),
            file_size_bytes: bytes.len(),
            setting_kind: "MYSETTING2.DAT",
            brand: s.header.brand,
            software: s.header.software,
            version: s.header.version,
            crc_verified: true,
            detail: format!(
                "vinyl_speed_adjust={}, jog_display_mode={}",
                s.vinyl_speed_adjust, s.jog_display_mode
            ),
        }));
    }

    Ok(None)
}
