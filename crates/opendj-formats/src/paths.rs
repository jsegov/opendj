//! USB `/Contents/` NFC/48-char path sanitization, `USBANLZ` UTF-16LE path hash
//! (`23497`/`37813`/`%200003`), and artwork bucket path calculation.
//!
//! Matches rekordbox 7.2.14 exact USB export behavior:
//! - `/Contents/<Artist<=48>/<Album<=48>/<FileName<=48>` with NFC normalization and 10 inhibited
//!   FAT32 characters replaced by `'_'`
//! - `/PIONEER/USBANLZ/P<p1:03X>/<h2:08X>/ANLZ0000.{DAT,EXT,2EX}` deterministic UTF-16LE hash
//! - `/PIONEER/Artwork/%05d/{a,b}<id>{,_m}.jpg` with bucket `(id / 20) + 1`

use unicode_normalization::UnicodeNormalization;

/// Maximum character length for each `/Contents/` path component (`Artist`, `Album`, `FileName`).
pub const MAX_COMPONENT_CHARS: usize = 48;

/// Fallback directory name when track artist is empty or sanitizes to empty.
pub const UNKNOWN_ARTIST: &str = "UnknownArtist";

/// Fallback directory name when track album is empty or sanitizes to empty.
pub const UNKNOWN_ALBUM: &str = "UnknownAlbum";

/// Fallback filename when track filename is empty or sanitizes to empty.
pub const UNKNOWN_TRACK_FILENAME: &str = "UnknownTrack";

/// Exact 10 FAT32/Windows-inhibited characters replaced with `'_'` by rekordbox
/// (`db::inhibitedCharacters`).
pub const INHIBITED_CHARS: [char; 10] = ['/', '\\', ':', '?', '*', '"', '<', '>', '|', '~'];

/// Hash multiplier 1 in `analyzer::CreateAnlzFileFolderPath` (`0x5BC9`).
const USBANLZ_HASH_MUL_1: u32 = 23_497;
/// Hash multiplier 2 in `analyzer::CreateAnlzFileFolderPath` (`0x93B5`).
const USBANLZ_HASH_MUL_2: u32 = 37_813;
/// Prime modulus for the 8-hex `USBANLZ` subdirectory (`0x30D43`).
const USBANLZ_HASH_MOD: u32 = 200_003;

/// Normalizes a Unicode string to NFC (precomposed form) matching rekordbox
/// `convertToPrecomposedUnicode`.
#[must_use]
pub fn normalize_nfc(input: &str) -> String {
    input.nfc().collect()
}

/// Returns `true` if `ch` is one of rekordbox's 10 inhibited FAT32 path characters.
#[must_use]
pub const fn is_inhibited_char(ch: char) -> bool {
    matches!(
        ch,
        '/' | '\\' | ':' | '?' | '*' | '"' | '<' | '>' | '|' | '~'
    )
}

/// Replaces all 10 inhibited characters with `'_'` after normalizing to Unicode NFC.
#[must_use]
pub fn replace_inhibited_chars(input: &str) -> String {
    input
        .nfc()
        .map(|ch| if is_inhibited_char(ch) { '_' } else { ch })
        .collect()
}

/// Sanitizes a single `/Contents/` directory component (`Artist` or `Album`):
/// 1. Unicode NFC normalization
/// 2. 10 inhibited characters replaced with `'_'`
/// 3. Trims leading/trailing whitespace and trailing `'.'`
/// 4. Truncates to at most [`MAX_COMPONENT_CHARS`] (48) Unicode scalar values
/// 5. Re-trims trailing whitespace and `'.'` for FAT32 compliance
/// 6. Falls back to `fallback` if the result is empty
#[must_use]
pub fn sanitize_dir_component(input: &str, fallback: &str) -> String {
    let cleaned = replace_inhibited_chars(input);
    let trimmed = trim_fat32_component(&cleaned);
    let truncated = truncate_chars(trimmed, MAX_COMPONENT_CHARS);
    let final_str = trim_fat32_component(truncated);
    if final_str.is_empty() {
        fallback.to_owned()
    } else {
        final_str.to_owned()
    }
}

/// Sanitizes an exported audio filename to at most [`MAX_COMPONENT_CHARS`] (48) characters while
/// preserving its file extension (e.g. `.mp3`, `.aiff`, `.flac`).
#[must_use]
pub fn sanitize_filename(filename: &str) -> String {
    let cleaned = replace_inhibited_chars(filename);
    let trimmed = trim_fat32_component(&cleaned);
    if trimmed.is_empty() {
        return UNKNOWN_TRACK_FILENAME.to_owned();
    }

    if let Some((stem, ext)) = split_stem_ext(trimmed) {
        let ext_with_dot_chars = ext.chars().count().saturating_add(1);
        if ext_with_dot_chars < MAX_COMPONENT_CHARS {
            let max_stem_chars = MAX_COMPONENT_CHARS - ext_with_dot_chars;
            let trunc_stem = truncate_chars(stem, max_stem_chars);
            let stem_clean = trunc_stem.trim_start();
            if stem_clean.is_empty() {
                return format!("{UNKNOWN_TRACK_FILENAME}.{ext}");
            }
            return format!("{stem_clean}.{ext}");
        }
    }

    let truncated = truncate_chars(trimmed, MAX_COMPONENT_CHARS);
    let final_str = trim_fat32_component(truncated);
    if final_str.is_empty() {
        UNKNOWN_TRACK_FILENAME.to_owned()
    } else {
        final_str.to_owned()
    }
}

/// Builds a sanitized USB `/Contents/<Artist>/<Album>/<FileName>` path.
#[must_use]
pub fn build_contents_path(artist: Option<&str>, album: Option<&str>, filename: &str) -> String {
    let artist_dir = sanitize_dir_component(artist.unwrap_or(""), UNKNOWN_ARTIST);
    let album_dir = sanitize_dir_component(album.unwrap_or(""), UNKNOWN_ALBUM);
    let file = sanitize_filename(filename);
    format!("/Contents/{artist_dir}/{album_dir}/{file}")
}

/// Sanitizes `filename` and resolves collisions using a numeric suffix (`_1`, `_2`, ...) while
/// keeping total filename length `<= 48` characters and preserving the extension.
///
/// The `exists` predicate should return `true` if a candidate filename is already taken.
#[must_use]
pub fn disambiguate_filename<F>(filename: &str, mut exists: F) -> String
where
    F: FnMut(&str) -> bool,
{
    let base = sanitize_filename(filename);
    if !exists(&base) {
        return base;
    }

    let (stem, ext) = match split_stem_ext(&base) {
        Some((s, e)) => (s.to_owned(), Some(e.to_owned())),
        None => (base.clone(), None),
    };

    for counter in 1_u32..=u32::MAX {
        let suffix = format!("_{counter}");
        let suffix_chars = suffix.chars().count();
        let candidate = if let Some(ref ext_str) = ext {
            let reserved = suffix_chars
                .saturating_add(1)
                .saturating_add(ext_str.chars().count());
            if reserved < MAX_COMPONENT_CHARS {
                let max_stem = MAX_COMPONENT_CHARS - reserved;
                let trunc = truncate_chars(&stem, max_stem);
                format!("{trunc}{suffix}.{ext_str}")
            } else {
                let max_total = MAX_COMPONENT_CHARS.saturating_sub(suffix_chars);
                let trunc = truncate_chars(&base, max_total);
                format!("{trunc}{suffix}")
            }
        } else {
            let max_stem = MAX_COMPONENT_CHARS.saturating_sub(suffix_chars);
            let trunc = truncate_chars(&stem, max_stem);
            format!("{trunc}{suffix}")
        };

        if !exists(&candidate) {
            return candidate;
        }
    }

    base
}

/// Builds a sanitized `/Contents/<Artist>/<Album>/<FileName>` path and disambiguates filename
/// collisions against `exists` (which receives the full `/Contents/...` candidate path).
#[must_use]
pub fn disambiguate_contents_path<F>(
    artist: Option<&str>,
    album: Option<&str>,
    filename: &str,
    mut exists: F,
) -> String
where
    F: FnMut(&str) -> bool,
{
    let artist_dir = sanitize_dir_component(artist.unwrap_or(""), UNKNOWN_ARTIST);
    let album_dir = sanitize_dir_component(album.unwrap_or(""), UNKNOWN_ALBUM);
    let prefix = format!("/Contents/{artist_dir}/{album_dir}/");
    let unique_file = disambiguate_filename(filename, |candidate_file| {
        let full = format!("{prefix}{candidate_file}");
        exists(&full)
    });
    format!("{prefix}{unique_file}")
}

/// ANLZ companion file extensions on exported Pioneer USB drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnlzFileExt {
    /// Legacy analysis file (`ANLZ0000.DAT`).
    Dat,
    /// Extended analysis file (`ANLZ0000.EXT`).
    Ext,
    /// 3-band waveform / extended v2 analysis file (`ANLZ0000.2EX`).
    Ex2,
}

impl AnlzFileExt {
    /// Uppercase filename extension without leading dot.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dat => "DAT",
            Self::Ext => "EXT",
            Self::Ex2 => "2EX",
        }
    }
}

/// Deterministic `USBANLZ` folder hash computed from a drive-relative `/Contents/...` path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UsbAnlzHash {
    /// 7-bit top-level bucket (`0x00..=0x7F`, formatted as `P000`..`P07F`).
    pub p1: u8,
    /// Prime-modulo hash (`0..200_003`, formatted as 8 uppercase hex digits).
    pub h2: u32,
}

impl UsbAnlzHash {
    /// Computes the exact rekordbox `USBANLZ` hash (`analyzer::CreateAnlzFileFolderPath`) from a
    /// drive-relative audio file path (e.g. `"/Contents/Artist/Album/Track.mp3"`).
    #[must_use]
    pub fn from_device_path(device_audio_path: &str) -> Self {
        let mut h: u32 = 0;
        for code_unit in device_audio_path.encode_utf16() {
            h = h
                .wrapping_mul(USBANLZ_HASH_MUL_1)
                .wrapping_add(u32::from(code_unit));
            h = h
                .wrapping_mul(USBANLZ_HASH_MUL_2)
                .wrapping_add(u32::from(code_unit));
        }
        let h2 = h % USBANLZ_HASH_MOD;
        let p1_u32 = (h2 & 0x01)
            | ((h2 >> 1) & 0x02)
            | ((h2 >> 4) & 0x04)
            | ((h2 >> 4) & 0x08)
            | ((h2 >> 5) & 0x10)
            | ((h2 >> 8) & 0x20)
            | ((h2 >> 10) & 0x40);
        // `p1_u32` is masked to 7 bits (`0x00..=0x7F`), so conversion to `u8` always succeeds.
        let p1 = u8::try_from(p1_u32).unwrap_or(0);
        Self { p1, h2 }
    }

    /// Relative folder segment `"P<p1:03X>/<h2:08X>"`.
    #[must_use]
    pub fn folder_segment(self) -> String {
        format!("P{:03X}/{:08X}", self.p1, self.h2)
    }

    /// Drive-relative folder path `"/PIONEER/USBANLZ/P<p1:03X>/<h2:08X>"`.
    #[must_use]
    pub fn folder_path(self) -> String {
        format!("/PIONEER/USBANLZ/P{:03X}/{:08X}", self.p1, self.h2)
    }

    /// Drive-relative file path for a specific collision slot index (`0` -> `ANLZ0000.<EXT>`).
    #[must_use]
    pub fn file_path(self, index: u16, ext: AnlzFileExt) -> String {
        format!(
            "/PIONEER/USBANLZ/P{:03X}/{:08X}/ANLZ{:04X}.{}",
            self.p1,
            self.h2,
            index,
            ext.as_str()
        )
    }

    /// Default `.DAT` path (`ANLZ0000.DAT`).
    #[must_use]
    pub fn dat_path(self) -> String {
        self.file_path(0, AnlzFileExt::Dat)
    }

    /// Default `.EXT` path (`ANLZ0000.EXT`).
    #[must_use]
    pub fn ext_path(self) -> String {
        self.file_path(0, AnlzFileExt::Ext)
    }

    /// Default `.2EX` path (`ANLZ0000.2EX`).
    #[must_use]
    pub fn ex2_path(self) -> String {
        self.file_path(0, AnlzFileExt::Ex2)
    }
}

/// Companion ANLZ paths (`.DAT`, `.EXT`, `.2EX`) for a single exported track.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UsbAnlzTriplet {
    /// Underlying hash bucket and digest.
    pub hash: UsbAnlzHash,
    /// Collision counter (`0` for `ANLZ0000.*`, incremented on hash collision).
    pub index: u16,
    /// Drive-relative `.DAT` path (stored in `export.pdb` `DJDBCONTENT` `slot[14]`).
    pub dat: String,
    /// Drive-relative `.EXT` path.
    pub ext: String,
    /// Drive-relative `.2EX` path.
    pub ex2: String,
}

/// Computes the exact `USBANLZ` folder hash from a drive-relative `/Contents/...` audio path.
#[must_use]
pub fn usbanlz_hash(device_audio_path: &str) -> UsbAnlzHash {
    UsbAnlzHash::from_device_path(device_audio_path)
}

/// Computes the default drive-relative `ANLZ0000.DAT` path for `device_audio_path`.
#[must_use]
pub fn usbanlz_dat_path(device_audio_path: &str) -> String {
    UsbAnlzHash::from_device_path(device_audio_path).dat_path()
}

/// Builds the `.DAT`/`.EXT`/`.2EX` triplet for `device_audio_path` at collision slot `index`.
#[must_use]
pub fn usbanlz_triplet(device_audio_path: &str, index: u16) -> UsbAnlzTriplet {
    let hash = UsbAnlzHash::from_device_path(device_audio_path);
    UsbAnlzTriplet {
        hash,
        index,
        dat: hash.file_path(index, AnlzFileExt::Dat),
        ext: hash.file_path(index, AnlzFileExt::Ext),
        ex2: hash.file_path(index, AnlzFileExt::Ex2),
    }
}

/// Resolves a `USBANLZ` hash collision by incrementing `ANLZ%04X.DAT` (`0x0000..=0xFFFF`) until
/// `exists(&dat_path)` returns `false`.
///
/// Returns `None` only if all 65,536 slots in the bucket are occupied.
#[must_use]
pub fn resolve_usbanlz_triplet<F>(device_audio_path: &str, mut exists: F) -> Option<UsbAnlzTriplet>
where
    F: FnMut(&str) -> bool,
{
    let hash = UsbAnlzHash::from_device_path(device_audio_path);
    for index in 0..=u16::MAX {
        let dat = hash.file_path(index, AnlzFileExt::Dat);
        if !exists(&dat) {
            return Some(UsbAnlzTriplet {
                hash,
                index,
                dat,
                ext: hash.file_path(index, AnlzFileExt::Ext),
                ex2: hash.file_path(index, AnlzFileExt::Ex2),
            });
        }
    }
    None
}

/// Target library flavor for `/PIONEER/Artwork/%05d/{a,b}<id>{,_m}.jpg`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArtworkLibrary {
    /// Legacy `DeviceSQL` (`export.pdb` `DJDBIMAGE`): prefix `'a'`.
    LegacyPdb,
    /// Device Library Plus / `OneLibrary` (`exportLibrary.db`): prefix `'b'`.
    DeviceLibraryPlus,
}

impl ArtworkLibrary {
    /// Filename prefix character (`'a'` for legacy PDB, `'b'` for Device Library Plus).
    #[must_use]
    pub const fn prefix(self) -> char {
        match self {
            Self::LegacyPdb => 'a',
            Self::DeviceLibraryPlus => 'b',
        }
    }
}

/// Exported artwork JPEG resolution variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArtworkSize {
    /// Base 80×80 thumbnail (`a<id>.jpg`).
    Small,
    /// Medium 240×240 thumbnail (`a<id>_m.jpg`).
    Medium,
}

impl ArtworkSize {
    /// Filename suffix before `.jpg` (`""` or `"_m"`).
    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Small => "",
            Self::Medium => "_m",
        }
    }
}

/// Computes the 1-based artwork directory bucket number: `(artwork_id / 20) + 1`.
///
/// IDs `1..=19` map to bucket `00001`, `20..=39` to `00002`, ..., `320..=339` to `00017`, etc.
#[must_use]
pub const fn artwork_bucket(artwork_id: u32) -> u32 {
    (artwork_id / 20) + 1
}

/// Formats the exact drive-relative artwork path `/PIONEER/Artwork/%05d/{a,b}<id>{,_m}.jpg`.
#[must_use]
pub fn artwork_path(artwork_id: u32, library: ArtworkLibrary, size: ArtworkSize) -> String {
    let bucket = artwork_bucket(artwork_id);
    let prefix = library.prefix();
    let suffix = size.suffix();
    format!("/PIONEER/Artwork/{bucket:05}/{prefix}{artwork_id}{suffix}.jpg")
}

/// Formats the legacy `export.pdb` 80×80 artwork path `/PIONEER/Artwork/%05d/a<id>.jpg`.
#[must_use]
pub fn legacy_artwork_path(artwork_id: u32) -> String {
    artwork_path(artwork_id, ArtworkLibrary::LegacyPdb, ArtworkSize::Small)
}

/// Formats the legacy `export.pdb` 240×240 artwork path `/PIONEER/Artwork/%05d/a<id>_m.jpg`.
#[must_use]
pub fn legacy_artwork_medium_path(artwork_id: u32) -> String {
    artwork_path(artwork_id, ArtworkLibrary::LegacyPdb, ArtworkSize::Medium)
}

fn trim_fat32_component(s: &str) -> &str {
    s.trim().trim_end_matches('.').trim()
}

fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &s[..byte_idx],
        None => s,
    }
}

fn split_stem_ext(filename: &str) -> Option<(&str, &str)> {
    let dot_idx = filename.rfind('.')?;
    let (stem, rest) = filename.split_at(dot_idx);
    let ext = &rest[1..];
    if stem.is_empty() || ext.is_empty() {
        None
    } else {
        Some((stem, ext))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn nfc_normalization_precomposes_nfd() {
        // "Sudame\u{0301}rica" (NFD) -> "Sudam\u{00e9}rica" (NFC)
        let nfd = "Sudame\u{0301}rica";
        let nfc = normalize_nfc(nfd);
        assert_eq!(nfc, "Sudam\u{00e9}rica");
        assert_eq!(nfc.chars().count(), 10);
    }

    #[test]
    fn inhibited_characters_replaced_with_underscore() {
        assert_eq!(
            replace_inhibited_chars(r#"a/b\c:d?e*f"g<h>i|j~k"#),
            "a_b_c_d_e_f_g_h_i_j_k"
        );
        assert_eq!(
            sanitize_dir_component("Famax / Mala Fama / Yafama", UNKNOWN_ALBUM),
            "Famax _ Mala Fama _ Yafama"
        );
    }

    #[test]
    fn dir_sanitization_fallbacks_and_truncation() {
        assert_eq!(sanitize_dir_component("", UNKNOWN_ARTIST), UNKNOWN_ARTIST);
        assert_eq!(
            sanitize_dir_component("   ...  ", UNKNOWN_ALBUM),
            UNKNOWN_ALBUM
        );
        let long_artist = "&ME, Rampa, Adam Port, Keinemusik, Alan Dixon, Arabic Piano";
        let sanitized = sanitize_dir_component(long_artist, UNKNOWN_ARTIST);
        assert_eq!(sanitized.chars().count(), 48);
        assert_eq!(
            sanitized,
            "&ME, Rampa, Adam Port, Keinemusik, Alan Dixon, A"
        );
    }

    #[test]
    fn filename_truncation_preserves_extension() {
        let long_name = "The Weeknd - Popular (Vidojean X Oliver Loenn Afro Remix).mp3";
        let sanitized = sanitize_filename(long_name);
        assert_eq!(sanitized.chars().count(), 48);
        assert_eq!(
            sanitized,
            "The Weeknd - Popular (Vidojean X Oliver Loen.mp3"
        );
    }

    #[test]
    fn filename_collision_disambiguation_respects_48_char_cap() {
        let mut taken = HashSet::new();
        let name = "Very Long Track Title That Definitely Exceeds Forty Eight Characters.aiff";
        let first = disambiguate_filename(name, |c| taken.contains(c));
        assert_eq!(first.chars().count(), 48);
        assert!(first.strip_suffix(".aiff").is_some());
        taken.insert(first.clone());

        let second = disambiguate_filename(name, |c| taken.contains(c));
        assert_eq!(second.chars().count(), 48);
        assert!(second.strip_suffix("_1.aiff").is_some());
        assert_ne!(first, second);
        taken.insert(second);

        let third = disambiguate_filename(name, |c| taken.contains(c));
        assert_eq!(third.chars().count(), 48);
        assert!(third.strip_suffix("_2.aiff").is_some());
    }

    #[test]
    fn usbanlz_hash_matches_observed_rekordbox_vectors() {
        // Real vectors verified from exported `export.pdb`:
        let p1 = "/Contents/Alex Culross, Tyla/UnknownAlbum/Tyla - Water (Alex Culross Rework).wav";
        assert_eq!(
            usbanlz_dat_path(p1),
            "/PIONEER/USBANLZ/P017/0002975D/ANLZ0000.DAT"
        );

        let p2 = "/Contents/&ME, Rampa, Adam Port, Keinemusik, Alan Dixon, A/Thandaza/Thandaza_(feat._Alan_Dixon,_Arabic_Piano)_&.aiff";
        assert_eq!(
            usbanlz_dat_path(p2),
            "/PIONEER/USBANLZ/P076/0001AA74/ANLZ0000.DAT"
        );

        let p3 = "/Contents/Vidojean X Oliver Loenn, Kanye West/UnknownAlbum/Kanye West - Love Lockdown (Vidojean X Olive.mp3";
        assert_eq!(
            usbanlz_dat_path(p3),
            "/PIONEER/USBANLZ/P041/00018531/ANLZ0000.DAT"
        );
    }

    #[test]
    fn usbanlz_collision_resolution_increments_hex_slot() {
        let path = "/Contents/Artist/Album/Track.mp3";
        let mut occupied = HashSet::new();
        let t0 = resolve_usbanlz_triplet(path, |p| occupied.contains(p));
        assert!(t0.is_some());
        if let Some(t) = t0 {
            assert_eq!(t.index, 0);
            assert!(t.dat.ends_with("/ANLZ0000.DAT"));
            assert!(t.ext.ends_with("/ANLZ0000.EXT"));
            assert!(t.ex2.ends_with("/ANLZ0000.2EX"));
            occupied.insert(t.dat);
        }

        let t1 = resolve_usbanlz_triplet(path, |p| occupied.contains(p));
        assert!(t1.is_some());
        if let Some(t) = t1 {
            assert_eq!(t.index, 1);
            assert!(t.dat.ends_with("/ANLZ0001.DAT"));
            assert!(t.ext.ends_with("/ANLZ0001.EXT"));
            assert!(t.ex2.ends_with("/ANLZ0001.2EX"));
        }
    }

    #[test]
    fn artwork_bucketing_matches_observed_boundaries() {
        assert_eq!(artwork_bucket(1), 1);
        assert_eq!(artwork_bucket(19), 1);
        assert_eq!(artwork_bucket(20), 2);
        assert_eq!(artwork_bucket(39), 2);
        assert_eq!(artwork_bucket(339), 17);
        assert_eq!(artwork_bucket(340), 18);

        assert_eq!(legacy_artwork_path(1), "/PIONEER/Artwork/00001/a1.jpg");
        assert_eq!(
            legacy_artwork_medium_path(1),
            "/PIONEER/Artwork/00001/a1_m.jpg"
        );
        assert_eq!(
            artwork_path(340, ArtworkLibrary::DeviceLibraryPlus, ArtworkSize::Small),
            "/PIONEER/Artwork/00018/b340.jpg"
        );
        assert_eq!(
            artwork_path(340, ArtworkLibrary::DeviceLibraryPlus, ArtworkSize::Medium),
            "/PIONEER/Artwork/00018/b340_m.jpg"
        );
    }
}
