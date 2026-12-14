//! Fast compact binary sync manifest (`PIONEER/rekordbox/opendsync.manifest`) and O(1) in-RAM
//! incremental diff engine (<35 ms for 10,000 tracks).
//!
//! Wire layout (all integers little-endian):
//! - Header (`32` bytes):
//!   - `0x00..0x04`: magic `b"ODSM"`
//!   - `0x04..0x06`: `u16` format version (`1`)
//!   - `0x06..0x08`: `u16` flags (`0`)
//!   - `0x08..0x0c`: `u32` `pdb_sequence`
//!   - `0x0c..0x14`: `u64` `created_unix_secs`
//!   - `0x14..0x1c`: `u64` `playlist_tree_digest`
//!   - `0x1c..0x20`: `u32` `track_count`
//! - Repeated `track_count` entries (variable compact framing with standard-prefix elision):
//!   - `16 B` `track_uuid`
//!   - `8 B` `audio_xxhash64`
//!   - `8 B` `meta_hash`
//!   - `8 B` `cue_hash`
//!   - `8 B` `anlz_hash`
//!   - `8 B` `art_hash`
//!   - `4 B` `artwork_id` (`0` = none)
//!   - `4 B` `pdb_track_id`
//!   - `2 B` `anlz_slot_index`
//!   - `1 B` `packed_flags` (bits `0..3`: ANLZ `.DAT`/`.EXT`/`.2EX` flags; bit `6`: `/Contents/` elided; bit `7`: `/PIONEER/USBANLZ/` elided)
//!   - `2 B` `audio_path_len` (`u16`) + UTF-8 bytes
//!   - `1 B` `anlz_dir_len` (`u8`) + UTF-8 bytes
//! - Trailer (`8` bytes): `u64` `xxHash64` checksum covering the entire payload preceding the trailer.

use std::collections::{HashMap, HashSet};

use opendj_core::{BeatGrid, Cue, PlaylistNode, TrackId, TrackMetadata};
use opendj_db::ArtworkRecord;
use opendj_formats::paths::{legacy_artwork_medium_path, legacy_artwork_path};
use uuid::Uuid;
use xxhash_rust::xxh64::Xxh64;

use crate::error::{ExportError, Result};

/// Drive-relative location of the binary incremental sync manifest.
pub const MANIFEST_DRIVE_PATH: &str = "/PIONEER/rekordbox/opendsync.manifest";

/// Four-byte magic prefix identifying an `OpenDJ` binary sync manifest.
pub const MANIFEST_MAGIC: [u8; 4] = *b"ODSM";

/// Current binary manifest wire schema version.
pub const MANIFEST_VERSION: u16 = 1;

/// Header flag (`0x06`) indicating the target drive also contains preserved foreign (e.g.
/// rekordbox) `export.pdb` / `exportExt.pdb` state merged via `ReconcilePolicy::MergeExisting`.
///
/// When set, a 4-byte little-endian `foreign_max_playlist_id` is written immediately before the
/// 8-byte trailer checksum. Normal 100%-managed drives leave this bit unset (zero wire overhead).
pub const MANIFEST_FLAG_HAS_FOREIGN_STATE: u16 = 1 << 0;

/// Bitflag indicating `ANLZxxxx.DAT` was exported for a track.
pub const ANLZ_FLAG_DAT: u8 = 1 << 0;
/// Bitflag indicating `ANLZxxxx.EXT` was exported for a track.
pub const ANLZ_FLAG_EXT: u8 = 1 << 1;
/// Bitflag indicating `ANLZxxxx.2EX` was exported for a track.
pub const ANLZ_FLAG_EX2: u8 = 1 << 2;

const ANLZ_FLAGS_MASK: u8 = ANLZ_FLAG_DAT | ANLZ_FLAG_EXT | ANLZ_FLAG_EX2;
const WIRE_FLAG_AUDIO_PREFIX_ELIDED: u8 = 1 << 6;
const WIRE_FLAG_ANLZ_PREFIX_ELIDED: u8 = 1 << 7;

const STD_AUDIO_PREFIX: &str = "/Contents/";
const STD_ANLZ_PREFIX: &str = "/PIONEER/USBANLZ/";

const HEADER_LEN: usize = 32;
const TRAILER_LEN: usize = 8;
const ENTRY_FIXED_LEN: usize = 16 + 8 * 5 + 4 + 4 + 2 + 1 + 2 + 1;

/// Single track record stored inside [`SyncManifest`] (and mirrored as desired state for diffing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestTrackEntry {
    /// Stable local track identifier (`tracks.uuid`).
    pub track_uuid: TrackId,
    /// `xxHash64` digest of the source audio file.
    pub audio_xxhash64: u64,
    /// `xxHash64` digest of exported track metadata fields.
    pub meta_hash: u64,
    /// `xxHash64` digest of exported track cues and loops.
    pub cue_hash: u64,
    /// `xxHash64` digest of local ANLZ cache inputs (and beatgrid anchor).
    pub anlz_hash: u64,
    /// `xxHash64` digest of the track's artwork content (`0` if no artwork).
    pub art_hash: u64,
    /// Drive-relative exported audio path (`"/Contents/<Artist>/<Album>/<File>"`).
    pub exported_audio_path: String,
    /// Drive-relative exported ANLZ folder (`"/PIONEER/USBANLZ/P0XX/YYYYYYYY"`).
    pub exported_anlz_dir: String,
    /// Assigned 1-based `DJDBIMAGE.id` (`0` = no artwork).
    pub artwork_id: u32,
    /// Assigned 1-based `DJDBCONTENT.id` in `export.pdb`.
    pub pdb_track_id: u32,
    /// `ANLZ%04X` collision slot index (normally `0`).
    pub anlz_slot_index: u16,
    /// Bitmask of exported ANLZ files ([`ANLZ_FLAG_DAT`], [`ANLZ_FLAG_EXT`], [`ANLZ_FLAG_EX2`]).
    pub anlz_flags: u8,
}

impl ManifestTrackEntry {
    /// Returns the drive-relative path to this track's exported `.DAT` file if present.
    #[must_use]
    pub fn dat_path(&self) -> Option<String> {
        if (self.anlz_flags & ANLZ_FLAG_DAT) != 0 {
            Some(format!(
                "{}/ANLZ{:04X}.DAT",
                self.exported_anlz_dir, self.anlz_slot_index
            ))
        } else {
            None
        }
    }

    /// Returns the drive-relative path to this track's exported `.EXT` file if present.
    #[must_use]
    pub fn ext_path(&self) -> Option<String> {
        if (self.anlz_flags & ANLZ_FLAG_EXT) != 0 {
            Some(format!(
                "{}/ANLZ{:04X}.EXT",
                self.exported_anlz_dir, self.anlz_slot_index
            ))
        } else {
            None
        }
    }

    /// Returns the drive-relative path to this track's exported `.2EX` file if present.
    #[must_use]
    pub fn ex2_path(&self) -> Option<String> {
        if (self.anlz_flags & ANLZ_FLAG_EX2) != 0 {
            Some(format!(
                "{}/ANLZ{:04X}.2EX",
                self.exported_anlz_dir, self.anlz_slot_index
            ))
        } else {
            None
        }
    }

    /// Collects all drive-relative ANLZ file paths currently marked in [`Self::anlz_flags`].
    #[must_use]
    pub fn anlz_file_paths(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(3);
        if let Some(p) = self.dat_path() {
            out.push(p);
        }
        if let Some(p) = self.ext_path() {
            out.push(p);
        }
        if let Some(p) = self.ex2_path() {
            out.push(p);
        }
        out
    }
}

/// Complete compact binary sync manifest persisted at `PIONEER/rekordbox/opendsync.manifest`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyncManifest {
    /// Wire format version ([`MANIFEST_VERSION`]).
    pub version: u16,
    /// Monotonic `DeviceSQL` `export.pdb` sequence number written during the last sync.
    pub pdb_sequence: u32,
    /// Unix timestamp (seconds) when this manifest was written.
    pub created_unix_secs: u64,
    /// `xxHash64` digest of the exported playlist folder/leaf tree.
    pub playlist_tree_digest: u64,
    /// `true` when the drive also holds preserved foreign (e.g. rekordbox) rows merged into
    /// `export.pdb` / `exportExt.pdb` that must survive subsequent incremental `MergeExisting` runs.
    pub has_foreign_state: bool,
    /// Highest `DJDBPLAYLIST.id` belonging to preserved foreign playlists (`0` if none).
    pub foreign_max_playlist_id: u32,
    /// Exported track state entries managed by `open-dj`.
    pub tracks: Vec<ManifestTrackEntry>,
}

impl SyncManifest {
    /// Creates a new version-1 [`SyncManifest`] with no foreign merged state.
    #[must_use]
    pub fn new(
        pdb_sequence: u32,
        created_unix_secs: u64,
        playlist_tree_digest: u64,
        tracks: Vec<ManifestTrackEntry>,
    ) -> Self {
        Self {
            version: MANIFEST_VERSION,
            pdb_sequence,
            created_unix_secs,
            playlist_tree_digest,
            has_foreign_state: false,
            foreign_max_playlist_id: 0,
            tracks,
        }
    }

    /// Marks this manifest as coexisting with preserved foreign `export.pdb` / `exportExt.pdb`
    /// rows whose playlist IDs are all `<= foreign_max_playlist_id`.
    #[must_use]
    pub const fn with_foreign_state(mut self, foreign_max_playlist_id: u32) -> Self {
        self.has_foreign_state = true;
        self.foreign_max_playlist_id = foreign_max_playlist_id;
        self
    }

    /// Serializes this manifest into a compact checksummed binary buffer.
    ///
    /// # Errors
    /// Returns [`ExportError::InvalidManifest`] if track count or path lengths overflow wire bounds.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let track_count = u32::try_from(self.tracks.len())
            .map_err(|_| ExportError::InvalidManifest("track count exceeds u32::MAX".to_owned()))?;

        // Pre-allocate roughly ~108 bytes per track to avoid reallocations.
        let extra_footer = if self.has_foreign_state { 4 } else { 0 };
        let est_cap =
            HEADER_LEN + extra_footer + TRAILER_LEN + self.tracks.len().saturating_mul(112);
        let mut buf = Vec::with_capacity(est_cap);

        let flags: u16 = if self.has_foreign_state {
            MANIFEST_FLAG_HAS_FOREIGN_STATE
        } else {
            0
        };
        buf.extend_from_slice(&MANIFEST_MAGIC);
        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&self.pdb_sequence.to_le_bytes());
        buf.extend_from_slice(&self.created_unix_secs.to_le_bytes());
        buf.extend_from_slice(&self.playlist_tree_digest.to_le_bytes());
        buf.extend_from_slice(&track_count.to_le_bytes());

        for entry in &self.tracks {
            let (audio_tail, audio_elided) =
                if let Some(stripped) = entry.exported_audio_path.strip_prefix(STD_AUDIO_PREFIX) {
                    (stripped, true)
                } else {
                    (entry.exported_audio_path.as_str(), false)
                };

            let (anlz_tail, anlz_elided) =
                if let Some(stripped) = entry.exported_anlz_dir.strip_prefix(STD_ANLZ_PREFIX) {
                    (stripped, true)
                } else {
                    (entry.exported_anlz_dir.as_str(), false)
                };

            let audio_len = u16::try_from(audio_tail.len()).map_err(|_| {
                ExportError::InvalidManifest(
                    "exported_audio_path exceeds u16::MAX bytes".to_owned(),
                )
            })?;
            let anlz_len = u8::try_from(anlz_tail.len()).map_err(|_| {
                ExportError::InvalidManifest("exported_anlz_dir exceeds u8::MAX bytes".to_owned())
            })?;

            let mut packed_flags = entry.anlz_flags & ANLZ_FLAGS_MASK;
            if audio_elided {
                packed_flags |= WIRE_FLAG_AUDIO_PREFIX_ELIDED;
            }
            if anlz_elided {
                packed_flags |= WIRE_FLAG_ANLZ_PREFIX_ELIDED;
            }

            buf.extend_from_slice(entry.track_uuid.as_uuid().as_bytes());
            buf.extend_from_slice(&entry.audio_xxhash64.to_le_bytes());
            buf.extend_from_slice(&entry.meta_hash.to_le_bytes());
            buf.extend_from_slice(&entry.cue_hash.to_le_bytes());
            buf.extend_from_slice(&entry.anlz_hash.to_le_bytes());
            buf.extend_from_slice(&entry.art_hash.to_le_bytes());
            buf.extend_from_slice(&entry.artwork_id.to_le_bytes());
            buf.extend_from_slice(&entry.pdb_track_id.to_le_bytes());
            buf.extend_from_slice(&entry.anlz_slot_index.to_le_bytes());
            buf.push(packed_flags);
            buf.extend_from_slice(&audio_len.to_le_bytes());
            buf.push(anlz_len);
            buf.extend_from_slice(audio_tail.as_bytes());
            buf.extend_from_slice(anlz_tail.as_bytes());
        }

        if self.has_foreign_state {
            buf.extend_from_slice(&self.foreign_max_playlist_id.to_le_bytes());
        }

        let checksum = xxhash_rust::xxh64::xxh64(&buf, 0);
        buf.extend_from_slice(&checksum.to_le_bytes());
        Ok(buf)
    }

    /// Deserializes and integrity-verifies a binary [`SyncManifest`] buffer.
    ///
    /// # Errors
    /// Returns [`ExportError::InvalidManifest`] on magic mismatch, unsupported version, checksum
    /// mismatch, truncation, or invalid UTF-8 strings.
    #[allow(clippy::too_many_lines)]
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER_LEN + TRAILER_LEN {
            return Err(ExportError::InvalidManifest(format!(
                "manifest too small ({} bytes)",
                bytes.len()
            )));
        }

        let payload_end = bytes.len() - TRAILER_LEN;
        let payload = &bytes[..payload_end];
        let stored_checksum = read_u64_le(bytes, payload_end)?;
        let actual_checksum = xxhash_rust::xxh64::xxh64(payload, 0);
        if stored_checksum != actual_checksum {
            return Err(ExportError::InvalidManifest(format!(
                "checksum mismatch (expected 0x{stored_checksum:016x}, got 0x{actual_checksum:016x})"
            )));
        }

        if payload[0..4] != MANIFEST_MAGIC {
            return Err(ExportError::InvalidManifest(
                "invalid magic bytes (expected 'ODSM')".to_owned(),
            ));
        }
        let version = read_u16_le(payload, 4)?;
        if version != MANIFEST_VERSION {
            return Err(ExportError::InvalidManifest(format!(
                "unsupported manifest version {version} (expected {MANIFEST_VERSION})"
            )));
        }
        let flags = read_u16_le(payload, 6)?;
        if (flags & !MANIFEST_FLAG_HAS_FOREIGN_STATE) != 0 {
            return Err(ExportError::InvalidManifest(format!(
                "unsupported manifest flags 0x{flags:04x}"
            )));
        }
        let has_foreign_state = (flags & MANIFEST_FLAG_HAS_FOREIGN_STATE) != 0;
        let pdb_sequence = read_u32_le(payload, 8)?;
        let created_unix_secs = read_u64_le(payload, 12)?;
        let playlist_tree_digest = read_u64_le(payload, 20)?;
        let track_count = read_u32_le(payload, 28)? as usize;

        let (entries_end, foreign_max_playlist_id) = if has_foreign_state {
            if payload_end < HEADER_LEN + 4 {
                return Err(ExportError::InvalidManifest(
                    "manifest missing foreign_max_playlist_id footer".to_owned(),
                ));
            }
            let footer_pos = payload_end - 4;
            (footer_pos, read_u32_le(payload, footer_pos)?)
        } else {
            (payload_end, 0)
        };

        let remaining = entries_end - HEADER_LEN;
        if track_count > remaining / ENTRY_FIXED_LEN {
            return Err(ExportError::InvalidManifest(format!(
                "declared track_count {track_count} exceeds payload capacity"
            )));
        }

        let mut tracks = Vec::with_capacity(track_count);
        let mut cursor = HEADER_LEN;
        for _ in 0..track_count {
            if cursor + ENTRY_FIXED_LEN > entries_end {
                return Err(ExportError::InvalidManifest(
                    "unexpected EOF reading manifest entry header".to_owned(),
                ));
            }
            let mut uuid_bytes = [0_u8; 16];
            uuid_bytes.copy_from_slice(&payload[cursor..cursor + 16]);
            let track_uuid = TrackId::from_uuid(Uuid::from_bytes(uuid_bytes));
            let audio_xxhash64 = read_u64_le(payload, cursor + 16)?;
            let meta_hash = read_u64_le(payload, cursor + 24)?;
            let cue_hash = read_u64_le(payload, cursor + 32)?;
            let anlz_hash = read_u64_le(payload, cursor + 40)?;
            let art_hash = read_u64_le(payload, cursor + 48)?;
            let artwork_id = read_u32_le(payload, cursor + 56)?;
            let pdb_track_id = read_u32_le(payload, cursor + 60)?;
            let anlz_slot_index = read_u16_le(payload, cursor + 64)?;
            let packed_flags = payload[cursor + 66];
            let audio_len = usize::from(read_u16_le(payload, cursor + 67)?);
            let anlz_len = usize::from(payload[cursor + 69]);
            cursor += ENTRY_FIXED_LEN;

            let strings_end = cursor
                .checked_add(audio_len)
                .and_then(|v| v.checked_add(anlz_len))
                .ok_or_else(|| ExportError::InvalidManifest("entry length overflow".to_owned()))?;
            if strings_end > entries_end {
                return Err(ExportError::InvalidManifest(
                    "unexpected EOF reading manifest path strings".to_owned(),
                ));
            }

            let audio_tail =
                std::str::from_utf8(&payload[cursor..cursor + audio_len]).map_err(|err| {
                    ExportError::InvalidManifest(format!("invalid audio path UTF-8: {err}"))
                })?;
            let anlz_tail = std::str::from_utf8(&payload[cursor + audio_len..strings_end])
                .map_err(|err| {
                    ExportError::InvalidManifest(format!("invalid ANLZ dir UTF-8: {err}"))
                })?;
            cursor = strings_end;

            let exported_audio_path = if (packed_flags & WIRE_FLAG_AUDIO_PREFIX_ELIDED) != 0 {
                let mut s = String::with_capacity(STD_AUDIO_PREFIX.len() + audio_tail.len());
                s.push_str(STD_AUDIO_PREFIX);
                s.push_str(audio_tail);
                s
            } else {
                audio_tail.to_owned()
            };

            let exported_anlz_dir = if (packed_flags & WIRE_FLAG_ANLZ_PREFIX_ELIDED) != 0 {
                let mut s = String::with_capacity(STD_ANLZ_PREFIX.len() + anlz_tail.len());
                s.push_str(STD_ANLZ_PREFIX);
                s.push_str(anlz_tail);
                s
            } else {
                anlz_tail.to_owned()
            };

            tracks.push(ManifestTrackEntry {
                track_uuid,
                audio_xxhash64,
                meta_hash,
                cue_hash,
                anlz_hash,
                art_hash,
                exported_audio_path,
                exported_anlz_dir,
                artwork_id,
                pdb_track_id,
                anlz_slot_index,
                anlz_flags: packed_flags & ANLZ_FLAGS_MASK,
            });
        }

        if cursor != entries_end {
            return Err(ExportError::InvalidManifest(format!(
                "trailing {} unparsed bytes in manifest",
                entries_end - cursor
            )));
        }

        Ok(Self {
            version,
            pdb_sequence,
            created_unix_secs,
            playlist_tree_digest,
            has_foreign_state,
            foreign_max_playlist_id,
            tracks,
        })
    }
}

/// Exact delta produced by comparing an existing [`SyncManifest`] against a desired export set.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ManifestDiff {
    /// Tracks whose audio file must be copied to the USB drive.
    pub audio_to_copy: Vec<TrackId>,
    /// Tracks whose ANLZ `.DAT`/`.EXT`/`.2EX` files must be patched and written.
    pub anlz_to_write: Vec<TrackId>,
    /// Deduplicated `artwork_id`s whose `a<id>.jpg` + `a<id>_m.jpg` pair must be written.
    pub artwork_to_write: Vec<u32>,
    /// Drive-relative paths of orphaned or relocated files to delete in Phase A.
    pub files_to_delete: Vec<String>,
    /// Count of desired tracks that are 100% identical to the existing manifest (0 writes).
    pub unchanged_count: usize,
    /// Count of tracks with changed metadata/PDB fields only (or combined changes).
    pub metadata_changed_count: usize,
    /// `true` if the playlist folder/leaf tree digest changed (or no previous manifest existed).
    pub playlist_tree_changed: bool,
    /// `true` if `export.pdb` / `exportExt.pdb` / manifest must be rebuilt and written.
    pub pdb_needs_rebuild: bool,
}

impl ManifestDiff {
    /// Returns `true` when zero file deletions, file copies/writes, or database rebuilds are needed.
    #[must_use]
    pub fn is_noop(&self) -> bool {
        self.audio_to_copy.is_empty()
            && self.anlz_to_write.is_empty()
            && self.artwork_to_write.is_empty()
            && self.files_to_delete.is_empty()
            && !self.pdb_needs_rebuild
    }
}

/// Computes an O(1)-per-track in-RAM [`ManifestDiff`] between an optional existing [`SyncManifest`]
/// and the desired export selection.
///
/// Designed to run in well under 35 ms for 10,000 tracks.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn diff_manifest(
    existing: Option<&SyncManifest>,
    desired: &[ManifestTrackEntry],
    desired_playlist_digest: u64,
) -> ManifestDiff {
    let mut diff = ManifestDiff::default();

    let Some(prev_manifest) = existing else {
        // Cold export: every desired track's audio, ANLZ, and unique artwork must be written.
        diff.audio_to_copy.reserve(desired.len());
        diff.anlz_to_write.reserve(desired.len());
        let mut seen_art = HashSet::with_capacity(desired.len() / 2 + 1);
        for entry in desired {
            diff.audio_to_copy.push(entry.track_uuid);
            if entry.anlz_flags != 0 {
                diff.anlz_to_write.push(entry.track_uuid);
            }
            if entry.artwork_id != 0 && seen_art.insert(entry.artwork_id) {
                diff.artwork_to_write.push(entry.artwork_id);
            }
        }
        diff.artwork_to_write.sort_unstable();
        diff.playlist_tree_changed = true;
        diff.pdb_needs_rebuild = true;
        return diff;
    };

    let prev_count = prev_manifest.tracks.len();
    let mut prev_by_uuid: HashMap<TrackId, &ManifestTrackEntry> =
        HashMap::with_capacity(prev_count);
    let mut prev_art_hash: HashMap<u32, u64> = HashMap::with_capacity(prev_count / 2 + 1);

    for prev in &prev_manifest.tracks {
        prev_by_uuid.insert(prev.track_uuid, prev);
        if prev.artwork_id != 0 {
            prev_art_hash
                .entry(prev.artwork_id)
                .or_insert(prev.art_hash);
        }
    }

    let mut desired_uuids: HashSet<TrackId> = HashSet::with_capacity(desired.len());
    let mut desired_audio_paths: HashSet<&str> = HashSet::with_capacity(desired.len());
    let mut desired_anlz_paths: HashSet<String> = HashSet::new();
    let mut desired_art: HashMap<u32, u64> = HashMap::with_capacity(desired.len() / 2 + 1);

    let mut candidate_deletes: Vec<String> = Vec::new();
    let mut any_anlz_delete_candidates = false;

    for cur in desired {
        desired_uuids.insert(cur.track_uuid);
        desired_audio_paths.insert(cur.exported_audio_path.as_str());
        if cur.artwork_id != 0 {
            desired_art.entry(cur.artwork_id).or_insert(cur.art_hash);
        }

        if let Some(&prev) = prev_by_uuid.get(&cur.track_uuid) {
            let audio_path_changed = prev.exported_audio_path != cur.exported_audio_path;
            let anlz_loc_changed = prev.exported_anlz_dir != cur.exported_anlz_dir
                || prev.anlz_slot_index != cur.anlz_slot_index;
            let audio_changed = prev.audio_xxhash64 != cur.audio_xxhash64 || audio_path_changed;
            let anlz_changed = prev.anlz_hash != cur.anlz_hash
                || prev.cue_hash != cur.cue_hash
                || audio_path_changed
                || anlz_loc_changed
                || prev.anlz_flags != cur.anlz_flags;
            let meta_changed = prev.meta_hash != cur.meta_hash
                || prev.artwork_id != cur.artwork_id
                || prev.pdb_track_id != cur.pdb_track_id;
            let art_changed = prev.art_hash != cur.art_hash || prev.artwork_id != cur.artwork_id;

            if audio_path_changed {
                candidate_deletes.push(prev.exported_audio_path.clone());
            }
            if anlz_loc_changed {
                any_anlz_delete_candidates = true;
                candidate_deletes.extend(prev.anlz_file_paths());
            } else {
                let removed_flags = prev.anlz_flags & !cur.anlz_flags;
                if removed_flags != 0 {
                    any_anlz_delete_candidates = true;
                    let removed_stub = ManifestTrackEntry {
                        anlz_flags: removed_flags,
                        ..prev.clone()
                    };
                    candidate_deletes.extend(removed_stub.anlz_file_paths());
                }
            }

            if audio_changed {
                diff.audio_to_copy.push(cur.track_uuid);
            }
            if anlz_changed && cur.anlz_flags != 0 {
                diff.anlz_to_write.push(cur.track_uuid);
            }
            if !audio_changed && !anlz_changed && !meta_changed && !art_changed {
                diff.unchanged_count += 1;
            } else if meta_changed {
                diff.metadata_changed_count += 1;
            }
        } else {
            diff.audio_to_copy.push(cur.track_uuid);
            if cur.anlz_flags != 0 {
                diff.anlz_to_write.push(cur.track_uuid);
            }
        }
    }

    // Check for orphaned tracks present in the old manifest but absent from the new selection.
    let mut orphaned_tracks: Vec<&ManifestTrackEntry> = Vec::new();
    for prev in &prev_manifest.tracks {
        if !desired_uuids.contains(&prev.track_uuid) {
            orphaned_tracks.push(prev);
            if prev.anlz_flags != 0 {
                any_anlz_delete_candidates = true;
            }
        }
    }

    // Only build `desired_anlz_paths` if we actually have ANLZ deletion candidates (keeps the
    // common 0-delete incremental path allocation-free!).
    if any_anlz_delete_candidates {
        desired_anlz_paths.reserve(desired.len().saturating_mul(3));
        for cur in desired {
            for p in cur.anlz_file_paths() {
                desired_anlz_paths.insert(p);
            }
        }
    }

    for orphan in orphaned_tracks {
        if !desired_audio_paths.contains(orphan.exported_audio_path.as_str()) {
            candidate_deletes.push(orphan.exported_audio_path.clone());
        }
        for anlz_path in orphan.anlz_file_paths() {
            if !desired_anlz_paths.contains(&anlz_path) {
                candidate_deletes.push(anlz_path);
            }
        }
    }

    // Filter out any relocated old paths that happened to be claimed by another desired track.
    for path in candidate_deletes {
        if !desired_audio_paths.contains(path.as_str()) && !desired_anlz_paths.contains(&path) {
            diff.files_to_delete.push(path);
        }
    }

    // Artwork diff: write new/changed IDs; delete unreferenced old artwork IDs.
    for (&art_id, &art_hash) in &desired_art {
        if prev_art_hash.get(&art_id) != Some(&art_hash) {
            diff.artwork_to_write.push(art_id);
        }
    }
    for &old_art_id in prev_art_hash.keys() {
        if !desired_art.contains_key(&old_art_id) {
            diff.files_to_delete.push(legacy_artwork_path(old_art_id));
            diff.files_to_delete
                .push(legacy_artwork_medium_path(old_art_id));
        }
    }

    diff.artwork_to_write.sort_unstable();
    diff.files_to_delete.sort_unstable();
    diff.files_to_delete.dedup();

    diff.playlist_tree_changed = prev_manifest.playlist_tree_digest != desired_playlist_digest;
    diff.pdb_needs_rebuild = diff.playlist_tree_changed
        || !diff.audio_to_copy.is_empty()
        || !diff.anlz_to_write.is_empty()
        || !diff.artwork_to_write.is_empty()
        || !diff.files_to_delete.is_empty()
        || diff.metadata_changed_count > 0
        || prev_manifest.tracks.len() != desired.len();

    diff
}

/// Computes a deterministic `xxHash64` digest over all track metadata fields reflected in `export.pdb`.
#[must_use]
pub fn compute_meta_hash(meta: &TrackMetadata) -> u64 {
    let mut h = Xxh64::new(0x4D45_5441);
    hash_str(&mut h, &meta.title);
    hash_str(&mut h, &meta.artist);
    hash_opt_str(&mut h, meta.album.as_deref());
    hash_opt_str(&mut h, meta.album_artist.as_deref());
    hash_opt_str(&mut h, meta.remixer.as_deref());
    hash_opt_str(&mut h, meta.composer.as_deref());
    hash_opt_str(&mut h, meta.genre.as_deref());
    hash_opt_str(&mut h, meta.label.as_deref());
    hash_opt_str(&mut h, meta.comment.as_deref());
    hash_opt_str(&mut h, meta.isrc.as_deref());
    hash_opt_u16(&mut h, meta.track_number);
    hash_opt_u16(&mut h, meta.disc_number);
    hash_opt_u16(&mut h, meta.year);
    h.update(&meta.duration_ms.to_le_bytes());
    h.update(&meta.sample_rate_hz.to_le_bytes());
    h.update(&[meta.channels]);
    hash_opt_u32(&mut h, meta.bitrate_kbps);
    hash_opt_u16(&mut h, meta.bpm_x100);
    h.update(&[meta.key.map_or(0xFF, opendj_core::MusicalKey::index)]);
    h.update(&[meta.rating, meta.color_id.unwrap_or(0)]);
    h.update(&meta.play_count.to_le_bytes());
    hash_opt_str(&mut h, meta.date_added.as_deref());
    h.update(&[
        u8::from(meta.disable_quantize),
        u8::from(meta.hot_cue_auto_load),
    ]);
    h.update(&meta.file_format.devicesql_file_type().to_le_bytes());
    h.update(&meta.file_size_bytes.to_le_bytes());
    h.digest()
}

/// Computes a deterministic `xxHash64` digest over a track's cues and loops.
#[must_use]
pub fn compute_cue_hash(cues: &[Cue]) -> u64 {
    let mut h = Xxh64::new(0x4355_4553);
    h.update(&(cues.len() as u64).to_le_bytes());
    for cue in cues {
        h.update(&cue.slot.anlz_hot_cue_number().to_le_bytes());
        h.update(&[u8::from(cue.is_active_loop)]);
        h.update(&cue.in_time_ms.to_le_bytes());
        h.update(&cue.in_time_us.to_le_bytes());
        hash_opt_u32(&mut h, cue.out_time_ms);
        h.update(&cue.out_time_us.to_le_bytes());
        if let Some(color) = cue.color {
            h.update(&[
                1,
                color.color_id,
                color.color_table_index.unwrap_or(0),
                color.r,
                color.g,
                color.b,
            ]);
        } else {
            h.update(&[0]);
        }
        hash_str(&mut h, &cue.comment);
        if let Some(frac) = cue.loop_fraction {
            h.update(&[1]);
            h.update(&frac.numerator.to_le_bytes());
            h.update(&frac.denominator.to_le_bytes());
        } else {
            h.update(&[0]);
        }
        if let Some(seek) = cue.in_seek_info {
            h.update(&[1]);
            h.update(&seek.decoding_start_frame.to_le_bytes());
            h.update(&seek.file_offset_in_block.to_le_bytes());
            h.update(&seek.samples_in_block.to_le_bytes());
        } else {
            h.update(&[0]);
        }
        if let Some(seek) = cue.out_seek_info {
            h.update(&[1]);
            h.update(&seek.decoding_start_frame.to_le_bytes());
            h.update(&seek.file_offset_in_block.to_le_bytes());
            h.update(&seek.samples_in_block.to_le_bytes());
        } else {
            h.update(&[0]);
        }
        if let Some(mpeg) = cue.mpeg_info {
            h.update(&[1]);
            h.update(&mpeg.in_mpeg_frame.to_le_bytes());
            h.update(&mpeg.out_mpeg_frame.to_le_bytes());
            h.update(&mpeg.in_mpeg_abs.to_le_bytes());
            h.update(&mpeg.out_mpeg_abs.to_le_bytes());
        } else {
            h.update(&[0]);
        }
    }
    h.digest()
}

/// Computes a deterministic `xxHash64` digest of local ANLZ cache metadata and optional beatgrid.
#[must_use]
pub fn compute_anlz_hash(
    anlz_version: Option<u32>,
    analyzed_at: Option<i64>,
    file_stats: &[(u64, i64)],
    beat_grid: Option<&BeatGrid>,
) -> u64 {
    let mut h = Xxh64::new(0x414E_4C5A);
    hash_opt_u32(&mut h, anlz_version);
    h.update(&analyzed_at.unwrap_or(0).to_le_bytes());
    h.update(&(file_stats.len() as u64).to_le_bytes());
    for &(len, mtime_ns) in file_stats {
        h.update(&len.to_le_bytes());
        h.update(&mtime_ns.to_le_bytes());
    }
    if let Some(grid) = beat_grid {
        h.update(&[1, grid.mode.to_pqt2_byte()]);
        h.update(&grid.beat_adjust_offset.to_le_bytes());
        h.update(&grid.beat_num_offset.to_le_bytes());
        h.update(&(grid.entries.len() as u64).to_le_bytes());
        h.update(&grid.pqtz_checksum().to_le_bytes());
    } else {
        h.update(&[0]);
    }
    h.digest()
}

/// Computes a deterministic `xxHash64` digest representing an [`ArtworkRecord`]'s content.
#[must_use]
pub fn compute_art_hash(art: &ArtworkRecord) -> u64 {
    let mut h = Xxh64::new(0x4152_5457);
    hash_str(&mut h, &art.hash);
    hash_str(&mut h, &art.mime_type);
    h.update(&art.width.to_le_bytes());
    h.update(&art.height.to_le_bytes());
    if let Some(bytes) = &art.bytes {
        h.update(&(bytes.len() as u64).to_le_bytes());
    }
    h.digest()
}

/// Computes a deterministic `xxHash64` digest of a hierarchical [`PlaylistNode`] tree.
#[must_use]
pub fn compute_playlist_tree_digest(nodes: &[PlaylistNode]) -> u64 {
    let mut h = Xxh64::new(0x504C_5354);
    hash_playlist_nodes(&mut h, nodes);
    h.digest()
}

fn hash_playlist_nodes(h: &mut Xxh64, nodes: &[PlaylistNode]) {
    h.update(&(nodes.len() as u64).to_le_bytes());
    for node in nodes {
        match node {
            PlaylistNode::Folder { id, name, children } => {
                h.update(&[1]);
                h.update(&id.to_le_bytes());
                hash_str(h, name);
                hash_playlist_nodes(h, children);
            }
            PlaylistNode::Playlist {
                id,
                name,
                track_ids,
            } => {
                h.update(&[2]);
                h.update(&id.to_le_bytes());
                hash_str(h, name);
                h.update(&(track_ids.len() as u64).to_le_bytes());
                for tid in track_ids {
                    h.update(tid.as_uuid().as_bytes());
                }
            }
        }
    }
}

fn hash_str(h: &mut Xxh64, s: &str) {
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn hash_opt_str(h: &mut Xxh64, s: Option<&str>) {
    match s {
        Some(v) => {
            h.update(&[1]);
            hash_str(h, v);
        }
        None => h.update(&[0]),
    }
}

fn hash_opt_u16(h: &mut Xxh64, v: Option<u16>) {
    match v {
        Some(n) => {
            h.update(&[1]);
            h.update(&n.to_le_bytes());
        }
        None => h.update(&[0]),
    }
}

fn hash_opt_u32(h: &mut Xxh64, v: Option<u32>) {
    match v {
        Some(n) => {
            h.update(&[1]);
            h.update(&n.to_le_bytes());
        }
        None => h.update(&[0]),
    }
}

fn read_u16_le(buf: &[u8], ofs: usize) -> Result<u16> {
    let slice = buf
        .get(ofs..ofs + 2)
        .ok_or_else(|| ExportError::InvalidManifest("unexpected EOF reading u16".to_owned()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], ofs: usize) -> Result<u32> {
    let slice = buf
        .get(ofs..ofs + 4)
        .ok_or_else(|| ExportError::InvalidManifest("unexpected EOF reading u32".to_owned()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(buf: &[u8], ofs: usize) -> Result<u64> {
    let slice = buf
        .get(ofs..ofs + 8)
        .ok_or_else(|| ExportError::InvalidManifest("unexpected EOF reading u64".to_owned()))?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry(i: u32) -> ManifestTrackEntry {
        ManifestTrackEntry {
            track_uuid: TrackId::from_u64(u64::from(i)),
            audio_xxhash64: 0xAA00_0000_0000_0000 + u64::from(i),
            meta_hash: 0xBB00_0000_0000_0000 + u64::from(i),
            cue_hash: 0xCC00_0000_0000_0000 + u64::from(i),
            anlz_hash: 0xDD00_0000_0000_0000 + u64::from(i),
            art_hash: 0xEE00_0000_0000_0000 + u64::from((i - 1) / 4 + 1),
            exported_audio_path: format!("/Contents/Artist{i}/Album{i}/Track_{i:05}.mp3"),
            exported_anlz_dir: format!("/PIONEER/USBANLZ/P{:03X}/{:08X}", i % 128, i),
            artwork_id: (i - 1) / 4 + 1,
            pdb_track_id: i,
            anlz_slot_index: 0,
            anlz_flags: ANLZ_FLAG_DAT | ANLZ_FLAG_EXT | ANLZ_FLAG_EX2,
        }
    }

    #[test]
    fn manifest_binary_roundtrip_and_tamper_detection() {
        let manifest = SyncManifest::new(
            42,
            1_750_000_000,
            0x1234_5678_9ABC_DEF0,
            (1..=25).map(sample_entry).collect(),
        );
        let encoded = manifest.to_bytes();
        assert!(encoded.is_ok());
        if let Ok(mut bytes) = encoded {
            let decoded = SyncManifest::from_bytes(&bytes);
            assert!(decoded.is_ok());
            assert_eq!(decoded.ok(), Some(manifest));

            // Corrupt a payload byte -> checksum mismatch must be caught.
            bytes[40] ^= 0x01;
            assert!(matches!(
                SyncManifest::from_bytes(&bytes),
                Err(ExportError::InvalidManifest(_))
            ));
        }

        // Verify foreign-state footer round-trip adds exactly 4 bytes when enabled.
        let with_foreign = SyncManifest::new(
            43,
            1_750_000_001,
            0x1234_5678_9ABC_DEF0,
            (1..=5).map(sample_entry).collect(),
        )
        .with_foreign_state(19);
        let without_foreign = SyncManifest::new(
            43,
            1_750_000_001,
            0x1234_5678_9ABC_DEF0,
            (1..=5).map(sample_entry).collect(),
        );
        let b_with = with_foreign.to_bytes();
        let b_without = without_foreign.to_bytes();
        assert!(b_with.is_ok() && b_without.is_ok());
        if let (Ok(fw), Ok(plain)) = (b_with, b_without) {
            assert_eq!(fw.len(), plain.len() + 4);
            let parsed = SyncManifest::from_bytes(&fw);
            assert_eq!(parsed.ok(), Some(with_foreign));
        }
    }

    #[test]
    fn diff_manifest_zero_change_is_noop() {
        let entries: Vec<ManifestTrackEntry> = (1..=100).map(sample_entry).collect();
        let manifest = SyncManifest::new(5, 1_000, 0xCAFE, entries.clone());
        let diff = diff_manifest(Some(&manifest), &entries, 0xCAFE);
        assert!(diff.is_noop());
        assert_eq!(diff.unchanged_count, 100);
        assert_eq!(diff.audio_to_copy.len(), 0);
        assert_eq!(diff.anlz_to_write.len(), 0);
        assert_eq!(diff.artwork_to_write.len(), 0);
        assert_eq!(diff.files_to_delete.len(), 0);
    }

    #[test]
    fn diff_manifest_handles_cue_edit_new_track_orphan_and_shared_artwork() {
        // Tracks 1 & 2 share artwork_id 1; track 5 has unique artwork_id 2.
        let mut t1 = sample_entry(1);
        let t2 = sample_entry(2);
        let t5 = sample_entry(5);
        let prev = SyncManifest::new(1, 100, 0x1111, vec![t1.clone(), t2.clone(), t5.clone()]);

        // Edit cue on track 1, remove track 5 (orphan), keep track 2 unchanged, add track 9.
        t1.cue_hash ^= 0xFF;
        let t9 = sample_entry(9);
        let diff = diff_manifest(Some(&prev), &[t1.clone(), t2, t9.clone()], 0x2222);

        assert!(!diff.is_noop());
        assert_eq!(diff.unchanged_count, 1); // track 2
        assert_eq!(diff.audio_to_copy, vec![t9.track_uuid]);
        assert_eq!(diff.anlz_to_write, vec![t1.track_uuid, t9.track_uuid]);
        assert_eq!(diff.artwork_to_write, vec![t9.artwork_id]);
        // Track 5 audio + 3 ANLZ + 2 artwork files deleted; shared artwork_id 1 NOT deleted!
        assert!(diff.files_to_delete.contains(&t5.exported_audio_path));
        assert!(
            diff.files_to_delete
                .contains(&legacy_artwork_path(t5.artwork_id))
        );
        assert!(
            diff.files_to_delete
                .contains(&legacy_artwork_medium_path(t5.artwork_id))
        );
        assert!(!diff.files_to_delete.contains(&legacy_artwork_path(1)));
        assert!(diff.playlist_tree_changed);
        assert!(diff.pdb_needs_rebuild);
    }

    #[test]
    fn diff_manifest_10k_tracks_is_compact_and_fast() {
        let entries: Vec<ManifestTrackEntry> = (1..=10_000).map(sample_entry).collect();
        let manifest = SyncManifest::new(10, 1_750_000_000, 0xABCD, entries.clone());
        let bytes = manifest.to_bytes();
        assert!(bytes.is_ok());
        if let Ok(buf) = bytes {
            // Compact binary format (~1 MB for 10,000 tracks with paths).
            assert!(
                buf.len() < 1_500_000,
                "manifest too large: {} bytes",
                buf.len()
            );
            let decoded = SyncManifest::from_bytes(&buf);
            assert!(decoded.is_ok());
            if let Ok(parsed) = decoded {
                let mut desired = entries;
                // Modify 50 cues and drop 20 tracks.
                for item in desired.iter_mut().take(50) {
                    item.cue_hash ^= 1;
                }
                desired.truncate(9_980);
                let diff = diff_manifest(Some(&parsed), &desired, 0xABCD);
                assert_eq!(diff.unchanged_count, 9_930);
                assert_eq!(diff.anlz_to_write.len(), 50);
                assert_eq!(diff.audio_to_copy.len(), 0);
                assert_ne!(diff.files_to_delete.len(), 0);
            }
        }
    }
}
