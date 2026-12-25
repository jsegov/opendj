//! Comprehensive USB export & incremental sync integration tests, including:
//! - Real macOS virtual FAT32 `.dmg` (`hdiutil create -fs MS-DOS` + `hdiutil attach` + RAII detach)
//!   end-to-end export, round-trip conformance parsing of EVERY exported file, 0-change no-op
//!   incremental sync, 1-cue-edit + 1-new-track delta sync, and orphan cleanup!
//! - Portable directory-target full conformance suite (runs on macOS, Linux, Windows).
//! - Playlist >1,000-track auto-splitting (`1,250` tracks -> Part 1 [1,000] + Part 2 [250] + warning)
//!   and `PlaylistLimitPolicy::Block`.
//! - Safe reconciliation of pre-existing rekordbox `export.pdb` without `opendsync.manifest`
//!   (`MergeExisting` preservation vs explicit `CleanSync` cleanup).
//! - Edge cases: SSD multi-writer queue, filename collision disambiguation, track relocation,
//!   missing local ANLZ fallback synthesis, corrupt artwork recovery, insufficient space detection.

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
#[cfg(target_os = "macos")]
use std::process::Command;

use image::{ImageFormat, ImageReader, Rgb, RgbImage};
use opendj_core::{
    AnalysisBundle, AudioHash, BeatAnalysisMode, BeatEntry, BeatGrid, Cue, CueColor, CueSeekInfo,
    CueSlot, LoopFraction, MemoryCueColor, MusicalKey, PVBR_ENTRY_COUNT, PWAV_COLUMNS,
    PWV2_COLUMNS, PWV4_COLUMNS, PWV6_COLUMNS, PhraseEntry, PhraseMood, PlaylistNode, SeekTable,
    SongStructure, TrackFileFormat, TrackId, TrackMetadata, WaveformSet,
};
use opendj_db::{ArtworkInput, LibraryDb, TrackUpsert};
use opendj_export::{
    ARTWORK_MEDIUM_DIM, ARTWORK_SMALL_DIM, ExportConfig, ExportError, ExportPhase, ExportSelection,
    ExportTrackInput, ExportWarning, FlashProfile, MANIFEST_DRIVE_PATH, PlaylistLimitPolicy,
    ReconcilePolicy, SyncManifest, export_from_db, export_selection,
};
use opendj_formats::anlz::{AnlzFile, AnlzSection, extract_triplet};
use opendj_formats::paths::{
    MAX_COMPONENT_CHARS, is_inhibited_char, legacy_artwork_medium_path, legacy_artwork_path,
    normalize_nfc, usbanlz_dat_path,
};
use opendj_formats::pdb::{
    AlbumRow, ArtistRow, ArtworkRow, ExportExtPdb, ExportPdb, HistoryEntryRow, HistoryPlaylistRow,
    MyTagRow, PlaylistEntryRow, PlaylistTreeRow, PropertyRow, TrackRow,
};
use opendj_formats::settings::{
    DevSetting, DjProfile, DjmMySetting, MySetting, MySetting2, RbFltr,
};
#[cfg(target_os = "macos")]
use tempfile::TempDir;
use tempfile::tempdir;

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// RAII guard mounting a real macOS MS-DOS FAT32 `.dmg` image inside a temporary directory and
/// detaching it automatically on drop (even on test panic!).
#[cfg(target_os = "macos")]
struct VirtualFat32Volume {
    _tmp: TempDir,
    mount_point: PathBuf,
}

#[cfg(target_os = "macos")]
impl VirtualFat32Volume {
    fn create(size_mb: u32, volname: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let tmp = tempdir()?;
        let dmg_path = tmp.path().join("test_usb.dmg");
        let mount_point = tmp.path().join("mnt");
        fs::create_dir_all(&mount_point)?;

        let size_arg = format!("{size_mb}m");
        let create_out = Command::new("hdiutil")
            .args([
                "create",
                "-size",
                &size_arg,
                "-fs",
                "MS-DOS",
                "-volname",
                volname,
                "-layout",
                "NONE",
                "-ov",
                &dmg_path.to_string_lossy(),
            ])
            .output()?;
        if !create_out.status.success() {
            return Err(format!(
                "hdiutil create failed: {}",
                String::from_utf8_lossy(&create_out.stderr)
            )
            .into());
        }

        let attach_out = Command::new("hdiutil")
            .args([
                "attach",
                &dmg_path.to_string_lossy(),
                "-mountpoint",
                &mount_point.to_string_lossy(),
                "-nobrowse",
                "-noautoopen",
            ])
            .output()?;
        if !attach_out.status.success() {
            return Err(format!(
                "hdiutil attach failed: {}",
                String::from_utf8_lossy(&attach_out.stderr)
            )
            .into());
        }

        Ok(Self {
            _tmp: tmp,
            mount_point,
        })
    }

    fn path(&self) -> &Path {
        &self.mount_point
    }
}

#[cfg(target_os = "macos")]
impl Drop for VirtualFat32Volume {
    fn drop(&mut self) {
        let _ = Command::new("hdiutil")
            .args(["detach", "-force", &self.mount_point.to_string_lossy()])
            .output();
    }
}

fn make_png_artwork(r_base: u8, g_base: u8, b_base: u8) -> Vec<u8> {
    let mut img = RgbImage::new(320, 320);
    for (x, y, px) in img.enumerate_pixels_mut() {
        #[allow(clippy::cast_possible_truncation)]
        {
            *px = Rgb([
                r_base.wrapping_add((x % 64) as u8),
                g_base.wrapping_add((y % 64) as u8),
                b_base,
            ]);
        }
    }
    let mut cursor = Cursor::new(Vec::new());
    let ok = img.write_to(&mut cursor, ImageFormat::Png);
    assert!(ok.is_ok());
    cursor.into_inner()
}

fn make_synthetic_beat_grid(bpm_x100: u16, beats: usize) -> BeatGrid {
    let beat_ms = 60_000.0 / (f64::from(bpm_x100) / 100.0);
    let entries = (0..beats)
        .map(|i| {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let total_us = ((i as f64) * beat_ms * 1_000.0).round() as u64;
            let millis = u32::try_from(total_us / 1_000).unwrap_or(u32::MAX);
            let micros = u16::try_from(total_us % 1_000).unwrap_or(0);
            let beat_num = u16::try_from((i % 4) + 1).unwrap_or(1);
            BeatEntry {
                beat_num,
                bpm_x100,
                time_ms: millis,
                time_us: micros,
            }
        })
        .collect();
    BeatGrid {
        mode: BeatAnalysisMode::Normal,
        beat_adjust_offset: 0,
        beat_num_offset: 0,
        entries,
    }
}

fn make_rich_waveforms(frames: usize) -> WaveformSet {
    WaveformSet {
        pwav: vec![0x4A; PWAV_COLUMNS],
        pwv2: vec![0x08; PWV2_COLUMNS],
        pwv3: vec![0x72; frames],
        pwv4: vec![[30, -30, 20, 40, 50, 60]; PWV4_COLUMNS],
        pwv5: vec![0xE450; frames],
        pwv6: vec![[40, 55, 70]; PWV6_COLUMNS],
        pwv7: vec![[60, 80, 95]; frames],
        pwvc: [110, 125, 160],
    }
}

fn make_song_structure() -> SongStructure {
    SongStructure {
        mood: PhraseMood::High,
        end_beat: 64,
        bank: 1,
        phrases: vec![
            PhraseEntry {
                index: 1,
                beat: 1,
                kind: 1,
                k1: 0,
                k2: 0,
                k3: 0,
                b_flag: 0,
                fill_in_flag: 0,
                fill_in_beat: 0,
            },
            PhraseEntry {
                index: 2,
                beat: 33,
                kind: 6,
                k1: 1,
                k2: 0,
                k3: 0,
                b_flag: 0,
                fill_in_flag: 1,
                fill_in_beat: 61,
            },
        ],
    }
}

fn write_local_anlz_triplet(
    cache_root: &Path,
    track_uuid: TrackId,
    is_mp3: bool,
    bpm_x100: u16,
    with_pssi: bool,
) -> Result<(PathBuf, BeatGrid), Box<dyn std::error::Error>> {
    let beat_grid = make_synthetic_beat_grid(bpm_x100, 32);
    let seek_table = if is_mp3 {
        let mut entries = vec![0_u32; PVBR_ENTRY_COUNT];
        for (i, slot) in entries.iter_mut().take(400).enumerate() {
            *slot = u32::try_from(i * 128).unwrap_or(0);
        }
        entries[400] = 65_536;
        Some(SeekTable::Mp3Vbr(entries))
    } else {
        Some(SeekTable::Flac(vec![
            opendj_core::FlacSeekPoint {
                sample_number: 0,
                stream_offset: 0,
                frame_samples: 4096,
            },
            opendj_core::FlacSeekPoint {
                sample_number: 44_100,
                stream_offset: 16_384,
                frame_samples: 4096,
            },
        ]))
    };

    let bundle = AnalysisBundle {
        track_id: track_uuid,
        audio_hash: Some(AudioHash::new(0x1234_5678)),
        audio_path: format!("?/{track_uuid}.{}", if is_mp3 { "mp3" } else { "flac" }),
        total_samples: 44_100 * 4,
        sample_rate_hz: 44_100,
        beat_grid: Some(beat_grid.clone()),
        key: Some(MusicalKey::Fsm),
        loudness: None,
        waveforms: make_rich_waveforms(600),
        cues: Vec::new(), // Local cache intentionally has empty cues (like rekordbox!)
        seek_table,
        song_structure: if with_pssi {
            Some(make_song_structure())
        } else {
            None
        },
        vocal_presence: None,
        mir_features: None,
        phrases: Vec::new(),
    };

    let (prefix, rest) = track_uuid.local_anlz_shard();
    let dir = cache_root.join(prefix).join(rest);
    fs::create_dir_all(&dir)?;
    fs::write(
        dir.join("ANLZ0000.DAT"),
        AnlzFile::build_dat(&bundle)?.to_bytes()?,
    )?;
    // Unscrambled local PSSI -> export MUST XOR-scramble it for USB hardware!
    fs::write(
        dir.join("ANLZ0000.EXT"),
        AnlzFile::build_ext(&bundle, false)?.to_bytes()?,
    )?;
    fs::write(
        dir.join("ANLZ0000.2EX"),
        AnlzFile::build_ex2(&bundle)?.to_bytes()?,
    )?;

    Ok((dir, beat_grid))
}

fn sample_rich_cues() -> Vec<Cue> {
    vec![
        // Hot Cue A (point with RGB + comment + sub-ms microsecond + seek tuple)
        Cue {
            slot: CueSlot::Hot(0),
            is_active_loop: false,
            in_time_ms: 1_500,
            in_time_us: 325,
            out_time_ms: None,
            out_time_us: 0,
            color: CueColor::from_hot_cue(22, 0x28, 0xE2, 0x14).ok(),
            comment: "Intro Drop A".to_owned(),
            loop_fraction: None,
            in_seek_info: Some(CueSeekInfo {
                decoding_start_frame: 66_150,
                file_offset_in_block: 4_096,
                samples_in_block: 1_152,
            }),
            out_seek_info: None,
            mpeg_info: None,
        },
        // Hot Cue D (`Kind == 5`, `hot_cue = 4` in .EXT PCOB + PCO2)
        Cue {
            slot: CueSlot::Hot(3),
            is_active_loop: false,
            in_time_ms: 8_000,
            in_time_us: 750,
            out_time_ms: Some(12_000),
            out_time_us: 250,
            color: CueColor::from_hot_cue(36, 0xFF, 0xA6, 0x00).ok(),
            comment: "Hot Loop D".to_owned(),
            loop_fraction: Some(LoopFraction::EIGHT),
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        },
        // Standard Memory Cue with MemoryCueColor
        Cue {
            slot: CueSlot::Memory,
            is_active_loop: false,
            in_time_ms: 500,
            in_time_us: 100,
            out_time_ms: None,
            out_time_us: 0,
            color: Some(CueColor::from_memory(MemoryCueColor::Pink)),
            comment: "First Beat".to_owned(),
            loop_fraction: None,
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        },
        // Active Loop (`Kind == 4`, `PCPT.status == 4`)
        Cue {
            slot: CueSlot::Memory,
            is_active_loop: true,
            in_time_ms: 14_000,
            in_time_us: 0,
            out_time_ms: Some(16_000),
            out_time_us: 0,
            color: Some(CueColor::from_memory(MemoryCueColor::Red)),
            comment: "Outro Active Loop".to_owned(),
            loop_fraction: Some(LoopFraction::FOUR),
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        },
    ]
}

fn write_dummy_audio_file(
    path: &Path,
    seed: u8,
    len: usize,
) -> Result<AudioHash, Box<dyn std::error::Error>> {
    let data: Vec<u8> = (0..len)
        .map(|i| seed.wrapping_add(u8::try_from(i % 251).unwrap_or(0)))
        .collect();
    fs::write(path, &data)?;
    Ok(AudioHash::new(xxhash_rust::xxh64::xxh64(&data, 0)))
}

#[allow(clippy::too_many_lines)]
fn verify_full_lifecycle_against_target(target_root: &Path) -> TestResult {
    let work = tempdir()?;
    let db_path = work.path().join("opendj.db");
    let cache_dir = work.path().join("anlz_cache");
    let media_dir = work.path().join("media");
    fs::create_dir_all(&media_dir)?;
    fs::create_dir_all(&cache_dir)?;

    let db = LibraryDb::open(&db_path)?;

    // Artwork 1 (shared across Track 1 & Track 2) and Artwork 2 (unique to Track 3).
    let art1_id = db.upsert_artwork(ArtworkInput {
        hash: "art_shared_001".to_owned(),
        mime_type: "image/png".to_owned(),
        bytes: Some(make_png_artwork(200, 40, 80)),
        local_path: None,
        width: 320,
        height: 320,
    })?;
    let art2_id = db.upsert_artwork(ArtworkInput {
        hash: "art_unique_002".to_owned(),
        mime_type: "image/png".to_owned(),
        bytes: Some(make_png_artwork(40, 180, 220)),
        local_path: None,
        width: 320,
        height: 320,
    })?;

    // Track 1: MP3 with NFD Unicode + inhibited chars + >48-char names + rich cues + Active Loop + PSSI.
    let t1_uuid = TrackId::new();
    let t1_audio = media_dir.join("The Weeknd - Popular (Vidojean X Oliver Loenn Afro Remix).mp3");
    let t1_hash = write_dummy_audio_file(&t1_audio, 0x11, 65_536)?;
    let (t1_anlz_dir, t1_grid) = write_local_anlz_triplet(&cache_dir, t1_uuid, true, 12_800, true)?;

    let mut t1_upsert = TrackUpsert::from_metadata(TrackMetadata {
        id: t1_uuid,
        numeric_id: Some(101),
        audio_hash: Some(t1_hash),
        file_path: t1_audio.to_string_lossy().into_owned(),
        file_format: TrackFileFormat::Mp3,
        file_size_bytes: 65_536,
        title: "Popular (Extended Remix)".to_owned(),
        // NFD "Sudame\u{0301}rica" + inhibited chars + >48 chars!
        artist:
            "Sudame\u{0301}rica / Artist: With? Inhibited* Chars & Extremely Long Name Exceeding 48"
                .to_owned(),
        album: Some("Famax / Mala Fama : Vol. 1?".to_owned()),
        album_artist: None,
        remixer: Some("Oliver Loenn".to_owned()),
        composer: None,
        genre: Some("Afro House".to_owned()),
        label: Some("OpenDJ Label".to_owned()),
        comment: Some("Mainstage opener".to_owned()),
        isrc: Some("DEEC33501382".to_owned()),
        track_number: Some(1),
        disc_number: Some(1),
        year: Some(2025),
        duration_ms: 245_000,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: Some(320),
        bpm_x100: Some(12_800),
        key: Some(MusicalKey::Fsm),
        rating: 5,
        color_id: Some(2),
        play_count: 10,
        date_added: Some("2026-04-01".to_owned()),
        artwork_id: None,
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: Some(t1_anlz_dir.to_string_lossy().into_owned()),
    });
    t1_upsert.artwork_id = Some(art1_id);
    t1_upsert.anlz_dir = Some(t1_anlz_dir.to_string_lossy().into_owned());
    t1_upsert.anlz_version = Some(1);
    t1_upsert.analyzed_at = Some(1_750_000_000);
    let t1_db_id = db.upsert_track(t1_upsert)?;
    db.replace_beat_grid(t1_db_id, Some(t1_grid))?;
    db.replace_track_cues(t1_db_id, sample_rich_cues())?;

    // Track 2: FLAC sharing Artwork 1, with PVB2 seek table and PSSI.
    let t2_uuid = TrackId::new();
    let t2_audio = media_dir.join("02_strobe_signal.flac");
    let t2_hash = write_dummy_audio_file(&t2_audio, 0x22, 98_304)?;
    let (t2_anlz_dir, t2_grid) =
        write_local_anlz_triplet(&cache_dir, t2_uuid, false, 12_450, true)?;

    let mut t2_upsert = TrackUpsert::from_metadata(TrackMetadata {
        id: t2_uuid,
        numeric_id: Some(102),
        audio_hash: Some(t2_hash),
        file_path: t2_audio.to_string_lossy().into_owned(),
        file_format: TrackFileFormat::Flac,
        file_size_bytes: 98_304,
        title: "Strobe Signal".to_owned(),
        artist: "deadmau5".to_owned(),
        album: Some("Progressive Vault".to_owned()),
        album_artist: None,
        remixer: None,
        composer: None,
        genre: Some("Progressive House".to_owned()),
        label: Some("mau5trap".to_owned()),
        comment: None,
        isrc: Some("USOPD2600002".to_owned()),
        track_number: Some(2),
        disc_number: Some(1),
        year: Some(2009),
        duration_ms: 632_000,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: Some(980),
        bpm_x100: Some(12_450),
        key: Some(MusicalKey::Am),
        rating: 4,
        color_id: Some(6),
        play_count: 5,
        date_added: Some("2026-04-02".to_owned()),
        artwork_id: None,
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: Some(t2_anlz_dir.to_string_lossy().into_owned()),
    });
    t2_upsert.artwork_id = Some(art1_id);
    t2_upsert.anlz_dir = Some(t2_anlz_dir.to_string_lossy().into_owned());
    t2_upsert.anlz_version = Some(1);
    t2_upsert.analyzed_at = Some(1_750_000_000);
    let t2_db_id = db.upsert_track(t2_upsert)?;
    db.replace_beat_grid(t2_db_id, Some(t2_grid))?;

    // Track 3: WAV with unique Artwork 2.
    let t3_uuid = TrackId::new();
    let t3_audio = media_dir.join("03_warehouse_dub.wav");
    let t3_hash = write_dummy_audio_file(&t3_audio, 0x33, 32_768)?;
    let (t3_anlz_dir, t3_grid) =
        write_local_anlz_triplet(&cache_dir, t3_uuid, false, 13_200, false)?;

    let mut t3_upsert = TrackUpsert::from_metadata(TrackMetadata {
        id: t3_uuid,
        numeric_id: Some(103),
        audio_hash: Some(t3_hash),
        file_path: t3_audio.to_string_lossy().into_owned(),
        file_format: TrackFileFormat::Wav,
        file_size_bytes: 32_768,
        title: "Warehouse Dub".to_owned(),
        artist: "Analog Drift".to_owned(),
        album: Some("Afterhours".to_owned()),
        album_artist: None,
        remixer: None,
        composer: None,
        genre: Some("Techno".to_owned()),
        label: Some("OpenDJ Label".to_owned()),
        comment: None,
        isrc: None,
        track_number: Some(3),
        disc_number: Some(1),
        year: Some(2026),
        duration_ms: 300_000,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: Some(1411),
        bpm_x100: Some(13_200),
        key: Some(MusicalKey::Cm),
        rating: 3,
        color_id: Some(1),
        play_count: 1,
        date_added: Some("2026-04-03".to_owned()),
        artwork_id: None,
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: Some(t3_anlz_dir.to_string_lossy().into_owned()),
    });
    t3_upsert.artwork_id = Some(art2_id);
    t3_upsert.anlz_dir = Some(t3_anlz_dir.to_string_lossy().into_owned());
    t3_upsert.anlz_version = Some(1);
    t3_upsert.analyzed_at = Some(1_750_000_000);
    let t3_db_id = db.upsert_track(t3_upsert)?;
    db.replace_beat_grid(t3_db_id, Some(t3_grid))?;

    // Build nested playlist hierarchy: Folder "Club Sets" -> Playlist "Mainstage" [t1, t2], Playlist "Afterhours" [t3].
    let folder_id = db.create_playlist(None, "Club Sets", true, Some(0))?;
    let pl_main = db.create_playlist(Some(folder_id), "Mainstage", false, Some(0))?;
    let pl_after = db.create_playlist(Some(folder_id), "Afterhours", false, Some(1))?;
    db.add_tracks_to_playlist(pl_main, vec![t1_db_id, t2_db_id])?;
    db.add_tracks_to_playlist(pl_after, vec![t3_db_id])?;

    // =========================================================================
    // RUN 1: Cold Export to Target Volume
    // =========================================================================
    let mut config = ExportConfig::new(target_root, &cache_dir);
    "OPENDJTEST".clone_into(&mut config.device_name);
    "DJ Antigravity".clone_into(&mut config.dj_username);
    config.prep_workers = 4;

    let mut seen_phases = Vec::new();
    let r1 = export_from_db(&db, &config, |p| {
        if seen_phases.last() != Some(&p.phase) {
            seen_phases.push(p.phase);
        }
    })?;

    assert_eq!(r1.total_tracks, 3);
    assert_eq!(r1.exported_playlists, 2);
    assert_eq!(r1.audio_copied, 3);
    assert_eq!(r1.anlz_written, 3);
    assert_eq!(r1.artwork_written, 2); // Deduplicated! 3 tracks -> 2 unique artwork pairs.
    assert_eq!(r1.files_deleted, 0);
    assert_eq!(r1.unchanged_tracks, 0);
    assert!(r1.databases_written);
    assert!(seen_phases.contains(&ExportPhase::CopyingAudio));
    assert!(seen_phases.contains(&ExportPhase::WritingAnlz));
    assert!(seen_phases.contains(&ExportPhase::WritingArtwork));
    assert!(seen_phases.contains(&ExportPhase::WritingDatabases));
    assert!(seen_phases.contains(&ExportPhase::FinalSync));
    assert_eq!(seen_phases.last(), Some(&ExportPhase::Completed));

    // Parse back EVERY exported file via `opendj-formats` and verify 100% conformance!
    let pdb_bytes = fs::read(target_root.join("PIONEER/rekordbox/export.pdb"))?;
    let pdb = ExportPdb::from_bytes(&pdb_bytes)?;
    assert_eq!(pdb.tracks.len(), 3);
    assert_eq!(pdb.artwork.len(), 2);
    assert_eq!(pdb.playlist_tree.len(), 3); // 1 folder + 2 playlists
    assert_eq!(pdb.playlist_entries.len(), 3);
    assert_eq!(pdb.colors.len(), 8);
    assert_eq!(pdb.columns.len(), 27);
    assert_eq!(pdb.categories.len(), 22);
    assert_eq!(pdb.sorts.len(), 17);
    assert_eq!(pdb.properties.len(), 1);
    assert_eq!(pdb.properties[0].db_version, "1000");
    assert_eq!(pdb.properties[0].number_of_contents, 3);
    assert_eq!(pdb.properties[0].device_name, "OPENDJTEST");

    let ext_pdb_bytes = fs::read(target_root.join("PIONEER/rekordbox/exportExt.pdb"))?;
    let ext_pdb = ExportExtPdb::from_bytes(&ext_pdb_bytes)?;
    assert_eq!(ext_pdb.sequence, pdb.sequence);

    // Verify all *SETTING*.DAT (CRC-16-XMODEM), RBFLTR.DAT, and djprofile.nxs!
    let _dev = DevSetting::from_bytes(&fs::read(target_root.join("PIONEER/DEVSETTING.DAT"))?)?;
    let _my1 = MySetting::from_bytes(&fs::read(target_root.join("PIONEER/MYSETTING.DAT"))?)?;
    let _my2 = MySetting2::from_bytes(&fs::read(target_root.join("PIONEER/MYSETTING2.DAT"))?)?;
    let _djm = DjmMySetting::from_bytes(&fs::read(target_root.join("PIONEER/DJMMYSETTING.DAT"))?)?;
    let _fltr = RbFltr::from_bytes(&fs::read(target_root.join("PIONEER/rekordbox/RBFLTR.DAT"))?)?;
    let prof = DjProfile::from_bytes(&fs::read(target_root.join("PIONEER/djprofile.nxs"))?)?;
    assert_eq!(prof.username, "DJ Antigravity");

    // Verify opendsync.manifest parses cleanly.
    let manifest_bytes = fs::read(target_root.join(MANIFEST_DRIVE_PATH.trim_start_matches('/')))?;
    let manifest = SyncManifest::from_bytes(&manifest_bytes)?;
    assert_eq!(manifest.tracks.len(), 3);

    // Verify every exported artwork pair is valid 80×80 & 240×240 JPEG (and NO b<id> duplicate!).
    for art_row in &pdb.artwork {
        assert_eq!(art_row.path, legacy_artwork_path(art_row.id));
        let small_host = target_root.join(art_row.path.trim_start_matches('/'));
        let med_host =
            target_root.join(legacy_artwork_medium_path(art_row.id).trim_start_matches('/'));
        assert!(
            small_host.is_file(),
            "missing small artwork {}",
            small_host.display()
        );
        assert!(
            med_host.is_file(),
            "missing medium artwork {}",
            med_host.display()
        );

        // Confirm no redundant `b<id>` Device Library Plus duplicate was written.
        let b_dup = small_host.with_file_name(format!("b{}.jpg", art_row.id));
        assert!(!b_dup.exists(), "redundant b<id>.jpg should not exist");

        let img_small = ImageReader::new(Cursor::new(fs::read(&small_host)?))
            .with_guessed_format()?
            .decode()?;
        assert_eq!(
            (img_small.width(), img_small.height()),
            (ARTWORK_SMALL_DIM, ARTWORK_SMALL_DIM)
        );

        let img_med = ImageReader::new(Cursor::new(fs::read(&med_host)?))
            .with_guessed_format()?
            .decode()?;
        assert_eq!(
            (img_med.width(), img_med.height()),
            (ARTWORK_MEDIUM_DIM, ARTWORK_MEDIUM_DIM)
        );
    }

    // Verify every exported track's FAT32 path compliance, audio bytes, and patched USB ANLZ!
    for tr in &pdb.tracks {
        // FAT32 <=48-char, NFC, no inhibited characters.
        let parts: Vec<&str> = tr.file_path.split('/').collect();
        assert_eq!(
            parts.len(),
            5,
            "expected /Contents/Artist/Album/File: {}",
            tr.file_path
        );
        assert_eq!(parts[1], "Contents");
        for comp in &parts[2..5] {
            assert!(
                comp.chars().count() <= MAX_COMPONENT_CHARS,
                "component >48 chars: {comp}"
            );
            assert!(
                !comp.chars().any(is_inhibited_char),
                "inhibited char in {comp}"
            );
            assert_eq!(*comp, normalize_nfc(comp), "non-NFC component: {comp}");
        }
        assert_eq!(tr.analyze_path, usbanlz_dat_path(&tr.file_path));

        // Audio file exists on target drive.
        let audio_host = target_root.join(tr.file_path.trim_start_matches('/'));
        assert!(
            audio_host.is_file(),
            "missing audio file {}",
            audio_host.display()
        );

        // Parse .DAT, .EXT, .2EX back from the target drive!
        let dat_host = target_root.join(tr.analyze_path.trim_start_matches('/'));
        let ext_host = dat_host.with_extension("EXT");
        let bands3_host = dat_host.with_extension("2EX");
        let dat = AnlzFile::parse(&fs::read(&dat_host)?)?;
        let ext_raw = fs::read(&ext_host)?;
        let ext = AnlzFile::parse(&ext_raw)?;
        let ex2 = AnlzFile::parse(&fs::read(&bands3_host)?)?;

        assert_eq!(
            dat.ppth().map(|p| p.path.as_str()),
            Some(tr.file_path.as_str())
        );
        assert_eq!(
            ext.ppth().map(|p| p.path.as_str()),
            Some(tr.file_path.as_str())
        );
        assert_eq!(
            ex2.ppth().map(|p| p.path.as_str()),
            Some(tr.file_path.as_str())
        );

        // Verify beatgrid PQTZ + PQT2 checksum integrity.
        let standard_grid = dat.pqtz().ok_or("missing PQTZ")?;
        let extended_grid = ext.pqt2().ok_or("missing PQT2")?;
        extended_grid.verify_against_pqtz(standard_grid)?;

        // For Track 1 ("Popular"), verify ALL 4 cues (incl. Active Loop + Hot Cue D + RGB + comment + us + seek) AND scrambled PSSI!
        if tr.title == "Popular (Extended Remix)" {
            assert_eq!(tr.isrc, "DEEC33501382");
            let extracted = extract_triplet(&dat, Some(&ext), Some(&ex2))?;
            let merged_cues = &extracted.cues;
            assert_eq!(merged_cues.len(), 4, "expected all 4 injected cues on USB");
            assert!(
                merged_cues.iter().any(|c| c.slot == CueSlot::Hot(0)
                    && c.comment == "Intro Drop A"
                    && c.in_time_us == 325
                    && c.in_seek_info.is_some()),
                "Hot Cue A metadata mismatch: {merged_cues:?}"
            );
            assert!(
                merged_cues.iter().any(|c| c.slot == CueSlot::Hot(3)
                    && c.comment == "Hot Loop D"
                    && c.loop_fraction == Some(LoopFraction::EIGHT)),
                "Hot Cue D metadata mismatch: {merged_cues:?}"
            );
            assert!(
                merged_cues.iter().any(|c| c.slot == CueSlot::Memory
                    && c.is_active_loop
                    && c.out_time_ms == Some(16_000)),
                "Active Loop (Kind==4) missing from USB ANLZ: {merged_cues:?}"
            );

            // Confirm PSSI was XOR-scrambled for USB hardware!
            let pssi = ext.sections.iter().find_map(|s| match s {
                AnlzSection::Pssi(p) => Some(p),
                _ => None,
            });
            let pssi = pssi.ok_or("missing PSSI in Track 1 EXT")?;
            assert!(pssi.scrambled, "USB exported PSSI MUST be XOR-scrambled");
            assert_eq!(pssi.phrases.len(), 2);
        }
    }

    // =========================================================================
    // RUN 2: 0-Change Incremental Sync -> 0 files written!
    // =========================================================================
    let t1_audio_exported = target_root.join(
        pdb.tracks
            .iter()
            .find(|t| t.title == "Popular (Extended Remix)")
            .ok_or("track 1 missing")?
            .file_path
            .trim_start_matches('/'),
    );
    let mtime_before = fs::metadata(&t1_audio_exported)?.modified()?;

    let r2 = export_from_db(&db, &config, |_| {})?;
    assert_eq!(r2.audio_copied, 0);
    assert_eq!(r2.anlz_written, 0);
    assert_eq!(r2.artwork_written, 0);
    assert_eq!(r2.files_deleted, 0);
    assert!(!r2.databases_written);
    assert_eq!(r2.unchanged_tracks, 3);
    assert_eq!(fs::metadata(&t1_audio_exported)?.modified()?, mtime_before);

    // =========================================================================
    // RUN 3: Edit 1 cue on Track 1 + Add Track 4 -> ONLY delta written!
    // =========================================================================
    let mut updated_cues = sample_rich_cues();
    "Updated Drop A!".clone_into(&mut updated_cues[0].comment);
    db.replace_track_cues(t1_db_id, updated_cues)?;

    let t4_uuid = TrackId::new();
    let t4_audio = media_dir.join("04_closing_anthem.mp3");
    let t4_hash = write_dummy_audio_file(&t4_audio, 0x44, 49_152)?;
    let (t4_anlz_dir, t4_grid) =
        write_local_anlz_triplet(&cache_dir, t4_uuid, true, 12_600, false)?;
    let mut t4_upsert = TrackUpsert::from_metadata(TrackMetadata {
        id: t4_uuid,
        numeric_id: Some(104),
        audio_hash: Some(t4_hash),
        file_path: t4_audio.to_string_lossy().into_owned(),
        file_format: TrackFileFormat::Mp3,
        file_size_bytes: 49_152,
        title: "Closing Anthem".to_owned(),
        artist: "Sunset Crew".to_owned(),
        album: Some("Sunrise".to_owned()),
        album_artist: None,
        remixer: None,
        composer: None,
        genre: Some("Deep House".to_owned()),
        label: None,
        comment: None,
        isrc: None,
        track_number: Some(1),
        disc_number: Some(1),
        year: Some(2026),
        duration_ms: 210_000,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: Some(320),
        bpm_x100: Some(12_600),
        key: Some(MusicalKey::C),
        rating: 5,
        color_id: None,
        play_count: 0,
        date_added: Some("2026-04-04".to_owned()),
        artwork_id: None,
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: Some(t4_anlz_dir.to_string_lossy().into_owned()),
    });
    t4_upsert.anlz_dir = Some(t4_anlz_dir.to_string_lossy().into_owned());
    t4_upsert.anlz_version = Some(1);
    t4_upsert.analyzed_at = Some(1_750_000_000);
    let t4_db_id = db.upsert_track(t4_upsert)?;
    db.replace_beat_grid(t4_db_id, Some(t4_grid))?;
    db.add_tracks_to_playlist(pl_after, vec![t4_db_id])?;

    let r3 = export_from_db(&db, &config, |_| {})?;
    assert_eq!(r3.total_tracks, 4);
    assert_eq!(
        r3.audio_copied, 1,
        "only newly added Track 4 audio should copy"
    );
    assert_eq!(
        r3.anlz_written, 2,
        "only cue-edited Track 1 and new Track 4 ANLZ should write"
    );
    assert_eq!(r3.artwork_written, 0, "no new artwork was added");
    assert_eq!(
        r3.unchanged_tracks, 2,
        "Track 2 & Track 3 should be unchanged"
    );
    assert!(r3.databases_written);

    // Verify Track 1's USB .EXT has the updated cue comment!
    let pdb3 = ExportPdb::from_bytes(&fs::read(target_root.join("PIONEER/rekordbox/export.pdb"))?)?;
    assert_eq!(pdb3.tracks.len(), 4);
    assert!(pdb3.sequence > pdb.sequence);
    let t1_row3 = pdb3
        .tracks
        .iter()
        .find(|t| t.title == "Popular (Extended Remix)")
        .ok_or("Track 1 missing in run 3")?;
    let t1_dat3 = AnlzFile::parse(&fs::read(
        target_root.join(t1_row3.analyze_path.trim_start_matches('/')),
    )?)?;
    let t1_ext3 = AnlzFile::parse(&fs::read(
        target_root
            .join(t1_row3.analyze_path.trim_start_matches('/'))
            .with_extension("EXT"),
    )?)?;
    let cues3 = extract_triplet(&t1_dat3, Some(&t1_ext3), None)?.cues;
    assert!(cues3.iter().any(|c| c.comment == "Updated Drop A!"));

    // Capture Track 3's exported paths (and unique artwork 2) before Run 4 removes Afterhours!
    let t3_row3 = pdb3
        .tracks
        .iter()
        .find(|t| t.title == "Warehouse Dub")
        .ok_or("Track 3 missing in run 3")?;
    let t3_audio_host = target_root.join(t3_row3.file_path.trim_start_matches('/'));
    let t3_dat_host = target_root.join(t3_row3.analyze_path.trim_start_matches('/'));
    let t3_art_host =
        target_root.join(legacy_artwork_path(t3_row3.artwork_id).trim_start_matches('/'));
    let shared_art_host =
        target_root.join(legacy_artwork_path(t1_row3.artwork_id).trim_start_matches('/'));
    assert!(t3_audio_host.is_file());
    assert!(t3_dat_host.is_file());
    assert!(t3_art_host.is_file());

    // =========================================================================
    // RUN 4: Restrict export to `--playlist Mainstage` -> Track 3 & Track 4 orphaned & deleted!
    // =========================================================================
    let mut cfg4 = config.clone();
    cfg4.playlist_names = vec!["Mainstage".to_owned()];

    let r4 = export_from_db(&db, &cfg4, |_| {})?;
    assert_eq!(r4.total_tracks, 2);
    assert_eq!(r4.exported_playlists, 1);
    assert_eq!(r4.audio_copied, 0);
    assert_eq!(r4.anlz_written, 0);
    assert_eq!(r4.artwork_written, 0);
    assert_eq!(r4.unchanged_tracks, 2);
    assert!(
        r4.files_deleted >= 8,
        "expected Track 3+4 audio/ANLZ/artwork orphans deleted, got {}",
        r4.files_deleted
    );

    assert!(
        !t3_audio_host.exists(),
        "orphaned Track 3 audio must be deleted"
    );
    assert!(
        !t3_dat_host.exists(),
        "orphaned Track 3 ANLZ must be deleted"
    );
    assert!(
        !t3_art_host.exists(),
        "orphaned unique Track 3 artwork must be deleted"
    );
    assert!(
        shared_art_host.is_file(),
        "shared artwork still used by Mainstage MUST be preserved"
    );

    let pdb4 = ExportPdb::from_bytes(&fs::read(target_root.join("PIONEER/rekordbox/export.pdb"))?)?;
    assert_eq!(pdb4.tracks.len(), 2);
    assert_eq!(pdb4.artwork.len(), 1);
    assert_eq!(pdb4.playlist_entries.len(), 2);

    Ok(())
}

#[test]
fn portable_directory_export_conformance_incremental_and_orphan_cleanup() -> TestResult {
    let target = tempdir()?;
    verify_full_lifecycle_against_target(target.path())
}

#[cfg(target_os = "macos")]
#[test]
fn macos_virtual_fat32_dmg_export_conformance_and_incremental_sync() -> TestResult {
    let volume = VirtualFat32Volume::create(32, "OPENDJTEST")?;
    verify_full_lifecycle_against_target(volume.path())
}

#[cfg(target_os = "macos")]
#[test]
fn macos_virtual_fat32_dmg_preflight_statvfs_catches_insufficient_space() -> TestResult {
    let volume = VirtualFat32Volume::create(2, "OPENDJSM")?;
    let work = tempdir()?;
    let cache_dir = work.path().join("cache");
    fs::create_dir_all(&cache_dir)?;

    // Write a 4 MiB file that exceeds the 2 MiB virtual FAT32 volume capacity.
    let big_audio = work.path().join("too_big.wav");
    let big_hash = write_dummy_audio_file(&big_audio, 0x99, 4 * 1024 * 1024)?;
    let selection = ExportSelection {
        tracks: vec![ExportTrackInput {
            track: opendj_db::TrackRecord {
                id: 1,
                metadata: TrackMetadata {
                    id: TrackId::new(),
                    numeric_id: Some(1),
                    audio_hash: Some(big_hash),
                    file_path: big_audio.to_string_lossy().into_owned(),
                    file_format: TrackFileFormat::Wav,
                    file_size_bytes: 4 * 1024 * 1024,
                    title: "Too Large For Stick".to_owned(),
                    artist: "Big Artist".to_owned(),
                    album: None,
                    album_artist: None,
                    remixer: None,
                    composer: None,
                    genre: None,
                    label: None,
                    comment: None,
                    isrc: None,
                    track_number: None,
                    disc_number: None,
                    year: None,
                    duration_ms: 60_000,
                    sample_rate_hz: 44_100,
                    channels: 2,
                    bitrate_kbps: Some(1411),
                    bpm_x100: None,
                    key: None,
                    rating: 0,
                    color_id: None,
                    play_count: 0,
                    date_added: None,
                    artwork_id: None,
                    disable_quantize: false,
                    hot_cue_auto_load: true,
                    analysis_data_path: None,
                },
                mtime_ns: 0,
                lufs_x100: None,
                true_peak_x100: None,
                auto_gain_x100: None,
                artwork_id: None,
                anlz_dir: None,
                anlz_version: None,
                analyzed_at: None,
                created_at: 0,
                updated_at: 0,
            },
            cues: Vec::new(),
            beat_grid: None,
            artwork: None,
        }],
        playlists: Vec::new(),
    };

    let cfg = ExportConfig::new(volume.path(), &cache_dir);
    let err = export_selection(&selection, &cfg, |_| {});
    assert!(
        matches!(err, Err(ExportError::InsufficientSpace { .. })),
        "expected InsufficientSpace from pre-flight statvfs check, got {err:?}"
    );
    Ok(())
}

#[allow(clippy::too_many_lines)]
#[test]
fn oversized_1250_track_playlist_auto_splits_and_blocks_on_policy() -> TestResult {
    let work = tempdir()?;
    let target = tempdir()?;
    let cache_dir = work.path().join("cache");
    fs::create_dir_all(&cache_dir)?;

    let audio_path = work.path().join("seed.mp3");
    let audio_hash = write_dummy_audio_file(&audio_path, 0x55, 1_024)?;

    // 1,250 tracks referencing a valid tiny MP3 fixture (fast, deterministic, real export!).
    let mut tracks = Vec::with_capacity(1_250);
    let mut track_ids = Vec::with_capacity(1_250);
    for i in 1_u32..=1_250 {
        let uuid = TrackId::from_u64(u64::from(i));
        track_ids.push(uuid);
        let meta = TrackMetadata {
            id: uuid,
            numeric_id: Some(u64::from(i)),
            audio_hash: Some(audio_hash),
            file_path: audio_path.to_string_lossy().into_owned(),
            file_format: TrackFileFormat::Mp3,
            file_size_bytes: 1_024,
            title: format!("Track {i:04}"),
            artist: format!("Artist {:02}", (i - 1) % 20 + 1),
            album: Some("Mega Compilation".to_owned()),
            album_artist: None,
            remixer: None,
            composer: None,
            genre: Some("Techno".to_owned()),
            label: None,
            comment: None,
            isrc: None,
            track_number: None,
            disc_number: None,
            year: Some(2026),
            duration_ms: 180_000,
            sample_rate_hz: 44_100,
            channels: 2,
            bitrate_kbps: Some(320),
            bpm_x100: Some(13_000),
            key: None,
            rating: 0,
            color_id: None,
            play_count: 0,
            date_added: None,
            artwork_id: None,
            disable_quantize: false,
            hot_cue_auto_load: true,
            analysis_data_path: None,
        };
        tracks.push(ExportTrackInput {
            track: opendj_db::TrackRecord {
                id: i64::from(i),
                metadata: meta,
                mtime_ns: 0,
                lufs_x100: None,
                true_peak_x100: None,
                auto_gain_x100: None,
                artwork_id: None,
                anlz_dir: None,
                anlz_version: None,
                analyzed_at: None,
                created_at: 0,
                updated_at: 0,
            },
            cues: Vec::new(),
            beat_grid: None,
            artwork: None,
        });
    }

    let selection = ExportSelection {
        tracks,
        playlists: vec![PlaylistNode::Playlist {
            id: 1,
            name: "Festival Crate".to_owned(),
            track_ids,
        }],
    };

    // 1. Block policy must fail cleanly before touching target.
    let mut block_cfg = ExportConfig::new(target.path(), &cache_dir);
    block_cfg.playlist_limit_policy = PlaylistLimitPolicy::Block;
    let blocked = export_selection(&selection, &block_cfg, |_| {});
    assert!(matches!(
        blocked,
        Err(ExportError::PlaylistLimitExceeded {
            track_count: 1_250,
            limit: 1_000,
            ..
        })
    ));

    // 2. Default AutoSplit policy must split into Part 1 (1,000) + Part 2 (250) and emit warning!
    let auto_cfg = ExportConfig::new(target.path(), &cache_dir);
    let report = export_selection(&selection, &auto_cfg, |_| {})?;
    assert_eq!(report.total_tracks, 1_250);
    assert_eq!(report.exported_playlists, 2);
    assert!(report.warnings.iter().any(|w| matches!(
        w,
        ExportWarning::PlaylistSplit {
            original_name,
            track_count: 1_250,
            parts,
        } if original_name == "Festival Crate"
            && parts == &vec![
                "Festival Crate (Part 1)".to_owned(),
                "Festival Crate (Part 2)".to_owned()
            ]
    )));

    let pdb = ExportPdb::from_bytes(&fs::read(
        target.path().join("PIONEER/rekordbox/export.pdb"),
    )?)?;
    assert_eq!(pdb.tracks.len(), 1_250);
    assert_eq!(pdb.playlist_tree.len(), 2);
    let p1 = pdb
        .playlist_tree
        .iter()
        .find(|n| n.name == "Festival Crate (Part 1)")
        .ok_or("Part 1 missing")?;
    let p2 = pdb
        .playlist_tree
        .iter()
        .find(|n| n.name == "Festival Crate (Part 2)")
        .ok_or("Part 2 missing")?;
    assert_eq!(
        pdb.playlist_entries
            .iter()
            .filter(|e| e.playlist_id == p1.id)
            .count(),
        1_000
    );
    assert_eq!(
        pdb.playlist_entries
            .iter()
            .filter(|e| e.playlist_id == p2.id)
            .count(),
        250
    );

    Ok(())
}

fn seed_foreign_rekordbox_drive(root: &Path) -> TestResult {
    let rb_dir = root.join("PIONEER/rekordbox");
    fs::create_dir_all(&rb_dir)?;

    let audio_rel = "/Contents/Existing DJ/Old Album/classic.mp3";
    let anlz_rel = usbanlz_dat_path(audio_rel);
    let art_rel = legacy_artwork_path(1);
    let art_med_rel = legacy_artwork_medium_path(1);

    for rel in [
        audio_rel,
        anlz_rel.as_str(),
        art_rel.as_str(),
        art_med_rel.as_str(),
    ] {
        let host = root.join(rel.trim_start_matches('/'));
        if let Some(p) = host.parent() {
            fs::create_dir_all(p)?;
        }
        fs::write(&host, b"existing rekordbox data")?;
    }
    // Unrelated user file on the USB stick that must NEVER be touched even under CleanSync.
    fs::write(root.join("DJ_NOTES.txt"), b"keep me safe")?;

    let existing_pdb = ExportPdb {
        sequence: 50,
        artists: vec![ArtistRow {
            id: 1,
            name: "Existing DJ".to_owned(),
        }],
        albums: vec![AlbumRow {
            id: 1,
            artist_id: 1,
            unknown1: 0,
            unknown2: 0,
            name: "Old Album".to_owned(),
        }],
        artwork: vec![ArtworkRow {
            id: 1,
            path: art_rel,
        }],
        tracks: vec![TrackRow {
            id: 10,
            artist_id: 1,
            album_id: 1,
            artwork_id: 1,
            title: "Existing Classic".to_owned(),
            filename: "classic.mp3".to_owned(),
            file_path: audio_rel.to_owned(),
            analyze_path: anlz_rel,
            ..TrackRow::default()
        }],
        playlist_tree: vec![PlaylistTreeRow {
            parent_id: 0,
            unknown: 0,
            sort_order: 0,
            id: 5,
            is_folder: false,
            name: "Existing Rekordbox Set".to_owned(),
        }],
        playlist_entries: vec![PlaylistEntryRow {
            entry_index: 1,
            track_id: 10,
            playlist_id: 5,
        }],
        history_playlists: vec![HistoryPlaylistRow {
            id: 1,
            name: "HISTORY 001".to_owned(),
        }],
        history_entries: vec![HistoryEntryRow {
            track_id: 10,
            playlist_id: 1,
            entry_index: 1,
        }],
        properties: vec![PropertyRow {
            number_of_contents: 1,
            ..PropertyRow::default()
        }],
        ..ExportPdb::default()
    };
    fs::write(rb_dir.join("export.pdb"), existing_pdb.to_bytes()?)?;

    let existing_ext = ExportExtPdb {
        sequence: 50,
        my_tags: vec![MyTagRow {
            unknown1: 0,
            unknown2: 0,
            parent_id: 0,
            sort_order: 0,
            id: 1,
            attribute: 0x0100_0000,
            name: "Vibe".to_owned(),
            extra: String::new(),
        }],
        ..ExportExtPdb::default()
    };
    fs::write(rb_dir.join("exportExt.pdb"), existing_ext.to_bytes()?)?;

    Ok(())
}

#[allow(clippy::too_many_lines)]
#[test]
fn reconcile_existing_rekordbox_pdb_merge_and_clean_policies() -> TestResult {
    let work = tempdir()?;
    let cache_dir = work.path().join("cache");
    fs::create_dir_all(&cache_dir)?;

    let new_uuid = TrackId::new();
    let new_audio = work.path().join("fresh_track.mp3");
    let new_hash = write_dummy_audio_file(&new_audio, 0x77, 8_192)?;
    let (anlz_dir, grid) = write_local_anlz_triplet(&cache_dir, new_uuid, true, 12_800, false)?;

    let selection = ExportSelection {
        tracks: vec![ExportTrackInput {
            track: opendj_db::TrackRecord {
                id: 1,
                metadata: TrackMetadata {
                    id: new_uuid,
                    numeric_id: None,
                    audio_hash: Some(new_hash),
                    file_path: new_audio.to_string_lossy().into_owned(),
                    file_format: TrackFileFormat::Mp3,
                    file_size_bytes: 8_192,
                    title: "Fresh OpenDJ Track".to_owned(),
                    artist: "New Producer".to_owned(),
                    album: Some("Debut EP".to_owned()),
                    album_artist: None,
                    remixer: None,
                    composer: None,
                    genre: Some("House".to_owned()),
                    label: None,
                    comment: None,
                    isrc: None,
                    track_number: None,
                    disc_number: None,
                    year: Some(2026),
                    duration_ms: 200_000,
                    sample_rate_hz: 44_100,
                    channels: 2,
                    bitrate_kbps: Some(320),
                    bpm_x100: Some(12_800),
                    key: Some(MusicalKey::Am),
                    rating: 4,
                    color_id: None,
                    play_count: 0,
                    date_added: None,
                    artwork_id: None,
                    disable_quantize: false,
                    hot_cue_auto_load: true,
                    analysis_data_path: Some(anlz_dir.to_string_lossy().into_owned()),
                },
                mtime_ns: 0,
                lufs_x100: None,
                true_peak_x100: None,
                auto_gain_x100: None,
                artwork_id: None,
                anlz_dir: Some(anlz_dir.to_string_lossy().into_owned()),
                anlz_version: Some(1),
                analyzed_at: Some(1_750_000_000),
                created_at: 0,
                updated_at: 0,
            },
            cues: Vec::new(),
            beat_grid: Some(grid),
            artwork: None,
        }],
        playlists: vec![PlaylistNode::Playlist {
            id: 1,
            name: "OpenDJ Set".to_owned(),
            track_ids: vec![new_uuid],
        }],
    };

    // Policy 1: MergeExisting (safe default!) -> preserves existing track, playlist, history, MyTag, and files!
    let merge_drive = tempdir()?;
    seed_foreign_rekordbox_drive(merge_drive.path())?;
    let merge_cfg = ExportConfig::new(merge_drive.path(), &cache_dir);
    let merge_report = export_selection(&selection, &merge_cfg, |_| {})?;

    assert_eq!(merge_report.files_deleted, 0);
    assert!(
        merge_drive
            .path()
            .join("Contents/Existing DJ/Old Album/classic.mp3")
            .is_file()
    );
    let rec = merge_report
        .reconcile_summary
        .ok_or("missing reconcile summary")?;
    assert_eq!(rec.policy, ReconcilePolicy::MergeExisting);
    assert_eq!(rec.existing_tracks, 1);
    assert_eq!(rec.preserved_tracks, 1);

    let merged_pdb = ExportPdb::from_bytes(&fs::read(
        merge_drive.path().join("PIONEER/rekordbox/export.pdb"),
    )?)?;
    assert_eq!(merged_pdb.tracks.len(), 2);
    assert!(
        merged_pdb
            .tracks
            .iter()
            .any(|t| t.title == "Existing Classic" && t.id == 10)
    );
    assert!(
        merged_pdb
            .tracks
            .iter()
            .any(|t| t.title == "Fresh OpenDJ Track" && t.id == 11)
    );
    assert_eq!(merged_pdb.playlist_tree.len(), 2);
    assert_eq!(merged_pdb.history_playlists.len(), 1);
    assert_eq!(merged_pdb.sequence, 51);

    let merged_ext = ExportExtPdb::from_bytes(&fs::read(
        merge_drive.path().join("PIONEER/rekordbox/exportExt.pdb"),
    )?)?;
    assert_eq!(merged_ext.my_tags.len(), 1);
    assert_eq!(merged_ext.my_tags[0].name, "Vibe");

    let m1 = SyncManifest::from_bytes(&fs::read(
        merge_drive
            .path()
            .join(MANIFEST_DRIVE_PATH.trim_start_matches('/')),
    )?)?;
    assert!(m1.has_foreign_state);
    assert_eq!(m1.foreign_max_playlist_id, 5);

    // Run 2a on merged drive: 0 changes -> instant no-op!
    let noop_report = export_selection(&selection, &merge_cfg, |_| {})?;
    assert!(!noop_report.databases_written);
    assert_eq!(noop_report.audio_copied, 0);
    assert_eq!(noop_report.unchanged_tracks, 1);

    // Run 2b on merged drive (`MergeExisting`): add a 2nd OpenDJ track -> ALL foreign rekordbox
    // tracks, playlists, artwork, history, and MyTags MUST still be preserved with zero collisions!
    let second_uuid = TrackId::new();
    let second_audio = work.path().join("second_opendj_track.mp3");
    let second_hash = write_dummy_audio_file(&second_audio, 0x88, 6_144)?;
    let (second_anlz_dir, second_grid) =
        write_local_anlz_triplet(&cache_dir, second_uuid, true, 13_000, false)?;

    let mut selection_v2 = selection.clone();
    selection_v2.tracks.push(ExportTrackInput {
        track: opendj_db::TrackRecord {
            id: 2,
            metadata: TrackMetadata {
                id: second_uuid,
                numeric_id: None,
                audio_hash: Some(second_hash),
                file_path: second_audio.to_string_lossy().into_owned(),
                file_format: TrackFileFormat::Mp3,
                file_size_bytes: 6_144,
                title: "Second OpenDJ Track".to_owned(),
                artist: "Second Producer".to_owned(),
                album: Some("Followup EP".to_owned()),
                album_artist: None,
                remixer: None,
                composer: None,
                genre: Some("Techno".to_owned()),
                label: None,
                comment: None,
                isrc: None,
                track_number: None,
                disc_number: None,
                year: Some(2026),
                duration_ms: 215_000,
                sample_rate_hz: 44_100,
                channels: 2,
                bitrate_kbps: Some(320),
                bpm_x100: Some(13_000),
                key: Some(MusicalKey::Cm),
                rating: 5,
                color_id: None,
                play_count: 0,
                date_added: None,
                artwork_id: None,
                disable_quantize: false,
                hot_cue_auto_load: true,
                analysis_data_path: Some(second_anlz_dir.to_string_lossy().into_owned()),
            },
            mtime_ns: 0,
            lufs_x100: None,
            true_peak_x100: None,
            auto_gain_x100: None,
            artwork_id: None,
            anlz_dir: Some(second_anlz_dir.to_string_lossy().into_owned()),
            anlz_version: Some(1),
            analyzed_at: Some(1_750_000_000),
            created_at: 0,
            updated_at: 0,
        },
        cues: Vec::new(),
        beat_grid: Some(second_grid),
        artwork: None,
    });
    selection_v2.playlists = vec![PlaylistNode::Playlist {
        id: 1,
        name: "OpenDJ Set".to_owned(),
        track_ids: vec![new_uuid, second_uuid],
    }];

    let merge_report_2 = export_selection(&selection_v2, &merge_cfg, |_| {})?;
    assert_eq!(merge_report_2.audio_copied, 1);
    assert_eq!(merge_report_2.anlz_written, 1);
    assert_eq!(merge_report_2.unchanged_tracks, 1);
    assert_eq!(merge_report_2.files_deleted, 0);
    assert!(merge_report_2.databases_written);
    assert!(
        merge_drive
            .path()
            .join("Contents/Existing DJ/Old Album/classic.mp3")
            .is_file()
    );

    let merged_pdb_2 = ExportPdb::from_bytes(&fs::read(
        merge_drive.path().join("PIONEER/rekordbox/export.pdb"),
    )?)?;
    assert_eq!(merged_pdb_2.tracks.len(), 3);
    assert!(
        merged_pdb_2
            .tracks
            .iter()
            .any(|t| t.title == "Existing Classic" && t.id == 10)
    );
    assert!(
        merged_pdb_2
            .tracks
            .iter()
            .any(|t| t.title == "Fresh OpenDJ Track" && t.id == 11)
    );
    assert!(
        merged_pdb_2
            .tracks
            .iter()
            .any(|t| t.title == "Second OpenDJ Track" && t.id == 12)
    );
    assert_eq!(merged_pdb_2.playlist_tree.len(), 2);
    assert!(
        merged_pdb_2
            .playlist_tree
            .iter()
            .any(|pl| pl.name == "Existing Rekordbox Set" && pl.id == 5)
    );
    assert!(
        merged_pdb_2
            .playlist_tree
            .iter()
            .any(|pl| pl.name == "OpenDJ Set" && pl.id > 5)
    );
    assert_eq!(merged_pdb_2.playlist_entries.len(), 3); // 1 foreign + 2 OpenDJ
    assert_eq!(merged_pdb_2.artwork.len(), 1);
    assert_eq!(merged_pdb_2.artwork[0].id, 1);
    assert_eq!(merged_pdb_2.history_playlists.len(), 1);
    assert_eq!(merged_pdb_2.history_playlists[0].name, "HISTORY 001");
    assert_eq!(merged_pdb_2.history_entries.len(), 1);

    let merged_ext_2 = ExportExtPdb::from_bytes(&fs::read(
        merge_drive.path().join("PIONEER/rekordbox/exportExt.pdb"),
    )?)?;
    assert_eq!(merged_ext_2.my_tags.len(), 1);
    assert_eq!(merged_ext_2.my_tags[0].name, "Vibe");

    let m2 = SyncManifest::from_bytes(&fs::read(
        merge_drive
            .path()
            .join(MANIFEST_DRIVE_PATH.trim_start_matches('/')),
    )?)?;
    assert!(m2.has_foreign_state);
    assert_eq!(m2.foreign_max_playlist_id, 5);

    // Run 3 on that previously merged drive with explicit `CleanSync`: removes the preserved
    // foreign rekordbox track/ANLZ/artwork cleanly, keeps BOTH OpenDJ tracks without recopying
    // their audio, keeps DJ_NOTES.txt intact, and clears `has_foreign_state` in the manifest!
    let mut clean_after_merge_cfg = ExportConfig::new(merge_drive.path(), &cache_dir);
    clean_after_merge_cfg.reconcile_policy = ReconcilePolicy::CleanSync;
    let clean_after_merge = export_selection(&selection_v2, &clean_after_merge_cfg, |_| {})?;
    assert_eq!(clean_after_merge.audio_copied, 0);
    assert!(clean_after_merge.files_deleted >= 4);
    assert!(
        !merge_drive
            .path()
            .join("Contents/Existing DJ/Old Album/classic.mp3")
            .exists()
    );
    assert!(merge_drive.path().join("DJ_NOTES.txt").is_file());
    let cleaned_pdb = ExportPdb::from_bytes(&fs::read(
        merge_drive.path().join("PIONEER/rekordbox/export.pdb"),
    )?)?;
    assert_eq!(cleaned_pdb.tracks.len(), 2);
    assert_eq!(cleaned_pdb.playlist_tree.len(), 1);
    let m3 = SyncManifest::from_bytes(&fs::read(
        merge_drive
            .path()
            .join(MANIFEST_DRIVE_PATH.trim_start_matches('/')),
    )?)?;
    assert!(!m3.has_foreign_state);
    assert_eq!(m3.foreign_max_playlist_id, 0);

    // Policy 2 (direct Run 1 CleanSync): replaces export.pdb and removes old Pioneer files, keeping DJ_NOTES.txt safe!
    let clean_drive = tempdir()?;
    seed_foreign_rekordbox_drive(clean_drive.path())?;
    let mut clean_cfg = ExportConfig::new(clean_drive.path(), &cache_dir);
    clean_cfg.reconcile_policy = ReconcilePolicy::CleanSync;
    let clean_report = export_selection(&selection, &clean_cfg, |_| {})?;

    assert!(clean_report.files_deleted >= 4);
    assert!(
        !clean_drive
            .path()
            .join("Contents/Existing DJ/Old Album/classic.mp3")
            .exists()
    );
    assert!(clean_drive.path().join("DJ_NOTES.txt").is_file());
    let clean_pdb = ExportPdb::from_bytes(&fs::read(
        clean_drive.path().join("PIONEER/rekordbox/export.pdb"),
    )?)?;
    assert_eq!(clean_pdb.tracks.len(), 1);
    assert_eq!(clean_pdb.tracks[0].title, "Fresh OpenDJ Track");

    Ok(())
}

#[allow(clippy::too_many_lines)]
#[test]
fn ssd_profile_collisions_missing_anlz_and_corrupt_artwork_recover_cleanly() -> TestResult {
    let work = tempdir()?;
    let target = tempdir()?;
    let cache_dir = work.path().join("empty_cache");
    fs::create_dir_all(&cache_dir)?;

    // Two distinct tracks with identical Artist/Album/filename to exercise collision disambiguation
    // + XML-only missing ANLZ fallback synthesis + corrupt artwork recovery + SSD Q=4 audio streaming.
    let dir_a = work.path().join("a");
    let dir_b = work.path().join("b");
    fs::create_dir_all(&dir_a)?;
    fs::create_dir_all(&dir_b)?;
    let path_a = dir_a.join("duplicate.mp3");
    let path_b = dir_b.join("duplicate.mp3");
    let hash_a = write_dummy_audio_file(&path_a, 0xA1, 4_096)?;
    let hash_b = write_dummy_audio_file(&path_b, 0xB2, 4_096)?;

    let make_input = |id: u64, path: &Path, hash: AudioHash, bad_art: bool| ExportTrackInput {
        track: opendj_db::TrackRecord {
            id: i64::try_from(id).unwrap_or(1),
            metadata: TrackMetadata {
                id: TrackId::from_u64(id),
                numeric_id: Some(id),
                audio_hash: Some(hash),
                file_path: path.to_string_lossy().into_owned(),
                file_format: TrackFileFormat::Mp3,
                file_size_bytes: 4_096,
                title: format!("Dup {id}"),
                artist: "Same Artist".to_owned(),
                album: Some("Same Album".to_owned()),
                album_artist: None,
                remixer: None,
                composer: None,
                genre: None,
                label: None,
                comment: None,
                isrc: None,
                track_number: None,
                disc_number: None,
                year: None,
                duration_ms: 120_000,
                sample_rate_hz: 44_100,
                channels: 2,
                bitrate_kbps: Some(320),
                bpm_x100: Some(12_800),
                key: None,
                rating: 0,
                color_id: None,
                play_count: 0,
                date_added: None,
                artwork_id: None,
                disable_quantize: false,
                hot_cue_auto_load: true,
                analysis_data_path: None,
            },
            mtime_ns: 0,
            lufs_x100: None,
            true_peak_x100: None,
            auto_gain_x100: None,
            artwork_id: None,
            anlz_dir: None,
            anlz_version: None,
            analyzed_at: None,
            created_at: 0,
            updated_at: 0,
        },
        cues: vec![Cue {
            slot: CueSlot::Hot(0),
            is_active_loop: false,
            in_time_ms: 2_000,
            in_time_us: 0,
            out_time_ms: None,
            out_time_us: 0,
            color: None,
            comment: "Cue A".to_owned(),
            loop_fraction: None,
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        }],
        beat_grid: Some(make_synthetic_beat_grid(12_800, 8)),
        artwork: if bad_art {
            Some(opendj_db::ArtworkRecord {
                id: 99,
                hash: "corrupt_art".to_owned(),
                mime_type: "image/jpeg".to_owned(),
                bytes: Some(b"not-a-jpeg".to_vec()),
                local_path: None,
                width: 0,
                height: 0,
                created_at: 0,
            })
        } else {
            None
        },
    };

    let selection = ExportSelection {
        tracks: vec![
            make_input(1, &path_a, hash_a, true),
            make_input(2, &path_b, hash_b, false),
        ],
        playlists: Vec::new(),
    };

    let mut cfg = ExportConfig::new(target.path(), &cache_dir);
    cfg.flash_profile = FlashProfile::HighSpeedSsd;

    let report = export_selection(&selection, &cfg, |_| {})?;
    assert_eq!(report.audio_copied, 2);
    assert_eq!(report.anlz_written, 2); // Synthesized fallback .DAT/.EXT for both!
    assert_eq!(report.artwork_written, 0); // Corrupt art recovered gracefully!
    assert!(
        report
            .warnings
            .iter()
            .any(|w| matches!(w, ExportWarning::MissingAnlzCache { .. }))
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|w| matches!(w, ExportWarning::ArtworkDecodeFailed { .. }))
    );

    let pdb = ExportPdb::from_bytes(&fs::read(
        target.path().join("PIONEER/rekordbox/export.pdb"),
    )?)?;
    assert_eq!(pdb.tracks.len(), 2);
    assert_eq!(pdb.tracks[0].filename, "duplicate.mp3");
    assert_eq!(pdb.tracks[1].filename, "duplicate_1.mp3");
    assert_eq!(pdb.tracks[0].artwork_id, 0);
    assert_eq!(pdb.artwork.len(), 0);

    // Missing source file must fail cleanly with ExportError::MissingSourceFile.
    fs::remove_file(&path_b)?;
    let missing_err = export_selection(&selection, &cfg, |_| {});
    assert!(matches!(
        missing_err,
        Err(ExportError::MissingSourceFile { .. })
    ));

    // Missing requested playlist in DB must fail cleanly with ExportError::InvalidConfig.
    let db = LibraryDb::open_in_memory()?;
    let mut bad_pl_cfg = ExportConfig::new(target.path(), &cache_dir);
    bad_pl_cfg.playlist_names = vec!["DoesNotExist".to_owned()];
    assert!(matches!(
        export_from_db(&db, &bad_pl_cfg, |_| {}),
        Err(ExportError::InvalidConfig(_))
    ));

    Ok(())
}
