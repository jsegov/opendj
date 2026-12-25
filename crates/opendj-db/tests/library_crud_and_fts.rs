//! Integration tests for schema migrations, PRAGMAs, CRUD round-trips (tracks, artwork,
//! cues A–P + Active Loop, beatgrids, nested playlists), multi-column sorting, and FTS5 sync.

#![allow(unused_crate_dependencies)]

use std::error::Error;

use opendj_core::{
    AudioHash, BeatAnalysisMode, BeatEntry, BeatGrid, Cue, CueColor, CueMpegInfo, CueSeekInfo,
    CueSlot, LoopFraction, LoudnessInfo, MemoryCueColor, MusicalKey, PlaylistNode, TrackFileFormat,
    TrackId, TrackMetadata,
};
use opendj_db::{
    ArtworkInput, CURRENT_SCHEMA_VERSION, DbError, LibraryDb, SortSpec, TrackQuery, TrackRecord,
    TrackSortColumn, TrackUpsert, build_safe_fts5_query, f32_to_x100, run_migrations, x100_to_f32,
};
use rusqlite::Connection;
use tempfile::tempdir;

type TestResult = std::result::Result<(), Box<dyn Error>>;

fn sample_metadata(path: &str, title: &str, artist: &str) -> TrackMetadata {
    TrackMetadata {
        id: TrackId::new(),
        numeric_id: Some(1001),
        audio_hash: Some(AudioHash::new(0x0123_4567_89ab_cdef)),
        file_path: path.to_owned(),
        file_format: TrackFileFormat::Flac,
        file_size_bytes: 42_000_000,
        title: title.to_owned(),
        artist: artist.to_owned(),
        album: Some("Late Night Sessions".to_owned()),
        album_artist: Some("Various Artists".to_owned()),
        remixer: Some("Club Edit".to_owned()),
        composer: Some("Composer Name".to_owned()),
        genre: Some("Tech House".to_owned()),
        label: Some("Defected".to_owned()),
        comment: Some("Peak hour weapon".to_owned()),
        isrc: Some("USRC17607839".to_owned()),
        track_number: Some(3),
        disc_number: Some(1),
        year: Some(2025),
        duration_ms: 312_450,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: Some(1411),
        bpm_x100: Some(12_800),
        key: Some(MusicalKey::Cm),
        rating: 5,
        color_id: Some(3),
        play_count: 14,
        date_added: Some("2026-01-15".to_owned()),
        artwork_id: None,
        disable_quantize: true,
        hot_cue_auto_load: false,
        analysis_data_path: Some("abc/def-1234".to_owned()),
    }
}

#[test]
fn migrations_are_idempotent_verify_wal_pragmas_and_reject_newer_versions() -> TestResult {
    let dir = tempdir()?;
    let db_path = dir.path().join("opendj.db");

    {
        let db = LibraryDb::open(&db_path)?;
        let pragmas = db.pragma_status()?;
        assert_eq!(pragmas.journal_mode, "wal");
        assert_eq!(pragmas.synchronous, 1);
        assert_eq!(pragmas.cache_size, -65_536);
        assert_eq!(pragmas.temp_store, 2);
        assert_eq!(pragmas.foreign_keys, 1);
        assert_eq!(pragmas.busy_timeout, 5_000);

        let reader = db.open_reader()?;
        let r_pragmas = reader.pragma_status()?;
        assert_eq!(r_pragmas.journal_mode, "wal");
        assert_eq!(r_pragmas.foreign_keys, 1);
        assert_eq!(r_pragmas.cache_size, -65_536);

        let meta = sample_metadata("/music/persist.flac", "Persisted", "Artist A");
        let id = db.upsert_track(TrackUpsert::from_metadata(meta))?;
        assert!(id > 0);
    }

    // Reopen existing DB: migration must be a no-op and data must remain intact.
    {
        let db = LibraryDb::open(&db_path)?;
        assert_eq!(db.schema_version()?, CURRENT_SCHEMA_VERSION);
        assert_eq!(db.applied_migrations()?.len(), 2);
        assert_eq!(db.count_tracks()?, 1);
    }

    // Explicitly running migrations again returns 0 newly applied migrations.
    let mut raw_conn = Connection::open(&db_path)?;
    assert_eq!(run_migrations(&mut raw_conn)?, 0);

    // Simulate a DB written by a future schema version -> rejected cleanly.
    raw_conn.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (999, 'future', 0)",
        [],
    )?;
    drop(raw_conn);

    let err = LibraryDb::open(&db_path)
        .err()
        .ok_or("expected version error")?;
    assert!(matches!(
        err,
        DbError::SchemaVersionTooNew {
            found: 999,
            supported: CURRENT_SCHEMA_VERSION
        }
    ));
    Ok(())
}

#[test]
fn artwork_validation_and_hash_deduplication() -> TestResult {
    let db = LibraryDb::open_in_memory()?;

    let invalid_art = ArtworkInput {
        hash: String::new(),
        mime_type: "image/jpeg".to_owned(),
        bytes: Some(vec![0xff, 0xd8]),
        local_path: None,
        width: 240,
        height: 240,
    };
    assert!(matches!(
        db.upsert_artwork(invalid_art),
        Err(DbError::InvalidArgument(_))
    ));

    let missing_payload = ArtworkInput {
        hash: "deadbeef".to_owned(),
        mime_type: "image/jpeg".to_owned(),
        bytes: None,
        local_path: None,
        width: 240,
        height: 240,
    };
    assert!(matches!(
        db.upsert_artwork(missing_payload),
        Err(DbError::InvalidArgument(_))
    ));

    let empty_mime = ArtworkInput {
        hash: "deadbeef".to_owned(),
        mime_type: "  ".to_owned(),
        bytes: Some(vec![1, 2, 3]),
        local_path: None,
        width: 240,
        height: 240,
    };
    assert!(matches!(
        db.upsert_artwork(empty_mime),
        Err(DbError::InvalidArgument(_))
    ));

    let art_id_1 = db.upsert_artwork(ArtworkInput {
        hash: "sha256-cover-1".to_owned(),
        mime_type: "image/jpeg".to_owned(),
        bytes: Some(vec![0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]),
        local_path: Some("/cache/art/cover1.jpg".to_owned()),
        width: 240,
        height: 240,
    })?;
    let art_id_2 = db.upsert_artwork(ArtworkInput {
        hash: "sha256-cover-1".to_owned(),
        mime_type: "image/jpeg".to_owned(),
        bytes: None,
        local_path: Some("/cache/art/cover1.jpg".to_owned()),
        width: 240,
        height: 240,
    })?;
    assert_eq!(art_id_1, art_id_2);

    let art = db.get_artwork(art_id_1)?.ok_or("missing artwork by id")?;
    assert_eq!(art.hash, "sha256-cover-1");
    assert_eq!(art.width, 240);
    assert_eq!(
        art.bytes.as_deref(),
        Some(&[0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10][..])
    );
    assert_eq!(
        db.get_artwork_by_hash("sha256-cover-1")?.map(|a| a.id),
        Some(art_id_1)
    );
    Ok(())
}

#[test]
fn track_metadata_full_roundtrip_preserves_all_fields() -> TestResult {
    let db = LibraryDb::open_in_memory()?;
    let art_id_1 = db.upsert_artwork(ArtworkInput {
        hash: "sha256-cover-track".to_owned(),
        mime_type: "image/jpeg".to_owned(),
        bytes: Some(vec![0xff, 0xd8, 0xff, 0xe0]),
        local_path: None,
        width: 240,
        height: 240,
    })?;

    let meta = sample_metadata("/music/full.flac", "Sudamerica", "Victor Alc");
    let orig_uuid = meta.id;
    let mut upsert = TrackUpsert::from_metadata(meta.clone()).with_loudness(LoudnessInfo {
        integrated_lufs: -8.50,
        true_peak_dbtp: -0.35,
        auto_gain_db: 1.25,
        loudness_range_lu: None,
    });
    upsert.mtime_ns = 1_734_567_890_123_456_789;
    upsert.artwork_id = Some(art_id_1);
    upsert.anlz_version = Some(3);
    upsert.analyzed_at = Some(1_734_567_900);

    let track_id = db.upsert_track(upsert)?;
    let loaded = db.get_track_by_id(track_id)?.ok_or("missing track by id")?;
    assert_full_track_matches(&loaded, track_id, orig_uuid, &meta, art_id_1)?;

    // Lookup by UUID & file_path
    assert_eq!(
        db.get_track_by_uuid(orig_uuid)?.map(|t| t.id),
        Some(track_id)
    );
    assert_eq!(
        db.get_track_by_path("/music/full.flac")?.map(|t| t.id),
        Some(track_id)
    );
    assert_eq!(
        db.get_track_detail_by_uuid(orig_uuid)?.map(|d| d.track.id),
        Some(track_id)
    );

    // Re-upsert same path with new title & None analysis fields -> preserves id, uuid, loudness, anlz!
    let mut updated_meta = sample_metadata("/music/full.flac", "Sudamerica (VIP)", "Victor Alc");
    updated_meta.audio_hash = None;
    updated_meta.analysis_data_path = None;
    let same_id = db.upsert_track(TrackUpsert::from_metadata(updated_meta))?;
    assert_eq!(same_id, track_id);

    let reloaded = db
        .get_track_by_id(track_id)?
        .ok_or("missing reloaded track")?;
    assert_eq!(reloaded.metadata.id, orig_uuid);
    assert_eq!(reloaded.metadata.title, "Sudamerica (VIP)");
    assert_eq!(reloaded.lufs_x100, Some(-850));
    assert_eq!(reloaded.anlz_dir.as_deref(), Some("abc/def-1234"));
    assert_eq!(reloaded.artwork_id, Some(art_id_1));

    assert!(db.delete_track(track_id)?);
    assert!(!db.delete_track(track_id)?);
    assert!(db.get_track_by_id(track_id)?.is_none());
    Ok(())
}

fn assert_full_track_matches(
    loaded: &TrackRecord,
    track_id: i64,
    orig_uuid: TrackId,
    meta: &TrackMetadata,
    art_id_1: i64,
) -> TestResult {
    assert_eq!(loaded.id, track_id);
    assert_eq!(loaded.metadata.id, orig_uuid);
    assert_eq!(loaded.metadata.numeric_id, Some(1001));
    assert_eq!(loaded.metadata.audio_hash, meta.audio_hash);
    assert_eq!(loaded.metadata.file_format, TrackFileFormat::Flac);
    assert_eq!(loaded.metadata.title, "Sudamerica");
    assert_eq!(loaded.metadata.artist, "Victor Alc");
    assert_eq!(
        loaded.metadata.album.as_deref(),
        Some("Late Night Sessions")
    );
    assert_eq!(
        loaded.metadata.album_artist.as_deref(),
        Some("Various Artists")
    );
    assert_eq!(loaded.metadata.remixer.as_deref(), Some("Club Edit"));
    assert_eq!(loaded.metadata.composer.as_deref(), Some("Composer Name"));
    assert_eq!(loaded.metadata.genre.as_deref(), Some("Tech House"));
    assert_eq!(loaded.metadata.label.as_deref(), Some("Defected"));
    assert_eq!(loaded.metadata.comment.as_deref(), Some("Peak hour weapon"));
    assert_eq!(loaded.metadata.isrc.as_deref(), Some("USRC17607839"));
    assert_eq!(loaded.metadata.track_number, Some(3));
    assert_eq!(loaded.metadata.disc_number, Some(1));
    assert_eq!(loaded.metadata.year, Some(2025));
    assert_eq!(loaded.metadata.duration_ms, 312_450);
    assert_eq!(loaded.metadata.sample_rate_hz, 44_100);
    assert_eq!(loaded.metadata.channels, 2);
    assert_eq!(loaded.metadata.bitrate_kbps, Some(1411));
    assert_eq!(loaded.metadata.bpm_x100, Some(12_800));
    assert_eq!(loaded.metadata.key, Some(MusicalKey::Cm));
    assert_eq!(loaded.metadata.rating, 5);
    assert_eq!(loaded.metadata.color_id, Some(3));
    assert_eq!(loaded.metadata.play_count, 14);
    assert_eq!(loaded.metadata.date_added.as_deref(), Some("2026-01-15"));
    assert_eq!(loaded.artwork_id, Some(art_id_1));
    assert!(loaded.metadata.disable_quantize);
    assert!(!loaded.metadata.hot_cue_auto_load);
    assert_eq!(loaded.mtime_ns, 1_734_567_890_123_456_789);
    assert_eq!(loaded.lufs_x100, Some(-850));
    assert_eq!(loaded.true_peak_x100, Some(-35));
    assert_eq!(loaded.auto_gain_x100, Some(125));
    assert_eq!(loaded.anlz_dir.as_deref(), Some("abc/def-1234"));
    assert_eq!(loaded.anlz_version, Some(3));
    assert_eq!(loaded.analyzed_at, Some(1_734_567_900));

    let loudness = loaded.loudness_info().ok_or("expected loudness info")?;
    assert!((loudness.integrated_lufs - (-8.50_f32)).abs() < 0.01);
    assert!((loudness.true_peak_dbtp - (-0.35_f32)).abs() < 0.01);
    assert!((loudness.auto_gain_db - 1.25_f32).abs() < 0.01);
    assert_eq!(f32_to_x100(f32::NAN), None);
    assert!((x100_to_f32(-850) - (-8.50_f32)).abs() < 0.01);
    Ok(())
}

#[test]
fn track_formats_and_validation_reject_invalid_inputs() -> TestResult {
    let db = LibraryDb::open_in_memory()?;
    let all_formats = [
        TrackFileFormat::Mp3,
        TrackFileFormat::Flac,
        TrackFileFormat::Wav,
        TrackFileFormat::Aiff,
        TrackFileFormat::M4aAac,
        TrackFileFormat::M4aAlac,
        TrackFileFormat::Ogg,
    ];
    for (idx, fmt) in all_formats.into_iter().enumerate() {
        let mut m = sample_metadata(
            &format!("/music/fmt_{idx}.bin"),
            &format!("Fmt {idx}"),
            "Tester",
        );
        m.file_format = fmt;
        let id = db.upsert_track(TrackUpsert::from_metadata(m))?;
        let fetched = db.get_track_by_id(id)?.ok_or("missing format track")?;
        assert_eq!(fetched.metadata.file_format, fmt);
    }

    let mut bad = sample_metadata("", "Empty Path", "Artist");
    assert!(matches!(
        db.upsert_track(TrackUpsert::from_metadata(bad.clone())),
        Err(DbError::InvalidArgument(_))
    ));
    bad.file_path = "/music/bad.mp3".to_owned();
    bad.rating = 9;
    assert!(matches!(
        db.upsert_track(TrackUpsert::from_metadata(bad)),
        Err(DbError::Core(_))
    ));
    Ok(())
}

fn build_full_cue_fixture() -> std::result::Result<Vec<Cue>, Box<dyn Error>> {
    let mut cues = vec![
        Cue {
            slot: CueSlot::Memory,
            is_active_loop: false,
            in_time_ms: 1_250,
            in_time_us: 345,
            out_time_ms: None,
            out_time_us: 0,
            color: Some(CueColor::from_memory(MemoryCueColor::Pink)),
            comment: "Intro Cue".to_owned(),
            loop_fraction: None,
            in_seek_info: Some(CueSeekInfo {
                decoding_start_frame: 55_125,
                file_offset_in_block: 4_096,
                samples_in_block: 1_152,
            }),
            out_seek_info: None,
            mpeg_info: Some(CueMpegInfo {
                in_mpeg_frame: 48,
                out_mpeg_frame: 0,
                in_mpeg_abs: 20_000,
                out_mpeg_abs: 0,
            }),
        },
        Cue {
            slot: CueSlot::Memory,
            is_active_loop: true,
            in_time_ms: 180_000,
            in_time_us: 120,
            out_time_ms: Some(187_500),
            out_time_us: 890,
            color: Some(CueColor::from_memory(MemoryCueColor::Orange)),
            comment: "Outro Active Loop".to_owned(),
            loop_fraction: Some(LoopFraction::SIXTEEN),
            in_seek_info: Some(CueSeekInfo {
                decoding_start_frame: 7_938_000,
                file_offset_in_block: 1_048_576,
                samples_in_block: 1_152,
            }),
            out_seek_info: Some(CueSeekInfo {
                decoding_start_frame: 8_268_750,
                file_offset_in_block: 1_100_000,
                samples_in_block: 1_152,
            }),
            mpeg_info: Some(CueMpegInfo {
                in_mpeg_frame: 6_890,
                out_mpeg_frame: 7_177,
                in_mpeg_abs: 2_880_000,
                out_mpeg_abs: 3_000_000,
            }),
        },
        Cue {
            slot: CueSlot::Memory,
            is_active_loop: false,
            in_time_ms: 210_000,
            in_time_us: 0,
            out_time_ms: Some(214_000),
            out_time_us: 500,
            color: None,
            comment: "Secondary Memory Loop".to_owned(),
            loop_fraction: Some(LoopFraction::EIGHT),
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        },
    ];

    for idx in 0_u8..=15 {
        let (cti, r, g, b) = CueColor::HOT_CUE_PALETTE[usize::from(idx)];
        let is_loop = idx % 3 == 0;
        let in_ms = u32::from(idx) * 10_000 + 5_000;
        let letter = CueSlot::Hot(idx).letter().ok_or("expected letter")?;
        cues.push(Cue {
            slot: CueSlot::Hot(idx),
            is_active_loop: false,
            in_time_ms: in_ms,
            in_time_us: u16::from(idx) * 50,
            out_time_ms: is_loop.then_some(in_ms + 3_750),
            out_time_us: if is_loop { 250 } else { 0 },
            color: Some(CueColor::from_hot_cue(cti, r, g, b)?),
            comment: format!("Hot Pad {letter} Café"),
            loop_fraction: is_loop.then_some(LoopFraction::FOUR),
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        });
    }
    Ok(cues)
}

#[test]
fn cues_all_slots_a_to_p_active_loop_colors_comments_and_seek_roundtrip() -> TestResult {
    let db = LibraryDb::open_in_memory()?;
    let track_id = db.upsert_track(TrackUpsert::from_metadata(sample_metadata(
        "/music/cues.mp3",
        "Cue Master",
        "DJ Test",
    )))?;

    let expected_cues = build_full_cue_fixture()?;
    let ids = db.replace_track_cues(track_id, expected_cues.clone())?;
    assert_eq!(ids.len(), 19);

    let loaded = db.get_track_cues(track_id)?;
    assert_eq!(loaded.len(), 19);
    let loaded_cues: Vec<Cue> = loaded.iter().map(|r| r.cue.clone()).collect();
    assert_eq!(loaded_cues, expected_cues);

    // Upsert Hot Cue A updates existing row in place
    let hot_a_orig_id = loaded[3].id;
    let mut updated_hot_a = expected_cues[3].clone();
    updated_hot_a.comment = "Drop A Updated".to_owned();
    updated_hot_a.in_time_ms = 6_000;
    let hot_a_new_id = db.upsert_cue(track_id, updated_hot_a)?;
    assert_eq!(hot_a_new_id, hot_a_orig_id);

    // Switching Active Loop demotes previous active loop automatically
    let mut new_active = expected_cues[2].clone();
    new_active.is_active_loop = true;
    let _ = db.upsert_cue(track_id, new_active)?;

    let after_switch = db.get_track_cues(track_id)?;
    let active_loops: Vec<&Cue> = after_switch
        .iter()
        .map(|r| &r.cue)
        .filter(|c| c.is_active_loop)
        .collect();
    assert_eq!(active_loops.len(), 1);
    assert_eq!(active_loops[0].in_time_ms, 210_000);

    // Reject replace_track_cues with 2 active loops
    let two_actives = vec![expected_cues[1].clone(), {
        let mut c = expected_cues[2].clone();
        c.is_active_loop = true;
        c
    }];
    assert!(matches!(
        db.replace_track_cues(track_id, two_actives),
        Err(DbError::InvalidArgument(_))
    ));

    // Delete single cue by ID and hot cue P by slot
    assert!(db.delete_cue(loaded[0].id)?);
    assert!(!db.delete_cue(loaded[0].id)?);
    assert!(db.delete_hot_cue(track_id, CueSlot::Hot(15))?);
    assert!(!db.delete_hot_cue(track_id, CueSlot::Hot(15))?);
    assert_eq!(db.get_track_cues(track_id)?.len(), 17);
    Ok(())
}

#[test]
fn beat_grid_normal_and_dynamic_roundtrip_with_pqtz_checksum() -> TestResult {
    let db = LibraryDb::open_in_memory()?;
    let track_id = db.upsert_track(TrackUpsert::from_metadata(sample_metadata(
        "/music/grid.aiff",
        "Grid Track",
        "DJ Grid",
    )))?;

    assert!(db.get_beat_grid(track_id)?.is_none());
    assert!(db.get_beat_grid_checksum(track_id)?.is_none());

    let normal_grid = BeatGrid {
        mode: BeatAnalysisMode::Normal,
        beat_adjust_offset: -12,
        beat_num_offset: 4,
        entries: vec![
            BeatEntry::new(1, 12_800, 77, 29)?,
            BeatEntry::new(2, 12_800, 545, 779)?,
            BeatEntry::new(3, 12_800, 1_014, 529)?,
            BeatEntry::new(4, 12_800, 1_483, 279)?,
        ],
    };
    db.replace_beat_grid(track_id, Some(normal_grid.clone()))?;

    let loaded = db
        .get_beat_grid(track_id)?
        .ok_or("missing normal beatgrid")?;
    assert_eq!(loaded, normal_grid);
    assert_eq!(
        db.get_beat_grid_checksum(track_id)?,
        Some(normal_grid.pqtz_checksum())
    );

    let dynamic_grid = BeatGrid::new(
        BeatAnalysisMode::Dynamic,
        vec![
            BeatEntry::new(1, 12_000, 0, 0)?,
            BeatEntry::new(2, 12_000, 500, 0)?,
            BeatEntry::new(3, 12_400, 983, 871)?,
            BeatEntry::new(4, 12_800, 1_452, 621)?,
        ],
    )?;
    db.replace_beat_grid(track_id, Some(dynamic_grid.clone()))?;

    let detail = db
        .get_track_detail(track_id)?
        .ok_or("missing track detail")?;
    assert_eq!(detail.beat_grid, Some(dynamic_grid.clone()));
    assert_eq!(
        db.get_beat_grid_checksum(track_id)?,
        Some(dynamic_grid.pqtz_checksum())
    );

    db.replace_beat_grid(track_id, None)?;
    assert!(db.get_beat_grid(track_id)?.is_none());
    Ok(())
}

fn assert_playlist_validation_errors(db: &LibraryDb, folder_id: i64, playlist_id: i64, t1: i64) {
    assert!(matches!(
        db.create_playlist(None, "   ", false, None),
        Err(DbError::InvalidArgument(_))
    ));
    assert!(matches!(
        db.rename_playlist(playlist_id, "   "),
        Err(DbError::InvalidArgument(_))
    ));
    assert!(matches!(
        db.add_tracks_to_playlist(folder_id, vec![t1]),
        Err(DbError::InvalidArgument(_))
    ));
    assert!(matches!(
        db.create_playlist(Some(playlist_id), "Invalid Child", false, None),
        Err(DbError::InvalidArgument(_))
    ));
    assert!(matches!(
        db.create_playlist(Some(999_999), "Missing Parent", false, None),
        Err(DbError::NotFound(_))
    ));
    assert!(matches!(
        db.add_tracks_to_playlist(999_999, vec![t1]),
        Err(DbError::NotFound(_))
    ));
}

#[test]
fn playlists_and_folders_tree_ordering_move_cycle_guard_and_cascade_delete() -> TestResult {
    let db = LibraryDb::open_in_memory()?;
    let t1 = db.upsert_track(TrackUpsert::from_metadata(sample_metadata(
        "/music/p1.mp3",
        "Track One",
        "Artist 1",
    )))?;
    let t2 = db.upsert_track(TrackUpsert::from_metadata(sample_metadata(
        "/music/p2.mp3",
        "Track Two",
        "Artist 2",
    )))?;
    let t3 = db.upsert_track(TrackUpsert::from_metadata(sample_metadata(
        "/music/p3.mp3",
        "Track Three",
        "Artist 3",
    )))?;

    let root_folder = db.create_playlist(None, "Club Sets", true, None)?;
    let sub_folder = db.create_playlist(Some(root_folder), "2026", true, None)?;
    let pl_peak = db.create_playlist(Some(sub_folder), "Peak Hour", false, None)?;
    let pl_favs = db.create_playlist(None, "Favorites", false, None)?;

    assert_playlist_validation_errors(&db, root_folder, pl_favs, t1);

    assert_eq!(db.add_tracks_to_playlist(pl_peak, vec![t1, t2, t1, t3])?, 4);
    assert_eq!(db.add_tracks_to_playlist(pl_peak, vec![])?, 0);
    assert_eq!(db.add_tracks_to_playlist(pl_favs, vec![t3])?, 1);

    let entries = db.playlist_tracks(pl_peak)?;
    assert_eq!(
        entries
            .iter()
            .map(|e| (e.position, e.track.id))
            .collect::<Vec<_>>(),
        vec![(0, t1), (1, t2), (2, t1), (3, t3)]
    );

    let tree = db.playlist_tree()?;
    assert_eq!(tree.len(), 2);
    assert_eq!(tree[0].playlist.name, "Club Sets");
    assert_eq!(tree[0].track_count, 4);
    assert_eq!(tree[0].children[0].playlist.name, "2026");
    assert_eq!(tree[1].playlist.name, "Favorites");
    assert_eq!(tree[1].track_count, 1);

    let core_tree = db.playlist_tree_core()?;
    assert_eq!(core_tree.len(), 2);
    assert!(matches!(core_tree[0], PlaylistNode::Folder { .. }));
    assert_eq!(core_tree[0].track_count(), 4);
    assert_eq!(core_tree[1].track_count(), 1);

    assert!(db.remove_playlist_position(pl_peak, 1)?);
    assert!(!db.remove_playlist_position(pl_peak, 99)?);
    assert_eq!(db.remove_track_from_playlist(pl_peak, t1)?, 2);
    let after_track = db.playlist_tracks(pl_peak)?;
    assert_eq!(
        after_track
            .iter()
            .map(|e| (e.position, e.track.id))
            .collect::<Vec<_>>(),
        vec![(0, t3)]
    );

    assert!(db.rename_playlist(pl_peak, "Afterhours")?);
    assert_eq!(
        db.get_playlist(pl_peak)?.map(|p| p.name),
        Some("Afterhours".to_owned())
    );
    assert!(matches!(
        db.move_playlist(root_folder, Some(sub_folder), 0),
        Err(DbError::InvalidArgument(_))
    ));
    assert!(db.move_playlist(pl_favs, Some(root_folder), 0)?);
    assert_eq!(
        db.get_playlist(pl_favs)?.and_then(|p| p.parent_id),
        Some(root_folder)
    );
    assert!(db.delete_playlist(root_folder)?);
    assert!(!db.delete_playlist(root_folder)?);
    assert_eq!(db.playlist_tree()?.len(), 0);
    assert_eq!(db.count_tracks()?, 3);
    Ok(())
}

#[test]
fn fts5_search_synchronizes_insert_update_delete_and_passes_integrity_check() -> TestResult {
    let db = LibraryDb::open_in_memory()?;

    let mut m1 = sample_metadata("/music/fts1.mp3", "Café del Mar", "Kuff & J.V.O");
    m1.album = Some("Ibiza Sunrise".to_owned());
    m1.genre = Some("Melodic Techno".to_owned());
    m1.label = Some("Afterlife".to_owned());
    m1.comment = Some("Warmup groover".to_owned());
    let id1 = db.upsert_track(TrackUpsert::from_metadata(m1.clone()))?;

    let mut m2 = sample_metadata("/music/fts2.flac", "Sudamerica", "Victor Alc");
    m2.album = Some("Andes EP".to_owned());
    m2.genre = Some("Afro House".to_owned());
    m2.label = Some("Keinemusik".to_owned());
    m2.comment = Some("Closing anthem".to_owned());
    let id2 = db.upsert_track(TrackUpsert::from_metadata(m2))?;

    assert_eq!(db.search_tracks("cafe", 0, 10)?.total_count, 1);
    assert_eq!(db.search_tracks("Kuff & J.V.O", 0, 10)?.tracks[0].id, id1);
    assert_eq!(db.search_tracks("Afterlife", 0, 10)?.tracks[0].id, id1);
    assert_eq!(db.search_tracks("Warmup", 0, 10)?.tracks[0].id, id1);
    assert_eq!(db.search_tracks("Vic", 0, 10)?.tracks[0].id, id2);
    assert_eq!(db.search_tracks("Keinemusik", 0, 10)?.tracks[0].id, id2);
    assert_eq!(db.search_tracks("Closing", 0, 10)?.tracks[0].id, id2);

    let raw_hits = db.search_tracks_fts_raw("label:Afterlife", 0, 10)?;
    assert_eq!(raw_hits.total_count, 1);
    assert_eq!(raw_hits.tracks[0].id, id1);

    assert_eq!(build_safe_fts5_query("   & --- ! "), None);
    assert_eq!(db.search_tracks("   & --- ! ", 0, 10)?.total_count, 0);
    assert_eq!(db.search_tracks_fts_raw("   ", 0, 10)?.total_count, 0);

    // UPDATE sync: change title/label/comment and clear album to NULL
    m1.title = "Midnight Berlin".to_owned();
    m1.album = None;
    m1.label = Some("Ostgut Ton".to_owned());
    m1.comment = Some("Warehouse banger".to_owned());
    let _ = db.upsert_track(TrackUpsert::from_metadata(m1))?;

    assert_eq!(db.search_tracks("cafe", 0, 10)?.total_count, 0);
    assert_eq!(db.search_tracks("Afterlife", 0, 10)?.total_count, 0);
    assert_eq!(db.search_tracks("Berlin", 0, 10)?.tracks[0].id, id1);
    assert_eq!(db.search_tracks("Ostgut", 0, 10)?.tracks[0].id, id1);
    assert_eq!(db.search_tracks("Warehouse", 0, 10)?.tracks[0].id, id1);

    // DELETE sync
    assert!(db.delete_track(id2)?);
    assert_eq!(db.search_tracks("Victor", 0, 10)?.total_count, 0);
    assert_eq!(db.search_tracks("Keinemusik", 0, 10)?.total_count, 0);

    db.with_reader(|conn| {
        conn.execute(
            "INSERT INTO tracks_fts(tracks_fts) VALUES('integrity-check')",
            [],
        )?;
        Ok(())
    })?;
    Ok(())
}

fn seed_sortable_tracks(db: &LibraryDb) -> TestResult {
    let specs = [
        (
            "/m/1.mp3",
            "Zeta",
            "Alpha",
            "House",
            12_400_u16,
            MusicalKey::Am,
            3_u8,
            Some(100_i64),
        ),
        (
            "/m/2.mp3",
            "Beta",
            "Alpha",
            "House",
            12_800,
            MusicalKey::Cm,
            5,
            Some(200),
        ),
        (
            "/m/3.mp3",
            "Gamma",
            "Bravo",
            "Techno",
            13_200,
            MusicalKey::Cm,
            4,
            None,
        ),
        (
            "/m/4.mp3",
            "Delta",
            "Charlie",
            "House",
            12_600,
            MusicalKey::Dm,
            2,
            None,
        ),
    ];

    for (idx, &(path, title, artist, genre, bpm, key, rating, analyzed)) in specs.iter().enumerate()
    {
        let mut m = sample_metadata(path, title, artist);
        m.genre = Some(genre.to_owned());
        m.bpm_x100 = Some(bpm);
        m.key = Some(key);
        m.rating = rating;
        m.play_count = u32::try_from(idx * 5)?;
        let mut up = TrackUpsert::from_metadata(m);
        up.analyzed_at = analyzed;
        let _ = db.upsert_track(up)?;
    }
    Ok(())
}

#[test]
fn paginated_multi_column_sort_filters_and_standalone_reader() -> TestResult {
    let db = LibraryDb::open_in_memory()?;
    seed_sortable_tracks(&db)?;

    let page = db.list_tracks(&TrackQuery {
        offset: 0,
        limit: 2,
        sort: vec![
            SortSpec::asc(TrackSortColumn::Genre),
            SortSpec::desc(TrackSortColumn::Bpm),
        ],
        ..TrackQuery::default()
    })?;
    assert_eq!(page.total_count, 4);
    assert_eq!(page.tracks.len(), 2);
    assert_eq!(page.tracks[0].metadata.title, "Beta");
    assert_eq!(page.tracks[1].metadata.title, "Delta");

    let page2 = db.list_tracks(&TrackQuery {
        offset: 2,
        limit: 2,
        sort: vec![
            SortSpec::asc(TrackSortColumn::Genre),
            SortSpec::desc(TrackSortColumn::Bpm),
        ],
        ..TrackQuery::default()
    })?;
    assert_eq!(page2.tracks[0].metadata.title, "Zeta");
    assert_eq!(page2.tracks[1].metadata.title, "Gamma");

    let filtered = db.list_tracks(&TrackQuery {
        genre: Some("house".to_owned()),
        min_rating: Some(3),
        bpm_range_x100: Some((12_500, 13_000)),
        key: Some(MusicalKey::Cm),
        only_unanalyzed: false,
        sort: Vec::new(),
        ..TrackQuery::default()
    })?;
    assert_eq!(filtered.total_count, 1);
    assert_eq!(filtered.tracks[0].metadata.title, "Beta");

    let unanalyzed = db.list_tracks(&TrackQuery {
        only_unanalyzed: true,
        ..TrackQuery::default()
    })?;
    assert_eq!(unanalyzed.total_count, 2);

    for col in [
        TrackSortColumn::Id,
        TrackSortColumn::Title,
        TrackSortColumn::Artist,
        TrackSortColumn::Album,
        TrackSortColumn::Genre,
        TrackSortColumn::Label,
        TrackSortColumn::Bpm,
        TrackSortColumn::Key,
        TrackSortColumn::Duration,
        TrackSortColumn::Rating,
        TrackSortColumn::PlayCount,
        TrackSortColumn::Year,
        TrackSortColumn::DateAdded,
        TrackSortColumn::CreatedAt,
        TrackSortColumn::UpdatedAt,
        TrackSortColumn::FilePath,
    ] {
        let res = db.list_tracks(&TrackQuery {
            sort: vec![SortSpec::asc(col)],
            ..TrackQuery::default()
        })?;
        assert_eq!(res.total_count, 4);
    }

    let reader = db.open_reader()?;
    assert_eq!(reader.count_tracks()?, 4);
    assert_eq!(reader.list_tracks(&TrackQuery::default())?.total_count, 4);
    assert_eq!(reader.search_tracks("Gamma", 0, 10)?.total_count, 1);
    let first_id = page.tracks[0].id;
    assert_eq!(
        reader.get_track_detail(first_id)?.map(|d| d.track.id),
        Some(first_id)
    );
    Ok(())
}
