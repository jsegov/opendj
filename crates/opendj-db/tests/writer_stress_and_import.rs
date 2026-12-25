//! Stress and integration tests for batched 1,000-track persistence, concurrent WAL reads,
//! `rekordbox.xml` single-transaction import, and O(1) incremental folder scanning.

#![allow(unused_crate_dependencies)]

use std::error::Error;
use std::fs;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use opendj_core::{
    AudioHash, BeatAnalysisMode, BeatEntry, BeatGrid, CueSlot, MusicalKey, TrackFileFormat,
    TrackId, TrackMetadata,
};
use opendj_db::{
    DbConfig, DbError, LibraryDb, TrackAnalysisUpdate, TrackQuery, TrackSelector, TrackUpsert,
    WriterConfig, detect_audio_format, import_rekordbox_xml, import_rekordbox_xml_str,
    scan_audio_folder,
};
use tempfile::tempdir;

type TestResult = std::result::Result<(), Box<dyn Error>>;

const SAMPLE_REKORDBOX_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<DJ_PLAYLISTS Version="1.0.0">
  <PRODUCT Name="rekordbox" Version="7.2.14" Company="AlphaTheta"/>
  <COLLECTION Entries="3">
    <TRACK TrackID="101" Name="Cuerpo &amp; Soul" Artist="Kuff &amp; J.V.O" Composer="J.V.O"
           Album="Summer EP" AlbumArtist="Various" Genre="Tech House" Kind="AIFF File"
           Size="53272480" TotalTime="12" DiscNumber="1" TrackNumber="2" Year="2024"
           AverageBpm="130.00" DateAdded="2024-05-01" BitRate="1411" SampleRate="44100"
           Comments="Peak hour weapon" PlayCount="12" Rating="255"
           Location="file://localhost/Users/dj/Music/Caf%C3%A9%20Mix%20130.aiff"
           Remixer="Club Dub" Tonality="5A" Label="Defected" ISRC="USRC17607839">
      <TEMPO Inizio="0.077029" Bpm="130.00" Metro="4/4" Battito="1"/>
      <POSITION_MARK Name="Intro Mem" Type="0" Start="0.077029" Num="-1" Red="255" Green="18" Blue="123"/>
      <POSITION_MARK Name="Hot A" Type="0" Start="3.000500" Num="0" Red="40" Green="226" Blue="20"/>
      <POSITION_MARK Name="Hot D Loop" Type="4" Start="5.000000" End="8.692307" Num="3" Red="255" Green="166" Blue="0"/>
      <POSITION_MARK Name="Hot H" Type="0" Start="10.500000" Num="7" Red="170" Green="40" Blue="255"/>
      <POSITION_MARK Name="Hot P" Type="0" Start="11.000000" Num="15" Red="0" Green="90" Blue="255"/>
      <POSITION_MARK Name="Load" Type="3" Start="0.077029" Num="-1"/>
    </TRACK>
    <TRACK TrackID="102" Name="Dynamic Groove" Artist="Artist B" Kind="FLAC File"
           Size="30000000" TotalTime="10" AverageBpm="124.00" SampleRate="48000"
           Rating="153" Location="file://localhost/C:/Music/Track%20B.flac" Tonality="G#m">
      <TEMPO Inizio="0.000" Bpm="120.00" Metro="4/4" Battito="1"/>
      <TEMPO Inizio="4.000" Bpm="128.00" Metro="4/4" Battito="1"/>
    </TRACK>
    <TRACK TrackID="103" Name="No Location Track" Artist="Ghost Producer" Kind="MP3 File"
           Size="8000000" TotalTime="180" AverageBpm="126.00" SampleRate="44100"/>
  </COLLECTION>
  <PLAYLISTS>
    <NODE Type="0" Name="ROOT" Count="2">
      <NODE Type="0" Name="Club Sets" Count="1">
        <NODE Name="Warmup" Type="1" KeyType="0" Entries="3">
          <TRACK Key="101"/>
          <TRACK Key="102"/>
          <TRACK Key="99999"/>
        </NODE>
      </NODE>
      <NODE Name="By Location" Type="1" KeyType="1" Entries="1">
        <TRACK Key="file://localhost/Users/dj/Music/Caf%C3%A9%20Mix%20130.aiff"/>
      </NODE>
    </NODE>
  </PLAYLISTS>
</DJ_PLAYLISTS>
"#;

fn make_batch_track(i: usize) -> TrackUpsert {
    let bpm = u16::try_from(12_000 + (i % 20) * 100).unwrap_or(12_800);
    let key_idx = u8::try_from(i % 24).unwrap_or(0);
    let rating = u8::try_from(i % 6).unwrap_or(0);
    let genre = if i.is_multiple_of(2) {
        "TechHouse"
    } else {
        "MelodicTechno"
    };

    let metadata = TrackMetadata {
        id: TrackId::new(),
        numeric_id: Some(i as u64 + 1),
        audio_hash: None,
        file_path: format!("/library/batch/artist_{:03}/track_{i:04}.flac", i % 50),
        file_format: TrackFileFormat::Flac,
        file_size_bytes: 25_000_000 + (i as u64) * 1024,
        title: format!("Batch Track {i:04}"),
        artist: format!("BatchArtist{:03}", i % 50),
        album: Some(format!("Session Vol {}", i % 10)),
        album_artist: None,
        remixer: None,
        composer: None,
        genre: Some(genre.to_owned()),
        label: Some(format!("Label{:02}", i % 12)),
        comment: Some(format!("Energy level {}", i % 5)),
        isrc: None,
        track_number: u16::try_from((i % 20) + 1).ok(),
        disc_number: Some(1),
        year: Some(2025),
        duration_ms: 300_000,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: Some(1411),
        bpm_x100: Some(bpm),
        key: MusicalKey::from_index(key_idx).ok(),
        rating,
        color_id: None,
        play_count: 0,
        date_added: Some("2026-03-01".to_owned()),
        artwork_id: None,
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: None,
    };

    let mut upsert = TrackUpsert::from_metadata(metadata);
    upsert.mtime_ns = 1_700_000_000_000_000_000 + i64::try_from(i).unwrap_or(0);
    upsert
}

#[test]
fn batched_writer_ingests_1000_tracks_under_250ms_with_concurrent_readers() -> TestResult {
    let dir = tempdir()?;
    let db_path = dir.path().join("stress_1k.db");
    let config = DbConfig {
        writer: WriterConfig {
            channel_capacity: 2_048,
            batch_size: 100,
            flush_interval: Duration::from_millis(15),
        },
        max_idle_readers: 8,
    };
    let db = Arc::new(LibraryDb::open_with_config(&db_path, config)?);
    let writer = db.writer();
    assert_eq!(writer.config().batch_size, 100);

    // Pre-build 1,000 tracks before starting the wall-clock ingestion timer
    let tracks: Vec<TrackUpsert> = (0..1_000).map(make_batch_track).collect();

    // Spawn concurrent WAL reader threads querying while the writer ingests batches
    let reader_db = Arc::clone(&db);
    let reader_handle = thread::spawn(move || -> std::result::Result<u64, String> {
        let mut max_seen = 0_u64;
        for _ in 0..20 {
            let count = reader_db.count_tracks().map_err(|e| e.to_string())?;
            max_seen = max_seen.max(count);
            let _ = reader_db
                .search_tracks("TechHouse", 0, 10)
                .map_err(|e| e.to_string())?;
        }
        Ok(max_seen)
    });

    let started = Instant::now();
    writer.upsert_tracks(tracks)?;
    db.flush()?;
    let elapsed = started.elapsed();

    let reader_res = reader_handle
        .join()
        .map_err(|_| "concurrent reader thread panicked")?;
    let _max_seen = reader_res.map_err(|e| format!("concurrent reader error: {e}"))?;

    let metrics = db.writer_metrics();
    eprintln!(
        "[opendj-db] 1,000-track batched WAL ingest: {:.2} ms ({} batches, {} ops)",
        elapsed.as_secs_f64() * 1_000.0,
        metrics.batches_committed,
        metrics.batched_ops_committed
    );

    let budget = if std::env::var_os("LLVM_PROFILE_FILE").is_some() {
        Duration::from_millis(1_500)
    } else if cfg!(debug_assertions) {
        Duration::from_millis(500)
    } else {
        Duration::from_millis(250)
    };
    assert!(
        elapsed < budget,
        "1,000-track batched WAL ingest took {elapsed:?} (budget: <{budget:?})"
    );

    assert_eq!(db.count_tracks()?, 1_000);

    // Verify true batch coalescing (100/batch -> ~10 transactions, nowhere near 1,000)
    assert_eq!(metrics.batched_ops_committed, 1_000);
    assert!(
        metrics.batches_committed <= 25,
        "expected <=25 coalesced batches for 1,000 tracks, got {}",
        metrics.batches_committed
    );

    // Verify exact FTS5 counts & integrity after 1,000 batched inserts
    assert_eq!(db.search_tracks("TechHouse", 0, 10)?.total_count, 500);
    assert_eq!(db.search_tracks("MelodicTechno", 0, 10)?.total_count, 500);
    assert_eq!(db.search_tracks("BatchArtist042", 0, 10)?.total_count, 20);
    assert_eq!(db.search_tracks("Batch Track 0999", 0, 10)?.total_count, 1);

    db.with_reader(|conn| {
        conn.execute(
            "INSERT INTO tracks_fts(tracks_fts) VALUES('integrity-check')",
            [],
        )?;
        Ok(())
    })?;
    Ok(())
}

#[test]
fn batched_analysis_updates_apply_beatgrids_and_surface_deferred_errors() -> TestResult {
    let db = LibraryDb::open_in_memory()?;
    let writer = db.writer();

    let tracks: Vec<TrackUpsert> = (0..60).map(make_batch_track).collect();
    let uuids: Vec<TrackId> = tracks.iter().map(|t| t.metadata.id).collect();
    let paths: Vec<String> = tracks
        .iter()
        .map(|t| t.metadata.file_path.clone())
        .collect();
    writer.upsert_tracks(tracks)?;
    writer.flush()?;

    let first_id = db
        .get_track_by_path(&paths[0])?
        .ok_or("missing track 0")?
        .id;

    // Mix Id, Uuid, and FilePath selectors in one batched analysis pass
    for i in 0..60 {
        let target = match i % 3 {
            0 if i == 0 => TrackSelector::Id(first_id),
            1 => TrackSelector::Uuid(uuids[i]),
            _ => TrackSelector::FilePath(paths[i].clone()),
        };
        let grid = BeatGrid::new(
            BeatAnalysisMode::Normal,
            vec![
                BeatEntry::new(1, 12_800, 100, 250)?,
                BeatEntry::new(2, 12_800, 568, 750)?,
            ],
        )?;
        writer.update_analysis(TrackAnalysisUpdate {
            target,
            audio_hash: Some(AudioHash::new(0xabcd_0000 + i as u64)),
            duration_ms: Some(301_000),
            sample_rate_hz: Some(44_100),
            channels: Some(2),
            bitrate_kbps: Some(1411),
            bpm_x100: Some(12_800),
            key: Some(MusicalKey::Am),
            lufs_x100: Some(-820),
            true_peak_x100: Some(-25),
            auto_gain_x100: Some(90),
            anlz_dir: Some(format!("shard/{i:04}")),
            anlz_version: Some(2),
            analyzed_at: Some(1_750_000_000),
            beat_grid: Some(grid),
            mir_features: None,
            phrases: None,
        })?;
    }
    writer.flush()?;

    let unanalyzed = db.list_tracks(&TrackQuery {
        only_unanalyzed: true,
        ..TrackQuery::default()
    })?;
    assert_eq!(unanalyzed.total_count, 0);

    let detail = db
        .get_track_detail(first_id)?
        .ok_or("missing analyzed track detail")?;
    assert_eq!(
        detail.track.metadata.audio_hash,
        Some(AudioHash::new(0xabcd_0000))
    );
    assert_eq!(detail.track.lufs_x100, Some(-820));
    assert_eq!(detail.track.anlz_dir.as_deref(), Some("shard/0000"));
    assert_eq!(detail.track.anlz_version, Some(2));
    assert_eq!(detail.beat_grid.as_ref().map(BeatGrid::len), Some(2));

    // Enqueueing an update for a non-existent track surfaces cleanly on flush()
    writer.update_analysis(TrackAnalysisUpdate {
        target: TrackSelector::Id(999_999),
        audio_hash: None,
        duration_ms: None,
        sample_rate_hz: None,
        channels: None,
        bitrate_kbps: None,
        bpm_x100: None,
        key: None,
        lufs_x100: None,
        true_peak_x100: None,
        auto_gain_x100: None,
        anlz_dir: None,
        anlz_version: None,
        analyzed_at: None,
        beat_grid: None,
        mir_features: None,
        phrases: None,
    })?;
    let err = writer
        .flush()
        .err()
        .ok_or("expected deferred batch error")?;
    assert!(matches!(err, DbError::BatchCommitFailed(_)));

    // Writer remains healthy after recovering from a failed batch
    writer.flush()?;
    Ok(())
}

#[test]
fn rekordbox_xml_import_bytes_and_file_populates_tracks_grids_cues_and_playlists() -> TestResult {
    let dir = tempdir()?;
    let db = LibraryDb::open(dir.path().join("xml_import.db"))?;

    let summary = import_rekordbox_xml(&db, SAMPLE_REKORDBOX_XML.as_bytes())?;
    assert_eq!(summary.tracks_imported, 3);
    assert_eq!(summary.tracks_updated, 0);
    assert_eq!(summary.beat_grids_imported, 2);
    assert_eq!(summary.cues_imported, 5); // Mem, Hot A, Hot D Loop, Hot H, Hot P (Load skipped)
    assert_eq!(summary.folders_created, 1); // Club Sets (ROOT wrapper skipped)
    assert_eq!(summary.playlists_created, 2); // Warmup, By Location
    assert_eq!(summary.playlist_entries_linked, 3); // 101, 102 in Warmup + 101 in By Location
    assert_eq!(summary.skipped_playlist_refs, 1); // 99999 missing

    // Verify Track 101 full detail
    let t1 = db
        .get_track_by_path("/Users/dj/Music/Café Mix 130.aiff")?
        .ok_or("missing imported track 101")?;
    assert_eq!(t1.metadata.title, "Cuerpo & Soul");
    assert_eq!(t1.metadata.artist, "Kuff & J.V.O");
    assert_eq!(t1.metadata.file_format, TrackFileFormat::Aiff);
    assert_eq!(t1.metadata.bpm_x100, Some(13_000));
    assert_eq!(t1.metadata.key, Some(MusicalKey::Cm));
    assert_eq!(t1.metadata.rating, 5);
    assert_eq!(t1.metadata.isrc.as_deref(), Some("USRC17607839"));

    let d1 = db
        .get_track_detail(t1.id)?
        .ok_or("missing track 101 detail")?;
    let g1 = d1.beat_grid.as_ref().ok_or("missing track 101 beatgrid")?;
    assert_eq!(g1.mode, BeatAnalysisMode::Normal);
    assert_eq!(g1.entries[0].time_ms, 77);
    assert_eq!(g1.entries[0].time_us, 29);
    assert_eq!(db.get_beat_grid_checksum(t1.id)?, Some(g1.pqtz_checksum()));

    assert_eq!(d1.cues.len(), 5);
    assert_eq!(d1.cues[0].cue.slot, CueSlot::Memory);
    assert_eq!(d1.cues[0].cue.comment, "Intro Mem");
    assert_eq!(d1.cues[0].cue.color.map(|c| c.color_id), Some(1));
    assert_eq!(d1.cues[1].cue.slot, CueSlot::Hot(0));
    assert_eq!(d1.cues[2].cue.slot, CueSlot::Hot(3));
    assert!(d1.cues[2].cue.is_loop());
    assert_eq!(d1.cues[3].cue.slot, CueSlot::Hot(7));
    assert_eq!(d1.cues[4].cue.slot, CueSlot::Hot(15)); // Hot Cue P

    // Verify Track 102 Dynamic beatgrid
    let t2 = db
        .get_track_by_path("C:/Music/Track B.flac")?
        .ok_or("missing imported track 102")?;
    let g2 = db.get_beat_grid(t2.id)?.ok_or("missing track 102 grid")?;
    assert_eq!(g2.mode, BeatAnalysisMode::Dynamic);

    // Verify FTS5 search works immediately on imported XML tracks
    assert_eq!(db.search_tracks("Defected", 0, 10)?.tracks[0].id, t1.id);
    assert_eq!(db.search_tracks("Ghost Producer", 0, 10)?.total_count, 1);

    // Verify nested playlist tree
    let tree = db.playlist_tree()?;
    assert_eq!(tree.len(), 2);
    assert!(tree[0].playlist.is_folder);
    assert_eq!(tree[0].playlist.name, "Club Sets");
    assert_eq!(tree[0].track_count, 2);
    assert_eq!(tree[0].children[0].playlist.name, "Warmup");
    let warmup_tracks = db.playlist_tracks(tree[0].children[0].playlist.id)?;
    assert_eq!(
        warmup_tracks.iter().map(|e| e.track.id).collect::<Vec<_>>(),
        vec![t1.id, t2.id]
    );
    assert_eq!(tree[1].playlist.name, "By Location");
    assert_eq!(tree[1].track_count, 1);

    // Re-import from a file PathBuf via LibraryDb facade -> tracks update cleanly in place
    let xml_path = dir.path().join("rekordbox.xml");
    fs::write(&xml_path, SAMPLE_REKORDBOX_XML)?;
    let reimport = db.import_rekordbox_xml(&xml_path)?;
    assert_eq!(reimport.tracks_imported, 0);
    assert_eq!(reimport.tracks_updated, 3);
    assert_eq!(db.count_tracks()?, 3);

    // Vec<u8> input + playlist referencing pre-existing track by numeric TrackID fallback
    let playlist_only_xml = br#"<?xml version="1.0" encoding="UTF-8"?>
<DJ_PLAYLISTS Version="1.0.0">
  <COLLECTION Entries="0"/>
  <PLAYLISTS>
    <NODE Type="0" Name="ROOT" Count="1">
      <NODE Name="Existing Track Ref" Type="1" KeyType="0" Entries="1">
        <TRACK Key="101"/>
      </NODE>
    </NODE>
  </PLAYLISTS>
</DJ_PLAYLISTS>
"#
    .to_vec();
    let link_summary = import_rekordbox_xml(&db, &playlist_only_xml)?;
    assert_eq!(link_summary.playlists_created, 1);
    assert_eq!(link_summary.playlist_entries_linked, 1);
    assert_eq!(link_summary.skipped_playlist_refs, 0);

    // Convenience str wrapper also works cleanly
    let db2 = LibraryDb::open_in_memory()?;
    let summary2 = import_rekordbox_xml_str(&db2, SAMPLE_REKORDBOX_XML)?;
    assert_eq!(summary2.tracks_imported, 3);
    Ok(())
}

#[test]
fn writer_interval_auto_flush_and_drop_durability() -> TestResult {
    let dir = tempdir()?;
    let db_path = dir.path().join("auto_flush.db");
    let config = DbConfig {
        writer: WriterConfig {
            channel_capacity: 64,
            batch_size: 50,
            flush_interval: Duration::from_millis(10),
        },
        max_idle_readers: 4,
    };

    {
        let db = LibraryDb::open_with_config(&db_path, config)?;
        let writer = db.writer();
        writer.upsert_track(make_batch_track(0))?;
        // Wait briefly for flush_interval to commit the partial batch automatically
        thread::sleep(Duration::from_millis(40));
        assert_eq!(db.count_tracks()?, 1);

        // Enqueue another track and drop LibraryDb WITHOUT calling flush() -> Drop must drain!
        writer.upsert_track(make_batch_track(1))?;
    }

    let reopened = LibraryDb::open(&db_path)?;
    assert_eq!(reopened.count_tracks()?, 2);
    let reader = reopened.open_reader()?;
    let raw_count: i64 = reader
        .connection()
        .query_row("SELECT COUNT(*) FROM tracks", [], |r| r.get(0))?;
    assert_eq!(raw_count, 2);
    Ok(())
}

fn persist_scanned_files(db: &LibraryDb, files: &[opendj_db::ScannedFile]) -> TestResult {
    let writer = db.writer();
    for scanned in files {
        let mut up = TrackUpsert::from_metadata(TrackMetadata {
            id: TrackId::new(),
            numeric_id: None,
            audio_hash: None,
            file_path: scanned.file_path.clone(),
            file_format: scanned.format,
            file_size_bytes: scanned.file_size,
            title: scanned.file_path.clone(),
            artist: "Scanner".to_owned(),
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
            duration_ms: 0,
            sample_rate_hz: 44_100,
            channels: 2,
            bitrate_kbps: None,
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
        });
        up.mtime_ns = scanned.mtime_ns;
        writer.upsert_track(up)?;
    }
    writer.flush()?;
    Ok(())
}

#[test]
fn incremental_folder_scan_detects_new_unchanged_modified_and_all_supported_formats() -> TestResult
{
    let dir = tempdir()?;
    let music_root = dir.path().join("music");
    let sub_a = music_root.join("house");
    let sub_b = music_root.join("techno").join("nested");
    fs::create_dir_all(&sub_a)?;
    fs::create_dir_all(&sub_b)?;

    // All 8 supported audio extensions (mixed casing)
    let audio_files = [
        sub_a.join("01.mp3"),
        sub_a.join("02.FLAC"),
        sub_a.join("03.wav"),
        sub_a.join("04.aif"),
        sub_b.join("05.AIFF"),
        sub_b.join("06.m4a"),
        sub_b.join("07.ogg"),
        sub_b.join("08.opus"),
    ];
    for (idx, path) in audio_files.iter().enumerate() {
        fs::write(path, format!("audio-payload-{idx}"))?;
    }

    // Unsupported files + macOS AppleDouble sidecar must be ignored
    fs::write(music_root.join("notes.txt"), "readme")?;
    fs::write(sub_a.join("cover.jpg"), [0xff_u8, 0xd8])?;
    fs::write(sub_b.join("video.mp4"), "not-audio")?;
    fs::write(sub_a.join("._01.mp3"), "appledouble")?;

    assert_eq!(
        detect_audio_format(&audio_files[7]),
        Some(TrackFileFormat::Ogg)
    );
    assert_eq!(detect_audio_format(&sub_b.join("video.mp4")), None);

    let db = LibraryDb::open_in_memory()?;

    // Pass 1: all 8 files are new
    let scan1 = scan_audio_folder(&db, &music_root)?;
    assert_eq!(scan1.new_files.len(), 8);
    assert_eq!(scan1.modified_files.len(), 0);
    assert_eq!(scan1.unchanged_count, 0);
    assert_eq!(scan1.ignored_count, 4);

    persist_scanned_files(&db, &scan1.new_files)?;

    // Pass 2: exact same directory -> 0 new, 0 modified, 8 unchanged
    let scan2 = db.scan_audio_folder(&music_root)?;
    assert_eq!(scan2.new_files.len(), 0);
    assert_eq!(scan2.modified_files.len(), 0);
    assert_eq!(scan2.unchanged_count, 8);
    assert_eq!(scan2.ignored_count, 4);

    // Modify 2 existing files (size changed) and add 1 brand-new file
    fs::write(&audio_files[0], "audio-payload-0-updated-longer-bytes")?;
    fs::write(&audio_files[4], "audio-payload-4-modified-content")?;
    let brand_new = sub_b.join("09_new.flac");
    fs::write(&brand_new, "brand-new-flac")?;

    // Pass 3: O(1) diff detects exactly 1 new, 2 modified, 6 unchanged
    let scan3 = scan_audio_folder(&db, &music_root)?;
    assert_eq!(scan3.new_files.len(), 1);
    assert_eq!(scan3.new_files[0].path, brand_new);
    assert_eq!(scan3.modified_files.len(), 2);
    assert_eq!(scan3.unchanged_count, 6);

    // Scanning a regular file path returns InvalidArgument
    assert!(matches!(
        scan_audio_folder(&db, &audio_files[0]),
        Err(DbError::InvalidArgument(_))
    ));

    // Symlink handling: symlink to file is scanned, symlink loop to dir does not recurse infinitely
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let link_file = sub_a.join("linked_copy.mp3");
        symlink(&audio_files[0], &link_file)?;
        symlink(&music_root, sub_b.join("loop_dir"))?;
        let scan4 = scan_audio_folder(&db, &music_root)?;
        assert_eq!(scan4.new_files.len(), 2); // brand_new + linked_copy.mp3
    }
    Ok(())
}
