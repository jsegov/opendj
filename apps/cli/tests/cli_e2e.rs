//! End-to-end integration tests for the `opendj` CLI (`analyze`, `inspect`, `import-xml`, `bench`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use opendj_core::{
    Cue, CueColor, CueSlot, LoopFraction, MemoryCueColor, PVBR_ENTRY_COUNT, PWAV_COLUMNS,
    PWV2_COLUMNS, PWV4_COLUMNS, PWV6_COLUMNS,
};
use opendj_db::LibraryDb;
use opendj_formats::anlz::{AnlzFile, extract_triplet};
use opendj_formats::pdb::{ExportExtPdb, ExportPdb, TrackRow};
use opendj_formats::settings::{DevSetting, MySetting};
use serde_json::Value;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const OPENDJ_BIN: &str = env!("CARGO_BIN_EXE_opendj");

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn run_ffmpeg(args: &[&str]) -> TestResult {
    let output = Command::new("ffmpeg").args(args).output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("ffmpeg failed ({args:?}): {stderr}").into());
    }
    Ok(())
}

fn run_opendj(args: &[&str]) -> Result<Output, Box<dyn std::error::Error>> {
    let output = Command::new(OPENDJ_BIN).args(args).output()?;
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "opendj {args:?} failed with {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status.code()
        )
        .into());
    }
    Ok(output)
}

fn generate_test_audio_folder(
    audio_dir: &Path,
) -> Result<(PathBuf, PathBuf), Box<dyn std::error::Error>> {
    fs::create_dir_all(audio_dir)?;
    let cover_path = audio_dir.join("cover.jpg");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=0xFFA600:s=64x64:d=0.1",
        "-frames:v",
        "1",
        "-q:v",
        "4",
        &cover_path.to_string_lossy(),
    ])?;

    // 128 BPM pulse + Am harmonic content over 4 seconds (generates valid beatgrid, key, waveforms).
    let synth = "aevalsrc=0.45*sin(2*PI*58*mod(t\\,0.46875))*exp(-25*mod(t\\,0.46875))+0.12*sin(2*PI*220*t)+0.10*sin(2*PI*261.63*t)+0.08*sin(2*PI*329.63*t)|0.45*sin(2*PI*58*mod(t\\,0.46875))*exp(-25*mod(t\\,0.46875))+0.12*sin(2*PI*220*t)+0.10*sin(2*PI*261.63*t)+0.08*sin(2*PI*329.63*t):s=44100:d=4";

    let mp3_path = audio_dir.join("01_midnight_city.mp3");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        synth,
        "-i",
        &cover_path.to_string_lossy(),
        "-map",
        "0:a",
        "-map",
        "1:v",
        "-c:a",
        "libmp3lame",
        "-q:a",
        "2",
        "-c:v",
        "copy",
        "-id3v2_version",
        "3",
        "-disposition:v:0",
        "attached_pic",
        "-metadata",
        "title=Midnight Pulse",
        "-metadata",
        "artist=Synthwave Collective",
        "-metadata",
        "album=Night Drive",
        "-metadata",
        "genre=Melodic Techno",
        "-metadata",
        "date=2025",
        &mp3_path.to_string_lossy(),
    ])?;

    let flac_path = audio_dir.join("02_strobe_test.flac");
    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        synth,
        "-sample_fmt",
        "s16",
        "-c:a",
        "flac",
        "-metadata",
        "TITLE=Strobe Signal",
        "-metadata",
        "ARTIST=deadmau5",
        "-metadata",
        "ALBUM=Progressive Vault",
        "-metadata",
        "GENRE=Progressive House",
        "-metadata",
        "DATE=2009",
        &flac_path.to_string_lossy(),
    ])?;

    // Remove raw cover.jpg so only audio files remain in audio_dir (plus test non-audio skip).
    fs::remove_file(&cover_path)?;
    fs::write(audio_dir.join("readme.txt"), b"ignored non-audio file")?;

    Ok((mp3_path, flac_path))
}

#[allow(clippy::too_many_lines)]
#[test]
fn cli_analyze_e2e_db_fts5_anlz_inspect_and_incremental_skip() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let audio_dir = tmp.path().join("music");
    let db_path = tmp.path().join("opendj.db");
    let cache_dir = tmp.path().join("anlz_cache");

    let (mp3_path, flac_path) = generate_test_audio_folder(&audio_dir)?;

    // 1. Cold full analysis via `opendj analyze --json`
    let out1 = run_opendj(&[
        "analyze",
        "--db",
        &db_path.to_string_lossy(),
        "--cache-dir",
        &cache_dir.to_string_lossy(),
        "--workers",
        "2",
        "--json",
        &audio_dir.to_string_lossy(),
    ])?;
    let json1: Value = serde_json::from_slice(&out1.stdout)?;
    assert_eq!(json1["analyzed"].as_u64(), Some(2));
    assert_eq!(json1["failed"].as_u64(), Some(0));
    assert_eq!(json1["skipped_unchanged"].as_u64(), Some(0));
    assert_eq!(json1["ignored_files"].as_u64(), Some(1));
    assert_eq!(json1["scanned_new"].as_u64(), Some(2));

    // 2. Verify SQLite WAL DB rows, artwork, beatgrids, loudness, and FTS5 search
    let db = LibraryDb::open(&db_path)?;
    assert_eq!(db.count_tracks()?, 2);

    let fts_mp3 = db.search_tracks("Midnight", 0, 10)?;
    assert_eq!(fts_mp3.total_count, 1);
    assert_eq!(fts_mp3.tracks[0].metadata.title, "Midnight Pulse");
    assert_eq!(fts_mp3.tracks[0].metadata.artist, "Synthwave Collective");
    assert!(fts_mp3.tracks[0].metadata.audio_hash.is_some());
    assert!(fts_mp3.tracks[0].lufs_x100.is_some());
    assert!(fts_mp3.tracks[0].artwork_id.is_some());

    let fts_flac = db.search_tracks("deadmau5", 0, 10)?;
    assert_eq!(fts_flac.total_count, 1);
    assert_eq!(fts_flac.tracks[0].metadata.title, "Strobe Signal");
    assert!(fts_flac.tracks[0].metadata.audio_hash.is_some());

    let mp3_rec = db
        .get_track_by_path(&mp3_path.to_string_lossy())?
        .ok_or("MP3 track missing from DB")?;
    let flac_rec = db
        .get_track_by_path(&flac_path.to_string_lossy())?
        .ok_or("FLAC track missing from DB")?;

    let mp3_grid = db
        .get_beat_grid(mp3_rec.id)?
        .ok_or("MP3 beatgrid missing from DB")?;
    assert_ne!(mp3_grid.entries.len(), 0);
    let flac_grid = db
        .get_beat_grid(flac_rec.id)?
        .ok_or("FLAC beatgrid missing from DB")?;
    assert_ne!(flac_grid.entries.len(), 0);

    // 3. Parse written ANLZ .DAT/.EXT/.2EX files back cleanly via `opendj-formats`
    for (rec, is_mp3) in [(&mp3_rec, true), (&flac_rec, false)] {
        let anlz_dir = PathBuf::from(rec.anlz_dir.as_deref().ok_or("missing anlz_dir in DB")?);
        let dat_path = anlz_dir.join("ANLZ0000.DAT");
        let ext_path = anlz_dir.join("ANLZ0000.EXT");
        let ex2_path = anlz_dir.join("ANLZ0000.2EX");

        let dat = AnlzFile::parse(&fs::read(&dat_path)?)?;
        let ext = AnlzFile::parse(&fs::read(&ext_path)?)?;
        let ex2 = AnlzFile::parse(&fs::read(&ex2_path)?)?;

        assert_eq!(
            dat.pwav().ok_or("missing PWAV")?.entries.len(),
            PWAV_COLUMNS
        );
        assert_eq!(
            dat.pwv2().ok_or("missing PWV2")?.entries.len(),
            PWV2_COLUMNS
        );
        let pqtz = dat.pqtz().ok_or("missing PQTZ")?;
        let ext_grid = ext.pqt2().ok_or("missing PQT2")?;
        ext_grid.verify_against_pqtz(pqtz)?;

        assert_eq!(
            ext.pwv4().ok_or("missing PWV4")?.entries.len(),
            PWV4_COLUMNS
        );
        assert_eq!(
            ex2.pwv6().ok_or("missing PWV6")?.entries.len(),
            PWV6_COLUMNS
        );
        let pwv3_len = ext.pwv3().ok_or("missing PWV3")?.entries.len();
        let pwv5_len = ext.pwv5().ok_or("missing PWV5")?.entries.len();
        let pwv7_len = ex2.pwv7().ok_or("missing PWV7")?.entries.len();
        assert!(pwv3_len > 0);
        assert_eq!(pwv3_len, pwv5_len);
        assert_eq!(pwv5_len, pwv7_len);

        let pvbr = dat.pvbr().ok_or("missing PVBR")?;
        assert_eq!(pvbr.entries.len(), PVBR_ENTRY_COUNT);
        if is_mp3 {
            assert!(
                pvbr.entries[399] > 0,
                "MP3 PVBR should contain byte offsets"
            );
            assert!(ext.pvb2().is_none());
        } else {
            let flac_seek = ext
                .pvb2()
                .ok_or("FLAC EXT should contain PVB2 seek table")?;
            assert_ne!(flac_seek.seek_points.len(), 0);
        }

        // 4. Verify `opendj inspect` (both JSON and human output) on generated ANLZ files
        let inspect_json_out = run_opendj(&["inspect", "--json", &dat_path.to_string_lossy()])?;
        let inspect_val: Value = serde_json::from_slice(&inspect_json_out.stdout)?;
        assert_eq!(inspect_val["kind"].as_str(), Some("anlz"));
        assert!(inspect_val["section_count"].as_u64().unwrap_or(0) >= 4);

        let inspect_human_out = run_opendj(&["inspect", &ext_path.to_string_lossy()])?;
        let human = String::from_utf8_lossy(&inspect_human_out.stdout);
        assert!(human.contains("Format: ANLZ (PMAI)"));
        assert!(human.contains("PQT2"));
    }

    // 5. Run `opendj analyze` a SECOND time: 100% of unchanged tracks skipped in milliseconds!
    let out2 = run_opendj(&[
        "analyze",
        "--db",
        &db_path.to_string_lossy(),
        "--cache-dir",
        &cache_dir.to_string_lossy(),
        "--json",
        &audio_dir.to_string_lossy(),
    ])?;
    let json2: Value = serde_json::from_slice(&out2.stdout)?;
    assert_eq!(json2["analyzed"].as_u64(), Some(0));
    assert_eq!(json2["failed"].as_u64(), Some(0));
    assert_eq!(json2["skipped_unchanged"].as_u64(), Some(2));
    assert!(
        json2["elapsed_ms"].as_u64().unwrap_or(u64::MAX) < 2_000,
        "incremental skip should complete rapidly"
    );

    Ok(())
}

#[test]
fn cli_import_xml_and_inspect_formats() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let db_path = tmp.path().join("xml_import.db");
    let xml_path = tmp.path().join("rekordbox.xml");

    let xml_content = r#"<?xml version="1.0" encoding="UTF-8"?>
<DJ_PLAYLISTS Version="1.0.0">
  <PRODUCT Name="rekordbox" Version="7.2.14" Company="AlphaTheta"/>
  <COLLECTION Entries="2">
    <TRACK TrackID="101" Name="Solaris" Artist="Orbital Drift" Album="Deep Space" Genre="Techno" Kind="MP3 File" Size="9500000" TotalTime="312" AverageBpm="128.00" Tonality="8A" SampleRate="44100" BitRate="320" Location="file://localhost/Users/dj/Music/solaris.mp3">
      <TEMPO Inizio="0.100" Bpm="128.00" Metro="4/4" Battito="1"/>
      <POSITION_MARK Name="Drop A" Type="0" Start="30.100" Num="0" Red="40" Green="226" Blue="20"/>
      <POSITION_MARK Name="Outro Loop" Type="4" Start="240.000" End="255.000" Num="1" Red="255" Green="128" Blue="0"/>
    </TRACK>
    <TRACK TrackID="102" Name="Horizon" Artist="Analog Pulse" Album="Deep Space" Genre="House" Kind="FLAC File" Size="28000000" TotalTime="280" AverageBpm="124.50" Tonality="10A" SampleRate="44100" BitRate="980" Location="file://localhost/Users/dj/Music/horizon.flac">
      <TEMPO Inizio="0.050" Bpm="124.50" Metro="4/4" Battito="1"/>
      <POSITION_MARK Name="Intro Mem" Type="0" Start="0.050" Num="-1"/>
    </TRACK>
  </COLLECTION>
  <PLAYLISTS>
    <NODE Type="0" Name="ROOT" Count="1">
      <NODE Type="0" Name="Club Sets" Count="1">
        <NODE Name="Peak Hour" Type="1" KeyType="0" Entries="2">
          <TRACK Key="101"/>
          <TRACK Key="102"/>
        </NODE>
      </NODE>
    </NODE>
  </PLAYLISTS>
</DJ_PLAYLISTS>
"#;
    fs::write(&xml_path, xml_content)?;

    // 1. Inspect rekordbox.xml
    let inspect_xml = run_opendj(&["inspect", "--json", &xml_path.to_string_lossy()])?;
    let xml_val: Value = serde_json::from_slice(&inspect_xml.stdout)?;
    assert_eq!(xml_val["kind"].as_str(), Some("rekordbox_xml"));
    assert_eq!(xml_val["tracks"].as_u64(), Some(2));
    assert_eq!(xml_val["total_cues"].as_u64(), Some(3));
    assert_eq!(xml_val["folders"].as_u64(), Some(1));
    assert_eq!(xml_val["playlists"].as_u64(), Some(1));

    // 2. Import XML into SQLite WAL DB
    let import_out = run_opendj(&[
        "import-xml",
        "--db",
        &db_path.to_string_lossy(),
        "--json",
        &xml_path.to_string_lossy(),
    ])?;
    let import_val: Value = serde_json::from_slice(&import_out.stdout)?;
    assert_eq!(import_val["summary"]["tracks_imported"].as_u64(), Some(2));
    assert_eq!(
        import_val["summary"]["beat_grids_imported"].as_u64(),
        Some(2)
    );
    assert_eq!(import_val["summary"]["cues_imported"].as_u64(), Some(3));
    assert_eq!(import_val["summary"]["folders_created"].as_u64(), Some(1));
    assert_eq!(import_val["summary"]["playlists_created"].as_u64(), Some(1));

    let db = LibraryDb::open(&db_path)?;
    assert_eq!(db.count_tracks()?, 2);
    let tree = db.playlist_tree()?;
    assert_eq!(tree.len(), 1);
    assert_eq!(tree[0].playlist.name, "Club Sets");
    assert_eq!(tree[0].children.len(), 1);
    assert_eq!(tree[0].children[0].playlist.name, "Peak Hour");
    assert_eq!(tree[0].children[0].track_count, 2);

    // 3. Inspect export.pdb, exportExt.pdb, DEVSETTING.DAT, MYSETTING.DAT
    let pdb = ExportPdb {
        sequence: 7,
        tracks: vec![TrackRow {
            id: 1,
            tempo: 12_800,
            title: "Solaris".to_owned(),
            filename: "solaris.mp3".to_owned(),
            file_path: "/Contents/Orbital Drift/Deep Space/solaris.mp3".to_owned(),
            ..TrackRow::default()
        }],
        ..ExportPdb::default()
    };
    let pdb_path = tmp.path().join("export.pdb");
    fs::write(&pdb_path, pdb.to_bytes()?)?;
    let pdb_out = run_opendj(&["inspect", "--json", &pdb_path.to_string_lossy()])?;
    let pdb_val: Value = serde_json::from_slice(&pdb_out.stdout)?;
    assert_eq!(pdb_val["kind"].as_str(), Some("export_pdb"));
    assert_eq!(pdb_val["tracks"].as_u64(), Some(1));
    assert_eq!(pdb_val["sequence"].as_u64(), Some(7));

    let ext_pdb_path = tmp.path().join("exportExt.pdb");
    fs::write(&ext_pdb_path, ExportExtPdb::default().to_bytes()?)?;
    let ext_pdb_out = run_opendj(&["inspect", "--json", &ext_pdb_path.to_string_lossy()])?;
    let ext_pdb_val: Value = serde_json::from_slice(&ext_pdb_out.stdout)?;
    assert_eq!(ext_pdb_val["kind"].as_str(), Some("export_ext_pdb"));

    let dev_path = tmp.path().join("DEVSETTING.DAT");
    fs::write(&dev_path, DevSetting::default().to_bytes()?)?;
    let dev_out = run_opendj(&["inspect", "--json", &dev_path.to_string_lossy()])?;
    let dev_val: Value = serde_json::from_slice(&dev_out.stdout)?;
    assert_eq!(dev_val["kind"].as_str(), Some("setting"));
    assert_eq!(dev_val["setting_kind"].as_str(), Some("DEVSETTING.DAT"));
    assert_eq!(dev_val["crc_verified"].as_bool(), Some(true));

    let my_path = tmp.path().join("MYSETTING.DAT");
    fs::write(&my_path, MySetting::default().to_bytes()?)?;
    let my_out = run_opendj(&["inspect", &my_path.to_string_lossy()])?;
    let my_text = String::from_utf8_lossy(&my_out.stdout);
    assert!(my_text.contains("MYSETTING.DAT"));
    assert!(my_text.contains("CRC-16-XMODEM: valid"));

    Ok(())
}

#[test]
fn cli_bench_runs_synthetic_multicore_pipeline() -> TestResult {
    let out = run_opendj(&[
        "bench",
        "--tracks",
        "4",
        "--duration-secs",
        "10",
        "--workers",
        "2",
        "--json",
    ])?;
    let val: Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(val["tracks"].as_u64(), Some(4));
    assert_eq!(val["workers"].as_u64(), Some(2));
    assert!(val["anlz_bytes_written"].as_u64().unwrap_or(0) > 10_000);
    assert!(val["db_batches_committed"].as_u64().unwrap_or(0) >= 1);
    assert!(val["realtime_factor"].as_f64().unwrap_or(0.0) > 1.0);

    // Also verify human-readable output and clean non-zero exit on invalid inspect path.
    let human_out = run_opendj(&[
        "bench",
        "--tracks",
        "2",
        "--duration-secs",
        "5",
        "--workers",
        "1",
    ])?;
    let human = String::from_utf8_lossy(&human_out.stdout);
    assert!(human.contains("OpenDJ Synthetic Benchmark"));
    assert!(human.contains("10k-track est:"));

    let bad = Command::new(OPENDJ_BIN)
        .args(["inspect", "/nonexistent/path/ANLZ0000.DAT"])
        .output()?;
    assert!(!bad.status.success());
    Ok(())
}

#[test]
fn cli_analyze_single_file_and_human_summary() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let wav_path = tmp.path().join("single_track.wav");
    let db_path = tmp.path().join("single.db");
    let cache_dir = tmp.path().join("cache");

    run_ffmpeg(&[
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc=0.45*sin(2*PI*440*t)|0.45*sin(2*PI*440*t):s=44100:d=2",
        "-c:a",
        "pcm_s16le",
        &wav_path.to_string_lossy(),
    ])?;

    let out = run_opendj(&[
        "analyze",
        "--db",
        &db_path.to_string_lossy(),
        "--cache-dir",
        &cache_dir.to_string_lossy(),
        "--mode",
        "dynamic",
        "--quiet",
        &wav_path.to_string_lossy(),
    ])?;
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Analyzed 1 track(s)"));

    let db = LibraryDb::open(&db_path)?;
    assert_eq!(db.count_tracks()?, 1);
    Ok(())
}

#[allow(clippy::too_many_lines)]
#[test]
fn cli_export_e2e_real_analyzed_mp3_flac_cues_artwork_and_incremental_noop() -> TestResult {
    if !ffmpeg_available() {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let audio_dir = tmp.path().join("music");
    let db_path = tmp.path().join("opendj.db");
    let cache_dir = tmp.path().join("anlz_cache");
    let usb_target = tmp.path().join("usb_drive");

    let (mp3_path, flac_path) = generate_test_audio_folder(&audio_dir)?;

    // 1. Analyze real MP3 (with embedded JPEG cover) + FLAC via `opendj analyze`.
    let _ = run_opendj(&[
        "analyze",
        "--db",
        &db_path.to_string_lossy(),
        "--cache-dir",
        &cache_dir.to_string_lossy(),
        "--workers",
        "2",
        "--json",
        &audio_dir.to_string_lossy(),
    ])?;

    // 2. Attach Hot Cue A, Active Loop (`Kind == 4`), and a Playlist in SQLite WAL DB.
    let db = LibraryDb::open(&db_path)?;
    let mp3_rec = db
        .get_track_by_path(&mp3_path.to_string_lossy())?
        .ok_or("MP3 track missing")?;
    let flac_rec = db
        .get_track_by_path(&flac_path.to_string_lossy())?
        .ok_or("FLAC track missing")?;

    db.replace_track_cues(
        mp3_rec.id,
        vec![
            Cue {
                slot: CueSlot::Hot(0),
                is_active_loop: false,
                in_time_ms: 1_000,
                in_time_us: 250,
                out_time_ms: None,
                out_time_us: 0,
                color: CueColor::from_hot_cue(22, 0x28, 0xE2, 0x14).ok(),
                comment: "CLI Hot A".to_owned(),
                loop_fraction: None,
                in_seek_info: None,
                out_seek_info: None,
                mpeg_info: None,
            },
            Cue {
                slot: CueSlot::Memory,
                is_active_loop: true,
                in_time_ms: 2_000,
                in_time_us: 0,
                out_time_ms: Some(3_500),
                out_time_us: 0,
                color: Some(CueColor::from_memory(MemoryCueColor::Red)),
                comment: "CLI Active Loop".to_owned(),
                loop_fraction: Some(LoopFraction::FOUR),
                in_seek_info: None,
                out_seek_info: None,
                mpeg_info: None,
            },
        ],
    )?;

    let pl_id = db.create_playlist(None, "Club Ready", false, Some(0))?;
    db.add_tracks_to_playlist(pl_id, vec![mp3_rec.id, flac_rec.id])?;

    // 3. Cold export via `opendj export --json`.
    let export_out1 = run_opendj(&[
        "export",
        "--db",
        &db_path.to_string_lossy(),
        "--cache-dir",
        &cache_dir.to_string_lossy(),
        "--target",
        &usb_target.to_string_lossy(),
        "--playlist",
        "Club Ready",
        "--split-large-playlists",
        "--json",
    ])?;
    let report1: Value = serde_json::from_slice(&export_out1.stdout)?;
    assert_eq!(report1["total_tracks"].as_u64(), Some(2));
    assert_eq!(report1["exported_playlists"].as_u64(), Some(1));
    assert_eq!(report1["audio_copied"].as_u64(), Some(2));
    assert_eq!(report1["anlz_written"].as_u64(), Some(2));
    assert_eq!(report1["artwork_written"].as_u64(), Some(1));
    assert_eq!(report1["databases_written"].as_bool(), Some(true));

    // 4. Inspect exported `export.pdb` via `opendj inspect` and verify cues on exported USB ANLZ.
    let pdb_path = usb_target.join("PIONEER/rekordbox/export.pdb");
    let inspect_pdb = run_opendj(&["inspect", "--json", &pdb_path.to_string_lossy()])?;
    let pdb_json: Value = serde_json::from_slice(&inspect_pdb.stdout)?;
    assert_eq!(pdb_json["kind"].as_str(), Some("export_pdb"));
    assert_eq!(pdb_json["tracks"].as_u64(), Some(2));
    assert_eq!(pdb_json["artwork"].as_u64(), Some(1));

    let pdb = ExportPdb::from_bytes(&fs::read(&pdb_path)?)?;
    let mp3_pdb_row = pdb
        .tracks
        .iter()
        .find(|t| t.title == "Midnight Pulse")
        .ok_or("Midnight Pulse missing from export.pdb")?;
    let usb_dat = AnlzFile::parse(&fs::read(
        usb_target.join(mp3_pdb_row.analyze_path.trim_start_matches('/')),
    )?)?;
    let usb_ext = AnlzFile::parse(&fs::read(
        usb_target
            .join(mp3_pdb_row.analyze_path.trim_start_matches('/'))
            .with_extension("EXT"),
    )?)?;
    let merged = extract_triplet(&usb_dat, Some(&usb_ext), None)?.cues;
    assert_eq!(merged.len(), 2);
    assert!(merged.iter().any(|c| c.comment == "CLI Hot A"));
    assert!(
        merged
            .iter()
            .any(|c| c.is_active_loop && c.comment == "CLI Active Loop")
    );

    // 5. Incremental 2nd export (human output) -> 0 files rewritten!
    let export_out2 = run_opendj(&[
        "export",
        "--db",
        &db_path.to_string_lossy(),
        "--cache-dir",
        &cache_dir.to_string_lossy(),
        "--target",
        &usb_target.to_string_lossy(),
        "--playlist",
        "Club Ready",
        "--quiet",
    ])?;
    let human = String::from_utf8_lossy(&export_out2.stdout);
    assert!(human.contains("0 audio copied, 0 ANLZ written, 0 artwork pairs written"));
    assert!(human.contains("2 unchanged"));

    Ok(())
}
