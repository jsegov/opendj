//! End-to-end integration tests for `opendj-desktop` backend services:
//! - Library FTS5 search, multi-column sorting, playlists, and `rekordbox.xml` import
//! - Raw binary `ODJW` waveform frame encoding/decoding from real analyzed ANLZ files
//! - Headless dual-deck audio engine transport, pitch, Key Lock, sync, hot cues, beat loops,
//!   quantize, 3-band EQ, mixer faders/crossfader, and 152-byte binary telemetry
//! - Cue & beatgrid editing persisted to `opendj.db` and hot-swapped live into playing decks
//! - USB Sync Manager volume inspection, manifest diff preview (+ >1,000-track split warning),
//!   full export, and 0-byte incremental re-sync
//! - Path traversal security rejection and `tauri-specta` `bindings.ts` determinism

use std::error::Error;
use std::f32::consts::TAU;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};

use opendj_analyzer::{AnalysisConfig, analyze_decoder, write_anlz_cache};
use opendj_audio::{
    DeckId, ODJT_VERSION, TELEMETRY_BINARY_FRAME_BYTES, TELEMETRY_BINARY_FRAME_V2_BYTES,
    TELEMETRY_V1_FRAME_BYTES,
};
use opendj_core::{
    BeatAnalysisMode, BeatEntry, BeatGrid, MusicalKey, TrackFileFormat, TrackId, TrackMetadata,
    VocalPresence,
};
use opendj_db::{ArtworkInput, LibraryDb, TrackUpsert, f32_to_x100};
use opendj_decode::{MemoryPcmDecoder, decode_all_from_decoder};
use opendj_desktop::binary::{
    ODJW_FLAG_PWAV, ODJW_FLAG_PWV3, ODJW_FLAG_PWV4, ODJW_FLAG_PWV5, ODJW_FLAG_PWV6, ODJW_FLAG_PWV7,
    ODJW_HEADER_BYTES, ODJW_VERSION, decode_odjw_frame,
};
use opendj_desktop::bindings::export_typescript_bindings;
use opendj_desktop::commands::audio::{
    deck_beat_jump_service, deck_cue_service, deck_delete_hot_cue_service, deck_exit_loop_service,
    deck_play_pause_service, deck_seek_service, deck_set_beat_loop_service,
    deck_set_hot_cue_service, deck_set_key_lock_service, deck_set_pitch_service,
    deck_set_quantize_service, deck_sync_phase_service, deck_sync_service,
    deck_trigger_hot_cue_service, get_telemetry_snapshot_service, load_deck_service,
    mixer_set_crossfader_service, mixer_set_eq_service, mixer_set_fader_service,
    mixer_set_filter_service, mixer_set_master_service,
};
use opendj_desktop::commands::audition::{
    abort_automation_service, compute_transition_preview_service, confirm_bake_cues_service,
    exit_audition_blend_service, play_audition_blend_service, preview_bake_cues_service,
    rewind_audition_blend_service, stage_audition_blend_service, undo_last_automation_service,
    update_audition_recipe_service,
};
use opendj_desktop::commands::cues::{
    delete_cue_service, update_beat_grid_service, upsert_cue_service,
};
use opendj_desktop::commands::export::{
    inspect_volume_dir, parse_macos_diskutil_is_external_drive, preview_usb_export_service,
    run_usb_export_service,
};
use opendj_desktop::commands::library::{
    add_tracks_to_playlist_service, create_playlist_service, delete_playlist_service,
    get_playlist_tracks_service, get_track_detail_service, import_folder_service,
    import_paths_service, import_rekordbox_xml_service, list_playlists_service,
    list_tracks_service, remove_track_from_playlist_service,
};
use opendj_desktop::commands::mir::{get_track_mir_service, set_track_bar_one_service};
use opendj_desktop::commands::waveforms::get_track_waveforms_bytes;
use opendj_desktop::dto::{
    AnalysisProgressEvent, AuditionStateEvent, AuditionStatusDto, BakeCuesRequestDto,
    BakeCuesTargetDto, BakeItemDecisionDto, BakeItemStatusDto, BakeResolutionDto,
    BeatAnalysisModeDto, BeatGridEditOp, ConfirmBakeCuesRequestDto, CueCapCategoryDto, CueColorDto,
    CueInputDto, CueSlotDto, CurveVisualStateDto, DeckAutomationParamDto, DeckIdDto,
    ExportPhaseDto, ExportRequestDto, ExportWarningDto, FlashProfileDto, FunctionalRoleDto,
    HardwareTargetProfileDto, HarmonicRelationDto, LintCodeDto, LintSeverityDto, LoopFractionDto,
    OverrideSourceDto, PhraseLabelDto, PlaylistLimitPolicyDto, ProposedCueKindDto,
    QuantizeResolutionDto, RampCurveDto, ReconcilePolicyDto, SortDirectionDto, SortSpecDto,
    StageAuditionRequestDto, TrackBakeResolutionDto, TrackFileFormatDto, TrackQueryDto,
    TrackSortColumnDto, TransitionArchetypeDto, TransitionModeDto, TransitionPreviewRequestDto,
    TransitionRecipeDto, VocalClassDto, VocalSourceDto,
};
use opendj_desktop::logging::{
    LOG_BACKUP_FILE_NAME, LOG_FILE_NAME, TeeMakeWriter, prepare_log_file,
};
use opendj_desktop::state::{
    AppState, collect_audition_events_for_tick, validate_existing_path, validate_export_target_path,
};
use opendj_export::{ARTWORK_CACHE_MAX_DIM, prepare_artwork};
use tempfile::tempdir;
use tracing_subscriber::fmt::MakeWriter;

type TestResult = std::result::Result<(), Box<dyn Error>>;

fn synthetic_sine_pcm(
    sample_rate_hz: u32,
    duration_secs: f32,
    freq_hz: f32,
) -> Result<opendj_decode::DecodedTrackPcm, Box<dyn Error>> {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let frames = ((sample_rate_hz as f32) * duration_secs) as usize;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for i in 0..frames {
        #[allow(clippy::cast_precision_loss)]
        let t = (i as f32) / (sample_rate_hz as f32);
        let beat_env = if (t * 2.0).fract() < 0.15 { 0.9 } else { 0.25 };
        let s = (TAU * freq_hz * t).sin() * beat_env;
        left.push(s);
        right.push(s * 0.9);
    }
    let mut decoder = MemoryPcmDecoder::new(sample_rate_hz, left, right)?;
    Ok(decode_all_from_decoder(&mut decoder)?)
}

fn make_regular_grid(bpm_x100: u16, beats: usize) -> Result<BeatGrid, Box<dyn Error>> {
    let step_us = (60_000_000.0 / (f64::from(bpm_x100) / 100.0)).round();
    let mut entries = Vec::with_capacity(beats);
    for i in 0..beats {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let ts_us = ((i as f64) * step_us) as u64;
        let beat_num = u16::try_from((i % 4) + 1)?;
        entries.push(BeatEntry::from_timestamp_us(beat_num, bpm_x100, ts_us)?);
    }
    Ok(BeatGrid::new(BeatAnalysisMode::Normal, entries)?)
}

fn make_track_metadata(
    file_path: &Path,
    title: &str,
    artist: &str,
    bpm_x100: u16,
    duration_ms: u32,
) -> TrackMetadata {
    TrackMetadata {
        id: TrackId::new(),
        numeric_id: None,
        audio_hash: None,
        file_path: file_path.display().to_string(),
        file_format: TrackFileFormat::Wav,
        file_size_bytes: fs::metadata(file_path).map_or(1_024, |m| m.len()),
        title: title.to_owned(),
        artist: artist.to_owned(),
        album: Some("OpenDJ Test Album".to_owned()),
        album_artist: None,
        remixer: None,
        composer: None,
        genre: Some("Techno".to_owned()),
        label: Some("OpenDJ Records".to_owned()),
        comment: Some("Club Ready".to_owned()),
        isrc: None,
        track_number: Some(1),
        disc_number: Some(1),
        year: Some(2026),
        duration_ms,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: Some(1_411),
        bpm_x100: Some(bpm_x100),
        key: Some(MusicalKey::Am),
        rating: 5,
        color_id: Some(2),
        play_count: 0,
        date_added: Some("2026-12-14".to_owned()),
        artwork_id: None,
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: None,
    }
}

#[test]
fn library_queries_fts5_playlists_and_rekordbox_xml_import() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let a_path = tmp.path().join("track_a.wav");
    let b_path = tmp.path().join("track_b.wav");
    fs::write(&a_path, b"RIFF0000WAVE")?;
    fs::write(&b_path, b"RIFF1111WAVE")?;

    let id_a = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(make_track_metadata(
            &a_path,
            "Midnight Pulse",
            "Victor Ruiz",
            12_800,
            180_000,
        )))?;
    let mut meta_b = make_track_metadata(&b_path, "Solar Drift", "Dax J", 13_400, 210_000);
    meta_b.genre = Some("Hard Techno".to_owned());
    meta_b.key = Some(MusicalKey::Cm);
    let id_b = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(meta_b))?;

    // Paginated sorted list
    let page = list_tracks_service(
        &state,
        &TrackQueryDto {
            offset: 0,
            limit: 50,
            sort: vec![SortSpecDto {
                column: TrackSortColumnDto::Bpm,
                direction: SortDirectionDto::Desc,
            }],
            ..TrackQueryDto::default()
        },
    )?;
    assert_eq!(page.total_count, 2);
    assert_eq!(page.tracks[0].title, "Solar Drift");
    assert_eq!(page.tracks[1].title, "Midnight Pulse");

    // FTS5 search
    let fts = list_tracks_service(
        &state,
        &TrackQueryDto {
            offset: 0,
            limit: 20,
            search: Some("Victor".to_owned()),
            ..TrackQueryDto::default()
        },
    )?;
    assert_eq!(fts.total_count, 1);
    assert_eq!(fts.tracks[0].id, id_a);
    assert_eq!(fts.tracks[0].key_camelot.as_deref(), Some("8A"));

    // Track detail
    let detail = get_track_detail_service(&state, id_a)?;
    assert_eq!(detail.track.id, id_a);
    assert_eq!(detail.cues.len(), 0);

    // Playlists hierarchy + tracks
    let folder_id = create_playlist_service(&state, None, "Peak Time", true)?;
    let pl_id = create_playlist_service(&state, Some(folder_id), "Berlin Set", false)?;
    assert_eq!(
        add_tracks_to_playlist_service(&state, pl_id, vec![id_a, id_b])?,
        2
    );

    let pl_tracks = get_playlist_tracks_service(&state, pl_id)?;
    assert_eq!(pl_tracks.len(), 2);
    assert_eq!(pl_tracks[0].track.id, id_a);
    assert_eq!(pl_tracks[1].track.id, id_b);

    let tree = list_playlists_service(&state)?;
    assert_eq!(tree.len(), 1);
    assert_eq!(tree[0].name, "Peak Time");
    assert_eq!(tree[0].track_count, 2);
    assert_eq!(tree[0].children[0].name, "Berlin Set");
    assert_eq!(tree[0].children[0].track_count, 2);

    assert_eq!(remove_track_from_playlist_service(&state, pl_id, id_a)?, 1);
    assert_eq!(get_playlist_tracks_service(&state, pl_id)?.len(), 1);
    assert!(delete_playlist_service(&state, folder_id)?);
    assert_eq!(list_playlists_service(&state)?.len(), 0);

    // rekordbox.xml import
    let xml_path = tmp.path().join("rekordbox.xml");
    let xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<DJ_PLAYLISTS Version="1.0.0">
  <COLLECTION Entries="1">
    <TRACK TrackID="77" Name="Warehouse Acid" Artist="Rebekah" Album="Vault" Genre="Techno"
           Kind="WAV File" Size="4096" TotalTime="240" AverageBpm="136.00" Tonality="6A"
           SampleRate="44100" Location="file://localhost{}" >
      <TEMPO Inizio="0.025" Bpm="136.00" Metro="4/4" Battito="1" />
      <POSITION_MARK Name="Drop" Type="0" Start="32.000" Num="0" Red="40" Green="226" Blue="20" />
    </TRACK>
  </COLLECTION>
  <PLAYLISTS>
    <NODE Type="0" Name="ROOT" Count="1">
      <NODE Name="XML Import Set" Type="1" KeyType="0" Entries="1">
        <TRACK Key="77" />
      </NODE>
    </NODE>
  </PLAYLISTS>
</DJ_PLAYLISTS>"#,
        tmp.path().join("warehouse.wav").display()
    );
    fs::write(&xml_path, xml)?;
    let xml_summary = import_rekordbox_xml_service(&state, &xml_path.display().to_string())?;
    assert_eq!(xml_summary.tracks_imported, 1);
    assert_eq!(xml_summary.beat_grids_imported, 1);
    assert_eq!(xml_summary.cues_imported, 1);
    assert_eq!(xml_summary.playlists_created, 1);

    Ok(())
}

#[test]
fn binary_waveform_odjw_round_trip_and_anlz_loading() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let pcm = synthetic_sine_pcm(44_100, 4.0, 110.0)?;
    let mut decoder = MemoryPcmDecoder::new(44_100, pcm.left.clone(), pcm.right.clone())?;
    let track_uuid = TrackId::new();
    let cfg = AnalysisConfig {
        track_id: Some(track_uuid),
        audio_path: Some("?/synth.wav".to_owned()),
        ..AnalysisConfig::default()
    };
    let bundle = analyze_decoder(&mut decoder, &cfg)?;
    let paths = write_anlz_cache(state.anlz_cache_dir(), track_uuid, &bundle)?;

    let audio_file = tmp.path().join("synth.wav");
    fs::write(&audio_file, b"synthetic")?;
    let mut meta = make_track_metadata(&audio_file, "Synth Wave", "Tester", 12_000, 4_000);
    meta.id = track_uuid;
    let mut upsert = TrackUpsert::from_metadata(meta);
    upsert.anlz_dir = Some(paths.dir.display().to_string());
    upsert.analyzed_at = Some(1_700_000_000);
    let track_id = state.db().upsert_track(upsert)?;

    let frame = get_track_waveforms_bytes(&state, track_id)?;
    assert!(frame.len() > ODJW_HEADER_BYTES);
    let parsed_frame = decode_odjw_frame(&frame)?;
    assert_eq!(parsed_frame.version, ODJW_VERSION);
    assert_eq!(
        parsed_frame.flags,
        ODJW_FLAG_PWV3
            | ODJW_FLAG_PWV5
            | ODJW_FLAG_PWV6
            | ODJW_FLAG_PWV7
            | ODJW_FLAG_PWV4
            | ODJW_FLAG_PWAV
    );
    assert_eq!(parsed_frame.sample_rate_hz, 44_100);
    assert_eq!(parsed_frame.duration_ms, 4_000);
    assert_eq!(parsed_frame.detailed_fps, 150);
    assert_eq!(parsed_frame.pwvc, bundle.waveforms.pwvc);
    assert_eq!(parsed_frame.pwv3, bundle.waveforms.pwv3);
    assert_eq!(parsed_frame.pwv5.len(), bundle.waveforms.pwv5.len() * 2);
    assert_eq!(parsed_frame.pwv6.len(), bundle.waveforms.pwv6.len() * 3);
    assert_eq!(parsed_frame.pwv7.len(), bundle.waveforms.pwv7.len() * 3);
    assert_eq!(parsed_frame.pwv4.len(), bundle.waveforms.pwv4.len() * 6);
    assert_eq!(parsed_frame.pwav, bundle.waveforms.pwav);

    // Unanalyzed track returns valid 48-byte empty-payload ODJW header.
    let raw_file = tmp.path().join("unanalyzed.wav");
    fs::write(&raw_file, b"raw")?;
    let raw_id = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(make_track_metadata(
            &raw_file,
            "Raw Track",
            "Artist",
            12_800,
            10_000,
        )))?;
    let empty_frame = get_track_waveforms_bytes(&state, raw_id)?;
    assert_eq!(empty_frame.len(), ODJW_HEADER_BYTES);
    let decoded_empty = decode_odjw_frame(&empty_frame)?;
    assert_eq!(decoded_empty.flags, 0);
    assert_eq!(decoded_empty.pwv7.len(), 0);

    Ok(())
}

#[test]
fn dual_deck_audio_playback_pitch_sync_cues_loops_mixer_and_152b_telemetry() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let a_file = tmp.path().join("deck_a.wav");
    let b_file = tmp.path().join("deck_b.wav");
    fs::write(&a_file, b"a")?;
    fs::write(&b_file, b"b")?;

    let id_a = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(make_track_metadata(
            &a_file,
            "Deck A Track",
            "Artist A",
            12_800,
            8_000,
        )))?;
    let id_b = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(make_track_metadata(
            &b_file,
            "Deck B Track",
            "Artist B",
            12_400,
            8_000,
        )))?;
    state
        .db()
        .replace_beat_grid(id_a, Some(make_regular_grid(12_800, 16)?))?;
    state
        .db()
        .replace_beat_grid(id_b, Some(make_regular_grid(12_400, 16)?))?;

    let pcm_a = Arc::new(synthetic_sine_pcm(44_100, 8.0, 220.0)?);
    let pcm_b = Arc::new(synthetic_sine_pcm(44_100, 8.0, 330.0)?);
    state.load_deck_with_pcm(DeckId::A, id_a, pcm_a)?;
    state.load_deck_with_pcm(DeckId::B, id_b, pcm_b)?;

    // Start Deck A, configure pitch/keylock/quantize/EQ/mixer, and pump headless audio blocks.
    deck_set_quantize_service(&state, DeckIdDto::A, true, QuantizeResolutionDto::Quarter)?;
    deck_set_key_lock_service(&state, DeckIdDto::A, true)?;
    deck_set_pitch_service(&state, DeckIdDto::A, 1.05)?;
    mixer_set_eq_service(&state, DeckIdDto::A, 0.0, -3.0, 2.0)?;
    mixer_set_fader_service(&state, DeckIdDto::A, 1.0)?;
    mixer_set_crossfader_service(&state, 0.0)?;
    mixer_set_master_service(&state, 0.0)?;
    deck_play_pause_service(&state, DeckIdDto::A)?;

    let rendered = state.render_headless_block(1_024)?;
    assert_eq!(rendered.len(), 2_048);
    assert!(rendered.iter().any(|&s| s.abs() > 1e-4));

    let snap = get_telemetry_snapshot_service(&state);
    assert!(snap.deck_a.track_loaded);
    assert!(snap.deck_a.playing);
    assert!(snap.deck_a.flags.key_lock);
    assert!(snap.deck_a.flags.quantize_enabled);
    assert!((snap.deck_a.playback_rate - 1.05).abs() < 1e-3);
    assert!(snap.deck_a.sample_pos > 0);
    assert!(snap.deck_a.vu_left > 0.0);

    // Sync Deck B to Deck A's effective BPM (~134.40 BPM).
    deck_sync_service(&state, DeckIdDto::B)?;
    let _ = state.render_headless_block(256)?;
    let synced = get_telemetry_snapshot_service(&state);
    assert!(
        synced
            .deck_b
            .effective_bpm_x100
            .abs_diff(synced.deck_a.effective_bpm_x100)
            <= 2
    );

    // Seek, Beat Jump, Hot Cue set/trigger/delete, Beat Loop + Exit, Cue button.
    deck_seek_service(&state, DeckIdDto::A, 44_100)?;
    let _ = state.render_headless_block(128)?;
    deck_set_hot_cue_service(&state, DeckIdDto::A, 0)?;
    assert_eq!(state.db().get_track_cues(id_a)?.len(), 1);

    deck_beat_jump_service(&state, DeckIdDto::A, 4.0)?;
    deck_set_beat_loop_service(&state, DeckIdDto::A, 4, 1)?;
    let _ = state.render_headless_block(256)?;
    assert!(get_telemetry_snapshot_service(&state).deck_a.loop_active);

    deck_exit_loop_service(&state, DeckIdDto::A)?;
    deck_trigger_hot_cue_service(&state, DeckIdDto::A, 0)?;
    deck_delete_hot_cue_service(&state, DeckIdDto::A, 0)?;
    assert_eq!(state.db().get_track_cues(id_a)?.len(), 0);

    deck_cue_service(&state, DeckIdDto::A, true)?;
    deck_cue_service(&state, DeckIdDto::A, false)?;
    let _ = state.render_headless_block(128)?;

    // Verify 152-byte binary telemetry frame layout matches snapshot.
    let bin = state.telemetry_reader().binary_frame();
    assert_eq!(bin.len(), TELEMETRY_BINARY_FRAME_BYTES);
    let latest = get_telemetry_snapshot_service(&state);
    let ts_ns = u64::from_le_bytes([
        bin[0], bin[1], bin[2], bin[3], bin[4], bin[5], bin[6], bin[7],
    ]);
    assert_eq!(ts_ns, latest.host_timestamp_ns);
    let sr = u32::from_le_bytes([bin[8], bin[9], bin[10], bin[11]]);
    assert_eq!(sr, latest.output_sample_rate_hz);
    let deck_a_pos = u64::from_le_bytes([
        bin[24], bin[25], bin[26], bin[27], bin[28], bin[29], bin[30], bin[31],
    ]);
    assert_eq!(deck_a_pos, latest.deck_a.sample_pos);

    Ok(())
}

#[test]
fn cue_and_beatgrid_edits_persist_and_sync_to_live_deck() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let audio_file = tmp.path().join("live_edit.wav");
    fs::write(&audio_file, b"live")?;
    let track_id = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(make_track_metadata(
            &audio_file,
            "Live Sync",
            "DJ",
            12_800,
            10_000,
        )))?;
    state
        .db()
        .replace_beat_grid(track_id, Some(make_regular_grid(12_800, 20)?))?;

    let pcm = Arc::new(synthetic_sine_pcm(44_100, 10.0, 180.0)?);
    state.load_deck_with_pcm(DeckId::A, track_id, pcm)?;
    let _ = state.render_headless_block(256)?;

    // 1. Upsert Active Loop memory cue & verify live deck receives it without re-decoding PCM.
    let saved_cue = upsert_cue_service(
        &state,
        track_id,
        CueInputDto {
            slot: CueSlotDto::Memory,
            is_active_loop: true,
            in_time_ms: 2_000,
            in_time_us: 250,
            out_time_ms: Some(4_000),
            out_time_us: 250,
            color: Some(CueColorDto {
                color_id: 2,
                color_table_index: None,
                r: 0xE6,
                g: 0x28,
                b: 0x28,
            }),
            comment: "Outro Loop".to_owned(),
            loop_fraction: Some(LoopFractionDto {
                numerator: 4,
                denominator: 1,
            }),
        },
    )?;
    assert!(saved_cue.is_active_loop);
    let loaded = state.get_loaded_deck(DeckId::A)?;
    assert_eq!(loaded.as_ref().map(|d| d.track_data.cues.len()), Some(1));

    // 2. Nudge beatgrid +12.5 ms and verify sub-ms persistence + live deck sync.
    let nudged =
        update_beat_grid_service(&state, track_id, BeatGridEditOp::NudgeMs { delta_ms: 12.5 })?;
    assert_eq!(nudged.entries[0].time_ms, 12);
    assert_eq!(nudged.entries[0].time_us, 500);

    // 3. Double BPM (128 -> 256), then Half BPM (256 -> 128), then SetBpm(132.5), then SetFirstBeat.
    let doubled = update_beat_grid_service(&state, track_id, BeatGridEditOp::DoubleBpm)?;
    assert_eq!(doubled.entries[0].bpm_x100, 25_600);

    let halved = update_beat_grid_service(&state, track_id, BeatGridEditOp::HalfBpm)?;
    assert_eq!(halved.entries[0].bpm_x100, 12_800);

    let set_bpm =
        update_beat_grid_service(&state, track_id, BeatGridEditOp::SetBpm { bpm: 132.5 })?;
    assert_eq!(set_bpm.entries[0].bpm_x100, 13_250);
    let detail_after = get_track_detail_service(&state, track_id)?;
    assert_eq!(detail_after.track.bpm_x100, Some(13_250));

    let set_first = update_beat_grid_service(
        &state,
        track_id,
        BeatGridEditOp::SetFirstBeat {
            time_ms: 1_000,
            time_us: 125,
        },
    )?;
    assert!(
        set_first
            .entries
            .iter()
            .any(|e| e.beat_num == 1 && e.time_ms == 1_000 && e.time_us == 125)
    );

    // Pump audio engine and verify updated BPM propagated to live telemetry.
    let _ = state.render_headless_block(256)?;
    let snap = get_telemetry_snapshot_service(&state);
    assert_eq!(snap.deck_a.original_bpm_x100, 13_250);

    // 4. Delete cue and verify removal from DB + live deck.
    assert!(delete_cue_service(&state, track_id, saved_cue.id)?);
    assert_eq!(state.db().get_track_cues(track_id)?.len(), 0);
    let loaded_after = state.get_loaded_deck(DeckId::A)?;
    assert_eq!(
        loaded_after.as_ref().map(|d| d.track_data.cues.len()),
        Some(0)
    );

    Ok(())
}

#[test]
fn usb_export_preview_playlist_split_warning_and_incremental_sync() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;
    let usb_root = tmp.path().join("usb_drive");
    fs::create_dir_all(&usb_root)?;

    // Create 2 real analyzed tracks with ANLZ cache files and valid audio files.
    let mut track_ids = Vec::new();
    for idx in 0..2_u8 {
        let audio_path = tmp.path().join(format!("club_track_{idx}.wav"));
        fs::write(&audio_path, vec![0x55_u8; 8_192])?;

        let pcm = synthetic_sine_pcm(44_100, 2.0, 140.0 + f32::from(idx) * 40.0)?;
        let mut dec = MemoryPcmDecoder::new(44_100, pcm.left, pcm.right)?;
        let uuid = TrackId::new();
        let bundle = analyze_decoder(
            &mut dec,
            &AnalysisConfig {
                track_id: Some(uuid),
                audio_path: Some(format!("?/club_track_{idx}.wav")),
                ..AnalysisConfig::default()
            },
        )?;
        let anlz_paths = write_anlz_cache(state.anlz_cache_dir(), uuid, &bundle)?;

        let mut meta = make_track_metadata(
            &audio_path,
            &format!("Club Track {idx}"),
            "OpenDJ Artist",
            12_800,
            2_000,
        );
        meta.id = uuid;
        let mut upsert = TrackUpsert::from_metadata(meta);
        upsert.anlz_dir = Some(anlz_paths.dir.display().to_string());
        upsert.analyzed_at = Some(1_700_000_000);
        upsert.lufs_x100 = f32_to_x100(-8.5);
        let id = state.db().upsert_track(upsert)?;
        track_ids.push(id);
    }

    // Create a playlist exceeding 1,000 tracks (1,005 entries repeating our 2 tracks) to verify
    // >1,000-track auto-split warning in `preview_usb_export_service`.
    let mega_pl = create_playlist_service(&state, None, "Mega Club Crate", false)?;
    let repeated: Vec<i64> = (0..1_005).map(|i| track_ids[i % track_ids.len()]).collect();
    add_tracks_to_playlist_service(&state, mega_pl, repeated)?;

    let req = ExportRequestDto {
        target_root: usb_root.display().to_string(),
        playlist_names: vec!["Mega Club Crate".to_owned()],
        playlist_limit_policy: PlaylistLimitPolicyDto::AutoSplit,
        reconcile_policy: ReconcilePolicyDto::MergeExisting,
        flash_profile: FlashProfileDto::Usb3Fat32,
        device_name: Some("TESTUSB".to_owned()),
        dj_username: Some("Tester".to_owned()),
    };

    // 1. Preview (non-destructive) detects Fresh drive + >1,000-track split warning!
    let preview = preview_usb_export_service(&state, &req)?;
    assert_eq!(preview.target_state, "fresh");
    assert_eq!(preview.total_tracks, 2);
    assert_eq!(preview.audio_to_copy, 2);
    assert_eq!(preview.exported_playlists, 2);
    assert!(preview.available_bytes.is_some());
    assert!(preview.warnings.iter().any(|w| matches!(
        w,
        ExportWarningDto::PlaylistSplit {
            original_name,
            track_count: 1_005,
            parts,
        } if original_name == "Mega Club Crate" && parts.len() == 2
    )));
    // Verify preview did not write anything to the USB directory.
    assert!(!usb_root.join("PIONEER").exists());

    // 2. Run actual USB export and verify progress events + volume metadata.
    let mut phases = Vec::new();
    let summary = run_usb_export_service(&state, &req, |ev| {
        phases.push(ev.phase);
    })?;
    assert_eq!(summary.total_tracks, 2);
    assert_eq!(summary.audio_copied, 2);
    assert_eq!(summary.anlz_written, 2);
    assert_eq!(summary.exported_playlists, 2);
    assert!(summary.databases_written);
    assert!(phases.contains(&ExportPhaseDto::Completed));

    let vol = inspect_volume_dir(&usb_root);
    assert!(vol.is_some());
    if let Some(v) = vol {
        assert!(v.has_export_pdb);
        assert!(v.has_opendsync_manifest);
        assert_eq!(v.manifest_track_count, Some(2));
        assert!(v.total_bytes > 0);
    }

    // 3. Second preview is a fast 0-byte incremental no-op on managed drive!
    let preview2 = preview_usb_export_service(&state, &req)?;
    assert_eq!(preview2.target_state, "managed");
    assert_eq!(preview2.unchanged_tracks, 2);
    assert_eq!(preview2.audio_to_copy, 0);
    assert_eq!(preview2.anlz_to_write, 0);

    Ok(())
}

#[test]
fn path_validation_rejects_traversal_and_system_roots() {
    assert!(validate_existing_path("").is_err());
    assert!(validate_existing_path("../etc/passwd").is_err());
    assert!(validate_existing_path("foo\0bar").is_err());

    assert!(validate_export_target_path("").is_err());
    assert!(validate_export_target_path("/").is_err());
    assert!(validate_export_target_path("/System").is_err());
    assert!(validate_export_target_path("/tmp/../etc").is_err());
}

#[test]
fn specta_bindings_export_is_deterministic_and_complete() -> TestResult {
    let tmp = tempdir()?;
    let p1 = tmp.path().join("bindings_1.ts");
    let p2 = tmp.path().join("bindings_2.ts");
    export_typescript_bindings(&p1)?;
    export_typescript_bindings(&p2)?;

    let s1 = fs::read_to_string(&p1)?;
    let s2 = fs::read_to_string(&p2)?;
    assert_eq!(
        s1, s2,
        "bindings.ts export must be byte-for-byte deterministic"
    );

    let repo_bindings = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("src")
        .join("bindings.ts");
    let committed = fs::read_to_string(&repo_bindings)?;
    assert_eq!(
        s1, committed,
        "apps/desktop/src/bindings.ts is out of sync — run `just bindings`"
    );

    for required_symbol in [
        "listTracks(",
        "getTrackDetail(",
        "listPlaylists(",
        "importFolder(",
        "importRekordboxXml(",
        "getTrackWaveforms(",
        "Promise<Result<ArrayBuffer, string>>",
        "loadDeck(",
        "subscribePlayhead(",
        "TAURI_CHANNEL<ArrayBuffer>",
        "upsertCue(",
        "updateBeatGrid(",
        "listMountedVolumes(",
        "previewUsbExport(",
        "runUsbExport(",
        "ODJW_HEADER_BYTES",
        "ODJW_FLAG_PWV7",
        "ODJT_VERSION = 2",
        "TELEMETRY_V1_FRAME_BYTES = 152",
        "TELEMETRY_FRAME_BYTES = 280",
        "BAR_ONE_CHECK_CONFIDENCE_THRESHOLD = 650",
        "VOICE_DUCK_GROUP_ID = 4294967295",
        "analysisProgressEvent",
        "auditionStateEvent",
        "mixerSetFilter(",
        "deckSyncPhase(",
        "getTrackMir(",
        "setTrackBarOne(",
        "computeTransitionPreview(",
        "stageAuditionBlend(",
        "playAuditionBlend(",
        "rewindAuditionBlend(",
        "updateAuditionRecipe(",
        "exitAuditionBlend(",
        "previewBakeCues(",
        "confirmBakeCues(",
        "abortAutomation(",
        "undoLastAutomation(",
    ] {
        assert!(
            s1.contains(required_symbol),
            "generated bindings.ts missing expected symbol `{required_symbol}`"
        );
    }

    Ok(())
}

fn write_valid_stereo_wav(path: &Path, sample_rate_hz: u32, duration_secs: f32) -> TestResult {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let frames = ((sample_rate_hz as f32) * duration_secs) as usize;
    let data_bytes = u32::try_from(frames * 4)?;
    let riff_size = 36_u32.saturating_add(data_bytes);

    let mut out = Vec::with_capacity(44 + frames * 4);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes()); // PCM chunk size
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&2_u16.to_le_bytes()); // stereo
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&(sample_rate_hz * 4).to_le_bytes()); // byte rate
    out.extend_from_slice(&4_u16.to_le_bytes()); // block align
    out.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..frames {
        #[allow(clippy::cast_precision_loss)]
        let t = (i as f32) / (sample_rate_hz as f32);
        let env = if (t * 2.0).fract() < 0.12 { 0.85 } else { 0.2 };
        let sample = (TAU * 120.0 * t).sin() * env;
        #[allow(clippy::cast_possible_truncation)]
        let pcm = (sample * 30_000.0).clamp(-32_767.0, 32_767.0) as i16;
        out.extend_from_slice(&pcm.to_le_bytes());
        out.extend_from_slice(&pcm.to_le_bytes());
    }
    fs::write(path, out)?;
    Ok(())
}

#[test]
fn folder_import_ffmpeg_analysis_and_live_load_deck_end_to_end() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;
    let music_dir = tmp.path().join("music");
    fs::create_dir_all(&music_dir)?;

    let wav_path = music_dir.join("kick_loop.wav");
    write_valid_stereo_wav(&wav_path, 44_100, 3.0)?;

    let events: Arc<Mutex<Vec<AnalysisProgressEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let ev_sink = Arc::clone(&events);
    let started = import_folder_service(
        &state,
        &music_dir.display().to_string(),
        BeatAnalysisModeDto::Normal,
        move |ev| {
            if let Ok(mut guard) = ev_sink.lock() {
                guard.push(ev);
            }
        },
    )?;
    assert_eq!(started.queued_new, 1);
    assert_eq!(started.queued_modified, 0);

    // Wait cleanly for background BatchAnalyzer thread to complete.
    state.analysis().join_worker();

    let recorded = events.lock().map_err(|_| "events mutex poisoned")?.clone();
    assert!(
        recorded
            .iter()
            .any(|e| e.status == "completed" && e.succeeded == 1)
    );

    // Verify analyzed track is persisted, waveforms are packed cleanly into ODJW, and FFmpeg load_deck works!
    let listed = list_tracks_service(&state, &TrackQueryDto::default())?;
    assert_eq!(listed.total_count, 1);
    let track = &listed.tracks[0];
    assert!(track.analyzed);

    let wf_bytes = get_track_waveforms_bytes(&state, track.id)?;
    let decoded_wf = decode_odjw_frame(&wf_bytes)?;
    assert_ne!(decoded_wf.flags & ODJW_FLAG_PWV7, 0);
    assert_ne!(decoded_wf.pwv7.len(), 0);

    let loaded_info = load_deck_service(&state, DeckIdDto::A, track.id)?;
    assert_eq!(loaded_info.track_id, track.id);
    assert_eq!(loaded_info.sample_rate_hz, 44_100);
    assert!(loaded_info.duration_frames >= 44_100 * 2);

    // Pump headless block and confirm live deck telemetry reflects the loaded WAV track.
    let _ = state.render_headless_block(512)?;
    let snap = get_telemetry_snapshot_service(&state);
    assert!(snap.deck_a.track_loaded);
    assert_eq!(snap.deck_a.sample_rate_hz, 44_100);

    Ok(())
}

#[test]
fn trigger_empty_hot_cue_persists_and_second_trigger_jumps_without_overwriting() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let audio_file = tmp.path().join("hot_cue_persist.wav");
    fs::write(&audio_file, b"hotcue")?;
    let track_id = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(make_track_metadata(
            &audio_file,
            "Hot Cue Persist",
            "DJ",
            12_800,
            10_000,
        )))?;
    state
        .db()
        .replace_beat_grid(track_id, Some(make_regular_grid(12_800, 20)?))?;

    let pcm = Arc::new(synthetic_sine_pcm(44_100, 10.0, 220.0)?);
    state.load_deck_with_pcm(DeckId::A, track_id, pcm)?;

    // Seek to 2,000 ms (88,200 frames at 44.1 kHz) and disable quantize so the stored timestamp is exact.
    deck_set_quantize_service(&state, DeckIdDto::A, false, QuantizeResolutionDto::OneBeat)?;
    deck_seek_service(&state, DeckIdDto::A, 88_200)?;
    let _ = state.render_headless_block(128)?;
    assert_eq!(
        get_telemetry_snapshot_service(&state).deck_a.sample_pos,
        88_200
    );

    // 1. Triggering an empty Hot Cue slot A (0) sets and persists it to opendj.db.
    deck_trigger_hot_cue_service(&state, DeckIdDto::A, 0)?;
    let _ = state.render_headless_block(128)?;

    let detail_after_set = get_track_detail_service(&state, track_id)?;
    assert_eq!(detail_after_set.cues.len(), 1);
    assert_eq!(detail_after_set.cues[0].slot, CueSlotDto::Hot { index: 0 });
    assert_eq!(detail_after_set.cues[0].in_time_ms, 2_000);
    let persisted_ms = detail_after_set.cues[0].in_time_ms;

    // 2. Seek forward to 5,000 ms (220,500 frames), then trigger occupied slot A (0) again.
    deck_seek_service(&state, DeckIdDto::A, 220_500)?;
    let _ = state.render_headless_block(128)?;
    assert_eq!(
        get_telemetry_snapshot_service(&state).deck_a.sample_pos,
        220_500
    );

    deck_trigger_hot_cue_service(&state, DeckIdDto::A, 0)?;
    let _ = state.render_headless_block(256)?;

    // Deck A jumped back to ~88,200 and started playing, and DB cue timestamp was NOT overwritten.
    let snap_after_jump = get_telemetry_snapshot_service(&state);
    assert!(snap_after_jump.deck_a.playing);
    assert!(
        snap_after_jump.deck_a.sample_pos >= 88_200 && snap_after_jump.deck_a.sample_pos < 92_000,
        "expected playhead to jump near 88,200 frames, got {}",
        snap_after_jump.deck_a.sample_pos
    );

    let detail_after_jump = get_track_detail_service(&state, track_id)?;
    assert_eq!(detail_after_jump.cues.len(), 1);
    assert_eq!(detail_after_jump.cues[0].in_time_ms, persisted_ms);

    Ok(())
}

#[test]
fn import_paths_handles_multiple_files_folders_and_ignores_non_audio() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let loose_wav = tmp.path().join("loose_track.wav");
    write_valid_stereo_wav(&loose_wav, 44_100, 1.5)?;
    let ignored_txt = tmp.path().join("notes.txt");
    fs::write(&ignored_txt, b"not audio")?;

    let sub_dir = tmp.path().join("crate_folder");
    fs::create_dir_all(&sub_dir)?;
    let nested_wav = sub_dir.join("nested_track.wav");
    write_valid_stereo_wav(&nested_wav, 44_100, 1.5)?;

    let events = Arc::new(Mutex::new(Vec::new()));
    let events_cb = Arc::clone(&events);

    let start = import_paths_service(
        &state,
        &[
            loose_wav.display().to_string(),
            ignored_txt.display().to_string(),
            sub_dir.display().to_string(),
        ],
        BeatAnalysisModeDto::Normal,
        move |ev| {
            if let Ok(mut guard) = events_cb.lock() {
                guard.push(ev);
            }
        },
    )?;

    assert_eq!(start.queued_new, 2);
    assert_eq!(start.ignored_files, 1);

    state.analysis().join_worker();

    let page = list_tracks_service(&state, &TrackQueryDto::default())?;
    assert_eq!(page.total_count, 2);
    let saw_completed = events
        .lock()
        .is_ok_and(|evs| evs.iter().any(|e| e.status == "completed"));
    assert!(saw_completed);

    Ok(())
}

/// Builds a valid uncompressed RGB PNG of size `width × height` in pure Rust (zero extra crates).
fn build_uncompressed_rgb_png(width: u32, height: u32) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = 0_u32.wrapping_sub(crc & 1);
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn push_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], payload: &[u8]) {
        let len = u32::try_from(payload.len()).unwrap_or(0);
        out.extend_from_slice(&len.to_be_bytes());
        let start = out.len();
        out.extend_from_slice(&chunk_type);
        out.extend_from_slice(payload);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    let row_bytes = 1 + (width as usize) * 3;
    let mut raw = Vec::with_capacity(row_bytes * (height as usize));
    for y in 0..height {
        raw.push(0); // filter type None
        for x in 0..width {
            raw.push((x % 251) as u8);
            raw.push((y % 251) as u8);
            raw.push(0x66);
        }
    }

    // Minimal valid zlib stream using uncompressed stored deflate blocks (<= 65,535 bytes each).
    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.push(0x78); // CMF: deflate, 32 KiB window
    zlib.push(0x01); // FLG: no dict, check bits valid (0x7801 % 31 == 0)

    let mut s1 = 1_u32;
    let mut s2 = 0_u32;
    for &b in &raw {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }

    let chunks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = u8::from(idx + 1 == chunks.len());
        zlib.push(is_last); // BFINAL | BTYPE=00 (stored)
        let len = u16::try_from(chunk.len()).unwrap_or(0);
        let nlen = !len;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&nlen.to_le_bytes());
        zlib.extend_from_slice(chunk);
    }
    let adler32 = (s2 << 16) | s1;
    zlib.extend_from_slice(&adler32.to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    push_chunk(&mut png, *b"IHDR", &ihdr);
    push_chunk(&mut png, *b"IDAT", &zlib);
    push_chunk(&mut png, *b"IEND", &[]);
    png
}

#[test]
fn rolling_log_file_appends_and_rotates_over_threshold() -> TestResult {
    let tmp = tempdir()?;
    let log_dir = tmp.path().join("logs");

    let (log_path, file) = prepare_log_file(&log_dir, 64)?;
    assert_eq!(log_path, log_dir.join(LOG_FILE_NAME));
    let tee = TeeMakeWriter::new(file);
    {
        let mut w = tee.make_writer();
        w.write_all(b"first-session-line-0123456789abcdefghijklmnopqrstuvwxyz0123456789\n")?;
        w.flush()?;
    }
    drop(tee);

    let first_contents = fs::read_to_string(&log_path)?;
    assert!(first_contents.contains("first-session-line"));
    assert!(fs::metadata(&log_path)?.len() >= 64);

    // Next startup meets threshold -> opendj.log rotates to opendj.log.1 and fresh log starts.
    let (log_path_2, file_2) = prepare_log_file(&log_dir, 64)?;
    assert_eq!(log_path_2, log_path);
    let tee_2 = TeeMakeWriter::new(file_2);
    {
        let mut w = tee_2.make_writer();
        w.write_all(b"second-session-line\n")?;
        w.flush()?;
    }
    drop(tee_2);

    let backup_path = log_dir.join(LOG_BACKUP_FILE_NAME);
    assert!(backup_path.is_file());
    assert!(fs::read_to_string(&backup_path)?.contains("first-session-line"));
    assert_eq!(fs::read_to_string(&log_path)?, "second-session-line\n");

    Ok(())
}

#[test]
fn startup_migrates_inline_artwork_blobs_to_cache_and_compacts_db() -> TestResult {
    let tmp = tempdir()?;
    let data_dir = tmp.path().join("data");
    fs::create_dir_all(&data_dir)?;
    let db_path = data_dir.join("opendj.db");

    // Seed a legacy DB with a ~1.08 MiB raw 600×600 PNG stored inline in `artwork.bytes`.
    let big_png = build_uncompressed_rgb_png(600, 600);
    assert!(big_png.len() > 1_000_000);
    let art_id = {
        let legacy_db = LibraryDb::open(&db_path)?;
        let id = legacy_db.upsert_artwork(ArtworkInput {
            hash: "cafebabe01234567".to_owned(),
            mime_type: "image/png".to_owned(),
            bytes: Some(big_png),
            local_path: None,
            width: 600,
            height: 600,
        })?;
        legacy_db.vacuum()?;
        id
    };

    let size_before = fs::metadata(&db_path)?.len();
    assert!(
        size_before >= 1_000_000,
        "expected legacy DB >= 1 MiB, got {size_before}"
    );

    // Booting AppState automatically externalizes inline artwork blobs and vacuums opendj.db.
    let state = AppState::new_headless(&data_dir)?;
    assert_eq!(state.db().list_inline_artwork()?.len(), 0);

    let migrated = state.db().get_artwork(art_id)?;
    assert!(migrated.is_some());
    if let Some(rec) = migrated {
        assert!(rec.bytes.is_none());
        assert_eq!(rec.mime_type, "image/jpeg");
        assert_eq!(rec.width, ARTWORK_CACHE_MAX_DIM);
        assert_eq!(rec.height, ARTWORK_CACHE_MAX_DIM);
        let local_path = rec.local_path.as_deref().unwrap_or_default();
        assert!(Path::new(local_path).is_file());
        assert!(Path::new(local_path).ends_with(Path::new("ca").join("cafebabe01234567.jpg")));

        // USB export still generates both 80×80 and 240×240 JPEGs seamlessly from local_path.
        let prepared = prepare_artwork(1, &rec)?;
        assert!(prepared.small_jpeg.starts_with(&[0xFF, 0xD8]));
        assert!(prepared.medium_jpeg.starts_with(&[0xFF, 0xD8]));
    }

    let size_after = fs::metadata(&db_path)?.len();
    assert!(
        size_after < 512_000,
        "expected compacted DB < 512 KiB, got {size_after} (was {size_before})"
    );

    Ok(())
}

#[test]
fn specta_enum_variants_match_serde_json_wire_format() -> TestResult {
    let tmp = tempdir()?;
    let bindings_path = tmp.path().join("bindings.ts");
    export_typescript_bindings(&bindings_path)?;
    let bindings = fs::read_to_string(&bindings_path)?;

    for variant in [FlashProfileDto::Usb3Fat32, FlashProfileDto::HighSpeedSsd] {
        let wire = serde_json::to_string(&variant)?;
        assert!(
            bindings.contains(&wire),
            "bindings.ts missing serde wire literal {wire} for {variant:?}"
        );
    }

    for variant in [
        TrackFileFormatDto::Mp3,
        TrackFileFormatDto::Flac,
        TrackFileFormatDto::Wav,
        TrackFileFormatDto::Aiff,
        TrackFileFormatDto::M4aAac,
        TrackFileFormatDto::M4aAlac,
        TrackFileFormatDto::Ogg,
    ] {
        let wire = serde_json::to_string(&variant)?;
        assert!(
            bindings.contains(&wire),
            "bindings.ts missing serde wire literal {wire} for {variant:?}"
        );
    }

    Ok(())
}

#[test]
fn macos_diskutil_parser_rejects_disk_images_readonly_and_internal_volumes() {
    let readonly_dmg = "\
   Volume Name:               Antigravity
   Protocol:                  Disk Image
   Media Read-Only:           Yes
   Volume Read-Only:          Yes (read-only mount flag set)
   Device Location:           External
   Removable Media:           Removable
";
    assert!(!parse_macos_diskutil_is_external_drive(readonly_dmg));

    let writable_dmg = "\
   Volume Name:               ScratchImage
   Protocol:                  Disk Image
   Media Read-Only:           No
   Volume Read-Only:          No
   Device Location:           External
";
    assert!(!parse_macos_diskutil_is_external_drive(writable_dmg));

    let internal_volume = "\
   Volume Name:               Data
   Protocol:                  Apple Fabric
   Media Read-Only:           No
   Volume Read-Only:          No
   Device Location:           Internal
";
    assert!(!parse_macos_diskutil_is_external_drive(internal_volume));

    let usb_stick = "\
   Volume Name:               PIONEER_USB
   Protocol:                  USB
   Media Read-Only:           No
   Volume Read-Only:          No
   Device Location:           External
   Removable Media:           Removable
";
    assert!(parse_macos_diskutil_is_external_drive(usb_stick));

    let thunderbolt_ssd = "\
   Volume Name:               DJ_NVME_SSD
   Protocol:                  PCI-Express
   Media Read-Only:           No
   Volume Read-Only:          No
   Device Location:           External
   Removable Media:           Fixed
";
    assert!(parse_macos_diskutil_is_external_drive(thunderbolt_ssd));
}

#[test]
#[allow(clippy::too_many_lines)]
fn assert_serde_specta_enum_parity() -> TestResult {
    let repo_bindings = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("src")
        .join("bindings.ts");
    let bindings = fs::read_to_string(&repo_bindings)?;

    let check = |wire: String, label: &str| {
        assert!(
            bindings.contains(&wire),
            "apps/desktop/src/bindings.ts missing serde wire literal {wire} for {label}"
        );
    };

    for v in [
        VocalClassDto::Instrumental,
        VocalClassDto::Chops,
        VocalClassDto::Lead,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        VocalSourceDto::None,
        VocalSourceDto::DspFallback,
        VocalSourceDto::OnnxYamnet,
        VocalSourceDto::OnnxSvd,
        VocalSourceDto::ImportedPvdi,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        PhraseLabelDto::Intro,
        PhraseLabelDto::Groove,
        PhraseLabelDto::Verse,
        PhraseLabelDto::Breakdown,
        PhraseLabelDto::Buildup,
        PhraseLabelDto::Drop,
        PhraseLabelDto::Outro,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        FunctionalRoleDto::Opener,
        FunctionalRoleDto::Roller,
        FunctionalRoleDto::Bridge,
        FunctionalRoleDto::PeakWeapon,
        FunctionalRoleDto::Breather,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        DeckAutomationParamDto::EqLow,
        DeckAutomationParamDto::EqMid,
        DeckAutomationParamDto::EqHigh,
        DeckAutomationParamDto::Filter,
        DeckAutomationParamDto::Fader,
        DeckAutomationParamDto::TrimDb,
        DeckAutomationParamDto::PitchRatio,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        RampCurveDto::Linear,
        RampCurveDto::EaseIn,
        RampCurveDto::EaseOut,
        RampCurveDto::SCurve,
        RampCurveDto::EqualPower,
        RampCurveDto::ExponentialDb,
        RampCurveDto::StepAtEnd,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        TransitionArchetypeDto::BassSwap,
        TransitionArchetypeDto::VocalMidScoop,
        TransitionArchetypeDto::OutroActiveLoop,
        TransitionArchetypeDto::HpfWashout,
        TransitionArchetypeDto::LpfReveal,
        TransitionArchetypeDto::DropSwap,
        TransitionArchetypeDto::TempoGlideBlend,
        TransitionArchetypeDto::BreakdownCut,
        TransitionArchetypeDto::DoubleDrop,
        TransitionArchetypeDto::QuickCut,
        TransitionArchetypeDto::Custom,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        TransitionModeDto::BeatmatchedBlend,
        TransitionModeDto::TempoGlide,
        TransitionModeDto::LoopBridge,
        TransitionModeDto::BreakdownHardCut,
        TransitionModeDto::HalfDoubleTime,
        TransitionModeDto::DoubleDrop,
        TransitionModeDto::EchoOutCut,
        TransitionModeDto::BackspinCut,
        TransitionModeDto::QuickPhraseCut,
        TransitionModeDto::WordplayBridge,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        LintCodeDto::E001VocalClash,
        LintCodeDto::E002SubBassOverlap,
        LintCodeDto::E003PhraseMisalign,
        LintCodeDto::E004HarmonicClash,
        LintCodeDto::E005PitchOrDetuneLimit,
        LintCodeDto::W006EnergyCliff,
        LintCodeDto::W007TailOverrun,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        LintSeverityDto::Off,
        LintSeverityDto::Info,
        LintSeverityDto::Warning,
        LintSeverityDto::Error,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        HarmonicRelationDto::SameKey,
        HarmonicRelationDto::Relative,
        HarmonicRelationDto::Adjacent,
        HarmonicRelationDto::EnergyBoostPlus2,
        HarmonicRelationDto::SemitoneLiftPlus7,
        HarmonicRelationDto::DiagonalMoodShift,
        HarmonicRelationDto::EnergyDropMinus2,
        HarmonicRelationDto::ParallelMode,
        HarmonicRelationDto::AtonalExempt,
        HarmonicRelationDto::Unknown,
        HarmonicRelationDto::Clash,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        CurveVisualStateDto::Planned,
        CurveVisualStateDto::GhostPending,
        CurveVisualStateDto::Active,
        CurveVisualStateDto::Completed,
        CurveVisualStateDto::PreemptedManual,
        CurveVisualStateDto::Aborted,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        AuditionStatusDto::Staged,
        AuditionStatusDto::Playing,
        AuditionStatusDto::Completed,
        AuditionStatusDto::Aborted,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        HardwareTargetProfileDto::Cdj3000,
        HardwareTargetProfileDto::Cdj2000Nxs2,
        HardwareTargetProfileDto::RekordboxDesktop,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        BakeResolutionDto::Apply,
        BakeResolutionDto::ReplaceExisting,
        BakeResolutionDto::RelocateToNextFreeSlot,
        BakeResolutionDto::DowngradeToMemoryLoop,
        BakeResolutionDto::Skip,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        CueCapCategoryDto::ActiveLoop,
        CueCapCategoryDto::MemoryCue,
        CueCapCategoryDto::HotCue,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        ProposedCueKindDto::MixInMemory,
        ProposedCueKindDto::MixOutMemory,
        ProposedCueKindDto::OutroActiveLoop,
        ProposedCueKindDto::DropHotCue,
        ProposedCueKindDto::SwapHotCue,
        ProposedCueKindDto::Custom,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        OverrideSourceDto::UserUi,
        OverrideSourceDto::AgentChat,
        OverrideSourceDto::VoiceCopilot,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }

    // Verify internally-tagged enum discriminators (`kind`) match serde_json wire strings.
    let tagged_samples = vec![
        serde_json::to_value(BakeItemStatusDto::Ready)?,
        serde_json::to_value(BakeItemStatusDto::ActiveLoopCollision {
            existing_in_time_ms: 1000,
            existing_comment: String::new(),
        })?,
        serde_json::to_value(BakeItemStatusDto::HotCueSlotOverwrite {
            slot_index: 0,
            existing_in_time_ms: 1000,
            existing_comment: String::new(),
        })?,
        serde_json::to_value(BakeItemStatusDto::MemoryCueTimeCollision {
            existing_in_time_ms: 1000,
            existing_comment: String::new(),
        })?,
        serde_json::to_value(BakeItemStatusDto::SlotCapExceeded {
            category: CueCapCategoryDto::HotCue,
            existing_count: 8,
            proposed_count: 9,
            cap: 8,
        })?,
        serde_json::to_value(BakeItemStatusDto::CdjPadOutOfRange {
            slot_index: 9,
            max_hot_cues: 8,
        })?,
        serde_json::to_value(BakeCuesTargetDto::AuditionCurrent)?,
        serde_json::to_value(AuditionStateEvent::ParamTakenOver {
            automation_group_id: 1,
            deck: DeckIdDto::A,
            param: DeckAutomationParamDto::Filter,
        })?,
        serde_json::to_value(AuditionStateEvent::BlendCompleted {
            session_id: "s".to_owned(),
            automation_group_id: 1,
        })?,
        serde_json::to_value(AuditionStateEvent::AutomationAborted {
            automation_group_id: 1,
        })?,
        serde_json::to_value(AuditionStateEvent::AutomationUndone {
            remaining_depth: 0,
            label: None,
        })?,
    ];
    for val in tagged_samples {
        let kind = val
            .get("kind")
            .and_then(serde_json::Value::as_str)
            .ok_or("missing tagged kind field")?;
        check(format!("\"{kind}\""), kind);
    }

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn set_track_bar_one_reanchors_phrases_patches_anlz_and_hot_swaps_live_deck() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    // Synthesize a 16-second stereo track (~34 beats at 128 BPM) and run full Pass-1 MIR analysis.
    let pcm = synthetic_sine_pcm(44_100, 16.0, 110.0)?;
    let mut decoder = MemoryPcmDecoder::new(44_100, pcm.left.clone(), pcm.right.clone())?;
    let track_uuid = TrackId::new();
    let mut bundle = analyze_decoder(
        &mut decoder,
        &AnalysisConfig {
            track_id: Some(track_uuid),
            audio_path: Some("?/bar_one_test.wav".to_owned()),
            ..AnalysisConfig::default()
        },
    )?;

    // Attach a dense synthetic PVDI curve (`21.53 fps` for 16s = ~345 frames) to test RLE spans.
    let mut levels = vec![0_u8; 345];
    for lvl in &mut levels[40..95] {
        *lvl = 3;
    }
    for lvl in &mut levels[180..220] {
        *lvl = 2;
    }
    bundle.vocal_presence = Some(VocalPresence {
        hop_samples: 1_024,
        sample_rate_hz: 22_050,
        levels,
    });

    let anlz_paths = write_anlz_cache(state.anlz_cache_dir(), track_uuid, &bundle)?;
    let audio_file = tmp.path().join("bar_one_test.wav");
    fs::write(&audio_file, b"RIFF0000WAVE")?;

    let mut meta = make_track_metadata(&audio_file, "Bar One Test", "House DJ", 12_800, 16_000);
    meta.id = track_uuid;
    let mut upsert = TrackUpsert::from_metadata(meta);
    upsert.anlz_dir = Some(anlz_paths.dir.display().to_string());
    upsert.analyzed_at = Some(1_700_000_000);
    let track_id = state.db().upsert_track(upsert)?;

    let grid = bundle
        .beat_grid
        .clone()
        .unwrap_or(make_regular_grid(12_800, 32)?);
    state.db().replace_beat_grid(track_id, Some(grid.clone()))?;
    if let Some(mir) = bundle.mir_features.clone() {
        state
            .db()
            .upsert_track_mir(track_id, mir, bundle.phrases.clone())?;
    }

    // Load track onto Deck A so we verify live zero-redecode hot-swap on Set Bar 1.
    state.load_deck_with_pcm(DeckId::A, track_id, Arc::new(pcm))?;

    let mir_before = get_track_mir_service(&state, track_id)?;
    assert!(mir_before.has_mir);
    assert!(!mir_before.has_clap_embedding);
    assert!(!mir_before.bar_one_verified);
    assert_eq!(mir_before.vocal_spans.len(), 2);
    let spans_json = serde_json::to_string(&mir_before.vocal_spans)?;
    assert!(
        spans_json.len() < 4_096,
        "vocal spans payload must remain <4 KB, got {} bytes",
        spans_json.len()
    );

    // Anchor Bar 1 onto beat index 2.
    let target_beat = grid.entries[2];
    let reanchored =
        set_track_bar_one_service(&state, track_id, target_beat.time_ms, target_beat.time_us)?;
    assert_eq!(reanchored.beat_grid.beat_num_offset, 2);
    assert_eq!(reanchored.beat_grid.entries[2].beat_num, 1);
    assert!(reanchored.mir.bar_one_verified);
    assert!(!reanchored.mir.needs_bar_one_check);
    assert!(reanchored.anlz_patched);
    assert_eq!(reanchored.synced_decks, 1);

    // Verify live Deck A received the updated beatgrid immediately without PCM re-decode.
    let live_deck = state
        .get_loaded_deck(DeckId::A)?
        .ok_or("Deck A should remain loaded after Bar 1 reanchor")?;
    assert_eq!(
        live_deck
            .track_data
            .beat_grid
            .as_ref()
            .map(|g| g.beat_num_offset),
        Some(2)
    );

    // Verify un-analyzed track gracefully returns placeholder MIR detail without error.
    let raw_file = tmp.path().join("unanalyzed_mir.wav");
    fs::write(&raw_file, b"raw")?;
    let raw_id = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(make_track_metadata(
            &raw_file,
            "Unanalyzed",
            "Artist",
            12_800,
            10_000,
        )))?;
    let raw_mir = get_track_mir_service(&state, raw_id)?;
    assert!(!raw_mir.has_mir);
    assert!(!raw_mir.has_clap_embedding);
    assert_eq!(raw_mir.phrases.len(), 0);

    // Also verify startup MIR backfill bootstraps a legacy track with ANLZ cache while preserving
    // its existing beatgrid.
    let legacy_uuid = TrackId::new();
    let legacy_anlz = write_anlz_cache(state.anlz_cache_dir(), legacy_uuid, &bundle)?;
    let legacy_file = tmp.path().join("legacy_unmounted_missing.wav");
    let mut legacy_meta = make_track_metadata(&legacy_file, "Legacy ANLZ", "DJ", 12_800, 16_000);
    legacy_meta.id = legacy_uuid;
    let mut legacy_upsert = TrackUpsert::from_metadata(legacy_meta);
    legacy_upsert.anlz_dir = Some(legacy_anlz.dir.display().to_string());
    legacy_upsert.analyzed_at = Some(1_700_000_000);
    let legacy_id = state.db().upsert_track(legacy_upsert)?;
    let mut custom_grid = make_regular_grid(12_800, 32)?;
    custom_grid.beat_num_offset = 1;
    state.db().replace_beat_grid(legacy_id, Some(custom_grid))?;

    let (boot_summary, _audio_summary) = state.run_startup_mir_backfill_once()?;
    assert_eq!(boot_summary.updated, 1);
    let legacy_mir = get_track_mir_service(&state, legacy_id)?;
    assert!(legacy_mir.has_mir);
    assert_eq!(legacy_mir.mir_version, 0);
    assert_eq!(
        state
            .db()
            .get_beat_grid(legacy_id)?
            .map(|g| g.beat_num_offset),
        Some(1)
    );

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn audition_blend_full_headless_e2e_v2_telemetry_rewind_update_undo_and_bookmark_restore()
-> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let path_p = tmp.path().join("pre_audition.wav");
    let path_a = tmp.path().join("track_a_128.wav");
    let path_b = tmp.path().join("track_b_123.wav");
    fs::write(&path_p, b"p")?;
    fs::write(&path_a, b"a")?;
    fs::write(&path_b, b"b")?;

    let id_p = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(make_track_metadata(
            &path_p,
            "Pre-Audition Track",
            "Warmup DJ",
            12_600,
            12_000,
        )))?;

    let mut meta_a = make_track_metadata(&path_a, "Peak Roller A", "DJ A", 12_800, 30_000);
    meta_a.key = Some(MusicalKey::Eb); // 5B
    let id_a = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(meta_a))?;

    let mut meta_b = make_track_metadata(&path_b, "Angel Dust B", "PAWSA", 12_300, 30_000);
    meta_b.key = Some(MusicalKey::D); // 10B -> +1 semitone at 130 BPM = 5B (-4.2c)!
    let id_b = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(meta_b))?;

    state
        .db()
        .replace_beat_grid(id_p, Some(make_regular_grid(12_600, 24)?))?;
    state
        .db()
        .replace_beat_grid(id_a, Some(make_regular_grid(12_800, 64)?))?;
    state
        .db()
        .replace_beat_grid(id_b, Some(make_regular_grid(12_300, 64)?))?;

    // 1. Verify dual-mode Key Lock ON vs OFF preview (123 -> 130 BPM snaps 10B -> 5B!).
    let preview = compute_transition_preview_service(
        &state,
        &TransitionPreviewRequestDto {
            track_a_id: id_a,
            track_b_id: id_b,
            target_bpm: Some(130.0),
            style_profile_id: Some("house_marathon".to_owned()),
            recipe_override: None,
        },
    )?;
    assert_eq!(
        preview.compat_key_lock_on.effective_key_camelot.as_deref(),
        Some("10B")
    );
    assert_eq!(
        preview.compat_key_lock_off.effective_key_camelot.as_deref(),
        Some("5B")
    );
    assert!(preview.compat_key_lock_off.feasible);
    assert!(!preview.compat_key_lock_off.in_dead_zone);
    assert_ne!(preview.recipes.len(), 0);
    assert_ne!(preview.curves_a.len(), 0);
    assert_ne!(preview.curves_b.len(), 0);

    // 2. Load Pre-Audition Track P onto Deck A with distinctive playhead/EQ/filter state.
    let pcm_p = Arc::new(synthetic_sine_pcm(44_100, 12.0, 150.0)?);
    state.load_deck_with_pcm(DeckId::A, id_p, pcm_p)?;
    deck_seek_service(&state, DeckIdDto::A, 22_050)?;
    mixer_set_eq_service(&state, DeckIdDto::A, -4.0, 1.5, -2.0)?;
    mixer_set_filter_service(&state, DeckIdDto::A, 0.35)?;
    let _ = state.render_headless_block(256)?;
    let pre_snap = get_telemetry_snapshot_service(&state);
    assert_eq!(pre_snap.deck_a.sample_pos, 22_050);
    assert!((pre_snap.deck_a.eq_low_db - (-4.0)).abs() < 1e-3);
    assert!((pre_snap.deck_a.filter_position - 0.35).abs() < 1e-3);

    // 3. Pre-load Track A/B PCMs for headless testing, then run full Audition Blend lifecycle!
    // First stage audition while Track P is on Deck A -> Bookmark slot 0 captures Track P.
    // To avoid file decode in synthetic test, write valid short WAVs for Track A and Track B.
    write_valid_stereo_wav(&path_a, 44_100, 20.0)?;
    write_valid_stereo_wav(&path_b, 44_100, 20.0)?;

    let blend_recipe = TransitionRecipeDto {
        archetype: TransitionArchetypeDto::HpfWashout,
        transition_mode: TransitionModeDto::BeatmatchedBlend,
        mix_out_bar_a: 2,
        mix_in_bar_b: 0,
        blend_bars: 4,
        bass_swap_offset_bars: Some(2),
        key_lock_b: true,
        target_bpm: 128.0,
        bpm_glide_bars: 0,
        outro_loop_a_bars: None,
        eq_mid_scoop_b_db: 0.0,
        filter_sweep_a: 0.65,
        filter_sweep_b: 0.0,
        overrides: Vec::new(),
        label: Some("HPF Washout Test".to_owned()),
        rationale: None,
    };

    let staged = stage_audition_blend_service(
        &state,
        &StageAuditionRequestDto {
            track_a_id: id_a,
            track_b_id: id_b,
            recipe: blend_recipe.clone(),
            pre_roll_bars: 1,
            style_profile_id: Some("house_marathon".to_owned()),
        },
    )?;
    assert_eq!(staged.status, AuditionStatusDto::Staged);
    assert!(staged.can_restore_previous);
    assert!(staged.deck_a_pre_roll_frame < staged.deck_a_mix_out_frame);

    let playing = play_audition_blend_service(&state)?;
    assert_eq!(playing.status, AuditionStatusDto::Playing);
    assert!(playing.automation_group_id >= 1);

    // Pump headless blocks across the 1-bar pre-roll (~1.875s @ 128 BPM) and past the 2-bar
    // midpoint (~3.75s) to verify Deck B entry, fader crossfade, HPF sweep, AND EQ low swap
    // all animate in the canonical 280 B `ODJT` V2 wire frame!
    let mut saw_animated_fader = false;
    let mut saw_animated_filter = false;
    let mut saw_animated_eq = false;
    let mut saw_deck_b_playing = false;

    for _ in 0..850 {
        let _ = state.render_headless_block(512)?;
        let v2 = state.telemetry_reader().binary_frame_v2();
        assert_eq!(v2.len(), TELEMETRY_BINARY_FRAME_V2_BYTES);
        assert_eq!(&v2[0..4], b"ODJT");
        assert_eq!(u16::from_le_bytes([v2[4], v2[5]]), ODJT_VERSION);
        assert_eq!(u16::from_le_bytes([v2[6], v2[7]]), 280);
        let wire_filter_a = f32::from_le_bytes([v2[132], v2[133], v2[134], v2[135]]);
        let wire_fader_b = f32::from_le_bytes([v2[248], v2[249], v2[250], v2[251]]);
        let wire_eq_low_b = f32::from_le_bytes([v2[232], v2[233], v2[234], v2[235]]);

        let snap = get_telemetry_snapshot_service(&state);
        assert!((wire_filter_a - snap.deck_a.filter_position).abs() < 1e-6);
        assert!((wire_fader_b - snap.deck_b.fader).abs() < 1e-6);
        assert!((wire_eq_low_b - snap.deck_b.eq_low_db).abs() < 1e-6);

        if snap.deck_b.playing {
            saw_deck_b_playing = true;
        }
        if snap.deck_b.fader > 0.05 && snap.deck_a.fader < 0.98 {
            saw_animated_fader = true;
        }
        if snap.deck_a.filter_position > 0.05 {
            saw_animated_filter = true;
        }
        if snap.deck_b.eq_low_db > -10.0 && !snap.deck_b.eq_low_kill && saw_deck_b_playing {
            saw_animated_eq = true;
        }
        if saw_deck_b_playing && saw_animated_fader && saw_animated_filter && saw_animated_eq {
            break;
        }
    }

    assert!(
        saw_deck_b_playing,
        "Deck B should start playing automatically at mix_out_frame"
    );
    assert!(
        saw_animated_fader,
        "Deck A/B channel faders should animate during Audition Blend"
    );
    assert!(
        saw_animated_filter,
        "Deck A HPF filter should animate during HpfWashout Audition Blend"
    );
    assert!(
        saw_animated_eq,
        "Deck B Low EQ should unkill/swap across the blend midpoint in 280 B V2 telemetry"
    );

    // Verify manual Take Over on Deck A filter emits ParamTakenOver and preempts filter ramp.
    mixer_set_filter_service(&state, DeckIdDto::A, -0.4)?;
    let _ = state.render_headless_block(256)?;
    let takeover_events = state.drain_audition_events();
    assert!(takeover_events.iter().any(|ev| matches!(
        ev,
        AuditionStateEvent::ParamTakenOver {
            deck: DeckIdDto::A,
            param: DeckAutomationParamDto::Filter,
            ..
        }
    )));
    let snap_after_takeover = get_telemetry_snapshot_service(&state);
    assert!((snap_after_takeover.deck_a.filter_position - (-0.4)).abs() < 1e-3);

    // Test deck_sync_phase_service command path cleanly.
    deck_sync_phase_service(&state, DeckIdDto::B)?;
    let _ = state.render_headless_block(128)?;
    assert!(get_telemetry_snapshot_service(&state).deck_b.sync_locked);

    // 4. Rewind audition blend back to pre-roll and replay.
    let rewound = rewind_audition_blend_service(&state, Some(1))?;
    assert_eq!(rewound.status, AuditionStatusDto::Playing);
    assert!(rewound.automation_group_id > playing.automation_group_id);
    let _ = state.render_headless_block(256)?;

    // 5. Live-update audition recipe to VocalMidScoop without losing Bookmark slot 0, and drive
    // it to natural completion to verify `AuditionStateEvent::BlendCompleted` on `automation_sequence` delta!
    let mut updated_recipe = blend_recipe;
    updated_recipe.archetype = TransitionArchetypeDto::VocalMidScoop;
    updated_recipe.blend_bars = 2;
    updated_recipe.bass_swap_offset_bars = Some(1);
    updated_recipe.eq_mid_scoop_b_db = -12.0;
    updated_recipe.filter_sweep_a = 0.0;
    let updated_session = update_audition_recipe_service(&state, &updated_recipe)?;
    assert_eq!(updated_session.status, AuditionStatusDto::Playing);
    assert_eq!(
        updated_session.recipe.archetype,
        TransitionArchetypeDto::VocalMidScoop
    );

    let mut prev_rt_snap = state.telemetry_reader().snapshot();
    let mut saw_completed_event = false;
    for _ in 0..900 {
        let _ = state.render_headless_block(512)?;
        let curr_rt_snap = state.telemetry_reader().snapshot();
        let events = collect_audition_events_for_tick(
            &state.audition_arc(),
            &state.pending_audition_events_arc(),
            Some(&prev_rt_snap),
            &curr_rt_snap,
        );
        if events.iter().any(|ev| {
            matches!(
                ev,
                AuditionStateEvent::BlendCompleted {
                    automation_group_id,
                    ..
                } if *automation_group_id == updated_session.automation_group_id
            )
        }) {
            saw_completed_event = true;
            break;
        }
        prev_rt_snap = curr_rt_snap;
    }
    assert!(
        saw_completed_event,
        "expected BlendCompleted event once all ramps finish on RT thread"
    );

    // Re-arm once more so we also verify Esc abort on an active group.
    let rearmed = rewind_audition_blend_service(&state, Some(1))?;
    assert_eq!(rearmed.status, AuditionStatusDto::Playing);
    let _ = state.render_headless_block(256)?;

    // 6. Esc abort cancels active automation while preserving monitor duck.
    let cancelled = abort_automation_service(&state, None)?;
    assert!(cancelled >= 1);
    let _ = state.render_headless_block(256)?;
    assert_eq!(
        get_telemetry_snapshot_service(&state).active_automation_group,
        0
    );

    // 7. Cmd+Z undo pops UI metadata + RT 32-slot undo ring.
    let undo_res = undo_last_automation_service(&state)?;
    assert!(undo_res.undone);
    assert!(undo_res.label.is_some());
    let _ = state.render_headless_block(256)?;

    // 8. Exit audition with restore_decks = true -> restores Track P & Bookmark slot 0!
    exit_audition_blend_service(&state, true)?;
    let _ = state.render_headless_block(256)?;

    let restored_a = state
        .get_loaded_deck(DeckId::A)?
        .ok_or("Track P should be restored on Deck A")?;
    assert_eq!(restored_a.db_track_id, id_p);
    assert!(state.get_loaded_deck(DeckId::B)?.is_none());

    let restored_snap = get_telemetry_snapshot_service(&state);
    assert_eq!(restored_snap.deck_a.sample_pos, 22_050);
    assert!((restored_snap.deck_a.eq_low_db - (-4.0)).abs() < 1e-3);
    assert!((restored_snap.deck_a.filter_position - 0.35).abs() < 1e-3);

    // Confirm V1 fallback frame constant still matches 152 B.
    assert_eq!(
        state.telemetry_reader().binary_frame().len(),
        TELEMETRY_V1_FRAME_BYTES
    );
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn preview_and_confirm_bake_cues_enforces_active_loop_collision_and_cdj3000_caps() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let path_a = tmp.path().join("bake_a.wav");
    let path_b = tmp.path().join("bake_b.wav");
    fs::write(&path_a, b"a")?;
    fs::write(&path_b, b"b")?;

    let id_a = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(make_track_metadata(
            &path_a,
            "Bake Track A",
            "DJ A",
            12_800,
            60_000,
        )))?;
    let id_b = state
        .db()
        .upsert_track(TrackUpsert::from_metadata(make_track_metadata(
            &path_b,
            "Bake Track B",
            "DJ B",
            12_800,
            60_000,
        )))?;
    state
        .db()
        .replace_beat_grid(id_a, Some(make_regular_grid(12_800, 128)?))?;
    state
        .db()
        .replace_beat_grid(id_b, Some(make_regular_grid(12_800, 128)?))?;

    // Seed an existing Active Loop on Track A so baking an OutroActiveLoop triggers a collision!
    let _ = upsert_cue_service(
        &state,
        id_a,
        CueInputDto {
            slot: CueSlotDto::Memory,
            is_active_loop: true,
            in_time_ms: 40_000,
            in_time_us: 0,
            out_time_ms: Some(44_000),
            out_time_us: 0,
            color: None,
            comment: "Existing Active Loop".to_owned(),
            loop_fraction: Some(LoopFractionDto {
                numerator: 8,
                denominator: 1,
            }),
        },
    )?;

    // Seed Hot Cue Pad A (0) on Track B to trigger HotCueSlotOverwrite + relocation to Pad B (1).
    let _ = upsert_cue_service(
        &state,
        id_b,
        CueInputDto {
            slot: CueSlotDto::Hot { index: 0 },
            is_active_loop: false,
            in_time_ms: 1_000,
            in_time_us: 0,
            out_time_ms: None,
            out_time_us: 0,
            color: None,
            comment: "Existing Pad A".to_owned(),
            loop_fraction: None,
        },
    )?;

    // Load both tracks onto Decks A & B to confirm live hot-swap after bake.
    let pcm = Arc::new(synthetic_sine_pcm(44_100, 4.0, 220.0)?);
    state.load_deck_with_pcm(DeckId::A, id_a, Arc::clone(&pcm))?;
    state.load_deck_with_pcm(DeckId::B, id_b, pcm)?;

    let recipe = TransitionRecipeDto {
        archetype: TransitionArchetypeDto::OutroActiveLoop,
        transition_mode: TransitionModeDto::LoopBridge,
        mix_out_bar_a: 8,
        mix_in_bar_b: 0,
        blend_bars: 8,
        bass_swap_offset_bars: Some(4),
        key_lock_b: true,
        target_bpm: 128.0,
        bpm_glide_bars: 0,
        outro_loop_a_bars: Some(4),
        eq_mid_scoop_b_db: 0.0,
        filter_sweep_a: 0.0,
        filter_sweep_b: 0.0,
        overrides: Vec::new(),
        label: None,
        rationale: None,
    };

    let preview = preview_bake_cues_service(
        &state,
        &BakeCuesRequestDto {
            target: BakeCuesTargetDto::TransitionPair {
                track_a_id: id_a,
                track_b_id: id_b,
                recipe: recipe.clone(),
            },
            hardware_profile: HardwareTargetProfileDto::Cdj3000,
        },
    )?;

    assert_eq!(preview.hardware_profile, HardwareTargetProfileDto::Cdj3000);
    assert_eq!(preview.tracks.len(), 2);

    let plan_a = &preview.tracks[0];
    assert_eq!(plan_a.track_id, id_a);
    assert_eq!(plan_a.active_loop_used, 1);
    assert_eq!(plan_a.active_loop_cap, 1);
    assert_eq!(plan_a.memory_cap, 10);
    assert_eq!(plan_a.hot_cap, 8);
    assert!(plan_a.existing_active_loop.is_some());
    assert!(plan_a.has_conflicts);

    let active_collision = plan_a
        .items
        .iter()
        .find(|i| matches!(i.status, BakeItemStatusDto::ActiveLoopCollision { .. }))
        .ok_or("expected ActiveLoopCollision on Track A")?;
    assert!(
        active_collision
            .allowed_resolutions
            .contains(&BakeResolutionDto::DowngradeToMemoryLoop)
    );
    assert!(
        active_collision
            .allowed_resolutions
            .contains(&BakeResolutionDto::ReplaceExisting)
    );

    // Confirm baking with DowngradeToMemoryLoop on Track A (preserves existing Active Loop).
    let commit = confirm_bake_cues_service(
        &state,
        &ConfirmBakeCuesRequestDto {
            preview_id: preview.preview_id,
            resolutions: vec![TrackBakeResolutionDto {
                track_id: id_a,
                item_decisions: vec![BakeItemDecisionDto {
                    item_id: active_collision.item_id.clone(),
                    resolution: BakeResolutionDto::DowngradeToMemoryLoop,
                }],
            }],
        },
    )?;

    assert!(commit.cues_written >= 2);
    assert_eq!(commit.cues_downgraded, 1);
    assert!(commit.updated_track_ids.contains(&id_a));
    assert!(commit.updated_track_ids.contains(&id_b));

    // Verify Track A still obeys CDJ-3000 hard invariant: <= 1 Active Loop!
    let cues_a = state.db().get_track_cues(id_a)?;
    assert_eq!(cues_a.iter().filter(|c| c.cue.is_active_loop).count(), 1);
    assert_eq!(cues_a.len(), 2);

    // Verify live Deck A received the newly baked cue!
    let live_a = state
        .get_loaded_deck(DeckId::A)?
        .ok_or("Deck A should remain loaded")?;
    assert_eq!(live_a.track_data.cues.len(), 2);

    // Now test CDJ-3000 8-Hot-Cue cap: fill all 8 pads (0..8) on Track B and preview BassSwap
    // (which proposes Hot Cue Pad A for the swap pivot).
    for pad in 1..8_u8 {
        let _ = upsert_cue_service(
            &state,
            id_b,
            CueInputDto {
                slot: CueSlotDto::Hot { index: pad },
                is_active_loop: false,
                in_time_ms: 2_000 + u32::from(pad) * 1_000,
                in_time_us: 0,
                out_time_ms: None,
                out_time_us: 0,
                color: None,
                comment: format!("Pad {pad}"),
                loop_fraction: None,
            },
        )?;
    }

    let mut bass_swap = recipe;
    bass_swap.archetype = TransitionArchetypeDto::BassSwap;
    bass_swap.outro_loop_a_bars = None;
    let cap_preview = preview_bake_cues_service(
        &state,
        &BakeCuesRequestDto {
            target: BakeCuesTargetDto::TransitionPair {
                track_a_id: id_a,
                track_b_id: id_b,
                recipe: bass_swap,
            },
            hardware_profile: HardwareTargetProfileDto::Cdj3000,
        },
    )?;
    let plan_b_full = &cap_preview.tracks[1];
    assert_eq!(plan_b_full.hot_used, 8);
    assert_eq!(plan_b_full.hot_cap, 8);
    let hot_conflict = plan_b_full
        .items
        .iter()
        .find(|i| matches!(i.status, BakeItemStatusDto::HotCueSlotOverwrite { .. }))
        .ok_or("expected HotCueSlotOverwrite when all 8 CDJ-3000 pads are full")?;
    assert_eq!(hot_conflict.suggested_free_hot_slot, None);
    assert_eq!(hot_conflict.default_resolution, BakeResolutionDto::Skip);

    // Attempting `Apply` on a conflicting item must fail cleanly without mutating DB.
    let bad_commit = confirm_bake_cues_service(
        &state,
        &ConfirmBakeCuesRequestDto {
            preview_id: cap_preview.preview_id,
            resolutions: vec![TrackBakeResolutionDto {
                track_id: id_b,
                item_decisions: vec![BakeItemDecisionDto {
                    item_id: hot_conflict.item_id.clone(),
                    resolution: BakeResolutionDto::Apply,
                }],
            }],
        },
    );
    assert!(bad_commit.is_err());

    Ok(())
}
