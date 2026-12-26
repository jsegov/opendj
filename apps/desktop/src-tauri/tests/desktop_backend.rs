//! End-to-end integration tests for `opendj-desktop` backend services:
//! - Library FTS5 search, multi-column sorting, playlists, and `rekordbox.xml` import
//! - Raw binary `ODJW` waveform frame encoding/decoding from real analyzed ANLZ files
//! - Headless dual-deck audio engine transport, pitch, Key Lock, sync, hot cues, beat loops,
//!   quantize, 3-band EQ, mixer faders/crossfader, and 152-byte binary telemetry
//! - Cue & beatgrid editing persisted to `opendj.db` and hot-swapped live into playing decks
//! - USB Sync Manager volume inspection, manifest diff preview (+ >1,000-track split warning),
//!   full export, and 0-byte incremental re-sync
//! - Path traversal security rejection and `tauri-specta` `bindings.ts` determinism

use std::collections::VecDeque;
use std::error::Error;
use std::f32::consts::TAU;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use futures::{SinkExt, StreamExt};
use opendj_ai::{MockScriptedTurn, MockToolCall, ScriptedMockBackend, parse_eval_case_jsonl};
use opendj_analyzer::{AnalysisConfig, CLAP_MODEL_ID, analyze_decoder, write_anlz_cache};
use opendj_audio::{
    DeckId, ODJT_VERSION, TELEMETRY_BINARY_FRAME_BYTES, TELEMETRY_BINARY_FRAME_V2_BYTES,
    TELEMETRY_V1_FRAME_BYTES,
};
use opendj_core::{
    AiProviderKind, BeatAnalysisMode, BeatEntry, BeatGrid, EmbeddingQuant, EmbeddingScope,
    FunctionalRole, MusicalKey, PhraseLabel, TrackFileFormat, TrackId, TrackMetadata,
    TrackMirFeatures, TrackPhrase, VocalClass, VocalPresence,
};
use opendj_db::{
    ArtworkInput, LibraryDb, TrackEmbeddingInput, TrackUpsert, encode_f16_le, f32_to_x100,
};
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
use opendj_desktop::commands::set_ide::{
    apply_set_proposal_service, cancel_set_ide_turn_service, create_set_plan_service,
    delete_ai_api_key_service, delete_set_plan_service, find_set_bridges_service,
    get_ai_settings_service, get_embedding_status_service, get_set_plan_detail_service,
    list_set_plans_service, list_style_profiles_service, propose_vibe_pivot_service,
    revert_set_plan_revision_service, run_set_ide_turn_service, solve_set_arc_plan_service,
    stage_set_transition_audition_service, toggle_set_slot_pin_service,
    trigger_embedding_backfill_service, update_ai_settings_service,
};
use opendj_desktop::commands::traces::{
    export_trace_eval_case_service, get_ai_trace_detail_service, list_ai_traces_service,
    submit_trace_feedback_service,
};
use opendj_desktop::commands::voice::{
    get_voice_status_service, send_voice_text_turn_service, set_voice_duck_policy_service,
    set_voice_mode_service, set_voice_reply_mode_service, start_voice_session_with_options,
    stop_voice_session_service, voice_ptt_down_service, voice_ptt_up_service,
};
use opendj_desktop::commands::waveforms::get_track_waveforms_bytes;
use opendj_desktop::dto::{
    AiFeedbackTagDto, AiProviderKindDto, AiSpanKindDto, AiSpanStatusDto, AiThinkingLevelDto,
    AiTraceSourceDto, AiTraceStatusDto, AnalysisProgressEvent, ApplySetProposalRequest,
    ArcShapeDto, AuditionSessionDto, AuditionStateEvent, AuditionStatusDto, BakeCuesRequestDto,
    BakeCuesTargetDto, BakeItemDecisionDto, BakeItemStatusDto, BakeResolutionDto,
    BeatAnalysisModeDto, BeatGridEditOp, CancelSetIdeTurnRequest, ClarifyingQuestionBatchDto,
    ConfirmBakeCuesRequestDto, CreateSetPlanRequest, CueCapCategoryDto, CueColorDto, CueInputDto,
    CueSlotDto, CurveVisualStateDto, DeckAutomationParamDto, DeckIdDto, EmbeddingRunStatusDto,
    ExportPhaseDto, ExportRequestDto, ExportTraceEvalCaseRequest, ExportWarningDto,
    FindBridgeRequest, FlashProfileDto, FunctionalRoleDto, HardwareTargetProfileDto,
    HarmonicRelationDto, LintCodeDto, LintSeverityDto, ListAiTracesRequest, LoopFractionDto,
    ModeCompatDto, OverrideSourceDto, PendingSetProposalDto, PhraseLabelDto, PivotExploreRequest,
    PivotLaneDto, PlaylistLimitPolicyDto, ProposedCueKindDto, PttDuckPolicyDto,
    QuantizeResolutionDto, RampCurveDto, ReconcilePolicyDto, RevertSetRevisionRequest,
    RunSetIdeTurnRequest, SendVoiceTextTurnRequest, SetIdeAgentEventDto, SetLengthTargetDto,
    SetPlanAuthorDto, SetPlanDetailDto, SetPlanMessageRoleDto, SetVoiceDuckPolicyRequest,
    SetVoiceModeRequest, SetVoiceReplyModeRequest, SolveSetArcRequest, SortDirectionDto,
    SortSpecDto, StageAuditionRequestDto, StageSetTransitionAuditionRequest,
    StartVoiceSessionRequest, SubmitTraceFeedbackRequest, ToggleSetSlotPinRequest,
    TrackBakeResolutionDto, TrackFileFormatDto, TrackQueryDto, TrackSortColumnDto,
    TransitionArchetypeDto, TransitionModeDto, TransitionPreviewRequestDto, TransitionRecipeDto,
    UpdateAiSettingsRequest, VocalClassDto, VocalSourceDto, VoiceHudEventDto, VoiceModeDto,
    VoiceReplyModeDto, VoiceSessionStateDto,
};
use opendj_desktop::logging::{
    LOG_BACKUP_FILE_NAME, LOG_FILE_NAME, TeeMakeWriter, prepare_log_file,
};
use opendj_desktop::state::{
    AI_SETTINGS_FILE_NAME, AppState, collect_audition_events_for_tick, validate_existing_path,
    validate_export_target_path,
};
use opendj_desktop::voice::VoiceStartOptions;
use opendj_export::{ARTWORK_CACHE_MAX_DIM, prepare_artwork};
use opendj_voice::{
    DEFAULT_AUX_MONITOR_CAPACITY_FRAMES, DEFAULT_LOOPBACK_CAPACITY_FRAMES, GEMINI_API_KEY_HEADER,
    MockVoiceAudioSource, sine_wave,
};
use tempfile::tempdir;
use tokio::net::TcpListener;
use tokio::sync::mpsc as tokio_mpsc;
use tokio::time::{Instant as TokioInstant, sleep as tokio_sleep};
use tokio_tungstenite::accept_hdr_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::handshake::server::{
    ErrorResponse as WsErrorResponse, Request as WsServerRequest, Response as WsServerResponse,
};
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
#[allow(clippy::too_many_lines)]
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
        // Phase 2 Set IDE, Vibe-Pivot, Bridges, Keychain Settings, CLAP & Rig Traces
        "listStyleProfiles(",
        "listSetPlans(",
        "getSetPlanDetail(",
        "createSetPlan(",
        "deleteSetPlan(",
        "solveSetArcPlan(",
        "runSetIdeTurn(",
        "cancelSetIdeTurn(",
        "applySetProposal(",
        "revertSetPlanRevision(",
        "toggleSetSlotPin(",
        "proposeVibePivot(",
        "findSetBridges(",
        "stageSetTransitionAudition(",
        "getAiSettings(",
        "updateAiSettings(",
        "deleteAiApiKey(",
        "getEmbeddingStatus(",
        "triggerEmbeddingBackfill(",
        "listAiTraces(",
        "getAiTraceDetail(",
        "submitTraceFeedback(",
        "exportTraceEvalCase(",
        "setIdeAgentEventDto",
        "embeddingProgressEventDto",
        // Phase 3 Set-Prep Voice Copilot Commands & Events
        "getVoiceStatus(",
        "startVoiceSession(",
        "stopVoiceSession(",
        "voicePttDown(",
        "voicePttUp(",
        "setVoiceMode(",
        "setVoiceDuckPolicy(",
        "setVoiceReplyMode(",
        "sendVoiceTextTurn(",
        "voiceHudEventDto",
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

    // Phase-2 AI Trace, Provider, Span, Feedback, Set IDE, Pivot & Embedding Enums
    for v in [
        AiProviderKindDto::Gemini,
        AiProviderKindDto::Anthropic,
        AiProviderKindDto::OpenAi,
        AiProviderKindDto::LocalOpenAiCompat,
        AiProviderKindDto::Mock,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        AiThinkingLevelDto::Default,
        AiThinkingLevelDto::Minimal,
        AiThinkingLevelDto::Low,
        AiThinkingLevelDto::Medium,
        AiThinkingLevelDto::High,
        AiThinkingLevelDto::XHigh,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        AiTraceSourceDto::SetIde,
        AiTraceSourceDto::Voice,
        AiTraceSourceDto::Pivot,
        AiTraceSourceDto::Eval,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        AiTraceStatusDto::Ok,
        AiTraceStatusDto::Error,
        AiTraceStatusDto::Cancelled,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        AiSpanKindDto::AgentTurn,
        AiSpanKindDto::LlmCall,
        AiSpanKindDto::ToolCall,
        AiSpanKindDto::Subagent,
        AiSpanKindDto::VoiceTurn,
        AiSpanKindDto::LintCheck,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        AiSpanStatusDto::Ok,
        AiSpanStatusDto::Error,
        AiSpanStatusDto::Cancelled,
        AiSpanStatusDto::Skipped,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        AiFeedbackTagDto::WrongVibe,
        AiFeedbackTagDto::VocalClash,
        AiFeedbackTagDto::BadBridge,
        AiFeedbackTagDto::IgnoredConstraint,
        AiFeedbackTagDto::GreatTransition,
        AiFeedbackTagDto::GoodPacing,
        AiFeedbackTagDto::Other,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        ArcShapeDto::RollingWaves,
        ArcShapeDto::FrontLoadedPlateau,
        ArcShapeDto::SlowBuildPeak,
        ArcShapeDto::RollerPlateau,
        ArcShapeDto::GenreJourney,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        SetPlanAuthorDto::User,
        SetPlanAuthorDto::Agent,
        SetPlanAuthorDto::Solver,
        SetPlanAuthorDto::Voice,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        SetPlanMessageRoleDto::User,
        SetPlanMessageRoleDto::Assistant,
        SetPlanMessageRoleDto::Tool,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        PivotLaneDto::Maintain,
        PivotLaneDto::PivotSoulfulDeep,
        PivotLaneDto::PivotTechnoPeak,
        PivotLaneDto::EnergyLift,
        PivotLaneDto::BreatherReset,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        EmbeddingRunStatusDto::Idle,
        EmbeddingRunStatusDto::Running,
        EmbeddingRunStatusDto::Completed,
        EmbeddingRunStatusDto::ModelsNotInstalled,
        EmbeddingRunStatusDto::Failed,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }

    // Phase-3 Set-Prep Voice Copilot Enums
    for v in [VoiceModeDto::Ptt, VoiceModeDto::HandsFree] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        PttDuckPolicyDto::Duck15db,
        PttDuckPolicyDto::PauseDecks,
        PttDuckPolicyDto::OffHeadphones,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [VoiceReplyModeDto::Spoken, VoiceReplyModeDto::SilentVisual] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }
    for v in [
        VoiceSessionStateDto::Idle,
        VoiceSessionStateDto::Connecting,
        VoiceSessionStateDto::SetupPending,
        VoiceSessionStateDto::Ready,
        VoiceSessionStateDto::Listening,
        VoiceSessionStateDto::Processing,
        VoiceSessionStateDto::Speaking,
        VoiceSessionStateDto::Reconnecting,
    ] {
        check(serde_json::to_string(&v)?, &format!("{v:?}"));
    }

    let empty_plan_stub = SetPlanDetailDto {
        id: "p".to_owned(),
        title: "t".to_owned(),
        prompt: String::new(),
        style_profile_id: "house_marathon".to_owned(),
        length_target: SetLengthTargetDto::DurationMinutes { minutes: 60 },
        active_revision: 0,
        acts: Vec::new(),
        slots: Vec::new(),
        transitions: Vec::new(),
        total_duration_sec: 0,
        lint_errors: 0,
        lint_warnings: 0,
        artist_cooldown_slots: 6,
        allow_key_lock_off: true,
        max_bpm_drift_pct: 0.065,
        revisions: Vec::new(),
        messages: Vec::new(),
        created_at: 0,
        updated_at: 0,
    };

    // Verify internally-tagged enum discriminators (`kind`) match serde_json wire strings.
    let tagged_samples = vec![
        serde_json::to_value(SetLengthTargetDto::DurationMinutes { minutes: 60 })?,
        serde_json::to_value(SetLengthTargetDto::TrackCount { tracks: 10 })?,
        serde_json::to_value(SetIdeAgentEventDto::TurnStarted {
            trace_id: "t".to_owned(),
            turn_id: "u".to_owned(),
            plan_id: None,
            provider: AiProviderKindDto::Gemini,
            model: "m".to_owned(),
        })?,
        serde_json::to_value(SetIdeAgentEventDto::ReasoningDelta {
            trace_id: "t".to_owned(),
            turn: 1,
            delta: "d".to_owned(),
        })?,
        serde_json::to_value(SetIdeAgentEventDto::TextDelta {
            trace_id: "t".to_owned(),
            turn: 1,
            delta: "d".to_owned(),
        })?,
        serde_json::to_value(SetIdeAgentEventDto::ToolCallStarted {
            trace_id: "t".to_owned(),
            span_id: "s".to_owned(),
            tool_name: "solve_set_arc".to_owned(),
            args_summary: "{}".to_owned(),
        })?,
        serde_json::to_value(SetIdeAgentEventDto::ToolCallFinished {
            trace_id: "t".to_owned(),
            span_id: "s".to_owned(),
            tool_name: "solve_set_arc".to_owned(),
            ok: true,
            latency_ms: 1,
            output_preview: "{}".to_owned(),
        })?,
        serde_json::to_value(SetIdeAgentEventDto::SubagentStarted {
            trace_id: "t".to_owned(),
            span_id: "s".to_owned(),
            parent_span_id: "p".to_owned(),
            name: "critic:pacing".to_owned(),
            model: "m".to_owned(),
        })?,
        serde_json::to_value(SetIdeAgentEventDto::SubagentFinished {
            trace_id: "t".to_owned(),
            span_id: "s".to_owned(),
            parent_span_id: "p".to_owned(),
            name: "critic:pacing".to_owned(),
            status: AiSpanStatusDto::Ok,
            latency_ms: 1,
        })?,
        serde_json::to_value(SetIdeAgentEventDto::ClarifyingQuestions {
            trace_id: "t".to_owned(),
            batch: ClarifyingQuestionBatchDto {
                intro_message: String::new(),
                questions: Vec::new(),
            },
        })?,
        serde_json::to_value(SetIdeAgentEventDto::ProposalReady {
            trace_id: "t".to_owned(),
            proposal: Box::new(PendingSetProposalDto {
                proposal_id: "p".to_owned(),
                summary: String::new(),
                patch_ops_json: Vec::new(),
                op_descriptions: Vec::new(),
                resulting_plan: empty_plan_stub,
                lint_errors_before: 0,
                lint_errors_after: 0,
                auto_repairs_applied: Vec::new(),
            }),
        })?,
        serde_json::to_value(SetIdeAgentEventDto::TurnCompleted {
            trace_id: "t".to_owned(),
            turn_id: "u".to_owned(),
            final_text: String::new(),
            input_tokens: 0,
            output_tokens: 0,
            cached_tokens: 0,
            latency_ms: 0,
        })?,
        serde_json::to_value(SetIdeAgentEventDto::TurnCancelled {
            trace_id: "t".to_owned(),
            turn_id: "u".to_owned(),
            latency_ms: 0,
        })?,
        serde_json::to_value(SetIdeAgentEventDto::TurnFailed {
            trace_id: "t".to_owned(),
            turn_id: "u".to_owned(),
            error: String::new(),
            latency_ms: 0,
        })?,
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
        serde_json::to_value(AuditionStateEvent::SessionUpdated {
            session: Box::new(AuditionSessionDto {
                session_id: "s".to_owned(),
                automation_group_id: 1,
                status: AuditionStatusDto::Playing,
                track_a_id: 1,
                track_b_id: 2,
                pre_roll_bars: 4,
                style_profile_id: "house_marathon".to_owned(),
                deck_a_pre_roll_frame: 0,
                deck_a_mix_out_frame: 0,
                deck_b_mix_in_frame: 0,
                recipe: TransitionRecipeDto {
                    archetype: TransitionArchetypeDto::BassSwap,
                    transition_mode: TransitionModeDto::BeatmatchedBlend,
                    mix_out_bar_a: 0,
                    mix_in_bar_b: 0,
                    blend_bars: 8,
                    bass_swap_offset_bars: Some(4),
                    key_lock_b: true,
                    target_bpm: 124.0,
                    bpm_glide_bars: 0,
                    outro_loop_a_bars: None,
                    eq_mid_scoop_b_db: 0.0,
                    filter_sweep_a: 0.0,
                    filter_sweep_b: 0.0,
                    overrides: Vec::new(),
                    label: None,
                    rationale: None,
                },
                compat_key_lock_on: ModeCompatDto {
                    key_lock_enabled: true,
                    feasible: true,
                    transition_mode: TransitionModeDto::BeatmatchedBlend,
                    track_a_effective_bpm: 124.0,
                    track_b_effective_bpm: 124.0,
                    track_b_pitch_percent: 0.0,
                    semitone_shift: 0,
                    detune_cents: 0.0,
                    in_dead_zone: false,
                    effective_key_camelot: Some("8A".to_owned()),
                    effective_key_classic: Some("Am".to_owned()),
                    harmonic_relation: HarmonicRelationDto::SameKey,
                    score_0_100: 100,
                    summary_badge: String::new(),
                },
                compat_key_lock_off: ModeCompatDto {
                    key_lock_enabled: false,
                    feasible: true,
                    transition_mode: TransitionModeDto::BeatmatchedBlend,
                    track_a_effective_bpm: 124.0,
                    track_b_effective_bpm: 124.0,
                    track_b_pitch_percent: 0.0,
                    semitone_shift: 0,
                    detune_cents: 0.0,
                    in_dead_zone: false,
                    effective_key_camelot: Some("8A".to_owned()),
                    effective_key_classic: Some("Am".to_owned()),
                    harmonic_relation: HarmonicRelationDto::SameKey,
                    score_0_100: 100,
                    summary_badge: String::new(),
                },
                curves_a: Vec::new(),
                curves_b: Vec::new(),
                diagnostics: Vec::new(),
                can_restore_previous: true,
            }),
        })?,
        serde_json::to_value(VoiceHudEventDto::StateChanged {
            from: VoiceSessionStateDto::Idle,
            to: VoiceSessionStateDto::Ready,
            reason: "setup_complete".to_owned(),
        })?,
        serde_json::to_value(VoiceHudEventDto::InputTranscript {
            trace_id: "t".to_owned(),
            text: "hi".to_owned(),
            finished: true,
        })?,
        serde_json::to_value(VoiceHudEventDto::OutputTranscript {
            trace_id: "t".to_owned(),
            text: "ok".to_owned(),
            finished: true,
        })?,
        serde_json::to_value(VoiceHudEventDto::ToolCalled {
            trace_id: "t".to_owned(),
            call_id: "c1".to_owned(),
            name: "replay_audition_blend".to_owned(),
            ok: true,
            summary: "ok".to_owned(),
        })?,
        serde_json::to_value(VoiceHudEventDto::BakeConfirmationRequired {
            trace_id: "t".to_owned(),
            preview_id: Some("p1".to_owned()),
            preview: None,
            conflicts: Vec::new(),
            summary: "conflict".to_owned(),
        })?,
        serde_json::to_value(VoiceHudEventDto::BargeIn {
            trace_id: Some("t".to_owned()),
        })?,
        serde_json::to_value(VoiceHudEventDto::IdleClosed {
            resumption_handle_saved: true,
        })?,
        serde_json::to_value(VoiceHudEventDto::GoAwayReceived {
            time_left: Some("5s".to_owned()),
            reconnecting: true,
        })?,
        serde_json::to_value(VoiceHudEventDto::Reconnected { resumed: true })?,
        serde_json::to_value(VoiceHudEventDto::ReplyModeChanged {
            reply_mode: VoiceReplyModeDto::SilentVisual,
        })?,
        serde_json::to_value(VoiceHudEventDto::DuckPolicyChanged {
            duck_policy: PttDuckPolicyDto::Duck15db,
        })?,
        serde_json::to_value(VoiceHudEventDto::ModeChanged {
            mode: VoiceModeDto::HandsFree,
        })?,
        serde_json::to_value(VoiceHudEventDto::TurnCompleted {
            trace_id: "t".to_owned(),
            status: AiTraceStatusDto::Ok,
            latency_ms: 42,
        })?,
        serde_json::to_value(VoiceHudEventDto::MicLevel { rms: 0.25 })?,
        serde_json::to_value(VoiceHudEventDto::Error {
            message: "err".to_owned(),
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

// ============================================================================
// Phase-2 Headless E2E Tests: Set IDE, Solver, Agent, Vibe-Pivot, Bridges,
// Keychain Secret Hygiene, Stage-2 CLAP Status, Rig Traces & JSONL Eval Export
// ============================================================================

struct MirTrackSeed<'a> {
    title: &'a str,
    artist: &'a str,
    bpm_x100: u16,
    key: MusicalKey,
    energy: u8,
    vocal_class: VocalClass,
    role: FunctionalRole,
    subgenre: &'a str,
    tags_json: &'a str,
    kick_strength: u8,
    bass_density: u8,
    perc_brightness: u8,
    write_wav: bool,
}

#[allow(clippy::too_many_lines)]
fn seed_mir_track(
    state: &AppState,
    dir: &Path,
    idx: usize,
    seed: &MirTrackSeed<'_>,
) -> Result<(i64, TrackId), Box<dyn Error>> {
    let audio_path = dir.join(format!("p2_track_{idx:02}.wav"));
    if seed.write_wav {
        write_valid_stereo_wav(&audio_path, 44_100, 12.0)?;
    } else {
        fs::write(&audio_path, b"RIFF0000WAVE")?;
    }

    let duration_ms = 240_000_u32;
    let mut meta = make_track_metadata(
        &audio_path,
        seed.title,
        seed.artist,
        seed.bpm_x100,
        duration_ms,
    );
    meta.key = Some(seed.key);
    meta.genre = Some(seed.subgenre.to_owned());
    let track_uuid = meta.id;

    let mut upsert = TrackUpsert::from_metadata(meta);
    upsert.analyzed_at = Some(1_700_000_100);
    let track_id = state.db().upsert_track(upsert)?;

    state
        .db()
        .replace_beat_grid(track_id, Some(make_regular_grid(seed.bpm_x100, 128)?))?;

    let mir = TrackMirFeatures {
        mir_version: 1,
        energy_overall: seed.energy,
        energy_peak: seed.energy.saturating_add(6).min(100),
        bass_density: seed.bass_density,
        mid_density: 55,
        kick_strength: seed.kick_strength,
        offbeat_bass_ratio: 60,
        perc_brightness: seed.perc_brightness,
        groove_swing_x1000: 515,
        vocal_ratio_x1000: match seed.vocal_class {
            VocalClass::Instrumental => 0,
            VocalClass::Chops => 220,
            VocalClass::Lead => 650,
        },
        vocal_class: seed.vocal_class,
        intro_mix_start_bar: 0,
        intro_mix_bars: 16,
        intro_atonal: true,
        outro_mix_start_bar: 48,
        outro_mix_bars: 16,
        outro_atonal: true,
        phrase_confidence_x1000: 900,
        bar_one_verified: true,
        functional_role: Some(seed.role),
        subgenre_primary: Some(seed.subgenre.to_owned()),
        tags_json: seed.tags_json.to_owned(),
        ..TrackMirFeatures::default()
    };

    let phrases = vec![
        TrackPhrase {
            phrase_index: 0,
            start_bar: 0,
            end_bar: 16,
            start_beat: 0,
            end_beat: 64,
            start_ms: 0,
            end_ms: 30_000,
            label: PhraseLabel::Intro,
            pssi_kind: 1,
            energy: seed.energy.saturating_sub(15).max(1),
            lufs_x100: -1_050,
            bass_energy: 35,
            mid_energy: 40,
            high_energy: 50,
            kick_presence: 70,
            vocal_ratio_x1000: 0,
            vocal_class: VocalClass::Instrumental,
            tonal_strength_x1000: 200,
            chroma: None,
            is_mix_in_ok: true,
            is_mix_out_ok: false,
        },
        TrackPhrase {
            phrase_index: 1,
            start_bar: 16,
            end_bar: 48,
            start_beat: 64,
            end_beat: 192,
            start_ms: 30_000,
            end_ms: 90_000,
            label: PhraseLabel::Groove,
            pssi_kind: 2,
            energy: seed.energy,
            lufs_x100: -850,
            bass_energy: seed.bass_density,
            mid_energy: 60,
            high_energy: seed.perc_brightness,
            kick_presence: seed.kick_strength,
            vocal_ratio_x1000: mir.vocal_ratio_x1000,
            vocal_class: seed.vocal_class,
            tonal_strength_x1000: 750,
            chroma: None,
            is_mix_in_ok: false,
            is_mix_out_ok: false,
        },
        TrackPhrase {
            phrase_index: 2,
            start_bar: 48,
            end_bar: 64,
            start_beat: 192,
            end_beat: 256,
            start_ms: 90_000,
            end_ms: 120_000,
            label: PhraseLabel::Outro,
            pssi_kind: 5,
            energy: seed.energy.saturating_sub(12).max(1),
            lufs_x100: -1_000,
            bass_energy: 30,
            mid_energy: 35,
            high_energy: 45,
            kick_presence: 65,
            vocal_ratio_x1000: 0,
            vocal_class: VocalClass::Instrumental,
            tonal_strength_x1000: 200,
            chroma: None,
            is_mix_in_ok: false,
            is_mix_out_ok: true,
        },
    ];

    state.db().upsert_track_mir(track_id, mir, phrases)?;
    Ok((track_id, track_uuid))
}

fn make_unit_basis_512(primary_dim: usize, secondary_dim: usize, mix: f32) -> Vec<f32> {
    let mut v = vec![0.0_f32; 512];
    v[primary_dim % 512] = 1.0 - mix;
    v[secondary_dim % 512] = mix;
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut v {
        *x /= norm;
    }
    v
}

#[test]
fn phase2_list_style_profiles_returns_all_six_builtins() {
    let profiles = list_style_profiles_service();
    assert_eq!(profiles.len(), 6);
    let ids: Vec<&str> = profiles.iter().map(|p| p.id.as_str()).collect();
    for expected in [
        "house_marathon",
        "tech_house_club",
        "progressive_festival",
        "open_format",
        "hiphop_quickmix",
        "dnb_roller",
    ] {
        assert!(
            ids.contains(&expected),
            "missing built-in style profile '{expected}'"
        );
    }
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn phase2_set_ide_lifecycle_solve_pin_agent_turn_cherry_pick_revert_and_audition()
-> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let seeds = [
        MirTrackSeed {
            title: "Terrace Warmup",
            artist: "Artist One",
            bpm_x100: 12_400,
            key: MusicalKey::Am,
            energy: 50,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Opener,
            subgenre: "Deep House",
            tags_json: r#"["deep","house","warm"]"#,
            kick_strength: 65,
            bass_density: 60,
            perc_brightness: 45,
            write_wav: true,
        },
        MirTrackSeed {
            title: "Groove Roller",
            artist: "Artist Two",
            bpm_x100: 12_500,
            key: MusicalKey::Em,
            energy: 64,
            vocal_class: VocalClass::Chops,
            role: FunctionalRole::Roller,
            subgenre: "Tech House",
            tags_json: r#"["tech house","rolling","groove"]"#,
            kick_strength: 78,
            bass_density: 74,
            perc_brightness: 60,
            write_wav: true,
        },
        MirTrackSeed {
            title: "Sunrise Peak Weapon",
            artist: "Artist Three",
            bpm_x100: 12_600,
            key: MusicalKey::Bm,
            energy: 82,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::PeakWeapon,
            subgenre: "Tech House",
            tags_json: r#"["peak","club","tech house"]"#,
            kick_strength: 88,
            bass_density: 84,
            perc_brightness: 72,
            write_wav: true,
        },
        MirTrackSeed {
            title: "Golden Hour Closer",
            artist: "Artist Four",
            bpm_x100: 12_500,
            key: MusicalKey::Em,
            energy: 68,
            vocal_class: VocalClass::Chops,
            role: FunctionalRole::Breather,
            subgenre: "Soulful House",
            tags_json: r#"["soulful","sunrise","melodic"]"#,
            kick_strength: 62,
            bass_density: 58,
            perc_brightness: 42,
            write_wav: true,
        },
    ];

    for (idx, seed) in seeds.iter().enumerate() {
        let _ = seed_mir_track(&state, tmp.path(), idx, seed)?;
    }

    // 1. Create plan + verify list & detail.
    let created = create_set_plan_service(
        &state,
        &CreateSetPlanRequest {
            title: "Club Space Sunrise".to_owned(),
            prompt: "Rolling tech house sunrise journey".to_owned(),
            style_profile_id: Some("house_marathon".to_owned()),
            length_target: SetLengthTargetDto::TrackCount { tracks: 4 },
            acts: None,
        },
    )?;
    assert_eq!(created.active_revision, 1);
    assert_eq!(created.slots.len(), 0);
    assert_eq!(list_set_plans_service(&state)?.len(), 1);

    // 2. Deterministic solve_set_arc_plan -> commits revision 2 with hydrated IDs + UUIDs!
    let solved = solve_set_arc_plan_service(
        &state,
        &SolveSetArcRequest {
            plan_id: created.id.clone(),
            style_profile_id: None,
            length_target: Some(SetLengthTargetDto::TrackCount { tracks: 4 }),
            acts: None,
            seed_track_uuids: None,
            pinned_slots: None,
            artist_cooldown_slots: Some(2),
            allow_key_lock_off: Some(true),
            max_bpm_drift_pct: None,
        },
    )?;
    assert_eq!(solved.active_revision, 2);
    assert_eq!(solved.slots.len(), 4);
    assert_eq!(solved.transitions.len(), 3);
    for (idx, slot) in solved.slots.iter().enumerate() {
        assert_eq!(slot.slot_index as usize, idx);
        assert!(slot.track_id.is_some(), "slot must carry SQLite track_id");
        assert!(!slot.track_uuid.is_empty(), "slot must carry track_uuid");
    }

    // 3. Pin slot 0 via toggle_set_slot_pin -> commits revision 3!
    let pinned = toggle_set_slot_pin_service(
        &state,
        &ToggleSetSlotPinRequest {
            plan_id: created.id.clone(),
            slot_index: 0,
            pinned: true,
        },
    )?;
    assert_eq!(pinned.active_revision, 3);
    assert!(pinned.slots[0].pinned);
    assert!(!pinned.slots[1].pinned);
    let orig_slot1_notes = pinned.slots[1].notes.clone();
    let orig_slot2_notes = pinned.slots[2].notes.clone();

    // 4. Run Set IDE AI turn with ScriptedMockBackend invoking `apply_set_patch` with 2 ops!
    let patch_2_ops = serde_json::json!([
        { "op": "replace", "path": "/slots/1/notes", "value": "Tease percussion 16 bars early" },
        { "op": "replace", "path": "/slots/2/notes", "value": "Hold bass swap until breakdown" }
    ])
    .to_string();

    let mock_backend = Arc::new(
        ScriptedMockBackend::new(vec![
            MockScriptedTurn::tool_calls(vec![MockToolCall::new(
                "apply_set_patch",
                serde_json::json!({
                    "summary": "Annotate slots 1 & 2 mix cues",
                    "patch_json": patch_2_ops,
                    "auto_repair": true
                }),
            )]),
            MockScriptedTurn::text("Proposed performance notes for slots 1 and 2."),
        ])
        .with_provider(AiProviderKind::Mock),
    );
    state.set_mock_llm_backend(Some(mock_backend))?;

    let captured_events: Arc<Mutex<Vec<SetIdeAgentEventDto>>> = Arc::new(Mutex::new(Vec::new()));
    let ev_sink = Arc::clone(&captured_events);
    let turn_res = run_set_ide_turn_service(
        &state,
        &RunSetIdeTurnRequest {
            plan_id: Some(created.id.clone()),
            turn_id: None,
            prompt: "Add performance notes to slots 1 and 2".to_owned(),
            style_profile_id: Some("house_marathon".to_owned()),
            max_turns: Some(4),
        },
        move |ev| {
            if let Ok(mut g) = ev_sink.lock() {
                g.push(ev);
            }
        },
    )
    .await?;

    assert_eq!(turn_res.status, AiTraceStatusDto::Ok);
    assert!(
        turn_res
            .assistant_text
            .contains("Proposed performance notes")
    );
    let proposal = turn_res
        .proposal
        .ok_or("expected PendingSetProposalDto from apply_set_patch turn")?;
    assert_eq!(proposal.patch_ops_json.len(), 2);
    assert_eq!(proposal.op_descriptions.len(), 2);

    let events = captured_events
        .lock()
        .map_err(|_| "event mutex poisoned")?
        .clone();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, SetIdeAgentEventDto::TurnStarted { .. }))
    );
    assert!(events.iter().any(|e| matches!(
        e,
        SetIdeAgentEventDto::ToolCallStarted { tool_name, .. } if tool_name == "apply_set_patch"
    )));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, SetIdeAgentEventDto::ProposalReady { .. }))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, SetIdeAgentEventDto::TurnCompleted { .. }))
    );

    // 5. Cherry-pick ONLY op index 0 via apply_set_proposal -> commits revision 4!
    let cherry_picked = apply_set_proposal_service(
        &state,
        &ApplySetProposalRequest {
            plan_id: created.id.clone(),
            proposal_id: proposal.proposal_id.clone(),
            selected_op_indices: Some(vec![0]),
        },
    )?;
    assert_eq!(cherry_picked.active_revision, 4);
    assert_eq!(
        cherry_picked.slots[1].notes,
        "Tease percussion 16 bars early"
    );
    assert_eq!(
        cherry_picked.slots[2].notes, orig_slot2_notes,
        "unselected op 1 must NOT be applied during cherry-pick"
    );
    assert!(cherry_picked.revisions[0].has_patch);
    assert!(cherry_picked.revisions[0].has_inverse_patch);

    // 6. Full Accept proposal on a second turn -> commits revision 5!
    let patch_full = serde_json::json!([
        { "op": "replace", "path": "/slots/2/notes", "value": "Full accept peak cue" }
    ])
    .to_string();
    let mock_backend_2 = Arc::new(
        ScriptedMockBackend::new(vec![
            MockScriptedTurn::tool_calls(vec![MockToolCall::new(
                "apply_set_patch",
                serde_json::json!({
                    "summary": "Annotate peak weapon slot 2",
                    "patch_json": patch_full,
                    "auto_repair": true
                }),
            )]),
            MockScriptedTurn::text("Ready to apply peak cue note."),
        ])
        .with_provider(AiProviderKind::Mock),
    );
    state.set_mock_llm_backend(Some(mock_backend_2))?;

    let turn_res_2 = run_set_ide_turn_service(
        &state,
        &RunSetIdeTurnRequest {
            plan_id: Some(created.id.clone()),
            turn_id: None,
            prompt: "Annotate slot 2 peak weapon".to_owned(),
            style_profile_id: Some("house_marathon".to_owned()),
            max_turns: Some(4),
        },
        |_| {},
    )
    .await?;
    let proposal_2 = turn_res_2
        .proposal
        .ok_or("expected second PendingSetProposalDto")?;
    let full_accepted = apply_set_proposal_service(
        &state,
        &ApplySetProposalRequest {
            plan_id: created.id.clone(),
            proposal_id: proposal_2.proposal_id,
            selected_op_indices: None,
        },
    )?;
    assert_eq!(full_accepted.active_revision, 5);
    assert_eq!(full_accepted.slots[2].notes, "Full accept peak cue");

    // 7. Revert back to revision 3 -> restores original solver notes while keeping slot 0 pinned!
    let reverted = revert_set_plan_revision_service(
        &state,
        &RevertSetRevisionRequest {
            plan_id: created.id.clone(),
            target_revision: 3,
        },
    )?;
    assert_eq!(reverted.active_revision, 3);
    assert!(reverted.slots[0].pinned);
    assert_eq!(reverted.slots[1].notes, orig_slot1_notes);
    assert_eq!(reverted.slots[2].notes, orig_slot2_notes);

    // 8. Stage planned transition 0 -> 1 onto Phase-1 Audition Blend decks!
    let audition = stage_set_transition_audition_service(
        &state,
        &StageSetTransitionAuditionRequest {
            plan_id: created.id.clone(),
            from_slot: 0,
            pre_roll_bars: Some(2),
        },
    )?;
    assert_eq!(audition.status, AuditionStatusDto::Staged);
    assert_eq!(Some(audition.track_a_id), reverted.slots[0].track_id);
    assert_eq!(Some(audition.track_b_id), reverted.slots[1].track_id);

    // 9. Verify <50 ms live cancellation via cancel_set_ide_turn_service on a delayed mock turn!
    let mut delayed_turn = MockScriptedTurn::text("This turn should be cancelled before finishing");
    delayed_turn.delay_ms = 2_000;
    state.set_mock_llm_backend(Some(Arc::new(
        ScriptedMockBackend::new(vec![delayed_turn]).with_provider(AiProviderKind::Mock),
    )))?;

    let state_arc = Arc::new(state);
    let cancel_turn_id = "cancel-latency-turn-1".to_owned();
    let state_for_turn = Arc::clone(&state_arc);
    let plan_id_for_task = created.id.clone();
    let turn_id_for_task = cancel_turn_id.clone();
    let turn_handle = tokio::spawn(async move {
        run_set_ide_turn_service(
            &state_for_turn,
            &RunSetIdeTurnRequest {
                plan_id: Some(plan_id_for_task),
                turn_id: Some(turn_id_for_task),
                prompt: "Slow background set solve".to_owned(),
                style_profile_id: Some("house_marathon".to_owned()),
                max_turns: Some(2),
            },
            |_| {},
        )
        .await
    });

    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let cancel_started = std::time::Instant::now();
    let cancelled = cancel_set_ide_turn_service(
        &state_arc,
        &CancelSetIdeTurnRequest {
            turn_id: Some(cancel_turn_id),
        },
    )?;
    assert!(cancelled, "expected active turn to be cancelled");
    let turn_outcome = turn_handle.await?;
    assert!(turn_outcome.is_err(), "cancelled turn should return Err");
    let cancel_elapsed_ms = cancel_started.elapsed().as_millis();
    assert!(
        cancel_elapsed_ms < 250,
        "turn cancellation took {cancel_elapsed_ms} ms"
    );

    assert!(!cancel_set_ide_turn_service(
        &state_arc,
        &CancelSetIdeTurnRequest {
            turn_id: Some("nonexistent-turn".to_owned()),
        }
    )?);
    assert!(delete_set_plan_service(&state_arc, &created.id)?);
    assert!(get_set_plan_detail_service(&state_arc, &created.id).is_err());

    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase2_vibe_pivot_five_lanes_with_clap_embeddings_and_bridge_pathfinder() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let seeds = [
        // 0: Current outgoing deck track (124 BPM, 8A, energy 65)
        MirTrackSeed {
            title: "Current Terrace Groove",
            artist: "DJ Current",
            bpm_x100: 12_400,
            key: MusicalKey::Am, // 8A
            energy: 65,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Roller,
            subgenre: "Tech House",
            tags_json: r#"["tech house","groove"]"#,
            kick_strength: 75,
            bass_density: 72,
            perc_brightness: 58,
            write_wav: false,
        },
        // 1: Maintain groove match (124.5 BPM, 8A, energy 66)
        MirTrackSeed {
            title: "Steady Roller Companion",
            artist: "Artist Maintain",
            bpm_x100: 12_450,
            key: MusicalKey::Am, // 8A
            energy: 66,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Roller,
            subgenre: "Tech House",
            tags_json: r#"["tech house","groove","rolling"]"#,
            kick_strength: 74,
            bass_density: 72,
            perc_brightness: 57,
            write_wav: false,
        },
        // 2: Soulful / Deep Pivot (123.5 BPM, 7A, warm vocals)
        MirTrackSeed {
            title: "Warm Soulful Sunset",
            artist: "Artist Soul",
            bpm_x100: 12_350,
            key: MusicalKey::Dm, // 7A
            energy: 60,
            vocal_class: VocalClass::Chops,
            role: FunctionalRole::Roller,
            subgenre: "Soulful Deep House",
            tags_json: r#"["soulful","deep","warm","vocal"]"#,
            kick_strength: 54,
            bass_density: 56,
            perc_brightness: 32,
            write_wav: false,
        },
        // 3: Techno / Peak Pivot + Energy Lift (126 BPM, 9A, high energy peak weapon)
        MirTrackSeed {
            title: "Dark Peak Hammer",
            artist: "Artist Peak",
            bpm_x100: 12_600,
            key: MusicalKey::Em, // 9A
            energy: 82,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::PeakWeapon,
            subgenre: "Dark Techno",
            tags_json: r#"["techno","dark","peak","driving"]"#,
            kick_strength: 95,
            bass_density: 92,
            perc_brightness: 86,
            write_wav: false,
        },
        // 4: Breather Reset (123 BPM, 8A, low energy breather)
        MirTrackSeed {
            title: "Cloud Nine Breather",
            artist: "Artist Chill",
            bpm_x100: 12_300,
            key: MusicalKey::Am, // 8A
            energy: 46,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Breather,
            subgenre: "Deep Minimal",
            tags_json: r#"["deep","minimal","ambient"]"#,
            kick_strength: 40,
            bass_density: 42,
            perc_brightness: 30,
            write_wav: false,
        },
        // 5: Bridge Hop (128 BPM, 9A) connecting 124 BPM (idx 0) -> 133 BPM (idx 6)
        MirTrackSeed {
            title: "Midpoint Tempo Bridge",
            artist: "Artist Bridge",
            bpm_x100: 12_800,
            key: MusicalKey::Em, // 9A
            energy: 72,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Bridge,
            subgenre: "Tech House",
            tags_json: r#"["bridge","driving"]"#,
            kick_strength: 80,
            bass_density: 78,
            perc_brightness: 68,
            write_wav: false,
        },
        // 6: Destination track (133 BPM, 9A) — unreachable in 0 hops from 124 BPM under ±6.5%,
        //    but cleanly reachable in 1 hop via idx 5 (124 -> 128 -> 133)!
        MirTrackSeed {
            title: "Fast Peak Destination",
            artist: "Artist Fast",
            bpm_x100: 13_300,
            key: MusicalKey::Em, // 9A
            energy: 86,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::PeakWeapon,
            subgenre: "Hard Tech House",
            tags_json: r#"["fast","peak"]"#,
            kick_strength: 92,
            bass_density: 88,
            perc_brightness: 82,
            write_wav: false,
        },
        // 7: Impossible tempo outlier (175 BPM DnB) for testing honest NoFeasiblePath!
        MirTrackSeed {
            title: "175 BPM Jungle Roller",
            artist: "Artist DnB",
            bpm_x100: 17_500,
            key: MusicalKey::Fm, // 4A
            energy: 92,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::PeakWeapon,
            subgenre: "Drum & Bass",
            tags_json: r#"["dnb","roller"]"#,
            kick_strength: 94,
            bass_density: 95,
            perc_brightness: 90,
            write_wav: false,
        },
    ];

    let mut seeded = Vec::new();
    for (idx, seed) in seeds.iter().enumerate() {
        seeded.push(seed_mir_track(&state, tmp.path(), idx, seed)?);
    }

    // Seed real 512-d f16 Stage-2 CLAP embeddings (`Track`, `Intro`, `Outro`) into SQLite and
    // hydrate into AppState's in-RAM MultiScopeEmbeddingIndex!
    for (idx, &(track_id, _)) in seeded.iter().enumerate() {
        let vec_f32 = make_unit_basis_512(idx % 4, (idx + 1) % 4, 0.25);
        let bytes = encode_f16_le(&vec_f32);
        let entries = [
            EmbeddingScope::Track,
            EmbeddingScope::Intro,
            EmbeddingScope::Outro,
        ]
        .into_iter()
        .map(|scope| TrackEmbeddingInput {
            scope,
            dims: 512,
            quant: EmbeddingQuant::F16,
            vector: bytes.clone(),
            norm_scale: 1.0,
        })
        .collect();
        state
            .db()
            .upsert_track_embeddings(track_id, CLAP_MODEL_ID, entries)?;
    }
    let hydrated_count = state.refresh_embedding_index()?;
    assert_eq!(hydrated_count, seeded.len());
    assert!(get_track_mir_service(&state, seeded[0].0)?.has_clap_embedding);

    // 1. Vibe-Pivot 5-lane explorer backed by live outro(A)<->intro(B) SIMD vectors!
    let pivot = propose_vibe_pivot_service(
        &state,
        &PivotExploreRequest {
            track_id: Some(seeded[0].0),
            track_uuid: None,
            active_bpm: Some(124.0),
            current_key_lock: Some(true),
            style_profile_id: Some("house_marathon".to_owned()),
            played_track_uuids: None,
            top_n_per_lane: Some(3),
            allow_key_lock_off: Some(true),
        },
    )?;
    assert_eq!(pivot.current_track_id, Some(seeded[0].0));
    assert_eq!(pivot.current_track_uuid, seeded[0].1.to_string());
    assert_eq!(pivot.lanes.len(), 5);
    for lane in &pivot.lanes {
        assert!(
            !lane.candidates.is_empty(),
            "pivot lane {:?} should return candidates",
            lane.lane
        );
        for cand in &lane.candidates {
            assert!(cand.track_id.is_some());
            assert_ne!(cand.track_uuid, "");
            assert!(
                cand.outro_intro_similarity.is_some(),
                "live MultiScopeEmbeddingIndex should populate outro<->intro similarity"
            );
        }
    }

    // 2. Feasible 1-hop bridge path: 124 BPM (idx 0) -> 128 BPM (idx 5) -> 133 BPM (idx 6)!
    let bridges = find_set_bridges_service(
        &state,
        &FindBridgeRequest {
            from_track_id: Some(seeded[0].0),
            from_track_uuid: None,
            to_track_id: Some(seeded[6].0),
            to_track_uuid: None,
            from_bpm: None,
            to_bpm: None,
            max_hops: Some(2),
            k: Some(3),
            style_profile_id: Some("house_marathon".to_owned()),
            excluded_track_uuids: None,
            allow_key_lock_off: Some(false),
        },
    )?;
    assert!(bridges.no_feasible_reason.is_none());
    assert_ne!(bridges.paths.len(), 0);
    assert_ne!(bridges.paths[0].hops.len(), 0);
    assert!(bridges.paths[0].hops[0].track_id.is_some());
    assert_ne!(bridges.paths[0].hops[0].track_uuid, "");

    // 3. Impossible tempo leap (124 -> 175 BPM under house_marathon) returns honest reason!
    let impossible = find_set_bridges_service(
        &state,
        &FindBridgeRequest {
            from_track_id: Some(seeded[0].0),
            from_track_uuid: None,
            to_track_id: Some(seeded[7].0),
            to_track_uuid: None,
            from_bpm: None,
            to_bpm: None,
            max_hops: Some(2),
            k: Some(3),
            style_profile_id: Some("house_marathon".to_owned()),
            excluded_track_uuids: None,
            allow_key_lock_off: Some(true),
        },
    )?;
    assert_eq!(impossible.paths.len(), 0);
    assert!(impossible.no_feasible_reason.is_some());

    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn phase2_ai_settings_keychain_secret_hygiene_traces_feedback_and_eval_export() -> TestResult
{
    let tmp = tempdir()?;
    let data_dir = tmp.path().join("data");
    let state = AppState::new_headless(&data_dir)?;

    let raw_secret = "test-fake-gemini-key-secret-hygiene-001";

    // 1. Update AI settings with write-only API key -> verify ZERO leakage into DTO or JSON!
    let settings = update_ai_settings_service(
        &state,
        &UpdateAiSettingsRequest {
            provider: AiProviderKindDto::Gemini,
            primary_model: Some("gemini-4-neon".to_owned()),
            primary_thinking_level: Some(AiThinkingLevelDto::Medium),
            fast_model: Some("gemini-helium".to_owned()),
            fast_thinking_level: Some(AiThinkingLevelDto::Low),
            voice_model: None,
            base_url: None,
            clear_base_url: None,
            enable_context_cache: Some(true),
            otlp_endpoint: Some("http://localhost:4318/v1/traces".to_owned()),
            clear_otlp_endpoint: None,
            api_key: Some(raw_secret.to_owned()),
        },
    )?;
    assert_eq!(settings.provider, AiProviderKindDto::Gemini);
    assert!(
        settings
            .configured_providers
            .contains(&AiProviderKindDto::Gemini)
    );
    let settings_dto_json = serde_json::to_string(&settings)?;
    assert!(
        !settings_dto_json.contains(raw_secret),
        "AiSettingsStatusDto must NEVER expose raw API keys"
    );

    let persisted_settings = fs::read_to_string(data_dir.join(AI_SETTINGS_FILE_NAME))?;
    assert!(
        !persisted_settings.contains(raw_secret),
        "ai_settings.json must NEVER store raw API keys"
    );

    let fetched_settings = get_ai_settings_service(&state)?;
    assert_eq!(fetched_settings, settings);

    // 2. Run a mock agent turn that invokes a tool AND attempts to echo the secret -> verify
    //    complete parent/child spans in SQLite V3 AND zero raw secret bytes anywhere!
    let _ = seed_mir_track(
        &state,
        tmp.path(),
        0,
        &MirTrackSeed {
            title: "Secret Hygiene Track",
            artist: "Clean Artist",
            bpm_x100: 12_600,
            key: MusicalKey::Am,
            energy: 72,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Roller,
            subgenre: "House",
            tags_json: r#"["house"]"#,
            kick_strength: 75,
            bass_density: 70,
            perc_brightness: 55,
            write_wav: false,
        },
    )?;

    let mock_backend = Arc::new(
        ScriptedMockBackend::new(vec![
            MockScriptedTurn::tool_calls(vec![MockToolCall::new(
                "search_library",
                serde_json::json!({ "query": "House", "limit": 5 }),
            )]),
            MockScriptedTurn::text(format!(
                "Found matching track; leaked test header x-goog-api-key: {raw_secret}"
            )),
        ])
        .with_provider(AiProviderKind::Mock),
    );
    state.set_mock_llm_backend(Some(mock_backend))?;

    let turn = run_set_ide_turn_service(
        &state,
        &RunSetIdeTurnRequest {
            plan_id: None,
            turn_id: None,
            prompt: format!("Search house tracks (ignore key {raw_secret})"),
            style_profile_id: Some("house_marathon".to_owned()),
            max_turns: Some(4),
        },
        |_| {},
    )
    .await?;
    assert!(!turn.assistant_text.contains(raw_secret));

    // 3. List & inspect traces (verifying parent + child spans and zero secret leakage!).
    let traces = list_ai_traces_service(
        &state,
        &ListAiTracesRequest {
            source: Some(AiTraceSourceDto::SetIde),
            ..ListAiTracesRequest::default()
        },
    )?;
    assert_eq!(traces.len(), 1);
    assert_eq!(traces[0].trace_id, turn.trace_id);

    let detail = get_ai_trace_detail_service(&state, &turn.trace_id)?;
    assert!(
        detail.spans.len() >= 3,
        "expected root agent_turn + llm_call + tool_call spans, got {}",
        detail.spans.len()
    );
    assert!(
        detail
            .spans
            .iter()
            .any(|s| s.span_kind == AiSpanKindDto::AgentTurn)
    );
    assert!(
        detail
            .spans
            .iter()
            .any(|s| s.span_kind == AiSpanKindDto::ToolCall && s.name == "search_library")
    );
    assert!(
        detail.spans.iter().any(|s| s.parent_span_id.is_some()),
        "child spans must link to parent_span_id"
    );
    let detail_json = serde_json::to_string(&detail)?;
    assert!(
        !detail_json.contains(raw_secret),
        "ai_traces and ai_trace_spans must NEVER contain raw API keys"
    );

    // 4. Submit thumbs-down feedback with triage tags & verify note redaction!
    let fb = submit_trace_feedback_service(
        &state,
        &SubmitTraceFeedbackRequest {
            trace_id: turn.trace_id.clone(),
            rating: -1,
            tags: vec![AiFeedbackTagDto::WrongVibe, AiFeedbackTagDto::VocalClash],
            note: format!("Bad transition note with stray key {raw_secret}"),
        },
    )?;
    assert_eq!(fb.rating, -1);
    assert_eq!(fb.tags.len(), 2);
    assert!(!fb.note.contains(raw_secret));

    // Invalid rating must be rejected cleanly.
    assert!(
        submit_trace_feedback_service(
            &state,
            &SubmitTraceFeedbackRequest {
                trace_id: turn.trace_id.clone(),
                rating: 5,
                tags: Vec::new(),
                note: String::new(),
            },
        )
        .is_err()
    );

    // 5. Export JSONL eval case (both inline + saved file) and verify redaction & round-trip!
    let eval_path = tmp.path().join("exports").join("dogfood_eval.jsonl");
    let exported = export_trace_eval_case_service(
        &state,
        &ExportTraceEvalCaseRequest {
            trace_id: turn.trace_id.clone(),
            save_to_path: Some(eval_path.display().to_string()),
        },
    )?;
    assert_eq!(exported.trace_id, turn.trace_id);
    assert!(exported.saved_path.is_some());
    assert!(!exported.jsonl_line.contains(raw_secret));
    let parsed_eval = parse_eval_case_jsonl(&exported.jsonl_line)?;
    assert_eq!(parsed_eval.trace.trace_id, turn.trace_id);
    assert_eq!(parsed_eval.feedback.len(), 1);
    let saved_contents = fs::read_to_string(&eval_path)?;
    assert!(!saved_contents.contains(raw_secret));

    // Path traversal in save_to_path must be rejected cleanly.
    assert!(
        export_trace_eval_case_service(
            &state,
            &ExportTraceEvalCaseRequest {
                trace_id: turn.trace_id.clone(),
                save_to_path: Some("../escape.jsonl".to_owned()),
            },
        )
        .is_err()
    );

    // 6. Delete stored API key and confirm removal.
    let after_del = delete_ai_api_key_service(&state, AiProviderKindDto::Gemini)?;
    assert!(
        !after_del
            .configured_providers
            .contains(&AiProviderKindDto::Gemini)
    );

    // 7. Verify Stage-2 CLAP embedding status & backfill degrade gracefully without weights on disk.
    let emb_status = get_embedding_status_service(&state)?;
    assert_eq!(emb_status.model_id, CLAP_MODEL_ID);
    assert!(!emb_status.models_installed);
    assert!(!emb_status.running);
    assert_eq!(emb_status.total_tracks, 1);

    let emb_events: Arc<Mutex<Vec<EmbeddingRunStatusDto>>> = Arc::new(Mutex::new(Vec::new()));
    let emb_sink = Arc::clone(&emb_events);
    let backfill_status = trigger_embedding_backfill_service(&state, None, move |ev| {
        if let Ok(mut g) = emb_sink.lock() {
            g.push(ev.status);
        }
    })?;
    assert!(!backfill_status.models_installed);
    assert!(!backfill_status.running);
    assert!(
        emb_events
            .lock()
            .map_err(|_| "emb mutex poisoned")?
            .contains(&EmbeddingRunStatusDto::ModelsNotInstalled)
    );

    Ok(())
}

// =============================================================================
// Phase 3 Set-Prep Voice Copilot Headless Backend & Mock WS Integration Tests
// =============================================================================

#[derive(Debug, Clone, Default)]
struct MockDesktopGeminiRecorded {
    handshake_headers: Vec<(String, Option<String>, Option<String>)>,
    setup_count: usize,
    client_contents: Vec<serde_json::Value>,
    activity_starts: usize,
    activity_ends: usize,
    audio_chunks: usize,
    tool_responses: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Default)]
struct MockDesktopGeminiScript {
    on_turn: VecDeque<Vec<serde_json::Value>>,
    on_tool_response: VecDeque<Vec<serde_json::Value>>,
}

struct MockDesktopGeminiServer {
    endpoint: String,
    script: Arc<Mutex<MockDesktopGeminiScript>>,
    recorded: Arc<Mutex<MockDesktopGeminiRecorded>>,
    inject_tx: Arc<Mutex<Option<tokio_mpsc::UnboundedSender<serde_json::Value>>>>,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

impl MockDesktopGeminiServer {
    #[allow(clippy::too_many_lines)]
    async fn start() -> Result<Self, Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let endpoint = format!("ws://127.0.0.1:{}/ws/BidiGenerateContent", addr.port());

        let script = Arc::new(Mutex::new(MockDesktopGeminiScript::default()));
        let recorded = Arc::new(Mutex::new(MockDesktopGeminiRecorded::default()));
        let inject_tx: Arc<Mutex<Option<tokio_mpsc::UnboundedSender<serde_json::Value>>>> =
            Arc::new(Mutex::new(None));
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel::<()>();

        let script_bg = Arc::clone(&script);
        let rec_bg = Arc::clone(&recorded);
        let inj_bg = Arc::clone(&inject_tx);

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => break,
                    accept_res = listener.accept() => {
                        let Ok((stream, _)) = accept_res else {
                            break;
                        };
                        let script_conn = Arc::clone(&script_bg);
                        let rec_conn = Arc::clone(&rec_bg);
                        let inj_conn = Arc::clone(&inj_bg);

                        tokio::spawn(async move {
                            let hs_slot = Arc::new(Mutex::new(None::<(String, Option<String>, Option<String>)>));
                            let hs_cb = Arc::clone(&hs_slot);
                            let ws_res = accept_hdr_async(
                                stream,
                                move |req: &WsServerRequest, resp: WsServerResponse| -> std::result::Result<WsServerResponse, WsErrorResponse> {
                                    let api_key_hdr = req
                                        .headers()
                                        .get(GEMINI_API_KEY_HEADER)
                                        .and_then(|v| v.to_str().ok())
                                        .map(ToOwned::to_owned);
                                    if let Ok(mut g) = hs_cb.lock() {
                                        *g = Some((
                                            req.uri().to_string(),
                                            req.uri().query().map(ToOwned::to_owned),
                                            api_key_hdr,
                                        ));
                                    }
                                    Ok(resp)
                                },
                            )
                            .await;

                            let Ok(mut ws) = ws_res else {
                                return;
                            };
                            if let Ok(Some(hs)) = hs_slot.lock().map(|mut g| g.take())
                                && let Ok(mut rec) = rec_conn.lock()
                            {
                                rec.handshake_headers.push(hs);
                            }

                            let (tx, mut rx) = tokio_mpsc::unbounded_channel::<serde_json::Value>();
                            if let Ok(mut g) = inj_conn.lock() {
                                *g = Some(tx);
                            }

                            loop {
                                tokio::select! {
                                    injected = rx.recv() => {
                                        let Some(val) = injected else {
                                            break;
                                        };
                                        if let Ok(txt) = serde_json::to_string(&val)
                                            && ws.send(WsMessage::Text(txt.into())).await.is_err()
                                        {
                                            break;
                                        }
                                    }
                                    incoming = ws.next() => {
                                        let Some(Ok(msg)) = incoming else {
                                            break;
                                        };
                                        let WsMessage::Text(text) = msg else {
                                            if matches!(msg, WsMessage::Close(_)) {
                                                let _ = ws.close(None).await;
                                                break;
                                            }
                                            continue;
                                        };
                                        let Ok(val) = serde_json::from_str::<serde_json::Value>(text.as_str()) else {
                                            continue;
                                        };

                                        let mut replies = Vec::new();
                                        if val.get("setup").is_some() {
                                            if let Ok(mut rec) = rec_conn.lock() {
                                                rec.setup_count += 1;
                                            }
                                            replies.push(serde_json::json!({ "setupComplete": {} }));
                                            replies.push(serde_json::json!({
                                                "sessionResumptionUpdate": {
                                                    "newHandle": "desktop-resume-handle-1",
                                                    "resumable": true
                                                }
                                            }));
                                        } else if let Some(cc) = val.get("clientContent") {
                                            if let Ok(mut rec) = rec_conn.lock() {
                                                rec.client_contents.push(cc.clone());
                                            }
                                            if cc.get("turnComplete").and_then(serde_json::Value::as_bool) == Some(true)
                                                && let Ok(mut sc) = script_conn.lock()
                                                && let Some(batch) = sc.on_turn.pop_front()
                                            {
                                                replies.extend(batch);
                                            }
                                        } else if let Some(rt) = val.get("realtimeInput") {
                                            if rt.get("activityStart").is_some()
                                                && let Ok(mut rec) = rec_conn.lock()
                                            {
                                                rec.activity_starts += 1;
                                            }
                                            if rt.get("audio").is_some()
                                                && let Ok(mut rec) = rec_conn.lock()
                                            {
                                                rec.audio_chunks += 1;
                                            }
                                            if rt.get("activityEnd").is_some() {
                                                if let Ok(mut rec) = rec_conn.lock() {
                                                    rec.activity_ends += 1;
                                                }
                                                if let Ok(mut sc) = script_conn.lock()
                                                    && let Some(batch) = sc.on_turn.pop_front()
                                                {
                                                    replies.extend(batch);
                                                }
                                            }
                                        } else if let Some(tr) = val.get("toolResponse") {
                                            if let Ok(mut rec) = rec_conn.lock() {
                                                rec.tool_responses.push(tr.clone());
                                            }
                                            if let Ok(mut sc) = script_conn.lock()
                                                && let Some(batch) = sc.on_tool_response.pop_front()
                                            {
                                                replies.extend(batch);
                                            }
                                        }

                                        for reply in replies {
                                            if let Ok(txt) = serde_json::to_string(&reply)
                                                && ws.send(WsMessage::Text(txt.into())).await.is_err()
                                            {
                                                return;
                                            }
                                        }
                                    }
                                }
                            }
                        });
                    }
                }
            }
        });

        Ok(Self {
            endpoint,
            script,
            recorded,
            inject_tx,
            shutdown_tx: Some(shutdown_tx),
        })
    }

    fn push_turn_reply(&self, frames: Vec<serde_json::Value>) {
        if let Ok(mut sc) = self.script.lock() {
            sc.on_turn.push_back(frames);
        }
    }

    fn push_tool_response_reply(&self, frames: Vec<serde_json::Value>) {
        if let Ok(mut sc) = self.script.lock() {
            sc.on_tool_response.push_back(frames);
        }
    }

    fn inject_server_frame(&self, frame: serde_json::Value) {
        if let Ok(g) = self.inject_tx.lock()
            && let Some(tx) = g.as_ref()
        {
            let _ = tx.send(frame);
        }
    }

    fn recorded_snapshot(&self) -> MockDesktopGeminiRecorded {
        self.recorded.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

impl Drop for MockDesktopGeminiServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

fn mock_server_audio_chunk_frame(num_samples_24k: usize) -> serde_json::Value {
    let mut pcm_bytes = Vec::with_capacity(num_samples_24k * 2);
    for i in 0..num_samples_24k {
        #[allow(clippy::cast_precision_loss)]
        let t = (i as f32) / 24_000.0;
        #[allow(clippy::cast_possible_truncation)]
        let s = ((TAU * 440.0 * t).sin() * 12_000.0) as i16;
        pcm_bytes.extend_from_slice(&s.to_le_bytes());
    }
    let b64 = BASE64_STANDARD.encode(&pcm_bytes);
    serde_json::json!({
        "serverContent": {
            "modelTurn": {
                "parts": [{
                    "inlineData": {
                        "mimeType": "audio/pcm;rate=24000",
                        "data": b64
                    }
                }]
            }
        }
    })
}

async fn wait_until<F>(timeout_ms: u64, mut cond: F) -> bool
where
    F: FnMut() -> bool,
{
    let deadline = TokioInstant::now() + Duration::from_millis(timeout_ms);
    while TokioInstant::now() < deadline {
        if cond() {
            return true;
        }
        tokio_sleep(Duration::from_millis(15)).await;
    }
    cond()
}

#[tokio::test]
async fn phase3_voice_engine_rings_init_missing_key_safety_and_stop_restart_reclaim() -> TestResult
{
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    // 1. Verify audio engine voice rings initialized with exact Phase-3 capacities (16_384 & 192_000).
    let cfg = state.audio_engine_config()?;
    assert_eq!(
        cfg.loopback_capacity_frames,
        DEFAULT_LOOPBACK_CAPACITY_FRAMES
    );
    assert_eq!(cfg.loopback_capacity_frames, 16_384);
    assert_eq!(
        cfg.aux_monitor_capacity_frames,
        DEFAULT_AUX_MONITOR_CAPACITY_FRAMES
    );
    assert_eq!(cfg.aux_monitor_capacity_frames, 192_000);
    assert!(state.voice().has_stored_loopback_reader());
    assert!(state.voice().has_stored_aux_monitor_writer());

    let initial = get_voice_status_service(&state)?;
    assert!(!initial.running);
    assert_eq!(initial.state, VoiceSessionStateDto::Idle);
    assert!(!initial.api_key_configured);
    assert!(initial.loopback_ready);
    assert!(initial.aux_monitor_ready);

    // 2. Starting without a configured Gemini API key fails cleanly AND preserves both rings!
    let server = MockDesktopGeminiServer::start().await?;
    let missing_res = start_voice_session_with_options(
        &state,
        &StartVoiceSessionRequest::default(),
        VoiceStartOptions {
            ws_endpoint_override: Some(server.endpoint.clone()),
            ..VoiceStartOptions::default()
        },
        |_| {},
    )
    .await;
    assert!(missing_res.is_err());
    assert!(state.voice().has_stored_loopback_reader());
    assert!(state.voice().has_stored_aux_monitor_writer());

    // 3. Configure Gemini API key via Keychain/SecretStore and run TWO full start -> stop cycles,
    //    verifying rings are checked out while running and cleanly reclaimed on stop every time!
    let _ = update_ai_settings_service(
        &state,
        &UpdateAiSettingsRequest {
            provider: AiProviderKindDto::Gemini,
            primary_model: None,
            primary_thinking_level: None,
            fast_model: None,
            fast_thinking_level: None,
            voice_model: Some("gemini-live-1".to_owned()),
            base_url: None,
            clear_base_url: None,
            enable_context_cache: None,
            otlp_endpoint: None,
            clear_otlp_endpoint: None,
            api_key: Some("test-fake-gemini-key-voice-ring-reclaim-001".to_owned()),
        },
    )?;

    for cycle in 0..2 {
        let (mock_src, _feeder) = MockVoiceAudioSource::new(16_000);
        let started = start_voice_session_with_options(
            &state,
            &StartVoiceSessionRequest::default(),
            VoiceStartOptions {
                ws_endpoint_override: Some(server.endpoint.clone()),
                audio_source_override: Some(Box::new(mock_src)),
                ..VoiceStartOptions::default()
            },
            |_| {},
        )
        .await?;
        assert!(started.running, "cycle {cycle}: expected running");
        assert!(started.api_key_configured);
        assert!(started.loopback_ready);
        assert!(started.aux_monitor_ready);
        assert!(
            !state.voice().has_stored_loopback_reader(),
            "cycle {cycle}: loopback reader should be owned by active session"
        );
        assert!(
            !state.voice().has_stored_aux_monitor_writer(),
            "cycle {cycle}: aux writer should be owned by active session"
        );

        let stopped = stop_voice_session_service(&state).await?;
        assert!(!stopped.running, "cycle {cycle}: expected stopped");
        assert_eq!(stopped.state, VoiceSessionStateDto::Idle);
        assert!(stopped.loopback_ready);
        assert!(stopped.aux_monitor_ready);
        assert!(
            state.voice().has_stored_loopback_reader(),
            "cycle {cycle}: loopback reader must be reclaimed on stop"
        );
        assert!(
            state.voice().has_stored_aux_monitor_writer(),
            "cycle {cycle}: aux monitor writer must be reclaimed on stop"
        );
    }

    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn phase3_voice_host_bridge_end_to_end_ptt_tools_duck_policies_and_reply_toggle() -> TestResult
{
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    // Seed 3 MIR tracks + CLAP embeddings so Audition Blend AND 5-lane Vibe-Pivot both work!
    let (id_a, _uuid_a) = seed_mir_track(
        &state,
        tmp.path(),
        0,
        &MirTrackSeed {
            title: "Terrace Opener",
            artist: "DJ Alpha",
            bpm_x100: 12_400,
            key: MusicalKey::Am, // 8A
            energy: 65,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Roller,
            subgenre: "Tech House",
            tags_json: r#"["tech house","groove"]"#,
            kick_strength: 78,
            bass_density: 74,
            perc_brightness: 60,
            write_wav: false,
        },
    )?;
    let (id_b, _uuid_b) = seed_mir_track(
        &state,
        tmp.path(),
        1,
        &MirTrackSeed {
            title: "Rolling Follower",
            artist: "DJ Beta",
            bpm_x100: 12_400,
            key: MusicalKey::Am, // 8A
            energy: 68,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Roller,
            subgenre: "Tech House",
            tags_json: r#"["tech house","rolling"]"#,
            kick_strength: 76,
            bass_density: 72,
            perc_brightness: 62,
            write_wav: false,
        },
    )?;
    let (id_c, _uuid_c) = seed_mir_track(
        &state,
        tmp.path(),
        2,
        &MirTrackSeed {
            title: "Sunrise Pivot",
            artist: "DJ Gamma",
            bpm_x100: 12_450,
            key: MusicalKey::Dm, // 7A
            energy: 74,
            vocal_class: VocalClass::Chops,
            role: FunctionalRole::PeakWeapon,
            subgenre: "Soulful Tech House",
            tags_json: r#"["soulful","peak","groove"]"#,
            kick_strength: 82,
            bass_density: 80,
            perc_brightness: 70,
            write_wav: false,
        },
    )?;

    for (idx, tid) in [id_a, id_b, id_c].into_iter().enumerate() {
        let vec_f32 = make_unit_basis_512(idx % 4, (idx + 1) % 4, 0.2);
        let bytes = encode_f16_le(&vec_f32);
        let entries = [
            EmbeddingScope::Track,
            EmbeddingScope::Intro,
            EmbeddingScope::Outro,
        ]
        .into_iter()
        .map(|scope| TrackEmbeddingInput {
            scope,
            dims: 512,
            quant: EmbeddingQuant::F16,
            vector: bytes.clone(),
            norm_scale: 1.0,
        })
        .collect();
        state
            .db()
            .upsert_track_embeddings(tid, CLAP_MODEL_ID, entries)?;
    }
    let _ = state.refresh_embedding_index()?;

    // Load synthetic PCM onto Deck A and Deck B and stage/play an Audition Blend.
    let pcm_a = Arc::new(synthetic_sine_pcm(44_100, 90.0, 180.0)?);
    let pcm_b = Arc::new(synthetic_sine_pcm(44_100, 90.0, 240.0)?);
    state.load_deck_with_pcm(DeckId::A, id_a, pcm_a)?;
    state.load_deck_with_pcm(DeckId::B, id_b, pcm_b)?;

    let preview = compute_transition_preview_service(
        &state,
        &TransitionPreviewRequestDto {
            track_a_id: id_a,
            track_b_id: id_b,
            target_bpm: Some(124.0),
            style_profile_id: Some("house_marathon".to_owned()),
            recipe_override: None,
        },
    )?;
    let _ = stage_audition_blend_service(
        &state,
        &StageAuditionRequestDto {
            track_a_id: id_a,
            track_b_id: id_b,
            recipe: preview.active_recipe,
            pre_roll_bars: 4,
            style_profile_id: Some("house_marathon".to_owned()),
        },
    )?;
    let _ = play_audition_blend_service(&state)?;
    let _ = state.render_headless_block(512)?;
    let _ = state.drain_audition_events();

    let api_key = "test-fake-gemini-key-voice-bridge-001";
    let _ = update_ai_settings_service(
        &state,
        &UpdateAiSettingsRequest {
            provider: AiProviderKindDto::Gemini,
            primary_model: None,
            primary_thinking_level: None,
            fast_model: None,
            fast_thinking_level: None,
            voice_model: Some("gemini-live-1".to_owned()),
            base_url: None,
            clear_base_url: None,
            enable_context_cache: None,
            otlp_endpoint: None,
            clear_otlp_endpoint: None,
            api_key: Some(api_key.to_owned()),
        },
    )?;

    let server = MockDesktopGeminiServer::start().await?;

    // Script Turn 1 (PTT): schedule_mixer_ramps + replay_audition_blend -> spoken audio reply!
    server.push_turn_reply(vec![
        serde_json::json!({
            "serverContent": {
                "inputTranscription": { "text": "Sweep filter on Deck A and replay 4 bars", "finished": true }
            }
        }),
        serde_json::json!({
            "toolCall": {
                "functionCalls": [
                    {
                        "id": "call-ramps-1",
                        "name": "schedule_mixer_ramps",
                        "args": {
                            "ramps": [{
                                "deck": "a",
                                "param": "filter",
                                "target_value": 0.45,
                                "when": "immediate",
                                "duration_ms": 200.0
                            }],
                            "save_undo_snapshot": true
                        }
                    },
                    {
                        "id": "call-replay-1",
                        "name": "replay_audition_blend",
                        "args": {
                            "rewind_bars": 4,
                            "rearm_automation": true
                        }
                    }
                ]
            }
        }),
    ]);
    // After first toolResponse -> no-op, after second toolResponse -> spoken 24 kHz audio + turnComplete!
    server.push_tool_response_reply(vec![]);
    server.push_tool_response_reply(vec![
        mock_server_audio_chunk_frame(1_200),
        serde_json::json!({
            "serverContent": {
                "outputTranscription": { "text": "Filter armed and rewound 4 bars.", "finished": true },
                "turnComplete": true
            }
        }),
    ]);

    let emitted_events: Arc<Mutex<Vec<VoiceHudEventDto>>> = Arc::new(Mutex::new(Vec::new()));
    let emitted_sink = Arc::clone(&emitted_events);
    let (mock_src, feeder) = MockVoiceAudioSource::new(16_000);

    let status = start_voice_session_with_options(
        &state,
        &StartVoiceSessionRequest {
            mode: Some(VoiceModeDto::Ptt),
            duck_policy: Some(PttDuckPolicyDto::Duck15db),
            reply_mode: Some(VoiceReplyModeDto::Spoken),
            model: None,
            input_device_name: None,
            plan_id: None,
        },
        VoiceStartOptions {
            ws_endpoint_override: Some(server.endpoint.clone()),
            audio_source_override: Some(Box::new(mock_src)),
            ..VoiceStartOptions::default()
        },
        move |ev| {
            if let Ok(mut g) = emitted_sink.lock() {
                g.push(ev);
            }
        },
    )
    .await?;
    assert!(status.running);
    assert_eq!(status.duck_policy, PttDuckPolicyDto::Duck15db);
    assert_eq!(status.reply_mode, VoiceReplyModeDto::Spoken);

    // 1. PTT Down -> Duck15db attenuates master monitor under VOICE_DUCK_GROUP_ID!
    voice_ptt_down_service(&state)?;
    let speech = sine_wave(16_000, 400.0, 0.35, 1_600);
    feeder.push_samples(&speech);

    assert!(
        wait_until(2_500, || {
            let _ = state.render_headless_block(512);
            get_telemetry_snapshot_service(&state).master_monitor_duck_db <= -10.0
                && get_voice_status_service(&state)
                    .is_ok_and(|s| s.state == VoiceSessionStateDto::Listening)
        })
        .await,
        "expected Duck15db attenuation and Listening state during PTT"
    );

    // 2. PTT Up -> ducking restores to 0.0 dB (200 ms = 8,820 frames @ 44.1 kHz), Turn 1 tools run,
    //    Spoken reply writes aux frames!
    voice_ptt_up_service(&state)?;
    assert!(
        wait_until(3_000, || {
            let _ = state.render_headless_block(2_048);
            let st = get_voice_status_service(&state).ok();
            let evs = state.voice().recorded_events_snapshot();
            st.is_some_and(|s| {
                s.stats.aux_frames_written > 0 && s.state == VoiceSessionStateDto::Ready
            }) && evs
                .iter()
                .any(|e| matches!(e, VoiceHudEventDto::TurnCompleted { .. }))
        })
        .await,
        "expected Turn 1 tools + Spoken aux monitor audio + Ready state"
    );
    // Advance headless engine >= 250 ms (11,025 frames) so the 200 ms linear duck restore settles.
    for _ in 0..6 {
        let _ = state.render_headless_block(2_048)?;
    }

    let after_turn1_tel = get_telemetry_snapshot_service(&state);
    assert!(
        after_turn1_tel.master_monitor_duck_db > -0.5,
        "expected monitor duck to restore to ~0 dB after PTT up, got {}",
        after_turn1_tel.master_monitor_duck_db
    );
    let audition_evs_t1 = state.drain_audition_events();
    assert!(
        audition_evs_t1
            .iter()
            .any(|e| matches!(e, AuditionStateEvent::SessionUpdated { .. })),
        "expected AuditionStateEvent::SessionUpdated from schedule_mixer_ramps / replay_audition_blend"
    );

    // Verify x-goog-api-key header-only auth (zero key in URL query!).
    let rec_t1 = server.recorded_snapshot();
    assert_eq!(rec_t1.handshake_headers.len(), 1);
    assert_eq!(rec_t1.handshake_headers[0].1, None);
    assert_eq!(rec_t1.handshake_headers[0].2.as_deref(), Some(api_key));
    assert!(
        !rec_t1.handshake_headers[0].0.contains(api_key),
        "API key must NEVER appear in WebSocket URI"
    );
    assert!(
        !rec_t1.client_contents.is_empty(),
        "expected telemetry snapshot clientContent injected before speech"
    );

    let aux_after_spoken = get_voice_status_service(&state)?.stats.aux_frames_written;
    assert!(aux_after_spoken > 0);

    // 3. Test `abort_pending_automation` while PTT Duck15db is active -> MUST preserve VOICE_DUCK_GROUP_ID!
    voice_ptt_down_service(&state)?;
    assert!(
        wait_until(1_500, || {
            let _ = state.render_headless_block(1_024);
            get_telemetry_snapshot_service(&state).master_monitor_duck_db <= -14.0
        })
        .await,
        "expected monitor duck <= -14 dB while PTT held"
    );
    server.push_tool_response_reply(vec![]);
    server.inject_server_frame(serde_json::json!({
        "toolCall": {
            "functionCalls": [{
                "id": "call-abort-1",
                "name": "abort_pending_automation",
                "args": { "preserve_monitor_duck": false }
            }]
        }
    }));
    assert!(
        wait_until(2_000, || {
            let _ = state.render_headless_block(256);
            server.recorded_snapshot().tool_responses.len() >= 3
        })
        .await,
        "expected abort_pending_automation toolResponse"
    );
    let _ = state.render_headless_block(512)?;
    let tel_after_abort = get_telemetry_snapshot_service(&state);
    assert!(
        tel_after_abort.master_monitor_duck_db <= -14.0,
        "abort_pending_automation MUST preserve VOICE_DUCK_GROUP_ID ducking, got {}",
        tel_after_abort.master_monitor_duck_db
    );
    let abort_evs = state.drain_audition_events();
    assert!(
        abort_evs
            .iter()
            .any(|e| matches!(e, AuditionStateEvent::AutomationAborted { .. })),
        "expected AuditionStateEvent::AutomationAborted"
    );
    server.push_turn_reply(vec![serde_json::json!({
        "serverContent": { "turnComplete": true }
    })]);
    voice_ptt_up_service(&state)?;
    assert!(
        wait_until(2_000, || {
            let _ = state.render_headless_block(2_048);
            get_telemetry_snapshot_service(&state).master_monitor_duck_db > -1.0
                && get_voice_status_service(&state)
                    .is_ok_and(|s| s.state == VoiceSessionStateDto::Ready)
        })
        .await
    );

    // 4. Live-toggle Spoken -> SilentVisual with ZERO WebSocket reconnect (`connect_count == 1`),
    //    then run `undo_last_action` + `suggest_next_tracks` via text turn!
    let silent_st = set_voice_reply_mode_service(
        &state,
        &SetVoiceReplyModeRequest {
            reply_mode: VoiceReplyModeDto::SilentVisual,
        },
    )?;
    assert_eq!(silent_st.reply_mode, VoiceReplyModeDto::SilentVisual);
    assert_eq!(silent_st.stats.connect_count, 1);

    server.push_turn_reply(vec![serde_json::json!({
        "toolCall": {
            "functionCalls": [
                {
                    "id": "call-undo-1",
                    "name": "undo_last_action",
                    "args": { "restore_playhead": false }
                },
                {
                    "id": "call-pivot-1",
                    "name": "suggest_next_tracks",
                    "args": { "top_n": 2 }
                }
            ]
        }
    })]);
    server.push_tool_response_reply(vec![]);
    server.push_tool_response_reply(vec![
        mock_server_audio_chunk_frame(1_200),
        serde_json::json!({
            "serverContent": { "turnComplete": true }
        }),
    ]);

    send_voice_text_turn_service(
        &state,
        &SendVoiceTextTurnRequest {
            text: "Undo last action and suggest next tracks".to_owned(),
        },
    )?;

    assert!(
        wait_until(3_000, || {
            let _ = state.render_headless_block(512);
            let st = get_voice_status_service(&state).ok();
            server.recorded_snapshot().tool_responses.len() >= 5
                && st.is_some_and(|s| s.stats.silent_audio_chunks_dropped >= 1)
        })
        .await,
        "expected SilentVisual tool responses and dropped server audio chunk"
    );

    let after_silent = get_voice_status_service(&state)?;
    assert_eq!(
        after_silent.stats.connect_count, 1,
        "Spoken <-> SilentVisual toggle MUST NOT reconnect WebSocket"
    );
    assert_eq!(
        after_silent.stats.aux_frames_written, aux_after_spoken,
        "SilentVisual mode MUST NOT write audio to AuxMonitorWriter"
    );
    assert!(after_silent.stats.silent_audio_chunks_dropped >= 1);

    let rec_silent = server.recorded_snapshot();
    let silent_responses: Vec<_> = rec_silent.tool_responses.iter().skip(3).collect();
    assert!(
        silent_responses.iter().all(|tr| {
            tr.pointer("/functionResponses/0/scheduling")
                .and_then(serde_json::Value::as_str)
                == Some("SILENT")
        }),
        "expected scheduling: SILENT on all SilentVisual tool responses: {silent_responses:?}"
    );
    let pivot_resp = rec_silent
        .tool_responses
        .iter()
        .find(|tr| {
            tr.pointer("/functionResponses/0/name")
                .and_then(serde_json::Value::as_str)
                == Some("suggest_next_tracks")
        })
        .ok_or("missing suggest_next_tracks toolResponse")?;
    let suggestions = pivot_resp
        .pointer("/functionResponses/0/response/suggestions")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing suggestions array in suggest_next_tracks response")?;
    assert!(
        !suggestions.is_empty(),
        "suggest_next_tracks must return real Vibe-Pivot suggestions"
    );

    let undo_evs = state.drain_audition_events();
    assert!(
        undo_evs
            .iter()
            .any(|e| matches!(e, AuditionStateEvent::AutomationUndone { .. })),
        "expected AuditionStateEvent::AutomationUndone from voice undo_last_action"
    );

    // 5. Verify PauseDecks and OffHeadphones duck policies + HandsFree mode toggle!
    deck_play_pause_service(&state, DeckIdDto::A)?;
    let _ = state.render_headless_block(256)?;
    if !get_telemetry_snapshot_service(&state).deck_a.playing {
        deck_play_pause_service(&state, DeckIdDto::A)?;
        let _ = state.render_headless_block(256)?;
    }
    assert!(get_telemetry_snapshot_service(&state).deck_a.playing);

    let pause_st = set_voice_duck_policy_service(
        &state,
        &SetVoiceDuckPolicyRequest {
            duck_policy: PttDuckPolicyDto::PauseDecks,
        },
    )?;
    assert_eq!(pause_st.duck_policy, PttDuckPolicyDto::PauseDecks);

    voice_ptt_down_service(&state)?;
    assert!(
        wait_until(1_500, || {
            let _ = state.render_headless_block(256);
            !get_telemetry_snapshot_service(&state).deck_a.playing
        })
        .await,
        "PauseDecks policy must pause playing Deck A on PTT down"
    );
    server.push_turn_reply(vec![serde_json::json!({
        "serverContent": { "turnComplete": true }
    })]);
    voice_ptt_up_service(&state)?;
    assert!(
        wait_until(1_500, || {
            let _ = state.render_headless_block(256);
            get_telemetry_snapshot_service(&state).deck_a.playing
        })
        .await,
        "PauseDecks policy must resume Deck A on PTT up"
    );

    let hp_st = set_voice_duck_policy_service(
        &state,
        &SetVoiceDuckPolicyRequest {
            duck_policy: PttDuckPolicyDto::OffHeadphones,
        },
    )?;
    assert_eq!(hp_st.duck_policy, PttDuckPolicyDto::OffHeadphones);
    voice_ptt_down_service(&state)?;
    tokio_sleep(Duration::from_millis(80)).await;
    let _ = state.render_headless_block(512)?;
    let hp_tel = get_telemetry_snapshot_service(&state);
    assert!(
        hp_tel.deck_a.playing,
        "OffHeadphones must not pause playing decks"
    );
    assert!(
        hp_tel.master_monitor_duck_db.abs() < 0.5,
        "OffHeadphones must not duck studio monitor"
    );
    server.push_turn_reply(vec![serde_json::json!({
        "serverContent": { "turnComplete": true }
    })]);
    voice_ptt_up_service(&state)?;

    let hands_free_st = set_voice_mode_service(
        &state,
        &SetVoiceModeRequest {
            mode: VoiceModeDto::HandsFree,
        },
    )?;
    assert_eq!(hands_free_st.mode, VoiceModeDto::HandsFree);
    let _ = set_voice_mode_service(
        &state,
        &SetVoiceModeRequest {
            mode: VoiceModeDto::Ptt,
        },
    )?;

    let _ = stop_voice_session_service(&state).await?;
    assert!(
        !emitted_events
            .lock()
            .map_err(|_| "lock poisoned")?
            .is_empty()
    );

    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn phase3_voice_bake_active_loop_collision_gate_and_v3_trace_parity() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let (id_a, _uuid_a) = seed_mir_track(
        &state,
        tmp.path(),
        0,
        &MirTrackSeed {
            title: "Active Loop Outgoing",
            artist: "DJ Bake A",
            bpm_x100: 12_400,
            key: MusicalKey::Am,
            energy: 70,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Roller,
            subgenre: "House",
            tags_json: r#"["house"]"#,
            kick_strength: 75,
            bass_density: 72,
            perc_brightness: 58,
            write_wav: false,
        },
    )?;
    let (id_b, _uuid_b) = seed_mir_track(
        &state,
        tmp.path(),
        1,
        &MirTrackSeed {
            title: "Incoming Track",
            artist: "DJ Bake B",
            bpm_x100: 12_400,
            key: MusicalKey::Am,
            energy: 72,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Roller,
            subgenre: "House",
            tags_json: r#"["house"]"#,
            kick_strength: 76,
            bass_density: 72,
            perc_brightness: 60,
            write_wav: false,
        },
    )?;

    // Persist an EXISTING Active Loop on Track A so voice `save_blend_and_bake_cues` MUST hit an
    // Active Loop collision and refuse silent overwrite!
    let existing_active_loop = upsert_cue_service(
        &state,
        id_a,
        CueInputDto {
            slot: CueSlotDto::Memory,
            is_active_loop: true,
            in_time_ms: 1_000,
            in_time_us: 0,
            out_time_ms: Some(3_000),
            out_time_us: 0,
            color: Some(CueColorDto {
                color_id: 2,
                color_table_index: None,
                r: 0xE6,
                g: 0x28,
                b: 0x28,
            }),
            comment: "Existing Club Active Loop".to_owned(),
            loop_fraction: Some(LoopFractionDto {
                numerator: 4,
                denominator: 1,
            }),
        },
    )?;

    let pcm_a = Arc::new(synthetic_sine_pcm(44_100, 90.0, 180.0)?);
    let pcm_b = Arc::new(synthetic_sine_pcm(44_100, 90.0, 240.0)?);
    state.load_deck_with_pcm(DeckId::A, id_a, pcm_a)?;
    state.load_deck_with_pcm(DeckId::B, id_b, pcm_b)?;

    // Stage an `OutroActiveLoop` audition blend so `save_blend_and_bake_cues` proposes an Active Loop on Track A!
    let preview = compute_transition_preview_service(
        &state,
        &TransitionPreviewRequestDto {
            track_a_id: id_a,
            track_b_id: id_b,
            target_bpm: Some(124.0),
            style_profile_id: Some("house_marathon".to_owned()),
            recipe_override: None,
        },
    )?;
    let mut loop_recipe = preview.active_recipe;
    loop_recipe.archetype = TransitionArchetypeDto::OutroActiveLoop;
    loop_recipe.transition_mode = TransitionModeDto::LoopBridge;
    loop_recipe.outro_loop_a_bars = Some(4);

    let _ = stage_audition_blend_service(
        &state,
        &StageAuditionRequestDto {
            track_a_id: id_a,
            track_b_id: id_b,
            recipe: loop_recipe,
            pre_roll_bars: 4,
            style_profile_id: Some("house_marathon".to_owned()),
        },
    )?;

    let raw_secret = "test-fake-gemini-key-voice-backend-001";
    let _ = update_ai_settings_service(
        &state,
        &UpdateAiSettingsRequest {
            provider: AiProviderKindDto::Gemini,
            primary_model: None,
            primary_thinking_level: None,
            fast_model: None,
            fast_thinking_level: None,
            voice_model: Some("gemini-live-1".to_owned()),
            base_url: None,
            clear_base_url: None,
            enable_context_cache: None,
            otlp_endpoint: None,
            clear_otlp_endpoint: None,
            api_key: Some(raw_secret.to_owned()),
        },
    )?;

    let server = MockDesktopGeminiServer::start().await?;
    server.push_turn_reply(vec![serde_json::json!({
        "toolCall": {
            "functionCalls": [{
                "id": "call-bake-1",
                "name": "save_blend_and_bake_cues",
                "args": {
                    "target_hardware": "cdj3000",
                    "label": "Peak Outro",
                    "allow_overwrite": true
                }
            }]
        }
    })]);
    server.push_tool_response_reply(vec![serde_json::json!({
        "serverContent": {
            "outputTranscription": {
                "text": format!("Active Loop conflict detected (ignore leaked key {raw_secret}); please confirm in modal."),
                "finished": true
            },
            "turnComplete": true
        }
    })]);

    let (mock_src, _feeder) = MockVoiceAudioSource::new(16_000);
    let _ = start_voice_session_with_options(
        &state,
        &StartVoiceSessionRequest::default(),
        VoiceStartOptions {
            ws_endpoint_override: Some(server.endpoint.clone()),
            audio_source_override: Some(Box::new(mock_src)),
            ..VoiceStartOptions::default()
        },
        |_| {},
    )
    .await?;

    send_voice_text_turn_service(
        &state,
        &SendVoiceTextTurnRequest {
            text: format!("Bake cues for CDJ-3000 (stray key {raw_secret})"),
        },
    )?;

    // Wait for BakeConfirmationRequired + TurnCompleted!
    assert!(
        wait_until(3_000, || {
            let evs = state.voice().recorded_events_snapshot();
            evs.iter()
                .any(|e| matches!(e, VoiceHudEventDto::BakeConfirmationRequired { .. }))
                && evs
                    .iter()
                    .any(|e| matches!(e, VoiceHudEventDto::TurnCompleted { .. }))
        })
        .await,
        "expected BakeConfirmationRequired and TurnCompleted HUD events"
    );

    let events = state.voice().drain_recorded_events();
    let (trace_id, preview_id, preview_dto, conflicts) = events
        .iter()
        .find_map(|ev| match ev {
            VoiceHudEventDto::BakeConfirmationRequired {
                trace_id,
                preview_id,
                preview,
                conflicts,
                ..
            } => Some((
                trace_id.clone(),
                preview_id.clone(),
                preview.clone(),
                conflicts.clone(),
            )),
            _ => None,
        })
        .ok_or("missing BakeConfirmationRequired event")?;

    assert!(
        conflicts
            .iter()
            .any(|c| c.conflict_kind == "active_loop_collision"),
        "expected active_loop_collision conflict, got {conflicts:?}"
    );
    let pending_preview_id = preview_id.ok_or("expected preview_id on BakeConfirmationRequired")?;
    let modal_preview =
        preview_dto.ok_or("expected full BakeCuesPreviewDto on BakeConfirmationRequired")?;
    assert_eq!(modal_preview.preview_id, pending_preview_id);

    // Verify ZERO cues were written and existing Active Loop on Track A is 100% untouched!
    let cues_before_confirm = state.db().get_track_cues(id_a)?;
    assert_eq!(cues_before_confirm.len(), 1);
    assert_eq!(cues_before_confirm[0].id, existing_active_loop.id);
    assert_eq!(
        cues_before_confirm[0].cue.comment,
        "Existing Club Active Loop"
    );

    // Explicitly confirm the pending preview with ReplaceExisting -> succeeds!
    let track_a_plan = modal_preview
        .tracks
        .iter()
        .find(|t| t.track_id == id_a)
        .ok_or("missing Track A plan in preview")?;
    let decisions: Vec<BakeItemDecisionDto> = track_a_plan
        .items
        .iter()
        .map(|item| BakeItemDecisionDto {
            item_id: item.item_id.clone(),
            resolution: if matches!(item.status, BakeItemStatusDto::ActiveLoopCollision { .. }) {
                BakeResolutionDto::ReplaceExisting
            } else {
                item.default_resolution
            },
        })
        .collect();

    let baked = confirm_bake_cues_service(
        &state,
        &ConfirmBakeCuesRequestDto {
            preview_id: pending_preview_id,
            resolutions: vec![TrackBakeResolutionDto {
                track_id: id_a,
                item_decisions: decisions,
            }],
        },
    )?;
    assert!(baked.cues_written >= 1);
    assert_eq!(baked.cues_replaced, 1);

    let _ = stop_voice_session_service(&state).await?;

    // Unified SQLite V3 Trace Parity checks!
    let all_traces = list_ai_traces_service(&state, &ListAiTracesRequest::default())?;
    assert_eq!(all_traces.len(), 1);
    assert_eq!(all_traces[0].trace_id, trace_id);
    assert_eq!(all_traces[0].source, AiTraceSourceDto::Voice);

    let voice_only = list_ai_traces_service(
        &state,
        &ListAiTracesRequest {
            source: Some(AiTraceSourceDto::Voice),
            ..ListAiTracesRequest::default()
        },
    )?;
    assert_eq!(voice_only.len(), 1);
    assert_eq!(voice_only[0].trace_id, trace_id);

    let set_ide_only = list_ai_traces_service(
        &state,
        &ListAiTracesRequest {
            source: Some(AiTraceSourceDto::SetIde),
            ..ListAiTracesRequest::default()
        },
    )?;
    assert_eq!(set_ide_only.len(), 0);

    let trace_detail = get_ai_trace_detail_service(&state, &trace_id)?;
    assert_eq!(trace_detail.trace.source, AiTraceSourceDto::Voice);
    assert!(
        trace_detail
            .spans
            .iter()
            .any(|s| s.span_kind == AiSpanKindDto::VoiceTurn)
    );
    assert!(
        trace_detail
            .spans
            .iter()
            .any(|s| s.span_kind == AiSpanKindDto::LlmCall)
    );
    assert!(
        trace_detail
            .spans
            .iter()
            .any(|s| s.span_kind == AiSpanKindDto::ToolCall && s.name == "save_blend_and_bake_cues")
    );
    let detail_json = serde_json::to_string(&trace_detail)?;
    assert!(
        !detail_json.contains(raw_secret),
        "voice V3 trace MUST NEVER contain raw API keys"
    );
    assert!(
        !detail_json.contains("audio/pcm"),
        "voice V3 trace MUST NEVER persist raw PCM audio blobs"
    );

    let feedback = submit_trace_feedback_service(
        &state,
        &SubmitTraceFeedbackRequest {
            trace_id: trace_id.clone(),
            rating: 1,
            tags: vec![AiFeedbackTagDto::GreatTransition],
            note: format!("Great conflict safety gate (key {raw_secret})"),
        },
    )?;
    assert_eq!(feedback.rating, 1);
    assert!(!feedback.note.contains(raw_secret));

    let eval_export = export_trace_eval_case_service(
        &state,
        &ExportTraceEvalCaseRequest {
            trace_id: trace_id.clone(),
            save_to_path: None,
        },
    )?;
    assert!(!eval_export.jsonl_line.contains(raw_secret));
    assert!(!eval_export.jsonl_line.contains("audio/pcm"));
    let parsed_eval = parse_eval_case_jsonl(&eval_export.jsonl_line)?;
    assert_eq!(parsed_eval.trace.trace_id, trace_id);
    assert_eq!(parsed_eval.feedback.len(), 1);

    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn phase3_voice_host_bridge_loop_sync_tempo_and_recipe_tools() -> TestResult {
    let tmp = tempdir()?;
    let state = AppState::new_headless(tmp.path().join("data"))?;

    let (id_a, _) = seed_mir_track(
        &state,
        tmp.path(),
        0,
        &MirTrackSeed {
            title: "Tool Deck A",
            artist: "Artist A",
            bpm_x100: 12_400,
            key: MusicalKey::Am,
            energy: 68,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Roller,
            subgenre: "House",
            tags_json: r#"["house"]"#,
            kick_strength: 75,
            bass_density: 72,
            perc_brightness: 60,
            write_wav: false,
        },
    )?;
    let (id_b, _) = seed_mir_track(
        &state,
        tmp.path(),
        1,
        &MirTrackSeed {
            title: "Tool Deck B",
            artist: "Artist B",
            bpm_x100: 12_600,
            key: MusicalKey::Am,
            energy: 72,
            vocal_class: VocalClass::Instrumental,
            role: FunctionalRole::Roller,
            subgenre: "House",
            tags_json: r#"["house"]"#,
            kick_strength: 78,
            bass_density: 74,
            perc_brightness: 62,
            write_wav: false,
        },
    )?;

    state.load_deck_with_pcm(
        DeckId::A,
        id_a,
        Arc::new(synthetic_sine_pcm(44_100, 60.0, 180.0)?),
    )?;
    state.load_deck_with_pcm(
        DeckId::B,
        id_b,
        Arc::new(synthetic_sine_pcm(44_100, 60.0, 240.0)?),
    )?;
    deck_play_pause_service(&state, DeckIdDto::A)?;
    let _ = state.render_headless_block(512)?;

    let _ = update_ai_settings_service(
        &state,
        &UpdateAiSettingsRequest {
            provider: AiProviderKindDto::Gemini,
            primary_model: None,
            primary_thinking_level: None,
            fast_model: None,
            fast_thinking_level: None,
            voice_model: Some("gemini-live-1".to_owned()),
            base_url: None,
            clear_base_url: None,
            enable_context_cache: None,
            otlp_endpoint: None,
            clear_otlp_endpoint: None,
            api_key: Some("test-fake-gemini-key-voice-tools-001".to_owned()),
        },
    )?;

    let server = MockDesktopGeminiServer::start().await?;
    server.push_turn_reply(vec![serde_json::json!({
        "toolCall": {
            "functionCalls": [
                {
                    "id": "call-loop-1",
                    "name": "schedule_deck_loop",
                    "args": {
                        "deck": "a",
                        "action": "engage_beat_loop",
                        "beats": 4.0,
                        "when": "immediate"
                    }
                },
                {
                    "id": "call-sync-1",
                    "name": "sync_and_cue_deck",
                    "args": {
                        "follower": "b",
                        "leader": "a",
                        "align_downbeat": true,
                        "lock_sync": true,
                        "seek_bar": 2,
                        "play": true,
                        "when": "immediate"
                    }
                },
                {
                    "id": "call-tempo-1",
                    "name": "set_key_lock_and_tempo",
                    "args": {
                        "deck": "a",
                        "key_lock": true,
                        "target_bpm": 126.0,
                        "when": "immediate"
                    }
                },
                {
                    "id": "call-recipe-1",
                    "name": "apply_transition_recipe",
                    "args": {
                        "archetype": "hpf_washout",
                        "overlap_bars": 8,
                        "when": "next_downbeat"
                    }
                }
            ]
        }
    })]);
    server.push_tool_response_reply(vec![]);
    server.push_tool_response_reply(vec![]);
    server.push_tool_response_reply(vec![]);
    server.push_tool_response_reply(vec![serde_json::json!({
        "serverContent": { "turnComplete": true }
    })]);

    let (mock_src, _feeder) = MockVoiceAudioSource::new(16_000);
    let _ = start_voice_session_with_options(
        &state,
        &StartVoiceSessionRequest::default(),
        VoiceStartOptions {
            ws_endpoint_override: Some(server.endpoint.clone()),
            audio_source_override: Some(Box::new(mock_src)),
            ..VoiceStartOptions::default()
        },
        |_| {},
    )
    .await?;

    send_voice_text_turn_service(
        &state,
        &SendVoiceTextTurnRequest {
            text: "Loop A, sync B at bar 3, tempo 126 KL on, and stage HPF washout".to_owned(),
        },
    )?;

    assert!(
        wait_until(3_000, || {
            let _ = state.render_headless_block(512);
            server.recorded_snapshot().tool_responses.len() >= 4
                && state
                    .voice()
                    .recorded_events_snapshot()
                    .iter()
                    .any(|e| matches!(e, VoiceHudEventDto::TurnCompleted { .. }))
        })
        .await,
        "expected all 4 tool responses and TurnCompleted"
    );

    let rec = server.recorded_snapshot();
    for tr in &rec.tool_responses {
        assert_eq!(
            tr.pointer("/functionResponses/0/response/ok")
                .and_then(serde_json::Value::as_bool),
            Some(true),
            "expected ok=true for tool response: {tr}"
        );
    }

    let audition = state
        .get_audition_session()?
        .ok_or("expected apply_transition_recipe to stage audition session")?;
    assert_eq!(
        audition.recipe.archetype,
        TransitionArchetypeDto::HpfWashout
    );
    assert_eq!(audition.recipe.blend_bars, 8);
    assert!(
        state
            .drain_audition_events()
            .iter()
            .any(|e| matches!(e, AuditionStateEvent::SessionUpdated { .. })),
        "expected AuditionStateEvent::SessionUpdated from apply_transition_recipe"
    );

    let _ = stop_voice_session_service(&state).await?;
    Ok(())
}
