//! Integration tests for `opendj-db` Migration `V2` (`V2_MIR_AND_SET_PLANS_SCHEMA`),
//! `track_mir_fts` triggers, coalesced `TrackAnalysisUpdate` MIR+phrases writes, atomic
//! `apply_bar_one_reanchor`, UUID ↔ `i64` resolvers, planner candidate loading, offline ANLZ
//! bootstrap (`mir_version = 0`), audio-pass backfill preserving manual beatgrids, and
//! `set_plans` / `set_plan_revisions` / `set_plan_track_refs` / `set_plan_messages` cascades.

#![allow(unused_crate_dependencies)]

use std::error::Error;
use std::fs;

use opendj_core::{
    AnalysisBundle, BeatAnalysisMode, BeatEntry, BeatFeatureFrame, BeatGrid, CURRENT_MIR_VERSION,
    Cue, CueSlot, EmbeddingQuant, EmbeddingScope, FunctionalRole, MirPhraseSummaryPatch,
    MusicalKey, PWAV_COLUMNS, PWV2_COLUMNS, PWV4_COLUMNS, PWV6_COLUMNS, PhraseEntry, PhraseLabel,
    PhraseMood, SongStructure, TrackFileFormat, TrackId, TrackMetadata, TrackMirFeatures,
    TrackPhrase, VocalClass, VocalPresence, VocalSource, WaveformSet, pack_beat_features,
};
use opendj_db::{
    AppendSetPlanMessageInput, AudioBackfillPayload, CURRENT_SCHEMA_VERSION,
    CommitSetRevisionInput, CreateSetPlanInput, LibraryDb, OFFLINE_ANLZ_BOOTSTRAP_SEGMENTER_ID,
    PlannerCandidateFilter, SetPlanAuthor, SetPlanMessageRole, SetPlanTrackRefInput,
    TrackAnalysisUpdate, TrackEmbeddingInput, TrackSelector, TrackUpsert, V1_INITIAL_SCHEMA,
    backfill_library_mir_with, bootstrap_library_mir_from_anlz, configure_connection,
    run_migrations,
};
use opendj_formats::anlz::{AnlzFile, extract_triplet};
use rusqlite::{Connection, params};
use tempfile::tempdir;

type TestResult = Result<(), Box<dyn Error>>;

fn sample_track(path: &str, title: &str, artist: &str, bpm_x100: u16) -> TrackUpsert {
    let mut up = TrackUpsert::from_metadata(TrackMetadata {
        id: TrackId::new(),
        numeric_id: None,
        audio_hash: None,
        file_path: path.to_owned(),
        file_format: TrackFileFormat::Flac,
        file_size_bytes: 32_000_000,
        title: title.to_owned(),
        artist: artist.to_owned(),
        album: Some("Club Anthology".to_owned()),
        album_artist: None,
        remixer: None,
        composer: None,
        genre: Some("House".to_owned()),
        label: Some("Solid Grooves".to_owned()),
        comment: None,
        isrc: None,
        track_number: Some(1),
        disc_number: Some(1),
        year: Some(2025),
        duration_ms: 360_000,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: Some(1_411),
        bpm_x100: Some(bpm_x100),
        key: Some(MusicalKey::Am),
        rating: 4,
        color_id: None,
        play_count: 2,
        date_added: None,
        artwork_id: None,
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: None,
    });
    up.analyzed_at = Some(1_750_000_000);
    up.lufs_x100 = Some(-850);
    up
}

fn sample_grid(offset: u32) -> Result<BeatGrid, Box<dyn Error>> {
    let mut entries = Vec::new();
    for i in 0..16_u32 {
        let beat_num = u16::try_from(((i64::from(i) - i64::from(offset)).rem_euclid(4)) + 1)?;
        entries.push(BeatEntry::new(beat_num, 12_800, 100 + i * 468, 500)?);
    }
    Ok(BeatGrid {
        mode: BeatAnalysisMode::Normal,
        beat_adjust_offset: 0,
        beat_num_offset: offset,
        entries,
    })
}

fn sample_phrases() -> Vec<TrackPhrase> {
    vec![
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
            energy: 35,
            lufs_x100: -1150,
            bass_energy: 40,
            mid_energy: 25,
            high_energy: 50,
            kick_presence: 55,
            vocal_ratio_x1000: 0,
            vocal_class: VocalClass::Instrumental,
            tonal_strength_x1000: 180,
            chroma: Some([1.0 / 12.0; 12]),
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
            label: PhraseLabel::Drop,
            pssi_kind: 5,
            energy: 88,
            lufs_x100: -720,
            bass_energy: 90,
            mid_energy: 70,
            high_energy: 78,
            kick_presence: 92,
            vocal_ratio_x1000: 140,
            vocal_class: VocalClass::Chops,
            tonal_strength_x1000: 760,
            chroma: Some([
                0.25, 0.0, 0.05, 0.0, 0.20, 0.0, 0.0, 0.05, 0.0, 0.40, 0.0, 0.05,
            ]),
            is_mix_in_ok: false,
            is_mix_out_ok: false,
        },
    ]
}

fn sample_mir(subgenre: &str, role: FunctionalRole, tags_json: &str) -> TrackMirFeatures {
    let frames = vec![
        BeatFeatureFrame {
            sub_bass: 200,
            upper_bass: 180,
            mid_vocal: 150,
            high_perc: 140,
            lufs_rel_u8: 220,
            kick_strength: 210,
            vocal_prob: 20,
            tonal_strength: 180,
            spectral_flux: 160,
            centroid_norm: 110,
            dom_pitch_class: 9,
            chroma_conc: 190,
        };
        16
    ];
    TrackMirFeatures {
        mir_version: CURRENT_MIR_VERSION,
        lra_x100: Some(460),
        key_confidence_x1000: Some(880),
        tonal_strength_x1000: 720,
        chroma: Some([
            0.20, 0.02, 0.04, 0.02, 0.22, 0.02, 0.02, 0.04, 0.02, 0.36, 0.02, 0.02,
        ]),
        energy_overall: 76,
        energy_peak: 90,
        bass_density: 72,
        mid_density: 64,
        kick_strength: 86,
        offbeat_bass_ratio: 58,
        perc_brightness: 49,
        groove_swing_x1000: 615,
        breakdown_depth_db_x100: 780,
        vocal_ratio_x1000: 120,
        vocal_class: VocalClass::Chops,
        vocal_source: VocalSource::OnnxYamnet,
        intro_mix_start_bar: 0,
        intro_mix_bars: 16,
        intro_atonal: true,
        outro_mix_start_bar: 96,
        outro_mix_bars: 16,
        outro_atonal: true,
        phrase_confidence_x1000: 810,
        bar_one_verified: false,
        segmenter_id: "four_on_the_floor_dp_v1".to_owned(),
        functional_role: Some(role),
        subgenre_primary: Some(subgenre.to_owned()),
        tags_json: tags_json.to_owned(),
        beat_features_blob: Some(pack_beat_features(&frames)),
    }
}

#[test]
fn v1_to_v2_upgrade_on_populated_db_is_lossless_and_idempotent() -> TestResult {
    let dir = tempdir()?;
    let db_path = dir.path().join("upgrade_v1_v2.db");

    // 1. Manually construct a genuine populated V1 database.
    {
        let conn = Connection::open(&db_path)?;
        configure_connection(&conn)?;
        conn.execute_batch(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY NOT NULL, name TEXT NOT NULL, applied_at INTEGER NOT NULL);",
        )?;
        conn.execute_batch(V1_INITIAL_SCHEMA)?;
        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (1, 'initial_schema', 1700000000)",
            [],
        )?;

        let uuid = TrackId::new().to_string();
        conn.execute(
            "INSERT INTO tracks (uuid, file_path, format, title, artist, duration_ms, sample_rate_hz, bpm_x100, analyzed_at, created_at, updated_at) \
             VALUES (?1, '/music/v1_classic.flac', 'flac', 'V1 Classic', 'Old School DJ', 310000, 44100, 12800, 1700000100, 1700000000, 1700000000)",
            params![uuid],
        )?;
        let tid = conn.last_insert_rowid();
        conn.execute(
            "INSERT INTO beat_grids (track_id, mode, beat_adjust_offset, beat_num_offset, pqtz_checksum, updated_at) VALUES (?1, 1, 0, 0, 12901, 1700000000)",
            params![tid],
        )?;
        conn.execute(
            "INSERT INTO beat_entries (track_id, beat_index, beat_num, bpm_x100, time_ms, time_us) VALUES (?1, 0, 1, 12800, 100, 0)",
            params![tid],
        )?;
        conn.execute(
            "INSERT INTO cues (track_id, slot, is_active_loop, in_ms, in_us, comment, created_at, updated_at) VALUES (?1, 0, 0, 100, 0, 'Hot A', 1700000000, 1700000000)",
            params![tid],
        )?;
        drop(conn);
    }

    // 2. Open with LibraryDb -> automatically applies V2 migration cleanly.
    {
        let db = LibraryDb::open(&db_path)?;
        assert_eq!(db.schema_version()?, CURRENT_SCHEMA_VERSION);
        let migrations = db.applied_migrations()?;
        assert_eq!(migrations.len(), 3);
        assert_eq!(migrations[0].version, 1);
        assert_eq!(migrations[1].version, 2);
        assert_eq!(migrations[2].version, 3);

        let track = db
            .get_track_by_path("/music/v1_classic.flac")?
            .ok_or("V1 track lost during upgrade")?;
        assert_eq!(track.metadata.title, "V1 Classic");
        assert_eq!(db.get_track_cues(track.id)?.len(), 1);
        assert_eq!(db.get_beat_grid(track.id)?.map(|g| g.len()), Some(1));

        // V1 analyzed track immediately shows up in MIR backfill queue!
        let needs_mir = db.list_tracks_needing_mir_backfill(CURRENT_MIR_VERSION, 10)?;
        assert_eq!(needs_mir.len(), 1);
        assert_eq!(needs_mir[0].track_id, track.id);
        assert_eq!(needs_mir[0].current_mir_version, None);
    }

    // 3. Re-running migrations is strictly idempotent (0 newly applied).
    let mut raw = Connection::open(&db_path)?;
    assert_eq!(run_migrations(&mut raw)?, 0);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn mir_fts_triggers_reanchor_resolvers_planner_and_embeddings() -> TestResult {
    let db = LibraryDb::open_in_memory()?;

    let t1_up = sample_track("/lib/pawsa.flac", "Angel Dust", "PAWSA", 12_300);
    let t2_up = sample_track("/lib/keinemusik.flac", "Move", "Adam Port", 12_000);
    let u1 = t1_up.metadata.id;
    let u2 = t2_up.metadata.id;
    let id1 = db.upsert_track(t1_up)?;
    let id2 = db.upsert_track(t2_up)?;

    // 1. Batched TrackAnalysisUpdate writes beatgrid + MIR + phrases in one coalesced WAL tx.
    let writer = db.writer();
    let mir1 = sample_mir(
        "Minimal Tech House",
        FunctionalRole::Roller,
        r#"{"moods":["hypnotic","swung"],"elements":["rolling_bass","vocal_chops"]}"#,
    );
    let phrases1 = sample_phrases();
    writer.update_analysis(TrackAnalysisUpdate {
        target: TrackSelector::Id(id1),
        audio_hash: None,
        duration_ms: None,
        sample_rate_hz: None,
        channels: None,
        bitrate_kbps: None,
        bpm_x100: Some(12_300),
        key: Some(MusicalKey::D),
        lufs_x100: Some(-820),
        true_peak_x100: Some(-20),
        auto_gain_x100: Some(-580),
        anlz_dir: None,
        anlz_version: Some(2),
        analyzed_at: Some(1_760_000_000),
        beat_grid: Some(sample_grid(0)?),
        mir_features: Some(mir1.clone()),
        phrases: Some(phrases1.clone()),
    })?;
    writer.flush()?;

    let bundle1 = db
        .get_track_mir_and_phrases(id1)?
        .ok_or("missing persisted MIR bundle")?;
    assert_eq!(bundle1.mir, mir1);
    assert_eq!(bundle1.phrases, phrases1);

    // 2. track_mir_fts triggers (INSERT -> UPDATE -> DELETE) + unified search_tracks_mir_fts!
    let hit_subgenre = db.search_tracks_mir_fts("Minimal", 0, 10)?;
    assert_eq!(hit_subgenre.total_count, 1);
    assert_eq!(hit_subgenre.tracks[0].id, id1);

    let hit_tags = db.search_tracks_mir_fts("hypnotic", 0, 10)?;
    assert_eq!(hit_tags.total_count, 1);
    assert_eq!(hit_tags.tracks[0].id, id1);

    let hit_title = db.search_tracks_mir_fts("PAWSA", 0, 10)?;
    assert_eq!(hit_title.total_count, 1);
    assert_eq!(hit_title.tracks[0].id, id1);

    // Update MIR tags -> old tag disappears, new tag matches immediately!
    let mut mir1_updated = mir1.clone();
    mir1_updated.subgenre_primary = Some("Peak Techno".to_owned());
    mir1_updated.functional_role = Some(FunctionalRole::PeakWeapon);
    mir1_updated.tags_json = r#"{"moods":["driving","acid"]}"#.to_owned();
    db.upsert_track_mir(id1, mir1_updated, phrases1.clone())?;

    assert_eq!(db.search_tracks_mir_fts("hypnotic", 0, 10)?.total_count, 0);
    assert_eq!(db.search_tracks_mir_fts("acid", 0, 10)?.total_count, 1);
    assert_eq!(
        db.search_tracks_mir_fts("peak_weapon", 0, 10)?.total_count,
        1
    );

    db.with_reader(|conn| {
        conn.execute(
            "INSERT INTO track_mir_fts(track_mir_fts) VALUES('integrity-check')",
            [],
        )?;
        Ok(())
    })?;

    // 3. load_planner_candidates omits beat_features_blob for fast hydration.
    let mir2 = sample_mir(
        "Afro House",
        FunctionalRole::Opener,
        r#"{"moods":["warm"]}"#,
    );
    db.upsert_track_mir(id2, mir2, Vec::new())?;

    let all_candidates = db.load_planner_candidates(&PlannerCandidateFilter::default())?;
    assert_eq!(all_candidates.len(), 2);
    assert!(
        all_candidates
            .iter()
            .all(|c| c.mir.beat_features_blob.is_none())
    );

    let filtered = db.load_planner_candidates(&PlannerCandidateFilter {
        functional_role: Some(FunctionalRole::PeakWeapon),
        min_intro_mix_bars: Some(16),
        ..PlannerCandidateFilter::default()
    })?;
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].track_id, id1);

    // 4. Atomic apply_bar_one_reanchor updates beatgrid, phrases, and bar_one_verified = true.
    let reanchored_grid = sample_grid(2)?;
    let patch = MirPhraseSummaryPatch {
        intro_mix_start_bar: 0,
        intro_mix_bars: 8,
        intro_atonal: false,
        outro_mix_start_bar: 80,
        outro_mix_bars: 16,
        outro_atonal: true,
        breakdown_depth_db_x100: 650,
        phrase_confidence_x1000: 940,
        bar_one_verified: true,
        segmenter_id: "four_on_the_floor_dp_v1".to_owned(),
    };
    db.apply_bar_one_reanchor(id1, reanchored_grid.clone(), phrases1, patch)?;
    let loaded_grid = db.get_beat_grid(id1)?.ok_or("missing reanchored grid")?;
    assert_eq!(loaded_grid.beat_num_offset, 2);
    assert_eq!(loaded_grid.entries[2].beat_num, 1);
    assert_eq!(
        db.get_beat_grid_checksum(id1)?,
        Some(reanchored_grid.pqtz_checksum())
    );
    let reloaded_mir = db.get_track_mir(id1)?.ok_or("missing mir after reanchor")?;
    assert!(reloaded_mir.bar_one_verified);
    assert_eq!(reloaded_mir.intro_mix_bars, 8);
    assert_eq!(reloaded_mir.phrase_confidence_x1000, 940);
    // Reanchor must preserve existing beat_features_blob & unrelated MIR fields!
    assert!(reloaded_mir.beat_features_blob.is_some());
    assert_eq!(
        reloaded_mir.subgenre_primary.as_deref(),
        Some("Peak Techno")
    );

    // 5. UUID <-> i64 batch resolvers (missing IDs/UUIDs omitted cleanly).
    let missing_uuid = TrackId::new();
    let by_uuid = db.resolve_track_ids_by_uuid(&[u1, u2, missing_uuid])?;
    assert_eq!(by_uuid.len(), 2);
    assert_eq!(by_uuid.get(&u1), Some(&id1));
    assert_eq!(by_uuid.get(&u2), Some(&id2));

    let by_id = db.resolve_track_uuids_by_id(&[id1, id2, 999_999])?;
    assert_eq!(by_id.len(), 2);
    assert_eq!(by_id.get(&id1), Some(&u1));
    assert_eq!(by_id.get(&id2), Some(&u2));

    // 6. Embeddings upsert + priority-playlist ordering for Stage-2 backfill.
    let pl_id = db.create_playlist(None, "Set IDE Crate", false, None)?;
    db.add_tracks_to_playlist(pl_id, vec![id2])?;
    let queue = db.list_tracks_needing_embeddings("laion_clap_music_v1", Some(pl_id), 10)?;
    assert_eq!(queue.len(), 2);
    assert_eq!(
        queue[0].track_id, id2,
        "priority playlist track must sort first"
    );
    assert_eq!(queue[1].track_id, id1);

    db.upsert_track_embeddings(
        id2,
        "laion_clap_music_v1",
        vec![
            TrackEmbeddingInput {
                scope: EmbeddingScope::Track,
                dims: 4,
                quant: EmbeddingQuant::F16,
                vector: vec![0_u8; 8],
                norm_scale: 1.0,
            },
            TrackEmbeddingInput {
                scope: EmbeddingScope::Intro,
                dims: 4,
                quant: EmbeddingQuant::F16,
                vector: vec![1_u8; 8],
                norm_scale: 1.0,
            },
        ],
    )?;
    let stored_emb = db.get_track_embeddings(id2, "laion_clap_music_v1")?;
    assert_eq!(stored_emb.len(), 2);

    let queue_after = db.list_tracks_needing_embeddings("laion_clap_music_v1", Some(pl_id), 10)?;
    assert_eq!(queue_after.len(), 1);
    assert_eq!(queue_after[0].track_id, id1);

    // 7. Deleting track cascades MIR, phrases, embeddings, and removes from track_mir_fts!
    assert!(db.delete_track(id1)?);
    assert!(db.get_track_mir(id1)?.is_none());
    assert_eq!(db.get_track_phrases(id1)?, Vec::new());
    assert_eq!(db.search_tracks_mir_fts("acid", 0, 10)?.total_count, 0);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn set_plans_revisions_messages_and_foreign_key_cascades() -> TestResult {
    let db = LibraryDb::open_in_memory()?;
    let t1 = sample_track("/sets/01.flac", "Opener", "DJ One", 12_200);
    let t2 = sample_track("/sets/02.flac", "Peak", "DJ Two", 12_600);
    let u1 = t1.metadata.id;
    let u2 = t2.metadata.id;
    let id1 = db.upsert_track(t1)?;
    let id2 = db.upsert_track(t2)?;

    let plan = db.create_set_plan(CreateSetPlanInput {
        id: "plan-uuid-001".to_owned(),
        title: "2h Warehouse Warmup".to_owned(),
        prompt: "Build from deep house to minimal tech".to_owned(),
        style_profile_id: "house_marathon".to_owned(),
        target_duration_sec: Some(7_200),
        target_track_count: Some(32),
    })?;
    assert_eq!(plan.active_revision, 0);
    assert_eq!(plan.target_track_count, Some(32));

    let rev1 = db.commit_set_plan_revision(CommitSetRevisionInput {
        plan_id: plan.id.clone(),
        parent_revision: None,
        author: SetPlanAuthor::Solver,
        summary: "Initial beam solve".to_owned(),
        plan_json: r#"{"slots":[1,2]}"#.to_owned(),
        patch_json: None,
        inverse_patch_json: None,
        lint_errors: 0,
        lint_warnings: 1,
        track_refs: vec![
            SetPlanTrackRefInput {
                slot_index: 0,
                track_uuid: u1,
            },
            SetPlanTrackRefInput {
                slot_index: 1,
                track_uuid: u2,
            },
        ],
    })?;
    assert_eq!(rev1.revision_num, 1);

    let rev2 = db.commit_set_plan_revision(CommitSetRevisionInput {
        plan_id: plan.id.clone(),
        parent_revision: Some(1),
        author: SetPlanAuthor::Agent,
        summary: "Swapped slot 1 to higher energy".to_owned(),
        plan_json: r#"{"slots":[1,2],"v":2}"#.to_owned(),
        patch_json: Some(r#"[{"op":"add","path":"/v","value":2}]"#.to_owned()),
        inverse_patch_json: Some(r#"[{"op":"remove","path":"/v"}]"#.to_owned()),
        lint_errors: 0,
        lint_warnings: 0,
        track_refs: vec![
            SetPlanTrackRefInput {
                slot_index: 0,
                track_uuid: u1,
            },
            SetPlanTrackRefInput {
                slot_index: 1,
                track_uuid: u2,
            },
        ],
    })?;
    assert_eq!(rev2.revision_num, 2);
    assert_eq!(
        rev2.inverse_patch_json.as_deref(),
        Some(r#"[{"op":"remove","path":"/v"}]"#)
    );

    let loaded = db.get_set_plan(&plan.id)?.ok_or("missing set plan")?;
    assert_eq!(loaded.plan.active_revision, 2);
    assert_eq!(
        loaded.active_revision.as_ref().map(|r| r.revision_num),
        Some(2)
    );
    assert_eq!(db.list_set_plan_revisions(&plan.id)?.len(), 2);

    // Revert active revision back to 1.
    let reverted = db.revert_set_plan_revision(&plan.id, 1)?;
    assert_eq!(reverted.active_revision, 1);

    // Append set_plan_messages including Gemini thoughtSignature in provider_metadata_json.
    let m1 = db.append_set_plan_message(AppendSetPlanMessageInput {
        plan_id: plan.id.clone(),
        turn_id: "turn-1".to_owned(),
        role: SetPlanMessageRole::User,
        content_json: r#"{"text":"Swap slot 2"}"#.to_owned(),
        provider_metadata_json: None,
    })?;
    let m2 = db.append_set_plan_message(AppendSetPlanMessageInput {
        plan_id: plan.id.clone(),
        turn_id: "turn-1".to_owned(),
        role: SetPlanMessageRole::Assistant,
        content_json: r#"{"text":"Proposed swap"}"#.to_owned(),
        provider_metadata_json: Some(r#"{"thoughtSignature":"sig_abc123"}"#.to_owned()),
    })?;
    let msgs = db.list_set_plan_messages(&plan.id)?;
    assert_eq!(msgs, vec![m1, m2]);
    assert_eq!(
        msgs[1].provider_metadata_json.as_deref(),
        Some(r#"{"thoughtSignature":"sig_abc123"}"#)
    );

    // Deleting track id1 cascades ONLY its row in set_plan_track_refs (plan stays intact!).
    assert_eq!(db.get_set_plan_track_refs(&plan.id)?.len(), 2);
    assert!(db.delete_track(id1)?);
    let remaining_refs = db.get_set_plan_track_refs(&plan.id)?;
    assert_eq!(remaining_refs.len(), 1);
    assert_eq!(remaining_refs[0], (1, id2, u2));

    // Deleting set plan cascades revisions, track_refs, and messages cleanly.
    assert!(db.delete_set_plan(&plan.id)?);
    assert!(db.get_set_plan(&plan.id)?.is_none());
    assert_eq!(db.list_set_plan_revisions(&plan.id)?, Vec::new());
    assert_eq!(db.list_set_plan_messages(&plan.id)?, Vec::new());
    assert_eq!(db.get_set_plan_track_refs(&plan.id)?, Vec::new());
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn offline_anlz_bootstrap_and_audio_backfill_preserve_manual_beatgrid_and_cues() -> TestResult {
    let dir = tempdir()?;
    let anlz_dir = dir.path().join("anlz_track");
    fs::create_dir_all(&anlz_dir)?;

    let manual_grid = sample_grid(3)?;
    let orig_cue = Cue {
        slot: CueSlot::hot(1)?,
        is_active_loop: false,
        in_time_ms: 1_500,
        in_time_us: 0,
        out_time_ms: None,
        out_time_us: 0,
        color: None,
        comment: "User Cue B".to_owned(),
        loop_fraction: None,
        in_seek_info: None,
        out_seek_info: None,
        mpeg_info: None,
    };
    let bundle = AnalysisBundle {
        track_id: TrackId::new(),
        audio_hash: None,
        audio_path: "?/legacy.flac".to_owned(),
        total_samples: 44_100 * 30,
        sample_rate_hz: 44_100,
        beat_grid: Some(manual_grid.clone()),
        key: None,
        loudness: None,
        waveforms: WaveformSet {
            pwav: vec![0x55; PWAV_COLUMNS],
            pwv2: vec![0x08; PWV2_COLUMNS],
            pwv3: vec![0x66; 200],
            pwv4: vec![[3, -3, 3, 3, 3, 3]; PWV4_COLUMNS],
            pwv5: vec![0x9240; 200],
            pwv6: vec![[30, 50, 40]; PWV6_COLUMNS],
            pwv7: vec![[40, 60, 50]; 200],
            pwvc: [100, 100, 100],
        },
        cues: vec![orig_cue.clone()],
        seek_table: None,
        song_structure: None,
        vocal_presence: Some(VocalPresence {
            hop_samples: 1_024,
            sample_rate_hz: 22_050,
            levels: vec![0, 0, 2, 3, 4, 3, 2, 0],
        }),
        mir_features: None,
        phrases: Vec::new(),
    };
    fs::write(
        anlz_dir.join("ANLZ0000.DAT"),
        AnlzFile::build_dat(&bundle)?.to_bytes()?,
    )?;
    fs::write(
        anlz_dir.join("ANLZ0000.EXT"),
        AnlzFile::build_ext(&bundle, false)?.to_bytes()?,
    )?;
    fs::write(
        anlz_dir.join("ANLZ0000.2EX"),
        AnlzFile::build_ex2(&bundle)?.to_bytes()?,
    )?;

    let db = LibraryDb::open_in_memory()?;
    let mut track = sample_track("/offline/legacy.flac", "Legacy", "Artist", 12_800);
    track.anlz_dir = Some(anlz_dir.to_string_lossy().into_owned());
    let track_id = db.upsert_track(track)?;
    db.replace_beat_grid(track_id, Some(manual_grid.clone()))?;

    // Path B: offline ANLZ-only bootstrap creates provisional mir_version = 0 without touching audio!
    let boot = bootstrap_library_mir_from_anlz(&db, 16)?;
    assert_eq!(boot.updated, 1);
    let prov = db
        .get_track_mir(track_id)?
        .ok_or("missing bootstrapped mir")?;
    assert_eq!(prov.mir_version, 0);
    assert_eq!(prov.segmenter_id, OFFLINE_ANLZ_BOOTSTRAP_SEGMENTER_ID);
    assert_eq!(prov.vocal_source, VocalSource::ImportedPvdi);

    // Path A: audio-pass backfill upgrades mir_version 0 -> 1, preserves manual beatgrid, and
    // patches ONLY PSSI (.EXT) + PVDI (.2EX) without disturbing cues/waveforms/PQTZ/PQT2!
    let pssi_new = SongStructure {
        mood: PhraseMood::High,
        end_beat: 16,
        bank: 0x0100,
        phrases: vec![PhraseEntry {
            index: 1,
            beat: 1,
            kind: 1,
            ..PhraseEntry::default()
        }],
    };
    let pvdi_new = VocalPresence {
        hop_samples: 1_024,
        sample_rate_hz: 22_050,
        levels: vec![0, 1, 2, 2, 1, 0],
    };

    let bf = backfill_library_mir_with(&db, CURRENT_MIR_VERSION, 16, |_tref, existing_grid| {
        assert_eq!(
            existing_grid,
            Some(&manual_grid),
            "audio-pass backfill MUST supply existing manual beatgrid"
        );
        Ok(Some(AudioBackfillPayload {
            mir_features: sample_mir("Deep House", FunctionalRole::Opener, "{}"),
            phrases: sample_phrases(),
            song_structure: Some(pssi_new.clone()),
            vocal_presence: Some(pvdi_new.clone()),
        }))
    })?;
    assert_eq!(bf.updated, 1);
    assert_eq!(bf.anlz_patched, 1);

    // Manual beatgrid in DB is untouched!
    assert_eq!(db.get_beat_grid(track_id)?, Some(manual_grid));
    assert_eq!(
        db.get_track_mir(track_id)?.map(|m| m.mir_version),
        Some(CURRENT_MIR_VERSION)
    );

    // Local ANLZ files now carry new PSSI + PVDI while preserving original cues & waveforms!
    let p_dat = AnlzFile::parse(&fs::read(anlz_dir.join("ANLZ0000.DAT"))?)?;
    let p_ext = AnlzFile::parse(&fs::read(anlz_dir.join("ANLZ0000.EXT"))?)?;
    let parsed_bands3 = AnlzFile::parse(&fs::read(anlz_dir.join("ANLZ0000.2EX"))?)?;
    let triplet = extract_triplet(&p_dat, Some(&p_ext), Some(&parsed_bands3))?;
    assert_eq!(triplet.song_structure.as_ref(), Some(&pssi_new));
    assert_eq!(triplet.vocal_presence.as_ref(), Some(&pvdi_new));
    assert_eq!(triplet.waveforms, bundle.waveforms);
    assert_eq!(triplet.cues, vec![orig_cue]);
    Ok(())
}
