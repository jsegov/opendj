//! Integration and performance tests for `opendj-db` Migration `V3` (`V3_AI_TRACES_SCHEMA`),
//! AI trace / span / feedback CRUD & foreign-key cascades, IEEE-754 `f16` 256 KB LUT codec,
//! multi-scope $O(1)$ cross-scope similarity, and 50,000 × 512d `f16` hydration & SIMD cosine
//! similarity benchmarks.

#![allow(unused_crate_dependencies)]

use std::error::Error;
use std::time::{Duration, Instant};

use opendj_core::trace::{
    AiFeedbackTag, AiProviderKind, AiSpanKind, AiSpanStatus, AiTraceSource, AiTraceStatus,
};
use opendj_core::{EmbeddingQuant, EmbeddingScope, TrackFileFormat, TrackId, TrackMetadata};
use opendj_db::{
    AiTraceFilter, CURRENT_SCHEMA_VERSION, CreateSetPlanInput, DbError, EmbeddingIndex,
    EmbeddingRowInput, FinishAiTraceUpdate, LibraryDb, MultiScopeEmbeddingIndex, NewAiTrace,
    NewAiTraceFeedback, NewAiTraceSpan, TrackEmbeddingInput, TrackUpsert, V1_INITIAL_SCHEMA,
    V2_MIR_AND_SET_PLANS_SCHEMA, configure_connection, decode_embedding_bytes_into, decode_f16_le,
    encode_f16_le, encode_f32_le, encode_i8, f16_to_f32, f32_to_f16, run_migrations,
};
use rusqlite::{Connection, TransactionBehavior, params};
use tempfile::tempdir;

type TestResult = Result<(), Box<dyn Error>>;

fn sample_track(path: &str, title: &str) -> TrackUpsert {
    TrackUpsert::from_metadata(TrackMetadata {
        id: TrackId::new(),
        numeric_id: None,
        audio_hash: None,
        file_path: path.to_owned(),
        file_format: TrackFileFormat::Flac,
        file_size_bytes: 16_000_000,
        title: title.to_owned(),
        artist: "Vector Artist".to_owned(),
        album: None,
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
        duration_ms: 300_000,
        sample_rate_hz: 44_100,
        channels: 2,
        bitrate_kbps: Some(1_411),
        bpm_x100: Some(12_600),
        key: None,
        rating: 4,
        color_id: None,
        play_count: 0,
        date_added: None,
        artwork_id: None,
        disable_quantize: false,
        hot_cue_auto_load: true,
        analysis_data_path: None,
    })
}

fn scalar_cosine_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = f64::from(x);
        let yd = f64::from(y);
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na <= 1e-24 || nb <= 1e-24 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

/// Fast deterministic `SplitMix64` generator producing reproducible 512d vectors.
fn make_deterministic_vec(seed: u64, dims: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(dims);
    for _ in 0..dims {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Map top 24 bits to [-1.0, 1.0].
        #[allow(clippy::cast_precision_loss)]
        let unit = ((z >> 40) as f32) * (1.0 / 8_388_608.0) - 1.0;
        out.push(unit);
    }
    out
}

#[test]
fn v1_to_v2_to_v3_upgrade_is_lossless_and_idempotent() -> TestResult {
    let dir = tempdir()?;
    let db_path = dir.path().join("upgrade_v1_v2_v3.db");

    // 1. Seed a genuine V1 database on disk.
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
            "INSERT INTO tracks (uuid, file_path, format, title, artist, duration_ms, sample_rate_hz, created_at, updated_at) \
             VALUES (?1, '/music/v1.flac', 'flac', 'V1 Original', 'Artist', 240000, 44100, 1700000000, 1700000000)",
            params![uuid],
        )?;
    }

    // 2. Simulate an existing V2 database with a persisted set_plan before upgrading to V3.
    let v2_db_path = dir.path().join("upgrade_v2_v3.db");
    {
        let conn = Connection::open(&v2_db_path)?;
        configure_connection(&conn)?;
        conn.execute_batch(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY NOT NULL, name TEXT NOT NULL, applied_at INTEGER NOT NULL);",
        )?;
        conn.execute_batch(V1_INITIAL_SCHEMA)?;
        conn.execute_batch(V2_MIR_AND_SET_PLANS_SCHEMA)?;
        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (1, 'initial_schema', 1700000000)",
            [],
        )?;
        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (2, 'mir_phrases_embeddings_set_plans', 1710000000)",
            [],
        )?;
        conn.execute(
            "INSERT INTO set_plans (id, title, prompt, style_profile_id, active_revision, created_at, updated_at) \
             VALUES ('plan-v2', 'Pre-V3 Plan', 'Sunrise set', 'house_marathon', 0, 1710000000, 1710000000)",
            [],
        )?;
    }

    // Upgrade V1 -> V2 -> V3.
    {
        let db = LibraryDb::open(&db_path)?;
        assert_eq!(db.schema_version()?, CURRENT_SCHEMA_VERSION);
        assert_eq!(CURRENT_SCHEMA_VERSION, 3);
        let migrations = db.applied_migrations()?;
        assert_eq!(migrations.len(), 3);
        assert_eq!(migrations[0].version, 1);
        assert_eq!(migrations[1].version, 2);
        assert_eq!(migrations[2].version, 3);
        assert_eq!(migrations[2].name, "ai_traces_and_feedback");
        assert!(db.get_track_by_path("/music/v1.flac")?.is_some());
    }

    // Upgrade V2 -> V3 preserves existing set_plans and enables V3 trace foreign keys.
    {
        let db = LibraryDb::open(&v2_db_path)?;
        assert_eq!(db.schema_version()?, 3);
        assert!(db.get_set_plan("plan-v2")?.is_some());

        db.insert_ai_trace(NewAiTrace {
            trace_id: "trace-v2-upgraded".to_owned(),
            source: AiTraceSource::SetIde,
            plan_id: Some("plan-v2".to_owned()),
            turn_id: Some("turn-1".to_owned()),
            provider: AiProviderKind::Gemini,
            model: "gemini-2.5-pro".to_owned(),
            status: AiTraceStatus::Ok,
            prompt_summary: "Build 2h sunrise tech house arc".to_owned(),
            context_hash: "abc123".to_owned(),
            input_tokens: 1_200,
            output_tokens: 450,
            cached_tokens: 800,
            latency_ms: 920,
            lint_errors_before: 2,
            lint_errors_after: 0,
            error_message: None,
            started_at: 1_760_000_000,
            ended_at: 1_760_000_001,
        })?;
        assert!(db.get_ai_trace_detail("trace-v2-upgraded")?.is_some());
    }

    // Re-running migrations is strictly idempotent.
    let mut raw = Connection::open(&v2_db_path)?;
    assert_eq!(run_migrations(&mut raw)?, 0);
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn ai_traces_spans_feedback_crud_and_fk_cascades() -> TestResult {
    let db = LibraryDb::open_in_memory()?;

    let plan = db.create_set_plan(CreateSetPlanInput {
        id: "plan-trace-001".to_owned(),
        title: "Club Space 4h".to_owned(),
        prompt: "Rolling tech house sunrise".to_owned(),
        style_profile_id: "house_marathon".to_owned(),
        target_duration_sec: Some(14_400),
        target_track_count: None,
    })?;

    // 1. Atomic record_ai_trace (parent turn + tool call + parallel fan-out subagent + lint check).
    let atomic_trace = NewAiTrace {
        trace_id: "trace-atomic-001".to_owned(),
        source: AiTraceSource::SetIde,
        plan_id: Some(plan.id.clone()),
        turn_id: Some("turn-01".to_owned()),
        provider: AiProviderKind::Gemini,
        model: "gemini-2.5-pro".to_owned(),
        status: AiTraceStatus::Ok,
        prompt_summary: "Build a 4h rolling tech house set".to_owned(),
        context_hash: "sha256_ctx_01".to_owned(),
        input_tokens: 4_200,
        output_tokens: 1_150,
        cached_tokens: 2_800,
        latency_ms: 1_840,
        lint_errors_before: 3,
        lint_errors_after: 0,
        error_message: None,
        started_at: 1_760_100_000,
        ended_at: 1_760_101_840,
    };
    let atomic_spans = vec![
        NewAiTraceSpan {
            span_id: "span-03-sub".to_owned(),
            trace_id: "trace-atomic-001".to_owned(),
            parent_span_id: Some("span-01-root".to_owned()),
            span_kind: AiSpanKind::Subagent,
            name: "critic:pacing".to_owned(),
            status: AiSpanStatus::Ok,
            attributes_json: r#"{"gen_ai.request.model":"gemini-2.5-flash"}"#.to_owned(),
            input_json: Some(r#"{"slots":48}"#.to_owned()),
            output_json: Some(r#"{"score":9.2}"#.to_owned()),
            input_tokens: 600,
            output_tokens: 180,
            latency_ms: 420,
            started_at: 1_760_100_900,
            ended_at: 1_760_101_320,
        },
        NewAiTraceSpan {
            span_id: "span-01-root".to_owned(),
            trace_id: "trace-atomic-001".to_owned(),
            parent_span_id: None,
            span_kind: AiSpanKind::AgentTurn,
            name: "set_ide_turn".to_owned(),
            status: AiSpanStatus::Ok,
            attributes_json: r#"{"thought_signature_present":true}"#.to_owned(),
            input_json: Some(r#"{"prompt":"4h sunrise"}"#.to_owned()),
            output_json: Some(r#"{"accepted":true}"#.to_owned()),
            input_tokens: 3_600,
            output_tokens: 970,
            latency_ms: 1_840,
            started_at: 1_760_100_000,
            ended_at: 1_760_101_840,
        },
        NewAiTraceSpan {
            span_id: "span-02-tool".to_owned(),
            trace_id: "trace-atomic-001".to_owned(),
            parent_span_id: Some("span-01-root".to_owned()),
            span_kind: AiSpanKind::ToolCall,
            name: "solve_set_arc".to_owned(),
            status: AiSpanStatus::Ok,
            attributes_json: "{}".to_owned(),
            input_json: Some(r#"{"duration_min":240}"#.to_owned()),
            output_json: Some(r#"{"slots":48,"lint_errors":0}"#.to_owned()),
            input_tokens: 0,
            output_tokens: 0,
            latency_ms: 215,
            started_at: 1_760_100_300,
            ended_at: 1_760_100_515,
        },
    ];
    db.record_ai_trace(atomic_trace, atomic_spans)?;

    // Reject mismatched span trace_id cleanly without writing partial state.
    let bad_trace = NewAiTrace {
        trace_id: "trace-mismatch".to_owned(),
        source: AiTraceSource::Eval,
        plan_id: None,
        turn_id: None,
        provider: AiProviderKind::Mock,
        model: "mock-v1".to_owned(),
        status: AiTraceStatus::Ok,
        prompt_summary: "bad".to_owned(),
        context_hash: String::new(),
        input_tokens: 0,
        output_tokens: 0,
        cached_tokens: 0,
        latency_ms: 0,
        lint_errors_before: 0,
        lint_errors_after: 0,
        error_message: None,
        started_at: 100,
        ended_at: 100,
    };
    let bad_span = NewAiTraceSpan {
        span_id: "span-bad".to_owned(),
        trace_id: "other-trace".to_owned(),
        parent_span_id: None,
        span_kind: AiSpanKind::LlmCall,
        name: "llm".to_owned(),
        status: AiSpanStatus::Ok,
        attributes_json: "{}".to_owned(),
        input_json: None,
        output_json: None,
        input_tokens: 0,
        output_tokens: 0,
        latency_ms: 0,
        started_at: 100,
        ended_at: 100,
    };
    assert!(matches!(
        db.record_ai_trace(bad_trace, vec![bad_span]),
        Err(DbError::InvalidArgument(_))
    ));
    assert!(db.get_ai_trace_detail("trace-mismatch")?.is_none());

    // 2. Incremental streaming lifecycle: insert_ai_trace -> append_ai_trace_spans -> finish_ai_trace.
    db.insert_ai_trace(NewAiTrace {
        trace_id: "trace-stream-002".to_owned(),
        source: AiTraceSource::Voice,
        plan_id: Some(plan.id.clone()),
        turn_id: Some("voice-01".to_owned()),
        provider: AiProviderKind::Gemini,
        model: "gemini-2.5-flash-live".to_owned(),
        status: AiTraceStatus::Ok,
        prompt_summary: "Bring in Deck B on next downbeat".to_owned(),
        context_hash: "sha256_voice_01".to_owned(),
        input_tokens: 0,
        output_tokens: 0,
        cached_tokens: 0,
        latency_ms: 0,
        lint_errors_before: 0,
        lint_errors_after: 0,
        error_message: None,
        started_at: 1_760_200_000,
        ended_at: 1_760_200_000,
    })?;
    let appended = db.append_ai_trace_spans(vec![NewAiTraceSpan {
        span_id: "span-v1".to_owned(),
        trace_id: "trace-stream-002".to_owned(),
        parent_span_id: None,
        span_kind: AiSpanKind::VoiceTurn,
        name: "ptt_turn".to_owned(),
        status: AiSpanStatus::Cancelled,
        attributes_json: r#"{"barge_in":true}"#.to_owned(),
        input_json: None,
        output_json: None,
        input_tokens: 310,
        output_tokens: 45,
        latency_ms: 280,
        started_at: 1_760_200_010,
        ended_at: 1_760_200_290,
    }])?;
    assert_eq!(appended, 1);

    let finished = db.finish_ai_trace(FinishAiTraceUpdate {
        trace_id: "trace-stream-002".to_owned(),
        status: AiTraceStatus::Cancelled,
        input_tokens: 310,
        output_tokens: 45,
        cached_tokens: 100,
        latency_ms: 295,
        lint_errors_before: 1,
        lint_errors_after: 1,
        error_message: Some("user barge-in".to_owned()),
        ended_at: 1_760_200_295,
    })?;
    assert!(finished);
    assert!(!db.finish_ai_trace(FinishAiTraceUpdate {
        trace_id: "nonexistent".to_owned(),
        status: AiTraceStatus::Error,
        input_tokens: 0,
        output_tokens: 0,
        cached_tokens: 0,
        latency_ms: 0,
        lint_errors_before: 0,
        lint_errors_after: 0,
        error_message: None,
        ended_at: 1,
    })?);

    // 3. Feedback insertion, validation, and newest-first ordering.
    assert!(matches!(
        db.insert_ai_trace_feedback(NewAiTraceFeedback {
            trace_id: "trace-atomic-001".to_owned(),
            rating: 0,
            tags: vec![],
            note: "invalid".to_owned(),
            created_at: Some(1_760_300_000),
        }),
        Err(DbError::InvalidArgument(_))
    ));

    let fb1 = db.insert_ai_trace_feedback(NewAiTraceFeedback {
        trace_id: "trace-atomic-001".to_owned(),
        rating: -1,
        tags: vec![AiFeedbackTag::VocalClash, AiFeedbackTag::WrongVibe],
        note: "Slot 12 had vocal overlap".to_owned(),
        created_at: Some(1_760_300_000),
    })?;
    let fb2 = db.insert_ai_trace_feedback(NewAiTraceFeedback {
        trace_id: "trace-atomic-001".to_owned(),
        rating: 1,
        tags: vec![AiFeedbackTag::GoodPacing, AiFeedbackTag::GreatTransition],
        note: "Re-ran with repair — super smooth".to_owned(),
        created_at: Some(1_760_300_100),
    })?;
    assert!(fb2 > fb1);

    let fb_list = db.list_ai_trace_feedback("trace-atomic-001")?;
    assert_eq!(fb_list.len(), 2);
    assert_eq!(fb_list[0].id, fb2);
    assert_eq!(fb_list[0].rating, 1);
    assert_eq!(
        fb_list[0].tags,
        vec![AiFeedbackTag::GoodPacing, AiFeedbackTag::GreatTransition]
    );
    assert_eq!(fb_list[1].id, fb1);
    assert_eq!(fb_list[1].rating, -1);

    // 4. get_ai_trace_detail orders spans chronologically by started_at ASC!
    let detail = db
        .get_ai_trace_detail("trace-atomic-001")?
        .ok_or("missing trace detail")?;
    assert_eq!(detail.trace.span_count, 3);
    assert_eq!(detail.trace.feedback_count, 2);
    assert_eq!(detail.trace.latest_rating, Some(1));
    assert_eq!(detail.spans.len(), 3);
    assert_eq!(detail.spans[0].span_id, "span-01-root");
    assert_eq!(detail.spans[1].span_id, "span-02-tool");
    assert_eq!(detail.spans[2].span_id, "span-03-sub");
    assert_eq!(detail.feedback.len(), 2);

    // 5. list_ai_traces filters + DbReader standalone read parity.
    let all = db.list_ai_traces(&AiTraceFilter::default())?;
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].trace_id, "trace-stream-002");
    assert_eq!(all[1].trace_id, "trace-atomic-001");

    let voice_only = db.list_ai_traces(&AiTraceFilter {
        source: Some(AiTraceSource::Voice),
        status: Some(AiTraceStatus::Cancelled),
        ..AiTraceFilter::default()
    })?;
    assert_eq!(voice_only.len(), 1);
    assert_eq!(voice_only[0].trace_id, "trace-stream-002");
    assert_eq!(
        voice_only[0].error_message.as_deref(),
        Some("user barge-in")
    );

    let standalone = db.open_reader()?;
    assert_eq!(
        standalone
            .list_ai_traces(&AiTraceFilter {
                limit: Some(1),
                offset: Some(1),
                ..AiTraceFilter::default()
            })?
            .len(),
        1
    );
    assert!(
        standalone
            .get_ai_trace_detail("trace-atomic-001")?
            .is_some()
    );
    assert_eq!(
        standalone.list_ai_trace_feedback("trace-atomic-001")?.len(),
        2
    );

    // 6. FK ON DELETE SET NULL: deleting parent set_plan preserves ai_traces with plan_id = NULL!
    assert!(db.delete_set_plan(&plan.id)?);
    let after_plan_delete = db
        .get_ai_trace_detail("trace-atomic-001")?
        .ok_or("trace should survive set_plan deletion")?;
    assert_eq!(after_plan_delete.trace.plan_id, None);
    assert_eq!(after_plan_delete.spans.len(), 3);

    // 7. FK ON DELETE CASCADE: deleting ai_traces cascades ai_trace_spans and ai_trace_feedback!
    assert!(db.delete_ai_trace("trace-atomic-001")?);
    assert!(db.get_ai_trace_detail("trace-atomic-001")?.is_none());
    assert_eq!(db.list_ai_trace_feedback("trace-atomic-001")?.len(), 0);
    let remaining_spans: i64 = db.with_reader(|conn| {
        Ok(conn.query_row(
            "SELECT COUNT(*) FROM ai_trace_spans WHERE trace_id = 'trace-atomic-001'",
            [],
            |r| r.get(0),
        )?)
    })?;
    assert_eq!(remaining_spans, 0);
    Ok(())
}

#[test]
fn f16_lut_codec_handles_ieee754_edge_cases_and_all_quants() -> TestResult {
    // Exact IEEE-754 half precision values.
    assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0_f32.to_bits());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0_f32).to_bits());
    assert!((f16_to_f32(0x3C00) - 1.0).abs() < f32::EPSILON);
    assert!((f16_to_f32(0xBC00) - (-1.0)).abs() < f32::EPSILON);
    assert!((f16_to_f32(0x7BFF) - 65_504.0).abs() < f32::EPSILON);
    assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
    assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());
    assert!(f16_to_f32(0x7E00).is_nan());
    // Smallest positive subnormal: 2^-24.
    let smallest_sub = f16_to_f32(0x0001);
    assert!((smallest_sub - 2.0_f32.powi(-24)).abs() < 1e-12);
    assert_eq!(f32_to_f16(smallest_sub), 0x0001);
    assert_eq!(f32_to_f16(-0.0_f32), 0x8000);
    assert_eq!(f32_to_f16(1.0_f32), 0x3C00);
    assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());

    // Round-trip vector across f16, f32, and i8.
    let src = vec![-0.75_f32, -0.125, 0.0, 0.25, 0.5, 0.875, -0.333_333];
    let f16_bytes = encode_f16_le(&src);
    let f16_dec = decode_f16_le(&f16_bytes)?;
    for (a, b) in src.iter().zip(&f16_dec) {
        assert!((a - b).abs() < 1e-3, "f16 mismatch: {a} vs {b}");
    }

    let f32_bytes = encode_f32_le(&src);
    let mut f32_dec = vec![0.0_f32; src.len()];
    decode_embedding_bytes_into(EmbeddingQuant::F32, &f32_bytes, 1.0, &mut f32_dec)?;
    assert_eq!(f32_dec, src);

    let (i8_bytes, scale) = encode_i8(&src);
    let mut i8_dec = vec![0.0_f32; src.len()];
    decode_embedding_bytes_into(EmbeddingQuant::I8, &i8_bytes, scale, &mut i8_dec)?;
    for (a, b) in src.iter().zip(&i8_dec) {
        assert!((a - b).abs() < 0.02, "i8 mismatch: {a} vs {b}");
    }
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn multi_scope_embedding_index_hydrates_and_computes_o1_cross_scope_similarity() -> TestResult {
    let db = LibraryDb::open_in_memory()?;
    let t1 = sample_track("/vec/a.flac", "Track A");
    let t2 = sample_track("/vec/b.flac", "Track B");
    let t3 = sample_track("/vec/c.flac", "Track C");
    let u1 = t1.metadata.id;
    let u2 = t2.metadata.id;
    let id1 = db.upsert_track(t1)?;
    let id2 = db.upsert_track(t2)?;
    let id3 = db.upsert_track(t3)?;

    // Track A outro matches Track B intro closely, while Track C intro is orthogonal.
    let v_outro_a = vec![1.0_f32, 0.0, 0.0, 0.0, 0.5];
    let v_intro_b = vec![0.98_f32, 0.05, 0.0, 0.0, 0.48];
    let v_intro_c = vec![0.0_f32, 0.0, 1.0, 0.0, 0.0];

    let (i8_c, scale_c) = encode_i8(&v_intro_c);

    db.upsert_track_embeddings(
        id1,
        "laion_clap_music_v1",
        vec![
            TrackEmbeddingInput {
                scope: EmbeddingScope::Track,
                dims: 5,
                quant: EmbeddingQuant::F16,
                vector: encode_f16_le(&v_outro_a),
                norm_scale: 1.0,
            },
            TrackEmbeddingInput {
                scope: EmbeddingScope::Outro,
                dims: 5,
                quant: EmbeddingQuant::F16,
                vector: encode_f16_le(&v_outro_a),
                norm_scale: 1.0,
            },
        ],
    )?;
    db.upsert_track_embeddings(
        id2,
        "laion_clap_music_v1",
        vec![
            TrackEmbeddingInput {
                scope: EmbeddingScope::Track,
                dims: 5,
                quant: EmbeddingQuant::F32,
                vector: encode_f32_le(&v_intro_b),
                norm_scale: 1.0,
            },
            TrackEmbeddingInput {
                scope: EmbeddingScope::Intro,
                dims: 5,
                quant: EmbeddingQuant::F32,
                vector: encode_f32_le(&v_intro_b),
                norm_scale: 1.0,
            },
        ],
    )?;
    db.upsert_track_embeddings(
        id3,
        "laion_clap_music_v1",
        vec![
            TrackEmbeddingInput {
                scope: EmbeddingScope::Track,
                dims: 5,
                quant: EmbeddingQuant::I8,
                vector: i8_c.clone(),
                norm_scale: scale_c,
            },
            TrackEmbeddingInput {
                scope: EmbeddingScope::Intro,
                dims: 5,
                quant: EmbeddingQuant::I8,
                vector: i8_c,
                norm_scale: scale_c,
            },
        ],
    )?;

    let multi = MultiScopeEmbeddingIndex::hydrate_all_from_db(&db, "laion_clap_music_v1")?;

    let sim_ab = multi
        .cross_scope_similarity(id1, EmbeddingScope::Outro, id2, EmbeddingScope::Intro)
        .ok_or("missing outro->intro similarity")?;
    let expected_ab = scalar_cosine_f64(&v_outro_a, &v_intro_b);
    assert!(
        (f64::from(sim_ab) - expected_ab).abs() < 1e-3,
        "expected ~{expected_ab}, got {sim_ab}"
    );
    assert_eq!(multi.outro_to_intro_similarity(id1, id2), Some(sim_ab));
    assert_eq!(
        multi.cross_scope_similarity_by_uuid(u1, EmbeddingScope::Outro, u2, EmbeddingScope::Intro),
        Some(sim_ab)
    );

    let ortho_sim = multi
        .cross_scope_similarity(id1, EmbeddingScope::Outro, id3, EmbeddingScope::Intro)
        .ok_or("missing outro->intro AC similarity")?;
    assert!(
        ortho_sim.abs() < 1e-4,
        "expected orthogonal ~0, got {ortho_sim}"
    );

    let track_idx = multi
        .scope(EmbeddingScope::Track)
        .ok_or("missing track scope")?;
    let nn = track_idx.top_k_similar(id1, 2)?;
    assert_eq!(nn.len(), 2);
    assert_eq!(nn[0].track_id, id2);
    assert_eq!(nn[0].track_uuid, u2);
    assert_eq!(nn[1].track_id, id3);

    // Filtered search deduplicates candidate IDs and respects allowlist.
    let filtered = track_idx.search_filtered(&v_outro_a, Some(&[id3, id3, 999_999]), 5)?;
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].track_id, id3);

    // Build from_records + remove_track swap-remove preserves lookup integrity.
    let mut mem_idx = EmbeddingIndex::from_records(
        "laion_clap_music_v1",
        EmbeddingScope::Track,
        5,
        &[
            EmbeddingRowInput {
                track_id: 10,
                track_uuid: u1,
                quant: EmbeddingQuant::F16,
                vector: encode_f16_le(&v_outro_a),
                norm_scale: 1.0,
            },
            EmbeddingRowInput {
                track_id: 20,
                track_uuid: u2,
                quant: EmbeddingQuant::F16,
                vector: encode_f16_le(&v_intro_b),
                norm_scale: 1.0,
            },
        ],
    )?;
    assert!(mem_idx.remove_track(10));
    assert_eq!(mem_idx.len(), 1);
    assert!(!mem_idx.contains_track(10));
    assert!(mem_idx.vector_for_track(20).is_some());
    assert!(mem_idx.vector_for_uuid(u2).is_some());
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn benchmark_50k_x_512d_f16_hydration_and_simd_cosine_scan() -> TestResult {
    const N_TRACKS: usize = 50_000;
    const DIMS: usize = 512;
    const MODEL_ID: &str = "laion_clap_music_v1";

    let dir = tempdir()?;
    let db_path = dir.path().join("bench_50k_vectors.db");

    // Pre-generate a pool of 256 distinct 512d f16 vectors + 1 unique needle vector at row 37_777
    // so setup finishes fast even in debug mode while SQLite still stores 50,000 real 1 KB blobs.
    let pool_f32: Vec<Vec<f32>> = (0..256_u64)
        .map(|s| make_deterministic_vec(s + 1, DIMS))
        .collect();
    let pool_f16: Vec<Vec<u8>> = pool_f32.iter().map(|v| encode_f16_le(v)).collect();

    let needle_idx = 37_777_usize;
    let needle_f32 = make_deterministic_vec(999_999, DIMS);
    let needle_f16 = encode_f16_le(&needle_f32);
    // Slightly perturbed query so top-1 is unequivocally needle_idx with cosine ~0.99+.
    let mut query_f32 = needle_f32.clone();
    for (i, q) in query_f32.iter_mut().enumerate().take(16) {
        *q += if i % 2 == 0 { 0.02 } else { -0.02 };
    }

    // Seed 50,000 tracks + 50,000 x 512d f16 embeddings in one fast transaction.
    {
        let mut conn = Connection::open(&db_path)?;
        configure_connection(&conn)?;
        let _ = run_migrations(&mut conn)?;

        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        // Drop FTS trigger overhead only? No — keep real schema triggers intact or insert minimal
        // empty title/artist so all production triggers remain active and authentic!
        {
            let mut track_stmt = tx.prepare(
                "INSERT INTO tracks (id, uuid, file_path, format, title, artist, duration_ms, sample_rate_hz, created_at, updated_at) \
                 VALUES (?1, ?2, ?3, 'flac', '', '', 300000, 48000, 1760000000, 1760000000)",
            )?;
            let mut emb_stmt = tx.prepare(
                "INSERT INTO track_embeddings (track_id, model_id, scope, dims, quant, vector, norm_scale, updated_at) \
                 VALUES (?1, ?2, 'track', ?3, 'f16', ?4, 1.0, 1760000000)",
            )?;

            for i in 0..N_TRACKS {
                let tid = i64::try_from(i + 1)?;
                let uuid = TrackId::from_u64((i + 1) as u64).to_string();
                let path = format!("/v/{i}");
                track_stmt.execute(params![tid, uuid, path])?;
                let blob = if i == needle_idx {
                    needle_f16.as_slice()
                } else {
                    pool_f16[i & 255].as_slice()
                };
                emb_stmt.execute(params![tid, MODEL_ID, i64::try_from(DIMS)?, blob])?;
            }
        }
        tx.commit()?;
    }

    let db = LibraryDb::open(&db_path)?;

    // Warm up the 256 KB f16 LUT once (production app initializes on first load; warm DB page cache
    // mirrors real-world warm WAL mmap / SQLite 64 MiB page cache).
    let _ = f16_to_f32(0x3C00);

    // Measure hydration from SQLite (cold + warm run; report both so release logs are transparent).
    let t_cold = Instant::now();
    let idx = EmbeddingIndex::hydrate_from_db(&db, MODEL_ID, EmbeddingScope::Track)?;
    let cold_hydrate = t_cold.elapsed();

    let t_warm = Instant::now();
    let idx_warm = EmbeddingIndex::hydrate_from_db(&db, MODEL_ID, EmbeddingScope::Track)?;
    let warm_hydrate = t_warm.elapsed();
    assert_eq!(idx.len(), N_TRACKS);
    assert_eq!(idx_warm.len(), N_TRACKS);
    assert_eq!(idx.dims(), DIMS);

    // Measure full 50k SIMD cosine scan (best of 5 runs to avoid OS scheduling jitter).
    let mut best_full_scan = Duration::MAX;
    let mut top_hits = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        top_hits = idx.search_by_vector(&query_f32, 20)?;
        let d = t.elapsed();
        if d < best_full_scan {
            best_full_scan = d;
        }
    }

    // Measure pre-filtered 500-candidate SIMD cosine scan.
    let candidates: Vec<i64> = (1..=500_i64)
        .chain(std::iter::once(i64::try_from(needle_idx + 1)?))
        .collect();
    let mut best_filtered_scan = Duration::MAX;
    let mut filtered_hits = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        filtered_hits = idx.search_filtered(&query_f32, Some(&candidates), 10)?;
        let d = t.elapsed();
        if d < best_filtered_scan {
            best_filtered_scan = d;
        }
    }

    let needle_track_id = i64::try_from(needle_idx + 1)?;
    assert_eq!(top_hits.len(), 20);
    assert_eq!(top_hits[0].track_id, needle_track_id);
    assert_eq!(filtered_hits[0].track_id, needle_track_id);

    // Verify exact SIMD cosine match against scalar f64 cosine (<1e-4 including f16 quantization).
    let expected_needle_cos = scalar_cosine_f64(&query_f32, &needle_f32);
    let simd_needle_cos = f64::from(top_hits[0].score);
    let abs_err = (simd_needle_cos - expected_needle_cos).abs();
    assert!(
        abs_err < 1e-4,
        "SIMD cosine diverged from scalar f64: simd={simd_needle_cos:.7}, scalar={expected_needle_cos:.7}, err={abs_err:.2e}"
    );

    // Verify second hit matches scalar f64 on its decoded row to <1e-6.
    let second_id = top_hits[1].track_id;
    let second_vec = idx
        .vector_for_track(second_id)
        .ok_or("missing second hit vector")?;
    let expected_second = scalar_cosine_f64(&query_f32, second_vec);
    assert!(
        (f64::from(top_hits[1].score) - expected_second).abs() < 1e-6,
        "SIMD vs scalar f64 on stored f32 row exceeded 1e-6"
    );

    eprintln!(
        "[opendj-db] 50k x 512d f16 hydration: cold={:.2} ms, warm={:.2} ms | full 50k SIMD scan: {:.3} ms | pre-filtered 501 SIMD scan: {:.4} ms | err={:.2e}",
        cold_hydrate.as_secs_f64() * 1_000.0,
        warm_hydrate.as_secs_f64() * 1_000.0,
        best_full_scan.as_secs_f64() * 1_000.0,
        best_filtered_scan.as_secs_f64() * 1_000.0,
        abs_err
    );

    let is_instrumented = std::env::var_os("LLVM_PROFILE_FILE").is_some();
    if !cfg!(debug_assertions) && !is_instrumented {
        let best_hydrate = cold_hydrate.min(warm_hydrate);
        assert!(
            best_hydrate < Duration::from_millis(50),
            "50k x 512d f16 hydration took {best_hydrate:?} (cold={cold_hydrate:?}, warm={warm_hydrate:?}; budget <50 ms)"
        );
        assert!(
            best_full_scan < Duration::from_millis(1) + Duration::from_micros(500),
            "50k x 512d full SIMD scan took {best_full_scan:?} (budget <1.5 ms)"
        );
        assert!(
            best_filtered_scan < Duration::from_micros(100),
            "pre-filtered 501-track SIMD scan took {best_filtered_scan:?} (budget <0.1 ms)"
        );
    }

    Ok(())
}
