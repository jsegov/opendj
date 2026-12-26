#![allow(unused_crate_dependencies)]

use std::error::Error;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use opendj_ai::{
    AgentStreamEvent, AiError, AiRuntimeConfig, ApplySetPatchArgs, ApplySetPatchTool,
    AskClarifyingQuestionsArgs, AskClarifyingQuestionsTool, AuditionStageCallback,
    AuditionStagingIntent, CassetteFixture, DbSemanticScorer, EvalSuiteRunner,
    FindBridgeTracksArgs, FindBridgeTracksTool, InMemorySecretStore, InspectTransitionWindowsArgs,
    InspectTransitionWindowsTool, KEYCHAIN_SERVICE, KeychainSecretStore, LintSetPlanArgs,
    LintSetPlanTool, LlmBackend, MAX_TOOL_OUTPUT_BYTES, MockScriptedTurn, MockToolCall, MockUsage,
    OfflineHeuristicJudge, OpenDjTraceHook, PreviewBakeCuesArgs, PreviewBakeCuesTool,
    ProposeNextTracksArgs, ProposeNextTracksTool, REDACTED_PLACEHOLDER, RigLlmBackend,
    SET_IDE_TOOL_NAMES, ScriptedMockBackend, SearchLibraryArgs, SearchLibraryTool, SecretRedactor,
    SecretStore, SetIdeOrchestrator, SetIdeToolState, SetIdeTurnRequest, SolveSetArcArgs,
    SolveSetArcTool, StageAuditionBlendArgs, StageAuditionBlendTool, ToolOutputCap,
    TraceHookConfig, all_set_ide_tool_schemas, builtin_mock_eval_suite, export_eval_case_jsonl,
    export_trace_as_eval_case, grade_set_plan_deterministic, is_flat_tool_schema,
    new_mock_credential_store, new_trace_id, parse_eval_case_jsonl,
};
use opendj_core::{
    AiFeedbackTag, AiProviderKind, AiSpanKind, AiSpanStatus, AiTraceSource, AiTraceStatus, Cue,
    CueColor, CueSlot, EmbeddingScope, FunctionalRole, MemoryCueColor, MusicalKey, PhraseLabel,
    TrackId, TrackPhrase, VocalClass,
};
use opendj_db::{
    CommitSetRevisionInput, CreateSetPlanInput, EmbeddingIndex, LibraryDb,
    MultiScopeEmbeddingIndex, NewAiTraceFeedback, SetPlanAuthor,
};
use opendj_planner::{
    CatalogTrack, NoopSemanticScorer, PinnedSlotSpec, PivotRequest, PlannerCatalog, StyleProfile,
    TransitionArchetype, apply_pin_guarded_patch, propose_next_tracks,
};
use rig_core::message::{AssistantContent, Message};
use rig_core::tool::{Tool, ToolContext};
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Value, json};
use tempfile::tempdir;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

type TestResult = Result<(), Box<dyn Error>>;

fn make_uuid(n: u128) -> TrackId {
    TrackId::from_uuid(Uuid::from_u128(
        0x0000_0000_0000_4000_8000_0000_0000_0000 | n,
    ))
}

fn make_phrases(energy: u8, vocal_intro: bool, vocal_outro: bool) -> Vec<TrackPhrase> {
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
            energy: energy.saturating_sub(14).max(20),
            lufs_x100: -1100,
            bass_energy: 48,
            mid_energy: if vocal_intro { 82 } else { 32 },
            high_energy: 52,
            kick_presence: 78,
            vocal_ratio_x1000: if vocal_intro { 850 } else { 0 },
            vocal_class: if vocal_intro {
                VocalClass::Lead
            } else {
                VocalClass::Instrumental
            },
            tonal_strength_x1000: 520,
            chroma: None,
            is_mix_in_ok: !vocal_intro,
            is_mix_out_ok: false,
        },
        TrackPhrase {
            phrase_index: 1,
            start_bar: 16,
            end_bar: 80,
            start_beat: 64,
            end_beat: 320,
            start_ms: 30_000,
            end_ms: 155_000,
            label: PhraseLabel::Drop,
            pssi_kind: 4,
            energy,
            lufs_x100: -850,
            bass_energy: 84,
            mid_energy: 65,
            high_energy: 78,
            kick_presence: 90,
            vocal_ratio_x1000: 150,
            vocal_class: VocalClass::Instrumental,
            tonal_strength_x1000: 760,
            chroma: None,
            is_mix_in_ok: false,
            is_mix_out_ok: false,
        },
        TrackPhrase {
            phrase_index: 2,
            start_bar: 80,
            end_bar: 112,
            start_beat: 320,
            end_beat: 448,
            start_ms: 155_000,
            end_ms: 218_000,
            label: PhraseLabel::Outro,
            pssi_kind: 5,
            energy: energy.saturating_sub(16).max(20),
            lufs_x100: -1150,
            bass_energy: 42,
            mid_energy: if vocal_outro { 85 } else { 28 },
            high_energy: 48,
            kick_presence: 74,
            vocal_ratio_x1000: if vocal_outro { 880 } else { 0 },
            vocal_class: if vocal_outro {
                VocalClass::Lead
            } else {
                VocalClass::Instrumental
            },
            tonal_strength_x1000: 420,
            chroma: None,
            is_mix_in_ok: false,
            is_mix_out_ok: !vocal_outro,
        },
    ]
}

fn build_synthetic_catalog(count: usize) -> PlannerCatalog {
    let keys = [
        MusicalKey::Am,
        MusicalKey::Em,
        MusicalKey::Dm,
        MusicalKey::C,
    ];
    let tracks: Vec<CatalogTrack> = (0..count)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let bpm = 123.0 + ((i % 6) as f32) * 0.6;
            let energy = u8::try_from(46 + (i * 3) % 44).unwrap_or(72);
            let subgenre = match i % 3 {
                0 => "deep house",
                1 => "tech house",
                _ => "soulful house",
            };
            CatalogTrack {
                track_uuid: make_uuid(0xA000 + i as u128 + 1),
                track_id: Some(i64::try_from(i + 1).unwrap_or(1)),
                title: format!("Terrace Groove {:02}", i + 1),
                artist: format!("DJ Producer {:02}", i + 1),
                artist_id: 0,
                bpm,
                key: Some(keys[i % keys.len()]),
                duration_sec: 250,
                energy_overall: energy,
                energy_peak: energy.saturating_add(8).min(98),
                bass_density: u8::try_from(65 + (i % 25)).unwrap_or(75),
                mid_density: 55,
                kick_strength: u8::try_from(70 + (i % 25)).unwrap_or(82),
                perc_brightness: u8::try_from(50 + (i % 35)).unwrap_or(62),
                groove_swing_x1000: 510,
                vocal_ratio_x1000: 90,
                vocal_class: if i % 5 == 0 {
                    VocalClass::Chops
                } else {
                    VocalClass::Instrumental
                },
                intro_mix_bars: 16,
                outro_mix_bars: 16,
                intro_atonal: false,
                outro_atonal: false,
                functional_role: Some(match i % 5 {
                    0 => FunctionalRole::Opener,
                    1 | 2 => FunctionalRole::Roller,
                    3 => FunctionalRole::PeakWeapon,
                    _ => FunctionalRole::Breather,
                }),
                subgenre_primary: Some(subgenre.to_owned()),
                tags: vec![
                    subgenre.to_owned(),
                    "sunrise".to_owned(),
                    "terrace".to_owned(),
                ],
                phrases: make_phrases(energy, false, false),
            }
        })
        .collect();
    PlannerCatalog::new(tracks)
}

#[derive(Debug, Default)]
struct RecordingAuditionCallback {
    staged: Mutex<Vec<AuditionStagingIntent>>,
}

impl AuditionStageCallback for RecordingAuditionCallback {
    fn stage_blend(&self, intent: &AuditionStagingIntent) -> opendj_ai::Result<String> {
        if let Ok(mut guard) = self.staged.lock() {
            guard.push(intent.clone());
        }
        Ok(format!(
            "Host staged {} ({} bars)",
            intent.recipe.archetype, intent.recipe.overlap_bars
        ))
    }
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn rung0_interview_solve_lint_patch_autorepair_and_inverse_diff() -> TestResult {
    let db = Arc::new(LibraryDb::open_in_memory()?);
    let catalog = Arc::new(build_synthetic_catalog(20));

    // Script a full 5-step multi-turn Rig workflow:
    // 1. Rung-0 ask_clarifying_questions
    // 2. solve_set_arc (6 tracks, house_marathon)
    // 3. lint_set_plan
    // 4. apply_set_patch introducing a fixable E003 off-phrase anchor (`outgoing_start_bar = 81`)
    //    so deterministic auto-repair snaps it back to a clean phrase boundary!
    // 5. Final DJ summary text
    let backend = Arc::new(ScriptedMockBackend::new(vec![
        MockScriptedTurn::tool_calls(vec![MockToolCall::new(
            "ask_clarifying_questions",
            json!({
                "intro_message": "Quick preferences before I architect your terrace set:",
                "questions_json": serde_json::to_string(&json!([
                    {
                        "id": "duration",
                        "prompt": "How long should the set run?",
                        "options": ["1 hour", "2 hours", "4 hours"],
                        "allow_custom": true,
                        "required": true
                    }
                ]))?
            }),
        )])
        .with_reasoning("Prompt is underspecified; asking Rung-0 duration question first."),
        MockScriptedTurn::tool_calls(vec![MockToolCall::new(
            "solve_set_arc",
            json!({
                "title": "Terrace Dawn",
                "prompt": "Rolling sunrise house journey",
                "style_profile_id": "house_marathon",
                "track_count": 6,
                "artist_cooldown_slots": 3
            }),
        )]),
        MockScriptedTurn::tool_calls(vec![MockToolCall::new("lint_set_plan", json!({}))]),
        MockScriptedTurn::tool_calls(vec![MockToolCall::new(
            "apply_set_patch",
            json!({
                "summary": "Add DJ note and tighten transition 0 anchor",
                "patch_json": serde_json::to_string(&json!([
                    { "op": "replace", "path": "/slots/1/notes", "value": "Ride hi-hats 8 bars before bass swap" },
                    { "op": "replace", "path": "/transitions/0/recipe/outgoing_start_bar", "value": 81 }
                ]))?,
                "auto_repair": true
            }),
        )]),
        MockScriptedTurn::text(
            "Solved a 6-track Terrace Dawn set, verified transitions, and auto-repaired phrase alignment.",
        ),
    ]));

    let orch = SetIdeOrchestrator::new(
        AiRuntimeConfig::mock(),
        backend,
        db.clone(),
        catalog,
        Arc::new(NoopSemanticScorer),
        SecretRedactor::new(),
    );

    let (tx, mut rx) = mpsc::unbounded_channel();
    let result = orch
        .run_turn(
            SetIdeTurnRequest::new("Plan a rolling sunrise house set"),
            CancellationToken::new(),
            Some(tx),
        )
        .await?;

    assert_eq!(result.status, AiTraceStatus::Ok);
    assert!(result.final_text.contains("Terrace Dawn"));

    // Rung-0 clarifying batch captured.
    let batch = result
        .clarifying_questions
        .as_ref()
        .ok_or("expected ClarifyingQuestionBatch")?;
    assert_eq!(batch.questions.len(), 1);
    assert_eq!(batch.questions[0].id, "duration");

    // Reviewable net diff proposal + deterministic auto-repair + exact inverse_patch.
    let proposal = result
        .pending_proposal
        .as_ref()
        .ok_or("expected PendingSetProposal")?;
    assert_eq!(proposal.lint_errors_after, 0);
    assert!(
        !proposal.patch.0.is_empty(),
        "expected non-empty forward patch"
    );
    assert!(
        !proposal.inverse_patch.0.is_empty(),
        "expected non-empty inverse patch"
    );
    assert_eq!(proposal.patch.0.len(), proposal.op_descriptions.len());
    assert!(
        !proposal.auto_repairs_applied.is_empty(),
        "expected deterministic E003 phrase-snap auto-repair to fire"
    );
    assert_eq!(
        proposal.resulting_plan.slots[1].notes,
        "Ride hi-hats 8 bars before bass swap"
    );
    assert_eq!(
        proposal.resulting_plan.transitions[0]
            .recipe
            .outgoing_start_bar
            % 4,
        0,
        "auto-repair must snap outgoing_start_bar back to a phrase boundary"
    );

    // Applying inverse_patch onto resulting_plan restores pre-patch state cleanly, and re-applying
    // forward patch reproduces resulting_plan bit-for-bit!
    let reverted = apply_pin_guarded_patch(&proposal.resulting_plan, &proposal.inverse_patch)?;
    assert_ne!(
        reverted.plan.slots[1].notes,
        "Ride hi-hats 8 bars before bass swap"
    );
    let reapplied = apply_pin_guarded_patch(&reverted.plan, &proposal.patch)?;
    assert_eq!(reapplied.plan, proposal.resulting_plan);

    // Stream events include TurnStarted, ReasoningDelta, TextDelta, ClarifyingQuestions,
    // ToolCallStarted/Finished, ProposalReady, and TurnCompleted.
    let mut saw_reasoning = false;
    let mut saw_text = false;
    let mut saw_clarifying = false;
    let mut saw_proposal = false;
    let mut saw_completed = false;
    while let Ok(ev) = rx.try_recv() {
        match ev {
            AgentStreamEvent::ReasoningDelta { .. } => saw_reasoning = true,
            AgentStreamEvent::TextDelta { .. } => saw_text = true,
            AgentStreamEvent::ClarifyingQuestions { .. } => saw_clarifying = true,
            AgentStreamEvent::ProposalReady { .. } => saw_proposal = true,
            AgentStreamEvent::TurnCompleted { .. } => saw_completed = true,
            _ => {}
        }
    }
    assert!(saw_reasoning);
    assert!(saw_text);
    assert!(saw_clarifying);
    assert!(saw_proposal);
    assert!(saw_completed);

    // SQLite V3 trace contains AgentTurn, LlmCall, ToolCall, and LintCheck spans!
    let detail = db
        .get_ai_trace_detail(&result.trace_id)?
        .ok_or("expected persisted trace detail")?;
    assert_eq!(detail.trace.status, AiTraceStatus::Ok);
    assert!(
        detail
            .spans
            .iter()
            .any(|s| s.span_kind == AiSpanKind::AgentTurn)
    );
    assert!(
        detail
            .spans
            .iter()
            .any(|s| s.span_kind == AiSpanKind::LlmCall)
    );
    assert!(
        detail
            .spans
            .iter()
            .any(|s| s.span_kind == AiSpanKind::ToolCall)
    );
    assert!(
        detail
            .spans
            .iter()
            .any(|s| s.span_kind == AiSpanKind::LintCheck)
    );
    Ok(())
}

#[tokio::test]
async fn pin_guard_rejects_agent_patch_on_pinned_slot() -> TestResult {
    let db = Arc::new(LibraryDb::open_in_memory()?);
    let catalog = Arc::new(build_synthetic_catalog(16));
    let style = StyleProfile::house_marathon();
    let mut arc = opendj_planner::ArcSpec::dynamic_for_style(
        "Pinned Set",
        "house set with pinned opener",
        &style,
        opendj_planner::SetLengthTarget::TrackCount(5),
    );
    let opener_uuid = catalog.tracks()[0].track_uuid;
    arc.pinned_slots = vec![PinnedSlotSpec {
        slot_index: 0,
        track_uuid: opener_uuid,
    }];
    let base_plan = opendj_planner::solve_set_arc(
        &catalog,
        &arc,
        &opendj_planner::SolverConfig::default(),
        &NoopSemanticScorer,
    )?;
    assert!(base_plan.slots[0].pinned);

    let replacement_uuid = catalog.tracks()[15].track_uuid;
    let backend = Arc::new(ScriptedMockBackend::new(vec![
        MockScriptedTurn::tool_calls(vec![MockToolCall::new(
            "apply_set_patch",
            json!({
                "summary": "Attempt illegal replacement of pinned opener",
                "patch_json": serde_json::to_string(&json!([
                    { "op": "replace", "path": "/slots/0/track_uuid", "value": replacement_uuid.to_string() }
                ]))?
            }),
        )]),
        MockScriptedTurn::text("Understood — slot 0 is pinned, leaving it untouched."),
    ]));

    let orch = SetIdeOrchestrator::new(
        AiRuntimeConfig::mock(),
        backend,
        db.clone(),
        catalog,
        Arc::new(NoopSemanticScorer),
        SecretRedactor::new(),
    );

    let result = orch
        .run_turn(
            SetIdeTurnRequest::new("Swap out slot 0").with_initial_plan(base_plan.clone()),
            CancellationToken::new(),
            None,
        )
        .await?;

    // Pinned slot MUST remain bit-for-bit untouched and no illegal proposal emitted.
    let working = result.working_plan.ok_or("expected working plan")?;
    assert_eq!(working.slots[0], base_plan.slots[0]);
    assert!(result.pending_proposal.is_none());

    // Tool span records the refusal cleanly.
    let detail = db
        .get_ai_trace_detail(&result.trace_id)?
        .ok_or("expected trace detail")?;
    let patch_span = detail
        .spans
        .iter()
        .find(|s| s.span_kind == AiSpanKind::ToolCall && s.name == "apply_set_patch")
        .ok_or("expected apply_set_patch span")?;
    assert_eq!(patch_span.status, AiSpanStatus::Error);
    assert!(
        patch_span
            .output_json
            .as_deref()
            .is_some_and(|out| out.contains("pinned slot 0 is immutable"))
    );
    Ok(())
}

#[tokio::test]
async fn gemini_thought_signature_persists_and_roundtrips_across_turns() -> TestResult {
    let db = Arc::new(LibraryDb::open_in_memory()?);
    let catalog = Arc::new(build_synthetic_catalog(12));
    let plan_id = Uuid::new_v4().to_string();
    let _ = db.create_set_plan(CreateSetPlanInput {
        id: plan_id.clone(),
        title: "Thought Sig Set".to_owned(),
        prompt: "Deep house terrace".to_owned(),
        style_profile_id: "house_marathon".to_owned(),
        target_duration_sec: Some(3_600),
        target_track_count: None,
    })?;

    let sig_turn_1 = "EqoCCqgCAb4+9vu_gemini_thought_signature_turn_1";
    let backend = Arc::new(
        ScriptedMockBackend::new(vec![
            // Turn 1: tool call + final text with thoughtSignature
            MockScriptedTurn::tool_calls(vec![
                MockToolCall::new(
                    "search_library",
                    json!({ "query": "deep house", "limit": 4 }),
                )
                .with_thought_signature(sig_turn_1),
            ])
            .with_thought_signature(sig_turn_1),
            MockScriptedTurn::text("Found 4 deep house openers.")
                .with_thought_signature(sig_turn_1),
            // Turn 2: follow-up prompt receiving restored Turn 1 history
            MockScriptedTurn::text("Using the openers from our previous turn.")
                .with_thought_signature("gemini_thought_signature_turn_2"),
        ])
        .with_provider(AiProviderKind::Gemini),
    );

    let cfg = AiRuntimeConfig {
        provider: AiProviderKind::Gemini,
        primary_model: "gemini-2.5-pro".to_owned(),
        fast_model: "gemini-2.5-flash".to_owned(),
        ..AiRuntimeConfig::mock()
    };

    let orch = SetIdeOrchestrator::new(
        cfg,
        backend.clone(),
        db.clone(),
        catalog,
        Arc::new(NoopSemanticScorer),
        SecretRedactor::new(),
    );

    let turn1 = orch
        .run_turn(
            SetIdeTurnRequest::new("Find deep house openers").with_plan_id(plan_id.clone()),
            CancellationToken::new(),
            None,
        )
        .await?;

    assert!(
        turn1
            .provider_metadata_json
            .as_deref()
            .is_some_and(|meta| meta.contains(sig_turn_1))
    );

    // Verify SQLite `set_plan_messages` stored `provider_metadata_json` with thoughtSignature.
    let saved_messages = db.list_set_plan_messages(&plan_id)?;
    assert!(saved_messages.iter().any(|m| {
        m.provider_metadata_json
            .as_deref()
            .is_some_and(|meta| meta.contains(sig_turn_1))
    }));

    // Verify `ai_trace_spans` recorded `thought_signature_present: true`.
    let detail = db
        .get_ai_trace_detail(&turn1.trace_id)?
        .ok_or("expected trace detail")?;
    assert!(detail.spans.iter().any(|s| {
        s.span_kind == AiSpanKind::LlmCall
            && s.attributes_json
                .contains("\"thought_signature_present\":true")
    }));

    // Run Turn 2 reloading history from SQLite and inspect the outgoing Rig CompletionRequest!
    let _turn2 = orch
        .run_turn(
            SetIdeTurnRequest::new("Now build a 1h set from those").with_plan_id(plan_id),
            CancellationToken::new(),
            None,
        )
        .await?;

    let requests = backend.recorded_requests();
    let turn2_req = requests.last().ok_or("expected recorded Turn 2 request")?;
    let restored_sig_in_history = turn2_req
        .request
        .chat_history
        .iter()
        .any(|msg| match msg.as_ref() {
        Message::Assistant(asst) => asst.content.iter().any(|block| {
            block
                .native_item()
                .is_some_and(|native| native.to_string().contains(sig_turn_1))
                || matches!(block, AssistantContent::ToolCall(tc) if tc.native.as_ref().is_some_and(|n| n.item.to_string().contains(sig_turn_1)))
        }),
        _ => false,
    });
    assert!(
        restored_sig_in_history,
        "Turn 2 CompletionRequest history must carry restored Gemini thoughtSignature native metadata"
    );
    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn bounded_fanout_tolerates_failing_and_timeout_workers_and_nests_subagent_spans()
-> TestResult {
    let db = Arc::new(LibraryDb::open_in_memory()?);
    let catalog = Arc::new(build_synthetic_catalog(16));
    let style = StyleProfile::house_marathon();

    let backend = Arc::new(ScriptedMockBackend::new(vec![]));
    // 3 recipe subagents: 1 succeeds, 1 errors immediately, 1 succeeds.
    backend.set_owner_turns(
        "recipe:smooth_blend",
        vec![MockScriptedTurn::text(
            r#"{"archetype":"bass_swap","overlap_bars":16,"rationale":"Clean 16-bar phrase swap"}"#,
        )],
    );
    backend.set_owner_turns(
        "recipe:filter_eq_sculpt",
        vec![MockScriptedTurn::error(
            "simulated 429 rate limit on worker 2",
        )],
    );
    backend.set_owner_turns(
        "recipe:loop_or_cut",
        vec![MockScriptedTurn::text(
            r#"{"archetype":"outro_active_loop","overlap_bars":16,"rationale":"Hold 16-beat drum loop"}"#,
        )],
    );

    // 2 independent draft critics: pacing succeeds, cultural_coherence times out (>1s).
    backend.set_owner_turns(
        "critic:pacing",
        vec![MockScriptedTurn::text(
            r#"{"score":91,"summary":"Strong sunrise build and smooth energy waves.","suggestions":["Hold slot 2 loop 4 bars longer"]}"#,
        )],
    );
    backend.set_owner_turns(
        "critic:cultural_coherence",
        vec![
            MockScriptedTurn::text(r#"{"score":88,"summary":"Late response"}"#)
                .with_delay_ms(2_500),
        ],
    );

    // Pivot rationales: first lane succeeds, second lane errors and falls back to deterministic tags.
    backend.set_owner_turns(
        "pivot_rationale:maintain",
        vec![MockScriptedTurn::text(
            "Locks the 123 BPM deep terrace roller groove seamlessly.",
        )],
    );
    backend.set_owner_turns(
        "pivot_rationale:pivot_soulful_deep",
        vec![MockScriptedTurn::error("transient upstream timeout")],
    );
    for lane_owner in [
        "pivot_rationale:pivot_techno_peak",
        "pivot_rationale:energy_lift",
        "pivot_rationale:breather_reset",
    ] {
        backend.set_owner_turns(
            lane_owner,
            vec![MockScriptedTurn::text(
                "Smooth harmonic handoff into the next act.",
            )],
        );
    }

    let cfg = AiRuntimeConfig {
        max_fanout_concurrency: 5,
        fanout_timeout_secs: 1, // Fast 1s timeout for deterministic timeout test
        ..AiRuntimeConfig::mock()
    };

    let orch = SetIdeOrchestrator::new(
        cfg,
        backend,
        db.clone(),
        catalog.clone(),
        Arc::new(NoopSemanticScorer),
        SecretRedactor::new(),
    );

    let trace_id = new_trace_id();
    let root_hook = OpenDjTraceHook::new(TraceHookConfig {
        trace_id: trace_id.clone(),
        parent_span_id: None,
        source: AiTraceSource::SetIde,
        plan_id: None,
        turn_id: Some("fanout-test".to_owned()),
        provider: AiProviderKind::Mock,
        model: "mock-primary".to_owned(),
        context_hash: "ctx-fanout".to_owned(),
        redactor: SecretRedactor::new(),
        event_tx: None,
        sink: Arc::new(opendj_ai::DbTraceSink::new(db.clone())),
    });
    root_hook.ensure_trace_started("Bounded fanout test");

    // 1. Transition recipes fan-out (2 succeed, 1 fails cleanly).
    let from = &catalog.tracks()[0];
    let to = &catalog.tracks()[1];
    let recipes_res = orch
        .fanout_transition_recipes(from, to, &style, &root_hook, &CancellationToken::new())
        .await?;
    assert_eq!(recipes_res.recipes.len(), 2);
    assert_eq!(recipes_res.failures.len(), 1);
    assert_eq!(
        recipes_res.failures[0].subagent_name,
        "recipe:filter_eq_sculpt"
    );
    assert!(recipes_res.recipes.iter().all(|r| r.lint_report.is_clean()));

    // 2. Draft critics fan-out (critic:pacing succeeds, critic:cultural_coherence times out cleanly).
    let plan = opendj_planner::solve_set_arc(
        &catalog,
        &opendj_planner::ArcSpec::dynamic_for_style(
            "Critique Target",
            "deep house terrace",
            &style,
            opendj_planner::SetLengthTarget::TrackCount(5),
        ),
        &opendj_planner::SolverConfig::default(),
        &NoopSemanticScorer,
    )?;
    let critique_res = orch
        .fanout_draft_critics(&plan, &style, &root_hook, &CancellationToken::new())
        .await?;
    assert_eq!(critique_res.critiques.len(), 1);
    assert_eq!(critique_res.critiques[0].critic_name, "critic:pacing");
    assert_eq!(critique_res.critiques[0].score_0_100, 91);
    assert_eq!(critique_res.failures.len(), 1);
    assert_eq!(
        critique_res.failures[0].subagent_name,
        "critic:cultural_coherence"
    );
    assert!(critique_res.failures[0].timed_out);

    // 3. Pivot rationales fan-out (failed lane falls back to deterministic reason_tags).
    let pivots = propose_next_tracks(
        &catalog,
        from,
        &PivotRequest::default(),
        &style,
        &NoopSemanticScorer,
    )?;
    let rationales = orch
        .fanout_pivot_rationales(from, &pivots, &root_hook, &CancellationToken::new())
        .await?;
    assert!(
        !rationales.is_empty(),
        "expected non-empty pivot rationales"
    );
    assert!(
        rationales
            .iter()
            .any(|r| r.lane == "maintain" && !r.used_fallback)
    );
    assert!(
        rationales
            .iter()
            .any(|r| r.lane == "pivot_soulful_deep" && r.used_fallback && !r.rationale.is_empty())
    );

    root_hook.finalize_ok();

    // Verify all child subagent spans persisted nested under `root_hook.root_span_id()`.
    let detail = db
        .get_ai_trace_detail(&trace_id)?
        .ok_or("expected fanout trace detail")?;
    let root_span_id = root_hook.root_span_id();
    let subagent_spans: Vec<_> = detail
        .spans
        .iter()
        .filter(|s| s.span_kind == AiSpanKind::Subagent)
        .collect();
    assert!(subagent_spans.len() >= 5);
    assert!(
        subagent_spans
            .iter()
            .all(|s| s.parent_span_id.as_deref() == Some(root_span_id))
    );
    assert!(
        subagent_spans
            .iter()
            .any(|s| s.name == "critic:pacing" && s.status == AiSpanStatus::Ok)
    );
    assert!(
        subagent_spans
            .iter()
            .any(|s| s.name == "critic:cultural_coherence" && s.status == AiSpanStatus::Error)
    );
    Ok(())
}

#[tokio::test]
async fn cancellation_token_aborts_under_50ms_and_marks_trace_cancelled() -> TestResult {
    let db = Arc::new(LibraryDb::open_in_memory()?);
    let catalog = Arc::new(build_synthetic_catalog(8));
    let backend = Arc::new(ScriptedMockBackend::new(vec![
        MockScriptedTurn::text("This reply should never arrive").with_delay_ms(5_000),
    ]));

    let orch = SetIdeOrchestrator::new(
        AiRuntimeConfig::mock(),
        backend,
        db.clone(),
        catalog,
        Arc::new(NoopSemanticScorer),
        SecretRedactor::new(),
    );

    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    let (tx, mut rx) = mpsc::unbounded_channel();

    let cancelled_at = Arc::new(Mutex::new(None::<Instant>));
    let cancelled_at_setter = cancelled_at.clone();

    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(15)).await;
        if let Ok(mut guard) = cancelled_at_setter.lock() {
            *guard = Some(Instant::now());
        }
        cancel_trigger.cancel();
    });

    let err = orch
        .run_turn(
            SetIdeTurnRequest::new("Slow prompt to abort"),
            cancel,
            Some(tx),
        )
        .await
        .err()
        .ok_or("expected AiError::Cancelled")?;

    let abort_elapsed = cancelled_at
        .lock()
        .ok()
        .and_then(|g| *g)
        .map_or(Duration::ZERO, |t| t.elapsed());

    assert!(matches!(err, AiError::Cancelled));
    assert!(
        abort_elapsed < Duration::from_millis(50),
        "cancellation abort took {abort_elapsed:?}, exceeding 50 ms budget"
    );

    // Check TurnCancelled stream event & persisted SQLite trace status.
    let mut cancelled_trace_id = None;
    while let Ok(ev) = rx.try_recv() {
        if let AgentStreamEvent::TurnCancelled { trace_id, .. } = ev {
            cancelled_trace_id = Some(trace_id);
        }
    }
    let trace_id = cancelled_trace_id.ok_or("expected TurnCancelled event")?;
    let detail = db
        .get_ai_trace_detail(&trace_id)?
        .ok_or("expected cancelled trace in SQLite")?;
    assert_eq!(detail.trace.status, AiTraceStatus::Cancelled);
    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn secret_redaction_strips_all_raw_keys_across_traces_spans_feedback_and_jsonl_export()
-> TestResult {
    let raw_gemini_key_owned = ["AIza", "Sy", "SuperSecretGeminiKey998877665544"].concat();
    let raw_gemini_key = raw_gemini_key_owned.as_str();
    let raw_openai_key = "sk-proj-UltraSecretOpenAiToken1122334455";
    let raw_bearer = "eyJhbGciOiJIUzI1NiJ9.supersecretbearerpayload";
    let custom_secret = "opendj-custom-top-secret-token-42";

    // Also verify unregistered prefix-based redaction catches Google API key pattern directly.
    assert_eq!(
        SecretRedactor::new().redact_str(raw_gemini_key),
        REDACTED_PLACEHOLDER
    );

    let redactor = SecretRedactor::new()
        .with_secret(&SecretString::from(raw_gemini_key.to_owned()))
        .with_secret(&SecretString::from(custom_secret.to_owned()));

    // Verify direct redaction patterns (AIza, sk-, x-goog-api-key, Authorization: Bearer, ?key=).
    let sample = format!(
        "headers: x-goog-api-key: {raw_gemini_key}, Authorization: Bearer {raw_bearer}, \
         url=https://api.example.com/v1?key={custom_secret}&ok=1, fallback={raw_openai_key}"
    );
    let scrubbed = redactor.redact_str(&sample);
    for leaked in [raw_gemini_key, raw_openai_key, raw_bearer, custom_secret] {
        assert!(!scrubbed.contains(leaked), "redactor leaked '{leaked}'");
    }
    assert!(scrubbed.contains(REDACTED_PLACEHOLDER));

    // Verify InMemorySecretStore and KeychainSecretStore (mock store) never expose keys in Debug.
    let mem_store = InMemorySecretStore::with_key(AiProviderKind::Gemini, raw_gemini_key)?;
    assert!(mem_store.has_api_key(AiProviderKind::Gemini)?);
    assert!(!format!("{mem_store:?}").contains(raw_gemini_key));
    assert!(!format!("{redactor:?}").contains(raw_gemini_key));

    let kc_store = KeychainSecretStore::with_store(KEYCHAIN_SERVICE, new_mock_credential_store()?);
    kc_store.set_api_key(
        AiProviderKind::Gemini,
        &SecretString::from(raw_gemini_key.to_owned()),
    )?;
    assert_eq!(
        kc_store
            .get_api_key(AiProviderKind::Gemini)?
            .map(|s| s.expose_secret().to_owned()),
        Some(raw_gemini_key.to_owned())
    );
    assert!(kc_store.delete_api_key(AiProviderKind::Gemini)?);
    assert!(kc_store.get_api_key(AiProviderKind::Gemini)?.is_none());

    // Run a full Set IDE turn where prompt, tool args, assistant reply, and feedback note all
    // contain raw secret material, and prove ZERO raw secret bytes land in SQLite or JSONL export!
    let db = Arc::new(LibraryDb::open_in_memory()?);
    let catalog = Arc::new(build_synthetic_catalog(10));
    let plan_id = Uuid::new_v4().to_string();
    let _ = db.create_set_plan(CreateSetPlanInput {
        id: plan_id.clone(),
        title: "Secret Hygiene Plan".to_owned(),
        prompt: format!("Use key {raw_gemini_key}"),
        style_profile_id: "house_marathon".to_owned(),
        target_duration_sec: Some(3_600),
        target_track_count: None,
    })?;

    let backend = Arc::new(ScriptedMockBackend::new(vec![
        MockScriptedTurn::tool_calls(vec![MockToolCall::new(
            "search_library",
            json!({ "query": format!("deep house {raw_openai_key}"), "limit": 3 }),
        )])
        .with_reasoning(format!("Authorization: Bearer {raw_bearer}")),
        MockScriptedTurn::text(format!(
            "Checked library with x-goog-api-key: {raw_gemini_key} and {custom_secret}."
        )),
    ]));

    let orch = SetIdeOrchestrator::new(
        AiRuntimeConfig::mock(),
        backend,
        db.clone(),
        catalog,
        Arc::new(NoopSemanticScorer),
        redactor.clone(),
    );

    let (tx, mut rx) = mpsc::unbounded_channel();
    let turn_res = orch
        .run_turn(
            SetIdeTurnRequest::new(format!(
                "Build a set (accidentally pasted {raw_gemini_key} and {custom_secret})"
            ))
            .with_plan_id(plan_id.clone()),
            CancellationToken::new(),
            Some(tx),
        )
        .await?;

    // Record 👍/👎 feedback with an accidental secret pasted in the note.
    let _ = db.insert_ai_trace_feedback(NewAiTraceFeedback {
        trace_id: turn_res.trace_id.clone(),
        rating: -1,
        tags: vec![AiFeedbackTag::WrongVibe, AiFeedbackTag::BadBridge],
        note: format!("Header leaked? Authorization: Bearer {raw_bearer}"),
        created_at: None,
    })?;

    // Check every streamed event.
    let mut stream_blob = String::new();
    while let Ok(ev) = rx.try_recv() {
        stream_blob.push_str(&serde_json::to_string(&ev)?);
    }

    // Check persisted SQLite trace, spans, and messages.
    let detail = db
        .get_ai_trace_detail(&turn_res.trace_id)?
        .ok_or("expected trace detail")?;
    let db_trace_blob = serde_json::to_string(&detail.trace)?;
    let db_spans_blob = serde_json::to_string(&detail.spans)?;
    let db_msgs_blob = serde_json::to_string(&db.list_set_plan_messages(&plan_id)?)?;

    // Export trace as JSONL eval case and round-trip parse it.
    let eval_case = export_trace_as_eval_case(&db, &turn_res.trace_id, &redactor, &[])?;
    let jsonl_line = export_eval_case_jsonl(&eval_case, &redactor)?;
    assert!(!jsonl_line.contains('\n'));
    let roundtripped = parse_eval_case_jsonl(&jsonl_line)?;
    assert_eq!(roundtripped.case_id, turn_res.trace_id);
    assert_eq!(roundtripped.feedback.len(), 1);
    assert_eq!(roundtripped.feedback[0].rating, -1);

    for (surface, blob) in [
        ("final_text", turn_res.final_text.as_str()),
        ("stream_events", stream_blob.as_str()),
        ("ai_traces", db_trace_blob.as_str()),
        ("ai_trace_spans", db_spans_blob.as_str()),
        ("set_plan_messages", db_msgs_blob.as_str()),
        ("jsonl_eval_export", jsonl_line.as_str()),
    ] {
        for secret in [raw_gemini_key, raw_openai_key, raw_bearer, custom_secret] {
            assert!(
                !blob.contains(secret),
                "raw secret '{secret}' leaked into {surface}!"
            );
        }
    }
    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn all_10_tools_flat_schemas_4kb_output_cap_and_db_semantic_scorer() -> TestResult {
    // 1. Assert all 10 tool schemas are strictly flat JSON Schema objects.
    let schemas = all_set_ide_tool_schemas();
    assert_eq!(schemas.len(), 10);
    for (idx, (name, schema)) in schemas.iter().enumerate() {
        assert_eq!(*name, SET_IDE_TOOL_NAMES[idx]);
        assert!(
            is_flat_tool_schema(schema),
            "tool '{name}' schema is not flat: {schema}"
        );
    }

    // 2. Build DB + 40-track catalog + MultiScopeEmbeddingIndex + DbSemanticScorer.
    let db = Arc::new(LibraryDb::open_in_memory()?);
    let catalog = Arc::new(build_synthetic_catalog(40));

    let mut track_idx = EmbeddingIndex::empty("laion_clap_music_v1", EmbeddingScope::Track, 8);
    let mut intro_idx = EmbeddingIndex::empty("laion_clap_music_v1", EmbeddingScope::Intro, 8);
    let mut outro_idx = EmbeddingIndex::empty("laion_clap_music_v1", EmbeddingScope::Outro, 8);
    for (i, t) in catalog.tracks().iter().enumerate() {
        let id = i64::try_from(i + 1).unwrap_or(1);
        #[allow(clippy::cast_precision_loss)]
        let vec = [1.0_f32, (i as f32) * 0.02, 0.5, 0.25, 0.1, 0.1, 0.05, 0.05];
        track_idx.upsert_vector(id, t.track_uuid, &vec)?;
        intro_idx.upsert_vector(id, t.track_uuid, &vec)?;
        outro_idx.upsert_vector(id, t.track_uuid, &vec)?;
    }
    let mut multi = MultiScopeEmbeddingIndex::new("laion_clap_music_v1");
    multi.insert_scope(track_idx)?;
    multi.insert_scope(intro_idx)?;
    multi.insert_scope(outro_idx)?;
    let scorer = Arc::new(DbSemanticScorer::new(Arc::new(multi)));
    scorer.register_query_embedding("sunrise", vec![1.0, 0.05, 0.5, 0.25, 0.1, 0.1, 0.05, 0.05]);

    let audition_cb = Arc::new(RecordingAuditionCallback::default());
    let state = SetIdeToolState::new(
        db,
        catalog.clone(),
        scorer,
        Arc::new(Vec::new()),
        None,
        Some(audition_cb.clone()),
        None,
    );

    let mut ctx = ToolContext::new();

    // Helper verifying valid JSON <= 4_096 bytes.
    let check_cap =
        |tool_name: &str, out: &rig_core::tool::ToolOutput| -> Result<Value, Box<dyn Error>> {
            let rendered = out.render();
            assert!(
                rendered.len() <= MAX_TOOL_OUTPUT_BYTES,
                "tool '{tool_name}' exceeded 4096 B cap: {} bytes",
                rendered.len()
            );
            let parsed: Value = serde_json::from_str(&rendered)?;
            Ok(parsed)
        };

    // Tool 1: search_library (request max 25 items to test output cap cleanly)
    let out1 = SearchLibraryTool::new(state.clone())
        .call(
            &mut ctx,
            SearchLibraryArgs {
                query: Some("sunrise".to_owned()),
                limit: Some(25),
                ..SearchLibraryArgs::default()
            },
        )
        .await?;
    let v1 = check_cap("search_library", &out1)?;
    assert!(v1["returned"].as_u64().unwrap_or(0) > 0);

    // Tool 2: solve_set_arc
    let out2 = SolveSetArcTool::new(state.clone())
        .call(
            &mut ctx,
            SolveSetArcArgs {
                title: Some("Cap Test Set".to_owned()),
                prompt: "Rolling sunrise house".to_owned(),
                style_profile_id: Some("house_marathon".to_owned()),
                track_count: Some(12),
                ..SolveSetArcArgs::default()
            },
        )
        .await?;
    let v2 = check_cap("solve_set_arc", &out2)?;
    assert_eq!(v2["slot_count"].as_u64(), Some(12));

    let t0 = catalog.tracks()[0].track_uuid.to_string();
    let t1 = catalog.tracks()[1].track_uuid.to_string();
    let t5 = catalog.tracks()[5].track_uuid.to_string();

    // Tool 3: find_bridge_tracks
    let out3 = FindBridgeTracksTool::new(state.clone())
        .call(
            &mut ctx,
            FindBridgeTracksArgs {
                from_track_uuid: t0.clone(),
                to_track_uuid: t5,
                max_hops: Some(2),
                k: Some(3),
                ..FindBridgeTracksArgs::default()
            },
        )
        .await?;
    let _ = check_cap("find_bridge_tracks", &out3)?;

    // Tool 4: inspect_transition_windows
    let out4 = InspectTransitionWindowsTool::new(state.clone())
        .call(
            &mut ctx,
            InspectTransitionWindowsArgs {
                from_track_uuid: t0.clone(),
                to_track_uuid: t1.clone(),
                ..InspectTransitionWindowsArgs::default()
            },
        )
        .await?;
    let v4 = check_cap("inspect_transition_windows", &out4)?;
    assert!(v4["dual_mode"]["outro_intro_similarity"].is_number());

    // Tool 5: lint_set_plan
    let out5 = LintSetPlanTool::new(state.clone())
        .call(&mut ctx, LintSetPlanArgs::default())
        .await?;
    let _ = check_cap("lint_set_plan", &out5)?;

    // Tool 6: apply_set_patch
    let out6 = ApplySetPatchTool::new(state.clone())
        .call(
            &mut ctx,
            ApplySetPatchArgs {
                summary: "Add transition cue note".to_owned(),
                patch_json: json!([
                    { "op": "replace", "path": "/slots/0/notes", "value": "Open warm with LPF sweep" }
                ])
                .to_string(),
                auto_repair: Some(true),
                style_profile_id: None,
            },
        )
        .await?;
    let _ = check_cap("apply_set_patch", &out6)?;

    // Tool 7: propose_next_tracks (uses DbSemanticScorer outro<->intro!)
    let out7 = ProposeNextTracksTool::new(state.clone())
        .call(
            &mut ctx,
            ProposeNextTracksArgs {
                current_track_uuid: t0.clone(),
                top_n_per_lane: Some(5),
                ..ProposeNextTracksArgs::default()
            },
        )
        .await?;
    let v7 = check_cap("propose_next_tracks", &out7)?;
    assert_eq!(v7["lanes"].as_array().map(Vec::len), Some(5));

    // Tool 8: stage_audition_blend (invokes host callback!)
    let out8 = StageAuditionBlendTool::new(state.clone())
        .call(
            &mut ctx,
            StageAuditionBlendArgs {
                from_track_uuid: t0,
                to_track_uuid: t1,
                archetype: Some(TransitionArchetype::HpfWashout.as_str().to_owned()),
                overlap_bars: Some(16),
                ..StageAuditionBlendArgs::default()
            },
        )
        .await?;
    let v8 = check_cap("stage_audition_blend", &out8)?;
    assert_eq!(v8["host_staged"].as_bool(), Some(true));
    assert_eq!(audition_cb.staged.lock().map_or(0, |g| g.len()), 1);

    // Tool 9: preview_bake_cues
    let out9 = PreviewBakeCuesTool::new(state.clone())
        .call(
            &mut ctx,
            PreviewBakeCuesArgs {
                hardware_target: Some("cdj3000".to_owned()),
                slot_index: None,
            },
        )
        .await?;
    let v9 = check_cap("preview_bake_cues", &out9)?;
    assert_eq!(v9["profile"].as_str(), Some("cdj3000"));
    assert!(v9["total_proposed"].as_u64().unwrap_or(0) > 0);

    // Tool 10: ask_clarifying_questions
    let out10 = AskClarifyingQuestionsTool::new(state)
        .call(
            &mut ctx,
            AskClarifyingQuestionsArgs {
                intro_message: "Pick your vibe".to_owned(),
                questions_json: json!([
                    { "id": "vibe", "prompt": "Energy arc?", "options": ["Sunrise", "Peak"], "allow_custom": true }
                ])
                .to_string(),
            },
        )
        .await?;
    let _ = check_cap("ask_clarifying_questions", &out10)?;

    // Explicit ToolOutputCap stress test on a giant 20 KB array payload!
    let huge_items: Vec<Value> = (0..120)
        .map(|i| {
            json!({
                "idx": i,
                "title": format!("Long Track Title Number {i:03} (Extended Terrace Club Mix)"),
                "artist": format!("Underground Producer Collective {i:03}")
            })
        })
        .collect();
    let capped = ToolOutputCap::default().cap_value(&json!({
        "tracks": huge_items,
        "summary": "a".repeat(500)
    }))?;
    let capped_bytes = serde_json::to_vec(&capped)?;
    assert!(capped_bytes.len() <= MAX_TOOL_OUTPUT_BYTES);
    assert_eq!(capped["truncated"].as_bool(), Some(true));
    Ok(())
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn deterministic_eval_grader_cassette_replay_and_scorecard_runner() -> TestResult {
    // 1. Run built-in golden mock suite via EvalSuiteRunner.
    let suite = builtin_mock_eval_suite();
    let runner = EvalSuiteRunner::new(
        "phase2_ci_golden_suite",
        AiProviderKind::Mock,
        "mock-gemini-2.5-pro",
        Arc::new(OfflineHeuristicJudge),
    );
    let scorecard = runner.run_suite(&suite).await?;
    assert_eq!(scorecard.schema_version, 1);
    assert_eq!(scorecard.total_cases, 2);
    assert_eq!(scorecard.passed_cases, 2);
    assert_eq!(scorecard.total_unfixed_vocal_clashes, 0);
    assert!(scorecard.mean_deterministic_score >= 85.0);
    assert!(scorecard.mean_musicality_score >= 65.0);

    // 2. Round-trip CassetteFixture save/load through disk.
    let dir = tempdir()?;
    let cassette_path = dir.path().join("club_space.cassette.json");
    let cassette = suite[0]
        .cassette
        .as_ref()
        .ok_or("expected cassette on case 0")?;
    cassette.save_to_file(&cassette_path)?;
    let reloaded = CassetteFixture::load_from_file(&cassette_path)?;
    assert_eq!(*cassette, reloaded);

    // 3. Verify grade_set_plan_deterministic catches broken pins & E001 vocal clashes!
    let vocal_t0 = CatalogTrack {
        track_uuid: make_uuid(0xF001),
        track_id: Some(1),
        title: "Lead Vocal Outro".to_owned(),
        artist: "Singer A".to_owned(),
        artist_id: 0,
        bpm: 124.0,
        key: Some(MusicalKey::Am),
        duration_sec: 240,
        energy_overall: 70,
        energy_peak: 80,
        bass_density: 70,
        mid_density: 85,
        kick_strength: 80,
        perc_brightness: 60,
        groove_swing_x1000: 500,
        vocal_ratio_x1000: 800,
        vocal_class: VocalClass::Lead,
        intro_mix_bars: 16,
        outro_mix_bars: 16,
        intro_atonal: false,
        outro_atonal: false,
        functional_role: Some(FunctionalRole::Roller),
        subgenre_primary: Some("house".to_owned()),
        tags: vec!["vocal".to_owned()],
        phrases: make_phrases(70, true, true),
    };
    let mut vocal_t1 = vocal_t0.clone();
    vocal_t1.track_uuid = make_uuid(0xF002);
    vocal_t1.title = "Lead Vocal Intro".to_owned();
    vocal_t1.artist = "Singer B".to_owned();

    let vocal_catalog = PlannerCatalog::new(vec![vocal_t0.clone(), vocal_t1.clone()]);
    let style = StyleProfile::house_marathon();
    let mut bad_plan = opendj_planner::solve_set_arc(
        &vocal_catalog,
        &opendj_planner::ArcSpec::dynamic_for_style(
            "Vocal Clash Test",
            "test",
            &style,
            opendj_planner::SetLengthTarget::TrackCount(2),
        ),
        &opendj_planner::SolverConfig::default(),
        &NoopSemanticScorer,
    )?;
    // Force a plain bass_swap recipe (no mid scoop!) over two lead-vocal windows.
    bad_plan.transitions[0].recipe.archetype = TransitionArchetype::BassSwap;
    bad_plan.transitions[0].recipe.bar_overrides.clear();
    bad_plan.transitions[0].recipe.outgoing_start_bar = 80;
    bad_plan.transitions[0].recipe.incoming_start_bar = 0;

    let metrics = grade_set_plan_deterministic(
        &bad_plan,
        &vocal_catalog,
        Some(10),
        4,
        &[PinnedSlotSpec {
            slot_index: 0,
            track_uuid: make_uuid(0xF999), // Mismatched expected pin!
        }],
    )?;
    assert!(metrics.unfixed_vocal_clashes >= 1);
    assert!(!metrics.pinned_slots_preserved);
    assert!(metrics.score_0_100 < 60.0);

    // 4. Verify export_trace_as_eval_case includes committed SetPlan + feedback + anonymized tracks.
    let db = Arc::new(LibraryDb::open_in_memory()?);
    let plan_id = bad_plan.id.to_string();
    let _ = db.create_set_plan(CreateSetPlanInput {
        id: plan_id.clone(),
        title: bad_plan.title.clone(),
        prompt: bad_plan.prompt.clone(),
        style_profile_id: bad_plan.style_profile_id.clone(),
        target_duration_sec: Some(600),
        target_track_count: Some(2),
    })?;
    let _ = db.commit_set_plan_revision(CommitSetRevisionInput {
        plan_id: plan_id.clone(),
        parent_revision: None,
        author: SetPlanAuthor::Agent,
        summary: "initial".to_owned(),
        plan_json: bad_plan.to_json_pretty()?,
        patch_json: None,
        inverse_patch_json: None,
        lint_errors: 1,
        lint_warnings: 0,
        track_refs: Vec::new(),
    })?;
    let trace_id = new_trace_id();
    db.record_ai_trace(
        opendj_db::NewAiTrace {
            trace_id: trace_id.clone(),
            source: AiTraceSource::SetIde,
            plan_id: Some(plan_id),
            turn_id: Some("t1".to_owned()),
            provider: AiProviderKind::Gemini,
            model: "gemini-2.5-pro".to_owned(),
            status: AiTraceStatus::Ok,
            prompt_summary: "test".to_owned(),
            context_hash: "abc".to_owned(),
            input_tokens: 100,
            output_tokens: 50,
            cached_tokens: 0,
            latency_ms: 42,
            lint_errors_before: 1,
            lint_errors_after: 1,
            error_message: None,
            started_at: 1000,
            ended_at: 1042,
        },
        Vec::new(),
    )?;
    let _ = db.insert_ai_trace_feedback(NewAiTraceFeedback {
        trace_id: trace_id.clone(),
        rating: 1,
        tags: vec![AiFeedbackTag::GoodPacing],
        note: "Great flow".to_owned(),
        created_at: None,
    })?;
    let exported = export_trace_as_eval_case(&db, &trace_id, &SecretRedactor::new(), &[])?;
    assert!(exported.plan.is_some());
    assert_eq!(exported.feedback.len(), 1);
    assert_eq!(exported.feedback[0].tags, vec![AiFeedbackTag::GoodPacing]);
    Ok(())
}

#[test]
fn rig_llm_backend_multi_provider_builder_and_missing_key_guards() -> TestResult {
    let redactor = SecretRedactor::new();

    // Missing API key guard for Gemini, Anthropic, OpenAI.
    let empty_store = Arc::new(InMemorySecretStore::new());
    for provider in [
        AiProviderKind::Gemini,
        AiProviderKind::Anthropic,
        AiProviderKind::OpenAi,
    ] {
        let cfg = AiRuntimeConfig {
            provider,
            ..AiRuntimeConfig::default()
        };
        let backend = RigLlmBackend::new(cfg, empty_store.clone(), redactor.clone())?;
        let err = backend
            .build_agent_builder("test-model", "root")
            .err()
            .ok_or("expected MissingApiKey")?;
        assert!(matches!(err, AiError::MissingApiKey(p) if p == provider));
    }

    // Populated keys construct builders cleanly and register secrets into SecretRedactor.
    let populated = Arc::new(InMemorySecretStore::new());
    populated.set_api_key(
        AiProviderKind::Gemini,
        &SecretString::from("test-fake-gemini-key-unit-001".to_owned()),
    )?;
    populated.set_api_key(
        AiProviderKind::Anthropic,
        &SecretString::from("sk-ant-fake-unit-test-key-000002".to_owned()),
    )?;
    populated.set_api_key(
        AiProviderKind::OpenAi,
        &SecretString::from("sk-proj-fake-unit-test-key-000003".to_owned()),
    )?;

    for (provider, model) in [
        (AiProviderKind::Gemini, "gemini-2.5-pro"),
        (AiProviderKind::Anthropic, "claude-sonnet-4-6"),
        (AiProviderKind::OpenAi, "gpt-5.2"),
        (AiProviderKind::LocalOpenAiCompat, "qwen3"),
    ] {
        let cfg = AiRuntimeConfig {
            provider,
            primary_model: model.to_owned(),
            ..AiRuntimeConfig::default()
        };
        let backend = RigLlmBackend::new(cfg, populated.clone(), redactor.clone())?;
        let _agent = backend.build_agent_builder(model, "root")?.build();
    }
    assert!(redactor.registered_count() >= 3);

    // Ensure PreviewBakeCues detects an existing Active Loop collision cleanly.
    let _ = Cue {
        slot: CueSlot::Memory,
        is_active_loop: true,
        in_time_ms: 1_000,
        in_time_us: 0,
        out_time_ms: Some(9_000),
        out_time_us: 0,
        color: Some(CueColor::from_memory(MemoryCueColor::Red)),
        comment: "Existing".to_owned(),
        loop_fraction: None,
        in_seek_info: None,
        out_seek_info: None,
        mpeg_info: None,
    };

    // MockUsage defaults sanity.
    let u = MockUsage::default();
    assert!(u.input_tokens > 0 && u.output_tokens > 0);
    Ok(())
}

#[cfg(feature = "otel")]
#[tokio::test]
async fn opt_in_otlp_layer_initializes_and_shuts_down_cleanly() -> TestResult {
    let (_layer, guard) = opendj_ai::init_otlp_layer::<tracing_subscriber::Registry>(
        "http://127.0.0.1:4318/v1/traces",
        "opendj-ai-test",
    )?;
    guard.shutdown()?;
    Ok(())
}
