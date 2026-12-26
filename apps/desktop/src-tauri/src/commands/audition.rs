//! Phase-1 Audition Blend sandbox, dual-mode BPM/Key compatibility preview, deterministic
//! transition linting, direct global CDJ hardware cue baking, and single-source-of-truth
//! `Esc` Abort / `Cmd+Z` Undo commands.

use std::collections::HashMap;
use std::sync::Arc;

use opendj_audio::{
    AutomatableParam, DeckId, PitchRange, RampDuration, ScheduledAction, TriggerWhen,
    UndoPlayheadMode,
};
use opendj_core::{
    BeatFeatureFrame, BeatGrid, Cue, CueSlot, DeckAutomationParam, KeyNotation, LoopFraction,
    MusicalKey, RampCurve, TrackMirFeatures, TrackPhrase, VocalPresence, energy_100_to_1_10,
    unpack_beat_features,
};
use opendj_db::{CueRecord, TrackDetail};
use opendj_planner::{
    BakeItemStatus, BakePreviewReport, BakeResolution, BarExactOverride, BpmGlideSpec,
    CompiledTransition, CueTimingContext, DualModeEval, FULL_KILL_DB, HardwareTargetProfile,
    LintAutoRepair, LintDiagnostic, LintSeverity, LintTrackContext, ModeEval, OutroLoopSpec,
    OverrideSource, PitchMode, ProposedCue, RecipeTrackContext, StyleProfile, TrackBakeInput,
    TransitionArchetype, TransitionDeck, TransitionLintInput, TransitionRamp, TransitionRecipe,
    apply_lint_repair, compile_transition_recipe, evaluate_dual_mode, lint_transition,
    preview_bake_cues as planner_preview_bake_cues, propose_default_recipes,
    propose_transition_cues, repitch_semitone_and_cents, resolve_bake_operations,
    shift_key_semitones,
};
use tauri::State;
use uuid::Uuid;

use crate::commands::audio::load_deck_with_handles;
use crate::commands::mir::read_local_pvdi;
use crate::dto::{
    AuditionSessionDto, AuditionStateEvent, AuditionStatusDto, AutomationCurveSegmentDto,
    BakeCuesPreviewDto, BakeCuesRequestDto, BakeCuesResultDto, BakeCuesTargetDto,
    BakeItemStatusDto, BakeResolutionDto, BarExactParamOverrideDto, ConfirmBakeCuesRequestDto,
    CueColorDto, CueInputDto, CueRecordDto, CurveVisualStateDto, DeckIdDto, LoopFractionDto,
    ModeCompatDto, OverrideSourceDto, ProposedCueBakeItemDto, StageAuditionRequestDto,
    TrackCueBakePlanDto, TransitionArchetypeDto, TransitionLintDto, TransitionPreviewDto,
    TransitionPreviewRequestDto, TransitionRecipeDto, UndoAutomationResultDto, usize_to_u32,
};
use crate::error::{BackendError, Result};
use crate::state::{
    AppState, AuditionSessionState, AutomationUndoUiEntry, DesktopCoreHandles, PendingBakePreview,
    PreAuditionDeckSnapshot,
};

/// Default built-in `StyleProfile` used when the caller omits `style_profile_id`.
const DEFAULT_STYLE_PROFILE_ID: &str = "house_marathon";

/// Maximum pre-roll bars permitted in Audition Blend staging.
const MAX_PRE_ROLL_BARS: u16 = 32;

// ============================================================================
// Pure-Rust Service Methods
// ============================================================================

/// Evaluates dual-mode Key Lock ON vs. OFF compatibility, proposes 2–3 contrasting recipes,
/// compiles the active recipe into sample-accurate WebGL2 curves, and runs the `<5 ms` linter.
///
/// # Errors
/// Returns [`BackendError`] if either track is missing, `style_profile_id` is unknown, `target_bpm`
/// is invalid, or recipe compilation fails.
pub fn compute_transition_preview_service(
    state: &AppState,
    req: &TransitionPreviewRequestDto,
) -> Result<TransitionPreviewDto> {
    compute_transition_preview_with_handles(&state.core_handles(), req)
}

pub(crate) fn compute_transition_preview_with_handles(
    state: &DesktopCoreHandles,
    req: &TransitionPreviewRequestDto,
) -> Result<TransitionPreviewDto> {
    let style = resolve_style_profile(req.style_profile_id.as_deref())?;
    let ctx_a = load_track_plan_context(state, req.track_a_id, Some(DeckId::A))?;
    let ctx_b = load_track_plan_context(state, req.track_b_id, Some(DeckId::B))?;

    let target_bpm = req
        .target_bpm
        .or_else(|| req.recipe_override.as_ref().map(|r| r.target_bpm))
        .unwrap_or_else(|| f64::from(ctx_a.bpm));
    validate_target_bpm(target_bpm)?;

    #[allow(clippy::cast_possible_truncation)]
    let target_bpm_f32 = target_bpm as f32;
    let proposals = propose_default_recipes(
        &ctx_a.recipe_ctx(),
        &ctx_b.recipe_ctx(),
        target_bpm_f32,
        &style,
    )?;

    let dual = proposals.first().map_or_else(
        || evaluate_pair_dual_mode(&ctx_a, &ctx_b, target_bpm_f32, &style),
        |p| p.compat.clone(),
    );
    let recommended_key_lock = matches!(dual.best.pitch_mode, PitchMode::KeyLockOn);

    let recipes: Vec<TransitionRecipeDto> = proposals
        .iter()
        .map(|p| {
            planner_recipe_to_dto(
                &p.recipe,
                &p.compiled,
                recommended_key_lock,
                target_bpm,
                Some(p.label.clone()),
                Some(p.rationale.clone()),
            )
        })
        .collect();

    let active_recipe = match &req.recipe_override {
        Some(custom) => custom.clone(),
        None => recipes.first().cloned().ok_or_else(|| {
            BackendError::Internal("planner produced zero transition recipe proposals".to_owned())
        })?,
    };

    let (compiled, compat_on, compat_off, diagnostics) =
        compile_and_lint_recipe(&ctx_a, &ctx_b, &active_recipe, &style)?;
    let (curves_a, curves_b) =
        compiled_to_curve_segments(&compiled, &ctx_a, &ctx_b, 0, CurveVisualStateDto::Planned);

    let error_count = diagnostics
        .iter()
        .filter(|d| d.severity == crate::dto::LintSeverityDto::Error)
        .count();
    let warn_count = diagnostics
        .iter()
        .filter(|d| d.severity == crate::dto::LintSeverityDto::Warning)
        .count();

    tracing::info!(
        track_a_id = req.track_a_id,
        track_b_id = req.track_b_id,
        style = %style.id,
        target_bpm,
        archetype = ?active_recipe.archetype,
        recommended_key_lock,
        lint_errors = error_count,
        lint_warnings = warn_count,
        "computed transition preview"
    );

    Ok(TransitionPreviewDto {
        style_profile_id: style.id,
        target_bpm: active_recipe.target_bpm,
        compat_key_lock_on: compat_on,
        compat_key_lock_off: compat_off,
        recommended_key_lock,
        recipes,
        active_recipe,
        curves_a,
        curves_b,
        diagnostics,
    })
}

/// Stages an Audition Blend sandbox session on Deck A (Outgoing) and Deck B (Incoming):
/// - On first entry (when no audition session is active), saves pre-audition `Arc<DeckTrackData>`
///   entries and RT Bookmark slot `0` so `[Exit & Restore]` returns cleanly without re-decoding.
/// - Ensures Track A is loaded on Deck A and Track B on Deck B (reusing already-loaded decks).
/// - Seeks Deck A to `pre_roll_bars` before `mix_out_bar_a` and cues Deck B at `mix_in_bar_b`.
/// - Stages initial mixer/EQ/filter/pitch states ready for `play_audition_blend`.
///
/// # Errors
/// Returns [`BackendError`] if tracks/profile/recipe are invalid or audio commands fail.
pub fn stage_audition_blend_service(
    state: &AppState,
    req: &StageAuditionRequestDto,
) -> Result<AuditionSessionDto> {
    stage_audition_blend_with_handles(&state.core_handles(), req)
}

pub(crate) fn stage_audition_blend_with_handles(
    state: &DesktopCoreHandles,
    req: &StageAuditionRequestDto,
) -> Result<AuditionSessionDto> {
    let style = resolve_style_profile(req.style_profile_id.as_deref())?;
    validate_target_bpm(req.recipe.target_bpm)?;

    // Preserve pre-audition decks + Bookmark slot 0 on first entry; reuse across recipe switches.
    let existing_session = state.get_audition_session()?;
    let (session_id, pre_audition_decks) = if let Some(prev) = existing_session {
        if prev.automation_group_id != 0 {
            state.with_audio_handle(|h| {
                h.cancel_automation_group(Some(prev.automation_group_id), true)?;
                Ok(())
            })?;
        }
        (prev.session_id, prev.pre_audition_decks)
    } else {
        let pre_decks = PreAuditionDeckSnapshot {
            deck_a: state.get_loaded_deck(DeckId::A)?,
            deck_b: state.get_loaded_deck(DeckId::B)?,
        };
        state.with_audio_handle(|h| {
            h.save_named_bookmark(0)?;
            Ok(())
        })?;
        (Uuid::new_v4().to_string(), pre_decks)
    };

    // Load tracks only if not already resident on the respective deck.
    ensure_deck_loaded(state, DeckIdDto::A, req.track_a_id)?;
    ensure_deck_loaded(state, DeckIdDto::B, req.track_b_id)?;

    let ctx_a = load_track_plan_context(state, req.track_a_id, Some(DeckId::A))?;
    let ctx_b = load_track_plan_context(state, req.track_b_id, Some(DeckId::B))?;

    let (compiled, compat_on, compat_off, diagnostics) =
        compile_and_lint_recipe(&ctx_a, &ctx_b, &req.recipe, &style)?;

    let pre_roll_bars = req.pre_roll_bars.min(MAX_PRE_ROLL_BARS);
    let mix_out_beat_a = compiled.outgoing_start_beat;
    let pre_roll_beat_a = mix_out_beat_a.saturating_sub(u32::from(pre_roll_bars) * 4);
    let mix_in_beat_b = compiled.incoming_start_beat;

    let deck_a_pre_roll_frame = ctx_a.beat_to_frame(pre_roll_beat_a);
    let deck_a_mix_out_frame = ctx_a.beat_to_frame(mix_out_beat_a);
    let deck_b_mix_in_frame = ctx_b.beat_to_frame(mix_in_beat_b);

    apply_audition_staging_state(
        state,
        &ctx_a,
        &ctx_b,
        &req.recipe,
        &compiled,
        deck_a_pre_roll_frame,
        deck_b_mix_in_frame,
    )?;

    let (curves_a, curves_b) = compiled_to_curve_segments(
        &compiled,
        &ctx_a,
        &ctx_b,
        0,
        CurveVisualStateDto::GhostPending,
    );

    let session = AuditionSessionState {
        session_id,
        automation_group_id: 0,
        status: AuditionStatusDto::Staged,
        track_a_id: req.track_a_id,
        track_b_id: req.track_b_id,
        pre_roll_bars,
        style_profile_id: style.id,
        deck_a_pre_roll_frame,
        deck_a_mix_out_frame,
        deck_b_mix_in_frame,
        recipe: req.recipe.clone(),
        compat_key_lock_on: compat_on,
        compat_key_lock_off: compat_off,
        curves_a,
        curves_b,
        diagnostics,
        pre_audition_decks,
    };

    let dto = session.to_dto();
    state.set_audition_session(Some(session))?;

    tracing::info!(
        session_id = %dto.session_id,
        track_a_id = req.track_a_id,
        track_b_id = req.track_b_id,
        pre_roll_bars,
        deck_a_pre_roll_frame,
        deck_a_mix_out_frame,
        deck_b_mix_in_frame,
        archetype = ?req.recipe.archetype,
        "staged audition blend"
    );

    Ok(dto)
}

/// Arms and fires the currently staged Audition Blend on the lock-free RT audio engine:
/// - Allocates a monotonic `AutomationGroupId` (`1..=u32::MAX - 1`).
/// - Pushes UI undo metadata onto `AppState.automation_undo_stack` (cap `32`) paired 1:1 with
///   `BeginAutomationGroup { save_undo_snapshot: true }` on `opendj-audio`'s 32-slot RT undo ring.
/// - Schedules beat-locked Deck B `SeekFrame`/`Play`/`SyncPhaseAndBpm`, optional Outro Loop,
///   and all sample-accurate `AtDeckFrame` EQ/filter/fader/`pitch_ratio` ramps.
/// - Starts Deck A playback from its staged pre-roll frame.
///
/// # Errors
/// Returns [`BackendError`] if no audition blend is staged or audio command dispatch fails.
#[allow(clippy::too_many_lines)]
pub fn play_audition_blend_service(state: &AppState) -> Result<AuditionSessionDto> {
    play_audition_blend_with_handles(&state.core_handles())
}

#[allow(clippy::too_many_lines)]
pub(crate) fn play_audition_blend_with_handles(
    state: &DesktopCoreHandles,
) -> Result<AuditionSessionDto> {
    let prev_session = state.get_audition_session()?.ok_or_else(|| {
        BackendError::InvalidArgument(
            "no audition blend staged; call stage_audition_blend first".to_owned(),
        )
    })?;

    let ctx_a = load_track_plan_context(state, prev_session.track_a_id, Some(DeckId::A))?;
    let ctx_b = load_track_plan_context(state, prev_session.track_b_id, Some(DeckId::B))?;

    let planner_recipe = recipe_dto_to_planner(&prev_session.recipe, ctx_a.bpm)?;
    let compiled = compile_transition_recipe(&planner_recipe)?;

    let group_id = state.allocate_automation_group_id();
    let label = format!("Audition {}", compiled.archetype);
    let _ = state.push_automation_undo_entry(AutomationUndoUiEntry {
        group_id,
        label,
        prev_audition_session: Some(prev_session.clone()),
        playhead_mode: UndoPlayheadMode::RestoreExactFrames,
    })?;

    let mix_out_frame = prev_session.deck_a_mix_out_frame;
    let mix_in_frame = prev_session.deck_b_mix_in_frame;
    let mix_out_trigger = TriggerWhen::AtDeckFrame {
        deck: DeckId::A,
        frame: mix_out_frame,
    };
    let has_outro_loop = compiled.outro_loop.is_some();

    // Base Deck A BPM entering the transition (used to scale relative `pitch_ratio` ramps).
    let start_bpm_a = compiled
        .bpm_glide
        .as_ref()
        .map_or(prev_session.recipe.target_bpm, |g| f64::from(g.from_bpm));
    let deck_a_base_ratio = (start_bpm_a / f64::from(ctx_a.bpm.max(1.0))).clamp(0.5, 2.0);

    state.with_audio_handle(|h| {
        if prev_session.automation_group_id != 0 {
            h.cancel_automation_group(Some(prev_session.automation_group_id), true)?;
        }

        h.begin_automation_group(group_id, true)?;

        // Beat-locked Deck B entry on Deck A's exact mix-out frame.
        h.schedule_action(
            group_id,
            ScheduledAction::SeekFrame {
                deck: DeckId::B,
                frame: mix_in_frame,
            },
            mix_out_trigger,
        )?;
        h.schedule_action(
            group_id,
            ScheduledAction::SetKeyLock {
                deck: DeckId::B,
                enabled: prev_session.recipe.key_lock_b,
            },
            mix_out_trigger,
        )?;
        h.schedule_action(
            group_id,
            ScheduledAction::Play { deck: DeckId::B },
            mix_out_trigger,
        )?;
        h.schedule_action(
            group_id,
            ScheduledAction::SyncPhaseAndBpm {
                follower: DeckId::B,
                leader: DeckId::A,
                align_downbeat: true,
                lock_sync: true,
            },
            mix_out_trigger,
        )?;

        // Optional outgoing Outro Loop engage & exit.
        if let Some(loop_spec) = &compiled.outro_loop {
            let loop_in_frame = ctx_a.beat_to_frame(loop_spec.outgoing_start_beat);
            let loop_out_frame = ctx_a
                .beat_to_frame(
                    loop_spec
                        .outgoing_start_beat
                        .saturating_add(u32::from(loop_spec.length_beats)),
                )
                .max(loop_in_frame.saturating_add(1));
            let fraction = LoopFraction::new(loop_spec.length_beats, 1).ok();
            h.schedule_action(
                group_id,
                ScheduledAction::EngageLoopRegion {
                    deck: DeckId::A,
                    in_frame: loop_in_frame,
                    out_frame: loop_out_frame,
                    fraction,
                },
                TriggerWhen::AtDeckFrame {
                    deck: DeckId::A,
                    frame: loop_in_frame,
                },
            )?;

            let exit_beat_b = compiled
                .incoming_start_beat
                .saturating_add(loop_spec.exit_at_rel_beat);
            let exit_frame_b = ctx_b.beat_to_frame(exit_beat_b);
            h.schedule_action(
                group_id,
                ScheduledAction::ExitLoop { deck: DeckId::A },
                TriggerWhen::AtDeckFrame {
                    deck: DeckId::B,
                    frame: exit_frame_b,
                },
            )?;
        }

        // Schedule all compiled parameter ramps.
        for ramp in &compiled.effective_ramps {
            // Deck B tracks Deck A's BPM glide automatically via `SyncPhaseAndBpm` micro-PLL.
            if ramp.param == DeckAutomationParam::PitchRatio
                && ramp.deck == TransitionDeck::Incoming
            {
                continue;
            }

            let target_deck = match ramp.deck {
                TransitionDeck::Outgoing => DeckId::A,
                TransitionDeck::Incoming => DeckId::B,
            };
            let param = AutomatableParam::from_deck_param(target_deck, ramp.param);

            let when = if ramp.start_rel_beat == 0 {
                mix_out_trigger
            } else if has_outro_loop || ramp.deck == TransitionDeck::Incoming {
                let target_beat_b = compiled
                    .incoming_start_beat
                    .saturating_add(ramp.start_rel_beat);
                TriggerWhen::AtDeckFrame {
                    deck: DeckId::B,
                    frame: ctx_b.beat_to_frame(target_beat_b),
                }
            } else {
                let target_beat_a = compiled
                    .outgoing_start_beat
                    .saturating_add(ramp.start_rel_beat);
                TriggerWhen::AtDeckFrame {
                    deck: DeckId::A,
                    frame: ctx_a.beat_to_frame(target_beat_a),
                }
            };

            let duration = if ramp.duration_beats == 0 {
                RampDuration::Instant
            } else {
                let clock_deck = if has_outro_loop || ramp.deck == TransitionDeck::Incoming {
                    DeckId::B
                } else {
                    DeckId::A
                };
                RampDuration::Beats {
                    clock_deck,
                    beats: f64::from(ramp.duration_beats),
                }
            };

            let (start_val, target_val) = if ramp.param == DeckAutomationParam::PitchRatio {
                #[allow(clippy::cast_possible_truncation)]
                let s = (f64::from(ramp.from_value) * deck_a_base_ratio).clamp(0.5, 2.0) as f32;
                #[allow(clippy::cast_possible_truncation)]
                let t = (f64::from(ramp.to_value) * deck_a_base_ratio).clamp(0.5, 2.0) as f32;
                (s, t)
            } else {
                (ramp.from_value, ramp.to_value)
            };

            h.schedule_ramp(
                group_id,
                param,
                Some(start_val),
                target_val,
                when,
                duration,
                ramp.curve,
            )?;
        }

        h.play(DeckId::A)?;
        Ok(())
    })?;

    let (curves_a, curves_b) = compiled_to_curve_segments(
        &compiled,
        &ctx_a,
        &ctx_b,
        group_id,
        CurveVisualStateDto::Active,
    );

    let mut updated = prev_session;
    updated.automation_group_id = group_id;
    updated.status = AuditionStatusDto::Playing;
    updated.curves_a = curves_a;
    updated.curves_b = curves_b;

    let dto = updated.to_dto();
    state.set_audition_session(Some(updated))?;

    tracing::info!(
        session_id = %dto.session_id,
        automation_group_id = group_id,
        ramps = compiled.effective_ramps.len(),
        mix_out_frame,
        mix_in_frame,
        "started audition blend playback"
    );

    Ok(dto)
}

/// Cancels any active audition automation, resets initial staging mixer state, seeks Deck A/B
/// back to `pre_roll_bars` before `mix_out_bar_a`, re-arms, and starts playback immediately.
///
/// # Errors
/// Returns [`BackendError`] if no audition blend session is active or audio commands fail.
pub fn rewind_audition_blend_service(
    state: &AppState,
    pre_roll_bars: Option<u16>,
) -> Result<AuditionSessionDto> {
    rewind_audition_blend_with_handles(&state.core_handles(), pre_roll_bars, true)
}

pub(crate) fn rewind_audition_blend_with_handles(
    state: &DesktopCoreHandles,
    pre_roll_bars: Option<u16>,
    rearm_automation: bool,
) -> Result<AuditionSessionDto> {
    let session = state.get_audition_session()?.ok_or_else(|| {
        BackendError::InvalidArgument("no active audition blend to rewind".to_owned())
    })?;

    let effective_pre_roll = pre_roll_bars
        .unwrap_or(session.pre_roll_bars)
        .min(MAX_PRE_ROLL_BARS);

    let staged = stage_audition_blend_with_handles(
        state,
        &StageAuditionRequestDto {
            track_a_id: session.track_a_id,
            track_b_id: session.track_b_id,
            recipe: session.recipe,
            pre_roll_bars: effective_pre_roll,
            style_profile_id: Some(session.style_profile_id),
        },
    )?;

    let result = if rearm_automation {
        play_audition_blend_with_handles(state)?
    } else {
        state.with_audio_handle(|h| {
            h.play(DeckId::A)?;
            Ok(())
        })?;
        staged.clone()
    };

    tracing::info!(
        session_id = %staged.session_id,
        pre_roll_bars = effective_pre_roll,
        rearm_automation,
        automation_group_id = result.automation_group_id,
        "rewound and replayed audition blend"
    );
    Ok(result)
}

/// Re-lints (`<5 ms`), recompiles curves, and re-stages the active Audition Blend with `recipe`
/// without disturbing pre-audition Bookmark slot `0`. If the audition was actively playing,
/// immediately re-arms and resumes playback from pre-roll.
///
/// # Errors
/// Returns [`BackendError`] if no audition session is active or `recipe` is invalid.
pub fn update_audition_recipe_service(
    state: &AppState,
    recipe: &TransitionRecipeDto,
) -> Result<AuditionSessionDto> {
    update_audition_recipe_with_handles(&state.core_handles(), recipe)
}

pub(crate) fn update_audition_recipe_with_handles(
    state: &DesktopCoreHandles,
    recipe: &TransitionRecipeDto,
) -> Result<AuditionSessionDto> {
    let session = state.get_audition_session()?.ok_or_else(|| {
        BackendError::InvalidArgument("no active audition blend to update".to_owned())
    })?;

    let was_playing = session.status == AuditionStatusDto::Playing;
    let staged = stage_audition_blend_with_handles(
        state,
        &StageAuditionRequestDto {
            track_a_id: session.track_a_id,
            track_b_id: session.track_b_id,
            recipe: recipe.clone(),
            pre_roll_bars: session.pre_roll_bars,
            style_profile_id: Some(session.style_profile_id),
        },
    )?;

    let result = if was_playing {
        play_audition_blend_with_handles(state)?
    } else {
        staged
    };

    tracing::info!(
        session_id = %result.session_id,
        archetype = ?recipe.archetype,
        was_playing,
        lint_count = result.diagnostics.len(),
        "updated audition recipe"
    );
    Ok(result)
}

/// Exits the Audition Blend sandbox, cancelling active automation (while preserving any monitor
/// ducking). When `restore_decks` is `true`, restores pre-audition `Arc<DeckTrackData>` without
/// audio re-decoding and emits `RestoreNamedBookmark { slot: 0 }`.
///
/// # Errors
/// Returns [`BackendError`] if restoring decks or sending audio commands fails.
pub fn exit_audition_blend_service(state: &AppState, restore_decks: bool) -> Result<()> {
    let core = state.core_handles();
    let Some(session) = core.take_audition_session()? else {
        return Ok(());
    };

    core.with_audio_handle(|h| {
        h.cancel_automation_group(None, true)?;
        Ok(())
    })?;

    if restore_decks {
        restore_deck_entry(&core, DeckId::A, session.pre_audition_decks.deck_a)?;
        restore_deck_entry(&core, DeckId::B, session.pre_audition_decks.deck_b)?;
        core.with_audio_handle(|h| {
            h.restore_named_bookmark(0, true, UndoPlayheadMode::RestoreExactFrames)?;
            Ok(())
        })?;
    }

    tracing::info!(
        session_id = %session.session_id,
        restore_decks,
        "exited audition blend"
    );
    Ok(())
}

/// Generates a non-destructive hardware cue bake diff enforcing target CDJ/rekordbox slot caps
/// (`1 Active Loop / 10 Memory / 8 Hot A–H` on CDJs; `16 Hot A–P` on Rekordbox Desktop).
///
/// # Errors
/// Returns [`BackendError`] if no audition session is active (for `AuditionCurrent`), tracks are
/// missing, or recipe compilation fails.
pub fn preview_bake_cues_service(
    state: &AppState,
    req: &BakeCuesRequestDto,
) -> Result<BakeCuesPreviewDto> {
    let (dto, _) = preview_bake_cues_detailed_with_handles(&state.core_handles(), req)?;
    Ok(dto)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn preview_bake_cues_detailed_with_handles(
    state: &DesktopCoreHandles,
    req: &BakeCuesRequestDto,
) -> Result<(BakeCuesPreviewDto, BakePreviewReport)> {
    let (outgoing_track_id, incoming_track_id, recipe_dto) = match &req.target {
        BakeCuesTargetDto::AuditionCurrent => {
            let session = state.get_audition_session()?.ok_or_else(|| {
                BackendError::InvalidArgument(
                    "no active audition blend; stage a blend or pass transition_pair".to_owned(),
                )
            })?;
            (session.track_a_id, session.track_b_id, session.recipe)
        }
        BakeCuesTargetDto::TransitionPair {
            track_a_id,
            track_b_id,
            recipe,
        } => (*track_a_id, *track_b_id, recipe.clone()),
    };

    let ctx_a = load_track_plan_context(state, outgoing_track_id, Some(DeckId::A))?;
    let ctx_b = load_track_plan_context(state, incoming_track_id, Some(DeckId::B))?;

    let planner_recipe = recipe_dto_to_planner(&recipe_dto, ctx_a.bpm)?;
    let compiled = compile_transition_recipe(&planner_recipe)?;

    let (outgoing_cues, incoming_cues) = propose_transition_cues(
        &compiled,
        CueTimingContext {
            bpm: ctx_a.bpm,
            beat_grid: ctx_a.detail.beat_grid.as_ref(),
        },
        CueTimingContext {
            bpm: ctx_b.bpm,
            beat_grid: ctx_b.detail.beat_grid.as_ref(),
        },
    );

    let profile: HardwareTargetProfile = req.hardware_profile.into();

    let existing_a: Vec<Cue> = ctx_a.detail.cues.iter().map(|c| c.cue.clone()).collect();
    let existing_b: Vec<Cue> = ctx_b.detail.cues.iter().map(|c| c.cue.clone()).collect();

    let (report, track_meta_list): (_, Vec<(i64, &TrackDetail)>) =
        if outgoing_track_id == incoming_track_id {
            let mut combined = outgoing_cues;
            combined.extend(incoming_cues);
            let inputs = [TrackBakeInput {
                track_id: ctx_a.detail.track.metadata.id,
                existing_cues: &existing_a,
                proposed_cues: &combined,
            }];
            (
                planner_preview_bake_cues(&inputs, profile),
                vec![(outgoing_track_id, &ctx_a.detail)],
            )
        } else {
            let inputs = [
                TrackBakeInput {
                    track_id: ctx_a.detail.track.metadata.id,
                    existing_cues: &existing_a,
                    proposed_cues: &outgoing_cues,
                },
                TrackBakeInput {
                    track_id: ctx_b.detail.track.metadata.id,
                    existing_cues: &existing_b,
                    proposed_cues: &incoming_cues,
                },
            ];
            (
                planner_preview_bake_cues(&inputs, profile),
                vec![
                    (outgoing_track_id, &ctx_a.detail),
                    (incoming_track_id, &ctx_b.detail),
                ],
            )
        };

    let preview_id = Uuid::new_v4().to_string();
    let report_for_return = report.clone();
    let mut dto_tracks = Vec::with_capacity(report.tracks.len());
    let mut cached_tracks = Vec::with_capacity(report.tracks.len());
    let mut total_over_cap = 0_u32;

    for (track_preview, (tid, detail)) in report.tracks.into_iter().zip(track_meta_list) {
        let existing_active_loop = detail
            .cues
            .iter()
            .find(|c| c.cue.is_active_loop)
            .cloned()
            .map(CueRecordDto::from);

        let mut items = Vec::with_capacity(track_preview.items.len());
        for item in &track_preview.items {
            if matches!(
                item.status,
                BakeItemStatus::SlotCapExceeded { .. } | BakeItemStatus::CdjPadOutOfRange { .. }
            ) {
                total_over_cap = total_over_cap.saturating_add(1);
            }
            let existing_cue = find_matching_existing_cue(&detail.cues, &item.status);
            items.push(ProposedCueBakeItemDto {
                item_id: item.proposed.id.to_string(),
                kind: item.proposed.kind.into(),
                beat_index: item.proposed.beat_index,
                cue: proposed_cue_to_input_dto(&item.proposed),
                status: item.status.clone().into(),
                existing_cue,
                allowed_resolutions: item
                    .allowed_resolutions
                    .iter()
                    .copied()
                    .map(BakeResolutionDto::from)
                    .collect(),
                default_resolution: item.default_resolution.into(),
                suggested_free_hot_slot: item.suggested_free_hot_slot,
            });
        }

        dto_tracks.push(TrackCueBakePlanDto {
            track_id: tid,
            track_uuid: detail.track.metadata.id.to_string(),
            title: detail.track.metadata.title.clone(),
            artist: detail.track.metadata.artist.clone(),
            hot_used: usize_to_u32(track_preview.existing_hot_cues),
            hot_cap: u32::from(profile.max_hot_cues()),
            memory_used: usize_to_u32(track_preview.existing_memory_cues),
            memory_cap: usize_to_u32(profile.max_memory_cues()),
            active_loop_used: usize_to_u32(track_preview.existing_active_loops),
            active_loop_cap: usize_to_u32(profile.max_active_loops()),
            existing_active_loop,
            has_conflicts: track_preview.has_conflicts,
            items,
        });

        cached_tracks.push((tid, track_preview));
    }

    state.store_bake_preview(PendingBakePreview {
        preview_id: preview_id.clone(),
        hardware_profile: profile,
        tracks: cached_tracks,
    })?;

    let preview_dto = BakeCuesPreviewDto {
        preview_id,
        hardware_profile: profile.into(),
        tracks: dto_tracks,
        total_adding: usize_to_u32(report.total_ready),
        total_conflicts: usize_to_u32(report.total_conflicts),
        total_over_cap,
    };

    tracing::info!(
        preview_id = %preview_dto.preview_id,
        profile = %profile,
        tracks = preview_dto.tracks.len(),
        total_adding = preview_dto.total_adding,
        total_conflicts = preview_dto.total_conflicts,
        total_over_cap = preview_dto.total_over_cap,
        "generated CDJ cue bake preview"
    );

    Ok((preview_dto, report_for_return))
}

/// Applies user-approved cue resolutions from `preview_bake_cues`, writing resulting cues
/// transactionally to global `opendj.db` `cues` rows and hot-swapping any loaded decks.
///
/// # Errors
/// Returns [`BackendError`] if `preview_id` is unknown/expired, any resolution violates hardware
/// slot caps or cue invariants, or DB/deck synchronization fails.
pub fn confirm_bake_cues_service(
    state: &AppState,
    req: &ConfirmBakeCuesRequestDto,
) -> Result<BakeCuesResultDto> {
    confirm_bake_cues_with_handles(&state.core_handles(), req)
}

pub(crate) fn confirm_bake_cues_with_handles(
    state: &DesktopCoreHandles,
    req: &ConfirmBakeCuesRequestDto,
) -> Result<BakeCuesResultDto> {
    let pending = state.get_bake_preview(&req.preview_id)?.ok_or_else(|| {
        BackendError::NotFound(format!(
            "bake preview '{}' not found or already committed",
            req.preview_id
        ))
    })?;

    let mut per_track_decisions: HashMap<i64, Vec<(Uuid, BakeResolution)>> =
        HashMap::with_capacity(req.resolutions.len());
    for track_res in &req.resolutions {
        let mut parsed = Vec::with_capacity(track_res.item_decisions.len());
        for dec in &track_res.item_decisions {
            let uuid = Uuid::parse_str(dec.item_id.trim()).map_err(|err| {
                BackendError::InvalidArgument(format!(
                    "invalid bake item_id '{}': {err}",
                    dec.item_id
                ))
            })?;
            parsed.push((uuid, dec.resolution.into()));
        }
        per_track_decisions.insert(track_res.track_id, parsed);
    }

    // Validate & resolve ALL tracks before mutating SQLite so partial failures leave DB clean.
    let mut resolved_plans = Vec::with_capacity(pending.tracks.len());
    for (track_id, track_preview) in &pending.tracks {
        let existing_records = state.db().get_track_cues(*track_id)?;
        let existing_cues: Vec<Cue> = existing_records.into_iter().map(|r| r.cue).collect();
        let decisions = per_track_decisions
            .get(track_id)
            .map_or(&[][..], Vec::as_slice);
        let plan = resolve_bake_operations(&existing_cues, track_preview, decisions)?;
        resolved_plans.push((*track_id, plan));
    }

    let mut cues_written = 0_u32;
    let mut cues_replaced = 0_u32;
    let mut cues_relocated = 0_u32;
    let mut cues_downgraded = 0_u32;
    let mut cues_skipped = 0_u32;
    let mut updated_track_ids = Vec::new();

    for (track_id, plan) in resolved_plans {
        let touched =
            plan.applied_count + plan.replaced_count + plan.relocated_count + plan.downgraded_count;
        if touched > 0 {
            let _ = state
                .db()
                .replace_track_cues(track_id, plan.resulting_cues)?;
            let _ = state.sync_loaded_decks_for_track(track_id)?;
            updated_track_ids.push(track_id);
        }

        cues_written = cues_written.saturating_add(usize_to_u32(touched));
        cues_replaced = cues_replaced.saturating_add(usize_to_u32(plan.replaced_count));
        cues_relocated = cues_relocated.saturating_add(usize_to_u32(plan.relocated_count));
        cues_downgraded = cues_downgraded.saturating_add(usize_to_u32(plan.downgraded_count));
        cues_skipped = cues_skipped.saturating_add(usize_to_u32(plan.skipped_count));
    }

    state.remove_bake_preview(&req.preview_id);

    tracing::info!(
        preview_id = %req.preview_id,
        profile = %pending.hardware_profile,
        cues_written,
        cues_replaced,
        cues_relocated,
        cues_downgraded,
        cues_skipped,
        ?updated_track_ids,
        "confirmed and persisted baked CDJ cues"
    );

    Ok(BakeCuesResultDto {
        cues_written,
        cues_replaced,
        cues_relocated,
        cues_downgraded,
        cues_skipped,
        updated_track_ids,
    })
}

/// Immediately cancels active and armed automation matching `group_id` (or all DJ groups when
/// `None`), ALWAYS setting `preserve_monitor_duck = true` so `VOICE_DUCK_GROUP_ID` is exempt.
///
/// Returns the approximate number of cancelled ramps/actions.
///
/// # Errors
/// Returns [`BackendError`] if sending the RT cancel command fails.
pub fn abort_automation_service(state: &AppState, group_id: Option<u32>) -> Result<u32> {
    abort_automation_with_handles(&state.core_handles(), group_id)
}

pub(crate) fn abort_automation_with_handles(
    state: &DesktopCoreHandles,
    group_id: Option<u32>,
) -> Result<u32> {
    let snap = state.telemetry_reader().snapshot();
    let active_group = snap.active_automation_group;
    let active_items = u32::from(snap.active_ramp_count) + u32::from(snap.pending_action_count);

    state.with_audio_handle(|h| {
        h.cancel_automation_group(group_id, true)?;
        Ok(())
    })?;

    let mut aborted_group = group_id.unwrap_or(active_group);

    if let Some(mut session) = state.get_audition_session()?
        && session.status == AuditionStatusDto::Playing
        && (group_id.is_none() || group_id == Some(session.automation_group_id))
    {
        if aborted_group == 0 {
            aborted_group = session.automation_group_id;
        }
        session.status = AuditionStatusDto::Aborted;
        for seg in session
            .curves_a
            .iter_mut()
            .chain(session.curves_b.iter_mut())
        {
            if matches!(
                seg.visual_state,
                CurveVisualStateDto::Active | CurveVisualStateDto::GhostPending
            ) {
                seg.visual_state = CurveVisualStateDto::Aborted;
            }
        }
        state.set_audition_session(Some(session))?;
    }

    if aborted_group != 0 {
        state.push_audition_event(AuditionStateEvent::AutomationAborted {
            automation_group_id: aborted_group,
        });
    }

    let cancelled_count = if let Some(target) = group_id {
        if target == active_group && active_items > 0 {
            active_items
        } else {
            u32::from(target == aborted_group && target != 0)
        }
    } else if active_items > 0 {
        active_items
    } else {
        u32::from(aborted_group != 0)
    };

    tracing::info!(
        ?group_id,
        aborted_group,
        cancelled_count,
        "aborted active automation"
    );

    Ok(cancelled_count)
}

/// Pops the top UI undo metadata entry from `AppState.automation_undo_stack`, restores previous
/// `AppState.audition` state, and sends `UndoLastAutomationGroup` to `opendj-audio`'s 32-slot RT
/// undo ring (single source of truth).
///
/// # Errors
/// Returns [`BackendError`] if sending the RT undo command or accessing state mutexes fails.
pub fn undo_last_automation_service(state: &AppState) -> Result<UndoAutomationResultDto> {
    undo_last_automation_with_handles(&state.core_handles(), None)
}

pub(crate) fn undo_last_automation_with_handles(
    state: &DesktopCoreHandles,
    playhead_mode_override: Option<UndoPlayheadMode>,
) -> Result<UndoAutomationResultDto> {
    let (popped, remaining) = state.pop_automation_undo_entry()?;
    let remaining_depth = usize_to_u32(remaining);

    let Some(entry) = popped else {
        return Ok(UndoAutomationResultDto {
            undone: false,
            label: None,
            remaining_depth: 0,
        });
    };

    let playhead_mode = playhead_mode_override.unwrap_or(entry.playhead_mode);
    state.with_audio_handle(|h| {
        h.undo_last_automation_group(playhead_mode)?;
        Ok(())
    })?;

    if let Some(prev_session) = entry.prev_audition_session {
        state.set_audition_session(Some(prev_session))?;
    }

    state.push_audition_event(AuditionStateEvent::AutomationUndone {
        remaining_depth,
        label: Some(entry.label.clone()),
    });

    tracing::info!(
        group_id = entry.group_id,
        label = %entry.label,
        remaining_depth,
        "undid last automation group"
    );

    Ok(UndoAutomationResultDto {
        undone: true,
        label: Some(entry.label),
        remaining_depth,
    })
}

// ============================================================================
// Tauri v2 IPC Commands (zero-drift tauri-specta)
// ============================================================================

/// Computes dual-mode Key Lock ON/OFF compatibility, default transition recipes, sample-accurate
/// automation curves, and `<5 ms` transition lint diagnostics for `(track_a_id, track_b_id)`.
///
/// # Errors
/// Returns an error string if tracks or style profile are missing or inputs are invalid.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn compute_transition_preview(
    state: State<'_, AppState>,
    req: TransitionPreviewRequestDto,
) -> std::result::Result<TransitionPreviewDto, String> {
    compute_transition_preview_service(&state, &req).map_err(String::from)
}

/// Stages an Audition Blend sandbox on Deck A and Deck B, bookmarking pre-audition state in RT
/// Bookmark slot `0` on first entry.
///
/// # Errors
/// Returns an error string if loading tracks or staging audio commands fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn stage_audition_blend(
    state: State<'_, AppState>,
    req: StageAuditionRequestDto,
) -> std::result::Result<AuditionSessionDto, String> {
    stage_audition_blend_service(&state, &req).map_err(String::from)
}

/// Arms and plays the currently staged Audition Blend on the lock-free RT audio engine.
///
/// # Errors
/// Returns an error string if no blend is staged or command dispatch fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn play_audition_blend(
    state: State<'_, AppState>,
) -> std::result::Result<AuditionSessionDto, String> {
    play_audition_blend_service(&state).map_err(String::from)
}

/// Cancels active audition automation, resets staging state, seeks back to `pre_roll_bars`, and
/// replays the blend immediately.
///
/// # Errors
/// Returns an error string if no audition session is active or audio commands fail.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn rewind_audition_blend(
    state: State<'_, AppState>,
    pre_roll_bars: Option<u16>,
) -> std::result::Result<AuditionSessionDto, String> {
    rewind_audition_blend_service(&state, pre_roll_bars).map_err(String::from)
}

/// Re-lints (`<5 ms`), recompiles curves, and re-stages the active Audition Blend with a new
/// `recipe` without losing pre-audition Bookmark slot `0`.
///
/// # Errors
/// Returns an error string if no audition session is active or `recipe` is invalid.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn update_audition_recipe(
    state: State<'_, AppState>,
    recipe: TransitionRecipeDto,
) -> std::result::Result<AuditionSessionDto, String> {
    update_audition_recipe_service(&state, &recipe).map_err(String::from)
}

/// Exits the Audition Blend sandbox, optionally restoring pre-audition Deck A/B tracks (zero
/// re-decode) and RT Bookmark slot `0`.
///
/// # Errors
/// Returns an error string if audio command dispatch or deck restore fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn exit_audition_blend(
    state: State<'_, AppState>,
    restore_decks: bool,
) -> std::result::Result<(), String> {
    exit_audition_blend_service(&state, restore_decks).map_err(String::from)
}

/// Previews hardware cue baking (`1 Active Loop / 10 Memory / 8 Hot A–H` on CDJs) with explicit
/// conflict detection before modifying `opendj.db`.
///
/// # Errors
/// Returns an error string if target tracks or recipe are invalid.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn preview_bake_cues(
    state: State<'_, AppState>,
    req: BakeCuesRequestDto,
) -> std::result::Result<BakeCuesPreviewDto, String> {
    preview_bake_cues_service(&state, &req).map_err(String::from)
}

/// Commits approved hardware cue bake resolutions transactionally to `opendj.db` and hot-swaps
/// any live decks carrying updated tracks.
///
/// # Errors
/// Returns an error string if `preview_id` is invalid or any resolution violates hardware caps.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn confirm_bake_cues(
    state: State<'_, AppState>,
    req: ConfirmBakeCuesRequestDto,
) -> std::result::Result<BakeCuesResultDto, String> {
    confirm_bake_cues_service(&state, &req).map_err(String::from)
}

/// Immediately cancels active and armed automation (`Esc`) while preserving monitor ducking.
///
/// # Errors
/// Returns an error string if sending the RT cancel command fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn abort_automation(
    state: State<'_, AppState>,
    group_id: Option<u32>,
) -> std::result::Result<u32, String> {
    abort_automation_service(&state, group_id).map_err(String::from)
}

/// Undoes the most recent automation group (`Cmd+Z`) via `opendj-audio`'s 32-slot RT undo ring.
///
/// # Errors
/// Returns an error string if sending the RT undo command fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn undo_last_automation(
    state: State<'_, AppState>,
) -> std::result::Result<UndoAutomationResultDto, String> {
    undo_last_automation_service(&state).map_err(String::from)
}

// ============================================================================
// Internal Track Context, Recipe Conversion, Curve & Staging Helpers
// ============================================================================

struct TrackPlanContext {
    detail: TrackDetail,
    mir: TrackMirFeatures,
    phrases: Vec<TrackPhrase>,
    beat_features: Vec<BeatFeatureFrame>,
    vocal_presence: Option<VocalPresence>,
    bpm: f32,
    sample_rate_hz: u32,
    duration_frames: u64,
    total_beats: u32,
}

impl TrackPlanContext {
    fn recipe_ctx(&self) -> RecipeTrackContext<'_> {
        RecipeTrackContext::from_mir(
            self.bpm,
            self.detail.track.metadata.key,
            self.total_beats,
            &self.mir,
            &self.phrases,
        )
    }

    fn lint_ctx(&self) -> LintTrackContext<'_> {
        LintTrackContext {
            bpm: self.bpm,
            key: self.detail.track.metadata.key,
            tonal_strength_x1000: self.mir.tonal_strength_x1000,
            energy_overall: self.mir.energy_overall,
            functional_role: self.mir.functional_role,
            vocal_class: self.mir.vocal_class,
            intro_atonal: self.mir.intro_atonal,
            outro_atonal: self.mir.outro_atonal,
            total_beats: self.total_beats,
            beat_grid: self.detail.beat_grid.as_ref(),
            phrases: &self.phrases,
            beat_features: &self.beat_features,
            vocal_presence: self.vocal_presence.as_ref(),
        }
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn beat_to_us(&self, beat_index: u32) -> u64 {
        let bpm = f64::from(self.bpm.max(20.0));
        let step_us = 60_000_000.0 / bpm;
        if let Some(grid) = &self.detail.beat_grid
            && !grid.entries.is_empty()
        {
            let idx = beat_index as usize;
            if let Some(entry) = grid.entries.get(idx) {
                return entry.timestamp_us();
            }
            if let Some(last) = grid.entries.last() {
                let extra = idx.saturating_sub(grid.entries.len().saturating_sub(1));
                let last_bpm = if last.bpm_x100 > 0 {
                    f64::from(last.bpm_x100) / 100.0
                } else {
                    bpm
                };
                let extra_us = ((extra as f64) * (60_000_000.0 / last_bpm)).round() as u64;
                return last.timestamp_us().saturating_add(extra_us);
            }
        }
        ((f64::from(beat_index) * step_us).round()).max(0.0) as u64
    }

    fn beat_to_ms(&self, beat_index: u32) -> u32 {
        u32::try_from(self.beat_to_us(beat_index) / 1_000).unwrap_or(u32::MAX)
    }

    fn beat_to_frame(&self, beat_index: u32) -> u64 {
        let us = self.beat_to_us(beat_index);
        let raw = u128::from(us)
            .saturating_mul(u128::from(self.sample_rate_hz))
            .saturating_add(500_000)
            / 1_000_000;
        let frame = u64::try_from(raw).unwrap_or(u64::MAX);
        if self.duration_frames > 0 {
            frame.min(self.duration_frames.saturating_sub(1))
        } else {
            frame
        }
    }
}

fn load_track_plan_context(
    state: &DesktopCoreHandles,
    track_id: i64,
    prefer_deck: Option<DeckId>,
) -> Result<TrackPlanContext> {
    let detail = state
        .db()
        .get_track_detail(track_id)?
        .ok_or_else(|| BackendError::NotFound(format!("track {track_id} not found")))?;

    let (mir, phrases) = match state.db().get_track_mir_and_phrases(track_id)? {
        Some(bundle) => (bundle.mir, bundle.phrases),
        None => (TrackMirFeatures::default(), Vec::new()),
    };

    let beat_features = mir
        .beat_features_blob
        .as_deref()
        .and_then(|blob| unpack_beat_features(blob).ok())
        .unwrap_or_default();

    let anlz_dir = state.resolve_track_anlz_dir(&detail.track);
    let vocal_presence = read_local_pvdi(&anlz_dir);

    #[allow(clippy::cast_possible_truncation)]
    let bpm = detail
        .track
        .metadata
        .bpm()
        .or_else(|| {
            detail
                .beat_grid
                .as_ref()
                .and_then(BeatGrid::average_bpm_x100)
                .map(|v| f64::from(v) / 100.0)
        })
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(128.0) as f32;

    let loaded_match = prefer_deck
        .and_then(|d| state.get_loaded_deck(d).ok().flatten())
        .filter(|entry| entry.db_track_id == track_id);

    let sample_rate_hz = loaded_match
        .as_ref()
        .map(|d| d.track_data.sample_rate_hz())
        .filter(|&sr| sr > 0)
        .unwrap_or_else(|| detail.track.metadata.sample_rate_hz.max(44_100));

    let duration_frames = loaded_match
        .as_ref()
        .map(|d| d.track_data.duration_frames())
        .filter(|&f| f > 0)
        .unwrap_or_else(|| {
            u64::from(detail.track.metadata.duration_ms).saturating_mul(u64::from(sample_rate_hz))
                / 1_000
        });

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let total_beats = detail
        .beat_grid
        .as_ref()
        .filter(|g| !g.entries.is_empty())
        .map_or_else(
            || {
                let secs = f64::from(detail.track.metadata.duration_ms.max(1_000)) / 1_000.0;
                ((secs * f64::from(bpm)) / 60.0).round().max(1.0) as u32
            },
            |g| usize_to_u32(g.entries.len()),
        );

    Ok(TrackPlanContext {
        detail,
        mir,
        phrases,
        beat_features,
        vocal_presence,
        bpm,
        sample_rate_hz,
        duration_frames,
        total_beats,
    })
}

pub(crate) fn resolve_style_profile(id: Option<&str>) -> Result<StyleProfile> {
    let key = id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_STYLE_PROFILE_ID);
    StyleProfile::builtin_by_id(key)
        .ok_or_else(|| BackendError::InvalidArgument(format!("unknown style_profile_id '{key}'")))
}

fn validate_target_bpm(bpm: f64) -> Result<()> {
    if !bpm.is_finite() || !(20.0..=300.0).contains(&bpm) {
        return Err(BackendError::InvalidArgument(format!(
            "target_bpm {bpm} out of valid range (20.0..=300.0)"
        )));
    }
    Ok(())
}

fn evaluate_pair_dual_mode(
    ctx_a: &TrackPlanContext,
    ctx_b: &TrackPlanContext,
    target_bpm: f32,
    style: &StyleProfile,
) -> DualModeEval {
    let from_view = ctx_a.recipe_ctx().compat;
    let to_view = ctx_b.recipe_ctx().compat;
    let target_energy = energy_100_to_1_10(to_view.energy_overall);
    evaluate_dual_mode(
        &from_view,
        ctx_a.bpm,
        ctx_a.detail.track.metadata.key,
        &to_view,
        target_bpm,
        target_energy,
        &style.compatibility,
        &style.genre.allowed_modes,
    )
}

fn compile_and_lint_recipe(
    ctx_a: &TrackPlanContext,
    ctx_b: &TrackPlanContext,
    recipe_dto: &TransitionRecipeDto,
    style: &StyleProfile,
) -> Result<(
    CompiledTransition,
    ModeCompatDto,
    ModeCompatDto,
    Vec<TransitionLintDto>,
)> {
    validate_target_bpm(recipe_dto.target_bpm)?;
    #[allow(clippy::cast_possible_truncation)]
    let target_bpm_f32 = recipe_dto.target_bpm as f32;
    let planner_recipe = recipe_dto_to_planner(recipe_dto, ctx_a.bpm)?;
    let compiled = compile_transition_recipe(&planner_recipe)?;

    let dual = evaluate_pair_dual_mode(ctx_a, ctx_b, target_bpm_f32, style);
    let compat_on = mode_eval_to_dto(&dual.key_lock_on, f64::from(ctx_a.bpm), style);
    let compat_off = dual.key_lock_off.as_ref().map_or_else(
        || synthesize_disabled_kl_off_dto(ctx_a, ctx_b, recipe_dto.target_bpm, style),
        |ev| mode_eval_to_dto(ev, f64::from(ctx_a.bpm), style),
    );

    let (to_pitch_mode, to_eff_key) = if recipe_dto.key_lock_b {
        (PitchMode::KeyLockOn, ctx_b.detail.track.metadata.key)
    } else {
        let ratio = recipe_dto.target_bpm / f64::from(ctx_b.bpm.max(1.0));
        let (semitone_shift, detune_cents) = repitch_semitone_and_cents(ratio);
        let eff_key = ctx_b
            .detail
            .track
            .metadata
            .key
            .map(|k| shift_key_semitones(k, semitone_shift));
        (
            PitchMode::KeyLockOff {
                semitone_shift,
                detune_cents,
            },
            eff_key,
        )
    };

    let from_lint = ctx_a.lint_ctx();
    let to_lint = ctx_b.lint_ctx();
    let lint_input = TransitionLintInput {
        transition: &compiled,
        from: &from_lint,
        to: &to_lint,
        from_eff_bpm: ctx_a.bpm,
        from_eff_key: ctx_a.detail.track.metadata.key,
        to_target_bpm: target_bpm_f32,
        to_pitch_mode,
        to_eff_key,
        is_act_boundary: false,
    };

    let raw_diags = lint_transition(&lint_input, style);
    let diagnostics = raw_diags
        .into_iter()
        .map(|d| lint_diag_to_dto(d, &planner_recipe, recipe_dto))
        .collect();

    Ok((compiled, compat_on, compat_off, diagnostics))
}

pub(crate) fn mode_eval_to_dto(
    eval: &ModeEval,
    track_a_bpm: f64,
    style: &StyleProfile,
) -> ModeCompatDto {
    let (key_lock_enabled, semitone_shift, detune_cents, in_dead_zone) = match eval.pitch_mode {
        PitchMode::KeyLockOn => (true, 0_i8, 0.0_f32, false),
        PitchMode::KeyLockOff {
            semitone_shift,
            detune_cents,
        } => (
            false,
            semitone_shift,
            detune_cents,
            detune_cents.abs() > style.compatibility.tempo_policy.max_cents_off_semitone,
        ),
    };
    let effective_key_camelot = eval
        .effective_key
        .map(|k| k.format(KeyNotation::Camelot).to_owned());
    let effective_key_classic = eval
        .effective_key
        .map(|k| k.format(KeyNotation::Classic).to_owned());
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let score_0_100 = (eval.total_score.clamp(0.0, 1.0) * 100.0).round() as u8;
    let key_str = effective_key_camelot.as_deref().unwrap_or("—");
    let summary_badge = if key_lock_enabled {
        format!("{:.1} BPM · KL ON → {key_str}", eval.target_bpm)
    } else if in_dead_zone {
        format!(
            "{:.1} BPM · KL OFF DEAD ZONE ({:+.0}¢)",
            eval.target_bpm, detune_cents
        )
    } else {
        format!(
            "{:.1} BPM · KL OFF → {key_str} ({:+.0}¢)",
            eval.target_bpm, detune_cents
        )
    };

    ModeCompatDto {
        key_lock_enabled,
        feasible: eval.feasible,
        transition_mode: eval.transition_mode.into(),
        track_a_effective_bpm: track_a_bpm,
        track_b_effective_bpm: f64::from(eval.target_bpm),
        track_b_pitch_percent: eval.tempo_delta_pct,
        semitone_shift,
        detune_cents,
        in_dead_zone,
        effective_key_camelot,
        effective_key_classic,
        harmonic_relation: eval.harmonic_relation.into(),
        score_0_100,
        summary_badge,
    }
}

fn synthesize_disabled_kl_off_dto(
    ctx_a: &TrackPlanContext,
    ctx_b: &TrackPlanContext,
    target_bpm: f64,
    style: &StyleProfile,
) -> ModeCompatDto {
    let ratio = target_bpm / f64::from(ctx_b.bpm.max(1.0));
    let (semitone_shift, detune_cents) = repitch_semitone_and_cents(ratio);
    let in_dead_zone = detune_cents.abs() > style.compatibility.tempo_policy.max_cents_off_semitone;
    let eff_key = ctx_b
        .detail
        .track
        .metadata
        .key
        .map(|k| shift_key_semitones(k, semitone_shift));
    #[allow(clippy::cast_possible_truncation)]
    let pitch_pct = ((ratio - 1.0) * 100.0) as f32;
    let camelot = eff_key.map(|k| k.format(KeyNotation::Camelot).to_owned());
    let classic = eff_key.map(|k| k.format(KeyNotation::Classic).to_owned());
    ModeCompatDto {
        key_lock_enabled: false,
        feasible: false,
        transition_mode: crate::dto::TransitionModeDto::BeatmatchedBlend,
        track_a_effective_bpm: f64::from(ctx_a.bpm),
        track_b_effective_bpm: target_bpm,
        track_b_pitch_percent: pitch_pct,
        semitone_shift,
        detune_cents,
        in_dead_zone,
        effective_key_camelot: camelot,
        effective_key_classic: classic,
        harmonic_relation: crate::dto::HarmonicRelationDto::Unknown,
        score_0_100: 0,
        summary_badge: format!("{target_bpm:.1} BPM · KL OFF disabled"),
    }
}

#[allow(clippy::too_many_lines)]
fn recipe_dto_to_planner(dto: &TransitionRecipeDto, track_a_bpm: f32) -> Result<TransitionRecipe> {
    if dto.blend_bars == 0 {
        return Err(BackendError::InvalidArgument(
            "blend_bars must be >= 1".to_owned(),
        ));
    }
    let overlap_beats = u32::from(dto.blend_bars) * 4;
    let outgoing_start_beat = dto.mix_out_bar_a.saturating_mul(4);

    let outro_loop = dto
        .outro_loop_a_bars
        .filter(|&bars| bars > 0)
        .map(|bars| OutroLoopSpec {
            outgoing_start_beat,
            length_beats: bars.saturating_mul(4),
            exit_at_rel_beat: overlap_beats,
            bake_as_active_loop: true,
        });

    let bpm_glide =
        if dto.bpm_glide_bars > 0 && (dto.target_bpm - f64::from(track_a_bpm)).abs() > 0.05 {
            #[allow(clippy::cast_possible_truncation)]
            let to_bpm = dto.target_bpm as f32;
            Some(BpmGlideSpec {
                start_rel_beat: 0,
                duration_beats: dto.bpm_glide_bars.saturating_mul(4),
                from_bpm: track_a_bpm,
                to_bpm,
                curve: RampCurve::SCurve,
            })
        } else {
            None
        };

    let mut bar_overrides = Vec::with_capacity(dto.overrides.len());
    for ov in &dto.overrides {
        let id = Uuid::parse_str(ov.id.trim()).unwrap_or_else(|_| Uuid::new_v4());
        let deck = match ov.deck {
            DeckIdDto::A => TransitionDeck::Outgoing,
            DeckIdDto::B => TransitionDeck::Incoming,
        };
        bar_overrides.push(BarExactOverride {
            id,
            rel_beat: ov.start_rel_beat,
            ramp: TransitionRamp {
                deck,
                param: ov.param.into(),
                start_rel_beat: ov.start_rel_beat,
                duration_beats: ov.duration_beats,
                from_value: ov.from_value,
                to_value: ov.to_value,
                kill_start: ov.kill_start,
                kill_end: ov.kill_end,
                curve: ov.curve.into(),
            },
            source: ov.source.into(),
        });
    }

    let base_recipe = TransitionRecipe {
        archetype: dto.archetype.into(),
        mode: dto.transition_mode.into(),
        overlap_bars: dto.blend_bars,
        outgoing_start_bar: dto.mix_out_bar_a,
        incoming_start_bar: dto.mix_in_bar_b,
        swap_at_bar: dto.bass_swap_offset_bars,
        outro_loop,
        bpm_glide,
        bar_overrides,
    };

    // Inspect baseline compiled ramps so UI popover sliders (`eq_mid_scoop_b_db`,
    // `filter_sweep_a`, `filter_sweep_b`) layer cleanly only when customized from archetype defaults.
    let baseline_compiled = compile_transition_recipe(&base_recipe)?;
    let (base_mid_b, base_filt_a, base_filt_b) =
        extract_slider_summaries(&baseline_compiled.effective_ramps);
    let mut recipe = base_recipe;
    let pivot = baseline_compiled.swap_rel_beat;

    let has_override =
        |overrides: &[BarExactOverride], deck: TransitionDeck, param: DeckAutomationParam| {
            overrides
                .iter()
                .any(|ov| ov.ramp.deck == deck && ov.ramp.param == param)
        };

    if dto.eq_mid_scoop_b_db.is_finite()
        && (dto.eq_mid_scoop_b_db - base_mid_b).abs() > 0.25
        && !has_override(
            &recipe.bar_overrides,
            TransitionDeck::Incoming,
            DeckAutomationParam::EqMid,
        )
    {
        let scoop = dto.eq_mid_scoop_b_db.clamp(FULL_KILL_DB, 6.0);
        recipe.bar_overrides.push(BarExactOverride {
            id: Uuid::new_v4(),
            rel_beat: 0,
            ramp: TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::EqMid,
                start_rel_beat: 0,
                duration_beats: 0,
                from_value: scoop,
                to_value: scoop,
                kill_start: scoop <= FULL_KILL_DB,
                kill_end: scoop <= FULL_KILL_DB,
                curve: RampCurve::StepAtEnd,
            },
            source: OverrideSource::UserUi,
        });
        if pivot < overlap_beats {
            let restore_dur =
                u16::try_from(overlap_beats.saturating_sub(pivot).clamp(1, 4)).unwrap_or(2);
            recipe.bar_overrides.push(BarExactOverride {
                id: Uuid::new_v4(),
                rel_beat: pivot,
                ramp: TransitionRamp {
                    deck: TransitionDeck::Incoming,
                    param: DeckAutomationParam::EqMid,
                    start_rel_beat: pivot,
                    duration_beats: restore_dur,
                    from_value: scoop,
                    to_value: 0.0,
                    kill_start: scoop <= FULL_KILL_DB,
                    kill_end: false,
                    curve: RampCurve::Linear,
                },
                source: OverrideSource::UserUi,
            });
        }
    }

    if dto.filter_sweep_a.is_finite()
        && (dto.filter_sweep_a - base_filt_a).abs() > 0.02
        && !has_override(
            &recipe.bar_overrides,
            TransitionDeck::Outgoing,
            DeckAutomationParam::Filter,
        )
    {
        let target = dto.filter_sweep_a.clamp(-1.0, 1.0);
        let dur = u16::try_from(overlap_beats).unwrap_or(u16::MAX);
        recipe.bar_overrides.push(BarExactOverride {
            id: Uuid::new_v4(),
            rel_beat: 0,
            ramp: TransitionRamp {
                deck: TransitionDeck::Outgoing,
                param: DeckAutomationParam::Filter,
                start_rel_beat: 0,
                duration_beats: dur,
                from_value: 0.0,
                to_value: target,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EaseIn,
            },
            source: OverrideSource::UserUi,
        });
    }

    if dto.filter_sweep_b.is_finite()
        && (dto.filter_sweep_b - base_filt_b).abs() > 0.02
        && !has_override(
            &recipe.bar_overrides,
            TransitionDeck::Incoming,
            DeckAutomationParam::Filter,
        )
    {
        let start = dto.filter_sweep_b.clamp(-1.0, 1.0);
        let dur = u16::try_from(pivot.max(4).min(overlap_beats)).unwrap_or(4);
        recipe.bar_overrides.push(BarExactOverride {
            id: Uuid::new_v4(),
            rel_beat: 0,
            ramp: TransitionRamp {
                deck: TransitionDeck::Incoming,
                param: DeckAutomationParam::Filter,
                start_rel_beat: 0,
                duration_beats: dur,
                from_value: start,
                to_value: 0.0,
                kill_start: false,
                kill_end: false,
                curve: RampCurve::EaseOut,
            },
            source: OverrideSource::UserUi,
        });
    }

    Ok(recipe)
}

pub(crate) fn planner_recipe_to_dto(
    recipe: &TransitionRecipe,
    compiled: &CompiledTransition,
    key_lock_b: bool,
    target_bpm: f64,
    label: Option<String>,
    rationale: Option<String>,
) -> TransitionRecipeDto {
    let outro_loop_a_bars = compiled
        .outro_loop
        .as_ref()
        .map(|l| (l.length_beats / 4).max(1));
    let bpm_glide_bars = recipe
        .bpm_glide
        .as_ref()
        .map_or(0, |g| (g.duration_beats / 4).max(1));
    let (eq_mid_scoop_b_db, filter_sweep_a, filter_sweep_b) =
        extract_slider_summaries(&compiled.effective_ramps);

    let overrides = recipe
        .bar_overrides
        .iter()
        .map(|ov| BarExactParamOverrideDto {
            id: ov.id.to_string(),
            deck: match ov.ramp.deck {
                TransitionDeck::Outgoing => DeckIdDto::A,
                TransitionDeck::Incoming => DeckIdDto::B,
            },
            param: ov.ramp.param.into(),
            start_rel_beat: ov.ramp.start_rel_beat,
            duration_beats: ov.ramp.duration_beats,
            from_value: ov.ramp.from_value,
            to_value: ov.ramp.to_value,
            kill_start: ov.ramp.kill_start,
            kill_end: ov.ramp.kill_end,
            curve: ov.ramp.curve.into(),
            source: ov.source.into(),
        })
        .collect();

    TransitionRecipeDto {
        archetype: recipe.archetype.into(),
        transition_mode: recipe.mode.into(),
        mix_out_bar_a: recipe.outgoing_start_bar,
        mix_in_bar_b: recipe.incoming_start_bar,
        blend_bars: recipe.overlap_bars,
        bass_swap_offset_bars: recipe
            .swap_at_bar
            .or_else(|| u16::try_from(compiled.swap_rel_beat / 4).ok()),
        key_lock_b,
        target_bpm,
        bpm_glide_bars,
        outro_loop_a_bars,
        eq_mid_scoop_b_db,
        filter_sweep_a,
        filter_sweep_b,
        overrides,
        label,
        rationale,
    }
}

fn extract_slider_summaries(ramps: &[TransitionRamp]) -> (f32, f32, f32) {
    let mut eq_mid_scoop_b_db = 0.0_f32;
    let mut filter_sweep_a = 0.0_f32;
    let mut filter_sweep_b = 0.0_f32;

    for r in ramps {
        match (r.deck, r.param) {
            (TransitionDeck::Incoming, DeckAutomationParam::EqMid) => {
                let min_v = r.from_value.min(r.to_value);
                if min_v < eq_mid_scoop_b_db {
                    eq_mid_scoop_b_db = min_v;
                }
            }
            (TransitionDeck::Outgoing, DeckAutomationParam::Filter)
                if r.to_value.abs() > filter_sweep_a.abs() =>
            {
                filter_sweep_a = r.to_value;
            }
            (TransitionDeck::Incoming, DeckAutomationParam::Filter)
                if r.from_value.abs() > filter_sweep_b.abs() =>
            {
                filter_sweep_b = r.from_value;
            }
            _ => {}
        }
    }

    (eq_mid_scoop_b_db, filter_sweep_a, filter_sweep_b)
}

pub(crate) fn lint_diag_to_dto(
    diag: LintDiagnostic,
    planner_recipe: &TransitionRecipe,
    recipe_dto: &TransitionRecipeDto,
) -> TransitionLintDto {
    let mut auto_fix_label = None;
    let mut auto_fix_recipe = None;

    for repair in &diag.auto_repairs {
        if let Some(repaired) = apply_lint_repair(planner_recipe, repair)
            && let Ok(recompiled) = compile_transition_recipe(&repaired)
        {
            auto_fix_label = Some(describe_lint_repair(repair));
            auto_fix_recipe = Some(planner_recipe_to_dto(
                &repaired,
                &recompiled,
                recipe_dto.key_lock_b,
                recipe_dto.target_bpm,
                recipe_dto.label.clone(),
                recipe_dto.rationale.clone(),
            ));
            break;
        }
        match repair {
            LintAutoRepair::SwitchPitchMode { use_key_lock_off } => {
                let mut patched = recipe_dto.clone();
                patched.key_lock_b = !*use_key_lock_off;
                auto_fix_label = Some(describe_lint_repair(repair));
                auto_fix_recipe = Some(patched);
                break;
            }
            LintAutoRepair::ToggleKeyLockOffSnap { target_bpm, .. } => {
                let mut patched = recipe_dto.clone();
                patched.key_lock_b = false;
                patched.target_bpm = f64::from(*target_bpm);
                auto_fix_label = Some(describe_lint_repair(repair));
                auto_fix_recipe = Some(patched);
                break;
            }
            LintAutoRepair::NudgeBpmToCleanSnap { snap_bpm } => {
                let mut patched = recipe_dto.clone();
                patched.target_bpm = f64::from(*snap_bpm);
                auto_fix_label = Some(describe_lint_repair(repair));
                auto_fix_recipe = Some(patched);
                break;
            }
            _ => {}
        }
    }

    TransitionLintDto {
        code: diag.code.into(),
        severity: diag.severity.into(),
        message: diag.message,
        start_rel_beat: diag.start_rel_beat,
        end_rel_beat: diag.end_rel_beat,
        offending_beats: diag.offending_beats,
        auto_fix_label,
        auto_fix_recipe,
    }
}

fn describe_lint_repair(repair: &LintAutoRepair) -> String {
    match repair {
        LintAutoRepair::ApplyVocalMidScoop { db, .. } => {
            format!("Apply {db:.0} dB Mid Scoop")
        }
        LintAutoRepair::ShiftAnchorToVocalFreePhrase { target_bar, .. } => {
            format!("Move Anchor to Bar {}", target_bar + 1)
        }
        LintAutoRepair::EngageOutroLoopOnInstrumental { length_beats, .. }
        | LintAutoRepair::EnableOutroActiveLoop { length_beats, .. } => {
            format!("Enable {}-Bar Outro Loop", (length_beats / 4).max(1))
        }
        LintAutoRepair::InsertBassSwap { .. } => "Insert Midpoint Bass Swap".to_owned(),
        LintAutoRepair::SweepOutgoingHpf { .. } => "Add Outgoing HPF Sweep".to_owned(),
        LintAutoRepair::SnapAnchorsToPhraseBoundary { .. } => {
            "Snap Anchors to Phrase Grid".to_owned()
        }
        LintAutoRepair::ToggleKeyLockOffSnap { target_bpm, .. } => {
            format!("Snap Key Lock OFF @ {target_bpm:.1} BPM")
        }
        LintAutoRepair::InsertBpmGlideToSnap { to_bpm } => {
            format!("Insert BPM Glide → {to_bpm:.1}")
        }
        LintAutoRepair::FindOneHopBridge => "Find 1-Hop Bridge Track".to_owned(),
        LintAutoRepair::TrimOverlapToAtonalOutro { new_overlap_beats } => {
            format!("Trim Overlap to {} Bars", (*new_overlap_beats / 4).max(1))
        }
        LintAutoRepair::SwitchPitchMode { use_key_lock_off } => {
            if *use_key_lock_off {
                "Switch to Key Lock OFF".to_owned()
            } else {
                "Switch to Key Lock ON".to_owned()
            }
        }
        LintAutoRepair::NudgeBpmToCleanSnap { snap_bpm } => {
            format!("Nudge BPM to {snap_bpm:.1}")
        }
        LintAutoRepair::ConvertToTempoGlide { to_bpm, .. } => {
            format!("Convert to Tempo Glide → {to_bpm:.1}")
        }
        LintAutoRepair::InsertEnergyBridgeTrack => "Insert Energy Bridge".to_owned(),
        LintAutoRepair::MarkIntentionalActBreak => "Mark Intentional Act Break".to_owned(),
        LintAutoRepair::ShiftOutgoingStartEarlier { delta_beats } => {
            format!("Shift Mix-Out Earlier ({} Bars)", delta_beats.div_ceil(4))
        }
    }
}

fn compiled_to_curve_segments(
    compiled: &CompiledTransition,
    ctx_a: &TrackPlanContext,
    ctx_b: &TrackPlanContext,
    group_id: u32,
    visual_state: CurveVisualStateDto,
) -> (
    Vec<AutomationCurveSegmentDto>,
    Vec<AutomationCurveSegmentDto>,
) {
    let mut curves_a = Vec::new();
    let mut curves_b = Vec::new();

    for ramp in &compiled.effective_ramps {
        let (deck_dto, ctx, base_beat) = match ramp.deck {
            TransitionDeck::Outgoing => (DeckIdDto::A, ctx_a, compiled.outgoing_start_beat),
            TransitionDeck::Incoming => (DeckIdDto::B, ctx_b, compiled.incoming_start_beat),
        };
        let abs_start_beat = base_beat.saturating_add(ramp.start_rel_beat);
        let abs_end_beat = abs_start_beat.saturating_add(u32::from(ramp.duration_beats));

        let start_frame = ctx.beat_to_frame(abs_start_beat);
        let end_frame = ctx.beat_to_frame(abs_end_beat).max(start_frame);
        let start_ms = ctx.beat_to_ms(abs_start_beat);
        let end_ms = ctx.beat_to_ms(abs_end_beat).max(start_ms);
        let milestone_label = infer_milestone_label(compiled, ramp);

        let segment = AutomationCurveSegmentDto {
            group_id,
            deck: deck_dto,
            param: ramp.param.into(),
            start_frame,
            end_frame,
            start_ms,
            end_ms,
            start_value: ramp.from_value,
            end_value: ramp.to_value,
            kill_start: ramp.kill_start,
            kill_end: ramp.kill_end,
            curve: ramp.curve.into(),
            visual_state,
            milestone_label,
        };

        match deck_dto {
            DeckIdDto::A => curves_a.push(segment),
            DeckIdDto::B => curves_b.push(segment),
        }
    }

    (curves_a, curves_b)
}

fn infer_milestone_label(compiled: &CompiledTransition, ramp: &TransitionRamp) -> Option<String> {
    match ramp.param {
        DeckAutomationParam::EqLow if ramp.start_rel_beat == compiled.swap_rel_beat => {
            Some("LOW SWAP".to_owned())
        }
        DeckAutomationParam::EqMid if ramp.from_value <= -6.0 || ramp.to_value <= -6.0 => {
            Some("MID SCOOP".to_owned())
        }
        DeckAutomationParam::Filter
            if ramp.deck == TransitionDeck::Outgoing && ramp.to_value > 0.15 =>
        {
            Some("HPF WASHOUT".to_owned())
        }
        DeckAutomationParam::Filter
            if ramp.deck == TransitionDeck::Incoming && ramp.from_value < -0.15 =>
        {
            Some("LPF REVEAL".to_owned())
        }
        DeckAutomationParam::PitchRatio => Some("BPM GLIDE".to_owned()),
        DeckAutomationParam::Fader
            if matches!(
                compiled.archetype,
                TransitionArchetype::DropSwap | TransitionArchetype::BreakdownCut
            ) && ramp.start_rel_beat == compiled.swap_rel_beat =>
        {
            Some("DROP CUT".to_owned())
        }
        _ => None,
    }
}

fn ensure_deck_loaded(state: &DesktopCoreHandles, deck: DeckIdDto, track_id: i64) -> Result<()> {
    let deck_id: DeckId = deck.into();
    if let Some(loaded) = state.get_loaded_deck(deck_id)?
        && loaded.db_track_id == track_id
    {
        return Ok(());
    }
    let _ = load_deck_with_handles(state, deck, track_id)?;
    Ok(())
}

fn restore_deck_entry(
    state: &DesktopCoreHandles,
    deck: DeckId,
    entry: Option<crate::state::LoadedDeckEntry>,
) -> Result<()> {
    if let Some(prev) = entry {
        state.with_audio_handle(|h| {
            h.load_deck(deck, Arc::clone(&prev.track_data))?;
            Ok(())
        })?;
        state.set_loaded_deck(deck, Some(prev))?;
    } else {
        state.with_audio_handle(|h| {
            h.unload_deck(deck)?;
            Ok(())
        })?;
        state.set_loaded_deck(deck, None)?;
    }
    Ok(())
}

fn apply_audition_staging_state(
    state: &DesktopCoreHandles,
    ctx_a: &TrackPlanContext,
    ctx_b: &TrackPlanContext,
    recipe: &TransitionRecipeDto,
    compiled: &CompiledTransition,
    deck_a_pre_roll_frame: u64,
    deck_b_mix_in_frame: u64,
) -> Result<()> {
    let start_bpm = compiled
        .bpm_glide
        .as_ref()
        .map_or(recipe.target_bpm, |g| f64::from(g.from_bpm));

    let rate_a = (start_bpm / f64::from(ctx_a.bpm.max(1.0))).clamp(0.5, 2.0);
    let rate_b = (start_bpm / f64::from(ctx_b.bpm.max(1.0))).clamp(0.5, 2.0);
    let (range_a, norm_a) = pitch_rate_to_range_and_norm(rate_a);
    let (range_b, norm_b) = pitch_rate_to_range_and_norm(rate_b);

    let init_b = compiled.sample_deck_state(TransitionDeck::Incoming, 0);

    state.with_audio_handle(|h| {
        h.pause(DeckId::A)?;
        h.pause(DeckId::B)?;
        h.exit_loop(DeckId::A)?;
        h.exit_loop(DeckId::B)?;
        h.unsync_deck(DeckId::A)?;
        h.unsync_deck(DeckId::B)?;

        // Deck A plays clean unity through pre-roll up to mix_out_frame.
        h.set_pitch_range(DeckId::A, range_a)?;
        h.set_pitch_normalized(DeckId::A, norm_a)?;
        h.set_key_lock(DeckId::A, (rate_a - 1.0).abs() > 0.002)?;
        h.set_deck_eq(DeckId::A, 0.0, 0.0, 0.0)?;
        h.set_deck_eq_kill(DeckId::A, false, false, false)?;
        h.set_deck_filter(DeckId::A, 0.0)?;
        h.set_deck_fader(DeckId::A, 1.0)?;
        h.seek_frame(DeckId::A, deck_a_pre_roll_frame)?;

        // Deck B is cued silently at mix_in_frame with beat-0 EQ/filter pre-staged.
        h.set_pitch_range(DeckId::B, range_b)?;
        h.set_pitch_normalized(DeckId::B, norm_b)?;
        h.set_key_lock(DeckId::B, recipe.key_lock_b)?;
        h.set_deck_eq(
            DeckId::B,
            init_b.eq_low_db,
            init_b.eq_mid_db,
            init_b.eq_high_db,
        )?;
        h.set_deck_eq_kill(
            DeckId::B,
            init_b.eq_low_kill,
            init_b.eq_mid_kill,
            init_b.eq_high_kill,
        )?;
        h.set_deck_filter(DeckId::B, init_b.filter)?;
        h.set_deck_fader(DeckId::B, 0.0)?;
        h.seek_frame(DeckId::B, deck_b_mix_in_frame)?;

        // Center crossfader so channel faders control blend balance cleanly.
        h.set_crossfader(0.0)?;
        Ok(())
    })
}

fn pitch_rate_to_range_and_norm(rate: f64) -> (PitchRange, f64) {
    let delta = rate - 1.0;
    let abs_delta = delta.abs();
    let range = if abs_delta <= PitchRange::PlusMinus6.max_fraction() {
        PitchRange::PlusMinus6
    } else if abs_delta <= PitchRange::PlusMinus10.max_fraction() {
        PitchRange::PlusMinus10
    } else if abs_delta <= PitchRange::PlusMinus16.max_fraction() {
        PitchRange::PlusMinus16
    } else {
        PitchRange::Wide
    };
    let normalized = (delta / range.max_fraction()).clamp(-1.0, 1.0);
    (range, normalized)
}

fn proposed_cue_to_input_dto(proposed: &ProposedCue) -> CueInputDto {
    CueInputDto {
        slot: proposed.slot.into(),
        is_active_loop: proposed.is_active_loop,
        in_time_ms: proposed.in_time_ms,
        in_time_us: 0,
        out_time_ms: proposed.out_time_ms,
        out_time_us: 0,
        color: Some(CueColorDto::from(proposed.color)),
        comment: proposed.comment.clone(),
        loop_fraction: proposed.loop_beats.map(|beats| LoopFractionDto {
            numerator: beats,
            denominator: 1,
        }),
    }
}

fn find_matching_existing_cue(
    existing: &[CueRecord],
    status: &BakeItemStatus,
) -> Option<CueRecordDto> {
    match status {
        BakeItemStatus::ActiveLoopCollision { .. } => existing
            .iter()
            .find(|c| c.cue.is_active_loop)
            .cloned()
            .map(CueRecordDto::from),
        BakeItemStatus::HotCueSlotOverwrite { slot_index, .. } => existing
            .iter()
            .find(|c| c.cue.slot == CueSlot::Hot(*slot_index))
            .cloned()
            .map(CueRecordDto::from),
        BakeItemStatus::MemoryCueTimeCollision {
            existing_in_time_ms,
            ..
        } => existing
            .iter()
            .find(|c| {
                c.cue.slot == CueSlot::Memory
                    && c.cue.in_time_ms.abs_diff(*existing_in_time_ms) <= 5
            })
            .cloned()
            .map(CueRecordDto::from),
        BakeItemStatus::Ready
        | BakeItemStatus::SlotCapExceeded { .. }
        | BakeItemStatus::CdjPadOutOfRange { .. } => None,
    }
}

// Keep unused-import-free verification of re-exported enum types.
const _: fn(LintSeverity) -> bool = |s| matches!(s, LintSeverity::Error);
const _: fn(TransitionArchetypeDto) -> bool = |a| matches!(a, TransitionArchetypeDto::BassSwap);
const _: fn(OverrideSourceDto) -> bool = |s| matches!(s, OverrideSourceDto::UserUi);
const _: fn(BakeItemStatusDto) -> bool = |s| matches!(s, BakeItemStatusDto::Ready);
const _: fn(MusicalKey) -> bool = |k| k.index() < 24;
