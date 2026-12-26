//! Phase-3 set-prep voice copilot host integration:
//! - [`VoiceCoordinator`]: owns the audio engine's [`MasterLoopbackReader`] (`16_384` frames) and
//!   [`AuxMonitorWriter`] (`192_000` frames) across clean stop -> start cycles, manages the active
//!   [`VoiceSessionHandle`], forwards live [`VoiceHudEventDto`] events + throttled mic RMS level,
//!   and wires `AppState`'s `LayeredSecretStore`, `SecretRedactor`, and SQLite `V3` `DbTraceSink`.
//! - [`DesktopVoiceHostBridge`]: implements [`opendj_voice::VoiceHostBridge`] directly over
//!   `AppState`'s shared `DesktopCoreHandles`, delegating to existing `opendj-audio`,
//!   `opendj-planner`, and `commands/audition.rs` pipelines with zero duplicated DSP/planner math.

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use opendj_ai::{DbTraceSink, TraceSink, load_catalog_from_db};
use opendj_audio::{
    AutomatableParam, AuxMonitorWriter, DEFAULT_TRIGGER_MIN_LEAD_MS, DeckId, DeckTelemetry,
    EngineTelemetrySnapshot, MasterLoopbackReader, RampDuration, ScheduledAction, TriggerWhen,
    UndoPlayheadMode, VOICE_DUCK_GROUP_ID, resolve_ramp_duration_frames, resolve_trigger_frame,
};
use opendj_core::{
    AiProviderKind, KeyNotation, LoopFraction, RampCurve, TrackMirFeatures, TrackPhrase,
};
use opendj_planner::{
    BakeItemStatus, PivotRequest, StyleProfile, TransitionArchetype, TransitionMode,
    propose_next_tracks, repitch_semitone_and_cents, shift_key_semitones,
};
use opendj_voice::{
    AbortPendingAutomationArgs, ApplyTransitionRecipeArgs, BakeConflictSummary, BakeOutcome,
    LoopToolAction, MAX_REPLAY_REWIND_BARS, MIN_REPLAY_REWIND_BARS, PttDuckPolicy,
    ReplayAuditionBlendArgs, ReplayAuditionResult, SaveBlendAndBakeCuesArgs, ScheduleDeckLoopArgs,
    ScheduleMixerRampsArgs, SetKeyLockAndTempoArgs, SuggestNextTracksArgs, SuggestNextTracksResult,
    SuggestedTrackBrief, SyncAndCueDeckArgs, UndoLastActionArgs, VoiceAudioSource,
    VoiceAuditionContext, VoiceConfig, VoiceDeckContext, VoiceError, VoiceHostBridge,
    VoiceHudEvent, VoiceMode, VoiceReplyMode, VoiceSessionDeps, VoiceSessionHandle,
    VoiceSessionState, VoiceSessionStats, VoiceTelemetryContext, VoiceToolOutcome,
    VoiceTriggerSpec,
};
use secrecy::{ExposeSecret, SecretString};
use serde_json::json;
use tokio::sync::broadcast;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::commands::audition::{
    abort_automation_with_handles, compute_transition_preview_with_handles,
    confirm_bake_cues_with_handles, play_audition_blend_with_handles,
    preview_bake_cues_detailed_with_handles, resolve_style_profile,
    rewind_audition_blend_with_handles, stage_audition_blend_with_handles,
    undo_last_automation_with_handles, update_audition_recipe_with_handles,
};
use crate::commands::mir::read_local_pvdi;
use crate::dto::{
    AuditionStateEvent, AuditionStatusDto, AutomationCurveSegmentDto, BakeCuesPreviewDto,
    BakeCuesRequestDto, BakeCuesTargetDto, ConfirmBakeCuesRequestDto, CurveVisualStateDto,
    DeckIdDto, StartVoiceSessionRequest, TransitionPreviewRequestDto, TransitionRecipeDto,
    VoiceHudEventDto, VoiceInputDeviceDto, VoiceModeDto, VoiceReplyModeDto, VoiceSessionStateDto,
    VoiceSessionStatsDto, VoiceStatusDto,
};
use crate::error::{BackendError, Result};
use crate::state::{AppState, AutomationUndoUiEntry, DesktopCoreHandles};

/// Maximum buffered [`VoiceHudEventDto`] entries retained for diagnostics and headless tests.
const MAX_RECORDED_VOICE_EVENTS: usize = 256;

/// Throttled microphone RMS level emission cadence (`~15 Hz`).
const MIC_LEVEL_TICK_INTERVAL: Duration = Duration::from_millis(66);

/// Minimum RMS delta required before emitting a new `VoiceHudEventDto::MicLevel` update.
const MIC_LEVEL_EPSILON: f32 = 0.005;

/// Optional internal/test overrides for [`VoiceCoordinator::start_session_with_options`].
#[derive(Default)]
pub struct VoiceStartOptions {
    /// Optional WebSocket endpoint override (e.g., in-process mock Gemini Live WS server).
    pub ws_endpoint_override: Option<String>,
    /// Optional explicit Gemini API key override (defaults to `AppState.secret_store`).
    pub api_key_override: Option<SecretString>,
    /// Optional mock or custom [`VoiceAudioSource`] (defaults to lazy `cpal` mic capture).
    pub audio_source_override: Option<Box<dyn VoiceAudioSource>>,
    /// Optional sub-second proactive idle-close override for deterministic tests.
    pub idle_close_override_ms: Option<u64>,
    /// Optional owning `set_plans.id` linked into persisted `ai_traces.plan_id`.
    pub plan_id: Option<String>,
}

impl fmt::Debug for VoiceStartOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoiceStartOptions")
            .field("ws_endpoint_override", &self.ws_endpoint_override)
            .field("has_api_key_override", &self.api_key_override.is_some())
            .field(
                "has_audio_source_override",
                &self.audio_source_override.is_some(),
            )
            .field("idle_close_override_ms", &self.idle_close_override_ms)
            .field("plan_id", &self.plan_id)
            .finish()
    }
}

struct VoiceEngineRings {
    loopback_reader: Option<MasterLoopbackReader>,
    aux_monitor_writer: Option<AuxMonitorWriter>,
    loopback_capacity_frames: usize,
    aux_monitor_capacity_frames: usize,
}

struct VoiceRuntimeState {
    session: Option<Arc<VoiceSessionHandle>>,
    forwarder: Option<JoinHandle<()>>,
    forwarder_cancel: Option<CancellationToken>,
    session_has_loopback: bool,
    session_has_aux_monitor: bool,
    mode: VoiceMode,
    duck_policy: PttDuckPolicy,
    reply_mode: VoiceReplyMode,
    model: String,
    input_device_name: Option<String>,
    last_stats: VoiceSessionStats,
    last_error: Option<String>,
}

/// Coordinates Phase-3 voice copilot lifecycle, audio engine loopback & aux-monitor ring
/// retention across stop -> start cycles, live mode/duck/reply preferences, and event forwarding.
pub struct VoiceCoordinator {
    lifecycle_lock: tokio::sync::Mutex<()>,
    rings: Mutex<VoiceEngineRings>,
    runtime: Arc<Mutex<VoiceRuntimeState>>,
    recorded_events: Arc<Mutex<VecDeque<VoiceHudEventDto>>>,
    last_bake_preview: Arc<Mutex<Option<(String, BakeCuesPreviewDto)>>>,
}

impl fmt::Debug for VoiceCoordinator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let running = self
            .runtime
            .lock()
            .is_ok_and(|guard| guard.session.is_some());
        f.debug_struct("VoiceCoordinator")
            .field("running", &running)
            .field("has_stored_loopback", &self.has_stored_loopback_reader())
            .field(
                "has_stored_aux_monitor",
                &self.has_stored_aux_monitor_writer(),
            )
            .finish_non_exhaustive()
    }
}

impl VoiceCoordinator {
    /// Creates an idle [`VoiceCoordinator`] storing the audio engine's single-consumer loopback
    /// reader and single-producer aux monitor writer extracted once at engine startup.
    #[must_use]
    pub fn new(
        loopback_reader: Option<MasterLoopbackReader>,
        aux_monitor_writer: Option<AuxMonitorWriter>,
        loopback_capacity_frames: usize,
        aux_monitor_capacity_frames: usize,
        default_model: String,
    ) -> Self {
        let model = if default_model.trim().is_empty() {
            opendj_voice::DEFAULT_VOICE_MODEL.to_owned()
        } else {
            default_model
        };

        Self {
            lifecycle_lock: tokio::sync::Mutex::new(()),
            rings: Mutex::new(VoiceEngineRings {
                loopback_reader,
                aux_monitor_writer,
                loopback_capacity_frames,
                aux_monitor_capacity_frames,
            }),
            runtime: Arc::new(Mutex::new(VoiceRuntimeState {
                session: None,
                forwarder: None,
                forwarder_cancel: None,
                session_has_loopback: false,
                session_has_aux_monitor: false,
                mode: VoiceMode::Ptt,
                duck_policy: PttDuckPolicy::Duck15db,
                reply_mode: VoiceReplyMode::Spoken,
                model,
                input_device_name: None,
                last_stats: VoiceSessionStats::default(),
                last_error: None,
            })),
            recorded_events: Arc::new(Mutex::new(VecDeque::with_capacity(
                MAX_RECORDED_VOICE_EVENTS,
            ))),
            last_bake_preview: Arc::new(Mutex::new(None)),
        }
    }

    /// Returns `true` when the audio engine's [`MasterLoopbackReader`] is currently stored in the
    /// coordinator (idle and ready for the next `start_voice_session`).
    #[must_use]
    pub fn has_stored_loopback_reader(&self) -> bool {
        self.rings
            .lock()
            .is_ok_and(|guard| guard.loopback_reader.is_some())
    }

    /// Returns `true` when the audio engine's [`AuxMonitorWriter`] is currently stored in the
    /// coordinator (idle and ready for the next `start_voice_session`).
    #[must_use]
    pub fn has_stored_aux_monitor_writer(&self) -> bool {
        self.rings
            .lock()
            .is_ok_and(|guard| guard.aux_monitor_writer.is_some())
    }

    /// Returns the configured loopback ring capacity in stereo frames.
    #[must_use]
    pub fn loopback_capacity_frames(&self) -> usize {
        self.rings
            .lock()
            .map_or(0, |guard| guard.loopback_capacity_frames)
    }

    /// Returns the configured aux monitor ring capacity in mono frames.
    #[must_use]
    pub fn aux_monitor_capacity_frames(&self) -> usize {
        self.rings
            .lock()
            .map_or(0, |guard| guard.aux_monitor_capacity_frames)
    }

    /// Drains all buffered [`VoiceHudEventDto`] messages recorded by the event forwarder.
    #[must_use]
    pub fn drain_recorded_events(&self) -> Vec<VoiceHudEventDto> {
        self.recorded_events
            .lock()
            .map_or_else(|_| Vec::new(), |mut guard| guard.drain(..).collect())
    }

    /// Returns a snapshot clone of buffered [`VoiceHudEventDto`] messages without draining them.
    #[must_use]
    pub fn recorded_events_snapshot(&self) -> Vec<VoiceHudEventDto> {
        self.recorded_events
            .lock()
            .map_or_else(|_| Vec::new(), |guard| guard.iter().cloned().collect())
    }

    /// Cancels any active session and event forwarder synchronously during `AppState::drop`.
    pub fn cancel_active_on_drop(&self) {
        if let Ok(mut guard) = self.runtime.lock() {
            if let Some(cancel) = guard.forwarder_cancel.take() {
                cancel.cancel();
            }
            if let Some(fwd) = guard.forwarder.take() {
                fwd.abort();
            }
            // Dropping `VoiceSessionHandle` cancels its `CancellationToken`.
            let _ = guard.session.take();
            guard.session_has_loopback = false;
            guard.session_has_aux_monitor = false;
        }
    }

    /// Builds a non-secret [`VoiceStatusDto`] snapshot against `state`.
    ///
    /// # Errors
    /// Returns [`BackendError`] if locks are poisoned or Keychain presence query fails.
    pub fn status(&self, state: &AppState) -> Result<VoiceStatusDto> {
        let api_key_configured = state
            .secret_store()
            .has_api_key(AiProviderKind::Gemini)
            .unwrap_or(false);

        let available_input_devices = if state.has_live_audio_output() {
            opendj_voice::list_input_devices()
                .map(|list| list.into_iter().map(VoiceInputDeviceDto::from).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let (stored_loopback, stored_aux) = {
            let guard = self
                .rings
                .lock()
                .map_err(|_| BackendError::Internal("voice rings mutex poisoned".to_owned()))?;
            (
                guard.loopback_reader.is_some(),
                guard.aux_monitor_writer.is_some(),
            )
        };

        let guard = self
            .runtime
            .lock()
            .map_err(|_| BackendError::Internal("voice runtime mutex poisoned".to_owned()))?;

        let (running, session_state, mic_level_rms, counters) = match &guard.session {
            Some(handle) => (
                true,
                handle.state().into(),
                handle.mic_level_rms(),
                handle.stats().into(),
            ),
            None => (
                false,
                VoiceSessionStateDto::Idle,
                0.0,
                VoiceSessionStatsDto::from(guard.last_stats),
            ),
        };

        Ok(VoiceStatusDto {
            running,
            state: session_state,
            mode: guard.mode.into(),
            duck_policy: guard.duck_policy.into(),
            reply_mode: guard.reply_mode.into(),
            model: guard.model.clone(),
            api_key_configured,
            input_device_name: guard.input_device_name.clone(),
            available_input_devices,
            loopback_ready: stored_loopback || guard.session_has_loopback,
            aux_monitor_ready: stored_aux || guard.session_has_aux_monitor,
            mic_level_rms,
            stats: counters,
            last_error: guard.last_error.clone(),
        })
    }

    /// Starts a live Gemini Live voice copilot session (stopping and reclaiming any existing
    /// session cleanly first), wiring `AppState`'s audio rings, `LayeredSecretStore`,
    /// `SecretRedactor`, SQLite `V3` `DbTraceSink`, and [`DesktopVoiceHostBridge`].
    ///
    /// # Errors
    /// Returns [`BackendError::Voice`] if the Gemini API key is missing, endpoint validation fails,
    /// or capture/DSP initialization fails.
    #[allow(clippy::too_many_lines)]
    pub async fn start_session_with_options<F>(
        &self,
        state: &AppState,
        req: &StartVoiceSessionRequest,
        opts: VoiceStartOptions,
        emit_event: F,
    ) -> Result<VoiceStatusDto>
    where
        F: Fn(VoiceHudEventDto) + Send + Sync + 'static,
    {
        let _lifecycle = self.lifecycle_lock.lock().await;

        // If a session is already active, stop and reclaim its audio rings before restarting.
        self.stop_locked().await?;

        // Resolve preferences & config before touching the engine rings so validation or missing
        // API key errors NEVER consume `MasterLoopbackReader` or `AuxMonitorWriter`!
        let (mode, duck_policy, reply_mode, model, input_device_name) = {
            let guard = self
                .runtime
                .lock()
                .map_err(|_| BackendError::Internal("voice runtime mutex poisoned".to_owned()))?;
            let ai_voice_model = state
                .ai_config()
                .ok()
                .map(|c| c.voice_model)
                .filter(|m| !m.trim().is_empty())
                .unwrap_or_else(|| guard.model.clone());
            let resolved_model = req
                .model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map_or(ai_voice_model, str::to_owned);
            let resolved_device = req
                .input_device_name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or_else(|| guard.input_device_name.clone());

            (
                req.mode.map_or(guard.mode, VoiceMode::from),
                req.duck_policy
                    .map_or(guard.duck_policy, PttDuckPolicy::from),
                req.reply_mode
                    .map_or(guard.reply_mode, VoiceReplyMode::from),
                resolved_model,
                resolved_device,
            )
        };

        let mut config = VoiceConfig {
            model: model.clone(),
            mode,
            duck_policy,
            reply_mode,
            idle_close_override_ms: opts.idle_close_override_ms,
            ..VoiceConfig::default()
        };
        if let Some(endpoint) = opts.ws_endpoint_override {
            config.ws_endpoint = endpoint;
        }
        config.validate()?;

        // Resolve API key BEFORE taking rings from `self.rings`!
        let api_key = if let Some(explicit) = opts.api_key_override {
            if explicit.expose_secret().trim().is_empty() {
                return Err(BackendError::Voice(VoiceError::MissingApiKey));
            }
            explicit
        } else {
            state
                .secret_store()
                .get_api_key(AiProviderKind::Gemini)?
                .filter(|k| !k.expose_secret().trim().is_empty())
                .ok_or(BackendError::Voice(VoiceError::MissingApiKey))?
        };

        let redactor = state.secret_redactor();
        redactor.register(&api_key);

        let trace_sink: Arc<dyn TraceSink> = Arc::new(DbTraceSink::new(state.db_arc()));
        let host_bridge = Arc::new(DesktopVoiceHostBridge::new(
            state.core_handles(),
            Arc::clone(&self.last_bake_preview),
        ));

        let (loopback_reader, aux_monitor_writer) = {
            let mut guard = self
                .rings
                .lock()
                .map_err(|_| BackendError::Internal("voice rings mutex poisoned".to_owned()))?;
            (
                guard.loopback_reader.take(),
                guard.aux_monitor_writer.take(),
            )
        };
        let has_loopback = loopback_reader.is_some();
        let has_aux = aux_monitor_writer.is_some();

        let plan_id = opts.plan_id.or_else(|| {
            req.plan_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        });

        let deps = VoiceSessionDeps {
            config,
            api_key: Some(api_key),
            secret_store: Some(state.secret_store_arc()),
            host_bridge,
            audio_source: opts.audio_source_override,
            loopback_reader,
            aux_monitor_writer,
            trace_sink,
            redactor,
            plan_id,
        };

        let handle = Arc::new(VoiceSessionHandle::start_with_input_device(
            deps,
            input_device_name.clone(),
        )?);

        // Spawn live VoiceHudEvent -> VoiceHudEventDto forwarder + throttled MicLevel meter.
        let mut rx = handle.subscribe_events();
        let fwd_cancel = CancellationToken::new();
        let fwd_cancel_task = fwd_cancel.clone();
        let handle_for_fwd = Arc::clone(&handle);
        let runtime_for_fwd = Arc::clone(&self.runtime);
        let recorded_for_fwd = Arc::clone(&self.recorded_events);
        let last_bake_for_fwd = Arc::clone(&self.last_bake_preview);
        let emitter: Arc<dyn Fn(VoiceHudEventDto) + Send + Sync> = Arc::new(emit_event);

        let forwarder = tokio::spawn(async move {
            let mut mic_tick = tokio::time::interval(MIC_LEVEL_TICK_INTERVAL);
            mic_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            let mut last_emitted_rms = 0.0_f32;

            let process_event = |raw: VoiceHudEvent| {
                if let Ok(mut rt) = runtime_for_fwd.lock() {
                    match &raw {
                        VoiceHudEvent::Error { message } => {
                            rt.last_error = Some(message.clone());
                        }
                        VoiceHudEvent::StateChanged {
                            to: VoiceSessionState::Ready | VoiceSessionState::Listening,
                            ..
                        }
                        | VoiceHudEvent::TurnCompleted {
                            status: opendj_core::AiTraceStatus::Ok,
                            ..
                        } => {
                            rt.last_error = None;
                        }
                        VoiceHudEvent::ModeChanged { mode: m } => {
                            rt.mode = *m;
                        }
                        VoiceHudEvent::DuckPolicyChanged { duck_policy: p } => {
                            rt.duck_policy = *p;
                        }
                        VoiceHudEvent::ReplyModeChanged { reply_mode: r } => {
                            rt.reply_mode = *r;
                        }
                        _ => {}
                    }
                }

                let bake_preview = if matches!(raw, VoiceHudEvent::BakeConfirmationRequired { .. })
                {
                    last_bake_for_fwd.lock().ok().and_then(|mut g| g.take())
                } else {
                    None
                };

                let dto = VoiceHudEventDto::from_voice_event(raw, bake_preview);
                if let Ok(mut q) = recorded_for_fwd.lock() {
                    if q.len() >= MAX_RECORDED_VOICE_EVENTS {
                        let _ = q.pop_front();
                    }
                    q.push_back(dto.clone());
                }
                emitter(dto);
            };

            loop {
                tokio::select! {
                    biased;

                    ev = rx.recv() => {
                        match ev {
                            Ok(raw) => process_event(raw),
                            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                                tracing::warn!(skipped, "voice HUD event forwarder lagged");
                            }
                            Err(broadcast::error::RecvError::Closed) => break,
                        }
                    }

                    () = fwd_cancel_task.cancelled() => {
                        while let Ok(raw) = rx.try_recv() {
                            process_event(raw);
                        }
                        break;
                    }

                    _ = mic_tick.tick() => {
                        let rms = handle_for_fwd.mic_level_rms().clamp(0.0, 1.0);
                        if (rms - last_emitted_rms).abs() >= MIC_LEVEL_EPSILON
                            || (rms == 0.0 && last_emitted_rms > 0.0)
                        {
                            last_emitted_rms = rms;
                            emitter(VoiceHudEventDto::MicLevel { rms });
                        }
                    }
                }
            }
        });

        {
            let mut guard = self
                .runtime
                .lock()
                .map_err(|_| BackendError::Internal("voice runtime mutex poisoned".to_owned()))?;
            guard.session = Some(handle);
            guard.forwarder = Some(forwarder);
            guard.forwarder_cancel = Some(fwd_cancel);
            guard.session_has_loopback = has_loopback;
            guard.session_has_aux_monitor = has_aux;
            guard.mode = mode;
            guard.duck_policy = duck_policy;
            guard.reply_mode = reply_mode;
            guard.model.clone_from(&model);
            guard.input_device_name = input_device_name;
            guard.last_error = None;
        }

        tracing::info!(
            model = %model,
            mode = mode.as_str(),
            duck_policy = duck_policy.as_str(),
            reply_mode = reply_mode.as_str(),
            has_loopback,
            has_aux,
            "started set-prep voice copilot session"
        );

        self.status(state)
    }

    /// Gracefully stops the active voice copilot session, reclaims `MasterLoopbackReader` and
    /// `AuxMonitorWriter` back into the coordinator, and returns the updated [`VoiceStatusDto`].
    ///
    /// # Errors
    /// Returns [`BackendError`] if stopping the session actor or acquiring locks fails.
    pub async fn stop_session(&self, state: &AppState) -> Result<VoiceStatusDto> {
        let _lifecycle = self.lifecycle_lock.lock().await;
        self.stop_locked().await?;
        self.status(state)
    }

    async fn stop_locked(&self) -> Result<()> {
        let (handle_opt, forwarder_opt, cancel_opt) = {
            let mut guard = self
                .runtime
                .lock()
                .map_err(|_| BackendError::Internal("voice runtime mutex poisoned".to_owned()))?;
            (
                guard.session.take(),
                guard.forwarder.take(),
                guard.forwarder_cancel.take(),
            )
        };

        let Some(handle) = handle_opt else {
            if let Some(cancel) = cancel_opt {
                cancel.cancel();
            }
            if let Some(fwd) = forwarder_opt {
                let _ = tokio::time::timeout(Duration::from_secs(1), fwd).await;
            }
            return Ok(());
        };

        let (reclaimed_loopback, reclaimed_aux) = handle.stop_and_reclaim().await?;
        let final_stats = handle.stats();

        if let Some(cancel) = cancel_opt {
            cancel.cancel();
        }
        if let Some(fwd) = forwarder_opt {
            let _ = tokio::time::timeout(Duration::from_secs(1), fwd).await;
        }

        let reclaimed_lb_ok = reclaimed_loopback.is_some();
        let reclaimed_aux_ok = reclaimed_aux.is_some();
        {
            let mut rings = self
                .rings
                .lock()
                .map_err(|_| BackendError::Internal("voice rings mutex poisoned".to_owned()))?;
            if let Some(lb) = reclaimed_loopback {
                rings.loopback_reader = Some(lb);
            }
            if let Some(aux) = reclaimed_aux {
                rings.aux_monitor_writer = Some(aux);
            }
        }

        {
            let mut guard = self
                .runtime
                .lock()
                .map_err(|_| BackendError::Internal("voice runtime mutex poisoned".to_owned()))?;
            guard.session_has_loopback = false;
            guard.session_has_aux_monitor = false;
            guard.last_stats = final_stats;
        }

        tracing::info!(
            reclaimed_loopback = reclaimed_lb_ok,
            reclaimed_aux = reclaimed_aux_ok,
            connect_count = final_stats.connect_count,
            audio_frames_sent = final_stats.audio_frames_sent,
            "stopped set-prep voice copilot session and reclaimed audio rings"
        );

        Ok(())
    }

    /// Triggers Push-To-Talk press on the active session.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgument`] if no session is running, or [`BackendError::Voice`].
    pub fn ptt_down(&self) -> Result<()> {
        let handle = self.require_active_handle()?;
        tracing::debug!("voice PTT down");
        handle.ptt_down()?;
        Ok(())
    }

    /// Triggers Push-To-Talk release on the active session.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgument`] if no session is running, or [`BackendError::Voice`].
    pub fn ptt_up(&self) -> Result<()> {
        let handle = self.require_active_handle()?;
        tracing::debug!("voice PTT up");
        handle.ptt_up()?;
        Ok(())
    }

    /// Updates [`VoiceMode`] (`Ptt` <-> `HandsFree`), persisting the preference and applying it
    /// live if a session is currently active.
    ///
    /// # Errors
    /// Returns [`BackendError`] on lock or session command failure.
    pub fn set_mode(&self, state: &AppState, mode: VoiceModeDto) -> Result<VoiceStatusDto> {
        let core_mode: VoiceMode = mode.into();
        let active = {
            let mut guard = self
                .runtime
                .lock()
                .map_err(|_| BackendError::Internal("voice runtime mutex poisoned".to_owned()))?;
            guard.mode = core_mode;
            guard.session.clone()
        };
        if let Some(handle) = active {
            handle.set_mode(core_mode)?;
        }
        tracing::info!(mode = core_mode.as_str(), "updated voice activation mode");
        self.status(state)
    }

    /// Updates [`PttDuckPolicy`] (`Duck15db` / `PauseDecks` / `OffHeadphones`), persisting the
    /// preference and applying it live if a session is active.
    ///
    /// # Errors
    /// Returns [`BackendError`] on lock or session command failure.
    pub fn set_duck_policy(
        &self,
        state: &AppState,
        duck_policy: crate::dto::PttDuckPolicyDto,
    ) -> Result<VoiceStatusDto> {
        let core_policy: PttDuckPolicy = duck_policy.into();
        let active = {
            let mut guard = self
                .runtime
                .lock()
                .map_err(|_| BackendError::Internal("voice runtime mutex poisoned".to_owned()))?;
            guard.duck_policy = core_policy;
            guard.session.clone()
        };
        if let Some(handle) = active {
            handle.set_duck_policy(core_policy)?;
        }
        tracing::info!(
            duck_policy = core_policy.as_str(),
            "updated voice PTT duck policy"
        );
        self.status(state)
    }

    /// Live-toggles [`VoiceReplyMode`] (`Spoken` <-> `SilentVisual`) with ZERO WebSocket reconnect.
    ///
    /// # Errors
    /// Returns [`BackendError`] on lock or session command failure.
    pub fn set_reply_mode(
        &self,
        state: &AppState,
        reply_mode: VoiceReplyModeDto,
    ) -> Result<VoiceStatusDto> {
        let core_reply: VoiceReplyMode = reply_mode.into();
        let active = {
            let mut guard = self
                .runtime
                .lock()
                .map_err(|_| BackendError::Internal("voice runtime mutex poisoned".to_owned()))?;
            guard.reply_mode = core_reply;
            guard.session.clone()
        };
        if let Some(handle) = active {
            handle.set_reply_mode(core_reply)?;
        }
        tracing::info!(reply_mode = core_reply.as_str(), "updated voice reply mode");
        self.status(state)
    }

    /// Sends an explicit user text turn (with live deck telemetry snapshot) on the active session.
    ///
    /// # Errors
    /// Returns [`BackendError::InvalidArgument`] if `text` is blank or no session is active, or
    /// [`BackendError::Voice`] if command dispatch fails.
    pub fn send_text_turn(&self, text: &str) -> Result<()> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(BackendError::InvalidArgument(
                "voice text turn must not be empty".to_owned(),
            ));
        }
        let handle = self.require_active_handle()?;
        tracing::info!(text_len = trimmed.len(), "sending voice text turn");
        handle.send_text_turn(trimmed)?;
        Ok(())
    }

    fn require_active_handle(&self) -> Result<Arc<VoiceSessionHandle>> {
        let guard = self
            .runtime
            .lock()
            .map_err(|_| BackendError::Internal("voice runtime mutex poisoned".to_owned()))?;
        guard.session.clone().ok_or_else(|| {
            BackendError::InvalidArgument(
                "voice session is not running; call start_voice_session first".to_owned(),
            )
        })
    }
}

// ============================================================================
// DesktopVoiceHostBridge (impl opendj_voice::VoiceHostBridge)
// ============================================================================

/// Bridges all 10 `NON_BLOCKING` voice copilot tools, PTT monitor ducking, deck pause/resume,
/// clickless barge-in aux flush, and compact telemetry snapshots directly into `opendj-desktop`.
pub struct DesktopVoiceHostBridge {
    core: DesktopCoreHandles,
    last_bake_preview: Arc<Mutex<Option<(String, BakeCuesPreviewDto)>>>,
}

impl fmt::Debug for DesktopVoiceHostBridge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DesktopVoiceHostBridge")
            .field("core", &self.core)
            .finish_non_exhaustive()
    }
}

impl DesktopVoiceHostBridge {
    /// Creates a new [`DesktopVoiceHostBridge`] wired to `core` and the shared bake-preview slot.
    pub(crate) fn new(
        core: DesktopCoreHandles,
        last_bake_preview: Arc<Mutex<Option<(String, BakeCuesPreviewDto)>>>,
    ) -> Self {
        Self {
            core,
            last_bake_preview,
        }
    }

    fn build_deck_context(&self, deck: DeckId, deck_tel: &DeckTelemetry) -> VoiceDeckContext {
        let Ok(Some(loaded)) = self.core.get_loaded_deck(deck) else {
            return VoiceDeckContext::default();
        };
        let Ok(Some(track)) = self.core.db().get_track_by_id(loaded.db_track_id) else {
            return VoiceDeckContext::default();
        };

        let camelot_key = track.metadata.key.map(|orig_key| {
            let effective = if deck_tel.flags.key_lock
                || !deck_tel.playback_rate.is_finite()
                || (deck_tel.playback_rate - 1.0).abs() < 1e-4
            {
                orig_key
            } else {
                let (semitones, _) = repitch_semitone_and_cents(deck_tel.playback_rate);
                shift_key_semitones(orig_key, semitones)
            };
            effective.format(KeyNotation::Camelot).to_owned()
        });

        let (mir, phrases): (Option<TrackMirFeatures>, Vec<TrackPhrase>) = self
            .core
            .db()
            .get_track_mir_and_phrases(loaded.db_track_id)
            .ok()
            .flatten()
            .map_or((None, Vec::new()), |b| (Some(b.mir), b.phrases));

        let vocal_class = mir.as_ref().map(|m| m.vocal_class);

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let pos_ms = deck_tel.position_ms().max(0.0).round() as u32;
        let current_phrase_ref = find_active_phrase(&phrases, deck_tel.beat_index, pos_ms);
        let current_phrase = current_phrase_ref.map(|p| p.label);
        let phrase_bars_left = current_phrase_ref.and_then(|p| {
            let cur_bar = deck_tel.beat_index.map_or(p.start_bar, |b| b / 4);
            u16::try_from(p.end_bar.saturating_sub(cur_bar)).ok()
        });

        let anlz_dir = self.core.resolve_track_anlz_dir(&track);
        let pvdi_level = read_local_pvdi(&anlz_dir).and_then(|pvdi| {
            if pvdi.hop_samples == 0 || pvdi.sample_rate_hz == 0 || pvdi.levels.is_empty() {
                return None;
            }
            let pos_sec = deck_tel.position_ms().max(0.0) / 1_000.0;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let idx = (pos_sec * f64::from(pvdi.sample_rate_hz) / f64::from(pvdi.hop_samples))
                .floor() as usize;
            pvdi.levels.get(idx).copied()
        });

        VoiceDeckContext {
            title: Some(track.metadata.title),
            artist: Some(track.metadata.artist),
            camelot_key,
            current_phrase,
            phrase_bars_left,
            vocal_class,
            pvdi_level,
        }
    }

    fn resolve_trigger(
        &self,
        when: VoiceTriggerSpec,
        clock_deck: DeckId,
        beats: Option<f64>,
        snap: &EngineTelemetrySnapshot,
    ) -> (TriggerWhen, u64) {
        let deck_tel = match clock_deck {
            DeckId::A => &snap.deck_a,
            DeckId::B => &snap.deck_b,
        };
        let symbolic = match when {
            VoiceTriggerSpec::Immediate => TriggerWhen::Immediate,
            VoiceTriggerSpec::NextBeat => TriggerWhen::NextBeat { clock_deck },
            VoiceTriggerSpec::NextDownbeat => TriggerWhen::NextDownbeat { clock_deck },
            VoiceTriggerSpec::AfterBeats => TriggerWhen::AfterBeats {
                clock_deck,
                beats: beats.filter(|b| b.is_finite() && *b >= 0.0).unwrap_or(0.0),
            },
        };

        if matches!(when, VoiceTriggerSpec::Immediate) {
            return (TriggerWhen::Immediate, deck_tel.sample_pos);
        }

        if let Ok(Some(loaded)) = self.core.get_loaded_deck(clock_deck) {
            let resolved = resolve_trigger_frame(
                deck_tel,
                &loaded.track_data,
                symbolic,
                DEFAULT_TRIGGER_MIN_LEAD_MS,
            );
            (
                TriggerWhen::AtDeckFrame {
                    deck: clock_deck,
                    frame: resolved.trigger_frame,
                },
                resolved.trigger_frame,
            )
        } else {
            (symbolic, deck_tel.sample_pos)
        }
    }

    fn default_clock_deck(&self, snap: &EngineTelemetrySnapshot) -> DeckId {
        if snap.deck_a.playing && !snap.deck_b.playing {
            DeckId::A
        } else if snap.deck_b.playing && !snap.deck_a.playing {
            DeckId::B
        } else if self
            .core
            .get_loaded_deck(DeckId::A)
            .ok()
            .flatten()
            .is_some()
        {
            DeckId::A
        } else {
            DeckId::B
        }
    }

    fn resolve_bar_frame(&self, deck: DeckId, bar_index: u32) -> opendj_voice::Result<u64> {
        let loaded = self
            .core
            .get_loaded_deck(deck)
            .map_err(map_backend_err)?
            .ok_or_else(|| {
                VoiceError::HostBridge(format!("no track loaded on Deck {deck:?} to seek bar"))
            })?;
        let beat_index = bar_index.saturating_mul(4);
        let sr = loaded.track_data.sample_rate_hz().max(44_100);
        let max_frame = loaded.track_data.duration_frames().saturating_sub(1);
        let us = if let Some(grid) = &loaded.track_data.beat_grid
            && !grid.entries.is_empty()
        {
            if let Some(entry) = grid.entries.get(beat_index as usize) {
                entry.timestamp_us()
            } else if let Some(last) = grid.entries.last() {
                let extra = (beat_index as usize).saturating_sub(grid.entries.len() - 1);
                let bpm = if last.bpm_x100 > 0 {
                    f64::from(last.bpm_x100) / 100.0
                } else {
                    128.0
                };
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    clippy::cast_precision_loss
                )]
                let extra_us = ((extra as f64) * (60_000_000.0 / bpm)).round() as u64;
                last.timestamp_us().saturating_add(extra_us)
            } else {
                0
            }
        } else {
            let raw_bpm = loaded.track_data.original_bpm_x100;
            let bpm = if raw_bpm > 0 {
                f64::from(raw_bpm) / 100.0
            } else {
                128.0
            }
            .max(20.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                (f64::from(beat_index) * (60_000_000.0 / bpm)).round() as u64
            }
        };

        let raw_frame = u128::from(us)
            .saturating_mul(u128::from(sr))
            .saturating_add(500_000)
            / 1_000_000;
        let frame = u64::try_from(raw_frame).unwrap_or(max_frame);
        Ok(frame.min(max_frame))
    }
}

impl VoiceHostBridge for DesktopVoiceHostBridge {
    fn telemetry_context(&self) -> VoiceTelemetryContext {
        let engine = self.core.telemetry_reader().snapshot();
        let deck_a = self.build_deck_context(DeckId::A, &engine.deck_a);
        let deck_b = self.build_deck_context(DeckId::B, &engine.deck_b);

        let bake_conflict_count = self
            .last_bake_preview
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .map(|(_, p)| u8::try_from(p.total_conflicts).unwrap_or(u8::MAX))
            })
            .unwrap_or(0);

        let audition = match self.core.get_audition_session().ok().flatten() {
            Some(session) => {
                let active_recipe = serde_json::to_string(&session.recipe.archetype)
                    .ok()
                    .map(|s| s.trim_matches('"').to_owned());
                VoiceAuditionContext {
                    active: true,
                    active_recipe,
                    overlap_bars: u8::try_from(session.recipe.blend_bars).ok(),
                    lint_issue_count: u8::try_from(session.diagnostics.len()).unwrap_or(u8::MAX),
                    bake_conflict_count,
                }
            }
            None => VoiceAuditionContext {
                active: false,
                active_recipe: None,
                overlap_bars: None,
                lint_issue_count: 0,
                bake_conflict_count,
            },
        };

        VoiceTelemetryContext {
            engine,
            deck_a,
            deck_b,
            audition,
        }
    }

    fn apply_monitor_duck(&self, target_db: f32, duration_ms: u32) -> opendj_voice::Result<()> {
        let clamped_db = target_db.clamp(-60.0, 0.0);
        #[allow(clippy::cast_precision_loss)]
        let duration = if duration_ms == 0 {
            RampDuration::Instant
        } else {
            RampDuration::Millis(duration_ms as f32)
        };
        tracing::debug!(
            group_id = VOICE_DUCK_GROUP_ID,
            target_db = clamped_db,
            duration_ms,
            "voice host applying monitor duck ramp"
        );
        self.core
            .with_audio_handle(|h| {
                h.schedule_ramp(
                    VOICE_DUCK_GROUP_ID,
                    AutomatableParam::MasterMonitorDuckDb,
                    None,
                    clamped_db,
                    TriggerWhen::Immediate,
                    duration,
                    RampCurve::Linear,
                )?;
                Ok(())
            })
            .map_err(map_backend_err)
    }

    fn pause_playing_decks(&self) -> opendj_voice::Result<Vec<DeckId>> {
        let snap = self.core.telemetry_reader().snapshot();
        let mut paused = Vec::new();
        if snap.deck_a.playing {
            paused.push(DeckId::A);
        }
        if snap.deck_b.playing {
            paused.push(DeckId::B);
        }
        if !paused.is_empty() {
            self.core
                .with_audio_handle(|h| {
                    for &deck in &paused {
                        h.pause(deck)?;
                    }
                    Ok(())
                })
                .map_err(map_backend_err)?;
            tracing::debug!(?paused, "voice host paused playing decks for PTT");
        }
        Ok(paused)
    }

    fn resume_decks(&self, decks: &[DeckId]) -> opendj_voice::Result<()> {
        if decks.is_empty() {
            return Ok(());
        }
        self.core
            .with_audio_handle(|h| {
                for &deck in decks {
                    h.play(deck)?;
                }
                Ok(())
            })
            .map_err(map_backend_err)?;
        tracing::debug!(?decks, "voice host resumed previously playing decks");
        Ok(())
    }

    fn flush_aux_monitor(&self) -> opendj_voice::Result<()> {
        tracing::debug!("voice host flushing aux monitor bus");
        self.core
            .with_audio_handle(|h| {
                h.flush_aux_monitor()?;
                Ok(())
            })
            .map_err(map_backend_err)
    }

    #[allow(clippy::too_many_lines)]
    fn schedule_mixer_ramps(
        &self,
        args: ScheduleMixerRampsArgs,
    ) -> opendj_voice::Result<VoiceToolOutcome> {
        if args.ramps.is_empty() {
            return Err(VoiceError::HostBridge(
                "schedule_mixer_ramps requires at least one ramp".to_owned(),
            ));
        }

        let snap = self.core.telemetry_reader().snapshot();
        let default_clock = self.default_clock_deck(&snap);
        let group_id = self.core.allocate_automation_group_id();

        if args.save_undo_snapshot {
            let prev_session = self.core.get_audition_session().map_err(map_backend_err)?;
            let _ = self
                .core
                .push_automation_undo_entry(AutomationUndoUiEntry {
                    group_id,
                    label: format!("Voice: mixer ramps ({})", args.ramps.len()),
                    prev_audition_session: prev_session,
                    playhead_mode: UndoPlayheadMode::KeepRunningPlayhead,
                })
                .map_err(map_backend_err)?;
        }

        let mut prepared = Vec::with_capacity(args.ramps.len());
        let mut new_curve_segments = Vec::new();

        for ramp in &args.ramps {
            if !ramp.target_value.is_finite() {
                return Err(VoiceError::HostBridge(format!(
                    "non-finite target_value for '{}'",
                    ramp.param
                )));
            }
            let target_deck = ramp.deck.map(DeckId::from);
            let param = parse_voice_automatable_param(target_deck, &ramp.param)?;
            let clock_deck = ramp
                .clock_deck
                .map(DeckId::from)
                .or(target_deck)
                .unwrap_or(default_clock);
            let (when, resolved_start_frame) =
                self.resolve_trigger(ramp.when, clock_deck, ramp.beats, &snap);

            let duration = if let Some(beats) = ramp.duration_beats
                && beats.is_finite()
                && beats > 0.0
            {
                RampDuration::Beats { clock_deck, beats }
            } else if let Some(ms) = ramp.duration_ms
                && ms.is_finite()
                && ms > 0.0
            {
                RampDuration::Millis(ms)
            } else {
                RampDuration::Instant
            };
            let curve = ramp.curve.unwrap_or(RampCurve::SCurve);

            if let (Some(deck), Some(deck_param)) = (param.deck(), param.deck_param()) {
                let deck_tel = match deck {
                    DeckId::A => &snap.deck_a,
                    DeckId::B => &snap.deck_b,
                };
                let (sr, dur_frames) = if let Ok(Some(loaded)) = self.core.get_loaded_deck(deck) {
                    let df = resolve_ramp_duration_frames(
                        &loaded.track_data,
                        resolved_start_frame,
                        duration,
                        deck_tel.playback_rate,
                    );
                    (loaded.track_data.sample_rate_hz().max(44_100), df)
                } else {
                    (deck_tel.sample_rate_hz.max(44_100), 0)
                };
                let end_frame = resolved_start_frame.saturating_add(dur_frames);
                let start_ms = frame_to_ms_u32(resolved_start_frame, sr);
                let end_ms = frame_to_ms_u32(end_frame, sr).max(start_ms);
                let start_value = ramp
                    .start_value
                    .unwrap_or_else(|| read_live_deck_param(deck_tel, deck_param));

                new_curve_segments.push(AutomationCurveSegmentDto {
                    group_id,
                    deck: deck.into(),
                    param: deck_param.into(),
                    start_frame: resolved_start_frame,
                    end_frame,
                    start_ms,
                    end_ms,
                    start_value,
                    end_value: ramp.target_value,
                    kill_start: false,
                    kill_end: false,
                    curve: curve.into(),
                    visual_state: if matches!(when, TriggerWhen::Immediate) {
                        CurveVisualStateDto::Active
                    } else {
                        CurveVisualStateDto::GhostPending
                    },
                    milestone_label: Some("VOICE RAMP".to_owned()),
                });
            }

            prepared.push((
                param,
                ramp.start_value,
                ramp.target_value,
                when,
                duration,
                curve,
            ));
        }

        self.core
            .with_audio_handle(|h| {
                h.begin_automation_group(group_id, args.save_undo_snapshot)?;
                for (param, start_value, target_value, when, duration, curve) in &prepared {
                    h.schedule_ramp(
                        group_id,
                        *param,
                        *start_value,
                        *target_value,
                        *when,
                        *duration,
                        *curve,
                    )?;
                }
                Ok(())
            })
            .map_err(map_backend_err)?;

        // Update active AuditionSessionState and emit AuditionStateEvent so WebGL2 ghost curves
        // stay aligned with voice-scheduled ramps.
        if let Ok(Some(mut session)) = self.core.get_audition_session() {
            session.automation_group_id = group_id;
            session.status = AuditionStatusDto::Playing;
            for seg in new_curve_segments {
                match seg.deck {
                    DeckIdDto::A => session.curves_a.push(seg),
                    DeckIdDto::B => session.curves_b.push(seg),
                }
            }
            let dto = session.to_dto();
            let _ = self.core.set_audition_session(Some(session));
            self.core
                .push_audition_event(AuditionStateEvent::SessionUpdated {
                    session: Box::new(dto),
                });
        }

        tracing::info!(
            group_id,
            ramp_count = prepared.len(),
            save_undo_snapshot = args.save_undo_snapshot,
            "voice tool scheduled mixer ramps"
        );

        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!("Armed {} mixer ramp(s) (group {group_id})", prepared.len()),
            group_id: Some(group_id),
            details: json!({
                "ramp_count": prepared.len(),
                "group_id": group_id,
                "save_undo_snapshot": args.save_undo_snapshot,
            }),
        })
    }

    fn schedule_deck_loop(
        &self,
        args: ScheduleDeckLoopArgs,
    ) -> opendj_voice::Result<VoiceToolOutcome> {
        let deck = DeckId::from(args.deck);
        let snap = self.core.telemetry_reader().snapshot();
        let (when, resolved_frame) = self.resolve_trigger(args.when, deck, None, &snap);
        let group_id = self.core.allocate_automation_group_id();

        let (action, desc) = match args.action {
            LoopToolAction::EngageBeatLoop => {
                let beats = args.beats.unwrap_or(8.0);
                let fraction = beats_to_loop_fraction(beats);
                (
                    ScheduledAction::TriggerBeatLoop { deck, fraction },
                    format!("{beats}-beat loop on Deck {deck:?}"),
                )
            }
            LoopToolAction::ExitLoop => (
                ScheduledAction::ExitLoop { deck },
                format!("exit loop on Deck {deck:?}"),
            ),
            LoopToolAction::HalveLoop => (
                ScheduledAction::HalveLoop { deck },
                format!("halve loop on Deck {deck:?}"),
            ),
            LoopToolAction::DoubleLoop => (
                ScheduledAction::DoubleLoop { deck },
                format!("double loop on Deck {deck:?}"),
            ),
        };

        let prev_session = self.core.get_audition_session().map_err(map_backend_err)?;
        let _ = self
            .core
            .push_automation_undo_entry(AutomationUndoUiEntry {
                group_id,
                label: format!("Voice: {desc}"),
                prev_audition_session: prev_session,
                playhead_mode: UndoPlayheadMode::KeepRunningPlayhead,
            })
            .map_err(map_backend_err)?;

        self.core
            .with_audio_handle(|h| {
                h.begin_automation_group(group_id, true)?;
                h.schedule_action(group_id, action, when)?;
                Ok(())
            })
            .map_err(map_backend_err)?;

        tracing::info!(group_id, ?deck, action = ?args.action, resolved_frame, "voice tool scheduled deck loop");

        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!("Scheduled {desc}"),
            group_id: Some(group_id),
            details: json!({
                "deck": args.deck,
                "action": args.action,
                "resolved_frame": resolved_frame,
            }),
        })
    }

    #[allow(clippy::too_many_lines)]
    fn sync_and_cue_deck(
        &self,
        args: SyncAndCueDeckArgs,
    ) -> opendj_voice::Result<VoiceToolOutcome> {
        let follower = DeckId::from(args.follower);
        let leader = DeckId::from(args.leader);
        if follower == leader {
            return Err(VoiceError::HostBridge(
                "follower and leader decks must be different".to_owned(),
            ));
        }
        if let Some(slot) = args.hot_cue_slot
            && slot > 15
        {
            return Err(VoiceError::HostBridge(format!(
                "hot_cue_slot {slot} out of range 0..=15"
            )));
        }

        let snap = self.core.telemetry_reader().snapshot();
        let clock_deck = if self.core.get_loaded_deck(leader).ok().flatten().is_some() {
            leader
        } else {
            follower
        };
        let (when, resolved_frame) = self.resolve_trigger(args.when, clock_deck, None, &snap);
        let seek_frame = args
            .seek_bar
            .map(|bar| self.resolve_bar_frame(follower, bar))
            .transpose()?;

        let group_id = self.core.allocate_automation_group_id();
        let prev_session = self.core.get_audition_session().map_err(map_backend_err)?;
        let _ = self
            .core
            .push_automation_undo_entry(AutomationUndoUiEntry {
                group_id,
                label: format!("Voice: sync Deck {follower:?} to {leader:?}"),
                prev_audition_session: prev_session,
                playhead_mode: UndoPlayheadMode::KeepRunningPlayhead,
            })
            .map_err(map_backend_err)?;

        self.core
            .with_audio_handle(|h| {
                h.begin_automation_group(group_id, true)?;
                if let Some(frame) = seek_frame {
                    h.schedule_action(
                        group_id,
                        ScheduledAction::SeekFrame {
                            deck: follower,
                            frame,
                        },
                        when,
                    )?;
                }
                if let Some(slot) = args.hot_cue_slot {
                    h.schedule_action(
                        group_id,
                        ScheduledAction::TriggerHotCue {
                            deck: follower,
                            slot,
                        },
                        when,
                    )?;
                }
                h.schedule_action(
                    group_id,
                    ScheduledAction::SyncPhaseAndBpm {
                        follower,
                        leader,
                        align_downbeat: args.align_downbeat,
                        lock_sync: args.lock_sync,
                    },
                    when,
                )?;
                match args.play {
                    Some(true) => {
                        h.schedule_action(
                            group_id,
                            ScheduledAction::Play { deck: follower },
                            when,
                        )?;
                    }
                    Some(false) => {
                        h.schedule_action(
                            group_id,
                            ScheduledAction::Pause { deck: follower },
                            when,
                        )?;
                    }
                    None => {}
                }
                Ok(())
            })
            .map_err(map_backend_err)?;

        tracing::info!(
            group_id,
            ?follower,
            ?leader,
            ?seek_frame,
            hot_cue_slot = ?args.hot_cue_slot,
            play = ?args.play,
            resolved_frame,
            "voice tool synced and cued deck"
        );

        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!("Scheduled phase sync of Deck {follower:?} to Deck {leader:?}"),
            group_id: Some(group_id),
            details: json!({
                "follower": args.follower,
                "leader": args.leader,
                "seek_frame": seek_frame,
                "hot_cue_slot": args.hot_cue_slot,
                "play": args.play,
            }),
        })
    }

    fn set_key_lock_and_tempo(
        &self,
        args: SetKeyLockAndTempoArgs,
    ) -> opendj_voice::Result<VoiceToolOutcome> {
        let deck = DeckId::from(args.deck);
        if args.key_lock.is_none() && args.target_bpm.is_none() {
            return Err(VoiceError::HostBridge(
                "set_key_lock_and_tempo requires key_lock and/or target_bpm".to_owned(),
            ));
        }

        let snap = self.core.telemetry_reader().snapshot();
        let (when, _) = self.resolve_trigger(args.when, deck, None, &snap);
        let deck_tel = match deck {
            DeckId::A => &snap.deck_a,
            DeckId::B => &snap.deck_b,
        };

        let target_ratio = if let Some(target_bpm) = args.target_bpm {
            if !target_bpm.is_finite() || !(20.0..=300.0).contains(&target_bpm) {
                return Err(VoiceError::HostBridge(format!(
                    "target_bpm {target_bpm} out of range 20..=300"
                )));
            }
            let original_bpm = if deck_tel.original_bpm_x100 > 0 {
                f32::from(deck_tel.original_bpm_x100) / 100.0
            } else {
                self.core
                    .get_loaded_deck(deck)
                    .ok()
                    .flatten()
                    .map(|e| e.track_data.original_bpm_x100)
                    .filter(|&v| v > 0)
                    .map_or(128.0, |v| f32::from(v) / 100.0)
            };
            Some((target_bpm / original_bpm.max(20.0)).clamp(0.5, 2.0))
        } else {
            None
        };

        let group_id = self.core.allocate_automation_group_id();
        let prev_session = self.core.get_audition_session().map_err(map_backend_err)?;
        let _ = self
            .core
            .push_automation_undo_entry(AutomationUndoUiEntry {
                group_id,
                label: format!("Voice: tempo/key-lock Deck {deck:?}"),
                prev_audition_session: prev_session,
                playhead_mode: UndoPlayheadMode::KeepRunningPlayhead,
            })
            .map_err(map_backend_err)?;

        let duration = match args.glide_beats {
            Some(beats) if beats.is_finite() && beats > 0.0 => RampDuration::Beats {
                clock_deck: deck,
                beats,
            },
            _ => RampDuration::Instant,
        };

        self.core
            .with_audio_handle(|h| {
                h.begin_automation_group(group_id, true)?;
                if let Some(enabled) = args.key_lock {
                    h.schedule_action(
                        group_id,
                        ScheduledAction::SetKeyLock { deck, enabled },
                        when,
                    )?;
                }
                if let Some(ratio) = target_ratio {
                    h.schedule_ramp(
                        group_id,
                        AutomatableParam::DeckPitchRatio(deck),
                        None,
                        ratio,
                        when,
                        duration,
                        RampCurve::SCurve,
                    )?;
                }
                Ok(())
            })
            .map_err(map_backend_err)?;

        tracing::info!(
            group_id,
            ?deck,
            key_lock = ?args.key_lock,
            target_bpm = ?args.target_bpm,
            ?target_ratio,
            glide_beats = ?args.glide_beats,
            "voice tool updated key lock / tempo"
        );

        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!("Updated Key Lock / tempo on Deck {deck:?}"),
            group_id: Some(group_id),
            details: json!({
                "deck": args.deck,
                "key_lock": args.key_lock,
                "target_bpm": args.target_bpm,
                "target_ratio": target_ratio,
                "glide_beats": args.glide_beats,
            }),
        })
    }

    fn replay_audition_blend(
        &self,
        args: ReplayAuditionBlendArgs,
    ) -> opendj_voice::Result<ReplayAuditionResult> {
        let rewound_bars = args
            .rewind_bars
            .clamp(MIN_REPLAY_REWIND_BARS, MAX_REPLAY_REWIND_BARS);
        let dto = rewind_audition_blend_with_handles(
            &self.core,
            Some(u16::from(rewound_bars)),
            args.rearm_automation,
        )
        .map_err(map_backend_err)?;

        self.core
            .push_audition_event(AuditionStateEvent::SessionUpdated {
                session: Box::new(dto.clone()),
            });

        let curves_rearmed = dto.curves_a.len() + dto.curves_b.len();
        let rearmed_group_id = (dto.automation_group_id != 0).then_some(dto.automation_group_id);

        tracing::info!(
            rewound_bars,
            rearm_automation = args.rearm_automation,
            ?rearmed_group_id,
            curves_rearmed,
            deck_a_frame = dto.deck_a_pre_roll_frame,
            deck_b_frame = dto.deck_b_mix_in_frame,
            "voice tool replayed audition blend"
        );

        Ok(ReplayAuditionResult {
            rewound_bars,
            deck_a_frame: dto.deck_a_pre_roll_frame,
            deck_b_frame: dto.deck_b_mix_in_frame,
            rearmed_group_id,
            curves_rearmed,
            summary: format!(
                "Rewound audition {rewound_bars} bars before mix-out ({curves_rearmed} curves ready)"
            ),
        })
    }

    fn apply_transition_recipe(
        &self,
        args: ApplyTransitionRecipeArgs,
    ) -> opendj_voice::Result<VoiceToolOutcome> {
        let dto = if let Some(session) =
            self.core.get_audition_session().map_err(map_backend_err)?
        {
            let mut updated_recipe = session.recipe.clone();
            apply_voice_recipe_overrides(&mut updated_recipe, &args);
            update_audition_recipe_with_handles(&self.core, &updated_recipe)
                .map_err(map_backend_err)?
        } else {
            let deck_a = self
                .core
                .get_loaded_deck(DeckId::A)
                .map_err(map_backend_err)?
                .ok_or_else(|| {
                    VoiceError::HostBridge(
                        "load tracks on Deck A & Deck B or start an audition before applying a recipe"
                            .to_owned(),
                    )
                })?;
            let deck_b = self
                .core
                .get_loaded_deck(DeckId::B)
                .map_err(map_backend_err)?
                .ok_or_else(|| {
                    VoiceError::HostBridge(
                        "load tracks on Deck A & Deck B or start an audition before applying a recipe"
                            .to_owned(),
                    )
                })?;

            let preview = compute_transition_preview_with_handles(
                &self.core,
                &TransitionPreviewRequestDto {
                    track_a_id: deck_a.db_track_id,
                    track_b_id: deck_b.db_track_id,
                    target_bpm: None,
                    style_profile_id: None,
                    recipe_override: None,
                },
            )
            .map_err(map_backend_err)?;

            let mut recipe = preview.active_recipe;
            apply_voice_recipe_overrides(&mut recipe, &args);

            let staged = stage_audition_blend_with_handles(
                &self.core,
                &crate::dto::StageAuditionRequestDto {
                    track_a_id: deck_a.db_track_id,
                    track_b_id: deck_b.db_track_id,
                    recipe,
                    pre_roll_bars: 4,
                    style_profile_id: Some(preview.style_profile_id),
                },
            )
            .map_err(map_backend_err)?;

            if matches!(args.when, VoiceTriggerSpec::Immediate) {
                play_audition_blend_with_handles(&self.core).map_err(map_backend_err)?
            } else {
                staged
            }
        };

        self.core
            .push_audition_event(AuditionStateEvent::SessionUpdated {
                session: Box::new(dto.clone()),
            });

        let lint_count = dto.diagnostics.len();
        tracing::info!(
            archetype = %args.archetype,
            blend_bars = dto.recipe.blend_bars,
            group_id = dto.automation_group_id,
            lint_count,
            "voice tool applied transition recipe"
        );

        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!(
                "Applied {} ({}-bar overlap, {} lint item(s))",
                args.archetype, dto.recipe.blend_bars, lint_count
            ),
            group_id: (dto.automation_group_id != 0).then_some(dto.automation_group_id),
            details: json!({
                "session_id": dto.session_id,
                "archetype": args.archetype,
                "blend_bars": dto.recipe.blend_bars,
                "lint_count": lint_count,
            }),
        })
    }

    #[allow(clippy::too_many_lines)]
    fn save_blend_and_bake_cues(
        &self,
        args: SaveBlendAndBakeCuesArgs,
    ) -> opendj_voice::Result<BakeOutcome> {
        let target = if self
            .core
            .get_audition_session()
            .map_err(map_backend_err)?
            .is_some()
        {
            BakeCuesTargetDto::AuditionCurrent
        } else {
            let deck_a = self
                .core
                .get_loaded_deck(DeckId::A)
                .map_err(map_backend_err)?
                .ok_or_else(|| {
                    VoiceError::HostBridge(
                        "no active audition blend or loaded Deck A/B pair to bake cues from"
                            .to_owned(),
                    )
                })?;
            let deck_b = self
                .core
                .get_loaded_deck(DeckId::B)
                .map_err(map_backend_err)?
                .ok_or_else(|| {
                    VoiceError::HostBridge(
                        "no active audition blend or loaded Deck A/B pair to bake cues from"
                            .to_owned(),
                    )
                })?;
            let preview = compute_transition_preview_with_handles(
                &self.core,
                &TransitionPreviewRequestDto {
                    track_a_id: deck_a.db_track_id,
                    track_b_id: deck_b.db_track_id,
                    target_bpm: None,
                    style_profile_id: None,
                    recipe_override: None,
                },
            )
            .map_err(map_backend_err)?;
            BakeCuesTargetDto::TransitionPair {
                track_a_id: deck_a.db_track_id,
                track_b_id: deck_b.db_track_id,
                recipe: preview.active_recipe,
            }
        };

        let (preview_dto, report) = preview_bake_cues_detailed_with_handles(
            &self.core,
            &BakeCuesRequestDto {
                target,
                hardware_profile: args.target_hardware.into(),
            },
        )
        .map_err(map_backend_err)?;

        let mut conflicts = Vec::new();
        for (track_plan, track_report) in preview_dto.tracks.iter().zip(&report.tracks) {
            let track_label = format!("{} — {}", track_plan.artist, track_plan.title);
            for item in &track_report.items {
                if let Some(summary) =
                    bake_item_status_to_conflict(&track_label, &item.proposed.comment, &item.status)
                {
                    conflicts.push(summary);
                }
            }
        }

        // Strict safety invariant: ANY hardware cue collision pauses with ZERO writes and keeps
        // the PendingBakePreview registered in AppState so the Bake Cues modal can resolve it!
        if !conflicts.is_empty() {
            let preview_id = preview_dto.preview_id.clone();
            if let Ok(mut slot) = self.last_bake_preview.lock() {
                *slot = Some((preview_id.clone(), preview_dto));
            }
            let summary = format!(
                "Paused cue bake: {} collision(s) detected on {}; resolve in Bake Cues modal (preview_id: {preview_id})",
                conflicts.len(),
                args.target_hardware
            );
            tracing::warn!(
                preview_id = %preview_id,
                conflict_count = conflicts.len(),
                profile = %args.target_hardware,
                "voice cue bake paused on hardware collision (zero cues written)"
            );
            return Ok(BakeOutcome::ConfirmationRequired {
                conflicts,
                preview: Some(report),
                summary,
            });
        }

        // Zero collisions: apply all proposed cues cleanly into global track cues!
        let confirmed = confirm_bake_cues_with_handles(
            &self.core,
            &ConfirmBakeCuesRequestDto {
                preview_id: preview_dto.preview_id,
                resolutions: Vec::new(),
            },
        )
        .map_err(map_backend_err)?;

        let label_suffix = args
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(String::new, |l| format!(" ('{l}')"));
        let summary = format!(
            "Baked {} cue(s) across {} track(s) for {}{label_suffix}",
            confirmed.cues_written,
            confirmed.updated_track_ids.len(),
            args.target_hardware
        );

        tracing::info!(
            cues_written = confirmed.cues_written,
            updated_tracks = confirmed.updated_track_ids.len(),
            profile = %args.target_hardware,
            "voice tool baked cues cleanly with zero collisions"
        );

        Ok(BakeOutcome::Applied {
            baked_cue_count: confirmed.cues_written as usize,
            summary,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn suggest_next_tracks(
        &self,
        args: SuggestNextTracksArgs,
    ) -> opendj_voice::Result<SuggestNextTracksResult> {
        let snap = self.core.telemetry_reader().snapshot();
        let active_deck = self.default_clock_deck(&snap);

        let (current_track_id, active_bpm_opt, key_lock) =
            if let Ok(Some(loaded)) = self.core.get_loaded_deck(active_deck) {
                let deck_tel = match active_deck {
                    DeckId::A => &snap.deck_a,
                    DeckId::B => &snap.deck_b,
                };
                let bpm = (deck_tel.effective_bpm_x100 > 0)
                    .then(|| f32::from(deck_tel.effective_bpm_x100) / 100.0);
                (loaded.db_track_id, bpm, deck_tel.flags.key_lock)
            } else if let Ok(Some(session)) = self.core.get_audition_session() {
                #[allow(clippy::cast_possible_truncation)]
                (
                    session.track_a_id,
                    Some(session.recipe.target_bpm as f32),
                    session.recipe.key_lock_b,
                )
            } else {
                return Err(VoiceError::HostBridge(
                    "load a track on Deck A or Deck B before asking for next-track suggestions"
                        .to_owned(),
                ));
            };

        let style_id = self
            .core
            .get_audition_session()
            .ok()
            .flatten()
            .map(|s| s.style_profile_id);
        let style = resolve_style_profile(style_id.as_deref())
            .unwrap_or_else(|_| StyleProfile::house_marathon());

        let catalog = load_catalog_from_db(self.core.db())
            .map_err(|err| VoiceError::HostBridge(err.to_string()))?;
        let current = catalog
            .tracks()
            .iter()
            .find(|t| t.track_id == Some(current_track_id))
            .ok_or_else(|| {
                VoiceError::HostBridge(format!(
                    "active track {current_track_id} is not yet analyzed in planner catalog"
                ))
            })?;

        let top_n = args.top_n.unwrap_or(3).clamp(1, 10);
        let pivot_req = PivotRequest {
            active_bpm: active_bpm_opt,
            current_key_lock: key_lock,
            played_tracks: Vec::new(),
            recent_artist_ids: Vec::new(),
            top_n_per_lane: top_n,
            allow_key_lock_off: Some(true),
        };

        let scorer = self.core.semantic_scorer();
        let proposals = propose_next_tracks(&catalog, current, &pivot_req, &style, scorer.as_ref())
            .map_err(|err| VoiceError::HostBridge(err.to_string()))?;

        let mut suggestions = Vec::new();
        for lane_res in &proposals.lanes {
            if let Some(requested_lane) = args.lane
                && lane_res.lane != requested_lane
            {
                continue;
            }
            for cand in lane_res.candidates.iter().take(top_n) {
                let meta = catalog.get_by_uuid(cand.track_uuid);
                let title = meta.map_or_else(|| "Unknown Track".to_owned(), |m| m.title.clone());
                let artist = meta.map_or_else(|| "Unknown Artist".to_owned(), |m| m.artist.clone());
                let bpm = meta.map_or(proposals.active_bpm, |m| m.bpm);
                let camelot_key = cand
                    .dual_mode
                    .best
                    .effective_key
                    .or_else(|| meta.and_then(|m| m.key))
                    .map_or_else(
                        || "—".to_owned(),
                        |k| k.format(KeyNotation::Camelot).to_owned(),
                    );
                suggestions.push(SuggestedTrackBrief {
                    lane: lane_res.lane,
                    title,
                    artist,
                    bpm,
                    camelot_key,
                    score: cand.total_score,
                    reason_tags: cand.reason_tags.clone(),
                });
            }
        }

        let summary = format!(
            "Found {} next-track suggestion(s) from {} ({:.1} BPM)",
            suggestions.len(),
            current.title,
            proposals.active_bpm
        );
        tracing::info!(
            current_track_id,
            lane = ?args.lane,
            suggestions = suggestions.len(),
            elapsed_us = proposals.elapsed_us,
            "voice tool computed Vibe-Pivot next-track suggestions"
        );

        Ok(SuggestNextTracksResult {
            suggestions,
            proposals: Some(proposals),
            summary,
        })
    }

    fn abort_pending_automation(
        &self,
        args: AbortPendingAutomationArgs,
    ) -> opendj_voice::Result<VoiceToolOutcome> {
        // Strict invariant: NEVER cancel VOICE_DUCK_GROUP_ID!
        let target_group = args.group_id.filter(|&id| id != VOICE_DUCK_GROUP_ID);
        let cancelled =
            abort_automation_with_handles(&self.core, target_group).map_err(map_backend_err)?;

        tracing::info!(
            ?target_group,
            cancelled,
            "voice tool aborted pending automation (monitor duck preserved)"
        );

        Ok(VoiceToolOutcome {
            ok: true,
            summary: format!(
                "Aborted {cancelled} pending automation item(s) (monitor duck preserved)"
            ),
            group_id: target_group,
            details: json!({
                "cancelled_count": cancelled,
                "preserve_monitor_duck": true,
            }),
        })
    }

    fn undo_last_action(&self, args: UndoLastActionArgs) -> opendj_voice::Result<VoiceToolOutcome> {
        let playhead_mode = if args.restore_playhead {
            UndoPlayheadMode::RestoreExactFrames
        } else {
            UndoPlayheadMode::KeepRunningPlayhead
        };
        let undone = undo_last_automation_with_handles(&self.core, Some(playhead_mode))
            .map_err(map_backend_err)?;

        let summary = if undone.undone {
            match &undone.label {
                Some(label) => format!("Undid {label} ({} remaining)", undone.remaining_depth),
                None => format!("Undid last action ({} remaining)", undone.remaining_depth),
            }
        } else {
            "Nothing to undo".to_owned()
        };

        tracing::info!(
            undone = undone.undone,
            label = ?undone.label,
            remaining_depth = undone.remaining_depth,
            restore_playhead = args.restore_playhead,
            "voice tool executed atomic undo"
        );

        Ok(VoiceToolOutcome {
            ok: true,
            summary,
            group_id: None,
            details: json!({
                "undone": undone.undone,
                "label": undone.label,
                "remaining_depth": undone.remaining_depth,
                "restore_playhead": args.restore_playhead,
            }),
        })
    }
}

// ============================================================================
// Internal Conversion Helpers
// ============================================================================

#[allow(clippy::needless_pass_by_value)]
fn map_backend_err(err: BackendError) -> VoiceError {
    VoiceError::HostBridge(err.to_string())
}

fn find_active_phrase(
    phrases: &[TrackPhrase],
    beat_index: Option<u32>,
    pos_ms: u32,
) -> Option<&TrackPhrase> {
    if let Some(beat) = beat_index
        && let Some(found) = phrases
            .iter()
            .find(|p| beat >= p.start_beat && beat < p.end_beat)
    {
        return Some(found);
    }
    phrases
        .iter()
        .find(|p| pos_ms >= p.start_ms && pos_ms < p.end_ms)
}

fn parse_voice_automatable_param(
    deck: Option<DeckId>,
    raw_param: &str,
) -> opendj_voice::Result<AutomatableParam> {
    let key = raw_param.trim().to_ascii_lowercase();
    let require_deck = || {
        deck.ok_or_else(|| {
            VoiceError::HostBridge(format!(
                "deck ('a' or 'b') is required for deck parameter '{raw_param}'"
            ))
        })
    };
    match key.as_str() {
        "eq_low" | "eq_low_db" => Ok(AutomatableParam::DeckEqLowDb(require_deck()?)),
        "eq_mid" | "eq_mid_db" => Ok(AutomatableParam::DeckEqMidDb(require_deck()?)),
        "eq_high" | "eq_high_db" => Ok(AutomatableParam::DeckEqHighDb(require_deck()?)),
        "filter" => Ok(AutomatableParam::DeckFilter(require_deck()?)),
        "fader" => Ok(AutomatableParam::DeckFader(require_deck()?)),
        "trim_db" => Ok(AutomatableParam::DeckTrimDb(require_deck()?)),
        "pitch_ratio" => Ok(AutomatableParam::DeckPitchRatio(require_deck()?)),
        "crossfader" => Ok(AutomatableParam::Crossfader),
        "master_gain_db" => Ok(AutomatableParam::MasterGainDb),
        other => Err(VoiceError::HostBridge(format!(
            "unsupported voice ramp parameter '{other}'"
        ))),
    }
}

fn read_live_deck_param(deck: &DeckTelemetry, param: opendj_core::DeckAutomationParam) -> f32 {
    match param {
        opendj_core::DeckAutomationParam::EqLow => deck.eq_low_db,
        opendj_core::DeckAutomationParam::EqMid => deck.eq_mid_db,
        opendj_core::DeckAutomationParam::EqHigh => deck.eq_high_db,
        opendj_core::DeckAutomationParam::Filter => deck.filter_position,
        opendj_core::DeckAutomationParam::Fader => deck.fader,
        opendj_core::DeckAutomationParam::TrimDb => deck.trim_db,
        opendj_core::DeckAutomationParam::PitchRatio => {
            #[allow(clippy::cast_possible_truncation)]
            {
                deck.playback_rate as f32
            }
        }
    }
}

fn frame_to_ms_u32(frame: u64, sample_rate_hz: u32) -> u32 {
    if sample_rate_hz == 0 {
        return 0;
    }
    let ms = u128::from(frame)
        .saturating_mul(1_000)
        .saturating_add(u128::from(sample_rate_hz) / 2)
        / u128::from(sample_rate_hz);
    u32::try_from(ms).unwrap_or(u32::MAX)
}

fn beats_to_loop_fraction(beats: f32) -> LoopFraction {
    if !beats.is_finite() || beats <= 0.0 {
        return LoopFraction {
            numerator: 8,
            denominator: 1,
        };
    }
    if beats < 0.09 {
        LoopFraction {
            numerator: 1,
            denominator: 16,
        }
    } else if beats < 0.18 {
        LoopFraction {
            numerator: 1,
            denominator: 8,
        }
    } else if beats < 0.37 {
        LoopFraction {
            numerator: 1,
            denominator: 4,
        }
    } else if beats < 0.75 {
        LoopFraction {
            numerator: 1,
            denominator: 2,
        }
    } else {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let whole = beats.round().clamp(1.0, 32.0) as u16;
        LoopFraction {
            numerator: whole,
            denominator: 1,
        }
    }
}

fn apply_voice_recipe_overrides(
    recipe: &mut TransitionRecipeDto,
    args: &ApplyTransitionRecipeArgs,
) {
    recipe.archetype = args.archetype.into();
    recipe.transition_mode = args
        .mode
        .unwrap_or_else(|| default_mode_for_archetype(args.archetype))
        .into();
    if let Some(bars) = args.overlap_bars {
        recipe.blend_bars = u16::from(bars.max(1));
        recipe.bass_swap_offset_bars = Some((recipe.blend_bars / 2).max(1));
    }
    recipe.overrides.clear();
    if args.archetype == TransitionArchetype::OutroActiveLoop && recipe.outro_loop_a_bars.is_none()
    {
        recipe.outro_loop_a_bars = Some(4);
    }
}

const fn default_mode_for_archetype(archetype: TransitionArchetype) -> TransitionMode {
    match archetype {
        TransitionArchetype::OutroActiveLoop => TransitionMode::LoopBridge,
        TransitionArchetype::TempoGlideBlend => TransitionMode::TempoGlide,
        TransitionArchetype::BreakdownCut | TransitionArchetype::DropSwap => {
            TransitionMode::BreakdownHardCut
        }
        TransitionArchetype::DoubleDrop => TransitionMode::DoubleDrop,
        TransitionArchetype::QuickCut => TransitionMode::QuickPhraseCut,
        TransitionArchetype::BassSwap
        | TransitionArchetype::VocalMidScoop
        | TransitionArchetype::HpfWashout
        | TransitionArchetype::LpfReveal
        | TransitionArchetype::Custom => TransitionMode::BeatmatchedBlend,
    }
}

fn bake_item_status_to_conflict(
    track_label: &str,
    proposed_cue_comment: &str,
    status: &BakeItemStatus,
) -> Option<BakeConflictSummary> {
    match status {
        BakeItemStatus::Ready => None,
        BakeItemStatus::ActiveLoopCollision {
            existing_in_time_ms,
            existing_comment,
        } => Some(BakeConflictSummary {
            track_label: track_label.to_owned(),
            proposed_cue_comment: proposed_cue_comment.to_owned(),
            conflict_kind: "active_loop_collision".to_owned(),
            existing_in_time_ms: Some(*existing_in_time_ms),
            existing_comment: Some(existing_comment.clone()),
            slot_index: None,
        }),
        BakeItemStatus::HotCueSlotOverwrite {
            slot_index,
            existing_in_time_ms,
            existing_comment,
        } => Some(BakeConflictSummary {
            track_label: track_label.to_owned(),
            proposed_cue_comment: proposed_cue_comment.to_owned(),
            conflict_kind: "hot_cue_slot_overwrite".to_owned(),
            existing_in_time_ms: Some(*existing_in_time_ms),
            existing_comment: Some(existing_comment.clone()),
            slot_index: Some(*slot_index),
        }),
        BakeItemStatus::MemoryCueTimeCollision {
            existing_in_time_ms,
            existing_comment,
        } => Some(BakeConflictSummary {
            track_label: track_label.to_owned(),
            proposed_cue_comment: proposed_cue_comment.to_owned(),
            conflict_kind: "memory_cue_time_collision".to_owned(),
            existing_in_time_ms: Some(*existing_in_time_ms),
            existing_comment: Some(existing_comment.clone()),
            slot_index: None,
        }),
        BakeItemStatus::SlotCapExceeded { .. } => Some(BakeConflictSummary {
            track_label: track_label.to_owned(),
            proposed_cue_comment: proposed_cue_comment.to_owned(),
            conflict_kind: "slot_cap_exceeded".to_owned(),
            existing_in_time_ms: None,
            existing_comment: None,
            slot_index: None,
        }),
        BakeItemStatus::CdjPadOutOfRange { slot_index, .. } => Some(BakeConflictSummary {
            track_label: track_label.to_owned(),
            proposed_cue_comment: proposed_cue_comment.to_owned(),
            conflict_kind: "cdj_pad_out_of_range".to_owned(),
            existing_in_time_ms: None,
            existing_comment: None,
            slot_index: Some(*slot_index),
        }),
    }
}
