//! 8-state Gemini Live `BidiGenerateContent` WebSocket session manager, `x-goog-api-key` header
//! authentication, 45 s proactive idle close + `resumption_handle`, `GoAway` recovery, `2 s`
//! pre-connect PCM ring flushing, live `Spoken`/`SilentVisual` toggle, and [`VoiceHudEvent`] stream.

use std::fmt;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::{SinkExt, StreamExt};
use opendj_ai::{SecretRedactor, SecretStore, TraceSink};
use opendj_audio::{AuxMonitorWriter, DeckId, MasterLoopbackReader};
use opendj_core::{AiProviderKind, AiTraceStatus};
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::net::TcpStream;
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::handshake::client::Request;
use tokio_tungstenite::tungstenite::http::header::{HeaderName, HeaderValue};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use tokio_util::sync::CancellationToken;

use crate::capture::{VoiceAudioSource, VoiceInputOwner};
use crate::config::{
    GEMINI_INPUT_SAMPLE_RATE_HZ, PttDuckPolicy, VOICE_FRAME_BYTES_16K, VOICE_FRAME_MS,
    VOICE_FRAME_SAMPLES_16K, VoiceConfig, VoiceMode, VoiceReplyMode, VoiceSessionState,
    validate_ws_endpoint_no_secrets,
};
use crate::dsp::{
    AntiAliasedDownsampler, BandpassEnergyZcrVad, BiquadHpf100Hz, CubicHermiteUpsampler,
    PreConnectPcmRing, VadEvent, VoiceEchoCanceller, compute_rms, f32_frame_to_pcm16le,
};
use crate::error::{Result, VoiceError};
use crate::protocol::{
    BidiClientMessage, BidiFunctionCall, BidiServerMessage, GEMINI_OUTPUT_AUDIO_MIME_PREFIX,
    build_activity_end, build_activity_start, build_audio_chunk_message, build_setup_message,
    build_telemetry_client_content, build_text_turn_client_content, build_tool_response_message,
    decode_inline_audio_base64,
};
use crate::tools::{
    BakeConflictSummary, VoiceHostBridge, build_telemetry_context_snapshot, dispatch_voice_tool,
};
use crate::trace::{ActiveVoiceTurnTrace, VoiceTraceRecorder};

/// Canonical HTTP header used for Gemini Live API authentication (NEVER passed in URL query).
pub const GEMINI_API_KEY_HEADER: &str = "x-goog-api-key";

/// Default broadcast capacity for [`VoiceHudEvent`] subscribers.
const HUD_EVENT_CHANNEL_CAPACITY: usize = 256;

/// Live HUD and telemetry events emitted by the voice session actor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VoiceHudEvent {
    /// Session transitioned between states in the 8-state machine.
    StateChanged {
        /// Previous state.
        from: VoiceSessionState,
        /// New state.
        to: VoiceSessionState,
        /// Concise transition reason.
        reason: String,
    },
    /// User speech input transcription fragment from Gemini Live.
    InputTranscript {
        /// Owning `ai_traces.trace_id`.
        trace_id: String,
        /// Redacted transcript fragment.
        text: String,
        /// Whether this segment is finalized.
        finished: bool,
    },
    /// Model spoken output transcription fragment from Gemini Live.
    OutputTranscript {
        /// Owning `ai_traces.trace_id`.
        trace_id: String,
        /// Redacted transcript fragment.
        text: String,
        /// Whether this segment is finalized.
        finished: bool,
    },
    /// A `NON_BLOCKING` voice tool call completed.
    ToolCalled {
        /// Owning `ai_traces.trace_id`.
        trace_id: String,
        /// Server-assigned tool call ID.
        call_id: String,
        /// Canonical tool name.
        name: String,
        /// Whether tool execution succeeded.
        ok: bool,
        /// Concise DJ summary.
        summary: String,
    },
    /// `save_blend_and_bake_cues` detected an Active Loop or CDJ Hot Cue collision and paused
    /// without overwriting; the desktop UI should open `BakeCuesModal`.
    BakeConfirmationRequired {
        /// Owning `ai_traces.trace_id`.
        trace_id: String,
        /// Blocking hardware collisions.
        conflicts: Vec<BakeConflictSummary>,
        /// Optional full `opendj-planner` preview report.
        preview: Option<opendj_planner::BakePreviewReport>,
        /// Concise DJ warning summary.
        summary: String,
    },
    /// User interrupted an active spoken reply (`FlushAuxMonitor` invoked).
    BargeIn {
        /// Interrupted turn trace ID, if any.
        trace_id: Option<String>,
    },
    /// Session closed proactively after `idle_close_secs` (`45 s` default) while preserving
    /// `resumption_handle`.
    IdleClosed {
        /// Whether a valid `resumption_handle` was retained for next PTT-down.
        resumption_handle_saved: bool,
    },
    /// Server sent a `GoAway` drain notice; seamless reconnect initiated.
    GoAwayReceived {
        /// Optional server-reported time left before disconnect.
        time_left: Option<String>,
        /// Whether automatic reconnection has been initiated.
        reconnecting: bool,
    },
    /// WebSocket reconnected cleanly after `GoAway`, idle close, or transport reset.
    Reconnected {
        /// Whether a `resumption_handle` was sent in the new `setup` handshake.
        resumed: bool,
    },
    /// Live reply mode changed (`Spoken` <-> `SilentVisual`) with ZERO reconnect.
    ReplyModeChanged {
        /// Active reply mode.
        reply_mode: VoiceReplyMode,
    },
    /// Studio monitor duck policy updated.
    DuckPolicyChanged {
        /// Active PTT duck policy.
        duck_policy: PttDuckPolicy,
    },
    /// Voice activation mode updated (`Ptt` <-> `HandsFree`).
    ModeChanged {
        /// Active voice mode.
        mode: VoiceMode,
    },
    /// Voice turn settled and was persisted into SQLite `V3` (`ai_traces` + `ai_trace_spans`).
    TurnCompleted {
        /// Persisted `ai_traces.trace_id`.
        trace_id: String,
        /// Terminal trace status.
        status: AiTraceStatus,
        /// End-to-end turn latency in milliseconds.
        latency_ms: u64,
    },
    /// Redacted non-fatal or transport error surfaced to the Voice HUD.
    Error {
        /// Redacted error message (never contains API keys).
        message: String,
    },
}

/// Snapshot of runtime counters for diagnostics and integration verification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceSessionStats {
    /// Total WebSocket connections established (initial + reconnects).
    pub connect_count: u64,
    /// Number of seamless reconnects triggered by `GoAway` or transport recovery.
    pub go_away_reconnect_count: u64,
    /// Number of proactive idle closes (`45 s` default).
    pub idle_close_count: u64,
    /// Total `20 ms` PCM16LE audio frames transmitted over WebSocket.
    pub audio_frames_sent: u64,
    /// Total `20 ms` frames flushed from [`PreConnectPcmRing`].
    pub preconnect_frames_flushed: u64,
    /// Total mono `f32` samples written to [`AuxMonitorWriter`] in `Spoken` mode.
    pub aux_frames_written: u64,
    /// Total server audio chunks intentionally dropped in `SilentVisual` mode.
    pub silent_audio_chunks_dropped: u64,
    /// Whether a server `sessionResumptionUpdate.newHandle` is currently stored.
    pub has_resumption_handle: bool,
}

/// Dependencies required to start a [`VoiceSessionHandle`].
pub struct VoiceSessionDeps {
    /// Session runtime configuration (model, endpoint, ducking, VAD, idle timeout, reply mode).
    pub config: VoiceConfig,
    /// Explicit Gemini API key (`Some`) OR resolved lazily via `secret_store` (`None`).
    pub api_key: Option<SecretString>,
    /// Optional credential store queried for [`AiProviderKind::Gemini`] when `api_key` is `None`.
    pub secret_store: Option<Arc<dyn SecretStore>>,
    /// Host bridge executing monitor ducking, barge-in flush, and all 10 `NON_BLOCKING` tools.
    pub host_bridge: Arc<dyn VoiceHostBridge>,
    /// Optional custom or mock [`VoiceAudioSource`]. When `None`, uses lazy `cpal 0.18` capture
    /// (when `audio-input` feature is enabled) or runs text/push-only without hardware mic.
    pub audio_source: Option<Box<dyn VoiceAudioSource>>,
    /// Optional post-limiter stereo master loopback reader feeding `sonora-aec3`.
    pub loopback_reader: Option<MasterLoopbackReader>,
    /// Optional pre-limiter mono aux monitor writer receiving upsampled `24 kHz` replies.
    pub aux_monitor_writer: Option<AuxMonitorWriter>,
    /// Unified SQLite `V3` (or in-memory) AI trace sink (`source = 'voice'`).
    pub trace_sink: Arc<dyn TraceSink>,
    /// Defense-in-depth secret redactor (automatically registers the resolved Gemini API key).
    pub redactor: SecretRedactor,
    /// Optional owning `set_plans.id` linked into persisted `ai_traces.plan_id`.
    pub plan_id: Option<String>,
}

impl fmt::Debug for VoiceSessionDeps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoiceSessionDeps")
            .field("config", &self.config)
            .field("has_api_key", &self.api_key.is_some())
            .field("has_secret_store", &self.secret_store.is_some())
            .field("has_audio_source", &self.audio_source.is_some())
            .field("has_loopback_reader", &self.loopback_reader.is_some())
            .field("has_aux_monitor_writer", &self.aux_monitor_writer.is_some())
            .field("plan_id", &self.plan_id)
            .finish_non_exhaustive()
    }
}

/// Builds the Gemini Live WebSocket handshake HTTP [`Request`], attaching authentication strictly
/// via the **`x-goog-api-key`** HTTP header and rejecting any credentials in the URL.
///
/// # Errors
/// Returns [`VoiceError::Protocol`] if `endpoint` fails hygiene validation or if the API key is
/// empty/invalid for an HTTP header value.
pub fn build_ws_request(endpoint: &str, api_key: &SecretString) -> Result<Request> {
    validate_ws_endpoint_no_secrets(endpoint)?;
    let raw_key = api_key.expose_secret().trim();
    if raw_key.is_empty() {
        return Err(VoiceError::MissingApiKey);
    }

    let mut request = endpoint
        .into_client_request()
        .map_err(|err| VoiceError::Protocol(format!("invalid WebSocket request URI: {err}")))?;

    // Double-check the parsed URI query never contains the key.
    if let Some(query) = request.uri().query()
        && query.contains(raw_key)
    {
        return Err(VoiceError::Protocol(
            "API key must never appear in WebSocket URL query string".to_owned(),
        ));
    }

    let header_value = HeaderValue::from_str(raw_key).map_err(|_| {
        VoiceError::Protocol("Gemini API key contains invalid HTTP header bytes".to_owned())
    })?;
    request
        .headers_mut()
        .insert(HeaderName::from_static(GEMINI_API_KEY_HEADER), header_value);

    Ok(request)
}

enum SessionCommand {
    PttDown,
    PttUp,
    SetMode(VoiceMode),
    SetDuckPolicy(PttDuckPolicy),
    SetReplyMode(VoiceReplyMode),
    SendTextTurn(String),
    ConnectNow,
    Stop(oneshot::Sender<()>),
}

/// Reclaimed RT audio engine voice rings returned by [`VoiceSessionHandle::stop_and_reclaim`].
type ReclaimedAudioRings = (Option<MasterLoopbackReader>, Option<AuxMonitorWriter>);

/// Async handle controlling a live Gemini Live set-prep voice session actor.
pub struct VoiceSessionHandle {
    cmd_tx: mpsc::UnboundedSender<SessionCommand>,
    state_rx: watch::Receiver<VoiceSessionState>,
    event_tx: broadcast::Sender<VoiceHudEvent>,
    stats: Arc<Mutex<VoiceSessionStats>>,
    mic_level_bits: Arc<AtomicU32>,
    cancel: CancellationToken,
    task: Mutex<Option<JoinHandle<ReclaimedAudioRings>>>,
}

impl fmt::Debug for VoiceSessionHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VoiceSessionHandle")
            .field("state", &self.state())
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl VoiceSessionHandle {
    /// Validates configuration, resolves the Gemini API key, initializes DSP/capture owners, and
    /// spawns the 8-state voice session actor (starting cleanly in [`VoiceSessionState::Idle`]
    /// with the microphone closed!).
    ///
    /// # Errors
    /// Returns [`VoiceError::MissingApiKey`], [`VoiceError::Protocol`], [`VoiceError::Dsp`], or
    /// [`VoiceError::AudioInput`] if startup invariants fail.
    pub fn start(deps: VoiceSessionDeps) -> Result<Self> {
        Self::start_with_input_device(deps, None)
    }

    /// Starts a voice session identically to [`Self::start`], optionally pinning the lazy `cpal`
    /// microphone stream to a specific host input device name when `audio_source` is `None`.
    ///
    /// # Errors
    /// Returns [`VoiceError::MissingApiKey`], [`VoiceError::Protocol`], [`VoiceError::Dsp`], or
    /// [`VoiceError::AudioInput`] if startup invariants fail.
    pub fn start_with_input_device(
        deps: VoiceSessionDeps,
        input_device_name: Option<String>,
    ) -> Result<Self> {
        deps.config.validate()?;

        let api_key = resolve_api_key(deps.api_key, deps.secret_store.as_deref())?;
        deps.redactor.register(&api_key);

        let input_owner = build_input_owner(deps.audio_source, input_device_name)?;
        let initial_input_sr = input_owner
            .as_ref()
            .map_or(GEMINI_INPUT_SAMPLE_RATE_HZ, VoiceInputOwner::sample_rate_hz);

        let far_end_sr = deps.loopback_reader.as_ref().map_or(
            GEMINI_INPUT_SAMPLE_RATE_HZ,
            MasterLoopbackReader::sample_rate_hz,
        );
        let aec_bypass = deps.config.duck_policy == PttDuckPolicy::OffHeadphones;
        let aec = VoiceEchoCanceller::new(far_end_sr, aec_bypass)?;

        let out_sr = deps
            .aux_monitor_writer
            .as_ref()
            .map_or(48_000, AuxMonitorWriter::sample_rate_hz);
        let upsampler = CubicHermiteUpsampler::new(out_sr)?;

        let hpf = BiquadHpf100Hz::new(initial_input_sr);
        let downsampler = AntiAliasedDownsampler::new(initial_input_sr)?;
        let vad =
            BandpassEnergyZcrVad::new(deps.config.vad_preroll_ms, deps.config.vad_hangover_ms);
        let preconnect_ring = PreConnectPcmRing::new(deps.config.preconnect_ring_capacity_frames());

        let trace_recorder = VoiceTraceRecorder::new(
            deps.trace_sink,
            deps.redactor.clone(),
            deps.config.model.clone(),
            deps.plan_id,
            deps.config.allow_debug_pcm_trace,
        );

        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (state_tx, state_rx) = watch::channel(VoiceSessionState::Idle);
        let (event_tx, _) = broadcast::channel(HUD_EVENT_CHANNEL_CAPACITY);
        let stats = Arc::new(Mutex::new(VoiceSessionStats::default()));
        let mic_level_bits = Arc::new(AtomicU32::new(0.0_f32.to_bits()));
        let cancel = CancellationToken::new();

        let actor = VoiceSessionActor {
            config: deps.config,
            api_key,
            redactor: deps.redactor,
            host_bridge: deps.host_bridge,
            input_owner,
            loopback_reader: deps.loopback_reader,
            aux_monitor_writer: deps.aux_monitor_writer,
            trace_recorder,
            hpf,
            downsampler,
            aec,
            vad,
            upsampler,
            preconnect_ring,
            cmd_rx,
            state_tx,
            event_tx: event_tx.clone(),
            stats: Arc::clone(&stats),
            mic_level_bits: Arc::clone(&mic_level_bits),
            cancel: cancel.clone(),
            state: VoiceSessionState::Idle,
            ws_stream: None,
            connect_rx: None,
            resumption_handle: None,
            idle_deadline: None,
            ptt_active: false,
            pending_ptt_start: false,
            pending_ptt_released_before_ready: false,
            hands_free_speech_active: false,
            monitor_ducked: false,
            paused_decks: Vec::new(),
            active_turn: None,
            pending_text_turn: None,
            pending_idle_resumed: false,
            pending_go_away_resumed: false,
            is_reconnecting_after_go_away: false,
        };

        let task = tokio::spawn(actor.run());

        Ok(Self {
            cmd_tx,
            state_rx,
            event_tx,
            stats,
            mic_level_bits,
            cancel,
            task: Mutex::new(Some(task)),
        })
    }

    /// Triggers Push-To-Talk press (applies `PttDuckPolicy`, flushes aux monitor on barge-in,
    /// buffers in `PreConnectPcmRing` if connecting, sends telemetry snapshot + `activityStart`).
    ///
    /// # Errors
    /// Returns [`VoiceError::Cancelled`] if the session actor has stopped.
    pub fn ptt_down(&self) -> Result<()> {
        self.cmd_tx
            .send(SessionCommand::PttDown)
            .map_err(|_| VoiceError::Cancelled)
    }

    /// Triggers Push-To-Talk release (sends `activityEnd`, smoothly restores monitor ducking).
    ///
    /// # Errors
    /// Returns [`VoiceError::Cancelled`] if the session actor has stopped.
    pub fn ptt_up(&self) -> Result<()> {
        self.cmd_tx
            .send(SessionCommand::PttUp)
            .map_err(|_| VoiceError::Cancelled)
    }

    /// Switches between [`VoiceMode::Ptt`] and [`VoiceMode::HandsFree`] live.
    ///
    /// # Errors
    /// Returns [`VoiceError::Cancelled`] if the session actor has stopped.
    pub fn set_mode(&self, mode: VoiceMode) -> Result<()> {
        self.cmd_tx
            .send(SessionCommand::SetMode(mode))
            .map_err(|_| VoiceError::Cancelled)
    }

    /// Switches [`PttDuckPolicy`] (`Duck15db` / `PauseDecks` / `OffHeadphones`) live.
    ///
    /// # Errors
    /// Returns [`VoiceError::Cancelled`] if the session actor has stopped.
    pub fn set_duck_policy(&self, policy: PttDuckPolicy) -> Result<()> {
        self.cmd_tx
            .send(SessionCommand::SetDuckPolicy(policy))
            .map_err(|_| VoiceError::Cancelled)
    }

    /// Live-toggles [`VoiceReplyMode`] (`Spoken` <-> `SilentVisual`) with **ZERO WebSocket reconnect**.
    ///
    /// # Errors
    /// Returns [`VoiceError::Cancelled`] if the session actor has stopped.
    pub fn set_reply_mode(&self, reply_mode: VoiceReplyMode) -> Result<()> {
        self.cmd_tx
            .send(SessionCommand::SetReplyMode(reply_mode))
            .map_err(|_| VoiceError::Cancelled)
    }

    /// Sends an explicit text user turn (bundling the live telemetry snapshot).
    ///
    /// # Errors
    /// Returns [`VoiceError::Cancelled`] if the session actor has stopped.
    pub fn send_text_turn(&self, text: impl Into<String>) -> Result<()> {
        self.cmd_tx
            .send(SessionCommand::SendTextTurn(text.into()))
            .map_err(|_| VoiceError::Cancelled)
    }

    /// Proactively opens the WebSocket connection (useful for pre-warming before PTT).
    ///
    /// # Errors
    /// Returns [`VoiceError::Cancelled`] if the session actor has stopped.
    pub fn connect_now(&self) -> Result<()> {
        self.cmd_tx
            .send(SessionCommand::ConnectNow)
            .map_err(|_| VoiceError::Cancelled)
    }

    /// Gracefully stops the voice session, restores ducking, closes the mic, and closes WebSocket.
    ///
    /// # Errors
    /// Returns [`VoiceError::Timeout`] if shutdown exceeds the grace timeout.
    pub async fn stop(&self) -> Result<()> {
        let _ = self.stop_and_reclaim().await?;
        Ok(())
    }

    /// Gracefully stops the voice session and reclaims the audio engine's [`MasterLoopbackReader`]
    /// and [`AuxMonitorWriter`] so subsequent stop -> start cycles preserve AEC3 loopback and
    /// spoken aux monitor playback without rebuilding the audio engine.
    ///
    /// # Errors
    /// Returns [`VoiceError::Timeout`] if the session actor fails to exit within the grace window.
    pub async fn stop_and_reclaim(
        &self,
    ) -> Result<(Option<MasterLoopbackReader>, Option<AuxMonitorWriter>)> {
        let (tx, rx) = oneshot::channel();
        let _ = self.cmd_tx.send(SessionCommand::Stop(tx));
        self.cancel.cancel();
        let _ = tokio::time::timeout(Duration::from_secs(3), rx).await;
        let handle = self.task.lock().ok().and_then(|mut guard| guard.take());
        if let Some(join) = handle {
            return match tokio::time::timeout(Duration::from_secs(3), join).await {
                Ok(Ok(reclaimed)) => Ok(reclaimed),
                Ok(Err(err)) => Err(VoiceError::Protocol(format!(
                    "voice session actor join failed: {err}"
                ))),
                Err(_) => Err(VoiceError::Timeout(
                    "voice session stop timed out waiting for actor shutdown".to_owned(),
                )),
            };
        }
        Ok((None, None))
    }

    /// Returns the latest normalized microphone input RMS level (`[0.0, 1.0]`, `0.0` when idle).
    #[must_use]
    pub fn mic_level_rms(&self) -> f32 {
        f32::from_bits(self.mic_level_bits.load(Ordering::Relaxed))
    }

    /// Returns the current [`VoiceSessionState`] wait-freely.
    #[must_use]
    pub fn state(&self) -> VoiceSessionState {
        *self.state_rx.borrow()
    }

    /// Subscribes to live [`VoiceHudEvent`] notifications.
    #[must_use]
    pub fn subscribe_events(&self) -> broadcast::Receiver<VoiceHudEvent> {
        self.event_tx.subscribe()
    }

    /// Returns a snapshot of runtime session counters.
    #[must_use]
    pub fn stats(&self) -> VoiceSessionStats {
        self.stats.lock().map(|guard| *guard).unwrap_or_default()
    }
}

impl Drop for VoiceSessionHandle {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

fn resolve_api_key(
    explicit: Option<SecretString>,
    store: Option<&dyn SecretStore>,
) -> Result<SecretString> {
    if let Some(key) = explicit
        && !key.expose_secret().trim().is_empty()
    {
        return Ok(key);
    }
    if let Some(secret_store) = store
        && let Some(key) = secret_store.get_api_key(AiProviderKind::Gemini)?
        && !key.expose_secret().trim().is_empty()
    {
        return Ok(key);
    }
    Err(VoiceError::MissingApiKey)
}

#[allow(clippy::needless_pass_by_value)]
fn build_input_owner(
    source: Option<Box<dyn VoiceAudioSource>>,
    #[allow(unused_variables)] input_device_name: Option<String>,
) -> Result<Option<VoiceInputOwner>> {
    if let Some(custom_source) = source {
        return Ok(Some(VoiceInputOwner::from_source(custom_source)?));
    }
    #[cfg(feature = "audio-input")]
    {
        Ok(Some(VoiceInputOwner::new_cpal(input_device_name)?))
    }
    #[cfg(not(feature = "audio-input"))]
    {
        Ok(None)
    }
}

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;
type ConnectResult = std::result::Result<WsStream, String>;

#[allow(clippy::struct_excessive_bools)]
struct VoiceSessionActor {
    config: VoiceConfig,
    api_key: SecretString,
    redactor: SecretRedactor,
    host_bridge: Arc<dyn VoiceHostBridge>,
    input_owner: Option<VoiceInputOwner>,
    loopback_reader: Option<MasterLoopbackReader>,
    aux_monitor_writer: Option<AuxMonitorWriter>,
    trace_recorder: VoiceTraceRecorder,
    hpf: BiquadHpf100Hz,
    downsampler: AntiAliasedDownsampler,
    aec: VoiceEchoCanceller,
    vad: BandpassEnergyZcrVad,
    upsampler: CubicHermiteUpsampler,
    preconnect_ring: PreConnectPcmRing,
    cmd_rx: mpsc::UnboundedReceiver<SessionCommand>,
    state_tx: watch::Sender<VoiceSessionState>,
    event_tx: broadcast::Sender<VoiceHudEvent>,
    stats: Arc<Mutex<VoiceSessionStats>>,
    mic_level_bits: Arc<AtomicU32>,
    cancel: CancellationToken,
    state: VoiceSessionState,
    ws_stream: Option<WsStream>,
    connect_rx: Option<oneshot::Receiver<ConnectResult>>,
    resumption_handle: Option<String>,
    idle_deadline: Option<tokio::time::Instant>,
    ptt_active: bool,
    pending_ptt_start: bool,
    pending_ptt_released_before_ready: bool,
    hands_free_speech_active: bool,
    monitor_ducked: bool,
    paused_decks: Vec<DeckId>,
    active_turn: Option<ActiveVoiceTurnTrace>,
    pending_text_turn: Option<String>,
    pending_idle_resumed: bool,
    pending_go_away_resumed: bool,
    is_reconnecting_after_go_away: bool,
}

impl VoiceSessionActor {
    async fn run(mut self) -> ReclaimedAudioRings {
        let mut capture_interval =
            tokio::time::interval(Duration::from_millis(u64::from(VOICE_FRAME_MS)));
        capture_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            let idle_sleep = async {
                match self.idle_deadline {
                    Some(deadline) => tokio::time::sleep_until(deadline).await,
                    None => std::future::pending::<()>().await,
                }
            };

            let connect_fut = async {
                match &mut self.connect_rx {
                    Some(rx) => Some(rx.await),
                    None => std::future::pending().await,
                }
            };

            let ws_next_fut = async {
                match &mut self.ws_stream {
                    Some(ws) => ws.next().await,
                    None => std::future::pending().await,
                }
            };

            tokio::select! {
                biased;

                cmd = self.cmd_rx.recv() => {
                    match cmd {
                        Some(SessionCommand::Stop(ack)) => {
                            self.shutdown().await;
                            let _ = ack.send(());
                            return self.take_reclaimed_rings();
                        }
                        Some(other) => {
                            self.handle_command(other).await;
                        }
                        None => {
                            self.shutdown().await;
                            return self.take_reclaimed_rings();
                        }
                    }
                }

                () = self.cancel.cancelled() => {
                    self.shutdown().await;
                    return self.take_reclaimed_rings();
                }

                Some(connect_res) = connect_fut => {
                    self.connect_rx = None;
                    self.handle_connect_result(connect_res).await;
                }

                ws_item = ws_next_fut => {
                    self.handle_ws_incoming(ws_item).await;
                }

                () = idle_sleep => {
                    self.handle_idle_timeout().await;
                }

                _ = capture_interval.tick() => {
                    self.handle_capture_tick().await;
                }
            }
        }
    }

    fn take_reclaimed_rings(&mut self) -> ReclaimedAudioRings {
        let mut loopback = self.loopback_reader.take();
        if let Some(ref mut reader) = loopback {
            reader.set_enabled(false);
            reader.flush();
        }
        (loopback, self.aux_monitor_writer.take())
    }

    fn emit(&self, event: VoiceHudEvent) {
        let _ = self.event_tx.send(event);
    }

    fn emit_error(&self, raw: &str) {
        let message = self.redactor.redact_str(raw);
        tracing::warn!(error = %message, "voice session error");
        self.emit(VoiceHudEvent::Error { message });
    }

    fn update_stats(&self, f: impl FnOnce(&mut VoiceSessionStats)) {
        if let Ok(mut guard) = self.stats.lock() {
            f(&mut guard);
        }
    }

    fn transition_state(&mut self, next: VoiceSessionState, reason: impl Into<String>) {
        let prev = self.state;
        if prev == next {
            return;
        }
        self.state = next;
        let _ = self.state_tx.send(next);
        self.refresh_idle_deadline();
        self.emit(VoiceHudEvent::StateChanged {
            from: prev,
            to: next,
            reason: reason.into(),
        });
    }

    fn refresh_idle_deadline(&mut self) {
        if self.state == VoiceSessionState::Ready
            && !self.ptt_active
            && !self.hands_free_speech_active
            && self.pending_text_turn.is_none()
        {
            self.idle_deadline =
                Some(tokio::time::Instant::now() + self.config.effective_idle_close_duration());
        } else {
            self.idle_deadline = None;
        }
    }

    async fn handle_command(&mut self, cmd: SessionCommand) {
        match cmd {
            SessionCommand::PttDown => self.on_ptt_down().await,
            SessionCommand::PttUp => self.on_ptt_up().await,
            SessionCommand::SetMode(mode) => self.on_set_mode(mode),
            SessionCommand::SetDuckPolicy(policy) => self.on_set_duck_policy(policy),
            SessionCommand::SetReplyMode(reply_mode) => self.on_set_reply_mode(reply_mode),
            SessionCommand::SendTextTurn(text) => self.on_send_text_turn(text).await,
            SessionCommand::ConnectNow => {
                if self.ws_stream.is_none() && self.connect_rx.is_none() {
                    self.initiate_connect(false);
                }
            }
            SessionCommand::Stop(_) => {}
        }
    }

    async fn on_ptt_down(&mut self) {
        if self.ptt_active {
            return;
        }
        self.ptt_active = true;
        self.pending_ptt_released_before_ready = false;

        // 1. Apply studio monitor ducking policy under VOICE_DUCK_GROUP_ID.
        self.engage_ptt_duck_policy();

        // 2. Clickless barge-in if currently speaking or processing an older turn.
        if matches!(
            self.state,
            VoiceSessionState::Speaking | VoiceSessionState::Processing
        ) {
            self.trigger_barge_in();
        }

        // 3. Lazily activate microphone capture immediately so pre-connect ring starts filling.
        self.ensure_mic_active();

        // 4. Either start streaming right away or connect while buffering in PreConnectPcmRing.
        match self.state {
            VoiceSessionState::Idle => {
                self.pending_ptt_start = true;
                self.initiate_connect(false);
            }
            VoiceSessionState::Connecting
            | VoiceSessionState::SetupPending
            | VoiceSessionState::Reconnecting => {
                self.pending_ptt_start = true;
            }
            VoiceSessionState::Ready
            | VoiceSessionState::Processing
            | VoiceSessionState::Speaking => {
                self.begin_listening_turn("ptt").await;
            }
            VoiceSessionState::Listening => {}
        }
    }

    async fn on_ptt_up(&mut self) {
        if !self.ptt_active {
            return;
        }
        self.ptt_active = false;

        // Drain any tail audio samples captured before release.
        self.drain_capture_pipeline().await;

        // Restore studio monitor ducking / resume paused decks immediately on key release.
        self.release_ptt_duck_policy();

        if self.state == VoiceSessionState::Listening {
            if self
                .send_client_message(&build_activity_end())
                .await
                .is_ok()
            {
                self.transition_state(VoiceSessionState::Processing, "ptt_up");
            }
        } else if self.pending_ptt_start {
            self.pending_ptt_released_before_ready = true;
        }

        // In PTT mode, shut down mic immediately on release so macOS mic LED stays off when idle.
        if self.config.mode == VoiceMode::Ptt {
            self.deactivate_mic();
        }
    }

    fn on_set_mode(&mut self, mode: VoiceMode) {
        if self.config.mode == mode {
            return;
        }
        self.config.mode = mode;
        self.vad.reset();
        self.hands_free_speech_active = false;
        match mode {
            VoiceMode::HandsFree => {
                self.ensure_mic_active();
            }
            VoiceMode::Ptt => {
                if !self.ptt_active {
                    self.deactivate_mic();
                }
            }
        }
        self.emit(VoiceHudEvent::ModeChanged { mode });
        self.refresh_idle_deadline();
    }

    fn on_set_duck_policy(&mut self, policy: PttDuckPolicy) {
        if self.config.duck_policy == policy {
            return;
        }
        // Release any active ducking from previous policy cleanly.
        if self.ptt_active {
            self.release_ptt_duck_policy();
        }
        self.config.duck_policy = policy;
        self.aec
            .set_bypassed(policy == PttDuckPolicy::OffHeadphones);
        if self.ptt_active {
            self.engage_ptt_duck_policy();
        }
        self.emit(VoiceHudEvent::DuckPolicyChanged {
            duck_policy: policy,
        });
    }

    fn on_set_reply_mode(&mut self, reply_mode: VoiceReplyMode) {
        if self.config.reply_mode == reply_mode {
            return;
        }
        // ZERO WebSocket reconnect! Update reply mode live in-place.
        self.config.reply_mode = reply_mode;
        if let Some(turn) = &mut self.active_turn {
            turn.set_reply_mode(reply_mode);
        }
        if reply_mode == VoiceReplyMode::SilentVisual && self.state == VoiceSessionState::Speaking {
            let _ = self.host_bridge.flush_aux_monitor();
            self.upsampler.reset();
        }
        self.emit(VoiceHudEvent::ReplyModeChanged { reply_mode });
    }

    async fn on_send_text_turn(&mut self, text: String) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if matches!(
            self.state,
            VoiceSessionState::Speaking | VoiceSessionState::Processing
        ) {
            self.trigger_barge_in();
        }
        match self.state {
            VoiceSessionState::Idle => {
                self.pending_text_turn = Some(trimmed.to_owned());
                self.initiate_connect(false);
            }
            VoiceSessionState::Connecting
            | VoiceSessionState::SetupPending
            | VoiceSessionState::Reconnecting => {
                self.pending_text_turn = Some(trimmed.to_owned());
            }
            VoiceSessionState::Ready
            | VoiceSessionState::Listening
            | VoiceSessionState::Processing
            | VoiceSessionState::Speaking => {
                self.dispatch_text_turn(trimmed).await;
            }
        }
    }

    async fn dispatch_text_turn(&mut self, text: &str) {
        let ctx = self.host_bridge.telemetry_context();
        let snapshot = build_telemetry_context_snapshot(&ctx.engine, &ctx);
        let mut turn = self.trace_recorder.begin_turn(
            "text",
            &snapshot,
            self.config.reply_mode,
            self.pending_idle_resumed,
            self.pending_go_away_resumed,
        );
        self.pending_idle_resumed = false;
        self.pending_go_away_resumed = false;
        turn.append_input_transcript(text);
        self.active_turn = Some(turn);

        let msg = build_text_turn_client_content(&snapshot, text);
        if self.send_client_message(&msg).await.is_ok() {
            self.transition_state(VoiceSessionState::Processing, "text_turn_sent");
        }
    }

    fn engage_ptt_duck_policy(&mut self) {
        match self.config.duck_policy {
            PttDuckPolicy::Duck15db => {
                if let Err(err) = self
                    .host_bridge
                    .apply_monitor_duck(self.config.duck_db, self.config.duck_down_ms)
                {
                    self.emit_error(&err.to_string());
                } else {
                    self.monitor_ducked = true;
                }
            }
            PttDuckPolicy::PauseDecks => match self.host_bridge.pause_playing_decks() {
                Ok(paused) => self.paused_decks = paused,
                Err(err) => self.emit_error(&err.to_string()),
            },
            PttDuckPolicy::OffHeadphones => {
                self.aec.set_bypassed(true);
            }
        }
    }

    fn release_ptt_duck_policy(&mut self) {
        if self.monitor_ducked {
            self.monitor_ducked = false;
            if let Err(err) = self
                .host_bridge
                .apply_monitor_duck(0.0, self.config.duck_restore_ms)
            {
                self.emit_error(&err.to_string());
            }
        }
        if !self.paused_decks.is_empty() {
            let decks = std::mem::take(&mut self.paused_decks);
            if let Err(err) = self.host_bridge.resume_decks(&decks) {
                self.emit_error(&err.to_string());
            }
        }
    }

    fn trigger_barge_in(&mut self) {
        let _ = self.host_bridge.flush_aux_monitor();
        self.upsampler.reset();
        let interrupted_trace_id = if let Some(mut turn) = self.active_turn.take() {
            turn.mark_barge_in();
            let (tid, latency_ms) = turn.finish(AiTraceStatus::Ok, None);
            self.emit(VoiceHudEvent::TurnCompleted {
                trace_id: tid.clone(),
                status: AiTraceStatus::Ok,
                latency_ms,
            });
            Some(tid)
        } else {
            None
        };
        self.emit(VoiceHudEvent::BargeIn {
            trace_id: interrupted_trace_id,
        });
    }

    fn ensure_mic_active(&mut self) {
        if let Some(owner) = &mut self.input_owner
            && !owner.is_active()
        {
            match owner.activate() {
                Ok(sr) => {
                    if sr != self.hpf.sample_rate_hz() {
                        self.hpf = BiquadHpf100Hz::new(sr);
                    }
                    if sr != self.downsampler.input_sample_rate_hz()
                        && let Ok(ds) = AntiAliasedDownsampler::new(sr)
                    {
                        self.downsampler = ds;
                    }
                    if let Some(loopback) = &mut self.loopback_reader {
                        loopback.set_enabled(true);
                    }
                }
                Err(err) => self.emit_error(&err.to_string()),
            }
        }
    }

    fn deactivate_mic(&mut self) {
        if let Some(owner) = &mut self.input_owner
            && owner.is_active()
        {
            owner.deactivate();
        }
        if let Some(loopback) = &mut self.loopback_reader {
            loopback.set_enabled(false);
        }
        self.mic_level_bits
            .store(0.0_f32.to_bits(), Ordering::Relaxed);
    }

    fn initiate_connect(&mut self, from_go_away: bool) {
        self.is_reconnecting_after_go_away = from_go_away;
        if from_go_away {
            self.transition_state(VoiceSessionState::Reconnecting, "go_away_reconnect");
        }
        self.transition_state(VoiceSessionState::Connecting, "ws_connecting");

        let endpoint = self.config.ws_endpoint.clone();
        let api_key = self.api_key.clone();
        let redactor = self.redactor.clone();
        let (tx, rx) = oneshot::channel();
        self.connect_rx = Some(rx);

        tokio::spawn(async move {
            let res = match build_ws_request(&endpoint, &api_key) {
                Ok(request) => connect_async(request)
                    .await
                    .map(|(ws, _resp)| ws)
                    .map_err(|err| redactor.redact_str(&err.to_string())),
                Err(err) => Err(redactor.redact_str(&err.to_string())),
            };
            let _ = tx.send(res);
        });
    }

    async fn handle_connect_result(
        &mut self,
        result: std::result::Result<ConnectResult, oneshot::error::RecvError>,
    ) {
        let ws = match result {
            Ok(Ok(ws)) => ws,
            Ok(Err(err)) => {
                self.emit_error(&format!("WebSocket connect failed: {err}"));
                self.finish_active_turn_with_status(AiTraceStatus::Error, Some(&err));
                self.pending_ptt_start = false;
                self.pending_ptt_released_before_ready = false;
                self.transition_state(VoiceSessionState::Idle, "connect_failed");
                return;
            }
            Err(_) => {
                self.emit_error("WebSocket connect task cancelled");
                self.transition_state(VoiceSessionState::Idle, "connect_cancelled");
                return;
            }
        };

        self.ws_stream = Some(ws);
        self.update_stats(|s| {
            s.connect_count = s.connect_count.saturating_add(1);
            if self.is_reconnecting_after_go_away {
                s.go_away_reconnect_count = s.go_away_reconnect_count.saturating_add(1);
            }
        });

        let setup_msg = build_setup_message(&self.config, self.resumption_handle.clone());
        if let Err(err) = self.send_client_message(&setup_msg).await {
            self.emit_error(&format!("failed to send setup message: {err}"));
            self.ws_stream = None;
            self.transition_state(VoiceSessionState::Idle, "setup_send_failed");
            return;
        }
        self.transition_state(VoiceSessionState::SetupPending, "setup_sent");
    }

    async fn begin_listening_turn(&mut self, trigger: &str) {
        let ctx = self.host_bridge.telemetry_context();
        let snapshot = build_telemetry_context_snapshot(&ctx.engine, &ctx);

        let mut turn = self.trace_recorder.begin_turn(
            trigger,
            &snapshot,
            self.config.reply_mode,
            self.pending_idle_resumed,
            self.pending_go_away_resumed,
        );
        self.pending_idle_resumed = false;
        self.pending_go_away_resumed = false;
        if self.config.mode == VoiceMode::HandsFree {
            turn.set_reply_mode(self.config.reply_mode);
        }
        self.active_turn = Some(turn);

        // Inject <= 250-token structured JSON telemetry snapshot BEFORE audio streams!
        if self
            .send_client_message(&build_telemetry_client_content(&snapshot))
            .await
            .is_err()
        {
            return;
        }
        if self
            .send_client_message(&build_activity_start())
            .await
            .is_err()
        {
            return;
        }

        self.transition_state(VoiceSessionState::Listening, "turn_listening");

        // Flush any buffered frames captured in PreConnectPcmRing while connecting/reconnecting.
        let buffered = self.preconnect_ring.drain_all();
        let buffered_count = buffered.len() as u64;
        for frame in buffered {
            if self
                .send_client_message(&build_audio_chunk_message(&frame))
                .await
                .is_err()
            {
                return;
            }
            self.update_stats(|s| s.audio_frames_sent = s.audio_frames_sent.saturating_add(1));
        }
        if buffered_count > 0 {
            self.update_stats(|s| {
                s.preconnect_frames_flushed =
                    s.preconnect_frames_flushed.saturating_add(buffered_count);
            });
        }
    }

    async fn handle_capture_tick(&mut self) {
        self.drain_capture_pipeline().await;
    }

    async fn drain_capture_pipeline(&mut self) {
        // 1. Feed far-end loopback audio into AEC3 clock-drift guard whenever available.
        if let Some(loopback) = &mut self.loopback_reader {
            let avail = loopback.available_frames();
            if avail > 0 {
                let mut mono_buf = vec![0.0_f32; avail.min(4_096)];
                let read = loopback.read_mono_into(&mut mono_buf);
                if read > 0 {
                    self.aec.push_far_end_mono(&mono_buf[..read]);
                }
            }
        }

        // 2. Drain raw mic samples from VoiceInputOwner if active.
        let mut raw_samples = Vec::new();
        if let Some(owner) = &mut self.input_owner {
            if !owner.is_active() {
                return;
            }
            let _ = owner.drain_into_vec(&mut raw_samples, 4_096);
        }
        if raw_samples.is_empty() {
            return;
        }

        // 3. 100 Hz HPF -> 4th-order anti-aliased 16 kHz downsampler -> 20 ms (320-sample) frames.
        self.hpf.process_in_place(&mut raw_samples);
        let mut frames_16k = self.downsampler.push_and_drain_frames_f32(&raw_samples);

        for frame in &mut frames_16k {
            // 4. Optional sonora-aec3 echo cancellation (bypassed in OffHeadphones or no-aec).
            if !self.aec.is_bypassed() {
                self.aec.process_frame_from_fifo(frame);
            }

            let rms = compute_rms(frame).clamp(0.0, 1.0);
            self.mic_level_bits.store(rms.to_bits(), Ordering::Relaxed);

            match self.config.mode {
                VoiceMode::Ptt => {
                    if self.ptt_active || self.pending_ptt_start {
                        let mut pcm_bytes = [0_u8; VOICE_FRAME_BYTES_16K];
                        f32_frame_to_pcm16le(frame, &mut pcm_bytes);
                        self.deliver_or_buffer_pcm_frame(&pcm_bytes).await;
                    }
                }
                VoiceMode::HandsFree => {
                    self.handle_hands_free_frame(frame).await;
                }
            }
        }
    }

    async fn handle_hands_free_frame(&mut self, frame: &[f32; VOICE_FRAME_SAMPLES_16K]) {
        match self.vad.process_frame(frame) {
            VadEvent::Silence => {}
            VadEvent::SpeechStarted { preroll_frames } => {
                self.hands_free_speech_active = true;
                if matches!(
                    self.state,
                    VoiceSessionState::Speaking | VoiceSessionState::Processing
                ) {
                    self.trigger_barge_in();
                }

                // Buffer pre-roll + onset frame in chronological order.
                for pre in &preroll_frames {
                    let mut pcm = [0_u8; VOICE_FRAME_BYTES_16K];
                    f32_frame_to_pcm16le(pre, &mut pcm);
                    self.preconnect_ring.push(pcm);
                }
                let mut onset_pcm = [0_u8; VOICE_FRAME_BYTES_16K];
                f32_frame_to_pcm16le(frame, &mut onset_pcm);
                self.preconnect_ring.push(onset_pcm);

                match self.state {
                    VoiceSessionState::Idle => {
                        self.pending_ptt_start = true;
                        self.initiate_connect(false);
                    }
                    VoiceSessionState::Connecting
                    | VoiceSessionState::SetupPending
                    | VoiceSessionState::Reconnecting => {
                        self.pending_ptt_start = true;
                    }
                    VoiceSessionState::Ready
                    | VoiceSessionState::Processing
                    | VoiceSessionState::Speaking => {
                        self.begin_listening_turn("hands_free").await;
                    }
                    VoiceSessionState::Listening => {
                        let frames = self.preconnect_ring.drain_all();
                        for f in &frames {
                            self.deliver_or_buffer_pcm_frame(f).await;
                        }
                    }
                }
            }
            VadEvent::SpeechActive => {
                let mut pcm = [0_u8; VOICE_FRAME_BYTES_16K];
                f32_frame_to_pcm16le(frame, &mut pcm);
                self.deliver_or_buffer_pcm_frame(&pcm).await;
            }
            VadEvent::SpeechEnded => {
                self.hands_free_speech_active = false;
                if self.state == VoiceSessionState::Listening {
                    if self
                        .send_client_message(&build_activity_end())
                        .await
                        .is_ok()
                    {
                        self.transition_state(VoiceSessionState::Processing, "vad_hangover_end");
                    }
                } else if self.pending_ptt_start {
                    self.pending_ptt_released_before_ready = true;
                }
            }
        }
    }

    async fn deliver_or_buffer_pcm_frame(&mut self, pcm_bytes: &[u8; VOICE_FRAME_BYTES_16K]) {
        if self.state == VoiceSessionState::Listening && self.ws_stream.is_some() {
            if self
                .send_client_message(&build_audio_chunk_message(pcm_bytes))
                .await
                .is_ok()
            {
                self.update_stats(|s| s.audio_frames_sent = s.audio_frames_sent.saturating_add(1));
            }
        } else {
            self.preconnect_ring.push(*pcm_bytes);
        }
    }

    async fn handle_ws_incoming(
        &mut self,
        item: Option<std::result::Result<Message, tokio_tungstenite::tungstenite::Error>>,
    ) {
        match item {
            Some(Ok(Message::Text(text))) => {
                match serde_json::from_str::<BidiServerMessage>(text.as_str()) {
                    Ok(msg) => self.handle_server_message(msg).await,
                    Err(err) => {
                        self.emit_error(&format!("failed to decode server JSON frame: {err}"));
                    }
                }
            }
            Some(Ok(Message::Binary(bytes))) => {
                match serde_json::from_slice::<BidiServerMessage>(&bytes) {
                    Ok(msg) => self.handle_server_message(msg).await,
                    Err(err) => {
                        self.emit_error(&format!("failed to decode binary JSON frame: {err}"));
                    }
                }
            }
            Some(Ok(Message::Ping(payload))) => {
                if let Some(ws) = &mut self.ws_stream {
                    let _ = ws.send(Message::Pong(payload)).await;
                }
            }
            Some(Ok(Message::Pong(_) | Message::Frame(_))) => {}
            Some(Ok(Message::Close(_))) | None => {
                self.ws_stream = None;
                if self.state == VoiceSessionState::Reconnecting {
                    return;
                }
                if self.ptt_active
                    || self.hands_free_speech_active
                    || self.pending_text_turn.is_some()
                {
                    self.initiate_connect(true);
                } else {
                    self.finish_active_turn_with_status(AiTraceStatus::Ok, None);
                    self.transition_state(VoiceSessionState::Idle, "ws_closed");
                }
            }
            Some(Err(err)) => {
                let err_str = self.redactor.redact_str(&err.to_string());
                self.ws_stream = None;
                self.emit_error(&format!("WebSocket stream error: {err_str}"));
                self.finish_active_turn_with_status(AiTraceStatus::Error, Some(&err_str));
                self.transition_state(VoiceSessionState::Idle, "ws_error");
            }
        }
    }

    async fn handle_server_message(&mut self, msg: BidiServerMessage) {
        // 1. Session resumption handle update (may arrive on any frame).
        if let Some(update) = msg.session_resumption_update
            && let Some(handle) = update.new_handle
            && !handle.trim().is_empty()
        {
            self.resumption_handle = Some(handle);
            self.update_stats(|s| s.has_resumption_handle = true);
        }

        // 2. Token usage counters.
        if let Some(usage) = msg.usage_metadata
            && let Some(turn) = &mut self.active_turn
        {
            turn.record_usage(
                usage.prompt_token_count,
                usage.response_token_count,
                usage.cached_content_token_count,
            );
        }

        // 3. Setup completion handshake.
        if msg.setup_complete.is_some() {
            let was_reconnect = self.is_reconnecting_after_go_away;
            self.is_reconnecting_after_go_away = false;
            self.transition_state(VoiceSessionState::Ready, "setup_complete");

            if was_reconnect {
                self.pending_go_away_resumed = true;
                self.emit(VoiceHudEvent::Reconnected {
                    resumed: self.resumption_handle.is_some(),
                });
            }

            if let Some(text) = self.pending_text_turn.take() {
                self.dispatch_text_turn(&text).await;
            } else if self.pending_ptt_start || self.ptt_active || self.hands_free_speech_active {
                self.pending_ptt_start = false;
                let trigger = if self.config.mode == VoiceMode::HandsFree {
                    "hands_free"
                } else {
                    "ptt"
                };
                self.begin_listening_turn(trigger).await;
                if self.pending_ptt_released_before_ready {
                    self.pending_ptt_released_before_ready = false;
                    if self
                        .send_client_message(&build_activity_end())
                        .await
                        .is_ok()
                    {
                        self.transition_state(
                            VoiceSessionState::Processing,
                            "preconnect_tap_completed",
                        );
                    }
                }
            }
        }

        // 4. Server GoAway drain notice -> transparent reconnect keeping resumption_handle!
        if let Some(go_away) = msg.go_away {
            self.emit(VoiceHudEvent::GoAwayReceived {
                time_left: go_away.time_left,
                reconnecting: true,
            });
            if let Some(mut ws) = self.ws_stream.take() {
                let _ = ws.close(None).await;
            }
            self.pending_go_away_resumed = true;
            if self.ptt_active || self.hands_free_speech_active {
                self.pending_ptt_start = true;
            }
            self.initiate_connect(true);
            return;
        }

        // 5. NON_BLOCKING tool calls.
        if let Some(tool_call) = msg.tool_call {
            for call in tool_call.function_calls {
                self.execute_function_call(call).await;
            }
        }

        // 6. Tool call cancellation (barge-in acknowledgement).
        if let Some(cancel_msg) = msg.tool_call_cancellation {
            tracing::debug!(ids = ?cancel_msg.ids, "Gemini Live cancelled in-flight tool calls");
        }

        // 7. Server content (audio parts, input/output transcriptions, interrupted, turnComplete).
        if let Some(content) = msg.server_content {
            self.handle_server_content(content);
        }
    }

    async fn execute_function_call(&mut self, call: BidiFunctionCall) {
        if self.active_turn.is_none() {
            let ctx = self.host_bridge.telemetry_context();
            let snap = build_telemetry_context_snapshot(&ctx.engine, &ctx);
            self.active_turn = Some(self.trace_recorder.begin_turn(
                "tool",
                &snap,
                self.config.reply_mode,
                self.pending_idle_resumed,
                self.pending_go_away_resumed,
            ));
            self.pending_idle_resumed = false;
            self.pending_go_away_resumed = false;
        }

        let started = Instant::now();
        let dispatch_outcome =
            dispatch_voice_tool(self.host_bridge.as_ref(), &call.name, call.args.clone());
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(0);

        let trace_id = self
            .active_turn
            .as_ref()
            .map_or_else(String::new, |t| t.trace_id().to_owned());

        let (response_json, ok, summary, bake_confirmation) = match dispatch_outcome {
            Ok(res) => (
                res.response_json,
                res.ok,
                res.summary,
                res.bake_confirmation,
            ),
            Err(err) => {
                let redacted = self.redactor.redact_str(&err.to_string());
                (
                    json!({ "ok": false, "error": redacted }),
                    false,
                    redacted,
                    None,
                )
            }
        };

        if let Some(turn) = &mut self.active_turn {
            turn.record_tool_call(&call.name, &call.args, &response_json, ok, latency_ms);
        }

        self.emit(VoiceHudEvent::ToolCalled {
            trace_id: trace_id.clone(),
            call_id: call.id.clone(),
            name: call.name.clone(),
            ok,
            summary,
        });

        if let Some(conf) = bake_confirmation {
            self.emit(VoiceHudEvent::BakeConfirmationRequired {
                trace_id,
                conflicts: conf.conflicts,
                preview: conf.preview,
                summary: conf.summary,
            });
        }

        let tool_resp =
            build_tool_response_message(call.id, call.name, response_json, self.config.reply_mode);
        let _ = self.send_client_message(&tool_resp).await;
    }

    fn handle_server_content(&mut self, content: crate::protocol::BidiServerContent) {
        let trace_id = self
            .active_turn
            .as_ref()
            .map_or_else(String::new, |t| t.trace_id().to_owned());

        if let Some(input_tr) = content.input_transcription {
            let redacted = self.redactor.redact_str(&input_tr.text);
            if let Some(turn) = &mut self.active_turn {
                turn.append_input_transcript(&redacted);
            }
            self.emit(VoiceHudEvent::InputTranscript {
                trace_id: trace_id.clone(),
                text: redacted,
                finished: input_tr.finished,
            });
        }

        if let Some(output_tr) = content.output_transcription {
            let redacted = self.redactor.redact_str(&output_tr.text);
            if let Some(turn) = &mut self.active_turn {
                turn.append_output_transcript(&redacted);
            }
            self.emit(VoiceHudEvent::OutputTranscript {
                trace_id: trace_id.clone(),
                text: redacted,
                finished: output_tr.finished,
            });
        }

        if content.interrupted {
            let _ = self.host_bridge.flush_aux_monitor();
            self.upsampler.reset();
            if let Some(turn) = &mut self.active_turn {
                turn.mark_barge_in();
            }
        }

        if let Some(model_turn) = content.model_turn {
            for part in model_turn.parts {
                if let Some(text) = part.text {
                    let redacted = self.redactor.redact_str(&text);
                    if let Some(turn) = &mut self.active_turn {
                        turn.append_output_transcript(&redacted);
                    }
                    self.emit(VoiceHudEvent::OutputTranscript {
                        trace_id: trace_id.clone(),
                        text: redacted,
                        finished: false,
                    });
                }
                if let Some(blob) = part.inline_data
                    && blob.mime_type.starts_with(GEMINI_OUTPUT_AUDIO_MIME_PREFIX)
                {
                    match self.config.reply_mode {
                        VoiceReplyMode::Spoken => {
                            if self.state != VoiceSessionState::Speaking && !self.ptt_active {
                                self.transition_state(VoiceSessionState::Speaking, "server_audio");
                            }
                            match decode_inline_audio_base64(&blob) {
                                Ok(pcm_24k) => {
                                    let mut upsampled = Vec::new();
                                    self.upsampler.process_pcm16le(&pcm_24k, &mut upsampled);
                                    if let Some(aux) = &mut self.aux_monitor_writer {
                                        let written = aux.push_mono(&upsampled);
                                        self.update_stats(|s| {
                                            s.aux_frames_written =
                                                s.aux_frames_written.saturating_add(written as u64);
                                        });
                                    }
                                }
                                Err(err) => self.emit_error(&err.to_string()),
                            }
                        }
                        VoiceReplyMode::SilentVisual => {
                            // Explicitly drop incoming audio bytes with ZERO AuxMonitorWriter writes!
                            self.update_stats(|s| {
                                s.silent_audio_chunks_dropped =
                                    s.silent_audio_chunks_dropped.saturating_add(1);
                            });
                        }
                    }
                }
            }
        }

        if content.turn_complete {
            self.finish_active_turn_with_status(AiTraceStatus::Ok, None);
            if !self.ptt_active && !self.hands_free_speech_active && self.ws_stream.is_some() {
                self.transition_state(VoiceSessionState::Ready, "turn_complete");
            }
        }
    }

    fn finish_active_turn_with_status(&mut self, status: AiTraceStatus, error: Option<&str>) {
        if let Some(turn) = self.active_turn.take() {
            let (trace_id, latency_ms) = turn.finish(status, error);
            self.emit(VoiceHudEvent::TurnCompleted {
                trace_id,
                status,
                latency_ms,
            });
        }
    }

    async fn handle_idle_timeout(&mut self) {
        self.idle_deadline = None;
        if self.state != VoiceSessionState::Ready
            || self.ptt_active
            || self.hands_free_speech_active
        {
            return;
        }
        if let Some(mut ws) = self.ws_stream.take() {
            let _ = ws.close(None).await;
        }
        if self.config.mode == VoiceMode::Ptt {
            self.deactivate_mic();
        }
        self.pending_idle_resumed = true;
        self.update_stats(|s| s.idle_close_count = s.idle_close_count.saturating_add(1));
        self.emit(VoiceHudEvent::IdleClosed {
            resumption_handle_saved: self.resumption_handle.is_some(),
        });
        self.transition_state(VoiceSessionState::Idle, "proactive_idle_close");
    }

    async fn send_client_message(&mut self, msg: &BidiClientMessage) -> Result<()> {
        let Some(ws) = &mut self.ws_stream else {
            return Err(VoiceError::WebSocket("WebSocket not connected".to_owned()));
        };
        let payload = serde_json::to_string(msg)?;
        ws.send(Message::Text(payload.into())).await.map_err(|err| {
            let redacted = self.redactor.redact_str(&err.to_string());
            VoiceError::WebSocket(redacted)
        })
    }

    async fn shutdown(&mut self) {
        self.idle_deadline = None;
        self.release_ptt_duck_policy();
        self.deactivate_mic();
        let _ = self.host_bridge.flush_aux_monitor();
        self.finish_active_turn_with_status(AiTraceStatus::Cancelled, Some("session stopped"));
        if let Some(mut ws) = self.ws_stream.take() {
            let _ = ws.close(None).await;
        }
        self.transition_state(VoiceSessionState::Idle, "stopped");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_ws_request_attaches_x_goog_api_key_header_and_never_url_query() -> Result<()> {
        let key = SecretString::from("AIzaSyHeaderOnlyVoiceSecret1234567890".to_owned());
        let req = build_ws_request("ws://127.0.0.1:9999/live", &key)?;
        assert_eq!(
            req.headers()
                .get(GEMINI_API_KEY_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("AIzaSyHeaderOnlyVoiceSecret1234567890")
        );
        assert!(req.uri().query().is_none());
        assert!(!req.uri().to_string().contains("AIzaSyHeaderOnly"));
        Ok(())
    }

    #[test]
    fn build_ws_request_rejects_query_key_url() {
        let key = SecretString::from("AIzaSyHeaderOnlyVoiceSecret1234567890".to_owned());
        let err = build_ws_request(
            "wss://generativelanguage.googleapis.com/ws?key=AIzaSyBadQuery",
            &key,
        );
        assert!(err.is_err());
    }
}
