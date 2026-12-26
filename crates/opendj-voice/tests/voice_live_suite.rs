//! Zero-network mock Gemini Live WebSocket integration test suite (`T1`-`T8`).
//!
//! Exercises all mandatory Phase 3 exit gates without any external network calls or host audio
//! hardware:
//! - `T1`: DSP (`BiquadHpf100Hz`, `AntiAliasedDownsampler`, `CubicHermiteUpsampler`) +
//!   `sonora-aec3` ERLE `>= 12 dB` under `50 ppm` clock drift.
//! - `T2`: PTT duck policies (`Duck15db` under `VOICE_DUCK_GROUP_ID` exempt from `Esc`/`Cmd+Z`,
//!   `PauseDecks`, `OffHeadphones`) + `HandsFree` VAD (`150 ms` pre-roll, `600 ms` hangover).
//! - `T3`: Proactive idle close + `resumption_handle` + `2 s` pre-connect PCM ring zero-loss flush.
//! - `T4`: `GoAway` graceful reconnect preserving `resumption_handle` + `x-goog-api-key` header
//!   (and ZERO API key in URL query string).
//! - `T5`: `Spoken` vs `SilentVisual` live toggle with ZERO reconnect (`AuxMonitorWriter` +
//!   `FlushAuxMonitor` barge-in in `Spoken`; `scheduling: "SILENT"` + zero aux writes in
//!   `SilentVisual`).
//! - `T6`: `replay_audition_blend` (`4-32` bar rewind + re-arm) + `Esc` abort (`VOICE_DUCK_GROUP_ID`
//!   preserved) + `Cmd+Z` atomic undo.
//! - `T7`: `save_blend_and_bake_cues` Active Loop / CDJ slot collision gate emitting
//!   `VoiceHudEvent::BakeConfirmationRequired` without overwriting.
//! - `T8`: Unified AI trace parity (`ai_traces` `source = 'voice'` + `ai_trace_spans` +
//!   `opendj_ai::export_trace_as_eval_case` JSONL with ZERO leaked API key and ZERO raw PCM bytes).

use std::collections::VecDeque;
use std::error::Error;
use std::f32::consts::FRAC_1_SQRT_2;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use futures::{SinkExt, StreamExt};
use opendj_ai::{
    DbTraceSink, InMemoryTraceSink, SecretRedactor, TraceSink, export_eval_case_jsonl,
    export_trace_as_eval_case, parse_eval_case_jsonl,
};
use opendj_audio::{EngineConfig, VOICE_DUCK_GROUP_ID, create_engine};
use opendj_core::{AiProviderKind, AiSpanKind, AiTraceSource, AiTraceStatus};
use opendj_db::{AiTraceFilter, LibraryDb};
#[cfg(feature = "aec")]
use opendj_voice::compute_erle_db;
use opendj_voice::{
    AntiAliasedDownsampler, BakeConflictSummary, BiquadHpf100Hz, CubicHermiteUpsampler,
    GEMINI_API_KEY_HEADER, GEMINI_OUTPUT_SAMPLE_RATE_HZ, MockVoiceAudioSource, MockVoiceHostBridge,
    PttDuckPolicy, VOICE_FRAME_BYTES_16K, VOICE_FRAME_SAMPLES_16K, VoiceConfig, VoiceEchoCanceller,
    VoiceHudEvent, VoiceMode, VoiceReplyMode, VoiceSessionDeps, VoiceSessionHandle,
    VoiceSessionState, compute_rms, f32_frame_to_pcm16le, sine_wave,
};
use secrecy::SecretString;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio::time::{Instant, sleep, timeout};
use tokio_tungstenite::accept_hdr_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{
    ErrorResponse, Request as ServerRequest, Response as ServerResponse,
};

type TestResult = Result<(), Box<dyn Error>>;

// =============================================================================
// In-Process Mock Gemini Live BidiGenerateContent Server
// =============================================================================

#[derive(Debug, Clone)]
struct RecordedHandshake {
    uri: String,
    query: Option<String>,
    api_key_header: Option<String>,
}

#[derive(Debug, Clone)]
struct MockServerConfig {
    setup_delay_ms: u64,
    resumption_handle_prefix: String,
    on_turn_script: VecDeque<Vec<Value>>,
    on_tool_response_script: VecDeque<Vec<Value>>,
}

impl Default for MockServerConfig {
    fn default() -> Self {
        Self {
            setup_delay_ms: 0,
            resumption_handle_prefix: "resume-handle".to_owned(),
            on_turn_script: VecDeque::new(),
            on_tool_response_script: VecDeque::new(),
        }
    }
}

#[derive(Debug, Clone, Default)]
struct MockServerRecorded {
    handshakes: Vec<RecordedHandshake>,
    setup_messages: Vec<Value>,
    client_contents: Vec<Value>,
    activity_starts: usize,
    activity_ends: usize,
    audio_chunks: Vec<Vec<u8>>,
    tool_responses: Vec<Value>,
}

struct MockGeminiServer {
    endpoint: String,
    config: Arc<Mutex<MockServerConfig>>,
    recorded: Arc<Mutex<MockServerRecorded>>,
    inject_tx: Arc<Mutex<Option<mpsc::UnboundedSender<Value>>>>,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

impl MockGeminiServer {
    #[allow(clippy::too_many_lines)]
    async fn start(initial_config: MockServerConfig) -> Result<Self, Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let endpoint = format!("ws://127.0.0.1:{}/ws/BidiGenerateContent", addr.port());

        let config = Arc::new(Mutex::new(initial_config));
        let recorded = Arc::new(Mutex::new(MockServerRecorded::default()));
        let inject_tx: Arc<Mutex<Option<mpsc::UnboundedSender<Value>>>> =
            Arc::new(Mutex::new(None));
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel::<()>();

        let cfg_clone = Arc::clone(&config);
        let rec_clone = Arc::clone(&recorded);
        let inj_clone = Arc::clone(&inject_tx);

        tokio::spawn(async move {
            let mut conn_idx = 0_u64;
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => break,
                    accept_res = listener.accept() => {
                        let Ok((stream, _peer)) = accept_res else {
                            break;
                        };
                        conn_idx += 1;
                        let rec_conn = Arc::clone(&rec_clone);
                        let cfg_conn = Arc::clone(&cfg_clone);
                        let inj_conn = Arc::clone(&inj_clone);
                        let this_conn = conn_idx;

                        tokio::spawn(async move {
                            let captured = Arc::new(Mutex::new(None::<RecordedHandshake>));
                            let cap_cb = Arc::clone(&captured);
                            let ws_res = accept_hdr_async(
                                stream,
                                move |req: &ServerRequest, resp: ServerResponse| -> std::result::Result<ServerResponse, ErrorResponse> {
                                    let hdr = req
                                        .headers()
                                        .get(GEMINI_API_KEY_HEADER)
                                        .and_then(|v| v.to_str().ok())
                                        .map(ToOwned::to_owned);
                                    let info = RecordedHandshake {
                                        uri: req.uri().to_string(),
                                        query: req.uri().query().map(ToOwned::to_owned),
                                        api_key_header: hdr,
                                    };
                                    if let Ok(mut g) = cap_cb.lock() {
                                        *g = Some(info);
                                    }
                                    Ok(resp)
                                },
                            )
                            .await;

                            let Ok(mut ws) = ws_res else {
                                return;
                            };

                            if let Ok(Some(hs)) = captured.lock().map(|mut g| g.take())
                                && let Ok(mut rec) = rec_conn.lock()
                            {
                                rec.handshakes.push(hs);
                            }

                            let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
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
                                            && ws.send(Message::Text(txt.into())).await.is_err()
                                        {
                                            break;
                                        }
                                    }
                                    incoming = ws.next() => {
                                        let Some(Ok(msg)) = incoming else {
                                            break;
                                        };
                                        match msg {
                                            Message::Text(text) => {
                                                let Ok(val) = serde_json::from_str::<Value>(text.as_str()) else {
                                                    continue;
                                                };
                                                let replies = handle_mock_client_frame(
                                                    &val,
                                                    this_conn,
                                                    &cfg_conn,
                                                    &rec_conn,
                                                ).await;
                                                for reply in replies {
                                                    if let Ok(txt) = serde_json::to_string(&reply)
                                                        && ws.send(Message::Text(txt.into())).await.is_err()
                                                    {
                                                        return;
                                                    }
                                                }
                                            }
                                            Message::Close(_) => {
                                                let _ = ws.close(None).await;
                                                break;
                                            }
                                            _ => {}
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
            config,
            recorded,
            inject_tx,
            shutdown_tx: Some(shutdown_tx),
        })
    }

    fn set_setup_delay_ms(&self, ms: u64) {
        if let Ok(mut g) = self.config.lock() {
            g.setup_delay_ms = ms;
        }
    }

    fn push_turn_reply(&self, frames: Vec<Value>) {
        if let Ok(mut g) = self.config.lock() {
            g.on_turn_script.push_back(frames);
        }
    }

    fn push_tool_response_reply(&self, frames: Vec<Value>) {
        if let Ok(mut g) = self.config.lock() {
            g.on_tool_response_script.push_back(frames);
        }
    }

    fn inject_server_frame(&self, frame: Value) {
        if let Ok(g) = self.inject_tx.lock()
            && let Some(tx) = g.as_ref()
        {
            let _ = tx.send(frame);
        }
    }

    fn recorded(&self) -> MockServerRecorded {
        self.recorded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl Drop for MockGeminiServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

async fn handle_mock_client_frame(
    val: &Value,
    conn_idx: u64,
    cfg: &Arc<Mutex<MockServerConfig>>,
    rec: &Arc<Mutex<MockServerRecorded>>,
) -> Vec<Value> {
    if val.get("setup").is_some() {
        let (delay_ms, prefix) = cfg.lock().map_or_else(
            |_| (0, "resume".to_owned()),
            |g| (g.setup_delay_ms, g.resumption_handle_prefix.clone()),
        );
        if let Ok(mut r) = rec.lock() {
            r.setup_messages.push(val.clone());
        }
        if delay_ms > 0 {
            sleep(Duration::from_millis(delay_ms)).await;
        }
        return vec![
            json!({ "setupComplete": {} }),
            json!({
                "sessionResumptionUpdate": {
                    "newHandle": format!("{prefix}-{conn_idx}"),
                    "resumable": true
                }
            }),
        ];
    }

    if let Some(cc) = val.get("clientContent") {
        if let Ok(mut r) = rec.lock() {
            r.client_contents.push(val.clone());
        }
        if cc.get("turnComplete").and_then(Value::as_bool) == Some(true) {
            return pop_turn_reply(cfg);
        }
        return Vec::new();
    }

    if let Some(ri) = val.get("realtimeInput") {
        if ri.get("activityStart").is_some()
            && let Ok(mut r) = rec.lock()
        {
            r.activity_starts += 1;
        }
        if let Some(audio) = ri.get("audio")
            && let Some(b64) = audio.get("data").and_then(Value::as_str)
            && let Ok(decoded) = BASE64_STANDARD.decode(b64)
            && let Ok(mut r) = rec.lock()
        {
            r.audio_chunks.push(decoded);
        }
        if ri.get("activityEnd").is_some() {
            if let Ok(mut r) = rec.lock() {
                r.activity_ends += 1;
            }
            return pop_turn_reply(cfg);
        }
        return Vec::new();
    }

    if val.get("toolResponse").is_some() {
        if let Ok(mut r) = rec.lock() {
            r.tool_responses.push(val.clone());
        }
        if let Ok(mut g) = cfg.lock()
            && let Some(reply) = g.on_tool_response_script.pop_front()
        {
            return reply;
        }
        return vec![json!({
            "serverContent": {
                "turnComplete": true
            }
        })];
    }

    Vec::new()
}

fn pop_turn_reply(cfg: &Arc<Mutex<MockServerConfig>>) -> Vec<Value> {
    if let Ok(mut g) = cfg.lock()
        && let Some(reply) = g.on_turn_script.pop_front()
    {
        return reply;
    }
    vec![json!({
        "serverContent": {
            "outputTranscription": { "text": "Done.", "finished": true },
            "turnComplete": true
        }
    })]
}

async fn wait_for_state(
    handle: &VoiceSessionHandle,
    target: VoiceSessionState,
    max_wait: Duration,
) -> Result<(), Box<dyn Error>> {
    let deadline = Instant::now() + max_wait;
    while Instant::now() < deadline {
        if handle.state() == target {
            return Ok(());
        }
        sleep(Duration::from_millis(10)).await;
    }
    Err(format!(
        "timed out waiting for state {:?}, current state is {:?}",
        target,
        handle.state()
    )
    .into())
}

async fn recv_matching_event(
    rx: &mut tokio::sync::broadcast::Receiver<VoiceHudEvent>,
    max_wait: Duration,
    mut pred: impl FnMut(&VoiceHudEvent) -> bool,
) -> Result<VoiceHudEvent, Box<dyn Error>> {
    let deadline = Instant::now() + max_wait;
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err("timed out waiting for matching VoiceHudEvent".into());
        }
        let rem = deadline - now;
        match timeout(rem, rx.recv()).await {
            Ok(Ok(ev)) => {
                if pred(&ev) {
                    return Ok(ev);
                }
            }
            Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => {}
            Ok(Err(err)) => return Err(format!("event broadcast closed: {err}").into()),
            Err(_) => return Err("timed out waiting for matching VoiceHudEvent".into()),
        }
    }
}

fn make_24k_sine_base64(samples: usize, freq_hz: f32) -> String {
    let wave = sine_wave(GEMINI_OUTPUT_SAMPLE_RATE_HZ, freq_hz, 0.35, samples);
    let mut bytes = vec![0_u8; wave.len() * 2];
    f32_frame_to_pcm16le(&wave, &mut bytes);
    BASE64_STANDARD.encode(&bytes)
}

// =============================================================================
// T1: DSP + sonora-aec3 ERLE >= 12 dB under 50 ppm clock drift
// =============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn t1_dsp_and_aec3_erle_ge_12db_under_50ppm_clock_drift() -> TestResult {
    // 1. BiquadHpf100Hz verification at 48 kHz and 44.1 kHz.
    for sr in [44_100_u32, 48_000_u32] {
        let mut hpf = BiquadHpf100Hz::new(sr);
        let mut rumble = sine_wave(sr, 28.0, 0.5, sr as usize / 10);
        hpf.process_in_place(&mut rumble);
        let rumble_rms = compute_rms(&rumble[rumble.len() / 2..]);
        assert!(rumble_rms < 0.04, "sr={sr} rumble_rms={rumble_rms}");

        hpf.reset();
        let mut voice = sine_wave(sr, 1_000.0, 0.5, sr as usize / 10);
        hpf.process_in_place(&mut voice);
        let voice_rms = compute_rms(&voice[voice.len() / 2..]);
        assert!((voice_rms - 0.5 * FRAC_1_SQRT_2).abs() < 0.02);
    }

    // 2. AntiAliasedDownsampler (44.1 / 48 kHz -> 16 kHz exact 640 B frames).
    for sr in [44_100_u32, 48_000_u32] {
        let mut ds = AntiAliasedDownsampler::new(sr)?;
        let tone = sine_wave(sr, 600.0, 0.4, sr as usize / 5);
        let frames = ds.push_and_drain_pcm16_frames(&tone);
        assert!(!frames.is_empty(), "expected non-empty frames for sr={sr}");
        for frame in &frames {
            assert_eq!(frame.len(), VOICE_FRAME_BYTES_16K);
        }
    }

    // 3. CubicHermiteUpsampler (24 kHz PCM16LE -> 48 kHz mono f32).
    let src_24k = sine_wave(GEMINI_OUTPUT_SAMPLE_RATE_HZ, 750.0, 0.4, 2_400);
    let mut pcm_24k = vec![0_u8; src_24k.len() * 2];
    f32_frame_to_pcm16le(&src_24k, &mut pcm_24k);
    let mut upsampler = CubicHermiteUpsampler::new(48_000)?;
    let mut out_48k = Vec::new();
    upsampler.process_pcm16le(&pcm_24k, &mut out_48k);
    assert!(out_48k.len() >= 4_780);
    assert!((compute_rms(&out_48k[500..]) - 0.4 * FRAC_1_SQRT_2).abs() < 0.03);

    // 4. sonora-aec3 ERLE >= 12 dB under exact 50 ppm clock drift between far-end DAC & mic ADC!
    let mut aec = VoiceEchoCanceller::new(48_000, false)?;

    #[cfg(feature = "aec")]
    {
        // Generate 6.0 seconds of rhythmically modulated broadband DJ music at 48 kHz (124 BPM
        // pulsing percussion/synth envelope so WebRTC AEC3's stationarity & narrowband detectors
        // see authentic non-stationary music rather than flat unmodulated noise or pure tones).
        let total_secs = 6_usize;
        let far_sr = 48_000_usize;
        let far_total = total_secs * far_sr;
        let mut rng_state = 0x1234_5678_9ABC_DEF0_u64;
        let mut far_mono_48k = Vec::with_capacity(far_total);
        for i in 0..far_total {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let bits = ((rng_state >> 32) as u32) as f32 / (u32::MAX as f32);
            let broadband = bits * 2.0 - 1.0;
            #[allow(clippy::cast_precision_loss)]
            let t = (i as f32) / (far_sr as f32);
            // 124 BPM beat envelope with sharp transients and rhythmic decay (non-stationary).
            let beat_phase = (t * (124.0 / 60.0)).fract();
            let env = if beat_phase < 0.55 {
                (-beat_phase * 5.0).exp() * 0.55 + 0.12
            } else {
                0.04
            };
            far_mono_48k.push((broadband * env).clamp(-0.9, 0.9));
        }

        // Downsample far-end reference cleanly to 16 kHz to synthesize the acoustic room echo path.
        let mut ref_ds = AntiAliasedDownsampler::new(48_000)?;
        let mut far_16k = Vec::new();
        ref_ds.process_f32(&far_mono_48k, &mut far_16k);

        // Acoustic room impulse response (12 ms = 192 samples delay @ 16 kHz + 3 reflections)
        // sampled on a microphone clock drifting by exact +50 ppm (`1.000050`).
        let drift_ratio = 1.0 + 50.0e-6_f64;
        let acoustic_delay = 192_usize;
        let total_frames = 280_usize; // 5.6 seconds of 20 ms frames
        let mut near_before_tail = Vec::new();
        let mut near_after_tail = Vec::new();

        // Prime initial cushion of 10 ms (480 stereo frames @ 48 kHz) into far-end loopback FIFO.
        let mut far_cursor_48k = 0_usize;
        let prime_len = 480_usize;
        let mut stereo_scratch = Vec::with_capacity(960 * 2);
        for &s in &far_mono_48k[..prime_len] {
            stereo_scratch.push(s);
            stereo_scratch.push(s);
        }
        aec.push_far_end_stereo_interleaved(&stereo_scratch);
        far_cursor_48k += prime_len;

        // Track fractional 48 kHz far-end feed advancing at `960 * (1 + 50 ppm)` per 20 ms mic frame.
        let mut far_advance_accum = 0.0_f64;

        for frame_idx in 0..total_frames {
            far_advance_accum += 960.0 * drift_ratio;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let push_48k = far_advance_accum.floor() as usize;
            #[allow(clippy::cast_precision_loss)]
            {
                far_advance_accum -= push_48k as f64;
            }
            let end_48k = (far_cursor_48k + push_48k).min(far_mono_48k.len());
            stereo_scratch.clear();
            for &s in &far_mono_48k[far_cursor_48k..end_48k] {
                stereo_scratch.push(s);
                stereo_scratch.push(s);
            }
            far_cursor_48k = end_48k;
            aec.push_far_end_stereo_interleaved(&stereo_scratch);

            // Synthesize microphone near-end echo frame at exact +50 ppm drifted read positions.
            let mut near_frame = [0.0_f32; VOICE_FRAME_SAMPLES_16K];
            for (k, slot) in near_frame.iter_mut().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let mic_sample_idx = (frame_idx * VOICE_FRAME_SAMPLES_16K + k) as f64;
                let far_pos = mic_sample_idx * drift_ratio;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let base = far_pos.floor() as usize;
                #[allow(clippy::cast_possible_truncation)]
                let frac = (far_pos - far_pos.floor()) as f32;

                let sample_at = |offset: usize| -> f32 {
                    if base >= offset && (base - offset + 1) < far_16k.len() {
                        let i = base - offset;
                        far_16k[i] + (far_16k[i + 1] - far_16k[i]) * frac
                    } else {
                        0.0
                    }
                };
                *slot = 0.50 * sample_at(acoustic_delay) - 0.18 * sample_at(acoustic_delay + 12)
                    + 0.08 * sample_at(acoustic_delay + 29);
            }

            let raw_before = near_frame;
            aec.process_frame_from_fifo(&mut near_frame);

            // Evaluate steady-state converged ERLE over the final 2.5 seconds (frames 150..280).
            if frame_idx >= 150 {
                near_before_tail.extend_from_slice(&raw_before);
                near_after_tail.extend_from_slice(&near_frame);
            }
        }

        let erle_db = compute_erle_db(&near_before_tail, &near_after_tail);
        let aec_delay_ms = aec.estimated_delay_ms();
        let aec_reported_erle = aec.reported_erle_db();
        let drift_ppm = aec.drift_ppm_estimate();
        eprintln!(
            "[T1] sonora-aec3 ERLE @ +50 ppm clock drift = {erle_db:.2} dB \
             (aec_delay_ms={aec_delay_ms}, aec_reported_erle={aec_reported_erle:.2} dB, \
             drift_guard_ppm={drift_ppm:+.2} ppm)"
        );
        assert!(
            erle_db >= 12.0,
            "T1 failed: expected sonora-aec3 ERLE >= 12.0 dB under 50 ppm clock drift, measured {erle_db:.2} dB (aec_delay_ms={aec_delay_ms}, aec_reported_erle={aec_reported_erle:.2}, drift_ppm={drift_ppm:.2}, before_rms={:.4}, after_rms={:.4})",
            compute_rms(&near_before_tail),
            compute_rms(&near_after_tail),
        );
        tracing::info!(erle_db = %format!("{erle_db:.2}"), "T1 sonora-aec3 ERLE @ 50 ppm drift");

        // Verify OffHeadphones bypass passes audio through bit-exact.
        aec.set_bypassed(true);
        assert!(aec.is_bypassed());
        let mut passthrough = [0.25_f32; VOICE_FRAME_SAMPLES_16K];
        let expected = passthrough;
        aec.process_frame_from_fifo(&mut passthrough);
        assert_eq!(passthrough, expected);
    }

    #[cfg(not(feature = "aec"))]
    {
        assert!(aec.is_bypassed());
        let mut passthrough = [0.25_f32; VOICE_FRAME_SAMPLES_16K];
        let expected = passthrough;
        aec.process_frame_from_fifo(&mut passthrough);
        assert_eq!(passthrough, expected);
    }

    Ok(())
}

// =============================================================================
// T2: PTT Duck Policies (Duck15db / PauseDecks / OffHeadphones) + HandsFree VAD
// =============================================================================

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn t2_ptt_duck_policies_and_hands_free_vad() -> TestResult {
    let server = MockGeminiServer::start(MockServerConfig::default()).await?;
    let host = Arc::new(MockVoiceHostBridge::new());
    let (mock_src, feeder) = MockVoiceAudioSource::new(16_000);
    let sink = Arc::new(InMemoryTraceSink::new());

    let cfg = VoiceConfig {
        ws_endpoint: server.endpoint.clone(),
        duck_policy: PttDuckPolicy::Duck15db,
        ..VoiceConfig::default()
    };

    let handle = VoiceSessionHandle::start(VoiceSessionDeps {
        config: cfg,
        api_key: Some(SecretString::from(
            "test-fake-gemini-key-voice-t2-001".to_owned(),
        )),
        secret_store: None,
        host_bridge: Arc::clone(&host) as Arc<dyn opendj_voice::VoiceHostBridge>,
        audio_source: Some(Box::new(mock_src)),
        loopback_reader: None,
        aux_monitor_writer: None,
        trace_sink: sink as Arc<dyn TraceSink>,
        redactor: SecretRedactor::new(),
        plan_id: None,
    })?;

    // Lazy mic invariant: mic MUST be off before first activation!
    assert!(!feeder.is_running());
    assert_eq!(feeder.start_count(), 0);

    // 1. Duck15db: PTT-down -> -15 dB under VOICE_DUCK_GROUP_ID (50 ms); PTT-up -> 0 dB (200 ms).
    handle.connect_now()?;
    wait_for_state(&handle, VoiceSessionState::Ready, Duration::from_secs(3)).await?;

    handle.ptt_down()?;
    wait_for_state(
        &handle,
        VoiceSessionState::Listening,
        Duration::from_secs(3),
    )
    .await?;
    {
        let snap = host.snapshot();
        assert_eq!(snap.duck_calls.len(), 1);
        assert_eq!(snap.duck_calls[0].group_id, VOICE_DUCK_GROUP_ID);
        assert!((snap.duck_calls[0].target_db - (-15.0)).abs() < 1e-4);
        assert_eq!(snap.duck_calls[0].duration_ms, 50);
    }

    handle.ptt_up()?;
    wait_for_state(&handle, VoiceSessionState::Ready, Duration::from_secs(3)).await?;
    {
        let snap = host.snapshot();
        assert_eq!(snap.duck_calls.len(), 2);
        assert_eq!(snap.duck_calls[1].group_id, VOICE_DUCK_GROUP_ID);
        assert!(snap.duck_calls[1].target_db.abs() < 1e-4);
        assert_eq!(snap.duck_calls[1].duration_ms, 200);
        // Mic deactivated cleanly on PTT-up!
        assert!(!feeder.is_running());
    }

    // 2. PauseDecks: pauses playing Deck A on PTT-down, resumes Deck A on PTT-up.
    handle.set_duck_policy(PttDuckPolicy::PauseDecks)?;
    handle.ptt_down()?;
    wait_for_state(
        &handle,
        VoiceSessionState::Listening,
        Duration::from_secs(3),
    )
    .await?;
    assert!(!host.snapshot().context.engine.deck_a.playing);
    assert_eq!(host.snapshot().pause_calls.len(), 1);

    handle.ptt_up()?;
    wait_for_state(&handle, VoiceSessionState::Ready, Duration::from_secs(3)).await?;
    assert!(host.snapshot().context.engine.deck_a.playing);
    assert_eq!(host.snapshot().resume_calls.len(), 1);

    // 3. OffHeadphones: neither ducks nor pauses playing decks.
    let ducks_before = host.snapshot().duck_calls.len();
    let pauses_before = host.snapshot().pause_calls.len();
    handle.set_duck_policy(PttDuckPolicy::OffHeadphones)?;
    handle.ptt_down()?;
    wait_for_state(
        &handle,
        VoiceSessionState::Listening,
        Duration::from_secs(3),
    )
    .await?;
    assert_eq!(host.snapshot().duck_calls.len(), ducks_before);
    assert_eq!(host.snapshot().pause_calls.len(), pauses_before);
    assert!(host.snapshot().context.engine.deck_a.playing);
    handle.ptt_up()?;
    wait_for_state(&handle, VoiceSessionState::Ready, Duration::from_secs(3)).await?;

    // 4. HandsFree VAD (150 ms pre-roll + 600 ms hangover).
    let starts_before = server.recorded().activity_starts;
    let ends_before = server.recorded().activity_ends;
    let chunks_before = server.recorded().audio_chunks.len();

    handle.set_mode(VoiceMode::HandsFree)?;
    sleep(Duration::from_millis(40)).await;
    assert!(feeder.is_running());

    // Push 10 silent frames (200 ms -> populates 8-frame 150 ms pre-roll), 6 speech frames (120 ms),
    // and 32 silent frames (640 ms -> triggers 600 ms = 30-frame hangover end!).
    feeder.push_silence(10 * VOICE_FRAME_SAMPLES_16K);
    let speech = sine_wave(16_000, 800.0, 0.25, 6 * VOICE_FRAME_SAMPLES_16K);
    feeder.push_samples(&speech);
    feeder.push_silence(32 * VOICE_FRAME_SAMPLES_16K);

    let deadline = Instant::now() + Duration::from_secs(4);
    while Instant::now() < deadline {
        if server.recorded().activity_ends > ends_before {
            break;
        }
        sleep(Duration::from_millis(25)).await;
    }

    let rec = server.recorded();
    assert_eq!(rec.activity_starts, starts_before + 1);
    assert_eq!(rec.activity_ends, ends_before + 1);
    let sent_chunks = rec.audio_chunks.len() - chunks_before;
    // Expected: 8 pre-roll + 6 speech + 29 hangover frames = 43 frames (no clipped onset!).
    assert!(
        sent_chunks >= 40,
        "expected >= 40 VAD frames (150ms pre-roll + speech + 600ms hangover), got {sent_chunks}"
    );
    drop(rec);

    handle.stop().await?;
    Ok(())
}

// =============================================================================
// T3: 45s Proactive Idle Close + resumption_handle + 2s PreConnectPcmRing Flush
// =============================================================================

#[tokio::test]
async fn t3_proactive_idle_close_resumption_and_2s_preconnect_ring() -> TestResult {
    let server = MockGeminiServer::start(MockServerConfig {
        resumption_handle_prefix: "idle-resume-token".to_owned(),
        ..MockServerConfig::default()
    })
    .await?;

    let host = Arc::new(MockVoiceHostBridge::new());
    let (mock_src, feeder) = MockVoiceAudioSource::new(16_000);
    let sink = Arc::new(InMemoryTraceSink::new());

    let cfg = VoiceConfig {
        ws_endpoint: server.endpoint.clone(),
        idle_close_override_ms: Some(150),
        preconnect_ring_secs: 2,
        ..VoiceConfig::default()
    };

    let handle = VoiceSessionHandle::start(VoiceSessionDeps {
        config: cfg,
        api_key: Some(SecretString::from(
            "test-fake-gemini-key-voice-t3-001".to_owned(),
        )),
        secret_store: None,
        host_bridge: Arc::clone(&host) as Arc<dyn opendj_voice::VoiceHostBridge>,
        audio_source: Some(Box::new(mock_src)),
        loopback_reader: None,
        aux_monitor_writer: None,
        trace_sink: sink as Arc<dyn TraceSink>,
        redactor: SecretRedactor::new(),
        plan_id: None,
    })?;

    let mut events = handle.subscribe_events();
    handle.connect_now()?;
    wait_for_state(&handle, VoiceSessionState::Ready, Duration::from_secs(3)).await?;

    // Wait for proactive idle close to fire and preserve resumption_handle.
    let idle_ev = recv_matching_event(&mut events, Duration::from_secs(3), |ev| {
        matches!(ev, VoiceHudEvent::IdleClosed { .. })
    })
    .await?;
    assert!(matches!(
        idle_ev,
        VoiceHudEvent::IdleClosed {
            resumption_handle_saved: true
        }
    ));
    wait_for_state(&handle, VoiceSessionState::Idle, Duration::from_secs(2)).await?;
    assert_eq!(handle.stats().idle_close_count, 1);
    assert!(handle.stats().has_resumption_handle);
    assert!(!feeder.is_running());

    // Delay setupComplete by 120 ms on reconnect so PTT speech buffers in PreConnectPcmRing!
    server.set_setup_delay_ms(120);

    // Push 8 distinct 20 ms frames right on PTT-down while WS is Connecting/SetupPending.
    handle.ptt_down()?;
    let tone = sine_wave(16_000, 600.0, 0.3, 8 * VOICE_FRAME_SAMPLES_16K);
    feeder.push_samples(&tone);

    // Wait until WS finishes setupComplete, flushes PreConnectPcmRing, and enters Listening.
    wait_for_state(
        &handle,
        VoiceSessionState::Listening,
        Duration::from_secs(3),
    )
    .await?;
    sleep(Duration::from_millis(50)).await;
    handle.ptt_up()?;
    wait_for_state(&handle, VoiceSessionState::Ready, Duration::from_secs(3)).await?;

    let stats = handle.stats();
    assert_eq!(stats.connect_count, 2);
    assert!(
        stats.preconnect_frames_flushed > 0,
        "expected pre-connect PCM ring to buffer and flush initial PTT frames during reconnect"
    );

    let rec = server.recorded();
    assert_eq!(rec.setup_messages.len(), 2);
    assert_eq!(
        rec.setup_messages[1]["setup"]["sessionResumption"]["handle"],
        "idle-resume-token-1"
    );
    assert!(
        rec.audio_chunks.len() >= 8,
        "expected all 8 pre-connect frames delivered with zero speech loss, got {}",
        rec.audio_chunks.len()
    );
    assert_eq!(rec.activity_starts, 1);
    assert_eq!(rec.activity_ends, 1);
    assert!(
        !rec.client_contents.is_empty(),
        "expected structured telemetry context snapshot injected before audio"
    );
    drop(rec);

    handle.stop().await?;
    Ok(())
}

// =============================================================================
// T4: GoAway Graceful Reconnect + x-goog-api-key Header (Zero URL Key!)
// =============================================================================

#[tokio::test]
async fn t4_go_away_graceful_reconnect_and_header_only_auth() -> TestResult {
    let secret_key = "test-fake-gemini-key-voice-t4-header-001";
    let server = MockGeminiServer::start(MockServerConfig {
        resumption_handle_prefix: "goaway-handle".to_owned(),
        ..MockServerConfig::default()
    })
    .await?;

    let host = Arc::new(MockVoiceHostBridge::new());
    let sink = Arc::new(InMemoryTraceSink::new());

    let cfg = VoiceConfig {
        ws_endpoint: server.endpoint.clone(),
        ..VoiceConfig::default()
    };

    let handle = VoiceSessionHandle::start(VoiceSessionDeps {
        config: cfg,
        api_key: Some(SecretString::from(secret_key.to_owned())),
        secret_store: None,
        host_bridge: Arc::clone(&host) as Arc<dyn opendj_voice::VoiceHostBridge>,
        audio_source: None,
        loopback_reader: None,
        aux_monitor_writer: None,
        trace_sink: sink as Arc<dyn TraceSink>,
        redactor: SecretRedactor::new(),
        plan_id: None,
    })?;

    let mut events = handle.subscribe_events();
    handle.connect_now()?;
    wait_for_state(&handle, VoiceSessionState::Ready, Duration::from_secs(3)).await?;

    // Wait briefly so sessionResumptionUpdate is processed before GoAway.
    let deadline = Instant::now() + Duration::from_secs(2);
    while !handle.stats().has_resumption_handle && Instant::now() < deadline {
        sleep(Duration::from_millis(10)).await;
    }
    assert!(handle.stats().has_resumption_handle);

    // Server sends GoAway -> client MUST reconnect transparently preserving resumption_handle!
    server.inject_server_frame(json!({
        "goAway": { "timeLeft": "10s" }
    }));

    let mut saw_go_away = false;
    let mut saw_reconnecting = false;
    let mut saw_reconnected = false;
    let mut saw_error = false;
    let ev_deadline = Instant::now() + Duration::from_secs(4);
    while Instant::now() < ev_deadline && !(saw_go_away && saw_reconnecting && saw_reconnected) {
        if let Ok(Ok(ev)) = timeout(Duration::from_millis(100), events.recv()).await {
            match ev {
                VoiceHudEvent::GoAwayReceived {
                    reconnecting: true, ..
                } => saw_go_away = true,
                VoiceHudEvent::StateChanged {
                    to: VoiceSessionState::Reconnecting,
                    ..
                } => saw_reconnecting = true,
                VoiceHudEvent::Reconnected { resumed: true } => saw_reconnected = true,
                VoiceHudEvent::Error { .. } => saw_error = true,
                _ => {}
            }
        }
    }

    assert!(saw_go_away, "expected GoAwayReceived event");
    assert!(saw_reconnecting, "expected Reconnecting state transition");
    assert!(saw_reconnected, "expected Reconnected(resumed=true) event");
    assert!(!saw_error, "GoAway reconnect must NEVER error the user");
    wait_for_state(&handle, VoiceSessionState::Ready, Duration::from_secs(2)).await?;

    // Verify follow-up turn works seamlessly on the resumed session.
    handle.send_text_turn("What BPM is Deck A at?")?;
    let _ = recv_matching_event(&mut events, Duration::from_secs(3), |ev| {
        matches!(
            ev,
            VoiceHudEvent::TurnCompleted {
                status: AiTraceStatus::Ok,
                ..
            }
        )
    })
    .await?;

    let rec = server.recorded();
    assert_eq!(rec.handshakes.len(), 2);
    for (idx, hs) in rec.handshakes.iter().enumerate() {
        assert_eq!(
            hs.api_key_header.as_deref(),
            Some(secret_key),
            "connection #{idx} missing x-goog-api-key header"
        );
        assert!(
            hs.query.is_none(),
            "connection #{idx} leaked URL query: {:?}",
            hs.query
        );
        assert!(
            !hs.uri.contains(secret_key),
            "connection #{idx} leaked API key in URI"
        );
    }
    assert_eq!(
        rec.setup_messages[1]["setup"]["sessionResumption"]["handle"],
        "goaway-handle-1"
    );
    drop(rec);

    handle.stop().await?;
    Ok(())
}

// =============================================================================
// T5: Spoken vs SilentVisual Live Toggle (ZERO Reconnect!) + AuxMonitor & Barge-In
// =============================================================================

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn t5_spoken_vs_silent_visual_live_toggle_zero_reconnect() -> TestResult {
    let server = MockGeminiServer::start(MockServerConfig::default()).await?;
    let host = Arc::new(MockVoiceHostBridge::new());
    let sink = Arc::new(InMemoryTraceSink::new());

    // Wire a real opendj-audio engine with 192,000-frame AuxMonitorWriter @ 48 kHz!
    let (mut engine_handle, mut renderer) = create_engine(EngineConfig {
        output_sample_rate_hz: 48_000,
        max_block_frames: 512,
        loopback_capacity_frames: 16_384,
        aux_monitor_capacity_frames: 192_000,
        ..EngineConfig::default()
    })?;
    let aux_writer = engine_handle
        .take_aux_monitor_writer()
        .ok_or("expected AuxMonitorWriter")?;

    // Turn 1 (Spoken): server issues a toolCall, then responds with 24 kHz audio (NO turnComplete
    // yet so client enters Speaking and we can test clickless barge-in!).
    let audio_b64_turn1 = make_24k_sine_base64(2_400, 440.0);
    server.push_turn_reply(vec![json!({
        "toolCall": {
            "functionCalls": [{
                "id": "call-spoken-1",
                "name": "schedule_mixer_ramps",
                "args": {
                    "ramps": [{ "deck": "b", "param": "eq_low", "target_value": -48.0 }]
                }
            }]
        }
    })]);
    server.push_tool_response_reply(vec![json!({
        "serverContent": {
            "modelTurn": {
                "role": "model",
                "parts": [{
                    "inlineData": {
                        "mimeType": "audio/pcm;rate=24000",
                        "data": audio_b64_turn1
                    }
                }]
            },
            "outputTranscription": { "text": "Cut Deck B lows.", "finished": true }
        }
    })]);

    let cfg = VoiceConfig {
        ws_endpoint: server.endpoint.clone(),
        reply_mode: VoiceReplyMode::Spoken,
        ..VoiceConfig::default()
    };

    let handle = VoiceSessionHandle::start(VoiceSessionDeps {
        config: cfg,
        api_key: Some(SecretString::from(
            "test-fake-gemini-key-voice-t5-001".to_owned(),
        )),
        secret_store: None,
        host_bridge: Arc::clone(&host) as Arc<dyn opendj_voice::VoiceHostBridge>,
        audio_source: None,
        loopback_reader: None,
        aux_monitor_writer: Some(aux_writer),
        trace_sink: sink as Arc<dyn TraceSink>,
        redactor: SecretRedactor::new(),
        plan_id: None,
    })?;

    let mut events = handle.subscribe_events();
    handle.connect_now()?;
    wait_for_state(&handle, VoiceSessionState::Ready, Duration::from_secs(3)).await?;

    // Trigger Turn 1 in Spoken mode.
    handle.send_text_turn("Cut Deck B bass")?;
    wait_for_state(&handle, VoiceSessionState::Speaking, Duration::from_secs(3)).await?;
    let spoken_written = handle.stats().aux_frames_written;
    assert!(
        spoken_written >= 4_500,
        "expected upsampled 48 kHz voice audio in AuxMonitorWriter, got {spoken_written}"
    );

    // Pump real audio engine renderer to verify upsampled voice audio renders cleanly!
    let mut stereo_out = vec![0.0_f32; 512 * 2];
    renderer.render_block(&mut stereo_out);
    assert!(
        stereo_out.iter().any(|s| s.abs() > 1e-3),
        "expected non-zero aux monitor voice reply audio from real AudioRenderer"
    );

    // Trigger clickless barge-in via PTT-down while Speaking!
    handle.ptt_down()?;
    let _ = recv_matching_event(&mut events, Duration::from_secs(3), |ev| {
        matches!(ev, VoiceHudEvent::BargeIn { .. })
    })
    .await?;
    assert!(
        host.snapshot().flush_aux_count >= 1,
        "expected FlushAuxMonitor on barge-in"
    );
    handle.ptt_up()?;
    wait_for_state(&handle, VoiceSessionState::Ready, Duration::from_secs(3)).await?;

    // Live-toggle Spoken -> SilentVisual with ZERO WebSocket reconnect!
    let connects_before = handle.stats().connect_count;
    let aux_before_silent = handle.stats().aux_frames_written;
    handle.set_reply_mode(VoiceReplyMode::SilentVisual)?;
    let _ = recv_matching_event(&mut events, Duration::from_secs(2), |ev| {
        matches!(
            ev,
            VoiceHudEvent::ReplyModeChanged {
                reply_mode: VoiceReplyMode::SilentVisual
            }
        )
    })
    .await?;

    // Script Turn 2 (SilentVisual): toolCall + 24 kHz audio bytes that MUST be dropped!
    let audio_b64_turn2 = make_24k_sine_base64(2_400, 880.0);
    server.push_turn_reply(vec![json!({
        "toolCall": {
            "functionCalls": [{
                "id": "call-silent-2",
                "name": "schedule_deck_loop",
                "args": { "deck": "a", "action": "engage_beat_loop", "beats": 8.0 }
            }]
        }
    })]);
    server.push_tool_response_reply(vec![json!({
        "serverContent": {
            "modelTurn": {
                "role": "model",
                "parts": [{
                    "inlineData": {
                        "mimeType": "audio/pcm;rate=24000",
                        "data": audio_b64_turn2
                    }
                }]
            },
            "turnComplete": true
        }
    })]);

    handle.send_text_turn("Loop Deck A 8 bars")?;
    let _ = recv_matching_event(&mut events, Duration::from_secs(3), |ev| {
        matches!(ev, VoiceHudEvent::TurnCompleted { .. })
    })
    .await?;

    let stats_after = handle.stats();
    assert_eq!(
        stats_after.connect_count, connects_before,
        "Spoken <-> SilentVisual toggle MUST NOT reconnect WebSocket!"
    );
    assert_eq!(
        stats_after.aux_frames_written, aux_before_silent,
        "SilentVisual mode MUST write ZERO frames to AuxMonitorWriter!"
    );
    assert!(
        stats_after.silent_audio_chunks_dropped >= 1,
        "SilentVisual mode must explicitly drop incoming server audio chunks"
    );

    // Verify toolResponse scheduling values on the server wire!
    let rec = server.recorded();
    assert_eq!(rec.tool_responses.len(), 2);
    assert_eq!(
        rec.tool_responses[0]["toolResponse"]["functionResponses"][0]["scheduling"],
        "WHEN_IDLE"
    );
    assert_eq!(
        rec.tool_responses[1]["toolResponse"]["functionResponses"][0]["scheduling"],
        "SILENT"
    );
    drop(rec);

    handle.stop().await?;
    Ok(())
}

// =============================================================================
// T6: replay_audition_blend (4-32 bars + re-arm) + Esc abort + Cmd+Z undo
// =============================================================================

#[tokio::test]
async fn t6_replay_audition_blend_esc_abort_and_cmd_z_undo() -> TestResult {
    let server = MockGeminiServer::start(MockServerConfig::default()).await?;
    let host = Arc::new(MockVoiceHostBridge::new());
    let sink = Arc::new(InMemoryTraceSink::new());

    // Pre-engage monitor ducking under VOICE_DUCK_GROUP_ID to prove Esc & Cmd+Z NEVER clear it!
    host.with_state_mut(|s| {
        s.monitor_duck_db = -15.0;
        s.context.engine.master_monitor_duck_db = -15.0;
        s.context.engine.monitor_duck_active = true;
    });
    let initial_a_frame = host.snapshot().context.engine.deck_a.sample_pos;

    server.push_turn_reply(vec![json!({
        "toolCall": {
            "functionCalls": [
                {
                    "id": "call-replay-1",
                    "name": "replay_audition_blend",
                    "args": { "rewind_bars": 16, "rearm_automation": true }
                },
                {
                    "id": "call-abort-2",
                    "name": "abort_pending_automation",
                    "args": { "preserve_monitor_duck": false }
                },
                {
                    "id": "call-replay-3",
                    "name": "replay_audition_blend",
                    "args": { "rewind_bars": 8, "rearm_automation": true }
                },
                {
                    "id": "call-undo-4",
                    "name": "undo_last_action",
                    "args": { "restore_playhead": false }
                }
            ]
        }
    })]);
    server.push_tool_response_reply(vec![json!({
        "serverContent": {
            "outputTranscription": { "text": "Replayed, aborted, and undone.", "finished": true },
            "turnComplete": true
        }
    })]);

    let handle = VoiceSessionHandle::start(VoiceSessionDeps {
        config: VoiceConfig {
            ws_endpoint: server.endpoint.clone(),
            ..VoiceConfig::default()
        },
        api_key: Some(SecretString::from(
            "test-fake-gemini-key-voice-t6-001".to_owned(),
        )),
        secret_store: None,
        host_bridge: Arc::clone(&host) as Arc<dyn opendj_voice::VoiceHostBridge>,
        audio_source: None,
        loopback_reader: None,
        aux_monitor_writer: None,
        trace_sink: sink as Arc<dyn TraceSink>,
        redactor: SecretRedactor::new(),
        plan_id: None,
    })?;

    let mut events = handle.subscribe_events();
    handle.send_text_turn("Replay 16 bars, then abort, replay 8, undo")?;
    let _ = recv_matching_event(&mut events, Duration::from_secs(3), |ev| {
        matches!(ev, VoiceHudEvent::TurnCompleted { .. })
    })
    .await?;

    let snap = host.snapshot();
    assert_eq!(snap.replay_history.len(), 2);
    assert_eq!(snap.replay_history[0].rewound_bars, 16);
    assert_eq!(snap.replay_history[0].curves_rearmed, 4);
    assert!(snap.replay_history[0].deck_a_frame < initial_a_frame);
    assert_eq!(snap.replay_history[1].rewound_bars, 8);
    // Active automation groups cleared after Esc abort + Cmd+Z undo of second replay!
    assert_eq!(snap.active_groups, Vec::<u32>::new());
    // VOICE_DUCK_GROUP_ID monitor ducking MUST remain intact after both Esc and Cmd+Z!
    assert!((snap.monitor_duck_db - (-15.0)).abs() < 1e-4);

    let rec = server.recorded();
    assert_eq!(rec.tool_responses.len(), 4);
    // Verify Esc forced preserve_monitor_duck = true even when tool args requested false.
    assert_eq!(
        rec.tool_responses[1]["toolResponse"]["functionResponses"][0]["response"]["details"]["preserve_monitor_duck"],
        true
    );
    drop(rec);

    handle.stop().await?;
    Ok(())
}

// =============================================================================
// T7: save_blend_and_bake_cues Collision Gate -> BakeConfirmationRequired
// =============================================================================

#[tokio::test]
async fn t7_save_blend_and_bake_cues_collision_gate() -> TestResult {
    let server = MockGeminiServer::start(MockServerConfig::default()).await?;
    let host = Arc::new(MockVoiceHostBridge::new());
    host.set_bake_conflicts(vec![
        BakeConflictSummary {
            track_label: "Deck A - Angel Dust".to_owned(),
            proposed_cue_comment: "Outro Active Loop (8 bar)".to_owned(),
            conflict_kind: "active_loop_collision".to_owned(),
            existing_in_time_ms: Some(184_200),
            existing_comment: Some("DJ Saved Active Loop".to_owned()),
            slot_index: None,
        },
        BakeConflictSummary {
            track_label: "Deck B - Midnight Roller".to_owned(),
            proposed_cue_comment: "Mix-In Hot Cue A".to_owned(),
            conflict_kind: "hot_cue_slot_overwrite".to_owned(),
            existing_in_time_ms: Some(16_000),
            existing_comment: Some("Drop A".to_owned()),
            slot_index: Some(0),
        },
    ]);

    let sink = Arc::new(InMemoryTraceSink::new());
    server.push_turn_reply(vec![json!({
        "toolCall": {
            "functionCalls": [{
                "id": "call-bake-1",
                "name": "save_blend_and_bake_cues",
                "args": {
                    "target_hardware": "cdj3000",
                    "label": "Sunrise Transition",
                    "allow_overwrite": true
                }
            }]
        }
    })]);
    server.push_tool_response_reply(vec![json!({
        "serverContent": {
            "outputTranscription": {
                "text": "Active loop conflict detected. Please confirm in Bake Cues modal.",
                "finished": true
            },
            "turnComplete": true
        }
    })]);

    let handle = VoiceSessionHandle::start(VoiceSessionDeps {
        config: VoiceConfig {
            ws_endpoint: server.endpoint.clone(),
            ..VoiceConfig::default()
        },
        api_key: Some(SecretString::from(
            "test-fake-gemini-key-voice-t7-001".to_owned(),
        )),
        secret_store: None,
        host_bridge: Arc::clone(&host) as Arc<dyn opendj_voice::VoiceHostBridge>,
        audio_source: None,
        loopback_reader: None,
        aux_monitor_writer: None,
        trace_sink: sink as Arc<dyn TraceSink>,
        redactor: SecretRedactor::new(),
        plan_id: None,
    })?;

    let mut events = handle.subscribe_events();
    handle.send_text_turn("Save this blend and bake cues for CDJ-3000")?;

    let bake_ev = recv_matching_event(&mut events, Duration::from_secs(3), |ev| {
        matches!(ev, VoiceHudEvent::BakeConfirmationRequired { .. })
    })
    .await?;

    match bake_ev {
        VoiceHudEvent::BakeConfirmationRequired { conflicts, .. } => {
            assert_eq!(conflicts.len(), 2);
            assert_eq!(conflicts[0].conflict_kind, "active_loop_collision");
            assert_eq!(conflicts[1].conflict_kind, "hot_cue_slot_overwrite");
            assert_eq!(conflicts[1].slot_index, Some(0));
        }
        other => return Err(format!("unexpected event: {other:?}").into()),
    }

    // Wait for turn completion so server has received the client's toolResponse frame.
    let _ = recv_matching_event(&mut events, Duration::from_secs(3), |ev| {
        matches!(ev, VoiceHudEvent::TurnCompleted { .. })
    })
    .await?;

    // Zero silent cue writes occurred!
    assert_eq!(host.snapshot().baked_cue_writes, 0);

    let rec = server.recorded();
    assert_eq!(
        rec.tool_responses[0]["toolResponse"]["functionResponses"][0]["response"]["status"],
        "confirmation_required"
    );
    drop(rec);

    handle.stop().await?;
    Ok(())
}

// =============================================================================
// T8: Unified AI Trace Parity (SQLite V3 + JSONL Eval Export + Zero Secret/PCM Leak)
// =============================================================================

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn t8_unified_ai_trace_parity_sqlite_v3_and_eval_jsonl() -> TestResult {
    let secret_key = "test-fake-gemini-key-voice-t8-no-leak-001";
    let db = Arc::new(LibraryDb::open_in_memory()?);
    let trace_sink = Arc::new(DbTraceSink::new(Arc::clone(&db)));
    let redactor = SecretRedactor::new();

    let server = MockGeminiServer::start(MockServerConfig::default()).await?;
    let host = Arc::new(MockVoiceHostBridge::new());
    let (mock_src, feeder) = MockVoiceAudioSource::new(16_000);

    // Distinct raw PCM pattern so we can prove ZERO raw PCM bytes ever enter SQLite or JSONL!
    let raw_pcm_sentinel_bytes = [0x5A_u8, 0xA5_u8].repeat(VOICE_FRAME_SAMPLES_16K);
    let raw_pcm_b64_needle = BASE64_STANDARD.encode(&raw_pcm_sentinel_bytes)[..16].to_owned();

    // Server echoes back the secret key inside inputTranscription (testing redaction!) + toolCall.
    server.push_turn_reply(vec![
        json!({
            "serverContent": {
                "inputTranscription": {
                    "text": format!("Suggest next track using {secret_key}"),
                    "finished": true
                }
            },
            "usageMetadata": {
                "promptTokenCount": 310,
                "responseTokenCount": 85,
                "cachedContentTokenCount": 120,
                "totalTokenCount": 395
            }
        }),
        json!({
            "toolCall": {
                "functionCalls": [{
                    "id": "call-pivot-1",
                    "name": "suggest_next_tracks",
                    "args": { "lane": "maintain", "top_n": 3 }
                }]
            }
        }),
    ]);
    server.push_tool_response_reply(vec![json!({
        "serverContent": {
            "outputTranscription": {
                "text": "Try Deep Groove by Club Space in 10B at 124 BPM.",
                "finished": true
            },
            "turnComplete": true
        }
    })]);

    let handle = VoiceSessionHandle::start(VoiceSessionDeps {
        config: VoiceConfig {
            ws_endpoint: server.endpoint.clone(),
            allow_debug_pcm_trace: false,
            ..VoiceConfig::default()
        },
        api_key: Some(SecretString::from(secret_key.to_owned())),
        secret_store: None,
        host_bridge: Arc::clone(&host) as Arc<dyn opendj_voice::VoiceHostBridge>,
        audio_source: Some(Box::new(mock_src)),
        loopback_reader: None,
        aux_monitor_writer: None,
        trace_sink: trace_sink as Arc<dyn TraceSink>,
        redactor: redactor.clone(),
        plan_id: None,
    })?;

    let mut events = handle.subscribe_events();
    handle.connect_now()?;
    wait_for_state(&handle, VoiceSessionState::Ready, Duration::from_secs(3)).await?;

    handle.ptt_down()?;
    wait_for_state(
        &handle,
        VoiceSessionState::Listening,
        Duration::from_secs(3),
    )
    .await?;
    // Feed real audio samples matching our sentinel pattern.
    let mut pcm_samples = Vec::with_capacity(VOICE_FRAME_SAMPLES_16K * 2);
    opendj_voice::pcm16le_to_f32(&raw_pcm_sentinel_bytes, &mut pcm_samples);
    feeder.push_samples(&pcm_samples);
    sleep(Duration::from_millis(60)).await;
    handle.ptt_up()?;

    let completed = recv_matching_event(&mut events, Duration::from_secs(3), |ev| {
        matches!(ev, VoiceHudEvent::TurnCompleted { .. })
    })
    .await?;

    let trace_id = match completed {
        VoiceHudEvent::TurnCompleted {
            trace_id, status, ..
        } => {
            assert_eq!(status, AiTraceStatus::Ok);
            trace_id
        }
        other => return Err(format!("unexpected event: {other:?}").into()),
    };

    // 1. Verify SQLite V3 `ai_traces` row (`source = 'voice'`).
    let listed = db.list_ai_traces(&AiTraceFilter {
        source: Some(AiTraceSource::Voice),
        ..AiTraceFilter::default()
    })?;
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].trace_id, trace_id);
    assert_eq!(listed[0].source, AiTraceSource::Voice);
    assert_eq!(listed[0].provider, AiProviderKind::Gemini);
    assert_eq!(listed[0].model, "gemini-live-1");
    assert_eq!(listed[0].input_tokens, 310);
    assert_eq!(listed[0].output_tokens, 85);
    assert_eq!(listed[0].cached_tokens, 120);

    // 2. Verify SQLite V3 `ai_trace_spans` tree (VoiceTurn root + LlmCall + ToolCall).
    let detail = db
        .get_ai_trace_detail(&trace_id)?
        .ok_or("expected voice trace detail in SQLite V3")?;
    assert_eq!(detail.spans.len(), 3);
    assert!(
        detail
            .spans
            .iter()
            .any(|s| s.span_kind == AiSpanKind::VoiceTurn && s.parent_span_id.is_none())
    );
    let llm_span = detail
        .spans
        .iter()
        .find(|s| s.span_kind == AiSpanKind::LlmCall)
        .ok_or("missing LlmCall span")?;
    let llm_attrs: Value = serde_json::from_str(&llm_span.attributes_json)?;
    assert_eq!(llm_attrs["gen_ai.provider.name"], "gemini");
    assert_eq!(llm_attrs["gen_ai.operation.name"], "bidi_generate_content");
    assert_eq!(llm_attrs["opendj.voice.pcm_persisted"], false);
    assert!(
        detail
            .spans
            .iter()
            .any(|s| s.span_kind == AiSpanKind::ToolCall && s.name == "suggest_next_tracks")
    );

    // 3. Export via `opendj_ai::export_trace_as_eval_case` + JSONL and verify ZERO leaks!
    let eval_case = export_trace_as_eval_case(&db, &trace_id, &redactor, &[])?;
    let jsonl = export_eval_case_jsonl(&eval_case, &redactor)?;
    let parsed = parse_eval_case_jsonl(&jsonl)?;
    assert_eq!(parsed.trace.trace_id, trace_id);
    assert_eq!(parsed.trace.source, AiTraceSource::Voice);

    assert!(
        !jsonl.contains(secret_key),
        "CRITICAL: leaked API key in exported JSONL!"
    );
    assert!(
        !jsonl.contains(&raw_pcm_b64_needle),
        "CRITICAL: leaked raw PCM base64 bytes in exported JSONL!"
    );
    for span in &detail.spans {
        let joined = format!(
            "{} {:?} {:?}",
            span.attributes_json, span.input_json, span.output_json
        );
        assert!(
            !joined.contains(secret_key),
            "leaked API key in SQLite span"
        );
        assert!(
            !joined.contains(&raw_pcm_b64_needle),
            "leaked raw PCM bytes in SQLite span"
        );
    }

    handle.stop().await?;
    Ok(())
}
