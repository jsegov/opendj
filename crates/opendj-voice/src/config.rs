//! Runtime configuration, canonical wire enums, and validation for `opendj-voice`.

use std::fmt;
use std::str::FromStr;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::{Result, VoiceError};

/// Default Gemini Live production audio model (`"gemini-live-1"`).
pub const DEFAULT_VOICE_MODEL: &str = opendj_ai::DEFAULT_VOICE_MODEL;

/// Canonical Gemini Live `BidiGenerateContent` v1beta WebSocket endpoint.
///
/// Authentication MUST always be attached via the `x-goog-api-key` HTTP header — never appended
/// as a `?key=...` URL query parameter.
pub const DEFAULT_GEMINI_LIVE_WS_ENDPOINT: &str = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";

/// Input PCM sample rate expected by Gemini Live (`16_000 Hz`, mono, signed 16-bit LE).
pub const GEMINI_INPUT_SAMPLE_RATE_HZ: u32 = 16_000;

/// Output PCM sample rate emitted by Gemini Live (`24_000 Hz`, mono, signed 16-bit LE).
pub const GEMINI_OUTPUT_SAMPLE_RATE_HZ: u32 = 24_000;

/// Duration of each outbound voice audio frame in milliseconds (`20 ms`).
pub const VOICE_FRAME_MS: u32 = 20;

/// Exact mono sample count per `20 ms` frame at `16_000 Hz` (`320` samples).
pub const VOICE_FRAME_SAMPLES_16K: usize = 320;

/// Exact byte length per `20 ms` PCM16LE frame at `16_000 Hz` (`640` bytes).
pub const VOICE_FRAME_BYTES_16K: usize = VOICE_FRAME_SAMPLES_16K * 2;

/// Recommended `opendj_audio::EngineConfig::loopback_capacity_frames` when voice AEC3 is active.
pub const DEFAULT_LOOPBACK_CAPACITY_FRAMES: usize = 16_384;

/// Recommended `opendj_audio::EngineConfig::aux_monitor_capacity_frames` (`4.0 s @ 48 kHz`).
pub const DEFAULT_AUX_MONITOR_CAPACITY_FRAMES: usize = 192_000;

/// Default proactive idle WebSocket close timeout (`45 s`, safely ahead of Google's `60 s` limit).
pub const DEFAULT_IDLE_CLOSE_SECS: u64 = 45;

/// Default pre-connect PCM capture ring length (`2 s` = `100 × 20 ms` frames).
pub const DEFAULT_PRECONNECT_RING_SECS: u64 = 2;

/// Default PTT monitor ducking attenuation in dB (`-15.0 dB`).
pub const DEFAULT_DUCK_DB: f32 = -15.0;

/// Default PTT monitor duck ramp-down duration in milliseconds (`50 ms`).
pub const DEFAULT_DUCK_DOWN_MS: u32 = 50;

/// Default PTT monitor duck restore duration in milliseconds (`200 ms`).
pub const DEFAULT_DUCK_RESTORE_MS: u32 = 200;

/// Default hands-free VAD pre-roll window in milliseconds (`150 ms`).
pub const DEFAULT_VAD_PREROLL_MS: u32 = 150;

/// Default hands-free VAD hangover window in milliseconds (`600 ms`).
pub const DEFAULT_VAD_HANGOVER_MS: u32 = 600;

/// Default concise DJ set-prep system instruction sent in `BidiSetupMessage`.
pub const DEFAULT_VOICE_SYSTEM_INSTRUCTION: &str = "\
You are OpenDJ Voice Copilot for studio set-prep and blend auditioning. \
Be ultra-concise (1-2 short sentences unless asked for detail). \
You have 10 NON_BLOCKING DJ tools to control quantized mixer ramps, beat loops, \
sync/cue, Key Lock & tempo, audition blend replay (4-32 bars), transition recipes, \
CDJ cue baking, 5-lane next-track Vibe-Pivot suggestions, Esc abort, and Cmd+Z undo. \
Always respect the structured deck telemetry snapshot injected at turn start. \
Never assume a cue bake succeeded if save_blend_and_bake_cues returns confirmation_required; \
inform the DJ to resolve the conflict in the Bake Cues modal.";

/// Voice input activation mode for set-prep sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceMode {
    /// Push-To-Talk (`Backquote` default hotkey; zero conflict with DJ `Space/Q/W/1-8`).
    #[default]
    Ptt,
    /// Continuous headphones-mode listening gated by zero-ML bandpass RMS+ZCR VAD.
    HandsFree,
}

impl VoiceMode {
    /// All canonical [`VoiceMode`] variants in declaration order.
    pub const ALL: [Self; 2] = [Self::Ptt, Self::HandsFree];

    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ptt => "ptt",
            Self::HandsFree => "hands_free",
        }
    }
}

impl fmt::Display for VoiceMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VoiceMode {
    type Err = VoiceError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "ptt" => Ok(Self::Ptt),
            "hands_free" => Ok(Self::HandsFree),
            _ => Err(VoiceError::Protocol(format!("invalid VoiceMode '{s}'"))),
        }
    }
}

/// Studio monitor behavior applied while PTT is held down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PttDuckPolicy {
    /// Smoothly attenuate master monitor output by `-15 dB` under `VOICE_DUCK_GROUP_ID`.
    #[default]
    #[serde(rename = "duck_15db")]
    Duck15db,
    /// Temporarily pause playing decks while speaking and resume them on PTT-up.
    PauseDecks,
    /// Headphones monitoring: no ducking, no pausing, and AEC3 cleanly bypassed.
    OffHeadphones,
}

impl PttDuckPolicy {
    /// All canonical [`PttDuckPolicy`] variants in declaration order.
    pub const ALL: [Self; 3] = [Self::Duck15db, Self::PauseDecks, Self::OffHeadphones];

    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Duck15db => "duck_15db",
            Self::PauseDecks => "pause_decks",
            Self::OffHeadphones => "off_headphones",
        }
    }
}

impl fmt::Display for PttDuckPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PttDuckPolicy {
    type Err = VoiceError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "duck_15db" => Ok(Self::Duck15db),
            "pause_decks" => Ok(Self::PauseDecks),
            "off_headphones" => Ok(Self::OffHeadphones),
            _ => Err(VoiceError::Protocol(format!("invalid PttDuckPolicy '{s}'"))),
        }
    }
}

/// Live-toggleable reply mode (switches immediately with ZERO WebSocket reconnect).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceReplyMode {
    /// Decode `24 kHz` Gemini Live audio replies into the engine's `AuxMonitorWriter`.
    #[default]
    Spoken,
    /// Send `scheduling: "SILENT"` on tool responses and drop incoming audio bytes for HUD-only feedback.
    SilentVisual,
}

impl VoiceReplyMode {
    /// All canonical [`VoiceReplyMode`] variants in declaration order.
    pub const ALL: [Self; 2] = [Self::Spoken, Self::SilentVisual];

    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Spoken => "spoken",
            Self::SilentVisual => "silent_visual",
        }
    }
}

impl fmt::Display for VoiceReplyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VoiceReplyMode {
    type Err = VoiceError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "spoken" => Ok(Self::Spoken),
            "silent_visual" => Ok(Self::SilentVisual),
            _ => Err(VoiceError::Protocol(format!(
                "invalid VoiceReplyMode '{s}'"
            ))),
        }
    }
}

/// Canonical 8-state lifecycle machine for a Gemini Live set-prep voice session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceSessionState {
    /// Disconnected; microphone closed (macOS mic LED off). May retain a `resumption_handle`.
    #[default]
    Idle,
    /// Opening the `BidiGenerateContent` WebSocket (buffering PTT speech in the 2 s pre-connect ring).
    Connecting,
    /// WebSocket open; `BidiSetupMessage` sent and awaiting server `setupComplete`.
    SetupPending,
    /// Connected and idle; proactive `45 s` idle-close timer active.
    Ready,
    /// Streaming `20 ms` `16 kHz` PCM16LE audio to Gemini Live.
    Listening,
    /// `activityEnd` (or text turn) sent; awaiting model response or tool calls.
    Processing,
    /// Receiving Gemini Live audio reply (upsampling to `AuxMonitorWriter` in `Spoken` mode).
    Speaking,
    /// Recovering from `GoAway` or transport reset while preserving `resumption_handle`.
    Reconnecting,
}

impl VoiceSessionState {
    /// All 8 canonical [`VoiceSessionState`] variants in lifecycle order.
    pub const ALL: [Self; 8] = [
        Self::Idle,
        Self::Connecting,
        Self::SetupPending,
        Self::Ready,
        Self::Listening,
        Self::Processing,
        Self::Speaking,
        Self::Reconnecting,
    ];

    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Connecting => "connecting",
            Self::SetupPending => "setup_pending",
            Self::Ready => "ready",
            Self::Listening => "listening",
            Self::Processing => "processing",
            Self::Speaking => "speaking",
            Self::Reconnecting => "reconnecting",
        }
    }
}

impl fmt::Display for VoiceSessionState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VoiceSessionState {
    type Err = VoiceError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "idle" => Ok(Self::Idle),
            "connecting" => Ok(Self::Connecting),
            "setup_pending" => Ok(Self::SetupPending),
            "ready" => Ok(Self::Ready),
            "listening" => Ok(Self::Listening),
            "processing" => Ok(Self::Processing),
            "speaking" => Ok(Self::Speaking),
            "reconnecting" => Ok(Self::Reconnecting),
            _ => Err(VoiceError::Protocol(format!(
                "invalid VoiceSessionState '{s}'"
            ))),
        }
    }
}

/// Non-secret configuration for the set-prep Gemini Live voice session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceConfig {
    /// Gemini Live model identifier (defaults to `opendj_ai::DEFAULT_VOICE_MODEL` = `"gemini-live-1"`).
    #[serde(default = "default_model")]
    pub model: String,
    /// WebSocket endpoint URL (defaults to Google Gemini Live `v1beta` `BidiGenerateContent`).
    ///
    /// Must NEVER embed raw API keys or query tokens.
    #[serde(default = "default_ws_endpoint")]
    pub ws_endpoint: String,
    /// Voice activation mode (`Ptt` default, or `HandsFree` headphones VAD).
    #[serde(default)]
    pub mode: VoiceMode,
    /// Studio monitor duck policy during PTT (`Duck15db` default).
    #[serde(default)]
    pub duck_policy: PttDuckPolicy,
    /// Reply presentation mode (`Spoken` default, live-toggleable to `SilentVisual` with zero reconnect).
    #[serde(default)]
    pub reply_mode: VoiceReplyMode,
    /// Proactive idle WebSocket close duration in seconds (`45 s` default, before Google's `60 s` timeout).
    #[serde(default = "default_idle_close_secs")]
    pub idle_close_secs: u64,
    /// Optional sub-second idle-close override (for deterministic fast tests without waiting 45 s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_close_override_ms: Option<u64>,
    /// Pre-connect PCM capture ring length in seconds (`2 s` default = `100 × 20 ms` frames).
    #[serde(default = "default_preconnect_ring_secs")]
    pub preconnect_ring_secs: u64,
    /// Target monitor duck attenuation in dB during `Duck15db` (`-15.0 dB` default).
    #[serde(default = "default_duck_db")]
    pub duck_db: f32,
    /// Ramp-down duration in milliseconds when engaging monitor ducking (`50 ms` default).
    #[serde(default = "default_duck_down_ms")]
    pub duck_down_ms: u32,
    /// Restore duration in milliseconds when releasing monitor ducking (`200 ms` default).
    #[serde(default = "default_duck_restore_ms")]
    pub duck_restore_ms: u32,
    /// Hands-free VAD pre-roll window in milliseconds (`150 ms` default).
    #[serde(default = "default_vad_preroll_ms")]
    pub vad_preroll_ms: u32,
    /// Hands-free VAD silence hangover window in milliseconds (`600 ms` default).
    #[serde(default = "default_vad_hangover_ms")]
    pub vad_hangover_ms: u32,
    /// Opt-in debug raw PCM capture flag (`false` default — NEVER persist raw PCM by default!).
    #[serde(default)]
    pub allow_debug_pcm_trace: bool,
    /// Optional override for the system instruction sent in `BidiSetupMessage`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_instruction: Option<String>,
}

fn default_model() -> String {
    DEFAULT_VOICE_MODEL.to_owned()
}

fn default_ws_endpoint() -> String {
    DEFAULT_GEMINI_LIVE_WS_ENDPOINT.to_owned()
}

const fn default_idle_close_secs() -> u64 {
    DEFAULT_IDLE_CLOSE_SECS
}

const fn default_preconnect_ring_secs() -> u64 {
    DEFAULT_PRECONNECT_RING_SECS
}

const fn default_duck_db() -> f32 {
    DEFAULT_DUCK_DB
}

const fn default_duck_down_ms() -> u32 {
    DEFAULT_DUCK_DOWN_MS
}

const fn default_duck_restore_ms() -> u32 {
    DEFAULT_DUCK_RESTORE_MS
}

const fn default_vad_preroll_ms() -> u32 {
    DEFAULT_VAD_PREROLL_MS
}

const fn default_vad_hangover_ms() -> u32 {
    DEFAULT_VAD_HANGOVER_MS
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            model: default_model(),
            ws_endpoint: default_ws_endpoint(),
            mode: VoiceMode::Ptt,
            duck_policy: PttDuckPolicy::Duck15db,
            reply_mode: VoiceReplyMode::Spoken,
            idle_close_secs: DEFAULT_IDLE_CLOSE_SECS,
            idle_close_override_ms: None,
            preconnect_ring_secs: DEFAULT_PRECONNECT_RING_SECS,
            duck_db: DEFAULT_DUCK_DB,
            duck_down_ms: DEFAULT_DUCK_DOWN_MS,
            duck_restore_ms: DEFAULT_DUCK_RESTORE_MS,
            vad_preroll_ms: DEFAULT_VAD_PREROLL_MS,
            vad_hangover_ms: DEFAULT_VAD_HANGOVER_MS,
            allow_debug_pcm_trace: false,
            system_instruction: None,
        }
    }
}

impl VoiceConfig {
    /// Returns the effective proactive idle-close duration.
    #[must_use]
    pub fn effective_idle_close_duration(&self) -> Duration {
        if let Some(ms) = self.idle_close_override_ms {
            Duration::from_millis(ms.max(10))
        } else {
            Duration::from_secs(self.idle_close_secs.max(1))
        }
    }

    /// Returns the number of `20 ms` frames fitting inside [`Self::preconnect_ring_secs`].
    #[must_use]
    pub fn preconnect_ring_capacity_frames(&self) -> usize {
        let secs = self.preconnect_ring_secs.max(1);
        let frames_per_sec = u64::from(1_000 / VOICE_FRAME_MS);
        usize::try_from(secs.saturating_mul(frames_per_sec)).unwrap_or(100)
    }

    /// Returns the effective system instruction string sent in `BidiSetupMessage`.
    #[must_use]
    pub fn effective_system_instruction(&self) -> &str {
        self.system_instruction
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_VOICE_SYSTEM_INSTRUCTION)
    }

    /// Validates endpoint hygiene and numeric bounds before connecting.
    ///
    /// # Errors
    /// Returns [`VoiceError::Protocol`] if `model` or `ws_endpoint` is empty, if `ws_endpoint`
    /// embeds raw API keys/credentials, or if `duck_db` is out of range `[-60.0, 0.0]`.
    pub fn validate(&self) -> Result<()> {
        if self.model.trim().is_empty() {
            return Err(VoiceError::Protocol(
                "voice model must not be empty".to_owned(),
            ));
        }
        validate_ws_endpoint_no_secrets(&self.ws_endpoint)?;
        if !self.duck_db.is_finite() || self.duck_db > 0.0 || self.duck_db < -60.0 {
            return Err(VoiceError::Protocol(format!(
                "duck_db must be finite and within [-60.0, 0.0], got {}",
                self.duck_db
            )));
        }
        Ok(())
    }
}

/// Validates that a WebSocket endpoint URL is non-empty, uses `ws://` or `wss://`, and does NOT
/// carry embedded API keys, query credentials, or userinfo (`user:pass@host`).
///
/// # Errors
/// Returns [`VoiceError::Protocol`] if the URL violates security or scheme invariants.
pub fn validate_ws_endpoint_no_secrets(raw_url: &str) -> Result<()> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return Err(VoiceError::Protocol(
            "ws_endpoint must not be empty".to_owned(),
        ));
    }
    if !(trimmed.starts_with("wss://") || trimmed.starts_with("ws://")) {
        return Err(VoiceError::Protocol(
            "ws_endpoint must use wss:// or ws:// scheme".to_owned(),
        ));
    }
    if let Some((_, after_scheme)) = trimmed.split_once("://") {
        let authority = after_scheme
            .split(['/', '?', '#'])
            .next()
            .unwrap_or(after_scheme);
        if authority.contains('@') {
            return Err(VoiceError::Protocol(
                "ws_endpoint must not embed userinfo credentials".to_owned(),
            ));
        }
    }
    let lower = trimmed.to_ascii_lowercase();
    for forbidden in [
        "key=",
        "api_key=",
        "apikey=",
        "token=",
        "secret=",
        "auth=",
        "authorization=",
        "x-goog-api-key",
    ] {
        if lower.contains(forbidden) {
            return Err(VoiceError::Protocol(
                "ws_endpoint must never contain API keys or credentials in query string; use x-goog-api-key header"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_voice_config_matches_locked_plan_defaults() {
        let cfg = VoiceConfig::default();
        assert_eq!(cfg.model, "gemini-live-1");
        assert_eq!(cfg.ws_endpoint, DEFAULT_GEMINI_LIVE_WS_ENDPOINT);
        assert_eq!(cfg.mode, VoiceMode::Ptt);
        assert_eq!(cfg.duck_policy, PttDuckPolicy::Duck15db);
        assert_eq!(cfg.reply_mode, VoiceReplyMode::Spoken);
        assert_eq!(cfg.idle_close_secs, 45);
        assert_eq!(cfg.preconnect_ring_secs, 2);
        assert_eq!(cfg.preconnect_ring_capacity_frames(), 100);
        assert!((cfg.duck_db - (-15.0)).abs() < 1e-6);
        assert_eq!(cfg.duck_down_ms, 50);
        assert_eq!(cfg.duck_restore_ms, 200);
        assert_eq!(cfg.vad_preroll_ms, 150);
        assert_eq!(cfg.vad_hangover_ms, 600);
        assert!(!cfg.allow_debug_pcm_trace);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn enums_roundtrip_canonical_snake_case_strings() {
        for mode in VoiceMode::ALL {
            let json = serde_json::to_string(&mode).unwrap_or_default();
            assert_eq!(json, format!("\"{}\"", mode.as_str()));
            assert_eq!(VoiceMode::from_str(mode.as_str()).ok(), Some(mode));
        }
        for policy in PttDuckPolicy::ALL {
            let json = serde_json::to_string(&policy).unwrap_or_default();
            assert_eq!(json, format!("\"{}\"", policy.as_str()));
            assert_eq!(PttDuckPolicy::from_str(policy.as_str()).ok(), Some(policy));
        }
        assert_eq!(PttDuckPolicy::Duck15db.as_str(), "duck_15db");

        for reply in VoiceReplyMode::ALL {
            let json = serde_json::to_string(&reply).unwrap_or_default();
            assert_eq!(json, format!("\"{}\"", reply.as_str()));
            assert_eq!(VoiceReplyMode::from_str(reply.as_str()).ok(), Some(reply));
        }
        assert_eq!(VoiceSessionState::ALL.len(), 8);
        for state in VoiceSessionState::ALL {
            let json = serde_json::to_string(&state).unwrap_or_default();
            assert_eq!(json, format!("\"{}\"", state.as_str()));
            assert_eq!(
                VoiceSessionState::from_str(state.as_str()).ok(),
                Some(state)
            );
        }
    }

    #[test]
    fn validate_rejects_api_keys_in_ws_endpoint() {
        let bad = [
            "wss://generativelanguage.googleapis.com/ws?key=test-fake-ws-query-key-001",
            "ws://127.0.0.1:9000/live?api_key=secret",
            "ws://user:pass@127.0.0.1:9000/live",
            "https://generativelanguage.googleapis.com/not-ws",
            "   ",
        ];
        for endpoint in bad {
            let cfg = VoiceConfig {
                ws_endpoint: endpoint.to_owned(),
                ..VoiceConfig::default()
            };
            assert!(
                cfg.validate().is_err(),
                "expected endpoint '{endpoint}' to be rejected"
            );
        }
    }
}
