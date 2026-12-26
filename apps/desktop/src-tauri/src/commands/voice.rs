//! Phase-3 set-prep Gemini Live voice copilot Tauri v2 IPC commands and pure-Rust service
//! functions (`get_voice_status`, `start_voice_session`, `stop_voice_session`, `voice_ptt_down`,
//! `voice_ptt_up`, `set_voice_mode`, `set_voice_duck_policy`, `set_voice_reply_mode`,
//! `send_voice_text_turn`).

use tauri::{AppHandle, State};
use tauri_specta::Event;

use crate::dto::{
    SendVoiceTextTurnRequest, SetVoiceDuckPolicyRequest, SetVoiceModeRequest,
    SetVoiceReplyModeRequest, StartVoiceSessionRequest, VoiceHudEventDto, VoiceStatusDto,
};
use crate::error::Result;
use crate::state::AppState;
use crate::voice::VoiceStartOptions;

// ============================================================================
// Pure-Rust Service Methods (directly testable without a Tauri WebView)
// ============================================================================

/// Returns the current non-secret voice copilot status, input devices, ring readiness, and stats.
///
/// # Errors
/// Returns [`crate::error::BackendError`] if internal locks are poisoned.
pub fn get_voice_status_service(state: &AppState) -> Result<VoiceStatusDto> {
    state.voice().status(state)
}

/// Starts a set-prep Gemini Live voice copilot session using production defaults.
///
/// # Errors
/// Returns [`crate::error::BackendError`] if the Gemini API key is missing or startup fails.
pub async fn start_voice_session_service<F>(
    state: &AppState,
    req: &StartVoiceSessionRequest,
    emit_event: F,
) -> Result<VoiceStatusDto>
where
    F: Fn(VoiceHudEventDto) + Send + Sync + 'static,
{
    start_voice_session_with_options(state, req, VoiceStartOptions::default(), emit_event).await
}

/// Starts a set-prep Gemini Live voice copilot session with optional internal/test overrides
/// (e.g., local mock Gemini Live WS endpoint and mock audio source for zero-network tests).
///
/// # Errors
/// Returns [`crate::error::BackendError`] if validation, API key lookup, or actor startup fails.
pub async fn start_voice_session_with_options<F>(
    state: &AppState,
    req: &StartVoiceSessionRequest,
    opts: VoiceStartOptions,
    emit_event: F,
) -> Result<VoiceStatusDto>
where
    F: Fn(VoiceHudEventDto) + Send + Sync + 'static,
{
    state
        .voice()
        .start_session_with_options(state, req, opts, emit_event)
        .await
}

/// Gracefully stops the active voice copilot session, reclaims the audio engine's AEC3 loopback
/// reader and aux monitor writer, and returns updated [`VoiceStatusDto`].
///
/// # Errors
/// Returns [`crate::error::BackendError`] if shutdown exceeds timeout or locks are poisoned.
pub async fn stop_voice_session_service(state: &AppState) -> Result<VoiceStatusDto> {
    state.voice().stop_session(state).await
}

/// Triggers Push-To-Talk key-down on the active voice session (engaging monitor ducking policy,
/// clickless barge-in flush, lazy mic activation, and telemetry injection).
///
/// # Errors
/// Returns [`crate::error::BackendError`] if no session is running or dispatch fails.
pub fn voice_ptt_down_service(state: &AppState) -> Result<()> {
    state.voice().ptt_down()
}

/// Triggers Push-To-Talk key-up on the active voice session (sending `activityEnd`, restoring
/// studio monitor ducking, and closing the mic in PTT mode).
///
/// # Errors
/// Returns [`crate::error::BackendError`] if no session is running or dispatch fails.
pub fn voice_ptt_up_service(state: &AppState) -> Result<()> {
    state.voice().ptt_up()
}

/// Switches between Push-To-Talk (`ptt`) and headphones-mode VAD (`hands_free`).
///
/// # Errors
/// Returns [`crate::error::BackendError`] if updating the session fails.
pub fn set_voice_mode_service(
    state: &AppState,
    req: &SetVoiceModeRequest,
) -> Result<VoiceStatusDto> {
    state.voice().set_mode(state, req.mode)
}

/// Updates the PTT studio monitor duck policy (`duck_15db`, `pause_decks`, or `off_headphones`).
///
/// # Errors
/// Returns [`crate::error::BackendError`] if updating the session fails.
pub fn set_voice_duck_policy_service(
    state: &AppState,
    req: &SetVoiceDuckPolicyRequest,
) -> Result<VoiceStatusDto> {
    state.voice().set_duck_policy(state, req.duck_policy)
}

/// Live-toggles spoken vs. silent-visual replies (`spoken` <-> `silent_visual`) with ZERO
/// WebSocket reconnect.
///
/// # Errors
/// Returns [`crate::error::BackendError`] if updating the session fails.
pub fn set_voice_reply_mode_service(
    state: &AppState,
    req: &SetVoiceReplyModeRequest,
) -> Result<VoiceStatusDto> {
    state.voice().set_reply_mode(state, req.reply_mode)
}

/// Sends an explicit text user turn bundled with the live deck telemetry snapshot.
///
/// # Errors
/// Returns [`crate::error::BackendError`] if `text` is blank or no session is running.
pub fn send_voice_text_turn_service(
    state: &AppState,
    req: &SendVoiceTextTurnRequest,
) -> Result<()> {
    state.voice().send_text_turn(&req.text)
}

// ============================================================================
// Tauri v2 IPC Commands (zero-drift tauri-specta)
// ============================================================================

/// Returns non-secret set-prep voice copilot status, input devices, audio ring readiness, and stats.
///
/// # Errors
/// Returns an error string if internal state locks fail.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn get_voice_status(state: State<'_, AppState>) -> std::result::Result<VoiceStatusDto, String> {
    get_voice_status_service(&state).map_err(String::from)
}

/// Starts the set-prep Gemini Live voice copilot session and forwards live [`VoiceHudEventDto`]
/// updates to the `WebView`.
///
/// # Errors
/// Returns an error string if the Gemini API key is missing or session startup fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub async fn start_voice_session(
    app: AppHandle,
    state: State<'_, AppState>,
    request: StartVoiceSessionRequest,
) -> std::result::Result<VoiceStatusDto, String> {
    let app_for_emit = app.clone();
    start_voice_session_service(&state, &request, move |ev| {
        if let Err(err) = ev.emit(&app_for_emit) {
            tracing::debug!(%err, "failed to emit VoiceHudEventDto");
        }
    })
    .await
    .map_err(String::from)
}

/// Gracefully stops the voice copilot session, closes the microphone, and reclaims audio rings.
///
/// # Errors
/// Returns an error string if graceful shutdown fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub async fn stop_voice_session(
    state: State<'_, AppState>,
) -> std::result::Result<VoiceStatusDto, String> {
    stop_voice_session_service(&state)
        .await
        .map_err(String::from)
}

/// Triggers Push-To-Talk press on the active voice copilot session.
///
/// # Errors
/// Returns an error string if no session is active or command dispatch fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn voice_ptt_down(state: State<'_, AppState>) -> std::result::Result<(), String> {
    voice_ptt_down_service(&state).map_err(String::from)
}

/// Triggers Push-To-Talk release on the active voice copilot session.
///
/// # Errors
/// Returns an error string if no session is active or command dispatch fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn voice_ptt_up(state: State<'_, AppState>) -> std::result::Result<(), String> {
    voice_ptt_up_service(&state).map_err(String::from)
}

/// Updates voice activation mode (`ptt` <-> `hands_free`) live.
///
/// # Errors
/// Returns an error string if updating voice mode fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn set_voice_mode(
    state: State<'_, AppState>,
    request: SetVoiceModeRequest,
) -> std::result::Result<VoiceStatusDto, String> {
    set_voice_mode_service(&state, &request).map_err(String::from)
}

/// Updates PTT studio monitor ducking policy (`duck_15db`, `pause_decks`, `off_headphones`) live.
///
/// # Errors
/// Returns an error string if updating duck policy fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn set_voice_duck_policy(
    state: State<'_, AppState>,
    request: SetVoiceDuckPolicyRequest,
) -> std::result::Result<VoiceStatusDto, String> {
    set_voice_duck_policy_service(&state, &request).map_err(String::from)
}

/// Live-toggles spoken vs. silent-visual voice replies (`spoken` <-> `silent_visual`) with zero
/// WebSocket reconnect.
///
/// # Errors
/// Returns an error string if updating reply mode fails.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn set_voice_reply_mode(
    state: State<'_, AppState>,
    request: SetVoiceReplyModeRequest,
) -> std::result::Result<VoiceStatusDto, String> {
    set_voice_reply_mode_service(&state, &request).map_err(String::from)
}

/// Sends an explicit text user command over the active Gemini Live voice session.
///
/// # Errors
/// Returns an error string if `text` is blank or no session is active.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn send_voice_text_turn(
    state: State<'_, AppState>,
    request: SendVoiceTextTurnRequest,
) -> std::result::Result<(), String> {
    send_voice_text_turn_service(&state, &request).map_err(String::from)
}
