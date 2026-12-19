//! Raw binary `ODJW` waveform IPC command for direct WebGL2 `ArrayBuffer` texture uploads.

use std::fs;
use std::path::PathBuf;

use opendj_core::WaveformSet;
use opendj_formats::anlz::{AnlzFile, AnlzSection};
use tauri::State;

use crate::binary::{BinaryResponse, encode_odjw_frame};
use crate::error::{BackendError, Result};
use crate::state::AppState;

/// Reads local `ANLZ0000.{DAT,EXT,2EX}` waveform sections for `track_id` and encodes them into
/// the compact 48-byte-header `ODJW` binary frame (zero JSON/base64 bloat).
///
/// If the track exists in `opendj.db` but has not yet been analyzed (no local ANLZ files),
/// returns a valid 48-byte `ODJW` frame with `flags == 0` and zero-length slices.
///
/// # Errors
/// Returns [`BackendError::NotFound`] if `track_id` does not exist in `opendj.db`, or
/// [`BackendError::Format`]/[`BackendError::Io`] if local ANLZ files are unreadable/corrupt.
pub fn get_track_waveforms_bytes(state: &AppState, track_id: i64) -> Result<Vec<u8>> {
    let track = state
        .db()
        .get_track_by_id(track_id)?
        .ok_or_else(|| BackendError::NotFound(format!("track {track_id} not found")))?;

    let default_dir = {
        let (prefix, rest) = track.metadata.id.local_anlz_shard();
        state.anlz_cache_dir().join(prefix).join(rest)
    };
    let anlz_dir = track
        .anlz_dir
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| {
            p.join("ANLZ0000.DAT").is_file()
                || p.join("ANLZ0000.EXT").is_file()
                || p.join("ANLZ0000.2EX").is_file()
        })
        .unwrap_or(default_dir);

    let mut waveforms = WaveformSet::default();

    for file_name in ["ANLZ0000.DAT", "ANLZ0000.EXT", "ANLZ0000.2EX"] {
        let path = anlz_dir.join(file_name);
        if !path.is_file() {
            continue;
        }
        let raw = fs::read(&path)?;
        let parsed = AnlzFile::parse(&raw)?;
        extract_waveform_sections(&parsed, &mut waveforms);
    }

    let encoded = encode_odjw_frame(
        track.metadata.sample_rate_hz,
        track.metadata.duration_ms,
        &waveforms,
    )?;
    tracing::debug!(
        track_id,
        anlz_dir = %anlz_dir.display(),
        frame_bytes = encoded.len(),
        pwv7_len = waveforms.pwv7.len(),
        pwv6_len = waveforms.pwv6.len(),
        "encoded ODJW binary waveform frame"
    );
    Ok(encoded)
}

fn extract_waveform_sections(anlz: &AnlzFile, out: &mut WaveformSet) {
    for section in &anlz.sections {
        match section {
            AnlzSection::Pwav(s) => out.pwav.clone_from(&s.entries),
            AnlzSection::Pwv2(s) => out.pwv2.clone_from(&s.entries),
            AnlzSection::Pwv3(s) => out.pwv3.clone_from(&s.entries),
            AnlzSection::Pwv4(s) => out.pwv4.clone_from(&s.entries),
            AnlzSection::Pwv5(s) => out.pwv5.clone_from(&s.entries),
            AnlzSection::Pwv6(s) => out.pwv6.clone_from(&s.entries),
            AnlzSection::Pwv7(s) => out.pwv7.clone_from(&s.entries),
            AnlzSection::Pwvc(s) => out.pwvc = [s.low_coef, s.mid_coef, s.high_coef],
            _ => {}
        }
    }
}

/// Returns the track's binary `ODJW` waveform frame as a raw `ArrayBuffer` (zero JSON/base64).
///
/// Header (`48B` little-endian): `magic "ODJW"`, `version u16`, `flags u16`, `sample_rate_hz u32`,
/// `duration_ms u32`, `pwvc [u16; 3]`, `detailed_fps u16`, followed by `u32` byte lengths for
/// `pwv3`, `pwv5`, `pwv6`, `pwv7`, `pwv4`, `pwav`, then raw concatenated slices in that order.
///
/// # Errors
/// Returns an error string if `track_id` does not exist or local ANLZ files cannot be parsed.
#[tauri::command]
#[specta::specta]
#[allow(clippy::needless_pass_by_value)]
pub fn get_track_waveforms(
    state: State<'_, AppState>,
    track_id: i64,
) -> std::result::Result<BinaryResponse, String> {
    let bytes = get_track_waveforms_bytes(&state, track_id).map_err(String::from)?;
    Ok(BinaryResponse::from_bytes(bytes))
}
