//! Zero-bloat binary IPC framing:
//! - [`BinaryResponse`]: wraps [`tauri::ipc::Response`] (`InvokeResponseBody::Raw`) so raw bytes
//!   arrive in JavaScript as an unmodified `ArrayBuffer` while exporting as `ArrayBuffer` in
//!   `tauri-specta` TypeScript bindings.
//! - `ODJW` binary waveform frame encoder & decoder packing `PWV3`, `PWV5`, `PWV6`, `PWV7`,
//!   `PWV4`, and `PWAV` byte slices with a fixed 48-byte little-endian header for direct WebGL2
//!   texture upload.

use std::borrow::Cow;
use std::fmt;

use opendj_core::{DEFAULT_PWVC, DETAILED_WAVEFORM_FPS, WaveformSet};
use specta::datatype::{DataType, GenericType};
use specta::{Generics, Type, TypeCollection};
use tauri::ipc::{InvokeResponseBody, IpcResponse, Response};

use crate::error::{BackendError, Result};

/// 4-byte ASCII magic identifying an `open-dj` binary waveform frame (`"ODJW"`).
pub const ODJW_MAGIC: [u8; 4] = *b"ODJW";

/// Binary waveform frame format version (`1`).
pub const ODJW_VERSION: u16 = 1;

/// Fixed byte length of the little-endian `ODJW` waveform frame header (`48` bytes).
///
/// Exact byte layout (all integers little-endian):
/// - `0..4`:   `magic` = `"ODJW"` (`[0x4F, 0x44, 0x4A, 0x57]`)
/// - `4..6`:   `version` (`u16`, currently `1`)
/// - `6..8`:   `flags` (`u16` bitmask: bit 0 `PWV3`, bit 1 `PWV5`, bit 2 `PWV6`, bit 3 `PWV7`, bit 4 `PWV4`, bit 5 `PWAV`)
/// - `8..12`:  `sample_rate_hz` (`u32`)
/// - `12..16`: `duration_ms` (`u32`)
/// - `16..18`: `pwvc[0]` (`u16`, Low 3-band gain %)
/// - `18..20`: `pwvc[1]` (`u16`, Mid 3-band gain %)
/// - `20..22`: `pwvc[2]` (`u16`, High 3-band gain %)
/// - `22..24`: `detailed_fps` (`u16`, `150`)
/// - `24..28`: `pwv3_len` (`u32` bytes; `1` byte/col: `bits 7..5` whiteness, `bits 4..0` height)
/// - `28..32`: `pwv5_len` (`u32` bytes; `2` bytes/col: `u16 LE` `RRRGGGBBBHHHHH00`)
/// - `32..36`: `pwv6_len` (`u32` bytes; `3` bytes/col: `[Low, Mid, High]` `u8` × 1200 preview)
/// - `36..40`: `pwv7_len` (`u32` bytes; `3` bytes/col: `[Low, Mid, High]` `u8` × N detailed)
/// - `40..44`: `pwv4_len` (`u32` bytes; `6` bytes/col: `6 × i8` × 1200 RGB preview)
/// - `44..48`: `pwav_len` (`u32` bytes; `1` byte/col: 400 mono preview bytes)
/// - `48..`:   concatenated raw payload slices in exact order `[pwv3][pwv5][pwv6][pwv7][pwv4][pwav]`
pub const ODJW_HEADER_BYTES: usize = 48;

/// `ODJW` header flag bit indicating `PWV3` detailed monochrome/blue waveform bytes are present.
pub const ODJW_FLAG_PWV3: u16 = 1 << 0;
/// `ODJW` header flag bit indicating `PWV5` detailed RGB (`u16 LE`) waveform bytes are present.
pub const ODJW_FLAG_PWV5: u16 = 1 << 1;
/// `ODJW` header flag bit indicating `PWV6` 1,200-column preview 3-band waveform bytes are present.
pub const ODJW_FLAG_PWV6: u16 = 1 << 2;
/// `ODJW` header flag bit indicating `PWV7` detailed 3-band waveform bytes are present.
pub const ODJW_FLAG_PWV7: u16 = 1 << 3;
/// `ODJW` header flag bit indicating `PWV4` 1,200-column preview RGB (`i8 × 6`) bytes are present.
pub const ODJW_FLAG_PWV4: u16 = 1 << 4;
/// `ODJW` header flag bit indicating `PWAV` 400-column preview mono waveform bytes are present.
pub const ODJW_FLAG_PWAV: u16 = 1 << 5;

/// Raw binary Tauri IPC payload backed by [`tauri::ipc::Response`].
///
/// Delivers raw bytes straight to JavaScript as an `ArrayBuffer` (zero JSON or base64 encoding)
/// while exporting as TypeScript `ArrayBuffer` through `tauri-specta`.
pub struct BinaryResponse {
    inner: Response,
}

impl fmt::Debug for BinaryResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryResponse").finish_non_exhaustive()
    }
}

impl BinaryResponse {
    /// Wraps raw payload bytes as a binary [`tauri::ipc::Response`].
    #[must_use]
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self {
            inner: Response::new(InvokeResponseBody::Raw(bytes)),
        }
    }

    /// Wraps an existing [`tauri::ipc::Response`].
    #[must_use]
    pub const fn from_tauri_response(response: Response) -> Self {
        Self { inner: response }
    }

    /// Consumes this wrapper and returns the underlying [`tauri::ipc::Response`].
    #[must_use]
    pub fn into_tauri_response(self) -> Response {
        self.inner
    }
}

impl From<Vec<u8>> for BinaryResponse {
    fn from(bytes: Vec<u8>) -> Self {
        Self::from_bytes(bytes)
    }
}

impl From<Response> for BinaryResponse {
    fn from(response: Response) -> Self {
        Self::from_tauri_response(response)
    }
}

impl IpcResponse for BinaryResponse {
    fn body(self) -> tauri::Result<InvokeResponseBody> {
        self.inner.body()
    }
}

impl Type for BinaryResponse {
    fn inline(_type_map: &mut TypeCollection, _generics: Generics) -> DataType {
        DataType::Generic(GenericType::from(Cow::Borrowed("ArrayBuffer")))
    }
}

/// Decoded representation of an `ODJW` binary waveform frame (used for verification and tests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedWaveformFrame {
    /// Format version (`1`).
    pub version: u16,
    /// Presence bitmask (`ODJW_FLAG_*`).
    pub flags: u16,
    /// Track audio sample rate in Hz.
    pub sample_rate_hz: u32,
    /// Track duration in milliseconds.
    pub duration_ms: u32,
    /// 3-band normalization gains `[Low, Mid, High]` in percent.
    pub pwvc: [u16; 3],
    /// Detailed scroll waveform columns per second (`150`).
    pub detailed_fps: u16,
    /// Raw `PWV3` bytes (`N × 1`).
    pub pwv3: Vec<u8>,
    /// Raw `PWV5` bytes (`N × 2`, little-endian `u16` per column).
    pub pwv5: Vec<u8>,
    /// Raw `PWV6` bytes (`1200 × 3`, `[Low, Mid, High]` preview).
    pub pwv6: Vec<u8>,
    /// Raw `PWV7` bytes (`N × 3`, `[Low, Mid, High]` detailed).
    pub pwv7: Vec<u8>,
    /// Raw `PWV4` bytes (`1200 × 6`, signed `i8` cast to `u8`).
    pub pwv4: Vec<u8>,
    /// Raw `PWAV` bytes (`400 × 1`).
    pub pwav: Vec<u8>,
}

/// Encodes a [`WaveformSet`] plus track timing metadata into a single contiguous `ODJW` binary
/// frame ready for zero-copy `ArrayBuffer` IPC transfer.
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if any waveform payload exceeds `u32::MAX` bytes.
pub fn encode_odjw_frame(
    sample_rate_hz: u32,
    duration_ms: u32,
    waveforms: &WaveformSet,
) -> Result<Vec<u8>> {
    let pwv3_bytes = waveforms.pwv3.len();
    let pwv5_bytes = waveforms.pwv5.len().saturating_mul(2);
    let pwv6_bytes = waveforms.pwv6.len().saturating_mul(3);
    let pwv7_bytes = waveforms.pwv7.len().saturating_mul(3);
    let pwv4_bytes = waveforms.pwv4.len().saturating_mul(6);
    let pwav_bytes = waveforms.pwav.len();

    let pwv3_len = checked_u32_len("pwv3", pwv3_bytes)?;
    let pwv5_len = checked_u32_len("pwv5", pwv5_bytes)?;
    let pwv6_len = checked_u32_len("pwv6", pwv6_bytes)?;
    let pwv7_len = checked_u32_len("pwv7", pwv7_bytes)?;
    let pwv4_len = checked_u32_len("pwv4", pwv4_bytes)?;
    let pwav_len = checked_u32_len("pwav", pwav_bytes)?;

    let mut flags = 0_u16;
    if pwv3_len > 0 {
        flags |= ODJW_FLAG_PWV3;
    }
    if pwv5_len > 0 {
        flags |= ODJW_FLAG_PWV5;
    }
    if pwv6_len > 0 {
        flags |= ODJW_FLAG_PWV6;
    }
    if pwv7_len > 0 {
        flags |= ODJW_FLAG_PWV7;
    }
    if pwv4_len > 0 {
        flags |= ODJW_FLAG_PWV4;
    }
    if pwav_len > 0 {
        flags |= ODJW_FLAG_PWAV;
    }

    let pwvc = if waveforms.pwvc == [0, 0, 0] {
        DEFAULT_PWVC
    } else {
        waveforms.pwvc
    };
    let detailed_fps = u16::try_from(DETAILED_WAVEFORM_FPS).unwrap_or(150);

    let total_bytes = ODJW_HEADER_BYTES
        .saturating_add(pwv3_bytes)
        .saturating_add(pwv5_bytes)
        .saturating_add(pwv6_bytes)
        .saturating_add(pwv7_bytes)
        .saturating_add(pwv4_bytes)
        .saturating_add(pwav_bytes);

    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&ODJW_MAGIC);
    out.extend_from_slice(&ODJW_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&duration_ms.to_le_bytes());
    out.extend_from_slice(&pwvc[0].to_le_bytes());
    out.extend_from_slice(&pwvc[1].to_le_bytes());
    out.extend_from_slice(&pwvc[2].to_le_bytes());
    out.extend_from_slice(&detailed_fps.to_le_bytes());
    out.extend_from_slice(&pwv3_len.to_le_bytes());
    out.extend_from_slice(&pwv5_len.to_le_bytes());
    out.extend_from_slice(&pwv6_len.to_le_bytes());
    out.extend_from_slice(&pwv7_len.to_le_bytes());
    out.extend_from_slice(&pwv4_len.to_le_bytes());
    out.extend_from_slice(&pwav_len.to_le_bytes());
    debug_assert_eq!(out.len(), ODJW_HEADER_BYTES);

    // 1. PWV3 (1 byte/col)
    out.extend_from_slice(&waveforms.pwv3);
    // 2. PWV5 (2 bytes/col, little-endian u16 for direct Uint16Array / RG8UI upload)
    for &word in &waveforms.pwv5 {
        out.extend_from_slice(&word.to_le_bytes());
    }
    // 3. PWV6 (3 bytes/col, [Low, Mid, High] preview)
    for col in &waveforms.pwv6 {
        out.extend_from_slice(col);
    }
    // 4. PWV7 (3 bytes/col, [Low, Mid, High] detailed)
    for col in &waveforms.pwv7 {
        out.extend_from_slice(col);
    }
    // 5. PWV4 (6 bytes/col, signed i8 bytes)
    for col in &waveforms.pwv4 {
        out.extend_from_slice(&[
            col[0].cast_unsigned(),
            col[1].cast_unsigned(),
            col[2].cast_unsigned(),
            col[3].cast_unsigned(),
            col[4].cast_unsigned(),
            col[5].cast_unsigned(),
        ]);
    }
    // 6. PWAV (1 byte/col)
    out.extend_from_slice(&waveforms.pwav);

    Ok(out)
}

/// Decodes and validates an `ODJW` binary waveform frame.
///
/// # Errors
/// Returns [`BackendError::InvalidArgument`] if the header magic, version, or payload lengths
/// do not match the supplied byte slice.
pub fn decode_odjw_frame(bytes: &[u8]) -> Result<DecodedWaveformFrame> {
    if bytes.len() < ODJW_HEADER_BYTES {
        return Err(BackendError::InvalidArgument(format!(
            "ODJW frame truncated: expected at least {ODJW_HEADER_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[0..4] != ODJW_MAGIC {
        return Err(BackendError::InvalidArgument(
            "invalid ODJW magic header".to_owned(),
        ));
    }

    let version = read_u16_le(bytes, 4);
    if version != ODJW_VERSION {
        return Err(BackendError::InvalidArgument(format!(
            "unsupported ODJW version {version}"
        )));
    }

    let flags = read_u16_le(bytes, 6);
    let sample_rate_hz = read_u32_le(bytes, 8);
    let duration_ms = read_u32_le(bytes, 12);
    let pwvc = [
        read_u16_le(bytes, 16),
        read_u16_le(bytes, 18),
        read_u16_le(bytes, 20),
    ];
    let detailed_fps = read_u16_le(bytes, 22);

    let pwv3_len = read_u32_le(bytes, 24) as usize;
    let pwv5_len = read_u32_le(bytes, 28) as usize;
    let pwv6_len = read_u32_le(bytes, 32) as usize;
    let pwv7_len = read_u32_le(bytes, 36) as usize;
    let pwv4_len = read_u32_le(bytes, 40) as usize;
    let pwav_len = read_u32_le(bytes, 44) as usize;

    let expected_total = ODJW_HEADER_BYTES
        .checked_add(pwv3_len)
        .and_then(|v| v.checked_add(pwv5_len))
        .and_then(|v| v.checked_add(pwv6_len))
        .and_then(|v| v.checked_add(pwv7_len))
        .and_then(|v| v.checked_add(pwv4_len))
        .and_then(|v| v.checked_add(pwav_len))
        .ok_or_else(|| BackendError::InvalidArgument("ODJW payload length overflow".to_owned()))?;

    if bytes.len() != expected_total {
        return Err(BackendError::InvalidArgument(format!(
            "ODJW payload length mismatch: expected {expected_total} bytes, got {}",
            bytes.len()
        )));
    }

    let mut pos = ODJW_HEADER_BYTES;
    let pwv3_data = take_slice(bytes, &mut pos, pwv3_len);
    let pwv5_data = take_slice(bytes, &mut pos, pwv5_len);
    let pwv6_data = take_slice(bytes, &mut pos, pwv6_len);
    let pwv7_data = take_slice(bytes, &mut pos, pwv7_len);
    let pwv4_data = take_slice(bytes, &mut pos, pwv4_len);
    let pwav_data = take_slice(bytes, &mut pos, pwav_len);

    Ok(DecodedWaveformFrame {
        version,
        flags,
        sample_rate_hz,
        duration_ms,
        pwvc,
        detailed_fps,
        pwv3: pwv3_data,
        pwv5: pwv5_data,
        pwv6: pwv6_data,
        pwv7: pwv7_data,
        pwv4: pwv4_data,
        pwav: pwav_data,
    })
}

fn checked_u32_len(label: &'static str, len: usize) -> Result<u32> {
    u32::try_from(len).map_err(|_| {
        BackendError::InvalidArgument(format!("{label} payload exceeds 4 GiB ({len} bytes)"))
    })
}

const fn read_u16_le(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

const fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn take_slice(bytes: &[u8], pos: &mut usize, len: usize) -> Vec<u8> {
    let start = *pos;
    let end = start + len;
    *pos = end;
    bytes[start..end].to_vec()
}
