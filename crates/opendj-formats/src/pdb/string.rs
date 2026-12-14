//! `DeviceSQL` string encoding and decoding (short ASCII, `0x40` long ASCII, `0x90` UTF-16LE,
//! and the Track `slot[0]` ISRC `0x90 0x03 <ASCII> 0x00` quirk).

use crate::{FormatError, Result};

/// Empty short ASCII `DeviceSQL` string header (`total_len = 1`, `((1 << 1) | 1) = 0x03`).
pub const DEVICESQL_EMPTY_STRING: u8 = 0x03;

/// Long ASCII `DeviceSQL` string header tag (`0x40`, followed by `u16 LE total_len`, `0x00`).
pub const DEVICESQL_LONG_ASCII_TAG: u8 = 0x40;

/// Long UTF-16LE `DeviceSQL` string header tag (`0x90`, followed by `u16 LE total_len`, `0x00`).
pub const DEVICESQL_LONG_UTF16LE_TAG: u8 = 0x90;

/// Maximum ASCII byte count encodable in a single-byte short `DeviceSQL` string.
///
/// Header byte is `k = ((len + 1) << 1) | 1 <= 0xFF` => `len + 1 <= 127` => `len <= 126`.
pub const DEVICESQL_MAX_SHORT_ASCII_LEN: usize = 126;

/// Pads `buf` with zero bytes so `buf.len() - row_start` is a multiple of 4.
///
/// Matches rekordbox's observed 4-byte alignment requirement before `0x40`/`0x90` long strings
/// and between consecutive rows on a page.
#[inline]
pub fn align_up_4(buf: &mut Vec<u8>, base: usize) {
    let rem = (buf.len() - base) & 3;
    if rem != 0 {
        buf.resize(buf.len() + (4 - rem), 0);
    }
}

/// Decodes a standard `DeviceSQL` string starting at `buf[offset]`.
///
/// Returns `(decoded_string, total_bytes_consumed)`.
///
/// # Errors
/// Returns [`FormatError`] on unexpected EOF, invalid length/tag, or invalid UTF-16LE.
pub fn decode_devicesql_string(buf: &[u8], offset: usize) -> Result<(String, usize)> {
    decode_string_inner(buf, offset, false)
}

/// Decodes a Track `slot[0]` ISRC `DeviceSQL` string starting at `buf[offset]`.
///
/// Handles the rekordbox ISRC quirk where non-empty ISRCs are encoded with tag `0x90` followed by
/// `0x03`, ASCII ISRC bytes, and a trailing `0x00` byte (rather than UTF-16LE).
///
/// Returns `(decoded_isrc, total_bytes_consumed)`.
///
/// # Errors
/// Returns [`FormatError`] on unexpected EOF, invalid length/tag, or invalid string bytes.
pub fn decode_isrc_string(buf: &[u8], offset: usize) -> Result<(String, usize)> {
    decode_string_inner(buf, offset, true)
}

fn decode_string_inner(buf: &[u8], offset: usize, is_isrc: bool) -> Result<(String, usize)> {
    const CTX: &str = "DeviceSQL string";
    let &tag = buf.get(offset).ok_or(FormatError::UnexpectedEof {
        context: CTX,
        expected: offset.saturating_add(1),
        actual: buf.len(),
    })?;

    if (tag & 1) == 1 {
        let total_len = usize::from((tag - 1) >> 1);
        if total_len < 1 {
            return Err(FormatError::InvalidLength {
                tag: CTX,
                length: 0,
            });
        }
        let end = offset
            .checked_add(total_len)
            .ok_or(FormatError::InvalidLength {
                tag: CTX,
                length: u32::try_from(total_len).unwrap_or(u32::MAX),
            })?;
        let payload = buf.get(offset + 1..end).ok_or(FormatError::UnexpectedEof {
            context: CTX,
            expected: end,
            actual: buf.len(),
        })?;
        let text = decode_ascii_or_utf8(payload);
        return Ok((text, total_len));
    }

    match tag {
        DEVICESQL_LONG_ASCII_TAG => {
            let (payload, total_len) = read_long_payload(buf, offset, CTX)?;
            let text = decode_ascii_or_utf8(payload);
            Ok((text, total_len))
        }
        DEVICESQL_LONG_UTF16LE_TAG => {
            let (payload, total_len) = read_long_payload(buf, offset, CTX)?;
            // Track slot[0] ISRC quirk: `0x90, u16 total_len, 0x00, 0x03, ASCII..., 0x00`
            if is_isrc && payload.first() == Some(&DEVICESQL_EMPTY_STRING) {
                let inner = &payload[1..];
                let trimmed = inner.strip_suffix(&[0]).unwrap_or(inner);
                return Ok((decode_ascii_or_utf8(trimmed), total_len));
            }
            if payload.len() % 2 != 0 {
                return Err(FormatError::InvalidUtf16 { context: CTX });
            }
            let (pairs, _) = payload.as_chunks::<2>();
            let units: Vec<u16> = pairs.iter().map(|&c| u16::from_le_bytes(c)).collect();
            let text = String::from_utf16(&units)
                .map_err(|_| FormatError::InvalidUtf16 { context: CTX })?;
            Ok((text, total_len))
        }
        _ => Err(FormatError::InvalidField {
            context: CTX,
            detail: format!("unsupported DeviceSQL string tag 0x{tag:02X}"),
        }),
    }
}

fn read_long_payload<'a>(
    buf: &'a [u8],
    offset: usize,
    context: &'static str,
) -> Result<(&'a [u8], usize)> {
    let hdr_end = offset.checked_add(4).ok_or(FormatError::InvalidLength {
        tag: context,
        length: u32::MAX,
    })?;
    let hdr = buf.get(offset..hdr_end).ok_or(FormatError::UnexpectedEof {
        context,
        expected: hdr_end,
        actual: buf.len(),
    })?;
    let total_len = usize::from(u16::from_le_bytes([hdr[1], hdr[2]]));
    if total_len < 4 {
        return Err(FormatError::InvalidLength {
            tag: context,
            length: u32::try_from(total_len).unwrap_or(u32::MAX),
        });
    }
    let end = offset
        .checked_add(total_len)
        .ok_or(FormatError::InvalidLength {
            tag: context,
            length: u32::try_from(total_len).unwrap_or(u32::MAX),
        })?;
    let payload = buf.get(hdr_end..end).ok_or(FormatError::UnexpectedEof {
        context,
        expected: end,
        actual: buf.len(),
    })?;
    Ok((payload, total_len))
}

fn decode_ascii_or_utf8(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_owned(),
        Err(_) => {
            // Legacy ISO-8859-1 / Windows-1252 fallback: map each byte directly to Unicode scalar
            // so real hardware DBs with non-UTF-8 high bytes never fail to open.
            bytes.iter().map(|&b| char::from(b)).collect()
        }
    }
}

/// Encodes a standard `DeviceSQL` string into `out`, aligning `0x40`/`0x90` long strings to a
/// 4-byte boundary relative to `row_start`.
///
/// Returns the byte offset of the encoded string relative to `row_start`.
///
/// # Errors
/// Returns [`FormatError::InvalidLength`] if the encoded string exceeds `u16::MAX` bytes.
pub fn encode_devicesql_string(out: &mut Vec<u8>, row_start: usize, value: &str) -> Result<usize> {
    if value.is_ascii() {
        let bytes = value.as_bytes();
        if bytes.len() <= DEVICESQL_MAX_SHORT_ASCII_LEN {
            let rel_ofs = out.len() - row_start;
            let total_len = bytes.len() + 1;
            let tag =
                u8::try_from((total_len << 1) | 1).map_err(|_| FormatError::InvalidLength {
                    tag: "DeviceSQL short string",
                    length: u32::try_from(total_len).unwrap_or(u32::MAX),
                })?;
            out.push(tag);
            out.extend_from_slice(bytes);
            return Ok(rel_ofs);
        }
        align_up_4(out, row_start);
        let rel_ofs = out.len() - row_start;
        let total_len = bytes
            .len()
            .checked_add(4)
            .and_then(|v| u16::try_from(v).ok())
            .ok_or(FormatError::InvalidLength {
                tag: "DeviceSQL long ASCII string",
                length: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
            })?;
        out.push(DEVICESQL_LONG_ASCII_TAG);
        out.extend_from_slice(&total_len.to_le_bytes());
        out.push(0);
        out.extend_from_slice(bytes);
        return Ok(rel_ofs);
    }

    encode_utf16le_string(out, row_start, value)
}

/// Encodes a string unconditionally as a `0x90` UTF-16LE `DeviceSQL` string (used by `DJDBMENUITEMS`
/// columns and any non-ASCII text), aligned to a 4-byte boundary relative to `row_start`.
///
/// Returns the byte offset of the encoded string relative to `row_start`.
///
/// # Errors
/// Returns [`FormatError::InvalidLength`] if the encoded string exceeds `u16::MAX` bytes.
pub fn encode_utf16le_string(out: &mut Vec<u8>, row_start: usize, value: &str) -> Result<usize> {
    align_up_4(out, row_start);
    let rel_ofs = out.len() - row_start;
    let utf16_bytes_len = value.encode_utf16().count().saturating_mul(2);
    let total_len = utf16_bytes_len
        .checked_add(4)
        .and_then(|v| u16::try_from(v).ok())
        .ok_or(FormatError::InvalidLength {
            tag: "DeviceSQL UTF-16LE string",
            length: u32::try_from(utf16_bytes_len).unwrap_or(u32::MAX),
        })?;
    out.push(DEVICESQL_LONG_UTF16LE_TAG);
    out.extend_from_slice(&total_len.to_le_bytes());
    out.push(0);
    for unit in value.encode_utf16() {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    Ok(rel_ofs)
}

/// Encodes a Track `slot[0]` ISRC string using rekordbox's exact quirk:
/// - Empty ISRC -> single byte `0x03`
/// - Non-empty ISRC -> 4-byte-aligned `0x90, u16 LE (6 + len), 0x00, 0x03, ASCII_bytes, 0x00`
///
/// Returns the byte offset of the encoded ISRC relative to `row_start`.
///
/// # Errors
/// Returns [`FormatError::InvalidLength`] if the encoded ISRC exceeds `u16::MAX` bytes.
pub fn encode_isrc_string(out: &mut Vec<u8>, row_start: usize, isrc: &str) -> Result<usize> {
    if isrc.is_empty() {
        let rel_ofs = out.len() - row_start;
        out.push(DEVICESQL_EMPTY_STRING);
        return Ok(rel_ofs);
    }
    align_up_4(out, row_start);
    let rel_ofs = out.len() - row_start;
    let bytes = isrc.as_bytes();
    let total_len = bytes
        .len()
        .checked_add(6)
        .and_then(|v| u16::try_from(v).ok())
        .ok_or(FormatError::InvalidLength {
            tag: "DeviceSQL ISRC string",
            length: u32::try_from(bytes.len()).unwrap_or(u32::MAX),
        })?;
    out.push(DEVICESQL_LONG_UTF16LE_TAG);
    out.extend_from_slice(&total_len.to_le_bytes());
    out.push(0x00);
    out.push(DEVICESQL_EMPTY_STRING);
    out.extend_from_slice(bytes);
    out.push(0x00);
    Ok(rel_ofs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_ascii_encoding_matches_rekordbox_bytes() {
        let mut buf = Vec::new();
        let o0 = encode_devicesql_string(&mut buf, 0, "");
        assert_eq!(o0.ok(), Some(0));
        assert_eq!(buf, vec![0x03]);

        buf.clear();
        let _ = encode_devicesql_string(&mut buf, 0, "ON");
        assert_eq!(buf, b"\x07ON");

        buf.clear();
        let _ = encode_devicesql_string(&mut buf, 0, "2024-03-06");
        assert_eq!(buf, b"\x172024-03-06");
    }

    #[test]
    fn long_ascii_and_utf16le_roundtrip() {
        let long_ascii = "A".repeat(130);
        let mut buf = vec![0xAA]; // unaligned prefix
        let ofs = encode_devicesql_string(&mut buf, 0, &long_ascii);
        assert_eq!(ofs.ok(), Some(4)); // aligned to 4
        assert_eq!(buf[4], 0x40);
        let decoded = decode_devicesql_string(&buf, 4);
        assert_eq!(decoded.ok(), Some((long_ascii, 134)));

        let mut ubuf = vec![0xBB, 0xCC];
        let uofs = encode_devicesql_string(&mut ubuf, 0, "Sudam\u{00e9}rica");
        assert_eq!(uofs.ok(), Some(4));
        assert_eq!(ubuf[4], 0x90);
        assert_eq!(
            decode_devicesql_string(&ubuf, 4).ok(),
            Some(("Sudam\u{00e9}rica".to_owned(), 24))
        );
    }

    #[test]
    fn isrc_quirk_matches_observed_wire_bytes() {
        let mut buf = Vec::new();
        let ofs = encode_isrc_string(&mut buf, 0, "DEEC33501382");
        assert_eq!(ofs.ok(), Some(0));
        assert_eq!(buf, b"\x90\x12\x00\x00\x03DEEC33501382\x00");
        assert_eq!(
            decode_isrc_string(&buf, 0).ok(),
            Some(("DEEC33501382".to_owned(), 18))
        );

        buf.clear();
        let _ = encode_isrc_string(&mut buf, 0, "");
        assert_eq!(buf, vec![0x03]);
        assert_eq!(decode_isrc_string(&buf, 0).ok(), Some((String::new(), 1)));
    }
}
