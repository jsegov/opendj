//! Low-level big-endian slice reader and buffer writer helpers for ANLZ (`PMAI`) codecs.
//!
//! All helpers perform checked bounds arithmetic and return structured [`FormatError`] values
//! without panicking or using `unsafe`.

use crate::{FormatError, Result};

/// Length of the common ANLZ section header prefix (`[4B FourCC][4B len_header][4B len_tag]`).
pub(crate) const SECTION_PREFIX_LEN: usize = 12;

/// Reads a single byte at `offset`.
pub(crate) fn read_u8(buf: &[u8], offset: usize, context: &'static str) -> Result<u8> {
    buf.get(offset).copied().ok_or(FormatError::UnexpectedEof {
        context,
        expected: offset.saturating_add(1),
        actual: buf.len(),
    })
}

/// Reads a big-endian `u16` at `offset`.
pub(crate) fn read_u16_be(buf: &[u8], offset: usize, context: &'static str) -> Result<u16> {
    let slice = read_slice(buf, offset, 2, context)?;
    let bytes: [u8; 2] = slice.try_into().map_err(|_| FormatError::UnexpectedEof {
        context,
        expected: offset.saturating_add(2),
        actual: buf.len(),
    })?;
    Ok(u16::from_be_bytes(bytes))
}

/// Reads a big-endian `i16` at `offset`.
pub(crate) fn read_i16_be(buf: &[u8], offset: usize, context: &'static str) -> Result<i16> {
    let slice = read_slice(buf, offset, 2, context)?;
    let bytes: [u8; 2] = slice.try_into().map_err(|_| FormatError::UnexpectedEof {
        context,
        expected: offset.saturating_add(2),
        actual: buf.len(),
    })?;
    Ok(i16::from_be_bytes(bytes))
}

/// Reads a big-endian `u32` at `offset`.
pub(crate) fn read_u32_be(buf: &[u8], offset: usize, context: &'static str) -> Result<u32> {
    let slice = read_slice(buf, offset, 4, context)?;
    let bytes: [u8; 4] = slice.try_into().map_err(|_| FormatError::UnexpectedEof {
        context,
        expected: offset.saturating_add(4),
        actual: buf.len(),
    })?;
    Ok(u32::from_be_bytes(bytes))
}

/// Reads a big-endian `u64` at `offset`.
pub(crate) fn read_u64_be(buf: &[u8], offset: usize, context: &'static str) -> Result<u64> {
    let slice = read_slice(buf, offset, 8, context)?;
    let bytes: [u8; 8] = slice.try_into().map_err(|_| FormatError::UnexpectedEof {
        context,
        expected: offset.saturating_add(8),
        actual: buf.len(),
    })?;
    Ok(u64::from_be_bytes(bytes))
}

/// Reads a 4-byte `FourCC` at `offset`.
pub(crate) fn read_fourcc(buf: &[u8], offset: usize, context: &'static str) -> Result<[u8; 4]> {
    let slice = read_slice(buf, offset, 4, context)?;
    slice.try_into().map_err(|_| FormatError::UnexpectedEof {
        context,
        expected: offset.saturating_add(4),
        actual: buf.len(),
    })
}

/// Borrows `len` bytes starting at `offset` with overflow-safe bounds checks.
pub(crate) fn read_slice<'a>(
    buf: &'a [u8],
    offset: usize,
    len: usize,
    context: &'static str,
) -> Result<&'a [u8]> {
    let end = offset.checked_add(len).ok_or(FormatError::UnexpectedEof {
        context,
        expected: usize::MAX,
        actual: buf.len(),
    })?;
    buf.get(offset..end).ok_or(FormatError::UnexpectedEof {
        context,
        expected: end,
        actual: buf.len(),
    })
}

/// Validates and parses the 12-byte common header of a tagged ANLZ section.
///
/// Returns `(len_header, len_tag)` as `usize` after confirming `expected_fourcc`,
/// `len_header >= min_header_len`, and `len_tag == buf.len()`.
pub(crate) fn parse_section_prefix(
    buf: &[u8],
    expected_tag: &'static str,
    expected_fourcc: [u8; 4],
    min_header_len: usize,
) -> Result<(usize, usize)> {
    let fourcc = read_fourcc(buf, 0, expected_tag)?;
    if fourcc != expected_fourcc {
        return Err(FormatError::InvalidMagic {
            expected: expected_tag,
            actual: fourcc,
        });
    }
    let len_header_u32 = read_u32_be(buf, 4, expected_tag)?;
    let len_tag_u32 = read_u32_be(buf, 8, expected_tag)?;

    let len_header = usize::try_from(len_header_u32).map_err(|_| FormatError::InvalidLength {
        tag: expected_tag,
        length: len_header_u32,
    })?;
    let len_tag = usize::try_from(len_tag_u32).map_err(|_| FormatError::InvalidLength {
        tag: expected_tag,
        length: len_tag_u32,
    })?;

    if len_header < min_header_len || len_header > len_tag {
        return Err(FormatError::InvalidLength {
            tag: expected_tag,
            length: len_header_u32,
        });
    }
    if len_tag > buf.len() {
        return Err(FormatError::UnexpectedEof {
            context: expected_tag,
            expected: len_tag,
            actual: buf.len(),
        });
    }
    if len_tag != buf.len() {
        return Err(FormatError::InvalidLength {
            tag: expected_tag,
            length: len_tag_u32,
        });
    }

    Ok((len_header, len_tag))
}

/// Converts a `usize` byte length to `u32` or returns [`FormatError::InvalidLength`].
pub(crate) fn checked_u32_len(len: usize, tag: &'static str) -> Result<u32> {
    u32::try_from(len).map_err(|_| FormatError::InvalidLength {
        tag,
        length: u32::MAX,
    })
}

/// Writes the 12-byte common section header (`fourcc`, `len_header`, `len_tag`) to `out`.
pub(crate) fn write_section_prefix(
    out: &mut Vec<u8>,
    fourcc: [u8; 4],
    len_header: u32,
    len_tag: u32,
) {
    out.extend_from_slice(&fourcc);
    out.extend_from_slice(&len_header.to_be_bytes());
    out.extend_from_slice(&len_tag.to_be_bytes());
}

/// Decodes a NUL-terminated (or empty) `UTF-16BE` byte slice into a Rust `String`.
pub(crate) fn decode_utf16be_nul(bytes: &[u8], context: &'static str) -> Result<String> {
    if !bytes.len().is_multiple_of(2) {
        return Err(FormatError::InvalidUtf16 { context });
    }
    let (pairs, _) = bytes.as_chunks::<2>();
    let mut units: Vec<u16> = pairs.iter().map(|&pair| u16::from_be_bytes(pair)).collect();
    while units.last() == Some(&0) {
        units.pop();
    }
    String::from_utf16(&units).map_err(|_| FormatError::InvalidUtf16 { context })
}

/// Encodes a Rust string as NUL-terminated `UTF-16BE` bytes.
pub(crate) fn encode_utf16be_nul(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len().saturating_mul(2).saturating_add(2));
    for unit in text.encode_utf16() {
        out.extend_from_slice(&unit.to_be_bytes());
    }
    out.extend_from_slice(&0_u16.to_be_bytes());
    out
}
