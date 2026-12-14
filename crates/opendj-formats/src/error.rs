//! Structured error types shared by all `opendj-formats` codecs.

use thiserror::Error;

/// Convenience result alias for `opendj-formats` operations.
pub type Result<T> = std::result::Result<T, FormatError>;

/// Errors returned while decoding or encoding ANLZ, `DeviceSQL`, settings, path, or XML formats.
#[derive(Debug, Error)]
pub enum FormatError {
    /// Underlying I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Domain invariant error propagated from `opendj-core`.
    #[error("domain error: {0}")]
    Core(#[from] opendj_core::CoreError),

    /// XML parse or serialization error from `quick-xml`.
    #[error("XML error: {0}")]
    Xml(#[from] quick_xml::Error),

    /// UTF-8 decoding failure.
    #[error("UTF-8 decode error: {0}")]
    Utf8(#[from] std::str::Utf8Error),

    /// Invalid UTF-16 string payload.
    #[error("invalid UTF-16 sequence in {context}")]
    InvalidUtf16 {
        /// Tag or table where UTF-16 decoding failed.
        context: &'static str,
    },

    /// Unexpected `FourCC` / file magic bytes.
    #[error("invalid magic bytes: expected {expected}, got {actual:02X?}")]
    InvalidMagic {
        /// Expected `FourCC` or magic string.
        expected: &'static str,
        /// Observed 4 bytes.
        actual: [u8; 4],
    },

    /// Input buffer truncated before expected end of header or section.
    #[error("unexpected EOF in {context}: needed {expected} bytes, got {actual}")]
    UnexpectedEof {
        /// Section or structure being read.
        context: &'static str,
        /// Required byte count.
        expected: usize,
        /// Available byte count.
        actual: usize,
    },

    /// Declared section or header length violates format bounds.
    #[error("invalid header or tag length in {tag}: {length}")]
    InvalidLength {
        /// Tag or structure identifier.
        tag: &'static str,
        /// Invalid length value.
        length: u32,
    },

    /// Checksum or CRC verification failure (`PQT2`, `*SETTING*.DAT`, etc.).
    #[error("checksum mismatch in {context}: expected 0x{expected:08X}, got 0x{actual:08X}")]
    ChecksumMismatch {
        /// Structure or file whose checksum failed.
        context: &'static str,
        /// Expected checksum/CRC value.
        expected: u32,
        /// Computed checksum/CRC value.
        actual: u32,
    },

    /// Generic malformed field value in a binary or XML record.
    #[error("invalid field in {context}: {detail}")]
    InvalidField {
        /// Structure or tag name.
        context: &'static str,
        /// Human-readable description of the violation.
        detail: String,
    },
}
