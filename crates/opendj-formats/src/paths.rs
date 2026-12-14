//! USB `/Contents/` NFC/48-char path sanitization, `USBANLZ` UTF-16LE path hash
//! (`23497`/`37813`/`%200003`), and artwork bucket path calculation.
//!
//! Owned by Phase 1B `formats-usb`.

use unicode_normalization::UnicodeNormalization;

/// Normalizes a Unicode string to NFC (precomposed form) matching rekordbox `convertToPrecomposedUnicode`.
#[must_use]
pub fn normalize_nfc(input: &str) -> String {
    input.nfc().collect()
}
