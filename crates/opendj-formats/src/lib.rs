//! Zero-copy binary and XML format codecs for `open-dj`.
//!
//! Module layout is partitioned for parallel Phase 1B implementation:
//! - [`anlz`] and [`xml`]: ANLZ `.DAT`/`.EXT`/`.2EX` containers and `rekordbox.xml`
//! - [`pdb`], [`settings`], and [`paths`]: `DeviceSQL` `export.pdb`/`exportExt.pdb`, `*SETTING*.DAT`,
//!   `USBANLZ` UTF-16LE path hash, and `/Contents/` path sanitization

// Phase 1A stub crate: pre-declared dependencies (`bytes`, `unicode-normalization`, `proptest`,
// `criterion`) are wired for parallel Phase 1B workers (`formats-anlz` and `formats-usb`).
#![allow(unused_crate_dependencies)]

pub mod anlz;
pub mod error;
pub mod paths;
pub mod pdb;
pub mod settings;
pub mod xml;

pub use bytes::{Buf, BufMut, Bytes, BytesMut};
pub use error::{FormatError, Result};
