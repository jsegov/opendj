//! Track identity (`TrackId`) and audio content digest (`AudioHash`).

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::CoreError;

/// Stable track identifier backed by a UUID (with deterministic `u64` bridging for numeric DB/XML IDs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TrackId(Uuid);

impl TrackId {
    /// Generates a new random `UUIDv4` track identifier.
    #[must_use]
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }

    /// Wraps an existing [`Uuid`].
    #[must_use]
    pub const fn from_uuid(uuid: Uuid) -> Self {
        Self(uuid)
    }

    /// Creates a deterministic [`TrackId`] from a numeric `u64` identifier (e.g. `rekordbox.xml` `TrackID`).
    #[must_use]
    pub const fn from_u64(id: u64) -> Self {
        Self(Uuid::from_u128(id as u128))
    }

    /// Returns the underlying [`Uuid`].
    #[must_use]
    pub const fn as_uuid(self) -> Uuid {
        self.0
    }

    /// Returns the `u64` value if this [`TrackId`] was constructed via [`Self::from_u64`]
    /// (upper 64 bits are zero).
    #[must_use]
    pub fn as_u64(self) -> Option<u64> {
        u64::try_from(self.0.as_u128()).ok()
    }

    /// Returns the local rekordbox `USBANLZ` UUID shard directory pair `(<uuid[0..3]>, <uuid[3..]>)`.
    ///
    /// Matches local storage layout `share/PIONEER/USBANLZ/{uuid0..2}/{uuid3..}/ANLZ0000.{DAT,EXT,2EX}`.
    #[must_use]
    pub fn local_anlz_shard(self) -> (String, String) {
        let hyphenated = self.0.hyphenated().to_string();
        let (prefix, rest) = hyphenated.split_at(3);
        (prefix.to_owned(), rest.to_owned())
    }
}

impl Default for TrackId {
    fn default() -> Self {
        Self::new()
    }
}

impl From<Uuid> for TrackId {
    fn from(uuid: Uuid) -> Self {
        Self(uuid)
    }
}

impl From<u64> for TrackId {
    fn from(id: u64) -> Self {
        Self::from_u64(id)
    }
}

impl fmt::Display for TrackId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl FromStr for TrackId {
    type Err = uuid::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Uuid::parse_str(s).map(Self)
    }
}

/// 64-bit `xxHash64` digest of an audio file's raw byte stream, used for incremental analysis
/// and O(1) USB sync diffing (`opendsync.manifest`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AudioHash(u64);

impl AudioHash {
    /// Creates an [`AudioHash`] from a raw `xxHash64` `u64` value.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Returns the underlying `u64` digest value.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Formats the digest as a 16-character lowercase hexadecimal string.
    #[must_use]
    pub fn to_hex(self) -> String {
        format!("{:016x}", self.0)
    }

    /// Parses a 16-character hexadecimal string into an [`AudioHash`].
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidAudioHashHex`] if `hex` is not exactly 16 ASCII hex digits.
    pub fn from_hex(hex: &str) -> Result<Self, CoreError> {
        if hex.len() != 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(CoreError::InvalidAudioHashHex(hex.to_owned()));
        }
        u64::from_str_radix(hex, 16)
            .map(Self)
            .map_err(|_| CoreError::InvalidAudioHashHex(hex.to_owned()))
    }
}

impl From<u64> for AudioHash {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

impl fmt::Display for AudioHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

impl FromStr for AudioHash {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_hex(s)
    }
}
