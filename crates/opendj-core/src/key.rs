//! 24-key musical key model matching rekordbox `MusicKey::keyNameStr` (indices `0..=23`).

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Display notation preference for [`MusicalKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum KeyNotation {
    /// Alphanumeric Camelot notation (`1A`..`12B`).
    #[default]
    Camelot,
    /// Zero-padded Camelot notation (`01A`..`09B`, `10A`..`12B`).
    CamelotPadded,
    /// Classic Western key name (`Abm`, `B`, `C`, etc.).
    Classic,
    /// `OpenKey` notation (`1m`..`12d`).
    OpenKey,
}

/// All 24 major and minor musical keys indexed `0..=23` in exact rekordbox `MusicKey::keyNameStr` order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MusicalKey {
    /// Index 0: `1A` / `01A` / `Abm` (`G#m`) / `6m`
    Abm = 0,
    /// Index 1: `1B` / `01B` / `B` (`Cb`) / `6d`
    B = 1,
    /// Index 2: `2A` / `02A` / `Ebm` (`D#m`) / `7m`
    Ebm = 2,
    /// Index 3: `2B` / `02B` / `F#` (`Gb`) / `7d`
    Fs = 3,
    /// Index 4: `3A` / `03A` / `Bbm` (`A#m`) / `8m`
    Bbm = 4,
    /// Index 5: `3B` / `03B` / `Db` (`C#`) / `8d`
    Db = 5,
    /// Index 6: `4A` / `04A` / `Fm` / `9m`
    Fm = 6,
    /// Index 7: `4B` / `04B` / `Ab` (`G#`) / `9d`
    Ab = 7,
    /// Index 8: `5A` / `05A` / `Cm` / `10m`
    Cm = 8,
    /// Index 9: `5B` / `05B` / `Eb` (`D#`) / `10d`
    Eb = 9,
    /// Index 10: `6A` / `06A` / `Gm` / `11m`
    Gm = 10,
    /// Index 11: `6B` / `06B` / `Bb` (`A#`) / `11d`
    Bb = 11,
    /// Index 12: `7A` / `07A` / `Dm` / `12m`
    Dm = 12,
    /// Index 13: `7B` / `07B` / `F` / `12d`
    F = 13,
    /// Index 14: `8A` / `08A` / `Am` / `1m`
    Am = 14,
    /// Index 15: `8B` / `08B` / `C` / `1d`
    C = 15,
    /// Index 16: `9A` / `09A` / `Em` / `2m`
    Em = 16,
    /// Index 17: `9B` / `09B` / `G` / `2d`
    G = 17,
    /// Index 18: `10A` / `Bm` / `3m`
    Bm = 18,
    /// Index 19: `10B` / `D` / `3d`
    D = 19,
    /// Index 20: `11A` / `F#m` (`Gbm`) / `4m`
    Fsm = 20,
    /// Index 21: `11B` / `A` / `4d`
    A = 21,
    /// Index 22: `12A` / `Dbm` (`C#m`) / `5m`
    Dbm = 22,
    /// Index 23: `12B` / `E` / `5d`
    E = 23,
}

#[derive(Debug, Clone, Copy)]
struct KeySpec {
    key: MusicalKey,
    camelot: &'static str,
    padded: &'static str,
    classic: &'static str,
    enharmonic: Option<&'static str>,
    open_key: &'static str,
}

const KEY_TABLE: [KeySpec; 24] = [
    KeySpec {
        key: MusicalKey::Abm,
        camelot: "1A",
        padded: "01A",
        classic: "Abm",
        enharmonic: Some("G#m"),
        open_key: "6m",
    },
    KeySpec {
        key: MusicalKey::B,
        camelot: "1B",
        padded: "01B",
        classic: "B",
        enharmonic: Some("Cb"),
        open_key: "6d",
    },
    KeySpec {
        key: MusicalKey::Ebm,
        camelot: "2A",
        padded: "02A",
        classic: "Ebm",
        enharmonic: Some("D#m"),
        open_key: "7m",
    },
    KeySpec {
        key: MusicalKey::Fs,
        camelot: "2B",
        padded: "02B",
        classic: "F#",
        enharmonic: Some("Gb"),
        open_key: "7d",
    },
    KeySpec {
        key: MusicalKey::Bbm,
        camelot: "3A",
        padded: "03A",
        classic: "Bbm",
        enharmonic: Some("A#m"),
        open_key: "8m",
    },
    KeySpec {
        key: MusicalKey::Db,
        camelot: "3B",
        padded: "03B",
        classic: "Db",
        enharmonic: Some("C#"),
        open_key: "8d",
    },
    KeySpec {
        key: MusicalKey::Fm,
        camelot: "4A",
        padded: "04A",
        classic: "Fm",
        enharmonic: None,
        open_key: "9m",
    },
    KeySpec {
        key: MusicalKey::Ab,
        camelot: "4B",
        padded: "04B",
        classic: "Ab",
        enharmonic: Some("G#"),
        open_key: "9d",
    },
    KeySpec {
        key: MusicalKey::Cm,
        camelot: "5A",
        padded: "05A",
        classic: "Cm",
        enharmonic: None,
        open_key: "10m",
    },
    KeySpec {
        key: MusicalKey::Eb,
        camelot: "5B",
        padded: "05B",
        classic: "Eb",
        enharmonic: Some("D#"),
        open_key: "10d",
    },
    KeySpec {
        key: MusicalKey::Gm,
        camelot: "6A",
        padded: "06A",
        classic: "Gm",
        enharmonic: None,
        open_key: "11m",
    },
    KeySpec {
        key: MusicalKey::Bb,
        camelot: "6B",
        padded: "06B",
        classic: "Bb",
        enharmonic: Some("A#"),
        open_key: "11d",
    },
    KeySpec {
        key: MusicalKey::Dm,
        camelot: "7A",
        padded: "07A",
        classic: "Dm",
        enharmonic: None,
        open_key: "12m",
    },
    KeySpec {
        key: MusicalKey::F,
        camelot: "7B",
        padded: "07B",
        classic: "F",
        enharmonic: None,
        open_key: "12d",
    },
    KeySpec {
        key: MusicalKey::Am,
        camelot: "8A",
        padded: "08A",
        classic: "Am",
        enharmonic: None,
        open_key: "1m",
    },
    KeySpec {
        key: MusicalKey::C,
        camelot: "8B",
        padded: "08B",
        classic: "C",
        enharmonic: None,
        open_key: "1d",
    },
    KeySpec {
        key: MusicalKey::Em,
        camelot: "9A",
        padded: "09A",
        classic: "Em",
        enharmonic: None,
        open_key: "2m",
    },
    KeySpec {
        key: MusicalKey::G,
        camelot: "9B",
        padded: "09B",
        classic: "G",
        enharmonic: None,
        open_key: "2d",
    },
    KeySpec {
        key: MusicalKey::Bm,
        camelot: "10A",
        padded: "10A",
        classic: "Bm",
        enharmonic: None,
        open_key: "3m",
    },
    KeySpec {
        key: MusicalKey::D,
        camelot: "10B",
        padded: "10B",
        classic: "D",
        enharmonic: None,
        open_key: "3d",
    },
    KeySpec {
        key: MusicalKey::Fsm,
        camelot: "11A",
        padded: "11A",
        classic: "F#m",
        enharmonic: Some("Gbm"),
        open_key: "4m",
    },
    KeySpec {
        key: MusicalKey::A,
        camelot: "11B",
        padded: "11B",
        classic: "A",
        enharmonic: None,
        open_key: "4d",
    },
    KeySpec {
        key: MusicalKey::Dbm,
        camelot: "12A",
        padded: "12A",
        classic: "Dbm",
        enharmonic: Some("C#m"),
        open_key: "5m",
    },
    KeySpec {
        key: MusicalKey::E,
        camelot: "12B",
        padded: "12B",
        classic: "E",
        enharmonic: None,
        open_key: "5d",
    },
];

impl MusicalKey {
    /// All 24 keys ordered by rekordbox `MusicKey::keyNameStr` index `0..=23`.
    pub const ALL: [Self; 24] = [
        Self::Abm,
        Self::B,
        Self::Ebm,
        Self::Fs,
        Self::Bbm,
        Self::Db,
        Self::Fm,
        Self::Ab,
        Self::Cm,
        Self::Eb,
        Self::Gm,
        Self::Bb,
        Self::Dm,
        Self::F,
        Self::Am,
        Self::C,
        Self::Em,
        Self::G,
        Self::Bm,
        Self::D,
        Self::Fsm,
        Self::A,
        Self::Dbm,
        Self::E,
    ];

    /// Looks up a [`MusicalKey`] by its rekordbox index (`0..=23`).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidKeyIndex`] if `index >= 24`.
    pub const fn from_index(index: u8) -> Result<Self, CoreError> {
        if (index as usize) < Self::ALL.len() {
            Ok(Self::ALL[index as usize])
        } else {
            Err(CoreError::InvalidKeyIndex(index))
        }
    }

    /// Returns the rekordbox `MusicKey::keyNameStr` index (`0..=23`).
    #[must_use]
    pub const fn index(self) -> u8 {
        self as u8
    }

    const fn spec(self) -> &'static KeySpec {
        &KEY_TABLE[self as usize]
    }

    /// Returns the unpadded Camelot notation (`"1A"`..`"12B"`).
    #[must_use]
    pub const fn camelot(self) -> &'static str {
        self.spec().camelot
    }

    /// Returns the two-digit zero-padded Camelot notation (`"01A"`..`"09B"`, `"10A"`..`"12B"`).
    #[must_use]
    pub const fn camelot_padded(self) -> &'static str {
        self.spec().padded
    }

    /// Returns the primary Classic notation matching rekordbox (`"Abm"`, `"B"`, `"F#"`, etc.).
    #[must_use]
    pub const fn classic(self) -> &'static str {
        self.spec().classic
    }

    /// Returns the alternate enharmonic Classic notation if defined in rekordbox's table
    /// (e.g., `Some("G#m")` for `Abm`, `Some("Cb")` for `B`).
    #[must_use]
    pub const fn enharmonic(self) -> Option<&'static str> {
        self.spec().enharmonic
    }

    /// Returns the `OpenKey` notation (`"1m"`..`"12d"`).
    #[must_use]
    pub const fn open_key(self) -> &'static str {
        self.spec().open_key
    }

    /// Formats the key in the requested [`KeyNotation`].
    #[must_use]
    pub const fn format(self, notation: KeyNotation) -> &'static str {
        match notation {
            KeyNotation::Camelot => self.camelot(),
            KeyNotation::CamelotPadded => self.camelot_padded(),
            KeyNotation::Classic => self.classic(),
            KeyNotation::OpenKey => self.open_key(),
        }
    }

    /// Returns `true` if this key is minor (Camelot `'A'` / `OpenKey` `'m'`).
    #[must_use]
    pub const fn is_minor(self) -> bool {
        (self as u8).is_multiple_of(2)
    }

    /// Returns `true` if this key is major (Camelot `'B'` / `OpenKey` `'d'`).
    #[must_use]
    pub const fn is_major(self) -> bool {
        !self.is_minor()
    }

    /// Returns the Camelot wheel position (`1..=12`).
    #[must_use]
    pub const fn camelot_number(self) -> u8 {
        (self as u8) / 2 + 1
    }

    /// Returns the relative major/minor key (same Camelot number, opposite mode).
    #[must_use]
    pub const fn relative(self) -> Self {
        Self::ALL[(self as usize) ^ 1]
    }

    /// Returns `true` if `self` and `other` are harmonically compatible on the Camelot wheel
    /// (identical key, relative major/minor, or ±1 hour in the same mode).
    #[must_use]
    pub const fn is_harmonic_compatible(self, other: Self) -> bool {
        let a = self.camelot_number();
        let b = other.camelot_number();
        if a == b {
            return true;
        }
        if self.is_minor() != other.is_minor() {
            return false;
        }
        let diff = a.abs_diff(b);
        diff == 1 || diff == 11
    }

    /// Parses a musical key from Camelot (`1A`..`12B`), padded Camelot (`01A`..`09B`),
    /// Classic (`Abm`, `F#`, `C`, etc.), enharmonic (`G#m`, `Gb`, `Cb`, etc.), or `OpenKey` (`1m`..`12d`).
    ///
    /// Also normalizes Unicode sharp (`♯`) and flat (`♭`) symbols and leading/trailing whitespace.
    ///
    /// # Errors
    /// Returns [`CoreError::UnknownMusicalKey`] if `input` does not match any of the 24 keys.
    pub fn parse(input: &str) -> Result<Self, CoreError> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(CoreError::UnknownMusicalKey(input.to_owned()));
        }
        let normalized = trimmed.replace('♯', "#").replace('♭', "b");

        for spec in &KEY_TABLE {
            if normalized.eq_ignore_ascii_case(spec.camelot)
                || normalized.eq_ignore_ascii_case(spec.padded)
                || normalized.eq_ignore_ascii_case(spec.classic)
                || normalized.eq_ignore_ascii_case(spec.open_key)
                || spec
                    .enharmonic
                    .is_some_and(|alt| normalized.eq_ignore_ascii_case(alt))
            {
                return Ok(spec.key);
            }
        }

        // Also accept padded OpenKey forms like "01m".."09d" if present in third-party tags.
        if normalized.len() == 3 && normalized.starts_with('0') {
            let unpadded = &normalized[1..];
            for spec in &KEY_TABLE {
                if unpadded.eq_ignore_ascii_case(spec.open_key) {
                    return Ok(spec.key);
                }
            }
        }

        Err(CoreError::UnknownMusicalKey(input.to_owned()))
    }
}

impl TryFrom<u8> for MusicalKey {
    type Error = CoreError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        Self::from_index(value)
    }
}

impl From<MusicalKey> for u8 {
    fn from(key: MusicalKey) -> Self {
        key.index()
    }
}

impl fmt::Display for MusicalKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.camelot())
    }
}

impl FromStr for MusicalKey {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}
