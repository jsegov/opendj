//! Beatgrid domain types (`BeatEntry`, `BeatGrid`, `BeatAnalysisMode`) matching ANLZ `PQTZ`/`PQT2`.

use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Beat detection mode stored in `PQT2.beat_analysis_type` and local analysis state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BeatAnalysisMode {
    /// Constant-tempo grid (`PQT2.beat_analysis_type == 0x01`, RANSAC / Normal mode).
    #[default]
    Normal,
    /// Variable-tempo grid (Viterbi / DBN Dynamic mode).
    Dynamic,
}

impl BeatAnalysisMode {
    /// Returns the wire byte used in `PQT2 +0x10`.
    #[must_use]
    pub const fn to_pqt2_byte(self) -> u8 {
        match self {
            Self::Normal => 0x01,
            Self::Dynamic => 0x02,
        }
    }

    /// Parses a `PQT2 +0x10` `beat_analysis_type` byte.
    #[must_use]
    pub const fn from_pqt2_byte(byte: u8) -> Self {
        match byte {
            0x02 => Self::Dynamic,
            _ => Self::Normal,
        }
    }
}

/// Single beat marker combining `PQTZ` millisecond data with `PQT2` sub-millisecond microseconds.
///
/// Full timestamp in microseconds is `time_ms * 1_000 + time_us`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BeatEntry {
    /// Beat position within a 4/4 bar (`1..=4`, where `1` is the downbeat).
    pub beat_num: u16,
    /// Instantaneous tempo at this beat as `BPM * 100` (e.g. `12800` for `128.00` BPM).
    pub bpm_x100: u16,
    /// Millisecond component of the beat timestamp (`PQTZ`).
    pub time_ms: u32,
    /// Sub-millisecond microsecond offset (`0..=999`, `PQT2`).
    pub time_us: u16,
}

impl BeatEntry {
    /// Creates a validated [`BeatEntry`].
    ///
    /// # Errors
    /// - [`CoreError::InvalidBeatNumber`] if `beat_num` is not in `1..=4`.
    /// - [`CoreError::InvalidMicrosecond`] if `time_us > 999`.
    pub const fn new(
        beat_num: u16,
        bpm_x100: u16,
        time_ms: u32,
        micros: u16,
    ) -> Result<Self, CoreError> {
        if beat_num == 0 || beat_num > 4 {
            return Err(CoreError::InvalidBeatNumber(beat_num));
        }
        if micros > 999 {
            return Err(CoreError::InvalidMicrosecond(micros));
        }
        Ok(Self {
            beat_num,
            bpm_x100,
            time_ms,
            time_us: micros,
        })
    }

    /// Creates a validated [`BeatEntry`] from a total microsecond timestamp.
    ///
    /// # Errors
    /// - [`CoreError::InvalidBeatNumber`] if `beat_num` is not in `1..=4`.
    /// - [`CoreError::InvalidMicrosecond`] if `timestamp_us / 1_000` exceeds `u32::MAX`.
    pub fn from_timestamp_us(
        beat_num: u16,
        bpm_x100: u16,
        timestamp_us: u64,
    ) -> Result<Self, CoreError> {
        let time_ms = u32::try_from(timestamp_us / 1_000)
            .map_err(|_| CoreError::InvalidMicrosecond(u16::MAX))?;
        let micros = u16::try_from(timestamp_us % 1_000)
            .map_err(|_| CoreError::InvalidMicrosecond(u16::MAX))?;
        Self::new(beat_num, bpm_x100, time_ms, micros)
    }

    /// Validates this entry's invariants (`beat_num` in `1..=4`, `time_us` in `0..=999`).
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidBeatNumber`] or [`CoreError::InvalidMicrosecond`].
    pub const fn validate(self) -> Result<(), CoreError> {
        if self.beat_num == 0 || self.beat_num > 4 {
            return Err(CoreError::InvalidBeatNumber(self.beat_num));
        }
        if self.time_us > 999 {
            return Err(CoreError::InvalidMicrosecond(self.time_us));
        }
        Ok(())
    }

    /// Returns the full beat timestamp in microseconds (`time_ms * 1_000 + time_us`).
    #[must_use]
    pub const fn timestamp_us(self) -> u64 {
        (self.time_ms as u64) * 1_000 + (self.time_us as u64)
    }

    /// Returns the instantaneous BPM as `f64`.
    #[must_use]
    pub fn bpm(self) -> f64 {
        f64::from(self.bpm_x100) / 100.0
    }

    /// Returns `true` if this beat is the downbeat (`beat_num == 1`).
    #[must_use]
    pub const fn is_downbeat(self) -> bool {
        self.beat_num == 1
    }
}

/// Complete beatgrid for a track, combining `PQTZ` and `PQT2` metadata and invariants.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BeatGrid {
    /// Analysis mode (`Normal` constant BPM vs `Dynamic` variable BPM).
    pub mode: BeatAnalysisMode,
    /// `PQT2 +0x14` fine beat-adjust offset.
    pub beat_adjust_offset: i16,
    /// `PQT2 +0x30` beat number offset (present in 56-byte `PQT2` headers).
    pub beat_num_offset: u32,
    /// Chronologically ordered beat entries.
    pub entries: Vec<BeatEntry>,
}

impl BeatGrid {
    /// Constructs and validates a [`BeatGrid`].
    ///
    /// # Errors
    /// Returns an error if any entry has invalid `beat_num`/`time_us` or entries are out of order.
    pub fn new(mode: BeatAnalysisMode, entries: Vec<BeatEntry>) -> Result<Self, CoreError> {
        let grid = Self {
            mode,
            beat_adjust_offset: 0,
            beat_num_offset: 0,
            entries,
        };
        grid.validate()?;
        Ok(grid)
    }

    /// Validates all entry ranges and non-decreasing timestamp ordering.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidBeatNumber`], [`CoreError::InvalidMicrosecond`],
    /// or [`CoreError::BeatGridOutOfOrder`].
    pub fn validate(&self) -> Result<(), CoreError> {
        let mut prev_us: Option<u64> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            entry.validate()?;
            let current_us = entry.timestamp_us();
            if let Some(prev) = prev_us
                && current_us < prev
            {
                return Err(CoreError::BeatGridOutOfOrder {
                    index,
                    prev_us: prev,
                    next_us: current_us,
                });
            }
            prev_us = Some(current_us);
        }
        Ok(())
    }

    /// Computes the exact 32-bit `PQT2.pqtz_checksum` verified 662/662 against rekordbox 7:
    ///
    /// `sum((beat_num_i + bpm_x100_i + time_ms_i)) mod 2^32`.
    #[must_use]
    pub fn pqtz_checksum(&self) -> u32 {
        self.entries.iter().fold(0_u32, |acc, entry| {
            acc.wrapping_add(u32::from(entry.beat_num))
                .wrapping_add(u32::from(entry.bpm_x100))
                .wrapping_add(entry.time_ms)
        })
    }

    /// Returns the number of beats in the grid.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the beatgrid has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the first beat anchor (`PQT2 +0x18`), if any.
    #[must_use]
    pub fn first_beat(&self) -> Option<&BeatEntry> {
        self.entries.first()
    }

    /// Returns the last beat anchor (`PQT2 +0x20`), if any.
    #[must_use]
    pub fn last_beat(&self) -> Option<&BeatEntry> {
        self.entries.last()
    }

    /// Returns the mean `bpm_x100` across all beat entries, or `None` if empty.
    #[must_use]
    pub fn average_bpm_x100(&self) -> Option<u16> {
        if self.entries.is_empty() {
            return None;
        }
        let sum: u64 = self.entries.iter().map(|e| u64::from(e.bpm_x100)).sum();
        let count = u64::try_from(self.entries.len()).ok()?;
        let avg = (sum + count / 2) / count;
        u16::try_from(avg).ok()
    }

    /// Finds the index and entry of the beat nearest to `time_us` via binary search.
    #[must_use]
    pub fn nearest_beat_at_us(&self, time_us: u64) -> Option<(usize, &BeatEntry)> {
        if self.entries.is_empty() {
            return None;
        }
        let idx = self
            .entries
            .partition_point(|entry| entry.timestamp_us() < time_us);
        if idx == 0 {
            return Some((0, &self.entries[0]));
        }
        if idx >= self.entries.len() {
            let last = self.entries.len() - 1;
            return Some((last, &self.entries[last]));
        }
        let prev = &self.entries[idx - 1];
        let next = &self.entries[idx];
        let dist_prev = time_us.saturating_sub(prev.timestamp_us());
        let dist_next = next.timestamp_us().saturating_sub(time_us);
        if dist_prev <= dist_next {
            Some((idx - 1, prev))
        } else {
            Some((idx, next))
        }
    }
}
