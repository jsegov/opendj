//! Waveform buffers (`PWAV`..`PWV7`, `PWVC`) and audio seek tables (`PVBR`, `PVB2`).

use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Fixed column count of `PWAV` preview mono/blue waveform (`.DAT`).
pub const PWAV_COLUMNS: usize = 400;

/// Fixed column count of `PWV2` tiny preview waveform (`.DAT`).
pub const PWV2_COLUMNS: usize = 100;

/// Fixed column count of `PWV4` preview RGB color waveform (`.EXT`).
pub const PWV4_COLUMNS: usize = 1_200;

/// Fixed column count of `PWV6` preview (whole) 3-band waveform (`.2EX`).
pub const PWV6_COLUMNS: usize = 1_200;

/// Entry rate (columns per second) for detailed scroll waveforms (`PWV3`, `PWV5`, `PWV7`).
pub const DETAILED_WAVEFORM_FPS: u32 = 150;

/// Default 3-band normalization gain coefficients (`[Low, Mid, High]` in percent).
pub const DEFAULT_PWVC: [u16; 3] = [100, 100, 100];

/// Number of `u32` entries in an ANLZ `PVBR` MP3 VBR seek table (400 intervals + total byte length).
pub const PVBR_ENTRY_COUNT: usize = 401;

/// Complete per-track waveform set across ANLZ `.DAT`, `.EXT`, and `.2EX`.
///
/// **Important ANLZ naming invariant:**
/// - `pwv6` (`PWV6`) is the fixed **1,200-column Preview (Whole)** 3-band waveform.
/// - `pwv7` (`PWV7`) is the **150 fps Detailed (Scroll)** 3-band waveform.
/// - `pwv4` (`PWV4`) stores **signed `i8`** 6-byte columns `[+peak, -trough, LPF_400Hz_env, Low, Mid, High]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaveformSet {
    /// `PWAV` (`.DAT`): 400 × `u8` preview mono/blue waveform (`bits 7..5` whiteness, `bits 4..0` height).
    pub pwav: Vec<u8>,
    /// `PWV2` (`.DAT`): 100 × `u8` tiny preview mono waveform (`bits 3..0` height `1..15`).
    pub pwv2: Vec<u8>,
    /// `PWV3` (`.EXT`): `N` × `u8` detailed mono/blue scroll waveform at 150 fps.
    pub pwv3: Vec<u8>,
    /// `PWV4` (`.EXT`): 1,200 × `[i8; 6]` signed preview RGB color waveform.
    pub pwv4: Vec<[i8; 6]>,
    /// `PWV5` (`.EXT`): `N` × `u16` detailed RGB scroll waveform (`RRRGGGBBBHHHHH00`) at 150 fps.
    pub pwv5: Vec<u16>,
    /// `PWV6` (`.2EX`): 1,200 × `[u8; 3]` **Preview (Whole)** 3-band waveform `[Low, Mid, High]`.
    pub pwv6: Vec<[u8; 3]>,
    /// `PWV7` (`.2EX`): `N` × `[u8; 3]` **Detailed (Scroll)** 3-band waveform `[Low, Mid, High]` at 150 fps.
    pub pwv7: Vec<[u8; 3]>,
    /// `PWVC` (`.2EX`): 3-band normalization gain coefficients `[Low, Mid, High]` in percent (default `[100, 100, 100]`).
    pub pwvc: [u16; 3],
}

impl Default for WaveformSet {
    fn default() -> Self {
        Self {
            pwav: Vec::new(),
            pwv2: Vec::new(),
            pwv3: Vec::new(),
            pwv4: Vec::new(),
            pwv5: Vec::new(),
            pwv6: Vec::new(),
            pwv7: Vec::new(),
            pwvc: DEFAULT_PWVC,
        }
    }
}

impl WaveformSet {
    /// Computes the exact expected 150 fps detailed waveform column count matching rekordbox:
    /// `ceil(num_samples * 150 / sample_rate_hz)`.
    #[must_use]
    pub fn expected_detailed_columns(num_samples: u64, sample_rate_hz: u32) -> usize {
        if num_samples == 0 || sample_rate_hz == 0 {
            return 0;
        }
        let cols = num_samples
            .saturating_mul(u64::from(DETAILED_WAVEFORM_FPS))
            .div_ceil(u64::from(sample_rate_hz));
        usize::try_from(cols).unwrap_or(usize::MAX)
    }

    /// Validates non-empty fixed preview lengths (`PWAV`=400, `PWV2`=100, `PWV4`=1200, `PWV6`=1200)
    /// and verifies that all populated 150 fps detailed streams (`PWV3`, `PWV5`, `PWV7`) share the exact
    /// same column count.
    ///
    /// # Errors
    /// Returns [`CoreError::InvalidWaveformLength`] or [`CoreError::WaveformCountMismatch`].
    pub fn validate(&self) -> Result<(), CoreError> {
        if !self.pwav.is_empty() && self.pwav.len() != PWAV_COLUMNS {
            return Err(CoreError::InvalidWaveformLength {
                tag: "PWAV",
                expected: PWAV_COLUMNS,
                actual: self.pwav.len(),
            });
        }
        if !self.pwv2.is_empty() && self.pwv2.len() != PWV2_COLUMNS {
            return Err(CoreError::InvalidWaveformLength {
                tag: "PWV2",
                expected: PWV2_COLUMNS,
                actual: self.pwv2.len(),
            });
        }
        if !self.pwv4.is_empty() && self.pwv4.len() != PWV4_COLUMNS {
            return Err(CoreError::InvalidWaveformLength {
                tag: "PWV4",
                expected: PWV4_COLUMNS,
                actual: self.pwv4.len(),
            });
        }
        if !self.pwv6.is_empty() && self.pwv6.len() != PWV6_COLUMNS {
            return Err(CoreError::InvalidWaveformLength {
                tag: "PWV6",
                expected: PWV6_COLUMNS,
                actual: self.pwv6.len(),
            });
        }

        let non_empty_detailed = [self.pwv3.len(), self.pwv5.len(), self.pwv7.len()];
        if let Some(&first) = non_empty_detailed.iter().find(|&&len| len > 0)
            && non_empty_detailed
                .iter()
                .any(|&len| len > 0 && len != first)
        {
            return Err(CoreError::WaveformCountMismatch {
                pwv3: self.pwv3.len(),
                pwv5: self.pwv5.len(),
                pwv7: self.pwv7.len(),
            });
        }
        Ok(())
    }
}

/// Single 20-byte FLAC seek point serialized inside ANLZ `PVB2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct FlacSeekPoint {
    /// Sample number of the first sample in the target FLAC frame.
    pub sample_number: u64,
    /// Byte offset from the first frame header to the target frame.
    pub stream_offset: u64,
    /// Number of samples in the target frame.
    pub frame_samples: u32,
}

/// Format-specific audio seek table captured inline during decoding (`PVBR` / `PVB2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeekTable {
    /// MP3 VBR seek table (`PVBR`): 400 interval byte offsets + total byte size at `[400]`.
    Mp3Vbr(Vec<u32>),
    /// FLAC frame seek table (`PVB2`): sequence of 20-byte `FlacSeekPoint` records.
    Flac(Vec<FlacSeekPoint>),
}
