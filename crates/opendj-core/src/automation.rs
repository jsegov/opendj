//! Shared automation identifiers, parameter enums, and pure ramp-curve evaluation shared across
//! `opendj-audio`, `opendj-planner`, `opendj-desktop`, and future voice control.

use std::f32::consts::FRAC_PI_2;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Monotonic group identifier associating related ramps and scheduled actions (`0` = ungrouped).
///
/// Sized as `u32` so every valid value round-trips losslessly through IEEE-754 `f64` JavaScript
/// `Number` IPC bindings and fits naturally in the 280-byte `ODJT` V2 telemetry frame.
pub type AutomationGroupId = u32;

/// Reserved [`AutomationGroupId`] for set-prep PTT monitor ducking.
///
/// Exempt from `Esc` abort, `Cmd+Z` undo, and telemetry `active_automation_group` reporting.
pub const VOICE_DUCK_GROUP_ID: AutomationGroupId = u32::MAX;

/// Interpolation shape for an automated mixer or transport parameter ramp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RampCurve {
    /// Constant-rate linear interpolation `f(t) = t`.
    #[default]
    Linear,
    /// Quadratic ease-in `f(t) = t^2` (slow start, accelerating finish).
    EaseIn,
    /// Quadratic ease-out `f(t) = t * (2 - t)` (fast start, gentle finish).
    EaseOut,
    /// Smooth C1 S-curve (Hermite smoothstep `f(t) = 3t^2 - 2t^3`).
    #[serde(rename = "s_curve")]
    SCurve,
    /// Equal-power fade-in curve `f(t) = sin(t * pi / 2)` (`f(0.5) = sqrt(2)/2 ~= -3.01 dB`).
    ///
    /// For constant-power crossfades, pair fade-in `eval(t)` with fade-out `eval(1.0 - t)` so
    /// `in^2 + out^2 == 1.0`.
    EqualPower,
    /// Pedestal-corrected `-48 dB..0 dB` exponential amplitude curve normalized to `[0.0, 1.0]`.
    #[serde(rename = "exponential_db")]
    ExponentialDb,
    /// Holds `0.0` for all `t < 1.0` and steps instantaneously to `1.0` at `t >= 1.0`.
    StepAtEnd,
}

impl RampCurve {
    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::EaseIn => "ease_in",
            Self::EaseOut => "ease_out",
            Self::SCurve => "s_curve",
            Self::EqualPower => "equal_power",
            Self::ExponentialDb => "exponential_db",
            Self::StepAtEnd => "step_at_end",
        }
    }

    /// Evaluates the normalized curve at progress `t` in `[0.0, 1.0]`, returning a finite value in
    /// `[0.0, 1.0]`.
    ///
    /// Inputs `<= 0.0` or `NaN` return `0.0`; inputs `>= 1.0` return `1.0`.
    #[must_use]
    pub fn eval(self, t: f32) -> f32 {
        // Exact pedestal-corrected -48 dB..0 dB exponential amplitude scale:
        // 48 dB / 20 = 2.4 decades; 10^2.4 - 1 = 250.18864315...
        const EXP_DB_DECADES: f32 = 2.4;
        const EXP_DB_DENOM: f32 = 250.188_64;

        if t.is_nan() || t <= 0.0 {
            return 0.0;
        }
        if t >= 1.0 {
            return 1.0;
        }

        match self {
            Self::Linear => t,
            Self::EaseIn => t * t,
            Self::EaseOut => t * (2.0 - t),
            Self::SCurve => t * t * (3.0 - 2.0 * t),
            Self::EqualPower => (t * FRAC_PI_2).sin().clamp(0.0, 1.0),
            Self::ExponentialDb => {
                ((10.0_f32.powf(EXP_DB_DECADES * t) - 1.0) / EXP_DB_DENOM).clamp(0.0, 1.0)
            }
            Self::StepAtEnd => 0.0,
        }
    }
}

impl fmt::Display for RampCurve {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RampCurve {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "linear" => Ok(Self::Linear),
            "ease_in" => Ok(Self::EaseIn),
            "ease_out" => Ok(Self::EaseOut),
            "s_curve" => Ok(Self::SCurve),
            "equal_power" => Ok(Self::EqualPower),
            "exponential_db" => Ok(Self::ExponentialDb),
            "step_at_end" => Ok(Self::StepAtEnd),
            _ => Err(CoreError::InvalidMirEnum {
                kind: "RampCurve",
                value: s.to_owned(),
            }),
        }
    }
}

/// Isolator EQ band identifier for per-band automation and manual slider Take Over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EqBand {
    /// Low-frequency band (`< 300 Hz`).
    Low,
    /// Mid-frequency band (`300..4,000 Hz`).
    Mid,
    /// High-frequency band (`> 4,000 Hz`).
    High,
}

impl EqBand {
    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Mid => "mid",
            Self::High => "high",
        }
    }
}

impl fmt::Display for EqBand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EqBand {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "low" => Ok(Self::Low),
            "mid" => Ok(Self::Mid),
            "high" => Ok(Self::High),
            _ => Err(CoreError::InvalidMirEnum {
                kind: "EqBand",
                value: s.to_owned(),
            }),
        }
    }
}

/// Per-deck automatable parameter identifier shared across recipes, telemetry bitmasks, and UI Take Over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeckAutomationParam {
    /// Low isolator EQ gain in perceptual dB (`automated_param_mask` bit 0).
    #[serde(rename = "eq_low")]
    EqLow,
    /// Mid isolator EQ gain in perceptual dB (`automated_param_mask` bit 1).
    #[serde(rename = "eq_mid")]
    EqMid,
    /// High isolator EQ gain in perceptual dB (`automated_param_mask` bit 2).
    #[serde(rename = "eq_high")]
    EqHigh,
    /// Bipolar resonant DJ filter position in `[-1.0, +1.0]` (`automated_param_mask` bit 3).
    Filter,
    /// Channel volume fader in `[0.0, 1.0]` (`automated_param_mask` bit 4).
    Fader,
    /// Channel input trim in dB (`automated_param_mask` bit 5).
    #[serde(rename = "trim_db")]
    TrimDb,
    /// Deck playback pitch/tempo ratio for BPM glide (`automated_param_mask` bit 6).
    #[serde(rename = "pitch_ratio")]
    PitchRatio,
}

impl DeckAutomationParam {
    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EqLow => "eq_low",
            Self::EqMid => "eq_mid",
            Self::EqHigh => "eq_high",
            Self::Filter => "filter",
            Self::Fader => "fader",
            Self::TrimDb => "trim_db",
            Self::PitchRatio => "pitch_ratio",
        }
    }

    /// Returns the canonical `ODJT` V2 per-deck `automated_param_mask` bit for this parameter.
    #[must_use]
    pub const fn telemetry_mask_bit(self) -> u32 {
        match self {
            Self::EqLow => 1 << 0,
            Self::EqMid => 1 << 1,
            Self::EqHigh => 1 << 2,
            Self::Filter => 1 << 3,
            Self::Fader => 1 << 4,
            Self::TrimDb => 1 << 5,
            Self::PitchRatio => 1 << 6,
        }
    }
}

impl fmt::Display for DeckAutomationParam {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DeckAutomationParam {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "eq_low" => Ok(Self::EqLow),
            "eq_mid" => Ok(Self::EqMid),
            "eq_high" => Ok(Self::EqHigh),
            "filter" => Ok(Self::Filter),
            "fader" => Ok(Self::Fader),
            "trim_db" => Ok(Self::TrimDb),
            "pitch_ratio" => Ok(Self::PitchRatio),
            _ => Err(CoreError::InvalidMirEnum {
                kind: "DeckAutomationParam",
                value: s.to_owned(),
            }),
        }
    }
}
