//! Phase-1 Audition Blend sandbox, dual-mode BPM/Key compatibility, transition recipe/linter,
//! automation curves, CDJ hardware cue baking, and `AuditionStateEvent` DTOs.
//!
//! Every enum variant containing digits or acronyms carries an explicit `#[serde(rename = "...")]`
//! verified against generated `apps/desktop/src/bindings.ts` by `assert_serde_specta_enum_parity`.

use opendj_core::{DeckAutomationParam, RampCurve};
use opendj_planner::{
    BakeItemStatus, BakeResolution, CueCapCategory, HardwareTargetProfile, HarmonicRelation,
    LintCode, LintSeverity, OverrideSource, ProposedCueKind, TransitionArchetype, TransitionMode,
};
use serde::{Deserialize, Serialize};
use specta::Type;
use tauri_specta::Event;

use crate::dto::{CueInputDto, CueRecordDto, DeckIdDto, usize_to_u32};

// ============================================================================
// Canonical Automation, Planner & Bake Enums (Zero-Drift serde/specta parity)
// ============================================================================

/// Per-deck automatable parameter identifier matching `ODJT` V2 `automated_param_mask` bits `0..=6`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum DeckAutomationParamDto {
    /// Low isolator EQ gain in perceptual dB (`mask` bit 0).
    #[serde(rename = "eq_low")]
    EqLow,
    /// Mid isolator EQ gain in perceptual dB (`mask` bit 1).
    #[serde(rename = "eq_mid")]
    EqMid,
    /// High isolator EQ gain in perceptual dB (`mask` bit 2).
    #[serde(rename = "eq_high")]
    EqHigh,
    /// Resonant bipolar ZDF-SVF DJ filter (`[-1.0, +1.0]`, `mask` bit 3).
    Filter,
    /// Channel volume fader (`[0.0, 1.0]`, `mask` bit 4).
    Fader,
    /// Channel input trim in dB (`mask` bit 5).
    #[serde(rename = "trim_db")]
    TrimDb,
    /// Playback tempo ratio for phase-synced `bpm_glide` (`mask` bit 6).
    #[serde(rename = "pitch_ratio")]
    PitchRatio,
}

impl From<DeckAutomationParam> for DeckAutomationParamDto {
    fn from(value: DeckAutomationParam) -> Self {
        match value {
            DeckAutomationParam::EqLow => Self::EqLow,
            DeckAutomationParam::EqMid => Self::EqMid,
            DeckAutomationParam::EqHigh => Self::EqHigh,
            DeckAutomationParam::Filter => Self::Filter,
            DeckAutomationParam::Fader => Self::Fader,
            DeckAutomationParam::TrimDb => Self::TrimDb,
            DeckAutomationParam::PitchRatio => Self::PitchRatio,
        }
    }
}

impl From<DeckAutomationParamDto> for DeckAutomationParam {
    fn from(value: DeckAutomationParamDto) -> Self {
        match value {
            DeckAutomationParamDto::EqLow => Self::EqLow,
            DeckAutomationParamDto::EqMid => Self::EqMid,
            DeckAutomationParamDto::EqHigh => Self::EqHigh,
            DeckAutomationParamDto::Filter => Self::Filter,
            DeckAutomationParamDto::Fader => Self::Fader,
            DeckAutomationParamDto::TrimDb => Self::TrimDb,
            DeckAutomationParamDto::PitchRatio => Self::PitchRatio,
        }
    }
}

/// Interpolation shape for an automated parameter ramp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum RampCurveDto {
    /// Linear interpolation `f(t) = t`.
    #[default]
    Linear,
    /// Quadratic ease-in `f(t) = t^2`.
    EaseIn,
    /// Quadratic ease-out `f(t) = t * (2 - t)`.
    EaseOut,
    /// Smooth C1 Hermite S-curve `f(t) = 3t^2 - 2t^3`.
    #[serde(rename = "s_curve")]
    SCurve,
    /// Constant-power fade curve `sin(t * pi / 2)`.
    EqualPower,
    /// Pedestal-corrected `-48 dB..0 dB` exponential amplitude curve.
    #[serde(rename = "exponential_db")]
    ExponentialDb,
    /// Holds `0.0` until `t >= 1.0`, then steps instantaneously to `1.0`.
    StepAtEnd,
}

impl From<RampCurve> for RampCurveDto {
    fn from(value: RampCurve) -> Self {
        match value {
            RampCurve::Linear => Self::Linear,
            RampCurve::EaseIn => Self::EaseIn,
            RampCurve::EaseOut => Self::EaseOut,
            RampCurve::SCurve => Self::SCurve,
            RampCurve::EqualPower => Self::EqualPower,
            RampCurve::ExponentialDb => Self::ExponentialDb,
            RampCurve::StepAtEnd => Self::StepAtEnd,
        }
    }
}

impl From<RampCurveDto> for RampCurve {
    fn from(value: RampCurveDto) -> Self {
        match value {
            RampCurveDto::Linear => Self::Linear,
            RampCurveDto::EaseIn => Self::EaseIn,
            RampCurveDto::EaseOut => Self::EaseOut,
            RampCurveDto::SCurve => Self::SCurve,
            RampCurveDto::EqualPower => Self::EqualPower,
            RampCurveDto::ExponentialDb => Self::ExponentialDb,
            RampCurveDto::StepAtEnd => Self::StepAtEnd,
        }
    }
}

/// Canonical 11-variant DJ transition recipe archetype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum TransitionArchetypeDto {
    /// Phrase-aligned low-band isolator swap with equal-power channel faders.
    BassSwap,
    /// Mid-band scoop clearing vocal masking before handoff.
    VocalMidScoop,
    /// Outgoing Active Loop holding a groove bed under the incoming intro.
    OutroActiveLoop,
    /// High-pass filter washout clearing outgoing low/mid energy.
    #[serde(rename = "hpf_washout")]
    HpfWashout,
    /// Low-pass filter reveal opening the incoming track into the midpoint.
    #[serde(rename = "lpf_reveal")]
    LpfReveal,
    /// Tight build-to-drop atomic cut into the incoming drop downbeat.
    DropSwap,
    /// Beatmatched overlap combined with a smooth phase-synced BPM glide ramp.
    TempoGlideBlend,
    /// Clean phrase-boundary hard cut on a breakdown or beatless reset.
    BreakdownCut,
    /// Simultaneous dual-drop alignment with strict sub-bass handoff.
    DoubleDrop,
    /// Crisp short-window quick-mix phrase cut.
    QuickCut,
    /// User-authored or override-driven custom recipe.
    Custom,
}

impl From<TransitionArchetype> for TransitionArchetypeDto {
    fn from(value: TransitionArchetype) -> Self {
        match value {
            TransitionArchetype::BassSwap => Self::BassSwap,
            TransitionArchetype::VocalMidScoop => Self::VocalMidScoop,
            TransitionArchetype::OutroActiveLoop => Self::OutroActiveLoop,
            TransitionArchetype::HpfWashout => Self::HpfWashout,
            TransitionArchetype::LpfReveal => Self::LpfReveal,
            TransitionArchetype::DropSwap => Self::DropSwap,
            TransitionArchetype::TempoGlideBlend => Self::TempoGlideBlend,
            TransitionArchetype::BreakdownCut => Self::BreakdownCut,
            TransitionArchetype::DoubleDrop => Self::DoubleDrop,
            TransitionArchetype::QuickCut => Self::QuickCut,
            TransitionArchetype::Custom => Self::Custom,
        }
    }
}

impl From<TransitionArchetypeDto> for TransitionArchetype {
    fn from(value: TransitionArchetypeDto) -> Self {
        match value {
            TransitionArchetypeDto::BassSwap => Self::BassSwap,
            TransitionArchetypeDto::VocalMidScoop => Self::VocalMidScoop,
            TransitionArchetypeDto::OutroActiveLoop => Self::OutroActiveLoop,
            TransitionArchetypeDto::HpfWashout => Self::HpfWashout,
            TransitionArchetypeDto::LpfReveal => Self::LpfReveal,
            TransitionArchetypeDto::DropSwap => Self::DropSwap,
            TransitionArchetypeDto::TempoGlideBlend => Self::TempoGlideBlend,
            TransitionArchetypeDto::BreakdownCut => Self::BreakdownCut,
            TransitionArchetypeDto::DoubleDrop => Self::DoubleDrop,
            TransitionArchetypeDto::QuickCut => Self::QuickCut,
            TransitionArchetypeDto::Custom => Self::Custom,
        }
    }
}

/// Mechanical transition strategy supported by `opendj-planner`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum TransitionModeDto {
    /// Multi-bar locked-BPM beatmatched phrase overlap.
    BeatmatchedBlend,
    /// Beatmatched overlap paired with a phase-synced `pitch_ratio` BPM glide ramp.
    TempoGlide,
    /// Outgoing Active Loop holding a groove bed under the incoming intro.
    LoopBridge,
    /// Phrase-boundary cut or drop swap with optional tempo reset.
    BreakdownHardCut,
    /// 2:1 or 1:2 tempo grid alignment.
    HalfDoubleTime,
    /// Simultaneous dual-drop alignment on Beat 1.
    DoubleDrop,
    /// FX tail-out tempo or genre reset.
    EchoOutCut,
    /// Vinyl spinback tempo or genre reset.
    BackspinCut,
    /// Short 4–8 bar quick-mix phrase cut-in.
    QuickPhraseCut,
    /// Tempo-decoupled vocal or acapella wordplay bridge.
    WordplayBridge,
}

impl From<TransitionMode> for TransitionModeDto {
    fn from(value: TransitionMode) -> Self {
        match value {
            TransitionMode::BeatmatchedBlend => Self::BeatmatchedBlend,
            TransitionMode::TempoGlide => Self::TempoGlide,
            TransitionMode::LoopBridge => Self::LoopBridge,
            TransitionMode::BreakdownHardCut => Self::BreakdownHardCut,
            TransitionMode::HalfDoubleTime => Self::HalfDoubleTime,
            TransitionMode::DoubleDrop => Self::DoubleDrop,
            TransitionMode::EchoOutCut => Self::EchoOutCut,
            TransitionMode::BackspinCut => Self::BackspinCut,
            TransitionMode::QuickPhraseCut => Self::QuickPhraseCut,
            TransitionMode::WordplayBridge => Self::WordplayBridge,
        }
    }
}

impl From<TransitionModeDto> for TransitionMode {
    fn from(value: TransitionModeDto) -> Self {
        match value {
            TransitionModeDto::BeatmatchedBlend => Self::BeatmatchedBlend,
            TransitionModeDto::TempoGlide => Self::TempoGlide,
            TransitionModeDto::LoopBridge => Self::LoopBridge,
            TransitionModeDto::BreakdownHardCut => Self::BreakdownHardCut,
            TransitionModeDto::HalfDoubleTime => Self::HalfDoubleTime,
            TransitionModeDto::DoubleDrop => Self::DoubleDrop,
            TransitionModeDto::EchoOutCut => Self::EchoOutCut,
            TransitionModeDto::BackspinCut => Self::BackspinCut,
            TransitionModeDto::QuickPhraseCut => Self::QuickPhraseCut,
            TransitionModeDto::WordplayBridge => Self::WordplayBridge,
        }
    }
}

/// Canonical 7-variant transition lint rule identifier (`e001_vocal_clash..w007_tail_overrun`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum LintCodeDto {
    /// Simultaneous overlapping vocals via 128-Mel `mid_vocal` + `vocal_prob` or `PVDI`.
    #[serde(rename = "e001_vocal_clash")]
    E001VocalClash,
    /// Simultaneous unkilled sub-bass energy on both decks.
    #[serde(rename = "e002_sub_bass_overlap")]
    E002SubBassOverlap,
    /// Outgoing or incoming anchor is off downbeat or hypermeter phrase boundary.
    #[serde(rename = "e003_phrase_misalign")]
    E003PhraseMisalign,
    /// Post-`PitchMode` effective keys clash harmonically outside an atonal exemption.
    #[serde(rename = "e004_harmonic_clash")]
    E004HarmonicClash,
    /// Key Lock ON exceeds stretch cap, or Key Lock OFF falls in dead zone / exceeds semitone cap.
    #[serde(rename = "e005_pitch_or_detune_limit")]
    E005PitchOrDetuneLimit,
    /// Abrupt adjacent energy jump exceeding profile threshold.
    #[serde(rename = "w006_energy_cliff")]
    W006EnergyCliff,
    /// Outgoing transition overruns track tail without an outro loop.
    #[serde(rename = "w007_tail_overrun")]
    W007TailOverrun,
}

impl From<LintCode> for LintCodeDto {
    fn from(value: LintCode) -> Self {
        match value {
            LintCode::E001VocalClash => Self::E001VocalClash,
            LintCode::E002SubBassOverlap => Self::E002SubBassOverlap,
            LintCode::E003PhraseMisalign => Self::E003PhraseMisalign,
            LintCode::E004HarmonicClash => Self::E004HarmonicClash,
            LintCode::E005PitchOrDetuneLimit => Self::E005PitchOrDetuneLimit,
            LintCode::W006EnergyCliff => Self::W006EnergyCliff,
            LintCode::W007TailOverrun => Self::W007TailOverrun,
        }
    }
}

/// Lint diagnostic severity level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum LintSeverityDto {
    /// Rule disabled.
    Off,
    /// Informational note.
    Info,
    /// Non-blocking warning.
    Warning,
    /// Blocking transition error.
    Error,
}

impl From<LintSeverity> for LintSeverityDto {
    fn from(value: LintSeverity) -> Self {
        match value {
            LintSeverity::Off => Self::Off,
            LintSeverity::Info => Self::Info,
            LintSeverity::Warning => Self::Warning,
            LintSeverity::Error => Self::Error,
        }
    }
}

/// Harmonic relationship between two effective keys on the Camelot wheel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum HarmonicRelationDto {
    /// Identical key (`d = 0`, same A/B ring).
    SameKey,
    /// Relative major/minor (`d = 0`, opposite A/B ring).
    Relative,
    /// Adjacent Camelot hour (`±1`, same A/B ring).
    Adjacent,
    /// +2 hours clockwise energy boost (whole-tone lift).
    #[serde(rename = "energy_boost_plus2")]
    EnergyBoostPlus2,
    /// +7 hours clockwise semitone lift.
    #[serde(rename = "semitone_lift_plus7")]
    SemitoneLiftPlus7,
    /// Diagonal modal shift (`±1` hour, opposite A/B ring).
    DiagonalMoodShift,
    /// -2 hours energy drop.
    #[serde(rename = "energy_drop_minus2")]
    EnergyDropMinus2,
    /// Parallel major/minor (same tonic).
    ParallelMode,
    /// Exempt due to atonal/percussion-only mix window.
    AtonalExempt,
    /// One or both keys unknown.
    Unknown,
    /// Harmonically incompatible keys.
    Clash,
}

impl From<HarmonicRelation> for HarmonicRelationDto {
    fn from(value: HarmonicRelation) -> Self {
        match value {
            HarmonicRelation::SameKey => Self::SameKey,
            HarmonicRelation::Relative => Self::Relative,
            HarmonicRelation::Adjacent => Self::Adjacent,
            HarmonicRelation::EnergyBoostPlus2 => Self::EnergyBoostPlus2,
            HarmonicRelation::SemitoneLiftPlus7 => Self::SemitoneLiftPlus7,
            HarmonicRelation::DiagonalMoodShift => Self::DiagonalMoodShift,
            HarmonicRelation::EnergyDropMinus2 => Self::EnergyDropMinus2,
            HarmonicRelation::ParallelMode => Self::ParallelMode,
            HarmonicRelation::AtonalExempt => Self::AtonalExempt,
            HarmonicRelation::Unknown => Self::Unknown,
            HarmonicRelation::Clash => Self::Clash,
        }
    }
}

/// Visual rendering state for a WebGL2 automation curve segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum CurveVisualStateDto {
    /// Static preview curve prior to staging.
    Planned,
    /// Pulsing dashed ghost curve armed to fire at Beat 1 / mix-out frame.
    GhostPending,
    /// Actively executing automation ramp.
    Active,
    /// Completed automation ramp.
    Completed,
    /// Dimmed curve preempted by manual DJ slider Take Over.
    PreemptedManual,
    /// Cancelled via `Esc` abort.
    Aborted,
}

/// Lifecycle status of the active Audition Blend sandbox session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum AuditionStatusDto {
    /// Staged at pre-roll and ready to fire.
    Staged,
    /// Actively playing and executing quantized automation.
    Playing,
    /// Automation group completed naturally.
    Completed,
    /// Automation group was aborted (`Esc`).
    Aborted,
}

/// Pioneer DJ / rekordbox hardware target profile governing cue slot caps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum HardwareTargetProfileDto {
    /// Pioneer CDJ-3000 (`1` Active Loop, `10` Memory Cues, `8` Hot Cues A–H).
    #[default]
    #[serde(rename = "cdj3000")]
    Cdj3000,
    /// Pioneer CDJ-2000NXS2 (`1` Active Loop, `10` Memory Cues, `8` Hot Cues A–H).
    #[serde(rename = "cdj2000_nxs2")]
    Cdj2000Nxs2,
    /// Rekordbox Desktop (`1` Active Loop, `10` Memory Cues, `16` Hot Cues A–P).
    RekordboxDesktop,
}

impl From<HardwareTargetProfileDto> for HardwareTargetProfile {
    fn from(value: HardwareTargetProfileDto) -> Self {
        match value {
            HardwareTargetProfileDto::Cdj3000 => Self::Cdj3000,
            HardwareTargetProfileDto::Cdj2000Nxs2 => Self::Cdj2000Nxs2,
            HardwareTargetProfileDto::RekordboxDesktop => Self::RekordboxDesktop,
        }
    }
}

impl From<HardwareTargetProfile> for HardwareTargetProfileDto {
    fn from(value: HardwareTargetProfile) -> Self {
        match value {
            HardwareTargetProfile::Cdj3000 => Self::Cdj3000,
            HardwareTargetProfile::Cdj2000Nxs2 => Self::Cdj2000Nxs2,
            HardwareTargetProfile::RekordboxDesktop => Self::RekordboxDesktop,
        }
    }
}

/// Canonical 5-variant user resolution choice for baking a proposed cue onto a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum BakeResolutionDto {
    /// Insert the proposed cue cleanly (conflict-free items only).
    Apply,
    /// Overwrite the colliding existing Active Loop, Hot Cue pad, or Memory Cue timestamp.
    ReplaceExisting,
    /// Move a colliding or out-of-range Hot Cue to the next lowest free hardware pad.
    RelocateToNextFreeSlot,
    /// Convert a colliding Active Loop into a standard non-active Memory Loop.
    DowngradeToMemoryLoop,
    /// Skip baking this cue while preserving existing track cues.
    Skip,
}

impl From<BakeResolution> for BakeResolutionDto {
    fn from(value: BakeResolution) -> Self {
        match value {
            BakeResolution::Apply => Self::Apply,
            BakeResolution::ReplaceExisting => Self::ReplaceExisting,
            BakeResolution::RelocateToNextFreeSlot => Self::RelocateToNextFreeSlot,
            BakeResolution::DowngradeToMemoryLoop => Self::DowngradeToMemoryLoop,
            BakeResolution::Skip => Self::Skip,
        }
    }
}

impl From<BakeResolutionDto> for BakeResolution {
    fn from(value: BakeResolutionDto) -> Self {
        match value {
            BakeResolutionDto::Apply => Self::Apply,
            BakeResolutionDto::ReplaceExisting => Self::ReplaceExisting,
            BakeResolutionDto::RelocateToNextFreeSlot => Self::RelocateToNextFreeSlot,
            BakeResolutionDto::DowngradeToMemoryLoop => Self::DowngradeToMemoryLoop,
            BakeResolutionDto::Skip => Self::Skip,
        }
    }
}

/// Hardware cue category whose slot budget was exceeded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum CueCapCategoryDto {
    /// Single Active Loop cap (`1`).
    ActiveLoop,
    /// Memory Cue / Memory Loop cap (`10`).
    MemoryCue,
    /// Hot Cue pad cap (`8` on CDJs, `16` on Rekordbox Desktop).
    HotCue,
}

impl From<CueCapCategory> for CueCapCategoryDto {
    fn from(value: CueCapCategory) -> Self {
        match value {
            CueCapCategory::ActiveLoop => Self::ActiveLoop,
            CueCapCategory::MemoryCue => Self::MemoryCue,
            CueCapCategory::HotCue => Self::HotCue,
        }
    }
}

/// Conflict detection verdict for one proposed hardware cue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BakeItemStatusDto {
    /// Safe to bake without overwriting existing cues or exceeding caps.
    Ready,
    /// Track already has an Active Loop (`max = 1`).
    ActiveLoopCollision {
        /// Existing Active Loop timestamp in milliseconds.
        existing_in_time_ms: u32,
        /// Existing Active Loop comment.
        existing_comment: String,
    },
    /// Target Hot Cue pad is already occupied.
    HotCueSlotOverwrite {
        /// Zero-based Hot Cue pad index (`0..=15`).
        slot_index: u8,
        /// Existing Hot Cue timestamp in milliseconds.
        existing_in_time_ms: u32,
        /// Existing Hot Cue comment.
        existing_comment: String,
    },
    /// Track already has a Memory Cue within `±5 ms`.
    MemoryCueTimeCollision {
        /// Existing Memory Cue timestamp in milliseconds.
        existing_in_time_ms: u32,
        /// Existing Memory Cue comment.
        existing_comment: String,
    },
    /// Baking would exceed the target hardware's slot budget.
    SlotCapExceeded {
        /// Category that exceeded its cap.
        category: CueCapCategoryDto,
        /// Existing cues in this category.
        existing_count: u32,
        /// Proposed count including this cue.
        proposed_count: u32,
        /// Hardware cap for this category.
        cap: u32,
    },
    /// Proposed Hot Cue pad index exceeds the target CDJ pad bank (e.g., pads I–P on CDJ-3000).
    #[serde(rename = "cdj_pad_out_of_range")]
    CdjPadOutOfRange {
        /// Offending 0-based pad index.
        slot_index: u8,
        /// Target hardware maximum hot cues (`8`).
        max_hot_cues: u8,
    },
}

impl From<BakeItemStatus> for BakeItemStatusDto {
    fn from(value: BakeItemStatus) -> Self {
        match value {
            BakeItemStatus::Ready => Self::Ready,
            BakeItemStatus::ActiveLoopCollision {
                existing_in_time_ms,
                existing_comment,
            } => Self::ActiveLoopCollision {
                existing_in_time_ms,
                existing_comment,
            },
            BakeItemStatus::HotCueSlotOverwrite {
                slot_index,
                existing_in_time_ms,
                existing_comment,
            } => Self::HotCueSlotOverwrite {
                slot_index,
                existing_in_time_ms,
                existing_comment,
            },
            BakeItemStatus::MemoryCueTimeCollision {
                existing_in_time_ms,
                existing_comment,
            } => Self::MemoryCueTimeCollision {
                existing_in_time_ms,
                existing_comment,
            },
            BakeItemStatus::SlotCapExceeded {
                category,
                existing_count,
                proposed_count,
                cap,
            } => Self::SlotCapExceeded {
                category: category.into(),
                existing_count: usize_to_u32(existing_count),
                proposed_count: usize_to_u32(proposed_count),
                cap: usize_to_u32(cap),
            },
            BakeItemStatus::CdjPadOutOfRange {
                slot_index,
                max_hot_cues,
            } => Self::CdjPadOutOfRange {
                slot_index,
                max_hot_cues,
            },
        }
    }
}

/// Semantic role of a proposed hardware cue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum ProposedCueKindDto {
    /// Incoming mix-in memory cue point.
    MixInMemory,
    /// Outgoing mix-out memory cue point.
    MixOutMemory,
    /// Outgoing outro Active Loop (`Kind == 4`).
    OutroActiveLoop,
    /// Hot cue marking a key drop entry point.
    DropHotCue,
    /// Hot cue marking a bass/mid swap pivot point.
    SwapHotCue,
    /// Custom user-authored cue point.
    Custom,
}

impl From<ProposedCueKind> for ProposedCueKindDto {
    fn from(value: ProposedCueKind) -> Self {
        match value {
            ProposedCueKind::MixInMemory => Self::MixInMemory,
            ProposedCueKind::MixOutMemory => Self::MixOutMemory,
            ProposedCueKind::OutroActiveLoop => Self::OutroActiveLoop,
            ProposedCueKind::DropHotCue => Self::DropHotCue,
            ProposedCueKind::SwapHotCue => Self::SwapHotCue,
            ProposedCueKind::Custom => Self::Custom,
        }
    }
}

/// Authoring source of a bar-exact automation override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum OverrideSourceDto {
    /// Authored via the desktop UI popover or mixer strip.
    #[default]
    #[serde(rename = "user_ui")]
    UserUi,
    /// Emitted by the Set IDE coding agent.
    AgentChat,
    /// Emitted by the set-prep voice copilot.
    VoiceCopilot,
}

impl From<OverrideSource> for OverrideSourceDto {
    fn from(value: OverrideSource) -> Self {
        match value {
            OverrideSource::UserUi => Self::UserUi,
            OverrideSource::AgentChat => Self::AgentChat,
            OverrideSource::VoiceCopilot => Self::VoiceCopilot,
        }
    }
}

impl From<OverrideSourceDto> for OverrideSource {
    fn from(value: OverrideSourceDto) -> Self {
        match value {
            OverrideSourceDto::UserUi => Self::UserUi,
            OverrideSourceDto::AgentChat => Self::AgentChat,
            OverrideSourceDto::VoiceCopilot => Self::VoiceCopilot,
        }
    }
}

// ============================================================================
// Typed Tauri Event: AuditionStateEvent
// ============================================================================

/// Typed event emitted when real-time audition automation state changes (manual slider Take Over,
/// natural end-of-blend completion, `Esc` abort, `Cmd+Z` undo, or voice/agent session update).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type, Event)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AuditionStateEvent {
    /// User manually moved a mixer/transport control, preempting only that parameter's ramp.
    ParamTakenOver {
        /// Automation group whose parameter was preempted.
        automation_group_id: u32,
        /// Deck whose control was touched.
        deck: DeckIdDto,
        /// Specific parameter preempted by manual input.
        param: DeckAutomationParamDto,
    },
    /// Active audition automation group finished cleanly on the real-time audio thread.
    BlendCompleted {
        /// Audition session identifier.
        session_id: String,
        /// Completed automation group identifier.
        automation_group_id: u32,
    },
    /// Active automation group was aborted via `Esc` / `abort_automation`.
    AutomationAborted {
        /// Cancelled automation group identifier.
        automation_group_id: u32,
    },
    /// Most recent automation group was rolled back via `Cmd+Z` / `undo_last_automation`.
    AutomationUndone {
        /// Remaining undo stack depth (`0..=32`).
        remaining_depth: u32,
        /// Human-readable label of the undone action, if available.
        label: Option<String>,
    },
    /// Active audition session was updated externally (e.g., voice copilot rewind, recipe change,
    /// or scheduled mixer ramps) so WebGL2 ghost curves & HUD stay aligned.
    SessionUpdated {
        /// Full updated audition session snapshot.
        session: Box<AuditionSessionDto>,
    },
}

// ============================================================================
// Transition Preview, Compatibility, Recipe, Linter & Curve DTOs
// ============================================================================

/// Surgical bar/beat-exact automation override layered over a compiled transition archetype.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct BarExactParamOverrideDto {
    /// Stable UUID string for diffing/removal (auto-generated if omitted/empty).
    pub id: String,
    /// Target deck (`A` = Outgoing, `B` = Incoming).
    pub deck: DeckIdDto,
    /// Target automatable parameter.
    pub param: DeckAutomationParamDto,
    /// Zero-based starting beat relative to transition start.
    pub start_rel_beat: u32,
    /// Ramp duration in beats (`0` = instant step).
    pub duration_beats: u16,
    /// Value at `start_rel_beat`.
    pub from_value: f32,
    /// Target value at `start_rel_beat + duration_beats`.
    pub to_value: f32,
    /// Whether the isolator kill flag is asserted at the start of the ramp.
    pub kill_start: bool,
    /// Whether the isolator kill flag is asserted at the end of the ramp.
    pub kill_end: bool,
    /// Interpolation curve shape.
    pub curve: RampCurveDto,
    /// Authoring source (`user_ui`, `agent_chat`, `voice_copilot`).
    pub source: OverrideSourceDto,
}

/// Dual-mode BPM & Key Lock compatibility evaluation for one pitch mode (Key Lock ON or OFF).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct ModeCompatDto {
    /// `true` for Key Lock ON (Master Tempo), `false` for Key Lock OFF (turntable repitch).
    pub key_lock_enabled: bool,
    /// `true` if this mode satisfies all style-profile feasibility constraints.
    pub feasible: bool,
    /// Recommended mechanical transition mode for this pitch mode.
    pub transition_mode: TransitionModeDto,
    /// Outgoing Track A effective BPM.
    pub track_a_effective_bpm: f64,
    /// Incoming Track B effective BPM.
    pub track_b_effective_bpm: f64,
    /// Incoming Track B platter pitch delta percentage (`(r - 1.0) * 100`).
    pub track_b_pitch_percent: f32,
    /// Nearest equal-temperament semitone shift (`0` when Key Lock ON).
    pub semitone_shift: i8,
    /// Residual detune from nearest equal-temperament semitone in cents (`0.0` when Key Lock ON).
    pub detune_cents: f32,
    /// `true` if Key Lock OFF falls into the quarter-tone dead zone (`|detune_cents| > max_cents`).
    pub in_dead_zone: bool,
    /// Effective sounding Camelot key of Track B (e.g. `"5B"`).
    pub effective_key_camelot: Option<String>,
    /// Effective sounding Classic key of Track B (e.g. `"Eb"`).
    pub effective_key_classic: Option<String>,
    /// Harmonic relationship against Track A's effective key.
    pub harmonic_relation: HarmonicRelationDto,
    /// Overall compatibility score on a `0..=100` scale.
    pub score_0_100: u8,
    /// Concise DJ HUD badge (e.g. `"130.0 BPM · KL OFF → 5B (-4¢)"`).
    pub summary_badge: String,
}

/// Parameterized DJ transition recipe exchanged between UI, preview, audition, and cue bake.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct TransitionRecipeDto {
    /// Canonical transition archetype (`bass_swap`, `vocal_mid_scoop`, `outro_active_loop`, ...).
    pub archetype: TransitionArchetypeDto,
    /// Mechanical transition mode (`beatmatched_blend`, `tempo_glide`, `loop_bridge`, ...).
    pub transition_mode: TransitionModeDto,
    /// Zero-based mix-out starting bar on Deck A (UI displays `bar + 1`).
    pub mix_out_bar_a: u32,
    /// Zero-based mix-in starting bar on Deck B (UI displays `bar + 1`).
    pub mix_in_bar_b: u32,
    /// Total transition overlap length in 4/4 bars (`>= 1`).
    pub blend_bars: u16,
    /// Optional 0-based relative pivot bar inside the overlap for the bass/mid swap.
    pub bass_swap_offset_bars: Option<u16>,
    /// Whether Deck B runs with Key Lock ON (`true`) or Key Lock OFF repitch (`false`).
    pub key_lock_b: bool,
    /// Target blend BPM.
    pub target_bpm: f64,
    /// Phase-synced BPM glide span in bars (`0` = no glide).
    pub bpm_glide_bars: u16,
    /// Optional outgoing outro loop length in bars (`None` = off; e.g. `4`, `8`, `16`).
    pub outro_loop_a_bars: Option<u16>,
    /// Mid-band scoop in dB applied on Deck B (`0.0` = flat, e.g. `-12.0` = vocal scoop).
    pub eq_mid_scoop_b_db: f32,
    /// Bipolar filter sweep target on Deck A (`-1.0..=+1.0`, `0.0` = bypass, `+0.65` = HPF washout).
    pub filter_sweep_a: f32,
    /// Bipolar filter sweep starting value on Deck B (`-1.0..=+1.0`, `0.0` = bypass, `-0.65` = LPF reveal).
    pub filter_sweep_b: f32,
    /// Surgical bar-exact automation overrides layered over the archetype baseline.
    pub overrides: Vec<BarExactParamOverrideDto>,
    /// Optional human-readable preset label (e.g. `"Classic Phrase Bass Swap"`).
    pub label: Option<String>,
    /// Optional one-sentence musical rationale.
    pub rationale: Option<String>,
}

/// Transition lint diagnostic (`E001`–`W007`) with optional pre-computed 1-click `[Auto-Fix]` recipe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct TransitionLintDto {
    /// Canonical rule code (`e001_vocal_clash..w007_tail_overrun`).
    pub code: LintCodeDto,
    /// Effective severity (`off`, `info`, `warning`, `error`).
    pub severity: LintSeverityDto,
    /// Concise DJ-actionable message.
    pub message: String,
    /// First 0-based offending relative beat, if beat-localized.
    pub start_rel_beat: Option<u32>,
    /// Last inclusive 0-based offending relative beat, if beat-localized.
    pub end_rel_beat: Option<u32>,
    /// Total offending beat count.
    pub offending_beats: u32,
    /// Human-readable label for the 1-click `[Auto-Fix]` action, if recipe-repairable.
    pub auto_fix_label: Option<String>,
    /// Pre-computed repaired recipe ready to submit to `update_audition_recipe` / preview.
    pub auto_fix_recipe: Option<TransitionRecipeDto>,
}

/// Sample-accurate automation curve segment plotted by WebGL2 overlays (`WaveformRenderer`).
///
/// `start_frame` and `end_frame` are resolved on the Rust control thread identically to the RT
/// `AtDeckFrame` commands so WebGL2 curves and live DSP ramps align with zero drift.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct AutomationCurveSegmentDto {
    /// Owning automation group ID (`0` in preview / staged mode, `>= 1` while playing).
    pub group_id: u32,
    /// Target deck (`A` or `B`).
    pub deck: DeckIdDto,
    /// Target parameter.
    pub param: DeckAutomationParamDto,
    /// Exact zero-based PCM start frame on `deck`.
    pub start_frame: u64,
    /// Exact zero-based PCM end frame on `deck`.
    pub end_frame: u64,
    /// Start timestamp in milliseconds on `deck`.
    pub start_ms: u32,
    /// End timestamp in milliseconds on `deck`.
    pub end_ms: u32,
    /// Starting parameter value.
    pub start_value: f32,
    /// Ending parameter value.
    pub end_value: f32,
    /// Whether the isolator kill flag is active at `start_frame`.
    pub kill_start: bool,
    /// Whether the isolator kill flag is active at `end_frame`.
    pub kill_end: bool,
    /// Interpolation curve shape.
    pub curve: RampCurveDto,
    /// Current visual rendering state (`planned`, `ghost_pending`, `active`, ...).
    pub visual_state: CurveVisualStateDto,
    /// Optional concise HUD milestone pill (e.g. `"LOW SWAP"`, `"MID SCOOP"`, `"HPF WASHOUT"`).
    pub milestone_label: Option<String>,
}

/// Request payload for `compute_transition_preview`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct TransitionPreviewRequestDto {
    /// Outgoing Track A row ID (`tracks.id`).
    pub track_a_id: i64,
    /// Incoming Track B row ID (`tracks.id`).
    pub track_b_id: i64,
    /// Optional target blend BPM (defaults to Track A native BPM or `recipe_override.target_bpm`).
    pub target_bpm: Option<f64>,
    /// Optional built-in style profile ID (defaults to `"house_marathon"`).
    pub style_profile_id: Option<String>,
    /// Optional custom recipe to compile and lint instead of the top ranked proposal.
    pub recipe_override: Option<TransitionRecipeDto>,
}

/// Full dual-mode compatibility, proposed recipes, compiled curves, and lint verdict returned by
/// `compute_transition_preview`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct TransitionPreviewDto {
    /// Style profile identifier used for scoring and linting.
    pub style_profile_id: String,
    /// Effective target blend BPM.
    pub target_bpm: f64,
    /// Key Lock ON compatibility breakdown.
    pub compat_key_lock_on: ModeCompatDto,
    /// Key Lock OFF (turntable repitch) compatibility breakdown.
    pub compat_key_lock_off: ModeCompatDto,
    /// `true` if Key Lock ON is recommended over Key Lock OFF.
    pub recommended_key_lock: bool,
    /// Ranked contrasting default recipe proposals (2–3 items).
    pub recipes: Vec<TransitionRecipeDto>,
    /// Active recipe compiled and linted for `curves_a`, `curves_b`, and `diagnostics`.
    pub active_recipe: TransitionRecipeDto,
    /// Resolved sample-accurate automation curves for Deck A (Outgoing).
    pub curves_a: Vec<AutomationCurveSegmentDto>,
    /// Resolved sample-accurate automation curves for Deck B (Incoming).
    pub curves_b: Vec<AutomationCurveSegmentDto>,
    /// Transition lint diagnostics (`E001`–`W007`) with optional 1-click `[Auto-Fix]`.
    pub diagnostics: Vec<TransitionLintDto>,
}

// ============================================================================
// Audition Blend Sandbox Session DTOs
// ============================================================================

/// Request payload for `stage_audition_blend`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct StageAuditionRequestDto {
    /// Outgoing Track A row ID (`tracks.id`).
    pub track_a_id: i64,
    /// Incoming Track B row ID (`tracks.id`).
    pub track_b_id: i64,
    /// Recipe to stage for audition playback.
    pub recipe: TransitionRecipeDto,
    /// Number of 4/4 pre-roll bars before `mix_out_bar_a` (typically `4`).
    pub pre_roll_bars: u16,
    /// Optional built-in style profile ID (defaults to `"house_marathon"`).
    pub style_profile_id: Option<String>,
}

/// Snapshot of the active Audition Blend sandbox session returned by `stage_audition_blend`,
/// `play_audition_blend`, `rewind_audition_blend`, and `update_audition_recipe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct AuditionSessionDto {
    /// Unique audition session UUID string.
    pub session_id: String,
    /// Active automation group ID (`0` while staged, `>= 1` while playing).
    pub automation_group_id: u32,
    /// Current session lifecycle status.
    pub status: AuditionStatusDto,
    /// Outgoing Track A row ID (`tracks.id`).
    pub track_a_id: i64,
    /// Incoming Track B row ID (`tracks.id`).
    pub track_b_id: i64,
    /// Configured pre-roll length in 4/4 bars.
    pub pre_roll_bars: u16,
    /// Active style profile identifier.
    pub style_profile_id: String,
    /// Deck A staged pre-roll PCM frame.
    pub deck_a_pre_roll_frame: u64,
    /// Deck A exact mix-out trigger PCM frame.
    pub deck_a_mix_out_frame: u64,
    /// Deck B exact mix-in cue PCM frame.
    pub deck_b_mix_in_frame: u64,
    /// Active transition recipe.
    pub recipe: TransitionRecipeDto,
    /// Key Lock ON compatibility summary.
    pub compat_key_lock_on: ModeCompatDto,
    /// Key Lock OFF compatibility summary.
    pub compat_key_lock_off: ModeCompatDto,
    /// Resolved sample-accurate automation curves for Deck A.
    pub curves_a: Vec<AutomationCurveSegmentDto>,
    /// Resolved sample-accurate automation curves for Deck B.
    pub curves_b: Vec<AutomationCurveSegmentDto>,
    /// Lint diagnostics for the active recipe.
    pub diagnostics: Vec<TransitionLintDto>,
    /// `true` when pre-audition deck/mixer state is bookmarked (slot `0`) for `[Exit & Restore]`.
    pub can_restore_previous: bool,
}

// ============================================================================
// Direct Global Hardware Cue Bake DTOs
// ============================================================================

/// Target transition source for `preview_bake_cues`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BakeCuesTargetDto {
    /// Bake cues from the currently active Audition Blend session.
    AuditionCurrent,
    /// Bake cues from an explicit track pair and transition recipe.
    TransitionPair {
        /// Outgoing Track A row ID.
        track_a_id: i64,
        /// Incoming Track B row ID.
        track_b_id: i64,
        /// Transition recipe whose mix-out/active-loop/mix-in/swap cues will be proposed.
        recipe: TransitionRecipeDto,
    },
}

/// Request payload for `preview_bake_cues`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct BakeCuesRequestDto {
    /// Transition source whose cues should be proposed and checked against hardware caps.
    pub target: BakeCuesTargetDto,
    /// Pioneer DJ / rekordbox hardware profile (`cdj3000`, `cdj2000_nxs2`, `rekordbox_desktop`).
    pub hardware_profile: HardwareTargetProfileDto,
}

/// Single proposed cue preview row inside [`TrackCueBakePlanDto`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ProposedCueBakeItemDto {
    /// Stable UUID string identifying this proposed item for `confirm_bake_cues`.
    pub item_id: String,
    /// Semantic role (`mix_out_memory`, `outro_active_loop`, `mix_in_memory`, ...).
    pub kind: ProposedCueKindDto,
    /// Zero-based beat index within the track.
    pub beat_index: u32,
    /// Proposed cue input payload.
    pub cue: CueInputDto,
    /// Conflict / cap detection verdict.
    pub status: BakeItemStatusDto,
    /// Colliding existing global cue record, if any.
    pub existing_cue: Option<CueRecordDto>,
    /// Valid user resolutions selectable in `BakeCuesModal`.
    pub allowed_resolutions: Vec<BakeResolutionDto>,
    /// Safest recommended default resolution.
    pub default_resolution: BakeResolutionDto,
    /// Next free hot cue pad index (`0..max_hot_cues`) when relocation is available.
    pub suggested_free_hot_slot: Option<u8>,
}

/// Per-track hardware cue slot budget and conflict plan inside [`BakeCuesPreviewDto`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct TrackCueBakePlanDto {
    /// SQLite track row ID (`tracks.id`).
    pub track_id: i64,
    /// Portable track UUID string.
    pub track_uuid: String,
    /// Track title.
    pub title: String,
    /// Primary artist.
    pub artist: String,
    /// Existing Hot Cues currently used on this track.
    pub hot_used: u32,
    /// Hardware Hot Cue cap (`8` on CDJs, `16` on Rekordbox Desktop).
    pub hot_cap: u32,
    /// Existing Memory Cues / Loops currently used on this track.
    pub memory_used: u32,
    /// Hardware Memory Cue cap (`10`).
    pub memory_cap: u32,
    /// Existing Active Loops currently used (`0` or `1`).
    pub active_loop_used: u32,
    /// Hardware Active Loop cap (`1`).
    pub active_loop_cap: u32,
    /// Existing Active Loop cue record on this track, if one already exists.
    pub existing_active_loop: Option<CueRecordDto>,
    /// `true` if any proposed item has a conflict or hardware cap warning.
    pub has_conflicts: bool,
    /// Proposed cues and their individual conflict verdicts.
    pub items: Vec<ProposedCueBakeItemDto>,
}

/// Complete cue bake diff preview returned by `preview_bake_cues`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct BakeCuesPreviewDto {
    /// Preview session token passed back to `confirm_bake_cues`.
    pub preview_id: String,
    /// Hardware profile enforced (`cdj3000`, `cdj2000_nxs2`, `rekordbox_desktop`).
    pub hardware_profile: HardwareTargetProfileDto,
    /// Per-track bake plans.
    pub tracks: Vec<TrackCueBakePlanDto>,
    /// Count of conflict-free (`ready`) items.
    pub total_adding: u32,
    /// Count of conflicting items requiring confirmation/resolution.
    pub total_conflicts: u32,
    /// Count of items exceeding hardware slot caps or CDJ pad range.
    pub total_over_cap: u32,
}

/// User resolution decision for one proposed cue item inside [`TrackBakeResolutionDto`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct BakeItemDecisionDto {
    /// Proposed cue item UUID matching [`ProposedCueBakeItemDto::item_id`].
    pub item_id: String,
    /// Selected resolution action.
    pub resolution: BakeResolutionDto,
}

/// Per-track list of user cue bake resolutions inside [`ConfirmBakeCuesRequestDto`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct TrackBakeResolutionDto {
    /// Target track row ID (`tracks.id`).
    pub track_id: i64,
    /// Per-item resolutions (omitted items fall back to their `default_resolution`).
    pub item_decisions: Vec<BakeItemDecisionDto>,
}

/// Request payload for `confirm_bake_cues`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct ConfirmBakeCuesRequestDto {
    /// Preview token returned by `preview_bake_cues`.
    pub preview_id: String,
    /// User resolution choices per track.
    pub resolutions: Vec<TrackBakeResolutionDto>,
}

/// Summary returned after `confirm_bake_cues` commits approved cues to `opendj.db` and live decks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct BakeCuesResultDto {
    /// Total cues written (applied + replaced + relocated + downgraded).
    pub cues_written: u32,
    /// Existing cues replaced via `replace_existing`.
    pub cues_replaced: u32,
    /// Hot cues relocated via `relocate_to_next_free_slot`.
    pub cues_relocated: u32,
    /// Active Loops downgraded to standard Memory Loops via `downgrade_to_memory_loop`.
    pub cues_downgraded: u32,
    /// Proposed cues skipped via `skip`.
    pub cues_skipped: u32,
    /// Track row IDs updated in `opendj.db` and hot-swapped onto live decks.
    pub updated_track_ids: Vec<i64>,
}

/// Result returned by `undo_last_automation` (`Cmd+Z`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct UndoAutomationResultDto {
    /// `true` if an automation group snapshot was popped and restored.
    pub undone: bool,
    /// Label of the undone automation group, if any.
    pub label: Option<String>,
    /// Remaining undo stack depth (`0..=32`).
    pub remaining_depth: u32,
}
