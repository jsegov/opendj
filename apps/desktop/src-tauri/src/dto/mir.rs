//! Phase-1 MIR acoustic intelligence, phrase segmentation, vocal span, and 1-click Bar-1
//! re-anchoring DTOs annotated with `specta::Type`.

use opendj_core::{
    ATONAL_TONAL_STRENGTH_THRESHOLD_X1000, BAR_ONE_CHECK_CONFIDENCE_THRESHOLD, FunctionalRole,
    PhraseLabel, TrackMirFeatures, TrackPhrase, VocalClass, VocalSource, energy_100_to_1_10,
};
use serde::{Deserialize, Serialize};
use specta::Type;

use crate::dto::BeatGridDto;

/// Coarse vocal presence classification (`"instrumental"`, `"chops"`, `"lead"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum VocalClassDto {
    /// Instrumental or percussion-only.
    #[default]
    Instrumental,
    /// Sparse vocal chops, stabs, or background hooks.
    Chops,
    /// Sustained or prominent lead vocal.
    Lead,
}

impl From<VocalClass> for VocalClassDto {
    fn from(value: VocalClass) -> Self {
        match value {
            VocalClass::Instrumental => Self::Instrumental,
            VocalClass::Chops => Self::Chops,
            VocalClass::Lead => Self::Lead,
        }
    }
}

impl From<VocalClassDto> for VocalClass {
    fn from(value: VocalClassDto) -> Self {
        match value {
            VocalClassDto::Instrumental => Self::Instrumental,
            VocalClassDto::Chops => Self::Chops,
            VocalClassDto::Lead => Self::Lead,
        }
    }
}

/// Provenance of vocal-presence detection for a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum VocalSourceDto {
    /// Vocal detection has not run.
    #[default]
    None,
    /// Pure-Rust DSP fallback estimator.
    #[serde(rename = "dsp_fallback")]
    DspFallback,
    /// Apache-2.0 `YAMNet` backbone ONNX inference.
    #[serde(rename = "onnx_yamnet")]
    OnnxYamnet,
    /// MIT Singing Voice Detection CRNN ONNX inference.
    #[serde(rename = "onnx_svd")]
    OnnxSvd,
    /// Imported directly from an existing rekordbox ANLZ `PVDI` section.
    #[serde(rename = "imported_pvdi")]
    ImportedPvdi,
}

impl From<VocalSource> for VocalSourceDto {
    fn from(value: VocalSource) -> Self {
        match value {
            VocalSource::None => Self::None,
            VocalSource::DspFallback => Self::DspFallback,
            VocalSource::OnnxYamnet => Self::OnnxYamnet,
            VocalSource::OnnxSvd => Self::OnnxSvd,
            VocalSource::ImportedPvdi => Self::ImportedPvdi,
        }
    }
}

/// Canonical 7-variant structural phrase label shared across DB, planner, and WebGL2 overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum PhraseLabelDto {
    /// Opening mix-in or ambient intro section.
    Intro,
    /// Steady rhythmic groove / main body section.
    Groove,
    /// Vocal-forward verse section.
    Verse,
    /// Reduced-energy or beatless breakdown.
    Breakdown,
    /// Rising-tension buildup preceding a drop.
    Buildup,
    /// Peak-energy drop / chorus section.
    Drop,
    /// Closing mix-out or stripped-down outro section.
    Outro,
}

impl From<PhraseLabel> for PhraseLabelDto {
    fn from(value: PhraseLabel) -> Self {
        match value {
            PhraseLabel::Intro => Self::Intro,
            PhraseLabel::Groove => Self::Groove,
            PhraseLabel::Verse => Self::Verse,
            PhraseLabel::Breakdown => Self::Breakdown,
            PhraseLabel::Buildup => Self::Buildup,
            PhraseLabel::Drop => Self::Drop,
            PhraseLabel::Outro => Self::Outro,
        }
    }
}

/// Canonical 5-variant functional DJ set role classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Type)]
#[serde(rename_all = "snake_case")]
pub enum FunctionalRoleDto {
    /// Warm-up or set-opening track.
    Opener,
    /// Steady-groove rhythmic roller / DJ tool track.
    Roller,
    /// Transitional bridge track linking vibes, keys, or tempos.
    Bridge,
    /// High-impact peak-hour weapon.
    PeakWeapon,
    /// Energy-reset / tension-release breather track.
    Breather,
}

impl From<FunctionalRole> for FunctionalRoleDto {
    fn from(value: FunctionalRole) -> Self {
        match value {
            FunctionalRole::Opener => Self::Opener,
            FunctionalRole::Roller => Self::Roller,
            FunctionalRole::Bridge => Self::Bridge,
            FunctionalRole::PeakWeapon => Self::PeakWeapon,
            FunctionalRole::Breather => Self::Breather,
        }
    }
}

/// Contiguous 0-indexed musical phrase segment for waveform tint bands and seek strips.
///
/// Internal `start_bar` / `end_bar` are 0-indexed (UI layers display `start_bar + 1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct TrackPhraseDto {
    /// Zero-based contiguous phrase index.
    pub index: u16,
    /// Zero-based inclusive starting musical bar.
    pub start_bar: u32,
    /// Zero-based exclusive ending musical bar.
    pub end_bar: u32,
    /// Zero-based inclusive starting beat index.
    pub start_beat: u32,
    /// Zero-based exclusive ending beat index.
    pub end_beat: u32,
    /// Phrase start timestamp in milliseconds.
    pub start_ms: u32,
    /// Phrase end timestamp in milliseconds.
    pub end_ms: u32,
    /// Structural phrase label.
    pub label: PhraseLabelDto,
    /// Calibrated phrase energy (`1..=100`).
    pub energy: u8,
    /// Normalized phrase energy in `[0.0, 1.0]`.
    pub energy_norm: f32,
    /// Fraction of phrase frames with vocal presence (`0.0..=1.0`).
    pub vocal_ratio: f32,
    /// Coarse vocal classification for this phrase.
    pub vocal_class: VocalClassDto,
    /// Tonal-strength score (`0..=1000`).
    pub tonal_strength_x1000: u16,
    /// `true` when percussion-only / atonal (`tonal_strength_x1000 < 300`).
    pub is_atonal: bool,
    /// Whether this phrase is safe for mixing in.
    pub is_mix_in_ok: bool,
    /// Whether this phrase is safe for mixing out.
    pub is_mix_out_ok: bool,
}

impl From<TrackPhrase> for TrackPhraseDto {
    fn from(p: TrackPhrase) -> Self {
        Self {
            index: p.phrase_index,
            start_bar: p.start_bar,
            end_bar: p.end_bar,
            start_beat: p.start_beat,
            end_beat: p.end_beat,
            start_ms: p.start_ms,
            end_ms: p.end_ms,
            label: p.label.into(),
            energy: p.energy,
            energy_norm: (f32::from(p.energy) / 100.0).clamp(0.0, 1.0),
            vocal_ratio: (f32::from(p.vocal_ratio_x1000) / 1_000.0).clamp(0.0, 1.0),
            vocal_class: p.vocal_class.into(),
            tonal_strength_x1000: p.tonal_strength_x1000,
            is_atonal: p.tonal_strength_x1000 < ATONAL_TONAL_STRENGTH_THRESHOLD_X1000,
            is_mix_in_ok: p.is_mix_in_ok,
            is_mix_out_ok: p.is_mix_out_ok,
        }
    }
}

/// Run-length compressed vocal presence span derived from ANLZ `.2EX` `PVDI` (`1..=4`) so IPC
/// payloads stay compact (`< 4 KB` per track).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Type)]
pub struct VocalSpanDto {
    /// Span start timestamp in milliseconds.
    pub start_ms: u32,
    /// Span end timestamp in milliseconds.
    pub end_ms: u32,
    /// Peak `PVDI` intensity level within this span (`1..=4`).
    pub peak_level: u8,
    /// Coarse vocal classification for this span (`chops` or `lead`).
    pub vocal_class: VocalClassDto,
}

/// Complete Phase-1 MIR acoustic intelligence detail returned by `get_track_mir`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
#[allow(clippy::struct_excessive_bools)]
pub struct TrackMirDetailDto {
    /// SQLite row identifier (`tracks.id`).
    pub track_id: i64,
    /// `true` when `track_mir_features` exists for this track (`false` for un-analyzed tracks).
    pub has_mir: bool,
    /// MIR schema/algorithm version (`0` = offline ANLZ bootstrap, `>= 1` = audio-pass MIR).
    pub mir_version: u16,
    /// Calibrated overall energy (`1..=100`).
    pub energy_overall: u8,
    /// Calibrated peak energy (`1..=100`).
    pub energy_peak: u8,
    /// DJ-friendly rounded energy rating on the `1..=10` scale.
    pub energy_1_10: u8,
    /// Optional functional DJ set role classification.
    pub functional_role: Option<FunctionalRoleDto>,
    /// Optional primary subgenre label.
    pub subgenre_primary: Option<String>,
    /// Key-detection confidence scaled to `0..=1000` (`0` if unknown).
    pub key_confidence_x1000: u16,
    /// Track-level tonal strength (`0..=1000`).
    pub tonal_strength_x1000: u16,
    /// Phrase segmentation & downbeat confidence (`0..=1000`).
    pub phrase_confidence_x1000: u16,
    /// Whether the user has explicitly verified/anchored Bar 1.
    pub bar_one_verified: bool,
    /// `true` when `!bar_one_verified && phrase_confidence_x1000 < BAR_ONE_CHECK_CONFIDENCE_THRESHOLD`.
    pub needs_bar_one_check: bool,
    /// Fraction of track frames containing vocals (`0.0..=1.0`).
    pub vocal_ratio: f32,
    /// Coarse track-level vocal classification.
    pub vocal_class: VocalClassDto,
    /// Provenance of vocal classification.
    pub vocal_source: VocalSourceDto,
    /// Swing ratio scaled by 1,000 (`500` = straight, `580+` = swung).
    pub groove_swing_x1000: u16,
    /// Breakdown loudness drop in hundredths of dB (`>= 0`).
    pub breakdown_depth_db_x100: i32,
    /// Zero-based starting bar of the recommended mix-in window.
    pub intro_mix_start_bar: u32,
    /// Length in bars of the recommended mix-in window.
    pub intro_mix_bars: u16,
    /// Whether the intro mix-in window is percussion-only / atonal.
    pub intro_atonal: bool,
    /// Zero-based starting bar of the recommended mix-out window.
    pub outro_mix_start_bar: u32,
    /// Length in bars of the recommended mix-out window.
    pub outro_mix_bars: u16,
    /// Whether the outro mix-out window is percussion-only / atonal.
    pub outro_atonal: bool,
    /// Whether Stage-2 CLAP embeddings exist (always `false` in Phase 1).
    pub has_clap_embedding: bool,
    /// Contiguous 0-indexed segmented phrases.
    pub phrases: Vec<TrackPhraseDto>,
    /// Run-length compressed `PVDI` (`1..=4`) vocal spans (`< 4 KB` per track).
    pub vocal_spans: Vec<VocalSpanDto>,
}

impl TrackMirDetailDto {
    /// Returns a graceful empty placeholder for tracks not yet analyzed for MIR features.
    #[must_use]
    pub fn unanalyzed(track_id: i64) -> Self {
        Self {
            track_id,
            has_mir: false,
            mir_version: 0,
            energy_overall: 50,
            energy_peak: 50,
            energy_1_10: 5,
            functional_role: None,
            subgenre_primary: None,
            key_confidence_x1000: 0,
            tonal_strength_x1000: 500,
            phrase_confidence_x1000: 0,
            bar_one_verified: false,
            needs_bar_one_check: false,
            vocal_ratio: 0.0,
            vocal_class: VocalClassDto::Instrumental,
            vocal_source: VocalSourceDto::None,
            groove_swing_x1000: 500,
            breakdown_depth_db_x100: 0,
            intro_mix_start_bar: 0,
            intro_mix_bars: 0,
            intro_atonal: false,
            outro_mix_start_bar: 0,
            outro_mix_bars: 0,
            outro_atonal: false,
            has_clap_embedding: false,
            phrases: Vec::new(),
            vocal_spans: Vec::new(),
        }
    }

    /// Constructs a [`TrackMirDetailDto`] from persisted [`TrackMirFeatures`], [`TrackPhrase`]s,
    /// and run-length compressed `PVDI` spans.
    #[must_use]
    pub fn from_persisted(
        track_id: i64,
        mir: TrackMirFeatures,
        phrases: Vec<TrackPhrase>,
        vocal_spans: Vec<VocalSpanDto>,
    ) -> Self {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let energy_1_10 = energy_100_to_1_10(mir.energy_overall)
            .round()
            .clamp(1.0, 10.0) as u8;
        let needs_bar_one_check = !mir.bar_one_verified
            && mir.phrase_confidence_x1000 < BAR_ONE_CHECK_CONFIDENCE_THRESHOLD;

        Self {
            track_id,
            has_mir: true,
            mir_version: mir.mir_version,
            energy_overall: mir.energy_overall,
            energy_peak: mir.energy_peak,
            energy_1_10,
            functional_role: mir.functional_role.map(FunctionalRoleDto::from),
            subgenre_primary: mir.subgenre_primary,
            key_confidence_x1000: mir.key_confidence_x1000.unwrap_or(0),
            tonal_strength_x1000: mir.tonal_strength_x1000,
            phrase_confidence_x1000: mir.phrase_confidence_x1000,
            bar_one_verified: mir.bar_one_verified,
            needs_bar_one_check,
            vocal_ratio: (f32::from(mir.vocal_ratio_x1000) / 1_000.0).clamp(0.0, 1.0),
            vocal_class: mir.vocal_class.into(),
            vocal_source: mir.vocal_source.into(),
            groove_swing_x1000: mir.groove_swing_x1000,
            breakdown_depth_db_x100: mir.breakdown_depth_db_x100,
            intro_mix_start_bar: mir.intro_mix_start_bar,
            intro_mix_bars: mir.intro_mix_bars,
            intro_atonal: mir.intro_atonal,
            outro_mix_start_bar: mir.outro_mix_start_bar,
            outro_mix_bars: mir.outro_mix_bars,
            outro_atonal: mir.outro_atonal,
            has_clap_embedding: false,
            phrases: phrases.into_iter().map(TrackPhraseDto::from).collect(),
            vocal_spans,
        }
    }
}

/// Result returned by 1-click **"Set Bar 1"** (`set_track_bar_one`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Type)]
pub struct BarOneReanchorResultDto {
    /// Updated beatgrid with rotated downbeat numbering (`beat_num_offset` updated).
    pub beat_grid: BeatGridDto,
    /// Refreshed MIR detail with `bar_one_verified = true` and re-segmented phrases.
    pub mir: TrackMirDetailDto,
    /// Number of currently loaded decks hot-swapped live without audio re-decode (`0`, `1`, or `2`).
    pub synced_decks: u32,
    /// Whether local `.DAT`/`.EXT` ANLZ cache files were patched in place.
    pub anlz_patched: bool,
}
