//! Pluggable musical phrase segmentation ([`PhraseSegmenter`]), pure-Rust `<2 ms`
//! [`FourOnTheFloorSegmenter`] (multi-scale Foote checkerboard novelty + exact optimal-partition
//! DP + ANLZ `PSSI` mapping), and zero-redecode 1-click **"Set Bar 1"**
//! [`reanchor_track_bar_one`].

use std::time::Instant;

use opendj_core::{
    ATONAL_TONAL_STRENGTH_THRESHOLD_X1000, BeatEntry, BeatFeatureFrame, BeatGrid,
    MirPhraseSummaryPatch, PhraseEntry, PhraseLabel, PhraseMood, SongStructure, TrackPhrase,
    VocalClass, VocalPresence, unpack_beat_features,
};
use opendj_formats::anlz::{ParsedAnlzTriplet, WAVEFORM_DETAILED_FPS, unpack_pwv5};

use crate::stft::MelSpectrogram;
use crate::vocal::{PVDI_FRAME_RATE_HZ, rollup_vocal_levels};
use crate::{AnalyzerError, Result};

/// Canonical segmenter identifier recorded in `track_mir_features.segmenter_id`.
pub const FOUR_ON_THE_FLOOR_SEGMENTER_ID: &str = "four_on_the_floor_dp_v1";

/// Encodes relative loudness (`db - integrated_lufs`) from `[-36.0, +6.0] dB` into `0..=255`.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn encode_lufs_rel_u8(rel_db: f32) -> u8 {
    if !rel_db.is_finite() {
        return 0;
    }
    (((rel_db.clamp(-36.0, 6.0) + 36.0) / 42.0) * 255.0).round() as u8
}

/// Decodes `BeatFeatureFrame::lufs_rel_u8` (`0..=255`) back to relative dB in `[-36.0, +6.0]`.
#[must_use]
pub fn decode_lufs_rel_db(value: u8) -> f32 {
    -36.0 + (f32::from(value) / 255.0) * 42.0
}

/// Configuration for [`PhraseSegmenter`] implementations.
#[derive(Debug, Clone, PartialEq)]
pub struct PhraseSegmenterConfig {
    /// Minimum interior phrase length in musical bars (default `4`).
    pub min_phrase_bars: u32,
    /// Maximum phrase length in musical bars (default `64`).
    pub max_phrase_bars: u32,
    /// Preferred bar lengths and their DP reward priors `(bars, bonus)`.
    pub preferred_bar_lengths: Vec<(u32, f32)>,
    /// Hypermeter phrase alignment modulus in bars (`8` for House/Techno, `4` for Hip-Hop).
    pub hypermeter_modulus: u32,
    /// Pioneer ANLZ `PSSI` mood vocabulary hint (default [`PhraseMood::High`]).
    pub mood_hint: PhraseMood,
}

impl Default for PhraseSegmenterConfig {
    fn default() -> Self {
        Self {
            min_phrase_bars: 4,
            max_phrase_bars: 64,
            preferred_bar_lengths: vec![(8, 1.2), (16, 1.6), (32, 1.8), (4, 0.4), (24, 0.8)],
            hypermeter_modulus: 8,
            mood_hint: PhraseMood::High,
        }
    }
}

/// Input bundle passed to [`PhraseSegmenter::segment`].
#[derive(Debug, Clone, Copy)]
pub struct PhraseSegmentationInput<'a> {
    /// Track beatgrid (`entries.len()` beats).
    pub beat_grid: &'a BeatGrid,
    /// Compact 12-byte per-beat acoustic frames (`len == beat_grid.entries.len()`).
    pub beat_features: &'a [BeatFeatureFrame],
    /// Optional Pass-1 log-Mel spectrogram (`Some` during Pass 1; `None` on zero-redecode Set Bar 1).
    pub mel: Option<&'a MelSpectrogram>,
    /// Optional quantized `PVDI` curve (used for exact per-phrase vocal rollup when present).
    pub vocal_presence: Option<&'a VocalPresence>,
    /// Optional Pass-1 ~10 fps 12-bin chromagram `(frames, fps)` for high-resolution phrase chroma.
    pub chroma_10fps: Option<(&'a [[f32; 12]], f32)>,
    /// Integrated track loudness in LUFS (anchor for decoding `lufs_rel_u8`).
    pub integrated_lufs: f32,
    /// Optional explicit Bar-1 anchor beat index into `beat_grid.entries`.
    pub anchor_beat_idx: Option<usize>,
    /// Segmenter configuration.
    pub config: &'a PhraseSegmenterConfig,
}

/// Complete segmentation output including canonical 0-indexed [`TrackPhrase`]s, Pioneer ANLZ
/// [`SongStructure`] (`PSSI`), confidence score, and mix-window summary metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct PhraseSegmentationOutput {
    /// Identifier of the segmenter that produced this output.
    pub segmenter_id: &'static str,
    /// Contiguous 0-indexed musical phrases.
    pub phrases: Vec<TrackPhrase>,
    /// Hardware-ready ANLZ `.EXT` `PSSI` payload (`PhraseMood::High`).
    pub song_structure: SongStructure,
    /// Phrase boundary & hypermeter confidence score (`0..=1000`).
    pub phrase_confidence_x1000: u16,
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
    /// Loudness drop from peak drop to deepest breakdown in hundredths of dB (`>= 0`).
    pub breakdown_depth_db_x100: i32,
}

impl PhraseSegmentationOutput {
    /// Converts this segmentation output's summary fields into a [`MirPhraseSummaryPatch`].
    #[must_use]
    pub fn to_summary_patch(&self, bar_one_verified: bool) -> MirPhraseSummaryPatch {
        MirPhraseSummaryPatch {
            intro_mix_start_bar: self.intro_mix_start_bar,
            intro_mix_bars: self.intro_mix_bars,
            intro_atonal: self.intro_atonal,
            outro_mix_start_bar: self.outro_mix_start_bar,
            outro_mix_bars: self.outro_mix_bars,
            outro_atonal: self.outro_atonal,
            breakdown_depth_db_x100: self.breakdown_depth_db_x100,
            phrase_confidence_x1000: self.phrase_confidence_x1000,
            bar_one_verified,
            segmenter_id: self.segmenter_id.to_owned(),
        }
    }
}

/// Pluggable musical phrase segmentation contract.
///
/// Future neural segmenters (e.g., open-format / SongFormer-class ONNX) implement this trait and
/// emit identical `Vec<TrackPhrase>` + `SongStructure` payloads with zero schema changes.
pub trait PhraseSegmenter: Send + Sync {
    /// Stable identifier stored in `track_mir_features.segmenter_id`.
    fn id(&self) -> &'static str;

    /// Segments a track into contiguous 0-indexed phrases and ANLZ `PSSI` markers.
    ///
    /// # Errors
    /// Returns [`AnalyzerError`] if inputs are inconsistent or phrase validation fails.
    fn segment(&self, input: &PhraseSegmentationInput<'_>) -> Result<PhraseSegmentationOutput>;
}

/// Pure-Rust `<2 ms` beat-synchronized phrase segmenter combining multi-scale Foote checkerboard
/// novelty (`L = 4, 8` bars), explicit acoustic step terms, and `O(B * max_phrase_bars)` exact
/// optimal-partition dynamic programming.
#[derive(Debug, Clone, Copy, Default)]
pub struct FourOnTheFloorSegmenter;

const FEAT_DIM: usize = 10;

#[derive(Debug, Clone, Copy)]
struct BarAgg {
    start_beat: usize,
    end_beat: usize,
    raw: [f32; FEAT_DIM],
    lufs_rel_db: f32,
    tonal_x1000: f32,
}

impl PhraseSegmenter for FourOnTheFloorSegmenter {
    fn id(&self) -> &'static str {
        FOUR_ON_THE_FLOOR_SEGMENTER_ID
    }

    #[allow(clippy::too_many_lines)]
    fn segment(&self, input: &PhraseSegmentationInput<'_>) -> Result<PhraseSegmentationOutput> {
        let n_beats = input.beat_grid.entries.len().min(input.beat_features.len());
        if n_beats == 0 {
            return Ok(empty_segmentation(self.id(), input.config.mood_hint));
        }

        let anchor_beat = resolve_anchor_beat(input.beat_grid, n_beats, input.anchor_beat_idx);
        let b0 = anchor_beat % 4;
        let anchor_bar = anchor_beat / 4;

        let bars = aggregate_bars(&input.beat_features[..n_beats], b0, n_beats);
        if bars.is_empty() {
            return Ok(empty_segmentation(self.id(), input.config.mood_hint));
        }

        let n_bars = bars.len();
        let std_feats = standardize_bar_features(&bars);
        let novelty_z = compute_multiscale_novelty(&bars, &std_feats);
        let cuts = solve_optimal_partition_dp(&std_feats, &novelty_z, anchor_bar, input.config);
        let confidence = compute_phrase_confidence(&cuts, &novelty_z, anchor_bar, n_bars);

        let mut phrases = build_phrases_from_cuts(&cuts, &bars, input)?;
        label_and_flag_phrases(&mut phrases, &bars, &cuts, input.integrated_lufs);

        let (intro_mix_start_bar, intro_mix_bars, intro_atonal) = compute_intro_window(&phrases);
        let (outro_mix_start_bar, outro_mix_bars, outro_atonal) = compute_outro_window(&phrases);
        let breakdown_depth_db_x100 = compute_breakdown_depth(&phrases);

        let song_structure =
            build_pssi_from_phrases(&mut phrases, input.beat_grid, input.config.mood_hint);

        for phrase in &phrases {
            phrase.validate()?;
        }

        Ok(PhraseSegmentationOutput {
            segmenter_id: self.id(),
            phrases,
            song_structure,
            phrase_confidence_x1000: confidence,
            intro_mix_start_bar,
            intro_mix_bars,
            intro_atonal,
            outro_mix_start_bar,
            outro_mix_bars,
            outro_atonal,
            breakdown_depth_db_x100,
        })
    }
}

/// Output of 1-click **"Set Bar 1"** zero-redecode re-anchoring ([`reanchor_track_bar_one`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ReanchorResult {
    /// Updated beatgrid with rotated `beat_num` (`entries[anchor_beat_idx].beat_num == 1`) and
    /// `beat_num_offset == anchor_beat_idx`.
    pub beat_grid: BeatGrid,
    /// Freshly segmented phrases and `PSSI` song structure aligned to the new Bar 1.
    pub segmentation: PhraseSegmentationOutput,
    /// Summary patch ready for atomic SQLite persistence (`bar_one_verified = true`).
    pub updated_mir_fields: MirPhraseSummaryPatch,
}

/// Performs 1-click **"Set Bar 1"** re-anchoring in `<1 ms` with **zero audio file open or
/// decode**.
///
/// 1. Validates `anchor_beat_idx < grid.entries.len()`.
/// 2. Clones `grid`, sets `beat_num_offset = anchor_beat_idx`, and rotates every entry's
///    `beat_num` in `1..=4` so `entries[anchor_beat_idx].beat_num == 1` while preserving exact
///    timestamps and BPMs.
/// 3. Unpacks [`BeatFeatureFrame`]s from `beat_features_blob` (fast path), or synthesizes them
///    from `fallback_anlz` (`PWV5` Mid `300..3000 Hz` + `PWV7` + `PVDI`) for legacy tracks.
/// 4. Re-runs `segmenter.segment(...)` and returns the updated beatgrid, phrases, `PSSI`, and
///    [`MirPhraseSummaryPatch`] with `bar_one_verified = true`.
///
/// # Errors
/// Returns [`AnalyzerError::InvalidInput`] if `anchor_beat_idx` is out of range or neither
/// `beat_features_blob` nor `fallback_anlz` can supply beat features, or [`AnalyzerError::Core`]
/// on corrupt `beat_features_blob` or beatgrid validation failure.
pub fn reanchor_track_bar_one(
    grid: &BeatGrid,
    anchor_beat_idx: usize,
    beat_features_blob: Option<&[u8]>,
    fallback_anlz: Option<&ParsedAnlzTriplet>,
    integrated_lufs: f32,
    segmenter: &dyn PhraseSegmenter,
    config: &PhraseSegmenterConfig,
) -> Result<ReanchorResult> {
    let started = Instant::now();
    if grid.entries.is_empty() || anchor_beat_idx >= grid.entries.len() {
        return Err(AnalyzerError::InvalidInput(
            "anchor_beat_idx is out of range for beat_grid",
        ));
    }

    let beat_num_offset = u32::try_from(anchor_beat_idx)
        .map_err(|_| AnalyzerError::InvalidInput("anchor_beat_idx overflows u32"))?;

    let mut new_entries = Vec::with_capacity(grid.entries.len());
    let anchor_isize = isize::try_from(anchor_beat_idx)
        .map_err(|_| AnalyzerError::InvalidInput("anchor_beat_idx overflows isize"))?;
    for (idx, entry) in grid.entries.iter().enumerate() {
        let idx_isize = isize::try_from(idx)
            .map_err(|_| AnalyzerError::InvalidInput("beat index overflows isize"))?;
        let phase = (idx_isize - anchor_isize).rem_euclid(4);
        let beat_num = u16::try_from(phase + 1).unwrap_or(1);
        new_entries.push(BeatEntry {
            beat_num,
            bpm_x100: entry.bpm_x100,
            time_ms: entry.time_ms,
            time_us: entry.time_us,
        });
    }

    let new_grid = BeatGrid {
        mode: grid.mode,
        beat_adjust_offset: grid.beat_adjust_offset,
        beat_num_offset,
        entries: new_entries,
    };
    new_grid.validate()?;

    let frames = if let Some(blob) = beat_features_blob {
        let unpacked = unpack_beat_features(blob)?;
        if unpacked.is_empty() {
            return Err(AnalyzerError::InvalidInput(
                "beat_features_blob contains zero frames",
            ));
        }
        unpacked
    } else if let Some(anlz) = fallback_anlz {
        synthesize_beat_features_from_anlz(&new_grid, anlz)
    } else {
        return Err(AnalyzerError::InvalidInput(
            "reanchor requires either beat_features_blob or fallback_anlz",
        ));
    };

    let vocal_presence = fallback_anlz.and_then(|a| a.vocal_presence.as_ref());
    let seg_input = PhraseSegmentationInput {
        beat_grid: &new_grid,
        beat_features: &frames,
        mel: None,
        vocal_presence,
        chroma_10fps: None,
        integrated_lufs,
        anchor_beat_idx: Some(anchor_beat_idx),
        config,
    };
    let segmentation = segmenter.segment(&seg_input)?;
    let updated_mir_fields = segmentation.to_summary_patch(true);

    let elapsed_us = started.elapsed().as_micros();
    tracing::info!(
        elapsed_us = %elapsed_us,
        anchor_beat_idx,
        beat_num_offset,
        phrases = segmentation.phrases.len(),
        confidence = segmentation.phrase_confidence_x1000,
        "reanchored track Bar 1 without audio decode"
    );

    Ok(ReanchorResult {
        beat_grid: new_grid,
        segmentation,
        updated_mir_fields,
    })
}

/// Synthesizes approximate [`BeatFeatureFrame`]s directly from an existing [`ParsedAnlzTriplet`]
/// (`PWV5` Mid `300..3000 Hz`, `PWV7` Low/High, `PVDI`) for zero-audio-decode fallback when
/// `beat_features_blob` is absent on legacy tracks.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
pub fn synthesize_beat_features_from_anlz(
    grid: &BeatGrid,
    anlz: &ParsedAnlzTriplet,
) -> Vec<BeatFeatureFrame> {
    let n = grid.entries.len();
    if n == 0 {
        return Vec::new();
    }

    let pwv5 = &anlz.waveforms.pwv5;
    let pwv7 = &anlz.waveforms.pwv7;
    let pvdi = anlz.vocal_presence.as_ref();
    let wf_fps = f64::from(WAVEFORM_DETAILED_FPS);
    let pvdi_fps = pvdi.map_or(f64::from(PVDI_FRAME_RATE_HZ), |v| {
        f64::from(v.sample_rate_hz.max(1)) / f64::from(v.hop_samples.max(1))
    });

    let mut frames = Vec::with_capacity(n);
    let mut prev_energy = 0.0_f32;

    for i in 0..n {
        let t0_sec = (grid.entries[i].timestamp_us() as f64) / 1_000_000.0;
        let t1_sec = beat_end_sec(grid, i);

        // Pool PWV7 [Low, Mid, High] (0..=127) and PWV5 RGB (0..=7, Green = 300..3000 Hz Mid!).
        let mut sub_sum = 0.0_f32;
        let mut mid_sum = 0.0_f32;
        let mut high_sum = 0.0_f32;
        let mut height_sum = 0.0_f32;
        let mut sub_onset_peak = 0.0_f32;
        let mut wf_count = 0_usize;

        let wf_len = pwv7.len().max(pwv5.len());
        if wf_len > 0 {
            let c0 = ((t0_sec * wf_fps).floor() as usize).min(wf_len - 1);
            let c1 = ((t1_sec * wf_fps).ceil() as usize).max(c0 + 1).min(wf_len);
            let onset_end = (((t0_sec + 0.05) * wf_fps).ceil() as usize)
                .max(c0 + 1)
                .min(c1);

            for c in c0..c1 {
                let (low, mid, high, h) = if let (Some(&w7), Some(&w5)) = (pwv7.get(c), pwv5.get(c))
                {
                    let (_r, g, _b, h5) = unpack_pwv5(w5);
                    let l_norm = f32::from(w7[0]) / 127.0;
                    let m_norm = (f32::from(g) / 7.0).max(f32::from(w7[1]) / 127.0);
                    let hi_norm = f32::from(w7[2]) / 127.0;
                    (l_norm, m_norm, hi_norm, f32::from(h5) / 31.0)
                } else if let Some(&w7) = pwv7.get(c) {
                    let l = f32::from(w7[0]) / 127.0;
                    let m = f32::from(w7[1]) / 127.0;
                    let hi = f32::from(w7[2]) / 127.0;
                    (l, m, hi, l.max(m).max(hi))
                } else if let Some(&w5) = pwv5.get(c) {
                    let (r, g, b, h5) = unpack_pwv5(w5);
                    (
                        f32::from(r) / 7.0,
                        f32::from(g) / 7.0,
                        f32::from(b) / 7.0,
                        f32::from(h5) / 31.0,
                    )
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };

                sub_sum += low;
                mid_sum += mid;
                high_sum += high;
                height_sum += h;
                if c < onset_end {
                    sub_onset_peak = sub_onset_peak.max(low);
                }
                wf_count += 1;
            }
        }

        let inv = if wf_count > 0 {
            1.0 / (wf_count as f32)
        } else {
            0.0
        };
        let sub = (sub_sum * inv).clamp(0.0, 1.0);
        let mid = (mid_sum * inv).clamp(0.0, 1.0);
        let high = (high_sum * inv).clamp(0.0, 1.0);
        let height = (height_sum * inv).clamp(0.0, 1.0);
        let energy = (sub + mid + high) / 3.0;
        let flux = (energy - prev_energy).max(0.0).clamp(0.0, 1.0);
        prev_energy = energy;

        let vocal_prob = pvdi.map_or(0_u8, |v| {
            if v.levels.is_empty() {
                return 0;
            }
            let p0 = ((t0_sec * pvdi_fps).floor() as usize).min(v.levels.len() - 1);
            let p1 = ((t1_sec * pvdi_fps).ceil() as usize)
                .max(p0 + 1)
                .min(v.levels.len());
            let mean_lvl: f32 = v.levels[p0..p1].iter().map(|&l| f32::from(l)).sum::<f32>()
                / ((p1 - p0).max(1) as f32);
            ((mean_lvl / 4.0).clamp(0.0, 1.0) * 255.0).round() as u8
        });

        let lufs_rel_db = if height > 1e-4 {
            (20.0 * height.log10()).clamp(-36.0, 6.0)
        } else {
            -36.0
        };
        let centroid_norm = if sub + mid + high > 1e-4 {
            ((0.10 * sub + 0.45 * mid + 0.90 * high) / (sub + mid + high)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        frames.push(BeatFeatureFrame {
            sub_bass: (sub * 255.0).round() as u8,
            upper_bass: ((sub * 0.85) * 255.0).round() as u8,
            mid_vocal: (mid * 255.0).round() as u8,
            high_perc: (high * 255.0).round() as u8,
            lufs_rel_u8: encode_lufs_rel_u8(lufs_rel_db),
            kick_strength: (sub_onset_peak.clamp(0.0, 1.0) * 255.0).round() as u8,
            vocal_prob,
            tonal_strength: 128,
            spectral_flux: (flux * 255.0).round() as u8,
            centroid_norm: (centroid_norm * 255.0).round() as u8,
            dom_pitch_class: 255,
            chroma_conc: 0,
        });
    }

    frames
}

fn empty_segmentation(segmenter_id: &'static str, mood: PhraseMood) -> PhraseSegmentationOutput {
    PhraseSegmentationOutput {
        segmenter_id,
        phrases: Vec::new(),
        song_structure: SongStructure {
            mood,
            end_beat: 0,
            bank: 0x0100,
            phrases: Vec::new(),
        },
        phrase_confidence_x1000: 0,
        intro_mix_start_bar: 0,
        intro_mix_bars: 0,
        intro_atonal: false,
        outro_mix_start_bar: 0,
        outro_mix_bars: 0,
        outro_atonal: false,
        breakdown_depth_db_x100: 0,
    }
}

fn resolve_anchor_beat(grid: &BeatGrid, n_beats: usize, explicit_anchor: Option<usize>) -> usize {
    if let Some(idx) = explicit_anchor {
        return idx.min(n_beats.saturating_sub(1));
    }
    let offset = grid.beat_num_offset as usize;
    if offset > 0 && offset < n_beats {
        return offset;
    }
    grid.entries[..n_beats]
        .iter()
        .position(|e| e.beat_num == 1)
        .unwrap_or(0)
}

#[allow(clippy::cast_precision_loss)]
fn aggregate_bars(frames: &[BeatFeatureFrame], b0: usize, n_beats: usize) -> Vec<BarAgg> {
    if b0 >= n_beats {
        return Vec::new();
    }
    let remaining = n_beats - b0;
    let n_bars = remaining.div_ceil(4);
    let mut bars = Vec::with_capacity(n_bars);

    for k in 0..n_bars {
        let start_beat = b0 + k * 4;
        let end_beat = (start_beat + 4).min(n_beats);
        let count = (end_beat - start_beat).max(1) as f32;
        let inv = 1.0 / (count * 255.0);

        let mut acc = [0.0_f32; FEAT_DIM];
        let mut lufs_sum = 0.0_f32;
        for f in &frames[start_beat..end_beat] {
            acc[0] += f32::from(f.sub_bass);
            acc[1] += f32::from(f.upper_bass);
            acc[2] += f32::from(f.mid_vocal);
            acc[3] += f32::from(f.high_perc);
            acc[4] += f32::from(f.lufs_rel_u8);
            acc[5] += f32::from(f.kick_strength);
            acc[6] += f32::from(f.vocal_prob);
            acc[7] += f32::from(f.tonal_strength);
            acc[8] += f32::from(f.spectral_flux);
            acc[9] += f32::from(f.centroid_norm);
            lufs_sum += decode_lufs_rel_db(f.lufs_rel_u8);
        }
        for v in &mut acc {
            *v *= inv;
        }

        bars.push(BarAgg {
            start_beat,
            end_beat,
            raw: acc,
            lufs_rel_db: lufs_sum / count,
            tonal_x1000: acc[7] * 1_000.0,
        });
    }
    bars
}

#[allow(clippy::cast_precision_loss)]
fn standardize_bar_features(bars: &[BarAgg]) -> Vec<[f32; FEAT_DIM]> {
    let n = bars.len();
    if n == 0 {
        return Vec::new();
    }
    let inv_n = 1.0 / (n as f32);
    let mut mean = [0.0_f32; FEAT_DIM];
    for bar in bars {
        for d in 0..FEAT_DIM {
            mean[d] += bar.raw[d];
        }
    }
    for m in &mut mean {
        *m *= inv_n;
    }

    let mut var = [0.0_f32; FEAT_DIM];
    for bar in bars {
        for d in 0..FEAT_DIM {
            let diff = bar.raw[d] - mean[d];
            var[d] += diff * diff;
        }
    }
    let mut inv_std = [0.0_f32; FEAT_DIM];
    for d in 0..FEAT_DIM {
        let std = (var[d] * inv_n).sqrt();
        // Floor std so constant channels don't amplify numerical noise.
        inv_std[d] = 1.0 / std.max(0.05);
    }

    bars.iter()
        .map(|bar| {
            let mut z = [0.0_f32; FEAT_DIM];
            for d in 0..FEAT_DIM {
                z[d] = ((bar.raw[d] - mean[d]) * inv_std[d]).clamp(-4.0, 4.0);
            }
            z
        })
        .collect()
}

/// Computes banded multi-scale Foote checkerboard novelty (`L = 4, 8`) + explicit physical step
/// term, z-normalized across `1..n_bars` (`novelty_z.len() == n_bars + 1`).
///
/// Exploits the exact algebraic separability of the Gaussian checkerboard kernel
/// `sum_{i,j} (s_i g_i)(s_j g_j)(u_i · u_j) == || v_after - v_before ||^2`, reducing complexity
/// from `O(B * L^2 * D)` to `O(B * L * D)` with zero per-bar `exp()` calls!
#[allow(clippy::cast_precision_loss)]
fn compute_multiscale_novelty(bars: &[BarAgg], std_feats: &[[f32; FEAT_DIM]]) -> Vec<f32> {
    let n = bars.len();
    let mut nov = vec![0.0_f32; n + 1];
    if n < 2 {
        return nov;
    }

    // Pre-normalize bar vectors to unit L2 norm once so dot products equal cosine similarity.
    let unit_vecs: Vec<[f32; FEAT_DIM]> = std_feats
        .iter()
        .map(|v| {
            let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
            let inv = 1.0 / norm;
            let mut u = [0.0_f32; FEAT_DIM];
            for d in 0..FEAT_DIM {
                u[d] = v[d] * inv;
            }
            u
        })
        .collect();

    // Precompute exact 1D Gaussian half-kernel weights for L = 4 and L = 8.
    let w4 = precompute_gaussian_half_kernel::<4>();
    let w8 = precompute_gaussian_half_kernel::<8>();

    let mut raw_nov = vec![0.0_f32; n + 1];
    for b in 1..n {
        let n4 = foote_separable_at(b, &unit_vecs, &w4);
        let n8 = foote_separable_at(b, &unit_vecs, &w8);

        // Immediate 1-bar physical step sharpens boundary localization to ±0 bars.
        let prev = &bars[b - 1].raw;
        let cur = &bars[b].raw;
        let step_1 = 0.35 * (cur[0] - prev[0]).abs()
            + 0.30 * (cur[4] - prev[4]).abs()
            + 0.25 * (cur[5] - prev[5]).abs()
            + 0.20 * (cur[6] - prev[6]).abs()
            + 0.15 * (cur[2] - prev[2]).abs()
            + 0.15 * (cur[3] - prev[3]).abs()
            + 0.15 * (cur[9] - prev[9]).abs();

        raw_nov[b] = 0.40 * n4 + 0.45 * n8 + 1.40 * step_1;
    }

    let interior = &raw_nov[1..n];
    let mean = interior.iter().sum::<f32>() / (interior.len() as f32);
    let var = interior
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / (interior.len() as f32);
    let std = var.sqrt().max(1e-4);

    for b in 1..n {
        nov[b] = ((raw_nov[b] - mean) / std).clamp(-3.0, 6.0);
    }
    nov
}

#[allow(clippy::cast_precision_loss)]
fn precompute_gaussian_half_kernel<const L: usize>() -> [f32; L] {
    let sigma = (L as f32) * 0.55;
    let inv_two_sig2 = 1.0 / (2.0 * sigma * sigma);
    let mut weights = [0.0_f32; L];
    for (k, slot) in weights.iter_mut().enumerate() {
        let dist = (k as f32) + 0.5;
        *slot = (-(dist * dist) * inv_two_sig2).exp();
    }
    weights
}

#[inline]
fn foote_separable_at(b: usize, unit_vecs: &[[f32; FEAT_DIM]], half_weights: &[f32]) -> f32 {
    let n = unit_vecs.len();
    let half_l = half_weights.len();
    let left_count = b.min(half_l);
    let right_count = (n - b).min(half_l);
    if left_count == 0 || right_count == 0 {
        return 0.0;
    }

    let mut diff = [0.0_f32; FEAT_DIM];
    let mut w_sum = 0.0_f32;

    for (k, &w) in half_weights[..left_count].iter().enumerate() {
        let u = &unit_vecs[b - 1 - k];
        for d in 0..FEAT_DIM {
            diff[d] -= w * u[d];
        }
        w_sum += w;
    }
    for (k, &w) in half_weights[..right_count].iter().enumerate() {
        let u = &unit_vecs[b + k];
        for d in 0..FEAT_DIM {
            diff[d] = w.mul_add(u[d], diff[d]);
        }
        w_sum += w;
    }

    let denom = w_sum * w_sum;
    if denom <= 1e-6 {
        return 0.0;
    }
    let norm_sq: f32 = diff.iter().map(|&x| x * x).sum();
    (norm_sq / denom).max(0.0)
}

/// Exact `O(B * max_phrase_bars)` optimal-partition DP maximizing boundary novelty, preferred
/// phrase lengths, hypermeter alignment, and hard Bar-1 anchor alignment while minimizing
/// intra-segment feature SSE via O(1) prefix sums.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn solve_optimal_partition_dp(
    std_feats: &[[f32; FEAT_DIM]],
    novelty_z: &[f32],
    anchor_bar: usize,
    config: &PhraseSegmenterConfig,
) -> Vec<usize> {
    let n = std_feats.len();
    let min_len = (config.min_phrase_bars as usize).max(1);
    let max_len = (config.max_phrase_bars as usize).max(min_len);
    let modulus = (config.hypermeter_modulus as usize).max(1);

    if n <= min_len {
        return vec![0, n];
    }

    // Prefix sums P1 and P2 for O(1) intra-segment SSE over any [p..b).
    let mut p1 = vec![[0.0_f64; FEAT_DIM]; n + 1];
    let mut p2 = vec![0.0_f64; n + 1];
    for i in 0..n {
        let mut sq_sum = p2[i];
        for d in 0..FEAT_DIM {
            let v = f64::from(std_feats[i][d]);
            p1[i + 1][d] = p1[i][d] + v;
            sq_sum += v * v;
        }
        p2[i + 1] = sq_sum;
    }

    let segment_sse = |p: usize, b: usize| -> f32 {
        let len = (b - p) as f64;
        if len <= 1.0 {
            return 0.0;
        }
        let mut mean_sq_sum = 0.0_f64;
        for d in 0..FEAT_DIM {
            let s = p1[b][d] - p1[p][d];
            mean_sq_sum += (s * s) / len;
        }
        let sse = (p2[b] - p2[p] - mean_sq_sum).max(0.0);
        #[allow(clippy::cast_possible_truncation)]
        {
            (sse / (FEAT_DIM as f64)) as f32
        }
    };

    let length_prior = |len: usize| -> f32 {
        let len_u32 = u32::try_from(len).unwrap_or(u32::MAX);
        for &(pref_len, bonus) in &config.preferred_bar_lengths {
            if pref_len == len_u32 {
                return bonus;
            }
        }
        if len.is_multiple_of(4) { 0.15 } else { -1.5 }
    };

    let hypermeter_bonus = |cut: usize| -> f32 {
        if cut == 0 || cut == n {
            return 0.0;
        }
        let dist = cut.abs_diff(anchor_bar);
        let mut bonus = if dist.is_multiple_of(modulus) {
            0.65
        } else if dist.is_multiple_of(4) {
            0.30
        } else {
            -0.55
        };
        if anchor_bar > 0 && cut == anchor_bar {
            bonus += 5.0;
        }
        bonus
    };

    let w_nov = 1.6_f32;
    let w_sse = 0.45_f32;
    let seg_penalty = 2.4_f32;

    let mut dp = vec![f32::NEG_INFINITY; n + 1];
    let mut back = vec![0_usize; n + 1];
    dp[0] = 0.0;

    for b in 1..=n {
        let p_lo = b.saturating_sub(max_len);
        let allow_short_anchor = anchor_bar > 0 && b == anchor_bar && anchor_bar < min_len;
        let allow_short_tail = b == n;
        let p_hi = if allow_short_anchor || allow_short_tail {
            b - 1
        } else if b >= min_len {
            b - min_len
        } else {
            continue;
        };

        let mut best_score = f32::NEG_INFINITY;
        let mut best_p = p_lo;

        for p in p_lo..=p_hi {
            if !dp[p].is_finite() {
                continue;
            }
            let seg_len = b - p;
            if seg_len < min_len {
                let is_anchor_pickup = p == 0 && b == anchor_bar;
                let is_final_tail = b == n && n - p < min_len;
                if !is_anchor_pickup && !is_final_tail {
                    continue;
                }
            }

            let sse = segment_sse(p, b);
            let cut_nov = if p > 0 { novelty_z[p] } else { 0.0 };
            let end_nov = if b < n { 0.35 * novelty_z[b] } else { 0.0 };
            let score = dp[p] + w_nov * (cut_nov + end_nov) - w_sse * sse
                + length_prior(seg_len)
                + hypermeter_bonus(p)
                - seg_penalty;

            if score > best_score {
                best_score = score;
                best_p = p;
            }
        }

        if best_score.is_finite() {
            dp[b] = best_score;
            back[b] = best_p;
        }
    }

    if !dp[n].is_finite() {
        return vec![0, n];
    }

    let mut cuts = Vec::new();
    let mut cur = n;
    while cur > 0 {
        cuts.push(cur);
        let prev = back[cur];
        if prev >= cur {
            break;
        }
        cur = prev;
    }
    cuts.push(0);
    cuts.reverse();
    cuts
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn compute_phrase_confidence(
    cuts: &[usize],
    novelty_z: &[f32],
    anchor_bar: usize,
    n_bars: usize,
) -> u16 {
    if cuts.len() <= 2 {
        return if n_bars >= 8 { 450 } else { 500 };
    }
    let interior = &cuts[1..cuts.len() - 1];
    let mut nov_sum = 0.0_f32;
    let mut aligned_4 = 0_usize;
    let mut aligned_8 = 0_usize;

    for &c in interior {
        let z = novelty_z.get(c).copied().unwrap_or(0.0);
        nov_sum += ((z + 0.5) / 2.5).clamp(0.0, 1.0);
        let dist = c.abs_diff(anchor_bar);
        if dist.is_multiple_of(4) {
            aligned_4 += 1;
        }
        if dist.is_multiple_of(8) {
            aligned_8 += 1;
        }
    }

    let count = interior.len() as f32;
    let nov_score = (nov_sum / count).clamp(0.0, 1.0);
    let align4_frac = (aligned_4 as f32) / count;
    let align8_frac = (aligned_8 as f32) / count;
    let combined = 0.50 * nov_score + 0.35 * align4_frac + 0.15 * align8_frac;
    (combined.clamp(0.0, 1.0) * 1_000.0).round() as u16
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn build_phrases_from_cuts(
    cuts: &[usize],
    bars: &[BarAgg],
    input: &PhraseSegmentationInput<'_>,
) -> Result<Vec<TrackPhrase>> {
    let mut phrases = Vec::with_capacity(cuts.len().saturating_sub(1));
    let pvdi = input.vocal_presence;
    let pvdi_fps = pvdi.map_or(PVDI_FRAME_RATE_HZ, |v| {
        f32::from(v.sample_rate_hz.max(1)) / f32::from(v.hop_samples.max(1))
    });

    for (idx, win) in cuts.windows(2).enumerate() {
        let start_bar = win[0];
        let end_bar = win[1];
        if end_bar <= start_bar || end_bar > bars.len() {
            continue;
        }

        let start_beat = bars[start_bar].start_beat;
        let end_beat = bars[end_bar - 1].end_beat;
        let start_ms = input.beat_grid.entries[start_beat].time_ms;
        let raw_end_ms = (beat_end_sec(input.beat_grid, end_beat - 1) * 1_000.0).round() as u32;
        let end_ms = raw_end_ms.max(start_ms.saturating_add(1));

        let seg_bars = &bars[start_bar..end_bar];
        let count = seg_bars.len() as f32;

        let mean_sub: f32 = seg_bars.iter().map(|b| b.raw[0]).sum::<f32>() / count;
        let mean_ubass: f32 = seg_bars.iter().map(|b| b.raw[1]).sum::<f32>() / count;
        let mean_mid: f32 = seg_bars.iter().map(|b| b.raw[2]).sum::<f32>() / count;
        let mean_high: f32 = seg_bars.iter().map(|b| b.raw[3]).sum::<f32>() / count;
        let mean_kick: f32 = seg_bars.iter().map(|b| b.raw[5]).sum::<f32>() / count;
        let mean_flux: f32 = seg_bars.iter().map(|b| b.raw[8]).sum::<f32>() / count;
        let mean_lufs_rel: f32 = seg_bars.iter().map(|b| b.lufs_rel_db).sum::<f32>() / count;
        let mean_tonal: f32 = seg_bars.iter().map(|b| b.tonal_x1000).sum::<f32>() / count;

        let lufs_abs = input.integrated_lufs + mean_lufs_rel;
        let lufs_x100 = (f64::from(lufs_abs) * 100.0)
            .round()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;

        let lufs_norm = ((lufs_abs + 20.0) / 15.0).clamp(0.0, 1.0);
        let energy_f = 0.40 * lufs_norm + 0.25 * mean_kick + 0.20 * mean_flux + 0.15 * mean_high;
        let energy = (1.0 + 99.0 * energy_f.clamp(0.0, 1.0)).round() as u8;

        let bass_energy =
            (((0.6 * mean_sub + 0.4 * mean_ubass).clamp(0.0, 1.0)) * 100.0).round() as u8;
        let mid_energy = (mean_mid.clamp(0.0, 1.0) * 100.0).round() as u8;
        let high_energy = (mean_high.clamp(0.0, 1.0) * 100.0).round() as u8;
        let kick_presence = (mean_kick.clamp(0.0, 1.0) * 100.0).round() as u8;
        let tonal_strength_x1000 = mean_tonal.round().clamp(0.0, 1_000.0) as u16;

        let (vocal_ratio_x1000, vocal_class) = compute_phrase_vocals(
            pvdi,
            pvdi_fps,
            start_ms,
            end_ms,
            &input.beat_features[start_beat..end_beat],
        );

        let chroma = compute_phrase_chroma(
            input.chroma_10fps,
            start_ms,
            end_ms,
            &input.beat_features[start_beat..end_beat],
        );

        let phrase_index = u16::try_from(idx)
            .map_err(|_| AnalyzerError::InvalidInput("phrase_index overflows u16"))?;

        phrases.push(TrackPhrase {
            phrase_index,
            start_bar: u32::try_from(start_bar).unwrap_or(u32::MAX),
            end_bar: u32::try_from(end_bar).unwrap_or(u32::MAX),
            start_beat: u32::try_from(start_beat).unwrap_or(u32::MAX),
            end_beat: u32::try_from(end_beat).unwrap_or(u32::MAX),
            start_ms,
            end_ms,
            label: PhraseLabel::Groove,
            pssi_kind: 2,
            energy: energy.clamp(1, 100),
            lufs_x100,
            bass_energy,
            mid_energy,
            high_energy,
            kick_presence,
            vocal_ratio_x1000,
            vocal_class,
            tonal_strength_x1000,
            chroma,
            is_mix_in_ok: false,
            is_mix_out_ok: false,
        });
    }

    Ok(phrases)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn compute_phrase_vocals(
    pvdi: Option<&VocalPresence>,
    pvdi_fps: f32,
    start_ms: u32,
    end_ms: u32,
    beat_slice: &[BeatFeatureFrame],
) -> (u16, VocalClass) {
    if let Some(vp) = pvdi
        && !vp.levels.is_empty()
    {
        let f0 = ((f64::from(start_ms) / 1_000.0) * f64::from(pvdi_fps)).floor() as usize;
        let f1 = ((f64::from(end_ms) / 1_000.0) * f64::from(pvdi_fps)).ceil() as usize;
        let lo = f0.min(vp.levels.len().saturating_sub(1));
        let hi = f1.max(lo + 1).min(vp.levels.len());
        return rollup_vocal_levels(&vp.levels[lo..hi], pvdi_fps);
    }

    if beat_slice.is_empty() {
        return (0, VocalClass::Instrumental);
    }
    // Derive conservative vocal class directly from BeatFeatureFrame::vocal_prob (0..=255).
    let mut ge2_beats = 0_usize;
    let mut max_run3_beats = 0_usize;
    let mut cur_run3 = 0_usize;
    let mut max_run2_beats = 0_usize;
    let mut cur_run2 = 0_usize;
    for f in beat_slice {
        if f.vocal_prob >= 90 {
            ge2_beats += 1;
            cur_run2 += 1;
            max_run2_beats = max_run2_beats.max(cur_run2);
        } else {
            cur_run2 = 0;
        }
        if f.vocal_prob >= 140 {
            cur_run3 += 1;
            max_run3_beats = max_run3_beats.max(cur_run3);
        } else {
            cur_run3 = 0;
        }
    }
    let ratio = (((ge2_beats as f64) * 1_000.0) / (beat_slice.len() as f64))
        .round()
        .clamp(0.0, 1_000.0) as u16;
    let class = if ratio >= 350 || max_run3_beats >= 4 {
        VocalClass::Lead
    } else if ratio >= 80 || max_run2_beats >= 1 {
        VocalClass::Chops
    } else {
        VocalClass::Instrumental
    };
    (ratio, class)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn compute_phrase_chroma(
    chroma_10fps: Option<(&[[f32; 12]], f32)>,
    start_ms: u32,
    end_ms: u32,
    beat_slice: &[BeatFeatureFrame],
) -> Option<[f32; 12]> {
    let mut acc = [0.0_f64; 12];
    if let Some((series, fps)) = chroma_10fps
        && !series.is_empty()
        && fps > 0.0
    {
        let i0 = ((f64::from(start_ms) / 1_000.0) * f64::from(fps)).floor() as usize;
        let i1 = ((f64::from(end_ms) / 1_000.0) * f64::from(fps)).ceil() as usize;
        let lo = i0.min(series.len().saturating_sub(1));
        let hi = i1.max(lo + 1).min(series.len());
        for frame in &series[lo..hi] {
            for (dst, &v) in acc.iter_mut().zip(frame) {
                *dst += f64::from(v.max(0.0));
            }
        }
    } else {
        for f in beat_slice {
            if f.dom_pitch_class < 12 {
                let w = (f64::from(f.chroma_conc) / 255.0).max(0.1);
                acc[usize::from(f.dom_pitch_class)] += w;
            }
        }
    }

    let sum: f64 = acc.iter().sum();
    if sum <= 1e-9 {
        return None;
    }
    let mut out = [0.0_f32; 12];
    for (dst, &v) in out.iter_mut().zip(&acc) {
        *dst = (v / sum) as f32;
    }
    Some(out)
}

struct SegStats {
    sub: f32,
    kick: f32,
    mid: f32,
    lufs_vs_p90: f32,
    slope: f32,
    bars_len: usize,
    is_drop_like: bool,
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn label_and_flag_phrases(
    phrases: &mut [TrackPhrase],
    bars: &[BarAgg],
    cuts: &[usize],
    integrated_lufs: f32,
) {
    if phrases.is_empty() {
        return;
    }
    if phrases.len() == 1 {
        phrases[0].label = PhraseLabel::Groove;
        phrases[0].is_mix_in_ok = phrases[0].vocal_class != VocalClass::Lead
            && (phrases[0].end_bar - phrases[0].start_bar) >= 4;
        phrases[0].is_mix_out_ok = phrases[0].is_mix_in_ok;
        return;
    }

    // Track-level active percentiles across bars.
    let mut sub_vals: Vec<f32> = bars.iter().map(|b| b.raw[0]).collect();
    let mut kick_vals: Vec<f32> = bars.iter().map(|b| b.raw[5]).collect();
    let mut lufs_vals: Vec<f32> = bars
        .iter()
        .map(|b| integrated_lufs + b.lufs_rel_db)
        .collect();
    let mut mid_vals: Vec<f32> = bars.iter().map(|b| b.raw[2]).collect();

    let sub_p90 = percentile_f32(&mut sub_vals, 0.90).max(1e-4);
    let kick_p75 = percentile_f32(&mut kick_vals, 0.75).max(1e-4);
    let lufs_p90 = percentile_f32(&mut lufs_vals, 0.90);
    let mid_p90 = percentile_f32(&mut mid_vals, 0.90).max(1e-4);

    // Precompute per-phrase mean bar metrics & rising slope for Buildup detection.
    let stats: Vec<SegStats> = phrases
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let p = cuts[i];
            let b = cuts[i + 1];
            let slice = &bars[p..b];
            let len = slice.len().max(1);
            let inv = 1.0 / (len as f32);
            let sub = slice.iter().map(|x| x.raw[0]).sum::<f32>() * inv;
            let kick = slice.iter().map(|x| x.raw[5]).sum::<f32>() * inv;
            let mid = slice.iter().map(|x| x.raw[2]).sum::<f32>() * inv;
            let lufs_abs = integrated_lufs + slice.iter().map(|x| x.lufs_rel_db).sum::<f32>() * inv;
            let lufs_vs_p90 = lufs_abs - lufs_p90;

            let mid_pt = len / 2;
            let slope = if mid_pt > 0 && len > mid_pt {
                let first_half: f32 = slice[..mid_pt]
                    .iter()
                    .map(|x| x.raw[9] + x.raw[8] + x.raw[4])
                    .sum::<f32>()
                    / (mid_pt as f32);
                let second_half: f32 = slice[mid_pt..]
                    .iter()
                    .map(|x| x.raw[9] + x.raw[8] + x.raw[4])
                    .sum::<f32>()
                    / ((len - mid_pt) as f32);
                second_half - first_half
            } else {
                0.0
            };

            let is_drop_like =
                sub >= 0.65 * sub_p90 && kick >= 0.55 * kick_p75 && lufs_vs_p90 >= -2.5;

            SegStats {
                sub,
                kick,
                mid,
                lufs_vs_p90,
                slope,
                bars_len: len,
                is_drop_like,
            }
        })
        .collect();

    let first_drop = stats.iter().position(|s| s.is_drop_like);
    let last_drop = stats.iter().rposition(|s| s.is_drop_like);

    // Pass 1: assign primary labels.
    for (i, phrase) in phrases.iter_mut().enumerate() {
        let s = &stats[i];
        if first_drop.is_some_and(|fd| i < fd) {
            phrase.label = PhraseLabel::Intro;
        } else if last_drop.is_some_and(|ld| i > ld)
            && (s.lufs_vs_p90 < -2.0 || s.sub < 0.65 * sub_p90 || s.mid < 0.60 * mid_p90)
        {
            phrase.label = PhraseLabel::Outro;
        } else if s.is_drop_like {
            phrase.label = PhraseLabel::Drop;
        } else if s.sub < 0.45 * sub_p90 && s.lufs_vs_p90 <= -3.5 && s.kick < 0.50 * kick_p75 {
            phrase.label = PhraseLabel::Breakdown;
        } else if phrase.vocal_ratio_x1000 >= 350 {
            phrase.label = PhraseLabel::Verse;
        } else {
            phrase.label = PhraseLabel::Groove;
        }
    }

    // Pass 2: refine Buildup immediately preceding a Drop (4..=16 bars with positive slope or
    // rising energy out of a preceding Breakdown).
    for i in 0..phrases.len().saturating_sub(1) {
        if phrases[i + 1].label != PhraseLabel::Drop {
            continue;
        }
        if matches!(phrases[i].label, PhraseLabel::Intro | PhraseLabel::Drop) {
            continue;
        }
        let s = &stats[i];
        let follows_breakdown = i > 0 && phrases[i - 1].label == PhraseLabel::Breakdown;
        let rising_over_prev =
            follows_breakdown && (s.lufs_vs_p90 > stats[i - 1].lufs_vs_p90 + 0.5 || s.slope > 0.01);
        if (4..=16).contains(&s.bars_len) && (s.slope > 0.04 || rising_over_prev) {
            phrases[i].label = PhraseLabel::Buildup;
        }
    }

    // Pass 3: mark contiguous leading mix-in and trailing mix-out eligibility.
    for phrase in phrases.iter_mut() {
        let len_bars = phrase.end_bar - phrase.start_bar;
        let ok = matches!(phrase.label, PhraseLabel::Intro | PhraseLabel::Groove)
            && phrase.vocal_class != VocalClass::Lead
            && len_bars >= 4;
        if ok {
            phrase.is_mix_in_ok = true;
        } else {
            break;
        }
    }

    for phrase in phrases.iter_mut().rev() {
        let len_bars = phrase.end_bar - phrase.start_bar;
        let ok = matches!(phrase.label, PhraseLabel::Outro | PhraseLabel::Groove)
            && phrase.vocal_class != VocalClass::Lead
            && len_bars >= 4;
        if ok {
            phrase.is_mix_out_ok = true;
        } else {
            break;
        }
    }
}

fn compute_intro_window(phrases: &[TrackPhrase]) -> (u32, u16, bool) {
    let mut start_bar = 0_u32;
    let mut total_bars = 0_u32;
    let mut weighted_tonal = 0_u64;
    let mut found = false;

    for p in phrases {
        if !p.is_mix_in_ok {
            break;
        }
        if !found {
            start_bar = p.start_bar;
            found = true;
        }
        let len = p.end_bar - p.start_bar;
        total_bars = total_bars.saturating_add(len);
        weighted_tonal += u64::from(len) * u64::from(p.tonal_strength_x1000);
    }

    if total_bars == 0 {
        return (0, 0, false);
    }
    let mean_tonal = u16::try_from(weighted_tonal / u64::from(total_bars)).unwrap_or(1_000);
    let atonal = mean_tonal < ATONAL_TONAL_STRENGTH_THRESHOLD_X1000;
    (
        start_bar,
        u16::try_from(total_bars).unwrap_or(u16::MAX),
        atonal,
    )
}

fn compute_outro_window(phrases: &[TrackPhrase]) -> (u32, u16, bool) {
    let mut start_bar = 0_u32;
    let mut total_bars = 0_u32;
    let mut weighted_tonal = 0_u64;

    for p in phrases.iter().rev() {
        if !p.is_mix_out_ok {
            break;
        }
        start_bar = p.start_bar;
        let len = p.end_bar - p.start_bar;
        total_bars = total_bars.saturating_add(len);
        weighted_tonal += u64::from(len) * u64::from(p.tonal_strength_x1000);
    }

    if total_bars == 0 {
        return (0, 0, false);
    }
    let mean_tonal = u16::try_from(weighted_tonal / u64::from(total_bars)).unwrap_or(1_000);
    let atonal = mean_tonal < ATONAL_TONAL_STRENGTH_THRESHOLD_X1000;
    (
        start_bar,
        u16::try_from(total_bars).unwrap_or(u16::MAX),
        atonal,
    )
}

fn compute_breakdown_depth(phrases: &[TrackPhrase]) -> i32 {
    let mut min_breakdown: Option<i32> = None;
    let mut peak_drop: Option<i32> = None;

    for p in phrases {
        match p.label {
            PhraseLabel::Breakdown => {
                min_breakdown = Some(min_breakdown.map_or(p.lufs_x100, |m| m.min(p.lufs_x100)));
            }
            PhraseLabel::Drop | PhraseLabel::Groove => {
                peak_drop = Some(peak_drop.map_or(p.lufs_x100, |m| m.max(p.lufs_x100)));
            }
            _ => {}
        }
    }

    let Some(bd_lufs) = min_breakdown else {
        return 0;
    };
    let ref_lufs =
        peak_drop.unwrap_or_else(|| phrases.iter().map(|p| p.lufs_x100).max().unwrap_or(bd_lufs));
    (ref_lufs - bd_lufs).max(0)
}

fn build_pssi_from_phrases(
    phrases: &mut [TrackPhrase],
    grid: &BeatGrid,
    mood: PhraseMood,
) -> SongStructure {
    let mut intro_seen = 0_usize;
    let mut drop_seen = 0_usize;
    let mut outro_seen = 0_usize;

    let mut pssi_entries = Vec::with_capacity(phrases.len());
    for phrase in phrases.iter_mut() {
        let (kind, k1, k2, k3) = match phrase.label {
            PhraseLabel::Intro => {
                intro_seen += 1;
                (1_u16, u16::from(intro_seen > 1), 0_u16, 0_u16)
            }
            PhraseLabel::Buildup => (2_u16, 0_u16, 0_u16, 0_u16),
            PhraseLabel::Groove => (2_u16, 0_u16, 0_u16, 1_u16),
            PhraseLabel::Verse => (2_u16, 0_u16, 1_u16, 0_u16),
            PhraseLabel::Breakdown => (3_u16, 0_u16, 0_u16, 0_u16),
            PhraseLabel::Drop => {
                drop_seen += 1;
                (5_u16, u16::from(drop_seen > 1), 0_u16, 0_u16)
            }
            PhraseLabel::Outro => {
                outro_seen += 1;
                (6_u16, u16::from(outro_seen > 1), 0_u16, 0_u16)
            }
        };
        phrase.pssi_kind = kind;

        let index = phrase.phrase_index.saturating_add(1);
        let beat = u16::try_from(phrase.start_beat.saturating_add(1)).unwrap_or(u16::MAX);
        pssi_entries.push(PhraseEntry {
            index,
            beat,
            kind,
            k1,
            k2,
            k3,
            b_flag: 0,
            fill_in_flag: 0,
            fill_in_beat: 0,
        });
    }

    let end_beat = u16::try_from(grid.entries.len()).unwrap_or(u16::MAX);
    SongStructure {
        mood,
        end_beat,
        bank: 0x0100,
        phrases: pssi_entries,
    }
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn beat_end_sec(grid: &BeatGrid, beat_idx: usize) -> f64 {
    if let Some(next) = grid.entries.get(beat_idx + 1) {
        return (next.timestamp_us() as f64) / 1_000_000.0;
    }
    let cur = &grid.entries[beat_idx];
    let cur_sec = (cur.timestamp_us() as f64) / 1_000_000.0;
    let bpm = if cur.bpm_x100 > 0 {
        f64::from(cur.bpm_x100) / 100.0
    } else {
        120.0
    };
    cur_sec + (60.0 / bpm)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub(crate) fn percentile_f32(vals: &mut [f32], q: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f32::total_cmp);
    let last = vals.len() - 1;
    let pos = f64::from(q.clamp(0.0, 1.0)) * (last as f64);
    let lo = (pos.floor() as usize).min(last);
    let hi = (lo + 1).min(last);
    let frac = (pos - (lo as f64)) as f32;
    vals[lo].mul_add(1.0 - frac, vals[hi] * frac)
}
