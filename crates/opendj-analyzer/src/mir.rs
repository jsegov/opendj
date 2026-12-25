//! Pass-1 Music Information Retrieval (MIR) acoustic descriptor extraction and compact
//! [`BeatFeatureFrame`] packing.
//!
//! Runs immediately after Pass-1 STFT, loudness, beatgrid, and vocal detection complete with
//! zero extra audio decodes and zero extra FFTs (`<1.5 ms` total on a 5-minute track alongside
//! [`crate::phrases::FourOnTheFloorSegmenter`]).

use opendj_core::{
    BeatFeatureFrame, BeatGrid, CURRENT_MIR_VERSION, FunctionalRole, LoudnessInfo, SongStructure,
    TrackMirFeatures, TrackPhrase, VocalClass, pack_beat_features,
};

use crate::Result;
use crate::key::{KeyEstimate, chroma_concentration};
use crate::loudness::LoudnessCurves;
use crate::phrases::{
    PhraseSegmentationInput, PhraseSegmenter, PhraseSegmenterConfig, beat_end_sec,
    encode_lufs_rel_u8, percentile_f32,
};
use crate::stft::{FrameBandEnergy, MelSpectrogram, StftExtras};
use crate::vocal::{PVDI_FRAME_RATE_HZ, VocalDetectionOutput};

/// Borrowed Pass-1 analysis artifacts consumed by [`extract_mir_and_phrases`].
#[derive(Clone, Copy)]
pub struct MirExtractionInput<'a> {
    /// Track beatgrid (`PQTZ` + `PQT2`).
    pub beat_grid: &'a BeatGrid,
    /// Shared Pass-1 128-bin log-Mel spectrogram.
    pub mel: &'a MelSpectrogram,
    /// Optional 24-key chromagram estimate.
    pub key_estimate: Option<&'a KeyEstimate>,
    /// Integrated BS.1770-4 loudness measurements.
    pub loudness: &'a LoudnessInfo,
    /// Retained 400 ms and 3.0 s LUFS time-series curves.
    pub loudness_curves: &'a LoudnessCurves,
    /// Inline 4-band Parseval energies & ~10 fps chroma/tonal curves captured by `StreamingStft`.
    pub stft_extras: &'a StftExtras,
    /// Vocal detection output (`OnnxYamnet`, `OnnxSvd`, or `DspFallback`).
    pub vocal: &'a VocalDetectionOutput,
    /// Active phrase segmenter implementation.
    pub segmenter: &'a dyn PhraseSegmenter,
    /// Phrase segmenter tuning parameters.
    pub phrase_config: &'a PhraseSegmenterConfig,
}

impl std::fmt::Debug for MirExtractionInput<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MirExtractionInput")
            .field("beats", &self.beat_grid.entries.len())
            .field("mel_frames", &self.mel.frames)
            .field("key_estimate", &self.key_estimate)
            .field("loudness", &self.loudness)
            .field("vocal_source", &self.vocal.source)
            .field("segmenter", &self.segmenter.id())
            .field("phrase_config", &self.phrase_config)
            .finish_non_exhaustive()
    }
}

/// Combined MIR descriptors, segmented 0-indexed phrases, hardware `PSSI`, and unpacked beat
/// feature frames returned by [`extract_mir_and_phrases`].
#[derive(Debug, Clone, PartialEq)]
pub struct MirAndPhraseOutput {
    /// Track-level MIR descriptors + packed `beat_features_blob`.
    pub mir_features: TrackMirFeatures,
    /// Contiguous 0-indexed musical phrases.
    pub phrases: Vec<TrackPhrase>,
    /// Hardware-ready ANLZ `.EXT` `PSSI` song structure.
    pub song_structure: SongStructure,
    /// Unpacked per-beat acoustic frames (identical to unpacking `mir_features.beat_features_blob`).
    pub beat_features: Vec<BeatFeatureFrame>,
}

/// Extracts all Pass-1 MIR acoustic descriptors, packs [`BeatFeatureFrame`]s into
/// `beat_features_blob`, runs `input.segmenter`, and computes heuristic [`FunctionalRole`].
///
/// # Errors
/// Returns [`crate::AnalyzerError`] if phrase segmentation or domain validation fails.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
pub fn extract_mir_and_phrases(input: &MirExtractionInput<'_>) -> Result<MirAndPhraseOutput> {
    let band_frames = &input.stft_extras.band_frames;
    let fps = f64::from(input.mel.frame_rate_hz.max(1.0));
    let n_frames = band_frames.len();

    // 1. Precompute lightweight per-frame RMS & half-wave positive spectral flux (O(T)).
    let mut flux_total = vec![0.0_f32; n_frames];
    let mut flux_high = vec![0.0_f32; n_frames];
    let mut sub_rms = vec![0.0_f32; n_frames];

    let mut prev_sub = 0.0_f32;
    let mut prev_upper = 0.0_f32;
    let mut prev_mid = 0.0_f32;
    let mut prev_hi = 0.0_f32;
    for (t, f) in band_frames.iter().enumerate() {
        let s = f.sub.max(0.0).sqrt();
        let u = f.upper_bass.max(0.0).sqrt();
        let m = f.mid_vocal.max(0.0).sqrt();
        let h = f.high_perc.max(0.0).sqrt();
        sub_rms[t] = s;
        if t > 0 {
            let df_hi = (h - prev_hi).max(0.0);
            flux_high[t] = df_hi;
            flux_total[t] = (s - prev_sub).max(0.0)
                + (u - prev_upper).max(0.0)
                + (m - prev_mid).max(0.0)
                + df_hi;
        }
        prev_sub = s;
        prev_upper = u;
        prev_mid = m;
        prev_hi = h;
    }

    // 2. Pool per-beat 12-byte BeatFeatureFrames.
    let beat_features = pool_beat_features(input, band_frames, &sub_rms, &flux_total, fps);
    let beat_features_blob = pack_beat_features(&beat_features);

    // 3. Run pluggable PhraseSegmenter.
    let seg_input = PhraseSegmentationInput {
        beat_grid: input.beat_grid,
        beat_features: &beat_features,
        mel: Some(input.mel),
        vocal_presence: Some(&input.vocal.pvdi),
        chroma_10fps: Some((
            &input.stft_extras.chroma_10fps,
            input.stft_extras.extras_fps,
        )),
        integrated_lufs: input.loudness.integrated_lufs,
        anchor_beat_idx: None,
        config: input.phrase_config,
    };
    let segmentation = input.segmenter.segment(&seg_input)?;

    // 4. Compute track-level calibrated acoustic descriptors (0..=100, cross-library comparable).
    let band_ratios = compute_calibrated_band_densities(band_frames);
    let groove_swing_x1000 = estimate_groove_swing_x1000(input.beat_grid, &flux_high, fps);
    let offbeat_bass_ratio = compute_offbeat_bass_ratio(input.beat_grid, band_frames, fps);

    let active_kicks: Vec<f32> = beat_features
        .iter()
        .filter(|f| f.sub_bass > 15 || f.kick_strength > 10)
        .map(|f| f32::from(f.kick_strength) / 255.0)
        .collect();
    let mut kick_sorted = if active_kicks.is_empty() {
        beat_features
            .iter()
            .map(|f| f32::from(f.kick_strength) / 255.0)
            .collect()
    } else {
        active_kicks
    };
    let kick_p75_norm = percentile_f32(&mut kick_sorted, 0.75);
    let kick_p90_norm = percentile_f32(&mut kick_sorted, 0.90);
    let kick_mean_norm = if kick_sorted.is_empty() {
        0.0
    } else {
        kick_sorted.iter().sum::<f32>() / (kick_sorted.len() as f32)
    };
    let kick_strength = (kick_p75_norm.clamp(0.0, 1.0) * 100.0).round() as u8;

    let mut flux_vals: Vec<f32> = beat_features
        .iter()
        .map(|f| f32::from(f.spectral_flux) / 255.0)
        .collect();
    let flux_mean = if flux_vals.is_empty() {
        0.0
    } else {
        flux_vals.iter().sum::<f32>() / (flux_vals.len() as f32)
    };
    let flux_p90 = percentile_f32(&mut flux_vals, 0.90);

    let mut high_vals: Vec<f32> = beat_features
        .iter()
        .map(|f| f32::from(f.high_perc) / 255.0)
        .collect();
    let high_mean = if high_vals.is_empty() {
        0.0
    } else {
        high_vals.iter().sum::<f32>() / (high_vals.len() as f32)
    };
    let high_p90 = percentile_f32(&mut high_vals, 0.90);

    let lufs_overall_norm = ((input.loudness.integrated_lufs + 20.0) / 15.0).clamp(0.0, 1.0);
    let peak_lufs = compute_peak_lufs(input.loudness, input.loudness_curves);
    let lufs_peak_norm = ((peak_lufs + 20.0) / 15.0).clamp(0.0, 1.0);

    let energy_overall_f =
        0.40 * lufs_overall_norm + 0.25 * kick_mean_norm + 0.20 * flux_mean + 0.15 * high_mean;
    let energy_peak_f =
        0.40 * lufs_peak_norm + 0.25 * kick_p90_norm + 0.20 * flux_p90 + 0.15 * high_p90;
    let energy_overall = (1.0 + 99.0 * energy_overall_f.clamp(0.0, 1.0)).round() as u8;
    let energy_peak = ((1.0 + 99.0 * energy_peak_f.clamp(0.0, 1.0)).round() as u8)
        .max(energy_overall)
        .clamp(1, 100);

    let lra_x100 = input
        .loudness
        .loudness_range_lu
        .filter(|v| v.is_finite())
        .map(|v| (f64::from(v) * 100.0).round() as i32);

    let key_confidence_x1000 = input
        .key_estimate
        .map(|k| (((k.confidence / 0.35).clamp(0.0, 1.0)) * 1_000.0).round() as u16);

    let chroma = input.key_estimate.map(|k| k.chroma);
    let tonal_strength_x1000 =
        compute_global_tonal_strength_x1000(&input.stft_extras.tonal_10fps, chroma.as_ref());

    let functional_role = classify_heuristic_functional_role(
        energy_overall,
        energy_peak,
        tonal_strength_x1000,
        input.vocal.track_vocal_class,
        segmentation.intro_mix_bars,
        segmentation.breakdown_depth_db_x100,
    );

    let mir_features = TrackMirFeatures {
        mir_version: CURRENT_MIR_VERSION,
        lra_x100,
        key_confidence_x1000,
        tonal_strength_x1000,
        chroma,
        energy_overall: energy_overall.clamp(1, 100),
        energy_peak,
        bass_density: band_ratios.bass_density,
        mid_density: band_ratios.mid_density,
        kick_strength,
        offbeat_bass_ratio,
        perc_brightness: band_ratios.perc_brightness,
        groove_swing_x1000,
        breakdown_depth_db_x100: segmentation.breakdown_depth_db_x100,
        vocal_ratio_x1000: input.vocal.track_vocal_ratio_x1000,
        vocal_class: input.vocal.track_vocal_class,
        vocal_source: input.vocal.source,
        intro_mix_start_bar: segmentation.intro_mix_start_bar,
        intro_mix_bars: segmentation.intro_mix_bars,
        intro_atonal: segmentation.intro_atonal,
        outro_mix_start_bar: segmentation.outro_mix_start_bar,
        outro_mix_bars: segmentation.outro_mix_bars,
        outro_atonal: segmentation.outro_atonal,
        phrase_confidence_x1000: segmentation.phrase_confidence_x1000,
        bar_one_verified: false,
        segmenter_id: segmentation.segmenter_id.to_owned(),
        functional_role,
        subgenre_primary: None,
        tags_json: "{}".to_owned(),
        beat_features_blob: Some(beat_features_blob),
    };
    mir_features.validate()?;

    Ok(MirAndPhraseOutput {
        mir_features,
        phrases: segmentation.phrases,
        song_structure: segmentation.song_structure,
        beat_features,
    })
}

/// Heuristic Phase-1 seed for [`FunctionalRole`] using canonical `#105` enum variants
/// (`Opener`, `Roller`, `PeakWeapon`, `Breather`; overridable by user or Phase-2 CLAP).
#[must_use]
pub const fn classify_heuristic_functional_role(
    energy_overall: u8,
    energy_peak: u8,
    tonal_strength_x1000: u16,
    vocal_class: VocalClass,
    intro_mix_bars: u16,
    breakdown_depth_db_x100: i32,
) -> Option<FunctionalRole> {
    if energy_overall <= 42 && matches!(vocal_class, VocalClass::Instrumental) {
        Some(FunctionalRole::Opener)
    } else if tonal_strength_x1000 < 350
        && matches!(vocal_class, VocalClass::Instrumental)
        && intro_mix_bars >= 16
    {
        Some(FunctionalRole::Roller)
    } else if energy_peak >= 82 && breakdown_depth_db_x100 >= 450 {
        Some(FunctionalRole::PeakWeapon)
    } else if energy_overall <= 55 && breakdown_depth_db_x100 >= 600 {
        Some(FunctionalRole::Breather)
    } else {
        None
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
fn pool_beat_features(
    input: &MirExtractionInput<'_>,
    band_frames: &[FrameBandEnergy],
    sub_rms: &[f32],
    flux_total: &[f32],
    fps: f64,
) -> Vec<BeatFeatureFrame> {
    let n_beats = input.beat_grid.entries.len();
    if n_beats == 0 || band_frames.is_empty() {
        return Vec::new();
    }

    let n_frames = band_frames.len();
    let extras_fps = f64::from(input.stft_extras.extras_fps.max(1.0));
    let lufs_hop = f64::from(input.loudness_curves.hop_sec.max(0.01));
    let pvdi_fps = f64::from(PVDI_FRAME_RATE_HZ);

    let mut out = Vec::with_capacity(n_beats);
    for i in 0..n_beats {
        let t0 = (input.beat_grid.entries[i].timestamp_us() as f64) / 1_000_000.0;
        let t1 = beat_end_sec(input.beat_grid, i);
        let beat_dur = (t1 - t0).max(0.05);

        let f0 = ((t0 * fps).floor() as usize).min(n_frames - 1);
        let f1 = ((t1 * fps).ceil() as usize).max(f0 + 1).min(n_frames);
        let count = (f1 - f0).max(1) as f64;

        let mut e_sub = 0.0_f64;
        let mut e_upper = 0.0_f64;
        let mut e_mid = 0.0_f64;
        let mut e_hi = 0.0_f64;
        let mut centroid_w_sum = 0.0_f64;
        let mut energy_w_sum = 0.0_f64;
        let mut flux_sum = 0.0_f64;

        for f_idx in f0..f1 {
            let bf = band_frames[f_idx];
            e_sub += f64::from(bf.sub);
            e_upper += f64::from(bf.upper_bass);
            e_mid += f64::from(bf.mid_vocal);
            e_hi += f64::from(bf.high_perc);
            let tot = f64::from(bf.total());
            centroid_w_sum += f64::from(bf.centroid_hz) * tot;
            energy_w_sum += tot;
            flux_sum += f64::from(flux_total[f_idx]);
        }

        let sub_u8 = band_energy_to_u8((e_sub / count).sqrt() as f32);
        let ub_u8 = band_energy_to_u8((e_upper / count).sqrt() as f32);
        let mid_u8 = band_energy_to_u8((e_mid / count).sqrt() as f32);
        let hi_u8 = band_energy_to_u8((e_hi / count).sqrt() as f32);

        let centroid_hz = if energy_w_sum > 1e-12 {
            (centroid_w_sum / energy_w_sum) as f32
        } else {
            0.0
        };
        let centroid_norm = ((centroid_hz / 11_000.0).clamp(0.0, 1.0) * 255.0).round() as u8;
        let flux_norm = (((flux_sum / count) as f32 / 0.12).clamp(0.0, 1.0) * 255.0).round() as u8;

        // Beat-aligned kick transient score: onset peak [-20ms, +45ms] contrasted against
        // quietest pre-beat [-80ms, -25ms] or post-kick tail [+110ms, +190ms] baseline so
        // offbeat rolling basslines do not mask punchy kicks.
        let onset_lo = (((t0 - 0.020).max(0.0) * fps).floor() as usize).min(n_frames - 1);
        let onset_hi = (((t0 + 0.045) * fps).ceil() as usize)
            .max(onset_lo + 1)
            .min(n_frames);
        let mut onset_peak = 0.0_f32;
        for &v in &sub_rms[onset_lo..onset_hi] {
            onset_peak = onset_peak.max(v);
        }

        let tail_start = t0 + (0.110_f64).min(beat_dur * 0.24);
        let tail_end = t0 + (0.190_f64).min(beat_dur * 0.42);
        let post_baseline = mean_slice_range(sub_rms, tail_start, tail_end, fps);
        let pre_baseline = if t0 > 0.080 {
            mean_slice_range(sub_rms, t0 - 0.080, t0 - 0.025, fps)
        } else {
            post_baseline
        };
        let baseline = post_baseline.min(pre_baseline);
        let contrast = if onset_peak > 1e-6 {
            ((onset_peak - baseline) / onset_peak).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let presence = ((onset_peak / 0.08).clamp(0.0, 1.0)).sqrt();
        let kick_u8 = ((presence * (0.30 + 0.70 * contrast)).clamp(0.0, 1.0) * 255.0).round() as u8;

        // Relative loudness from 400 ms momentary curve (first window center = 0.2 s).
        let lufs_rel_db = sample_lufs_rel(
            &input.loudness_curves.blocks_400ms_lufs,
            lufs_hop,
            t0,
            t1,
            input.loudness.integrated_lufs,
        );
        let lufs_rel_u8 = encode_lufs_rel_u8(lufs_rel_db);

        // Vocal probability pooled over beat span.
        let vocal_prob = if input.vocal.frame_probs.is_empty() {
            0_u8
        } else {
            let v0 = ((t0 * pvdi_fps).floor() as usize).min(input.vocal.frame_probs.len() - 1);
            let v1 = ((t1 * pvdi_fps).ceil() as usize)
                .max(v0 + 1)
                .min(input.vocal.frame_probs.len());
            let mean_v: f32 =
                input.vocal.frame_probs[v0..v1].iter().sum::<f32>() / ((v1 - v0).max(1) as f32);
            (mean_v.clamp(0.0, 1.0) * 255.0).round() as u8
        };

        // Tonal strength + dominant pitch class + chroma concentration from 10 fps extras.
        let (tonal_u8, dom_pc, chroma_conc_u8) = pool_beat_tonal_and_chroma(
            &input.stft_extras.tonal_10fps,
            &input.stft_extras.chroma_10fps,
            extras_fps,
            t0,
            t1,
        );

        out.push(BeatFeatureFrame {
            sub_bass: sub_u8,
            upper_bass: ub_u8,
            mid_vocal: mid_u8,
            high_perc: hi_u8,
            lufs_rel_u8,
            kick_strength: kick_u8,
            vocal_prob,
            tonal_strength: tonal_u8,
            spectral_flux: flux_norm,
            centroid_norm,
            dom_pitch_class: dom_pc,
            chroma_conc: chroma_conc_u8,
        });
    }

    out
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn band_energy_to_u8(rms: f32) -> u8 {
    if rms <= 1e-6 {
        return 0;
    }
    let db = 20.0 * rms.log10();
    // Map calibrated [-62 dB .. -6 dB] RMS band magnitude linearly to 0..=255.
    (((db + 62.0) / 56.0).clamp(0.0, 1.0) * 255.0).round() as u8
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn mean_slice_range(slice: &[f32], t0: f64, t1: f64, fps: f64) -> f32 {
    if slice.is_empty() || t1 <= t0 {
        return 0.0;
    }
    let i0 = ((t0.max(0.0) * fps).floor() as usize).min(slice.len() - 1);
    let i1 = ((t1.max(0.0) * fps).ceil() as usize)
        .max(i0 + 1)
        .min(slice.len());
    slice[i0..i1].iter().sum::<f32>() / ((i1 - i0).max(1) as f32)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn sample_lufs_rel(
    blocks_400ms: &[f32],
    hop_sec: f64,
    t0: f64,
    t1: f64,
    integrated_lufs: f32,
) -> f32 {
    if blocks_400ms.is_empty() {
        return 0.0;
    }
    let last = blocks_400ms.len() - 1;
    let lo = (((t0 - 0.2) / hop_sec).floor().max(0.0) as usize).min(last);
    let hi = (((t1 - 0.2) / hop_sec).ceil().max(0.0) as usize)
        .max(lo + 1)
        .min(blocks_400ms.len());
    let mean_lufs: f32 = blocks_400ms[lo..hi].iter().sum::<f32>() / ((hi - lo).max(1) as f32);
    mean_lufs - integrated_lufs
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn pool_beat_tonal_and_chroma(
    tonal_10fps: &[f32],
    chroma_10fps: &[[f32; 12]],
    extras_fps: f64,
    t0: f64,
    t1: f64,
) -> (u8, u8, u8) {
    if tonal_10fps.is_empty() {
        return (128, 255, 0);
    }
    let last_t = tonal_10fps.len() - 1;
    let i0 = ((t0 * extras_fps).floor() as usize).min(last_t);
    let i1 = ((t1 * extras_fps).ceil() as usize)
        .max(i0 + 1)
        .min(tonal_10fps.len());

    let mean_tonal: f32 = tonal_10fps[i0..i1].iter().sum::<f32>() / ((i1 - i0).max(1) as f32);

    let mut chroma_sum = [0.0_f32; 12];
    let c_hi = i1.min(chroma_10fps.len());
    let c_lo = i0.min(c_hi.saturating_sub(1));
    for c in &chroma_10fps[c_lo..c_hi] {
        for (dst, &v) in chroma_sum.iter_mut().zip(c) {
            *dst += v;
        }
    }

    let total: f32 = chroma_sum.iter().sum();
    let (dom_pc, conc) = if total > 1e-6 {
        let mut best_pc = 0_u8;
        let mut best_v = -1.0_f32;
        for (pc, &v) in chroma_sum.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_pc = u8::try_from(pc).unwrap_or(0);
            }
        }
        (best_pc, chroma_concentration(&chroma_sum))
    } else {
        (255, 0.0)
    };

    let combined_tonal = (0.65 * mean_tonal + 0.35 * conc).clamp(0.0, 1.0);
    let tonal_u8 = (combined_tonal * 255.0).round() as u8;
    let dom_out = if combined_tonal < 0.15 { 255 } else { dom_pc };
    let conc_u8 = (conc.clamp(0.0, 1.0) * 255.0).round() as u8;
    (tonal_u8, dom_out, conc_u8)
}

struct CalibratedBandDensities {
    bass_density: u8,
    mid_density: u8,
    perc_brightness: u8,
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn compute_calibrated_band_densities(band_frames: &[FrameBandEnergy]) -> CalibratedBandDensities {
    if band_frames.is_empty() {
        return CalibratedBandDensities {
            bass_density: 0,
            mid_density: 0,
            perc_brightness: 0,
        };
    }

    let max_total = band_frames
        .iter()
        .map(|f| f.total())
        .fold(0.0_f32, f32::max);
    let active_thresh = (max_total * 1e-4).max(1e-11);

    let mut bass_ratio_sum = 0.0_f64;
    let mut mid_ratio_sum = 0.0_f64;
    let mut bright_ratio_sum = 0.0_f64;
    let mut active_count = 0_usize;

    for f in band_frames {
        let tot = f.total();
        if tot <= active_thresh {
            continue;
        }
        let tot_f64 = f64::from(tot);
        let bass = f64::from(f.sub + f.upper_bass);
        let mid = f64::from(f.mid_vocal);
        let high = f64::from(f.high_perc);
        bass_ratio_sum += bass / tot_f64;
        mid_ratio_sum += mid / tot_f64;
        if mid + high > 1e-12 {
            bright_ratio_sum += high / (mid + high);
        }
        active_count += 1;
    }

    if active_count == 0 {
        return CalibratedBandDensities {
            bass_density: 0,
            mid_density: 0,
            perc_brightness: 0,
        };
    }

    let inv = 1.0 / (active_count as f64);
    let bass_r = bass_ratio_sum * inv;
    let mid_r = mid_ratio_sum * inv;
    let bright_r = bright_ratio_sum * inv;

    let bass_density = (((bass_r - 0.05) / 0.50).clamp(0.0, 1.0) * 100.0).round() as u8;
    let mid_density = (((mid_r - 0.10) / 0.50).clamp(0.0, 1.0) * 100.0).round() as u8;
    let perc_brightness = (((bright_r - 0.05) / 0.45).clamp(0.0, 1.0) * 100.0).round() as u8;

    CalibratedBandDensities {
        bass_density,
        mid_density,
        perc_brightness,
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn compute_offbeat_bass_ratio(grid: &BeatGrid, band_frames: &[FrameBandEnergy], fps: f64) -> u8 {
    let n_beats = grid.entries.len();
    if n_beats < 2 || band_frames.is_empty() {
        return 0;
    }

    let mut on_sum = 0.0_f64;
    let mut on_cnt = 0_usize;
    let mut off_sum = 0.0_f64;
    let mut off_cnt = 0_usize;

    for i in 0..n_beats {
        let t0 = (grid.entries[i].timestamp_us() as f64) / 1_000_000.0;
        let t1 = beat_end_sec(grid, i);
        let dur = t1 - t0;
        if dur < 0.15 {
            continue;
        }
        let f0 = ((t0 * fps).floor() as usize).min(band_frames.len() - 1);
        let f1 = ((t1 * fps).ceil() as usize)
            .max(f0 + 1)
            .min(band_frames.len());

        for (idx, bf) in band_frames[f0..f1].iter().enumerate() {
            let t = ((f0 + idx) as f64) / fps;
            let phase = (t - t0) / dur;
            let bass = f64::from(bf.sub + bf.upper_bass);
            if (0.00..=0.25).contains(&phase) {
                on_sum += bass;
                on_cnt += 1;
            } else if (0.42..=0.68).contains(&phase) {
                off_sum += bass;
                off_cnt += 1;
            }
        }
    }

    if on_cnt == 0 || off_cnt == 0 {
        return 0;
    }
    let on_mean = on_sum / (on_cnt as f64);
    let off_mean = off_sum / (off_cnt as f64);
    let denom = on_mean + off_mean;
    if denom <= 1e-12 {
        return 0;
    }
    ((off_mean / denom).clamp(0.0, 1.0) * 100.0).round() as u8
}

/// Estimates groove swing ratio (`400..=750`, where `500` = straight 8ths/16ths) by folding
/// high-band (`3.5..11 kHz`) positive spectral flux into a 100-bin beat-phase histogram across
/// all active beats. Handles both 8th-note swing (`[0.40..0.72]`) and 16th-note MPC swing
/// (`[0.18..0.39]` & `[0.68..0.89]`).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn estimate_groove_swing_x1000(grid: &BeatGrid, flux_high: &[f32], fps: f64) -> u16 {
    const BINS: usize = 100;
    let n_beats = grid.entries.len();
    if n_beats < 8 || flux_high.is_empty() {
        return 500;
    }

    let mut hist = [0.0_f64; BINS];
    let mut strong_beats = 0_usize;

    let max_flux = flux_high.iter().copied().fold(0.0_f32, f32::max);
    let active_flux = (max_flux * 0.08).max(1e-6);

    for i in 0..n_beats {
        let t0 = (grid.entries[i].timestamp_us() as f64) / 1_000_000.0;
        let t1 = beat_end_sec(grid, i);
        let dur = t1 - t0;
        if !(0.20..=1.50).contains(&dur) {
            continue;
        }
        let f0 = ((t0 * fps).floor() as usize).min(flux_high.len() - 1);
        let f1 = ((t1 * fps).ceil() as usize)
            .max(f0 + 1)
            .min(flux_high.len());

        let mut beat_peak = 0.0_f32;
        for (rel, &fl) in flux_high[f0..f1].iter().enumerate() {
            if fl <= 0.0 {
                continue;
            }
            beat_peak = beat_peak.max(fl);
            // Positive flux (h[f] - h[f-1]) of a sharp transient inside a centered 46.4 ms Hann
            // window peaks ~6.5 ms (~0.65 frames @ 100 fps) ahead of the window center; add +0.65
            // frames to align the peak cleanly with exact beat-grid transient timestamps.
            let t = (((f0 + rel) as f64) + 0.65) / fps;
            let phase = (t - t0) / dur;
            if !(0.0..1.0).contains(&phase) {
                continue;
            }
            let pos = phase * (BINS as f64);
            let b0 = (pos.floor() as usize) % BINS;
            let b1 = (b0 + 1) % BINS;
            let frac = pos - pos.floor();
            let w = f64::from(fl);
            hist[b0] += w * (1.0 - frac);
            hist[b1] += w * frac;
        }
        if beat_peak >= active_flux {
            strong_beats += 1;
        }
    }

    if strong_beats < 8 {
        return 500;
    }

    // Light circular 3-tap smoothing [0.25, 0.50, 0.25] for sub-bin parabolic peak stability.
    let mut smooth = [0.0_f64; BINS];
    for i in 0..BINS {
        let prev = hist[(i + BINS - 1) % BINS];
        let next = hist[(i + 1) % BINS];
        smooth[i] = 0.25 * prev + 0.50 * hist[i] + 0.25 * next;
    }

    let mut sorted_h = smooth;
    sorted_h.sort_by(f64::total_cmp);
    let median_bg = sorted_h[BINS / 2].max(1e-12);
    let global_max = sorted_h[BINS - 1];
    if global_max <= median_bg * 2.0 {
        return 500;
    }

    let (first_16_idx, first_16_val) = peak_in_range(&smooth, 18..=39);
    let (second_16_idx, second_16_val) = peak_in_range(&smooth, 68..=89);
    let (idx_8, val_8) = peak_in_range(&smooth, 40..=72);

    let has_first_16 = first_16_val > median_bg * 2.5 && first_16_val > 0.20 * global_max;
    let has_second_16 = second_16_val > median_bg * 2.5 && second_16_val > 0.20 * global_max;

    let ratio = if has_first_16 && has_second_16 {
        let p_a = parabolic_peak_pos(&smooth, first_16_idx) / (BINS as f64);
        let p_b = parabolic_peak_pos(&smooth, second_16_idx) / (BINS as f64);
        let r_a = p_a * 2.0;
        let r_b = (p_b - 0.5) * 2.0;
        f64::midpoint(r_a, r_b)
    } else if val_8 > median_bg * 2.5 && val_8 > 0.20 * global_max {
        parabolic_peak_pos(&smooth, idx_8) / (BINS as f64)
    } else {
        0.50
    };

    ((ratio.clamp(0.40, 0.75)) * 1_000.0).round() as u16
}

fn peak_in_range(hist: &[f64], range: std::ops::RangeInclusive<usize>) -> (usize, f64) {
    let mut best_i = *range.start();
    let mut best_v = f64::NEG_INFINITY;
    for i in range {
        if let Some(&v) = hist.get(i)
            && v > best_v
        {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v.max(0.0))
}

#[allow(clippy::cast_precision_loss)]
fn parabolic_peak_pos(hist: &[f64], idx: usize) -> f64 {
    let n = hist.len();
    let prev = hist[(idx + n - 1) % n];
    let cur = hist[idx];
    let next = hist[(idx + 1) % n];
    let denom = prev - 2.0 * cur + next;
    let delta = if denom.abs() > 1e-12 {
        (0.5 * (prev - next) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    (idx as f64) + delta
}

fn compute_peak_lufs(loudness: &LoudnessInfo, curves: &LoudnessCurves) -> f32 {
    let src = if curves.blocks_3s_lufs.len() >= 2 {
        &curves.blocks_3s_lufs
    } else if !curves.blocks_400ms_lufs.is_empty() {
        &curves.blocks_400ms_lufs
    } else {
        return loudness.integrated_lufs;
    };
    let mut copy = src.clone();
    percentile_f32(&mut copy, 0.90).max(loudness.integrated_lufs)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn compute_global_tonal_strength_x1000(tonal_10fps: &[f32], chroma: Option<&[f32; 12]>) -> u16 {
    let mean_tonal = if tonal_10fps.is_empty() {
        0.5_f32
    } else {
        let active: Vec<f32> = tonal_10fps.iter().copied().filter(|&v| v > 0.001).collect();
        if active.is_empty() {
            tonal_10fps.iter().sum::<f32>() / (tonal_10fps.len() as f32)
        } else {
            active.iter().sum::<f32>() / (active.len() as f32)
        }
    };
    let chroma_conc = chroma.map_or(0.0, chroma_concentration);
    let combined = (0.60 * mean_tonal + 0.40 * chroma_conc).clamp(0.0, 1.0);
    (combined * 1_000.0).round() as u16
}
