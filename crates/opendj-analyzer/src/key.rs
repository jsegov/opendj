//! 24-key musical key detector powered by a log-frequency 12-bin chromagram accumulated directly
//! from the shared streaming FP32 STFT.
//!
//! Correlates the accumulated pitch-class profile against Krumhansl-Schmuckler / Temperley
//! major & minor key profiles and maps the winning key onto exact rekordbox
//! [`opendj_core::MusicalKey`] indices `0..=23` (`1A`..`12B` / Classic / `OpenKey`).

use opendj_core::MusicalKey;

/// Minimum frequency included in chroma accumulation (C2 ≈ 65.41 Hz).
const CHROMA_MIN_HZ: f64 = 65.406_391;
/// Maximum frequency included in chroma accumulation (C8 ≈ 4,186.01 Hz).
const CHROMA_MAX_HZ: f64 = 4_186.009;

/// Krumhansl-Schmuckler (1990) major key profile (C = 0 .. B = 11).
const KS_MAJOR_PROFILE: [f64; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];

/// Krumhansl-Schmuckler (1990) minor key profile (C = 0 .. B = 11).
const KS_MINOR_PROFILE: [f64; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

/// Temperley (2007) major key profile (C = 0 .. B = 11).
const TEMPERLEY_MAJOR_PROFILE: [f64; 12] =
    [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0];

/// Temperley (2007) minor key profile (C = 0 .. B = 11).
const TEMPERLEY_MINOR_PROFILE: [f64; 12] =
    [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0];

/// Major [`MusicalKey`] for each 12-TET pitch class (`0 = C .. 11 = B`).
const MAJOR_KEYS_BY_PC: [MusicalKey; 12] = [
    MusicalKey::C,  // 0: C  (8B)
    MusicalKey::Db, // 1: Db (3B)
    MusicalKey::D,  // 2: D  (10B)
    MusicalKey::Eb, // 3: Eb (5B)
    MusicalKey::E,  // 4: E  (12B)
    MusicalKey::F,  // 5: F  (7B)
    MusicalKey::Fs, // 6: F# (2B)
    MusicalKey::G,  // 7: G  (9B)
    MusicalKey::Ab, // 8: Ab (4B)
    MusicalKey::A,  // 9: A  (11B)
    MusicalKey::Bb, // 10: Bb (6B)
    MusicalKey::B,  // 11: B  (1B)
];

/// Minor [`MusicalKey`] for each 12-TET pitch class (`0 = Cm .. 11 = Bm`).
const MINOR_KEYS_BY_PC: [MusicalKey; 12] = [
    MusicalKey::Cm,  // 0: Cm  (5A)
    MusicalKey::Dbm, // 1: Dbm (12A)
    MusicalKey::Dm,  // 2: Dm  (7A)
    MusicalKey::Ebm, // 3: Ebm (2A)
    MusicalKey::Em,  // 4: Em  (9A)
    MusicalKey::Fm,  // 5: Fm  (4A)
    MusicalKey::Fsm, // 6: F#m (11A)
    MusicalKey::Gm,  // 7: Gm  (6A)
    MusicalKey::Abm, // 8: Abm (1A)
    MusicalKey::Am,  // 9: Am  (8A)
    MusicalKey::Bbm, // 10: Bbm (3A)
    MusicalKey::Bm,  // 11: Bm  (10A)
];

/// Result of 24-key chromagram key estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyEstimate {
    /// Winning rekordbox musical key (`0..=23`).
    pub key: MusicalKey,
    /// Best Pearson correlation in `[-1.0, 1.0]`.
    pub correlation: f32,
    /// Margin between best and second-best key correlations (`>= 0.0`).
    pub confidence: f32,
    /// L1-normalized 12-bin pitch-class distribution (`C = 0 .. B = 11`).
    pub chroma: [f32; 12],
}

/// Per-frame chromagram and tonal-strength summary emitted inline by
/// [`KeyDetector::accumulate_magnitudes_with_stats`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FrameTonalStats {
    /// L1-normalized 12-bin pitch-class distribution for this frame (zeros when silent).
    pub chroma: [f32; 12],
    /// Ratio of prominent pitched-peak main-lobe power to total `65.4..4186 Hz` band power in
    /// `[0.0, 1.0]` (`<0.15` for broadband noise/percussion, `>0.45` for pitched synths/chords).
    pub tonal_strength: f32,
    /// Total linear magnitude energy across `65.4..4186 Hz` for energy-weighted decimation.
    pub band_energy: f32,
}

/// Computes normalized pitch-class concentration `1 - H(chroma) / ln(12)` in `[0.0, 1.0]`.
///
/// Returns `0.0` for uniform/silent distributions and `1.0` for a single pure pitch class.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn chroma_concentration(chroma: &[f32; 12]) -> f32 {
    let sum: f64 = chroma.iter().map(|&v| f64::from(v.max(0.0))).sum();
    if !sum.is_finite() || sum <= 1e-12 {
        return 0.0;
    }
    let mut entropy = 0.0_f64;
    for &v in chroma {
        let p = f64::from(v.max(0.0)) / sum;
        if p > 1e-12 {
            entropy -= p * p.ln();
        }
    }
    let max_entropy = 12.0_f64.ln();
    (1.0 - entropy / max_entropy).clamp(0.0, 1.0) as f32
}

/// Streaming log-frequency 12-bin chromagram accumulator and 24-key classifier.
///
/// Uses parabolic log-magnitude spectral peak interpolation across `65.4 Hz .. 4,186 Hz` so
/// low-frequency notes resolve to sub-cent accuracy even with a 2,048-point FFT while
/// naturally rejecting broadband percussive noise skirts.
#[derive(Debug, Clone)]
pub struct KeyDetector {
    bin_hz: f64,
    min_bin: usize,
    max_bin: usize,
    chroma_sum: [f64; 12],
    frame_count: u64,
}

impl KeyDetector {
    /// Initializes a log-frequency peak-interpolated chromagram detector for
    /// `(fft_size, sample_rate_hz)`.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn new(fft_size: usize, sample_rate_hz: u32) -> Self {
        let sr = f64::from(sample_rate_hz.max(1));
        let n_bins = fft_size / 2 + 1;
        let bin_hz = sr / (fft_size.max(2) as f64);

        let min_bin = ((CHROMA_MIN_HZ / bin_hz).floor() as usize)
            .max(1)
            .min(n_bins.saturating_sub(2));
        let max_bin = ((CHROMA_MAX_HZ / bin_hz).ceil() as usize)
            .min(n_bins.saturating_sub(2))
            .max(min_bin);

        Self {
            bin_hz,
            min_bin,
            max_bin,
            chroma_sum: [0.0; 12],
            frame_count: 0,
        }
    }

    /// Accumulates one STFT frame magnitude spectrum (`len == fft_size / 2 + 1`) into the 12-bin
    /// chromagram using parabolic log-magnitude spectral peak interpolation with zero allocations.
    #[inline]
    pub fn accumulate_magnitudes(&mut self, magnitudes: &[f32]) {
        let _ = self.accumulate_magnitudes_with_stats(magnitudes);
    }

    /// Accumulates one STFT frame magnitude spectrum into the 12-bin chromagram and returns
    /// per-frame [`FrameTonalStats`] (chroma + peak-prominence tonal ratio) with zero allocations.
    #[inline]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    pub fn accumulate_magnitudes_with_stats(&mut self, magnitudes: &[f32]) -> FrameTonalStats {
        if magnitudes.len() < 3 {
            return FrameTonalStats::default();
        }
        let hi = self.max_bin.min(magnitudes.len() - 2);
        let lo = self.min_bin.min(hi);

        let mut frame_chroma = [0.0_f64; 12];
        let mut frame_total = 0.0_f64;
        let mut total_band_mag = 0.0_f64;
        let eps = 1e-12_f64;

        // Sub-band magnitude Spectral Flatness (24-bin windows ≈ 516 Hz each) cleanly separates
        // pitched close-voiced chords (SFM_mag < 0.2 -> tonal ~ 1.0) from white/pink broadband
        // drum noise (SFM_mag ~ 0.84 -> tonal ~ 0.0) without rejecting closely spaced triad notes.
        let mut sfm_weighted_tonal = 0.0_f64;
        let mut sfm_weight_sum = 0.0_f64;
        let mut sb_log_sum = 0.0_f64;
        let mut sb_lin_sum = 0.0_f64;
        let mut sb_count = 0_usize;

        for bin in lo..=hi {
            let m_cur = f64::from(magnitudes[bin]);
            total_band_mag += m_cur;

            sb_lin_sum += m_cur;
            sb_log_sum += (m_cur + 1e-9).ln();
            sb_count += 1;
            if sb_count == 24 || bin == hi {
                let n_f = sb_count as f64;
                let arith = sb_lin_sum / n_f;
                if arith > 1e-7 {
                    let geom = (sb_log_sum / n_f).exp();
                    let sfm = (geom / arith).clamp(0.0, 1.0);
                    let sb_tonal = ((1.0 - sfm - 0.18) / 0.62).clamp(0.0, 1.0);
                    sfm_weighted_tonal += sb_tonal * sb_lin_sum;
                    sfm_weight_sum += sb_lin_sum;
                }
                sb_log_sum = 0.0;
                sb_lin_sum = 0.0;
                sb_count = 0;
            }

            if m_cur <= 1e-7 {
                continue;
            }
            let m_prev = f64::from(magnitudes[bin - 1]);
            let m_next = f64::from(magnitudes[bin + 1]);

            // Only project local spectral peaks: eliminates Hann main-lobe skirt leakage into
            // adjacent semitones (critical below 500 Hz where FFT bins exceed 1 semitone) and
            // rejects flat percussive noise floors.
            if m_cur < m_prev || m_cur <= m_next {
                continue;
            }

            // 3-point quadratic interpolation in log-magnitude space (exact for Hann main lobe).
            let log_prev = (m_prev + eps).ln();
            let log_cur = (m_cur + eps).ln();
            let log_next = (m_next + eps).ln();
            let denom = log_prev - 2.0 * log_cur + log_next;
            let delta = if denom.abs() > 1e-12 {
                (0.5 * (log_prev - log_next) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };

            let exact_freq = ((bin as f64) + delta) * self.bin_hz;
            if !(CHROMA_MIN_HZ..=CHROMA_MAX_HZ).contains(&exact_freq) {
                continue;
            }

            let midi = 69.0 + 12.0 * (exact_freq / 440.0).log2();
            let nearest = midi.round();
            let detune = (midi - nearest).abs();
            // Smooth Gaussian weight around 12-TET pitch centers (sigma = 0.25 semitones).
            let tune_weight = (-detune * detune / (2.0 * 0.25 * 0.25)).exp();
            if tune_weight < 0.05 {
                continue;
            }

            // Mild harmonic weighting emphasizing musical fundamentals (110 Hz .. 1.8 kHz).
            let octave_weight = if exact_freq < 110.0 {
                0.90
            } else if exact_freq <= 1_800.0 {
                1.0
            } else {
                (1_800.0 / exact_freq).sqrt()
            };

            let pc = (nearest as i32).rem_euclid(12) as usize;
            let contribution = m_cur * tune_weight * octave_weight;
            frame_chroma[pc] += contribution;
            frame_total += contribution;
        }

        let mut chroma_f32 = [0.0_f32; 12];
        if frame_total > 1e-9 {
            // Weight each frame by sqrt(frame_energy) so sustained harmonic passages dominate
            // over quiet silence/transitions without single transients hijacking the profile.
            let norm = frame_total.sqrt() / frame_total;
            let inv_total = 1.0 / frame_total;
            for (idx, (acc, &v)) in self.chroma_sum.iter_mut().zip(&frame_chroma).enumerate() {
                *acc += v * norm;
                chroma_f32[idx] = (v * inv_total) as f32;
            }
            self.frame_count += 1;
        }

        let tonal_strength = if sfm_weight_sum > 1e-9 {
            (sfm_weighted_tonal / sfm_weight_sum).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        FrameTonalStats {
            chroma: chroma_f32,
            tonal_strength,
            band_energy: total_band_mag as f32,
        }
    }

    /// Accumulates an already-computed 12-bin chroma vector (`C = 0 .. B = 11`).
    pub fn accumulate_chroma(&mut self, chroma: &[f32; 12]) {
        let total: f64 = chroma.iter().map(|&v| f64::from(v.max(0.0))).sum();
        if total > 1e-9 {
            for (acc, &v) in self.chroma_sum.iter_mut().zip(chroma) {
                *acc += f64::from(v.max(0.0));
            }
            self.frame_count += 1;
        }
    }

    /// Classifies the accumulated 12-bin chromagram into one of the 24 [`MusicalKey`] values.
    ///
    /// Returns `None` for silent or energy-less streams.
    #[must_use]
    pub fn finish(&self) -> Option<KeyEstimate> {
        classify_chroma(&self.chroma_sum)
    }
}

/// Classifies a 12-bin pitch-class distribution (`C = 0 .. B = 11`) into one of the 24
/// [`MusicalKey`]s using blended Krumhansl-Schmuckler (70%) + Temperley (30%) correlation profiles.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn classify_chroma(chroma_raw: &[f64; 12]) -> Option<KeyEstimate> {
    let total: f64 = chroma_raw.iter().copied().sum();
    if !total.is_finite() || total <= 1e-9 {
        return None;
    }

    let mut chroma_norm = [0.0_f64; 12];
    let mut chroma_f32 = [0.0_f32; 12];
    for i in 0..12 {
        chroma_norm[i] = chroma_raw[i] / total;
        chroma_f32[i] = chroma_norm[i] as f32;
    }

    // Blended Krumhansl-Schmuckler + Temperley major/minor key templates.
    let mut major_profile = [0.0_f64; 12];
    let mut minor_profile = [0.0_f64; 12];
    for i in 0..12 {
        major_profile[i] = 0.70 * KS_MAJOR_PROFILE[i] + 0.30 * TEMPERLEY_MAJOR_PROFILE[i];
        minor_profile[i] = 0.70 * KS_MINOR_PROFILE[i] + 0.30 * TEMPERLEY_MINOR_PROFILE[i];
    }

    let mut best_key = MusicalKey::C;
    let mut best_corr = f64::NEG_INFINITY;
    let mut second_corr = f64::NEG_INFINITY;

    for root in 0..12 {
        let corr_maj = pearson_shifted(&chroma_norm, &major_profile, root);
        if corr_maj > best_corr {
            second_corr = best_corr;
            best_corr = corr_maj;
            best_key = MAJOR_KEYS_BY_PC[root];
        } else if corr_maj > second_corr {
            second_corr = corr_maj;
        }

        let corr_min = pearson_shifted(&chroma_norm, &minor_profile, root);
        if corr_min > best_corr {
            second_corr = best_corr;
            best_corr = corr_min;
            best_key = MINOR_KEYS_BY_PC[root];
        } else if corr_min > second_corr {
            second_corr = corr_min;
        }
    }

    let confidence = if second_corr.is_finite() {
        (best_corr - second_corr).max(0.0) as f32
    } else {
        0.0
    };

    Some(KeyEstimate {
        key: best_key,
        correlation: best_corr as f32,
        confidence,
        chroma: chroma_f32,
    })
}

/// Pearson correlation between `chroma` and `profile` rotated so `profile[0]` aligns with `root`.
#[inline]
fn pearson_shifted(chroma: &[f64; 12], profile: &[f64; 12], root: usize) -> f64 {
    let mean_x = chroma.iter().sum::<f64>() / 12.0;
    let mean_y = profile.iter().sum::<f64>() / 12.0;

    let mut num = 0.0_f64;
    let mut den_x = 0.0_f64;
    let mut den_y = 0.0_f64;
    for i in 0..12 {
        let dx = chroma[(root + i) % 12] - mean_x;
        let dy = profile[i] - mean_y;
        num += dx * dy;
        den_x += dx * dx;
        den_y += dy * dy;
    }

    let denom = (den_x * den_y).sqrt();
    if denom <= 1e-12 { 0.0 } else { num / denom }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_class_tables_cover_all_24_musical_keys_bijectively() {
        let mut seen = [false; 24];
        for &k in MAJOR_KEYS_BY_PC.iter().chain(MINOR_KEYS_BY_PC.iter()) {
            let idx = usize::from(k.index());
            assert!(!seen[idx], "duplicate MusicalKey index {idx}");
            seen[idx] = true;
        }
        assert!(seen.iter().all(|&v| v));
        assert_eq!(MINOR_KEYS_BY_PC[9], MusicalKey::Am);
        assert_eq!(MAJOR_KEYS_BY_PC[0], MusicalKey::C);
    }

    #[test]
    fn pure_a_minor_and_c_major_chroma_triads_classify_accurately() {
        // A minor triad: A (9), C (0), E (4).
        let mut am_chroma = [0.0_f64; 12];
        am_chroma[9] = 1.0;
        am_chroma[0] = 1.0;
        am_chroma[4] = 1.0;
        let am_est = classify_chroma(&am_chroma);
        assert!(am_est.is_some());
        if let Some(est) = am_est {
            assert_eq!(est.key, MusicalKey::Am);
            assert_eq!(est.key.camelot(), "8A");
            assert!(est.confidence > 0.05);
        }

        // C major triad: C (0), E (4), G (7).
        let mut cmaj_chroma = [0.0_f64; 12];
        cmaj_chroma[0] = 1.0;
        cmaj_chroma[4] = 1.0;
        cmaj_chroma[7] = 1.0;
        let c_est = classify_chroma(&cmaj_chroma);
        assert!(c_est.is_some());
        if let Some(est) = c_est {
            assert_eq!(est.key, MusicalKey::C);
            assert_eq!(est.key.camelot(), "8B");
            assert!(est.confidence > 0.05);
        }

        // Silent chroma returns None.
        assert!(classify_chroma(&[0.0; 12]).is_none());
    }
}
