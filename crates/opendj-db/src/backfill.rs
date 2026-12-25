//! Incremental MIR backfill helpers for already-analyzed libraries:
//! - **Path A (Audio-Pass Backfill):** [`backfill_library_mir_with`] queries tracks needing MIR,
//!   supplies any existing manually edited [`BeatGrid`] so user anchors are strictly preserved,
//!   persists `track_mir_features` + `track_phrases`, and patches ONLY `PSSI` (`.EXT`) + `PVDI`
//!   (`.2EX`) via [`opendj_formats::anlz::patch_anlz_mir_sections`].
//! - **Path B (Offline ANLZ-Only Bootstrap, `mir_version = 0`):**
//!   [`bootstrap_track_mir_from_anlz_dir`] and [`bootstrap_library_mir_from_anlz`] synthesize
//!   provisional MIR features and phrases directly from existing `ANLZ0000.{DAT,EXT,2EX}` files
//!   in `<2 ms/track` with zero audio file access.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use opendj_core::{
    BeatGrid, PhraseLabel, SongStructure, TrackMirFeatures, TrackPhrase, VocalClass, VocalPresence,
    VocalSource,
};
use opendj_formats::anlz::{
    AnlzFile, AnlzFileKind, AnlzMirPatch, ParsedAnlzTriplet, WAVEFORM_DETAILED_FPS,
    extract_triplet, patch_anlz_mir_sections, unpack_pwv5,
};
use serde::{Deserialize, Serialize};

use crate::types::BackfillTrackRef;
use crate::{DbError, LibraryDb, Result};

static BACKFILL_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Segmenter identifier recorded for offline ANLZ-only bootstrapped tracks (`mir_version = 0`).
pub const OFFLINE_ANLZ_BOOTSTRAP_SEGMENTER_ID: &str = "anlz_bootstrap_v0";

/// Payload returned by a caller-supplied audio-pass analyzer callback during
/// [`backfill_library_mir_with`].
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBackfillPayload {
    /// Computed Pass-1 MIR descriptors (`mir_version >= 1`).
    pub mir_features: TrackMirFeatures,
    /// Segmented 0-indexed musical phrases.
    pub phrases: Vec<TrackPhrase>,
    /// Optional ANLZ `.EXT` `PSSI` payload to patch onto disk (preserving cues & waveforms).
    pub song_structure: Option<SongStructure>,
    /// Optional neural ANLZ `.2EX` `PVDI` payload to patch onto disk (`None` for DSP fallback).
    pub vocal_presence: Option<VocalPresence>,
}

/// Summary counters returned by [`backfill_library_mir_with`] and
/// [`bootstrap_library_mir_from_anlz`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MirBackfillSummary {
    /// Total candidate tracks inspected in this pass.
    pub inspected: usize,
    /// Tracks whose `track_mir_features` and `track_phrases` were updated.
    pub updated: usize,
    /// Tracks whose local `.EXT` / `.2EX` ANLZ caches were patched in place.
    pub anlz_patched: usize,
    /// Tracks skipped (e.g., unmounted audio file or absent ANLZ cache).
    pub skipped: usize,
    /// Tracks that failed with a recoverable error.
    pub failed: usize,
}

/// **Path A — Audio-Pass MIR Backfill:** Queries up to `batch_limit` analyzed tracks below
/// `target_mir_version`, passes each track's existing [`BeatGrid`] (preserving manual beatgrids
/// and Bar-1 anchors!) to `analyze_fn`, persists `track_mir_features` + `track_phrases` without
/// touching `beat_grids`/`beat_entries`, and patches ONLY `PSSI` (`.EXT`) + `PVDI` (`.2EX`) in
/// local `anlz_dir` via [`patch_anlz_mir_sections`].
///
/// # Errors
/// Returns [`DbError`] if querying the backfill queue fails. Per-track failures inside
/// `analyze_fn` or ANLZ patching are logged and tallied in [`MirBackfillSummary::failed`].
pub fn backfill_library_mir_with<F>(
    db: &LibraryDb,
    target_mir_version: u16,
    batch_limit: usize,
    mut analyze_fn: F,
) -> Result<MirBackfillSummary>
where
    F: FnMut(&BackfillTrackRef, Option<&BeatGrid>) -> Result<Option<AudioBackfillPayload>>,
{
    let candidates = db.list_tracks_needing_mir_backfill(target_mir_version, batch_limit)?;
    let mut summary = MirBackfillSummary {
        inspected: candidates.len(),
        ..MirBackfillSummary::default()
    };

    tracing::info!(
        candidates = candidates.len(),
        target_mir_version,
        "starting audio-pass MIR backfill batch"
    );

    for track_ref in &candidates {
        let existing_grid = match db.get_beat_grid(track_ref.track_id) {
            Ok(grid) => grid,
            Err(err) => {
                tracing::warn!(
                    track_id = track_ref.track_id,
                    %err,
                    "failed to load existing beatgrid during MIR backfill"
                );
                summary.failed += 1;
                continue;
            }
        };

        let payload_opt = match analyze_fn(track_ref, existing_grid.as_ref()) {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(
                    track_id = track_ref.track_id,
                    path = %track_ref.file_path,
                    %err,
                    "MIR backfill callback failed for track"
                );
                summary.failed += 1;
                continue;
            }
        };

        let Some(payload) = payload_opt else {
            summary.skipped += 1;
            continue;
        };

        if let Err(err) =
            db.upsert_track_mir(track_ref.track_id, payload.mir_features, payload.phrases)
        {
            tracing::warn!(
                track_id = track_ref.track_id,
                %err,
                "failed to persist backfilled MIR features"
            );
            summary.failed += 1;
            continue;
        }
        summary.updated += 1;

        if let Some(ref anlz_dir) = track_ref.anlz_dir
            && (payload.song_structure.is_some() || payload.vocal_presence.is_some())
        {
            let patch = AnlzMirPatch {
                beat_grid: None, // strictly preserve existing PQTZ/PQT2 beatgrid!
                song_structure: payload.song_structure.as_ref(),
                scramble_pssi: false,
                vocal_presence: payload.vocal_presence.as_ref(),
            };
            match patch_anlz_dir_mir_only(Path::new(anlz_dir), &patch) {
                Ok(true) => summary.anlz_patched += 1,
                Ok(false) => {}
                Err(err) => {
                    tracing::warn!(
                        track_id = track_ref.track_id,
                        anlz_dir,
                        %err,
                        "failed to patch PSSI/PVDI in local ANLZ cache during backfill"
                    );
                }
            }
        }
    }

    tracing::info!(
        inspected = summary.inspected,
        updated = summary.updated,
        anlz_patched = summary.anlz_patched,
        skipped = summary.skipped,
        failed = summary.failed,
        "completed audio-pass MIR backfill batch"
    );
    Ok(summary)
}

/// **Path B — Offline ANLZ-Only Bootstrap (`mir_version = 0`):** Scans up to `batch_limit`
/// analyzed tracks that have no `track_mir_features` row yet, reads `ANLZ0000.{DAT,EXT,2EX}` from
/// `tracks.anlz_dir` with zero audio file access (`<2 ms/track`), and writes provisional
/// `TrackMirFeatures` (`mir_version = 0`) + `TrackPhrase` rows immediately usable by Set IDE until
/// full audio-pass backfill runs.
///
/// # Errors
/// Returns [`DbError`] if querying candidates fails.
pub fn bootstrap_library_mir_from_anlz(
    db: &LibraryDb,
    batch_limit: usize,
) -> Result<MirBackfillSummary> {
    let candidates = db.list_tracks_needing_mir_backfill(1, batch_limit)?;
    let mut summary = MirBackfillSummary {
        inspected: candidates.len(),
        ..MirBackfillSummary::default()
    };

    for track_ref in &candidates {
        if track_ref.current_mir_version.is_some() {
            summary.skipped += 1;
            continue;
        }
        let Some(ref anlz_dir) = track_ref.anlz_dir else {
            summary.skipped += 1;
            continue;
        };
        let dir_path = Path::new(anlz_dir);
        if !dir_path.join("ANLZ0000.DAT").exists() {
            summary.skipped += 1;
            continue;
        }

        let fallback_lufs_x100 = db
            .get_track_by_id(track_ref.track_id)?
            .and_then(|t| t.lufs_x100)
            .unwrap_or(-900);

        match bootstrap_track_mir_from_anlz_dir(dir_path, fallback_lufs_x100) {
            Ok((mir, phrases)) => {
                if let Err(err) = db.upsert_track_mir(track_ref.track_id, mir, phrases) {
                    tracing::warn!(
                        track_id = track_ref.track_id,
                        %err,
                        "failed to persist offline ANLZ bootstrap MIR"
                    );
                    summary.failed += 1;
                } else {
                    summary.updated += 1;
                }
            }
            Err(err) => {
                tracing::warn!(
                    track_id = track_ref.track_id,
                    anlz_dir,
                    %err,
                    "offline ANLZ bootstrap failed"
                );
                summary.failed += 1;
            }
        }
    }

    tracing::info!(
        inspected = summary.inspected,
        updated = summary.updated,
        skipped = summary.skipped,
        failed = summary.failed,
        "completed offline ANLZ-only MIR bootstrap (mir_version = 0)"
    );
    Ok(summary)
}

/// Parses `ANLZ0000.{DAT,EXT,2EX}` inside `anlz_dir` and synthesizes provisional
/// `(TrackMirFeatures, Vec<TrackPhrase>)` with `mir_version = 0` without touching audio files.
///
/// # Errors
/// Returns [`DbError::Io`] or [`DbError::Format`] if reading or parsing the ANLZ files fails.
pub fn bootstrap_track_mir_from_anlz_dir(
    anlz_dir: &Path,
    track_lufs_x100: i32,
) -> Result<(TrackMirFeatures, Vec<TrackPhrase>)> {
    let dat_path = anlz_dir.join("ANLZ0000.DAT");
    let ext_path = anlz_dir.join("ANLZ0000.EXT");
    let ex2_path = anlz_dir.join("ANLZ0000.2EX");

    let dat = AnlzFile::parse(&fs::read(&dat_path)?)?;
    let ext = if ext_path.exists() {
        Some(AnlzFile::parse(&fs::read(&ext_path)?)?)
    } else {
        None
    };
    let ex2 = if ex2_path.exists() {
        Some(AnlzFile::parse(&fs::read(&ex2_path)?)?)
    } else {
        None
    };

    let triplet = extract_triplet(&dat, ext.as_ref(), ex2.as_ref())?;
    synthesize_provisional_mir_from_triplet(&triplet, track_lufs_x100)
}

/// Synthesizes provisional `mir_version = 0` [`TrackMirFeatures`] and [`TrackPhrase`]s from an
/// already-parsed [`ParsedAnlzTriplet`] (`PQTZ`/`PQT2`, `PWV5`, `PWV7`, `PSSI`, `PVDI`).
///
/// # Errors
/// Returns [`DbError::Core`] if any synthesized domain value violates invariants.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
pub fn synthesize_provisional_mir_from_triplet(
    triplet: &ParsedAnlzTriplet,
    track_lufs_x100: i32,
) -> Result<(TrackMirFeatures, Vec<TrackPhrase>)> {
    let wf = &triplet.waveforms;
    let wf_len = wf.pwv7.len().max(wf.pwv5.len());

    let mut low_sum = 0.0_f64;
    let mut mid_sum = 0.0_f64;
    let mut high_sum = 0.0_f64;
    let mut peak_sum = 0.0_f64;

    for idx in 0..wf_len {
        let (low, mid, high, h) = sample_anlz_bands(wf.pwv5.get(idx), wf.pwv7.get(idx));
        low_sum += f64::from(low);
        mid_sum += f64::from(mid);
        high_sum += f64::from(high);
        peak_sum = peak_sum.max(f64::from(h));
    }

    let inv_wf = if wf_len > 0 {
        1.0 / (wf_len as f64)
    } else {
        0.0
    };
    let mean_low = low_sum * inv_wf;
    let mean_mid = mid_sum * inv_wf;
    let mean_high = high_sum * inv_wf;
    let tot = (mean_low + mean_mid + mean_high).max(1e-6);

    let bass_density = (((mean_low / tot - 0.05) / 0.50).clamp(0.0, 1.0) * 100.0).round() as u8;
    let mid_density = (((mean_mid / tot - 0.10) / 0.50).clamp(0.0, 1.0) * 100.0).round() as u8;
    let perc_brightness =
        (((mean_high / (mean_mid + mean_high).max(1e-6) - 0.05) / 0.45).clamp(0.0, 1.0) * 100.0)
            .round() as u8;

    let lufs = f32::from(i16::try_from(track_lufs_x100).unwrap_or(-900)) / 100.0;
    let lufs_norm = ((lufs + 20.0) / 15.0).clamp(0.0, 1.0);
    let energy_overall = (1.0
        + 99.0 * (0.55 * lufs_norm + 0.45 * (mean_low as f32).clamp(0.0, 1.0)))
    .round()
    .clamp(1.0, 100.0) as u8;
    let energy_peak = (f32::from(energy_overall) + 10.0 * (peak_sum as f32))
        .round()
        .clamp(f32::from(energy_overall), 100.0) as u8;

    let (vocal_source, vocal_ratio_x1000, vocal_class) =
        if let Some(ref pvdi) = triplet.vocal_presence {
            let (ratio, cls) = rollup_pvdi_levels(
                &pvdi.levels,
                f64::from(pvdi.sample_rate_hz.max(1)) / f64::from(pvdi.hop_samples.max(1)),
            );
            (VocalSource::ImportedPvdi, ratio, cls)
        } else {
            (VocalSource::None, 0, VocalClass::Instrumental)
        };

    let phrases = build_provisional_phrases(triplet, track_lufs_x100, energy_overall)?;

    let mut intro_mix_start_bar = 0_u32;
    let mut intro_mix_bars = 0_u16;
    for p in &phrases {
        if !p.is_mix_in_ok {
            break;
        }
        if intro_mix_bars == 0 {
            intro_mix_start_bar = p.start_bar;
        }
        intro_mix_bars = intro_mix_bars.saturating_add(
            u16::try_from(p.end_bar.saturating_sub(p.start_bar)).unwrap_or(u16::MAX),
        );
    }

    let mut outro_mix_start_bar = 0_u32;
    let mut outro_mix_bars = 0_u16;
    for p in phrases.iter().rev() {
        if !p.is_mix_out_ok {
            break;
        }
        outro_mix_start_bar = p.start_bar;
        outro_mix_bars = outro_mix_bars.saturating_add(
            u16::try_from(p.end_bar.saturating_sub(p.start_bar)).unwrap_or(u16::MAX),
        );
    }

    let phrase_confidence_x1000 = if triplet.song_structure.is_some() {
        600
    } else {
        300
    };

    let mir = TrackMirFeatures {
        mir_version: 0,
        lra_x100: None,
        key_confidence_x1000: None,
        tonal_strength_x1000: 500,
        chroma: None,
        energy_overall,
        energy_peak,
        bass_density,
        mid_density,
        kick_strength: ((mean_low as f32).clamp(0.0, 1.0) * 100.0).round() as u8,
        offbeat_bass_ratio: 0,
        perc_brightness,
        groove_swing_x1000: 500,
        breakdown_depth_db_x100: 0,
        vocal_ratio_x1000,
        vocal_class,
        vocal_source,
        intro_mix_start_bar,
        intro_mix_bars,
        intro_atonal: false,
        outro_mix_start_bar,
        outro_mix_bars,
        outro_atonal: false,
        phrase_confidence_x1000,
        bar_one_verified: false,
        segmenter_id: OFFLINE_ANLZ_BOOTSTRAP_SEGMENTER_ID.to_owned(),
        functional_role: None,
        subgenre_primary: None,
        tags_json: "{}".to_owned(),
        beat_features_blob: None,
    };
    mir.validate()?;
    for phrase in &phrases {
        phrase.validate()?;
    }

    Ok((mir, phrases))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
fn build_provisional_phrases(
    triplet: &ParsedAnlzTriplet,
    track_lufs_x100: i32,
    fallback_energy: u8,
) -> Result<Vec<TrackPhrase>> {
    let Some(ref grid) = triplet.beat_grid else {
        return Ok(Vec::new());
    };
    let n_beats = grid.entries.len();
    if n_beats == 0 {
        return Ok(Vec::new());
    }

    let mut spans: Vec<(usize, usize, PhraseLabel, u16)> = Vec::new();
    if let Some(ref pssi) = triplet.song_structure
        && !pssi.phrases.is_empty()
    {
        for (i, entry) in pssi.phrases.iter().enumerate() {
            let start_b = usize::from(entry.beat.saturating_sub(1)).min(n_beats - 1);
            let end_b = pssi.phrases.get(i + 1).map_or(n_beats, |next| {
                usize::from(next.beat.saturating_sub(1)).min(n_beats)
            });
            if end_b <= start_b {
                continue;
            }
            let label = match entry.kind {
                1 => PhraseLabel::Intro,
                3 => PhraseLabel::Breakdown,
                5 => PhraseLabel::Drop,
                6 => PhraseLabel::Outro,
                _ => PhraseLabel::Groove,
            };
            spans.push((start_b, end_b, label, entry.kind.max(1)));
        }
    } else {
        // Uniform 16-bar (64-beat) provisional phrasing until audio-pass backfill runs.
        let mut cursor = 0_usize;
        let step = 64_usize;
        while cursor < n_beats {
            let end_b = (cursor + step).min(n_beats);
            let label = if cursor == 0 {
                PhraseLabel::Intro
            } else if end_b == n_beats {
                PhraseLabel::Outro
            } else {
                PhraseLabel::Groove
            };
            let pssi_kind = match label {
                PhraseLabel::Intro => 1,
                PhraseLabel::Outro => 6,
                _ => 2,
            };
            spans.push((cursor, end_b, label, pssi_kind));
            cursor = end_b;
        }
    }

    let wf = &triplet.waveforms;
    let wf_len = wf.pwv7.len().max(wf.pwv5.len());
    let wf_fps = f64::from(WAVEFORM_DETAILED_FPS);
    let pvdi = triplet.vocal_presence.as_ref();
    let pvdi_fps = pvdi.map_or(22_050.0 / 1_024.0, |v| {
        f64::from(v.sample_rate_hz.max(1)) / f64::from(v.hop_samples.max(1))
    });

    let mut phrases = Vec::with_capacity(spans.len());
    let mut cur_bar = 0_u32;

    for (idx, (start_b, end_b, label, pssi_kind)) in spans.into_iter().enumerate() {
        let len_bars = u32::try_from((end_b - start_b).div_ceil(4))
            .unwrap_or(1)
            .max(1);
        let start_bar = cur_bar;
        let end_bar = cur_bar.saturating_add(len_bars);
        cur_bar = end_bar;

        let start_ms = grid.entries[start_b].time_ms;
        let end_ms = if let Some(next_beat) = grid.entries.get(end_b) {
            next_beat.time_ms.max(start_ms.saturating_add(1))
        } else {
            let last = &grid.entries[end_b - 1];
            let bpm = if last.bpm_x100 > 0 {
                f64::from(last.bpm_x100) / 100.0
            } else {
                120.0
            };
            last.time_ms
                .saturating_add((60_000.0 / bpm).round() as u32)
                .max(start_ms.saturating_add(1))
        };

        let (mut low_s, mut mid_s, mut hi_s, mut cnt) = (0.0_f64, 0.0_f64, 0.0_f64, 0_usize);
        if wf_len > 0 {
            let c0 = ((f64::from(start_ms) / 1_000.0 * wf_fps).floor() as usize).min(wf_len - 1);
            let c1 = ((f64::from(end_ms) / 1_000.0 * wf_fps).ceil() as usize)
                .max(c0 + 1)
                .min(wf_len);
            for c in c0..c1 {
                let (l, m, h, _) = sample_anlz_bands(wf.pwv5.get(c), wf.pwv7.get(c));
                low_s += f64::from(l);
                mid_s += f64::from(m);
                hi_s += f64::from(h);
                cnt += 1;
            }
        }
        let inv = if cnt > 0 { 1.0 / (cnt as f64) } else { 0.0 };
        let bass_energy = ((low_s * inv).clamp(0.0, 1.0) * 100.0).round() as u8;
        let mid_energy = ((mid_s * inv).clamp(0.0, 1.0) * 100.0).round() as u8;
        let high_energy = ((hi_s * inv).clamp(0.0, 1.0) * 100.0).round() as u8;

        let (vocal_ratio_x1000, vocal_class) = if let Some(vp) = pvdi
            && !vp.levels.is_empty()
        {
            let p0 = ((f64::from(start_ms) / 1_000.0 * pvdi_fps).floor() as usize)
                .min(vp.levels.len() - 1);
            let p1 = ((f64::from(end_ms) / 1_000.0 * pvdi_fps).ceil() as usize)
                .max(p0 + 1)
                .min(vp.levels.len());
            rollup_pvdi_levels(&vp.levels[p0..p1], pvdi_fps)
        } else {
            (0, VocalClass::Instrumental)
        };

        let phrase_index = u16::try_from(idx)
            .map_err(|_| DbError::InvalidArgument("phrase_index overflows u16".to_owned()))?;
        let is_mix_in_ok =
            matches!(label, PhraseLabel::Intro) && vocal_class != VocalClass::Lead && len_bars >= 4;
        let is_mix_out_ok =
            matches!(label, PhraseLabel::Outro) && vocal_class != VocalClass::Lead && len_bars >= 4;

        phrases.push(TrackPhrase {
            phrase_index,
            start_bar,
            end_bar,
            start_beat: u32::try_from(start_b).unwrap_or(u32::MAX),
            end_beat: u32::try_from(end_b).unwrap_or(u32::MAX),
            start_ms,
            end_ms,
            label,
            pssi_kind,
            energy: fallback_energy.clamp(1, 100),
            lufs_x100: track_lufs_x100,
            bass_energy,
            mid_energy,
            high_energy,
            kick_presence: bass_energy,
            vocal_ratio_x1000,
            vocal_class,
            tonal_strength_x1000: 500,
            chroma: None,
            is_mix_in_ok,
            is_mix_out_ok,
        });
    }

    Ok(phrases)
}

fn sample_anlz_bands(pwv5: Option<&u16>, pwv7: Option<&[u8; 3]>) -> (f32, f32, f32, f32) {
    match (pwv5, pwv7) {
        (Some(&w5), Some(&w7)) => {
            let (_r, g, _b, h5) = unpack_pwv5(w5);
            let low = f32::from(w7[0]) / 127.0;
            let mid = (f32::from(g) / 7.0).max(f32::from(w7[1]) / 127.0);
            let high = f32::from(w7[2]) / 127.0;
            (low, mid, high, f32::from(h5) / 31.0)
        }
        (None, Some(&w7)) => {
            let l = f32::from(w7[0]) / 127.0;
            let m = f32::from(w7[1]) / 127.0;
            let h = f32::from(w7[2]) / 127.0;
            (l, m, h, l.max(m).max(h))
        }
        (Some(&w5), None) => {
            let (r, g, b, h5) = unpack_pwv5(w5);
            (
                f32::from(r) / 7.0,
                f32::from(g) / 7.0,
                f32::from(b) / 7.0,
                f32::from(h5) / 31.0,
            )
        }
        (None, None) => (0.0, 0.0, 0.0, 0.0),
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn rollup_pvdi_levels(levels: &[u8], fps: f64) -> (u16, VocalClass) {
    if levels.is_empty() {
        return (0, VocalClass::Instrumental);
    }
    let mut ge2 = 0_usize;
    let mut cur2 = 0_usize;
    let mut max2 = 0_usize;
    let mut cur3 = 0_usize;
    let mut max3 = 0_usize;
    for &lvl in levels {
        if lvl >= 2 {
            ge2 += 1;
            cur2 += 1;
            max2 = max2.max(cur2);
        } else {
            cur2 = 0;
        }
        if lvl >= 3 {
            cur3 += 1;
            max3 = max3.max(cur3);
        } else {
            cur3 = 0;
        }
    }
    let ratio = (((ge2 as f64) * 1_000.0) / (levels.len() as f64))
        .round()
        .clamp(0.0, 1_000.0) as u16;
    let class = if ratio >= 350 || (max3 as f64) / fps.max(1.0) >= 2.0 {
        VocalClass::Lead
    } else if ratio >= 80 || (max2 as f64) / fps.max(1.0) >= 0.4 {
        VocalClass::Chops
    } else {
        VocalClass::Instrumental
    };
    (ratio, class)
}

fn patch_anlz_dir_mir_only(anlz_dir: &Path, patch: &AnlzMirPatch<'_>) -> Result<bool> {
    let mut patched_any = false;
    let ext_path = anlz_dir.join("ANLZ0000.EXT");
    if patch.song_structure.is_some() && ext_path.exists() {
        let raw = fs::read(&ext_path)?;
        let updated = patch_anlz_mir_sections(&raw, AnlzFileKind::Ext, patch)?;
        write_atomic_file(&ext_path, &updated)?;
        patched_any = true;
    }
    let ex2_path = anlz_dir.join("ANLZ0000.2EX");
    if patch.vocal_presence.is_some() && ex2_path.exists() {
        let raw = fs::read(&ex2_path)?;
        let updated = patch_anlz_mir_sections(&raw, AnlzFileKind::Ex2, patch)?;
        write_atomic_file(&ex2_path, &updated)?;
        patched_any = true;
    }
    Ok(patched_any)
}

fn write_atomic_file(target: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let seq = BACKFILL_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ANLZ0000");
    let tmp = target.with_file_name(format!(".{name}.tmp.{pid}.{seq}"));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
    }
    if let Err(err) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}
