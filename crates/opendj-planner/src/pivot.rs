//! Instant `<20 ms` 5-lane next-track Vibe-Pivot explorer (`propose_next_tracks`).
//!
//! Evaluates all 5 parallel musical lanes (`Maintain`, `PivotSoulfulDeep`, `PivotTechnoPeak`,
//! `EnergyLift`, `BreatherReset`) by combining Dual-Mode BPM/Key compatibility (`compat.rs`),
//! asymmetric `outro(A) <-> intro(B)` semantic similarity (`SemanticScorer`), and MIR acoustic
//! descriptors (`vocal_class`, `perc_brightness`, `bass_density`, `kick_strength`,
//! `energy_overall`, `functional_role`).

use std::collections::HashSet;
use std::fmt;
use std::str::FromStr;
use std::time::Instant;

use opendj_core::{FunctionalRole, MusicalKey, TrackId, VocalClass, energy_100_to_1_10};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tracing::info;

use crate::catalog::{CatalogTrack, PlannerCatalog, SemanticScorer, sanitize_similarity};
use crate::compat::{
    DualModeEval, PitchMode, evaluate_dual_mode, repitch_semitone_and_cents, shift_key_semitones,
};
use crate::error::{PlannerError, Result};
use crate::profile::StyleProfile;

/// Default number of ranked candidates returned per pivot lane (`5`).
pub const DEFAULT_PIVOT_TOP_N: usize = 5;

/// Candidate count threshold above which base candidate evaluation fans out across Rayon threads.
const PIVOT_RAYON_THRESHOLD: usize = 512;

/// Canonical 5-lane Vibe-Pivot musical direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PivotLane {
    /// Stay locked in the current vibe, subgenre, energy, and BPM groove.
    Maintain,
    /// Shift warmer, soulful, vocal-rich, or softer in percussion brightness.
    PivotSoulfulDeep,
    /// Shift darker, harder-hitting kick, denser bass, and driving percussion.
    PivotTechnoPeak,
    /// Lift floor energy by `+8..+20` into a peak weapon or high-impact drop.
    EnergyLift,
    /// Drop energy by `-10..-25` into a clean breakdown breather reset.
    BreatherReset,
}

impl PivotLane {
    /// All 5 canonical pivot lanes in deterministic UI display order.
    pub const ALL: [Self; 5] = [
        Self::Maintain,
        Self::PivotSoulfulDeep,
        Self::PivotTechnoPeak,
        Self::EnergyLift,
        Self::BreatherReset,
    ];

    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Maintain => "maintain",
            Self::PivotSoulfulDeep => "pivot_soulful_deep",
            Self::PivotTechnoPeak => "pivot_techno_peak",
            Self::EnergyLift => "energy_lift",
            Self::BreatherReset => "breather_reset",
        }
    }

    /// Returns a concise DJ UI lane label.
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Maintain => "Maintain Groove",
            Self::PivotSoulfulDeep => "Pivot -> Soulful / Deep",
            Self::PivotTechnoPeak => "Pivot -> Techno / Peak",
            Self::EnergyLift => "Energy Lift (+8..+20)",
            Self::BreatherReset => "Breather / Reset (-10..-25)",
        }
    }
}

impl fmt::Display for PivotLane {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PivotLane {
    type Err = PlannerError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "maintain" => Ok(Self::Maintain),
            "pivot_soulful_deep" => Ok(Self::PivotSoulfulDeep),
            "pivot_techno_peak" => Ok(Self::PivotTechnoPeak),
            "energy_lift" => Ok(Self::EnergyLift),
            "breather_reset" => Ok(Self::BreatherReset),
            _ => Err(PlannerError::InvalidEnumValue {
                kind: "PivotLane",
                value: s.to_owned(),
            }),
        }
    }
}

/// Request options for [`propose_next_tracks`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PivotRequest {
    /// Active playback BPM on the outgoing deck (defaults to `current.bpm`).
    #[serde(default)]
    pub active_bpm: Option<f32>,
    /// Whether Key Lock (Master Tempo) is active on the outgoing deck (default `true`).
    pub current_key_lock: bool,
    /// Tracks already played in this session/set (excluded from all lanes).
    #[serde(default)]
    pub played_tracks: Vec<TrackId>,
    /// Interned artist IDs recently played (soft-cooled down to encourage artist diversity).
    #[serde(default)]
    pub recent_artist_ids: Vec<u32>,
    /// Maximum candidates returned per lane (defaults to `5`).
    pub top_n_per_lane: usize,
    /// Optional override for incoming Key Lock OFF evaluation.
    #[serde(default)]
    pub allow_key_lock_off: Option<bool>,
}

impl Default for PivotRequest {
    fn default() -> Self {
        Self {
            active_bpm: None,
            current_key_lock: true,
            played_tracks: Vec::new(),
            recent_artist_ids: Vec::new(),
            top_n_per_lane: DEFAULT_PIVOT_TOP_N,
            allow_key_lock_off: None,
        }
    }
}

/// Single ranked next-track suggestion within one [`PivotLane`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PivotCandidate {
    /// Portable track UUID.
    pub track_uuid: TrackId,
    /// Optional local SQLite row ID for hydrated UI decks.
    #[serde(default)]
    pub track_id: Option<i64>,
    /// Lane this candidate was scored for.
    pub lane: PivotLane,
    /// Final blended ranking score in `[0.0, 1.0]`.
    pub total_score: f32,
    /// Underlying dual-mode BPM/Key/harmonic compatibility score in `[0.0, 1.0]`.
    pub compat_score: f32,
    /// Optional asymmetric `outro(current) <-> intro(candidate)` semantic similarity.
    pub outro_intro_similarity: Option<f32>,
    /// Lane-specific MIR acoustic fit score in `[0.0, 1.0]`.
    pub lane_fit_score: f32,
    /// Full dual-mode compatibility evaluation (`KeyLockOn` vs `KeyLockOff`).
    pub dual_mode: DualModeEval,
    /// Concise deterministic DJ reason tags explaining why this track fits the lane.
    pub reason_tags: Vec<String>,
}

/// Top ranked candidates for a single [`PivotLane`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PivotLaneResult {
    /// Lane identifier.
    pub lane: PivotLane,
    /// Human-readable lane label.
    pub label: String,
    /// Ranked candidates sorted descending by `total_score`.
    pub candidates: Vec<PivotCandidate>,
}

/// Complete 5-lane response returned by [`propose_next_tracks`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PivotProposals {
    /// Outgoing track UUID.
    pub current_track: TrackId,
    /// Active playback BPM used for evaluation.
    pub active_bpm: f32,
    /// Effective sounding Camelot key of the outgoing deck (`"?"` if unknown).
    pub effective_camelot: String,
    /// All 5 parallel lanes in [`PivotLane::ALL`] order.
    pub lanes: Vec<PivotLaneResult>,
    /// Wall-clock execution latency in microseconds.
    pub elapsed_us: u64,
}

impl PivotProposals {
    /// Looks up the result for a specific [`PivotLane`].
    #[must_use]
    pub fn lane(&self, lane: PivotLane) -> Option<&PivotLaneResult> {
        self.lanes.iter().find(|l| l.lane == lane)
    }
}

/// Evaluates all 5 parallel Vibe-Pivot lanes against `catalog` in `<20 ms` (typically `<2 ms`
/// on 10k+ track catalogs), returning top `request.top_n_per_lane` tracks per lane with concise
/// deterministic reason tags.
///
/// # Errors
/// Returns [`PlannerError::InvalidBpm`] if `active_bpm` or `current.bpm` is invalid, or
/// [`PlannerError::InvalidStyleProfile`] if `style` fails validation.
#[allow(clippy::too_many_lines)]
pub fn propose_next_tracks(
    catalog: &PlannerCatalog,
    current: &CatalogTrack,
    request: &PivotRequest,
    style: &StyleProfile,
    scorer: &dyn SemanticScorer,
) -> Result<PivotProposals> {
    let started = Instant::now();
    style.validate()?;

    let active_bpm = request.active_bpm.unwrap_or(current.bpm);
    if !current.bpm.is_finite() || current.bpm <= 0.0 {
        return Err(PlannerError::InvalidBpm {
            bpm: current.bpm,
            reason: "current track BPM must be finite and > 0".to_owned(),
        });
    }
    if !active_bpm.is_finite() || active_bpm <= 0.0 {
        return Err(PlannerError::InvalidBpm {
            bpm: active_bpm,
            reason: "active_bpm must be finite and > 0".to_owned(),
        });
    }

    let current_eff_key = if request.current_key_lock {
        current.key
    } else {
        let ratio = f64::from(active_bpm) / f64::from(current.bpm);
        let (semitones, _) = repitch_semitone_and_cents(ratio);
        current.key.map(|k| shift_key_semitones(k, semitones))
    };

    let mut eff_style = style.clone();
    if let Some(allow_kl_off) = request.allow_key_lock_off {
        eff_style.compatibility.tempo_policy.allow_key_lock_off_snap = allow_kl_off;
    }

    let top_n = request.top_n_per_lane.max(1);
    let mut excluded_uuids: HashSet<TrackId> =
        HashSet::with_capacity(request.played_tracks.len() + 1);
    excluded_uuids.insert(current.track_uuid);
    for &uuid in &request.played_tracks {
        excluded_uuids.insert(uuid);
    }

    let mut recent_artists: HashSet<u32> =
        HashSet::with_capacity(request.recent_artist_ids.len() + 1);
    for &aid in &request.recent_artist_ids {
        if aid != 0 {
            recent_artists.insert(aid);
        }
    }
    if current.artist_id != 0 {
        recent_artists.insert(current.artist_id);
    }

    // 1. O(log N) BPM-window prefilter (or full catalog when style permits tempo resets).
    let candidate_indices = collect_bpm_window_indices(catalog, active_bpm, &eff_style);

    // 2. Single-pass Dual-Mode + outro(A)<->intro(B) similarity evaluation shared across all 5 lanes.
    let current_view = current.as_compat_view();
    let base_target_energy = energy_100_to_1_10(current.energy_overall);
    let current_subgenre_lower = current
        .subgenre_primary
        .as_deref()
        .map(str::to_ascii_lowercase);

    let eval_candidate = |idx: usize| -> Option<EvaluatedBaseCandidate> {
        let cand = catalog.get(idx)?;
        if excluded_uuids.contains(&cand.track_uuid) {
            return None;
        }
        let to_view = cand.as_compat_view();
        let dual = evaluate_dual_mode(
            &current_view,
            active_bpm,
            current_eff_key,
            &to_view,
            active_bpm,
            base_target_energy,
            &eff_style.compatibility,
            &eff_style.genre.allowed_modes,
        );
        if !dual.best.feasible {
            return None;
        }
        let sem_sim = sanitize_similarity(
            scorer.outro_to_intro_similarity(current.track_uuid, cand.track_uuid),
        );
        let artist_cooled = cand.artist_id != 0 && recent_artists.contains(&cand.artist_id);
        Some(EvaluatedBaseCandidate {
            catalog_idx: idx,
            dual,
            sem_sim,
            artist_cooled,
        })
    };

    let evaluated: Vec<EvaluatedBaseCandidate> = if candidate_indices.len() >= PIVOT_RAYON_THRESHOLD
    {
        candidate_indices
            .par_iter()
            .filter_map(|&idx| eval_candidate(idx))
            .collect()
    } else {
        candidate_indices
            .iter()
            .filter_map(|&idx| eval_candidate(idx))
            .collect()
    };

    let any_has_sem = evaluated.iter().any(|item| item.sem_sim.is_some());

    // 3. Evaluate all 5 musical lanes in parallel.
    let lanes: Vec<PivotLaneResult> = PivotLane::ALL
        .par_iter()
        .map(|&lane| {
            let mut top: Vec<(usize, f32, f32)> = Vec::with_capacity(top_n + 1);
            for (eval_pos, item) in evaluated.iter().enumerate() {
                let cand = &catalog.tracks()[item.catalog_idx];
                let lane_fit = compute_lane_fit(
                    lane,
                    current,
                    current_subgenre_lower.as_deref(),
                    cand,
                    item.sem_sim,
                );
                let compat_base = item.dual.best.total_score;
                let base_sem_weight = match lane {
                    PivotLane::Maintain => 0.24,
                    PivotLane::PivotSoulfulDeep | PivotLane::PivotTechnoPeak => 0.20,
                    PivotLane::EnergyLift | PivotLane::BreatherReset => 0.14,
                };
                let lane_weight = match lane {
                    PivotLane::Maintain => 0.36,
                    PivotLane::PivotSoulfulDeep | PivotLane::PivotTechnoPeak => 0.44,
                    PivotLane::EnergyLift | PivotLane::BreatherReset => 0.48,
                };
                let (sem_weight, sem_component) = if any_has_sem {
                    (base_sem_weight, item.sem_sim.unwrap_or(0.50))
                } else {
                    (0.0, 0.0)
                };
                let compat_weight = 1.0 - sem_weight - lane_weight;

                let mut total = compat_weight * compat_base
                    + sem_weight * sem_component
                    + lane_weight * lane_fit;
                if item.artist_cooled {
                    total *= 0.80;
                }
                let total = total.clamp(0.0, 1.0);

                insert_top_n_pivot(
                    &mut top,
                    (eval_pos, total, lane_fit),
                    top_n,
                    catalog,
                    &evaluated,
                );
            }

            top.sort_by(|a, b| {
                b.1.total_cmp(&a.1).then_with(|| {
                    let ua = catalog.tracks()[evaluated[a.0].catalog_idx].track_uuid;
                    let ub = catalog.tracks()[evaluated[b.0].catalog_idx].track_uuid;
                    ua.cmp(&ub)
                })
            });

            let candidates: Vec<PivotCandidate> = top
                .into_iter()
                .map(|(eval_pos, total_score, lane_fit_score)| {
                    let item = &evaluated[eval_pos];
                    let cand = &catalog.tracks()[item.catalog_idx];
                    let reason_tags = build_reason_tags(
                        lane,
                        current,
                        current_eff_key,
                        cand,
                        &item.dual,
                        item.sem_sim,
                    );
                    PivotCandidate {
                        track_uuid: cand.track_uuid,
                        track_id: cand.track_id,
                        lane,
                        total_score,
                        compat_score: item.dual.best.total_score,
                        outro_intro_similarity: item.sem_sim,
                        lane_fit_score,
                        dual_mode: item.dual.clone(),
                        reason_tags,
                    }
                })
                .collect();

            PivotLaneResult {
                lane,
                label: lane.display_label().to_owned(),
                candidates,
            }
        })
        .collect();

    let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let effective_camelot =
        current_eff_key.map_or_else(|| "?".to_owned(), |k| k.camelot().to_owned());

    info!(
        current = %current.track_uuid,
        active_bpm,
        effective_camelot = %effective_camelot,
        catalog_tracks = catalog.len(),
        bpm_window_candidates = candidate_indices.len(),
        feasible_candidates = evaluated.len(),
        elapsed_us,
        "computed 5-lane vibe-pivot proposals"
    );

    Ok(PivotProposals {
        current_track: current.track_uuid,
        active_bpm,
        effective_camelot,
        lanes,
        elapsed_us,
    })
}

struct EvaluatedBaseCandidate {
    catalog_idx: usize,
    dual: DualModeEval,
    sem_sim: Option<f32>,
    artist_cooled: bool,
}

fn collect_bpm_window_indices(
    catalog: &PlannerCatalog,
    active_bpm: f32,
    style: &StyleProfile,
) -> Vec<usize> {
    let tp = &style.compatibility.tempo_policy;
    if !tp.tempo_reset_modes.is_empty() {
        return (0..catalog.len()).collect();
    }

    let max_pct = if tp.allow_key_lock_off_snap {
        tp.max_beatmatch_pct.max(tp.max_key_lock_off_pct)
    } else {
        tp.max_beatmatch_pct
    };
    let factor = 1.0 + max_pct + 0.002;
    let lo = active_bpm / factor;
    let hi = active_bpm * factor;

    let mut out = Vec::new();
    for meta in catalog.hot_bpm_range(lo, hi) {
        out.push(meta.catalog_idx as usize);
    }

    if tp.allow_half_double_time {
        let mut seen: HashSet<usize> = out.iter().copied().collect();
        for (h_lo, h_hi) in [(lo * 0.5, hi * 0.5), (lo * 2.0, hi * 2.0)] {
            for meta in catalog.hot_bpm_range(h_lo, h_hi) {
                let idx = meta.catalog_idx as usize;
                if seen.insert(idx) {
                    out.push(idx);
                }
            }
        }
    }

    out
}

#[allow(clippy::too_many_lines)]
fn compute_lane_fit(
    lane: PivotLane,
    current: &CatalogTrack,
    current_subgenre_lower: Option<&str>,
    cand: &CatalogTrack,
    sem_sim: Option<f32>,
) -> f32 {
    let e_curr = f32::from(current.energy_overall.clamp(1, 100));
    let e_cand = f32::from(cand.energy_overall.clamp(1, 100));
    let e_delta = e_cand - e_curr;

    let kick_norm = f32::from(cand.kick_strength) / 100.0;
    let bass_norm = f32::from(cand.bass_density) / 100.0;
    let mid_norm = f32::from(cand.mid_density) / 100.0;
    let perc_norm = f32::from(cand.perc_brightness) / 100.0;

    match lane {
        PivotLane::Maintain => {
            let energy_close = gaussian_proximity(e_delta, 0.0, 9.0);
            let kick_close = gaussian_proximity(
                f32::from(cand.kick_strength),
                f32::from(current.kick_strength),
                22.0,
            );
            let perc_close = gaussian_proximity(
                f32::from(cand.perc_brightness),
                f32::from(current.perc_brightness),
                22.0,
            );
            let bass_close = gaussian_proximity(
                f32::from(cand.bass_density),
                f32::from(current.bass_density),
                22.0,
            );
            let subgenre_score = match (current_subgenre_lower, cand.subgenre_primary.as_deref()) {
                (Some(a), Some(b)) if b.eq_ignore_ascii_case(a) => 1.0,
                _ => 0.35,
            };
            let role_score = if cand.functional_role == current.functional_role
                || cand.functional_role == Some(FunctionalRole::Roller)
            {
                1.0
            } else {
                0.50
            };
            let sim_component = sem_sim.unwrap_or(0.50);
            (0.30 * energy_close
                + 0.15 * kick_close
                + 0.15 * perc_close
                + 0.12 * bass_close
                + 0.12 * subgenre_score
                + 0.08 * role_score
                + 0.08 * sim_component)
                .clamp(0.0, 1.0)
        }
        PivotLane::PivotSoulfulDeep => {
            // Warmer, soulful, vocal-friendly, lower percussion brightness (non-saturating weights sum to 1.0).
            let warmth = 1.0 - perc_norm;
            let softer_kick = (1.0 - (kick_norm - 0.50).max(0.0) * 1.4).clamp(0.0, 1.0);
            let energy_fit = gaussian_proximity(e_delta, -4.0, 14.0);
            let vocal_fit = match (current.vocal_class, cand.vocal_class) {
                (_, VocalClass::Chops) => 0.95,
                (VocalClass::Lead, VocalClass::Lead) => 0.45,
                (_, VocalClass::Lead) => 0.90,
                (_, VocalClass::Instrumental) => 0.40 + 0.35 * mid_norm,
            };
            let tag_score = if matches_any_keyword(
                cand,
                &[
                    "soulful", "deep", "vocal", "afro", "melodic", "organic", "disco", "warm",
                ],
            ) {
                1.0
            } else {
                0.20
            };
            (0.24 * warmth
                + 0.24 * vocal_fit
                + 0.14 * energy_fit
                + 0.12 * softer_kick
                + 0.12 * mid_norm
                + 0.14 * tag_score)
                .clamp(0.0, 1.0)
        }
        PivotLane::PivotTechnoPeak => {
            // Darker, harder kick, dense bass, driving percussion, instrumental/chops focus.
            let energy_fit = gaussian_proximity(e_delta, 9.0, 14.0);
            let vocal_fit = match cand.vocal_class {
                VocalClass::Instrumental => 1.0,
                VocalClass::Chops => 0.78,
                VocalClass::Lead => 0.25,
            };
            let role_score = match cand.functional_role {
                Some(FunctionalRole::PeakWeapon) => 1.0,
                Some(FunctionalRole::Roller) => 0.75,
                _ => 0.35,
            };
            let tag_score = if matches_any_keyword(
                cand,
                &[
                    "techno", "dark", "peak", "driving", "acid", "hard", "minimal", "tech",
                ],
            ) {
                1.0
            } else {
                0.20
            };
            (0.23 * kick_norm
                + 0.18 * bass_norm
                + 0.15 * perc_norm
                + 0.12 * vocal_fit
                + 0.12 * energy_fit
                + 0.08 * role_score
                + 0.12 * tag_score)
                .clamp(0.0, 1.0)
        }
        PivotLane::EnergyLift => {
            // Target +8..+20 energy lift (centered at +14) + PeakWeapon / high energy_peak.
            let target_delta = if e_curr >= 88.0 {
                (100.0 - e_curr).max(4.0)
            } else {
                14.0
            };
            let energy_lift_fit = if (8.0..=20.0).contains(&e_delta) {
                0.85 + 0.15 * gaussian_proximity(e_delta, target_delta, 6.0)
            } else if e_delta >= 4.0 {
                0.60 * gaussian_proximity(e_delta, target_delta, 10.0)
            } else {
                0.10 * gaussian_proximity(e_delta, target_delta, 12.0)
            };
            let peak_norm = f32::from(cand.energy_peak.clamp(1, 100)) / 100.0;
            let role_score = match cand.functional_role {
                Some(FunctionalRole::PeakWeapon) => 1.0,
                Some(FunctionalRole::Roller) => 0.55,
                Some(FunctionalRole::Breather) => 0.0,
                _ => 0.35,
            };
            (0.52 * energy_lift_fit + 0.18 * peak_norm + 0.14 * kick_norm + 0.16 * role_score)
                .clamp(0.0, 1.0)
        }
        PivotLane::BreatherReset => {
            // Target -10..-25 energy drop (centered at -16) + Breather/Opener role + softer drive.
            let target_delta = if e_curr <= 25.0 {
                -(e_curr - 10.0).max(4.0)
            } else {
                -16.0
            };
            let breather_fit = if (-25.0..=-10.0).contains(&e_delta) {
                0.85 + 0.15 * gaussian_proximity(e_delta, target_delta, 7.0)
            } else if e_delta <= -5.0 {
                0.60 * gaussian_proximity(e_delta, target_delta, 10.0)
            } else {
                0.10 * gaussian_proximity(e_delta, target_delta, 12.0)
            };
            let softness = 0.5 * (1.0 - kick_norm) + 0.5 * (1.0 - perc_norm);
            let mix_headroom = if cand.intro_mix_bars >= 16 {
                1.0
            } else if cand.intro_mix_bars >= 8 {
                0.70
            } else {
                0.30
            };
            let role_score = match cand.functional_role {
                Some(FunctionalRole::Breather) => 1.0,
                Some(FunctionalRole::Opener) => 0.72,
                Some(FunctionalRole::PeakWeapon) => 0.0,
                _ => 0.40,
            };
            (0.48 * breather_fit + 0.22 * softness + 0.10 * mix_headroom + 0.20 * role_score)
                .clamp(0.0, 1.0)
        }
    }
}

fn gaussian_proximity(value: f32, target: f32, sigma: f32) -> f32 {
    if sigma <= f32::EPSILON {
        return 1.0;
    }
    let z = (value - target) / sigma;
    (-0.5 * z * z).exp().clamp(0.0, 1.0)
}

fn matches_any_keyword(track: &CatalogTrack, keywords: &[&str]) -> bool {
    if let Some(sub) = track.subgenre_primary.as_deref() {
        let lower = sub.to_ascii_lowercase();
        if keywords.iter().any(|kw| lower.contains(kw)) {
            return true;
        }
    }
    track.tags.iter().any(|tag| {
        let lower = tag.to_ascii_lowercase();
        keywords.iter().any(|kw| lower.contains(kw))
    })
}

fn insert_top_n_pivot(
    top: &mut Vec<(usize, f32, f32)>,
    candidate: (usize, f32, f32),
    top_n: usize,
    catalog: &PlannerCatalog,
    evaluated: &[EvaluatedBaseCandidate],
) {
    if top.len() < top_n {
        top.push(candidate);
        return;
    }
    let mut worst_pos = 0_usize;
    let mut worst_score = top[0].1;
    let mut worst_uuid = catalog.tracks()[evaluated[top[0].0].catalog_idx].track_uuid;
    for (idx, item) in top.iter().enumerate().skip(1) {
        let item_uuid = catalog.tracks()[evaluated[item.0].catalog_idx].track_uuid;
        if item.1 < worst_score
            || ((item.1 - worst_score).abs() <= f32::EPSILON && item_uuid > worst_uuid)
        {
            worst_score = item.1;
            worst_uuid = item_uuid;
            worst_pos = idx;
        }
    }
    let cand_uuid = catalog.tracks()[evaluated[candidate.0].catalog_idx].track_uuid;
    if candidate.1 > worst_score
        || ((candidate.1 - worst_score).abs() <= f32::EPSILON && cand_uuid < worst_uuid)
    {
        top[worst_pos] = candidate;
    }
}

fn build_reason_tags(
    lane: PivotLane,
    current: &CatalogTrack,
    current_eff_key: Option<MusicalKey>,
    cand: &CatalogTrack,
    dual: &DualModeEval,
    sem_sim: Option<f32>,
) -> Vec<String> {
    let mut tags = Vec::with_capacity(4);

    // 1. Harmonic / Key Lock tag
    match (
        current_eff_key,
        dual.best.effective_key,
        dual.best.pitch_mode,
    ) {
        (_, Some(to_k), PitchMode::KeyLockOff { detune_cents, .. }) => {
            #[allow(clippy::cast_possible_truncation)]
            let cents = detune_cents.round() as i32;
            tags.push(format!("Key Lock OFF -> {} ({cents:+}c)", to_k.camelot()));
        }
        (Some(from_k), Some(to_k), PitchMode::KeyLockOn) => {
            tags.push(format!(
                "{} -> {} ({})",
                from_k.camelot(),
                to_k.camelot(),
                dual.best.harmonic_relation
            ));
        }
        _ => {
            tags.push(format!("{:.1} BPM match", dual.best.target_bpm));
        }
    }

    // 2. Asymmetric outro(A) <-> intro(B) semantic vector tag
    if let Some(sim) = sem_sim {
        tags.push(format!("Outro<->Intro {sim:.2}"));
    }

    // 3. Lane-specific MIR acoustic rationale tag
    let e_delta = i32::from(cand.energy_overall) - i32::from(current.energy_overall);
    match lane {
        PivotLane::Maintain => {
            tags.push(format!("Groove Lock ({e_delta:+}E)"));
        }
        PivotLane::PivotSoulfulDeep => {
            if cand.vocal_class == VocalClass::Instrumental {
                tags.push(format!("Deep Warmth (Perc {})", cand.perc_brightness));
            } else {
                tags.push(format!("Warm {} Vocal", cand.vocal_class));
            }
        }
        PivotLane::PivotTechnoPeak => {
            tags.push(format!(
                "Driving Kick {} / Bass {}",
                cand.kick_strength, cand.bass_density
            ));
        }
        PivotLane::EnergyLift => {
            if cand.functional_role == Some(FunctionalRole::PeakWeapon) {
                tags.push(format!("Peak Weapon ({e_delta:+}E)"));
            } else {
                tags.push(format!("Energy Lift ({e_delta:+}E)"));
            }
        }
        PivotLane::BreatherReset => {
            if cand.functional_role == Some(FunctionalRole::Breather) {
                tags.push(format!("Breather Reset ({e_delta:+}E)"));
            } else {
                tags.push(format!("Tension Reset ({e_delta:+}E)"));
            }
        }
    }

    tags
}
