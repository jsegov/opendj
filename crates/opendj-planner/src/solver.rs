//! Dynamic-duration Rayon Beam/DP set-arc solver (`solve_set_arc`) and pluggable
//! [`StyleProfile`] registry (`resolve_style_profile`).
//!
//! Supports arbitrary set lengths (`SetLengthTarget::DurationMinutes` from 30m to 8h+ or exact
//! `SetLengthTarget::TrackCount`), per-act [`StyleProfile`] overrides, 3-slot pinned-slot
//! lookahead steering, O(1) interned artist cooldown, diversity pruning, and real Phase-1
//! [`crate::recipe::TransitionRecipe`] compilation and [`crate::lint::lint_transition`] verification on every
//! planned transition edge.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use opendj_core::{FunctionalRole, MusicalKey, energy_100_to_1_10};
use rayon::prelude::*;
use tracing::{debug, info};
use uuid::Uuid;

use crate::catalog::{
    CatalogTrack, PlannerCatalog, SemanticScorer, TrackHotMeta, sanitize_similarity,
};
use crate::compat::{
    DualModeEval, PitchMode, evaluate_dual_mode, score_camelot_pair, shift_key_semitones,
};
use crate::error::{PlannerError, Result};
use crate::ir::{
    ArcActSpec, ArcSpec, PlannedTransition, SetLengthTarget, SetPlan, SetSlot, TransitionLintReport,
};
use crate::lint::{TransitionLintInput, apply_lint_repair, lint_transition};
use crate::profile::{LintSeverity, StyleProfile};
use crate::recipe::{compile_transition_recipe, propose_default_recipes};

/// Default beam width (`B = 64`).
pub const DEFAULT_BEAM_WIDTH: usize = 64;

/// Default per-state candidate prefilter count (`K = 50`).
pub const DEFAULT_PREFILTER_K: usize = 50;

/// Default lookahead horizon for pinned-slot steering (`3` slots).
pub const DEFAULT_LOOKAHEAD_SLOTS: usize = 3;

/// Default maximum surviving beam states sharing the same parent prefix (`4`).
pub const DEFAULT_DIVERSITY_MAX_PER_PREFIX: usize = 4;

/// Default catalog size above which Rayon parallel expansion is engaged.
pub const DEFAULT_RAYON_PARALLEL_THRESHOLD: usize = 256;

/// Number of key buckets in per-slot Stage-A candidate pools (`24` Camelot keys + `1` unknown/atonal).
const KEY_BUCKET_COUNT: usize = 25;

/// Index of the unknown/atonal bucket inside a per-slot candidate pool.
const UNKNOWN_ATONAL_BUCKET: usize = 24;

/// Maximum top tracks retained per Camelot key bucket in Stage-A prefiltering for large catalogs.
const PER_KEY_BUCKET_CAP: usize = 20;

/// Maximum BPM step (in BPM) allowed when gliding a track's outgoing tempo toward the arc contour
/// between consecutive transitions.
const MAX_GLIDE_STEP_BPM: f32 = 3.0;

/// Configuration parameters for [`solve_set_arc`].
#[derive(Debug, Clone)]
pub struct SolverConfig {
    /// Beam search width `B` (default `64`).
    pub beam_width: usize,
    /// Number of prefiltered candidates `K` evaluated per beam state per slot (default `50`).
    pub prefilter_k: usize,
    /// Number of slots ahead of a pinned slot where BPM/energy/harmonic steering engages (default `3`).
    pub lookahead_slots: usize,
    /// Maximum surviving states sharing the same parent beam prefix during pruning (default `4`).
    pub diversity_max_per_prefix: usize,
    /// Optional custom [`StyleProfile`] definitions consulted before built-in profiles.
    pub custom_profiles: Vec<StyleProfile>,
    /// Minimum catalog size before dispatching Rayon parallel workers (default `256`).
    pub rayon_parallel_threshold: usize,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            beam_width: DEFAULT_BEAM_WIDTH,
            prefilter_k: DEFAULT_PREFILTER_K,
            lookahead_slots: DEFAULT_LOOKAHEAD_SLOTS,
            diversity_max_per_prefix: DEFAULT_DIVERSITY_MAX_PER_PREFIX,
            custom_profiles: Vec::new(),
            rayon_parallel_threshold: DEFAULT_RAYON_PARALLEL_THRESHOLD,
        }
    }
}

/// Resolves a [`StyleProfile`] by identifier, checking `custom_profiles` first and falling back
/// to all 6 built-in profiles (`house_marathon`, `tech_house_club`, `progressive_festival`,
/// `open_format`, `hiphop_quickmix`, `dnb_roller`).
///
/// Validates the resolved profile before returning it.
///
/// # Errors
/// Returns [`PlannerError::UnknownStyleProfile`] if `profile_id` is not registered, or
/// [`PlannerError::InvalidStyleProfile`] if a matching custom profile fails validation.
pub fn resolve_style_profile(
    profile_id: &str,
    custom_profiles: &[StyleProfile],
) -> Result<StyleProfile> {
    if let Some(custom) = custom_profiles.iter().find(|p| p.id == profile_id) {
        custom.validate()?;
        return Ok(custom.clone());
    }
    let builtin = StyleProfile::builtin_by_id(profile_id)
        .ok_or_else(|| PlannerError::UnknownStyleProfile(profile_id.to_owned()))?;
    builtin.validate()?;
    Ok(builtin)
}

/// Solves a dynamic-duration or exact-count DJ [`SetPlan`] over `catalog` using Rayon-accelerated
/// Beam/DP search, per-act [`StyleProfile`] overrides, 3-slot pinned-slot lookahead steering,
/// interned O(1) artist cooldown, and real Phase-1 recipe compilation & transition linting.
///
/// # Errors
/// Returns:
/// - [`PlannerError::InvalidArcSpec`] if `arc` fails validation or pinned slots exceed target length.
/// - [`PlannerError::UnknownStyleProfile`] / [`PlannerError::InvalidStyleProfile`] if any base or
///   per-act style profile cannot be resolved.
/// - [`PlannerError::CatalogError`] if the catalog is empty or a pinned track UUID is missing.
/// - [`PlannerError::SolverFailed`] if no valid track sequence can be assembled.
#[allow(clippy::too_many_lines)]
pub fn solve_set_arc(
    catalog: &PlannerCatalog,
    arc: &ArcSpec,
    config: &SolverConfig,
    scorer: &dyn SemanticScorer,
) -> Result<SetPlan> {
    let started = Instant::now();
    arc.validate()?;

    if catalog.is_empty() {
        return Err(PlannerError::CatalogError(
            "cannot solve set arc against an empty catalog".to_owned(),
        ));
    }

    let beam_width = config.beam_width.max(1);
    let prefilter_k = config.prefilter_k.max(1);
    let diversity_cap = config.diversity_max_per_prefix.max(1);

    // 1. Resolve base and per-act effective StyleProfiles.
    let base_style = apply_arc_policy_overlay(
        resolve_style_profile(&arc.style_profile_id, &config.custom_profiles)?,
        arc,
    );
    let mut act_styles = Vec::with_capacity(arc.acts.len());
    for act in &arc.acts {
        let raw = match act.style_profile_id.as_deref() {
            Some(id) => resolve_style_profile(id, &config.custom_profiles)?,
            None => base_style.clone(),
        };
        act_styles.push(apply_arc_policy_overlay(raw, arc));
    }

    // 2. Determine dynamic target slot count.
    let (target_slots, target_total_sec) = compute_target_slots(catalog, arc, &act_styles)?;

    // 3. Validate and index pinned slots + seed tracks.
    let mut pinned_by_slot: HashMap<usize, usize> = HashMap::with_capacity(arc.pinned_slots.len());
    let mut reserved_pinned: HashSet<u32> = HashSet::with_capacity(arc.pinned_slots.len());
    for pin in &arc.pinned_slots {
        let slot_idx = pin.slot_index as usize;
        if slot_idx >= target_slots {
            return Err(PlannerError::InvalidArcSpec(format!(
                "pinned slot_index {slot_idx} is out of bounds for resolved slot count {target_slots}"
            )));
        }
        let track_idx = catalog.index_of(pin.track_uuid).ok_or_else(|| {
            PlannerError::CatalogError(format!(
                "pinned track {} at slot {slot_idx} not found in catalog",
                pin.track_uuid
            ))
        })?;
        pinned_by_slot.insert(slot_idx, track_idx);
        reserved_pinned.insert(u32::try_from(track_idx).unwrap_or(u32::MAX));
    }

    let seed_indices: HashSet<u32> = arc
        .seed_track_uuids
        .iter()
        .filter_map(|uuid| catalog.index_of(*uuid))
        .map(|idx| u32::try_from(idx).unwrap_or(u32::MAX))
        .collect();

    // 4. Build per-slot targets (act mapping, interpolated BPM/energy, pinned-slot lookahead).
    let slot_targets = build_slot_targets(
        catalog,
        arc,
        &act_styles,
        target_slots,
        &pinned_by_slot,
        config.lookahead_slots,
    );

    // 5. Precompute per-act vibe-tag & prompt query affinities once per act (not per slot).
    let act_affinities = precompute_act_affinities(catalog, &arc.acts, scorer, config);

    // 6. Stage A: Build per-slot key-bucketed candidate pools (parallelized across slots via Rayon).
    let use_rayon = catalog.len() >= config.rayon_parallel_threshold;
    let slot_pools: Vec<SlotCandidatePool> = if use_rayon && target_slots >= 4 {
        slot_targets
            .par_iter()
            .map(|target| {
                build_slot_pool(
                    catalog,
                    target,
                    &act_styles[target.act_index],
                    &act_affinities[target.act_index],
                    &seed_indices,
                    &reserved_pinned,
                )
            })
            .collect()
    } else {
        slot_targets
            .iter()
            .map(|target| {
                build_slot_pool(
                    catalog,
                    target,
                    &act_styles[target.act_index],
                    &act_affinities[target.act_index],
                    &seed_indices,
                    &reserved_pinned,
                )
            })
            .collect()
    };

    // 7. Stage B: Beam / DP forward expansion across `0..target_slots`.
    let cooldown = arc.artist_cooldown_slots as usize;
    let mut beam = init_beam_slot_zero(
        catalog,
        &slot_targets[0],
        &slot_pools[0],
        &act_styles[slot_targets[0].act_index],
        &seed_indices,
        beam_width,
    )?;

    for slot_idx in 1..target_slots {
        let target = &slot_targets[slot_idx];
        let pool = &slot_pools[slot_idx];
        let edge_style = &act_styles[target.act_index];

        let next_candidates: Vec<ExpandedCandidate> = if let Some(pinned_idx) = target.pinned_track
        {
            expand_pinned_slot(catalog, &beam, target, pinned_idx, edge_style, scorer)
        } else if use_rayon && beam.len() >= 8 {
            beam.par_iter()
                .enumerate()
                .flat_map_iter(|(parent_idx, state)| {
                    expand_state_for_slot(
                        catalog,
                        parent_idx,
                        state,
                        target,
                        pool,
                        edge_style,
                        scorer,
                        cooldown,
                        prefilter_k,
                        &reserved_pinned,
                        &seed_indices,
                    )
                })
                .collect()
        } else {
            beam.iter()
                .enumerate()
                .flat_map(|(parent_idx, state)| {
                    expand_state_for_slot(
                        catalog,
                        parent_idx,
                        state,
                        target,
                        pool,
                        edge_style,
                        scorer,
                        cooldown,
                        prefilter_k,
                        &reserved_pinned,
                        &seed_indices,
                    )
                })
                .collect()
        };

        if next_candidates.is_empty() {
            return Err(PlannerError::SolverFailed(format!(
                "no candidate tracks available at slot {slot_idx} (catalog size {})",
                catalog.len()
            )));
        }

        beam = prune_beam(
            catalog,
            &beam,
            next_candidates,
            beam_width,
            diversity_cap,
            target.pinned_track.is_some(),
        );
    }

    let winner = beam.into_iter().next().ok_or_else(|| {
        PlannerError::SolverFailed("beam search produced no surviving path".to_owned())
    })?;

    // 8. Stage C: Materialize SetPlan slots, clock-controlled mix bars, Phase-1 recipes & lints.
    let plan = materialize_set_plan(
        catalog,
        arc,
        &act_styles,
        &slot_targets,
        &winner,
        target_total_sec,
    )?;

    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    info!(
        plan_id = %plan.id,
        style = %plan.style_profile_id,
        catalog_tracks = catalog.len(),
        slots = plan.slots.len(),
        total_duration_sec = plan.total_duration_sec,
        lint_errors = plan.lint_errors,
        lint_warnings = plan.lint_warnings,
        beam_width,
        prefilter_k,
        elapsed_ms = format_args!("{elapsed_ms:.2}"),
        "solved dynamic set-arc plan"
    );

    Ok(plan)
}

#[derive(Debug, Clone)]
struct SlotTarget {
    slot_index: usize,
    act_index: usize,
    target_bpm: f32,
    target_energy: u8,
    bpm_window_lo: f32,
    bpm_window_hi: f32,
    pinned_track: Option<usize>,
    lookahead_pin: Option<LookaheadPinTarget>,
}

#[derive(Debug, Clone, Copy)]
struct LookaheadPinTarget {
    track_idx: usize,
    distance: usize,
    alpha: f32,
    bpm: f32,
    energy: u8,
    key: Option<MusicalKey>,
}

#[derive(Debug, Clone, Copy)]
struct ScoredPoolEntry {
    catalog_idx: u32,
    slot_affinity: f32,
}

#[derive(Debug, Clone)]
struct SlotCandidatePool {
    buckets: [Vec<ScoredPoolEntry>; KEY_BUCKET_COUNT],
}

#[derive(Debug, Clone)]
struct ActAffinityCache {
    /// Optional per-catalog-index bonus in `[0.0, 1.0]` combining vibe tags and query similarity.
    scores: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
struct BeamState {
    path_tracks: Vec<u32>,
    path_artists: Vec<u32>,
    path_bpms: Vec<f32>,
    path_key_locks: Vec<bool>,
    path_eff_keys: Vec<Option<MusicalKey>>,
    path_compat_scores: Vec<f32>,
    eff_bpm: f32,
    eff_key: Option<MusicalKey>,
    cumulative_score: f32,
}

#[derive(Debug, Clone, Copy)]
struct ExpandedCandidate {
    parent_idx: usize,
    track_idx: u32,
    artist_id: u32,
    play_bpm: f32,
    exit_bpm: f32,
    key_lock: bool,
    eff_key: Option<MusicalKey>,
    edge_compat: f32,
    total_score: f32,
    feasible: bool,
}

fn apply_arc_policy_overlay(mut style: StyleProfile, arc: &ArcSpec) -> StyleProfile {
    style.compatibility.tempo_policy.allow_key_lock_off_snap =
        style.compatibility.tempo_policy.allow_key_lock_off_snap && arc.allow_key_lock_off;
    style.compatibility.tempo_policy.max_beatmatch_pct = style
        .compatibility
        .tempo_policy
        .max_beatmatch_pct
        .min(arc.max_bpm_drift_pct);
    style
        .lint_profile
        .e005_pitch_or_detune_limit
        .max_key_lock_on_pct = style
        .lint_profile
        .e005_pitch_or_detune_limit
        .max_key_lock_on_pct
        .min(arc.max_bpm_drift_pct);
    style
}

fn compute_target_slots(
    catalog: &PlannerCatalog,
    arc: &ArcSpec,
    act_styles: &[StyleProfile],
) -> Result<(usize, Option<u32>)> {
    let min_slots_for_pins = arc
        .pinned_slots
        .iter()
        .map(|p| (p.slot_index as usize).saturating_add(1))
        .max()
        .unwrap_or(1);

    match arc.length_target {
        SetLengthTarget::TrackCount(count) => {
            let n = count as usize;
            if n > catalog.len() {
                return Err(PlannerError::SolverFailed(format!(
                    "requested track_count {n} exceeds catalog size {}",
                    catalog.len()
                )));
            }
            Ok((n, None))
        }
        SetLengthTarget::DurationMinutes(mins) => {
            let target_sec = mins.saturating_mul(60);
            let frac_sum: f32 = arc.acts.iter().map(|a| a.fraction).sum::<f32>().max(1e-6);

            let mut weighted_sec_per_track = 0.0_f32;
            for (act, style) in arc.acts.iter().zip(act_styles.iter()) {
                let weight = act.fraction / frac_sum;
                let (min_tph, max_tph) = style.genre.target_tracks_per_hour;
                let avg_tph = f32::midpoint(min_tph, max_tph).max(1.0);
                let base_sec = 3_600.0 / avg_tph;

                let mid_bpm = f32::midpoint(act.target_bpm_min, act.target_bpm_max).max(60.0);
                let overlap_sec =
                    f32::from(style.genre.default_overlap_bars) * 4.0 * 60.0 / mid_bpm;
                let min_sec = 3_600.0 / max_tph.max(avg_tph);
                let max_sec = 3_600.0 / min_tph.max(1.0);
                let adjusted = (base_sec - 0.35 * overlap_sec).clamp(min_sec, max_sec);
                weighted_sec_per_track += weight * adjusted;
            }

            // Cap average played duration against the catalog's actual playable track lengths so
            // short tracks still achieve the requested duration cleanly.
            let sample_playable = estimate_catalog_mean_playable_sec(catalog, act_styles);
            let effective_sec_per_track =
                weighted_sec_per_track.min(sample_playable * 0.92).max(45.0);

            #[allow(clippy::cast_precision_loss)]
            let raw_slots = (target_sec as f32 / effective_sec_per_track).round();
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let mut target_slots = (raw_slots.max(1.0) as usize).max(min_slots_for_pins);
            if target_slots > catalog.len() {
                target_slots = catalog.len();
            }
            if target_slots < min_slots_for_pins {
                return Err(PlannerError::SolverFailed(format!(
                    "catalog has only {} tracks, insufficient for pinned slot index {}",
                    catalog.len(),
                    min_slots_for_pins.saturating_sub(1)
                )));
            }
            Ok((target_slots, Some(target_sec)))
        }
    }
}

fn estimate_catalog_mean_playable_sec(
    catalog: &PlannerCatalog,
    act_styles: &[StyleProfile],
) -> f32 {
    let default_overlap_bars = act_styles
        .first()
        .map_or(16_u16, |s| u16::from(s.genre.default_overlap_bars));
    let all = catalog.all_hot_meta();
    if all.is_empty() {
        return 240.0;
    }
    let step = (all.len() / 512).max(1);
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for meta in all.iter().step_by(step) {
        let bpm = if meta.bpm.is_finite() && meta.bpm > 30.0 {
            meta.bpm
        } else {
            125.0
        };
        let overlap_sec = f64::from(default_overlap_bars) * 4.0 * 60.0 / f64::from(bpm);
        let playable = (f64::from(meta.duration_sec) - overlap_sec * 0.5).max(45.0);
        sum += playable;
        count += 1;
    }
    if count == 0 {
        240.0
    } else {
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        {
            (sum / (count as f64)) as f32
        }
    }
}

fn build_slot_targets(
    catalog: &PlannerCatalog,
    arc: &ArcSpec,
    act_styles: &[StyleProfile],
    target_slots: usize,
    pinned_by_slot: &HashMap<usize, usize>,
    lookahead_slots: usize,
) -> Vec<SlotTarget> {
    let frac_sum: f32 = arc.acts.iter().map(|a| a.fraction).sum::<f32>().max(1e-6);
    let mut cumulative_bounds = Vec::with_capacity(arc.acts.len());
    let mut acc = 0.0_f32;
    for act in &arc.acts {
        let start = acc;
        acc += act.fraction / frac_sum;
        cumulative_bounds.push((start, acc));
    }
    if let Some(last) = cumulative_bounds.last_mut() {
        last.1 = 1.0001;
    }

    let mut targets = Vec::with_capacity(target_slots);
    #[allow(clippy::cast_precision_loss)]
    let denom = target_slots.max(1) as f32;

    for slot_index in 0..target_slots {
        #[allow(clippy::cast_precision_loss)]
        let progress = (slot_index as f32 + 0.5) / denom;
        let act_index = cumulative_bounds
            .iter()
            .position(|&(lo, hi)| progress >= lo && progress < hi)
            .unwrap_or_else(|| arc.acts.len().saturating_sub(1));
        let (lo, hi) = cumulative_bounds[act_index];
        let act_t = if (hi - lo) > 1e-5 {
            ((progress - lo) / (hi - lo)).clamp(0.0, 1.0)
        } else {
            0.5
        };

        let act = &arc.acts[act_index];
        let style = &act_styles[act_index];
        let mut target_bpm = act.bpm_at(act_t);
        let mut target_energy = act.energy_at(act_t);

        let pinned_track = pinned_by_slot.get(&slot_index).copied();
        if let Some(pin_idx) = pinned_track
            && let Some(track) = catalog.get(pin_idx)
        {
            target_bpm = track.bpm;
            target_energy = track.energy_overall.clamp(1, 100);
        }

        // 3-slot lookahead steering toward nearest upcoming pinned slot.
        let mut lookahead_pin = None;
        if pinned_track.is_none() && lookahead_slots > 0 {
            for dist in 1..=lookahead_slots {
                let ahead = slot_index + dist;
                if let Some(&pin_idx) = pinned_by_slot.get(&ahead)
                    && let Some(pin_track) = catalog.get(pin_idx)
                {
                    #[allow(clippy::cast_precision_loss)]
                    let alpha = 1.0 - (dist as f32) / ((lookahead_slots + 1) as f32);
                    target_bpm += (pin_track.bpm - target_bpm) * alpha;
                    let e_curr = f32::from(target_energy);
                    let e_pin = f32::from(pin_track.energy_overall.clamp(1, 100));
                    let e_steered = (e_curr + (e_pin - e_curr) * alpha)
                        .round()
                        .clamp(1.0, 100.0);
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    {
                        target_energy = e_steered as u8;
                    }
                    lookahead_pin = Some(LookaheadPinTarget {
                        track_idx: pin_idx,
                        distance: dist,
                        alpha,
                        bpm: pin_track.bpm,
                        energy: pin_track.energy_overall.clamp(1, 100),
                        key: pin_track.key,
                    });
                    break;
                }
            }
        }

        let max_pct = style
            .compatibility
            .tempo_policy
            .max_beatmatch_pct
            .max(style.compatibility.tempo_policy.max_key_lock_off_pct)
            + 0.04;
        let base_lo = act
            .target_bpm_min
            .min(target_bpm)
            .min(style.genre.bpm_band.0);
        let base_hi = act
            .target_bpm_max
            .max(target_bpm)
            .max(style.genre.bpm_band.1);
        let bpm_window_lo = (base_lo / (1.0 + max_pct)).max(40.0);
        let bpm_window_hi = base_hi * (1.0 + max_pct);

        targets.push(SlotTarget {
            slot_index,
            act_index,
            target_bpm,
            target_energy,
            bpm_window_lo,
            bpm_window_hi,
            pinned_track,
            lookahead_pin,
        });
    }

    targets
}

fn precompute_act_affinities(
    catalog: &PlannerCatalog,
    acts: &[ArcActSpec],
    scorer: &dyn SemanticScorer,
    config: &SolverConfig,
) -> Vec<ActAffinityCache> {
    let use_rayon = catalog.len() >= config.rayon_parallel_threshold;
    acts.iter()
        .map(|act| {
            let has_tags = !act.vibe_tags.is_empty();
            let prompt = act.vibe_prompt.as_deref().filter(|p| !p.trim().is_empty());
            if !has_tags && prompt.is_none() {
                return ActAffinityCache { scores: None };
            }

            let lowered_tags: Vec<String> = act
                .vibe_tags
                .iter()
                .map(|t| t.trim().to_ascii_lowercase())
                .filter(|t| !t.is_empty())
                .collect();

            let score_one = |track: &CatalogTrack| -> f32 {
                let tag_score = if lowered_tags.is_empty() {
                    0.0
                } else {
                    compute_tag_affinity(track, &lowered_tags)
                };
                let query_score = prompt
                    .and_then(|q| sanitize_similarity(scorer.query_similarity(q, track.track_uuid)))
                    .unwrap_or(0.0);
                match (!lowered_tags.is_empty(), prompt.is_some()) {
                    (true, true) => 0.45 * tag_score + 0.55 * query_score,
                    (true, false) => tag_score,
                    (false, true) => query_score,
                    (false, false) => 0.0,
                }
            };

            let act_scores: Vec<f32> = if use_rayon {
                catalog.tracks().par_iter().map(score_one).collect()
            } else {
                catalog.tracks().iter().map(score_one).collect()
            };

            ActAffinityCache {
                scores: Some(act_scores),
            }
        })
        .collect()
}

fn compute_tag_affinity(track: &CatalogTrack, lowered_tags: &[String]) -> f32 {
    if lowered_tags.is_empty() {
        return 0.0;
    }
    let subgenre = track
        .subgenre_primary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let has_any_genre_metadata =
        subgenre.is_some() || track.tags.iter().any(|t| !t.trim().is_empty());

    let mut hits = 0_u32;
    for needle in lowered_tags {
        let matched = subgenre.as_deref().is_some_and(|s| s.contains(needle))
            || track
                .tags
                .iter()
                .any(|t| t.to_ascii_lowercase().contains(needle));
        if matched {
            hits += 1;
        }
    }

    if hits > 0 {
        #[allow(clippy::cast_precision_loss)]
        let coverage = (hits as f32 / lowered_tags.len() as f32).clamp(0.0, 1.0);
        // OR-semantics: matching ANY target genre/vibe tag scores strongly (0.80..=1.00).
        0.80 + 0.20 * coverage
    } else if !has_any_genre_metadata {
        // Untagged tracks remain neutral so unannotated gems can still surface without outscoring
        // explicit genre matches.
        0.25
    } else {
        // Explicit genre/tag mismatch (e.g. Trance / Big Room / Reggaeton in a Tech House act).
        -1.0
    }
}

fn build_slot_pool(
    catalog: &PlannerCatalog,
    target: &SlotTarget,
    style: &StyleProfile,
    act_affinity: &ActAffinityCache,
    seed_indices: &HashSet<u32>,
    reserved_pinned: &HashSet<u32>,
) -> SlotCandidatePool {
    let mut buckets: [Vec<ScoredPoolEntry>; KEY_BUCKET_COUNT] = std::array::from_fn(|_| Vec::new());

    if target.pinned_track.is_some() {
        return SlotCandidatePool { buckets };
    }

    let allow_reset = !style
        .compatibility
        .tempo_policy
        .tempo_reset_modes
        .is_empty();
    let allow_half_double = style.compatibility.tempo_policy.allow_half_double_time;
    let keep_all = catalog.len() <= 512;

    let mut slices: Vec<&[TrackHotMeta]> = Vec::with_capacity(3);
    if allow_reset || keep_all {
        slices.push(catalog.all_hot_meta());
    } else {
        slices.push(catalog.hot_bpm_range(target.bpm_window_lo, target.bpm_window_hi));
        if allow_half_double {
            slices.push(
                catalog.hot_bpm_range(target.bpm_window_lo * 0.5, target.bpm_window_hi * 0.5),
            );
            slices.push(
                catalog.hot_bpm_range(target.bpm_window_lo * 2.0, target.bpm_window_hi * 2.0),
            );
        }
    }

    // Fallback to full catalog if the narrow BPM slice is empty.
    if slices.iter().all(|s| s.is_empty()) {
        slices.clear();
        slices.push(catalog.all_hot_meta());
    }

    let target_e = f32::from(target.target_energy);
    let cap = if keep_all {
        usize::MAX
    } else {
        PER_KEY_BUCKET_CAP
    };

    for slice in slices {
        for meta in slice {
            if reserved_pinned.contains(&meta.catalog_idx) {
                continue;
            }
            let bpm_dist = normalized_bpm_distance(meta.bpm, target.target_bpm, allow_half_double);
            let bpm_score = (1.0 - (bpm_dist / 0.12).min(1.0)).max(0.0);
            let energy_diff = (f32::from(meta.energy_overall) - target_e).abs();
            let energy_score = (1.0 - (energy_diff / 40.0).min(1.0)).max(0.0);
            let vibe_bonus = act_affinity
                .scores
                .as_ref()
                .and_then(|s| s.get(meta.catalog_idx as usize))
                .copied()
                .unwrap_or(0.0);
            let seed_bonus = if seed_indices.contains(&meta.catalog_idx) {
                0.15
            } else {
                0.0
            };
            let role_bonus =
                slot_role_affinity(target.slot_index, meta.role(), target.target_energy);

            let slot_affinity = if act_affinity.scores.is_some() {
                0.26 * bpm_score
                    + 0.22 * energy_score
                    + 0.46 * vibe_bonus
                    + 0.06 * role_bonus
                    + seed_bonus
            } else {
                0.38 * bpm_score
                    + 0.34 * energy_score
                    + 0.18 * vibe_bonus
                    + 0.10 * role_bonus
                    + seed_bonus
            };

            let bucket_idx = if meta.is_intro_atonal() || meta.is_outro_atonal() {
                UNKNOWN_ATONAL_BUCKET
            } else if (meta.key_idx as usize) < 24 {
                meta.key_idx as usize
            } else {
                UNKNOWN_ATONAL_BUCKET
            };

            let entry = ScoredPoolEntry {
                catalog_idx: meta.catalog_idx,
                slot_affinity,
            };

            insert_top_k_entry(&mut buckets[bucket_idx], entry, cap);
            // Also keep atonal tracks accessible in their native key bucket if key is known.
            if bucket_idx == UNKNOWN_ATONAL_BUCKET && (meta.key_idx as usize) < 24 {
                insert_top_k_entry(&mut buckets[meta.key_idx as usize], entry, cap);
            }
        }
    }

    for bucket in &mut buckets {
        bucket.sort_by(|a, b| {
            b.slot_affinity
                .total_cmp(&a.slot_affinity)
                .then_with(|| a.catalog_idx.cmp(&b.catalog_idx))
        });
    }

    SlotCandidatePool { buckets }
}

fn insert_top_k_entry(bucket: &mut Vec<ScoredPoolEntry>, entry: ScoredPoolEntry, cap: usize) {
    if bucket.len() < cap {
        bucket.push(entry);
        return;
    }
    // Find current worst entry in `bucket` (cap <= 20, linear scan is ~15 ns in L1 cache).
    let mut worst_pos = 0_usize;
    let mut worst_score = bucket[0].slot_affinity;
    for (idx, item) in bucket.iter().enumerate().skip(1) {
        if item.slot_affinity < worst_score {
            worst_score = item.slot_affinity;
            worst_pos = idx;
        }
    }
    if entry.slot_affinity > worst_score {
        bucket[worst_pos] = entry;
    }
}

fn normalized_bpm_distance(track_bpm: f32, target_bpm: f32, allow_half_double: bool) -> f32 {
    if !track_bpm.is_finite() || track_bpm <= 0.0 || !target_bpm.is_finite() || target_bpm <= 0.0 {
        return 1.0;
    }
    let mut best = ((target_bpm / track_bpm) - 1.0).abs();
    if allow_half_double {
        best = best
            .min(((target_bpm / (track_bpm * 0.5)) - 1.0).abs())
            .min(((target_bpm / (track_bpm * 2.0)) - 1.0).abs());
    }
    best
}

const fn slot_role_affinity(
    slot_index: usize,
    role: Option<FunctionalRole>,
    target_energy: u8,
) -> f32 {
    match (slot_index, role) {
        (0, Some(FunctionalRole::Opener)) => 1.0,
        (0, Some(FunctionalRole::Roller | FunctionalRole::Bridge)) => 0.80,
        (_, Some(FunctionalRole::PeakWeapon)) if target_energy >= 80 => 1.0,
        (_, Some(FunctionalRole::Breather)) if target_energy <= 55 => 0.95,
        (_, Some(FunctionalRole::Roller | FunctionalRole::Bridge)) => 0.85,
        (_, Some(_)) => 0.70,
        (_, None) => 0.75,
    }
}

fn init_beam_slot_zero(
    catalog: &PlannerCatalog,
    target: &SlotTarget,
    pool: &SlotCandidatePool,
    style: &StyleProfile,
    seed_indices: &HashSet<u32>,
    beam_width: usize,
) -> Result<Vec<BeamState>> {
    if let Some(pin_idx) = target.pinned_track {
        let track = catalog
            .get(pin_idx)
            .ok_or_else(|| PlannerError::CatalogError("missing pinned slot 0 track".to_owned()))?;
        let compact = u32::try_from(pin_idx).unwrap_or(u32::MAX);
        return Ok(vec![BeamState {
            path_tracks: vec![compact],
            path_artists: vec![track.artist_id],
            path_bpms: vec![track.bpm],
            path_key_locks: vec![true],
            path_eff_keys: vec![track.key],
            path_compat_scores: Vec::new(),
            eff_bpm: track.bpm,
            eff_key: track.key,
            cumulative_score: 1.0,
        }]);
    }

    let mut all_openers: Vec<(u32, f32)> = Vec::new();
    let mut seen: HashSet<u32> = HashSet::new();
    for bucket in &pool.buckets {
        for entry in bucket {
            if seen.insert(entry.catalog_idx) {
                let mut score = entry.slot_affinity;
                if let Some(track) = catalog.get(entry.catalog_idx as usize) {
                    if let Some(pin) = target.lookahead_pin {
                        score += lookahead_bonus(track, track.key, pin);
                    }
                    if seed_indices.contains(&entry.catalog_idx) {
                        score += 0.12;
                    }
                }
                all_openers.push((entry.catalog_idx, score));
            }
        }
    }

    all_openers.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut beam = Vec::with_capacity(beam_width.min(all_openers.len()));
    let mut seen_artists: HashSet<u32> = HashSet::new();
    for &(idx, score) in &all_openers {
        if beam.len() >= beam_width {
            break;
        }
        let Some(track) = catalog.get(idx as usize) else {
            continue;
        };
        // Diversify initial beam across artists when plenty of openers exist.
        if all_openers.len() > beam_width * 2
            && track.artist_id != 0
            && !seen_artists.insert(track.artist_id)
        {
            continue;
        }
        let max_pct = style.compatibility.tempo_policy.max_beatmatch_pct;
        let play_bpm = target.target_bpm.clamp(
            track.bpm * (1.0 - max_pct * 0.5),
            track.bpm * (1.0 + max_pct * 0.5),
        );
        beam.push(BeamState {
            path_tracks: vec![idx],
            path_artists: vec![track.artist_id],
            path_bpms: vec![play_bpm],
            path_key_locks: vec![true],
            path_eff_keys: vec![track.key],
            path_compat_scores: Vec::new(),
            eff_bpm: play_bpm,
            eff_key: track.key,
            cumulative_score: score,
        });
    }

    if beam.is_empty() {
        return Err(PlannerError::SolverFailed(
            "no opener tracks found for slot 0".to_owned(),
        ));
    }

    Ok(beam)
}

fn expand_pinned_slot(
    catalog: &PlannerCatalog,
    beam: &[BeamState],
    target: &SlotTarget,
    pinned_idx: usize,
    style: &StyleProfile,
    scorer: &dyn SemanticScorer,
) -> Vec<ExpandedCandidate> {
    let Some(to_track) = catalog.get(pinned_idx) else {
        return Vec::new();
    };
    let to_view = to_track.as_compat_view();
    let compact_to = u32::try_from(pinned_idx).unwrap_or(u32::MAX);
    let target_e_1_10 = energy_100_to_1_10(target.target_energy);

    let mut out = Vec::with_capacity(beam.len());
    for (parent_idx, state) in beam.iter().enumerate() {
        let Some(&from_idx) = state.path_tracks.last() else {
            continue;
        };
        let Some(from_track) = catalog.get(from_idx as usize) else {
            continue;
        };
        let from_view = from_track.as_compat_view();
        let eval = evaluate_dual_mode(
            &from_view,
            state.eff_bpm,
            state.eff_key,
            &to_view,
            state.eff_bpm,
            target_e_1_10,
            &style.compatibility,
            &style.genre.allowed_modes,
        );
        let sem_sim = sanitize_similarity(
            scorer.outro_to_intro_similarity(from_track.track_uuid, to_track.track_uuid),
        );
        let edge_score = blend_eval_with_semantic(&eval, sem_sim, style);
        let key_lock = matches!(eval.best.pitch_mode, PitchMode::KeyLockOn);
        let eff_key = eval.best.effective_key.or(to_track.key);
        let feasible_bonus = if eval.best.feasible { 1.0 } else { -2.0 };

        out.push(ExpandedCandidate {
            parent_idx,
            track_idx: compact_to,
            artist_id: to_track.artist_id,
            play_bpm: to_track.bpm,
            exit_bpm: to_track.bpm,
            key_lock,
            eff_key,
            edge_compat: edge_score,
            total_score: state.cumulative_score + edge_score + feasible_bonus,
            feasible: eval.best.feasible,
        });
    }
    out
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn expand_state_for_slot(
    catalog: &PlannerCatalog,
    parent_idx: usize,
    state: &BeamState,
    target: &SlotTarget,
    pool: &SlotCandidatePool,
    style: &StyleProfile,
    scorer: &dyn SemanticScorer,
    cooldown: usize,
    prefilter_k: usize,
    reserved_pinned: &HashSet<u32>,
    seed_indices: &HashSet<u32>,
) -> Vec<ExpandedCandidate> {
    let Some(&from_idx) = state.path_tracks.last() else {
        return Vec::new();
    };
    let Some(from_track) = catalog.get(from_idx as usize) else {
        return Vec::new();
    };
    let from_view = from_track.as_compat_view();

    let recent_start = state.path_artists.len().saturating_sub(cooldown);
    let recent_artists = &state.path_artists[recent_start..];

    // Select compatible Camelot buckets first; widen to all buckets if fewer than prefilter_k exist.
    let preferred_buckets = compatible_key_buckets(
        state.eff_key,
        style.compatibility.harmonic_strictness,
        style.compatibility.tempo_policy.allow_key_lock_off_snap,
    );

    let mut prefilter: Vec<ScoredPoolEntry> = Vec::with_capacity(prefilter_k.saturating_mul(2));
    collect_bucket_candidates(
        catalog,
        pool,
        &preferred_buckets,
        state,
        recent_artists,
        reserved_pinned,
        false,
        &mut prefilter,
    );

    if prefilter.len() < prefilter_k {
        let all_buckets: [usize; KEY_BUCKET_COUNT] = std::array::from_fn(|i| i);
        collect_bucket_candidates(
            catalog,
            pool,
            &all_buckets,
            state,
            recent_artists,
            reserved_pinned,
            false,
            &mut prefilter,
        );
    }

    // Last-resort fallback for tiny catalogs: allow artist cooldown override with heavy penalty.
    let mut relaxed_cooldown = false;
    if prefilter.is_empty() {
        relaxed_cooldown = true;
        let all_buckets: [usize; KEY_BUCKET_COUNT] = std::array::from_fn(|i| i);
        collect_bucket_candidates(
            catalog,
            pool,
            &all_buckets,
            state,
            recent_artists,
            reserved_pinned,
            true,
            &mut prefilter,
        );
    }

    // Deduplicate and take top `prefilter_k`.
    prefilter.sort_by(|a, b| {
        b.slot_affinity
            .total_cmp(&a.slot_affinity)
            .then_with(|| a.catalog_idx.cmp(&b.catalog_idx))
    });
    let mut unique_top: Vec<ScoredPoolEntry> = Vec::with_capacity(prefilter_k);
    for item in prefilter {
        if unique_top.iter().any(|u| u.catalog_idx == item.catalog_idx) {
            continue;
        }
        unique_top.push(item);
        if unique_top.len() >= prefilter_k {
            break;
        }
    }

    let target_e_1_10 = energy_100_to_1_10(target.target_energy);
    let mut expanded = Vec::with_capacity(unique_top.len());

    for entry in unique_top {
        let Some(to_track) = catalog.get(entry.catalog_idx as usize) else {
            continue;
        };
        let to_view = to_track.as_compat_view();
        let eval = evaluate_dual_mode(
            &from_view,
            state.eff_bpm,
            state.eff_key,
            &to_view,
            state.eff_bpm,
            target_e_1_10,
            &style.compatibility,
            &style.genre.allowed_modes,
        );

        let sem_sim = sanitize_similarity(
            scorer.outro_to_intro_similarity(from_track.track_uuid, to_track.track_uuid),
        );
        let edge_score = blend_eval_with_semantic(&eval, sem_sim, style);
        let key_lock = matches!(eval.best.pitch_mode, PitchMode::KeyLockOn);

        let is_reset = style
            .compatibility
            .tempo_policy
            .is_tempo_reset_mode(eval.best.transition_mode);
        let (play_bpm, exit_bpm, eff_key) = if is_reset {
            (to_track.bpm, to_track.bpm, to_track.key)
        } else if key_lock {
            let glide_target =
                choose_exit_bpm(state.eff_bpm, to_track.bpm, target.target_bpm, style);
            (state.eff_bpm, glide_target, to_track.key)
        } else {
            // Key Lock OFF preserves effective snapped key at mix-in BPM.
            let eff_k = eval.best.effective_key.or(to_track.key);
            (state.eff_bpm, state.eff_bpm, eff_k)
        };

        let mut score = edge_score + 0.55 * entry.slot_affinity;
        if seed_indices.contains(&entry.catalog_idx) {
            score += 0.12;
        }
        if relaxed_cooldown
            && to_track.artist_id != 0
            && recent_artists.contains(&to_track.artist_id)
        {
            score -= 0.75;
        }
        if !eval.best.feasible {
            score -= 2.0;
        }

        // 3-slot pinned-slot lookahead steering (including direct compatibility into the pin at dist == 1).
        if let Some(pin) = target.lookahead_pin {
            score += lookahead_bonus(to_track, eff_key, pin);
            if pin.distance == 1
                && let Some(pin_track) = catalog.get(pin.track_idx)
            {
                let pin_view = pin_track.as_compat_view();
                let to_pin_eval = evaluate_dual_mode(
                    &to_view,
                    exit_bpm,
                    eff_key,
                    &pin_view,
                    exit_bpm,
                    energy_100_to_1_10(pin.energy),
                    &style.compatibility,
                    &style.genre.allowed_modes,
                );
                score += 0.65 * to_pin_eval.best.total_score;
                if !to_pin_eval.best.feasible {
                    score -= 1.25;
                }
            }
        }

        expanded.push(ExpandedCandidate {
            parent_idx,
            track_idx: entry.catalog_idx,
            artist_id: to_track.artist_id,
            play_bpm,
            exit_bpm,
            key_lock,
            eff_key,
            edge_compat: edge_score,
            total_score: state.cumulative_score + score,
            feasible: eval.best.feasible,
        });
    }

    expanded
}

#[allow(clippy::too_many_arguments)]
fn collect_bucket_candidates(
    catalog: &PlannerCatalog,
    pool: &SlotCandidatePool,
    bucket_indices: &[usize],
    state: &BeamState,
    recent_artists: &[u32],
    reserved_pinned: &HashSet<u32>,
    allow_cooldown_violation: bool,
    out: &mut Vec<ScoredPoolEntry>,
) {
    for &b_idx in bucket_indices {
        for &entry in &pool.buckets[b_idx] {
            if reserved_pinned.contains(&entry.catalog_idx) {
                continue;
            }
            if state.path_tracks.contains(&entry.catalog_idx) {
                continue;
            }
            if !allow_cooldown_violation
                && let Some(track) = catalog.get(entry.catalog_idx as usize)
                && track.artist_id != 0
                && recent_artists.contains(&track.artist_id)
            {
                continue;
            }
            out.push(entry);
        }
    }
}

fn compatible_key_buckets(
    eff_key: Option<MusicalKey>,
    harmonic_strictness: f32,
    allow_key_lock_off: bool,
) -> Vec<usize> {
    let Some(key) = eff_key else {
        return (0..KEY_BUCKET_COUNT).collect();
    };
    if harmonic_strictness < 0.45 {
        return (0..KEY_BUCKET_COUNT).collect();
    }

    let mut indices = Vec::with_capacity(14);
    let mut push_key = |k: MusicalKey| {
        let idx = usize::from(k.index());
        if !indices.contains(&idx) {
            indices.push(idx);
        }
    };

    let hour = i32::from(key.index() / 2);
    let mode = key.index() & 1;
    let key_at = |h: i32, m: u8| -> MusicalKey {
        #[allow(clippy::cast_sign_loss)]
        let wrapped = h.rem_euclid(12) as usize;
        MusicalKey::ALL[wrapped * 2 + usize::from(m)]
    };

    push_key(key);
    push_key(key.relative());
    push_key(key_at(hour + 1, mode));
    push_key(key_at(hour - 1, mode));
    push_key(key_at(hour + 2, mode));
    push_key(key_at(hour + 7, mode));
    push_key(key_at(hour + 1, mode ^ 1));
    push_key(key_at(hour - 1, mode ^ 1));

    if allow_key_lock_off {
        // Include native keys that snap to `key` or its neighbors under ±1 semitone repitch.
        push_key(shift_key_semitones(key, -1));
        push_key(shift_key_semitones(key, 1));
    }

    indices.push(UNKNOWN_ATONAL_BUCKET);
    indices
}

fn choose_exit_bpm(
    from_bpm: f32,
    track_native_bpm: f32,
    slot_target_bpm: f32,
    style: &StyleProfile,
) -> f32 {
    let max_pct = style.compatibility.tempo_policy.max_beatmatch_pct;
    let desired = if style.compatibility.tempo_policy.allow_bpm_glide {
        let target = f32::midpoint(track_native_bpm, slot_target_bpm);
        let delta = (target - from_bpm).clamp(-MAX_GLIDE_STEP_BPM, MAX_GLIDE_STEP_BPM);
        from_bpm + delta
    } else {
        // Without explicit BPM glide, ride gently toward native tempo within small pitch step.
        let delta = (track_native_bpm - from_bpm).clamp(-1.25, 1.25);
        from_bpm + delta
    };

    let lo = track_native_bpm * (1.0 - max_pct * 0.85);
    let hi = track_native_bpm * (1.0 + max_pct * 0.85);
    desired.clamp(lo, hi)
}

fn blend_eval_with_semantic(
    eval: &DualModeEval,
    sem_sim: Option<f32>,
    style: &StyleProfile,
) -> f32 {
    let Some(sim) = sem_sim else {
        return eval.best.total_score;
    };
    let w_vibe = style.compatibility.w_vibe_embedding.clamp(0.0, 0.40);
    (eval.best.total_score * (1.0 - w_vibe) + sim * w_vibe).clamp(0.0, 1.0)
}

fn lookahead_bonus(
    track: &CatalogTrack,
    eff_key: Option<MusicalKey>,
    pin: LookaheadPinTarget,
) -> f32 {
    let bpm_diff = (track.bpm - pin.bpm).abs();
    let bpm_prox = (1.0 - (bpm_diff / 10.0).min(1.0)).max(0.0);
    let energy_diff = (f32::from(track.energy_overall) - f32::from(pin.energy)).abs();
    let energy_prox = (1.0 - (energy_diff / 40.0).min(1.0)).max(0.0);
    let harmonic_prox = match (eff_key, pin.key) {
        (Some(a), Some(b)) => score_camelot_pair(a, b).1,
        _ => 0.70,
    };
    pin.alpha * (0.30 * bpm_prox + 0.25 * energy_prox + 0.35 * harmonic_prox)
}

fn prune_beam(
    _catalog: &PlannerCatalog,
    prev_beam: &[BeamState],
    mut candidates: Vec<ExpandedCandidate>,
    beam_width: usize,
    diversity_cap: usize,
    is_pinned_slot: bool,
) -> Vec<BeamState> {
    candidates.sort_by(|a, b| {
        b.feasible
            .cmp(&a.feasible)
            .then_with(|| b.total_score.total_cmp(&a.total_score))
            .then_with(|| a.track_idx.cmp(&b.track_idx))
            .then_with(|| a.parent_idx.cmp(&b.parent_idx))
    });

    let mut parent_counts: Vec<usize> = vec![0; prev_beam.len()];
    let mut track_counts: HashMap<u32, usize> = HashMap::with_capacity(beam_width);
    let mut chosen: Vec<ExpandedCandidate> = Vec::with_capacity(beam_width);
    let mut overflow: Vec<ExpandedCandidate> = Vec::new();
    let max_per_track = if is_pinned_slot { usize::MAX } else { 2 };

    for cand in candidates {
        if chosen.len() >= beam_width {
            break;
        }
        let parent_ok = parent_counts[cand.parent_idx] < diversity_cap;
        let track_count = track_counts.get(&cand.track_idx).copied().unwrap_or(0);
        let track_ok = track_count < max_per_track;

        if parent_ok && track_ok {
            parent_counts[cand.parent_idx] += 1;
            *track_counts.entry(cand.track_idx).or_insert(0) += 1;
            chosen.push(cand);
        } else if overflow.len() < beam_width {
            overflow.push(cand);
        }
    }

    for cand in overflow {
        if chosen.len() >= beam_width {
            break;
        }
        chosen.push(cand);
    }

    chosen
        .into_iter()
        .map(|cand| {
            let parent = &prev_beam[cand.parent_idx];
            let mut path_tracks = Vec::with_capacity(parent.path_tracks.len() + 1);
            path_tracks.extend_from_slice(&parent.path_tracks);
            path_tracks.push(cand.track_idx);

            let mut path_artists = Vec::with_capacity(parent.path_artists.len() + 1);
            path_artists.extend_from_slice(&parent.path_artists);
            path_artists.push(cand.artist_id);

            let mut path_bpms = Vec::with_capacity(parent.path_bpms.len() + 1);
            path_bpms.extend_from_slice(&parent.path_bpms);
            path_bpms.push(cand.play_bpm);

            let mut path_key_locks = Vec::with_capacity(parent.path_key_locks.len() + 1);
            path_key_locks.extend_from_slice(&parent.path_key_locks);
            path_key_locks.push(cand.key_lock);

            let mut path_eff_keys = Vec::with_capacity(parent.path_eff_keys.len() + 1);
            path_eff_keys.extend_from_slice(&parent.path_eff_keys);
            path_eff_keys.push(cand.eff_key);

            let mut path_compat_scores = Vec::with_capacity(parent.path_compat_scores.len() + 1);
            path_compat_scores.extend_from_slice(&parent.path_compat_scores);
            path_compat_scores.push(cand.edge_compat);

            BeamState {
                path_tracks,
                path_artists,
                path_bpms,
                path_key_locks,
                path_eff_keys,
                path_compat_scores,
                eff_bpm: cand.exit_bpm,
                eff_key: cand.eff_key,
                cumulative_score: cand.total_score,
            }
        })
        .collect()
}

#[allow(clippy::too_many_lines)]
fn materialize_set_plan(
    catalog: &PlannerCatalog,
    arc: &ArcSpec,
    act_styles: &[StyleProfile],
    slot_targets: &[SlotTarget],
    winner: &BeamState,
    target_total_sec: Option<u32>,
) -> Result<SetPlan> {
    let n = winner.path_tracks.len();
    let mut slots = Vec::with_capacity(n);
    let mut elapsed_sec = 0_u32;

    for i in 0..n {
        let track_idx = winner.path_tracks[i] as usize;
        let track = catalog.get(track_idx).ok_or_else(|| {
            PlannerError::SolverFailed(format!("missing winning track index {track_idx}"))
        })?;
        let target = &slot_targets[i];
        let style = &act_styles[target.act_index];
        let phrase_unit = u32::from(style.genre.phrase_unit_bars).max(1);
        let overlap_bars = u32::from(style.genre.default_overlap_bars).max(1);
        let post_buf_bars = u32::from(
            style
                .lint_profile
                .w007_tail_overrun
                .min_post_out_buffer_beats,
        )
        .div_ceil(4);

        let play_bpm = winner.path_bpms[i];
        let total_bars = track.total_bars().max(phrase_unit.saturating_mul(2));
        let raw_entry = track.intro_mix_start_bar();
        let entry_bar =
            ((raw_entry / phrase_unit) * phrase_unit).min(total_bars.saturating_sub(phrase_unit));

        let max_safe_exit_bar = if i + 1 < n {
            let reserve = overlap_bars.saturating_add(post_buf_bars);
            let raw_max = total_bars
                .saturating_sub(reserve)
                .max(entry_bar + phrase_unit);
            ((raw_max / phrase_unit) * phrase_unit).max(entry_bar)
        } else {
            total_bars.max(entry_bar)
        };

        let desired_sec = if let Some(total_target) = target_total_sec {
            let remaining_slots = u32::try_from(n - i).unwrap_or(1).max(1);
            let remaining_sec = total_target.saturating_sub(elapsed_sec);
            #[allow(clippy::cast_precision_loss)]
            {
                (remaining_sec as f32 / remaining_slots as f32).max(45.0)
            }
        } else {
            let (min_tph, max_tph) = style.genre.target_tracks_per_hour;
            3_600.0 / f32::midpoint(min_tph, max_tph).max(1.0)
        };

        let desired_bars_f = (desired_sec * (play_bpm / 60.0) / 4.0).max(1.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let desired_bars = desired_bars_f.round() as u32;
        let snapped_play_bars = ((desired_bars + phrase_unit / 2) / phrase_unit)
            .max(1)
            .saturating_mul(phrase_unit);

        let exit_bar = entry_bar.saturating_add(snapped_play_bars).clamp(
            entry_bar.saturating_add(phrase_unit).min(max_safe_exit_bar),
            max_safe_exit_bar,
        );

        let played_bars = exit_bar.saturating_sub(entry_bar).max(1);
        let play_sec_f = (f64::from(played_bars) * 4.0 * 60.0 / f64::from(play_bpm)).round();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let estimated_play_sec = play_sec_f.clamp(1.0, f64::from(u32::MAX)) as u32;
        elapsed_sec = elapsed_sec.saturating_add(estimated_play_sec);

        let effective_camelot = winner.path_eff_keys[i]
            .or(track.key)
            .map_or_else(|| "?".to_owned(), |k| k.camelot().to_owned());

        let notes = if target.pinned_track.is_some() {
            format!("Pinned anchor • {}", arc.acts[target.act_index].name)
        } else {
            arc.acts[target.act_index].name.clone()
        };

        slots.push(SetSlot {
            slot_index: u32::try_from(i).unwrap_or(u32::MAX),
            track_uuid: track.track_uuid,
            act_index: u32::try_from(target.act_index).unwrap_or(u32::MAX),
            pinned: target.pinned_track.is_some(),
            target_bpm: play_bpm,
            key_lock: winner.path_key_locks[i],
            effective_camelot,
            entry_bar,
            exit_bar,
            estimated_play_sec,
            notes,
        });
    }

    // Compile real Phase-1 TransitionRecipes & run deterministic TransitionLintReports per edge.
    let mut transitions = Vec::with_capacity(n.saturating_sub(1));
    for i in 0..n.saturating_sub(1) {
        let from_idx = winner.path_tracks[i] as usize;
        let to_idx = winner.path_tracks[i + 1] as usize;
        let from_track = catalog.get(from_idx).ok_or_else(|| {
            PlannerError::SolverFailed(format!("missing outgoing track index {from_idx}"))
        })?;
        let to_track = catalog.get(to_idx).ok_or_else(|| {
            PlannerError::SolverFailed(format!("missing incoming track index {to_idx}"))
        })?;

        let edge_act_idx = slot_targets[i + 1].act_index;
        let edge_style = &act_styles[edge_act_idx];
        let is_act_boundary = slot_targets[i].act_index != slot_targets[i + 1].act_index;

        let from_recipe_ctx = from_track.as_recipe_context(slots[i].entry_bar, slots[i].exit_bar);
        let to_recipe_ctx =
            to_track.as_recipe_context(slots[i + 1].entry_bar, slots[i + 1].exit_bar);
        let from_lint_ctx = from_track.as_lint_context();
        let to_lint_ctx = to_track.as_lint_context();

        let from_eff_bpm = slots[i].target_bpm;
        let to_target_bpm = slots[i + 1].target_bpm;
        let from_eff_key = winner.path_eff_keys[i].or(from_track.key);
        let to_eff_key = winner.path_eff_keys[i + 1].or(to_track.key);

        let proposals =
            propose_default_recipes(&from_recipe_ctx, &to_recipe_ctx, to_target_bpm, edge_style)?;

        let mut best_choice: Option<(
            crate::recipe::TransitionRecipe,
            TransitionLintReport,
            f32,
            String,
        )> = None;

        for prop in proposals {
            let pitch_mode = prop.compat.best.pitch_mode;
            let lint_input = TransitionLintInput {
                transition: &prop.compiled,
                from: &from_lint_ctx,
                to: &to_lint_ctx,
                from_eff_bpm,
                from_eff_key,
                to_target_bpm,
                to_pitch_mode: pitch_mode,
                to_eff_key: prop.compat.best.effective_key.or(to_eff_key),
                is_act_boundary,
            };
            let diags = lint_transition(&lint_input, edge_style);
            let mut report = TransitionLintReport::from_diagnostics(diags);
            let mut recipe = prop.recipe;

            // Attempt single-pass deterministic recipe auto-repair if any error has a recipe repair.
            if report.error_count > 0
                && let Some(repair) = report
                    .diagnostics
                    .iter()
                    .filter(|d| d.severity == LintSeverity::Error)
                    .flat_map(|d| d.auto_repairs.iter())
                    .find_map(|r| apply_lint_repair(&recipe, r))
                && let Ok(recompiled) = compile_transition_recipe(&repair)
            {
                let repaired_input = TransitionLintInput {
                    transition: &recompiled,
                    from: &from_lint_ctx,
                    to: &to_lint_ctx,
                    from_eff_bpm,
                    from_eff_key,
                    to_target_bpm,
                    to_pitch_mode: pitch_mode,
                    to_eff_key: prop.compat.best.effective_key.or(to_eff_key),
                    is_act_boundary,
                };
                let repaired_report = TransitionLintReport::from_diagnostics(lint_transition(
                    &repaired_input,
                    edge_style,
                ));
                if repaired_report.error_count < report.error_count
                    || (repaired_report.error_count == report.error_count
                        && repaired_report.warning_count < report.warning_count)
                {
                    recipe = repair;
                    report = repaired_report;
                }
            }

            let is_better = match &best_choice {
                None => true,
                Some((_, best_rep, best_rank, _)) => {
                    (report.error_count, report.warning_count)
                        < (best_rep.error_count, best_rep.warning_count)
                        || ((report.error_count, report.warning_count)
                            == (best_rep.error_count, best_rep.warning_count)
                            && prop.rank_score > *best_rank)
                }
            };
            if is_better {
                best_choice = Some((recipe, report, prop.rank_score, prop.rationale));
            }
        }

        let (recipe, lint_report, _rank, rationale) = best_choice.ok_or_else(|| {
            PlannerError::SolverFailed(format!(
                "no transition recipe proposals available for edge {i} -> {}",
                i + 1
            ))
        })?;

        let compat_score = winner.path_compat_scores.get(i).copied().unwrap_or(0.0);

        transitions.push(PlannedTransition {
            from_slot: u32::try_from(i).unwrap_or(u32::MAX),
            to_slot: u32::try_from(i + 1).unwrap_or(u32::MAX),
            recipe,
            lint_report,
            compat_score,
            rationale,
        });
    }

    let mut plan = SetPlan {
        id: Uuid::new_v4(),
        title: arc.title.clone(),
        prompt: arc.prompt.clone(),
        style_profile_id: arc.style_profile_id.clone(),
        arc: arc.clone(),
        slots,
        transitions,
        total_duration_sec: 0,
        lint_errors: 0,
        lint_warnings: 0,
    };
    plan.recompute_summaries();
    plan.validate()?;

    debug!(
        plan_id = %plan.id,
        slots = plan.slots.len(),
        transitions = plan.transitions.len(),
        "materialized validated SetPlan"
    );

    Ok(plan)
}
