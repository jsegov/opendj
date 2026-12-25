//! K-shortest musical bridge pathfinder (`find_bridge_tracks`) using A* with an admissible
//! tempo + Camelot harmonic heuristic combined with Yen's loopless k-shortest paths algorithm
//! over `1..=3` intermediate bridge hops.
//!
//! Strictly enforces [`StyleProfile`] BPM stretch, Key Lock OFF detune, and harmonic compatibility
//! bounds so impossible leaps always return [`PlannerError::NoFeasiblePath`] rather than
//! hallucinated transitions.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::time::Instant;

use opendj_core::{MusicalKey, TrackId, energy_100_to_1_10};
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

use crate::catalog::{CatalogTrack, PlannerCatalog, SemanticScorer, sanitize_similarity};
use crate::compat::{DualModeEval, PitchMode, evaluate_dual_mode, score_camelot_pair};
use crate::error::{PlannerError, Result};
use crate::profile::{LintSeverity, StyleProfile};

/// Minimum allowed intermediate bridge hops (`1`).
pub const MIN_BRIDGE_HOPS: u8 = 1;

/// Maximum allowed intermediate bridge hops (`3`).
pub const MAX_BRIDGE_HOPS: u8 = 3;

/// Default number of ranked alternative bridge paths returned (`5`).
pub const DEFAULT_BRIDGE_K: usize = 5;

/// Fixed per-edge hop base cost ensuring shorter smooth bridges rank above unnecessarily long ones
/// while keeping the A* heuristic strictly admissible.
const HOP_BASE_COST: f32 = 0.15;

/// Maximum neighbor candidates expanded per node during A* search for fast performance on 50k+ catalogs.
const MAX_NEIGHBORS_PER_NODE: usize = 64;

/// Request parameters for [`find_bridge_tracks`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgeRequest {
    /// Starting outgoing track UUID.
    pub from_track: TrackId,
    /// Target destination track UUID.
    pub to_track: TrackId,
    /// Optional effective starting BPM (defaults to `from_track.bpm`).
    #[serde(default)]
    pub from_bpm: Option<f32>,
    /// Optional target ending BPM (defaults to `to_track.bpm`).
    #[serde(default)]
    pub to_bpm: Option<f32>,
    /// Maximum number of intermediate bridge tracks (`1..=3`, clamped automatically).
    pub max_hops: u8,
    /// Maximum number of ranked bridge paths to return (defaults to `5`, clamped `>= 1`).
    pub k: usize,
    /// Track UUIDs excluded from appearing as intermediate bridge hops.
    #[serde(default)]
    pub excluded_tracks: Vec<TrackId>,
    /// Optional Key Lock OFF override (defaults to `style.compatibility.tempo_policy.allow_key_lock_off_snap`).
    #[serde(default)]
    pub allow_key_lock_off: Option<bool>,
}

impl BridgeRequest {
    /// Creates a standard bridge request between `from_track` and `to_track` with `max_hops`
    /// (`1..=3`) and up to `k` ranked paths.
    #[must_use]
    pub fn new(from_track: TrackId, to_track: TrackId, max_hops: u8, k: usize) -> Self {
        Self {
            from_track,
            to_track,
            from_bpm: None,
            to_bpm: None,
            max_hops: max_hops.clamp(MIN_BRIDGE_HOPS, MAX_BRIDGE_HOPS),
            k: k.max(1),
            excluded_tracks: Vec::new(),
            allow_key_lock_off: None,
        }
    }
}

/// Per-edge compatibility report along a [`BridgePath`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompatibilityReport {
    /// Outgoing track UUID for this edge.
    pub from_track: TrackId,
    /// Incoming track UUID for this edge.
    pub to_track: TrackId,
    /// Full dual-mode (`KeyLockOn` vs `KeyLockOff`) evaluation.
    pub dual_mode: DualModeEval,
    /// Optional `outro(from) <-> intro(to)` semantic similarity in `[0.0, 1.0]`.
    pub semantic_similarity: Option<f32>,
    /// Accumulated edge transition cost (`>= 0.0`, lower is smoother).
    pub edge_cost: f32,
}

/// Ranked bridge solution connecting `from_track` to `to_track` through `1..=3` intermediate
/// bridge tracks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgePath {
    /// Ordered intermediate bridge track UUIDs (`1..=3` tracks, excluding `from_track` and `to_track`).
    pub hop_tracks: Vec<TrackId>,
    /// Per-edge compatibility reports (`hop_tracks.len() + 1` edges).
    pub edges: Vec<CompatibilityReport>,
    /// Total accumulated A* path cost (lower is better).
    pub total_cost: f32,
    /// Mean edge compatibility score in `[0.0, 1.0]`.
    pub mean_compat_score: f32,
    /// Brief human-readable musical summary of the BPM and Camelot journey.
    pub summary: String,
}

/// Finds up to `k` ranked loopless bridge paths of `1..=max_hops` (`max_hops` clamped to `1..=3`)
/// intermediate tracks between `request.from_track` and `request.to_track`.
///
/// Uses A* search with an admissible tempo + harmonic lower-bound heuristic combined with Yen's
/// k-shortest paths algorithm. Never hallucinates impossible BPM or key jumps: returns
/// [`PlannerError::NoFeasiblePath`] whenever no strictly valid bridge exists.
///
/// # Errors
/// Returns:
/// - [`PlannerError::CatalogError`] if `from_track` or `to_track` is missing from `catalog`, or
///   if they refer to the same track.
/// - [`PlannerError::InvalidBpm`] if overridden BPM values are non-finite or non-positive.
/// - [`PlannerError::NoFeasiblePath`] if no valid `1..=3` hop bridge exists under `style`.
#[allow(clippy::too_many_lines)]
pub fn find_bridge_tracks(
    catalog: &PlannerCatalog,
    request: &BridgeRequest,
    style: &StyleProfile,
    scorer: &dyn SemanticScorer,
) -> Result<Vec<BridgePath>> {
    let started = Instant::now();
    style.validate()?;

    if request.from_track == request.to_track {
        return Err(PlannerError::CatalogError(
            "from_track and to_track must be distinct tracks".to_owned(),
        ));
    }

    let from_idx = catalog.index_of(request.from_track).ok_or_else(|| {
        PlannerError::CatalogError(format!(
            "from_track {} not found in catalog",
            request.from_track
        ))
    })?;
    let to_idx = catalog.index_of(request.to_track).ok_or_else(|| {
        PlannerError::CatalogError(format!(
            "to_track {} not found in catalog",
            request.to_track
        ))
    })?;

    let from_track = catalog
        .get(from_idx)
        .ok_or_else(|| PlannerError::CatalogError("missing from_track".to_owned()))?;
    let to_track = catalog
        .get(to_idx)
        .ok_or_else(|| PlannerError::CatalogError("missing to_track".to_owned()))?;

    let from_bpm = request.from_bpm.unwrap_or(from_track.bpm);
    let to_bpm = request.to_bpm.unwrap_or(to_track.bpm);
    validate_bpm(from_bpm, "from_bpm")?;
    validate_bpm(to_bpm, "to_bpm")?;

    let max_hops = usize::from(request.max_hops.clamp(MIN_BRIDGE_HOPS, MAX_BRIDGE_HOPS));
    let max_edges = max_hops + 1; // 1 hop => 2 edges, 3 hops => 4 edges
    let k_target = request.k.max(1);

    let mut eff_style = style.clone();
    if let Some(allow_kl_off) = request.allow_key_lock_off {
        eff_style.compatibility.tempo_policy.allow_key_lock_off_snap = allow_kl_off;
    }

    // Quick mathematical tempo reachability pre-check when no tempo reset or half/double-time exists.
    let tp = &eff_style.compatibility.tempo_policy;
    let max_single_pct = if tp.allow_key_lock_off_snap {
        tp.max_beatmatch_pct.max(tp.max_key_lock_off_pct)
    } else {
        tp.max_beatmatch_pct
    };
    if tp.tempo_reset_modes.is_empty() && !tp.allow_half_double_time {
        let min_edges = min_tempo_edges_needed(from_bpm, to_bpm, max_single_pct);
        if min_edges > max_edges {
            return Err(PlannerError::NoFeasiblePath {
                reason: format!(
                    "BPM gap {:.1} -> {:.1} requires at least {min_edges} edges at ±{:.1}%/edge (exceeds max_hops={max_hops})",
                    from_bpm,
                    to_bpm,
                    max_single_pct * 100.0
                ),
            });
        }
    }

    let base_excluded: HashSet<usize> = request
        .excluded_tracks
        .iter()
        .filter_map(|uuid| catalog.index_of(*uuid))
        .filter(|&idx| idx != from_idx && idx != to_idx)
        .collect();

    let ctx = BridgeSearchCtx {
        catalog,
        style: &eff_style,
        scorer,
        goal_idx: to_idx,
        goal_bpm: to_bpm,
        goal_key: to_track.key,
        max_single_pct,
        base_excluded,
    };

    let empty_nodes = HashSet::new();
    let empty_edges = HashSet::new();

    // 1. Find shortest 1..=max_hops bridge path via A*.
    let Some(first) = astar_shortest_bridge(
        &ctx,
        from_idx,
        from_bpm,
        from_track.key,
        max_edges,
        true,
        &empty_nodes,
        &empty_edges,
    ) else {
        return Err(PlannerError::NoFeasiblePath {
            reason: format!(
                "no feasible 1..={max_hops} hop bridge exists from '{}' ({:.1} BPM, {}) to '{}' ({:.1} BPM, {}) under style '{}'",
                from_track.title,
                from_bpm,
                from_track.camelot().unwrap_or("?"),
                to_track.title,
                to_bpm,
                to_track.camelot().unwrap_or("?"),
                eff_style.id
            ),
        });
    };

    let mut accepted: Vec<InternalBridgePath> = vec![first];
    let mut candidate_pool: Vec<InternalBridgePath> = Vec::new();
    let mut seen_signatures: HashSet<Vec<usize>> = HashSet::new();
    seen_signatures.insert(accepted[0].nodes.clone());

    // 2. Yen's K-shortest loopless path deviation loop.
    for _ in 1..k_target {
        let Some(prev) = accepted.last().cloned() else {
            break;
        };

        // Spur at every node before `goal_idx`.
        for spur_pos in 0..(prev.nodes.len().saturating_sub(1)) {
            let spur_node = prev.nodes[spur_pos];
            let root_nodes = &prev.nodes[..=spur_pos];
            let root_edges = &prev.edges[..spur_pos];
            let root_cost: f32 = root_edges.iter().map(|e| e.edge_cost).sum();
            let remaining_max_edges = max_edges.saturating_sub(spur_pos);
            if remaining_max_edges == 0 {
                continue;
            }

            let mut banned_nodes = HashSet::with_capacity(spur_pos);
            for &n in &root_nodes[..spur_pos] {
                banned_nodes.insert(n);
            }

            let mut banned_edges = HashSet::new();
            for existing in &accepted {
                if existing.nodes.len() > spur_pos + 1 && existing.nodes[..=spur_pos] == *root_nodes
                {
                    banned_edges.insert((existing.nodes[spur_pos], existing.nodes[spur_pos + 1]));
                }
            }

            let (spur_bpm, spur_key) = if spur_pos == 0 {
                (from_bpm, from_track.key)
            } else {
                let spur_track = &catalog.tracks()[spur_node];
                (spur_track.bpm, spur_track.key)
            };

            let require_intermediate = spur_pos == 0;
            if let Some(spur) = astar_shortest_bridge(
                &ctx,
                spur_node,
                spur_bpm,
                spur_key,
                remaining_max_edges,
                require_intermediate,
                &banned_nodes,
                &banned_edges,
            ) {
                let mut combined_nodes = Vec::with_capacity(root_nodes.len() + spur.nodes.len());
                combined_nodes.extend_from_slice(root_nodes);
                combined_nodes.extend_from_slice(&spur.nodes[1..]);

                // Ensure at least 1 intermediate hop (`nodes.len() >= 3`).
                if combined_nodes.len() < 3 || !seen_signatures.insert(combined_nodes.clone()) {
                    continue;
                }

                let mut combined_edges = Vec::with_capacity(root_edges.len() + spur.edges.len());
                combined_edges.extend_from_slice(root_edges);
                combined_edges.extend(spur.edges);

                let total_cost = root_cost + spur.total_cost;
                candidate_pool.push(InternalBridgePath {
                    nodes: combined_nodes,
                    edges: combined_edges,
                    total_cost,
                });
            }
        }

        if candidate_pool.is_empty() {
            break;
        }
        candidate_pool.sort_by(|a, b| {
            a.total_cost
                .total_cmp(&b.total_cost)
                .then_with(|| a.nodes.cmp(&b.nodes))
        });
        let next_best = candidate_pool.remove(0);
        accepted.push(next_best);
    }

    let results: Vec<BridgePath> = accepted
        .into_iter()
        .map(|path| finalize_bridge_path(catalog, path))
        .collect();

    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    info!(
        from = %request.from_track,
        to = %request.to_track,
        style = %eff_style.id,
        max_hops,
        paths_found = results.len(),
        best_cost = results.first().map_or(0.0, |p| p.total_cost),
        elapsed_ms = format_args!("{elapsed_ms:.2}"),
        "completed A* + Yen bridge pathfinder search"
    );

    Ok(results)
}

struct BridgeSearchCtx<'a> {
    catalog: &'a PlannerCatalog,
    style: &'a StyleProfile,
    scorer: &'a dyn SemanticScorer,
    goal_idx: usize,
    goal_bpm: f32,
    goal_key: Option<MusicalKey>,
    max_single_pct: f32,
    base_excluded: HashSet<usize>,
}

#[derive(Debug, Clone)]
struct InternalBridgePath {
    /// Full sequence `[start, hop_1, ..., goal]`.
    nodes: Vec<usize>,
    edges: Vec<CompatibilityReport>,
    total_cost: f32,
}

#[derive(Debug, Clone)]
struct AStarState {
    f_score: f32,
    g_score: f32,
    node_idx: usize,
    eff_bpm: f32,
    eff_key: Option<MusicalKey>,
    nodes: Vec<usize>,
    edges: Vec<CompatibilityReport>,
}

impl PartialEq for AStarState {
    fn eq(&self, other: &Self) -> bool {
        self.f_score.to_bits() == other.f_score.to_bits() && self.nodes == other.nodes
    }
}

impl Eq for AStarState {}

impl Ord for AStarState {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap behavior in BinaryHeap.
        other
            .f_score
            .total_cmp(&self.f_score)
            .then_with(|| other.g_score.total_cmp(&self.g_score))
            .then_with(|| other.nodes.cmp(&self.nodes))
    }
}

impl PartialOrd for AStarState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn astar_shortest_bridge(
    ctx: &BridgeSearchCtx<'_>,
    start_idx: usize,
    start_bpm: f32,
    start_key: Option<MusicalKey>,
    max_edges: usize,
    require_intermediate_hop: bool,
    banned_nodes: &HashSet<usize>,
    banned_edges: &HashSet<(usize, usize)>,
) -> Option<InternalBridgePath> {
    let mut open = BinaryHeap::new();
    let mut best_g: HashMap<(usize, usize), f32> = HashMap::new();

    let h0 = admissible_heuristic(
        ctx,
        start_bpm,
        start_key,
        if require_intermediate_hop { 2 } else { 1 },
    );
    open.push(AStarState {
        f_score: h0,
        g_score: 0.0,
        node_idx: start_idx,
        eff_bpm: start_bpm,
        eff_key: start_key,
        nodes: vec![start_idx],
        edges: Vec::new(),
    });
    best_g.insert((start_idx, 0), 0.0);

    while let Some(current) = open.pop() {
        let edges_used = current.edges.len();

        if current.node_idx == ctx.goal_idx {
            if !require_intermediate_hop || edges_used >= 2 {
                return Some(InternalBridgePath {
                    nodes: current.nodes,
                    edges: current.edges,
                    total_cost: current.g_score,
                });
            }
            continue;
        }

        if edges_used >= max_edges {
            continue;
        }

        if let Some(&known) = best_g.get(&(current.node_idx, edges_used))
            && current.g_score > known + 1e-6
        {
            continue;
        }

        let remaining_edges = max_edges - edges_used;
        let from_track = &ctx.catalog.tracks()[current.node_idx];

        // 1. Try direct transition to goal if permitted (either not at depth 0 or no intermediate required).
        let can_step_to_goal = !require_intermediate_hop || edges_used >= 1;
        if can_step_to_goal
            && !banned_edges.contains(&(current.node_idx, ctx.goal_idx))
            && let Some(edge_rep) = evaluate_bridge_edge(
                ctx,
                from_track,
                current.eff_bpm,
                current.eff_key,
                &ctx.catalog.tracks()[ctx.goal_idx],
            )
        {
            let next_g = current.g_score + edge_rep.edge_cost;
            let next_depth = edges_used + 1;
            let better = best_g
                .get(&(ctx.goal_idx, next_depth))
                .is_none_or(|&prev| next_g < prev - 1e-6);
            if better {
                best_g.insert((ctx.goal_idx, next_depth), next_g);
                let mut next_nodes = current.nodes.clone();
                next_nodes.push(ctx.goal_idx);
                let mut next_edges = current.edges.clone();
                next_edges.push(edge_rep);
                open.push(AStarState {
                    f_score: next_g,
                    g_score: next_g,
                    node_idx: ctx.goal_idx,
                    eff_bpm: ctx.goal_bpm,
                    eff_key: ctx.goal_key,
                    nodes: next_nodes,
                    edges: next_edges,
                });
            }
        }

        // If only 1 edge remains, we cannot visit another intermediate hop.
        if remaining_edges <= 1 {
            continue;
        }

        // 2. Collect BPM-reachable intermediate candidates that can still reach goal in remaining_edges - 1.
        let neighbors = select_bridge_neighbors(
            ctx,
            current.node_idx,
            current.eff_bpm,
            current.eff_key,
            remaining_edges - 1,
            &current.nodes,
            banned_nodes,
            banned_edges,
        );

        for cand_idx in neighbors {
            let cand_track = &ctx.catalog.tracks()[cand_idx];
            let Some(edge_rep) = evaluate_bridge_edge(
                ctx,
                from_track,
                current.eff_bpm,
                current.eff_key,
                cand_track,
            ) else {
                continue;
            };

            let next_g = current.g_score + edge_rep.edge_cost;
            let next_depth = edges_used + 1;
            let better = best_g
                .get(&(cand_idx, next_depth))
                .is_none_or(|&prev| next_g < prev - 1e-6);
            if !better {
                continue;
            }

            // After mixing in at `current.eff_bpm`, a DJ rides an intermediate bridge track smoothly
            // toward its native tempo (and native key) to bridge BPM gaps across hops.
            let next_bpm = cand_track.bpm;
            let next_key = cand_track.key.or(edge_rep.dual_mode.best.effective_key);

            let tp = &ctx.style.compatibility.tempo_policy;
            if tp.tempo_reset_modes.is_empty() && !tp.allow_half_double_time {
                let needed_to_goal =
                    min_tempo_edges_needed(next_bpm, ctx.goal_bpm, ctx.max_single_pct);
                if needed_to_goal > remaining_edges - 1 {
                    continue;
                }
            }

            let h = admissible_heuristic(ctx, next_bpm, next_key, 1);
            best_g.insert((cand_idx, next_depth), next_g);
            let mut next_nodes = current.nodes.clone();
            next_nodes.push(cand_idx);
            let mut next_edges = current.edges.clone();
            next_edges.push(edge_rep);
            open.push(AStarState {
                f_score: next_g + h,
                g_score: next_g,
                node_idx: cand_idx,
                eff_bpm: next_bpm,
                eff_key: next_key,
                nodes: next_nodes,
                edges: next_edges,
            });
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn select_bridge_neighbors(
    ctx: &BridgeSearchCtx<'_>,
    current_idx: usize,
    current_bpm: f32,
    current_key: Option<MusicalKey>,
    edges_after_hop: usize,
    visited: &[usize],
    banned_nodes: &HashSet<usize>,
    banned_edges: &HashSet<(usize, usize)>,
) -> Vec<usize> {
    let tp = &ctx.style.compatibility.tempo_policy;
    let allow_reset = !tp.tempo_reset_modes.is_empty();
    let allow_hd = tp.allow_half_double_time;

    let mut ranges: Vec<(f32, f32)> = Vec::with_capacity(3);
    if allow_reset {
        ranges.push((0.0, 400.0));
    } else {
        let factor = 1.0 + ctx.max_single_pct;
        let step_lo = current_bpm / factor;
        let step_hi = current_bpm * factor;
        if allow_hd {
            ranges.push((step_lo, step_hi));
            ranges.push((step_lo * 0.5, step_hi * 0.5));
            ranges.push((step_lo * 2.0, step_hi * 2.0));
        } else {
            // Intersect with backward-reachable BPM window from `goal_bpm` in `edges_after_hop`.
            let rem_factor = factor.powi(i32::try_from(edges_after_hop).unwrap_or(1));
            let goal_lo = ctx.goal_bpm / rem_factor;
            let goal_hi = ctx.goal_bpm * rem_factor;
            let lo = step_lo.max(goal_lo);
            let hi = step_hi.min(goal_hi);
            if lo <= hi {
                ranges.push((lo, hi));
            }
        }
    }

    // Ideal intermediate BPM lies proportionally between `current_bpm` and `goal_bpm`.
    #[allow(clippy::cast_precision_loss)]
    let ideal_bpm = current_bpm + (ctx.goal_bpm - current_bpm) / ((edges_after_hop + 1) as f32);

    let mut ranked: Vec<(usize, f32)> = Vec::new();
    let mut seen: HashSet<usize> = HashSet::new();

    for (lo, hi) in ranges {
        for meta in ctx.catalog.hot_bpm_range(lo, hi) {
            let idx = meta.catalog_idx as usize;
            if idx == current_idx
                || idx == ctx.goal_idx
                || ctx.base_excluded.contains(&idx)
                || banned_nodes.contains(&idx)
                || banned_edges.contains(&(current_idx, idx))
                || visited.contains(&idx)
                || !seen.insert(idx)
            {
                continue;
            }

            // Fast pre-ranking toward ideal BPM and compatible keys with both current and goal.
            let bpm_err = (meta.bpm - ideal_bpm).abs();
            let bpm_prox = (1.0 - (bpm_err / 15.0).min(1.0)).max(0.0);
            let key_a = match (current_key, meta.key()) {
                (Some(a), Some(b)) => score_camelot_pair(a, b).1,
                _ => 0.72,
            };
            let key_b = match (meta.key(), ctx.goal_key) {
                (Some(a), Some(b)) => score_camelot_pair(a, b).1,
                _ => 0.72,
            };
            let atonal_boost = if meta.is_intro_atonal() || meta.is_outro_atonal() {
                0.15
            } else {
                0.0
            };
            let rank = 0.40 * bpm_prox + 0.30 * key_a + 0.30 * key_b + atonal_boost;
            ranked.push((idx, rank));
        }
    }

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(MAX_NEIGHBORS_PER_NODE)
        .map(|(idx, _)| idx)
        .collect()
}

fn evaluate_bridge_edge(
    ctx: &BridgeSearchCtx<'_>,
    from_track: &CatalogTrack,
    from_eff_bpm: f32,
    from_eff_key: Option<MusicalKey>,
    to_track: &CatalogTrack,
) -> Option<CompatibilityReport> {
    let from_view = from_track.as_compat_view();
    let to_view = to_track.as_compat_view();
    let target_energy = energy_100_to_1_10(to_track.energy_overall);

    let dual = evaluate_dual_mode(
        &from_view,
        from_eff_bpm,
        from_eff_key,
        &to_view,
        from_eff_bpm,
        target_energy,
        &ctx.style.compatibility,
        &ctx.style.genre.allowed_modes,
    );

    if !dual.best.feasible {
        return None;
    }

    // Enforce harmonic feasibility when E004 is an active blocking error and not waived/atonal.
    let e004 = &ctx.style.lint_profile.e004_harmonic_clash;
    if e004.severity == LintSeverity::Error
        && !e004.waived_modes.contains(&dual.best.transition_mode)
    {
        let atonal_exempt =
            e004.exempt_atonal && (from_view.is_outro_atonal() || to_view.is_intro_atonal());
        if !atonal_exempt
            && from_eff_key.is_some()
            && dual.best.effective_key.is_some()
            && dual.best.harmonic_score < e004.min_harmonic_score
        {
            return None;
        }
    }

    // Enforce Key Lock OFF detune/semitone guard strictly.
    if let PitchMode::KeyLockOff {
        semitone_shift,
        detune_cents,
    } = dual.best.pitch_mode
    {
        let e005 = &ctx.style.lint_profile.e005_pitch_or_detune_limit;
        if e005.severity == LintSeverity::Error
            && !e005.waived_modes.contains(&dual.best.transition_mode)
            && !dual.best.atonal_tail_only_waiver
            && (detune_cents.abs() > e005.max_detune_cents
                || semitone_shift.unsigned_abs() > e005.max_semitones)
        {
            return None;
        }
    }

    let sem_sim = sanitize_similarity(
        ctx.scorer
            .outro_to_intro_similarity(from_track.track_uuid, to_track.track_uuid),
    );
    let combined = match sem_sim {
        Some(sim) => {
            let w = ctx.style.compatibility.w_vibe_embedding.clamp(0.0, 0.35);
            (dual.best.total_score * (1.0 - w) + sim * w).clamp(0.0, 1.0)
        }
        None => dual.best.total_score.clamp(0.0, 1.0),
    };

    let edge_cost = HOP_BASE_COST + (1.0 - combined).max(0.0);

    debug!(
        from = %from_track.track_uuid,
        to = %to_track.track_uuid,
        from_bpm = from_eff_bpm,
        to_bpm = to_track.bpm,
        score = combined,
        cost = edge_cost,
        "evaluated feasible bridge edge"
    );

    Some(CompatibilityReport {
        from_track: from_track.track_uuid,
        to_track: to_track.track_uuid,
        dual_mode: dual,
        semantic_similarity: sem_sim,
        edge_cost,
    })
}

fn admissible_heuristic(
    ctx: &BridgeSearchCtx<'_>,
    node_bpm: f32,
    node_key: Option<MusicalKey>,
    min_edges_floor: usize,
) -> f32 {
    let tp = &ctx.style.compatibility.tempo_policy;
    let tempo_edges = if tp.tempo_reset_modes.is_empty() && !tp.allow_half_double_time {
        min_tempo_edges_needed(node_bpm, ctx.goal_bpm, ctx.max_single_pct)
    } else {
        1
    };

    let harmonic_edges = match (node_key, ctx.goal_key) {
        (Some(a), Some(b))
            if ctx.style.lint_profile.e004_harmonic_clash.severity == LintSeverity::Error
                && !ctx.style.compatibility.allow_atonal_cross_key =>
        {
            let (_, score) = score_camelot_pair(a, b);
            if score
                >= ctx
                    .style
                    .lint_profile
                    .e004_harmonic_clash
                    .min_harmonic_score
            {
                1
            } else {
                2
            }
        }
        _ => 1,
    };

    let min_edges = min_edges_floor.max(tempo_edges).max(harmonic_edges);
    #[allow(clippy::cast_precision_loss)]
    {
        (min_edges as f32) * HOP_BASE_COST
    }
}

fn min_tempo_edges_needed(from_bpm: f32, to_bpm: f32, max_single_pct: f32) -> usize {
    if !from_bpm.is_finite()
        || !to_bpm.is_finite()
        || from_bpm <= 0.0
        || to_bpm <= 0.0
        || max_single_pct <= 0.0
    {
        return usize::MAX / 2;
    }
    let ratio = f64::from(to_bpm) / f64::from(from_bpm);
    let log_gap = ratio.ln().abs();
    if log_gap <= 1e-9 {
        return 1;
    }
    let step_log = (1.0 + f64::from(max_single_pct)).ln();
    if step_log <= 1e-9 {
        return usize::MAX / 2;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let edges = (log_gap / step_log).ceil().max(1.0) as usize;
    edges
}

fn finalize_bridge_path(catalog: &PlannerCatalog, internal: InternalBridgePath) -> BridgePath {
    let hop_tracks: Vec<TrackId> = internal.nodes[1..internal.nodes.len() - 1]
        .iter()
        .map(|&idx| catalog.tracks()[idx].track_uuid)
        .collect();

    let edge_count = internal.edges.len().max(1);
    let score_sum: f32 = internal
        .edges
        .iter()
        .map(|e| e.dual_mode.best.total_score)
        .sum();
    #[allow(clippy::cast_precision_loss)]
    let mean_compat_score = (score_sum / (edge_count as f32)).clamp(0.0, 1.0);

    let stops: Vec<String> = internal
        .nodes
        .iter()
        .map(|&idx| {
            let t = &catalog.tracks()[idx];
            format!("{:.1} ({})", t.bpm, t.camelot().unwrap_or("?"))
        })
        .collect();
    let summary = format!("{}-hop bridge: {}", hop_tracks.len(), stops.join(" -> "));

    BridgePath {
        hop_tracks,
        edges: internal.edges,
        total_cost: internal.total_cost,
        mean_compat_score,
        summary,
    }
}

fn validate_bpm(bpm: f32, label: &str) -> Result<()> {
    if !bpm.is_finite() || bpm <= 0.0 {
        return Err(PlannerError::InvalidBpm {
            bpm,
            reason: format!("{label} must be finite and > 0"),
        });
    }
    Ok(())
}
