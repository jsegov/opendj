//! Direct global cue baking proposal, hardware cap preview (`1 Active Loop / 10 Memory /
//! 8 Hot A–H` on CDJs; `16 Hot A–P` on Rekordbox Desktop), and deterministic conflict resolution.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::str::FromStr;

use opendj_core::{BeatGrid, Cue, CueColor, CueSlot, LoopFraction, MemoryCueColor, TrackId};
use serde::{Deserialize, Serialize};
use tracing::{debug, info};
use uuid::Uuid;

use crate::error::{PlannerError, Result};
use crate::profile::TransitionArchetype;
use crate::recipe::CompiledTransition;

/// Pioneer DJ / rekordbox hardware target profile governing cue slot caps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareTargetProfile {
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

impl HardwareTargetProfile {
    /// All 3 canonical hardware target profiles.
    pub const ALL: [Self; 3] = [Self::Cdj3000, Self::Cdj2000Nxs2, Self::RekordboxDesktop];

    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cdj3000 => "cdj3000",
            Self::Cdj2000Nxs2 => "cdj2000_nxs2",
            Self::RekordboxDesktop => "rekordbox_desktop",
        }
    }

    /// Maximum simultaneous Active Loops supported per track (`1` across all targets).
    #[must_use]
    pub const fn max_active_loops(self) -> usize {
        1
    }

    /// Maximum Memory Cues / Memory Loops supported per track (`10` across all targets).
    #[must_use]
    pub const fn max_memory_cues(self) -> usize {
        10
    }

    /// Maximum Hot Cue pads supported per track (`8` A–H on CDJs, `16` A–P on Rekordbox Desktop).
    #[must_use]
    pub const fn max_hot_cues(self) -> u8 {
        match self {
            Self::Cdj3000 | Self::Cdj2000Nxs2 => 8,
            Self::RekordboxDesktop => 16,
        }
    }
}

impl fmt::Display for HardwareTargetProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for HardwareTargetProfile {
    type Err = PlannerError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "cdj3000" => Ok(Self::Cdj3000),
            "cdj2000_nxs2" => Ok(Self::Cdj2000Nxs2),
            "rekordbox_desktop" => Ok(Self::RekordboxDesktop),
            _ => Err(PlannerError::InvalidEnumValue {
                kind: "HardwareTargetProfile",
                value: s.to_owned(),
            }),
        }
    }
}

/// Semantic role of a [`ProposedCue`] generated from a transition plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProposedCueKind {
    /// Incoming mix-in memory cue point.
    MixInMemory,
    /// Outgoing mix-out memory cue point.
    MixOutMemory,
    /// Outgoing outro Active Loop (`Kind == 4`, Pioneer Red `#E62828`).
    OutroActiveLoop,
    /// Hot cue marking a key drop entry point.
    DropHotCue,
    /// Hot cue marking the transition bass/mid swap pivot point.
    SwapHotCue,
    /// User- or agent-specified custom cue point.
    Custom,
}

/// Proposed cue point or loop derived from a transition before committing to global track cues.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProposedCue {
    /// Stable proposal item identifier for mapping user conflict resolutions.
    pub id: Uuid,
    /// Semantic cue role.
    pub kind: ProposedCueKind,
    /// Target memory or hot cue slot (`CueSlot::Memory` or `CueSlot::Hot(0..=15)`).
    pub slot: CueSlot,
    /// Whether this proposal should be baked as a rekordbox Memory Active Loop (`Kind == 4`).
    pub is_active_loop: bool,
    /// Zero-based beat index within the track.
    pub beat_index: u32,
    /// Cue or loop start timestamp in milliseconds.
    pub in_time_ms: u32,
    /// Optional loop end timestamp in milliseconds (`Some` for loops, `None` for point cues).
    pub out_time_ms: Option<u32>,
    /// Optional loop duration in beats (`4`, `8`, `16`, `32`).
    pub loop_beats: Option<u16>,
    /// Cue display color.
    pub color: CueColor,
    /// Human-readable cue comment stored in `PCP2` / `djmdCue`.
    pub comment: String,
}

impl ProposedCue {
    /// Converts this proposal into a validated [`opendj_core::Cue`].
    ///
    /// # Errors
    /// Returns [`PlannerError::Core`] if any `Cue` invariant fails.
    pub fn to_core_cue(&self) -> Result<Cue> {
        let loop_fraction = self
            .loop_beats
            .map(|beats| LoopFraction::new(beats, 1))
            .transpose()?;
        let cue = Cue {
            slot: self.slot,
            is_active_loop: self.is_active_loop,
            in_time_ms: self.in_time_ms,
            in_time_us: 0,
            out_time_ms: self.out_time_ms,
            out_time_us: 0,
            color: Some(self.color),
            comment: self.comment.clone(),
            loop_fraction,
            in_seek_info: None,
            out_seek_info: None,
            mpeg_info: None,
        };
        cue.validate()?;
        Ok(cue)
    }
}

/// Hardware cue category whose slot budget was exceeded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CueCapCategory {
    /// Single Active Loop cap (`1`).
    ActiveLoop,
    /// Memory Cue / Memory Loop cap (`10`).
    MemoryCue,
    /// Hot Cue pad cap (`8` on CDJs, `16` on Rekordbox Desktop).
    HotCue,
}

/// Conflict detection verdict for a single [`ProposedCue`] against existing global track cues.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BakeItemStatus {
    /// Safe to bake without overwriting any existing cue or exceeding hardware caps.
    Ready,
    /// Track already contains an Active Loop (`max_active_loops = 1`).
    ActiveLoopCollision {
        /// Timestamp of the existing Active Loop in milliseconds.
        existing_in_time_ms: u32,
        /// Existing Active Loop comment.
        existing_comment: String,
    },
    /// Target hot cue pad is already occupied on this track.
    HotCueSlotOverwrite {
        /// Zero-based hot cue pad index (`0..=15`).
        slot_index: u8,
        /// Timestamp of the existing hot cue in milliseconds.
        existing_in_time_ms: u32,
        /// Existing hot cue comment.
        existing_comment: String,
    },
    /// Track already has a memory cue at this timestamp (within `±5 ms`).
    MemoryCueTimeCollision {
        /// Timestamp of the existing memory cue in milliseconds.
        existing_in_time_ms: u32,
        /// Existing memory cue comment.
        existing_comment: String,
    },
    /// Baking this cue would exceed the target hardware's per-category slot cap.
    SlotCapExceeded {
        /// Category that hit its cap.
        category: CueCapCategory,
        /// Existing cue count in this category.
        existing_count: usize,
        /// Proposed cue count including this item.
        proposed_count: usize,
        /// Hardware cap for this category.
        cap: usize,
    },
    /// Proposed hot cue pad index exceeds the target hardware's pad bank (e.g., Pad I–P on CDJ-3000).
    CdjPadOutOfRange {
        /// Offending 0-based pad index.
        slot_index: u8,
        /// Target hardware's maximum hot cue count (`8`).
        max_hot_cues: u8,
    },
}

/// Canonical 5-variant user resolution choice for baking a [`ProposedCue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BakeResolution {
    /// Insert the proposed cue directly (only valid when no hardware cap or slot collision exists).
    Apply,
    /// Overwrite the colliding existing Active Loop, Hot Cue pad, or Memory Cue timestamp.
    ReplaceExisting,
    /// Move a colliding or out-of-range Hot Cue to the next lowest free hardware pad (`A–H` / `A–P`).
    RelocateToNextFreeSlot,
    /// Convert a colliding Active Loop into a standard non-active Memory Loop (`is_active_loop = false`).
    DowngradeToMemoryLoop,
    /// Skip baking this proposed cue while preserving existing track cues intact.
    Skip,
}

impl BakeResolution {
    /// All 5 canonical bake resolution variants.
    pub const ALL: [Self; 5] = [
        Self::Apply,
        Self::ReplaceExisting,
        Self::RelocateToNextFreeSlot,
        Self::DowngradeToMemoryLoop,
        Self::Skip,
    ];

    /// Returns the canonical `snake_case` wire string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Apply => "apply",
            Self::ReplaceExisting => "replace_existing",
            Self::RelocateToNextFreeSlot => "relocate_to_next_free_slot",
            Self::DowngradeToMemoryLoop => "downgrade_to_memory_loop",
            Self::Skip => "skip",
        }
    }
}

impl fmt::Display for BakeResolution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Preview entry pairing one [`ProposedCue`] with its detected status and selectable resolutions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BakePreviewItem {
    /// Original proposed cue.
    pub proposed: ProposedCue,
    /// Detected conflict or readiness status.
    pub status: BakeItemStatus,
    /// Allowed user resolution actions for this item.
    pub allowed_resolutions: Vec<BakeResolution>,
    /// Safest recommended default resolution.
    pub default_resolution: BakeResolution,
    /// Next available hot cue pad (`0..max_hot_cues`) when relocation is possible.
    pub suggested_free_hot_slot: Option<u8>,
}

/// Input bundle describing one track's existing global cues and proposed transition cues.
#[derive(Debug, Clone, Copy)]
pub struct TrackBakeInput<'a> {
    /// Portable track identifier.
    pub track_id: TrackId,
    /// Current global cues persisted for this track.
    pub existing_cues: &'a [Cue],
    /// Newly proposed transition cues to validate.
    pub proposed_cues: &'a [ProposedCue],
}

/// Per-track hardware cue bake preview report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackBakePreview {
    /// Portable track identifier.
    pub track_id: TrackId,
    /// Hardware target profile evaluated.
    pub profile: HardwareTargetProfile,
    /// Count of existing Active Loops on this track.
    pub existing_active_loops: usize,
    /// Count of existing Memory Cues / Memory Loops on this track.
    pub existing_memory_cues: usize,
    /// Count of existing Hot Cues on this track.
    pub existing_hot_cues: usize,
    /// Per-cue preview verdicts.
    pub items: Vec<BakePreviewItem>,
    /// `true` if at least one proposed cue has a non-[`BakeItemStatus::Ready`] status.
    pub has_conflicts: bool,
}

/// Aggregated cue bake preview report across one or more tracks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BakePreviewReport {
    /// Hardware target profile evaluated.
    pub profile: HardwareTargetProfile,
    /// Individual track previews.
    pub tracks: Vec<TrackBakePreview>,
    /// Total number of proposed cues across all tracks.
    pub total_proposed: usize,
    /// Total number of conflict-free (`Ready`) cues.
    pub total_ready: usize,
    /// Total number of conflicting cues requiring confirmation/resolution.
    pub total_conflicts: usize,
}

/// Result of applying explicit [`BakeResolution`] decisions onto a track's existing cue list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedBakePlan {
    /// Portable track identifier.
    pub track_id: TrackId,
    /// Hardware target profile enforced.
    pub profile: HardwareTargetProfile,
    /// Final validated cue list ready for atomic DB replacement.
    pub resulting_cues: Vec<Cue>,
    /// Number of cues applied cleanly via [`BakeResolution::Apply`].
    pub applied_count: usize,
    /// Number of cues applied via [`BakeResolution::ReplaceExisting`].
    pub replaced_count: usize,
    /// Number of hot cues relocated via [`BakeResolution::RelocateToNextFreeSlot`].
    pub relocated_count: usize,
    /// Number of active loops downgraded via [`BakeResolution::DowngradeToMemoryLoop`].
    pub downgraded_count: usize,
    /// Number of proposed cues skipped via [`BakeResolution::Skip`].
    pub skipped_count: usize,
}

/// Beat-to-millisecond timing context for generating transition cue proposals.
#[derive(Debug, Clone, Copy)]
pub struct CueTimingContext<'a> {
    /// Track BPM used when no beatgrid is present or beat index extends beyond grid entries.
    pub bpm: f32,
    /// Optional beatgrid for exact beat timestamps.
    pub beat_grid: Option<&'a BeatGrid>,
}

/// Proposes outgoing and incoming hardware cues (`MixOutMemory`, `OutroActiveLoop`, `MixInMemory`,
/// and optional `SwapHotCue`/`DropHotCue`) from a [`CompiledTransition`].
///
/// Returns `(outgoing_proposed_cues, incoming_proposed_cues)`.
#[must_use]
pub fn propose_transition_cues(
    transition: &CompiledTransition,
    outgoing_timing: CueTimingContext<'_>,
    incoming_timing: CueTimingContext<'_>,
) -> (Vec<ProposedCue>, Vec<ProposedCue>) {
    let mut outgoing = Vec::new();
    let mut incoming = Vec::new();

    // Outgoing Mix Out Memory Cue (Orange) unless an outro loop starts at the exact same beat,
    // in which case the Outro Active Loop itself serves as the Mix Out memory marker (avoiding a
    // memory cue timestamp collision on the same beat).
    let loop_starts_at_mix_out = transition
        .outro_loop
        .as_ref()
        .is_some_and(|spec| spec.outgoing_start_beat == transition.outgoing_start_beat);

    if !loop_starts_at_mix_out {
        let mix_out_ms = beat_to_ms(outgoing_timing, transition.outgoing_start_beat);
        outgoing.push(ProposedCue {
            id: Uuid::new_v4(),
            kind: ProposedCueKind::MixOutMemory,
            slot: CueSlot::Memory,
            is_active_loop: false,
            beat_index: transition.outgoing_start_beat,
            in_time_ms: mix_out_ms,
            out_time_ms: None,
            loop_beats: None,
            color: CueColor::from_memory(MemoryCueColor::Orange),
            comment: format!("Mix Out ({})", transition.archetype),
        });
    }

    // Optional Outgoing Active Loop (Pioneer Red #E62828, Kind == 4).
    if let Some(loop_spec) = &transition.outro_loop {
        let in_ms = beat_to_ms(outgoing_timing, loop_spec.outgoing_start_beat);
        let out_beat = loop_spec
            .outgoing_start_beat
            .saturating_add(u32::from(loop_spec.length_beats));
        let out_ms = beat_to_ms(outgoing_timing, out_beat).max(in_ms + 1);
        outgoing.push(ProposedCue {
            id: Uuid::new_v4(),
            kind: ProposedCueKind::OutroActiveLoop,
            slot: CueSlot::Memory,
            is_active_loop: loop_spec.bake_as_active_loop,
            beat_index: loop_spec.outgoing_start_beat,
            in_time_ms: in_ms,
            out_time_ms: Some(out_ms),
            loop_beats: Some(loop_spec.length_beats),
            color: CueColor::from_memory(MemoryCueColor::Red),
            comment: format!("Outro Loop ({} beats)", loop_spec.length_beats),
        });
    }

    // Incoming Mix In Memory Cue (Green).
    let mix_in_ms = beat_to_ms(incoming_timing, transition.incoming_start_beat);
    incoming.push(ProposedCue {
        id: Uuid::new_v4(),
        kind: ProposedCueKind::MixInMemory,
        slot: CueSlot::Memory,
        is_active_loop: false,
        beat_index: transition.incoming_start_beat,
        in_time_ms: mix_in_ms,
        out_time_ms: None,
        loop_beats: None,
        color: CueColor::from_memory(MemoryCueColor::Green),
        comment: format!("Mix In ({})", transition.archetype),
    });

    // Optional Incoming Hot Cue Pad A for swap/drop pivot markers.
    match transition.archetype {
        TransitionArchetype::DropSwap | TransitionArchetype::DoubleDrop => {
            let drop_beat = transition
                .incoming_start_beat
                .saturating_add(transition.swap_rel_beat);
            incoming.push(ProposedCue {
                id: Uuid::new_v4(),
                kind: ProposedCueKind::DropHotCue,
                slot: CueSlot::Hot(0),
                is_active_loop: false,
                beat_index: drop_beat,
                in_time_ms: beat_to_ms(incoming_timing, drop_beat),
                out_time_ms: None,
                loop_beats: None,
                color: CueColor::default_for_hot_cue(0, false),
                comment: "Drop Entry".to_owned(),
            });
        }
        TransitionArchetype::BassSwap
        | TransitionArchetype::VocalMidScoop
        | TransitionArchetype::HpfWashout
        | TransitionArchetype::LpfReveal => {
            let swap_beat = transition
                .incoming_start_beat
                .saturating_add(transition.swap_rel_beat);
            incoming.push(ProposedCue {
                id: Uuid::new_v4(),
                kind: ProposedCueKind::SwapHotCue,
                slot: CueSlot::Hot(0),
                is_active_loop: false,
                beat_index: swap_beat,
                in_time_ms: beat_to_ms(incoming_timing, swap_beat),
                out_time_ms: None,
                loop_beats: None,
                color: CueColor::default_for_hot_cue(0, false),
                comment: "Bass Swap Pivot".to_owned(),
            });
        }
        _ => {}
    }

    debug!(
        archetype = %transition.archetype,
        outgoing_cues = outgoing.len(),
        incoming_cues = incoming.len(),
        "proposed transition cues"
    );

    (outgoing, incoming)
}

/// Inspects proposed cues against existing global track cues under `profile` hardware caps
/// (`1 Active Loop`, `10 Memory`, `8 Hot A–H` on CDJs or `16 Hot A–P` on Rekordbox Desktop).
#[must_use]
pub fn preview_bake_cues(
    tracks: &[TrackBakeInput<'_>],
    profile: HardwareTargetProfile,
) -> BakePreviewReport {
    let mut track_previews = Vec::with_capacity(tracks.len());
    let mut total_proposed = 0_usize;
    let mut total_ready = 0_usize;
    let mut total_conflicts = 0_usize;

    for track in tracks {
        let preview = preview_single_track(track, profile);
        for item in &preview.items {
            total_proposed += 1;
            if matches!(item.status, BakeItemStatus::Ready) {
                total_ready += 1;
            } else {
                total_conflicts += 1;
            }
        }
        track_previews.push(preview);
    }

    info!(
        profile = %profile,
        tracks = track_previews.len(),
        total_proposed,
        total_ready,
        total_conflicts,
        "generated CDJ cue bake preview report"
    );

    BakePreviewReport {
        profile,
        tracks: track_previews,
        total_proposed,
        total_ready,
        total_conflicts,
    }
}

/// Applies selected [`BakeResolution`] decisions onto `existing_cues` while strictly enforcing
/// `preview.profile` hardware slot caps and `opendj_core::Cue::validate()`.
///
/// Any proposed cue ID absent from `resolutions` uses its `item.default_resolution`.
///
/// # Errors
/// Returns [`PlannerError::InvalidBakeRequest`] if a requested resolution is incompatible with
/// the conflict status or would exceed hardware caps, or [`PlannerError::Core`] if cue
/// validation fails.
#[allow(clippy::too_many_lines)]
pub fn resolve_bake_operations(
    existing_cues: &[Cue],
    preview: &TrackBakePreview,
    resolutions: &[(Uuid, BakeResolution)],
) -> Result<ResolvedBakePlan> {
    let resolution_map: HashMap<Uuid, BakeResolution> = resolutions.iter().copied().collect();
    let profile = preview.profile;
    let max_hot = profile.max_hot_cues();
    let max_mem = profile.max_memory_cues();
    let max_active = profile.max_active_loops();

    let mut cues = existing_cues.to_vec();
    let mut applied_count = 0_usize;
    let mut replaced_count = 0_usize;
    let mut relocated_count = 0_usize;
    let mut downgraded_count = 0_usize;
    let mut skipped_count = 0_usize;

    for item in &preview.items {
        let chosen = resolution_map
            .get(&item.proposed.id)
            .copied()
            .unwrap_or(item.default_resolution);

        match chosen {
            BakeResolution::Skip => {
                skipped_count += 1;
            }
            BakeResolution::Apply => {
                if !matches!(item.status, BakeItemStatus::Ready) {
                    return Err(PlannerError::InvalidBakeRequest(format!(
                        "cannot Apply conflicting cue '{}' (status: {:?})",
                        item.proposed.comment, item.status
                    )));
                }
                let core_cue = item.proposed.to_core_cue()?;
                ensure_can_append_cue(&cues, &core_cue, profile)?;
                cues.push(core_cue);
                applied_count += 1;
            }
            BakeResolution::ReplaceExisting => {
                let core_cue = item.proposed.to_core_cue()?;
                match core_cue.slot {
                    CueSlot::Hot(idx) => {
                        if idx >= max_hot {
                            return Err(PlannerError::InvalidBakeRequest(format!(
                                "cannot ReplaceExisting on out-of-range hot cue slot {idx} (max {max_hot})"
                            )));
                        }
                        cues.retain(|c| c.slot != CueSlot::Hot(idx));
                        cues.push(core_cue);
                        replaced_count += 1;
                    }
                    CueSlot::Memory => {
                        if core_cue.is_active_loop {
                            cues.retain(|c| !c.is_active_loop);
                        } else {
                            cues.retain(|c| {
                                !(c.slot == CueSlot::Memory
                                    && c.in_time_ms.abs_diff(core_cue.in_time_ms) <= 5)
                            });
                        }
                        let mem_count = cues.iter().filter(|c| c.slot == CueSlot::Memory).count();
                        if mem_count >= max_mem {
                            return Err(PlannerError::InvalidBakeRequest(format!(
                                "memory cue cap ({max_mem}) still exceeded after replacement"
                            )));
                        }
                        cues.push(core_cue);
                        replaced_count += 1;
                    }
                }
            }
            BakeResolution::RelocateToNextFreeSlot => {
                if !matches!(item.proposed.slot, CueSlot::Hot(_)) {
                    return Err(PlannerError::InvalidBakeRequest(format!(
                        "RelocateToNextFreeSlot only applies to hot cues, not {:?}",
                        item.proposed.slot
                    )));
                }
                let occupied: HashSet<u8> = cues
                    .iter()
                    .filter_map(|c| match c.slot {
                        CueSlot::Hot(idx) => Some(idx),
                        CueSlot::Memory => None,
                    })
                    .collect();
                let next_free = (0..max_hot)
                    .find(|idx| !occupied.contains(idx))
                    .ok_or_else(|| {
                        PlannerError::InvalidBakeRequest(format!(
                            "no free hot cue pad in 0..{max_hot} available for relocation"
                        ))
                    })?;
                let mut relocated = item.proposed.clone();
                relocated.slot = CueSlot::Hot(next_free);
                let core_cue = relocated.to_core_cue()?;
                cues.push(core_cue);
                relocated_count += 1;
            }
            BakeResolution::DowngradeToMemoryLoop => {
                if !item.proposed.is_active_loop || item.proposed.out_time_ms.is_none() {
                    return Err(PlannerError::InvalidBakeRequest(format!(
                        "DowngradeToMemoryLoop requires an active loop proposal with out_time_ms (got '{}')",
                        item.proposed.comment
                    )));
                }
                let mut downgraded = item.proposed.clone();
                downgraded.slot = CueSlot::Memory;
                downgraded.is_active_loop = false;
                let core_cue = downgraded.to_core_cue()?;
                let mem_count = cues.iter().filter(|c| c.slot == CueSlot::Memory).count();
                if mem_count >= max_mem {
                    return Err(PlannerError::InvalidBakeRequest(format!(
                        "cannot downgrade active loop: memory cue cap ({max_mem}) reached"
                    )));
                }
                cues.push(core_cue);
                downgraded_count += 1;
            }
        }
    }

    // Final hard hardware invariant check on active loops.
    let active_loops = cues.iter().filter(|c| c.is_active_loop).count();
    if active_loops > max_active {
        return Err(PlannerError::InvalidBakeRequest(format!(
            "resolved cue list violates max active loop cap ({active_loops} > {max_active})"
        )));
    }

    info!(
        track_id = %preview.track_id,
        profile = %profile,
        applied = applied_count,
        replaced = replaced_count,
        relocated = relocated_count,
        downgraded = downgraded_count,
        skipped = skipped_count,
        resulting_cues = cues.len(),
        "resolved CDJ cue bake operations"
    );

    Ok(ResolvedBakePlan {
        track_id: preview.track_id,
        profile,
        resulting_cues: cues,
        applied_count,
        replaced_count,
        relocated_count,
        downgraded_count,
        skipped_count,
    })
}

#[allow(clippy::too_many_lines)]
fn preview_single_track(
    input: &TrackBakeInput<'_>,
    profile: HardwareTargetProfile,
) -> TrackBakePreview {
    let max_active = profile.max_active_loops();
    let max_mem = profile.max_memory_cues();
    let max_hot = profile.max_hot_cues();

    let existing_active_loops = input
        .existing_cues
        .iter()
        .filter(|c| c.is_active_loop)
        .count();
    let existing_memory_cues = input
        .existing_cues
        .iter()
        .filter(|c| c.slot == CueSlot::Memory)
        .count();
    let existing_hot_cues = input
        .existing_cues
        .iter()
        .filter(|c| matches!(c.slot, CueSlot::Hot(_)))
        .count();

    let mut occupied_hot_slots: HashSet<u8> = input
        .existing_cues
        .iter()
        .filter_map(|c| match c.slot {
            CueSlot::Hot(idx) => Some(idx),
            CueSlot::Memory => None,
        })
        .collect();
    let mut running_active_loops = existing_active_loops;
    let mut running_memory_cues = existing_memory_cues;
    let mut running_memory_times: Vec<(u32, String)> = input
        .existing_cues
        .iter()
        .filter(|c| c.slot == CueSlot::Memory)
        .map(|c| (c.in_time_ms, c.comment.clone()))
        .collect();
    let mut running_active_info: Option<(u32, String)> = input
        .existing_cues
        .iter()
        .find(|c| c.is_active_loop)
        .map(|c| (c.in_time_ms, c.comment.clone()));

    let mut items = Vec::with_capacity(input.proposed_cues.len());
    let mut has_conflicts = false;

    for proposed in input.proposed_cues {
        let free_hot_slot = (0..max_hot).find(|idx| !occupied_hot_slots.contains(idx));

        let (status, allowed_resolutions, default_resolution) = match proposed.slot {
            CueSlot::Hot(idx) => {
                if idx >= max_hot {
                    let mut allowed = Vec::new();
                    let default_res = if free_hot_slot.is_some() {
                        allowed.push(BakeResolution::RelocateToNextFreeSlot);
                        allowed.push(BakeResolution::Skip);
                        BakeResolution::RelocateToNextFreeSlot
                    } else {
                        allowed.push(BakeResolution::Skip);
                        BakeResolution::Skip
                    };
                    (
                        BakeItemStatus::CdjPadOutOfRange {
                            slot_index: idx,
                            max_hot_cues: max_hot,
                        },
                        allowed,
                        default_res,
                    )
                } else if occupied_hot_slots.contains(&idx) {
                    let (existing_ms, existing_comment) = input
                        .existing_cues
                        .iter()
                        .find(|c| c.slot == CueSlot::Hot(idx))
                        .map_or((proposed.in_time_ms, "Proposed Hot Cue".to_owned()), |c| {
                            (c.in_time_ms, c.comment.clone())
                        });
                    let mut allowed = vec![BakeResolution::ReplaceExisting];
                    let default_res = if free_hot_slot.is_some() {
                        allowed.push(BakeResolution::RelocateToNextFreeSlot);
                        BakeResolution::RelocateToNextFreeSlot
                    } else {
                        BakeResolution::Skip
                    };
                    allowed.push(BakeResolution::Skip);
                    (
                        BakeItemStatus::HotCueSlotOverwrite {
                            slot_index: idx,
                            existing_in_time_ms: existing_ms,
                            existing_comment,
                        },
                        allowed,
                        default_res,
                    )
                } else if occupied_hot_slots
                    .iter()
                    .filter(|&&slot| slot < max_hot)
                    .count()
                    >= usize::from(max_hot)
                {
                    (
                        BakeItemStatus::SlotCapExceeded {
                            category: CueCapCategory::HotCue,
                            existing_count: existing_hot_cues,
                            proposed_count: occupied_hot_slots.len() + 1,
                            cap: usize::from(max_hot),
                        },
                        vec![BakeResolution::Skip],
                        BakeResolution::Skip,
                    )
                } else {
                    occupied_hot_slots.insert(idx);
                    (
                        BakeItemStatus::Ready,
                        vec![BakeResolution::Apply, BakeResolution::Skip],
                        BakeResolution::Apply,
                    )
                }
            }
            CueSlot::Memory => {
                if proposed.is_active_loop && running_active_loops >= max_active {
                    let (existing_ms, existing_comment) = running_active_info
                        .clone()
                        .unwrap_or((proposed.in_time_ms, "Existing Active Loop".to_owned()));
                    let mut allowed = vec![BakeResolution::ReplaceExisting];
                    let default_res =
                        if running_memory_cues < max_mem && proposed.out_time_ms.is_some() {
                            allowed.push(BakeResolution::DowngradeToMemoryLoop);
                            BakeResolution::DowngradeToMemoryLoop
                        } else {
                            BakeResolution::Skip
                        };
                    allowed.push(BakeResolution::Skip);
                    (
                        BakeItemStatus::ActiveLoopCollision {
                            existing_in_time_ms: existing_ms,
                            existing_comment,
                        },
                        allowed,
                        default_res,
                    )
                } else if let Some((existing_ms, existing_comment)) = running_memory_times
                    .iter()
                    .find(|(ms, _)| ms.abs_diff(proposed.in_time_ms) <= 5)
                    .cloned()
                {
                    (
                        BakeItemStatus::MemoryCueTimeCollision {
                            existing_in_time_ms: existing_ms,
                            existing_comment,
                        },
                        vec![BakeResolution::ReplaceExisting, BakeResolution::Skip],
                        BakeResolution::Skip,
                    )
                } else if running_memory_cues >= max_mem {
                    (
                        BakeItemStatus::SlotCapExceeded {
                            category: CueCapCategory::MemoryCue,
                            existing_count: existing_memory_cues,
                            proposed_count: running_memory_cues + 1,
                            cap: max_mem,
                        },
                        vec![BakeResolution::Skip],
                        BakeResolution::Skip,
                    )
                } else {
                    running_memory_cues += 1;
                    running_memory_times.push((proposed.in_time_ms, proposed.comment.clone()));
                    if proposed.is_active_loop {
                        running_active_loops += 1;
                        running_active_info = Some((proposed.in_time_ms, proposed.comment.clone()));
                    }
                    (
                        BakeItemStatus::Ready,
                        vec![BakeResolution::Apply, BakeResolution::Skip],
                        BakeResolution::Apply,
                    )
                }
            }
        };

        if !matches!(status, BakeItemStatus::Ready) {
            has_conflicts = true;
        }

        items.push(BakePreviewItem {
            proposed: proposed.clone(),
            status,
            allowed_resolutions,
            default_resolution,
            suggested_free_hot_slot: if matches!(proposed.slot, CueSlot::Hot(_)) {
                free_hot_slot
            } else {
                None
            },
        });
    }

    TrackBakePreview {
        track_id: input.track_id,
        profile,
        existing_active_loops,
        existing_memory_cues,
        existing_hot_cues,
        items,
        has_conflicts,
    }
}

fn ensure_can_append_cue(
    cues: &[Cue],
    new_cue: &Cue,
    profile: HardwareTargetProfile,
) -> Result<()> {
    match new_cue.slot {
        CueSlot::Hot(idx) => {
            if idx >= profile.max_hot_cues() {
                return Err(PlannerError::InvalidBakeRequest(format!(
                    "hot cue pad {idx} exceeds {} max {}",
                    profile,
                    profile.max_hot_cues()
                )));
            }
            if cues.iter().any(|c| c.slot == CueSlot::Hot(idx)) {
                return Err(PlannerError::InvalidBakeRequest(format!(
                    "hot cue pad {idx} is already occupied"
                )));
            }
        }
        CueSlot::Memory => {
            let mem_count = cues.iter().filter(|c| c.slot == CueSlot::Memory).count();
            if mem_count >= profile.max_memory_cues() {
                return Err(PlannerError::InvalidBakeRequest(format!(
                    "memory cue cap ({}) exceeded",
                    profile.max_memory_cues()
                )));
            }
            if new_cue.is_active_loop
                && cues.iter().filter(|c| c.is_active_loop).count() >= profile.max_active_loops()
            {
                return Err(PlannerError::InvalidBakeRequest(format!(
                    "active loop cap ({}) exceeded",
                    profile.max_active_loops()
                )));
            }
        }
    }
    Ok(())
}

fn beat_to_ms(timing: CueTimingContext<'_>, beat_index: u32) -> u32 {
    if let Some(grid) = timing.beat_grid
        && let Some(entry) = grid.entries.get(beat_index as usize)
    {
        return entry.time_ms;
    }
    if timing.bpm.is_finite() && timing.bpm > 0.0 {
        let ms = f64::from(beat_index) * (60_000.0 / f64::from(timing.bpm));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            ms.round().clamp(0.0, f64::from(u32::MAX)) as u32
        }
    } else {
        beat_index.saturating_mul(500)
    }
}
