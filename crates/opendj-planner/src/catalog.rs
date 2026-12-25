//! Decoupled in-memory [`PlannerCatalog`] and pluggable [`SemanticScorer`] trait.
//!
//! Keeps `opendj-planner` strictly zero-SQLite and pure Rust while enabling `opendj-ai` and
//! `apps/desktop` to inject `opendj-db::EmbeddingIndex` (`LAION-CLAP`) cosine similarity at zero
//! coupling cost.

use std::collections::HashMap;

use opendj_core::{
    ATONAL_TONAL_STRENGTH_THRESHOLD_X1000, FunctionalRole, MusicalKey, PhraseLabel, TrackId,
    TrackPhrase, VocalClass,
};
use serde::{Deserialize, Serialize};

use crate::compat::TrackCompatView;
use crate::lint::LintTrackContext;
use crate::recipe::RecipeTrackContext;

/// Sentinel value stored in [`TrackHotMeta::key_idx`] when a track's musical key is unknown.
pub(crate) const UNKNOWN_KEY_IDX: u8 = 255;

/// Sentinel value stored in [`TrackHotMeta::role_idx`] when a track has no functional role.
pub(crate) const UNKNOWN_ROLE_IDX: u8 = 255;

/// Bit mask for `intro_atonal` inside [`TrackHotMeta::atonal_flags`].
pub(crate) const FLAG_INTRO_ATONAL: u8 = 0b01;

/// Bit mask for `outro_atonal` inside [`TrackHotMeta::atonal_flags`].
pub(crate) const FLAG_OUTRO_ATONAL: u8 = 0b10;

/// Portable track acoustic & metadata entry indexed inside [`PlannerCatalog`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogTrack {
    /// Portable `UUIDv4` track identifier used in [`crate::ir::SetPlan`] and AI tools.
    pub track_uuid: TrackId,
    /// Optional local SQLite row identifier (`tracks.id`) for hydrated desktop DTOs.
    #[serde(default)]
    pub track_id: Option<i64>,
    /// Track title.
    pub title: String,
    /// Primary artist string.
    pub artist: String,
    /// Interned normalized artist identifier (`0` = empty/unknown; `>= 1` assigned by [`PlannerCatalog`]).
    #[serde(default)]
    pub artist_id: u32,
    /// Native track tempo in BPM (finite and `> 0.0`).
    pub bpm: f32,
    /// Optional native musical key (convertible to/from Camelot notation via [`MusicalKey::camelot`]).
    #[serde(default)]
    pub key: Option<MusicalKey>,
    /// Total track duration in seconds.
    pub duration_sec: u32,
    /// Calibrated overall energy (`1..=100`).
    pub energy_overall: u8,
    /// Calibrated peak energy (`1..=100`).
    pub energy_peak: u8,
    /// Active bass density (`30..300 Hz`, `0..=100`).
    pub bass_density: u8,
    /// Active mid/vocal band density (`300..3,500 Hz`, `0..=100`).
    pub mid_density: u8,
    /// Beat-aligned kick-drum impulse strength (`0..=100`).
    pub kick_strength: u8,
    /// High-frequency percussion brightness (`0..=100`).
    pub perc_brightness: u8,
    /// Groove swing ratio scaled by `1000` (`500` = straight, `580+` = swung).
    pub groove_swing_x1000: u16,
    /// Fraction of track frames with vocal presence (`0..=1000`).
    pub vocal_ratio_x1000: u16,
    /// Coarse track-level vocal density class.
    pub vocal_class: VocalClass,
    /// Recommended intro mix-in length in 4/4 bars.
    pub intro_mix_bars: u16,
    /// Recommended outro mix-out length in 4/4 bars.
    pub outro_mix_bars: u16,
    /// Whether the intro mix-in window is percussion-only / atonal.
    pub intro_atonal: bool,
    /// Whether the outro mix-out window is percussion-only / atonal.
    pub outro_atonal: bool,
    /// Optional functional DJ set role.
    #[serde(default)]
    pub functional_role: Option<FunctionalRole>,
    /// Optional primary subgenre label (e.g. `"tech house"`, `"deep house"`, `"dnb"`).
    #[serde(default)]
    pub subgenre_primary: Option<String>,
    /// Free-form vibe/mood/crate tags.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional 0-indexed segmented phrases (`track_phrases`).
    #[serde(default)]
    pub phrases: Vec<TrackPhrase>,
}

impl CatalogTrack {
    /// Returns the track's Camelot key string (e.g. `"8A"`), if known.
    #[must_use]
    pub const fn camelot(&self) -> Option<&'static str> {
        match self.key {
            Some(key) => Some(key.camelot()),
            None => None,
        }
    }

    /// Computes approximate total beats from `duration_sec` and `bpm`, falling back to phrase end
    /// beats when larger.
    #[must_use]
    pub fn total_beats(&self) -> u32 {
        let from_duration = if self.bpm.is_finite() && self.bpm > 0.0 {
            let beats = (f64::from(self.duration_sec) * f64::from(self.bpm) / 60.0).round();
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                beats.clamp(16.0, f64::from(u32::MAX)) as u32
            }
        } else {
            128
        };
        let from_phrases = self.phrases.iter().map(|p| p.end_beat).max().unwrap_or(0);
        from_duration.max(from_phrases)
    }

    /// Computes approximate total 4/4 bars in this track.
    #[must_use]
    pub fn total_bars(&self) -> u32 {
        (self.total_beats() / 4).max(4)
    }

    /// Returns the recommended 0-indexed mix-in starting bar from segmented phrases or `0`.
    #[must_use]
    pub fn intro_mix_start_bar(&self) -> u32 {
        self.phrases
            .iter()
            .find(|p| p.is_mix_in_ok || p.label == PhraseLabel::Intro)
            .map_or(0, |p| p.start_bar)
    }

    /// Returns the recommended 0-indexed mix-out starting bar from segmented phrases or derived
    /// from `total_bars - outro_mix_bars`.
    #[must_use]
    pub fn outro_mix_start_bar(&self) -> u32 {
        if let Some(phrase) = self
            .phrases
            .iter()
            .rev()
            .find(|p| p.is_mix_out_ok || p.label == PhraseLabel::Outro)
        {
            return phrase.start_bar;
        }
        let outro = u32::from(self.outro_mix_bars.max(8));
        self.total_bars().saturating_sub(outro)
    }

    /// Returns an estimated track-level tonal strength (`0..=1000`).
    #[must_use]
    pub fn estimated_tonal_strength_x1000(&self) -> u16 {
        if !self.phrases.is_empty() {
            let sum: u32 = self
                .phrases
                .iter()
                .map(|p| u32::from(p.tonal_strength_x1000))
                .sum();
            let count = u32::try_from(self.phrases.len()).unwrap_or(1).max(1);
            return u16::try_from((sum / count).min(1_000)).unwrap_or(700);
        }
        if self.intro_atonal && self.outro_atonal {
            ATONAL_TONAL_STRENGTH_THRESHOLD_X1000.saturating_sub(80)
        } else {
            720
        }
    }

    /// Zero-copy conversion into a Phase-1 [`TrackCompatView`].
    #[must_use]
    pub fn as_compat_view(&self) -> TrackCompatView<'static> {
        TrackCompatView {
            bpm: self.bpm,
            key: self.key,
            key_confidence_x1000: Some(900),
            tonal_strength_x1000: self.estimated_tonal_strength_x1000(),
            energy_overall: self.energy_overall.clamp(1, 100),
            vocal_class: self.vocal_class,
            groove_swing_x1000: self.groove_swing_x1000,
            intro_atonal: self.intro_atonal,
            outro_atonal: self.outro_atonal,
            functional_role: self.functional_role,
            intro_embedding: None,
            outro_embedding: None,
        }
    }

    /// Zero-copy conversion into a Phase-1 [`RecipeTrackContext`] with explicit entry/exit bars.
    #[must_use]
    pub fn as_recipe_context(
        &self,
        intro_start_bar: u32,
        outro_start_bar: u32,
    ) -> RecipeTrackContext<'_> {
        RecipeTrackContext {
            compat: self.as_compat_view(),
            total_beats: self.total_beats(),
            intro_mix_start_bar: intro_start_bar,
            intro_mix_bars: self.intro_mix_bars,
            outro_mix_start_bar: outro_start_bar,
            outro_mix_bars: self.outro_mix_bars,
            phrases: &self.phrases,
        }
    }

    /// Zero-copy conversion into a Phase-1 [`LintTrackContext`].
    #[must_use]
    pub fn as_lint_context(&self) -> LintTrackContext<'_> {
        LintTrackContext {
            bpm: self.bpm,
            key: self.key,
            tonal_strength_x1000: self.estimated_tonal_strength_x1000(),
            energy_overall: self.energy_overall.clamp(1, 100),
            functional_role: self.functional_role,
            vocal_class: self.vocal_class,
            intro_atonal: self.intro_atonal,
            outro_atonal: self.outro_atonal,
            total_beats: self.total_beats(),
            beat_grid: None,
            phrases: &self.phrases,
            beat_features: &[],
            vocal_presence: None,
        }
    }
}

/// Cache-compact (`16` bytes) track metadata stored contiguously in BPM-sorted order for
/// sub-millisecond scans across 50,000+ track catalogs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TrackHotMeta {
    pub catalog_idx: u32,
    pub bpm: f32,
    pub duration_sec: u32,
    pub key_idx: u8,
    pub energy_overall: u8,
    pub atonal_flags: u8,
    pub role_idx: u8,
}

impl TrackHotMeta {
    #[must_use]
    pub(crate) fn from_track(catalog_idx: u32, track: &CatalogTrack) -> Self {
        let mut atonal_flags = 0_u8;
        if track.intro_atonal {
            atonal_flags |= FLAG_INTRO_ATONAL;
        }
        if track.outro_atonal {
            atonal_flags |= FLAG_OUTRO_ATONAL;
        }
        Self {
            catalog_idx,
            bpm: track.bpm,
            duration_sec: track.duration_sec,
            key_idx: track.key.map_or(UNKNOWN_KEY_IDX, MusicalKey::index),
            energy_overall: track.energy_overall.clamp(1, 100),
            atonal_flags,
            role_idx: role_to_u8(track.functional_role),
        }
    }

    #[must_use]
    pub(crate) const fn key(self) -> Option<MusicalKey> {
        if (self.key_idx as usize) < MusicalKey::ALL.len() {
            Some(MusicalKey::ALL[self.key_idx as usize])
        } else {
            None
        }
    }

    #[must_use]
    pub(crate) const fn is_intro_atonal(self) -> bool {
        (self.atonal_flags & FLAG_INTRO_ATONAL) != 0
    }

    #[must_use]
    pub(crate) const fn is_outro_atonal(self) -> bool {
        (self.atonal_flags & FLAG_OUTRO_ATONAL) != 0
    }

    #[must_use]
    pub(crate) const fn role(self) -> Option<FunctionalRole> {
        u8_to_role(self.role_idx)
    }
}

const fn role_to_u8(role: Option<FunctionalRole>) -> u8 {
    match role {
        Some(FunctionalRole::Opener) => 0,
        Some(FunctionalRole::Roller) => 1,
        Some(FunctionalRole::Bridge) => 2,
        Some(FunctionalRole::PeakWeapon) => 3,
        Some(FunctionalRole::Breather) => 4,
        None => UNKNOWN_ROLE_IDX,
    }
}

const fn u8_to_role(code: u8) -> Option<FunctionalRole> {
    match code {
        0 => Some(FunctionalRole::Opener),
        1 => Some(FunctionalRole::Roller),
        2 => Some(FunctionalRole::Bridge),
        3 => Some(FunctionalRole::PeakWeapon),
        4 => Some(FunctionalRole::Breather),
        _ => None,
    }
}

/// Normalizes an artist name for O(1) interned artist cooldown matching.
#[must_use]
pub fn normalize_artist_name(artist: &str) -> String {
    artist
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// Pre-indexed in-memory catalog built once from `Vec<CatalogTrack>` for fast set-arc solving,
/// bridge pathfinding, and `<20 ms` vibe-pivot exploration.
#[derive(Debug, Clone)]
pub struct PlannerCatalog {
    tracks: Vec<CatalogTrack>,
    uuid_to_idx: HashMap<TrackId, usize>,
    artist_intern: HashMap<String, u32>,
    bpm_sorted: Vec<(f32, usize)>,
    hot_bpm_sorted: Vec<TrackHotMeta>,
}

impl PlannerCatalog {
    /// Builds a [`PlannerCatalog`] from `tracks`, interning normalized artist names into dense
    /// `u32` IDs (`0` for empty artist names, `1..` for distinct normalized artists) and sorting
    /// the BPM index for `O(log N)` tempo-window prefiltering.
    #[must_use]
    pub fn new(mut tracks: Vec<CatalogTrack>) -> Self {
        let len = tracks.len();
        let mut uuid_to_idx = HashMap::with_capacity(len);
        let mut artist_intern: HashMap<String, u32> = HashMap::with_capacity(len / 4 + 16);
        let mut next_artist_id = 1_u32;

        for (idx, track) in tracks.iter_mut().enumerate() {
            let norm = normalize_artist_name(&track.artist);
            if norm.is_empty() {
                track.artist_id = 0;
            } else if let Some(&existing_id) = artist_intern.get(&norm) {
                track.artist_id = existing_id;
            } else {
                let assigned = next_artist_id;
                next_artist_id = next_artist_id.saturating_add(1);
                artist_intern.insert(norm, assigned);
                track.artist_id = assigned;
            }
            uuid_to_idx.entry(track.track_uuid).or_insert(idx);
        }

        let mut bpm_sorted: Vec<(f32, usize)> = tracks
            .iter()
            .enumerate()
            .map(|(idx, t)| {
                let bpm = if t.bpm.is_finite() && t.bpm > 0.0 {
                    t.bpm
                } else {
                    0.0
                };
                (bpm, idx)
            })
            .collect();
        bpm_sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let hot_bpm_sorted: Vec<TrackHotMeta> = bpm_sorted
            .iter()
            .map(|&(_, idx)| {
                let compact_idx = u32::try_from(idx).unwrap_or(u32::MAX);
                TrackHotMeta::from_track(compact_idx, &tracks[idx])
            })
            .collect();

        Self {
            tracks,
            uuid_to_idx,
            artist_intern,
            bpm_sorted,
            hot_bpm_sorted,
        }
    }

    /// Returns the total number of tracks indexed in this catalog.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tracks.len()
    }

    /// Returns `true` if this catalog contains zero tracks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    /// Returns the number of distinct non-empty interned artists in this catalog.
    #[must_use]
    pub fn distinct_artist_count(&self) -> usize {
        self.artist_intern.len()
    }

    /// Looks up the interned `artist_id` for a raw artist string, if present in the catalog.
    #[must_use]
    pub fn artist_id_for(&self, artist: &str) -> Option<u32> {
        let norm = normalize_artist_name(artist);
        self.artist_intern.get(&norm).copied()
    }

    /// Returns the full slice of catalog tracks in dense index order.
    #[must_use]
    pub fn tracks(&self) -> &[CatalogTrack] {
        &self.tracks
    }

    /// Looks up a track by compact index `idx`.
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<&CatalogTrack> {
        self.tracks.get(idx)
    }

    /// Looks up a track's compact index by portable [`TrackId`].
    #[must_use]
    pub fn index_of(&self, uuid: TrackId) -> Option<usize> {
        self.uuid_to_idx.get(&uuid).copied()
    }

    /// Looks up a [`CatalogTrack`] by portable [`TrackId`].
    #[must_use]
    pub fn get_by_uuid(&self, uuid: TrackId) -> Option<&CatalogTrack> {
        self.index_of(uuid).and_then(|idx| self.tracks.get(idx))
    }

    /// Returns an `O(log N)` slice of `(bpm, catalog_idx)` entries whose BPM lies within the
    /// inclusive range `[min_bpm, max_bpm]`.
    #[must_use]
    pub fn bpm_range_entries(&self, min_bpm: f32, max_bpm: f32) -> &[(f32, usize)] {
        if !min_bpm.is_finite() || !max_bpm.is_finite() || min_bpm > max_bpm {
            return &[];
        }
        let start = self.bpm_sorted.partition_point(|&(bpm, _)| bpm < min_bpm);
        let end = self.bpm_sorted.partition_point(|&(bpm, _)| bpm <= max_bpm);
        if start >= end {
            &[]
        } else {
            &self.bpm_sorted[start..end]
        }
    }

    /// Returns compact cache-friendly [`TrackHotMeta`] entries for all tracks in `[min_bpm, max_bpm]`.
    #[must_use]
    pub(crate) fn hot_bpm_range(&self, min_bpm: f32, max_bpm: f32) -> &[TrackHotMeta] {
        if !min_bpm.is_finite() || !max_bpm.is_finite() || min_bpm > max_bpm {
            return &[];
        }
        let start = self.bpm_sorted.partition_point(|&(bpm, _)| bpm < min_bpm);
        let end = self.bpm_sorted.partition_point(|&(bpm, _)| bpm <= max_bpm);
        if start >= end {
            &[]
        } else {
            &self.hot_bpm_sorted[start..end]
        }
    }

    /// Returns all [`TrackHotMeta`] entries in BPM-sorted order.
    #[must_use]
    pub(crate) fn all_hot_meta(&self) -> &[TrackHotMeta] {
        &self.hot_bpm_sorted
    }
}

/// Pluggable semantic audio and text-query similarity provider (`Send + Sync`).
///
/// Higher layers (`opendj-ai`, `apps/desktop`) implement this trait over
/// `opendj_db::EmbeddingIndex` (`LAION-CLAP` 512d vectors) while `opendj-planner` stays
/// zero-SQLite and pure Rust.
///
/// Returned similarity scores are expected in `[0.0, 1.0]` (higher = stronger semantic match);
/// raw negative cosine values are clamped to `0.0` by callers.
pub trait SemanticScorer: Send + Sync {
    /// Whole-track semantic similarity between tracks `a` and `b`.
    fn track_similarity(&self, a: TrackId, b: TrackId) -> Option<f32>;

    /// Asymmetric transition similarity between outgoing track `from`'s outro window and
    /// incoming track `to`'s intro window.
    fn outro_to_intro_similarity(&self, from: TrackId, to: TrackId) -> Option<f32>;

    /// Text/prompt query similarity between a vibe prompt `query_key` and candidate `track`.
    fn query_similarity(&self, query_key: &str, track: TrackId) -> Option<f32>;
}

/// Default zero-cost [`SemanticScorer`] returning `None` for every similarity query.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NoopSemanticScorer;

impl SemanticScorer for NoopSemanticScorer {
    fn track_similarity(&self, _a: TrackId, _b: TrackId) -> Option<f32> {
        None
    }

    fn outro_to_intro_similarity(&self, _from: TrackId, _to: TrackId) -> Option<f32> {
        None
    }

    fn query_similarity(&self, _query_key: &str, _track: TrackId) -> Option<f32> {
        None
    }
}

/// Clamps an optional similarity value into `[0.0, 1.0]`, dropping non-finite values.
#[must_use]
pub(crate) fn sanitize_similarity(raw: Option<f32>) -> Option<f32> {
    raw.filter(|v| v.is_finite()).map(|v| v.clamp(0.0, 1.0))
}
