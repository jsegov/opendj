//! Read-only SQLite V2 queries for `track_mir_features`, `track_phrases`, `track_embeddings`,
//! `track_mir_fts`, UUID ↔ `tracks.id` resolvers, bulk planner candidate loading, and versioned
//! `set_plans` / `set_plan_revisions` / `set_plan_track_refs` / `set_plan_messages`.

use std::collections::HashMap;
use std::str::FromStr;

use opendj_core::{
    EmbeddingQuant, EmbeddingScope, FunctionalRole, MusicalKey, PhraseLabel, TrackId,
    TrackMirFeatures, TrackPhrase, VocalClass, VocalSource, unpack_chroma,
};
use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, Row, params, params_from_iter};

use crate::reader::{
    TRACK_SELECT_COLS, build_safe_fts5_query, convert_raw_track_row, corrupt_int,
    extract_raw_track_row, opt_i64_to_i32, opt_i64_to_u16,
};
use crate::types::{
    BackfillTrackRef, EmbeddingBackfillRef, PlannerCandidateFilter, PlannerTrackSummary,
    SetPlanAuthor, SetPlanMessageRecord, SetPlanMessageRole, SetPlanRecord, SetPlanRevisionRecord,
    SetPlanWithRevision, TrackEmbeddingRecord, TrackMirBundle, TrackPage,
};
use crate::{DbError, Result};

const MIR_COLS_WITHOUT_BLOB: &str = "\
    m.mir_version, m.lra_x100, m.key_confidence_x1000, m.tonal_strength_x1000, m.chroma_blob, \
    m.energy_overall, m.energy_peak, m.bass_density, m.mid_density, m.kick_strength, \
    m.offbeat_bass_ratio, m.perc_brightness, m.groove_swing_x1000, m.breakdown_depth_db_x100, \
    m.vocal_ratio_x1000, m.vocal_class, m.vocal_source, m.intro_mix_start_bar, m.intro_mix_bars, \
    m.intro_atonal, m.outro_mix_start_bar, m.outro_mix_bars, m.outro_atonal, \
    m.phrase_confidence_x1000, m.bar_one_verified, m.segmenter_id, m.functional_role, \
    m.subgenre_primary, m.tags_json";

struct RawMirRow {
    mir_version: i64,
    lra_x100: Option<i64>,
    key_confidence_x1000: Option<i64>,
    tonal_strength_x1000: i64,
    chroma_blob: Option<Vec<u8>>,
    energy_overall: i64,
    energy_peak: i64,
    bass_density: i64,
    mid_density: i64,
    kick_strength: i64,
    offbeat_bass_ratio: i64,
    perc_brightness: i64,
    groove_swing_x1000: i64,
    breakdown_depth_db_x100: i64,
    vocal_ratio_x1000: i64,
    vocal_class: i64,
    vocal_source: String,
    intro_mix_start_bar: i64,
    intro_mix_bars: i64,
    intro_atonal: i64,
    outro_mix_start_bar: i64,
    outro_mix_bars: i64,
    outro_atonal: i64,
    phrase_confidence_x1000: i64,
    bar_one_verified: i64,
    segmenter_id: String,
    functional_role: Option<String>,
    subgenre_primary: Option<String>,
    tags_json: String,
    beat_features_blob: Option<Vec<u8>>,
}

fn extract_raw_mir_row(row: &Row<'_>, base: usize, with_blob: bool) -> rusqlite::Result<RawMirRow> {
    let beat_features_blob = if with_blob { row.get(base + 29)? } else { None };
    Ok(RawMirRow {
        mir_version: row.get(base)?,
        lra_x100: row.get(base + 1)?,
        key_confidence_x1000: row.get(base + 2)?,
        tonal_strength_x1000: row.get(base + 3)?,
        chroma_blob: row.get(base + 4)?,
        energy_overall: row.get(base + 5)?,
        energy_peak: row.get(base + 6)?,
        bass_density: row.get(base + 7)?,
        mid_density: row.get(base + 8)?,
        kick_strength: row.get(base + 9)?,
        offbeat_bass_ratio: row.get(base + 10)?,
        perc_brightness: row.get(base + 11)?,
        groove_swing_x1000: row.get(base + 12)?,
        breakdown_depth_db_x100: row.get(base + 13)?,
        vocal_ratio_x1000: row.get(base + 14)?,
        vocal_class: row.get(base + 15)?,
        vocal_source: row.get(base + 16)?,
        intro_mix_start_bar: row.get(base + 17)?,
        intro_mix_bars: row.get(base + 18)?,
        intro_atonal: row.get(base + 19)?,
        outro_mix_start_bar: row.get(base + 20)?,
        outro_mix_bars: row.get(base + 21)?,
        outro_atonal: row.get(base + 22)?,
        phrase_confidence_x1000: row.get(base + 23)?,
        bar_one_verified: row.get(base + 24)?,
        segmenter_id: row.get(base + 25)?,
        functional_role: row.get(base + 26)?,
        subgenre_primary: row.get(base + 27)?,
        tags_json: row.get(base + 28)?,
        beat_features_blob,
    })
}

#[allow(clippy::too_many_lines)]
fn convert_raw_mir_row(raw: RawMirRow) -> Result<TrackMirFeatures> {
    let mir_version = u16::try_from(raw.mir_version)
        .map_err(|_| corrupt_int("track_mir_features.mir_version", raw.mir_version))?;
    let lra_x100 = opt_i64_to_i32("track_mir_features.lra_x100", raw.lra_x100)?;
    let key_confidence_x1000 = opt_i64_to_u16(
        "track_mir_features.key_confidence_x1000",
        raw.key_confidence_x1000,
    )?;
    let tonal_strength_x1000 = u16::try_from(raw.tonal_strength_x1000).map_err(|_| {
        corrupt_int(
            "track_mir_features.tonal_strength_x1000",
            raw.tonal_strength_x1000,
        )
    })?;
    let chroma = raw.chroma_blob.as_deref().map(unpack_chroma).transpose()?;
    let energy_overall = u8::try_from(raw.energy_overall)
        .map_err(|_| corrupt_int("track_mir_features.energy_overall", raw.energy_overall))?;
    let energy_peak = u8::try_from(raw.energy_peak)
        .map_err(|_| corrupt_int("track_mir_features.energy_peak", raw.energy_peak))?;
    let bass_density = u8::try_from(raw.bass_density)
        .map_err(|_| corrupt_int("track_mir_features.bass_density", raw.bass_density))?;
    let mid_density = u8::try_from(raw.mid_density)
        .map_err(|_| corrupt_int("track_mir_features.mid_density", raw.mid_density))?;
    let kick_strength = u8::try_from(raw.kick_strength)
        .map_err(|_| corrupt_int("track_mir_features.kick_strength", raw.kick_strength))?;
    let offbeat_bass_ratio = u8::try_from(raw.offbeat_bass_ratio).map_err(|_| {
        corrupt_int(
            "track_mir_features.offbeat_bass_ratio",
            raw.offbeat_bass_ratio,
        )
    })?;
    let perc_brightness = u8::try_from(raw.perc_brightness)
        .map_err(|_| corrupt_int("track_mir_features.perc_brightness", raw.perc_brightness))?;
    let groove_swing_x1000 = u16::try_from(raw.groove_swing_x1000).map_err(|_| {
        corrupt_int(
            "track_mir_features.groove_swing_x1000",
            raw.groove_swing_x1000,
        )
    })?;
    let breakdown_depth_db_x100 = i32::try_from(raw.breakdown_depth_db_x100).map_err(|_| {
        corrupt_int(
            "track_mir_features.breakdown_depth_db_x100",
            raw.breakdown_depth_db_x100,
        )
    })?;
    let vocal_ratio_x1000 = u16::try_from(raw.vocal_ratio_x1000).map_err(|_| {
        corrupt_int(
            "track_mir_features.vocal_ratio_x1000",
            raw.vocal_ratio_x1000,
        )
    })?;
    let vocal_class_u8 = u8::try_from(raw.vocal_class)
        .map_err(|_| corrupt_int("track_mir_features.vocal_class", raw.vocal_class))?;
    let vocal_class = VocalClass::from_u8(vocal_class_u8)?;
    let vocal_source = VocalSource::from_str(&raw.vocal_source)?;
    let intro_mix_start_bar = u32::try_from(raw.intro_mix_start_bar).map_err(|_| {
        corrupt_int(
            "track_mir_features.intro_mix_start_bar",
            raw.intro_mix_start_bar,
        )
    })?;
    let intro_mix_bars = u16::try_from(raw.intro_mix_bars)
        .map_err(|_| corrupt_int("track_mir_features.intro_mix_bars", raw.intro_mix_bars))?;
    let outro_mix_start_bar = u32::try_from(raw.outro_mix_start_bar).map_err(|_| {
        corrupt_int(
            "track_mir_features.outro_mix_start_bar",
            raw.outro_mix_start_bar,
        )
    })?;
    let outro_mix_bars = u16::try_from(raw.outro_mix_bars)
        .map_err(|_| corrupt_int("track_mir_features.outro_mix_bars", raw.outro_mix_bars))?;
    let phrase_confidence_x1000 = u16::try_from(raw.phrase_confidence_x1000).map_err(|_| {
        corrupt_int(
            "track_mir_features.phrase_confidence_x1000",
            raw.phrase_confidence_x1000,
        )
    })?;
    let functional_role = raw
        .functional_role
        .as_deref()
        .map(FunctionalRole::from_str)
        .transpose()?;

    let mir = TrackMirFeatures {
        mir_version,
        lra_x100,
        key_confidence_x1000,
        tonal_strength_x1000,
        chroma,
        energy_overall,
        energy_peak,
        bass_density,
        mid_density,
        kick_strength,
        offbeat_bass_ratio,
        perc_brightness,
        groove_swing_x1000,
        breakdown_depth_db_x100,
        vocal_ratio_x1000,
        vocal_class,
        vocal_source,
        intro_mix_start_bar,
        intro_mix_bars,
        intro_atonal: raw.intro_atonal != 0,
        outro_mix_start_bar,
        outro_mix_bars,
        outro_atonal: raw.outro_atonal != 0,
        phrase_confidence_x1000,
        bar_one_verified: raw.bar_one_verified != 0,
        segmenter_id: raw.segmenter_id,
        functional_role,
        subgenre_primary: raw.subgenre_primary,
        tags_json: raw.tags_json,
        beat_features_blob: raw.beat_features_blob,
    };
    mir.validate()?;
    Ok(mir)
}

/// Fetches a track's MIR features (`track_mir_features`, including `beat_features_blob`).
///
/// # Errors
/// Returns [`DbError`] if querying or validating persisted columns fails.
pub fn get_track_mir(conn: &Connection, track_id: i64) -> Result<Option<TrackMirFeatures>> {
    let sql = format!(
        "SELECT {MIR_COLS_WITHOUT_BLOB}, m.beat_features_blob \
         FROM track_mir_features m \
         WHERE m.track_id = ?1"
    );
    let raw = conn
        .query_row(&sql, params![track_id], |row| {
            extract_raw_mir_row(row, 0, true)
        })
        .optional()?;
    raw.map(convert_raw_mir_row).transpose()
}

/// Fetches all segmented phrases for `track_id` in ascending `phrase_index` order.
///
/// # Errors
/// Returns [`DbError`] if querying or decoding phrases fails.
#[allow(clippy::too_many_lines)]
pub fn get_track_phrases(conn: &Connection, track_id: i64) -> Result<Vec<TrackPhrase>> {
    let mut stmt = conn.prepare(
        "SELECT phrase_index, start_bar, end_bar, start_beat, end_beat, start_ms, end_ms, \
                label, pssi_kind, energy, lufs_x100, bass_energy, mid_energy, high_energy, \
                kick_presence, vocal_ratio_x1000, vocal_class, tonal_strength_x1000, \
                chroma_blob, is_mix_in_ok, is_mix_out_ok \
         FROM track_phrases \
         WHERE track_id = ?1 \
         ORDER BY phrase_index ASC",
    )?;

    let rows = stmt.query_map(params![track_id], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, i64>(1)?,
            row.get::<_, i64>(2)?,
            row.get::<_, i64>(3)?,
            row.get::<_, i64>(4)?,
            row.get::<_, i64>(5)?,
            row.get::<_, i64>(6)?,
            row.get::<_, String>(7)?,
            row.get::<_, i64>(8)?,
            row.get::<_, i64>(9)?,
            row.get::<_, i64>(10)?,
            row.get::<_, i64>(11)?,
            row.get::<_, i64>(12)?,
            row.get::<_, i64>(13)?,
            row.get::<_, i64>(14)?,
            row.get::<_, i64>(15)?,
            row.get::<_, i64>(16)?,
            row.get::<_, i64>(17)?,
            row.get::<_, Option<Vec<u8>>>(18)?,
            row.get::<_, i64>(19)?,
            row.get::<_, i64>(20)?,
        ))
    })?;

    let mut phrases = Vec::new();
    for row_res in rows {
        let (
            phrase_index,
            start_bar,
            end_bar,
            start_beat,
            end_beat,
            start_ms,
            end_ms,
            label_str,
            pssi_kind,
            energy,
            lufs_x100,
            bass_energy,
            mid_energy,
            high_energy,
            kick_presence,
            vocal_ratio_x1000,
            vocal_class_raw,
            tonal_strength_x1000,
            chroma_blob,
            is_mix_in_ok,
            is_mix_out_ok,
        ) = row_res?;

        let vocal_class_u8 = u8::try_from(vocal_class_raw)
            .map_err(|_| corrupt_int("track_phrases.vocal_class", vocal_class_raw))?;
        let phrase = TrackPhrase {
            phrase_index: u16::try_from(phrase_index)
                .map_err(|_| corrupt_int("track_phrases.phrase_index", phrase_index))?,
            start_bar: u32::try_from(start_bar)
                .map_err(|_| corrupt_int("track_phrases.start_bar", start_bar))?,
            end_bar: u32::try_from(end_bar)
                .map_err(|_| corrupt_int("track_phrases.end_bar", end_bar))?,
            start_beat: u32::try_from(start_beat)
                .map_err(|_| corrupt_int("track_phrases.start_beat", start_beat))?,
            end_beat: u32::try_from(end_beat)
                .map_err(|_| corrupt_int("track_phrases.end_beat", end_beat))?,
            start_ms: u32::try_from(start_ms)
                .map_err(|_| corrupt_int("track_phrases.start_ms", start_ms))?,
            end_ms: u32::try_from(end_ms)
                .map_err(|_| corrupt_int("track_phrases.end_ms", end_ms))?,
            label: PhraseLabel::from_str(&label_str)?,
            pssi_kind: u16::try_from(pssi_kind)
                .map_err(|_| corrupt_int("track_phrases.pssi_kind", pssi_kind))?,
            energy: u8::try_from(energy)
                .map_err(|_| corrupt_int("track_phrases.energy", energy))?,
            lufs_x100: i32::try_from(lufs_x100)
                .map_err(|_| corrupt_int("track_phrases.lufs_x100", lufs_x100))?,
            bass_energy: u8::try_from(bass_energy)
                .map_err(|_| corrupt_int("track_phrases.bass_energy", bass_energy))?,
            mid_energy: u8::try_from(mid_energy)
                .map_err(|_| corrupt_int("track_phrases.mid_energy", mid_energy))?,
            high_energy: u8::try_from(high_energy)
                .map_err(|_| corrupt_int("track_phrases.high_energy", high_energy))?,
            kick_presence: u8::try_from(kick_presence)
                .map_err(|_| corrupt_int("track_phrases.kick_presence", kick_presence))?,
            vocal_ratio_x1000: u16::try_from(vocal_ratio_x1000)
                .map_err(|_| corrupt_int("track_phrases.vocal_ratio_x1000", vocal_ratio_x1000))?,
            vocal_class: VocalClass::from_u8(vocal_class_u8)?,
            tonal_strength_x1000: u16::try_from(tonal_strength_x1000).map_err(|_| {
                corrupt_int("track_phrases.tonal_strength_x1000", tonal_strength_x1000)
            })?,
            chroma: chroma_blob.as_deref().map(unpack_chroma).transpose()?,
            is_mix_in_ok: is_mix_in_ok != 0,
            is_mix_out_ok: is_mix_out_ok != 0,
        };
        phrase.validate()?;
        phrases.push(phrase);
    }
    Ok(phrases)
}

/// Fetches combined `TrackMirFeatures` and `Vec<TrackPhrase>` for `track_id`, returning `None`
/// when `track_mir_features` has no row for `track_id`.
///
/// # Errors
/// Returns [`DbError`] if querying or decoding fails.
pub fn get_track_mir_and_phrases(
    conn: &Connection,
    track_id: i64,
) -> Result<Option<TrackMirBundle>> {
    let Some(mir) = get_track_mir(conn, track_id)? else {
        return Ok(None);
    };
    let phrases = get_track_phrases(conn, track_id)?;
    Ok(Some(TrackMirBundle { mir, phrases }))
}

/// Fetches all stored embeddings for `(track_id, model_id)`.
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn get_track_embeddings(
    conn: &Connection,
    track_id: i64,
    model_id: &str,
) -> Result<Vec<TrackEmbeddingRecord>> {
    let mut stmt = conn.prepare(
        "SELECT scope, dims, quant, vector, norm_scale, updated_at \
         FROM track_embeddings \
         WHERE track_id = ?1 AND model_id = ?2 \
         ORDER BY scope ASC",
    )?;
    let rows = stmt.query_map(params![track_id, model_id], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, i64>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, Vec<u8>>(3)?,
            row.get::<_, f64>(4)?,
            row.get::<_, i64>(5)?,
        ))
    })?;

    let mut out = Vec::new();
    for row_res in rows {
        let (scope_s, dims_raw, quant_s, vector, norm_scale_f64, updated_at) = row_res?;
        let dims =
            u32::try_from(dims_raw).map_err(|_| corrupt_int("track_embeddings.dims", dims_raw))?;
        #[allow(clippy::cast_possible_truncation)]
        let norm_scale = norm_scale_f64 as f32;
        out.push(TrackEmbeddingRecord {
            track_id,
            model_id: model_id.to_owned(),
            scope: EmbeddingScope::from_str(&scope_s)?,
            dims,
            quant: EmbeddingQuant::from_str(&quant_s)?,
            vector,
            norm_scale,
            updated_at,
        });
    }
    Ok(out)
}

/// Resolves a slice of portable [`TrackId`] UUIDs into their local `SQLite` `tracks.id` row IDs
/// in chunked `IN (...)` queries. Missing UUIDs are simply omitted from the returned map.
///
/// # Errors
/// Returns [`DbError`] on query or UUID parse failure.
pub fn resolve_track_ids_by_uuid(
    conn: &Connection,
    uuids: &[TrackId],
) -> Result<HashMap<TrackId, i64>> {
    let mut out = HashMap::with_capacity(uuids.len());
    if uuids.is_empty() {
        return Ok(out);
    }

    for chunk in uuids.chunks(500) {
        let placeholders = vec!["?"; chunk.len()].join(", ");
        let sql = format!("SELECT uuid, id FROM tracks WHERE uuid IN ({placeholders})");
        let params_vec: Vec<Value> = chunk.iter().map(|u| Value::Text(u.to_string())).collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(params_vec.iter()), |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })?;
        for row_res in rows {
            let (uuid_str, id) = row_res?;
            let uuid = TrackId::from_str(&uuid_str).map_err(|err| {
                DbError::DataCorruption(format!("invalid track UUID '{uuid_str}': {err}"))
            })?;
            out.insert(uuid, id);
        }
    }
    Ok(out)
}

/// Resolves a slice of local `SQLite` `tracks.id` row IDs into their portable [`TrackId`] UUIDs
/// in chunked `IN (...)` queries. Missing IDs are omitted from the returned map.
///
/// # Errors
/// Returns [`DbError`] on query or UUID parse failure.
pub fn resolve_track_uuids_by_id(
    conn: &Connection,
    track_ids: &[i64],
) -> Result<HashMap<i64, TrackId>> {
    let mut out = HashMap::with_capacity(track_ids.len());
    if track_ids.is_empty() {
        return Ok(out);
    }

    for chunk in track_ids.chunks(500) {
        let placeholders = vec!["?"; chunk.len()].join(", ");
        let sql = format!("SELECT id, uuid FROM tracks WHERE id IN ({placeholders})");
        let params_vec: Vec<Value> = chunk.iter().map(|&id| Value::Integer(id)).collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(params_vec.iter()), |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
        })?;
        for row_res in rows {
            let (id, uuid_str) = row_res?;
            let uuid = TrackId::from_str(&uuid_str).map_err(|err| {
                DbError::DataCorruption(format!("invalid track UUID '{uuid_str}': {err}"))
            })?;
            out.insert(id, uuid);
        }
    }
    Ok(out)
}

/// Bulk-loads joined `tracks + track_mir_features` planner candidates matching `filter`,
/// explicitly omitting `beat_features_blob` for sub-15 ms full-library hydration.
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
#[allow(clippy::too_many_lines)]
pub fn load_planner_candidates(
    conn: &Connection,
    filter: &PlannerCandidateFilter,
) -> Result<Vec<PlannerTrackSummary>> {
    let mut joins = String::from(
        "FROM tracks t \
         JOIN track_mir_features m ON m.track_id = t.id",
    );
    let mut conditions: Vec<&'static str> = Vec::new();
    let mut params_vec: Vec<Value> = Vec::new();

    if let Some(playlist_id) = filter.playlist_id {
        joins.push_str(" JOIN playlist_tracks pt ON pt.track_id = t.id");
        conditions.push("pt.playlist_id = ?");
        params_vec.push(Value::Integer(playlist_id));
    }
    if let Some((min_bpm, max_bpm)) = filter.bpm_range_x100 {
        conditions.push("t.bpm_x100 >= ? AND t.bpm_x100 <= ?");
        params_vec.push(Value::Integer(i64::from(min_bpm)));
        params_vec.push(Value::Integer(i64::from(max_bpm)));
    }
    if let Some((min_e, max_e)) = filter.energy_range {
        conditions.push("m.energy_overall >= ? AND m.energy_overall <= ?");
        params_vec.push(Value::Integer(i64::from(min_e)));
        params_vec.push(Value::Integer(i64::from(max_e)));
    }
    if let Some(max_vocal) = filter.max_vocal_class {
        conditions.push("m.vocal_class <= ?");
        params_vec.push(Value::Integer(i64::from(max_vocal.as_u8())));
    }
    if let Some(min_in) = filter.min_intro_mix_bars {
        conditions.push("m.intro_mix_bars >= ?");
        params_vec.push(Value::Integer(i64::from(min_in)));
    }
    if let Some(min_out) = filter.min_outro_mix_bars {
        conditions.push("m.outro_mix_bars >= ?");
        params_vec.push(Value::Integer(i64::from(min_out)));
    }
    if let Some(role) = filter.functional_role {
        conditions.push("m.functional_role = ?");
        params_vec.push(Value::Text(role.as_str().to_owned()));
    }
    if let Some(ref subgenre) = filter.subgenre_primary {
        conditions.push("LOWER(m.subgenre_primary) = LOWER(?)");
        params_vec.push(Value::Text(subgenre.clone()));
    }

    let where_clause = if conditions.is_empty() {
        String::new()
    } else {
        format!(" WHERE {}", conditions.join(" AND "))
    };
    let limit_clause = if let Some(limit) = filter.limit {
        params_vec.push(Value::Integer(i64::try_from(limit).unwrap_or(i64::MAX)));
        " LIMIT ?"
    } else {
        ""
    };

    let sql = format!(
        "SELECT DISTINCT t.id, t.uuid, t.title, t.artist, t.genre, t.duration_ms, t.bpm_x100, \
                t.musical_key_id, t.lufs_x100, t.rating, {MIR_COLS_WITHOUT_BLOB} \
         {joins}{where_clause} \
         ORDER BY t.id ASC{limit_clause}"
    );

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params_from_iter(params_vec.iter()), |row| {
        let track_id: i64 = row.get(0)?;
        let uuid: String = row.get(1)?;
        let title: String = row.get(2)?;
        let artist: String = row.get(3)?;
        let genre: Option<String> = row.get(4)?;
        let duration_ms: i64 = row.get(5)?;
        let bpm_x100: Option<i64> = row.get(6)?;
        let musical_key_id: Option<i64> = row.get(7)?;
        let lufs_x100: Option<i64> = row.get(8)?;
        let rating: i64 = row.get(9)?;
        let raw_mir = extract_raw_mir_row(row, 10, false)?;
        Ok((
            track_id,
            uuid,
            title,
            artist,
            genre,
            duration_ms,
            bpm_x100,
            musical_key_id,
            lufs_x100,
            rating,
            raw_mir,
        ))
    })?;

    let mut out = Vec::new();
    for row_res in rows {
        let (
            track_id,
            uuid_str,
            title,
            artist,
            genre,
            duration_ms_raw,
            bpm_raw,
            key_raw,
            lufs_raw,
            rating_raw,
            raw_mir,
        ) = row_res?;

        let track_uuid = TrackId::from_str(&uuid_str).map_err(|err| {
            DbError::DataCorruption(format!("invalid track UUID '{uuid_str}': {err}"))
        })?;
        let duration_ms = u32::try_from(duration_ms_raw)
            .map_err(|_| corrupt_int("tracks.duration_ms", duration_ms_raw))?;
        let bpm_x100 = opt_i64_to_u16("tracks.bpm_x100", bpm_raw)?;
        let key = key_raw
            .map(|v| {
                let idx = u8::try_from(v).map_err(|_| corrupt_int("tracks.musical_key_id", v))?;
                MusicalKey::from_index(idx).map_err(DbError::from)
            })
            .transpose()?;
        let lufs_x100 = opt_i64_to_i32("tracks.lufs_x100", lufs_raw)?;
        let rating =
            u8::try_from(rating_raw).map_err(|_| corrupt_int("tracks.rating", rating_raw))?;
        let mir = convert_raw_mir_row(raw_mir)?;

        out.push(PlannerTrackSummary {
            track_id,
            track_uuid,
            title,
            artist,
            genre,
            duration_ms,
            bpm_x100,
            key,
            lufs_x100,
            rating,
            mir,
        });
    }
    Ok(out)
}

/// Executes a unified FTS5 search combining `tracks_fts` (metadata) and `track_mir_fts`
/// (`subgenre_primary`, `functional_role`, `tags_json`) via `UNION`, deduplicated and ranked by
/// best `bm25` score.
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn search_tracks_mir_fts(
    conn: &Connection,
    query: &str,
    offset: u64,
    limit: u64,
) -> Result<TrackPage> {
    let Some(fts_expr) = build_safe_fts5_query(query) else {
        return Ok(TrackPage {
            tracks: Vec::new(),
            total_count: 0,
            offset,
            limit,
        });
    };

    let total_raw: i64 = conn.query_row(
        "SELECT COUNT(*) FROM ( \
             SELECT rowid AS id FROM tracks_fts WHERE tracks_fts MATCH ?1 \
             UNION \
             SELECT rowid AS id FROM track_mir_fts WHERE track_mir_fts MATCH ?1 \
         )",
        params![fts_expr],
        |row| row.get(0),
    )?;
    let total_count =
        u64::try_from(total_raw).map_err(|_| corrupt_int("mir_fts_count", total_raw))?;

    let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
    let offset_i64 = i64::try_from(offset).unwrap_or(i64::MAX);

    let sql = format!(
        "WITH matched AS ( \
             SELECT rowid AS track_id, bm25(tracks_fts) AS rank \
             FROM tracks_fts WHERE tracks_fts MATCH ?1 \
             UNION ALL \
             SELECT rowid AS track_id, bm25(track_mir_fts) AS rank \
             FROM track_mir_fts WHERE track_mir_fts MATCH ?1 \
         ), \
         dedup AS ( \
             SELECT track_id, MIN(rank) AS best_rank \
             FROM matched GROUP BY track_id \
         ) \
         SELECT {TRACK_SELECT_COLS} \
         FROM dedup \
         JOIN tracks t ON t.id = dedup.track_id \
         ORDER BY dedup.best_rank ASC, t.id ASC \
         LIMIT ?2 OFFSET ?3"
    );

    let mut stmt = conn.prepare(&sql)?;
    let raw_rows = stmt.query_map(
        params![fts_expr, limit_i64, offset_i64],
        extract_raw_track_row,
    )?;

    let mut tracks = Vec::new();
    for row_res in raw_rows {
        tracks.push(convert_raw_track_row(row_res?)?);
    }

    Ok(TrackPage {
        tracks,
        total_count,
        offset,
        limit,
    })
}

/// Lists already-analyzed tracks missing MIR features or below `target_mir_version`.
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn list_tracks_needing_mir_backfill(
    conn: &Connection,
    target_mir_version: u16,
    limit: usize,
) -> Result<Vec<BackfillTrackRef>> {
    let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
    let mut stmt = conn.prepare(
        "SELECT t.id, t.uuid, t.file_path, t.anlz_dir, m.mir_version \
         FROM tracks t \
         LEFT JOIN track_mir_features m ON m.track_id = t.id \
         WHERE t.analyzed_at IS NOT NULL \
           AND (m.track_id IS NULL OR m.mir_version < ?1) \
         ORDER BY CASE WHEN m.track_id IS NULL THEN 0 ELSE 1 END ASC, t.id ASC \
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![i64::from(target_mir_version), limit_i64], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, Option<String>>(3)?,
            row.get::<_, Option<i64>>(4)?,
        ))
    })?;

    let mut out = Vec::new();
    for row_res in rows {
        let (track_id, uuid_str, file_path, anlz_dir, ver_opt) = row_res?;
        let track_uuid = TrackId::from_str(&uuid_str).map_err(|err| {
            DbError::DataCorruption(format!("invalid track UUID '{uuid_str}': {err}"))
        })?;
        let current_mir_version = opt_i64_to_u16("track_mir_features.mir_version", ver_opt)?;
        out.push(BackfillTrackRef {
            track_id,
            track_uuid,
            file_path,
            anlz_dir,
            current_mir_version,
        });
    }
    Ok(out)
}

/// Lists analyzed tracks lacking a `'track'` scope embedding for `model_id`, prioritizing tracks
/// in `priority_playlist_id` first when provided.
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn list_tracks_needing_embeddings(
    conn: &Connection,
    model_id: &str,
    priority_playlist_id: Option<i64>,
    limit: usize,
) -> Result<Vec<EmbeddingBackfillRef>> {
    let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
    let mut stmt = if priority_playlist_id.is_some() {
        conn.prepare(
            "SELECT t.id, t.uuid, t.file_path, t.duration_ms, t.anlz_dir \
             FROM tracks t \
             LEFT JOIN ( \
                 SELECT track_id, MIN(position) AS pos \
                 FROM playlist_tracks \
                 WHERE playlist_id = ?2 \
                 GROUP BY track_id \
             ) prio ON prio.track_id = t.id \
             WHERE t.analyzed_at IS NOT NULL \
               AND NOT EXISTS ( \
                   SELECT 1 FROM track_embeddings e \
                   WHERE e.track_id = t.id AND e.model_id = ?1 AND e.scope = 'track' \
               ) \
             ORDER BY CASE WHEN prio.pos IS NOT NULL THEN 0 ELSE 1 END ASC, \
                      COALESCE(prio.pos, 2147483647) ASC, \
                      t.id ASC \
             LIMIT ?3",
        )?
    } else {
        conn.prepare(
            "SELECT t.id, t.uuid, t.file_path, t.duration_ms, t.anlz_dir \
             FROM tracks t \
             WHERE t.analyzed_at IS NOT NULL \
               AND NOT EXISTS ( \
                   SELECT 1 FROM track_embeddings e \
                   WHERE e.track_id = t.id AND e.model_id = ?1 AND e.scope = 'track' \
               ) \
             ORDER BY t.id ASC \
             LIMIT ?2",
        )?
    };

    let map_row = |row: &Row<'_>| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, i64>(3)?,
            row.get::<_, Option<String>>(4)?,
        ))
    };

    let raw_rows: Vec<_> = if let Some(pl_id) = priority_playlist_id {
        stmt.query_map(params![model_id, pl_id, limit_i64], map_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?
    } else {
        stmt.query_map(params![model_id, limit_i64], map_row)?
            .collect::<std::result::Result<Vec<_>, _>>()?
    };

    let mut out = Vec::with_capacity(raw_rows.len());
    for (track_id, uuid_str, file_path, dur_raw, anlz_dir) in raw_rows {
        let track_uuid = TrackId::from_str(&uuid_str).map_err(|err| {
            DbError::DataCorruption(format!("invalid track UUID '{uuid_str}': {err}"))
        })?;
        let duration_ms =
            u32::try_from(dur_raw).map_err(|_| corrupt_int("tracks.duration_ms", dur_raw))?;
        out.push(EmbeddingBackfillRef {
            track_id,
            track_uuid,
            file_path,
            duration_ms,
            anlz_dir,
        });
    }
    Ok(out)
}

// =============================================================================
// Set Plans, Revisions, Track Refs, and Messages Read Queries
// =============================================================================

fn extract_set_plan_row(row: &Row<'_>) -> rusqlite::Result<SetPlanRecordRaw> {
    Ok(SetPlanRecordRaw {
        id: row.get(0)?,
        title: row.get(1)?,
        prompt: row.get(2)?,
        style_profile_id: row.get(3)?,
        target_duration_sec: row.get(4)?,
        target_track_count: row.get(5)?,
        active_revision: row.get(6)?,
        created_at: row.get(7)?,
        updated_at: row.get(8)?,
    })
}

struct SetPlanRecordRaw {
    id: String,
    title: String,
    prompt: String,
    style_profile_id: String,
    target_duration_sec: Option<i64>,
    target_track_count: Option<i64>,
    active_revision: i64,
    created_at: i64,
    updated_at: i64,
}

fn convert_set_plan_row(raw: SetPlanRecordRaw) -> Result<SetPlanRecord> {
    let target_duration_sec = raw
        .target_duration_sec
        .map(|v| u32::try_from(v).map_err(|_| corrupt_int("set_plans.target_duration_sec", v)))
        .transpose()?;
    let target_track_count = raw
        .target_track_count
        .map(|v| u32::try_from(v).map_err(|_| corrupt_int("set_plans.target_track_count", v)))
        .transpose()?;
    let active_revision = u32::try_from(raw.active_revision)
        .map_err(|_| corrupt_int("set_plans.active_revision", raw.active_revision))?;
    Ok(SetPlanRecord {
        id: raw.id,
        title: raw.title,
        prompt: raw.prompt,
        style_profile_id: raw.style_profile_id,
        target_duration_sec,
        target_track_count,
        active_revision,
        created_at: raw.created_at,
        updated_at: raw.updated_at,
    })
}

struct SetPlanRevisionRaw {
    id: i64,
    plan_id: String,
    revision_num: i64,
    parent_revision: Option<i64>,
    author: String,
    summary: String,
    plan_json: String,
    patch_json: Option<String>,
    inverse_patch_json: Option<String>,
    lint_errors: i64,
    lint_warnings: i64,
    created_at: i64,
}

fn extract_set_plan_revision_row(row: &Row<'_>) -> rusqlite::Result<SetPlanRevisionRaw> {
    Ok(SetPlanRevisionRaw {
        id: row.get(0)?,
        plan_id: row.get(1)?,
        revision_num: row.get(2)?,
        parent_revision: row.get(3)?,
        author: row.get(4)?,
        summary: row.get(5)?,
        plan_json: row.get(6)?,
        patch_json: row.get(7)?,
        inverse_patch_json: row.get(8)?,
        lint_errors: row.get(9)?,
        lint_warnings: row.get(10)?,
        created_at: row.get(11)?,
    })
}

fn convert_set_plan_revision_row(raw: SetPlanRevisionRaw) -> Result<SetPlanRevisionRecord> {
    let revision_num = u32::try_from(raw.revision_num)
        .map_err(|_| corrupt_int("set_plan_revisions.revision_num", raw.revision_num))?;
    let parent_revision = raw
        .parent_revision
        .map(|v| u32::try_from(v).map_err(|_| corrupt_int("set_plan_revisions.parent_revision", v)))
        .transpose()?;
    let author = SetPlanAuthor::from_str(&raw.author)?;
    let lint_errors = u32::try_from(raw.lint_errors)
        .map_err(|_| corrupt_int("set_plan_revisions.lint_errors", raw.lint_errors))?;
    let lint_warnings = u32::try_from(raw.lint_warnings)
        .map_err(|_| corrupt_int("set_plan_revisions.lint_warnings", raw.lint_warnings))?;
    Ok(SetPlanRevisionRecord {
        id: raw.id,
        plan_id: raw.plan_id,
        revision_num,
        parent_revision,
        author,
        summary: raw.summary,
        plan_json: raw.plan_json,
        patch_json: raw.patch_json,
        inverse_patch_json: raw.inverse_patch_json,
        lint_errors,
        lint_warnings,
        created_at: raw.created_at,
    })
}

/// Lists all persisted `set_plans` ordered by most recently updated first.
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn list_set_plans(conn: &Connection) -> Result<Vec<SetPlanRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, title, prompt, style_profile_id, target_duration_sec, target_track_count, \
                active_revision, created_at, updated_at \
         FROM set_plans \
         ORDER BY updated_at DESC, id ASC",
    )?;
    let rows = stmt.query_map([], extract_set_plan_row)?;
    let mut out = Vec::new();
    for row_res in rows {
        out.push(convert_set_plan_row(row_res?)?);
    }
    Ok(out)
}

/// Fetches a single set plan along with its currently active revision snapshot (if any).
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn get_set_plan(conn: &Connection, plan_id: &str) -> Result<Option<SetPlanWithRevision>> {
    let raw = conn
        .query_row(
            "SELECT id, title, prompt, style_profile_id, target_duration_sec, target_track_count, \
                    active_revision, created_at, updated_at \
             FROM set_plans WHERE id = ?1",
            params![plan_id],
            extract_set_plan_row,
        )
        .optional()?;
    let Some(plan_raw) = raw else {
        return Ok(None);
    };
    let plan = convert_set_plan_row(plan_raw)?;
    let active_revision = if plan.active_revision > 0 {
        get_set_plan_revision(conn, &plan.id, plan.active_revision)?
    } else {
        None
    };
    Ok(Some(SetPlanWithRevision {
        plan,
        active_revision,
    }))
}

/// Fetches a specific revision number for `plan_id`.
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn get_set_plan_revision(
    conn: &Connection,
    plan_id: &str,
    revision_num: u32,
) -> Result<Option<SetPlanRevisionRecord>> {
    let raw = conn
        .query_row(
            "SELECT id, plan_id, revision_num, parent_revision, author, summary, plan_json, \
                    patch_json, inverse_patch_json, lint_errors, lint_warnings, created_at \
             FROM set_plan_revisions \
             WHERE plan_id = ?1 AND revision_num = ?2",
            params![plan_id, i64::from(revision_num)],
            extract_set_plan_revision_row,
        )
        .optional()?;
    raw.map(convert_set_plan_revision_row).transpose()
}

/// Lists all revisions for `plan_id` in descending `revision_num` order (newest first).
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn list_set_plan_revisions(
    conn: &Connection,
    plan_id: &str,
) -> Result<Vec<SetPlanRevisionRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, plan_id, revision_num, parent_revision, author, summary, plan_json, \
                patch_json, inverse_patch_json, lint_errors, lint_warnings, created_at \
         FROM set_plan_revisions \
         WHERE plan_id = ?1 \
         ORDER BY revision_num DESC",
    )?;
    let rows = stmt.query_map(params![plan_id], extract_set_plan_revision_row)?;
    let mut out = Vec::new();
    for row_res in rows {
        out.push(convert_set_plan_revision_row(row_res?)?);
    }
    Ok(out)
}

/// Returns ordered `(slot_index, track_id, track_uuid)` rows from `set_plan_track_refs` for
/// `plan_id`.
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn get_set_plan_track_refs(
    conn: &Connection,
    plan_id: &str,
) -> Result<Vec<(u32, i64, TrackId)>> {
    let mut stmt = conn.prepare(
        "SELECT slot_index, track_id, track_uuid \
         FROM set_plan_track_refs \
         WHERE plan_id = ?1 \
         ORDER BY slot_index ASC",
    )?;
    let rows = stmt.query_map(params![plan_id], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, i64>(1)?,
            row.get::<_, String>(2)?,
        ))
    })?;
    let mut out = Vec::new();
    for row_res in rows {
        let (slot_raw, track_id, uuid_str) = row_res?;
        let slot_index = u32::try_from(slot_raw)
            .map_err(|_| corrupt_int("set_plan_track_refs.slot_index", slot_raw))?;
        let track_uuid = TrackId::from_str(&uuid_str).map_err(|err| {
            DbError::DataCorruption(format!("invalid track UUID '{uuid_str}': {err}"))
        })?;
        out.push((slot_index, track_id, track_uuid));
    }
    Ok(out)
}

/// Lists all persisted chat/tool messages for `plan_id` in chronological ascending `id` order.
///
/// # Errors
/// Returns [`DbError`] on query or decode failure.
pub fn list_set_plan_messages(
    conn: &Connection,
    plan_id: &str,
) -> Result<Vec<SetPlanMessageRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, plan_id, turn_id, role, content_json, provider_metadata_json, created_at \
         FROM set_plan_messages \
         WHERE plan_id = ?1 \
         ORDER BY id ASC",
    )?;
    let rows = stmt.query_map(params![plan_id], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, String>(4)?,
            row.get::<_, Option<String>>(5)?,
            row.get::<_, i64>(6)?,
        ))
    })?;

    let mut out = Vec::new();
    for row_res in rows {
        let (id, pid, turn_id, role_str, content_json, provider_metadata_json, created_at) =
            row_res?;
        out.push(SetPlanMessageRecord {
            id,
            plan_id: pid,
            turn_id,
            role: SetPlanMessageRole::from_str(&role_str)?,
            content_json,
            provider_metadata_json,
            created_at,
        });
    }
    Ok(out)
}
