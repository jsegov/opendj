//! Transactional SQLite V2 writers for `track_mir_features`, `track_phrases`,
//! `track_embeddings`, atomic 1-click **"Set Bar 1"** re-anchoring, and versioned `set_plans` /
//! `set_plan_revisions` / `set_plan_track_refs` / `set_plan_messages`.

use opendj_core::{BeatGrid, MirPhraseSummaryPatch, TrackMirFeatures, TrackPhrase, pack_chroma};
use rusqlite::{OptionalExtension, Transaction, params};

use crate::types::{
    AppendSetPlanMessageInput, CommitSetRevisionInput, CreateSetPlanInput, SetPlanMessageRecord,
    SetPlanRecord, SetPlanRevisionRecord, TrackEmbeddingInput,
};
use crate::writer::write_beat_grid_tx;
use crate::{DbError, Result};

const UPSERT_TRACK_MIR_SQL: &str = r"
INSERT INTO track_mir_features (
    track_id, mir_version, lra_x100, key_confidence_x1000, tonal_strength_x1000,
    chroma_blob, energy_overall, energy_peak, bass_density, mid_density,
    kick_strength, offbeat_bass_ratio, perc_brightness, groove_swing_x1000,
    breakdown_depth_db_x100, vocal_ratio_x1000, vocal_class, vocal_source,
    intro_mix_start_bar, intro_mix_bars, intro_atonal,
    outro_mix_start_bar, outro_mix_bars, outro_atonal,
    phrase_confidence_x1000, bar_one_verified, segmenter_id,
    functional_role, subgenre_primary, tags_json, beat_features_blob, updated_at
) VALUES (
    ?1, ?2, ?3, ?4, ?5,
    ?6, ?7, ?8, ?9, ?10,
    ?11, ?12, ?13, ?14,
    ?15, ?16, ?17, ?18,
    ?19, ?20, ?21,
    ?22, ?23, ?24,
    ?25, ?26, ?27,
    ?28, ?29, ?30, ?31, ?32
)
ON CONFLICT(track_id) DO UPDATE SET
    mir_version             = excluded.mir_version,
    lra_x100                = excluded.lra_x100,
    key_confidence_x1000    = excluded.key_confidence_x1000,
    tonal_strength_x1000    = excluded.tonal_strength_x1000,
    chroma_blob             = excluded.chroma_blob,
    energy_overall          = excluded.energy_overall,
    energy_peak             = excluded.energy_peak,
    bass_density            = excluded.bass_density,
    mid_density             = excluded.mid_density,
    kick_strength           = excluded.kick_strength,
    offbeat_bass_ratio      = excluded.offbeat_bass_ratio,
    perc_brightness         = excluded.perc_brightness,
    groove_swing_x1000      = excluded.groove_swing_x1000,
    breakdown_depth_db_x100 = excluded.breakdown_depth_db_x100,
    vocal_ratio_x1000       = excluded.vocal_ratio_x1000,
    vocal_class             = excluded.vocal_class,
    vocal_source            = excluded.vocal_source,
    intro_mix_start_bar     = excluded.intro_mix_start_bar,
    intro_mix_bars          = excluded.intro_mix_bars,
    intro_atonal            = excluded.intro_atonal,
    outro_mix_start_bar     = excluded.outro_mix_start_bar,
    outro_mix_bars          = excluded.outro_mix_bars,
    outro_atonal            = excluded.outro_atonal,
    phrase_confidence_x1000 = excluded.phrase_confidence_x1000,
    bar_one_verified        = excluded.bar_one_verified,
    segmenter_id            = excluded.segmenter_id,
    functional_role         = excluded.functional_role,
    subgenre_primary        = excluded.subgenre_primary,
    tags_json               = excluded.tags_json,
    beat_features_blob      = COALESCE(excluded.beat_features_blob, track_mir_features.beat_features_blob),
    updated_at              = excluded.updated_at
";

pub(crate) fn upsert_track_mir_tx(
    tx: &Transaction<'_>,
    track_id: i64,
    mir: &TrackMirFeatures,
    now: i64,
) -> Result<()> {
    mir.validate()?;
    let chroma_bytes = mir.chroma.as_ref().map(pack_chroma);
    let chroma_slice: Option<&[u8]> = chroma_bytes.as_ref().map(<[u8; 48]>::as_slice);
    let functional_role = mir.functional_role.map(opendj_core::FunctionalRole::as_str);

    tx.execute(
        UPSERT_TRACK_MIR_SQL,
        params![
            track_id,
            i64::from(mir.mir_version),
            mir.lra_x100.map(i64::from),
            mir.key_confidence_x1000.map(i64::from),
            i64::from(mir.tonal_strength_x1000),
            chroma_slice,
            i64::from(mir.energy_overall),
            i64::from(mir.energy_peak),
            i64::from(mir.bass_density),
            i64::from(mir.mid_density),
            i64::from(mir.kick_strength),
            i64::from(mir.offbeat_bass_ratio),
            i64::from(mir.perc_brightness),
            i64::from(mir.groove_swing_x1000),
            i64::from(mir.breakdown_depth_db_x100),
            i64::from(mir.vocal_ratio_x1000),
            i64::from(mir.vocal_class.as_u8()),
            mir.vocal_source.as_str(),
            i64::from(mir.intro_mix_start_bar),
            i64::from(mir.intro_mix_bars),
            i64::from(mir.intro_atonal),
            i64::from(mir.outro_mix_start_bar),
            i64::from(mir.outro_mix_bars),
            i64::from(mir.outro_atonal),
            i64::from(mir.phrase_confidence_x1000),
            i64::from(mir.bar_one_verified),
            mir.segmenter_id,
            functional_role,
            mir.subgenre_primary,
            mir.tags_json,
            mir.beat_features_blob.as_deref(),
            now,
        ],
    )?;
    Ok(())
}

pub(crate) fn replace_track_phrases_tx(
    tx: &Transaction<'_>,
    track_id: i64,
    phrases: &[TrackPhrase],
) -> Result<()> {
    for phrase in phrases {
        phrase.validate()?;
    }
    tx.execute(
        "DELETE FROM track_phrases WHERE track_id = ?1",
        params![track_id],
    )?;
    if phrases.is_empty() {
        return Ok(());
    }

    let mut stmt = tx.prepare(
        "INSERT INTO track_phrases ( \
             track_id, phrase_index, start_bar, end_bar, start_beat, end_beat, start_ms, end_ms, \
             label, pssi_kind, energy, lufs_x100, bass_energy, mid_energy, high_energy, \
             kick_presence, vocal_ratio_x1000, vocal_class, tonal_strength_x1000, \
             chroma_blob, is_mix_in_ok, is_mix_out_ok \
         ) VALUES ( \
             ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, \
             ?9, ?10, ?11, ?12, ?13, ?14, ?15, \
             ?16, ?17, ?18, ?19, \
             ?20, ?21, ?22 \
         )",
    )?;
    for phrase in phrases {
        let chroma_bytes = phrase.chroma.as_ref().map(pack_chroma);
        let chroma_slice: Option<&[u8]> = chroma_bytes.as_ref().map(<[u8; 48]>::as_slice);
        stmt.execute(params![
            track_id,
            i64::from(phrase.phrase_index),
            i64::from(phrase.start_bar),
            i64::from(phrase.end_bar),
            i64::from(phrase.start_beat),
            i64::from(phrase.end_beat),
            i64::from(phrase.start_ms),
            i64::from(phrase.end_ms),
            phrase.label.as_str(),
            i64::from(phrase.pssi_kind),
            i64::from(phrase.energy),
            i64::from(phrase.lufs_x100),
            i64::from(phrase.bass_energy),
            i64::from(phrase.mid_energy),
            i64::from(phrase.high_energy),
            i64::from(phrase.kick_presence),
            i64::from(phrase.vocal_ratio_x1000),
            i64::from(phrase.vocal_class.as_u8()),
            i64::from(phrase.tonal_strength_x1000),
            chroma_slice,
            i64::from(phrase.is_mix_in_ok),
            i64::from(phrase.is_mix_out_ok),
        ])?;
    }
    Ok(())
}

/// Atomically applies a 1-click **"Set Bar 1"** re-anchoring inside a single `Immediate`
/// transaction: updates `beat_grids` + `beat_entries` (including `beat_num_offset` &
/// `pqtz_checksum`), replaces `track_phrases`, and patches `track_mir_features` with
/// `bar_one_verified` + recomputed mix-window summaries.
pub(crate) fn apply_bar_one_reanchor_tx(
    tx: &Transaction<'_>,
    track_id: i64,
    grid: &BeatGrid,
    phrases: &[TrackPhrase],
    patch: &MirPhraseSummaryPatch,
    now: i64,
) -> Result<()> {
    grid.validate()?;
    patch.validate()?;
    for phrase in phrases {
        phrase.validate()?;
    }

    let exists: Option<i64> = tx
        .query_row(
            "SELECT id FROM tracks WHERE id = ?1",
            params![track_id],
            |row| row.get(0),
        )
        .optional()?;
    if exists.is_none() {
        return Err(DbError::NotFound(format!("track {track_id} not found")));
    }

    write_beat_grid_tx(tx, track_id, Some(grid), now)?;
    replace_track_phrases_tx(tx, track_id, phrases)?;

    let updated = tx.execute(
        "UPDATE track_mir_features SET \
             intro_mix_start_bar     = ?2, \
             intro_mix_bars          = ?3, \
             intro_atonal            = ?4, \
             outro_mix_start_bar     = ?5, \
             outro_mix_bars          = ?6, \
             outro_atonal            = ?7, \
             breakdown_depth_db_x100 = ?8, \
             phrase_confidence_x1000 = ?9, \
             bar_one_verified        = ?10, \
             segmenter_id            = ?11, \
             updated_at              = ?12 \
         WHERE track_id = ?1",
        params![
            track_id,
            i64::from(patch.intro_mix_start_bar),
            i64::from(patch.intro_mix_bars),
            i64::from(patch.intro_atonal),
            i64::from(patch.outro_mix_start_bar),
            i64::from(patch.outro_mix_bars),
            i64::from(patch.outro_atonal),
            i64::from(patch.breakdown_depth_db_x100),
            i64::from(patch.phrase_confidence_x1000),
            i64::from(patch.bar_one_verified),
            patch.segmenter_id,
            now,
        ],
    )?;

    if updated == 0 {
        let mut fallback_mir = TrackMirFeatures {
            mir_version: 0,
            ..TrackMirFeatures::default()
        };
        patch.apply_to(&mut fallback_mir);
        upsert_track_mir_tx(tx, track_id, &fallback_mir, now)?;
    }

    Ok(())
}

pub(crate) fn upsert_track_embeddings_tx(
    tx: &Transaction<'_>,
    track_id: i64,
    model_id: &str,
    entries: &[TrackEmbeddingInput],
    now: i64,
) -> Result<()> {
    if model_id.trim().is_empty() {
        return Err(DbError::InvalidArgument(
            "embedding model_id must not be empty".to_owned(),
        ));
    }
    for entry in entries {
        entry.validate()?;
    }

    let mut stmt = tx.prepare(
        "INSERT INTO track_embeddings ( \
             track_id, model_id, scope, dims, quant, vector, norm_scale, updated_at \
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8) \
         ON CONFLICT(track_id, model_id, scope) DO UPDATE SET \
             dims       = excluded.dims, \
             quant      = excluded.quant, \
             vector     = excluded.vector, \
             norm_scale = excluded.norm_scale, \
             updated_at = excluded.updated_at",
    )?;
    for entry in entries {
        stmt.execute(params![
            track_id,
            model_id,
            entry.scope.as_str(),
            i64::from(entry.dims),
            entry.quant.as_str(),
            entry.vector,
            f64::from(entry.norm_scale),
            now,
        ])?;
    }
    Ok(())
}

pub(crate) fn create_set_plan_tx(
    tx: &Transaction<'_>,
    input: &CreateSetPlanInput,
    now: i64,
) -> Result<SetPlanRecord> {
    input.validate()?;
    tx.execute(
        "INSERT INTO set_plans ( \
             id, title, prompt, style_profile_id, target_duration_sec, target_track_count, \
             active_revision, created_at, updated_at \
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, ?7, ?7)",
        params![
            input.id,
            input.title,
            input.prompt,
            input.style_profile_id,
            input.target_duration_sec.map(i64::from),
            input.target_track_count.map(i64::from),
            now,
        ],
    )?;
    Ok(SetPlanRecord {
        id: input.id.clone(),
        title: input.title.clone(),
        prompt: input.prompt.clone(),
        style_profile_id: input.style_profile_id.clone(),
        target_duration_sec: input.target_duration_sec,
        target_track_count: input.target_track_count,
        active_revision: 0,
        created_at: now,
        updated_at: now,
    })
}

pub(crate) fn commit_set_plan_revision_tx(
    tx: &Transaction<'_>,
    input: &CommitSetRevisionInput,
    now: i64,
) -> Result<SetPlanRevisionRecord> {
    input.validate()?;

    let plan_exists: Option<i64> = tx
        .query_row(
            "SELECT active_revision FROM set_plans WHERE id = ?1",
            params![input.plan_id],
            |row| row.get(0),
        )
        .optional()?;
    if plan_exists.is_none() {
        return Err(DbError::NotFound(format!(
            "set plan '{}' not found",
            input.plan_id
        )));
    }

    let max_rev: i64 = tx.query_row(
        "SELECT COALESCE(MAX(revision_num), 0) FROM set_plan_revisions WHERE plan_id = ?1",
        params![input.plan_id],
        |row| row.get(0),
    )?;
    if let Some(parent) = input.parent_revision
        && i64::from(parent) > max_rev
    {
        return Err(DbError::InvalidArgument(format!(
            "parent_revision {parent} exceeds latest revision {max_rev}"
        )));
    }

    let next_rev_i64 = max_rev
        .checked_add(1)
        .ok_or_else(|| DbError::InvalidArgument("revision_num overflow".to_owned()))?;
    let revision_num = u32::try_from(next_rev_i64)
        .map_err(|_| DbError::InvalidArgument("revision_num overflows u32".to_owned()))?;

    let row_id: i64 = tx.query_row(
        "INSERT INTO set_plan_revisions ( \
             plan_id, revision_num, parent_revision, author, summary, plan_json, \
             patch_json, inverse_patch_json, lint_errors, lint_warnings, created_at \
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11) \
         RETURNING id",
        params![
            input.plan_id,
            next_rev_i64,
            input.parent_revision.map(i64::from),
            input.author.as_str(),
            input.summary,
            input.plan_json,
            input.patch_json,
            input.inverse_patch_json,
            i64::from(input.lint_errors),
            i64::from(input.lint_warnings),
            now,
        ],
        |row| row.get(0),
    )?;

    tx.execute(
        "UPDATE set_plans SET active_revision = ?2, updated_at = ?3 WHERE id = ?1",
        params![input.plan_id, next_rev_i64, now],
    )?;

    // Synchronize relational track cross-index for fast cascade and track-usage queries.
    tx.execute(
        "DELETE FROM set_plan_track_refs WHERE plan_id = ?1",
        params![input.plan_id],
    )?;
    if !input.track_refs.is_empty() {
        let mut lookup_stmt = tx.prepare("SELECT id FROM tracks WHERE uuid = ?1")?;
        let mut insert_ref_stmt = tx.prepare(
            "INSERT INTO set_plan_track_refs (plan_id, slot_index, track_id, track_uuid) \
             VALUES (?1, ?2, ?3, ?4)",
        )?;
        for tref in &input.track_refs {
            let uuid_str = tref.track_uuid.to_string();
            let resolved_id: Option<i64> = lookup_stmt
                .query_row(params![uuid_str], |row| row.get(0))
                .optional()?;
            if let Some(track_id) = resolved_id {
                insert_ref_stmt.execute(params![
                    input.plan_id,
                    i64::from(tref.slot_index),
                    track_id,
                    uuid_str,
                ])?;
            }
        }
    }

    Ok(SetPlanRevisionRecord {
        id: row_id,
        plan_id: input.plan_id.clone(),
        revision_num,
        parent_revision: input.parent_revision,
        author: input.author,
        summary: input.summary.clone(),
        plan_json: input.plan_json.clone(),
        patch_json: input.patch_json.clone(),
        inverse_patch_json: input.inverse_patch_json.clone(),
        lint_errors: input.lint_errors,
        lint_warnings: input.lint_warnings,
        created_at: now,
    })
}

pub(crate) fn revert_set_plan_revision_tx(
    tx: &Transaction<'_>,
    plan_id: &str,
    target_revision: u32,
    now: i64,
) -> Result<SetPlanRecord> {
    let rev_exists: Option<i64> = tx
        .query_row(
            "SELECT id FROM set_plan_revisions WHERE plan_id = ?1 AND revision_num = ?2",
            params![plan_id, i64::from(target_revision)],
            |row| row.get(0),
        )
        .optional()?;
    if rev_exists.is_none() {
        return Err(DbError::NotFound(format!(
            "set plan '{plan_id}' revision {target_revision} not found"
        )));
    }

    tx.execute(
        "UPDATE set_plans SET active_revision = ?2, updated_at = ?3 WHERE id = ?1",
        params![plan_id, i64::from(target_revision), now],
    )?;

    let (title, prompt, style_profile_id, target_duration_sec, target_track_count, created_at): (
        String,
        String,
        String,
        Option<i64>,
        Option<i64>,
        i64,
    ) = tx.query_row(
        "SELECT title, prompt, style_profile_id, target_duration_sec, target_track_count, created_at \
         FROM set_plans WHERE id = ?1",
        params![plan_id],
        |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get(3)?,
                row.get(4)?,
                row.get(5)?,
            ))
        },
    )?;

    Ok(SetPlanRecord {
        id: plan_id.to_owned(),
        title,
        prompt,
        style_profile_id,
        target_duration_sec: target_duration_sec.and_then(|v| u32::try_from(v).ok()),
        target_track_count: target_track_count.and_then(|v| u32::try_from(v).ok()),
        active_revision: target_revision,
        created_at,
        updated_at: now,
    })
}

pub(crate) fn append_set_plan_message_tx(
    tx: &Transaction<'_>,
    input: &AppendSetPlanMessageInput,
    now: i64,
) -> Result<SetPlanMessageRecord> {
    input.validate()?;
    let id: i64 = tx.query_row(
        "INSERT INTO set_plan_messages ( \
             plan_id, turn_id, role, content_json, provider_metadata_json, created_at \
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6) \
         RETURNING id",
        params![
            input.plan_id,
            input.turn_id,
            input.role.as_str(),
            input.content_json,
            input.provider_metadata_json,
            now,
        ],
        |row| row.get(0),
    )?;
    tx.execute(
        "UPDATE set_plans SET updated_at = ?2 WHERE id = ?1",
        params![input.plan_id, now],
    )?;
    Ok(SetPlanMessageRecord {
        id,
        plan_id: input.plan_id.clone(),
        turn_id: input.turn_id.clone(),
        role: input.role,
        content_json: input.content_json.clone(),
        provider_metadata_json: input.provider_metadata_json.clone(),
        created_at: now,
    })
}
