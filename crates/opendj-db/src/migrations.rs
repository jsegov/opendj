//! Versioned, transactional, idempotent `SQLite` schema migrations for `opendj.db`.

use std::collections::HashSet;

use rusqlite::{Connection, TransactionBehavior, params};
use serde::{Deserialize, Serialize};

use crate::schema::{
    CURRENT_SCHEMA_VERSION, V1_INITIAL_SCHEMA, V2_MIR_AND_SET_PLANS_SCHEMA, V3_AI_TRACES_SCHEMA,
};
use crate::types::now_unix_secs;
use crate::{DbError, Result};

/// A single immutable schema migration step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Migration {
    /// Monotonically increasing positive schema version number.
    pub version: u32,
    /// Human-readable migration name recorded in `schema_migrations`.
    pub name: &'static str,
    /// SQL DDL statements executed inside a single transaction.
    pub sql: &'static str,
}

/// Record of a migration that has been applied to the database.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedMigration {
    /// Schema version number.
    pub version: u32,
    /// Migration name.
    pub name: String,
    /// Unix timestamp (seconds) when the migration was applied.
    pub applied_at: i64,
}

/// Ordered registry of all schema migrations.
pub const MIGRATIONS: &[Migration] = &[
    Migration {
        version: 1,
        name: "initial_schema",
        sql: V1_INITIAL_SCHEMA,
    },
    Migration {
        version: 2,
        name: "mir_phrases_embeddings_set_plans",
        sql: V2_MIR_AND_SET_PLANS_SCHEMA,
    },
    Migration {
        version: 3,
        name: "ai_traces_and_feedback",
        sql: V3_AI_TRACES_SCHEMA,
    },
];

const CREATE_MIGRATIONS_TABLE_SQL: &str = "\
CREATE TABLE IF NOT EXISTS schema_migrations (
    version     INTEGER PRIMARY KEY NOT NULL,
    name        TEXT    NOT NULL,
    applied_at  INTEGER NOT NULL
);
";

/// Applies all pending schema migrations to `conn` in version order.
///
/// Safe to call repeatedly on an already-migrated database: applied versions are recorded in
/// `schema_migrations` and skipped without performing redundant DDL.
///
/// # Errors
/// Returns [`DbError::Sqlite`] if executing any migration transaction fails, or
/// [`DbError::SchemaVersionTooNew`] if the database was created by a newer schema version.
pub fn run_migrations(conn: &mut Connection) -> Result<u32> {
    conn.execute_batch(CREATE_MIGRATIONS_TABLE_SQL)?;

    let applied = load_applied_versions(conn)?;
    let max_applied = applied.iter().copied().max().unwrap_or(0);
    if max_applied > CURRENT_SCHEMA_VERSION {
        return Err(DbError::SchemaVersionTooNew {
            found: max_applied,
            supported: CURRENT_SCHEMA_VERSION,
        });
    }

    let mut newly_applied: u32 = 0;
    for migration in MIGRATIONS {
        if applied.contains(&migration.version) {
            continue;
        }
        tracing::info!(
            version = migration.version,
            name = migration.name,
            "applying SQLite schema migration"
        );
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(migration.sql)?;
        tx.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![
                i64::from(migration.version),
                migration.name,
                now_unix_secs()
            ],
        )?;
        tx.commit()?;
        tracing::info!(
            version = migration.version,
            name = migration.name,
            "completed SQLite schema migration"
        );
        newly_applied = newly_applied.saturating_add(1);
    }

    Ok(newly_applied)
}

/// Returns the highest applied schema migration version, or `0` if none have been applied.
///
/// # Errors
/// Returns [`DbError::Sqlite`] if querying `schema_migrations` fails.
pub fn current_schema_version(conn: &Connection) -> Result<u32> {
    let version: Option<i64> =
        conn.query_row("SELECT MAX(version) FROM schema_migrations", [], |row| {
            row.get(0)
        })?;
    match version {
        Some(v) => u32::try_from(v)
            .map_err(|_| DbError::DataCorruption(format!("negative schema version {v}"))),
        None => Ok(0),
    }
}

/// Returns all applied migrations ordered by ascending version.
///
/// # Errors
/// Returns [`DbError::Sqlite`] or [`DbError::DataCorruption`] on invalid rows.
pub fn applied_migrations(conn: &Connection) -> Result<Vec<AppliedMigration>> {
    let mut stmt = conn
        .prepare("SELECT version, name, applied_at FROM schema_migrations ORDER BY version ASC")?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, i64>(2)?,
        ))
    })?;

    let mut out = Vec::new();
    for row_res in rows {
        let (ver, name, applied_at) = row_res?;
        let version = u32::try_from(ver)
            .map_err(|_| DbError::DataCorruption(format!("invalid migration version {ver}")))?;
        out.push(AppliedMigration {
            version,
            name,
            applied_at,
        });
    }
    Ok(out)
}

fn load_applied_versions(conn: &Connection) -> Result<HashSet<u32>> {
    let mut stmt = conn.prepare("SELECT version FROM schema_migrations")?;
    let rows = stmt.query_map([], |row| row.get::<_, i64>(0))?;
    let mut set = HashSet::new();
    for row_res in rows {
        let raw = row_res?;
        let version = u32::try_from(raw)
            .map_err(|_| DbError::DataCorruption(format!("invalid migration version {raw}")))?;
        set.insert(version);
    }
    Ok(set)
}
