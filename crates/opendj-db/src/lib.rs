//! Unencrypted SQLite 3 WAL local library database (`opendj.db`) with FTS5 full-text search
//! and batched commits.
//!
//! Scaffold crate pre-wired for Phase 2 `db-cli-dev`.

#![allow(unused_crate_dependencies)]

use std::path::Path;

use opendj_core::CoreError;
use opendj_formats::FormatError;
use rusqlite::Connection;
use thiserror::Error;

/// Convenience result alias for library database operations.
pub type Result<T> = std::result::Result<T, DbError>;

/// Errors returned while opening, migrating, querying, or writing `opendj.db`.
#[derive(Debug, Error)]
pub enum DbError {
    /// Underlying `SQLite` error from `rusqlite`.
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// JSON serialization error for metadata payloads.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Domain invariant violation.
    #[error("core domain error: {0}")]
    Core(#[from] CoreError),

    /// Binary/XML format codec error.
    #[error("format error: {0}")]
    Format(#[from] FormatError),

    /// Underlying filesystem error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Handle to the local `SQLite` 3 WAL music library database.
#[derive(Debug)]
pub struct LibraryDb {
    conn: Connection,
}

impl LibraryDb {
    /// Opens (or creates) a `SQLite` 3 library database at `path` with WAL journaling and foreign
    /// keys enabled.
    ///
    /// # Errors
    /// Returns [`DbError::Sqlite`] if `SQLite` fails to open or configure the database.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        tracing::debug!(path = %path_ref.display(), "opening SQLite WAL library database");
        let conn = Connection::open(path_ref)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        Ok(Self { conn })
    }

    /// Opens an in-memory `SQLite` 3 library database for testing.
    ///
    /// # Errors
    /// Returns [`DbError::Sqlite`] if `SQLite` fails to initialize.
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        Ok(Self { conn })
    }

    /// Borrows the underlying `rusqlite::Connection`.
    #[must_use]
    pub const fn connection(&self) -> &Connection {
        &self.conn
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn bundled_sqlite_supports_wal_and_fts5() {
        let dir = tempdir();
        assert!(dir.is_ok());
        if let Ok(tmp) = dir {
            let db_path = tmp.path().join("opendj.db");
            let db = LibraryDb::open(&db_path);
            assert!(db.is_ok());
            if let Ok(lib) = db {
                let mode: std::result::Result<String, _> =
                    lib.connection()
                        .pragma_query_value(None, "journal_mode", |row| row.get(0));
                assert_eq!(mode.ok().as_deref(), Some("wal"));

                let fts = lib.connection().execute_batch(
                    "CREATE VIRTUAL TABLE tracks_fts USING fts5(title, artist);
                     INSERT INTO tracks_fts(title, artist) VALUES ('Sudamerica', 'Victor Alc');",
                );
                assert!(fts.is_ok());

                let count: std::result::Result<i64, _> = lib.connection().query_row(
                    "SELECT count(*) FROM tracks_fts WHERE tracks_fts MATCH 'Victor'",
                    [],
                    |r| r.get(0),
                );
                assert_eq!(count.ok(), Some(1));
            }
        }
    }
}
