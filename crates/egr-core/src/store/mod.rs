//! Storage layer: SQLite (chunks + FTS5/BM25) + one atomic artifact
//! `vectors.bin` (EGR2: header + scales + rowid map + int8 rows).
//!
//! Layout (all little-endian):
//!   [0..4)    magic "EGR2"
//!   [4..8)    dim   u32
//!   [8..12)   count u32
//!   [12..28)  reserved (zero)
//!   [28..)    scales: dim * f32        (per-dim max-abs calibration)
//!   then      rowids: count * i64 LE   (explicit row -> chunks.rowid map)
//!   then      rows:   count * dim * u8 (two's-complement int8, symmetric;
//!                                        decode = byte as i8 / 127 * scale)
//!
//! The rowid map lives INSIDE this file so DB and vectors can never drift
//! apart as two sidecar files could (REVIEW.md B2/N8).
//!
//! Module map (split from the former 62 KB store.rs, pure move):
//!   - `chunks`  — the SQLite/FTS5 `impl Store` blocks + ChunkRow
//!   - `fts`     — query/token sanitizing for the FTS5 leg
//!   - `vectors` — the vectors.bin (EGR2) artifact: layout math, writer,
//!                 header/validate, streaming rebuild paths
//!   - `cache`   — the §9.1 embedding cache: cached rebuild, telemetry, prune

mod cache;
mod chunks;
mod fts;
mod vectors;

// `crate::store::<item>` paths from before the split must keep resolving
// with zero caller edits (main.rs, search.rs, store tests). In a bin crate
// a re-export nothing consumes by name is flagged as an unused import even
// though it is part of the module's API surface — the two scoped allows
// below name exactly those (the rest are used by main.rs/search.rs).
// Same situation as the existing `cfg_attr(not(test), allow(dead_code))`
// on chunk_page/rebuild_vectors_streaming: test-only reachability.
#[allow(unused_imports)] // CacheStats is consumed as an inferred return type, not by name
pub use cache::{CacheStats, prune_chunk_vectors, rebuild_vectors_cached};
#[allow(unused_imports)] // ResolvedChunk is consumed as an inferred return type, not by name
pub use chunks::{ChunkRow, ResolvedChunk};
pub use fts::{escape_like, fts_query, fts_tokens};
#[allow(unused_imports)] // rebuild paths are reachable only from store tests (see above)
pub use vectors::{
    VecBatch, chunk_input, data_offset, read_meta, rebuild_vectors_from_db,
    rebuild_vectors_streaming, rebuild_vectors_streaming_with_progress, row_offset, scales_bytes,
    validate, write_vectors,
};

use anyhow::{Context, Result, bail};
use rusqlite::Connection;
use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 4] = b"EGR2";
pub const HEADER_FIXED: usize = 28;

#[derive(Debug, Clone, PartialEq)]
pub struct StoreMeta {
    pub dim: u32,
    pub count: u32,
}

pub struct Store {
    pub db: Connection,
    pub vec_path: PathBuf,
}

impl Store {
    pub fn open(root: &Path, model_id: &str, dim: u32) -> Result<Self> {
        let dir = root.join("egr");
        std::fs::create_dir_all(&dir)?;
        let vec_path = dir.join("vectors.bin");
        let db = Connection::open(dir.join("index.db"))?;
        Self::init(&db, model_id, dim)?;
        Ok(Self { db, vec_path })
    }

    /// Open an EXISTING index without a backend (X4): `status` and `drop`
    /// need the stored model_id/dim — inference is not their job, and
    /// loading a 300 MB model to print a chunk count is the opposite of
    /// predictable. `None` when the root has never been indexed. Does not
    /// create tables or write meta (read path only).
    pub fn open_existing(root: &Path) -> Result<Option<Self>> {
        let dir = root.join("egr");
        let db_path = dir.join("index.db");
        if !db_path.is_file() {
            return Ok(None);
        }
        let db = Connection::open(&db_path)?;
        Ok(Some(Self {
            db,
            vec_path: dir.join("vectors.bin"),
        }))
    }

    /// Cached embedding rows for one model: how many chunks a rebuild would
    /// serve without inference. `index --dry-run` reports it, so it must be a
    /// count and not a per-chunk probe — the dry run promises zero writes, not
    /// zero cost.
    pub(crate) fn cached_vectors(&self, model_id: &str, dim: u32) -> Result<usize> {
        let n: i64 = self.db.query_row(
            "SELECT count(*) FROM chunk_vectors WHERE model_id=?1 AND dim=?2",
            rusqlite::params![model_id, dim as i64],
            |r| r.get(0),
        )?;
        Ok(n as usize)
    }

    /// Stored (model_id, dim) from `meta`. Hard error when absent: an index
    /// database without meta is corrupt, not fresh.
    pub fn stored_backend(&self) -> Result<(String, String)> {
        let read = |key: &str| -> Result<String> {
            self.db
                .query_row("SELECT value FROM meta WHERE key=?1", [key], |r| {
                    r.get::<_, String>(0)
                })
                .with_context(|| format!("index meta missing '{key}' (corrupt index?)"))
        };
        Ok((read("model")?, read("dim")?))
    }

    /// The runtime the vectors in this index were produced by, or `None` for an
    /// index built before `meta.runtime` existed.
    ///
    /// `None` is not "unknown runtime": every pre-recording index was written
    /// by ort in practice (the default), so callers treat it as
    /// [`crate::infer::RuntimeKind::Ort`] — see `commands/runtime.rs` for why
    /// that is the compatibility choice and what residual it leaves.
    ///
    /// An unparseable value is a hard error, never a default: a metafile that
    /// says `runtme=burn` is a corrupt index, and guessing ort would serve a
    /// query vector from the wrong population.
    pub fn stored_runtime(&self) -> Result<Option<crate::infer::RuntimeKind>> {
        let Some(v) = self.get_meta("runtime")? else {
            return Ok(None);
        };
        match crate::infer::RuntimeKind::parse_public(&v) {
            Some(k) => Ok(Some(k)),
            None => bail!(
                "index meta records runtime {v:?}, which is not `ort` or `burn` \
                 (corrupt index?) — rebuild it with `egr index --force`"
            ),
        }
    }

    /// The runtime an open must use: the recorded one, else `ort` for a
    /// pre-recording index.
    pub fn effective_runtime(&self) -> Result<crate::infer::RuntimeKind> {
        Ok(self
            .stored_runtime()?
            .unwrap_or(crate::infer::RuntimeKind::Ort))
    }

    /// Write one `meta` row (upsert, DB is already in a transaction-less
    /// statement here so an error propagates to the caller's `?`). Used by
    /// `index` for ceremony-side provenance — currently `query_task`, which
    /// is query-side ceremony and therefore NOT in the file skip digest
    /// (`ceremony::document_digest` explains why); storing it as its own
    /// meta row lets `search` warn on a mismatch without costing the index
    /// run anything.
    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.db.execute(
            "INSERT INTO meta(key,value) VALUES (?1,?2)
             ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            rusqlite::params![key, value],
        )?;
        Ok(())
    }

    /// Read one `meta` row; `None` when absent (distinct from corrupt:
    /// `query_task` has a "not written by this index run" case that is a
    /// legitimate old index, not an error).
    pub fn get_meta(&self, key: &str) -> Result<Option<String>> {
        match self
            .db
            .query_row("SELECT value FROM meta WHERE key=?1", [key], |r| {
                r.get::<_, String>(0)
            }) {
            Ok(v) => Ok(Some(v)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn init(db: &Connection, model_id: &str, dim: u32) -> Result<()> {
        db.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS meta(
                 key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS chunks(
                 id INTEGER PRIMARY KEY,
                 path TEXT NOT NULL,
                 start_line INTEGER NOT NULL,
                 end_line INTEGER NOT NULL,
                 mtime INTEGER NOT NULL,
                 size INTEGER NOT NULL,
                 hash TEXT NOT NULL);
             CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                 body, tokenize='porter unicode61');
              CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
             CREATE TABLE IF NOT EXISTS files(
                 path TEXT PRIMARY KEY,
                 size INTEGER NOT NULL,
                 mtime INTEGER NOT NULL,
                 hash TEXT NOT NULL,
                 ceremony TEXT);
             -- §9.1 embedding cache: one fp32 vector (raw little-endian
             -- f32 x dim) per cache key, plus the model identity and width
             -- the key alone does not encode. The key is blake3-16 of the
             -- EXACT string handed to the embedder (chunk_input, ceremony
             -- applied), NOT of the raw body: backends embed
             -- `title: <file> | text: <body>`, so the same body under a
             -- different filename is a different vector, and a body-keyed
             -- cache would silently serve stale vectors. A row is valid
             -- only when key AND model_id AND dim all match the querying
             -- run; anything else is a miss.
             CREATE TABLE IF NOT EXISTS chunk_vectors(
                 key TEXT PRIMARY KEY,
                 model_id TEXT NOT NULL,
                 dim INTEGER NOT NULL,
                 vec BLOB NOT NULL);",
        )?;
        // Ceremony-digest migration (identity fix, 0.8.0): the file-level
        // skip key gains a `ceremony` column — blake3 (from
        // `ceremony::document_digest`) over the effective doc-title mode,
        // chunk cap and overlap, i.e. everything that shapes the text the
        // embedder sees or where boundaries fall. An OLD row has NULL here
        // and must compare as "unknown", never "matches" — the whole bug
        // was a confident skip over stale inputs, so the only safe default
        // is re-embed (see `file_unchanged`, which uses `IS ?` exactly for
        // this). Fresh tables get the column in the CREATE above; existing
        // ones get it here — detected by probing the column, which is also
        // the graceful path for an index created by an older binary.
        let already = db.prepare("SELECT ceremony FROM files LIMIT 1").is_ok();
        if !already {
            db.execute_batch("ALTER TABLE files ADD COLUMN ceremony TEXT")?;
        }
        let get = |key: &str| -> Result<Option<String>> {
            match db.query_row("SELECT value FROM meta WHERE key=?1", [key], |r| {
                r.get::<_, String>(0)
            }) {
                Ok(v) => Ok(Some(v)),
                Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                Err(e) => Err(e.into()),
            }
        };
        match (get("model")?, get("dim")?) {
            (None, _) | (_, None) => {
                db.execute(
                    "INSERT INTO meta(key,value) VALUES ('model',?1),('dim',?2)",
                    rusqlite::params![model_id, dim.to_string()],
                )?;
            }
            (Some(m), Some(d)) if m == model_id && d == dim.to_string() => {}
            (Some(m), Some(d)) => bail!(
                "index built with model '{m}' dim {d}; refusing to mix with '{model_id}' dim {dim}. \
                 Run `egr index --force` against the same root to rebuild."
            ),
        }
        Ok(())
    }
}

#[cfg(test)]
mod health_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod vectors_tests;
