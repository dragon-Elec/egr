//! Transient FTS5 index for `quick`'s BM25 leg: built from chunk bodies into
//! `:memory:`, queried with the existing `store::fts_query` sanitizer (§9.7 —
//! punctuation can never reach FTS5 as syntax), discarded at exit. No new
//! dependency: rusqlite is bundled with FTS5 already, and the SQLite file
//! never touches disk, so SPEC §2.7 (nothing written into the target tree)
//! holds by construction.
//!
//! Rowid convention: rows carry 1-based chunk ordinals. `hits()` returns
//! **0-based ordinals**, shifted here — the single place the mapping lives,
//! so a caller cannot rank the neighbour chunk by mistake.

use crate::search::lexical_hits;
use anyhow::Result;
use rusqlite::Connection;

pub(crate) struct TransientFts {
    db: Connection,
}

impl TransientFts {
    /// Build from the chunk list + the shared text arena (bodies are copied
    /// into SQLite's own pages here — an additional copy, but inside a
    /// bounded ~tens-of-MB leg that is dropped before the rerank; the
    /// alternative (contentless FTS5) is a known NULL-body trap, SPEC §11.4).
    pub(crate) fn build(chunks: &[super::QuickChunk], arena: &str) -> Result<Self> {
        let db = Connection::open_in_memory()?;
        db.execute_batch(
            "CREATE VIRTUAL TABLE chunks_fts USING fts5(body, tokenize='porter unicode61');
             -- `lexical_hits` JOINs `chunks` on the fts rowid (it was written
             -- against the persistent store's schema), so the transient DB must
             -- carry that table too — one row per chunk, id = 1-based ordinal.
             CREATE TABLE chunks(
                 id INTEGER PRIMARY KEY,
                 path TEXT NOT NULL,
                 start_line INTEGER NOT NULL,
                 end_line INTEGER NOT NULL,
                 mtime INTEGER NOT NULL,
                 size INTEGER NOT NULL,
                 hash TEXT NOT NULL);",
        )?;
        {
            let mut ins_c =
                db.prepare("INSERT INTO chunks(id,path,start_line,end_line,mtime,size,hash) VALUES (?1,?2,?3,?4,0,0,'')")?;
            let mut ins_f = db.prepare("INSERT INTO chunks_fts(rowid, body) VALUES (?1, ?2)")?;
            for (i, c) in chunks.iter().enumerate() {
                ins_c.execute(rusqlite::params![
                    (i + 1) as i64,
                    c.path,
                    c.line as i64,
                    c.line_end as i64
                ])?;
                let body: &str =
                    &arena[c.offset as usize..(c.offset + c.len) as usize];
                ins_f.execute(rusqlite::params![(i + 1) as i64, body])?;
            }
        }
        Ok(Self { db })
    }

    /// Top `limit` BM25 hits as **(0-based chunk ordinal, negated bm25)**,
    /// best-first. An empty MATCH (a query with no word characters) returns
    /// no rows — same skip as `search` (§9.7), not an error.
    pub(crate) fn hits(&self, fts_match: &str, limit: usize) -> Result<Vec<(usize, f32)>> {
        let raw = lexical_hits(&self.db, fts_match, None, limit)?;
        Ok(raw
            .into_iter()
            .map(|(rowid, s)| ((rowid - 1) as usize, s))
            .collect())
    }
}
