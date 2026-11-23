//! `impl Store` for the SQLite + FTS5 surface: file bookkeeping (`files`
//! table), chunk CRUD, paging, scope matching and id/body resolution.
//! The schema itself is created in `super::Store::init`.

use super::escape_like;
use anyhow::{Context, Result};

/// Is `p` still a regular file we can serve from the index?
///
/// Existence alone is NOT the test (BUG: file→directory conversion left
/// phantom chunks). After `rm g.txt && mkdir g.txt`, the stored path exists —
/// as a directory — so an `exists()` check kept its old chunks, and the walker
/// can never yield a directory as a file to overwrite them. Compare KIND, as
/// the filesystem reports it (the walker also stats through symlinks).
///
/// `metadata` follows symlinks on purpose: a symlink to a file is a legitimate
/// indexed target (`Path::is_file()` agrees), only a symlink to a directory or
/// a dangling one is not.
///
/// Which errors mean "gone" matters as much as the kind check:
///   - `NotFound` — nothing there (deleted, or a dangling symlink).
///   - `NotADirectory` — a PARENT component is now a file (`d/x.txt` where `d`
///     became a file). The stored path cannot exist and never will as-is, so
///     it prunes; treating this like a transient error would keep a phantom
///     for the same reason the directory case was a bug.
/// Everything else (`PermissionDenied`, `ELOOP`, EIO, …) is NOT evidence the
/// file is gone. Pruning on those would silently drop an index a later run
/// could still serve, and §2.6 forbids that trade: keep, and let the next
/// index pass decide with better information.
fn is_indexed_file(p: &str) -> bool {
    match std::fs::metadata(p) {
        Ok(m) => m.is_file(),
        Err(e) if is_definitely_absent(e.kind()) => false,
        // Unreadable/unstattable right now: keep. Documented above; this is a
        // deliberate decision, not a swallowed Result.
        Err(_) => true,
    }
}

/// The two stat errors that prove a path is gone rather than merely unreadable.
fn is_definitely_absent(kind: std::io::ErrorKind) -> bool {
    // NotFound  = nothing there; NotADirectory = a PARENT is now a file, so the
    // stored child path cannot exist. Both are definitive. PermissionDenied,
    // ELOOP and I/O errors are not, and stay on the keep side.
    matches!(
        kind,
        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
    )
}

impl super::Store {
    /// Incremental skip check. Correct for multi-chunk files (REVIEW.md B3):
    /// one file = one row check, never query_row over many.
    /// Incremental skip check (R1): compare (path,size,mtime,hash,ceremony)
    /// against the `files` table. No row (or any mismatch) => changed.
    ///
    /// `ceremony` is `crate::ceremony::document_digest` — the digest of
    /// everything that shapes document input (doc-title mode, chunk cap,
    /// overlap; see that function). It is compared with `IS ?` and not `= ?`
    /// because an OLD row (pre-0.8.0 index) has NULL there: NULL = anything
    /// is NULL (never true), so `= ?` would skip-compare the row against
    /// every digest forever, while `IS ?` makes NULL compare "unknown",
    /// which is a MISS — the only safe reading for a row whose inputs we
    /// cannot name. This NULL-vs-unknown rule is the migration: nothing else
    /// was needed, old indexes just look cold once.
    pub fn file_unchanged(
        &self,
        path: &str,
        size: i64,
        mtime: i64,
        hash: &str,
        ceremony: &str,
    ) -> Result<bool> {
        let n: i64 = self.db.query_row(
            "SELECT count(*) FROM files \
             WHERE path=?1 AND size=?2 AND mtime=?3 AND hash=?4 AND ceremony IS ?5",
            rusqlite::params![path, size, mtime, hash, ceremony],
            |r| r.get(0),
        )?;
        Ok(n > 0)
    }

    /// Atomic per-file replace: delete + insert in ONE transaction (N8).
    /// `ceremony` is the same document digest `file_unchanged` compares
    /// against — stamped here so the skip key can never drift from what
    /// the rows were actually built with.
    ///
    /// Returns `(removed, inserted)`. The counts come free from the statements
    /// already executed here, and `index`'s progress line needs the running
    /// total they feed: the alternative was `st.count()` inside the per-file
    /// loop, i.e. a full `COUNT(*)` over `chunks` once per file (D3). A caller
    /// that does not want them ignores the tuple.
    pub fn replace_file(
        &mut self,
        path: &str,
        size: i64,
        mtime: i64,
        file_hash: &str,
        ceremony: &str,
        rows: &[ChunkRow],
    ) -> Result<(usize, usize)> {
        let tx = self.db.transaction()?;
        let removed;
        {
            let mut ids = tx.prepare("SELECT id FROM chunks WHERE path=?1")?;
            let mut del_f = tx.prepare("DELETE FROM chunks_fts WHERE rowid=?1")?;
            let mut it = ids.query(rusqlite::params![path])?;
            let mut dead: Vec<i64> = Vec::new();
            while let Some(r) = it.next()? {
                dead.push(r.get(0)?);
            }
            drop(it);
            drop(ids);
            let mut del_c = tx.prepare("DELETE FROM chunks WHERE path=?1")?;
            removed = del_c.execute(rusqlite::params![path])?;
            drop(del_c);
            for id in dead {
                del_f.execute(rusqlite::params![id])?;
            }
            drop(del_f);
        }
        if !rows.is_empty() {
            let mut ins_c = tx.prepare(
                "INSERT INTO chunks(path,start_line,end_line,mtime,size,hash)
                 VALUES (?1,?2,?3,?4,?5,?6)",
            )?;
            let mut ins_f = tx.prepare("INSERT INTO chunks_fts(rowid, body) VALUES (?1,?2)")?;
            for r in rows {
                ins_c.execute(rusqlite::params![
                    r.path,
                    r.start_line,
                    r.end_line,
                    mtime,
                    size,
                    r.hash
                ])?;
                let id = tx.last_insert_rowid();
                ins_f.execute(rusqlite::params![id, r.body])?;
            }
        }
        // R1: upsert the file-level hash so skip decisions catch same-size edits.
        tx.execute(
            "INSERT INTO files(path,size,mtime,hash,ceremony) VALUES (?1,?2,?3,?4,?5)
             ON CONFLICT(path) DO UPDATE SET size=excluded.size, mtime=excluded.mtime, \
             hash=excluded.hash, ceremony=excluded.ceremony",
            rusqlite::params![path, size, mtime, file_hash, ceremony],
        )?;
        tx.commit()?;
        Ok((removed, rows.len()))
    }

    /// Prune indexed files that no longer exist under `dir` (S2: exact
    /// directory scope — `dir` prunes under `dir` but never under `dirz`).
    /// Returns rows removed. Errors propagate (never silent).
    pub fn prune_missing_under(&mut self, dir: &str) -> Result<usize> {
        let paths: Vec<String> = {
            let mut stmt = self.db.prepare(
                "SELECT DISTINCT path FROM chunks WHERE path = ?1 OR path LIKE ?2 ESCAPE '~'",
            )?;
            let rows: Vec<rusqlite::Result<String>> = stmt
                .query_map(
                    rusqlite::params![dir, format!("{}{}", escape_like(dir), "/%")],
                    |r| r.get(0),
                )?
                .collect();
            rows.into_iter().collect::<Result<_, _>>()?
        };
        let mut removed = 0;
        for p in paths {
            // Kind check, not `exists()`: see `is_indexed_file`.
            if !is_indexed_file(&p) {
                removed += self.delete_path(&p)?;
            }
        }
        Ok(removed)
    }

    pub fn delete_path(&mut self, path: &str) -> Result<usize> {
        let tx = self.db.transaction()?;
        let dead: Vec<i64> = {
            let mut stmt = tx.prepare("SELECT id FROM chunks WHERE path=?1")?;
            let rows: Vec<rusqlite::Result<i64>> = stmt
                .query_map(rusqlite::params![path], |r| r.get(0))?
                .collect();
            drop(stmt);
            rows.into_iter().collect::<rusqlite::Result<Vec<i64>>>()?
        };
        let n = {
            let mut del_c = tx.prepare("DELETE FROM chunks WHERE path=?1")?;
            let n = del_c.execute(rusqlite::params![path])?;
            drop(del_c);
            n
        };
        {
            let mut del_f = tx.prepare("DELETE FROM chunks_fts WHERE rowid=?1")?;
            for id in dead {
                del_f.execute(rusqlite::params![id])?;
            }
        }
        tx.execute("DELETE FROM files WHERE path=?1", rusqlite::params![path])?;
        tx.commit()?;
        Ok(n)
    }

    pub fn drop_all(&mut self) -> Result<usize> {
        // S10: one transaction — a crash between the two DELETEs must not
        // leave chunks empty and FTS populated.
        let n = self.count()? as usize;
        let tx = self.db.transaction()?;
        tx.execute("DELETE FROM chunks", [])?;
        tx.execute("DELETE FROM chunks_fts", [])?;
        tx.execute("DELETE FROM files", [])?;
        tx.commit()?;
        let _ = self.db.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)");
        Ok(n)
    }

    pub fn count(&self) -> Result<u64> {
        Ok(self
            .db
            .query_row("SELECT count(*) FROM chunks", [], |r| r.get::<_, i64>(0))?
            as u64)
    }

    /// Paged chunk bodies for streaming rebuild (S4): `SELECT c.id, f.body
    /// FROM chunks_fts f JOIN chunks c ON c.id=f.rowid ORDER BY c.id
    /// LIMIT ? OFFSET ?`. Bounded memory: one page at a time.
    /// Paged chunk bodies for streaming rebuild (S4): `SELECT c.id, f.body
    /// FROM chunks_fts JOIN chunks ORDER BY c.id` — LIMIT/OFFSET pages.
    /// Paged chunk bodies (id, body) — used by the store tests and the
    /// milestone-2 probe harness; the indexing path uses
    /// `chunk_page_with_path` (ceremony needs the file name).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn chunk_page(&self, offset: usize, limit: usize) -> Result<Vec<(i64, String)>> {
        let mut stmt = self.db.prepare(
            "SELECT c.id, f.body FROM chunks_fts f \
             JOIN chunks c ON c.id = f.rowid ORDER BY c.id LIMIT ?1 OFFSET ?2",
        )?;
        let rows: Vec<rusqlite::Result<(i64, String)>> = stmt
            .query_map(rusqlite::params![limit as i64, offset as i64], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
            })?
            .collect();
        rows.into_iter()
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Paged (id, path, body) for ceremony-aware embedding (m2): the
    /// document prefix needs the file name (`title: <name> | text: ...`),
    /// which the body alone does not carry. Same paging contract as
    /// chunk_page.
    pub fn chunk_page_with_path(
        &self,
        offset: usize,
        limit: usize,
    ) -> Result<Vec<(i64, String, String)>> {
        let mut stmt = self.db.prepare(
            "SELECT c.id, c.path, f.body FROM chunks_fts f \
             JOIN chunks c ON c.id = f.rowid ORDER BY c.id LIMIT ?1 OFFSET ?2",
        )?;
        let rows: Vec<rusqlite::Result<(i64, String, String)>> = stmt
            .query_map(rusqlite::params![limit as i64, offset as i64], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?
            .collect();
        rows.into_iter()
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Chunk ids whose path is exactly `scope` (a file) or under
    /// `scope/` (a directory). S2: separator-aware, escaped, never
    /// `LIKE 'x%'` matching `xyz/...`.
    pub fn ids_under_scope(&self, scope: &str) -> Result<Vec<i64>> {
        let mut stmt = self
            .db
            .prepare("SELECT id FROM chunks WHERE path = ?1 OR path LIKE ?2 ESCAPE '~'")?;
        let rows: Vec<rusqlite::Result<i64>> = stmt
            .query_map(
                rusqlite::params![scope, format!("{}{}", escape_like(scope), "/%")],
                |r| r.get(0),
            )?
            .collect();
        rows.into_iter()
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// All DISTINCT stored paths equal to `p` or under `p/` — for drop on
    /// a possibly-vanished path (S8/R5): resolution is against stored
    /// paths, not the filesystem.
    pub fn match_indexed_paths(&self, p: &str) -> Result<Vec<String>> {
        let mut stmt = self.db.prepare(
            "SELECT DISTINCT path FROM chunks WHERE path = ?1 OR path LIKE ?2 ESCAPE '~'",
        )?;
        let rows: Vec<rusqlite::Result<String>> = stmt
            .query_map(
                rusqlite::params![p, format!("{}{}", escape_like(p), "/%")],
                |r| r.get(0),
            )?
            .collect();
        rows.into_iter()
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    /// Resolve ids to the printable row + the index-time file facts. Errors
    /// propagate (M2).
    /// `end_line` rides along so search results can tell an agent where the
    /// chunk ENDS (a chunk is up to 2000 chars / ~120 lines — `start_line`
    /// alone put readers ~119 lines away from the text that matched).
    ///
    /// `mtime`/`size` ride along for the same reason and cost nothing: they are
    /// ALREADY columns of this row (`replace_file` stamps the file's values on
    /// every chunk), so a citation can say WHEN it was indexed and compare that
    /// against a live `stat` without a second query or a schema change. The
    /// previous SELECT listed four columns and threw the freshness signal away
    /// — the data was in the row, unread.
    pub fn resolve(&self, ids: &[i64]) -> Result<Vec<ResolvedChunk>> {
        let mut out = Vec::with_capacity(ids.len());
        let mut stmt = self.db.prepare_cached(
            "SELECT id, path, start_line, end_line, mtime, size FROM chunks WHERE id=?1",
        )?;
        for &id in ids {
            let r = stmt
                .query_row(rusqlite::params![id], |row| {
                    Ok(ResolvedChunk {
                        id: row.get::<_, i64>(0)?,
                        path: row.get::<_, String>(1)?,
                        start_line: row.get::<_, u32>(2)?,
                        end_line: row.get::<_, u32>(3)?,
                        mtime: row.get::<_, i64>(4)?,
                        size: row.get::<_, i64>(5)?,
                    })
                })
                .with_context(|| {
                    format!("chunk {id} vanished from DB — index inconsistent; rerun `egr index`")
                })?;
            out.push(r);
        }
        Ok(out)
    }

    pub fn chunk_body(&self, id: i64) -> Result<String> {
        Ok(self
            .db
            .query_row(
                "SELECT body FROM chunks_fts WHERE rowid=?1",
                rusqlite::params![id],
                |r| r.get(0),
            )
            .with_context(|| {
                format!("chunk {id} body missing — index inconsistent; rerun `egr index`")
            })?)
    }
}

pub struct ChunkRow {
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    pub hash: String,
    pub body: String,
}

/// One chunk id resolved to everything a citation needs, in one SELECT: where
/// the text is (`path`, `start_line`..=`end_line`) and the file facts the index
/// saw (`mtime`, `size`) so the caller can tell a fresh citation from a stale
/// one against a live `stat`.
///
/// A named struct rather than the tuple `resolve` returned before: five fields
/// is past the point where positional destructuring reads (`rc.3 > rc.2`). The
/// indexed values are the FILE's, stamped on every chunk by `replace_file` — a
/// chunk row never carries its own mtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedChunk {
    pub id: i64,
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    /// File mtime as unix seconds, as it was when this chunk was indexed.
    pub mtime: i64,
    /// File size in bytes, as it was when this chunk was indexed.
    pub size: i64,
}
